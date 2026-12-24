"""OPTW1 build: every trade of the registered grids (block OPTW1, research/hypotheses.yaml; draft
research/hypotheses_pending/OPTW1.yaml), with P&L per hedge scheme / execution / cost level.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw1.build [o12|o35|fills|all]
      -> data/research/optw1/{o12.parquet, o35.parquet, sig_daily.parquet, fills.json, build_info.json}

o12: O1 / O2 cells B1 (BTC next-day ATM straddle, prints), B7 / B7s (BTC Friday-weekly ATM straddle / vega-matched 25-delta
     strangle, prints else SVI), E7 / E7s (ETH, SVI). One row per (cell, entry): signal inputs (IV_sig, forecasts F_M0 / F_M2
     / F_V2 to expiry, realised RV to expiry), short / long net USD with the D24 taker hedge at 1.0x / 1.5x costs, and for
     straddles the short net for every (scheme, execution) at 1.0x plus the O2 headline at 1.5x; tails / IM at entry.
o35: O3 / O5 Friday trades (both directions) and the O3 / O5 signals of the Thursday 08:00 inputs.
Prices, fees, the fit-noise rule and the hedge follow the block; see core.py for the hedge / execution models.
Research / paper only; never SPY; no network.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research import optx_core as C
from ai_trader.research import optx_data as D
from ai_trader.research.optw1 import core as K
from ai_trader.research.volx_core import perp_path

ROOT = D.ROOT
OUT = ROOT / "data" / "research" / "optw1"
CAP = 250_000.0
H = 3_600_000
DAY = 86_400_000
CUT = date(2026, 7, 1)
O12_FIRST_FRI, LAST_FRI = date(2021, 1, 8), date(2026, 12, 11)
B1_FIRST, B1_LAST = date(2021, 1, 4), date(2026, 12, 17)
O35_FIRST_FRI = date(2020, 3, 6)
GAPS = ((-0.30, 1.0), (-0.30, 1.5), (0.30, 1.0), (0.30, 1.5))


def segment(d: date) -> str:
    return "llm_in_sample" if d < CUT else "clean_holdout"


def week_of(d: date) -> date:
    """Friday on or before d (weeks run Friday 08:00 -> Friday 08:00; entries are at 08:00)."""
    return d - timedelta(days=(d.weekday() - 4) % 7)


# ====================================================================== inputs
class Coin:
    def __init__(self, coin: str, L, beta: list[float]):
        self.coin = coin
        h = D.perp_hourly(coin, L)
        self.ms = h["ms"].to_numpy().astype(np.int64)
        self.op = h["open"].to_numpy().astype(float)
        self.t_split = int(h.filter(pl.col("venue") == "bybit")["ms"].min())
        self.f_ms, self.f_rate = D.funding(coin, self.t_split, L)
        self.kms, self.fits = D.svi_fits(coin, L)
        self.fit_day = {f["day"]: f for f in self.fits}
        self.beta = beta
        self.fb_ms, self.fb, self.fs = fill_flags(coin)

    def fit(self, t: int) -> dict | None:
        return D.fit_at(self.kms, self.fits, t)

    def path(self, t0: int, t_days: float) -> np.ndarray | None:
        """Hourly opens t0 .. t0 + T + 1 h (one extra hour for a chased unwind)."""
        return perp_path(self.ms, self.op, t0, t_days + 1.0 / 24)

    def flags(self, t0: int, n: int) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
        """Maker fill flags for hours t0 .. t0 + (n-1) h; hours without 1m data are 'not filled' (conservative)."""
        if len(self.fb_ms) == 0 or t0 < self.fb_ms[0]:
            return None, None
        want = t0 + np.arange(n, dtype=np.int64) * H
        j = np.searchsorted(self.fb_ms, want)
        j = np.minimum(j, len(self.fb_ms) - 1)
        ok = self.fb_ms[j] == want
        return np.where(ok, self.fb[j], False), np.where(ok, self.fs[j], False)


def fill_flags(coin: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per hour (start ms): buy-fill / sell-fill flags of a resting limit at the decision-minute price, from Binance USD-M
    1m klines: buy iff min(low over the hour's minutes) <= open of minute 0 x (1 - 1 bp); sell iff max(high) >= open x
    (1 + 1 bp); requires minute 0 and >= 50 minutes."""
    kl = ROOT / "data" / "research" / "relx" / "binance_klines_1m" / f"{coin}USDT"
    ms, fb, fs = [], [], []
    for f in sorted(kl.glob("*.parquet")):
        d = pl.read_parquet(f, columns=["ts", "px_exp", "open", "high", "low"])
        sc = (10.0 ** -d["px_exp"].cast(pl.Float64))
        d = d.with_columns((pl.col("open") * sc).alias("o"), (pl.col("high") * sc).alias("hi"), (pl.col("low") * sc).alias("lo"),
                           (pl.col("ts") // H * H).alias("hr"))
        g = (d.sort("ts").group_by("hr").agg(pl.col("o").first().alias("o0"), pl.col("ts").first().alias("t0"), pl.col("hi").max(),
                                              pl.col("lo").min(), pl.len().alias("n"))
             .filter((pl.col("t0") == pl.col("hr")) & (pl.col("n") >= 50)).sort("hr"))
        ms.append(g["hr"].to_numpy())
        fb.append((g["lo"] <= g["o0"] * (1 - K.TT_BP)).to_numpy())
        fs.append((g["hi"] >= g["o0"] * (1 + K.TT_BP)).to_numpy())
    if not ms:
        return np.zeros(0, np.int64), np.zeros(0, bool), np.zeros(0, bool)
    return np.concatenate(ms).astype(np.int64), np.concatenate(fb), np.concatenate(fs)


def forecasts(coin: str) -> dict[int, dict]:
    """origin ms -> {F_M0, F_M2, F_V2, Y24}: 24h forecasts of the summed Bybit hourly RV (RVX pred_24: exp(m + s2/2);
    ACFR p3 h24_V2_g2: exp(log level)), and the realised 24h sum Y24 = exp(y)."""
    import pyarrow.parquet as pq

    t = pq.read_table(ROOT / "data" / "research" / "rvx" / "pred_24.parquet",
                      columns=["sym", "origin", "y", "m_M0", "s2_M0", "m_M2", "s2_M2"], filters=[("sym", "=", f"{coin}USDT")])
    d = pl.from_arrow(t)
    out: dict[int, dict] = {}
    for r in d.iter_rows(named=True):
        out[int(r["origin"])] = {"F_M0": math.exp(r["m_M0"] + r["s2_M0"] / 2) if r["m_M0"] is not None else float("nan"),
                                 "F_M2": math.exp(r["m_M2"] + r["s2_M2"] / 2) if r["m_M2"] is not None else float("nan"),
                                 "Y24": math.exp(r["y"]) if r["y"] is not None else float("nan"), "F_V2": float("nan")}
    z = np.load(ROOT / "data" / "research" / "acfr" / "p3" / f"{coin}USDT.npz")
    o, v, ly = z["origin"], z["h24_V2_g2"].astype(float), z["h24_ly"].astype(float)
    for i in np.flatnonzero(np.isfinite(v)):
        rec = out.setdefault(int(o[i]), {"F_M0": float("nan"), "F_M2": float("nan"), "Y24": float("nan")})
        rec["F_V2"] = math.exp(v[i])
        if not np.isfinite(rec["Y24"]) and np.isfinite(ly[i]):
            rec["Y24"] = math.exp(ly[i])
    return out


def fc_tenor(fc: dict[int, dict], t0: int, days: int) -> dict:
    """Forecasts to a 1d / 7d expiry made at t0 (7d = 7 x the 24h forecast) and the realised sum over the trade's life."""
    r0 = fc.get(t0)
    out = {k: float("nan") for k in ("F_M0", "F_M2", "F_V2", "RV_real")}
    if r0 is None:
        return out
    for k in ("F_M0", "F_M2", "F_V2"):
        out[k] = days * r0[k]
    ys = [fc.get(t0 + j * DAY, {}).get("Y24", float("nan")) for j in range(days)]
    out["RV_real"] = float(np.sum(ys)) if all(np.isfinite(ys)) else float("nan")
    return out


class LightCtx:
    """The attributes optx_build.straddle_entry / strangle_entry use."""

    def __init__(self, c: Coin):
        self.coin, self.beta, self._c = c.coin, c.beta, c

    def fit(self, t: int):
        return self._c.fit(t)


# ====================================================================== generic book
def run_legs(c: Coin, legs: list[dict], S: np.ndarray, t0: int, nh: int, q_ref: float, iv_ref: float, scheme: str, exe: str,
             cm: float, exit_fit: dict | None = None) -> dict:
    """Net USD of a set of legs (q signed) opened at entry (mid +- half, rounded against us, fees), hedged on the perp,
    and at hour nh either settled (legs with exp_h == nh) or closed at the exit fit (legs with exp_h > nh: smile mid -+
    half-spread model, fees)."""
    legs = [dict(lg) for lg in legs]
    S0 = float(S[0])
    cash, fee = K.open_legs(legs, legs[0].get("S0", S0), 1, cm)
    dl, gm = K.book_greeks(legs, S, nh)
    fb, fs = (c.flags(t0, nh + 1) if exe != "TAKER" else (None, None))
    hd = K.hedge(S, dl, gm, iv_ref, q_ref, c.coin, scheme, exe, fb, fs, cm)
    fund = K.funding_paid(hd["pos"], S, t0, c.f_ms, c.f_rate)
    ST = float(S[nh])
    pay, dfee, close_cash, close_fee = 0.0, 0.0, 0.0, 0.0
    settle_legs = [lg for lg in legs if lg["exp_h"] <= nh]
    close_legs = [lg for lg in legs if lg["exp_h"] > nh]
    if settle_legs:
        pay, dfee = K.settle(settle_legs, ST, cm)
    for lg in close_legs:
        if exit_fit is None:
            return {"net": float("nan")}
        rem = (lg["exp_h"] - nh) / 24.0
        iv = C.smile_iv(exit_fit, ST, lg["K"], rem)
        mid = C.b76(ST, lg["K"], iv, rem / C.YEAR, lg["cp"])
        half = C.half_from_model(c.beta, mid, ST, lg["K"], rem, iv)
        s = -1 if lg["q"] > 0 else 1                              # closing trade direction
        px = C.round_px(mid + s * cm * half, ST, "buy" if s > 0 else "sell")
        close_cash += -s * px * abs(lg["q"])
        close_fee += cm * C.option_fee(ST, px) * abs(lg["q"])
    net = cash - fee + pay - dfee + close_cash - close_fee + hd["pnl"] - hd["cost"] - fund
    return {"net": float(net), "prem": float(cash), "fee": float(fee + close_fee), "pay": float(pay), "deliv": float(dfee),
            "close": float(close_cash), "hedge_pnl": float(hd["pnl"]), "hedge_cost": float(hd["cost"]), "funding": float(fund),
            "n_maker": hd["n_maker"], "n_chase": hd["n_chase"], "n_trades": hd["n_trades"], "h0": float(-dl[0]) if nh else 0.0}


def legs_from_entry(e: dict, q: float, side: int, exp_h: float) -> list[dict]:
    return [{"cp": lg["cp"], "K": lg["K"], "iv": lg["iv"], "mid": lg["mid"], "half": lg["half"], "q": side * q, "exp_h": exp_h,
             "S0": e["S0"]} for lg in e["legs"]]


def unit_vega(e: dict, t_days: float) -> float:
    return sum(C.b76_vega(e["S0"], lg["K"], lg["iv"], t_days / C.YEAR) for lg in e["legs"])


def svi_straddle(c: Coin, f: dict, S0: float, t_days: float, K_: float | None = None) -> dict:
    Kx = K_ if K_ is not None else C.listed_strike(c.coin, S0, S0)
    legs = []
    for cp in "CP":
        iv = C.smile_iv(f, S0, Kx, t_days)
        mid = C.b76(S0, Kx, iv, t_days / C.YEAR, cp)
        legs.append({"cp": cp, "K": Kx, "iv": iv, "mid": mid, "half": C.half_from_model(c.beta, mid, S0, Kx, t_days, iv)})
    return {"src": "svi", "S0": S0, "legs": legs}


# ====================================================================== O1 / O2
def o12_entry(c: Coin, cell: str, E: date, fc: dict) -> dict | None:
    from ai_trader.research import optx_build as OB
    from ai_trader.research.volx_data import print_entry

    t0 = D.ms_of(E)
    days = 1 if cell == "B1" else 7
    S = c.path(t0, days)
    if S is None:
        return None
    nh = days * 24
    S0p = float(S[0])
    ctx = LightCtx(c)
    if cell == "B1":
        p = print_entry(E, E + timedelta(days=1))
        if p is None:
            return None
        st = {"src": "prints", "S0": p["S0"], "legs": [{"cp": cp, "K": p["K"], "iv": p["iv"], "mid": p[f"mid_{cp}"], "half": p[f"half_{cp}"]}
                                                        for cp in "CP"]}
        struct = st
    else:
        st = OB.straddle_entry(ctx, E, S0p)
        if st is None:
            return None
        struct = st if not cell.endswith("s") else OB.strangle_entry(ctx, E, S0p)
        if struct is None:
            return None
    # signal IV: the entry prints for print-priced straddles; else the previous day's fit (fit-noise rule)
    if st["src"] == "prints":
        iv_sig = float(np.mean([lg["iv"] for lg in st["legs"]]))
    else:
        fp = c.fit(t0 - DAY)
        if fp is None:
            return None
        iv_sig = C.smile_points(fp, days + 1)[1]
    q_raw = CAP / st["S0"]
    if cell.endswith("s"):
        q_raw *= unit_vega(st, days) / max(unit_vega(struct, days), 1e-12)
    q = C.contracts(q_raw, c.coin)
    if q <= 0:
        return None
    tau = days / 365.0
    row = {"cell": cell, "coin": c.coin, "entry": E, "week": week_of(E), "segment": segment(E), "src": struct["src"],
           "S0": struct["S0"], "q": q, "iv_sig": iv_sig, "iv_C": struct["legs"][0]["iv"], "iv_P": struct["legs"][1]["iv"],
           "K_C": struct["legs"][0]["K"], "K_P": struct["legs"][1]["K"], "mid_usd": q * sum(lg["mid"] for lg in struct["legs"]),
           "half_usd": q * sum(lg["half"] for lg in struct["legs"]), "lniv2tau": math.log(iv_sig ** 2 * tau), **fc_tenor(fc, t0, days)}
    ivr = iv_sig
    for side, nm in ((-1, "short"), (1, "long")):
        legs = legs_from_entry(struct, q, side, nh)
        for cm, tag in ((1.0, "b"), (1.5, "x")):
            r = run_legs(c, legs, S, t0, nh, q, ivr, "D24", "TAKER", cm)
            row[f"{nm}_D24_TAKER_{tag}"] = r["net"]
            if nm == "short" and tag == "b":
                for k in ("prem", "fee", "pay", "deliv", "hedge_pnl", "hedge_cost", "funding"):
                    row[f"dec_{k}"] = r[k]
                h0 = r["h0"]
                for g, m in GAPS:
                    row[f"gap{int(g * 100):+d}_iv{m}"] = K.gap_stress(legs, struct["S0"], h0, g, m)
                row["im_entry"] = K.im_entry(legs, struct["S0"], h0)
    if not cell.endswith("s"):
        legs = legs_from_entry(struct, q, -1, nh)
        for sc in K.SCHEMES:
            for ex in K.EXECS:
                if sc == "D24" and ex == "TAKER":
                    continue
                r = run_legs(c, legs, S, t0, nh, q, ivr, sc, ex, 1.0)
                row[f"short_{sc}_{ex}_b"] = r["net"]
                if ex != "TAKER":
                    row[f"nmk_{sc}_{ex}"] = r["n_maker"]
                    row[f"nch_{sc}_{ex}"] = r["n_chase"]
        row["short_D24_MCHASE_x"] = run_legs(c, legs, S, t0, nh, q, ivr, "D24", "MCHASE", 1.5)["net"]
    return row


def build_o12(coins: dict[str, Coin]) -> pl.DataFrame:
    rows = []
    fcs = {k: forecasts(k) for k in coins}
    t_start = time.time()
    plan = [("B1", "BTC", d) for d in (B1_FIRST + timedelta(days=i) for i in range((B1_LAST - B1_FIRST).days + 1))]
    for cell, coin in (("B7", "BTC"), ("B7s", "BTC"), ("E7", "ETH"), ("E7s", "ETH")):
        plan += [(cell, coin, E) for E in D.fridays(O12_FIRST_FRI, LAST_FRI)]
    for i, (cell, coin, E) in enumerate(plan):
        r = o12_entry(coins[coin], cell, E, fcs[coin])
        if r is not None:
            rows.append(r)
        if i % 250 == 0:
            print(f"o12 {i}/{len(plan)} {cell} {E} rows {len(rows)} {time.time() - t_start:.0f}s", flush=True)
    return pl.DataFrame(rows, infer_schema_length=None)


# ====================================================================== O3 / O5
def dvol_daily(L) -> dict[str, dict[date, float]]:
    out = {}
    import duckdb

    con = duckdb.connect()
    q = (f"select entity, event_ts, value from read_parquet('{(ROOT / 'data' / 'lake').as_posix()}/alt_series/source=deribit/**/*.parquet', "
         "hive_partitioning=true) where series_id = 'dvol_close'")
    dv = pl.from_arrow(con.sql(q).arrow())
    for coin in ("BTC", "ETH"):
        # the close of the 07:00 candle = the value at 08:00 (DVOL candles are stamped at their open; close known at 08:00)
        g = dv.filter((pl.col("entity") == coin) & (pl.col("event_ts").dt.hour() == 7))
        out[coin] = {r[0]: float(r[1]) / 100.0 for r in g.select(pl.col("event_ts").dt.date(), "value").iter_rows()}
    return out


def zscore_at(series: dict[date, float], d: date, n: int = 90, need: int = 60) -> float:
    if d not in series or not np.isfinite(series[d]):
        return float("nan")
    hist = [series.get(d - timedelta(days=k)) for k in range(1, n + 1)]
    hist = np.array([x for x in hist if x is not None and np.isfinite(x)])
    if len(hist) < need or hist.std(ddof=1) <= 0:
        return float("nan")
    return float((series[d] - hist.mean()) / hist.std(ddof=1))


def o35_signals(coins: dict[str, Coin], dv: dict) -> pl.DataFrame:
    """Daily series and the Thursday z-scores keyed by the Friday entry."""
    ser: dict[str, dict[date, float]] = {}
    for coin, c in coins.items():
        ser[f"cal_svi_{coin}"] = {d: math.log(f["atm_7"] / f["atm_30"]) for d, f in c.fit_day.items()}
        ser[f"cal_dvol_{coin}"] = {d: math.log(f["atm_7"] / dv[coin][d]) for d, f in c.fit_day.items() if d in dv[coin]}
        ser[f"lvl_dvol_{coin}"] = {d: math.log(v) for d, v in dv[coin].items()}
    ser["xa_svi"] = {d: math.log(coins["ETH"].fit_day[d]["atm_30"] / coins["BTC"].fit_day[d]["atm_30"])
                     for d in coins["BTC"].fit_day if d in coins["ETH"].fit_day}
    ser["xa_dvol"] = {d: math.log(dv["ETH"][d] / dv["BTC"][d]) for d in dv["BTC"] if d in dv["ETH"]}
    rows = []
    for E in D.fridays(O35_FIRST_FRI, LAST_FRI):
        thu = E - timedelta(days=1)
        r = {"entry": E, "week": E, "segment": segment(E)}
        for k, s in ser.items():
            r[f"x_{k}"] = s.get(thu, float("nan"))
            r[f"z_{k}"] = zscore_at(s, thu)
        rows.append(r)
    return pl.DataFrame(rows)


def o35_trades(coins: dict[str, Coin]) -> pl.DataFrame:
    from ai_trader.research import optx_build as OB

    rows = []
    for E in D.fridays(O35_FIRST_FRI, LAST_FRI):
        t0 = D.ms_of(E)
        base = {"entry": E, "week": E, "segment": segment(E)}
        per = {}
        for coin, c in coins.items():
            S = c.path(t0, 7)
            f0 = c.fit(t0)
            fx = c.fit(t0 + 7 * DAY)
            if S is None or f0 is None or fx is None or f0["day"] != E or fx["day"] != E + timedelta(days=7):
                continue
            S0 = float(S[0])
            fr = svi_straddle(c, f0, S0, 7)
            bk = svi_straddle(c, f0, S0, 28, fr["legs"][0]["K"])
            per[coin] = (c, S, S0, fr, bk, fx)
            q = C.contracts(CAP / S0, coin)
            vf, vb = unit_vega(fr, 7), unit_vega(bk, 28)
            qb = C.contracts(q * vf / vb, coin)
            r = {**base, "coin": coin, "S0": S0, "q": q, "qb": qb, "iv7": fr["legs"][0]["iv"], "iv28": bk["legs"][0]["iv"]}
            if q > 0 and qb > 0:
                for sgn, nm in ((-1, "CAL_SF"), (1, "CAL_LF")):          # SF = short front / long back
                    legs = legs_from_entry(fr, q, sgn, 168) + legs_from_entry(bk, qb, -sgn, 28 * 24)
                    for cm, tag in ((1.0, "b"), (1.5, "x")):
                        rr = run_legs(c, legs, S, t0, 168, q, fr["legs"][0]["iv"], "D24", "TAKER", cm, exit_fit=fx)
                        r[f"{nm}_{tag}"] = rr["net"]
                    if nm == "CAL_SF":
                        h0 = rr["h0"]
                        for g, m in GAPS:
                            r[f"calsf_gap{int(g * 100):+d}_iv{m}"] = K.gap_stress(legs, S0, h0, g, m)
                # BTC robustness: front at prints (same strike for the back leg, SVI)
                if coin == "BTC":
                    st = OB.straddle_entry(LightCtx(c), E, S0)
                    if st is not None and st["src"] == "prints":
                        bkp = svi_straddle(c, f0, S0, 28, st["legs"][0]["K"])
                        qbp = C.contracts(q * unit_vega(st, 7) / unit_vega(bkp, 28), coin)
                        for sgn, nm in ((-1, "CAL_SF"), (1, "CAL_LF")):
                            legs = legs_from_entry(st, q, sgn, 168) + legs_from_entry(bkp, qbp, -sgn, 28 * 24)
                            r[f"{nm}_prints_b"] = run_legs(c, legs, S, t0, 168, q, st["legs"][0]["iv"], "D24", "TAKER", 1.0, exit_fit=fx)["net"]
            q30 = C.contracts(CAP / S0, coin)
            for sgn, nm in ((-1, "S30_S"), (1, "S30_L")):
                legs = legs_from_entry(bk, q30, sgn, 28 * 24)
                for cm, tag in ((1.0, "b"), (1.5, "x")):
                    r[f"{nm}_{tag}"] = run_legs(c, legs, S, t0, 168, q30, bk["legs"][0]["iv"], "D24", "TAKER", cm, exit_fit=fx)["net"]
                if nm == "S30_S":
                    h0 = run_legs(c, legs, S, t0, 168, q30, bk["legs"][0]["iv"], "D24", "TAKER", 1.0, exit_fit=fx)["h0"]
                    for g, m in GAPS:
                        r[f"s30s_gap{int(g * 100):+d}_iv{m}"] = K.gap_stress(legs, S0, h0, g, m)
            rows.append(r)
        # O5 pair (both coins)
        if "BTC" in per and "ETH" in per:
            r = {**base, "coin": "XA"}
            cE, SE, S0E, frE, bkE, fxE = per["ETH"]
            cB, SB, S0B, frB, bkB, fxB = per["BTC"]
            stB_pr = OB.straddle_entry(LightCtx(cB), E, S0B)
            for struct, tE, tB, nhE in (("S30", bkE, bkB, 28 * 24), ("S7", frE, frB, 168), ("S7p", frE, stB_pr, 168)):
                if tB is None or (struct == "S7p" and tB["src"] != "prints"):
                    continue
                td = nhE / 24
                qE = C.contracts(CAP / S0E, "ETH")
                qB = C.contracts(qE * unit_vega(tE, td) / unit_vega(tB, td), "BTC")
                if qE <= 0 or qB <= 0:
                    continue
                for sgn, nm in ((-1, "SE"), (1, "LE")):                 # SE = short ETH vol / long BTC vol
                    for cm, tag in (((1.0, "b"), (1.5, "x")) if struct != "S7p" else ((1.0, "b"),)):
                        a = run_legs(cE, legs_from_entry(tE, qE, sgn, nhE), SE, t0, 168, qE, tE["legs"][0]["iv"], "D24", "TAKER", cm, exit_fit=fxE)
                        b = run_legs(cB, legs_from_entry(tB, qB, -sgn, nhE), SB, t0, 168, qB, tB["legs"][0]["iv"], "D24", "TAKER", cm, exit_fit=fxB)
                        r[f"X_{struct}_{nm}_{tag}"] = a["net"] + b["net"]
                    if struct == "S30" and nm == "SE":
                        lE, lB = legs_from_entry(tE, qE, sgn, nhE), legs_from_entry(tB, qB, -sgn, nhE)
                        for g, m in GAPS:
                            r[f"xa_gap{int(g * 100):+d}_iv{m}"] = (K.gap_stress(lE, S0E, a["h0"], g, m) + K.gap_stress(lB, S0B, b["h0"], g, m))
            rows.append(r)
    return pl.DataFrame(rows, infer_schema_length=None)


# ====================================================================== fill-model validation
def fill_validation(coins: dict[str, Coin]) -> dict:
    """Bybit flow_3s (2026-11-07 ..) vs Binance 1m: the hourly 1 bp trade-through flags on common hours."""
    import duckdb

    con = duckdb.connect()
    con.sql("SET memory_limit='500MB'")
    out = {}
    for coin, c in coins.items():
        q = (f"select (epoch_ms(event_ts) // {H}) * {H} hr, arg_min(open, event_ts) o0, min(epoch_ms(event_ts)) t0, min(low) lo, max(high) hi, "
             f"count(*) n, median(spread_bps) spr from read_parquet('{(ROOT / 'data' / 'lake').as_posix()}/flow_3s/**/*.parquet', hive_partitioning=true) "
             f"where symbol = '{coin}USDT' group by 1 order by 1")
        g = pl.from_arrow(con.sql(q).arrow()).filter((pl.col("t0") - pl.col("hr") < 10_000) & (pl.col("n") >= 1000))
        by_b = (g["lo"] <= g["o0"] * (1 - K.TT_BP)).to_numpy()
        by_s = (g["hi"] >= g["o0"] * (1 + K.TT_BP)).to_numpy()
        hr = g["hr"].to_numpy().astype(np.int64)
        j = np.searchsorted(c.fb_ms, hr)
        j = np.minimum(j, len(c.fb_ms) - 1)
        ok = c.fb_ms[j] == hr
        out[coin] = {"hours": int(ok.sum()), "bybit_buy_fill": float(by_b[ok].mean()), "binance_buy_fill": float(c.fb[j][ok].mean()),
                     "agree_buy": float((by_b[ok] == c.fb[j][ok]).mean()), "bybit_sell_fill": float(by_s[ok].mean()),
                     "binance_sell_fill": float(c.fs[j][ok].mean()), "agree_sell": float((by_s[ok] == c.fs[j][ok]).mean()),
                     "bybit_median_spread_bps": float(g["spr"].median()),
                     "binance_fill_rate_all_hours": {"buy": float(c.fb.mean()), "sell": float(c.fs.mean()), "hours": int(len(c.fb))}}
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    what = argv[0] if argv else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    from ai_trader.research.optx_build import half_beta

    L = D.lake()
    beta = half_beta()
    t = time.time()
    coins = {k: Coin(k, L, beta) for k in ("BTC", "ETH")}
    print(f"inputs {time.time() - t:.0f}s", flush=True)
    info = {"generated": datetime.now(UTC).isoformat(timespec="seconds"), "cap": CAP}
    if what in ("fills", "all"):
        fv = fill_validation(coins)
        (OUT / "fills.json").write_text(json.dumps(fv, indent=1))
        print(json.dumps(fv), flush=True)
    if what in ("o35", "all"):
        dv = dvol_daily(L)
        o35_signals(coins, dv).write_parquet(OUT / "sig_o35.parquet")
        d = o35_trades(coins)
        d.write_parquet(OUT / "o35.parquet")
        info["o35_rows"] = d.height
        print(f"o35 {d.height} rows {time.time() - t:.0f}s", flush=True)
    if what in ("o12", "all"):
        d = build_o12(coins)
        d.write_parquet(OUT / "o12.parquet")
        info["o12_rows"] = d.height
        print(f"o12 {d.height} rows {time.time() - t:.0f}s", flush=True)
    p = OUT / "build_info.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(info)
    p.write_text(json.dumps(old, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
