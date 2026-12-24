"""TCAL analysis (block TCAL, research/hypotheses_pending/TCAL.yaml, registered 048d031).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tcal.analyse calib   -> data/research/tcal/{panel.parquet, calib.json, half_model.json}
    ... build   -> data/research/tcal/{b7_cal, b7_orig2020, b1_cal, e7_cal, b7_mk}.parquet
    ... fom     -> data/research/tcal/fom.parquet
    ... run     -> data/research/tcal/results.json

Tardis-derived files stay under data/ (licence: no redistribution; the repo is public). Reports carry aggregates only.
Quote panel: hours 00 / 04 / 08 / 12 / 16 / 20 UTC of each first-of-month day (memory bound), the prevailing book at each hour START (bid_start / ask_start, coin units) x the OPTX perp-splice open of that hour
(S); F = S exp(b tau), b = the day's SVI iv_basis_ann_30; mid IV by vectorised bisection of Black-76 on the USD mid.
Research / paper only; options are not authorised live.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research import optx_core as C
from ai_trader.research.optw1 import run as RN
from ai_trader.research.optw1.build import CAP, CUT, ROOT

TQ = ROOT / "data" / "research" / "tardis_deribit"
OUT = ROOT / "data" / "research" / "tcal"
MONTHS = {m: i + 1 for i, m in enumerate(("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"))}
TEN_B = ((0, 2.0, "t<=2d"), (2.0, 10.0, "t3-10d"), (10.0, 45.0, "t11-45d"), (45.0, 1e9, "t>45d"))
DEL_B = ((0.40, 0.61, "d40-60"), (0.25, 0.40, "d25-40"), (0.10, 0.25, "d10-25"), (0.0, 0.10, "d<10"))
N_DSR = 455
VAR_SR_W = 0.025444442623533226          # OPTW1 cross-section of weekly IS Sharpes (results.json)


# ====================================================================== helpers
def ncdf(x):
    from scipy.special import ndtr

    return ndtr(x)


def b76_vec(F, K, s, T, call):
    v = s * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    c = F * ncdf(d1) - K * ncdf(d1 - v)
    return np.where(call, c, c - (F - K))


def iv_vec(price, F, K, T, call, lo=0.01, hi=6.0, it=60):
    """Bisection IV; NaN when the price is outside the no-arbitrage band."""
    intrinsic = np.where(call, np.maximum(F - K, 0), np.maximum(K - F, 0))
    upper = np.where(call, F, K)
    ok = (price > intrinsic + 1e-12) & (price < upper) & (T > 0)
    a, b = np.full(price.shape, lo), np.full(price.shape, hi)
    for _ in range(it):
        m = 0.5 * (a + b)
        pm = b76_vec(F, K, m, T, call)
        up = pm > price
        b = np.where(up, m, b)
        a = np.where(up, a, m)
    return np.where(ok, 0.5 * (a + b), np.nan)


def delta_vec(F, K, s, T, call):
    v = s * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    return np.where(call, ncdf(d1), ncdf(d1) - 1)


def parse_symbols(sym: pl.Series) -> pl.DataFrame:
    p = sym.str.split("-")
    d = pl.DataFrame({"symbol": sym, "coin": p.list.get(0), "exp_s": p.list.get(1), "strike": p.list.get(2), "cp": p.list.get(3)})
    d = d.filter(pl.col("coin").is_in(["BTC", "ETH"]) & pl.col("cp").is_in(["C", "P"]) & (p.list.len() == 4))
    rows = []
    for s_ in d["exp_s"].to_list():
        try:
            rows.append(date(2000 + int(s_[-2:]), MONTHS[s_[-5:-2]], int(s_[:-5])))
        except (KeyError, ValueError):
            rows.append(None)
    return d.with_columns(pl.Series("expiry", rows, dtype=pl.Date), pl.col("strike").cast(pl.Float64, strict=False)).drop_nulls(["expiry", "strike"])


def perp_open(coin: str) -> dict[int, float]:
    from ai_trader.research import optx_data as D

    h = D.perp_hourly(coin)
    return dict(zip(h["ms"].to_list(), h["open"].to_list(), strict=True))


_SVI: dict = {}


def svi_daily(coin: str) -> pl.DataFrame:
    if coin in _SVI:
        return _SVI[coin]
    import duckdb

    con = duckdb.connect()
    con.sql("SET memory_limit='200MB'")
    con.sql("SET threads=1")
    q = (f"select event_ts::date d, series_id, value from read_parquet('{(ROOT / 'data' / 'lake').as_posix()}/alt_series/source=deribit_svi/**/*.parquet', "
         f"hive_partitioning=true) where entity = '{coin}' and series_id in ('iv_atm_7', 'iv_atm_30', 'iv_basis_ann_30')")
    a = pl.from_arrow(con.sql(q).arrow())
    w = a.pivot(on="series_id", index="d", values="value", aggregate_function="last").sort("d")
    med = []
    vals = w["iv_atm_30"].to_numpy()
    for i in range(len(vals)):
        h = vals[max(0, i - 365): i]
        med.append(float(np.median(h)) if len(h) >= 90 else float("nan"))
    _SVI[coin] = w.with_columns(pl.Series("atm30_med365", med))
    return _SVI[coin]


def vol_half_model(beta, mid, S, K, dte, iv):
    mny = np.minimum(np.abs(np.log(K / S)), C.HALF_MNY_MAX)
    d = np.clip(dte, 1.0, C.HALF_DTE_MAX)
    share = np.exp(beta[0] + beta[1] * mny + beta[2] * np.log(d) + beta[3] * np.log(np.maximum(iv, 0.05)))
    tick = np.where(mid / S >= 0.005, 0.0005, 0.0001)
    return np.maximum(share * mid, 0.5 * tick * S)


# ====================================================================== calibration panel
def panel() -> pl.DataFrame:
    from ai_trader.research.optx_build import half_beta

    beta = half_beta()
    files = sorted((TQ / "quotes").glob("*.parquet"))
    po = {c: perp_open(c) for c in ("BTC", "ETH")}
    sv = {c: svi_daily(c) for c in ("BTC", "ETH")}
    out = []
    for f in files:
        day = date.fromisoformat(f.stem)
        q = pl.read_parquet(f, columns=["hour", "symbol", "bid_start", "ask_start", "bid_amt_start", "ask_amt_start", "n", "rel_med", "spr_med"])
        q = q.filter(pl.col("bid_start").is_not_null() & pl.col("ask_start").is_not_null() & (pl.col("ask_start") > pl.col("bid_start"))
                     & (pl.col("bid_start") > 0))
        ps = parse_symbols(q["symbol"].unique())
        q = q.filter((pl.col("hour") % 4) == 0)              # hours 00 / 04 / 08 / 12 / 16 / 20 UTC (memory; 08:00 included)
        q = q.join(ps, on="symbol").with_columns((pl.col("hour") * 3_600_000).alias("ms"))
        q = q.filter(pl.col("ms") >= int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000))
        for coin in ("BTC", "ETH"):
            d = q.filter(pl.col("coin") == coin)
            if d.height == 0:
                continue
            S = np.array([po[coin].get(m, np.nan) for m in d["ms"].to_list()])
            s_row = sv[coin].filter(pl.col("d") <= day).tail(1)
            b = float(s_row["iv_basis_ann_30"][0]) if s_row.height and s_row["iv_basis_ann_30"][0] is not None else 0.0
            a30 = float(s_row["iv_atm_30"][0]) if s_row.height else float("nan")
            m365 = float(s_row["atm30_med365"][0]) if s_row.height else float("nan")
            exp_ms = np.array([int(datetime(e.year, e.month, e.day, 8, tzinfo=UTC).timestamp() * 1000) for e in d["expiry"].to_list()])
            T = (exp_ms - d["ms"].to_numpy()) / 86_400_000 / 365.0
            F = S * np.exp(b * T)
            K = d["strike"].to_numpy().astype(float)
            call = (d["cp"] == "C").to_numpy()
            bid, ask = d["bid_start"].to_numpy() * S, d["ask_start"].to_numpy() * S
            mid = 0.5 * (bid + ask)
            iv = iv_vec(mid, F, K, T, call)
            ivb = iv_vec(bid, F, K, T, call)
            dl = np.abs(delta_vec(F, K, np.where(np.isfinite(iv), iv, 0.5), T, call))
            hq = 0.5 * (ask - bid)
            hm = vol_half_model(beta, mid, S, K, T * 365, np.where(np.isfinite(iv), iv, 0.5))
            out.append(d.select("symbol", "coin", "expiry", "strike", "cp", "ms", "hour", "bid_start", "ask_start", "bid_amt_start", "ask_amt_start")
                       .with_columns(pl.lit(day).alias("day"), pl.Series("S", S), pl.Series("F", F), pl.Series("dte", T * 365), pl.Series("iv", iv),
                                     pl.Series("iv_bid", ivb), pl.Series("absdelta", dl), pl.Series("mid", mid), pl.Series("half_q", hq),
                                     pl.Series("half_volx", hm), pl.lit(a30).alias("svi_atm30"), pl.lit(m365).alias("svi_atm30_med365")))
    P = pl.concat(out).filter(pl.col("S").is_not_nan() & (pl.col("dte") > 0.02) & (pl.col("dte") <= 400))
    P = P.with_columns(pl.when(pl.col("svi_atm30") > pl.col("svi_atm30_med365")).then(pl.lit("ivhi")).otherwise(pl.lit("ivlo")).alias("regime"),
                       (pl.col("ms") // 3_600_000 % 24).alias("hod"))
    tb = pl.lit(None, pl.Utf8)
    for lo, hi, nm in TEN_B:
        tb = pl.when((pl.col("dte") > lo) & (pl.col("dte") <= hi)).then(pl.lit(nm)).otherwise(tb)
    db = pl.lit(None, pl.Utf8)
    for lo, hi, nm in DEL_B:
        db = pl.when((pl.col("absdelta") >= lo) & (pl.col("absdelta") < hi)).then(pl.lit(nm)).otherwise(db)
    return P.with_columns(tb.alias("tenor"), db.alias("dbucket"))


def btc_prints_hour(days: list[date]) -> pl.DataFrame:
    """BTC print aggregates (data/research/options) for the instrument-hours of the given days."""
    from ai_trader.research.vols_study import OPT

    out = []
    for d in days:
        f = OPT / f"btc_{d:%Y-%m}.parquet"
        if not f.exists():
            continue
        h0 = datetime(d.year, d.month, d.day, tzinfo=UTC)
        x = (pl.scan_parquet(f).filter((pl.col("hour") >= h0) & (pl.col("hour") < h0 + timedelta(days=1)))
             .select("instrument", "hour", "n", "mad_mark", "last_index", "min_price", "max_price").collect())
        out.append(x)
    if not out:
        return pl.DataFrame()
    x = pl.concat(out)
    return x.with_columns((pl.col("hour").dt.epoch("ms")).alias("ms")).rename({"instrument": "symbol"}).drop("hour")


def day_cluster(df: pl.DataFrame, col: str) -> dict:
    g = df.group_by("day").agg(pl.col(col).median().alias("m")).drop_nulls()
    x = g["m"].to_numpy()
    if len(x) < 3:
        return {"n_days": int(len(x)), "mean": float(np.mean(x)) if len(x) else float("nan")}
    se = np.std(x, ddof=1) / math.sqrt(len(x))
    t = float(np.mean(x) / se) if se > 0 else float("nan")
    from scipy.stats import t as tdist

    return {"n_days": int(len(x)), "mean": float(np.mean(x)), "t": t, "p2": float(2 * (1 - tdist.cdf(abs(t), len(x) - 1))), "n_rows": int(df.height)}


def calib() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "panel.parquet").exists():
        raise SystemExit("run `analyse panel` first (separate process, memory)")
    keep = ["symbol", "coin", "expiry", "strike", "cp", "ms", "day", "S", "F", "dte", "iv", "iv_bid", "absdelta", "mid", "half_q",
            "half_volx", "regime", "hod", "tenor", "dbucket", "bid_start", "ask_start"]
    P = pl.read_parquet(OUT / "panel.parquet", columns=keep)
    R: dict = {"rows": P.height, "days": P["day"].n_unique(), "first_day": str(P["day"].min()), "last_day": str(P["day"].max())}
    P = P.filter(pl.col("iv").is_not_nan() & pl.col("tenor").is_not_null() & pl.col("dbucket").is_not_null())
    P = P.with_columns((pl.col("half_q") / pl.col("half_volx")).log().alias("lr_volx"), (pl.col("half_q") / pl.col("mid")).alias("rel_half"))
    # proxy (BTC prints) on matching instrument-hours: prints in hour h vs the book at the start of hour h
    pr = btc_prints_hour(sorted(P["day"].unique().to_list()))
    Pb = P.filter(pl.col("coin") == "BTC").join(pr, on=["symbol", "ms"], how="left")
    tick = pl.when(pl.col("mad_mark").is_not_null()).then(pl.max_horizontal(pl.col("mad_mark") * pl.col("last_index"),
                                                                                  pl.when(pl.col("mid") / pl.col("S") >= 0.005).then(0.0005).otherwise(0.0001) * 0.5 * pl.col("S")))
    Pb = Pb.with_columns(tick.alias("half_proxy")).with_columns((pl.col("half_q") / pl.col("half_proxy")).log().alias("lr_proxy"))
    # H-TCAL-1 tables
    t1 = {}
    for coin in ("BTC", "ETH"):
        d = P.filter(pl.col("coin") == coin)
        t1[coin] = {"all": {**day_cluster(d, "lr_volx"), "rel_half_median": float(d["rel_half"].median())},
                    "hour08": day_cluster(d.filter(pl.col("hod") == 8), "lr_volx")}
        for (tn, dbk, rg), g in d.group_by("tenor", "dbucket", "regime"):
            t1[coin][f"{tn}|{dbk}|{rg}"] = {**day_cluster(g, "lr_volx"), "rel_half_median": float(g["rel_half"].median())}
        for (tn, dbk), g in d.group_by("tenor", "dbucket"):
            t1[coin][f"{tn}|{dbk}|all"] = {**day_cluster(g, "lr_volx"), "rel_half_median": float(g["rel_half"].median())}
    pp = Pb.filter(pl.col("lr_proxy").is_not_nan() & pl.col("lr_proxy").is_not_null())
    t1["BTC_vs_proxy"] = {"all": day_cluster(pp, "lr_proxy")}
    for (tn, dbk), g in pp.group_by("tenor", "dbucket"):
        t1["BTC_vs_proxy"][f"{tn}|{dbk}"] = day_cluster(g, "lr_proxy")
    R["H-TCAL-1"] = t1
    # calibrated model per coin on IS days (dte >= 0.25)
    models = {}
    for coin in ("BTC", "ETH"):
        d = P.filter((pl.col("coin") == coin) & (pl.col("dte") >= 0.25))
        mny = np.minimum(np.abs(np.log(d["strike"].to_numpy() / d["S"].to_numpy())), 0.5)
        X = np.column_stack([np.ones(d.height), mny, np.log(np.clip(d["dte"].to_numpy(), 0.25, 120)), np.log(np.clip(d["iv"].to_numpy(), 0.1, 3.0))])
        y = np.log(d["rel_half"].to_numpy())
        isd = np.array([x < CUT for x in d["day"].to_list()])
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        b = np.linalg.lstsq(X[ok & isd], y[ok & isd], rcond=None)[0]
        e = y - X @ b
        r2 = lambda m: float(1 - np.var(e[m]) / np.var(y[m]))  # noqa: E731
        models[coin] = {"beta": b.tolist(), "cols": ["const", "min(|ln K/S|, 0.5)", "ln clip(dte, 0.25, 120)", "ln clip(iv, 0.1, 3)"],
                        "n_is": int((ok & isd).sum()), "r2_is": r2(ok & isd), "r2_ho": r2(ok & ~isd) if (ok & ~isd).any() else None,
                        "mean_err_ho": float(np.mean(e[ok & ~isd])) if (ok & ~isd).any() else None}
    (OUT / "half_model.json").write_text(json.dumps(models, indent=1))
    R["calibrated_model"] = models
    # H-TCAL-2 fill rates (BTC, days with prints)
    fp = Pb.filter(pl.col("day") <= date(2026, 11, 1))
    fp = fp.with_columns((pl.col("max_price").fill_null(-1) >= pl.col("ask_start")).alias("f_ask"),
                         (pl.col("min_price").fill_null(1e9) <= pl.col("bid_start")).alias("f_bid"),
                         (pl.col("max_price").fill_null(-1) >= (pl.col("bid_start") + pl.col("ask_start")) / 2).alias("f_mid_sell"),
                         pl.col("n").is_not_null().alias("printed"))
    t2 = {"all": {k: float(fp[k].mean()) for k in ("f_ask", "f_bid", "f_mid_sell", "printed")}, "n": fp.height}
    for (tn, dbk), g in fp.group_by("tenor", "dbucket"):
        t2[f"{tn}|{dbk}"] = {k: float(g[k].mean()) for k in ("f_ask", "f_bid", "f_mid_sell", "printed")} | {"n": g.height}
    t2["hour08"] = {k: float(fp.filter(pl.col("hod") == 8)[k].mean()) for k in ("f_ask", "f_bid", "f_mid_sell")}
    R["H-TCAL-2"] = t2
    del Pb, pp, fp, pr
    import gc

    gc.collect()
    # H-TCAL-3 SVI vs quoted ATM IV at 08:00
    R["H-TCAL-3"] = svi_bias(P)
    R["H-TCAL-3"]["validation_options_chain"] = chain_validation(P)
    (OUT / "calib.json").write_text(json.dumps(R, indent=1, default=str))
    return R


def atm_term(d: pl.DataFrame, use: str = "iv") -> dict[float, float]:
    """ATM IV per expiry (dte -> mean of call / put IV at the strike nearest F with both legs two-sided)."""
    out = {}
    for e, g in d.group_by("expiry"):
        F = float(g["F"].median())
        both = g.group_by("strike").agg(pl.col("cp").n_unique().alias("k"), pl.col(use).mean().alias("v")).filter((pl.col("k") == 2) & pl.col("v").is_not_nan())
        if both.height == 0:
            continue
        r = both.with_columns((pl.col("strike") / F).log().abs().alias("dist")).sort("dist").row(0, named=True)
        if r["dist"] > 0.05:
            continue
        out[float(g["dte"].median())] = r["v"]
    return out


def interp(term: dict[float, float], t: float) -> float:
    ts = sorted(term)
    lo = [x for x in ts if x <= t]
    hi = [x for x in ts if x >= t]
    if not lo or not hi:
        return float("nan")
    a, b = lo[-1], hi[0]
    if a == b:
        return term[a]
    w = (t - a) / (b - a)
    tv = (1 - w) * term[a] ** 2 * a + w * term[b] ** 2 * b
    return math.sqrt(tv / t)


def svi_bias(P: pl.DataFrame) -> dict:
    sv = {c: svi_daily(c) for c in ("BTC", "ETH")}
    rows = []
    for (coin, day), g in P.filter(pl.col("hod") == 8).group_by("coin", "day"):
        tm, tb = atm_term(g, "iv"), atm_term(g, "iv_bid")
        s = sv[coin].filter(pl.col("d") == day)
        if s.height == 0:
            continue
        for ten in (7, 30):
            q, qb = interp(tm, ten), interp(tb, ten)
            sv_ = float(s[f"iv_atm_{ten}"][0])
            rows.append({"coin": coin, "day": day, "tenor": ten, "svi": sv_, "mid": q, "bid": qb})
    d = pl.DataFrame(rows).drop_nulls().filter(pl.col("mid").is_not_nan())
    d = d.with_columns(((pl.col("svi") - pl.col("mid")) * 100).alias("gap_mid"), ((pl.col("svi") - pl.col("bid")) * 100).alias("gap_bid"))
    d.write_parquet(OUT / "svi_bias.parquet")
    out = {}
    for (coin, ten), g in d.group_by("coin", "tenor"):
        x = g["gap_mid"].to_numpy()
        xb = g["gap_bid"].drop_nans().to_numpy()
        se = np.std(x, ddof=1) / math.sqrt(len(x))
        from scipy.stats import t as tdist

        tt = float(np.mean(x) / se)
        out[f"{coin}_{ten}d"] = {"n_days": int(len(x)), "gap_vs_mid_mean": float(np.mean(x)), "t": tt,
                                 "p2": float(2 * (1 - tdist.cdf(abs(tt), len(x) - 1))), "gap_vs_bid_mean": float(np.mean(xb)) if len(xb) else None,
                                 "per_year": {int(y[0]): float(gg["gap_mid"].mean()) for y, gg in g.with_columns(pl.col("day").dt.year().alias("y")).group_by("y")}}
    return out


def chain_validation(P: pl.DataFrame) -> dict:
    out = {}
    for f in sorted((TQ / "options_chain").glob("*.parquet")):
        day = date.fromisoformat(f.stem)
        c = pl.read_parquet(f).with_columns(((pl.col("hour") + 1) * 3_600_000).alias("ms"))      # end of hour h = start of h+1
        c = c.filter(pl.col("bid_iv").is_not_null() & pl.col("ask_iv").is_not_null() & (pl.col("bid_iv") > 0))
        j = P.filter(pl.col("day") == day).join(c.select("symbol", "ms", "bid_iv", "ask_iv", "mark_iv"), on=["symbol", "ms"], how="inner")
        j = j.filter(pl.col("absdelta").is_between(0.2, 0.6) & (pl.col("dte") > 2))
        if j.height == 0:
            continue
        diff = j["iv"] * 100 - (j["bid_iv"] + j["ask_iv"]) / 2
        out[str(day)] = {"n": j.height, "mean_diff_vol_pts": float(diff.mean()), "median_abs_diff": float(diff.abs().median()),
                         "mark_minus_mid_tardis": float((j["mark_iv"] - (j["bid_iv"] + j["ask_iv"]) / 2).mean())}
    return out


# ====================================================================== re-priced books (H-TCAL-4)
def cal_half(model: dict, mid: float, S: float, K: float, dte: float, iv: float) -> float:
    b = model["beta"]
    mny = min(abs(math.log(K / S)), 0.5)
    share = math.exp(b[0] + b[1] * mny + b[2] * math.log(min(max(dte, 0.25), 120)) + b[3] * math.log(min(max(iv, 0.1), 3.0)))
    tick = 0.0005 if mid / S >= 0.005 else 0.0001
    return max(share * mid, 0.5 * tick * S)


def patched(models: dict, mode: str, eth_gap: dict | None = None, half_mult: float = 1.0):
    """Context: patch volx_data.print_entry (B1 / B7 prints) and, for mode 'eth', optx_build.straddle_entry for ETH."""
    import contextlib

    from ai_trader.research import optx_build as OB
    from ai_trader.research import volx_data as VD

    @contextlib.contextmanager
    def ctx():
        orig_pe, orig_st = VD.print_entry, OB.straddle_entry

        def pe(entry, expiry):
            r = orig_pe(entry, expiry)
            if r is None or mode == "orig":
                return r
            dte = (expiry - entry).days - (r.get("hour", 8) - 8) / 24
            for cp in "CP":
                r[f"half_{cp}"] = half_mult * cal_half(models["BTC"], r[f"mid_{cp}"], r["S0"], r["K"], dte, r["iv"])
            return r

        def st(c, E, S0p):
            e = orig_st(c, E, S0p)
            if mode == "eth" and c.coin == "ETH" and e is not None and e["src"] == "svi":
                g = eth_gap.get(E.year if E < CUT else "HO", eth_gap.get("all", 0.0)) / 100
                legs = []
                for lg in e["legs"]:
                    iv = max(lg["iv"] - g, 0.05)
                    mid = C.b76(e["S0"], lg["K"], iv, 7 / C.YEAR, lg["cp"])
                    legs.append({**lg, "iv": iv, "mid": mid, "half": cal_half(models["ETH"], mid, e["S0"], lg["K"], 7, iv)})
                e = {**e, "legs": legs}
            return e

        VD.print_entry = pe
        OB.straddle_entry = st
        try:
            yield
        finally:
            VD.print_entry, OB.straddle_entry = orig_pe, orig_st

    return ctx()


def build() -> None:
    from ai_trader.research import optx_data as D
    from ai_trader.research.optw1 import build as B
    from ai_trader.research.optx_build import half_beta

    models = json.loads((OUT / "half_model.json").read_text())
    cal = json.loads((OUT / "calib.json").read_text())
    L = D.lake()
    coins = {k: B.Coin(k, L, half_beta()) for k in ("BTC", "ETH")}
    fcs = {k: B.forecasts(k) for k in coins}
    # ETH SVI bias per year (IS days) for 4e
    sb = pl.read_parquet(OUT / "svi_bias.parquet").filter((pl.col("coin") == "ETH") & (pl.col("tenor") == 7))
    sbi = sb.filter(pl.col("day") < CUT)
    eth_gap = {int(y[0]): float(g["gap_mid"].mean()) for y, g in sbi.with_columns(pl.col("day").dt.year().alias("y")).group_by("y")}
    eth_gap["HO"] = float(sbi["gap_mid"].mean())
    eth_gap["all"] = eth_gap["HO"]
    # maker entry expected-value half multiplier (4f): p = sell-at-ask fill rate in the ATM 3-10d bucket at 08:00 -> half x (1 - 2p)
    p = cal["H-TCAL-2"].get("t3-10d|d40-60", {}).get("f_ask", 0.0)
    plan = {
        "b7_cal": ("cal", "B7", "BTC", D.fridays(date(2020, 1, 3), B.LAST_FRI), 1.0),
        "b7_orig2020": ("orig", "B7", "BTC", D.fridays(date(2020, 1, 3), date(2020, 12, 31)), 1.0),
        "b1_cal": ("cal", "B1", "BTC", [B.B1_FIRST + timedelta(days=i) for i in range((B.B1_LAST - B.B1_FIRST).days + 1)], 1.0),
        "e7_cal": ("eth", "E7", "ETH", D.fridays(B.O12_FIRST_FRI, B.LAST_FRI), 1.0),
        "b7_mk": ("cal", "B7", "BTC", D.fridays(B.O12_FIRST_FRI, B.LAST_FRI), 1.0 - 2 * p),
    }
    info = {"eth_gap": eth_gap, "maker_p_fill": p}
    for name, (mode, cell, coin, days, hm) in plan.items():
        rows = []
        with patched(models, mode, eth_gap, hm):
            for E in days:
                r = B.o12_entry(coins[coin], cell, E, fcs[coin])
                if r is not None:
                    rows.append(r)
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(OUT / f"{name}.parquet")
        info[name] = len(rows)
        print(name, len(rows), flush=True)
    (OUT / "build_info.json").write_text(json.dumps(info, indent=1, default=str))


# ====================================================================== H-TCAL-5 first-of-month at real quotes
def fom() -> pl.DataFrame:
    from ai_trader.research import optx_data as D
    from ai_trader.research.optw1 import build as B
    from ai_trader.research.optx_build import half_beta

    P = pl.read_parquet(OUT / "panel.parquet").filter(pl.col("hod") == 8)
    L = D.lake()
    coins = {k: B.Coin(k, L, half_beta()) for k in ("BTC", "ETH")}
    rows = []
    for (coin, day), g in P.group_by("coin", "day"):
        g = g.filter(pl.col("iv").is_not_nan() & (pl.col("expiry").dt.weekday() == 5))
        if g.height == 0:
            continue
        exps = sorted(set(g["expiry"].to_list()))
        ex = min(exps, key=lambda e: abs((e - day).days - 28))
        if abs((ex - day).days - 28) > 10:
            continue
        ge = g.filter(pl.col("expiry") == ex)
        c = coins[coin]
        t0 = D.ms_of(day)
        days_to = (ex - day).days
        S = c.path(t0, days_to)
        if S is None:
            continue
        S0 = float(S[0])
        F = float(ge["F"].median())
        both = ge.group_by("strike").agg(pl.col("cp").n_unique().alias("k")).filter(pl.col("k") == 2)["strike"].to_numpy()
        if len(both) == 0:
            continue
        Katm = float(both[np.argmin(np.abs(np.log(both / F)))])
        nh = days_to * 24

        def leg(K, cp):
            r = ge.filter((pl.col("strike") == K) & (pl.col("cp") == cp)).row(0, named=True)
            return {"cp": cp, "K": K, "iv": r["iv"], "bid": r["bid_start"] * S0, "ask": r["ask_start"] * S0, "mid": r["mid"] / r["S"] * S0}

        st = [leg(Katm, "C"), leg(Katm, "P")]
        calls = ge.filter((pl.col("cp") == "C") & (pl.col("strike") > F)).with_columns((pl.col("absdelta") - 0.25).abs().alias("dd")).sort("dd")
        puts = ge.filter((pl.col("cp") == "P") & (pl.col("strike") < F)).with_columns((pl.col("absdelta") - 0.25).abs().alias("dd")).sort("dd")
        sg = [leg(float(calls["strike"][0]), "C"), leg(float(puts["strike"][0]), "P")] if calls.height and puts.height else None
        q = C.contracts(CAP / S0, coin)
        if q <= 0:
            continue

        def vega(lgs):
            return sum(C.b76_vega(S0, lg["K"], lg["iv"], days_to / C.YEAR) for lg in lgs)

        rec = {"coin": coin, "entry": day, "expiry": ex, "dte": days_to, "S0": S0, "K_atm": Katm, "iv_atm": float(np.mean([x["iv"] for x in st])),
               "segment": "llm_in_sample" if day < CUT else "clean_holdout"}
        for nm, lgs, qq in (("ST", st, q), ("SG", sg, C.contracts(q * vega(st) / vega(sg), coin) if sg else 0)):
            if lgs is None or qq <= 0:
                continue
            for px in ("bid", "mid"):
                legs = [{"cp": lg["cp"], "K": lg["K"], "iv": lg["iv"], "mid": lg[px], "half": 0.0, "q": -qq, "exp_h": nh, "S0": S0} for lg in lgs]
                r = B.run_legs(c, legs, S, t0, nh, qq, rec["iv_atm"], "D24", "TAKER", 1.0)
                rec[f"{nm}_{px}"] = r["net"]
            rec[f"{nm}_half_cost_pct"] = qq * sum(lg["mid"] - lg["bid"] for lg in lgs) / CAP * 100
        rows.append(rec)
    d = pl.DataFrame(rows).sort("coin", "entry")
    d.write_parquet(OUT / "fom.parquet")
    print(d.group_by("coin").len())
    return d


# ====================================================================== statistics
def wk(df: pl.DataFrame, col: str, mask, weeks):
    return RN.weekly(df, col, mask, weeks)


def run() -> dict:
    from ai_trader.research.vols_study import deflated_sharpe, nw_mean, p_one

    R: dict = {"N_dsr": N_DSR}
    o12 = pl.read_parquet(RN.OUT / "o12.parquet")
    b7c = pl.read_parquet(OUT / "b7_cal.parquet")
    b7o20 = pl.read_parquet(OUT / "b7_orig2020.parquet")
    b1c = pl.read_parquet(OUT / "b1_cal.parquet")
    e7c = pl.read_parquet(OUT / "e7_cal.parquet")
    b7m = pl.read_parquet(OUT / "b7_mk.parquet")

    def dsr(x, w):
        m = np.array([q < CUT for q in w]) & np.isfinite(x)
        return deflated_sharpe(x[m], N_DSR, VAR_SR_W, 52).get("dsr")

    def pack(x, w, extra=None):
        st = RN.stats(x, w)
        return {"stats": st, "tier": RN.tier3a(st), "dsr": dsr(x, w), "tails": RN.tails(x, w), "per_year": RN.per_year(np.nan_to_num(x), w), **(extra or {})}

    # 4a: H-OPTX-1 replica 2020+ (cal) vs proxy (2020 orig rows + o12 B7 2021+)
    w = RN.fridays(date(2020, 1, 3), b7c["week"].max())
    xa = wk(b7c, "short_D24_TAKER_b", np.ones(b7c.height, bool), w)
    prox = pl.concat([b7o20.select(o12.filter(pl.col("cell") == "B7").columns), o12.filter(pl.col("cell") == "B7")], how="diagonal_relaxed")
    xp = wk(prox, "short_D24_TAKER_b", np.ones(prox.height, bool), w)
    R["H-TCAL-4a"] = pack(xa, w, {"proxy_same_trades": RN.stats(xp, w), "cal_minus_proxy": RN.stats(xa - xp, w),
                                  "x15": RN.stats(wk(b7c, "short_D24_TAKER_x", np.ones(b7c.height, bool), w), w)})
    # 4b / 4c headlines with calibrated rows (signals unchanged: print IV)
    for hid, cell, frame in (("H-TCAL-4b", "B7", b7c.filter(pl.col("entry") >= date(2021, 1, 8))), ("H-TCAL-4c", "B1", b1c)):
        f = pl.concat([o12.filter(pl.col("cell") != cell), frame.select(o12.columns)], how="vertical_relaxed")
        sig = RN.o1_signals(f)
        d = sig[cell]
        weeks = RN.cell_weeks(d)
        x, info = RN.o1_variant(d, weeks, "M2", "dm", 0.25, "short")
        x15, _ = RN.o1_variant(d, weeks, "M2", "dm", 0.25, "short", "x")
        sig0 = RN.o1_signals(o12)
        x0, _ = RN.o1_variant(sig0[cell], RN.cell_weeks(sig0[cell]), "M2", "dm", 0.25, "short")
        R[hid] = pack(x, weeks, {"x15": RN.stats(x15, weeks), "proxy_registered": RN.stats(x0, RN.cell_weeks(sig0[cell])), **info})
    # 4d always-on B7 maker hedge (2021+)
    f = b7c.filter(pl.col("entry") >= date(2021, 1, 8))
    w = RN.cell_weeks(f)
    x = wk(f, "short_D24_MCHASE_b", np.ones(f.height, bool), w)
    R["H-TCAL-4d"] = pack(x, w, {"x15": RN.stats(wk(f, "short_D24_MCHASE_x", np.ones(f.height, bool), w), w),
                                 "proxy_registered": RN.stats(wk(o12.filter(pl.col("cell") == "B7"), "short_D24_MCHASE_b",
                                                                 np.ones(o12.filter(pl.col("cell") == "B7").height, bool), w), w)})
    # 4e ETH (model-dependent)
    f = pl.concat([o12.filter(pl.col("cell") != "E7"), e7c.select(o12.columns)], how="vertical_relaxed")
    sig = RN.o1_signals(f)
    d = sig["E7"]
    weeks = RN.cell_weeks(d)
    xh, info = RN.o1_variant(d, weeks, "M2", "dm", 0.25, "short")
    xao = wk(e7c, "short_D24_MCHASE_b", np.ones(e7c.height, bool), weeks)
    R["H-TCAL-4e"] = {"headline": pack(xh, weeks, info), "always_on_maker": pack(xao, weeks), "label": "MODEL-DEPENDENT"}
    # 4f info
    w = RN.cell_weeks(b7m)
    R["H-TCAL-4f"] = {"stats": RN.stats(wk(b7m, "short_D24_MCHASE_b", np.ones(b7m.height, bool), w), w),
                      "maker_p_fill": json.loads((OUT / "build_info.json").read_text())["maker_p_fill"]}
    # 5 first-of-month at real quotes (monthly)
    fm = pl.read_parquet(OUT / "fom.parquet")
    t5 = {}
    for coin in ("BTC", "ETH"):
        for nm in ("ST", "SG"):
            g = fm.filter((pl.col("coin") == coin) & pl.col(f"{nm}_bid").is_not_null())
            rec = {}
            for segn, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
                gg = g.filter(pl.col("segment") == seg)
                x = gg[f"{nm}_bid"].to_numpy() / CAP * 100
                xm = gg[f"{nm}_mid"].to_numpy() / CAP * 100
                r = nw_mean(x, 2) if len(x) >= 5 else {"n": len(x), "mean": float(np.mean(x)) if len(x) else float("nan"), "t": float("nan")}
                rec[segn] = {**r, "p": p_one(r.get("t", float("nan"))), "p_neg": p_one(r.get("t", float("nan")), "lt"),
                             "mean_at_mid": float(np.mean(xm)) if len(xm) else float("nan"),
                             "spread_cost_pct": float(gg[f"{nm}_half_cost_pct"].mean()) if gg.height else float("nan")}
            rec["tier"] = RN.tier3a({"IS": rec["IS"], "HO": rec["HO"]})
            x = g[f"{nm}_bid"].to_numpy() / CAP * 100
            rec["worst"] = float(x.min()) if len(x) else None
            rec["per_year"] = {int(y[0]): float(gg[f"{nm}_bid"].mean() / CAP * 100) for y, gg in g.with_columns(pl.col("entry").dt.year().alias("y")).group_by("y")}
            t5[f"{coin}_{nm}"] = rec
    R["H-TCAL-5"] = t5
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=str))
    return R


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "run"
    if cmd == "panel":
        OUT.mkdir(parents=True, exist_ok=True)
        P = panel()
        P.write_parquet(OUT / "panel.parquet", compression="zstd")
        print(P.shape, P["day"].n_unique())
    elif cmd == "calib":
        r = calib()
        print(json.dumps({k: r[k] for k in ("rows", "days", "first_day", "last_day", "calibrated_model")}, default=str))
    elif cmd == "build":
        build()
    elif cmd == "fom":
        fom()
    else:
        r = run()
        print(json.dumps(r, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
