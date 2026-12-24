"""H-OPTW1-F8 / F7: forward PAPER read of the frozen OPTW1 O2 walk-forward holdout pick (registered with the OPTW1 results).
Research / paper only: options are not authorised live. Public market data only (Deribit public REST, Bybit public REST, Binance
public klines); no API keys, no orders, no account calls; every fill is simulated.

Book (frozen = the O2 walk-forward pick at the last IS refit, O2_G_E7_BAND10_MSKIP), USD 250k notional:
  - Friday 08:00 UTC: signal s = ln(IV^2 x 7/365 / (7 x F24)), IV = ATM vol of Thursday's 08:00 SVI fit at 8 days (lake
    alt_series deribit_svi, the fit-noise rule), F24 = frozen RVX-M2 24h ridge (data/models/optw1/m2_24h.json, final refit on
    all labels by 2026-12-18 21:00) on the last 48 hourly Binance-1m RVs of ETHUSDT; s_dm = s - median(the previous 52 s; seeded
    with the backtest's walk-forward values). If s_dm > 0.25: paper-SELL the next-Friday ETH ATM straddle (listed strike nearest
    the index) at the live best bids, q = floor(250k / index) ETH. Else flat for the week.
  - Hourly: BAND10 delta hedge on the Bybit ETHUSDT perp (portfolio delta at the entry mark IV, sticky strike). Two books
    run side by side on identical option legs:
      MSKIP (primary): post-only at the touch (the hour's first Bybit 1m open); filled iff that hour's Bybit 1m low (buy) /
        high (sell) trades through by >= 1 bp; maker fee 2 bp; unfilled orders are dropped and the next hourly check retries.
      TAKER (H-OPTW1-7 forward): the same checks executed at the touch with 5.5 bp + 2 bp.
    The expiry unwind posts the same way; an unfilled unwind is crossed as taker at the next hourly open.
  - Expiry Friday 08:00: settle at the Deribit delivery price; delivery fee on ITM legs; Bybit funding accrued.
Every action is logged with the live bid / ask / mark and the model price (SVI smile + VOLX half-spread model) for the cost check.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw1.forward freeze     (once; builds m2_24h.json)
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw1.forward cycle [--dry-run]  (idempotent per hour)
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw1.forward status | read

Starting it is the user's / desk's decision (not in scripts/ops/desk_start.sh). Week 1 = the first Friday 08:00 cycle after the
start. State: data/research/optw1/forward/{state.json, weeks.jsonl, log.jsonl}. Load: ~6 GETs on Fridays 08:00, 2-3 per hour
while a position is open.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research import optx_core as C

ROOT = Path(__file__).resolve().parents[4]
FWD = ROOT / "data" / "research" / "optw1" / "forward"
MODEL = ROOT / "data" / "models" / "optw1" / "m2_24h.json"
CAP = 250_000.0
COIN = "ETH"
SYM = "ETHUSDT"
H_MS = 3_600_000
M1 = 60_000
TT = 1e-4
TAKER, MAKER = 7.5e-4, 2.0e-4
BAND = 0.10
C_THR = 0.25
N_MED, NEED_MED = 52, 26
BN_H = 50


# ====================================================================== pure logic (tested offline)
def signal(iv_sig: float, f24: float, hist: list[float]) -> dict:
    s = math.log(iv_sig ** 2 * 7 / 365.0 / (7.0 * f24))
    h = [x for x in hist[-N_MED:] if x is not None and math.isfinite(x)]
    s_dm = s - float(np.median(h)) if len(h) >= NEED_MED else float("nan")
    return {"s": s, "s_dm": s_dm, "on": bool(math.isfinite(s_dm) and s_dm > C_THR), "n_hist": len(h)}


def book_delta(legs: dict, q: float, S: float, tau_days: float) -> float:
    """Delta (ETH) of the short straddle: legs {cp: {K, iv}}."""
    return sum(-q * C.b76_delta(S, lg["K"], lg["iv"], max(tau_days, 0.0) / C.YEAR, cp) for cp, lg in legs.items())


def band_order(delta: float, h: float, q: float) -> float:
    """Signed hedge trade (ETH) the BAND10 rule asks for, 0 if inside the band."""
    tgt = C.hedge_round(-delta, COIN)
    if abs(-delta - h) > max(BAND * q, C.HEDGE_STEP[COIN]) and abs(tgt - h) >= C.HEDGE_STEP[COIN] / 2:
        return tgt - h
    return 0.0


def maker_filled(dq: float, o0: float, lo: float, hi: float) -> bool:
    return (lo <= o0 * (1 - TT)) if dq > 0 else (hi >= o0 * (1 + TT))


def book_value(b: dict, S: float) -> float:
    """Hedge P&L so far (cash + position marked at S) net of fees and funding."""
    return b["cash"] + b["pos"] * S - b["fees"] - b["funding"]


# ====================================================================== public data
class Feed:
    def __init__(self):
        from ai_trader.research.optx_forward import PublicFeed

        self.pf = PublicFeed()

    def bybit_1m(self, start: int, end: int) -> list[tuple[int, float, float, float]]:
        from ai_trader.research.optx_forward import BYBIT, _get

        r = _get(BYBIT + "kline", {"category": "linear", "symbol": SYM, "interval": "1", "start": start, "end": end - 1, "limit": 1000})
        rows = r.get("result", {}).get("list") or []
        return sorted((int(x[0]), float(x[1]), float(x[2]), float(x[3])) for x in rows if start <= int(x[0]) < end)

    def f24(self, origin: int, model: dict) -> float:
        from ai_trader.research import rvx_forward as RF

        http = RF.Http()
        hb = origin - BN_H * H_MS
        c1 = RF.binance_1m(http, SYM, hb - M1, origin)
        rv_bn = RF.hourly_rv(c1, M1, hb, BN_H, 57)
        X = RF.features(origin, np.full(BN_H, np.nan), rv_bn)
        x = X["M2"]
        if not np.isfinite(x).all():
            return float("nan")
        m = float(x @ np.array(model["b"]))
        return math.exp(m + model["s2"] / 2)

    def thursday_fit_iv(self, thu: date) -> float:
        from ai_trader.research import optx_data as D
        from ai_trader.storage.lake import Lake

        L = Lake()
        a = L.read_asof("alt_series", datetime.now(UTC), symbols=[COIN], filters={"source": "deribit_svi"},
                        columns=["series_id", "event_ts", "value"])
        a = a.filter((a["event_ts"].dt.date() == thu) & a["series_id"].is_in(D.SVI_SERIES))
        f = {r["series_id"].replace("iv_", ""): float(r["value"]) for r in a.iter_rows(named=True)}
        if len(f) < len(D.SVI_SERIES):
            return float("nan")
        return C.smile_points(f, 8)[1]


# ====================================================================== state
def _load(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def _append(p: Path, row: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def _new_book() -> dict:
    return {"pos": 0.0, "cash": 0.0, "fees": 0.0, "funding": 0.0, "pending": None, "n_maker": 0, "n_taker": 0, "n_drop": 0}


def _hour_bar(feed: Feed, hr: int) -> tuple[float, float, float] | None:
    bars = feed.bybit_1m(hr, hr + H_MS)
    if not bars or bars[0][0] != hr:
        return None
    return bars[0][1], min(b[3] for b in bars), max(b[2] for b in bars)


def cycle(now: datetime | None = None, feed: Feed | None = None, dry_run: bool = False) -> dict:
    now = now or datetime.now(UTC)
    feed = feed or Feed()
    st = _load(FWD / "state.json", None)
    if st is None:
        seed = _load(MODEL, {}).get("s_hist_seed", [])
        st = {"started": now.isoformat(), "book": "O2_G_E7_BAND10_MSKIP", "s_hist": seed, "position": None, "last_hour": None,
              "decided": []}
    hr = int(now.timestamp() * 1000) // H_MS * H_MS
    if st["last_hour"] == hr:
        return {"now": now.isoformat(), "actions": ["already ran this hour"]}
    acts = []
    pos = st["position"]
    if pos is not None:
        # 1. resolve last hour's maker order (MSKIP) from that hour's Bybit 1m bars
        b = pos["books"]["MSKIP"]
        if b["pending"] is not None:
            p = b["pending"]
            bar = _hour_bar(feed, p["hour"])
            if bar is not None and maker_filled(p["dq"], bar[0], bar[1], bar[2]):
                b["pos"] += p["dq"]
                b["cash"] -= p["dq"] * p["px"]
                b["fees"] += MAKER * abs(p["dq"]) * p["px"]
                b["n_maker"] += 1
                acts.append({"maker_fill": p})
            elif p.get("must_close"):
                o_now = _hour_bar(feed, hr)
                px = o_now[0] if o_now else p["px"]
                b["pos"] += p["dq"]
                b["cash"] -= p["dq"] * px
                b["fees"] += TAKER * abs(p["dq"]) * px
                b["n_taker"] += 1
                acts.append({"chased_unwind": p, "px": px})
            else:
                b["n_drop"] += 1
                acts.append({"maker_drop": p})
            b["pending"] = None
        bar_now = _hour_bar(feed, hr)
        S = bar_now[0] if bar_now else feed.pf.perp(COIN)
        # 2. funding since the last accrual
        fu = feed.pf.funding(COIN, pos["funding_ms"] + 1, int(now.timestamp() * 1000))
        for ts, rt in fu:
            for bk in pos["books"].values():
                bk["funding"] += bk["pos"] * S * rt
            pos["funding_ms"] = ts
        exp_ms = pos["expiry_ms"]
        if hr >= exp_ms:
            if pos.get("S_T") is None:
                pos["S_T"] = feed.pf.delivery_price(COIN, pos["expiry_day"]) or feed.pf.index(COIN)
            done = True
            for nm, bk in pos["books"].items():
                if abs(bk["pos"]) > 0 and bk["pending"] is None:
                    if nm == "TAKER":
                        bk["cash"] += bk["pos"] * S
                        bk["fees"] += TAKER * abs(bk["pos"]) * S
                        bk["pos"] = 0.0
                    else:
                        bk["pending"] = {"hour": hr, "dq": -bk["pos"], "px": S, "must_close": True}
                        done = False
            if done:
                ST = pos["S_T"]
                q = pos["q"]
                pay = sum(max(ST - lg["K"], 0.0) if cp == "C" else max(lg["K"] - ST, 0.0) for cp, lg in pos["legs"].items())
                deliv = sum(C.delivery_fee(ST, max(ST - lg["K"], 0.0) if cp == "C" else max(lg["K"] - ST, 0.0)) for cp, lg in pos["legs"].items())
                prem = sum(lg["bid"] - lg["fee"] for lg in pos["legs"].values())
                opt = q * (prem - pay - deliv)
                res = {"week": pos["entry_day"], "on": True, "S_T": ST, "option_usd": opt,
                       "real_cost_usd": q * sum(lg["real_cost"] for lg in pos["legs"].values()),
                       "model_cost_usd": q * sum(lg["model_cost"] for lg in pos["legs"].values())}
                for nm, bk in pos["books"].items():
                    res[f"net_pct_{nm}"] = (opt + book_value(bk, 0.0)) / CAP * 100
                    res[f"hedge_{nm}"] = {k: bk[k] for k in ("cash", "fees", "funding", "n_maker", "n_taker", "n_drop")}
                if not dry_run:
                    _append(FWD / "weeks.jsonl", res)
                acts.append({"settled": res})
                st["position"] = None
                pos = None
        else:
            tau = (exp_ms - hr) / 86_400_000
            dl = book_delta(pos["legs"], pos["q"], S, tau)
            for nm, bk in pos["books"].items():
                dq = band_order(dl, bk["pos"], pos["q"])
                if dq == 0:
                    continue
                if nm == "TAKER":
                    bk["pos"] += dq
                    bk["cash"] -= dq * S
                    bk["fees"] += TAKER * abs(dq) * S
                    bk["n_taker"] += 1
                else:
                    bk["pending"] = {"hour": hr, "dq": dq, "px": S}
                acts.append({"hedge_order": nm, "dq": dq, "S": S})
    # 3. Friday 08:00 decision
    today = now.date()
    if pos is None and today.weekday() == 4 and now.hour == 8 and today.isoformat() not in st["decided"]:
        model = _load(MODEL, None)
        if model is None:
            acts.append({"skip": "no frozen m2_24h.json (run freeze)"})
        else:
            iv_sig = feed.thursday_fit_iv(today - timedelta(days=1))
            f24 = feed.f24(hr, model)
            if not (math.isfinite(iv_sig) and math.isfinite(f24) and f24 > 0):
                acts.append({"skip": "no signal", "iv_sig": iv_sig, "f24": f24})
                st["decided"].append(today.isoformat())
                if not dry_run:
                    _append(FWD / "weeks.jsonl", {"week": today.isoformat(), "on": False, "why": "no signal", "net_pct_MSKIP": 0.0, "net_pct_TAKER": 0.0})
            else:
                sg = signal(iv_sig, f24, st["s_hist"])
                st["s_hist"].append(sg["s"])
                st["decided"].append(today.isoformat())
                row = {"week": today.isoformat(), "iv_sig": iv_sig, "f24": f24, **sg}
                if not sg["on"]:
                    if not dry_run:
                        _append(FWD / "weeks.jsonl", {**row, "net_pct_MSKIP": 0.0, "net_pct_TAKER": 0.0})
                    acts.append({"flat": row})
                else:
                    from ai_trader.research.optx_forward import entry_legs, pick_straddle

                    idx = feed.pf.index(COIN)
                    exp_dt = now.replace(hour=8, minute=0, second=0, microsecond=0) + timedelta(days=7)
                    pk = pick_straddle(feed.pf.instruments(COIN), idx, int(exp_dt.timestamp() * 1000))
                    beta = json.loads((ROOT / "data" / "research" / "volx" / "half_model.json").read_text())["beta"]
                    legs = entry_legs({"C": feed.pf.ticker(pk[0]), "P": feed.pf.ticker(pk[1])}, pk[2], idx, beta) if pk else None
                    if legs is None or not all(lg["has_bid"] for lg in legs.values()):
                        acts.append({"skip": "no listed straddle / no bid", **row})
                        if not dry_run:
                            _append(FWD / "weeks.jsonl", {**row, "on": False, "why": "no bid", "net_pct_MSKIP": 0.0, "net_pct_TAKER": 0.0})
                    else:
                        q = C.contracts(CAP / idx, COIN)
                        bar_now = _hour_bar(feed, hr)
                        S = bar_now[0] if bar_now else feed.pf.perp(COIN)
                        pos = {"entry_day": today.isoformat(), "expiry_day": exp_dt.date().isoformat(), "expiry_ms": int(exp_dt.timestamp() * 1000),
                               "q": q, "S0": idx, "legs": legs, "instruments": list(pk[:2]), "signal": row,
                               "books": {"MSKIP": _new_book(), "TAKER": _new_book()}, "funding_ms": int(now.timestamp() * 1000), "S_T": None}
                        dl = book_delta(legs, q, S, 7.0)
                        for nm, bk in pos["books"].items():
                            dq = C.hedge_round(-dl, COIN)
                            if nm == "TAKER":
                                bk["pos"], bk["cash"], bk["fees"], bk["n_taker"] = dq, -dq * S, TAKER * abs(dq) * S, 1
                            elif dq != 0:
                                bk["pending"] = {"hour": hr, "dq": dq, "px": S}
                        st["position"] = pos
                        acts.append({"open": {"K": pk[2], "q": q, "bids": {c: lg["bid"] for c, lg in legs.items()},
                                              "marks": {c: lg["mark"] for c, lg in legs.items()}, **row}})
    st["last_hour"] = hr
    out = {"now": now.isoformat(), "actions": acts}
    if not dry_run:
        FWD.mkdir(parents=True, exist_ok=True)
        (FWD / "state.json").write_text(json.dumps(st, indent=1, default=str))
        _append(FWD / "log.jsonl", out)
    return out


def read() -> dict:
    """Registered read after 26 Friday decisions: weekly net % of 250k (flat weeks = 0), NW t lag 4."""
    from ai_trader.research.vols_study import nw_mean, p_one

    p = FWD / "weeks.jsonl"
    wk = [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
    out = {"weeks": len(wk), "traded": sum(1 for w in wk if w.get("on"))}
    for nm in ("MSKIP", "TAKER"):
        x = np.array([w.get(f"net_pct_{nm}", 0.0) for w in wk], float)
        out[nm] = nw_mean(x, 4) if len(x) >= 5 else {"n": len(x)}
    tr = [w for w in wk if w.get("on") and "net_pct_MSKIP" in w]
    if len(tr) >= 3:
        d = np.array([w["net_pct_MSKIP"] - w["net_pct_TAKER"] for w in tr])
        out["maker_minus_taker"] = nw_mean(d, 4) if len(d) >= 5 else {"n": len(d), "mean": float(d.mean())}
        rc = sum(w["real_cost_usd"] for w in tr)
        mc = sum(w["model_cost_usd"] for w in tr)
        out["cost_ratio_real_over_model"] = rc / mc if mc else None
    m = out["MSKIP"]
    if len(wk) >= 26 and np.isfinite(m.get("t", np.nan)):
        cr = out.get("cost_ratio_real_over_model")
        sup = m["mean"] > 0 and m["t"] >= 1.04 and (cr is not None and cr <= 1.5)
        con = m["mean"] < 0 and m["t"] <= -1.04
        out["verdict_week26"] = "supports" if sup else ("contradicts" if con else "inconclusive")
        out["p_one"] = p_one(m["t"])
    else:
        out["verdict_week26"] = "pending (< 26 Friday decisions)"
    return out


def status() -> dict:
    st = _load(FWD / "state.json", {})
    return {"started": st.get("started"), "open": st.get("position") is not None, "decided": st.get("decided", [])[-5:], "read": read()}


# ====================================================================== freeze (one-off)
def freeze() -> dict:
    """Final-refit RVX-M2 24h pooled ridge (rvx_run pass-A Gram on the RELX-R2b panel, labels by 2026-12-18 21:00), plus the
    E7 s history seed (the backtest's walk-forward s for the last 52 Friday entries)."""
    import gc

    import polars as pl

    from ai_trader.research import rvx_core as K
    from ai_trader.research import rvx_run as R

    cal = R.Cal()
    gram = None
    rows = 0
    for i, s in enumerate(R.symbols()):
        a = R.load_sym(s)
        if a is None:
            continue
        d = R.sym_design(a, 24, cal)
        ok = d["ok"]
        if ok.any():
            X = d["X"]["M2"][ok]
            if gram is None:
                gram = K.Gram(X.shape[1])
            gram.add(X, d["y"][ok], d["bucket"][ok])
            rows += int(ok.sum())
        del a, d
        gc.collect()
        if i % 20 == 0:
            print(f"freeze {i} {s} rows {rows}", flush=True)
    final_month = int(K.month_index(np.array([R.AS_OF]))[0]) + 1
    f = K.fit_at(gram, final_month, ridge=True, min_rows=10_000)
    o12 = pl.read_parquet(ROOT / "data" / "research" / "optw1" / "o12.parquet").filter(pl.col("cell") == "E7").sort("entry")
    s = (o12["lniv2tau"] - o12["F_M2"].log()).to_numpy().astype(float)
    ent = o12["entry"].to_list()
    seed = [float(x) for x in s if np.isfinite(x)][-N_MED:]
    out = {"block": "OPTW1", "model": "RVX M2 pooled ridge (48 hourly ln Binance-1m RV lags + 23 hod), horizon 24 h, final refit",
           "as_of_ms": int(R.AS_OF), "rows": rows, "columns": ["1"] + [f"lbn{j}" for j in range(K.NLAG)] + [f"hod{j}" for j in range(1, 24)],
           "b": np.asarray(f["b"]).tolist(), "s2": float(f["s2"]), "alpha": f["alpha"], "n": float(f["n"]),
           "s_hist_seed": seed, "s_hist_seed_last_entry": str(ent[-1]), "frozen_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    MODEL.write_text(json.dumps(out, indent=1))
    return {k: v for k, v in out.items() if k not in ("b", "s_hist_seed")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cycle", "status", "read", "freeze"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "cycle":
        r = cycle(dry_run=a.dry_run)
    elif a.cmd == "freeze":
        r = freeze()
    elif a.cmd == "read":
        r = read()
    else:
        r = status()
    print(json.dumps(r, default=str, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
