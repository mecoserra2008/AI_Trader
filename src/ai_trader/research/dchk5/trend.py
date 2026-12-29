"""D-PEG-1 and D-KILL-1: the H-WS16-15 monitor's peg alert and mean kill rule (agent/trend_sleeves.py, read-only)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.dchk5 import common as C

ROOT = C.ROOT
PEG_DIR = ROOT / "data" / "research" / "costaud" / "meas" / "full" / "peg4h"
SPLIT_MS = C.ms(C.utc(2026, 12, 1))


def p_alert(p: float, n: int, rate: float, nmin: int) -> float:
    """P(fills / n < rate) for n >= nmin checks with fill probability p (peg_stats: alert iff f + u >= nmin and rate < thr)."""
    if n < nmin:
        return 0.0
    k = math.ceil(rate * n) - 1          # largest f with f / n < rate
    return float(stats.binom.cdf(k, n, p))


def d_peg_1() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    rows = []
    for s in TS.UNIVERSE_L:
        f = PEG_DIR / f"{s}.parquet"
        if not f.is_file():
            rows.append({"symbol": s, "status": "no COSTAUD peg4h file"})
            continue
        d = pl.read_parquet(f).filter(pl.col("cov") >= TS.PEG_MIN_COVERAGE)
        r = {"symbol": s, "n": d.height, "fill": float(d["filled"].mean()) if d.height else None}
        for lab, x in (("nov", d.filter(pl.col("t") < SPLIT_MS)), ("dec", d.filter(pl.col("t") >= SPLIT_MS))):
            r[f"n_{lab}"], r[f"fill_{lab}"] = x.height, (float(x["filled"].mean()) if x.height else None)
        r["p_alert_n20"] = p_alert(r["fill"], 20, TS.PEG_ALERT_RATE, TS.PEG_ALERT_MIN) if r["fill"] is not None else None
        rows.append(r)
    ok = [r for r in rows if r.get("fill") is not None]
    pbar = float(np.mean([r["fill"] for r in ok]))
    pool = {n: p_alert(pbar, n, TS.PEG_ALERT_RATE, TS.PEG_ALERT_MIN) for n in (20, 50, 100)}
    flaw = [r["symbol"] for r in ok if r["fill"] >= TS.PEG_ALERT_RATE and r["p_alert_n20"] > 0.05]
    mon = C.read_json(ROOT / "data" / "models" / "risk" / "trend_sleeves" / "monitor.json") or {}
    act = {k: v.get("peg") for k, v in (mon.get("last") or {}).items()}
    return {"result": "mismatch" if flaw or pool[20] > 0.05 else "match", "bug": False, "design_flaw": bool(flaw),
            "PEG_ALERT_RATE": TS.PEG_ALERT_RATE, "PEG_ALERT_MIN": TS.PEG_ALERT_MIN, "alert_scope": "pooled per sleeve over all coins (trend_sleeves.py:541-545, :587)",
            "coins": rows, "pooled_equal_weight_fill": pbar, "pooled_p_alert": pool, "coins_with_fill_ge_0p70_and_p_alert_n20_gt_5pct": flaw,
            "min_fill_coin": min(ok, key=lambda r: r["fill"])["symbol"] if ok else None, "monitor_peg_now": act}


def historical_stream() -> dict[str, list[float]]:
    from ai_trader.agent import trend_sleeves as TS

    st = TS.stream(TS.FORWARD_START, peg=None, start=C.utc(2019, 1, 1), walk_start=None)
    return {k: [float(t["R"]) for t in v["closed"]] for k, v in st.items()} | {"_errors": {k: v["errors"] for k, v in st.items()}}


def d_kill_1(R: dict) -> dict:
    from ai_trader.agent import trend_sleeves as TS

    out = {"result": "descriptive", "bug": False, "KILL_MEAN_N": TS.KILL_MEAN_N, "KILL_MEAN_R": TS.KILL_MEAN_R, "sleeves": {}}
    rng = np.random.default_rng(C.SEED)
    n = TS.KILL_MEAN_N
    for k, r in R.items():
        if k.startswith("_"):
            continue
        r = np.asarray(r, float)
        if len(r) < 30:
            out["sleeves"][k] = {"n": int(len(r))}
            continue
        sd = float(r.std(ddof=1))
        se = sd / math.sqrt(n)
        z = r - r.mean()
        row = {"n_hist_trades": int(len(r)), "hist_mean": float(r.mean()), "hist_sd": sd, "hist_skew": float(stats.skew(r)),
               "normal": {f"P_kill_given_{m:+.2f}": float(stats.norm.cdf((TS.KILL_MEAN_R - m) / se)) for m in (0.10, 0.0, -0.10, -0.30)}}
        boot = {}
        for m in (0.10, 0.0, -0.10, -0.30):
            draws = rng.choice(z, size=(20_000, n), replace=True).mean(axis=1) + m
            boot[f"P_kill_given_{m:+.2f}"] = float((draws < TS.KILL_MEAN_R).mean())
        row["bootstrap"] = boot
        row["P_no_kill_given_-0.10"] = {"normal": 1 - row["normal"]["P_kill_given_-0.10"], "bootstrap": 1 - boot["P_kill_given_-0.10"]}
        out["sleeves"][k] = row
    out["stream_errors"] = R.get("_errors")
    return out
