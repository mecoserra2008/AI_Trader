"""AUD-LATCOST (TRENDCOST primary): is the entry lag of the trend sleeves free?

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name trendcost --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.trendcost.latcost test

Sample: PKTAUD's frozen WS16 stream trades (spec A and B, universe L) whose coin has Binance 1m klines and whose entry close
c has the Binance minute at c and at c + 13 min (the median hand-over). Primary y_R = side x (P_13 - entry) / (|entry -
stop| + entry x 10.8 bp) with P_13 = entry x B(c + 13 min) / B(c) (Binance closes carry the move; the Bybit entry and stop
carry the scale): the change in the trade's net R had it entered 13 minutes after the close with the same stop distance.
Per segment (llm_in_sample 2021-07-01 <= entry < 2026-07-01, clean_holdout >= 2026-07-01): TOST of |mean y_R| < 0.02 R on
an entry-day cluster bootstrap (2,000 draws), CR1 companion t(G - 1). Segment passes iff both one-sided p < 0.05;
contradicts iff the mean is beyond the bound on one side at 5 %. Supports iff both segments pass; contradicts iff either
contradicts; else inconclusive. Arms (same rule, reported): round 6's literal bound (y in sigma_4h units, |mean| < 0.02),
the lags 9 / 24 / 38 / 60 / 90 min (Binance), the paper fill (Bybit open at c + 1 h against the entry), specs, sides,
tiers, the recorded decided_at (entries at a recorded AI slot), signal exits at + 13 min (Binance) and + 60 min (Bybit).
`test` refuses before the premise passed or when the primary counts differ from the premise's (RB-1).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.trendcost import common as C
from ai_trader.research.trendcost import data as D

OFFS = (C.LAG_PRIMARY, *C.LAG_ARMS, C.LAG_PAPER)


def table(write: bool = True) -> pl.DataFrame:
    T = D.trades()
    L = D.lag_table(T, OFFS, real_posts=D.posting_all())
    if write:
        L.write_parquet(C.guard(C.OUT / "lat_table.parquet"))
    return L


def _seg(L: pl.DataFrame, g: str, cols: list[str]) -> pl.DataFrame:
    x = L.filter(pl.col("lat_seg") == g)
    for c in cols:
        x = x.filter(pl.col(c).is_finite())
    return x


def _y(x: pl.DataFrame, p0: np.ndarray, p1: np.ndarray, scale: str, exit_: bool = False) -> np.ndarray:
    """Entry (or exit) lag move from p0 to p1: in R (the relative move applied to the Bybit entry / exit price, net_r's
    denominator) or in sigma_4h units. > 0 = the late fill is dearer (exits: the sign is flipped)."""
    sgn = -1.0 if exit_ else 1.0
    if scale == "sigma":
        return sgn * C.lag_move(x["side"].to_numpy(), p0, p1, x["sigma4"].to_numpy())
    ref = (x["exit"] if exit_ else x["entry"]).to_numpy()
    den = np.abs(x["entry"].to_numpy() - x["stop"].to_numpy()) + x["entry"].to_numpy() * C.C_RT
    return sgn * x["side"].to_numpy() * ref * (p1 / p0 - 1.0) / den


def _tost(x: pl.DataFrame, y: np.ndarray, scale: str, seed: int) -> dict:
    return C.tost(y, x["eday"].to_numpy(), C.TOST_R if scale == "R" else C.TOST_SIGMA, seed=seed)


def arm_bin(L: pl.DataFrame, g: str, off: int, seed: int, extra=None, scale: str = "R") -> dict:
    x = _seg(L, g, ["b0", f"b{off}"])
    if extra is not None:
        x = x.filter(extra)
    p0, p1 = x["b0"].to_numpy(), x[f"b{off}"].to_numpy()
    r = _tost(x, _y(x, p0, p1, scale), scale, seed)
    r["mean_bp_signed"] = float(np.mean(x["side"].to_numpy() * np.log(p1 / p0)) * 1e4) if x.height else None
    return r


def arm_paper(L: pl.DataFrame, g: str, seed: int, scale: str = "R") -> dict:
    x = _seg(L, g, ["y_open60"])
    p0, p1 = x["entry"].to_numpy(), x["y_open60"].to_numpy()
    r = _tost(x, _y(x, p0, p1, scale), scale, seed)
    r["mean_bp_signed"] = float(np.mean(x["side"].to_numpy() * np.log(p1 / p0)) * 1e4) if x.height else None
    return r


def arm_post(L: pl.DataFrame, g: str, seed: int, scale: str = "R") -> dict:
    x = _seg(L, g, ["b0", "b_post"])
    if x.height < 2:
        return {"n": x.height}
    r = _tost(x, _y(x, x["b0"].to_numpy(), x["b_post"].to_numpy(), scale), scale, seed)
    r["post_lag_min_median"] = float(x["post_lag_min"].median())
    return r


def arm_exit(L: pl.DataFrame, g: str, which: str, seed: int, scale: str = "R") -> dict:
    """Signal exits sent after the close (the harness's rule exit at prepare; the paper book fills it at the next 1h open)."""
    if which == "bin13":
        x = _seg(L, g, ["xb0", f"xb{C.LAG_PRIMARY}"]).filter(pl.col("why") == "signal")
        p0, p1 = x["xb0"].to_numpy(), x[f"xb{C.LAG_PRIMARY}"].to_numpy()
    else:
        x = _seg(L, g, ["xy_close0", "xy_open60"]).filter(pl.col("why") == "signal")
        p0, p1 = x["xy_close0"].to_numpy(), x["xy_open60"].to_numpy()
    return _tost(x, _y(x, p0, p1, scale, exit_=True), scale, seed)


def test() -> dict:
    pr = C.gate()
    L = table()
    res: dict = {"bound_R": C.TOST_R, "bound_sigma_arm": C.TOST_SIGMA, "lag_primary_min": C.LAG_PRIMARY, "segments": {}}
    for i, g in enumerate(("IS", "HO")):
        s0 = C.SEED + 100 * (i + 1)
        t = arm_bin(L, g, C.LAG_PRIMARY, s0)
        want = pr["d_counts"][g][f"bin_{C.LAG_PRIMARY}"]
        if t["n"] != want:
            raise SystemExit(f"RB-1: {g} primary n {t['n']} differs from the premise's {want}")
        t["segment_verdict"] = "supports" if t["pass"] else "contradicts" if t["contra"] else "inconclusive"
        sn = pr["f_sanity"][g]
        t["bound_bp_median"], t["bound_sigma_median"] = sn["R_bound_bp_median"], sn["R_bound_in_sigma_median"]
        arms = {"sigma_13_round6": arm_bin(L, g, C.LAG_PRIMARY, s0 + 1, scale="sigma")}
        for j, o in enumerate((*C.LAG_ARMS, C.LAG_PAPER)):
            arms[f"bin_{o}"] = arm_bin(L, g, o, s0 + 2 + j)
        arms["paper_bybit_60"] = arm_paper(L, g, s0 + 10)
        arms["paper_bybit_60_sigma"] = arm_paper(L, g, s0 + 11, scale="sigma")
        arms["spec_A"] = arm_bin(L, g, C.LAG_PRIMARY, s0 + 13, pl.col("spec") == "A")
        arms["spec_B"] = arm_bin(L, g, C.LAG_PRIMARY, s0 + 14, pl.col("spec") == "B")
        arms["long"] = arm_bin(L, g, C.LAG_PRIMARY, s0 + 15, pl.col("side") == 1)
        arms["short"] = arm_bin(L, g, C.LAG_PRIMARY, s0 + 16, pl.col("side") == -1)
        for k, tier in enumerate(("liquid", "mid", "illiquid")):
            arms[f"tier_{tier}"] = arm_bin(L, g, C.LAG_PRIMARY, s0 + 17 + k, pl.col("tier") == tier)
        arms["real_decided_at"] = arm_post(L, g, s0 + 20)
        arms["exit_signal_bin13"] = arm_exit(L, g, "bin13", s0 + 21)
        arms["exit_signal_bybit60"] = arm_exit(L, g, "bybit60", s0 + 22)
        if g == "IS":
            x = _seg(L, g, ["b0", f"b{C.LAG_PRIMARY}"]).with_columns(pl.from_epoch("entry_ms", time_unit="ms").dt.year().alias("yr"))
            x = x.with_columns(pl.Series("y", _y(x, x["b0"].to_numpy(), x[f"b{C.LAG_PRIMARY}"].to_numpy(), "R")))
            arms["by_year"] = {str(k): {"n": v.height, "mean": float(v["y"].mean())} for (k,), v in x.group_by("yr", maintain_order=True)}
        t["arms"] = arms
        res["segments"][g] = t
    S = res["segments"]
    res["segment_verdicts"] = {g: S[g]["segment_verdict"] for g in S}
    res["pass"] = all(S[g]["pass"] for g in S)
    res["contra"] = any(S[g]["contra"] for g in S)
    res["verdict"] = "supports" if res["pass"] else "contradicts" if res["contra"] else "inconclusive"
    res["decisive_p"] = max(S[g]["p_tost"] for g in S)
    res["decisive_p_analytic"] = max(S[g]["p_tost_analytic"] for g in S)
    C.save("res_lat.json", res)
    return res


def main(argv: list[str]) -> None:
    if argv and argv[0] == "test":
        r = test()
        print(json.dumps(C.jsonable({k: r[k] for k in ("segment_verdicts", "verdict", "decisive_p", "decisive_p_analytic")}), indent=1))
        for g, s in r["segments"].items():
            print(g, {k: s[k] for k in ("n", "G", "mean", "se_cr1", "lo90", "hi90", "p_tost", "p_tost_analytic", "p_contra")})


if __name__ == "__main__":
    main(sys.argv[1:])
