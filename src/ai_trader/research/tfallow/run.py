"""TFALLOW run (block rules as registered; RB-1 gate on premise.json).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name tfallow --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tfallow.run disc|gtrail|all

MEC-TFPERP-DISC: QQQ (ext raw 1d) vs QQQUSDT (lake 1h + eq/klines), 'weekday' rows, ex-dividend days out; llm_in_sample row
= IS (2026-05-07 .. 06-30), clean_holdout row = HO (2026-07-01 .. 12-22), each by stats.disc_test. Reported arms (no verdict
weight): Monday (weekend) rows, post-holiday rows, all kinds, ex-dividend days kept, the QQQ 1h bars (09:30 open / 15:30
close), the adjusted QQQ dailies, the ideation's parts A / B and the holdout halves, IWM / TLT (cotx adjusted) and NVDA (ext
1h) pairs, the perp's exact pre-open price (flow_3s, last 3 s close before 09:30 ET) on the days it exists, and the residual
allowance (G_etf, G_res, G_fit; sqrt(1 + G / (k^2 H))).

OSA-GTRAIL-ETF: eras A (2001-2012 quarters) and B (2013 .. 2025Q2) by stats.gt_test with the premise's registered design
bias; gap (2025Q3 .. 2026Q2) and HO (2026Q3, Q4) reported. Arms: no bias correction; trailing 126 and 504 days; the
'worst level' estimator max(G_trail, G_exp).
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST


def _slim(r: dict) -> dict:
    keep = ("n", "b", "a", "r2", "b5_boot", "b95_boot", "r2_lb90_boot", "r2_ub90_boot", "se_b_nw", "verdict", "cal")
    return {k: r.get(k) for k in keep}


def _seg(P: pl.DataFrame, lo: str, hi: str, seed: int, full: bool = True) -> dict:
    S = DA.seg_rows(P, lo, hi)
    if not S.height:
        return {"n": 0, "verdict": "inconclusive"}
    x, g, oc = S["x"].to_numpy(), S["g"].to_numpy(), S["oc"].to_numpy()
    W = C.stationary_counts(len(x), C.N_BOOT if full else 500, seed) if len(x) >= 2 else None
    if len(x) >= C.MIN_DAYS:
        r = ST.disc_test(x, g, W=W, seed=seed)
    elif len(x) > 2:
        r = {**ST.ols(x, g), "verdict": "inconclusive", "why": f"{len(x)} rows < {C.MIN_DAYS}"}
    else:
        r = {"n": len(x), "verdict": "inconclusive"}
    r = r if full else _slim(r)
    r["first"], r["last"] = S["ds"].min(), S["ds"].max()
    if len(x) > 2:
        r["residual"] = ST.residual_g(g, x, oc, W)
    return r


def disc() -> dict:
    C.gate()
    out: dict = {"segments": {}, "arms": {}}
    P = DA.panel(*C.PAIR, "ext1d", "2026-05-01", "2026-12-23")
    U = DA.usable(P)
    for i, (s, (lo, hi)) in enumerate(C.SEGS.items()):
        out["segments"][s] = _seg(U, lo, hi, C.SEED + 10 + i)
        r = out["segments"][s]
        C.log("disc", s, r["n"], r.get("b"), r.get("r2"), r["verdict"])
    vi, vh = out["segments"]["IS"]["verdict"], out["segments"]["HO"]["verdict"]
    out["llm_in_sample"] = {"verdict": vi, "decisive_p": out["segments"]["IS"].get("cal", {}).get("p_decisive")}
    out["clean_holdout"] = {"verdict": vh, "decisive_p": out["segments"]["HO"].get("cal", {}).get("p_decisive")}
    out["strict_both_support"] = bool(vi == "supports" and vh == "supports")
    A = out["arms"]
    full = (C.SEGS["IS"][0], C.SEGS["HO"][1])
    A["monday_rows"] = {s: _seg(DA.usable(P, ("monday",)), lo, hi, C.SEED + 30, False) for s, (lo, hi) in {**C.SEGS, "all": full}.items()}
    A["post_holiday_rows"] = _seg(DA.usable(P, ("post_holiday",)), *full, C.SEED + 31, False)
    A["all_kinds"] = {s: _seg(DA.usable(P, ("weekday", "monday", "post_holiday")), lo, hi, C.SEED + 32, False) for s, (lo, hi) in C.SEGS.items()}
    A["exdiv_kept"] = {s: _seg(DA.usable(P, ("weekday", "monday", "post_holiday"), exdiv=True), lo, hi, C.SEED + 33, False) for s, (lo, hi) in C.SEGS.items()}
    P1 = DA.usable(DA.panel("QQQ", "QQQUSDT", "ext1h", "2026-05-01", "2026-12-23"))
    A["qqq_1h_bars"] = {s: _seg(P1, lo, hi, C.SEED + 34, False) for s, (lo, hi) in C.SEGS.items()}
    Pc = DA.usable(DA.panel("QQQ", "QQQUSDT", "cotx", "2026-05-01", "2026-12-23"))
    A["qqq_adjusted"] = {s: _seg(Pc, lo, hi, C.SEED + 35, False) for s, (lo, hi) in C.SEGS.items()}
    A["parts"] = {s: _seg(U, lo, hi, C.SEED + 36, False) for s, (lo, hi) in C.ARM_SEGS.items()}
    src = {"IWM": "cotx", "TLT": "cotx", "NVDA": "ext1h"}
    for etf, perp in C.ARM_PAIRS.items():
        Pa = DA.panel(etf, perp, src[etf], "2026-05-01", "2026-12-23")
        A[f"pair_{etf}"] = {s: _seg(DA.usable(Pa), lo, hi, C.SEED + 37, False) for s, (lo, hi) in {**C.SEGS, "all": full}.items()}
        A[f"pair_{etf}"]["flat_bar_share"] = float(Pa["n_flat"].sum() / max(Pa["n_win"].sum(), 1))
    # the perp's exact pre-open price (flow_3s) on the days it exists: x3 = x + u3
    from ai_trader.research.tflong import common as TC

    F = DA.flow_preopen(C.PAIR[1])
    F = F.filter(pl.Series([TC.nyse_day(d) for d in F["ds"].to_list()], dtype=pl.Boolean)) if F.height else F
    J = DA.usable(P, ("weekday", "monday", "post_holiday")).join(F.select("ds", "u3"), on="ds", how="inner") if F.height else pl.DataFrame()
    if J.height > 2:
        x, x3, g = J["x"].to_numpy(), (J["x"] + J["u3"]).to_numpy(), J["g"].to_numpy()
        A["exact_preopen_flow3s"] = {"days": J.height, "first": J["ds"].min(), "last": J["ds"].max(), "x_0900": ST.ols(x, g), "x_0929_57": ST.ols(x3, g),
                                     "res_share_0900": float(((g - x) ** 2).sum() / (g ** 2).sum()), "res_share_0929_57": float(((g - x3) ** 2).sum() / (g ** 2).sum()),
                                     "median_abs_g_minus_x3_bp": float(np.median(np.abs(g - x3)) * 1e4)}
    C.save("res_disc.json", out)
    return out


def gtrail() -> dict:
    pr = C.gate()
    bias = pr["gt_bias"]
    out: dict = {"segments": {}, "arms": {}, "quarters": {}}
    D = DA.gt_days()
    for e, (lo, hi) in C.GT_SEGS.items():
        Q = DA.gt_quarters(D["days"], lo, hi)
        S = ST.gt_series(D["a"], D["b"], Q)
        r = ST.gt_test(S["e_trail"], S["e_exp"], bias=bias[e], min_q=C.GT_MIN_Q if e in ("A", "B") else 1)
        if e not in ("A", "B"):
            r["verdict_rule"] = r["verdict"]
            r["verdict"] = "inconclusive"          # reported segments (fewer than 20 quarters): no verdict weight
        out["segments"][e] = r
        out["quarters"][e] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in S.items()}
        arms = {"no_bias_correction": ST.gt_test(S["e_trail"], S["e_exp"], bias=0.0, min_q=1)}
        for tr in (126, 504):
            Q2 = DA.gt_quarters(D["days"], lo, hi, trail=tr)
            S2 = ST.gt_series(D["a"], D["b"], Q2)
            arms[f"trail_{tr}"] = ST.gt_test(S2["e_trail"], S2["e_exp"], bias=bias[e], min_q=1)
        worst = np.log(S["G_next"] / np.maximum(S["G_trail"], S["G_exp"]))
        arms["worst_level_max_trail_exp"] = {"msle": float((worst ** 2).mean()), "mean_e": float(worst.mean()), "share_G_next_above": float((worst > 0).mean())}
        arms["share_G_next_above_trail"] = float((S["e_trail"] > 0).mean())
        out["arms"][e] = arms
        C.log("gtrail", e, r.get("n_q"), r.get("mean_e_trail"), r.get("ci90"), r.get("msle_trail"), r.get("msle_exp"), r.get("p_dm"), r["verdict"])
    vA, vB = out["segments"]["A"]["verdict"], out["segments"]["B"]["verdict"]
    v = "supports" if (vA == "supports" and vB == "supports") else ("contradicts" if "contradicts" in (vA, vB) else "inconclusive")
    ps = [out["segments"][e].get("p_decisive") for e in ("A", "B")]
    out["llm_in_sample"] = {"verdict": v, "decisive_p": max(p for p in ps if p is not None) if all(p is not None for p in ps) else None}
    out["clean_holdout"] = {"verdict": "inconclusive", "why": "two holdout quarters, reported (as registered)"}
    C.save("res_gtrail.json", out)
    return out


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "all"
    if a in ("disc", "all"):
        disc()
    if a in ("gtrail", "all"):
        gtrail()
