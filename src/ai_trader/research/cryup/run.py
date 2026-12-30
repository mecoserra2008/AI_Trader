"""CRYUP run (frozen at the premise commit; refuses to start before premise.json passes: RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.cryup.run

MEC-CRYEQ-UP: stats.up_cell per era on data.pairs('QQQ', 1.5) (BTC-USD UTC day up-stress r_B > +1.5 trailing sd; QQQ adjusted
close-to-close z vs its trailing 60 used rows). The registered thresholds (premise thresholds_q95) are recomputed and must match
exactly. Verdicts: llm_in_sample supports iff the calibrated rule passes in E1, E2 and E3; contradicts iff the episode ub90 < 0 in
some IS era; else inconclusive. clean_holdout supports iff the IS row supports and HO passes; contradicts iff HO's ub90 < 0; else
inconclusive. Arms (no verdict weight): +2 sd; IVV; IWM; ETH as the crypto leg (lake Binance ETHUSDT 1h, to 2026-08-01); the 16:00 ET
alignment (2020-04 ..); the union arm; the QQQUSDT perp in HO; the ideation's day-bootstrap rule; the parent-style null; the pooled
IS D_up; the up-stress / ordinary-day correlation of z_Q with BTC's standardised return (the Forbes-Rigobon companion); the
down-side's D beside D_up per era (the asymmetry table, parent numbers recomputed by CRYEQ's frozen code).
Holm over the programme's one tested id (p = the largest IS-era p_shift); Sidak at origin's ledger N (FORECAST, PROGRAM).
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D
from . import stats as S

SEEDS = {"E1": C.SEED + 11, "E2": C.SEED + 12, "E3": C.SEED + 13, "GAP": C.SEED + 14, "HO": C.SEED + 15}


def _cells(p: pl.DataFrame, eras=C.SEGS, seed_off: int = 0) -> dict:
    out = {}
    for e in eras:
        x = p.filter(pl.col("era") == e)
        if x.height == 0 or int(x["ustress"].sum()) == 0:
            out[e] = {"n_days": x.height, "n_stress": 0, "pass": False, "contra": False}
            continue
        out[e] = S.up_cell(x["ds"].to_list(), x["ustress"].to_numpy(), x["dstress"].to_numpy(), x["up"].to_numpy(), x["down"].to_numpy(), SEEDS[e] + seed_off)
    return out


def verdicts_of(cells: dict) -> tuple[str, str]:
    is_pass = all(cells[e].get("pass") for e in C.IS_ERAS)
    is_contra = any(cells[e].get("contra") for e in C.IS_ERAS)
    v_is = "supports" if is_pass else ("contradicts" if is_contra else "inconclusive")
    ho = cells["HO"]
    v_ho = "supports" if (is_pass and ho.get("pass")) else ("contradicts" if ho.get("contra") else "inconclusive")
    return v_is, v_ho


def _fr_companion(p: pl.DataFrame) -> dict:
    out = {}
    for e in ("E1", "E2", "E3", "GAP", "HO"):
        x = p.filter(pl.col("era") == e)
        zb = (x["r_b"] / x["sd_b"]).to_numpy()
        zq = x["z"].to_numpy()
        f = x["ustress"].to_numpy()
        o = ~f & ~x["dstress"].to_numpy()
        out[e] = {"corr_up_stress_days": float(np.corrcoef(zb[f], zq[f])[0, 1]) if f.sum() > 3 else None,
                  "corr_ordinary_days": float(np.corrcoef(zb[o], zq[o])[0, 1]),
                  "tail_rate_up_stress_days": float((np.abs(zq[f]) >= 1).mean()) if f.any() else None, "tail_rate_ordinary_days": float((np.abs(zq[o]) >= 1).mean())}
    return out


def run_up() -> dict:
    pr = C.gate()
    prim = D.pairs("QQQ", C.K_UP)
    cells = _cells(prim)
    thr_ok = {e: cells[e]["null_q95"] == pr["thresholds_q95"][e] for e in cells}
    if not all(thr_ok.values()):
        raise SystemExit(f"CRYUP: recomputed thresholds differ from the premise's: {thr_ok}")
    v_is, v_ho = verdicts_of(cells)
    arms = {"k2.0": _cells(D.pairs("QQQ", C.K_ARM), seed_off=100), "IVV": _cells(D.pairs("IVV", C.K_UP), seed_off=200),
            "IWM": _cells(D.pairs("IWM", C.K_UP), seed_off=300), "ETH_lake_leg": _cells(D.pairs_eth(C.K_UP), seed_off=400),
            "exact_1600ET_from_2020-04": _cells(D.pairs_exact(C.K_UP), seed_off=500), "union": _cells(D.pairs_union("QQQ", C.K_UP), seed_off=600),
            "QQQUSDT_HO": _cells(D.pairs_perp("QQQUSDT", C.K_UP), eras=("HO",), seed_off=700)}
    pooled = prim.filter(pl.col("era").is_in(list(C.IS_ERAS)))
    pooled_cell = S.up_cell(pooled["ds"].to_list(), pooled["ustress"].to_numpy(), pooled["dstress"].to_numpy(), pooled["up"].to_numpy(), pooled["down"].to_numpy(), C.SEED + 19)
    from ai_trader.research.cryeq import common as CQ
    from ai_trader.research.cryeq import data as CD
    from ai_trader.research.cryeq import run as CR

    down = C.jsonable(CR._cells(CD.pairs("QQQ", CQ.K_STRESS)))
    asym = {e: {"D_down_on_down_stress": down[e]["D"], "D_up_on_up_stress": cells[e]["D_up"], "n_down_stress": down[e]["n_stress"], "n_up_stress": cells[e]["n_stress"]}
            for e in C.SEGS}
    out = {"primary": cells, "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "thresholds_match": thr_ok, "arms": arms,
           "pooled_IS_descriptive": pooled_cell, "fr_companion": _fr_companion(prim), "asymmetry_table": asym,
           "day_rule_verdicts": {e: cells[e]["pass_day_rule"] for e in C.SEGS},
           "p_id": max(cells[e]["p_shift"] for e in C.IS_ERAS)}
    C.save("res_up.json", out)
    C.log("MEC-CRYEQ-UP", out["verdict"], {e: (round(cells[e]["D_up"], 3), round(cells[e]["lb90"], 3), round(cells[e]["null_q95"], 3), cells[e]["pass"]) for e in cells})
    p = {"MEC-CRYEQ-UP": out["p_id"]}
    nf, npg = C.n_trials("FORECAST"), C.n_trials("PROGRAM")
    vd = {"p": p, "holm": C.holm(p), "n_FORECAST": nf, "n_PROGRAM": npg, "sidak_FORECAST": {k: C.sidak(v, nf) for k, v in p.items()},
          "sidak_PROGRAM": {k: C.sidak(v, npg) for k, v in p.items()}, "verdicts": {"MEC-CRYEQ-UP": out["verdict"]}}
    C.save("verdicts.json", vd)
    C.log("verdicts", vd)
    return out


if __name__ == "__main__":
    run_up() if not sys.argv[1:] or sys.argv[1] in ("all", "up") else None
