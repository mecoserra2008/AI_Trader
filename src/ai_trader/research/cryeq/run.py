"""CRYEQ run (frozen at the premise commit; refuses to start before premise.json passes: RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.cryeq.run [stress wkbtc verdicts | all]

stress   MEC-CRYEQ-STRESS: stats.stress_cell per era on data.pairs('QQQ', 1.5) (BTC-USD UTC day, QQQ adjusted close-to-close);
         the registered thresholds (premise thresholds_q95) are recomputed and must match exactly. Verdicts: llm_in_sample supports
         iff the calibrated rule passes in E1, E2 and E3; contradicts iff ub90 < 0 in some IS era; else inconclusive. clean_holdout
         supports iff the IS row supports and HO passes; contradicts iff HO's ub90 < 0; else inconclusive. Arms (no verdict weight):
         IVV, IWM, ETH as the crypto leg, -2 sd, the union arm (weekend / holiday stress carried to the next ETF row), the 16:00 ET
         alignment from 2020-04, the QQQUSDT / NVDAUSDT perps in HO, 2025H2-2026H1 (GAP), and the stress / other-day correlation of
         z_Q with BTC's standardised return (the Forbes-Rigobon companion).
wkbtc    MEC-TFPERP-WKBTC: stats.wk_cell on QQQUSDT per segment (IS 2026-05-07 .. 06-30, HO 2026-07-01 .. 12-27, by ET date). Verdicts
         as above (IS alone; HO supports iff IS supports and HO passes). Arms: NVDA / AAPL / TSLA / MSTR / IWM perps, the pooled
         non-crypto stock perps (QQQ, NVDA, AAPL, TSLA), the ideation's parts A / B, zero-volume bars dropped, and the weekend beta
         level against the 0.3 break-even.
verdicts Holm over the two ids (id p: the largest IS-era p of the calibrated test), Sidak at origin's ledger N (FORECAST, PROGRAM).
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D
from . import stats as S

IS_ERAS = ("E1", "E2", "E3")
SEEDS = {"E1": C.SEED + 11, "E2": C.SEED + 12, "E3": C.SEED + 13, "GAP": C.SEED + 14, "HO": C.SEED + 15}


def _cells(p: pl.DataFrame, eras=("E1", "E2", "E3", "GAP", "HO"), seed_off: int = 0) -> dict:
    out = {}
    for e in eras:
        x = p.filter(pl.col("era") == e)
        if x.height == 0 or int(x["stress"].sum()) == 0:
            out[e] = {"n_days": x.height, "n_stress": 0}
            continue
        out[e] = S.stress_cell(x["ds"].to_list(), x["stress"].to_numpy(), x["down"].to_numpy(), x["up"].to_numpy(), SEEDS[e] + seed_off)
    return out


def _fr_companion(p: pl.DataFrame) -> dict:
    out = {}
    for e in ("E1", "E2", "E3", "HO"):
        x = p.filter(pl.col("era") == e)
        zb = (x["r_b"] / x["sd_b"]).to_numpy()
        zq = x["z"].to_numpy()
        f = x["stress"].to_numpy()
        out[e] = {"corr_stress_days": S.corr(zb[f], zq[f]) if f.sum() > 3 else None, "corr_other_days": S.corr(zb[~f], zq[~f]),
                  "tail_rate_stress_days": float((np.abs(zq[f]) >= 1).mean()) if f.any() else None, "tail_rate_other_days": float((np.abs(zq[~f]) >= 1).mean())}
    return out


def stress_verdicts(cells: dict) -> tuple[str, str]:
    is_pass = all(cells[e].get("pass") for e in IS_ERAS)
    is_contra = any(cells[e].get("contra") for e in IS_ERAS)
    v_is = "supports" if is_pass else ("contradicts" if is_contra else "inconclusive")
    ho = cells["HO"]
    v_ho = "supports" if (is_pass and ho.get("pass")) else ("contradicts" if ho.get("contra") else "inconclusive")
    return v_is, v_ho


def stress() -> dict:
    pr = C.gate()
    from .premise import union_pairs

    prim = D.pairs("QQQ", C.K_STRESS)
    cells = _cells(prim)
    thr_ok = {e: cells[e]["null_q95"] == pr["thresholds_q95"][e] for e in cells}
    if not all(thr_ok.values()):
        raise SystemExit(f"CRYEQ: recomputed thresholds differ from the premise's: {thr_ok}")
    v_is, v_ho = stress_verdicts(cells)
    arms = {"IVV": _cells(D.pairs("IVV", C.K_STRESS), seed_off=100), "IWM": _cells(D.pairs("IWM", C.K_STRESS), seed_off=200),
            "ETH_leg": _cells(D.pairs("QQQ", C.K_STRESS, crypto="ETH"), eras=("E1", "E2", "E3", "GAP"), seed_off=300),
            "k2.0": _cells(D.pairs("QQQ", C.K_ARM), seed_off=400), "union": _cells(union_pairs("QQQ", C.K_STRESS), seed_off=500),
            "exact_1600ET_from_2020-04": _cells(D.pairs_exact("QQQ", C.K_STRESS), seed_off=600)}
    for perp in ("QQQUSDT", "NVDAUSDT"):
        arms[f"{perp}_HO"] = _cells(D.perp_1600_pairs(perp, C.K_STRESS), eras=("HO",), seed_off=700)
    pooled = prim.filter(pl.col("era").is_in(list(IS_ERAS)))
    pooled_cell = S.stress_cell(pooled["ds"].to_list(), pooled["stress"].to_numpy(), pooled["down"].to_numpy(), pooled["up"].to_numpy(), C.SEED + 19)
    out = {"primary": cells, "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "thresholds_match": thr_ok, "arms": arms,
           "pooled_IS_descriptive": pooled_cell, "fr_companion": _fr_companion(prim),
           "p_id": max(cells[e]["p_shift"] for e in IS_ERAS)}
    C.save("res_stress.json", out)
    C.log("MEC-CRYEQ-STRESS", out["verdict"], {e: (round(cells[e]["D"], 3), round(cells[e]["lb90"], 3), round(cells[e]["null_q95"], 3)) for e in cells})
    return out


# ============================================================================ weekend beta
def wk_verdicts(c_is: dict, c_ho: dict) -> tuple[str, str]:
    v_is = "supports" if c_is["pass"] else ("contradicts" if c_is["contra"] else "inconclusive")
    v_ho = "supports" if (c_is["pass"] and c_ho["pass"]) else ("contradicts" if c_ho["contra"] else "inconclusive")
    return v_is, v_ho


def _wk(perps: list[str], lb: pl.DataFrame, lo: str, hi: str, seed: int, drop_zero: bool = False) -> dict:
    xs, ys, ws, ks = [], [], [], []
    for p in perps:
        P = D.wk_panel(p, lb, lo, hi)
        m = ~P["zero_vol"] if drop_zero else np.ones(len(P["ts"]), bool)
        xs.append(P["x"][m])
        ys.append(P["y"][m])
        ws.append(P["win"][m])
        ks.append(P["week"][m])
    x, y, w, k = (np.concatenate(v) if v else np.zeros(0) for v in (xs, ys, ws, ks))
    if len(x) == 0 or not ((w == "weekend").sum() > 10 and (w == "off").sum() > 10):
        return {"n": len(x), "pass": False, "contra": False}
    return S.wk_cell(x, y, w, k.astype(np.int64), seed)


def wkbtc() -> dict:
    C.gate()
    perps = [C.PERP_PRIMARY, *C.PERP_ARMS]
    lb = D.lake_1h([C.BTC, *perps], datetime(2026, 5, 1, tzinfo=UTC))
    prim = {s: _wk([C.PERP_PRIMARY], lb, lo, hi, C.SEED + 40 + i) for i, (s, (lo, hi)) in enumerate(C.WK_SEG.items())}
    v_is, v_ho = wk_verdicts(prim["IS"], prim["HO"])
    arms = {}
    for j, p in enumerate(C.PERP_ARMS):
        arms[p] = {s: _wk([p], lb, lo, hi, C.SEED + 50 + 2 * j + i) for i, (s, (lo, hi)) in enumerate(C.WK_SEG.items())}
    arms["pooled_QQQ_NVDA_AAPL_TSLA"] = {s: _wk(["QQQUSDT", "NVDAUSDT", "AAPLUSDT", "TSLAUSDT"], lb, lo, hi, C.SEED + 70 + i) for i, (s, (lo, hi)) in enumerate(C.WK_SEG.items())}
    arms["parts_AB"] = {s: _wk([C.PERP_PRIMARY], lb, lo, hi, C.SEED + 80 + i) for i, (s, (lo, hi)) in enumerate(C.WK_PARTS.items())}
    arms["drop_zero_volume"] = {s: _wk([C.PERP_PRIMARY], lb, lo, hi, C.SEED + 90 + i, drop_zero=True) for i, (s, (lo, hi)) in enumerate(C.WK_SEG.items())}
    out = {"primary": prim, "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "arms": arms,
           "beta_level_vs_0.3": {s: {"weekend": prim[s]["beta_weekend"], "off": prim[s]["beta_off"], "weekend_ge_0.3": bool(prim[s]["beta_weekend"] >= 0.3)} for s in prim},
           "p_id": prim["IS"]["p_boot"]}
    C.save("res_wkbtc.json", out)
    C.log("MEC-TFPERP-WKBTC", out["verdict"], {s: (round(v["beta_weekend"], 3), round(v["beta_off"], 3), round(v["delta"], 3), round(v["lb90"], 3)) for s, v in prim.items()})
    return out


def verdicts() -> dict:
    s, w = C.load("res_stress.json"), C.load("res_wkbtc.json")
    p = {"MEC-CRYEQ-STRESS": s["p_id"], "MEC-TFPERP-WKBTC": w["p_id"]}
    h = C.holm(p)
    nf, npg = C.n_trials("FORECAST"), C.n_trials("PROGRAM")
    out = {"p": p, "holm": h, "n_FORECAST": nf, "n_PROGRAM": npg, "sidak_FORECAST": {k: C.sidak(v, nf) for k, v in p.items()},
           "sidak_PROGRAM": {k: C.sidak(v, npg) for k, v in p.items()},
           "verdicts": {"MEC-CRYEQ-STRESS": s["verdict"], "MEC-TFPERP-WKBTC": w["verdict"]}}
    C.save("verdicts.json", out)
    C.log("verdicts", out)
    return out


def main(argv: list[str]) -> None:
    steps = argv or ["all"]
    if steps == ["all"]:
        steps = ["stress", "wkbtc", "verdicts"]
    for st in steps:
        {"stress": stress, "wkbtc": wkbtc, "verdicts": verdicts}[st]()


if __name__ == "__main__":
    main(sys.argv[1:])
