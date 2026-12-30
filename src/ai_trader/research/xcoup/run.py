"""XCOUP run (frozen at the premise commit; refuses to start before premise.json passes: RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xcoup.run

Per id (common.SPEC): stats.cell per era and on the pooled IS days (E1-E3 concatenated in date order; the shift null rolls over the
pooled span) on data.design(sym) (proxy-confirmed roll days removed). The registered thresholds (premise thresholds_q95) are
recomputed and must match exactly. Verdicts: stats.x_verdicts (pooled pass with no IS era contradicted; contradiction if the pooled
or an era's ub90 < 0; HO supports only after IS supports). Arms (no verdict weight): MEC-RATESHOCK-CRY - ZN_F and TLT legs, the
yield-down mirror (ZT_F >= +1.5, same score), roll days kept (the pilot's design), stale rows dropped, ETH as the crypto leg, BTC at
16:00 ET (2020-04 ..); MEC-DXYSHOCK-CRY - UUP, the dollar-down mirror, ETH, 16:00 ET; MEC-GOLDSTRESS-CRY - gold-up days only, gold-
down days only (score: BTC falls), roll days kept, ETH, 16:00 ET. Each arm's own shift null is computed at run time. Companion
(Forbes-Rigobon): corr(z_B, z_F) and BTC's tail rate on shock vs ordinary days. Holm over the three ids on the pooled p_shift;
Sidak at origin's ledger N (FORECAST, PROGRAM).
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D
from . import stats as S

SEG_IDX = {"E1": 1, "E2": 2, "E3": 3, "GAP": 4, "HO": 5, "POOLED_IS": 9}


def cells_of(d: pl.DataFrame, side: int, c: int, seed: int) -> dict:
    s_all, ex_all = D.signed(d["z_f"].to_numpy(), side)
    zb_all, era, ds = d["zb"].to_numpy(), d["era"].to_numpy(), d["ds"].to_list()
    segs = {e: era == e for e in C.SEGS}
    segs["POOLED_IS"] = np.isin(era, list(C.IS_ERAS))
    out = {}
    for e, m in segs.items():
        if not m.any():
            out[e] = {"n_days": 0, "n_shock": 0, "pass": False, "contra": False}
            continue
        out[e] = S.cell([ds[i] for i in np.nonzero(m)[0]], zb_all[m], s_all[m], ex_all[m], c, seed + SEG_IDX[e])
    return out


def companion(d: pl.DataFrame, side: int) -> dict:
    s, ex = D.signed(d["z_f"].to_numpy(), side)
    zf, zb, era = d["z_f"].to_numpy(), d["zb"].to_numpy(), d["era"].to_numpy()
    out = {}
    for e in C.SEGS:
        m = era == e
        f, o = m & (s != 0), m & (s == 0) & ~ex
        out[e] = {"corr_shock_days": float(np.corrcoef(zf[f], zb[f])[0, 1]) if f.sum() > 3 else None,
                  "corr_ordinary_days": float(np.corrcoef(zf[o], zb[o])[0, 1]) if o.sum() > 3 else None,
                  "btc_tail_rate_shock_days": float((np.abs(zb[f]) >= 1).mean()) if f.any() else None,
                  "btc_tail_rate_ordinary_days": float((np.abs(zb[o]) >= 1).mean()) if o.any() else None}
    return out


def _slim(cells: dict) -> dict:
    keep = ("n_shock", "episodes", "n_a", "n_b", "D", "lb90", "ub90", "null_q95", "p_shift", "pass", "contra")
    return {e: {k: v.get(k) for k in keep} for e, v in cells.items()}


def run_x() -> dict:
    pr = C.gate()
    b = D.crypto_frame("BTC")
    eth = D.crypto_frame("ETH")
    from ai_trader.research.cryeq import data as CD

    px = CD.btc_1600et()
    res: dict = {}
    for j, (hid, sp) in enumerate(C.SPEC.items()):
        seed = C.SEED + 1000 * (j + 1)
        d = D.design(sp["sym"], cf=b)
        cells = cells_of(d, sp["side"], sp["c"], seed)
        thr_ok = {e: cells[e].get("null_q95") == pr["thresholds_q95"][hid][e] for e in pr["thresholds_q95"][hid]}
        if not all(thr_ok.values()):
            raise SystemExit(f"XCOUP {hid}: recomputed thresholds differ from the premise's: {thr_ok}")
        era_cells = {e: cells[e] for e in C.SEGS}
        v_is, v_ho = S.x_verdicts(era_cells, cells["POOLED_IS"])
        arms: dict = {}
        a0 = seed + 100
        if hid == "MEC-RATESHOCK-CRY":
            arms["ZN_F_leg"] = _slim(cells_of(D.design("ZN_F", cf=b), -1, -1, a0 + 10))
            arms["TLT_leg"] = _slim(cells_of(D.design("TLT", cf=b), -1, -1, a0 + 20))
            arms["yield_down_mirror_ZT_ge_1.5"] = _slim(cells_of(d, +1, -1, a0 + 30))
            arms["roll_days_kept_pilot_design"] = _slim(cells_of(D.design("ZT_F", cf=b, drop_rolls=False), -1, -1, a0 + 40))
            arms["stale_rows_dropped"] = _slim(cells_of(d.filter(~pl.col("stale") & ~pl.col("after_stale")), -1, -1, a0 + 50))
        if hid == "MEC-DXYSHOCK-CRY":
            arms["UUP_leg"] = _slim(cells_of(D.design("UUP", cf=b), +1, -1, a0 + 10))
            arms["dollar_down_mirror_DX_le_-1.5"] = _slim(cells_of(d, -1, -1, a0 + 30))
        if hid == "MEC-GOLDSTRESS-CRY":
            arms["gold_up_days_only"] = _slim(cells_of(d, +1, +1, a0 + 10))
            arms["gold_down_days_only_btc_falls"] = _slim(cells_of(d, -1, -1, a0 + 20))
            arms["roll_days_kept_pilot_design"] = _slim(cells_of(D.design("GC_F", cf=b, drop_rolls=False), 0, +1, a0 + 40))
        arms["ETH_leg_to_2026-07-30"] = _slim(cells_of(D.design(sp["sym"], cf=eth), sp["side"], sp["c"], a0 + 60))
        arms["BTC_1600ET_from_2020-04"] = _slim(cells_of(D.design_1600(sp["sym"], px), sp["side"], sp["c"], a0 + 70))
        arms["day_bootstrap_rule"] = {e: bool(cells[e].get("D", -1) > 0 and cells[e].get("lb90_day", -1) > 0) for e in cells}
        res[hid] = {"cells": cells, "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "thresholds_match": thr_ok, "arms": arms,
                    "companion": companion(d, sp["side"]), "p_id": cells["POOLED_IS"]["p_shift"]}
        C.log(hid, res[hid]["verdict"], {e: (cells[e].get("n_shock"), round(cells[e].get("D", np.nan), 3), round(cells[e].get("lb90", np.nan), 3),
                                              round(cells[e].get("null_q95", np.nan), 3), cells[e].get("pass"), cells[e].get("contra")) for e in cells})
    p = {h: res[h]["p_id"] for h in C.XIDS}
    nf, npg = C.n_trials("FORECAST"), C.n_trials("PROGRAM")
    vd = {"p": p, "holm": C.holm(p), "n_FORECAST": nf, "n_PROGRAM": npg, "sidak_FORECAST": {k: C.sidak(v, nf) for k, v in p.items()},
          "sidak_PROGRAM": {k: C.sidak(v, npg) for k, v in p.items()}, "verdicts": {h: res[h]["verdict"] for h in C.XIDS}}
    res["verdicts"] = vd
    C.save("res_x.json", res)
    C.log("verdicts", vd)
    return res


if __name__ == "__main__":
    run_x()
