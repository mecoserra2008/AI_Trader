"""CRYSTATE run (MEC-CRYEQ-UPSTATE; frozen at the XCOUP premise commit; refuses to start before data/research/xcoup/premise.json
passes: RB-1). Outputs data/research/crystate/.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.crystate.run

Design: xcoup.data.state_pairs() (CRYUP's frozen pairs('QQQ', 1.5): BTC-USD UTC-day up-stress r_B > +1.5 trailing-60-day sd, QQQ
adjusted close-to-close z vs its previous 60 used rows; up iff z >= +1, down iff z <= -1) with the state high iff the correlation
of r_b and r_q over the previous 60 paired rows is >= 0.2.
Statistic: per era Delta_e = D_up(high) - D_up(low) on the era's up-stress days; pooled Delta over E1 and E3 with weights
n_high n_low / (n_high + n_low); bootstrap: episodes (up-stress days within 3 calendar days) resampled within each era, B 10,000
(seed SEED + 501); threshold: the ordinary-day state shift null's q95 (recomputed, must equal the premise's exactly).
Verdicts: llm_in_sample supports iff Delta > 0, lb90 > 0 and Delta > q95; contradicts iff ub90 < the null's median; else
inconclusive.
clean_holdout (HO 2026-07-01 .. 12-21): supports iff IS supports and HO's Delta > 0 with lb90 > 0; contradicts iff HO's ub90 < 0;
else inconclusive (and inconclusive when HO lacks a state).
Arms (no verdict weight; own nulls where stated): per era cells with their own nulls; E2 and GAP; the down side's state contrast on
down-stress days (CRYEQ's D = P(down) - P(up)); cuts 0.0 and 0.4; a 120-row window; IVV and IWM; the ideation's rule (no q95);
the ordinary-day state contrast; the high-state share per era.
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from ai_trader.research.xcoup import common as C
from ai_trader.research.xcoup import data as D
from ai_trader.research.xcoup import stats as S


def _eras(p: pl.DataFrame, flag: str = "ustress", excl: str = "dstress", up: str = "up", dn: str = "down") -> dict:
    out = {}
    for e in C.SEGS:
        x = p.filter(pl.col("era") == e)
        out[e] = {"ds": x["ds"].to_list(), "f": x[flag].to_numpy(), "excl": x[excl].to_numpy(), "up": x[up].to_numpy(), "dn": x[dn].to_numpy(),
                  "hi": x["high"].to_numpy()}
    return out


def _parts(E: dict, eras) -> tuple[list, list]:
    parts, dparts = [], []
    for e in eras:
        x = E[e]
        m = x["f"]
        ep = C.episodes([x["ds"][i] for i in np.nonzero(m)[0]])
        parts.append((x["up"][m], x["dn"][m], x["hi"][m], ep))
        dparts.append((x["up"][m], x["dn"][m], x["hi"][m]))
    return parts, dparts


def contrast(E: dict, eras, seed: int, B: int = C.N_BOOT, with_null: bool = True) -> dict:
    parts, dparts = _parts(E, eras)
    delta = S.pooled_delta(dparts)
    bt = S.boot_delta(parts, B, seed)
    fin = np.isfinite(bt)
    lb, ub = (float(np.quantile(bt[fin], 0.05)), float(np.quantile(bt[fin], 0.95))) if fin.any() else (float("nan"), float("nan"))
    out = {"eras": list(eras), "Delta": delta, "lb90": lb, "ub90": ub, "p_boot": float(np.mean(bt[fin] <= 0)) if fin.any() else None, "per_era": {}}
    for e, (up, dn, hi) in zip(eras, dparts, strict=True):
        dl, nh, nl = S.era_delta(up, dn, hi)
        out["per_era"][e] = {"n_high": nh, "n_low": nl, "D_up_high": S.d_up(up[hi], dn[hi]) if nh else None,
                             "D_up_low": S.d_up(up[~hi], dn[~hi]) if nl else None, "Delta": dl,
                             "up_high": int(up[hi].sum()), "down_high": int(dn[hi].sum()), "up_low": int(up[~hi].sum()), "down_low": int(dn[~hi].sum())}
    if with_null:
        nul = S.state_shift_null([(E[e]["f"], E[e]["excl"], E[e]["up"], E[e]["dn"], E[e]["hi"]) for e in eras])
        nul = nul[np.isfinite(nul)]
        q95 = float(np.quantile(nul, 0.95)) if len(nul) else float("nan")
        out.update({"null_n": len(nul), "null_q50": float(np.quantile(nul, 0.5)) if len(nul) else None, "null_q95": q95,
                    "p_shift": float((np.sum(nul >= delta) + 1) / (len(nul) + 1)) if len(nul) and np.isfinite(delta) else None})
        ok, contra = S.state_rule(delta, lb, ub, q95, float(np.quantile(nul, 0.5)) if len(nul) else float("nan"))
    else:
        ok, contra = bool(np.isfinite(delta) and delta > 0 and lb > 0), bool(np.isfinite(ub) and ub < 0)
    out["pass"], out["contra"] = ok, contra
    return out


def _both_states(E: dict, e: str) -> bool:
    x = E[e]
    m = x["f"]
    return bool((x["hi"][m]).any() and (~x["hi"][m]).any())


def run() -> dict:
    pr = C.gate()
    p = D.state_pairs()
    E = _eras(p)
    prim = contrast(E, C.STATE_ERAS, C.SEED + 501)
    if prim["null_q95"] != pr["state_threshold_q95"]:
        raise SystemExit(f"CRYSTATE: recomputed threshold {prim['null_q95']} differs from the premise's {pr['state_threshold_q95']}")
    v_is = "supports" if prim["pass"] else ("contradicts" if prim["contra"] else "inconclusive")
    ho = contrast(E, ("HO",), C.SEED + 505, with_null=False) if _both_states(E, "HO") else {"Delta": None, "pass": False, "contra": False, "note": "HO lacks a state"}
    v_ho = "supports" if (v_is == "supports" and ho.get("pass")) else ("contradicts" if ho.get("contra") else "inconclusive")
    arms: dict = {}
    for i, e in enumerate(C.SEGS):
        arms[f"era_{e}"] = contrast(E, (e,), C.SEED + 510 + i) if _both_states(E, e) else {"note": "one state only", "n_high": int((E[e]["hi"][E[e]["f"]]).sum()), "n_low": int((~E[e]["hi"][E[e]["f"]]).sum())}
    arms["ideation_rule_pooled"] = {"pass": bool(prim["Delta"] > 0 and prim["lb90"] > 0)}
    Edn = _eras(p, flag="dstress", excl="ustress", up="down", dn="up")      # down side: score = P(down) - P(up) on down-stress days
    arms["down_side_state_contrast"] = contrast(Edn, C.STATE_ERAS, C.SEED + 520)
    for cut in (0.0, 0.4):
        pc = D.state_pairs(cut=cut)
        Ec = _eras(pc)
        arms[f"cut_{cut}"] = contrast(Ec, [e for e in C.STATE_ERAS if _both_states(Ec, e)], C.SEED + 530 + int(10 * cut))
    pw = D.state_pairs(w=120)
    Ew = _eras(pw)
    arms["window_120"] = contrast(Ew, [e for e in C.STATE_ERAS if _both_states(Ew, e)], C.SEED + 540)
    for j, etf in enumerate(("IVV", "IWM")):
        pe = D.state_pairs(etf=etf)
        Ee = _eras(pe)
        arms[f"{etf}"] = contrast(Ee, [e for e in C.STATE_ERAS if _both_states(Ee, e)], C.SEED + 550 + j)
    arms["ordinary_day_state_contrast"] = {}
    for e in C.SEGS:
        x = E[e]
        o = ~x["f"] & ~x["excl"]
        arms["ordinary_day_state_contrast"][e] = S.era_delta(x["up"][o], x["dn"][o], x["hi"][o])
    arms["high_state_share"] = {e: float(E[e]["hi"].mean()) for e in C.SEGS}
    out = {"primary": prim, "holdout": ho, "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "arms": arms, "p_id": prim["p_shift"]}
    p_id = {"MEC-CRYEQ-UPSTATE": max(prim["p_shift"], prim["p_boot"])}
    nf, npg = C.n_trials("FORECAST"), C.n_trials("PROGRAM")
    out["verdicts"] = {"p": p_id, "holm": C.holm(p_id), "n_FORECAST": nf, "n_PROGRAM": npg, "sidak_FORECAST": {k: C.sidak(v, nf) for k, v in p_id.items()},
                       "sidak_PROGRAM": {k: C.sidak(v, npg) for k, v in p_id.items()}}
    C.save("res_state.json", out, out=C.OUT_S)
    C.log("MEC-CRYEQ-UPSTATE", out["verdict"], round(prim["Delta"], 3), round(prim["lb90"], 3), round(prim["ub90"], 3), round(prim["null_q95"], 3), prim["per_era"])
    return out


if __name__ == "__main__":
    run()
