"""MEC-IVTS-TRGATE and OVL-IVTS-GATE: the registered statistics (refuse to start before D-VRPTR-P passed, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.vrptr.run

MEC-IVTS-TRGATE. EDGE20's frozen stream (edge20.book.walk, k 4.0), closed and open trades on all 20 coins. States = the 4h closes t of
an open position with t - entry >= 24 h and t strictly before its own exit (oiexh.common.state_idx), labelled by BTC's front-end state
class of day d = floor((t - 9 h) / 1 day) (premise's states.parquet: S_d = ln(w1_d / RV24_d), trailing-year terciles). R168 =
common.r_h (OIEXH's r72 at 168 h: stop on 1h bars, rule exit ignored). Per segment (by state time): D = mean R168(LOW) - mean
R168(HIGH), t = D / se (CR1 over 30-day state-time blocks, oiexh.common.contrast_t). pass iff D > 0 and t > hi; contra iff D < 0 and
t < lo (premise_a.json null_mec[e].design_t); p_sup / p_con = the largest over the premise's null families of P(t_null >= t) /
P(t_null <= t). IS = E2, E3: supports iff both pass, contradicts iff both contradict (common.verdicts); E1 and 2020 arms; HO supports
iff IS supports and HO passes, contradicts iff HO contradicts.
Companions (no verdict weight): class means and counts (LOW / MID / HIGH); longs / shorts and the side-stratified D (CHML's lesson);
BTC-hedged R168 on the non-BTC states (R168 - beta x side x BTC's log change over R168's window / |ln(stop / entry)|); the
fixed-horizon direction arm Rfix168 (stop ignored); the arms slope (ln(w1 / DVOL^2 a day)), vrp (DVOL - RV30), the 25d RR aligned
with the trade, S on era-pooled terciles; BTC's own states and the non-BTC states; trade-weighted D; P(R168 < -0.5) by class.
OVL-IVTS-GATE. EDGE20's 3-slot book (sector clause with btc_beta; candidates from 2021-01-01, first come) with every candidate whose
entry-time S class is HIGH refused before the slot check (common.run_gated), vs the same book ungated. Per era D = S_gated -
S_ungated (net R per day of admitted closed trades, by entry; every 30-day block); the verdict cell pools E1-E3's blocks
(common.gate_cells 'IS'); pass iff D > 0 and t > hi, contra iff D < 0 and t < lo (premise_g.json null_ovl[cell].design_t: placebo gates
with the real gate's on-fraction and persistence). IS supports iff the pooled cell passes; contradicts iff it contradicts; HO supports
iff IS supports and HO passes. Companions: per-era cells; refused trades and their mean R in the ungated book; the gate on the
slope / vrp arms' HIGH days.
Multiplicity: Holm over the two ids on each id's decisive p; Sidak at origin's ledger N (family_of('tr_bias'), family_of('TRISK'),
PROGRAM). tier3a only for the overlay after a clean holdout pass.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.edge20 import book as B
from ai_trader.research.edge20 import common as E20

from . import common as C

MEC = "MEC-IVTS-TRGATE"
OVL = "OVL-IVTS-GATE"


def _p(t: float, tn: dict) -> tuple[float, float]:
    vals = [np.asarray(v, float) for v in tn.values() if len(v)]
    ps = max(float((1 + np.sum(x >= t)) / (len(x) + 1)) for x in vals)
    pc = max(float((1 + np.sum(x <= t)) / (len(x) + 1)) for x in vals)
    return ps, pc


def _load_states() -> tuple[dict, int]:
    sd = pl.read_parquet(C.OUT / "states.parquet")
    return {c: sd[c].to_numpy() for c in sd.columns}, int(sd["day"][0])


def mec(st: dict, trades: list[dict], pa: dict, tn: dict, S: dict, d0: int) -> dict:
    P = C.panel(st, trades, with_beta=True)
    lab = {v: C.labels_at(S[f"cls_{v}"].astype(np.int8), d0, P["t"]) for v in C.VARS}
    lab["S_pooled"] = C.labels_at(S["cls_S_pooled"].astype(np.int8), d0, P["t"])
    lab["rr_aligned"] = C.aligned(lab["rr"], P["side"])
    hed = C.hedged(P)
    btc_i = st["symbols"].index(C.DRIVER)
    cells, comp = {}, {}
    for e in C.SEGS:
        m = P["seg"] == e
        nm = pa["null_mec"].get(e) or {}
        if not m.any() or nm.get("skipped"):
            cells[e] = {"skipped": True, "pass": False, "contra": False}
            continue
        blk, G = C.seg_blocks(P["t"][m], e)
        y, L, side, trd, sym = P["R"][m], lab["S"][m], P["side"][m], P["trade"][m], P["sym"][m]
        D, t = C.contrast(blk, L, y, G)
        thr = nm["design_t"]
        ps, pc = _p(t, tn["mec"][e])
        fin = np.isfinite(y)
        cells[e] = {"D": D, "t": t, "lo": thr["lo"], "hi": thr["hi"], "p_sup": ps, "p_con": pc, "blocks": G,
                    "n_low": int(((L == C.LOW) & fin).sum()), "n_high": int(((L == C.HIGH) & fin).sum()),
                    "pass": bool(D > 0 and t > thr["hi"]), "contra": bool(D < 0 and t < thr["lo"])}

        def sub(mask, yy=y, ll=L):
            if not mask.any():
                return None
            dd, tt = C.contrast(blk[mask], ll[mask], yy[mask], G)
            fm = np.isfinite(yy) & mask
            return {"D": dd, "t": tt, "n_low": int((fm & (ll == C.LOW)).sum()), "n_high": int((fm & (ll == C.HIGH)).sum()),
                    "mean_low": float(yy[fm & (ll == C.LOW)].mean()) if (fm & (ll == C.LOW)).any() else None,
                    "mean_high": float(yy[fm & (ll == C.HIGH)].mean()) if (fm & (ll == C.HIGH)).any() else None}

        allm = np.ones(len(y), bool)
        lg, sh = sub(side > 0), sub(side < 0)
        wl = lg["n_low"] + lg["n_high"] if lg else 0
        ws = sh["n_low"] + sh["n_high"] if sh else 0
        tw = []
        for k in (C.LOW, C.HIGH):
            mm = fin & (L == k)
            if mm.any():
                _, inv = np.unique(trd[mm], return_inverse=True)
                tw.append(float(np.mean(np.bincount(inv, weights=y[mm]) / np.bincount(inv))))
            else:
                tw.append(float("nan"))
        comp[e] = {
            "class_means_n": {C.LABELS[k]: (float(y[fin & (L == k)].mean()) if (fin & (L == k)).any() else None, int((fin & (L == k)).sum())) for k in C.LABELS},
            "longs": lg, "shorts": sh,
            "side_stratified_D": ((wl * lg["D"] + ws * sh["D"]) / (wl + ws)) if (lg and sh and wl + ws) else None,
            "mean_R168_longs_shorts": [float(np.nanmean(y[side > 0])) if (side > 0).any() else None, float(np.nanmean(y[side < 0])) if (side < 0).any() else None],
            "hedged_R168_non_btc": sub(sym != btc_i, yy=hed[m]),
            "fixed_horizon_Rfix168": sub(allm, yy=P["Rfix"][m]),
            "arm_slope": sub(allm, ll=lab["slope"][m]), "arm_vrp": sub(allm, ll=lab["vrp"][m]), "arm_rr_aligned": sub(allm, ll=lab["rr_aligned"][m]),
            "arm_S_era_pooled_terciles": sub(allm, ll=lab["S_pooled"][m]),
            "btc_states": sub(sym == btc_i), "non_btc_states": sub(sym != btc_i),
            "trade_weighted_D": tw[0] - tw[1],
            "P_R168_lt_-0.5": {C.LABELS[k]: float(np.mean(y[fin & (L == k)] < -0.5)) if (fin & (L == k)).any() else None for k in (C.LOW, C.MID, C.HIGH)},
        }
        C.log(f"[MEC] {e}: {cells[e]}")
        C.log(f"[MEC] {e} companions: {comp[e]}")
    v = C.verdicts(cells, C.IS)
    return {"cells": cells, "companions": comp, "verdict": v, "p_decisive": max(cells[e]["p_sup"] for e in C.IS),
            "p_decisive_con": max(cells[e]["p_con"] for e in C.IS)}


def ovl(st: dict, closed: list[dict], opened: list[dict], pg: dict, tng: dict, S: dict, d0: int) -> dict:
    bk = C.book_setup(st, closed, opened)
    cd = bk["cd"]
    base = C.run_gated(bk, np.zeros(len(cd["sym"]), bool))
    lab = C.labels_at(S["cls_S"].astype(np.int8), d0, cd["entry_ms"])
    gated = C.run_gated(bk, lab == C.HIGH)
    cells_raw = C.gate_cells(bk, base, gated)
    cells, desc = {}, {}
    for k in ("E1", "E2", "E3", "HO", "IS"):
        c = cells_raw[k]
        thr = pg["null_ovl"][k]["design_t"]
        tn = [np.asarray(x, float) for x in tng["ovl"][k].values()]
        ph = max(float((1 + np.sum(x >= c["t"])) / (len(x) + 1)) for x in tn)
        plo = max(float((1 + np.sum(x <= c["t"])) / (len(x) + 1)) for x in tn)
        cells[k] = {"D": c["D"], "t": c["t"], "hi": thr["hi"], "lo": thr["lo"], "p_hi": ph, "p_lo": plo, "S_ungated": c["S0"], "S_gated": c["S1"],
                    "n_ungated": c["n0"], "n_gated": c["n1"], "blocks": int(len(c["d"])),
                    "pass": bool(c["D"] > 0 and c["t"] > thr["hi"]), "contra": bool(c["D"] < 0 and c["t"] < thr["lo"])}
    seg = C.seg_of_ms(cd["entry_ms"])
    R = cd["R"]
    for e in ("E1", "E2", "E3", "HO"):
        m = (seg == e) & np.isfinite(R)
        ref = m & base & (lab == C.HIGH)
        new = m & gated & ~base
        desc[e] = {"refused_in_ungated_book_n": int(ref.sum()), "refused_meanR": float(R[ref].mean()) if ref.any() else None,
                   "gated_only_n": int(new.sum()), "gated_only_meanR": float(R[new].mean()) if new.any() else None,
                   "candidates_high": int(((seg == e) & (lab == C.HIGH)).sum()), "candidates": int((seg == e).sum())}
    arms = {}
    for v in ("slope", "vrp"):
        la = C.labels_at(S[f"cls_{v}"].astype(np.int8), d0, cd["entry_ms"])
        ca = C.gate_cells(bk, base, C.run_gated(bk, la == C.HIGH))
        arms[v] = {k: {"D": ca[k]["D"], "t": ca[k]["t"]} for k in ("E1", "E2", "E3", "HO", "IS")}
    v = E20.verdicts({"IS": cells["IS"], "HO": cells["HO"]}, ("IS",))
    C.log(f"[OVL] cells {cells}")
    C.log(f"[OVL] desc {desc} arms {arms}")
    return {"cells": cells, "desc": desc, "arms": arms, "verdict": v, "p_decisive": cells["IS"]["p_hi"], "p_decisive_con": cells["IS"]["p_lo"],
            "tier3a": bool(v["clean_holdout"] == "supports")}


def main() -> dict:
    pr = C.gate()
    pa, pg = C.load("premise_a.json"), C.load("premise_g.json")
    tn, tng = C.load("premise_nulls.json"), C.load("premise_nulls_g.json")
    st = B.stream()
    closed, opened = B.walk(st)
    assert st["symbols"] == pa["symbols"] and len(closed) == pa["n_closed"]
    S, d0 = _load_states()
    rm = mec(st, closed + opened, pa, tn, S, d0)
    ro = ovl(st, closed, opened, pg, tng, S, d0)
    p = {MEC: rm["p_decisive"], OVL: ro["p_decisive"]}
    pcon = {MEC: rm["p_decisive_con"], OVL: ro["p_decisive_con"]}
    fam = {MEC: C.ledger_family(C.FAMILY[MEC]), OVL: C.ledger_family(C.FAMILY[OVL])}
    N = {f: C.n_trials(f) for f in set(fam.values())}
    N["PROGRAM"] = C.n_trials("PROGRAM")
    mult = {"p": p, "p_con": pcon, "holm": C.holm(p), "holm_con": C.holm(pcon), "ledger_family": fam, "n_trials": N,
            "sidak": {k: {fam[k]: C.sidak(v, N[fam[k]]), "PROGRAM": C.sidak(v, N["PROGRAM"])} for k, v in p.items()}}
    out = {"verdicts": {MEC: rm["verdict"], OVL: ro["verdict"]}, "mec": rm, "ovl": ro, "multiplicity": mult,
           "tier3a": {MEC: False, OVL: ro["tier3a"]}, "premise_all_pass": pr["all_pass"]}
    C.save("res.json", out)
    C.log("[run] verdicts", out["verdicts"], mult)
    return out


if __name__ == "__main__":
    main()
