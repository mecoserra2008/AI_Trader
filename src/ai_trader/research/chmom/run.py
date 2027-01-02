"""OSA-CHMOM-NI, MEC-CHMOM-R72 and OVL-CHMOM-ACT: the registered statistics (refuses to start before D-CHMOM-P passed, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chmom.run

Panel: chmom.panel.build on EDGE20's frozen Binance stream (premise). Per era (state time), over states with a finite R72:
MEC-CHMOM-R72  D_M = mean R72(F_M on) - mean R72(F_M off), t = D_M / CR1 se over 30-day blocks; pass iff D_M < 0 and t < lo; contra
               iff D_M > 0 and t > hi (premise_a.json null_mec[e].design_t). IS supports iff E2 and E3 pass; contradicts iff E2 and E3
               both contra; HO supports iff IS supports and HO passes, contradicts iff HO contra. E1 an arm.
OSA-CHMOM-NI   Delta = D_M - D_v1 on the same states, se from the paired influence; U = Delta - se x lo_pivot (premise_a.json
               null_ni[e].lines.lo_pivot); pass iff U < +0.05; contra iff Delta > 0 and Delta / se > hi (null_ni[e].lines.hi). Verdict
               combination as MEC.
OVL-CHMOM-ACT  closed trades by entry era; d = 0.5 x (R at the first 4h close whose M_*-only verdict is 'reversal warning' - R of the
               signal exit), funding paid in both, 0 when it never fires; D = mean d, t over 30-day entry blocks; pass iff D > 0 and
               t > hi, contra iff D < 0 and t < lo (premise_a.json ovl[e].design_t). IS = E1, E2, E3 (edge20.common.verdicts).
Companions (no verdict weight): the pre-stated fixed-horizon arm (stop ignored) against its own lines (null_fh); BTC-hedged R72 (non-BTC
states) for D_M and Delta beside net; the own-exit arm; P(stop within 72 h) by flag and version; side-stratified D_M and Delta; D_v1 and
the CORE verdict alone; M_level / M_slope alone; class means; the overlay's 'tighten stop to 1.5 sigma_4h' arm; book-level alarm breadth
(share of open states M-flagged at each close) against the mean next-72 h R72 of the book's states (bare t).
Multiplicity: Holm over the three ids; Sidak at origin's ledger N (FORECAST via DESKAUD, TREND_OVERLAY via TRISK, PROGRAM).
"""

from __future__ import annotations

import numpy as np

from ai_trader.research.edge20 import book as B
from ai_trader.research.edge20 import common as E20
from ai_trader.research.fcrowd import common as FC

from . import common as C
from . import panel as PN
from . import premise as PR

IDS = ("OSA-CHMOM-NI", "MEC-CHMOM-R72", "OVL-CHMOM-ACT")


def _comb(cells: dict) -> dict:
    """IS supports iff both IS eras pass; contradicts iff both contra; HO supports iff IS supports and HO passes; contradicts iff HO contra."""
    if all(cells[e]["pass"] for e in C.IS):
        v_is = "supports"
    elif all(cells[e]["contra"] for e in C.IS):
        v_is = "contradicts"
    else:
        v_is = "inconclusive"
    h = cells["HO"]
    v_ho = "supports" if (v_is == "supports" and h["pass"]) else ("contradicts" if h["contra"] else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


def _sub(blk, lab, y, G, mask):
    dd, tt = C.contrast_t(*C.cb(blk[mask], lab[mask], y[mask], G))
    fm = mask & np.isfinite(y)
    return {"D": float(dd[0]), "t": float(tt[0]), "n_on": int((fm & (lab == C.ON)).sum()), "n_off": int((fm & (lab == C.OFF)).sum())}


def main() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    pr = C.gate()
    pa = C.load("premise_a.json")
    tn = C.load("premise_nulls.json")
    st = B.stream()
    closed, opened = B.walk(st)
    trades = closed + opened
    G = PN.grids(st)
    P = PN.build(st, trades, G)
    y = P["R72"]
    mec, ni, comp = {}, {}, {}
    for e in C.SEGS:
        m = P["era"] == e
        blk, Gb = C.era_blocks(P["t"][m], e)
        labM, labV, labC = P["F_M"][m], P["F_v1"][m], P["F_core"][m]
        ym = y[m]
        cM, cV = C.cb(blk, labM, ym, Gb), C.cb(blk, labV, ym, Gb)
        D, t = C.contrast_t(*cM)
        D, t = float(D[0]), float(t[0])
        thr = pa["null_mec"][e]["design_t"]
        ps, pc = C.pvals(t, tn[e]["M"])
        mec[e] = {"D": D, "t": t, "lo": thr["lo"], "hi": thr["hi"], "p_sup": ps, "p_con": pc, "blocks": Gb,
                  "n_on": int(((labM == C.ON) & np.isfinite(ym)).sum()), "n_off": int(((labM == C.OFF) & np.isfinite(ym)).sum()),
                  "rw_centre_D_M": pa["null_mec"][e]["rw_centre_D_M_R72"], "pass": bool(D < 0 and t < thr["lo"]), "contra": bool(D > 0 and t > thr["hi"])}
        dl, se, td, DM, DV = C.paired(cM, cV)
        dl, se, td, DV = float(dl), float(se), float(td), float(DV)
        ln = pa["null_ni"][e]["lines"]
        U = dl - se * ln["lo_pivot"]
        piv = {k: np.asarray(v, float) - np.median(v) for k, v in tn[e]["D"].items() if len(v)}
        p_ni = max(float((1 + np.sum(x <= (dl - C.NI_MARGIN) / se)) / (len(x) + 1)) for x in piv.values())
        ni[e] = {"Delta": dl, "se": se, "t": td, "D_M": D, "D_v1": DV, "U": U, "margin": C.NI_MARGIN, "lo_pivot": ln["lo_pivot"], "hi": ln["hi"], "p_ni": p_ni,
                 "pass": bool(U < C.NI_MARGIN), "contra": bool(dl > 0 and td > ln["hi"])}
        # ---- companions
        fin = np.isfinite(ym)
        allm = np.ones(len(ym), bool)
        side = P["side"][m]
        fh = P["R72_fh"][m]
        Df, tf = C.contrast_t(*C.cb(blk, labM, fh, Gb))
        lf = pa["null_fh"][e]["lines"]
        hed = P["hedged"][m]
        nb = np.isfinite(hed)
        own = P["own"][m]
        lg, sh = _sub(blk, labM, ym, Gb, side > 0), _sub(blk, labM, ym, Gb, side < 0)
        w = lg["n_on"] / max(1, lg["n_on"] + sh["n_on"])
        dl_l = C.paired(C.cb(blk[side > 0], labM[side > 0], ym[side > 0], Gb), C.cb(blk[side > 0], labV[side > 0], ym[side > 0], Gb))
        dl_s = C.paired(C.cb(blk[side < 0], labM[side < 0], ym[side < 0], Gb), C.cb(blk[side < 0], labV[side < 0], ym[side < 0], Gb))
        hed_pair = C.paired(C.cb(blk[nb], labM[nb], hed[nb], Gb), C.cb(blk[nb], labV[nb], hed[nb], Gb))
        stop = P["stop72"][m]
        means = {f"{f}_{nm}": (float(ym[fin & (lab == c)].mean()) if (fin & (lab == c)).any() else None, int((fin & (lab == c)).sum()))
                 for f, lab in (("F_M", labM), ("F_v1", labV)) for c, nm in ((C.ON, "on"), (C.OFF, "off"))}
        pstop = {f"{f}_{nm}": float(stop[fin & (lab == c)].mean()) if (fin & (lab == c)).any() else None
                 for f, lab in (("F_M", labM), ("F_v1", labV), ("F_core", labC)) for c, nm in ((C.ON, "on"), (C.OFF, "off"))}
        ml1 = np.where(P["M_level"][m] >= 1, C.ON, C.OFF).astype(np.int8)
        ms1 = np.where(P["M_slope"][m] >= 1, C.ON, C.OFF).astype(np.int8)
        comp[e] = {"fixed_horizon_arm": {"D": float(Df[0]), "t": float(tf[0]), "lo": lf["lo"], "hi": lf["hi"], "centre_rw": lf["centre_rw"],
                                         "pass": bool(Df[0] < 0 and tf[0] < lf["lo"]), "contra": bool(Df[0] > 0 and tf[0] > lf["hi"])},
                   "hedged": {"D_M": _sub(blk, labM, hed, Gb, nb), "Delta": float(hed_pair[0]), "Delta_t": float(hed_pair[2]), "n_states": int(nb.sum())},
                   "net_non_btc": {"D_M": _sub(blk, labM, ym, Gb, nb)},
                   "own_exit_arm": _sub(blk, labM, own, Gb, allm), "P_stop72": pstop, "class_means_n": means,
                   "side_stratified_D_M": w * lg["D"] + (1 - w) * sh["D"], "longs": lg, "shorts": sh,
                   "Delta_longs_shorts": [float(dl_l[0]), float(dl_s[0])],
                   "D_v1_alone": _sub(blk, labV, ym, Gb, allm), "D_core_alone": _sub(blk, labC, ym, Gb, allm),
                   "M_level_ge1": _sub(blk, ml1, ym, Gb, allm), "M_slope_ge1": _sub(blk, ms1, ym, Gb, allm)}
        C.log(f"[MEC] {e}: {mec[e]}")
        C.log(f"[NI] {e}: {ni[e]}")
        C.log(f"[comp] {e}: {comp[e]}")
    # ---- book-level alarm breadth (VAR 3; bare t over 30-day blocks)
    breadth = {}
    for e in C.SEGS:
        m = (P["era"] == e) & np.isfinite(y)
        tt = P["t"][m]
        u, inv = np.unique(tt, return_inverse=True)
        share = np.bincount(inv, weights=(P["F_M"][m] == C.ON).astype(float)) / np.bincount(inv)
        ybar = np.bincount(inv, weights=y[m]) / np.bincount(inv)
        hi_b = share >= 0.5
        blk = C.block_ids(u, C.ERAS[e][0])
        _, bi = np.unique(blk, return_inverse=True)
        lab = np.where(hi_b, C.ON, C.OFF).astype(np.int8)
        dd, tt_ = C.contrast_t(*C.cb(bi, lab, ybar, int(bi.max() + 1)))
        breadth[e] = {"closes": int(len(u)), "closes_half_flagged": int(hi_b.sum()), "D": float(dd[0]), "t_bare": float(tt_[0])}
    # ---- OVL
    costs = TS._costs()
    rows = PR.ovl_rows(st, closed, costs)
    d, fires = PR.ovl_d(rows, st, G, 0)
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    ovl, ovl_comp = {}, {}
    for e in C.SEGS:
        lo, hi = C.ERAS[e]
        m = (ent >= lo) & (ent < hi)
        blk = C.block_ids(ent[m], lo)
        _, inv = np.unique(blk, return_inverse=True)
        Dv, tv = E20.t_stat(np.bincount(inv, weights=d[m]), np.bincount(inv).astype(float))
        thr = pa["ovl"][e]["design_t"]
        ovl[e] = {"D": float(Dv[0]), "t": float(tv[0]), "lo": thr["lo"], "hi": thr["hi"], "n": int(m.sum()), "fired": int(sum(fires[i] is not None for i in np.flatnonzero(m))),
                  "pass": bool(Dv[0] > 0 and tv[0] > thr["hi"]), "contra": bool(Dv[0] < 0 and tv[0] < thr["lo"])}
        dt = np.zeros(int(m.sum()))
        for j, i in enumerate(np.flatnonzero(m)):
            if fires[i] is not None:
                r = rows[i]
                rt, _ = FC.tighten_r(r["tr"], st["data"][r["tr"]["symbol"]], r["mk"], fires[i], r["fu"], costs, kk=C.TIGHT_SIG)
                if rt is not None:
                    dt[j] = rt - FC.exit_r(r["mk"], None)
        Dt, tt_ = E20.t_stat(np.bincount(inv, weights=dt), np.bincount(inv).astype(float))
        fired = np.asarray([fires[i] is not None for i in np.flatnonzero(m)])
        ovl_comp[e] = {"tighten_1.5sig_arm": {"D": float(Dt[0]), "t_bare": float(tt_[0])},
                       "mean_d_fired": float(d[m][fired].mean()) if fired.any() else None}
        C.log(f"[OVL] {e}: {ovl[e]} {ovl_comp[e]}")
    v = {"MEC-CHMOM-R72": _comb(mec), "OSA-CHMOM-NI": _comb(ni), "OVL-CHMOM-ACT": E20.verdicts(ovl, C.OVL_IS)}
    p = {"MEC-CHMOM-R72": max(mec[e]["p_sup"] for e in C.IS), "OSA-CHMOM-NI": max(ni[e]["p_ni"] for e in C.IS)}
    ps_ovl = {e: max(float((1 + np.sum(np.asarray(x, float) >= ovl[e]["t"])) / (len(x) + 1)) for x in tn["ovl"][e].values()) for e in C.SEGS}
    p["OVL-CHMOM-ACT"] = max(ps_ovl[e] for e in C.OVL_IS)
    fam_f = C.ledger_family("DESKAUD")
    fam_o = C.ledger_family("TRISK")
    N = {"FORECAST": C.n_trials(fam_f), "TREND_OVERLAY": C.n_trials(fam_o), "PROGRAM": C.n_trials("PROGRAM")}
    mult = {"p": p, "holm": C.holm(p), "N": N, "families": {"DESKAUD": fam_f, "TRISK": fam_o},
            "sidak": {k: {"family": C.sidak(p[k], N["TREND_OVERLAY" if k.startswith("OVL") else "FORECAST"]), "PROGRAM": C.sidak(p[k], N["PROGRAM"])} for k in p}}
    out = {"verdicts": v, "mec": mec, "ni": ni, "companions": comp, "breadth": breadth, "ovl": ovl, "ovl_companions": ovl_comp, "multiplicity": mult,
           "premise_all_pass": pr["all_pass"], "tier3a": False, "ps_ovl": ps_ovl}
    C.save("res.json", out)
    C.log("[run] verdicts", v, mult)
    return out


if __name__ == "__main__":
    main()
