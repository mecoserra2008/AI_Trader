"""MEC-CLUS-JOINTSTOP and OSA-CLUSRISK-BOOK: the registered statistics (refuse to start before D-CLUSRISK-P passed, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.clusrisk.run

MEC-CLUS-JOINTSTOP. EDGE20's stream (closed and open trades entered from 2021-01-01, no slot cap); every pair of trades of
different coins with overlapping holding periods in the same direction, era by the later entry; eligible iff both coins are in
CLUSX's frozen 'lab' partition at the later entry's origin (not btc_beta); J = both exits are stops within 24 h. rho = P(J | same
cluster) / pbar, pbar = the premise's pooled comparator (P(J | same placebo cluster) over 400 persistent size-preserving relabels
of each origin's eligible pool; stored in premise_nulls_a.json). Registered rule (premise amendment 1): pass iff rho > 1.5 and
rho > hi (calibrated lower bound rho / hi > 1); contra iff rho < lo (upper bound rho / lo < 1); hi / lo = the widest q95 / q05
over the persistent-cluster, persistent-sector and renamed-cluster placebo nulls (premise_a.json null[e]); p against the stored
null samples. common.verdicts over E2, E3 (IS) and HO; E1 descriptive. Arms (no verdict weight): the nominal block-bootstrap lower
bound; same-label pairs; 12 h / 48 h windows; the 'all' partition; opposite-direction pairs; pairs of two btc_beta coins.
OSA-CLUSRISK-BOOK. EDGE20's 3-slot books (edge20.book.run_book) with the sector-label clause (0) and the 'lab' cluster clause (1),
btc_beta unchanged; daily book net R marked to market (premise.book_series over the era's UTC days); ES5 = mean of the worst 5 %
of days; D = ES5_1 - ES5_0 (> 0: the cluster book's loss tail is thinner). pass iff D > 0 and D > hi; contra iff D < 0 and D < lo
(premise_b.json null[e]: placebo pairs of three structures). common.verdicts over E2, E3 and HO; E1 descriptive. Companions: the
ideation's block label-swap test; ES1 / ES10 / the worst day; the 'all' book and the no-clause book.
Multiplicity: Holm over the two ids on each id's decisive p (the largest IS-era p in the H1 direction); Sidak at origin's ledger N
(the family ledger.family_of maps 'DESKAUD' to) and PROGRAM.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import premise as PR


def mec(L: dict, PF: dict, pa: dict, na: dict) -> dict:
    cd = L["cd"]
    T, LB = PF["T"], PF["LAB"]
    J = {h: C.joint_stop(L["why"], cd["exit_ms"], PF["a"], PF["b"], h) for h in (C.WIN_H, *C.WIN_ARMS)}
    J0 = J[C.WIN_H]
    el, s_real = C.same_code(T[C.PART], PF["q"], PF["as"], PF["bs"])
    ell, s_lab = C.same_code(LB, PF["q"], PF["as"], PF["bs"])
    ela, s_all = C.same_code(T[C.PART_ARM], PF["q"], PF["as"], PF["bs"])
    bb = np.zeros((len(L["rows"]), len(L["syms"])), bool)
    for q, r in enumerate(L["rows"]):
        rb = set(r["btc_beta"])
        for j, s in enumerate(L["syms"]):
            bb[q, j] = s == "BTCUSDT" or s in rb
    both_bb = bb[PF["q"], PF["as"]] & bb[PF["q"], PF["bs"]]
    cells, arms = {}, {}
    for k, e in enumerate(C.SEGS):
        m = (PF["era"] == e) & PF["same"]
        me = m & el
        nu = na[e]
        pbar = float(nu["pbar"])
        rho, n, x = C.ratio(J0, s_real & me, pbar)
        thr = pa["null"][e]
        nz = [np.asarray(nu[k2], float) for k2 in ("cluster_persistent", "sector_persistent", "cluster_renamed")]
        c = C.ratio_cell(rho, n, nz)
        assert abs(c["hi"] - thr["hi"]) < 1e-12 and abs(c["lo"] - thr["lo"]) < 1e-12
        cells[e] = {**c, "j_same": x, "pbar": pbar, "p_same": (x / n) if n else None, "n_eligible": int(me.sum()), "j_eligible": int((J0 & me).sum())}
        rng = np.random.default_rng(C.SEED + 700 + k)
        # arms (nominal; each with its own comparator where the pairs or J change)
        blk = C.block_ids(PF["t"], C.ERAS[e][0])
        _, dx, dn = PR.den_pool(T[C.PART], PF, J0, me, rng, 200)
        lb = C.boot_lb(J0[me], (s_real & me)[me], blk[me], dx[me], dn[me], rng, 1999)
        a = {"nominal_boot_lb": lb}
        rl, nl, xl = C.ratio(J0, s_lab & m & ell, float(nu["pbar_sector"]))
        a["same_label"] = {"rho": rl, "n_same": nl, "j_same": xl}
        for h in C.WIN_ARMS:
            ph, _, _ = PR.den_pool(T[C.PART], PF, J[h], me, rng, 200)
            r_, n_, x_ = C.ratio(J[h], s_real & me, ph)
            a[f"win_{int(h)}h"] = {"rho": r_, "n_same": n_, "j_same": x_, "pbar": ph}
        mall = m & ela
        pa_all, _, _ = PR.den_pool(T[C.PART_ARM], PF, J0, mall, rng, 200)
        r_, n_, x_ = C.ratio(J0, s_all & mall, pa_all)
        a["partition_all"] = {"rho": r_, "n_same": n_, "j_same": x_, "pbar": pa_all}
        mo = (PF["era"] == e) & ~PF["same"] & el
        po, _, _ = PR.den_pool(T[C.PART], PF, J0, mo, rng, 200)
        r_, n_, x_ = C.ratio(J0, s_real & mo, po)
        a["opposite_direction"] = {"rho": r_, "n_same": n_, "j_same": x_, "pbar": po}
        mb = m & both_bb
        a["both_btc_beta_vs_eligible"] = {"p_j": float((J0 & mb).sum() / mb.sum()) if mb.sum() else None, "n": int(mb.sum()),
                                          "ratio_to_pbar": float((J0 & mb).sum() / mb.sum() / pbar) if mb.sum() and pbar > 0 else None}
        a["all_same_dir_pairs"] = {"p_j": float((J0 & m).sum() / m.sum()) if m.sum() else None, "n": int(m.sum())}
        arms[e] = a
    vd = C.verdicts(cells, C.IS)
    return {"cells": cells, "arms": arms, "verdict": vd, "p_decisive_hi": max(cells[e].get("p_hi", 1.0) or 1.0 for e in C.IS),
            "p_decisive_lo": max(cells[e].get("p_lo", 1.0) or 1.0 for e in C.IS)}


def osa(L: dict, pb: dict, nb: dict) -> dict:
    from ai_trader.research.edge20 import book as B

    cd, K, oidx = L["cd"], L["K"], L["oidx"]
    TD = PR.trade_days(L)
    bk = {arm: B.run_book(cd, oidx, K.table(arm))["admitted"] for arm in ("none", "sector", C.PART, C.PART_ARM)}
    cells, comp, arms = {}, {}, {}
    for k, e in enumerate(C.SEGS):
        d0, d1 = C.era_days(e)
        s = {arm: PR.book_series(TD, a, d0, d1) for arm, a in bk.items()}
        D = C.es(s[C.PART]) - C.es(s["sector"])
        nz = [np.asarray(nb[k2][e], float) for k2 in ("cluster_monthly", "sector_monthly", "cluster_persistent")]
        c = C.d_cell(D, nz)
        thr = pb["null"][e]
        assert abs(c["hi"] - thr["hi"]) < 1e-12 and abs(c["lo"] - thr["lo"]) < 1e-12
        cells[e] = {**c, "ES5_lab": C.es(s["sector"]), "ES5_clus": C.es(s[C.PART]), "days": int(d1 - d0)}
        blk = (np.arange(d0, d1) - d0) // C.BLOCK_D
        comp[e] = {"swap_ideation": C.swap_test(s["sector"], s[C.PART], blk, np.random.default_rng(C.SEED + 800 + k))}
        arms[e] = {arm: {"ES1": C.es(v, 0.01), "ES5": C.es(v), "ES10": C.es(v, 0.10), "worst_day": float(v.min()), "mean_day": float(v.mean()),
                         "sd_day": float(v.std(ddof=1))} for arm, v in s.items()}
        arms[e]["all_minus_sector_ES5"] = C.es(s[C.PART_ARM]) - C.es(s["sector"])
        arms[e]["corr_daily_lab_vs_sector"] = float(np.corrcoef(s["sector"], s[C.PART])[0, 1])
    vd = C.verdicts(cells, C.IS)
    return {"cells": cells, "companions": comp, "arms": arms, "verdict": vd, "p_decisive_hi": max(cells[e]["p_hi"] for e in C.IS),
            "p_decisive_lo": max(cells[e]["p_lo"] for e in C.IS)}


def main() -> dict:
    pr = C.gate()
    pa, pb = C.load("premise_a.json"), C.load("premise_b.json")
    na, nb = C.load("premise_nulls_a.json"), C.load("premise_nulls_b.json")
    L = PR.load_all()
    assert L["syms"] == pa["symbols"] and len(L["closed"]) == pa["rb1"]["n_closed"]
    PF = PR.pair_frame(L)
    assert len(PF["t"]) == pa["n_pairs"]
    mc = mec(L, PF, pa, na)
    C.log("[run] MEC", {e: (c.get("rho"), c["n_same"], c.get("j_same"), c["pass"], c["contra"]) for e, c in mc["cells"].items()}, mc["verdict"])
    oc = osa(L, pb, nb)
    C.log("[run] OSA", {e: (round(c["D"], 4), c["pass"], c["contra"]) for e, c in oc["cells"].items()}, oc["verdict"])
    p = {"MEC-CLUS-JOINTSTOP": mc["p_decisive_hi"], "OSA-CLUSRISK-BOOK": oc["p_decisive_hi"]}
    plo = {"MEC-CLUS-JOINTSTOP": mc["p_decisive_lo"], "OSA-CLUSRISK-BOOK": oc["p_decisive_lo"]}
    fam = C.ledger_family("DESKAUD")
    n_f, n_p = C.n_trials(fam), C.n_trials("PROGRAM")
    mult = {"p_decisive_hi": p, "p_decisive_lo": plo, "holm_hi": C.holm(p), "holm_lo": C.holm(plo), "ledger_family": fam, "n_trials": {fam: n_f, "PROGRAM": n_p},
            "sidak_hi": {k: {fam: C.sidak(v, n_f), "PROGRAM": C.sidak(v, n_p)} for k, v in p.items()},
            "sidak_lo": {k: {fam: C.sidak(v, n_f), "PROGRAM": C.sidak(v, n_p)} for k, v in plo.items()}}
    res = {"mec": mc, "osa": oc, "multiplicity": mult, "tier3a": {k: False for k in p}, "premise_all_pass": pr["all_pass"]}
    C.save("res.json", res)
    C.log("[run] multiplicity", mult)
    return res


if __name__ == "__main__":
    main()
