"""OVL-TSTOP72-WS16, OVL-CLUSCAP-WS16 and D-CLUSBLOCK: the registered statistics (refuse to start before D-EDGE20-P passed, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.edge20.run

OVL-TSTOP72-WS16. The stream's closed trades (book.walk, k 4.0), per era by entry; per trade d = R(72 h time stop) - R(signal exit)
(book.time_stop_r; identical entries; unchanged when the stop or the signal exit came first). D = sum d / n over the era's trades
= mean net R (72 h) - mean net R (signal exit); blocks of 30 calendar days from the era start; t = D / se (common.t_stat, CR1 over
the blocks). Registered reading (premise amendment 1): pass iff D > 0 and t > the era's design-null hi; contra iff D < 0 and
t < lo (premise_a.json null[e].design_t; the real-noise worlds of both skews); p_hi / p_lo against the stored null t samples.
common.verdicts over E1, E2, E3 (IS) and HO. Companions (no verdict weight): the ideation's block label-swap test (EDGE19's rule;
miscalibrated, premise), the studentized block bootstrap, the D-scale design thresholds; arms 24 h / 120 h and the labelled post
hoc 1,200 h backstop; winners' and losers' parts of D; the HO arm with open trades marked at the last close.
OVL-CLUSCAP-WS16. The 3-slot books (book.run_book) with the sector-label clause (arm 0) and the 'lab' cluster clause (arm 1),
btc_beta unchanged; per era D = S_clus - S_lab (net R per day of admitted closed trades, by entry), t over every 30-day block of
the era (book.era_block_vec); pass iff D > 0 and t > hi, contra iff D < 0 and t < lo (premise_b.json design_t; placebo pairs of
both structures). common.verdicts over E2, E3 (IS) and HO; E1 descriptive. Companions: the flip test; the 'all' partition arm;
the no-clause book; per-arm S, trades and mean R.
D-CLUSBLOCK. The premise's outcome-free counts (premise_b.json counts_clusblock) restated with the admitted sets' hash.
Multiplicity: Holm over the two ids on each id's decisive p (the largest IS-era one-sided p in the H1 direction); Sidak at origin's
ledger N (TREND_OVERLAY via 'TRISK', PROGRAM).
"""

from __future__ import annotations

import hashlib

import numpy as np

from . import book as B
from . import common as C


def _cell(D: float, t: float, thr: dict, tnulls: list[np.ndarray]) -> dict:
    ph = max(float((1 + np.sum(x[np.isfinite(x)] >= t)) / (np.isfinite(x).sum() + 1)) for x in tnulls)
    pl = max(float((1 + np.sum(x[np.isfinite(x)] <= t)) / (np.isfinite(x).sum() + 1)) for x in tnulls)
    return {"D": float(D), "t": float(t), "hi": thr["hi"], "lo": thr["lo"], "p_hi": ph, "p_lo": pl,
            "pass": bool(D > 0 and t > thr["hi"]), "contra": bool(D < 0 and t < thr["lo"])}


def tstop(st: dict, closed: list[dict], opened: list[dict], pa: dict, na: dict) -> dict:
    from ai_trader.agent import trend_sleeves as TS

    costs = TS._costs()
    rows = []
    for t in closed:
        p = st["data"][t["symbol"]]["path"]
        r = {"entry_ms": int(t["entry_ms"]), "R": float(t["net_r"]), "win": float(t["net_r"]) > 0}
        for h in (C.TS_H, *C.ARM_H, *C.ARM_H_POSTHOC):
            r[f"R{int(h)}"], r[f"f{int(h)}"] = B.time_stop_r(t, p, h, costs)
        rows.append(r)
    ent = np.asarray([r["entry_ms"] for r in rows], np.int64)
    R = np.asarray([r["R"] for r in rows])
    win = np.asarray([r["win"] for r in rows])
    cells, comp, arms, parts = {}, {}, {}, {}
    for k, e in enumerate(C.SEGS):
        lo, hi = C.ERAS[e]
        m = (ent >= lo) & (ent < hi)
        blk = C.block_ids(ent[m], lo)
        u, inv = np.unique(blk, return_inverse=True)
        n_b = np.bincount(inv).astype(float)

        def stat(h, mm=m, inv=inv, n_b=n_b):
            d = np.asarray([rows[i][f"R{int(h)}"] for i in np.flatnonzero(mm)]) - R[mm]
            d_b = np.bincount(inv, weights=d)
            D, tt = C.t_stat(d_b, n_b)
            return float(D[0]), float(tt[0]), d, d_b

        D, tt, d, d_b = stat(C.TS_H)
        nu = na[e]
        cells[e] = {**_cell(D, tt, pa["null"][e]["design_t"], [np.asarray(nu["t_left"]), np.asarray(nu["t_right"])]), "n": int(m.sum()), "blocks": int(len(u)),
                    "meanR_signal": float(R[m].mean()), "meanR_72h": float(R[m].mean() + D), "fired": int(sum(rows[i]["f72"] for i in np.flatnonzero(m)))}
        rng = np.random.default_rng(C.SEED + 1000 + k)
        comp[e] = {"flip_ideation": C.flip_test(d_b, float(n_b.sum()), rng), "boot_t": C.boot_t(d_b, n_b, rng),
                   "design_D": C.design_cell(D, [np.asarray(nu["D_left"]), np.asarray(nu["D_right"])], pa["null"][e]["design_D_companion"])}
        w = win[m]
        parts[e] = {"winners": int(w.sum()), "losers": int((~w).sum()), "sum_d_winners": float(d[w].sum()), "sum_d_losers": float(d[~w].sum()),
                    "mean_d_winners": float(d[w].mean()) if w.any() else None, "mean_d_losers": float(d[~w].mean()) if (~w).any() else None,
                    "winner_R_kept_share": float((R[m][w] + d[w]).sum() / R[m][w].sum()) if w.any() else None,
                    "losers_fired": int(sum(rows[i]["f72"] for i in np.flatnonzero(m)[~w])), "sum_R_signal": float(R[m].sum()), "sum_R_72h": float(R[m].sum() + d.sum())}
        arms[e] = {}
        for h in (*C.ARM_H, *C.ARM_H_POSTHOC):
            Dh, th, _, _ = stat(h)
            arms[e][str(int(h))] = {"D": Dh, "t": th, "meanR": float(R[m].mean() + Dh), "post_hoc": h in C.ARM_H_POSTHOC}
    # HO arm: open trades (entered in HO) marked at the last close for the signal arm; the time stop applies where it fired
    from ai_trader.agent.trend_sleeves import net_r

    lo, hi = C.ERAS["HO"]
    extra_s, extra_t = [], []
    for o in opened:
        if lo <= o["entry_ms"] < hi:
            p = st["data"][o["symbol"]]["path"]
            last = float(np.asarray(p["c"], float)[-1])
            m2m = float(net_r(int(o["side"]), float(o["entry"]), float(o["stop"]), last, costs=costs))
            r72, fired = B.time_stop_r({**o, "net_r": m2m}, p, C.TS_H, costs)
            extra_s.append(m2m)
            extra_t.append(r72 if fired else m2m)
    mh = (ent >= lo) & (ent < hi)
    r72h = np.asarray([rows[i]["R72"] for i in np.flatnonzero(mh)])
    ho_open = {"n_open": len(extra_s), "meanR_signal": float(np.r_[R[mh], extra_s].mean()), "meanR_72h": float(np.r_[r72h, extra_t].mean()),
               "D": float(np.r_[r72h, extra_t].mean() - np.r_[R[mh], extra_s].mean())}
    vd = C.verdicts(cells, C.TS_IS)
    return {"cells": cells, "companions": comp, "parts": parts, "arms": arms, "ho_with_open": ho_open, "verdict": vd,
            "p_decisive_hi": max(cells[e]["p_hi"] for e in C.TS_IS), "p_decisive_lo": max(cells[e]["p_lo"] for e in C.TS_IS)}


def cluscap(st: dict, closed: list[dict], opened: list[dict], pb: dict, nb: dict) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.redata import sect as RS

    K = B.Classes(st["symbols"], RS.effective_labels())
    cd = B.candidates(closed, opened, list(TS.UNIVERSE_L))
    oidx = K.origin_index(cd["entry_ms"])
    bk = {arm: B.run_book(cd, oidx, K.table(arm))["admitted"] for arm in ("none", "sector", C.PART, C.PART_ARM)}
    hashes = {arm: hashlib.sha256(np.packbits(a).tobytes()).hexdigest()[:16] for arm, a in bk.items()}
    cells, comp, arms, desc = {}, {}, {}, {}
    for k, e in enumerate(C.SEGS):
        ev = B.era_block_vec(cd, bk["sector"], bk[C.PART], e)
        D, t = C.t_stat(ev["d_all"], ev["w_all"])
        tn = [np.asarray(nb["t"]["cluster_structure"][e], float), np.asarray(nb["t"]["sector_structure"][e], float)]
        cells[e] = {**_cell(float(D[0]), float(t[0]), pb["design_t"][e], tn), "S_lab": ev["S0"], "S_clus": ev["S1"], "n_lab": ev["n0"], "n_clus": ev["n1"],
                    "blocks": int(len(ev["d_all"])), "days": float(ev["w_all"].sum())}
        comp[e] = {"flip_ideation": C.flip_test(ev["d_all"], float(ev["w_all"].sum()), np.random.default_rng(C.SEED + 2000 + k))}
        ea = B.era_block_vec(cd, bk["sector"], bk[C.PART_ARM], e)
        Da, ta = C.t_stat(ea["d_all"], ea["w_all"])
        en = B.era_block_vec(cd, bk["none"], bk["sector"], e)
        ec = B.era_block_vec(cd, bk["none"], bk[C.PART], e)
        arms[e] = {"all_vs_sector": {"D": float(Da[0]), "t": float(ta[0]), "S_all": ea["S1"], "n_all": ea["n1"]},
                   "no_clause": {"S_none": en["S0"], "n_none": en["n0"], "sector_minus_none": en["S1"] - en["S0"], "clus_minus_none": ec["S1"] - ec["S0"]}}
        m = B.era_mask(cd, e) & np.isfinite(cd["R"])
        for arm in ("none", "sector", C.PART, C.PART_ARM):
            a = m & bk[arm]
            desc.setdefault(e, {})[arm] = {"n": int(a.sum()), "meanR": float(cd["R"][a].mean()) if a.any() else None, "sumR": float(cd["R"][a].sum())}
        a0, a1 = m & bk["sector"], m & bk[C.PART]
        desc[e]["own_trades"] = {"sector_only_n": int((a0 & ~a1).sum()), "sector_only_meanR": float(cd["R"][a0 & ~a1].mean()) if (a0 & ~a1).any() else None,
                                 "clus_only_n": int((a1 & ~a0).sum()), "clus_only_meanR": float(cd["R"][a1 & ~a0].mean()) if (a1 & ~a0).any() else None}
    vd = C.verdicts(cells, C.CC_IS)
    return {"cells": cells, "companions": comp, "arms": arms, "desc": desc, "verdict": vd, "admitted_hash": hashes,
            "p_decisive_hi": max(cells[e]["p_hi"] for e in C.CC_IS), "p_decisive_lo": max(cells[e]["p_lo"] for e in C.CC_IS)}


def main() -> dict:
    pr = C.gate()
    pa, pb = C.load("premise_a.json"), C.load("premise_b.json")
    na, nb = C.load("premise_nulls_a.json"), C.load("premise_nulls_b.json")
    st = B.stream()
    closed, opened = B.walk(st)
    assert st["symbols"] == pa["symbols"] and len(closed) == pa["n_closed"]
    ts = tstop(st, closed, opened, pa, na)
    C.log("[run] TSTOP72", {e: (round(c["D"], 4), round(c["t"], 2), c["pass"], c["contra"]) for e, c in ts["cells"].items()}, ts["verdict"])
    cc = cluscap(st, closed, opened, pb, nb)
    C.log("[run] CLUSCAP", {e: (round(c["D"], 5), round(c["t"], 2), c["pass"], c["contra"]) for e, c in cc["cells"].items()}, cc["verdict"])
    p = {"OVL-TSTOP72-WS16": ts["p_decisive_hi"], "OVL-CLUSCAP-WS16": cc["p_decisive_hi"]}
    plo = {"OVL-TSTOP72-WS16": ts["p_decisive_lo"], "OVL-CLUSCAP-WS16": cc["p_decisive_lo"]}
    fam = C.ledger_family("TRISK")
    n_f, n_p = C.n_trials(fam), C.n_trials("PROGRAM")
    mult = {"p_decisive_hi": p, "p_decisive_lo": plo, "holm_hi": C.holm(p), "holm_lo": C.holm(plo), "ledger_family": fam, "n_trials": {fam: n_f, "PROGRAM": n_p},
            "sidak_hi": {k: {fam: C.sidak(v, n_f), "PROGRAM": C.sidak(v, n_p)} for k, v in p.items()},
            "sidak_lo": {k: {fam: C.sidak(v, n_f), "PROGRAM": C.sidak(v, n_p)} for k, v in plo.items()}}
    tier3a = {k: False for k in p}                  # overlays: tier3a only after a clean holdout pass (SC-1); set by record if HO supports
    res = {"tstop72": ts, "cluscap": cc, "clusblock": pb["counts_clusblock"], "multiplicity": mult, "tier3a": tier3a, "premise_all_pass": pr["all_pass"]}
    C.save("res.json", res)
    C.log("[run] multiplicity", mult)
    return res


if __name__ == "__main__":
    main()
