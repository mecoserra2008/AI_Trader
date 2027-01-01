"""MEC-TSTOP-R72SIGN, OVL-TSTOPCOND-WS16, OVL-TSTOPSLOT-WS16 and D-SLOTBIND's conditional rows: the registered statistics (refuse to
start before D-TSTOPX-P passed, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tstopx.run

MEC-TSTOP-R72SIGN. EDGE20's stream (edge20.book.walk, k 4.0), closed trades by entry era; the primary population = trades still open
at the 72 h mark (edge20.book.time_stop_r fired: the first 4h close at or after entry + 72 h comes before the trade's own exit);
u = 1 iff the open net R there (taker exit at that close, config costs) < 0; winner iff the signal-exit net R > 0. l - w = share of
losers with u = 1 - share of winners with u = 1. Registered reading: pass iff l - w > max(0.20, hi), contra iff l - w < lo (premise
circular-shift rank-world thresholds, premise_a.json mec_null[e].thresholds; p against premise_nulls_a.json); common.verdicts over
E1, E2, E3 and HO. Arms (no verdict weight): all closed trades with those closed before the mark counted as losers with u = 1; the
48 h and 120 h marks; u at R < -0.5; the share of winners' total R earned by winners with u = 1.
OVL-TSTOPCOND-WS16. Identical entries; per closed trade d = R(conditional) - R(signal), R(conditional) = the 72 h mark's R if the
trade is open there with R < 0, else the signal R (common.cond_r). D = mean d per era; t over 30-day blocks (CR1, common.t_stat);
pass iff D > 0 and t > hi, contra iff D < 0 and t < lo (EDGE20's registered thresholds, regenerated exactly by the premise; p
against EDGE20's stored null t samples). Companions: the ideation's label-swap test and the studentized bootstrap (both
miscalibrated, EDGE20); arms 48 h / 120 h / R < -0.5; winners' and losers' parts; the HO arm with open trades marked at the last
close.
OVL-TSTOPSLOT-WS16. The 3-slot first-come book with NO per-class cap (premise amendment: the live engine has none), candidates from
2021-01-01, no re-entry: arm 0 signal exits, arm 1 the 72 h time stop with its freed slots re-used by later candidates (a refused
candidate never enters late); R of admitted trades = their own exit's net R (time-stopped trades, incl. positions open at the data
end whose stop fired, at the mark's R). D = S_72 - S_sig (net R per day of admitted trades with a finite R, by entry), t over every
30-day block (weights days); pass iff D > 0 and t > hi, contra iff D < 0 and t < lo (premise_b.json slot_null[e].design_t).
Arms: the conditional 72 h stop with recycling; the sector-cap book; LABELLED POST HOC 900 h / 1,200 h backstops.
D-SLOTBIND (conditional rows): the premise's outcome-free rows plus the conditional rule's admitted / refused / hours-full counts.
Multiplicity: Holm over the three ids on each id's decisive p (the largest IS-era one-sided p in the H1 direction); Sidak at
origin's ledger N (MEC via 'DESKAUD', the overlays via 'TRISK'; PROGRAM).
"""

from __future__ import annotations

import json

import numpy as np

from ai_trader.research.edge20 import book as B
from ai_trader.research.edge20 import common as E20

from . import common as C
from . import premise as P


def _marks(trades: list[dict], paths: dict, H: float, costs: dict) -> list[tuple]:
    return [B.time_stop_r(t, paths[t["symbol"]], H, costs) for t in trades]


def mec(closed, paths, costs, pa, na) -> dict:
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    R = np.asarray([t["net_r"] for t in closed], float)
    mk = {H: _marks(closed, paths, H, costs) for H in (C.TS_H, *C.MARK_ARMS)}
    cells, arms, desc = {}, {}, {}
    for e in C.SEGS:
        lo, hi = C.ERAS[e]
        m = (ent >= lo) & (ent < hi)
        ix = np.flatnonzero(m)
        win = R[ix] > 0
        f72 = np.asarray([mk[C.TS_H][i][1] for i in ix], bool)
        r72 = np.asarray([mk[C.TS_H][i][0] if mk[C.TS_H][i][1] else np.nan for i in ix], float)
        u = r72[f72] < 0
        x = C.lw(u, win[f72])
        nulls = [np.asarray(v, float) for v in na[e].values()]
        cells[e] = {**C.mec_cell(x, pa["mec_null"][e]["thresholds"], nulls), "n": int(f72.sum()), "winners": int(win[f72].sum()), "losers": int((~win[f72]).sum()),
                    "l": float(u[~win[f72]].mean()), "w": float(u[win[f72]].mean()), "u_share": float(u.mean())}
        uf = np.where(f72, r72 < 0, True)            # all closed trades; closed before the mark = u 1 (all losers by construction)
        a = {"all_closed": {"lw": C.lw(uf, win), "n": int(len(ix)), "closed_before_mark": int((~f72).sum()), "winners_closed_before": int((win & ~f72).sum())}}
        for H in C.MARK_ARMS:
            fH = np.asarray([mk[H][i][1] for i in ix], bool)
            rH = np.asarray([mk[H][i][0] if mk[H][i][1] else np.nan for i in ix], float)
            a[f"mark_{int(H)}h"] = {"lw": C.lw(rH[fH] < 0, win[fH]), "n": int(fH.sum()), "l": float((rH[fH] < 0)[~win[fH]].mean()),
                                    "w": float((rH[fH] < 0)[win[fH]].mean()) if win[fH].any() else None}
        ud = r72[f72] < C.U_DEEP
        a["u_below_-0.5"] = {"lw": C.lw(ud, win[f72]), "l": float(ud[~win[f72]].mean()), "w": float(ud[win[f72]].mean())}
        arms[e] = a
        Rw = R[ix][f72][win[f72]]
        uw = u[win[f72]]
        desc[e] = {"winner_R_share_u1": float(Rw[uw].sum() / Rw.sum()) if Rw.sum() > 0 else None, "winners_u1": int(uw.sum()),
                   "mean_R_winners_u1": float(Rw[uw].mean()) if uw.any() else None, "mean_R_winners_u0": float(Rw[~uw].mean()) if (~uw).any() else None,
                   "losers_u0": int((~u[~win[f72]]).sum()), "mean_R72_losers_u0": float(r72[f72][~win[f72]][~u[~win[f72]]].mean()) if (~u[~win[f72]]).any() else None}
    vd = C.verdicts(cells, C.IS)
    return {"cells": cells, "arms": arms, "desc": desc, "verdict": vd, "p_decisive_hi": max(cells[e]["p_hi"] for e in C.IS),
            "p_decisive_lo": max(cells[e]["p_lo"] for e in C.IS)}


def cond(closed, opened, paths, costs, pa) -> dict:
    from ai_trader.agent.trend_sleeves import net_r

    na20 = json.loads(P.E20_NA.read_text(encoding="utf-8"))
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    R = np.asarray([t["net_r"] for t in closed], float)
    mk = {H: _marks(closed, paths, H, costs) for H in (C.TS_H, *C.MARK_ARMS)}

    def dvec(H, cut, ix):
        return np.asarray([C.cond_r(R[i], mk[H][i][0], mk[H][i][1], cut) for i in ix]) - R[ix]

    cells, comp, arms, parts = {}, {}, {}, {}
    for k, e in enumerate(C.SEGS):
        lo, hi = C.ERAS[e]
        ix = np.flatnonzero((ent >= lo) & (ent < hi))
        blk = C.block_ids(ent[ix], lo)
        _, inv = np.unique(blk, return_inverse=True)
        n_b = np.bincount(inv).astype(float)
        d = dvec(C.TS_H, 0.0, ix)
        d_b = np.bincount(inv, weights=d)
        D, t = C.t_stat(d_b, n_b)
        tn = [np.asarray(na20[e]["t_left"], float), np.asarray(na20[e]["t_right"], float)]
        cells[e] = {**C.t_cell(float(D[0]), float(t[0]), pa["cond_thresholds"][e], tn), "n": int(len(ix)), "blocks": int(len(n_b)),
                    "meanR_signal": float(R[ix].mean()), "meanR_cond": float(R[ix].mean() + D[0]), "cut": int(sum(bool(mk[C.TS_H][i][1] and mk[C.TS_H][i][0] < 0) for i in ix))}
        rng = np.random.default_rng(C.SEED + 1000 + k)
        comp[e] = {"flip_ideation": E20.flip_test(d_b, float(n_b.sum()), rng), "boot_t": E20.boot_t(d_b, n_b, rng)}
        win = R[ix] > 0
        cutm = np.asarray([mk[C.TS_H][i][1] and mk[C.TS_H][i][0] < 0 for i in ix], bool)
        parts[e] = {"winners": int(win.sum()), "losers": int((~win).sum()), "winners_cut": int((cutm & win).sum()), "losers_cut": int((cutm & ~win).sum()),
                    "sum_d_winners": float(d[win].sum()), "sum_d_losers": float(d[~win].sum()),
                    "mean_d_cut_winners": float(d[cutm & win].mean()) if (cutm & win).any() else None,
                    "mean_d_cut_losers": float(d[cutm & ~win].mean()) if (cutm & ~win).any() else None,
                    "winner_R_kept_share": float((R[ix][win] + d[win]).sum() / R[ix][win].sum()) if win.any() else None,
                    "sum_R_signal": float(R[ix].sum()), "sum_R_cond": float(R[ix].sum() + d.sum())}
        arms[e] = {}
        for name, H, cut in (("48h", 48.0, 0.0), ("120h", 120.0, 0.0), ("72h_R<-0.5", C.TS_H, C.U_DEEP)):
            dd = dvec(H, cut, ix)
            Dh, th = C.t_stat(np.bincount(inv, weights=dd), n_b)
            arms[e][name] = {"D": float(Dh[0]), "t": float(th[0]), "meanR": float(R[ix].mean() + Dh[0])}
    lo, hi = C.ERAS["HO"]
    xs, xc = [], []
    for o in opened:
        if lo <= o["entry_ms"] < hi:
            p = paths[o["symbol"]]
            m2m = float(net_r(int(o["side"]), float(o["entry"]), float(o["stop"]), float(np.asarray(p["c"], float)[-1]), costs=costs))
            r72, fired = B.time_stop_r({**o, "net_r": m2m}, p, C.TS_H, costs)
            xs.append(m2m)
            xc.append(C.cond_r(m2m, r72, fired))
    mh = (ent >= lo) & (ent < hi)
    rc = [C.cond_r(R[i], mk[C.TS_H][i][0], mk[C.TS_H][i][1]) for i in np.flatnonzero(mh)]
    ho_open = {"n_open": len(xs), "D": float(np.mean(np.r_[rc, xc]) - np.mean(np.r_[R[mh], xs]))}
    vd = C.verdicts(cells, C.IS)
    return {"cells": cells, "companions": comp, "parts": parts, "arms": arms, "ho_with_open": ho_open, "verdict": vd,
            "p_decisive_hi": max(cells[e]["p_hi"] for e in C.IS), "p_decisive_lo": max(cells[e]["p_lo"] for e in C.IS)}


def slot(st, closed, opened, paths, costs, pb, nb) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.redata import sect as RS

    K = B.Classes(st["symbols"], RS.effective_labels())
    cd = B.candidates(closed, opened, list(TS.UNIVERSE_L))
    oidx = K.origin_index(cd["entry_ms"])
    tabs = {"none": K.table("none"), "sector": K.table("sector")}
    tr = cd["trades"]
    Rs = cd["R"]
    mk = {H: _marks(tr, paths, H, costs) for H in (C.TS_H, *C.BACKSTOPS)}

    def r_of(H, cond=False):
        out = Rs.copy()
        for i, (r, f) in enumerate(mk[H]):
            if f and (not cond or r < 0):
                out[i] = r
        return out

    condmap = {i: bool(f and r < 0) for i, (r, f) in enumerate(mk[C.TS_H])}
    rules = {"signal": (cd["exit_ms"].copy(), Rs), "72": (C.exit_times(paths, tr, C.TS_H), r_of(C.TS_H)),
             "cond72": (C.exit_times(paths, tr, C.TS_H, cond=condmap), r_of(C.TS_H, cond=True))}
    for H in C.BACKSTOPS:
        rules[str(int(H))] = (C.exit_times(paths, tr, H), r_of(H))
    adm = {}
    for rule, (ex, _) in rules.items():
        for arm, tab in tabs.items():
            adm[(rule, arm)] = B.run_book({**cd, "exit_ms": ex}, oidx, tab)
    cells, arms = {}, {}
    for e in C.SEGS:
        v = C.block_vec(cd["entry_ms"], rules["signal"][1], adm[("signal", "none")]["admitted"], rules["72"][1], adm[("72", "none")]["admitted"], e)
        D, t = C.t_stat(v["d"], v["w"])
        tn = [np.asarray(x, float) for x in nb[e].values()]
        cells[e] = {**C.t_cell(float(D[0]), float(t[0]), pb["slot_null"][e]["design_t"], tn), "S_sig": v["S0"], "S_72": v["S1"], "n_sig": v["n0"], "n_72": v["n1"],
                    "days": v["days"], "blocks": int(len(v["d"]))}
        arms[e] = {}
        for name, rule, arm in (("cond72_none", "cond72", "none"), ("72_sector", "72", "sector"), ("cond72_sector", "cond72", "sector"),
                                ("900_none_posthoc", "900", "none"), ("1200_none_posthoc", "1200", "none")):
            base = ("signal", arm)
            va = C.block_vec(cd["entry_ms"], rules["signal"][1], adm[base]["admitted"], rules[rule][1], adm[(rule, arm)]["admitted"], e)
            Da, ta = C.t_stat(va["d"], va["w"])
            arms[e][name] = {"D": float(Da[0]), "t": float(ta[0]), "S_base": va["S0"], "S_arm": va["S1"], "n_base": va["n0"], "n_arm": va["n1"]}
    # D-SLOTBIND's conditional rows (need the sign at the mark; computed after registration)
    sb = {}
    for e in C.SEGS:
        lo, hi = C.ERAS[e]
        m = (cd["entry_ms"] >= lo) & (cd["entry_ms"] < hi)
        sb[e] = {}
        for arm in tabs:
            r = adm[("cond72", arm)]
            hf = C.hours_full(cd["entry_ms"], rules["cond72"][0], r["admitted"], lo, min(hi, C.BN_END))
            sb[e][f"cond72|{arm}"] = {"admitted": int((r["admitted"] & m).sum()), "refused_slots": int(((r["why"] == 1) & m).sum()),
                                      "refused_clause": int(((r["why"] == 2) & m).sum()), "refused_held": int(((r["why"] == 3) & m).sum()), **hf}
    vd = C.verdicts(cells, C.IS)
    return {"cells": cells, "arms": arms, "slotbind_cond": sb, "verdict": vd, "p_decisive_hi": max(cells[e]["p_hi"] for e in C.IS),
            "p_decisive_lo": max(cells[e]["p_lo"] for e in C.IS)}


def main() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    pr = C.gate()
    pa, pb = C.load("premise_a.json"), C.load("premise_b.json")
    na, nb = C.load("premise_nulls_a.json"), C.load("premise_nulls_b.json")
    st = B.stream()
    closed, opened = B.walk(st)
    assert st["symbols"] == pa["symbols"] and len(closed) == pa["n_closed"]
    costs = TS._costs()
    paths = {s: st["data"][s]["path"] for s in st["symbols"]}
    mc = mec(closed, paths, costs, pa, na)
    C.log("[run] MEC", {e: (round(c["lw"], 4), round(c["l"], 3), round(c["w"], 3), c["pass"], c["contra"]) for e, c in mc["cells"].items()}, mc["verdict"])
    cc = cond(closed, opened, paths, costs, pa)
    C.log("[run] COND", {e: (round(c["D"], 4), round(c["t"], 2), c["pass"], c["contra"]) for e, c in cc["cells"].items()}, cc["verdict"])
    sl = slot(st, closed, opened, paths, costs, pb, nb)
    C.log("[run] SLOT", {e: (round(c["D"], 4), round(c["t"], 2), c["pass"], c["contra"]) for e, c in sl["cells"].items()}, sl["verdict"])
    ids = {"MEC-TSTOP-R72SIGN": mc, "OVL-TSTOPCOND-WS16": cc, "OVL-TSTOPSLOT-WS16": sl}
    p = {k: v["p_decisive_hi"] for k, v in ids.items()}
    plo = {k: v["p_decisive_lo"] for k, v in ids.items()}
    fam = {"MEC-TSTOP-R72SIGN": C.ledger_family("DESKAUD"), "OVL-TSTOPCOND-WS16": C.ledger_family("TRISK"), "OVL-TSTOPSLOT-WS16": C.ledger_family("TRISK")}
    nt = {f: C.n_trials(f) for f in set(fam.values())}
    n_p = C.n_trials("PROGRAM")
    mult = {"p_decisive_hi": p, "p_decisive_lo": plo, "holm_hi": C.holm(p), "holm_lo": C.holm(plo), "ledger_family": fam, "n_trials": {**nt, "PROGRAM": n_p},
            "sidak_hi": {k: {fam[k]: C.sidak(v, nt[fam[k]]), "PROGRAM": C.sidak(v, n_p)} for k, v in p.items()},
            "sidak_lo": {k: {fam[k]: C.sidak(v, nt[fam[k]]), "PROGRAM": C.sidak(v, n_p)} for k, v in plo.items()}}
    tier3a = {k: bool(k.startswith("OVL") and v["verdict"]["clean_holdout"] == "supports") for k, v in ids.items()}
    res = {"mec": mc, "cond": cc, "slot": sl, "slotbind": {"premise": pb["slotbind"], "cond": sl["slotbind_cond"]}, "multiplicity": mult, "tier3a": tier3a,
           "premise_all_pass": pr["all_pass"]}
    C.save("res.json", res)
    C.log("[run] multiplicity", mult)
    return res


if __name__ == "__main__":
    main()
