"""MEC-TSTOP-R72SIGN-BY, OVL-TSTOPDEEP-BY and OVL-BACKSTOP50-BY: the registered statistics on BYSTREAM's frozen Bybit-only stream
(refuse to start before bystream's gate and D-TSTOPBY-P passed, RB-1). Frozen at the premise commit.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tstopby.run

MEC-TSTOP-R72SIGN-BY. Closed trades of the segment still open at the 72 h mark (ts72_fired: edge20.book.time_stop_r's first 4h close
at or after entry + 72 h comes before the trade's own exit); u = 1 iff the open net R there (taker exit at that close, config
costs) < 0; winner iff the signal-exit net R > 0. l - w = share of losers with u = 1 - share of winners with u = 1. pass iff
l - w > max(0.20, hi), contra iff l - w < lo (premise_b.json mec_null[seg].thresholds; p against premise_nulls_b.json). Arms (no
verdict weight): all closed trades with those closed before the mark as u = 1; the 24 h and 120 h marks; u at R < -0.5; trades open
at the data end added by the sign of their last-close mark (TSTOP's censoring rule, elapsed > 72 h); the share of winners' total R
earned by winners with u = 1.
OVL-TSTOPDEEP-BY. Every trade entered in the segment (premise amendment: trades open at the data end included, signal R = the last
close's mark m2m_r); d = R(deep) - R(signal), R(deep) = the 72 h mark's R if the trade is open there with open net R < -0.5, else
the signal R. D = mean d; t = D / se (linearised CR1 over 30-day entry blocks); pass iff D > 0 and t > hi, contra iff D < 0 and
t < lo (premise_c.json ovl_null[seg].deep.design_t). Arms: closed trades only (the parents' population); the 72 h mark at R < 0
(TSTOPX's conditional stop on this stream); R < -0.5 at 24 h and 120 h; winners' / losers' parts.
OVL-BACKSTOP50-BY. Same population; d = R(backstop) - R(signal), R(backstop) = the 1,200 h mark's R if the trade is open there,
else the signal R. Non-inferiority: pass iff D > -0.05 and (D + 0.05) / se > hi; contra iff D < 0 and D / se < lo
(premise_c.json ovl_null[seg].backstop.design_t). Arms: closed trades only; parts (closed vs open at the data end; winners).
Multiplicity: Holm over the three ids on each id's decisive p (IS, H1 side: MEC p_hi, DEEP p_hi, BACKSTOP p_ni); Sidak at origin's
ledger N (MEC via 'DESKAUD' -> FORECAST, the overlays via 'TRISK' -> TREND_OVERLAY; PROGRAM).
"""

from __future__ import annotations

import numpy as np

from . import common as C


def _lw_arm(u: np.ndarray, win: np.ndarray) -> dict:
    return {"lw": C.lw(u, win), "n": int(len(u)), "l": float(u[~win].mean()) if (~win).any() else None, "w": float(u[win].mean()) if win.any() else None}


def mec_seg(F: dict, seg, thr: dict, nulls: list[np.ndarray]) -> dict:
    ms_ = C.mec_sample(F, seg)
    win, r72 = ms_["win"], ms_["r72"]
    u = r72 < 0
    x = C.lw(u, win)
    cell = {**C.mec_cell(x, thr, nulls), "n": int(len(u)), "winners": int(win.sum()), "losers": int((~win).sum()),
            "l": float(u[~win].mean()), "w": float(u[win].mean()), "u_share": float(u.mean())}
    me = C.seg_mask(F, seg)
    cl = me & F["closed"]
    wall = F["R_sig"][cl] > 0
    uall = np.where(F["f72"][cl], F["r72"][cl] < 0, True)
    arms = {"all_closed": {**_lw_arm(uall, wall), "closed_before_mark": int((~F["f72"][cl]).sum())}}
    for H in (24, 120):
        m = cl & F[f"f{H}"]
        arms[f"mark_{H}h"] = _lw_arm(F[f"r{H}"][m] < 0, F["R_sig"][m] > 0)
    arms["u_below_-0.5"] = _lw_arm(r72 < C.U_DEEP, win)
    op = me & ~F["closed"] & F["f72"]
    arms["with_open_by_mark_sign"] = {**_lw_arm(np.r_[u, F["r72"][op] < 0], np.r_[win, F["R_sig"][op] > 0]), "open_added": int(op.sum())}
    Rw = F["R_sig"][ms_["ix"]][win]
    uw = u[win]
    desc = {"winner_R_share_u1": float(Rw[uw].sum() / Rw.sum()) if Rw.sum() > 0 else None, "winners_u1": int(uw.sum()),
            "mean_R_winners_u1": float(Rw[uw].mean()) if uw.any() else None, "mean_R_winners_u0": float(Rw[~uw].mean()) if (~uw).any() else None,
            "mean_R_losers": float(F["R_sig"][ms_["ix"]][~win].mean())}
    return {"cell": cell, "arms": arms, "desc": desc}


def _dstat(F: dict, seg, d: np.ndarray, mask: np.ndarray) -> dict:
    d_b, n_b = C.blk_sums(d[mask], F["entry"][mask], seg)
    return C.t_se(d_b, n_b)


def deep_seg(F: dict, seg, thr: dict, tn: list[np.ndarray]) -> dict:
    me = C.seg_mask(F, seg)
    d = C.deep_r(F) - F["R_sig"]
    st = _dstat(F, seg, d, me)
    cell = {**C.t_cell(st["D"], st["t"], thr, tn), "se": st["se"], "n": st["n"], "blocks": st["G"], "meanR_signal": float(F["R_sig"][me].mean()),
            "meanR_deep": float(F["R_sig"][me].mean() + st["D"]), "cut": int((me & (d != 0)).sum()),
            "cut_fired": int((me & F["f72"] & np.isfinite(F["r72"]) & (F["r72"] < C.U_DEEP)).sum())}
    arms = {}
    cl = me & F["closed"]
    s = _dstat(F, seg, d, cl)
    arms["closed_only"] = {"D": s["D"], "t": s["t"], "n": s["n"]}
    for name, H, cut in (("72h_R<0", 72, 0.0), ("24h_R<-0.5", 24, C.U_DEEP), ("120h_R<-0.5", 120, C.U_DEEP)):
        dd = C.deep_r(F, H, cut) - F["R_sig"]
        s = _dstat(F, seg, dd, me)
        arms[name] = {"D": s["D"], "t": s["t"], "meanR": float(F["R_sig"][me].mean() + s["D"]), "cut": int((me & F[f"f{H}"] & (F[f"r{H}"] < cut)).sum())}
    win = F["R_sig"] > 0
    cutm = me & F["f72"] & (F["r72"] < C.U_DEEP)
    parts = {"winners": int((me & win).sum()), "losers": int((me & ~win).sum()), "winners_cut": int((cutm & win).sum()), "losers_cut": int((cutm & ~win).sum()),
             "sum_d_winners": float(d[me & win].sum()), "sum_d_losers": float(d[me & ~win].sum()),
             "mean_d_cut_winners": float(d[cutm & win].mean()) if (cutm & win).any() else None,
             "mean_d_cut_losers": float(d[cutm & ~win].mean()) if (cutm & ~win).any() else None,
             "winner_R_kept_share": float((F["R_sig"][me & win] + d[me & win]).sum() / F["R_sig"][me & win].sum()) if (me & win).any() else None,
             "open_at_end_cut": int((cutm & ~F["closed"]).sum()), "sum_d_open_at_end": float(d[me & ~F["closed"]].sum())}
    return {"cell": cell, "arms": arms, "parts": parts}


def backstop_seg(F: dict, seg, thr: dict, tn: list[np.ndarray]) -> dict:
    me = C.seg_mask(F, seg)
    d = C.backstop_r(F) - F["R_sig"]
    st = _dstat(F, seg, d, me)
    cell = {**C.ni_cell(st["D"], st["se"], thr, tn), "t": st["t"], "n": st["n"], "blocks": st["G"], "meanR_signal": float(F["R_sig"][me].mean()),
            "meanR_backstop": float(F["R_sig"][me].mean() + st["D"]), "fired": int((me & F["f1200"]).sum())}
    cl = me & F["closed"]
    s = _dstat(F, seg, d, cl)
    fired = me & F["f1200"]
    win = F["R_sig"] > 0
    arms = {"closed_only": {"D": s["D"], "t0": s["t"], "t_ni": (s["D"] - C.NI_MARGIN) / s["se"] if s["se"] > 0 else None, "n": s["n"]}}
    parts = {"fired_closed": int((fired & F["closed"]).sum()), "fired_open_at_end": int((fired & ~F["closed"]).sum()),
             "sum_d_closed": float(d[fired & F["closed"]].sum()), "sum_d_open_at_end": float(d[fired & ~F["closed"]].sum()),
             "fired_winners": int((fired & win).sum()), "mean_d_fired": float(d[fired].mean()) if fired.any() else None,
             "mean_R_sig_fired": float(F["R_sig"][fired].mean()) if fired.any() else None, "mean_R_backstop_fired": float(F["r1200"][fired].mean()) if fired.any() else None,
             "winner_R_kept_share": float((F["R_sig"][me & win] + d[me & win]).sum() / F["R_sig"][me & win].sum()) if (me & win).any() else None}
    return {"cell": cell, "arms": arms, "parts": parts}


def main() -> dict:
    from ai_trader.research.bystream import common as BS

    pr = C.gate()
    pb, pc = C.load("premise_b.json"), C.load("premise_c.json")
    nb, nc = C.load("premise_nulls_b.json"), C.load("premise_nulls_c.json")
    S = BS.read_stream()
    F = C.frame(S)
    mc, dp, bk = {}, {}, {}
    for seg in C.SEG_LIST:
        mc[seg] = mec_seg(F, seg, pb["mec_null"][seg]["thresholds"], [np.asarray(v, float) for v in nb[seg].values()])
        dp[seg] = deep_seg(F, seg, pc["ovl_null"][seg]["deep"]["design_t"], [np.asarray(v, float) for v in nc[seg]["deep"].values()])
        bk[seg] = backstop_seg(F, seg, pc["ovl_null"][seg]["backstop"]["design_t"], [np.asarray(v, float) for v in nc[seg]["backstop"].values()])
    out = {}
    for name, r in (("mec", mc), ("deep", dp), ("backstop", bk)):
        out[name] = {"cells": {s: r[s]["cell"] for s in C.SEG_LIST}, "arms": {s: r[s]["arms"] for s in C.SEG_LIST},
                     "extra": {s: r[s].get("desc") or r[s].get("parts") for s in C.SEG_LIST}}
        out[name]["verdict"] = C.seg_verdicts(out[name]["cells"])
    C.log("[run] MEC", {s: (round(c["lw"], 4), round(c["l"], 3), round(c["w"], 3), c["pass"], c["contra"]) for s, c in out["mec"]["cells"].items()}, out["mec"]["verdict"])
    C.log("[run] DEEP", {s: (round(c["D"], 4), round(c["t"], 2), c["pass"], c["contra"]) for s, c in out["deep"]["cells"].items()}, out["deep"]["verdict"])
    C.log("[run] BACKSTOP", {s: (round(c["D"], 4), round(c["t_ni"], 2), round(c["t0"], 2), c["pass"], c["contra"]) for s, c in out["backstop"]["cells"].items()},
          out["backstop"]["verdict"])
    ids = {"MEC-TSTOP-R72SIGN-BY": out["mec"], "OVL-TSTOPDEEP-BY": out["deep"], "OVL-BACKSTOP50-BY": out["backstop"]}
    p = {"MEC-TSTOP-R72SIGN-BY": out["mec"]["cells"]["IS"]["p_hi"], "OVL-TSTOPDEEP-BY": out["deep"]["cells"]["IS"]["p_hi"],
         "OVL-BACKSTOP50-BY": out["backstop"]["cells"]["IS"]["p_ni"]}
    plo = {"MEC-TSTOP-R72SIGN-BY": out["mec"]["cells"]["IS"]["p_lo"], "OVL-TSTOPDEEP-BY": out["deep"]["cells"]["IS"]["p_lo"],
           "OVL-BACKSTOP50-BY": out["backstop"]["cells"]["IS"]["p_contra"]}
    fam = {k: C.ledger_family(C.FAMILY[k]) for k in ids}
    nt = {f: C.n_trials(f) for f in set(fam.values())}
    n_p = C.n_trials("PROGRAM")
    mult = {"p_decisive_hi": p, "p_decisive_lo": plo, "holm_hi": C.holm(p), "holm_lo": C.holm(plo), "ledger_family": fam, "n_trials": {**nt, "PROGRAM": n_p},
            "sidak_hi": {k: {fam[k]: C.sidak(v, nt[fam[k]]), "PROGRAM": C.sidak(v, n_p)} for k, v in p.items()},
            "sidak_lo": {k: {fam[k]: C.sidak(v, nt[fam[k]]), "PROGRAM": C.sidak(v, n_p)} for k, v in plo.items()}}
    tier3a = {k: bool(k.startswith("OVL") and v["verdict"]["clean_holdout"] == "supports") for k, v in ids.items()}
    res = {**out, "multiplicity": mult, "tier3a": tier3a, "premise_all_pass": pr["all_pass"]}
    C.save("res.json", res)
    C.log("[run] multiplicity", mult)
    return res


if __name__ == "__main__":
    main()
