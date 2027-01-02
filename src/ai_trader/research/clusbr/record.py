"""CLUSBR bookkeeping (added after the run; not frozen): labelled post hoc diagnostics (no verdict weight), multiplicity, the result
rows via hypotheses.record and the captured appends.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.clusbr.record posthoc | record
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C
from . import premise as P

HALVES = (("2025H1", C.ms(2025, 1, 1), C.ms(2025, 7, 1)), ("2025H2", C.ms(2025, 7, 1), C.ms(2026, 1, 1)), ("2026H1", C.ms(2026, 1, 1), C.ms(2026, 7, 1)))


def _strat(y, f, a, key) -> float | None:
    """Stratified difference over the strata of `key`: sum_s w_s (mean_F,s - mean_A,s) / sum w_s, w_s = n_F n_A / (n_F + n_A)."""
    num = den = 0.0
    for s in np.unique(key[f | a]):
        fi, ai = f & (key == s), a & (key == s)
        nf, na = int(fi.sum()), int(ai.sum())
        if nf and na:
            w = nf * na / (nf + na)
            num += w * (y[fi].mean() - y[ai].mean())
            den += w
    return num / den if den else None


def posthoc() -> dict:
    """LABELLED POST HOC (chosen after the run; no verdict weight): (1) MEC's net R difference stratified by side (the pooled
    difference mixes a short-heavy F with the 2025-26 side drift SPECLIQ measured) and by side x 30-day block; (2) the
    difference and F's short share by calendar half-year (IS); (3) the breadth book's admitted trades split by side."""
    from ai_trader.research.bystream import common as BS

    S = BS.read_stream()
    Fe = P._feat()
    dz = C.design(S)
    f0, a0 = C.groups({"B": Fe["B"], "qual": Fe["qual"]})
    out = {}
    for sg in C.SEG_LIST:
        u = (dz["seg"] == sg) & dz["closed"] & np.isfinite(S["R"])
        f, a = f0 & u, a0 & u
        side = S["side"]
        out[sg] = {"side_stratified_D_R": _strat(S["R"], f, a, side), "side_stratified_D_hR": _strat(Fe["hR"], f, a, side),
                   "side_x_block_stratified_D_R": _strat(S["R"], f, a, side * 1000 + dz["blk"]),
                   "short_share_F": float(np.mean(side[f] < 0)), "short_share_A": float(np.mean(side[a] < 0)),
                   "raw_R_shorts_minus_longs_qualified": float(S["R"][u & Fe["qual"] & (side < 0)].mean() - S["R"][u & Fe["qual"] & (side > 0)].mean())}
    e = S["entry_ms"]
    out["halves"] = {}
    for name, lo, hi in HALVES:
        m = dz["closed"] & (e >= lo) & (e < hi) & np.isfinite(S["R"])
        f, a = f0 & m, a0 & m
        out["halves"][name] = {"D_R": float(S["R"][f].mean() - S["R"][a].mean()) if f.any() and a.any() else None,
                               "D_hR": float(Fe["hR"][f].mean() - Fe["hR"][a].mean()) if f.any() and a.any() else None,
                               "nF": int(f.sum()), "nA": int(a.sum()), "short_share_F": float(np.mean(S["side"][f] < 0)) if f.any() else None}
    # (3) breadth book admissions by side (3 slots)
    from ai_trader.research.specliq import common as SQ

    SQ.book_setup(S)
    rs = C.rsig(S)
    grids = {sg: SQ.seg_days(S, sg) for sg in C.SEG_LIST}
    sym = np.unique(S["symbol"], return_inverse=True)[1]
    bd = C.book_diff(S, C.breadth_rank(Fe["B"], Fe["qual"], sym), C.SLOTS, rs, grids, C.real_base(S, C.SLOTS, rs, grids))
    lo, hi = C.SEGS["IS"]
    bk = {}
    for name, adm in (("breadth", bd["adm1"]), ("firstcome", bd["adm0"])):
        ii = np.asarray(sorted(i for i in adm if lo <= e[i] < hi), np.int64)
        bk[name] = {"n": int(len(ii)), "short_share": float(np.mean(S["side"][ii] < 0)), "mean_R_short": float(rs[ii][S["side"][ii] < 0].mean()),
                    "mean_R_long": float(rs[ii][S["side"][ii] > 0].mean()) if (S["side"][ii] > 0).any() else None,
                    "top3_R_sum": float(np.sort(rs[ii])[-3:].sum()), "R_sum": float(rs[ii].sum()), "qualified_share": float(np.mean(Fe["qual"][ii]))}
    out["book_IS_admissions"] = bk
    C.save("posthoc.json", out)
    C.log("[posthoc]", out)
    return out


def record() -> list[dict]:
    from ai_trader.research.cryeq import common as CQ

    r = C.load("res.json")
    pr = C.load("premise.json")
    ph = C.load("posthoc.json")
    fam = {"MEC-CLUSBR-BY": "FORECAST", "OVL-CLUSBR-BOOK-BY": "TREND_OVERLAY"}
    lc = {"FORECAST": C.n_trials("FORECAST"), "TREND_OVERLAY": C.n_trials("TREND_OVERLAY"), "PROGRAM": C.n_trials("PROGRAM"),
          "family_DESKAUD": C.ledger_family("DESKAUD"), "family_TRISK": C.ledger_family("TRISK")}
    ps = {k: r[k]["decisive_p"] for k in fam}
    pc = {k: r[k]["p_contra"] for k in fam}
    hm, hc = CQ.holm(ps), CQ.holm(pc)
    sd = {k: {fam[k]: CQ.sidak(ps[k], lc[fam[k]]), "PROGRAM": CQ.sidak(ps[k], lc["PROGRAM"]),
              "contra_" + fam[k]: CQ.sidak(pc[k], lc[fam[k]]), "contra_PROGRAM": CQ.sidak(pc[k], lc["PROGRAM"])} for k in fam}
    commits = {"premise_commit": "062c447", "registered_commit": "9df5dec", "ledger_commit": "5a32b14"}
    rows = [C.record("D-CLUSBR-P", "pooled", "inconclusive",
                     {"result": "descriptive", "descriptive": True, "checks": pr["checks"], "all_pass": pr["all_pass"], "registered_lines": pr["registered"],
                      "power": pr["power"], "tier3a_eligible": False, **commits},
                     note="D-CLUSBR-P 10 / 10 checks; RB-1 exact (BYSTREAM same-cluster pairs, BYBOOK joint stops and admitted counts, SPECLIQ's three cells); line fix before registration (structure-only line miscalibrated: widest over structures and centred families).",
                     data="data/research/clusbr/premise.json")]
    for k in fam:
        for sg in C.SEG_LIST:
            c = r[k]["cells"][sg]
            m = {kk: c.get(kk) for kk in c}
            arms = r[k].get("arms") or {}
            m.update({"decisive_p": ps[k], "p_contra_IS": pc[k], "holm": hm[k], "holm_contra": hc[k], "sidak": sd[k], "n_trials": lc,
                      "arms": arms.get(sg) if k == "MEC-CLUSBR-BY" else {a: v.get(sg) for a, v in arms.items()},
                      "posthoc_labelled": ph, "prior": C.PRIOR[k], "family": C.FAMILY[k], "tier3a": False, "monte_carlo_floor": 1 / 1001,
                      "one_regime": True, **commits})
            if k == "MEC-CLUSBR-BY":
                h = r[k]["cells_hR_arm"][sg]
                m["hedged_R_arm"] = {**h, "verdict": r[k]["verdicts_hR_arm"][C.SEG_NAME[sg]]}
                note = (f"{sg}: net R, B >= 0.5 minus B < 0.5 = {c['mF']:+.3f} - {c['mA']:+.3f} = {c['D']:+.3f} R (n {c['nF']} / {c['nA']}), CR1 se {c['se']:.3f}, "
                        f"t {c['t']:+.2f} vs {c['hi']:.3f} / {c['lo']:.3f}; p_hi {c['p_hi']:.3f}, p_lo {c['p_lo']:.3f}. Hedged R (arm): {h['D']:+.3f}, t {h['t']:+.2f} "
                        f"vs {h['hi']:.3f} / {h['lo']:.3f}. Side-stratified net R D {ph[sg]['side_stratified_D_R']:+.3f} (post hoc)")
            else:
                note = (f"{sg}: breadth book - first-come, 3 slots: D {c['D']:+.4f} R/day (breadth {c['R_per_day_breadth']:+.4f}, first-come "
                        f"{c['R_per_day_firstcome']:+.4f}; {c['n_breadth']} / {c['n_firstcome']} trades, {c['days']} days), t {c['t']:+.2f} vs {c['hi']:.3f} / {c['lo']:.3f}; "
                        f"p_hi {c['p_hi']:.3f}")
            rows.append(C.record(k, C.SEG_NAME[sg], r[k]["verdicts"][C.SEG_NAME[sg]], m, note=note, data="data/research/clusbr/res.json"))
    C.save("multiplicity.json", {"decisive_p": ps, "p_contra": pc, "holm": hm, "holm_contra": hc, "sidak": sd, "n_trials": lc})
    C.log({"holm": hm, "holm_contra": hc, "sidak": sd, "n_trials": lc})
    return rows


if __name__ == "__main__":
    for part in sys.argv[1:] or ["posthoc", "record"]:
        {"posthoc": posthoc, "record": record}[part]()
