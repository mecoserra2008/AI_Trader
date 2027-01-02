"""CLUSEXIT bookkeeping (added after the run; not frozen): labelled post hoc diagnostics (no verdict weight), multiplicity, the result
rows via hypotheses.record and the captured appends.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.clusexit.record posthoc | record
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C
from . import premise as P

HALVES = (("2025H1", C.ms(2025, 1, 1), C.ms(2025, 7, 1)), ("2025H2", C.ms(2025, 7, 1), C.ms(2026, 1, 1)), ("2026H1", C.ms(2026, 1, 1), C.ms(2026, 7, 1)))
COMMITS = {"premise_commit": "fd0349f", "registered_commit": "d62d4a7", "ledger_commit": "13f962d"}


def posthoc() -> dict:
    """LABELLED POST HOC (chosen after the run; no verdict weight): the MEC difference (net and hedged R72) by calendar half-year of
    the state time, and R24 / R120-free reading: the share of same-cluster states whose R72 ends at the stop (stop hit within 72 h)
    against the comparator."""
    S, _ = P._stream()
    Z = P._states()
    rows, syms, sym_i, T = P._tables(S)
    dz = P._mec_design(S, Z, rows, sym_i, T, "IS")
    hy = Z["hR72"][Z["st_pos"]][dz["ui"]]
    stop_hit = (Z["TX"][Z["st_pos"]][dz["ui"]] < dz["st_c"] + C.H_R72 * C.H1) & (Z["TX"][Z["st_pos"]][dz["ui"]] > 0)
    out = {"halves": {}}
    for name, lo, hi in HALVES:
        m = (dz["st_c"] >= lo) & (dz["st_c"] < hi)
        if (dz["S"][m] > 0).sum() < 2:
            continue
        out["halves"][name] = {"D_R72": float(np.average(dz["y"][m], weights=dz["S"][m]) - np.average(dz["y"][m], weights=dz["w"][m])),
                               "D_hR72": float(np.nanmean(hy[m][dz["S"][m] > 0]) - np.average(np.nan_to_num(hy[m]), weights=dz["w"][m] * np.isfinite(hy[m]))),
                               "n_S": int(dz["S"][m].sum())}
    out["stop_hit_within_72h"] = {"S": float(np.average(stop_hit, weights=dz["S"])), "cmp": float(np.average(stop_hit, weights=dz["w"]))}
    C.save("posthoc.json", out)
    C.log("[posthoc]", out)
    return out


def record() -> list[dict]:
    from ai_trader.research.cryeq import common as CQ

    r = C.load("res.json")
    pr = C.load("premise.json")
    ph = C.load("posthoc.json")
    fam = {"MEC-CLUS-POSTSTOP-BY": "FORECAST", "OVL-CLUSEXIT-BY": "TREND_OVERLAY"}
    lc = {"FORECAST": C.n_trials("FORECAST"), "TREND_OVERLAY": C.n_trials("TREND_OVERLAY"), "PROGRAM": C.n_trials("PROGRAM"),
          "family_DESKAUD": C.ledger_family("DESKAUD"), "family_TRISK": C.ledger_family("TRISK")}
    ps = {k: r[k]["decisive_p"] for k in fam}
    pc = {k: r[k]["p_contra"] for k in fam}
    hm, hc = CQ.holm(ps), CQ.holm(pc)
    sd = {k: {fam[k]: CQ.sidak(ps[k], lc[fam[k]]), "PROGRAM": CQ.sidak(ps[k], lc["PROGRAM"]),
              "contra_" + fam[k]: CQ.sidak(pc[k], lc[fam[k]]), "contra_PROGRAM": CQ.sidak(pc[k], lc["PROGRAM"])} for k in fam}
    rows = [C.record("D-CLUSEXIT-P", "pooled", "inconclusive",
                     {"result": "descriptive", "descriptive": True, "checks": pr["checks"], "all_pass": pr["all_pass"], "registered_lines": pr["registered"],
                      "power": pr["power"], "census": pr["census"], **COMMITS, "tier3a_eligible": False},
                     note="D-CLUSEXIT-P: all checks pass; RB-1 exact (D-BYSTREAM-P counts; BYBOOK's 14,222 / 3,032 same-cluster pairs, 15.4 % / 7.7 %, rho 1.99 / 1.27 from the seeded relabels); post-stop census; lines over six MEC and eight OVL families.",
                     data="data/research/clusexit/premise.json")]
    for k in fam:
        for sg in C.SEG_LIST:
            c = r[k]["cells"][sg]
            m = dict(c)
            m.update({"decisive_p": ps[k], "p_contra_IS": pc[k], "holm": hm[k], "holm_contra": hc[k], "sidak": sd[k], "n_trials": lc,
                      "arms": r[k]["arms"].get(sg), "posthoc_labelled": ph, "prior": C.PRIOR[k], "family": C.FAMILY[k], "tier3a": False,
                      "monte_carlo_floor": 1 / 1001, **COMMITS, "one_regime": True})
            if k.startswith("MEC"):
                note = (f"{sg}: mean R72 after a same-cluster mate's stop {c['mean_S']:+.3f} (n {c['n_S']}) - placebo comparator {c['mean_cmp']:+.3f} "
                        f"(sum w {c['sum_w']:.0f}) = {c['D']:+.4f}, CR1 se {c['se']:.4f}, t {c['t']:+.2f} vs lo {c['lo']:.3f} / hi {c['hi']:.3f}; p_lo {c['p_lo']:.3f}, p_hi {c['p_hi']:.3f}")
            else:
                note = (f"{sg}: cluster-exit overlay - signal exit = {c['D']:+.4f} R per trade over {c['n_trades']} trades ({c['n_affected']} affected; "
                        f"{(c['D_per_affected'] or 0):+.3f} R per affected trade vs break-even {C.BREAK_EVEN}), t {c['t']:+.2f} vs hi {c['hi']:.3f} / lo {c['lo']:.3f}")
            rows.append(C.record(k, C.SEG_NAME[sg], r[k]["verdicts"][C.SEG_NAME[sg]], m, note=note, data="data/research/clusexit/res.json"))
    C.save("multiplicity.json", {"decisive_p": ps, "p_contra": pc, "holm": hm, "holm_contra": hc, "sidak": sd, "n_trials": lc})
    C.log({"holm": hm, "holm_contra": hc, "sidak": sd, "n_trials": lc})
    return rows


if __name__ == "__main__":
    for part in sys.argv[1:] or ["posthoc", "record"]:
        {"posthoc": posthoc, "record": record}[part]()
