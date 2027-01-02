"""SPECQ bookkeeping (added after the run; not frozen): multiplicity, the result rows via hypotheses.record and the captured appends.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.specq.record PREMISE REGISTERED LEDGER
"""

from __future__ import annotations

import sys

from . import common as C


def record(commits: dict) -> list[dict]:
    from ai_trader.research.cryeq import common as CQ

    r = C.load("res.json")
    pr = C.load("premise.json")
    fam = C.LEDGER_FAMILY
    lc = {f: C.n_trials(f) for f in ("FORECAST", "TREND", "TREND_OVERLAY", "PROGRAM")}
    lc.update({"family_DESKAUD": C.ledger_family("DESKAUD"), "family_trend": C.ledger_family("trend"), "family_TRISK": C.ledger_family("TRISK")})
    ps = {k: r[k]["decisive_p"] for k in fam}
    pc = {k: r[k]["p_contra"] for k in fam}
    hm, hc = CQ.holm(ps), CQ.holm(pc)
    sd = {k: {fam[k]: CQ.sidak(ps[k], lc[fam[k]]), "PROGRAM": CQ.sidak(ps[k], lc["PROGRAM"]),
              "contra_" + fam[k]: CQ.sidak(pc[k], lc[fam[k]]), "contra_PROGRAM": CQ.sidak(pc[k], lc["PROGRAM"])} for k in fam}
    rows = [C.record("D-SPECQ-P", "pooled", "inconclusive",
                     {"result": "descriptive", "descriptive": True, "checks": pr["checks"], "all_pass": pr["all_pass"], "registered_lines": pr["registered"],
                      "power": pr["power"], "ip1": pr["ip1"], **commits, "tier3a_eligible": False},
                     note=(f"D-SPECQ-P {pr['n_pass']} / {pr['n_checks']} checks; RB-1 exact (EDGE20 counts, SIDEH's cached trades and hR, SIDEH's printed cells, "
                           "H-RG1's VR estimator); four fixes before registration (side-stratified MEC statistic; perm30 centred; era count check >= 20; "
                           "DIR's shifted-BTC worlds centred and raw); every HO power < 0.5 -> three -L reads."),
                     data="data/research/specq/premise.json")]
    for k in fam:
        for cell, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
            c = r[k]["cells"][cell]
            m = dict(c)
            m.update({"era_cells": {e: r[k]["cells"][e] for e in C.IS_ERAS}, "decisive_p": ps[k], "p_contra_IS": pc[k], "holm": hm[k], "holm_contra": hc[k],
                      "sidak": sd[k], "n_trials": lc, "arms": r[k]["arms"].get(cell), "prior": C.PRIOR[k], "family": C.FAMILY[k], "tier3a": False,
                      "monte_carlo_floor": 1 / 1001, **commits, "cross_regime": cell == "IS"})
            eras = " / ".join(f"{r[k]['cells'][e]['D']:+.3f} (t {r[k]['cells'][e]['t']:+.2f})" for e in C.IS_ERAS)
            if k == "MEC-SPECA-VR-BN":
                a = r[k]["arms"][cell]
                head = (f"{cell}: side-stratified hR (VR > 1.2) - hR (VR < 1.0) = {c['D']:+.3f} R (F {c['n_short_F'] + c['n_long_F']} / A {c['n_short_A'] + c['n_long_A']}), "
                        f"CR1 se {c['se']:.3f}, t {c['t']:+.2f} vs hi {c['hi']:.3f} / lo {c['lo']:.3f}; p_hi {c['p_hi']:.3f}; pooled arm {a['pooled_unstratified']['D']:+.3f}; "
                        f"net R stratified {a['raw_net_R_stratified']['D']:+.3f}")
            elif k == "DIR-SPECA-RATIO-BN":
                head = f"{cell}: mean pair net R on ln(alt / BTC) {c['D']:+.3f} R (n {c['n']}), CR1 se {c['se']:.3f}, t {c['t']:+.2f} vs hi {c['hi']:.3f} / lo {c['lo']:.3f}; p_hi {c['p_hi']:.3f}"
            else:
                a = r[k]["arms"][cell]
                head = (f"{cell}: overlay - signal exit {c['D']:+.3f} R per trade (n {c['n']}, fired {a['n_fired']}), CR1 se {c['se']:.3f}, t {c['t']:+.2f} vs hi {c['hi']:.3f} / "
                        f"lo {c['lo']:.3f}; p_hi {c['p_hi']:.3f}; hedged d {a['hedged_d']['D']:+.3f}")
            note = head + (f"; eras E1 / E2 / E3 {eras}" if cell == "IS" else "")
            rows.append(C.record(k, seg, r[k]["verdicts"][seg], m, note=note, data="data/research/specq/res.json"))
    C.save("multiplicity.json", {"decisive_p": ps, "p_contra": pc, "holm": hm, "holm_contra": hc, "sidak": sd, "n_trials": lc})
    C.log({"holm": hm, "holm_contra": hc, "sidak": sd, "n_trials": lc})
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    record({"premise_commit": a[0], "registered_commit": a[1], "ledger_commit": a[2]})
