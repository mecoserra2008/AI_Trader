"""BETATR bookkeeping (not frozen): record the run's verdicts and the descriptive premise row via hypotheses.record (registry read
from origin), and the multiplicity table.

    BETATR_LEDGER_ROOT=<scratch> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.betatr.record premise=<sha> registered=<sha> ledger=<sha>
"""

from __future__ import annotations

import sys

from . import common as C

IDS = ("MEC-BASKTR-SPAN-BN", "OVL-BASKTR-NI-BN", "DIR-ALTLONG-TAIL-BN")
NOTE = {"MEC-BASKTR-SPAN-BN": "BETATR: corr / R2 of the 3-slot 19-alt spec A book's daily P&L on a BTC / ETH / basket spec A core; premise-fixed lines (E3 0.517)",
        "OVL-BASKTR-NI-BN": "BETATR: SR(core) - SR(alt book), basic bounds over three centred families, margin -0.20",
        "DIR-ALTLONG-TAIL-BN": "BETATR: SR(core + basket-hedged long-only alt sleeve) - SR(core), widest of four centred families"}


def multiplicity(res: dict) -> dict:
    n_p = C.n_trials("PROGRAM")
    out = {"holm_within_programme": res["holm"], "p_two_sided_IS": res["p_two_sided_IS"], "n_program": n_p}
    for h in IDS:
        fam = C.ledger_family(C.FAMILY[h])
        n_f = C.n_trials(fam)
        p = res["p_two_sided_IS"][h]
        out[h] = {"ledger_family": fam, "n_family": n_f, "sidak_family": C.sidak(p, n_f), "sidak_program": C.sidak(p, n_p)}
    return out


def main(commits: dict) -> None:
    res, pr = C.load("res.json"), C.load("premise.json")
    reg = C.origin_text("research/hypotheses.yaml")
    for h in IDS + ("D-BETATR-P",):
        assert f"\n  {h}:\n" in reg, h
    mult = multiplicity(res)
    C.save("multiplicity.json", mult)
    arms = res["arms"]
    for h in IDS:
        base = {**commits, "prior": C.PRIOR[h], "multiplicity": {**mult[h], "holm": mult["holm_within_programme"][h], "n_program": mult["n_program"]},
                "tier3a": False}
        cells = res["cells"][h]
        for seg, g in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            m = {**base, "cell": cells[g], "eras": {e: cells[e] for e in C.IS_ERAS} if g == "IS" else None}
            if h == "MEC-BASKTR-SPAN-BN":
                m["arms"] = {k: (v[g] if isinstance(v, dict) and g in v else v) for k, v in arms.items()
                             if k.startswith(("core_", "alt", "edge20", "side_", "open_side", "btc_", "basket_ret", "spearman", "corr_without", "spanning"))}
                m["lines"] = pr["registered"]["mec"]
            elif h == "OVL-BASKTR-NI-BN":
                m["arms"] = {k: arms[k] for k in ("ni_per_era_dsr", "ni_btc_eth_core_dsr", "basket_rebal_cost_R_per_year", "ni_matched_vol_scalar_E1", "ni_matched_vol_ann_R")}
            else:
                m["arms"] = {k: arms[k] for k in ("tail_unhedged_long_sleeve_dsr", "tail_sleeve_corr_with_core")}
            C.record(h, seg, res["verdicts"][h][seg], m, note=NOTE[h], data="EDGE20 frozen bn stream; SIDEH returns; casclong/bn1h")
    C.record("D-BETATR-P", "llm_in_sample", "inconclusive",
             {"result": "descriptive", "checks": pr["checks"], "all_pass": pr["all_pass"], "registered": pr["registered"], "power": pr["power"],
              "miscalibration": pr["miscalibration"], "ip1": pr["ip1"], "prior": None, **commits},
             note="BETATR premise (descriptive; verdict a placeholder)", data="EDGE20 frozen bn stream; SIDEH trades / returns / features")


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
