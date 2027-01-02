"""CHREST part 2 bookkeeping (not frozen): record MEC-LZONE-R72's verdicts and the descriptive D-LZONE-P row via hypotheses.record
(registry read from origin); captured appends under data/research/chrest/append/.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chrest.record PREMISE REGISTERED LEDGER
"""

from __future__ import annotations

import sys

from ai_trader.research.chmom import common as CM

from . import common as C


def main(premise_commit: str, registered: str, ledger: str) -> None:
    res, pa, pb, pc, pr = (C.load(n) for n in ("res.json", "premise_a.json", "premise_b.json", "premise_c.json", "premise.json"))
    reg = C.origin_registry()
    for h in ("MEC-LZONE-R72", "D-LZONE-P"):
        assert h in reg, h
    base = {"premise_commit": premise_commit, "registered": registered, "ledger": ledger, "multiplicity": res["multiplicity"], "tier3a": False}
    for seg, eras in (("llm_in_sample", ("E1", "E2", "E3")), ("clean_holdout", ("HO",))):
        C.record("MEC-LZONE-R72", seg, res["verdicts"]["MEC-LZONE-R72"][seg],
                 {**base, "prior": C.PRIOR["MEC-LZONE-R72"], "cells": {e: res["mec"][e] for e in eras},
                  "companions": {e: res["companions"][e] for e in eras}},
                 note="CHREST MEC: D_Z (the card's SRZ zone point ahead) vs RW-centred widest lines (E2 and E3; E1 an arm); fixed-horizon and hedged arms pre-stated",
                 data="EDGE20 frozen bn stream; casclong/bn1h; zone series from the frozen SRZ level chain")
    C.record("D-LZONE-P", "llm_in_sample", "inconclusive",
             {"result": "descriptive", "checks": pr["checks"], "all_pass": pr["all_pass"], "rb1_stored": {k: pb[k] for k in pb if k != "rule_mismatch"},
              "frozen_card_on_bn": {k: pc[k] for k in pc if k not in ("mismatch", "status")}, "counts": pa["counts"], "firing": pa["firing"],
              "rw_centre": {e: {"D_Z": pa["null"][e]["rw_centre_D_Z_R72"], "t": pa["null"][e]["lines"]["centre_rw"], "stop72_on_off": pa["null"][e]["rw_stop72_on_off"]} for e in CM.SEGS},
              "lines": {e: pa["null"][e]["design_t"] for e in CM.SEGS}, "lines_fh": {e: {k: pa["null_fh"][e]["lines"][k] for k in ("lo", "hi")} for e in CM.SEGS},
              "lines_hedged": {e: {k: pa["null_hedged"][e]["lines"][k] for k in ("lo", "hi")} for e in CM.SEGS},
              "power": pa["power"], "ip1": pr["ip1"], "prior": None, "premise_commit": premise_commit},
             note="CHREST part 2 premise (descriptive; verdict a placeholder)", data="EDGE20 frozen bn stream; stored challenge rows and cards; lake Bybit 1h bars")


if __name__ == "__main__":
    main(*sys.argv[1:4])
