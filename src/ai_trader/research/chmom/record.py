"""CHMOM bookkeeping (not frozen): record the run's verdicts and the two descriptive rows via hypotheses.record (registry read from
origin), and write the diary entries (captured appends under data/research/chmom/append/).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chmom.record
"""

from __future__ import annotations

from . import common as C

SEG = {"llm_in_sample": "llm_in_sample", "clean_holdout": "clean_holdout"}


def main() -> None:
    res, pa, pb, pr = C.load("res.json"), C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise.json")
    reg = C.origin_registry()
    for h in ("OSA-CHMOM-NI", "MEC-CHMOM-R72", "OVL-CHMOM-ACT", "D-CHMOM-P", "D-CHCARD-CENSUS", "MEC-CHMOM-R72-L"):
        assert h in reg, h
    base = {"premise_commit": "1545f89", "registered": "c57185d", "ledger": "4fc0ab4", "multiplicity": res["multiplicity"], "tier3a": False}
    eras_is, eras_ho = ("E1", "E2", "E3"), ("HO",)
    for seg, eras in (("llm_in_sample", eras_is), ("clean_holdout", eras_ho)):
        C.record("OSA-CHMOM-NI", seg, res["verdicts"]["OSA-CHMOM-NI"][seg],
                 {**base, "prior": C.PRIOR["OSA-CHMOM-NI"], "cells": {e: res["ni"][e] for e in eras},
                  "companions": {e: {k: res["companions"][e][k] for k in ("hedged", "D_v1_alone", "D_core_alone", "P_stop72", "Delta_longs_shorts")} for e in eras}},
                 note="CHMOM NI: U = Delta - se x lo_pivot vs +0.05 R72 (E2 and E3 must pass; E1 an arm)", data="EDGE20 frozen bn stream; bn1h; relx funding")
        C.record("MEC-CHMOM-R72", seg, res["verdicts"]["MEC-CHMOM-R72"][seg],
                 {**base, "prior": C.PRIOR["MEC-CHMOM-R72"], "cells": {e: res["mec"][e] for e in eras},
                  "companions": {e: {k: res["companions"][e][k] for k in ("fixed_horizon_arm", "hedged", "net_non_btc", "own_exit_arm", "side_stratified_D_M",
                                                                           "longs", "shorts", "M_level_ge1", "M_slope_ge1", "class_means_n")} for e in eras},
                  "breadth": {e: res["breadth"][e] for e in eras}},
                 note="CHMOM MEC: D_M vs RW-centred widest lines (E2 and E3; E1 an arm); fixed-horizon arm pre-stated", data="EDGE20 frozen bn stream; bn1h")
        C.record("OVL-CHMOM-ACT", seg, res["verdicts"]["OVL-CHMOM-ACT"][seg],
                 {**base, "prior": C.PRIOR["OVL-CHMOM-ACT"], "cells": {e: res["ovl"][e] for e in eras}, "companions": {e: res["ovl_companions"][e] for e in eras},
                  "premise_power": {e: pa["ovl"][e]["power"] for e in eras}},
                 note="CHMOM overlay: scale out half at the first M_*-only warning vs the signal exit (premise power 0.00: untestable)", data="EDGE20 frozen bn stream; relx funding")
    C.record("D-CHMOM-P", "llm_in_sample", "inconclusive",
             {"result": "descriptive", "checks": pr["checks"], "all_pass": pr["all_pass"], "counts": pa["counts"], "firing": pa["firing"],
              "rw_centre": {e: {"D_M": pa["null_mec"][e]["rw_centre_D_M_R72"], "t": pa["null_mec"][e]["lines"]["centre_rw"], "stop72_on_off": pa["null_mec"][e]["rw_stop72_on_off"]} for e in C.SEGS},
              "lines_mec": {e: pa["null_mec"][e]["design_t"] for e in C.SEGS}, "ni": {e: {"lo_pivot": pa["null_ni"][e]["lines"]["lo_pivot"], "hi": pa["null_ni"][e]["lines"]["hi"],
                                                                                            "pass_rates": pa["null_ni"][e]["ni_pass_rate"]} for e in C.SEGS},
              "power": pa["power"], "prior": None, "premise_commit": "1545f89"},
             note="CHMOM premise (descriptive; verdict a placeholder)", data="EDGE20 frozen bn stream; stored challenge rows")
    C.record("D-CHCARD-CENSUS", "llm_in_sample", "inconclusive",
             {"result": "descriptive", "census": pb["census"], "flagged_full_without_M": pb["flagged_full_without_M"], "positions": pb["positions"],
              "rb1_m_agree": pb["rb1_m_agree"], "prior": None, "premise_commit": "1545f89"},
             note="CHMOM census of the 1,456 stored challenge rows under four verdict versions (counts only)", data="data/desk/challenge/forward.jsonl")


if __name__ == "__main__":
    main()
