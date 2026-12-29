"""DESKAUD-2: record the result rows (hypotheses.record; appended bytes captured for the AC-1 commit) from the saved run
outputs, with the block's Holm over the secondaries per segment and the program-wide Sidak readings.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.deskaud2.record
"""

from __future__ import annotations

import json
from datetime import date

from . import common as C
from .d0 import require

REG = "registered"   # filled from the registration commit at run time (argument)
CODE = "src/ai_trader/research/deskaud2"


def main(reg_commit: str, premise_commit: str) -> dict:
    from ai_trader.research import ledger

    d0 = require()
    s, f, t, d = (C.load(f"run_{k}.json") for k in ("sect", "fld", "tier", "decay"))
    NF = ledger.n_trials("FORECAST", date.today())
    NP = ledger.n_trials("PROGRAM", date.today())
    base = {"block": "DESKAUD-2", "registered": reg_commit, "premise": premise_commit, "code": CODE, "tier3a": False, "tier3a_eligible": False,
            "run": True, "N_FORECAST": NF, "N_PROGRAM": NP}

    # ---- per-segment p for Holm over the secondaries (registered: FLD = smallest Holm-adjusted horizon p; TIERFLAP =
    # max of the two parts' p; DECAY = bootstrap p_reg)
    from .fld import decisive_p

    p_is = {"H-AUD-FLD": decisive_p(f["IS"]), "H-AUD-DECAY": d["IS"]["p_reg"]}
    p_ho = {"H-AUD-FLD": decisive_p(f["HO"]), "H-AUD-TIERFLAP": t["p_decisive"], "H-AUD-DECAY": d["HO"]["p_reg"]}
    h_is, h_ho = C.holm(p_is), C.holm(p_ho)
    # analytic companions for the program-wide reading
    comp = {"H-AUD-SECT": max(s["IS"]["rule"]["p"], s["HO"]["rule"]["p"]),
            "H-AUD-FLD": max(decisive_p(f["IS"]), decisive_p(f["HO"])),
            "H-AUD-TIERFLAP": t["p_decisive"],
            "H-AUD-DECAY": max(d["IS"].get("p_companion") or 1.0, d["HO"].get("p_companion") or 1.0)}
    harsh = {k: {"p_companion_max_segment": v, "sidak_FORECAST": C.sidak(v, NF), "sidak_PROGRAM": C.sidak(v, NP)} for k, v in comp.items()}
    C.save("harsh.json", {"N_FORECAST": NF, "N_PROGRAM": NP, "holm_IS": h_is, "holm_HO": h_ho, "harsh": harsh})
    rows = []

    # ---- D-DESKAUD2-0
    rows.append(C.record("D-DESKAUD2-0", "pooled", "inconclusive",
                         {**base, "descriptive": True, "pass_core": d0["pass_core"], "pass_repro": d0["pass_repro"], "pass_pit": d0["pass_pit"],
                          "repro": d0["repro"], "pit": {k: {"n": v["n"], "pass": v["pass"], "ok": v["ok"]} for k, v in d0["pit"].items()}},
                         note="descriptive (verdict field is a placeholder); pass / fail per item in metrics", data="data/research/deskaud2/out/d0.json"))

    # ---- H-AUD-SECT (primary, raw p)
    ov = C.overall(s["IS"]["rule"]["verdict"], s["HO"]["rule"]["verdict"])
    for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        x = s[key]
        m = {**base, "role": "primary", **x["pooled"], **{k: v for k, v in x["rule"].items() if k != "verdict"},
             "permutation": x.get("permutation"), "per_sector": x["per_sector"], "counts": x["counts"], "overall": ov,
             "sidak_FORECAST": harsh["H-AUD-SECT"]["sidak_FORECAST"], "sidak_PROGRAM": harsh["H-AUD-SECT"]["sidak_PROGRAM"]}
        rows.append(C.record("H-AUD-SECT", seg, x["rule"]["verdict"], m, note=f"overall {ov}",
                             data="lake bybit 1h last (as of 2026-12-29 00:00) + data/research/dcx/raw/k5; config/sectors.yaml effective map"))

    # ---- H-AUD-FLD
    fv = f["verdicts"]
    for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        hp = h_is if key == "IS" else h_ho
        sv = fv["llm_in_sample" if key == "IS" else "clean_holdout"]
        if sv == "supports" and hp["H-AUD-FLD"] >= 0.05:      # block Holm demotes a firing segment
            sv = "inconclusive"
        m = {**base, "role": "secondary", "horizons": f[key], "p_decisive": decisive_p(f[key]), "p_holm_block": hp["H-AUD-FLD"],
             "overall_rule": fv["overall"], "horizons_firing_both": fv["horizons_firing_both"],
             "sidak_FORECAST": harsh["H-AUD-FLD"]["sidak_FORECAST"], "sidak_PROGRAM": harsh["H-AUD-FLD"]["sidak_PROGRAM"]}
        if key == "HO":
            m.update({"arm_out_of_fit": f["arm_out_of_fit"], "arm_in_fit_HO": f["arm_in_fit_HO"], "arm_cutoff_field_HO": f["arm_cutoff_field_HO"],
                      "arm_printed_lines": f["arm_printed_lines"]})
        rows.append(C.record("H-AUD-FLD", seg, sv, m, note=f"overall {fv['overall']} (rule); block Holm p {hp['H-AUD-FLD']:.3g}",
                             data="data/journal/live_nn + field replay (btc_field_2026-11-13.json); lake BTC 1h bars"))

    # ---- H-AUD-TIERFLAP (clean only, internal split)
    tv = t["verdict"]
    if tv == "supports" and h_ho["H-AUD-TIERFLAP"] >= 0.05:
        tv = "inconclusive"
    rows.append(C.record("H-AUD-TIERFLAP", "clean_holdout", tv,
                         {**base, "role": "secondary", "part_A": t["A"], "part_B": t["B"], "arm_3s": t["arm_3s"], "p_decisive": t["p_decisive"],
                          "p_decisive_normal": t["p_decisive_normal"], "p_holm_block": h_ho["H-AUD-TIERFLAP"], "overall": tv,
                          "sidak_FORECAST": harsh["H-AUD-TIERFLAP"]["sidak_FORECAST"], "sidak_PROGRAM": harsh["H-AUD-TIERFLAP"]["sidak_PROGRAM"]},
                         note="internal split: Part A November, Part B December", data="lake flow_1m; data/research/costaud/turnover.parquet"))

    # ---- H-AUD-DECAY
    dv = d["verdict"]
    for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        hp = h_is if key == "IS" else h_ho
        sv = d[key]["verdict"]
        if sv == "supports" and hp["H-AUD-DECAY"] >= 0.05:
            sv = "inconclusive"
        rows.append(C.record("H-AUD-DECAY", seg, sv,
                             {**base, "role": "secondary", **d[key], "p_holm_block": hp["H-AUD-DECAY"], "overall": dv,
                              "sidak_FORECAST": harsh["H-AUD-DECAY"]["sidak_FORECAST"], "sidak_PROGRAM": harsh["H-AUD-DECAY"]["sidak_PROGRAM"]},
                             note=f"overall {dv}; pre-fix origins only (the live field is read by H-AUD-DECAY-L)",
                             data="data/research/relx/binance_funding (to 2026-11-30)"))
    print(json.dumps({"rows": len(rows), "holm_IS": h_is, "holm_HO": h_ho, "harsh": harsh}, indent=1, default=str))
    return {"rows": rows}


if __name__ == "__main__":
    import sys

    main(sys.argv[1], sys.argv[2])
