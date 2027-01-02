"""FRAGIL bookkeeping (not frozen): record res.json / premise.json via hypotheses.record (registry read from origin) and capture the
exact lines for the commit on origin's blob.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fragil.record
"""

from __future__ import annotations

from . import common as C

DATA = "data/research/fragil/res.json (panel.parquet sha in premise.json)"


def main() -> list:
    pr, res = C.load("premise.json"), C.load("res.json")
    rows = []
    mult = res["multiplicity"]
    fam = pr["b"]["ledger_family"]
    for hid in C.XCOL:
        r = res[hid]
        c, L = r["cells"], r["lines"]
        pw = pr["cd"][hid]["power"]
        for seg, key in (("IS", "pooled"), ("HO", "HO")):
            v = r["verdict"][seg]
            m = {"segment_cells": {s: c[s] for s in (("pooled", "E1", "E2", "E3") if seg == "IS" else ("HO",))},
                 "lines": L, "p_decisive": r["p_IS"] if seg == "IS" else r["p_HO"], "holm_fragil": mult["holm"].get(hid),
                 "sidak": mult["sidak"][hid], "n_trials": mult["n_trials"], "ledger_family": fam, "power_premise": pw,
                 "checks": r["checks"] if seg == "IS" else None, "prior": C.PRIOR[hid], "kind": "X beyond Y", "tier3a": False}
            note = (f"{hid} {C.SEG_NAME[seg]}: d = QLIKE(HAR-RS) - QLIKE(HAR-RS + {C.XCOL[hid]}) {c[key]['d']:+.5f}, DM t {c[key]['t']:+.2f} "
                    f"vs lines {L['pass' if seg == 'IS' else 'ho_pass']:.3f} / {L['contra' if seg == 'IS' else 'ho_contra']:.3f}; rel QLIKE {c[key]['rel']:+.4f}")
            rows.append(C.record(hid, C.SEG_NAME[seg], v, m, note=note, data=DATA))
    a = pr["a"]
    rows.append(C.record("D-FRAGIL-P", "pooled", "inconclusive",
                         {"checks": pr["checks"], "all_pass": pr["all_pass"], "rows_by_era": a["rows_by_era"], "har": a["har"],
                          "rb1": {k: pr["b"][k] for k in ("macropc_match", "macropc_max_abs_diff", "btcnq2_qa", "btcnq2_match")},
                          "lines": {h: pr["cd"][h]["lines"] for h in C.XCOL}, "power": {h: pr["cd"][h]["power"] for h in C.XCOL}},
                         note="Descriptive: FRAGIL premise outputs (placeholder verdict)", data="data/research/fragil/premise.json"))
    return rows


if __name__ == "__main__":
    for r in main():
        print(r.get("id") or r.get("hypothesis"), r.get("segment"), r.get("verdict"))
