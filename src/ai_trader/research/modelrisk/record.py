"""MODELRISK verdicts and result rows (block MODELRISK, registered 40ec75e; premise ba6a054).

Rules as registered: MRA-SIG-2 (primary) its own rule; the seven secondaries are the Holm set; decisive p per id = the larger
over segments / parts; a segment (part) supports iff it passes AND the id's Holm-adjusted decisive p < 0.05; contradicts iff
it fails; HO (B) supports iff IS (A) supports and HO (B) passes with the gate; overall supports iff both, contradicts iff
either. Harsh readings: Sidak of each decisive p and analytic companion at n_trials('FORECAST') / n_trials('PROGRAM') read
from origin's ledger files (MODELRISK_LEDGER_ROOT).

    MODELRISK_LEDGER_ROOT=<origin snapshot> python -m ai_trader.research.modelrisk.record verdicts|record <registered> <premise>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ai_trader.research.modelrisk import common as C

SEG = {"IS": "llm_in_sample", "HO": "clean_holdout"}
SECONDARY = ("MRA-SIG-2-CARD", "MRA-SIG-2-HOD", "MRA-SIG-2-QL", "MRA-NN-3", "MRA-NN-2", "MRA-NNV2", "MRA-REG-2")
PARTS = ("A", "B")


def _two(res: dict, keys=("IS", "HO")) -> dict:
    return {k: res[k] for k in keys}


def decide(S: dict, Nn: dict, Rg: dict) -> dict:
    seg_res = {"MRA-SIG-2": _two(S["MRA-SIG-2"]), "MRA-SIG-2-CARD": _two(S["MRA-SIG-2-CARD"]), "MRA-SIG-2-HOD": _two(S["MRA-SIG-2-HOD"]),
               "MRA-SIG-2-QL": _two(S["MRA-SIG-2-QL"]), "MRA-REG-2": _two(Rg["MRA-REG-2"]),
               "MRA-NN-3": _two(Nn["MRA-NN-3"], PARTS), "MRA-NN-2": _two(Nn["MRA-NN-2"], PARTS), "MRA-NNV2": _two(Nn["MRA-NNV2"], PARTS)}
    dec = {h: max(float(v["p"]) for v in r.values()) for h, r in seg_res.items()}
    ana = {h: max(float(v.get("p_analytic", v["p"])) for v in r.values()) for h, r in seg_res.items()}
    hp = C.holm({h: dec[h] for h in SECONDARY})
    out = {}
    for h, r in seg_res.items():
        k1, k2 = list(r)
        gate = True if h == "MRA-SIG-2" else (hp[h] is not None and hp[h] < 0.05)
        va, vb, ov = C.two_seg(bool(r[k1]["pass"]) and gate, bool(r[k1]["fail"]), bool(r[k2]["pass"]) and gate, bool(r[k2]["fail"]))
        out[h] = {k1: va, k2: vb, "overall": ov, "gate": gate}
    return {"decisive": dec, "analytic": ana, "holm": hp, "verdicts": out}


def verdicts() -> dict:
    from ai_trader.research.ledger import n_trials

    S, Nn, Rg = C.load("res_sig.json"), C.load("res_nn.json"), C.load("res_reg.json")
    D = decide(S, Nn, Rg)
    env = os.environ.get("MODELRISK_LEDGER_ROOT")
    root = Path(env) if env else None
    n_f, n_p = n_trials("FORECAST", root=root), n_trials("PROGRAM", root=root)
    D["n_trials"] = {"FORECAST": n_f, "PROGRAM": n_p, "ledger_root": "origin snapshot" if env else "working tree"}
    D["sidak"] = {h: {"family": C.sidak(p, n_f), "program": C.sidak(p, n_p)} for h, p in D["decisive"].items()}
    D["sidak_analytic"] = {h: {"p": p, "family": C.sidak(p, n_f), "program": C.sidak(p, n_p)} for h, p in D["analytic"].items()}
    C.save("verdicts.json", D)
    return D


def _m(x: dict, drop=("boot",)) -> dict:
    return {k: v for k, v in x.items() if k not in drop}


def record(registered: str, premise_commit: str) -> list[dict]:
    V = verdicts()
    S, Nn, Rg = C.load("res_sig.json"), C.load("res_nn.json"), C.load("res_reg.json")
    pr = {p: C.load(f"premise_{p}.json") for p in ("sig", "nn", "reg", "tz")}
    pit = C.load("pit.json")
    common = {"programme": "MODELRISK", "registered": registered, "premise_commit": premise_commit, "run": True,
              "n_trials": V["n_trials"], "holm_set": V["holm"]}
    rows = [C.record("D-MODELRISK-0", "pooled", "inconclusive",
                     {**common, "family": "data_quality", "descriptive": True, "checks": {p: r.get("checks") for p, r in pr.items()},
                      "card_note": "the one non-matching card (SPXLUSDT) is TradFi from REST bars, outside universe L",
                      "pit": {"bars": {f: {k: v for k, v in x.items() if k != "rows"} for f, x in pit["bars"].items()},
                              "nn_r_pct": {"n_equal": pit["nn_r_pct"]["n_equal"], "n": pit["nn_r_pct"]["n"]}, "ok": pit["ok"]}},
                     note="MODELRISK step 0: every premise reproduction and PIT spot check passes (descriptive)")]
    ph = C.load("posthoc_sig.json") if (C.OUT / "posthoc_sig.json").is_file() else None
    extra = {"MRA-SIG-2": {"s6_arm_reported": {s: _m(S["S6_ARM"][s]) for s in SEG}, "direction": S["MRA-SIG-2"]["direction"],
                           "posthoc_descriptive": ph, "posthoc_note": "post hoc, not the verdict: the log ratio of means (sum RV24 / sum 24 sigma^2) is about 0, so the level is unbiased; the mean-ratio bias comes from small sigmas followed by larger variance (mean reversion / forecast noise)"},
             "MRA-SIG-2-CARD": {"direction": S["MRA-SIG-2-CARD"]["direction"]},
             "MRA-REG-2": {"vol_state_reported": Rg["vol_state"], "crosstab_dir": Rg["crosstab_dir"]}}
    src = {"MRA-SIG-2": S, "MRA-SIG-2-CARD": S, "MRA-SIG-2-HOD": S, "MRA-SIG-2-QL": S, "MRA-REG-2": Rg}
    for h in ("MRA-SIG-2", "MRA-SIG-2-CARD", "MRA-SIG-2-HOD", "MRA-SIG-2-QL", "MRA-REG-2"):
        v = V["verdicts"][h]
        for s, seg in SEG.items():
            m = {**common, "overall": v["overall"], "holm_gate": v["gate"], "decisive_p": V["decisive"][h], "holm_p": V["holm"].get(h),
                 "sidak": V["sidak"][h], "analytic": V["sidak_analytic"][h], **_m(src[h][h][s]), **extra.get(h, {})}
            rows.append(C.record(h, seg, v[s], m, note=f"MODELRISK {h} {s}: {v[s]} (overall {v['overall']})"))
    for h in ("MRA-NN-3", "MRA-NN-2", "MRA-NNV2"):
        v = V["verdicts"][h]
        m = {**common, "overall": v["overall"], "holm_gate": v["gate"], "decisive_p": V["decisive"][h], "holm_p": V["holm"].get(h),
             "sidak": V["sidak"][h], "analytic": V["sidak_analytic"][h], "part_verdicts": {p: v[p] for p in PARTS},
             "split": "Part A as_of 2026-11-13 .. 12-04, Part B 12-05 .. 12-29 12:00", "parts": {p: Nn[h][p] for p in PARTS}}
        if h == "MRA-NN-3":
            m["k0_24h_reported"] = Nn["nn3_24h_k0"]
        rows.append(C.record(h, "clean_holdout", v["overall"], m, note=f"MODELRISK {h}: {v['overall']} (Part A {v['A']}, Part B {v['B']})"))
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verdicts"
    if cmd == "verdicts":
        print(json.dumps(C.jsonable(verdicts()), indent=1))
    else:
        print(len(record(sys.argv[2], sys.argv[3])), "rows recorded")
