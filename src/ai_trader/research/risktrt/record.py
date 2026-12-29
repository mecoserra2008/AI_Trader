"""RISKTRT verdicts and result rows (block RISKTRT, research/hypotheses_pending/RISKTRT.yaml).

Rules (as registered):
- H-TRT-FPHI, per segment: pass iff R < 0.9 and ub95 < 1; fail iff lb95 > 0.9. Decisive p = max over segments of
  p_lt1 = (1 + #{R* >= 1}) / (B + 1).
- H-TRT-FGUARD, per segment: pass iff rho >= 0.5 and p10 > 0.3; fail iff p95 < 0.5. Decisive p = max over segments of
  p_le03 = (1 + #{rho* <= 0.3}) / (B + 1).
- H-TRT-MARKGAP (clean only, Part A vs Part B, crypto): pass iff rho >= 0.5 and p10 > 0.3; fail iff p95 < 0.5. Decisive p =
  p_le03.
- Holm over the three decisive p (the block's fixed secondary set). A segment supports iff it passes and the id's
  Holm-adjusted decisive p < 0.05; contradicts iff it fails. HO supports iff IS supports and HO passes; overall supports iff
  both support, contradicts iff either contradicts. MARKGAP: one clean_holdout row.
- Harsh readings: Sidak of each decisive p, and of its analytic companion, at ledger.n_trials(family) and n_trials('PROGRAM'),
  read from origin's ledger files (RISKTRT_LEDGER_ROOT).

    RISKTRT_LEDGER_ROOT=<copy of origin> PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.risktrt.record verdicts|record <reg> <premise>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ai_trader.research.risktrt import common as C

SEG = {"IS": "llm_in_sample", "HO": "clean_holdout"}
ORIG = {"H-TRT-FPHI": "pooled phi 0.85 (FUNDR AR(1), READAUD's fixed decay; xs.FUNDING_PHI_8H); READAUD descriptive decay-adjusted 7 d median 0.64 IS / 0.50 HO",
        "H-TRT-MARKGAP": "H-MEC-MARK pooled crypto disagreement share 5.8 % (A) / 7.4 % (B)",
        "H-TRT-FGUARD": "H-DESK-FG1 guard (pooled, forward); FUNDR regime persistence pooled"}


def decide(fp: dict, mg: dict, fg: dict) -> dict:
    dec = {"H-TRT-FPHI": max(fp[s]["p_lt1"] for s in SEG) if all("p_lt1" in fp[s] for s in SEG) else 1.0,
           "H-TRT-MARKGAP": mg["crypto"].get("p_le03", 1.0),
           "H-TRT-FGUARD": max(fg[s]["p_le03"] for s in SEG) if all("p_le03" in fg[s] for s in SEG) else 1.0}
    hp = C.holm(dec)
    gate = {k: (hp[k] is not None and hp[k] < 0.05) for k in dec}
    out = {}
    for h, d in (("H-TRT-FPHI", fp), ("H-TRT-FGUARD", fg)):
        pa, fa = d["IS"].get("pass", False) and gate[h], d["IS"].get("fail", False)
        pb, fb = d["HO"].get("pass", False) and gate[h], d["HO"].get("fail", False)
        v_is, v_ho, ov = C.two_seg(pa, fa, pb, fb)
        out[h] = {"IS": v_is, "HO": v_ho, "overall": ov}
    m = mg["crypto"]
    v = "supports" if (m.get("pass") and gate["H-TRT-MARKGAP"]) else "contradicts" if m.get("fail") else "inconclusive"
    out["H-TRT-MARKGAP"] = {"clean_holdout": v, "overall": v}
    return {"decisive": dec, "holm": hp, "verdicts": out}


def analytic(fp: dict, mg: dict, fg: dict) -> dict:
    return {"H-TRT-FPHI": max((fp[s].get("analytic") or {}).get("p") or 1.0 for s in SEG),
            "H-TRT-MARKGAP": mg["crypto"].get("p_analytic", 1.0),
            "H-TRT-FGUARD": max(fg[s].get("p_analytic", 1.0) for s in SEG)}


def verdicts() -> dict:
    from ai_trader.research.ledger import n_trials

    fp, mg, fg = C.load("res_fphi.json"), C.load("res_markgap.json"), C.load("res_fguard.json")
    D = decide(fp, mg, fg)
    env = os.environ.get("RISKTRT_LEDGER_ROOT")
    root = Path(env) if env else None
    n_f, n_p = n_trials("FORECAST", root=root), n_trials("PROGRAM", root=root)
    an = analytic(fp, mg, fg)
    D["n_trials"] = {"FORECAST": n_f, "PROGRAM": n_p}
    D["sidak"] = {h: {"family": C.sidak(p, n_f), "program": C.sidak(p, n_p)} for h, p in D["decisive"].items()}
    D["analytic"] = {h: {"p": p, "family": C.sidak(p, n_f), "program": C.sidak(p, n_p)} for h, p in an.items()}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    V = verdicts()
    fp, mg, fg = C.load("res_fphi.json"), C.load("res_markgap.json"), C.load("res_fguard.json")
    pr = {p: C.load(f"premise_{p}.json") for p in ("decay", "fphi", "markgap", "fguard", "pit")}
    common = {"programme": "RISKTRT", "registered": registered, "premise_commit": premise_commit, "run": True, "family": "TRAIT",
              "n_trials": V["n_trials"], "holm_set": V["holm"]}
    rows = [C.record("D-RISKTRT-0", "pooled", "inconclusive", {**common, "family": "data_quality", "descriptive": True,
                                                                "checks": {p: r["checks"] for p, r in pr.items()},
                                                                "counts": {p: r["counts"] for p, r in pr.items() if p != "fguard"}},
                     note="RISKTRT step 0: every reproduction and PIT check passes (descriptive)")]
    for h, res in (("H-TRT-FPHI", fp), ("H-TRT-FGUARD", fg)):
        v = V["verdicts"][h]
        for s in SEG:
            m = {**common, "source": ORIG[h], "overall": v["overall"], "decisive_p": V["decisive"][h], "holm_p": V["holm"][h],
                 "sidak": V["sidak"][h], "analytic": V["analytic"][h], **{k: x for k, x in res[s].items()}}
            rows.append(C.record(h, SEG[s], v[s], m, note=f"RISKTRT {h} {s}: {v[s]} (overall {v['overall']})"))
    v = V["verdicts"]["H-TRT-MARKGAP"]
    m = {**common, "source": ORIG["H-TRT-MARKGAP"], "overall": v["overall"], "decisive_p": V["decisive"]["H-TRT-MARKGAP"],
         "holm_p": V["holm"]["H-TRT-MARKGAP"], "sidak": V["sidak"]["H-TRT-MARKGAP"], "analytic": V["analytic"]["H-TRT-MARKGAP"],
         "split": "Part A entries 2026-10-08 .. 11-30, Part B 2026-12-01 .. 12-26", **mg}
    rows.append(C.record("H-TRT-MARKGAP", "clean_holdout", v["clean_holdout"], m, note=f"RISKTRT H-TRT-MARKGAP: {v['overall']} (Part A vs Part B)"))
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verdicts"
    if cmd == "verdicts":
        print(json.dumps(C.jsonable(verdicts()), indent=1))
    else:
        print(len(record(sys.argv[2], sys.argv[3])), "rows recorded")
