"""REPL-2b verdicts and result rows (block REPL-2b, research/hypotheses_pending/REPL2B.yaml). The forward ids (H-REP-PEGF,
H-REP-PEGF-RK, H-REP-BASIS-F) are read later by their own frozen commands and write no row here.

Historical / clean-only set S (Holm over its five decisive p):
- H-REP-FREAD-BN / -24H, per segment: pass iff median ln(realised / run-rate) < ln 0.8 and the week-bootstrap p_reg < 0.05;
  fail iff p_opp < 0.05.
- H-REP-RSF-BN, per segment: pass iff ratio > 1.3, p_reg < 0.05 and the 1.24 % quantile's 90 % CI lies inside [2.8, 3.4];
  fail iff ub95 < 1.3 or that CI lies entirely outside [2.8, 3.4].
- H-REP-LQ4F-X, per part: pass iff mean d > 0 and p_reg < 0.05; fail iff p_opp < 0.05.
- H-MEC-WICK (crypto, +1h), per part: pass iff p_reg < 0.05 (Delta > 0.10); fail iff p_opp < 0.05 (Delta < 0.10).
Decisive p = max over the two segments / parts of p_reg. A segment supports iff it passes and the id's Holm-adjusted decisive p
< 0.05; contradicts iff it fails; the second segment / part supports iff the first supports and it passes; overall supports
iff both, contradicts iff either. LQ4F-X and MEC-WICK write one clean_holdout row each (parts in the metrics).

    REPL2B_LEDGER_ROOT=<copy of origin> PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.repl2b.record verdicts|record <reg> <premise>
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

from ai_trader.research.repl2b import common as C

SEG = {"IS": "llm_in_sample", "HO": "clean_holdout"}
THR = math.log(0.8)
ORIG = {"H-REP-FREAD-BN": ("H-AUD-FREAD", "DESKAUD", "Bybit: median ln ratio -1.76 IS / -1.93 HO (ratio 0.17 / 0.15); 32,168 / 8,794 origins"),
        "H-REP-FREAD-BN-24H": ("H-AUD-FREAD-24H", "DESKAUD", "Bybit: median -1.06 / -1.19 (ratio 0.35 / 0.30)"),
        "H-REP-RSF-BN": ("H-AUD-RSF", "DESKAUD", "Bybit lake perps: 4h flag ratio 2.12 [2.04, 2.20] IS / 2.05 [1.79, 2.35] HO; quantile 3.14 / 3.09"),
        "H-REP-LQ4F-X": ("H-REP-LQ4F", "lq2_validation", "40 liquid symbols: mean d +0.79 [0.61, 0.97]; halves +0.67 / +0.86; 276 matched events"),
        "H-MEC-WICK": ("H-MEC-MARK", "DESKAUD", "crypto disagreement share 5.8 % (A) / 7.4 % (B); last-only 147 / 1,492, mark-only 21 / 158")}


def seg_rules(R: dict) -> dict:
    fr, rs, lq, wk = R["fread"], R["rsf"], R["lq4f"], R["wick"]
    out = {}
    for h, arm in (("H-REP-FREAD-BN", "7D_LAST"), ("H-REP-FREAD-BN-24H", "24H_LAST")):
        out[h] = {s: {"pass": bool(fr[arm][s]["median"] is not None and fr[arm][s]["median"] < THR and (fr[arm][s]["p_reg"] or 1) < 0.05),
                      "fail": bool((fr[arm][s]["p_opp"] or 1) < 0.05), "p": fr[arm][s]["p_reg"] if fr[arm][s]["p_reg"] is not None else 1.0,
                      "p_an": fr[arm][s]["week_sign"]["p"]} for s in SEG}
    out["H-REP-RSF-BN"] = {s: {"pass": bool(rs[s]["ratio"] > 1.3 and rs[s]["p_reg"] < 0.05 and rs[s]["q_inside_band"]),
                               "fail": bool(rs[s]["ub95"] < 1.3 or rs[s]["q_outside_band"]), "p": rs[s]["p_reg"],
                               "p_an": rs[s]["p_analytic"] if rs[s]["p_analytic"] is not None else 1.0} for s in SEG}
    out["H-REP-LQ4F-X"] = {p: {"pass": bool((lq[p].get("mean") or 0) > 0 and (lq[p].get("p_reg") or 1) < 0.05),
                               "fail": bool((lq[p].get("p_opp") or 1) < 0.05), "p": lq[p].get("p_reg") or 1.0,
                               "p_an": lq[p].get("p_analytic") or 1.0} for p in ("A", "B")}
    w = wk["crypto"]
    out["H-MEC-WICK"] = {p: {"pass": bool(w[p]["plus1h"]["p_reg"] < 0.05), "fail": bool(w[p]["plus1h"]["p_opp"] < 0.05),
                             "p": w[p]["plus1h"]["p_reg"], "p_an": w[p]["plus1h"]["p_analytic"] or 1.0} for p in ("A", "B")}
    return out


def decide(R: dict) -> dict:
    sr = seg_rules(R)
    dec = {h: max(v["p"] for v in d.values()) for h, d in sr.items()}
    an = {h: max(v["p_an"] for v in d.values()) for h, d in sr.items()}
    hp = C.holm(dec)
    out = {}
    for h, d in sr.items():
        a, b = list(d)
        g = hp[h] is not None and hp[h] < 0.05
        va, vb, ov = C.two_seg(d[a]["pass"] and g, d[a]["fail"], d[b]["pass"] and g, d[b]["fail"])
        out[h] = {a: va, b: vb, "overall": ov}
    return {"segments": sr, "decisive": dec, "analytic": an, "holm": hp, "verdicts": out}


def load_all() -> dict:
    return {"fread": C.load("res_fread_bn.json"), "rsf": C.load("res_rsf_bn.json"), "lq4f": C.load("res_lq4fx.json"), "wick": C.load("res_wick.json")}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide(load_all())
    env = os.environ.get("REPL2B_LEDGER_ROOT")
    root = Path(env) if env else None
    fams = {h: family_of(ORIG[h][1], root=root) for h in ORIG}
    nf = {f: n_trials(f, root=root) for f in set(fams.values())}
    n_p = n_trials("PROGRAM", root=root)
    D["n_trials"] = {**nf, "PROGRAM": n_p}
    D["sidak"] = {h: {"family": C.sidak(p, nf[fams[h]]), "program": C.sidak(p, n_p)} for h, p in D["decisive"].items()}
    D["analytic_sidak"] = {h: {"p": p, "family": C.sidak(p, nf[fams[h]]), "program": C.sidak(p, n_p)} for h, p in D["analytic"].items()}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    V = verdicts()
    R = load_all()
    pr = {p: C.load(f"premise_{p}.json") for p in ("filler", "fread", "rsf", "lq4f", "wick", "pegf", "pegx", "pegdry", "basis", "pit")}
    common = {"programme": "REPL-2b", "registered": registered, "premise_commit": premise_commit, "run": True, "n_trials": V["n_trials"],
              "holm_set": V["holm"]}
    rows = [C.record("D-REPL2B-0", "pooled", "inconclusive", {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()}},
                     note="REPL-2b step 0: every reproduction, PIT and timing check passes (descriptive)")]
    for h in ("H-REP-FREAD-BN", "H-REP-FREAD-BN-24H", "H-REP-RSF-BN"):
        v = V["verdicts"][h]
        src = R["fread"]["7D_LAST" if h == "H-REP-FREAD-BN" else "24H_LAST"] if h.startswith("H-REP-FREAD") else R["rsf"]
        for s in SEG:
            m = {**common, "source_survivor": ORIG[h][0], "source_numbers": ORIG[h][2], "family": ORIG[h][1], "overall": v["overall"],
                 "decisive_p": V["decisive"][h], "holm_p": V["holm"][h], "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h],
                 **{k: x for k, x in src[s].items()}}
            rows.append(C.record(h, SEG[s], v[s], m, note=f"REPL-2b {h} {s}: {v[s]} (overall {v['overall']})"))
    for h, key in (("H-REP-LQ4F-X", "lq4f"), ("H-MEC-WICK", "wick")):
        v = V["verdicts"][h]
        src = R[key] if key == "lq4f" else R[key]
        m = {**common, "source_survivor": ORIG[h][0], "source_numbers": ORIG[h][2], "family": ORIG[h][1], "overall": v["overall"],
             "part_verdicts": {"A": v["A"], "B": v["B"]}, "decisive_p": V["decisive"][h], "holm_p": V["holm"][h], "sidak": V["sidak"][h],
             "analytic": V["analytic_sidak"][h], **src}
        rows.append(C.record(h, "clean_holdout", v["overall"], m, note=f"REPL-2b {h}: {v['overall']} (Part A {v['A']}, Part B {v['B']})"))
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verdicts"
    if cmd == "verdicts":
        print(json.dumps(C.jsonable(verdicts()), indent=1))
    else:
        print(len(record(sys.argv[2], sys.argv[3])), "rows recorded")
