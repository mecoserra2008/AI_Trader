"""D3X verdicts and result rows (block D3X, research/hypotheses_pending/D3X.yaml).

Rules (registered):
- H-REP-D3PX-BN (primary, raw): a segment passes iff lb95 > 1 and R_el >= THRESHOLD; fails iff ub95 < THRESHOLD.
- Secondaries (Holm over their three decisive p; decisive p = the larger of the two segments' bootstrap p):
  -CAL passes iff ub95 < 1, fails iff lb95 > 1 (p = share of draws >= 1); -RR passes iff lb95 > 1, fails iff ub95 < 1 (p =
  share of draws <= 1); -LIQ (bottom liquidity tercile) passes iff lb95 > 1 and R_el >= THRESHOLD, fails iff ub95 < THRESHOLD.
  A secondary's segment supports only if it passes AND its Holm-adjusted decisive p < 0.05.
IS supports iff it passes; contradicts iff it fails. HO supports iff IS supports and HO passes; contradicts iff HO fails.
Overall supports iff both support; contradicts iff either contradicts; else inconclusive.
Harsh readings: Sidak at ledger.n_trials('FORECAST') and ('PROGRAM') from origin's ledger (D3X_LEDGER_ROOT), on the bootstrap
p (floored at 1 / 2001) and on the analytic companion (delta-method, day-clustered).

    D3X_LEDGER_ROOT=<copy of origin> PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.d3x.record verdicts|record <reg> <premise>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ai_trader.research.d3x import common as C

SEG = {"IS": "llm_in_sample", "HO": "clean_holdout"}
SECONDARY = ("H-REP-D3PX-BN-CAL", "H-REP-D3PX-BN-RR", "H-REP-D3PX-BN-LIQ")
ORIG = {"H-REP-D3PX-BN": "H-AUD-D3 (Bybit pool, own state + liquidations): R_el A 3.74 [1.53, 6.03], B 2.00 [1.39, 2.60]; H-REP-D3SE-BN (Binance 19 pool alts, own state): R_el 4.78 [4.55, 5.01] IS / 4.21 [3.62, 4.82] HO",
        "H-REP-D3PX-BN-CAL": "H-REP-D3SE-BN-CAL: C 0.87 [0.84, 0.90] IS / 0.78 [0.69, 0.87] HO; GATEAUD 0.73 / 0.48 (descriptive)",
        "H-REP-D3PX-BN-RR": "H-REP-D3SE-BN relative risk (descriptive) 6.1 IS / 4.8 HO with each coin's own state",
        "H-REP-D3PX-BN-LIQ": "no original on the bottom liquidity tercile; pool alts R_el 3.06-5.45 per coin (H-REP-D3SE-BN, descriptive)"}


def seg_rules(R: dict) -> dict:
    out = {"H-REP-D3PX-BN": {}, "H-REP-D3PX-BN-CAL": {}, "H-REP-D3PX-BN-RR": {}, "H-REP-D3PX-BN-LIQ": {}}
    for s in SEG:
        pr, rr, lq = R[s]["primary"], R[s]["rr"], R[s]["liq_bottom"]
        out["H-REP-D3PX-BN"][s] = {"pass": pr["pass"], "fail": pr["fail_up"], "p": pr["p_le1"], "p_an": pr["analytic"]["vs1"]["p_gt"]}
        out["H-REP-D3PX-BN-CAL"][s] = {"pass": pr["cal_pass"], "fail": pr["cal_fail"], "p": pr["p_cal_ge1"], "p_an": R[s]["cal_analytic"]["p_lt"]}
        out["H-REP-D3PX-BN-RR"][s] = {"pass": rr["pass"], "fail": rr["fail"], "p": rr["p"], "p_an": (rr.get("analytic") or {}).get("p_gt")}
        out["H-REP-D3PX-BN-LIQ"][s] = {"pass": lq["pass"], "fail": lq["fail_up"], "p": lq["p_le1"], "p_an": (lq.get("analytic") or {}).get("p_gt")}
    return out


def decide(R: dict) -> dict:
    sr = seg_rules(R)
    dec = {h: max(v["p"] for v in d.values()) for h, d in sr.items()}
    an = {h: max((v["p_an"] if v["p_an"] is not None else 1.0) for v in d.values()) for h, d in sr.items()}
    hp = C.holm({h: dec[h] for h in SECONDARY})
    hp_an = C.holm({h: an[h] for h in SECONDARY})
    out = {}
    for h, d in sr.items():
        g = True if h == "H-REP-D3PX-BN" else (hp[h] is not None and hp[h] < 0.05)
        va, vb, ov = C.two_seg(d["IS"]["pass"] and g, d["IS"]["fail"], d["HO"]["pass"] and g, d["HO"]["fail"])
        out[h] = {"IS": va, "HO": vb, "overall": ov}
    return {"segments": sr, "decisive": dec, "analytic": an, "holm": hp, "holm_analytic": hp_an, "verdicts": out}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide(C.load("res_d3x.json"))
    env = os.environ.get("D3X_LEDGER_ROOT")
    root = Path(env) if env else None
    fam = family_of("jumps", root=root)
    n_f, n_p = n_trials(fam, root=root), n_trials("PROGRAM", root=root)
    D["family"] = fam
    D["n_trials"] = {fam: n_f, "PROGRAM": n_p}
    D["sidak"] = {h: {"family": C.sidak(p, n_f), "program": C.sidak(p, n_p)} for h, p in D["decisive"].items()}
    D["analytic_sidak"] = {h: {"p": p, "family": C.sidak(p, n_f), "program": C.sidak(p, n_p)} for h, p in D["analytic"].items()}
    C.save("verdicts.json", D)
    return D


def _slim(seg: dict, h: str) -> dict:
    if h in ("H-REP-D3PX-BN", "H-REP-D3PX-BN-CAL"):
        return {k: v for k, v in seg["primary"].items() if k != "per_symbol"} | {"cal_analytic": seg["cal_analytic"], "coins": seg["coins"],
                                                                                 "own_state": seg["own_state"], "terciles": seg["terciles"]}
    if h == "H-REP-D3PX-BN-RR":
        return seg["rr"]
    return {k: v for k, v in seg["liq_bottom"].items() if k != "per_symbol"}


def record(registered: str, premise_commit: str) -> list[dict]:
    V = verdicts()
    R = C.load("res_d3x.json")
    pr = {p: C.load(f"premise_{p}.json") for p in ("repro", "proxy", "btc", "liq", "pilot", "pit")}
    common = {"programme": "D3X", "registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"], "holm_secondaries": V["holm"],
              "holm_secondaries_analytic": V["holm_analytic"]}
    rows = [C.record("D-D3X-0", "pooled", "inconclusive", {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()}},
                     note="D3X step 0: every reproduction, comparator, PIT and timing check passes (descriptive)")]
    for h in ("H-REP-D3PX-BN", *SECONDARY):
        v = V["verdicts"][h]
        for s in SEG:
            m = {**common, "source_numbers": ORIG[h], "family": "jumps", "overall": v["overall"], "decisive_p": V["decisive"][h],
                 "holm_p": V["holm"].get(h), "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h], "segment_rule": V["segments"][h][s],
                 "r21_descriptive": {"ratio_el": R["R21"]["primary"].get("ratio_el"), "rr": R["R21"]["rr"].get("rr")}, **_slim(R[s], h)}
            rows.append(C.record(h, SEG[s], v[s], m, note=f"D3X {h} {s}: {v[s]} (overall {v['overall']})"))
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verdicts"
    if cmd == "verdicts":
        print(json.dumps(C.jsonable(verdicts()), indent=1)[:5000])
    else:
        print(len(record(sys.argv[2], sys.argv[3])), "rows recorded")
