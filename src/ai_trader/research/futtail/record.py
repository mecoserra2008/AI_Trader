"""FUTTAIL result rows (block FUTTAIL, registered 11dea6d): one pooled row per descriptive id (D-1 / D-2 per segment), one
llm_in_sample and one clean_holdout row per H-FUTTAIL id, failures and untested ids included. Every Stage 1 row carries a
top-level `tier3a` boolean (META2 rule 3). A copy of every written row goes to data/research/futtail/result_rows.jsonl so
the commit appends exactly these lines to the HEAD blob.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.futtail.record     # after stage0 + stage1
"""

from __future__ import annotations

import json

from ai_trader.research import hypotheses as H
from ai_trader.research.futtail import common as C

SEG = {"IS": "llm_in_sample", "HO": "clean_holdout"}
DATA = "data/research/futtail/"


def _r(x, n=5):
    if isinstance(x, float):
        return round(x, n)
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v, n) for v in x]
    return x


def _write(hid: str, seg: str, verdict: str, metrics: dict, note: str) -> dict:
    row = H.record(hid, seg, verdict, _r(metrics), note=note, data=DATA)
    with C.guard(C.OUT / "result_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, default=float) + "\n")
    return row


def run() -> int:
    s0 = json.loads((C.OUT / "stage0.json").read_text(encoding="utf-8"))
    s1 = json.loads((C.OUT / "stage1.json").read_text(encoding="utf-8"))
    ex = json.loads((C.OUT / "exploratory.json").read_text(encoding="utf-8"))
    p = C.OUT / "result_rows.jsonl"
    if p.exists():
        raise SystemExit("result_rows.jsonl exists: rows were already recorded")
    n = 0
    d = {"descriptive": True}
    _write("D-FUTTAIL-0", "pooled", "inconclusive", {**d, **s0["D-FUTTAIL-0"]},
           "All reproductions pass: V11 vs trendsr max diff 0 (IS Sharpe 0.5663 = V11U 0.566); FUTTAIL engine = fastv11 exactly; v1c compose and v1c with my FUT stream diff 0; SQZH Sharpe 1.396/1.428, ES5 117.6/119.5 bp, MDD 9.00/5.54 %; SQZH bad weeks 29/3, futures share 70/82 %, 22 futures-led; decompositions < 1e-16. 'inconclusive' is the descriptive placeholder.")
    n += 1
    d1 = s0["D-FUTTAIL-1"]
    for s in ("IS", "HO"):
        _write("D-FUTTAIL-1", SEG[s], "inconclusive", {**d, "L-SLV": d1[f"L-SLV_{s}"], "L-V1C": d1[f"L-V1C_{s}"],
                                                       **({f"L-SLV_{k}": d1[f"L-SLV_IS_{k}"] for k, _a, _b in C.SUBPERIODS} if s == "IS" else {})},
               "Descriptive. IS: equity indices carry 31 % of the sleeve's bad-week loss on 22-24 % of its ex-ante risk; FX 23 % of the loss on 21 % of risk but only 6 % of all P&L; about 4.8 of 7 classes lose in a bad week; loss Herfindahl 0.07-0.08 (broad). In v1c's bad weeks energy (18 %) and equity (31 %) are over-represented.")
        n += 1
    d2 = s0["D-FUTTAIL-2"]
    for s in ("IS", "HO"):
        m = {**d, "L-SLV_bad": d2[f"L-SLV_{s}_bad"], "L-V1C_bad": d2[f"L-V1C_{s}_bad"]}
        if s == "IS":
            m.update({"L-SLV_all_losing_weeks": d2["L-SLV_IS_all_losing_weeks"], "A_all_IS_weeks_quantiles": d2["A_all_IS_weeks_quantiles"],
                      "A_bad_share_above_p90": d2["A_bad_share_above_p90"]})
        _write("D-FUTTAIL-2", SEG[s], "inconclusive", m,
               "Descriptive. Bad weeks are late-trend reversals (IS 83/112 REVERSAL, 29 MIXED, 0 WHIPSAW; 68 % of the loss from positions aged >= 60 sessions, 85 % from positions in profit at the start) - but so are ordinary losing weeks (rev share 0.58 vs 0.61): age does not distinguish them. What does is ex-post alignment across markets (74 % of bad weeks above the all-week 90th percentile of A).")
        n += 1
    _write("D-FUTTAIL-3", "pooled", "inconclusive", {**d, **s0["D-FUTTAIL-3"]},
           "Descriptive. Bad weeks carry larger ex-post moves in 10y / 2y yields and VIX (MW p < 0.003 sleeve). Scheduled events: sleeve P(bad | event week) 10.8 % vs 6.0 % (2020+, Fisher p 0.17); v1c P(bad | FOMC week) 20 % vs 8 % (2017+, OR 2.9, p 0.026) - outside any BH family, four Fisher tests, a lead only. SVB week 2023-03-13: sleeve -3.0 %, mostly long European / UK equity indices and a short CME BTC, bonds only -0.3 %.")
    n += 1
    _write("D-FUTTAIL-4", "pooled", "inconclusive", {**d, **s0["D-FUTTAIL-4"]},
           "Descriptive. Going into sleeve bad weeks the sleeve carries more ex-ante risk (exvol median 13.8 % vs 10.5 %), more aligned positions (pcr 1.84 vs 1.59, xcc 0.78 vs 0.29), stronger signals and a stronger recent run. None of it differs going into v1c's bad weeks (exvol 0.097 vs 0.100, p 0.97) or the vol-standardised bad weeks.")
    n += 1
    _write("D-FUTTAIL-5", "pooled", "inconclusive", {**d, **s0["D-FUTTAIL-5"], "exploratory_post_hoc": ex},
           "Descriptive. 10 of 16 features pass BH q 0.10 on L-SLV (exvol AUC 0.71 [0.67, 0.74], sigext 0.66, pcr 0.66, kcr 0.65, r4w 0.64, xcc 0.61, ccr 0.61, inprofit 0.60, gross 0.58, d2y 0.56); exvol, pcr, ccr, kcr, xcc, sigext, inprofit, r4w and d2y are > 0.5 in all 4 sub-periods; on the vol-standardised label L-SLVZ every structure feature is <= 0.49 and on L-V1C every feature is 0.42-0.59 (none p < 0.05). The ranking is a sleeve-vol forecast.")
    n += 1
    _write("D-FUTTAIL-G", "pooled", "inconclusive", {**d, **s0["D-FUTTAIL-G"]},
           "Gate closed for S1, S2 and S3: each trigger (ccr 0.610, xcc 0.613, kcr 0.647) passes (i)-(iii) but fails (iv): AUC on L-SLVZ 0.481 / 0.465 / 0.491. Stage 1 not run (registered rule).")
    n += 1
    for hid in ("H-FUTTAIL-P1", "H-FUTTAIL-P2"):
        r = s0[hid]
        for s in ("IS", "HO"):
            seg_v = r["llm_in_sample"] if s == "IS" else r["clean_holdout"]
            m = {"tier3a": False, "verdict_overall": r["verdict"], "classification": r["classification"], "auc": r[s], "per_year": r["per_year"] if s == "IS" else None,
                 "n_trials_note": "measurement id; no DSR"}
            if hid == "H-FUTTAIL-P1" and s == "IS":
                m["coef_all_IS"] = r["coef_all_IS"]
                m["exploratory_auc_on_L-SLVZ"] = ex["p1_scores_vs_LSLVZ"]
            note = (f"{hid} overall {r['verdict']} ({r['classification']}). " +
                    ("Walk-forward AUC 0.665 [0.613, 0.716] on raw sleeve bad weeks 2010-2026H1, every test year but 2014 > 0.5; HO 0.648 (6 bad weeks, p 0.16). Exploratory: the same scores on the vol-standardised label 0.454 [0.393, 0.516] - the skill is a vol forecast (exvol carries the largest coefficient)."
                     if hid == "H-FUTTAIL-P1" else "The sleeve-trained scores do not rank v1c's bad weeks: AUC 0.509 [0.444, 0.584] IS (29 bad), HO 0.683 (3 bad, p 0.18)."))
            _write(hid, SEG[s], seg_v, m, note)
            n += 1
    for k, ids in (("S1", ("H-FUTTAIL-1", "H-FUTTAIL-1s")), ("S2", ("H-FUTTAIL-2", "H-FUTTAIL-2s")), ("S3", ("H-FUTTAIL-3", "H-FUTTAIL-3s"))):
        g = s1["gate"][k]
        for hid in ids:
            for s in ("IS", "HO"):
                _write(hid, SEG[s], "inconclusive", {"tier3a": False, "tested": False, "gate": g},
                       f"Not tested: D-FUTTAIL-G closed for {k} (trigger {g['trigger']} predicts raw sleeve bad weeks but not the vol-standardised ones, condition (iv)). Recorded as registered.")
                n += 1
    _write("D-FUTTAIL-R", "pooled", "inconclusive", {**d, "rule_branch": "b", "tested_candidates": s1.get("tested", [])},
           "Rule (b): no candidate tested, none qualifies; no change, no paper shadow, no loop. The sleeve's bad weeks are broad late-trend reversals whose only ex-ante handle is the sleeve's ex-ante vol (exhausted as a sizing input; v1c's vol scaling already absorbs it).")
    n += 1
    print("rows", n)
    return n


if __name__ == "__main__":
    run()
