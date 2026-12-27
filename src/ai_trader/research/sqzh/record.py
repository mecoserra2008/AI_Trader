"""SQZH result rows (block SQZH): one llm_in_sample and one clean_holdout row per H-SQZH id (failures included), one pooled
row per descriptive id. Every trading row carries a top-level `tier3a` boolean (META2 rule 3). A copy of each written row
goes to data/research/sqzh/result_rows.jsonl so the commit appends exactly these lines to the HEAD blob.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.sqzh.record     # after stage0 + monetise
"""

from __future__ import annotations

import json

from ai_trader.research import hypotheses as H
from ai_trader.research.sqzh import common as C

SEG = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def _r(x, n=5):
    if isinstance(x, float):
        return round(x, n)
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v, n) for v in x]
    return x


def _write(hid: str, seg: str, verdict: str, metrics: dict, note: str) -> dict:
    row = H.record(hid, seg, verdict, _r(metrics), note=note, data="data/research/sqzh/")
    with C.guard(C.OUT / "result_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, default=float) + "\n")
    return row


def run() -> int:
    s0 = json.loads((C.OUT / "stage0.json").read_text(encoding="utf-8"))
    s1 = json.loads((C.OUT / "stage1.json").read_text(encoding="utf-8"))
    n = 0
    # ---------------- descriptive
    d0 = s0["D-SQZH-0"]
    d0["c_tranches"] = json.loads((C.OUT / "repro_o9.json").read_text(encoding="utf-8"))
    d0["c4_identity_check"], d0["c4_linear_check"] = s1["c4_identity_check"], s1["c4_linear_check"]
    _write("D-SQZH-0", "pooled", "inconclusive", {"descriptive": True, **d0}, "All four reproductions pass (v1c max diff 0; O9 P1 IS ratio diff reproduced exactly; 3 tranches |diff| 0; A0 sides 99.98 % agree). 'inconclusive' is the descriptive placeholder.")
    n += 1
    d1 = s0["D-SQZH-1"]
    for seg in ("IS", "HO"):
        x = d1[seg]
        _write("D-SQZH-1", SEG[seg], "inconclusive", {"descriptive": True, "thr_bad_week": s0["thr_bad"], "weeks": x["weeks"], "bad": x["bad"], "class_counts": x["class_counts"],
                                                       "loss_share_crypto": x["loss_share_crypto"], "loss_share_fut": x["loss_share_fut"],
                                                       "share_net_short_start_bad": x["share_bad_net_short_start"], "share_net_short_start_other": x["share_other_net_short_start"],
                                                       "table": x["table"], "rally": d1["rally"].get(seg), "dd_episodes": [e for e in d1["dd_episodes"] if e["seg"] == seg]},
               "Descriptive. Bad weeks are mostly futures-sleeve weeks; the crypto sleeve is more often net long than short at their start. Class precedence FUT > SQUEEZE/CRASH > MIXED (implementation choice).")
        n += 1
    d2 = s0["D-SQZH-2"]
    _write("D-SQZH-2", "pooled", "inconclusive", {"descriptive": True, **d2}, "Descriptive. No feature survives BH q 0.10 in IS (best btc_pct_f24_365 p 0.011, btc_r4w p 0.015, BH q 0.135); the S state has no lift (P(bad|S) 0.10 vs 0.10 IS).")
    n += 1
    d3 = s0["D-SQZH-3"]
    _write("D-SQZH-3", "pooled", "inconclusive", {"descriptive": True, **d3}, f"Classification {d3['classification']} (pooled OOS AUC {d3['model']['pooled_auc']:.3f}, 90 % CI {d3['model']['ci90']}).")
    n += 1
    # ---------------- H-SQZH ids
    for c, v in s1["verdicts"].items():
        k = c[1]
        m = v["MEASURE"]
        extra = {}
        if c == "C4":
            extra["placebo_post_hoc"] = s1["placebo_C4"]
        if c == "C6":
            extra["placebo_post_hoc"] = s1["placebo_C6"]
        for seg in ("IS", "HO"):
            _write(f"H-SQZH-{k}M", SEG[seg], m["verdict"][SEG[seg]], {"tier3a": False, "overall_verdict": m["verdict"]["verdict"], "measure": m[seg],
                                                                    "corr_weekly_v1c_IS": m.get("corr_weekly_v1c_IS"), "bh": s1["bh"].get(f"H-SQZH-{k}M"), **extra},
                   "MEASURE rule (weekly increment on the bad-week dummy, NW lag 4). Measurement, not a trade: tier3a false."
                   + (" For a cut-type overlay the statistic is mechanically positive in bad weeks; see the post hoc placebo." if c in ("C4", "C6") else ""))
            n += 1
        b = v["MONETISE"]
        key = f"{c}|WF|BASE"
        for seg, sname in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
            cm = s1["compare"][sname][key]
            info = {kk: {"dSR": s1["compare"][sname][kk]["dSR"]["diff"], "p_le0": s1["compare"][sname][kk]["dSR"]["p_le0"], "dES5": s1["compare"][sname][kk]["dES5"]["diff"]}
                    for kk in s1["compare"][sname] if kk.startswith(f"{c}|") and kk != key}
            met = {"tier3a": bool(b["tier3a"]), "overall_verdict": b["verdict"], "sharpe_route": b["sharpe_route"], "tail_route": b["tail_route"], "strict": b["strict"],
                   "alt_sharpe": cm["alt_sharpe"], "base_sharpe": cm["base_sharpe"], "dSR": cm["dSR"], "dES5": cm["dES5"], "dMDD": cm["dMDD"],
                   "alt_es5": cm["alt_es5"], "base_es5": cm["base_es5"], "alt_maxdd": cm["alt_maxdd"], "base_maxdd": cm["base_maxdd"], "worst_week": cm["worst_week"],
                   "gate": s1["gates"].get(c), "information": info, "bh": s1["bh"].get(f"H-SQZH-{k}"), "N": s1["N"]}
            if seg == "IS":
                met["size_cut_IS"] = b["size_cut_IS"]
                met["dsr_increment"] = b["dsr"]
                met["candidate"] = s1["candidates"].get(c)
                if c == "C1":
                    met["neighbourhood_bh"] = s1["neighbourhood_bh"]
            note = "TRADE-OFF RULE on the walk-forward book vs v1c (joint paired stationary bootstrap, block 20, 4,000 reps)."
            if c == "C5":
                note += " The walk-forward gate never opened; the WF book differs from v1c only through the K = 4 normalisation (LEV_CAP binding), so its ES5 differences and BH p of 0 are artefacts, not the stream."
            if c == "C6":
                note += " C6 lowers ES5 only by de-leveraging and loses to the mean-matched size cut (k 0.876) on ES5 and max DD."
            _write(f"H-SQZH-{k}", sname, b[sname], met, note)
            n += 1
    _write("D-SQZH-R", "pooled", "inconclusive", {"descriptive": True, "qualifying_candidates": [c for c, v in s1["verdicts"].items() if v["MONETISE"]["verdict"] == "supports"],
                                                  "rule": "(a) none qualifies: no MONETISE id supports; (b) no change recommended"}, "Decision rule applied: no paper read registered.")
    n += 1
    return n


if __name__ == "__main__":
    print(run(), "rows")
