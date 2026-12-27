"""Record the CASCADE verdicts (registered 3941682) from data/research/cascade/{crypto,book,tails}.json into
research/hypotheses_results.jsonl (one row per hypothesis and segment, failures included).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.cascade.record [out_added_bytes_path]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ai_trader.research.cascade import data as D
from ai_trader.research.hypotheses import record as rec

DATA = "data/research/cascade/{crypto,book,tails}.json; daily.npz; book_daily.parquet; trades_*.parquet; feat/*.parquet; recent/*.parquet"
SEGS = ("llm_in_sample", "clean_holdout")
NOTE_L20 = "CASCADE spec A L20 daily net R book incl. funding; entry-only monetisation; book days IS 2022-01-01..2026-06-30, HO 2026-07-01..2026-12-20"
CMP = {"H-CASCADE-1s": "FLAG", "H-CASCADE-2": "TIGHT", "H-CASCADE-3s": "HALF", "H-CASCADE-4": "F3", "H-CASCADE-5": "WF"}


def _load(n: str) -> dict:
    return json.loads((D.OUT / f"{n}.json").read_text(encoding="utf-8"))


def main() -> list[dict]:
    cr, bk, tl = _load("crypto"), _load("book"), _load("tails")
    rows = []
    for hid, var in CMP.items():
        v = cr["verdicts"][hid]
        for sg in SEGS:
            S = cr["segments"][sg]
            m = {"hypothesis_verdict": v["verdict"], "comparison": S["vs"][var], "variant_book": S["books"][var], "base_book": S["books"]["A0"],
                 "n_trials_dsr": cr["n_trials"]}
            if var in ("FLAG", "TIGHT", "HALF", "F3"):
                m["per_coin"] = S["per_coin"][var]
                m["TQR"] = cr["trades"][sg].get(f"TQR_{var}")
            if hid == "H-CASCADE-1s":
                m.update({"placebo_shuffle": S["placebo_shuffle"], "placebo_shift90": S["placebo_shift90"], "placebo_gate": v.get("placebo_gate"),
                          "dsr_is": cr["dsr_FLAG_is"] if sg == "llm_in_sample" else None})
            if hid == "H-CASCADE-2":
                m["tight_neighbourhood"] = {k: S["vs"][k] for k in ("TIGHT-2.0", "TIGHT-3.0")}
                m["tight_detail"] = cr["trades"][sg].get("TIGHT_detail")
                m["sharpe_rule"], m["es5_rule"] = v["sharpe"], v["es5"]
            if hid == "H-CASCADE-5":
                m["picks"] = cr["wf_picks"]
            rows.append(rec(hid, sg, v[sg], m, data=DATA, note=NOTE_L20))
    vw = cr["verdicts"]["H-CASCADE-W"]
    for sg in SEGS:
        t = cr["trades"][sg]
        rows.append(rec("H-CASCADE-W", sg, vw[sg], {"hypothesis_verdict": vw["verdict"], "winners_FLAG": t["winners_FLAG"], "winners_F1": t["winners_F1"],
                                                     "winners_F2": t["winners_F2"], "winners_F3": t["winners_F3"],
                                                     "TQR": {k: t[f"TQR_{k}"] for k in ("FLAG", "TIGHT", "HALF", "F3")}, "cuts_winners_is": vw["cuts_winners"]},
                        data=DATA, note="VOLMON / FUNDR failure-mode check: top-quintile share among FLAG-ged A0 trades vs 0.20; top-quintile R removed per monetisation"))
    for hid in ("H-CASCADE-1", "H-CASCADE-2b", "H-CASCADE-3"):
        v = bk["verdicts"][hid]
        var = {"H-CASCADE-1": "FLAG", "H-CASCADE-2b": "TIGHT", "H-CASCADE-3": "HALF"}[hid]
        for sg in SEGS:
            m = {"hypothesis_verdict": v["verdict"], "v1c": bk["cmp"][var]["v1c"][sg], "v1cP": bk["cmp"][var]["v1cP"][sg], "rule": v,
                 "reconcile_v1c": bk["reconcile_max_abs"], "rewalk_corr_vs_WS16": bk["rewalk_corr_A0_vs_WS16"],
                 "A0_rewalk_vs_official": bk["A0_rewalk_vs_official"]["v1c"][sg]}
            rows.append(rec(hid, sg, v[sg], m, data=DATA, note="CASCADE Book v1c test, six coin streams re-walked (paired stationary bootstrap of daily book returns; Sharpe and ES5 co-primary)"))
    h = tl["history"]
    for hid in ("H-CASCADE-T1", "H-CASCADE-T2", "H-CASCADE-T3"):
        v = tl["verdicts"][hid]
        for sg in SEGS:
            rows.append(rec(hid, sg, v[sg], {"hypothesis_verdict": v["verdict"], **h[hid][sg]}, data=DATA,
                            note="CASCADE tail test: ES5 of side-signed next-24h sigma-standardised returns at entry-eligible closes, flagged minus unflagged (week-cluster bootstrap)"))
    for hid in ("H-CASCADE-V1", "H-CASCADE-V2"):
        v = tl["verdicts"][hid]
        rows.append(rec(hid, "clean_holdout", v["clean_holdout"], {"hypothesis_verdict": v["verdict"], **tl["recorded"][hid]}, data=DATA,
                        note="CASCADE proxy validation on the recorded Bybit liquidation window 2026-11-08..2026-12-20 (flow coverage >= 0.5)"))
    for sg in SEGS:
        rows.append(rec("D-CASCADE-P1", sg, "inconclusive", {"descriptive": True, **h["D-CASCADE-P1"][sg], "bars": h["D-CASCADE-P1"]["bars"] if sg == "llm_in_sample" else None},
                        data=DATA, note="descriptive (no verdict); recorded as inconclusive"))
        S = cr["segments"][sg]
        neigh = {n: S["vs"][n] for n in S["vs"] if n.startswith("N-") or n.startswith("TIGHT-")}
        rows.append(rec("D-CASCADE-N", sg, "inconclusive", {"descriptive": True, "neighbourhood": neigh,
                                                             "share_pos_delay_configs": sum(1 for k, x in neigh.items() if k.startswith("N-") and x["diff"] > 0) / max(1, sum(1 for k in neigh if k.startswith("N-"))),
                                                             "overlap_FLAG_G1": cr["trades"][sg]["overlap_FLAG_G1"]},
                        data=DATA, note="descriptive (no verdict); recorded as inconclusive"))
    rows.append(rec("D-CASCADE-P2", "clean_holdout", "inconclusive", {"descriptive": True, **tl["recorded"]["D-CASCADE-P2"]}, data=DATA,
                    note="descriptive (no verdict); recorded as inconclusive"))
    return rows


if __name__ == "__main__":
    p = D.ROOT / "research" / "hypotheses_results.jsonl"
    n0 = p.stat().st_size
    out = main()
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_bytes(p.read_bytes()[n0:])
    print(len(out), "rows recorded")
