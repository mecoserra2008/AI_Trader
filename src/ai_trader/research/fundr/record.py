"""Record the FUNDR verdicts (registered 0caa404) from data/research/fundr/{crypto,book,persist}.json into
research/hypotheses_results.jsonl (one row per hypothesis and segment, failures included).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fundr.record [out_added_bytes_path]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ai_trader.research.fundr import data as D
from ai_trader.research.hypotheses import record as rec

DATA = "data/research/fundr/{crypto,book,persist}.json; daily.npz; trades_*.parquet; feat/*.parquet"
SEGS = ("llm_in_sample", "clean_holdout")
CMP = {"H-FUNDR-1": "G1", "H-FUNDR-2": "G1-drop", "H-FUNDR-3": "G1-cut", "H-FUNDR-4": "GUARD", "H-FUNDR-5": "LS", "H-FUNDR-6": "O5",
       "H-FUNDR-10": "T-G1", "H-FUNDR-11": "WF"}


def _load(n: str) -> dict:
    return json.loads((D.OUT / f"{n}.json").read_text(encoding="utf-8"))


def main() -> list[dict]:
    cr, bk, ps = _load("crypto"), _load("book"), _load("persist")
    rows = []
    for hid, var in CMP.items():
        v = cr["verdicts"][hid]
        for sg in SEGS:
            S = cr["segments"][sg]
            base = "T-A0" if var.startswith("T-") else "A0"
            m = {"hypothesis_verdict": v["verdict"], "comparison": S["vs"][var], "variant_book": S["books"][var], "base_book": S["books"][base],
                 "funding_R": {"variant": S["funding_R"].get(var), "base": S["funding_R"].get(base)}, "six_coin": S["vs6"].get(var),
                 "n_trials_dsr": cr["n_trials"]}
            if hid == "H-FUNDR-1":
                m.update({"placebo_shuffle": S["placebo_shuffle"], "placebo_shift90": S["placebo_shift90"], "placebo_gate": v.get("placebo_gate"),
                          "per_coin": S["per_coin_G1"], "dsr_is": cr["dsr_G1_is"] if sg == "llm_in_sample" else None,
                          "trades": cr["trades"][sg]})
            if hid == "H-FUNDR-4":
                m["per_coin"] = S["per_coin_GUARD"]
                m["guard_drop"] = S["vs"]["GUARD-drop"]
            if hid == "H-FUNDR-6":
                m["per_coin"] = S["per_coin_O5"]
                m["winners_O5"] = cr["trades"][sg].get("winners_O5")
            if hid == "H-FUNDR-11":
                m["picks"] = cr["wf_picks"]
            rows.append(rec(hid, sg, v[sg], m, data=DATA, note="FUNDR spec A L20 daily net R book incl. funding; section-3a tier; book days IS 2022-01-01..2026-06-30, HO 2026-07-01..2026-12-20"))
    v8 = cr["verdicts"]["H-FUNDR-8"]
    for sg in SEGS:
        t = cr["trades"][sg]
        rows.append(rec("H-FUNDR-8", sg, v8[sg], {"hypothesis_verdict": v8["verdict"], "winners_G1": t["winners_G1"], "G1_base_winners": t["G1_base_winners"],
                                                   "winners_T_G1": t.get("winners_T_G1"), "winners_GUARD": t.get("winners_GUARD")}, data=DATA,
                        note="VOLMON failure-mode check: top-quintile share among G1-flagged A0 trades vs 0.20 (binomial)"))
    for hid, key in (("H-FUNDR-7", "H7"), ("H-FUNDR-9", "H9")):
        v = bk["verdicts"][hid]
        for sg in SEGS:
            m = {"hypothesis_verdict": v["verdict"], "v1c": bk[key]["v1c"][sg], "v1cP": bk[key]["v1cP"][sg], "reconcile_v1c": bk["reconcile_max_abs"]}
            if key == "H7":
                m["a_share"] = bk["H7_a"]
            else:
                m["rewalk_corr_vs_WS16"] = bk["H9_rewalk_corr_A0_vs_WS16"]
                m["A0_rewalk_vs_official"] = bk["H9_A0_rewalk_vs_official"]["v1c"][sg]
            rows.append(rec(hid, sg, v[sg], m, data=DATA, note="FUNDR Book v1c test (paired stationary bootstrap of daily book returns)"))
    for hid, side in (("H-FUNDR-F1", "bottom"), ("H-FUNDR-F2", "top")):
        v = ps["verdicts"][hid]
        for sg in SEGS:
            rows.append(rec(hid, sg, v[sg], {"hypothesis_verdict": v["verdict"], **ps["forecast"][side][sg], "coefs_last": ps["forecast"][side]["coefs"][-1]},
                            data=DATA, note="FUNDR decile forecast vs Markov persistence, Brier DM (NW 6)"))
    for sg in SEGS:
        rows.append(rec("D-FUNDR-P1", sg, "inconclusive", {"descriptive": True, "persistence": {k: v for k, v in ps["persistence"].items() if not k.startswith("decile_")},
                                                           "decile": ps["persistence"].get(f"decile_{sg}")}, data=DATA, note="descriptive (no verdict); recorded as inconclusive"))
        S = cr["segments"][sg]
        neigh = {n: S["vs"][n] for n in S["vs"] if n.startswith("G-") or n in ("G1", "OI")}
        rows.append(rec("D-FUNDR-N", sg, "inconclusive", {"descriptive": True, "neighbourhood": neigh,
                                                          "share_pos": sum(1 for x in neigh.values() if x["diff"] > 0) / len(neigh)},
                        data=DATA, note="descriptive (no verdict); recorded as inconclusive"))
    return rows


if __name__ == "__main__":
    p = D.ROOT / "research" / "hypotheses_results.jsonl"
    n0 = p.stat().st_size
    out = main()
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_bytes(p.read_bytes()[n0:])
    print(len(out), "rows recorded")
