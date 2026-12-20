"""SHMM: record verdicts (research/hypotheses_results.jsonl) from data/research/shmm/eval/*.json.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.shmm_record [--dry]
"""

from __future__ import annotations

import argparse
import json

from ai_trader.research import shmm_data as D
from ai_trader.research.hypotheses import record

REPORT = "research/reports/shmm_2026-12-20.md"
EV = D.OUT / "eval"
SEGS = ("llm_in_sample", "clean_holdout")


def L(n: str) -> dict:
    return json.loads((EV / f"{n}.json").read_text(encoding="utf-8"))


def _r(x, nd=5):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v, nd) for v in x[:12]]
    return x


def rows() -> list[tuple]:
    out = []
    h1 = L("h1")
    for seg in SEGS:
        m = {k: _r(h1[seg][k]) for k in ("ic_bucket", "ic_full", "dm_rw", "dm_int", "bottom_minus_rest_30d_logret", "token_months")}
        m["registered_holdout_same_sign"] = h1["registered_holdout_same_sign"]
        out.append(("H-SHMM-1", seg, h1["verdict"][seg], m,
                    f"SHMM ({REPORT}); PIT expanding ridge drift prior on T4-T5 token-months incl. delisting returns; bucket IC (bottom quintile) NW(3), DM vs random walk",
                    "data/research/shmm/eval/h1.json"))
    h2 = L("h2")
    for seg in SEGS:
        m = {"primary": _r(h2["primary"][seg]), "c_rt_10bp": _r(h2["c_rt_10bp"][seg]), "c_rt_6bp": _r(h2["c_rt_6bp"][seg]),
             "mid_weeks_available": h2.get("mid_weeks_available"), "mid_window_descriptive": _r(h2.get("mid_window_descriptive")),
             "registered_holdout_share_gt_half": h2["registered_holdout_share_gt_half"]}
        out.append(("H-SHMM-2", seg, h2["verdict"][seg], m,
                    f"SHMM ({REPORT}); VR(4h/15m) Lo-MacKinlay on 15m trade bars (flagged: no IS ob200 mid; no complete flow_1m mid week), pass = VR < 1 and 2 c_rt/(1-VR) <= 1.5 sigma_1h, token-cluster bootstrap",
                    "data/research/shmm/eval/h2.json"))
    h3 = L("h3")
    for seg in SEGS:
        m = {"rv_lp": _r(h3["rv"][seg]["lp"]), "rv_lp_lvol_spec": _r(h3["rv"][f"{seg}_lvol"]["lp"]), "rv_lp_noctrl": _r(h3["rv"][f"{seg}_noctrl"]["lp"]),
             "casc_x": _r(h3["casc"][seg]["x"]), "casc_pooled_x": _r(h3["casc"][f"{seg}_pooled"]["x"]), "casc_rate": _r(h3["casc"][f"{seg}_rate"]),
             "registered_holdout_signs_agree": h3["registered_holdout_signs_agree"]}
        out.append(("H-SHMM-3", seg, h3["verdict"][seg], m,
                    f"SHMM ({REPORT}); ln RV_1d on ln P with token + week FE and controls (two-way clustered); PPML token + week FE of 4h OI-drop cascades on ln(P/P_listing)",
                    "data/research/shmm/eval/h3.json"))
    h4 = L("h4")
    for seg in SEGS:
        m = {d: _r(h4[f"{d}_{seg}"]) for d in ("cusum", "ms")}
        m["events"] = _r(h4["events"][seg])
        m["criteria"] = h4["criteria"]
        out.append(("H-SHMM-4", seg, h4["verdict"][seg], m,
                    f"SHMM ({REPORT}); >= 3 sigma 4h up-moves on T4-T5 15m bars; CUSUM and filtered 3-state MS Student-t (OI / funding drivers) gates: lead to peak, ARL, short-ladder squeeze-loss removal in the bar engine",
                    "data/research/shmm/eval/h4.json"))
    h5 = L("h5")
    for seg in SEGS:
        m = {"pessimistic": _r(h5[f"pessimistic_{seg}"]), "prorata": _r(h5[f"prorata_{seg}"]), "coverage": _r(h5["coverage"][seg]),
             "registered_holdout_median_gt0": h5["registered_holdout_median_gt0"]}
        out.append(("H-SHMM-5", seg, h5["verdict"][seg], m,
                    f"SHMM ({REPORT}); WMQ replay probe ask fills near qualified resistance (swing high AND round number; ob200 depth peaks unavailable) vs away, paired by day, Wilcoxon",
                    "data/research/shmm/eval/h5.json"))
    s1p = EV / "s1.json"
    if s1p.exists():
        s1 = json.loads(s1p.read_text(encoding="utf-8"))
        for seg in SEGS:
            v = s1["variants"]
            m = {"chosen": s1["selection"]["label"], "criteria": s1["criteria"], "holm_p_is": _r(s1["holm_p_is"]),
                 "net": {k: _r(v[k][seg]["mean_per_symday"]) for k in v}, "nw_chosen": _r(v["chosen"][seg]["nw"]),
                 "decomp_chosen": _r(v["chosen"][seg]["decomp_per_symday"]), "paired": {b: _r(s1["paired"][b][seg]) for b in s1["paired"]},
                 "dsr": _r(s1["selection"]["dsr"]), "pbo": _r(s1["selection"]["pbo"]), "procedure_median_o3": _r(s1["selection"]["procedure_median"]),
                 "tiers": s1["tiers"]}
            out.append(("H-SHMM-S1", seg, s1["verdict"][seg], m,
                        f"SHMM ({REPORT}); tier-A grid (400 configs) in the bar engine, pessimistic trade-through fills, O3 on CPCV splits (IS), frozen, single HO evaluation; paper / research only (short bias)",
                        "data/research/shmm/eval/s1.json"))
    else:
        for seg in SEGS:
            out.append(("H-SHMM-S1", seg, "inconclusive", {"gate": "not run"}, "Not run", ""))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    for hid, seg, v, m, note, data in rows():
        print(hid, seg, v)
        if not a.dry:
            record(hid, seg, v, m, note=note, data=data)


if __name__ == "__main__":
    main()
