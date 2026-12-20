"""TRX: record verdicts (research/hypotheses_results.jsonl) from data/research/trx/eval/*.json.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trx_record [--dry]
"""

from __future__ import annotations

import argparse
import json

from ai_trader.research import trx_stage1 as S1
from ai_trader.research.hypotheses import record

REPORT = "research/reports/trx_2026-12-20.md"
SEGS = S1.SEGS
CELLS = ("C_4h", "C_1d", "F_4h", "F_1d")


def _r(x, nd=4):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items() if k not in ("bins",)}
    if isinstance(x, list):
        return [_r(v, nd) for v in x[:12]]
    return x


def _ex(path: str) -> bool:
    return (S1.EVAL / f"{path}.json").exists()


def rows() -> list[tuple]:
    out = []
    h1 = S1.load("h1")
    for s in SEGS:
        m = {k: _r({a: h1["cells"][k][s].get(a) for a in ("pairs", "slope", "t", "p_gt", "holm_p_gt", "disp_obs", "disp_null_mean", "disp_p",
                                                           "book_sharpe_ann")}) for k in CELLS}
        m.update({"n_is_supporting_cells": h1["n_is_supporting_cells"], "registered_holdout_reading": h1["registered_holdout_reading"]})
        out.append(("H-TRX-1", s, h1["verdict"][s], m, (f"TRX ({REPORT}); EW trend book (10 rules) per class, non-overlapping K-bar blocks, "
                    "slope of next on previous block (HAC), Holm over C/F x 4h/1d; dispersion vs circular block bootstrap"),
                    "data/research/trx/eval/h1.json"))
    h2 = S1.load("h2")
    for s in SEGS:
        m = {}
        for k in CELLS:
            c = h2["cells"][k].get(s, {})
            m[k] = _r({"n": c.get("n"), "base_rate": c.get("base_rate"), "skill": c.get("skill"), "auc": c.get("auc"),
                       "dm_t": c.get("dm", {}).get("t"), "dm_p": c.get("dm", {}).get("p_gt"), "holm_p": c.get("holm_p_gt"),
                       "ece": c.get("reliability", {}).get("ece")})
        m.update({"n_is_supporting_cells": h2["n_is_supporting_cells"], "registered_holdout_reading": h2["registered_holdout_reading"]})
        out.append(("H-TRX-2", s, h2["verdict"][s], m, (f"TRX ({REPORT}); L2 logit (C 1) on the registered state features, purged quarterly "
                    "walk-forward, Brier skill vs expanding base rate, block DM (K bars), Holm over 4 cells"), "data/research/trx/eval/h2.json"))
    h3 = S1.load("h3")
    for s in SEGS:
        m = {"attention_equals_ols": h3["attention_equals_ols"], "att_ols_maxdiff": {k: h3["cells"][k].get("att_ols_maxdiff") for k in CELLS}}
        for k in CELLS:
            c = h3["cells"][k].get(s, {})
            if "tests" in c:
                m[k] = _r({"n": c["n"], "mse": c["mse"], "brier": c["brier"], "r2_oos_ols": c["ols_r2_oos"], "r2_oos_ar": c["ar_r2_oos"],
                           "dm_t": {t: c["tests"][t]["t"] for t in c["tests"]}, "holm_p": {t: c["tests"][t].get("holm_p_gt") for t in c["tests"]},
                           "beats_all": c.get("beats_all")})
        m.update({"n_is_cells_beating_all": h3["n_is_cells_beating_all"], "n_is_cells_losing_to_ols": h3["n_is_cells_losing_to_ols"],
                  "registered_holdout_reading": h3["registered_holdout_reading"]})
        out.append(("H-TRX-3", s, h3["verdict"][s], m, (f"TRX ({REPORT}); OLS attention w=x_q'(X'X)^-1 x_t (= OLS, verified) and the sharpened "
                    "AR (softmax tau, top-m, inner purged CV) vs OLS, kNN analogs (k inner CV), LPM and logit; block DM, Holm over 20"),
                    "data/research/trx/eval/h3.json"))
    if _ex("h4"):
        h4 = S1.load("h4")
        for s in SEGS:
            m = {"best_model": h4["best_model"], "mean_is_brier": _r(h4["mean_is_brier"], 5)}
            for k in CELLS:
                c = h4["cells"].get(k, {}).get(s, {})
                m[k] = _r({"n": c.get("n"), "brier_pool": c.get("brier_pool"), "brier_spec": c.get("brier_spec"), "skill_pool": c.get("skill_pool"),
                           "t_pool_vs_spec": c.get("dm_pool_vs_spec", {}).get("t"), "t_pool_vs_base": c.get("dm_pool_vs_base", {}).get("t"),
                           "holm_p_worse": c.get("holm_p_worse"), "holm_p_beats_base": c.get("holm_p_beats_base")})
            m["registered_holdout_reading"] = h4["registered_holdout_reading"]
            out.append(("H-TRX-4", s, h4["verdict"][s], m, (f"TRX ({REPORT}); best stage-1 model pooled on C + F (F dummy) vs class-specific, "
                        "block DM, Holm over 4 cells"), "data/research/trx/eval/h4.json"))
    if _ex("s2"):
        s2 = S1.load("s2")
        for s in SEGS:
            m = {"classes_passing_by_rule": s2["classes_passing_by_rule"]}
            seg = "is" if s == SEGS[0] else "ho"
            for k, c in s2["cells"].items():
                m[k] = {"pbo": _r(c["pbo"].get("pbo")),
                        **{x: _r({"n": r[seg].get("n"), "mean_R": r[seg].get("mean_R"), "t_day": r[seg].get("t_day"),
                                  "sharpe_ann": r[seg].get("sharpe_ann"), "dsr": r["dsr"].get("dsr"), "holm_p": r.get("holm_p"),
                                  "std": r["std"]}) for x, r in c["rows"].items()}}
            out.append(("H-TRX-S2", s, s2["verdict"][s], m, (f"TRX ({REPORT}); 10 rules + EW per class x TF, net R per trade (entry-day "
                        "clustered NW), Holm over rules, DSR N 78, CPCV PBO, block-bootstrap Sharpe vs EW and VOLTF-gated EW"),
                        "data/research/trx/eval/s2.json"))
    if not _ex("s1"):
        h2v, h3v = S1.load("h2")["verdict"][SEGS[0]], S1.load("h3")["verdict"][SEGS[0]]
        for s in SEGS:
            out.append(("H-TRX-S1", s, "inconclusive", {"not_run": True, "gate": "closed", "h2_is_verdict": h2v, "h3_is_verdict": h3v,
                                                        "reason": "not run: gate. Registered: runs only if the llm_in_sample verdict of H-TRX-2 or "
                                                                  "H-TRX-3 is supports; H-TRX-2 contradicts, H-TRX-3 inconclusive."},
                        f"TRX ({REPORT}); stage-2 gate closed, the P(GOOD)-gated EW book was not traded", ""))
    if _ex("s1"):
        s1 = S1.load("s1")
        for s in SEGS:
            seg = "is" if s == SEGS[0] else "ho"
            m = {k: {x: _r({"n": r[seg].get("n"), "mean_R": r[seg].get("mean_R"), "sharpe_ann": r[seg].get("sharpe_ann"),
                            "std": r["std"]}) for x, r in c["rows"].items()} for k, c in s1["cells"].items()}
            out.append(("H-TRX-S1", s, s1["verdict"][s], m, f"TRX ({REPORT}); P(GOOD)-gated EW book", "data/research/trx/eval/s1.json"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--note-s1", default="")
    a = ap.parse_args()
    for hid, seg, v, m, note, data in rows():
        print(hid, seg, v)
        if not a.dry:
            record(hid, seg, v, json.loads(json.dumps(m, default=float)), note=note, data=data)


if __name__ == "__main__":
    main()
