"""META2 result rows (one pooled row per D-META2 id; descriptive, 'inconclusive' is the placeholder and the registered
classification sits in the metrics) and diary entries.

Rows and entries are written to staged copies of the HEAD blobs (scratchpad/meta2/stage/) so the commit can be built as
HEAD blob + appended lines; the same lines are appended to the working-tree files.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.meta2.record
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ai_trader.core.time import now
from ai_trader.research import diary
from ai_trader.research.meta2.common import OUT, ROOT, clean

STAGE = ROOT / "scratchpad" / "meta2" / "stage"
DATA = "data/research/meta2/{results.json, codes_new.csv, codes_old.csv}; research/reports/meta2_2026-12-27.md"
NOTE = "META2 descriptive (registered 13dae1b; no verdict, 'inconclusive' is the placeholder; classification in metrics)"


def _head_blob(path: str) -> bytes | None:
    r = subprocess.run(["git", "cat-file", "blob", f"HEAD:{path}"], cwd=ROOT, capture_output=True)
    return r.stdout if r.returncode == 0 else None


def _pred(p: dict) -> dict:
    keep = {}
    for y in ("y_strict", "y_soft"):
        v = p[y]
        keep[y] = {"levels": {k: {"n": x["n"], "k": x["k"], "rate": x["rate"][0], "clusters": x["clusters"]}
                              for k, x in v["levels"].items()},
                   "diff": v["diff"], "lo": v["lo"], "hi": v["hi"], "p_dir": v["p_dir"], "p_opp": v["p_opp"],
                   "testable": v["testable"], "classification": v["classification"]}
    return {"predictor": p["predictor"], "level_a": p["level_a"], "level_b": p["level_b"],
            "meta_direction": p["meta_direction"], "classification": p["classification"], **keep}


def rows_from(r: dict) -> list[tuple[str, dict]]:
    out = []
    d1 = r["D1"]
    out.append(("D-META2-1", {"classification": d1["classification"], "n": r["n_S_new"], "clusters": r["clusters_S_new"],
                              "S_new_rate": r["S_new_rate"], "S_old_rate": r["S_old_rate"], "m2": d1["m2"],
                              "charter_table": d1["charter"], "charter_classification": d1["charter_classification"],
                              "m2_soft": d1["m2_soft"], "h9_n_agree": d1["h9_signs"]["n_agree"],
                              "h9_agree": d1["h9_signs"]["agree"], "auc_leave_one_cluster_out": d1["auc_leave_one_cluster_out"],
                              "m2_reproduction": r["m2_reproduction"], "lenient_outcome": {
                                  "rate_old": r["outcome_sensitivity"]["lenient_old"],
                                  "rate_new": r["outcome_sensitivity"]["lenient_new"],
                                  "m2_auc": r["outcome_sensitivity"]["m2_lenient_new"]["auc"]},
                              "charter_verdict": r["charter_verdict"]}))
    for hid in ("D-META2-2", "D-META2-3", "D-META2-4", "D-META2-5", "D-META2-6"):
        m = _pred(r["predictors"][hid])
        if hid == "D-META2-4":
            s = r["predictor_sensitivity"]
            m["sensitivity"] = {k: s[k]["classification"] for k in ("external_intake3_map", "external_incl_academic_intake3_map")}
        if hid == "D-META2-2":
            m["lenient_outcome"] = r["outcome_sensitivity"]["persistence_lenient_new"]["classification"]
            m["S_old_same_test"] = r["predictor_sensitivity"]["persistence_S_old"]["classification"]
        if hid == "D-META2-5":
            m["m0_frozen_std"] = r["predictor_sensitivity"]["complexity_m0_frozen_std"]
        if hid == "D-META2-6":
            m["lenient_outcome"] = r["outcome_sensitivity"]["stage_lenient_new"]["classification"]
            m["S_old_same_test"] = r["predictor_sensitivity"]["stage_S_old"]["classification"]
            m["stage3_new"] = [{k: x[k] for k in ("level", "n", "k", "rate")} for x in r["predictor_sensitivity"]["stage3_new"]]
        out.append((hid, m))
    d7 = r["D7"]
    out.append(("D-META2-7", {k: d7[k] for k in ("classification", "n", "clusters", "mean_prior", "rate", "gap", "gap_lo",
                                                  "gap_hi", "p_gap_le0", "ratio", "auc", "auc_lo", "auc_hi", "p_auc_le_half",
                                                  "brier", "reliability", "mean_prior_effect_old", "mean_prior_effect_new",
                                                  "mean_prior_new_by_target")}))
    D8 = r["D8"]

    def slim(tbl):
        return [{k: x[k] for k in ("level", "n", "k", "rate", "lo", "hi")} for x in tbl]

    out.append(("D-META2-8", {"descriptive": True,
                              "all": {f: slim(D8["all"][f]) for f in ("target", "persistence", "source", "stage", "target_x_stage")},
                              "new": {f: slim(D8["new"][f]) for f in ("target", "persistence", "source", "stage")},
                              "cells_all": D8["cells_all"], "detail_counts_all": D8["detail_counts_all"],
                              "replication_sample": D8["replication_all"]["sample"]}))
    out.append(("D-META2-9", {k: {kk: v[kk] for kk in ("label", "n", "clusters", "k", "rate", "lo", "hi", "survivors", "n_new",
                                                       "k_new", "classification", "k_audited_exploratory", "audit_removed")}
                              for k, v in r["D9"].items()}))
    out.append(("D-META2-10", {"descriptive": True, "n_survivors_new": r["D10"]["n_survivors_new"],
                               "survivors_new": [{k: s[k] for k in ("id", "target", "stage", "is", "ho")} for s in r["D10"]["survivors_new"]],
                               "book_v1c": {"official": [1.38, 1.40], "v1ch_debiased": 1.10, "v1ch_80": [0.55, 1.65],
                                            "with_v11u": 1.0, "with_v11u_80": [0.44, 1.55], "fc_p_success": 0.37},
                               "trend_premium_payscan_R": {"is": 0.26, "is_80": [0.02, 0.51], "ho": 0.65}}))
    out.append(("D-META2-11", {"ranked": [{k: c[k] for k in ("rank", "key", "name", "cell", "cell_n", "cell_rate", "m", "m_reason",
                                                             "prior", "naive_div3", "data")} for c in r["D11"]["ranked"]],
                               "rule_queue": [c["key"] for c in r["D11"]["queue"]],
                               "recommended_queue_report": ["C1a+C1b EXEC-V1C", "C4 SQUEEZE-HEDGE", "C6 ETF-FLOW (needs approval)",
                                                            "C5 FSKEW-FIN (filler)"],
                               "departures": {"C7": "not recommended: E2 OPEN rests on audited survivors; carry vs cash measured ~0 by CARRYX, PAYSCAN, XFUND",
                                              "C3": "paid; book-level prior ~0.08 vs rule 0.02"}}))
    d12 = r["D12"]
    out.append(("D-META2-12", {"descriptive": True, "corrections_new_rows": d12["corrections_new_rows"]["n"],
                               "diary_mistakes": len(d12["diary_mistakes"]),
                               "diary_mistake_titles": [x["title"] for x in d12["diary_mistakes"]],
                               "post_hoc_by_registry_text": d12["post_hoc_new"],
                               "post_hoc_by_result_notes": {"effect_defined": 11, "survived": 2, "ids_survived": ["H-CARRYX-16", "H-CARRYX-20"]},
                               "ledger_inconsistencies": d12["ledger_inconsistencies"]["n"]}))
    out.append(("D-META2-R", {"descriptive": True, "charter_verdict": r["charter_verdict"],
                              "priors": r["D7"]["classification"],
                              "exhausted_rule": [k for k, v in r["D9"].items() if v["classification"] == "EXHAUSTED"],
                              "low_yield_rule": [k for k, v in r["D9"].items() if v["classification"] == "LOW-YIELD"],
                              "recommendation": "keep charter rules 1-10 (no predictor REVERSED) but drop the charter as a scoring "
                                                "model (frozen M2 FAILS); replace the base-rate table by the target x stage table; "
                                                "priors = min(prior / 3, cell rate); stop E1 E3 E4 E5 E6 and carry vs cash; "
                                                "queue EXEC-V1C, SQUEEZE-HEDGE, ETF-FLOW (approval), FSKEW-FIN filler"}))
    return out


def main() -> None:
    r = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    STAGE.mkdir(parents=True, exist_ok=True)
    head = _head_blob("research/hypotheses_results.jsonl")
    assert head is not None
    staged = STAGE / "hypotheses_results.jsonl"
    staged.write_bytes(head)
    lines = []
    for hid, m in rows_from(r):
        row = {"ts": now().isoformat(), "id": hid, "segment": "pooled", "verdict": "inconclusive", "metrics": clean(m),
               "data": DATA, "note": NOTE}
        lines.append(json.dumps(row, default=float) + "\n")
    with staged.open("a", encoding="utf-8", newline="\n") as f:
        f.writelines(lines)
    with (ROOT / "research" / "hypotheses_results.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.writelines(lines)
    print(f"{len(lines)} rows")


# ------------------------------------------------------------------------------------------------------------- diary
def diary_entries(entries: list[dict]) -> list[Path]:
    """Write entries through diary.entry into staged copies of today's HEAD diary files, then append the same text to
    the working-tree files. Returns the staged paths."""
    STAGE.mkdir(parents=True, exist_ok=True)
    ddir = STAGE / "diary"
    ddir.mkdir(parents=True, exist_ok=True)
    day = f"{now():%Y-%m-%d}"
    md_rel, idx_rel = f"research/diary/{day}.md", "research/diary/index.jsonl"
    md_head, idx_head = _head_blob(md_rel), _head_blob(idx_rel)
    md_p, idx_p = ddir / f"{day}.md", ddir / "index.jsonl"
    if md_head is not None:
        md_p.write_bytes(md_head)
    elif md_p.exists():
        md_p.unlink()
    idx_p.write_bytes(idx_head or b"")
    md0, idx0 = (md_p.read_bytes() if md_p.exists() else b""), idx_p.read_bytes()
    saved = diary._dir
    try:
        diary._dir = lambda: ddir
        for e in entries:
            diary.entry(e["kind"], e["title"], e["body"], tags=e.get("tags", ()), hypotheses=e.get("hypotheses", ()),
                        links=e.get("links", ()))
    finally:
        diary._dir = saved
    # diary.entry writes in text mode (CRLF on Windows); the committed blobs are LF
    add_md = md_p.read_bytes()[len(md0):].replace(b"\r\n", b"\n")
    add_idx = idx_p.read_bytes()[len(idx0):].replace(b"\r\n", b"\n")
    md_p.write_bytes(md0 + add_md)
    idx_p.write_bytes(idx0 + add_idx)
    wt_md, wt_idx = ROOT / md_rel, ROOT / idx_rel
    with wt_md.open("ab") as f:
        f.write(add_md)
    with wt_idx.open("ab") as f:
        f.write(add_idx)
    return [md_p, idx_p]


if __name__ == "__main__":
    main()
