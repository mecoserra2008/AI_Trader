"""AIREC result rows for the ids that are descriptive now (block as registered in df899cf; code frozen at 33c69c7).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.airec.record <registration> <premise> <ledger>

D-AIREC-P, D-AIREC-COUNT and D-DESK-V0CELL write one pooled descriptive row each (placeholder verdict inconclusive; no trial
count). AUD-AI-CITE-F, AUD-AI-STATE-F and D-AI-BLOCK-F are forward reads (airec.later; read on or after 2027-02-15).
Captured appends go to data/research/airec/append_results/ (the premise's capture files were committed with 33c69c7).
"""

from __future__ import annotations

import sys

from . import common as C

C.CAP = C.OUT / "append_results"


def record(reg_commit: str, premise_commit: str, ledger_commit: str) -> None:
    reg = C.origin_registry()
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_commit": ledger_commit, "run": True, "descriptive": True,
              "result": "descriptive"}
    b, c, d, e = (C.load(f"premise_{q}.json") for q in "bcde")
    C.record("D-AIREC-P", "pooled", "inconclusive",
             common | {"family": "data_quality", "all_pass": pr["all_pass"], "checks": pr["checks"],
                       "cite": {"scores": {k: {x: b["scores"][k][x] for x in ("share", "chance", "pi_hat", "tokens", "sessions", "ci95_share")} for k in b["scores"]},
                                "chance": b["chance"], "simulation": b["simulation"]},
                       "state": {"coverage": c["coverage_by_packet_version"], "exact": c["exact"]["share"], "swapped": c["swapped"]["share"],
                                 "chance_cell_mean": c["chance_cell_mean"], "sessions_printing_players_words": c["sessions_printing_players_words"],
                                 "simulation": c["simulation"]},
                       "blocks": {"n": d["blocked_candidates_2026"], "by_category": d["by_category"], "uncategorised": d["uncategorised"]},
                       "reasons_parsed": 0},
             note=("AIREC premise outputs: 21 / 21 checks; synthetic reasons from 198 real 2026 packets score 1.000 (as printed, 50,876 tokens) and 1.000 "
                   f"(re-expressed); perturbed numbers {b['scores']['perturbed']['share']:.3f} at a chance rate of {b['chance']['pooled']:.3f}; pi_hat rule size 0 / 1,200 "
                   "worlds at 0.90, power 1.00 at 0.97; state rule size <= 0.003 at 0.90, power 0.93-0.98 at 0.97; 2,492 / 2,492 candidate cells parsed; 1,189 / 1,189 "
                   "block strings categorised; no 2026 reason parsed (descriptive)"),
             data="data/research/airec/premise.json", registry=reg)
    p = e["pins"]
    C.record("D-AIREC-COUNT", "pooled", "inconclusive",
             common | {"family": "ai_decision", "cutoff": e["cutoff"],
                       **{k: e[k] for k in ("sessions", "real_sessions", "days_spanned", "sessions_per_day", "by_month", "candidates", "candidates_per_session",
                                            "candidates_blocked", "blocked_share", "blocked_by_category", "decisions", "takes", "takes_per_week", "closed_ai_trades",
                                            "ai_take_intents", "projections")},
                       "pins": {k: p[k] for k in ("decision_files", "no_model_id_in_decision", "no_prompt_version_in_decision", "no_session_id_in_decision",
                                                  "session_json_model_id", "submitted_model_id", "missing_ids", "missing_first", "missing_last", "missing_input_keysets",
                                                  "missing_decision_keysets", "missing_harness", "missing_packet_version", "missing_takes", "missing_skips",
                                                  "missing_session_json_model", "missing_submitted_model", "missing_journal_session_start_model",
                                                  "present_input_keysets", "decided_neighbours", "sessions_without_decision_file")},
                       "reasons_read": 0, "outcomes_computed": 0},
             note=(f"AIREC D-AIREC-COUNT (sessions before {e['cutoff']}; counts only): {e['sessions']} sessions over {e['days_spanned']} days, "
                   f"{p['decision_files']} decision files, {e['candidates']:,} candidates ({e['blocked_share']:.1%} engine-blocked), {e['decisions']:,} decisions, "
                   f"{e['takes']} takes, {e['closed_ai_trades']} closed AI trades (H-AI1's 60: about 2029-10 at the closed rate, 2027-12 if every take closed). "
                   f"{p['no_model_id_in_decision']} of {p['decision_files']} decision documents carry no model_id: {p['missing_first']} .. {p['missing_last']}, "
                   f"all exactly {{decisions}}, {p['missing_skips']} skips / {p['missing_takes']} takes (December paper hold); session.json, submitted.json and the "
                   f"journal keep the pin for all of them; agent/decision.py refuses a mismatched model_id but accepts a missing one; {p['no_prompt_version_in_decision']} "
                   "carry no prompt_version (descriptive)"),
             data="data/research/airec/premise_e.json", registry=reg)
    v = C.load("v0cell.json")
    t = v["totals"]
    C.record("D-DESK-V0CELL", "pooled", "inconclusive",
             common | {"family": "DESKAUD", "snapshots": v["snapshots"], "totals": t, "share_equal_cell": v["share_equal_cell"],
                       "share_equal_both": v["share_equal_both"], "mismatches": v["mismatches"], "mismatches_resolved_at_xs_as_of": v["mismatches_resolved_at_xs_as_of"],
                       "t_lake_basis": v["t_lake_basis"], "mismatch_rows": v["mismatch_rows"][:50], "tape_mismatch_rows": v["tape_mismatch_rows"][:20], "llm_text_read": 0},
             note=(f"AIREC D-DESK-V0CELL: {t.get('printed', 0):,} printed v0 cells in {v['snapshots']} desk snapshots recomputed with desk.xs.regime_cells at the "
                   f"snapshot's lake cut: cell equal {t.get('equal_cell', 0):,} ({v['share_equal_cell']:.4f}), cell and bar_close equal {t.get('equal_both', 0):,}; "
                   f"no recompute {t.get('recompute_no_cell', 0)}; mismatches {v['mismatches']} ({v['mismatches_resolved_at_xs_as_of']} reproduced at xs.json as_of); "
                   f"tape.json cell differs from xs.json in {t.get('tape_differs', 0)} of {t.get('tape_pairs', 0)} pairs (descriptive)"),
             data="data/research/airec/v0cell.json", registry=reg)


if __name__ == "__main__":
    record(sys.argv[1], sys.argv[2], sys.argv[3])
