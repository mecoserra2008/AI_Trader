"""DCHK5 result rows (hypotheses.record, one `pooled` row per D-id, verdict `inconclusive` as the D-id placeholder, as
D-CELL-1 / D-XS-1) and the diary entry. The exact bytes appended to the shared files are saved to
data/research/dchk5/appended_<name>.txt so the results commit stages origin's blobs plus only these lines (AC-1).

    .venv/Scripts/python.exe scripts/ops/governor.py lock results -- .venv/Scripts/python.exe -m ai_trader.research.dchk5.record
"""

from __future__ import annotations

from pathlib import Path

from ai_trader.research import diary
from ai_trader.research.dchk5 import common as C
from ai_trader.research.hypotheses import record

IDS = ["D-CH-1", "D-PKT-1", "D-SECT-1", "D-SECT-2", "D-SECT-3", "D-SECT-4", "D-FEE-2", "D-PB-1", "D-FEE-1", "D-PKT-2", "D-PKT-3", "D-PKT-4",
       "D-PKT-5", "D-PNR-1", "D-INST-1", "D-D3-1", "D-CAL-1", "D-CAL-2", "D-CAL-3", "D-LIVE-1", "D-LIVE-2", "D-UNI-1", "D-PEG-1", "D-KILL-1",
       "D-SIG-2", "D-FLD-1"]


def summary(cid: str, r: dict) -> tuple[dict, str]:
    """Compact metrics (counts only) and the one-line note for the result row."""
    m = {"registered": C.REG, "tier3a_eligible": False, "tier3a": False, "run": True, "result": r["result"], "bug": bool(r.get("bug"))}
    g = r.get
    if cid == "D-CH-1":
        m.update({k: g(k) for k in ("cards_with_funding", "cards_rebuilt", "step0_rebuilt200_equals_printed", "printed_window_days_min_med_max",
                                    "printed_window_lt_80d", "full_window_ge_85d", "share_short_where_85d_existed", "P_funding_flips",
                                    "flips_by_direction", "core_verdict_changes", "core_changes_by_pair", "full_verdict_changes", "mixed_interval_72h_cards",
                                    "forward_rows", "forward_rows_P_funding_flips", "forward_rows_core_changes", "forward_rows_verdict_changes",
                                    "forward_rows_into_reversal_warning")})
        n = (f"bug: every card's funding pct uses one 200-print page (window {g('printed_window_days_min_med_max')} d, 1344 / 1344 < 80 d while >= 85 d existed); "
             f"90-day rebuild flips P_funding on {g('P_funding_flips')} cards, CORE verdict on {g('core_verdict_changes')}, full verdict on {g('full_verdict_changes')}")
    elif cid == "D-PKT-1":
        m.update({k: g(k) for k in ("risk_yaml_max_positions_per_cluster", "packets_after_cap3", "packets_after_cap3_with_sentence", "decisions_in_those_sessions",
                                    "takes", "reasons_citing_one_position", "reasons_citing_family_cap", "candidates_in_those_sessions", "candidates_unblocked",
                                    "candidates_blocked_at_engine_cap")})
        n = (f"bug: {g('packets_after_cap3_with_sentence')} / {g('packets_after_cap3')} packets since the cap went to 3 (12-27 06:40) still say 'one trend position'; "
             f"no LLM reason cites it (145 skips, all cite the engine cap)")
    elif cid == "D-SECT-1":
        m.update({k: g(k) for k in ("alarm_true", "sectors_yaml_BTCUSDT", "overrides_BTCUSDT", "effective_BTCUSDT", "journaled_risk_decisions", "journaled_btc_decisions",
                                    "btc_rows_with_clusters", "btc_rows_with_clusters_equal_reimpl", "btc_with_sector_meme", "btc_cluster_sets",
                                    "override_journal_hits", "override_journal_applied")})
        n = ("GATEAUD's alarm is false for the live engine: overrides win (atx live.rs:976-990), effective BTCUSDT -> btc; 12 / 12 journaled BTC decisions "
             "with clusters carry [sector:btc, btc_beta], 0 carry sector:meme; 25 / 25 override hits applied")
    elif cid == "D-SECT-2":
        m.update({k: g(k) for k in ("crypto_token_rows", "snapshots", "rows_printed_ne_effective", "share_of_all_crypto_rows", "share_of_labelled_rows",
                                    "symbols_affected", "snapshots_affected", "by_cause")})
        n = (f"bug (label): the printed sector ignores overrides on {g('rows_printed_ne_effective')} / {g('crypto_token_rows')} crypto rows "
             f"({100 * g('share_of_all_crypto_rows'):.1f} %), {g('symbols_affected')} symbols, every snapshot")
    elif cid == "D-SECT-3":
        m.update({k: g(k) for k in ("printed_crypto_symbols", "unmapped_symbols", "unmapped_rows", "unmapped_row_share", "journaled_live_decisions_on_unmapped")})
        n = f"coverage gap: {g('unmapped_symbols')} of {g('printed_crypto_symbols')} printed crypto symbols have no sector ({100 * g('unmapped_row_share'):.1f} % of rows)"
    elif cid == "D-SECT-4":
        m.update({k: g(k) for k in ("symbols", "labels_differ")})
        n = "label only: LINK is 'defi' in agent/session.py CLUSTER vs 'oracle' live; no rule reads the session cluster (logged in candidates / intents only)"
    elif cid == "D-FEE-2":
        m.update({k: g(k) for k in ("newest_symbols", "newest_by_symbol_type", "class_differs_newest", "class_differs_ever", "exec_fills_total", "exec_fills_on_affected",
                                    "paper_intents_on_affected", "round_trip_under_cost_bp_limit_entry", "round_trip_under_cost_bp_market_entry", "latent")})
        n = (f"bug (latent): paper / replay class innovation perps as TradFi ({g('class_differs_newest')} in the newest snapshot, {g('class_differs_ever')} ever), "
             f"live as crypto; 0 recorded paper / replay fills affected; under-cost {g('round_trip_under_cost_bp_limit_entry')} bp per limit round trip")
    elif cid == "D-PB-1":
        m.update({k: g(k) for k in ("at_exec_fund_mentions", "paper_trades", "paper_open_marked", "stream_closed", "stream_by_sleeve", "stream_net_r_has_funding")})
        st = g("stream_closed") or {}
        n = (f"bug (omission): at-exec paper.rs and trend_sleeves.net_r book no funding; stream closed trades {st.get('n')}: mean funding "
             f"{st.get('mean', float('nan')):+.4f} R per trade")
    elif cid == "D-FEE-1":
        m.update({k: g(k) for k in ("mainnet_fills_with_fee", "raw_fill_lines_with_fee", "fills_gap_gt_0p1bp", "above_yaml", "below_yaml", "by_class_maker", "symbols")})
        n = (f"no mismatch: {g('mainnet_fills_with_fee')} unique mainnet fills (crypto and TradFi, maker and taker) equal fees.yaml to 0.1 bp; "
             f"the live fill journal repeats them {g('raw_fill_lines_with_fee')} times")
    elif cid == "D-PKT-2":
        m.update({k: g(k) for k in ("settings_sessions_utc", "harness_SLOT_HOURS", "recorded_slot_hours", "a_slots_differ", "settings_prompt_version",
                                    "pairs_per_prompt_version", "b_prompt_version_spans_pairs")})
        n = "label: settings.yaml lists 3 session times, the harness runs 6; prompt_version v0.1 spans 6 (packet, harness) pairs"
    elif cid == "D-PKT-3":
        m.update({k: g(k) for k in ("sessions", "candidates", "null_signal_close", "candidates_signal_close_ne_slot", "sessions_affected")})
        n = "no mismatch: every candidate's signal_close equals the session slot"
    elif cid == "D-PKT-4":
        m.update({k: g(k) for k in ("candidates_4h", "matched", "no_shadow_line", "shadow_robust_bc_null", "differ_gt_1e-9", "ratio_min_max")})
        n = f"no mismatch: sigma_per_bar equals sigma_shadow robust_bc 4h on {g('matched')} / {g('matched')} matched candidate-bars"
    elif cid == "D-PKT-5":
        m.update({k: g(k) for k in ("theta_text", "THETA", "ic_text", "ws16_ic_zoo_ew", "ws16_ic_tsmom_30d")})
        n = "no mismatch: THETA 0.30 and zoo_ew IC 0.028 ~ 0.03 (tsmom_30d 0.056, reported)"
    elif cid == "D-PNR-1":
        m.update({k: g(k) for k in ("PRIOR_NET_R", "risk_yaml_min_net_expected_r", "risk_yaml_live_min_net_expected_r", "margin_R", "journaled_trend_decisions",
                                    "journaled_at_0p10", "at_0p10_rejected_for_ev", "at_0p10_decisions", "at_0p10_rejection_reasons")})
        n = "no mismatch, fragility: spec A sends exactly 0.10 R against an inclusive 0.10 gate (margin 0); 14 journaled intents at 0.10, none rejected for EV"
    elif cid == "D-INST-1":
        m.update({"snapshots": g("snapshots"), "rule_changes": len(g("rule_changes") or []), "snapshot_gaps_gt_36h": g("snapshot_gaps_gt_36h")})
        n = "no mismatch: no tick / step / min-notional change on universe L across 50 snapshots (two snapshot gaps > 36 h)"
    elif cid == "D-D3-1":
        m.update({k: g(k) for k in ("pool_minutes", "counts", "elevated_share", "failsafe_only_share_of_minutes", "failsafe_only_share_of_elevated",
                                    "model_share_of_minutes", "journaled_jump_elevated", "journaled_jump_elevated_flow_stale")})
        n = (f"descriptive: fail-safe-only elevated on {100 * (g('failsafe_only_share_of_minutes') or 0):.1f} % of pool minutes "
             f"({100 * (g('failsafe_only_share_of_elevated') or 0):.1f} % of elevated minutes)")
    elif cid == "D-CAL-1":
        m.update({k: g(k) for k in ("rows_by_kind", "last_scheduled", "coverage_short", "h2_releases", "h2_with_bar", "spike_ratio_median", "deviation")})
        m["off_et_time"], m["known_not_before_scheduled"] = len(g("off_et_time") or []), len(g("known_not_before_scheduled") or [])
        m["soft_flags"] = len(g("soft_flags_ratio_lt_2") or [])
        m["soft_flag_review"] = "NFP 2026-12-04: 1h ratio 0.97, but flow_1m BTCUSDT 13:30 UTC volume 2,000 vs median 81 (12:30-13:29): released on time"
        n = "mismatch (coverage only): every time is DST-correct and known in advance; FOMC rows end 2027-11-17 (registered bar 2027-12-01); all 16 H2 releases spike"
    elif cid == "D-CAL-2":
        m.update({k: g(k) for k in ("closures", "weekday_closures", "closure_days_with_no_weekend_hour", "nyse_open_hours_flagged_on_closures",
                                    "tradfi_candidates_on_closures", "tradfi_takes_on_closures")})
        m["live_tradfi_decisions_on_closures"] = len(g("live_tradfi_decisions_on_closures") or [])
        n = "gap: 21 NYSE closures (2025-26) are open days for calendar.py (15 with no weekend hour, NYSE flagged open); no TradFi candidate or live decision fell on them"
    elif cid == "D-CAL-3":
        m.update({k: g(k) for k in ("events_printed", "violations", "by_rule", "omissions")})
        n = f"bug: {g('violations')} printed catalyst times in 2026-12 .. 2027-01 contradict the holiday rules (Christmas / New Year Fridays, Dec 24 early close, MLK week)"
    elif cid == "D-LIVE-1":
        m.update({k: g(k) for k in ("reads", "running_uncovered", "running_uncovered_by_feed", "other_status_uncovered", "other_status_uncovered_by_status")})
        n = "gap: 9 running reads (feed weekend_mm_runner) have no loops.yaml output; 49 stalled / blocked / not-started reads have feed none"
    elif cid == "D-LIVE-2":
        m.update({k: g(k) for k in ("episodes_n", "episodes_by_loop", "named_episode_outputs_declared")})
        n = "descriptive: 13 backdated episodes in declared jsonl outputs; the rule fires 1.5 h after the first missed hourly output; GX / live_claude outputs are undeclared"
    elif cid == "D-UNI-1":
        m.update({"copies": g("copies")})
        n = "no mismatch: the four universe L copies are identical in set and order"
    elif cid == "D-PEG-1":
        m.update({k: g(k) for k in ("pooled_equal_weight_fill", "pooled_p_alert", "coins_with_fill_ge_0p70_and_p_alert_n20_gt_5pct", "min_fill_coin", "design_flaw")})
        n = ("design (as registered): a per-coin alert would fire 34 % of the time on TRX (fill 0.71); the live alert is pooled per sleeve "
             "(pooled fill 0.97, P(alert) ~ 1e-6), so it never fires falsely but cannot see a slow coin")
    elif cid == "D-KILL-1":
        m.update({"sleeves": {k: {kk: v.get(kk) for kk in ("n_hist_trades", "hist_mean", "hist_sd", "normal", "bootstrap")} for k, v in (g("sleeves") or {}).items()}})
        a = (g("sleeves") or {}).get("trend_zoo_ew", {})
        n = (f"descriptive: spec A historical sd {a.get('hist_sd', float('nan')):.2f} R; P(kill | +0.10) "
             f"{(a.get('bootstrap') or {}).get('P_kill_given_+0.10', float('nan')):.3f}, P(no kill | -0.10) {1 - (a.get('bootstrap') or {}).get('P_kill_given_-0.10', float('nan')):.3f} (bootstrap)")
    elif cid == "D-SIG-2":
        m.update({k: g(k) for k in ("lines_by_h", "null_lines_by_h", "late_lines_by_h", "first_line_per_bar", "first_line_null_or_late_share")})
        n = (f"descriptive: first robust_bc line per bar null or late on {100 * g('first_line_null_or_late_share')['4h']:.1f} % of 4h bars "
             f"({100 * g('first_line_null_or_late_share')['1h']:.1f} % 1h), concentrated 11-27 .. 12-08")
    elif cid == "D-FLD-1":
        m.update({k: g(k) for k in ("snapshots_with_field", "age_gt_70min", "gap_gt_0p5pct", "both", "share_gap_gt_0p5", "age_min_q50_q90_max", "abs_ln_gap_pct_q50_q90_max")})
        n = (f"bug (label): touch prices anchor on a line {g('age_min_q50_q90_max')[0]:.0f} min old (median); anchor off the snapshot price by > 0.5 % on "
             f"{g('gap_gt_0p5pct')} / {g('snapshots_with_field')} snapshots, line > 70 min old on {g('age_gt_70min')}")
    else:
        n = r["result"]
    return m, n


def main() -> None:
    root = C.ROOT
    res_p = root / "research" / "hypotheses_results.jsonl"
    b0 = res_p.stat().st_size
    for cid in IDS:
        r = C.load(cid)
        m, n = summary(cid, r)
        record(cid, "pooled", "inconclusive", m, note=n, data=f"data/research/dchk5/{cid}.json")
    _save_tail(res_p, b0, "results")


def _save_tail(p: Path, b0: int, name: str) -> None:
    raw = p.read_bytes()[b0:].replace(b"\r\n", b"\n")
    (C.OUT / f"appended_{name}.txt").write_bytes(raw)


def diary_entry(title: str, body: str, kind: str = "result") -> None:
    root = C.ROOT
    from datetime import UTC, datetime

    md = root / "research" / "diary" / f"{datetime.now(UTC):%Y-%m-%d}.md"
    ix = root / "research" / "diary" / "index.jsonl"
    b_md, b_ix = (md.stat().st_size if md.exists() else 0), ix.stat().st_size
    diary.entry(kind, title, body, tags=["DCHK5", "DESKAUD", "consistency"], hypotheses=["D-CH-1", "D-PKT-1", "D-SECT-1", "D-PB-1"],
                links=["research/reports/dchk5_2026-12-29.md"])
    _save_tail(md, b_md, "diary_md")
    _save_tail(ix, b_ix, "diary_index")


if __name__ == "__main__":
    main()
