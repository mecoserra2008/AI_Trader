"""DCHK19 part 1 record step (bookkeeping): one pooled descriptive row per exact check through
ai_trader.research.hypotheses.record (origin's registry patched in memory; each written line captured), from
data/research/dchk19/*.json.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.dchk19.record [gap harcard rl1d opthist]
"""

from __future__ import annotations

import sys

from . import common as C

DATA = C.REPORT


def gap(reg: dict) -> dict:
    d = C.load("d_xsv3_gap.json")
    T = d["totals"]
    run = max(d["runs"]["xs_v3"], key=lambda r: r["slots"])
    days = {k: d["per_day"][k]["xs_v3"] for k in ("2026-12-20", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25")}
    big_gaps = [g for g in d["slot_gaps"] if g["min"] > 90]
    reading = {}
    for g in big_gaps:
        reading[g["reading"]] = reading.get(g["reading"], 0) + 1
    m = {"slots": d["slots"], "first": d["first"], "last": d["last"], "days": d["days"], "totals": T,
         "runs": {k: [{x: r[x] for x in ("first", "last", "slots", "hours", "asleep_share", "after_wake_60m")} for r in v] for k, v in d["runs"].items()},
         "v3_longest_run": run, "v3_days": days, "slot_gaps_gt90min": len(big_gaps), "slot_gap_readings": reading,
         "events": d["events"], "v3_cause": "live_nn's xs_v3 step 'not run (RuntimeError: xs_v3 code hash mismatch (train/serve skew guard): src/ai_trader/ml/hourly.py)' "
                                            "on every hourly run 2026-12-20T21 .. 2026-12-25T01 with exit code 0; data/journal/live_xs_v3 has no file for 12-21 .. 12-24"}
    note = (f"{d['slots']} desk slots ({d['first']} .. {d['last']}, {d['days']} days). Stale slots (line older than 2x cadence): xs v3 {T['xs_v3']['stale']}, "
            f"geometry {T['geometry']['stale']}, tape {T['tape']['stale']}, funding 0, xs v4 0 of {T['xs_v4']['fresh']} observed, feeds 0 of {T['feeds']['fresh']} "
            f"observed (feeds.json exists only since 2026-12-27 22:39). The xs v3 run {run['first'][:16]} .. {run['last'][:16]} is {run['slots']} consecutive slots "
            f"({run['hours']} h; 0 of 48 fresh on each of 12-21 .. 12-24), with no sleep, restart or slot gap inside: the producer (live_nn's v3 step) refused on its "
            "train/serve code-hash guard (src/ai_trader/ml/hourly.py) every hour from 12-20T21 to 12-25T01 while live_nn exited 0 and its main output stayed fresh, so no "
            "monitor saw it. The other stale slots (geometry 7, tape 3, v3 8) are the first slots after a wake (12-06 .. 12-18). "
            f"Slot gaps > 90 min: {len(big_gaps)} ({reading}). Descriptive.")
    return C.record("D-XSV3-GAP", m, note=note, data=f"data/research/dchk19/d_xsv3_gap.json; {DATA}", registry=reg)


def harcard(reg: dict) -> dict:
    d = C.load("d_harcard.json")
    sites = [f"{c['file']}:{c['line']}" for c in d["code_sites"] if c["file"].startswith(("src/ai_trader/tools", "src/ai_trader/agent", "src/ai_trader/execution", "scripts/market_report", "scripts/sigma_shadow"))]
    arm = d["arm_last_session"]["rows"]
    diffs = [abs(r["printed_har_day_pct"] - r["market_state_har_sigma_day_pct"]) for r in arm if r.get("market_state_har_sigma_day_pct") is not None]
    ex = d.get("desk_exposure", {})
    m = {"sessions": d["sessions"], "first_session": d["first_session"], "last_session": d["last_session"], "session_coin_prints": d["session_coin_prints"],
         "session_coin_nan": d["session_coin_nan"], "candidates_with_har_day": d["candidates_with_har_day"], "candidates_har_null": d["candidates_har_null"],
         "per_coin": d["per_coin"], "age_bins": d["age_bins"], "snapshot_hits": sum(v["hits"] for v in d["snapshots"]["per_day"].values()),
         "snapshot_slots": sum(v["slots"] for v in d["snapshots"]["per_day"].values()), "journal_market_card_calls": (d.get("journal_market_card") or {}).get("occurrences"),
         "code_sites": sites, "arm": {"session": d["arm_last_session"]["session"], "rows": arm, "max_abs_diff_pp": max(diffs) if diffs else None},
         "desk_exposure": {k: v["n"] for k, v in (ex.get("bins") or {}).items()}, "desk_exposure_slot": ex.get("slot")}
    bins = m["desk_exposure"]
    note = (f"Two print paths: the decision packet's 'HAR day' (R-VOL-20; agent.session._daily_har: complete 24-bar UTC days, 180-day fit, no fallback -> nan) in "
            f"cards.txt / PACKET.md / candidates har_day / intents sigma.daily_logHAR, and tools.market_state's har_sigma_day (31-day floor, 60-day short fit, else "
            f"har_unavailable) in state.market_card, the 4h zones' width and scripts/market_report.py; execution.gate keeps its own per-asset log-HAR. Since 2026-11-15: "
            f"{d['sessions']} sessions, {d['session_coin_prints']} coin prints, {d['session_coin_nan']} nan; {d['candidates_with_har_day']} candidates, "
            f"{d['candidates_har_null']} null; every printed coin has >= 998 days of lake history. Desk snapshots: 0 hits in {m['snapshot_slots']} slots; the journal has "
            f"no state.market_card call. Arm ({m['arm']['session']}): market_state's value equals the printed one within {m['arm']['max_abs_diff_pp']:.3f} pp on all 10 "
            f"coins. Desk xs universe at {m['desk_exposure_slot']}: {bins.get('>=181d (both available)')} of 60 tokens have >= 181 days of lake 1h bars, "
            f"{bins.get('31-60d (both unavailable)')} have 31-60 days (both paths unavailable), {bins.get('unknown')} have no Bybit 1h bars in the lake. Descriptive.")
    return C.record("D-HARCARD", m, note=note, data=f"data/research/dchk19/d_harcard.json; {DATA}", registry=reg)


def rl1d(reg: dict) -> dict:
    d = C.load("d_rl1d_census.json")
    inh = [t for t in d["texts"] if t["class"] == "inherits a daily-frame figure"]
    m = {"code_calls": [f"{c['file']}:{c['line']}" for c in d["code_calls"]], "rulelive_outputs": d["rulelive_outputs"],
         "results_rows": [{k: r[k] for k in ("line", "id", "segment", "programme", "uses_h1_d", "uses_h4_d")} for r in d["results_rows"]],
         "class_counts": d["class_counts"], "inheritors": [{k: t[k] for k in ("file", "line", "figures", "corrected")} for t in inh],
         "packet_hits_since_1229": d["packet_hits"], "packet_v2_daily_cell": "research/proposals/packet_v2 higher_cells labels '1d' at bar_hours 24 (not inherited)"}
    files = sorted({t["file"] for t in inh})
    note = (f"One code path builds RULELIVE's daily frame (rulelive.premise.part_labels -> frames.bybit_frame(sym, '1d') -> regimes.label(f, 4.0)); its only "
            f"output is premise_labels.json RULE8 h1_d / h4_d, recorded in one result row (D-RL-RULE-8, pooled). {len(inh)} text locations in {len(files)} files carry "
            f"the inherited daily figures (11-16 %, 0.159 / 0.113, 0.224 / 0.141, 0.136 / 0.080, 0.167 / 0.102): {', '.join(files)}. Corrected (DCHK18): 19-30 %, "
            "0.192 / 0.300, 0.264 / 0.336, 0.231 / 0.312, 0.292 / 0.391. No live packet since 2026-12-29 prints a daily-cell share; packet v2's daily cell "
            "(higher_cells) labels at bar_hours 24 and is not affected. No other src/scripts site labels a daily frame through a 4h fallback. Propose only; nothing edited.")
    return C.record("D-RL1D-CENSUS", m, note=note, data=f"data/research/dchk19/d_rl1d_census.json; {DATA}", registry=reg)


def opthist(reg: dict) -> dict:
    d = C.load("options_manifest.json")
    sh = C.load("options_manifest.sha256.json")
    A = {}
    for a, v in d["assets"].items():
        A[a] = {k: v[k] for k in ("folder", "files", "expected_range", "missing_months", "extra_months", "manifest_sha256", "manifest_months",
                                  "manifest_months_without_file", "manifest_incomplete", "total_rows", "total_trades", "total_bytes",
                                  "months_with_empty_days", "months_with_dups", "months_rows_outside", "hours_empty_total", "hours_expected_total",
                                  "longest_empty_run_h")}
        A[a]["rows_bytes_mismatch"] = [m for m, r in v["months"].items() if r["manifest"].get("rows") is not None and not all(r["manifest_match"].values())]
        A[a]["trades_rule_violations"] = [m for m, r in v["months"].items() if r.get("manifest_trades_le_ok") is False]
        A[a]["months_without_manifest_entry"] = [m for m, r in v["months"].items() if r["manifest"].get("rows") is None]
        A[a]["file_sha256"] = {m: r["sha256"] for m, r in v["months"].items()}
    B, E = A["BTC"], A["ETH"]
    m = {"assets": A, "manifest_output": "data/research/dchk19/options_manifest.json", "manifest_output_sha256": sh["options_manifest.json"]}
    note = (f"BTC: {B['files']} files 2020-01 .. 2026-11, none missing; {B['total_rows']:,} rows, {B['total_trades']:,} book trades, {B['total_bytes'] / 1e6:.1f} MB; "
            f"rows and bytes equal manifest.json in every one of its {B['manifest_months']} months; 2026-11 has no manifest entry and ends 2026-11-13 23:00 (17 empty days, "
            f"fetched 2026-11-14); outside it {B['hours_empty_total'] - 408} empty hours in 2020-01 .. 2026-10 (longest 3 h); no duplicate keys, no row outside its month. "
            f"ETH: {E['files']} files 2024-11 .. 2026-12, none missing; {E['total_rows']:,} rows; rows and bytes equal the manifest in its {E['manifest_months']} months; "
            "2024-11 starts 11-21 (20 empty days: the venue's retention edge at download) and 2026-12 (no manifest entry) ends 12-23 23:00; 4 other empty hours. "
            "Manifest 'trades' exceed the file's n + n_block in every month by the block trades of block-only hours (options_download.aggregate drops them; by design). "
            f"Manifest written read-only from the source files: data/research/dchk19/options_manifest.json (sha256 {sh['options_manifest.json'][:16]}). Descriptive.")
    return C.record("D-OPTHIST-MANIFEST", m, note=note, data=f"data/research/dchk19/options_manifest.json; {DATA}", registry=reg)


if __name__ == "__main__":
    reg = C.origin_registry()
    for st in sys.argv[1:] or ["gap", "harcard", "rl1d", "opthist"]:
        r = {"gap": gap, "harcard": harcard, "rl1d": rl1d, "opthist": opthist}[st](reg)
        C.log("recorded", r["id"], r["note"][:160])
