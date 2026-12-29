"""DCHK9 result rows (hypotheses.record, one `pooled` row per D-id, verdict `inconclusive` as the D-id placeholder, as
DCHK5 / DCHK6) and the diary entries. record() checks the id against the registry; the working-tree registry lags
origin, so this process reads origin's registry for that check (in memory; the file is not edited). The exact appended
lines are saved to data/research/dchk9/appended_*.txt so the results commit stages origin's blobs plus only these lines.

    .venv/Scripts/python.exe -m ai_trader.research.dchk9.record
"""

from __future__ import annotations

import json

import yaml

from ai_trader.research.dchk9 import common as C

# id -> (fix class or None, impact, note). Numbers come from data/research/dchk9/<id>.json (checked in the report).
NOTES: dict[str, tuple[str | None, str, str]] = {
    "D-LQ3-1": ("safe-to-fix-now", "display only (challenge card LQ3 line); LQ3 is not in score_points, so no H-CH3D-1 row is touched",
                "bug (display): all 1,087 LQ3 rows in the 103 card files print map_as_of 2026-12-09 15:00; age at the card 1.4-19.9 d (median 8.4 d), "
                "666 older than 7 d; 0 of 1,087 printed lines carry an age flag; no desk_start loop refreshes data/research/lq2 (site 11-29, site_lq3 12-09)"),
    "D-LQ-COV": ("needs-new-version", "tape card (display) and the challenge card's liquidation sums -> F_liq (H-CH3D-1); the D3 gate is unaffected",
                 "bug: the collector was down 21,936 of 74,394 minutes since 11-08 (29.5 %, 62 gaps >= 60 min, longest 56.6 h); tape.json 24 h windows "
                 "overlap a gap on 125 / 781 snapshots (16.0 %; covered share min 0.52, p10 0.71), 111 of the 673 snapshots with cluster_60m fired had "
                 "coverage < 0.9; challenge cards 124 / 1,356 (9.1 %) 24 h and 334 (24.6 %) 72 h windows overlap a gap; tape.py zero-fills and "
                 "challenge.py sums without a coverage field; the gate passes collector-alive minutes (premise wrong for the gate). Pilot hours "
                 "without any print 335 / 1,239, of which 33 had the collector alive"),
    "D-CH-FLIQ": ("needs-new-version", "H-CH3D-1 verdict rows (challenge3d.v1 -> v2, rows split by version)",
                  "bug: F_liq = 1 on 312 of 1,348 recorded H-CH3D-1 rows; 36 (11.5 %) with own_24h < USD 5,000 and 15 < USD 1,000 (e.g. TRX USD 20 vs 0); "
                  "a USD 5k floor changes 9 verdicts (0.67 % of rows: 7 at risk -> continuation intact, 2 reversal warning -> at risk). No card sat on a "
                  "symbol outside the stream or a 24 h window below 0.5 coverage (min 0.65), so a 'not covered' state changes 0 verdicts today; "
                  "52 F_liq points and 114 rows had coverage < 0.9. verdict_of reproduces all 1,348 rows; printed sums equal the deduplicated lake "
                  "recompute on 1,283 / 1,348"),
    "D-LIV-1": ("safe-to-fix-now", "H-GX-1..6, 11 (their recorder); bookkeeping and liveness tooling only",
                "bug: gx_rec parses as 'service' (pid only), has no loops.yaml entry, and its disk-stop line matches no pass / exit / WARN pattern; "
                "a replay of 30 h of disk-stop lines with the pid alive gives state OK. No disk stop has happened yet (1 start since 12-29)"),
    "D-LIV-2": ("safe-to-fix-now", "AUD-STL-AGE / AUD-STL-EST35 (30 qualifying January days); bookkeeping and liveness tooling only",
                "bug: stoptail_tape parses as 'bounded' (daily slot 04:40 UTC, until 2027-03-05); slot checks run only for 'scheduled' loops and there "
                "is no loops.yaml entry; a replay with three missed January days (last pass 01-17, checked 01-20 12:00) gives state OK"),
    "D-LIV-3": ("safe-to-fix-now", "ledger bookkeeping: H-FWDREP-TFPEG / CSPOT, AUD-STL-AGE / EST35, H-OPTMS-6, H-REP-PEGF, H-REP-AS1F, H-LIFE-1L, "
                "H-L2-XVD, H-GX-1..6, 11, 9 weekend MM reads",
                "gap: 15 of 57 desk loops (26 %) have no loops.yaml entry; 11 of them are live; 12 are named by ledger reads (loop field: fwdrep_x, "
                "stoptail_tape, xg_rec, xt_bybit; text only, loop null: allperp, annfeed, gx_rec, optms_f6, repl2b_pegf, repl_as1f, wkmmq_rec, xt_ctrader)"),
    "D-LIV-4": ("safe-to-fix-now", "9 weekend MM reads (H-WKMM-18, H-WKMMQ-10 / 11, H-WKMMR-F / F0, H-WKMMX-19 / 20, H-MMATTR-F1, H-WKMMT-F)",
                "bug: wkmmq_rec parses as 'restart' (the slot regex misses `(now/86400 + d)`), '### arm <ts>' matches no pass pattern, no loops.yaml "
                "entry; a replay of a missed Friday (last arm 01-01, checked Sunday 01-10) gives state OK with no RED or AMBER. A cadence override "
                "alone would not help: check_loop runs slot checks only for kind 'scheduled'"),
    "D-DISK-1": ("user-decision", "deribit_rec (H-OPTMS-6, TCAL-3, AUD-SVIX-INPUT, H-SVIX-F1), gx_rec (H-GX-*), stoptail_tape (AUD-STL-*); "
                 "repl2b_pegf / repl_as1f / fwdrep_x have no free-disk guard",
                 "gap: free 32.67 GB now (73.75 on 12-25; one-off steps -19.4 GB on 12-29 10-11 h and -6.2 GB 05-06 h, +20.9 GB of deletions 12-25/26). "
                 "Registered rate 4.97 GB/day (slope ex steps, last 4 d) -> every floor on 2027-01-01; writer sum 1.53 GB/day -> gx stop and "
                 "deribit / stoptail 01-06; desk writers only 0.98 GB/day (not registered) -> 01-10 / 01-11. Lake 20.9 GB vs budget 50, so the prune "
                 "never runs before ~02-19; all 100 flow_3s day directories in data/archive (23.9 GB) are still in the lake: 17.87 GB duplicated "
                 "(pruning them moves the floor to 01-17 / 01-18 at the writer sum, 01-27 / 01-28 desk only, 01-04 at the registered rate)"),
    "D-GX-1": ("user-decision", "H-GX-1..6, 11 (n >= 40 option days by 2027-02-15)",
               "gap: 6 option days qualify under the registered rule (5 non-Sunday + 1 Sunday) of 15 partitions; rate 0.385 per running day. "
               "Reachable non-Sunday days by 02-14: 5.8 (disk stop 01-01), 7.3 (01-06), 20.4 with no disk stop; 28.5 also fixing the 08:00 "
               "settlement stall (the poll loop pauses 51-1,787 s after 08:00 on all 12 recorded days, median 212 s; 12-11 and 12-14 fail on the "
               "08:05 entry quote only); 45 only with full uptime and no disk stop"),
    "D-GX-2": (None, "none", "match: atx-gx removes STOP_gx at start (lib.rs:814) before its first stop test (:872) and at exit (:1046); "
               "stop below 20.99 GB, restart above 22.02 GB (1.02 GB hysteresis); no stale flag now, no disk stop yet"),
    "D-OPT-1": ("user-decision", "H-OPTMS-6 (45 valid days from 12-30), TCAL-3 (~30 days by ~01-25), AUD-SVIX-INPUT",
                "gap: retention 60 d and floor 20 GB confirmed (no overrides); recorder days 12-25..12-29 (5, all datasets); f6 cache empty and "
                "correctly so (START 12-30, no due day); no write-disabled lines. At the disk path deribit_rec stops 01-01 / 01-06 / 01-11 "
                "(registered / writer sum / desk only): 7 / 12 / 17 recorder days by 01-25, and 2 / 7 / 12 of H-OPTMS-6's 45 days"),
    "D-GOV-2": ("needs-new-version", "every lake job under the governor (tool version: lake.py); spreadmm_fwd history; no registered metric",
                "bug: lake.py sets DuckDB memory_limit 2GB / threads 4 from settings.yaml on every Lake; governor passes no memory figure (only the slot "
                "name and thread env vars). Cap hits with rc != 0: lake jobs 76 / 1,554 ends (4.9 %; 74 of them in the 1,490 lake ends with cap < 2,048 MB), "
                "non-lake 410 / 8,036 (5.1 %) by the static rule; logs hold 58 DuckDB 'Allocation failure' tracebacks, all spreadmm_fwd through "
                "storage/lake.py (static rule missed it: transitive import); spreadmm_fwd at 900 MB: 163 cap hits with failure, at 1,500 MB: 3 of 247"),
    "D-GOV-4": ("safe-to-fix-now", "governor log completeness only",
                "mismatch: 10,130 starts vs 10,058 ends, 0 errors; 72 starts unmatched, 68 older than 6 h (0.67 % of starts), 46 names: 44 ad-hoc "
                "agent jobs (nnx 9, tcal 4, ...) plus the desk's biases (no timeout wrapper) and spreadmm_fwd (no longer in desk_start.sh) once each; none of the 29 "
                "timeout-wrapped desk loops lost an end, so the premise (killed by `timeout`) is mostly wrong: agents' own time limits, restarts "
                "and sleep kill the governor"),
    "D-SENT-3": ("user-decision", "sentiment card label only (no decision weight; H-SENT1 proposed)",
                 "mismatch (label): 781 / 781 archived sentiment.json say 'reddit (official OAuth API) + RSS headlines' while reddit status is "
                 "'pending keys', reddit_items_known 0 and all three REDDIT_* keys 'missing' in every snapshot"),
}


def origin_registry() -> dict:
    return yaml.load(C.origin_text("research/hypotheses.yaml"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))["hypotheses"]


def summary(cid: str, r: dict) -> tuple[dict, str]:
    cls, impact, note = NOTES[cid]
    m = {"registered": C.REG, "tier3a_eligible": False, "tier3a": False, "run": True, "result": r.get("result"), "bug": bool(r.get("bug")),
         "premise": r.get("premise"), "fix_class": cls, "impact": impact}
    for k in ("rate", "rate_cards_24h", "rate_uncovered_rows", "rate_lake", "rate_nonlake", "gap_share", "free_now_gb",
              "slope_gb_per_day_last4d_ex_steps", "writer_sum_gb_per_day", "floor_dates_slope", "floor_dates_writer_sum",
              "qualifying_non_sunday", "reachable_if_no_disk_stop", "F_liq_1", "F_liq_1_own_lt_5k", "verdict_changes_floor_5k"):
        if r.get(k) is not None:
            m[k] = r[k]
    if cid == "D-DISK-1":
        m["floor_dates_desk_only"] = r["sensitivity_desk_only"]["floor_dates"]
        m["lake_flow_3s_duplicated_in_archive_gb"] = r["bytes_in_lake_duplicated_gb"]
    return m, note


def main() -> None:
    from ai_trader.research import hypotheses as H

    reg = origin_registry()
    H.registry = lambda: reg
    rows = []
    for cid in NOTES:
        r = C.load_out(cid)
        m, note = summary(cid, r)
        rows.append(H.record(cid, "pooled", "inconclusive", m, note=note, data=f"data/research/dchk9/{cid}.json"))
    lines = "".join(json.dumps(x, default=float) + "\n" for x in rows)
    (C.OUT / "appended_hypotheses_results.txt").write_text(lines, encoding="utf-8", newline="\n")
    print(f"recorded {len(rows)} rows")


def _md(row: dict) -> str:
    """The exact markdown diary.entry appends for this row, for the origin-blob commit."""
    from datetime import datetime

    ts = datetime.fromisoformat(row["ts"])
    meta = " · ".join(x for x in (", ".join(row["tags"]), ", ".join(row["hypotheses"])) if x)
    s = f"## {ts:%H:%M} UTC [{row['kind']}] {row['title']}\n" + (f"_{meta}_\n" if meta else "") + f"\n{row['body'].strip()}\n"
    s += "".join(f"\n- {link}" for link in row["links"])
    return s + "\n\n"


def diary_entries(entries: list[tuple[str, str, str, list[str], list[str]]]) -> None:
    from ai_trader.research import diary

    md, ix = "", ""
    for kind, title, body, tags, hyps in entries:
        row = diary.entry(kind, title, body, tags=tags, hypotheses=hyps)
        md += _md(row)
        ix += json.dumps(row) + "\n"
    (C.OUT / "appended_diary_md.txt").write_text(md, encoding="utf-8", newline="\n")
    (C.OUT / "appended_diary_index.txt").write_text(ix, encoding="utf-8", newline="\n")
    print(f"diary: {len(entries)} entries")


if __name__ == "__main__":
    main()
