"""DCHK6 result rows (hypotheses.record, one `pooled` row per D-id, verdict `inconclusive` as the D-id placeholder, as DCHK5)
and the diary entry. record() checks the id against the registry; the working-tree registry can lag origin, so this
process reads origin's registry for that check (an input, not a change). The exact appended lines are saved to
data/research/dchk6/appended_<name>.txt so the results commit stages origin's blobs plus only these lines (AC-1).

    .venv/Scripts/python.exe -m ai_trader.research.dchk6.record
"""

from __future__ import annotations

import json

from ai_trader.research.dchk6 import common as C

# id -> (class of fix or None, impact text, note). The numbers come from data/research/dchk6/<id>.json (checked in the report).
NOTES: dict[str, tuple[str | None, str, str]] = {
    "D-EXE-1": ("needs-new-version", "H-STOP1 (stops measured from the fill), H-WS16-15 book R, R-EXE-2",
                "bug: paper entries are sized on the last 1h close at as_of and fill at the next 1h open (+-1.3 bp); drift on 6 paper entries +33/+68/+29/+5/-51/-10 bp "
                "(median |drift| 31 bp); 2 / 6 stops sat beyond 4 sigma at the fill (BTC 4.48, 4.17); over 2,373 recorded candidates the stop at the next open "
                "exceeds the session cap on 1,033 (43.5 %), beyond 4.0 on 942; median |decision-to-next-open drift| 35 bp"),
    "D-EXE-2": ("user-decision", "H-AI1 / H-AI2 (AI arm and n_ai)",
                "bug: scorecard 'ai' = submitted ids; 2 of 8 AI ids (S20261226-1610 tsm-ETHU, tsm-XRPU) were rejected at max_positions_per_cluster and retaken "
                "and accepted at S20261227-0809, so 8 AI rows for 6 accepted trades; both phantom rows still open, so closed_ai (3) and H-AI1 / H-AI2 numbers are unchanged today"),
    "D-EXE-3": ("user-decision", "live (mainnet) time stops; H-LT1 plan exits",
                "bug: 'time_stop' not in EVENT_TYPES; 35,740 watchdog exits on that journal error after 35,735 logged firings (rate 1.0), 35,731 of them on one id "
                "(SOL 12101211208bcf, 12-13 12:12 .. 12-19 09:25, crash loop: state said active, venue flat, close() errors before saving state); DOGE (due 1 min later) "
                "never reached; no position was held past a time stop because of it (TSLA 3.05 h late was laptop standby). Source fix 6be2cca is correct (position_update, "
                "no `?`); NOT deployed (user). Residual: a close that keeps failing is retried and journaled every 60 s"),
    "D-EXE-4": ("user-decision", "H-LT1, H-LT2(c) exit attribution; manual-action log rule",
                "gap: 10 of 12 closed live trades exited by CreateByClosing with no bot close order and no manual_action row (83 %); the diary attributes them to the user's "
                "app closes (11-15 x2, 12-03 x2, 12-04 x2, 12-11 x2 confirmed; 12-09 x2 'closed outside the desk'); 2 exits were exchange StopLoss"),
    "D-EXE-5": ("safe-to-fix-now", "journal size; live_scorecard unaffected (cards identical with exec-id dedupe)",
                "bug: reconcile journals 'closed' + exit fills regardless of write and read-only status never saves state; 72,128 duplicate 'closed' lines of 72,140 "
                "(12 trades), 108,143 duplicate fill lines of 108,172 (29 exec ids). 71,974 (99.8 %) of the closed lines are from 12-13..12-19 and track the watchdog crash "
                "loop's close() -> reconcile path (2 lines per restart for SOL + DOGE), not 'atx live status'; the read-only status path explains ~150 lines"),
    "D-EXE-6": (None, "none observed", "match by the registered rule: the scorecard has no gap rule, but 0 of 1,144 scorecard stops opened through the stop on lake 1h bars (latent only)"),
    "D-EXE-7": ("user-decision", "H-AI1 / H-AI2 absolute R",
                "mismatch: all 6 accepted AI trades enter in the scorecard at the session price ~50 min before the paper fill (49.5-51.7 min); on 3 closed pairs scorecard R "
                "exceeds paper r_multiple by +0.09 to +0.18 R (entry price + cost denominator)"),
    "D-EXE-8": ("safe-to-fix-now", "H-AI1 / H-AI2 RULE arm (label)",
                "mismatch (label): 440 of 2,396 candidates (18.4 %) in 54 sessions carry an AI-book-dependent block (engine cap 416, symbol in book 90); 267 have no other block"),
    "D-EXE-9": ("needs-new-version", "paper book, RULE arm",
                "mismatch (latent): trend_sleeves.reentry_block (:251) and bookv1_sleeve.reentry_block (:87) filter on the same strategy only; 0 cross-sleeve spec A re-entries "
                "observed (0 spec A paper stops so far)"),
    "D-EXE-10": ("needs-new-version", "H-WS16-15 / 16 / 17 stream",
                 "mismatch: stream walk uses STOP_K 4.0 (:314, :480) while the book uses stop_k(cap) = min(4, 0.99 cap) = 3.88-3.96 on 191 / 191 sessions; stream stops are "
                 "1.8 % wider at the median"),
    "D-EXE-11": ("needs-new-version", "H-LT1 r_net",
                 "mismatch: r_net uses planned risk for the decided qty; 1 of 12 closed live trades was partial (AVAX 3.9 / 4.0): r_net 0.685 vs 0.702 filled basis; mean |diff| 0.0015 R"),
    "D-EXE-12": ("user-decision", "daily loss budget label (hard limit)",
                 "mismatch (label): 1 of 2 live stop exits lost more than max_loss_usd (TSLA 1.647 vs 1.403 USD, -1.35 R); the 2 USD cap held"),
    "D-EXE-13": ("user-decision", "H-AI1 / H-AI2 absolute R vs PRIOR_NET_R and the stream",
                 "mismatch: scorecard R divides by |entry - stop| only; cost_r median 0.017 (trend 0.017-0.019, shock 0.10) over 2,396 candidates"),
    "D-EXE-14": (None, "none", "match by the registered rule: 16 of 191 sessions (8.4 %) post outside [0, 15) min after the slot; median 9.2 min, so the stream's 15-min peg "
                 "window covers only the first ~6 min of real resting time; paper fills at the next hour"),
    "D-EXE-15": ("needs-new-version", "H-AI1 (latent)", "mismatch (latent): the AI arm ignores Claude's close decisions; 0 close decisions so far"),
    "D-EXE-16": ("safe-to-fix-now", "journal-based paper counts",
                 "bug: paper fills journaled by Rust exec-intents and again by Python prepare; 44 rows for 35 unique fills (9 duplicates, 26 %)"),
    "D-EXE-17": ("safe-to-fix-now", "limit audits (doc)", "mismatch (definition): paper counts accepted orders at submit (incl. later cancels), live counts entries_today (attempts); documented, no audit changed"),
    "D-EXE-18": ("user-decision", "H-LT2(a) fill rate", "mismatch: 1 of 15 live entries ended by chase_limit (an engine refusal) and sits in the fill-rate denominator (6.7 %)"),
    "D-EXE-19": (None, "none", "match: taker 5.5 / maker 2.0 / slippage 2.0 equal in risk.yaml and fees.yaml crypto; Python has no tradfi class (latent)"),
    "D-EXE-20": ("safe-to-fix-now", "doc only", "mismatch (doc): PaperBroker has no non-test caller (3 test uses after paper.rs:618); lib.rs:4 and execution/__init__.py:6 say it runs the baselines"),
    "D-EXE-21": ("needs-new-version", "packet (positions block)", "mismatch: positions.json unrealised_r is gross; on the 3 open paper positions it exceeds the net value by 0.017 R each"),
    "D-EXE-22": ("needs-new-version", "H-STOP1 (latent)", "mismatch (latent): jsonl appends precede state.json; 0 duplicate fills / trades observed"),
    "D-EXE-23": (None, "none", "descriptive: 2 of 33 accepted live risk decisions used the minimum lot (6 %); risk_to_stop 0.78 / 1.27 / 1.30 USD (min / median / max)"),
    "D-MR-1": ("needs-new-version", "v2.1 bands (LATEST.md, livedash, H-DCAL-2); not the packet",
               "bug: v2.1 1h 90 % band wider than the 95 % band on 8 of 806 forecast bars (1.0 %: 11-20 T03-T04, 12-11 T16-T21); 24h 0; v1 0 of 807 on both horizons"),
    "D-MR-2": ("safe-to-fix-now", "naive score readers; H-DCAL-2 dedupes",
               "bug (process): v1 168 duplicated ids (+261 lines of 1,068), v2 131 (+153 of 959), mostly 12-10..12-17; scores +660 / +488 rows; 168 / 130 groups have identical bands"),
    "D-MR-3": ("needs-new-version", "H-DCAL-4 (pins biases.result_items; sample from 2027-01-01)",
               "bug: 152 (id, segment) keys repeat (292 extra rows of 4,229); result_items gives 1,720 items vs 1,052 one-per-key (668 extra, 39 %); H-STRESS0's 46 pooled rows "
               "reach each of 14 rules: n_eff 16.5-47.9 and P(claim) 0.997-1.000 vs a median n_eff 1.7 elsewhere"),
    "D-MR-4": ("needs-new-version", "bias ledger hypothesis targets (H-SP4 now)",
               "bug: area_of returns '' for 230 of 349 cited ids (single-dash), 37 of them in fast areas (MS, SP, EXE, FLD, MM, ...); only hypothesis targets use it: 1 target "
               "affected now (H-SP4: 180 / 60 d instead of 60 / 30); rule half-lives come from the R- id and are right. area_of is not in H-DCAL-4's pins"),
    "D-MR-5": (None, "none observed", "match by the registered rule: the window starts at t0 = signal close (8.75-129 min before as_of), but 0 of 48 vetoes more than 15 min late "
               "had their stop hit in a bar closed before as_of (1h bars cannot split the first bar)"),
    "D-MR-6": ("safe-to-fix-now", "audit targeting; config comment",
               "mismatch (premise / doc): the packet prints v1 (decision.py:269, :596 live_line(paths.live_nn); 'nn-...' ACI80 in PACKET.md) while H-DCAL-2 audits v2.1; "
               "live_nn_v2.yaml says alpha_t < 0 makes the interval infinite but OnlineACI.Q returns the largest score (nn.py:301-302)"),
    "D-MR-7": (None, "none", "match: every 10th live_nn line (v1 107, v2 96) replayed at its as_of from today's lake with live.nn's own builders: inputs_hash equal on 203 / 203, no revised input"),
    "D-MR-8": (None, "none", "match: an implementation written from H-V1b's text equals the logged 4h robust_bc on 920 lines (23 symbols, median rel diff 0, p90 2e-16); the clip is "
               "4 x the uncorrected robust sigma, as the spec reads (4 / sqrt(b) of the corrected sigma); no symbol had < 1,000 bars; challenge SIG_DAYS 500"),
    "D-MR-9": (None, "H-DCAL-4 decision", "descriptive: one row per (id, segment) changes n_eff on 19 of 290 targets and P(claim) by > 0.05 on 6 (R-MAP-5 0.997 -> 0.661, "
               "R-MAP-6 0.998 -> 0.792, R-STRESS-4, R-MAP-4, R-PX-1, R-STRESS-3); 0 direction flips; top-10 strength unchanged; replay equals the logged line on 289 / 290"),
    "D-MR-10": ("needs-new-version", "H-DCAL-4 (reads the logged lines, so its input is unchanged; a rebuild would not be)",
                "mismatch: replaying 5 history lines (12-27 12:05 .. 12-29 10:05) with origin's results reproduces P(claim) to 1e-4 on 96.6-99.7 % of 290 targets "
                "(max |dP| 0.07-0.25 on 12-27 / 12-28 lines; forward status and stream files are not point in time); outcome items are decayed twice "
                "(inside outcome_track per day, then again by posterior from the last outcome), against the docstring's 'same forgetting'"),
    "D-MR-11": (None, "none", "match: spec B s = tanh(ln(c_t / c_{t-180}) / (sigma_next sqrt 180)) reproduces all 1,214 tsmom30 candidates within 1e-6 (side and entry rule 1,214 / 1,214); "
                "spec A 20 / 20 (884 / 884 overall)"),
    "D-MR-12": (None, "none", "match: trend_sleeves.walk and stress.walk_signal give identical trades on identical inputs, 2025-11-27 .. 2026-12-29, spec A: BTC 16 / 16, ETH 15 / 15, SOL 20 / 20"),
    "D-FRH-1": ("safe-to-fix-now", "ledger tooling (fixed in this block)",
                "match on origin (premise wrong): all 7 listed IP-1 reads are in the ledger with registry dates (GATEAUD afd6e5a, REPL-2 4c97d56); IDEATION-6 read a working-tree "
                "copy 141 lines behind. The detector did miss 'Later read' titles: with the fix it adds 17 ids, all in the ledger (DESKAUD-2's 3 were added by 1978ae8)"),
    "D-FRH-2": (None, "none", "match (premise wrong): the git blob of scripts/meta_study.py itself holds 1,016 CR (CRLF committed), so the pin equals both the git and working-tree bytes; meta2/common.py has 0 CR in both"),
    "D-FRH-3": ("user-decision", "9 weekend-MM reads (H-WKMM-18, H-WKMMQ-10/11, H-WKMMR-F/F0, H-WKMMX-19/20, H-MMATTR-F1, H-WKMMT-F)",
                "gap: no wkmmq rec, wkmmr / wkmmt / mmattr scoring files for the 12-25 weekend (last rec 12-20 22:30); arming loop wkmmq_rec added in 083bb78"),
    "D-FRH-4": ("safe-to-fix-now", "H-MS5b ledger status", "gap: H-MS5b 0 / 10 units after 48 days; book_100ms exists only for the 2026-11-10 pilot; ledger says running (feed loop)"),
    "D-FRH-5": ("user-decision", "H-AI1 / H-AI2 read date",
                "descriptive: 13 sessions since the cap filled (12-27 06:40), 167 decisions, 2 takes (both accepted at 08:09 12-27); 3 accepted per 33 days since 11-26 -> 60 closed AI trades ~2028-09 at this rate"),
    "D-FRH-6": ("safe-to-fix-now", "ledger bookkeeping", "gap: 6 of 7 overdue reads (H-XT-5/6, H-XG-17..19, H-WMN-15) have no closing row; H-XT-7 has a data-blocked row"),
    "D-FRH-7": ("user-decision", "Binance-fed passive reads (downloads at the read)",
                "gap (label): H-REP-FIX5-BN-L and H-TRT-JMP2-L inputs last written 12-21 (> 7 d) and TAILX / FCAP 12-27, all labelled passive; 7 more passive reads re-download at the read"),
    "D-FRH-8": ("user-decision", "reproductions needing Nov-Dec flow_3s", "descriptive: lake 24.8 GB (flow_3s 22.8 incl. 4.0 GB .tmp, flow_1m 1.2); flow_3s +0.60 GB / day (last 14 d); budget 50 GB binds ~2027-02-09; ~80 days of 3 s data at steady state"),
    "D-FRH-9": ("user-decision", "H-LIVE1 / 2, H-CONF1, H-GX-1..6 / 11 (all 'stalled')",
                "gap: live_claude last 12-04, confluence 11-15, GX 12-18, theses 12-06, brain 11-19; brain is named by H-BR1, H-NNE-6, H-WS14-1 / 7"),
    "D-FRH-10": ("safe-to-fix-now", "accrual dating", "gap: tsx, tsx2, pairs have no 12-26 line and two on 12-27 (01:10 catch-up dated 12-27, 22:32); rvx / acfr carry now_ms (epoch) and no ISO date, 24 cycles a day"),
    "D-FRH-11": (None, "none", "match: H-DCAL-3 (4) and H-DCAL-4 (14) pins ok, H-PROC file pins and registry prefix ok, FWDREG S3R / OFI5 / F3B, H-L2-R9F and H-DCAL-2 status run (0 accrued, start 12-30 / 01-01)"),
}


def summary(cid: str, r: dict) -> tuple[dict, str]:
    cls, impact, note = NOTES[cid]
    m = {"registered": C.REG, "tier3a_eligible": False, "tier3a": False, "run": True, "result": r.get("result"), "bug": bool(r.get("bug")),
         "premise": r.get("premise"), "fix_class": cls, "impact": impact}
    for k in ("rate", "rate_gap", "rate_exits_per_firing", "rate_duplicate_closed", "rate_unattributed", "rate_either", "rate_extra_items", "share_agree",
              "share_past_cap_at_next_open", "median_abs_drift_bp", "lines_compared", "replayed_lines", "agree"):
        if r.get(k) is not None:
            m[k] = r[k]
    return m, note


def main() -> None:
    from ai_trader.research import hypotheses as H
    from ai_trader.research.dchk6.mr import origin_registry

    reg = origin_registry()
    H.registry = lambda: reg
    rows = []
    for cid in NOTES:
        r = C.load_out(cid)
        m, note = summary(cid, r)
        rows.append(H.record(cid, "pooled", "inconclusive", m, note=note, data=f"data/research/dchk6/{cid}.json"))
    lines = "".join(json.dumps(x, default=float) + "\n" for x in rows)
    (C.OUT / "appended_hypotheses_results.txt").write_text(lines, encoding="utf-8", newline="\n")
    print(f"recorded {len(rows)} rows")


if __name__ == "__main__":
    main()


def _md(row: dict) -> str:
    """The exact markdown diary.entry appends for this row (same format), for the origin-blob commit."""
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
