# Forward scoring, Monday 2026-12-21 (weekend Fri 2026-12-18 to Sun 12-20)

_Research only. Each test was scored with its own registered procedure and existing code. No new test, no parameter
change, no orders, no live or paper config touched, no running process touched. Scored 07:12 to 07:25 UTC. All
segments are `clean_holdout`. Only H-WKMMR-F and H-WKMMR-F0 got rows in research/hypotheses_results.jsonl: interim
rows, verdict `inconclusive`, `forward_interim: true`, following the precedent of the 12-13 row for H-WKMMR-F. No test
reached its registered sample size, so **no verdict was reached today**._

## Summary

| test | this weekend (12-18) | cumulative | status |
|---|---|---|---|
| H-WKMMR-F (FNM\|E1, U97 bars) | **+0.0160** USD / symbol-weekend (97 books, book +1.55 USD) | 2 of 8 weekends: +0.0086, +0.0160 (mean +0.0123) | collecting, interim row recorded |
| H-WKMMR-F0 (F0\|E1, U97 bars) | **+0.0195** (book +1.89 USD, 0.38 fills / symbol-weekend) | 1 of 8 (12-11 excluded by registration) | collecting, interim row recorded |
| H-WKMMT-F (R* F0, Q_250_1m, S2F 74) | **+0.0114** (book +0.84 USD) | 1 of 8 | waiting (code: `waiting (1 of 8)`) |
| H-MMATTR-F1 (12 h cutoff minus F0, S2F) | **−0.0033** (cutoff +0.0081 vs F0 +0.0114, n 74) | 1 of 8 | pending |
| H-WKMMX-19 / -20 | blind by design (eval prints only the weekend count) | 1 of 8 weekends with klines (12-11); 12-18 can only be fetched after Mon 16:00 UTC | waiting |
| H-ALTWK-F1 (S1) | **−33.98 USD** net (26 trades, gross −11.66) | 1 of 12, PARTIAL weekend | collecting |
| H-ALTWK-F2 (S2 / S4) | S2: no picks (0 USD); S4: **−197.17 USD** (60 legs, gross −154.97) | 1 of 12, PARTIAL weekend | collecting |
| H-ALTWK-F3 / F4 | no forward scorer yet (statistic due at 12 weekends); inputs logged | 1 of 12 | collecting |
| H-ALTWK-F5 | no picks; 12-18 is not counted by registration (first counted Fri 12-25) | 0 of 16 | not started |
| H-RGM-F1 / F2 / F3 | 0 completed weeks (first entry = Mon 12-21 close, first exit Mon 12-28) | 0 / 26, 0 / 13, 0 / 52 | pending (`--record` refused, n < need) |
| H-WKD-3 (wkd_forward) | already run today by the hourly bias loop (04:00 UTC): n 0 | 0 of 13 | collecting |
| forward_tests.py | nothing calendar-due today; not run (see §7) | status file last written 2026-11-27 | stale |
| H-DCX-F1 (paper momentum) | interim descriptive snapshot: 4 closed, mean R −0.46, hit 25 % | 4 of 60 closed trades | descriptive; registered read is at 24:00 UTC today |

## 1. WKMMR forward (H-WKMMR-F, H-WKMMR-F0)

Procedure: `wkmmr_forward klines --fri 2026-12-18` (07:12 UTC, 97 symbols, 395,424 bars; the E2 Monday bars for
KR / HK / CN are included), `wkmmr_news refresh`, `score`, then `queue` (descriptive), then `eval`.

- Candidate FNM|E1: **+0.01597** per symbol-weekend, 97 of 97 books eligible, book +1.55 USD, 0.33 fills per
  symbol-weekend, 25 % of books traded, mk15 +27 bp. E2: +0.0169.
- F0|E1: **+0.01945**, book +1.89 USD, 0.38 fills per symbol-weekend, 28 % traded, mk15 +40 bp; E2 +0.0204. 24 books
  won, 3 lost (worst XLU −0.018).
- Concentration (descriptive): LAOPUUSDT (asia_equity, 11 fills) made +0.98 of F0's +1.89 USD. Without it F0 is
  +0.0094 per symbol-weekend. FNrev had no event and did not trade.
- `eval`: `waiting (2 of 8)`. H-WKMMR-F values 0.008577 (12-11) and 0.015967 (12-18).
- **The news filter FN could not fire.** `gri_ws` and `gri_t1` are NaN because the SENT / GDELT lake (the STOCK_SCANNER
  source that `wkmmr_news refresh` reads) ends on 2026-12-16. The GDELT days needed are Thu 12-17 and Fri 12-18 (ws) and
  Sat 12-19 (t1). So this weekend FN = F0 and FNM = FM. If those days are backfilled later, FN could only remove
  books from the candidate; a rescore of 12-18 could change the FNM number. The recorded value is the score with the
  data known at scoring time.
- Queue engine on the WKMMQ recorder L2 (16 symbols; descriptive, **partial**, see §8): FNM|E1|Q +0.0111 and F0|E1|Q
  +0.0126 per symbol-weekend (2 and 3 fills), against bars +0.0162 for the same 16 books over the full weekend (6
  fills). The gap is the Saturday fills the recorder did not see. This is not a like-for-like comparison.

## 2. WKMMT forward (H-WKMMT-F)

Procedure: `wkmmt_forward run --fri 2026-12-18` (all 97 symbols, as on 12-11; this covers the 74 S2F symbols of
`--s2f`), 97 of 97 ok, from the quote-saver ob200 and public tick archives. Raw zips were deleted after each run. Then
`rec` (data-source check), `score`, `eval`.

- **H-WKMMT-F primary Q_250_1m|S2F: +0.0114** per symbol-weekend (n 74, book +0.84 USD, 0.30 fills per symbol-weekend).
  B|S2F +0.0099, TT +0.0099, TO +0.0099. The best single symbol (DELL +0.13) leaves +0.0097 without it.
- S0 (97): B +0.0195, TT +0.0189, TO +0.0192, Q +0.0204. S1 (88): Q +0.0224. LAOPU is not in S2F, which is why S2F <
  S0 this weekend.
- `eval`: `waiting (1 of 8)`.
- The primary statistic uses the public archives and is **not affected** by the WKMMQ recorder gap.
- Recorder vs quote-saver (`rec`, 16 symbols, on the post-gap window only, see §8): identical fills (5 vs 5,
  same-fills share 1.00) and identical net for TT / TO / Q (Q +0.0192 both).

## 3. MMATTR forward (H-MMATTR-F1)

Procedure: `mmattr_eval fwd --fri 2026-12-18` on WKMMT's forward Q_250_1m runs (S2F), then `fwd-eval`.

- n 74: net_c12 +0.00812, net_F0 +0.01138, **paired difference −0.00326** per symbol-weekend. This weekend, stopping
  adds at Sat 13:00 UTC would have cost money.
- `fwd-eval`: 1 of 8, verdict `pending`. The cutoff is measured from W_q start (Sat 01:00 UTC) on the quote-saver
  runs, so the recorder gap does not affect it.

## 4. WKMMX forward (H-WKMMX-19 / H-WKMMX-20)

`wkmmx_forward klines --since 2026-12-11` printed `0 symbol-weekends to fetch`. `fridays()` admits a weekend only once
its kline window closes (Mon 16:00 UTC), so the 12-18 weekend can only be fetched after 16:00 UTC today. The
registration is blind until 8 weekends: `eval` prints only the weekend count, and no interim P&L is computed or read.
Status: 1 of 8 weekends with klines (12-11). **Action:** run `wkmmx_forward klines --since 2026-12-11` after 16:00 UTC
today, or before the next weekend; it is resumable.

## 5. ALTWK forward (H-ALTWK-F1..F5)

Source: the shadow scanner's own hourly scorer (`altwk_forward score`, run by the desk loop; summary as of 07:02 UTC,
after the window closed at Mon 01:00 UTC). All 91 logged picks of window 2026-12-18 are scored. USD at $300 per leg,
net of registered costs and funding.

| book | legs | gross | cost | funding | net | hit |
|---|---|---|---|---|---|---|
| S1 (F1) | 26 (20 names) | −11.66 | 26.48 | +4.16 | **−33.98** | 35 % |
| S2 (F2) | 0 | – | – | – | 0 (no NEW-token trigger) | – |
| S4 (F2) | 60 (25 names) | −154.97 | 45.42 | +3.22 | **−197.17** | 52 % |
| S3 (no forward id, descriptive) | 5 | +96.64 | 4.88 | −3.79 | +87.97 | 60 % |
| F5 | 0 | – | – | – | – (12-18 not counted anyway) | – |

- **Partial weekend.** The laptop was off from 12-19 00:53 to about 09:22 UTC. The scanner logged 62 of 96 cycles on
  12-19, and its first pick was 09:31 UTC (window start Sat 01:00 UTC). Saturday's first ~8.5 h of S1 / S2 / S4
  signals were never logged. The 5 S3 shorts were logged 8.5 h late (`late_ms` 30.6 M) and filled at 09:45 UTC rather
  than at the window start. The registrations do not say how to treat a partial weekend. The weekend is kept, as
  logged, and flagged. A note goes into the 12-weekend evaluation: the S1 / S4 values for 12-18 cover Sat 09:45 UTC to
  Mon 01:00 UTC only.
- S1 loses gross as well as net, the same sign as the ALTWK holdout. S4 loses mostly gross.
- F3 / F4: the inputs are being logged (KPI tables, and CoinGecko supply snapshots `cg/markets_20261218..21.json`;
  the 12-18 snapshot predates the window as F3 requires). No forward scorer exists in `altwk_forward` yet. The LPM /
  OLS statistics are registered for 12 weekends.

## 6. RGM forward (H-RGM-F1..F3)

`rgm_forward score --record`: Bybit daily bars and funding, and the yfinance ETF tier refreshed through 12-21. Weeks
completed: F1 0, F2 0, F3 0. All three are `pending`, and `--record` wrote nothing (n < need: 26 / 13 / 52). The first
weekly P&L needs the Monday 12-21 close (entry) and the Monday 12-28 close (exit).

## 7. WKD forward and forward_tests.py

- `wkd_forward` (H-WKD-3) is run daily by `scripts/ops/biases_hourly.py`. Its 2026-12-21 04:00 UTC status line: n 0
  of 13 forward weekends with a closed spec A weekend entry, `pending`. Nothing more to run.
- `scripts/forward_tests.py`: none of its tests is due on a calendar date today. H-SP4's next refit is 2027-01-01 and
  H-NN10 completes about 2027-01-12. Its status file was last written on **2026-11-27**, and none of its 12 ids has a
  result row. The size-triggered H-OF6 (14 flow days), H-OF7 (40 cluster-hours) and H-MS5b (10 symbol-days) have
  probably reached their sample sizes since then. Their evaluators build the flow_3s panel: H-OF6 and H-OF7 failed
  with DuckDB OOM on 11-27, and the module waits for 6 GB free RAM (about 3.4 GB was free today). They were **not run
  here**. That needs a dedicated run (`forward_tests.py --only H-MS5b,H-OF6,H-OF7`, then `--record`) when the machine
  is quiet.

## 8. DCX paper momentum book (H-DCX-F1): interim descriptive snapshot

The registered descriptive read is at **2026-12-21 24:00 UTC** (the user's window, not a verdict). This snapshot is
from 07:23 UTC, so the formal read should be refreshed after 24:00 UTC (`dcx_paper status`). The two open 12-20 11:01
positions time out at 11:01 today, and VET at 23:16.

- Closed trades: 4. TAO −0.66 R (time), DOGE −0.18 R (time), UNI +0.05 R (time), ALGO −1.05 R (stop, 11.6 h).
  **Mean R −0.457**, iid t −1.86 (the code's summary; the registered t is clustered by entry day, with 2 entry days
  so far: 12-19 mean −0.26 over n 3, 12-20 −1.05 over n 1). Hit 25 %, sum −27.22 USD. By reason: stop 1, target 0,
  time 3.
- Open positions (gross mark to bid at 07:23 UTC, before exit cost and funding): USELESS +0.58 R (+18.0 USD), VVV
  +0.58 R (+9.5 USD), VET −0.09 R (−2.9 USD).
- The confirmatory read comes at 60 closed trades or on 2027-01-31, whichever is first. The paper book has run every
  cycle since 12-19 10:50 (178 cycles), with no gap.

## 9. Data caveats

1. **WKMMQ recorder gap, 2026-12-19 00:53 to 22:43 UTC** (laptop off; diary 2026-12-19 22:44). W_q runs from Sat
   01:00 to Sun 22:00 UTC. The recorder covers Sat 22:45 to Sun 22:00 UTC, **23.25 of 45 h (51.7 %)**. None of the
   registrations (H-WKMMR-F, H-WKMMR-F0, H-WKMMT-F, H-MMATTR-F1) says anything about incomplete weekends. In all of
   them the recorder is used only for descriptive queue scores, so the confirmatory statistics (bars, quote-saver) are
   complete. The recorder-based scores were run on the available hours and are flagged partial.
   - The recorder's 12-19 00-hour gzip files are truncated: the process died mid-write and the files have no
     end-of-stream marker. Unmodified `wkmmr_forward queue` crashes on them (EOFError).
   - Both recorder runs therefore went through a thin scratch wrapper (not committed) that drops recorder hour files
     starting before 2026-12-19 22:00 UTC and then calls the unchanged `wkmmr_forward.queue()` / `wkmmt_forward.rec()`.
     For `rec` this is the module's own late-arming rule (window = first recorder snapshot + 2 min to T_e, the same
     for both sources). For `queue` the engine window stays [W_q start, T_e) and simply has no events before 22:43.
2. **GDELT / SENT lake ends 2026-12-16**, so WKMMR's FN filter was inactive this weekend (§1). The ingestion is the
   user's STOCK_SCANNER process, read-only here, and was not investigated.
3. **ALTWK scanner missed Sat 01:00 to 09:31 UTC** (same shutdown), so 12-18 is a partial forward weekend (§5).
4. WKMMX klines for 12-18 are not fetchable until Mon 16:00 UTC (§4).
5. **forward_tests.py has been stale since 11-27** (§7).

## Files

- data/research/wkmmr/fwd/2026-12-18/{score.json, rows.parquet, queue_runs.json, queue/}
- data/research/wkmmt/fwd/2026-12-18/{score.json, rows.parquet}; data/research/wkmmt/fwd/rec_runs/2026-12-18/;
  data/research/wkmmt/runs/2026-12-18/ (97)
- data/research/mmattr/fwd/2026-12-18.json
- data/research/altwk/forward/{summary.json, trades.csv, picks.jsonl}
- data/research/rgm/forward/score.json
- data/research/dcx/paper/{summary.json, trades.csv, state.json}
- research/hypotheses_results.jsonl: 2 interim rows (H-WKMMR-F weekend 2, H-WKMMR-F0 weekend 1)
