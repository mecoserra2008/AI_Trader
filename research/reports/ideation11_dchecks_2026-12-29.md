# IDEATION-11 exact checks: 11 descriptive D-ids (2026-12-29)

- **Registered** in dd2d812 (block IDEATION11-D, `research/hypotheses_pending/IDEATION11_D.yaml` appended verbatim), before any check ran. Specs: IDEATION-11 section 7 (53bd8d9).
- **Code:** `src/ai_trader/research/ideation11/` (common, dchecks, record_d). Outputs: `data/research/ideation11/<D-id>.json` (git-ignored, under 1 MB).
- **Runs:** every check under the governor (light slot, 1 thread, `--mb 600`, name ideation11chk). Data cut: lake rows known before 2026-12-29 22:00 UTC; journals and logs as they were at the run.
- **Read-only.** No live file was written, no process was stopped, started or restarted, and the exchange was not called. Nothing in config/, crates/, the engine, the desk loops or the lake changed.
- **Recording.** One `pooled` row per id, verdict `inconclusive` (the D-id placeholder). The outcome is in `metrics.result`, `bug`, `premise`, `rate` and `fix_class`.

## 1. Results

| id | result | key finding | premise |
|---|---|---|---|
| **D-LIVE-FILLDUP** | **match** (bug) | 108,143 / 108,172 fill lines repeat one of 29 exec_ids, with identical fields. **No order or manual action touched any affected symbol, and no live position or order was affected.** Two journal-only writers: the watchdog restart loop and read-only `atx live status` (section 2) | — |
| D-AS1-BE | descriptive | The largest published post-OFI markout is 0.84 bp, against a cheapest paid round trip of 4.75 bp (TradFi maker-in / taker-out). 0 / 30 (book, horizon, part) cells clear a paid path. The largest markout is 0.11 of a one-way crypto taker leg | confirmed (section 4 of the ideation) |
| D-AS1-FREQ | descriptive | 8,134 / 47,830 simulated peg fills (17.0 %) on four fixed days have an adverse extreme OFI candle in the 10 candles before the fill candle. The base rate in any 10-candle window is 19.9 %, so the enrichment is **0.85**: fills are not concentrated after adverse candles. Counting the fill candle itself, the share is 32 %. By tier: liquid 12 %, mid 14 %, illiquid 18 %, TradFi 18 %. Desk posts: 4 / 22 (base rate 25 %) | confirmed (17 % is inside 2.5-20 %; the ideation guessed 5-10 %) |
| D-FUND-BASE | descriptive | HO longs: settlements at exactly the baseline rate are 2,418 / 6,570 (37 %), but they carry 91 % of the mean F_R (0.0347 of 0.0381 R). The other settlements nearly cancel. An all-baseline path would cost 0.108 R, about 3x the realised drag. The reproduced HO mean is 0.018526 R | moved |
| D-V1C-FWDFUND | **match** | The forward v1c' WS16 legs are booked by compare_build.spec_symbol, the backtest streams' own re-walk, and stress.r_net subtracts funding there by default. A replay of the latest closed leg of BTC, ETH and SOL books r_exit equal to the with-funding value (difference 0). Without funding it would differ by +0.13 / +0.05 / +0.09 R | wrong (the ideation's suspected gap does not exist) |
| D-TF-4HBUILD | match | 0 / 17,020 lake 4h TradFi bars differ from their 1h aggregates (36 perps, OHLC compared at 1e-9). 10,931 complete 1h quartets have no 4h bar, so an exact 4h backfill from 1h is possible | confirmed |
| D-TF-IDXWKND | descriptive | Neither index nor mark is frozen off-hours. Stock / ETF weekend 1h median ranges are 9.6 bp (index), 22.8 bp (mark) and 23.0 bp (last); 2.7 % of weekend mark bars have zero range; the weekend mark range is 0.94x the last range | confirmed (a MarkPrice stop can trigger on a weekend) |
| D-TF-FEE | match | Both distinct TSLA fills charge the fees.yaml TradFi rate: maker entry 0.0 bp, taker stop exit 2.75 bp. The 6 TSLA lines are 2 executions; the other 4 are FILLDUP duplicates | — |
| D-XS-BASISPRINT | mismatch | 71 % of 6,304 pairs agree within 1 bp; the median \|d\| is 0.40 bp (the rule needed 90 % and 0.25 bp). Both sides compute 1e4 ln(mark / index) from Bybit tickers, but read them at different seconds, and xs rounds to 0.1 bp. Median gap by coin: XRP / DOGE 0.04 bp, BTC / ETH 0.26 bp, ZEC 0.72 bp; p95 1.6-3.5 bp. This is sampling noise, not a printer artefact | wrong (by the rule) |
| D-XV-TICK | descriptive | 7 / 11 coins have a Bybit tick above 1 bp of price: DOGE, KAVA, RARE, SOL, SOPH, SUI, XRP. Because of the spike rule's 5 bp floor, sub-2-tick spikes occur only on KAVA (0-49 % by venue) and SOPH (14-92 %). This frozen list becomes TRT-RV4HL-L's tick-bound arm | confirmed |
| D-JAN-FEEDS | descriptive | Every JANREP feed is being written. Free disk is 30.5 GB; at the measured 0.68 GB / day the **20 GB floor is reached about 2027-01-14**, before every January read's data end | — |

## 2. D-LIVE-FILLDUP in detail (read first)

**What happened.**
- The venue closed the DOGE and SOL bot trades (12101212219b84 and 12101211208bcf) on 2026-12-11 at 09:49 UTC (CreateByClosing). The local state still held both trades as open.
- **12-11 10:08 to 12-13 12:12.** Every 30-minute desk `atx live status` call re-journaled their exit fills and a `closed` position_update. On mainnet without the two-key guard, `status()` saves no state, but `jw()` writes the journal regardless.
- **12-13 12:12 to 12-19 09:24.** SOL's time stop (12-13 12:11) fell due. On each start, the watchdog called `close()`. Inside `close()`, `reconcile()` journaled both gone positions again. `close()` then bailed with "no active bot trade" **before** `st.save()`. The running copy `bin/atx-live.exe` then died on "unknown journal event type time_stop" (the old bug, DCHK-6 D-EXE-3), and the desk_start.sh loop restarted it.
  - That is 35,747 restarts, about one every 11.5 s (7,460 / day), per logs/watchdog_*.log.
  - Each restart wrote 3 fill lines and 2 `closed` position_update lines.
- **12-19 09:24.** The loop ended once a write-mode run saved the state. The state file now shows all 7 affected trades as closed.
- **Smaller cases, same read-only status mechanism:** LINK / AVAX (40 lines each, every 30 min, 12-09 to 12-10), BTC (8 lines, 11-20 to 11-24), TSLA (5 lines, 12-07).

**What was affected.**
- **Nothing live.** In each trade's duplicate window there is no order or manual_action line on that symbol. `close()` errored before its cancel and reduce-only steps, so nothing was sent to the venue.
- **Keep-awake.** It stayed ON for six days because a phantom time stop looked pending.
- **Readers.** live_scorecard (`unique_fills`), dchk5.costs, dchk6.exe and micro_ws10_fit all de-duplicate by exec_id. mm_replay_study reads an MM journal, not this file. No known reader over-counts.

**Still latent in origin's source.** If the venue closes a trade before its time stop, `close()` again saves nothing. The current watchdog (which journals `time_stop` as a position_update) would then rewrite the same lines every 60 s until a write-mode run saves the state.

**Fix class: needs-new-version (the user's decision; nothing was changed here).** Possible fixes:
- save the reconciled state in `close()` before checking `active()`;
- skip journal writes in a read-only reconcile, or write them once per exec_id;
- refresh `bin/atx-live.exe`.

## 3. Consequences for the programmes

- **EXECCOST.** MEC-AS1-PEGFILL has about 8,100 adverse-candle fills on four days, so its power is better than judged. The 0.85 enrichment says queue-safe fills do not cluster after adverse candles. The fill candle itself is often extreme: 32 % counting it, against 17 % without.
- **SESSIG.** 4h bars can be rebuilt from 1h exactly. Weekend mark bars move, so MEC-TFWKND-GAP's trigger arm stands.
- **TRENDCOST.** OSA-ERFUND-FC's flat arm cannot be the baseline constant: an all-baseline path is about 3x the realised HO drag. D-V1C-FWDFUND removes the BOOKV1 funding concern. Both books price settlements at the entry; AUD-ER-FUND prices them at the mark.
- **XVBASIS.** TRT-BASISSD / TRT-BASISCTR read the market basis plus about 0.5 bp of sampling noise.
- **JANREP.** The feeds are live (D-JAN-FEEDS), but the disk floor must be decided before about 01-14 (data gap 1; the user's decision).

## 4. Deviations and mistakes (also in the diary)

- **Slow universe.** The first tf4h / idxwknd run used `tfrisk.common.tradfi_types` (343 linear TradFi instruments, most without bars), one lake read each. It was stopped (my own background job), and the universe was restricted to TradFi symbols with lake bars, read in one query per price type. Counts only; no result had been written.
- **Tape slice.** The first D-XS-BASISPRINT run sliced the tape minute one character late and matched 0 pairs (result gap). After the fix, it matched 6,304.
- **D-LIVE-FILLDUP window.** The first run applied the action window as the union of all duplicate windows (11-15 to 12-19), which caught the normal entry orders of other trades. The registered reading is each key's own window, so the check was rerun with per-key windows and the watchdog-log counts were added. The duplicate counts are unchanged.
- **Memory.** The first D-AS1-FREQ run hit the 600 MB cap on day 3 (DuckDB). It was rerun with smaller batches (4 symbols per read, a 250 MB DuckDB limit), and a symbol missing from the lake's day is now read from data/archive. The November peg rows cover only 37 symbols (COSTAUD's universe), not missing flow.
