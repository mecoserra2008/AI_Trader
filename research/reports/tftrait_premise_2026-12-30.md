# TFTRAIT premise D-TFTRAIT-P (2026-12-30)

Programme TFTRAIT (IDEATION-13, research/ideation/2026-12-30b_candidates.md, programme 1; specs in 855c262) replicates three per-symbol traits on Bybit's TradFi perps (H-TAILX-1's 4-sigma tail rate, TRT-SIGBIAS's vol-of-vol, the US-open jump) and TRT-SWEEP-SHARE on TradFi pegs. This is its premise step (charter v3 PS-1 / RB-1), committed alone before the registration.

- **Seen before registering:** reproductions on the parents' own samples, panel counts, synthetic metric checks and pilot powers. No TFTRAIT statistic was computed: no TradFi log-score gain, no TradFi bias or open-jump correlation and no TradFi sweep share. The run code was exercised once on synthetic outcomes (Poisson counts, Student-t z, chi-square variances, random sweep flags) to check the code paths; nothing from that run is a statistic on the data.
- **Inputs (read-only):** data/research/eq/klines/1h and instruments_info.csv; the lake (bybit LAST 1h, Lake.read_asof); TAILX's stored P1 tables; SIGAUD's daily table and BY1H bars; SWEEP's frame and EXECCOST's peg tables; JANREP's frozen session_factors.json (sha-checked).
- **Code:** src/ai_trader/research/tftrait/ (common, data, model, premise, run, record, later), frozen in this commit. Tests: tests/test_tftrait.py (13, offline).
- **Outputs:** data/research/tftrait/ (premise.json, premise_a..h.json, the panel tables; 13 MB).
- **Runs:** every job ran under the governor (light slot, 1 thread, `--mb 1000`, name tftrait). Nothing was downloaded, and no process, config, crate, engine, lake or archive file was touched. SPYUSDT is not in the klines folder and is excluded in code; BTCUSDT (a crypto reference file in the folder) is excluded too.
- **Overlap.** D-TF-1H-QA and D-TAILX-W60 are also IDEATION-13 exact checks, run by another agent. Both are computed here inside D-TFTRAIT-P from this module's code and are not registered by TFTRAIT.

## RB-1 reproductions (all pass)

| check | result |
|---|---|
| a. H-TAILX-1 rebuilt with `tailx.model.walk_nb` on TAILX's stored P1 table | mean log-score gain +0.057082 (HLN t 3.8224, 231 origins) IS and +0.077048 (t 4.5123, 21 origins) HO, p and counts equal to model.json |
| a. TAILX's 180-day own and 30-day target counts rebuilt from z_P1.npz with this module's window code | equal on all 4,712 + 483 coin-origins |
| b. SIGAUD's daily rows rebuilt with `sigaud.data.coin_daily` | equal on 0GUSDT (424 rows), KOMAUSDT (203), ZRXUSDT (715) |
| b. This module's pipeline (tfrisk house sigma + `daily_rows`) on the same BY1H bars | s1, full and rv equal on every common origin of the 3 coins |
| b. TRT-SIGBIAS's partial rho from SIGAUD's daily table (`sigaud.run.half_table`, `sigaud.stats.partial_spearman`) | 0.343171 (439 coins) IS, 0.511627 (494) HO, permutation p 1e-4: equal; `common.partial_halves` gives the same rho |
| c. `tfrisk.dchecks.house_sigma_series` vs the house path (`tailx.data.house_frame` = research.frame) on TradFi klines | equal at every bar of AAPL (4,495), TSLA (4,660), QQQ (4,279) and at 3 symbol-days each (14:00 UTC bars) |
| c. Klines vs the lake's LAST 1h bars | 30 symbols overlap, 62,649 bars, OHLC equal (relative 1e-6) on 99.96 %; 455 filler bars sit in both (the lake keeps Bybit's no-trade hours) |
| d. TRT-SWEEP-SHARE from SWEEP's frame | rho 0.874745 and partial 0.806414 on 62 crypto symbols: equal to res_trt.json |
| g. Metric sanity on synthetic extremes | NB2 with all-zero counts and a constant x finite; partial Spearman finite with a collinear control and NaN below 10 units; a flat price series yields no valid z; the run-removal rule as specified |

## D-TF-1H-QA (computed here)

- **Universe.** 317 files: 316 TradFi perps (251 stocks, 65 ETFs) plus BTCUSDT. No commodity or forex perps, so the ideation's commodity / FX arms are void. SPYUSDT is absent.
- **Bars.** 878,829 bars over 879,552 symbol-hours spanned (723 missing hours: 200 cash, 152 extended, 300 closed weekday, 71 weekend). No duplicates. No bar opens at or after 2026-12-01 21:00 UTC (the last bar opens 12-01 20:00 for every symbol).
- **Listings.** First bar before May 1: 13 symbols; June 1: 39; July 1: 74; August 1: 159; September 1: 220; December 1: 316. The ideation's "three months before the cutoff" holds only for a handful of symbols, and the house sigma's 30-day listing burn-in removes most of that.
- **Filler bars** (v = 0 and O = H = L = C, Bybit's kline for an hour without a trade): 59,409 (6.8 %), 14 % of weekend hours and about 4 % of weekday hours. 34,339 runs; 5,422 runs of at least 3 hours hold 23,846 bars (longest 41). Zero-turnover bars are exactly the filler bars.
- **Panel rule (fixed here, before any statistic):** remove every bar inside a filler run of at least 3 hours. Shorter runs stay as zero-return hours. The first bar after a removed run is never scored, because z needs the previous bar one hour earlier. Removed share per symbol: median 1.8 %, 90th percentile 11.3 %. A symbol-part whose removed share exceeds 20 % is dead and excluded (7 symbols exceed it over the whole sample). Desk-equivalent arm: every filler bar kept (the lake carries them, so the live house sigma sees them).

## Segments: no usable llm_in_sample

No unit of any 1h id qualifies before the cutoff. REP-TAILX-TF's first origin with a 60-day own window after the 30-day burn-in is 2026-07-20, and its first scored origin (at least 30 training rows) is 2026-08-17. REP-VOV-TF and TRT-TFGAP have 0 eligible symbols on IS halves (04-01 .. 05-15 / 05-16 .. 06-30). REP-SWEEP-TF's fills are all after the cutoff. Every id is therefore one clean_holdout row with an internal split, as TRT-TFSESS and SWEEP were.

## Counts

- **REP-TAILX-TF** (screened panel; 60-day own window, 7-day target, Monday origins; at least 720 own and 84 target valid bars; dead own windows dropped): 1,552 symbol-origins built, 1,501 scored on 15 origins (2026-08-17 .. 11-23) from 203 symbols (161 stocks, 42 ETFs). Rows per origin grow from 29 to 203. The kept arm scores 1,513 rows and the 4h arm 1,499.
  - Part split, from counts and the pilot power: Part A = the first 7 origins (334 rows, 72 symbols), Part B = origins from 2026-10-05 (1,167 rows, 203 symbols). Halving the rows instead (split 10-26: 10 / 5 origins) had lower joint pilot power (0.011 vs 0.012).
- **REP-VOV-TF** (SIGAUD's statistic; at least 30 full daily origins per half, positive turnover and age, at least 30 cash-hour bars per half for L_cash, not dead in either half). Eligible symbols by split date: 09-01 69, 09-16 96, 10-01 131, **10-16 159**, 11-01 22. The split maximising the count is 2026-10-16 (halves 07-01 .. 10-15 and 10-16 .. 11-30; 124 stocks, 35 ETFs). The ideation's 250-300 counted listings, not eligible halves.
- **TRT-TFGAP** (same halves; at least 15 US-open bars and 30 cash bars per half, not dead): 203 symbols (161 stocks, 42 ETFs).
- **REP-SWEEP-TF:** 199,632 TradFi stock / ETF peg rows, 145,825 fills on 30 symbols; Part A 47,995 fills (6.4 % in US cash hours), Part B 97,830 (19.0 %). All 30 symbols have at least 30 fills in each part (21 stocks, 9 ETFs), so H-AS1's split stays (the fallback needed fewer than 20).

## D-TAILX-W60 (computed here, on the parent sample; disclosed as seen)

| P1 variant (same origins) | IS gain per coin-origin | IS HLN t | HO gain | HO t |
|---|---|---|---|---|
| 180-day own, 30-day target (H-TAILX-1) | +0.0571 | 3.82 | +0.0770 | 4.51 |
| 60-day own, 30-day target | +0.0324 | 2.54 | +0.0772 | 2.06 |
| 60-day own, 7-day target | +0.0077 | 1.88 | +0.0202 | 1.85 |

- The 60-day window keeps 57 % of the 180-day IS gain, above the ideation's half rule, so the trait survives the shorter window.
- A 7-day target scores fewer events, so the gain per coin-origin is about a quarter. A 30-day target on TradFi would leave 11 overlapping origins (lag 4), so the 7-day target of the ideation's claim is kept.

## Power (PS-1 e, from pilots)

- **REP-TAILX-TF.** Pilot: the P1 60-day / 7-day IS gain (0.0077) with its origin sd (0.063 at 20.4 coins per origin), scaled to TradFi symbols per origin assuming independence across symbols (optimistic for TradFi's common shocks).
  - Pooled clean_holdout test (15 origins, 100 symbols per origin on average): power 0.24 at the crypto gain, 0.63 at twice it, 0.11 at half.
  - Two parts each passing would have had joint power 0.01. So the registered rule tests the pooled holdout and asks only for a positive mean in each part.
  - The later read REP-TAILX-TF-L (lake subset, about 20 mature symbols, 26 origins): power 0.14 at the crypto gain, 0.32 at twice it. With the klines refresh (user, data gap 2) it would read all 316 symbols.
- **REP-VOV-TF:** n 159, 4 controls: power 0.98 at a true partial of 0.45 (0.91 at 0.40).
- **TRT-TFGAP:** n 203, 2 controls: power 0.99 at 0.45 (0.94 at 0.40) for rho >= 0.3 with a lower 10 % bound above 0.1.
- **REP-SWEEP-TF:** n 30: power 0.97 at rho 0.8 / partial 0.6 under TRT-SWEEP-SHARE's rule (0.82 at 0.7 / 0.5).
- **IP-1:** only REP-TAILX-TF is below 0.5, and its later read is registered with the block (as the ideation planned). No other later read is needed.

## Fixed before registration (from these counts and pilots)

- Every id is one clean_holdout row; the llm_in_sample is empty.
- REP-TAILX-TF: the pooled holdout test with a sign condition in both parts; DM lag 0, because 7-day targets on weekly origins do not overlap (TAILX's lag 4 was the overlap of 30-day targets); refit at every origin (TAILX's 13-week cadence would leave one refit).
- Splits: REP-TAILX-TF parts at 2026-10-05; REP-VOV-TF and TRT-TFGAP halves at 2026-10-16; REP-SWEEP-TF at H-AS1's 2026-12-03.
- The later read's universe is the 30 TradFi stock / ETF perps the lake carries at 1h (10 are mature at the first later origin, 2027-01-04; the rest join as their own windows fill).
- Sessions use `janrep.common.session_of` (tfrisk's full 2026 NYSE calendar plus the 2027 Jan-Feb closures). costaud.premise.session_of lists only the November-December holidays.
