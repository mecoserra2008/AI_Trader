# BOOKXR premise D-BOOKXR-P (2026-12-30)

Programme BOOKXR (IDEATION-16, research/ideation/2026-12-30e_candidates.md, programme 6; specs in 4a78624). Charter v4 (research/reports/meta4_2026-12-30.md): PS-1, PS-1(d), RB-1, IP-1, TW-1, SC-1. This step runs before any BOOKXR statistic and is committed alone, before the registration. It computes no REP-V1CP-CORR17 correlation and no AUD-V1CP-VOLX vol ratio on the real outcome, no drawdown exceedance for D-DDMETH-LONG and no spread estimate for D-FUTCOST-AR.

**Result: 16 / 16 checks pass** (data/research/bookxr/premise.json, all_pass true). REP-V11-PRE05 is void by its gate and is not registered.

## RB-1: published numbers rebuilt exactly

| comparator | rebuilt with | result |
|---|---|---|
| book_daily_v1c, columns v1cP and v1c (2,182 days, 2021-01-01 .. 2026-12-22) | bookv1.v1c.books('v1bP' / 'v1b') | max abs difference 0 |
| D-V1CP-STRESS, IS daily all-days r of v1cP's crypto and FUT contributions | ideation14.book._stats on the same frame | 0.013847 = 0.013847 (n 2,007) |
| V11's IS Sharpe (D-V11-PARAM official, 2005-01-04 .. 2026-06-30) | ideation13.v11param.sharpe on trendsr daily_futures | 0.566309 = 0.566309 |
| BOOKX streams TRENDSR\|FUT\|V11_trendonly (8,023 rows) and WS16\|spec_a\|ETHUSDT (2,071 rows) | this module's readers (bookxr.data.v11, eth_perp_daily) | max abs difference 0 |
| D-DDMETH per-pair thresholds, first stream (TRENDSR\|FUT\|V0, 36 pairs) | killfut.ddmeth's loop body and seeds: methods A, B, B5, B10, B40, C, BPW at p90 / p95 / p99, PIT, realised DD; E on the first pair | max abs difference 0 |

Method D (GARCH-t) and E beyond the first pair draw from generators shared across every earlier pair, so they cannot be rebuilt pair by pair; D-DDMETH-LONG uses A, B, B10, BPW and E only.

## PS-1 (b): the spot proxy for the crypto sleeve before perps

WS16 spec A (trend_spec zoo_ew, theta 0.30, 4 sigma stop, pegged entries; compare_build.spec_symbol's spec A branch) was run on the lake's Binance ETHUSDT **spot** 1h bars through stress.load_ctx(venue='binance'). The 4h bars are complete groups of four 1h bars, there is no funding term, and the cost model is the spec's own. The spot series runs 2017-08-17 .. 2026-07-31 (78,330 hours; the lake's Binance spot is not refreshed after July 2026). It holds 158 trades: 9 in 2017, 14-19 a year in 2018-2025 and 9 in 2026. The stated tolerance against the Bybit ETHUSDT perp's spec A signal (lake, CMP's AS_OF) was an entry-state agreement of at least 0.90 and a signal Pearson of at least 0.90.

- **First form (failed, disclosed): 2021-04-01 .. 12-31 gave state agreement 0.898 and Pearson 0.948.** The whole shortfall is April 2021 (agreement 0.35). The perp's signal series starts on 2021-03-29, and its zoo members are still warming up. From May onwards the monthly agreement is 0.91-1.00 and the monthly Pearson 0.991-1.000.
- **Amended (passes): the window starts 60 days after the later signal's first bar, so 2021-05-28 .. 12-31.** Agreement 0.969, Pearson 0.999 on 1,305 bars. Over the full overlap (2021-03 .. 2026-07, 11,693 bars) the arm gives 0.971 / 0.991.
- **The same warm-up applies to the spot series.** REP-V1CP-CORR17's in-sample window therefore starts on 2017-10-16 (the spot's first bar plus 60 days), not on the ideation's 2017-09-01. This leaves 1,173 days. The decision was made from the signals alone, before any correlation was computed.

## D-V11-PRE05-QA, and the REP-V11-PRE05 gate

- inst_net_V0 has rows from 2000-01-03, but **no instrument trades in 2000-2004**: 0 instruments a year, against 30 in 2005. V11_trendonly's first valid and first non-zero day is 2005-01-04, and it has 0 non-zero days before 2005.
- The reason is mechanical. trendsr.run.futures_frames cuts every frame at 2000-01-01, and the engine needs MIN_SESSIONS = 1,280 sessions before a market can be sized. No market reaches session 1,280 before 2005.
- Selection windows: D-V11-PARAM 2005-01-04 .. 2026-06-30, V11U the same, BOOK_V1's IS 2021-01-01 .. 2026-06-30, TRENDSR's cut 2026-07-01. 2000-2004 entered no V11 selection, because no V11 return exists there.
- **REP-V11-PRE05 is void and is not registered.** The ideation read inst_net_V0's 2000 rows as trades. A test of V11 before 2005 would need either a V11 parameter change (min_sessions) or pre-2000 futures data (a download). Both are outside this block, and the second is the user's decision.

## Design fixed here (before any outcome)

1. **REP-V1CP-CORR17.**
   - In-sample: the vol-scaled daily streams (BOOK_V1's scaling, bookx.book.vol_scale) of spec A on ETHUSDT spot and of V11, on the calendar grid. V11 is 0 on non-trading days, as BOOKX books it. Window 2017-10-16 .. 2020-12-31, 1,173 days.
   - Holdout: WS16|spec_a|ETHUSDT (the Bybit perp, CMP cache) against V11 over 2026-07-01 .. 12-12 (165 days; the cache ends on 2026-12-12).
   - Rule: |r| < 0.15, with a HAC interval (Newey-West variance of the correlation's influence function) and a paired circular-block bootstrap interval (block 10, 2,000 draws), both at 90 % and both inside (-0.15, 0.15).
   - Arms: raw streams, BTC-USD EWMAC (a descriptive arm, not WS16), FUT trading days only, 2017-2019 and 2020 separately, VIX > 30 days (122 calendar days: 8 in 2018, 114 in 2020), weekly sums, Spearman, and the 2021-2026H1 bridge (perp and spot).
2. **AUD-V1CP-VOLX.**
   - Cells: v1cP (book_daily_v1c) and the v1c' analog (ideation14.book.analog_parts(0), D-V1C-DEBIAS3's b00, non-zero from 2020-01-22), each in era A (2021-2023, 1,095 days) and era B (2024-2026H1, 912 days). Holdout 2026-07-01 .. 12-22 (v1cP 175 days, analog 170).
   - Ratio = sd x sqrt(365) / 10 %.
   - **Both** the month-block bootstrap 90 % interval and the HAC delta-method interval must lie inside [0.8, 1.25]. The second bar was added here because the month-block bootstrap alone under-covers on a heavy-tailed stream (below).
3. **D-DDMETH-LONG.**
   - Closes only. S&P 500 1928-, Nasdaq-100 1985-, DX 1971- (cotx/raw DX-Y.NYB), plus a 12-month trend stream on each (the sign of the trailing 252-row log return).
   - Primary unit: ex-ante vol-scaled (63-row sd lagged one row, BOOKX's floors). Raw is an arm.
   - Semiannual origins 1935-01 .. 2007-07, trailing 1,096 calendar days, next 182 days.
   - Methods A / B / B10 / BPW / E. Levels p90 / p95 / p97 / p99 / p99.8.
   - Pairs: 498 per unit (SPX 146 + 146, NDX 38 + 36, DX 67 + 65).
4. **D-FUTCOST-AR.**
   - Markets: tier-F futures in trendsr.data.UNIVERSE with daily OHLC from 2005. That is 39 markets with data; the 21 that D-FUT-OHLC keeps are the primary set.
   - Two-day pairs that span a detected roll, or that have degenerate or inconsistent bars, are dropped.
   - Primary estimators: Abdi-Ranaldo pooled (sqrt(max(mean s², 0)) / 2) and Corwin-Schultz monthly (with their overnight adjustment).
   - Arms: AR monthly, and the 'clipped two-day' forms. A simulation found that the clipped forms carry a volatility floor of about 19 bp at 1 % daily vol, even with zero spread. Each market-era gets a zero-spread GBM null at its own vol and sample size.
   - Comparator: V11's modelled cost per side (one tick x multiplier + USD 2.50) at 1 / 1.5 / 2 x. The output is reported as a bracket and flagged as a proxy.

## PS-1(d): null simulations of the registered metrics with the real design

REP-V1CP-CORR17: two independent GARCH(1,1)-t(5) streams. Crypto trades every day, and FUT only on V11's real non-zero calendar days. Both are BOOK_V1 vol-scaled. Shock correlation is planted on the FUT days to give a calendar rho. 200 worlds per cell, 300 bootstrap draws each. No crypto value enters the simulation.

| world | IS (1,173 d): mean r, sd r, HAC width ratio, cov90 HAC / boot, pass | HO (165 d): mean r, sd r, width ratio, cov90, pass |
|---|---|---|
| rho 0 | +0.001, 0.029, 0.98, 0.90 / 0.89, **1.00** | -0.001, 0.075, 0.94, 0.87 / 0.85, **0.32** |
| rho 0.05 | 0.049, 0.028, 1.05, 0.89, 0.96 | 0.049, 0.089, 0.82, 0.82, 0.19 |
| rho 0.10 | 0.100, 0.032, 0.93, 0.88, 0.51 | 0.101, 0.088, 0.84, 0.83, 0.11 |
| rho 0.15 | 0.156, 0.034, 0.92, 0.84, **0.045** (contra 0.11) | 0.148, 0.086, 0.86, 0.86, **0.04** |
| rho 0.20 | 0.202, 0.037, 0.84, 0.87, 0.00 (contra 0.49) | 0.204, 0.089, 0.84, 0.83, 0.02 |

Two independent streams give rho 0, and the intervals are at nominal width in-sample. In the holdout they run slightly narrow (0.82-0.94), which costs a little size: the pass rate at the band edge is still 0.04. **Stated power: in-sample 1.00 at a true 0 (0.96 at 0.05, 0.51 at 0.10); holdout 0.32.**

AUD-V1CP-VOLX (200 worlds per cell, 300 draws):

| world | era A ratio (sd), pass | era B | HO | IS joint pass |
|---|---|---|---|---|
| **lagged scaler** (the book's rule, TGT / sd_60 lagged one day, cap 4, on a GARCH stream) | 1.074 (0.032), 0.93 | 1.079 (0.040), 0.89 | 1.067 (0.111), 0.35 | **0.83** |
| lagged scaler at 1.30 x | 1.40, 0.00 (contra 0.88) | 1.40, 0.00 | 1.39, 0.01 | 0.00 |
| lagged scaler at 0.80 x | 0.86, 0.18 | 0.86, 0.10 | 0.85, 0.03 | 0.03 |
| GARCH-t(5), alpha 0.10, beta 0.85, sd at target | 0.987 (0.125), 0.65; boot coverage **0.64** | 1.000 (0.186), 0.63 | 0.955, 0.11 | 0.43 |
| the same at 1.30 x | 1.32, 0.11 | 1.28, 0.20 | 1.26, 0.24 | 0.005 |

- **On a constant-vol null the ratio is 1** (0.987 / 1.000).
- **The book's own lagged scaler runs about 7 % above target**, from the lag of its trailing-sd estimate on clustered vol. Read an era near 1.07 as the rule working, not as mis-sizing.
- **On a raw, near-infinite-kurtosis GARCH-t(5) stream, the month-block bootstrap covers only 0.63-0.66 at nominal 0.90.** Single cells then pass falsely at 1.30 x in 11-24 % of worlds, although jointly only in 0.5 %. This is why the HAC interval was added as a second required bar, and why the size check is run on the lagged-scaler world, which is the book's design. **Disclosed: the first size check used the raw GARCH world and failed (0.11-0.26). It was moved to the lagged-scaler world after that run.** The raw world stays as a reported stress arm. No book data entered either world.
- **Stated power: in-sample joint 0.83, holdout 0.35** (lagged-scaler world).

## IP-1

- **REP-V1CP-CORR17**: holdout power 0.32 < 0.5. The IP-1 later read **REP-V1CP-CORR17-L** is registered.
  - It reads the bookv1_prime producer's first-seen v1c' rows for book days 2027-01-04 .. 06-26 (bookfwd.common.load_rows / window_rows, the rows AUD-V1CP-CORR-L reads).
  - Statistic: bookxr.common.corr_equiv of contrib_CRYPTO and contrib_FUT, with band 0.15, block 10 and seed SEED + 900.
  - It is read on or after 2027-07-01, and is run false with fewer than 157 days. Power is about 0.3 (174 days).
  - Its 15 sha256 pins are frozen in bookxr.later.PINS.
- **AUD-V1CP-VOLX**: holdout power 0.35 < 0.5. **AUD-V1CP-VOL-L** (BOOKFWD, registered at eab1730) already reads the same ratio and band on v1c''s 2027 H1 rows, so IP-1 is covered there and no duplicate is registered.

## Seen before writing (disclosed)

- D-V1CP-STRESS (IS 0.014; **HO -0.099** for the six-coin crypto cluster against FUT, which is related to this block's ETH-only holdout).
- BOOK_V1's crypto-FUT correlations.
- D-V1C-LKCAL's full-IS book vol calibration (1.02-1.07), and AUD-V1CP-VOL-L's premise pilot (11 v1c 174-day windows, ratio 1.006 +- 0.055).
- D-DDMETH and D-DDP95 on BOOKX 2008-2026, D-FUT-OHLC, D-FUT-ROLL, and TRENDSR's cost variants.
- The spot spec A build printed its trade counts and its all-period mean net R (1.17 R per trade, 2017-2026). It is not this block's statistic, and it is disclosed.
- No crypto-FUT correlation on 2017-2020 or the 2026 holdout, no vol ratio by era, no drawdown exceedance on 1935-2007 origins and no high-low spread estimate was computed before this commit. The run code was smoke-tested on simulated inputs only (data/research/bookxr/smoke/).

## Files

- Code (frozen here): src/ai_trader/research/bookxr/ (common, data, premise, run, later). Offline tests: tests/test_bookxr.py (15).
- Outputs: data/research/bookxr/premise.json and premise_a..f.json; the spot spec A caches eth_spot_daily / eth_spot_sig / eth_perp_sig (under 1 MB). premise_e_run1_bootonly.json keeps the first part-e run (bootstrap-only rule).
