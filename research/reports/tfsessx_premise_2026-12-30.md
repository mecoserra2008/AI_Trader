# TFSESSX premise D-TFSESSX-P (2026-12-30)

Programme TFSESSX (IDEATION-15, research/ideation/2026-12-30d_candidates.md, programme 1, commit cc10017) asks whether the TradFi session findings that so far rest on Bybit perps in 2026 H2 hold on instruments with a real pre-cutoff segment: ES / NQ futures 1h (2024-08 .. 2026-12-22) and IVV / QQQ / NVDA / TQQQ regular-hours 1h (2024-01 .. 2026-12-22). This premise reproduces the parents, runs the external-data QA (D-EXT1H-QA), counts every id per segment, runs every registered metric on null simulations with the real design (PS-1(d)) and computes realistic power. **No statistic on any TFSESSX target was computed.**

- **Code:** `src/ai_trader/research/tfsessx/` (common, data, build, stats, premise, run, record, later). Tests: `tests/test_tfsessx.py` (16, offline).
- **Runs:** every job under the governor (light slot, 1 thread, `--mb 1000`, name tfsessx). Outputs in `data/research/tfsessx/premise_{a..e}.json` and `premise.json` (91 / 91 checks pass). Nothing was downloaded; the lake was only read (step a); no config, crate, engine, desk loop or process was touched. SPY / SPYUSDT was never read.

## 1. RB-1 reproductions (step a): exact

| comparator | published | rebuilt here | difference |
|---|---|---|---|
| AUD-SIG-TFSESS stock / ETF cash, IS | L 0.916451 (2.50x), lb95 0.767355, n 1,193 | same, with tfrisk.data.tfsess_symbol / tfrisk.stats.tfsess from the lake | 0 |
| AUD-SIG-TFSESS, HO | L 0.718478 (2.05x), lb95 0.663252, n 10,657 | same | 0 |
| AUD-SIG-TF4H stock / ETF cash2h, IS | L 1.019125 (2.77x), lb95 0.833987, n 304 | same, with sessig.data.panel_4h | 0 |
| AUD-SIG-TF4H, HO | L 0.662393 (1.94x), lb95 0.550257, n 2,305 | same | 0 |
| house sigma path (tfrisk.dchecks.house_sigma_series) vs SIGAUD's (sigaud.data.house_series, research.frame) and features.vol_models.run(bias_correct, no weekend) | | perp test series BY1H BTCUSDT 2026-07 .. 11 (2,921 bars) and ES's adjusted series (11,808 bars) | max relative difference 0.0 on both |

## 2. D-EXT1H-QA (step b)

**ETFs** (each of IVV, QQQ, NVDA, TQQQ):
- 5,079 rows; the last one is partial (fetched 13:32 ET) and is dropped, leaving 5,078. No duplicate; every bar is on :30 ET (09:30 .. 15:30; the 15:30 bar is 30 minutes).
- Bars exist on exactly the 730 NYSE trading days between the first and last bar. The closures equal `features.seasonality.NYSE_HOLIDAYS` (2025-01-09 included).
- Early closes are exactly the NYSE list in range (2024-07-03, 11-29, 12-24, 2025-07-03, 11-28, 12-24, 2026-11-27). yfinance holds only 09:30 .. 11:30 ET on those days (the final half hour is missing). Those days are not complete, and the day after one has no 16:00 close, so neither is used by REP-TFOPEN-ETF.
- DST is clean: the open bar sits at 13:30 UTC (495 days) or 14:30 UTC (235 days).
- 721 complete days, 722 with a usable previous close. r_open = gap + intraday first hour holds to 1e-12.

**Futures** (ES_F / NQ_F):
- 13,738 / 13,737 rows; one partial bar is dropped from each.
- Bars sit on :00 UTC, except the six early-close sessions, which yfinance re-aligns to :30 (24 bars per instrument, removed).
- 10 / 9 stray low-volume prints at 17:00 ET, inside the CME break, are removed.
- **Defect bars.** These are bars 60 minutes after the previous bar whose open is more than 0.25 % from the previous close; continuous trading's 99th percentile is 0.07 %. They show contract interleaving in roll weeks (2025-09-16, 2025-12-16/17 alternate about ±0.9 % bar to bar) and bad prints (2026-10-30 15:00 ET: +2.6 % ES / +4.6 % NQ; 2026-11-05 13:00 ET). The trade dates holding them are excluded: ES 9, NQ 10.
- **Also excluded:** every quarterly expiry week (Mon-Fri of the third-Friday week; expiry Fridays carry 09:00 -> 16:00 ET holes and the roll splice) and every early-close date.
- 1,295 / 1,294 bars are removed in all (9.4 %), leaving 12,442 kept bars per instrument.
- **Back-adjustment.** The first kept bar after a removed block has its close-to-close return replaced by its own ln(C / O), so no roll splice or defect enters the sigma. That bar (31 / 29 of them) is not scored. Real gaps keep their returns: the 17:00-18:00 break, weekends and holidays.
- DST is clean: the 09:00 ET bar sits at 13:00 / 14:00 UTC. Every NYSE day has a 09:00 ET bar. Four NYSE closures carry CME trading (2025-01-09, 05-26, 06-19, 07-04); they are classified closed_weekday.
- **Bucket mapping.** Kept bars by session at the bar open (TFTRAIT's convention) vs at the bar midpoint (TFRISK's, used here) agree except for the 541 bars per instrument opening 09:00 ET: extended at the open, us_cash at the midpoint. Those bars contain the 09:30 open, as on the perps.

**Calendar.** The session function equals tfrisk.common.session_of and tflate.common.session_of on every 2026 half hour (17,472 points). Closures for 2024-2026 equal features.seasonality's.

**Pins.** sha256 of the six ext 1h files and of TFTRAIT's bars_screen.parquet are recorded in premise.json; bars_screen equals TFTRAIT's own pin. The run refuses if any changes.

## 3. Counts per id and segment (step c)

| id | IS (to 2026-06-30) | HO (2026-07-01 .. 12-22) |
|---|---|---|
| REP-TFSESS-ES cash bars (ES + NQ) / trade dates | 5,712 / 409 | 1,516 / 109 |
| extended / closed-weekday bars | 6,154 / 6,811 | 1,637 / 1,810 |
| REP-TF4H-ES cash2h 4h bars / dates | 1,308 / 404 | 376 / 108 |
| no-overlap 4h bars | 2,400 | 653 |
| REP-TFOPEN-ETF days (each symbol) | 595 | 118 |
| ES / NQ 09:00 ET arm days | 409 | 107 |
| MEC-TFOPEN-SPAN futures origins spanning / other (dates) | 3,256 / 12,905 (420) | 869 / 3,430 (111) |
| MEC-TFOPEN-SPAN IVV + QQQ origins spanning / other (days) | 3,432 / 4,618 (578) | 714 / 954 (121) |
| OSA-TFSESS-XFER perp bars (all buckets) / symbols / symbol-days | — | 600,957 / 286 / 26,090 (weekday buckets 431,373) |

The ideation's pilot (578 / 147 days) counted before the QA exclusions: expiry weeks, defect dates, early closes and the 30-day sigma burn-in.

## 4. PS-1(d) null simulations (step d)

Every registered metric was run on simulated bars with the real design: timestamps, removals and after-gap flags, sessions, segments, the house sigma recomputed on the simulated prices, the cluster structure and the analytic rule. The simulations have **no intraday seasonality**. Bars are drawn as 12 Student-t(5) sub-steps.
- **iid:** 200 replicates for the futures, 100 for the ETFs.
- **GARCH:** 60 / 30 replicates. The daily GARCH(1,1)-t is fitted on ES daily IS returns from 2015 (alpha 0.158, beta 0.840, persistence 0.998). The simulated daily variance is applied to every bar of a trade date.

Mean and 95 % MC band; "pass" = share of replicates where the registered rule (analytic form) would pass.

| metric | iid IS | iid HO | GARCH IS | GARCH HO | false pass |
|---|---|---|---|---|---|
| R (cash) | 0.998 [0.963, 1.030] | 0.998 [0.930, 1.069] | 0.999 [0.938, 1.069] | 0.991 [0.883, 1.107] | 0 |
| extended / closed weekday | 1.003 / 1.000 | 0.999 / 1.001 | 0.994 / 0.995 | 0.992 / 1.014 | — |
| R4 (cash2h, primary construction) | 0.979 [0.916, 1.045] | 0.978 [0.839, 1.107] | 0.960 [0.826, 1.067] | 0.982 [0.806, 1.301] | 0 |
| G (ETF open hour) | 1.003 [0.941, 1.093] | 1.000 [0.858, 1.206] | 0.995 | 0.998 | 0 |
| ES / NQ 09:00 ET arm | 1.006 | 1.021 | 1.008 | 1.017 | — |
| span ratio, futures | 1.03 [0.61, 1.54] | 1.14 [0.35, 2.36] | 0.94 | 1.14 | 0 / 0.01 / 0 / 0 |
| span ratio, IVV + QQQ | 0.67 [0.42, 1.03] | 0.78 [0.22, 1.76] | 0.71 | 0.55 | 0 |
| transfer L' when the futures factors equal the perps' truth | | cash +0.001, extended -0.003, closed -0.001 | | | pass rate 0.82 (the band is reachable) |
| transfer with no perp seasonality | | cash -0.72, extended +0.16, closed +0.46 | | | 0 |

**What the null runs changed (all before registering):**
1. **REP-TF4H-ES.** sessig's complete-quartet 4h series as is gives a null R4 of **0.87** on ES, not 1. The hours of the incomplete quartets dropped around the 17:00 ET break, the Sunday open and the Friday close leak into the next 4h close-to-close and inflate the 4h sigma by about 7 % in sd.
   - Exchange-style partial candles over-correct: null 1.07, because short candles lower the sigma.
   - The primary therefore keeps complete quartets but links each 4h sigma input to the close of the 1h bar just before its quartet (`data.link4h`), so each input spans its own 4 hours plus any closure. Null 0.98. Both other constructions are reported as arms.
2. **GARCH null.**
   - An hourly GARCH fit degenerates to IGARCH (alpha 0.457 + beta 0.543 = 1.000), because intraday seasonality looks like ARCH; its first run crashed on a collapsed variance path.
   - Mapping the daily persistence to hourly (0.998 ** (1 / 23) = 0.99992) lets the hourly variance collapse over 12k bars, which made the first power run's G meaningless (13.8 / 44.9 at a true 3).
   - The null now applies the daily GARCH variance per trade date (the overnight gap of an ETF day is scaled with its day).
3. **Span ratio.** On ETF windows, intraday stops sized with a house sigma that contains overnight gaps are almost never hit when the gap carries variance, so the plain ratio was undefined in HO (zero hits in the denominator). The registered rates are Haldane-corrected: (hits + 0.5) / (origins + 1). The ETF arm's null ratio sits below 1 (0.55-0.78), because spanning windows hold 3.5 trading hours plus a zero-variance overnight. That is a conservative bias against passing, disclosed.

## 5. Realistic power (step e; analytic rule per replicate)

Effects were injected on the same simulators with the GARCH base and calibrated so the simulated statistic's mean equals the pre-stated smaller effect.

| id | effect (simulated mean) | power IS | power HO | joint |
|---|---|---|---|---|
| REP-TFSESS-ES | R 1.70 (cash variance x 2.50) | 1.00 | 1.00 | 1.00 |
| REP-TF4H-ES | R4 1.60 (cash variance x 2.87) | 0.98 | 0.94 | 0.92 |
| REP-TFOPEN-ETF | G 2.99 (overnight gap = 2 hours of variance) | 1.00 | 0.96 | 0.96 |
| MEC-TFOPEN-SPAN | ratio about 3.0 (futures 09:00 ET bar x 2.6; ETF gap 1.86 hours) | futures 0.50, ETF 0.33 -> 0.17 | futures 0.50, ETF 0.30 -> 0.15 | 0.03 |
| OSA-TFSESS-XFER | pass rate by the cash factor's log mismatch: -0.2: 0.35, -0.1: 0.70, 0: 0.875, +0.1: 1.00, +0.2: 0.50 | — | 0.685 (mean over the grid) | 0.685 |

- **The ideation's span power (0.90) was at the perps' effect of about 5.9.** At the rule's own threshold, a true ratio of 3 passes about half the time per arm-segment. The earlier calibration point at ratio 5.7 gave futures power 1.00 IS / 0.90 HO.
- **IP-1.** MEC-TFOPEN-SPAN's holdout power (0.15) is below 0.5, so a later read, MEC-TFOPEN-SPAN-L, is registered with the block: the same frozen statistic on 2027 H1 ext 1h bars, read on or after 2027-07-06. It needs a user-approved refresh of data/raw/ext; no download is made. Every other id has holdout power of at least 0.685.
- These powers are upper bounds in one sense: the simulator has no level uncertainty in the sigma beyond GARCH. META4 found ideation power about right from round 10.

## 6. Seen before registering, and what was not

**Seen:**
- the parents' published results;
- the QA tables and the open-vs-previous-close gap distribution used to find defects;
- the counts above, the null and power outputs, and the 2015-2026 daily GARCH fit of ES.

**Not seen:**
- any r^2 / sigma^2 ratio, open-hour ratio, stop-hit rate or hit ratio on real ES / NQ / ETF returns;
- any perp bucket ratio on TFTRAIT's sample under the midpoint convention.

The perp side of OSA-TFSESS-XFER is close to TFRISK's published holdout ratios (2.05 / 0.86 / 0.63), so that id's outcome is driven by the futures IS factors. This is disclosed in the registration.

## 7. Mistakes and fixes in the premise

- The ETF early-close QA check first looked for days ending at the 12:30 ET bar; yfinance ends them at 11:30. The check was fixed to "last bar before 15:30, excluding the partial last data day". The data were not changed.
- The hourly GARCH null crashed on a degenerate fit, and the mapped-persistence GARCH distorted the first power run. Both were replaced, as in section 4.
- The 4h construction was changed twice on the null check (section 4, item 1). This was fixed before registering; no target was read.
