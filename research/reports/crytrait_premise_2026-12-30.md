# CRYTRAIT premise D-CRYTRAIT-P (2026-12-30)

Programme CRYTRAIT (IDEATION-13, research/ideation/2026-12-30b_candidates.md, programme 5; specs in 855c262) asks whether two crypto properties are coin traits: the weekend / weekday variance ratio (TRT-WKND-COIN, primary) and trendiness, the variance ratio of 4h returns (TRT-VR-COIN). This is its premise step (charter v3 PS-1 / RB-1), committed alone before the registration.

- **Seen before registering:** reproductions on the parents' own samples, panel counts, synthetic metric checks and synthetic powers. No CRYTRAIT statistic was computed: no coin's weekend ratio or variance ratio and no persistence correlation. The run code was exercised only in the offline tests, on synthetic panels.
- **Inputs (read-only):** data/research/allperp (kline_1d, universe.json); data/research/trx/bars/C_4h.parquet; the lake (bybit LAST 1h and 4h, Lake.read_asof at 2026-12-30 01:00 UTC); SIGAUD's daily table and res_sigbias.json; ideation13's D-ALLPERP-PIT.json; the lake bars H-W1 reads.
- **Code:** src/ai_trader/research/crytrait/ (common, data, premise, run, record, later), frozen in this commit. Tests: tests/test_crytrait.py (9, offline).
- **Outputs:** data/research/crytrait/ (premise.json, premise_a..f.json, panel_daily.parquet; 6.3 MB).
- **Runs:** every job ran under the governor (light slot, 1 thread, `--mb 1000`, name crytrait). Nothing was downloaded, and no process, config, crate, engine, lake or archive file was touched. One job hit the 1,000 MB cap: a whole-table lake read of the 1h bars. The lake is now read one symbol at a time.
- **allperp moved during the premise.** The desk's allperp collector refreshed data/research/allperp at 02:40 UTC, after the first count. So the premise freezes the crypto daily panel as data/research/crytrait/panel_daily.parquet (396,430 rows, 783 perps, sha256 daa3908a…). Its bars all close by 2026-12-29 00:00 UTC. The run refuses any other file (RB-1).

## RB-1 reproductions (all pass)

| check | result |
|---|---|
| a. H-W1 (R-VOL-1, the pooled weekend multiplier behind the desk's weekend calls), `studies.weekend_study` + `verdicts.h_w1` at H-W1's run time | clean_holdout median rv_ratio 0.8178811, 83.3 % below 1, 18 weekends: **exact**. llm_in_sample 0.77329 / 324 weekends against the recorded 0.77347 / 326. This is OLDREAD's documented allowed failure: H-W1 predates the first repo commit |
| b. TRT-SIGBIAS (the parent trait number, whose method this programme follows), from SIGAUD's daily table with `sigaud.run.half_table` and `sigaud.stats.partial_spearman` | partial rho 0.343171 (439 coins) IS and 0.511627 (494) HO, permutation p 1e-4: equal to res_sigbias.json. `crytrait.common.trait_test` gives the same rho |
| c. D-ALLPERP-PIT (ideation13) with this module's raw loader | 424 coins (99 closed) in both IS halves; 541 / 579 per IS half; 0 in either HO half: **exact**. All 424 are crypto (370 blank type, 54 innovation) |

## Panel QA and the TradFi trap

- **allperp holds TradFi perps.** Of 1,127 perps, 341 are TradFi: 259 stocks, 70 ETFs, 8 commodities and 4 forex. A market-hours instrument has a mechanical weekend ratio near zero, and that ratio is trivially "persistent". With the lowered holdout floor, every type and no burn-in, 628 units would qualify in the holdout, against 494 on the crypto panel. The panel keeps only crypto types ('' and 'innovation': 786 perps, 783 with daily bars). Neither the ideation nor D-ALLPERP-PIT separated the types. D-ALLPERP-PIT's in-sample 424 was all crypto only because TradFi perps listed after June.
- **Rows.** Returns are log close-to-close between consecutive days. Bars opening within 7 days of launch_ms are dropped (2,718 rows: listing-day partial bars and price discovery), and so is a closed perp's last, partial bar. 396,430 crypto rows remain, 2024-12-01 .. 2026-12-28. allperp has no gaps or filler bars (D-ALLPERP-PIT).
- **Weekend** = the UTC Saturday and Sunday of the bar's open.

## Floors, from counts only

- **TRT-WKND-COIN.** The ideation's 30 weekend / 60 weekday days per half cannot be met by any coin in a 3-month holdout half, which has 26 weekend days. Fixed rule, applied to every half: floor = min(spec floor, ceil(0.75 × the half's calendar count)).
  - IS halves (79 / 86 weekend days): 30 / 60 unchanged.
  - HO halves: **20 weekend / 50 weekday** (Jul-Sep) and **20 / 48** (Oct-Dec 28).
  - Holdout units by weekend floor: 16 → 494, 18 → 494, **20 → 494**, 22 → 487, 24 → 481, 26 → 476. The count is flat up to 20.
- **TRT-VR-COIN:** at least 120 returns per half. This is the ideation's floor; it is below 75 % of every half's 4h bars (1,638 / 1,638 IS; 552 / 473 HO).
- **The daily VR(5) arm:** min(120, 75 % of the half's days), so 69 / 67 in the HO halves.
- **The 1h arm:** 75 % of the half's calendar weekend and weekday hours.

## Counts (eligible coins in both halves of the segment)

| id / arm | llm_in_sample | clean_holdout |
|---|---|---|
| TRT-WKND-COIN (allperp crypto, registered floors) | **419** (98 closed; 157 younger than 180 days) | **494** (16 closed; 42 young) |
| the same at the ideation's floors | 419 | 0 |
| median weekend / weekday days per half | 78 / 195, 86 / 217 | 26 / 66, 26 / 63 |
| 1h arm (lake crypto 1h, 54 symbols) | 24 | 25 |
| TRT-VR-COIN, units = TRX C members on at least one bar of half 1 | **106** | **55** |
| TRX C, members at both halves' starts (the ideation's literal reading) | 17 | 23 |
| TRX C, every C symbol (ever-member universe) | 131 | 173 |
| daily VR(5) arm (allperp crypto) | 408 | 494 |

- **TRX C membership** is exactly 30 coins on every day from 2025-01-01. "Membership as of each half's start" would leave 17 / 23 units. So the registered universe is the coins that were members on at least one bar of half 1. That membership is known at the forecast origin (the end of half 1), so the selection is point-in-time. The ever-member universe is an arm, with its look-ahead disclosed.
- **The VR llm_in_sample halves** are 2025-01-01 .. 10-01 .. 2026-07-01. Point-in-time membership starts 2025-01-01; before it, only the 23 survivor majors are members. The holdout halves are 2026-07-01 .. 10-01 .. 12-18 20:00, C_4h's last bar.
- **The spec A arm** ("coins with an active spec A position share above the median") is void. Spec A trades exist for the 23 WS16 coins only, and no new trend simulation is run.

## Metric sanity (synthetic)

- **The weekend ratio's estimator.** The sampling sd of the per coin-half log ratio, with no true weekend effect, at the median counts:

| estimator | IS (iid t4) | HO (iid t4) | HO (GARCH-t5) |
|---|---|---|---|
| w_sq = ln(mean r² weekend / mean r² weekday) (the ideation's) | 0.39 / 0.37 | 0.60 / 0.59 | 0.46 / 0.46 |
| w_abs = 2 ln(mean \|r\| weekend / mean \|r\| weekday) | 0.27 / 0.25 | 0.47 / 0.46 | 0.40 / 0.40 |

  The rule was fixed before the simulation: w_abs becomes the primary iff the HO sd ratio under iid t(4) is at least 1.25. It is 1.29, so **the primary is w_abs**, the same variance ratio estimated from mean absolute returns. The ratio is 1.15 under GARCH-t5. w_sq is a registered arm. Both have a null mean within 0.03 of 0 at IS counts (w_sq −0.03 to −0.07 at HO counts).
- **The vol-level control for the weekend ratio** is the weekday level ln mean |r| on weekdays. An all-day level contains the weekend numerator. On 300 synthetic coins whose only trait is a weekend multiplier (base scales dispersed like real coins), the two controls give 0.790 and 0.791. The difference is immaterial, and the weekday level is the mechanically clean choice.
- **Lo-MacKinlay VR(6)** (overlapping, bias-corrected, heteroskedasticity-robust z*):
  - iid: 1.002;
  - AR(1) with phi 0.2: 1.3968 against the theory 1.3958;
  - a gap splits the q-sums (5 windows fewer, VR 1.3968);
  - z* under the null: sd 0.99 (600 returns, t4);
  - a constant or too-short series gives NaN.
- The trait test returns no rho below 10 units and survives a collinear control pair. Both weekend estimators give NaN on an empty side or a zero mean.

## Power (PS-1 e) and IP-1

- **Model.** Synthetic sampling sd of each trait at the counts, plus the ideation's in-sample per-coin reliability (0.4 for the weekend ratio, 0.5 for VR), fix the true trait sd. A true persistence of 0.5 (the ideation's) then shows as rho_obs = 0.5 √(rel₁ rel₂).
- **Rule.** Each segment needs rho ≥ 0.2 with a 90 % lower bound above 0.1 (VR: 0.05), with k = 3 controls.

| id / segment | n | reliability per half | rho_obs | power at rho_obs | power at an observed 0.2 / 0.3 |
|---|---|---|---|---|---|
| TRT-WKND-COIN IS | 419 | 0.39 / 0.42 | 0.20 | 0.50 | 0.50 / 0.98 |
| TRT-WKND-COIN HO | 494 | 0.17 / 0.18 | **0.087** | **0.007** | 0.50 / 0.99 |
| TRT-VR-COIN IS | 106 | 0.50 / 0.50 | 0.25 | 0.70 | 0.50 / 0.85 |
| TRT-VR-COIN HO | 55 | 0.23 / 0.21 | **0.11** | **0.19** | 0.40 / 0.69 |

- **What this means.**
  - Three-month holdout halves hold about a third of the in-sample days. If the ideation's reliability is right, even perfect persistence would show as an observed rho of about 0.17 in the weekend holdout, below the 0.2 bar.
  - So the holdout segment can pass only if the trait is much stronger than the ideation assumed. The two-segment "supports" is nearly out of reach by design, and an in-sample pass with an inconclusive holdout is the expected outcome under the ideation's own numbers.
  - The bars are kept as the ideation set them (TW-1: no re-tuning). The decision leans on the later reads.
- **IP-1.** Both holdout powers are below 0.5, so both later reads are registered with the block:
  - **TRT-WKND-COIN-L:** the trait over an 18-month predictor window (2025-07-01 .. 2027-01-01) persists into the forward window 2027-01-01 .. 07-01. allperp refreshed at the read; read on or after 2027-07-08. Power 0.38 at the attenuated effect (reliability 0.52 / 0.26) with about 494 units, 0.50 at an observed 0.2.
  - **TRT-VR-COIN-L:** the same windows on the lake's crypto 4h perps (25 symbols listed by 2026-11-01; survivors, disclosed). Power 0.32.

## Why this is not on the exhausted list

- **The exhausted cells are clock / calendar trading rules in liquid perps, and the weekend ratio or trendiness as weekly cross-sectional return predictors (IDEATION-13 EXH 6).** Neither id predicts a return or times a trade.
  - TRT-WKND-COIN asks whether a coin's own weekend variance, relative to its weekday variance, is a stable property. That is a risk-scaling input (a per-coin weekend multiplier on the desk sigma) built from the coin's own history, not an incremental conditioner.
  - TRT-VR-COIN asks whether autocorrelation at the daily horizon is a stable coin property.
- **Honest caveats.**
  - The weekend multiplier is itself a calendar effect in volatility. R-VOL-1 is a calendar vol rule, and this trait is a per-coin refinement of it.
  - A supported trait would feed a "risk use of a forecast". That category is LOW-YIELD in META3 (E6: 1 / 24).
  - Its prior is therefore the trait cap (0.15 for WKND; 0.10 for VR from analyst 0.30 / 3), not more.

## Fixed before registration (from these counts and synthetic checks)

- **Universe.** allperp crypto types only; TradFi excluded; closed perps included; 7-day listing burn-in; the frozen panel snapshot.
- **Floors.** HO weekend floors 20 / 20 and weekday floors 50 / 48; IS 30 / 60; VR at least 120 returns; the daily VR(5) arm 120 / 120 IS and 69 / 67 HO; the 1h arm 75 % of the hours.
- **TRT-WKND-COIN.** Primary w_abs (rule above); controls ln weekday mean |r|, ln mean turnover, ln mean age.
- **TRT-VR-COIN.**
  - Units: TRX C members on at least one bar of half 1.
  - Trait: ln VR(6) of 4h returns.
  - Controls: ln mean |r|, ln mean bar turnover, ln mean age.
  - VR halves: 2025-01-01 / 10-01 / 2026-07-01 IS and 2026-07-01 / 10-01 / 12-18 20:00 HO.
- **Later reads.** Both registered (IP-1), with windows 2025-07-01 / 2027-01-01 / 2027-07-01 and a read on or after 2027-07-08.
