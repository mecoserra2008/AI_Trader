# STRESSCORR: tests of a stress-hour fix for the live same-bet correlation rule, of stress correlation as a coin trait, and of H-AUD-CORR on Binance (2026-12-30)

- **Commits:** premise D-STRESSCORR-P 9f57f47 (19 / 19 checks; report `stresscorr_premise_2026-12-30.md`); registration 092a6a4 (block STRESSCORR); results this commit. Programme: IDEATION-14 2026-12-30c programme 3 (9cedd84).
- **Data:** Bybit 1h perps including stopped ones (`casclong/by1h`, 775 files, 2024-12-01 .. 2026-12-18) and Binance 1h perps (`casclong/bn1h` plus refresh, 180 files, 2021-01 .. 2026-12-27).
- **Stress hour (H-AUD-CORR's definition):** a BTC hour whose |r| is at or above the 90 % quantile of the previous 2,160 h. It is read from the lake's Bybit BTC series, which equals by1h's BTC.
- **Run conditions:** under the governor (light, 1 thread, `--mb 1200`). The three tests took 98 s together. Outputs in `data/research/stresscorr/` (< 10 MB). Nothing downloaded. No lake write, and no config, crate, engine, desk loop or process touched.

## Verdicts

| id | role | IS (llm_in_sample) | HO (clean_holdout) | overall | key numbers (IS / HO) | N |
|---|---|---|---|---|---|---|
| **OSA-CORR-STRESS** | primary, own-history structural vs alternative (prior 0.167) | **contradicts** | inconclusive | **contradicts** | mean per-origin Spearman gain of the 2,160 h stress-hour estimator over the live 720 h rule **-0.030** (ub95 -0.012; block p 0.995) / **+0.005** (90 % [-0.015, +0.027]; p 0.37). Mean Spearman with the outcome: S 0.623 vs L 0.653 / 0.646 vs 0.642. 0.7-cut misclassification L 0.579 -> S 0.292 / 0.493 -> 0.346 (the 25 % clause passes; see below) | 61 / 19 origins; 31,156 / 9,540 coin-origins |
| TRT-STRESSCORR | trait (0.150) | inconclusive | inconclusive | **inconclusive** | u-space partial Spearman **0.144** (boot p10 0.084, perm p 0.001) / **0.143** (p10 0.082, perm p 0.001); Fisher lb90 0.082 / 0.083, ub95 0.22 / 0.22 | 459 / 486 coins |
| **REP-CORRST-BN** | replication (0.200) | **supports** | **supports** | **supports** | Binance share of non-btc_beta coins with next-720 h stress correlation > 0.7: **0.725** (NW lb95 0.671, boot p5 0.678) / **0.485** (0.357, 0.367); Bybit parent 0.859 / 0.717 | 10,960 / 2,956 rows; 258 / 20 origins; 171 / 166 symbols |
| D-STRESSCORR-0 | premise | — | — | descriptive | 19 / 19 checks; RB-1 exact (see the premise report) | — |

**Multiple testing.**
- **Holm over the two secondaries** (decisive p): REP 0.0010, TRT 0.18. Over all three: REP 0.0015.
- **REP's p is at the bootstrap floor.** Its decisive p of 0.0005 is the floor of 2,000 draws; the analytic companion p is 9.2e-6.
- **Sidak:**

  | REP-CORRST-BN | at FORECAST (1,541 trials) | at PROGRAM (13,834 trials) |
  |---|---|---|
  | on the bootstrap p | 0.54 (uninformative at the floor) | 0.999 |
  | on the analytic p | 0.014 | 0.12 |

- TRT and OSA are 1.0 under Sidak. No DSR: none of these is a Sharpe claim. tier3a false and tier3a_eligible false for every id.

## 1. OSA-CORR-STRESS: the stress-hour estimator does not rank stress co-movers better

- **The ranking is worse in sample and no better in the holdout.** A coin's trailing stress-hour correlation (2,160 h) ranks its next-720 h stress correlation worse than the live 720 h all-hour correlation in sample (-0.030, upper bound below 0, contradicts). In the holdout it is level with it (+0.005, inconclusive).
- **The decomposition says why:**
  - A longer all-hour window ranks slightly better than 720 h: +0.004 IS and +0.014 HO (p 0.06).
  - Stress conditioning at equal window is worse: S vs the 2,160 h all-hour correlation -0.034 IS (ub95 -0.016) and -0.010 HO (ub95 +0.0001 bootstrap / +0.0009 HAC).
  - Stress hours add sampling noise (about 230 of 2,160 hours) and no ranking information beyond ordinary co-movement. The 1,440 h stress arm is worse still (-0.034 / -0.007).
- **The misclassification clause passes, but it is a level effect, not information:**
  - The stress-hour label is inflated by the same Forbes-Rigobon mechanics as the outcome (median BTC stress-variance ratio 6.8-7.8x). So it calls far more coins btc_beta: 50 % / 47 % of coin-origins switch status (break-even bar 10 %).
  - That lowers the misclassification against a stress-hour outcome (0.579 -> 0.292 IS, 0.493 -> 0.346 HO) while ranking worse.
  - After the Forbes-Rigobon adjustment only 3.2 % / 1.3 % of coin-origins have outcome correlation above 0.7, so the 0.7 cut on stress-hour correlations measures the artefact.
- **The other arms agree:**
  - Non-btc_beta coins only: -0.013 / +0.009.
  - Binance (same statistic, Binance clock): -0.053 IS (ub95 -0.028) / -0.019 HO (ub95 -0.0001 / +0.001).
  - The sector-median arm (-0.39 / -0.38) is degenerate. A sector median takes about 10 values, so it cannot rank coins inside a sector, and coins missing from sectors.yaml drop out. It is not evidence.

## 2. TRT-STRESSCORR: a small coin-level stress component, below the registered bar

- **A real but small persistence.** After residualising u(stress corr) on u(all-hour corr) and sigma, turnover and age, the half-to-half partial is 0.14 in both segments. The permutation p is 0.001, so the sign is real, but the value is below the registered 0.2 and the lower 10 % bound is 0.08 (bar 0.1). Not contradicted: ub95 is 0.22.
- **Most of the apparent persistence is the all-hour correlation.** Without the all-hour control the partial is 0.57 / 0.38. With the Fisher-z quadratic control, which the premise showed is biased upward under constant beta, it is 0.16 / 0.19. Sector dummies change nothing (0.146 / 0.146).
- **Size is small.** Across the half-1 residual's quintiles, the half-2 stress-minus-all-hour gap differs by 0.02 correlation units (top 0.208 vs bottom 0.190 IS; 0.205 vs 0.180 HO).
- **On Binance the component is zero:** -0.07 (96 coins), +0.04 (159), and -0.12 on the long 2021-2026 halves (40).
- **About half of the coins below 0.7 all-hour have stress correlation above 0.7 in the next half** (52 % / 54 %).
- **Reading:** stress co-movement is mostly a market state plus each coin's ordinary beta. A coin-specific stress component exists on Bybit but is too small to license per-coin exceptions.

## 3. REP-CORRST-BN: H-AUD-CORR replicates on Binance, smaller

- **The rule's miss is venue-general.** On Binance, 72.5 % (IS) and 48.5 % (HO) of the coins the live rule calls 'not btc_beta' have stress-hour correlation above 0.7 in the next 720 h, against 0.86 / 0.72 on Bybit. As META3 expects, the replicated effect is smaller, but it is far above the 0.30 bar in both segments.
- **The same artefact caveat applies.** After GATEAUD's post hoc Forbes-Rigobon reading only 1.8 % / 0.5 % exceed 0.7 (Bybit 4 % / 3 %).
- **The useful number is the co-stop rate.** Non-btc_beta coins fall more than 2 sd together with BTC at **0.63x / 0.62x** the rate of btc_beta coins on Binance (Bybit 0.76x / 0.77x). btc_beta coins exceed 0.7 in stress 96 % of the time on Binance (97-99 % on Bybit).

## Reproductions and premise (summary)

- **Live rule and H-AUD-CORR.** The live same-bet correlation reproduced to 6.7e-15 on 9 / 9 corr_cache rows on lake and by1h bars. H-AUD-CORR rebuilt exactly (0.8593 / 0.7175, all 5,929 rows). stresscorr's builders equal gateaud's.
- **D-STRESS-HRS:**
  - BTC stress hours per half: 456 / 934 / 174 / 337 under H-AUD-CORR's definition (used).
  - The ideation's proxy is reproduced exactly at 207 / 514 / 100 / 142, and 98.7 % of its hours are inside the H-AUD-CORR set.
  - The Binance and Bybit clocks agree (Jaccard 0.962).
- **Panel QA** (overlaps D-BN1H-QA, which another agent runs for VOVREP; computed independently here): by1h has 9 invalid bars in 9.3 M. bn1h has 0.33 % filler-run bars, and its 7 refresh files equal their main files on every overlapping bar.
- **The u transform is what keeps the trait test honest.** Under constant beta it makes stress-correlation persistence vanish exactly: a Fisher-z control left a spurious 0.42 on synthetic data, u left 0.016.

## Mistakes and deviations

- **Before the premise commit (no statistic involved):**
  - `frozen_pins` first crashed (a variable used before assignment); fixed.
  - The pilot-count check was demoted to informational before part c ran, because the pilot's script is not in the repo. It then reproduced exactly anyway.
- **The sector-median arm of OSA-CORR-STRESS was badly designed.** A sector-level predictor cannot rank coins within a sector, so its Spearman comparison is degenerate. It is reported but carries no weight. A within-sector design would be a new arm.
- **Registered deviations from the ideation:**
  - OSA's 'Fisher companion' became a Newey-West t on the per-origin differences (a Fisher z is for one correlation).
  - REP's IS starts 2021-04-05, after Binance BTC's stress burn-in.
  - TRT residualises in u space rather than on raw correlations.
- **The power pilot was optimistic for the ranking clause.** The HO 0.90 assumed a true gain of +0.05; the truth was near 0 or negative. The placebo's negative mean (-0.044 / -0.031) was disclosed before registering and pointed the same way.

## What the desk / user should do (USER decisions; nothing applied)

| result | decision | change made |
|---|---|---|
| OSA-CORR-STRESS contradicts | **Do not replace the same-bet estimator with a stress-hour correlation.** It ranks next-month stress co-movement no better, and its lower misclassification is the Forbes-Rigobon level effect. If a fix for the stress miss is wanted, the blunt one is what the evidence supports: treat all crypto as one bet in stress (cluster cap), sized by the co-stop ratio of 0.62-0.77 on two venues. A longer all-hour window (2,160 h ranked slightly better, HO p 0.06) would need its own id | none |
| TRT-STRESSCORR inconclusive | No per-coin stress label in at-risk (IDEATION-14 section 10 required both TRT and OSA to support). The coin-specific component is real on Bybit but small (partial 0.14; 0.02 correlation units across quintiles) and absent on Binance | none |
| REP-CORRST-BN supports | The rule's stress miss is venue-general (Binance 0.73 / 0.49). A server package on another venue can cite two venues for the co-stop ratio; the artefact caveat stands | none |
| (carried) | GATEAUD's open item: config/sectors.yaml files BTCUSDT under 'meme', so 11 meme coins are the same bet as BTC by sector. Still unchanged | none |

No later reads: IP-1 was not triggered (stated HO powers >= 0.5). A 2027 re-read would need a by1h refresh (IDEATION-14 data gap 4) and a new id.
