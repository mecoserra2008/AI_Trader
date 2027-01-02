# TFFNQ premise D-TFFNQ-P: the CME Bitcoin TFF grid and the BTC_F-NQ_F beta series, TFFBTC and BTCNQ2 reproductions, a two-step concentration in asset managers' share, and surrogate-calibrated lines for the positioning-coupling slope (2027-01-02)

Programme TFFNQ (IDEATION-22, research/ideation/2027-01-02a_candidates.md, commit f450e59: section 6 item 12 MEC-TFF-AMTIE, section 1 PS-1(d) and RB-1 rows, section 8 row 9). Premise step only: **no slope of beta changes on positioning changes was computed on the real pairing.** The null worlds pair the real y with surrogate x, or surrogate y with the real x, so no real-pair statistic enters them.

- **Code.** `src/ai_trader/research/tffnq/` (common, data, stats, premise, run, later). Pins in `premise.json` (sha256[:16] of LF bytes): common f1740041f267c2d3, data 8d1867832337db47, stats d540ef76b3470d75, run 22d44eb2828827e5, later d1b3405acc7987af. Frozen parent code imported read-only: tffbtc (reader conventions, aaft, nw_ols, shift_offsets; pins equal to TFFBTC's premise.json) and btcnq2.data.daily (roll QA; pins equal to BTCNQ2's premise.json). The run refuses if any of these pins or the input hashes change. Tests `tests/test_tffnq.py` (7, offline, pass).
- **Inputs (sha256[:16]).** data/raw/cftc/gpe5-46if.parquet b9ed3da40d4de01e (TFFBTC's hash), cotx/raw BTC_F e0276e143b7920ed, NQ_F 0b118f5d8cc46be4, ES_F dca6539f292196bc.
- **Outputs.** `data/research/tffnq/premise*.json` (0.01 MB, git-ignored). **15 / 15 checks pass.**
- **Scope.** Every job ran under the governor (light slot, `--mb 800`, 1 thread), under a minute in all, at about 00:30 UTC. That is inside the BiG360 nightly window; these are light jobs, disclosed. Nothing was downloaded, and no lake, raw, config, crate, desk, engine, gate, loop or process was touched. SPY / SPYUSDT were not read.

## 1. Data on disk (no gap)

| item | value |
|---|---|
| CME Bitcoin TFF (133741) | 455 rows 2018-04-10 .. 2026-12-16; 454 weekly kept, 26 shutdown reports out (FEEDQA), **428 used**. By known (release) date: P1 132, P2 104, P3 79, P4 88, HO 25. The grid is identical to TFFBTC's frozen reader (reports, releases, W: max difference 0) |
| Nasdaq mini TFF (209742) | 1,072 rows 2006-06-13 .. 2026-12-16 (names `NASDAQ-100 STOCK INDEX (MINI)` to 2022-02-01, then `NASDAQ MINI`), 1,040 used: **on disk**, used as the equity-side placebo arm |
| E-mini S&P 500 TFF (13874A) | 1,072 rows 2006-06-13 .. 2026-12-16, 1,040 used: on disk (not needed by the primary) |
| cotx daily BTC_F / NQ_F / ES_F | common CME trade dates 2017-12-18 .. 2026-12-21 (the 2026-12-22 intraday rows are out): 2,267 rows, no gap over 5 days. BTCNQ2's roll QA removes the expiry-row and next-row returns: 217 BTC_F rows (last Friday of each month), 72 NQ_F / ES_F rows (quarterly third Fridays) |
| beta series | 63 common rows ending on the known date, at least 50 finite z pairs. The first finite value is on 2018-06-07; 2,150 rows are finite |

**No market the specification needs is missing.** The primary needs CME Bitcoin TFF and cotx BTC_F / NQ_F. The NQ and ES TFF rows are on disk, so no data gap is recorded and the programme is not narrowed.

## 2. The weekly series

- **Known date.** A report (Tuesday) is public on its release date R (Friday 15:30 ET, one business day later in holiday weeks; cotx_data.release_date). y and x for report k are both taken at R_k:
  - y_k = beta(R_k) - beta(R_j);
  - x_k = A_k - A_j, where A = asset managers' long contracts / open interest;
  - j is the usable report 91 +- 3 days earlier (nearest). Gaps in practice: 91 days on 379 changes, 90 on 2, 92 on 3.
- **Changes.** 359 IS (P1 101, P2 104, P3 79, P4 75) and 25 HO. The known dates run 2018-09-10 .. 2026-12-18.
- **The holdout overlaps in-sample data.** 14 of the 25 HO changes start from an IS report. With a 63-day beta and 13-week changes, a change made wholly of post-cutoff data needs about 26 weeks of holdout, and the holdout has 24. This is disclosed, and it is one reason the holdout carries little weight (section 5).
- **Levels (descriptive; the relationship was not computed).**
  - A by year (median): 2018 0.00, 2019 0.05, 2020 0.05, 2021 0.06, 2022 0.48, 2023 0.48, 2024 0.58, 2025 0.29, 2026 0.26.
  - Beta level by period (median): P1 0.13, P2 0.46, P3 0.26, P4 0.46. These are close to BTCEQ's printed yearly correlations (seen before).

## 3. Finding: asset managers' share moves in two steps

Two one-report changes in A stand far above the rest: **+0.248 on 2021-11-02** and **-0.270 on 2024-09-17**. The next largest is 0.115.
- **2021-10-19 .. 11-02: the launch of the first US futures-based Bitcoin ETF.** Asset-manager longs went from 839 to 4,807 contracts in two weeks, the footprint of ETF holdings that are classified as asset managers.
- **2024-09-10 .. 09-24: asset-manager longs fell from 18,196 to 9,233 contracts.** Four weeks later, dealer longs rose from 1,202 to 11,766 (2024-10-15). The pattern looks like a reclassification or an ETF restructuring, not a change in what risk-asset holders owned. It cannot be resolved from the file.
- **Concentration.** The 26 IS changes that span one of these two reports carry **73 % of x's IS sum of squares**. The largest 5 % of changes carry 56 %.
  - Without an amendment, the pooled slope would mostly measure what beta did around two dated events: effectively two observations, one of them probably an accounting change.
  - The null families keep x's real marginal exactly (AAFT) or its whole structure (shifts), so the lines stay calibrated. The problem is what the slope would mean, not its size.

## 4. RB-1 reproductions (frozen code)

| reproduction | result |
|---|---|
| **D-TFF-BTC's row counts** (tffbtc.data, stored premise_a.json) | exact: 455 raw rows (2018 39, 2019-23 52 each, 2024 53, 2025 52, 2026 51), 0 duplicate dates, 454 weekly kept, 26 shutdown reports, release - report 3 days on 359 / 6 on 87 / 7 on 7 / 2 on 1, 94 holiday-shifted, used by report date P1 133 / P2 104 / P3 78 / P4 89 / HO 24 |
| **OSA-COTR-BTC IS fit** (tffbtc.data.cotr_panel + stats.cotr_fit vs res_cotr.json) | exact: n 348, beta_c 0.21079, t 3.1070 |
| **MEC-TFFBTC-BASIS cells** (tffbtc.run.basis_cells on the frozen panel vs res_basis.json) | exact: pooled n 300, b +0.0589, CBB 90 % [-0.0723, +0.1937], t 0.723; HO n 19, b +0.6507, t 4.403 |
| **BTCNQ2's daily QA** (btcnq2.data.daily vs its premise_a.json) | exact: 2,267 rows, 0 gaps, roll rows 217 (BTC_F) / 72 (NQ_F) |
| parent pins | tffbtc and btcnq2 source files unchanged since their premises |

The ideation's RB-1 named D-TFF-BTC's row counts. TFFBTC's two stored verdict statistics and BTCNQ2's roll QA were reproduced as well.

## 5. PS-1(d): the rule on real-noise worlds

- **Statistic.** OLS slope b of y on x with an intercept; Bartlett HAC se at lag min(13, n // 3) (13 for the pooled and period cells, 8 for the HO's 25 changes); t = b / se.
- **Null families (IS).** Each family has 400 worlds, except shift (308, the full offset pool). Each world runs the pooled cell and the four period cells.
  - aaft_x: the real y against an AAFT phase-randomised surrogate of x.
  - aaft_y: an AAFT surrogate of y against the real x.
  - aaft_both: independent surrogates of both series.
  - shift_x: x circularly shifted by 26 .. 333 changes.
- **HO families.** The real HO y against a random IS block of x, against AAFT of the HO x, or both series as surrogates (400 each).
- **The bare rule (HAC t > 1.645, the ideation's 'slope > 0 with HAC') is liberal:**

  | | aaft_x | aaft_y | aaft_both | shift_x |
  |---|---|---|---|---|
  | pooled false pass | 8.5 % | 10.8 % | 8.8 % | 7.8 % |
  | pooled false contradiction | 8.3 % | 13.0 % | 10.3 % | 11.0 % |
  | period false pass | 11.5-19.3 % | 6.0-25.5 % | 13.3-16.0 % | 10.4-20.1 % |
  | period false contradiction | 8.8-16.3 % | 6.5-28.5 % | 15.7-19.3 % | 12.0-22.7 % |
  | HO false pass / contradiction | 26.8 / 15.3 % (IS block) | | 6.5 / 9.3 % | |

  Overlapping 13-week changes make Bartlett HAC errors too small, most of all in the short periods.
- **The ideation's line, read as one family's q95, is also liberal.** A q95 line taken from a single family and applied to another family's worlds falsely passes up to 7.5 % (the aaft_both line on aaft_y worlds; the aaft_x line on aaft_y, 7.25 %).
- **Registered lines.** Each line is the most conservative null quantile of t over the four families (HO: three), never looser than +-1.645. A cell passes iff b > 0 and t > its pass line, and contradicts iff b < 0 and t < its contradiction line.
  - pooled: pass t > 2.371, contradiction t < -2.598;
  - period contradiction lines: P1 -2.968, P2 -4.149, P3 -3.194, P4 -4.972 (pass lines 2.98 / 4.39 / 3.93 / 4.94, reported only);
  - HO: pass t > 4.428, contradiction t < -3.983.
- **Sizes after.**
  - Joint IS supports: 2.8 % (aaft_x), 5.0 % (aaft_y), 2.8 % (aaft_both), 4.9 % (shift).
  - IS contradicts: 0.8 / 2.8 / 1.5 / 5.2 %.
  - HO pass / contradiction: 5.0 / 5.0 % (block), 0.3 / 0.0 % (aaft_x), 0.3 / 1.3 % (aaft_both).
- **Power** (planted correlation rho on the real x, with AAFT- or shift-surrogate noise for y; the amended rule):

  | rho | 0.2 | 0.3 | 0.4 |
  |---|---|---|---|
  | IS joint rule | 0.45 | 0.67 | 0.85 |
  | HO (25 changes) | 0.03 | 0.04 | 0.10 |
  | later read, about 48 changes in 2027 | 0.18 | 0.22 | 0.34 |

  The ideation's 0.15 was a placeholder; the IS power is higher than it judged. HO power is below 0.5 at every effect, so IP-1 adds **MEC-TFF-AMTIE-L** (known dates in calendar 2027). Its lines come from disjoint IS blocks of 48 (y from one, x from another): pass t > 3.811, contradiction t < -3.835, sizes 5.0 / 5.0 % after (bare 20.0 / 19.3 %). **Its own power is low (0.22 at rho 0.3), disclosed.**

## 6. Family

TFFNQ takes TFFBTC's registry label **COTR**; `ledger.family_of('COTR')` on origin's trials.yaml gives **FORECAST**. n_trials: FORECAST 1,731, PROGRAM 14,078.

## 7. Amendments to the ideation (before registration; disclosed)

1. **Lines.** The ideation's 'slope > 0 with HAC, above the surrogate q95' becomes b > 0 and HAC t above the most conservative q95 over four null families, never looser than 1.645. The bare HAC rule falsely passed 7.8-10.8 % pooled and up to 25.5 % per period; a single-family q95 line falsely passed up to 7.5 % on another family's worlds. Period contradiction lines and HO lines come from the same families.
2. **Steps condition (section 3).** IS support also requires the pooled slope to stay positive on the 333 IS changes that do not span the two steps. A step is a one-report |change| of A above 0.20, a rule on positioning only, fixed before any y-x statistic.
   - The condition can only lower the size.
   - Power was computed with it in place.
   - A steps-out arm reports every cell without them.
3. **Known date, HAC lag and minimum counts.** Both series are taken at the release date. The ideation said 'ending on the known date' for y; x is fixed at the report. The HAC lag is min(13, n // 3). MIN_N is 200 pooled, 40 per period, 15 HO and 30 for the later read.
4. **Vol standardisation.** The beta is computed on BTCNQ2's z returns (each return over its trailing 60-row sd), which is the house rule. A raw-return beta is an arm. x stays in share units: the HAC t is scale-free.
5. **Roll gaps.** BTCNQ2's roll QA applies: the expiry-row and next-row returns of each future are removed, as the launcher asked.
6. **Later read added (IP-1).** MEC-TFF-AMTIE-L reads calendar 2027 on or after 2028-01-10.
   - It needs the weekly CFTC TFF refresh and the cotx BTC_F / NQ_F refresh through 2027.
   - **Both refreshes are user decisions.** Nothing is downloaded by this programme.
7. **D-id.** The ideation named no D-id for TFFNQ. This premise is recorded as **D-TFFNQ-P** (descriptive, DESKAUD).
