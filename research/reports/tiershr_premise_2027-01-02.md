# TIERSHR premise D-TIERSHR-P and D-TIERSTRICT-POWER: BKTIER replays exactly, the slope's lines are calibrated with room to spare, the replication needs a q975 line, and no stricter-arm design reaches power 0.25 (2027-01-02)

IDEATION-27 (2027-01-02f, 9f38253), programme 1 (TIERSHR), section 6 items 2, 5 and 12, section 7 rows 1-2, charter v4.

- **Code:** `src/ai_trader/research/tiershr/` (`common`, `premise`, `run`). `run` is frozen at this commit; its gate checks that premise.json passed and that bookx/streams.parquet's sha256 is unchanged. Tests: `tests/test_tiershr.py` (10 offline, synthetic; includes a check that the replication's read equals BKTIER's frozen `aud_read` at q95).
- **Output:** data/research/tiershr/premise_{rb1,counts,slope,rep,strict}.json and premise.json (not committed; each part under a minute; governor light slot, `--mb 700`, 1 thread).
- **Untouched:** nothing downloaded; nothing written to the lake, to bookx or to bktier. BKTIER's code (frozen at 6c042fb) is imported, not edited.
- **No observed statistic was computed.** The real forward Sharpes of the 2010-18 origins were never regressed on anything, and the selected books of those origins were never scored. Forward rows entered only demeaned (planted worlds, time-block widths) or through random and permuted selections. The only real forward numbers computed are BKTIER's printed 2019-25 ones (RB-1).

## 1. RB-1 (exact)

| check | result |
|---|---|
| sha256 of bookx/streams.parquet | 54d7badbf0b34857, as BKTIER and IDEATION-27 section 2 |
| BKTIER's 2019-07 origin | E 196, S 4, the four TRENDSR streams (LE, YAP4, ZN, ETF rates), identical list |
| BKTIER's pooled D over 2019-25 and every per-origin sr_S / sr_E / D | recomputed 1.9128529 vs stored 1.912853 (stored rounded to 6 dp); max abs diff over 21 per-origin numbers below 1e-6; every E, S and selected list equal |

## 2. Counts at the nine unprinted origins (IS side only)

| origin | eligible (BKTIER rule) | ideation's count | in the slope | tier-selected (R15s) | strict (R05s) | tier-only | families (effective) | IS Sharpe sd |
|---|---|---|---|---|---|---|---|---|
| 2010-07 | 84 | 88 | 83 | 5 | 3 | 2 | 3 (1.9) | 0.47 |
| 2011-07 | 157 | 158 | 154 | 11 | 4 | 7 | 4 (2.9) | 0.72 |
| 2012-07 | 162 | 163 | 162 | 12 | 1 | 11 | 4 (3.0) | 0.57 |
| 2013-07 | 177 | 178 | 177 | 18 | 3 | 15 | 4 (2.9) | 0.54 |
| 2014-07 | 179 | 180 | 179 | 17 | 8 | 9 | 4 (2.9) | 0.58 |
| 2015-07 | 190 | 191 | 190 | 8 | 2 | 6 | 5 (3.2) | 0.67 |
| 2016-07 | 192 | 193 | 192 | 12 | 5 | 7 | 5 (3.2) | 0.61 |
| 2017-07 | 195 | 196 | 195 | 16 | 5 | 11 | 5 (3.3) | 0.57 |
| 2018-07 | 195 | 196 | 195 | 16 | 7 | 9 | 5 (3.3) | 0.55 |

- **The ideation's counts are history-only.** On the 323-stream universe with only the 36-month history clause, the counts are exactly 88, 158, 163, 178, 180, 191, 193, 196, 196. BKTIER's rule also needs a trailing-365-day scalar (at least 20 finite rows), which drops 1-4 streams per origin. PORT|ext_carry (dropped in U') is not eligible at any of these origins.
- **Families:** TRENDSR (55-61), COTX (from 2011, 62-78), XTA (26-41), XSEQ (from 2015, 10-12), FUNDX (3). Only 3-5 families and 1.9-3.3 effective families per origin. Family clustering is therefore the binding noise source, and the family-clustered bootstrap has only 5 clusters.
- **Every selection is trend-like:** the tier picks TRENDSR, COTX and XTA streams only (115 selections in total).
- **IS Sharpe spread** (winsorised at +-3; at most one stream is clipped per origin): sd 0.47-0.72. The ideation assumed 0.4, so the slope is better identified than it expected.
- **Date units and basis:** the panel is a daily calendar (datetime64[us], 1996-06-28 .. 2026-12-22, one row per day). **No stream is weekday-only:** BOOKX books 0 on closed days, and the zero-fill / finite-row Sharpe ratio is 1.00 at every origin. So BKTIER's zero-filled scoring and BOOKX's IS estimator agree, and no mechanical haircut is planted in the slope. The slope uses the finite-row estimator on both sides regardless.
- **Design-time hindsight (disclosed):** every family was first registered 2026-11-27 .. 12-22 (D-BKTIER-DESIGN), after every IS history and forward window used here. A stream designed to look good on 2005-26 tends to have a positive IS and a positive forward Sharpe by construction. That inflates b, so a support (upper line below 0.50) is conservative, and the true haircut on new streams is likely larger. Per-family slopes are an arm.

## 3. MEC-TIER-SHRINK-1218: null families and calibration (PS-1(d))

**The rule.** b = mean over origins of the per-origin OLS slope. Four centred deviation families:

1. a family-clustered bootstrap, with families as clusters *across* origins (one multiset of families per draw, applied at every origin);
2. within-family permutation of s at each origin;
3. an origin bootstrap of the nine b_T;
4. a stationary block bootstrap (mean 60 days) of each origin's forward rows.

upper = b + max q95, lower = b + min q05. Supports iff upper < 0.50; contradicts iff lower > 0.50.

**Planted worlds.** Each origin's forward rows are demeaned per stream and block-resampled (60-day mean blocks, all streams jointly, so real cross-stream and family co-movement is kept). Each stream gets a Sharpe of b_true x s_i. Lines (1)-(3) are recomputed inside each world; line (4) uses the fixed width from the demeaned rows (q05 -0.163, q95 +0.176). 300 worlds x 200 draws. A second variant adds persistent effects unrelated to s (u = family N(0, 0.3^2) + stream N(0, 0.5^2), the same draw at every origin). This is the planted-persistence / regression-to-the-mean family: it makes b_T errors correlated across origins through the overlap of IS histories.

| world | b median | median upper line | supports | contradicts |
|---|---|---|---|---|
| b_true 0 | 0.003 | 0.21 | 0.94 | 0 |
| b_true 0.1 (BKTIER's shape) | 0.099 | 0.31 | 0.89 | 0 |
| b_true 0.3 | 0.31 | 0.53 | 0.43 | 0 |
| **b_true 0.5 (boundary)** | 0.51 | 0.73 | **0.003** | 0.013 |
| heterogeneity, b_true 0.1 | 0.096 | 0.36 | 0.75 | 0 |
| **heterogeneity, b_true 0.5** | 0.52 | 0.78 | **0.013** | 0.063 |

- **Calibrated at q95:** false support at the boundary is 0.3 % and 1.3 %, below 5 % in both variants. No fix needed.
- **Realistic power (x 0.5, DCHK22):** 0.45 at b_true 0.1 (0.375 with heterogeneity), 0.22 at 0.3, 0.47 at 0. The ideation's 0.19 is exceeded because the IS Sharpe spread is larger than assumed and forward windows are full years. Hindsight may also make the real residuals smaller than in these worlds.

## 4. REP-BOOKTIER-1218: BKTIER's families on the nine origins

Every origin has S >= 5, so none is dropped. The line families are BKTIER's premise block run on the nine origins: random, random-persistent and famperm on real data, the centred bootstrap's expected size, and in-world calibration. Real-data lines of the mean D: random q95 0.81, random-persistent 0.86, famperm 0.78 (q50 0.26-0.30: an equal-risk subset of the eligible set beats the full set by about 0.3 Sharpe by mix alone); bootstrap q95 0.49 (expected).

| world (400 draws) | q95 rule: supports | q975 rule: supports |
|---|---|---|
| k 0 (no persistence) | 0.035 | 0.0075 |
| **common drift** (every stream at the eligible-average IS Sharpe: no selection information) | **0.065** | **0.0225** |
| k 0.5 (power) | 0.81 | 0.70 |

**Premise fix (before registration).** BKTIER's q95 rule supports in 6.5 % of common-drift worlds on these origins, above 5 %. The registered rule uses q975 / q025 lines over the same four families, so false support is at most 2.3 %. The q95 reading is kept as an arm. tiershr.run.rep_read reproduces bktier.run.aud_read's computation with the line quantile as a parameter; a test checks equality with the frozen function at q95. Realistic power x 0.5: **0.35** at k = 0.5 (ideation 0.12).

## 5. D-TIERSTRICT-POWER: no design reaches 0.25

Groups at each origin: strict = p < 0.05 with a same-sign 6-month pseudo-holdout (R05s); tier-only = R15s minus R05s. Noise from the IS side only:

- sigma = within-stream sd of IS annual Sharpes, 0.98-1.16 on 2010-18;
- ICC = within family-year correlation of annual Sharpes, 0.04-0.38;
- rho_book = the two groups' daily-book correlation over the year before T, mean 0.40.

Power is for a 0.3 Sharpe difference against a z 2.1 line.

| design | SE | MDE (80 %) | power raw | x 0.5 |
|---|---|---|---|---|
| A: book Sharpe, paired daily, 2010-18 (9 years) | 0.37 | 1.07 | 0.10 | 0.05 |
| B: stream-level pooled, annual origins 2010-18 | 0.29 | 0.86 | 0.14 | 0.07 |
| C: stream-level pooled, monthly stagger 2010-18 (97 origins; PH-TIERSTRICT-1218's design) | 0.24 | 0.70 | **0.20** | 0.10 |
| D (arm): annual 2010-25 incl. BKTIER's seen origins | 0.24 | 0.70 | 0.20 | 0.10 |
| E (arm): monthly 2010-25 incl. seen origins | 0.20 | 0.58 | 0.29 | 0.14 |

Only arm E passes 0.25, and only raw. It rests on the seen half (2019-25, whose arms motivated the id), so it cannot carry a post hoc verdict. C's 2/3 overlap factor is optimistic. The strict group averages about 4 streams per origin on 2010-18 (one at 2012-07).

**PH-TIERSTRICT-1218 is therefore not launched** (the spec's advice). It is registered so the decision is on record, and recorded as not run. The cheaper decision stands: adopt the stricter arm or not by prior. Its cost is concentration, which the book's risk limits already bound.

## 6. Families, IP-1 and what is registered next

- **Families** (ledger.family_of on origin's trials.yaml): DESKAUD -> FORECAST (MEC-TIER-SHRINK-1218, REP-BOOKTIER-1218, the D-ids), BOOKX-1 -> TREND (PH-TIERSTRICT-1218).
- **IP-1:** every id here is llm_in_sample (forward windows end by 2019-06-30). No later read is registrable: bookx.forward marks only the 46 producible frozen-book streams of 322, and BKTIER's later-read power was 0.01. Disclosed rather than registered.
- **Priors (charter v4):** MEC 0.26 (mechanical cap), REP 0.20 (replication), PH 0.03 (post hoc).
- **D-SPOTLED-P** (SPOTLED premise 6d344fa) is registered in the same commit as a descriptive id; DIR-SPOTLED-F is not (research/reports/spotled_premise_2027-01-02.md).
