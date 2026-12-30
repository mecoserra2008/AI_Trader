# XREGCRY premise D-XREGCRY-P (2026-12-30)

Programme XREGCRY (IDEATION-15, research/ideation/2026-12-30d_candidates.md, programme 6; specs in cc10017) asks two cross-regime questions on Binance USD-M 1h perps since 2021:
- **REP-USHRVAR-XR** (programme primary, trait across regimes): is a coin's share of daily realised variance in NYSE cash hours (TRT-USHRVAR-CRY's statistic, which supported within 2026 on Bybit at 0.337 / 0.304) still its own when 2021-22 predicts 2024-07 .. 2026-06, and when 2025-07 .. 2026-06 predicts 2026-07 .. 12-27?
- **OSA-CORR-2160** (post hoc re-test, cap 0.03): does a 2,160 h all-hour correlation rank next-720 h stress co-movement better than the live 720 h same-bet window on Binance? STRESSCORR's decomposition arm found +0.004 IS / +0.014 HO on Bybit (HO p 0.06).

This is the charter v4 premise step (PS-1, PS-1(d), RB-1, IP-1), committed alone before the registration.

- **Seen before registering:** reproductions of published numbers, counts and mechanics known at each origin, null simulations of both registered metrics, and code pins. **No XREGCRY statistic was computed on real data:** no coin's cash-hour share was compared across blocks, no partial of the share was computed on Binance or lake bars, and no 2,160 h vs 720 h ranking gain was computed against a Binance outcome. The premise's OSA frames were built without the target (the stress-hour outcome column is NaN in them).
- **Inputs (read-only, sha256 in premise.json):** bn1h and its 7 refresh files (manifests pinned), VOVREP's frozen bn_daily.parquet (the controls), CRYSESS's stored tables and results, STRESSCORR's stored rows and results, GATEAUD's stored H-AUD-CORR rows, the lake (Bybit LAST 1h for the lake-coin arm; instruments for listing times), data/live/corr_cache.json.
- **Code:** src/ai_trader/research/xregcry/ (common, data, premise, run, later), frozen in this commit with 77 sha256 pins (functions of this module and of every parent function it calls, the constants, the derived tables, the bn1h manifests). `xregcry.run.gate` refuses to run if a pin changed. Tests: tests/test_xregcry.py (12, offline, synthetic; pass).
- **Runs:** every job under the governor (light slot, 1 thread, `--mb 1000`, name xregcry; peak 648 MB). Outputs in data/research/xregcry/ (8 MB). Nothing downloaded; no lake, config, crate, engine, desk loop or process touched. **44 / 44 premise checks pass.**

## Disclosures before registering

1. **STRESSCORR's run already computed a Binance window-length arm and left it in a git-ignored file.** Its Binance arm of OSA-CORR-STRESS (data/research/stresscorr/res_osa.json, key binance_arm / arms / 'L2160_vs_L (window length)') holds the 2,160 h vs 720 h gain on bn1h for origins 2021-04-05 .. 2026-05-25 (rows kept only where the stress-hour predictor also existed, so in practice from mid-2021) and 2026-07-06 .. 11-23. STRESSCORR's report never mentioned it, and the results file records only Binance's primary arm. This premise listed that file's keys and did not read the values. OSA-CORR-2160's design differs only in its row filter (L, L2160 and Y finite, without the stress predictor) and its HO end (11-16), so the stored number is close to the registered one. After the run it will be compared with the registered statistic and labelled post hoc.
2. **CRYSESS's stored Binance day table already holds the 2021-22 share inputs** (its calendar lacked the 2021-24H1 holidays). CRYSESS ran only TRT-USOPEN-CRY on Binance. No one has computed a Binance cash-hour share partial, and this premise did not either.
3. **Row R2 overlaps TRT-USHRVAR-CRY's holdout.** Its target block (2026-07 .. 12-27) covers the same months as the parent's Bybit holdout halves (0.304, seen), and CRYSESS found the same coin's Binance and Bybit open-hour |z| agree at 0.99. R2 is a design change (IS block predicting the HO block) more than new information. Row R1 (2021-22 predicting 2024-26) is the genuinely new cross-regime test.
4. **D-COSTOP-ERA is not part of this block.** The ideation lists it under XREGCRY, but KILLFUT registered and ran it (7aadd27, recorded at 09:16 UTC; its block says XREGCRY must not register it again). Its result row was seen while checking the registry. The first draft of this module's code carried a D-COSTOP-ERA step and per-era row counts; both were removed before any era statistic was computed.
5. **The OSA break-even read is predictor-only and was computed here:** 16.8 % (IS) and 8.3 % (HO) of coin-origins change same-bet status at 0.7 between the 720 h and the 2,160 h window (bar 10 %). It does not depend on any outcome.

## RB-1 reproductions (all exact)

| check | result |
|---|---|
| TRT-USHRVAR-CRY (CRYSESS's frozen `run.ushrvar_segment` on its stored, sha-checked tables, registered seeds) | 0.3366369 IS (n 429) / 0.3037112 HO (n 490); bootstrap P*(rho <= 0.1) 0.0005 / 0.0005; Fisher 3.1e-7 / 2.7e-6; same units; all five arms equal res_ushrvar.json |
| STRESSCORR's Bybit window-length arm (frozen `run.osa_segment` on its stored rows) | mean gain +0.004116 IS (61 origins; decisive p 0.278) / +0.014381 HO (19; p 0.0587); primary -0.0301 / +0.0046; equal to res_osa.json |
| REP-CORRST-BN rebuilt from raw bn1h (STRESSCORR's panel, GATEAUD's `classify_all` / `outcomes`, STRESSCORR's `rep_segment`) | share 0.725456 IS (10,960 rows, 171 symbols) / 0.485453 HO (2,956, 166); co-stop ratio 0.6295 / 0.6164; decisive p and bootstrap bounds equal; the rebuilt rows equal STRESSCORR's stored rep_rows.parquet frame for frame |
| H-AUD-CORR (GATEAUD's stored rows) | 0.859330 / 0.717460; co-stop 0.7579 / 0.7741 |
| The live same-bet rule | 9 / 9 crypto corr_cache.json rows reproduced from the lake with `gateaud.corr.corr_at`; max difference 6.7e-15 |
| This module's OSA row builder vs `stresscorr.data.osa_rows` (Binance panel, 12 origins from 2021-07-05 to 2026-11-16, without the target) | 1,044 rows; L, L2160, all-hour outcome and kY identical (max difference 0), stress-pair counts identical |
| This module's day tables vs CRYSESS's days_bn | every one of 74,616 rows from 2024-07 equal on every column; 32,245 earlier non-early-close rows equal; the 1,256 rows only CRYSESS has fall on the 33 NYSE holidays of 2021-01 .. 2024-06 its calendar did not carry; 154 early-close rows differ only in the early flag and the cash bars |

## Calendar extended to 2020-2027

- **Holidays** equal features.seasonality.NYSE_HOLIDAYS over 2020-2027 (including observed days: 2021-12-24, 2022-06-20, 2022-12-26, 2023-01-02) and CRYSESS's list from 2024-07. The labels equal crysess.common.labels on every hour of 2024-07 .. 2027-12, and the 2026 open bars equal tftrait.data.open_flags.
- **Early closes (13:00 ET)** added from the NYSE schedules: 2021-11-26, 2022-11-25, 2023-07-03, 2023-11-24 (and 2020-11-27, 2020-12-24). No repo source lists early closes before 2024, so these four dates are checked only by rule (the day after Thanksgiving; the day before Independence Day or Christmas when it is a weekday and not itself a holiday). An early-close day is excluded from the share either way.
- **Spot checks** (15, all pass): EST / EDT open bars at 14:00 / 13:00 UTC across the 2021, 2022 and 2023 switches; Good Friday 2021; the observed holidays above; 2021-12-31 open; 2022-01-01 (Saturday) closed. NYSE days per year: 252, 251, 250, 252, 250, 251 (2021-2026).

## Panels and counts

- **bn1h:** 180 files, 3,870,647 bars after the refresh merge (2021-01-01 .. 2026-12-27 23:00); 12,617 bars (0.33 %) in filler runs of >= 3 h are removed. All 12,617 sit in the six coins D-BN1H-QA named (LIT 7,815, ICP 2,486, AIA 947, PUMPFUN 639, AERGO 470, BNX 260); those six are excluded from REP-USHRVAR-XR. No TradFi perp and no pegged token is in bn1h. The refresh files equal their main files on every overlapping bar. bn1h is survivor-selected (VOVREP).
- **Coins with NYSE-day rows per year:** 32 (2021), 38 (2022), 47, 64, 155, 173 (2026).
- **REP-USHRVAR-XR units** (CRYSESS's eligibility: >= 30 full daily origins, positive turnover and age, >= 30 valid open bars, >= 30 full NYSE days, finite controls; plus the ideation's floors of 2,000 / 1,000 valid bars per block):

| | R1 (llm_in_sample): 2021-01 .. 2022-12 -> 2024-07 .. 2026-06 | R2 (clean_holdout): 2025-07 .. 2026-06 -> 2026-07 .. 12-27 |
|---|---|---|
| units | **33** | **153** |
| median full NYSE days per block | 491 / 494 | 247 / 122 |
| median valid bars per block | 17,153 / 17,520 | 8,760 / 4,320 |
| with the six filler coins (arm) | 36 | 157 |
| Asia-open bar arm | 33 | 153 |
| lake arm (Bybit LAST 1h, 20 coins with bars before 2023) | 20 | 20 |

  The ideation counted 36 / 163 units at a bar floor alone; the filler-coin exclusion and CRYSESS's day and origin floors give 33 / 153.
- **OSA-CORR-2160** (rows with L, L2160 and >= 30 stress pairs in the outcome window; >= 20 coins per origin; target-free counts): IS 245 origins (2021-07-05 .. 2026-05-25), 15,513 coin-origins, 171 symbols, median 46 coins per origin (29 .. 161); by era 71 (2021-07 .. 2022), 105 (2023-24), 69 (2025-26H1). HO 19 origins (2026-07-06 .. 11-16), 3,110 coin-origins, 167 symbols, median 164 coins.
- **BTC stress hours on Binance** (H-AUD-CORR's definition): 677 (2021), 782, 958, 978, 869, 958. The ideation's pilot had 614 for 2021; its count started later in 2021. The other years agree.
- **Later read universe (OSA-CORR-2160-L):** the lake carries Bybit LAST 1h for 53 crypto perps in December 2026, all with bars before 2026-12-05 (>= 720 h of history at 2027-01-04 if they keep trading). 22 Monday origins 2027-01-04 .. 05-31.

## Design fixed here (before registration)

- **REP-USHRVAR-XR statistic:** TRT-USHRVAR-CRY's u = mean over full NYSE days (all 24 bars valid, not an early close) of the six us_cash bars' (10:00 .. 15:00 ET opens) share of the day's squared 1h log returns, on the house 1h path, run through CRYSESS's frozen half statistics and test (partial Spearman of within-block OLS residuals; coin bootstrap with residuals refitted per draw, 2,000; permutation p, 10,000; Fisher companion).
- **Controls:** the parent's [mean ln s24, ln turnover, ln age, open-hour mean |z|] plus the coin-block's mean |z| over its other valid bars ('other', the coin's general |z| scale). The parent's exact four controls are a registered arm. Why 'other' (PS-1(d), below): with a common intraday profile, a coin with fatter tails has a lower mean daily share (the biggest hour dominates the day), and tail shape is a persistent coin trait (VOVREP). Without 'other' the constant-share null gives a small positive partial.
- **Rule** (the ideation's bars, CRYSESS's code): a row passes iff rho >= 0.2 and the bootstrap P*(rho* <= 0.1) < 0.10; it fails iff the bootstrap p95 and the Fisher ub95 are both below 0.1. SIGAUD's segment logic: R1 is llm_in_sample, R2 clean_holdout.
- **Controls source:** VOVREP's bn_daily (listing = the earlier of the first bn1h bar and the Bybit listing). For coins listed before 2021, the age is counted from that earlier date, so the 2021-22 block's age control is truncated for old coins. Disclosed; age is a control, not the target.
- **OSA-CORR-2160 statistic:** per Monday origin, Spearman across coins of L2160 with the next-720 h stress-hour correlation Y minus that of the live L (719 returns of the 720 bars before the origin, >= 300); coins with L, L2160 and Y finite; >= 20 coins. Test: STRESSCORR's `mean_test` (circular block bootstrap over origins in time order, block min(8, n // 4), 2,000 draws; Newey-West companion). **Decisive p = the larger of the block-bootstrap and HAC p**, not the ideation's iid week-cluster p: consecutive origins' 720 h outcome windows overlap by three weeks, so iid week resampling is anti-conservative. The iid week p is reported. Contradicts iff the larger one-sided 95 % upper bound is below 0.
- **The Forbes-Rigobon-adjusted outcome is not an arm:** within an origin the adjustment uses one variance ratio for every coin and is monotone, so it leaves every per-origin Spearman unchanged (checked).
- **HO origins** end 2026-11-16, as the ideation states, although bn1h would allow 11-23.

## PS-1(d): the registered metrics on null simulations (all pass)

- **REP-USHRVAR-XR, constant-share null** (200 worlds per row on the real designs: 33 coins x 491 / 494 full days; 153 coins x 247 / 122 days). Every coin shares one intraday variance profile. Each coin has a persistent vol level and a persistent Student-t tail (df 3 .. 10, cross-block correlation 0.8), daily vol shocks and a turnover correlated with vol.

  | controls | R1 mean rho (sd) | R1 P(pass) | R2 mean rho (sd) | R2 P(pass) | R2 P(fail) |
  |---|---|---|---|---|---|
  | **registered (with 'other')** | **+0.002** (0.18) | 0.015 | **-0.005** (0.08) | 0.00 | 0.32 |
  | parent's four | +0.031 | 0.035 | +0.014 | 0.00 | 0.25 |
  | sigma, turnover, age only | +0.031 | 0.04 | +0.007 | 0.00 | 0.28 |

  The tail channel is small (+0.03), and the 'other' control removes it. A planted share trait (cash-hour multiplier sd 0.10, persistence 0.7) gives mean rho 0.47 / 0.39 and passes in 75 % / 100 % of worlds. A flat profile gives a share of 0.25 on average whatever the tails (unit test).
- **OSA-CORR-2160** (the real Binance design: real BTC returns, stress clock, listing and missingness pattern; simulated coin returns r = beta x r_btc + noise):

  | world | IS mean gain | HO mean gain | IS SE (HAC) | HO SE | P(pass) IS / HO / both | P(contradict) IS / HO |
  |---|---|---|---|---|---|---|
  | homogeneous betas (no cross-sectional information; 20 worlds) | -0.002 | +0.006 | 0.014 | 0.023 | 0 / 0.15 / **0** | 0.10 / 0.10 |
  | constant heterogeneous betas (3) | +0.008 | +0.014 | 0.001 | 0.002 | 1 / 1 | 0 / 0 |
  | betas drifting with a 300 h half-life (3) | -0.151 | -0.139 | 0.015 | 0.025 | 0 / 0 | 1 / 1 |

  The mean gain shows no bias at no information. The HO segment alone passed in 3 of 20 null worlds against a nominal 5 % (binomial P(>= 3) = 0.08 at 5 %): with 19 overlapping origins its size may run above nominal. A holdout support needs the in-sample segment to support too (SIGAUD's segment logic), and no null world passed both. The longer window wins when betas are stable and loses badly when they drift, so the test can go either way.
- **Hand checks:** the share on a hand day table (0.5714 exactly), the rule cases of the mean test, and Forbes-Rigobon rank invariance.

## Power (IP-1, from this premise)

- **REP-USHRVAR-XR** (k = 5 controls; Fisher SE of z 0.206 R1 / 0.086 R2). Stated true observed rho: 0.21 for R1 (the ideation's, after a two-year gap) and 0.225 for R2 (2/3 of the parent's 0.337).

  | | stated | rho 0.2 | 0.3 | 0.337 | 0.4 | rho for power 0.8 |
  |---|---|---|---|---|---|---|
  | R1 (n 33) | **0.23** | 0.22 | 0.40 | 0.47 | 0.61 | 0.50 |
  | R2 (n 153) | **0.59** | 0.47 | 0.88 | 0.95 | 0.99 | 0.28 |

  Joint 0.14. R2's holdout power is at least 0.5, so IP-1 asks for no later read.
- **OSA-CORR-2160.** The stated SE scales STRESSCORR's published Bybit per-origin dispersion of the same difference (sd 0.035 IS / 0.027 HO with about 510 coins per origin; reproduced above) to Binance's coins per origin and origins, with Bybit's own HAC inflation: **0.0107 IS, 0.0153 HO.** The simulations bound it: 0.014 / 0.023 in the homogeneous null (an upper bound: the two Spearmans are nearly independent there) and 0.001 / 0.002 in the constant-beta world (a lower bound).

  | true gain | IS | HO | joint |
  |---|---|---|---|
  | **0.01 (the ideation's; stated)** | **0.24** | **0.16** | 0.04 |
  | 2/3 of Bybit's (0.0027 / 0.0096) | 0.08 | 0.15 | 0.01 |
  | Bybit's (0.0041 / 0.0144) | 0.10 | 0.24 | 0.02 |

  The ideation's 0.30 assumed an SE of about 0.006; Binance's fewer coins per origin before 2025 roughly double it.
- **IP-1:** OSA-CORR-2160's stated holdout power (0.16) is below 0.5, so **OSA-CORR-2160-L** is registered with the block. It runs the frozen statistic on the lake's Bybit crypto 1h perps, 22 Monday origins 2027-01-04 .. 05-31, and reads on or after 2027-07-06. Its power is about 0.11 at a gain of 0.01 (SE 0.025 from 53 coins). It is a protocol read, nearly uninformative at that size; a refreshed by1h or bn1h panel would be a new id.

## Priors (charter v4)

- REP-USHRVAR-XR: trait across regimes, min(0.40 / 1.5, 0.15) = **0.150**.
- OSA-CORR-2160 and OSA-CORR-2160-L: post hoc re-test, min(0.45 / 3, 0.03) = **0.030**.
- Families: TRAIT and DESKAUD both map to FORECAST under ledger.family_of on origin's trials.yaml (checked). tier3a_eligible is false for every id: none is a trading claim.

## Mistakes and corrections before registration

- **D-COSTOP-ERA was in the first code draft.** KILLFUT had already registered and run it. The step and its per-era row counts were removed before any era statistic was computed, and the premise was rerun.
- **The first OSA power draft used the homogeneous null's SE (0.014 / 0.023) as the stated SE.** That world has no cross-sectional signal, so it overstates the noise of a difference between two highly correlated Spearmans. It was replaced, before registration, by the Bybit-scaled SE (0.011 / 0.015), and the null SE is kept as an upper bound. The stated power moved from 0.18 / 0.11 to 0.24 / 0.16.
- **A QA expectation was demoted to information before it first ran:** "the six filler coins are the top filler symbols" (it holds: they hold all 12,617 filler bars).
