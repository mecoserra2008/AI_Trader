# FUNDTOT premise D-FUNDTOT-P (2026-12-30)

Programme FUNDTOT (IDEATION-15, research/ideation/2026-12-30d_candidates.md, programme 4; specs in cc10017) asks whether one funding decay constant fitted to the **total** realised funding (not the median) prices the total a payer pays on another venue and in other regimes (OSA-FPHI-TOTAL, primary; later read OSA-FPHI-TOTAL-L), and whether a rolling per-side funding term in trend E[R] beats the flat per-side mean (OSA-ERFUND-ROLL). FUNDDECAY's post hoc diagnostic is the reason: the median-calibrated phi 0.40 understates Bybit's total 1.41x (IS) / 1.60x (HO), and the desk's 0.85 overstates it (0.60 / 0.67). This is the premise step (charter v4 PS-1, PS-1(d), RB-1, IP-1), committed alone before the registration.

- **Seen before registering:** reproductions of published numbers, counts and mechanics known at the origin, null simulations of the registered metrics, two pilots on data already published (Bybit's totals at 0.40 from FUNDDECAY's post hoc diagnostic; V1CCOST's per-side-year funding means) and code pins. **No FUNDTOT statistic was computed:** no total-calibrated phi was fitted, no Binance realised funding was summed against a cost, no rolling-vs-flat funding comparison was made. The premise's Binance frame drops the realised columns; one QA check reads only their finiteness.
- **Inputs (read-only, hashed in premise.json):** FUNDDECAY's eligible Bybit panel (data/research/funddecay/eligible.parquet, sha256 7cc2eab9...; allperp manifest d4926bba..., unchanged since FUNDDECAY's premise), REPL-2b's Binance origins (repl2b/fread_bn_origins.parquet, 1fc231be...), FUNDDECAY's Deribit rows (dbt_rows.parquet, 56501409...), V1CCOST's per-trade funding (v1ccost/er_fund.parquet, 05ab664f...), TRENDCOST's erfc table (reproduction only) and the lake's Bybit funding (coverage counts for the later read).
- **Code:** src/ai_trader/research/fundtot/ (common, data, premise, run, later), frozen in this commit. Tests: tests/test_fundtot.py (10, offline, pass). The run code was exercised once on synthetic panels (outputs data/research/fundtot/smoke/) to catch code-path errors; no real outcome was read.
- **Runs:** every job under the governor (light slot, 1 thread, `--mb 800`, name fundtot). Nothing downloaded; no process, config, crate, engine, desk code, lake or archive file touched. **37 / 37 premise checks pass.**
- **Timing constraint:** the DATAOPS allperp collector rewrites data/research/allperp daily (last at 02:42 UTC today). The run checks the allperp manifest against this premise, so it must run before tomorrow's refresh.

## RB-1 reproductions (all exact)

| check | result |
|---|---|
| FUNDDECAY's Bybit panel | allperp manifest equal to FUNDDECAY's premise (1,127 files); eligible rows of BTCUSDT, WIFUSDT, ONDOUSDT and 1000PEPEUSDT rebuilt from raw allperp with FUNDDECAY's code equal the stored rows on every column used (307 rows) |
| OSA-FPHI-REFIT | phi_hat 0.40 refitted with FUNDDECAY's frozen `run.fit`; D(0.40) rows 19,927 IS / 7,141 HO; median ln(realised / cost) -0.00126 / -0.02385, equal to res_refit.json |
| FUNDDECAY's post hoc ratio of sums (the diagnostic this programme tests) | 0.85: 0.602 [0.529, 0.666] IS, 0.666 [0.637, 0.694] HO; 0.40: **1.409** [1.277, 1.530] IS, **1.604** [1.537, 1.674] HO; 4 h 1.405 / 1.498, 8 h 1.851 / 2.249; point estimates and the bootstrap intervals (same seed and draw order) equal posthoc_ratio_of_sums.json |
| H-REP-FREAD-BN (Binance run-rate overstatement) | 7D_LAST -1.1656 (n 19,372) / -1.3000 (3,059); 24H_LAST -0.6317 / -0.8078; n, median, ci90 and p_reg equal res_fread_bn.json |
| REPL-2b's Binance origins | BTCUSDT, ETHUSDT, 1000BONKUSDT (filler rows dropped) and DOGEUSDT rebuilt from the raw Binance funding files with the filler rule: 7,172 rows equal the stored rows on every column |
| Deribit (REP-DECAY-DBT) | eligible rows with a positive 0.85 cost 872 IS / 56 HO, equal to REP-DECAY-DBT's n |
| AUD-ER-FUND (V1CCOST) | n 4,597 / 344, mean F_R 0.0504 / 0.0185 R; per side longs +0.1175 / +0.0381 R, shorts -0.0111 / **-0.0015** R, equal to res_er.json |
| TRENDCOST's trailing-365 flat term | equals this module's rolling term on every row (4,878 rows with a value; max difference 1.1e-15) |

- **A rounding slip in a parent report:** V1CCOST's report prints the holdout short mean as -0.002 R; the stored value is -0.00148 (-0.001 at three decimals). Nothing depends on it. The first draft of this check used the printed 3-decimal values and failed on it; it now compares with the stored result exactly.

## D-BNFUND21-QA: Binance 2021-22 funding origins are usable for a total phi

Counts are known at the origin (no realised value). Segments: **EARLY** = 00:00 origins 2021-04-01 .. 2022-12-31 (the llm_in_sample verdict segment), **MID** = 2023-01-01 .. 2026-06-24 (an information arm: H-AUD-DECAY's sample period), **HO** = 2026-07-01 .. 2026-11-23 (repl2b's last origin with a full 7 days of prints).

| item | EARLY | MID | HO |
|---|---|---|---|
| origins (crypto) | 19,158 | 94,569 | 23,565 |
| decile extremes (fread mid-rank) | **3,333** (35 symbols) | 16,472 (166) | 3,162 (165) |
| excluded: interval switch / missing 7 d / missing 24 h / last 0 | 6 / 0 / 0 / 0 | 393 / 34 / 0 / 0 | 103 / 0 / 0 / 0 |
| eligible | 3,327 | 16,045 | 3,059 |
| **D(0.85)** (cost > 0 under 0.85) | **3,045** (35 symbols, 550 days; 2021 1,197, 2022 1,848) | 14,441 (164, 1,215) | **2,895** (165, 146) |
| top / bottom decile in D(0.85) | 838 / 2,207 | 5,705 / 8,736 | 1,400 / 1,495 |
| intervals in D(0.85) | all 8 h | 1 h 37, 4 h 5,282, 8 h 9,122 | 4 h 1,945, 8 h 950 |
| realised 24 h and 7 d finite on every eligible row | yes | yes | yes |

- **Tie rule.** The stored pct equals fread's mid-rank pct recomputed from raw on every EARLY origin, and the mid-rank flag gives exactly IDEATION-15's 3,333 extremes. A tie-inclusive flag (share of the window <= last) would give 7,433 (2.2x): runs of the 0.01 % default print would be flagged as top-decile extremes. The pilot count was right, and the flag is fread's.
- **Intervals and gaps.** Every EARLY symbol settled every 8 h; no gap above 8 h in the EARLY windows (raw series of all 35 symbols).
- **Payer sign.** On 177 symbols listed on both venues (75,652 symbol-days, 2024-12 .. 2026-11, days with |daily funding| >= 1 bp on both), Binance and Bybit daily funding agree in sign on a median 92 % of days (Spearman 0.69; every symbol above 70 %). Binance's sign convention is Bybit's: positive = longs pay. 72 % of EARLY origins have a positive last print (the 2021 bull).
- **No TradFi perp** in the Binance set (no metals or equities listed in the files).
- **Restated against the ideation:** 550 origin days in D(0.85), not 640 (640 is the calendar span).

## Other counts

- **Bybit (fit venue, FUNDDECAY's segments):** D(0.85) 25,882 IS rows (688 symbols, 481 days) and 8,699 HO rows (522, 174).
- **Lake (later read):** 55 crypto Bybit symbols, 54 with funding to 2026-12-29; their HO D(0.85) subset is 1,058 rows over 54 symbols and 171 days. The allperp collector refreshes Bybit funding for every perp daily, so at the July read the allperp files will probably qualify (>= 300 crypto perps reaching 2027-06-30).
- **Deribit:** 872 IS / 56 HO rows with a positive 0.85 cost.
- **Trend trades (OSA-ERFUND-ROLL):** usable trades (both terms defined, >= 30 same-side trades closed in the window) ERA1 2021-01 .. 2023-12: 1,996 (143 weeks, 970 longs; 27 without a term); ERA2 2024-01 .. 2026-06: 2,538 (127 weeks); HO 2026-07 .. 12-27: 344 (23 weeks).

## PS-1(d): the registered metrics on null simulations (all pass)

- **Ratio-of-sums bootstrap.** Each draw equals ln(sum num / sum den) over the concatenated drawn clusters (20 random cases).
- **AR(1) null with a known phi** (60 symbols x 520 days of 8 h prints, Student-t5 innovations, symbol-specific mean and scale; READAUD's origins, decile extremes, eligibility, D(0.85)). The total fit recovers phi 0.40, 0.65 and 0.85 exactly, and L at the true phi is -0.012 / -0.001 / -0.003. Selecting decile extremes does not bias the total, because the conditional mean of an AR(1) given the current print is what the decay sum prints; the 90-day mean's error is too small to matter.
- **Size at the band edge.** In worlds resampled from an AR(1) panel and scaled so the true ratio is exactly 1.25, the registered rule (both clusterings' intervals inside the band) passed in 0 of 120. It is conservative.
- **Contradiction.** phi 0.40 on a phi-0.85 world gives L = +1.36 (ratio 3.9), and the rule contradicts above the band.
- **Mixed persistence** (half the symbols at 0.5, half at 0.9): the total fit picks 0.80, the median fit 0.77; both sit between.
- **Tie rule on a Binance-like null** (50 / 70 / 90 % of prints at the 0.01 % default): the mid-rank flag keeps the extreme share at 16.5 %; a tie-inclusive flag gives 46.8 %.
- **OSA-ERFUND-ROLL on the real trade design** (er_fund's entries, exits, sides and weeks; F_R replaced). With a constant per-side mean and skewed noise, the rule passed in 0 of 60 worlds in every segment. The rolling term was "significantly worse" in 25-27 %, as it should be: with a constant mean, the full-history mean is the better estimator. The median L was -0.04 / +0.06 / +0.01. With a declining long mean (0.10 -> 0.01 R over 2020-2026) and that noise, the rule passed 5 / 13 / 2 % of the time; the noise was larger than the real data's.

## Design decisions fixed here (before registration; deviations from the ideation disclosed)

1. **Total fit on a fixed population.** phi_T = argmin over 0.01 .. 0.99 of |ln(sum s real24 / sum E(phi))| over Bybit IS D(0.85), FUNDDECAY's IS segment. Rows whose cost turns negative under phi stay in and enter the sum with their sign. This is the expected-cost view: every printed cost counts. FUNDDECAY's D(phi) population, the one its diagnostic used, is an arm. A grid-end phi_T is a failed tuning (TW-1).
2. **The verdict statistic** is L = ln(sum s real24 / sum E(phi_T)) on each Binance segment's D(0.85). It passes iff L is inside (ln 0.8, ln 1.25) and the 90 % intervals under **both** day-cluster and symbol-cluster bootstraps (B 2,000) lie inside the band (decisive p = the larger TOST p). It contradicts iff both intervals lie wholly outside the band on one side. The ideation used day clusters with a symbol companion. Totals are driven by a few persistent symbols, and EARLY has 35, so the symbol clustering decides too (FUNDDECAY's convention).
3. **Segments.** llm_in_sample = Binance EARLY (2021-04 .. 2022), clean_holdout = Binance HO (2026-07 .. 11), STD rule. Bybit HO is an arm, because its totals were seen at 0.40 and 0.85. Binance MID is an information arm: FUNDDECAY's Binance arm saw medians there, not totals.
4. **OSA-ERFUND-ROLL's loss is a mean loss.** TRENDCOST found that MAE rewards a median forecast, and funding R is skewed (median about 0.001 R, mean 0.05 R). Squared error per trade is the comparison here: d = (F_R - flat)^2 - (F_R - roll)^2. MAE is reported as a descriptive arm only.
5. **OSA-ERFUND-ROLL's terms.** roll = the same side's mean F_R over trades closed in (entry - 365 d, entry]. That is TRENDCOST's flat term, reproduced exactly. flat = the same side's mean over every trade closed by the entry: the expanding full-history mean, point in time. Both need >= 30 trades. A frozen IS per-side mean (V1CCOST's term) is a holdout arm.
6. **OSA-ERFUND-ROLL's calibration condition is on the point estimate.** The ideation required the 90 % interval of L = ln(sum F_R / sum roll) inside [0.67, 1.5]. At the real dispersion (per-trade sd 0.38 R IS, one trade at 16.7 R), that interval is wider than the band in every segment: pass_strict_band was 0 % in the pilot. The registered rule is therefore: L inside (ln 0.67, ln 1.5), mean d > 0 and the week-block bootstrap p_gain < 0.05 (decisive p = p_gain). It contradicts iff the interval of L lies wholly outside the band or the rolling term is significantly worse (p_worse < 0.05). The strict-band reading is reported.
7. **OSA-ERFUND-ROLL's segments.** Two IS eras, ERA1 (2021-2023) and ERA2 (2024-2026 H1), plus the holdout. llm_in_sample supports only if both eras pass, and contradicts if either contradicts. Stationary bootstrap of entry weeks, mean block 4 (AUD-ER-FUND's convention), with quarter-length blocks (13) as an arm. The ideation said "quarter-cluster intervals", but the holdout has two quarters, which cannot support a quarter-cluster bootstrap.
8. **Checks restated in the premise** (before any outcome, disclosed): the tie-null design (ties at the default print, where the inflation happens), and the constant-mean calibration tolerance (ln 1.1 -> ln 1.25, the window's noise).

## Pilot (IP-1; seen published data, disclosed)

**OSA-FPHI-TOTAL.** SE of L at phi 0.40 on Bybit designs matched to each Binance segment: random subsets of 35 symbols (EARLY) or 165 (HO), 200 draws each. Each draw takes the largest of the day-cluster delta SE, the symbol-cluster delta SE and the spread of L across subsets.

| scenario (venue drift of L at phi_T) | EARLY power (SE 0.108) | HO power (SE 0.056) | joint | contradiction power EARLY / HO |
|---|---|---|---|---|
| 0 | 0.33 | 0.98 | 0.32 | 0.000 / 0.000 |
| +-0.10 | 0.22 | 0.71 | 0.15 | 0.003 / 0.000 |
| +-0.20 | 0.06 | 0.11 | 0.01 | 0.03 / 0.02 |
| +0.168 (Binance HO median deviation at 0.40, FUNDDECAY arm) | 0.10 | 0.26 | 0.03 | 0.02 / 0.004 |
| +0.407 (Binance 2023-26 median deviation at 0.40) | 0.00 | 0.00 | 0.00 | 0.52 / 0.95 |

- **Stated:** half the mass at no venue drift, half at a Binance drift (+0.20 EARLY, +0.168 HO). Power: **EARLY 0.20, HO 0.62, joint 0.12.** The 35-symbol EARLY segment is the binding one, because its band window is only +-0.045 log wide at SE 0.108.
- **Later read OSA-FPHI-TOTAL-L.** On a refreshed allperp, HO-like design, power is 0.98 at no drift and 0.62 stated. On the lake fallback (54 symbols, SE 0.153) it is **0**: the 90 % interval cannot fit inside the band. The read depends on the allperp collector still running at 2027-07-01 (desk / DATAOPS).

**OSA-ERFUND-ROLL.** The pilot is the real design with F_R = the side-year mean (V1CCOST's per-year drag, published) plus within-side-year deviations resampled. Long side-year means are 2020 1.98 R, 2021 0.318, 2022 0.017, 2023 0.158, 2024 0.151, 2025 0.039 and 2026 0.019. Power of the registered rule over 100 worlds: **ERA1 0.17, ERA2 0.93, HO 0.73; joint 0.08.** ERA1 binds: 2020's 1.98 R year sits in ERA1's early rolling windows, so the rolling term overstates there (point estimate inside the band in 34 % of worlds). The gain is detected in 81 / 100 / 100 % of worlds. HO power 0.73 >= 0.5, so IP-1 requires no later read for this id. The ideation's strict band would have power 0 in every segment.

## Priors (charter v4: own structural, cap 0.20; prior = min(analyst / 1.5, cap))

- **OSA-FPHI-TOTAL: analyst 0.25 -> 0.167.** The ideation's 0.45 fell for three reasons. FUNDDECAY's Binance arm saw medians at 0.40 deviating by +0.41 / +0.17 where Bybit's are about 0. Binance's 2021-22 funding was more persistent. The 35-symbol EARLY segment's power is low.
- **OSA-ERFUND-ROLL: analyst 0.25 -> 0.167.** The ideation's 0.35 fell because the pilot's seen side-year means put 2020's extreme year inside ERA1's rolling windows.
- **OSA-FPHI-TOTAL-L: analyst 0.40 -> 0.267, capped 0.200.** Bybit is the fit venue, so this is a later-regime read on the same venue.

## Pins

`later.PINS` holds the sha256 of 29 functions plus one constants string: READAUD's origins, features and eligible; desk.decay_cost; FUNDDECAY's decay_sum, eligibility and the lake / allperp builders; and this module's fit, bootstrap, band rule, panel and later-read functions. The later read refuses to run before 2027-07-01, before the premise passed, or when a pin changed (unless run with `--allow-changed`, which records each change as a deviation). The premise checked that the pins equal the code.
