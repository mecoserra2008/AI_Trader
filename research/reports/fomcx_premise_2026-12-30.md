# FOMCX premise D-FOMCX-P (2026-12-30): RB-1 reproductions, counts, PS-1(d) null simulations, IP-1 power

**Status.** Premise only, committed alone before registration. No event-day value of any FOMCX target was read: no FOMC-afternoon variance on ES / NQ, no FOMC-day open-to-close variance on the ETFs, no CPI-day implied variance in O6F's rows. The null simulations draw their pseudo-events from each event's own baseline or matched days, which are ordinary days. Programme FOMCX is IDEATION-17 2026-12-30f programme 2 (research/ideation/2026-12-30f_candidates.md, commit 50c62ed): REP-D2FOMC-ES (primary, replication), MEC-FOMCDAY-ETF (mechanical) and REP-IEV-CPI (replication), plus one IP-1 later read, REP-D2FOMC-ES-L.

**Code.** src/ai_trader/research/fomcx/ (common, data, design, stats, premise, run, later), frozen here. Offline tests in tests/test_fomcx.py (10, pass). Outputs go to data/research/fomcx/ (premise_a/b/c.json, premise.json with all 48 checks passing, sha256 pins of 12 inputs and 31 registered functions, a constants hash and the registered thresholds). Every job ran under the governor (`--mb 1000 --slots light --threads 1 --name fomcx`). The option history (data/research/options*, deribit_ticks) was never opened; `common.check_read` refuses those paths and any SPY file.

## 1. RB-1 reproductions (all exact)

| comparator | reproduced here | recorded |
|---|---|---|
| D2GATE AUD-D2-TAIL-FOMC, IS (bins.parquet through the frozen d2gate.stats.rule, B 10,000, same seed) | RR 13.858 [lb95 8.778, ub95 21.712], p 1.0e-4, 42 releases | identical (absolute differences < 1e-9) |
| same, HO | RR 8.000 [3.765, 11.600], p 0.0041, 4 releases | identical |
| D2GATE's matching (d2gate.common.baseline_days vs this programme's prev_same_weekday on the crypto UTC-day basis) | 222 releases compared | 0 mismatches |
| O6F H-O6F-1a (o6fomc.analyse.pricing / field / seg_stats on days_BTC / days_ETH) | IS n 50, mean IEV / w_bar 0.49306; HO n 4, 0.55720 | identical |
| O6F's matched days (o6fomc.events.matched_days vs common.o6f_matched) | 87 FOMC dates | 0 mismatches |
| TFSESSX D-EXT1H-QA (tfsessx.data.futures_flags) | ES: 13,737 raw bars, 10 at 17:00 ET, 24 off-grid, 9 defect dates, 1,295 removed, 12,442 kept; NQ: 13,736 / 9 / 24 / 10 / 1,294 / 12,442 | identical to premise_b.json |
| TFLONG used rows per era and kind (IVV, QQQ, DIA, IWM) | tflong.data.rows / used | identical to premise_c.json |

## 2. Calendar and counts

- **FOMC calendar.** 87 scheduled statements 2017-02 .. 2027-11, every one at 14:00 ET, every schedule known before the statement, all on NYSE trading days. FOMC on NYSE days per ETF era: **39 / 28 / 8 / 4** (2017-2021 / 2022-2025H1 / 2025H2-2026H1 / HO), the ideation's counts. ES / NQ span (2024-08-01 .. 2026-12-22): **15 IS / 4 HO**, as the ideation counted.
- **The QA variant.** 7 of the 15 IS FOMC days and 1 of the 4 HO days fall in a quarterly expiry week: 2024-09-18, 2024-12-18, 2025-03-19, 2025-06-18, 2025-09-17, 2026-03-18, 2026-06-17 and 2026-09-16. These are every March, June, September and December meeting, the ones with projections. TFSESSX removes every expiry week, so its rule alone would keep 8 IS and 3 HO events and lose every projection meeting. TFSESSX gave two reasons for the blanket rule, roll splices and contract interleaving. Its defect detector (open more than 0.25 % from the previous bar's close one hour apart) catches both inside a trade date, and it flagged all 9 / 10 interleaved dates. None of those defect bars sits at 14:00-16:00 ET on an FOMC day. A splice across the 17:00-18:00 ET break falls between trade dates, so it does not touch the bars measured here. **Registered primary:** TFSESSX's removals except the blanket expiry-week rule. Bars at 17:00 ET, off-grid bars, every trade date holding a defect bar and every early close are still removed. The premise checks that this removes a subset of TFSESSX's bars and that every extra date kept is an expiry-week date with no defect. **Registered arm:** TFSESSX's rule exactly ('strict'). The choice was made from counts and timestamps only.
- **Usable pairs, primary.** IS 15 events / 29 instrument pairs: NQ's 2025-09-17 is a defect date (interleaving on 09-16 evening, trade date 09-17), so only ES counts that day. HO 4 events / 8 pairs. Baselines are 8 per pair; the earliest event (2024-09-18) has 4, because the data start on 2024-08-01. Strict: IS 8 / 16, HO 3 / 6. ETF 1h arm: IS 15 / 30, HO 4 / 8.
- **ETF pairs.** 39 / 28 / 8 / 4 events x 4 ETFs, 4 baseline days each. The same weekday's previous 4 weeks are used only when they are event-free, non-early NYSE days with a used TFLONG row and a trailing scale. Before 2020 the calendar holds no CPI or NFP, so 2017-2019 baselines can include release days. That biases the 2017-2021 ratio toward 1 (conservative) and is disclosed.
- **REP-IEV-CPI coverage (a material shortfall).** O6F's day files hold only FOMC days and their matched days (384 BTC rows), not every day. Only 35 of the 95 CPI releases have an O6F row on BTC (Wednesday or Thursday CPIs within 4 weeks of a meeting). Of those, **8 fall in 2022-2023 and 14 in 2024-2026H1** (the ideation assumed 24 / 30), 11 in 2020-2021 (arm) and 2 in HO. ETH has 7 in E2 and 2 in HO. All have at least 2 matched days (mean 6.1). Rebuilding the missing CPI days would require O6F's builder, which reads the option history, and this programme does not open it. The test therefore runs on the calendar-selected subset. The selection is by date, not by outcome. The NFP arm (R40) cannot be computed: NFP falls on a Friday and no matched day is a Friday.

## 3. PS-1(d): the ideation's rules fail their own null, so the verdict rule is amended before registration

Pseudo-events were drawn from the real design: for each event, one of its baseline (matched) days becomes the 'event' and the others stay as baseline. This keeps the real calendar, fat tails, intraday profile and vol clustering. Each ideation rule was applied to 1,000 such draws, with bootstrap B 1,000.

| rule as in the ideation | pass under the null (want <= 5 %) | contradiction when the truth is the H1 boundary (want <= 5 %) | median null estimate |
|---|---|---|---|
| REP-D2FOMC-ES, raw r^2 (first pilot) | IS 0.5 %, HO 2.8 % | IS and HO above 5 %; injected RR 3 recovered at a median of 1.95 | IS 0.61, HO 0.93 |
| REP-D2FOMC-ES, vol-standardised | IS 1.7 %, HO 0.7 % | at RR 1.5: IS 9.3 %, HO 21.7 % | IS 0.86, HO 0.75 |
| MEC-FOMCDAY-ETF, raw oc^2 (first pilot) | 3.2 / 3.1 % (E1 / E2) | not recorded | E1 0.98, **E2 0.50** |
| MEC-FOMCDAY-ETF, vol-standardised | 2.2 / 3.3 / 6.7 % (E1 / E2 / HO) | (at 1.0) 13.8 / 13.2 / 17.9 % | 0.93 / 0.83 / 1.02 |
| REP-IEV-CPI, O6F's IEV / w_bar | 6.9 / 9.3 / 25.2 % (E1 / E2 / HO) | (at 0) 10.1 / 7.3 / 21.2 % | +0.021 / +0.024 (Jensen bias) |
| REP-IEV-CPI, ln w - mean ln w_matched | 6.8 / 8.2 / 25.2 % | 9.2 / 7.0 / 21.2 % | -0.004 / -0.002 |

Three findings follow, all from baseline days:

1. A few extreme baseline days dominate raw ratios of sums. April 2025 is the main case: Wednesday 2025-04-09 sits in the baselines of the May 2025 meeting. Under the null the median ratio was 0.50 in the ETF's 2022-2025H1 era. **Amendment 1 (house rule: vol-standardised):** each day value is divided by a scale known before the day. For ES / NQ that is the mean square of ln(C/O) over the kept 10:00-15:00 ET cash bars of the previous 5 NYSE days. For the ETFs it is the mean of oc^2 over the previous 20 used rows. The ideation's raw values remain arms ('raw', 'oc_raw').
2. O6F's IEV / w_bar is biased upward when the event day is exchangeable with its matched days, because of Jensen's inequality (+0.02 here). **Amendment 2:** the registered CPI metric is lev = ln w1(D) - mean ln w1(matched). It is unbiased under exchangeability (null mean -0.004 / -0.002) and close to IEV for small bumps (ln 1.15 = 0.14). O6F's IEV is an arm.
3. With 4-39 clusters and skewed values, percentile bootstrap bounds misstate both tails. False passes were up to 8 % at n 8-14; false contradictions were 9-22 % for ES at RR 1.5 and 13-18 % for the ETFs at 1.0. **Amendment 3 (calibrated design-null rule, as KILLSCALE's PS-1(d) amendment did):** in every segment the estimate is compared with the distribution of the same estimator over 20,000 pseudo-event draws from that segment's own baselines. A segment passes iff the estimate is above the 95th percentile of the null at the H0 boundary, which is RR 1.2 (and RR >= 1.5) for REP-D2FOMC-ES, 1.0 for MEC-FOMCDAY-ETF and 0 for REP-IEV-CPI. It fails iff the estimate is below the 5th percentile of the null at the H1 boundary (1.5; 1.0; 0). By construction both error rates are 5 % at the boundaries. The bootstrap bounds are reported beside it.

Registered thresholds (premise.json `thresholds`; the run recomputes them from the same seeds and must match exactly):

| id | segment | pass if estimate > | contradict if estimate < |
|---|---|---|---|
| REP-D2FOMC-ES (and RR >= 1.5) | IS / HO | 2.694 / 3.140 | 0.550 / 0.419 |
| MEC-FOMCDAY-ETF | 2017-21 / 2022-25H1 / 2025H2-26H1 (reported) / HO | 1.879 / 2.461 / 2.073 / 2.828 | 0.535 / 0.433 / 0.399 / 0.183 |
| REP-IEV-CPI (BTC, lev) | 2022-23 / 2024-26H1 / HO | 0.212 / 0.168 / 0.389 | -0.198 / -0.168 / -0.532 |

## 4. IP-1 power (calibrated rule, real designs, 20,000 draws)

| id | IS | HO | joint |
|---|---|---|---|
| REP-D2FOMC-ES at true RR 1.5 / 2 / 3 / 6 | 0.13 / 0.29 / **0.46** / 0.87 | 0.13 / 0.24 / **0.34** / 0.74 | **0.15** at RR 3 (ideation 0.40) |
| MEC-FOMCDAY-ETF at 1.4 / 1.6 / 2.0 | 2017-21: 0.22 / 0.34 / 0.50; 2022-25H1: 0.19 / 0.23 / 0.28 | 0.11 / 0.22 / 0.31 | **0.04** at 1.4 (ideation 0.30) |
| REP-IEV-CPI at a 15 / 30 / 50 % bump | 2022-23: 0.28 / 0.65 / 0.94; 2024-26H1: 0.39 / 0.82 / 0.99 | 0.20 / 0.38 / 0.57 | **0.11** at 15 % (ideation 0.55) |

None of the ideation's powers reproduce. META4 found ideation power about right on average but off by about 1.4x for a single id; here the gap is larger. The causes are fat-tailed day values, a strict calibrated rule and, for REP-IEV-CPI, the 8 / 14 CPI days that exist instead of 24 / 30. The strict arm has less power: at RR 3, 0.27 IS and 0.26 HO.

**IP-1 decision.** REP-D2FOMC-ES's holdout power is 0.34 at RR 3 (< 0.5), so the later read **REP-D2FOMC-ES-L** is registered: the 4 scheduled 2027 H1 statements (01-27, 03-17, 04-28, 06-09), read on or after 2027-07-06 with the same statistic and a calibrated rule built from its own baselines. It needs a user-approved append of ext ES / NQ 1h through 2027-06-30. yfinance keeps 730 days of 1h, so the append can wait, but it must never overwrite the 2024-08 .. 2025-01 bars on disk. No download was made. MEC-FOMCDAY-ETF's holdout power is 0.11, but a 2027 read of 4 or 8 meetings is the ideation's POW screen, so it gets no later read. REP-IEV-CPI's holdout power is 0.20, but its later read is impossible: the option history ends 2026-11, O6F builds no CPI rows, and a rebuild would open the history. Both reasons are stated in the block.

## 5. Kinds, priors, families

- Charter v4: prior = min(analyst / 1.5, cap). REP-D2FOMC-ES is a replication, 0.70 / 1.5 = **0.467**. The counter-reading is disclosed: its parent fails Sidak on 4 holdout releases, so a strict reading would price it as mechanical, 0.26. MEC-FOMCDAY-ETF is mechanical, 0.50 / 1.5 capped at **0.260**. REP-IEV-CPI is a replication, 0.65 / 1.5 = **0.433**. REP-D2FOMC-ES-L is a later read of a replication, **0.467**.
- Registry family labels: DESKAUD for REP-D2FOMC-ES, MEC-FOMCDAY-ETF, REP-D2FOMC-ES-L and D-FOMCX-P (ledger family FORECAST); O6FOMC for REP-IEV-CPI (ledger family OPTIONS). Both mappings are checked through ledger.family_of on origin's trials.yaml.
- SC-1: no return claim. tier3a_eligible is false everywhere.

## 6. Seen before writing (disclosed)

Every number in the D2GATE, O6FOMC, TFSESSX and TFLONG reports was seen before writing. In particular: AUD-D2-TAIL-FOMC's 13.9 / 8.0 (crypto 5m jumps in (+30, +90] min); O6F's 1.49x implied FOMC bump and its realised bump of +0.35 normal-day variances; TFSESSX's pooled ES / NQ hour profile, which mixes FOMC and normal afternoons; and TFLONG's G by era. Not seen: any FOMC-afternoon variance on ES / NQ, any FOMC-day open-to-close variance on an ETF, any CPI-day implied variance. The baseline days' values entered only the null simulations, as pseudo-events, and no summary of them was read except the null distribution's quantiles above. The premise's first pilot of part (c), run on raw values, printed only null and injected rates from pseudo-events; those runs are the source of the 'first pilot' rows in section 3.

## 7. Deviations from the ideation, all made before registration

1. The QA variant (section 2): the blanket expiry-week rule is replaced by the defect-date rule, and TFSESSX's exact rule is an arm.
2. Vol-standardised day values (amendment 1); the raw values are arms.
3. The CPI metric is lev rather than O6F's IEV (amendment 2); IEV is an arm.
4. The calibrated design-null verdict rule replaces the bootstrap bounds (amendment 3); the bounds are reported.
5. REP-IEV-CPI runs on 8 / 14 CPI days, not 24 / 30, because O6F's rows do not hold the others and the option history is not opened.
6. The perp arm of REP-D2FOMC-ES (QQQUSDT / NVDAUSDT in the HO) is dropped. It would need lake 1h reads for 4 events and adds nothing a verdict uses. The ETF 1h cash-bar arm (13:30-16:00 ET) is kept.

Nothing live changed: no config, crate, engine, gate, desk loop or process was touched, nothing was downloaded, and nothing was written to the lake.
