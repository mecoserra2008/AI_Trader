# D2FINE premise (D-D2FINE-P): BTC 5m coverage of the FOMC +60 to +120 minute window, D2SCOPE reproduced, and the null behaviour of the registered rule

2026-12-30. IDEATION-19 (2026-12-30h, 08671d6) programme 7, charter v4. Code `src/ai_trader/research/d2fine/` (common, data, stats, premise, run, later, record), outputs `data/research/d2fine/premise*.json`, tests `tests/test_d2fine.py` (offline). Every job ran under the governor (light slot, 800 MB, 1 thread). **36 / 36 checks pass (all_pass True).** This premise is committed alone, before registration and before any D2FINE statistic.

No target value was read. The 5m panel ran with every FOMC-date value of the windows A (+60 .. +90 min), B (+90 .. +120), PC (+30 .. +60) and PL (+120 .. +180) replaced by a sentinel (validity kept, value never read). RB-1 needed the FOMC-day 15:00 ET hour (H15 = +60 .. +120, D2SCOPE's target bar, already seen in D2SCOPE's report) aggregated from 5m; step b read that hour only and printed only pooled ratios and agreement statistics. It cannot split the hour into A and B.

**Schedule note.** IDEATION-19 says its programmes start after 2027-01-01 02:00 UTC. The desk launched D2FINE on 2026-12-30 with a hard stop at 20:15 UTC, before the BiG360 scanner window. This is disclosed and changes nothing in the design.

## 1. Data and coverage (step a)

- Bybit linear BTCUSDT 5m LAST bars (the 5m file holds BTCUSDT only), read one year at a time with Lake.read_asof: 682,771 bars, 2020-04-01T00:00:00Z .. 2026-09-27T17:30:00Z. **The file starts 2020-04-01, not 2020-01-01**, so 2020-01-29 has no bars and 2020-04-29 has bars but too few baseline Wednesdays on the grid.
- FOMC rows: all at 14:00 ET. FOMC days with every 5m bar from +60 to +120 min, per year 2020 .. 2026: 6 / 8 / 8 / 8 / 8 / 8 / 6, which equals the ideation's pilot.

| segment | meetings in window | with a pair (A / B / PC / PL) | without a pair | baselines complete (min / median of 8) |
|---|---|---|---|---|
| E1 | 23 | 21 / 21 / 21 / 21 | 2020-01-29, 2020-04-29 | 0 / 8 |
| E2 | 12 | 12 / 12 / 12 / 12 | - | 8 / 8 |
| E3 | 16 | 16 / 16 / 16 / 16 | - | 8 / 8 |
| HO | 2 | 2 / 2 / 2 / 2 | - | 8 / 8 |

E1 is 2020-04 .. 2022-12 here (the ideation's 2020-22 era), E2 2023-01 .. 2024-06, E3 2024-07 .. 2026-06, HO 2026-07-01 .. 2026-09-27 (the 5m file ends then, so the holdout has 2 meetings: 2026-07-29 and 09-16). **IS meetings with a pair in both windows: 49** (the ideation said 50). Placebo pool: 78 months, median 15 event-free Tuesday .. Friday days a month; 2,370 grid days have both windows complete.

Later read's source (flow_1m, Bybit linear BTCUSDT, presence only on non-FOMC days): 5m bars rebuilt from complete 1m rows 2026-11-07T17:50:00Z .. 2026-12-29T23:50:00Z; **31 of 52 days (60%) have both windows complete.** The collector stops when the laptop sleeps. With about 60 % coverage, 8 meetings in 2027 would give roughly 5 usable meetings, so the later read's minimum is set at 5.

## 2. RB-1 reproductions (step b)

- **D2SCOPE REP-D2FOMC-BN1H rebuilt from frozen code (d2scope.data / premise / stats, 180 bn1h coins), to 1e-9:** IS 2.169 (stored 2.169), E1 2.391 / E2 3.361 / E3 1.840 (stored 2.391 / 3.361 / 1.840), HO 1.859 (stored 1.859).
- **D2SCOPE's 15:00 ET bar for BTC alone**, with D2SCOPE's matching and cap on the 44 meetings both venues carry: bn1h (frozen loader) IS 2.828, HO 9.564; Bybit 5m aggregated to the hour IS 2.815, HO 9.891. |log ratio| IS 0.005 (check < 0.10). On 2,049 non-FOMC days the absolute 15:00 ET hour returns of the two venues correlate 0.9986. Per meeting, the absolute hour returns differ by 1.5 bp at the median and 9.8 bp at most. The BTC-only bn1h figure is new as a number, but it is part of D2SCOPE's seen pooled target, so it is disclosed as seen.
- **5m -> 1h aggregation equal to the lake's Bybit 1h bars** (first 5m open = 1h open, last 5m close = 1h close, 1e-9): exact on 0.99764 of complete hours. Per year (complete / exact): 2020 6,600 / 6,600; 2021 8,760 / 8,626; 2022 8,760 / 8,760; 2023 8,760 / 8,760; 2024 8,784 / 8,784; 2025 8,760 / 8,760; 2026 6,473 / 6,473.
  - **Check amended before registration (disclosed).** The first run's check required exactness on at least 99.9 % of hours and failed at 99.7645%. Every open matches. The 134 mismatches are closes off by up to 0.13 %, scattered about twice a day over 2021-02-03 .. 2021-04-10 and nowhere else. That is a run in the exchange's kline history, where the 1h and 5m files disagree; it is not the aggregation. The check now requires every mismatch to lie in that one run (with at least 99.7 % exact) and lists the design dates whose 14:00 .. 17:00 ET hours are touched: 2021-02-17 19:00 UTC (baseline); 2021-03-17 20:00 UTC (FOMC); 2021-04-07 19:00 UTC (baseline). On 2021-03-17 (EDT, statement 18:00 UTC) the 20:00 UTC hour is +120 .. +180, so only the PL arm can be affected, never A or B. The two baseline hours are both 19:00 UTC: on 2021-02-17 (EST) that is 0 .. +60, so it touches the PC arm only; on 2021-04-07 (EDT) it is +60 .. +120, so it touches one baseline day of A and B. In each case one hourly close differs between the two files. The 5m bars are the registered source and are used as they are.

## 3. PS-1(d): the registered rule on nulls with the real design (step c)

Design: every FOMC meeting is replaced by a random event-free Tuesday .. Friday of its calendar month (relgap.placebo), with its own 8 matched days. This keeps the real calendar, the real fat tails, the real intraday profile and the real vol state. Multipliers cA and cB scale the placebo-day values of A and B before the 50x cap. A and B use the same placebo days in each draw. 1000 reference draws at the boundaries (A at 1.2, B at 1.5) and 1000 tested draws per scenario.

**Rule amended before registration (TW-1, disclosed).** The ideation wrote the claim as 'ub90(RR_B) < 1.5 while lb90(RR_A) > 1.2' and did not say how the 90 % band is built. D2SCOPE's premise found its meeting-cluster percentile bootstrap miscalibrated. Here the literal percentile-bootstrap reading gives (150 draws each, 1,000 resamples):

| (cA, cB) | bootstrap rule pass | bootstrap rule contradict |
|---|---|---|
| 1.0/1.0 | 0.000 | 0.000 |
| 1.2/1.0 | 0.000 | 0.000 |
| 2.0/1.5 | 0.013 | 0.020 |
| 2.0/1.0 | 0.193 | 0.000 |
| 2.0/2.0 | 0.000 | 0.140 |

Bootstrap reading miscalibrated at a boundary (pass or contradict above 0.07): **False**. Whatever the outcome, the registered rule is the placebo-calibrated reading of the same band, RELGAP / D2SCOPE's construction: lb90(RR_A) > 1.2 iff RR_A is above the 95th percentile of placebo RR_A at 1.2; ub90(RR_B) < 1.5 iff RR_B is below the 5th percentile of placebo RR_B at 1.5; contradiction lb90(RR_B) > 1.5 iff RR_B is above the 95th percentile at 1.5. The bootstrap stays a companion.

Thresholds on the IS design (reference draws): A must exceed 1.656; B must fall below 0.929 to pass and above 1.962 to contradict. Placebo medians, A at c 1 / 1.2 / 1.5 / 2 / 3: 0.894 / 1.067 / 1.324 / 1.736 / 2.491; B: 0.918 / 1.097 / 1.361 / 1.789 / 2.616. The cap pulls the winsorised RR slightly below the true multiplier.

| (cA, cB) injected | IS pass | IS contradict | A clause | B clause | HO pass | HO contradict | later proxy pass |
|---|---|---|---|---|---|---|---|
| 1.0/1.0 | 0.000 | 0.001 | 0.005 | 0.523 | 0.000 | 0.000 | 0.000 |
| 1.2/1.0 | 0.004 | 0.001 | 0.041 | 0.523 | 0.000 | 0.000 | 0.002 |
| 1.2/1.2 | 0.000 | 0.003 | 0.041 | 0.260 | 0.000 | 0.007 | 0.001 |
| 1.5/1.0 | 0.035 | 0.001 | 0.185 | 0.523 | 0.000 | 0.000 | 0.019 |
| 2.0/1.0 | 0.193 | 0.001 | 0.555 | 0.523 | 0.000 | 0.000 | 0.057 |
| 3.0/1.0 | 0.467 | 0.001 | 0.937 | 0.523 | 0.007 | 0.000 | 0.160 |
| 2.0/1.2 | 0.067 | 0.003 | 0.555 | 0.260 | 0.000 | 0.007 | 0.026 |
| 1.5/1.5 | 0.000 | 0.043 | 0.185 | 0.045 | 0.000 | 0.053 | 0.003 |
| 2.0/1.5 | 0.003 | 0.043 | 0.555 | 0.045 | 0.000 | 0.053 | 0.008 |
| 3.0/1.5 | 0.034 | 0.043 | 0.937 | 0.045 | 0.000 | 0.053 | 0.037 |
| 2.0/2.0 | 0.000 | 0.326 | 0.555 | 0.000 | 0.000 | 0.155 | 0.002 |
| 2.0/3.0 | 0.000 | 0.898 | 0.555 | 0.000 | 0.000 | 0.420 | 0.000 |
| 3.0/3.0 | 0.000 | 0.898 | 0.937 | 0.000 | 0.000 | 0.420 | 0.000 |

Reading: matched-day draws (1, 1) pass 0.000; at A's boundary (1.2, 1) 0.004; at B's boundary (2, 1.5) 0.003 and (3, 1.5) 0.034. Contradiction at B = 1.5: 0.043. **Power (IP-1): pass 0.035 / 0.193 / 0.467 at (1.5, 1) / (2, 1) / (3, 1); contradiction 0.326 / 0.898 at B = 2 / 3.** The binding clause is B: with one asset and 49 meetings, showing that the +90 .. +120 ratio is below 1.5 requires the observed ratio to sit under the placebo 5th percentile at 1.5. The ideation's power figure was 0.40.

Holdout (2 meetings): pass 0.000 at (2, 1), 0.007 at (3, 1). That is below 0.5, so under IP-1 a later read is registered: MEC-D2FOMC-5M-L on the 8 FOMC meetings of 2027 from flow_1m. Its proxy power (8 meetings 2025-07 .. 2026-06 from the 5m file, which is optimistic given flow_1m's coverage) is 0.057 at (2, 1) and 0.160 at (3, 1).

## 4. Code checks and pins (step e)

Synthetic checks: the window RV and squared window return, invalid windows when a bar is missing, the 1m -> 5m rollup, the decision rule's four outcomes, the pairs toy, identical bootstrap resamples for A and B, the era map, and 14:00 ET across DST. 7 sha256 pins of the later read's code (d2fine common / data / stats; relgap data / placebo / common; d2gate common) are frozen in d2fine.later.PINS.

## 5. Checks

| check | pass |
|---|---|
| a:fomc_all_1400_et | True |
| a:file_range | True |
| a:bars_682771 | True |
| a:full_60_120_eq_ideation | True |
| a:IS_reach_min | True |
| a:HO_reach_min | True |
| a:masked | True |
| a:later_source_present | True |
| b:rb1_d2scope_IS | True |
| b:rb1_d2scope_E1 | True |
| b:rb1_d2scope_E2 | True |
| b:rb1_d2scope_E3 | True |
| b:rb1_d2scope_HO | True |
| b:rb1_btc_15et_cross_venue_within_10pct | True |
| b:rb1_btc_15et_corr_gt_0.98 | True |
| b:rb1_agg_5m_1h_exact_outside_2021_run | True |
| c:size_null_1_1 | True |
| c:size_boundary_A | True |
| c:size_boundary_B_2 | True |
| c:size_boundary_B_3 | True |
| c:contradict_size_at_1.5 | True |
| c:contradict_none_at_1 | True |
| e:rv_toy | True |
| e:r2_toy | True |
| e:missing_bar_invalid | True |
| e:rollup_5m | True |
| e:rollup_drops_incomplete | True |
| e:decide_pass | True |
| e:decide_a_weak | True |
| e:decide_b_high_contradicts | True |
| e:decide_b_mid | True |
| e:pairs_toy | True |
| e:boot_same_resamples | True |
| e:era_of | True |
| e:et_1400_dst | True |
| e:pins_frozen_match | True |

## 6. Design consequences for registration

- Primary: 5m realised variance (sum of squared 5m log returns) of A and B. The squared window return is an arm. Pairs: D2GATE matching, RELGAP's pair rule, 50x cap on the 56-day trailing median (FOMC dates left out), no warm-up. Pooled IS RR over 49 meetings; eras reported; HO 2 meetings.
- Decision: the calibrated rule above (2,000 reference draws in the registered run). Supports iff the A and B clauses both hold. Contradicts iff lb90(RR_B) > 1.5. Inconclusive otherwise, or with fewer than 30 IS meetings.
- Arms: PL (+120 .. +180), PC (+30 .. +60), A and B uncapped, A and B squared window returns, H15 squared hour return, per meeting, leave-one-meeting-out.
- Runs (disclosed): steps a and c first ran before the edit to data.agg_check_year (which adds the mismatch list for the amended check and does not touch the panel), then b, then e. After the edit and the re-pinning, a and c were rerun on the final code and gave the same numbers (identical power table and coverage); the committed outputs come from the final code. Seen in this premise and disclosed: BTC's FOMC-day 15:00 ET hour on both venues, pooled (2.83 IS; 9.6-9.9 on the 2 HO meetings both venues cover). It is the sum of A and B and cannot be split.
- Nothing was downloaded. No lake, config, crate, gate, engine or desk file was touched, and no process was started or stopped.
