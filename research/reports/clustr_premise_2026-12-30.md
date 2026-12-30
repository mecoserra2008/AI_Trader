# CLUSTR premise (D-CLUS-P), 2026-12-30

IDEATION-19 2026-12-30h (research/ideation/2026-12-30h_candidates.md, commit 08671d6), programme 4 CLUSTR, charter v4. Ids: D-CLUS-P (this premise, descriptive), OSA-CLUS-SECT (primary, own structural vs alternative, prior 0.200) and OSA-FUTCLUS-CAP (own structural vs alternative, prior 0.200). Code: src/ai_trader/research/clustr/ (common, crypto, fut, premise, run, later, record); offline tests in tests/test_clustr.py (12, synthetic, all pass). Every job ran under the governor (light slot, --mb 1000, 1 thread). Outputs go to data/research/clustr/ (under 1 MB). Nothing was downloaded, nothing was written to the lake, and no config, crate, desk code, engine, gate, desk loop or process was touched. This premise computed no outcome-window statistic on real data: clusters, labels and pair counts use only data before each origin.

## 1. RB-1: REDATA reproduces

REP-SECT-BN's Delta was rebuilt with REDATA's frozen code (redata.sect.load_panel, era_blocks and era_stat on bn1h), and it matches data/research/redata/res_sect.json exactly, with identical origin and pair counts.

| era | Delta rebuilt | recorded | origins | pairs within / cross |
|---|---|---|---|---|
| E1 2021-22 | 0.060465 | 0.060465 | 96 | 995 / 5,633 |
| E2 2023-24H1 | 0.057651 | 0.057651 | 74 | 3,349 / 20,722 |
| E3 2024H2-26H1 | 0.049058 | 0.049058 | 101 | 6,891 / 49,373 |
| HO 2026-07 .. 12 | 0.032851 | 0.032851 | 21 | 3,887 / 26,135 |

## 2. Crypto design counts (no outcome computed)

The ideation's unit counts (bn1h coins with at least 2,000 bars) reproduce: 36 / 56 / 170 / 167. Of these, 28 / 42 / 66 / 66 carry a live label. The test uses REDATA's design: labelled coins with 720 h of history that the live rule does not already class as btc_beta.

| | E1 2021-22 | E2 2023-24H1 | E3 2024H2-26H1 | HO |
|---|---|---|---|---|
| month-start origins with at least 12 eligible coins | 9 of 24 | 16 of 18 | 23 of 24 | 5 of 5 |
| eligible coins per origin (mean) | 17.7 | 26.9 | 32.2 | 51.0 |
| label within pairs (sum over origins) | 196 | 843 | 1,592 | 898 |
| **k = 12 average-linkage within pairs (ideation)** | 107 | 1,772 | 5,376 | 4,113 |
| ratio to the labels | 0.55 | **2.10** | **3.38** | **4.58** |
| largest k = 12 cluster (median) / singletons (median) | 4 / 9 | 14.5 / 9.5 | 20 / 9 | 47 / 10 |
| budget-matched within pairs (amended rule) | 192 | 823 | 1,511 | 915 |
| ratio to the labels / median k | 0.98 / 10 | 0.98 / 16 | 0.95 / 18 | 1.02 / 29 |
| adjusted Rand, budget-matched clusters vs labels (median) | 0.24 | 0.12 | 0.10 | 0.07 |
| adjusted Rand, clusters month to month (median) | 0.13 | 0.20 | 0.23 | 0.32 |
| silhouette-best k (mode) and month-to-month changes | 4; 6 | 4; 7 | 4; 5 | 4; 0 |

Trailing clusters share little with the labels (adjusted Rand 0.07-0.24) and are unstable from month to month (0.13-0.32).

## 3. Futures design counts (no outcome computed)

Twenty-five cotx/raw futures files have data before 2005, which is the ideation's 25. The other files are excluded: BZ starts in 2007, RTY in 2017 and BTC_F in 2017; cocoa has no history; DX-Y.NYB is an index, not a futures file. Classes: rates 4, FX 6, metals 4, energy 2, equity index 3 and ags 6 (grains, softs and live cattle), giving 46 within-class pairs. The quarters per era are 40 (2006-15), 42 (2016-26H1) and 2 (HO, 2026Q3 and 2026Q4 to 12-22).

At the ideation's k = 6, average linkage puts 9-17 futures into one cluster plus singletons (mean 89.6 within pairs, 1.95x the classes'). The budget-matched cut gives 46.6 (k 8-11). Its median adjusted Rand against the classes is 0.45 (0.29 at k = 6), and 0.59 from year to year. The gap statistic chooses the maximum k (12) in 16 of 21 years because column-permuted references keep W rising. That arm is therefore degenerate and is kept for reporting only.

## 4. Amendments before registration (miscalibrations found by the premise)

1. **Budget-matched cut (both ids).** With average linkage cut at the fixed k (12 for crypto, 6 for futures), the clusters would block 2.1-4.6x the labels' pairs in crypto and about 2x the classes' pairs in futures. The pooled within-minus-cross Delta is not comparable across blocking budgets. A partition made of one giant cluster plus outlier singletons scores a Delta from the outliers' low correlation with everything, not from grouping common risk. At equal budget the comparison ranks the two blocked sets by their mean future residual correlation, which is the same-bet decision (the ideation's own break-even says 'a different set of a similar size').

   The registered rule therefore cuts the same average-linkage tree at the k whose within-pair count is closest to the labels' (classes') count at that origin (common.cut_matched; ties go to the larger k). This uses only the label counts and trailing data. The fixed k = 12 / 6 is kept as an arm.

   Simulated evidence: in the equal-skill crypto world, the fixed-k rule gave false contradictions 12 / 43 / 30 % (E2 / E3 / HO), against at most 5 % for the calibrated budget-matched rule. In the planted-classes futures world it gave D = -0.034 and contradicted in 100 % of F1 draws, against D = -0.0008 for the budget-matched rule.
2. **Calibrated multipliers (both ids).** Newey-West at lag 2 on 16-23 monthly origins under-covers. In the one-factor null, the simulated sd of D is 1.19-1.53x the mean SE. In an equal-skill world (blocks drifted from 30 % of the labels, D about 0) it is 1.66-1.85x. Under nominal t bounds the null gave false passes in 8-10 % and false contradictions in 9-15 % of draws, and the equal-skill world gave false contradictions in 12-17 %. In futures (lag 4, 40-42 quarters), the null gave false passes in 6-7 % and false contradictions in 8-9 %.

   The registered rule uses per-era multipliers equal to the larger of the null and equal-skill 95th percentiles of z = D / SE, rounded up, with the nominal t as a floor (the SIGHAR practice). Crypto pass / contradict multipliers: E1 3.33 / 3.56, **E2 2.03 / 3.10, E3 2.44 / 2.55**, HO 2.74 / 4.97. Futures: **F1 1.75 / 2.06, F2 1.94 / 2.07**. The futures HO has only 2 quarters, so no test is possible there (by construction it is inconclusive, and its D is reported).

   With these multipliers, every calibrated false rate is at most 5 % in the null (240 crypto and 400 futures draws) and in the equal-skill world (60 crypto draws; the tail estimate rests on about 3 draws, so it is noisy). The nominal verdicts are reported beside the calibrated ones.

## 5. PS-1(d): null simulations of the registered metric on the real design

Crypto worlds use REDATA's simulator: the real BTC returns, presence mask, betas and residual sds, Student-t(4) noise, a common alt factor, and a block factor with time-varying strength. The crypto rule ran unchanged on every draw.

- **One-factor null.** Random labels and random clusters both give Delta about 0. Mean D is within +/- 0.0001 in every era, the random-partition placebo is within +/- 0.0001, and the clusters' adjusted Rand to anything is about 0.
- **Planted blocks equal to the labels (Delta 0.054).** The clusters recover the blocks only partly (adjusted Rand 0.34-0.38 in E2 / E3) and lose to the true labels: D = -0.024, and the rule contradicts in 98-100 % of draws. When the labels are the truth, the test says so.
- **Hindsight.** Today's labels are a 2026-11 snapshot applied to 2021-26 (REDATA D-SECT-VINTAGE). That favours the labels, so a cluster win is conservative.
- **Futures.** The no-group null gives D about 0. When the planted classes are the truth, the budget-matched clusters recover them (D about -0.001; calibrated contradiction at most 0.75 %).

## 6. IP-1 power (calibrated rule)

| world | E2 / F1 | E3 / F2 | joint IS | HO |
|---|---|---|---|---|
| crypto: half the coins' blocks drifted from the labels, delta 0.08 (D about +0.021) | 0.65 | 0.63 | **0.45** | 0.23 |
| crypto: 30 % drifted, delta 0.06 (D about 0) | 0.02 | 0.05 | 0.00 | 0.05 |
| futures: 30 % of tickers move class per 2-year regime, rho 0.3 (D about +0.045) | 0.59 | 0.51 | **0.29** | 0 (2 quarters) |
| futures: the same at rho 0.15 (D about +0.016) | 0.30 | 0.17 | 0.05 | 0 |

Realistic power is below the ideation's placeholders: 0.45 against 0.65 for OSA-CLUS-SECT, and 0.29 against 0.45 for OSA-FUTCLUS-CAP, and only in worlds where the clusters truly have more to find. Holdout power is below 0.5 for both, so two later reads are registered:

- **OSA-CLUS-SECT-L:** the same rule on 2027-01 .. 06 monthly origins on the lake's Bybit 1h (H-AUD-SECT-L's panel), with labels as committed before 2027-01-01 (point in time); read on or after 2027-07-08.
- **OSA-FUTCLUS-L:** quarters 2027Q1 .. 2028Q4, read on or after 2029-01-15. It needs a user-approved cotx refresh (blocked; nothing was downloaded).

## 7. Checks

19 / 19 gating checks pass (premise.json all_pass true): RB-1 exact; unit, origin and quarter counts; budget-matched ratios within 0.8-1.25; the random-partition placebo about 0; planted recovery; calibrated false rates at most 0.05; the offline tests. The four nominal null-rate checks (crypto contradiction 0.15 in HO above 0.10) are superseded by amendment 2 and reported in premise.json.

What was seen before writing the rule: every number above, REDATA's and DCHK18's reports (REP-SECT-BN supports; 'ai' is negative, -0.095 / -0.075 in E3 / HO), and D-FUT-NEFF's effective-bet counts. Not seen: any outcome-window correlation of a cluster partition, and the futures classes' within-minus-cross correlation on real data.
