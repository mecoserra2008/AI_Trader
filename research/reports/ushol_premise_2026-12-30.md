# USHOL premise D-USHOL-P: NYSE-holiday calendar, RB-1 reproductions, design-null calibration and power (2026-12-30)

IDEATION-20 2026-12-30i (research/ideation/2026-12-30i_candidates.md, d560ecc), programme 2 USHOL. This premise is committed alone, before registration and before any USHOL statistic. It never reads a holiday's own RV24, absolute return or QLIKE; every simulation draws ordinary weekdays. Code: `src/ai_trader/research/ushol/` (common, data, stats, premise, run, record), frozen at this commit. Tests: `tests/test_ushol.py` (8 offline, pass). Output: `data/research/ushol/premise.json`, 13 / 13 checks pass. The ideation dates USHOL after 2027-01-01 02:00 UTC. The desk ran it on 2026-12-30, before the BiG360 scanner window; this is disclosed, and nothing in the design depends on the date.

## Calendar

A NYSE holiday is a weekday inside QQQ's row range that has no QQQ row (cotx/raw/QQQ.parquet, sha256 1283d21a..., last row 2026-12-21). Between 2015-01-01 and 2026-12-21 there are 113 such weekdays. They match the rule-based list of NYSE full closures exactly, in both directions. That list includes the two special closures, 2018-12-05 and 2025-01-09, and Juneteenth from 2022. Per era the counts are 18 / 16 / 21 (E1 2021-22, E2 2023-24H1, E3 2024H2-26H1) and 3 in the holdout (2026-07-03, 09-07, 11-26), which are the ideation's counts. For the 2015-17 and 2018-20 periods the counts are 27 and 28. The release calendar (news/events/events.parquet, sha256 6133404f...) holds every 2027 FOMC, CPI and NFP date, which the later read needs.

## Matched rule (amendment before registration, from counts only)

The ideation's literal wording drops a matched day if any NYSE holiday or any CPI, NFP or FOMC release falls within 3 days of it. Under that wording only 14 of the 21 E3 holidays keep two or more matched days with data. Every year-end holiday of 2024-26 and 2025-01-09 would be lost, at a median of 3 matched days. The rule fixed here is FOMCX's frozen one (the O6F rule): a matched day is dropped if an FOMC statement falls within 3 days of it, or if the day is itself a NYSE holiday, a CPI day or an NFP day. Under it the usable holidays are 17 / 16 / 21 / 3 (E1 loses 2021-01-01, whose earlier matched days fall before the bn1h data) and 27 / 28, with median matched counts of 5-7. The literal rule is kept as an arm. The decision rule was written into the code before the counts were printed: literal unless an IS era kept fewer than 80 % of its holidays or had a median below 3.

## RB-1

H-W1, the R-VOL-1 weekend multiplier reproduced by the parent CRYTRAIT, was rebuilt with the frozen `studies.weekend_study` and `verdicts.h_w1` at H-W1's run time. Its clean_holdout median rv_ratio is 0.8178811 over 18 weekends, an exact match. BTC's RV24, built from DESKXR's frozen bn1h frame and `signat.data.next24` at 00:00 UTC closes, equals SIGHAR's bn_panel rv24 on all 2,012 overlapping non-holiday origins (maximum relative difference 0).

## PS-1(d): design null on real values (400 simulated pseudo-holiday sets per cell)

Each pseudo set draws one ordinary weekday (not a holiday or a release day, and holding at least two matched days) per holiday, from the same era and weekday. The values are BTC's real log RV24. The pooled IS null has sd 0.114 and q05 -0.170. That sd is larger than the ideation's assumed 0.07 standard error.

| reading (MEC-USHOL-CRY, IS pooled) | false pass | false contradiction |
|---|---|---|
| ideation literal (lr < 0, cluster-bootstrap ub90 < 0, no era lb90 > 0; contradicts iff pooled lb90 > 0) | 3.5 % | **5.5 %** |
| registered (adds lr < null q05; contradicts iff lb90 > 0 **and** lr > null q95) | 3.25 % | 3.75 % |

Amendment before registration: the bare lb90 contradiction clause rejected 5.5 % of null sets, so it gets the same calibrated null clause as the pass side. In the 3-holiday holdout the literal reading falsely passes 23 % and falsely contradicts 18 %. The registered one falsely passes 7.0 % and falsely contradicts 5.25 %. That is still above nominal and within about two Monte Carlo standard errors of 5 %. A holdout support also requires an IS support, so it is reported and not relied on.

Recovery: an injected shift of -0.15 is recovered as -0.140 relative to the null mean. IP-1 power for MEC-USHOL-CRY is 0.195 at a true lr of -0.10 and 0.30 at -0.15, against the ideation's 0.50. Holdout power is 0.10 at -0.15 and 0.14 at -0.30, so the IP-1 later read MEC-USHOL-CRY-L is registered (2027 holidays, lake Bybit BTCUSDT 1h).

MEC-USHOL-BTCD (BTC-USD daily ln |r|, 2015-17 and 2018-20, 55 holidays; one zero return dropped): the null has sd 0.173 and q05 -0.296. The registered reading falsely passes 3.0 % and falsely contradicts 4.0 % (the literal reading: 3.5 % and 6.0 %). Power is 0.18 at -0.15 and 0.50 at -0.30. The design is pre-2021 by construction, so there is no holdout and no later read.

## OSA-USHOL-SIGMA: real-noise multiplier calibration

The panel is SIGHAR's bn1h bn_panel (house robust_bc sigma_1h and RV24 at 00:00 UTC). It is used only for coins with at least 84 prior origins, about 2,000 1h bars. Because of the house's 1,000-row warm-up, E1 holiday origins start in 2021-05, which leaves 12 / 16 / 21 holiday days and 3 in the holdout. Pseudo sets are drawn from 1,194 ordinary days with the same era and weekday mix. The centred statistics are (zbar - E zbar) / SE_z and (dbar - E dbar) / SE_d. The registered multipliers are the largest simulated 2.5 % tails, floored at 1.96: **M_PASS 3.37, M_CONTRA 1.96 in IS; 6.97 / 1.96 in HO**. The QLIKE differences are skewed: the q025 of the pass statistic is -3.37 against a nominal -1.96, as SIGHAR found.

Power is the decisive finding. If holiday variance equals ordinary-day variance, a 0.8 sigma factor is contradicted in 95 % of pseudo sets. At a true holiday variance ratio of exp(-0.15) = 0.86 it is contradicted in 60 % and passes in 0 %. At 0.80 it is contradicted in 29 % and passes in 0 %. At 0.64, the factor's own assumption, it passes in 1.4 %. The 1 % QLIKE margin and the skew make a pass almost impossible at plausible effects (the ideation put power at 0.35). A contradiction is the informative outcome: it would say the 0.8 factor is too aggressive. An IP-1 later read on the lake's Bybit coins over 2027 is registered because holdout power is about 0.

## Families and multiplicity

The registry labels are TRAIT (CRYTRAIT's label, used for MEC-USHOL-CRY and MEC-USHOL-BTCD) and DESKAUD (OSA-USHOL-SIGMA and D-USHOL-P). Both map to the ledger family FORECAST under `ledger.family_of` on origin's trials.yaml. On an origin copy with LATER20, N is FORECAST 1,683 and PROGRAM 14,025. Holm runs within USHOL over the three ids' decisive p-values. The primary uses its own rule; the two secondaries support only if they pass their own rule and their Holm-adjusted p is below 0.10.

## Not computed

No holiday's RV24, ln |r|, QLIKE or lr was computed, in any segment or arm.
