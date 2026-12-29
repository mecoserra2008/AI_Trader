# SIGREP premise step D-SIGREP-P (2026-12-29)

Charter v3 PS-1: comparators, reproductions, counts, metric sanity, a pilot and PIT checks, committed **before** block SIGREP is registered. Counts and mechanics only on the test windows. The pilot's outcomes come from Binance 2021, which the HOD and REG tests exclude; they were seen before registering. The source reproductions use the sources' own data. Nothing in rules.yaml, playbook.py, the packet, config, desk code, crates, desk loops or the lake was edited.

Code: `src/ai_trader/research/sigrep/` (common, data, hod, reg, px10, premise, run, record). Outputs: `data/research/sigrep/premise_<part>.json` (git-ignored). Tests: `tests/test_sigrep.py` (10, offline). Every job ran through the governor (light slot, 1,200 MB cap, 1 thread).

**Scope.** The desk's PIPELINE row scopes SIGREP to AUD-HOD-4H (primary), REG2-X, HOD-X and PX10-BN. The ideation filed REP-PX10-BN under OLDREAD; it runs here. REP-RSF-TF and REP-SIG2-TF (ideation SIGREP candidates) are not in this pass.

## 1. Reproductions and comparators (PS-1a, META2 rule 5)

| item | result |
|---|---|
| MRA-SIG-2-HOD from MODELRISK's stored panel and code | spread 0.10837 IS / 0.13328 HO, peak 12 UTC, trough 18 / 16 UTC, Wald p 2.6e-27 / 4.2e-22, N 902,321 / 99,360: **exact** |
| sigrep.hod.hod_stat vs modelrisk.sig.hod_stat on the same cells | spread and Wald statistic equal (both segments) |
| sigrep origins vs MODELRISK's panel (BTC 2023-03-14, SOL 2025-06-02, XRP 2026-09-17; rebuilt from the lake at 2026-12-29 00:00) | y at 1h (24 / 24) and 4h (6 / 6) equal on all 3 days |
| MRA-REG-2 from MODELRISK's stored label panel | share 0.21177 IS / 0.21415 HO, lower bounds 0.2069 / 0.1997: **exact** |
| MRA-REG-2 labels rebuilt for ETH and AVAX (market_frame + regimes.label) | 12,605 / 11,499 rows, all equal |
| H-BO1 universe L at its run time (2026-11-10 22:59:24) | 4h pivot minus placebo +0.005307 (t 0.483, n 26,272) IS / -0.045732 (t -1.274, n 2,024) HO: **exact** |
| px10.pivot_events_pool(first_day=None) vs the source function | identical row lists on BTC, DOGE, HYPE (3,298 / 2,587 / 1,022 rows) |
| the trend stop sigma (cards' "risk σ/4h") on 3 sessions (12-27 20:09, 12-28 20:09, 12-29 12:09) | trend_sleeves.stop_sigma_4h = the 4h frame's sigma_risk_next; 6 / 6 symbols match to the printed 0.01 % |

## 2. Metric sanity (PS-1d): the bias of max minus min

The ideation proposed a permutation null over hour labels to correct the upward bias of max − min. **That null is invalid here.** Origins of one day share 23 of their 24 hours of realised variance and are ordered in time, so their hour labels are not exchangeable.

A simulation with the real overlap structure (30 panels, 10 symbols, 250 days, EWMA sigma, t5 returns, slowly varying vol, **no hour effect**):

| quantity | mean over 30 panels |
|---|---|
| true E[spread] under H0 | 0.023 |
| permutation-null mean (within-day) | 0.051 (2.2× too large) |
| bootstrap bias (mean spread_b − spread) | 0.022 |
| mu0_V (max − min of N(0, V), V the Wald covariance) | 0.029 |
| basic-bootstrap corrected spread (2 spread − mean spread_b) | 0.001 |
| Wald test rejection rate at 5 % | 0 / 30 |

**Decision before registering:** the bias correction is the basic bootstrap (sc = 2·spread − mean(spread_b); p from 2·spread − spread_b), with mu0_V for the analytic companion. The permutation mean is still reported, descriptively.

**Applied to the source** (its own data, seen before registering): MRA-SIG-2-HOD's bias-corrected spread is **0.099 IS / 0.109 HO** (raw 0.108 / 0.133). So the source sits at its own 0.10 bar once corrected. Consequence for REP-HOD-X: following charter v3 ("a replication pre-states a smaller effect"), the replication bar is **0.05**; whether sc also clears 0.10 is reported as the materiality for a tool change.

Other checks: an empty hour drops out of the Wald test (df 4 with five hours); one origin with a near-zero sigma (y = 1e6) dominates its hour's pooled mean, so y is used as is (no winsorising: the source did not winsorise either); empty samples give "no pass, no fail"; a share with all labels agreeing is 0.

## 3. Mechanics and counts (PS-1c; no outcome read)

- **Binance cache:** RULELIVE's `data/research/rulelive/bn/` is reused, not rebuilt. It ends 2026-12-19 23:00 UTC, so the refreshed 1m klines to 12-28 are not used. `casclong/bn1h` and its seven held-back refresh files (EOS, NEAR, SAND, SUI, XLM, XMR, ZEC) are not used by SIGREP at all.
- **Binance lake symbol:** the lake's Binance 1h series is **ETHUSDT** (2017-08-17 .. 2026-07-31), not BTC as the ideation said. REP-HOD-X's 2017-2020 arm is therefore ETH, 2017-08-17 .. 2020-03-24 (before the first Bybit bar).
- **Deribit:** BTC-PERPETUAL and ETH-PERPETUAL 1h, 2020-01-01 .. 2026-10-10. HO is 2026-07-01 .. 10-09.
- **TradFi 4h bars:** the lake's 4h series of 10 of the 14 TradFi perps starts only in 2026-11, so TradFi 4h bars are aggregated from four complete lake 1h bars (`data.lake_4h_from_1h`; on BTC the aggregate equals the lake 4h close on 14,734 of 14,735 bars). Direction labels need 240 h, so TradFi IS is at most 2026-04 .. 06 (XAU / XAG from April, most equities from late May).  TradFi common 4h closes with both labels: 2,735 IS (0-472 per perp; SPCX none) / 15,128 HO. Weekend flat-bar shares are 0.3-10 % (XAG highest), weekday 0.02-2.4 %.
- **Binance counts** (180 perps; IS 2022-01-01 .. 2026-06-30, HO to 2026-12-19):

| unit | pilot 2021 | IS | HO |
|---|---|---|---|
| 1h origins | 214,059 | 2,644,478 | 668,878 |
| 4h origins per close hour | about 7,620 | about 104,400 | about 27,450 |
| common 4h closes (REG) | 60,366 | 691,974 | 169,834 |
| closes with 1h cell R9 | | 53,332 | 14,345 |
| pivot events (all history before 07-01 / after) | | 82,823 | 18,233 |

  21 Binance days have S1 = 2P − H ≤ 0 (an extreme day range). The source function would raise on log there; `pivot_events_pool` skips that side and logs it. Universe L never has such a day.
- **Bybit universe L, 4h origins per close hour:** about 36,930 IS (2021-07-01 ..) / 4,150 HO.
- **Bybit crypto post-evidence arm (REP-PX10-BN):** 53 lake perps (the 92 minus 37 TradFi-type perps and the gold tokens PAXG / XAUT), 942 pivot events from 2026-11-28. 30 of the 53 entered the lake on 2026-11-05, so after the 30-day burn-in they start on 12-05.

## 4. Pilot and power (PS-1e)

Pilot = Binance 2021, excluded from the HOD and REG tests. SEs are scaled by days (day-level dependence dominates).

| id | pilot | IS SE / MDE | HO SE / MDE | HO power |
|---|---|---|---|---|
| AUD-HOD-4H | spread 0.038, **peak 00 UTC**, sc 0.006, SE 0.039 (268 days, 31 symbols) | 0.016 / 0.04 | about 0.05 / 0.12 | about 0.2 at a true spread of 0.12 vs the 0.08 bar → later read AUD-HOD-4H-L |
| REP-HOD-X | spread 0.067, **peak 00 UTC**, sc 0.025, SE 0.034 (310 days) | 0.015 / 0.037 | 0.046 / 0.11 | about 0.3 at 0.10 vs the 0.05 bar → later read REP-HOD-X-L |
| REP-REG2-X | share 0.214, SE 0.0043 (346 days) | 0.002 | 0.006 | about 0.95 if the share is 0.21 |
| REP-PX10-BN | no pilot (the source's SE: 0.011 at 26k events) | about 0.007 | about 0.015 | near 1 at diff 0 vs the 0.10 margin |

The 2021 pilot peaks at 00 UTC in both units, not at 08-12. That was seen before registering and is why the priors below are under the ideation's.

## 5. PIT and causality (all pass)

| source | checks |
|---|---|
| Binance cache hour vs raw 1m (REPL-2's filler rule) | 12 / 12 |
| Binance sigma_risk_next and 1h cell unchanged under truncation at t | 12 / 12 |
| Bybit lake bars (1h / 4h, L and TradFi) equal Lake.read_asof at known_ts; none after the read time | 12 / 12 |
| Bybit 4h sigma_risk_next and 4h cell unchanged under an earlier as_of (the bar's known_ts) | 12 / 12 |
| Binance-lake ETHUSDT and Deribit bars equal Lake.read_asof | 12 / 12 |
| pivot events on a day unchanged when later days are cut | 11 / 11 |

## 6. What the premise changes before registration

- The bias correction of max − min is the basic bootstrap (plus mu0_V analytically), not the permutation null.
- REP-HOD-X's bar is 0.05 (half the source's materiality), with 0.10 reported.
- The ETH 2017-2020 arm replaces the ideation's "BTC 2017-2020".
- TradFi 4h bars are aggregated from lake 1h bars; TradFi IS is short and the TradFi arm of REP-REG2-X is reported, not decisive.
- Priors: AUD-HOD-4H 0.10 (analyst 0.30 after the pilot's 00 UTC peak and the source's bias-corrected 0.099), REP-HOD-X 0.15, REP-REG2-X 0.20, REP-PX10-BN 0.20.
- Later reads (IP-1): AUD-HOD-4H-L (Bybit L, 2027-H1, passive) and REP-HOD-X-L (Binance 2027-H1; needs the Binance refresh, the user's decision).
