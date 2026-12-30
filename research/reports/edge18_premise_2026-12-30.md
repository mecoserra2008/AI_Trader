# EDGE18 premise D-WICKFADE-P (2026-12-30)

IDEATION-18 (`research/ideation/2026-12-30g_candidates.md`, commit 79b23ce), programme 8 EDGE18: section 6 item 17 (MNT-WICKFADE-BTC) and section 7 row 11 (D-WICKFADE-P). The question is whether a post-only limit resting 1 tick beyond MEC-WICK-XR's k = 4 sigma_1h stop level on BTC 5m, filled only on a 1-tick trade-through and closed 15 minutes after the fill bar as taker, earns a positive mean net after maker 2.0 bp and taker 5.5 bp. Charter v4 PS-1 / PS-1(d) / RB-1 / IP-1. It is an edge claim, priced at 0.020 (analyst 0.06 / 3, monetisation cap 0.03).

This step computes reproductions, counts, ticks, fees, null simulations and power. **No MNT-WICKFADE-BTC statistic was computed:** on real data the premise read no P&L, no gross or net return, no hit rate and no exit price of a fill. It read fill counts and fill offsets. The IP-1 noise proxy (section c) multiplies the real post-fill returns from the fill bar's close to the exit close by a random sign per day, so its mean is zero in expectation and only its dispersion enters; it omits the fill-price-to-fill-bar-close leg.

- Code: `src/ai_trader/research/edge18/` (`common`, `fade`, `premise`, `run`, `later`), frozen in this commit. `data/research/edge18/premise.json` holds 21 function sha256 pins (MEC-WICK-XR's frozen `redata.wick` sigma / grid / origins / crossings / era mask / local variance / bridge / null functions, `redata.common.cluster_share_boot`, DESKXR's `frame_from_bars`, `research.frame` robust_bc, and EDGE18's own fill, P&L and test functions), the sha256 of 10 files (EDGE18 and REDATA code, `config/fees.yaml`, REDATA's `res_wick.json` and `premise_b.json`) and the dated tick table.
- Tests: `tests/test_edge18.py` (8, offline, pass), including a miniature PS-1(d): on a Brownian-bridge martingale the fade's mean net is the fee plus one tick.
- Runs: under the governor (light slot, `--mb 1000`, 1 thread), about 2 minutes. BTC 5m was read one calendar year at a time. Outputs `data/research/edge18/premise_{a,b,c}.json` and `premise.json` (under 0.1 MB). **all_pass: true (12 / 12 checks).**
- Nothing downloaded. No lake write, no order, no exchange call, and no config, crate, desk code, engine, gate, desk loop or process was touched.

## Eras

The ideation's wording (2020-22, 2023-24H1, 2024H2-26H1) is mapped to MEC-WICK-XR's eras, as the ideation asks: **E1 2020-04-01 .. 2022-12-31, E2 2023-01-01 .. 2024-12-31, E3 2025-01-01 .. 2026-06-30** (llm_in_sample) and **HO 2026-07-01 .. 2026-09-28** (clean_holdout; the lake's BTC 5m stops at 2026-09-27 17:30). An origin belongs to an era when its 24 h + 30 min window ends inside it (`redata.wick.era_mask`).

## a. RB-1: D-WICK-PATH and MEC-WICK-XR rebuilt exactly

| item | rebuilt | stored | match |
|---|---|---|---|
| BTC 5m grid (read per year: 79,200 / 105,120 / 105,120 / 105,120 / 105,408 / 105,120 / 77,683 bars, 2020-2026) | 682,771 bars, 2020-04-01 00:00 .. 2026-09-27 17:30, no gap, no duplicate, no known_ts after the as_of | D-WICK-PATH, same | exact |
| origins (k 4) E1 / E2 / E3 / HO | 23,887 / 17,520 / 13,080 / 2,106 | same | exact |
| crossing units (k 4), long / short, days | 18,891 / 13,361 / 10,242 / 1,649; days 922 / 646 / 492 / 79 | same | exact |
| crossing units (k 2.5) | 27,967 / 19,854 / 15,001 / 2,456 | same | exact |
| MEC-WICK-XR share safe at +15 min | 0.576518 / 0.594192 / 0.546280 / 0.593087 | res_wick.json | exact (< 1e-12) |
| MEC-WICK-XR martingale mean (100 bridge paths, the parent's seed) and its MC SE | 0.500481 / 0.500788 / 0.500132 / 0.496886 | res_wick.json | exact (< 1e-12) |

## b. D-WICKFADE-P: ticks, fees, fills

**Tick size by date.** No instruments snapshot exists before 2026-12-30 (the lake holds one Bybit BTCUSDT linear row, tick 0.1). The tick is therefore inferred from the price grid: for each month, the largest of 0.5 / 0.1 / 0.01 on which at least 99.9 % of the month's open / high / low / close prices lie. Every month from 2020-04 to 2023-01 lies 100 % on the 0.5 grid. From 2023-02 only 54 % do (26 % in 2026-09), while 100 % lie on the 0.1 grid. **Table: 0.5 until 2023-01-31, 0.1 from 2023-02-01**, consistent with the snapshot. One tick is a median 0.16 / 0.02 / 0.01 / 0.015 bp of price (E1 / E2 / E3 / HO; max 0.76 bp in E1).

**Fees.** `config/fees.yaml` has one schedule (crypto VIP0: maker 2.0, taker 5.5, slippage 2.0 bp; no per-symbol override), committed once (ffeccc0, 2026-11-15) and never changed. There is no dated schedule on disk, so the registered 2.0 / 5.5 bp applies to every era. Earlier Bybit schedules are not on disk and are not used; this is disclosed. The fees.yaml slippage (2 bp per market leg) is not added to the taker exit, because the exit is priced at the 5m close, a traded price. An arm with the slippage is not registered; its effect is a constant 2 bp per fill.

**Fills** (k 4; a fill is the first bar whose low <= stop - 2 ticks for a long, high >= stop + 2 ticks for a short, within the 24 h life):

| era | crossings | fills | fill rate | long / short | fill days | filled in the crossing bar | fills per fill day (median) |
|---|---|---|---|---|---|---|---|
| E1 | 18,891 | 18,843 | 0.9975 | 9,569 / 9,274 | 922 | 0.986 | 22 |
| E2 | 13,361 | 13,358 | 0.9998 | 6,452 / 6,906 | 646 | 0.997 | 22 |
| E3 | 10,242 | 10,242 | 1.0000 | 5,359 / 4,883 | 492 | 0.998 | 21 |
| HO | 1,649 | 1,649 | 1.0000 | 767 / 882 | 79 | 0.999 | 21 |

A stop crossing almost always overshoots the stop by more than two ticks within the same bar, so the trade-through rule removes only 0.0-0.25 % of the crossings. No fill comes before the crossing. Touch fills (arm: low <= the limit) add 23 / 2 / 0 / 0 fills; k 2.5 gives 27,899 / 19,842 / 14,999 / 2,456 fills. Fills cluster heavily: the hourly origins of one wick fill together (median 21-22 fills on a fill day). The day-cluster bootstrap carries this.

**Disclosure on fill realism.** A 5m bar cannot show queue position or whether the wick traded the resting size; the 1-tick trade-through is the only protection against queue optimism, and it barely binds. A real resting order would also need to survive the cancel / re-post cycle of a new order every hour (24 overlapping orders per side). Both are reasons the measured P&L is an upper bound on what resting orders would earn.

## c. PS-1(d): the rule on a martingale with the real vol path, and power (IP-1)

The null is MEC-WICK-XR's: a continuous Brownian log-price path with the real 5m vol path (centred 13-bar Parkinson variance) and exact Brownian-bridge highs and lows; the same origins, sigma, k, ticks (tick / real E), fill rule, exit and fees. On a martingale a limit filled on a trade-through to `limit - 1 tick` has expected exit `limit - 1 tick` (optional stopping), so the mean net should be -(maker + taker + 1 tick).

| | E1 | E2 | E3 | HO |
|---|---|---|---|---|
| expected net (bp) | -7.66 | -7.52 | -7.51 | -7.52 |
| null mean net over 30 paths (bp) | -7.93 | -6.94 | -7.34 | -7.58 |
| null mean gross (bp) | -0.43 | +0.56 | +0.16 | -0.08 |
| sd of the era mean across paths (bp) | 1.50 | 1.43 | 1.31 | 2.83 |
| fills per path (mean) | 18,417 | 14,248 | 10,583 | 1,697 |
| rule on null paths: false pass / contradict | 0 / 1.00 | 0 / 1.00 | 0 / 1.00 | 0 / 0.83 |

The rule cannot pass on the fill rule alone: a martingale loses the fee in every era, and the registered rule contradicts on 83-100 % of null paths. The day-cluster SE matches the spread of the era mean across paths (1.74 / 1.51 / 1.28 / 2.32 bp vs 1.50 / 1.43 / 1.31 / 2.83), a check on the bootstrap.

**Power** (probability of supports at a true mean net mu; the lower of two estimates per era: null draws re-centred to mu with their own sampling error kept, and the real-noise proxy, 100 day-sign randomisations shifted by mu; the analytic Phi(mu / sd - 1.645) agrees):

| mu (bp per fill) | E1 | E2 | E3 | joint IS | HO |
|---|---|---|---|---|---|
| +2 | 0.26 | 0.33 | 0.47 | 0.04 | 0.16 |
| +5 | 0.83 | 0.78 | 0.97 | 0.63 | **0.57** |
| +10 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 |

The real-noise proxy's SE (1.75 / 1.96 / 1.28 / 2.61 bp) is close to the null's, but the proxy leaves out the leg from the fill price to the fill bar's close, where a wick's reversal happens; real noise can only be larger.

**IP-1.** The premise's pre-set reading point is +5 bp, where holdout power is 0.57, above 0.5, so a later read is not required by the rule. It is registered anyway as a conservative reading, decided here before any statistic: holdout power at +2 bp is 0.16, the proxy omits the noisiest leg, and SIGNAT's premise (same day) understated its noise 5-10 times. The later read MNT-WICKFADE-BTC-L covers origins 2026-10-01 .. 2027-06-30 (bars not on disk at registration), read on or after 2027-07-08. It needs a lake refresh of Bybit BTCUSDT 5m after 2026-09-27, which is a download and the user's decision (IDEATION-18 data gap 5). No download was made.

## Mistake found before registration

The first power computation re-centred each null draw to exactly mu, which removed the sampling error of the mean and gave a step function (power 0 at +2 bp, 1 at +5 bp). It was corrected to keep each draw's own deviation (re-centred by the across-draw null mean) and the proxy's random-sign mean, then the whole premise was rerun. Diary entry (EDGE18 tags).

## Pins and what the run will do

The run (`edge18.run`) refuses unless premise.json has all_pass, every function pin holds and the rebuilt fill counts equal the premise's. It then computes, per era, the mean net per fill at the close of fill bar + 3, with the day-cluster bootstrap (B 2,000) 5th / 95th percentiles as lb90 / ub90.
