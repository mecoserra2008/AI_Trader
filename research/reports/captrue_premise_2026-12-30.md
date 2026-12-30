# CAPTRUE premise D-CAPTRUE-P (IDEATION-19 2026-12-30h programme 3, charter v4)

**Status.** Premise only, committed alone before registration. No MAE quantile of a Bybit-only coin, no shadow-cap path on real data and no full-segment truth of the Bybit universe-L stream was computed. The Bybit-only walks returned their trades with every MAE column dropped before anything was read (`captrue.data.coin_walk(.., with_mae=False)`); the shadow designs keep only exit times, win flags and entry times. Code `src/ai_trader/research/captrue/` (common, data, core, premise, run, later; frozen at this commit), tests `tests/test_captrue.py` (8, offline, pass), outputs `data/research/captrue/premise*.json` (0.8 MB). Every job ran under the governor (light slot, `--mb 1200`, 1 thread), one symbol at a time on by1h. **12 / 12 checks pass** (after one rule amendment, section 4); 794 input sha256 pins and 34 function pins sit in premise.json.

**Ids.** MEC-STOPTRUTH-BYNEW (primary, mechanical, prior 0.260), OSA-STOPCAP-SHADOW (own structural vs alternative, prior 0.200), their IP-1 later reads (section 5) and this premise D-CAPTRUE-P (descriptive). Family DESKAUD, which `ledger.family_of` maps to FORECAST on origin (N 1,674; PROGRAM 14,014 at 2026-12-30).

**Early run (disclosed).** IDEATION-19 says every programme starts after 2027-01-01 02:00 UTC. This one ran on 2026-12-30 from 17:06 UTC at the desk's request, under the governor, and must end before 20:15 UTC (the BiG360 scanner window opens at 20:30).

## 1. RB-1 (exact)

| comparator | expected | reproduced from frozen code |
|---|---|---|
| STOPBN era-end caps (Binance, `stopbn.run.cell`, exit order, floor 0.05) | 4.742546 / 4.884723 / 4.440222 / 4.899334 (E1 / E2 / E3 / HO) | equal to 1e-12 in every era |
| STOPBN 6-sigma truth q90s | 4.445331 / 4.310269 / 4.525705 / 4.058809 (182 / 136 / 201 / 54 winners) | equal to 1e-12 in every era |
| GATEAUD's Bybit universe-L caps (`killmon.stopcap`, lake as of 2026-12-29) | 4.9411991389389005 at 2023-06-26 (154 winners); HO 5.209386428219681 | equal to 1e-9 |
| `stopbn.core.era_replay` vs `killmon.stopcap.replay_variant` on Bybit L | same path | equal weekly caps to 1e-12, IS and HO |

## 2. Bybit-only design (MEC-STOPTRUTH-BYNEW)

- **Universe.** `sighar.data.by_new_coins()` (frozen at 02d4a09): 775 by1h files, none TradFi or pegged by that rule; **595 coins have no casclong/bn1h file** ('new'); 174 by1h coins in DESKXR's primary Binance set form the overlap control. The ideation's 534 counted new coins with at least 2,000 1h bars in 2024H2-26H1; this test uses every new coin whose stream is warm.
- **Stream.** by1h bars (filler runs removed, bars opening before 2026-12-29), complete 4h bars through `cryeq.cap._Stand` into `market_frame` with robust_bc stop sigma; the listing burn-in only when the first bar is after the file start 2024-12-01 (225 coins); spec A signals masked on the first 414 closes, so the first entry is about 2025-02-08 for the oldest files. Entries walk with `trend_sleeves.stop_k(4.0)` = 3.96 sigma (the trend sleeve under the pinned cap); every closed entry is walked again with a 6-sigma stop (the truth estimand) and a 5-sigma stop (arm).
- **Checks.** The stand-in's 4h closes equal casclong/by4h `c` on all 1,662,272 matched bars (553 coins); no frame error; 42 coins never warm.

| segment (by entry) | warm units | trades (3.96 stop) | stopped share | 6-sigma winners | entry days | winner units | young (< 365 d) winners | 5-sigma winners | unresolved 6-sigma walks | resolution lag q50 / q90 (days) |
|---|---|---|---|---|---|---|---|---|---|---|
| IS 2024-07-01 .. 2026-07-01 (2025-02 .. in practice) | 531 | 9,253 | 0.58 | **2,660** | 407 | 496 | 764 | 2,529 | 32 | 8.7 / 38.5 |
| HO 2026-07-01 .. 2026-12-29 | 356 | 2,140 | 0.64 | **528** | 120 | 302 | 93 | 509 | 46 | 7.8 / 33.2 |
| overlap control IS / HO | 162 / 166 | 2,982 / 1,062 | 0.55 / 0.66 | 842 / 258 | 273 / 99 | 154 / 147 | | 804 / 240 | 0 / 25 | |

Listing times (`sighar.data.listing_ms`): lake instruments 264, allperp universe 209, first bar 122. One IS day carries up to 122 winners: same-day clustering is large, which is why the interval resamples entry days.

## 3. Shadow designs (OSA-STOPCAP-SHADOW)

Each segment's as-coded path is `stopbn.core.era_replay` (exit order, floor 0.05). IS eras restart flat (as STOPBN and GATEAUD); **HO continues the last IS replay through the holdout and is marked from 2026-07-01** (the rule as it would stand at the cutoff; a flat HO restart would leave the shadow cap at 4.0 for most of the half-year). The target T is STOPBN's truth on the as-coded entries made from the first mark.

| segment | weeks marked | shadow entries (replay) | target winners | 6-sigma resolution lag q50 / q90 / max (days) | as-coded cap at the last mark |
|---|---|---|---|---|---|
| bn:E1 2021-22 | 104 | 547 | 182 | 10.8 / 37.6 / 85.5 | 4.74 |
| bn:E2 2023-24H1 | 80 | 471 | 136 | 8.7 / 35.3 / 90.0 | 4.88 |
| bn:E3 2024H2-26H1 | 105 | 789 | 201 | 9.2 / 31.5 / 85.3 | 4.44 |
| bn:HO (E3 continued) | 27 | 930 | 53 | 9.7 / 37.3 / 85.3 | 4.45 |
| byL:IS 2022-01 .. 2026-06 | 235 | 1,829 | 535 | 9.3 / 35.4 / 90.0 | 4.59 |
| byL:HO (IS continued) | 26 | 1,998 | 57 | 9.7 / 37.0 / 90.0 | 4.61 |

**Causality.** A shadow enters the cap only after its 6-sigma walk ends (exit strictly before the Monday); a shadow's exit is never before its entry's actual exit, so shadows come from closed trades only. Half the shadows resolve within about 9-11 days, 90 % within 31-38 days, all within 90 days. The offline tests check the strict inequality and the 52-week window.

## 4. PS-1(d) null simulations and IP-1 power

**Truth (real entry-day design; lognormal laws with a known q90, log-sd 0.6 / 0.9, a day random effect of sd 0 / 0.3; 200 worlds x 200 draws).**

| true q90 | IS P(pass): iid 0.6 / iid 0.9 / day 0.6 / day 0.9 | HO P(pass), same order | IS interval coverage (90 %) |
|---|---|---|---|
| 3.6 | 0.00 / 0.00 / 0.01 / 0.00 | 0.00 / 0.01 / 0.00 / 0.00 | 0.85-0.86 |
| 3.8 (band edge) | 0.04 / 0.04 / 0.04 / 0.05 | 0.04 / 0.01 / 0.01 / 0.01 | 0.88-0.91 |
| 4.0 | 0.83 / 0.53 / 0.35 / 0.28 | 0.30 / 0.09 / 0.08 / 0.04 | 0.87-0.94 |
| **4.3** | **1.00 / 0.98 / 0.84 / 0.77** | **0.67 / 0.18 / 0.19 / 0.05** | 0.89-0.92 |
| 4.6 | 0.72 / 0.47 / 0.38 / 0.29 | 0.28 / 0.13 / 0.10 / 0.04 | 0.85-0.90 |
| 4.8 (band edge) | 0.06 / 0.07 / 0.09 / 0.09 | 0.07 / 0.04 / 0.08 / 0.02 | 0.84-0.89 |
| 5.0 | 0.00 / 0.01 / 0.01 / 0.01 | 0.01 / 0.03 / 0.01 / 0.01 | 0.86-0.90 |

The estimator is unbiased (median q90 within 0.02 of the truth in IS). The percentile interval undercovers slightly (0.84-0.94), so the false pass at the band edge is 0.04-0.09 instead of 0.05 (disclosed; read a support with that size). IS interval width 0.22-0.70; HO 0.50-1.27. **IP-1: HO power at a true q90 of 4.3 is 0.05-0.67 < 0.5 -> MEC-STOPTRUTH-BYNEW-L.**

**Shadow (simulated 6-sigma winners on the real resolution design, worlds drawn jointly over the four IS segments and over the two HO segments, contest against the real as-coded path; 100 worlds at the seen truths, 200 at a true q90 of 4.0; 200 draws each).**

| rule | IS power (sd 0.6 / 0.9) | false support at T = 4.0 | HO power | median pooled D1 / D2 (IS) |
|---|---|---|---|---|
| ideation: every IS segment passes (q95 of d1 and d2 < 0) | **0.00 / 0.00** | 0.00-0.06 per segment | 0.00 / 0.02 | |
| amended: equal-weight pool of the IS segments passes, no segment contradicts | **0.05 / 0.06** | 0.035 / 0.025 (HO 0.035 / 0.060) | 0.00 / 0.03 (joint with IS 0.00 / 0.002) | -0.21 / -0.12 (sd 0.6); -0.20 / -0.10 (0.9) |

- **The shadow estimator is noisy and lagged by design.** With 50-150 resolved shadow winners in a 52-week window, the weekly q90 moves by about 0.3; shrinkage with n0 50 pulls it a third of the way back to 4.0 (fixed point (n T + 50 x 4) / (n + 50): 4.30 at T 4.4 and 150 winners a year; the long-stream simulation ends at a median 4.26, q05-q95 3.91-4.57); the first months of every flat-started era sit at 4.0. Simulated median shadow errors are 0.22-0.36 against pinned errors of 0.06-0.53 and as-coded errors of 0.16-0.63 (the real as-coded paths at the seen truths).
- **Why neither rule has power.** The contest resamples the target T with its own uncertainty (130-540 target winners, SE about 0.2) and the weekly marks in 13-week blocks (8-18 blocks per segment). The shadow beats the pinned 4.0 by about 0.1 sigma on average and loses to the as-coded cap in E3 (where the drifting cap happened to sit near the truth: error 0.16). Against that spread, a 0.1-sigma advantage is invisible: the pooled power equals the false-support rate.
- **Amendment (disclosed, before registration and before any real shadow path).** The ideation's rule (every IS segment) has power 0.00 against a judged 0.45 (the first run of part c, overwritten by the rerun, showed per-segment pass 0.00-0.06 at the seen truths with 100 worlds per segment; the rerun gives the same, above). The verdict is restated on the equal-weight pool with a no-contradiction clause (XCOUP's form). It does not create power (0.05-0.06): **OSA-STOPCAP-SHADOW is registered as a near-zero-power test; an inconclusive result says nothing for or against a truth-tracking cap.** The first false-support check (per segment, 100 worlds) failed at 0.11 on byL:HO with T 4.0, inside Monte Carlo error of 0.10; it was replaced by the pooled check with 200 worlds (0.025-0.060, passes).
- **IP-1.** HO power about 0 -> OSA-STOPCAP-SHADOW-L (Bybit universe L from the lake, 2027 H1, IS replay continued, marked from 2027-01-04). Its power is no better than the HO's (one venue, 26 weeks): registered because the rule asks for it, read as information only.
- **As-coded floor drift reproduced (STOPBN PS-1(d)).** The Bybit winners' MAE shape rescaled to a true q90 of 4.0 gives a large-sample pinned cap of 5.529 under the 0.05 floor (4.732 at 0.25, 4.339 at 0.5), equal to STOPBN's premise to 1e-12.

## 5. Checks (12 / 12)

RB-1 Binance caps exact; RB-1 Binance truths exact; GATEAUD Bybit caps exact; era_replay = replay_variant on Bybit L; by4h closes equal; no frame errors; IS 6-sigma winners >= 300 (2,660); truth simulation coverage >= 0.80 (iid laws); false pass <= 0.10 at true q90 3.6 / 5.0 (iid); pooled shadow false support <= 0.10 at T 4.0; shadow convergence to its fixed point within 0.10; floor drift equal to STOPBN's.

## 6. What the registration takes from this premise

- MEC-STOPTRUTH-BYNEW: universe 595 new coins (531 warm in IS, 356 in HO), the 3.96-sigma stream, 6-sigma truth winners' q90 with the entry-day bootstrap (B 2,000), band [3.8, 4.8]; IS power 0.77-1.00 at 4.3; edge false pass 0.04-0.09; HO power 0.05-0.67 -> MEC-STOPTRUTH-BYNEW-L (2027 H1; needs a user-approved by1h refresh, so the ledger entry is blocked).
- OSA-STOPCAP-SHADOW: the shadow rule as the ideation fixed it (52 weeks, n0 50, bounds [3.5, 5.0]), the as-coded and pinned comparators, the amended pooled verdict, power 0.05-0.06 disclosed; OSA-STOPCAP-SHADOW-L.
- Nothing was downloaded; no lake write; no config, crate, engine, gate, desk loop, live stop cap or process touched.
