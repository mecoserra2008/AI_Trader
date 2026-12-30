# VOVREP premise D-VOVREP-P: TRT-SIGBIAS and the house path reproduced, both panels checked, counts and power (2026-12-30)

- Charter v3 PS-1 / RB-1 step before the VOVREP registration (IDEATION-14 2026-12-30c programme 4, commit 9cedd84: REP-VOV-ALLPERP, REP-VOV-BN). **Counts, reproductions, mechanics and power only.** No coin's b was computed on the allperp or bn1h panel, and no persistence statistic on either. The power pilot uses SIGAUD's own published sample and synthetic noise.
- Code: `src/ai_trader/research/vovrep/` (common, data, premise, run, later), frozen at this commit. 39 sha256 pins (functions, the constants, the derived tables, SIGAUD's daily table, the bn1h / bn1h_refresh manifests) are checked by `vovrep.run.gate` before any test. Tests: `tests/test_vovrep.py` (11, offline, synthetic; three run the frozen test path and the block rule on synthetic panels).
- Runs: under the governor (light, 1 thread, `--mb 1000`; peak 805 MB, the whole premise 2 min). Outputs `data/research/vovrep/premise_{a..f}.json`, `premise.json` (**40 / 40 checks pass**), `allperp_house.parquet` and `bn_daily.parquet` (15 MB in all). Nothing downloaded; no lake write; config, crates, desk loops, the engine and the frozen sigaud / tailx / tftrait / stresscorr / crytrait functions imported only.

## Reproductions (RB-1)

| comparator | how | result |
|---|---|---|
| TRT-SIGBIAS (0.343 / 0.512) | SIGAUD's daily table, `sigaud.run.half_table` and `sigaud.stats.partial_spearman` | IS 0.3431711 (439 coins), HO 0.5116271 (494), permutation p 1e-4 each: **exact** (equal to res_sigbias.json). `vovrep.common.trait_test` gives the same rho |
| the parent at VOVREP's rule (0.3, lower 90 % bound above 0.1) | the same units | passes in both segments: coin-bootstrap p10 0.267 / 0.461, P*(rho <= 0.1) 0.0005 each |
| CRYTRAIT's frozen allperp panel | sha256 | daa3908a...ba072, equal to crytrait/premise.json (396,430 rows, 783 perps) |
| SIGAUD's daily rows from by1h bars | `vovrep.data.coin_daily_from_bars` (the bn1h builder) on BTCUSDT, SOLUSDT, HYPEUSDT, with and without the bn1h filler screen | 715 / 715 / 711 rows: s1, rv, full, n_h and qv **identical** (max diff 0.0), age < 1e-6 |
| house daily sigma (allperp) | `tailx.data.house_frame` + `standardise` on the panel rows' daily bars vs `research.frame.market_frame(sym, '1d')` on the lake's Bybit LAST 1d bars, same start | BTC, ETH, SOL: closes equal on 728 / 728 days, house sigma equal on 697 / 697 (max rel diff **0.0**); the stop spec in force at 1d is robust_bc |
| allperp OHLC vs the panel | the house path's return vs the panel's r on every row | max diff 1.8e-15 on 396,430 rows; no row without OHLC |
| bn1h timestamps | bn1h ETHUSDT vs the lake's Binance 1h (which is Binance **spot**, a different instrument; BTC and SOL are not in it) | median abs relative close gap 0.046 % at shift 0 against 0.32 % at +-1 h: aligned |
| Binance vs Bybit house sigma | BTCUSDT s1 on bn1h vs SIGAUD's by1h, 715 origins | median abs log ratio 0.004, correlation of logs 0.9998 |

## Panel QA

**bn1h.** This overlaps D-BN1H-QA (run by another agent, published in 96f405e while this premise ran) and STRESSCORR's QA; it was computed independently here.
- 180 files, 3,870,647 bars after the refresh merge, 2021-01-01 .. 2026-12-27 23:00.
- 12,617 bars (0.33 %) sit in filler runs of >= 3 h and are removed.
- 182 gap hours, 0 duplicates, every bar on the hourly grid.
- The 7 refresh files equal their main files on every overlapping bar.
- All four counts equal STRESSCORR's. D-BN1H-QA found the same 12,617 run bars (mostly LIT, ICP, AIA, PUMPFUN, AERGO, BNX) and counts 3,874,295 bars because it keeps the refresh files' 12-28 bars, which this panel ends before.
- D-BN1H-QA also reports 76 consecutive-hour moves above 50 %. They stay in the panel, as in SIGAUD's by1h.
- No pegged or TradFi symbol.

**bn1h is survivor-selected.** Its 180 symbols were chosen when casclong built the panel, and only EOSUSDT is delisted. REP-VOV-BN is therefore a venue replication, not a survivorship test.

**allperp.** 396,430 crypto rows (types '' 326,255, innovation 70,175), 783 perps, 284 closed. Five pegged tokens are excluded from both ids: PAXG and XAUT (gold; CRYTRAIT's lesson) and USDC, USDE, FDUSD (USD stablecoins); 2,981 rows. 349,162 rows are scored (346,486 without the pegged tokens); 0.42 % of them have a zero daily return, where x sits on the 0.01 floor.

**The ideation's survivorship premise does not hold.** 775 of the 783 allperp crypto perps are also in by1h, including **282 of its 284 closed perps**. SIGAUD's TRT-SIGBIAS panel already contained closed perps (by1h keeps stopped contracts). Of REP-VOV-ALLPERP's units, only 28 IS and 3 HO were not TRT-SIGBIAS units. So REP-VOV-ALLPERP is mostly the same coins on the same days, measured with a daily squared return instead of the 1h realised variance. It is a resolution replication, not an independent sample. The ideation's line "TRT-SIGBIAS has never been run with closed perps" was wrong.

## Definitions fixed here

- **REP-VOV-ALLPERP.**
  - The house daily sigma is the house path at 1d (reproduced above). s of day t is sigma_rbc_next of the row before; the burn-in is 30 days from the first panel bar.
  - b = mean ln(r^2 / s^2 + 0.01) over scored days.
  - Controls: ln mean daily turnover, mean ln s, ln mean age (from launch_ms).
  - Halves: CRYTRAIT's, 2024-12-01 / 2025-09-01 / 2026-07-01 and 2026-07-01 / 10-01 / 12-29.
  - Floors: min(90, ceil(0.75 x calendar days)) scored days per half, so 90 / 90 IS and 69 / 67 HO.
- **REP-VOV-BN.**
  - SIGAUD's daily table rebuilt on screened bn1h bars (reproduced above): >= 30 full origins per half and SIGAUD's three controls.
  - Listing time is the earlier of the first bn1h bar and the Bybit listing (90 coins each way).
  - Arm: the first bn1h bar only.
- **Rule** (the ideation's: REP-VOV-TF's bars).
  - A segment passes iff rho >= 0.3 and the coin-bootstrap P*(rho* <= 0.1) < 0.10.
  - It fails iff the bootstrap 95th percentile and the Fisher ub95 are both below 0.1.
  - Analytic companion: Fisher P(rho <= 0.1), k = 3.
  - SIGAUD's actual rule was 0.2 with a permutation p; the ideation's text calls 0.3 / 0.1 'SIGAUD's rule'. The registration uses the ideation's bars and says so.

## Counts (no b values)

| id / arm | llm_in_sample | clean_holdout |
|---|---|---|
| REP-VOV-ALLPERP units | **395** (95 closed, 113 young; median 213 / 303 scored days) | **477** (16 closed, 29 young; 92 / 89) |
| ... not TRT-SIGBIAS units | 28 | 3 |
| ... with the pegged tokens | 398 | 481 |
| REP-VOV-BN units | **44** (halves 2021-01-01 / 2024-01-01 / 2026-07-01; median 1,079 / 912 origins; 40 are TRT-SIGBIAS units) | **163** (2026-07-01 / 10-01 / 12-28; 92 / 88; 160) |
| REP-VOV-BN on SIGAUD's IS halves (arm) | 118 (264 / 273) | - |

- **The bn1h IS halves were chosen from counts.** The ideation expected 100-150 units with 2021-2023 / 2023-2026H1 halves. Only 38-44 coins have 30 full origins on both sides of a 2023 split, because most of bn1h's 180 symbols listed after 2023 (D-BN1H-QA: 41 at a 2,000-bar floor).
- Rule fixed before any statistic: the candidate with the highest IS pilot power among seven, ties to the earlier start. The seven are the ideation's long-history splits, later starts split at the midpoint month, and D-BN1H-QA's pilot halves, which the desk recommended at 05:01.

| IS halves | units | median origins | IS power |
|---|---|---|---|
| 2021-01 / 2023-01 | 38 | 714 / 1,277 | 0.43 |
| 2021-01 / 2023-07 | 39 | 895 / 1,096 | 0.45 |
| **2021-01 / 2024-01** | **44** | **1,079 / 912** | **0.48** |
| 2022-01 / 2024-04 | 51 | 821 / 821 | 0.48 |
| 2023-01 / 2024-10 | 58 | 639 / 638 | 0.46 |
| 2024-01 / 2025-04 | 84 | 456 / 456 | 0.42 |
| 2024-07 / 2025-07 (D-BN1H-QA's pilot halves) | 106 | 355 / 365 | 0.37 |

- **Why so few units win.** The 0.3 bar binds: the expected observed persistence is just below 0.3 everywhere (0.27-0.30), so higher reliability (long halves) beats more units. The winner is also the long-history split with the most units.
- The desk's pilot halves (106 units) are a registered arm, as is SIGAUD's own IS halves on Binance (118).

## Metric sanity (synthetic)

- The hand panel's b is exact. Under iid Gaussian returns the house daily path gives mean x -1.005, against E ln(chi2_1 + 0.01) = -1.028.
- **What the daily statistic sees.** 200 synthetic coins, 700 days, halves of 315 / 316 scored days, all through the house daily path:

| synthetic trait | partial persistence |
|---|---|
| none (constant vol, scales differ) | 0.011 |
| a strong persistent vol-of-vol (log-vol AR(1) sd 0.05-0.6) | **0.146** |
| a persistent tail shape (t(3) .. t(30) shocks, constant vol) | **0.746** |

  A daily squared return carries E ln z^2, which depends on the tail shape. So the daily b persists mainly through a coin's tail shape, and only weakly through its vol-of-vol. The 1h RV averages that term out.
  - This item's first bar was 'vol-of-vol rho > 0.2', set before the simulation. It failed at 0.146, and the item now checks the direction only.
  - Consequence for the reading: a supported REP-VOV-ALLPERP would replicate 'a persistent shape term in the house sigma's log error' (which is where SIGAUD's post hoc diagnostic located TRT-SIGBIAS), not vol-of-vol as such.
- Rule and segment-logic edge cases behave; fewer than 10 units give no verdict.

## Power (PS-1 e)

- **Model.**
  - Parent reliabilities come from SIGAUD's own sample: the within-coin variance of x after removing each day's cross-sectional mean, against the cross-coin variance of b. They are 0.64 / 0.82 IS and 0.57 / 0.52 HO.
  - The parent's true persistence is 0.47 IS and 0.94 HO; that HO value is implausibly high, a sign the model is crude.
  - The true persistence is shrunk by a third.
  - The daily estimator's idiosyncratic noise is the parent's minus the 1h RV ratio's sampling variance, plus that of ln(z^2 + 0.01) for unit-variance t(4) shocks with a common factor of correlation 0.5 (synthetic).
  - Power = P(rho_hat >= 0.3 and Fisher lb90 > 0.1), k = 3.
- **Upper bounds.** META3 found two-segment claims 2.7x optimistic. The model ignores the tail-shape channel above, which would add trait variance to the daily b only.

| id | segment | units | reliability per half | expected observed rho | power | power at an observed 0.30 / 0.34 / 0.40 |
|---|---|---|---|---|---|---|
| REP-VOV-ALLPERP | IS | 395 | 0.30 / 0.55 | 0.13 | **0.00** | 0.50 / 0.80 / 0.99 |
| REP-VOV-ALLPERP | HO | 477 | 0.25 / 0.18 | 0.13 | **0.00** | 0.50 / 0.83 / 0.99 |
| REP-VOV-BN | IS | 44 | 0.93 / 0.95 | 0.30 | **0.48** | 0.49 / 0.59 / 0.74 |
| REP-VOV-BN | HO | 163 | 0.59 / 0.53 | 0.35 | **0.76** | 0.50 / 0.71 / 0.92 |
| REP-VOV-ALLPERP-L | 2025-07 .. 2027-01 vs 2027 H1 | about 477 | 0.64 / 0.28 | 0.26 | 0.21 | 0.50 / 0.83 / 0.99 |

- **REP-VOV-ALLPERP cannot reach the 0.3 bar if the parent's trait is all there is.** With one squared daily return per day, the noise variance of a coin-half's b is 4-8 times the parent's. The expected observed persistence is about 0.13 in both segments.
  - The test can pass only if the daily b carries a much larger persistent component, such as the tail shape above.
  - Its expected value sits above the contradiction bar (ub95 about 0.21), so a contradiction is not expected under the parent's truth.
  - The registered rule is kept (TW-1). A split-half disattenuated persistence is registered as a reported arm.
- **IP-1.**
  - REP-VOV-ALLPERP's HO power is far below 0.5, so **REP-VOV-ALLPERP-L** is registered with the block. It reads the frozen statistic, 2025-07-01 .. 2027-01-01 predicting 2027-01-01 .. 07-01, on the allperp panel refreshed by the desk's collector; read on or after 2027-07-08; power 0.21.
  - REP-VOV-BN's HO power is 0.76, so it has no later read.
- **Priors.** Replication: min(0.6 / 3, 0.20) = **0.200** for both ids and the later read. REP-VOV-ALLPERP's sample overlaps the parent's almost entirely. That lowers what a pass would add (V), not the prior's cap. tier3a_eligible is false for every id; none is a trading claim.

## Seen before registering (disclosed)

- **Published:** TRT-SIGBIAS and its post hoc Jensen / shape diagnostics; REP-VOV-TF (0.44); REP-SIGBIAS-FUT (0.156 / 0.097); CRYTRAIT's panel rules and the PAXG / XAUT finding; STRESSCORR's bn1h QA.
- **Computed here:**
  - the parent's statistic at VOVREP's rule;
  - the parent's per-coin noise and reliability on SIGAUD's own sample;
  - counts, QA and the house-path reproductions;
  - synthetic panels.
- **Not seen:** any allperp or bn1h coin's b, b_level, split-half reliability or persistence.
