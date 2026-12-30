# CRYSESS premise D-CRYSESS-P (2026-12-30)

Programme CRYSESS (IDEATION-14, research/ideation/2026-12-30c_candidates.md, programme 5, commit 9cedd84) asks whether two session quantities are crypto coin traits:
- **TRT-USOPEN-CRY** (primary): a coin's mean |z| in the 1h bar containing the 09:30 ET NYSE open;
- **TRT-USHRVAR-CRY:** a coin's share of daily realised variance in NYSE cash hours;
- **TRT-USOPEN-CRY-L:** the IP-1 later read of the primary (2025-07 .. 2026-12 into 2027 H1).

This is the charter v3 premise step (PS-1 / RB-1). It is committed alone, before the registration. It holds counts, reproductions, mechanics and power only. No coin's open-hour |z| or cash-hour share was compared across halves, and no partial, correlation or reliability of either target was computed.

- **Code:** src/ai_trader/research/crysess/ (common, data, premise, run, later), frozen at this commit with 49 sha256 pins (functions, constants, the derived tables, SIGAUD's daily table, VOVREP's bn_daily, the by1h manifest). `crysess.run.gate` refuses to run if any pin has changed.
- **Tests:** tests/test_crysess.py (12, offline, synthetic).
- **Checks:** 34 / 34 pass (data/research/crysess/premise.json).
- **Runs:** every job ran under the governor (light slot, 1 thread, `--mb 1000`, name crysess; peak 603 MB). Outputs went to data/research/crysess/ (16 MB). Nothing was downloaded, and no lake, config, crate, engine, desk loop or process was touched.

## Why this is not a clock / calendar rule

META2 E1 marks clock and calendar *trading* rules in liquid perps as exhausted: their gross effects are 10-30x smaller than costs. Nothing here times an entry or claims a return. Both quantities are magnitudes (|z| of one hour, a share of variance). They feed a single decision: does a stop or a sigma need a per-coin session term? A supported trait would change a risk input. It would not create a trade.

## RB-1 reproductions (all exact)

| item | reproduced | reference |
|---|---|---|
| TRT-SIGBIAS partials (the parent of the b control), from SIGAUD's daily table | 0.3431711 IS (439) / 0.5116271 HO (494), perm p 1e-4 | res_sigbias.json, equal |
| TRT-TFGAP partial (the TradFi open-hour trait), from TFTRAIT's stored tables with `tftrait.premise.gap_units` and `halves_trait` (seed as registered) | 0.6217297, n 203, bootstrap P*(<= 0.1) 0.0005; same 203 symbols | res_gap.json, equal |
| House 1h sigma of this pipeline (`sigaud.data.house_series` on by1h) vs SIGAUD's daily s1 and 24 h RV | BTC 715, SOL 715, HYPE 711 origins; max diff 0.0 / 0.0 | SIGAUD daily.parquet |
| Open bar = the bar opening 09:00 ET on an NYSE day | equals `tftrait.data.open_flags` on all 8,760 hours of 2026 (251 open bars) | |
| Session labels | equal `janrep.common.session_of` (2026), `tflate.common.session_of` (2026 .. 2027-06) and `costaud.premise.session_of` (Nov-Dec 2026) on every hour | |
| DST and holidays | 15 spot checks: EST and EDT open bars at 14:00 / 13:00 UTC across the 2025, 2026 and 2027 switches; 2025-01-09 (national day of mourning), Good Fridays 2025 and 2027 and a Saturday have no open; early closes keep the open | |
| Early close | 2025-07-03 cash bars are 10:00-12:00 ET only | |
| Calendar | the NYSE holiday list equals `features.seasonality.NYSE_HOLIDAYS` over 2024-07 .. 2027-12, and tflate's over 2026 .. 2027-06; early closes equal tflate's in 2026 | |

## Panels and QA

- **Universe:** SIGAUD's daily-table coins: by1h minus TradFi types and SPYUSDT. by1h holds no TradFi perp, and none of the pegged tokens (PAXG, XAUT, USDC, USDE, FDUSD); they are excluded by rule anyway (CRYTRAIT's lesson). 765 coins, delisted perps kept.
- **Tables:** data/research/crysess/days.parquet holds one row per coin and NYSE trading day, 251,650 rows over 493 NYSE days (2025-01-02 .. 2026-12-18). halves.parquet holds per-window bar counts and |z| sums.
  - 99.6 % of coin-days have all 24 bars valid, and 99.85 % have a valid open bar.
  - Every full non-early day has exactly 6 cash bars (10:00 .. 15:00 ET opens).
- **Binance arm:** the same tables from bn1h (VOVREP's read rule: refresh merge, filler runs removed), 180 coins and 108,271 rows. VOVREP's frozen bn_daily (the arm's controls) matches its premise hash.
- **Later read universe:** the lake carries Bybit LAST 1h for 92 symbols in December 2026: 55 crypto-type, 21 stock, 10 ETF, 4 commodity, 2 forex. Dropping PAXG and XAUT leaves 53 crypto perps, all of them by1h coins. This list is frozen in premise.json. All 53 are eligible in W1 (median 370 open bars). W2 has 120 NYSE days (2027-01-04 .. 06-25).

## Design fixed here (before registration; disclosed)

- **Halves:** SIGAUD's own halves, so the b / turnover / sigma / age controls are TRT-SIGBIAS's half tables:
  - IS 2025-01-01 / 10-01 / 2026-07-01;
  - HO 2026-07-01 / 09-24 / 12-18.

  The ideation's 2024-07 halves would start before by1h (2024-12-01) and its 30-day burn-in.
- **Floors:**
  - SIGAUD's 30 full daily origins per half;
  - at least 30 valid open bars per half;
  - for the share, at least 30 full NYSE days per half (all 24 bars valid, not an early close).
- **TRT-USOPEN-CRY statistic:** g = mean |z| of the valid open bars in the half.
  - Controls: SIGAUD's b, ln turnover, mean ln s24 and ln age (the ideation's list), plus 'other' = the coin-half's mean |z| over its other valid bars.
  - **Why 'other' was added (PS-1 d, decided before registration).** The code-path dry run on placebo columns (below) showed that a coin's all-hour mean |z| persists beyond b (partial 0.48 / 0.48). Without that control, the open-hour statistic would measure the coin's general z-scale, which is a TRT-SIGBIAS-like trait and not the open hour.
  - The ideation's exact control set is a registered arm.
  - The break-even read uses the open-hour excess g - other.
- **TRT-USHRVAR-CRY statistic:** u = mean over full NYSE days of (sum of squared 1h log returns in the 6 us_cash bars, 10:00-16:00 ET) / (the same over the day's 24 bars).
  - Controls: mean ln s24, ln turnover, ln age, and the coin-half's US-open g (the ideation's list).
  - The open bar is excluded from the share because it is the primary's quantity. The 7-bar version (09:00-16:00 ET) is an arm.
- **Rule (both ids, the ideation's bars):**
  - a segment passes iff rho >= 0.2 and the coin-bootstrap P*(rho* <= 0.1) < 0.10;
  - it fails iff the bootstrap p95 and the Fisher ub95 are both below 0.1.
  - SIGAUD's segment logic, Holm over the two ids, and the Fisher P(rho <= 0.1) as the analytic companion.

## Counts

| | IS (2025-01 .. 2026-06) | HO (2026-07 .. 12-17) |
|---|---|---|
| NYSE days per half | 185 / 186 | 58 / 59 |
| TRT-USOPEN-CRY units | 429 (median 186 / 187 open bars; min 31) | 490 (59 / 60; min 32) |
| TRT-USHRVAR-CRY units | 429 (median 184 / 184 full days) | 490 (58 / 58) |
| Monday-open arm (>= 8 per half) | 416 (35 / 36 Mondays) | 487 (11 / 12) |
| Asia-open arm (01:00 UTC weekday bars) | 429 | 490 |
| young arm (mean age < 180 d in half 1) | 130 | 27 |
| Binance arm | 114 | 163 |
| Fisher SE(z) | 0.050 | 0.047 |

## Power: a counts-only placebo pilot (VOVREP's lesson)

The open hour's own between-coin variance cannot be measured without looking at the target. So the pilot takes each coin-half's per-coin noise from placebo hours on the same coins and days:
- for the open hour, the bar opening 03:00 ET;
- for the share, the 00:00-05:00 ET block.

The target's residual trait SD is then stated as an assumption.

- **The placebo hour has no coin-level spread of its own.** Its residual between-coin variance equals its sampling noise: reliability 0.04 / 0.15 IS and 0 / 0 HO after the controls. If the open hour behaved like the 03:00 ET hour, there would be nothing to find and the power would be about 0.
- **Trait-SD grid for TRT-USOPEN-CRY.** tau is the residual SD of the true open-hour mean |z|; kappa = 2 allows the open hour's per-coin noise to be twice the placebo's, since its |z| is larger. Power at a true rho of 0.41 (TRT-TFGAP's 0.62 shrunk by a third):

  | tau | IS, kappa 1 / 2 | HO, kappa 1 / 2 |
  |---|---|---|
  | 0.05 | 0.13 / 0.01 | 0.01 / 0.00 |
  | **0.10** | 0.96 / **0.62** | 0.62 / **0.11** |
  | 0.15 | 1.00 / 0.98 | 0.98 / 0.72 |
  | 0.20 | 1.00 / 1.00 | 1.00 / 0.97 |

  - **Stated power** (tau 0.10, kappa 2): 0.62 IS, 0.11 HO.
  - The first draft stated kappa 1 (HO 0.62). It was changed to kappa 2 before registration, because the open hour's |z| is larger than the placebo's. Disclosed.
- **TRT-USHRVAR-CRY.** Here the placebo block's share does have a coin trait (residual reliability 0.45 / 0.46 IS, 0.34 / 0.31 HO), so the pilot uses the placebo's own reliabilities. Power at a true rho of 0.41 is **0.39 IS, 0.07 HO** (0.70 / 0.20 at 0.5).
- **At an observed rho** of 0.2 / 0.25 / 0.3 the power is 0.50 / 0.85 / 0.98 in either segment.
- **IP-1.** TRT-USOPEN-CRY's stated holdout power is 0.11, below 0.5, so **TRT-USOPEN-CRY-L** is registered with the block.
  - Setup: 53 coins; W1 is by1h 2025-07-01 .. 2026-12-17 (frozen tables), W2 is the lake's 2027-01-04 .. 06-25. It reads on or after 2027-07-06.
  - Power at the stated case is 0.41 (reliabilities 0.77 / 0.49); 0.27 / 0.53 at an observed 0.2 / 0.3.
- **Not registered.** TRT-USHRVAR-CRY's holdout power is also below 0.5 (0.07). IP-1 would call for a later read, but neither the brief nor the ideation names one. That is left as a desk decision (register a TRT-USHRVAR-CRY-L before 2027-01-04, or accept that an IS-only pass is not a lead).

## Seen before registering (disclosed)

- **Counts and panel QA,** and the two parents' statistics.
- **The placebo pilot's within-half variance decompositions.**
- **A dry run of the frozen test code on placebo columns only** (data/research/crysess/dryrun/). It exercised every code path without any target column:
  - open_z was replaced by the 03:00 ET bar;
  - the cash share by the 00:00-05:00 ET share;
  - the Asia bar by the all-hour mean |z|.

  Its outputs:
  - The 03:00 ET bar's mean |z| does not persist: partial 0.10 IS / 0.06 HO with the 'other' control, 0.09 / 0.05 with the ideation's controls.
  - The 00:00-05:00 ET variance share does persist: 0.37 IS / 0.31 HO under the share's controls. Its log ratio-of-sums version does not (0.04 / 0.10). A coin's intraday variance profile is a trait, and a cash-hour share could pass partly for that reason. The registration therefore adds an arm that controls for the 00:00-05:00 ET share.
  - A coin's all-hour mean |z| persists beyond b (0.48 / 0.48). This is why 'other' joined the primary's controls.
  - Cross-venue agreement of the placebo hour's mean |z| (Binance vs Bybit, same coin and half) is 0.92-0.99.

  **Not seen:** any coin's open-bar |z| or cash-hour share, their persistence, or their reliability.

## Priors (charter v3, trait cap 0.15)

- TRT-USOPEN-CRY: min(0.4 / 3, 0.15) = 0.133.
- TRT-USHRVAR-CRY: min(0.35 / 3, 0.15) = 0.117.
- TRT-USOPEN-CRY-L: 0.133.
- tier3a_eligible is false for every id (no trading claim).

## Mistakes / corrections before registration

- The ideation's IS halves (2024-07 / 2025-07 / 2026-07) start before by1h exists. Replaced by SIGAUD's halves.
- The ideation's open-day counts (260 / 261 / 66 / 63) are calendar upper bounds without the data start, the burn-in or holidays. The real counts are 185 / 186 / 58 / 59 NYSE days.
- An operator-precedence bug in the pilot's filter (`np >= 10 & w`) was caught in review and fixed before the pilot's first run.
