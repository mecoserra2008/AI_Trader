# PORT: an honest portfolio audit (2026-12-07)

_Agent PORT, research only: no orders, nothing in live code, data/live, risk limits or the desk contract. Registered first:
H-PORT-1..3 (research/hypotheses.yaml, block PORT; diary "PORT design registered before results", 22:56 UTC). Code
`src/ai_trader/research/port_study.py`, tests `tests/test_port.py`. Data `data/research/port/` (build/, ext_*.parquet,
results.json). Lake as_of 2026-12-07T00:00Z. Cutoff 2026-07-01: **IS** = llm_in_sample, **HO** = clean_holdout. The LLM
decision layer is not tested here._

## The user's question, answered in plain words

_"How is the research going, what is done, what is missing, and are we heading toward a high risk-adjusted, sensible edge
built from complementary, decorrelated strategies?"_

1. **What we have is one bet, not a portfolio.**
   - Every strategy that earns money net of costs is a version of crypto trend following on 10-30-day horizons: spec A,
     spec B, the legacy trend_4h, tsmom, ema_stack, donchian and the geo rules.
   - Those versions are 0.5-0.9 correlated with each other.
   - Everything we tested that *is* decorrelated from trend loses money net of costs. That covers 1h mean reversion,
     positioning, calendar, shock fades, pairs, market making, intraday trend and the short grid. The one exception is
     funding carry, and its premium has decayed to about zero.
   - So the equal-risk mix of the in-sample winners holds about **2.5-2.7 effective bets**. It does **not** beat spec A
     alone, in either segment.
2. **The trend edge is real but thin.**
   - Spec A earns an annualised Sharpe of **0.90 (IS, 2021-07..2026-06)** and **1.35 (HO, 156 days)**. The HO figure has
     a 95% band of about ±3 at that length.
   - Measured on its own history, the edge is likely positive (PSR vs 0: 0.98).
   - It does **not** survive deflation for the number of strategy configurations this registry has tried. At N = 1000
     the threshold Sharpe is about 3.4 (DSR ≈ 0).
   - 2025 was flat (Sharpe 0.21).
3. **Direction of travel.**
   - Favourable on *process*: registered tests, an honest holdout, costs and funding included, failures recorded.
   - Not yet favourable on *the book*. We keep finding more trend, and more trend adds nothing (WS16: SPA p 0.60, PBO 0.42).
   - The missing pieces are return streams that are **structurally different from trend and positive after costs**.
     The best candidates are short convexity (the volatility risk premium), carry, and a market-neutral defensive
     cross-section (low-vol / quality).
   - Each is ranked below by prior and cost to test.

## 1. Inventory

R = net R per closed trade (1 R = the stop distance plus the cost budget; live costs; funding paid); STRESS trade layer
re-run as of 2026-12-07 (it reproduces STRESS's in-sample trade counts exactly). Sharpe is annualised from the daily
mark-to-market stream summed over the 23 perps of universe L (IS window 2021-06..2026-06, HO 2026-07-01..12-06). Capacity: at
1 R = 1.30 USD and 50-200 USD notional caps, no liquid-perp sleeve is capacity-bound; options and carry are bound the other way
(their minimum size is far above the $2-per-trade worst case).

| strategy / sleeve | evidence (verdict ids) | IS: R/trade (n), Sharpe | HO: R/trade (n), Sharpe | status |
|---|---|---|---|---|
| **spec A** `zoo_ew` (4h, 21-model trend zoo) | H-WS16-1 inconclusive/inconclusive (FRAGILE, CI [-0.004, +0.70]); STRESS SURVIVES; H-TR-16 funding drag supports; H-WKD-3 contradicts weekend entries | +0.292 (2,039), **0.65** (z 0.90) | +0.090 (135), **1.51** (z 1.54) | **paper** since 11-27 (H-WS16-15 kill monitor); forward expectation +0.1 R/trade |
| **spec B** `tsmom_30d` | WS16 benchmark (SURVIVES at the CI edge, no different from A) | +0.270 (2,558), 0.72 | +0.046 (176), 0.96 | **paper** (benchmark) |
| legacy `trend_4h` (ema_stack bracket 1.5×HAR stop, 3R target) | STRESS FRAGILE; WS16 cfg_ema_stack −0.146 R vs A (n.s.) | +0.057 (3,421), 0.32 | **+0.619 (305), 2.45** (crash-month shorts) | legacy: no new candidates since 11-27 |
| tsmom 1h / ema_stack 1h / donchian 1h | STRESS FRAGILE; H-PD2: TSMOM factor + long convexity, no alpha | +0.028 / +0.053 / +0.069 R; Sharpe 0.33 / 0.44 / 0.36 | +0.008 / +0.044 / +0.017 R; 0.31 / 0.42 / 0.28 | research only |
| geo_struct / geo_pivot_bo / geo_flag_bo | H-GT1/2 (noisier copy of trend); H-TF-3/4 contradict | +0.07 / +0.38 / +0.20 R; 0.13 / 0.64 / 0.49 | +0.03 / −0.14 / −0.09 R; 0.40 / 0.65 / 0.97 | research only |
| compression_breakout | STRESS FRAGILE (FAILS on closed trades) | −0.92 (882), −0.14 | −0.98 (51), −0.84 | research only |
| zscore_reversion / rsi_reversion (1h MR) | STRESS FAILS; P2 / H-T1 | −0.099 / −0.054 R; **−2.04 / −1.68** | −0.049 / −0.036 R; −1.02 / −1.24 | off (R-MAP) |
| funding_contrarian / oi_price_divergence | STRESS FAILS; H-P1/P2 | −0.016 / −0.028 R; −0.46 / −0.79 | −0.025 / +0.034 R; −0.91 / +0.79 | off |
| cme_gap_fill / weekend_drift_fade / weekend_shock_follow | STRESS FAILS; P8, H-W2/3/6 | −0.125 / −0.014 / −0.032 R | +0.009 / +0.066 / −0.38 R (9) | off |
| shock_regime (data-generated) | H-S2 HO supports (sign-only era); STRESS FRAGILE | +0.066 (6,103), 1.08 | −0.056 (687), −1.04 | **retired** (D5) |
| shock_desk / hs2_fade_blackout (data-generated) | STRESS FAILS | +0.010 / −0.087 R | **−0.161** / −0.039 R | **retired** (D5) |
| setup_c_proxy (BTC/ETH) | STRESS FAILS | −0.128 (597), −2.09 | +0.012 (79), 0.17 | **retired** (D5) |
| hrb2 R9 rebound (data-generated) | RB1, H-RB1-3 negative; STRESS FRAGILE | +0.009 (558), 0.05 | +0.663 (37), 2.80 | research only (not evidence: designed on HO) |
| xs v3 / v4 networks (cross-sectional) | H-XS1/2 support (vol forecasting, IC); H-XS3 contradicts; H-XS4 inconclusive: IC = the low-vol ranking; top-bottom quintile negative after costs | IC 0.05 (4h) | IC 0.05-0.08, = low-vol | **shadow** (context only) |
| XS-MOM 4h (TF folder, clean, funding) | H-TF-9 inconclusive | Sharpe 0.53 (daily, PIT universe) | **−1.76** | research only |
| IX quality ("shittiness") score | H-IX-1..4 **support both segments** (IC −0.03 to −0.08); H-IX-5 short D10 contradicts/inconclusive; H-IX-7 squeeze rate supports | short D10: −0.14 %/day, Sharpe −1.19 (2024-26H1) | −0.41 %/day, −1.84 | risk flag only |
| IX intraday trend (240 variants) / downside grid | H-IX trend/grid families: all lose net | negative gross at 1m-4h | negative | not a strategy |
| PX pairs / baskets (log ratios) | H-PX-10/12/16/17 contradict; H-PX-11 supports only because the gate switches a losing rule off | n/a (June) | negative | not a strategy |
| funding carry (H-C1, spot hedge assumed perfect) | H-C1 supports both (sign-era); decayed: 2021 +57 %/yr → 2025 +0.5 % → 2026H1 −4.8 % | daily Sharpe **4.6** (funding only, no basis risk) | **−0.07** (152 days) | untested forward (H-C1b registered, no runner) |
| MM (sub-account, rotating ~30 names) | H-MMR0-2 (tight quotes lose to adverse selection), H-WMQ-2 contradicts, WMM2: no scheme earns after fees | replay: +0.002 to +0.04 USD/day, CI spans 0 | ran live ~5 h on 12-05, stopped by the user | stopped |
| OPX short strangle (C2h) on real Deribit prints | H-OPXR-1/6/7 inconclusive (−0.12 % NAV/cycle; real-mark hourly stop ≈ breakeven); H-OPXR-5 DVOL > ATM supports; H-TF-15 VRP +6-8 vol pts IS, ~0 HO | folder's modelled surface only | 9 cycles, Sharpe ±4.7 band | not deployable ($2 worst case) |
| GX gold MM + XAUT 0DTE options | H-GX-7/8 support (settlement, variance by day); H-GX-1..6, 9..11 forward-only | n/a | recorder not yet started | forward design only |
| live desk (Claude, pegged entries) | H-LT1/2 insufficient (8 closed trades) | n/a | 8 closed: mean ≈ +0.08 R (desk-signals 6 trades +0.164 R, CI [−1.0, +0.83]) | **live** under hard limits |

## 2. Return streams and correlation

**Construction.**
- Daily mark-to-market streams for 22 STRESS units plus spec B. Each trade is marked at every 00:00 UTC close, and the
  increments sum to r_net exactly (checked to 1e-13).
- Three external streams: carry (equal to carry_book week by week, max |diff| 7e-18), XS-MOM and IX.
- Each stream is vol-standardised by its trailing 90-day sd.
- Candidates are the deterministic streams with at least 2 years of IS history. Excluded: the data-generated units, the
  flow units, IX, and carry (whose measured vol omits basis risk; it is used as a sensitivity only).
- **The selected set S** (IS mean > 0) has 11 members: zoo_ensemble, spec B, trend_4h, tsmom, ema_stack, donchian,
  geo_struct, geo_pivot_bo, geo_flag_bo, compression_breakout and xs_mom. Ten are trend; xs_mom is the only one that is not.

| | IS (registered grid 2021-07-31..2026-06-30, 1,796 d) | HO (2026-07-01..12-03, 156 d) |
|---|---|---|
| ENB, all 25 streams | 8.3 | 7.7 |
| S: mean pairwise Pearson [one-sided 95 % upper bound] | **0.47 [0.50]** | **0.51 [0.58]** |
| S: mean pairwise Spearman | 0.39 (788-day grid) | 0.42 |
| S: effective number of bets | 2.7 | 2.6 |
| stress days (worst decile of BTC daily returns), mean pairwise Pearson [ub] | 0.53 [0.57] (180 d) | 0.49 [0.65] (16 d) |
| stress days: mean vol-std return of spec A / of the mix | +0.66 / +0.49 (788-day grid) | +0.25 / +0.06 |
| spec A corr with BTC daily return | −0.25 | +0.33 |
| per v0 cell (BTC start-of-day), mean pairwise Pearson of S | 0.37 (R5, R6) to 0.57 (R3) | 0.12 (R5, 20 d) to 0.56 (R6) |

**Correlations among the main streams.** Pearson is below the diagonal and Spearman above it. Abbreviations:

| code | stream | code | stream |
|---|---|---|---|
| A | spec A | car | carry |
| B | spec B | zsr | zscore_reversion |
| t4h | trend_4h | rsi | rsi_reversion |
| tsm | tsmom 1h | fc | funding_contrarian |
| ema | ema_stack 1h | oi | oi_price_divergence |
| don | donchian 1h | shk | shock_regime |
| piv | geo_pivot_bo | rb | hrb2 |
| xs | XS-MOM | | |

IS:

| |A|B|t4h|tsm|ema|don|piv|xs|car|zsr|rsi|fc|oi|shk|rb|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A |1|+0.77|+0.89|+0.47|+0.57|+0.48|+0.79|+0.34|+0.02|-0.12|-0.05|-0.21|-0.04|+0.02|+0.27|
| B |+0.85|1|+0.72|+0.34|+0.42|+0.35|+0.72|+0.29|+0.03|-0.12|-0.04|-0.16|-0.02|+0.04|+0.19|
| t4h |+0.88|+0.77|1|+0.37|+0.46|+0.37|+0.81|+0.36|-0.03|-0.07|-0.04|-0.25|-0.16|+0.01|+0.31|
| tsm |+0.62|+0.54|+0.50|1|+0.85|+0.75|+0.34|+0.17|+0.07|-0.52|-0.21|-0.29|+0.12|+0.15|+0.17|
| ema |+0.71|+0.60|+0.61|+0.91|1|+0.82|+0.40|+0.22|+0.06|-0.41|-0.15|-0.32|+0.08|+0.10|+0.21|
| don |+0.63|+0.56|+0.52|+0.85|+0.87|1|+0.34|+0.18|+0.05|-0.44|-0.19|-0.23|+0.12|+0.11|+0.14|
| piv |+0.84|+0.81|+0.81|+0.53|+0.59|+0.58|1|+0.36|-0.03|-0.12|-0.07|-0.24|-0.11|+0.01|+0.20|
| xs |+0.36|+0.29|+0.35|+0.23|+0.28|+0.23|+0.35|1|+0.05|-0.05|-0.03|-0.10|-0.09|-0.02|+0.16|
| car |+0.06|+0.06|+0.04|-0.02|-0.02|-0.08|+0.02|+0.04|1|-0.02|+0.03|+0.06|+0.10|+0.04|-0.10|
| zsr |-0.16|-0.16|-0.12|-0.57|-0.47|-0.49|-0.15|-0.07|+0.10|1|+0.37|+0.18|-0.13|-0.17|-0.00|
| rsi |-0.14|-0.15|-0.08|-0.37|-0.32|-0.38|-0.20|-0.05|+0.20|+0.52|1|+0.06|-0.14|-0.15|+0.00|
| fc |-0.34|-0.26|-0.36|-0.36|-0.41|-0.37|-0.34|-0.11|-0.04|+0.18|+0.13|1|+0.17|-0.06|-0.14|
| oi |+0.06|+0.09|-0.14|+0.24|+0.17|+0.21|+0.03|-0.03|+0.05|-0.14|-0.10|+0.10|1|+0.06|-0.20|
| shk |+0.04|+0.04|+0.01|+0.19|+0.13|+0.18|+0.03|+0.02|-0.11|-0.28|-0.36|+0.01|+0.10|1|-0.03|
| rb |+0.19|+0.16|+0.26|+0.17|+0.19|+0.15|+0.18|+0.09|+0.04|+0.01|+0.02|-0.13|-0.14|-0.04|1|

HO:

| |A|B|t4h|tsm|ema|don|piv|xs|car|zsr|rsi|fc|oi|shk|rb|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A |1|+0.84|+0.78|+0.51|+0.51|+0.42|+0.75|+0.24|+0.09|-0.14|-0.10|+0.09|+0.14|+0.12|+0.08|
| B |+0.84|1|+0.75|+0.36|+0.32|+0.29|+0.74|+0.21|+0.17|-0.19|-0.11|+0.11|+0.25|+0.10|-0.08|
| t4h |+0.72|+0.79|1|+0.36|+0.36|+0.28|+0.79|+0.28|-0.00|-0.15|-0.04|-0.03|+0.07|+0.03|+0.07|
| tsm |+0.76|+0.54|+0.37|1|+0.88|+0.71|+0.32|+0.34|+0.12|-0.49|-0.28|-0.24|+0.08|+0.03|+0.28|
| ema |+0.77|+0.51|+0.48|+0.91|1|+0.76|+0.38|+0.29|+0.08|-0.40|-0.22|-0.30|+0.04|+0.01|+0.30|
| don |+0.76|+0.51|+0.28|+0.92|+0.87|1|+0.34|+0.24|+0.11|-0.44|-0.33|-0.28|+0.06|+0.02|+0.22|
| piv |+0.92|+0.87|+0.80|+0.60|+0.65|+0.61|1|+0.23|+0.06|-0.05|-0.12|+0.00|+0.08|+0.13|-0.05|
| xs |+0.32|+0.26|+0.35|+0.35|+0.34|+0.25|+0.28|1|+0.12|-0.28|-0.22|-0.17|-0.08|-0.01|+0.07|
| car |+0.05|+0.09|+0.01|+0.09|+0.05|+0.09|+0.04|+0.18|1|+0.01|-0.04|+0.07|+0.14|+0.10|-0.12|
| zsr |-0.15|-0.16|-0.11|-0.46|-0.37|-0.32|-0.08|-0.26|-0.13|1|+0.44|+0.18|-0.17|-0.00|-0.05|
| rsi |-0.28|-0.30|-0.07|-0.54|-0.37|-0.44|-0.20|-0.16|-0.07|+0.60|1|+0.05|-0.11|-0.18|-0.01|
| fc |+0.10|+0.16|+0.08|-0.12|-0.18|-0.08|+0.12|-0.11|+0.09|+0.26|-0.01|1|+0.21|+0.04|-0.18|
| oi |+0.60|+0.51|+0.21|+0.65|+0.53|+0.67|+0.47|+0.04|+0.09|-0.30|-0.54|+0.18|1|+0.14|-0.23|
| shk |+0.07|+0.04|-0.24|+0.27|+0.07|+0.26|-0.01|-0.04|+0.01|-0.28|-0.64|+0.08|+0.41|1|+0.01|
| rb |-0.04|-0.28|-0.10|+0.12|+0.16|+0.04|-0.12|+0.08|-0.07|-0.03|+0.08|-0.18|-0.15|-0.03|1|

**What the correlations say.**

1. **The trend versions are one bet.**
   - Spec A vs spec B, trend_4h and geo_pivot_bo: 0.77-0.92 in both segments.
   - The 1h trend trio (tsm, ema, don) correlates 0.85-0.92 within itself and 0.5-0.8 with spec A.
2. **The decorrelated streams are the losers.**
   - 1h mean reversion is a natural trend hedge: −0.4 to −0.6 vs 1h trend, −0.1 to −0.3 vs spec A. But it loses
     (IS Sharpe −1.7 to −2.0).
   - funding_contrarian (−0.34 vs A IS) also loses.
   - Holding them as a hedge costs more than the hedge is worth.
3. **Carry is the only decorrelated stream with a positive history** (0.02-0.09 vs everything).
   - Adding it lifts the mix's Sharpe from 0.88 to 1.18 (IS, 788-day grid, funding only).
   - Its HO return is about zero (Sharpe −0.07).
4. **oi_price_divergence changes character across segments.**
   - IS: corr −0.04 with spec A.
   - HO: +0.60 with spec A, +0.61 with BTC. It is a market-beta stream (H-PD2), and in a falling market it lines up with
     the trend shorts.
5. **No regime decorrelates the trend family.** Within every v0 cell with ≥ 20 days, the mean pairwise correlation of S
   is 0.37-0.57 IS.
6. **Trend behaves like crisis insurance.**
   - On the worst-decile BTC days, spec A's vol-standardised return is positive (+0.66 IS, +0.25 HO).
   - Its correlations do not rise much in stress (0.47 → 0.53 IS).
   - This is the long-straddle shape H-TR-13 found, and it is the one complementary property we already own.

**Marginal contribution to the equal-risk mix (leave one out, change in the mix's Sharpe).**

| member | IS: Δ | HO: Δ | reading |
|---|---|---|---|
| geo_pivot_bo | +0.08 | −0.01 | |
| xs_mom | +0.03 | **−0.22** | the only non-trend member; it helped in-sample and was the worst member in HO (own Sharpe −1.71) |
| spec A (zoo_ensemble) | −0.01 | **+0.12** | |
| trend_4h | −0.04 | **+0.14** | |
| all others | within ±0.05 | within ±0.05 | |

A member adds to the mix only if its own Sharpe exceeds the mix's Sharpe times its correlation with the mix. At a
correlation of 0.75-0.94 that needs a Sharpe almost as high as the mix itself. That is why one more trend clone adds
nothing.

## 3. PORT verdicts (holdout read once)

| id | claim | IS | HO | verdicts IS / HO |
|---|---|---|---|---|
| H-PORT-1 | equal-risk mix of S beats spec A (Sharpe) | mix 0.900 vs A 0.900: diff **−0.0003**, CI [−0.33, +0.30], p 0.50 (first row, 788-day grid: +0.11, p 0.32) | mix **0.66** vs A **1.35**: diff **−0.69**, CI [−2.72, +0.28], p 0.83 | **contradicts / contradicts** |
| H-PORT-2 | mean pairwise corr of S < 0.30 overall and < 0.50 in stress | 0.47 [ub 0.50]; stress 0.53 [ub 0.57] | 0.51 [ub 0.58]; stress 0.49 [ub 0.65] | **contradicts / contradicts** |
| H-PORT-3 | mix's DSR (N = 1000) > 0.95 and HO mean > 0 | Sharpe 0.90, PSR(0) 0.98, mean p 0.033; **DSR ≈ 0** (SR₀ 3.4; N = 100: SR₀ 2.6, DSR 4e-5) | mean +0.031 σ/day, Sharpe 0.66, p 0.34 | **inconclusive / inconclusive** |

- Holm over the one-sided p-values: H-PORT-1 / H-PORT-3 HO 0.83 / 0.67.
- 9 result rows are in research/hypotheses_results.jsonl: the first 6 plus 3 corrected in-sample rows.
- **Deviation, disclosed.** The first analysis built the in-sample grid from the dates on which *every* candidate had data.
  setup_c_proxy has only 15m history from 2024, so that grid started 2024-05-04 instead of the registered 2021-06-01.
  - It was logged as a diary "mistake" before the fix was computed.
  - The in-sample rows were recomputed on the registered grid and recorded as new rows; the old rows were kept.
  - Neither S nor the holdout grid changed.
- **DSR caveat.** V[SR] is the cross-sectional variance of the candidates' Sharpe ratios, which is wide because the 1h
  mean-reversion streams lose hard. That makes SR₀ strict.
  - The verdict does not hinge on it: spec A alone has the same DSR ≈ 0.
  - Without any trial correction, the mix and spec A are each about 98% likely to have a positive Sharpe in-sample.

## 4. The honest expected risk-adjusted return of the current book

**What is running:** spec A and spec B on paper (one trend position at a time across sleeves), the live desk under hard
limits (8 closed trades, mean ≈ +0.08 R), xs shadows. MM is stopped.

**The forward expectation is the trend sleeve's**, because nothing else contributes.

| segment | spec A annualised Sharpe |
|---|---|
| IS | 0.90 |
| 2025 | 0.21 |
| 2026H1 | 0.66 |
| HO | 1.35 (≈ ±3) |

- **Central forward estimate: about 0.3-0.5 annualised for the unconstrained 23-perp stream.** This shrinks the IS
  figure for trials and for 2025, and treats the HO as one bear-trend regime.
- That is about +0.1 R per trade at ~30 trades/month.
- At the live engine's 3 slots and 1.30 USD per R, that is about +0.6 USD/month (WS16) with a one-year drawdown median of
  −15 USD.
- Equal-weighting more sleeves does **not** raise this. HO: the mix of all candidates has Sharpe −0.01, and the S mix
  0.66 < spec A.
- **Do not plan on the HO's 1.35-2.45** (spec A, trend_4h): those came from shorts held through a −41% BTC slide.

## 5. Gaps: the decorrelated sources we lack

Ranked by the prior of a positive net-of-cost stream that is decorrelated from trend, and by the cost of testing it.

| source | existing evidence | prior (net > 0 and corr with A < 0.3) | cost to test | verdict |
|---|---|---|---|---|
| **Market-neutral defensive cross-section** (long low-vol / high-quality, short the opposite, beta-neutral, weekly) | low-vol ranking IC 0.04-0.08 in both segments (H-XS1/2, H-XS4 secondary); quality score IC supports both segments (H-IX-1..4); short D10 alone loses to squeezes (H-IX-5, H-IX-7) | 0.20 | low (lake + xs_v4 cache, existing code) | **test next** |
| **Carry / funding harvest** | H-C1: real, decorrelated (0.02-0.09), Sharpe 2.8 IS but decayed to ~0 (HO −0.07, 2026H1 −4.8 %/yr); regime premium (leverage mania) | 0.30 for "positive when funding is high", 0.10 always-on | low-moderate (needs a spot leg and measured basis P&L) | **forward, conditional** |
| **Volatility risk premium (short convexity)** | DVOL > RV +6-8 vol pts IS (t 2.5), ~0 HO (H-TF-15); DVOL > ATM (H-OPXR-5); weekend IV overpriced (H-W7) but the trades lost (H-OPT1-3); real-mark strangle ≈ breakeven (H-OPXR-7). Structurally the ideal complement: trend is a bought straddle (H-TR-13) | 0.15 | high (options authorisation; a 0.1-lot minimum vs $2 worst case; GX/OPT4 forward data) | **park** until authorised |
| Basis (dated futures vs perp) | none in the lake (index bars sparse) | 0.15 | high (new data source: the user's call) | ask the user |
| Mean reversion to offset trend | 1h MR loses (−1.7 to −2.0 Sharpe IS); 1m-4h alts revert gross but costs exceed (IX); pairs no edge (PX); MM no edge after adverse selection (WMQ, MMR) | 0.05 | already spent | **noise; stop** |
| Calendar (weekend / Monday / sessions) | P8, H-DOW1, H-W2/3/6, H-WKD-3, H-TF1-5: no direction | 0.03 | spent | **noise; stop** |

**Noise to stop spending on:**
- more trend variants (SPA p 0.60, PBO 0.42);
- regime gates for trend (H-TR, H-RC1);
- direction from networks (NNX, NNE, XS: Brier skill ≈ 0);
- levels and zones (SRZ: they break more than random prices);
- positioning signals (funding contrarian, OI divergence);
- shock fades;
- intraday trend;
- pairs;
- tight market making.

None of them has a supported HO direction result net of costs.

## 6. The next 3 research steps (highest expected value for a diversified, high risk-adjusted book)

1. **XSD: a defensive market-neutral cross-section.** _(prior 0.20; about 1 day of compute)_
   - Register a weekly-rebalanced, beta-neutral long-short on universe L plus the xs_v4 liquid set: long the low-vol /
     high-quality tercile, short the high-vol / low-quality tercile.
   - Cap shorts, with a squeeze stop sized from H-IX-7. Net of costs and funding.
   - Success: a net Sharpe > 0 in both segments **and** a daily correlation with spec A < 0.3.
   - It uses the one direction-like effect that holds in both segments (the rank IC). It has never been tested as a
     *portfolio* with realistic turnover.
2. **CARRY-F: carry as a regime-conditional, forward-measured sleeve.** _(prior 0.30 conditional; cheap)_
   - Build the H-C1b runner with a *real* spot-perp hedge P&L, so that basis moves, spot fees and borrow are measured
     instead of assumed away.
   - Switch it on only when trailing funding is in its top tercile.
   - It is the only decorrelated stream with a positive history, and its main unknown is the hedge, not the premium.
   - It needs the user's decision on a spot leg.
3. **TREND-RISK: treat trend as one sleeve and size it as one.** _(prior 0.35; cheap)_
   - Collapse spec A / spec B / trend_4h into one risk budget.
   - Register book-level vol targeting (TF F1: IS paired +0.76, p 0.048; H-TF-14 HO inconclusive) and a
     correlation-aware cap of 2-3 same-side positions ≈ 1.3 bets (WS05).
   - This does not add alpha. It stops the book from silently tripling one bet. It also frames the real hunt: the
     next sleeve must be judged by its correlation with this one stream, not by its stand-alone Sharpe.

**Then, when authorised:** short-convexity defined-risk options (GX recorder, H-OPT4), as the structural partner of a
long-convexity trend book.

## Files

| file | contents |
|---|---|
| `src/ai_trader/research/port_study.py` | `build` / `analyse` / `insample_fix` |
| `tests/test_port.py` | MTM sums to r_net; statistics helpers |
| `data/research/port/results.json` | every number above |
| `data/research/port/build/` | per-symbol trades and daily MTM |
| `data/research/port/ext_*.parquet` | the external streams |
