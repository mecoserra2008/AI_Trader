# HFFX: testing framework for the ideas in Américo Serra, "High Frequency Finance and Algorithmic Trading — Portfolio Exam" (Aarhus, 2025-09-15)

Source: `1757941698240.pdf` (repo root, the user's own coursework). The plan was written on 2026-12-20, BEFORE any HFFX
statistic was computed. Hypotheses are in [research/hypotheses_pending/HFFX.yaml](../hypotheses_pending/HFFX.yaml); they are
appended to `research/hypotheses.yaml` when the run starts. No orders: research only.

## 1. What the paper claims, and what is worth testing

| # | Paper section | Idea | Claimed result | What our evidence and the paper's own design say | Keep? |
|---|---|---|---|---|---|
| A | §2 (XAG/USD ticks) | Stylised facts. Tick Hurst = 0.007, Ljung-Box Q = 10,384, TSRV = 0 | "Strongly mean-reverting; EMH rejected" | H ≈ 0 and huge Q at tick level are the signature of **bid-ask bounce / microstructure noise**, not a tradable mean reversion (TSRV = 0 says the same). On mid-quotes the effect should vanish. Our own micro study found Hurst ≈ 0.53 on 1 s signed flow (H-MS3, inconclusive). | Yes, as **diagnostic F0**: it sets the minimum bar size per instrument. |
| B | §3–7 | Hurst regime switch: rolling DFA H on 100 × 1 m; trend rule if H > 0.55, z-score MR rule if H < 0.45; ATR exits | Theory only (no backtest); E[SR] ≈ √(2\|H−0.5\|/(πσ²T)) | DFA on 100 points has a standard error of about 0.1, so the 0.45/0.55 bands are inside the noise. The TP formula 3·ATR·(H−0.5)² gives 0.03 ATR at H = 0.6, which is **below the round-trip cost**, so the rule loses by construction. The E[SR] formula has no derivation. The core claim is still testable: does a null-calibrated H forecast the next window's autocorrelation sign? | Yes, as **F1** (forecast test first, strategy only if it passes). |
| C | §8–13 | US-open percentage grid on S&P500 CFD: P0 at 14:30 UTC, α = 0.7 %, 2 levels per side, flat at 15:25 | IS 42 trades, PF 1.72, SR 1.39; OOS 4 trades | (1) **DST bug**: the 9:30 ET open is 13:30 UTC from March to November, so in about two thirds of the IS sample the window started 1 h after the open. (2) The sample is far too small. (3) A grid is short gamma over the window: it earns iff the within-window variance ratio is < 1 by more than costs. That precondition is testable directly and cheaply. | Yes, as **F2**, with the open time made DST-correct, spacing in σ units, many markets and sessions. |
| D | §14–18 | Hybrid SmartGrid (ADX ≤ 25) + "Overshoot" fade (price beyond a 5-bar extreme ± 3·ATR while ADX > 45). Random execution filter P = 0.2/0.5/1.0. TP 75 / SL 115 pips | EURUSD IS SR 1.82, OOS USDJPY SR 4.63, but max DD 23–34 % | The required hit ratio is 115/190 = 60.5 % before costs. SR 4.6 with a 23 % DD over 3 months is inconsistent. The random filter adds variance with no expected-value change, so a deterministic 0.2/0.5/1.0 size is equivalent and has lower variance. Prior from DCX/DCXT: the DC overshoot law is ≈ null and Type II has no edge after costs. This rule, though, is a **contrarian extension fade**, not DC continuation, so it is a distinct test. | Yes, as **F3** (component tests first). |
| E | §19–26 | Markov chain on 15 states (daily return quintile × range tertile), separate matrix per weekday, RF/GB layer | SR 3.0 on +1.0 % total; "100 % reliability" | 1,432 transitions over 5 × 225 cells is about 1.3 observations per cell, so the day-of-week matrices are noise (the "100 %" rows are single counts). `pd.qcut` on the full sample is **look-ahead** in the state edges. A chi-square on a 64 %-sparse table is invalid. Still, a discrete return × vol state machine is a sound low-complexity forecaster; our v0 regime cells are the same idea. | Yes, as **F4**: pooled matrix with shrinkage, edges fitted on the training window only, scored by log score. |

## 2. Common design (all families)

**Scale rule (the paper's own scale-invariance thesis, made testable).** Every window is in bars and every threshold is
in units of the instrument's own trailing σ (or ATR) at that bar size. One parameter set therefore maps onto every
timeframe without re-tuning. H-HFFX-12 tests whether standardised performance is homogeneous across timeframes, which
is what scale invariance predicts.

**Timeframes.** 1m, 5m, 15m, 1h, 4h, 1d bars (log returns). Ticks / 1 s are used only for F0 and for fill validation
and spread models. Each instrument's minimum bar size comes from F0: the smallest bar where the RV signature plot is
within 10 % of its plateau.

**Universe.**
- *Crypto (Bybit USDT perps)*: the PIT liquidity tiers of DCX (T1 BTC/ETH; T2 SOL, XRP, DOGE, BNB, ...; T3; T4–T5 only
  for F2/F4 as descriptive). Delisted names stay in (no survivorship). Klines from the DCX store.
- *Bybit TradFi perps*: DCXT tiers TT1–TT4 (QQQUSDT, NVDAUSDT, XAUUSDT, CLUSDT, ...). Never SPY / SPYUSDT.
- *BlackBull CFDs* (cTrader cache, `data/raw/blackbull_cache`, extracted 2026-12-20):
  - 1m bars: NAS100, SPX500, US500, XAUUSD, USOIL.F, UKBRENT.F, EURUSD, USDJPY, AUDUSD, ...
  - ticks for spreads / fills: XAUUSD (574 days), SPX500 (321), EURUSD (1,001), NAS100 (124).
- *Pairs*: the spread is always s = ln(P_A / P_B), with a hedge ratio from a rolling OLS of log prices on the training
  window and costs on both legs. Pairs:
  - BTC/ETH, ETH/SOL, SOL/AVAX;
  - XAU/XAG (Bybit XAUUSDT/XAGUSDT and the CFDs), CL/BZ (CLUSDT/BZUSDT; USOIL.F/UKBRENT.F), NAS100/SPX500;
  - QQQUSDT/SOXLUSDT is descriptive only (leveraged ETF decay).
  F1, F3 and F4 run on the pair spreads as well. F2 on a spread is the classic pairs grid.

**Costs and fills.**
- Bybit: taker 5.5 bp and maker 2.0 bp per side, plus half-spread from the DCX/DCXT spread models. A limit is filled
  only if the price trades through it by at least one tick (bars: low < level − tick for buys); otherwise no fill.
- BlackBull: the C0 and C6 commission schedules plus swap as in DCXT Part B, and real bid/ask on tick days.
- Every result is also reported at 1.5× costs.

**Splits and inference.**
- llm_in_sample before 2026-07-01, clean_holdout from 2026-07-01. Holdout exists for: crypto and Bybit TradFi
  everything; USOIL.F, UKBRENT.F, EURUSD; NAS100 ticks of July 2026. The NAS100/SPX500/XAUUSD 1m CFD bars end before
  the cutoff, so they are in-sample only and are flagged as such.
- Purged walk-forward with an embargo of the maximum holding time; CPCV (N = 10, k = 2) for PBO.
- Deflated Sharpe counting every variant in the family grid. Holm within each family.
- HAC (Newey-West) or day-clustered standard errors. Vol-standardised returns. Position size comes from a fixed risk
  per trade (risk engine convention); the paper's sizing formulas are not used.

**Baselines (every strategy test).**
- (i) Random entries with the same side mix, holding-time distribution and time-of-day profile.
- (ii) The same rule without its regime gate.
- (iii) The VOLTF volatility gate in place of the paper's gate (H or ADX).
- (iv) Buy-and-hold for long-biased books.

**Decision rule.** *Supports* requires all of:
- IS net mean > 0 with Holm p < 0.05;
- holdout with the same sign and t ≥ 1 (or, where the holdout is thin, a registered forward test);
- DSR ≥ 0.95, PBO < 0.5;
- beats baselines (i)–(iii).

*Contradicts* if the IS sign is reversed with p < 0.05. Otherwise *inconclusive*.

**Run order (gates save the multiple-testing budget).**
- P0: diagnostics F0.
- P1: the forecast or precondition test of each family (H-HFFX-1, -3, -6, -9).
- P2: a family's strategy tests run only if its P1 test is not contradicted.
- P3: the cross-timeframe test (H-HFFX-12) and the forward paper book for anything that supports.

## 3. Families

### F0. Microstructure diagnostics (from §2)
- Signature plot RV(Δ) for Δ ∈ {tick, 1 s, 5 s, 15 s, 1 m, 5 m}; TSRV and pre-averaged RV; noise-to-signal η.
- Lo-MacKinlay variance ratios VR(q) and DFA-H on **trade/bid prices vs mid-quotes**.
- Output: the minimum usable bar size per instrument, which feeds every other family.
- Test H-HFFX-0: tick-level anti-persistence (VR(2) < 1, H < 0.5) is explained by bounce, i.e. it is ≥ 80 % smaller
  on mid-quotes.

### F1. Hurst regime switch (from §3–7)
- **State.** H_t = DFA-1 Hurst of the last W log returns, W ∈ {100, 250, 500} bars. Regime bands are the 10th / 90th
  percentiles of H under a null of the same W from an AR(1)-GARCH(1,1)-t surrogate fitted on the training window, not
  the fixed 0.45 / 0.55. The rolling DFA is in Rust (incremental O(W) per bar).
- **P1 (H-HFFX-1).** The forecast test: a logit of sign(ρ̂₁ over the next W/4 bars) and an OLS of VR(4) over the next
  W/4 bars on H_t. Evaluated by DM on log score vs an intercept-only model and vs a model using trailing ρ̂₁ (does H add
  anything beyond plain autocorrelation?).
- **P2 rules** (the paper's, with the exit fixed):
  - Trend regime: long iff r_t > 0 and z20 > 1.5; short mirrored. z_k = (P − MA_k) / σ_k of price, in σ units.
  - MR regime: long iff z10 < −2.0; short iff z10 > 2.0.
  - Exits: TP = k_TP·ATR14 with k_TP ∈ {1, 2}; SL = 1.5·ATR14; time stop = W/2 bars.
- Variant grid: W (3) × k_TP (2) × TF (6) × universe class = fixed before the run. H-HFFX-2 is the net strategy test.
- Baselines: the same rules ungated (always on) and VOLTF-gated.

### F2. Session-open grid (from §8–13)
- **Sessions.** US cash open 09:30 America/New_York (DST-aware: 13:30 or 14:30 UTC), Europe 08:00 Europe/London, Asia
  00:00 UTC (crypto) / Tokyo 09:00 JST, plus the CME/Bybit TradFi re-open. Window length L ∈ {30, 55, 120} min.
- **Grid.**
  - Reference P0 = mid at the window start.
  - Geometric levels P0·(1 + α)^{±i}, i = 1..n, n ∈ {2, 3, 5}.
  - α = c·σ̂_L, where σ̂_L is the trailing 20-session median of the same window's realised σ, c ∈ {0.5, 1.0}. α is in σ
    units, not a fixed 0.7 % (fixed 0.7 % on a 55-min window is about 2.5σ on SPX, so it rarely trades, hence 42 trades
    in 9 months).
  - Each filled level gets a take-profit one level back toward P0. Everything is flat at the window end.
- **P1 (H-HFFX-3).** The precondition: within-window VR(1 m → L) < 1 at the US open, per market, Lo-MacKinlay
  heteroskedasticity-robust z, Holm across markets. If VR ≥ 1, the grid cannot earn and P2 is skipped for that market.
- **P2 (H-HFFX-4).** Grid net P&L per session > 0 after costs (bars + trade-through fills; validated on the tick days,
  and the bar-vs-tick fill error is reported).
  - Placebos: the same grid in a random L-minute window of the same day, and the same window on the previous day's
    clock time.
  - Markets: NAS100, SPX500, US500, QQQUSDT, NVDAUSDT, BTC/ETH/SOL perps at the US open (a crypto vol spike), XAUUSD/
    XAUUSDT, GER30 (15m only) at the Europe open, and the BTC/ETH and XAU/XAG spreads.
- **H-HFFX-5.** The paper's exact spec (14:30 UTC fixed, α = 0.7 %, n = 2, 55 min, SPX500) on 2024-08-01..2025-05-01
  and 2025-05-01..2025-08-06, to reproduce, then the DST-corrected version on the same dates. This is a reproduction,
  not a discovery test.

### F3. SmartGrid + extension fade (from §14–18)
- **Regime.** ADX14 (Wilder) on the bar series, buckets ≤ 25, 25–45, > 45.
- **Extension fade.**
  - Signal: P_t > max(P_{t−1..t−5}) + m·ATR14 → short; mirrored for longs; m ∈ {2, 3}.
  - Exits: TP = 1.0·ATR_entry, SL = 1.5·ATR_entry (the paper's 75/115-pip ratio 0.65 expressed in ATR); time stop of
    20 bars.
  - Active when ADX > 45 (the paper) and, as a contrast, in every bucket.
- **SmartGrid.** The F2 grid run continuously, recentred every 60 bars. Size is 1.0 / 0.5 / 0.2 by ADX bucket,
  deterministic, in place of the paper's random execution filter.
- **P1 (H-HFFX-6).** The extension fade's hit rate exceeds the cost-adjusted break-even (SL + c) / (TP + SL) in the
  ADX > 45 bucket. Binomial, clustered by day.
- **P2.** H-HFFX-7: net fade P&L > 0. H-HFFX-8: the hybrid's Sharpe exceeds the better of its two components (the
  diversification claim), by block-bootstrap difference.

### F4. Return × vol Markov state machine (from §19–26)
- **States.** At period P ∈ {1h, 4h, 1d}: return quintile × range (high − low) / open tertile, with the edges estimated
  on the training window only and frozen for the test fold (no full-sample qcut). 15 states.
- **Transition estimator.** Pooled 15 × 15 counts with a Dirichlet(κ·π̂) prior toward the marginal π̂; κ is chosen by
  inner time-series CV on log score. Day-of-week (daily) and hour-of-day (intraday) splits exist only as nested
  alternatives.
- **P1 (H-HFFX-9).** OOS log score of the pooled shrunk chain > the unconditional marginal (DM, NW). Also scored against
  (a) an AR(1) + HAR-vol ordered-logit and (b) the v0 regime cell, to show the chain adds something beyond what we
  already have.
- **H-HFFX-10.** Day-of-week matrices do not beat pooled (LR test and OOS log score). Prior: they lose, because there is
  about one observation per cell.
- **P2 (H-HFFX-11).** The paper's three rules, net:
  - MR: in VeryBearish, go long if P(next = VeryBullish) > θ.
  - Momentum: in Bullish, go long if P(next ∈ Bullish ∪ VeryBullish) > θ.
  - VolBreakout: in HighVol, go long if P(next = VeryBullish) > θ.
  - θ ∈ {0.25, 0.35}; mirrored shorts are included. The RF/GB layer is a challenger only (complexity budget: it must
    beat the linear ordered-logit OOS to be kept).

### Cross-timeframe test (H-HFFX-12)
- For each family that reaches P2, take the per-trade net return in units of the trailing σ at that bar size, across
  the six timeframes.
- Run a Cochran Q heterogeneity test. Scale invariance predicts I² < 25 %. A significant Q means the rule is
  timeframe-specific; we then report which timeframes carry it, without selecting post hoc for the forward book.

## 4. Implementation
- **Rust.** A new crate `crates/at-hffx` that reuses at-dcx's cost manifest and bar loaders:
  - rolling DFA-H (incremental);
  - ADX/ATR;
  - grid engine with trade-through fills and per-level TP;
  - extension-fade engine;
  - session clock with tz rules (chrono-tz).
  Run under the governor, ≤ 2 workers, `cargo clippy -p at-hffx --all-targets` clean.
- **Python** (`src/ai_trader/research/hffx_*.py`):
  - F0 diagnostics (signature plots, VR, TSRV);
  - F4 Markov estimation (Dirichlet shrinkage, inner CV) and every evaluation (DM, CPCV, DSR, Holm, Cochran Q);
  - the report `research/reports/hffx_<date>.md`.
- **Data.**
  - DCX kline store (crypto, TradFi perps);
  - `data/raw/blackbull_cache` (CFDs);
  - the lake for flow / ticks where F0 needs them.
- **Order.** F0 → P1 of F1–F4 (one batch) → P2 only where P1 is not contradicted → H-HFFX-12 → forward paper book for
  anything that supports (no live use without the usual approval path).
