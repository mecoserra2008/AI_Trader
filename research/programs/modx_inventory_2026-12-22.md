# MODX inventory: every model family fitted in AI_Trader, and what deserves a second look (2026-12-22)

This file computes no new statistics. Sources: `research/reports/*.md`, `research/hypotheses.yaml`, `research/hypotheses_results.jsonl` and the study modules. IS means llm_in_sample (before 2026-07-01). HO means clean_holdout. WF means walk-forward. L is universe L (23 Bybit perps); T is the 15 Bybit TradFi perps.

**Why this file exists.** The user's complaint (12-22) is that models were often run with one specification and dropped, when the failure may have come from an assumption: scaling, differencing, the distribution, the estimator. Two columns in each table address this:

- **single-spec?** Was only one specification or estimator run before the family was dropped?
- **likely assumption problem**: the assumption most likely to have caused the failure.

The "second look" list at the end ranks families by how much an untested variant could still change the verdict.

## 0. Plain-language summary

- **The repo has fitted over 30 model families.** Most were run with several specs, so single-spec failures are fewer than feared: about 12 families.
- **The recurring problems are estimator and assumption issues, not missing families:**
  - **Regime models**: one EM start or warm starts only; Student-t ν fixed at 4-5; Gaussian emissions on raw returns with kurtosis around 9; regimes fitted on raw returns that turn into volatility, weekend or funding states.
  - **Kalman models**: short windows push the state variance to the boundary (q̂ at the bound in 65% of fits; K about 1; Q̂ about 0). The model then collapses to a random walk or a constant.
  - **Classifiers**: P(win) is classified on a skewed P&L with a p > 0.5 gate (always flat).
  - **Networks**: "wins" that come from an input the baseline lacked, not from the architecture.
- **Two regularities recur across every family:**
  - Scale (vol, tails, touch probabilities) is learnable, and a linear model gets 50-98% of the gain.
  - Direction is not learnable at any horizon or architecture tried (AUC 0.50-0.55).
  - Stage 1 is designed to check whether the second regularity survives better-specified state-space and HMM models.
- **Never fitted at all:**
  - Kim switching Kalman, HSMM, MS-GARCH, particle filters / non-Gaussian SV, and a true Kalman dynamic factor model.
  - Most classical classifiers: LDA/QDA, naive Bayes, SVM, RF/extra-trees, GAM, NGBoost, quantile forests, conformal sets beyond ACI, ordinal models outside OFX.
  - Fractional differencing in any model.

## A. State-space / Kalman

| family | report; ids | target · assets · freq | specs tried | transforms | estimator | validation | result | single-spec? | likely assumption problem |
|---|---|---|---|---|---|---|---|---|---|
| LLT slope, vol-adaptive vs fixed gain | trend_state_space_2026-11-10; H-KF1 | log close · L · 4h | q grid {1e-4, 1e-3, 1e-2}; level noise 0; R_t = σ²_{t-1} | log price; tanh(slope / sd) | none (grid), diffuse init | split | IS t 1.49 (Holm 0.92); HO +0.022 | no | The two signals correlate 0.96, so the test has no power. Gaussian. |
| LLT signal-to-noise ratio q̂ | same; H-KF2 | 30-day trend P&L IC · L · 4h | 1 (rolling 180-day monthly MLE) | log price | concentrated diffuse MLE | rolling | q̂ at the lower bound in 65% of fits; IC -0.02 / -0.15 | **yes** | A 180-day window cannot identify a small state variance (pile-up at zero). Gaussian on fat tails. No prior / penalised MLE. Not vol-standardised. |
| kalman_llt in the trade layer | ws16; H-WS16-3 | trade R · L · 4h | 1 (q 1e-3) | as H-KF1 | none | split | -0.226 R vs zoo_ew | yes | Inherits H-KF1. Only one q. |
| Local-level fair value (fade) | kalman_fv_2026-11-16; H-KFD1 | log price · L · 1h/5m/1m | 1 model; fade grid 10 | vol-scaled | Gaussian QML of K, yearly refits | split + 6-day 1m HO | K ≈ 1, so fair value = last price; net -0.21 to -0.35 R | model yes; no LLT / switching variant | A local level on a random walk *must* give K ≈ 1. The model is misspecified for its purpose: it needs a mean-reverting state (AR(1) / OU), not a random-walk level. |
| Dynamic-beta pairs KF | same; H-KFD2 | spread innovation · 8 pairs · 1h/5m | 1 | log prices | MLE once (pre-2025), then frozen | test 2025+ | gross +0.025 R at 5m; net -0.2 R | yes | Q/R frozen after one fit; Gaussian; cost-dominated. |
| Kalman random-walk beta on a macro factor | ws08; H-WS08-20 | returns on NDX etc · daily | 1 | none | Q by MLE | expanding | ≈ constant beta | yes | Q̂ ≈ 0. Likely a true null (beta is stable). |
| Stochastic vol (Fuller log r²; on log RV) | vol_tournament; H-VM1-5 | daily RV · L+T | 3 | log r², log RV | QML Kalman | expanding, 30-day refits | sv_rv in the IS MCS (tied with log-HAR) | no | The log-χ² measurement assumes Gaussian returns (level bias). No particle filter / t-SV. |
| Rough vol (RFSV) / Volterra | rough_vol_2026-11-16; H-RFSV1/2, H-VOLT1 | RV · L · 1h-24h | 2 + kernel grid | hour-of-week deseasonalisation | moments / QLIKE | purged quarterly WF | ties log-HAR (QLIKE); Volterra contradicts | no | H biased low intraday by RV noise. |
| PCA / "DFM proxy" (factor lags, not a Kalman DFM) | macrosp_2026-12-13; H-MACROSP-* | US macro · monthly | many | expanding z | OLS | real-time vintages | 0/352 survive Holm | no | No true state-space DFM. Factor count disputed (Onatski 1 vs Bai-Ng 7-8). |
| Kalman betas in pairs / RV | relx_r2a, tsx, px_weekend | spreads | several q grids | log ratios | grid / robust t update | split | cost-dominated | no | none dominant |

## B. Regime switching / HMM / MS

| family | report; ids | target · assets · freq | specs | transforms | estimator | validation | result | single-spec? | likely assumption problem |
|---|---|---|---|---|---|---|---|---|---|
| WS07 regime zoo: ghmm2/3, thmm3, msar2, msvar3, tvtp3, BOCPD, PELT, k-means, GMM | ws07_2026-11-27; H-WS07-1..10 | r_d, RV_d · L · daily | 10 | r×100, log RV·1e4 | TVTPMSVAR EM, **2 starts at the first fit, then warm starts**; ν = 5 fixed | semiannual origins, filtered | ghmm3 lowers log-HAR QLIKE by 0.0026 (Holm 0.023); no direction 13/13; gating no help | no | Gaussian emissions on kurtosis 8.7. Fixed ν. Warm starts give local optima and flatter stability. Short-memory chain on long-memory vol. Raw (not vol-standardised) returns, so states are vol states. **No 4h. No Kim.** |
| ghmm3 as a trend gate | tr_retest_2026-12-04; H-TR-4 | trend R | 1 | — | WS07 | — | inconclusive (-0.054) | **yes** | 111 HO days in the high-variance state. A single, untested gate rule (state = high-vol → off). |
| TVTP MS-VAR (metals) | tvtp_msvar_2026-11-26; H-TVTP0-5 | XAU/XAG · 1h | 8 (K × p × {G, t5}) | r/EWMA σ, clip ±8; z-scored drivers | EM, 3 random starts + warm | expanding WF, filtered | +0.31 nats vs VAR, but mostly the weekend; TVTP − CTP +0.0075 (t 2.9) HO; rules never traded | no | Seasonality not removed, so a regime is "the weekend". ν fixed. Wald SEs under-cover. Only 9 months. |
| TVTP MS-VAR (crypto pairs) | intx_2026-12-20; H-INTX-4 | (z_A, z_B) · 4 pairs · 1h | K {2, 3} | vol-standardised, hour-of-week scaled | EM n_init 2, then warm | semiannual | CTP MS beats seasonal VAR (t 7.7-12.2); TVTP − CTP +0.0003-0.0017 | no | ν fixed; one non-converged refit. |
| SHMM pump-gate HMM | shmm_2026-12-20; H-SHMM-4 | 15m z + OI z + funding z · 120 low caps | **1** (K 3, t ν 4) | z clipped | custom EM, **hand-set single start**, ≤ 40 iterations | filtered, split | states = funding regimes; inconclusive | **yes** | Drivers in the emissions instead of the transitions (TVTP). One start. Fixed ν. Heterogeneous tokens pooled. Labelling picks a funding state. |
| 2-state MS-VECM | spreadsb_2026-12-10; H-SB-4 | spread legs · pairs · intraday | 1 | logs | approximate EM, single start, 50 iterations | OOS LL | +4.6 nats/day; no trading gain | **yes** | The variance switch stands in for fat tails (Gaussian). |
| Flow-state HMM | participants_2026-11-26; H-PART1 | 8 flow / book features · 5 perps · 1m | K 2-6 | robust per-symbol scaling | hmmlearn, **one random_state per fit** | FIT/HELD days | no K reached ARI 0.80 | no | **Non-stationary inputs** (spread in bp drifts with price): state shares 25% vs 78% FIT/HELD. |
| Macro HMM challenger | fundx_macro | macro z · monthly | 1 | expanding z | hmmlearn single init | descriptive | — | yes | Single init; short sample. |
| 15-state Markov chain | hffx_2026-12-20; H-HFFX-9..11 | next-bar state · 5 classes | κ grid | quantile bins | counts | split | beats marginal (vol); rules -18.5 bp | no | The skill is vol clustering. |
| Logistic trend-vs-MR switch | regime_switch_2026-11-08; H-TR3 | weekly trend − MR P&L | **1** logit | std features | monthly refits | WF | IC -0.02; coefficients flip | **yes** | Skewed sign target with a p > 0.5 gate (always flat); imbalance 37%. |
| TVAR / STVAR | intx; H-INTX-1/2 | multivariate · 15 perps · 1h/4h | thresholds × TF; γ grid | hour-of-week scaled | OLS per regime, multivariate t | semiannual | TVAR supports (vol / covariance); trading -6.5 to -13 bp | no | Gain is covariance, not mean. |

## C. Volatility / tails / jumps (scale models: mostly well explored)

| family | report; ids | specs | result | single? | assumption note |
|---|---|---|---|---|---|
| 25-model vol tournament (EWMA, GARCH/GJR/EGARCH-t, HAR family, log-HAR, panel) | vol_tournament; H-VM1-5 | 25 | log-HAR wins 1d; HO MCS keeps 22/25 | no | HO too short to separate. |
| WS04 vol specs (log-HAR + clock, HARQ, HAR-J, GARCH family × {N, t, skew-t}, FIGARCH) | ws04 | about 20 | loghar_cr best at 1h/4h; GARCH 25-63% worse intraday | no | **MS-GARCH, Realized GARCH, t-SV never run.** Raw intraday GARCH without a seasonality filter. |
| VOLTF M0-M6, P(vol up) logistic + isotonic | voltf_2026-12-13 | 7 + P1/P2 | M2 beats EWMA/GARCH; P2 adds only at 30m | no | — |
| Hawkes 2σ exceedances; Kou jump-diffusion | vol_signals H-VB4; jump_study H-JD1-4 | 1 each | lose to HAR-t; **H-JD1 IS row recorded from Inf/NaN** | yes | Robust σ already absorbs clustering; numerical overflow recorded as a verdict (integrity item). |
| Multivariate Hawkes; LP; skew-t; copulas | intx, ws05 | several | Hawkes contradicts by rule; t-copula / DCC support | no | Hawkes HO-only (~6 weeks with gaps). |

## D. Classifiers / ML / neural / sequence

| family | report; ids | target · assets · freq | specs | transforms | validation / calibration | result | single-spec? | likely assumption problem |
|---|---|---|---|---|---|---|---|---|
| MLP / XGB / ridge, daily vol | ml_signals; H-NN1, H-NN3 | log RV · L · 1d | 4 configs per family | std inputs | monthly WF, purge, embargo | MLP -8% QLIKE IS; XGB -15.7% HO; ridge -5.9 / -3.1% | no | Gain is information (weekday), not nonlinearity. |
| Same, direction | H-NN2 | 24h sign | 2 | std | Brier skill | AUC 0.50-0.55 | no | No signal. |
| Hourly MLP / XGB / ridge vol | ml_signals_round2, ml_hourly_xasset; H-NN8, 11, 12 | log(r²/s²) · L+T · 1h | several | std | monthly WF | supports (XGB -0.040 t -5.1; T MLP -0.176 HO) | no | — |
| Dilated CNN vs linear (1 s) | ml_micro; H-NN5/6 | 1m RV / sign | **1 config, 1 seed** | trailing-1h norm | 3 leave-days-out (not forward) | vol -0.8%; sign AUC 0.505 | **yes** | 11 days. Non-chronological folds. No time-of-day input. |
| Pruning / stability selection | sparsity; H-SP1-3 | daily vol | grids | — | WF | 95%-pruned equal; stability picks 0 inputs | no | Collinear substitutes break stability selection by construction. |
| KAN-like quantile net (PNN) | btc_pnn; H-PNN1-3 | BTC quantiles · 1h/1d | ~500 params | std, clipped | monthly WF, ACI | 1h -0.5% vs log-HAR-t; 1d none | no | ~2,000 daily rows too few. |
| xs.v3/v4 KAN-mix attention | xs_network, xs_v4; H-XS1-4 | relative-return quantiles · 1h | 3 arms × 3 seeds | — | quarterly purged WF | IC 0.05-0.08 (≈ low-vol rank); spread loses | no | Survivor universe; median-rank ≠ mean. |
| NNX-Q MLP distributional | nnx_results; H-NNX-1..7 | 7 quantiles 1/4/24h · 23 · 1h | 64-32, 3 seeds | std inputs, vol-std target | 20 purged WF refits | scale -1..-2% QS; P(up) AUC 0.51-0.54; LinQ ties | no | Over-fits in 1-2 epochs (low SNR). |
| NNE gen 1 (43 trials: VIB, MoE, distillation, JEPA/PatchTST/CfC, TabM, TSMixer) | nne_gen1_results; H-NNE-1..17 | NNX quantiles | grids | — | purged 5-fold, HO once, LORD++ | nothing beats LinQ | no | SNR limit; strict pooled deflation. |
| Barrier / first passage (t-mixture, GLM-L, hazard GLM, hazard net) | fpt_s1s2/s3; H-FPT-* | P(touch ±kσ) | many | NNX inputs + range RV | purged CV, ECE | GLM-L -2.3..-2.5%; nets never beat linear; **H-FPT-7..15 (incl. level magnets) never run** | no | — |
| Order-flow types: PO / partial-PO / MNL / location-scale ordered logit, LightGBM, MLP | ofx_2026-11-29; H-OFX-1..9 | 5-class ordinal z · 5m/1h | several | — | FIT vs HOLD days, MCS | PO = climatology (parallel slopes violated by heteroskedasticity); gains are vol | no | Proportional odds broken by heteroskedasticity, so it needs location-scale ordinal (done) and vol-standardised classes (not done). |
| GRU / TCN / MLP (Student-t heads) | ws12; H-WS12-1..5 | t(μ, scale, ν) 1/4/24h · 6 majors · 1h | 6k params, 2 lr, 3 seeds | std, clip ±5 | MCS | beat log-HAR-t 5-7% QLIKE; linear harx gets 78-98% | no | The baseline lacked the range input. |
| LightGBM meta-labelling of trend trades | ws12; H-WS12-6/7 | 1{net R > 0} | **1** (depth 3, 200 trees) | — | quarterly purged WF; take if p ≥ base rate | AUC 0.54-0.58; rejected trades still +0.14 R | **yes** | P(win) vs skewed E[R] mismatch: classify E[R] / quantiles, not the win. |
| LSTM on 1m flow | relx_r2b; H-RELX-38 | 5-min z-return · 10 names | **1** (1×32) | r/σ, S, \|r\|/σ | DM vs ridge / LP | OOS R² < 0; best epoch 1 | **yes** | Near-unpredictable target; no scaling / window / loss variants; MSE on fat tails. |
| DLinear / PatchTST | relx_r2b; H-RELX-39 | z and ln RV at 4h/24h · 1h panel | **1 each** | OI/funding zero-filled; std MSE joint | DM, MCS | worse than ridge on z; RV gain = input (Binance 1m RV) | **yes** | Zero-filled missing channels. Joint MSE over heterogeneous targets. No RevIN / window variants. |
| TAR (flow-switched) | relx_r2b; H-RELX-32 | 15m-4h returns | Hansen threshold | — | OOS vs AR(1) | linearity rejected IS; no OOS gain | no | Short-horizon reversal. |
| PCA residual s-score | relx_r2a/r3a | factor residuals | 3-PC | — | FM, DM | slope supports; book -50e-4/day | no | Below costs. |
| Analog / kNN | analogs, deep_analogs; H-ANA1 | BTC 24/72h vol and sign | 1 distance (+ unscaled) | vol-scaled | daily WF | QLIKE +16% worse than log-HAR-t | ≈ yes | Hand-set distance weights; no metric learning; k fixed. |
| TRX logit / LPM / attention / kNN / AR | trx_2026-12-20; H-TRX-2..4 | trend book "GOOD" over K bars | inner CV τ, m | std | purged WF | nothing beats base rate | no | Overlapping K-bar labels; P(good) vs E[R]. |
| FUNDX ridge / GBR / MLP | fundx, fundx_correction; H-FUNDX-20 | sector-adj stock returns | 3 | — | CPCV, PBO, DSR | GBR IC +0.016 (t 3.1) but adoption rule fails | no | Market-cap unit errors; contaminated rows in the frozen GBR. |
| MACROSP transformer / FNet | macrosp | US inflation | d16, 3 seeds | — | real-time | 30-60% worse than AR | no | ~1,800 overlapping windows; capacity far too large. |
| Logistic regime classifier, TRX, paperx | (above) | — | — | — | — | — | — | — |

## E. Geometry (levels) and order-flow persistence (the user's view)

**Levels.** SRZ stage A (srz_stageA_2026-12-06) is the most complete level study:

- **Zones covered:** unswept swings 1h/4h/1d, prior day / week / month extremes, opens, leg origins, POC/VAH/VAL and round numbers, over 23 perps and 5 years.
- **Hold rule:** 1σ back before 1σ beyond within 24h, using 1m first-touch order.
- **Overall result:** zones hold *slightly less* than placebo (-0.56 pp IS, t -7.8; -0.87 pp HO, t -5.2). This is the basis of rule R-PX-4 ("break slightly more often than hold").
- **Conditional reads:**
  - Confluence lowers hold.
  - First tests break more.
  - Support breaks more than resistance.
  - Unswept swings break most.
  - Calm states break more and overshoot about 2.1σ.
  - Approach speed, funding, OI and weekend change nothing.
- **Other level studies agree:**
  - intraday_geometry: round numbers break more than placebo; continuation after a sweep of the prior day / week extreme is the only robust cell.
  - pivot_geometry, vector_candles, PVSRA, POC / VA and floor pivots all equal their null (R-PX-5, R-PX-10).

**Never tested:** level respect conditional on **context direction relative to the approach** (with-trend vs counter-trend approaches, |s_zoo| intensity) or on a **latent flow-persistence state**. Both are the core of the user's view and are registered as stage 4 (H-MODX-S4).

**Order-flow persistence (reflexivity).**

- **Event-time trade signs persist strongly:** lag-1 ACF 0.33-0.39, power-law decay with γ 0.45-0.74 (H-MS3).
- **Clock-time signed flow barely persists:** 1 s ACF(1) 0.03-0.04; DFA Hurst 0.53.
- **Flow does not predict next returns after AR controls** (RELX-R2b; NNX tier B; flow_anomaly).
- **No latent persistence-state model has ever been fitted.** Flow states and composition were fitted, but not a hidden AR-coefficient regime or a switching persistence.

## F. Top 10 "deserve a second look" (ranked by how much an untested variant could still change the verdict)

| # | item | why it may have failed for the wrong reason | the variant(s) to run | stage |
|---|---|---|---|---|
| 1 | **Regime HMMs as direction / gate models** (WS07, H-TR-4, SHMM) | Gaussian or fixed-ν emissions on kurtosis-9 raw returns. 1-2 EM starts then warm starts. States fitted on raw returns become vol states, so direction information is swamped. The gate rule was "high-vol state = off", never learned on mean R. | Student-t with ν estimated, 5+ restarts, BIC; inputs vol-standardised (z) vs raw; 4h as well as 1d; learned gate on mean R per state | **1 (run now)** |
| 2 | **LLT / local-level Kalman trend** (H-KF1/2, H-KFD1, H-WS16-3) | q̂ at the boundary from 180-day windows; random-walk level on a random walk (K ≈ 1 by construction); Gaussian on fat tails; log price not vol-adjusted | Expanding-window MLE; LLT on vol-adjusted cumulative z; fixed-SNR (discounting) estimator; local level on z (time-varying mean) instead of price; switching (Kim) version | **1 (run now)** |
| 3 | **Kim switching Kalman / switching DLM** | Never fitted | 2-regime switching local level on z and on r | **1 (run now)** |
| 4 | **TVTP with economically meaningful drivers** (INTX, metals, SHMM) | Drivers were z-scores of funding / OI / RV and added ~0. SHMM put drivers in the emissions. The trend-intensity driver (the user's "context intensity") was never tried. | TVTP on vol ratio and on \|s_zoo\| (trend intensity) | **1 (run now)** |
| 5 | **Meta-labelling / trade gates** (H-WS12-6, H-TR3, TRX) | Classified P(win) or P(good) on a skewed payoff with a p ≥ base-rate or p > 0.5 gate, so rejected trades still earned +0.14 R | Classify E[R] / R-quantiles or rank by expected R; cost-aware threshold chosen in inner CV; calibrated probabilities | 2 |
| 6 | **LSTM / DLinear / PatchTST** (H-RELX-38/39) | One config each; best epoch 1; zero-filled channels; joint MSE on fat-tailed heterogeneous targets; no RevIN; short windows only | Scaling {RevIN, global z, rank-Gauss} × window {24, 96, 336} × loss {t-NLL, Huber, focal} × 3 seeds, vs ridge on the same window | 3 |
| 7 | **Ordered / multinomial classifiers of z classes** (OFX PO failure) | Proportional odds broken by heteroskedasticity: vol widens both tails | Ordinal logit on vol-standardised classes (z quintiles), location-scale ordinal, partial-PO | 2 |
| 8 | **Level magnets / level respect by context** (H-FPT-7..15 never run; SRZ unconditional) | Never conditioned on approach direction vs trend context or on a flow-persistence state | Stage-4 grid (levels × aligned / opposed context × intensity × flow state) | 4 |
| 9 | **Stochastic vol / MS-GARCH** | SV only via log-χ² Gaussian QML; MS-GARCH never run | t-SV by particle filter; MS-GARCH(1,1)-t 2 regimes (Haas-Mittnik-Paolella) | 2 (scale stage) |
| 10 | **Analog / kNN** (H-ANA1) | Hand-set distance weights; fixed k | Metric learning (Mahalanobis on PCA-compressed standardised features), k grid, kernel weights, vs log-HAR-t | 2 |

**Also noted (integrity, not a model):**

- The H-JD1 IS verdict was recorded from Inf / NaN statistics (jump_study). A corrected row should be written, as a new row, by whoever owns JD.
- The PARTICIPANTS HMM used non-stationary bp-spread inputs, which inflated PART4.

## G. Code that stage 1 reuses or replaces

- **Reused:**
  - statsmodels state space (UnobservedComponents, MLEModel): not used anywhere before MODX.
  - statsmodels MarkovAutoregression / MarkovRegression (exog_tvtp).
  - The hmmlearn C forward-backward (`_hmmc`) inside our own Student-t EM.
- **Not reused:**
  - `tvtp_msvar.TVTPMSVAR`: fixes ν; it remains the reference MS-VAR.
  - `features/state_space.llt_filter`: the vol-adaptive LLT with diffuse concentrated MLE.
- **New:** `src/ai_trader/research/modx/` (harness, models, data, stage1).
