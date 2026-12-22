# MODX catalogue: model families, their assumptions, checks, transforms, estimator variants and declared grids (2026-12-22)

Program MODX puts every model family on one harness: `src/ai_trader/research/modx/harness.py`. All variants share the same splits, targets, scores and tests, so their results are comparable. Each family entry below gives:

- **A**: the assumptions;
- **check**: how to test them, with the harness function;
- **T**: the transforms each assumption requires;
- **E**: estimator variants;
- **G**: the declared variant grid. Every cell is a trial counted in the DSR and Holm.

Stage 1 (state-space / HMM) is registered and runs now. Stages 2-4 are registered with these grids (H-MODX-S2..S4). Each writes its exact per-cell thresholds into its own pending block before it runs.

## 0. Common rules (apply to every family)

- **Targets** (`harness.TARGETS`):
  - `z_next` = r_{t+1}/σ_{t+1|t}: density and point forecast.
  - `sign_next`: event.
  - Later: z over h bars (purge h), touch / first-passage (FPT labels), level outcome {hold, chop, break} (SRZ definition), spec A trade net R (gate).
- **Splits:** expanding purged walk-forward (purge = horizon, embargo ≥ 1 bar). CPCV (6 groups, 2 test) and PBO for selection. Segment by label time. The holdout is fitted once on data before the cutoff and is never used for selection.
- **Scores:**
  - density: log score (primary), PIT histogram, Berkowitz;
  - events: Brier, log loss, reliability / ECE / Murphy decomposition;
  - economics: net R per trade, HAC t, stationary block bootstrap by entry day, DSR counting every variant.
- **Inference:** DM-HAC with the HLN factor; Holm within a declared family; MCS when many families compete.
- **Assumption card** (`harness.series_checks` on inputs, `harness.residual_checks` on Φ⁻¹(PIT)): ADF + KPSS, Ljung-Box on levels and squares, ARCH-LM, JB, skew / excess kurtosis, Hill α, minimum fractional d. Every model run logs it. A failure is explained through the card before a family is dropped.
- **Complexity budget:** linear or classical first. A complex model must beat the best simple one out of sample with a proper test.

## 1. Non-stationarity handling (input transforms; each is a declared variant where relevant)

| transform | when | harness | caveat |
|---|---|---|---|
| log return / difference | price-like series; ADF fails on levels | — | Loses level memory (distance to levels). |
| vol standardisation z = r / σ_{t\|t-1} (EWMA 0.94; robust_bc; HAR) | always for returns (house rule 1.1) | frame.enrich_bars | The σ model is itself a choice. Report z under EWMA and under HAR in later stages. |
| fractional differencing, minimal d passing ADF | level features: log price, distance to S/R, cumulative flow | `min_frac_d`, `frac_diff` | Fit d on training data only. Window truncation at 1e-4. |
| rolling z-score (250 bars) | slowly drifting features (funding, OI, spread in bp) | — | Window choice. Lagged so that known_ts ≤ t. |
| rank-Gauss (training ECDF → Φ⁻¹) | heavy-tailed or bounded features for NN / kNN / SVM | `rank_gauss` | Monotone only. Fit on training data. |
| cross-sectional rank | panels | — | Removes level information. |
| detrending / deseasonalising (hour-of-week, weekend dummies) | intraday vol, flow; the TVTP "weekend regime" problem | — | Calendar fixed in advance. |
| regime conditioning | coefficients × filtered regime probabilities (house rule 1.4.2) | stage-1 states | Filtered probabilities only. |

## 2. State-space family (stage 1 runs the bold rows)

| model | A (assumptions) | check | T required | E (estimators) | G (declared grid) |
|---|---|---|---|---|---|
| **Local level** (time-varying mean) | Gaussian e, η; RW level; constant variances; level identifiable (SNR not at 0) | PIT, JB on Φ⁻¹(PIT), ARCH-LM on residuals, SNR boundary flag | Input z (vol-std) vs raw r; raw r violates constant variance | MLE (L-BFGS), fixed SNR q = 1e-4 (discounting) | {z, r} × {MLE, fixed} = 4 **(stage 1)** |
| **Local linear trend** | As above plus RW slope; slope variance identifiable | slope-variance boundary flag; convergence | Log price (non-stationary; diffuse init) vs cumulative z (vol-adjusted price) | MLE; smooth trend (level var 0, slope q 1e-6) | {p, cz} × {MLE, fixed} = 4 **(stage 1)** |
| **TV-beta regression** (RW coefficients) | Linear in x_t; Gaussian; diagonal W; x stationary | ADF/KPSS on x; residual card | x = lagged z, lagged s_zoo (both stationary) | MLE; fixed q = 1e-5 | {[1, z_{-1}], [1, z_{-1}, s_zoo_{-1}]} × {MLE, fixed} = 4 **(stage 1)** |
| Unobserved components with cycles | Stochastic cycle (damped), frequency identifiable | Spectral peak on training data; boundary on ρ | Log price / log RV | MLE (statsmodels UC cycle) | cycle {deterministic, stochastic damped} × period init {1w, 1m} (stage 2-scale) |
| **Kim (1994) switching state space** | Gaussian within regime; Markov regimes; collapsing approximation (Kim) | Restart spread; regime durations; PIT | z vs r | MLE, lockstep BFGS, 3 starts from 48 screens | {z, r} × (obs + state noise switch) = 2 **(stage 1)**; later: switching slope (LLT), switching AR(1) persistence on signed flow (stage 4) |
| Switching DLM with t errors | Scale-mixture t within regime | ν boundary | z | approximate (Kim + t via IRLS weights) | stage 2 |
| Particle filter SV (t innovations, leverage) | Latent log-variance AR(1); t / leverage | PIT; ESS; φ near 1 | r (not standardised) | Bootstrap PF + MLE (simulated, common random numbers), PMMH optional | {Gaussian, t} × {no leverage, leverage}; N = 500 particles (scale stage) |
| Dynamic factor model (Kalman) | k latent AR factors; idiosyncratic AR(1); stationarity | Bai-Ng / Onatski k; residual card | Standardised, stationary panel (z of returns, Δlog OI, funding z) | statsmodels DynamicFactorMQ (EM) | k {1, 2, 3} × factor order {1, 2} on L crypto 4h / 1d (stage 2) |

## 3. Regime / Markov-switching family

| model | A | check | T | E | G |
|---|---|---|---|---|---|
| **Gaussian HMM** | Gaussian emissions per state; first-order Markov; geometric durations | JB on Φ⁻¹(PIT); duration vs empirical run lengths; BIC across K | z vs raw r | EM with **5 random restarts** (best LL), states ordered by scale | K {2, 3} on z; K 2 on r **(stage 1)** |
| **Student-t HMM** | t emissions with ν estimated per state (floor 3) | ν-at-floor flag; restart spread | z vs r | ECM (Peel-McLachlan ν update), 5 restarts | K {2, 3} on z; K 2 on r **(stage 1)** |
| **MS-AR(1)** (Hamilton) | Switching mean, AR, variance; Gaussian | Converged; durations | z | statsmodels MLE with 5 random search reps | 1 **(stage 1)**; later AR order {1, 2}, t errors (own EM) |
| **TVTP** | Transition logit linear in a covariate known at t | Wald / LR of the slope vs constant transitions; covariate stationarity | Covariate stationary: vol ratio log(σ_.94 / σ_.99), \|s_zoo\| | statsmodels MLE, 5 search reps | driver {vol ratio, trend intensity} **(stage 1)**; later funding z, OI z, news tone |
| MS-GARCH(1,1) | GARCH within regime (Haas-Mittnik-Paolella: separate variance paths) | PIT; ν; persistence < 1 | r (raw: it models vol) | MLE (own; arch has none) | {N, t} × K 2 (scale stage) |
| HSMM (duration-dependent) | Explicit duration distribution (negative binomial / Poisson) instead of geometric | Duration fit vs empirical | z | EM with truncated durations (D_max 200 bars) | duration {Poisson, NB} × K {2, 3} (stage 2) |
| BOCPD / PELT | Piecewise-stationary segments | — | z, log RV | Bayesian online / penalised | descriptive (WS07 done) |

**Gate use.** Regime models feed the spec A gate through a *learned* state gate: in each fold, keep the states whose training trades had mean net R > 0. This is never P(win) and never a fixed "high-vol = off" rule. Kalman models feed it through drift agreement: the side of the trade times the predictive mean must be > 0.

## 4. Sequence models (stage 3; grid in H-MODX-S3)

| model | A | the usual failure | required handling | grid |
|---|---|---|---|---|
| LSTM / GRU 1×32 | Stationary input distribution; enough samples per parameter; scaled inputs | Unscaled or drifting inputs; MSE on fat tails; early stop at epoch 1 means the target carries no signal | RevIN or global training z, or rank-Gauss; Student-t NLL head or Huber; purged inner early-stop block; < 50k params | scaling 3 × window 3 × loss 3 × wd 2 × dropout 2, random 24 configs × 3 seeds |
| TCN (3 × 16, dilation 1/2/4) | Receptive field covers the window | Receptive field < window | Match dilation to the window | as above |
| Small transformer (2 layers, d 16, 2 heads) | Positional encoding; data ≫ params | Capacity ≫ data (MACROSP) | d ≤ 16; strong weight decay | as above |
| DLinear / NLinear | Trend + seasonal decomposition is linear | Fails when signal is in scale, not mean | Same targets as linear baselines | window 3 × target 3 |
| PatchTST-lite (patch 8, stride 4) | Channel independence; patches are informative | Zero-filled missing channels (RELX) | Mask, don't zero-fill; RevIN | as LSTM |
| N-BEATS-lite (2 stacks × 64) | Basis expansion; univariate | Overfits small samples | Ensemble of 3 seeds | as LSTM |

Every sequence model must beat ridge / logistic on **the same window and inputs** (complexity budget) and the best stage-1 model. Holm applies within each architecture; MCS across architectures.

## 5. Classifiers and distributional regressors (stage 2; grid in H-MODX-S2)

| model | key assumptions | check / required handling | estimator variants |
|---|---|---|---|
| Logistic L1 / L2 / elastic net | Linear log-odds; scaled inputs for the penalty; no perfect separation | Standardise on training data; VIF / condition number before and after compression | C log grid 1e-3..1e2; l1_ratio {0.2, 0.5, 0.8}; inner purged CV |
| Ordinal logit / partial-PO / location-scale | Proportional odds (violated by heteroskedasticity in OFX) | Brant-type test; use vol-standardised classes | PO, partial-PO, location-scale |
| Multinomial logit | IIA | Hausman-McFadden | L2 |
| LDA / QDA | Gaussian classes, equal (LDA) or unequal (QDA) covariances | Box's M; QQ of class-conditional inputs | shrinkage LDA; QDA reg {0.1, 0.5} |
| Naive Bayes | Conditional independence | Mutual-information check | Gaussian NB on rank-Gauss inputs |
| kNN | Meaningful metric; scaled inputs | rank-Gauss / PCA first | k {25, 100, 400}; distance weights |
| SVM linear / RBF | Scaled inputs; margin ≠ probability | Platt calibration required | C, γ grids on a subsample |
| Random forest / extra-trees | Exchangeable rows (violated by time-series dependence: use purged CV) | Purged CV; min leaf large | depth {3, 6}; min leaf 200 |
| HistGB / LightGBM / XGBoost | Same; overfit on low SNR | depth ≤ 3; monotone constraints; early stop on a purged block | lr 0.03; depth {2, 3} |
| GAM / splines | Additive smooth effects | Spline df by inner CV | SplineTransformer + logistic |
| NGBoost-style distributional regression | Correct parametric family (Student-t for z) | PIT / Berkowitz | HistGB on location and log-scale; t likelihood |
| Quantile regression / quantile GBM / quantile forest | Non-crossing; conditional quantile linear (QR) | Crossing rate; pinball | QR at {.05, .25, .5, .75, .95}; GBM quantile loss |
| Conformal prediction | Exchangeability, weakened to an ACI-style adaptive variant for time series | Coverage by segment | split conformal; ACI γ {0.005, 0.02} |
| Calibration | Monotone mapping, held-out fold | Reliability / ECE | none, Platt, isotonic, beta |

**Gate targets are E[R], not P(win).** Classify trade-R terciles or regress R with a quantile / Huber loss. Choose the threshold by maximising inner-CV mean R net of costs.

## 6. Feature compression

- **PCA:** factor count by Bai-Ng IC_p2, Onatski and 90% variance. Loadings must be stable across folds (Tucker congruence).
- **Hierarchical clustering:** average linkage, correlation distance 0.5. Replace each block by its mean or first PC. Report VIF and condition number before and after.
- **PLS:** supervised; k by inner CV.
- **Stacking:** stage-1 filtered state probabilities and Kalman drift as inputs to stage-2 classifiers. This tests whether latent states add information beyond raw inputs.

## 7. The user's geometric / reflexivity view, as testable models (stage 4; H-MODX-S4)

**(i) Level respect conditional on context.**

- **Unit:** an SRZ zone touch. Zone kinds: round numbers, prior day / week / month high-low, unswept 1h / 4h / 1d swings, leg origins, POC / VAH / VAL; the merged zones of SRZ stage A.
- **Outcome:** {hold, chop, break}, with the SRZ definitions (1σ back before 1σ beyond within 24h, 1m first-touch order). The null is the geometric / placebo-level rate.
- **Context covariates, known at the touch:**
  - **direction:** sign(s_zoo) relative to the approach direction (aligned = price approaching a level *in* the trend direction, i.e. the trend pushes into it), and the funding / OI change sign;
  - **intensity:** |s_zoo| terciles; vol regime (stage-1 HMM state); news tone where available (GDELT / sentiment cascade, read-only).
- **Models:** logistic with registered interactions only (kind × aligned × intensity), ordinal logit on {hold, chop, break}, and LightGBM depth 2 as a challenger. Clustered by day; purged monthly walk-forward.
- **Prior:** R-PX-4 holds unconditionally (break slightly more often). The user's view predicts that aligned × high-intensity approaches break much more, and opposed × low-intensity approaches hold more. The registered primary contrast is (aligned, persistent flow) − (opposed, non-persistent flow) in hold rate.

**(ii) A latent order-flow persistence state (reflexivity as a hidden variable).**

- **Input:** signed flow imbalance x_t = (buy − sell) / (buy + sell). Sources: lake flow_1m (and flow_3s for recent days), plus Binance 1m taker-buy volume (data/research/relx panels) for long history.
- **Models:**
  - (a) 2-3 state Gaussian / Student-t HMM on x_t;
  - (b) Kim switching AR(1): x_t = φ_{S_t} x_{t-1} + σ_{S_t} e_t, with a "reflexive" high-φ regime and a "dissipative" low-φ regime;
  - (c) TV-AR(1) Kalman: φ_t a random walk; the filtered φ_t is the persistence index.
- **Checks:**
  - Stationarity of x_t is expected (bounded). Its ACF in clock time is small (ACF(1) 0.03 at 1 s; RELX: negative at 5m after AR controls), so the state, not the mean, is the object.
  - Hour-of-week deseasonalisation first, to avoid the TVTP weekend artefact.
  - Student-t emissions, 5+ restarts.
- **Uses:**
  - (1) as the conditioning variable for (i);
  - (2) as a gate for spec A entries (persistent flow aligned with the trade);
  - (3) as a covariate for continuation after a level break (SRZ: median 1.9σ run).

All of stage 4 runs on the same harness and splits. The level touches come from the SRZ zone builder (src/ai_trader/research/srz/), which is reused, not rebuilt.

## 8. Stage plan

| stage | scope | status |
|---|---|---|
| 1 | Kalman LL / LLT / TV-beta, Kim switching LL, G/t HMM 2-3 states, MS-AR(1), TVTP. 21 series (8 crypto × 4h, 1d; GLD, TLT, QQQ 1d). Targets: z_next density / sign; spec A gate | registered H-MODX-1..9, F; **run 12-22** |
| 2 | Classifiers + distributional regressors + scale-stage models (MS-GARCH, t-SV PF, HSMM, DFM, UC cycles) + feature compression + stacking of stage-1 states | registered H-MODX-S2 (grid); per-cell rules before running |
| 3 | Sequence models (LSTM, GRU, TCN, transformer, DLinear / NLinear, PatchTST-lite, N-BEATS-lite) with scaling / window / loss variants | registered H-MODX-S3 |
| 4 | Geometry × reflexivity (levels × context × latent flow persistence) | registered H-MODX-S4 |
