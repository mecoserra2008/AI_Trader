# MODX stage 3b: robustness of the NLinear-t density result and a decision test (2026-12-22 / 23)

Registered in b64359c (research/hypotheses_pending/MODX_S3B.yaml) after the stage-3 results and before any fit. Full tables are in [modx_stage3b_tables_2026-12-22.md](modx_stage3b_tables_2026-12-22.md). Research only: no orders, and no change to live or paper risk. The shadow risk inputs were read, not modified.

## Plain-language summary

**What was asked.** Stage 3 found that a small linear sequence model with a Student-t output (NLinear-t) forecasts the 4h return distribution of crypto perps better than our Garman-Klass log-HAR and the HAR-standardised t-HMM. Two follow-up questions:

1. **Robustness.** Is the result real against the stronger volatility forecasters the repo already has?
   - RVX M0: the VOLTF log-HAR on 1-minute-based realised variance.
   - RVX M2: a ridge on 48 hourly Binance 1-minute RV lags.
   - ACFR V2_g2: the regime-dependent rough-volatility forecaster.
   Is it just "a linear Student-t", and do other architectures do better with a t output and more training?
2. **Decision value.** Does the better scale forecast improve a decision? Three were tested:
   - stop width and risk unit of the spec A trend book;
   - coverage of the next 4h move (relevant to the 4σ stop cap);
   - the shadow risk inputs v1 sigma as an alternative source.

**What we now believe.**

1. **The stage-3 density "win" was a win over a weak baseline. Against the 1-minute realised-variance forecasters it loses.** H-MODX-83 contradicts; H-MODX-81 contradicts.
   - Every one of the 16 Student-t-head cells (8 architectures × windows 96 and 336, up to 40 epochs) is worse than RVX M0 in-sample with Holm p(<0) < 0.05.
   - The best, NLinear-96 and the transformer at 96, are -0.0055 nats per bar vs RVX M0 in-sample. In the holdout NLinear-96 is about level with RVX M0 (+0.0012, t 0.3).
   - All cells lose to RVX M2 and ACFR V2_g2 in both segments, by 0.003-0.03 nats.
   - The plain linear Student-t (LIN-T) also loses to all three: -0.014 / -0.017 / -0.023 in-sample.
   - **Reading:** a model that only sees 4h bars cannot match forecasters built on 1-minute realised variance. The information is in the intrabar data, not in the model class. This is the same lesson as WS12 and RELX: the input decides, not the architecture.
2. **Among models that see only 4h bars, NLinear-t is the best and beats the plain linear Student-t (H-MODX-82 supports).**
   - At window 96: +0.008 nats in-sample (t 3.7), +0.014 in the holdout (t 3.6).
   - At window 336: +0.057 / +0.051. The fully parameterised linear-t overfits a 1,344-feature window, and its penalty choice sat at the top of the registered grid.
   - NLinear's tiny parameterisation (124-364 parameters) is the useful regularisation. It also beats every recurrent, convolutional, transformer and N-BEATS variant with a t output.
3. **At the 24h horizon nothing beats ACFR V2_g2 (H-MODX-84 inconclusive).**
   - LIN-T and NLinear-t at 24h are -0.008 to -0.011 nats vs ACFR in-sample (not significant) and about level with RVX M0 / M2.
   - The frozen ACFR forecaster (fitted through 2026-12-21) can only be compared forward. Its walk-forward series stood in for it historically.
4. **Decision tests: no improvement over the sigma in force (H-MODX-85 / 86 / 87 all inconclusive).**
   - **Spec A book with the stop width set by each sigma source** (2025 to 2026-12, 8 perps, median stop width matched to 4 × robust_bc):

     | sigma source | in-sample Sharpe | holdout Sharpe |
     |---|---|---|
     | robust_bc (in force) | 0.30 | 1.83 |
     | EWMA | 0.33 | 1.90 |
     | RVX M0 (shadow v1 sigma) | 0.35 | 2.06 |
     | ACFR | 0.34 | 2.02 |
     | NLinear-t | 0.28 | 1.97 |

     NLinear-t vs robust_bc: -0.01 in-sample (p 0.54), +0.14 in the holdout (p 0.22). The 1-minute-RV sources cut the maximum drawdown in-sample, from 52 R to 44 R, as does NLinear-t (44 R). None of the differences is significant, and spec A's gains are carried by trend exits, not stops.
   - **The shadow v1 stop as defined (d = 1.55 σ_M0) is harmful when applied to spec A.**
     - Stop-outs rise to 84% of trades.
     - Sharpe falls to 0.04 in-sample and 0.52 in the holdout, vs 0.30 / 1.83.
     - NLinear-t beats it in the holdout by +1.46 Sharpe (p < 0.001).
     - That stop is calibrated for 10% one-bar coverage, not for a trend book with a 4σ cap. It should never be wired into spec A. This is information for the risk inputs, not a recommendation.
   - **Coverage.**
     - NLinear-t's own 90% band is well calibrated: miss rate 10.4% in-sample (Kupiec p 0.06) and 9.9% in the holdout (p 0.80).
     - Its 99% band is too wide: misses 0.52% in-sample and 0.74% in the holdout (Kupiec p < 0.001 / 0.015). The Student-t tails are heavier than realised.
     - Robust_bc's k-band (k fitted in-sample) misses 1.31% at 99% in the holdout (p 0.008). Its tails are too thin in the holdout.
     - Coverage-error tests show no difference between NLinear-t and robust_bc, or between NLinear-t and RVX M0 (p 0.43-0.67).
     - A one-bar move beyond the 4σ-equivalent stop width happens 0.5-1.1% of the time for every source.
   - **Because neither decision test passed, no forward read was registered and no forward logger was built,** as registered.

**What to use / stop using.**

- **Scale forecasts:** keep the 1-minute-RV forecasters (RVX M0 / M2, ACFR V2_g2) as the 4h and 24h incumbents. NLinear-t is the best 4h-bar-only model, a fallback when intrabar data is missing. It is not an upgrade.
- **Spec A stop sigma:** keep robust_bc. RVX M0 at matched width looked slightly better (Sharpe +0.05 in-sample, +0.22 in the holdout; DD 44 vs 52 R in-sample), but this was not tested as a hypothesis. A registered spec A "M0-sigma at matched width" test is the natural next lead.
- **Stop:** further sequence-model work on 4h-bar inputs for scale. The ceiling is set by the input, not the model.

## 1. Verdicts (14 result rows)

| id | claim | verdict | key numbers |
|---|---|---|---|
| H-MODX-81 | plain linear heteroskedastic Student-t beats all 4h comparators | **contradicts** | LIN-T-96 vs RVX M0 −0.0138 in-sample (t −4.3), −0.0132 holdout; vs RVX M2 −0.017; vs ACFR −0.023; beats HAR-t +0.015 |
| H-MODX-82 | NLinear-t (40 epochs) beats LIN-T at the same window | **supports** | W 96: +0.0083 in-sample (t 3.7) / +0.0144 holdout (t 3.7); W 336: +0.057 (t 11.7) / +0.051 (t 5.8) |
| H-MODX-83 | some t-head architecture beats every comparator incl. LIN-T | **contradicts** | every cell worse than RVX M0 in-sample (Holm p < 0.05); best NLinear-96 / TRF-96 −0.0055 |
| H-MODX-84 | 24h: LIN-T / NLinear-t beat ACFR V2_g2, RVX M0, RVX M2 | inconclusive | vs ACFR −0.011 / −0.008 in-sample (t −1.7 / −1.6), holdout −0.017 / −0.009 |
| H-MODX-85 | NLinear-t sigma improves the spec A book (Sharpe, DD) vs robust_bc | inconclusive | Sharpe diff −0.01 in-sample (p 0.54), +0.14 holdout (p 0.22); max DD 44 vs 52 R in-sample, 21 vs 25 R holdout |
| H-MODX-86 | NLinear-t band covers at the nominal rate and better than robust_bc | inconclusive | p = 0.10 calibrated; p = 0.01 over-covers (Kupiec p < 0.001 in-sample); coverage-error vs robust_bc p 0.43 / 0.48 |
| H-MODX-87 | NLinear-t beats shadow v1 sigma (RVX M0) | inconclusive | Sharpe diff vs M0 at matched width −0.07 / −0.08; coverage-error p 0.49 / 0.67 |

## 2. Why the results look like this

- **Information set.**
  - RVX and ACFR use 1-minute or 5-minute realised variance: hundreds of intrabar observations per 4h bar.
  - The 4h-bar models see one return, one Garman-Klass range, the trend signal and a vol ratio per bar.
  - The range carries part of the intrabar information, which is why NLinear-t beats the Garman-Klass HAR. Realised variance carries more, which is why it loses to RVX / ACFR. Model capacity does not close this gap; the recurrent and transformer t-heads do worse than NLinear.
- **Linear-t vs NLinear.**
  - LIN-T has 2 × (W × 4 + 1) + 1 free parameters, 771 at W 96 and 2,691 at W 336. The validation-chosen L2 penalty was the largest in the grid at every window, so it wanted even more shrinkage.
  - NLinear shares one temporal filter per channel and adds a 3-output mix. That structural shrinkage generalises.
  - **Disclosure:** the LIN-T penalty grid's upper bound bound the choice. A wider grid might narrow the gap but cannot reverse H-MODX-81, because LIN-T would need to gain more than 0.014 nats to reach RVX M0.
- **Training.**
  - Best epochs by family: NLinear and DLinear used most of the 40 epochs (median 30). TCN and transformers 11-35. Recurrent nets 8-23.
  - PatchTST and N-BEATS stopped early (N-BEATS at epoch 1-3, so it overfits immediately; at 108k-356k parameters it exceeds the 50k cap, as disclosed in stage 3).
  - At W 336, LSTM, GRU and the transformer took 70-85 minutes per fold. That cost buys nothing.
- **Decision tests.**
  - Spec A's P&L is dominated by long trend exits. A better one-bar scale forecast changes stop distances by a few percent and the stop path marginally, too little to move Sharpe with about 270 trades.
  - The coverage tests show the 4h-bar model gets the body of the distribution right (90% band) but over-states the far tail (99% band).

## 3. Integrity notes

- **H-JD1:** the row recorded from Inf / NaN statistics (2026-11-08, llm_in_sample) is still flagged and was not edited.
- **Repo incident (mine, stage 3):** commit 46c7d1e was built from a stale tree and deleted another agent's files. The coordinator restored them in 28465e8.
  - From this block on, every commit runs a script under the repo lock that pulls first and builds the temporary index from the current HEAD. It adds only my files and appends to shared files from HEAD. It aborts on any file deletion or on deleted lines in files I do not own, and checks `git diff --cached --stat HEAD` before committing.
- **Memory:** the combined record step (robustness and use case in one process) hit the 700 MB cap during the use-case re-run. The robustness rows had been recorded; the use-case rows were recorded in a separate process. No out-of-memory abort was recorded as a result. A few jobs peaked at 700-704 MB at exit.
- **Reproducibility check:** the use-case model (NLINEAR-96-gz-tnll at the stage-3 settings) reproduced the stage-3 in-sample log scores exactly (max |Δ| = 0).
- **Comparator caveats:**
  - RVX / ACFR forecasts are their own monthly walk-forward series, refitted inside the holdout as their designs specify. The MODX models are frozen at the 2026-07-01 fit, which is a mild disadvantage to MODX in the holdout.
  - Variance forecasts were turned into Student-t densities with c and ν fitted on each fold's training rows, as for HAR-t.

## 4. Next

- **Lead (to register before testing):** spec A stop sigma from RVX M0 or ACFR at matched width vs robust_bc. In-sample Sharpe was +0.05 / +0.04 and holdout +0.22 / +0.19, with DD 44 vs 52 R, not tested.
- **Information for the risk-inputs owner:** the shadow v1 stop d = K_M0 σ_M0 is not compatible with spec A. That rule is calibrated for 10% one-bar coverage, and on spec A it stops out 84% of trades.
- **Pending forward reads:** H-MODX-61..64 (registered a7e8232).

## 5. Method

- **Code:**
  - `src/ai_trader/research/modx/stage3b.py`: horizon-h panel, linear Student-t MLE with analytic gradient (L-BFGS), t-head training with 40 epochs / patience 5, per-seed predictive parameters.
  - `stage3b_cmp.py`: RVX pred_4 / pred_24 and ACFR p3 variance forecasts converted to z densities.
  - `stage3b_use.py`: spec A frames and 1h paths via the deployed `trend_sleeves` code, re-walks, daily books, paired Sharpe bootstrap, Kupiec and coverage-error tests from `rvx_core`.
  - `stage3b_analyse.py`: intersection rule, Holm, tables.
- **Folds and training:** F1 = train before 2025, test 2025 to 2026H1; holdout = train before 2026-07-01. 3 seeds averaged.
- **Compute:** one governor process at a time, 700 MB cap, about 6 h of training (sequence models at W 336 dominate).
