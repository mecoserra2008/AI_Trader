# NNX results: distributional forecasts, order flow, Kronos-mini and interpretability (stage 2, 2026-12-05)

_Agent NNX. Stage 2 of the program registered in stage 1 (`research/reports/nnx_design_2026-12-04.md`, H-NNX-1..20). Code: `src/ai_trader/research/nnx_{data,study,pt,mi,h20,tierc,report}.py`, `src/ai_trader/ml/nnx.py`, `scripts/nnx_kronos_runner.py` (isolated venv only); tests `tests/test_nnx.py` (11). Plot-ready outputs: `data/research/nnx/out/`. Knowledge cutoff 2026-07-01. The LLM decision layer is not trained or backtested here; nothing in `src/ai_trader/live/` or in the data/models directories used by live loops was touched._

## 0. Headline

| id | claim (short) | in-sample estimate | holdout estimate [95% CI] | holdout p | Holm p | in-sample | holdout |
|---|---|---|---|---|---|---|---|
| H-NNX-1 | NNX-Q beats the desk t at 1h and 4h (QS) | 1h -0.0024 (t -8.9), 4h -0.0021 (t -4.5) | 1h -0.0053 [-0.0067, -0.0040], 4h -0.0056 [-0.0080, -0.0033] | 1.6e-6 | 1.1e-5 | supports | **supports** |
| H-NNX-2 | same at 24h | -0.0042 (t -2.45) | -0.0108 [-0.0174, -0.0042] | 6.7e-4 | 0.004 | supports | **supports** |
| H-NNX-3 | calibrated P(r>0) Brier skill at some horizon | skill +0.0006 / -0.0014 / -0.0066 | skill +0.0001 / +0.0015 / +0.0036 (best 4h, diff +0.0004 [-0.0005, +0.0012]) | 0.59 (Bonf.) | 0.59 | inconclusive | inconclusive |
| H-NNX-4 | P(\|z\|>2) beats the t at 1h and 4h (Brier) | 1h -0.00026 (t -3.6), 4h -0.00036 (t -2.8) | 1h -0.00077 [-0.00113, -0.00041], 4h -0.00038 [-0.00117, +0.00041] | 0.17 (IUT) | 0.35 | supports | inconclusive |
| H-NNX-5 | NNX-Q beats the linear quantile model at 1h and 4h | +0.0002 / +0.0002 (linear as good) | -0.0032 [-0.0041, -0.0022] / -0.0030 [-0.0053, -0.0006] | 0.008 | 0.038 | inconclusive | inconclusive (in-sample side fails) |
| H-NNX-6 | raw 50/80/90% coverage within ±3 pp, every horizon | max deviation 0.8 pp | worst: 4h 80% band 78.7% (-1.3 pp), 24h TOST p 0.077 | 0.077 (IUT TOST) | 0.23 | supports | inconclusive |
| H-NNX-7 | sign-or-skip on NNX-Q's mean > 0 net of 9.5 bp (4h or 24h) | 4h -0.044 R/day (t -3.9); 24h +0.015 (t 0.7) | 24h +0.122 R/day [+0.021, +0.224], Sharpe 3.4; 4h -0.031 | 0.018 (Bonf.) | 0.072 | inconclusive | inconclusive |
| H-NNX-8 | taker-flow features lower 1h and 4h QS (historical part) | (post-cutoff only) | 1h -0.00033 [-0.00069, +0.00002], 4h -0.00022 | 0.23 (IUT) | 0.46 | - | inconclusive (forward to 2027-02-28 pending) |
| H-NNX-9 | taker flow adds P(r>0) Brier skill at 1h | - | +0.0006 (worse), t +0.84 | 0.80 | 0.80 | - | inconclusive (forward pending) |
| H-NNX-10 | book features lower 1h QS, forward | - | internal test 0.0000 (heads never moved, §3) | - | - | - | **forward from 2026-12-05, no verdict** |
| H-NNX-11 | book features add P(r>0) skill, forward | - | internal test 0.0000 | - | - | - | **forward from 2026-12-05, no verdict** |
| H-NNX-12 | Kronos-mini zero-shot beats the desk t in CRPS (1/4/24h) | pending (138 / 368 origins sampled) | | | | **not yet evaluated** | **not yet evaluated** |
| H-NNX-13 | Kronos-mini zero-shot P(r>0) skill | pending | | | | **not yet evaluated** | **not yet evaluated** |
| H-NNX-14 | Kronos-mini embeddings add to NNX-Q (1h, 4h) | 1h -0.0014 (t -2.0), 4h +0.0013 (t +1.4) | 1h -0.0007 [-0.0018, +0.0003], 4h -0.0004 [-0.0020, +0.0011] | 0.29 | 0.86 | inconclusive | inconclusive |
| H-NNX-15 | TTM-r2 zero-shot variance path | - | - | - | - | inconclusive | inconclusive (**not run: gate**) |
| H-NNX-16 | searched ablation beats intact and random ablations | S 0.4780 -> 0.4746 (search objective) | -0.0013 (t -0.62); below 98.4% of random subsets; not replicated | 0.27 | 1.0 | inconclusive | inconclusive |
| H-NNX-17 | vol / weekend encoded selectively and causally | probes on S: 0.674 / 0.905 | vol bal. acc. 0.667 (null95 0.422) but selectivity 0.038 < 0.05; weekend 0.890, removal harmless | 0.62 | 1.0 | inconclusive | inconclusive |
| H-NNX-18 | removing v0 direction moves the median and hurts | S dQS -0.0002 | q50 shift below random (p 0.98), dQS +0.0006 (p 0.87) | 0.98 | 1.0 | inconclusive | inconclusive |
| H-NNX-19 | a regime-specific unit (preselected on S) | S t 5.5 | unit (0,13) in R9: +0.0136 QS cost in minus out (t 4.6, 101 days) | 2.4e-6 | 6e-5 | supports | **supports** |
| H-NNX-20 | Kronos-mini encodes vol / hour of week, and it drives the spread | layer chosen on S (block 4) | vol bal. acc. 0.540 (null95 0.379, selectivity 0.085); HoW R^2 0.226 (null95 0.161, sel. 0.143); amnesic effect 0.22 < random 0.28 | 0.86 | 1.0 | inconclusive | inconclusive (causal half fails) |

QS = 2 x mean pinball over the 7 quantiles in vol-standardised units (lower is better; the desk t is about 0.46 at 1h, so -0.005 is about 1.2%). Holm within family per segment. "In-sample" for H-NNX-16..19 is the search period S (2025-07..2026-06), which is out of sample for the frozen model M25 but used for selection. Recorded rows for H-NNX-1/4/5/8 carry a `p_contra` above 1 (an uncapped 2 x p in the contradiction test, display only; no verdict depends on it; capped in the code since).

**In one paragraph.** A panel network that forecasts the whole distribution of 1h / 4h / 24h log returns beats the desk's own sigma model (robust sigma x hour-of-week, fitted Student-t) by about 1-2% of the quantile score in both segments, including 24h, which the earlier BTC networks could not do. All of that gain is scale and shape: the probability of an up move has no skill at any horizon (Brier skill within ±0.007, AUC 0.51-0.54), re-centring the quantiles at zero changes little and with opposite signs across segments, and the network's hidden layers carry the trend state but removing it changes nothing. Tail probabilities and calibration are good in-sample and borderline in the holdout. A linear quantile model on the same inputs is as good in-sample, so the network clears the complexity budget only in the holdout. Taker-flow features add nothing measurable; book features cannot be judged on the data we have. Interpretability finds no harmful units, decodable but not selectively-learned vol information, and one genuine liquidation-regime unit. A frozen Kronos-mini (pre-trained K-line transformer, security-reviewed, sha256-pinned) adds nothing to the network's inputs (H-NNX-14). It does encode vol state and hour of week beyond a random transformer, but its sampled spread does not depend on that vol representation (H-NNX-20). Its zero-shot forecasts (H-NNX-12/13) are 138 / 368 origins into sampling and are not yet evaluated. TTM failed the install gate.

## 1. What ran, and the deviations (labelled)

Ran as registered: NNX-Q (MLP, config chosen in-sample: hidden 64-32, weight decay 1e-2, lr 1e-3, batch 512, patience 10, 3 seeds), B0 / B1 / B2 / B3, 20 quarterly purged walk-forward refits 2022Q1-2026Q4, scoring, Tier B heads, Tier C heads, the M25 interpretability programme, the Kronos code review, download, verification and runner.

Deviations, all decided before the affected outcome was computed (diary 2026-12-04 22:5x and 2026-12-05):

1. **Data snapshot 2026-12-04 22:40 UTC** instead of 00:10 on 12-05: labels that need later bars are missing, so the last few hours of 12-04 origins drop out of the holdout.
2. **Panel assembly in float32** (`nnx_data.assemble32`), because the float64 `xs_network_study.assemble` does not fit the 1,000 MB cap; tested equal to it (`test_assemble32_matches_xs_assemble`). Panel: 23 symbols, 48,471 hours from 2021-05-25 (first hour with >= 5 tokens), 985,583 present cells. The basis input exists for only about 97k cells (index bars are sparse in the lake) and is mostly the 0 fill.
3. **Standardiser rewritten column-wise** (memory); numerically identical.
4. **Tier B**: `flow_bars` 1h exists from 2026-05-11 for BTC and ETH only; the other symbols start 2026-11-10 (BCH has none). The cross-sectional `mkt_timb_1` (needs >= 5 symbols) was made optional (0 after standardisation) instead of dropping every row before November. The September-October test months are BTC + ETH only. flow_bars `known_ts` = close + 2 s (checked), so bar t-1 is used, as for prices.
5. **Pre-trained track**:
   - `huggingface_hub` and `tqdm` are not installed. The Kronos code imports them only for an unused mixin base class and a progress bar, so the runner shims both (a smaller install than registered).
   - `safetensors.torch` needs the undeclared `packaging` package, so weights load via `safetensors.numpy`.
   - Upstream `auto_regressive_inference` **averages the sampled paths**. The runner reproduces the loop unchanged except that every path is kept, which a distributional evaluation needs.
   - Samples are generated in passes of 16 (memory). Seeds are per (window, pass).
6. **Kronos thinning rule**: the first timing (125 s per origin, one memory-capped window) gave k = 17. The first real chunk gave 71.4 s per origin, so k was re-derived from timing alone as k = 10 (368 origins). The 4 k = 17 outputs were discarded unscored.
7. **Machine throughput**: wall-clock speed per job was 3-9x below the first timing for most of the night (throttled below-normal-priority processes, several agents' jobs). Kronos chunks therefore run in a seeded random order (outcome-free), so a partial run covers symbols and both segments evenly (§4).
8. **NNX-K and NNX-T** (secondary, no verdict) were not run (CPU).
9. **H-NNX-16**: zero ablation is reported for the mean-searched subset, not as a second search.
10. **H-NNX-20 amnesic test**: 100 holdout origins and 20 random removals instead of 300 / 100 (CPU), as stated in `nnx_h20.py` before running.

## 2. Forecasting family (H-NNX-1..7)

Universe L, 838k symbol-hours over 1,642 days in-sample and 86.6k over 157 days in the holdout per horizon. Walk-forward NNX-Q early-stops after 1-2 epochs (validation loss rises quickly, mostly from the 24h head, where day-level noise is shared across tokens).

**Mean QS by model (lower is better):**

| segment | h | NNX-Q | desk t (B0) | empirical (B1) | linear QR (B2) | B0 + spec A location (B3) | NNX-Q re-centred |
|---|---|---|---|---|---|---|---|
| llm_in_sample | 1h | 0.4510 | 0.4536 | 0.4570 | 0.4509 | 0.4536 | 0.4515 |
| llm_in_sample | 4h | 0.4648 | 0.4671 | 0.4709 | 0.4647 | 0.4672 | 0.4649 |
| llm_in_sample | 24h | 0.5018 | 0.5062 | 0.5090 | 0.5021 | 0.5066 | 0.5005 |
| clean_holdout | 1h | 0.4554 | 0.4607 | 0.4649 | 0.4585 | 0.4607 | 0.4559 |
| clean_holdout | 4h | 0.4725 | 0.4782 | 0.4825 | 0.4755 | 0.4781 | 0.4734 |
| clean_holdout | 24h | 0.4958 | 0.5065 | 0.5073 | 0.5004 | 0.5062 | 0.4996 |

- **Scale skill is real and larger in the holdout.** NNX-Q - B0 at 1h / 4h / 24h:
  - in-sample: -0.0024 (t -8.9), -0.0021 (t -4.5), -0.0042 (t -2.5);
  - holdout: -0.0053 (t -7.8), -0.0056 (t -4.7), -0.0108 (t -3.2).

  The 24h result differs from H-PNN1 (BTC alone, 1d, no gain): the 23-token panel and the hourly origins are what make the difference.
- **No location skill.**
  - P(r>0) Brier skill: in-sample +0.0006 / -0.0014 / -0.0066 (24h significantly negative, t -2.5); holdout +0.0001 / +0.0015 / +0.0036 (all CIs include 0). AUC 0.51-0.54.
  - Re-centring the quantiles at a zero median: in-sample -0.0005 (t -4.5) at 1h, -0.0001 at 4h, but **+0.0013 at 24h** (re-centring helps); holdout -0.0005 / -0.0008 / -0.0039 (t -3.0). At 24h the median helps in one segment and hurts in the other.
  - Spec A as a location shift (B3) never improves on B0.
- **Tails (H-NNX-4).** P(|z|>2) Brier beats the t in-sample at 1h and 4h and in the holdout at 1h (-0.00077, t -4.2). At 4h in the holdout it is -0.0004 (t -0.9), so the IUT is inconclusive.
- **Complexity budget (H-NNX-5).** The linear quantile model on the same 60 inputs ties NNX-Q in-sample (+0.0002) and loses in the holdout (NNX-Q better by 0.003, t -6.5 / -2.4). The registered rule needs the in-sample side too: inconclusive. A shallow linear model gets about 80% of the in-sample gain.
- **Calibration (H-NNX-6).** Raw coverage is within 0.8 pp in-sample at every horizon and level. The holdout is slightly narrow: 4h 50 / 80 / 90% bands cover 49.2 / 78.7 / 89.0%. All 9 deviations are inside ±3 pp, but the 24h TOST p is 0.058-0.077, so inconclusive.
- **Economics (H-NNX-7).** Sign-or-skip at 9.5 bp:
  - 4h loses in both segments (-0.044 R/day t -3.9 in-sample; -0.031 holdout). It trades 45-52 times a day, mostly on noise.
  - 24h: +0.015 R/day (t 0.7) in-sample, **+0.122 R/day (t 2.36, Sharpe 3.4, hit 53.4%)** in the holdout; Holm 0.072, so inconclusive. At the 15 bp stress cost the holdout is still +0.111 (t 2.0).
  - Spec A's same rule (|s| >= 0.3) on the same origins: -0.002 at 24h. Paired NNX - spec t 1.8.
  - This is a holdout-only effect with a weak in-sample counterpart, and it coincides with the November 2026 sell-off. A lead, not a result.

Plot data: `out/fc_qs_by_horizon.parquet`, `fc_reliability.parquet` (P_up, P_tail, B0 tail), `fc_coverage.parquet`, `fc_pit.parquet`, `fc_monthly_qs_diff.parquet` (NNX-Q - B0 per month and horizon), `fc_results.json`.

## 3. Order flow (H-NNX-8..11)

**Tier B (taker flow).** Residual heads on the walk-forward NNX-Q, monthly refits from 2026-05-18, test 2026-09-01..2026-12-04 (88 days, 13,226 symbol-hours; BTC + ETH until 2026-11-10):

| | 1h QS | 4h QS | 1h Brier P(r>0) |
|---|---|---|---|
| treatment (+ flow) | 0.44651 | 0.46263 | 0.25120 |
| control (NNX-Q quantiles only) | 0.44679 | 0.46320 | 0.25097 |
| treatment - control | -0.00033 (t -1.84) | -0.00022 (t -0.74) | +0.00022 (t +0.84) |

The point estimates go the registered way for scale (-0.07% of the loss) and the wrong way for direction. Neither is significant after Holm. The historical record is inconclusive. Frozen heads (`data/research/nnx/models/tierb_*`) wait for the forward record to 2027-02-28.

**Tier C (book).**
- Usable symbol-hours: 3,017, at about 136 per symbol (book_cov >= 0.8 and >= 50 minutes in the hour, plus the Tier B warm-up), with 75 test hours over 6 days.
- Both heads early-stopped at their initial state, so in the internal test treatment = control = NNX-Q exactly (QS 0.3804 / 0.3864 at 1h / 4h for both).
- The frozen forward heads are therefore the identity, and **the registered forward test is degenerate** (it will read a zero difference).
- Forward scoring code: `nnx_tierc.forward` (rebuild the panel with `NNX_AS_OF`, then score). It starts 2026-12-05; no verdict recorded.
- Proposal: re-register as H-NNX-10b/11b, with the heads refitted on 2026-12-05..2027-01-15 and a forward window 2027-01-16..2027-03-15, once collector uptime gives a few hundred usable hours per symbol.

## 4. Pre-trained track (H-NNX-12..15, 20)

**Security record.**

| artefact | pinned | sha256 (verified before loading) |
|---|---|---|
| NeoQuasar/Kronos-mini model.safetensors | commit f4e68697d9d5aed55cef5c96aabc3376bcad9f81 | a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c (= Hub LFS oid) |
| NeoQuasar/Kronos-Tokenizer-2k model.safetensors | commit 26966d0035065a0cae0ebad7af8ece35bc1fb51c | b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717 (= Hub LFS oid) |
| Kronos-mini config.json / Tokenizer config.json | same commits | 70daca2c...6201 / 0b30a443...e3b6 |
| shiyu-coder/Kronos model/__init__.py | 67b630e67f6a18c9e9be918d9b4337c960db1e9a | f8f856ca3fedadcaac97e196be23d1aeda1c3c9ffe8903d66d43ea3bcac6240c |
| model/kronos.py | same | 0a5f90282e2039c2de0771473419715c845def154896dbd0f5747837e6241032 |
| model/module.py | same | a07edbadc0e96804c8158c021bbc6063bb7cc43b34d7fc470d5c8ff2005a409f |

- The 3 code files (17 + 662 + 570 lines) were read in full before any import. Copies, with a manifest, are in `data/models/hf/shiyu-coder__Kronos@67b630e.../`.
- The code imports numpy, pandas, torch, huggingface_hub (mixin only), tqdm and einops. It makes no network, file, subprocess, `eval` or `exec` calls. `sys.path.append("../")` is harmless.
- `eval()` is called on both modules (#415), and every chunk runs in its own subprocess with a timeout and one restart (#403).
- Isolated venv: `C:\Users\Asus\nnx_venv`, PyPI only (torch 2.15.0, numpy 2.5.4, pandas 3.1.1, pyarrow 26.0.1, einops 0.8.1, safetensors 0.6.2 and their dependencies). The runner imports nothing from `ai_trader`, never opens the lake or `.env`, and exchanges `.npz` files only.
- **H-NNX-15, TTM gate: failed.** granite-tsfm 0.3.12 would downgrade torch 2.15.0 to 2.11.0 (and setuptools 84 to 81). Recorded inconclusive "not run: gate"; no TTM file was downloaded.

**H-NNX-14 (embeddings, inconclusive).** NNX-Q with vs without a PCA-16 of Kronos-mini's final last-token state.
- Setup: one deterministic pass per origin; the 512-bar window ends at t-1 and is normalised with its own statistics; origins every 4 h; 8 symbols; 21,648 windows. Trained on 2025-09-10..2026-06-28.
- llm_in_sample (3-fold blocked purged CV): 1h -0.0014 (t -1.98), 4h +0.0013 (t +1.40).
- clean_holdout: 1h -0.0007 [-0.0018, +0.0003], 4h -0.0004 [-0.0020, +0.0011].
- IUT p 0.29, Holm 0.86 (H-NNX-12/13 counted at p = 1).
- A frozen K-line foundation model adds nothing the hand-made hourly features miss.

**H-NNX-12 / 13 (zero-shot sampling): not evaluated yet.**
- 32 paths x 24 steps per origin. The machine ran at 268-620 s per origin tonight (first timing 71 s).
- At hand-off, 138 of the 368 registered origins are done (86 llm_in_sample, 52 clean_holdout), in a seeded random order.
- To keep the holdout read once, the evaluation (`nnx_pt evaluate --record`) runs only on the full registered set. No partial numbers were looked at.

**H-NNX-20 (probes on Kronos-mini's residual stream).**
- Best layer chosen on S: block 4 (CV balanced accuracy 0.588 vs 0.55-0.57 for blocks 1-3).
- vol state: H balanced accuracy 0.540 vs shuffle null 95th pct 0.379 (p 0.005). On the like-for-like subset, trained 0.503 vs random-init 0.40-0.43, selectivity 0.085.
- Hour of week (sin / cos ridge): H R^2 0.226 vs null 0.161 (p 0.005). Trained 0.210 vs random-init 0.06-0.08, selectivity 0.143.
- So the pre-trained transformer does learn calendar and volatility state beyond what its tokenizer and a random transformer give. The probe half passes. INLP needed 30 directions to bring the vol probe to chance.

**H-NNX-20, causal half: fails, so the hypothesis is inconclusive.**
- Setup: 75 holdout origins, the first n that fit 2 CPU-hours by a one-origin timing of 96 s. 32 one-step samples per run. Removal of the 30 INLP vol-state directions from block 4's output.
- Result: the 1h sampled IQR moves by mean |Δ log IQR| 0.222, less than removing 30 random directions (mean 0.279, 95th pct 0.442; p 0.86).
- Kronos-mini knows the vol state, but its sampled spread does not depend on that representation more than on any other 30 dimensions.
- Recorded clean_holdout inconclusive (Holm 1.0) and llm_in_sample inconclusive (descriptive).
- Plot data: `out/h20_probes.json`, `out/h20_results.json`.

## 5. Interpretability (H-NNX-16..20)

Subject M25 (training end 2025-06-29), S = 2025-07..2026-06 (4 folds), H = clean_holdout.

- **Ablation (H-NNX-16).**
  - Greedy mean-ablation on S chose 3 units for seed 0, (0,13), (1,23), (1,13), lowering the S objective from 0.4780 to 0.4746.
  - On H it lowers QS by 0.0013 (t -0.62). That is better than 98.4% of 500 random 3-unit ablations, but not significantly better than the intact model.
  - Seed 1 picked 2 units (H -0.0005, t -0.97); seed 2 none.
  - Nothing found in-sample is reliably harmful out of sample, so the network does not carry dead weight that cross-validation can remove. The 95%-sparsity pruning of H-SP1 agrees.
- **Probes (H-NNX-17/18).**
  - vol state: H balanced accuracy 0.667 vs shuffle null 95th pct 0.422, but random-init networks reach 0.60-0.65 from the inputs alone (selectivity 0.038). Amnesic removal of 15 INLP directions raises QS by 0.0036 (above 97.5% of random removals).
  - TradFi weekend: 0.890 vs 0.841 null, selectivity 0.16, yet removing it does nothing (dQS -0.0005).
  - v0 direction: 0.816 vs 0.473, selectivity 0.18, but removing it neither moves the median nor hurts QS.

  Reading: the network keeps the trend state, and its vol information is mostly what any random projection of the inputs would keep. Only the vol direction is used causally, which matches the scale-only skill.
- **Regime units (H-NNX-19, supports).** Unit (0,13) costs +0.0136 QS more inside v0 cell R9 (liquidation) than outside when ablated on H (t 4.6, 101 days, Holm 6e-5 with the final H-NNX-20 p; preselected on S at t 5.5).
  - It rises with the vol state and market vol, and is more active in R9 (1.26 vs 0.93).
  - Removing it lowers the R9 median by 0.03 / 0.05 / 0.09 sd at 1h / 4h / 24h, so it carries a post-liquidation rebound correction.
  - Two layer-2 units also pass the test, but they are uptrend detectors that are silent in R9. Their "cost" is the mean-ablation artefact of injecting an average uptrend activation where the unit is off.
  - Mean-ablation tests of regime units need an activation check. Only (0,13) is a real regime unit.
- Plot data: `out/mi_ablation_curve.parquet`, `mi_probe_selectivity.parquet`, `mi_unit_regime_S.parquet`, `mi_r9_units.json`, `mi_results.json`.

## 6. What this changes for the desk (proposals only)

1. **A 1h / 4h / 24h distribution tool is worth a forward shadow, for scale only.** NNX-Q's quantiles and tail probabilities beat the desk's sigma-times-hour-of-week t by 1-2% QS with good calibration. Proposal:
   - freeze the 2026-10-01 refit;
   - log it hourly next to the existing PNN line;
   - use it only for band width, stop distance and P(big move) context, never for side.

   It would be a new tool version, with its own track record, after review.
2. **Keep using no model for direction.** P(r>0) has no skill at any horizon, with or without order flow, and the network itself ignores its trend representation. R-BUDGET-1 stands.
3. **The 24h sign-or-skip holdout result (+0.12 R/day, Sharpe 3.4, Holm 0.07) is a lead, not a rule.** If the coordinator wants it, register a forward-only H-NNX-7b (frozen 2026-10 model, 00:00 UTC origins, 9.5 bp, from 2026-12-06, review 2027-03-31). Nothing changes in the sleeves.
4. **Liquidation cells.** The one regime-specific unit says that after a liquidation leg the network moves the 24h median up by about 0.09 sd. That agrees with H-TR-26's idea (do not join trends inside R9). No trading change is proposed from an interpretability result.
5. **Order flow.** Taker flow adds nothing to hourly distributions (BTC / ETH history). The book features need more collector uptime before any test can see them.

## 7. Remaining plan and resources

- **Kronos zero-shot sampling** (H-NNX-12/13): 138 of the 368 registered origins are sampled (seeded random chunk order, 86 in-sample, 52 holdout). At tonight's 4-10 minutes per origin the rest needs about 20-45 wall-clock hours, which is 5-10 CPU-hours at full speed.
  - The job is resumable: `python -m ai_trader.research.nnx_pt run sample` skips finished chunks, using the plan and bars caches in `data/research/nnx/cache/kronos/`.
  - Then run `python -m ai_trader.research.nnx_pt evaluate --record`, which reads the holdout once and records H-NNX-12/13. That needs the panel; rebuild it with `nnx_data build` if it was deleted. The scoring uses the walk-forward B0 parameters, so `nnx_study walk` (about 5 CPU-hours) must be rerun first if `cache/walk` was deleted.
  - The job was stopped at hand-off so that it does not run unattended.
- **Forward records:** H-NNX-8/9 at 2027-03-01 (`nnx_tierc.forward` with `NNX_AS_OF`); H-NNX-10/11 at 2027-02-01 (degenerate as registered; re-registration proposed).
- **Disk:** `data/research/nnx/out` (plot files and result JSONs) and `models/` (frozen NNX-Q quarters 2025-07 / 2026-04 / 2026-07 / 2026-10, Tier B / C heads) are a few MB. The per-symbol rows, the panel and the Kronos embeddings were deleted at the end. Kept for the resumable Kronos job and H-NNX-12/13 scoring: `cache/kronos` (plan, bars, finished sample chunks) and `cache/walk` (walk-forward predictions, which the zero-shot evaluation uses for B0 / NNX-Q on the same origins).
