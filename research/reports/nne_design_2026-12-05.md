# NNE design: neural evolution on the NNX panel — train-and-discard, two brains, a market JEPA and efficient architectures (stage 1, 2026-12-05)

_Agent NNE. Stage 1 covers the design, the literature, the data inventory, the infrastructure, registration, and capped timing pilots on llm_in_sample rows. No clean_holdout statistic of any kind was computed. The stage-1 panel file holds no clean_holdout label, and no NNE model was trained beyond the capped pilots in §6, which are logged as `pilot` and never used for selection. Hypotheses H-NNE-1..17 are in `research/hypotheses_pending/NNE_g1.yaml`, and their header holds the exact rules this note summarises. Code is in `src/ai_trader/research/nne/`, tests in `tests/test_nne.py` (24). Knowledge cutoff 2026-07-01. The LLM decision layer is not trained or backtested here._

## 0. Summary

**What the user asked, and what it maps to.**

| user's phrase | method in NNE | hypotheses |
|---|---|---|
| "unfreeze the weights, train and discard, train and discard, on the same inputs with k-fold" | iterative magnitude pruning with weight rewinding, each round scored by purged k-fold (a); a variational information bottleneck (b); continual training across time blocks with measured forgetting, replay vs EWC (c) | H-NNE-1..5 |
| "two brains communicating, keep the good parts, take neurons from them" | gated / cross-attention fusion of NNX-Q with Kronos-mini; a regime-routed mixture of experts; distillation of the ensemble into a small student; stitching (descriptive); grafting of in-sample-identified units against random-unit controls | H-NNE-6..9 |
| "predict in latent space like JEPA, advance the latent representation of the regime" | market JEPA: context encoder on the past window, EMA target encoder on the future 1/4/24 h, latent predictor, VICReg anti-collapse; probes for quantiles, regime and vol against random-init and PCA controls | H-NNE-10, 11 |
| "new, much cheaper architectures from recent papers" | TabM-mini (parameter-efficient ensemble MLP); linear-first sequence branch (LinSeq, then TSMixer / PatchTST-lite / Mamba-lite or CfC) | H-NNE-12, 13 |
| "which neurons do what, what the models miss most, which regions activate in which regimes" | per-unit ablation by regime / vol / weekend / event with the activation check, activation clustering vs regime, SAE, residual decomposition, every generation | H-NNE-15, 16 (plus description) |
| "train on alternative data, loads of it" | the alternative data already in the lake (implied vol, macro, sentiment, stablecoins, event calendar) as an input block; a ranked download proposal for the user (§4) | H-NNE-17 |
| (honesty check) | direction stays unforecastable unless shown otherwise | H-NNE-14 |

**The risk, stated first.** Many architectures and generations evaluated on one dataset make a data-snooping machine. Section 1 is the design that prevents that:
- all selection happens in-sample;
- the holdout is reused only through a noisy, budgeted mechanism, and read once per registered claim;
- one online FDR stream runs across generations;
- every trial counts toward the deflation;
- nothing reaches the desk without a forward test.

**Priors are low for gains and moderate for "it costs nothing".** Our panel MLP (NNX-Q) already captures the scale skill, a linear quantile model ties it in-sample, and Kronos embeddings added nothing. The highest priors are on non-inferiority of a heavily pruned network (0.55), on the alternative-data block (0.30) and on TabM (0.30). Direction skill is at 0.05.

## 1. Validity design

### 1.1 Threat model

1. **Selection on the evaluation data.** Every architecture, config, seed, pruning round and generation is a trial. With 40-60 trials per generation, the best in-sample CV number is biased upward by about sd(t) x E[max of N normals] ≈ 2.2-2.4 sd for N = 40-60.
2. **The clean_holdout is not fresh.** NNX stage 2 read it once, for NNX-Q and its baselines (2026-07-01 .. 2026-12-04, 157 days). We know that NNX-Q beats the desk t there by 1.2-2.1% and the linear model by about 0.6%. Any NNE design choice could absorb that knowledge.
3. **Reuse across generations.** "Test and improve as much as possible" means generation g+1 is designed after looking at generation g's results. If those results include holdout numbers, the holdout becomes training data within a few generations (Dwork et al. 2015; RESEARCH_PROTOCOL §3b: "a holdout used for selection is in-sample").
4. **Overlapping labels and shared days.** 24 h labels overlap, and all hypotheses share the same holdout days, so the p-values are positively dependent.
5. **Leakage inside the new mechanisms.** The JEPA target encoder reads future windows. Distillation teachers must not have seen the student's test rows. Continual training must not touch rows after the block being scored.

### 1.2 Five layers

| layer | rule | where in code |
|---|---|---|
| **L0 in-sample only** | Every fit, config choice, pruning-round choice, graft selection and probe hyperparameter uses llm_in_sample rows only: t + 24 h <= 2026-07-01 00:00 UTC, for every horizon. The stage-1 panel file stores only those hours. Labels whose window crosses the cutoff are set to NaN by `insample_view`. `assert_insample` raises `HoldoutSealed` on any later row in a training or CV path. | `validity.insample_view`, `assert_insample`, `data.build` |
| **L0 folds** | Blocked k-fold over UTC days (k = 5). A training row is **purged** if its label window [t, t+24 h] overlaps the test block's label span [lo, hi+24 h]. It is **embargoed** if it starts within 24 h after that span. Early stopping uses the 15% of training days just before the test block, purged from the fit rows. Continual training uses expanding walk-forward instead. | `blocked_kfold`, `purge_embargo`, `inner_val`, `walk_forward` |
| **L1 every trial counts** | Every config × seed-set × mechanism run, including failures and aborted runs, is one row in `research/programs/nne/trials.jsonl`. Each row carries the config hash, data hash, per-fold scores and status. The stage-A winner of a hypothesis must pass a deflated test: its CV t-statistic is compared with t* = sd(t over trials) × E[max of N normals], where N = all generation trials logged so far (Bailey & López de Prado 2014). A deflated Sharpe of the daily loss difference is reported as a check. | `registry.Registry`, `deflated_t`, `deflated_sharpe` |
| **L2 reusable holdout** | Every clean_holdout question that is not a registered confirm test goes through Thresholdout (Dwork et al. 2015) (details in §1.3). Generators read only the public release log. | `validity.Thresholdout` |
| **L3 one confirm read per claim, online FDR** | Only hypotheses that pass stage A have the holdout read, exactly once, for one pre-specified p-value. That p-value enters a single LORD++ stream (Ramdas et al. 2017; q = 0.05, W0 = q/2, Javanmard-Montanari gamma sequence) in registration order, across all generations. Hypotheses that fail stage A enter with p = 1 and do not read the holdout. A "supports" needs the LORD++ rejection **and** Holm within the family **and** the in-sample sign. | `validity.FDRStream`, `lord_pp` |
| **L4 forward gate** | A clean_holdout "supports" freezes the stage-B model as confirmed. It is then scored forward from 2026-12-06 for 60 days (1h / 4h claims) or 90 days (24h claims) against frozen NNX-Q and LinQ refits: one-sided NW p < 0.05, intersection-union test (IUT). Only after that may it be proposed to the desk, as a scale / band-width tool and never for side. | `forward_window` |

**Complexity budget (ARCHITECTURE §1.6, applied to every new architecture).** A candidate is kept only if it beats NNX-Q **and** the linear quantile model (LinQ) on the same inputs, rows and folds: IUT p = max of the two one-sided p-values. Both references are refitted inside every fold with the same seeds; they are not taken from NNX's walk-forward.

**Stage B is a frozen in-sample refit, not a walk-forward.** For the confirm read, the candidate, NNX-Q and LinQ are each refitted once on all in-sample rows and scored on the whole holdout. No holdout row is ever used for training, unlike NNX's 2026-10 quarterly refit.

### 1.3 Thresholdout parameters

The query is the relative QS difference in % of the reference, daily-mean based.
- NNX's holdout paired difference had a standard error of about 0.15% of QS at 1h (NNX-Q - B0 -1.15%, t -7.8).
- **T = 0.30 pp (≈ 2 SE), sigma = 0.08 pp.** These make a release of the in-sample value the norm when in-sample and holdout agree, and a noisy holdout value otherwise.
- **Budget.** 8 over-threshold answers and 30 queries per generation, at most 6 generations; then the holdout is retired for NNE selection.
- **Rounding.** Released values are rounded to 0.05 pp (the Ladder idea, Blum & Hardt 2015, coarsening what leaks).
- **Sealed state.** The state (seed, RNG state, threshold noise, budgets) is under `data/research/nne/sealed/` and only the Thresholdout code opens it. It is initialised at the start of generation 1, not in stage 1.

### 1.4 What still leaks (honest limits)

- **NNX-Q's holdout result is known.** Every NNE holdout claim is made relative to NNX-Q, and the forward gate (L4) is the decisive test for desk use. Holdout "supports" are labelled "holdout-after-NNX" in the report.
- **LORD++ assumes independent p-values.** Ours are positively dependent (shared days). That is why the Holm-within-family condition, which controls FWER under any dependence, is also required. The FDR guarantee is approximate; the FWER one is not.
- **Survivorship.** Universe L is today's survivors (DATA_SOURCES), as in NNX.
- **The literature screen.** Shortlisting architectures from papers is a selection made with knowledge of other people's results on other data. It is not a selection on our holdout.

## 2. Mechanisms (precise definitions)

All models output 7 non-crossing quantiles of z_1, z_4 and z_24, using NNX's head (q50 plus softplus increments, bias initialised at the training quantiles). The loss is mean pinball over the valid (horizon, tau) targets. Training uses AdamW with batch 512, early stopping on the purged inner block, the best iterate, and seeds 0, 1, 2 averaged.

### 2.1 Train and discard

**(a) Iterative magnitude pruning with rewinding** (Frankle & Carbin 2019; Frankle et al. 2020) — **run first.**
- **Procedure.** Each round:
  1. Train to early stopping.
  2. Prune 20-30% of the surviving hidden weights by a global magnitude threshold (quantile heads and biases are never pruned).
  3. Rewind the survivors to their values after 200-1000 optimiser steps of the first run.
  4. Retrain with the mask enforced after every step.
- **Scoring.** Five rounds take the network to 67-83% sparsity. Each round is scored by the fold's inner block, which chooses the round, and then by the fold's test block. That gives the sparsity → CV-QS curve the user asked for ("train, discard, repeat, k-fold each time").
- **Controls.** Dense NNX-Q, LinQ, and the same mask re-initialised at random (H-NNE-3).
- **Why first.**
  - It is literally the user's loop.
  - It costs about one NNX-Q fit per round.
  - It has an in-house calibration point (H-SP1: 95% sparsity kept QLIKE).
  - Its output (which units and weights survive) feeds the interpretability and grafting work.

**(b) Variational information bottleneck** (Alemi et al. 2017).
- **Architecture.** NNX-Q's 64-32 encoder feeds a Gaussian latent (d_z ∈ {8, 16}), which feeds the quantile head.
- **Loss.** Pinball + beta × KL(q(z|x) || N(0, I)), with beta ∈ {1e-4, 1e-3, 1e-2} chosen in-sample. The latent mean is used at evaluation.
- **Order.** Run second: cheap (6 configs), and a clean "discard information" test.

**(c) Continual training with measured forgetting.**
- **Blocks.** Half-year blocks 2021H2 .. 2026H1. The model is warm-started block after block.
- **Forgetting.** After each stage the model is scored on every block's test rows. This gives the matrix R[i, j]; forgetting of block j = R[last, j] − min over earlier stages of R[·, j]; backward transfer is reported.
- **Modes.** Naive fine-tuning, a reservoir replay buffer (30% of each epoch), and EWC (λ = 10, diagonal empirical Fisher).
- **Baseline.** The expanding-window refit, which is what NNX does.
- **Order.** Run third. The comparison is noisier, and the half-year block design is a choice the other two do not need.

### 2.2 Two brains

**Gated fusion (H-NNE-6).**
- **Brains.** Brain A is NNX-Q's last hidden layer h_A (32), trainable. Brain B is Kronos-mini's last-token residual stream after a chosen block (2, 4 or final), as a PCA-32 fitted on training rows.
- **Coupling.** h = h_A + g ⊙ W e_B, with g = σ(G[h_A, W e_B] + b). W and G start at 0 and b at −4, so the fused model starts exactly at brain A (tested).
- **Cross-attention variant.** h_A queries the 5 block states as tokens through one attention layer, added through a zero-initialised projection (also starts at A; tested).
- **Rows.** The Kronos rows: 8 symbols, 4-hourly origins from 2025-09-10.
- **Embeddings.** Regenerated with NNX's runner in `embed` mode, the verified weights and the nnx_venv, into `data/research/nne/` (about 1 CPU-hour).

**Regime router (H-NNE-7).**
- **Architecture.** A shared NNX-Q trunk with K quantile experts. The router sees **only** the v0 cell, the vol state and weekend. A switch-style load-balance loss is added.
- **Why.** RG-ResMoE (arXiv 2608.12251) reports that regime information helps through the gate and hurts as inputs.

**Distillation (H-NNE-8).**
- **Student.** An MLP 32-16 trained on 0.5 × pinball(y) + 0.5 × L1 to the teacher's quantiles (a Wasserstein-1 surrogate).
- **Teacher.** The average of the stage-A winners.
- **Leakage guard.** The teacher is nested: for each fold it is trained without that fold's rows.

**Stitching (descriptive, every generation).**
- **Method.** A trainable affine layer between brain A's last hidden layer and brain B's head, both frozen. It is initialised by least squares (Bansal et al. 2021; `models.stitch_init`, tested).
- **Measure.** The stitching penalty QS(stitched) − QS(B) says whether A's representation contains what B reads. It is computed between NNX-Q seeds, NNX-Q ↔ TabM, NNX-Q ↔ the JEPA latent, and NNX-Q ↔ Kronos.
- **Use.** Description only, never a verdict. It tells us which brains are worth fusing.

**"Take the good neurons" (H-NNE-9).**
- **Selection.** First-layer units of in-sample NNX-Q fits whose R9-inside minus R9-outside ablation cost is largest, using NNX's activation check: a unit silent in R9 is not a regime unit (H-NNX-19 lesson).
- **Graft.** The units are copied (input weights and bias) into a recipient NNX-Q. Their outgoing weights start at 0, so the model starts exactly at the recipient (tested). Only the new outgoing weights and the head are fine-tuned.
- **Controls.** The recipient alone, and 200 grafts of random first-layer units from the same donors, fine-tuned identically.
- **Why first-layer only.** A first-layer unit reads the same standardised inputs in donor and recipient. Deeper units would need the donor's earlier layers, so they are not transferable as modules.

### 2.3 A JEPA for markets (H-NNE-10, 11)

**Architecture.**
- **Context encoder** f_θ over the past L = 64 hours of 12 per-hour features. These are the token's own returns, range, vol state, hour-of-week factor, jump flag, funding and OI changes, and the market's return and range, all known at the open of hour t.
- **Target encoder** f_ξ = EMA(f_θ), momentum 0.996. It reads the future window t+1 .. t+h for h ∈ {1, 4, 24}, so it must be length-agnostic: PatchTST-lite, Mamba-lite or CfC.
- **Predictor** g(s, e_h): an MLP on the context latent and a horizon embedding.
- **Loss.** Σ_h smoothL1(g(s, e_h), stopgrad f_ξ(future_h)) + VICReg variance (hinge at sd 1) and covariance terms on s and on the predictions (Bardes et al. 2022). The variance and covariance terms prevent collapse, which the tests check.

**Leakage.** Pre-training uses only each fold's training rows. The future windows lie inside the purged 24 h label span, so they never reach the test block.

**Evaluation (frozen latent).**
- Linear quantile probes on [latent, row inputs], at 1h, 4h and 24h, against NNX-Q and LinQ (H-NNE-10).
- Logistic and ridge probes for the coming-24 h v0 cell and the next-24 h realised variance (H-NNE-11). The bar is selectivity ≥ 0.05 over the better of two controls: a random-init encoder of the same architecture, and a PCA of the raw window of the same dimension. The PCA control is the strict one: raw windows already contain vol.
- Order-flow events (sweeps, cascades, OBI extremes) exist only from 2026-11 (flow_1m). They are probed descriptively and forward-only.

**Pilot check (§6).** Latent standard deviations and effective rank after one capped epoch, to detect collapse early.

### 2.4 Efficient architectures

The literature table is in §3. The **shortlist for generation 1**, in the order the complexity budget forces:
1. **TabM-mini** (Gorishniy et al. 2024).
   - k implicit members share the 64-32 weights through rank-1 adapters (BatchEnsemble), with one quantile head per member. Each member is trained on its own pinball loss, and the prediction is the member mean.
   - Why: the most direct upgrade of a row MLP, the strongest tabular deep baseline on public benchmarks, Apache-2.0 reference code, and cheap on CPU.
   - Implemented in-house; nothing installed.
2. **A linear sequence branch** (DLinear / SparseTSF style, `LinSeq`): a channel-independent linear map over the last 64 or 168 hours. It adds a zero-initialised increment to NNX-Q's raw outputs, so the model starts at NNX-Q.
   - This is the linear-first test of whether raw windows carry anything the 68 features miss. Crypto vol-quantile evidence favours linear models (arXiv 2508.15922).
3. **TSMixer / PatchTST-lite** in the same residual slot. They are kept only if they beat LinSeq in stage-A CV.
4. **One recurrent encoder: CfC-lite** (decided by pilot timing only, §6: Mamba-lite costs 4.7x more and about 29 CPU-hours per 3-seed trial). Both are written in pure PyTorch: a selective-scan Mamba block and a closed-form CfC cell. Neither mamba-ssm (CUDA) nor ncps is installed. It is registered as "probably null": finance evidence for SSM, xLSTM and liquid nets is anecdotal.

**Not shortlisted:**
- **KAN.** At equal parameters an MLP is as good or better (arXiv 2407.16674), splines are slower, and H-PNN1 found KAN = MLP.
- **RWKV-7.** No time-series or finance evidence.
- **xLSTM / TiRex.** TiRex v1 weights are a pickle checkpoint under a custom licence. TiRex-2 (Apache-2.0, safetensors, 38M parameters) is too large for neuron-level work and costs hours of CPU inference. A preregistered 2026 study found 0/160 cells beating no-change for TSFMs including TiRex (arXiv 2611.12141).
- **Tabular foundation models.** TabPFN and TabICL are infeasible at ~1M rows on 1 GB of CPU RAM, and their weights are pickle files. Mitra (Apache-2.0 safetensors) is the only safe one, but it is limited to ≤ 50k-row contexts.
- **TimesFM, Toto, Sundial and Moirai.** Size, `custom_code` (Sundial) or licence (Moirai CC-BY-NC).
- **Chronos.** The user's rule.

### 2.5 Interpretability at every generation, and the evolution loop

Each generation's stage-A models get:

1. **Per-unit ablation** (mean and zero) of every hidden unit, inside vs outside each group. The groups are:
   - v0 cells R1..R9;
   - vol tercile;
   - weekend;
   - previous-hour |z| > 2;
   - |funding z| > 2;
   - top-decile 24 h OI build-up;
   - hour blocks.

   Each cost comes with the group's mean activation (the H-NNX-19 activation check) and a NW t of the daily in-minus-out difference.
2. **Activation clustering** (k-means, k = 9) vs the v0 cell: adjusted mutual information against 5 random-init networks of the same architecture.
3. **Sparse autoencoder** on the last hidden layer (ReLU, L1, unit-norm decoder): reconstruction (FVU), L0 and per-feature lift by group.
4. **"What the model misses most"**: QS by cell, vol tercile, weekday, hour block, symbol, jump flag and funding extreme. Each entry gives the share of total loss, the excess over the mean, and the difference to NNX-Q with a day-clustered t, ranked by share × excess.

**The loop.** These tables are computed on the CV test folds (in-sample) and are the only inputs to the design of generation g+1, together with the public Thresholdout releases and the registered verdicts. The next generation's design is written as a `decision` diary entry and registered before any of its models is trained. For example: the cells with the largest excess get a routed expert or a targeted feature; surviving pruned units become graft candidates; failed mechanisms are dropped and recorded.

## 3. Literature

All arXiv ids were confirmed (title, first author, year) by the literature screen on 2026-12-05 via the arXiv export API or the abstract page. Code licences marked "(unverified)" were not opened. HF licences and file formats were read from the repo listings.

| family | papers | small-config params | CPU / code / licence | finance evidence (good and bad) | pretrained weights |
|---|---|---|---|---|---|
| Mamba / SSM | Gu & Dao [2312.00752](https://arxiv.org/abs/2312.00752); Mamba-2 [2405.21060](https://arxiv.org/abs/2405.21060); S4 [2111.00396](https://arxiv.org/abs/2111.00396); S5 [2208.04933](https://arxiv.org/abs/2208.04933); TS variants S-Mamba [2403.11144](https://arxiv.org/abs/2403.11144), TimeMachine [2403.09898](https://arxiv.org/abs/2403.09898), Bi-Mamba+ [2404.15772](https://arxiv.org/abs/2404.15772), CMamba [2406.05316](https://arxiv.org/abs/2406.05316), SST [2404.14757](https://arxiv.org/abs/2404.14757), Mamba4Cast [2410.09385](https://arxiv.org/abs/2410.09385) | 20-80k | mamba-ssm needs CUDA/Triton; [mamba.py](https://github.com/alxndrTL/mamba.py) is MIT pure PyTorch (parallel scan; its Mamba-2 port needs CUDA). We use our own sequential-scan Mamba-lite | CryptoMamba [2501.01010](https://arxiv.org/abs/2501.01010) and SAMBA [2410.03707](https://arxiv.org/abs/2410.03707) are positive but tested against neither the random walk nor HAR. The TS variants are judged on long-term forecasting (LTSF) benchmarks only | none for finance |
| xLSTM / TiRex | xLSTM [2405.04517](https://arxiv.org/abs/2405.04517); xLSTMTime [2407.10240](https://arxiv.org/abs/2407.10240); xLSTM-Mixer [2410.16928](https://arxiv.org/abs/2410.16928); P-sLSTM [2408.10006](https://arxiv.org/abs/2408.10006); TiRex [2505.23719](https://arxiv.org/abs/2505.23719); TiRex-2 [2607.01204](https://arxiv.org/abs/2607.01204) | 50-300k; TiRex 35M, TiRex-2 38-82M | NX-AI/xlstm is Apache-2.0 with native PyTorch backends; TiRex documents no CPU path | xLSTM-TS stock trend [2408.12408](https://arxiv.org/abs/2408.12408) uses wavelet denoising, likely look-ahead. **Negative:** preregistered [2611.12141](https://arxiv.org/abs/2611.12141), 0/160 cells beat no-change on ES/NQ intraday (TiRex included) | TiRex: pickle `.ckpt` + ONNX, NXAI licence (excluded). TiRex-2: safetensors, Apache-2.0 |
| RWKV | RWKV-7 [2503.14456](https://arxiv.org/abs/2503.14456); RWKV-TS [2401.09093](https://arxiv.org/abs/2401.09093) | ~100k | pure PyTorch reference (Apache, unverified) | none | LM weights only |
| Mixers | TSMixer [2303.06053](https://arxiv.org/abs/2303.06053); TimeMixer [2405.14616](https://arxiv.org/abs/2405.14616); TimeMixer++ [2410.16032](https://arxiv.org/abs/2410.16032) | 20-300k | pure PyTorch (MIT / Apache, unverified) | no return study; fine-tuned TTM helps FX vol vs untrained TTM [2507.07296](https://arxiv.org/abs/2507.07296) (not vs a random walk) | TTM-r2 (NNX: install gate failed) |
| Patch transformers | PatchTST [2211.14730](https://arxiv.org/abs/2211.14730); xPatch [2412.17323](https://arxiv.org/abs/2412.17323); TQNet [2505.12917](https://arxiv.org/abs/2505.12917) | 30-500k | pure PyTorch | 918-run controlled study on hourly crypto / FX / indices at 4h and 24h [2603.16886](https://arxiv.org/abs/2603.16886): PatchTST ranks 2nd on MSE, directional accuracy ≈ 50% for every model; TSFM study [2606.27100](https://arxiv.org/abs/2606.27100): gains over the random walk "small and sparse" | none |
| TiDE | [2304.08424](https://arxiv.org/abs/2304.08424) | 100k-1M | pure PyTorch | baseline only | none |
| KAN | KAN [2404.19756](https://arxiv.org/abs/2404.19756); TKAN [2405.07344](https://arxiv.org/abs/2405.07344); KAN4TSF [2408.11306](https://arxiv.org/abs/2408.11306); **KAN or MLP** [2407.16674](https://arxiv.org/abs/2407.16674) | 10-100k | slower than an MLP on CPU | at equal params / FLOPs MLP ≥ KAN; VIX-KAN [2502.00980](https://arxiv.org/abs/2502.00980) only "competitive"; in-house H-PNN1 KAN = MLP. ([2511.18613](https://arxiv.org/abs/2511.18613) was withdrawn 2026-11-30 and is not cited as evidence.) | none |
| Liquid / CfC | LTC [2006.04439](https://arxiv.org/abs/2006.04439); CfC [2106.13898](https://arxiv.org/abs/2106.13898) | 5-30k | ncps Apache-2.0; our own CfC-lite | Henry Hub gas [2604.24788](https://arxiv.org/abs/2604.24788) (abstract does not state the winner); nothing credible on returns | none |
| Cheap linear | DLinear [2205.13504](https://arxiv.org/abs/2205.13504); RLinear [2305.10721](https://arxiv.org/abs/2305.10721); FITS [2307.03756](https://arxiv.org/abs/2307.03756); SparseTSF [2405.00946](https://arxiv.org/abs/2405.00946); CycleNet [2409.18479](https://arxiv.org/abs/2409.18479); TimeBase (ICML 2025, [PMLR](https://proceedings.mlr.press/v267/huang25az.html)) | 1-10k | trivial | crypto RV quantiles [2508.15922](https://arxiv.org/abs/2508.15922): linear log-RV models + residual quantiles beat MLP / RF / LSTM / SVR | none |
| Tabular DL | **TabM** [2410.24210](https://arxiv.org/abs/2410.24210) (Apache-2.0); TabPFN v2 (Nature 2025), TabPFN-2.5 [2511.08667](https://arxiv.org/abs/2511.08667); TabICL [2502.05564](https://arxiv.org/abs/2502.05564), TabICLv2 [2602.11139](https://arxiv.org/abs/2602.11139); Mitra [2510.21204](https://arxiv.org/abs/2510.21204) | TabM 100-300k; TFMs 7-76M | TabM: CPU-friendly. TFMs: ≤ 50k-row contexts; infeasible at 1M rows on 1 GB of RAM | TabM: no finance paper | TabPFN / TabICL: pickle `.ckpt`; Mitra: safetensors, Apache-2.0 |
| TS foundation models | TimesFM [2310.10688](https://arxiv.org/abs/2310.10688); Toto [2505.14766](https://arxiv.org/abs/2505.14766); Sundial [2502.00816](https://arxiv.org/abs/2502.00816); Moirai 2.0 [2511.11698](https://arxiv.org/abs/2511.11698); TTM [2401.03955](https://arxiv.org/abs/2401.03955); Kronos [2508.02739](https://arxiv.org/abs/2508.02739) | 0.8M-231M | TTM cheap; the rest slow at our scale | **mostly negative for returns:** [2511.18578](https://arxiv.org/abs/2511.18578), [2606.27100](https://arxiv.org/abs/2606.27100), [2611.12141](https://arxiv.org/abs/2611.12141); positive for RV after fine-tuning: TimesFM [2505.11163](https://arxiv.org/abs/2505.11163) | TimesFM-2.5 and Toto: Apache safetensors; Sundial: `custom_code`; Moirai-2: CC-BY-NC (excluded) |
| Distributional NN | Barunik, Hronec & Tobek [2408.07497](https://arxiv.org/abs/2408.07497) (quantile NN + spline CDF, equities); DNN skewed-t [2508.18921](https://arxiv.org/abs/2508.18921) ("competitive" with GARCH) | | | the closest analogue to NNX-Q | |
| JEPA | I-JEPA [2301.08243](https://arxiv.org/abs/2301.08243); V-JEPA [2404.08471](https://arxiv.org/abs/2404.08471); LeJEPA / SIGReg [2511.08544](https://arxiv.org/abs/2511.08544); VICReg [2105.04906](https://arxiv.org/abs/2105.04906); BYOL [2006.07733](https://arxiv.org/abs/2006.07733); LaT-PFN [2405.10093](https://arxiv.org/abs/2405.10093); TS-JEPA [2509.25449](https://arxiv.org/abs/2509.25449); SC-JEPA [2602.04643](https://arxiv.org/abs/2602.04643) | 50-500k | pure PyTorch | MC-JEPA [2611.13572](https://arxiv.org/abs/2611.13572) and STOCK-JEPA [2610.07006](https://arxiv.org/abs/2610.07006): rank-IC gains on equities. Both unreplicated, and neither is distributional | none |
| Fusion / merging | stitching [2106.07682](https://arxiv.org/abs/2106.07682); Git Re-Basin [2209.04836](https://arxiv.org/abs/2209.04836); model soups [2203.05482](https://arxiv.org/abs/2203.05482); **RG-ResMoE** [2608.12251](https://arxiv.org/abs/2608.12251); MoE [2508.02686](https://arxiv.org/abs/2508.02686); distillation TimeDistill [2502.15016](https://arxiv.org/abs/2502.15016), DistilTS [2601.12785](https://arxiv.org/abs/2601.12785) | | trivial | RG-ResMoE (1,027 US stocks, 5-day RV, replicated on Japan): regime through the gate beats a capacity-matched MLP; regime as inputs degraded it | |
| Discard / continual | LTH [1803.03635](https://arxiv.org/abs/1803.03635); LMC + rewinding [1912.05671](https://arxiv.org/abs/1912.05671); VIB [1612.00410](https://arxiv.org/abs/1612.00410); EWC [1612.00796](https://arxiv.org/abs/1612.00796); FSNet [2202.11672](https://arxiv.org/abs/2202.11672); OneNet [2309.12659](https://arxiv.org/abs/2309.12659); Proceed [2412.08435](https://arxiv.org/abs/2412.08435) | | trivial | no rigorous finance-return continual-learning paper found | |
| Adaptive analysis | reusable holdout, Dwork et al., Science 349:636 (2015), companion [1506.02629](https://arxiv.org/abs/1506.02629); LORD++ [1710.00499](https://arxiv.org/abs/1710.00499); Ladder [1502.04585](https://arxiv.org/abs/1502.04585); deflated Sharpe, Bailey & López de Prado, JPM 40(5) 2014 ([SSRN 2460551](https://papers.ssrn.com/abstract=2460551)) | | | | |

**What the literature says, in one line.** Where deep models beat simple baselines on financial data, the gain is in **scale and volatility**, not direction. That matches H-NNX-1/2 and the H-NNX-3 null. Rigorous preregistered tests of foundation models on returns are negative. Linear models remain hard to beat for vol quantiles.

## 4. Alternative data

### 4.1 What the lake already has (point in time, no download needed)

| source | series | coverage | granularity | point-in-time handling | size |
|---|---|---|---|---|---|
| lake `bars` (Bybit last) | OHLCV, turnover | 92 symbols, 2020-03 .. now | 1h | native | 169 MB (all bars) |
| lake `bars` (Bybit index / mark) | index 18 symbols 2020-03+; mark 92 symbols from 2026-10 | | 1h | native | (incl.) |
| lake `bars` (Binance last) | ETHUSDT 1h 2017-08 .. 2026-08; 1m 2023-01 .. 2026-08 | 1 symbol | 1h / 1m | native | (incl.) |
| lake `bars` (Deribit) | BTC, ETH perp 2020-01 .. 2026-10 | 2 | 1h | native | (incl.) |
| lake `funding` | Bybit funding | 92 symbols, 2020-03+ | 8h | known_ts | 2.3 MB |
| lake `open_interest` | Bybit OI | 92 symbols, 2020-08+ | 4h | known_ts | 4.1 MB |
| lake `ls_ratio` | account long/short | 23 symbols, 2021-08+ | 4h | known_ts | 4.3 MB |
| lake `liquidations` | Bybit liquidation prints | 104 symbols, **2026-11-08+** | event | known_ts | 11.7 MB |
| lake `flow_bars` | taker buy/sell volume, trade counts | 51 symbols, **2026-05-11+** (most from 2026-11-10) | 1h / 15m | close + 2 s | 23 MB |
| lake `flow_1m` / `flow_3s` | OBI, OFI, spread, depth, microprice | 106 symbols, **2026-11-07+**, standby gaps | 1m / 3s | native | 282 MB / 4.0 GB |
| `alt_series` deribit | DVOL close BTC / ETH; Deribit perp funding 1h / 8h | 2021-03-24+ (DVOL); 2019-06+ | 1h | native | 20.8 MB (all alt_series) |
| `alt_series` deribit_svi | BTC / ETH ATM IV 7 / 30 / 90 d, 25-delta RR and BF, term slopes, implied basis | 2020-01+ | 1d | native | (incl.) |
| `alt_series` alternative_me | Fear & Greed | 2018-02+ | 1d | native | (incl.) |
| `alt_series` defillama | total stablecoin supply | 2017-11+ | 1d | revisable (as first seen) | (incl.) |
| `alt_series` fred (ALFRED vintages) | 45 macro series: CPI, PCE, payrolls, unemployment, GDPNow, NFCI / ANFCI, HY OAS (2023-11+), DTWEXBGS, policy rates, ... | decades | monthly / weekly / daily | vintage | (incl.) |
| `data/research/macro` (FRED keyless) | DGS2, DGS10, DGS3MO, DTB3, T10Y3M, T10YIE, DFII10, VIXCLS, SP500, NASDAQ100 / COM, DTWEXBGS, DCOILWTICO, BAA10Y, HY / IG OAS, DFF, policy band, ECBDFR, term premium | 2006+ / decades | 1d | `narrative.macro.read_asof` (effective_ts = min(rule, first seen)) | 10 MB |
| `data/research/news` | macro event calendar (FOMC 87, CPI 83, NFP 83, unscheduled, halvings, ETF), GDELT daily tone / volume for "bitcoin" / "crypto" 2017+, Wikipedia pageviews and edits, HN, Fear & Greed, on-chain (hash rate, mempool, tx count, fees), RSS items | 2015/17+ | event / 1d / 15 min | manifest with fetch times; RSS known_ts | 4.7 MB |
| `data/research/options` | Deribit BTC option prints, monthly files | 2020-01+ | trade | native | 261 MB |
| `data/research/xvenue` | Binance funding (BTC), USDC/USDT 1m, Bybit 1s book sample | short | | | 25 MB |
| `data/research/micro_days`, `participants` | 31 archived 1s-book days; participant taxonomy | 2025-08+ | 1s | | 3.8 GB / 4.0 GB |

**Unused so far by the networks:**
- implied vol (DVOL, SVI surface);
- the macro dailies;
- the event calendar;
- sentiment;
- stablecoins.

H-NNE-17 tests this block (19 inputs, defined in the registration) with no download at all.

**The structural gap is order flow before 2026-05.** Tier B / C claims could only be tested after the cutoff (H-NNX-8..11).

### 4.2 Proposal: free public sources to add (user decides; nothing downloaded)

The lake is at **29 GB of the 30 GB budget**, so bulk tick data is out. The ranking weighs expected information for 1h-24h volatility and tails × history overlapping 2021-2026, divided by size and point-in-time risk. Sizes assume compressed parquet at about 10 bytes per value for 23 symbols.

| rank | source | what | history | granularity | point-in-time caveats | terms | est. MB |
|---|---|---|---|---|---|---|---|
| 1 | Binance `data.binance.vision` futures UM monthly **klines 1h** | quote volume, trade count, **taker-buy volume** | 2020-01 (BTC); alts from listing | 1h | final at bar close | Binance ToU; public archive, no explicit licence; own research | 40 |
| 2 | Binance **metrics** (daily files) | OI, top-trader and all-account long/short, taker buy/sell ratio | BTC 2020-09; major alts 2021-12 | 5m → kept at 1h | files land the next day 07-09 UTC; the archive was regenerated on 2026-03-18 (store ETag / LastModified); live use needs REST (30-day window) | same | 60 (730 if kept at 5m) |
| 3 | Binance **premiumIndex klines 1h** + fundingRate | hourly perp-index premium, realised funding | 2020-01 | 1h / 8h | clean | same | 42 |
| 4 | Macro event calendar vintages (Fed, BLS, FRED release dates) | scheduled FOMC / CPI / NFP / PCE times | 2015+ | event | schedules are known ahead; store vintages | US public domain | < 1 |
| 5 | Deribit public `get_tradingview_chart_data` (expired futures work) + `get_volatility_index_data` | BTC / ETH futures term structure / basis; **SOL DVOL 2022-05+** | 2019+ | 1h | clean; no historical option book (collect forward) | Deribit API terms | 18 |
| 6 | Coinbase Exchange candles (BTC, ETH, SOL, USDT-USD) | Coinbase premium = log(CB / (Binance × USDT-USD)) | 2015 / 2021 | 1h | missing bar = no trade; must net out the USDT peg | Coinbase API ToU | 4 |
| 7 | CBOE CSVs (VIX, VIX9D, VVIX, OVX) + more FRED dailies (RRP, WALCL) | cross-asset vol / liquidity | 1990s+ | 1d | T+1 stamping; weekly WALCL; VIX taken from CBOE rather than FRED (copyright note) | CBOE free download, no redistribution | 2 |
| 8 | Farside ETF flows (BTC, ETH) | per-fund US spot ETF flows | 2024-01 / 2024-07 | 1d | firm around T+1 morning ET, small edits, so stamp T+1 14:00 UTC; only ~2.9 years | no explicit licence; personal research, polite scraping | < 1 |
| | **Tier 1 total** | | | | | | **≈ 165 MB** |
| 9 | Binance bookDepth (±1..5% depth) | 2023+ | | ~30 s → 1h | ~16 GB transient download, streamed and resampled | same | 150 |
| 10 | Binance **spot** 1h klines (spot taker flow) | 2017+ | | 1h | clean | same | 35 |
| 11 | Hyperliquid funding (+ forward OI) | 2023-05+ | | 1h | OI history not free (requester-pays S3) | public API | 6 (+8 / yr) |
| 12 | OKX rubik OI / long-short / taker (daily ~4 years; hourly 60 days) + forward collection | | | 1d / 1h | shallow hourly history | OKX API ToS | 2 (+10 / yr) |
| 13 | Deribit option-surface summaries, collected forward | | | 1h | forward only | | 3 / yr |
| 14 | Wikimedia pageviews (more articles); GDELT 15-min volume / tone | 2015 / 2017 | | 1d / 15 min | query drift (GDELT) | CC0 / free | 11 |
| | **Tier 2 total** | | | | | | **≈ 225 MB (+ ~30 MB / yr forward)** |
| avoid | CoinMetrics community | | | | | CC BY-NC: a grey area for own trading | |
| avoid | Google Trends | | | | not point in time (rescaled per request, sampled) | | |
| avoid | CoinGecko free (365 days only), Reddit (API terms), CryptoPanic, paid on-chain netflows | | | | | | |

**Tier 1 + Tier 2 ≈ 390 MB stored**, which fits the remaining budget only if nothing else grows. **Tier 1 alone (≈ 165 MB) is the recommendation.**

The single most valuable item is **#1, Binance 1h taker-buy volume from 2020**. It would give the taker-flow question (H-NNX-8, inconclusive on post-cutoff data only) a full llm_in_sample record. It is cross-venue, though: Binance flow is a proxy for Bybit flow, and that substitution must be validated on the 2026-05+ overlap.

Data acquisition is the user's decision. Generation 1 runs on the current lake (H-NNE-17 included); any downloaded source would be registered as a generation-2 hypothesis before it is used.

## 5. Infrastructure (built, tested)

`src/ai_trader/research/nne/`:

| module | content |
|---|---|
| `validity.py` | segments, `insample_view`, `assert_insample` / `HoldoutSealed`, `purge_embargo`, `blocked_kfold`, `walk_forward`, `inner_val`, `config_hash` / `data_hash`, `expected_max_z`, `deflated_t`, `deflated_sharpe`, `budget_iut`, LORD++ (`lord_pp`, `FDRStream`), `Thresholdout`, `forward_window`. The MSR program's ledger (`research/msr/ledger.py`, uncommitted, another agent's) was read but not imported, because committed code must not depend on uncommitted files. The LORD++ implementation is cross-checked against it in the tests when it is importable. |
| `registry.py` | append-only trial log `research/programs/nne/trials.jsonl`; refuses a `trial` row with a non-in-sample fold; deflation counts |
| `data.py` | builds the NNX panel into `data/research/nne/cache` (NNX's own cache, used by the running Kronos job, is never written: nnx_data's cache function is redirected for the call); stores only the in-sample view, with X in float16, compressed; `Batcher` for rows, past windows, future windows (JEPA), regime gate inputs and external embeddings |
| `models.py` | MLPQ (= NNX-Q), LinQ, VIBQ, TabMQ (BatchEnsemble), LinSeq, TSMixer, PatchTST-lite, Mamba-lite (pure-PyTorch selective scan), CfC-lite, SeqResidualQ, GatedFusion, CrossAttnFusion, RegimeMoE, JEPA (+ VICReg terms), ProbeQ, `stitch_init` / Stitched, `graft_units`, `distill_loss` |
| `train.py` | one loop for every model (pinball, per-member pinball, auxiliary losses, own JEPA loss, post-step hooks, penalties, caps); `predict`; `qs_rows`; `summarize` (relative %, NW t per horizon and pooled); `kfold` driver (candidate + NNX-Q + LinQ on identical purged folds, logged to the registry; failures logged too) |
| `prune.py` | masks, global magnitude pruning, `imp_rewind`, random-reinit control, unit survival |
| `continual.py` | reservoir replay, EWC, `run` (R matrix), forgetting / backward transfer |
| `interp.py` | hooks, `unit_ablation` (with activation check and NW t), `cluster_vs_regime` (AMI), SAE, `feature_lift`, `residual_table`, `groups_from_panel` |
| `pilot.py` | timing / k-fold / tools pilots (§6) |

`tests/test_nne.py` has 24 tests, covering:
- purge and embargo leave no label overlap, and each row is tested once;
- holdout rows raise;
- `insample_view` masking;
- the inner block lies before the test block and is purged;
- the Thresholdout budget, release, persistence and public log;
- LORD++ against MSR's implementation, and stream order;
- deflation grows with the trial count;
- the registry's counts and refusals;
- every model's shapes and non-crossing;
- residual, fusion and graft models start exactly at their base;
- JEPA: the target encoder gets no gradient, EMA moves it, and VICReg detects collapse;
- stitching recovers a known affine map;
- `Batcher` windows are causal (past window ends at t, future starts at t+1);
- the k-fold driver logs a trial;
- pruning sparsity and the rewind curve;
- replay and EWC;
- the interpretability tools.

## 6. Pilots (in-sample, capped; timing and feasibility only)

**Panel.** `nne.data build` produced the in-sample panel in three passes.
- **Why three passes.** The single-process build hit the 1,000 MB job cap twice: once after the per-symbol loop, and once while reloading the saved panel. The build is resumable, so each pass continued from the cached files (diary "mistake" entry).
- **Result.** 23 symbols, 44,705 in-sample hours (2021-05-25 07:00 .. 2026-06-30 23:00), data hash `56ed8a5b691425cf`, X in float16.
- **Storage.** `data/research/nne/cache/panel_is.npz` (81 MB); `data/research/nne/` totals 78 MB.
- **Sealing.** The full panel and the per-symbol row files (about 0.4 GB, transient) were deleted after the in-sample cut, so no stage-1 file holds a clean_holdout label.

**Timing setup.**
- 2 torch threads, batch 512.
- One capped epoch (40 batches = 20,480 rows) on a 2-year in-sample slice (2023-07 .. 2025-07); validation 8,000 rows, inference 20,000 rows.

**How to read the table.**
- "s / 10k" includes the validation passes, so it is an upper bound.
- "CPU-h / trial" projects one stage-A trial: 5 folds × ~190k fit rows × 8 epochs, one seed. The registered 3-seed average costs ×3.
- "peak" is the job's working set, from the governor. It is shown as "-" for the first batch of runs: the in-process peak helper had a bug, fixed since.

| model | params | train s / 10k rows | infer ms / 1k | peak MB | CPU-h / trial (1 seed) |
|---|---|---|---|---|---|
| NNX-Q (MLP 64-32) | 6,677 | 0.11 | 1.3 | - | 0.02 |
| LinQ | 1,281 | 0.06 | 0.7 | - | 0.01 |
| VIB d_z 16 | 7,397 | 0.13 | 1.2 | - | 0.03 |
| TabM-mini k 16 | 22,032 | 0.93 | 17.7 | - | 0.20 |
| Regime MoE K 4 | 9,501 | 0.29 | 2.2 | - | 0.06 |
| Gated fusion (16-d stand-in embedding) | 9,301 | 0.15 | 1.9 | - | 0.03 |
| Cross-attention fusion (8 x 16 tokens) | 12,501 | 0.26 | 4.8 | - | 0.05 |
| SeqResidual + LinSeq, L 64 | 9,870 | 0.48 | 21 | - | 0.10 |
| SeqResidual + TSMixer, L 64 | 18,882 | 2.25 | 84 | - | 0.47 |
| SeqResidual + PatchTST-lite, L 64 | 30,314 | 1.47 | 51 | - | 0.31 |
| SeqResidual + CfC-lite, L 64 | 17,162 | 9.62 | 82 | - | 2.03 |
| SeqResidual + Mamba-lite, L 64 (checkpointed scan) | 17,068 | 45.6 | 626 | 912 | 9.6 |
| SeqResidual + PatchTST-lite, L 168 | 30,314 | 3.34 | 104 | 702 | 0.71 |
| SeqResidual + TSMixer, L 168 | 67,346 | 11.8 | 330 | 720 | 2.49 |
| JEPA pre-training, PatchTST-lite encoder | 50,880 | 6.7 | - | 682 | 1.41 (8 epochs) |
| JEPA pre-training, CfC-lite encoder | 24,576 | 7.8 | - | 835 | 1.65 |
| JEPA pre-training, Mamba-lite encoder | 24,388 | 121.5 | - | 925 | 25.7 |

**Feasibility findings.**
1. **Every row model is cheap.** A full 3-seed stage-A trial costs under 0.1 CPU-hour; TabM costs 0.6.
2. **Mamba-lite is excluded on cost.**
   - It runs at 45.6 s per 10k rows, 4.7x slower than CfC-lite, and it needs gradient checkpointing to stay under the 1 GB cap (without it, it hit the cap).
   - One 3-seed trial would take about 29 CPU-hours, and one JEPA pre-training about 26.
   - By the registration rule (timing only, outcome-free), **CfC-lite** takes the recurrent slot of H-NNE-13 and the second JEPA encoder of H-NNE-10.
   - A parallel-scan (Blelloch) Mamba remains a generation-2 option.
3. **JEPA anti-collapse works in the pilot.** These are latent statistics after 40 batches, not outcomes.
   - PatchTST-lite: per-dimension sd 0.87-1.0, effective rank 27.2 of 32.
   - CfC-lite is weaker: mean sd 0.48, effective rank 8.7 of 32.
   - It stays in the grid. Generation 1 logs the latent rank of every JEPA fit, and a rank below 4 counts as collapse and is recorded as a failed trial.
4. **Memory.** Sequence batches needed a compact (T, N, 12) copy of the window features and evaluation chunks of 1,024. Each heavy architecture needed its own process, because running them in sequence in one process accumulated memory past the cap.
5. **The k-fold driver runs end to end on real in-sample rows.**
   - Check: 3-fold VIB vs NNX-Q vs LinQ on a 10% 2-year slice, 60 batches per fit, 9 s, 731 test days, registry row written.
   - The capped scores are uninformative and were not used for anything: VIB came out 0.9% QS worse than the equally capped NNX-Q, as expected for a stochastic latent trained for only 60 batches.
6. **Tools.**
   - Pruning to 50% and 75% with rewinding: 4.5 s.
   - Continual R matrix with naive, replay and EWC: 2 s.
   - Unit ablation: 0.07 s per unit per 20k rows.
   - Activation clustering, the SAE and the residual table all run.

All pilot runs are `pilot` rows (generation 0) in `research/programs/nne/trials.jsonl` (23 rows); outputs are in `data/research/nne/pilot/`.

## 7. Compute plan

**Generation 1, stage A.** CPU-hours at 2 threads, taken from the pilot table. The shared NNX-Q / LinQ references are fitted once per fold and reused by every candidate.

| block | trials (configs) | CPU-h |
|---|---|---|
| shared references (5 folds x 3 seeds x NNX-Q + LinQ) | - | 0.1 |
| IMP with rewinding (4 schedules x 6 rounds x 3 seeds) + random-reinit controls (H-NNE-1..3) | 4 (+ controls) | 2 |
| VIB (H-NNE-4) | 6 | 0.5 |
| continual: naive / replay / EWC over 10 half-year blocks (H-NNE-5) | 3 | 0.5 |
| Kronos-mini embeddings regenerated (NNX runner `embed`, nnx_venv, ~22k windows) + fusion grid (~14k in-sample Kronos rows) (H-NNE-6) | 6 | 2-3 |
| regime MoE (H-NNE-7) | 6 | 1.1 |
| TabM-mini (H-NNE-12) | 6 | 3.5 |
| sequence branch: LinSeq L64 / L168, TSMixer L64 / L168, PatchTST-lite L64, CfC-lite L64 (H-NNE-13) | 6 | 17 (TSMixer L168 7.5 and CfC 6.1 dominate) |
| JEPA pre-training (PatchTST / CfC x d 16 / 32, 8 epochs) + probes + controls (H-NNE-10/11) | 4 | 7 |
| distillation with nested teachers (H-NNE-8) | 1 | 4 |
| unit grafts (5 folds x 200 random grafts, new weights + head fine-tuned) (H-NNE-9) | 1 (+ controls) | 1.5 |
| alt-data block build + 3 seeds (H-NNE-17) | 2 | 1 |
| interpretability tables, residual decomposition, clusters, SAE (H-NNE-14..16 + description) | - | 2 |
| **stage A total** | **~51 configs** | **~43** |
| stage B (frozen in-sample refits + one holdout scoring per hypothesis that passed stage A) | | <= 6 |
| **generation 1 total** | | **~50 CPU-h** |

**Wall clock.**
- **Job limits.** Each job is capped at 1,000 MB and 2 threads, with at most two NNE jobs at once (light slots). The Kronos job and the desk have priority.
- **Night throughput.** NNX measured 3-9x slowdowns at night with several agents' jobs running. Plan for about 1.5-3 effective CPU-hours per awake wall-clock hour.
- **Lid closed = nothing runs.** Modern Standby halts everything, about 21 h at a time.
- **Result: a generation needs 2-4 awake days.**

**Order of work.** Chosen so that each day ends with complete hypotheses:
1. IMP;
2. VIB;
3. continual;
4. TabM;
5. MoE;
6. alt data;
7. LinSeq, then the other sequence encoders;
8. JEPA;
9. Kronos fusion;
10. grafts;
11. distillation (needs the winners);
12. interpretability.

**Resumability.** Before generation 1, the k-fold driver gets per-fold resume: fold predictions are cached under `data/research/nne/cache/trials/<config_hash>/`, so a sleep costs at most one fold.

**Later generations.** About 20-40 CPU-hours each, designed from the in-sample interpretability tables and the public Thresholdout releases. At most 6 generations use the holdout; after that, NNE selection is forward-only.

**Disk.**
- Stage 1: 78 MB.
- Generation 1: <= 300 MB expected (panel, float16 fold predictions for the winners only, Kronos PCA-32 embeddings ~3 MB, interpretability tables).
- Stage B rebuilds the full panel (~0.3 GB) around the confirm step and deletes it afterwards.
- The lake is at 29 of 30 GB, so the NNE cache is cleared at the end of each generation, keeping results and frozen winners only.

## 8. Registered hypotheses (generation 1; 17 ids; families nne_disc, nne_fuse, nne_jepa, nne_arch, nne_mi, nne_alt)

| id | family | claim (one line) | prior |
|---|---|---|---|
| H-NNE-1 | nne_disc | pruned-and-rewound NNX-Q beats dense NNX-Q and LinQ (IUT) | 0.15 |
| H-NNE-2 | nne_disc | at ≥ 80% sparsity the rewound net is non-inferior to dense (margin +0.1% QS) | 0.55 |
| H-NNE-3 | nne_disc | the ticket beats the same mask with random re-initialisation | 0.35 |
| H-NNE-4 | nne_disc | VIB latent (d_z, beta chosen in-sample) beats NNX-Q and LinQ | 0.20 |
| H-NNE-5 | nne_disc | continual training (replay or EWC) beats the expanding refit and LinQ | 0.15 |
| H-NNE-6 | nne_fuse | Kronos-mini × NNX-Q gated / cross-attention fusion beats NNX-Q and LinQ (1h / 4h, Kronos rows) | 0.10 |
| H-NNE-7 | nne_fuse | regime-routed mixture of quantile experts beats NNX-Q and LinQ | 0.25 |
| H-NNE-8 | nne_fuse | a 32-16 student distilled from the generation-1 winners beats NNX-Q and LinQ | 0.20 |
| H-NNE-9 | nne_fuse | grafted in-sample R9 units beat random-unit grafts and the recipient on R9 rows | 0.20 |
| H-NNE-10 | nne_jepa | JEPA latent + linear quantile probes beat NNX-Q and LinQ at 1h, 4h and 24h | 0.10 |
| H-NNE-11 | nne_jepa | the JEPA latent decodes the coming v0 cell and next-24 h vol beyond random-init and raw-window PCA (≥ 0.05) | 0.35 |
| H-NNE-12 | nne_arch | TabM-mini beats NNX-Q and LinQ | 0.30 |
| H-NNE-13 | nne_arch | a linear-first sequence branch (LinSeq → TSMixer / PatchTST / Mamba-or-CfC) beats NNX-Q and LinQ | 0.15 |
| H-NNE-14 | nne_arch | the best generation-1 model has positive Brier skill for P(z > 0) at some horizon | 0.05 |
| H-NNE-15 | nne_mi | NNX-Q's worst v0 cell (share × excess) in-sample is top-2 out of sample | 0.50 |
| H-NNE-16 | nne_mi | activation clusters align with v0 cells beyond random-init networks (AMI + 0.02) | 0.35 |
| H-NNE-17 | nne_alt | the in-lake alternative-data block (DVOL, SVI, macro dailies, F&G, stablecoins, event calendar) lowers NNX-Q's QS, beyond LinQ with the same block | 0.30 |

Each entry's test, grid and success rule are in the YAML, under the common header rules (stage A, stage B, Thresholdout, LORD++, forward gate). The deflation N is the registry's trial count, not 17.

## 9. Packages and downloads

- **Nothing was installed or downloaded in stage 1.** The project venv is unchanged, and the nnx_venv is unchanged.
- Every architecture is implemented in pure PyTorch inside the repo: no mamba-ssm, mambapy, ncps, tabm, xlstm or tirex packages.
- **Generation 1 needs no new package.** Kronos-mini embeddings are regenerated with NNX's already-verified weights and runner (`embed` mode) in the nnx_venv.
- A future TiRex-2 test (Apache-2.0 safetensors) would need the `tirex` package in the nnx_venv. Its dependency tree must be checked for downgrades first, as TTM's failed. It is not planned for generation 1.

## 10. Sources

Besides the arXiv links in §3:
- **Data sources:**
  - [data.binance.vision](https://data.binance.vision/) (with a [public-data issue](https://github.com/binance/binance-public-data/issues/211));
  - [OKX API v5](https://www.okx.com/docs-v5/en/#trading-statistics-rest-api);
  - [Deribit API](https://docs.deribit.com/);
  - [Coinbase Exchange candles](https://docs.cdp.coinbase.com/exchange/reference/exchangerestapi_getproductcandles);
  - [Farside](https://farside.co.uk/btc);
  - [DefiLlama stablecoins](https://defillama.com/docs/api);
  - [FRED](https://fred.stlouisfed.org/docs/api/fred/) and [ALFRED](https://alfred.stlouisfed.org/);
  - [CBOE VIX history](https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv);
  - [Hyperliquid historical data](https://hyperliquid.gitbook.io/hyperliquid-docs/historical-data);
  - [Wikimedia REST](https://wikimedia.org/api/rest_v1/);
  - [GDELT DOC 2.0](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/);
  - [CoinMetrics community licence](https://docs.coinmetrics.io/packages/coin-metrics-community-data).
- **In-house:**
  - `research/reports/nnx_design_2026-12-04.md`, `nnx_results_2026-12-05.md`;
  - RESEARCH_PROTOCOL;
  - ARCHITECTURE §1;
  - the MSR ledger design (`research/reports/msr_r1_design_2026-12-04.md`, read only).
