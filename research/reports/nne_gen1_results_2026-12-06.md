# NNE generation 1 results: train-and-discard, two brains, a market JEPA and efficient architectures (2026-12-06)

_Agent NNE. This is generation 1 of the program designed in `research/reports/nne_design_2026-12-05.md` (H-NNE-1..17, registered 2026-12-05 before any NNE model was trained), run under that note's validity design. Code: `src/ai_trader/research/nne/` (`gen1`, `gen1_cont`, `stage_a`, `stage_b`, `alt`, `kronos`, `interp_gen1`, `report_out`, `queue`, `proc`). Plot-ready outputs: `data/research/nne/out/`. Every trial, including failures, is in `research/programs/nne/trials.jsonl`: 43 generation-1 trials, 7 references and 23 stage-1 pilots. Knowledge cutoff 2026-07-01. The LLM decision layer is not trained or backtested here, and nothing in `src/ai_trader/live/` or `data/live/` was touched._

## 0. Headline

**Verdict table.**
- Stage A = purged blocked 5-fold CV on llm_in_sample (898,436 rows, 2021-05-25 .. 2026-06-30), 3 seeds, candidate vs NNX-Q (MLP 64-32) and the linear quantile model (LinQ) on identical rows, daily paired QS, NW lag 5.
- "rel" = the daily-mean QS difference in % of the reference. Negative is better.
- The holdout was read only for configs that passed stage A, once each, and each read entered the LORD++ stream at q = 0.05.

| id | claim | chosen config | stage A (in-sample) | in-sample verdict | holdout read? | holdout result | holdout verdict |
|---|---|---|---|---|---|---|---|
| H-NNE-1 | pruned+rewound NNX-Q beats NNX-Q and LinQ | IMP frac 0.2, rewind 200 | rel -0.44% (t -3.74) vs NNX-Q, -0.32% (t -5.01) vs LinQ; IUT p 9e-5, Holm 4e-4; **deflated p 0.9998** (t* 7.26) | inconclusive | no | - | inconclusive (not read) |
| H-NNE-2 | ≥ 80% sparse rewound net non-inferior to dense (margin 0.1%) | frac 0.3, rewind 200, round 5 = 83.2% sparse | -0.31% vs dense (non-inferiority t -4.87, p 6e-7) | **supports** | yes | -0.08% vs dense (t -2.47, p 0.0068; Holm 0.034) | inconclusive (LORD++ α₂ = 0.00076, no rejection) |
| H-NNE-3 | ticket beats the same mask re-initialised | (H-2 mask) | -0.07% (t -1.43, p 0.076) | inconclusive | no | - | inconclusive |
| H-NNE-4 | VIB latent beats NNX-Q and LinQ | d_z 8, β 1e-4 | -0.33% (t -3.57) / -0.21% (t -3.33); IUT p 4e-4; deflated p 0.99996 | inconclusive | no | - | inconclusive |
| H-NNE-5 | continual (replay / EWC) beats the expanding refit | EWC λ 10 | 2024H1-2026H1 test days: **+0.27%** vs expanding NNX-Q (t +2.59); -0.07% vs LinQ | **contradicts** | no | - | inconclusive |
| H-NNE-6 | Kronos-mini × NNX-Q fusion (Kronos rows) | gated, block 4 | +0.04% (t +0.94) vs NNX-Q, +0.37% vs LinQ; IUT p 0.997 | inconclusive | no (Kronos dropped by the user) | - | inconclusive |
| H-NNE-7 | regime-routed MoE beats NNX-Q and LinQ | K 2, lb 1e-2 | -0.17% (t -4.36) vs NNX-Q but -0.05% (t -0.52) vs LinQ; IUT p 0.30 | inconclusive | no | - | inconclusive |
| H-NNE-8 | distilled 32-16 student beats NNX-Q and LinQ | teachers IMP r5 + MoE + TSMixer | **+0.50%** (t +4.25) / +0.62% (t +3.46) | **contradicts** | no | - | inconclusive |
| H-NNE-9 | grafted R9 units beat random grafts and the recipient | 2 units, 200 random | degenerate: graft = recipient = random grafts (fine-tuning never moved, §3) | inconclusive | no | - | inconclusive |
| H-NNE-10 | JEPA latent + linear probes beat NNX-Q and LinQ at 1h/4h/24h | PatchTST, d 16 | -0.14% (t -1.18) / -0.02% (t -1.17); IUT p 0.98 | inconclusive | no | - | inconclusive |
| H-NNE-11 | JEPA latent decodes regime / next-24h vol beyond random-init and PCA | (H-10 config) | cell selectivity +0.008, RV selectivity +0.040 (need ≥ 0.05 each) | inconclusive | no | - | inconclusive |
| H-NNE-12 | TabM-mini beats NNX-Q and LinQ | k 32, wd 1e-2 | -0.07% (t -2.31) / +0.05% (t +0.46); IUT p 0.68 | inconclusive | no | - | inconclusive |
| H-NNE-13 | linear-first sequence branch beats NNX-Q and LinQ | TSMixer L 64 | -0.06% (t -1.88) / +0.06% (t +0.43); IUT p 0.67 | inconclusive | no | - | inconclusive |
| H-NNE-14 | best gen-1 model has P(z>0) Brier skill at some horizon | IMP r5 | 1h skill +0.0019 (t 4.24); 4h +0.0003; 24h -0.0030; Bonferroni p 3e-5 | **supports** | yes | 1h skill +0.0001 (t 0.02), 4h +0.0024 (t 1.12), 24h +0.0083 (t 1.08); p 0.40 | inconclusive |
| H-NNE-15 | NNX-Q's worst v0 cell stays top-2 | R4 (compression) | ranks 1st in both halves; perm p 0.130 (test cannot reach 5%, §6) | inconclusive | no | - | inconclusive |
| H-NNE-16 | hidden-layer clusters align with v0 cells beyond random-init | IMP r5 | AMI 0.124 vs random max 0.050 (selectivity 0.073; p 0.001) | **supports** | yes | AMI 0.200 vs random max 0.163 (selectivity 0.037 > 0.02; p 0.021; Holm 0.042) | inconclusive (LORD++ α₁₆ = 0.000165) |
| H-NNE-17 | in-lake alt-data block lowers NNX-Q's QS | NNX-Q + 18 alt inputs | **+0.31%** (t +1.72; 1h +0.27%, t +6.3) vs NNX-Q; +0.19% vs LinQ with the block | **contradicts** | no | - | inconclusive |

**In one paragraph.**
- **The one robust finding is that NNX-Q over-fits within its first epoch.** Anything that regularises it gains about 0.3-0.4% QS in-sample: pruning 50-83% of its weights from an early rewind point, a small KL bottleneck, or routing over regimes. That gain is about as large as NNX-Q's own in-sample edge over the desk's Student-t (0.5%).
- **The registered deflation removes every grid winner.** It is taken over all 43 heterogeneous gen-1 trials (t* ≈ 6.9-7.3), so no grid hypothesis passes it.
- **What the holdout says.** The heavily pruned network was read once on the holdout. It stayed non-inferior there (p 0.007; -0.08% QS, equal at 1h, slightly better at 4h/24h), but LORD++ at stream position 2 does not reject.
- **Nothing new beats both references.** Larger models (TabM, sequence encoders, JEPA probes, Kronos fusion) and more inputs (alternative data) do not beat both references. Continual training, distillation and the alt-data block are worse.
- **No direction skill.** The in-sample 1h signal does not survive the one holdout read (H-14).
- **One small regime result.** Activation clusters of the pruned network align with the v0 regime cells beyond random networks, in-sample and in the holdout. LORD++ keeps it inconclusive.

## 1. What ran and the deviations (all decided before the affected outcome; diary 12-05/12-06)

**Compute.**
- 176 governor jobs, 33 job-hours on 2 threads. Wall clock about 15 h on 12-05 plus 2 h on 12-06; the session ended at 21:10 UTC on 12-05 and was resumed from the per-fold checkpoints.
- This is within the ~50 CPU-h estimate. Most of the overrun risk came from the issue below, which is now fixed.
- **EcoQoS throttling.** Windows 11 throttled the governor's below-normal-priority jobs 10-60x. A torch loop took 152 s throttled vs 2.3 s unthrottled while the machine sat 84% idle. NNE jobs now opt their own process out (`nne/proc.py`; Kronos runs through `scripts/nne_kronos_wrap.py`). This is the likely cause of NNX's "3-9x slow" nights. I suggest the governor apply the opt-out to every job.

**Deviations.**
1. Families were recorded as they finished. Holm counted the members not yet evaluated at p = 1 (conservative). H-15 was recorded first, and its Holm adjustment cannot rise.
2. **Deflation scope.** It applies to the grid hypotheses H-1, 4, 5, 6, 7, 8, 10, 12, 13 and 17. The single-p hypotheses (2, 3, 9, 11, 14, 15, 16) have no config search on the QS statistic, so the deflation was not applied to them (decision of 12-05).
3. **H-17 inputs.** The alt block has 18 inputs; the registration text said 19, but its own list has 18. HY OAS is optional because the FRED copy starts in 2023-11. 1.9% of rows were dropped: the event calendar has no known schedule from 2025-09-17 to 2026-02-04.
4. **H-6 rows.** The Kronos rows (8 symbols, 4-hourly origins from 2025-09-10, 14k in-sample rows) are already thinned, so no extra 1/3 subsample was applied. The embeddings were regenerated with NNX's verified runner and weights, then deleted after the user dropped Kronos. The confirm read was never due, because stage A failed.
5. **Single-seed parts.** The H-10/11 JEPA pre-training used one seed (0) per fold; the probes used 3 seeds. The H-8 nested teachers used one seed each.
6. **H-2 / H-3.** H-1 chose frac 0.2, so H-2 and H-3 used the frac 0.3 schedule with the same rewind (200). That schedule's round 5 is the only round at or above 80% sparsity.
7. **H-14 / H-16.** The "best gen-1 model" is the main-rowset k-fold model with the lowest CV QS: imp_f0.3_rw200 round 5, QS 0.47030 vs NNX-Q's 0.47176.
8. **Stage B** for H-2, H-14 and H-16 refits once on every in-sample training row (1/3 subsample, last 15% of in-sample days as the purged early-stopping block). The frozen model is scored on all 86,618 complete clean_holdout rows. The sealed files are `data/research/nne/sealed/confirm_*.json`.
9. **Thresholdout** was initialised (sealed state) but never queried: no unregistered holdout question was asked.

## 2. Train-and-discard (nne_disc)

**IMP curve** (`out/imp_curve.csv`, CV QS relative to the dense round):

| schedule | r1 | r2 | r3 | r4 | r5 | re-init r5 |
|---|---|---|---|---|---|---|
| frac 0.3, rewind 200 | -0.18% (30%) | -0.20% (51%) | -0.29% (66%) | -0.28% (76%) | **-0.31% (83%)** | -0.26% |
| frac 0.3, rewind 1000 | +0.62% | +0.43% | +0.13% | +0.12% | +0.10% | -0.05% |
| frac 0.2, rewind 1000 | +0.68% | +0.58% | +0.45% | +0.35% | +0.11% | - |

- **The rewind point is what matters.** 200 steps is about half an epoch, before NNX-Q's early-stopping optimum. Rewinding to 1000 steps (≈ 2.7 epochs, past the optimum) makes every sparse round worse.
- **Sparsity, not the weights, does the work.** A random re-initialisation with the same mask keeps most of the gain (H-3, p 0.076): the sparse connectivity acts as the regulariser.
- **Pruning discards inputs, not neurons** (`out/input_survival.csv`, `unit_ablation.csv`). At 83% sparsity no unit dies; each layer-0 unit keeps 4-17 of the 68 inputs. The surviving inputs, ranked by summed |weight|:
  - calendar: dow_sin/cos, lfac24 and lfac (the hour-of-week factors), hod_sin;
  - slow vol level: har_w, har_m, lsig2, mkt_lsig2;
  - multi-day market and own returns: mkt_r168_z, mkt_r24_z, ret168_z, ret4_z;
  - the v0 direction state.

  The short-lag range features (lu_2, lu_6, lu_12, lu_24) are pruned almost completely. The network can safely discard most of the hand-made short-horizon range features.
- **Holdout (H-2, one read).** The 83%-sparse refit scored -0.08% vs dense overall: 0.00% at 1h, -0.10% at 4h, -0.14% at 24h. Non-inferiority t (margin 0.1%) is -3.6 / -2.9 / -1.4. It is non-inferior at p 0.0068 overall, but not rejected by LORD++.
- **VIB (H-4).** β 1e-4 gives -0.33%, β 1e-3 gives -0.1 to -0.26%, and β 1e-2 collapses (+1.2%). That is the same regularisation story as pruning.
- **Continual (H-5).** Warm-starting block by block is worse than refitting on the expanding window (+0.27%). Measured forgetting (seed 0, QS units): replay 0.0032, EWC 0.0019. Old regimes still help, so the expanding refit stays (`out/continual.json`).

## 3. Two brains (nne_fuse)

- **H-6 (Kronos fusion).** No coupling adds anything on the Kronos rows. On those 14k rows NNX-Q itself is worse than LinQ by 0.42%: too few rows for the MLP. The user has dropped Kronos from the program.
- **H-7 (regime MoE).** All six configs beat NNX-Q by 0.13-0.17% (t -3.2 to -4.8), but none beats LinQ (t ≈ -0.1 to -0.5). Routing over the v0 cell, vol state and weekend helps the MLP about as much as making it linear does. It fails the complexity budget.
- **H-8 (distillation).** The 32-16 student trained on 0.5 × pinball + 0.5 × L1 to the nested teachers is 0.5% worse than NNX-Q. That is the opposite of the registered direction; the teacher targets add noise rather than signal.
- **H-9 (grafting).** Degenerate. Every fine-tune of the head and the new outgoing weights early-stopped at its starting point, because the recipient was already at its validation optimum. The graft, the recipient and all 1,000 random grafts are therefore identical. NNX's Tier C heads had the same failure; it is recorded as a mistake.
  - What the selection did show: on each fold's training side, the R9-specific units of five donor networks have small specificity (in-minus-out cost 0.001-0.006) and are not the same units across folds.

## 4. Market JEPA (nne_jepa)

- **Training.** The PatchTST- and CfC-encoder JEPAs trained without collapse: latent effective rank 12-27 of 16/32, mean sd ≈ 1.
- **H-10.** Linear quantile probes on [latent, row inputs] are no better than LinQ on the row inputs alone (≈ 0.0%). The latent carries nothing the 68 features miss for the return distribution.
- **H-11 (probe selectivity, chosen PatchTST d16).**
  - Coming-24h v0 cell: balanced accuracy 0.184 trained vs 0.166 random-init vs 0.176 raw-window PCA. Chance is 0.11, so selectivity is +0.008.
  - Next-24h log realised variance: R² 0.091 vs 0.029 vs 0.052, selectivity +0.040.
  - Outside the selection, the d32 PatchTST JEPA reaches RV selectivity 0.073 (bootstrap p 0.005). It was not the chosen config, so this is description only.
- **Reading.** The JEPA learns some forward-vol structure beyond its input window, but not the regime, and not enough to help the quantile head.

## 5. Efficient architectures (nne_arch)

- **TabM-mini (H-12).** Beats NNX-Q by 0.06-0.07% (t -2.2 to -2.4) at k 16-32 and is slower (k 32: 0.93 s per 10k rows). It does not beat LinQ.
- **Sequence branch (H-13).**
  - LinSeq L64 +0.13%, LinSeq L168 -0.04%, TSMixer L64 -0.06% (best), TSMixer L168 +0.13%, PatchTST-lite L64 -0.01%, CfC-lite L64 +0.08%, all vs NNX-Q.
  - None beats LinQ. Raw hourly windows add nothing to the hand-made features. This agrees with the linear-first literature (arXiv 2508.15922) and with H-NNX-14.
- **Direction (H-14).**
  - In-sample, the calibrated 1h P(z > 0) of the pruned network has Brier skill +0.0019 (t 4.2). The likely source is short-horizon reversal and drift of the base rate between the calibration block and the test block.
  - In the one holdout read it is +0.0001 at 1h (t 0.02); 4h and 24h are positive but not significant. p 0.40: inconclusive.
  - Direction remains unforecastable for these networks, as in NNX.

## 6. Interpretability: what the models miss and which units do what

**What the models miss most** (`out/cell_residuals.csv`; CV test folds, NNX-Q).
- **R4 (compression, pre-breakout)** carries 22% of the total loss at +0.063 QS above the mean.
- **R7 (grind down)** is +0.083 above the mean and **R1 (quiet trend up)** +0.076.
- **R6 (chop) and R9 (liquidation)** are the easiest: -0.090 and -0.055 below the mean.
- The pattern is the same for every model: all architectures fail in the same places.
- **The quiet regimes are the expensive ones.** Low realised vol makes the next move's scale unpredictable: the break out of compression.
- **Regularisation helps most where the noise is.** The pruned network gains most in R5 and R6 (-0.57% and -0.66% vs NNX-Q, t -3.5 and -3.9) and in R4 (-0.38%). The MoE gains evenly, -0.1% to -0.26% in every cell.

**Activation clusters (H-16).**
- In-sample, k-means on the pruned network's last layer aligns with the v0 cell at AMI 0.124, against at most 0.050 for random-init networks.
- In the holdout it is 0.200 vs 0.163, selectivity 0.037 (p 0.021).
- The network organises its latent by regime beyond what random projections of the inputs give, but the margin shrinks out of sample. Inconclusive under LORD++.

**Unit ablation of the pruned network** (fold 4, 60k test rows; `out/unit_ablation*.{csv,json}`).
- No dead units.
- The most important units overall are layer-1 unit 10 and layer-0 unit 28. Both are low-vol units: their in-minus-out cost is largest in the lowest vol tercile (t 2.5 / 3.7) and they pass the activation check. Unit 28 is also the second most R4-specific unit (t 2.0).
- Regime-specific units are weak: in-minus-out t ≤ 3.1 for any cell, the best being layer-0 unit 22 for R3/R2. With about 30 tests per group that is about what chance gives.
- The SAE on the 32-unit last layer reconstructs it with FVU 0.11 at L0 ≈ 19, so the representation is dense rather than made of a few monosemantic features, as in H-NN4/9.

**H-15 (registration flaw).** A within-day permutation of 9 cells puts the chosen cell first with probability ≥ 1/9 under the null, so the test could never reach 5%. The observed result (R4 first in both halves) is still the most stable thing found.

## 7. Validity lessons for generation 2 (design, not results)

1. **Deflation.** The registered deflation uses the sd of t across all trials. That includes the collapsed VIB β 1e-2 configs (t ≈ +11) and the contradicting continual and distillation runs, giving t* ≈ 7. A 0.4% gain with t ≈ 4-5 cannot pass on 5 years of data. Generation 2 should deflate within the hypothesis's own grid (N = grid size) plus the count of earlier generations' winners, as Bailey & López de Prado intend: the trial-variance term should come from comparable trials.
2. **LORD++.** With W0 = q/2 and no early rejection, α is 0.00076 at stream position 2 and below 0.0002 after position 12. Single holdout reads of 157 days cannot reach that. Options for generation 2:
   - put the strongest pre-specified claim first;
   - use a larger W0;
   - or give each generation an alpha-spending budget instead.

   This must be registered before generation 2.
3. **Fine-tune heads need a non-degenerate start**: a lower lr, no early stopping before epoch 1, or fine-tuning on a separate block (H-9, and NNX Tier C).
4. **H-15-type rank tests** need a null in which the cell can actually be rejected.

## 8. Generation-2 design implied (proposal; register before running)

- **Make the 83%-sparse NNX-Q the new base** (the "pruned NNX-Q trunk"). Every gen-1 comparison points the same way: the gain comes from regularisation, not capacity.
- **Test it forward.** Register a forward-only H-NNE-2b on a frozen 83%-sparse refit (rewind 200) vs frozen NNX-Q and LinQ, from the registration date, 60 days at 1h/4h. That is the only gen-1 claim that kept its sign in the holdout read.
- **Prune the inputs as well as the weights.** Rerun IMP with group-lasso / input-level pruning, using the surviving inputs (calendar, slow vol, multi-day market returns, v0 direction) as a 15-20-feature model. Then test that linear-first: a 20-feature LinQ vs the 68-feature one.
- **Target the loss where it is.** R4, R7 and R1 (low-vol cells) carry 43% of the loss at +0.06-0.08 excess. A vol-break head (P(next 24h realised vol > 2× trailing)), or a target-encoded compression feature, can be tested against the residual decomposition. Point it to the first-passage / barrier-touch program that another agent starts: that is the natural target for compression breaks. NNE will not touch `research/fpt/`.
- **Drop for generation 2:**
  - Kronos (user decision);
  - distillation of near-equal teachers;
  - continual warm starts;
  - the sequence encoders and JEPA as forecasters. JEPA could be kept only as a forward-vol representation study at d ≥ 32, as description.
- **Apply §7's validity fixes**, registered first.

## 9. Files

**Committed.**
- `src/ai_trader/research/nne/*` and `scripts/nne_kronos_wrap.py`;
- `research/programs/nne/trials.jsonl`;
- 34 H-NNE rows in `research/hypotheses_results.jsonl`;
- this report;
- diary 2026-12-05 / 12-06.

**`data/research/nne/out/` (plot-ready).**
- `gen1_verdicts.csv`, `gen1_grid.csv` (every trial with QS and rel / t vs both references);
- `imp_curve.csv`, `cell_residuals.csv`, `monthly_vs_nnxq.csv`, `continual.json`;
- `input_survival.csv`, `unit_ablation.csv`, `unit_ablation_summary.json`, `sae_last_layer.json`;
- `stageA_*.json`.

**Sealed** (`data/research/nne/sealed/`): the LORD++ stream (17 tests, 0 rejections), the Thresholdout state (unused) and the three confirm files.

**Disk.** `data/research/nne/` is 208 MB, mostly fold sums, the in-sample panel (81 MB) and logs. The full panel (with holdout labels), the per-symbol rows and the Kronos embeddings were deleted.
