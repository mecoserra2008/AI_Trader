# NNX design: distributional return forecasts at 1h / 4h / 24h, order flow, a small pre-trained model, and mechanistic interpretability (stage 1, 2026-12-04)

_Agent NNX. Stage 1 = inventory, candidate screening and pre-registration only. No NNX model was trained, no outcome statistic of the new hypotheses was computed, and no pre-trained weights were downloaded. Hypotheses H-NNX-1..20 are in `research/hypotheses_pending/NNX.yaml` (merged into `research/hypotheses.yaml`); their header holds the exact definitions this note summarises. Knowledge cutoff 2026-07-01. The LLM decision layer is not trained or backtested here._

## 0. Summary

- **What we have.** Our networks forecast **volatility** well and **direction** not at all. Supported: H-NN1/H-NN8/H-NN11 (MLP / XGB beat log-HAR and robust sigma for next-day and next-hour variance), H-XS2 (xs.v3 vol quantiles beat panel log-HAR-t), H-PNN1 at 1h (the BTC polynomial network beats log-HAR-t by 0.4-0.6% pinball). Not supported: direction (H-NN2 Brier skill <= 0 in-sample, CI includes 0 in the holdout; H-NN6 1-minute AUC ~0.505; H-DS3; H-OFX-3/4), the BTC networks at 1d (H-PNN1), and named-state interpretability (the SAE finds graded mixtures, H-NN4/H-NN9 contradict).
- **What NNX adds.** (1) One panel network (NNX-Q) that outputs the full **distribution** of vol-standardised forward log returns at 1h, 4h and 24h, with P(r > 0) and P(|r| > 2 sigma). It is scored with proper rules against the desk's sigma model, an unconditional distribution, a linear quantile model and spec A. (2) Order-flow value-added in two tiers: taker flow with 7 months of history, and the order book with 4 weeks. (3) A small pre-trained model, zero-shot and as a frozen feature extractor. (4) Cross-validated ablation, probing and patching, with the search kept away from the held-out period.
- **Recommended pre-trained models:** **Kronos-mini** (NeoQuasar, 4.1M parameters, MIT, safetensors, Hub scan clean, pre-trained on exchange K-lines up to 2024-06; generative, so natively probabilistic). As an optional second, **IBM granite TTM-r2** (805K parameters, Apache-2.0, safetensors; a point forecaster, used for the variance path only; its `training_args.bin` pickle is flagged "caution" and is never downloaded). Excluded: Amazon Chronos (user rule), Moirai (CC-BY-NC), TimesFM 2.5 (231M parameters, about 0.9 GB), TiRex (pickle `.ckpt` plus a custom licence), Lag-Llama (its loader needs the pickle `.ckpt`; stale GluonTS stack).
- **Honest scope.** The long-history questions (Tier A, 2020+) can be answered in both segments. Taker flow (Tier B, from 2026-05-11) is post-cutoff only: one historical test window plus a forward period. Book features (Tier C, from 2026-11-07, about 45% hour coverage) can only be answered forward. No 24h order-flow question is answerable.

## 1. Inventory of what exists (read, not rerun)

| module | what it is | registered result |
|---|---|---|
| `ml/features.py` | daily universe-L panel, 52 point-in-time features (vol level / shape, jumps, ranges, returns, v0 trend regime, funding / OI, calendar, market factor), 9 concept groups, state variables for probes | basis of H-NN1..4, H-SP, H-DS |
| `ml/models.py` | MLP ensemble (3 seeds, early stopping on the last 15% of dates, purged) and XGB with equal tuning effort; QLIKE, log loss; 4-config in-sample search | H-NN1 vol: in-sample MLP -8.0% QLIKE (t -2.9), holdout XGB -15.7% (t -2.4); pooled inconclusive (winner differs by segment). H-NN2 direction: skill -0.0024 / -0.0016 in-sample; holdout +0.005 / +0.002 with CIs spanning 0 |
| `ml/interpret.py` | TreeSHAP and interactions, sparse autoencoder, integrated gradients, ridge probes | H-NN3 supports (interaction share 33-34%, top-5 pairs identical across segments). H-NN4 / H-NN9 contradict (1 of 10 SAE features ties to a named state; probes keep vol level 0.73-0.89 and weekend, drop trend / funding) |
| `ml/sparse.py` | lottery-ticket pruning with rewinding, stability selection, GAM description of units | H-SP1: 95% sparsity keeps QLIKE (in-sample supports, holdout inconclusive). H-SP2: nothing stable. H-SP3 contradicts: ablating the top-3 units raises QLIKE 37-45% (units matter, but not as 2-input functions) |
| `ml/micro.py` | 1 s channels (flow, spread, depth, imbalance) and a 1D CNN | H-NN5 1-minute vol: CNN beats linear in the holdout (t -2.9 day-clustered). H-NN6 1-minute direction: AUC 0.505 / 0.509 (null holds) |
| `ml/hourly.py`, `hourly_xasset.py`, `frozen.py` | next-hour variance panel (19 features incl. hour-of-week factor), TradFi sessions, cross-asset leaders; frozen XGB `hourly_vol_v1` | H-NN8 supports (xgb -0.065 QLIKE in the holdout, t -2.6), H-NN11 supports (TradFi), H-NN12 inconclusive (leaders add nothing); H-NN10 forward, no record yet |
| `ml/pnn.py` | Chebyshev-KAN quantile network (7 non-crossing quantiles), an equal-parameter MLP, adaptive conformal, latent linear dynamics, symbolic edge fits | H-PNN1 contradicts pooled (1h beats log-HAR-t; 1d does not; KAN = MLP). H-PNN2 inconclusive (ACI coverage within 0.2 pp at 1h, bands 2-3% wider). H-PNN3 inconclusive (the latent is predictable, but feeding it back adds nothing) |
| `ml/xs_net.py` | cross-sectional network: shared encoder, attention across the tokens of the hour, vol quantiles at 1/4/24h and relative-return quantiles at 4/24h | H-XS1 supports (relative IC +0.05 at 4h both segments), H-XS2 supports, H-XS3 contradicts in the holdout (mixing adds nothing), H-XS4 inconclusive (no better than a low-vol baseline) |
| `ml/discretize.py` | lattices, k-means, honest trees with empirical-Bayes cells | H-DS1..3 inconclusive |
| `live/nn.py`, `live/nn_v2.py` | hourly shadow line of the **frozen BTC PNN** (1h and rolling 24h quantiles, sigma, ACI bands, latent, field card, H-NN10 line), journal and scores; v2 differs only in the conformal layer | forward, research only |

"The network we already have" is therefore the PNN family (BTC 1h / 1d quantiles, live in shadow) and xs.v3 / v4. NNX keeps their machinery: the non-crossing quantile head, the training protocol, the pnn KAN encoder (NNX-K), xs_net's point-in-time hourly features and seasonal factors, and the interpretability tools (probes, ablation, GAM). It extends them from BTC to the universe-L panel, from variance-only to the signed distribution, and from 1h / 1d to 1h / 4h / 24h. `live/*`, `ml/frozen.py`, `ml/hourly.py` and the live model files carry uncommitted edits from other sessions; they were read, not touched.

## 2. Data inventory (coverage only, no outcomes)

| tier | source | coverage (as of 2026-12-04) | what it can answer |
|---|---|---|---|
| A | 1h last-price bars, funding, OI, ls_ratio 4h (2021+), index 1h bars (2020+, gives the basis) | 2020/21 to now, universe L | every horizon, both segments (llm_in_sample about 4.5 years, clean_holdout 2026-07-01 .. 2026-12-04, about 156 days) |
| B | `flow_bars` 1h / 15m (taker buy / sell volume and turnover, trade counts, largest print) | 2026-05-11 .. 2026-12-02, 51 symbols, 24 bars every day for BTC (203 days) | 1h and 4h value-added; one historical test window (2026-09-01 .. 2026-12-04, all clean_holdout) plus forward; no llm_in_sample record |
| C | `flow_1m` (exact rollup of `flow_3s`: OBI at 5-100 bp bands, OFI, spread, depth 25 / 100 bp, microprice, book coverage); `liquidations` (Bybit) | flow_1m 2026-11-07 .. 2026-12-03 with standby gaps (BTC 17,746 minutes, about 46% of the span; 273 hours with >= 55 minutes); liquidations 2026-11-08 .. 2026-12-04 | 1h only. The internal test (2026-11-25 .. 12-04) has no useful power, so the forward record (2026-12-05 .. 2027-01-31) decides. 4h is descriptive; 24h is not answerable |

The data is short, and the numbers below say how short. A pooled 1h test on Tier C has about 280 distinct hours: market-wide effects cluster by time, so the effective sample is the hours, not the symbol-hours. Detecting a 1% quantile-score gain needs several hundred clean hours. Order-book claims are therefore registered as forward tests (H-NNX-10/11), and the 4-week sample is used for fitting and description only.

## 3. Targets, models, baselines, validation

**Targets.** z_h(t) = (log C_{t+h-1} - log C_{t-1}) / (sqrt(h) s_t) for h = 1, 4, 24, where s_t is the desk's per-bar sigma (robust_bc `sigma_risk_next` of bar t-1). Outputs: 7 quantiles (5..95%), P(r > 0) and P(|r| > 2 sigma). The quantiles never cross, by construction.

**Models.** NNX-Q, a per-row MLP with 21 outputs and pinball loss, is the primary model. NNX-K uses the existing KAN encoder and NNX-T a Student-t head; both are secondary. Training follows models.py: early stopping on the last 15% of dates (purged), 3 seeds, one 4-config search in-sample only, then frozen. Refits are quarterly and expanding, with a 24 h embargo (>= the longest horizon).

**Baselines.**
- B0, the desk: Student-t with location 0. Its scale is robust sigma x the hour-of-week factor over the horizon, and nu and the scale constant are fitted on each training window, so it is not a straw man.
- B1: the empirical unconditional distribution.
- B2: a linear quantile model on the same inputs and rows (the complexity-budget test).
- B3: spec A's trend signal, as a location shift and as the economic comparator.

**Scoring.**
- Quantile score (2 x pinball, averaged over the 7 taus; a CRPS approximation). Exact CRPS for parametric models, fair ensemble CRPS for sampled ones, log score for t heads.
- Brier and Brier skill for P(r > 0) and P(tail), after isotonic calibration on the validation block. PIT histograms and interval coverage (TOST, 3 pp margin).
- Economic value: a sign-or-skip rule net of the desk's costs. Round trip 9.5 bp (maker entry 2, taker exit 5.5, slippage 2, from config/fees.yaml); stress case 15 bp.

**Inference.** Per-row losses are averaged per UTC day over all symbol-hours (clustering by time). Paired daily differences are tested with Newey-West, lag 5 days (covers the 24h label overlap and vol clustering), one-sided. A stationary day bootstrap is reported as a check.

**Decomposition.** We already know scale is forecastable, so every comparison also reports NNX-Q re-centred to a zero median. That separates scale skill from location skill: a CRPS win that disappears once the location is removed is a vol result, not a direction result.

**Segments.** llm_in_sample: labels complete before 2026-07-01. clean_holdout: 2026-07-01 .. 2026-12-04. Forward: from 2026-12-05. Order-flow tiers use their own declared windows (§2). Pre-trained models are evaluated only after their weights' last modification (2025-09-10 on), so their llm_in_sample part is 2025-09-10 .. 2026-06-30.

**Order-flow value-added design.** A residual head sits on top of the frozen walk-forward NNX-Q. Its inputs are NNX-Q's 21 quantiles plus the tier's features, and it outputs additive increments initialised at zero. The control is the same head without the tier's features, fitted on the same rows with the same early stopping. The treatment-minus-control difference is the value of the features, separate from the benefit of refitting on recent data.

## 4. Pre-trained candidates (Hugging Face) and security review

Hub data was read with the Hugging Face MCP tools and the public Hub API (`?securityStatus=true`, `?blobs=true`) on 2026-12-04. No file was downloaded.

| candidate | params | licence | files / format | needs remote code? | Hub scan | downloads / likes | community (discussions, issues) | pre-training data end | CPU, <= 2 threads, ~1 GB | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **NeoQuasar/Kronos-mini** @f4e68697 + Kronos-Tokenizer-2k @26966d00 | 4.1M + 4.0M | MIT | `model.safetensors` 16.4 MB (sha256 a7d5f37e...197c) + 15.8 MB (b97ec46b...8717), `config.json` | no `trust_remote_code`; needs the 3-file `model/` package of github.com/shiyu-coder/Kronos, pinned at 67b630e67f6a18c9e9be918d9b4337c960db1e9a (2026-04-13), plus `einops`, `safetensors`, `huggingface_hub` (mixin class only) | mini: scans done, no issues. Tokenizer-2k: `scansDone: false` (safetensors only, so no pickle path, but our own check is required) | 4.5M / 42; tokenizer 3.4M / 16 | HF discussions: CUDA-only? and how to run (no bug or malware reports). GitHub: #415 KronosPredictor never calls `eval()` with huggingface_hub < 1.9, so dropout stays on and the s2 head ignores the sampled s1 (forecast correlation 0.96 after the fix); #423 / #427 attention mask and rotary bugs (open); #403 hangs on Windows after 20-40 calls; #377 `pickle.load` in the **fine-tuning** data pipeline only; PR #227 / #234 fixed future data leaking into the normalisation window in the fine-tuning dataset; #422 daily forecasts pulled toward recent levels; #429 / #387 users report poor backtests | paper: "pre-training data extends up to June 2024", test from 2024-07; mini weights created 2025-07-01, modified 2025-09-09 | weights 32 MB; a 512-token context with 32 sampled paths needs well under 1 GB; time per origin to be measured (budget rule in H-NNX-12) | **recommended** (finance-native, probabilistic by sampling, small enough for full mechanistic work: 4 layers x 4 heads, d 256) |
| ibm-granite/granite-timeseries-ttm-r2 @d6a79570 (main = 512-96-r2) | 805K | Apache-2.0 | `model.safetensors` 3.2 MB, `config.json`; `training_args.bin` (pickle) | no remote code; needs the `granite-tsfm` pip package (TinyTimeMixer is not in transformers) | scans done; `training_args.bin` flagged **caution** (pickle) | 12.6M / 169 | discussions: "can the model support probabilistic predictions?" (point forecasts only), mobile and daily-record threads; no malware reports. arXiv 2507.07296: TTM helps EUR/USD volatility after pre-training; specialised models match it on 2 of 3 tasks | Monash / LibCity collections incl. a daily Bitcoin series ending 2021 (r2); r2.1 adds web traffic, covid, etc. | tiny, fast on CPU | **optional second**, vol path only (H-NNX-15), behind an install gate |
| Salesforce/moirai-2.0-R-small | 11.4M | CC-BY-NC-4.0 | safetensors | uni2ts package | - | 10.1M / 53 | - | - | fine | excluded: non-commercial licence on a trading desk |
| google/timesfm-2.5-200m-pytorch | 231M | Apache-2.0 | safetensors | timesfm package | - | 7.0M / 272 | - | - | about 0.9 GB of weights in fp32 | excluded: too large for the RAM budget and too large for neuron-level work |
| NX-AI/TiRex | ~35M | NX-AI community licence ("other") | `model.ckpt` (pickle), `tirex.onnx` | tirex package | scans clean | 4.0M / 102 | - | trained on Chronos datasets + GIFT-Eval pretrain | - | excluded: pickle weights, custom licence |
| time-series-foundation-models/Lag-Llama | 2.4M | Apache-2.0 | `lag-llama.ckpt` (pickle, the file the official loader uses) + safetensors | lag-llama GitHub code + old GluonTS pins | scans clean | - / 259; last update 2024-05 | stale stack | 2023-24 corpus | fine | excluded: its loader goes through the pickle checkpoint, and the dependency stack conflicts with ours |
| AutonLab/MOMENT-1-small | 37.9M | MIT | safetensors (+ `pytorch_model.bin`) | momentfm package | - | 2.7M / 11 | - | Time-series PILE | fine | not chosen: no probabilistic head, no finance focus |
| Amazon Chronos / Chronos-Bolt | - | - | - | - | - | - | - | - | - | **excluded by the user's rule** (not evaluated) |

**Prior from the literature.** Rahimikia, Ni and Wang (arXiv 2511.18578) find that off-the-shelf time-series foundation models perform poorly on daily excess returns, zero-shot and fine-tuned; only models pre-trained on financial data from scratch help. arXiv 2606.27100 finds that gains over the random walk are small and sparse. The Kronos paper's own crypto volatility R^2 is 0.146. The pre-trained hypotheses therefore carry priors of 0.05-0.2.

**Security policy for stage 2 (binding).**
1. Weights in **safetensors only**. If a pickle were ever unavoidable (it is not for the recommended models), it must pass `picklescan` and `fickling --check-safety` and be loaded with `torch.load(weights_only=True)`. `training_args.bin`, `.ckpt`, `.pt` and `.bin` files are never downloaded.
2. Download by plain HTTPS from `https://huggingface.co/<repo>/resolve/<commit>/<file>` at the pinned commit (never `main`) into `data/models/hf/<owner>__<repo>@<commit>/`. Check each file's sha256 against the Hub LFS oid recorded above and write a `manifest.json` (repo, commit, file, size, sha256, licence, download time). Abort on any mismatch. No HF token: these are public models.
3. **No `trust_remote_code`.** The Kronos `model/` package (3 files at commit 67b630e) is fetched as raw files at that commit and read in full before any import. Imports must be torch / numpy / einops / huggingface_hub only; no network, file, subprocess or `eval` / `exec` calls at import or inference. The sha256 of each file goes into the manifest. Nothing else from the repo (fine-tuning scripts, web UI, examples) is fetched or executed. `model.eval()` and `tokenizer.eval()` are called explicitly (issue #415). Open issues #423 / #427 are recorded as known caveats, not patched.
4. The pre-trained models run in an **isolated venv outside the repo** (for example `C:\Users\Asus\.venvs\nnx-hf`). That process reads parquet inputs exported by the project env and writes parquet predictions / embeddings to `data/research/nnx/`. It never opens the lake, `.env`, `keys/` or `data/live`, and the project venv used by the live loops is not changed.
5. Every run logs model repo + commit + file sha256, code sha256 and library versions into its output card. Changing any of them is a new track.

## 5. Interpretability plan (cross-validated)

**Subject models.**
- M25: NNX-Q seed 0, frozen at the refit whose training ends 2025-06-30, so everything after is out of sample for it. Replicated on seeds 1 and 2.
- Kronos-mini: 4 layers, 16 heads, 2,048 MLP neurons.

**Search vs held-out.**
- Search period S = 2025-07-01 .. 2026-06-30, split into 4 quarterly folds. For Kronos, S starts 2025-09-10.
- Held-out H = clean_holdout. No search, probe-hyperparameter choice or preselection ever sees H.

**Operations.**
1. Unit, channel and head ablation, by zeroing and by the training mean. Group ablations by layer and by the input group each unit loads on.
2. Greedy backward elimination and 500 random subsets per size, with the mean fold QS on S as the objective (H-NNX-16).
3. Activation patching between regimes: donor high-vol, recipient low-vol, same symbol and hour of week. Per unit, the share of the scale gap (q90 - q10) and of the location gap (q50) restored (descriptive).
4. Linear probes of hidden activations for:
   - vol state, hour of week, weekend;
   - v0 direction state and the 9 cells;
   - funding extremes, OI build-up;
   - for the Tier C head only (descriptively): sweeps, liquidation cascades, OBI extremes.
5. Probe controls: a day-block label-shuffle null, a randomly initialised network of the same architecture (selectivity = trained minus random-init score), and amnesic / INLP removal of the probed directions against random removals of equal rank (the causal test).
6. Unit naming by additive splines (sparse.gam_search), reused from H-SP3.

**What counts as a finding.** Each finding has to hold on H, not on S:
- an ablation subset whose held-out gain beats both the intact model (one-sided 5%, Holm) and 95% of random subsets of the same size, and replicates on another seed;
- a probe that beats the shuffle null and the random-init network by >= 0.05, and whose amnesic removal hurts more than random removals;
- a regime-specific unit preselected on S whose in-minus-out ablation cost is positive on H.

Everything else (head-ablation tables, patching maps, SAE dictionaries, GAM shapes) is description and is labelled as such.

## 6. Registered hypotheses (20 trials; Holm within family)

| id | family | claim (one line) | prior |
|---|---|---|---|
| H-NNX-1 | nnx_fc | NNX-Q beats the desk's sigma model (Student-t, zero mean) in quantile score at 1h and 4h | 0.60 |
| H-NNX-2 | nnx_fc | same at 24h | 0.30 |
| H-NNX-3 | nnx_fc | calibrated P(r > 0) has positive Brier skill at some horizon | 0.10 |
| H-NNX-4 | nnx_fc | P(\|r\| > 2 sigma) beats the desk's t tail probability at 1h and 4h | 0.50 |
| H-NNX-5 | nnx_fc | NNX-Q beats a linear quantile model on the same inputs (complexity budget) at 1h and 4h | 0.35 |
| H-NNX-6 | nnx_fc | raw 50 / 80 / 90% intervals calibrated within +/-3 pp at every horizon (TOST) | 0.35 |
| H-NNX-7 | nnx_fc | sign-or-skip on NNX-Q's mean earns > 0 net of 9.5 bp at 4h or 24h | 0.07 |
| H-NNX-8 | nnx_of | taker-flow features (Tier B) lower 1h and 4h quantile score (2026-09..12 window + forward) | 0.30 |
| H-NNX-9 | nnx_of | taker flow adds Brier skill for P(r > 0) at 1h | 0.10 |
| H-NNX-10 | nnx_of | book features (Tier C) lower the 1h quantile score, forward from 2026-12-05 | 0.30 |
| H-NNX-11 | nnx_of | book features add Brier skill for P(r > 0) at 1h, forward | 0.08 |
| H-NNX-12 | nnx_pt | Kronos-mini zero-shot beats the desk's t in CRPS at 1h, 4h and 24h | 0.15 |
| H-NNX-13 | nnx_pt | Kronos-mini zero-shot P(r > 0) has Brier skill at some horizon | 0.05 |
| H-NNX-14 | nnx_pt | Kronos-mini embeddings (PCA-16) added to NNX-Q lower 1h and 4h quantile score | 0.20 |
| H-NNX-15 | nnx_pt | TTM-r2 zero-shot variance path beats the desk variance at 1h / 4h / 24h (install gate) | 0.20 |
| H-NNX-16 | nnx_mi | a searched ablation subset improves held-out quantile score beyond random ablations and replicates | 0.15 |
| H-NNX-17 | nnx_mi | hidden layers encode vol state and weekend selectively and use them causally (amnesic) | 0.60 |
| H-NNX-18 | nnx_mi | removing the v0 direction-state directions moves the median and worsens quantile score | 0.15 |
| H-NNX-19 | nnx_mi | some units are regime-specific (high vol / R9 / weekend), preselected on S, confirmed on H | 0.30 |
| H-NNX-20 | nnx_mi | Kronos-mini's residual stream encodes vol state and hour of week, and the vol direction drives its sampled spread | 0.45 |

## 7. Power (what stage 2 can decide)

- **Tier A.** About 156 holdout days x 23 symbols x 24 origins. The paired daily-difference design detected 0.3-0.6% pinball gains at 1h in H-PNN1 / H-XS2, so H-NNX-1/4/5 are decidable. At 24h, overlap reduces the effective sample to about 156 days, and a gain below ~1% will read as inconclusive.
- **Direction.** H-NN2's holdout Brier-skill CI was about +/-0.01. A real skill of 0.002 is undetectable; inconclusive is the expected honest answer.
- **Tier B.** About 95 test days, then forward.
- **Tier C.** Forward only. By 2027-01-31, roughly 700-900 usable hours at the current collector uptime.
- **Kronos.** 8 symbols x about 450 days (fewer if thinned). The holdout part is about 156 days x 8, roughly the same day count as H-PNN1's 1d test, which could not separate models. 1h / 4h claims are more decidable than 24h.

## 8. What stage 2 needs

**Packages (none installed in stage 1).**
- Isolated venv: torch CPU (same 2.15 as the project), numpy, pandas, pyarrow, einops, safetensors, huggingface_hub >= 1.9 (the mixin class only; also contains the #415 eval-mode fix).
- For TTM only, behind the gate: granite-tsfm at a pinned version whose dependency tree must not require downgrades.
- No picklescan / fickling needed while everything stays safetensors.
- The project venv needs nothing new: torch, xgboost, lightgbm, statsmodels and sklearn are present. CRPS, fair CRPS and TOST are implemented in-house.

**Downloads.**
- Kronos-mini 16.4 MB, Kronos-Tokenizer-2k 15.8 MB, 3 raw code files from GitHub at 67b630e.
- TTM-r2 3.2 MB (config + safetensors only).
- Total < 40 MB under `data/models/hf/`.

**Disk.** Outputs under `data/research/nnx/` <= 300 MB (predictions parquet, PCA embeddings, probe activations for a sample). data/ is near its 30 GB budget, so the cap is binding.

**RAM.** Every job <= 1,000 MB via `governor.py run --mb <=1000 --slots light --threads 2`. The Tier A panel (~1M rows x ~70 float32 columns) is about 300 MB; Kronos inference well under 1 GB.

**CPU time (estimates, 2 threads).**

| job | estimate |
|---|---|
| NNX-Q walk-forward (19 quarterly refits x 3 seeds, + search) | 4-6 h |
| B2 / NNX-K / NNX-T | +3 h |
| Tier B / C heads | < 1 h |
| Kronos zero-shot | capped at 8 h by the thinning rule |
| Kronos embeddings (about 22k origins) | ~1 h |
| TTM | < 1 h |
| Interpretability (inference only) | 1-2 h |

Total about 15-20 CPU-hours, spread over 2-3 days around the desk's jobs.

**Order of work.**
1. Build the feature panel and the Tier B / C feature builders, with point-in-time tests.
2. NNX-Q walk-forward and baselines; record H-NNX-1..7.
3. Tier B heads (H-NNX-8/9, historical part); freeze the Tier C heads for forward (H-NNX-10/11).
4. Security-gated download and code review of Kronos, timing, then H-NNX-12..14.
5. TTM gate, then H-NNX-15.
6. Interpretability, H-NNX-16..20.
7. Report and diary.

The forward parts (H-NNX-8..11) need a small logger only if the heads are to be scored live. Otherwise they are scored retrospectively from the lake at the evaluation dates, which is equivalent because the heads are frozen.

## 9. Sources

- Kronos: [paper arXiv 2508.02739](https://arxiv.org/abs/2508.02739), [GitHub shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) (issues #377, #403, #415, #422, #423, #427, #429; PR #227), [HF Kronos-mini](https://hf.co/NeoQuasar/Kronos-mini), [HF Kronos-small](https://hf.co/NeoQuasar/Kronos-small)
- TTM: [HF granite-timeseries-ttm-r2](https://hf.co/ibm-granite/granite-timeseries-ttm-r2), [arXiv 2401.03955](https://arxiv.org/abs/2401.03955), [arXiv 2507.07296](https://arxiv.org/abs/2507.07296)
- Evaluations: [Re(Visiting) TSFMs in Finance, arXiv 2511.18578](https://arxiv.org/abs/2511.18578), [Pretrained TSFMs for financial return forecasting, arXiv 2606.27100](https://arxiv.org/pdf/2606.27100)
- Others screened: [Moirai-2.0-R-small](https://hf.co/Salesforce/moirai-2.0-R-small), [TimesFM-2.5](https://hf.co/google/timesfm-2.5-200m-pytorch), [TiRex](https://hf.co/NX-AI/TiRex), [Lag-Llama](https://hf.co/time-series-foundation-models/Lag-Llama), [MOMENT-1-small](https://hf.co/AutonLab/MOMENT-1-small)
- Interpretability methods: Hewitt and Liang 2019 (control tasks), Elazar et al. 2021 (amnesic probing), Ravfogel et al. 2020 (INLP), Meng et al. 2022 (activation patching / causal tracing), Bricken et al. 2023 (SAE)
