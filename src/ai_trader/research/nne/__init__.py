"""NNE (neural evolution) research program: stage 1 infrastructure.

Design: research/reports/nne_design_2026-12-05.md. Hypotheses H-NNE-n (families nne_*), research/hypotheses_pending/NNE_g1.yaml.

Modules
  validity  segments, sealed in-sample access, purged + embargoed blocked k-fold and walk-forward, Thresholdout (reusable
            holdout), LORD++ (online FDR across generations), deflated score over all trials, complexity-budget IUT.
  registry  append-only trial registry: every trial with config hash, data hash, per-fold scores, status (failures too).
  data      the NNX panel built into NNE's own cache (in-sample view only in stage 1), row / sequence / future-window batches.
  models    quantile heads and architectures: MLP (NNX-Q), linear QR, VIB, TabM-mini (BatchEnsemble), TSMixer, PatchTST-lite,
            Mamba-lite (pure-PyTorch selective scan), CfC-lite, gated / cross-attention fusion, regime MoE router, JEPA, stitching,
            unit grafting and distillation losses.
  train     one training loop for all of them (pinball + auxiliary losses, inner purged validation block, early stopping,
            post-step hooks for pruning masks / EWC), and the purged k-fold driver that logs to the registry.
  prune     iterative magnitude pruning with weight rewinding (lottery tickets), masks and sparsity accounting.
  continual time-fold continual training with measured forgetting; replay buffer and EWC.
  interp    activation hooks, per-unit ablation by regime / vol / weekend / event, activation clustering vs regime, sparse
            autoencoder, residual decomposition ("what the model misses most").
  pilot     stage-1 timing / feasibility runs on in-sample data only.

Rules: training and model selection on llm_in_sample only; clean_holdout only through validity.Thresholdout (fixed budget per
generation) and one confirm p-value per registered hypothesis (LORD++ stream); every winner must pass a forward test from its
registration date before any desk use. Never SPYUSDT; nothing here touches data/live or the live model files.
"""
