# Bias ledger v1 (program BIAS part B), 2026-12-06

_Code: `src/ai_trader/research/biases.py` (model and sources in its docstring), tests `tests/test_biases.py`. Outputs:
`research/live/BIASES.md` and `data/research/biases/{state.json, history.jsonl, vetoes.parquet}`. Links and tracked
hypotheses: `research/bias_links.yaml`. Nothing here changes rules.yaml, the gate, risk.yaml or LIVE_CEILINGS._

## Why

The user (2026-12-06): rules must be updated continuously, otherwise they go static. The 234 live rules change only
when a registered test runs. The ledger turns each rule into a prior. The prior is updated by every new evidence item and
fades with exponential forgetting. Each rule then carries a graded strength in [0, 1] and a direction, not a binary
active / retired flag.

## Design

- **Scale.** Each evidence item is a z score *for the rule's claim*: z_i ~ N(mu, 1 / w_i), where mu is the expected z
  of one standard test of the claim. The conjugate normal update has a grade prior worth one test (A 2.5, B 1.5,
  C 0.75; retired 0). With unit weights and a flat prior, P(claim) = Phi(mu / sd) is Stouffer's combined z.
- **Weights.** clean_holdout rows count 1, llm_in_sample and pooled rows 0.5. Every weight is multiplied by
  0.5^(age / half-life): 60 days for microstructure and execution areas, 180 days otherwise. The prior does not decay,
  so a rule without fresh evidence drifts back to its grade, never to certainty.
- **Orientation.** A link (rule, hypothesis) points the way the hypothesis' *in-sample* result pointed when the rule
  was written. An avoid rule built on a failed edge ("W2/W3/W6 not supported") gets -1: a later holdout that finds the
  edge counts against the rule, and another inconclusive test counts +0.5 for it. Overrides go in `bias_links.yaml`
  (`orient`). Before this was added, the first dry run counted the evidence for "don't spend capital" rules as evidence
  against them (diary, mistake).
- **Sources, point in time.**
  - Recorded result rows (ts <= as_of).
  - The interim forward-test snapshot (`forward_tests/status.json`, criterion-oriented t, weight 0.5 x n / need).
  - Forward counterfactuals of every candidate the gate blocked in a decision session. Entry at the candidate's
    price, its stop, exit at the stop or after 24 h, on lake 1h bars read as_of, net of 10.8 bp. Per-day means use
    the effective sample size m / (1 + 0.6 (m - 1)). This stream enters as one test whose z grows with its data.
  - rules.yaml as it was committed at as_of.
  - The 30-day drift reference sees the outcome stream only as it was known then. The same as_of gives byte-identical
    output (checked).
- **Outputs.** mu +- sd, P(claim), strength = |2P - 1| x min(1, |mu| / 1.5), direction, n_eff, last evidence, DRIFT
  (mu moved > 1 SD in 30 days, or the direction flipped; only once the 30-day-old posterior had >= 1 test of evidence),
  STALE (no evidence in 30 / 60 days), stale-soon, and grade_gap (prior z minus posterior mu: where the grade
  overstates the evidence).
- **Views.** `graded()` returns id -> {kind, strength, direction, p_claim, stale, drift}. `for_prompt()` gives one line
  per rule, signed strength first. Both are drop-ins for `rules.for_prompt()`'s binary list.

## First update (as_of 2026-12-06T21:55Z)

The run used 234 live rules, 16 tracked hypotheses, 1684 evidence items and 247 scored blocked candidates.

- **Drift: 0.** This is a cold start: 30 days ago almost no result rows existed (the first ones date from 2026-11-07),
  so no rule had a reference posterior to drift from. The flag becomes meaningful from early January.
- **Stale: 0 rules**, but 40 go stale within a week unless new evidence arrives: all of MS, SIM, MD, MINE, SP, FLOW and
  MM, plus EXEC-1/2. These are the 60-day half-life areas, last tested on 2026-11-12 (one-day microstructure pilot).
  Five tracked hypotheses are stale (H-OF6, H-OF7, H-MS5b, H-PD5, H-SP4): their forward tests have n = 0.
- **Evidence against the claim: R-SIG-5** (P 0.35).
- **Weakest:** R-MAC-4, R-VBOS-2, R-SIG-2/3, R-DS-1..5, R-XS-4, R-ROUGH-2. Their P(claim) is 0.63-0.67 and their
  strength <= 0.06: one in-sample test each, mostly inconclusive.
- **Grade overstates the evidence:** R-VBOS-2, R-SIG-2, R-SIG-3 (B, mu 0.22). The A rules R-VOL-7, R-VOL-5, R-VOL-2
  and R-PD-4 still have P ~ 1 but mu ~ 1.3-1.4, below the A prior of 2.5.

**R-PX-9 (weekend block):** P(claim) 0.98, strength 0.40, mu +0.62 +- 0.29, n_eff 11.3.
- The WKD results support the block. H-WKD-3 contradicts non-inferiority in both segments, which counts for the block,
  and the inconclusive H-WKD-2 counts +0.5 each.
- The H-W2 holdout 'supports' row counts against it.
- The forward stream: 246 blocked weekend candidates (8 symbols, 3 weekend days) would have made -0.07 R each on
  average. Per day: +0.02 R on 11-28, +0.04 R on 11-29, -0.30 R on 12-05. The block was right 55% of the time, a weak
  forward z of +0.41.

**WKD targets:** H-WKD-1 strength 1.0 (with). H-WKD-3 and H-WKD-4 0.5 (against their registered claims). H-WKD-2 0.04
(against).

## Proposal (not deployed): avoid rules as graded penalties instead of vetoes

Hard limits stay hard and are not touched: LIVE_CEILINGS, config/risk.yaml, the kill switch, stop caps, the daily stop
and max open positions. The proposal covers only the *bias* gate (execution/gate.py) and the desk contract.

1. **Gate (execution/gate.py `hit`).** Today an active A/B avoid rule blocks and a C rule warns. Proposed:
   `severity = block` if strength >= 0.8 (or the rule is tagged `hard: true` in rules.yaml, for rules that protect
   capital mechanically, e.g. R-AVOID-1 failed families); `penalty` if 0.2 <= strength < 0.8; `info` below 0.2, or if
   the direction is against. A penalty subtracts `lambda x strength x |effect_R|` from the intent's net_er_r. effect_R
   is the rule's measured R cost when it has one (R-PX-9: 0.63 R, the in-sample weekend-minus-weekday entry gap of
   H-WKD-3), otherwise 0.10 R; lambda = 1. The risk engine's `min_net_expected_r` then decides, so a penalised trade still needs a positive
   expected edge after the penalty. GateResult gains `penalties: [{rule, strength, r}]`, journaled.
2. **Decision session (agent/decision.py, the packet).** Load `biases.for_prompt()` in place of `rules.for_prompt()`.
   Each candidate card shows the rules fired with their signed strength (e.g. `R-PX-9 avoid 0.40`). A `take` against a
   fired avoid rule with strength >= 0.5 must carry a `bias_override` reason naming the evidence. The harness logs it.
   The LLM still cannot size or touch limits.
3. **Desk contract (desk/contract.py `validate`).** Proposals already cite `rules`. Add a check against
   `biases.graded()`: citing a rule whose direction is against, or whose strength is < 0.2, is a warning. A proposal
   that goes against a fired avoid rule with strength >= 0.8 is an error unless the rule is not hard and a
   `bias_override` is given. Stale rules are listed in the warnings.
4. **Feedback.** Every penalised or overridden trade, and every blocked candidate, flows back into the outcome track
   (already built for blocked ones), so the strength of an avoid rule moves with its forward cost.
5. **Rollout.** Run shadow-only first. The gate computes both decisions and the session journals what graded mode would
   have done, for at least 4 weekends, before the user switches modes. Changing the gate is a pinned tool version
   change (CLAUDE.md principle 8), so it starts a new track record.

For R-PX-9 today, graded mode would keep blocking in effect. Strength 0.40 gives a penalty of 0.40 x 0.63 = 0.25 R. The
spec A candidates carry net_er about +0.10 R, so after the penalty they fall below the engine minimum. Only a weekend
candidate whose own measured edge beats 0.25 R plus that minimum would pass. If forward weekends start paying, the
strength, and with it the penalty, falls on its own.
