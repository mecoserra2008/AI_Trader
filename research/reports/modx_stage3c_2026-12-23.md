# MODX stage 3c: spec A stops sized with 1m-RV sigma (RVX M0, ACFR V2_g2) vs robust_bc on universe L (2026-12-23)

Registered in dc29175 (research/hypotheses_pending/MODX_S3C.yaml) before any computation, under protocol §3a (book-candidate tier, one-sided p < 0.15). The lead is post-hoc: it was seen in stage 3b on the 8 majors for 2025-2026 and was not a registered hypothesis there. Research only: no orders, and no change to live or paper risk.

## Plain-language summary

**Question.** Would spec A's stops and risk units be better sized with a 1-minute realised-variance forecast than with the robust_bc sigma in force? The two candidates are RVX M0 (the VOLTF log-HAR on 1-minute RV) and ACFR V2_g2 (regime rough-volatility). Average stop width is kept the same: the median stop is matched to 4 × robust_bc.

- **Universe:** universe L minus TRX, ATOM and ETC, which have no RVX or ACFR forecasts. That leaves 20 perps.
- **Period:** 2023-01 to 2026-12.
- **Out-of-symbol check:** the 12 symbols not used in stage 3b.

**Answer: no. The stage-3b lead does not survive the wider universe and the longer period.** All four hypotheses are inconclusive.

- **20-symbol book, in-sample (2023-01 to 2026-06, 1,078 trades per source):**

  | sigma source | Sharpe | max DD |
  |---|---|---|
  | robust_bc | 0.81 | 173 R |
  | RVX M0 | 0.79 | 166 R |
  | ACFR | 0.71 | 166 R |

  - Sharpe differences vs robust_bc: −0.03 for RVX M0 (one-sided p 0.61) and −0.10 for ACFR (p 0.80). Both point the wrong way, far from the p < 0.15 bar.
  - Drawdown is slightly smaller (by 7 R) but not significant (p 0.35 / 0.20).
- **Holdout (2026-07 onward, 103 trades):** Sharpe 1.76 (robust_bc) vs 1.83 (RVX M0) and 1.97 (ACFR). The differences are +0.07 / +0.21, not significant (p 0.40 / 0.25).
- **Out of symbol, 12 symbols:** in-sample the alternatives are worse (−0.07 / −0.12, p 0.84 / 0.92). In the holdout they are better (+0.04 / +0.28; ACFR p 0.098 one-sided, unadjusted, holdout only).
- **8 majors, 2023 onward:** RVX M0 +0.04 in-sample, +0.13 in the holdout; ACFR −0.05 / +0.19.
- **Reading:** the 2025-2026 majors window that suggested the lead was a favourable slice. Over 2023-2026 on 20 symbols, robust_bc is as good as or better than the 1-minute-RV sigmas for spec A.
- **Why:** with 1-minute-RV sigma the stops end up wider relative to recent noise (stop share 50% / 47% vs 57%), but mean R per trade falls (0.34 / 0.28 vs 0.38 R in-sample). Spec A's edge comes from trend exits, and how the risk unit is spread across trades matters little.
- **Coverage, holdout, k fitted in-sample:**
  - At the 10% rate, robust_bc misses too often: 10.8% (Kupiec p 0.001). RVX M0 is calibrated (10.3%, p 0.23); ACFR misses 10.6% (p 0.02).
  - At the 1% rate all three are acceptable (p 0.11 / 0.40 / 0.88).
  - The coverage-error tests do not separate the alternatives from robust_bc (p 0.24-0.38).
  - So RVX M0 is better calibrated at the 90% band, but not significantly better than robust_bc, and that does not turn into book value.

**Decision.** Keep robust_bc for spec A stops. Under the registered rule, no forward read is registered and no logger is built.

## 1. Verdicts (7 result rows)

| id | claim | verdict | key numbers (20-symbol book unless stated) |
|---|---|---|---|
| H-MODX-91 | RVX M0 sigma stops raise the Sharpe vs robust_bc (§3a) | inconclusive | in-sample −0.025 (Holm p 0.61); holdout +0.065; out-of-symbol in-sample −0.073 |
| H-MODX-92 | ACFR V2_g2 sigma stops raise the Sharpe (§3a) | inconclusive | in-sample −0.100 (Holm p 0.80); holdout +0.207 (p 0.25); out-of-symbol in-sample −0.124 |
| H-MODX-93 | smaller max drawdown | inconclusive | in-sample DD −6.7 / −7.4 R (p 0.35 / 0.20); holdout −4.9 / −6.7 R |
| H-MODX-94 | better holdout coverage | inconclusive | coverage-error p 0.24 / 0.30 (10%), 0.38 / 0.38 (1%); robust_bc Kupiec at 10% p 0.001 |

Matched-width constants: k = 4.00 (robust_bc), 3.94 (RVX M0), 3.73 (ACFR). Trial count: 2 new sources, on top of the stage-3b decision family of 7 (disclosed).

## 2. Integrity notes

- **H-JD1:** the Inf / NaN row is still flagged and was not edited.
- **Data:** TRX, ATOM and ETC were excluded because the RVX and ACFR forecast series were never produced for them; this was declared at registration. The RVX and ACFR forecasts are their monthly walk-forward series.
- **Overlap with stage 3b:** the 8 majors' 2025-2026 trades were seen in stage 3b. The 2023-2024 period and the 12 other symbols are new for this question.
- **Commits:** both used the safe script, which pulls under the repo lock, builds the temporary index from the current HEAD, appends to shared files only, aborts on deletions, and re-syncs the real index after the commit.

## 3. Method

- **Code:** `src/ai_trader/research/modx/stage3c.py`. Frames and 1h stop paths come from `stage3b_use.prep`, using the deployed `trend_sleeves` code on the lake.
- **Spec A walk:** stop distance d = k_src σ_src at each 4h close. Entries happen only where all three sources exist. Book R is marked daily, as in XTA, with `net_r` 'peg' costs.
- **Bootstrap:** paired stationary bootstrap of the daily books (mean block 20 days, 4,000 reps) for the Sharpe difference and the drawdown difference. Holm over the 2 sources.
- **Coverage:** Kupiec per source and segment, and `rvx_core.coverage_error_test` (UTC-day bootstrap) in the holdout.
- **Compute:** one governor process at a time, 700 MB cap, about 15 minutes.
