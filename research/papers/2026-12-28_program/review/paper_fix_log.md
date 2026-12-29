# PAPER-FIX: how the adversarial review was applied (v1.1, 29 December 2026)

This log records the action taken on every non-CORRECT item of `review/paper_check.md` (review of v1.0 at `82b4ef4`). The paper is now v1.1 (title page). Every changed number was re-checked against the primary source the review names, not against `facts/`, before it was applied. Where the primary source did not support the reviewer's replacement text, the text was adjusted and the disagreement is recorded below.

Actions: **fixed** (reviewer's correction applied, possibly reworded), **fixed (modified)** (corrected, but not with the reviewer's exact text because the source says something slightly different), **softened** (claim weakened or qualified), **kept** (no change, with the reason).

## 0. Counts re-derived at `a0115d0`

The working-tree `research/hypotheses_results.jsonl` had been restored to HEAD before this pass (3,863 rows; identical to `a0115d0`). Counts were re-derived from `git show a0115d0:research/hypotheses_results.jsonl` with a short script (governor, light slot):

| quantity | v1.0 | v1.1 | check |
|---|---|---|---|
| result rows | 3,862 | **3,863** | line count |
| tested identifiers | 1,797 | **1,798** (untested 213) | distinct ids with a row |
| ids with an IS or HO verdict (Table III) | 1,651 | **1,652** | 1,798 − 136 pooled-only − 2 second-tier − 8 non-standard |
| Table III row "None" × "Inconclusive" | 97 | **98** (row total 165) | latest row per id and segment |
| Table III column "Inconclusive" | 1,016 | **1,017** | |
| App. B block `XT` | 5 tested, HO 0/0/5 | **6**, HO **0/0/6** | atlas `block_of`; every other block identical to `facts/tables/blocks.csv` |
| ledger PROGRAM, 2026-12-28 | 13,267 | **13,268** (RV 2,301; TREND 2,028) | `ai_trader.research.ledger.n_trials` |

The changed counts were propagated to the title page, abstract, Resumo, chapters 1, 3, 6 and 9, Table III, Appendix B, and to `facts/facts.md` (with a dated correction note) and `facts/tables/{overview_counts.json, is_ho_combinations.csv, verdicts_by_segment.csv, blocks.csv, trials_by_family.csv}`. Figures 1 (funnel: tested 1,798), 2 (timeline: 3,863 rows) and 10 (row references only) were regenerated with `thesis/figures/make_figures.py fig01 fig02 fig10` under the governor. The values in Figure 10 did not change; only the row references in its sidecar did. Figure notes carry no counts and needed no edit.

## 1. WRONG

| id | action | detail |
|---|---|---|
| W1 | fixed | All counts as in §0, in every location listed by the review (title page, abstract, Resumo, 01 ×3, 03 ×2, 06 ×3, Table III, 09, App. B XT row and total). |
| W2 | fixed | 08: "about 0.011 at zero edge and 0.0016 under the de-biased predictive distribution" (`v11u` §5: zero 0.011; PREDICTIVE 0.0016; `v1ch` §6 0.011). |
| W3 | fixed | 08 text "seventy-fourth"; Figure 8 note "74th" (`v11u` l.55, l.161). |
| W4 | fixed | 06: four of five OPTW3 primaries inconclusive; expiry pinning recorded contradicts/contradicts (rows 3440/3441) but uninterpretable because of the look-ahead in its Thursday control (`optw3` l.59). |
| W5 | fixed | 06: one payer measured and positioned opposite, one moved prices without being paid back, two not visible (`intake3` l.27). |
| W6 | fixed (modified) | 06: the funding-settlement effects are 0.5 to 1.5 bp gross. The reviewer's tail "the expiry and month-end trades do not pay net either" is not quite right: M5 (Deribit max-pain hold) is +33.1 bp net in sample, although insignificant (t 0.67, p 0.25; `strange1` l.86, l.121). The text now says that "none of the expiry, settlement-window and month-end trades is significant after costs". |
| W7 | fixed | Table V: H-EXECV1C-1 "Inconclusive / inconclusive (IS condition met)" (rows 3794/3795). |
| W8 | fixed | 06: only the third batch was restricted to a named, measurable payer with priors ≤ 0.05. Checked in the registry: H-IN2 priors 0.10 to 0.40, H-IN3 0.02 to 0.05. |
| W9 | fixed | 04, 05, 06: "free first-of-month Deribit quote snapshots from a commercial vendor" (`tardis_calibration` title, l.18, l.54). |
| W10 | fixed | 06: "Three further studies measured the payment directly." |
| W11 | fixed | 03: "From about 20 December onwards", consistent with the following paragraph. |
| W12 | fixed | 03: 2,009 identifiers carry a prior (H-HFFX-5 and H-VOLX-3 have `prior: null`, checked in the registry). |
| W13 | fixed | 01: the holdout runs to each study's data edge, typically 17 to 22 December 2026. |
| W14 | fixed | The statement is unchanged. It is now true because W1 was fixed: every count traces to the committed file at `a0115d0`. |

## 2. MISATTRIBUTED

| id | action | detail |
|---|---|---|
| M1 | fixed | 07 and Table VIII now separate the two gates: (a) the H-FUNDR-9 G1 crowded-side delay, +0.039 / +0.066 on Book v1c; (b) the H-FUNDR-4 desk sign guard, +0.057 / +0.044 on the 20-coin sleeve, with the right sign on 14 of 19 coins in the HO (`fundr` l.58, l.92; rows 3330/3331, 3344/3345). The table row now reads "Delay of entries on the crowded funding side (G1)". "Only one candidate passes" now reads "Only one addition to Book v1c passes" (inventory #244). |
| M2 | fixed | 07: no forward read is registered for G1; the weekly review covers the short-side guard (H-DESK-FG1); the crowded-side effect is on a separate forward read (`fundr` l.73-81). |
| M3 | fixed | 08: 87th percentile = V1CH, 500 sets, book level; 98th = TRENDX, 200 sets, daily sleeve, "an earlier study" (`v1ch` l.104-108; `trendx` l.21). |
| M4 | fixed | 03 (H3), 06 text and Table IV: turnover ≥ USD 20m, drawn point in time from the 614-contract panel, daily rule, against the six book coins (`trendx` l.16-17, l.84). The core is defined as the six coins in the H3 null. Table IV's HO cell was filled (1.55 vs 1.41). |
| M5 | fixed | Table IV note, 06 text and the Table VI summary: "contradicted in sample; inconclusive overall". |
| M6 | fixed | 06: "five of the 69 eligible coins with at least ten in-sample trades pass p < 0.15 individually, fewer than expected by chance". |
| M7 | fixed | (a) 03 H6 states that H-CARRY-1 was registered against zero and that the comparison with the bill rate is ex post; it names the registered above-cash tests. App. A H6 row annotated the same way. (b) 06: entry when the HAR forecast covers the round-trip cost over a seven-day hold, exit when it turns non-positive (`carry` l.20-22; `carryx` §2 table). (c) Table V basis row: "Supports / contradicts", IS p = .015 (rows 3259/3264). (d) Table V perpetual-only row: per unit gross; IS +7.1 and −7.1 %/yr; "Inconclusive and contradicts / contradicts" (rows 3230/3231, 3245/3246); 06 text adds "per unit of gross exposure". |
| M8 | fixed (modified) | 03 H4 and 07 §7.4 now call H-BOOKX-1b post hoc and the nearest registered test, a bound on honest selection rather than a test of the two-sleeve book. 07 adds that the registration stated DSR N = 144 while the report uses the 216 book trials actually run, which is conservative. **Disagreement on one number:** the reviewer writes "323 streams", but H-BOOKX-1b runs on U' = U minus the perfect-hedge carry stream, i.e. **322** streams (registry H-BOOKX-1b; `bookx` l.9, l.28). The text says 322. |
| M9 | fixed | Table VIII row replaced by the registered §3a test H-EXECV1C-B: −0.013 [−0.043, +0.018] / −0.040 [−0.115, +0.019], inconclusive (rows 3802/3803). |
| M10 | fixed | Table V: H-MKOUT-1 "Supports / supports (registered claim: the loss)"; H-VOLMON-1 "Contradicts / inconclusive"; H-OPTW1-1 HO "B1 −1.23 %/wk; other cells ≤ 3 trades", "Inconclusive / inconclusive" (rows 2887/2888, 3278/3279, 3310/3311; `optw1` l.88). |
| M11 | fixed | 06: holdout comparison against the live estimator, 35 % at 1 h and 44 % at 4 h (`synthesis` l.14-15). |
| M12 | fixed | 06: 230 of 230 in-sample cells of bar sizes × volatility regimes, 191 of 192 in the HO (`acfr` l.24, l.148). |
| M13 | fixed | 06: second batch of six candidates including a 42-cell calendar family; smallest q = .376. |
| M14 | fixed (modified) | 06 and Table V: losses come from adverse selection "even where the maker fee is zero"; −339 bp/day is taker-taker and maker legs lose 8 to 20 bp/day (`spreadmm` l.196-198; `config/fees.yaml` 0.0 bp maker class). The reviewer's extra detail on weekend quoting ("a few cents", "one side-restricted variant on a forward test") was not verified in this pass, so the original "small amounts per symbol and weekend" was kept. |
| M15 | fixed | Abstract, Resumo, 01 and 09 (×2) now say about 1.0 for the 1.40 book and 0.98 for the forward-producible version (1.38 from 2022) (`v11u` l.207). 08 also gained the restatement "1.40 → about 1.00". |
| M16 | fixed | 01: "Pooled over all 1,168 claims coded by the two meta-analyses, survival is about 4.7 / 16.5 / 15.1 %". 08 keeps META's 988-claim rates (5.1 / 18.5 / 15.0 %) and now also gives the pooled ones, so each figure is labelled with its sample (`meta2` l.180-184). |
| M17 | fixed | 02: the VRP is defined as physical minus risk-neutral, and Carr and Wu (2009) measure it as realised minus risk-neutral variance, so "strongly negative" is now consistent. |
| M18 | fixed | 03 H2 and H13: the DSR uses the trial count of the study's lineage (N = 424; N = 1,375 for the first intake batch) (`trendsr` l.70; `intake1` l.141). |
| M19 | fixed | Table IV note: the H-WS16-13 HO row is recorded as supports under the pre-27-November sign-only rule and would be inconclusive under D7a, which explains the label. |

## 3. OVERCLAIMS

| id | action | detail |
|---|---|---|
| O1 | fixed | 06 §6.1 adds: "Of these 155, 16 rest on holdout verdicts recorded before 27 November under the sign-only rule that would be inconclusive under the stricter rule, and 11 are null claims that the stricter rule cannot judge." Shorter versions were added to the abstract, Resumo and 01. Re-derived by crossing the 155 with `verdict_fix_diff_2026-11-27.md` Parts A/B: 56 have the latest HO row before the fix; 16 would become inconclusive (6 with p > 0.05, 9 with no statistic, plus H-C1 from Part A); 11 are null claims. **Note:** the remainder that stays supports is **29**, not the reviewer's 28 (16 + 11 + 28 = 55 ≠ 56). The paper does not use this number. |
| O2 | fixed | 08: no significant reversal in the marginal comparisons; the payer effect is flat with a slightly negative point estimate; a refit on the new claims flipped three of six signs (`meta2` l.28-34, l.100-110). |
| O3 | fixed | 06 and Table V: P2 is supported in sample and of the same sign on the four HO meetings (+0.30, t 0.70), too few for the HO test. Verdict cell: "Supports / same sign (n = 4)" (row 3607). |
| O4 | fixed | 06: claims are now per use. Forecast-based sizing, resizing and spike cuts reduce the Sharpe ratio; the normaliser gains IS but loses 0.36 HO; futures sizing is neutral; no use passes. The mechanism is labelled as an exploratory, unregistered check (9 % vs 2 %) (`volmon` §1-2). The primary test is now labelled as being on the 20-coin trend sleeve (see extra item X1). |
| O5 | fixed | 06: results priced with the initial model were optimistic, but real prints are cheaper than the calibrated quote model, and the surface-residual strategy failed because of its free hedge, not costs (`optw3` l.45; `svix` l.24-27). The claim that the calibration "explains" the earlier failures was removed. |
| O6 | fixed | 06 and 07: maker-then-taker policies move the book's Sharpe ratio by at most 0.02; skip policies lost up to 0.14 in the HO (`execv1c` l.12). |
| O7 | fixed | 06: the definition used an OI snapshot eight hours old; the contemporaneous DEF-N gives +0.059σ (p = .13) and is recommended for later work. "Now corrected" was removed (`casclong` l.46, l.60, l.186-193). |
| O8 | fixed | 06: the uncapped volatility null (p = .089) was added, with the 100-replication floor of .0099 (row 833: `garch_uncapped.p_mc` 0.0891). |
| O9 | fixed | Table VIII note: walk-forward gating applies only where the study defines a gate (metals, call spreads, long after cascades, financial-futures skewness), and the execution policy is walk-forward chosen. The funding gate, cascade control and option-expressed trend are fixed-rule comparisons. The month-end flow figure is ungated (+0.11 gated; `intake1` l.47, l.139). |
| O10 | fixed | 01: Glasserman and Lin "propose tests for this look-ahead bias"; Sarkar and Vafa "document it". |
| O11 | fixed | 02: He et al. find deviations that are larger than in traditional currency markets and diminish over time. |
| O12 | fixed | 02: the total fee matters; a change in the maker/taker split is largely offset in quoted spreads, leaving cum-fee costs unchanged. The next sentence now refers to the cryptocurrency perpetuals, where the maker fee is positive. |
| O13 | fixed | (i) 02 "we are not aware of a published account"; (ii) 02 the unsourced "known to be accurate" was dropped; (iii) 09 "a bias that a research agent shares with human researchers" was dropped; (iv) 09 "most of its hypotheses were drafted by the same agent"; (v) abstract and 09 "found in this programme". |
| O14 | fixed | Abstract and Resumo: carry, option premia, scheduled flows and market making do not survive observed costs; volatility overlays reduce the book's Sharpe ratio. |

## 4. UNVERIFIABLE

| id | action | detail |
|---|---|---|
| U1 | softened | 09: "the largest of which, a double count of 189 trend trials, is conservative" (`research/ledger/trials.yaml` I1). |
| U2 | softened | 04: "The house rules require ..."; adds that compliance was not audited model by model. |
| U3 | fixed (verified) | Checked against the registry and `casclong` l.19, l.71. H-CASCLONG-1 uses a matched random long on the same coin, close hour and volatility tercile, with day-clustered errors, so the statement holds for it. H-CASCADE-1 is a book-level test, so 03 H11 now says that the book-level control is tested as in H5. |
| U4 | softened | Statement, 03 and 09: "drafted most hypotheses under the author's direction (the registry does not record the proposer of each identifier)". |

## 5. ROUNDING

| loc | action | detail |
|---|---|---|
| Table VIII cascade | fixed | −0.020 / −0.004 (rows 3407/3408). Table V cascade row HO cell ΔSR −0.004, "Contradicts / inconclusive". |
| Table VIII OPTW3 HO | fixed | +0.077 (latest row 3628). |
| 05, 06 half-spreads | fixed | 2.0 (BTC) to 2.4 (ETH) times. |
| 06 DM 3.1 | kept | The reviewer marks it as fine (3.06 / 3.07). |
| 04 ν "fitted by maximum likelihood" | fixed (modified) | **Disagreement:** the reviewer describes the values as per-asset MLE floored at 3 and shrunk. The primary source (`ws04_2026-11-27.md` l.66-75) says they were fitted on **pooled** crypto standardised returns in sample, and `config/settings.yaml` l.116 carries those values. The text now says "fitted by maximum likelihood to the pooled in-sample standardised returns". |
| 01 Hou et al. "about two thirds" | kept | 65 %; the reviewer marks it as fine. |
| 08 AUC 0.71 | fixed | Adds "in sample for ex-ante volatility and 0.665 in a walk-forward" (`futtail` l.71, l.84). |
| 07 ES5 119.5 HO | fixed | "in the holdout to 18 December". |
| 07 18.9 of 55.6 | fixed | "of the 55.6-point sum of its annual returns over 2021 to 2026". |
| 09 "December 2027" | kept | The reviewer marks it as fine. |

## 6. STYLE

| item | action | detail |
|---|---|---|
| 02 "levy2026 show" | fixed | "shows". |
| "lowest fee tier" (Table II note; 09) | fixed | "entry-level (VIP0) fee tier" in both places. |
| App. A / Table V / Table VIII | fixed | `optw1_2026-12-24.md` added to the App. A H9 row. The H-OF6 row now shows "--" IS and its value in the HO column, labelled "holdout data only". INTAKE3 verdict: "0 discoveries; 4 contradict, 14 inconclusive" (checked: 18 IS rows, 4 contradicts, 14 inconclusive). FSKEW-FIN is flagged "(exploratory, unregistered)" in Table VIII. |

## 7. Extra corrections found while verifying

| id | detail |
|---|---|
| X1 | H-VOLMON-1's ΔSR (−0.235 / −0.305) is measured on the 20-coin spec A sleeve (0.69 → 0.46), not on Book v1c (`volmon` §1). 06 now labels the primary test "on the 20-coin trend sleeve", and the Table VIII note says that volatility-forecast sizing is measured on that sleeve. |
| X2 | Title page: version 1.1, 29 December 2026, "revised after an adversarial review". |
| X3 | Public-safety scan: the v1.0 PDF embedded the absolute local paths of the figure files (`/PTEX.FileName`). `main.tex` now sets `\pdfsuppressptexinfo=-1`, and the rebuilt PDF contains no local path. |

## 8. Tally

64 review item ids (W 14, M 19, O 14, U 4, rounding rows 10, style bullets 3):

- **fixed: 58**, of which 6 were fixed with modified text (W6, M8, M14, the ν rounding, U3 verified and clarified, O1 with its arithmetic note);
- **softened: 3** (U1, U2, U4);
- **kept: 3** (DM 3.1, Hou "two thirds", "December 2027", all marked fine by the reviewer).

Reviewer claims rejected or corrected, in whole or in part:

- W6's tail: M5 is +33 bp net, but insignificant.
- M8: the selection is over 322 streams, not 323.
- The ν provenance: pooled fit, not per-asset shrinkage.
- O1's arithmetic: the remainder is 29, not 28.
- M14's weekend detail: not verified, so not added.

Build: `latexmk -pdf` gives 0 LaTeX errors, 0 undefined references or citations, and 0 biber warnings, with 79 pages (77 in v1.0). The remaining overfull boxes, in the title page, Appendix A and the Reproduction appendix, are long `\texttt` paths and were present before. Pages with Tables III, V and VIII were rendered and checked.
