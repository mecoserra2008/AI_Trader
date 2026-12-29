# PAPER-CHECK: adversarial review of "What Survives Pre-Registration?" (v1.0, 28 December 2026)

Reviewed on 2026-12-29 at HEAD `82b4ef4`. This was a read-only review: no paper file was edited, no study was re-run and nothing in `data/` was written. The object is `thesis/chapters/*.tex` (plus the title page in `thesis/main.tex`). Each quantitative claim was checked against the **primary** source, not against `facts/`:

- the committed results file `git show a0115d0:research/hypotheses_results.jsonl` (row numbers below are 1-based lines of **that** file);
- the registry `git show a0115d0:research/hypotheses.yaml`;
- `research/reports/*.md`, `docs/BOOK_V1.md` and `data/research/bookv1/v1c_backtest.json`;
- `research/ledger/*`, recomputed with `ai_trader.research.ledger` on the files at `a0115d0`;
- the git history of the registry (166 commits), for the timing claims.

Citations were checked against the publishers' or arXiv abstract pages; no full text was downloaded and no paywall was bypassed. Two helper agents checked the chapter 6 and 7 rows on options, carry, volatility, flow, MM, intake and the candidates. I spot-checked several of their findings (H-OPTW3-7, H-CARRYX-14, H-EXECV1C-1, H-FUNDR-4/-9, TCAL), and all of those held.

## 0. Root cause of the count errors (read first)

`facts/facts.md` says it was compiled "at git HEAD `a0115d0`", but its counts and its `L<n>` line citations come from the **working-tree** copy of `research/hypotheses_results.jsonl`. That copy is not the committed file:

- At `a0115d0` and HEAD, the committed file has **3,863** rows.
- The working tree has 3,862. One committed row is missing: `H-XT-7`, `clean_holdout`, `inconclusive`, "data-blocked", ts 2026-12-27T18:47:13Z, committed in `c3565fa` as line 3793.
- About 240 other lines are reordered (`git diff --stat`: 240 insertions, 241 deletions). As a result, facts' `L<n>` numbers match the working tree and not the commit. For example, L2692 is H-TRENDSR-1 in the working tree but H-TRENDSR-1b at `a0115d0`.

`H-XT-7` has no other row, so at the cited commit the programme had **1,798** tested identifiers, not 1,797. Every count that depends on this is off by one, as listed in §2.1.

Separately from the paper, an append-only file has been **rewritten in the working tree** (a row deleted and lines reordered, uncommitted). This should be investigated and restored from HEAD by whoever owns that process. I did not touch it.

## 1. Summary counts

There are 293 claims in the inventory (§3: 294 rows, minus the Portuguese abstract, which repeats the English one and is counted once). Counts by class:

| class | n |
|---|---|
| CORRECT | 209 |
| ROUNDING | 7 |
| WRONG | 26 |
| MISATTRIBUTED | 26 |
| UNVERIFIABLE | 4 |
| OVERCLAIM (logic or citation the evidence does not support) | 18 |
| STYLE | 3 |

Classes are mutually exclusive: an item with a wrong number counts as WRONG even if the sentence also overclaims. §2.5 lists three more roundings that sit inside compound rows classed otherwise. The WRONG count includes the off-by-one counts of W1, repeated in 10 places.

The **numbers** are mostly right: the book metrics, de-biasing, odds, ledger, META/META2 and nearly every study statistic reproduce from the primary sources. The problems sit elsewhere:

- **(a)** off-by-one programme counts caused by the uncommitted results file;
- **(b)** about a dozen descriptions that attach a correct number to the wrong object (gate, universe, sample, grid, test);
- **(c)** verdict labels that differ from the recorded verdicts or from the paper's own verdict rule;
- **(d)** a handful of wrong numbers in prose (P(breach) at zero edge, a percentile, "two of four", "all five", "0.5-1.5 bp");
- **(e)** a set of overclaims, three of them about cited papers.

**Public-safety scan.**

- No secrets, keys, account ids, balances, hostnames or local paths appear in the chapters or on the title page. Dollar amounts are limited to the futures cost of USD 2.50 per contract.
- The title page carries the author's own name and repository handle, which this review's brief allows. Note, however, that `facts/facts.md` §8 lists "the user's full name" as must-not-appear. That is a conflict for the author to resolve; it is not an error in the paper.
- No third-party person is named. The XVB strategy author, flagged in facts §4.2 item 8, does not appear.

## 2. Non-CORRECT items, ranked by severity

Within each class, items are ordered by how much they change a reader's conclusion. "Replace" gives the exact text I recommend.

### 2.1 WRONG numbers

**W1. Programme counts at the cited snapshot (title page; abstract l.1; resumo l.1; 01 l.11, l.15; 03 l.11; 06 l.4, l.9, Table 6.1; 09 l.13; App. B last row).** The paper uses the working-tree file, not commit `a0115d0`. The correct values at `a0115d0` are:

- result rows **3,863** (not 3,862);
- tested **1,798** (not 1,797) and untested 213;
- identifiers with a verdict in at least one segment **1,652** (not 1,651);
- Table 6.1: row "None" × "Inconclusive" **98** (not 97), row total **165**, column total **1,017** (not 1,016), grand total **1,652**;
- ch. 9 "650 of the **1,652** identifiers";
- App. B: block `XT` Tested **6** with HO **0/0/6** (not 5 and 0/0/5), and the last row "All 239 blocks 2011 **1798**";
- ch. 3 l.90: ledger **13,268** trials, not 13,267. `n_trials("PROGRAM", 2026-12-28)` on the `a0115d0` files gives 13,268, with RV at 2,301. TREND at 2,028 is unchanged.

*Alternative:* restore the working-tree file from HEAD and keep the commit citation. Do **not** keep the current numbers with the `a0115d0` citation. Facts' `L<n>` citations should also be regenerated against the committed file.
*Source:* `git show a0115d0:research/hypotheses_results.jsonl` (H-XT-7 at line 3793; commit `c3565fa`); the ledger recomputed with `root=` a copy of the `a0115d0` files.

**W2. 08 l.34: "has a probability of being breached of at most 0.0016 even at zero edge".** At zero edge, P(K2 / drawdown limit fires) for Fc is **0.011** in both studies. The value 0.0016 is under the de-biased *predictive* distribution, and 0.0013 is FcP at zero edge.
*Replace:* "has a probability of being breached of about 0.011 at zero edge and 0.0016 under the de-biased predictive distribution".
*Source:* `v11u_2026-12-27.md` §5 table (zero: "0.011 / 0.0013"; PREDICTIVE: "0.0016 / 0.0003"); `v1ch_2026-12-27.md` §6 (zero: P(K2) 0.011).

**W3. 08 l.16 and the Figure 8.2 note: "The official list lies at the seventy-third percentile of 500 bootstrap universes" / "at the level of the futures cluster alone ... the 73rd percentile".** The correct value is the **74th** percentile. The 70th percentile at book level is correct.
*Replace:* "seventy-fourth" / "74th".
*Source:* `v11u_2026-12-27.md` §3 ("bootstrap of markets, official size | 0.51 | 0.10 | 74th"; BOOT row "74th / 63rd").

**W4. 06 l.86: "The five primaries of the third options study ... are all inconclusive".** H-OPTW3-7 (expiry pinning) is recorded as **contradicts / contradicts** (rows 3440/3441, with no later correction row). The report calls it uninterpretable because the Thursday control has a look-ahead.
*Replace:* "Four of the five primaries of the third options study, on skew, option-expressed trend, tail hedging and covered income, are inconclusive; the fifth, expiry pinning, is recorded as contradicted under the registered rule but is uninterpretable because its control has a look-ahead."
*Source:* rows 3440/3441; `optw3_2026-12-27.md` l.62.

**W5. 06 l.143: "In two of its four families the named payer was measured and found to act in the opposite direction".** The correct count is **one**.
*Replace:* "In one of its four families the named payer was measured and positioned opposite to the published claim; in another the payer moved prices but was not paid back; in the other two no payer was visible."
*Source:* `intake3_2026-12-27.md` l.27; H-IN3-09 IS contradicts (Spearman −0.20, t −5.84).

**W6. 06 l.131: "every gross effect lies between 0.5 and 1.5 basis points".** This is true only of the funding-settlement cells. The M4, M5 and M6 cells are +12.1, +48.1 and −7.8 bp gross.
*Replace:* "the funding-settlement effects lie between 0.5 and 1.5 basis points gross against a round-trip cost of about 15 basis points, and the expiry and month-end trades do not pay net either."
*Source:* `strange1_2026-12-27.md` l.21, l.115-125.

**W7. Table 6.3 row H12 (H-EXECV1C-1): "Supports / inconclusive".** The recorded verdicts are **inconclusive / inconclusive** (rows 3794/3795: `segment_reading` "supports" IS, `overall` "inconclusive"). The registered success rule also needs the HO test.
*Replace (verdict cell):* "Inconclusive / inconclusive (IS condition met)".
*Source:* rows 3794/3795; `execv1c_2026-12-27.md` l.18.

**W8. 06 l.143: "each with a stated economic payer and a prior of at most 0.05 after the first batch".** INTAKE2 priors are 0.10-0.40, and INTAKE2 included candidates without a named payer (VAA, Carver tilt, calendar). Only INTAKE3 has priors ≤ 0.05 (0.02-0.05).
*Replace:* "Three batches of published strategies were tested; the third was restricted to strategies with a named, measurable payer and priors of at most 0.05."
*Source:* registry H-IN2-*, H-IN3-*; `intake2_2026-12-24.md` l.45-76.

**W9. 04 l.11, 05 l.26, 06 l.86: "order-book days purchased as free samples" / "a calibration on purchased order-book samples".** The calibration used **free first-of-month Deribit quote snapshots** from Tardis.dev. Nothing was purchased, and paid order-book data is noted as an open user decision.
*Replace (05/06):* "a calibration on free first-of-month Deribit quote snapshots from a commercial vendor found quoted half-spreads 2.0 (BTC) to 2.4 (ETH) times those of the initial cost model".
*Replace (04):* "A small number of free first-of-month quote snapshots from a commercial vendor were used only to calibrate ...".
*Source:* `tardis_calibration_2026-12-24.md` title, l.1, l.31, l.54, l.170.

**W10. 06 l.74: "Two descriptive studies measured the payment directly."** The paragraph draws on **three** studies, FUNDR, PAYSCAN and XFUND. FUNDR is a hypothesis study, not a descriptive one.
*Replace:* "Three further studies measured the payment directly."
*Source:* `fundr_2026-12-27.md`, `payscan_2026-12-27.md`, `xfund_2026-12-27.md`.

**W11. 03 l.16: "From mid-December onwards each registration was committed to version control on its own, before any statistic".** The registry history shows that 96 identifiers whose first result falls on 15-19 December have that result **before** the first commit containing them. From 20 December the count is 0. The sentence also contradicts l.20 ("only from about 20 December").
*Replace:* "From about 20 December onwards ...".
*Source:* first-commit time per id over the 166 registry commits up to `a0115d0`, against the first result ts. 653 ids in total have a result before their registry commit (the paper's 653 is correct).

**W12. 03 l.16: "All 2,011 identifiers carry a title, statement, test, success rule, prior and family".** Two identifiers have `prior: null`: H-HFFX-5 and H-VOLX-3.
*Replace:* "All 2,011 identifiers carry a title, statement, test, success rule and family, 2,009 a prior and 2,008 a rationale".
*Source:* registry at `a0115d0`.

**W13. 01 l.11: "the clean holdout from that date to the end of December 2026".** The holdout ends at each study's data edge, typically **17-22 December** (ch. 3 l.25, and 22 December for the book). This is inconsistent with ch. 3.
*Replace:* "... from that date to each study's data edge, typically between 17 and 22 December 2026."
*Source:* ch. 3 l.25; `v1c_backtest.json` (HO end 2026-12-22).

**W14. Statement l.5: "Every number reported is traceable to the public repository ... to a row of the results file".** As of v1.0 this is not true for the counts listed in W1, because they come from an uncommitted file. The statement becomes true once W1 is fixed.
*Source:* §0.

### 2.2 MISATTRIBUTED (right number, wrong object, segment, test or label)

**M1. 07 l.72 and Table 7.2 row 1: the FUNDR gate.** The text merges two different gates and describes the first wrongly:

- The +0.039 / +0.066 is **H-FUNDR-9 (gate G1)**. G1 delays an entry on the side paying extreme funding: longs are blocked at a 90-day funding percentile ≥ 0.90, shorts at ≤ 0.10. It is not "short entries while funding is negative".
- The +0.057 / +0.044 with the right sign on 14 of 19 coins is **H-FUNDR-4**. That is the desk's sign guard (skip shorts while the latest funding rate is negative), tested on the **L20 spec A sleeve**, not on v1c or "the trading desk's shorts". The 14/19 is the HO figure; IS is 13/20.

*Replace:* "A gate that delays cryptocurrency trend entries on the side that pays top- or bottom-decile funding raises the book's Sharpe ratio by 0.039 in sample and 0.066 in the holdout. A separate rule, the desk's guard that skips shorts while the latest funding rate is negative, raises the Sharpe ratio of the 20-coin trend sleeve by 0.057 in sample and 0.044 in the holdout, with the right sign on 14 of 19 coins in the holdout."
*Table row:* "Delay of entries on the crowded funding side (G1)".
*Source:* `fundr_2026-12-27.md` l.58, l.97; rows 3330/3331 (FUNDR-4) and 3344/3345 (FUNDR-9); registry titles.

**M2. 07 l.72: "It is followed in a weekly forward review of the desk's guard."** The weekly review covers H-DESK-FG1, which is the **sign guard** (H-FUNDR-4), not G1. No forward read is registered for G1. The crowded-side effect is on the forward read H-TR-27.
*Replace:* "No forward read was registered for this gate; the desk's short-side guard is reviewed weekly, and the crowded-side effect is on a separate forward read."
*Source:* `fundr_2026-12-27.md` l.73-81.

**M3. 08 l.11: "Among 500 random point-in-time six-coin sets the official six sit at the eighty-seventh percentile at the level of the book and at the ninety-eighth percentile at the level of the cryptocurrency cluster alone."** The 87th percentile is from V1CH's 500 sets at book level. The 98th is from **TRENDX**, from **200** sets on the **daily sleeve**, in a different study and engine.
*Replace:* "Among 500 random point-in-time six-coin sets the official six sit at the eighty-seventh percentile at the level of the book; an earlier study placed them at the ninety-eighth percentile of 200 random sets at the level of the daily cryptocurrency sleeve."
*Source:* `v1ch_2026-12-27.md` §3 l.100-108; `trendx_2026-12-27.md` l.21.

**M4. 03 l.47 (H3) and 06 l.67: the breadth test.** "Extending ... to the full point-in-time universe of listed perpetual futures" and "applying the cryptocurrency trend rule to the full point-in-time universe of 614 perpetual futures yields 0.26, against 0.65 for the liquid core" both misdescribe the test:

- The broad sleeve trades the 614-contract panel **only while a contract's 30-day median turnover is ≥ USD 20m**: 32 eligible coins at the IS median and 221 ever eligible.
- The comparator is the **six Book v1c coins**, not a "liquid core".
- The rule is **daily** spec A.

*Replace (06):* "applying a daily version of the cryptocurrency trend rule to every perpetual future whose 30-day median turnover exceeds USD 20 million, drawn point in time from a panel of 614 contracts including delisted ones, yields a Sharpe ratio of 0.26, against 0.65 for the six coins of the book".
*Source:* `trendx_2026-12-27.md` l.16-17, l.84; registry H-TRENDX-1.

**M5. Table 6.4 (H3 "Contradicted") and 06 l.67 ("contradicted in sample").** The IS row contradicts and the HO row is inconclusive. The **hypothesis-level verdict is inconclusive**.
*Replace (Table 6.4):* "Contradicted in sample; inconclusive overall".
*Source:* `trendx_2026-12-27.md` l.84; rows for H-TRENDX-1.

**M6. 06 l.67: "Only five of 69 additional coins pass individually."** The 69 are all eligible coins with at least 10 IS trades, not "additional" coins, and the pass threshold is p < 0.15. Seven per cent pass, below the 15 % expected by chance.
*Replace:* "Only five of the 69 eligible coins with at least ten in-sample trades pass p < 0.15 individually, fewer than expected by chance."
*Source:* `trendx` l.25.

**M7. 03 l.57 (H6), App. A H6 row, and 06 l.72 / Table 6.3: carry.**

- **(a)** H-CARRY-1 was registered against **zero** ("mean daily net return on capital > 0"), not against the bill rate. The comparison with the bill is ex post. The registered above-cash test is H-CARRYX-14.
  *Add to 03:* "H-CARRY-1 was registered against zero; the comparison with the bill rate is ex post, and the registered above-cash tests are H-CARRYX-14 and the after-cash screens of XFUND and PAYSCAN."
- **(b)** "collects perpetual funding when a forecast of funding exceeds zero" is wrong. Entry requires the HAR forecast to **cover the round-trip cost over a seven-day hold**; "zero" is the exit rule.
  *Replace:* "that enters only when a forecast of funding covers the round-trip cost over a seven-day hold and exits when the forecast turns non-positive".
- **(c)** The basis verdict cell "Not above cash" should read "**Supports / contradicts**" (H-CARRYX-14 rows 3259/3264: +2.78 % over cash, p .015; HO −1.03 %).
- **(d)** The perpetual-only cells are "per unit gross", and their verdicts are IS contradicts / inconclusive and HO contradicts (rows 3245/3246).

*Source:* registry CARRY block; `carry_2026-12-08.md` l.21, l.38; `carryx_2026-12-26.md` l.66, l.415-446.

**M8. 03 l.51 (H4) and 07 l.67: the H4 decision.** The text says H4 "is decided instead by ... an honest walk-forward book (H-BOOKX-1b)". However, H-BOOKX-1b is a **POST-HOC** id: an addendum after H-BOOKX-1's result, with the universe minus the perfect-hedge carry stream. Its book selects among **323 streams** under the 3a rule. It does not test H4's equal-risk book of the two trend sleeves. Its registration also states DSR N = 144, while the report uses 216.
*Replace (03):* "... It is bounded below by the honest walk-forward book of the screening block (H-BOOKX-1b, registered post hoc), in which the streams themselves are selected inside the walk-forward from 323 candidates, and is decided by a frozen forward evaluation ...".
*Source:* registry H-BOOKX-1b (title "POST-HOC", test "book DSR N = 144"); `bookx_2026-12-22.md` l.146.

**M9. Table 7.2 row "Maker entries with chase after 15 min −0.004 [−0.020, +0.009] / +0.019".** These numbers belong to the fixed policy CHASE_15 vs TAKER, which applies the maker-then-chase rule to **entries and signal exits** and is not walk-forward. The registered §3a test is H-EXECV1C-B: −0.013 [−0.043, +0.018] IS and −0.040 [−0.115, +0.019] HO, inconclusive.
*Replace:* "Walk-forward-chosen execution policy (H-EXECV1C-B) | −0.013 [−0.043, +0.018] | −0.040 [−0.115, +0.019] | Inconclusive".
*Source:* rows 3802/3803; `execv1c_2026-12-27.md` l.154, l.169.

**M10. Table 6.3 verdict labels.** Three cells differ from the recorded verdicts:

- H-MKOUT-1 "Null supported" should be "**Supports / supports** (the registered claim is the loss; upper bound)" (rows 3310/3311).
- H-VOLMON-1 "Contradicts" should be "**Contradicts / inconclusive**".
- H-OPTW1-1 HO "--" and verdict "Inconclusive" should be HO "B1 −1.23 %/wk; other cells ≤ 3 trades" and verdict "**Inconclusive / inconclusive**" (rows 2887/2888).

*Source:* rows cited; `volmon_2026-12-27.md` §1; `optw1_2026-12-24.md` l.88.

**M11. 06 l.79: "reduces the quasi-likelihood loss of the volatility forecast in live use by 35 to 44 %".** This is a **holdout** comparison against the live estimator, not live performance. The figures are 35 % at 1 h and 44 % at 4 h.
*Replace:* "reduces the quasi-likelihood loss relative to the live volatility estimator by 35 % at one hour and 44 % at four hours in the holdout".
*Source:* `synthesis_2026-11-27.md` l.14-15.

**M12. 06 l.79: "significant in all 230 cells of a grid of assets and horizons".** The grid is **bar sizes × volatility regimes**.
*Replace:* "in all 230 in-sample cells of a grid of bar sizes and volatility regimes (191 of 192 in the holdout)".
*Source:* `acfr_2026-12-22.md` l.24, l.148; rows 2711/2712.

**M13. 06 l.143: "The second batch, a family of calendar effects, produces no discovery among 42 cells."** Batch 2 had six candidates: pre-holiday, GTT, VAA, Carver tilt, QH and CAL. The 42 cells are the CAL family only (H-IN2-16).
*Replace:* "In the second batch of six candidates, including a 42-cell calendar family, nothing earns a place in the book, and the calendar family produces no discovery (smallest q = .376)."
*Source:* `intake2_2026-12-24.md` l.45-76; row 3015.

**M14. 06 l.138 and Table 6.3 row SPREADMM: market making.**

- "loses to adverse selection and the maker fee in every family tested": weekend quoting ran at a **0 bp** maker fee (TradFi perps), so its loss is adverse selection alone.
- −339 bp/day is the **taker-taker** leg of a pair-spread trade held about 4 days. The maker variants lose 8-20 bp/day.

*Replace:* "Passive quoting in perpetual futures loses to adverse selection in every family tested, even at a zero maker fee; weekend quoting loses a few cents per symbol and weekend in most variants (one side-restricted variant remains on a forward test), and a pair-spread trade loses 8 to 20 basis points a day with maker legs and 339 taker-taker."
*Table row:* "Perpetual pair-spread trade (SPREADMM) | −339 bp/day taker, −8 to −20 maker".
*Source:* `spreadmm_2026-12-08.md` l.14-20, l.196; wkmm reports.

**M15. Abstract l.1, resumo, 01 l.4, 09 l.9 and l.27: "Sharpe ratio of 1.40 ... lowers the expected value to about 0.98".** The 0.98 is the de-biased value of the forward-producible book's **1.38** (2022-2026H1). Restated for the 1.40 book, the de-biased value is **1.00**.
*Replace (abstract):* "... has a backtested Sharpe ratio of 1.40, but correcting for the selection of its coins and markets lowers the expected value to about 1.0 (0.98 for its forward-producible version) ...". The same change applies in the other places.
*Source:* `v11u_2026-12-27.md` l.207 ("the 1.40 de-biased is 1.00"); `v1ch` l.140.

**M16. 01 l.15: "Survival is about 4.7 % for claims about direction against 16.5 % ... and 15.1 % ..."** These are pooled rates over **all 1,168** claims, META plus META2. The preceding sentence and ch. 8 l.66 use META's 988 claims (5.1 / 18.5 / 15.0 %), so the same quantities appear with different values and no label.
*Replace:* "Across all 1,168 coded claims, survival is 4.7 % for claims about direction against 16.5 % ...".
*Source:* `meta2_2026-12-27.md` §3 table (S_all column).

**M17. 02 l.23: Carr and Wu (2009).** The text defines the VRP as "the difference between the risk-neutral and the physical expectation" and then says Carr and Wu "find it strongly negative". Under the paper's definition the premium is *positive*. Carr and Wu define it as realised minus implied (risk-neutral), which is negative.
*Replace:* "... measure it, as realised minus risk-neutral variance, with synthetic variance swaps and find it strongly negative for equity indices".
*Source:* Carr & Wu (2009), RFS 22(3).

**M18. 03 l.45 (H2) and l.79 (H13): "deflated Sharpe ratio computed with the number of trials in the trend family" / "in the external family".** The reported DSRs use study-chain counts: N 424 for TRENDSR and N 1,375 for INTAKE1. The ledger family counts are TREND 2,028 and EXTERNAL 866, and the paper itself notes (ch. 5) that pre-27-December DSRs use study counts. N 424 is also I1's known double count.
*Replace:* "... with the trial count of the study's lineage (N = 424; N = 1,375)".
*Source:* `trials.yaml` lineages and I1; `trendsr` l.70.

**M19. 06 l.9, l.67 and Table 6.2 note: ROUNDING-level object issue for H1 "Supported in sample".** The programme's own label for zoo_ew is FRAGILE (G6), and H-WS16-13 (HO) was recorded as *supports* under the sign-only rule. Under the D7a rule it would be inconclusive (`verdict_fix_diff_2026-11-27.md` l.74). The paper's wording ("Fragile; holdout uninformative") is fair. The registry row should be cited alongside it so readers who check row 835 are not confused.

### 2.3 OVERCLAIMS (logic or citations the evidence does not support)

**O1. Abstract, 01 l.15, 06 l.9: "155 supported in both segments".** Of the 155, 56 have their HO verdict from rows recorded on or before 27 November, under the **sign-only** rule. The verdict-fix dry run shows:

- **16** of the 155 would become inconclusive (6 with p > 0.05, 9 with no recorded statistic, 1 with p .102);
- 11 are null claims that the D7a test cannot judge;
- 28 stay supports.

The headline count is reported without this caveat (ch. 3 and ch. 9 mention the rule change only generally).
*Add after the first use in ch. 6:* "Of these 155, 16 rest on holdout verdicts recorded before 27 November under the sign-only rule that would be inconclusive under the stricter rule, and 11 are null claims that rule cannot judge."
*Source:* `verdict_fix_diff_2026-11-27.md` Parts A/B, crossed with the latest rows.

**O2. 08 l.70: "No predictor reversed its sign".** Two parts of META2 contradict this:

- In the marginal comparisons, *payer* has a reversed point estimate (4.8 % vs 6.0 %, classed FLAT), and *external* is untestable.
- Refitting the model on the new claims, "only 3 of the 6 H-META-9 signs agree": payer, high turnover and breadth flip.

*Replace:* "No predictor reversed its sign significantly in the marginal comparisons (the named-payer effect was flat, with a slightly negative point estimate), although a refit of the model on the new claims flipped three of six signs."
*Source:* `meta2_2026-12-27.md` l.28-34 and l.100-110.

**O3. 06 l.131 and Table 6.3 row P2: "The one effect that is supported in both segments, the drift ...".** The HO row (3607) is recorded *supports* with **n = 4**, t 0.70, p .24. Under the paper's own verdict rule (§3.5: fewer than eight HO observations means inconclusive, and supports needs a one-sided test at 5 %), this is inconclusive. The report treats the HO as a sign check only.
*Replace:* "... supported in sample ($t = 2.4$) and of the same sign on the four holdout meetings ($+0.30$, $t = 0.70$), ...". Table verdict: "Supports / same sign (n = 4)".
*Source:* row 3607; `o6fomc_2026-12-27.md` l.79.

**O4. 06 l.81: "Sizing, resizing, cutting positions after volatility spikes and normalising the book by forecast ... all reduce the book's Sharpe ratio".** This is not true of every use:

- the forecast normaliser (H-VOLMON-5) is +0.063 IS and −0.362 HO;
- the θ 2.0 spike overlay is +0.001 / −0.010;
- futures HAR sizing is −0.006 IS and +0.057 HO;
- H-VOLMON-9 is +0.015 / +0.008.

Also, "the mechanism is visible in the data" rests on an **exploratory, unregistered** check.
*Replace:* "In the cryptocurrency cluster, forecast-based sizing, resizing and spike cuts reduce the Sharpe ratio; the forecast normaliser gains in sample but loses 0.36 in the holdout, and futures sizing is neutral. No use passes. An exploratory, unregistered check suggests the mechanism: forecast volatility rose 9 % during the top fifth of trades against 2 % for the rest."
*Source:* `volmon_2026-12-27.md` §1 and summary item 2.

**O5. 06 l.86: "... which explains why several earlier results that looked profitable at modelled costs fail on real prints".** Real prints turned out 35-45 % **cheaper** than the calibrated quote model. The surface-residual strategy failed because of the missing hedge, not costs ("Execution cost is not what kills it").
*Replace:* "... so results priced with the initial cost model were optimistic; on real prints costs are lower than the calibrated quote model, and the surface-residual strategy failed because of its implicit free hedge rather than costs."
*Source:* `optw3` l.58-60; `svix` l.26.

**O6. 06 l.138 and 07 l.100: "execution moves the book's Sharpe ratio by at most 0.02" / "at most two hundredths in either direction".** This holds for the maker-then-taker policies only. Maker-or-skip policies lost up to 0.14 in the HO (SKIP_5 −0.140), and the registered walk-forward policy lost 0.040 in the HO.
*Replace:* "maker-then-taker policies move the book's Sharpe ratio by at most 0.02; maker-or-skip policies lost up to 0.14 in the holdout".
*Source:* `execv1c` l.12.

**O7. 06 l.136: "... relied on open interest with a lag of four to eight hours, which is now corrected".** It is not corrected in code: `cascade/data.py` is unchanged. The study only added a contemporaneous definition, DEF-N (+0.059σ, p .13).
*Replace:* "... relied on an open-interest snapshot eight hours old, so the flagged drop preceded the move by four to eight hours; a contemporaneous definition gives $+0.059\sigma$ ($p = .13$) and is recommended for later work."
*Source:* `casclong_2026-12-27.md` l.46, l.186-193.

**O8. 06 l.44: "Two further tests support the existence of the premium".** Row 833 records **three** drift-free nulls. The uncapped volatility-model null gives p = **.089**, which is not significant, and it is omitted. Each null has only 100 replications, so .0099 is the smallest attainable p.
*Replace:* "... against a capped volatility model without drift the $p$-value is .0198, and against an uncapped one .089 (100 replications each, so .0099 is the smallest attainable value)."
*Source:* row 833 (`garch_uncapped.p_mc` 0.0891).

**O9. Table 7.2 note: "with its inclusion decided inside a walk-forward".** This is not true for:

- CASCADE (a fixed overlay);
- FUNDR-9 (a fixed G1 re-walk);
- OPTW3-8 (a substitution, not an addition);
- the CHASE_15 row.

The MEF +0.13 is ungated; gated, it is +0.11.
*Replace:* "... walk-forward gated where the study defines a gate (metals, SQZH, CASCLONG, FSKEW-FIN); overlays and substitutions are fixed-rule comparisons; the month-end flow figure is ungated (+0.11 gated)."
*Source:* candidate reports; row 2983 note.

**O10. 01 l.9 (glasserman2024 "document this look-ahead bias").** Their abstract finds the opposite: "In-sample ... the anonymized headlines outperform, indicating that the distraction effect has a greater impact than look-ahead bias." The ch. 2 wording ("can be contaminated ... propose tests") is fine.
*Replace (01):* "\textcite{glasserman2024} propose tests for this look-ahead bias, and \textcite{sarkar2024} document it in pretrained language models, ...".
*Source:* arXiv 2309.17322 abstract.

**O11. 02 l.18 (he2022perp "large and persistent deviations").** Their abstract says the deviations are "larger than in traditional currency markets, comove across currencies, and **diminish over time**".
*Replace:* "... document deviations from them that are larger than in currency markets and diminish over time."
*Source:* arXiv 2212.06888 abstract.

**O12. 02 l.29 (malinova2015, colliard2012: "the total fee and its split ... affect both quoted spreads and the profitability of liquidity provision").** Malinova and Park find that posted quotes adjust to the fee split but liquidity demanders' costs are "unaffected once fees are taken into account". The split is largely neutral cum-fee.
*Replace:* "... show that the total fee matters for liquidity and market quality, while a change in its split between makers and takers is largely offset in quoted spreads, leaving cum-fee trading costs unchanged."
*Source:* Malinova & Park (2015) abstract (RePEc); Colliard & Foucault (2012) abstract (RePEc).

**O13. Smaller overclaims.**

- 02 l.48 "there is no published account of a pre-registered trading research programme ...": an unverifiable negative. *Replace:* "we are not aware of a published account ...".
- 02 l.50 "volatility forecasts, which are known to be accurate": unsourced. *Replace:* "which are known to be informative \parencite{...}", or drop the clause.
- 09 l.11 "a bias that a research agent shares with human researchers": no evidence in the study. Drop it, or write "a bias also reported for human forecasters" with a citation.
- 09 l.32 "almost all of its hypotheses were generated in the same way": inconsistent with ch. 8, where 31 % of META claims have academic, external or practitioner sources. *Replace:* "most of its hypotheses were proposed by the same agent".
- Abstract and ch. 9 "the only tradeable directional effect": add "in this programme".

**O14. Abstract l.1: "carry, option premia, scheduled flows, volatility overlays and market making all fail once observed costs are applied".** Volatility overlays fail before costs: they cut the winning trades. The event premium fails on pricing (t 0.83), not only on costs.
*Replace:* "carry, option premia, scheduled flows and market making do not survive observed costs, and volatility overlays reduce the book's Sharpe ratio".

### 2.4 UNVERIFIABLE

- **U1. 09 l.18: "fifteen inconsistencies were documented, most of them conservative".** `trials.yaml` states a direction only for I1 (conservative) and I14 (conservative Ns); the other 13 are undirected. *Replace:* "fifteen inconsistencies were documented, the largest of which, a double count of 189 trend trials, is conservative".
- **U2. 04 l.52: "Every feature that enters a model is tested for a unit root ... and for stationarity".** This is a house rule (`ARCHITECTURE.md` §1). Compliance was not audited for every model. *Replace:* "The house rules require every feature that enters a model to be tested ...".
- **U3. 03 l.73 (H11 test details: matched random entry at the same hour and volatility tercile, SEs clustered by event day).** This was not traced to the H-CASCADE-1 / H-CASCLONG-1 registrations in this pass. Check the registry text before publication.
- **U4. Statement l.3: "The agent proposed most hypotheses".** The registry carries no proposer field. META's source coding (internal 677 of 988) supports "most" but does not separate agent from author.

### 2.5 ROUNDING

| loc | text | primary value | note |
|---|---|---|---|
| Table 7.2 | cascade ΔSR −0.021, HO "--" | −0.0204 IS; HO −0.0037 (rows 3407/3408) | write −0.020 / −0.004 |
| Table 7.2 | OPTW3 HO +0.078 | +0.0774 (latest row 3628, after the correction); +0.0786 in row 3455 | write +0.077 |
| 05 l.26, 06 l.86 | half-spreads "about twice" | 2.0× BTC, 2.4× ETH | give both |
| 06 l.74 | DM 3.1 | 3.06 / 3.07 | fine |
| 04 l.52 | ν 3.8/3.5/3.6 "fitted by maximum likelihood" | config 3.80/3.53/3.57 (per-asset MLE floored at 3 and shrunk) | add "shrunk" |
| 01 l.7 | Hou et al. "about two thirds" | 65 % | fine |
| 08 l.29 | AUC 0.71 | 0.706 is the fixed-direction IS AUC of ex-ante volatility; the walk-forward OOS AUC is 0.665 | add the walk-forward value |
| 07 l.36 | ES5 119.5 bp HO | HO window to 2026-12-18 (METALS/SQZH), not 12-22 as in the table note | state the window |
| 07 l.62 | "18.9 percentage points of its 55.6 points of cumulative return" | sum of yearly returns 2021..2026-12-22 (includes the HO) | say "sum of annual returns, 2021-2026" |
| 09 l.32 | re-reads "in December 2027" | read on or after 2027-12-31 | fine |

### 2.6 STYLE

- 02 l.43: "\textcite{levy2026} show": Levy is a single author, so write "shows".
- Table 5.1 note: "the lowest fee tier of the exchange" is ambiguous, because VIP0 is the highest-fee entry tier. Write "the entry-level (VIP0) fee tier". Ch. 9 l.22 has the same wording.
- Appendix A H9 row: `optw1_2026-12-24.md` is missing from the report list. Table 6.3 H-OF6 spans both columns, but it is HO/forward data only (from 2026-11-11). The INTAKE3 verdict "Not supported" is a non-standard label; write "0 discoveries; 4 contradict, 14 inconclusive". FSKEW-FIN in Table 7.2 should be flagged as exploratory and unregistered (`intake3` l.85).

## 3. Claim inventory (every quantitative claim)

Classes: C = correct, R = rounding, W = wrong, M = misattributed, U = unverifiable, O = overclaim, S = style. Item references point to §2. Sources abbreviated: `res` = committed results row; reports by stem.

| # | loc | claim | value | class | source / item |
|---|---|---|---|---|---|
| 1 | abs l.1 | model training cutoff | June 2026 | C | settings.yaml `llm.model`, `knowledge_cutoff` |
| 2 | abs | split date | 1 Jul 2026 | C | settings.yaml |
| 3 | abs | period | Nov-Dec 2026 | C | res first/last ts |
| 4 | abs | registered | 2,011 | C | registry |
| 5 | abs | tested | 1,797 | W | W1 (1,798) |
| 6 | abs | supported in both | 155 | O | O1 |
| 7 | abs | strict survival, part 1 | 10.5 % | C | meta §2 |
| 8 | abs | strict survival, part 2 | 5.6 % | C | meta2 l.47 |
| 9 | abs | direction survival | ~5 % | C | meta l.101 |
| 10 | abs | vol / RV survival | 15-20 % | C | meta l.102-103 |
| 11 | abs | all fail once costs applied | – | O | O14 |
| 12 | abs | trend only tradeable directional effect | – | O | O13 |
| 13 | abs | book Sharpe | 1.40 | C | v1c_backtest.json 1.3958 |
| 14 | abs | de-biased | ~0.98 | M | M15 |
| 15 | abs | forward due | June 2027 | C | registry H-BOOKV1-Fc |
| 16 | abs | P(success) | 0.37 | C | v11u l.82 |
| 17 | resumo | same as #4-#16 | – | – | same classes as #4-#16 (counted once) |
| 18 | stmt l.3 | Claude Opus 5.5 pinned | – | C | settings.yaml |
| 19 | stmt l.3 | agent proposed most hypotheses | – | U | U4 |
| 20 | stmt l.5 | every number traceable to the repo | – | W | W14 |
| 21 | title | results rows | 3,862 | W | W1 (3,863) |
| 22 | title | registry ids | 2,011 | C | registry |
| 23 | title | snapshot commit | a0115d0 | C | (but see §0) |
| 24 | 01 l.4 | 2,011 | – | C | registry |
| 25 | 01 l.4 | loses roughly a third | 0.29 share | C | v11u l.70 |
| 26 | 01 l.7 | Harvey et al. >300 factors, t≈3 | – | C | RFS 29(1) abstract |
| 27 | 01 l.7 | McLean-Pontiff 26 % / 58 % | – | C | JF 71(1) abstract |
| 28 | 01 l.7 | Hou et al. ~2/3 of 452 | 65 % | R | abstract |
| 29 | 01 l.7 | Bailey et al. pseudo-math | – | C | Notices AMS |
| 30 | 01 l.9 | Glasserman-Lin document the bias | – | O | O10 |
| 31 | 01 l.9 | Sarkar-Vafa, Levy, He et al., Lopez-Lira-Tang | – | C | abstracts |
| 32 | 01 l.11 | holdout to end of December | – | W | W13 |
| 33 | 01 l.11 | 2,011 / 1,797 / 3,862 | – | W | W1 |
| 34 | 01 l.15 | 1,797 tested; 155 | – | W | W1 (1,798) |
| 35 | 01 l.15 | 988 claims, 10.5 % | – | C | meta l.36, l.47 |
| 36 | 01 l.15 | 5.6 % of 180 | – | C | meta2 l.17, l.47 |
| 37 | 01 l.15 | 4.7 / 16.5 / 15.1 % | – | M | M16 |
| 38 | 01 l.15 | v1c 1.40 IS / 1.43 HO | – | C | v1c_backtest.json |
| 39 | 01 l.15 | 0.98, 80 % 0.44-1.55 | – | C | v11u l.69 |
| 40 | 01 l.15 | forward 26 Jun 2027 | – | C | registry |
| 41 | 01 l.15 | P(success) 0.37 | – | C | v11u |
| 42 | 02 l.9 | MOP: 58 instruments, 12-month, partial reversal | – | C | JFE abstract |
| 43 | 02 l.9 | HOP: 1880, 67 markets, every decade | – | C | JPM abstract |
| 44 | 02 l.11 | Levine-Pedersen; Baltas-Kosowski ×2 | – | C | abstracts |
| 45 | 02 l.16 | Liu-Tsyvinski; LTW 3-factor | – | C | abstracts |
| 46 | 02 l.18 | He et al. "large and persistent" | – | O | O11 |
| 47 | 02 l.18 | KMPV carry; SST crypto carry; CRSZ | – | C | abstracts |
| 48 | 02 l.23 | Carr-Wu sign | – | M | M17 |
| 49 | 02 l.23 | Bollen-Whaley; Ni et al. | – | C | abstracts |
| 50 | 02 l.25 | Lucca-Moench 24 h; FFFM skewness | – | C | abstracts |
| 51 | 02 l.27 | Moreira-Muir; Cederburg et al. | – | C | abstracts |
| 52 | 02 l.29 | fee split affects profitability | – | O | O12 |
| 53 | 02 l.29 | maker fee positive at small tier | 2.0 bp | C | config/fees.yaml (crypto) |
| 54 | 02 l.34-36 | White, Hansen, RW, Holm, BH, HL, BLdP, PBO, Lo, LW, NW, Andrews, PR, DM, DF, KPSS | – | C | abstracts / standard |
| 55 | 02 l.38 | Nosek, Arnott et al., LdP CPCV | – | C | abstracts |
| 56 | 02 l.43 | Lopez-Lira post-cutoff evaluation | – | C | JFE abstract |
| 57 | 02 l.43 | "levy2026 show" | – | S | §2.6 |
| 58 | 02 l.48 | no published account | – | O | O13 |
| 59 | 02 l.50 | vol forecasts known to be accurate | – | O | O13 |
| 60 | 03 l.11 | evidence date 28 Dec | – | C | last row ts |
| 61 | 03 l.11 | 2,011 ids, 239 blocks | – | C | registry; blocks.csv |
| 62 | 03 l.11 | 1,901 H / 110 D | – | C | registry |
| 63 | 03 l.11 | 1,797 tested | – | W | W1 |
| 64 | 03 l.11 | first 7 Nov, last 28 Dec | – | C | res |
| 65 | 03 l.11 | programmes >100 ids | – | C | WKMM family ~100 |
| 66 | 03 l.16 | all 2,011 carry a prior | – | W | W12 |
| 67 | 03 l.16 | 2,008 rationale | – | C | registry |
| 68 | 03 l.16 | byte-prefix check, restore | – | C | append_hypotheses.py |
| 69 | 03 l.16 | from mid-December committed alone | – | W | W11 |
| 70 | 03 l.18 | 3 verdicts, 3 segments | – | C | hypotheses.py |
| 71 | 03 l.20 | verifiable from ~20 Dec | – | C | registry history (0 after 12-20) |
| 72 | 03 l.20 | 653 ids result before commit | – | C | registry history |
| 73 | 03 l.25 | HO edge 17-22 Dec | – | C | protocol §3b |
| 74 | 03 l.27 | holdout ~6 months | – | C | – |
| 75 | 03 l.32 | 5 %, <8 obs, 27 Nov | – | C | verdicts.py; verdict_fix |
| 76 | 03 l.34 | q<0.10, RW p<0.10 | – | C | strange1 l.56 |
| 77 | 03 l.34 | 2nd tier p<0.15, December | – | C | protocol §3a (12-22) |
| 78 | 03 l.39 | 14 hypotheses | – | C | text |
| 79 | 03 l.43 | H1: 4h, WS16, Bybit from 2020 | – | C | ws16 |
| 80 | 03 l.45 | H2: DSR with trend-family N | – | M | M18 |
| 81 | 03 l.45 | H2: 46 markets from 2005 | – | C | trendsr l.20 |
| 82 | 03 l.47 | H3: full universe, 614 / 220 | – | M | M4 |
| 83 | 03 l.51 | H4: NW lag 10 | – | C | registry Fc |
| 84 | 03 l.51 | H4 decided by H-BOOKX-1b | – | M | M8 |
| 85 | 03 l.51 | forward 27 Dec-26 Jun | – | C | registry Fc |
| 86 | 03 l.53 | H5: ES 5 %, candidate ids | – | C | metals/sqzh §3 |
| 87 | 03 l.57 | H6: H-CARRY-1 vs bill | – | M | M7(a) |
| 88 | 03 l.61-69 | H7, H9, H10 ids | – | C | registry |
| 89 | 03 l.73 | H11 test details | – | U | U3 |
| 90 | 03 l.75 | H12 markouts 1 s-1 h | – | C | mkout/execv1c |
| 91 | 03 l.79 | H13: BH q 0.10 | – | C | intake reports |
| 92 | 03 l.79 | H13: DSR external-family N | – | M | M18 |
| 93 | 03 l.83 | H14: META / META2 | – | C | 884953b, 13dae1b |
| 94 | 03 l.85 | D-V1CH, D-V11U | – | C | 7653dfc, ae39979 |
| 95 | 03 l.90 | ledger 13,267 trials | – | W | W1 (13,268) |
| 96 | 03 l.90 | 12 families + residual; TREND 2,028 | – | C | ledger recomputed |
| 97 | 04 l.9 | 23-coin list | – | C | settings.yaml l.117-118 |
| 98 | 04 l.9 | 5 min-1 d; from 2020; 8-hourly funding | – | C | DATA_SOURCES / lake |
| 99 | 04 l.9 | liquidations from 8 Nov 2026 | – | C | PIPELINE CASCADE |
| 100 | 04 l.9 | 240 symbols from 7 Nov | – | C | lakedup l.27; ORDER_FLOW |
| 101 | 04 l.9 | 614 / 220 panel | – | C | trendx l.16 |
| 102 | 04 l.11 | BTC options Jan 2020-Nov 2026; ETH late 2024 | – | C | data/research/options (btc_2020-01..; eth_2024-11..) |
| 103 | 04 l.11 | ticks from 21 Nov 2024 | – | C | optw3 |
| 104 | 04 l.11 | Deribit keeps ~25 months | – | C | user memory / DATA_SOURCES |
| 105 | 04 l.11 | DVOL hourly from 2020 | – | C | lake |
| 106 | 04 l.11 | purchased free samples | – | W | W9 |
| 107 | 04 l.13 | 46 = 39 + 7; Jan 2000; trades Jan 2005 | – | C | v11u §1; trendsr l.96 |
| 108 | 04 l.13 | FOMC 2017-2027 | – | C | events.parquet |
| 109 | 04 tab | Binance 1 min / 1 h from 2017 | – | C | lake |
| 110 | 04 l.47 | ties only in the LAKE-DUP period | – | C | lakedup l.58-60 |
| 111 | 04 l.47 | readers changed 28 Dec; untied byte-identical | – | C | 0b27250; PIPELINE l.44 |
| 112 | 04 l.52 | ν 3.8 / 3.5 / 3.6 | – | R | §2.5 |
| 113 | 04 l.52 | every feature ADF + KPSS | – | U | U2 |
| 114 | 04 l.54 | 26 % hit, median −1 R, 55 % stops, top 5 = 44 %, skew 9.8 | – | C | ws16 l.13, l.227 |
| 115 | 04 l.59 | 9-18 Dec; 2-3 copies; 39,964 | – | C | lakedup l.27, l.58 |
| 116 | 04 l.59 | 1.2 %; 99.96 %; OF tests unchanged | – | C | lakedup l.114, l.123, l.162 |
| 117 | 04 l.61 | OI lag 4-8 h | – | C | casclong |
| 118 | 04 l.61 | feed failure 16 days, one corrupt byte | – | C | ledger l.63; FEEDFIX |
| 119 | 04 l.61 | six coins / 46 markets survivorship | – | C | BOOK_V1 §9 |
| 120 | 05 l.21 | \|S\|≥0.30, stop 4σ, exit on opposite sign, re-arm | – | C | BOOK_V1 §1 |
| 121 | 05 l.21 | H2: 3 EWMAC pairs + 256-day XS rank, next-open fills | – | C | BOOK_V1 §1 |
| 122 | 05 l.26 | 5.5 / 2.0 / 2.0 bp; peg 1.3 bp | – | C | risk.yaml; fees.yaml |
| 123 | 05 l.26 | 1 tick + USD 2.50, both legs on rolls | – | C | BOOK_V1 §1 |
| 124 | 05 tab | spot 10 bp; options 0.03 % | – | C | BOOK_V1 §1; svix |
| 125 | 05 l.26 | calibration on purchased samples, ~2× | – | W | W9 |
| 126 | 05 tab | "lowest fee tier" | – | S | §2.6 |
| 127 | 05 l.54 | A = 365 | – | C | BOOK_V1 §3 |
| 128 | 05 l.61 | NW lag 10 for book returns | – | C | BOOK_V1 §3 |
| 129 | 05 l.63 | blocks 5 / 20 / ≥ p90 holding | – | C | Fc test; v1ch §1; ws16 l.309 |
| 130 | 05 eq. | Holm, BH, DSR formulas; γ 0.5772 | – | C | standard |
| 131 | 05 l.95 | deflate if >5 variants | – | C | protocol §3b |
| 132 | 05 l.95 | ledger N from 27 Dec; 15 inconsistencies | – | C | meta2 §6; trials.yaml |
| 133 | 05 l.105-110 | 2nd tier p<0.15; 20-day blocks; ES 5 % | – | C | protocol §3a; metals §3 |
| 134 | 05 l.115 | 182 days, t≥1.04, 2×p95, 70 % / 80 % | – | C | registry H-BOOKV1-Fc |
| 135 | 05 l.115 | contradiction rule; 20,000 paths | – | C | registry; v1ch §6 |
| 136 | 05 l.120 | coding; L2 logistic; cluster bootstrap; Wilson; frozen 26 Dec | – | C | meta §2; meta2 |
| 137 | 06 l.4 | 1,797 tested | – | W | W1 |
| 138 | 06 l.9 | 1,651 with a verdict | – | W | W1 (1,652) |
| 139 | 06 l.9 | 155 / 224 / 650 | – | C | res latest rows |
| 140 | 06 l.9 | 292; 155 (53 %); 120; 13 | – | C | res |
| 141 | 06 l.9 | 29 contra→sup; 42 inc→sup | – | C | res |
| 142 | 06 T6.1 | IS rows Supports / Contradicts / Inconclusive | – | C | res |
| 143 | 06 T6.1 | None row 97 / 164; totals 1,016 / 1,651 | – | W | W1 |
| 144 | 06 T6.1 note | 136 pooled-only; 2 tier; 8 non-standard | – | C | res |
| 145 | 06 l.33 | 7 weeks; 27 Nov; 22 Dec | – | C | – |
| 146 | 06 l.33 | 146 of 273 plotted | – | C | fig05_is_ho.json |
| 147 | 06 l.33 | signs agree 72 %; 80 % if \|t\|>1.645 | – | C | fig05 (0.719; 0.802) |
| 148 | 06 l.33 | 73 positive IS, 28 negative HO | – | C | fig05 quadrants (signs as reported) |
| 149 | 06 l.44 | +0.317 R, 2,170 trades, [−0.004, +0.701], p 0.026 | – | C | ws16 l.10 |
| 150 | 06 l.44 | IS +0.331 (2,039); HO +0.099 (131), [−0.70, +0.87] | – | C | ws16 l.43, l.50; res 835 |
| 151 | 06 l.44 | MDE ~1.1 R | – | C | ws16 l.231 |
| 152 | 06 l.44 | synthetic nulls p .0099 / .0198 ("two tests") | – | O | O8 |
| 153 | 06 l.44 | 38 variants; SPA .60; PBO 0.42 | – | C | res 823 (0.6015; 0.4235) |
| 154 | 06 l.44 | monthly DSR 0.93, N 111 | – | C | ws16 l.30 (row has N 110) |
| 155 | 06 l.44 | 2023 +0.97; ~0 in 2022 / 2025 / 2026 | – | C | ws16 l.12 |
| 156 | 06 T6.2 | H1 verdict "Fragile; HO uninformative" | – | C | ws16 (see M19 note) |
| 157 | 06 l.67 | H2 0.327, t 1.26, p .103, HO −0.006 | – | C | trendsr l.58; res |
| 158 | 06 l.67 | DSR 0.041 at N 424 | – | C | trendsr l.58 (0.04) |
| 159 | 06 l.67 | V11 0.566; DSR 0.24 at N 424; t 2.37 / 2.68 / 2.65 | – | C | trendsr l.159; v11u l.127 |
| 160 | 06 l.67 | WF picks V11 every year 2006-2026 | – | C | v1ch l.115 |
| 161 | 06 l.67 | H3 0.26 vs 0.65, 614 universe, liquid core | – | M | M4 |
| 162 | 06 l.67 / T6.4 | H3 "contradicted" | – | M | M5 |
| 163 | 06 l.67 | 5 of 69 additional coins | – | M | M6 |
| 164 | 06 l.67 | metals 0.352, p .045, HO 1.111 | – | C | trendx l.101 |
| 165 | 06 l.72 | carry +2.47 %, SR 2.99, bill 3.7 %, gate never open, DSR 0.0002 | – | C | res 1393 / 1394; carry |
| 166 | 06 l.72 | entry when forecast > 0 | – | M | M7(b) |
| 167 | 06 l.72 | CARRYX 4 rounds; −23.4 / −75.3 | – | C | carryx (per unit gross: M7(d)) |
| 168 | 06 l.72 | hedged +2.29 → +0.10; basis +2.8 / −1.0 | – | C | res 3241 / 3256, 3259 / 3264 |
| 169 | 06 l.74 | "two descriptive studies" | – | W | W10 |
| 170 | 06 l.74 | half-life 34 h; DM ~9 / 3.1 | – | C | fundr l.24; res 3346-3349 |
| 171 | 06 l.74 | 3.6 d vs 25.6 d | – | C | payscan l.72, l.107 |
| 172 | 06 l.74 | 6.6 % gross, 14 % cost, ~11 days, −10.7 / −20.0 | – | C | xfund l.23-25, l.58 |
| 173 | 06 l.74 | CME +0.94 [+0.04], −2.38 | – | C | xfund l.62 |
| 174 | 06 l.79 | HAR 35-44 % "in live use" | – | M | M11 |
| 175 | 06 l.79 | 230 cells "assets × horizons" | – | M | M12 |
| 176 | 06 l.79 | RVX Holm .016 HO; IS inconclusive | – | C | rvx_tables l.40-41 |
| 177 | 06 l.81 | ΔSR −0.235 / −0.305; 0.69 → 0.46 | – | C | volmon; res H-VOLMON-1 |
| 178 | 06 l.81 | 0 of 21 risk uses | – | C | meta2 l.76 |
| 179 | 06 l.81 | all uses reduce Sharpe; mechanism visible | – | O | O4 |
| 180 | 06 l.86 | OPTW1-1 five cells inconclusive | – | C | optw1 |
| 181 | 06 l.86 | G1 +0.019 %/wk (p .064), −0.012 | – | C | res 3175 / 3176 |
| 182 | 06 l.86 | SVIX −8.54 bp/day; earlier supported (B6) | – | C | res 3298, 3169 |
| 183 | 06 l.86 | MKOUT 0.03 % fee; break-even 0.005-0.016 % | – | C | svix l.47 |
| 184 | 06 l.86 | 5 OPTW3 primaries all inconclusive | – | W | W4 |
| 185 | 06 l.86 | every WF contribution ≤ 0; DSR ≈ 0 at N 1,140 | – | C | optw3 l.84, l.275-290 |
| 186 | 06 l.86 | purchased samples; ~2× | – | W | W9 |
| 187 | 06 l.86 | explains failures on real prints | – | O | O5 |
| 188 | 06 l.88 | 1.49×, t 2.8, q .026 | – | C | res H-O6F-1a |
| 189 | 06 l.88 | +0.142, t 0.83; HO +0.87 | – | C | res H-O6F-1 |
| 190 | 06 l.88 | −0.54 % (t −3.8); −0.62; −0.97; HO −0.31 | – | C | o6fomc l.19-48 |
| 191 | T6.3 | H6 carry row; XFUND row | – | C | as above |
| 192 | T6.3 | perp-only verdict; basis verdict | – | M | M7(c, d) |
| 193 | T6.3 | H7 rows | – | C | as above |
| 194 | T6.3 | H8 verdict "Contradicts" | – | M | M10 |
| 195 | T6.3 | OPTW1 HO "--" | – | M | M10 |
| 196 | T6.3 | MKOUT "Null supported" | – | M | M10 |
| 197 | T6.3 | SVIX HO "Negative" | – | C | HO −5.43 bp/day (could be given) |
| 198 | T6.3 | H-EXECV1C-1 "Supports / inconclusive" | – | W | W7 |
| 199 | T6.3 | SPREADMM "Perpetual spread capture −339" | – | M | M14 |
| 200 | T6.3 | INTAKE3 "Not supported" | – | S | §2.6 |
| 201 | 06 l.131 | 23 cells; min q .654 | – | C | res 3550 (0.6537) |
| 202 | 06 l.131 | gross 0.5-1.5 bp every effect | – | W | W6 |
| 203 | 06 l.131 | round trip ~15 bp | – | C | strange1 |
| 204 | 06 l.131 | 42 calendar cells, no discovery (min q .376) | – | C | res 3015 |
| 205 | 06 l.131 | P2 supported in both segments | – | O | O3 |
| 206 | 06 l.131 | P2 +0.28 (t 2.4, q .046) / +0.30 | – | C | res 3606 / 3607 |
| 207 | 06 l.131 | BTC +0.74 / +0.44 / −0.02 | – | C | o6fomc |
| 208 | 06 l.131 | 2027 re-read registered, MDE ~3× | – | C | registry H-P2RR-1 |
| 209 | 06 l.131 | Treasury ME 0.93 (t 4.79) → −2.77; 4 of 5 lost | – | C | res 3115 / 3116; compa l.122 |
| 210 | 06 l.136 | cascade 1.402 vs 1.423; thinner tail | – | C | cascade l.18-27, l.62 |
| 211 | 06 l.136 | CASCLONG +0.089σ (t 1.58, p .057); +0.14σ (p .25) | – | C | res 3743 / 3744 |
| 212 | 06 l.136 | OI-lag "now corrected" | – | O | O7 |
| 213 | 06 l.136 | OF6 1.426 [1.296, 1.572], threshold 1.5; OF7 +0.0445σ, t 0.46 | – | C | committed rows 3862 / 3863 |
| 214 | 06 l.138 | MM loses to adverse selection and maker fee in every family | – | M | M14 |
| 215 | 06 l.138 | EXECV1C +0.0030 (p .028); +0.0018 (p .41) | – | C | res 3794 / 3795 |
| 216 | 06 l.138 | execution ≤ 0.02 Sharpe | – | O | O6 |
| 217 | 06 l.138 | funding is the largest trend cost | – | C | execv1c l.12 |
| 218 | 06 l.143 | prior ≤ 0.05 after the first batch | – | W | W8 |
| 219 | 06 l.143 | IN1-27 SR 0.53 (t 2.73, p .0032), Oct 2002-Jun 2026 | – | C | res 2977 |
| 220 | 06 l.143 | HO 0.41 (t 0.24); DSR 0.22 at N 1,375; forward | – | C | res 2978; intake1 |
| 221 | 06 l.143 | second batch = 42 calendar cells | – | M | M13 |
| 222 | 06 l.143 | INTAKE3 18 hyps, 0 BH, min p .12 | – | C | intake3 (0.121) |
| 223 | 06 l.143 | payer opposite in 2 of 4 families | – | W | W5 |
| 224 | 07 l.9 | v1 carry levered ~37×; 2 Mar 2025, −51 % | – | C | BOOK_V1 l.193, l.197 |
| 225 | 07 l.9 | v1 IS 0.71; max DD −55 % | – | C | BOOK_V1 l.104 |
| 226 | 07 l.11 | v1c registered post hoc 26 Dec, hashes | – | C | c24fa04; frozen_spec_v1c.json |
| 227 | 07 l.16 | six coins; 10 % target; 90-day lagged | – | C | BOOK_V1 §1-2 |
| 228 | 07 eqs | L cap 4, 60-day; σ_d = 0.10/√365; 1/3; cap 0.60; 6 % | – | C | frozen spec; facts 5.2 |
| 229 | 07 l.36 | 1.396, t 3.39, p .00036, 14.47 %, 10.04 %, −9.00 %, −3.40 % | – | C | v1c_backtest.json |
| 230 | 07 l.36 | HO 1.427, t 0.81, 14.96 %, −5.54 % | – | C | v1c_backtest.json |
| 231 | 07 l.36 | ES5 117.6 / 119.5 bp | – | R | §2.5 (HO window) |
| 232 | 07 l.36 | years 10.89 % (2025) to 17.60 % (2022), all positive | – | C | v1c_backtest.json per_year |
| 233 | 07 T7.1 | v1c, v1cP, v1b rows | – | C | v1c_backtest.json |
| 234 | 07 T7.1 | v1 row; honest WF rows; 2,007 / 175 days | – | C | BOOK_V1 l.104; res 2838 / 2839 |
| 235 | 07 l.62 | clusters 1.31 (t 2.88), 0.58 (t 1.46) | – | C | BOOK_V1 l.156-157 |
| 236 | 07 l.62 | corr −0.01 / 0.01 / 0.06 | – | C | BOOK_V1 l.180, l.185 |
| 237 | 07 l.62 | streams 0.75-1.02; corr 0.16-0.66, mean 0.34 | – | C | BOOK_V1 l.73, l.147-152 |
| 238 | 07 l.62 | cap binds 65 %; FUT 56 % of variance | – | C | BOOK_V1 l.81 (v1b; identical clusters) |
| 239 | 07 l.62 | 18.9 of 55.6 in 2023; FUT −6.7 | – | R | §2.5 |
| 240 | 07 l.67 | honest WF 0.397 (t 0.78), 3.8 %, −29 %, HO 0.382, DSR 0.0057 at N 216 | – | C | res 2838 / 2839; bookx l.146 |
| 241 | 07 l.67 | gap ~1 unit | – | C | 1.396 − 0.397 |
| 242 | 07 l.72 / T7.2 | FUNDR gate description and figures | – | M | M1 |
| 243 | 07 l.72 | weekly forward review | – | M | M2 |
| 244 | 07 l.72 | only one candidate passes | – | C | (true for v1c additions; say so) |
| 245 | T7.2 | metals −0.31 [−0.68, +0.06] / −0.03 [−1.24, +1.41] | – | C | res 3556 / 3557 |
| 246 | T7.2 | vol sizing −0.235 / −0.305 | – | C | volmon |
| 247 | T7.2 | cascade −0.021 / -- | – | R | §2.5 |
| 248 | T7.2 | OPTW3 −0.065 / +0.078 | – | R | §2.5 |
| 249 | T7.2 | SQZH +0.010 [−0.012, +0.035] / +0.026 | – | C | res 3817 / 3818 |
| 250 | T7.2 | maker chase −0.004 / +0.019 | – | M | M9 |
| 251 | T7.2 | MEF +0.13 (p .127) / negative; FSKEW −0.06 / −0.31; CASCLONG −0.004 / 0 | – | C | intake1; intake3; res 3775 / 3776 |
| 252 | T7.2 note | inclusion decided inside walk-forward | – | O | O9 |
| 253 | 07 l.100 | metals ~0 in 2021-2026; ES worse | – | C | metals §3 (129 vs 118 bp) |
| 254 | 07 l.105 | 182 days; p95 7.58 %; limit 15.17 %; FcP 18.11 %; no day finalised | – | C | v1c_backtest.json; registry; status_v1c |
| 255 | 08 l.9-11 | analogue corr 0.93; 0.94 → 0.66; Δ 0.28 [0.04, 0.51]; 20.5 % | – | C | v1ch l.67, l.82 |
| 256 | 08 l.11 | 500 sets: 87th; 98th at cluster level | – | M | M3 |
| 257 | 08 l.11 | PERF rule worst; 13 variants; haircut 0; 1.38 → 1.10 [0.55, 1.65] | – | C | v1ch l.85, l.115-116, l.31-33 |
| 258 | 08 l.16 | 0.519 / 0.577 / 0.576 vs 0.566; oracle 0.680; liquidity rule ≤ random | – | C | v11u l.44-46, l.138, l.168 |
| 259 | 08 l.16 / fig 8.2 | 73rd percentile | – | W | W3 |
| 260 | 08 l.18 | 0.113 [−0.05, 0.29]; 0.049-0.063; 0.099 + 0.014; 0.98 [0.44, 1.55]; 0.29; floor 0.40 | – | C | v11u l.65-70, l.204; fig07_debias.json |
| 261 | 08 l.27 | sensitivities 1.47; 1.15 (2.81) / 1.34; 1.51 / 1.54; 1.40 / 1.43 | – | C | BOOK_V1 l.113-115 |
| 262 | 08 l.29 | 70 % / 82 %; 22 of 29; net long; 83 of 112; 68 % / 85 %; ~5 of 7 classes; Feb 2018 / Mar 2008 / SVB | – | C | sqzh l.32, l.65; futtail l.22-52 |
| 263 | 08 l.29 | AUC 0.71 | – | R | §2.5 |
| 264 | 08 l.29 | book AUC 0.51; FOMC 20 % vs 8 %, p .026; forward test registered | – | C | futtail l.53, l.89 |
| 265 | 08 l.34 / T8.1 | odds 0.50 / 0.49 / 0.017; 0.40 / 0.56 / 0.038; 0.36 / 0.60 / 0.04; 0.37 / 0.58 / 0.05; 0.20 / 0.70 / 0.098; 0.12 / 0.72 / 0.16 | – | C | v1ch l.157-164; v11u l.229-234 |
| 266 | 08 l.34 | 1.39 → 0.5; 2.39 → 0.8; t 1.04 ≈ SR 1.5; LR 3.3 | – | C | v1ch l.166; ledger l.18 (3.33) |
| 267 | 08 l.34 | limit ~3× median DD | – | C | v1ch l.172 |
| 268 | 08 l.34 | P(breach) ≤ 0.0016 at zero edge | – | W | W2 |
| 269 | T8.1 note | 20,000 paths, block 20, 10.1 % vol | – | C | v1ch §6 |
| 270 | 08 l.61 | 174 / 121 / 42 / 42 / 37 / 109 / 5.70 / >0.99 | – | C | ledger recomputed at a0115d0 |
| 271 | 08 l.66 | 988; 109 families; 10.5 % [8.8, 12.6] | – | C | meta l.36, l.47 (Wilson ignores clustering) |
| 272 | 08 l.66 | 5.1 / 18.5 / 15.0 / 8.3 %; 21.4 / 7.2 / 4.8 %; ~3 % vs 13.6 % | – | C | meta l.101-139; meta2 §3 |
| 273 | 08 l.68 | +0.623 [−0.027, +1.257], p .029 | – | C | meta l.88 |
| 274 | 08 l.68 | +0.354 [+0.139, +0.562]; −64 %; +0.13 [−0.11, +0.34] | – | C | meta l.87, l.11 |
| 275 | 08 l.68 | −0.685 (p .009); AUC 0.746; prior 0.30 vs 0.105 | – | C | meta l.91, l.94, l.28 |
| 276 | 08 l.70 | 180 claims, 16 families; AUC 0.54 [0.29, 0.73]; 5.6 % [3.0, 9.9] | – | C | meta2 l.17, l.22, l.47 |
| 277 | 08 l.70 | no predictor reversed its sign | – | O | O2 |
| 278 | 08 l.70 | 6.2 % vs 3.6 %, p .23; 19.4 → 13.3 %; 62 % vs 70 %; ratio 2.6 | – | C | meta2 l.30, l.46, l.42, l.68 |
| 279 | 09 l.7 | 15-20 %; ~5 %; published ~3 % | – | C | meta |
| 280 | 09 l.9 | 1.40, every year positive; 0.98; honest 0.40 | – | M | M15 (0.98 base) |
| 281 | 09 l.11 | ~half carry over; ×3 before / 2.6 after | – | C | meta2 §1-2 |
| 282 | 09 l.11 | shared with human researchers | – | O | O13 |
| 283 | 09 l.11 | four shared-code errors; one look-ahead overturn; feed found via ledger | – | C | meta2 §6; ledger |
| 284 | 09 l.13 | 0.93 → −2.77; 131 trades; MDE 1.1 | – | C | as above |
| 285 | 09 l.13 | 650 of 1,651 | – | W | W1 (1,652) |
| 286 | 09 l.18 | ~20 Dec; 653; 27 Nov | – | C | as above |
| 287 | 09 l.18 | 15 inconsistencies, most conservative | – | U | U1 |
| 288 | 09 l.27 | 2,011; 1.40 → ~0.98; 0.37; chance success expected | – | C | (the 0.98 base issue is counted in #280) |
| 289 | 09 l.32 | almost all hypotheses generated the same way | – | O | O13 |
| 290 | App A | registration commits (bf1ea90 shared; 509a68d; c24fa04; d1243f1; 2c6351b; 3976744; 4eef4d9; 8ff8a56; c0b4a9c; 74f1d9c; d8564f0; 6e3ae84; 884953b; 13dae1b; 7653dfc; ae39979) | – | C | git: each touches the registry or pending file; bf1ea90 first contains H-WS16-11..13 |
| 291 | App A | report file names | – | C | all exist at a0115d0 (H9 row lacks optw1: §2.6) |
| 292 | App A | H-META-1..9; D-META2-1..12; D-V1CH-1..6; D-V11U-1..6 | – | C | registry |
| 293 | App B | blocks table rows; 144 smaller blocks, 473 ids | – | C | blocks.csv (except XT: W1) |
| 294 | App B | XT 5 tested; total 1,797 | – | W | W1 |

Row 17 (the resumo) is excluded from the totals of §1; the S rows are included. For counting, compound rows such as 229 and 265 are each one claim, which is why the inventory has fewer than the roughly 400 individual numbers in the text. Every number inside a compound row was checked, and a compound row is CORRECT only if all of its numbers are.

## 4. What was not checked

- Figures 1-10 were not rendered. Their data files were checked only where the text quotes them: fig01, fig05, fig07 and fig08.
- Per-cell values of Appendix B other than XT and the totals were not individually checked. They come from `facts/tables/blocks.csv`, which was built from the working-tree file; only XT differs at the commit.
- The forward-evidence anecdotes in `facts` §6 are not used by the paper.
