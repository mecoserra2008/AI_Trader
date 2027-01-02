# XSFUT premise (D-XSFUT-P): the cross-sectional half of futures trend on V11's 46 futures

IDEATION-26 2027-01-02e (research/ideation/2027-01-02e_candidates.md, commit 6f68ac1), programme 3: section 6 items 4 (MEC-FUT-XS121-CLS), 11 (DIR-FUT-XSSLV) and 14 (OVL-V11-XSTILT), section 7 row 5 (D-XSFUT-P) and the section 1 PS-1(d) / RB-1 rows. This premise was run and committed before registration and before any outcome of the three ids. Not computed: the within-class (or any) cross-sectional coefficient of the real panel in any cell, the real sleeve's return or Sharpe, and the real tilt's stream or D. Null families use the real target with destroyed regressors (own-series shift, block sign-flip, within-class rank permutation) or planted targets; the centred bootstraps of the real data are left to xsfut.run, which is frozen with this commit. Code: src/ai_trader/research/xsfut/ (common, premise, run, later); outputs data/research/xsfut/premise*.json and *_nulls.npz; tests tests/test_xsfut.py. Every step ran under the governor (light slot, 1 thread).

## 1. Reproductions (RB-1)

| quantity | stored | reproduced | check |
|---|---|---|---|
| V11U OFFICIAL net Sharpe, 2005-01-04 .. 2026-06-30 (frozen fastv11.simulate) | 0.566309 | 0.566309 | pass |
| official stream sha256[:16] | 1392e4c88ee00ff1 | 1392e4c88ee00ff1 | pass |
| V11 net Sharpe / vol, 2010-26H1 | 0.379 / 12.55 % | 0.37895 / 12.555 % | pass |
| V11SIG weekly panel file sha256[:16] | bbba91f754cd5876 | bbba91f754cd5876 | pass |
| FUTHZ all-market XS 12-1 (52 skip 4, week FE, level), IS / P1 / P2 / P3 | +0.0173 / +0.0083 / +0.0290 / +0.0193 | identical (max abs diff 0.0) | pass |
| FUTHZ all-market XS 52-week term, IS / P1 / P2 / P3 | +0.0178 / +0.0089 / +0.0324 / +0.0149 | identical (0.0) | pass |
| FUTHZ's WKREV book vs its stored stream | - | max abs diff 0.0 | pass |
| XSFUT's sleeve machinery (xs_book) with WKREV's weights vs FUTHZ's wkrev_book | - | max abs diff 5.6e-17 | pass |
| XSFUT's tilt code at XS share 0.50 vs V11's signal / net stream | - | 0.0 / 0.0 | pass |

FUTHZ's XS terms were reproduced from its frozen construction (futhz.common.weekly_panel, skip_regressor, regressor and a verbatim copy of futhz.run.tsm's nested xs_b) and compared with res_tsm.json arms.xs_week_fe. The stored block has IS and P1-P3 cells only: **no 2005-09 cross-sectional number was printed** (res_tsm.json has no PRE cell for the XS terms; no futhz / futpc / v11sig / v11cap JSON holds an XS block with a PRE cell; the report grep for lines naming 2005 beside a cross-sectional word returned no line).

## 2. The panel and the regressor

- **Target.** V11SIG's weekly panel z (next week's open-to-close move in the engine's ex-ante price-point vol), on live market-weeks (finite SIGNAL in the engine's universe at the week end), clipped at +-10 (one value clipped).
- **Regressor.** The 12-1 level at week w is the sum of FUTHZ's realised weekly z over weeks w-51 .. w-4 (48 weeks), valid with >= 39 finite weeks, divided by sqrt(count). It is known at the week-w close. It correlates 0.9998 with FUTHZ's skip_regressor; the only difference is that FUTHZ's version keeps the last four weeks when one of them is missing. V11SIG's own panel cannot supply the 12-1 in 2005, because its targets start with the engine's universe in 2005-01, so the realised z comes from FUTHZ's weekly panel on the same grid (the two grids are identical, 1,408 weeks; checked).
- **Rank.** Average ranks of the 12-1 level among each week's live markets inside each class, scaled to [-0.5, 0.5]. A class needs at least 3 ranked markets that week. Crypto (BTC, ETH) never has 3 and is always dropped. The rank's sd is 0.334 in IS. There are no ties.
- **Weeks and date units.** The panel index is datetime64[ns], 2000-01-07 .. 2026-12-22, 1,408 weeks. Cells follow V11SIG (forecast week in the segment, target week ending inside it): PRE 2005-09 260 weeks (207 without 2008), IS 859 (P1 469, P2 209, P3 181), HO 25. These equal V11SIG's stored cell counts.
- **Counts.** The ideation's 8,674 live market-weeks in 2005-09 are reproduced by forecast date. The PRE cell holds 8,634 live and **8,228 used** market-weeks (median 37 markets a week); IS 36,543 used (median 43); HO 1,056. Class sizes in PRE (median): Ags 10, FX 9, Equity 7, Bond 4, OilGas 4, Metals 3 (Metals below 3 in 34 PRE weeks, FX in 37). YM is never live (the official 46).
- **XSN check.** V11's built-in XS component (the engine's normalised cross-sectional z of the 256-day return over all live markets) tracks the rebuilt levels: median weekly Spearman 0.85 with the 52-week level and 0.79 with the 12-1 level. It tracks the within-class rank much less (0.49), because the engine ranks across classes. The within-class rank is a different object from V11's XS half.
- **Scale.** The within-(week, class) slope of the 12-1 level on its rank is 1.81 in IS (1.97 in PRE). A level-equivalent effect e (in z per unit of level) therefore corresponds to a rank coefficient of about 1.81 e. FUTHZ's IS +0.017 shrunk by a third (META3) is e = 0.0113, a rank coefficient of 0.020.
- **Families.** V11U maps to TREND and DESKAUD to FORECAST (ledger.family_of on origin's trials.yaml). n_trials at the premise: TREND 2,050, PROGRAM 14,167.

## 3. MEC-FUT-XS121-CLS: null families, calibration and power

Families, each computed in every cell (PRE, PRE_X08, IS, P1-P3, HO) on the real target with destroyed regressors or planted targets:

- **own-series shift** (500): the 12-1 level panel circularly shifted by a common s >= 52 weeks and re-ranked on each week's real live set (timing destroyed; each market's persistent level and the cross-section kept);
- **block sign-flip** (500): the rank multiplied by random signs per 13-week block, common across markets;
- **within-class rank permutation** (500): each (week, class) cell's ranks shuffled among its markets;
- **planted** (300, centred): y* = 0.0204 x rank + the real target shifted within the live span (FUTHZ's IS +0.017 shrunk by a third, at the rank scale);
- at run time, on the real pair: the **week-block bootstrap** (stationary, mean block 13 weeks, whole cross-sections together, 2,000) and the **class-stratified market-block bootstrap** (markets resampled within class with all their weeks, 2,000), both centred.

The line is the widest q05 / q95 over all six. Fixed-family lines (q05 / q95): PRE shift -0.049 / +0.058, flip -0.063 / +0.056, perm -0.047 / +0.041, planted (centred) -0.046 / +0.039; IS shift -0.016 / +0.032, flip -0.028 / +0.027, perm -0.019 / +0.019, planted -0.021 / +0.022. **The shift family's IS median is +0.008**: a rank built from any year's 12-1 level still lines up a little with next week's move, because markets differ persistently in drift within their class. The shift line therefore sets the IS upper line (+0.032) and asks for timing information beyond that static ranking. FUTHZ's all-market shift line was +0.020.

**Premise fix 1 (disclosed): the planted family.** The first build rolled the target over the whole 2000-26 grid. V11SIG's targets are NaN before the engine's universe starts (2005-01), so a roll could bring the empty 2000-04 stretch into a cell and leave it a handful of rows. That fattened the planted family's tail in 2005-09 (centred q95 +0.130, against about +0.05 for the other families) and would have set the PRE upper line on sample size alone. The planted target is now rolled inside the live span only, with shifts drawn in [52, live weeks - 52]. PRE centred planted q95 fell to +0.039. The old and new summaries are kept in the premise outputs' history (scratch v1) and quoted here.

**The registered rule.** Supports iff b_PRE > hi_PRE and b_IS > hi_IS. Contradicts iff b_PRE < lo_PRE and b_IS < 0. Otherwise inconclusive. HO (25 weeks): supports iff b_HO > hi_HO, contradicts iff b_HO < lo_HO (descriptive power; later read below).

**Calibration (PS-1(d)).** 150 held-out worlds of each destroyed-regressor family, each judged against the other fixed families plus its own week and market bootstraps (200 each):

| held-out worlds | false support | false contradiction | PRE > hi alone | IS > hi alone | naive: OLS t > 1.645 in both cells | naive: OLS t > 1.645 in PRE alone | DK t > 1.645 in both |
|---|---|---|---|---|---|---|---|
| shift | 0.0 % | 0.0 % | 0.7 % | 8.7 % | 3.3 % | 8.7 % | 0.0 % |
| sign-flip | 0.0 % | 3.3 % | 4.0 % | 4.7 % | 2.7 % | 12.7 % | 0.0 % |
| permutation | 0.0 % | 0.0 % | 0.7 % | 0.7 % | 0.0 % | 2.0 % | 0.0 % |

The joint rule holds its size. A pooled OLS t in 2005-09 alone would falsely 'find' a term in 9-13 % of shift and sign-flip worlds. The IS single condition is at 8.7 % in held-out shift worlds only because the held-out design removes the shift family from the line; in the registered line the shift family is present.

**Power (IP-1).** Planted worlds (100 per effect) through the registered rule with the fixed families and each world's own bootstraps, then x 0.5 (DCHK22):

| level-equivalent effect (rank coefficient) | rule support | x 0.5 | PRE condition | IS condition | HO condition |
|---|---|---|---|---|---|
| 0.010 (0.018) | 0.02 | 0.01 | 0.02 | 0.40 | 0.03 |
| 0.0113 (0.020; FUTHZ's IS x 2/3) | 0.04 | 0.02 | 0.08 | 0.49 | 0.05 |
| 0.0133 (0.024) | 0.02 | 0.01 | 0.06 | 0.54 | 0.02 |
| 0.017 (0.031; FUTHZ's IS, unshrunk) | 0.02 | 0.01 | 0.02 | 0.78 | 0.05 |
| 0.020 (0.036) | 0.06 | 0.03 | 0.07 | 0.89 | 0.06 |

**The ideation's power of 0.30 is not reproduced.** The 2005-09 lines are about +-0.06 on a rank coefficient: 8,228 market-weeks in 260 weeks, dominated by common weekly shocks, give a PRE condition power of 0.02-0.08 at plausible effects. The IS condition alone has power 0.4-0.9. **The modal outcome of the joint rule is inconclusive by design.** HO power is at most 0.06 (x 0.5: 0.03), so the IP-1 later read MEC-FUT-XS121-CLS-L (calendar 2027) is registered with it.

## 4. DIR-FUT-XSSLV: costs, families, calibration and power

**Construction.** Each week, within each class with at least 3 ranked live markets, long the top floor(n/3) and short the bottom floor(n/3) by the 12-1 level. Each leg market gets +-1 / (2 floor(n/3)) of its class's risk, and classes are at equal risk. Notional = weight x 0.20 / annual vol (the engine's daily vol x 16). A trailing realised-vol scalar (52 weeks, at least 26, capped at 4) targets 20 %. Returns are close-to-close weekly simple returns. Costs are the engine's per-side cost fraction on |change in notional|, plus both legs in a roll week. This is FUTHZ's wkrev_book with a weight matrix; with WKREV's weights it reproduces FUTHZ's book to 5.6e-17. Disclosed as in FUTHZ: the book fills at the decision week's close, while the engine fills at the next open.

**Costs (positions only; no return statistic was computed or saved).** Mean weekly turnover is 2.08 x NAV in notional over 2005-26H1, with a median of 24 markets held. Costs are **2.5 % of NAV a year** on a 20 %-vol book, about 0.13 Sharpe at 20 % vol. This is inside the ideation's 2-4 % break-even. A monthly rebalancing arm is reported at run time.

**Families.** 200 own-series shift worlds (the level panel shifted by s >= 52 weeks: persistence and turnover kept, timing destroyed; turnover 2.01 x NAV) and 200 block label-permutation worlds (within each class the market labels permuted and held for 52-week blocks: persistence kept, alignment destroyed; turnover 2.34 x NAV). Net Sharpe 2005-26H1 q05 / q50 / q95: shift -0.38 / -0.05 / +0.32; block permutation -0.54 / -0.23 / +0.12. No-signal books lose their costs.

**Premise fix 2 (disclosed): the sleeve's lines.** With the families raw at q05 / q95 plus the centred week-block bootstrap (the first version), held-out shift worlds falsely supported in 6 % and held-out block-permutation worlds falsely contradicted in 19 %. No-signal books sit below zero, and the two families differ in turnover. The fix enters each family both raw and centred on its own median. The registered variant is the first one whose support false rate is <= 5 % with the held-out family removed, and whose support and contradiction false rates are <= 5 % leave-one-world-out (the registered line's own construction, with both families present):

| variant | shift: support / contradict (leave family out) | bperm: support / contradict (leave family out) | shift (leave one out) | bperm (leave one out) |
|---|---|---|---|---|
| raw, q05 / q95 (first version) | 6 % / 0 % | 2 % / 19 % | - | - |
| raw + centred, q05 / q95 (**registered**) | 4 % / 0 % | 2 % / 19 % | 2 % / 0 % | 2 % / 5 % |
| raw + centred, q02.5 / q97.5 | 1 % / 0 % | 1 % / 12 % | 1 % / 0 % | 1 % / 4 % |

Leave-family-out contradiction stays high at every quantile, because block-permutation worlds pay about 16 % more turnover than shift worlds and therefore sit below the shift family's lower line. A sleeve contradiction verdict is read as 'below the cost-paying no-signal books', and its size is calibrated leave-one-world-out (5 %, at the limit). A naive rule (Sharpe > 0 and iid t > 1.645) falsely supports in 1-4 %.

**The registered rule.** Supports iff net Sharpe 2005-26H1 > 0, above hi, and no period (2005-09, P1, P2, P3) below its lower line. Contradicts iff Sharpe 2005-26H1 < lo. HO: supports iff Sharpe > 0 and > hi; contradicts iff < lo.

**Power.** Planted = a block-permutation world's net stream plus a constant drift worth Sharpe delta above that no-signal book (the world's own noise kept), against leave-one-out lines: rule support **0.03 / 0.07 / 0.14 / 0.30** at delta 0.2 / 0.3 / 0.4 / 0.5. HO: 0.00. The ideation's 0.25 corresponds to a sleeve about 0.45 Sharpe better than a no-signal book. The later read DIR-FUT-XSSLV-L is registered (HO power 0).

## 5. OVL-V11-XSTILT: random-reweight worlds, calibration and power

**Construction.** fastv11.signals with the blend (1 - w) TS + w XS and w = 0.75 instead of 0.50; the engine's normaliser rescales the blend to V11's forecast scalar; tau, caps, smoothing, IDM and costs unchanged. D = net daily Sharpe(tilt) - net daily Sharpe(V11), IS 2010-26H1. At w = 0.50 the code reproduces V11 exactly. The tilt's signal turnover (mean |daily change| of SIGNAL) is 0.533 against V11's 0.440: the XS half is the noisier one.

**Families (premise fix 3, disclosed).** The first version's only random family (per-market XS shares 0.50 +- 0.25, centred on V11's blend) was **not matched in turnover** (0.437 against the tilt's 0.533). A second family of per-market shares 0.75 +- 0.25 (mean share 0.75; turnover 0.520, within 5 % of the tilt's: checked) was added, centred on its median. Lines = widest q05 / q95 over the 0.50-centred worlds (raw), the turnover-matched worlds (centred), V11CAP's 200 random-cap worlds (stored, raw) and, at run time, the real pair's centred stationary bootstrap of daily pairs (mean block 65 sessions = 13 weeks, 2,000).

| family (100 worlds unless stated) | D IS q05 / q50 / q95 | D HO q05 / q50 / q95 |
|---|---|---|
| random reweight, shares 0.50 +- 0.25 | -0.053 / +0.001 / +0.043 | -0.63 / -0.26 / +0.12 |
| turnover-matched, shares 0.75 +- 0.25 | **+0.042 / +0.086 / +0.131** | **-0.76 / -0.38 / -0.04** |
| V11CAP random caps (200, stored) | -0.018 / +0.019 / +0.065 | -0.30 / -0.07 / +0.12 |

**Seen-data disclosure (material).** The turnover-matched family is a close relative of the tilt. **Every one of its 100 worlds raised V11's IS Sharpe (median +0.086), and all but a few lowered it in HO (median -0.38).** So before registration the premise has, in effect, seen that XS-heavier blends did better than V11 in 2010-26H1 and worse in the 25 HO weeks. The tilt's IS and HO clauses are therefore **seen neighbours**. The id keeps its registered rule and the edge prior of 0.03, but its IS and HO verdicts are recorded as post hoc in substance (flag `seen_neighbour: true`). Only the 2027 later read OVL-V11-XSTILT-L is clean. Under the registered line, the turnover-matched family enters centred, so it contributes only its spread (+-0.045). The location (+0.086) is what the tilt's D will be compared against in the report, not in the rule.

**Calibration.** Leave-one-out over both families (a held-out 0.50 world's raw D; a held-out 0.75 world's D minus the family median): false support 0 % / 0 %, false contradiction 1 % / 0 %, HO false support 0 % / 2 %. The naive 'D > 0' fires in 52 % of 0.50 worlds and **100 % of turnover-matched worlds** (V11CAP's lesson, larger here).

**Power.** A turnover-matched world's centred D plus delta, against its leave-one-out lines: IS 0.01 / 0.03 / 0.39 at delta 0.02 / 0.05 / 0.10; HO 0.03 / 0.06 / 0.14. The later read OVL-V11-XSTILT-L is registered.

## 6. Checks

**24 / 24 checks pass** (data/research/xsfut/premise.json): the nine RB-1 reproductions above; the rebuilt 12-1 against FUTHZ's (corr 0.9998); date units and the 1,408-week grid; week counts equal to V11SIG's stored cells; the 8,674 live market-weeks in 2005-09; YM never live; XSN tracking the 12-month level (Spearman 0.85); no printed 2005-09 XS number; V11U -> TREND; the XS rule's false support and contradiction <= 5 %; the sleeve rule calibrated (after fix 2); the tilt rule's false support and contradiction <= 5 %; the tilt's second family turnover-matched.

**Check corrections made before any statistic (disclosed).**
- The first build's week-count check expected 860-861 IS weeks (FUTHZ's target-date cells). V11SIG's forecast-date cells give 859 / 25 / 260, and the check now compares against V11SIG's stored counts.
- The 8,674 count is by forecast date; the PRE cell drops the last 2009 week, whose target ends in 2010, leaving 8,634 live market-weeks.
- No outcome was involved in either correction.

**Mistakes on the way (disclosed).**
- Two ungoverned interpreter calls were attempted by slip (a `python3 -` and a `governor.py --help`); the permission layer refused both, so nothing ran.
- One governed test run timed out while waiting for RAM admission.
- The second premise job queued for about 70 minutes on RAM. At the coordinator's request, later jobs waited for the desk's biases loop to start and ran at `--mb 700` (peak about 590 MB).

## 7. What this means for the registration

- **MEC-FUT-XS121-CLS** (mechanical, prior 0.200, V11U -> TREND). The registered rule is size-controlled but has joint power of at most 0.03 after the haircut, so its modal outcome is inconclusive. The IS condition alone has useful power (0.5 at FUTHZ's shrunk effect) and is reported as the informative half. **The ex-2008 PRE arm is reported beside the PRE cell.**
- **DIR-FUT-XSSLV** (direction, 0.030). Lines are raw + centred families at q05 / q95. Power is 0.07-0.30 for a sleeve 0.3-0.5 Sharpe better than a no-signal book. Costs are 2.5 % of NAV a year.
- **OVL-V11-XSTILT** (overlay, 0.030). Its IS and HO clauses are seen neighbours through the turnover-matched family. It is recorded with `seen_neighbour: true`, and only its 2027 read is clean.
- **Later reads (IP-1; HO power < 0.5 for all three).** MEC-FUT-XS121-CLS-L, DIR-FUT-XSSLV-L and OVL-V11-XSTILT-L read calendar 2027 from the trendsr.forward producer's cache, on or after 2028-01-15 (xsfut.later, frozen with this commit). Their own power is near zero: they are informative only pooled with the parents.
- tier3a is false for all of them.
