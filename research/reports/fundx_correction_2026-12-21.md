# FUNDX correction: market-cap unit errors (2026-12-21)

A correction to [fundx_2026-12-19.md](fundx_2026-12-19.md), following the research protocol: no result row was edited or deleted
and no registration changed. New rows for the same ids and segments were appended to `research/hypotheses_results.jsonl`
with the note "correction 2026-12-21: market-cap unit-error filter (XSEQ) ... supersedes the 2026-12-19 row", so readers
that take the latest row pick them up.

**Bottom line: no verdict changes.** The 42 re-recorded rows (H-FUNDX-1..20 in both segments, plus M9 in both segments) keep
their verdicts. The primary statistic (rank IC vs the sector-adjusted equal-weight return AR_sec) moves by at most 0.0009.
What changed is the in-house factor table: MKT +0.92 -> **+1.07 %/m**, UMD +0.16 -> **+0.34 %/m (t 1.53)**, RMW +0.02 -> +0.11.
That in turn moves the secondary AR_ff ICs, by up to 0.02 for S19, the short-sample signal.

## 1. What was wrong

FUNDX computed point-in-time market cap as (latest filed `shares_outstanding`) x (split ratio) x (close). The only bound was
mcap >= 300 M USD. Some filings carry share counts in the wrong unit, which gave market caps like ON 3.6e15 USD,
AA 4.3e15, BRK-B 1.3e14 and LTM 2.4e13. In some months these few rows took up to 99 % of the value weight. XSEQ found
this on 2026-12-20, before computing any XSEQ statistic (research/reports/xseq_2026-12-21.md §5).

Everything in FUNDX that used mcap was exposed:

| component | how mcap enters | hypotheses touched |
|---|---|---|
| in-house factors MKT, SMB, HML, UMD, RMW, CMA | value weights; size split at the median mcap; B/M breakpoints | factor premia (report §2), AR_ff in every signal row |
| AR_ff | 36-month betas on those factors | `ic_arff` metric of H-FUNDX-1..19 (secondary) |
| Fama-MacBeth slope | rank-gauss log-mcap size control | `fm` / `t_fm` of H-FUNDX-1..19 |
| mcap-denominated signals | S1 B/M, S2 E/P, S3 FCF/P, S14 insider buys / mcap; S15 short interest and S16 FTD / shares (shares = mcap / close) | H-FUNDX-1, 2, 3, 14, 15, 16 (primary IC) |
| Holm family F1 | p-values of the signals above | all of H-FUNDX-1..9, 12..16 |
| CPCV / models on the 14 F1 signals | feature values | H-FUNDX-20 (both segments) |
| value IC by regime | S1 IC series | H-FUNDX-M9 |
| eligible cross-section | the bad rows sat in the sector means of AR_sec | every AR_sec IC (tiny) |

The following did **not** use FUNDX mcap and were not re-recorded. H-FUNDX-M1..M7 (the scenario premia) use public Ken French
factor and industry returns. M8 is macro-state persistence. P1 and P2 are scenario portfolios built from Bybit-asset prices,
betas on Ken French factors and French scenario premia. Re-running `fundx_macro run` as a check gave byte-identical M1..M7,
Holm, conditional-mean and persistence outputs and identical quadrant labels. The forward tests F1..F5 have no data yet. The
frozen H-FUNDX-F3 model (`data/models/fundx/gbr_d3_F3.pkl`) was trained with the 505 contaminated rows among about 300k. It is
**not** refit, so its forward track record stays pinned to the registered sha256.

## 2. The filter (the XSEQ rule, reused rather than re-derived)

`fundx_signals.drop_mcap_unit_errors` imports `xseq_data.MAX_MCAP_DV = 2e4` and `MAX_MCAP = 6e12` and drops panel rows where

    mcap / dv21 > 2e4   or   mcap > 6e12 USD        (dv21 = median 21-day dollar volume at D)

The first condition means a daily turnover below 0.005 % of the stated market cap, which identifies a broken share count. After
the drop, AR_sec is re-demeaned within the cleaned eligible cross-section (the same definition as `fundx_panel.build_panel`).
`load_panel()` now applies the filter by default; `load_panel(clean=False)` reproduces the 2026-12-19 inputs. The filter drops
**505 of 336,236 rows (81 securities)**, the same count as XSEQ. The rebuilt factors are identical to XSEQ's
`factors_clean.parquet` (maximum absolute difference 0 for all six). Pre-correction outputs are kept in
`data/research/fundx/pre_mcapfix_2026-12-19/`. Test: `tests/test_fundx.py::test_mcap_unit_error_filter_matches_xseq_rule_and_recomputes_ar_sec`.

## 3. In-house factor premia (VW 2x3, llm_in_sample 2011-01 .. 2026-05, 186 months, %/month, NW(3) t)

| factor | 2026-12-19 (contaminated) | corrected | corr old / new monthly series | clean holdout, corrected (5 months) |
|---|---|---|---|---|
| MKT | +0.92 (2.95) | **+1.07 (4.01)** | 0.766 | -0.75 |
| SMB | +0.07 (0.36) | +0.04 (0.23) | 0.891 | -1.06 |
| HML | -0.17 (-0.62) | -0.21 (-0.75) | 0.843 | +1.02 |
| UMD | +0.16 (0.59) | **+0.34 (1.53)** | 0.834 | -4.07 |
| RMW | +0.02 (0.08) | +0.11 (0.57) | 0.778 | +1.19 |
| CMA | -0.17 (-0.78) | -0.19 (-1.05) | 0.765 | +1.77 |

The old and new series correlate only 0.77-0.89, so the 2026-12-19 factor table was materially wrong even though the means
moved modestly. The conclusion of the original report still holds: the 2011-2026 US cross-section paid the market premium,
and no other factor clears |t| 2. Momentum is roughly twice as large as reported (t 1.5) and had a severe holdout month run
(-4.1 %/month over 2026-07 .. 11, consistent with the negative XSEQ holdout).

**XSEQ registration note.** The XSEQ registration (commit 24ed23b) quoted "UMD +0.16 %/m" from the contaminated factors as a
prior. That registration is not edited. The corrected in-house UMD over the same window is **+0.34 %/month (t 1.53)**.

## 4. Signals: before / after (U_US, monthly, AR_sec h21 primary; Holm across F1)

llm_in_sample (186 months unless stated in the original report):

| id | signal | IC | t | Holm p | FM t (size ctl) | D10-D1 %/m (t) | AR_ff IC (t) | verdict |
|---|---|---|---|---|---|---|---|---|
| H-FUNDX-1 | S1 B/M | -0.0089 -> -0.0089 | -1.07 -> -1.07 | 1.00 -> 1.00 | +0.53 -> +0.51 | -0.09 -> -0.11 | -0.000 (-0.0) -> +0.005 (1.0) | contradicts (=) |
| H-FUNDX-2 | S2 E/P | +0.0091 -> +0.0091 | 1.45 -> 1.44 | 0.73 -> 0.71 | 1.67 -> 1.65 | +0.57 (2.5) -> +0.57 (2.5) | +0.011 (1.8) -> +0.011 (2.0) | inconclusive (=) |
| H-FUNDX-3 | S3 FCF/P | +0.0097 -> +0.0098 | 1.56 -> 1.58 | 0.66 -> 0.64 | 1.80 -> 1.81 | +0.50 (2.2) -> +0.50 (2.2) | +0.013 (2.4) -> +0.013 (2.6) | inconclusive (=) |
| H-FUNDX-4 | S4 GP/A | +0.0110 -> +0.0110 | 1.46 -> 1.47 | 0.73 -> 0.71 | 1.33 -> 1.31 | +0.24 -> +0.24 | +0.008 (1.0) -> +0.005 (0.6) | inconclusive (=) |
| H-FUNDX-5 | S5 ROIC | +0.0146 -> +0.0144 | 2.04 -> 2.02 | 0.26 -> 0.27 | 2.18 -> 2.16 | +0.64 (2.1) -> +0.64 (2.1) | +0.011 (2.1) -> +0.010 (2.0) | inconclusive (=) |
| H-FUNDX-6 | S6 GM stability | +0.0139 -> +0.0139 | 2.60 -> 2.61 | 0.070 -> 0.069 | 1.81 -> 1.77 | +0.42 (1.8) -> +0.40 (1.7) | +0.011 (2.1) -> +0.010 (2.0) | inconclusive (=) |
| H-FUNDX-7 | S7 low accruals | +0.0012 -> +0.0011 | 0.30 -> 0.28 | 1.00 -> 1.00 | -1.16 -> -1.17 | -0.31 (-1.9) -> -0.31 (-1.9) | -0.003 -> -0.003 | inconclusive (=) |
| H-FUNDX-8 | S8 low asset growth | -0.0007 -> -0.0007 | -0.13 -> -0.13 | 1.00 -> 1.00 | 0.69 -> 0.71 | +0.24 -> +0.23 | -0.006 (-1.6) -> -0.003 (-0.9) | contradicts (=) |
| H-FUNDX-9 | S9 low refi share | +0.0035 -> +0.0037 | 1.11 -> 1.15 | 0.81 -> 0.75 | 1.71 -> 1.68 | +0.38 (2.7) -> +0.38 (2.7) | -0.004 (-1.2) -> -0.007 (-1.9) | inconclusive (=) |
| H-FUNDX-12 | S12 EAR | +0.0050 -> +0.0050 | 1.40 -> 1.40 | 0.73 -> 0.71 | 0.67 -> 0.67 | +0.13 -> +0.13 | +0.007 -> +0.006 | inconclusive (=) |
| H-FUNDX-13 | S13 SUE | +0.0098 -> +0.0096 | 2.23 -> 2.19 | 0.17 -> 0.19 | 2.43 -> 2.36 | +0.38 (3.3) -> +0.37 (3.2) | +0.009 (1.9) -> +0.005 (1.3) | inconclusive (=) |
| H-FUNDX-14 | S14 insider buying | -0.0198 -> -0.0198 | -3.25 -> -3.24 | 1.00 -> 1.00 | -3.48 -> -3.46 | -0.23 -> -0.23 | -0.010 (-1.8) -> -0.009 (-1.6) | contradicts (=) |
| H-FUNDX-15 | S15 low SI (35 m) | +0.0266 -> +0.0267 | 1.39 -> 1.39 | 0.73 -> 0.71 | 0.92 -> 0.93 | +0.87 -> +0.89 | +0.015 (2.1) -> +0.022 (2.8) | inconclusive (=) |
| H-FUNDX-16 | S16 low FTD (44 m) | +0.0089 -> +0.0090 | 0.84 -> 0.85 | 1.00 -> 1.00 | 0.87 -> 0.88 | +0.69 -> +0.70 | -0.007 (-1.7) -> -0.002 (-0.5) | inconclusive (=) |
| H-FUNDX-10 | S10 moat (54 m) | -0.0129 -> -0.0129 | -0.70 -> -0.70 | 1.00 (F2) | -0.28 -> -0.28 | -0.58 -> -0.58 | -0.041 (-3.0) -> -0.040 (-3.1) | contradicts (=) |
| H-FUNDX-17 | S17 13D (event rule) | -0.0005 -> -0.0007 | -0.19 -> -0.26 | 1.00 (F2) | -0.29 -> -0.31 | | +0.004 -> +0.005 | contradicts (=) |
| H-FUNDX-18 | S18 sentiment | no IS data | | | | | | inconclusive (=) |
| H-FUNDX-19 | S19 conformal (8 m) | +0.0150 -> +0.0145 | 0.75 -> 0.73 | 0.72 -> 0.74 (F2) | -0.52 -> -0.51 | +2.85 -> +2.86 | -0.018 (-0.5) -> +0.006 (0.3) | inconclusive (=) |
| H-FUNDX-11 | S11 DCF | no IS data | | | | | | inconclusive (=) |

clean_holdout (5 months, 2026-07 .. 11; read once, after the in-sample rows were appended):

| id | IC before -> after | t | one-sided p | AR_ff IC | verdict |
|---|---|---|---|---|---|
| H-FUNDX-1 | +0.0143 -> +0.0142 | 0.41 -> 0.40 | 0.35 | -0.032 -> -0.034 | inconclusive (=) |
| H-FUNDX-2 | +0.0853 -> +0.0853 | 2.96 -> 2.96 | 0.021 | +0.016 -> +0.015 | inconclusive (=) |
| H-FUNDX-3 | +0.1252 -> +0.1253 | 3.29 -> 3.30 | 0.015 | +0.071 -> +0.052 | inconclusive (=) |
| H-FUNDX-4 | +0.0981 -> +0.0980 | 4.87 -> 4.87 | 0.004 | +0.068 -> +0.051 | inconclusive (=) |
| H-FUNDX-5 | +0.0730 -> +0.0739 | 3.87 -> 3.87 | 0.009 | +0.037 -> +0.032 | inconclusive (=) |
| H-FUNDX-6 | +0.0884 -> +0.0880 | 3.81 -> 3.80 | 0.010 | +0.054 -> +0.056 | inconclusive (=) |
| H-FUNDX-7 | +0.0185 -> +0.0185 | 2.20 -> 2.22 | 0.045 | +0.032 -> +0.020 | inconclusive (=) |
| H-FUNDX-8 | +0.0559 -> +0.0558 | 3.05 -> 3.07 | 0.019 | +0.017 -> +0.007 | inconclusive (=) |
| H-FUNDX-9 | +0.0010 -> +0.0010 | 0.07 -> 0.06 | 0.48 | -0.019 -> -0.012 | inconclusive (=) |
| H-FUNDX-12 | -0.0159 -> -0.0163 | -1.33 -> -1.36 | 0.88 | +0.006 -> +0.004 | contradicts (=) |
| H-FUNDX-13 | +0.0253 -> +0.0261 | 1.47 -> 1.51 | 0.10 | +0.010 -> +0.025 | inconclusive (=) |
| H-FUNDX-14 | -0.0018 -> -0.0021 | -0.13 -> -0.15 | 0.56 | -0.026 -> -0.033 | contradicts (=) |
| H-FUNDX-15 | +0.0680 -> +0.0681 | 6.01 -> 5.97 | 0.002 | +0.019 -> +0.037 | inconclusive (=) |
| H-FUNDX-16 | +0.0698 -> +0.0699 | 8.49 -> 8.33 | 0.001 | +0.030 -> +0.041 | inconclusive (=) |
| H-FUNDX-10 | +0.0796 -> +0.0797 | 2.80 -> 2.81 | 0.024 | +0.044 -> +0.036 | inconclusive (=) |
| H-FUNDX-17 | -0.0015 -> -0.0015 | -0.24 -> -0.24 | 0.59 | -0.006 -> -0.008 | contradicts (=) |
| H-FUNDX-18 | +0.0376 -> +0.0376 (1 month) | | | | inconclusive (=) |
| H-FUNDX-19 | +0.0782 -> +0.0784 | 4.02 -> 4.04 | 0.008 | -0.007 -> -0.017 | inconclusive (=) |
| H-FUNDX-11 | -0.0508 -> -0.0507 (1 month) | | | | inconclusive (=) |

The holdout verdicts stay inconclusive for one reason: no signal passed Holm in-sample, so no holdout p-value can confirm it.

**Events (checks; no mcap in them except the "ever eligible" universe).** EAR terciles CAR(+2,+63) +1.36 % (t 2.61) ->
+1.35 % (t 2.60), 145,388 -> 145,358 events. Initial 13D CAR(+2,+63) is unchanged at -5.96 % (t -4.72), with the holdout at
-9.3 %. The REFI x rate-up interaction diff goes +0.0007 (t 0.12) -> +0.0003 (t 0.05).

## 5. H-FUNDX-20 (CPCV model selection) and the holdout models

| | 2026-12-19 | corrected |
|---|---|---|
| EW composite mean OOS IC (t) | +0.0051 (0.97) | +0.0050 (0.98) |
| ridge | +0.0085 (1.48) | +0.0086 (1.50) |
| GBR depth 3 | +0.0162 (3.07) | +0.0162 (3.14) |
| MLP(16) | +0.0090 (2.44) | +0.0097 (2.61) |
| best linear by median split IC | single:S15_si | single:S15_si |
| GBR beats ridge by >= 0.005 IC | 15 / 28 splits | 18 / 28 splits (adoption needs 20) |
| PBO | 0.369 | 0.357 |
| DSR of the GBR IC series (120 trials) | 0.708 | 0.709 |
| holdout IC ridge / GBR / MLP | +0.103 / +0.074 / +0.064 | +0.104 / +0.071 / +0.048 |
| verdict IS / HO | contradicts / inconclusive | contradicts / inconclusive (=) |

## 6. H-FUNDX-M9 (value IC in inflation-up quadrants)

In-sample diff -0.0009 (t -0.07) -> -0.0012 (t -0.09), 186 months (114 inflation-up): **contradicts (=)**. Holdout: all 5 months
are inflation-up, so there is no contrast: inconclusive (=). The S1 IC by quadrant barely moves (Goldilocks -0.018, Overheat
-0.010, Stagflation -0.007, Slowdown +0.020).

## 7. Scenario premia and portfolios (not affected)

The scenario-conditional premia (report §3: e.g. Goldilocks UMD +0.78, Slowdown Mkt +1.17 %/month) and the portfolio inputs
lambda(s) (§4) are Ken French returns, not the in-house VW factors. The re-run confirms identical M1..M7 rows, identical
conditional tables and identical quadrant labels. P1 and P2 were not re-run because none of their inputs read the FUNDX
panel. One unrelated quirk showed up in the re-run: the slope + USD block (not used by any quadrant or hypothesis) came out
named `rates` instead of `usd`, with its loading sign flipped, and the block VIF changed from 4.71 to 4.48. The macro block
naming is not deterministic across runs. It has no effect on Q / C / E / R or on any FUNDX verdict, but should be pinned
before F5 is evaluated.

## 8. Verdict changes

None. The rows are re-recorded so the registry reads the corrected numbers (42 rows: H-FUNDX-1..20 x 2 segments and M9 x 2).
Reproduce with:

    .venv/Scripts/python.exe -m ai_trader.research.fundx_signals run            # cleaned panel (load_panel default)
    .venv/Scripts/python.exe -m ai_trader.research.fundx_signals holdout-models
    .venv/Scripts/python.exe -m ai_trader.research.fundx_macro run
    # recorded with: fundx_report mcapfix-record-signals-is, mcapfix-record-signals-ho, mcapfix-record-m9

Lesson: every derived size variable needs a plausibility bound (mcap against dollar volume) at panel build time. A
value-weighted statistic should also report its largest single weight. A 99 % weight would have flagged this on 2026-12-19.
