# MACROPC premise D-MACROPC-P: macro panel coverage and point-in-time dating, ALFRED vintages, stationarity transforms, cluster compression, the macro_models m1 and OSA-COTR-BTC reproductions, and the no-signal calibration of the DM rule (2027-01-02)

Programme MACROPC (IDEATION-21, research/ideation/2027-01-01a_candidates.md, commit eb92584: section 6 item 14 OSA-MACROPCA-RV, section 7 row 12 D-MACROPC-P). Premise step only: **no statistic of macro factors against BTC variance on the real alignment was computed.** The null worlds pair the real BTC side with circularly shifted or surrogate macro panels, and the power worlds plant a known signal into the target.

- **Code.** `src/ai_trader/research/macropc/` (common, data, models, premise, run, later, record; common / data / models / run / later pinned in `premise.json`: common c1d6e200fe3b8f31, data 397ff622a4da180d, models 79a8307405e124b1, run faa32d6067887c18, later e11136e1d8cf0195, sha256[:16] of LF bytes). Tests `tests/test_macropc.py` (10, offline, pass).
- **Outputs.** `data/research/macropc/premise.json` (git-ignored, < 1 MB). **14 / 14 checks pass.**
- **Inputs.** data/research/macro (22 series files, hashes in premise.json), the lake's FRED / ALFRED vintages (read-only, `macro_models.Vintages`), cotx/raw BTC-USD, casclong/bn1h BTCUSDT (main and refresh).
- **Scope.** Every job ran under the governor (light slot, `--mb 800`, 1 thread), about 9 minutes per premise run. Nothing was downloaded; no lake, raw, config, crate, desk, engine, gate, loop or process was touched.

## 1. Coverage and point-in-time dating

| item | value |
|---|---|
| files | 26 FRED series in data/research/macro, one row per observation with `effective_ts` = min(rule_ts, first_seen_ts) (narrative.macro's known_ts) |
| used | **22**: DGS2, DGS10, DGS3MO, DTB3, DFF, DFEDTARU, DFEDTARL, ECBDFR, DFII10, T10YIE, THREEFYTP10, T10Y3M, BAA10Y, VIXCLS, NASDAQCOM, NASDAQ100, DTWEXBGS, DCOILWTICO, UNRATE, SAHMREALTIME, CPILFESL, PCEPILFE |
| excluded | **4**: BAMLH0A0HYM2, BAMLC0A0CM, BAMLC0A4CBBB (files start 2023-11: FRED keeps three years of ICE indices) and SP500 (starts 2016-11: ten years). None can enter an expanding window from 2015; NASDAQCOM / NASDAQ100 carry equities. The spec's "26 series" is corrected to 22 |
| values known before their period ended | **0 rows** in every file (daily: known at obs + 1 day 00:00 UTC; monthly: UNRATE / SAHMREALTIME median 10 days after month end, CPILFESL 16, PCEPILFE 32) |
| revised monthly series | the files hold the latest vintage at download, so their values carry later revisions. The primary takes CPILFESL, PCEPILFE, UNRATE and SAHMREALTIME from the lake's ALFRED vintages instead (first vintages 1996-12, 2000-08, 1960-03, 2019-09) |
| size of the revision leak (file vs ALFRED, transformed feature at the 143 BTC origins) | CPILFESL corr 0.993, UNRATE 0.996, SAHMREALTIME 1.000, **PCEPILFE 0.43** (mean gap 0.14 against an sd of 0.19): core PCE's revisions are large, so file values would have leaked. The file values are an arm |
| pseudo real time | SAHMREALTIME before its first vintage (2019-09-07) uses macro_models' release-lag rule (10 days): 40 % of BTC origins |
| real-time panel | origins 2009-01 .. 2026-11 (216 rows x 22); row k = each series' last value known at 00:00 UTC on the first day of month k; no NaN below the first row |
| staleness at BTC origins (max days from last obs) | daily 1-4; UNRATE / SAHMREALTIME 92 and CPILFESL 91, PCEPILFE 122 (the 2025 shutdown delays; the last known value is used) |

## 2. Assumption checks on the inputs

- **Transforms (rule fixed before any fit, macro data only).** Candidates per series in order (levels first, then differences); the first with ADF p < 0.05 and KPSS p > 0.05 on origins 2009-02 .. 2014-12 (before every BTC origin) is used, else the last. **Every series took the differenced candidate**: rates, spreads, breakeven, term premium, UNRATE and SAHMREALTIME as monthly changes; VIX, NASDAQ, the dollar and WTI as monthly log changes; core CPI and core PCE as changes of their 12-month log change. DFEDTARU / L are constant in the rule's window (zero lower bound); they enter the factors only once they vary.
- **On the IS window (2009-02 .. 2026-06)** the chosen transforms pass ADF + KPSS except DGS2 (ADF p 0.084, KPSS p 0.10): reported, not changed.
- **Target side (BTC IS months, no macro).** log RV: ADF p 0.001, KPSS p 0.01 (persistent with a slow decline, not a unit root; HAR carries the persistence); the HAR terms likewise. Daily- vs hourly-measured monthly log RV: correlation 0.94 on 68 months (2021-04 ..), hourly 0.034 higher in log.
- **Cluster compression against multicollinearity** (at the IS-end origin 2026-06-01, average linkage on 1 - |corr|, cut |corr| 0.7): 14 representatives of 22 (13-16 across the OOS origins). Clusters: {DFF, DFEDTARU, DFEDTARL, DGS3MO, DTB3}, {THREEFYTP10, DGS10, T10Y3M}, {NASDAQ100, NASDAQCOM}, {CPILFESL, PCEPILFE}; the other ten are singletons. **VIF max 141 (DTB3) -> 24.7 (THREEFYTP10, with DFII10 21.3 and T10YIE 12.3)**; condition number of the correlation matrix 5.6e17 -> 187. Compression removes the exact collinearity (the target-rate band) but the long-rate block (term premium, real yield, breakeven) still shares variance at |corr| < 0.7; the PCA step absorbs it. Top-3 PCA share 0.24 / 0.19 / 0.12.

## 3. RB-1 reproductions (frozen code)

| reproduction | result |
|---|---|
| **macro_models m1's stored evaluation** (`evaluate_m1` on `m1_res.pkl` with the lake's vintages attached) | **exact: 643 / 643 leaves of m1_eval.json's eval, max abs difference 0** (AR12 selected; h0 test RMSE 0.0995 on 117 months; holdout 0.0429 on 3) |
| m1 re-run from scratch on today's lake vintages (`run_m1`) | 284 origins vs 283 stored: one more origin changes the test / holdout counts and the numbers built on them (n_test 118, test RMSE 0.0991, holdout 0.0427 on 4); selection (AR12, VAR6 l0.2, bridge S2) and validation scores unchanged |
| OSA-COTR-BTC's daily BTC series (`tffbtc.data.btc_daily`) | exact: 4,485 days, same dates, max abs difference 0 |
| OSA-COTR-BTC's origin counts (`tffbtc.data.cotr_panel`) | exact: 348 IS / 21 HO |

## 4. Design and counts

- **Target.** y_m = log mean daily squared log return over target month m (UTC closes; yfinance BTC-USD before 2021, bn1h 23:00 UTC closes after; every day present). **HAR terms** known at the origin: the last 7 days, month m-1, months m-3 .. m-1 (log means). **Rows: 143 target months 2015-01 .. 2026-11**; after 24 training months, **OOS E1 48 (2017-2020), E2 66 (2021 .. 2026-06), pooled 114, HO 5 (2026-07 .. 11)**; December 2026 is incomplete (the series ends 2026-12-27).
- **Primary.** At each origin: MacroFit on panel rows known then (clusters, standardization, PCA on representatives, 3 factors), OLS of y on HAR + factors over every earlier month vs HAR alone; QLIKE with h = exp(yhat + s2 / 2); d = QLIKE(HAR) - QLIKE(model); DM t with Newey-West (Bartlett lag 3; HO lag 1).

## 5. PS-1(d): the DM rule on no-signal macro panels

- **Null worlds (real BTC side, no-signal factors).** (A) every circular shift of the panel rows by 24 .. 191 months (167 worlds; the whole walk-forward refit on the shifted panel); (B) 400 multivariate AAFT panels (each column's own values, common random Fourier phases: the cross-correlations and roughly the spectra kept).
- **The DM t of a nested model is centred near -1 under no signal** (mean -1.03 / -1.10 pooled, sd 0.85 / 0.76): three extra coefficients estimated on 24-138 months add forecast noise. The bare +-1.645 rule is miscalibrated:

  | segment | bare pass (t > 1.645): shift / AAFT | bare contradiction (t < -1.645): shift / AAFT |
  |---|---|---|
  | pooled | 0.6 % / 0.3 % | **22.8 % / 21.3 %** |
  | E1 | 1.8 % / 1.3 % | 15.6 % / 20.3 % |
  | E2 | 0.6 % / 0.8 % | **31.7 % / 32.5 %** |
  | HO (5 months) | 8.4 % / 11.8 % | 19.2 % / 23.8 % |

- **Fix (before registration): the registered lines are the null's own 5 % quantiles, the more conservative of the two families**: pooled pass 0.552, contradiction -2.137; era contradiction E1 -2.105, E2 -2.782; HO 2.629 / -3.704; the 2027 later read (disjoint 12-month blocks of IS OOS months) 1.863 / -2.850. A support also needs mean d > 0. Null rates of the registered IS rule: supports 5.4 / 3.0 %, contradicts 3.6 / 5.0 %.
  - First version (disclosed): the lines were floored at +-1.645 (TFFBTC's convention). The pass side then had a size of 0.3-0.6 % and power 0.02-0.12; the floor was dropped before registration, on null and planted worlds only.
- **Arms' lines** (every 4th shift, 42 worlds; no verdict weight) are in premise.json `arm_lines`.

## 6. IP-1 power (planted worlds on the real design)

- Planted signal z = PC1 of the representatives fitted at 2026-06 (in the span of every origin's three walk-forward factors: R2 0.97-1.00); y* = HAR fit + rho sd(e) z + sqrt(1 - rho^2) e, e the real HAR residuals circularly shifted (200 worlds per rho); target only.

  | partial r | IS support (registered rule) | HO alone (5 months) | HO joint | 2027 (12 months) |
  |---|---|---|---|---|
  | 0.2 | 0.07 | 0.04 | 0.00 | 0.07 |
  | 0.3 | 0.33 | 0.07 | 0.03 | 0.12 |
  | 0.4 | 0.54 | 0.07 | 0.01 | 0.16 |

- The holdout cannot decide anything (5 months): **IP-1 later read OSA-MACROPCA-RV-L** on the 2027 target months, expected inconclusive too.

## 7. Family and trial counts

- Registry label `macro_models` (H-MAC3..9); `ledger.family_of` on origin's trials.yaml gives **FORECAST** (n_trials FORECAST 1,720, PROGRAM 14,067 today).

## 8. What the run will report

OSA-MACROPCA-RV (llm_in_sample, clean_holdout) with the lines above; arms: interactions, no compression, ridge, PLS, gradient-boosted tree on HAR residuals, MSE on log RV, file values, hourly RV; residual checks (Ljung-Box, Student-t df, Jarque-Bera, Breusch-Pagan, Newey-West t of the factors, ADF + KPSS of the loss differential). No small transformer: at most 138 monthly training rows.
