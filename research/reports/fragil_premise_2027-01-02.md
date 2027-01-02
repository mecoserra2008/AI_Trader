# FRAGIL premise (D-FRAGIL-P): the breadth and absorption series build point in time, the HAR-RS baseline reproduces, and the bare DM rule is miscalibrated again (2027-01-02)

Programme FRAGIL (IDEATION-24 2027-01-02c, `research/ideation/2027-01-02c_candidates.md`, commit 53d0c0d), items 16 (OSA-FUNDBR-TAIL) and 17 (OSA-ABSORB-TAIL) and D-FRAGIL-P (section 7 row 8). Code `src/ai_trader/research/fragil/` (common, data, models, premise, run, later; frozen at this commit), tests `tests/test_fragil.py` (9, offline). Run: `fragil.premise` under the governor (light slot, `--mb 800`, 1 thread), about 6 minutes; output `data/research/fragil/premise.json` (13 / 13 checks, `all_pass` true), `panel.parquet` (sha256[:16] 9d69f901b78e3f1a), `daily.npz`. Nothing downloaded; no lake write; no config, crate, desk code, scripts/ops, frozen code (sideh, macropc, tfmrv, btcnq2 and fcrowd are imported, never edited), engine, gate, loop or process touched.

**No statistic of B_f or AR against the target on the real alignment was computed.** The premise computed the HAR-RS baseline alone (the target side), regressor-only descriptives, and the DM t for no-signal regressors (shifted, surrogate, shuffled, Forbes-Rigobon) and planted regressors against the real target.

## Design (as registered next)

- **Grid and target.** 8 h stamps (00 / 08 / 16 UTC, the funding print times). The basket is the equal-weight non-BTC universe-L basket on bn1h, built with SIDEH's pieces (`sideh.common.coin_returns`, 30-day listing rule re-evaluated hourly, at least 5 constituents). At market level there is no trade coin to leave out, so every non-BTC coin is in it. Target: y(t) = log of the downside semivariance of the basket's hourly returns over (t, t + 72 h].
- **HAR-RS** (Patton-Sheppard, in logs): downside and upside semivariance over the last 24 h, total variance over 7 and 30 days.
- **B_f(t).** The share of the 23 universe-L coins whose card funding percentile is at least 0.90. The percentile is `fcrowd.common.pct_at`: the last 200 prints known at t within 90 days, at least 5 prints, a print known only at its `known_ts`, i.e. after settlement. Prints come from the lake's Bybit funding table (Lake.read_asof). That is the card's own venue, and it accrues passively for the later read. B_f is NaN with fewer than 8 coins (the minimum seen is 18). Binance funding (FCROWD's proxy) is an arm.
- **AR(t).** The top-1 eigenvalue share (AR3 is an arm) of the correlation matrix of the universe-L coins' UTC daily log returns. It uses the 60 complete days before t's UTC day (17-20 coins).
- **Walk.** Monthly origins 2021-10 .. 2026-12 (63). Training rows run from 2021-04-01 with t + 72 h <= the origin (purged), at least 360 rows, OLS. The forecast is h = exp(yhat + s2 / 2) with QLIKE (`macropc.models.qlike`). d = QLIKE(HAR) - QLIKE(HAR + X), and the DM t uses Bartlett lag 24. IS rows must have targets ending by 2026-07-01.
- **Rows** (common to both ids and the baseline):
  - 6,283 stamps 2021-04-01 .. 2026-12-25.
  - Out of sample: E1 (2021-10 .. 2022) 1,371, E2 1,641, E3 2,182, pooled 5,194; HO 532 (2026-07-01 .. 12-25).

## Findings

| item | value |
|---|---|
| funding coins per stamp (OOS) | 18-23 (median 22); first B_f 2021-03-20 |
| AR columns / basket constituents | 17-20 / 16-19; cross-asset AR on 29 cotx futures |
| HAR-RS QLIKE (baseline only) | pooled 0.363; E1 0.359, E2 0.436, E3 0.311; HO 0.317 |
| 72 h basket tail events (< -2 sigma_HAR) | 140 IS (2.7 %), 9 HO: the logistic arm is thin |
| B_f (IS rows) | mean 0.38, sd 0.31, q10 0.00 / q90 0.85; ADF p 3e-6, KPSS p 0.03 (mean-reverting with level shifts; daily lag-1 autocorrelation 0.82) |
| AR1 (IS rows) | mean 0.71, sd 0.09; ADF p 0.006, KPSS p 0.07 (stationary, very persistent: autocorrelation 0.994) |
| cross-asset AR1 | mean 0.30, sd 0.05; ADF p 0.16, KPSS p > 0.10 (ambiguous; an arm only) |
| VIF (HAR terms + B_f + AR1) | 1.8 / 2.0 / 3.4 / 2.4 / **1.14 / 1.06**; corr(B_f, AR1) 0.16 |
| later-read data path (lake Bybit bars and funding on 2026 data) | builds: 5,974 common rows from 2021-07-13, 532 in 2026H2 |

**RB-1 (all exact).**

- MACROPC's HAR losses were recomputed from frozen `macropc.data` / `macropc.models`. They come out as pooled 0.32640 on 114 months, E1 0.4790 (48), E2 0.2154 (66) and HO 0.1565 (5), with a maximum absolute difference of 0 against `data/research/macropc/res.json`.
- BTCNQ2's roll rows were recomputed from frozen `btcnq2.data.daily`: 217 BTC_F and 72 NQ_F rows of 2,267 pairs, as printed.
- The card's thresholds `challenge.FUND_PCT_HI / LO` are 0.90 / 0.10.
- The registry label `macro_models` (MACROPC's) maps to ledger family FORECAST with `ledger.family_of` on an origin copy. n_trials is FORECAST 1,776, PROGRAM 14,135.

## PS-1(d): the bare DM rule is miscalibrated; the registered lines are the null's own quantiles

For each id, the DM t of the real design was recomputed with the candidate replaced by no-signal regressors, in four families:

- every circular shift of the regressor by at least 1 year, in 10-day steps (137 worlds);
- 300 AAFT surrogates, which keep the real distribution and autocorrelation;
- 200 i.i.d. shuffles;
- for ABSORB, 100 Forbes-Rigobon worlds. These give AR1 from synthetic daily returns built from the real EWMA volatility, a constant IS correlation matrix and Student-t(4) shocks.

A fifth family is TFMRV's **equal-accuracy pairs**: d between HAR + x_a and HAR + x_b for disjoint pairs of AAFT and shift worlds. These have equal expected loss by symmetry and keep the real loss dependence (218 pairs).

| id | family | pooled t q05 / q50 / q95 | bare +-1.645: false supports / contradictions |
|---|---|---|---|
| FUNDBR | shift | -2.45 / -0.95 / 0.46 | 0.7 % / **21.2 %** |
| FUNDBR | AAFT | -2.07 / -0.73 / 0.89 | 0.0 % / **15.3 %** |
| FUNDBR | shuffle | -2.04 / -0.60 / 0.89 | 1.5 % / 13.0 % |
| FUNDBR | equal-accuracy | -1.39 / +0.07 / 1.37 | 2.8 % / 1.4 % |
| ABSORB | shift | -2.50 / -0.78 / 0.71 | 3.6 % / **23.4 %** |
| ABSORB | AAFT | -2.10 / -0.67 / 0.94 | 0.3 % / 12.7 % |
| ABSORB | shuffle | -2.09 / -0.75 / 0.95 | 0.0 % / 12.5 % |
| ABSORB | Forbes-Rigobon | -2.59 / -1.09 / 0.60 | 0.0 % / **21.0 %** |
| ABSORB | equal-accuracy | -1.55 / -0.05 / 1.63 | 5.0 % / 4.6 % |

- **Reading the table.**
  - As in MACROPC, a nested no-signal regressor's DM t is centred near -0.6 to -1.1: it pays estimation noise. The bare rule therefore falsely contradicts 12-23 % of null worlds.
  - The no-signal families' q95 (0.46-0.95) would pass an equal-accuracy challenger far more than 5 % of the time (TFMRV's lesson).
  - **Registered lines = the widest q95 / q05 over all families.** The pass line comes from the equal-accuracy pairs, and the contradiction line from the shift or Forbes-Rigobon worlds.
- **The Forbes-Rigobon check.**
  - A constant-correlation world with the real volatility gives no gain: its centre is -1.09, the most negative of all families.
  - 'AR is volatility in disguise' would therefore show up as no gain, not as a false pass. The family stays in the lines.

| line | OSA-FUNDBR-TAIL | OSA-ABSORB-TAIL |
|---|---|---|
| IS pass (pooled, d > 0) | 1.373 | 1.627 |
| IS contradiction (pooled) | -2.448 | -2.594 |
| era contradiction E1 / E2 / E3 | -2.545 / -2.345 / -1.902 | -2.483 / -2.221 / -1.953 |
| HO pass / contradiction | 1.557 / -1.973 | 1.863 / -2.012 |
| 2027 later read (1-year blocks) pass / contradiction | 1.719 / -2.290 | 2.027 / -2.328 |

**Registered-rule null rates** are at most 5.0 % for supports and at most 5.1 % for contradictions in every family, for both ids and both segments.

## IP-1 power (planted worlds; DCHK22 haircut 0.5)

The planted regressor is x = rho z(u) + sqrt(1 - rho^2) z(AAFT surrogate), with u the target's full-sample HAR-RS residual. It is a regressor with partial correlation about rho, and 100 worlds were run per rho.

| id | rho | IS power (haircut) | HO alone | 2027 block | mean rel. QLIKE gain |
|---|---|---|---|---|---|
| FUNDBR | 0.05 | 0.05 (0.03) | 0.10 | 0.04 | -0.0002 |
| FUNDBR | 0.10 | 0.29 (0.15) | 0.18 | 0.12 | +0.005 |
| FUNDBR | 0.20 | 0.76 (0.38) | 0.37 | 0.30 | +0.017 |
| ABSORB | 0.05 | 0.03 (0.02) | 0.06 | 0.05 | -0.002 |
| ABSORB | 0.10 | 0.08 (0.04) | 0.18 | 0.06 | +0.001 |
| ABSORB | 0.20 | 0.36 (0.18) | 0.16 | 0.15 | +0.012 |

- ABSORB has less power than FUNDBR at the same rho because AR1 is far more persistent (autocorrelation 0.994, against 0.82 for B_f). Its estimation noise is larger, and its effective sample is smaller.
- **Holdout power is below 0.5 for both ids at every rho**, so IP-1 gives later reads OSA-FUNDBR-TAIL-L and OSA-ABSORB-TAIL-L:
  - window: calendar 2027, rebuilt on the lake's Bybit bars and funding, which accrue passively, so nothing needs downloading;
  - read on or after 2028-01-10;
  - 2027 power 0.12-0.30 at rho 0.1-0.2; expected inconclusive.

## Fixes made before registration (disclosed)

1. **The spec's line is replaced.** The spec's "calibrated no-signal line (shift >= 1 year; AAFT)" alone would have been a non-null for a pass (q95 0.46-0.95). The lines add the equal-accuracy pairs and i.i.d. shuffles, and the widest line wins.
2. **The target is now a market-level basket.** The spec's "leave-one-out" basket from SIDEH was replaced by the all-non-BTC equal-weight basket: at market level there is no coin to leave out.
3. **Funding comes from the lake's Bybit table.** Prints use their `known_ts` (the card's venue). Binance funding (FCROWD's history proxy) is an arm.
4. **The walk starts later than the spec.** Origins begin 2021-10 rather than 2021-01: B_f needs 8 coins (2021-03-20) and the walk needs 360 training rows.
5. **Four engineering faults** stopped premise runs before they finished, and each rerun recomputed everything from the same code:
   - a constant series passed to ADF;
   - a read-only array;
   - the cross-asset AR date grid (pandas' microsecond index read as nanoseconds), which first gave a constant cross-asset AR, caught on the first full run and fixed, with a check added (`xasset_cols_ok` now needs sd > 0);
   - an empty-series quantile.

   The primary lines are identical across the two complete runs; only the panel sha changed, through the cross-asset arm column.
6. **Mistake.** One bare interpreter call (`python3 -` with no input, a no-op that exited at once) ran outside the governor while I edited a file. It is recorded in the diary.
