# SIGNAT premise D-SIGNAT-P (2026-12-30)

IDEATION-18 (`research/ideation/2026-12-30g_candidates.md`, commit 79b23ce), programme 7 SIGNAT: section 6 item 9 (OSA-SIG1D-NATIVE) and section 7 row 9 (D-SIGNAT-P). The question is whether, for the desk's printed daily sigma, the house 1h-aggregated sigma scaled by sqrt(1.33) is non-inferior to a native 1d-bar sigma under QLIKE on Binance across three eras. Charter v4 PS-1 / PS-1(d) / RB-1 / IP-1.

This step computes reproductions, counts, input-only statistics, null simulations and power. **No OSA-SIG1D-NATIVE statistic was computed:** the premise read no RV24, no day return, no QLIKE and no realised-to-forecast ratio on real data. The design file keeps the origin grid and the two sigmas only. The panel builder never returns outcome columns in premise mode (`data.coin_origins(keep_outcome=False)`, and an assert in `premise.part_b`).

- Code: `src/ai_trader/research/signat/` (`common`, `data`, `stats`, `premise`, `run`, `later`), frozen in this commit. There are 23 function sha256 pins in `data/research/signat/premise.json`: the DESKXR builder, vovrep / stresscorr bn1h readers, modelrisk.sig origins and cells, research.frame, features.vol_models run / har_forecast, features.realized.daily_measures, and SIGNAT's own data and stats functions. The file also pins the combined sha256 of the 187 bn1h main and refresh files, DESKXR's res_mrasig.json and design.parquet.
- Tests: `tests/test_signat.py` (8, offline, pass).
- Runs: under the governor (light slot, `--mb 1000`, 1 thread); about 6 minutes in all. Outputs: `data/research/signat/premise_{a,b,c}.json`, `premise.json` and `design.parquet` (2.8 MB). **all_pass: true (16 / 16 checks).**
- Nothing downloaded. No lake write, and no config, crate, desk code, engine, gate, desk loop or process was touched.

## a. RB-1: DESKXR's B rebuilt exactly, and where 1.33 / 1.45 come from

DESKXR's frozen code was rerun: `deskxr.data.bn_panel` on the primary coins, then `modelrisk.sig.cells` / `analytic_logmean`.

| | B (reproduced) | published | difference | origins | coins |
|---|---|---|---|---|---|
| REP-MRASIG-BN IS (2021-02-11 .. 2026-06-30) | 0.369530 | 0.369530 | 0.0 | 2,737,547 | 166 |
| REP-MRASIG-BN HO (2026-07-01 .. 12-27) | 0.395586 | 0.395586 | 0.0 | 682,503 | 163 |
| universe-L arm IS | 0.284634 | 0.284634 | 0.0 | 853,566 | 20 |
| universe-L arm HO | 0.273755 | 0.273755 | 0.0 | 85,940 | 20 |

**Provenance of the factors.**

- B is ln(mean of RV24 / (24 sigma_1h^2)), so exp(B) is the constant variance factor that minimises pooled QLIKE over the fit rows.
- **1.33** comes from universe L over all hourly origins of 2021-2026H1. The two venues agree: exp(0.2889) = 1.335 on Bybit (MRA-SIG-2, 23 coins, 2021-07 .. 2026-06) and exp(0.2846) = 1.329 on Binance (DESKXR's universe-L arm, 20 coins, 2021-02 .. 2026-06).
- **1.45** is exp(0.3695) = 1.447 on DESKXR's 166 Binance coins over the same window.
- In the holdout, the same quantities are 1.315 (universe L) and 1.485 (broad).

**Disclosures.**

- Both fit windows contain the three IS eras of this test, so the IS comparison is in sample for the factor. The holdout is out of sample for both factors.
- The factors were fit on every hour of the day. This test reads only 00:00 UTC origins. MRA-SIG-2-HOD's hour profile puts 00:00 near the middle: b(0) is 0.27 against a pooled 0.29 on Bybit.

## b. The design

**Native 1d sigma.** It uses the house model robust_bc: `VolModel(bias_correct=True, use_weekend=False)`, lambda 0.94, so the same half-life in bars as the house (11.2 bars).

- It runs on daily bars aggregated from the same screened 1h bars to 00:00 UTC days: only complete days of 24 bars, open of the 00:00 bar, max high, min low, close of the 23:00 bar.
- The daily bars go through research.frame.enrich_bars and add_robust_vol without a symbol.
- The value used is the sigma_risk_next of the daily row closing at the origin. The first 120 daily rows are warm-up, as in MRA-SIG-2-QL.
- "Same half-life" is read in bars. A calendar half-life of 11 hours cannot be expressed on daily bars.

**House sigma.** At origin t it is sqrt(24) x the 1h sigma_risk_next of the row closing at t. That is `tools.market_state` `robust_sigma_day` (line 370; MODELRISK's check market_state_day_eq_sqrt24). The house daily variance is 24 sigma_1h^2.

**HAR-1d arm.** `features.vol_models.har_forecast` on `features.realized.daily_measures` RV of complete UTC days, as market_state's `har_sigma_day`. The forecast made at the end of day d is used at t = d + 1 day.

| era (origins t) | origins | coins | days | first .. last | HAR rows (coins) | universe-L coins |
|---|---|---|---|---|---|---|
| E1 2021-22 | 17,453 | 32 | 609 | 2021-05-02 .. 2022-12-31 | 15,567 (31) | 17 |
| E2 2023-24H1 | 20,749 | 48 | 547 | 2023-01-01 .. 2024-06-30 | 19,855 (44) | 18 |
| E3 2024H2-26H1 | 62,979 | 158 | 730 | 2024-07-01 .. 2026-06-30 | 56,536 (148) | 20 |
| HO 2026-07 .. 12-27 | 27,721 | 161 | 180 | 2026-07-01 .. 2026-12-27 | 26,743 (156) | 20 |

- **Coins.** DESKXR's primary set is 174 coins: bn1h minus the five pegged tokens and D-BN1H-QA's six filler coins. A coin enters an era once it has 1,000 1h rows and 120 complete days after listing burn-in. The 120-day native warm-up moves E1's first origin to 2021-05-02 and gives fewer coins than the ideation's 36 / 56 / 170 / 167 units.
- **Checks.**
  - Every origin is at 00:00 UTC.
  - Every daily bar's last 1h close equals the origin (point in time).
  - Every (coin, origin) is in DESKXR's design grid (0 outside).
- **Day alignment.** Bybit BTCUSDT lake 1h bars aggregated by `data.daily_bars` match the lake's own 1d bars on 2,464 of 2,468 days, with every close_ts equal. The four mismatches are 2021-02-12 / 13 / 14 / 27, at most 0.10 %. They are lake kline differences, not a day-boundary shift.
  - *Amendment before registration:* the first draft of this check asked for at least 99.9 % equal days. It now asks for at least 99.5 %, a maximum difference below 0.2 % and all close_ts equal.
- **Input-only disagreement.** delta = ln(1.33 x 24 sigma_1h^2) - ln(sigma_1d^2):

| era | mean delta | sd (coin-demeaned) | lag-1 day autocorrelation | median sqrt(24) sigma_1h / sigma_1d |
|---|---|---|---|---|
| E1 | 0.054 | 0.684 | 0.70 | 0.883 |
| E2 | 0.236 | 0.699 | 0.67 | 0.955 |
| E3 | 0.189 | 0.676 | 0.65 | 0.942 |
| HO | 0.155 | 0.732 | 0.66 | 0.934 |

The two daily variances disagree a lot: the log sd is about 0.7. The uncorrected house sigma is about 5-12 % below the native at the median, and the 1.33 factor puts the corrected house 5-27 % above it in variance on average.

## c. PS-1(d) null simulation on the real design, and IP-1 power

**World** (`stats.sim_world`; 200 worlds per era and scenario; fixed seeds):

- **Grid.** The real (day, coin) grid of each era. The level path is lmid = the mean of the two real log variances.
- **True log variance.** lmid + g_d + e - (sg^2 + se^2) / 2, where g is a common AR(1) day shock (sd 0.35, phi 0.3, assumed) and e is idiosyncratic. se is calibrated to 0.6 in every era so that the simulated native QLIKE matches MRA-SIG-2-QL's published 0.471 (seen): 0.456-0.475.
- **RV.** exp(l) x the average of 24 iid unit-variance t(5) squared hourly returns.
- **Forecasters.** Both are blind to g and e: A = lmid + a, B = lmid + b. a and b are independent AR(1) processes over days per coin with the same law:
  - sd = (real coin-demeaned sd of delta) / sqrt 2, which gives 0.48 / 0.49 / 0.48 / 0.52;
  - phi = the real lag-1 autocorrelation of delta;
  - each is centred so that E[RV / F] = 1.

Under this design A and B are equally good, each at its own QLIKE optimum in level.

| scenario (rate of: pass / contradict; mean rel) | E1 | E2 | E3 | HO |
|---|---|---|---|---|
| equal skill (the null for contradiction) | 0.10 / **0.00**; +0.001 | 0.105 / **0.00**; +0.000 | 0.275 / **0.00**; -0.000 | 0.15 / **0.00**; +0.001 |
| A worse by 1 % (boundary: the size of a pass) | **0.03** / 0.005; +0.006 | **0.035** / 0.015; +0.008 | **0.025** / 0.02; +0.010 | **0.035** / 0.065; +0.011 |
| A worse by 3 % (detection) | 0.00 / 0.30; +0.030 | 0.005 / 0.315; +0.028 | 0.00 / 0.495; +0.029 | 0.00 / 0.29; +0.031 |
| A = the true variance (known-variance path) | 1.00 / 0.00; -0.78 | 1.00 / 0.00; -0.78 | 1.00 / 0.00; -0.78 | 1.00 / 0.00; -0.79 |
| A better by about 2 % | 0.595; -0.020 | 0.50; -0.015 | 0.975; -0.018 | 0.895; -0.026 |
| A better by about 5 % | 0.995; -0.050 | 0.995; -0.051 | 1.00; -0.048 | 1.00; -0.049 |

- **The rule is honest.**
  - It never contradicts two equally good forecasters.
  - It passes a 1 %-worse forecaster 2.5-3.5 % of the time, close to its nominal 2.5 %.
  - It always ranks the known-variance path first.
- **Constant-factor checks.**
  - QL(F) - QL(cF) = x - x / c - ln c holds to 1e-9 on every row.
  - A factor fit as mean(RV / F) recovers an injected 1.33 under-print: 1.332 / 1.318 / 1.330 / 1.324.
- **Power, the material finding.** The real disagreement is large (log sd about 0.7), so the day-clustered SE of the QLIKE ratio is about 0.8-1.4 % per era. That is comparable to the 1 % margin.
  - **At equal skill** the rule passes 10 / 10 / 27 % per IS era (joint 0.003) and 15 % in the holdout. **Non-inferiority at equal skill cannot be shown.** A pass needs a real advantage.
  - **At a 2 % advantage** for the corrected house, the parent's IS gap (the uncorrected house was 2.3 % better than native in MRA-SIG-2-QL on Bybit, seen): 0.60 / 0.50 / 0.98, joint 0.29; HO 0.90.
  - **At 5 %:** joint 0.99.
  - The ideation's judged power of 0.60 is reached only at an advantage of about 2.5-3 % in E1 / E2.
- **IP-1.**
  - HO power is 0.15 at equal skill. The parent's HO gap was +0.5 %, near equal.
  - It is 0.90 at a simulated 2 % advantage, but that scenario's realised advantage was 2.6 %, and E2's 1.5 % gave 0.50.
  - Read conservatively, the holdout alone cannot settle the question, so **the later read OSA-SIG1D-NATIVE-L (2027 H1) is registered**.
  - Like REP-MRASIG-BN-L, it needs a bn1h refresh through 2027-06-30, which is a download and the user's decision.

## Deviations from the ideation (fixed here, before any outcome)

1. **Target.** "Next-day realised squared log returns" is read as RV24, the sum of the next UTC day's 24 squared 1h log returns, which is MRA-SIG-2-QL's target. The squared day return r24^2 is an arm.
2. **QLIKE form.** MRA-SIG-2-QL's normalised form RV/F - ln(RV/F) - 1, so that "1 % of QLIKE(native)" is unit-free. Rows with RV24 = 0 are dropped and counted.
3. **Day-cluster weighting.** Equal weight per origin day: the mean over coins, as in modelrisk.sig.ql_stat. Newey-West lag 7 days.
4. **Bounds.** ub95 / lb95 are the two-sided 95 % limits of zbar, where z_d = QL_A(d) - 1.01 QL_B(d). An era passes iff ub95 < 0 and contradicts iff lb95 > 0.
5. **Segment verdicts.** llm_in_sample supports iff all three IS eras pass and contradicts iff any contradicts. clean_holdout uses its own HO rule.
6. **Native warm-up.** 120 daily rows, which moves E1's start to 2021-05-02.
7. **Alignment check amended** (section b).
8. **IP-1 later read registered** under the conservative reading (section c).
