# DISCX premise D-DISCX-P: index futures' overnight trading as the stand-in for stock-perp gap discovery (clocks, QA, reproductions, null simulations, power)

IDEATION-18 2026-12-30g (research/ideation/2026-12-30g_candidates.md, commit 79b23ce), programme 1 DISCX, charter v4. This is the premise step only, committed alone before the registration. It computed no regression or co-movement of an ETF gap on a futures move, no residual G, and no Monday-versus-Tuesday-Friday R^2. It read the futures moves f on their own as simulator designs, the ES / NQ 09:00-09:30 ET moves on the 5m files for the R^2 ceiling, NVDA's intraday oc^2 on its own as the denominator design of the G simulator, and ETF prices only for clocks, raw-versus-1h QA and counts. The RB-1 reproduction re-ran TFALLOW's published QQQ / QQQUSDT numbers. Code: src/ai_trader/research/discx/ (common, data, stats, premise, later, run, record); tests: tests/test_discx.py (14, offline). Outputs: data/research/discx/ (under 1 MB). Nothing was downloaded. Nothing was written to the lake, config, crates, the engine or desk loops, and no process was started or stopped. SPY / SPYUSDT was never read.

**All 53 of 53 checks pass** (data/research/discx/premise.json).

## 1. Clocks and QA

| item | finding |
|---|---|
| futures files | ES_F 13,737 and NQ_F 13,736 1h bars, 2024-08-01 04:00 .. 2026-12-22 17:00 UTC; the partial bar at the fetch (18:00 UTC) is dropped by the manifest's fetch time |
| TFSESSX D-EXT1H-QA, restated with the tflong 2000-2027 calendar (so the 2027 read can use it) | Removed: the 17:00 ET bars (10 / 9), off-grid early-close bars (24), every bar on a quarterly expiry-week trade date (50 dates: the roll splices of the continuous series sit in expiry week, e.g. +97 bp / +263 bp / +185 bp opens on the expiry Fridays of 2024-09, 2024-12 and 2025-03), on the 9 / 10 defect dates and on the 6 early closes. 1,295 / 1,294 bars removed. **Bar-for-bar equal to tfsessx.data.futures_flags**, and the counts and defect timestamps equal TFSESSX's premise_b.json |
| the futures price at an ET time | close of the kept bar opening one hour earlier: F(16:00 ET) = close of the 15:00 ET bar (20:00 / 21:00 UTC close, EDT / EST), F(09:00 ET) = close of the 08:00 ET bar (13:00 / 14:00 UTC close). 396 EDT and 204 EST rows; the mapping holds on every row across five DST switches |
| ETF rows | ext raw 1d official open / close (the registered gap, as TFALLOW): a row on every NYSE day 2024-08 .. 2026-12-21 and none on a holiday; the 2026-12-22 row is partial at the fetch (13:32 ET) and drops out. The 1h files miss exactly the six early closes (no 12:30-13:00 bar) |
| raw 1d open vs the 1h 09:30 open (D-ETFOPEN-QA) | IVV within 1 bp on 209 / 226, 240 / 248 and 117 / 120 days (Y1 / Y2 / HO; median 0.0 bp, max 13 bp). QQQ 142 / 226, 203 / 248, 93 / 120 (median 0.3-0.6 bp, p90 1.6-2.7 bp, max 33 bp). Raw close vs the 15:30 bar's close: median 0.6-0.9 bp |
| ex-dividend days | from the steps of ln(adj_close / close) in the ext 1d file itself, equal to tflong.data.ex_div_steps for both ETFs. IVV: ten dates, 8 of them Tuesday-Friday rows (3 / 3 / 2 removed from the registered rows); QQQ: all on Mondays or post-holiday days |
| half days and holidays | early closes 2024-11-29, 2024-12-24, 2025-07-03, 2025-11-28, 2025-12-24, 2026-11-27 are excluded futures trade dates, so no usable row has an early close on either side (check) |
| futures halts / missing Globex hours | among QA-passed rows, 20 per pair have fewer kept bars in the overnight window than Globex hours: 15 post-holiday rows (CME holiday schedules) and 5 Mondays whose Sunday-evening bars are missing in the yfinance file (2025-07-14, 07-28, 10-06, 2026-04-20, 05-04). No Tuesday-Friday row is short. Both endpoint prices exist on all of them (reported arm) |

**Usable rows (Tuesday-Friday after one night, futures QA passed, ex-dividend days out), pooled IVV / QQQ:**

| segment | ETF dates | days | rows | Mondays | NVDA days with b_hat |
|---|---|---|---|---|---|
| Y1 (llm_in_sample) | 2024-08-02 .. 2025-06-30 | 154 | 307 | 33 | 122 (b_hat needs 40 usable NQ returns, so from 2024-10) |
| Y2 (llm_in_sample) | 2025-07-01 .. 2026-06-30 | 177 | 354 | 37 | 177 |
| HO (clean_holdout) | 2026-07-01 .. 2026-12-21 | 84 | 168 | 17 | 84 |

The ideation's counts (226 / 248 / 121 mornings) were taken before the QA and before Mondays, post-holiday days and ex-dividend days were split out. Expiry weeks cost about 20 rows a year, defect dates and early closes about 10 more. HO has 17 Mondays, below the 30-Monday minimum, so MEC-TFDISC-MON-ES's holdout row is inconclusive by construction (reported).

NVDA's trailing 60-return beta to NQ (open-to-open, ending at the previous NYSE day's open) has medians 2.17 / 1.51 / 1.28 (Y1 / Y2 / HO) and TQQQ's 2.98 / 2.84 / 2.96. These are design inputs known before each morning.

## 2. RB-1

- **TFALLOW MEC-TFPERP-DISC from its frozen code** (tfallow.data.panel / usable, tfallow.stats.ols / residual_g on the lake QQQUSDT 1h bars at TFALLOW's as_of): IS 28 rows b 0.99563, R^2 0.98131, G_res 0.08813; HO 96 rows b 0.98389, R^2 0.96781, G_res 0.14132. All are equal to data/research/tfallow/res_disc.json to 1e-9.
- **TFSESSX's futures QA**: removals bar for bar, and the counts and defect timestamps equal TFSESSX's premise_b.json. The six ext 1h input hashes are unchanged since TFSESSX.
- **Ex-dividend dates** are equal to tflong.data.ex_div_steps on 2024-08 .. 2026-12 for IVV and QQQ.

## 3. The R^2 ceiling (ES / NQ 5m, 2026-10-14 .. 12-22, futures only)

On 38 + 38 weekday days, the 09:00-09:30 ET futures move carries **3.2 %** of the squared previous-close-to-09:30 move (ES 4.4 %, NQ 2.8 %). Its correlation with the move to 09:00 is **-0.35**: the pre-open half hour partly reverses the night. So a perfect tracker's 09:00 price explains R^2 = **0.971** (ES 0.961, NQ 0.974) of the move to 09:30, with slope 1 + beta_u = **0.94**. The ideation expected a ceiling of 0.85-0.95. The ceiling is higher than that, but the expected slope sits 0.06 below 1, which is still well inside [0.85, 1.15]. The ES-NQ correlation of the 09:00-09:30 moves on 38 common days is **rho_day = 0.857**. It becomes the day-level shared shock of the simulator, because the IVV and QQQ rows of a morning are not independent.

## 4. PS-1(d): the registered rules on the real designs

**Simulator** (stats.sim_y_day): g = b f + c s (sqrt(rho) z_day + sqrt(1 - rho) z_row) on the real pooled f of each segment and its real day structure. z is Student-t(4) with unit variance, s is the centred 11-row RMS of f, and c sets the population R^2. Rates come from 300 draws per scenario.

**Design change before registration (REP-TFDISC-ES).** The ideation's rule was day-block bootstrap percentiles: slope 5-95 % inside [0.85, 1.15] and R^2 5th percentile >= 0.70. It passed 8-16 % at the R^2 boundary (b 1, R^2 0.70) and 7-9 % at the slope boundaries. This was the same failure TFALLOW found: under heavy-tailed, vol-clustered noise the bootstrap's R^2 distribution is too narrow. The registered rule is the calibrated design-null rule, TFALLOW's construction with this programme's band, R^2 line and day shock:

- **pass** iff q95(b | 0.85) <= b <= q05(b | 1.15) and R^2 >= max(0.70, q95(R^2 | 0.70));
- **fail** iff R^2 < q05(R^2 | 0.70), b < q05(b | 0.85) or b > q95(b | 1.15).

The thresholds come from 2,000 draws each on the segment's own f, with the slope draws at the observed R^2 clipped to [0.70, 0.98] and median-bias corrected.

| design | rule | boundary pass: (1, 0.70) / (0.85, 0.90) / (1.15, 0.90) / (0.85, 0.97) / (1.15, 0.97) | power at R^2 0.80 / 0.85 / 0.90 / 0.95 / ceiling DGP |
|---|---|---|---|
| Y1 (154 d) | ideation percentile | 0.097 / 0.083 / 0.070 / 0.077 / 0.093 | 0.56 / 0.74 / 0.88 / 0.96 / - |
| Y1 | **registered** | 0.003 / 0.047 / 0.040 / 0.053 / 0.040 | 0.21 / 0.52 / 0.75 / 0.95 / 0.95 |
| Y2 (177 d) | ideation percentile | 0.090 / 0.087 / 0.053 / 0.070 / 0.083 | 0.66 / 0.87 / 0.96 / 0.99 / - |
| Y2 | **registered** | 0.020 / 0.080 / 0.043 / 0.037 / 0.047 | 0.58 / 0.85 / 0.97 / 1.00 / 1.00 |
| HO (84 d) | ideation percentile | 0.150 / 0.060 / 0.053 / 0.050 / 0.090 | 0.61 / 0.80 / 0.92 / 0.99 / - |
| HO | **registered** | 0.013 / 0.057 / 0.017 / 0.067 / 0.073 | 0.42 / 0.69 / 0.88 / 0.99 / 0.99 |
| 2027 H1 proxy | **registered** | 0.007 / 0.083 / 0.030 / 0.053 / 0.033 | 0.41 / 0.69 / 0.88 / 0.99 / 0.98 |

Further simulator results:

- **The ceiling DGP** (g = f + u, with u the 09:00-09:30 drift: slope beta_u -0.06 on f plus t(4) noise at the 5m residual level, day-shared) recovers b 0.94 and R^2 0.974-0.975.
- **Contradictions under H1** (b 1, R^2 0.85): 0 % in every design. At (b 1, R^2 0.5) the rule contradicts 63-80 % of the time, and at (b 0.7, R^2 0.9) 98-100 %.
- **Gaussian iid DGP:** boundary pass 0-0.007.
- **Stress with the DGP's day correlation at 0.98** (calibration still at 0.857): boundary 0.007-0.113. The worst cell is HO / proxy at b 0.85, disclosed.
- **IP-1:** joint IS power is 0.73 at R^2 0.9 and **0.95 under the ceiling DGP**. HO 0.88 / 0.99.
- **The 2027 read** (proxy: the HO design, 84 days against 88 expected): power 0.88 at R^2 0.9; p_success_null = the largest boundary pass, **0.083**.

**MEC-NQDISC-NVDA** (G_res_idio >= 1.5 and lb90 > 1.0; fail ub90 < 1.0). The simulator draws a_d = (G / 6.5) s2_d z_d^2 on NVDA's real oc^2 design, with s2 the centred 11-day mean of oc^2 and z t(4). The day-block bootstrap rule is kept (it is conservative here):

| design | pass at G 1.0 (boundary) | power at G 1.5 / 2.0 / 3.0 | fail at G 0.6 |
|---|---|---|---|
| Y1 (122 d) | 0.010 | 0.24 / 0.72 / 0.98 | 0.63 |
| Y2 (177 d) | 0.003 | 0.29 / 0.86 / 1.00 | 0.82 |
| HO (84 d) | 0.007 | 0.19 / 0.45 / 0.87 | 0.59 |

**IP-1: joint IS power is 0.07 at the pre-stated G 1.5** (the ideation said 0.70) and 0.62 at G 2.0. Under t(4) squared shocks the median G_hat sits about 10 % below G, and the point condition G_hat >= 1.5 binds. The id is registered with this power, and an inconclusive result at G about 1.5 is the expected outcome.

**MEC-TFDISC-MON-ES.** The ideation's week-bootstrap percentile rule passed 13.5-15.5 % at the margin (D = -0.05) on the Y2 design. The registered rule is calibrated: with population R^2_TF = clip(observed R^2_TF, 0.5, 0.97) and R^2_Mon = R^2_TF - 0.05 on the real Monday and Tuesday-Friday designs (sim_y_day), it passes iff D > q95(D*) and fails iff D < q05(D*).

| design | margin pass (0.90 / 0.85; 0.95 / 0.90) | power at equal R^2 0.90 / 0.95 | fail at R^2_Mon 0.75 vs 0.90 |
|---|---|---|---|
| Y1 (33 Mondays) | 0.003 / 0.017 | 0.11 / 0.23 | 0.37 |
| Y2 (37) | 0.007 / 0.020 | 0.09 / 0.45 | 0.41 |
| HO (17; below the 30 minimum) | 0.017 / 0.020 | 0.04 / 0.20 | 0.22 |

**IP-1: joint IS power is 0.01 at R^2 0.90 and about 0.10 at 0.95** (the ideation said 0.45). With 33-37 Mondays the R^2 difference cannot be pinned within 0.05, so an inconclusive result is the expected outcome. The id is registered because its contradiction direction (fail rate 0.37-0.41 when Monday R^2 is 0.15 lower) still informs the Monday allowance.

## 5. Code checks and pins

Ten synthetic checks pass:

- OLS is exact.
- disc_seg supports a clean tracker and contradicts noise and a half slope.
- gres_seg is exact at G 3 (supports) and contradicts at 0.3.
- mon_seg supports equal fits and contradicts a bad Monday.
- The later read refuses before 2027-07-06.
- 53 sha256 pins (discx.later.PINS) are frozen.

The premise also records 13 input sha256 values. tests/test_discx.py adds 14 offline tests.

## 6. Mistakes and fixes (before registration; no target statistic involved)

- **The ideation's percentile bootstrap rules were anti-conservative** (R^2 boundary 8-16 %; Monday margin 13.5-15.5 %). Both were replaced by calibrated design-null rules before registration. The day-level shock was added to the simulator because the IVV and QQQ rows of a morning share the 09:00-09:30 drift.
- **Two coverage checks were corrected after their first run.** The NVDA-days threshold was lowered from 150 to 100, because b_hat needs 40 usable NQ returns and NQ 1h starts 2024-08-01. The TFSESSX count comparison had read a list as a count. Both are coverage checks, not targets.
- **The run code was smoke-tested on permuted gaps** (g shuffled across rows, g_res recomputed from the shuffled g, outputs to smoke_*.json). No statistic on real pairs was produced.
