# REALRT premise (D-RRT-P), 2027-01-02

IDEATION-27 (research/ideation/2027-01-02f_candidates.md, commit 9f38253), programme 6 REALRT: section 6 item 8 (TRT-V11-RRBETA-XREG), section 7 row 8 (D-RRT-P), and the section 1 PS-1(d) and RB-1 rows. This premise is committed alone, before registration and before any outcome of the id.

Nothing in it computes REALRT's statistic. No slope of V11's vol-standardised weekly return on the real-rate change was computed for the real alignment, in any IS, HO or period cell, and no arm was computed. The one loading computed is MACRODEC's seen 2021-26 number. It was reproduced and then split by class inside MACRODEC's own design, as section 7 row 8 asks.

- **Code:** `src/ai_trader/research/realrt/` (common, premise, run). run.py is frozen at this commit.
- **Outputs:** `data/research/realrt/premise*.json` and `weeks.parquet`.
- **Tests:** `tests/test_realrt.py` (8 offline tests on synthetic data).
- **Governor:** every Python call ran under it (`--mb 600 --slots light --threads 1 --name realrt`). The build takes 18 s and the null simulation 7 min.
- **Checks:** **20 / 20 pass**.

## 1. Reproductions (RB-1)

| check | stored | reproduced |
|---|---|---|
| V11U OFFICIAL IS Sharpe, 2005-01-04 .. 2026-06-30 | 0.566309 | 0.566309 |
| official stream sha256[:16] | 1392e4c88ee00ff1 | 1392e4c88ee00ff1 |
| V11 net Sharpe / vol, 2010-01 .. 2026-06 | 0.379 / 12.55 % | 0.3789 / 12.555 % |
| futtail/v11_official.parquet (sha16 ad42297d491488d7) vs the engine stream | | max abs diff < 1e-15, no gaps |
| V11VT's engine copy vs fastv11.simulate; per-market P&L sums to the book | | < 1e-12 |
| MACRODEC's nine weekly innovations, recomputed from FRED with macrodec's frozen `innovations` vs `innovations.parquet` | | max abs diff 0.0, NaN pattern equal |
| MACRODEC's factor fit, recomputed (`fit_factor`, 2007-01 .. 2026-06) vs `factor_fit.json` | k 2 | k 2, same members, loadings equal to 1e-10 |
| **MACRODEC D-BOOK-MACROEXPO: v1c futures sleeve on the real-rates PC, 2021-01 .. 2026-06 (278 weeks)** | **+0.2351725547 (HAC t 2.936)** | **+0.2351725547336434 (t 2.9362079546); exact** |
| the same for the crypto sleeve | -0.0274 (t -0.51) | -0.027366 (t -0.507) |

**What MACRODEC's +0.235 is.** It is not a V11-on-DFII10 slope. MACRODEC regressed the v1c futures sleeve's weekly contribution (Mon..Sun weeks, divided by an HL-13-week EWM scale) jointly on two standardised cluster PCs:
- the real-rates PC = (ΔDFII10 + ΔDGS2) / sqrt 2 after standardisation (loadings 0.7071 / 0.7071);
- the risk PC.

It used no ES or breakeven control, and its FRED changes are Friday-close to Friday-close. REALRT's statistic differs in the factor (DFII10 alone, with ES and ΔT10YIE as controls), the stream (V11's official book), the scale (the engine's ex-ante variance), the week (W-FRI engine weeks) and the era (2005-26 rather than 2021-26).

**The seen list** (printed before anything else, as the spec asks):
- `factor_fit.json` keys: clusters, cond, corr, k, labels, largest, linkage, mu, n_fit, names, sd, silhouette, vif.
- MACRODEC's `macroexpo` keys: cond_pcs_IS, cond_raw_IS, members, note, pcs, vif_pcs_IS, vif_raw_IS, x/y_IS_beta_F, x/y_IS_hac_t, x/y_IS_loadings, x/y_roll52_q10_q50_q90.
- The printed rolling 52-week loadings of the futures sleeve on the real-rates PC: q10 / q50 / q90 -0.12 / +0.27 / +0.53.

## 2. Which classes carry the seen loading (2021-26H1, descriptive, MACRODEC's design)

V11's official weekly (Mon..Sun) log return and its class parts were all divided by the same ex-ante scale (macrodec's `week_std`, HL 13 weeks, of V11's weekly total). Each was regressed on the two standardised cluster PCs over MACRODEC's 278 IS weeks. The class loadings sum to the total (0.2633 vs 0.2632).

| class | loading on the real-rates PC | HAC t |
|---|---|---|
| **total (V11 official)** | **+0.263** | 2.96 |
| Bond | **+0.217** | **6.05** |
| FX | +0.072 | 2.51 |
| Metals | +0.013 | 0.83 |
| Equity | +0.008 | 0.19 |
| Crypto | +0.006 | 1.22 |
| Ags | -0.011 | -0.46 |
| OilGas | -0.041 | -1.59 |

V11's weekly total correlates 0.918 with the v1c futures sleeve on these weeks, so the sleeve's +0.235 is V11's +0.263 diluted by the sleeve's own scaling. About 82 % of the seen loading is the bond class. Trend on bonds is short duration when rates have been rising, so it gains when they keep rising. The FX share is the dollar leg.

This is the seen era only. It says nothing about 2005-20, and it is not REALRT's statistic.

## 3. Construction (fixed here, before any outcome)

- **Weeks.** Weeks are the W-FRI periods of the engine's union session grid. t_k is week k's last session.
- **The return.** v_k = V11's official net weekly log return (the sum of log(1 + r) over week k's sessions) / sqrt(h_{k-1} x n_k). h is V11VT's h_daily at the previous week-end close (x' R x / 256, as in VIXST), so the return is in units of the engine's own ex-ante risk.
- **The factor (point in time).** FRED's effective_ts = obs_date + 1 day 00:00 UTC for every row of DFII10, T10YIE, DGS10 and DGS2, and no series has a revised row.
  - The registered x_k = DFII10 as of t_k 00:00 UTC minus DFII10 as of t_{k-1} 00:00 UTC. That is the previous US close, normally Thursday to Thursday, the same convention VIXST registered.
  - A Friday observation becomes known only at Saturday 00:00 UTC, after every market's Friday close. Using it would return data timestamped after the row's as_of. So the Friday-close change is an arm, not the statistic.
  - The cost of this choice is known before any outcome: the two changes correlate 0.773 over IS weeks. For the US markets, the registered change covers four of the week's five days plus the previous Friday. So a true loading is attenuated by roughly a quarter, and the power below is computed on the registered design.
  - Values more than 5 calendar days old are dropped. In IS, 1,087 weeks use a 1-day-old value and 33 a 2-day-old one.
  - Unit check: the week ending 2022-06-03 gives Δ = +0.13 from the table, equal to the manual (obs 2022-06-02) minus (obs 2022-05-26). No observation used is dated on or after its week's end.
- **Controls.** The controls are es_k (ES's weekly log return over the same sessions, from the panel with has_bar; 5 sessions at the median) and ΔT10YIE_k (built as x). Every regressor is divided by its pooled IS sd: ΔDFII10 11.26 bp, ΔT10YIE 8.28 bp, ES 2.45 %. This is a constant, so b reads per real-rate sd and no verdict depends on it. b is computed by Frisch-Waugh (x residualised on [1, es, ΔT10YIE]).
- **Cells.** Cells go by t_k:
  - IS 2005-01-01 .. 2026-06-30;
  - periods P1 2005-09, P2 2010-18, P3 2019-26H1;
  - HO from 2026-07-01 to the last week with a fresh DFII10 (FRED ends 2026-12-03, so the last week ends 2026-12-04).

## 4. Counts and design (no outcome)

| cell | weeks | first / last week end | corr(x, ES) | corr(x, ΔT10YIE) | VIFs (x, ES, ΔT10YIE) | sd x (bp) | sd v | ACF1 x / v |
|---|---|---|---|---|---|---|---|---|
| IS | **1,120** | 2005-01-14 / 2026-06-26 | -0.11 | -0.28 | 1.09 / 1.19 / 1.28 | 11.3 | 1.22 | -0.06 / -0.04 |
| P1 2005-09 | 260 | 2005-01-14 / 2009-12-31 | -0.02 | -0.36 | 1.17 / 1.19 / 1.37 | 13.1 | 1.47 | -0.08 / -0.00 |
| P2 2010-18 | 469 | 2010-01-08 / 2018-12-28 | +0.16 | -0.15 | 1.09 / 1.34 / 1.34 | 9.1 | 1.13 | -0.05 / -0.04 |
| P3 2019-26H1 | 391 | 2019-01-04 / 2026-06-26 | -0.37 | -0.31 | 1.20 / 1.28 / 1.23 | 12.2 | 1.15 | -0.06 / -0.07 |
| HO | 23 | 2026-07-03 / 2026-12-04 | +0.09 | +0.21 | 1.05 / 1.06 / 1.10 | 10.6 | 1.04 | +0.03 / -0.32 |

- **Drops after 2005.** Of the weeks after 2005, the first has no ex-ante variance and three have a stale or missing DFII10 or T10YIE. ES is never missing.
- **Design.** The design is well conditioned (VIFs at most 1.37). The sign of corr(real-rate change, ES) flips across periods: +0.16 in 2010-18 (taper-era rises with equity up), -0.37 in 2019-26 (2022's rises with equity down). That is why ES is a control. A V11 loading on equity would otherwise leak into b with a period-dependent sign.
- **Scale of v.** sd(v) is 1.22 pooled: V11 realises about 1.5x its ex-ante variance on average in these weeks, which is VIXST's level finding.
- **Stationarity (house rule).** ADF rejects a unit root for v, ΔDFII10, ΔT10YIE, ΔDGS10 and ES (p < 1e-20), and KPSS does not reject for any of them (p > 0.10).
- **Ledger.** `ledger.family_of` on origin's trials.yaml gives V11U -> TREND (n_trials 2,051) and DESKAUD -> FORECAST. PROGRAM is 14,189.

## 5. PS-1(d): null simulation of the rule with the real design

**Families (the lines).** Per cell there are four families, each centred:
- **(i) x shifted.** x is circularly shifted against (v, ES, ΔT10YIE) by every admissible s in 104 .. n - 104 weeks (913 shifts in IS; in HO, n/4 .. 3n/4). This keeps both series' autocorrelation and the controls' alignment with v.
- **(ii) planted zero-beta worlds.** v* = C c_hat + e*. Here e is V11's residual after the controls only, re-drawn in 8-week circular blocks from random positions, so it is re-paired with x from a random block. The real design is kept, and b = 0 by construction.
- **(iii) block bootstrap.** The rows (v, x, C) are resampled in 8-week circular blocks, centred on the cell's b.
- **(iv) x block-reordered.** x is cut into 52-week blocks (random phase) whose order is permuted against (v, C). This is today's lesson from VIXST.

Family widths on the real design, in IS, before any pairing of v with x (q025 / q975): shift -0.068 / +0.071, planted -0.077 / +0.077, blockz -0.068 / +0.074. The bootstrap is centred on the real b and is left to the run.

**False rates.** The rule was tested on 500 null worlds of each type, with 400 draws per family inside each world. The world types are:
- x shifted by a random s >= 104 weeks (real v);
- **V11's residual after the controls shifted by s >= 104 weeks** (x and the controls real and aligned);
- x in 52-week blocks reordered.

| rule (support also needs b > 0 in two of three periods) | x shifted: false support / contra | residual shifted | x block-reordered |
|---|---|---|---|
| **widest centred q025 / q975 over the four families (registered)** | **1.8 % / 0.8 %** | **2.6 % / 1.4 %** | **1.2 % / 1.4 %** |
| widest q05 / q95 over the four families | 3.0 / 2.2 | 4.6 / 3.2 | 3.4 / 2.8 |
| widest q05 / q95 over the ideation's three families (i)-(iii) | 3.0 / 2.4 | 4.6 / 3.4 | 3.4 / 3.0 |
| single family, q025 / q975: shift / planted / bootstrap / blockz | 2.0-2.6 / 1.6-2.2 | 3.4-3.6 / 1.8-2.4 | 2.0-2.6 / 1.8-2.2 |
| bare HAC t (Newey-West 4 lags) beyond ±1.96 | 2.8 / 1.6 | 3.6 / 1.8 | 1.6 / 1.8 |

**No miscalibrated rule needed fixing here.** This is unlike VIXST, MACRODEC and CONVX, whose one-sided q05 lines misfired.
- The ideation names 'the widest upper line' without a quantile, and the registered reading is q025 / q975 (today's lesson). It keeps every false rate at or below 2.6 %.
- The q05 / q95 version stays under 5 % but reaches 4.6 % on residual-shifted worlds, so it is not used.
- A slope with four roughly white regressors is easier to calibrate than VIXST's tercile contrast of a persistent state. Even the bare HAC t stays under 4 %.

**Power (IS rule, planted constant β added to the null worlds; β per real-rate sd, in units of v whose sd is 1.22).**

| true β | 0.05 | 0.10 | 0.133 | 0.20 |
|---|---|---|---|---|
| P(support), x-shifted base / residual-shifted base | 0.21 / 0.24 | 0.69 / 0.67 | 0.94 / 0.91 | 1.00 / 1.00 |
| **x 0.5 (DCHK22)** | **0.11 / 0.12** | **0.35 / 0.34** | **0.47 / 0.45** | **0.50 / 0.50** |

The ideation's realistic power of 0.16 assumed an SE of about 0.06. The real design's family widths imply about 0.035-0.04, so the pooled test is better powered than judged, if the trait is stable across periods. A loading confined to one era lowers both the pooled b and the two-of-three clause. That is the trait question itself, and the simulation does not model it.

**HO power (IP-1).** From IS worlds, 23-week windows get HO lines from their own four families (400 draws each). P(b_HO > hi_HO) is 0.01 / 0.03 / 0.04 / 0.06 / 0.06 at β = 0 / 0.05 / 0.10 / 0.133 / 0.20. That is far below 0.5, so a later read is registered (TRT-V11-RRBETA-XREG-L). It is data-failed unless the user refreshes DFII10 and T10YIE past 2026-12-03 (FRED refresh, gap 3).

## 6. What the run computes (frozen in run.py)

- **Statistic.** b per cell with the four families (2,000 draws each) and the widest q025 / q975 lines; the verdicts; the HAC t and the control coefficients as diagnostics.
- **Arms, with no verdict weight:**
  - the Friday-close change;
  - raw log-return slopes;
  - ΔDGS10 with ES;
  - ΔT10YIE with ES;
  - ΔDFII10 with ES only;
  - per class (7);
  - non-overlapping 4-week blocks;
  - ex-2022, ex-2008 and ex-both;
  - b by calendar year;
  - P3 split 2019-20 / 2021-26H1;
  - rolling 156-week b quantiles;
  - **matched placebo splits**: rows rolled by every 4th offset and cut into contiguous pieces of the real period lengths. The real dispersion of the three period b's and the count of positive periods are compared with the placebo distribution (the lesson 'regime splits need matched placebo splits');
  - the v1c sleeves (crypto, futures, book net) on DFII10 with ES and ΔT10YIE, 2021-26H1, on MACRODEC's stored Friday-close innovations (descriptive; 'the crypto sleeve's loading').

## 7. Caveats

- V11 is one replicated manager's rule on yfinance continuous contracts and cash-index proxies (TRENDSR's caveats apply).
- Five other programmes today read V11's streams (VIXST, HLAUD's second panel, MACRODEC, XSFUT, ROBTIME), so their ids are not independent of this one.
- The seen 2021-26 loading sits inside P3. Section 2 shows it is a bond-class loading, so P3's sign is close to known in direction. The id's informative parts are P1 and P2 (2005-18, unprinted) and the pooled b.
- The 2008 real-rate spike (TIPS illiquidity in Q4 2008) sits in P1. The ex-2008 arm reports its weight.
