# VIXST premise (D-VIXCAL-P), 2027-01-02

IDEATION-27 (research/ideation/2027-01-02f_candidates.md, commit 9f38253), programme 5 VIXST: section 6 items 6 (AUD-V11-VIXCAL) and 11 (OVL-V11-VIXSCALE), section 7 row 7 (D-VIXCAL-P). This premise is committed alone, before registration and before any outcome of the two ids. No delta of z across VIX terciles was computed for the real alignment in any IS, HO or period cell. No expanding delta and no scaled V11 stream were computed either. Code: `src/ai_trader/research/vixst/` (common, premise, run; run.py is frozen at this commit). Outputs: `data/research/vixst/premise*.json` and `weeks.parquet` (0.4 MB). Every Python call ran under the governor (`--mb 600 --slots light --threads 1 --name vixst`; peak run time 5 min). Checks: **9 / 9 pass**.

## 1. Reproductions (RB-1)

| check | stored | reproduced |
|---|---|---|
| V11U OFFICIAL IS Sharpe, 2005-01-04 .. 2026-06-30 | 0.566309 | 0.566309 |
| official stream sha256[:16] | 1392e4c88ee00ff1 | 1392e4c88ee00ff1 |
| V11 net Sharpe, 2010-01 .. 2026-06 | 0.379 | 0.3789 |
| V11 realised vol, same window | 12.55 % | 12.555 % |
| AUD-V11-VOLCAL's recorded IS VR5 (2010-26H1) | 0.9659733758 | 0.9659733758 (exact) |
| V11VT's engine copy (`simulate_x`) vs fastv11.simulate | | max abs diff < 1e-12 |
| per-market P&L sums to the book | | < 1e-12 |

The panel ends 2026-12-22 (5,677 official sessions). One engine run takes 0.8 s, so the overlay's random-state family can use full engine runs.

## 2. Construction (fixed here, before any outcome)

- **Weeks.** These are the W-FRI periods of the engine's union session grid. The forecast row t_w is the last session of week w.
- **Target.** target_w = h(t_w) x n_{w+1}. Here h is V11VT's h_daily: x' R x / 256, with x = positions x sigma / NAV at t_w and R = the engine's EWM correlation pairs at t_w. n_{w+1} is the number of sessions in week w+1. This is the engine's own ex-ante variance for the book it holds at the Friday close.
- **Realised.** RV_{w+1} = the sum of squared daily log returns log(1 + r) of V11's official net stream over week w+1. z_w = log(RV_{w+1} / target_w).
- **State (point in time; premise fix 1).** The state is VIXCLS as of t_w 00:00 UTC by FRED effective_ts (effective_ts = obs_date + 1 day for all 9,331 rows). This is the previous US close, normally Thursday. The spec asked for the Friday close. That is same-day information for the five non-North-American markets (HSI, YAP4, FESX9, FDAX9, LFT9): their Friday positions are set before the US close, and their Monday returns begin before it. So the Friday close is kept as an arm (`vix_fri`; it gives the same tercile in 88 % of IS weeks). A VIX value more than 5 days old is dropped (2 weeks after 2005). The tercile is the state's position within its own trailing 156 weekly values (inclusive). The weekly VIX series starts in 1996, so 2005 already has a full window.
- **Cells.** Cells are assigned by the forecast date. IS runs 2005-01-01 .. 2026-06-30, with the target week ending by 2026-06-30. The periods are P1 2005-09, P2 2010-18 and P3 2019-26H1. HO covers forecast dates from 2026-07-01 that have a fresh VIX (FRED ends 2026-12-03, so the last week end is 2026-12-04).

## 3. Counts (state only)

| cell | weeks | top | middle | bottom | VIX median | same tercile as Friday close | same tercile as ES-EWM-vol state |
|---|---|---|---|---|---|---|---|
| IS | 1,120 | 359 | 310 | 451 | 16.7 | 88 % | 72 % |
| P1 2005-09 | 261 | 123 | 44 | 94 | 17.0 | 95 % | 85 % |
| P2 2010-18 | 469 | 97 | 112 | 260 | 15.6 | 86 % | 72 % |
| P3 2019-26H1 | 390 | 139 | 154 | 97 | 18.0 | 88 % | 62 % |
| HO | 23 | 8 | 11 | 4 | 16.5 | 70 % | 48 % |

The terciles are trailing, so the shares are not equal: P2's falling-VIX years are mostly bottom-tercile weeks and P1's 2008 weeks are top. No z is missing after 2005.

**VIX term structure on disk (checked, not assumed).** `data/raw/ext` holds yfinance daily closes of ^VIX (1990-01-02 .. 2026-12-22), ^VIX3M (2006-07-17 .. 2026-12-22), ^VIX9D (2011-01-03 .. 2026-12-22) and ^VIX6M (2008-01-02 .. 2026-12-22). None is in FRED. A VIX / VIX3M tercile state (the last close strictly before t_w) labels 885 IS weeks: P1 26, P2 469, P3 390, HO 23. It agrees with the VIX tercile 42 % of the time. It is registered as an arm. ^VIX on disk reaches 2026-12-22 while VIXCLS stops at 12-03. The primary stays on FRED as the spec asks, and the yfinance series is not used to lengthen HO.

## 4. Inputs of the null design (outcome-free)

- Standardised daily returns u = log(1 + r) / sqrt(h(t_w)) over IS target weeks (5,546 days) have excess kurtosis 23.9. So the planted worlds use Student-t with nu = 4 + 6 / 23.9 = 4.25.
- z has sd 0.948 and ACF 0.17 / 0.06 / 0.07 / 0.05 / 0.09 / 0.07 / 0.09 at lags 1 / 2 / 4 / 8 / 13 / 26 / 52 weeks. Forecast errors persist, and the persistence has a long tail.
- Stationarity: for z, ADF p 5e-23 and KPSS p 0.03 (mild level drift). For VIX at the week ends, ADF p 9e-8 and KPSS p > 0.10.

## 5. PS-1(d): null simulation of the registered rule with the real design

Null worlds come in three types, 500 of each. In every world the whole rule is re-applied, with the families recomputed inside the world (500 draws each):
- **shiftvix**: the real z with the VIX labels shifted circularly by at least 104 weeks;
- **plant**: calibrated Student-t worlds (z = log of the mean of the week's nu = 4.25 squared innovations, under the real labels);
- **blockz**: the real z cut into 52-week blocks whose order is shuffled, under the real labels.

The false rates (supports / contradicts) are:

| rule | shiftvix | plant | blockz |
|---|---|---|---|
| ideation's three families (shift, planted, 8-week bootstrap), widest q05 / q95 | 2.4 / **7.4 %** | 3.8 / 2.2 % | **5.4** / 4.8 % |
| 8-week block bootstrap alone | 5.2 / **8.8 %** | 4.8 / 5.0 % | **9.4 / 9.0 %** |
| planted Student-t alone | **8.6 / 12.2 %** | 6.2 / 2.4 % | **16.0 / 14.0 %** |
| bare t of the difference (> 1.645) | **7.2 / 12.2 %** | 5.0 / 3.4 % | **13.4 / 13.2 %** |
| four families (+ blockz), widest q05 / q95 | 2.4 / 3.0 % | 3.4 / 2.0 % | 4.0 / 3.8 % |
| **registered: four families, widest q025 / q975** | **1.0 / 1.4 %** | **1.8 / 0.8 %** | **1.4 / 3.0 %** |

**Premise fix 2 (disclosed before registration).** The ideation's rule (three families, one-sided 5 % lines) falsely contradicted 7.4 % of the time on shifted-VIX worlds and falsely supported 5.4 % on block-reordered worlds. The 8-week bootstrap misses z's long-lag persistence, and the planted family ignores it completely. Two changes fix this: (iv) a fourth family, z reordered in 52-week blocks against the real labels, and lines at 2.5 % / 97.5 % of each centred family. The four-family q05 lines came within 4 % but leave little margin (SE about 0.9 % at 500 worlds). On the real z, the family widths at 2.5 / 97.5 % for IS are: shift -0.149 / +0.151 (913 admissible shifts), planted -0.128 / +0.120, blockz -0.195 / +0.186. The bootstrap is centred on the real delta and is computed only at the run. The shift widths per period are P1 ±0.23 (54 shifts), P2 -0.32 / +0.25, P3 -0.18 / +0.22.

## 6. Power (IP-1)

Planted-effect worlds add ±delta/2 to z in top / bottom weeks of a shifted-VIX or block-reordered world (300 each):

| true delta | 0.10 | 0.133 | 0.20 | 0.30 |
|---|---|---|---|---|
| power, shiftvix base | 0.07 | 0.07 | 0.35 | 0.83 |
| power, blockz base | 0.10 | 0.26 | 0.49 | 0.83 |
| after DCHK22's x 0.5 | 0.04-0.05 | 0.04-0.13 | 0.18-0.25 | 0.42 |

No planted-effect world contradicts (at most 0.5 %). At the ideation's effect shrunk by a third (0.133), the realistic power is 0.04-0.13; the ideation assumed 0.13.

**HO.** There are 23 weeks (8 top, 4 bottom). At delta 0.20 / 0.30, P(delta_HO > hi_HO) is 0.02 / 0.02, and it is 0.003 at delta 0. That is below 0.5, so an IP-1 later read AUD-V11-VIXCAL-L is registered. It needs VIXCLS past 2026-12-03 (a FRED refresh, the user's gap 3) and V11's panel past 2026-12-22. It is marked *data-failed unless refreshed (user)*.

**Overlay noise proxy (return level, outcome-free).** V11's 859 weekly log returns (2010-26H1) were reweighted by exp(∓0.10) on random labels (the real labels shifted by at least 104 weeks, so never aligned with the returns). The Sharpe difference has sd 0.019 and centred lines of -0.030 / +0.031. The normal-approximation power at a true gain of 0.03 / 0.06 / 0.10 is 0.49 / 0.94 / 1.00, or 0.24 / 0.47 / 0.50 after the haircut. The registered overlay lines come from full engine runs with random-state scalings plus the paired bootstrap, computed at the run.

## 7. Seen before registration (disclosed)

I saw V11U, V11VT, V11CAP, MACRODEC and DEADZ's reports and recorded numbers, and V11's IS Sharpe, vol and VR5. This premise also showed me z's sd, ACF, stationarity and the kurtosis of u, along with the null-family widths on the real z for shift, planted and blockz and the counts above. **Not computed**: any delta of the real alignment, mean z by tercile in any cell, the 8-week bootstrap of the real pairs, any arm, the expanding delta, or any scaled stream.
