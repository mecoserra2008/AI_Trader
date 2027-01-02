# DEADZ premise (D-DEADZ-P), 2027-01-02

IDEATION-26 (research/ideation/2027-01-02e_candidates.md, commit 6f68ac1), programme 8 DEADZ: section 6 items 12 (PH-V11-DEADZ-0509) and 16 (OVL-V11-DEADZ-F), section 7 row 12 (D-DEADZ-P), and the section 1 PS-1(d) and RB-1 rows. This premise is committed alone, before registration. No statistic of PH-V11-DEADZ-0509 was computed on the real forecast-target pairing of 2005-09, no outcome of the dead-zone overlay was computed on 2005-09, and no 2027 number was read. Code: `src/ai_trader/research/deadz/` (common, premise, run, later; run.py, later.py and common.py are frozen at this commit). Tests: `tests/test_deadz.py` (10 offline). Outputs: `data/research/deadz/` (under 1 MB). Every Python call ran under the governor (`--mb 700 --slots light --threads 1 --name deadz`); the heaviest step peaked at 594 MB. **Checks: 17 / 17 pass.**

## 1. Reproductions (RB-1)

| check | stored | reproduced |
|---|---|---|
| V11U OFFICIAL IS Sharpe, 2005-01-04 .. 2026-06-30 | 0.566309 | 0.566309 |
| official stream sha256[:16] | 1392e4c88ee00ff1 | 1392e4c88ee00ff1 |
| V11SIG panel file sha256[:16] | bbba91f754cd5876 | bbba91f754cd5876 |
| V11SIG's dead-zone bin, IS [0, 5): per unit of SIGNAL (frozen resp_bins vs res.json) | -0.006472565937 on 9,277 | -0.006472565937 on 9,277 (exact) |
| V11SIG's dead-zone bin, IS level (mean signed z; res.json) | -0.016654 | -0.016654 (exact; printed -0.017) |
| FUTHZ's XS 12-1 IS slope (code check, xsfut.premise.futhz_xs_b vs res_tsm.json) | +0.01733 | +0.01733 (exact) |

Date units are nanoseconds on both the forecast and target-date arrays (V11SIG's microsecond bug cannot recur here). The panel has 1,408 W-FRI weeks from 2000-01-07 to 2026-12-22. The 2005-09 cell (V11SIG's PRE: forecast week in 2005-01-01 .. 2009-12-31, target week ending before 2010-01-01) has **260 weeks**, the first on 2005-01-07 and the last target week ending 2009-12-31. It shares no week with IS (859) or HO (25).

## 2. D-DEADZ-P counts (forecasts and positions only)

| 2005-09 market-weeks | (0, 5) | [5, 10) | [10, 15) | [15, 20] |
|---|---|---|---|---|
| forecast only (the ideation's pilot counted 2,389 / 2,376 with a slightly different edge) | 2,376 | 2,360 | 1,700 | 2,198 |
| forecast and target | 2,359 | 2,330 | 1,687 | 2,181 |
| **forecast and demeaned target (the registered statistic)** | **1,838** | 1,783 | 1,259 | 1,608 |

No market-week has S exactly 0. The mean |S| in the bin is 2.54. The median number of live markets per week is 38.

**Finding 1: the registered target loses 2005.** The demeaned target needs 52 earlier finite targets of the same market (V11SIG's drift arm, verbatim). The engine's universe starts in 2005, so the first demeaned week is 2006-01-06 and the dead-zone bin holds 0 / 193 / 487 / 478 / 680 market-weeks in 2005 / 2006 / 2007 / 2008 / 2009: 1,838 in all, not the ideation's 2,389. By class: Ags 467, FX 377, Equity 351, Bond 287, Metals 212, OilGas 144, Crypto 0. I kept V11SIG's construction, because the spec names it as the primary, and the run reports the raw (not demeaned) target on all 2,359 market-weeks as an arm.

**Finding 2: the dead zone does not cut turnover.** From the position paths alone (V11's run and a run with |SIGNAL| < 5 set to 0 on 2005-09; no P&L read):

| 2005-09 | value |
|---|---|
| share of in-universe market-days with \|SIGNAL\| < 5 | 27.6 % |
| share of held market-days with \|SIGNAL\| < 5 | 27.4 % |
| share of V11's gross risk (\|N\| x contract vol) held on those days | **6.1 %** |
| share of V11's traded risk (\|dN\| x contract vol) traded on those days | 24.9 % |
| traded risk, flattened run / V11 | **1.018** |
| gross risk, flattened run / V11 | 0.954 |

On IS 2010-26H1, for reference, 25.2 % of market-days sit in the dead zone and 27.1 % of V11's traded risk is traded on them. Flattening removes small positions (about 5 % of gross risk), but a market whose forecast crosses |SIGNAL| = 5 now trades from zero to a full-size position instead of scaling through the band. So traded risk rises by about 2 %. V11SIG's bearing expected the opposite ("flattening would also cut turnover"); this count contradicts that expectation.

**Was any 2005-09 bin printed?** No. V11SIG's res.json and premise files hold no PRE cell in their bins or D, and no report line pairs 2005-09 with a dead-zone or [0, 5) number. The ideation's claim that the bin was never printed holds.

## 3. PH-V11-DEADZ-0509: null families, lines and the fix made before registration

M is the mean of sign(S) x (z - mu) over the 2005-09 market-weeks with 0 < |S| < 5, where mu is the market's trailing 260-week mean target. There are five families, 1,000 worlds each, and every world passes through the registered pipeline (a world that changes z is demeaned by its own trailing mean):

| family (2005-09) | q05 | median | q95 | sd |
|---|---|---|---|---|
| shifted-signal (each market's forecast shifted >= 52 of its own valid weeks) | -0.0495 | -0.0046 | +0.0393 | 0.027 |
| common-shift (one lag for all markets, along the **live** weeks) | -0.0611 | -0.0049 | +0.0513 | 0.034 |
| forecast-shuffle within market | -0.0510 | -0.0051 | +0.0407 | 0.028 |
| sign-randomised (one sign per 13-week block, all markets) | -0.0548 | +0.0001 | +0.0568 | 0.034 |
| planted-linear (common-shift + 0.004 x S') | -0.0544 | -0.0053 | +0.0521 | 0.032 |

**The noise is large next to the lead.** One world's M has an sd of about 0.03, against V11SIG's seen IS level of -0.017. The families without timing information sit about -0.005 below zero even after demeaning. This is a remnant of the drift bias V11SIG found, so the centred families matter. In planted-linear worlds the demeaning absorbs most of a persistent forecast's planted response (median -0.005 instead of about +0.010), because a persistent S leaks into the trailing mean.

**Design choice (disclosed): common shifts roll the live weeks only.** V11SIG's shift_common rolled the whole 1,408-week grid, whose 2000-04 rows hold no forecast. For the 2005-09 window, about a fifth of the lags would then have dropped the cell's pairs.

**Fix 1 (before registration): the support line is the widest q025.** With the widest q05 (-0.0611), the common-shift family's held-out false support was **6.7 %** (lines from the other four families). With the widest q025 the registered lines are **lo -0.0667 / hi +0.0574**. Held-out false support is now <= 4.2 % for every family and false contradiction <= 4.9 % (sign family); on the registered lines themselves, support <= 2.5 % and contradiction <= 4.9 %. At the run, each line is widened by two centred run-time families (the week-block and market bootstraps, 2,000 draws each, at q025 / q95).

**Naive rules (never the rule).** 'M < 0' alone falsely supports in 50-57 % of worlds. A week-block-bootstrap-only line on planted-linear worlds fired in 5 % (60 worlds).

**Power (IP-1).** Planted dead-zone worlds use common-shift forecasts plus -c x sign(S') in the bin. The 'with boot' column uses 60 worlds, each with its own bootstraps:

| planted c (weekly z) | M median | supports (fixed lines) | with boot | x 0.5 (DCHK22) |
|---|---|---|---|---|
| 0.0085 (half V11SIG's seen level) | -0.017 | 0.08 | 0.08 | 0.04 |
| **0.017 (V11SIG's seen IS level)** | -0.024 | 0.10 | 0.08 | **0.04** |
| 0.034 (twice) | -0.044 | 0.23 | 0.17 | 0.08 |
| the same with a planted linear 0.004 x S elsewhere | -0.005 / -0.015 / -0.032 | 0.05 / 0.07 / 0.14 | 0.08 / 0.03 / 0.13 | 0.02-0.07 |

**The realistic power is 0.02-0.08 after the haircut, not the ideation's 0.30.** On 1,838 market-weeks, a true dead-zone loss the size of the seen IS level is found about once in 25. A null here will mean 'no evidence', not 'no dead zone'.

## 4. OVL-V11-DEADZ-F: the forward feed, and two fixes

**Feed.** The trendsr.forward producer's merged cache (v11hrp.later.setup_forward) holds V11's official 46 markets from 2000-01-03 to 2027-01-01. Every market has a bar on or after 2026-12-24. V11 on the forward engine correlates 0.999994 with the frozen official stream on 5,657 sessions to 2026-12-22 (max daily difference 0.0018, from yfinance revisions). The desk loop trendsr_fwd extends the cache daily at about 23:15 UTC, so **the feed is passive**. It needs no option fits, DVOL or CFTC data. Its one 2027 row was counted, not read. (Yfinance printed 'possibly delisted' for CT=F in the 01-01 cycle; the read's data-failed rule requires at least 40 of 46 markets with 200 window bars.)

**Calibration and power on calendar-year proxy windows.** The proxy windows are the 16 years 2010-2025, the lead's own IS years. The flatten mask starts on 2010-01-01, so no 2005-09 overlay outcome was computed. There were 40 random-flatten engine runs with masks shifted within each year and per market, and the paired week bootstrap (1,000 draws):

| line set | held-out false support (mean / max over years) | median hi | power at a true +0.05 / +0.10 / +0.20 Sharpe, x 0.5 |
|---|---|---|---|
| ideation: plain random-flatten (raw) + bootstrap, q95 | **7.2 % / 7.5 %** | +0.60 | 0.001 / 0.002 / 0.009 |
| plain random-flatten + bootstrap, q975 | 4.8 % / 5.0 % | +0.63 | 0.000 / 0.001 / 0.006 |
| risk-matched random-flatten + bootstrap, q95 | 5.6 % / 7.5 % | +0.19 | 0.03 / 0.08 / 0.28 |
| **registered: risk-matched random-flatten + bootstrap, q025 / q975** | **3.9 % / 5.0 %** | +0.20 | **0.02 / 0.06 / 0.23** |

**Fix 2 (before registration): the registered random-flatten family is risk-matched.** The ideation's worlds zero out the same share of market-days as the dead zone (27 %) at random timings. That removes about a quarter of V11's gross risk, where the dead zone removes about 5 % (finding 2). Their Sharpe perturbation has an sd of 0.27 per year, against the bootstrap's 0.07, and their year medians swing from -0.12 to +0.48. With them in the widest line, the read has power below 0.01 even at a true +0.2 Sharpe, which is an unfalsifiable test. The registered worlds keep each market's shifted mask, with the same touched share and run structure, but scale the shifted cells by 1 - rho_k, so that they remove the same |SIGNAL| mass as the real dead zone. Only the timing is unrelated to forecast weakness. Their sd is 0.06 per year. The plain random-flatten worlds stay as a reported arm with their own lines ('does the dead zone beat zeroing the same share at random?').

**Fix 3: q025 / q975.** At q95 the plain family's held-out false support was 7.2 % and the risk-matched family's 5.6 %; at q975 they are 4.8 % and 3.9 % (max 5.0 %).

**Seen (disclosed): the IS years.** Both families' worlds have positive medians (risk-matched: median of year medians +0.074; above zero in 84 % of worlds). Trimming any 5 % of V11's forecast mass at random raised the weekly Sharpe in most IS years, so a naive 'D > 0' rule would pass most of the time. In none of the 16 IS years did the real dead zone's D exceed its year's registered hi. The real-D share above hi (0 / 16) is an in-sample upper bound on the forward power, and it is zero. The per-year D are stored in premise_fwd.json. They are outcomes of the seen lead in its own IS era, not of a registered cell.

**Power of OVL-V11-DEADZ-F:** 0.02 / 0.06 / 0.23 at a true +0.05 / +0.10 / +0.20 Sharpe after the haircut (the ideation said 0.10), and 0 as an in-sample upper bound.

## 5. What this means for registration

- PH-V11-DEADZ-0509 is registered with the q025 support line. Its realistic power is 0.02-0.08, so its decision value is small: at most, it keeps or drops the forward read's motivation.
- OVL-V11-DEADZ-F is registered with the risk-matched family and q025 / q975 lines (fixes 2 and 3), read on or after 2028-01-15. It is passive (trendsr.forward cache) and needs no user refresh.
- PH-VRP-TREND-F is **not** registered here. CTRPTY registered it at 11860d1 (ledger 42e5d12) while this premise ran. A second registration would duplicate the id.
- The turnover finding (traded risk +1.8 %) already removes one of V11SIG's two reasons for a dead zone.

## 6. Process notes

- The premise ran build, nulls (twice: before and after fix 1; the before-fix file is premise_nulls_before_fix.json), fwd (twice: the first pass had only the plain family, and the names check compared 46 names with the engine's 47 columns including YM), and assemble. It also ran a dry run of run.py's panel code paths on a common-shift world and of overlay_window on the 2012 proxy window (finiteness only).
- A shell command that redirected to an unset variable's path waited on stdin and was stopped. No file was changed by it.
- Nothing was downloaded. No lake, config, crate, desk code, scripts/ops, engine, gate, desk loop, process or other programme's file was touched. CTRPTY's files were read only, to check for the PH-VRP-TREND-F collision.
