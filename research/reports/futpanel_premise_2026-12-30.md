# FUTPANEL premise D-FUTPANEL-P (2026-12-30)

Programme FUTPANEL (IDEATION-13, research/ideation/2026-12-30b_candidates.md, programme 2; specs in 855c262) asks five questions of the V11 futures panel: do about 20 economically linked futures log ratios mean-revert at 20 sessions (OSA-FUTRV-AR, primary), is a pair's reversion speed its own trait (TRT-FUTRV-HL), does SIGAUD's sigma-bias trait persist on futures with the V11 sigma (REP-SIGBIAS-FUT), does a range-based log-HAR beat a close-to-close log-HAR and the V11 vol (OSA-FUTVOL-RANGE), and would a z-band spread book earn a place in v1c (MON-FUTRV)? This is the premise step (charter v3 PS-1 / RB-1), committed alone before the registration. The premise checks D-FUTRV-LIST, D-FUT-OHLC and D-FUT-ROLL already ran in IDEATION-13's exact-check block (c2bb962 / 1d032f8); here they are rebuilt with FUTPANEL's own code.

- **Seen before registering:** reproductions, counts of sessions / origins / units, a bad-print scan, synthetic metric checks and synthetic pilot powers, and one comparator contrast (CC-HAR vs the V11 vol, needed for the range forecast's power; see below). **Not computed:** any ratio forecast or Clark-West statistic, any reversion speed or half-life, any sigma-bias b, any range-based forecast or its loss, any spread-book P&L.
- **Inputs (read-only):** TRENDSR's frozen raw cache (trendsr.data.raw_path: trendsr/raw, cotx/raw; ends 2026-12-22), the forward producer's merged cache trendsr/forward/raw, IDEATION-13's D-FUTRV-LIST.json and D-FUT-OHLC.json, SIGAUD's res_sigbias.json.
- **Code:** src/ai_trader/research/futpanel/ (common, data, rv, traits, vol, premise, run, record, later), frozen in this commit. Tests: tests/test_futpanel.py (14, offline).
- **Outputs:** data/research/futpanel/premise.json (git-ignored, 50 KB).
- **Runs:** four premise runs under the governor (light slot, 1 thread, `--mb 1000`, name futpanel); the last one is the record (160 s, peak RSS 549 MB). The first three stopped, failed, or exposed a data problem; the findings are listed in "Fixes before freezing". Nothing was downloaded, and no process, config, crate, engine, lake or forward-producer file was touched.

## RB-1 reproductions (all pass)

| check | result |
|---|---|
| D-FUTRV-LIST rebuilt from `futpanel.data` legs | 19 / 19 spreads equal on first common session, overlap sessions (all / IS / HO), one-leg and both-leg roll days in IS; spread ids and order equal |
| D-FUT-OHLC's pre-set rule (IS inconsistent > 1 % or degenerate > 5 %) | the same 18 markets dropped (6M, BRN, GC, GF, HE, HG, KC, LE, NIY, PA, PL, SI, ZC, ZL, ZM, ZS, ZT, ZW), 29 kept; every share equal (max abs diff 0.0) |
| fastv11 `Pre.sigma` vs an independent `engine.instrument_signals` recomputation (daily_vol_abs x mult x sqrt(252) x FX) | 46 markets, 271,639 values, max relative diff 0.0 |
| SIGAUD's recorded TRT-SIGBIAS partials (comparator, re-read only) | IS 0.3432, HO 0.5116 (reported 0.343 / 0.512) |

## Counts (no outcome)

**Spreads (OSA-FUTRV-AR, MON-FUTRV).**
- All 19 declared spreads are units (>= 60 trained IS origins). The list is the ideation's, unchanged: RB_CL, HO_CL, CRUSH, GC_SI, GC_PL, PL_PA, HG_GC, ZC_ZW, GF_LE, ZT_ZN, ZN_ZB (the two curve spreads hedged with a trailing 252-session beta), ES_NQ, ES_RTY, ES_YM, 6E_6S, 6A_6N, 6E_6B, 6A_6C, NG_CL. Brent-WTI is excluded (settled).
- Origins: the global grid (every 20th session of the legs' union calendar), each spread's last session at or before the grid date, with the window inside the segment.
  - IS: 4,711 trained origins, 237-265 per spread, except ES_RTY (86, RTY from 2017-07).
  - HO: 108 (4-6 per spread).
- Origins on a roll day of either leg are excluded: 5-24 per spread in IS, most for the monthly energy legs (GF_LE 24, NG_CL 22, RB_CL 18).
- Level: the raw front-month log ratio (the economic ratio). Target: the 20-session change of the roll-adjusted legs, so a window that crosses a roll is adjusted by the detected gap. The adjusted level is an arm.

**Pairs (TRT-FUTRV-HL).**
- 157 within-class pairs among the 46 V11 markets: Equity 45, Ags 45, FX 36, Oil and gas 10, Metals 10, Bonds 10, Crypto 1.
- IS units (>= 504 common sessions in each half): 147, on 43 markets. Median common sessions are 2,758 in half 1 and 2,636 in half 2.
- HO units: 157, with only 64 / 58 common sessions in the two 3-month halves.

**Markets (REP-SIGBIAS-FUT).**
- IS units (>= 504 origins in each half): 43, all except BTC, ETH and RTY. By group: Ags 10, FX 9, Equity 9, Energy 5, Metals 5, Rates 5.
- HO units (>= 25 origins in each half): 46, with median origins 44 / 38.

**Markets (OSA-FUTVOL-RANGE).**
- The 29 markets that pass D-FUT-OHLC: 6A, 6B, 6C, 6E, 6J, 6N, 6S, BTC, CL, DX, ES, ETH, FDAX9, FESX9, HO, HSI, LFT9, NG, NQ, RB, RTY, SB, SXF, UB, YAP4, YM, ZB, ZF, ZN.
- YM is not a V11 market; its V11 vol comes from the same engine function (`instrument_signals`).
- Bad bars (inconsistent, h = l, repeated range or bad open) fall back to r^2: 0-4.2 % of IS sessions per market (ZF 4.2 %, UB 3.0 %).

## Bad prints and the training start (check h)

- The scan lists daily roll-cleaned log moves above 0.3 on every market. Two are bad prints, both before 2002:
  - **6J 2001-12-17**: close 0.000783, a decimal error of about 10x. The roll detector then accepted the next day as a roll, so the drop is never reversed: 6J's adjusted index carries a permanent -2.3 log step;
  - **PL 2000-04-25/26**: +0.32, then -0.57.
- The others are real: NG 2003-02 and 2022-01, RB / CL in March-April 2020, SI 2026-01-30 (with PL and PA on the same day), ETH 2022-06, HSI 1987.
- **Rule fixed here:** every fit (AR, TAR, MS-AR, Kalman AR, PCA clusters and loadings, HAR) uses data from **2002-03-01** (`TRAIN0`), which clears both prints and the 22-session HAR window after the 6J print.
- The check passes because no move above 0.5 falls on or after TRAIN0.
- No IS window (from 2005) is touched. HL and SIGBIAS statistics start in 2005, and the V11 sigma's 252-session window has long cleared 2001 by then.

## Forward feed (for the later reads)

- **Equality through 2026-11-30.** Rebuilding from trendsr/forward/raw gives the same spread inputs (daily changes of LA / LB, raw level, beta, roll flags) and the same V11 sigma as the frozen cache on every session to 2026-11-30 (max diff 0.0; 0 roll mismatches).
- **December differs, and only in HO windows ending in late December.** Two causes:
  - the frozen cache's last bar (2026-12-22) is a partial session that the forward cache later revised;
  - roll windows still open at the frozen end are re-decided once later sessions exist. Late roll-flag changes fall on 12-08 .. 12-22 in 11 spreads, and the raw-level difference is at most 0.037 (NG_CL).
- The forward cache ends 2026-12-29. Its last bar is again a partial session; the later reads keep the producer's newest value per date (a disclosed proxy for point-in-time bars).
- **YM is not in the producer's list.** ES_YM therefore has no 2027 origins in OSA-FUTRV-AR-L, and YM no 2027 rows in OSA-FUTVOL-RANGE-L, unless the feed adds it.

## Pilot powers (synthetic; disclosed assumptions)

| id | IS | HO | later read (2027) |
|---|---|---|---|
| OSA-FUTRV-AR (19 independent AR(1) ratios, 1 %/day; half-life 120 / 250 / 500 days) | 1.0 / 1.0 / 1.0 | 0.78 / 0.50 / 0.15 | 0.98 / 0.83 / 0.28 |
| TRT-FUTRV-HL (147 independent pairs; log-kappa sd 0.5 / 1.0; persistent share 1 / 0.5) | 0.45, 0.00 / 1.0, 0.43 | 0.03-0.08 | 0.20, 0.08 / 0.73, 0.20 (IS full period vs 250 sessions) |
| REP-SIGBIAS-FUT (43 markets; true b sd 0.05 / 0.10 / 0.20; share 1 / 0.5) | 0.87, 0.29 / 1.0, 0.68 / 1.0, 0.84 | 0.02-0.17 | 0.23, 0.09 / 0.83, 0.27 / 1.0, 0.61 (IS full vs ~230 origins) |
| OSA-FUTVOL-RANGE (29 markets; true gain 2 / 3 / 5 %; noise scale 1 / 0.5) | — | 0.10 / 0.11 / 0.16; 0.13 / 0.22 / 0.55 | 0.11 / 0.17 / 0.30; 0.22 / 0.18 / 0.63 |

- **Optimistic parts:**
  - the OSA spreads are simulated independently, but real spreads share legs (ES, CL, GC, 6E, 6A) and move together;
  - the HL and SIGBIAS pilots ignore the controls, use Fisher bounds in place of the bootstraps, and treat pairs as independent.
- **The range forecast's pilot** resamples 122 (250)-session blocks of the IS comparator contrast d0 = QLIKE(V11) - QLIKE(CC-HAR). It takes the noise of the GK-vs-CC differential to be that contrast's at scale 1 (conservative) and 0.5. Computing this required CC-HAR and V11 forecasts, so the pooled IS gain of CC-HAR over V11 was seen: **+2.9 %**.

## Decisions taken here (TW-1: from counts and pilots, before any target statistic)

1. **IP-1: four later reads**, all read on or after 2028-01-10 on 2027 data from the forward producer's merged cache. Three more than the ideation listed, because each parent's HO power is below 0.5:

   | later read | design | power |
   |---|---|---|
   | OSA-FUTRV-AR-L | as the ideation specified | 0.28-0.98 |
   | TRT-FUTRV-HL-L | IS full-period kappa vs 2027 kappa | 0.08-0.73 |
   | REP-SIGBIAS-FUT-L | IS full-period b vs 2027 b | 0.09-1.0 |
   | OSA-FUTVOL-RANGE-L | 2027 origins | 0.11-0.63 |

   The trait later reads use the IS full period against 2027, not two 2027 halves: with 6-month halves the pilot power was 0.03-0.6, and one long, precise side roughly doubles it.
2. **OSA-FUTVOL-RANGE is priced as an own-structural forecast, prior 0.10.**
   - **Kind.** The forecaster uses only the market's own daily bars: no second series and no implied input. The comparison is GK-HAR against CC-HAR, two estimators of the same series' variance in one model family, not CC-HAR plus a conditioner. So it is not META3's "X beyond Y's own history" (0.02). The counter-reading is that the intraday range is information the close history cannot hold; under it the cap would be 0.02.
   - **Cap.** The 0.20 cap needs a stated HO power of at least 0.5. The conservative pilot gives 0.11 at a true 3 % gain, so the cap is 0.10. The ideation judged 0.7 on 46 markets.
3. **Universe of the range forecast: the 29 markets that pass D-FUT-OHLC**, as the desk decided (IDEATION-13 decision 6).
4. **MON-FUTRV cost rule.** The book must keep a positive IS net mean at 1.5x the V11 base costs: a cost break-even of at least 1.5x, added to the ideation's three conditions.
5. **TRAIN0 = 2002-03-01** for every fit (check h).

## Fixes before freezing (premise runs 1-4; no target statistic involved)

- **Run 1** stopped on a code error in the pair count (tuples, not strings).
- **Run 2** failed the feed check. It had required equality through the frozen end, but the cache's partial 12-22 bar and its open December roll windows differ; equality is now required through 2026-11-30, and the late differences are listed.
  - Its pilot powers led to two changes: the trait later reads were redesigned (IS full period vs 2027), and OSA-FUTVOL-RANGE-L was added.
- **Run 3** passed every check, but its power step showed the CC-HAR comparator losing 27 % to V11.
  - Per-market losses traced this to 6J alone (mean QLIKE 3.4 against 0.5): the 2001 bad print inflated the Duan smearing factor of every 6J fit.
  - This is where TRAIN0 and check h come from.
- **Run 4** is the record.
