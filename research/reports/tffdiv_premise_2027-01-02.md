# TFFDIV premise D-TFFDIV-P and D-COTR-STEP: the Nasdaq mini TFF series across the 2022 renaming, its steps and quarterly roll pattern, TFFNQ and TFFBTC reproductions, OSA-COTR-BTC without the two Bitcoin steps, and surrogate-calibrated lines for the asset-manager vs leveraged-fund direction rule (2027-01-02)

Programme TFFDIV (IDEATION-23, research/ideation/2027-01-02b_candidates.md, commit 47a6c07: section 6 item 17 DIR-TFF-AMLF-NQ, section 7 items 10-11 D-TFFDIV-P and D-COTR-STEP, section 1 PS-1(d) and RB-1 rows). Premise step only: **no mean return of the rule on the real pairing of positions and NQ_F returns was computed.** The null worlds pair real positions with surrogate returns, surrogate positions with real returns, or both surrogates, so no real-pair statistic enters them.

- **Code.** `src/ai_trader/research/tffdiv/` (common, data, stats, premise, run, later). Pins in `premise.json` (sha256[:16] of LF bytes): common ac31ca45bc3118ad, data 4446c91de08b169d, stats 1bede28437a69bbb, run 50f06af9d90fd420, later 8e0608394d3826ca. Frozen parent code imported read-only: tffnq (the TFF reader, RB-1), tffbtc (aaft, nw_ols, the COTR panel and fit), btcnq2 (closes, expiry rows). Their pins equal their premise.json files, and the run refuses if any pin or input hash changes. Tests: `tests/test_tffdiv.py` (10, offline, pass).
- **Inputs (sha256[:16]).** data/raw/cftc/gpe5-46if.parquet b9ed3da40d4de01e; cotx/raw NQ_F 0b118f5d8cc46be4, ES_F dca6539f292196bc, BTC_F e0276e143b7920ed.
- **Outputs.** `data/research/tffdiv/premise*.json` and `null_pooled_m.json` (0.05 MB, git-ignored). **17 / 17 checks pass.**
- **Scope.** Every job ran under the governor (light slot, `--mb 600`, 1 thread), a minute or two each, at about 02:30 UTC. Nothing was downloaded. No lake, raw, config, crate, desk, engine, gate, loop or process was touched. SPY / SPYUSDT were not read.

## 1. Data on disk (no gap)

| item | value |
|---|---|
| Nasdaq mini TFF (209742) | 1,072 rows 2006-06-13 .. 2026-12-16 under one code: `NASDAQ-100 STOCK INDEX (MINI)` 817 rows to 2022-02-01, then `NASDAQ MINI` 255 rows from 2022-02-08. 1,071 weekly kept, 31 shutdown reports out (FEEDQA), **1,040 used**. Release is at least 2 days after the report |
| E-mini S&P 500 TFF (13874A, arm) | 1,072 rows, the same renaming on the same dates, 1,040 used |
| cotx NQ_F / ES_F daily | 6,630 rows 2000-09-18 .. 2026-12-21 (the 12-22 intraday row is out), one gap over 5 days. BTCNQ2's roll QA marks 210 rows per future (third-Friday expiry rows and the rows after them); their returns count as 0 inside a hold and are skipped by the EWMA sigma |
| signal | s finite from 2007-06-05; decile positions from 2008 |
| trades (4-week hold) | P1 2010-18 464 reports, P2 2019-22 199, P3 2023-26H1 162; HO 20 (entries 2026-07-07 .. 11-17). 190 are before 2010 or purged because their exit falls after the cut |
| **active reports (positions only)** | **IS 250 (P1 123, P2 89, P3 38): 149 long, 101 short. HO 8, all short.** ES arm: IS 203, HO 3 |

**The 2022 renaming is not a break.** The code is the same, the two names meet with a 7-day gap (2022-02-01 to 02-08), and the one-report changes across the join are ordinary (asset managers' net long share -0.024, robust z -0.9; leveraged funds' +0.049, robust z +1.2; ES -1.4 / +0.2).

## 2. Steps and the quarterly roll pattern (positioning only)

- **TFFNQ's step rule** (a one-report share change above 0.20) flags four NQ reports:
  - asset managers' net long share on 2010-01-26 (-0.216): asset-manager shorts went from 48k to 122k-170k contracts for about two months, then reverted;
  - leveraged funds' net long share on 2009-12-22 (+0.244), in the December 2009 expiry week, when leveraged shorts fell from 169k to 81k;
  - the same share on 2016-11-15 (-0.253), the week after the US election, when a pre-election build in leveraged longs unwound;
  - asset managers' long share on 2014-06-24 (+0.21), an expiry week.
- **Persistence check (premise amendment).** A candidate counts as a reporting step only if the 8-report mean after it differs from the 26 reports before it by more than 0.15 with the jump's sign, and reports k+18 .. k+25 still differ by more than 0.10. Only **2009-12-22 (leveraged funds)** passes. It is placed in the positioning surrogates as a fixed jump at its real date. It cannot be told apart from a positioning change using the file alone, and it falls before the IS window, though inside the z156 window until about 2012.
  - The first version of the check used an 8-report base. It flagged the end of a short spike as a step (2016-11-15), which the unit test caught, so the base was widened to 26 reports before registration.
- **No reclassification-like step in NQ.** Nothing here resembles the two CME Bitcoin steps, the 2021-11 futures-ETF launch and the 2024-09 asset-manager drop with a dealer offset. ES: one asset-manager long-share step on 2008-12-22 (arm only).
- **Quarterly roll sawtooth.** Open interest swells in the two roll weeks before each third-Friday expiry and falls about 32 % (NQ) at the first report after it, so the shares move with the quarter.
  - On NQ, asset managers' net long share changes by +0.009 on average in roll-window reports against -0.002 elsewhere, and those changes are twice as variable.
  - This pattern is small in the NQ signal. s has 0.8 % of its spectral power near a 13-week period (ES 3.8 %). NQ positions are active on 26 % of roll-window reports and 29 % of the rest (ES 29 % vs 20 %).
  - What was done: a roll-weeks-out arm, and a null family that shifts positions by whole quarters, keeping the roll phase.

## 3. RB-1 reproductions (frozen code)

| reproduction | result |
|---|---|
| **TFFNQ's two CME Bitcoin steps** (tffnq.data.step_reports on tffnq.data.tff_weekly) | exact: 2021-11-02, 2024-09-17 |
| TFFNQ's stored coverage (premise_a.json) | exact: Bitcoin 428 used; NQ 1,072 raw / 1,040 used; ES 1,072 / 1,040 |
| MEC-TFF-AMTIE's cells (tffnq.run.cells vs res.json) | exact: pooled n 359, b -0.2045, t -0.978; steps out n 333, b +0.1849, t 0.346; HO n 25, b +0.4382, t 0.887 |
| OSA-COTR-BTC's IS fit (tffbtc cotr_panel + cotr_fit vs res_cotr.json) | exact: n 348, beta_c 0.21079, t 3.1070 |
| parent pins | tffnq, tffbtc and btcnq2 unchanged since their premises |

## 4. D-COTR-STEP: OSA-COTR-BTC's in-sample support does not survive the two Bitcoin steps

OSA-COTR-BTC's registered statistic is the partial slope of next-28-day adverse semivariance on asset-manager crowding |z156|, with the HAR-RS controls. It was re-computed on TFFBTC's frozen panel code, which is a replay of a recorded result, not a new verdict. The registered IS pass line is t > 1.783.

| variant | n | beta_c | t | above the line |
|---|---|---|---|---|
| as recorded | 348 | +0.2108 | 3.107 | yes |
| z156 restarted at 2021-11-02 and 2024-09-17 (the frozen panel built on each segment) | 246 | -0.0968 | -0.783 | no |
| step quarters dropped (reports in [step, step + 91 days)) | 322 | +0.1736 | 1.388 | no |
| both (the restart's 52-report burn-in already removes the step quarters) | 246 | -0.0968 | -0.783 | no |

- **The recorded IS support rides on the two positioning steps.** With z restarted, the slope changes sign. With only the 26 step-quarter reports dropped, t falls from 3.11 to 1.39.
- **Bearing.** An SC-2 annotation row for OSA-COTR-BTC is warranted: its IS support should be read as step-driven. That is the desk's or the user's call. This premise records D-COTR-STEP as descriptive and changes no verdict.

## 5. PS-1(d): the rule on real-noise worlds

- **Statistic.** The mean net vol-standardised 4-week return per active report, computed pooled IS and per period.
- **Null families.** Each has 400 worlds, except shift13 (73, the full pool of quarter multiples in [52, 988]).
  - aaft_pos: joint AAFT of the two net long shares, with shared phases and the 2009-12-22 step put back, then z156, s and positions recomputed, against real returns.
  - aaft_y: AAFT of the IS trade-return series (and separately of HO) against real positions. This family keeps NQ's drift and the overlap.
  - aaft_both: both at once.
  - shift13_pos: positions circularly shifted by whole quarters, against real returns.
  - HO adds is_block_y: real HO positions against IS return blocks.

| rule | pooled false pass | period false contradictions | HO false pass |
|---|---|---|---|
| bare HAC t > 1.645 (lag 4) | 2.7-15.0 % | up to 20.5 % (P2) | 7.7-39.5 % |
| a single-family q95 line (e.g. 'surrogates of both series' literally) | 10.5-17.5 % on the other families | | |
| **registered lines: the most conservative quantile over the four families** | **0.0-5.0 %** (IS rule) | contradiction 0.5-5.5 % | 0.5-5.0 % |

- **Lines (mean net, sd units per trade).**

  | cell | pass | contradiction |
  |---|---|---|
  | pooled | 0.210 | -0.158 |
  | P1 | 0.276 | -0.255 |
  | P2 | 0.386 | -0.414 |
  | P3 | 0.540 | -0.492 |
  | HO | 1.055 | -1.133 |

  **aaft_y sets the pooled pass line.** It keeps NQ's positive drift, and real positions are net long (149 / 101), so drift times that imbalance is in the null.
- **Power** (planted mean on active trades; half the worlds use real positions with AAFT returns, half use quarter-shifted positions with real returns):
  - IS joint: 0.21 / 0.56 / 0.86 at 0.10 / 0.20 / 0.30 sd per trade;
  - HO: 0.14 / 0.17 / 0.17 on 8 active trades. That is below 0.5, so IP-1 applies.
- **Later read (IP-1).** DIR-TFF-AMLF-NQ-L reads entries in calendar 2027-28 (about 100 reports, median 30 active). Positions come from one IS block and returns from a disjoint IS block.
  - Lines: 0.597 / -0.494. Sizes after: 5.0 / 5.0 %. The bare HAC rule gives 26 % / 12.5 %.
  - Power: 0.11 / 0.21 / 0.27. This is low, and disclosed.

## 6. Amendments fixed before registration (disclosed)

1. **Lines.** The ideation's 'phase-randomised-surrogate line' becomes the most conservative quantile over four null families. The bare rule and a single-family line were liberal (section 5).
2. **Steps.** TFFNQ's 0.20 rule is kept, with a persistence check against a 26-report base. The persistent step (leveraged funds, 2009-12-22) is placed in the surrogates. The primary z156 is not restarted, because no NQ step has a reclassification signature. Arms cover z restarted at the step and step quarters excluded.
3. **Definitions pinned.**
   - z156 includes the current report (at least 52).
   - Decile thresholds come from the trailing 156 values of s, including the current one (at least 52).
   - Entry is the first NQ_F close dated after the release. Exit is 20 trading rows later.
   - sigma_e is EWMA 0.97 (at least 60 returns). Roll-row returns count as 0 inside a hold; a gap drops the hold.
   - Costs follow COTX: 1 tick + USD 2.50 per side, plus h / 63 rolls of 2 ticks + 2 commissions each.
   - IS trades must exit before 2026-07-01, and periods are set by entry date.
   - Minimum active trades: 100 pooled / 20 per period / 5 HO / 15 later.
4. **Family.** The ideation named TFFBTC's / H-COTR's label COTR, which maps to FORECAST, the volatility-forecast family. A positioning direction rule belongs with COTX's direction rules, so the label is **COTX-TFF**. `ledger.family_of` maps it to **EXTERNAL** (n_trials EXTERNAL 866, PROGRAM 14,109), where it counts as its own tested id, outside COTX's k = 250 component.
5. **IP-1.** DIR-TFF-AMLF-NQ-L covers 2027-28 and is read on or after 2029-02-15. It needs the weekly CFTC TFF refresh and the cotx NQ_F refresh. Both are user decisions; nothing was downloaded.

## 7. Seen before writing (disclosed)

- **COTX (2026-12-22).** Leveraged funds' z156 level was COTX's NQ 'L' and carried no forward return. NQ's vol-adjusted drift was the highest of 28 futures (+0.23 sd per 21 days). The leveraged-funds-alone arm is therefore close to a seen null.
- **TFFNQ and TFFBTC.** All their numbers were seen.
- **This premise** printed share levels by year and position counts by side and period, never a return of the rule.
