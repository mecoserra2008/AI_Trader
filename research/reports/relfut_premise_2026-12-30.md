# RELFUT premise D-RELFUT-P (IDEATION-18 2026-12-30g programme 2, charter v4)

**Status.** Premise only, committed alone before registration. No event-day value was read: every count, null simulation and power figure below uses baseline days, calendars and file QA only. Code `src/ai_trader/research/relfut/` (common, data, design, stats, premise, run, later; frozen at this commit), tests `tests/test_relfut.py` (9, offline, pass), outputs `data/research/relfut/premise*.json`. Every job ran under the governor (light slot, `--mb 600`, 1 thread). **83 / 83 checks pass**. premise.json holds 31 input sha256 pins and 30 function pins.

**Ids.** MEC-RELDAY-ZN (primary: CPI / NFP days on rates futures), REP-FOMCDAY-ZN (FOMC days on rates futures), MEC-RELDAY-FXM (CPI / NFP days on FX and metals futures), MEC-RELDAY-ES (CPI / NFP days on equity index futures), the IP-1 later read MEC-RELDAY-ZN-L (2027 H1), and this premise D-RELFUT-P (descriptive). Family DESKAUD, which origin's `research/ledger/trials.yaml` maps to FORECAST (`ledger.family_of`, checked). The four measured ids are mechanical, prior 0.260 each (charter v4 cap). REP-FOMCDAY-ZN is priced mechanical despite its prefix, because its metric is new.

## 1. RB-1: FOMCX's MEC-FOMCDAY-ETF reproduces exactly

FOMCX's frozen code (`fomcx.design.etf_pairs`, `fomcx.stats.ratio_rule`, same seeds) re-run on today's files gives `res_fomcx.json` exactly. The absolute difference is 0 for RR, lb95 and ub95 in every era, and the event counts match.

| era | pooled IVV / QQQ / DIA / IWM (FOMCX primary) | only IVV | only QQQ | IVV + QQQ pooled (new rows of the seen metric) |
|---|---|---|---|---|
| 2017-21 | 1.0902 (39 meetings) | 1.0492 | 0.7640 | 0.8919 [0.494, 1.473] |
| 2022-25H1 | 2.8292 (28) | 3.3800 | 1.8456 | 2.5992 [0.819, 6.118] |
| 2025H2-26H1 | 0.9701 (8) | 0.9746 | 0.4721 | 0.7004 |
| HO | 5.8824 (4) | 8.8141 | 4.3728 | 6.9393 |

This programme's matching (`relfut.common.prev_same_weekday`) reproduces FOMCX's baseline lists on all 158 IVV / QQQ pairs. Its estimator reproduces FOMCX's RR. Its calendar equals FOMCX's (FOMC dates and the every-event exclusion set).

## 2. Calendar and counts

- **Calendar** (events.parquet; RELGAP D-RELCAL). Every CPI / NFP row is at 08:30 ET, every scheduled FOMC statement at 14:00 ET, and every schedule was known before its release (PIT). CPI and NFP start 2020-01; FOMC starts 2017-02.
- **Release days on NYSE days, per era** (E1 2020-22, E2 2023-25H1, GAP 2025H2-26H1, HO 2026-07-01 .. 12-21):
  - CPI 35 / 30 / 11 / 6 and NFP 35 / 29 / 10 / 6, equal to the ideation's counts.
  - Four Good Friday releases have no futures row and are lost: CPI 2020-04-10, and NFP 2021-04-02, 2023-04-07 and 2026-04-03.
  - NFP 2025-07-03 fell on an early close. It is kept as an event, as in FOMCX, and early closes are never baseline days.
  - The 2025 shutdown releases are as listed: CPI 2025-10-24 and 12-18, NFP 2025-11-20 and 12-16 (GAP era, no verdict weight).
- **FOMC per era** (F1 2017-19, F2 2020-22, F3 2023-25H1, GAP, HO): 24 / 23 / 20 / 8 / 4 scheduled statements. The ideation's 25 / 24 include two unscheduled statements whose ET date is an NYSE day (checked exactly):
  - 2019-10-04 at 17:00 ET, after that day's bar;
  - 2020-03-03 at 10:00 ET.

  **Amendment:** the registered primary uses scheduled statements only, as FOMCX and D2GATE do. The ideation's 'unscheduled excluded' arm becomes the primary. The arm 'with unscheduled bars' maps each unscheduled statement to the first daily bar that contains it: 2019-10-07, 2020-03-03 and 2020-03-16 (the 2020-03-15 Sunday 17:00 statement).
- **Coincidences.** CPI and FOMC fell on the same day on 2020-06-10 and 2024-06-12. These count in both ids; REP-FOMCDAY-ZN has an arm without them. No CPI fell on an NFP day.
- **Design counts** (events / months / pairs; every pair has all 8 baselines):

| id | E1 or F1 | E2 or F2 | F3 | GAP | HO |
|---|---|---|---|---|---|
| MEC-RELDAY-ZN (ZT / ZF / ZN / ZB) | 70 / 36 / 280 | 59 / 30 / 236 | | 21 / 12 / 84 | 12 / 6 / 48 |
| REP-FOMCDAY-ZN | 24 / 24 / 96 | 23 / 23 / 92 | 20 / 20 / 80 | 8 / 8 / 32 | 4 / 4 / 16 |
| MEC-RELDAY-FXM (6E / 6J / 6B / GC / SI) | 70 / 36 / 350 | 59 / 30 / 295 | | 21 / 12 / 105 | 12 / 6 / 60 |
| MEC-RELDAY-ES (ES / NQ / YM / RTY) | 70 / 36 / 280 | 59 / 30 / 236 | | 21 / 12 / 84 | 12 / 6 / 48 |
| arm TLT / IEF | 70 / 36 / 140 | 59 / 30 / 118 | | 21 / 12 / 42 | 12 / 6 / 24 |
| arm CL | 70 / 36 / 70 | 59 / 30 / 59 | | 21 / 12 / 21 | 12 / 6 / 12 |

## 3. File QA and the validity rule (amendment before registration)

- **Files.** Every futures file's last row is 2026-12-22, an intraday snapshot, and is invalid. The 2026-12-21 row carries the 2026-12-18 volume in every file (yfinance), but its prices differ, so it is kept. The last valid futures row is 2026-12-21. The three non-NYSE rows (2023-11-23, 2025-01-09, 2025-07-04) are dropped, and Good Friday has no row.
- **Volume is not a validity signal in these files (amendment).** The first draft dropped volume-0 rows, as FUTCARRY did. That removed real prices, because volume 0 appears on whole-market dates with normal OHLC:
  - 2025-06-05, 2025-06-18 (an FOMC day) and 2025-07-03 (an NFP day), in every futures file;
  - the expiring rates contract in its delivery month, which the yfinance continuous series holds until about the last trading day. Volumes there are in the hundreds, then jump to about 1.8 M on the switch, for example ZN 2025-06-20.

  The registered rule keeps volume-0 rows and drops only rows whose OHLC repeats the previous row, plus non-finite closes. A 'strict QA' arm also drops volume-0 and flat (O = H = L = C) rows, and any return that spans them. Counts since 2016 (volume <= 0 / flat / repeat):

  | file | volume <= 0 / flat / repeat |
  |---|---|
  | ZT | 28 / 89 / 3 |
  | ZF | 20 / 54 / 0 |
  | ZN | 8 / 0 / 0 |
  | ZB | 9 / 1 / 0 |
  | 6E | 8 / 0 / 0 |
  | 6J | 9 / 6 / 0 |
  | 6B | 10 / 5 / 0 |
  | GC | 36 / 82 / 0 |
  | **SI** | **157 / 470 / 0** |
  | ES, NQ, YM | 7 / 0 / 0 |
  | RTY | 9 / 0 / 0 |
  | CL | 7 / 0 / 0 |

  The SI continuous series often prints flat settlement-only rows. The strict arm is the check on that.
- **Returns.** A return is the close-to-close log return over consecutive valid rows, and it is valid only when the previous valid row is the previous NYSE day. z = r / sigma_{t-1}, where sigma is an EWMA of r^2 with span 60 over valid returns strictly before t. The GLM companion is Poisson quasi-likelihood (FOMCX's), not gamma: zero returns occur, with 120 z = 0 days on ZT since 2016.
- **Roll days** (cotx_data.clean_returns roll_conf: a > 4 sigma move not seen in the proxy ETF). Since 2016 there are ZT 11, ZF 2, GC 1, SI 1 and none elsewhere. Exactly one falls on a release day (ZT 2022-04-01, NFP) and none on an FOMC day. The primary keeps roll days, and an arm drops them, as the ideation states.
- **Settle time.** The ES_F daily close is the CME settlement at 16:00 ET (15:00 CT). Against the ext 1h bars (2024-08 .. 2026-12), the bar closing at 16:00 ET has a median absolute difference of 4 ticks, against 15 ticks for 17:00 ET and 32-49 ticks for 15:00 ET and earlier. Per the contract specs, rates and FX settle at 15:00 ET, gold and silver at 13:30 ET, and CL at 14:30 ET. So every 08:30 ET release lies inside the daily bar of every class, and the 14:00 ET FOMC statement lies inside the rates bar (one hour before the settle; the press conference straddles it, and the day-after arm covers the rest).
- **Pre-2020 baselines.** For REP-FOMCDAY-ZN F1, baselines may include CPI / NFP days, because no calendar exists before 2020. That biases F1 toward 1 (disclosed, as FOMCX did).

## 4. PS-1(d): design-null simulations; the registered rule

The design null takes, per event, one of its own 8 baseline dates as a pseudo event against the other 7, pooled over the id's contracts (`fomcx.stats.pseudo_ratio`, 20,000 draws). It uses the real calendar, real fat tails, real vol clustering and the real cross-contract correlation.

- **The ideation's month-block bootstrap rule is miscalibrated.** Under the null it gives false contradictions (ub95 < 1) in 10-21 % of draws for the CPI / NFP ids in the IS eras, 14-23 % for FOMC, and 19-32 % in the holdouts. False passes stay at 1-5 %. This is the same failure FOMCX found.
- **Registered rule (FOMCX's calibrated rule, inherited).**
  - An era passes iff RR >= 1 and RR exceeds the q95 of its own design null at RR 1. It fails iff RR is below the q05 of an independent null draw.
  - The IS row supports iff every IS era passes and contradicts iff some IS era fails. The HO row supports iff the IS row supports and HO passes, and contradicts iff HO fails.
  - The month-block bootstrap bounds (B 2,000) and the GLM are reported beside it.
- **Checks.**
  - Null pass and fail rates are 4.4-5.4 % in every cell, within 5 % plus two Monte Carlo SEs of a difference of two 20,000-draw samples (0.0544). Amendment: the one-sample tolerance (0.0531) was one draw too tight for the later read's proxy cell (0.0538).
  - The null mean is 1.005-1.03 in the IS eras.
  - Injected RR 2 is recovered at 2.01-2.05 in the IS eras.
  - Power increases with RR in every cell.

**Registered thresholds (q95 to pass / q05 to fail):**

| id | E1 / F1 | E2 / F2 | F3 | GAP | HO |
|---|---|---|---|---|---|
| MEC-RELDAY-ZN | 1.505 / 0.627 | 1.363 / 0.718 | | 1.599 / 0.552 | 2.418 / 0.400 |
| REP-FOMCDAY-ZN | 1.557 / 0.583 | 1.906 / 0.467 | 1.746 / 0.518 | 2.047 / 0.388 | 3.770 / 0.248 |
| MEC-RELDAY-FXM | 1.375 / 0.711 | 1.396 / 0.714 | | 2.059 / 0.465 | 1.738 / 0.483 |
| MEC-RELDAY-ES | 1.323 / 0.721 | 1.578 / 0.623 | | 1.805 / 0.476 | 3.555 / 0.355 |

## 5. IP-1 power (calibrated rule, P(pass) at injected RR)

| id | pre-stated RR | per IS era at 1.5 | IS joint at 1.3 / 1.5 / 2 / 3 | HO at 1.5 / 2 / 3 | ideation |
|---|---|---|---|---|---|
| MEC-RELDAY-ZN | 1.5 | 0.46 / 0.66 | 0.10 / **0.31** / 0.81 / 1.00 | 0.16 / 0.27 / 0.55 | 0.40 joint |
| REP-FOMCDAY-ZN | 1.4 | 0.42 / 0.25 / 0.29 | 0.01 / **0.03** / 0.22 / 0.70 | 0.13 / 0.13 / 0.21 | 0.25 |
| MEC-RELDAY-FXM | 1.4 | 0.62 / 0.59 | 0.12 / **0.37** / 0.93 / 1.00 | 0.32 / 0.60 / 0.89 | 0.35 |
| MEC-RELDAY-ES | 1.3 | 0.73 / 0.39 | **0.10** / 0.29 / 0.73 / 0.99 | 0.13 / 0.13 / 0.21 | 0.20 |
| MEC-RELDAY-ZN-L (proxy: 2026 H1 rates, 11 releases) | 1.5 | | | 0.26 / 0.49 / 0.79 | 0.30 |

Bold marks each id's power at its own pre-stated effect. REP-FOMCDAY-ZN's three-era requirement makes it nearly powerless below RR 2, and inconclusive is the likely outcome there, as the ideation said. **IP-1:** MEC-RELDAY-ZN's holdout power at RR 1.5 is 0.16 (< 0.5), so the later read MEC-RELDAY-ZN-L is registered. Its reader (`relfut.later.read`, frozen here) refuses before 2027-07-06. It reads the 2027 H1 CPI / NFP releases on the rates files after a user-approved cotx daily refresh through 2027-06-30 (data gap 2; nothing downloaded).

## 6. TW-1 and what was seen

Fixed here before any event-day value:
- the validity rule;
- span 60;
- 8 / 16 / 4 matching;
- eras;
- the calibrated rule and its seeds (premise.SEEDS);
- B 2,000;
- the arms: raw r^2, roll days dropped, strict QA, per contract, CPI-only / NFP-only, day after, TLT / IEF, FX-only / metals-only / CL, without CPI-coincident FOMC days, with unscheduled bars.

Seen before writing: every FOMCX / RELGAP / FUTPANEL / FUTCARRY number in their reports, and the IVV + QQQ pooled ratios above (new rows of a seen metric). Not computed: any futures event-day value or ratio.
