# HOLOPT premise (D-HOLOPT-P): holiday rows, reproductions and a real-design null for BTC option prices on NYSE holidays

2027-01-01. IDEATION-21 2027-01-01a (commit eb92584) programme 1, charter v4. Code `src/ai_trader/research/holopt/` (common, stats, premise, run, later), outputs `data/research/holopt/` (premise*.json, pins_later.json; 0.1 MB), tests `tests/test_holopt.py` (10, offline, pass). Every job ran under the governor (light slot, 600 MB, 1 thread; peak 365 MB). **20 / 20 checks pass (all_pass true).** Committed alone, before registration and before any holiday's implied variance, lev, RV_08 or g was computed. The option files (data/research/options*, opx, deribit_ticks) were not opened. The RB-1 re-pricing read only the OPTW2 / SVIX fits derived from them, as OPTREL's build and ETHOPT's premise did.

**Timing (disclosed).** The ideation dates HOLOPT from 2027-01-02 01:30 UTC, outside the BiG360 nightly window. The desk launched it on 2027-01-01 at about 22:00 UTC. Every job was light: the governor admitted each with 3.6-4.5 GB free, and the largest peak was 365 MB.

## What was built

The holiday list is USHOL's frozen gap rule: weekdays without a QQQ row, up to QQQ's last row on 2026-12-21. From 2020 to 2026 it holds 67 days, and that list equals USHOL's rule-based NYSE list day for day. The 2026-12-22 artefact is not in it, because the list stops at QQQ's last row, and the code refuses it anyway.

Implied variance is OPTREL's row file (`optrel/days_BTC.parquet`, sha256 prefix 724e9f248ba41f96, as the ideation pinned it). Its w1 is the D+1-expiry ATM total implied variance at D 08:00 UTC, which spans D 08:00 to D+1 08:00 and therefore holds the whole US session of D. Matched days follow USHOL's registered rule, `frozen`: same weekday at weeks -4 .. -1 and +1 .. +4, not a holiday, no FOMC statement within 3 days, not a CPI or NFP day. The ideation's parenthetical says "no CPI / NFP / FOMC within 3 days". That wording describes USHOL's `literal` rule, but the ideation names USHOL's frozen rule, and USHOL registered `frozen`. HOLOPT follows the registered rule.

Holidays with an ok w1 row and at least two matched ok rows:

| segment | holidays | usable w1 | w2 with a D+2 expiry | RV_08 / w1 | ETH w1 | fit source |
|---|---|---|---|---|---|---|
| 2020 | 9 | 7 | 0 | 0 (bn1h starts 2021-01-01) | 0 | OPTW2 7 |
| 2021-22 | 18 | 18 | 0 | 18 | 0 | OPTW2 18 |
| 2023-24H1 | 16 | 15 | 11 | 15 | 0 | OPTW2 15 |
| 2024H2-26H1 | 21 | 21 | 20 | 21 | 19 | OPTW2 21 |
| HO (to 2026-12-17) | 3 | 3 | 3 | 3 | 3 | OPTW2 2, OPX every-print 1 (11-26) |

These are the ideation's pilot counts: 61 IS holidays (7 / 18 / 15 / 21) and 3 in HO. Holidays carry about five matched days each. The holiday rows' fit quality looks like the ordinary weekdays' (median RMSE 0.011 / 0.0073 / 0.0059 / 0.0033 against 0.010 / 0.0074 / 0.0051 / 0.0041). One caveat corrects the ideation: only one HO holiday (Thanksgiving, 2026-11-26) falls after 2026-11-13 and uses an OPX every-print fit. The ideation said two; Christmas 2026 falls after O6F's LAST of 2026-12-17.

## RB-1 reproductions

- **OPTREL, five BTC days.** Each event day and its matched days were re-priced from scratch with `o6fomc.build.price_day` on a fresh `Ctx3("BTC")` plus `fix_ext`, stopping at O6F's LAST (ETHOPT's lesson). The days were NFP 2021-06-04, CPI 2023-03-14, CPI 2025-06-11, NFP 2026-12-04 (OPX) and CPI 2026-12-10 (SVIX). All five lev values equal OPTREL's to 0.0 (0.2055, 1.1204, 0.2373, 2.4866, 0.9376). The 31 priced w1 equal the stored rows to 0.0.
- **USHOL, era lr.** Rebuilt from frozen `ushol.run._segs` on `ushol.data.rv_daily`, the era values equal the stored ones to 1e-12: E1 -0.5354 (17 holidays), E2 -0.7833 (16), E3 -0.7142 (21). The registered matched rule is `frozen`.
- **Ledger family.** O6FOMC maps to OPTIONS on origin's trials.yaml (n_trials OPTIONS 1,250, PROGRAM 14,048).

## PS-1(d): the real-design null, and two lines that were too narrow

The spec's design null draws pseudo-holiday sets of ordinary weekdays with the same segment, weekday and month mix, one per holiday, on real values. A key with fewer than 4 days widens to the neighbouring months. Its mean over 20,000 sets gives the pass line (q05), the contradiction line (q95) and per-era lines (q95).

The premise checked those lines on **cluster-shift placebo worlds**, which keep the real design. Each holiday cluster (holidays within 10 days, such as Christmas and New Year) moves by one random shift of ±2 to ±6 weeks. The shift keeps the weekday, the spacing between holidays, the overlapping matched windows and roughly the season. A shift counts only if every moved day is an ordinary day in the same segment with a value. There were 4,000 worlds, and no holiday value was read.

| id | size of the design-null rule on placebo worlds (pass / contradiction) | fix (decided here, before registration) | size after (placebo / design null) |
|---|---|---|---|
| MEC-IEV-USHOL (lev of w1) | 0.020 / **0.133** | contradiction line = the more conservative of the two: 0.0975 -> 0.1285; era lines likewise | pass 0.021 / 0.045, contradiction 0.050 / 0.015 |
| MEC-HOLVRP-BTC (g of RV_08 / w1) | **0.133** / 0.008 | pass line = the more conservative: -0.0839 -> -0.1325; era lines likewise | pass 0.050 / 0.014, contradiction 0.008 / 0.052 |

The independent design null reproduces its own size (0.040 / 0.053 for lev, 0.044 / 0.052 for g), so the problem is not Monte Carlo noise. Placebo worlds shifted near holidays lean one way: positive for lev, negative for g. An iid pseudo-day null does not show this. This is the same failure TSTOP's entry-day bootstrap and USHOL's bare lb90 clause had, and it is fixed the same way, with lines taken from real-design worlds. The rule was set before the check ran: if either size exceeds 0.06, the registered lines become the more conservative of the two null families.

Registered lines:

- lev pass: below -0.0868. lev contradiction: above 0.1285. Era lines (q95): 0.624 / 0.245 / 0.235 / 0.154.
- g pass: below -0.1325. g contradiction: above 0.2588. Era lines: 0.511 / 0.381 / 0.297.
- HO lines, 3 holidays, the more conservative of the two families: lev -0.660 / 0.334, g -0.495 / 0.558. Placebo size 0.050 / 0.045.

**Power (IP-1, placebo worlds plus an injected shift).**

- lev: 0.21 at -0.07 (pricing a third of the US session), 0.38 at -0.10 and 0.91 at -0.20 (full pricing). The spec's placeholder was 0.60.
- g: 0.28 at -0.10, 0.93 at -0.30 and 1.00 at -0.50.
- HO: lev 0.14 at -0.10 and 0.25 at -0.20; g 0.23 at -0.30 and 0.42 at -0.50. Both are below 0.5, so each id gets a 2027 later read. MEC-IEV-USHOL-L is in the spec. **MEC-HOLVRP-BTC-L is added (IP-1; disclosed as an amendment).**

## Mistakes caught before this commit

1. **The first PS-1(d) run gave MEC-HOLVRP-BTC zero power at every effect.** The rule required the 2020 cell, but that cell is empty because bn1h starts in 2021. Fixed: the id's IS cells are E1 / E2 / E3 (`IS_SEGS_ID`). A new check requires power above 0.5 at the largest injected effect, so a rule that cannot pass now fails the premise.
2. **The design-null draws depended on PYTHONHASHSEED.** They iterated over a set of string tuples, so two processes gave lines that differed by about 0.002. Fixed by sorting the keys. Two reruns now give identical lines, and the run uses the premise's lines if its own recomputation ever differs.

## Pins

Code, as sha256[:16] of LF bytes: holopt later fc879ea928ea19a6, stats 2065c23a59454cef, common 48441fb7c248f9f2, ushol/data 975098a5f0b1bb03, optrel/common 96805c66060b5da2, o6fomc/build c13b4c19e1daf78d. Data: QQQ 1283d21a4a8a2cf8, events 6133404fe9cba040, optrel rows 724e9f248ba41f96, ETH rows c7e714b351dbdc65. The later reads' pins are in `data/research/holopt/pins_later.json`.

Nothing was downloaded. There were no lake writes, and no config, crate, desk code, scripts/ops, frozen programme code, engine, gate, desk loop or process was touched.
