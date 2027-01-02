# EUHOL premise (D-EUHOL-P): a published European holiday calendar, reproductions and real-design null lines

2027-01-02. IDEATION-22 2027-01-02a (commit f450e59), programme 4 (EUHOL), charter v4. Code `src/ai_trader/research/euhol/` (common, stats, premise, run, later; frozen at this commit), tests `tests/test_euhol.py` (10, offline, pass), outputs `data/research/euhol/` (premise*.json, pins_later.json; 0.05 MB). Every job ran under the governor (light slot, `--mb 600`, 1 thread; each under a minute). **34 / 34 checks pass (all_pass true).** This commit lands alone, before registration. No European holiday's RV24, w1 or log ratio was computed: coverage reads value presence and matched counts only, and every null family is built from ordinary weekdays. The option files were not opened; the programme reads OPTREL's built day rows.

## The calendar (part a)

The ideation built its list by hand from the Easter date: Easter Monday, Ascension, Whit Monday, 1 May, the first Monday of May, the last Monday of August and 26 December. The premise first reproduced that list and the pilot's counts exactly: 54 weekdays with a NYSE session from 2018 to 2026-12-21 (20 in 2018-20, 10 / 10 / 13 in the three eras, 1 in HO). It then checked the list against the published rules:

- **TARGET2** (ECB closing days): 1 January, Good Friday, Easter Monday, 1 May, 25 and 26 December, with no substitute days.
- **England and Wales** (the gov.uk list, typed as a table for 2018-2027): the statutory rules with substitute days, plus three Royal Proclamations, reproduce the table in every one of the 10 years. The proclamations are the 2020 early-May holiday moved to Friday 05-08 for VE Day; the 2022 spring holiday moved to 06-02, the Platinum Jubilee on 06-03 and the State Funeral on 09-19; and the 2023 Coronation on 05-08.
- **Germany** (nationwide public holidays): 1 January, Good Friday, Easter Monday, 1 May, Ascension, Whit Monday, 3 October, 25 and 26 December.

**The hand list was wrong in two ways.** One of its days is in no published calendar: 2020-05-04 was not a UK bank holiday, because that year's holiday moved to 05-08. And it missed 16 days with a NYSE session that the published calendars hold:

- five UK substitute days: 2020-12-28, 2021-12-27, 2021-12-28, 2022-01-03 and 2022-12-27;
- five UK proclaimed days: 2020-05-08, 2022-06-02, 2022-06-03, 2022-09-19 and 2023-05-08;
- German Unity Day (3 October) on six weekdays: 2018, 2019 and 2022-2025.

**Registered calendar (fixed here, before any statistic).** A European bank holiday is a weekday that is a TARGET2 closing day, an England-and-Wales bank holiday or a German nationwide holiday, on which the NYSE is open (a QQQ row). QQQ's last row is 2026-12-21, and no day after it is classified. The ideation's hand list is kept as an arm.

| segment | registered days (hand list) | usable RV24 (bn1h, >= 2 matched) | usable w1 |
|---|---|---|---|
| 2018-20 | 23 (20) | - (bn1h starts 2021) | 7 in 2020 |
| 2021-22 | 18 (10) | 18 | 17 |
| 2023-24H1 | 12 (10) | 12 | 12 |
| 2024H2-26H1 | 15 (13) | 15 | 15 |
| HO (to 12-21; w1 to 12-17) | 1 (1): 2026-08-31 | 1 | 1 |

The realised-variance design has **45 IS days** (the ideation's pilot had 33). Each day has about 5.4 matched days. Every one of the 46 registered days since 2021 has a gap-free 24-bar bn1h UTC day. The 45 IS days split into 10 'both' days (a UK holiday that is also a TARGET2 or German one: Easter Monday, 26 December, and 1 May when it fell on the early-May Monday), 18 UK-only days and 17 continental-only days (Ascension, Whit Monday, 1 May and 3 October). **Eleven of the 45 follow a NYSE holiday**: Easter Monday comes after Good Friday, and 26 December and the UK substitutes come after Christmas. USHOL's seen day-after arm was -0.12 (inconclusive), so these days could lean negative without any European effect. They get an arm, and their share is disclosed.

**European days inside the parents' matched sets.** USHOL's and HOLOPT's matched rule excluded NYSE holidays only. European days filled 22 of USHOL's 309 matched slots, touching 18 of its holidays, and 25 of HOLOPT's 337 w1 slots, touching 21 holidays. Whether they moved USHOL's lr is measured in the run as an arm: USHOL's lr with European days also excluded from its matched sets. It cannot be computed before registration without reading European-day values.

## RB-1 reproductions (part b)

- **USHOL era lr**, rebuilt from frozen `ushol.run._segs` on `ushol.data.rv_daily`, equals the stored values to 1e-12: E1 -0.53539 (17 holidays), E2 -0.78333 (16) and E3 -0.71421 (21). The registered matched rule is `frozen`.
- **HOLOPT pooled IS lev**, rebuilt from frozen `holopt.stats.diffs` on OPTREL's rows, is -0.159658 on 61 holidays. It equals the stored value to 1e-12, and so do the period means +0.0370 / -0.1207 / -0.1268 / -0.2821.
- **Ledger families** on origin's trials.yaml: TRAIT (USHOL's label, for MEC-EUHOL-CRY) maps to FORECAST, with n_trials 1,726. O6FOMC (OPTREL's and HOLOPT's label, for MEC-IEV-EUHOL) maps to OPTIONS (1,250). PROGRAM is 14,073.

## PS-1(d): three null families on the real design (part c)

For every id, x = ln v(D) - mean ln v(matched), using USHOL's frozen matched rule with **NYSE holidays and European days excluded** from the matched sets and from the ordinary-day pool. Three families were built from real ordinary-day x (1,267 ordinary weekdays for RV24, 1,448 for w1):

- **D**: HOLOPT's design null. One ordinary day per holiday is drawn from its (segment, weekday, month) key, over 20,000 sets.
- **U**: USHOL's design null, keyed by (segment, weekday), over 20,000 sets.
- **P**: HOLOPT's cluster-shift placebo worlds. Each cluster of days within 10 days of each other is shifted by one random ±2 to ±6 weeks, over 4,000 worlds. Every cluster had a valid shift (31 / 31 for RV24, 36 / 36 for w1).

Each family's lines were measured on the other families' worlds, drawn from independent seeds. The rule is HOLOPT's: pass iff pooled < 0, pooled < q05 and no IS cell above its q95; contradict iff pooled > q95.

| rule measured on worlds of | MEC-EUHOL-CRY pass / contradiction | MEC-IEV-EUHOL pass / contradiction |
|---|---|---|
| D lines on P worlds | **0.139** / 0.029 | 0.035 / **0.068** |
| D lines on U worlds | **0.082** / 0.055 | 0.035 / 0.036 |
| U lines on P worlds | **0.067** / 0.027 | 0.042 / **0.090** |
| U lines on D worlds | 0.015 / 0.057 | 0.044 / **0.070** |
| P lines on D worlds | 0.014 / **0.095** | 0.054 / 0.037 |
| P lines on U worlds | 0.032 / **0.089** | 0.048 / 0.021 |
| **registered: most conservative of D, U, P**, on D / U / P worlds | 0.015 / 0.036 / **0.060** pass; 0.057 / 0.054 / 0.027 contradiction | 0.044 / 0.040 / 0.036 pass; 0.037 / 0.021 / 0.048 contradiction |

**Every single family is liberal on some other family's worlds.** The spec's design null alone (D) would falsely pass 13.9 % of real-design placebo worlds for the realised-variance id. That is the HOLOPT / HOLMM finding again (13.3 % and 12.6 % there). So the registered lines are the most conservative over all three families. This was decided before any European-day value was read, as the task required. The final pass size of MEC-EUHOL-CRY on placebo worlds is 0.060, exactly at the tolerance fixed in advance (0.06). It is disclosed and left as it is: nothing was rerun to bring it down.

Registered lines:

- **MEC-EUHOL-CRY**: pass below **-0.2047** (the P family's q05; D gave -0.149 and U -0.199). Contradiction above **0.2229** (U). Era lines (q95): E1 0.4235, E2 0.4435, E3 0.3785.
- **MEC-IEV-EUHOL**: pass below **-0.1061** (D). Contradiction above **0.1411** (P). Period lines: 2020 0.5401, 2021-22 0.3139, 2023-24H1 0.2283, 2024H2-26H1 0.1939.

**Power (IP-1), with a shift injected on the independent worlds:**

- MEC-EUHOL-CRY: 0.24 / 0.54 / 0.81 on placebo worlds (0.11 / 0.35 / 0.69 on D worlds) at lr -0.10 / -0.20 / -0.30. The ideation's placeholder was 0.40 at -0.20.
- MEC-IEV-EUHOL: 0.37 / 0.85 on placebo worlds (0.42 / 0.89 on D) at lev -0.10 / -0.20. The ideation's placeholder was 0.25.

**HO.** The holdout holds one day, 2026-08-31 (UK summer). HOLOPT's HO rule needs at least 3 days, so neither HO line can fire. Both clean_holdout verdicts are inconclusive by construction, and their power is 0. By IP-1, each id gets a later read on the 2027 days: 03-29, 05-03, 05-06, 05-17, 08-30, 12-27 and 12-28. That is 7 days; the ideation's POW note listed 6 because it missed the UK Christmas substitute on 12-27. Those reads have low power of their own, computed from 2026 ordinary days:

- MEC-EUHOL-CRY-L: 0.12 / 0.24 / 0.40 at -0.10 / -0.20 / -0.30 (null sd 0.24).
- MEC-IEV-EUHOL-L: 0.10 / 0.17 / 0.39 at -0.05 / -0.10 / -0.20.

This is disclosed, as in BTCNQ2. The reads are frozen in `euhol.later` (pins in `data/research/euhol/pins_later.json`) and read on or after 2028-01-10. CRY-L reads the lake's Bybit BTCUSDT 1h bars, which accrue passively. IEV-L needs 2027 BTC option fits (IDEATION-22 data gap 2), which is a user decision. Nothing was downloaded.

## Mistakes caught before this commit

1. **The calendar.** The ideation's hand list held one wrong day (2020-05-04) and missed 16 published holidays (the UK substitute and proclaimed days, and German Unity Day). The registered calendar is the published union. The hand list is an arm.
2. **The spec's single design null was liberal** (13.9 % on placebo worlds), and every other single family was liberal somewhere too (up to 9.5 %). The registered lines are the most conservative of all three families.
3. **Code slip.** The first part-c run crashed because numpy's SeedSequence refuses nested seed tuples. Seeds are now flattened. It crashed before any world was drawn, and nothing was read.
4. **The run was smoke-tested on pseudo days.** Each European day was moved 21 days later onto an ordinary weekday, and `euhol.run.main` ran end to end with its output discarded. No European-day value was read.

## Pins

sha256[:16] of the LF bytes of the code: euhol common 58644ac57e77e911, stats a850e0a6ccfd7d23, premise 8aa8c4277ea1f636, run ef5f906ef68a4b21, later bd1f4879afcee5b3; holopt stats 2065c23a59454cef, common 48441fb7c248f9f2; ushol data 975098a5f0b1bb03; holmm later 3f01540ebae243a0. Data: optrel rows 724e9f248ba41f96, QQQ 1283d21a4a8a2cf8, events 6133404fe9cba040, ushol res acc69cdc25905966, holopt res b79ad785dcfc7a72.

Nothing was downloaded. There were no lake writes and no exchange calls, and no config, crate, desk code, scripts/ops, frozen programme code, engine, gate, desk loop or process was touched.
