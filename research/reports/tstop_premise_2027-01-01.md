# TSTOP premise: STOPBN's and CAPTRUE's winner counts reproduce, hold times are recovered exactly, and the ideation's entry-day bootstrap is replaced by a design-null rule

**Status.** D-TSTOP-P, the premise of IDEATION-20 2026-12-30i (d560ecc) programme 3 TSTOP, charter v4. Run on 2027-01-01 from 20:40 UTC, after the 02:00 start window, before any registration. Code `src/ai_trader/research/tstop/` (common, core, data, premise, run, later). run.py and later.py are frozen at this commit. Outputs go to `data/research/tstop/premise*.json`, under 1 MB. Every job ran under the governor (light slot, `--mb 1000`, 1 thread), one symbol at a time. Nothing was downloaded. No lake, config, crate, desk code, engine, gate, loop, live time stop or process was touched.

**What the premise did not compute.** It did not compute any hold time summary, any share of holds above any threshold, any hold quantile, any MFE or any R. The design null uses only the winners' entry days and the ranks of their holds. Ranks are uniform scores with ties broken at random, and no location was kept or printed.

## 1. RB-1: the parent results reproduce from frozen code

| target | frozen code | reproduced |
|---|---|---|
| STOPBN winners per era (E1 / E2 / E3 / HO) | `stopbn.data.bn_stream` + `stopbn.core.era_replay` (exit order, floor 0.05) | **155 / 114 / 171 / 48**, exact |
| CAPTRUE 6-sigma winners (IS / HO) | `captrue.data.coin_stream` + `captrue.data.walk_stream`, 595 coins | **2,660 / 528**, exact |
| the stream walk | this module's constant-stop `gateaud.cap.Stepper` vs `trend_sleeves.walk` (bn, stop 4.0) | equal on all 20 symbols |
| the Bybit-only trades | this module's 3.96 walk vs `captrue.data.walk_stream` | equal on all 553 warm coins (42 of 595 never warm) |

**Label correction (disclosed).** The ideation calls STOPBN's 155 / 114 / 171 / 48 '6-sigma winners'. They are not. They are the winners of the live-stop stream (stop 4.0 while the cap is above 4.04), closed before each era's last Monday. CAPTRUE's 2,660 / 528 are 6-sigma truth-walk winners. Neither count is TSTOP's population. TSTOP counts winners of the live-stop walk, followed to their exit (section 2).

## 2. The populations (counts only)

**Definitions, fixed here.**
- **Walk.** WS16 spec A on each stream, walked once per symbol: bn from the first warm close, by from 2024-07-01. The stream stop is fixed per id. bn uses 4.0, the claim's 'stop_k 4.0' (STOPBN's stepper whenever the cap is above 4.04). by uses `stop_k(4.0)` = 3.96 (CAPTRUE's live walk under the pinned cap). Each id reports the other stop as an arm.
- **Segments.** A trade belongs to the segment of its entry. Exits after the segment's end are followed to the data end: 2026-12-28 (bn) and 2026-12-29 (by).
- **Winner.** A trade with net R > 0 at its exit. Every winner is a signal exit: a stop exit cannot win, and the check holds.
- **Hold.** Exit time minus entry time. Signal exits fall on 4h closes, so a hold of exactly 72 h does not count as 'more than 72 h'.
- **Censoring rule.** Some trades are still open at the data end. One counts as a winner held more than 72 h when it has been open more than 72 h and its net R marked at the last close is positive. Other open trades are excluded and counted. Two arms bound the rule: drop every censored trade, or count every censored trade as long.

| cell | winners | of which censored additions | losers | open, excluded | entry days | max winners on one day | units | rank ICC by day |
|---|---|---|---|---|---|---|---|---|
| bn E1 2021-22 | 166 | 0 | 394 | 0 | 96 | 6 | 17 | 0.51 |
| bn E2 2023-24H1 | 127 | 0 | 342 | 0 | 85 | 8 | 18 | 0.40 |
| bn E3 2024H2-26H1 | 172 | 0 | 618 | 0 | 104 | 8 | 20 | 0.69 |
| bn HO 2026-07 .. 12-28 | 51 | 4 | 84 | 2 | 26 | 7 | 20 | 0.54 |
| by IS 2024H2-26H1 | 2,402 | 102 | 6,953 | 16 | 393 | 98 | 485 | 0.44 |
| by HO 2026-07 .. 12-29 | 669 | **210** | 1,681 | 25 | 145 | 38 | 282 | 0.40 |

**Holdout censoring.** In the by holdout, 31 % of the winners are trades still open at the data end. The holdout reading there is bounded by the two censoring arms, and the report must state both.

## 3. PS-1(d): the ideation's interval false-passes, so the rule is replaced before registration

**The check.** The design null is built from real noise. Each world keeps a cell's real entry days and replaces the holds by their rank scores. At a true share p, the ranks above 1 - p count as 'long'. A synthetic cell is a circular block resample of the cell's real calendar, in world blocks of 30 or 90 days, so it carries the real cross-sectional and serial dependence of the holds. Each setting ran 500 worlds with 500 bootstrap draws per world.

**What it found.** Holds cluster strongly in calendar time. The day-level ICC of the rank indicator is 0.40-0.69: when one coin's trend ends, the others' tend to end too. Candidate intervals at a true share of 0.5:

| interval (block of entry days) | max false pass (q05 > 0.5) | max false contradiction (q95 < 0.5) | worst coverage of the 90 % interval |
|---|---|---|---|
| 1 day, the ideation's entry-day bootstrap | **0.26** (by IS), bn 0.04-0.14 | **0.30** (by HO) | 0.45 |
| 7 days | 0.13 | 0.22 | 0.65 |
| 30 days | 0.10 | 0.21 | 0.70 |

No candidate met the calibration rule fixed before the null ran: false pass and false contradiction at or below 0.06 in every cell and both world lengths. The ideation's interval would have passed a true 0.5 in up to a quarter of samples. This is the same failure EDGE19 found (5.8-8.8 %), here three to four times larger.

**Amendment 1 (before registration, before any share).** The registered rule uses the design null directly.
- **Thresholds.** For each cell, hi is the larger of the 30- and 90-day worlds' q95 of the share at a true 0.5, and lo is the smaller of their q05.
- **Verdict.** A cell passes iff its share of winners held more than 72 h exceeds hi. It contradicts iff the share falls below lo.
- **Out-of-design check.** On 60-day worlds, which did not set the thresholds, false pass is 0.04-0.06 and false contradiction 0.00-0.04.

| cell | hi | lo | false pass, 30 / 60 / 90-day worlds | false contradiction, 30 / 60 / 90 |
|---|---|---|---|---|
| bn E1 | 0.621 | 0.370 | 0.044 / 0.042 / 0.050 | 0.050 / 0.026 / 0.026 |
| bn E2 | 0.598 | 0.355 | 0.050 / 0.038 / 0.028 | 0.050 / 0.024 / 0.012 |
| bn E3 | 0.624 | 0.364 | 0.050 / 0.044 / 0.050 | 0.050 / 0.030 / 0.050 |
| bn HO | 0.742 | 0.224 | 0.050 / 0.038 / 0.036 | 0.048 / 0.000 / 0.000 |
| by IS | 0.628 | 0.362 | 0.050 / 0.050 / 0.050 | 0.026 / 0.042 / 0.050 |
| by HO | 0.658 | 0.300 | 0.050 / 0.058 / 0.002 | 0.050 / 0.020 / 0.000 |

**Assumptions (disclosed).**
- The null's dependence is measured at the median of the holds. The claim's threshold is at 72 h. If the indicator's clustering at 72 h differs from its clustering at the median, the thresholds are off by that difference.
- Dependence longer than 90 days is not in the worlds.
- The bootstrap itself is sound on independent days: on synthetic sets with independent days its coverage is 0.89-0.91 and its false pass 0.04-0.05. The miscalibration comes from the data's dependence, not from the code.

**Recovery.** The planted stream has holds of 8, 48, 72, 76, 120, 200, 24 and 96 h, plus one trade left open for 100 h. The same Stepper, enrichment and cell code recover every hold exactly. The censoring rule adds the open trade, and the share equals the planted 5 / 9. The 80 %-of-MFE time and the 72 h mark are defined for every planted trade, and the 72 h mark only beyond 72 h.

## 4. IP-1: power under the amended rule

P(pass) at a true share of 0.60 (the analyst's 0.65 shrunk by a third toward 0.5), and at 0.70 (descriptive). Each figure is the smaller of the two world lengths.

| cell | power at 0.60 | at 0.70 |
|---|---|---|
| bn E1 / E2 / E3 | 0.38 / 0.51 / 0.37 | 0.91 / 0.94 / 0.87 |
| **bn IS, all three eras (primary)** | **0.07** | **0.74** |
| bn HO | 0.04 | 0.30 |
| **by IS** | **0.33** | **0.94** |
| by HO | 0.21 | 0.70 |

**Reading.** The ideation judged MEC-TSTOP-TRUTH's power at 0.65 from a clustered SE of about 0.06. On the real dependence the per-era spread is about 0.07-0.08, and three eras must all pass. So the primary has power only if the true share is near 0.7, and almost none at 0.6. Both holdouts sit below 0.5, so IP-1 registers two later reads.
- **MEC-TSTOP-TRUTH-L.** Spec A on universe L from the lake's Bybit 1h bars, a passive feed. Entries 2027-01-04 .. 2027-06-28, read on or after 2027-07-13, thresholds from the same frozen design null on the 2027 cell. This is a venue change from the primary's Binance bars, disclosed. Running passive.
- **MEC-TSTOP-TRUTH-BY-L.** CAPTRUE's coins, the same window. Blocked until a user-approved by1h refresh.

## 5. Kinds, priors, family

| id | kind | analyst | v4 prior | segments | family |
|---|---|---|---|---|---|
| MEC-TSTOP-TRUTH | mechanical | 0.55 -> 0.367 | **0.260** (cap) | bn E1 / E2 / E3 (IS, cross-regime), HO | DESKAUD |
| MEC-TSTOP-TRUTH-BY | mechanical | 0.50 -> 0.333 | **0.260** (cap) | by IS (one regime, new units), HO | DESKAUD |
| MEC-TSTOP-TRUTH-L, -BY-L | mechanical (later read) | as parents | 0.260 | 2027 H1 | DESKAUD |

- **Family.** DESKAUD is STOPBN's label, and `ledger.family_of('DESKAUD')` on origin's trials.yaml gives FORECAST. FORECAST is not written as a registry label.
- **No edge claim.** `tier3a_eligible` is false everywhere. A strict survival would fix the unit of the time-stop default. It would not make an edge; the money question is EDGE20's OVL-TSTOP72-WS16.

## 6. Seen before this premise (disclosed)

- The ideation text.
- STOPBN's and CAPTRUE's reports and counts.
- DCHK20's D-TSTOP-CENSUS: 72 h on 13 trend intents; 2 of 11 filled trades ended on the watchdog; 8 were closed by the desk at 7.9-39.4 h.
- The premise outputs above.

Not seen: any hold statistic of either stream.
