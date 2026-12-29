# EXECCOST premise D-EXECCOST-P (2026-12-29)

This is the charter v3 PS-1 / RB-1 step for programme EXECCOST (IDEATION-11, research/ideation/2026-12-29k_candidates.md sections 6, 15, 18 and 20; launch table section 8, item 7). It was run and committed before the registration and covers reproductions, mechanics and counts.

No statistic on an EXECCOST target was computed or printed:
- no post-fill markout split by an OFI flag;
- no markout beyond 300 s;
- no delayed-peg cost on the window;
- no 1-minute markout, and no agreement between the 3 s and 1-minute measures.

Code: `src/ai_trader/research/execcost/` (common, premise, run, record, later; frozen here). Tests: `tests/test_execcost.py` (12, offline, pass).

Every job ran under the governor (`--mb 1200 --slots light --threads 1 --name execcost`). flow_3s and flow_1m were read one UTC day partition at a time through Lake.read_asof at the fixed read time 2026-12-29 22:00 UTC. Outputs go to `data/research/execcost/` (premise.json and the per-part files).

## RB-1: the parents' published numbers, rebuilt with their own code

| check | rebuilt | published | pass |
|---|---|---|---|
| untested2.flow3s.as1 source sha256 | d20f0117...1ebb1 | repl.as1f.AS1_SHA256 | yes |
| H-AS1 Part A h30 / h60 (mean bp, t) | 0.43577 (13.27) / 0.37648 (7.58) | the same, to 1e-9 | yes |
| H-AS1 Part B h30 / h60 | 0.44136 (10.08) / 0.43648 (8.84) | the same | yes |
| H-AS1 events A / B | 359,460 / 736,466 | 359,460 / 736,466 | yes |
| H-AUD-SLIPT-P mid A / B (n, mean bp, t) | 16,428, 3.1744, 9.30 / 77,184, 3.3491, 10.97 | the same, to 1e-9 | yes |
| H-AUD-SLIPT-P illiquid A / B | 30,401, 3.9827, 15.84 / 211,249, 4.1947, 13.69 | the same | yes |
| COSTAUD peg table, liquid / mid / illiquid (n, mean cost, 15-min fill) | 32,495, 1.755, 1.000 / 93,612, 3.318, 0.984 / 241,650, 4.168, 0.947 | the same (means of fills and of chases too) | yes |

Notes on the reproductions:
- The frozen as1 was re-run on UNTESTED-2's cache, with its writers redirected into EXECCOST's folder.
- The COSTAUD table was rebuilt with costaud.stats.slipt_p from the stored measurement files.

## The ports

**EXStream** is H-AS1's event rule and markouts, computed one UTC day at a time.
- In the RB configuration (carry 1,200 + 100 candles) it equals `as1()` on the parents' cache: every part and every horizon (3 / 30 / 60 / 300 s), event counts, means and t, to 1e-9.
- The run configuration (carry 1,200 + 600 candles, with the seven DECAY horizons and a common sample added) scores exactly the same candles. Its own-horizon sums are equal on every symbol-hour.
- On the lake pass (2026-11-07 .. 12-28, 239 linear symbols and 20 spot books), its symbol-hour tables equal MICROREP's published tables row for row. Counts, sums and NaN flags all match:
  - Tier-A perps: 17,376 rows;
  - non-Tier-A crypto: 110,251 rows;
  - spot: 17,358 rows.

**peg_sim** is COSTAUD's peg simulation (costaud.measure.peg_rows) with two knobs: a posting delay (`skip`) and the window length.
- With skip 0 and W 300 it equals the stored COSTAUD peg rows of all 184 symbols: filled, w, slip, chase, cost, and mark5 = the 100-candle markout.

**Joins.** COSTAUD's c3 mid equals the flow_3s mid on every candle of three days:
- 2026-11-20: 1,288,570 candles;
- 2026-12-10: 6,854,069;
- 2026-12-24: 6,693,600.

So AS1 events from flow_3s and peg prices from c3 sit on one grid.

**The January pipeline** (`later.py`, flow_3s compacted with costaud.build.compact, turnover and tiers from flow) was smoke-tested on 2026-12-27. It reproduced COSTAUD's stored rows for six symbols, 960 of 960 decision-sides, with equal tier, fill and cost (to 1e-9) and equal AS1 flags. Only base costs and flags were compared.

## Mechanics found (disclosed before registering)

- **flow_1m is the flow_3s rollup.** Its mid is the last 3 s candle's mid of the minute, its OFI is the sum of the 20 candles' OFI, and its book_cov is the mean. On three days (742k symbol-minutes), the mid is equal on 100 % of minutes, OFI on 99.96-99.98 % and book_cov on 99.98-100 %. A 1-minute event at minute t uses the mid at the close of t, as a 3 s event does at its candle.
- **Adverse-candle fills are common.** A fill counts as adverse when an extreme candle against the side falls in [f - 10, f]. The ideation guessed 5-10 % of fills; the real share is 24-37 % in crypto. An 11-candle window at a 2-sigma trigger catches many candles, and fills are drawn towards adverse flow by construction. The strictly-before window [f - 10, f - 1] catches about half as many.
- **Affected decisions (MON-AS1-DELAY)** are 1.6-2.2 % of decision-sides. dec_adv equals dec_sup in every group by construction: each decision has a buy and a sell side.
- **Counts by tier and part** (decision-sides, symbols, symbol-days, affected decisions, fills, adverse-candle fills and their share, symbol-days with both kinds of fill):

| group | decision-sides | symbols | symbol-days | affected | fills | adverse fills | share | symbol-days with both |
|---|---|---|---|---|---|---|---|---|
| liquid A | 6,186 | 9 | 59 | 102 | 6,184 | 1,453 | 0.235 | 56 |
| liquid B | 26,310 | 12 | 153 | 486 | 26,310 | 6,517 | 0.248 | 152 |
| mid A | 16,434 | 34 | 138 | 292 | 16,262 | 4,825 | 0.297 | 136 |
| mid B | 77,184 | 57 | 443 | 1,704 | 75,823 | 23,820 | 0.314 | 442 |
| illiquid A | 30,420 | 52 | 288 | 559 | 29,123 | 10,507 | 0.361 | 281 |
| illiquid B | 211,250 | 132 | 1,210 | 4,696 | 199,701 | 73,142 | 0.366 | 1,206 |
| TradFi stock A / B | 44,998 / 94,918 | 21 | 512 / 546 | 822 / 2,042 | 38,385 / 77,692 | 10,954 / 23,864 | 0.285 / 0.307 | 472 / 532 |
| TradFi ETF A / B | 21,120 / 40,980 | 10 | 242 / 237 | 294 / 710 | 11,579 / 20,444 | 3,649 / 7,197 | 0.315 / 0.352 | 213 / 227 |

- **Part A is small.** November has 104 collected perps; Part A holds 473 crypto symbol-days with both kinds of fill and Part B 1,800. The split follows H-AS1 (A < 2026-12-03), not COSTAUD (A < 2026-12-01).
- **1M gate.** 1-minute events per symbol-day have a median of 82 (10th percentile 30). 3 s events per symbol-day on plain crypto have a median of 1,181 (5th percentile 235). The gate of >= 200 valid 3 s events and >= 20 valid 1-minute events keeps 6,152 of 6,497 joined symbol-days (1,308 in Part A). It was fixed from these counts.
- **Lake pass.** 8,467 linear symbol-days (239 symbols), 8.92 M linear events and 1.11 M spot events. COSTAUD's 184 peg symbols hold 7.38 M events, kept for the flags. 2026-11-22 has no partition.
- **Overlap with IDEATION-11's exact checks.** D-AS1-FREQ (b), the share of COSTAUD simulated peg fills preceded by an adverse candle, is registered by the exact-check block on four fixed days. This premise counted the same kind of share over every day, with EXECCOST's window, for its own power. D-AS1-BE's arithmetic is not repeated.

## Metric sanity (synthetic extremes)

All checks pass:
- a symbol-day with only one kind of fill is dropped;
- an empty sample gives no verdict;
- a decay peak below the 0.05 bp floor gives R = +inf and no pass;
- a clean transient profile passes with finite bounds;
- n < 10 gives no 1M verdict, and two equal measures pass it;
- zero within-cluster variance gives a finite p.

## Pilots and power

The pilot day is 2026-12-29, 00:00-21:00 UTC, outside the window, with 2026-12-28 as the warm-up. The peg rows were built from flow_3s with COSTAUD's rules. Standard errors only: pilot means were computed inside the estimators and neither printed nor stored.

MICROREP found that a one-day pilot under-states the SE about 2x, because it misses day-to-day variance. So each projection scales the pilot SE to the part's cluster count and multiplies it by 2. The IP-1 decisions use these inflated projections.

| estimator | pilot SE (clusters) | projected SE A / B | power A / B at the stated effect |
|---|---|---|---|
| PEGFILL D, pooled crypto | 0.416 bp (77) | 0.336 / 0.172 bp | 0.15 / 0.31 at D = -0.3 (0.32 / 0.75 at -0.5) |
| DELAY saving, crypto | 1.284 bp (74) | 1.00 / 0.52 bp | 0.09 / 0.14 at 0.3 bp (0.15 / 0.31 at 0.6) |
| DECAY R, Tier-A | 1.21 (19, delta) | 0.47 / 0.46 | 0.18 / 0.19 at R = 0.4 |
| 1M rho | 0.130 (77, symbol bootstrap) | 0.051 / 0.030 | about 1 at rho 0.7 |

Without the 2x factor, PEGFILL's power is about 0.36 (A) and 0.73 (B), and DECAY's about 0.5.

PEGFILL, DECAY and DELAY are therefore registered with IP-1 later reads on January 2027 (`execcost.later`, sources sha256-pinned, refuses before 2027-02-03): MEC-AS1-PEGFILL-L, MEC-AS1-DECAY-L and MON-AS1-DELAY-L. January has the full collector from day 1, so one January part is about the size of Part B. Under the 2x factor its power is still below 0.5, and this is disclosed. 1M needs no later read.

**Disk floor.** The later reads need January flow_3s in the lake (or in data/archive/flow_3s) at the read. Today C: has 29 GB free, and the ideation expects the 20 GB floor in early January. The archive path and the disk decision are data gap 1, the user's call.

## What the registration takes from here

- **PEGFILL.** The symbol-day fixed-effect difference D, with symbol-day clusters. The adverse window is [f - 10, f], including the fill candle; the strictly-before window and the raw difference are arms.
- **DECAY.** The common-sample ratio R = M(1800) / M(peak) on the 20 Tier-A perps.
- **1M.** The gate is >= 200 / >= 20 events per symbol-day.
- **DELAY.** The 30 s wait keeps the deadline; the full window after the wait is an arm.
- **Parts.** A < 2026-12-03 <= B for every id.

Nothing live was changed and no process was touched.
