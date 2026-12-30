# AUDIT3 premise D-AUDIT3-P: the xs.v4 shadow band and the TradFi stop-slip session ratio, reproduced and counted before registration (2026-12-30)

- **Programme:** IDEATION-12 2026-12-30a (70a90e9), programme 5: AUD-XSV4-Q90 (primary, desk audit) and MEC-TFSTOPSLIP-SESS (post hoc re-test, cap 0.03).
- **Charter v3 PS-1 / RB-1.** Counts, mechanics and reproductions only. No v4 band exceedance and no cash / off stop-slip ratio without SPYUSDT was computed. The only stop-slip ratios computed are COSTSESS's published ones, with SPYUSDT kept, already seen.
- **Code:** `src/ai_trader/research/audit3/` (common, xsv4, tfstop, stats, premise, run, record, later), frozen at this commit. Tests: `tests/test_audit3.py` (14, offline, pass).
- **Outputs:** `data/research/audit3/premise_{comparator,comparator_tf,counts,sanity,power,pins}.json` (git-ignored). Every check passed. `audit3.run` refuses to start unless all of them pass (RB-1).
- **Runs:** every job under the governor (light slot, 600 MB, 1 thread). Nothing was downloaded. Nothing was written to the lake, config, crates, the engine, a desk loop or the xs / v4 model. No process was touched.
- **Overlap.** D-XSV4-PIN (IDEATION-12's exact check, 2cbfd3a) was recomputed here, independently, for the premise. It is not registered here. Both copies agree: 102 unpinned lines, 7 duplicate ids, 759 of 1,057 hours with a line.

## 1. Comparators (PS-1 a)

| item | result |
|---|---|
| **Printed card = journal** | All 15 versions of `research/live/xs_v4_LATEST.md` at origin (forecast hours 11-16 .. 11-29) match the journal line with the card's S on every row: 24h rel q10 / q50 / q90, the three ranks, v4 1h q50 / q90 and log-HAR-t q50 / q90, formatted as `live_xs_v4.write_latest` does (340 / 340 rows). The card has not been committed since 11-29, so no printed version falls in Part B |
| Quantile positions | `pnn.TAUS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)` and `xs_net.TAUS = pnn.TAUS`, so element 5 is q90 and element 3 is q50. The card prints `[3] / [5]` |
| **D-XSV4-PIN (copy)** | All 766 lines carry the frozen weights' sha256 prefixes, the spec's training time (2026-11-16 00:35) and git commit. The frozen files still hash to the spec. 102 lines report `code_sha256_ok` false for `src/ai_trader/ml/hourly.py` only: S = 2026-11-27 23:00 and 2026-12-20 21:00 .. 12-25 01:00 (1 line in Part A, 101 in Part B) |
| Alignment | S on the hour, id = `xs4-<S>` and newest_close = S on all 766 lines. Logged a median 2.5 min after S (max 47.7 min, none after the hour closed) |
| Duplicates | 7 ids appear twice (two runs in the same second). 6 pairs are identical. In xs4-20261213T03 one run's universe has RIVERUSDT and its bands differ (BTC q90 0.595 vs 0.572 %). The registered rule keeps the earliest as_of |
| Gaps | 759 of 1,057 hours have a line (71.8 %), longest gap 66 h. Part A (11-16 .. 12-07): 257 of 528 hours (48.7 %). Part B (12-08 .. 12-29): 501 of 528 (94.9 %), 400 of them pinned |
| **Close source (PS-1 b)** | The lake keeps 1h LAST bars for 92 fixed symbols: **29 of the 99 v4 tokens**. The shadow loop's own kline cache (`data/research/xs_v4/raw`, the source `live_xs_v4.score_closed` scores against) holds all 99. On the 24,421 (token, close) pairs the two share, the cache equals the lake on every pair (1e-9 relative). The registration therefore scores against the cache, with a lake-only arm on the 29 tokens |
| **COSTSESS stop-leg arm rebuilt** | With SPYUSDT kept, as published: median per-perp p90 cash / off **2.3321 (18 perps) / 1.5253 (37)**, all 1.5334, shares 0.778 / 0.892, pooled n and p90 equal to `cost_sess.json` to 1e-9. The frozen `costsess.sess.stop_leg_arm()` returns the same numbers |
| Sessions | `costaud.premise.session_of` (the comparator's) and `tfrisk.common.session_of` (full 2026 NYSE tables) agree on all 83,592 trigger times |
| SPYUSDT | In both parts' published tables (2,768 rows). The registered statistic drops it: 17 perps in A, 36 in B |

## 2. Counts and mechanics (PS-1 c)

**xs.v4 lines** (first line per S; token-windows with both closes counted, no band compared):

| | Part A | Part B |
|---|---|---|
| lines (pinned / unpinned) | 257 (256 / 1) | 501 (400 / 101) |
| pinned token-lines with a 1h window | 6,639 (21 days) | 8,520 (18 days) |
| unpinned token-lines with a 1h window | 24 | 2,093 |
| pinned with a 4h window | 6,589 | 8,393 |
| pinned 00 UTC origins (24h rel arm) | 18 | 17 |
| tokens / median per line | 79 / 24 | 69 / 22 |
| pinned token-windows without a close | 30 | 37 |

- **Stale (as-printed) arm.** Each hour H reads the latest pinned line logged by H + 5 min. A line is stale when H - S > 120 min. Part A: 245 of 526 hours stale (median age 12 h: the laptop-lid gaps). Part B: 17 of 427 hours stale (median 5 h).
- **Missing hours are never scored.** A hour without a line counts neither as an exceedance nor as coverage. A token-window without both closes is unscored.

**TradFi stop rows** (COSTAUD's 3 s stop simulation, an upper bound; SPYUSDT dropped):

| | Part A (11-07 .. 11-30) | Part B (12-01 .. 12-28) |
|---|---|---|
| rows (triggered, finite slip) | 81,381 | 304,696 |
| us_cash / extended / closed weekday / weekend | 1,773 / 5,283 / 34,256 / 40,069 | 62,694 / 61,684 / 87,994 / 92,324 |
| perps with >= 50 rows in cash and off | 17 (9 stock, 5 ETF, 2 forex, 1 commodity) | 36 (21, 9, 2, 4) |
| median cash rows per perp | 54 | 1,723 |
| days with any row / with cash rows | 22 / 4 | 28 / 16 |
| one row per (perp, side, trigger candle) | 34,205 | 93,970 |

- **Part A's cash cell rests on 4 days.** Every Part A perp's cash p90 comes from about 54 overlapping rows. Part A can support only a large ratio.
- **The rows overlap.** One trigger candle serves several decisions and k values. The perp is the unit of the registered bootstrap. A one-row-per-trigger arm and a day-block bootstrap arm are registered.

## 3. Metric sanity (PS-1 d)

- **v4 share rule:** all-zero passes, all-one fails ('under-covers'), empty is unscored, a 10 % sample does not pass.
- **Ratio rule:** a constant ratio of 2 passes, 1 fails, fewer than 5 perps is unscored.
- **Zero quantile guard:** a perp whose cash p90 is 0 leaves the table (no log 0).
- **Two-part logic:** supports needs both parts to pass, contradicts needs both to fail.

## 4. Power from pilots (PS-1 e)

- **AUD-XSV4-Q90.** The off-target placebo uses the first line's 26 tokens, 2026-10-25 .. 11-15 (before the journal), with y = 1{|r_1h| > the token's trailing 30-day q90}. The share is 0.128 and the day-cluster SE 0.0163 over 22 days.
  - Scaled to the pinned days (21 / 18) and to a true exceedance of 0.06: power **0.80 (A) and 0.78 (B), 0.63 for both parts**. At 0.05 it is 0.97 / 0.96, 0.92 for both.
  - The two-part power is above 0.5, so no IP-1 later read.
- **MEC-TFSTOPSLIP-SESS.** The placebo uses pseudo-sessions inside off-hours only: random off-hours days are assigned to a pseudo-cash cell holding the perp's cash row count, 200 draws. The null SE of the median ln ratio is **0.125 (A, 17 perps) / 0.040 (B, 36)**.
  - Power at a true ratio of 1.5 is 0.50 per part, **0.25 for both parts**. At 2.0 it is 0.99. At the comparator's own values (2.33 / 1.53) it is about 1.0 / 0.69.
  - Below 0.5 at the claim's 1.5, so the IP-1 later read **MEC-TFSTOPSLIP-SESS-L** (January 2027) is registered with the block.
  - **A bias against the claim.** The Part A placebo's null median ln ratio is -0.15: the p90 of a small, few-day cell sits about 14 % below the off-hours p90 even with no session effect. Part B's null is -0.01.
- **The later read's feed.** flow_3s's 2026-12-29 partition carries 36 TradFi perps. `audit3.later` pins 25 sources by sha256 (COSTAUD's measure functions, LATEREAD2's frozen c3 builder, session_of, the AUDIT3 rule) and 6 COSTAUD constants. The disk floor (data gap 1, about 2027-01-13) may cut January short. The later read therefore splits the collected days in half rather than splitting on fixed dates.

## 5. Fixed before registration (each before any outcome)

1. **Closes from the kline cache, not the lake.** The lake has 29 of 99 tokens, and the cache equals the lake on all the pairs they share. The lake-only rescoring is an arm.
2. **The 102 unpinned lines** (uncommitted `hourly.py`; desk note from D-XSV4-PIN) are excluded from the primary and reported as their own descriptive arm. The stale arm also skips hours whose latest line is unpinned.
3. **First line per S by the earliest as_of.** This matters for one pair (12-13 03:00).
4. **The AUD-XSV4-Q90 contradiction rule.** The ideation reads "contradicts iff lb95 > 0.07 in both parts with the point inside [0.08, 0.12]". The registration reads the bracket as a label ('calibrated'). A point above 0.12 ('under-covers') contradicts over-coverage a fortiori, so it also contradicts.
5. **MEC-TFSTOPSLIP-SESS's contradiction rule** (the ideation gave none). A part fails iff its ub95 < 1.5, and the claim is contradicted iff both parts fail. Its p-value tests ratio <= 1.1 (the ideation's H0).
6. **COSTSESS's construction is kept exactly** (rows, sessions, the 50-row minimum, nearest-rank p90), with SPYUSDT dropped.
