# LEADS premise: DRVEXT's and CLUSEXIT's numbers reproduce exactly; the Bybit-only driver states are plentiful, the Binance cascades are nearly all BTC-class sell-offs (D-LEADS-P)

**Chain.** IDEATION-24 2027-01-02c (53d0c0d), programme 3 LEADS, charter v4. This is the premise D-LEADS-P. It is committed alone, before registration and before any LEADS statistic: no mean of R72 or hedged R72 by driver point on the Bybit-only stream, and no mean by cascade / one-stop on Binance, has been computed.

- **Code.** `src/ai_trader/research/leads/` (common, premise, run, later). `run.py` and `later.py` are frozen at this commit. Tests: `tests/test_leads.py` (12, offline).
- **Outputs.** `data/research/leads/` (premise.json, premise_rb1.json, census_by.json, census_bn.json, bn_states.npz, premise_nulls.json, premise_nulls_t.npz; about 1.2 MB).
- **How it ran.** Governor light slot, `--mb 1000`, 1 thread. Nothing was downloaded. No lake write. No config, crate, desk code, scripts/ops, frozen code, engine, gate, loop or process was touched.
- **Checks.** 13 / 13 pass.

## 1. RB-1 reproductions (all exact)

| what | reproduced | stored |
|---|---|---|
| EDGE20's closed trades E1 / E2 / E3 / HO | 560 / 469 / 790 / 131 | 560 / 469 / 790 / 131 |
| DRVEXT's bn driver replica vs the frozen `challenge.driver_block` (drvext.premise.rb1_replica, DRVEXT's seed) | 400 / 400 on flag, beta, fav, gaps, levels | 400 / 400 |
| DRVEXT's net R72 contrast per era (res.json) | E1 +0.0211 / E2 +0.0753 / E3 -0.0247 / HO -0.0713, t equal to 1e-9 | same |
| **DRVEXT's BTC-hedged R72 contrast (the seen lead)** | E1 +0.072 (t 1.11), **E2 -0.201 (t -3.80)**, E3 +0.006 (t 0.11), HO -0.081 (t -2.43) | same, to 1e-9 |
| CLUSEXIT's MEC cells (D, se) | IS -0.0313 / 0.0702; HO -0.0515 / 0.1331 | same |
| **CLUSEXIT's 'two or more same-cluster mates stopped' arm (the seen lead)** | **IS -0.0670 (t -1.23, 1,101 states at 84 closes); HO -0.264 (t -0.67, 166 states at 17 closes)** | same, to 1e-9 |
| CLUSEXIT's 'exactly one mate' arm | IS -0.0189 (3,168 states); HO -0.0141 (944) | same |
| **The driver replica on by1h bars**: drvext's `btc_series` / `beta_at` / `point` on 40 random Bybit-only coins and by1h BTCUSDT against the frozen `driver_block` | **400 / 400** on flag, beta, fav, gaps and levels | (new) |

Both leads are therefore the stored numbers, computed by frozen code. Both were seen as bare-t arms in their parents: the two ids are priced as post hoc re-tests (section 5).

## 2. Census (counts only)

**Bybit-only stream (DRVHEDGE).** Every trade of BYSTREAM's frozen stream (no BTC trade exists on it); states are the 4h closes of trades open at least 24 h.

| segment | states | trades | coins | on / off (finite hR72) | on share | coverage | blocks |
|---|---|---|---|---|---|---|---|
| IS 2025-02 .. 2026-06 | 784,009 | 8,182 | 529 | 113,082 / 504,634 | 18.4 % | 100 % | 18 |
| HO 2026-07 .. 12 | 353,608 | 2,354 | 468 | 34,841 / 166,542 | 17.1 % | 95.8 % | 7 |

- On states are 74 % shorts in IS (37,707 longs / 106,883 shorts), like the stream itself (shorts dominate Bybit-only spec A).
- The coin's 30-day beta to BTC has median 1.32 in IS (q05 0.52, q95 2.25) and 0.97 in HO.
- 318,518 states have no R72: trades still open at the end of coins whose by1h files stop earlier (delisted coins), and the last 72 h. BTC's by1h file ends 2026-12-18, so no state after 12-15 has an outcome. Beta is missing only where R72 is missing.
- The driver point is on at 1,161 distinct 4h closes in IS; 6,404 of 8,182 trades have at least one on state.

**Binance universe-L stream (CASC2).** EDGE20's stream: 1,950 closed and 6 open trades, 1,069 stop exits. Pairs (survivor open at least 24 h, same direction, different coin, at the first 4h close at or after the mate's stop print): 6,572 in IS.

| cell | stop events | universe states | cascade (>= 2 same-bet mates) | one-stop | cascade closes | blocks with a cascade |
|---|---|---|---|---|---|---|
| IS (E1-E3) | 999 | 3,680 | **434** | 1,906 | 87 | 40 of 66 |
| E1 | 283 | 1,220 | 142 | 756 | 26 | 15 |
| E2 | 272 | 845 | 78 | 356 | 20 | 9 |
| E3 | 444 | 1,615 | 214 | 794 | 41 | 16 |
| HO | 70 | 292 | **20** | 109 | 5 | 5 |

**Premise finding 1: Binance 'cascades' are BTC-class sell-offs, not cluster events.** CLUSX's frozen bn1h rows exclude btc_beta coins from every cluster. On universe L most coins are btc_beta (13 of 19 alts at the 2027-01 origin, 17 in 2025-07), and in 2021 no coin had the 720 h of history a cluster needs (the live rule then fails closed to btc_beta). Read through the live rule's same-bet classes (edge20.book.Classes: the btc_beta class shares one class with BTC), 408 of the 434 IS cascade states sit in the btc_beta class, 21 in a real cluster. With clusters only (no btc_beta class) there are 17 cascade states in five years. So on bn the question can only be asked of same-bet classes as the live rule defines them, and a cascade there is two or more same-direction BTC-class trades stopping at one close: a market-wide stop burst.

## 3. PS-1(d): the real-design nulls, and two fixes made before registration

**DRVHEDGE (DRVEXT's A1 families plus CHMOM's random-walk worlds).** Per segment and outcome: (A) BTC's two gap series shifted circularly by >= 90 days (40 shifts x 250 whole-block resamples, both signs); (B) circular re-pairing with B 30 / 90 days, both signs; (C) 200 raw placebo worlds, both signs and one-sided; (RW) 100 random-walk worlds keeping each state's sigma_1h, stop distance and real label. Lines = the widest q05 / q95.

| segment, outcome | lo / hi | false pass / contra per family | out of design (60 fresh raw shifts) | bare t at 1.645 on raw worlds | power at -0.10 / -0.20 / -0.30 (min; x 0.5) |
|---|---|---|---|---|---|
| **IS hR72 (registered)** | **-2.215 / 2.013** | <= 5 % | 1.7 % / 1.7 % | 10 % false pass | 0.54 / **0.95** / 1.00 (0.27 / **0.48** / 0.50) |
| IS net R72 (arm) | -2.273 / 1.802 | <= 5 % | 5.0 % / 0 % | 9.6 % | 0.28 / 0.76 / 0.97 |
| IS basket-hedged R72 (arm) | -2.215 / 1.869 | <= 5 % | 3.3 % / 6.7 % | 5 % | 1.00 at every effect |
| **HO hR72 (registered)** | **-2.440 / 2.440** | <= 5 % | 3.3 % / 0 % | 8.1 % | 0.32 / **0.75** / 0.94 |
| HO net R72 (arm) | -2.336 / 2.336 | <= 5 % | 6.7 % / 3.3 % | 9.6 % | 0.20 / 0.51 / 0.75 |
| HO basket-hedged R72 (arm) | -3.061 / 3.061 | <= 5 % | 0 % / 1.7 % | 4.2 % | 0.95 / 1.00 / 1.00 |

- The random-walk worlds centre at t -0.44 in IS (sd 1.14): on states sit at a slightly different stop geometry, and hourly stop monitoring gives R72 a small positive mechanical bias that depends on it (CHMOM's caveat). This family sets IS lo (-2.215); without it lo would be -2.013.
- The raw placebo worlds also centre below zero (t -0.24 IS): the side composition DRVEXT's amendment A1 found. The one-sided raw family is kept.
- A bare t at -1.645 would falsely pass 10 % of raw placebo worlds.

**Fix 1 (disclosed): the hedge.** The ideation wrote hR72 as R72 minus 'the basket's' signed 72 h move. But the lead is 'alts lag BTC's extension': the seen number (E2 -0.201) is DRVEXT's BTC-beta hedge, R72 - beta x side x BTC's log change over R72's window / |ln(stop / entry)|. An alt basket would share the common lag of alts behind BTC and cancel it by construction: the question would become 'does this alt lag other alts'. The registered statistic is therefore DRVEXT's own hedged construction (the lead as seen). The basket version (SPECLIQ's frozen Bybit-only basket, CLUSEXIT's hedged arm) is kept as a pre-stated arm with its own lines. No number of either was computed before this choice.

**CASC2 (CLUSEXIT's families plus random-walk worlds).** Per cell and outcome: persistent / renamed / monthly placebo partitions of each origin's eligible pool (pairs stay on the real eligible pool; 1,000 each), day-shifted labels (1,000), whole-block bootstrap of both skews (1,000 each), random-walk worlds (500).

| cell, outcome | lo / hi | median t of the placebo partitions | block-only lines' false pass on placebo partitions | power at -0.10 / -0.20 / -0.30 (min; block-only; x 0.5) |
|---|---|---|---|---|
| **IS net R72 (registered)** | **-2.598 / 1.898** | **-1.50 to -1.55** | **30-32 %** (bare t 40-44 %) | 0.04 / **0.13** / 0.27 (0.06 / 0.38 / 0.77; haircut **0.07** at -0.20) |
| IS basket-hedged R72 (arm) | -1.779 / 1.891 | -0.42 to -0.48 | 4-5 % | 0.48 / 0.97 / 1.00 |
| E1 / E2 / E3 net | -2.07 / 2.09; -2.87 / 2.60; -3.08 / 2.17 | -0.24 to -0.36; -0.49 to -0.67; -1.99 to -2.01 | 0; 0; **50-52 %** | at -0.20: 0.09; 0.02; 0.09 |
| **HO net R72** | **-16.75 / 11.42** | -1.1 to -1.2 | | 0.00 |
| HO basket-hedged (arm) | -6.04 / 9.57 | | | 0.01 |

**Premise finding 2: on Binance a naive cascade rule would 'find' the lead under random partitions.** Under size-preserving random partitions the cascade vs one-stop contrast of net R72 already sits at t -1.5 in IS (-2.0 in E3). Cascades in any partition fall on the closes with the most stops, and those closes are followed by worse 72 h outcomes for every open trade (busy-close timing). A rule using the bootstrap lines alone would falsely pass 30-32 % of placebo worlds in IS and 50 % in E3; a bare t at -1.645, 40-44 %. The widest-line rule the ideation names is calibrated by construction (every family <= 5 %), and it is kept. No rule change is needed, but the price is power: 0.13 at a true -0.20 R72 (0.07 after DCHK22's haircut). Hedging the basket removes most of the busy-close drift (placebo centre -0.45) and gives power 0.97; it stays an arm, because the registered question is the ideation's net R72.

**Fix 2 (disclosed): the same-bet code table.** The ideation said 'frozen bn1h clusters'. Read literally, CLUSX's rows drop every btc_beta coin and leave 17 cascade states in five years (finding 1). The registered table is edge20.book.Classes('lab'), i.e. the live rule's classes: code 0 for the btc_beta class (BTC, coins with |BTC correlation| > 0.7, and coins too young to cluster), a code per non-singleton 'lab' cluster, else no class. Arms: the 'all' partition with the btc_beta class, and 'lab' clusters alone.

## 4. IP-1

- **MEC-DRVHEDGE-BY:** HO power at -0.20 hR72 is 0.75 (>= 0.5): no later read is added. A Bybit-only 2027 read would in any case need a by1h refresh, which is the user's decision.
- **MEC-CASC2-BN:** HO power is 0.00 (20 cascade states in 6 blocks): **MEC-CASC2-BN-L** is added, on 2027 H1 states on the lake's Bybit universe-L bars (edge19.later.bybit_stream as of 2027-09-07, walked at k 4.0 from 2026-09-01, the last frozen bn1h origin 2027-01-01), read on or after 2027-09-14, lines recomputed on the window (`leads.later.read_casc2`, frozen here).

## 5. Pricing (charter v4), families, what was seen

- **Both ids are post hoc re-tests.** Each lead was seen as a bare-t arm in its parent on another venue (DRVEXT's hedged E2 -0.201, t -3.80 on bn; CLUSEXIT's cascade arm -0.067 IS / -0.26 HO on by). Charter v4 keeps /3 and the 0.03 cap for post hoc kinds: analyst 0.25 -> 0.083 -> **0.03**. The ideation's mechanical pricing (0.25 / 1.5 = 0.167, L 0.5) is disclosed as the counter-reading, not used.
- **Family:** DESKAUD, the label of both parents -> FORECAST (ledger.family_of on origin's trials.yaml; n_trials 1,771). PROGRAM 14,128.
- **Seen before writing:** DRVEXT's and CLUSEXIT's reports and stored results (the two leads), this premise's counts, lines and powers. A smoke of run.py on scrambled outcomes (t(3) noise in every outcome) printed key names only.
- **Not computed:** any mean of R72 or hedged R72 by driver point on by, any cascade / one-stop mean on bn.

## 6. Mistakes (disclosed)

- **Two interpreter calls ran outside the governor while coding this premise.** (1) A `python3 -c "print(1)"` typed by mistake into a grep line: the system interpreter printed 1 and exited; it read nothing. (2) An ungoverned `.venv` interpreter with an empty heredoc (a no-op placeholder); it hung on its input until stopped from this session about two minutes later. It read no data and wrote no file. Every data job ran under the governor.
- **The DRVHEDGE panel (about 63 MB) was first written to data/research/leads/,** over the 20 MB budget. It was moved to the session scratch directory (not deleted), and the panel is now rebuilt from the frozen inputs wherever it is needed and checked against a fingerprint stored in census_by.json. The DRVHEDGE nulls were re-run from the rebuilt panel and matched the first run exactly.
