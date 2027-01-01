# EDGE20 premise (D-EDGE20-P): spec A's trade stream and book reproduce, the ideation's randomisation rule is miscalibrated on real noise, and the registered reading is a studentized design null

**Status.** Premise of IDEATION-20 2026-12-30i (d560ecc) programme 8 EDGE20, charter v4. Committed alone, before registration and before any EDGE20 statistic.
- **Code.** `src/ai_trader/research/edge20/` (`common`, `book`, `premise`, `run`, `later`). `run.py` and `later.py` are frozen at this commit. Tests: `tests/test_edge20.py` (7, offline).
- **Outputs.** `data/research/edge20/premise*.json` (0.6 MB, git-ignored).
- **How it ran.** Every job ran under the governor (light slot, `--mb 800`, 1 thread). Nothing was downloaded. No lake, config, crate, desk code, engine, gate, loop, live time stop, stop cap or process was touched. CLUSX's frozen clusters were read, never rebuilt.
- **Not computed here.** Neither id's statistic: no per-trade time-stop difference was summed, and S_clus - S_lab was never formed. The only time-stop values computed are the 512 winners' r72 that TSTOP had already used (RB-1 iv).

## 1. Checks (12 / 12 pass)

| check | result |
|---|---|
| STOPBN's stream | 20 symbols; 1,950 closed trades and 6 open at the data end |
| RB-1 (i): TSTOP's stored cells | winners 166 / 127 / 172 / 51 (E1 / E2 / E3 / HO), closed winners, losers 394 / 342 / 618 / 84, and the share of winner R earned after 72 h 0.692 / 0.760 / 0.720 / 0.486: **exact** |
| RB-1 (ii): EDGE19's stored OVL-STOP44-WS16 cells | D -0.0089 / -0.0169 / +0.0404 / -0.0310, p_hi, p_lo, trade counts and mean R at k 4.0 / 4.4: **exact** (max diff 1e-16) |
| RB-1 (iii): spec A's signal-exit R | the Stepper walk and EDGE19's trend_sleeves.walk give the same trades (entry, net R) in every era: 560 / 469 / 790 / 131; mean R 0.201 / 0.851 / 0.119 / 0.887 |
| RB-1 (iv): the time-stop exit | equals TSTOP's r72 on all 512 winners where TSTOP defined it (diff 0) |
| trades per era | >= 100 in every era |
| TSTOP72 design null calibrated | false pass / contra <= 5 % under both skews in every era (by construction) |
| book candidates | 1,956 from 2021-01-01 (>= 500) |
| both clauses bind in E2 and E3 | yes |
| CLUSCAP design null calibrated | <= 6 % (Monte Carlo tolerance at 250 / 500 placebo pairs) |

## 2. Counts

**The 72 h time stop would fire** (trade still open at entry + 72 h) on 385 / 324 / 518 / 89 of the 560 / 469 / 790 / 131 closed trades (69 / 69 / 66 / 68 %). Arms: 24 h 517 / 414 / 707 / 116; 120 h 328 / 275 / 427 / 74; the labelled post hoc 1,200 h backstop 22 / 16 / 20 / 14. Entries are identical in both arms by construction.

**D-CLUSBLOCK (outcome-free; no R).** The book: spec A's trades from 2021-01-01, first come, 3 slots, a skipped trade not re-entered. The same-bet cap refuses an entry when an open position shares a class. Classes follow the live `clusters_of`: btc_beta (fail closed), plus the sector label (sector arm) or the frozen monthly cluster (cluster arm; btc_beta coins keep only btc_beta).

| era | candidates | admitted: none / sector / clusters 'lab' / 'all' | refused by the clause: sector / lab / all | static footprint on the no-clause book: sector refuses / cluster refuses / both / sector only / cluster only | admitted sets, sector vs lab: both / sector only / cluster only |
|---|---|---|---|---|---|
| E1 2021-22 | 560 | 126 / 101 / 100 / 97 | 294 / 276 / 275 | 93 / 82 / 81 / 12 / 1 | 72 / 29 / 28 |
| E2 2023-24H1 | 469 | 123 / 97 / 106 / 107 | 148 / 139 / 129 | 60 / 52 / 45 / 15 / 7 | 62 / 35 / 44 |
| E3 2024H2-26H1 | 790 | 164 / 144 / 147 / 147 | 274 / 218 / 226 | 101 / 78 / 77 / 24 / 1 | 90 / 54 / 57 |
| HO 2026H2 | 137 | 34 / 31 / 25 / 29 | 16 / 21 / 22 | 19 / 14 / 13 / 6 / 1 | 15 / 16 / 10 |

- **btc_beta dominates both clauses.** On universe L, about half or more of the coins are btc_beta in most months. The monthly mean is 14.4 / 9.9 / 12.4 / 11.6 of 20 per era, with a range of 2-20. So a same-bet cap holds at most one btc_beta coin, and the two clauses differ only among the non-btc_beta coins.
- **On a common state the cluster clause is mostly a subset of the sector clause.** Of the no-clause book's entries, the sector clause would refuse 60-101 per IS era and the clusters 52-82. Nearly all cluster refusals are also sector refusals (cluster-only 1-7).
- **Path dependence turns this into different books.** A refusal frees a slot for a later trade, so the two books' admitted sets differ by 29-57 trades on each side per era. That difference is what OVL-CLUSCAP-WS16 prices.
- **Labels on universe L.** 19 of 20 coins are labelled (BTC is not). So the labelled-coin partition 'lab' covers them, and 'all' differs little.

## 3. PS-1(d): the ideation's rule fails on real noise (amendment 1, before registration)

**OVL-TSTOP72-WS16.** The null worlds keep the real skew. Per trade x = -(R - era mean) of the signal-exit arm: left-skewed, like a difference that truncates big winners. The mirror +(R - mean) is checked too. The 30-day block sums are resampled as whole blocks, 1,000 worlds per skew.

| era | ideation's label-swap test at 0.05: false pass (left) / false contra (right) | studentized block bootstrap at 0.05 | bootstrap's calibrated alpha (grid to 0.005) | **registered: design-null t thresholds lo / hi** |
|---|---|---|---|---|
| E1 | **0.106 / 0.106** | 0.079 / 0.074 | 0.015 | -2.99 / +2.75 |
| E2 | **0.117 / 0.134** | 0.038 / 0.037 | 0.05 | -3.08 / +3.33 |
| E3 | **0.202 / 0.190** | 0.121 / 0.128 | none qualifies | -4.33 / +4.31 |
| HO | 0.013 / 0.075 (right: pass 0.075) | 0.089 (left contra) | none qualifies | -2.86 / +2.90 |

- **Why the label-swap test fails.** A sign flip assumes that each block's difference is symmetric under the null. Spec A's net R is heavy-tailed, with a few very large winners. A block sample that misses the one extreme block has a consistent sign and a small spread, and the flip test reads it as significant. This is EDGE19's lesson one level deeper: EDGE19 calibrated its flip test on label-swapped data, which are symmetric by construction, so that check could not see skew.
- **The registered reading.** D is the mean of the difference per trade. t = D / se, with the CR1 se over the 30-day blocks. pass iff D > 0 and t > hi; contra iff D < 0 and t < lo.
  - hi and lo are the largest q95 and the smallest q05 of t across the two real-noise skews. Each is calibrated at 5 % by construction.
  - t is scale-free. The proxy supplies the shape of the noise, not its size.
  - The label-swap test, the bootstrap and thresholds on D itself (lo / hi -0.45 / +0.45, -1.03 / +0.98, -0.58 / +0.57, -0.84 / +0.79) are companions with no verdict weight.

**OVL-CLUSCAP-WS16.** The null is placebo pairs: at every origin, two independent permutations of the cluster ids among the coins that carry one. This keeps the within-universe same-class pair count and leaves btc_beta unchanged (500 pairs). A second null permutes the sector labels (250 pairs). D is S_1 - S_0 in net R per day, over every 30-day block of the era.
- **The ideation's label-swap test is miscalibrated here too.** On the cluster-structure placebo it passes falsely 8.2 % and contradicts falsely 7.4 % in E3; on the sector structure it contradicts falsely 10.4 % in E3.
- **Registered.** The same design-null t thresholds, from both placebo structures:

| era | lo | hi |
|---|---|---|
| E1 | -1.76 | +1.69 |
| E2 | -1.54 | +1.56 |
| E3 | -2.01 | +1.80 |
| HO | -1.98 | +1.75 |

## 4. IP-1 power (pre-stated effects, fixed here)

| id, effect | E1 | E2 | E3 | HO | joint IS |
|---|---|---|---|---|---|
| OVL-TSTOP72-WS16, contra at -0.10 R per trade (left-skew worlds) | 0.000 | 0.003 | 0.000 | 0.073 | any contra 0.003 |
| same, pass at +0.02 R per trade | 0.058 | 0.055 | 0.056 | 0.019 | 0.0002 |
| context only: contra at -0.50 R per trade (a cost of the size TSTOP's SEEN winner share implies) | 0.046 | 0.005 | 0.000 | 0.160 | |
| OVL-CLUSCAP-WS16, pass at +0.02 R per book trade (placebo pairs) | 0.077 | 0.063 | 0.133 | 0.037 | 0.007 |

- **Reading.** The proxy noise is spec A's full per-trade R dispersion. So power stated on that scale is low even for large effects. The real time-stop difference is expected to be less dispersed than R itself (losers' differences are small), and t is scale-free, so the test on real data is not bound by these numbers.
- **IP-1 later reads.** Both HO powers are below 0.5, so OVL-TSTOP72-WS16-L and OVL-CLUSCAP-WS16-L are registered. Both use lake Bybit universe L, entries 2027-01-04 .. 06-28, read on or after 2027-09-14 (`later.py`, frozen here).

## 5. What is seen, and the mistakes fixed before registration

- **Seen.** Most of OVL-TSTOP72-WS16's winner side is already known.
  - TSTOP reported that the 72 h stop keeps 24-51 % of winner R, and every winner held more than 72 h.
  - The losers' side (the losses the time stop avoids) is not seen. Neither is the net D.
  - Nothing of OVL-CLUSCAP-WS16's R is seen. D-CLUSBLOCK's counts (no R) are computed here.
- **Amendment 1 (miscalibrated rule).** The ideation's block label-swap rule was replaced before registration, as §3 shows, and so was my first replacement, a studentized bootstrap at 0.05. Both are kept as companions.
- **Clause semantics (disclosed).** The live engine uses `correlated()` (shared sector label or btc_beta) only to refuse a hedge of a losing correlated position. Its book limits are 3 open and at most 2 in one direction. It has no per-class cap.
  - The ideation's 'same-bet clause', whose footprint D-CLUSBLOCK counts, is read here as a **cap of one open position per class**. That is the rule a cluster change in at-risk would add.
  - The max-2-same-direction limit and the hedge refusal are not simulated (identical in both arms).
- **First-come book.** A skipped trade is not re-entered later (TRISK convention). In the live engine a persisting signal could enter once a slot frees.
