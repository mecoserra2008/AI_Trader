# CLUSRISK premise (D-CLUSRISK-P), 2027-01-01

IDEATION-21 2027-01-01a (commit eb92584), programme CLUSRISK, charter v4. Committed alone, before registration and before any
CLUSRISK statistic.

- **Code:** src/ai_trader/research/clusrisk/ (common, premise, run, later; run.py and later.py are frozen with this commit),
  tests/test_clusrisk.py (9 offline tests).
- **Outputs:** data/research/clusrisk/premise{,_a,_b,_c}.json and premise_nulls_{a,b}.json (0.5 MB).
- **Jobs:** every job ran under the governor (light slot, --mb 1000 or less, 1 thread). Peak 448 MB, rc 0. Parts a, b and c
  took about 40 s each.
- **Result:** 11 of 11 checks pass.
- **Not computed:** the same-cluster joint-stop ratio rho on the real clusters, and either real book's ES5. J is computed on every
  pair because the placebo nulls need it. Its level (the comparator pbar) is stored in premise_nulls_a.json and was not printed.
- **Untouched:** nothing was downloaded. No lake write, no config change. No crate, desk code, scripts/ops, frozen code (clusx,
  edge20), engine, gate or desk loop was touched, and no process was started or stopped.

## 1. RB-1 reproductions (all exact)

| check | reproduced | stored |
|---|---|---|
| EDGE20's closed spec A trades per era (E1 / E2 / E3 / HO) | 560 / 469 / 790 / 131 (1,950; 6 open) | 560 / 469 / 790 / 131; n_closed 1,950 |
| D-CLUSBLOCK counts (edge20.premise.clusblock_counts, every era, book and overlap) | identical dict | data/research/edge20/premise_b.json |
| candidates of the book | 1,956 | 1,956 |
| admitted-set hashes of the four books (none / sector / lab / all) | af94ce26 / 342dfde4 / b7b97da5 / 16049fcc | res.json: identical |
| CLUSX OSA-ALTBETA-CLAUSE E3 D (clusx.alt.era_blocks + era_stat, CLUSTR's bn1h panel) | +0.092917 (23 origins, se 0.03256) | +0.092917 (23, 0.03256), diff 0 |
| this module's code table vs clusx.frozen.same_bet | agrees on 27,198 pair checks ('lab' and 'all') | |

## 2. Pair census (no outcome)

The sample is concurrent pairs of spec A trades on different coins, with the era set by the later entry. 'Eligible' means both
coins sit in the partition at that origin: not btc_beta, with 720 h of history, and labelled for 'lab'.

| era | trades | pairs | same direction | eligible ('lab') | same cluster 'lab' (distinct coin pairs) | same cluster 'all' | same label | same cluster, opposite direction |
|---|---|---|---|---|---|---|---|---|
| E1 2021-22 | 560 | 5,138 | 3,857 | 569 | 132 (56) | 152 | 81 | 49 |
| **E2 2023-24H1** | 469 | 4,387 | 3,061 | 1,187 | **184 (63)** | 171 | 183 | 58 |
| **E3 2024H2-26H1** | 790 | 8,012 | 5,702 | 1,185 | **154 (43)** | 123 | 228 | 53 |
| HO 2026-07 .. 12-27 | 137 | 1,391 | 979 | 350 | 78 (44) | 84 | 65 | 17 |

- **Few universe-L coins are in the partition.** Most of the 20 coins are btc_beta at most origins. The eligible pool is 0-16
  coins per origin: 0 in 2021-01 and 2022-07, 13-16 in 2023-24, 3-6 since 2025-07.
- **Same-cluster pairs are concentrated.** In E3, 154 pairs fall on 43 coin pairs, and the largest coin pair holds 9.7 % of them.

## 3. PS-1(d): the joint-stop ratio's null (MEC-CLUS-JOINTSTOP)

**Statistic.** rho = P(J | same cluster) / pbar.

- J = 1 when both trades exit by their stop within 24 h of each other.
- pbar = P(J | same placebo cluster), pooled over 400 size-preserving random relabels of each origin's eligible pool. These are
  the budget-matched random pairs.

**Placebo worlds.** In each world the real clusters are replaced by a placebo (1,000 worlds per structure, per era).

- **(i) Persistent relabel.** One random key per coin, so a placebo pairing stays fixed while the pool is stable.
- **(ii) The same on the sector-label structure.**
- **(iii) Monthly re-drawn ids.** This is EDGE20's Classes.permuted, kept as a companion.
- **(iv) Renamed (amendment 1).** A random renaming of the 20 coins is applied to the whole code table, and pairs stay restricted
  to the real eligible pool.

### Mistake found and fixed before registration (amendment 1)

- **The first run's placebos were too even.** The first run used (i) and (ii). Their same-cluster pairs spread over more coin
  pairs than the real clusters do, with the top pair holding about half the real share.
  - E2: 71-82 distinct coin pairs in placebo worlds against 63 real.
  - E3: 51-64 against 43 real.
  - The persistent key breaks whenever the pool changes, and it changes monthly.
- **Renaming keeps the real concentration.** It gives 27-46 distinct pairs (top share 0.10-0.12), with fewer pairs because
  eligibility does not follow the renaming.
- **The first run's thresholds falsely pass on renamed worlds:**
  - false pass: 17.3 % / 9.5 % / 12.9 % (E1 / E2 / E3);
  - false contra: 10.5 % / 13.4 % / 11.3 %;
  - HO: 6.8 % / 23.9 %;
  - the monthly ids' thresholds do the same (9.5-18.4 % false pass).
- **This repeats EDGE20's lesson.** A null that is lighter-tailed than the data's dependence passes too often.
- **Registered thresholds.** hi and lo are the widest q95 / q05 over (i), (ii) and (iv).

| era | hi | lo | q95 persistent / sector / renamed | median null (persistent / renamed) | false pass (i / ii / iv) | false contra (i / ii / iv) |
|---|---|---|---|---|---|---|
| E1 | 1.994 | 0.350 | 1.525 / 1.473 / 1.994 | 0.992 / 1.025 | 0.004 / 0.000 / 0.050 | 0.002 / 0.015 / 0.050 |
| **E2** | **1.625** | **0.497** | 1.383 / 1.377 / 1.625 | 0.984 / 0.987 | 0.006 / 0.002 / 0.050 | 0.008 / 0.007 / 0.050 |
| **E3** | **1.696** | **0.476** | 1.349 / 1.252 / 1.696 | 0.963 / 1.061 | 0.002 / 0.000 / 0.050 | 0.003 / 0.000 / 0.049 |
| HO | 2.234 | 0.000 | 1.931 / 2.126 / 2.234 | 0.965 / 0.821 | 0.012 / 0.041 / 0.049 | 0 / 0 / 0 |

- **Placebo 1.0 by construction.** The persistent null's median is 0.96-0.99.
- **HO cannot contradict.** Renamed HO worlds often have no joint stop among their few pairs, so lo = 0.
- **The rule:**
  - pass iff rho > 1.5 and rho > hi (calibrated lower bound rho / hi > 1);
  - contra iff rho < lo (upper bound rho / lo < 1).
- **The nominal rule is checked and not used.** It is a 30-day block bootstrap, with pass when its percentile lower bound is
  above 1 and rho > 1.5. On 300 worlds per era its false pass is 0.7-2.0 % (persistent) and 3.0-4.7 % (renamed). It is not
  miscalibrated here, and it is reported as a companion.

**IP-1 power.** The planted ratio is added as independent Bernoulli joint stops among same pairs. This is optimistic, because real
joint stops cluster in days.

| era | true ratio 1.5 | 2.0 (pre-stated) | 3.0 | renamed worlds at 2.0 (fewer pairs: a floor) |
|---|---|---|---|---|
| E2 | 0.32 | **0.89** | 1.00 | 0.79 |
| E3 | 0.20 | **0.84** | 1.00 | 0.79 |
| HO | 0.13 | **0.36** | 0.77 | 0.36 |

- **Joint IS power at 2.0: 0.75.**
- **HO power 0.36 is below 0.5,** so MEC-CLUS-JOINTSTOP-L is needed: 2027 H1 entries on the lake's Bybit universe L, with
  EDGE20's lake partitions (clusrisk.later.read_mec).

## 4. OSA-CLUSRISK-BOOK: the books, the drop rule and the placebo-pair null

- **The books differ enough to run.** The sector-clause and cluster-clause books admit 373 and 378 trades. Their open sets differ
  on 53 % / 66 % / 84 % / 83 % of days (E1 / E2 / E3 / HO; outcome-free). The ideation's drop rule (< 10 % in an IS era) does not
  fire.
- **Daily marks.** Each book's daily net R is marked to market at UTC day ends with trend_sleeves.net_r (peg entry, taker exit).
  The marks sum to each trade's own net R (max |diff| 1.8e-15).
- **The null is EDGE20's placebo-pair construction, with ES5 differences in place of per-day R:**
  - cluster-structure pairs with monthly ids (500);
  - sector-structure pairs (250);
  - cluster pairs with persistent ids (250; added here).

| era | hi | lo | q05 / q95 cluster monthly | sector | cluster persistent | swap companion false pass / contra on 200 placebo pairs |
|---|---|---|---|---|---|---|
| E1 | 0.343 | -0.369 | -0.109 / 0.096 | -0.369 / 0.343 | -0.102 / 0.119 | 0.040 / 0.040 |
| **E2** | **2.216** | **-2.290** | -0.676 / 0.720 | -2.290 / 2.216 | -0.701 / 0.835 | 0.010 / 0.025 |
| **E3** | **1.150** | **-0.499** | -0.152 / 0.155 | -0.499 / 1.150 | -0.154 / 0.162 | 0.045 / 0.020 |
| HO | 0.824 | -0.798 | -0.479 / 0.463 | -0.798 / 0.824 | -0.564 / 0.516 | 0 / 0 |

- **The rule:** pass iff D = ES5_clus - ES5_lab > 0 and > hi; contra iff D < 0 and < lo. False rates are at most 5.2 % on
  every structure.
- **The sector structure sets the thresholds.** Random sector-sized clauses refuse many more trades than random cluster-sized
  ones, so their books differ more.
- **The ideation's block label-swap on ES5 differences** is within 0-4.5 % on cluster placebo pairs. It is kept as a companion.
- **IP-1 power** (placebo D shifted by the effect, against the registered hi): **0.00** at +0.10 R per day, the pre-stated
  effect, in E2 and E3. It is 0.00-0.01 at +0.05 / +0.20, and HO is 0.01-0.02.
- **Honest reading: this id can only come back inconclusive unless the effect is very large.** The ideation's 0.10 was
  optimistic. It is registered anyway, with a later read, because the books are not near-identical and the record should exist.
  OSA-CLUSRISK-BOOK-L is clusrisk.later.read_osa.

## 5. What is registered next

- **MEC-CLUS-JOINTSTOP** (mechanical, 0.26): 'lab' partition, 24 h window, IS E2 and E3, HO reported, with the thresholds above.
  - Arms: same label, 12 / 48 h windows, 'all', opposite direction, two-btc_beta pairs, and the nominal bootstrap.
  - **The by4h Bybit-only arm is not run** (time budget). It has no verdict weight.
- **OSA-CLUSRISK-BOOK** (own structural, 0.20).
- **D-CLUSRISK-P** (descriptive), and the two -L reads.
- **Families.** Both take CLUSX's registry label, DESKAUD. The assembly step of the run checks it with ledger.family_of on
  origin's trials.yaml (expected FORECAST).
- **tier3a.** Neither id is eligible (measurement and risk claims).
