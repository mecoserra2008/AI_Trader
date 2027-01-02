# BYBOOK premise (D-BYBOOK-P): the Bybit-only pairs and book reproduce, two ideation-era rules are miscalibrated on the real design, and the registered lines are the widest across placebo structures

IDEATION-22 2027-01-02a (commit f450e59), programme 2 BYBOOK; charter v4.

- **Status.** Premise, committed alone, before registration and before any BYBOOK statistic.
- **Stream.** BYSTREAM's frozen stream (D-BYSTREAM-P, result 80a83ab).
- **Code.** src/ai_trader/research/bybook/ (`common`, `premise`, `run`, `later`). `run.py` and `later.py` are frozen at this commit. Tests: tests/test_bybook.py (6, offline).
- **Outputs.** data/research/bybook/premise*.json (0.3 MB).
- **How it ran.** Every job ran under the governor (light slot, --mb 1200, 1 thread). Nothing was downloaded. No lake, config, crate, desk code, scripts/ops, frozen code, engine, gate, loop or process was touched.

## 1. Checks (8 / 8 pass)

| check | result |
|---|---|
| BYSTREAM gate | premise all_pass; stream sha256 cc24e2850ee84d56 unchanged |
| RB-1: pair census equals D-BYSTREAM-P | 'unlab' eligible same-direction pairs 768,129 / 201,355, same-cluster 14,222 / 3,032 (IS / HO): exact |
| RB-1: 3-slot book equals D-BYSTREAM-P | admitted 107 / 24, slot-refused 9,264 / 2,351: exact |
| same-cluster pairs >= 20 per segment | yes |
| persistent placebo centred on 1 | medians 1.003 / 0.977 |
| MEC registered lines calibrated | false pass / contra <= 5 % on every structure |
| admitted closed trades in IS >= 30 | 107 |
| REFUSED registered t lines calibrated | <= 5 % on both structures |

## 2. MEC-CLUS-JOINTSTOP-BY: the placebo structure matters (PS-1(d))

**Sample.** Pairs of concurrent same-direction trades on different coins; the era and the cluster origin are those of the later entry.

- Both coins must be in CLUSX's frozen by1h 'unlab' partition at that origin. 'unlab' is the unlabelled Bybit-only core; the by1h file has no 'lab' partition.
- J = 1 when both trades exit by their stop within 24 h of each other.
- rho = P(J | same cluster) / pbar, where pbar is pooled over 400 persistent relabels.
- J was computed on every pair because the nulls need it. The real rho was not computed here.

**Nulls.** Three placebo structures, 1,000 worlds each:

| segment | structure | q05 | median | q95 | median same pairs |
|---|---|---|---|---|---|
| IS | persistent relabel (same-size random partitions; CLUSRISK's first placebo) | 0.852 | 1.003 | 1.178 | 10,779 |
| IS | **renamed coins** (the real code table on randomly renamed coins) | **0.798** | 1.031 | **1.330** | 3,496 |
| IS | monthly relabel (budget-matched random pairs) | 0.850 | 0.996 | 1.180 | 10,756 |
| HO | persistent | 0.702 | 0.977 | 1.332 | 3,056 |
| HO | **renamed** | **0.575** | 1.036 | **1.728** | 808 |
| HO | monthly | 0.697 | 0.977 | 1.356 | 3,055 |

- **The real clusters sit on coins that trade at the same time.** They give 14,222 concurrent same-cluster pairs in IS. Relabels of the same pools give about 10,800, and renamed worlds give about 3,500, because renaming moves whole real clusters onto random coins.
- **The ideation-era line is miscalibrated on renamed worlds.** This is the line from the persistent placebo alone, CLUSRISK's first placebo.
  - IS: it falsely contradicts **10.5 %** of renamed worlds (false pass 0.7 %, because the 1.5 floor binds).
  - HO: it falsely passes **11.5 %** and falsely contradicts **14.5 %**.
- **Fix, before registration.** The registered lines are the widest q95 / q05 over the three structures:
  - IS: hi 1.330, lo 0.798, so a pass needs rho > max(1.5, 1.330) = **1.5**;
  - HO: hi 1.728, lo 0.575, so a pass needs rho > **1.728**.
  - At these lines, no structure passes or contradicts falsely more than 5.0 %.

**Power (IP-1).** The ratio is planted in **day clusters**: whole days of same pairs are switched to J = 1, because real co-stops cluster on crash days. CLUSRISK found independent Bernoulli planting optimistic.

| true ratio | IS (persistent / renamed) | HO (persistent / renamed) |
|---|---|---|
| 1.5 | 0.45 / 0.45 | 0.25 / 0.24 |
| **2.0 (pre-stated)** | **0.99 / 0.98** | **0.67 / 0.64** |
| 3.0 | 1.00 / 1.00 | 0.98 / 0.94 |
| 2.0, Bernoulli planting (comparison) | 1.00 / 1.00 | 0.92 / 0.83 |

The HO power at 2.0 is 0.64 (>= 0.5), so IP-1 does not require a later read. MEC-CLUS-JOINTSTOP-BY-L is still registered because the ideation asks for it (item 13). It is blocked until a by1h refresh.

## 3. MEC-REFUSED-BY: the ideation's non-inferiority line is liberal (PS-1(d))

**Design.** The book is first-come with 3 slots and no class cap, as the live engine runs it.

- Ties at one entry time are broken by symbol name; a skipped trade is not re-entered.
- A = admitted trades, F = slot-refused trades, both closed only.
- D = mean net R(F) - mean net R(A).
- se is the linearised CR1 over 30-day entry blocks (18 in IS, 6 in HO).
- The real D was not computed here.

**Nulls of t = D / se.**

- **N1, within-block label permutation.** The F / A labels of the real closed book trades are shuffled inside each 30-day block, keeping the counts. This gives true D = 0 with real heavy tails. 1,000 worlds.
- **N2, within-day arrival replay.** Each trade's entry moves to a random 4h close of its own UTC day, its exit moves with it, ties are random, and the book is re-run. This keeps real trades and real R; only the order within a day is random. 500 worlds.
  - N2 is centred at its mean. The mean is stored in premise_nulls_b.json and was not printed or inspected.

| segment | t q05 / q95, N1 | t q05 / q95, N2 | **registered lo_t / hi_t** | ideation's NI line (replay spread): false pass at D = -0.10 | ideation's contra rule (D < replay q05): false contra on N1 |
|---|---|---|---|---|---|
| IS | -1.14 / 2.50 | -1.33 / 2.12 | **-1.327 / 2.498** | **0.109** | 0.035 |
| HO | -1.30 / 3.67 | -1.38 / 4.87 | **-1.377 / 4.874** | **0.126** | 0.013 |

- **The ideation's line fails.** The ideation's non-inferiority line is D minus the replay null's upper half-width. It falsely passes 10.9 % / 12.6 % at the margin. The replay spread measures only the order-within-day noise: its sd is 0.20 / 0.90 R, against 0.18 / 0.49 for N1. It does not measure the heavy-tailed sampling of about 100 admitted trades.
- **Registered reading (EDGE20 / TSTOPX's studentized construction).**
  - Pass iff D > -0.10 and t_NI = (D + 0.10) / se > hi_t.
  - Contradict iff t0 = D / se < lo_t.
  - Both t lines are the widest over N1 and N2. Sizes are at most 5 % on each structure.
- **The t distribution is skewed right** (IS q95 2.5 against q05 -1.1 to -1.3). A few large winners in the ~100 admitted trades dominate its upper tail.

**Power (IP-1, N1 worlds shifted by a true D).**

| true D | IS | HO |
|---|---|---|
| **0 (pre-stated: refused as good as admitted)** | **0.13** | **0.03** |
| -0.05 | 0.09 | 0.02 |
| +0.10 | 0.25 | 0.05 |

- **Inconclusive is the expected outcome.** The book admits 107 of 9,371 IS candidates, so the admitted side limits power.
- **IP-1 applies.** HO power is below 0.5, so MEC-REFUSED-BY-L is registered. Like the joint-stop read, it is blocked until a by1h refresh.

## 4. Disclosures

- **One regime.** Bybit-only entries run from 2025-02 .. 2026-06, then HO 2026-07 .. 12-28. No cross-regime claim is possible.
- **Seen before registration.** Every number in D-BYSTREAM-P and the parents' reports, plus this premise's census, null quantiles and powers.
- **A smoke test printed a scrambled ratio.** After this premise, a smoke test of run.py and later.py ran on a **scrambled** stream: R was replaced by t(3) noise and the exit types were permuted at random across trades.
  - It printed a joint-'stop' ratio of 1.43 / 1.34 (IS / HO) on those random exit labels.
  - That is a reading of same-cluster co-exit timing, not of the registered statistic. It shows that same-cluster trades exit close together whatever the exit type.
  - The registered statistic needs both exits to be real stops. No rule was changed after seeing this.
  - The smoke's verdict lines are noise by construction.
- **Later reads not exercised.** later.py was smoke-run on 2025 rows only; no 2027 data exist on disk.
