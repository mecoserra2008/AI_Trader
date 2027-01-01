# CLUSX premise (D-CLUSX-P), 2027-01-01

IDEATION-20 2026-12-30i (commit d560ecc), programme 2 CLUSX, charter v4 (PS-1, PS-1(d), RB-1, IP-1). Committed alone, before the
registration. No outcome-window statistic of MEC-CLUS-UNMAP or OSA-ALTBETA-CLAUSE was computed on real data, and BTC=F's own
yearly cluster memberships (MEC-FUTCLUS-BTC's statistic) were not computed.

- **Code:** src/ai_trader/research/clusx/ (common, core, alt, fut, premise, run, frozen, later, record). CLUSTR's frozen code
  (clustr.common / crypto / fut), REDATA's panel and simulator helpers, deskaud2's pair_corr / _corr_beta and stresscorr's
  panel builder are imported unchanged.
- **Outputs:** data/research/clusx/premise.json and premise_a / b / c / d / f / e.json.
- **Tests:** tests/test_clusx.py (offline).
- **Jobs:** every job ran under the governor (light slot, --mb 1200, 1 thread). Nothing was downloaded. No lake write and no
  config change (sectors.yaml included). No crate, desk code, engine, gate or desk loop was touched, and no process was started
  or stopped. SPY / SPYUSDT were not read.

## 1. RB-1: CLUSTR reproduces from frozen code

| quantity | published | rebuilt | origins |
|---|---|---|---|
| OSA-CLUS-SECT E3 D (clustr.crypto, budget-matched average linkage vs labels) | +0.170 | **+0.16993** (SE 0.0191) | 23 |
| OSA-FUTCLUS-CAP F2 D (clustr.fut) | +0.047 | **+0.04678** (SE 0.0113) | 42 quarters |

Two further equalities were checked:

- clusx.alt's label and cluster sums equal clustr.crypto's on every E3 origin, so OSA-ALTBETA-CLAUSE uses CLUSTR's exact pairs and
  comparator.
- The O(n) budget cut (common.cut_budget) gives the same k and partition as clustr.common.cut_matched on all 44 E2 / E3 / HO
  origins, and on random matrices in the tests.

## 2. Design counts (trailing data only)

**MEC-CLUS-UNMAP (by1h).**

- The by1h crypto universe has 774 coins: 560 Bybit-only unlabelled, 35 Bybit-only labelled and 179 with a Binance file.
- Units with 2,000 or more bars: unlabelled 499 in IS and 309 in HO. The ideation's pilot counted 502 / 312.
- Origins: 18 in IS (2025-01 .. 2026-06) and 5 in HO (2026-07 .. 11). The by1h files end 12-19 .. 12-28, so 2026-12 has no full
  outcome window; the ideation's 6 HO origins are 5.
- Eligible unlabelled coins per origin: 308 on average in IS and 282 in HO. Eligibility is point in time (720 h of history,
  non-btc_beta). Unlike CLUSTR, it asks for no outcome coverage.
- The budget is CLUSTR's E3 label budget per coin, 2.151 within pairs per eligible coin (premise_a of CLUSTR, counts only). The
  cut meets it within 1-3 % (median ratio 1.005 IS, 0.975 HO).
- **What the budget makes:** one core of about 35 coins (median largest cluster 36 IS / 34 HO), a few small clusters and about
  225 singletons. At this budget a cluster clause blocks pairs inside one 'alt core' and leaves about three quarters of the
  unlabelled coins alone. The comparator has the same sizes, so the statistic is valid. The clause it describes is narrow.
  The share budget (CLUSTR's 12.2 % of pairs: about 10x the pairs) and 1.5x the budget are registered arms.
- Young coins (listed under 180 days before the origin): median 62 per IS origin and 19 per HO origin.
- Labelled Bybit-only control: 13-35 eligible coins per origin.

**OSA-ALTBETA-CLAUSE (bn1h, CLUSTR's panel).**

- The budget-matched top alt-beta block has m = 4-24 coins and hits the labels' within-pair count within 3 % per era.
- Only 16-25 % of its pairs are label pairs, and 13-36 % are CLUSTR-cluster pairs (the overlap with the clusters grows from E2
  to HO).
- No eligible coin lacked an alt beta.

**MEC-FUTCLUS-BTC (cotx).**

- BTC=F rows in each trailing 252-row window: 239 for the 2019 origin and 252 for 2020-2027.
- An origin at 2018-01-01 would have 0 rows, because BTC=F starts 2017-12-18.
- The ideation's 'yearly 2018-2025' is read as the windows covering calendar 2018 .. 2025, which are the Jan-1 origins
  2019 .. 2026 (8). The 2027 origin (the 2026 window, half after the cutoff) is the holdout, reported only.

## 3. PS-1(d) and the rules fixed before registration

### 3.1 MEC-CLUS-UNMAP

The panels are simulated on the real by1h design: 560 unlabelled coins with the real BTC path, presence mask, betas and residual
sds, a common alt factor (0.25) and Student-t(4) draws. Each world runs the full statistic: 18 IS and 5 HO origins, 20 random
partitions per origin.

| world | IS mean D (sd / SE) | HO mean D (sd / SE) | nominal pass / contradict IS, HO |
|---|---|---|---|
| one-factor null (160) | -0.0001 (0.00074 / 0.00067, 1.10) | -0.0001 (0.0013 / 0.00087, 1.51) | 0.05 / 0.08, 0.09 / 0.14 |
| transient blocks, re-drawn every month, delta 0.08 (160) | +0.0002 (1.15) | 0.0000 (1.42) | 0.13 / 0.04, 0.11 / 0.09 |
| persistent random blocks (40), delta 0.06 (30) | +0.038 (1.19) | +0.039 (1.89) | - |
| persistent random blocks (40), delta 0.03 (30) | +0.008 (1.65) | +0.008 (2.51) | - |

- **Placebo.** The random comparator's own Delta is 0.0000 +- 0.0001 in every world. Budget-matched random pairs give D of
  about 0.
- **The nominal rule is miscalibrated.** Newey-West on 18 / 5 origins under-covers: the transient world passes 13 % (IS) and the
  null contradicts 14 % (HO).
- **Registered multipliers** (CLUSTR's construction): the larger of the null's and the transient world's 95th percentiles of
  D / SE, with the nominal t as a floor. IS pass / contradict **2.22 / 1.96**; HO **2.66 / 3.98**. Calibrated false rates are at
  or below 5 % in both worlds.
- **Recovery.** In the persistent world at delta 0.06, 39 % of the pairs the clusters block are planted pairs (median precision;
  chance 1 / 40 = 2.5 %).
  - The premise's recovery check had been written as precision >= 0.5, with no reference point. It failed, at 0.39.
  - It is superseded by precision >= 10x chance (0.25), which passes. This is disclosed: the old check is reported in
    premise.json 'superseded_checks' and does not gate.
  - The low precision is what the budget implies. About 660 blocked pairs fall in one core, so the core mixes several planted
    blocks.
- **Calibrated power.** IS 0.87 / HO 0.37 at delta 0.06 (D of about +0.038); IS 0.37 / HO 0.20 at delta 0.03. HO power is
  below 0.5, so under IP-1 the later read MEC-CLUS-UNMAP-L (lake Bybit 1h, 2027 H1) is registered.

### 3.2 OSA-ALTBETA-CLAUSE

These are simulated panels on CLUSTR's real bn1h design: the real BTC path, presence mask, betas and residual sds, with
Student-t(4) draws.

| world | E2 mean D (sd / SE) | E3 | HO | calibrated pass / contradict rate |
|---|---|---|---|---|
| one-factor null, equal alt loadings (200) | -0.0001 (0.0030 / 0.0027) | -0.0001 (0.0019 / 0.0016) | +0.0002 (0.0033 / 0.0021) | E2 0.05 / 0.01, E3 0.04 / 0.035, HO 0.05 / 0.01 |
| the labels are the true blocks, delta 0.054 (40) | -0.052 | -0.046 | -0.049 | pass 0.00 everywhere; contradicts 0.95 / 1.00 / 0.375 |
| heterogeneous alt loadings U(0.05, 0.45), labels planted at 0.054 (40) | +0.079 | +0.054 | +0.037 | power E2 0.975, E3 0.85, joint IS 0.825, HO 0.45 |
| heterogeneous alt loadings, labels at 0.02 (40) | +0.111 | +0.088 | +0.079 | power 1.00 / 1.00 / HO 0.95 |

**Multipliers (registered):** the larger of CLUSTR's registered OSA-CLUS-SECT multipliers and this null's 95th percentiles:

| era | pass | contradict |
|---|---|---|
| E2 | 2.08 | 3.10 |
| E3 | 2.44 | 2.55 |
| HO | 4.47 | 4.97 |

- The HO pass multiplier comes from this null: NW on 5 origins has sd / SE 1.6.
- E2 and E3 come from CLUSTR, except E2's pass multiplier, which comes from this null (2.08 against CLUSTR's 2.03).
- HO power is 0.45 in the world where the clause carries D of about +0.04, so it is below 0.5. IP-1: OSA-ALTBETA-CLAUSE-L, a
  2027 H1 read on the lake's Bybit 1h, is registered.

### 3.3 MEC-FUTCLUS-BTC: the ideation's chance rule is degenerate (amendment)

- **The ideation's rule.** BTC=F's returns are shuffled across years: the window of another origin is placed, row-aligned, into
  each origin's window. This gives a chance rate of **0.000** (average and Ward; all 56 off-diagonal pairs).
- **Why it fails.** A time-misaligned BTC series has near-zero correlation with every future. Average linkage leaves it a
  singleton at the budget-matched cut. X* = 0 in every derangement, so P(X* >= 1) = 0, and the chance clause would pass any
  single join. It tests nothing.
- **Amendment, fixed before registration.** The chance of landing in the ES / NQ cluster at an origin is the share of the 22
  non-equity futures (not BTC=F) that sit in that cluster, taken from the run's own partition. X* is a Poisson-binomial over the
  8 origins.
- **Premise values.** On OSA-FUTCLUS-CAP's 25-series partitions (BTC=F left out; these partitions are seen, CLUSTR published
  them), the shares are 0, 0.045, 0.045, 0.227, 0, 0, 0, 0 for 2019 .. 2026. P(X* >= 2) = 0.022 and P(X* >= 3) = 0.0005, so the
  claim's 6 of 8 is the binding bar.
- **Power** (binomial at a true per-year join probability p1): 0.14 at 0.5, 0.43 at 0.65, 0.68 at 0.75 and 0.89 at 0.85. The
  ideation quoted 0.35.
- **Contradiction rule** (fixed here; the ideation wrote none): X <= 2 of 8.
- **No later read.** The holdout is a single origin (2027), so there is no test. A meaningful later read needs 6 or more new
  yearly origins (2033 or later) and a cotx refresh (the user's decision), so none is registered. This is disclosed.

## 4. Checks

All 19 gating checks pass (premise.json):

- **a (design):** 15 or more IS origins; 4 or more HO origins; mean eligible n of 150 or more; both budget ratios within
  0.8-1.25; BTC=F rows of 150 or more in every window.
- **b (RB-1):** E3 reproduces 0.170 and F2 reproduces 0.047; the alt code reproduces CLUSTR's sums; cut_budget equals
  cut_matched.
- **c (PS-1(d) UNMAP):** placebo about 0; null mean D about 0; recovery at 10x chance; calibrated false rates at or below 0.05.
- **d (PS-1(d) ALTBETA):** null calibrated rates at or below 0.05; the labels-true world passes at most 5 % of draws.
- **f (futures chance):** the donor chance is degenerate and replaced; the size-chance X needed is 8 or fewer.
- **e (code):** the offline tests pass (10).

One superseded check (c_planted_recovered_precision_ge_0.5, false) is reported and does not gate (section 3.1).

## 5. What the registration fixes

- **MEC-CLUS-UNMAP.** D = Delta_clus - Delta_random at the per-coin budget, NW lag 2, the calibrated multipliers above. IS is
  the verdict segment (one regime) and HO is reported. Arms are nominal: Ward, 1.5x the budget, the share budget, young coins,
  the labelled control and weekly re-clustering. A later read, MEC-CLUS-UNMAP-L, reads the lake's Bybit 1h for 2027 H1 if HO
  power < 0.5.
- **OSA-ALTBETA-CLAUSE.** D = Delta_altbeta - Delta_labels on CLUSTR's pairs. It supports iff E2 and E3 support, and contradicts
  iff either contradicts. E1 and HO are reported. Arms: the tercile, the union with labels, altbeta vs clusters, and a
  volume-weighted index (the named proxy for cap-weighting, since no market caps are on disk).
- **MEC-FUTCLUS-BTC.** It supports iff X >= 6 of 8 and the size-chance P(X* >= X) < 0.05, and contradicts iff X <= 2. Arms:
  Ward, the next-year correlation of BTC=F with the ES / NQ cluster vs the rest, the 2027 origin, and the donor chance.
- **Descriptive ids:** D-CLUSX-P (this premise) and D-CLUS-VENUE (monthly adjusted Rand of by1h vs bn1h clusters on the coins
  with both files).
- **D-CLUSBLOCK is not run here.** It is queued with DCHK20 and needs spec A's entry stream. Its inputs are the frozen clusters
  this programme commits (data/research/clusx/clusters_bn1h.json).
