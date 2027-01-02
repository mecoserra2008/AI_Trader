# V11HRP premise D-V11HRP-P: V11's engine reproduces, HRP budgets build point in time, and the null lines are calibrated (2027-01-02)

IDEATION-24 2027-01-02c (research/ideation/2027-01-02c_candidates.md, commit 53d0c0d), programme 7 V11HRP, section 6 item 14 (OVL-V11-HRP) and section 7 row 10 (D-V11HRP-P). Charter v4 (research/reports/meta4_2026-12-30.md). This premise is committed alone, before registration and before any HRP outcome: no HRP stream, return or Sharpe was computed.

- **Code:** `src/ai_trader/research/v11hrp/` (`common`, `premise`, `run`, `later`; `run` and `later` are frozen at this commit). Tests: `tests/test_v11hrp.py` (7 offline, synthetic).
- **Outputs** (git-ignored, `data/research/v11hrp/`): `premise.json`, `premise_build.json`, `premise_nulls.json`, `premise_worlds.npz`, `premise_feed.json` (together about 55 KB).
- **Jobs:** every Python call ran under the governor (light slot, `--mb 800`, 1 thread). The engine runs in 0.8 s per full 2005-2026 simulation, and the premise ran 600 of them.
- **Untouched:** nothing was downloaded. No lake write, and no change to config, crates, desk code, scripts/ops, the engine, gates, loops or processes. The V11 code (`v11u.fastv11`, `trendsr`), `trb_core` and `clustr` were imported, never edited.

## 1. What is being compared

V11 sizes every market by `SIGNAL / 10 x tau x wcopy x IDM / sigma`, where `wcopy` = 1/n over the markets in its universe. Since positions are vol-normalised, `wcopy` is a risk budget, and V11's budget is equal per market. HRP replaces `wcopy` only. The signals, vol targeting, buffer, costs and the IDM formula stay the engine's own, and the IDM is recomputed from the new budgets, so the sleeve keeps its vol target.

**HRP fit.** At each month's first session t (the origin), for the markets in the engine's universe at t:

- compute the correlation of the engine's returns over the 252 sessions ending at t. These are roll-gap-cleaned adjusted-price returns (`trendsr.data.roll_frame` 'cal', V11's own rolls), so the BTCNQ2 roll gaps never enter;
- clip the matrix to PSD;
- apply `trb_core.w_hrp`, H-TRB-3's HRP: single linkage on sqrt((1 - rho) / 2), quasi-diagonal order, recursive bisection with inverse-variance cluster weights.

On a correlation matrix every market has unit variance, so HRP departs from 1/n only through the clustering. This is the 'clustering adds nothing to inverse-vol weights' contrast the ideation names.

**Timing.** The fit uses returns through the close of t, and the engine's positions set at t earn from t + 1. A premise check confirms the fit is point in time: blanking every return after t leaves it unchanged.

## 2. RB-1: V11 reproduces exactly

| check | value | result |
|---|---|---|
| V11U's OFFICIAL IS Sharpe (2005-01-04 .. 2026-06-30) from the frozen fast engine | **0.5663** (stored 0.566; `data/research/v11u/core.json` 0.566309357, equal to 1e-9) | pass |
| the same stream vs TRENDSR's `V11_trendonly` | max abs diff 6.9e-18 over 5,677 days | pass |
| V11HRP's engine copy (`common.simulate_w`) with 1/n budgets vs `fastv11.simulate` | max abs diff 0.0 | pass |
| `common.w_hrp(single)` vs `trb_core.w_hrp` | equal to 1e-12 at 25 origins | pass |
| daily budgets sum to 1 on every day with a universe; zero outside it | | pass |
| fit point in time (returns after t blanked: correlation unchanged) | | pass |
| the later read's feed (`trendhs.panel.inputs('forward')`, the trendsr.forward producer's merged cache) builds in the engine | 46 markets, last session 2027-01-01 | pass |

**V11's net Sharpe by cell** (the baseline, seen):

| IS 2010-26H1 | P1 2010-18 | P2 2019-22 | P3 2023-26H1 | HO 2026-07 .. 12-22 |
|---|---|---|---|---|
| 0.379 | 0.317 | 0.616 | 0.219 | 0.759 |

The ideation's IS starts in 2010, so V11's own IS Sharpe on the registered window is 0.38, not the 0.566 of 2005-26H1.

## 3. Fix 1: asynchronous closes decide the correlation input

**Rule, stated in the code before it was computed.** For the cross-time-zone equity pairs (NIY, HSI, YAP4, FESX9, FDAX9, LFT9) x (ES, NQ), take the gap = trailing-252 correlation of W-FRI week sums minus that of daily returns at each IS origin. If the median gap exceeds 0.10, the registered input is the week sums (FUTCARRY / D-FUT-NEFF's unit).

| | daily | week sums | gap |
|---|---|---|---|
| cross-zone equity pairs (2,318 origin x pair cells) | median 0.44 | median 0.64 | **median +0.17** (q25 +0.06, q75 +0.32) |
| same-zone control pairs (ES-NQ, ZN-ZB, GC-SI, CL-BRN) | | | median -0.002 |

**Decision: week sums.**

- Daily closes in Tokyo, Hong Kong, Sydney and Europe come hours before the US close, so daily correlations understate co-movement with US equities by about 0.17.
- On daily returns, HRP would read the non-US indices as diversifiers and over-budget them, and that tilt would be a measurement artefact, not clustering.
- The control pairs show the week sums add no bias of their own.
- The ideation's daily correlations become an arm.

## 4. Coverage, clusters and the budgets' shape

**Coverage.** 263 monthly origins (2005-02 .. 2026-12): 198 in IS, 6 in HO. IS origins hold 40 markets in 2010, rising to 46.

**Clusters.** CLUSTR's size-matched cut picks the k whose count of within-cluster pairs matches the asset classes'. Statistics are over all origins.

| | single linkage (primary) | Ward (arm) |
|---|---|---|
| size-matched k, median (min-max) | 15 (2-23) | 7 (2-10) |
| largest cluster at that cut, median (max) | 15 (18) | 11 (16) |
| **largest cluster at a fixed k = 7**, median (max) | **32 (39)** | 10.5 (14) |
| adjusted Rand index, consecutive months, median (q10-q90) | 0.86 (0.54-1.00) | 0.75 (0.55-0.97) |
| adjusted Rand index vs the 7 asset classes, median | 0.40 | 0.54 |

**Budgets, single linkage.**

| measure | value |
|---|---|
| effective number / n, median (q10-q90) | 0.66 (0.55-0.80) |
| largest budget, median | 2.9x 1/n (max 5.1x) |
| smallest budget, median | 0.26x 1/n |
| monthly budget turnover (half the sum of changes), median | 0.19 (q90 0.25) |

**Average class budget minus 1/n, single linkage:**

| Ags | Equity | Metals | OilGas | FX | Bond | Crypto |
|---|---|---|---|---|---|---|
| +10.6 pp | -9.0 pp | -2.2 pp | +0.9 pp | -0.4 pp | -0.4 pp | +0.5 pp |

**Reading.**

- Single linkage chains, as CLUSTR found. A fixed-k cut would put 32 of about 43 markets in one cluster, and only the size-matched cut gives usable groups.
- The tree is stable month to month (ARI 0.86).
- HRP moves about 10 pp of budget from the equity indices, which co-move, to the grains and softs, which rarely co-move with anything.

These are weights, not outcomes. Whether that tilt pays is the registered question.

## 5. PS-1(d): null families, calibration and the fixes

**The ideation's rule** was 'budget-matched random-partition weights and a stationary block bootstrap of paired weekly differences; the more conservative'. As built (premise, 300 worlds per family, each a full engine run scored against V11):

- **PERM** (budget-matched random partition): at each origin, HRP's own budget vector randomly permuted across the origin's markets. It has the same budget dispersion and turnover, with the assignment carrying no clustering.
- **RTREE**: recursive bisection on a random leaf order, with the real cluster variances. This is a random partition tree.
- **Bootstrap:** a stationary bootstrap of paired weeks (mean block 13 weeks, 2,000 draws), centred, with both skews (the centred draws and their mirror). The registered bootstrap lines come from the real pair at the run, by frozen code. Here its size was estimated on 60 placebo pairs (pair correlation with V11 median 0.95).

**Fix 2: widest over six families, raw and centred.** Both placebo families enter raw and centred on their own median, and the bootstrap enters with both skews:

- lo = the smallest q05 over all six (PERM raw / centred, RTREE raw / centred, boot+ / boot-);
- hi = the largest q95 over all six.

Reason: a single family's line is miscalibrated for the other. On centred PERM worlds (true gap 0), the false support rates are:

| line used | false support rate on centred PERM worlds |
|---|---|
| RTREE's lines alone | **12.7 %** |
| RTREE plus the bootstrap | 6.3 % |
| the bootstrap line alone | 6.7 % |
| a bare z at the bootstrap se | 6.7 % |
| **the registered widest rule** | **5.0 %** (RTREE worlds: 1.0 %) |

'The more conservative of two' is therefore not enough: the PERM spread is the widest family in IS, P1, P2, P3 and HO.

**Fix 3: time-shifted weights were rejected as a family.** HRP budget schedules shifted by years still carry the persistent clustering (bonds with bonds, equity with equity). So they are not a no-information world, and their raw centre would preview the outcome.

**Placebo lines (fixed numbers; the run widens them with the real pair's bootstrap where it is wider):**

| cell | lo | hi | PERM raw median | RTREE raw median | bootstrap q05 / q95 expected (placebo pairs) |
|---|---|---|---|---|---|
| IS 2010-26H1 | **-0.182** | **0.126** | -0.046 | -0.008 | -0.122 / 0.122 |
| P1 2010-18 | -0.248 | 0.199 | -0.050 | +0.009 | -0.154 / 0.154 |
| P2 2019-22 | -0.347 | 0.281 | -0.062 | +0.037 | -0.237 / 0.237 |
| P3 2023-26H1 | -0.361 | 0.302 | -0.028 | -0.145 | -0.275 / 0.275 |
| HO 2026-07 .. 12-22 | -0.974 | 0.999 | -0.084 | -0.175 | -0.500 / 0.500 |

Units are Sharpe(HRP-type budgets) - Sharpe(V11), net, daily, sqrt 252.

**Fix 4: the period clause.** 'No period below q05' is read as each period's D at or above its own widest lo line.

**Seen (disclosed).** These are raw placebo centres, not HRP outcomes:

- Random reassignment of HRP-dispersed budgets costs V11 about 0.03-0.06 Sharpe in every period, which is the diversification cost of uneven budgets.
- RTREE uses the real cluster variances on random halves, so it tilts weakly away from correlated groups (a faint HRP-like decorrelation). It is near zero in 2010-22 and **-0.145 in P3 (2023-26H1)**. That hints that a decorrelation tilt hurt the sleeve in 2023-26, and it is disclosed as a seen neighbour of the outcome.
- The 'bare positive D' rate on centred worlds is 50 % by construction. The raw positive rates are 32 % (PERM) and 43 % (RTREE).

## 6. Power and IP-1

Planted Sharpe gaps are added to the joint (IS, P1, P2, P3) cells of the 600 centred placebo worlds and, separately, to normal noise at the bootstrap scale. The smaller of the two is reported. DCHK22's 0.5 haircut applies (dependence-heavy, joint-cell rule).

| true D | IS with the period clause | x 0.5 | HO |
|---|---|---|---|
| +0.05 | 0.13 | 0.06 | 0.00 |
| +0.10 | 0.36 | **0.18** | 0.00 |
| +0.15 | 0.62 | 0.31 | 0.00 |
| +0.20 | 0.84 | 0.42 | 0.00 |

- The ideation priced realistic power at 0.20. At the literature-sized +0.10 the premise gives 0.18.
- HO has 120 days, and no plausible gap is detectable there (power < 0.05 at +0.20). **IP-1:** a later read OVL-V11-HRP-L on 2027 H1 (2027-01-04 .. 06-30), read on or after 2027-07-15 from the trendsr.forward producer's merged cache (passive; it runs a daily cycle, so nothing is downloaded). Its own power is HO-like (very low). It is informative only pooled with the parent and over several half-years.

## 7. What the registration should carry

- **Primary (OVL-V11-HRP)**, D = net Sharpe(HRP) - net Sharpe(V11):
  - IS supports iff D_IS > 0 and D_IS > hi_IS, and every period's D at or above its lo;
  - IS contradicts iff D_IS < lo_IS;
  - HO supports iff IS supports and D_HO > hi_HO; HO contradicts iff D_HO < lo_HO.
  - Lines = the widest of the fixed placebo lines above and the run-time bootstrap of the real pair (both skews).
- **Arms:** Ward linkage, daily-return correlations, both streams at 2x costs, the worst-5 % week, cost drag and class budgets.
- **Priors and families:** prior 0.03 (overlay). Family label V11U (ledger TREND; `ledger.family_of` on origin's trials.yaml: TREND n 2,049, PROGRAM 14,135 at 2027-01-02). tier3a only after a clean holdout pass.
- **Not run:** D-COTCROWD-WIN (section 7 row 9, a desk reading rule on COT crowding of V11 winners). It is not needed for OVL-V11-HRP and is left for a later slot.
