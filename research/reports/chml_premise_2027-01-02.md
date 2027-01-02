# CHML premise: D-CHML-P (2027-01-02)

IDEATION-24 (research/ideation/2027-01-02c_candidates.md, commit 53d0c0d), programme 9 CHML: does a purged walk-forward model of the
challenge card's replayable features predict whether an open spec A trade loses over the next 72 h (P(R72 < 0)) better than a
logistic on the momentum-only M_* score (OSA-CHML-R72)? This premise was committed alone, before the registration and before any
CHML statistic. Every model fitted here was fitted on a no-signal world, and no model has been fitted on the real target. Charter v4.

Code: src/ai_trader/research/chml/ (common, premise, run, later; run and later are frozen here) and tests/test_chml.py (9 offline
tests). Output: data/research/chml/ (premise.json, premise_rb1.json, premise_time.json). Scratch intermediates (the panel cache, the
random-walk label bank and the null worlds) stay outside the repo. **11 / 11 checks pass.**

## 1. Reproductions (RB-1): all exact

- **EDGE20's frozen Binance stream.** Closed trades by entry era are 560 / 469 / 790 / 131, plus 6 open in HO, equal to EDGE20's
  premise file.
- **OIEXH's open-state panel** (chmom.panel.build, frozen). States 40,282 / 33,692 / 49,130 / 13,050 per era. Trades, finite R72 and
  OI classes are equal to OIEXH's stored counts. DRVEXT's panel aligns with the non-BTC states.
- **CHMOM's and CHREST's stored cells**, recomputed from the frozen contrast code on this panel, match to 1e-9 in every era. These
  are published statistics, not CHML's.

| era | D_M (CHMOM) | t | D_v1 | D_Z (CHREST) | t | F_M on / Z on |
|---|---|---|---|---|---|---|
| E1 | -0.081 | -0.99 | -0.029 | -0.024 | -1.00 | 4,204 / 16,943 |
| E2 | -0.053 | -0.51 | +0.049 | -0.022 | -0.94 | 3,746 / 14,342 |
| E3 | +0.031 | +0.62 | +0.034 | +0.033 | +1.50 | 6,220 / 20,056 |
| HO | +0.100 | +0.65 | +0.040 | +0.016 | +0.46 | 1,346 / 5,500 |

## 2. Features, coverage and cost (D-CHML-P)

- **Nine features at each 4h close**, each from a frozen replica:
  - the three M inputs: a, slope and stop_sig;
  - fund_side: FCROWD's funding percentile, oriented to our side;
  - dln_oi and fav24 (OIEXH);
  - drv_gap: DRVEXT's BTC gap to its 72 h extreme in the position's favour, in sigma_24h;
  - zone_d: CHREST's distance to the nearest SRZ zone ahead, in sigma_1h, clipped to 0 .. 10;
  - side.
- **Target and baseline.** The target is 1[R72 < 0]. The baseline is an L2 logistic on S_M = M_level + M_slope + M_stop. S_M is 0 on
  74 % of states.
- **Label base rate (counts only):** 0.508 / 0.514 / 0.539 / 0.478 (E1 / E2 / E3 / HO).
  - Longs: 0.52 / 0.50 / 0.57 / 0.57.
  - Shorts: 0.50 / 0.53 / 0.52 / 0.42.
  - The side mix of the label changes by era, so side is a market-drift feature (MLFILT's lesson).
- **Coverage.**
  - Every feature is at least 0.99 finite on every test year, except drv_gap at 0.93-0.96 (BTC's own trades have no driver).
  - dln_oi and fav24 are only 7 % finite in the 2021 training year: Binance OI metrics start late in 2021, and fav24 is computed
    inside OIEXH's OI block. From the 2023 origin on they are 63-88 % finite. Missing values are imputed with the training fold's
    median.
  - VIF is at most 3.3 (slope 3.29, fav24 3.22; the rest at most 1.5).
- **The walk.**
  - Yearly origins 2022-01-01 .. 2026-01-01; IS test states 2022-01 .. 2026-06, 105,791 states.
  - HO origin 2026-07-01; 12,947 HO states.
  - Training sets run from 2,532 to 20,103 thinned rows (one state per trade per day, the 00:00 UTC close).
  - Inner validation sets hold 1,870-2,048 rows. The first origin's inner training set is small (284 rows).
- **Cost.** One pipeline (six origins, four families chosen inside each fold, baseline refitted) takes about 15 s on one thread.
  With every family refitted for the arms it takes 25 s. Peak RSS is 575 MB. The panel builds in 44 s, and one random-walk world
  takes 0.4 s. This fits a light slot.

## 3. PS-1(d): the ideation's single null is miscalibrated; the fix

The statistic is t = mean d / CR1 se over 30-day state-time blocks, where d_i = LL_i(baseline) - LL_i(model) in nats per state. Each
no-signal family re-runs the **whole pipeline** (baseline, family choice and refits) in every world (40 worlds each):

- **N1, shifted labels (the ideation's null).** The target is circularly re-paired within each symbol, with at least 90 days between
  re-paired states for at least 95 % of them.
- **N2, equal-accuracy pairs.** The six non-M features are re-paired jointly within each symbol (at least 90 days apart), while
  labels and the M inputs stay real. The candidate features therefore carry no signal, but the baseline keeps whatever real
  information the M score has.
- **N3, random-walk stop geometry.** Labels 1[R72 < 0] come from CHMOM's rw_world, which keeps each state's real side, stop distance
  and R72 unit. Features are real. The mean P(stop in 72 h) is 0.120 in these worlds against 0.099 real. This family holds the
  mechanical gain that continuous stop_sig gives over the thresholded M_stop point when prices carry no direction.

| segment | family | t q05 / q50 / q95 | d q05 / q50 / q95 (nats) | median se |
|---|---|---|---|---|
| IS | N1 | -5.04 / -3.82 / -2.58 | -0.0083 / -0.0035 / -0.0015 | 0.0010 |
| IS | N2 | -2.89 / -2.12 / -1.17 | -0.0032 / -0.0022 / -0.0012 | 0.0011 |
| IS | N3 | -3.30 / -1.84 / +0.79 | -0.0065 / -0.0027 / +0.0005 | 0.0012 |
| HO | N1 | -4.33 / -1.18 / +1.32 | -0.0025 / -0.0006 / +0.0009 | 0.0006 |
| HO | N2 | +0.47 / +1.08 / +2.59 | +0.0008 / +0.0022 / +0.0042 | 0.0023 |
| HO | N3 | -0.04 / +0.83 / +2.93 | -0.0001 / +0.0017 / +0.0043 | 0.0020 |

- **No-signal pipelines are not centred on zero.**
  - In IS, the nine-feature model loses 0.002-0.0035 nats per state to the one-regressor baseline: that is the overfitting penalty.
  - In HO, they gain up to 0.002. The HO base rate (0.48) sits below the training rate (0.52-0.54), and a richer model's intercept
    shift helps.
  - A bare t rule would falsely pass in HO: t > 1.645 fires in 20 % of N2 worlds and 17.5 % of N3 worlds.
- **The ideation's rule (N1's q95 alone) is miscalibrated.**
  - With shifted labels the baseline loses its information too, so N1 carries a larger penalty and sits far left.
  - Read against N1's q95 (IS -2.58), N2 worlds pass 80 % of the time and N3 worlds 65 % (HO: 32.5 % / 27.5 %).
  - **Fix, before registration:** the lines are chmom.common.lines over N1, N2 and N3 (the widest q05 / q95 of t, or N3's median
    plus the widest pivot).
  - **Resulting lines:** IS lo / hi -5.036 / +0.785 (hi set by N3's q95) and HO -4.327 / +3.333 (hi set by N3's median +0.834 plus
    the widest pivot +2.499).
  - At these lines, at most 5 % of any family's worlds cross either tail (check passes).
- **Family choice inside the fold is unstable.** It differs by world family:
  - N1: logistic 102, ridge 68, MLP 58, LightGBM 12 of 240 origin fits;
  - N2: MLP 122;
  - N3: LightGBM 112.
  This is why model selection is re-run inside every null world.
- **Arms (10 worlds per family; nominal lines, no verdict weight).**
  - Fixed-horizon target (stop ignored): IS -4.95 / -1.31, HO -2.86 / +1.29.
  - BTC-hedged target, N1 / N2 only: IS -4.72 / +1.65, HO -4.97 / +2.50.
  - Side-split lines on the primary worlds: IS long -3.60 / +1.41, short -4.12 / +0.06; HO long -4.27 / +3.69, short -3.46 / +2.70.

## 4. Power (IP-1)

Power is a location shift of each family's worlds, (d_w + delta) / se_w > hi. The headline uses N2, the null that keeps the
baseline's real information (the realistic world under H0); every family is shown beside it.

| planted gain (nats / state) | IS N2 | IS N1 / N3 | HO N2 | HO N1 / N3 |
|---|---|---|---|---|
| +0.002 | 0.05 | 0.10 / 0.35 | 0.15 | 0.33 / 0.10 |
| **+0.005** (the ideation's figure) | **1.00** | 0.58 / 0.73 | **0.58** | 0.85 / 0.48 |
| +0.010 | 1.00 | 0.95 / 0.98 | 1.00 | 1.00 / 0.93 |

- DCHK22's 0.5 haircut gives 0.50 (IS) and 0.29 (HO) at +0.005. A gain of +0.005 is about 0.7 % of the baseline's log loss (about
  0.69). At +0.002 the design is blind.
- **IP-1.** HO power after the haircut (0.29), and the smallest family's raw HO power (0.48), are below 0.5. The later read
  OSA-CHML-R72-L is therefore registered, using the haircut as CHREST did. It reads the 2027-01-04 .. 07-01 states of the Bybit
  stream on or after 2027-09-14, the card-read window of MEC-CHMOM-R72-L.

## 5. Choices fixed here (registered with the block)

1. **Walk.** The origins are yearly with an expanding window. 'Pooled E1-E3' means 2022 plus E2 plus E3, because E1's 2021 is used
   only for training.
2. **Purge and thinning.** Training rows end 30 days plus 72 h before the origin, and are thinned to 00:00 UTC.
3. **Family choice.** The family is chosen on the fold's last 180 days, then refitted on the whole fold.
4. **Learners.**
   - MLP: 16 ReLU units, the mean of five seeds, torch full-batch Adam (lr 0.01, L2 1e-4), early stopping on a 10 % split.
   - LightGBM: depth 3, 200 trees, seed 0.
   - Ridge: predictions clipped to 0.01 .. 0.99.
   - Seed spreads are reported as arms.
5. **Preprocessing.** Features are winsorised at the fold's 1 / 99 percentiles, imputed with the fold median and standardised.
6. **Verdict rule.** IS passes iff mean d > 0 and t > hi. HO supports only if IS supports and HO passes its own line. A
   contradiction needs mean d < 0 and t < lo.
7. **Family label.** ml_models (H-WS12-6's label, as MLFILT used), which ledger.family_of maps to FORECAST (N 1,779; PROGRAM
   14,138 at the premise).

## 6. Mistakes (disclosed)

- Two interpreter calls ran outside the governor run wrapper, both read-only no-ops:
  - a bare `python3 -c` printing the keys of CHMOM's res.json;
  - `.venv/Scripts/python.exe scripts/ops/governor.py --help`.
- The first `time` step failed: the panel cache held an object-dtype array, which np.load refuses. The cache now stores strings. The
  RB-1 step was re-run, with identical counts.
