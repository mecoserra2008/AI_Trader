# KILLSCALE / RISKDEC premise D-KILLSCALE-P: reproductions, counts, null simulations and power before registration (2026-12-30)

**Provenance.** IDEATION-16 2026-12-30e (`research/ideation/2026-12-30e_candidates.md`, 4a78624), programme 3 KILLSCALE (MEC-HOLDR-XR, OSA-RSD-ROLL, D-SPRT-STUD, D-SPRT-ROLLC, D-KILL-CRYDAY) and programme 7 RISKDEC (D-PRIORNET-MARGIN, D-XMARGIN-STRESS, D-MMLEV-SET). Charter v4 (PS-1 / PS-1(d) / RB-1 / IP-1). Code `src/ai_trader/research/killscale/` (common, osa, seqs, stud, rollc, cryday, riskdec, later, premise), committed here alone before the registration; 31 function pins plus a constants hash, and 17 + 1 for the later read, are in `data/research/killscale/D-KILLSCALE-P.json`. Tests `tests/test_killscale.py` (13, offline). Every job ran under the governor (light slot, `--mb 1200`, 1 thread). Nothing was downloaded, no exchange was called, no lake write, and no config, crate, engine, kill rule, PRIOR_NET_R, leverage, desk loop or process was touched. **No outcome of a registered id was computed:** no hold-time correlation by era, no per-quarter variance of R, no studentized or re-calibrated SPRT operating characteristic, no calendar-unit kill rate, no margin-rule blocking share, no basket move and no L*.

**Result: 23 / 23 checks pass.**

## a. RB-1 reproductions (all exact)

| comparator | rebuilt | reference |
|---|---|---|
| KILLMON pooled SPRT c (spec A / B), all 1,000 m = +0.10 paths' max(-S) equal `seq_summary.npz` | 249.5347 / 206.3625 R | 249.5347 / 206.3625 |
| the same 1,000 paths through `killscale.seqs.sequences_ext` | max(-S) equal on every path | |
| KILLFUT D-SPRT-XREG era c, A / B (spec A; spec B) | 160.3540 / 315.2902; 128.8490 / 251.6315 R | the same |
| KILLFUT D-KILL-FUT calibration h / c / b | 38.3487 / 27.8117 / 1.00277 | the same |
| LIQALL D-ER-GATE-NET's 12 arm cells (blocked counts, blocked / passed mean R, sleeve Sharpes) | e.g. 2,761 / 4,941 at 0.10 (arm c), 3,587 (arm b), 4,239 (arm c') | the same |
| LIQALL D-MM-LIQ liquidation-first pairs (10x / 20x configs) | 116 / 144 | 116 / 144 |
| D-KILL-1R diagnostic corr(R, hold) (Pearson) | 0.6517 / 0.6240 | the same |
| er_fund's R against trend_sleeves.net_r | max abs diff 0.0 | |

The ideation's 'pooled rho 0.62-0.65' for MEC-HOLDR-XR is this Pearson correlation; the registered claim is Spearman by era, which nobody has computed.

## b. Counts (no outcome)

- MEC-HOLDR-XR trades (weeks) per cell: A 564 (92) / 782 (98) / 677 (74) / HO 157 (22); B 703 (91) / 951 (95) / 884 (74) / HO 187 (21).
- OSA-RSD-ROLL: 18 IS quarters per spec with 60-195 trades each; forecasts from 174-605 closed trades (7-22 trades still open at each quarter start are left out of the forecast, as of the quarter). HO: 2026Q3 108 / 141, 2026Q4 49 / 46 (entries late in Q4 still open at er_fund's build are absent).
- D-SPRT-*: KILLMON trades per era 769 / 1,270 (A) and 920 / 1,638 (B).
- D-XMARGIN-STRESS: hours with an open trade 17,381-17,544 per two-year era; hours with 3 same-direction trades 14,915 (2021-22) to all 4,200 (HO) on spec A.

## c. PS-1(d) null simulations

**OSA-RSD-ROLL's L on the real trade timings** (200 worlds, B 300):

| world | mean L, IS eras | mean L, HO | sd of L, IS / HO |
|---|---|---|---|
| iid normal, constant variance | -0.001 to +0.007 | -0.002 to -0.008 | 0.024-0.046 / 0.12 |
| Student-t(3), constant variance | -0.016 to +0.010 | -0.006 to -0.015 | 0.15-0.21 / 0.39-0.45 |
| normal, yearly-stepped sd (3.0 ... 4.5) | +0.05 to +0.11 | -0.04 | 0.02-0.04 / 0.11-0.13 |
| normal, sd drifting linearly 3.3 -> 4.5 | +0.06 | +0.05 | 0.02-0.04 / 0.11 |

- The small-sample and Jensen bias of the log variance ratio is below 0.02. A trailing year lags a rising scale by +0.05 to +0.11 in log terms (5-12 %).
- Heavy tails widen L far more than drift biases it.

**MEC-HOLDR-XR** on within-cell permutations (60 per cell): mean rho -0.003 to +0.010; P(lb90 > 0) 0.08-0.17; P(lb90 > 0.30) 0 in every cell; ci90 covers 0 in 0.83-0.95 of worlds.

**Studentized SPRT on a known-scale null.** Two eras with KILLFUT's era A / B rate and sd (0.66 / day, sd 3.27; 1.16 / day, sd 4.48); 1,500 paths each.
- Z with the boundary from the other era misfires 0.128 (e1 -> e2) and 0.079 (e2 -> e1).
- A fixed c misfires 0.261 and 0.015 (c ratio 0.59).
- A studentized statistic removes most of the transfer error in a world where only rate and dispersion change.

## d. IP-1 power

**MEC-HOLDR-XR** (Gaussian copula on each cell's n and weeks, 150 sims):

| true Spearman | P(IS row supports) | P(HO row supports) |
|---|---|---|
| 0.45 | 0.69 | 0.58 |
| 0.55 | 1.00 | 0.99 |
| 0.62 | 1.00 | 1.00 |

HO power is above 0.5 at every stated value, so no later read is registered.

**OSA-RSD-ROLL** (the real R marginal, shuffled, at a known scale; 200 worlds):
- **IS row:** power to support 0.00 whether the scale drifts as KILLFUT's era sds or stays constant. L's sampling sd is 0.22-0.41 per era, so its 90 % interval (about 0.7-1.3 wide) never fits inside the 0.446-wide band [ln 0.8, ln 1.25]. P(contradicts) 0.045 when the forecast is right.
- **HO row as the ideation wrote it** (band rule on two quarters): P(contradicts) **0.49-0.53 when the forecast is right**. The two-quarter interval covers the truth only 0.59-0.67 of the time.
- **PS-1(d) amendment, registered:**
  - The HO row (and the later read) compares L with the 2.5 / 97.5 % range of L simulated with a pseudo forecast window and a pseudo quarter, both drawn from the real forecast window (`osa.null_range`, so the range carries the forecast's own sampling error).
  - A spec is consistent iff L is inside the band and the range; it contradicts iff L is outside both.
  - Under a correct forecast: P(row contradicts) 0.12-0.18 (per spec 0.05-0.12), P(supports) 0.01-0.02. At a 1.5x scale break in the holdout: P(contradicts) 0.24.
  - On normal R the amended rule behaves well: P(contradicts) 0.06, P(supports) 0.34.
  - **Two quarters of these heavy-tailed trades barely identify the scale.** The rule is registered with that power stated.
- An earlier version of the amendment held the forecast fixed (only the quarter simulated). It still contradicted a correct forecast 0.23-0.31 of the time and was replaced before registration.
- **The ideation's power of 0.30 does not reproduce.** OSA-RSD-ROLL can in practice only contradict, at a 0.045 false rate in IS. Its value is the L estimates per era and the arms (180-day window, winsorised R, entry rate, design effect), which feed the self-scaling SPRT design.
- HO power to support is below 0.5, so the IP-1 later read **OSA-RSD-ROLL-L** (2027Q1-Q2, read on or after 2027-09-01, same amended rule) is registered with it.

## Mistakes and deviations

- **A reproduction check was mis-designed.** The first premise run compared `seqs.sequences_ext` on the first 25 paths against KILLMON's 1,000-path batch. The random stream depends on the batch size, so the check failed with the code correct. It was replaced by the full 1,000-path comparison, which is exact. The first run is kept as `premise_a_run1_check25.json`.
- **OSA-RSD-ROLL's holdout rule was changed twice before registration** (section d): the ideation's band rule, then a fixed-forecast simulated range, then the registered window-and-quarter simulated range. Each version was judged on null and power worlds only, never on the real ordering of R. The runs are kept as `premise_c_run1_bandHO.json`, `premise_d_run1_bandHO.json`, `premise_c_run2_fixedf.json` and `premise_d_run2_fixedf.json`.
- **D-XMARGIN-STRESS reads the lake's Bybit 1h bars,** the WS16 trades' own source, instead of the ideation's bn1h / by1h. by1h starts in 2024-12, and bn1h lacks ATOM.
