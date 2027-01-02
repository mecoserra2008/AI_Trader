# TFMRV premise D-TFM-P (2027-01-02)

IDEATION-22 (`research/ideation/2027-01-02a_candidates.md`, commit f450e59), programme TFMRV: section 6 item 15 (OSA-TFM-YOUNG), section 7 row 7 (D-TFM-P). The question is whether a small pooled transformer (2 layers, d 16, 2 heads, 5 seeds) forecasts next-day realised variance of Bybit-only coins younger than 365 days better than the pooled panel HAR of OSA-PANELHAR-L's frozen statement. Charter v4: PS-1 / PS-1(d) / RB-1 / IP-1.

**No OSA-TFM-YOUNG statistic was computed here.** No transformer forecast was scored against an outcome. One transformer was trained on the largest in-sample training set to time it and check RAM, and its predictions were checked for finiteness only. The panel HAR's real losses on in-sample young-coin rows were used inside the null and power worlds (section e). That is MACROPC's precedent: the base's losses are known, the challenger's are not. No holdout loss of any forecaster was computed; the one exception is the reproduction of SIGHAR's stored holdout number in section b.

Run details:

- **Code:** `src/ai_trader/research/tfmrv/` (`common`, `data`, `models`, `stats`, `premise`, `run`, `later`, `record`), frozen in this commit. `premise.json` pins six imported functions by sha256, the by1h manifest, the panel file, and the TFMRV modules by sha256[:16] of their LF bytes: common 8615e8e155425e4c, data b06fa1a289293946, models 5bed598b0f333bae, stats 9e9295fa4484bee9, run 84c6b480fd84db9f. The run refuses to start if any pin changed (RB-1).
- **Tests:** `tests/test_tfmrv.py` (6, offline, pass).
- **Runs:** under the governor (light slot, `--mb 1200`, 1 thread), after 02:00 UTC, 4.4 minutes, peak RSS 812 MB. Outputs are in `data/research/tfmrv/` (panel.parquet 12 MB, premise.json). **all_pass: true (10 / 10 checks).**
- **Libraries:** torch 2.x (CPU), lightgbm, scikit-learn and statsmodels are in the venv. Nothing was installed and nothing was downloaded. No lake write; no config, crate, desk code, engine, gate, loop or process was touched.

## a. Panel

- **Universe:** SIGHAR's by1h-new coins, read from `data/research/sighar/design.parquet` (grp `new`): 571 Bybit-only coins with no bn1h file, pegged and TradFi symbols excluded.
- **Listing time:** ts minus age_days, which is constant per coin in the design (SIGHAR's rule).
- **Rows:** 279,073 coin-days. Each row has:
  - the day's RV (`daily_measures`, complete 24-bar days only);
  - ln of the day's log range and ln(1 + quote value);
  - the house 1h sigma, the per-coin HAR print and the target rv24 at the 00:00 UTC origin (`sighar.data.coin_origins`, frozen).
- **Origins with a target:** 255,475.

## b. RB-1: SIGHAR reproduced exactly

- **Design rows:** on all 255,475 design rows, the panel's house sigma and per-coin HAR print equal SIGHAR's `design.parquet` bit for bit. The listing ages match to 0.0 days.
- **SIGHAR's stored primary statistic:** OSA-HAR1D-BYNEW, per-coin HAR print vs the corrected house. Recomputed from the panel's rv24 with the frozen `sighar.stats.seg_eval`, it equals `res.json` exactly:
  - IS: rel +0.082080, zbar 0.067434, 187,963 rows;
  - HO: rel -0.043898, zbar -0.021708, 56,382 rows.
- **One origin (2026-06-01):** 343 coins, mean per-coin HAR QLIKE 0.217.

## c. Coverage, and a change of start date

- **Which rows count as young-coin rows:** the coin is younger than 365 days at the origin, the 30 days before it are all complete, and there is a next-day row.
- **Per month:** 4,100-4,600 young-coin origins from 146-166 coins in early 2025, falling to 2,454 from 87 coins in 2026-06 and 692 from 41 coins in 2026-12. Young listings thin out as the 2024-25 cohort ages.
- **Change: origins start in 2025-07, not 2025-01.** The frozen panel HAR pools coins with at least 180 days of history. by1h starts on 2024-12-01, so the first Monday with a pool is 2025-06-02, and the first whole month is 2025-07.

| segment | months | young-coin rows (HAR finite) | coins | origin days |
|---|---|---|---|---|
| in sample | 2025-07 .. 2026-06 | 39,526 | 244 | 365 |
| holdout | 2026-07 .. 2026-12-18 | 9,754 | 103 | 170 |

The pooled fit at the last in-sample Monday is b = (0.392, 0.196, 0.217) on (ln RV_d, ln RV_w, ln RV_m), with s^2 = 0.653.

## d. Cost on CPU (no scoring)

**Transformer:** 5,042 parameters. On the 2026-06 origin it was trained on 20,000 of the 194,571 available windows, for 4 epochs at batch 512, in 19.3 s on one thread. Predicting a month takes 0.15 s. The training loss fell from 0.655 to 0.557 Gaussian NLL, in scaled units. A rerun with the same seed gave identical losses.

- The permuted-pair (no-signal) version takes 18.7 s.
- LightGBM takes 3.0 s.
- The run has 90 fits (18 months x 5 seeds), estimated at 30 minutes, plus about 6 minutes for the permuted arm.
- In the first premise pass the same fit took 37 s, because another light job was sharing the machine.

**The training recipe was fixed for compute before any scoring (TW-1):** up to 20,000 windows, 4 epochs, AdamW with lr 2e-3, no early stopping and no validation on outcomes. **One asymmetry favours the base.** The panel HAR refits every Monday, as its frozen statement says, while the transformer refits at each month start. It is kept and disclosed.

## e. PS-1(d): the verdict line

All of this uses in-sample young-coin rows only (38,102 rows with RV24 > 0, 365 days). The HO-sized designs are the two half-years 2025H2 (21,165 rows, 184 days) and 2026H1 (16,937 rows, 181 days).

**E1, equal-accuracy worlds.** Each world compares two panel HARs fitted on random halves of the coins. The pair is exchangeable by construction, so the two have equal expected accuracy. There were 200 worlds, and the coin sign-flip was computed on the first 100.

| design | DM t mean | sd | q05 / q95 | nominal +-1.645: false pass / contra | coin sign-flip alone: false pass / contra |
|---|---|---|---|---|---|
| IS | -0.03 | 1.10 | -1.260 / 1.383 | 0.02 / 0.005 | 0.29 / 0.30 |
| 2025H2 | -0.04 | 1.07 | -1.268 / 1.241 | 0.005 / 0.00 | 0.23 / 0.23 |
| 2026H1 | -0.01 | **2.67** | -3.639 / 3.682 | **0.375 / 0.40** | 0.37 / 0.39 |

- **The coin sign-flip alone under-covers.** When two forecasters differ systematically, for example one has slightly higher forecasts, the sign of d is shared across coins on a day. Flipping per coin destroys that sharing, so the flip null is too narrow.
- **The 2026H1 design is heavy-tailed.** A few days with extreme young-coin variance dominate the day means, and even the bare DM rule fails there.

**E2, the ideation's rule.** The rule was: DM statistic above the q95 of a permuted-feature null. It is not a null for "beats the panel HAR".

- A no-signal challenger was built as the panel HAR forecast of another random young coin on the same day, which is the best a permuted-feature model can learn. Against the panel HAR its DM t has mean -3.94 and q95 -3.29 over 100 permutations.
- Every equal-accuracy world in E1 clears that line: a false pass rate of **100 %**.

**Amendment (1), fixed before registration.** The registered lines are:

- hi = max(coin sign-flip q95 of the real loss pairs, B 2,000; the E1 q95);
- lo = min(the q05s);
- E1 lines IS 1.383 / -1.260; HO 3.682 / -3.639 (the wider of the two half-year designs).

On the E1 worlds, the registered rule falsely passes / contradicts 0.04 / 0.02 (IS), 0.00 / 0.00 (2025H2) and 0.04 / 0.05 (2026H1).

**E3, IP-1 power.** Planted challengers take the form ln f = ln f_HAR + w ln(RV / f_HAR) + 0.3 xi, where xi is iid N(0, 1): a pull toward the outcome, plus fixed forecast noise. Power is the share of 30 draws clearing the registered rule.

| w | IS gain in QLIKE | IS power (t mean) | 2025H2: gain, power (t) | 2026H1: gain, power (t) |
|---|---|---|---|---|
| 0.05 | 15.9 % | 0.97 (1.64) | 19.7 %, 0.00 (1.50) | 4.6 %, 0.03 (2.20) |
| 0.10 | 32.1 % | 1.00 (2.11) | 37.3 %, 0.00 (1.80) | 17.0 %, 1.00 (5.84) |
| 0.20 | 54.3 % | 1.00 (2.49) | 60.1 %, 0.00 (2.01) | 37.2 %, 1.00 (7.86) |
| 0.30 | 68.3 % | 1.00 (2.79) | 73.5 %, 0.00 (2.18) | 52.8 %, 1.00 (8.91) |

**Reading.**

- QLIKE gains on this panel are concentrated on rare days when HAR badly under-forecasts. Even a small pull toward the outcome buys large average gains, while the DM t grows slowly (1.6 -> 2.8 in sample).
- In sample the rule detects gains of about 16 % or more. The grid did not reach gains below 5 %, so power there is not measured and should be read as low.
- **The holdout has essentially no power.** The 2025H2-type half-year never clears the HO line of 3.68, which the heavy-tailed 2026H1 design set.
- **IP-1:** holdout power at the grid's smallest gain is 0.00, far below 0.5. So the later read OSA-TFM-YOUNG-L (2027 H1) is registered. It is blocked until by1h is refreshed (a download; the user's decision).

**Mistake fixed before registration.** The first E3 version used ln f = (1 - w) ln f_HAR + w (ln RV + eta), with eta the coin's permuted residuals. There, both the signal and the noise scale with w, so d is proportional to w and the DM t does not move with the effect size (t 2.12 -> 2.29 from 2.4 % to 21 % gain). It was replaced by the fixed-noise form above, and the premise was rerun from scratch. The first pass is kept in the scratch log; its E1 / E2 numbers are identical, because the worlds are seeded.

## f. Other amendments and caveats

- **(2) Start date.** Origins start in 2025-07 (section c).
- **(3) Training recipe and refit asymmetry** (section d).
- **(4) Base losses used in the premise.** The premise used the panel HAR's in-sample losses (section e). The transformer was never scored.
- **One regime.** by1h runs 2024-12 .. 2026-12-18. The in-sample window is 12 months and the holdout is 5.5 months.
- **Survivorship.** The universe is survivor-selected (CASCLONG's 775 files).
- **Equal weight per origin day.** Days with many young listings weigh the same as days with few.
- **Priors and family.** Charter v4 prior: analyst 0.10 -> 0.067 (own structural). Family DESKAUD -> FORECAST (`ledger.family_of`; n_trials FORECAST 1,750, PROGRAM 14,101). tier3a is not eligible.
