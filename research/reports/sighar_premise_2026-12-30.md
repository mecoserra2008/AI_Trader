# SIGHAR premise D-SIGHAR-P (2026-12-30)

IDEATION-19 (`research/ideation/2026-12-30h_candidates.md`, commit 08671d6), programme 2 SIGHAR: section 6 items 4 (OSA-HAR1D-BYNEW, primary), 12 (OSA-SIGFAC-AGE) and 15 (OSA-HAR1D-L, later read), and section 7 row 2 (D-SIGHAR-P). The question is whether the house HAR-1d daily variance, as `tools.market_state` prints it (`har_sigma_day`), beats the corrected house daily variance (1.33 x 24 sigma_1h^2) by at least 1 % QLIKE on Bybit coins that SIGNAT never read. A second question is whether a coin-age factor (1.50 for coins listed under 365 days, else 1.33) beats the single 1.33. Charter v4 PS-1 / PS-1(d) / RB-1 / IP-1.

**No OSA-HAR1D-BYNEW or OSA-SIGFAC-AGE statistic was computed here.**

- No RV24, day return or QLIKE of any by1h coin was read. The by1h design keeps the origin grid and the forecasts only. `data.coin_origins(keep_outcome=False)` never returns outcomes, and `premise.part_b` asserts this.
- The age-factor QLIKE was not computed on bn1h E2 / E3 (its in-sample eras). The age null was built from bn1h E1 and HO rows, which are not test data.
- The only real QLIKE values used are SIGNAT's bn1h HAR and corrected-house rows. SIGNAT already read and published those (its arms). They are the noise source of the null simulation.

Run details:

- **Code:** `src/ai_trader/research/sighar/` (`common`, `data`, `stats`, `premise`, `run`, `later`, `record`), frozen in this commit. `premise.json` holds 21 function sha256 pins, plus the combined sha256 of the 775 by1h files and of the bn1h main and refresh files, SIGNAT's res.json, design.parquet and bn_panel.parquet.
- **Tests:** `tests/test_sighar.py` (8, offline, pass). One test checks that the print rule equals `market_state._vol_block` on synthetic bars.
- **Runs:** under the governor (light slot, `--mb 1000`, 1 thread), about 10 minutes in all. Outputs are in `data/research/sighar/` (17 MB). **all_pass: true (15 / 15 checks)**, after two amendments made before registration (section e).
- **Nothing was downloaded.** No lake write, and no config, crate, desk code, tools code, engine, gate, desk loop or process was touched.

## a. RB-1: SIGNAT's HAR arms rebuilt exactly

SIGNAT's frozen code was rerun: `signat.data.panel` on DESKXR's primary coins with outcomes, then `signat.run.cells`. The rebuilt values match `data/research/signat/res.json` exactly (difference 0.0, origin counts equal):

| arm (SIGNAT's orientation) | E1 2021-22 | E2 2023-24H1 | E3 2024H2-26H1 | HO 2026-07 .. 12-27 |
|---|---|---|---|---|
| HAR-1d vs native, rel | -0.1992 | -0.1996 | -0.1730 | -0.2563 |
| corrected house vs HAR-1d, rel | +0.1016 | +0.0956 | +0.1902 | +0.0618 |
| HAR rows | 15,567 | 19,855 | 56,536 | 26,743 |

The rebuilt bn1h panel (128,902 origins) is saved as `bn_panel.parquet` with listing ages.

- **Listing age** follows VOVREP's rule: the earlier of the first bn1h bar and the Bybit launch (`stoptail.common.launch_sources`).
- **Amendment before registration:** a first bar at or before the file start (2021-01-01 on bn1h, 2024-12-01 on by1h) is not a listing. Such a coin is "listed before the file", treated as old, and its age is unknown. The first draft would have dated 21 old bn1h coins to 2021-01-01, which made them look young in E1.
- **Young shares (< 365 days) on bn1h:** 0.26 / 0.24 / 0.37 / 0.23 (E1 / E2 / E3 / HO).

## b. The by1h design

**Universe.**

- **Source:** STRESSCORR / SIGAUD's crypto by1h universe: 775 files, no TradFi and no pegged token among them.
- **New coins:** 595 have no bn1h file. 571 of them have origins.
- **Overlap control:** 174 are in DESKXR's primary Binance set.
- **Ideation unit count reproduced exactly:** coins with at least 2,000 valid bars are **534** new coins in 2024H2-26H1 and **344** in the holdout (overlap: 163 / 163).

**Bars and origins.**

- **Bars:** `stresscorr.data.read_by1h`, then READAUD's filler rule (9 bars removed), then DESKXR's `frame_from_bars`. The listing burn-in applies only when the first bar is after the 2024-12-01 file start (225 new coins).
- **Origins:** 00:00 UTC, after `modelrisk.sig.origins_1h`'s 1,000-row warm-up and only with a complete RV24 window. The window's availability is used; its value is not.
- **One regime.** by1h starts on 2024-12-01, so the IS segment "2024H2-26H1" really runs from 2025-01-12 to 2026-06-30. The HO runs from 2026-07-01 to 2026-12-17, where by1h ends.

**The HAR print** (`data.har_print`):

- It equals `market_state._vol_block`: `har_forecast` on `daily_measures`' daily RV (min 180 days). If that fit is unavailable at the origin, the 60-day fit is used (`har_short_fit`). If neither exists, the origin is `har_unavailable`.
- `market_state._vol_block` was run on the 1h frame truncated at 40 sampled origins (10 coins). **40 / 40** gave the same `har_sigma_day` (to 1e-6) and the same short-fit flag, including 15 short fits and 4 unavailable cases.
- **Where HAR is computed and printed:** it is computed in `tools/market_state.py::_vol_block`. It is printed in the card text ("HAR σ/day ..."), and it feeds `zones_4h` (`har_sigma_day or robust_sigma_day`).
- **Caveat on the live card:** it computes HAR on the lake's history, which for many young contracts starts at the 2026-11-05 backfill. This test uses by1h's full history, so it measures what the card would print with full history (D-HARCARD, DCHK19, counts the live gap).

| | origins | coins | days | HAR printed | of which short fit | har_unavailable (dropped) |
|---|---|---|---|---|---|---|
| new, IS | 198,648 | 546 | 535 | 187,963 (534 coins, 515 days) | 60,318 | 10,685 |
| new, HO | 56,827 | 361 | 170 | 56,382 (357 coins, 170 days) | 2,554 | 445 |
| overlap, IS | 61,889 | 165 | 535 | 58,709 | 18,768 | 3,180 |
| overlap, HO | 27,112 | 166 | 170 | 26,926 | 1,630 | 186 |

**Other facts about the design.**

- **Coins per day** (HAR rows, new): 365 in IS and 332 in HO.
- **Young share** (listed < 365 days at the origin): 0.29 IS, 0.16 HO. Median age 618 / 846 days.
- **Input-only disagreement** ln(HAR) - ln(corrected house): mean -0.14 / -0.09 and sd 0.61 / 0.47 (IS / HO). HAR prints lower than the corrected house on the median origin.
- **by1h BTCUSDT 1h closes** equal the lake's Bybit 1h closes on all 17,949 common hours.

## c. PS-1(d): a null with real QLIKE noise

SIGNAT's logged mistake was that a Gaussian log-error model understated QLIKE noise 5-10x. This time the null is built from real rows.

**How the worlds are built.**

- Each world is a moving-block bootstrap (10-day blocks) of the by1h design's days.
- Each design day takes as many real bn1h rows from the **same calendar day** as the by1h design has coins (with replacement). Each row is a QLIKE of HAR and of the corrected house on real RV24.
- The IS design draws from bn1h E3 rows; the HO design draws from bn1h HO rows. 1,000 worlds per set.
- **Pools:** all bn1h coins, or young bn1h coins only, as a stress for the young by1h set. A day with fewer than 5 young rows falls back to all coins.
- **Two null constructions:**
  - "add": HAR's day-mean QLIKE shifted so that the pool ratio QL_H / QL_A equals the scenario. This keeps the real difference series' shape.
  - "mul": HAR's QLIKE scaled by r / R0.
- **Scenarios:** r = 1.00 (equal), 0.99 (the boundary), 1.01, 0.98, 0.95, 0.94 (SIGNAT's roughly 9 % advantage shrunk by a third), 0.91, 0.88, 0.85.
- **OSA-SIGFAC-AGE:** the same machinery on bn1h E1 + HO rows (H = the age-factor variance), mapped unpaired onto the E2, E3 and by1h-new HO designs.

**Findings: the registered rule was miscalibrated, and it was fixed before registration.**

1. **QLIKE differences are strongly skewed.** In the pools, HAR's mean advantage over the corrected house comes from rare days where the corrected house is far too low:
   - pool ratio R0 = 0.83 on the IS calendar (bn1h E3), 0.94 in HO;
   - in most worlds without those days, HAR looks worse with a small SE.
   - With nominal 1.96 limits, the **false-contradiction rate at equal skill was 36 % ("add") and 17 % ("mul") on the IS design**, 21 % / 11 % with the young pool, and 1-3 % in HO.
   - The age factor's difference series is just as skewed: a young coin's big-RV days favour the larger factor. Its equal-skill false-contradiction rate was 11-16 %.
2. **The NW lag-7 SE under-covers.**
   - On bn1h E3's own design, the across-world sd of rel is 1.59x the mean NW SE ("add"; 1.41x "mul"), and 1.70x the real HAC SE that SIGNAT's data give (0.053).
   - On the by1h IS design the ratio is 1.42 / 1.30; in HO 1.03-1.08.
   - The simulated mean NW SE is 1.07x the real one, so the worlds do reproduce the real SE level (check `sim_se_level_within_0.6_1.6`).
3. **Fix (registered).** The rule keeps its form, but with multipliers calibrated per segment. Each multiplier is the largest simulated 2.5 % tail quantile over the segment's designs and both constructions, floored at 1.96 and rounded up to 2 dp:
   - pass iff zbar + M_PASS SE < 0;
   - contradicts iff dbar - M_CONTRA SE_d > 0.

| id, segment | M_PASS | M_CONTRA | quantiles behind them |
|---|---|---|---|
| OSA-HAR1D-BYNEW, IS | 1.96 (floor; q 1.20-1.51) | **7.12** | t_d q97.5: 5.76 / 2.97 (bn1h E3 calibration), 7.12 / 2.92 (IS all), 5.57 / 2.75 (IS young) |
| OSA-HAR1D-BYNEW, HO (and OSA-HAR1D-L) | **2.71** | 2.00 | t_z q2.5 at the boundary: 2.55 / 2.70 (HO all), 2.38 / 2.38 (HO young) |
| OSA-SIGFAC-AGE, IS (bn1h E2, E3) | 1.96 (floor) | **4.11** | t_d q97.5 4.11 / 4.09 (E2), 3.43 / 3.41 (E3) |
| OSA-SIGFAC-AGE, HO (by1h-new) | 1.96 (floor) | **3.95** | 3.94 / 3.76 |

**The nominal 1.96 verdicts will be reported beside the registered ones.** The decisive p is reported on the calibrated scale, Phi(1.96 zbar / (M_PASS SE)).

**Rates with the registered multipliers:**

- false contradiction at equal skill is at most 2.5 % in every set;
- a 1 %-worse (r 1.01) forecaster passes at most 1.1 %;
- the boundary passes at most 2.5 %.

**IP-1 power** (P(pass), "add" / "mul"):

| r = QL_H / QL_A | 1.00 | 0.98 | 0.95 | 0.94 | 0.91 | 0.88 | 0.85 |
|---|---|---|---|---|---|---|---|
| BYNEW IS, all-coin pool | 0 / 0 | 0 / 0 | 0.00 / 0.01 | 0.00 / 0.02 | 0.02 / 0.09 | 0.15 / 0.22 | 0.43 / 0.47 |
| BYNEW IS, young pool | 0.00 / 0.00 | 0.00 / 0.01 | 0.01 / 0.02 | 0.01 / 0.02 | 0.05 / 0.08 | 0.21 / 0.22 | 0.57 / 0.53 |
| BYNEW HO, all-coin pool | 0.01 / 0.01 | 0.04 / 0.05 | 0.18 / 0.18 | **0.25 / 0.25** | 0.54 / 0.56 | 0.78 / 0.84 | 0.92 / 0.97 |
| BYNEW HO, young pool | 0.02 / 0.02 | 0.02 / 0.02 | 0.06 / 0.06 | 0.08 / 0.07 | 0.15 / 0.15 | 0.27 / 0.28 | 0.42 / 0.46 |

- **OSA-HAR1D-BYNEW is weak in sample on this calendar.** It passes only if HAR's advantage on the new coins is 12-15 % or more, a level SIGNAT saw on bn1h E3 (-0.16 in this orientation).
  - The holdout carries most of the power: 0.25 at the shrunk 6 %, 0.54 at 9 %, 0.92 at 15 %.
  - Inconclusive is the likely outcome if the advantage is near the shrunk effect.
- **OSA-SIGFAC-AGE is precise.** Its difference is non-zero only on young rows, and its day noise is small (sd of rel about 0.002-0.003).
  - P(pass) is at most 0.01 at the boundary, 0.99-1.00 at a 2 % advantage, and 1.00 at 5 %, for E2, E3 and by1h-new HO alike.
  - Joint IS power is 0.999 at 2 %.
- **IP-1:** the by1h test is one regime, and its holdout power at the shrunk effect is 0.25 (young pool 0.08). **OSA-HAR1D-L**, OSA-HAR1D-BYNEW's rule on bn1h 2027 H1, is therefore registered with the HO multipliers, as the ideation specifies.

## d. Checks (premise.json, all pass)

- **RB-1:** SIGNAT's two HAR arms and their counts are exact.
- **Origins:** all at 00:00 UTC and inside a segment. The new and overlap sets are disjoint.
- **`market_state._vol_block`:** reproduced on 40 / 40 origins.
- **by1h BTCUSDT:** equals the lake on every common hour.
- **Coverage:** at least 100 new coins with a HAR print in each segment.
- **Simulation fidelity:** the simulated SE level is 0.6-1.6x the real one.
- **Code constants:** the registered multipliers in `common.M_PASS / M_CONTRA` equal the premise's.
- **Error rates:** equal-skill contradiction at most 5 % and boundary pass at most 5 %, in every set and construction. A forecaster that is not better (r 1.00, 1.01) passes at most 2.5 %.

## e. Amendments, mistakes and caveats (all before registration)

- **Calibrated multipliers** replace the nominal 1.96 limits (section c). This is the miscalibration the premise was asked to find, and it is fixed before registration.
- **Listing age of file-start coins** (section a).
- **Block-bootstrap start range.** The first draft never drew the last 10 days of a pool. This was fixed, and every rate above is from the fixed code.
- **The "not better passes" check** was first written as at most 1 % at r 1.01. The young-pool "mul" HO set gives 1.1 %. The check was amended to the nominal level: at most 2.5 % at r 1.00 and 1.01.
- **Seen before writing (disclosed):**
  - every number in the SIGNAT and DESKXR reports (HAR beat the corrected house by 6-19 % on bn1h, arm);
  - the IDEATION-19 pilot counts;
  - the premise outputs above.
- **Not seen:** any QLIKE, RV24 or realised-to-forecast ratio of a by1h coin; the age-factor QLIKE on bn1h E2 / E3.
- **One regime on new units.** It adds coins, not an era. The young-coin by1h set is noisier than the bn1h pool (its RV is less tied to BTC). The young pool is the stress case, not a measurement of the new coins' noise.
- **Day weighting** is equal per origin day, as in SIGNAT. Young coins dominate by count.
