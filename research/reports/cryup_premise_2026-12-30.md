# CRYUP premise D-CRYUP-P (IDEATION-18 2026-12-30g programme 5, charter v4)

**Status.** Premise only, committed alone before registration. No statistic of a MEC-CRYEQ-UP target was computed: no QQQ / IVV / IWM outcome on a BTC up-stress day was counted. Code `src/ai_trader/research/cryup/` (common, data, stats, premise, run, later; frozen at this commit), tests `tests/test_cryup.py` (8, offline, pass), outputs `data/research/cryup/premise*.json` (32 KB). Every job ran under the governor (light slot, `--mb 600`, 1 thread). **9 / 9 checks pass**; 5 input sha256 pins and 25 function pins sit in premise.json.

**Ids.** MEC-CRYEQ-UP (primary, mechanical, parent MEC-CRYEQ-STRESS), the IP-1 later read MEC-CRYEQ-UP-L, this premise D-CRYUP-P (descriptive), and the DCHK18 exact checks D-KNOWNTS-IMPACT, D-RL8-REREAD, D-KILL5-NOW and D-SECT-AI (descriptive). Family DESKAUD, which the ledger maps to FORECAST.

**Loader.** CRYEQ's frozen loader (`cryeq.data`, frozen at 6155e74) supplies every daily frame. CRYUP only adds the up-stress flag on the same rows: up-stress(d) iff r_B(d) > +1.5 x the trailing 60-calendar-day sd of BTC-USD's UTC-day log return. BTC-USD's UTC day closes 4-5 h after the 16:00 ET close. That is the disclosed proxy, as in CRYEQ, and the 16:00 ET alignment is an arm.

## 1. RB-1 reproductions (all exact)

| comparator | expected | reproduced |
|---|---|---|
| Ideation pilot: BTC up-stress days at +1.5 sd on QQQ days, 2018-20 / 2021-22 / 2023-25H1 / HO | 53 / 33 / 60 / 10 | 53 / 33 / 60 / 10 |
| same at +2 sd | 27 / 16 / 31 / 8 | 27 / 16 / 31 / 8 |
| same, down-stress at -1.5 sd | 45 / 45 / 32 / 11 | 45 / 45 / 32 / 11 |
| MEC-CRYEQ-STRESS down side from CRYEQ's frozen code (`cryeq.run._cells`), every key of `res_stress.json`'s primary cells (counts, D, lb90, ub90, null quantiles, p values, pass) | E1 13 / 5 of 45, D 0.178; E2 25 / 1 of 45, 0.533; E3 14 / 1 of 32, 0.406; GAP 0.455; HO 6 / 0 of 11, 0.545 | identical in every key and era |
| CRYEQ's registered thresholds | 0.11162 / 0.07118 / 0.09375 / 0.09524 / 0.19909 | identical to the last digit |

## 2. Counts

- **Up-stress days at +1.5 sd paired with an NYSE day** (the primary's n), with episodes (up-stress days within 3 calendar days of each other):

  | era | NYSE days | up-stress days | episodes | down-stress days (CRYEQ) |
  |---|---|---|---|---|
  | E1 2018-2020 | 756 | 53 | 43 | 45 |
  | E2 2021-2022 | 503 | 33 | 31 | 45 |
  | E3 2023-2025H1 | 624 | 60 | 50 | 32 |
  | GAP 2025H2-2026H1 (no verdict weight) | 251 | 14 | 14 | 22 |
  | HO 2026-07-01 .. 12-21 | 121 | 10 | 6 | 11 |

- **Calendar up-stress days**: 61 / 37 / 69 / 17 / 11. Between 8 % and 18 % fall on weekends and never pair in the primary. The union arm carries them to the next ETF row: 60 / 37 / 67 / 17 / HO 11.
- **V-shaped episodes**: 13 / 13 / 10 / 4 / 3 up-stress days lie within 3 days of a down-stress day. These rebound days are part of the claim's population, not removed.
- **Arms' counts**: +2 sd 27 / 16 / 31 / 7 / 8. ETH as the crypto leg (lake Binance ETHUSDT 1h; CRYEQ's post hoc redo after its frozen ETH arm read the wrong file) 55 / 35 / 50 / 21, with only 2 in HO because the lake's ETH bars end 2026-08-01. The 16:00 ET alignment (lake BTCUSDT 1h from 2020-04): 12 / 25 / 58 / 17 / 10. QQQUSDT's own 16:00 ET closes in HO: 10.

## 3. PS-1(d): null simulations

**Synthetic world** (CRYEQ's: zero correlation, a shared AR(1) log-vol factor, t(4) shocks, 1,000 eras of 750 days).
- Forbes-Rigobon's trap is present on the up side too. The tail rate |z_Q| >= 1 is 0.315 on up-stress days against 0.232 on ordinary days.
- D_up is centred at -0.0002 (sd 0.084). The asymmetry form cancels the shared vol state.
- False pass: 0.043 for the calibrated rule and 0.042 for the ideation's day-bootstrap rule. False contradiction (ub90 < 0): 0.036.

**Real design: the ordinary-day shift null.**
- The era's up-stress flags are rolled by every circular offset of at least 30 days. The pseudo days that land on *ordinary* days (neither up- nor down-stress) form the null sets, and D_up is computed on each.
- **Away from BTC stress, QQQ has more up-tail than down-tail days.** The null median is +0.023 / +0.039 / +0.056 (E1 / E2 / E3), with mean +0.028 / +0.044 / +0.049. Under the ideation's H0 (D_up <= 0) a no-link world therefore 'passes' too often.
- On every pseudo set, the ideation's day-bootstrap rule (D_up > 0 and day-bootstrap lb90 > 0) passes **0.065 / 0.104 / 0.119** of the time. The episode-bootstrap rule alone passes 0.073 / 0.119 / 0.124. The calibrated rule passes 0.045 / 0.052 / 0.046 (GAP 0.047, HO 0.032).
- This is the mirror of CRYEQ's finding. There, the down-side null was centred below zero, so H0 D <= 0 was conservative. Here it is centred above zero, so the calibration is required rather than cosmetic.
- **The parent-style null** puts pseudo days on any non-up-stress day, down-stress days included. It is pulled down by the down-side coupling (median 0.020 / 0.000 / 0.019, q95 0.135 / 0.156 / 0.132). The ordinary-day null is the conservative choice and is the one to register. The parent-style q95 is reported as an arm.
- **First run (disclosed).** The false-pass rates were first computed on a 1-in-5 subsample of the pseudo sets, with 300 synthetic worlds. Two checks then failed by sampling noise: synthetic 0.067, E2 0.067, E3 0.071, all against a cap of 0.06. Since every pseudo set defines the q95 itself, the run was repeated on all pseudo sets and on 1,000 worlds. The thresholds are unchanged, because they come from the full null in both runs.

**Thresholds to register** (ordinary-day shift-null q95, recomputed in the run and required to match exactly):

| E1 | E2 | E3 | GAP (reported) | HO |
|---|---|---|---|---|
| 0.15217391304347827 | 0.22103174603174575 | 0.16326530612244897 | 0.36363636363636365 | 0.25 |

The HO null has only 62 pseudo sets (10 up-stress days on 121 rows), so its q95 is coarse.

## 4. IP-1: power of the calibrated rule

Outcomes are drawn parametrically on the real up-stress counts and episodes, with stress-day tail mass T = 0.40 (0.32 and 0.50 in premise_c.json). Each cell gives P(pass), with the day-bootstrap rule in brackets.

| true D_up | E1 (53) | E2 (33) | E3 (60) | joint IS | HO (10) |
|---|---|---|---|---|---|
| 0 | 0.03 | 0.02 | 0.04 | - | 0.05 |
| 0.10 | 0.25 | 0.15 | 0.24 | 0.009 | 0.16 |
| **0.15 (pre-stated)** | **0.47** (0.55) | **0.26** (0.38) | **0.47** (0.60) | **0.056** | **0.21** |
| 0.20 | 0.64 | 0.42 | 0.69 | 0.18 | 0.24 |
| 0.30 | 0.98 | 0.79 | 0.98 | 0.75 | 0.44 |

- The ideation's 0.35 'realistic power' does not hold. At the pre-stated 0.15, the three-era conjunction passes about 6 % of the time, and only an effect near 0.30 is likely to clear all three eras.
- **Inconclusive is the expected outcome unless the up-side coupling is as strong as the down side**, where CRYEQ found D 0.41-0.53 in E2 / E3.
- **HO power is 0.21 at 0.15 (0.44 at 0.30), below 0.5.** The later read MEC-CRYEQ-UP-L (calendar 2027, read on or after 2028-01-10) is therefore registered under IP-1. It needs a user-approved daily refresh of cotx/raw BTC-USD and QQQ through 2027-12-31; no download was made.

## 5. Amendments to the ideation (before registration)

1. **The calibrated rule replaces the day-bootstrap rule.** An era passes iff D_up > 0, the episode-cluster bootstrap lb90 > 0 (10,000 draws; episodes are up-stress days within 3 calendar days), and D_up exceeds the era's ordinary-day shift-null q95 (thresholds above). The era contradicts iff the episode ub90 < 0. The ideation's day-bootstrap rule is reported as an arm.
   - Reason: under the real design its false-pass rate is 6-12 %, because QQQ's ordinary-day asymmetry is positive.
   - This is the parent's rule, with the null restricted to ordinary days.
2. **The ETH arm uses the lake's Binance ETHUSDT 1h** (CRYEQ's post hoc redo), not BOOKXR's ETH file, which holds a trend sleeve's returns (CRYEQ mistake). Its HO has 2 days and is reported only.

## 6. TW-1 and what was seen

- **Fixed in advance, with nothing tuned on outcomes:** k 1.5 (arm 2.0), the 60-day windows, the eras, the 3-day episode gap, SHIFT_MIN 30, the minimum of 5 days per pseudo set, B and the seeds (SEED 20261850 plus run.SEEDS offsets).
- **Seen before writing:** every CRYEQ number (report, premise and res_stress.json, including the down-side counts above, 55 down vs 2 up), the IDEATION-18 pilot counts, and this premise's outputs.
- **Not seen:** any ETF outcome on a BTC up-stress day. Part a counts only the conditioner, part c's null uses ordinary days only, and the power runs are parametric.
- **The down-stress days are known** (CRYEQ). They enter the CRYUP null only as excluded days.
