# CRYEQ premise D-CRYEQ-P (IDEATION-17 2026-12-30f programme 3, charter v4)

**Status.** Premise only, committed alone before registration. No statistic of a MEC-CRYEQ-STRESS or MEC-TFPERP-WKBTC target was computed: no QQQ / IVV / IWM outcome on a BTC stress day and no perp beta to BTC in any window. Code `src/ai_trader/research/cryeq/` (common, data, stats, premise, run, later, cap; frozen at this commit), tests `tests/test_cryeq.py` (10, offline, pass), outputs `data/research/cryeq/premise*.json` (44 KB). Every job ran under the governor (light slot, `--mb 1000`, 1 thread). **11 / 11 checks pass**; 6 input sha256 pins and 43 function pins sit in premise.json.

**Ids.** MEC-CRYEQ-STRESS (primary, mechanical), MEC-TFPERP-WKBTC (mechanical), D-CRYEQ-CAP (exact check, descriptive), later reads MEC-CRYEQ-STRESS-L and MEC-TFPERP-WKBTC-L, and this premise D-CRYEQ-P (descriptive). Family DESKAUD, which the ledger maps to FORECAST.

## 1. RB-1 reproductions (all exact)

| comparator | expected | reproduced |
|---|---|---|
| Ideation pilot: BTC stress days at -2 trailing sd (BTC-USD, 60 calendar days, lagged), 2018-20 / 2021-22 / 2023-25H1 / HO | 29 / 27 / 25 / 8 | 29 / 27 / 25 / 8 |
| STRESSCORR D-STRESS-HRS: H-AUD-CORR stress hours on the lake's Bybit BTCUSDT 1h (gateaud.corr.stress_flags), per half | 456 / 934 / 174 / 337 | 456 / 934 / 174 / 337 |
| COSTOPX D-COSTOP-CAP (costopx.run.replay, frozen): spec A live kept / stress w 1.0 kept / blocked | 1,440 / 1,309 / 177 | 1,440 / 1,309 / 177 |
| same, spec B | 1,792 / 1,667 / 168 | 1,792 / 1,667 / 168 |

## 2. Counts

- **BTC-USD** (cotx/raw): 4,480 UTC-day rows from 2014-09-17 to 2026-12-22, with no calendar gaps.
- **Stress days at -1.5 sd paired with an NYSE day** (the primary's n), with episodes (stress days within 3 calendar days of each other):

  | era | NYSE days | stress days | episodes |
  |---|---|---|---|
  | E1 2018-2020 | 756 | 45 | 39 |
  | E2 2021-2022 | 503 | 45 | 39 |
  | E3 2023-2025H1 | 624 | 32 | 29 |
  | GAP 2025H2-2026H1 (no verdict weight) | 251 | 22 | 14 |
  | HO 2026-07-01 .. 12-21 | 121 | 11 | 9 |

  The ideation assumed about 55 per era. BTC stress days on weekends (8-19 % of stress days per era) never pair with an ETF row in the primary. The union arm carries them to the next ETF row: 58 / 49 / 37 / HO 13.
- **Arms' counts.** At -2 sd: 20 / 25 / 21 / HO 7. ETH as the crypto leg: 45 / 38 / 50 (BOOKXR's ETH spot file ends 2026-07-30, and its last row, -0.75 on 07-31, is dropped as a partial day). The 16:00 ET alignment arm (lake BTCUSDT 1h from 2020-03-25): 7 (2020-04 .. 12) / 34 / 40 / HO 12. QQQUSDT and NVDAUSDT 16:00 ET closes in HO: 11 each.
- **Hourly panel** (lake Bybit LAST 1h as of 2026-12-30 00:00 UTC, bars by ET date):

  | segment | weekend hours | off-hours | weekends |
  |---|---|---|---|
  | QQQUSDT IS 2026-05-07 .. 06-30 | 368 | 308 | 8 |
  | QQQUSDT HO 2026-07-01 .. 12-27 | 1,197 | 1,024 | 26 |

  - Zero-volume bars are rare: 1.6 % of IS weekend hours on QQQUSDT, 3 % on AAPLUSDT in IS, and 25 % of IWMUSDT's HO weekend hours.
  - IWMUSDT is in the lake only from 2026-11-05, so it is an HO-only arm (8 weekends).
  - BTC's own weekend / off-hours variance ratio is 0.40 in IS and 1.02 in HO. The perps' weekend variance is 0.22-0.74 of their off-hours variance.

## 3. PS-1(d) null simulations

- **MEC-CRYEQ-STRESS, synthetic world.** 300 simulated eras of 750 days, with zero correlation, a common log-vol AR(1) factor (phi 0.985, sd 0.5) and t(4) shocks.
  - Forbes-Rigobon's trap shows up as expected: the tail rate of QQQ (|z| >= 1) is 0.31 on stress days against 0.24 on other days.
  - **D stays centred at 0.003** (sd 0.079).
  - False-pass rates: 0.040 for the bootstrap-only rule and 0.033 for the calibrated rule. False contradiction (ub90 < 0): 0.037.
- **MEC-CRYEQ-STRESS, real design.** The shift null rolls each era's stress flags by every offset of at least 30 days and keeps only pseudo stress days that land on non-stress days.
  - **Its median is negative: -0.025 / -0.069 / -0.067 (E1 / E2 / E3).** Away from BTC stress, QQQ has more up-tail days than down-tail days. A no-link world therefore sits below D = 0, and the registered H0 (D <= 0) is conservative against it.
  - The bootstrap-only rule passes 1.4 / 1.1 / 0.9 % of the null's pseudo sets, and the calibrated rule passes the same.
  - Registered thresholds (the shift null's q95): **E1 0.1116, E2 0.0712, E3 0.0938, GAP 0.0952, HO 0.1991**. run.py recomputes them and must match exactly.
- **MEC-TFPERP-WKBTC, placebo perp.** The placebo is y = 0.15 x + e, with real BTC hours, real windows and weeks, and t(4) noise at the perp's per-window residual variance. 400 simulations per cell.
  - Delta's null mean is +0.001 in both segments.
  - The rule's false-pass rate is 0.003 (IS) and 0.000 (HO). The ub90 < 0 rule contradicts 6 % of the time.
  - **The correlation comparison would be badly biased:** with equal betas, corr_weekend - corr_off averages +0.35 in HO and +0.37 in part B, because weekend perp noise is small. A beta comparison is the right statistic, as the ideation argued.

## 4. Amendments before registration (TW-1: none uses an outcome)

1. **MEC-CRYEQ-STRESS verdict rule (calibrated).** An era passes iff D > 0, the episode-cluster bootstrap lb90 > 0 (10,000 draws) and D exceeds the era's shift-null q95. It contradicts iff ub90 < 0. Two changes from the ideation:
   - Episodes replace the day-block bootstrap, because stress days cluster: 45 days fall in 39 episodes in E1.
   - The q95 condition guards against QQQ's own unconditional asymmetry.
2. **MEC-TFPERP-WKBTC segments are split at the knowledge cutoff.** IS runs 2026-05-07 .. 06-30 (8 weekends) and HO runs 07-01 .. 12-27 (26). The ideation's parts A (05-07 .. 08-31) and B (09-01 .. 12-27) straddle 2026-07-01, so they are kept as arms.
3. **Proxies, disclosed.**
   - BTC-USD's UTC day closes 4-5 h after the 16:00 ET close. The exact-alignment arm uses lake BTCUSDT 1h from 2020-04.
   - Monday ETF rows span the weekend, while the BTC day is Monday's UTC day.
   - The union arm carries weekend and holiday stress days to the next ETF row.

## 5. IP-1 power (calibrated rule, real stress-day counts and episodes; tail mass on stress days T = 0.40, arms 0.32 / 0.50)

| | D 0.15 | D 0.20 (pre-stated) | D 0.30 |
|---|---|---|---|
| E1 | 0.45 | 0.69 | 0.97 |
| E2 | 0.47 | 0.66 | 0.97 |
| E3 | 0.34 | 0.52 | 0.92 |
| joint IS | 0.07 | **0.23** (ideation 0.50) | 0.86 |
| HO | 0.21 | **0.28** | 0.55 |

- MEC-TFPERP-WKBTC: P(pass) is 0.47 / 0.99 (IS) and 0.46 / 1.00 (HO) at Delta 0.10 / 0.20. At the 0.10 boundary it is about 0.5 by construction.
- **Later reads:**
  - **MEC-CRYEQ-STRESS-L** is registered because HO power is 0.28 < 0.5. It reads calendar 2027, on or after 2028-01-10. At about 22 stress days (the GAP design) its power is 0.43 at D 0.20 and 0.77 at D 0.30. It needs a user-approved daily refresh of cotx/raw BTC-USD and QQQ.
  - **MEC-TFPERP-WKBTC-L** is registered because the ideation makes the within-regime result provisional until a later read. IP-1 alone would not require it (HO power is 1.0 at Delta 0.20). It reads 2027-01-04 .. 07-04 on the lake's QQQUSDT / BTCUSDT 1h bars, on or after 2027-07-12.

## 6. D-CRYEQ-CAP (exact check; run after registration)

- The desk's 200 sessions hold crypto candidates only (the counts are taken in the run).
- WS16-on-TradFi: the WS16 trade layer runs on the 28 lake stock / ETF perps (SPY, GDX and IBIT out; gold and pegged tokens out), using eq/klines 1h to 12-01 and the lake after that.
- The walk was smoke-tested on QQQUSDT before registration. That smoke run printed its first three trades (14 trades in all). No correlation, class, stress state or replay was computed.

## 7. Seen before writing (disclosed)

- Every number in the STRESSCORR, COSTOPX, BOOKXR, TFLONG, TFTRAIT and CRYSESS reports.
- The FOMCX and RELGAP results in the git log.

## 8. What was not done

- Nothing was downloaded.
- Nothing was written to the lake, config/, crates/, the engine, desk loops or any process.
- SPY was not read, and the option history was not opened.
