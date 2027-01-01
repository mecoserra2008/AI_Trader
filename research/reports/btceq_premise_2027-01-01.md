# BTCEQ premise (D-BTCEQ-P): session tagging of NQ / ES 1h bars against BTC, CRYEQ's reproduction, a real-noise check of the day-cluster rule, and the CME BTC-equity reference for 2027

**Status.** Premise of IDEATION-21 2027-01-01a (research/ideation/2027-01-01a_candidates.md, eb92584), programme 6 (BTCEQ): section 6 items 6 (MEC-BTCEQ-USHRS, primary) and 18 (MEC-BTCEQ-CORR-L, later read), section 7 row 7 (D-BTCEQ-P). It is a descriptive exact check with no prior. **No session beta was computed on aligned BTC / NQ pairs.** The premise counted pairs and built null worlds from BTC's own returns shifted by whole days. Registration follows in its own commit, before any statistic of a BTCEQ target.

- Code: src/ai_trader/research/btceq/ (common, data, stats, premise, run, later), frozen at this commit. Tests: tests/test_btceq.py (9 offline tests, all pass).
- Outputs: data/research/btceq/premise{,_a,_b,_c,_d}.json. **21 of 21 checks pass** (`all_pass` true).
- Every job ran under the governor (light slot, `--mb 800`, 1 thread). Each part took seconds.
- Nothing was downloaded. Nothing was written to the lake. No config, crate, desk code, scripts/ops, frozen code, engine, gate, loop or process was touched. SPY / SPYUSDT was not read.

## a. Are the sessions tagged right?

| item | NQ_F | ES_F |
|---|---|---|
| raw 1h bars (partial bars after the fetch dropped) | 13,736 | 13,737 |
| removed by TFSESSX's QA (DISCX's frozen restatement, equal to tfsessx.data.futures_flags) | 1,294 | 1,295 |
| of which: 17:00 ET bars / off-grid bars / bars on excluded dates | 9 / 24 / 1,287 | 10 / 24 / 1,287 |
| excluded dates: roll-week bars / early-close bars / defect-date bars (17 defect bars) | 1,106 / 42 / 231 | 1,106 / 42 / 208 |
| kept bars on the UTC hour grid; kept 17:00 ET bars | all; 0 | all; 0 |
| NYSE trade days with all 6 cash bars (10:00-15:00 ET opens), EDT / EST | 358 / 182 (one EST day has 3) | same |
| non-NYSE trade dates with cash-hour bars (dropped: no cash session) | 2025-05-26, 2025-07-04 | same |

- **DST.** The ET hour of each kept bar is computed from the exchange time zone. Every regular NYSE day in both EDT (UTC-4) and EST (UTC-5) carries exactly six bars opening 10:00-15:00 ET (99.8 % of days). Cash hours therefore map to 14:00-19:00 UTC opens in EDT and 15:00-20:00 UTC in EST.
- **Bars.** yfinance futures bars sit on the UTC hour grid, so the 09:00 ET bar straddles the 09:30 open. It is an arm, not cash. The Globex-only set is 18:00-08:00 ET opens. The 18:00 reopen bar has no return, because the previous kept bar is 16:00. So a full day carries 14 Globex pairs and 6 cash pairs.
- **Overlap.** BTC (casclong/bn1h via vovrep.data.bn_bars: 52,488 bars, no filler removed, no refresh file) has a return at 100 % of NQ_F's return hours.
- **Usable panel (NQ_F x BTCUSDT).** A usable day is an NYSE trade date with at least 3 cash pairs and at least 3 Globex pairs, after the 30-day trailing sd warm-up. The ES and ETH arms have identical counts.

  | segment | days | first / last | cash pairs | Globex pairs | 09:00 / 16:00 bars |
  |---|---|---|---|---|---|
  | IS (llm_in_sample) | 422 | 2024-08-15 .. 2026-06-30 | 2,532 | 5,813 | 422 / 422 |
  | HO (clean_holdout) | 109 | 2026-07-01 .. 2026-12-22 | 651 | 1,520 | 109 / 108 |

  - The IS starts 2024-08-15, not 08-01, because of the 30-day sd warm-up.
  - Roll weeks remove about 13 % of trade days. This is TFSESSX's rule, kept unchanged.
- **The QQQ 1h arm is dropped (deviation from the spec's arm list).** QQQ's 1h bars open at :30 (09:30, 10:30 ... 15:30 ET), while BTC's 1h bars open on the hour. No BTC return exists over QQQ's intervals on disk.

## b. RB-1: CRYEQ's D on one era

cryeq.run._cells on cryeq.data.pairs('QQQ', 1.5), era E3, from frozen code: 32 stress days, D = **0.40625** ((14 - 1) / 32), lb90 0.241, ub90 0.5625. The shift-null q95 is **0.09375**, equal to CRYEQ's registered E3 threshold, and p_shift is 0.0018. CRYEQ's report prints D 0.406 and q95 0.094.

## c. PS-1(d): the day-cluster bootstrap rule on real noise, and power

- **Null worlds.**
  - For each shift of s whole days (IS 300 shifts between 14 and 709 days; HO 186 shifts between 14 and 199 days; circular inside the segment's span), BTC's own z series at t - s is the noise e*. This keeps BTC's real hour-of-day variance pattern, fat tails and volatility clustering, and makes e* independent of NQ at t.
  - y* = b0 x + e* for the real NQ_F z's x, with b0 in {0, 0.15, 0.30}.
  - A second family scales e* by sqrt((1 + x^2) / 2), so that noise rises with the NQ move. This is a heteroskedastic stress, because the shift removes any real link between the noise and x.
  - The bootstrap counts matrix is fixed per segment: 2,000 draws of trade days.
- **b0 cancels exactly.** OLS is linear, so b_cash - b_glob of (b0 x + e*) equals that of e*. The grid therefore collapses to one null per family. This is recorded as a fact, not as three nulls.

| | IS shifted | IS heteroskedastic | HO shifted | HO heteroskedastic |
|---|---|---|---|---|
| bare rule: pass (diff > 0 and lb90 > 0) | **0.070** | **0.070** | 0.059 | **0.081** |
| bare rule: contradiction (ub90 < 0) | 0.047 | 0.060 | **0.070** | **0.081** |
| coverage of the 90 % interval | 0.883 | 0.870 | 0.871 | 0.839 |
| t = diff / se: q05 / q95 | -1.57 / 1.85 | -1.66 / 1.90 | -1.79 / 1.68 | -1.88 / 1.79 |

- **The bare rule is liberal** (7-8 % against a nominal 5 %; intervals cover 84-88 %). By the rule fixed before the check (SIZE_TOL 0.06), design lines decide.
- **First fix, replaced before registration (disclosed).** The first version used absolute lines on diff (the max q95 / min q05 over both families). The heteroskedastic family inflates cash-hour noise, because cash x's are larger. That widened the absolute lines to ±0.12 (IS) and ±0.25 (HO) and cut IS power at a planted 0.10 to 0.21.
- **The registered lines are studentized.** t = diff / se, where se is the sd of the bootstrap differences, against the most conservative t quantiles over both families:

  | segment | t_pass (max q95) | t_contra (min q05) |
  |---|---|---|
  | IS | **1.903** | **-1.664** |
  | HO | **1.792** | **-1.878** |

  - Sizes after the fix are at most 0.054 in every family and segment (IS 0.037-0.050 pass, 0.043-0.047 contradiction; HO 0.038-0.054).
  - Only null-world statistics and planted-effect power were looked at when making this change. No real diff was computed.
- **Power** (registered rule; planted cash - Globex difference in standardised beta, b0 0.15):

  | planted difference | IS | HO |
  |---|---|---|
  | 0.05 | 0.56 | 0.17 |
  | 0.10 | 0.99 | **0.48** |
  | 0.15 | 1.00 | 0.78 |

  HO power at 0.10 is below 0.5, so IP-1 requires a later read: MEC-BTCEQ-USHRS-L on 2027-01-04 .. 06-30, read on or after 2027-07-12. It needs refreshed NQ_F 1h and bn1h files, which is a user decision.
- **Arms' lines** (same construction, 150 worlds; no verdict weight):

  | arm | IS t_pass / t_contra | HO t_pass / t_contra | bare size IS / HO |
  |---|---|---|---|
  | ES_F x BTC | 1.535 / -1.810 | 1.582 / -1.954 | 0.100 / 0.113 |
  | NQ_F x ETH | 1.721 / -1.692 | 1.813 / -2.236 | 0.073 / 0.107 |

## d. MEC-BTCEQ-CORR-L: the frozen reference and the Fisher-z calibration

Inputs: cotx/raw BTC_F and ES_F daily closes on common days, with log returns over each series' previous 60-return sd.

| year | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|
| n | 199 | 252 | 253 | 252 | 251 | 251 | 252 | 252 | 245 |
| corr | 0.070 | -0.166 | 0.330 | 0.229 | 0.554 | 0.170 | 0.330 | 0.425 | 0.529 |
| stationary-bootstrap SE / Fisher SE (block 5) | 1.31 | **1.76** | 1.64 | 0.91 | 1.03 | 0.92 | 1.46 | 1.06 | 1.07 |

- **Reference.** The mean of the 2019-2022 yearly correlations is **0.2367**, frozen at registration.
  - 2019 is negative in BTC-USD as well (-0.172 vs ES; BTC_F vs BTC-USD correlates 0.83-0.92 every year). So it is not a roll artefact of the continuous BTC_F series.
  - The 2023-2026 values were seen before this premise, through CLUSX's printed trend. The idea is priced post hoc (0.03).
- **The bare Fisher-z interval is miscalibrated.** On real daily pairs the bootstrap SE of atanh r is up to 1.76 times Fisher's 1 / sqrt(n - 3). The registered interval multiplies Fisher's SE by **1.763**, the largest ratio over 2018-2026.
- **Power** (n 250, calibrated): 0.25 / 0.44 / 0.65 / 0.83 if the 2027 correlation is 0.34 / 0.39 / 0.44 / 0.49.
- **Data.** cotx/raw ends 2026-12-22. The read needs the cotx refresh through 2027 (a user-approved download; nothing was downloaded today).

## e. Pins, family, checks

- **Family.** DESKAUD (CRYEQ's registry label) maps to **FORECAST** by ledger.family_of on origin's trials.yaml. n_trials is FORECAST 1,708 and PROGRAM 14,054 at the premise.
- **Ids.** All four ids are new on origin (D-BTCEQ-P, MEC-BTCEQ-USHRS, MEC-BTCEQ-CORR-L, MEC-BTCEQ-USHRS-L).
- **Code pins** (sha256[:16] of LF bytes): common 776195f38bec2581, data 232ee07a94667b12, stats 4e87131896c8a9f1, run 19ba6117b257df3c, later 331b70857d144122. The later reads refuse when a pin changes.
- **Data hashes:** NQ_F_1h 0d36740d8a479e1b, ES_F_1h 807b3dfea2d9be76, manifest 012ab6889db276a0, bn1h BTCUSDT 7d9158fd8af0342b, bn1h ETHUSDT b3323e06eee38134, cotx BTC_F e0276e143b7920ed, ES_F dca6539f292196bc, BTC-USD fd6eaaa5d6e285b5.

## Deviations and notes

- **Launch window.** Launched 2027-01-01 about 22:30 UTC, inside the BiG360 nightly window (about 21:00 .. 01:30 UTC) that IDEATION-21 asks programmes to avoid. The desk launched it. Every job was light (--mb 800, seconds each).
- **QQQ arm.** Dropped: the bars are misaligned by 30 minutes (see a).
- **Absolute lines.** The absolute-diff lines were replaced by studentized lines before registration (see c).
- **b0 grid.** It is not three nulls (exact cancellation).
- **The null's limit.** The shift makes BTC's noise independent of NQ. The heteroskedastic family is a stress stand-in for a real noise-x link, not a measurement of one.
