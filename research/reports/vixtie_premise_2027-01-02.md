# VIXTIE premise (D-VIXTIE-P): the clocks and VIX states build, BTCNQ2 and BTCEQ reproduce, and a vol-standardised beta split is not a test of a stronger tie, so the registered statistic moves to raw-return slopes

IDEATION-23 2027-01-02b (47a6c07), programme 1, exact check D-VIXTIE-P (section 7 row 1). Code `src/ai_trader/research/vixtie/` (common, data, stats, premise, run, later; run and later frozen with this commit), outputs `data/research/vixtie/premise*.json`, tests `tests/test_vixtie.py` (8, offline). Every job ran under the governor (light slot, `--mb 600`, 1 thread). Nothing downloaded; SPY / SPYUSDT never read; no lake, config, crate, desk code, scripts/ops, frozen code, engine, gate, loop or process touched. **No real state-split beta of ETH, the basket or BTC 1h, and no real comparison of VIX-state and NQ-variance forecasts, was computed.** The worlds use the real NQ returns, the real VIX state and the crypto series' own returns shifted in time or sign-flipped, as BTCNQ2's premise did.

## a. Clocks and coverage

- **Clock.** cotx NQ_F's daily close is matched by the NQ_F 1h bar ending 16:00 ET (median absolute log gap 1.7 bp; 58 % of days within 2 bp) rather than 15:00 ET (16 bp) or 17:00 ET (8 bp). The crypto leg is therefore the close of the bn1h bar opening 15:00 ET (ending 16:00 ET) on each NQ trade date.
- **bn1h.** ETH, SOL, XRP, DOGE, ADA, BNB and BTC all cover 2021-01-01 .. 2026-12-27 with 2,187 clock bars each and no filler bars removed. The panel has 1,502 NQ trade dates (2021-01-04 .. 2026-12-21; none lacks an ETH clock bar), 48 NQ roll rows dropped, 1,396 finite z pairs; the basket is finite on 100 % of ETH days.
- **VIX is on disk** (IDX_VIX_1d 1990-01-02 .. 2026-12-22; VIX3M from 2006-07, VIX9D from 2011-01, VVIX from 2007-01). No data gap.
- **Point-in-time state (amendment).** VIX closes at 16:15 ET, fifteen minutes after the 16:00 ET close that opens each daily return window, so the ideation's 'prior day's close' is not known when the window opens. The registered daily state uses the last VIX close dated before the window's opening day (at least about 24 h old); the prior-day close (BTCNQ2's convention) is an arm. The two differ on 17.0 % of days. Hourly: the previous day's 16:15 ET close precedes the 18:00 ET Globex start, so the prior-day state is point in time there.
- **Days by state** (registered, trailing 252 VIX closes; top / mid / bottom, NQ days with a finite ETH z): E1 2021-22 165 / 96 / 168; E2 2023-24H1 19 / 59 / 285; E3 2024H2-26H1 224 / 166 / 97; HO 39 / 28 / 50 (the ideation's raw pilot: 175 / 109 / 219, 20 / 61 / 293, 234 / 171 / 96, 41 / 30 / 51; the gap is the z warm-up after bn1h's 2021-01-01 start). With the 60-row z and the roll QA the verdict cells are E1 156 / 155, E3 210 / 92, HO 38 / 46. The 756-day arm gives E1 148 / 29, E2 1 / 325, E3 152 / 89, HO 43 / 27: it does not rescue E2. VIX / VIX3M > 1 on 16 / 0 / 47 / 10 days.
- **1h.** BTCEQ's QA'd panel: IS 9,189 hours on 422 days (cash hi / lo 1,128 / 474, Globex 2,614 / 1,068), HO 2,388 hours (cash 210 / 294, Globex 490 / 680).
- **TRIG.** btcnq2.data.daily(BTC_F, NQ_F) with the roll QA: 78 monthly origins 2020-01 .. 2026-05 in IS, 5 in HO (2026-07 .. 11).

## b. RB-1 (frozen code against stored numbers)

| quantity | reproduced | stored |
|---|---|---|
| BTCNQ2 IS b_tail / b_body | 0.234290 / 0.310879 | equal |
| BTCNQ2 VIX arm, all-day beta top / bottom tercile (seen) | 0.354507 / 0.222080 (632 / 649 days) | equal |
| BTCEQ IS b_cash | 0.537933 (422 days) | equal |

## c. MEC-VIXTIE-ALT: the z-beta split fails its own constant-beta requirement (fixed before registration)

The ideation required that a constant-beta world with the real heavy tails give a zero state contrast. On the z-slope statistic it does not. With a constant beta in raw returns and both real vol paths (the 'raw' family), the pooled E1 + E3 t of the z-slope contrast has median +0.52 / +1.05 / +1.48 at raw-equivalent betas 0.15 / 0.30 / 0.45, mostly from E1. The reason is mechanical: z_crypto / z_NQ = beta_raw x s_NQ / s_crypto, and NQ's trailing vol rises relative to crypto's when VIX is high, so a constant dollar tie shows up as a higher vol-standardised tie in the top tercile. BTCNQ2's studentized shift-null lines (the ideation's rule) falsely pass up to 41 % of these worlds, and a normal t > 1.645 up to 44 %. The most conservative z lines are IS 3.21 / -2.37, where the z contrast has power 0.03-0.04 at a planted 0.10 and 0.07-0.14 at 0.15. It is a Forbes-Rigobon problem through the standardisation, and it means **BTCNQ2's VIX arm (0.355 vs 0.222) is in part this artefact.**

**Fix (registered).** The statistic is the OLS slope of the crypto **log return** on the NQ_F log return (hedge-ratio units) within top- and bottom-tercile days, with HC1 SEs, inverse-variance pooled over E1 and E3. The sample is the same days as the z version. A constant raw beta gives exactly zero. The null families are: the crypto return shifted by whole weeks; the same with noise scaled by sqrt((1 + z_NQ^2) / 2); the same-day sign flip; and era-varying constant betas. Each family runs at b0 0 / 0.15 / 0.30 / 0.45 (in z-equivalents x med s_ETH / med s_NQ = 3.78) with 282 worlds. The lines are the most conservative across families:

| line | pass | contra |
|---|---|---|
| IS pooled t (E1 + E3) | 2.110 | -2.123 |
| E1 / E3 floor (max q05) | -1.546 / -1.739 | |
| HO t | 2.097 | -1.946 |
| one-year window 2025-07 .. 2026-06 (the later read) | 2.669 | -2.434 |

The maximum size of the registered rule is 0.053 across all families and segments. Shift-only lines size up to 0.128, as does t > 1.645. The sensitivity family with a constant **z**-beta (dollar beta moving with the daily vol ratio; not a null for a dollar-tie claim) gives a raw t median of -0.52 / -0.99 / -1.43 and never passes. The two readings pull in opposite directions, which is why the statistic has to be fixed before the data are read. Arms keep their own lines: z-slope (above), 756-day terciles (1.897 / -1.973), ES for NQ (2.021 / -1.640) and the prior-day state (2.033 / -2.192).

**Second fix (Simpson).** If 'pooled over E1 and E3' is read as a single regression per state, it is biased when eras differ in beta level and in state mix (E1 is balanced, E3 is 210 / 92). With constant betas 0.15 / 0.45 it falsely passes 14.9 % at t > 1.645, and with 0.45 / 0.15 it falsely contradicts 12.4 %. The inverse-variance pool of within-era contrasts has the same null distribution in both cases. The naive regression is an arm.

**Forbes-Rigobon companion.** Under a constant raw beta (sign-flip worlds), the state correlation gap has median +0.13 while the slope gap is 0.00.

**Power (joint rule: pooled t, both era floors, basket sign; ETH and basket worlds share draws).** IS 0.09 / 0.18-0.27 / 0.30-0.50 at planted z-equivalent gaps 0.05 / 0.10 / 0.15. HO alone 0.05-0.07 / 0.09-0.12 / 0.17-0.18. One-year window 0.04-0.06 at 0.10. The ideation's 0.40 with DCHK22's 0.5 haircut is 0.20, which agrees with the simulated 0.18-0.27. **IP-1:** HO power < 0.5, so MEC-VIXTIE-ALT-L reads calendar 2027. Its own power is low (about 0.05 at 0.10 and 0.06-0.11 at 0.15), and that is disclosed.

## d. MEC-VIXTIE-BTC1H

The same fix applies: the registered statistic is raw 1h log-return slopes (BTCUSDT on NQ_F), split within cash and within Globex hours and pooled inverse-variance. BTCEQ's frozen z is an arm. The families are BTC's raw returns shifted by whole weeks, the heteroskedastic variant and the same-hour sign flip (126 worlds; the raw world has no 1h counterpart, so the z arm's lines lack the vol-ratio family, which is disclosed). Lines: IS 1.855 / -1.789, session floors cash -1.775 / Globex -1.521, HO 1.897 / -1.792. Size ≤ 0.056; shift-only lines 0.095; t > 1.645 0.079. The z arm's lines are 1.641 / -1.878. Power IS 0.10-0.22 / 0.22-0.56 / 0.41-0.84 at planted gaps 0.05 / 0.10 / 0.15 (z-equivalent; k = 1.91). HO 0.10-0.18 / 0.18-0.48 / 0.37-0.76. **IP-1:** HO power at 0.10 is below 0.5, so MEC-VIXTIE-BTC1H-L reads 2027-01-04 .. 06-30.

## e. OSA-VIXTIE-TRIG: the ideation's DM line is miscalibrated (fixed before registration)

- **Target (amendment, same reason as c).** The forward 20-row beta in raw returns (BTC_F on NQ_F, the roll QA kept). The z-target is an arm.
- **The ideation's line fails.** The ideation calibrated DM with only the VIX feature shifted by at least a year while the real NQ-variance forecast was kept. That is not an equal-accuracy null: when NQ variance is informative, a no-signal VIX sets a negative bar. On 150 planted worlds where NQ's trailing variance drives BTC's beta (A can only be worse), the ideation's rule falsely passes **29 %**.
- **Fix (registered).** The lines come from equal-accuracy worlds: both features circularly shifted by at least 252 rows, independently or by a common shift, on the real target (300 worlds each). IS 1.490 / -1.376, HO 3.493 / -3.177. Size ≤ 0.050, and 0 % false passes on the variance-driven worlds.
- **Power.** On worlds where the VIX state drives the beta (BTCNQ2's printed gap 0.133 as the planted effect), power is **0.04**: 78 monthly origins of 20-row betas cannot separate the two forecasters. The id is registered as priced, and its power is disclosed.
- **No later read.** The HO has 5 origins, and a 2027 read would have 11 with power at the size, so it could not inform.

## f. Pins and checks

- **All checks pass** (clock, basket coverage, state cells ≥ 30, VIX coverage, 1h cells ≥ 300, ≥ 60 TRIG origins, RB-1, sizes ≤ 0.06, the TRIG false-pass check).
- **Family.** DESKAUD -> FORECAST (ledger.family_of on origin's trials.yaml); n_trials FORECAST 1,743, PROGRAM 14,093. The ids are new on origin.
- **Code pins** (sha256[:16] of LF bytes): common 8ead918f635e6597, data 6a000dd5527e5460, stats 6232e6638227ee22, run ac07590701373260, later 7d26cdd6ad73efd3.
- **Data hashes:** cotx NQ_F 0b118f5d8cc46be4, BTC_F e0276e143b7920ed, ES_F dca6539f292196bc; IDX_VIX_1d 5e0f145cf2cf3fbd; VIX3M 329b02105fe531b1; VIX9D 7f72f8e41fcd3dc7; VVIX 1c70c6c006585d4c; NQ_F_1h 0d36740d8a479e1b; bn1h ETH b3323e06eee38134, BTC 7d9158fd8af0342b.

**Seen, disclosed:** BTCNQ2's VIX arm (BTC_F z-beta top vs bottom tercile) was printed before this round. The ETH / basket and hourly splits have never been computed, on any statistic.
