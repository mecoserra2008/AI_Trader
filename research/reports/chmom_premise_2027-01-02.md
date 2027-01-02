# CHMOM premise: D-CHMOM-P and D-CHCARD-CENSUS (2027-01-02)

IDEATION-24 (research/ideation/2027-01-02c_candidates.md, commit 53d0c0d), programme 2 CHMOM: is a momentum-only (M_*) open-trade
verdict non-inferior to the current challenge card for spec A's open trades (OSA-CHMOM-NI), do the M_* flags carry information about
the next 72 h (MEC-CHMOM-R72), and does the M_*-only advisory action pay (OVL-CHMOM-ACT)? This premise was committed alone, before
the registration and before any CHMOM statistic. It computes no R72 contrast of the real flags. Charter v4.

Code: src/ai_trader/research/chmom/ (common, panel, premise, run, later; run and later frozen here), tests/test_chmom.py (8 offline
tests). Output: data/research/chmom/ (premise.json, premise_a.json, premise_b.json, premise_nulls.json). **15 / 15 checks.**

## 1. Reproductions (RB-1)

- **Stored challenge rows (1,456 rows, 115 card runs, 35 positions).** The desk's own challenge.spec_a (the lake's Bybit 4h bars as of
  each run, REST disabled), momentum_block, _stop_sig (row price and stop) and score_points rebuild M_level, M_slope and M_stop on
  **1,456 / 1,456 rows each** (all sources 'lake'). verdict_of on the stored points reproduces every stored verdict and the pilot's
  cross-tab exactly: full card intact 475 / at risk 728 / warning 253; M_*-only 1,234 / 172 / 50; CORE 1,081 / 297 / 78.
- **EDGE20's stream** (20 Binance universe-L symbols, k 4.0): closed trades 560 / 469 / 790 / 131 (E1 / E2 / E3 / HO), 6 open, exact.
- **OIEXH's open-state panel** from its frozen code: states, trades, finite R72 and every OI class per era equal OIEXH's premise
  (40,282 / 33,692 / 49,130 / 13,050 states). chmom.common.outcomes' R72 equals oiexh.common.r72 on every state; DRVEXT's panel lines up
  with the non-BTC states in the same order.
- **Vectorised points and verdicts** equal challenge.score_points / verdict_of on 3,000 / 3,000 random panel states (M points, the
  M_*-only verdict, the verdict over every replayable point).

## 2. D-CHCARD-CENSUS: what a version change would print on the desk's stored book (counts only)

| version | intact | at risk | warning | actions |
|---|---|---|---|---|
| v1 full (stored) | 475 | 728 | 253 | no add 632, hold 475, tighten / scale out 134, no add + tighten 96, scale out 119 |
| CORE (M + funding + OI) | 1,081 | 297 | 78 | hold 1,081, no add + tighten 153, no add 144, scale out 77 |
| M_* only | 1,234 | 172 | 50 | hold 1,234, no add 86, no add + tighten 86, scale out 50 |
| M_* + flow | 958 | 385 | 113 | hold 958, no add 262, no add + tighten 123, scale out 91, tighten / scale out 22 |

759 of the 981 rows the full card flags carry no momentum point. The points behind the full card's flagged rows are L_zone 540,
L_driver 387, P_oi 386, M_level 331, F_liq 308, F_imb 289, F_cvd 237, M_slope 220, P_funding 197, F_large 186, M_stop 14. Card runs are
4 h apart (median).

## 3. The history panel (counts only)

States are OIEXH's: every 4h close of an open spec A position at least 24 h old and before its own exit. F_M is the M_*-only verdict
(M_level, M_slope, M_stop) and F_v1 the verdict over every bar-replayable point (the M points plus P_funding from FCROWD's replica,
P_oi from OIEXH's and L_driver from DRVEXT's level test or BTC fading). L_zone is not rebuilt, because D-LZONE-P has not run. Flow and
news points are forward only, so they are left out of both flags. F_M's on-states are a subset of F_v1's.

| era | states | F_M on / off | F_v1 on / off | P(stop within 72 h), all states |
|---|---|---|---|---|
| E1 2021-22 (arm) | 40,282 | 4,204 / 36,078 | 11,554 / 28,728 | 0.089 |
| E2 2023-24H1 | 33,692 | 3,746 / 29,946 | 11,435 / 22,257 | 0.098 |
| E3 2024H2-26H1 | 49,130 | 6,220 / 42,910 | 17,088 / 32,042 | 0.118 |
| HO 2026-07 .. 12-27 | 13,050 (12,947 finite R72) | 1,346 / 11,601 | 3,877 / 9,070 | 0.063 |

F_M is on in 9-14 % of states, and F_v1 in 26-43 %. Both fire at least once on 99.4-100 % of eventual winners. F_M fires on 70-78 % of
losers and F_v1 on 79-85 %. P_oi is scored on 64 % of E1 states (OI coverage) and L_driver on 93 % (BTC's own trades are not scored).

## 4. The measurement trap, simulated first (random-walk stop-geometry worlds)

R72 is in units of initial risk and is floored at the stop, so the ideation asked for every line to be centred on no-information
worlds that keep each state's real stop distance, side and unit. Each world draws, for every trade, a contiguous block of the same
symbol's real 1h bars starting at least 90 days away. The block is de-meaned (no drift), its sign is flipped with probability 1/2, and
it is scaled to the trade's own 1h volatility. Every state keeps its real ln(stop / P_t). There are 120 worlds; every state has a
finite value, and the RW stop rate is 0.116 against 0.099 in the real data.

- **The mechanical P(stop) gap is reproduced under no information.** F_M-on states are stopped within 72 h in 0.27-0.30 of RW cases,
  against 0.10 off (E1-E3; HO 0.23 / 0.07). This is the seen P(stop) face of H-CH3D-2 (0.31 vs 0.09-0.12), so a P(stop) gap by itself
  says nothing about direction.
- **The mechanical mean gap is small and negative, not positive.** The median RW D_M is -0.015 / -0.011 / -0.019 / -0.023 R72
  (E1 / E2 / E3 / HO), which is t -0.41 / -0.24 / -0.62 / -0.29. Flagged states look slightly *worse* with no information, the opposite
  sign from the ideation's worry. The registered lines add this centre, so they are wider on the pass side.
- The fixed-horizon arm (the stop ignored) has an RW centre of t +0.13 / -0.01 / -0.03 / -0.11.

## 5. Null families and lines (PS-1(d))

There are four families per era. (A) Placebo worlds: every side-free feature series (spec A signal, funding percentile, 24 h OI
change, BTC's gap series and signal) shifted by the same whole number of days (>= 90), with side, beta sign, stop distance and R72
kept real; class sums are centred and resampled as whole 30-day blocks (40 shifts x 250), both signs. (B) Circular re-pairing of R72
against both real flags (B 30 / 90), both signs. (C) Raw placebo worlds (200 shifts), both signed and one-sided. (D) The RW worlds,
one-sided. lo = min(smallest q05, centre_RW + smallest (q05 - median)), and hi likewise.

| era | MEC-CHMOM-R72 lo / hi | NI lo_pivot / hi | fixed-horizon lo / hi | bare normal t false pass / contra (raw placebo) |
|---|---|---|---|---|
| E1 (arm) | -2.490 / +1.783 | -2.101 / +1.808 | -1.876 / +1.768 | 0.055 / 0.045 |
| E2 | -2.153 / +2.206 | -1.919 / +1.919 | -2.018 / +2.192 | 0.045 / 0.125 |
| E3 | -2.495 / +1.852 | -1.838 / +1.934 | -1.941 / +1.861 | 0.095 / 0.070 |
| HO | -3.387 / +3.068 | -2.535 / +2.535 | -2.719 / +2.452 | 0.200 / 0.125 |

In design, every family's false pass and contradiction rates are <= 0.05 against these lines. A bare normal t would falsely pass up to
20 % of raw placebo worlds in HO.

**Non-inferiority.** Delta = D_M - D_v1 on the same states, with se from the paired influence. The rule is U = Delta - se x lo_pivot
< +0.05 R72 (NI margin; TW-1: half the smallest effect the desk called material).
- **Planted worlds (on the RW family).** When only the M_* flag carries -0.20 R72, NI passes in 100 / 99 / 100 % (E1 / E2 / E3; HO
  83 %). When the crowd and level points jointly carry -0.20 on F_v1-only states, it passes in **0 %** in every era (it must fail).
- **Power at no effect.** With no information (RW, Delta at its mechanical centre of about -0.01), NI passes in 53 / 34 / 73 % (HO
  13 %): joint IS 0.25, or 0.13 after DCHK22's haircut.

**IP-1 power, MEC-CHMOM-R72** (the smallest over families): at D_M = -0.10 / -0.20 / -0.30 R72 it is E2 0.06 / 0.19 / 0.40, E3 0.14 /
0.41 / 0.70 and HO 0.03 / 0.09 / 0.18. Joint IS is 0.08 at -0.20 (0.04 after the haircut) and 0.28 at -0.30. **HO power 0.09 < 0.5, so
MEC-CHMOM-R72-L** is registered (chmom.later frozen here: EDGE20's frozen 2027 Bybit stream, states 2027-01-04 .. 07-01, HO lines
-3.387 / +3.068, read on or after 2027-09-14).

**OVL-CHMOM-ACT (OIEXH's overlay construction).** EDGE20's real-noise worlds are regenerated with EDGE20's seeds, and their thresholds
come back exactly in every era. Placebo fires come from shifted spec A signals. Lines are -3.57 / +3.76 (E1), -5.37 / +5.36 (E2), -4.33 /
+4.31 (E3) and -4.60 / +4.50 (HO). The first M_*-only warning fires on 335 / 290 / 502 / 78 closed trades (60-64 %) and on 86-92 % of
winners. **Power is 0.00 at +0.05 / +0.10 / +0.25 R per trade**: the widened lines make this overlay untestable at any plausible
effect, and the read is reported as such.

## 6. What the premise says before any statistic

- The version change would turn most of today's 'at risk' rows back to 'intact' (census).
- The mean R72 contrast is not mechanically biased toward flagged states. P(stop) is, heavily (0.27-0.30 vs 0.10 with no information),
  so P(stop) by version is a companion only.
- NI is well identified against its planted alternatives (100 % vs 0 %), but under no information its power is only 0.25 jointly.
- MEC-CHMOM-R72 is underpowered in IS (joint 0.08 at -0.20 R72) and HO. OVL-CHMOM-ACT has no power.
