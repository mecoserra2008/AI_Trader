# D-CONVX-P: CONVX premise (RB-1 reproductions, straddle census, PS-1(d) null simulations, the fix before registration, IP-1 power)

IDEATION-26 2027-01-02e (6f68ac1), programme 4 CONVX; charter v4. Descriptive, committed alone, before registration and before any
CONVX statistic: no break-even, no fit coefficient and no Delta of the real data was printed or stored. Only counts, centred null
distributions, rates in planted worlds and the convexity lines of timing-free worlds left the premise. Code:
`src/ai_trader/research/convx/` (common, premise, run, later; run and later frozen here); tests `tests/test_convx.py` (10, offline).
Outputs: `data/research/convx/` (premise.json and parts, weeks.npz; 0.2 MB). Every job ran under the governor (light slot, 1 thread,
peak 529 MB). The option history (`data/research/options*`) was read one month file at a time and never written.

**13 / 13 checks pass** (after the fix in section 4).

## 1. RB-1 reproductions (all exact)

| check | result |
|---|---|
| input hashes | betatr/series.npz 61d5d2c7d9734951, core_basket.npz 0a084aefc2d15319, sideh/trades.npz 467bdeec6b2ace62 (the ideation's) |
| EDGE20's closed trades per era | 560 / 469 / 790 / 131 (E1 / E2 / E3 / HO), as printed |
| BETATR's core series, rebuilt by its frozen `common.trade_daily` | BTC rows (102 trades) and ETH rows (106) equal series.npz's D rows bit for bit (float32); the basket core (110 trades, rebalancing charged) equals `core_basket` exactly |
| OPTREL's w1 on 20 random days (seed 20270127) from the month files | the hour-07 snapshot by `optw2.surface.snapshot`, the D+1 smile by `optw2.surface.fit_expiry` (warm start = the expiry's previous stored svi fit), w1 by `o6fomc.build.atm_w` at D 08:00: max abs log difference **0.0** on 20 / 20 |
| the 08:00 re-marking | each closed trade's increments on the 08:00-anchored grid sum to its net_r (max error 1.8e-15 R) |

## 2. Construction (fixed before any statistic; common.py docstring)

- **Weeks** W = [F 08:00, F + 7 d 08:00) UTC for every Friday F (Deribit's weekly expiry). E1 2021-01-08 .. 2022-12-30, E2 2023 .. 2024-06,
  E3 2024-07 .. 2026-06-26, HO F 2026-07-03 .. 2026-11-27 (the last straddle settles 2026-12-04, where the BTC marks on disk end).
- **Trend leg**: BETATR's BTC spec A rows, re-marked by BETATR's frozen `trade_daily` on a day grid shifted by 8 hours, so each day
  boundary falls at 08:00 (same 1h closes, entry cost and final increment), summed over W. The spec's "daily P&L summed over W" with
  00:00 days would misalign the week with the straddle by 8 hours; the 00:00 Friday-Thursday sum is an arm.
- **Move**: x = ln(C(F+7 08:00) / C(F 08:00)) / (sigma_1h x sqrt(168)); C = the stream's own BTCUSDT 1h close known at the instant;
  sigma_1h = the house robust_bc sigma (`tfrisk.dchecks.robust_bc`) forecast at the close of the F 07:00 bar.
- **Straddle**: expiry F + 7; strike = the one nearest the Deribit index S0 among strikes whose call and put both traded in the hour-07
  snapshot (so every mark is under an hour old); premium = last_mark x last_index per leg (USD); **Deribit fees in the primary** (taker
  0.03 % of the index per leg capped at 12.5 % of the leg premium, delivery 0.015 % capped at 12.5 % of the ITM payoff), because the
  trend leg is net of its own fees and slippage (like for like); payoff |S_T - K|; S_T = Deribit's delivery price (from 2024-11-21),
  else the median index of the expiry day's 07:30-08:00 rows, else the perp close. P_s = net USD P&L per unit of premium. Usable iff
  |K / S0 - 1| <= 1 %. Arms: marks only (the spec's literal premium), marks plus OPTMS's real 7-day ATM half-spread (2.3 % of premium
  BTC, 1.7 % ETH; D-TCAL-3 pending).
- **Fits and statistic**: P_t = a + b x^2 + d x, P_s = a + b x^2 (OLS); BE = sqrt(-a / b) in weekly sigma; conventions: 0 when a >= 0,
  the cap 6 when b <= 0 and a < 0. Delta = BE_s - BE_t.

## 3. Counts (D-CONVX-P)

| cell | Fridays | 7-day expiry in the hour-07 snapshot | usable (ATM within 1 %) | mark age median / p90 (min) | S_T source deliv / index | trend in-position share | flat weeks |
|---|---|---|---|---|---|---|---|
| E1 | 104 | 100 | 67 | 10 / 40 | 0 / 100 | 0.68 | 16 |
| E2 | 78 | 78 | 73 | 12 / 37 | 0 / 78 | 0.74 | 2 |
| E3 | 104 | 104 | 89 | 15 / 42 | 85 / 19 | 0.65 | 16 |
| IS | 286 | 282 | **229** | 12 / 40 | 85 / 197 | 0.68 | 34 |
| HO | 22 | 22 | **13** | 11 / 35 | 22 / 0 | 0.65 | 3 |

- E1 loses a third of its weeks to the 1 % rule: 2021's strike grid was coarse at BTC 30-65k and the nearest strike with both legs
  traded in the hour was often further away. The ideation's "about 270 IS weeks" becomes 229.
- Arms: 14-day straddles (every other Friday) IS 78 usable (E1 17, E2 22, E3 39), HO 3; ETH 7-day (from 2024-11-29) IS 57 (E3 only), HO 8.
- Option scan: BTC 84 month files, 5.43 M rows; ETH 26 files, 1.50 M rows; one file in memory at a time.

## 4. PS-1(d): null simulations on the real design, and the fix before registration

Families per cell, as the ideation named them: (i) shifted-move worlds (both legs paired with x from a week >= 26 weeks away), (ii) the
8-week block bootstrap of the paired weeks (centred at the real Delta: the pivot), (iii) planted equal-cost worlds (8-week blocks of
(x, P_s, trend residual); P_t* = b_t (x*^2 - BE_s^2) + d_t x* + e_t*, so the trend leg is a straddle priced at the option market's
break-even; not recentred, truth Delta = 0), plus (iv) the task's random-entry trend legs (each BTC trade re-entered at a random hour
of its era with a random side, held for its real number of hours, net of its round-trip cost in R).

**Finding (miscalibration).** Families (i) and (iv) destroy the trend leg's timing convexity, so b_t <= 0 in many worlds and BE_t hits
its cap: their centred Delta distributions have lower tails at -4.1 .. -5.9 in every cell (pooled IS q05: shift -4.40, random entry
-5.31), and (iv)'s q95 (+0.69) was the widest upper line. With the ideation's widest-over-all-families rule the contradiction clause
**could never fire** (contradiction rate 0 in worlds planted at Delta = -0.3) and support had power 0.009 at Delta = +0.3. Neither
family produces a Delta = 0 world; they answer a different question (does the trend leg carry convexity at all?).

**Fix (applied before registration).** Delta's lines are the widest q95 / q05 over the two families that generate Delta around its
truth, the bootstrap pivot and the planted equal-cost worlds. Families (i) and (iv) become a **convexity precondition**: support also
needs the trend leg's x^2 coefficient b_t above b_line = the widest q95 of b_t in shifted-move and random-entry worlds (BE_t is a price
of convexity only if the leg carries convexity). Registered lines (BTC 7-day):

| cell | lo | hi | b_line | boot q05 / q95 | plant q05 / q95 | shift q05 / q95 (first run) | random entry q05 / q95 (first run) |
|---|---|---|---|---|---|---|---|
| IS | **-0.359** | **+0.333** | **0.139** | -0.359 / +0.333 | -0.347 / +0.261 | -4.40 / 0.00 | -5.31 / +0.69 |
| E1 | -1.755 | +0.773 | 0.317 | -0.969 / +0.773 | -1.755 / +0.405 | -4.05 / 0.00 | -5.51 / +0.49 |
| E2 | -0.823 | +0.779 | 0.248 | -0.541 / +0.779 | -0.823 / +0.411 | 0.00 / +0.51 | -5.52 / +0.48 |
| E3 | -0.628 | +0.373 | 0.186 | -0.618 / +0.373 | -0.628 / +0.326 | -4.31 / +0.59 | -5.30 / +0.70 |
| HO | -4.844 | +0.962 | 0.528 | -0.532 / +0.804 | -4.844 / +0.962 | -0.31 / +0.91 | -5.88 / +0.12 |

Rates of the registered rule in era-stratified planted worlds (each era's weeks resampled in 8-week blocks with the era's own plant;
2,000 worlds per value):

| planted Delta | support | contradict | pooled clause | 2-of-3 era clause | convexity clause | HO clause | HO contradict |
|---|---|---|---|---|---|---|---|
| 0 | **0.0005** | **0.030** | 0.040 | 0.0005 | 0.99 | 0.041 | 0.042 |
| +0.3 | 0.047 | 0.001 | 0.527 | 0.049 | 1.00 | 0.197 | 0.006 |
| +0.5 | 0.247 | 0 | 0.873 | 0.250 | 1.00 | 0.334 | 0 |
| +0.8 | 0.677 | 0 | 0.989 | 0.679 | 1.00 | 0.437 | 0 |
| +1.0 | 0.814 | 0 | 0.998 | 0.815 | 1.00 | 0.575 | 0 |
| -0.3 | 0 | 0.322 | 0 | 0 | 0.99 | 0.005 | 0.095 |
| -0.5 | 0 | 0.727 | 0 | 0 | 1.00 | 0 | 0.097 |
| -1.0 | 0 | 1.000 | 0 | 0 | 0.99 | 0 | 0.102 |

- **Naive rules fail (PS-1(d))**: a bare Delta > 0 falsely supports in 59 % of equal-cost worlds; a line from the shifted-move family
  alone also 59 %; the bootstrap line alone 3.8 % (pooled clause only).
- The convexity clause passes in 99 % of planted worlds (they carry the real leg's b by construction); it binds only when the real
  leg's convexity is indistinguishable from a random-entry leg's.
- HO's planted family is unstable on 13 weeks (q05 -4.84), so HO contradiction is nearly unreachable (0.10 at -1.0).

## 5. IP-1 power (DCHK22's 0.5 haircut applied)

- IS support: **0.023 at Delta = 0.3 sigma** (the ideation's stated case; the pooled clause alone has 0.53, close to the ideation's
  "about 0.5", but the 2-of-3 era clause with era lines of 0.37-0.78 cuts it to 0.047), 0.12 at 0.5, 0.34 at 0.8, **0.41 at 1.0**.
  Contradiction: 0.16 at -0.3, 0.36 at -0.5, 0.50 at -1.0. The ideation's 0.25 was optimistic by a factor of ten at its own effect size.
- HO clause: 0.10 at 0.3 (x0.5), 0.29 at 1.0: **below 0.5, so IP-1 asks for a later read**.
- Later-read proxy (51-week windows resampled from E3's weeks, plant-family line only, so optimistic): power 0.26 at 0.3, 0.45 at 0.5
  (25-week windows: 0.21 / 0.35). **MEC-CONVX-COST-L** reads calendar 2027 (Fridays 2027-01-08 .. 12-24) on or after 2028-01-10 with the
  fixed rule (`convx.later`, frozen here): Bybit BTCUSDT spec A (sideh.later's walk) and BTC option month files for 2027, which do not
  exist (the month files end 2026-11; ideation gap 5). **Data-failed unless refreshed (user).** Its precondition uses the shifted-move
  family only (random-entry legs are not built for 2027).

## 6. What is not registered

- **OVL-CONVX-PAIR** (trend plus a short straddle, overlay 0.03) is **not registered**. The ideation's launch row registers only
  MEC-CONVX-COST now and starts the pair after D-TCAL-3 (~2027-01-25); the pair's costs and its cost break-even, which its premise must
  state, use D-TCAL-3's half-spread design, which does not exist yet. When it is registered after D-TCAL-3, MEC-CONVX-COST's result will
  have been seen and must be disclosed as seen in its registration.
- No other sibling id exists in the programme (2 ids + D-CONVX-P).

## 7. Caveats

- S_T before 2024-11-21 is the 07:30-08:00 index median from the month files, not Deribit's delivery price (197 of 229 IS weeks).
- The straddle is bought at marks plus fees; Deribit's real ATM half-spread (OPTMS: 2.3 % of premium) is an arm only (D-TCAL-3 pending).
- BE is a ratio of fitted coefficients and capped at 6; its sampling noise is what the bootstrap and planted families measure.
- The trend leg has 102 BTC trades in 2021-2026; its weekly P&L is lumpy, and 34 of 286 IS weeks are flat (included, as specified).
- Seen before writing: H-TR-13 / 14 (spec A's convexity and negative intercept on 23 symbols); no option-side number was computed.
