# BTCNQ2 premise (D-BTCNQ2-P): conditioners, reproductions and calibrated nulls for the BTC-Nasdaq tail beta and the NQ-variance tag

IDEATION-22 2027-01-02a (f450e59), programme 3. Code `src/ai_trader/research/btcnq2/` (common, data, stats, premise, run, later; frozen at this commit, code hashes in `data/research/btcnq2/premise.json`), offline tests `tests/test_btcnq2.py` (9 pass). Output `data/research/btcnq2/premise{,_a,_b,_c,_d}.json`: **all checks pass**. No tail-body beta contrast and no tag recall was computed on real BTC / NQ pairs; the premise reads counts, reproductions and simulated worlds only. Launched about 23:45 UTC on 01-01, inside the BiG360 nightly window (desk launch; each step under one minute in a light governor slot, `--mb 600`). Nothing downloaded; SPY / SPYUSDT never read; no lake, config, crate, desk code, scripts/ops, frozen code, engine, gate, loop or process touched.

## a. Data and conditioners

**Clock.** cotx BTC_F and NQ_F (and ES_F) carry identical CME trade dates since 2018 (0 dates in one and not the other), so the daily pairs are same-clock Globex bars. The 2026-12-22 rows were fetched intraday and are out; the holdout ends 2026-12-21.

**Roll gaps (a fix the ideation did not state).** yfinance's continuous front month keeps the expiring contract to its final settlement and then switches. Against the NDX cash index, NQ_F's daily return gap has sd 1.42 % on third-Friday expiry rows and 1.70 % on the next rows against 0.17 % on other rows (median absolute gap 23x). Against spot BTC-USD, BTC_F's next-row gap averages +0.51 % (se 0.28 %; the contango switch) and the expiry row -0.25 %, against -0.01 % elsewhere. The daily counterpart of TFSESSX's roll-week removal is therefore applied before any statistic: the return on each expiry row and on the next row is dropped for that future (NQ / ES: third Friday of Mar / Jun / Sep / Dec; BTC_F: last Friday of each month; the previous row when that Friday has no row). It removes 217 BTC_F and 72 NQ_F rows of 2,267, 12.8 % of the pairs. z = return over the sd of the finite returns among the previous 60 rows (at least 50).

**NQ |z| counts restated.** On the raw series the pilot reproduces exactly for 2021-22, 2023-24H1, 2024H2-26H1 and HO (tail 35 / 16 / 43, HO 11; body 343 / 259 / 354, HO 86); 2018-20 has 51 tail days instead of 57 because BTC_F's own z needs 60 returns (from March 2018). After the roll QA:

| period | days | tail (abs z_N > 2) | down / up | abs z_N > 3 | body (abs z_N <= 1) |
|---|---|---|---|---|---|
| 2018-20 | 613 | 44 | 26 / 18 | 15 | 443 |
| 2021-22 | 440 | 26 | 19 / 7 | 4 | 299 |
| 2023-24H1 | 327 | 11 | 6 / 5 | 1 | 222 |
| 2024H2-26H1 | 438 | 39 | 26 / 13 | 9 | 303 |
| IS total | 1,818 | 120 | 77 / 43 | 29 | 1,267 |
| HO 2026-07-01 .. 12-21 | 107 | 9 | 4 / 5 | 3 | 74 |
| one-year window 2025-07 .. 2026-06 | 220 | 19 | 11 / 8 | 3 | 150 |

The ideation's 151 IS tail days become 120, and HO 11 becomes 9. The largest |z_N| days are 2018-10-10 (-6.7), 2025-04-09 (+6.4) and 2026-11-05 (-6.1, HO). ES_F: 113 IS tail days, HO 10.

**1h (BTCEQ's QA'd panel).** 9,189 IS pairs on 422 trade days. NQ |z| > 2 hours: cash 329, Globex 124, the 09:00 ET open bar 112, the 16:00 bar 14 (pilot on raw bars 320 / 129); HO 58 / 48 (pilot 57 / 45). Joint moves (|z_B| and |z_N| > 2, same sign): IS 178 (cash 104, Globex 36, open bar 34, post 4), HO 45. Tag B (hour-of-week factors over 60 days, log HAR refitted daily, trailing 20-day quantile at A's rate) is defined from 2024-11-26 (warm-up), leaving 160 IS joint moves and all 45 HO. Realised flag rates: A 0.276 / B 0.288 IS, A 0.273 / B 0.292 HO; 56 % of B's IS flags are cash bars (42 % HO).

## b. RB-1 reproductions (frozen code against stored numbers)

| number | reproduced | stored |
|---|---|---|
| BTCEQ IS b_cash (btceq.data.panel + stats) | 0.537933 (422 days) | 0.537933 |
| CORR-L 2024 BTC_F / ES_F correlation (btceq.data.daily_z) | 0.330473 (252 pairs) | 0.330473 |
| CRYEQ E3 D (cryeq.run._cells, QQQ) and null q95 | 0.40625 / 0.09375 | 0.40625 / 0.09375 registered |

## c. PS-1(d) and IP-1 for MEC-BTCNQ-TAILBETA

The registered statistic is the slope contrast diff = beta_tail - beta_body with HC1 SEs, t = diff / se. Four null families keep the real NQ z path (400 worlds each, BTC shifted 8-448 whole weeks, four planted common betas 0 / 0.15 / 0.30 / 0.45): **shift** (BTC's own z shifted by whole weeks: real fat tails and clustering), **hetero** (shift with noise scaled by sqrt((1 + x^2) / 2)), **flip** (BTC's same-day z with a random sign: the real joint vol path kept day by day, zero correlation at b0 0, the Forbes-Rigobon world), **raw** (a constant beta in raw returns with both real vol paths, re-standardised; b0 does not cancel). In shift, hetero and flip b0 cancels exactly (OLS linearity). In raw the contrast drifts slightly negative as b0 grows (mean diff -0.019 at 0.45): the trailing-sd denominator effect is real but small.

**The Forbes-Rigobon trap, measured.** With a constant beta of 0.3 and no tail effect, the tail-day correlation averages 0.42 against 0.15 on body days (difference +0.27, q05 +0.12) in the flip world, and +0.26 in the raw world, while the slope contrast averages +0.004 (q05 -0.15, q95 +0.15) and -0.017. A correlation contrast would "find" a shock tie in more than 95 % of worlds that have none; the registered contrast is on the slope.

**Sizes.**

| rule | worst size over families, b0 and segments |
|---|---|
| ideation: shift-null lines only | 0.10 (hetero, HO pass); IS 0.0675 (raw, contradiction); one-year window 0.0725 |
| normal theory t > 1.645 (HC1) | 0.12 (hetero, HO pass); IS 0.075 (raw, contradiction) |
| registered: most conservative q95 / q05 over all four families and b0 | 0.050 |

The ideation's shift-only rule is too liberal on the heteroskedastic and raw-beta worlds (up to 10 %), so the **registered lines are the most conservative over all four families**: IS pass t > 1.687, contradiction t < -1.859; each period's line (the max q05) 2018-20 -1.659, 2021-22 -1.625, 2023-24H1 -1.575, 2024H2-26H1 -1.606; HO 2.152 / -1.781; one-year window (the later read) 1.812 / -1.724. ES arm lines (shift and flip, 150 worlds): IS 1.655 / -1.663, HO 2.060 / -2.188.

**Power** (planted tail - body difference at b0 0.3, registered rule including the per-period condition; range over shift and flip noise):

| planted difference | IS | HO (9 tail days) | one year (19 tail days) |
|---|---|---|---|
| 0.10 | 0.32-0.38 | 0.05-0.06 | 0.10-0.11 |
| 0.20 | 0.73-0.84 | 0.09-0.11 | 0.20 |
| 0.30 | 0.96-0.99 | 0.15-0.21 | 0.36-0.39 |

The ideation's 0.45 matches a difference of about 0.13-0.15. HO power is below 0.5, so **MEC-BTCNQ-TAILBETA-L** (calendar 2027 with the one-year-window lines, read on or after 2028-01-10) is registered under IP-1; its own power is low (about 0.20 at 0.20) and is disclosed as such.

## d. PS-1(d) and IP-1 for OSA-NQVAR-TAG

**The ideation's design null is not centred at zero.** With BTC's z shifted by whole days against the real NQ z's (200 worlds; joint moves are then coincidences), recall(B) - recall(A) has median +0.18 IS (q05 0.00, q95 0.36) and +0.29 HO (q05 -0.14, q95 0.65): tag B already catches more of NQ's own big hours, so chance joint moves favour it. A rule 'above the shift null's q95' therefore asks whether B beats A by more than its NQ-forecasting advantage (BTC's own share), not the operational question the specification says this id answers (which tag flags the joint moves; the caveat calls B's NQ-forecasting advantage 'the operational question'). **Fix, before registration:** the verdict uses a paired day-cluster sign-flip test of recall(B) - recall(A) on the real joint moves (per trade day, B-only minus A-only joint moves; 20,000 flips), alpha 0.05; the ideation's shift-null reading is kept as a registered arm ('beyond NQ variance forecasting'), beside recall among NQ big hours only.

**Size of the paired test** on worlds with two exchangeable random tags at A's rate: 0.047 pass / 0.040 contradiction IS, 0.013 / 0.013 HO. **Power** on constant-beta worlds (y = b0 x + shifted BTC noise): b0 0.3: 0.77 IS / 0.30 HO; b0 0.5 (BTCEQ's IS beta is 0.54): 0.97 / 0.73. HO power at the realistic beta is 0.73 >= 0.5, so no later read is registered for this id.

## e. Pins and family

Family label DESKAUD (BTCEQ's); `ledger.family_of` on origin's trials.yaml gives FORECAST (n_trials FORECAST 1,720, PROGRAM 14,067). The ids are new on origin. Data hashes equal the ideation's pilot (BTC_F e0276e143b7920ed, NQ_F 0b118f5d8cc46be4, NQ_F_1h 0d36740d8a479e1b).

## Caveats

- The roll QA drops 12.8 % of the daily pairs, including every BTC_F month-end; month-end effects cannot bias the contrast through the roll but the sample is smaller than the ideation assumed (120 tail days, not 151).
- 2023-24H1 has 11 tail days; its per-period condition is weak and it is mostly a floor against a reversal.
- Tag B's warm-up removes 2024-08-15 .. 11-25 from the tag comparison (18 joint moves).
- OSA-NQVAR-TAG measures NQ variance forecasting as much as BTC's coupling by design (the specification's caveat); the arms separate the two.
