# OPX retest: the folder's C2h short strangle on real Deribit prints (2026-12-05)

Agent OPX, research only. Registration: H-OPXR-1..6 (`research/hypotheses_pending/OPX.yaml`), written before any option print of
the sample was downloaded. H-OPXR-7/8 (`OPX_b.yaml`) are a post-hoc follow-up, registered after seeing the cycle outcomes
and before computing them (§4.1). Code: `src/ai_trader/research/opx_data.py`, `opx_surface.py`, `opx_study.py`.
Data as of 2026-12-04 23:54 UTC.

**Segment.** Every observation is after `research.knowledge_cutoff` (2026-07-01), so everything here is **clean_holdout**.
No llm_in_sample test was re-run. The in-sample leg is the folder's own 2020-26 result, and that result is on a modelled
surface.

**Power is low.** There are 9 complete weekly cycles (entries Fri 2026-10-02 → 11-27). With 63 daily returns, the standard
error of an annualised Sharpe is about 2.4. Every Sharpe below has a 95% band of roughly ±4.7. The paired comparisons, the
mark-bias measurement and the crash-week anatomy are what carry information.

## Plain words first

- **On real prices, C2h did not make money over these 10 weeks, whichever way the stop is monitored.** The sample is hostile
  to short vol: BTC fell from 86.0k to 50.9k (−41%) and DVOL went from 36 to 95 (137 at as_of).
- **Where the truth sits between Sharpe 0.57 (stop checked at 08:00) and 2.34 (hourly stop): below both, on this sample.**
  The folder's mechanism replayed on the same weeks gives −1.4 (hourly) and −2.6 (08:00 only).
  - With clean real marks (the live Deribit mark smile, H-OPXR-7) an hourly or minute stop is about **breakeven**: Sharpe
    +0.17 / −0.14, total +0.04% / −0.03% of NAV.
  - The same marks with the stop checked only at 08:00 lose 1.1% of NAV (Sharpe −2.4).
  - So the folder's direction holds: intraday monitoring is about 2.5 Sharpe units better. Almost all of that difference is
    the crash cycle.
  - Both levels are about 2-2.5 Sharpe units below the folder's numbers. With a standard error of 2.4 this is not a
    significant shortfall, but nothing here supports 2.34.
- **The folder model's frozen marks are biased low by about 2 vol pts, and by about 15 vol pts on the put leg after a
  ≥3% drop** (H-OPXR-3 supports). Its intraday stop therefore fires late and gaps through:
  - crash day 12-03: the real hourly stop filled at 2.07x credit; the model's stop filled at 6.4x;
  - tonight (12-04 23:45) the real strangle mid was 3.7x credit and the frozen model showed 0.96x.
- **Real stop fills sit close to the 2x level when monitoring is intraday.** The gap G (close cost / credit − 2) on genuine
  stops was 0.04-0.18 hourly and 0.02-0.14 on minute checks.
  - Checked at 08:00 only: G = 0.42-1.81.
  - The crash cycle was not stopped at all at 08:00 (1.85x on 12-03 08:00) and settled at expiry: −4.07 credits, −1.10% NAV.
- **My registered real-smile marks had a defect.** I fitted the smile to trade IVs, and in thin evening and weekend windows the
  fit produced 2.2-5x credit "stops" that the prints do not confirm (§4.1). Three of the six minute-check stops are such
  artifacts. The post-hoc mark-smile variant removes them, so the registered R-config numbers understate C2h.
- **DVOL sits +2.5 vol pts above real ATM-30D** (median +1.9, NW t 5.1). In the crash the gap widened to +9.7 on 12-03 and
  +21.3 on 12-04 (H-OPXR-5 supports).
- **For the desk: not deployable.** A naked short strangle cannot meet the $2 worst-case per trade. The defined-risk version
  (5-delta wings) has a worst-case loss of $19-38 at Bybit's 0.01 BTC minimum per leg, and it lost on average (§6).

## 1. Verdict table

| id | claim (registered) | clean_holdout result | verdict |
|---|---|---|---|
| H-OPXR-1 | R-1h (real trade-IV smile, hourly stop) net P&L > 0 | mean −0.118% NAV per cycle, t −1.35 (df 8), one-sided p 0.89, 95% CI [−0.32, +0.08]%; sign-flip p 0.89; Sharpe −2.9 | **inconclusive** |
| H-OPXR-2 | R-1m beats R-08 (paired) | +(−0.016)% per cycle, t −0.12, p 0.55; R-1h − R-08 +0.010%, p 0.47; model M-1h − M-08 +0.100%, t 1.83, p 0.052 | **inconclusive** |
| H-OPXR-3 | folder-model 10Δ marks biased vs real prints | model − real **−2.21 vol pts**, 18 (cycle, leg) clusters, t −2.69, two-sided p 0.015, CI [−3.94, −0.48]; 3,759 prints | **supports** (model too low) |
| H-OPXR-4 | real stop fills gap through 2x (R-1h) | 5 stops, mean G +0.75, t 1.23, p 0.14. Two of the five are mark artifacts; genuine stops G 0.08 / 0.18 / 0.07 | **inconclusive** |
| H-OPXR-5 | DVOL > real ATM-30D | +2.50 vol pts (median +1.93), NW(7) t 5.12, n 69 days | **supports** |
| H-OPXR-6 | defined-risk condor (10Δ short / 5Δ long, unhedged, hourly stop) > 0 | mean −150 USD per 1 BTC per leg per cycle, t −1.34, p 0.89 | **inconclusive** |
| H-OPXR-7 (post-hoc) | Rm-1h (live Deribit-mark smile) net P&L > 0 | mean +0.003% per cycle, t 0.05, p 0.48; Sharpe +0.17 | **inconclusive** |
| H-OPXR-8 (post-hoc) | Rm-1m beats Rm-08 (paired) | +0.12% per cycle, t 1.30, p 0.115 (sign-flip 0.125); Rm-1h − Rm-08 +0.126%, p 0.118 | **inconclusive** |

- **Holm (opx_pnl family: H-1, 2, 6, 7, 8):** every adjusted p is ≥ 0.57.
- **Sensitivity, Deribit fees** (0.03% capped 12.5%) instead of Bybit's (0.03% capped 7%): R-1h moves from −0.118% to
  −0.124% per cycle (Sharpe −3.0).
- **Prior evidence, unchanged:** H-TF-15 (VRP = DVOL² − forward RV²) supports in-sample and is ~0 in the clean holdout. That
  fits a short-vol strangle that is about breakeven at best here.

## 2. The three stop-monitoring bounds on real data

Same trades in every column: strikes from the real 08:00 smile (10Δ listed strikes), the folder's stress sizing, NAV 1e6
chained, Bybit fees, daily 08:00 perp hedge on the Bybit 1m open (taker 0.055% + 0.5 bp), funding included.

Columns:
- R = registered real smile: svi_v2 on side-adjusted trade IVs, trailing 60-240 min, refit every 5 min.
- Rm = post-hoc mark smile: svi_v2 on Deribit mark IVs, refit every 15 min.
- M = the folder model: the 08:00 svi_v2 on mark IVs of 04:00-08:00, frozen sticky-x, 2.84% modelled spread.

Fills are at mid ± h for R and Rm (h = half-spread in IV estimated from taker side vs mark), and at mid ± the model spread
for M.

| config | stop checks | stops | mean / cycle (% NAV) | total 9 cycles | Sharpe (63 d) | max DD |
|---|---|---|---|---|---|---|
| R-1m | every minute | 6 (3 artifacts) | −0.144 | −1.27% | −4.0 | −1.39% |
| R-1h | hh:00 | 5 (2 artifacts) | −0.118 | −1.04% | −2.9 | −1.26% |
| R-08 | 08:00 only | 2 | −0.127 | −1.17% | −2.5 | −1.78% |
| **Rm-1m** | every minute | 3 | −0.005 | −0.03% | **−0.14** | −0.66% |
| **Rm-1h** | hh:00 | 3 | +0.003 | +0.04% | **+0.17** | −0.60% |
| **Rm-08** | 08:00 only | 2 | −0.123 | −1.14% | **−2.44** | −1.76% |
| M-1h (folder, "2.34") | hh:00 on frozen 08:00 smile | 3 | −0.051 | −0.45% | −1.40 | −1.12% |
| M-08 (folder, "0.57") | 08:00 only | 2 | −0.151 | −1.38% | −2.59 | −2.05% |

Per cycle, % NAV (P&L in entry credits), S = stop time:

| entry | R-1m | R-1h | R-08 | Rm-1m | Rm-1h | Rm-08 | M-1h | M-08 |
|---|---|---|---|---|---|---|---|---|
| 10-02 | +0.119 (+0.84) | +0.119 | +0.119 | +0.085 (+0.74) | +0.085 | +0.085 | +0.109 | +0.109 |
| 10-09 | −0.380 (−2.26) S 17:05 * | +0.094 | +0.094 | +0.114 | +0.114 | +0.114 | +0.118 | +0.118 |
| 10-16 | −0.415 S 10-17 21:35 * | −0.662 (−4.23) S 22:00 * | +0.079 | +0.078 | +0.078 | +0.078 | +0.083 | +0.083 |
| 10-23 | −0.180 S 10-26 01:00 * | −0.180 * | +0.119 | +0.121 | +0.121 | +0.121 | +0.113 | +0.113 |
| 10-30 | +0.075 | +0.075 | +0.075 | +0.081 | +0.081 | +0.081 | +0.095 | +0.095 |
| 11-06 | +0.133 | +0.133 | +0.133 | +0.159 | +0.159 | +0.159 | +0.160 | +0.160 |
| 11-13 | −0.126 S 11-14 14:49 | −0.132 S 15:00 | −0.294 S 11-15 08:00 | −0.130 | −0.132 | −0.296 | −0.107 S 21:00 | −0.276 |
| 11-20 | −0.267 S 18:47 | −0.306 S 19:00 | −0.370 S 11-21 08:00 | −0.294 | −0.291 | −0.363 | −0.374 S 11-21 04:00 | −0.676 |
| 11-27 | −0.250 (−0.93) S 12-03 08:33 | −0.198 (−0.73) S 09:00 | **−1.099 (−4.07) expiry** | −0.254 | −0.188 | −1.086 | −0.656 (−2.33) S 10:00 | −1.087 (−3.87) |
| 12-04 (open, not tested) | −0.794 S 12-04 23:15 | −2.26 mtm | −2.26 mtm | −1.28 S 23:30 | −1.99 mtm | −1.99 mtm | −0.19 mtm | −0.19 mtm |

\* mark artifact (§4.1): the Rm and M marks stayed at about 1x credit and the cycle expired profitable.

How to read it:
- **In calm weeks a winning cycle earns +0.08 to +0.16% of NAV**, which is 0.3-0.9 credits after fees, hedge costs and
  funding.
- **In the three down-weeks (11-13, 11-20, 11-27) the strangle is stopped or settles ITM:**
  - −0.13 to −0.30% per stop with intraday monitoring;
  - −0.29 to −1.10% with 08:00-only monitoring.
- **Bybit's 7% cap means the option fee is about 7% of the premium on every leg** (entry fees about 7% of credit; stops pay
  7% again on a doubled premium). Fees alone take about 0.15-0.3 credits of a cycle's 0.3-0.9.

## 3. The crash-week cycle in detail (entry Fri 2026-11-27 08:00 → expiry Fri 12-04 08:00)

**Entry, 11-27 08:00.**
- Index 61,583. DVOL 49.0.
- Expiry BTC-4DEC26. Strikes 67,000 C (Δ +0.105, real IV 47.3) / 56,000 P (Δ −0.111, real IV 58.8).
- Credit, real bid: $472.9 per BTC per strangle. Folder-model bid: $492.5, 4% richer.
- Size 5.65 BTC per leg (stress budget; 0.35 NAV/S). Entry fees $182 = 6.8% of the credit.

**Path.** Strangle mid / credit on the real mark smile:
- 1.5-1.7x on 11-27 → 11-29, while BTC drifted to 59k;
- decayed to 0.14-0.3x by 12-02 (theta and a bounce to 61k);
- 12-03 05:00-09:00: BTC 59.2k → 55.8k and front put IV jumped. The ratio went 1.1x (06:00) → 1.85x (08:00) → 2.02x
  (08:33) → 2.06x (09:00);
- 12-03 10:00: BTC 52.9k.

| monitoring | trigger | mid / credit at trigger | fill (ask) / credit | cycle P&L |
|---|---|---|---|---|
| real, every minute (R-1m / Rm-1m) | 12-03 08:33 / 08:36 | 2.02 / 2.04 | 2.03 / 2.05 | −0.93 / −0.92 credits (−0.25% NAV) |
| real, hourly (R-1h / Rm-1h) | 12-03 09:00 | 2.06 / 2.03 | 2.07 / 2.04 | −0.73 / −0.68 credits (−0.19% NAV) |
| real, 08:00 only (R-08 / Rm-08) | none (1.85x at 12-03 08:00) | – | settled at the 12-04 delivery price 50,944.68: put intrinsic $5,055 = 10.7 credits | **−4.07 / −3.94 credits (−1.10% NAV)**; option leg ≈ −9.8 credits; the daily delta hedge recovered ≈ +5.7 credits net of perp costs |
| folder model, hourly (M-1h) | 12-03 10:00 (frozen smile showed 1.50x at 08:00, 1.68x at 09:00) | 6.32 | 6.42 | −2.33 credits (−0.66% NAV) |
| folder model, 08:00 (M-08) | none | – | settled | −3.87 credits (−1.09% NAV) |

**The week after (entry 12-04 08:00, open at as_of, reported only).**
- Index 50,512. DVOL 94.7.
- Strikes 60,000 C / 40,000 P (put IV 160%). Credit $998.
- BTC fell to 43.9k at 23:15 (52.8k → 43k is the move from the 12-03 10:00 print to tonight).
- Real minute stop: 23:15 (R) / 23:30 (Rm), at 2.0x / 2.5x mid; P&L −0.91 / −1.46 credits.
- Hourly checks had not fired by 23:00. At 23:45 the real mid was 3.3-3.7x credit, so the 00:00 hourly check would have filled
  around 3.5x (G ≈ 1.5).
- The frozen folder model marked the same strangle at 0.96x at 23:45. It would not have stopped at all.

**Reading.**
- In a fast crash an intraday stop on real marks limits a weekly 10Δ strangle to about 1 credit.
- An 08:00-only check lets it run into expiry at −4 credits.
- The folder's frozen-smile hourly stop sits in between, because its marks lag the IV jump.

## 4. Mark-bias table (H-OPXR-3)

The bias is folder model IV minus real IV, in vol points. Real IV = trade IV − side × h. It is measured at every non-block print
of the two C2h leg instruments while the R-1h cycle was open: 3,759 prints, 9 cycles.

| slice | n prints | mean | median |
|---|---|---|---|
| all (cluster mean of 18 cycle-legs) | 3,759 | **−2.21** (t −2.69) | – |
| call leg | 1,454 | −3.53 | −2.15 |
| put leg | 2,305 | −4.99 | −2.99 |
| vs Deribit mark IV instead of trade IV | 3,759 | −3.18 | −0.76 |
| hours since the last 08:00: 0-1 / 1-4 / 4-12 / 12-24 | – | +0.26 / +0.64 / −4.68 / −6.56 | – |
| put leg, spot move since 08:00 ≤ −3% | 627 | **−15.2** | – |
| put leg, −3% to −1% | 705 | −3.8 | – |
| put leg, ±1% | 897 | +0.6 | – |
| at entry (08:00): model − real smile IV, call / put | 9 entries | +0.73 / +0.24 | – |
| entry credit: model bid / real bid | 9 | 1.043 | – |
| control: registered real smile − real prints | 3,759 | −0.52 | −0.31 |

Reading:
- **At 08:00 the folder's svi_v2 is close to the market.** It is a little rich, +0.2 to +0.7 vol pts, so it overstates the
  credit by about 4%.
- **The bias is the freeze.**
  - Within 4 hours of 08:00 it is within ±0.7 pt.
  - By the afternoon it is −4.7 to −6.6 pts.
  - After a ≥3% down move the put leg is under-marked by 15 pts.
- **That is the mechanism behind the folder's 2.34.** Hourly stops on a frozen smile see the spot move but not the IV jump.
  They skip stops that real marks would trigger, and when they do fire they fill far through 2x.
- **The 08:00-only variant (0.57) is less biased**, because each check uses a fresh surface.
- The mean vs Deribit mark (−3.2) is heavier than the median (−0.8). The tail is the crash prints.

### 4.1 A defect in my registered real marks (diary "mistake" entry)

- The registered R smile fits trade IVs adjusted for the taker side.
- In thin windows the SVI fit sometimes bent the wings to 2.2-5.1x the credit. This happened on:
  - Fri 10-09 17:05;
  - Sat 10-17 21:30-22:00;
  - Mon 10-26 01:00.
- The prints do not confirm these marks:
  - the live Deribit-mark smile stayed at 0.6-1.3x;
  - the frozen model stayed at about 1x;
  - a taker buy of the 10-09 call 15 minutes after the "stop" printed at $149 against a strangle mark of $1,303;
  - all three cycles expired profitable.
- These are three of R-1m's six stops and two of R-1h's five. That is why R-1m ranks below R-08, opposite to Rm.
- The registered verdicts stand as recorded. H-OPXR-7/8 re-ran the same trades on the mark smile (Deribit's live mid). They
  were registered before computing and are counted as additional trials.
- Where R and Rm agree (11-14, 11-20, 12-03, 12-04), the stops are genuine.

## 5. Stop fills against the model's 2x assumption (H-OPXR-4)

The gap is G = close cost at the ask / entry credit − 2. Genuine stops only:

| monitoring | 11-13 cycle | 11-20 cycle | 11-27 cycle (crash) | 12-04 (open) |
|---|---|---|---|---|
| real minute (R / Rm) | 0.03 / 0.08 | 0.02 / 0.14 | 0.03 / 0.05 | 0.02 / 0.55 |
| real hourly (R / Rm) | 0.08 / 0.10 | 0.18 / 0.12 | 0.07 / 0.04 | ≈1.5 (00:00 check, est.) |
| real 08:00 only (R / Rm) | 1.75 / 1.81 | 0.45 / 0.42 | not stopped; settled at −4.07 credits | – |
| folder model hourly | 0.19 | 0.52 | **4.42** | not stopped (0.96x at 23:45) |
| folder model 08:00 | 1.38 | 1.69 | not stopped | – |

- **Fill check against prints.** Taker buys of the exact leg instruments within 15 minutes of a trigger exist for only one
  stop with both legs (11-20 R-1m). There G_print = +0.30 against the modelled +0.02.
- So real fills are probably 0.1-0.3 credits worse than mid + h. The Bybit book will be the real test (§7).

## 6. What this means for the desk

**1. The live authorisation does not cover this.**
- The authorisation is USDT perps only, with a $2 worst-case loss per trade.
- A naked short strangle has unbounded loss, and its stop is not a guarantee: 08:00-only monitoring would have lost 10.7
  credits of option value in the crash cycle before hedging.
- At Bybit's minimum size of 0.01 BTC per leg, one intraday-stopped cycle costs about $2-9. The 08:00-monitored crash cycle cost
  about $19.
- **No variant of C2h fits the $2 cap.**

**2. Defined-risk variant (H-OPXR-6).** Short 10Δ strangle, long 5Δ wings, same expiry, unhedged, hourly stop at 2x net
credit, Bybit taker fees on four legs.

| | value |
|---|---|
| wing width (strikes) | $2,000-4,000 (12-04: $3,000 call side / $5,000 put side) |
| net credit | $142-294 per 1 BTC per leg (12-04: $495) |
| entry fees (4 legs, 7% cap) | $35-55 per 1 BTC per leg, 15-25% of the net credit |
| worst-case loss at 0.01 BTC per leg | **$19.2-38.1, mean $28.7** (12-04: $45.9) |
| P&L per cycle at 0.01 BTC per leg | +1.5 to +2.4 on calm weeks; −2.6 to −6.1 on stops; mean −1.50 (9 cycles); 12-04 open −9.4 mtm |

- Even the narrowest wing on Bybit's grid ($1,000 at 7 DTE, BTC < 60k) carries a worst case of about $9-10 at 0.01 BTC
  (width − net credit + fees).
- **Defined-risk weekly BTC options cannot meet $2 per trade.** Two of the six condor stops (10-17, 10-26) used the
  artifact-prone R marks.

**3. VRP.**
- The premium the folder harvested measured +2.5 vol pts for DVOL over ATM-30D (H-OPXR-5).
- H-TF-15 found DVOL minus forward realised variance ≈ 0 in this holdout.
- On this evidence the weekly short-vol edge is not visible after Bybit's 7% fee cap. Calm weeks earn about 0.5 credits net;
  one 08:00-monitored stop costs 1.5-4.
- If short vol is ever revisited, it needs intraday monitoring on live marks, not frozen ones.

**4. Regime context.**
- The sample covers a sustained sell-off: BTC 86k → 51k, DVOL 36 → 95, and 137 at as_of on 12-04 23:00.
- DVOL − ATM30 widened to +21 vol pts on 12-04: the wings were bid.
- This study did not compute the desk's v0 cell. Funding and liquidation context is in the desk diary for 12-03/04.
- A short strangle sold into this regime is the worst case for the strategy, so these 9 weeks are a stress sample, not a
  typical one.

## 7. Shadow plan: a public-data recorder for Bybit BTC weekly options (spec only; not started)

**Purpose.** Measure what this study could only proxy:
- Bybit's own executable bid/ask on the 10Δ and 5Δ legs of the next weekly;
- when a 2x-credit stop would trigger on Bybit's mid and on its mark;
- the fill we would have had (ask and size at trigger, and a few seconds later).

No keys, no orders, nothing in `data/live`.

**Design.** Per the language split, always-on means Rust: a `crates/at-flow`-style collector, or an `atx` subcommand run from
a copied binary like the flow collector. A Python prototype is acceptable for a 1-week trial.

1. **Strike strip, every 30 s.** REST `GET https://api.bybit.com/v5/market/tickers?category=option&baseCoin=BTC&expDate=<next
   Friday, e.g. 11DEC26>`.
   - One request is about 74 rows and about 40 KB; 2,880 requests a day, far under the public rate limit.
   - Keep rows with |delta| in [0.02, 0.30], about 30 rows: ts, symbol, bid1/ask1 price, size and IV, mark price and IV,
     index, underlying, delta, OI.
2. **Virtual C2h book, event-driven.** At Fri 08:00:00 UTC:
   - pick the 10Δ call and put and the 5Δ wings of the 7-DTE weekly, using Bybit's delta field;
   - record a virtual sale of 0.01 BTC per leg at bid1 (credit) and a purchase of the wings at ask1.
   - Then subscribe to public WS `wss://stream.bybit.com/v5/public/option`:
     - `tickers.<symbol>` for the 4 legs (pushes on change);
     - optionally `orderbook.25.<symbol>` for the 2 short legs only.
3. **Trigger log.** On every leg update, compute Σ mid (bid/ask) and Σ mark for the short legs. When either reaches ≥ 2x credit,
   write one record:
   - trigger ts and source (mid or mark), mid and mark at trigger, index;
   - ask1 and ask1 size per leg at the trigger and at +1 s, +10 s and +60 s;
   - the fill we would have had = ask1 at +1 s if size ≥ 0.01, else the depth walk from `orderbook.25`;
   - the hourly and 08:00 checks the same cycle would have hit;
   - expiry settlement.
   - The same record for the condor (net mid ≥ 2x net credit).
4. **Outputs.** `data/research/opx/shadow/strip_YYYY-MM-DD.parquet`, `legs_*.parquet` and `triggers.jsonl` (zstd, float32,
   rows written only on change).

**Storage.**
- Pessimistic upper bound: about 23 MB a day (8,640 snapshots of 30 rows with every field changing at 10 s; measured on a live
  snapshot with synthetic noise).
- At 30 s with change-only rows: expected 10-20 MB a week for the strip, plus 5-15 MB a week for the 4-leg WS stream.
- **About 15-35 MB a week**, capped at a 13-week rolling window (≤ 0.5 GB), within the 30 GB budget.
- Run a 1-hour dry run to measure the real compression before committing.
- RAM: below 100 MB (Rust) or below 250 MB (Python).

**What it would decide.**
- With 8-12 weeks it gives the real Bybit spread at 10Δ / 7D, compared with the 0.1-0.5 vol-pt h implied by Deribit prints.
- It shows whether Bybit mid stops fire like the Deribit mark stops, and gives the fill slippage at trigger.
- It is the forward evidence for H-OPXR-1/7, which stays inconclusive on 9 cycles.

**Your decision whether to run it.** Lid-closed standby would leave gaps (Modern Standby), so trigger timing would be
incomplete during sleep.

## 8. Method notes

**Data (public, no keys).**
- Deribit BTC option prints 2026-09-25 → 12-04 23:54, every print (591,353 after cleaning): history.deribit.com
  `public/get_last_trades_by_currency_and_time`. Block and combo prints are excluded from fits.
- DVOL hourly. Deribit delivery prices.
- Bybit BTCUSDT perp 1m klines and funding: public v5.
- Storage: 14 MB under `data/research/opx/`.

**Forward and IVs.**
- Forward ratio per expiry = trailing-24h median of the F backed out of near-the-money prints (the folder's bisection).
- Mark IV = Deribit mark price inverted with that F.
- Half-spread h = 0.5 × [median(trade IV − mark IV | taker buy) − median(... | taker sell)], trailing 24h, |Δ| 0.03-0.30.
  Median 0.1-0.5 vol pts at entry, i.e. about 1-3% of a 10Δ premium.
- These are traded spreads, which are tighter than quoted spreads in stress.

**Smiles.** The folder's svi_v2 fitting code is ported verbatim (`opx_surface.py`). The only change is warm starts for the
5-minute refits.

**Bybit vs Deribit.**
- Bybit options are USDT-settled and Bybit has no public history, so Deribit prices stand in for the same strikes.
- Fees and minimum size are Bybit's:
  - VIP0 option fees: taker 0.03% of index, capped at 7% of the option price; maker 0.02%. Source: Bybit help centre
    "Options Trading: Fees Explained", read 2026-12-04.
  - Delivery 0.015%: `instruments-info` deliveryFeeRate 0.00015.
  - Minimum 0.01 BTC: `lotSizeFilter.minOrderQty`.
  - Deribit option commission 0.0003: public `get_instruments`.

**Sizing and Sharpe.**
- Sizing is the folder's stress grid, so percentage-of-NAV numbers are comparable with its C2h.
- Sharpe uses daily 08:00 NAV, √365, with flat days after a stop included at zero return. A stop's loss is booked at the next
  08:00.
- The open 12-04 cycle is excluded from every test.

**Outputs.** `data/research/opx/out/`:
- `cycles.parquet`, `cycles_sens_mark.parquet`, `entries.parquet`;
- `nav.parquet`, `nav_sens_mark.parquet`;
- `mark_bias.parquet`, `dvol_gap.parquet`, `condor.parquet`;
- `crash_marks.parquet` (minute marks of the last two cycles), `diag_marks.parquet` / `diag_prints.parquet` (5-minute marks and
  leg prints around every stop);
- `results.json`.
