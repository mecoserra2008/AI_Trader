# PAIRMETRICS: strategy tear-sheets for the replication-spread books, per pair, method, cost level and fill scenario (2026-12-09)

_Descriptive only: no new hypotheses, no orders, no keys, no fetches, nothing in live code, risk limits, schema or the desk
contract. **Everything here is exploratory**: all six pairs are post-cutoff (83-321 days of history), so **there is no clean
holdout for any of them** (scope (c) is n/a). Code: `src/ai_trader/research/pairmetrics/` (metrics, engine, study).
Tests: `tests/test_pairmetrics.py`. Output: `data/research/pairmetrics/` (metrics.json, tables.md, charts/, run.log)._

## Summary table (MT = our realistic cost; K-fold out-of-sample concatenation; L = 1)

Fills:
- **i** = every maker order fills (the SPREADS2 / ECMDTW assumption);
- **ii_taker** = the thin leg's maker order fills with probability 6 % and then pays the measured markout; otherwise both
  legs go taker 5 minutes later;
- **ii_miss** = the same, but an unfilled entry is a missed trade.

ii numbers are the median of 100 fill simulations. Sharpe is √365 with rf 0. CAGR is at L = 1 ($1 of gross notional per $1
of equity); the L = 3 table is in the appendix. The CPCV column is the median and the 5th / 95th percentile over the 5 CPCV
paths (x 100 simulations for ii). WF is the expanding walk-forward.

| pair | method | fills | CAGR | vol | Sharpe | Sortino | MaxDD | Calmar | hit (trades) | trades/day | CPCV Sharpe med [p5, p95] | WF Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PAXG_USDC | ECM | i | 80% | 6% | 10.7 | 36.5 | 1.6% | 49.7 | 0.74 | 1.79 | 9.4 [8.8, 10.7] | 11.7 |
| PAXG_USDC | ECM | ii_taker | 17% | 4% | 3.6 | 6.4 | 5.7% | 2.9 | 0.61 | 1.57 | 1.5 [-1.5, 4.0] | 5.6 |
| PAXG_USDC | ECM | ii_miss | 2% | 1% | 1.9 | 3.4 | 0.5% | 3.5 | 0.68 | 0.11 | 1.4 [-0.5, 3.1] | 2.4 |
| PAXG_USDC | S | i | 34% | 6% | 4.7 | 7.0 | 10.1% | 3.3 | 0.55 | 3.24 | 4.8 [4.6, 5.1] | 9.4 |
| PAXG_USDC | S | ii_taker | -28% | 6% | -5.3 | -5.8 | 25.4% | -1.1 | 0.36 | 2.81 | -5.4 [-5.7, -5.0] | -2.2 |
| PAXG_USDC | S | ii_miss | -1% | 1% | -1.0 | -1.4 | 1.7% | -0.8 | 0.42 | 0.19 | -1.0 [-2.6, 0.5] | 0.2 |
| IBIT_BTC | ECM | i | 59% | 9% | 5.5 | 15.8 | 2.9% | 20.2 | 0.59 | 3.24 | 5.2 [3.3, 6.6] | 2.5 |
| IBIT_BTC | ECM | ii_taker | 8% | 6% | 1.3 | 2.2 | 2.5% | 3.2 | 0.48 | 2.82 | 2.0 [-1.2, 2.9] | -0.1 |
| IBIT_BTC | ECM | ii_miss | 1% | 2% | 0.3 | 0.6 | 0.6% | 0.9 | 0.55 | 0.19 | 0.0 [-3.7, 3.5] | -0.7 |
| IBIT_BTC | S | i | 8% | 10% | 0.9 | 1.5 | 5.8% | 1.4 | 0.41 | 3.41 | 1.1 [0.6, 1.3] | -3.2 |
| IBIT_BTC | S | ii_taker | -35% | 8% | -5.3 | -5.9 | 10.6% | -3.3 | 0.29 | 3.06 | -4.9 [-6.7, -4.0] | -7.7 |
| IBIT_BTC | S | ii_miss | -1% | 1% | -1.0 | -1.7 | 0.7% | -1.6 | 0.34 | 0.19 | -1.6 [-5.4, 1.7] | -2.8 |
| BTC_CAL | ECM | i | 47% | 7% | 5.5 | 10.5 | 3.1% | 14.9 | 0.58 | 1.62 | 2.8 [1.4, 3.3] | 4.1 |
| BTC_CAL | ECM | ii_taker | -68% | 14% | -8.3 | -7.7 | 53.8% | -1.3 | 0.17 | 1.47 | -12.3 [-13.6, -8.0] | -9.2 |
| BTC_CAL | ECM | ii_miss | -2% | 2% | -1.5 | -1.8 | 2.1% | -1.3 | 0.33 | 0.10 | -2.8 [-4.5, -0.9] | -2.1 |
| BTC_CAL | S | i | 58% | 10% | 4.7 | 20.7 | 1.6% | 36.1 | 0.64 | 1.09 | 4.7 [4.0, 6.0] | 4.9 |
| BTC_CAL | S | ii_taker | -47% | 9% | -6.7 | -6.6 | 35.0% | -1.3 | 0.25 | 1.03 | -5.9 [-6.8, -4.8] | -6.9 |
| BTC_CAL | S | ii_miss | -1% | 1% | -0.8 | -1.1 | 1.3% | -0.8 | 0.38 | 0.06 | -0.7 [-2.5, 1.1] | -0.5 |
| CONL_COIN | S | i | 183% | 10% | 10.3 | 33.1 | 2.9% | 63.0 | 0.60 | 5.29 | 7.7 [6.7, 8.8] | 11.7 |
| CONL_COIN | S | ii_taker | -22% | 9% | -2.5 | -3.2 | 8.8% | -2.4 | 0.46 | 4.57 | -5.6 [-7.7, -2.4] | -4.7 |
| CONL_COIN | S | ii_miss | -1% | 2% | -0.8 | -1.0 | 0.9% | -1.6 | 0.47 | 0.31 | -1.4 [-4.2, 2.1] | -0.2 |
| NVDL_NVDA | S | i | 24% | 4% | 5.1 | 11.6 | 1.1% | 21.5 | 0.59 | 1.51 | 4.8 [4.4, 5.2] | 3.7 |
| NVDL_NVDA | S | ii_taker | -10% | 3% | -3.1 | -4.1 | 5.2% | -1.9 | 0.35 | 1.32 | -3.7 [-4.7, -2.1] | -8.7 |
| NVDL_NVDA | S | ii_miss | -0% | 1% | -0.5 | -0.8 | 0.4% | -0.9 | 0.42 | 0.09 | -0.2 [-2.8, 1.9] | -1.6 |
| SOXL_SOXX | S | i | 18% | 10% | 1.8 | 2.3 | 4.6% | 4.0 | 0.51 | 2.81 | 0.3 [0.0, 2.0] | 1.8 |
| SOXL_SOXX | S | ii_taker | -19% | 10% | -2.1 | -2.4 | 9.7% | -2.0 | 0.39 | 2.43 | -3.9 [-5.3, -0.3] | -7.4 |
| SOXL_SOXX | S | ii_miss | -2% | 1% | -1.6 | -2.1 | 1.4% | -1.9 | 0.33 | 0.16 | -2.6 [-5.6, 1.1] | -4.6 |

**In one line:** under the studies' "every maker order fills" assumption, every pair looks like a Sharpe 2-11 strategy.
Under SPREADMM's measured fill rates and markouts, **only the two ECM books (PAXG USDT/USDC and IBIT/BTC) stay positive,
and every z-band book loses**. With missed entries instead of taker completion, nothing trades enough to matter
(0.1-0.3 trades a day).

## Capital convention (identical everywhere)

- **Account.** E0 = $1,000 per pair book.
- **Notional.** Leg-A notional N_A = L·E / (1 + |h|), where |h| is the pair's median hedge ratio: 1 for PAXG, IBIT and the
  calendar, about 2 for CONL and NVDL, and 3 for SOXL/SOXX. L is the gross leverage, reported at 1 and 3. **L = 1 means
  "per $1 of gross notional"**: the two legs together equal equity.
- **Fixed fraction.** The notional is re-set to the same fraction of current equity every day (compounding).
- **Log space.** The engine produces P&L in bp of N_A per day (simple returns, as in the studies).
  - That becomes a simple equity return r = bp/1e4 · L/(1+|h|).
  - Then g = log(1 + r), equity = E0·exp(Σg), and dollars come from exp().
- **Funding** is charged on both legs at the actual settled rates, exactly as in the studies.
- **Trade-level $ and the P&L decomposition are at the initial notional** (no compounding). That covers avg win / loss and
  expectancy. So they add up to the simple P&L, not to the compounded final equity.

## How the numbers were made

**Same trades as the studies.**
- For every K-fold, CPCV and walk-forward split, the engine re-runs the ECMDTW fit (`ecmdtw.study._method_inputs`). That
  covers the static-mean z-band S and the log-space VECM rule ECM.
- It reads the training-best cell per split and cost level from `data/research/ecmdtw/pairs/<pid>.json`.
- It regenerates the trades with `spreads2.core.find_trades`.
- Under fill scenario i it **reproduces the cached out-of-sample daily P&L to 1e-6 bp in every fold, method and cost
  level**. The run asserts this.

**Each trade is then re-costed** and its P&L split into components:
- spread capture (the position's price P&L);
- timeout delay;
- funding;
- fees;
- slippage (taker half spread, at least 1 bp);
- adverse selection (the maker markout).

**Fill scenario ii.** The parameters were fixed in code before the first run.
- The thin leg's maker fill probability is f = 6 %, the top of SPREADMM's measured 0-6 % of notional worked.
- A filled maker leg pays a markout:
  - 4 bp on most legs (SPREADMM measured −3.9 bp at 60 s on the mechanism legs);
  - 8 bp on the LETF thin legs (SPREADMM: 4-13 bp);
  - scenario i charges 2 bp.
- **ii_taker:** an unfilled maker leg is completed with both legs as taker one bar (5 minutes) later, at that bar's actual
  prices.
- **ii_miss:** an unfilled entry is skipped. An unfilled exit still completes as taker after the timeout.
- At TT nothing rests, so ii = i.
- At MM the thin leg's fill decides the pair. This is optimistic for the deep leg.

**Scopes.**
- (a) The 6 blocked K-fold test blocks, concatenated. This covers the full history, with each day out of sample once.
- (b) The 15 CPCV splits, assembled into 5 paths (López de Prado). This gives a distribution.
- (c) Clean holdout: none exists for these pairs.
- The expanding walk-forward (5 blocks) is added as the point-in-time check.

## Tear-sheets in plain English (MT, L = 1, K-fold OOS)

**PAXG USDT/USDC, ECM: the strongest book (321 days).**
- **Fill scenario i:**
  - CAGR 80 %, vol 5.5 %;
  - Sharpe 10.7 (median CPCV path 9.4, walk-forward 11.7), Sortino 36.5;
  - MaxDD 1.6 % ($16), longest under-water spell 61 days, 32 days to recover, Calmar 50.
- **Trading:**
  - 1.8 trades a day, held 1.1 h, in the market 8 % of the time;
  - 74 % of trades win, profit factor 4.4, +18.1 bp per trade.
- **Decomposition ($, initial notional):** capture +1,122, fees −431, adverse selection −115, slippage −57, funding +1.
- **Under ii_taker:**
  - it keeps a Sharpe of 3.6 (3.3 to 3.9 across the 100 simulations), CAGR 17 %, MaxDD 5.7 %;
  - the timeout costs $222;
  - it is positive even at taker/taker (Sharpe 5.6), so its fill break-even is f = 0.
- **Caution:** ECMDTW flagged the TT edge on the 6.7 bp-spread PAXGPERP book as possible bid/ask bounce. The 5-minute
  last-trade prices cannot rule that out.
- **The z-band S on the same pair:** 4.7 under i, **−5.3 under ii_taker** (break-even fill rate 88 %).

**IBIT/BTC, ECM (83 days only).**
- **Fill scenario i:** CAGR 59 %, Sharpe 5.5 (CPCV 5.2 [3.3, 6.6]), MaxDD 2.9 %, Calmar 20, 3.2 trades a day, 59 %
  winners, +7.9 bp per trade. The walk-forward is only 2.5.
- **ii_taker:** Sharpe 1.3 (0.6 to 1.8 across simulations), CAGR 8 %, MaxDD 2.5 %; the walk-forward is −0.1.
- **Break-even fill rate:** 0 (TT Sharpe 1.1).
- **The z-band S** is weak under i (0.9) and −5.3 under ii_taker.

**BTC calendar, Mar-27 future vs perp (248 days).**
- **Fill scenario i:**
  - ECM Sharpe 5.5, but CPCV 2.8 and PBO 0.53, so it fails the book rule;
  - S: Sharpe 4.7, CAGR 58 %, MaxDD 1.6 %, Calmar 36, held 18 h, in the market 82 % of the time.
- **The thin leg is the future, with a quoted spread of about 50 bp**, so taker completion is ruinous:
  - ii_taker Sharpe −8.3 (ECM) and −6.7 (S);
  - MaxDD 54 % and 35 %.
- **Break-even fill rate:** 83 % (ECM), 65 % (S).

**CONL/COIN, S (83 days).**
- **Fill scenario i:** the highest headline. CAGR 183 % at L = 1, Sharpe 10.3, CPCV 7.7 [6.7, 8.8], MaxDD 2.9 %, 5.3 trades
  a day. The 30-day Sharpe never falls below +5.1.
- **ii_taker:** Sharpe −2.5, CAGR −22 %.
- **Break-even fill rate:** 53 %.

**NVDL/NVDA, S (140 days).**
- **Fill scenario i:** Sharpe 5.1, CAGR 24 %, MaxDD 1.1 %.
- **ii_taker:** −3.1.
- **No fill rate breaks even:** even f = 1 loses once the 8 bp LETF markout replaces the 2 bp.

**SOXL/SOXX, S (140 days).**
- **Fill scenario i:** Sharpe 1.8, CPCV 0.3 [0.0, 2.0], PBO 0.60, so it fails the book rule.
- **ii_taker:** −2.1. No fill rate breaks even.
- **Funding** costs $31. This is the only pair where funding matters.

## Combined book

**Members.** The rule, declared in code: K-fold MT(i) Sharpe > 0, CPCV median > 0, PBO < 0.5, primary method first.
- In: PAXG_USDC ECM, IBIT_BTC ECM, BTC_CAL S (ECM fails PBO), CONL_COIN S, NVDL_NVDA S.
- Out: SOXL_SOXX (PBO 0.60).

**Weights.**
- Inverse 30-day vol, minimum 10 days, shifted one day (past-only), over the sleeves live that day. Each sleeve runs at the
  stated L.
- Average weights: PAXG 0.47, BTC_CAL 0.43, NVDL 0.32, IBIT 0.15, CONL 0.12. They do not sum to 1 because the sleeves start
  on different dates.

| fills | L | CAGR | vol | Sharpe | Sortino | MaxDD | Calmar | longest DD | VaR99 / CVaR99 (daily) | worst month | div. ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i | 1 | 44 % | 3.6 % | 10.1 | 35.1 | 1.2 % | 36.4 | 46 d | 0.20 % / 0.29 % | −1.0 % | 2.96 |
| i | 3 | 196 % | 10.9 % | 10.1 | 35.1 | 3.6 % | 54.8 | | 0.6 % | | 2.96 |
| ii_taker | 1 | −7 % | 3.5 % | −2.2 | −2.8 | 6.3 % | −1.2 | 309 d | 0.6 % / 0.7 % | −3.3 % | 2.57 |
| ii_miss | 1 | 0.7 % | 0.8 % | 0.9 | 1.5 | 0.5 % | 1.4 | 108 d | 0.13 % / 0.19 % | −0.3 % | 2.71 |

**Rolling Sharpe (311 days).**
- Under i, the rolling 30-day Sharpe has a median of 12.5 and a minimum of −6.3. It is positive 98 % of the time.
- Under ii_taker it ends the sample at about −18 (late November to 12-08). That is the same recent decay SPREADS2 saw in its
  last fold.

**Correlation of daily P&L (i, MT).**
- Between pairs: −0.14 to +0.35. IBIT and SOXL share the most (0.35).
- The book with **spec A (the PORT `zoo_ensemble` trend stream): −0.02** over 310 overlapping days. Each pair with spec A:
  −0.08 to +0.08.
- So the spread book is uncorrelated with the live trend sleeve.
- The diversification ratio is 2.96 (i).

## Robustness

**Cost sensitivity.** Scenario i trades, with a uniform all-in bp per fill on both legs. The break-even is compared with the
MT average actually paid.

| pair | method | break-even bp/fill | MT avg bp/fill | margin |
|---|---|---|---|---|
| PAXG_USDC | ECM | 9.8 | 5.2 | 4.6 |
| PAXG_USDC | S | 6.5 | 5.2 | 1.3 |
| IBIT_BTC | ECM | 6.2 | 4.2 | 2.0 |
| IBIT_BTC | S | 4.6 | 4.2 | 0.4 |
| BTC_CAL | ECM / S | 8.5 / 11.0 | 5.2 | 3.3 / 5.8 |
| CONL_COIN | S | 6.6 | 3.9 | 2.7 |
| NVDL_NVDA | S | 5.1 | 3.2 | 1.9 |
| SOXL_SOXX | S | 3.4 | 2.6 | 0.8 |

The cost curves (Sharpe vs bp per fill) are in `charts/<pair>_cost_curve.png`. The CAGR at each point is in metrics.json.

**Fill-rate break-even.** ii_taker, in expectation; f = the thin leg's maker fill probability. SPREADMM measured 0-6 %.
- f = 0: PAXG ECM and IBIT ECM. They are positive even all-taker, 5 minutes late.
- CONL S 0.53; BTC_CAL S 0.65 and ECM 0.83; PAXG S 0.88.
- Never: IBIT S, NVDL S and SOXL S lose even at f = 1 with the measured markouts.

**Rolling 30-day Sharpe** (median / min / share > 0):

| pair | method | i | ii_taker |
|---|---|---|---|
| PAXG_USDC | ECM | 13.9 / −9.3 / 95 % | 7.7 / −11.0 / 77 % |
| IBIT_BTC | ECM | 7.0 / −3.1 / 87 % | 1.7 / −3.5 / 76 % |
| CONL_COIN | S | 15.3 / +5.1 / 100 % | −1.4 / −8.8 / 30 % |

The other pairs are in the appendix tables.

**Deflated Sharpe, with an honest trial count.**
- **Trials:** 101 K-fold MT streams were already run, in SPREADS2 (17 pairs x S, C, E) and ECMDTW (13 x S, ECM, ECMDTW,
  ECMG). Adding this study's 27 (9 pair-methods x 3 fill scenarios) gives N = 128 configurations, or 936 if every cell
  counts.
- **DSR ≈ 0.00 for every stream and for the book**, under both variances tried:
  - the cross-pair V[SR] (0.28 per day², dominated by the USDC and gold losers);
  - the milder within-pair V[SR] (0.04-0.10). CONL S reaches 0.30 here.
- The plain PSR against 0 is ≈ 1.00 for most streams.
- So the edge is clearly non-zero, but it cannot be told apart from the best of 128 tries on these short histories.

**Capacity.** Scenario i, MT. The IX impact law is applied to the taker leg, and the maker size is compared with the median
L1 queue (3 book snapshots per leg).
- **At our risk-limit size ($16 a leg)** impact is ≤ 1 bp, and the P&L is cents: PAXG ECM $0.05 a day, CONL $0.10 a day.
- **At $500 a leg (the $1,000 L = 1 book):**
  - PAXG ECM makes $1.46 a day (Sharpe 9.9), IBIT ECM $1.26, BTC_CAL S $1.26;
  - CONL already breaks even at a $333 leg (deep-leg impact 4.6 bp, Sharpe −1.5).
- **At $10k a leg:**
  - IBIT ECM (5.1), BTC_CAL (4.6-5.3), PAXG ECM (6.6) and, barely, SOXL (0.6) stay positive on the taker side;
  - but the maker order would be 4x (IBIT), 40x (PAXG) and 105x (BTC future) the median touch queue, so it cannot rest as
    one order.
- **At $100k a leg** everything is negative except the BTC calendar (3.1-3.8) and IBIT ECM (1.5).
- **Maker capacity is the binding limit.** It is roughly the median L1 queue of the thin leg:
  - SOXXUSDT $17, the BTC future $96, NVDL $104, PAXGPERP $251, CONL $257, IBIT $2.4k;
  - so a single resting order above about $100-250 a leg is already the whole touch on most of them.

## Verdict: what deserves a live paper / shadow allocation

1. **No live-money allocation for any of these.**
   - The edge in every z-band book is the maker-fill assumption. With measured fills it is negative.
   - No deflated Sharpe survives the trial count.
2. **Shadow (paper) only.** The assumptions: MT with taker completion after a 5-minute timeout, and VIP0 fees (crypto maker
   2 / taker 5.5 bp, tradfi 0 / 2.75 bp).
   - **PAXG USDT/USDC, ECM.**
     - It is the only book positive under every fill scenario (i 10.7, ii_taker 3.6, ii_miss 1.9) and at TT.
     - The key open risk is bid/ask bounce in the 5-minute last prices.
   - **IBIT/BTC, ECM.**
     - It is positive under ii_taker (1.3).
     - But it has only 83 days, and the walk-forward is flat.
   - Both are already the frozen H-ED-5 book, so nothing new needs to be registered.
3. **Keep the LETF pairs and the BTC calendar in the H-S2-6 shadow, for monitoring only.**
   - They need a demonstrated thin-leg maker fill rate above 53 % (CONL) or 65 % (BTC_CAL S).
   - For NVDL, SOXL and IBIT S no fill rate is enough.
   - Only the SPREADMM queue recorder can show a fill rate, not these 5-minute studies.

**Addendum to H-ED-5 and H-S2-6.** This is a monitoring note; the registered tests are unchanged.
- When the 20 forward days are in, also score both books with this engine under fill scenario ii: f = 6 %, a 4 / 8 bp
  markout, taker completion after 5 minutes.
- The expectation from this study:
  - the H-ED-5 pooled book stays positive under ii_taker;
  - the H-S2-6 pooled book turns negative under ii_taker.
- This is a descriptive expectation, not a new hypothesis.

## Caveats

- **Short and exploratory.**
  - 83-321 days, all post-cutoff.
  - PAIRS and SPREADS2 partly pre-selected the pairs on this same history.
  - CAGRs above 100 % come from compounding a high-Sharpe stream over a few months. Read the bp/day and $ figures instead.
- **The fill model is coarse.**
  - f is a per-order probability, drawn independently of the price path. In reality fills are more likely when the price
    runs through the order. The 4 / 8 bp markout only partly captures that.
  - The timeout is one 5-minute bar, with taker fees and the stored half spread but no extra impact.
- **Last-trade prices** on the thin legs (bid/ask bounce) inflate the gross edge, most likely on PAXGPERP.
- **The capacity inputs are thin:** 3 book snapshots per leg and 30 days of 5-minute turnover.
- **The book selection** uses the studies' own CPCV and PBO, so it is not independent of them.
- **Spec A** is the PORT `zoo_ensemble` stream in R units. The correlation is unit-free, but the overlap is only the book's
  310 days.

## Charts

All in `data/research/pairmetrics/charts/`, at MT and L = 1. A solid line is fill scenario i; a dashed line is the median
ii_taker path.
- **Per pair** (PAXG_USDC, IBIT_BTC, BTC_CAL, CONL_COIN, NVDL_NVDA, SOXL_SOXX): `<PAIR>_equity.png`, `<PAIR>_drawdown.png`,
  `<PAIR>_rolling_Sharpe.png`, `<PAIR>_cost_curve.png`.
- **Book:** `BOOK_equity.png`, `BOOK_drawdown.png`, `BOOK_rolling_Sharpe.png`.

## Appendix (generated by `python -m ai_trader.research.pairmetrics.study run`)

### Full tear-sheet, K-fold OOS, L = 1 ($1,000 equity = $1 of gross notional per $1 of equity)

| pair | method | level | fills | CAGR | ann. arith | ann. log | vol | Sharpe | Sharpe rf 3.7% | Sortino | MaxDD % | MaxDD $ | DD days | TTR days | Calmar | Ulcer | skew | ex.kurt | VaR95 | CVaR95 | VaR99 | CVaR99 | worst day | worst week | worst month | hit days | hit trades | avg win $ | avg loss $ | PF | exp bp | exp $ | trades | /day | hold h | exposure | turnover x/yr | capture $ | delay $ | funding $ | fees $ | slip $ | adverse $ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PAXG_USDC | ECM | TT | i | 31% | 27% | 27% | 5% | 5.6 | 4.9 | 10.3 | 5.2% | 52 | 91 | 34 | 6.1 | 2.00 | -0.1 | 9.7 | 0.2% | 0.5% | 0.5% | 0.9% | -1.7% | -2.2% | -3.0% | 0.73 | 0.66 | 1.25 | -1.22 | 2.02 | 8.4 | 0.419 | 574 | 1.79 | 1.1 | 7.9% | 1305 | 1121.9 | 0.0 | 1.1 | -631.4 | -250.9 | 0.0 |
| PAXG_USDC | ECM | MT | i | 80% | 59% | 59% | 6% | 10.7 | 10.0 | 36.5 | 1.6% | 16 | 61 | 32 | 49.7 | 0.52 | 1.2 | 4.3 | 0.1% | 0.3% | 0.2% | 0.6% | -1.2% | -1.1% | -1.0% | 0.82 | 0.74 | 1.59 | -1.00 | 4.44 | 18.1 | 0.906 | 574 | 1.79 | 1.1 | 7.9% | 1305 | 1121.9 | 0.0 | 1.1 | -430.5 | -57.4 | -114.8 |
| PAXG_USDC | ECM | MT | ii_taker | 17% | 16% | 16% | 4% | 3.6 | 2.8 | 6.4 | 5.7% | 58 | 100 | 39 | 2.9 | 2.07 | 0.8 | 6.3 | 0.3% | 0.5% | 0.6% | 0.7% | -0.8% | -2.4% | -2.9% | 0.62 | 0.61 | 1.28 | -1.27 | 1.55 | 5.5 | 0.274 | 504 | 1.57 | 1.2 | 7.8% | 1146 | 1125.3 | -222.2 | 1.1 | -543.3 | -209.6 | -12.8 |
| PAXG_USDC | ECM | MT | ii_miss | 2% | 2% | 2% | 1% | 1.9 | -1.9 | 3.4 | 0.5% | 5 | 93 | 56 | 3.5 | 0.19 | 2.1 | 25.5 | 0.0% | 0.0% | 0.1% | 0.2% | -0.3% | -0.3% | -0.3% | 0.68 | 0.68 | 1.33 | -1.33 | 2.20 | 9.9 | 0.497 | 34 | 0.11 | 1.1 | 0.5% | 77 | 64.7 | -1.8 | 0.0 | -30.9 | -8.7 | -7.2 |
| PAXG_USDC | ECM | MM | i | 151% | 93% | 92% | 7% | 13.0 | 12.5 | 43.9 | 2.2% | 22 | 54 | 39 | 68.2 | 0.47 | 0.8 | 1.8 | 0.1% | 0.4% | 0.7% | 0.8% | -1.0% | -1.0% | -1.0% | 0.85 | 0.72 | 1.29 | -0.81 | 4.06 | 13.9 | 0.697 | 1167 | 3.64 | 1.1 | 16.6% | 2654 | 1743.7 | 0.0 | 3.8 | -466.8 | 0.0 | -466.8 |
| PAXG_USDC | ECM | MM | ii_taker | -13% | -13% | -13% | 6% | -2.3 | -3.0 | -2.9 | 16.2% | 162 | 321 | n/a | -0.8 | 11.23 | -1.0 | 6.2 | 0.5% | 0.8% | 1.0% | 1.3% | -1.6% | -4.9% | -6.6% | 0.43 | 0.48 | 0.94 | -1.07 | 0.80 | -2.3 | -0.114 | 1014 | 3.16 | 1.2 | 16.4% | 2306 | 1761.8 | -345.8 | 3.8 | -1069.3 | -414.6 | -52.8 |
| PAXG_USDC | ECM | MM | ii_miss | 0% | 0% | 0% | 1% | 0.3 | -2.8 | 0.4 | 1.2% | 12 | 223 | 83 | 0.2 | 0.61 | -0.3 | 17.2 | 0.1% | 0.2% | 0.2% | 0.3% | -0.3% | -0.5% | -0.6% | 0.56 | 0.56 | 0.93 | -1.08 | 1.09 | 0.9 | 0.046 | 69 | 0.21 | 1.1 | 1.0% | 157 | 101.4 | -4.3 | 0.1 | -50.0 | -14.0 | -29.0 |
| PAXG_USDC | S | TT | i | -25% | -28% | -29% | 8% | -3.8 | -4.2 | -4.1 | 22.3% | 223 | 320 | n/a | -1.1 | 18.64 | -3.1 | 23.7 | 0.7% | 1.2% | 1.2% | 2.1% | -3.7% | -6.2% | -12.4% | 0.42 | 0.39 | 0.98 | -1.02 | 0.61 | -4.8 | -0.240 | 1039 | 3.24 | 1.1 | 14.7% | 2363 | 1343.8 | 0.0 | 3.7 | -1142.9 | -454.2 | 0.0 |
| PAXG_USDC | S | MT | i | 34% | 29% | 29% | 6% | 4.7 | 4.1 | 7.0 | 10.1% | 101 | 122 | 69 | 3.3 | 3.45 | -1.7 | 14.7 | 0.3% | 0.7% | 0.7% | 1.4% | -2.6% | -3.5% | -5.5% | 0.63 | 0.55 | 1.10 | -0.81 | 1.68 | 4.9 | 0.247 | 1039 | 3.24 | 1.1 | 14.7% | 2363 | 1343.8 | 0.0 | 3.7 | -779.2 | -103.9 | -207.8 |
| PAXG_USDC | S | MT | ii_taker | -28% | -33% | -33% | 6% | -5.3 | -5.9 | -5.8 | 25.4% | 254 | 320 | n/a | -1.1 | 18.47 | -1.2 | 4.1 | 0.7% | 1.0% | 1.2% | 1.4% | -1.6% | -5.2% | -11.7% | 0.37 | 0.36 | 1.01 | -1.06 | 0.53 | -6.4 | -0.322 | 902 | 2.81 | 1.2 | 14.6% | 2051 | 1361.6 | -285.4 | 3.5 | -972.6 | -375.2 | -23.1 |
| PAXG_USDC | S | MT | ii_miss | -1% | -1% | -1% | 1% | -1.0 | -4.2 | -1.4 | 1.7% | 17 | 309 | 177 | -0.8 | 1.07 | -0.3 | 18.7 | 0.1% | 0.2% | 0.2% | 0.3% | -0.4% | -0.5% | -0.8% | 0.42 | 0.42 | 0.98 | -1.03 | 0.70 | -3.4 | -0.170 | 60 | 0.19 | 1.1 | 0.9% | 136 | 78.5 | -4.9 | 0.1 | -55.3 | -15.7 | -12.8 |
| PAXG_USDC | S | MM | i | 79% | 59% | 58% | 6% | 9.7 | 9.1 | 19.6 | 4.5% | 45 | 59 | 21 | 17.7 | 1.16 | -0.6 | 7.5 | 0.2% | 0.5% | 0.5% | 1.1% | -2.0% | -2.1% | -1.7% | 0.75 | 0.64 | 1.19 | -0.71 | 2.91 | 9.9 | 0.497 | 1039 | 3.24 | 1.1 | 14.7% | 2363 | 1343.8 | 0.0 | 3.7 | -415.6 | 0.0 | -415.6 |
| PAXG_USDC | S | MM | ii_taker | -28% | -33% | -33% | 6% | -5.3 | -5.9 | -5.7 | 25.2% | 252 | 320 | n/a | -1.1 | 18.32 | -1.2 | 4.1 | 0.7% | 1.0% | 1.2% | 1.4% | -1.6% | -5.2% | -11.7% | 0.37 | 0.36 | 1.01 | -1.06 | 0.53 | -6.4 | -0.319 | 902 | 2.81 | 1.2 | 14.6% | 2051 | 1361.6 | -285.4 | 3.5 | -952.5 | -369.4 | -46.2 |
| PAXG_USDC | S | MM | ii_miss | -1% | -1% | -1% | 1% | -0.9 | -4.1 | -1.2 | 1.6% | 16 | 309 | 180 | -0.7 | 0.99 | -0.1 | 18.7 | 0.1% | 0.2% | 0.2% | 0.3% | -0.3% | -0.5% | -0.8% | 0.43 | 0.43 | 0.98 | -1.02 | 0.74 | -2.9 | -0.144 | 60 | 0.19 | 1.1 | 0.9% | 136 | 78.5 | -4.9 | 0.1 | -44.3 | -12.6 | -25.6 |
| IBIT_BTC | ECM | TT | i | 8% | 8% | 8% | 8% | 1.1 | 0.6 | 2.1 | 4.3% | 45 | 27 | n/a | 1.9 | 1.47 | 2.0 | 7.1 | 0.5% | 0.6% | 0.6% | 0.8% | -0.8% | -2.2% | -2.0% | 0.42 | 0.51 | 1.41 | -1.34 | 1.11 | 1.5 | 0.073 | 259 | 3.12 | 2.3 | 29.7% | 2278 | 297.3 | 0.0 | 9.2 | -213.7 | -74.1 | 0.0 |
| IBIT_BTC | ECM | MT | i | 59% | 47% | 47% | 9% | 5.5 | 5.1 | 15.8 | 2.9% | 34 | 22 | n/a | 20.2 | 0.84 | 1.8 | 4.3 | 0.4% | 0.5% | 0.5% | 0.8% | -0.8% | -1.7% | -1.5% | 0.50 | 0.59 | 1.52 | -1.20 | 1.80 | 7.9 | 0.397 | 269 | 3.24 | 2.4 | 32.5% | 2366 | 326.3 | 0.0 | 9.1 | -147.9 | -26.9 | -53.8 |
| IBIT_BTC | ECM | MT | ii_taker | 8% | 8% | 8% | 6% | 1.3 | 0.7 | 2.2 | 2.5% | 26 | 39 | n/a | 3.2 | 0.95 | 1.2 | 3.5 | 0.4% | 0.6% | 0.7% | 0.8% | -0.8% | -1.4% | -1.1% | 0.43 | 0.48 | 1.44 | -1.17 | 1.13 | 1.6 | 0.078 | 234 | 2.82 | 2.7 | 32.4% | 2058 | 348.1 | -80.1 | 9.1 | -189.1 | -64.2 | -6.0 |
| IBIT_BTC | ECM | MT | ii_miss | 1% | 1% | 1% | 2% | 0.3 | -2.2 | 0.6 | 0.6% | 6 | 46 | 14 | 0.9 | 0.27 | 0.8 | 13.0 | 0.1% | 0.2% | 0.2% | 0.3% | -0.3% | -0.3% | -0.3% | 0.50 | 0.55 | 1.39 | -1.33 | 1.12 | 1.4 | 0.069 | 16 | 0.19 | 2.3 | 2.0% | 141 | 20.9 | -1.6 | 0.2 | -11.0 | -3.1 | -3.4 |
| IBIT_BTC | ECM | MM | i | 122% | 80% | 80% | 10% | 8.4 | 8.1 | 43.5 | 1.3% | 15 | 22 | n/a | 95.9 | 0.38 | 2.1 | 5.2 | 0.3% | 0.3% | 0.4% | 0.4% | -0.4% | -0.7% | -0.5% | 0.58 | 0.64 | 1.65 | -0.98 | 2.92 | 13.7 | 0.687 | 266 | 3.20 | 2.9 | 39.5% | 2340 | 329.0 | 0.0 | 13.5 | -53.2 | 0.0 | -106.4 |
| IBIT_BTC | ECM | MM | ii_taker | 16% | 15% | 14% | 6% | 2.2 | 1.7 | 4.5 | 1.9% | 20 | 39 | 21 | 8.1 | 0.87 | 1.5 | 3.9 | 0.4% | 0.5% | 0.5% | 0.6% | -0.6% | -1.2% | -0.5% | 0.47 | 0.49 | 1.44 | -1.09 | 1.26 | 2.9 | 0.143 | 233 | 2.81 | 3.3 | 39.4% | 2049 | 345.8 | -68.4 | 13.5 | -183.0 | -62.5 | -11.8 |
| IBIT_BTC | ECM | MM | ii_miss | 1% | 1% | 1% | 1% | 0.5 | -2.5 | 0.8 | 0.5% | 5 | 48 | 11 | 1.5 | 0.23 | 1.5 | 13.8 | 0.1% | 0.2% | 0.2% | 0.2% | -0.2% | -0.3% | -0.2% | 0.50 | 0.54 | 1.37 | -1.19 | 1.16 | 1.6 | 0.080 | 16 | 0.19 | 3.2 | 2.5% | 141 | 21.0 | -1.2 | 0.6 | -8.0 | -2.1 | -6.8 |
| IBIT_BTC | S | TT | i | -22% | -24% | -25% | 10% | -2.4 | -2.7 | -3.3 | 9.4% | 98 | 48 | n/a | -2.3 | 3.94 | 1.1 | 8.0 | 0.8% | 1.2% | 1.5% | 1.5% | -1.5% | -3.5% | -6.1% | 0.38 | 0.34 | 1.39 | -1.00 | 0.71 | -3.9 | -0.195 | 283 | 3.41 | 2.4 | 34.3% | 2489 | 243.9 | 0.0 | 15.5 | -233.5 | -80.9 | 0.0 |
| IBIT_BTC | S | MT | i | 8% | 8% | 8% | 10% | 0.9 | 0.5 | 1.5 | 5.8% | 63 | 41 | n/a | 1.4 | 2.38 | 2.1 | 11.2 | 0.6% | 0.9% | 1.2% | 1.2% | -1.2% | -2.5% | -3.7% | 0.46 | 0.41 | 1.38 | -0.84 | 1.13 | 1.3 | 0.066 | 283 | 3.41 | 2.4 | 34.3% | 2489 | 243.9 | 0.0 | 15.5 | -155.7 | -28.3 | -56.6 |
| IBIT_BTC | S | MT | ii_taker | -35% | -43% | -43% | 8% | -5.3 | -5.7 | -5.9 | 10.6% | 107 | 76 | n/a | -3.3 | 5.23 | -0.4 | 1.1 | 0.9% | 1.1% | 1.2% | 1.2% | -1.2% | -2.7% | -5.6% | 0.35 | 0.29 | 1.36 | -1.09 | 0.51 | -7.7 | -0.384 | 254 | 3.06 | 2.7 | 34.2% | 2234 | 258.8 | -89.9 | 15.4 | -205.8 | -69.9 | -6.3 |
| IBIT_BTC | S | MT | ii_miss | -1% | -1% | -1% | 1% | -1.0 | -4.1 | -1.7 | 0.7% | 7 | 49 | 17 | -1.6 | 0.34 | 0.6 | 13.5 | 0.1% | 0.2% | 0.2% | 0.3% | -0.3% | -0.3% | -0.4% | 0.36 | 0.34 | 1.27 | -0.98 | 0.71 | -3.5 | -0.176 | 16 | 0.19 | 2.4 | 2.0% | 141 | 14.5 | -1.2 | 0.6 | -10.9 | -3.0 | -3.6 |
| IBIT_BTC | S | MM | i | 48% | 39% | 39% | 9% | 4.2 | 3.8 | 10.8 | 2.4% | 27 | 28 | n/a | 19.8 | 0.94 | 2.9 | 14.4 | 0.5% | 0.6% | 0.8% | 0.9% | -0.9% | -1.5% | -1.3% | 0.58 | 0.49 | 1.38 | -0.71 | 1.88 | 6.3 | 0.316 | 283 | 3.41 | 2.4 | 34.3% | 2489 | 243.9 | 0.0 | 15.5 | -56.6 | 0.0 | -113.2 |
| IBIT_BTC | S | MM | ii_taker | -35% | -43% | -43% | 8% | -5.3 | -5.7 | -5.9 | 10.6% | 107 | 76 | n/a | -3.3 | 5.19 | -0.4 | 1.1 | 0.9% | 1.1% | 1.2% | 1.2% | -1.2% | -2.7% | -5.5% | 0.35 | 0.29 | 1.36 | -1.09 | 0.51 | -7.6 | -0.380 | 254 | 3.06 | 2.7 | 34.2% | 2234 | 258.8 | -89.9 | 15.4 | -200.4 | -68.3 | -12.6 |
| IBIT_BTC | S | MM | ii_miss | -1% | -1% | -1% | 1% | -0.9 | -3.9 | -1.4 | 0.7% | 7 | 49 | 17 | -1.5 | 0.32 | 0.7 | 13.5 | 0.1% | 0.2% | 0.2% | 0.3% | -0.3% | -0.3% | -0.4% | 0.36 | 0.35 | 1.26 | -0.97 | 0.75 | -3.0 | -0.150 | 16 | 0.19 | 2.4 | 2.0% | 141 | 14.5 | -1.2 | 0.6 | -7.9 | -2.1 | -7.2 |
| BTC_CAL | ECM | TT | i | -41% | -52% | -53% | 9% | -5.6 | -6.0 | -5.5 | 30.2% | 302 | 248 | n/a | -1.4 | 13.12 | -5.6 | 46.0 | 0.9% | 1.6% | 1.5% | 3.3% | -5.0% | -10.7% | -11.6% | 0.29 | 0.23 | 2.71 | -3.00 | 0.27 | -34.0 | -1.698 | 210 | 0.85 | 5.1 | 18.1% | 618 | 428.7 | 0.0 | 0.7 | -231.0 | -554.9 | 0.0 |
| BTC_CAL | ECM | MT | i | 47% | 38% | 38% | 7% | 5.5 | 5.0 | 10.5 | 3.1% | 42 | 27 | n/a | 14.9 | 0.46 | -0.0 | 10.8 | 0.3% | 0.6% | 0.7% | 1.3% | -2.4% | -0.3% | -0.1% | 0.61 | 0.58 | 2.26 | -1.55 | 1.99 | 13.0 | 0.651 | 402 | 1.62 | 7.2 | 48.6% | 1183 | 681.2 | 0.0 | 2.4 | -301.5 | -40.2 | -80.4 |
| BTC_CAL | ECM | MT | ii_taker | -68% | -112% | -114% | 14% | -8.3 | -8.6 | -7.7 | 53.8% | 538 | 248 | n/a | -1.3 | 23.74 | -5.1 | 34.9 | 1.3% | 2.6% | 3.1% | 5.1% | -6.5% | -17.6% | -18.8% | 0.23 | 0.17 | 1.99 | -2.94 | 0.14 | -41.8 | -2.092 | 365 | 1.47 | 7.9 | 48.5% | 1074 | 715.3 | -170.4 | 2.4 | -394.1 | -909.2 | -9.0 |
| BTC_CAL | ECM | MT | ii_miss | -2% | -2% | -2% | 2% | -1.5 | -3.5 | -1.8 | 2.1% | 21 | 192 | 54 | -1.3 | 0.71 | -2.3 | 40.8 | 0.1% | 0.2% | 0.3% | 0.5% | -0.7% | -0.8% | -1.1% | 0.38 | 0.33 | 2.09 | -2.18 | 0.51 | -14.1 | -0.707 | 24 | 0.10 | 6.9 | 2.9% | 71 | 42.2 | -1.5 | 0.1 | -22.2 | -31.6 | -5.0 |
| BTC_CAL | ECM | MM | i | 50% | 41% | 41% | 9% | 4.8 | 4.3 | 9.3 | 13.5% | 135 | 120 | 79 | 3.7 | 5.43 | 0.7 | 4.2 | 0.6% | 0.8% | 0.8% | 1.2% | -2.0% | -3.4% | -8.9% | 0.64 | 0.52 | 2.11 | -1.40 | 1.61 | 8.3 | 0.414 | 672 | 2.71 | 1.6 | 17.6% | 1978 | 814.3 | 0.0 | 1.2 | -268.8 | 0.0 | -268.8 |
| BTC_CAL | ECM | MM | ii_taker | -90% | -229% | -232% | 18% | -12.8 | -13.0 | -10.7 | 79.3% | 793 | 248 | n/a | -1.1 | 60.23 | -2.3 | 8.3 | 2.3% | 3.2% | 3.6% | 5.2% | -6.5% | -17.6% | -36.1% | 0.08 | 0.13 | 1.94 | -3.19 | 0.09 | -50.7 | -2.537 | 614 | 2.48 | 1.7 | 17.5% | 1807 | 855.0 | -210.4 | 1.2 | -649.4 | -1523.3 | -30.0 |
| BTC_CAL | ECM | MM | ii_miss | -7% | -7% | -7% | 2% | -3.0 | -4.5 | -3.3 | 4.8% | 48 | 246 | n/a | -1.4 | 3.21 | -2.3 | 23.2 | 0.2% | 0.4% | 0.5% | 0.6% | -0.7% | -1.2% | -1.9% | 0.29 | 0.29 | 1.94 | -2.46 | 0.32 | -23.4 | -1.171 | 40 | 0.16 | 1.6 | 1.1% | 118 | 50.0 | -0.8 | 0.1 | -28.9 | -48.9 | -16.8 |
| BTC_CAL | S | TT | i | -34% | -42% | -42% | 6% | -6.7 | -7.3 | -7.1 | 25.2% | 252 | 247 | n/a | -1.4 | 13.27 | -1.0 | 5.9 | 0.6% | 1.0% | 1.2% | 1.5% | -1.8% | -2.9% | -5.9% | 0.32 | 0.29 | 1.89 | -2.81 | 0.28 | -28.8 | -1.440 | 196 | 0.79 | 24.2 | 79.7% | 577 | 443.3 | 0.0 | 7.9 | -215.6 | -517.9 | 0.0 |
| BTC_CAL | S | MT | i | 58% | 46% | 46% | 10% | 4.7 | 4.3 | 20.7 | 1.6% | 16 | 72 | 3 | 36.1 | 0.60 | 3.8 | 17.8 | 0.3% | 0.4% | 0.4% | 0.5% | -0.6% | -0.5% | -0.8% | 0.53 | 0.64 | 2.64 | -1.45 | 3.20 | 23.1 | 1.157 | 271 | 1.09 | 18.1 | 82.5% | 798 | 590.0 | 0.0 | 8.1 | -203.2 | -27.1 | -54.2 |
| BTC_CAL | S | MT | ii_taker | -47% | -62% | -63% | 9% | -6.7 | -7.1 | -6.6 | 35.0% | 350 | 247 | n/a | -1.3 | 15.01 | -3.8 | 24.2 | 0.8% | 1.8% | 2.2% | 3.1% | -4.3% | -8.4% | -15.8% | 0.31 | 0.25 | 1.94 | -2.85 | 0.23 | -33.1 | -1.657 | 256 | 1.03 | 19.1 | 82.4% | 754 | 597.9 | -111.2 | 8.1 | -276.2 | -637.6 | -6.3 |
| BTC_CAL | S | MT | ii_miss | -1% | -1% | -1% | 1% | -0.8 | -3.6 | -1.1 | 1.3% | 13 | 190 | 18 | -0.8 | 0.56 | 0.2 | 31.4 | 0.0% | 0.2% | 0.3% | 0.4% | -0.5% | -0.5% | -0.6% | 0.42 | 0.38 | 2.02 | -2.14 | 0.66 | -9.6 | -0.480 | 16 | 0.06 | 19.3 | 5.2% | 47 | 35.0 | -3.0 | 0.5 | -14.8 | -21.9 | -3.4 |
| BTC_CAL | S | MM | i | 74% | 56% | 56% | 11% | 5.3 | 4.9 | 27.3 | 1.4% | 14 | 45 | 3 | 54.9 | 0.43 | 3.9 | 18.6 | 0.3% | 0.3% | 0.4% | 0.5% | -0.6% | -0.4% | -0.6% | 0.56 | 0.69 | 2.69 | -1.41 | 4.18 | 28.1 | 1.407 | 271 | 1.09 | 18.1 | 82.5% | 798 | 590.0 | 0.0 | 8.1 | -108.4 | 0.0 | -108.4 |
| BTC_CAL | S | MM | ii_taker | -47% | -62% | -63% | 9% | -6.7 | -7.1 | -6.5 | 35.0% | 350 | 247 | n/a | -1.3 | 14.99 | -3.8 | 24.2 | 0.8% | 1.8% | 2.2% | 3.1% | -4.3% | -8.4% | -15.8% | 0.31 | 0.25 | 1.95 | -2.85 | 0.23 | -33.1 | -1.654 | 256 | 1.03 | 19.1 | 82.4% | 754 | 597.9 | -111.2 | 8.1 | -270.8 | -636.1 | -12.6 |
| BTC_CAL | S | MM | ii_miss | -1% | -1% | -1% | 1% | -0.8 | -3.5 | -1.1 | 1.3% | 13 | 187 | 21 | -0.8 | 0.55 | 0.2 | 31.5 | 0.0% | 0.2% | 0.3% | 0.4% | -0.5% | -0.5% | -0.6% | 0.43 | 0.38 | 2.03 | -2.13 | 0.67 | -9.0 | -0.452 | 16 | 0.06 | 19.3 | 5.2% | 47 | 35.0 | -3.0 | 0.5 | -12.0 | -21.1 | -6.8 |
| CONL_COIN | S | TT | i | 26% | 23% | 23% | 5% | 4.4 | 3.7 | 8.9 | 1.5% | 15 | 15 | n/a | 18.0 | 0.49 | 0.7 | 1.0 | 0.3% | 0.4% | 0.5% | 0.5% | -0.5% | -1.3% | 0.2% | 0.53 | 0.57 | 2.04 | -1.57 | 1.71 | 14.4 | 0.478 | 111 | 1.34 | 2.9 | 16.2% | 981 | 198.0 | 0.0 | 0.4 | -61.3 | -83.9 | 0.0 |
| CONL_COIN | S | MT | i | 183% | 105% | 104% | 10% | 10.3 | 9.9 | 33.1 | 2.9% | 38 | 17 | n/a | 63.0 | 0.76 | 1.0 | 1.3 | 0.4% | 0.5% | 0.7% | 0.7% | -0.7% | -1.2% | -1.2% | 0.70 | 0.60 | 1.75 | -1.28 | 2.07 | 16.3 | 0.543 | 439 | 5.29 | 1.6 | 35.0% | 3875 | 581.8 | 0.0 | 0.1 | -161.9 | -123.1 | -58.5 |
| CONL_COIN | S | MT | ii_taker | -22% | -24% | -24% | 9% | -2.5 | -2.9 | -3.2 | 8.8% | 92 | 39 | n/a | -2.4 | 4.13 | -0.3 | 1.9 | 0.8% | 1.2% | 1.5% | 1.7% | -1.7% | -4.9% | -6.8% | 0.47 | 0.46 | 1.50 | -1.52 | 0.83 | -4.3 | -0.143 | 379 | 4.57 | 1.8 | 34.8% | 3346 | 617.1 | -178.6 | 0.1 | -204.8 | -275.0 | -12.8 |
| CONL_COIN | S | MT | ii_miss | -1% | -1% | -1% | 2% | -0.8 | -2.5 | -1.0 | 0.9% | 9 | 43 | 13 | -1.6 | 0.43 | -0.5 | 9.4 | 0.2% | 0.3% | 0.4% | 0.5% | -0.5% | -0.5% | -0.5% | 0.46 | 0.47 | 1.47 | -1.52 | 0.82 | -4.2 | -0.141 | 26 | 0.31 | 1.4 | 1.9% | 225 | 33.5 | -5.3 | 0.0 | -11.6 | -13.0 | -7.2 |
| CONL_COIN | S | MM | i | 742% | 215% | 213% | 16% | 13.8 | 13.5 | 52.4 | 3.5% | 59 | 13 | n/a | 213.2 | 0.91 | 1.0 | 1.8 | 0.5% | 0.8% | 0.9% | 1.1% | -1.1% | -1.6% | -1.5% | 0.84 | 0.63 | 1.85 | -1.05 | 3.05 | 23.7 | 0.791 | 618 | 7.45 | 1.3 | 41.2% | 5456 | 738.6 | 0.0 | -1.8 | 0.0 | 0.0 | -248.1 |
| CONL_COIN | S | MM | ii_taker | -54% | -78% | -78% | 11% | -6.8 | -7.1 | -7.3 | 16.9% | 171 | 78 | n/a | -3.2 | 7.29 | -0.1 | 0.5 | 1.3% | 1.5% | 1.6% | 1.7% | -1.7% | -5.0% | -10.9% | 0.41 | 0.40 | 1.46 | -1.51 | 0.63 | -10.1 | -0.338 | 524 | 6.31 | 1.5 | 40.8% | 4630 | 793.1 | -272.5 | -1.8 | -271.3 | -371.3 | -53.8 |
| CONL_COIN | S | MM | ii_miss | -8% | -8% | -8% | 3% | -3.0 | -4.4 | -3.5 | 1.9% | 19 | 77 | 39 | -4.0 | 1.00 | -0.8 | 6.4 | 0.3% | 0.4% | 0.4% | 0.5% | -0.5% | -0.8% | -1.0% | 0.35 | 0.36 | 1.43 | -1.56 | 0.51 | -15.4 | -0.512 | 36 | 0.43 | 1.3 | 2.3% | 314 | 40.9 | -6.0 | 0.0 | -9.4 | -12.8 | -30.4 |
| NVDL_NVDA | S | TT | i | 1% | 1% | 1% | 4% | 0.2 | -0.7 | 0.3 | 2.9% | 30 | 70 | n/a | 0.3 | 0.98 | 0.3 | 3.8 | 0.4% | 0.5% | 0.6% | 0.6% | -0.6% | -0.8% | -1.1% | 0.52 | 0.46 | 1.14 | -0.94 | 1.03 | 0.5 | 0.015 | 211 | 1.51 | 2.8 | 17.8% | 1103 | 217.0 | 0.0 | 0.2 | -116.3 | -97.7 | 0.0 |
| NVDL_NVDA | S | MT | i | 24% | 22% | 22% | 4% | 5.1 | 4.3 | 11.6 | 1.1% | 12 | 33 | n/a | 21.5 | 0.40 | 1.5 | 5.3 | 0.3% | 0.4% | 0.4% | 0.5% | -0.5% | -0.4% | -0.4% | 0.68 | 0.59 | 1.23 | -0.82 | 2.18 | 11.8 | 0.394 | 211 | 1.51 | 2.8 | 17.8% | 1103 | 217.0 | 0.0 | 0.2 | -77.6 | -28.2 | -28.2 |
| NVDL_NVDA | S | MT | ii_taker | -10% | -10% | -10% | 3% | -3.1 | -4.2 | -4.1 | 5.2% | 53 | 111 | n/a | -1.9 | 2.21 | 0.7 | 3.3 | 0.3% | 0.4% | 0.4% | 0.5% | -0.5% | -1.2% | -1.9% | 0.40 | 0.35 | 1.12 | -0.94 | 0.64 | -6.5 | -0.217 | 185 | 1.32 | 3.2 | 17.8% | 967 | 228.7 | -81.6 | 0.2 | -99.5 | -81.6 | -6.1 |
| NVDL_NVDA | S | MT | ii_miss | -0% | -0% | -0% | 1% | -0.5 | -5.2 | -0.8 | 0.4% | 4 | 73 | 11 | -0.9 | 0.18 | -0.0 | 30.4 | 0.0% | 0.1% | 0.1% | 0.2% | -0.2% | -0.2% | -0.2% | 0.43 | 0.42 | 1.05 | -0.94 | 0.74 | -3.6 | -0.120 | 13 | 0.09 | 2.7 | 1.0% | 68 | 12.3 | -0.7 | 0.0 | -5.9 | -3.7 | -3.5 |
| NVDL_NVDA | S | MM | i | 42% | 35% | 35% | 6% | 5.9 | 5.3 | 13.8 | 2.4% | 28 | 33 | n/a | 17.8 | 0.73 | 1.2 | 3.5 | 0.3% | 0.5% | 0.5% | 0.7% | -0.9% | -0.6% | -0.9% | 0.64 | 0.57 | 1.06 | -0.76 | 1.85 | 8.3 | 0.278 | 487 | 3.48 | 2.2 | 32.8% | 2548 | 331.0 | 0.0 | 0.1 | 0.0 | 0.0 | -195.5 |
| NVDL_NVDA | S | MM | ii_taker | -45% | -60% | -60% | 7% | -8.6 | -9.1 | -8.1 | 21.5% | 217 | 112 | n/a | -2.1 | 9.57 | -2.3 | 9.2 | 0.8% | 1.3% | 1.4% | 1.9% | -2.3% | -3.6% | -12.1% | 0.33 | 0.24 | 0.97 | -1.03 | 0.30 | -16.5 | -0.552 | 417 | 2.98 | 2.6 | 32.6% | 2182 | 361.5 | -152.5 | 0.1 | -215.5 | -180.9 | -43.4 |
| NVDL_NVDA | S | MM | ii_miss | -5% | -5% | -5% | 1% | -4.0 | -6.9 | -4.2 | 2.1% | 21 | 111 | n/a | -2.4 | 0.95 | -2.4 | 12.6 | 0.1% | 0.2% | 0.3% | 0.3% | -0.4% | -0.6% | -1.1% | 0.25 | 0.24 | 0.95 | -1.20 | 0.24 | -20.5 | -0.685 | 30 | 0.21 | 2.3 | 2.0% | 157 | 21.2 | -2.3 | -0.0 | -7.6 | -6.4 | -25.1 |
| SOXL_SOXX | S | TT | i | 6% | 7% | 6% | 9% | 0.7 | 0.3 | 0.9 | 4.3% | 46 | 60 | n/a | 1.4 | 1.26 | -3.4 | 32.4 | 0.5% | 1.3% | 1.2% | 2.7% | -3.9% | -1.8% | -1.6% | 0.65 | 0.53 | 1.61 | -1.45 | 1.26 | 7.2 | 0.180 | 139 | 0.99 | 3.4 | 14.0% | 726 | 166.5 | 0.0 | -30.4 | -76.6 | -34.5 | 0.0 |
| SOXL_SOXX | S | MT | i | 18% | 17% | 17% | 10% | 1.8 | 1.4 | 2.3 | 4.6% | 51 | 40 | n/a | 4.0 | 1.34 | -2.5 | 23.5 | 0.5% | 1.2% | 1.2% | 2.6% | -3.8% | -1.9% | -1.8% | 0.57 | 0.51 | 1.31 | -1.04 | 1.33 | 6.7 | 0.168 | 394 | 2.81 | 2.6 | 30.4% | 2066 | 299.9 | 0.0 | -30.7 | -54.1 | -29.9 | -119.2 |
| SOXL_SOXX | S | MT | ii_taker | -19% | -21% | -22% | 10% | -2.1 | -2.4 | -2.4 | 9.7% | 99 | 129 | n/a | -2.0 | 3.13 | -3.0 | 25.3 | 0.7% | 1.5% | 1.4% | 2.8% | -4.2% | -2.3% | -4.2% | 0.43 | 0.39 | 1.25 | -1.18 | 0.67 | -9.6 | -0.238 | 340 | 2.43 | 3.0 | 30.3% | 1782 | 331.7 | -95.6 | -30.7 | -179.1 | -80.9 | -25.8 |
| SOXL_SOXX | S | MT | ii_miss | -2% | -2% | -3% | 1% | -1.6 | -4.5 | -2.1 | 1.4% | 14 | 96 | 27 | -1.9 | 0.48 | -1.4 | 20.1 | 0.1% | 0.2% | 0.2% | 0.3% | -0.4% | -0.5% | -0.7% | 0.35 | 0.33 | 1.12 | -1.27 | 0.49 | -16.3 | -0.407 | 23 | 0.16 | 2.7 | 1.8% | 120 | 16.9 | -0.7 | -0.0 | -7.6 | -3.6 | -14.9 |
| SOXL_SOXX | S | MM | i | 35% | 31% | 30% | 12% | 2.6 | 2.3 | 3.7 | 6.7% | 80 | 22 | n/a | 5.3 | 1.73 | -1.9 | 17.0 | 0.7% | 1.5% | 1.2% | 2.7% | -4.2% | -3.0% | -2.0% | 0.61 | 0.52 | 1.21 | -0.95 | 1.38 | 6.9 | 0.171 | 689 | 4.92 | 1.8 | 38.0% | 3603 | 429.0 | 0.0 | -34.5 | 0.0 | 0.0 | -276.4 |
| SOXL_SOXX | S | MM | ii_taker | -41% | -52% | -52% | 12% | -4.4 | -4.7 | -4.9 | 21.3% | 222 | 128 | n/a | -1.9 | 7.63 | -2.0 | 13.4 | 1.1% | 1.8% | 1.7% | 3.0% | -4.2% | -4.9% | -11.1% | 0.39 | 0.35 | 1.15 | -1.16 | 0.55 | -13.6 | -0.338 | 587 | 4.19 | 2.1 | 37.7% | 3067 | 478.0 | -141.8 | -34.5 | -302.6 | -136.2 | -60.6 |
| SOXL_SOXX | S | MM | ii_miss | -7% | -7% | -7% | 2% | -3.6 | -5.6 | -4.1 | 3.1% | 32 | 114 | n/a | -2.2 | 1.16 | -1.5 | 12.3 | 0.2% | 0.3% | 0.4% | 0.4% | -0.5% | -0.8% | -1.6% | 0.26 | 0.26 | 1.20 | -1.28 | 0.30 | -26.3 | -0.656 | 41 | 0.29 | 1.8 | 2.1% | 213 | 26.5 | -0.9 | 0.0 | -10.7 | -4.8 | -34.8 |

### L = 3: CAGR / MaxDD / Calmar at MT (K-fold OOS)

| pair | method | fills | CAGR | MaxDD | Calmar | CPCV CAGR med [p5, p95] | CPCV MaxDD med [p5, p95] |
|---|---|---|---|---|---|---|---|
| PAXG_USDC | ECM | i | 479% | 4.9% | 98.8 | 418% [405%, 483%] | 13.0% [4.6%, 16.7%] |
| PAXG_USDC | ECM | ii_taker | 59% | 16.4% | 3.6 | 26% [-23%, 67%] | 34.2% [14.8%, 41.6%] |
| PAXG_USDC | ECM | ii_miss | 5% | 1.6% | 3.5 | 5% [-2%, 11%] | 2.5% [0.9%, 5.8%] |
| PAXG_USDC | S | i | 135% | 27.7% | 4.9 | 141% [137%, 147%] | 27.3% [26.6%, 27.6%] |
| PAXG_USDC | S | ii_taker | -64% | 58.9% | -1.1 | -64% [-66%, -62%] | 59.3% [57.0%, 61.2%] |
| PAXG_USDC | S | ii_miss | -3% | 5.0% | -0.8 | -3% [-8%, 2%] | 4.9% [2.7%, 8.1%] |
| IBIT_BTC | ECM | i | 295% | 8.6% | 34.3 | 284% [122%, 407%] | 7.1% [6.2%, 8.5%] |
| IBIT_BTC | ECM | ii_taker | 25% | 7.5% | 3.3 | 45% [-21%, 79%] | 8.1% [5.0%, 10.2%] |
| IBIT_BTC | ECM | ii_miss | 2% | 1.7% | 0.9 | 0% [-14%, 20%] | 1.6% [0.6%, 4.0%] |
| IBIT_BTC | S | i | 23% | 16.7% | 1.4 | 31% [13%, 38%] | 16.7% [15.5%, 17.6%] |
| IBIT_BTC | S | ii_taker | -73% | 28.9% | -2.5 | -70% [-77%, -65%] | 27.5% [25.9%, 30.5%] |
| IBIT_BTC | S | ii_miss | -4% | 2.2% | -1.6 | -5% [-16%, 7%] | 2.3% [0.9%, 4.3%] |
| BTC_CAL | ECM | i | 210% | 9.3% | 22.6 | 117% [44%, 125%] | 29.9% [14.1%, 45.6%] |
| BTC_CAL | ECM | ii_taker | -97% | 90.6% | -1.1 | -100% [-100%, -97%] | 97.9% [90.9%, 99.4%] |
| BTC_CAL | ECM | ii_miss | -7% | 6.2% | -1.3 | -16% [-26%, -5%] | 11.8% [5.1%, 18.8%] |
| BTC_CAL | S | i | 282% | 4.8% | 59.4 | 163% [141%, 392%] | 4.2% [4.0%, 4.8%] |
| BTC_CAL | S | ii_taker | -85% | 73.2% | -1.2 | -77% [-93%, -72%] | 64.1% [57.7%, 83.4%] |
| BTC_CAL | S | ii_miss | -3% | 4.0% | -0.8 | -3% [-10%, 5%] | 3.7% [1.5%, 7.7%] |
| CONL_COIN | S | i | 2090% | 8.5% | 245.2 | 1178% [786%, 4522%] | 20.1% [12.2%, 21.2%] |
| CONL_COIN | S | ii_taker | -53% | 24.5% | -2.1 | -84% [-95%, -49%] | 37.6% [20.7%, 50.9%] |
| CONL_COIN | S | ii_miss | -4% | 2.8% | -1.6 | -9% [-26%, 16%] | 3.7% [1.4%, 7.2%] |
| NVDL_NVDA | S | i | 90% | 3.4% | 26.7 | 91% [82%, 98%] | 3.9% [2.4%, 4.3%] |
| NVDL_NVDA | S | ii_taker | -27% | 14.9% | -1.8 | -33% [-41%, -21%] | 17.4% [13.2%, 20.3%] |
| NVDL_NVDA | S | ii_miss | -1% | 1.3% | -0.9 | -1% [-7%, 5%] | 1.4% [0.4%, 3.0%] |
| SOXL_SOXX | S | i | 60% | 13.2% | 4.6 | 4% [-5%, 64%] | 24.9% [11.5%, 26.2%] |
| SOXL_SOXX | S | ii_taker | -49% | 27.3% | -1.8 | -75% [-85%, -10%] | 44.6% [13.2%, 53.3%] |
| SOXL_SOXX | S | ii_miss | -7% | 4.2% | -1.9 | -12% [-26%, 3%] | 6.1% [0.6%, 11.6%] |

### CPCV path distribution at MT, L = 1 (5 paths; ii: 5 paths x 100 simulations)

| pair | method | fills | Sharpe med [p5, p95] | CAGR med [p5, p95] | MaxDD med [p5, p95] | Calmar med [p5, p95] | PBO (MT) |
|---|---|---|---|---|---|---|---|
| PAXG_USDC | ECM | i | 9.4 [8.8, 10.7] | 73.8% [72.4%, 80.7%] | 4.5% [1.5%, 5.8%] | 16.5 [12.6, 53.8] | 0.13 |
| PAXG_USDC | ECM | ii_taker | 1.5 [-1.5, 4.0] | 8.2% [-8.1%, 18.9%] | 12.9% [5.2%, 16.3%] | 0.6 [-0.5, 3.5] | 0.13 |
| PAXG_USDC | ECM | ii_miss | 1.4 [-0.5, 3.1] | 1.6% [-0.6%, 3.6%] | 0.8% [0.3%, 2.0%] | 1.9 [-0.3, 9.6] | 0.13 |
| PAXG_USDC | S | i | 4.8 [4.6, 5.1] | 34.6% [34.0%, 35.7%] | 10.0% [9.7%, 10.1%] | 3.5 [3.4, 3.7] | 0.00 |
| PAXG_USDC | S | ii_taker | -5.4 [-5.7, -5.0] | -28.5% [-29.9%, -27.0%] | 25.6% [24.2%, 26.8%] | -1.1 [-1.1, -1.1] | 0.00 |
| PAXG_USDC | S | ii_miss | -1.0 [-2.6, 0.5] | -1.1% [-2.9%, 0.6%] | 1.6% [0.9%, 2.8%] | -0.7 [-1.1, 0.6] | 0.00 |
| IBIT_BTC | ECM | i | 5.2 [3.3, 6.6] | 57.8% [30.8%, 73.1%] | 2.4% [2.1%, 2.9%] | 19.2 [12.3, 34.9] | 0.07 |
| IBIT_BTC | ECM | ii_taker | 2.0 [-1.2, 2.9] | 13.6% [-7.1%, 22.0%] | 2.8% [1.7%, 3.5%] | 4.7 [-2.3, 11.3] | 0.07 |
| IBIT_BTC | ECM | ii_miss | 0.0 [-3.7, 3.5] | 0.0% [-5.0%, 6.2%] | 0.5% [0.2%, 1.3%] | 0.1 [-4.3, 25.8] | 0.07 |
| IBIT_BTC | S | i | 1.1 [0.6, 1.3] | 10.4% [5.1%, 12.3%] | 5.8% [5.4%, 6.2%] | 1.9 [0.8, 2.2] | 0.00 |
| IBIT_BTC | S | ii_taker | -4.9 [-6.7, -4.0] | -32.8% [-38.6%, -29.3%] | 10.0% [9.4%, 11.3%] | -3.2 [-3.5, -3.0] | 0.00 |
| IBIT_BTC | S | ii_miss | -1.6 [-5.4, 1.7] | -1.8% [-5.5%, 2.4%] | 0.8% [0.3%, 1.4%] | -2.4 [-4.3, 5.8] | 0.00 |
| BTC_CAL | ECM | i | 2.8 [1.4, 3.3] | 30.7% [13.4%, 32.2%] | 11.1% [4.9%, 18.3%] | 2.9 [0.8, 6.4] | 0.53 |
| BTC_CAL | ECM | ii_taker | -12.3 [-13.6, -8.0] | -84.6% [-91.3%, -68.4%] | 72.0% [54.3%, 81.0%] | -1.2 [-1.3, -1.1] | 0.53 |
| BTC_CAL | ECM | ii_miss | -2.8 [-4.5, -0.9] | -5.4% [-9.3%, -1.5%] | 4.1% [1.7%, 6.7%] | -1.4 [-1.5, -0.8] | 0.53 |
| BTC_CAL | S | i | 4.7 [4.0, 6.0] | 38.9% [34.8%, 70.7%] | 1.4% [1.3%, 1.6%] | 27.8 [26.0, 44.4] | 0.00 |
| BTC_CAL | S | ii_taker | -5.9 [-6.8, -4.8] | -38.5% [-57.3%, -34.1%] | 28.5% [24.7%, 44.0%] | -1.3 [-1.4, -1.3] | 0.00 |
| BTC_CAL | S | ii_miss | -0.7 [-2.5, 1.1] | -0.9% [-3.5%, 1.7%] | 1.3% [0.5%, 2.6%] | -0.7 [-1.5, 2.6] | 0.00 |
| CONL_COIN | S | i | 7.7 [6.7, 8.8] | 137.7% [109.2%, 264.0%] | 7.1% [4.2%, 7.6%] | 29.7 [15.5, 36.8] | 0.27 |
| CONL_COIN | S | ii_taker | -5.6 [-7.7, -2.4] | -45.5% [-63.1%, -19.3%] | 14.4% [7.4%, 20.8%] | -3.1 [-3.3, -2.5] | 0.27 |
| CONL_COIN | S | ii_miss | -1.4 [-4.2, 2.1] | -3.0% [-9.5%, 5.1%] | 1.2% [0.5%, 2.4%] | -2.6 [-4.3, 6.9] | 0.27 |
| NVDL_NVDA | S | i | 4.8 [4.4, 5.2] | 24.4% [22.4%, 25.8%] | 1.3% [0.8%, 1.4%] | 18.6 [16.0, 32.3] | 0.00 |
| NVDL_NVDA | S | ii_taker | -3.7 [-4.7, -2.1] | -12.4% [-15.9%, -7.3%] | 6.1% [4.6%, 7.2%] | -2.0 [-2.2, -1.6] | 0.00 |
| NVDL_NVDA | S | ii_miss | -0.2 [-2.8, 1.9] | -0.2% [-2.3%, 1.8%] | 0.5% [0.1%, 1.0%] | -0.4 [-2.6, 9.4] | 0.00 |
| SOXL_SOXX | S | i | 0.3 [0.0, 2.0] | 2.5% [-0.5%, 19.0%] | 9.0% [3.8%, 9.5%] | 0.3 [-0.0, 5.0] | 0.60 |
| SOXL_SOXX | S | ii_taker | -3.9 [-5.3, -0.3] | -36.0% [-45.7%, -2.6%] | 17.5% [4.4%, 22.0%] | -2.1 [-2.1, -0.6] | 0.60 |
| SOXL_SOXX | S | ii_miss | -2.6 [-5.6, 1.1] | -4.3% [-9.5%, 0.9%] | 2.1% [0.2%, 4.0%] | -2.2 [-2.6, 2.9] | 0.60 |

### Cost and fill break-evens, rolling 30-day Sharpe, deflated Sharpe

DSR: config = all trials across SPREADS2 + ECMDTW + this (cross-pair V[SR]); pairvar = same N, within-pair V[SR].

| pair | method | hedge abs | break-even bp/fill | MT avg bp/fill | break-even f (ii taker) | break-even f (ii miss) | mean bp/day at f 6% (taker / miss) | rolling-30 Sharpe med / min / %>0 (i) | (ii taker) | DSR i (config / cell / pairvar) | DSR ii (config / pairvar) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PAXG_USDC | ECM | 1.00 | 9.8 | 5.2 | 0.00 | 0.00 | 8.7 / 1.1 | 13.9 / -9.3 / 0.95 | 7.7 / -11.0 / 0.77 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 |
| PAXG_USDC | S | 1.00 | 6.5 | 5.2 | 0.88 | 0.78 | -18.2 / -0.6 | 9.0 / -11.5 / 0.86 | -2.4 / -22.7 / 0.26 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 |
| IBIT_BTC | ECM | 1.00 | 6.2 | 4.2 | 0.00 | 0.00 | 4.6 / 0.0 | 7.0 / -3.1 / 0.87 | 1.7 / -3.5 / 0.76 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 |
| IBIT_BTC | S | 1.00 | 4.6 | 4.2 | n/a | n/a | -23.4 / -1.0 | 2.1 / -8.9 / 0.61 | -5.0 / -10.8 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 |
| BTC_CAL | ECM | 1.00 | 8.5 | 5.2 | 0.83 | 0.66 | -61.7 / -1.6 | 6.9 / -4.4 / 0.92 | -10.8 / -24.1 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 |
| BTC_CAL | S | 1.00 | 11.0 | 5.2 | 0.65 | 0.33 | -34.2 / -0.5 | 2.3 / -6.6 / 0.71 | -9.4 / -15.9 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 |
| CONL_COIN | S | 2.00 | 6.6 | 3.9 | 0.53 | 0.44 | -19.5 / -0.9 | 15.3 / 5.1 / 1.00 | -1.4 / -8.8 / 0.30 | 0.00 / 0.00 / 0.30 | 0.00 / 0.00 |
| NVDL_NVDA | S | 2.00 | 5.1 | 3.2 | n/a | n/a | -8.6 / -0.2 | 6.6 / -3.3 / 0.95 | -2.2 / -11.8 / 0.11 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 |
| SOXL_SOXX | S | 3.01 | 3.4 | 2.6 | n/a | n/a | -23.5 / -3.2 | 5.3 / -4.9 / 0.86 | -0.3 / -11.5 / 0.40 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 |

### Capacity (scenario i, MT; IX impact law on the taker (deep) leg; thin-leg queue share = maker notional / median L1)

| pair | leg-A $ | deep $ | thin $ | method | deep taker impact bp | Sharpe | CAGR (L 1) | $/day | thin queue share | thin taker impact bp |
|---|---|---|---|---|---|---|---|---|---|---|
| PAXG_USDC | 16 | 16 | 16 | ECM | 0.2 | 10.5 | 78% | 0.05 | 0.06 | 1.0 |
| PAXG_USDC | 16 | 16 | 16 | S | 0.2 | 4.3 | 31% | 0.02 | 0.06 | 1.0 |
| PAXG_USDC | 500 | 500 | 500 | ECM | 0.9 | 9.9 | 70% | 1.46 | 1.99 | 5.7 |
| PAXG_USDC | 500 | 500 | 500 | S | 0.9 | 2.9 | 20% | 0.50 | 1.99 | 5.7 |
| PAXG_USDC | 10000 | 10000 | 10000 | ECM | 4.1 | 6.6 | 38% | 17.75 | 39.85 | 25.3 |
| PAXG_USDC | 10000 | 10000 | 10000 | S | 4.1 | -2.6 | -18% | -10.56 | 39.85 | 25.3 |
| PAXG_USDC | 100000 | 100000 | 100000 | ECM | 13.0 | -4.7 | -23% | -139.50 | 398.50 | 162.0 |
| PAXG_USDC | 100000 | 100000 | 100000 | S | 13.0 | -11.2 | -71% | -679.39 | 398.50 | 162.0 |
| IBIT_BTC | 16 | 16 | 16 | ECM | 0.0 | 5.5 | 59% | 0.04 | 0.01 | 1.8 |
| IBIT_BTC | 16 | 16 | 16 | S | 0.0 | 0.8 | 8% | 0.01 | 0.01 | 1.8 |
| IBIT_BTC | 500 | 500 | 500 | ECM | 0.1 | 5.4 | 58% | 1.26 | 0.21 | 9.9 |
| IBIT_BTC | 500 | 500 | 500 | S | 0.1 | 0.8 | 7% | 0.20 | 0.21 | 9.9 |
| IBIT_BTC | 10000 | 10000 | 10000 | ECM | 0.3 | 5.1 | 54% | 23.77 | 4.21 | 44.3 |
| IBIT_BTC | 10000 | 10000 | 10000 | S | 0.3 | 0.5 | 4% | 2.49 | 4.21 | 44.3 |
| IBIT_BTC | 100000 | 100000 | 100000 | ECM | 3.0 | 1.5 | 12% | 63.84 | 42.15 | 140.0 |
| IBIT_BTC | 100000 | 100000 | 100000 | S | 3.0 | -2.8 | -25% | -158.01 | 42.15 | 140.0 |
| BTC_CAL | 16 | 16 | 16 | ECM | 0.0 | 5.5 | 46% | 0.03 | 0.17 | 2.5 |
| BTC_CAL | 16 | 16 | 16 | S | 0.0 | 4.7 | 58% | 0.04 | 0.17 | 2.5 |
| BTC_CAL | 500 | 500 | 500 | ECM | 0.1 | 5.5 | 46% | 1.04 | 5.23 | 13.8 |
| BTC_CAL | 500 | 500 | 500 | S | 0.1 | 4.7 | 57% | 1.26 | 5.23 | 13.8 |
| BTC_CAL | 10000 | 10000 | 10000 | ECM | 0.3 | 5.3 | 44% | 20.12 | 104.55 | 61.8 |
| BTC_CAL | 10000 | 10000 | 10000 | S | 0.3 | 4.6 | 56% | 24.64 | 104.55 | 61.8 |
| BTC_CAL | 100000 | 100000 | 100000 | ECM | 3.0 | 3.1 | 23% | 114.29 | 1045.52 | 195.3 |
| BTC_CAL | 100000 | 100000 | 100000 | S | 3.0 | 3.8 | 40% | 187.74 | 1045.52 | 195.3 |
| CONL_COIN | 16 | 32 | 16 | S | 1.0 | 7.9 | 118% | 0.10 | 0.06 | 3.3 |
| CONL_COIN | 333 | 667 | 333 | S | 4.6 | -1.5 | -14% | -0.41 | 1.30 | 15.2 |
| CONL_COIN | 10000 | 20032 | 10000 | S | 25.3 | -21.3 | -100% | -453.64 | 38.93 | 83.3 |
| CONL_COIN | 100000 | 200319 | 100000 | S | 80.1 | -24.2 | -100% | -16210.25 | 389.34 | 808.4 |
| NVDL_NVDA | 16 | 32 | 16 | S | 0.1 | 4.9 | 23% | 0.03 | 0.15 | 2.8 |
| NVDL_NVDA | 334 | 666 | 334 | S | 0.6 | 4.1 | 19% | 0.47 | 3.21 | 12.6 |
| NVDL_NVDA | 10000 | 19971 | 10000 | S | 3.3 | -0.6 | -3% | -2.16 | 96.31 | 69.0 |
| NVDL_NVDA | 100000 | 199713 | 100000 | S | 10.5 | -9.3 | -43% | -453.56 | 963.10 | 218.1 |
| SOXL_SOXX | 16 | 16 | 48 | S | 0.1 | 1.7 | 18% | 0.03 | 2.81 | 2.0 |
| SOXL_SOXX | 250 | 250 | 750 | S | 0.3 | 1.6 | 16% | 0.42 | 43.87 | 8.0 |
| SOXL_SOXX | 10000 | 10000 | 30066 | S | 2.2 | 0.6 | 6% | 6.64 | 1757.85 | 50.9 |
| SOXL_SOXX | 100000 | 100000 | 300665 | S | 6.9 | -1.8 | -17% | -198.91 | 17578.52 | 161.1 |

### Book (picks: {'PAXG_USDC': 'ECM', 'IBIT_BTC': 'ECM', 'BTC_CAL': 'S', 'CONL_COIN': 'S', 'NVDL_NVDA': 'S'}; inverse 30-day vol, min 10 days, shifted one day (past-only), over the sleeves live that day)

| fills | L | CAGR | vol | Sharpe | Sortino | MaxDD | Calmar | Ulcer | VaR99 | worst week | div. ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i | 1 | 44% | 4% | 10.1 | 35.1 | 1.2% | 36.4 | 0.37 | 0.2% | -1.1% | 2.96 |
| i | 3 | 196% | 11% | 10.1 | 35.1 | 3.6% | 54.8 | 1.10 | 0.6% | -3.2% | 2.96 |
| ii_taker | 1 | -7% | 3% | -2.2 | -2.8 | 6.3% | -1.2 | 2.82 | 0.6% | -2.4% | 2.57 |
| ii_taker | 3 | -21% | 10% | -2.2 | -2.8 | 18.0% | -1.2 | 8.35 | 1.8% | -7.0% | 2.57 |
| ii_miss | 1 | 1% | 1% | 0.9 | 1.5 | 0.5% | 1.4 | 0.20 | 0.1% | -0.3% | 2.71 |
| ii_miss | 3 | 2% | 2% | 0.9 | 1.5 | 1.5% | 1.4 | 0.61 | 0.4% | -0.8% | 2.71 |

Correlation of daily P&L (scenario i, MT):

| | PAXG_USDC:ECM | IBIT_BTC:ECM | BTC_CAL:ECM | CONL_COIN:S | NVDL_NVDA:S | SOXL_SOXX:S | BOOK | SPEC_A |
|---|---|---|---|---|---|---|---|---|
| PAXG_USDC:ECM | 1.00 | -0.14 | -0.09 | -0.06 | -0.03 | 0.02 | 0.65 | -0.01 |
| IBIT_BTC:ECM | -0.14 | 1.00 | -0.05 | 0.02 | 0.05 | 0.35 | 0.10 | 0.08 |
| BTC_CAL:ECM | -0.09 | -0.05 | 1.00 | -0.07 | -0.09 | 0.04 | 0.13 | 0.07 |
| CONL_COIN:S | -0.06 | 0.02 | -0.07 | 1.00 | 0.01 | 0.13 | 0.35 | -0.08 |
| NVDL_NVDA:S | -0.03 | 0.05 | -0.09 | 0.01 | 1.00 | 0.20 | 0.35 | -0.06 |
| SOXL_SOXX:S | 0.02 | 0.35 | 0.04 | 0.13 | 0.20 | 1.00 | 0.14 | -0.05 |
| BOOK | 0.65 | 0.10 | 0.13 | 0.35 | 0.35 | 0.14 | 1.00 | -0.02 |
| SPEC_A | -0.01 | 0.08 | 0.07 | -0.08 | -0.06 | -0.05 | -0.02 | 1.00 |
