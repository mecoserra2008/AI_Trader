# COSTAUD premise step D-COSTAUD-P (2026-12-29)

Charter v3 PS-1: comparators from live code, the tier proxy, counts and mechanics only. Run before the block COSTAUD registration.
No slip, fill-cost or fill-rate statistic on the test window (2026-11-07 .. 12-28) was computed. Code: `src/ai_trader/research/costaud/`
(`build`, `measure --counts`, `premise`). Outputs: `scratchpad/costaud/out/premise_*.json` (not committed).

## (a) Comparators from live code

| number | where | reproduced |
|---|---|---|
| market-leg slippage 2.0 bp, crypto and TradFi, no symbol overrides | config/fees.yaml:18, :22; risk.yaml costs | yes |
| taker / maker 5.5 / 2.0 (crypto), 2.75 / 0 (TradFi); exit = taker + slippage (7.5 / 4.75 bp) | fees.yaml; crates/at-risk/src/fees.rs:28-31 | yes |
| peg slip 1.3 bp, window 15 min (live and paper) | risk.yaml live_small.entry, paper_entry; fees.rs:40-42 | yes |
| tiers: rank <= 10 / 50 / any; turnover >= 100M / 20M / 3M; spread <= 3 / 10 / 30 bp; cap 200 / 100 / 50 USD; stop slip 10 / 25 / 60 bp | risk.yaml live_small.tiers; live.rs tier_for | yes; at-risk tests `project_fee_file_loads_with_the_agreed_schedule` and `tiers_from_rank_and_turnover` pass; the Python port matches every Rust case |

What the numbers mean in live code (these shape the registration):
- The 2 bp is charged on every market leg in E[R] (intent.rs) **and** sits inside the live sizing budget at the stop (live.rs `risk_to_stop`: s x (taker + slippage)). The tier stop slip enters only `max_loss`, the 2 USD cap check.
- The tier rule runs at the decision. It uses the venue's 24 h turnover rank among **all** Trading USDT linear perps and the instantaneous REST touch spread (atx live `ranks()` / `facts()`). It applies to TradFi perps too: the live account traded TSLAUSDT as "illiquid".
- Live stops trigger on **MarkPrice**. flow_3s has no mark price, so the stop arm uses H-WS10-3's trade-through trigger, with a mid-through trigger as robustness.
- The live account's own records (`data/live/state.json`, seen): 13 closed trades and 2 stop exits. BTCUSDT (liquid, 2026-11-20) slipped 3.0 bp. TSLAUSDT ("illiquid", 2026-12-07 11:46 UTC = 06:46 ET pre-market) slipped **132.9 bp**, above its 60 bp budget. n = 2 is an anecdote.

## (b) Tier proxy

flow_3s only covers the collected perps. The proxy ranks each perp's previous-day turnover among the collected linear perps. To check it, I rebuilt the venue rank among all 502 Bybit crypto USDT perps, from the altwk 15-minute klines plus the collected TradFi perps, on 23 days (11-07 .. 12-17).

- 3,131 crypto symbol-days were compared.
- Flow turnover against kline turnover: median log ratio -0.001.
- rank <= 10: the proxy and the venue rank agree on 99.6 % of symbol-days.
- rank <= 50: they agree on 95.2 %. The proxy puts 145 extra symbol-days in the top 50, but most of those fail the 20M turnover rule anyway.
- The rank and turnover part of the tier rule agrees on **97.7 %** of symbol-days.
- **The proxy is kept.** It is disclosed, and no redesign is needed.

## (c) Counts

**Crypto decisions** (15-minute grid, usable decision candle, tier from the previous day's rank and turnover plus the decision spread):

| tier | Part A: decisions / perps / days | Part B: decisions / perps / days |
|---|---|---|
| liquid | 3,168 / 9 / 9 | 13,198 / 12 / 25 |
| mid | 8,371 / 34 / 9 | 38,712 / 57 / 25 |
| illiquid | 15,545 / 52 / 9 | 105,993 / 133 / 25 |
| none | 43,627 | 275,791 (mostly turnover < 3M USD: 250,664) |

- Part A has only **9 tiered days**, because a tier needs the previous day at least 50 % covered and November had collector gaps.
- Its clustered tests therefore run on df = 8.

**TradFi:** 37 perps (stocks, ETFs, XAU / XAG / CL / BZ, EURUSD / USDJPY).

| session | Part A: decisions / days | Part B: decisions / days |
|---|---|---|
| us_cash | 2,316 / 6 | 13,493 / 17 |
| extended | 5,624 / 16 | 20,541 / 21 |
| closed_weekday | 14,800 / 17 | 22,524 / 22 |
| weekend | 15,996 / 10 UTC days (about 4 weekends) | 27,053 / 12 (4 weekends) |

**TradFi coverage is adequate.** AUD-TFSLIP is not data-blocked.

**Stop triggers** (k = 1, 2, 4 sigma_1h, trade-through, within 24 h and before a gap):

| tier | Part A | Part B |
|---|---|---|
| mid | 21,270 | 134,830 |
| illiquid | 36,973 | 365,058 |
| TradFi | 84,524 | 310,242 |

These are far above the 2,000 per tier and part the p99 arm needs.

**TRT-PEG:** 67 crypto perps have at least 60 pegs at 4 h closes in each part (9,174 pegs in A, 54,238 in B).

## (d) Metric sanity

188.1 M usable candles:
- zero or null spreads: 0;
- missing or zero depth within 25 bp: 0.25 %;
- book span < 25 bp (depth truncated, so the walk is overstated): 2.4 %;
- no trade in the candle: 70 % (the stop trigger needs a print; the mid-trigger robustness covers this).

## (e) Pilot SE (partial 2026-12-29, 00:00-06:00 UTC, outside the window)

The SD of per-symbol mean taker slip was 1.28 bp in the mid tier (15 perps) and 2.69 bp in the illiquid tier (57 perps).

The per-part SE, with the day component taken as equal to the symbol component, is about 0.47 / 0.50 bp. That puts the MDE (one-sided 5 %, power 80 %) at about **1.2 bp** per tier and part.

This is an upper bound: 6 hours of one day stand in for 9 or 25 days.
