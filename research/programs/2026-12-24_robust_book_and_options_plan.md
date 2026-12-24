# Robust strategy book and options research plan (2026-12-24)

Written by the desk after the user asked, on 2026-12-24, two things: which tested strategies proved robust, and what to test next, with crypto options included. This document is the list. Each item becomes a registered block before any statistic (docs/RESEARCH_PROTOCOL.md, §3a book-candidate tier at p < 0.15). Live limits stay hard, and options remain unauthorised live.

## 1. What held up

"Robust" here means positive across independent implementations, positive in the holdout, and per-asset passes above chance.

| Family | Evidence | Caveats |
|---|---|---|
| **Crypto trend** (spec A zoo_ew per coin, TRB HRP 4h, OPTX perp trend, VOLTF-gated) | WS16 recomputed IS +0.35 R / HO +0.46 R per trade; 9/23 coins pass p < 0.15 (binomial p 0.004; BTC, ETH, AVAX, SOL, ENA, SUI keep the HO sign); daily Sharpe 0.6–0.8, HO 1.4 across four implementations | The streams are one bet (correlation 0.97). Gains concentrate in 2023–24; universe survivorship; recent forward stream mean −1.0 R on 3 closed trades |
| **Futures trend** (TRENDSR V11: EWMAC + XS 256d, Carver sizing, 46 markets) | Sharpe 0.57 (t 2.4–2.7), 2005–2026, every decade positive, HO 0.77; 13/46 instruments pass p < 0.15 (binomial p 0.015) | Post-hoc pick (1 of 13 variants, DSR 0.24). No carry data; 17 markets missing. Forward H-TRENDSR-F1 runs |
| **Funding / cash-and-carry** (CARRY frozen cell) | IS Sharpe 2.5 with a real hedge; cuts the book's max DD from −29 % to −17 % | Flat in the HO (no positions); capacity limited |
| **Vol forecasting** (RVX Binance-1m ridge, ACFR regime-rough 24h, HAR) | Beats the incumbent out of sample (RVX HO; ACFR 24h HO −10 % QLIKE, t −3.5) | A risk input, not a strategy. No decision test passed yet (spec A stops, MODX 3b/3c) |
| **Crowding / positioning as tail information** (RELX-16, COTX tails) | Improves CVaR; stretched positioning widens both tails | Not a direction signal |

What did not hold up:

- direction forecasts from ML / state-space / HMM / classifiers;
- COTX direction;
- level geometry and reflexivity;
- external strategies (XVB, XBWB, the full TRENDSR blend);
- short vol at taker costs (OPTX, VOLX);
- spec A outside crypto (XTA).

The cross-family correlation is about 0.08: crypto trend and futures/ETF trend are two nearly independent clusters.

## 2. Book v1 proposal (paper first)

**Sleeves, at equal risk per cluster:**

- crypto trend: spec A per coin on the six HO-consistent coins, plus TRB HRP 4h;
- futures trend V11;
- carry cell.

**Overlays, which can only cut size (≤ 1):**

- shadow risk inputs v1 (scale multiplier, crowding);
- the RVX / ACFR sigma as information.

**Steps:**

1. Freeze the spec and code hash.
2. Run it as a paper book (it overlaps H-BOOKX-F1-P / F2 already running).
3. Set kill rules: mean < −0.3 R over the first 100 trades, or book drawdown > 2× the backtest p95.
4. Read at 26 weeks.
5. Live only after the user approves, inside the existing limits.
6. Package it for the server per server-deployment-plan.

**Nuances to manage:**

- one-bet crypto clustering (cap the cluster's risk);
- concentration in 2023–24 (judge per year);
- survivorship (point-in-time universe going forward);
- costs at the real venue (maker / taker measured);
- hindsight: the honest walk-forward book was Sharpe 0.40; static books are optimistic.

## 3. Options research list (crypto, Deribit; research / paper only)

Data:

- We have Deribit SVI surfaces from 2020 and BTC prints (OPTX/VOLX). ETH is modelled. Far-OTM strikes rarely print.
- A fuller trade / quote history (e.g. Tardis-style tick data) is a paid, user-led decision.
- The Deribit public trade history per instrument is free but slow.

**O1. VRP timing with our validated vol forecasters.** Sell or buy short-dated straddles and strangles only when implied minus forecast RV (RVX M2 / ACFR 24h / HAR) crosses a threshold. This is the use the forecasters were built for. ACFR-12 failed with a weak 168h forecast.

**O2. Short vol with maker execution.** OPTX found a gross edge eaten by taker hedges. Test maker-fill assumptions on the recorded L2 and the hedge frequency (daily / delta-band / gamma-scaled).

**O3. Term structure.**

- Front vs back IV (calendar spreads), using log(IV_front / IV_back) as the spread.
- DVOL term-structure mean reversion.

**O4. Skew.** Risk reversals when the 25Δ skew is extreme versus its history and realised skew.

**O5. Cross-asset vol.**

- log(IV_ETH / IV_BTC) relative value: a dispersion-lite trade, vega-neutral.
- BTC options vs BTC-proxy equity vol (MSTR / COIN) where data exist.

**O6. Event vol.**

- Long or short straddles into FOMC / CPI / PCE and big expiries.
- Does implied price the move? Use the calendar files in research/calendar.

**O7. Expiry microstructure.**

- Pin / max-pain into the Friday 08:00 UTC and quarterly expiries.
- Gamma-flip behaviour.
- Weekend theta (sell Friday, buy back Monday).

**O8. Convex trend, revisited.** OPTX-4 lost to perps. New variants:

- call / put spreads instead of outright options (cheaper premium);
- shorter DTE;
- delta-targeted sizing;
- options only when IV is below the forecast.

**O9. Tail-hedge overlay for the trend book.** Does a systematic put-spread or backspread programme cut book drawdown more cheaply than reducing size?

**O10. Structured income.** Covered calls and cash-secured puts on BTC / ETH vs buy-and-hold, and ratio / broken-wing variants. XBWB failed at the posted parameters; run a declared delta / DTE grid.

**O11. Complex multi-leg structures.** Iron condors, butterflies, calendars, diagonals, jade lizards and ratio spreads, each with:

- a declared delta / DTE / exit grid;
- real fills: spread, fees, the 12.5 % fee cap;
- margin reported as information.

## 4. "Strange rules that work" (rule mining with guardrails)

**Generate large families of simple, mechanical rules:**

- time-of-day and day-of-week;
- funding-settlement minutes;
- expiry-week effects;
- CME open / close gaps;
- month / quarter-end flows;
- round-number touches;
- liquidation-burst aftermaths;
- weekend vs weekday;
- the US cash open / close in crypto.

**Guardrails:**

- Register each family with its full grid before computing.
- Control false discoveries across the family (Benjamini-Hochberg q 0.10 and Romano-Wolf).
- Require the same sign in walk-forward and holdout, and in at least two venues or assets where possible.
- Keep a plausibility note for every survivor, written after the test and labelled as such.
- Survivors join the §3a book-candidate pool and are judged by their marginal contribution to the book, never alone.

## 5. Order of work

1. Book v1 spec + documentation + paper registration (freeze).
2. Options data audit, then O1 + O2 + O3 + O5 (they reuse the validated vol forecasters and the OPTX engine).
3. Strange-rule mining, family 1: calendar / time-of-day / expiry effects in crypto perps.
4. O6–O11 in a second options wave.
