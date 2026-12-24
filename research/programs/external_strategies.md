# External strategy ideas: intake log

Strategies the user brings from outside: posts, sites, papers. Each one is transcribed here as published, **before any test**. Then a research block registers it in `research/hypotheses.yaml` and tests it like our own ideas.

Every entry states:

- the source;
- the rules, quoted or close to quoted;
- the claims made;
- what is ambiguous;
- the test plan status.

Published equity curves and claims count as "seen" when a block is registered.

---

## X1. Nasdaq intraday volatility breakout (Petr Podhajsky, LinkedIn post, ~2025-12)

Source: LinkedIn post by Petr Podhajsky ("Systematic Trading, Research & Automation | 25+ years"). The user shared it as a screenshot on 2026-12-22.

**Rules, as posted ("the basic version I use"):**

1. Calculate the daily ATR.
2. Next day, set levels at today's open ± x·ATR.
3. Go long above the upper level and short below the lower level, with a small stop.
4. Exit at the end of the day. "Most trades are scratches or small losses, the outliers pay for the rest."

**Instruments:** QQQ, or MNQ/NQ futures.

**Variants the author suggests:**

- the overnight gap as a directional bias;
- a VIX-at-open filter;
- trade only when volatility is elevated;
- tinker with x, the timeframe and session filters, "but keep it simple".

**Rationale given:** "intraday trends often start with range expansion away from the open, and ATR scales the setup to the current regime."

**Claims:** none quantitative in this post.

**Ambiguities to fix at registration:**

- the ATR length;
- the value of x;
- the stop size ("small": in ATR or in % terms);
- whether both sides can trigger on the same day (a reversal after a stop);
- the bar used to detect the break (1m, 5m or 15m);
- the "open": RTH 09:30 ET for QQQ / NQ; for 24h markets it is defined per market.

**Related literature and priors (to disclose):**

- Zarattini, Aziz and Barbon, "Beat the Market: An Effective Intraday Momentum Strategy" (noise-area breakout on SPY);
- Zarattini and Aziz, opening-range breakout on QQQ / TQQQ;
- our R-BOS-1 / VBOS breakout studies and the R-PX-4 level results.

**Test plan:**

- **Assets:** QQQ / NQ intraday, the same as the author's, then other instruments: ES/IVV proxies (never SPY), Bybit crypto perps (BTC, ETH, majors) and Bybit TradFi perps.
- **Costs:** realistic per instrument, i.e. commissions, spread and slippage on the stop fills.
- **Status:** registered in block XVB (see below).

## X2. SPX put broken-wing butterfly (Petr Podhajsky, LinkedIn post, ~2026-12-15)

Source: LinkedIn post by Petr Podhajsky. The user shared it as a screenshot on 2026-12-22.

**Rules, as posted:**

- **Underlying:** SPX index options.
- **Expiry:** at least 100 days to expiration; all legs have the same expiry.
- **Structure:** sell two 20-delta puts, buy one 30-delta put and buy one 5-delta put.
- **Exits:**
  - take profit intraday at 30% of the opening credit;
  - stop when the loss equals the full credit;
  - hold for at most 10 days.

**Claims (backtest):**

- about 20%/yr compounded after fees;
- 17% max drawdown;
- Sharpe 1.32;
- the equity curve shown runs from about $150k to $1.3M.

The author adds that he generally prefers **buying** options for their convexity, using short options to finance the longs.

**Ambiguities to fix at registration:**

- the entry frequency and overlap: one position at a time, or a new one daily or weekly;
- sizing: contracts per $ of capital, or margin-based;
- the fill model, mid vs natural;
- whether "intraday" take-profit means it is checked on intraday quotes;
- the re-entry rule after an exit.

**Data notes:**

- We have no SPX option history in the repo. Real prints need a paid source (e.g. CBOE DataShop, ORATS), a user decision.
- A modelled surface built from the VIX term structure (VIX9D/VIX/VIX3M/VIX6M) plus the CBOE SKEW is only an approximation of a delta-defined structure, and is flagged as such.
- The same structure can be tested on real Deribit BTC/ETH option prints, with quarterlies of 100+ DTE (the OPTX data).

**Test plan (block XBWB):**

1. **Modelled SPX**, with honest caveats.
2. **Deribit BTC/ETH on real prints:** the same deltas, DTE and exits, with realistic fees and spreads, on notional capital.
3. **Comparison** against his preferred alternative, long convexity financed by short options.

Capital: research is capital-agnostic (validate on notional capital, never drop for lack of capital) (report on notional capital, never filter by it). Options are not authorised live.

---

## X3–X6. More Podhajsky / CrackingMarkets strategies (pasted by the user on 2026-12-24, before any test)

Source: crackingmarkets.com pages and posts by Petr Podhajsky, pasted into the desk chat by the user. Text transcribed; equity charts were not available to us. All claims are the author's backtests (some continuous backtests, not live P&L unless stated).

### X3. NDX momentum (monthly)
- **Rules:** each month, hold the top 5 Nasdaq-100 stocks by momentum; position size inverse to stock volatility; no stop-loss; stand aside when the overall stock market is in a downtrend. The momentum definition, the downtrend filter and the rebalance day are not specified.
- **Claims (continuous backtest 2000-2026, Norgate survivorship-free constituents, IBKR commissions):**
  - ROR 11.49%/yr vs 7.51% for NDX;
  - max DD −21.2% vs −78.8%;
  - Sharpe 0.84 vs 0.42;
  - 1,210 trades, 56.5% winners, PF 1.62;
  - average exposure 41%;
  - "traded similar version since 2018".
- **Our constraint:** we have no survivorship-free NDX membership history. Using today's constituents biases momentum upward. Any test must reconstruct historical membership from public change lists or flag the bias. Prior: XSEQ (US stocks XS momentum) did not survive costs.

### X4. Intraday volatility breakout, full rules (refines X1)
- **Rules:**
  - ATR(5) daily; long stop at open + 0.4·ATR(5), short stop at open − 0.4·ATR(5);
  - stop-loss 0.4·ATR(5), i.e. exit if price returns to the open; the stop stays at the open all day;
  - one long and one short attempt per market per day;
  - exit at stop or end of day;
  - risk 0.33% of account per trade (or $200 on $20k, max 3 trades/day).
- **Refinement:** a low-volatility filter, only partly specified ("trade only when testing suggests a higher probability of a directional session"). The author says parameters are not optimised and neighbouring ATR lengths and multiples work similarly.
- **Markets:** SPY, IWM, QQQ, GLD, USO, DIA (1m data, TradeStation), live on DAX and BTC futures; current live model uses 3 markets (ETFs or micro futures MES/MNQ/MBT).
- **Claims:**
  - 2018+ backtest: 9,023 trades, 27%/yr, max DD −32%, Sharpe 1.04;
  - live model (since 2023/2024): $20k, $200 risk, no compounding, $33.4k net, max DD −10.9%, Sharpe 1.58, PF 1.53, 874 trades.
- **Our prior:** X1/XVB found the base rule ≈ break-even on Nasdaq 1m (t 1.06), no better than random entries with the same stop (p 0.30), and negative on crypto at 00:00 UTC.
- **New to test:** the exact stop-at-open rule, ATR(5)/0.4, the parameter-neighbourhood claim, the multi-market ETF/futures book, and a pre-declared low-vol filter. SPY is replaced by IVV/ES per house rule.

### X5. 0DTE premium selling (live bot)
- **Rules:** sell 0DTE vertical spreads after the market moves lower (richer premium); let ~70% expire; manage fast upside reversals; all limit orders.
- **Claims:**
  - calibrated backtest: Sharpe 1.43, PF 1.26, win 68.4%;
  - pessimistic slippage: Sharpe 1.21;
  - fees and calibrated slippage included, no compounding;
  - data from Databento, live via IBKR.
- **Our constraint:** no SPX 0DTE history; Databento is paid (user decision). Crypto analogue: Deribit daily (1DTE) BTC/ETH options after down moves, using our BTC print history and the Tardis-calibrated cost model.

### X6. Breakouts of significant swings (research note, 40 futures)
- **Rules:**
  - swings defined by a volatility rule (~1× daily ATR reversal plus an undisclosed filter, about one swing per day or less);
  - stop entry at the swing price, each swing traded once;
  - vol-normalised size;
  - time exit after 1h / 10h;
  - control: exit after 2 days.
- **Claims (gross, no costs, 2003/2006+, 1m back-adjusted futures):**
  - 1h hold Sharpe 1.59, 10h Sharpe 1.55, 2-day control Sharpe 0.21;
  - long and short symmetric at 1h; Gold particularly strong.
  - The author's next step is costs and risk management (not yet published).
- **Our prior:** MODX stage 4 on crypto majors, where following breaks with the trend was gross +0.11 R but cost ~0.20 R with a 1σ(15m) stop; R-PX-4 says levels break slightly more often than hold.
- **To test:** gross and net on futures/CFD/crypto with the same swing definition family, hold-time curve, and the 2-day control.
