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
