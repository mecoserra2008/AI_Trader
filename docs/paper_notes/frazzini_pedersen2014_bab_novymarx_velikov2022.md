# Betting against beta (Frazzini & Pedersen, JFE 2014) and its critique (Novy-Marx & Velikov, JFE 2022)

- **Citations:** Andrea Frazzini, Lasse Heje Pedersen (2014). "Betting against Beta." *Journal of Financial Economics* 111(1), 1-25. Robert Novy-Marx, Mihail Velikov (2022). "Betting against betting against beta." *Journal of Financial Economics*.
- **Verified:** FP abstract via RePEc / NBER w16601, 2026-12-17; NMV title and venue via the Penn State and Rochester records. The NMV abstract was not read: its content below is from memory and marked (m).
- **Topic:** the low-beta anomaly on crypto perps (PAPERX H-PAPERX-8..9, forward H-PAPERX-F2).

## Key results
- FP (abstract): leverage- and margin-constrained investors bid up high-beta assets, so high beta goes with low alpha in US equities, 20 international equity markets, Treasuries, corporate bonds and futures. A BAB factor (long leveraged low-beta, short high-beta) earns significant risk-adjusted returns. BAB returns are low when funding constraints tighten.
- NMV (m): much of BAB's reported performance comes from construction choices (rank weighting, betas from mismatched volatility and correlation windows, implicit leverage), not from a low-beta premium.

## Transfer to Bybit perps
Leverage on perps is cheap, which weakens FP's constraint mechanism; lottery demand for high-beta alts is the more plausible channel. The universe is 23 surviving perps. Survivorship probably biases against BAB here, because dead alts would have been profitable shorts.

## How we use it here
PAPERX FP construction: net Sharpe 1.29 (t 2.82) 2022-03..2026-06. The NMV equal-weight tercile check gives 1.35 (t 2.81). The book loads on BTC dominance (t 6.1) but keeps an intercept (t 2.2). Holdout -1.32 (t -0.97, 168 days). Agrees with H-WS08-18's inverted SML in-sample. Forward test H-PAPERX-F2.

## Evidence quality
**Strong** in TradFi (many asset classes) but the construction is disputed; crypto transfer weak to medium.
