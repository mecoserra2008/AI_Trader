# A Century of Evidence on Trend-Following Investing (Hurst, Ooi & Pedersen, JPM 2017)

- **Citation:** Brian Hurst, Yao Hua Ooi, Lasse Heje Pedersen (2017). *The Journal of Portfolio Management* 44(1), Fall 2017. AQR working-paper version on aqr.com.
- **Verified:** first two pages of the published PDF read on 2026-12-17 (title, authors, volume, data description). Performance figures are not quoted because they were not read.
- **Topic:** low-frequency multi-asset trend (PAPERX Phase 2, H-PAPERX-1..4, forward H-PAPERX-F1).

## Question
Is time-series momentum a recent fluke or a robust phenomenon across a century and across economic environments?

## Data and method
- Monthly returns for **67 markets**: 29 commodities, 11 equity indices, 15 bond markets, 12 currency pairs, **January 1880 to December 2016** (hand-collected early commodity data).
- Equal-weighted combination of 1-, 3- and 12-month time-series momentum, volatility-scaled; results gross and net of simulated fees and transaction costs.

## Key results (from the pages read)
- Time-series momentum "has been consistently profitable throughout the past 137 years", examined decade by decade, in recessions and booms, war and peace, high and low rates, inflation and volatility regimes.
- The characteristic that affected performance most is **correlation**: it performed best in low-correlation environments.

## Transfer to Bybit perps
- Our venue lists perps on the underlyings of about 12 of these markets (gold, silver, oil, equity-index ETFs, TLT, EURUSD, USDJPY) plus BTC/ETH. History before 2026 comes from ETFs and spot FX, so funding is approximated by the cash rate (FX carry ignored).
- Several TradFi perps are thin (median daily turnover Nov-Dec 2026: XLE ~23k USD, USDJPY ~84k, IWM ~97k).

## How we use it here
PAPERX H-PAPERX-1: the HOP 1/3/12-month signal on 14 underlyings, monthly, 10 % vol target, Bybit taker + slippage: net Sharpe 0.33 (t 1.77) 2000-2026H1, convexity t 3.6, holdout -1.11 (118 days). Forward test H-PAPERX-F1.

## Evidence quality
**Strong** (137 years, 67 markets, net-of-cost results, consistent with MOP 2012). Transfer: medium (few, thin perps; short holdout).
