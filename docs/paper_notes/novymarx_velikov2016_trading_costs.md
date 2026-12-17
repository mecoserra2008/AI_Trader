# A Taxonomy of Anomalies and Their Trading Costs (Novy-Marx & Velikov, RFS 2016)

- **Citation:** Robert Novy-Marx, Mihail Velikov (2016). *Review of Financial Studies* 29(1), 104-147. NBER w20721.
- **Verified:** abstract via NBER / RePEc, 2026-12-17.
- **Topic:** costs and turnover; PAPERX classifier feature `cost_ok`.

## Key results (abstract)
- Most anomalies with **less than 50 % monthly turnover** generate significant net spreads when designed to mitigate costs; few with higher turnover do.
- The most effective mitigation is a **buy/hold spread**: stricter rules to open a position than to keep it.
- Transaction costs always reduce profitability and increase data-snooping concerns.

## How we use it here
Low-turnover designs come first. Monthly TSMOM trades about 14x gross capital a year (0.7 %/yr cost at Bybit TradFi taker + 2 bp slippage); weekly BAB trades 5x (0.6 %/yr). For thin TradFi perps (XLE, USDJPY, IWM below 100k USD a day) the 2 bp slippage assumption is optimistic, hence the 2x-cost runs.

## Evidence quality
**Strong** (method / meta-research).
