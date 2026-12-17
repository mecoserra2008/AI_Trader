# Turn of the month (McConnell & Xu, FAJ 2008; Etula, Rinne, Suominen & Vaittinen, RFS 2020)

- **Citations:** John J. McConnell, Wei Xu (2008). "Equity Returns at the Turn of the Month." *Financial Analysts Journal* 64(2), 49-64. Erkko Etula, Kalle Rinne, Matti Suominen, Lauri Vaittinen (2020). "Dash for Cash: Monthly Market Impact of Institutional Liquidity Needs." *Review of Financial Studies* 33(1), 75-111, doi 10.1093/rfs/hhz054.
- **Verified:** abstracts via CFA Institute / RePEc / Aalto records, 2026-12-17.
- **Topic:** calendar effect with a structural-flow mechanism (PAPERX H-PAPERX-5..7, forward H-PAPERX-F3).

## Key results (abstracts)
- McConnell-Xu: CRSP 1926-2005, the average daily value-weighted US equity return over the four-day turn of the month (days -1..+3) is **0.15 %**; the effect occurs in **31 of 35 countries**; no evidence that volume or mutual-fund flows are higher at the turn.
- Etula et al.: the **monthly payment cycle** induces systematic patterns in liquid markets around the globe (temporary rises in the cost of debt and equity capital around month-end cash needs); limits to arbitrage keep them alive.

## Transfer to Bybit perps
The mechanism (institutional month-end cash needs) is equity/bond-specific, so the QQQ/IWM perps are the natural instruments and BTC is a placebo. Turnover is low (24 legs a year).

## How we use it here
PAPERX: on QQQ/IWM 1999-2026H1 the TOM-minus-other excess return is +3.2 bp/day (t 0.69): null. On NASDAQCOM the effect is strong in 1971-1989 (+12.5 bp, t 3.5) and 1990-2005 (+16.4 bp, t 2.5) and gone since 2006 (t 0.09 / 0.37), a textbook post-publication decay (Lakonishok-Smidt 1988, McConnell-Xu 2008). Holdout +24.5 vs -23.4 bp/day (t 2.05), but GLD shows the same holdout pattern (t 2.13). Forward test H-PAPERX-F3 (prior 0.1).

## Evidence quality
**Strong historically, decayed** in US large-cap tech / small-cap indices after about 2006 in our data.
