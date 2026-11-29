# xs.v4 shadow line (not LATEST.md)

_SHADOW, context only, not a signal (R-XS-2 / R-XS-3); no orders; the decision sessions do not read it. H-XS4 forward test (rank IC vs the low-vol ranking). Updated 2026-11-29T22:02 UTC, forecast hour S = 2026-11-29T22:00 UTC._

- universe now: 16 perps pass 24h turnover >= 20 M USD and spread <= 5 bp; present in the panel: 16
- absent: none
- model: trained 2026-11-16T00:35, data to 2026-11-16T00:00, weights 787be7ca6d62addf

| token | sector | 24h rel q10 / q50 / q90 (bp) | rank 24h | rank 4h | low-vol rank | 1h |r| q50 / q90 % (v4) | log-HAR-t q50 / q90 % |
|---|---|---|---|---|---|---|---|
| XMRUSDT | privacy | -518 / -2 / +562 | 1 | 4 | 16 | 0.74 / 1.99 | 0.78 / 2.22 |
| ETHUSDT | l1 | -139 / -4 / +123 | 2 | 5 | 3 | 0.47 / 1.23 | 0.75 / 2.13 |
| ONDOUSDT | rwa | -183 / -9 / +172 | 3 | 1 | 10 | 0.58 / 1.53 | 0.84 / 2.38 |
| XRPUSDT | payments | -174 / -11 / +161 | 4 | 7 | 2 | 0.45 / 1.20 | 0.59 / 1.69 |
| SUIUSDT | l1 | -146 / -12 / +119 | 5 | 2 | 4 | 0.48 / 1.28 | 0.62 / 1.75 |
| DOGEUSDT | meme | -162 / -12 / +162 | 6 | 8 | 6 | 0.52 / 1.34 | 0.71 / 2.03 |
| BTCUSDT | btc | -171 / -12 / +140 | 7 | 13 | 1 | 0.44 / 1.15 | 0.70 / 1.99 |
| SOLUSDT | l1 | -159 / -14 / +139 | 8 | 6 | 7 | 0.49 / 1.30 | 0.69 / 1.97 |
| LINKUSDT | oracle | -171 / -15 / +157 | 9 | 12 | 5 | 0.52 / 1.40 | 0.70 / 1.98 |
| OPUSDT | l2 | -247 / -17 / +256 | 10 | 3 | 15 | 0.71 / 1.83 | 0.99 / 2.81 |
| FARTCOINUSDT | meme | -181 / -20 / +161 | 11 | 9 | 8 | 0.64 / 1.68 | 0.90 / 2.55 |
| ENAUSDT | defi | -233 / -20 / +212 | 12 | 10 | 12 | 0.71 / 1.81 | 0.87 / 2.47 |
| 1000PEPEUSDT | meme | -253 / -22 / +265 | 13 | 14 | 13 | 0.77 / 1.98 | 1.00 / 2.85 |
| HYPEUSDT | exchange | -225 / -23 / +219 | 14 | 11 | 11 | 0.62 / 1.63 | 0.76 / 2.17 |
| NEARUSDT | l1 | -218 / -32 / +182 | 15 | 16 | 9 | 0.66 / 1.76 | 0.85 / 2.40 |
| ZECUSDT | privacy | -295 / -36 / +263 | 16 | 15 | 14 | 0.77 / 2.08 | 0.96 / 2.73 |

Top 5 by 24h median: XMRUSDT, ETHUSDT, ONDOUSDT, XRPUSDT, SUIUSDT. Bottom 5: ENAUSDT, 1000PEPEUSDT, HYPEUSDT, NEARUSDT, ZECUSDT. Calmest 5 (low-vol): BTCUSDT, XRPUSDT, ETHUSDT, SUIUSDT, LINKUSDT.

Forward scores (H-XS4; evaluated once at 60 daily origins):

- 4h origins: n 39, mean IC v4 +0.067, low-vol +0.050, diff +0.017
- 24h origins: n 11, mean IC v4 +0.138, low-vol +0.099, diff +0.039
- 1h vol pinball: n 153, v4 +0.122, log-HAR-t +0.122
