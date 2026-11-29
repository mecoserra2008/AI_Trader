# xs.v4 shadow line (not LATEST.md)

_SHADOW, context only, not a signal (R-XS-2 / R-XS-3); no orders; the decision sessions do not read it. H-XS4 forward test (rank IC vs the low-vol ranking). Updated 2026-11-29T07:02 UTC, forecast hour S = 2026-11-29T07:00 UTC._

- universe now: 20 perps pass 24h turnover >= 20 M USD and spread <= 5 bp; present in the panel: 20
- absent: none
- model: trained 2026-11-16T00:35, data to 2026-11-16T00:00, weights 787be7ca6d62addf

| token | sector | 24h rel q10 / q50 / q90 (bp) | rank 24h | rank 4h | low-vol rank | 1h |r| q50 / q90 % (v4) | log-HAR-t q50 / q90 % |
|---|---|---|---|---|---|---|---|
| PORTALUSDT | other | -2024 / +148 / +2879 | 1 | 1 | 20 | 2.54 / 6.75 | 2.72 / 7.73 |
| XRPUSDT | payments | -213 / +6 / +207 | 2 | 2 | 3 | 0.18 / 0.51 | 0.20 / 0.57 |
| USD1USDT | other | -577 / -0 / +752 | 3 | 7 | 14 | 0.35 / 0.95 | 0.19 / 0.53 |
| BTCUSDT | btc | -223 / -7 / +242 | 4 | 13 | 1 | 0.17 / 0.46 | 0.14 / 0.39 |
| FARTCOINUSDT | meme | -204 / -8 / +189 | 5 | 5 | 7 | 0.26 / 0.73 | 0.26 / 0.75 |
| ENAUSDT | defi | -204 / -8 / +186 | 6 | 3 | 9 | 0.29 / 0.79 | 0.31 / 0.87 |
| 1000PEPEUSDT | meme | -248 / -9 / +233 | 7 | 4 | 10 | 0.32 / 0.89 | 0.33 / 0.95 |
| SUIUSDT | l1 | -173 / -9 / +165 | 8 | 10 | 4 | 0.24 / 0.66 | 0.23 / 0.66 |
| DOGEUSDT | meme | -187 / -11 / +178 | 9 | 9 | 6 | 0.21 / 0.59 | 0.21 / 0.59 |
| ETHUSDT | l1 | -192 / -12 / +207 | 10 | 14 | 2 | 0.19 / 0.51 | 0.17 / 0.48 |
| SOLUSDT | l1 | -201 / -14 / +199 | 11 | 12 | 5 | 0.23 / 0.65 | 0.22 / 0.63 |
| NEARUSDT | l1 | -219 / -14 / +204 | 12 | 11 | 8 | 0.29 / 0.81 | 0.28 / 0.81 |
| ONDOUSDT | rwa | -272 / -15 / +247 | 13 | 6 | 12 | 0.36 / 0.94 | 0.39 / 1.11 |
| XMRUSDT | privacy | -638 / -21 / +745 | 14 | 16 | 16 | 0.57 / 1.52 | 0.67 / 1.89 |
| HYPEUSDT | exchange | -237 / -24 / +250 | 15 | 15 | 11 | 0.37 / 1.01 | 0.40 / 1.13 |
| ZECUSDT | privacy | -285 / -28 / +287 | 16 | 17 | 13 | 0.45 / 1.22 | 0.53 / 1.50 |
| OPUSDT | l2 | -314 / -33 / +328 | 17 | 18 | 15 | 0.43 / 1.17 | 0.43 / 1.22 |
| BTWUSDT | other | -1905 / -45 / +2420 | 18 | 8 | 18 | 1.35 / 3.40 | 2.06 / 5.85 |
| PIEVERSEUSDT | ai | -1055 / -102 / +1442 | 19 | 20 | 17 | 1.46 / 3.64 | 1.60 / 4.55 |
| ACEUSDT | other | -1144 / -142 / +1386 | 20 | 19 | 19 | 1.51 / 4.11 | 1.60 / 4.56 |

Top 5 by 24h median: PORTALUSDT, XRPUSDT, USD1USDT, BTCUSDT, FARTCOINUSDT. Bottom 5: ZECUSDT, OPUSDT, BTWUSDT, PIEVERSEUSDT, ACEUSDT. Calmest 5 (low-vol): BTCUSDT, ETHUSDT, XRPUSDT, SUIUSDT, SOLUSDT.

Forward scores (H-XS4; evaluated once at 60 daily origins):

- 4h origins: n 36, mean IC v4 +0.081, low-vol +0.077, diff +0.004
- 24h origins: n 11, mean IC v4 +0.138, low-vol +0.099, diff +0.039
- 1h vol pinball: n 144, v4 +0.117, log-HAR-t +0.118
