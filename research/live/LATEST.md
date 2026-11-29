# BTC live network: bar 2026-11-29 22:00 UTC (line nn-20261129T22)
as_of 2026-11-29T22:03:38Z, newest bar closed 22:00, close 59,481.1. Flags: rolling_day. Research only, no direction call.

## Next hour [11-29T22:00 -> 11-29T23:00], % log return
- PNN median +0.04, 80% [-1.13, +1.12], 90% [-1.64, +1.59], sigma 0.88%
- ACI 80% [-1.13, +1.13] alpha_t 0.2050; 90% [-1.76, +1.71] alpha_t 0.0850; 95% [-2.12, +2.07] alpha_t 0.0425
- H-NN10 vol (bar 22:00): ML 0.798% vs baseline 0.948% (ratio 0.84)

## Next 24h [11-29T22:00 -> 11-30T22:00], % log return
- PNN median +0.08, 80% [-3.26, +3.82], 90% [-4.96, +5.10], sigma 2.76%
- ACI 80% [-3.07, +3.63] alpha_t 0.2081; 90% [-5.28, +5.42] alpha_t 0.0932; 95% [-7.65, +7.79] alpha_t 0.0413
- 24h net: rolling day, shift 22 h

## v2.1 shadow (ACI gamma 0.02, issue alpha >= nominal/4, jump-cluster floor; cfg 2d4ba801a6363fe9; v21-20261129T22)
- 1h: 80% [-1.10, +1.10]; 90% [-1.80, +1.74]; 95% [-2.12, +2.07]; alpha_t (unclipped) 80/90/95 0.2260/0.0755/0.0428; floor inactive
- 24h: 80% [-3.03, +3.59]; 90% [-5.31, +5.44]; 95% [-7.76, +7.90]; alpha_t 0.2100/0.0917/0.0400
- running coverage (issued, 72 / 168): 1h 80% 0.778/0.816, 90% 0.875/0.911, 95% 0.931/0.958 | 24h 80% 1.000/0.917, 90% 1.000/0.970, 95% 1.000/0.994
- v1 vs v2 since 11-13T20:00 (same bars; v2 mostly replay): 1h n 210: cov80 0.781 vs 0.781, cov95 0.952 vs 0.957, band pinball 0.0780 vs 0.0776; 24h n 192: cov80 0.802 vs 0.812, cov95 0.932 vs 0.938, band pinball 0.4302 vs 0.4351

## Regime and players (information only, changes no forecast; as_of 2026-11-29T22:03Z)
| | v0 cell | 24h px | funding (90d pct) | OI 24h / 72h | liq 4h long/short | liq 24h long/short | DVOL (90d pct) |
|---|---|---|---|---|---|---|---|
| BTC | R6 whipsaw | +0.4% | +0.0042% (p48) | +1.7% / +0.1% | 1.6M / 3.6M | 6.2M / 4.4M | 54.6 (p97) |
| ETH | R6 whipsaw | -0.1% | +0.0025% (p41) | +2.2% / +6.3% | 0.4M / 0.7M | 5.1M / 1.2M | 67.1 (p97) |
| SOL | R5 balanced range | +0.6% | +0.0076% (p75) | -1.8% / -0.2% | 0.2M / 0.2M | 1.0M / 0.3M | no index |
- Pattern: BTC two-sided liquidations, funding normal, OI rebuilding after a drop, short-liquidation burst (4h), implied vol high; ETH long flush, funding normal, OI rising into the drop (new shorts), implied vol high; SOL long flush, funding normal, OI falling into the rise (short covering)
- Long/short accounts: BTC 0.72 long (1h), ETH 0.78 long (4h), SOL 0.79 long (4h)

## Cross-section v3 (context only, not a signal: R-XS-2/R-XS-3; xs3-20261129T22, 23/23 tokens)
- 4h relative median vs EW basket, bp [80% ACI]: top XLM +0 [-69, +66], AVAX -1 [-67, +65], ADA -1 [-52, +51], DOT -1 [-73, +70], ETC -2 [-64, +61]
- bottom NEAR -8 [-127, +123], ATOM -9 [-131, +124], FIL -9 [-127, +120], BCH -11 [-135, +140], HYPE -13 [-156, +154]
- mostly low vol: rank corr with -lsig2 4h +0.40 / 24h +0.62; top 5 shared with the low-vol top 5: 1/5 (TRX, ETC, BNB, BTC, XRP)
- BTC 1h |r|: v3 q50 0.38%, q90 1.01% (log-HAR-t q90 1.62%) vs v1 90% half-width 1.62% (ACI90 1.73%)
- running (scored lines): 4h IC v3 +0.068 vs low-vol +0.041 (n 168); 24h IC v3 +0.109 vs low-vol +0.095 (n 153); 1h vol pinball v3/HAR 0.977 (n 171)
- 24h ACI band under-covers (holdout 0.749 at 80%); the decision sessions do not read this block

## Field card (btc_field_2026-11-13.json, regime R6)
- 1h: 90% [-1.48, +1.53] med +0.01; touch +1/-1 28/26%, +2/-2 4/3%, +3/-3 1/1%; P(jump) 2%
- 4h: 90% [-3.19, +3.41] med +0.09; touch +1/-1 60/57%, +2/-2 28/25%, +3/-3 12/11%; P(jump) 6%
- 24h: 90% [-6.25, +6.50] med +0.36; touch +1/-1 78/75%, +2/-2 58/51%, +3/-3 40/34%; P(jump) 31%
- variance drivers: s +1.28, L*s +0.11, x2 -0.10; jump drivers: m24*dir -0.00

## Latent (1h net, 4 dims)
- z [-1.08, 1.55, 0.94, 0.06], predicted next [-0.87, 1.22, 0.58, 0.12]
- last hour: model error 1.53 vs persistence 1.59 (latent sd); 168h R^2 gain +0.200

## News
- alt: wp_btc -8.06, wp_ind -6.14, wp_max -4.80, wp_edits +0.00, hn_story -0.14, hn_comment -0.65, fng -0.78, fng_chg +0.02
- RSS items last 1h 1, 24h 9

## Running coverage (ACI, last 72 / 168 resolved)
- 1h: 80% 0.792 / 0.833; 90% 0.903 / 0.917; 95% 0.944 / 0.958 (n 168)
- 24h: 80% 1.000 / 0.905; 90% 1.000 / 0.964; 95% 1.000 / 0.988 (n 168)

## Scored this run
- nn-20261128T22 24h: r +0.356% (z +0.18), in ACI80 True, pinball 0.2538
- nn-20261129T21 1h: r -1.220% (z -2.12), in ACI80 False, pinball 0.3468

## Alarms (4)
- coverage (band level/window cov): 24h 80%/72 1.000; 24h 80%/168 0.905; 24h 90%/72 1.000; 24h 90%/168 0.964

## Changed vs previous line (nn-20261129T21)
- 1h sigma 0.58 -> 0.88%; 24h sigma 2.90 -> 2.76%; 1h alpha80 0.2090 -> 0.2050; field 1h P(jump) 1.5 -> 1.5%
