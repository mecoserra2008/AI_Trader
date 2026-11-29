# BTC live network: bar 2026-11-29 07:00 UTC (line nn-20261129T07)
as_of 2026-11-29T07:03:11Z, newest bar closed 07:00, close 59,437.1. Flags: rolling_day. Research only, no direction call.

## Next hour [11-29T07:00 -> 11-29T08:00], % log return
- PNN median -0.00, 80% [-0.36, +0.36], 90% [-0.52, +0.50], sigma 0.28%
- ACI 80% [-0.36, +0.35] alpha_t 0.2150; 90% [-0.54, +0.53] alpha_t 0.0975; 95% [-0.66, +0.65] alpha_t 0.0538
- H-NN10 vol (bar 07:00): ML 0.304% vs baseline 0.234% (ratio 1.30)

## Next 24h [11-29T07:00 -> 11-30T07:00], % log return
- PNN median -0.17, 80% [-2.43, +2.79], 90% [-3.68, +3.86], sigma 2.04%
- ACI 80% [-2.28, +2.64] alpha_t 0.2075; 90% [-4.04, +4.22] alpha_t 0.0929; 95% [-6.46, +6.64] alpha_t 0.0411
- 24h net: rolling day, shift 7 h

## v2.1 shadow (ACI gamma 0.02, issue alpha >= nominal/4, jump-cluster floor; cfg 2d4ba801a6363fe9; v21-20261129T07)
- 1h: 80% [-0.33, +0.32]; 90% [-0.46, +0.44]; 95% [-0.58, +0.56]; alpha_t (unclipped) 80/90/95 0.2660/0.1455/0.0878; floor inactive
- 24h: 80% [-2.28, +2.64]; 90% [-4.15, +4.33]; 95% [-6.56, +6.73]; alpha_t 0.2075/0.0904/0.0394
- running coverage (issued, 72 / 168): 1h 80% 0.819/0.833, 90% 0.931/0.923, 95% 0.972/0.970 | 24h 80% 0.917/0.839, 90% 0.931/0.923, 95% 0.986/0.976
- v1 vs v2 since 11-13T20:00 (same bars; v2 mostly replay): 1h n 200: cov80 0.785 vs 0.785, cov95 0.955 vs 0.960, band pinball 0.0775 vs 0.0769; 24h n 177: cov80 0.785 vs 0.797, cov95 0.927 vs 0.932, band pinball 0.4489 vs 0.4539

## Regime and players (information only, changes no forecast; as_of 2026-11-29T07:03Z)
| | v0 cell | 24h px | funding (90d pct) | OI 24h / 72h | liq 4h long/short | liq 24h long/short | DVOL (90d pct) |
|---|---|---|---|---|---|---|---|
| BTC | R8 trend down | -0.5% | +0.0022% (p27) | +3.4% / +1.0% | 2k / 0.4M | 2.7M / 1.3M | 54.7 (p97) |
| ETH | R8 trend down | -0.5% | -0.0005% (p19) | +2.5% / +5.6% | 7k / 0.2M | 1.7M / 0.6M | 66.4 (p96) |
| SOL | R8 trend down | -0.9% | -0.0024% (p29) | +2.8% / +0.7% | 0k / 7k | 0.4M / 56k | no index |
- Pattern: BTC long flush, funding normal, OI rebuilding after a drop while price fell (new shorts), short-liquidation burst (4h), implied vol high; ETH long flush, funding negative, OI rising into the drop (new shorts), short-liquidation burst (4h), implied vol high; SOL long flush, funding negative, OI rebuilding after a drop while price fell (new shorts), short-liquidation burst (4h)
- Long/short accounts: BTC 0.73 long (1h), ETH 0.77 long (4h), SOL 0.79 long (4h)

## Cross-section v3 (context only, not a signal: R-XS-2/R-XS-3; xs3-20261129T07, 23/23 tokens)
- 4h relative median vs EW basket, bp [80% ACI]: top AVAX -0 [-47, +47], XRP -0 [-57, +58], TRX -0 [-151, +149], AAVE -0 [-57, +56], ATOM -1 [-84, +83]
- bottom FIL -3 [-87, +86], UNI -4 [-71, +71], BCH -7 [-97, +99], HYPE -9 [-101, +97], LINK -10 [-86, +90]
- mostly low vol: rank corr with -lsig2 4h +0.66 / 24h +0.83; top 5 shared with the low-vol top 5: 2/5 (TRX, BNB, BTC, ETH, XRP)
- BTC 1h |r|: v3 q50 0.16%, q90 0.42% (log-HAR-t q90 0.40%) vs v1 90% half-width 0.51% (ACI90 0.53%)
- running (scored lines): 4h IC v3 +0.066 vs low-vol +0.036 (n 158); 24h IC v3 +0.126 vs low-vol +0.103 (n 138); 1h vol pinball v3/HAR 0.965 (n 161)
- 24h ACI band under-covers (holdout 0.749 at 80%); the decision sessions do not read this block

## Field card (btc_field_2026-11-13.json, regime R8)
- 1h: 90% [-0.38, +0.39] med +0.00; touch +1/-1 0/1%, +2/-2 0/0%, +3/-3 0/0%; P(jump) 2%
- 4h: 90% [-0.93, +0.99] med +0.03; touch +1/-1 8/8%, +2/-2 1/1%, +3/-3 0/0%; P(jump) 6%
- 24h: 90% [-4.13, +4.04] med +0.27; touch +1/-1 67/60%, +2/-2 38/34%, +3/-3 19/19%; P(jump) 31%
- variance drivers: s -0.59, x1 +0.29, x2 -0.10; jump drivers: m24*dir +0.03

## Latent (1h net, 4 dims)
- z [-0.04, 0.58, 0.33, 0.07], predicted next [-0.01, 0.88, 0.34, 0.12]
- last hour: model error 0.65 vs persistence 0.83 (latent sd); 168h R^2 gain +0.183

## News
- alt: wp_btc -8.06, wp_ind -6.14, wp_max -4.80, wp_edits +0.00, hn_story -0.14, hn_comment -0.65, fng -0.78, fng_chg +0.02
- RSS items last 1h 0, 24h 11 (polling stale)

## Running coverage (ACI, last 72 / 168 resolved)
- 1h: 80% 0.833 / 0.851; 90% 0.958 / 0.929; 95% 0.986 / 0.970 (n 168)
- 24h: 80% 0.917 / 0.827; 90% 0.931 / 0.917; 95% 0.972 / 0.970 (n 168)

## Scored this run
- nn-20261128T07 24h: r -0.472% (z -0.21), in ACI80 True, pinball 0.2919
- nn-20261129T06 1h: r -0.187% (z -0.67), in ACI80 True, pinball 0.0452

## Alarms
- none

## Changed vs previous line (nn-20261129T06)
- 1h sigma 0.28 -> 0.28%; 24h sigma 1.94 -> 2.04%; 1h alpha80 0.2140 -> 0.2150; field 1h P(jump) 1.6 -> 1.6%
