# SPECQ premise (D-SPECQ-P): variance ratio at spec A entries, spec A on ln(alt / BTC) and an alt / basket exit on the Binance stream

**Chain.** IDEATION-24 2027-01-02c (53d0c0d), programme 5 SPECQ. This premise is committed alone, before registration and before any SPECQ statistic: no VR-group mean of hR or net R, no pair-trade mean R and no real overlay difference was computed or printed. Charter v4. Every job ran under the governor (light slot, `--mb 1000`, 1 thread). Nothing was downloaded; nothing was written to the lake, config, crates, desk code, scripts/ops or any frozen module (edge20, sideh, specliq, tstop, auction_study are imported, never edited). No process was started or stopped.

**Code.** `src/ai_trader/research/specq/` (common, premise, run, later; `run.py` and `later.py` are frozen at this commit), tests `tests/test_specq.py` (10 offline tests). Outputs in `data/research/specq/` (about 3.2 MB).

## Checks (16 / 16)

| check | result |
|---|---|
| stream_20 | pass |
| rb1_edge20_closed_counts | pass |
| rb1_same_trades_as_sideh_cache | pass |
| rb1_sideh_hR_exact | pass |
| rb1_sideh_printed_cells | pass |
| rb1_hrg1_vr_identity | pass |
| vr_coverage_ge_95pct_IS | pass |
| vr_groups_ge_100_each_IS | pass |
| vr_each_side_group_ge_20_each_era | pass |
| pair_trades_ge_300_IS | pass |
| pair_btc_prices_found | pass |
| basket_signal_coverage_ge_80pct | pass |
| hexit_fires_on_ge_50_IS | pass |
| mec_lines_calibrated | pass |
| ovl_lines_calibrated | pass |
| dir_lines_calibrated | pass |

## RB-1 reproductions

- **EDGE20's stream.** `edge20.book.walk` on `stopbn.data.bn_stream` (k 4.0) gives 560 / 469 / 790 / 131 closed trades in E1 / E2 / E3 / HO (longs / shorts 245 / 315, 242 / 227, 375 / 415, 63 / 68) and 6 open, and equals SIDEH's cached `trades.npz` array for array.
- **SIDEH's hedge.** `sideh.premise.hedge_moves` (frozen) on the stream's own screened hourly returns reproduces SIDEH's stored hR to 1e-10 once the returns are rounded to float32, as SIDEH's cache was (without the rounding the largest difference is 2.4e-7). SIDEH's printed cells reproduce: hedged shorts minus longs IS -0.572 R (se 0.204, 909 / 817), HO -0.074; mean hR IS +0.118 (se 0.109, 1,726), HO -0.426. These are SIDEH's published numbers, recomputed as a code check.
- **H-RG1's variance ratio.** The registered VR calls `auction_study.variance_ratio` (H-RG1's Lo-MacKinlay VR(24), unbiased variances, overlapping 24 h sums) on the 168 consecutive hourly log returns ending with the bar that closes at the entry. It is identical to `features.regime_features.variance_ratio` (difference 0.0 on 50 synthetic series) and averages 1.003 on iid series (q05-q95 0.42-1.84). The naive ratio Var(24 h sums) / (24 Var(1 h)) differs by up to 0.30 on 168 returns, so the bias correction matters.

## Census (counts only)

| cell | non-BTC closed | VR finite | F = VR > 1.2 (short / long) | A = VR < 1.0 (short / long) | neither | short share F / A | pair trades (short / long) | overlay fires (state rule) |
|---|---|---|---|---|---|---|---|---|
| IS | 1726 | 1726 | 195 / 199 | 555 / 488 | 289 | 0.49 / 0.53 | 1747 (967 / 780) | 716 (1092) |
| E1 | 527 | 527 | 58 / 58 | 177 / 137 | 97 | 0.50 / 0.56 | 541 (282 / 259) | 242 (368) |
| E2 | 444 | 444 | 25 / 48 | 158 / 143 | 70 | 0.34 / 0.52 | 475 (276 / 199) | 173 (268) |
| E3 | 755 | 755 | 112 / 93 | 220 / 208 | 122 | 0.55 / 0.51 | 731 (409 / 322) | 301 (456) |
| HO | 122 | 122 | 9 / 25 | 46 / 27 | 15 | 0.26 / 0.63 | 176 (86 / 90) | 54 (77) |

- VR at entries is usually below 1: IS median 0.89 (q05 0.42, q25 0.65, q75 1.17, q95 1.76). Only 23 % of IS entries have VR > 1.2; the ideation expected more, so the era count check was set at 20 per group x side cell (E2's F shorts are 25).
- **The side mix differs between the VR groups** (short share F / A: E2 0.34 / 0.52, HO 0.26 / 0.63), and SIDEH measured hedged shorts 0.57 R behind longs. A pooled F - A difference would partly measure side mix (fix 1).
- The ln(alt / BTC) walk gives 1,747 IS pair trades (814 stopped, 933 signal exits) and 176 in HO, with 13 open at the data end; the 'extreme' ratio bars give 1,556 / 159 (more stops, fewer trades). BTC's price was found at every pair entry and exit.
- The alt / basket ratio signal is defined at 87-97 % of each coin's 4h closes (HYPE, ENA and SUI are young). The overlay fires on 41 % of IS trades (716 / 1,726; shorts 400, longs 316) and on 54 of 122 HO trades; the state rule would touch 63 %.

## PS-1(d): null families, lines and fixes

Lines are the widest q95 / q05 of t over the families (each family at most 5 % false pass or contradiction by construction).

| id | families | IS lo / hi | E1 | E2 | E3 | HO |
|---|---|---|---|---|---|---|
| MEC-SPECA-VR-BN (side-stratified) | blockboot+-, perm30 (centred), dayshift (centred); 1,000 each | -2.015 / 1.794 | -2.535 / 2.512 | -2.905 / 2.842 | -2.161 / 2.299 | -4.357 / 3.780 |
| DIR-SPECA-RATIO-BN | blockboot+- (1,000 each), 100 shifted-BTC worlds centred and raw | -1.882 / 2.758 | -2.854 / 2.590 | -2.259 / 2.311 | -2.345 / 2.407 | -5.193 / 3.086 |
| OVL-SPECA-HEXIT-BN | blockboot+-, block sign flips (1,000 each), placebo-shift (200, centred) | -2.470 / 2.725 | -5.507 / 4.974 | -3.756 / 4.101 | -2.003 / 2.452 | -9.189 / 9.904 |

**Fixes made before registration (disclosed).**
1. **Side stratification.** The registered MEC statistic is side-stratified: the sum over sides of the side's share of grouped trades times (mean hR in F - mean hR in A), with a linearised CR1 se over 30-day blocks. The pooled difference is an arm with its own lines (IS -1.938 / 1.685).
2. **perm30 centred.** Labels permuted within block x side were off-centre (E1 t* q95 -0.30): VR and hR share between-block composition. The family is centred like dayshift (shape only), as in SIDEH. The IS lo moved from -2.020 to -2.015.
3. **Era count check** at 20 per group x side cell (above).
4. **DIR's no-relative-signal worlds** enter the widest line both centred (spread) and raw. A ratio built from a randomly shifted BTC leg keeps the alt's own trend, so the raw family asks whether the real pair beats pairs with no relative information. Raw shifted-BTC t: IS q05 / q50 / q95 +0.91 / +2.02 / +2.76 (median raw D +0.381 R on about 1786 trades). **Pairs with no relative information earn positive R**: spec A trends any trending series (here the alt and a time-shifted BTC), so a positive real pair mean would not on its own show relative information. The raw family sets the IS upper line (2.758).

**Uncalibrated rules, for the record.** A bare CR1 t at 1.645 falsely fires up to 19 % (MEC), 19 % (OVL) and 16 % (DIR) on the real-noise families. One bootstrap skew alone falsely fires 9-30 % (MEC) and 10-23 % (OVL). The OVL paired difference is strongly skewed, so the two bootstrap skews give very different tails (IS blockboot+ q95 2.73, blockboot- q05 -2.47; HO ±9-10 with 6 blocks). Random-timed turn exits (the uncentred placebo-shift worlds) lose: IS median t -1.17.

## IP-1 power (whole-block families, both skews averaged)

| id | planted effect | pooled IS | era clause | x DCHK22 0.5 | HO |
|---|---|---|---|---|---|
| MEC-SPECA-VR-BN | +0.2 R / +0.4 R | 0.29 / 0.73 | 0.98 / 1.00 | 0.14 / 0.36 | 0.12 / 0.41 |
| DIR-SPECA-RATIO-BN | +0.1 R / +0.2 R | 0.06 / 0.26 | 0.97 / 1.00 | (not applied: one trade per pair) | 0.07 / 0.15 |
| OVL-SPECA-HEXIT-BN | +0.05 R / +0.1 R | 0.05 / 0.09 | - | - | 0.03 / 0.03 |

Every holdout power is below 0.5, so all three ids get an IP-1 later read on spec A's 2027 H1 entries on the lake's Bybit universe-L bars (read on or after 2027-09-14; `specq.later`, frozen here). OVL is nearly powerless at realistic effects, so a null there teaches little; the ideation's 0.15 was optimistic.

## What was seen

SIDEH's, EDGE20's, SPECLIQ's, CLUSBR's and MLFILT's reports and H-RG1's verdicts were seen before this premise. So were this premise's counts, lines and powers, including the centred null shapes, the uncentred perm30 quantiles (a between-block composition signal, not read as a result) and the uncentred placebo-overlay t quantiles. A smoke of `run.py` on scrambled copies (every outcome replaced by t(3) noise) printed key names only.
