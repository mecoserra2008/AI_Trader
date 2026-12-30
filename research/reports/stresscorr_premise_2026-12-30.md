# STRESSCORR premise D-STRESSCORR-P: the live same-bet rule and H-AUD-CORR reproduced, BTC stress hours counted, panels checked, power from a placebo (2026-12-30)

- Charter v3 PS-1 / RB-1 step before the STRESSCORR registration (IDEATION-14 2026-12-30c programme 3, commit 9cedd84). **Counts, reproductions, mechanics and power only.** No stress-hour correlation of a coin was computed on the by1h or bn1h panels, and no outcome of a STRESSCORR origin. The power pilot used a placebo outcome (the next 720 h all-hour correlation), not the target.
- Code: `src/ai_trader/research/stresscorr/` (common, data, premise, run), frozen at this commit; 29 sha256 pins (functions, a constants hash, the by1h / bn1h / bn1h_refresh file manifests) are checked by `stresscorr.run.gate` before any test. Tests: `tests/test_stresscorr.py` (10, offline).
- Under the governor (light, 1 thread, `--mb 1200`); every part ran in under 40 s. Outputs `data/research/stresscorr/premise_{a..f}.json` and `premise.json` (**19 / 19 checks pass**). Nothing downloaded; no lake write; config, crates, desk loops, the engine and the pinned gateaud / sigaud / tftrait functions imported only.

## Reproductions (RB-1)

| comparator | how | result |
|---|---|---|
| live same-bet correlation (`atx live btc_corr`, corr_cache.json) | `gateaud.corr.corr_at` on lake bars, the live arithmetic | **9 / 9** crypto cache rows with lake bars, max diff **6.7e-15** (718 aligned returns each) |
| same, on by1h | common bars, consecutive common-bar returns, on `casclong/by1h` | **9 / 9** rows inside by1h's span, max diff **6.7e-15**, including DASH, XMR and ZEC, which the lake does not carry |
| H-AUD-CORR (0.86 / 0.72) | rebuilt from scratch with `gateaud.corr` (load_panel, classify_all, outcomes, segment_stat) | share 0.8593 / 0.7175, SE, origins 252 / 20, n 2,417 / 315, bounds and co-stop ratio all **identical** (diff 0.0); the 5,929 rows equal `corr_rows.parquet` (max diff 0.0) |
| stresscorr's builders | `data.osa_rows` L (live rule) and Y (H-AUD-CORR's outcome) against gateaud's on the lake panel | 5,929 / 5,929 rows joined; max diff L 1.9e-15, Y 0.0 |
| stress clock | `stress_from_returns` on the lake's BTCUSDT vs `gateaud.corr.stress_flags` | 55,439 / 55,439 hours equal |

by1h BTCUSDT equals the lake's Bybit BTCUSDT LAST 1h close on all 17,949 overlapping bars (return diff 0.0). The Bybit stress clock is therefore taken from the lake's BTC series (from 2020-09-01), because by1h starts 2024-12-01, too late for a full 2,160 h window in the first IS half.

## Panel QA (D-BN1H-QA's items, computed here for STRESSCORR)

Another agent is running D-BN1H-QA for VOVREP; these numbers overlap with it and were computed independently.

| panel | files | bars | invalid (filler runs >= 3 h, bad price) | gaps | duplicates | span |
|---|---|---|---|---|---|---|
| by1h (Bybit, incl. stopped) | 775 (0 TradFi; 260 not in today's instruments) | 9,345,167 | 9 (1e-6) | 1 h | 0 | 2024-12-01 .. 2026-12-18 20:00 |
| bn1h (Binance, merged) | 180 | 3,870,647 | 12,617 (0.33 %) | 182 h | 0 | 2021-01-01 .. 2026-12-27 23:00 |

- **Binance merge rule:** main file plus refresh bars after its last bar. The seven refresh files agree with their main files on every overlapping bar (38,433-52,296 bars each). Six add 192-216 bars to 12-27 / 12-28; EOSUSDT adds none (delisted 2025-05-21).
- Two bn1h files end inside REP-CORRST-BN's HO outcome windows (LYNUSDT 12-17, PNUTUSDT 12-16): their last windows are partial (pairwise counts; the 30-stress-hour floor applies).
- **Units at the declared floors:** by1h 459 IS (>= 2,000 valid returns in both IS halves) and 494 HO (>= 1,000 in both HO halves); with >= 60 stress-hour pairs per half as well, TRT-STRESSCORR has 459 / 494. bn1h on the Bybit halves 96 / 162, and 40 on the long Binance IS halves (2021-04 .. 2023-10 / 2023-10 .. 2026-07).

## D-STRESS-HRS: BTC stress hours per half

| half | hours | H-AUD-CORR definition (q90 of trailing 2,160 h \|r\|) | ideation proxy (\|r\| > 2 sd of trailing 720 h), by1h BTC | proxy on lake BTC | Binance BTC, H-AUD-CORR definition |
|---|---|---|---|---|---|
| IS 1: 2024-12-01 .. 2025-07-01 | 5,088 | **456** | 207 | 251 | 465 |
| IS 2: 2025-07-01 .. 2026-07-01 | 8,760 | **934** | 514 | 514 | 929 |
| HO 1: 2026-07-01 .. 10-01 | 2,208 | **174** | 100 | 100 | 174 |
| HO 2: 2026-10-01 .. 12-18 21:00 | 1,893 | **337** | 142 | 142 | 339 |

- The ideation pilot's counts (207 / 514 / 100 / 142) are reproduced exactly with the proxy on by1h's own BTC. Its first IS half is low only because by1h's first 720 h cannot carry the proxy.
- **Reconciliation.** 98.7 % of proxy hours are H-AUD-CORR stress hours (Jaccard 0.52). The proxy is a stricter subset, so the spec's rule applies and **H-AUD-CORR's definition is used** for all three ids.
- The Bybit and Binance BTC clocks agree on 96 % of stress hours since 2021-04 (Jaccard 0.962).
- **Per-coin stress pairs:** by1h median 456 / 934 (IS halves) and 174 / 337 (HO halves); coins with >= 60 pairs in both halves: 492 IS, 502 HO. bn1h on the long IS halves: medians 2,042 / 1,079.

## OSA-CORR-STRESS and REP-CORRST-BN counts (no outcome values)

| | origins (>= 20 coins) | eligible coin-origins | median coins per origin | live rule non-btc_beta share | unknown (n < 300) | S < 60 pairs | Y < 30 pairs |
|---|---|---|---|---|---|---|---|
| OSA IS (2025-03-03 .. 2026-05-25) | 65 (61) | 31,156 | 520 | 0.83 | 6,702 | 5,500 | 9,579 |
| OSA HO (2026-07-06 .. 11-16) | 20 (19) | 9,540 | 502 | 0.94 | 4,890 | 4,683 | 5,525 |

- Median BTC stress hours: 230 per trailing 2,160 h window and 64-72 per outcome window.
- **REP-CORRST-BN on bn1h** (live rule unchanged). IS: 269 origins, 17,125 symbol-origins, 10,960 non-btc_beta with >= 30 outcome stress pairs (171 symbols, median 33 per origin). HO: 21 origins, 2,956 rows (166 symbols, median 157 per origin). 388 / 271 rows are 'unknown', which the live rule counts as btc_beta.
- **IS start moved.** IS origins start 2021-04-05, after Binance BTC's 2,160 h stress burn-in. H-AUD-CORR started on 2021-01-04 because its lake series begins in 2020-09.

## Metric sanity (synthetic)

- **Forbes-Rigobon.** With 800 synthetic coins, a constant beta and stress defined as the top decile of |r_btc|, the stress-hour correlation looks like a strong trait: raw partial 0.75 after controls, and still **0.42 with a linear Fisher-z control on the all-hour correlation**. With u(x) = ln(x / sqrt(1 - x^2)) the partial is **0.016**, because under constant beta u(stress corr) = u(all-hour corr) + ln(k) / 2 exactly. With a persistent stress-specific beta the u-space partial is 0.70.
- **Consequence for TRT-STRESSCORR.** It residualises u(s) on u(a) linearly, never Fisher z.
- **OSA's ranking is invariant to the adjustment.** The adjustment is monotone in rho for a common k within a window, so OSA's per-origin Spearman comparison is unaffected (check: 1.0). The 0.7-cut misclassification clause is not invariant, so a Forbes-Rigobon-adjusted cut is a registered arm.
- **Edge cases.** The mean test passes a positive mean and neither passes nor contradicts a zero mean; empty samples, Pearson below its floor and u of negative or tiny correlations all return None / NaN; the ratio bootstrap of a constant share returns the share.

## Power (PS-1 e)

| id | basis | HO power | IS power | joint |
|---|---|---|---|---|
| OSA-CORR-STRESS | placebo d_o (Spearman of S vs L against the next 720 h all-hour corr; not the target): sd 0.038 IS / 0.045 HO; HAC SE 0.0093 (61 origins, lag 8) / 0.0166 (19, lag 4) | **0.90** at a true mean gain of 0.05 (0.53 at 0.03) | 1.00 (0.94 at 0.03) | 0.90 at 0.05 |
| TRT-STRESSCORR | Fisher SE from n = 459 / 494, k = 4 | 0.50 / 0.87 / 0.99 at measured partials 0.20 / 0.25 / 0.30 | 0.50 / 0.86 / 0.99 | 0.75 at 0.25 |
| REP-CORRST-BN | parent shares shrunk by a third (0.57 IS, 0.48 HO); SE with n_eff = origins (floor) | 0.90 | 1.00 | 0.90 |

- **What the placebo showed.** Its mean d_o is negative (-0.044 IS, -0.031 HO): the stress-hour predictor forecasts the next month's all-hour correlation worse than the live estimator does. That is expected, since the placebo is the live estimator's home ground. This was seen before registering and is disclosed.
- **Upper bounds.** These powers cover OSA's mean clause only; the misclassification clause (>= 25 % lower) has no pilot. META3 found two-segment claims 2.7x optimistic.
- **IP-1.** Every HO power is >= 0.5 at the declared effects, so IP-1 does not require a later read. A 2027 read would also need a by1h refresh (IDEATION-14 data gap 4, a user decision).

## Classification and priors (charter v3)

- **OSA-CORR-STRESS is classed as own-history structural vs alternative.** The target is a coin's stress-hour correlation to BTC over the next 720 h. The candidate predictor is that same quantity's own trailing value (the stress hours of the last 2,160 h), and it **replaces** the live rule's estimator (the trailing 720 h all-hour correlation) rather than adding a conditioner to it. The stress flag is BTC's own return, one leg of the pair, so no outside series enters.
- **The 0.02 cap does not apply.** META3's 0.02 cap and its exhausted list cover 'X improves the forecast of Y beyond Y's own history', meaning incremental conditioners such as DVOL, funding or OI. This claim is the opposite direction: Y's own history against an alternative estimator.
- **Cap 0.20.** The stated HO power is 0.90 >= 0.5 at the declared gain of 0.05. Prior = min(0.50 / 3, 0.20) = **0.167**. **Counter-reading, disclosed:** if the stress subset is read as a conditioner of the all-hour correlation, the cap would be 0.02.
- **TRT-STRESSCORR:** trait, min(0.45 / 3, 0.15) = **0.150**. **REP-CORRST-BN:** replication, min(0.75 / 3, 0.20) = **0.200**. Every id has tier3a_eligible false (none is a trading claim).

## Seen before registering (disclosed)

- **Published results:** H-AUD-CORR and its post hoc Forbes-Rigobon reading (0.04 / 0.03); AUD-CORR-TF (contradicts); the corr_cache values.
- **Counts:** the stress-hour counts and per-coin pair counts above; the live rule's classification shares on by1h (0.83 / 0.94 non-btc_beta among eligible coin-origins) and on bn1h (counts).
- **Placebo:** its mean and sd.
- **Not seen:** any stress-hour correlation of a by1h or bn1h coin, any OSA outcome, any TRT persistence statistic, any REP share.
