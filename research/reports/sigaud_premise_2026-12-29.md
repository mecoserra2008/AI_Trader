# SIGAUD premise D-SIGAUD-P: the house sigma on the BY1H panel and the printed v3 vol bands (2026-12-29)

- **What this is.** Charter v3 PS-1 premise step for programme SIGAUD (IDEATION-10, 411227f: TRT-SIGBIAS, AUD-XSV3-Q90, AUD-SIG-YOUNG), run and committed **before** the registration commit. Counts and mechanics only: no statistic of any SIGAUD claim was computed on its target.
- **Code:** `src/ai_trader/research/sigaud/` (common, data, stats, premise, run, record, later), frozen at this commit. Tests: `tests/test_sigaud.py` (14, offline, pass). Outputs: `data/research/sigaud/premise_{comparator,counts,sanity,power}.json`, `daily.parquet`, `z4.parquet` (git-ignored, 8 MB).
- **Runs:** all under the governor (light slot, 1 thread, `--mb 1000`). Nothing written outside `data/research/sigaud/`; no lake write, no download, no process touched. SPYUSDT is excluded everywhere (it is not in BY1H or the xs v3 universe).
- **Pinned comparators (sha256[:16] at origin):** risk/sigma.py 6a9431bee93f037e, desk/xs.py 70fac5958ed0798e (after DESKFIX-8 e2897e0, see 1b), live/xs_v3.py 89b64e593c67d02d, research/tailx/data.py 0b472b4a39cac48c, features/vol_models.py b35aaec0e23fd854.

## 1. Comparators (PS-1 a)

### 1a. The house sigma (TRT-SIGBIAS, AUD-SIG-YOUNG)

The house stop sigma at 1h is `risk.sigma.sigma_risk` (sigma.py:467; `_rbc_point` :456). The spec in force is robust_bc: the bias-corrected robust EWMA of features.vol_models on market_frame's bars after the price-sanity filter and the listing burn-in (30 days from the first bar for first bars from 2023 on, 14 before). The SIGAUD panel computes it with `tailx.data.house_frame` (research.frame's own path, no symbol) on BY1H bars. The 24 h house sigma at a daily origin t is sqrt(24) x the 1h sigma of the bar opening at t (known at t).

| coin | as_of (UTC) | forecast bar | spec | sigma_risk | house_frame on lake bars | house_frame on BY1H bars | BY1H close = lake close (11-01..12-18) |
|---|---|---|---|---|---|---|---|
| BTCUSDT | 12-10 12:00 | 11:00 | robust_bc | 0.0094434 | rel diff 0 | 1.4e-10 | 1,149 / 1,149 |
| SOLUSDT | 12-15 15:00 | 14:00 | robust_bc | 0.0068837 | 0 | 4.3e-10 | 1,149 / 1,149 |
| HYPEUSDT | 12-17 09:00 | 08:00 | robust_bc | 0.0105619 | 0 | 0 | 1,149 / 1,149 |

All three checks pass: the spec in force is robust_bc, the panel path reproduces `sigma_risk` exactly on lake bars, and on BY1H bars to 4e-10.

### 1b. The printed v3 band (AUD-XSV3-Q90)

- **The card.** `desk/xs.py v3_context` (:342) prints, per token, `vol_1h_q90_pct` / `vol_4h_q90_pct` (:357-358). These are element 5 of the line's 7 quantiles (q05..q95) of |r| in %, rounded to 3 decimals (`_r(x, 3)`), from the latest journal line with `as_of <= now`, with its age in minutes.
- **DESKFIX-8 (e2897e0, landed during this premise).** The card now also writes `stale: age > 120 min`; the bands are still in xs.json. Every archived snapshot scored here predates it.
- **The model's own scoring.** `live/xs_v3.py score_line` (:579) scores realised |r| = |ln(C(S + h) / close_ref)| from lake 1h closes. `cov_q90_v3` counts |r| <= q90. Its coverage numbers in scores.jsonl were **not read**.

| check | result |
|---|---|
| printed q90 (xs.json) = the journal line it names, both horizons | 19 / 19 tokens (11-15 16:40, line age 36 min), 17 / 17 (12-20 14:09, 6 min), 15 / 15 (12-29 20:39, 35 min) |
| journal close_ref = lake 1h LAST close of the bar ending at S | 23 / 23 tokens on 3 lines (11-15 14:00, 12-10 23:00, 12-29 20:00), max rel diff 0 |

One mistake was fixed before the check counted. A first comparison rounded to 3 significant digits instead of xs.py's 3 decimals and matched 3 / 51. After reading `_r` it matches 51 / 51.

## 2. Mechanics and counts (PS-1 c)

### BY1H panel (TRT-SIGBIAS, AUD-SIG-YOUNG)

- **Universe.** 775 perps.
  - symbol_type in the latest instruments snapshot: '' (crypto) 401, innovation 114; 260 are not listed there (stopped).
  - No TradFi perp is in BY1H, so nothing was dropped.
  - Data end: last bar opens 2026-12-18 20:00 UTC.
- **Daily panel.** 364,525 coin-origins with a valid house sigma at t (765 coins), of which 364,257 have all 24 bars of [t, t + 24 h) valid.
- **Listing time** (stoptail.common.launch_sources): lake instruments 515, Bybit listing announcement 193, missing 67. The 63 coins with rows and no listing time are excluded from both tests (age is a control and the young bucket key).
- **TRT-SIGBIAS eligible coins** (at least 30 full origins in each half, listing known):

| segment | halves | coins | median origins per half |
|---|---|---|---|
| llm_in_sample | 2025-01-01..09-30 / 10-01..2026-06-30 | 439 | 272 / 273 |
| clean_holdout | 2026-07-01..09-23 / 09-24..12-17 | 494 | 85 / 85 |

- **AUD-SIG-YOUNG** (age by listing time in [0, 180) d, full window, pool available):

| segment | coin-origins | coins | days | age 0-30 / 30-90 / 90-180 | w median (q10) |
|---|---|---|---|---|---|
| llm_in_sample (2025-01..2026-06) | 47,068 | 381 | 545 | 30 / 18,339 / 28,699 | 0.90 (0.64) |
| clean_holdout (2026-07..12-17) | 4,953 | 66 | 170 | 0 / 1,980 / 2,973 | 0.91 (0.67) |

- **Mechanics the registration must state:**
  - **The house has no sigma in a coin's first 30 days** (the listing burn-in): the first house sigma comes at a median age of 31.6 days. So the 0-30 bucket is essentially empty, and the test covers days 30-180.
  - **n_h ("the coin's valid hours") counts TAILX-valid house-sigma bars**, so w = n_h / (n_h + 168) is 0 at a coin's first sigma and reaches 0.5 after 7 days.
  - **The pool** at t is the median ln sigma_24h of the other coins with a valid sigma at t in the same age bucket. Pool membership uses no future window, so it is point in time. All but 30 IS coin-origins had at least 5 coins in their bucket; those 30 used the all-young fallback.
- **First BY1H bar vs listing time:** within 2 days for 80 % of young coins (median 0 days). There is a tail where the panel starts up to months after launch_ts (q90 60 days). This becomes a pre-stated arm.

### xs v3 journal and snapshots (AUD-XSV3-Q90)

- **Journal.** 855 lines over 674 forecast hours. One schema (live_xs_v3.1), one model version (xs_v3-2026Q4), 23 tokens.
  - The first logged line per forecast hour is kept.
  - logged_at - S: median 4.8 min, q90 10.2 min, max 159 min; 5 lines later than 60 min.
  - data_max_ts - S <= 0.03 min on every line, so every line is point in time.

| part | forecast hours | lines | token-lines | with the 4h close by 12-29 20:00 | days |
|---|---|---|---|---|---|
| A | 11-15..12-06 | 259 | 5,956 | 5,956 | 21 |
| B | 12-07..12-29 | 414 | 9,522 | 9,453 | 19 (journal gap 12-21..24) |

- **Desk snapshots** (research/desk/<date>/<HHMM>/xs.json): 791 files, 691 with a v3 block, 100 without.
  - Line age at print: median 35 min, p90 1,026 min; **108 snapshots print a line older than 120 min** (D-XS3-PIN's count).
  - Printed rows unique by (token, bar close, line): 6,486, of which 885 come from stale lines.
- **How staleness enters the design.**
  - The primary scores each journal line on its own window (S to S + h), so a stale print cannot contaminate the model's calibration.
  - The as-printed reading is a separate arm: the printed band against the move from the snapshot's bar close, split into fresh (age <= 120 min) and stale (> 120 min).

## 3. Metric sanity (PS-1 d)

All pass (`premise_sanity.json`):
- the share rule on all-zero / all-one / empty samples;
- the mean rule on a zero / a positive differential;
- QLIKE with RV = 0 is finite under the common floor (RV + 0.01 h_house);
- the partial Spearman: a persistent synthetic trait passes, an independent one fails, and a constant b returns None;
- Christoffersen's LR runs;
- the SIGBIAS floor: ln(RV / s^2 + 0.01) is at least ln 0.01 = -4.6 when RV = 0.

**Disclosed metric property.** The mean of a log variance ratio falls with the dispersion of RV / s^2, so a coin with a heavier vol-of-vol has a lower b even when its sigma is unbiased in level. The registration therefore reports a Jensen-free level arm, b_level = ln(sum RV / sum s^2).

## 4. Power (PS-1 e)

| claim | pilot | SE | power |
|---|---|---|---|
| TRT-SIGBIAS | Fisher SE from the eligible counts (n - 6 df) | z 0.049 IS / 0.047 HO | pass at a true partial rho 0.3: 0.98 / 0.99 (at 0.25: 0.86 / 0.87) |
| AUD-SIG-YOUNG | off-target placebo: coins aged 180-330 d with the clock moved by 150 d (same pool, shrink and QLIKE), 43,890 / 9,265 coin-origins; SE scaled to the target counts | 0.0079 IS / 0.0124 HO (mean house QLIKE 0.73) | at a 2 % QLIKE gain (0.015): 0.58 IS / **0.34 HO** |
| AUD-XSV3-Q90 | off-target placebo on the 23 tokens, 2026-08-15..11-14 (before the journal): y = 1{\|r_4h\| > the token's trailing 30-day q90}, share 0.119, day-cluster SE 0.0109 over 91 days | 0.023 A / 0.024 B | pass at a true exceedance 0.15: A 0.71, B 0.68; **both parts 0.48** |

IP-1 consequences, registered with the block:
- **AUD-XSV3-Q90-L.** The two-part power is below 0.5, so this later read is registered: January-February 2027 lines, read on or after 2027-03-02, fed by the live_nn loop.
- **AUD-SIG-YOUNG-L.** HO power is 0.34, so this later read is registered too. Its data does not exist yet: young coins listed after 2026-12 need a refreshed BY1H panel, and the lake keeps 1h bars for 92 fixed symbols only. A refresh is a download, which is the user's decision, so the read is registered as `blocked`.

## 5. Decisions taken here (before registration)

- **Priors (charter v3: prior = min(analyst / 3, kind cap)):**
  - TRT-SIGBIAS: analyst 0.50, so 0.167, capped at **0.15** (trait).
  - AUD-XSV3-Q90: analyst 0.45, so **0.15** (desk audit; the 0.30 cap does not bind).
  - AUD-SIG-YOUNG: analyst 0.40, so **0.02**. The claim is that a pooled age-bucket sigma improves the forecast of a coin's next-24h variance beyond the coin's own sigma. That is META3's "X improves the forecast of Y beyond Y's history" (0 / 55 strict, cap 0.02). The ideation's "own structural vs alternative" kind would give 0.10; the lower cap is applied.
- **Nothing is tuned (TW-1).** Fixed a priori: the 0.2 rho bar, the 0.10 / 0.13 shares, the 0.01 floor, 30 origins per half, w = n_h / (n_h + 168), the 5-coin pool minimum and fallback, the 120-minute stale threshold, bootstrap mean blocks of 3 days (XSV3) and 7 days (YOUNG), and NW lag 7.

## 6. Seen before registering (disclosed)

- The counts above.
- The off-target pilots: the established-coin placebo's SE and mean house QLIKE 0.73; the pre-journal trailing-q90 placebo share 0.119.
- The 1h 4-sigma counts of two coins printed during a code test (HYPE 47 / 12,989 IS and 24 / 4,080 HO; 1000000PEIPEI 56 / 6,942 IS). These are inputs to TRT-SIGBIAS's descriptive VAR arm.
- Known before: MRA-SIG-2 (the house sigma's level is unbiased in total) and TFRISK's 1.01x all-hours ratio on TradFi.
- **Not seen:** any coin's b or its half-to-half persistence, any exceedance of a printed or journal band, any QLIKE of the house or the shrunk sigma on a young coin.
