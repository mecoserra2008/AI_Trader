# DESKAUD-2 premise step D-DESKAUD2-P (2026-12-29)

Charter v3 PS-1, run and committed **before** the DESKAUD-2 registration. Comparators reproduced from live code, proxies checked, mechanics counted, power from pilots outside the test segments. Counts and mechanics only: **no target statistic of any registered id was computed** (no sector residual correlation, no touch outcome inside a test segment, no flip share, no realised funding).

- Code: `src/ai_trader/research/deskaud2/` (`common`, `sect`, `fld`, `tier`, `decay`, `premise`). Tests: `tests/test_deskaud2.py` (11, offline, pass).
- Outputs: `data/research/deskaud2/out/premise_{sect,fld,tier,decay}.json` (git-ignored).
- Every job ran through the governor (light slot, 900 MB cap, 1 thread). One premise job hit the cap once: the REST-book proxy read 24 days of flow_1m in one query. It was re-run with one query per day. No statistic was affected.
- Nothing was written to the lake, a config, the engine, a crate, desk code or a desk loop. Nothing was downloaded.

## (a) Comparators, reproduced from live code

| number | live code (file:line) | reproduced |
|---|---|---|
| **Effective sector map** | crates/atx/src/live.rs:976-990 `sectors()` inserts `config/sectors.yaml` `sectors`, then `overrides` (later inserts win); crates/at-risk/src/live.rs:97 documents "overrides > sectors" | 112 base entries, 78 overrides (36 differ from base, none new), 112 effective. **BTCUSDT: base `meme`, effective `btc`.** Effective meme set: 12 coins, without BTC |
| Sector cluster label | crates/at-risk/src/live.rs:645-655 `clusters_of` (sector unless empty or in `ignore_sectors [other]`, plus `btc_beta` if BTC, unknown or corr > 0.7); :657-664 `correlated` (one shared label = same bet); config/risk.yaml:67, :87-95 | **41 / 41** journaled live risk decisions (data/journal/live/*/risk_decision.jsonl) carry the effective-map sector. Only 24 / 41 match the base map: all 9 BTCUSDT decisions read `sector:btc`, and the payments / defi overrides show too |
| btc_beta correlation | crates/atx/src/live.rs:994-1035 `btc_corr` (720 h of 1h last klines, aligned log returns, Pearson, min_obs 300) | 10 / 10 `data/live/corr_cache.json` values with lake 1h bars, max abs diff 6.7e-15 (GATEAUD's `corr_at`). DASH, SPY, TAO, XMR, ZEC have no lake 1h bars |
| **BTC field touch probabilities** | src/ai_trader/live/nn.py:470-495 `field_card` (index `latest` = btc_field_2026-11-13.json; `state_asof`; `card(..., moves=(0.01, 0.02, 0.03), n_paths=4000, seed=0)`; p rounded to 4 decimals); desk/geometry.py:257-279; desk/snapshot.py:266-268; field/cards.py:39-63 | **1,062 / 1,066** printed lines equal at their as_of to 1e-6 (p and close). The other 4 are catch-up lines written about an hour late on data up to their forecast hour (`data_max_ts`). At that cutoff they reproduce as well: their replay used the next bar. D-DESKAUD2-0 re-runs this with the cutoff rule |
| Tier rule | crates/at-risk/src/live.rs:240-241 `tier_for`; :877-880 (spread from the REST book, no tier = TooIlliquid); crates/atx/src/live.rs:1039-1044 `ranks()`; config/risk.yaml:80-83 | the Python port matches all 8 cases of the Rust test `tiers_from_rank_and_turnover`. A NaN spread fails every tier, as in Rust |
| **decay_24h_pct** | src/ai_trader/desk/xs.py:43 (phi 0.85 / 8 h), :193-198 `decay_cost`, :201-231 `funding_stats` (window mean, ticker interval) | **89 / 89** tokens of the three post-fix snapshots (07:39, 08:09, 08:39 UTC today) equal exactly, using the live function on lake funding. At 08:09, 6 of the desk's numbers used prints up to 00:00 because the 08:00 print was not yet in the lake when the desk read it. With the lake as of the snapshot time they would differ (83 / 89). That is an ingestion-timing fact, not a formula difference |

**GATEAUD's "BTCUSDT filed under meme" is a false alarm for the live rule.** The engine applies the overrides, and every journaled decision proves it. DCHK-5's D-SECT-2 (the desk's *printed* sector ignores overrides) is not duplicated here. AUD-SECT uses the effective map.

## (b) Proxies

- **AUD-SECT labels** are the 2026-11-08 CoinGecko snapshot plus manual overrides. `config/sectors.yaml` has been unchanged since it was added (ffeccc0). Applying it to 2021-2026 history puts hindsight in the label. This is disclosed, not fixable. Only origins from 2027 are label-clean (later read H-AUD-SECT-L).
- **5m klines as a 1h source.** The 1h close is the close of the 5m bar opening at hh:55. It equals the lake 1h close on **all 422,454 overlap hours** of 49 symbols (max abs log diff 0). So the k5 fill is exact where both exist.
- **Tier proxy.** Rank and turnover are COSTAUD's previous-day values among collected linear perps (97.7 % agreement with the venue rule; COSTAUD premise).
- **Spread proxy for AUD-TIERFLAP.** I compared the REST books recorded in research/desk/*/*/tape.json (12,764 books matched, 88 symbols, 11-15 .. 12-29) with the flow_1m minute spread of the same minute:
  - median ln(REST / minute) is -0.0004 (p10 -0.35, p90 +0.23);
  - 93.5 % fall in the same tier spread band (3 / 10 / 30 bp).
  - These books are mostly liquid desk symbols, so this checks the level only. The minute's time-weighted average smooths 3 s draws, so a minute-based flip share is a lower bound for the live single reading. The 3 s arm uses COSTAUD's decision-candle spread.
- **Field truth.** The card's window starts at its bar close T and its horizons are whole hours. So Bybit 1h bars give the exact window extreme (h bars opening in [T, T + h)), and no 1m data is needed. All 5,466 IS and 1,080 HO 4h origins have all 24 truth bars.

## (c) Mechanics and counts (no outcome)

**AUD-SECT** (weekly Monday origins; eligible = labelled, non-btc_beta at the origin, at least 300 outcome hours):

| | IS 2021-01-04 .. 2026-05-25 | HO 2026-07-06 .. 2026-11-23 |
|---|---|---|
| origins / with a within-sector pair | 282 / 225 | 21 / 21 |
| eligible coins per origin (mean / max) | 20.7 / 89 | 87.9 / 102 |
| btc_beta share of labelled coins | 42 % | 15 % |
| within / cross label pairs | 17,404 / 121,114 | 10,201 / 71,776 |

- IS within pairs by year: 146 (2021), 199, 986, 1,218, 8,521 (2025), 6,334 (2026). The pair-weighted IS estimate is therefore **dominated by Dec 2024 .. May 2026**, when the 5m klines widen the cross-section. This is stated in the registration.
- Labelled coins: 103 (non-BTC, not `other`). 102 have 5m klines; 52 have lake 1h bars, 22 of them before 2024.

**AUD-FLD:**
- The live field was fit through **2026-11-13 22:00** (train 2020-09 .. 2026-11-13).
- The IS replay (2024-01 .. 2026-06) and the HO replay before 11-14 are therefore **inside the field's fit window**. Only 264 of the 1,080 HO origins, and the printed lines, are out of fit.
- The frozen cutoff field (fit to 2026-07-01) is the out-of-fit version of the same model on the whole HO. It is a registered arm.
- 1,066 printed lines run 11-13 20:03 .. 12-29 08:03, all from btc_field_2026-11-13.json.

**AUD-TIERFLAP:**
- Population = rank and turnover admit mid or illiquid, not liquid. Part A: 23,293 decision rows on 9 days. Part B: 143,318 rows on 24 days.
- November has collector gaps: a tier needs the previous day at least 50 % covered.
- 202 crypto symbols.

**AUD-DECAY (Binance):**
- 180 perps, prints to 2026-11-30.
- Eligible origins (pct >= 0.90 or <= 0.10, no switch within +-7 d, complete 24 h): **IS 19,466** (7,426 top, 12,040 bottom) and **HO 3,059** (1,451 / 1,608).
- The formula's expected payer cost is <= 0 at 1,893 (IS) and 164 (HO) of them. Those origins are dropped and counted.
- Interval mix: IS 4 h 6,167 / 8 h 13,259 / 1 h 40; HO 4 h 2,071 / 8 h 988.
- HO origins end about 2026-11-23, because the +-7 d switch rule needs data to t + 7 d.

## (d) Metric sanity

- Pair correlation: a constant series gives NaN; all-NaN gives NaN; fewer than 300 complete hours gives NaN and the pair is dropped and counted.
- The ratio-of-sums Delta on empty input is NaN, and its verdict is inconclusive.
- `decay_cost` equals the closed form at 8 h (3 terms) and 1 h (24 terms) to 1e-15.
- REALISED <= 0 gives y = -inf (lowest rank, as in READAUD). EXPECTED <= 0 is dropped.
- The decay median test handles -inf and refuses n < 30.
- The flip share with the two-way cluster SE was checked on synthetic data (tests).

## (e) Power (pilots outside the test segments; only SEs kept)

- **AUD-FLD:** live-field replay on the 2,184 4h origins of 2023 (before IS). The NW SE of the per-origin mean of (y - p), scaled to the segment sizes:
  - IS 0.0009 / 0.0016 / 0.0046 (1h / 4h / 24h);
  - HO 0.0021 / 0.0036 / 0.0103.
  - So the HO MDE (one-sided 5 %, 80 % power) is |bias| of about 0.035 / 0.039 / 0.056, against the 0.03 band. Power is much better than the ideation's guess. No bias was printed.
- **AUD-SECT:** no out-of-segment pilot exists. Before 2021-01 only LINK and LTC have 720 h of history, and they have no within pair. So PS-1(e) is not met, which is disclosed. The ideation's SE guesses (IS about 0.012, HO about 0.02) stand. HO power at a true Delta of 0.10 is about 0.5, hence the later read.
- **AUD-TIERFLAP:** no out-of-segment data (flow starts 11-07). The ideation's SE about 0.01 stands. Part A's two-way clusters have df 8.
- **AUD-DECAY:** no pre-IS Binance period. From READAUD's Bybit decay arm and the counts: SE of the median about 0.03 (IS) and 0.06 (HO).

## Consequences for the registration

1. AUD-SECT uses the effective map (overrides applied). Its IS is mostly 2025-26. A label-clean later read (2027-H1) is registered.
2. AUD-FLD's segments are kept as in the ideation. The fit-window overlap is disclosed, with three arms: out-of-fit HO origins, the cutoff field on HO, and every printed line. The later read on 2027-Q1 printed lines is the only fully clean test of the printed number.
3. Analytic companions are registered for every id, so a strong effect can pass the program-wide deflation:
   - SECT: t on the NW SE;
   - FLD: normal on the NW SE;
   - TIERFLAP: t on the two-way cluster SE;
   - DECAY: a week-clustered t on share(y < ln 0.8) > 0.5.
4. RB-1: each test refuses to start until D-DESKAUD2-0 passes. That covers the replay of every printed line at its data cutoff, the journal sectors, corr_cache, the decay reproduction, the tier port and at least 10 PIT spot checks per source.
