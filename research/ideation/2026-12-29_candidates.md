# IDEATION 2026-12-29: new hypotheses testable with the data on disk

**Status.** Candidates only. Nothing here is registered, tested, committed or downloaded. The desk registers and launches the chosen programmes (docs/RESEARCH_PROTOCOL.md: register first, then test).

**Provenance.**
- Inputs read: CLAUDE.md; docs/RESEARCH_PROTOCOL.md (§3a); docs/DATA_SOURCES.md; config/schema.yaml; research/papers/2026-12-28_program/facts/facts.md §1, §3, §4.1; research/reports/meta_2026-12-26.md and meta2_2026-12-27.md; research/ledger/trials.yaml; research/PIPELINE.md; research/hypotheses.yaml (all 2,011 ids, searched by keyword for every idea); research/hypotheses_results.jsonl (latest verdicts of the closest ids).
- Data inventory: partition listings, parquet metadata, and one light DuckDB coverage query run under the governor (`--slots light --mb 900`, peak 467 MB, name `ideation`). No outcome, return or forecast statistic was computed, so no candidate below has been looked at in the data.
- Files: this report and `research/ideation/2026-12-29_candidates_top40.csv` (one row per top-40 candidate with every field below).

## 0. Summary

- **Raw ideas screened: 213.** The ideas come from crossing targets × conditioners × horizons × universes (section 2). 46 survived the screens. Adding the XSPIT family primary gives **47 fully specified candidates**: the **top 40** by expected information value (EIV) are below, and the other 7 are listed under the cut.

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | kept as a candidate | 46 |
| DUP | near-duplicate of a registered id | 57 |
| VAR | folded into a kept candidate as a variant or arm | 27 |
| LOW | passes screens, information value too low | 36 |
| EXH | exhausted / low-yield direction, no new angle | 22 |
| POW | underpowered on the data we have | 12 |
| DATA | needs data not on disk | 11 |
| LAH | look-ahead / non-PIT source | 2 |

- **Seven programmes**, ranked by programme EIV (primary EIV plus half the EIV of its top-40 secondaries):

| # | programme | what | primary hypothesis | prior | MDE of the primary | data | in top 40 | programme EIV |
|---|---|---|---|---|---|---|---|---|
| 1 | **SURF** | Options surface -> realised distribution (BTC/ETH) | SURF-1: A variance-premium-rescaled 7-day risk-neutral density forecasts BTC/ETH 7-day log returns better than log-HAR-t | 0.183 | IS N_eff ~500 (weekly-equivalent, 2 assets): d >= 0.11 sigma_d; HO N_eff ~39: d >= 0.40 sigma_d, so the HO read is likely inconclusive unless the gain is large; the 1d arm gives HO N_eff ~250 (d >= 0.16 sigma_d) | lake alt_series source=deribit_svi (2020-01..2026-12, 08:00 UTC, known +1 min); Bybit 1h last bars; data/research/options monthly parquets for a smile-reconstru… | 7 | 1.42 |
| 2 | **CORR** | Correlation and dispersion forecasting (crypto, futures, crypto-TradFi) | CORR-1: The next-7-day average pairwise correlation of the L-universe alts is forecast better by a HAR on Fisher-z with DVOL, funding dispersion and OI build-up than by EWMA and DCC | 0.165 | IS N_eff ~280: d >= 0.15 sigma_d; HO N_eff ~26-50: d >= 0.35-0.49 sigma_d | lake bars bybit 1h (92 symbols, 2020-03+), lake funding, open_interest 4h, DVOL | 6 | 1.31 |
| 3 | **XSP** | New persistent characteristics on the point-in-time perp panel | XSP-0: At least one of five new persistent characteristics (leverage build-up, illiquidity, taker chase, MAX, realised skew) has a daily rank IC of its registered sign beyond IX and XS1 on the point-in-time perp panel | 0.049 | IS ~280 weeks, sd(IC) ~0.08: mean IC >= 0.012; HO 26 weeks: >= 0.039 (IX's HO IC was -0.0365) | trendx daily/c4h panels, casclong bn1h (Binance 2021+, OI and taker-buy), lake open_interest 4h (92, 2020-08+) | 8 | 0.97 |
| 4 | **LIQ** | Point-in-time liquidity and cost measurement | LIQ-1: The Abdi-Ranaldo close-high-low estimator on 1h bars predicts each perp's measured quoted half-spread (flow_3s) with cross-sectional Spearman >= 0.7 and a log-log calibration slope in [0.8, 1.25] | 0.087 | n = 240 symbols: SE(Spearman) ~0.03; detects Spearman 0.70 vs 0.50 with power > 0.99. All data are post-cutoff: this is a clean_holdout-only claim with an internal date split | lake flow_3s (2026-11-07..12-28; LAKE-TIEBREAK reader for the 12-09..12-18 duplicate window; skip stale .tmp files) | 5 | 0.84 |
| 5 | **POS** | Cross-venue positioning -> funding regime and vol (extends FUNDR-F1) | POS-1: A walk-forward one-factor positioning index (Bybit funding, Deribit perp funding, CME basis over T-bill, RR25_30, Bybit account buy ratio) improves the 72h funding-regime forecast beyond the FUNDR-F1 design | 0.150 | IS ~5,200 prints, N_eff ~580: d >= 0.10 sigma_d; HO ~540 prints, N_eff ~60: d >= 0.32 sigma_d | lake funding (Bybit 2020+), alt_series deribit perp_funding_8h (2019+), xfund cme_obs (daily), deribit_svi rr25_30, lake ls_ratio 4h (2021-08+) | 5 | 0.84 |
| 6 | **COTR** | Positioning (COT) -> futures risk, trend reversals and the futures sleeve | COTR-1: Speculator crowding (COT net/OI z156) predicts larger next-4-week semivariance against the crowd's side beyond HAR-RS, pooled over the COT-covered futures | 0.133 | IS ~1,060 weeks x M_eff ~4.4 / 4 overlap: partial r >= 0.065; HO 26 weeks: r >= 0.46 (HO likely inconclusive; book-level / forward judgement per charter 8) | data/research/cotx/panel.parquet (release-dated, shifted/shutdown flags; legacy 1986+, disaggregated 2006+), futures panel daily (2000+) | 5 | 0.81 |
| 7 | **XMAC** | Cross-asset and macro stress -> crypto and TradFi vol | XMAC-1: Crypto weekend realised variance predicts Monday ES/NQ realised variance beyond Friday VIX9D and a log-HAR | 0.183 | IS ~320 weekends: partial r >= 0.14; HO 26 weekends: partial r >= 0.49 (inconclusive likely; forward read recommended) | data/research/cotx/raw ES_F, NQ_F daily (2000+); data/raw/ext IDX_VIX9D_1d (2011+); lake Bybit 1h (2020-03+) | 4 | 0.72 |

- **Recommended first, in parallel: CORR, SURF and COTRISK.** Run XSPIT next, with LIQ-1 as its first step; then POSFAC and XMACRO. Section 5 gives the reasons. The order departs from the mechanical ranking in one place: COTRISK (programme EIV 0.81) goes ahead of XSPIT (0.97), LIQPIT (0.84) and POSFAC (0.84).
  - XSPIT's total is inflated by seven correlated secondaries with low priors. They share one data path and one failure mode (the cost wall that sank XSEW, XSD and XSX), and its monetisation id (XSP-7) needs LIQ-1's costs first.
  - LIQ-1 is best run as XSPIT's first step rather than as a separate block.
  - POSFAC's payoff is capped by the desk funding gate it would improve (a +0.04 Sharpe §3a gate), and its crowding-to-vol arm partly re-reads the registered, untested H-LEV6.
  - COTRISK's primary has 1.7× the EIV of XSPIT's. It aims at v1c's identified weakness: the futures sleeve's bad weeks are co-reversals of mature trends (FUT-TAIL, SQUEEZE-HEDGE). The four programme scores within 0.81–0.97 are inside the noise of the EIV inputs.
- **Expectations, in plain words.** The median top-40 prior is 0.117 and the mean 0.109; the priors sum to 4.3, so about **4 of the 40 should survive** strictly, and META2's calibration gap says fewer. Most holdout reads will be inconclusive, because the holdout is 26 weeks long. Every programme is built so that a null closes or bounds something the desk currently assumes.

## 1. Data inventory (verified on disk, 2026-12-29)

PIT column: **native** = stamped at publication, never revised; **vintage** = every revision kept as its own row; **revisable** = vendor history is not point in time.

| dataset | location | coverage | frequency | PIT | notes found today |
|---|---|---|---|---|---|
| Bybit perp bars, last | lake `bars/venue=bybit/price_type=last` | 92 symbols, 2020-03-25 .. 2026-12-28 (1h, 4h, 1d) | 1h / 4h / 1d | native | **5m is BTC only and ends 2026-09-27**; 15m is 2 symbols (2024-01 .. 2026-11-07) |
| Bybit mark / index bars | lake `price_type=mark/index` | mark: 92 symbols from 2026-10-01; index 1h: 18 symbols from 2020-03 | 1h / 4h / 1d | native | the premium index (last vs index) can be rebuilt back to 2020 for 18 symbols |
| Bybit broad PIT panels | `data/research/trendx/{daily,c4h}_panel.parquet` | **614 perps incl. 220 delisted**, 2020-03 .. 2026-12; with funding, turnover and PIT membership | 1d / 4h | native, survivorship-safe | the best cross-section on disk |
| Bybit 1h with OI and taker flow | `data/research/casclong/by1h/` | 775 symbols, 2024-12-01 .. 2026-12 (`oi`, `bq` taker-buy quote volume, `n` trades) | 1h | native | |
| Binance USD-M 1h with OI and taker flow | `data/research/casclong/bn1h/` | 180 symbols, 2021-01-01 .. 2026-12 (`oi`, `bq`, `n`) | 1h | native | **survivorship not verified**: the list may be today's survivors |
| Binance bars (lake) | lake `bars/venue=binance` | BTC only: 1h 2017-08 .. 2026-08, 1m 2023-01 .. 2026-08 | 1h / 1m | native | |
| Funding | lake `funding` | 92 symbols, 2020-03 .. 2026-12-29 | 8h | native | |
| Open interest | lake `open_interest` | 4h: 92 symbols from 2020-08; 1h: 1 symbol from 2026-10 | 4h | native | |
| Long/short account ratio | lake `ls_ratio` | 4h: 23 symbols from 2021-08; 1h: 1 symbol from 2026-10 | 4h | native (self-archived) | |
| Liquidations | lake `liquidations` | 239 symbols, **2026-11-08 .. 12-29** (631,571 prints) | event | native | 7 weeks of one regime: event claims are underpowered |
| Order flow `flow_3s` (+ `flow_1m`) | lake | 240 symbols, linear **and spot**, 2026-11-07 .. 12-29 (52 day partitions) | 3s / 1m | native | has quoted spread, depth (25/100 bp), OBI, OFI, microprice; LAKE-DUP window 12-09 .. 12-18 (use the LAKE-TIEBREAK reader; 4 GB of stale `.tmp` files to skip) |
| `flow_bars` | lake | 51 symbols, 2026-05-11 .. 12-27 | 15m / 1h | native | aggressor buy/sell volume, trade counts, max trade |
| `trades_raw` | lake | 51 symbols, 2026-11-04 .. 11-10 only | tick | native | rolling retention: not a history |
| Instrument snapshots | lake `instruments`, `data/catalog`, `data/research/bybit_universe` | 47,380 rows | daily snapshots | revisable at source, PIT by self-archiving | needed to rebuild PIT universes |
| DVOL | lake `alt_series source=deribit dvol_close` | BTC, ETH, **2021-03-24** .. 2026-12-28 | 1h | native | |
| Deribit perp funding | lake `alt_series source=deribit perp_funding_{1h,8h}` | BTC, ETH, 2019-06 .. 2026-12 | 1h / 8h | native | |
| Deribit surface summary (SVI) | lake `alt_series source=deribit_svi` | BTC, ETH, 2020-01-01 .. 2026-12-28: ATM 7/30/90, RR25 and BF25 at 7/30/90, term slopes 30/7 and 90/30, 30d basis | daily 08:00 UTC (known +1 min) | native | the fitting code's input window should be re-checked before use (META2 rule 5) |
| Deribit option prints (irreplaceable) | `data/research/options/` (BTC 2020-01 .. 2026-11), `options_eth/` (2024-11 .. ) | per instrument per hour: n, volume, vwap, last IV, mark, index, block count | hourly aggregates | native | trades, not quotes. **Never delete** |
| Deribit option ticks | `data/research/deribit_ticks/{btc,eth}` | 2024-11-21 .. 2026-12-27 (768 days) | tick | native | aggressor side, IV, block, combo, liquidation flags |
| Deribit recorder | `data/research/deribit_rec/` | from 2026-12-25 | 100 ms trades, 1 min top of book / forwards | native | 4 days: too short for anything but forward reads |
| Tardis samples | `data/research/tardis_deribit/` | first day of each month from 2019-04 | quotes | native | licence: never commit row-level derivatives |
| Deribit perp bars | lake `bars/venue=deribit` | 2 symbols, 2020-01 .. 2026-10-10 | 1h | native | |
| CME basis | `data/research/xfund/cme_obs_{BTC,ETH}.parquet` | 1,640 daily rows | daily | native | |
| Futures panel | `data/research/cotx/raw` (57 files) + `trendsr/raw` (26) | 46 markets + ETFs + cash indices, mostly 2000-09 .. 2026-12-22 | daily OHLC | native (yfinance continuous front) | displayed volume is unreliable (v11u §2); no second-nearby contracts (no basis-momentum) |
| V11 sleeves | `data/research/trendsr/daily_futures.parquet` | V0 and per-class sleeves (Ags, Bond, Crypto, Equity, FX, Metals, OilGas), ~6,300 days | daily | frozen spec | |
| COT | `data/research/cotx/panel.parquet` (+ `data/cftc`, `raw/cftc`) | 28 markets; legacy 1986-01 .., disaggregated 2006-06 .. 2026-12-18; release-dated with `shifted` / `shutdown` flags | weekly | native (release-dated) | |
| FRED / ALFRED | lake `alt_series source=fred` (~45 series, vintages) + `data/research/macro` (29 daily series with `first_seen_ts`) + `raw/ext/fredmd` | NFCI / ANFCI weekly vintages from 1971; CPI / PCE families, PAYEMS, UNRATE, GDP, GDPNOW; DTWEXBGS 2006+; DFII10, DGS2/10/3MO, T10YIE, VIXCLS 1990+ | daily / weekly / monthly | vintage | **HY OAS only from 2023-11 on disk** |
| Equity vol indices | `data/raw/ext/IDX_*` | VIX and SKEW 1990+, VIX3M 2006+, VVIX 2007+, VIX9D 2011+, VIX6M; SPX, NDX | daily | native | |
| ES / NQ intraday | `data/raw/ext/{ES,NQ}_F_1h` | 2024-08-01 .. 2026-12-22 (5m only from 2026-10) | 1h | native | |
| Events | `data/research/news/events/events.parquet` | 288 rows: FOMC 87 (+3 unscheduled), CPI 83, NFP 83, halvings, ETF rulings; `schedule_known_ts` | event | native | the lake tables `events_calendar` and `text_items` are **empty** (no partitions) |
| News / attention | `data/research/news/{features,gdelt,rss,alt}` | daily features 2020-04 .. 2026-11 (GDELT attention/tone, on-chain counts, event proximity); GDELT timelines 2017+ (bitcoin, crypto, blockchain); Wikipedia edits, HN, Fear & Greed | daily / hourly | native (on-chain inputs revisable) | |
| Geopolitical / issuer sentiment | `data/research/sent/features_{market,issuer}.parquet` | 2024-09-16 .. 2026-12-06; GDELT GRI by region; 20 stock tickers | daily | native (lexicon) | LLM scores (`sent_llm`) are forward-only |
| Fear & Greed, stablecoins | lake `alt_series alternative_me / defillama` | 2018-02+ / 2017-11+ | daily | native / **revisable** | |
| Participant features | `data/research/participants/features_1m` | 5 coins, 62 days (2025-08 .. 2026-11), L2-derived | 1m | native | |
| Stock fundamentals | `data/research/fundx/panel.parquet`, `eq/big360` | 2,568 names, monthly, 2012-06 .. 2026-05 | monthly | snapshot (survivorship) | FUNDX 0/14 |
| Cross-venue odds and ends | `data/research/xvenue` | USDC/USDT 1m 2026-08-03 .. 11-13; 1s books for 10 TradFi perps | 1m / 1s | native | |
| Not available | | IBKR (probe never run), Polymarket (2 snapshots), token unlocks, ETF flows, auction calendar, second-nearby futures | | | |

## 2. Method

### 2.1 Generation

Raw ideas came from crossing four lists:
- **Targets:** realised vol, jumps, tail and skew risk, vol-of-vol, correlation, dispersion, relative value as log ratios, funding, OI, liquidity and spreads, order-flow toxicity, regime transitions, cross-asset spillovers.
- **Conditioners:** positioning (funding, OI, L/S ratio, COT); options (term structure, skew, butterfly, put-call volume, DVOL, implied density); flow (imbalance, trade size, taker chase); macro (real yields, dollar, NFCI, inflation vintages); attention and sentiment; calendar only where a payer can be measured; cross-sectional ranks; lead-lag.
- **Horizons:** minutes to months.
- **Universes:** BTC/ETH, the L core, the broad PIT panel, futures classes, crypto ↔ TradFi.

Following the charter, I favoured **persistent targets and measurement-stage claims**. Each monetisation claim is a separate id with a registered break-even.

### 2.2 Screens, in order

1. **Novelty.** Each idea was searched by keyword in all 2,011 registry titles and statements, and the closest ids are cited. Three outcomes:
   - DUP: the claim is already registered, including the same claim at another horizon.
   - VAR: the idea becomes an arm of a kept candidate.
   - Registered but **untested** (no result row): I point to the existing id instead of a new one (section 6).
2. **Exhausted directions** (META2 D-META2-9): external strategies; clock and calendar rules in liquid perps; carry and basis against cash; option monetisation at our costs; VIP0 market making; gamma/flow option signals; vol-forecast risk uses; pairs and spreads streams. An idea in one of these was dropped unless it had a genuinely new angle. Two kept candidates sit next to exhausted cells, and each says why: CORR-6, the correlation sibling of E6, tested once at book level; and XSP-7, which runs cross-section at honest per-coin costs.
3. **Data sufficiency and power.** For example: liquidations since 2026-11-08; flow_3s 51 days; HY OAS from 2023-11; USDC/USDT 3.5 months; a 23-coin L/S cross-section; 26-week holdout.
4. **Look-ahead.** Revisable vendors (DefiLlama, on-chain), LLM sentiment used historically, survivorship lists, yfinance volume.
5. **Prior** (section 2.3) and **EIV** (section 2.4).

### 2.3 Prior rule (META2 D-META2-12 rule 10)

prior = min(analyst prior / 3, cap). The cap is the S_all rate (facts.md §1.3) of the most restrictive cell that applies:

| cell | rate | when |
|---|---|---|
| vol forecast | 0.199 | a new regressor or model beats a vol / density baseline (the classic "beats HAR" claim) |
| vol / risk | 0.165 | correlation, dispersion and covariance targets, relative vol |
| persistent | 0.156 | funding-regime forecasts |
| relative value | 0.151 | (context) |
| cost | 0.087 | spread and impact measurement |
| mixed persistence | 0.073 | skewness targets |
| standalone monetisation | 0.071 | |
| near-martingale | 0.049 | **returns (including cross-sectional relative returns), reversal hazards, regime entries**: META2 rule 9 codes conditional claims about a persistent quantity as near-martingale |
| academic source | 0.046 | published anomalies (Amihud, MAX, skewness, the stock-bond inflation link) |
| overlay | 0.045 | anything bolted onto a book (META2: ≤ 0.05) |

### 2.4 Expected information value

EIV = prior × V × F + 0.02 × L.
- **V** (payoff if true):
  - 5 = raises a book's Sharpe or adds a sleeve;
  - 4 = opens a monetisation path or fixes a bias in book research;
  - 3 = upgrades a live desk tool or the book's risk model;
  - 2 = improves a context forecast;
  - 1 = descriptive.
- **F** (feasibility, 0–1): data, power and PIT risk on the data we have.
- **L** (what a null teaches, 0–3): 3 closes a direction, 2 bounds a desk assumption, 1 is minor.

Programme EIV = primary EIV + ½ × the EIV of the top-40 secondaries. The half-weight stops many correlated secondaries from dominating.

### 2.5 Statistics (house rules, ARCHITECTURE §1)

- Log returns, vol-standardised. Spreads and relative quantities are log ratios.
- Student-t density baselines.
- QLIKE for variance forecasts; Fisher-z MSE or Stein loss for correlations; log score and CRPS for densities.
- One-sided Diebold–Mariano with Newey–West lags at least the horizon; MCS where models compete.
- Panels:
  - time-series panels use Driscoll–Kraay or time-clustered SEs;
  - cross-sections use Fama–MacBeth with NW over daily slopes.
- Walk-forward fits only.
- IS/HO split at 2026-07-01.
- DSR / Holm at `ledger.n_trials(family)`.
- **MDE convention:** one-sided 5 %, power 80 %:
  - mean effect ≥ 2.49 / √N_eff in σ units;
  - for an IC, ≥ 2.49 · sd(IC) / √T.
  - The holdout has 181 days (26 weeks), so most HO reads at weekly or longer horizons are expected to be inconclusive. Those claims are judged IS plus forward or at book level (charter 8), and each block says so.

## 3. Screening results

- **DUP (57).** The registry is dense on three things:
  - news/attention → vol (H-NEWS1/3, WMN-*);
  - funding/COT/RR/F&G → returns (WS08-*, COTX-*);
  - microstructure: OFI, Kyle λ, impact, VPIN in MM (WS10-*, RELX-*, WKMMF-*).
  
  Almost every "X predicts returns" idea is a duplicate.
- **VAR (27).** Folded into kept candidates as registered arms, e.g.:
  - the 90/30 slope inside SURF-2;
  - ES intraday RV inside XMAC-3;
  - hedger pressure and COT OI inside COTR-1;
  - funding dispersion inside CORR-1/2.
- **LOW (36).** Direction ideas with no payer (VIX → BTC returns, dominance, hash rate), clock descriptives, and textbook TradFi vol facts with no use for us.
- **EXH (22).** Option monetisation (straddles, RND-informed VRP, gamma scalping, BTC/ETH dispersion), flow-based option signals (put/call, blocks), calendar rules (expiries, sessions, CME roll), VIP0 MM, external strategies, direction ML, vol-gated trend overlays, cross-sectional funding carry (E2).
- **POW (12).** Mostly anything on liquidations (7 weeks), the USDC/USDT basis (3.5 months), HY OAS (from 2023-11), CME-BTC COT, one holiday season, the 4-day options recorder, and the 20-ticker issuer sentiment.
- **DATA (11).** Implied BTC-ETH correlation (no ETHBTC options), second-nearby futures, ETF flows, token unlocks, auction calendar, Polymarket history, trade-level VPIN history, index-fund rebalances, announcement history, missing futures markets.
- **LAH (2).** Stablecoin supply (DefiLlama revisable) and yfinance-volume liquidity screens.


## 4. The programmes and their candidates (top 40, ranked by EIV inside each programme)

Each block is registrable as one id-prefix block with one primary. Priors are min(analyst prior / 3, cap cell); EIV = prior x V x F + 0.02 x L (section 2.4). `rank` is the global EIV rank.


### 4.1 SURF: Options surface -> realised distribution (BTC/ETH)

Candidates in the top 40: 7 of 7; summed EIV 2.35; primary **SURF-1**.


#### SURF-1 (PRIMARY; rank 2; raw V05): A variance-premium-rescaled 7-day risk-neutral density forecasts BTC/ETH 7-day log returns better than log-HAR-t

- **H0 / H1:** Mean log-score difference (RND* minus HAR-t) <= 0 / Mean log-score difference > 0.
- **Target:** density of the 7d log return (08:00 UTC origins), evaluated by log score; PIT histogram and CRPS secondary.
- **Conditioner:** Deribit 7d smile (ATM, RR25, BF25 at 08:00 UTC) turned into a density by Breeden-Litzenberger on a vanna-volga interpolated smile; one variance scale kappa fitted on 2020-01..2023-12 only, then frozen.
- **Horizon / universe:** 7d (daily origins); 1d arm from the same smile scaled by sqrt(1/7) / BTC, ETH.
- **Data:** lake alt_series source=deribit_svi (2020-01..2026-12, 08:00 UTC, known +1 min); Bybit 1h last bars; data/research/options monthly parquets for a smile-reconstruction check.
- **Test and inference:** per-origin log-score difference; Newey-West (lag 7) one-sided t on the date-averaged BTC/ETH difference; 90 % MCS over {HAR-t, GARCH-t, RND*, 50/50 RND*+HAR-t}; Berkowitz LR for calibration. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (new label SURF; add to the FORECAST regex in research/ledger/trials.yaml); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a (measurement).
- **Prior:** analyst 0.55 / 3 = 0.183, cap 'vol forecast' 0.199 -> **0.183**. V 3, F 0.8, L 2 -> EIV **0.479**.
- **Novelty (closest ids):** No registered id uses an implied density (0 hits for risk-neutral / RND / implied density). Closest: H-WS08-22 and H-VCL4 (DVOL level in HAR; HO supports), H-WS08-12 (implied predictors move the tails), H-JD1, H-FLD1, H-WS04-6. Extends two holdout survivors.
- **MDE (one-sided 5 %, power 80 %):** IS N_eff ~500 (weekly-equivalent, 2 assets): d >= 0.11 sigma_d; HO N_eff ~39: d >= 0.40 sigma_d, so the HO read is likely inconclusive unless the gain is large; the 1d arm gives HO N_eff ~250 (d >= 0.16 sigma_d).
- **Look-ahead risks:** The SVI summary must use only prints <= 08:00 UTC: reproduce one published SVI value and check timestamps first (META2 rule 5). kappa fitted on IS only. The smile-to-density method is fixed at registration.
- **What a null teaches:** Options add only the ATM level (already in VCL4); smile shape is not worth a desk tool.

#### SURF-2 (top 40; rank 3; raw V01): The implied term slope ln(IV7/IV30) improves the 7-day realised-variance forecast beyond log-HAR + IV30 (vol expectations hypothesis)

- **H0 / H1:** QLIKE(HAR+IV30+slope) >= QLIKE(HAR+IV30) for 7d RV / lower QLIKE with the slope.
- **Target:** next-7d realised variance (sum of squared 1h log returns); secondary: EH slope beta in ln RV7_fwd - ln RV30_trail on ln IV7^2 - ln IV30^2 (H0 beta = 0; beta = 1 reported).
- **Conditioner:** iv_ts_slope_30_7 (and the 90/30 slope as an arm).
- **Horizon / universe:** 7d (daily origins) / BTC, ETH.
- **Data:** deribit_svi (2020-2026), DVOL hourly (2021-03+), Bybit 1h bars.
- **Test and inference:** DM one-sided on QLIKE, NW lag 7, date-averaged over assets; EH regression with HAC. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (SURF); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.50 / 3 = 0.167, cap 'vol forecast' 0.199 -> **0.167**. V 2.5, F 0.9, L 2 -> EIV **0.416**.
- **Novelty (closest ids):** No EH-of-vol-term-structure id. Closest: D-O6F-1e (term baseline for FOMC only), H-OPTW1-10 (calendar trade keyed on IV7/DVOL), H-VCL4.
- **MDE (one-sided 5 %, power 80 %):** IS N_eff ~335 per asset: d >= 0.14 sigma_d; HO: d >= 0.49 sigma_d.
- **Look-ahead risks:** as SURF-1 (SVI timing).
- **What a null teaches:** The term structure carries no information about the vol path beyond the level; drop TS inputs from desk vol tools.

#### SURF-6 (top 40; rank 11; raw V06): Implied-vol inputs (ln IV7^2/RV_HAR and RR25) lower the FPT touch log score for BTC/ETH

- **H0 / H1:** TLS(GLM-L + implied) >= TLS(GLM-L) - 0.1 % / TLS lower by more than the 0.1 % margin.
- **Target:** FPT touch events (+/- k sigma within 24h/72h, as registered in fpt_s3).
- **Conditioner:** implied/realised ratio, RR25.
- **Horizon / universe:** 24-72h / BTC, ETH.
- **Data:** FPT pipeline outputs (data/research/fpt), deribit_svi.
- **Test and inference:** DM one-sided on per-origin TLS, NW lag 24/72 h; reproduce the published GLM-L number first. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (fpt_ label); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.40 / 3 = 0.133, cap 'vol forecast' 0.199 -> **0.133**. V 3, F 0.75, L 2 -> EIV **0.339**.
- **Novelty (closest ids):** H-FPT-22 showed funding/OI/basis/LS add nothing to touch odds; implied vol was never tried. Extends the FPT holdout survivors (H-FPT-1/2/16/21).
- **MDE (one-sided 5 %, power 80 %):** hourly origins, N_eff (72h) ~600 IS: d >= 0.10 sigma_d; HO ~60: d >= 0.32 sigma_d.
- **Look-ahead risks:** FPT label windows must start after the 08:00 SVI stamp; use the hourly DVOL for intraday origins.
- **What a null teaches:** Touch odds are a realised-vol object; implied vol adds no calibration.

#### SURF-3 (top 40; rank 12; raw V04): Richer puts (RR25_7 more negative) predict a larger downside-semivariance share of next-7d BTC/ETH variance beyond HAR-RS

- **H0 / H1:** slope of RS-/RV on -RR25_7 <= 0 (controls HAR-RS) / slope > 0.
- **Target:** RS-/(RS- + RS+) over the next 7d from 1h returns.
- **Conditioner:** iv_rr25_7 (z vs trailing 365d).
- **Horizon / universe:** 7d / BTC, ETH.
- **Data:** deribit_svi, Bybit 1h bars.
- **Test and inference:** pooled OLS of the logit share on HAR-RS terms + RR z; Driscoll-Kraay SE (lag 7); one-sided. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (SURF); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.40 / 3 = 0.133, cap 'vol forecast' 0.199 -> **0.133**. V 2.5, F 0.85, L 2 -> EIV **0.323**.
- **Novelty (closest ids):** H-WS08-22 found RR25 adds nothing to the RV level; the semivariance share is a different target. Closest also H-WS08-12, H-VCL2, H-INTX-7.
- **MDE (one-sided 5 %, power 80 %):** IS N_eff ~670 (2 assets): partial r >= 0.10; HO N_eff ~52: partial r >= 0.34.
- **Look-ahead risks:** SVI timing; semivariance window starts after 08:00 UTC.
- **What a null teaches:** Skew prices fear that does not show up in realised asymmetry; the desk should not read RR as a crash signal.

#### SURF-5 (top 40; rank 15; raw V07): The implied-vol log ratio ln(IV_ETH/IV_BTC) predicts the realised-vol log ratio ln(RV_ETH/RV_BTC) beyond a HAR on the ratio

- **H0 / H1:** MSE(HAR ratio + IV ratio) >= MSE(HAR ratio) / lower MSE.
- **Target:** ln(RV_ETH/RV_BTC) over the next 7d and 30d.
- **Conditioner:** ln(IV30_ETH/IV30_BTC) and the 7d analogue.
- **Horizon / universe:** 7d, 30d / ETH vs BTC.
- **Data:** deribit_svi (both entities 2020+), Bybit 1h bars.
- **Test and inference:** DM one-sided (NW lag h); Mincer-Zarnowitz slope on the IV ratio. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (SURF); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.55 / 3 = 0.183, cap 'vol/risk' 0.165 -> **0.165**. V 2, F 0.9, L 1 -> EIV **0.317**.
- **Novelty (closest ids):** OPTW1-12 traded the IV ratio (vega-neutral) and failed on cost; nobody tested the forecast itself.
- **MDE (one-sided 5 %, power 80 %):** 7d: IS d >= 0.14 sigma_d, HO 0.49 sigma_d.
- **Look-ahead risks:** none beyond SVI timing.
- **What a null teaches:** Relative implied vol is noise around relative HAR.

#### SURF-4 (top 40; rank 17; raw V03): Smile curvature BF25_7 predicts next-7d BTC jump-variation share beyond HAR-J

- **H0 / H1:** slope of the BNS jump share on BF25 z <= 0 / slope > 0.
- **Target:** jump-variation share (RV - bipower)/RV over the next 7d from BTC 5m returns.
- **Conditioner:** iv_bf25_7 z.
- **Horizon / universe:** 7d / BTC (5m only for BTC on disk).
- **Data:** lake bars bybit 5m BTC (2020-04..2026-09) + flow_1m after 2026-11 for the HO tail; deribit_svi.
- **Test and inference:** OLS with HAC (lag 7), one-sided; secondary: count of LM-test jump days (Poisson, HAC). Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (SURF); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.35 / 3 = 0.117, cap 'vol forecast' 0.199 -> **0.117**. V 2.5, F 0.85, L 2 -> EIV **0.289**.
- **Novelty (closest ids):** No id uses BF25 as a predictor (it was only traded: H-OPTW2-W1/W2). Closest jump ids H-WS05-1..5, H-VOLTF-2, H-JD2.
- **MDE (one-sided 5 %, power 80 %):** IS N_eff ~330: r >= 0.14; HO N_eff ~26: r >= 0.49 (BTC 5m lake ends 2026-09: HO uses flow_1m from 2026-11-07, so HO is short).
- **Look-ahead risks:** 5m gap 2026-09-27..11-07 must be filled from Binance 1m (BTC, to 2026-08) or left out, declared in advance.
- **What a null teaches:** Wing pricing is a risk premium, not a jump forecast.

#### SURF-7 (top 40; rank 33; raw V08): DVOL vol-of-vol (7d realised vol of hourly log DVOL) predicts the next-7d count of BTC jump days beyond HAR-J and BF25

- **H0 / H1:** Poisson coefficient <= 0 / > 0.
- **Target:** count of LM-test jump days in the next 7d.
- **Conditioner:** realised vol of hourly dlog DVOL.
- **Horizon / universe:** 7d / BTC.
- **Data:** alt_series deribit dvol_close (2021-03+), BTC 5m.
- **Test and inference:** Poisson regression with HAC; one-sided. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (SURF); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'vol forecast' 0.199 -> **0.100**. V 2, F 0.85, L 1 -> EIV **0.190**.
- **Novelty (closest ids):** H-ACFR-F3 (roughness -> vol-of-vol), H-VVX-3 (S&P); nothing for crypto implied vol-of-vol.
- **MDE (one-sided 5 %, power 80 %):** IS N_eff ~280: r >= 0.15; HO r >= 0.49.
- **Look-ahead risks:** none.
- **What a null teaches:** Implied vol-of-vol is redundant with BF25 / realised jump intensity.

### 4.2 CORR: Correlation and dispersion forecasting (crypto, futures, crypto-TradFi)

Candidates in the top 40: 6 of 8; summed EIV 2.14; primary **CORR-1**.


#### CORR-1 (PRIMARY; rank 1; raw C04): The next-7-day average pairwise correlation of the L-universe alts is forecast better by a HAR on Fisher-z with DVOL, funding dispersion and OI build-up than by EWMA and DCC

- **H0 / H1:** MSE_z(HAR-z + conditioners) >= min(MSE_z(EWMA), MSE_z(DCC)) / lower MSE on Fisher-z(rho_bar).
- **Target:** rho_bar: mean pairwise correlation of vol-standardised 1h log returns over the next 7d (point-in-time L membership).
- **Conditioner:** lagged rho_bar (1d/7d/30d), log DVOL, cross-sectional sd of funding z, 72h OI build-up (median across coins), BTC |return|.
- **Horizon / universe:** 7d (daily origins) / L universe (23 coins, PIT membership).
- **Data:** lake bars bybit 1h (92 symbols, 2020-03+), lake funding, open_interest 4h, DVOL.
- **Test and inference:** DM one-sided (NW lag 7); 90 % MCS {EWMA 0.97, DCC(1,1), HAR-z, HAR-z+X}. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (new label CORR); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.55 / 3 = 0.183, cap 'vol/risk' 0.165 -> **0.165**. V 3, F 0.9, L 2 -> EIV **0.485**.
- **Novelty (closest ids):** 0 registry ids forecast realised average correlation or dispersion. Closest: H-WS05-15 (DCC beats EWMA for 1h/4h covariance; supports both), H-TVTP2, H-RELX-21 (PC1 of dlogOI -> market vol), H-INTX-10.
- **MDE (one-sided 5 %, power 80 %):** IS N_eff ~280: d >= 0.15 sigma_d; HO N_eff ~26-50: d >= 0.35-0.49 sigma_d.
- **Look-ahead risks:** L membership by date from instrument snapshots + trailing turnover, never today's list; OI 4h known_ts.
- **What a null teaches:** Correlation is as forecastable from its own past as DCC says; conditioners add nothing, so allocator work can use DCC.

#### CORR-2 (top 40; rank 4; raw C05): Next-7-day cross-sectional dispersion of alt returns is forecast better with DVOL and funding dispersion than by its own HAR

- **H0 / H1:** QLIKE(HAR-disp + X) >= QLIKE(HAR-disp) / lower QLIKE.
- **Target:** sigma_XS^2: mean over days of the cross-sectional variance of daily log returns, next 7d.
- **Conditioner:** log DVOL, funding-z dispersion, BTC |return|, OI build-up.
- **Horizon / universe:** 7d / TRENDX PIT panel (614 perps incl. delisted; turnover floor).
- **Data:** data/research/trendx/daily_panel.parquet (2020-03..2026-12, with funding), DVOL.
- **Test and inference:** DM one-sided NW lag 7. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (CORR); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.55 / 3 = 0.183, cap 'vol/risk' 0.165 -> **0.165**. V 2.5, F 0.9, L 2 -> EIV **0.411**.
- **Novelty (closest ids):** no dispersion-forecast id (the 'dispersion' hits are unrelated).
- **MDE (one-sided 5 %, power 80 %):** IS N_eff ~300: d >= 0.14 sigma_d; HO 0.49.
- **Look-ahead risks:** universe membership at each origin from trailing turnover only.
- **What a null teaches:** Dispersion is just market vol; no separate tool needed.

#### CORR-4 (top 40; rank 7; raw C01): A DCC + macro model forecasts the next-21-day correlation matrix of the seven V11 class sleeves better than DCC and EWMA

- **H0 / H1:** Stein loss(DCC+macro) >= Stein loss(DCC) / lower Stein loss.
- **Target:** realised correlation matrix of the 7 class-sleeve daily P&L series over the next 21 sessions.
- **Conditioner:** DCC state, NFCI level, inflation regime (first-release core CPI YoY > 3 %), VIX.
- **Horizon / universe:** 21d / V11 class sleeves (Ags, Bond, Crypto, Equity, FX, Metals, OilGas).
- **Data:** data/research/trendsr/daily_futures.parquet (V0_cls_* sleeves, 2005+), lake FRED vintages.
- **Test and inference:** DM one-sided on Stein loss, NW lag 21; IS 2005..2026-06. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (CORR); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.40 / 3 = 0.133, cap 'vol/risk' 0.165 -> **0.133**. V 3, F 0.8, L 2 -> EIV **0.359**.
- **Novelty (closest ids):** FUT-TAIL showed bad weeks are co-reversals across ~5 of 7 classes; no id forecasts the sleeve correlation. Closest H-WS05-15, H-TVTP2, D-FUTTAIL-3.
- **MDE (one-sided 5 %, power 80 %):** IS ~255 non-overlapping 21d blocks: d >= 0.16 sigma_d; HO 6 blocks: uninformative (book-level / forward).
- **Look-ahead risks:** sleeve P&L is from the frozen V11 spec (no refit).
- **What a null teaches:** Sleeve correlations are stable enough that DCC suffices; co-reversals are not foreseeable from macro state.

#### CORR-3 (top 40; rank 13; raw C03): BTC-NQ realised correlation (1h, next 5 US sessions) is forecast better with real-yield, dollar and VIX conditioners than by DCC/EWMA

- **H0 / H1:** no MSE_z gain over DCC / MSE_z gain.
- **Target:** Fisher-z of the BTC-NQ correlation of 1h returns in US hours over the next 5 sessions.
- **Conditioner:** |dDFII10|, |dDTWEXBGS|, VIX level, lagged correlation.
- **Horizon / universe:** 1w / BTC, NQ (ES arm).
- **Data:** data/raw/ext NQ_F_1h (2024-08+), daily 2020+ arm (21d windows); macro/DFII10, DTWEXBGS (ALFRED).
- **Test and inference:** DM one-sided; HAC. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (CORR); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.45 / 3 = 0.150, cap 'vol/risk' 0.165 -> **0.150**. V 2.5, F 0.75, L 2 -> EIV **0.321**.
- **Novelty (closest ids):** H-WS08-20/21 (time-varying and asymmetric betas), H-TVTP4; correlation forecasting with macro drivers is new.
- **MDE (one-sided 5 %, power 80 %):** 1h arm IS ~95 weeks: d >= 0.26 sigma_d; HO 26: 0.49; daily arm IS ~300 weeks: 0.14.
- **Look-ahead risks:** NQ 1h yfinance stamps are bar starts: shift to close; ALFRED vintages.
- **What a null teaches:** Crypto-equity coupling is unforecastable beyond DCC; diversification assumptions in v1c stay as they are.

#### CORR-5 (top 40; rank 14; raw C14): The TVTP mixture covariance (H-TVTP2 design) beats DCC and EWMA for crypto 1h covariance (BTC, ETH, SOL, alt basket)

- **H0 / H1:** QLIKE(TVTP) >= min(QLIKE(DCC), QLIKE(EWMA)) / lower.
- **Target:** next-1h covariance matrix.
- **Conditioner:** TVTP regime filter.
- **Horizon / universe:** 1h / BTC, ETH, SOL, equal-weight alt basket.
- **Data:** lake Bybit 1h bars.
- **Test and inference:** as H-TVTP2: walk-forward QLIKE, DM one-sided. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (tvtp label); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.45 / 3 = 0.150, cap 'vol/risk' 0.165 -> **0.150**. V 2.5, F 0.8, L 1 -> EIV **0.320**.
- **Novelty (closest ids):** Extends a strict survivor (H-TVTP2 supports both on gold/silver) to the crypto sleeve; H-TVTP6a used log scores for returns.
- **MDE (one-sided 5 %, power 80 %):** hourly, IS N ~45k: tiny MDE; HO ~4,300 h: d >= 0.04 sigma_d.
- **Look-ahead risks:** reproduce the H-TVTP2 number first (META2 rule 5).
- **What a null teaches:** The gold/silver gain was asset-specific.

#### CORR-6 (top 40; rank 23; raw C10): Using CORR-1/CORR-4 correlation forecasts in the 3a allocator (shrunk mean-variance) raises the walk-forward v1c-structure book Sharpe over EWMA covariance

- **H0 / H1:** WF net Sharpe(corr forecast) - WF net Sharpe(EWMA) <= 0 / > 0 (3a: one-sided p < 0.15).
- **Target:** walk-forward book net Sharpe and max drawdown.
- **Conditioner:** covariance input to the allocator.
- **Horizon / universe:** monthly rebalance / v1c sleeves (crypto six, V11 futures).
- **Data:** bookv1 streams, trendsr sleeves, CORR forecasts.
- **Test and inference:** paired stationary block bootstrap (B 2,000, mean block 21d) of the Sharpe difference; HO sign check. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** TREND_OVERLAY (new label CORR-B); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** the extra rebalancing cost (measured turnover x book cost model) must be below the gross Sharpe gain; register the break-even turnover.
- **Prior:** analyst 0.15 / 3 = 0.050, cap 'overlay' 0.045 -> **0.045**. V 5, F 0.8, L 3 -> EIV **0.240**.
- **Novelty (closest ids):** E6 (vol-forecast risk uses) is LOW-YIELD 0/21; this is the correlation sibling, tested once at book level. Closest H-TRISK-2, H-PORT-2.
- **MDE (one-sided 5 %, power 80 %):** Sharpe difference SE ~0.10 over 2005-2026: MDE ~0.25 Sharpe; HO uninformative.
- **Look-ahead risks:** allocator fitted on past data only (expanding).
- **What a null teaches:** Closes correlation-forecast risk uses as well; keep EWMA/HRP in the allocator.

#### CORR-7 (below the cut; rank 43; raw C02): High first-release core inflation (ALFRED) predicts a positive next-63-day ES-ZN correlation

- **H0 / H1:** coefficient on the inflation regime <= 0 / > 0.
- **Target:** Fisher-z ES-ZN correlation of daily returns, next 63 sessions.
- **Conditioner:** first-release core CPI YoY level and 12-m vol.
- **Horizon / universe:** 63d / ES, ZN (ZB, ZF arms).
- **Data:** futures panel daily 2000+, lake FRED CPILFESL vintages.
- **Test and inference:** HAC regression (NW lag 63) on non-overlapping quarters as robustness. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (CORR); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.50 / 3 = 0.167, cap 'academic' 0.046 -> **0.046**. V 2.5, F 0.85, L 2 -> EIV **0.138**.
- **Novelty (closest ids):** 0 stock-bond ids; but the mechanism is published (inflation-regime literature), so the source cap applies.
- **MDE (one-sided 5 %, power 80 %):** IS ~105 quarters: r >= 0.24; HO 2 quarters: none.
- **Look-ahead risks:** vintage-dated CPI only.
- **What a null teaches:** Published regime link not visible at 2000-2026 frequency; keep allocator neutral.

#### CORR-8 (below the cut; rank 44; raw C09): Forecast high dispersion (CORR-2) raises the absolute daily IC of the IX and XS1 signals

- **H0 / H1:** IC difference (high vs low forecast-dispersion tercile) <= 0 / > 0.
- **Target:** |daily rank IC| of IX / XS1.
- **Conditioner:** CORR-2 forecast tercile.
- **Horizon / universe:** 7d / PIT panel.
- **Data:** IX / XS1 signals, CORR-2.
- **Test and inference:** difference in mean IC with NW; one-sided. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** XS; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a (overlay).
- **Prior:** analyst 0.15 / 3 = 0.050, cap 'overlay' 0.045 -> **0.045**. V 3, F 0.8, L 1 -> EIV **0.128**.
- **Novelty (closest ids):** no XS-timing id.
- **MDE (one-sided 5 %, power 80 %):** IS 280 weeks: IC diff >= 0.017.
- **Look-ahead risks:** signals as registered.
- **What a null teaches:** XS signals do not need timing.

### 4.3 XSP: New persistent characteristics on the point-in-time perp panel

Candidates in the top 40: 8 of 9; summed EIV 1.72; primary **XSP-0**.


#### XSP-0 (PRIMARY; rank 29; raw (S01,S02,S06,S07,S08)): At least one of five new persistent characteristics (leverage build-up, illiquidity, taker chase, MAX, realised skew) has a daily rank IC of its registered sign beyond IX and XS1 on the point-in-time perp panel

- **H0 / H1:** for every characteristic the Fama-MacBeth slope (controls IX, XS1-style low-vol, 7d momentum) has the wrong sign or Holm p >= 0.05 / at least one passes Holm in IS and the same one passes p < 0.05 in HO.
- **Target:** next-7d relative log return (vol-standardised), daily cross-sections.
- **Conditioner:** the five characteristics (XSP-1..5).
- **Horizon / universe:** 7d / TRENDX PIT panel (614 perps, turnover floor); Binance 180 for the OI/flow ones.
- **Data:** trendx daily/c4h panels, casclong bn1h (Binance 2021+, OI and taker-buy), lake open_interest 4h (92, 2020-08+).
- **Test and inference:** Fama-MacBeth with NW (lag 7) on daily slopes; Holm over 5; survivorship check of the Binance list against instrument snapshots first. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** XS; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** monetisation is XSP-7.
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'near-martingale' 0.049 -> **0.049**. V 4, F 0.8, L 3 -> EIV **0.217**.
- **Novelty (closest ids):** E11 cross-section is OPEN (5/33); survivors are IX and XS1. None of the five is registered in the cross-section (closest: H-RELX-21, H-P2, H-RELX-35, H-ALTWK-S3, H-IN3-07, H-PAN2).
- **MDE (one-sided 5 %, power 80 %):** IS ~280 weeks, sd(IC) ~0.08: mean IC >= 0.012; HO 26 weeks: >= 0.039 (IX's HO IC was -0.0365).
- **Look-ahead risks:** Binance bn1h universe may be today's survivors: rebuild membership from listing dates/turnover or restrict OI/flow characteristics to Bybit snapshots.
- **What a null teaches:** Crypto cross-section beyond IX/low-vol is noise; stop adding characteristics.

#### XSP-6 (top 40; rank 16; raw S13): Characteristics (OI/turnover, |funding z|, listing age, illiquidity) improve the cross-sectional next-7d log-RV forecast beyond the panel HAR

- **H0 / H1:** QLIKE(panel HAR + chars) >= QLIKE(panel HAR) / lower QLIKE.
- **Target:** next-7d log RV per coin (1h or 4h returns).
- **Conditioner:** characteristics.
- **Horizon / universe:** 7d / TRENDX PIT panel / Bybit 92.
- **Data:** trendx panels, lake OI/funding.
- **Test and inference:** DM on the date-averaged cross-sectional QLIKE, NW lag 7; one-sided. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.50 / 3 = 0.167, cap 'vol/risk' 0.165 -> **0.165**. V 2, F 0.9, L 1 -> EIV **0.317**.
- **Novelty (closest ids):** H-VM1 (panel HAR beats per-asset HAR IS), H-XS1 (largely a low-vol ranking).
- **MDE (one-sided 5 %, power 80 %):** IS N_eff ~280 dates: d >= 0.15 sigma_d; HO 0.49.
- **Look-ahead risks:** none.
- **What a null teaches:** Relative vol is fully explained by its own history.

#### XSP-7 (top 40; rank 24; raw S15): A weekly-rebalanced composite cross-sectional book (IX + XS1 + any XSP survivor, weights learned walk-forward) earns a positive net Sharpe at LIQ-1 point-in-time costs and funding, and earns a place next to v1c

- **H0 / H1:** WF net Sharpe <= 0 / > 0 (3a: p < 0.15) and Delta book Sharpe > 0.
- **Target:** weekly net return of the market-neutral book.
- **Conditioner:** composite score.
- **Horizon / universe:** 7d / PIT perp panel (turnover floor).
- **Data:** as XSP-0 + LIQ-1 cost model.
- **Test and inference:** NW t on weekly net returns; DSR at ledger n_trials(XS); WF book test (3a). Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** XS; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** gross weekly long-short spread >= 2 x one-way turnover x (5.5 bp taker fee + per-coin LIQ-1 half-spread) + net funding paid; register the bp value at registration.
- **Prior:** analyst 0.15 / 3 = 0.050, cap 'standalone' 0.071 -> **0.050**. V 5, F 0.8, L 2 -> EIV **0.240**.
- **Novelty (closest ids):** IX-5 (short junk decile), XSD-3, XSX-S2, XSEW streams failed at cost; the composite with honest per-coin costs and weekly turnover has not been run.
- **MDE (one-sided 5 %, power 80 %):** IS ~280 weeks: Sharpe >= 0.48 (annual); HO: none.
- **Look-ahead risks:** weights learned on past data only; costs from LIQ-1 PIT model.
- **What a null teaches:** Crypto XS ICs do not survive costs at any turnover; XS stays a research signal only.

#### XSP-2 (top 40; rank 32; raw S02): Amihud illiquidity (30d mean |r|/turnover) predicts higher next-7d relative returns (illiquidity premium)

- **H0 / H1:** FM slope <= 0 / > 0.
- **Target:** next-7d relative log return.
- **Conditioner:** log Amihud 30d.
- **Horizon / universe:** 7d / TRENDX PIT panel.
- **Data:** trendx daily panel (turnover).
- **Test and inference:** as XSP-0. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** XS; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** see XSP-7 (net of LIQ-1 costs: the premium must exceed the extra cost of illiquid names).
- **Prior:** analyst 0.35 / 3 = 0.117, cap 'academic' 0.046 -> **0.046**. V 4, F 0.85, L 2 -> EIV **0.196**.
- **Novelty (closest ids):** H-LC2 (illiquidity -> vol), H-WMS-6; no cross-sectional premium id.
- **MDE (one-sided 5 %, power 80 %):** as XSP-0.
- **Look-ahead risks:** turnover from the panel's PIT bars.
- **What a null teaches:** Illiquid perps do not pay for illiquidity after costs.

#### XSP-1 (top 40; rank 36; raw S01): Leverage build-up (7d growth of OI notional beyond turnover growth) predicts lower next-7d relative returns

- **H0 / H1:** FM slope >= 0 / < 0.
- **Target:** next-7d relative log return.
- **Conditioner:** z of dlog(OI x price) - dlog(turnover), 7d.
- **Horizon / universe:** 7d / Binance 180 (2021+), Bybit 92 (2020-08+).
- **Data:** casclong bn1h (oi, qv), lake open_interest 4h.
- **Test and inference:** as XSP-0. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** XS; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** see XSP-7.
- **Prior:** analyst 0.35 / 3 = 0.117, cap 'near-martingale' 0.049 -> **0.049**. V 4, F 0.75, L 2 -> EIV **0.187**.
- **Novelty (closest ids):** H-RELX-21 (market-level PC1 dlogOI), H-P2/H-WS08-4 (time series, fail), H-PAN3 (registered, UNTESTED: within-sector funding crowding underperforms; test it in the same pass). Payer: late leveraged longs paying funding, measured as funding paid over the hold.
- **MDE (one-sided 5 %, power 80 %):** as XSP-0.
- **Look-ahead risks:** OI known_ts; survivorship of the Binance list.
- **What a null teaches:** OI build-up is not a cross-sectional crowding signal.

#### XSP-3 (top 40; rank 37; raw S08): Taker chase: a high 7d net taker-buy share predicts lower next-7d relative returns

- **H0 / H1:** FM slope >= 0 / < 0.
- **Target:** next-7d relative log return.
- **Conditioner:** z of (taker-buy quote volume / quote volume - 0.5), 7d.
- **Horizon / universe:** 7d / Binance 180 (2021+); Bybit by1h 775 (2024-12+) as arm.
- **Data:** casclong bn1h / by1h (bq, qv).
- **Test and inference:** as XSP-0. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** XS; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** see XSP-7.
- **Prior:** analyst 0.35 / 3 = 0.117, cap 'near-martingale' 0.049 -> **0.049**. V 4, F 0.75, L 2 -> EIV **0.187**.
- **Novelty (closest ids):** H-RELX-35 (time-series taker ratio extremes revert 1h-4h; HO contradicts); H-CASCLONG-P1/P2 (event payer). Weekly cross-section is new.
- **MDE (one-sided 5 %, power 80 %):** as XSP-0.
- **Look-ahead risks:** bq is taker-buy quote volume (Binance kline field), stamped at bar close.
- **What a null teaches:** Taker flow imbalance carries no weekly cross-sectional information.

#### XSP-4 (top 40; rank 38; raw S06): MAX (largest daily return in 30d) predicts lower next-7d relative returns

- **H0 / H1:** FM slope >= 0 / < 0.
- **Target:** next-7d relative log return.
- **Conditioner:** MAX30.
- **Horizon / universe:** 7d / TRENDX PIT panel.
- **Data:** trendx daily panel.
- **Test and inference:** as XSP-0. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** XS; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** see XSP-7.
- **Prior:** analyst 0.35 / 3 = 0.117, cap 'academic' 0.046 -> **0.046**. V 4, F 0.9, L 1 -> EIV **0.186**.
- **Novelty (closest ids):** H-ALTWK-S3 (weekend lottery fade only).
- **MDE (one-sided 5 %, power 80 %):** as XSP-0.
- **Look-ahead risks:** none.
- **What a null teaches:** No lottery premium outside weekends.

#### XSP-5 (top 40; rank 39; raw S07): Realised skewness (30d of 4h returns) predicts lower next-7d relative returns

- **H0 / H1:** FM slope >= 0 / < 0.
- **Target:** next-7d relative log return.
- **Conditioner:** skew of 4h log returns, 30d.
- **Horizon / universe:** 7d / TRENDX c4h PIT panel.
- **Data:** trendx c4h_panel.
- **Test and inference:** as XSP-0. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** XS; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** see XSP-7.
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'academic' 0.046 -> **0.046**. V 4, F 0.9, L 1 -> EIV **0.186**.
- **Novelty (closest ids):** H-IN3-07/08 (futures FSKEW, failed / near miss), H-ALTWK-1 (new-alt weekend skew).
- **MDE (one-sided 5 %, power 80 %):** as XSP-0.
- **Look-ahead risks:** none.
- **What a null teaches:** Skewness preference is not priced in perps.

#### XSP-8 (below the cut; rank 46; raw P17): Cross-sectionally, coins with the highest account-buy-ratio z underperform over the next 72h

- **H0 / H1:** FM slope >= 0 / < 0.
- **Target:** next-72h relative log return.
- **Conditioner:** account buy-ratio z (90d).
- **Horizon / universe:** 72h / 23 coins with LS history (2021-08+).
- **Data:** lake ls_ratio 4h.
- **Test and inference:** FM with NW; one-sided. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** XS; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** see XSP-7.
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'near-martingale' 0.049 -> **0.049**. V 3, F 0.6, L 1 -> EIV **0.108**.
- **Novelty (closest ids):** H-RELX-16 (time series; supports both). The 23-coin cross-section is thin.
- **MDE (one-sided 5 %, power 80 %):** 23 names: sd(IC) ~0.21, IS mean IC >= 0.03.
- **Look-ahead risks:** LS known_ts.
- **What a null teaches:** RELX-16 is a market-timing effect only.

### 4.4 LIQ: Point-in-time liquidity and cost measurement

Candidates in the top 40: 5 of 6; summed EIV 1.31; primary **LIQ-1**.


#### LIQ-1 (PRIMARY; rank 6; raw L01): The Abdi-Ranaldo close-high-low estimator on 1h bars predicts each perp's measured quoted half-spread (flow_3s) with cross-sectional Spearman >= 0.7 and a log-log calibration slope in [0.8, 1.25]

- **H0 / H1:** Spearman <= 0.5 or slope outside [0.8, 1.25] in the test half / Spearman >= 0.7 and slope inside the band.
- **Target:** symbol-day mean time-weighted quoted half-spread (spread_bps/2) and, as an arm, 1-minute effective cost (|vwap - mid| for taker prints).
- **Conditioner:** Abdi-Ranaldo (2017) and Corwin-Schultz (2012) estimators from 1h OHLC (computed from flow_3s itself).
- **Horizon / universe:** 1d / 240 Bybit linear perps.
- **Data:** lake flow_3s (2026-11-07..12-28; LAKE-TIEBREAK reader for the 12-09..12-18 duplicate window; skip stale .tmp files).
- **Test and inference:** fit the intercept on 2026-11-07..11-30, evaluate 2026-12-01..12-28; Spearman with bootstrap CI over symbols; calibration slope with symbol-clustered SE. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** new COST family (EXECV1C-style label; add to the ledger); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a (measurement).
- **Prior:** analyst 0.70 / 3 = 0.233, cap 'cost' 0.087 -> **0.087**. V 4, F 0.95, L 2 -> EIV **0.371**.
- **Novelty (closest ids):** Only H-WS10-15 (Roll's estimator invalid; supports) exists. A validated bar-based spread estimator would give every breadth / XS programme point-in-time per-coin costs back to 2020.
- **MDE (one-sided 5 %, power 80 %):** n = 240 symbols: SE(Spearman) ~0.03; detects Spearman 0.70 vs 0.50 with power > 0.99. All data are post-cutoff: this is a clean_holdout-only claim with an internal date split.
- **Look-ahead risks:** none (fixed formula); spread_bps is time-weighted within each 3s candle.
- **What a null teaches:** Bar-range estimators are as invalid as Roll on perps; breadth research must keep flat cost assumptions or buy L2 history.

#### LIQ-2 (top 40; rank 9; raw L02): Re-scoring TRENDX's broad universe and the XS streams at LIQ-1 point-in-time per-coin costs changes the broad-minus-L20 Sharpe gap by at least 0.05 (descriptive D-id)

- **H0 / H1:** |change| < 0.05 / |change| >= 0.05.
- **Target:** net Sharpe of TRENDX Q1 broad sleeve and XSEW/XSD/XSX streams.
- **Conditioner:** cost model swap only.
- **Horizon / universe:** n/a / TRENDX 614 PIT panel.
- **Data:** trendx books, LIQ-1 cost model.
- **Test and inference:** paired bootstrap of the Sharpe change. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** TREND (descriptive D-); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.50 / 3 = 0.167, cap 'cost' 0.087 -> **0.087**. V 4, F 0.9, L 2 -> EIV **0.353**.
- **Novelty (closest ids):** TRENDX used one cost tier; nobody has re-scored breadth with per-coin costs.
- **MDE (one-sided 5 %, power 80 %):** Sharpe change SE ~0.03 (same returns, different costs).
- **Look-ahead risks:** cost model applied as of each trade date.
- **What a null teaches:** Breadth conclusions are robust to costs.

#### LIQ-3 (top 40; rank 22; raw L03): A HAR-spread model with log RV, turnover, hour-of-week and minutes-to-funding forecasts the next-hour log spread better than HAR-spread + hour-of-week

- **H0 / H1:** MSE(full) >= MSE(HAR + HoW) / lower MSE.
- **Target:** next-hour time-weighted log spread per symbol.
- **Conditioner:** log RV, log turnover, funding clock, flow imbalance (F06 arm).
- **Horizon / universe:** 1h / 240 perps.
- **Data:** flow_3s / flow_1m.
- **Test and inference:** DM on the cross-sectionally averaged loss, NW lag 24; fit 11-07..11-30, test December. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** COST; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.60 / 3 = 0.200, cap 'cost' 0.087 -> **0.087**. V 3, F 0.85, L 1 -> EIV **0.242**.
- **Novelty (closest ids):** H-GEO8 (profile tracks variance; contradicts), H-MS5 (spread -> vol; contradicts).
- **MDE (one-sided 5 %, power 80 %):** test ~670 hours: d >= 0.10 sigma_d.
- **Look-ahead risks:** none.
- **What a null teaches:** Spreads are a clock profile plus noise; execution timing beyond hour-of-week is pointless.

#### LIQ-4 (top 40; rank 34; raw L05): Bar-close crowding: in the 10 minutes after each 4h close, taker flow aligned with the prior 4h move is larger and the implementation shortfall of a trend-direction market order is higher than in matched mid-bar windows

- **H0 / H1:** shortfall(close window) - shortfall(mid-bar) <= 0 / > 0.
- **Target:** implementation shortfall in bp (VWAP of 10 min vs mid at window start, signed with the 4h trend).
- **Conditioner:** 4h close time (00/04/08/12/16/20 UTC).
- **Horizon / universe:** 10-30 min / 240 perps.
- **Data:** flow_3s.
- **Test and inference:** paired difference clustered by close time (~300 closes), one-sided. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** COST; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** a 10-30 min entry delay pays if the saving exceeds the drift lost (measured in the same windows).
- **Prior:** analyst 0.35 / 3 = 0.117, cap 'cost' 0.087 -> **0.087**. V 2, F 0.85, L 2 -> EIV **0.188**.
- **Novelty (closest ids):** no bar-close id; EXEC-V1C found execution moves v1c by at most +/-0.02 Sharpe, so the payoff is bounded.
- **MDE (one-sided 5 %, power 80 %):** ~300 close clusters: d >= 0.14 sigma.
- **Look-ahead risks:** none.
- **What a null teaches:** Bar closes are not crowded on Bybit; execution timing can ignore them.

#### LIQ-5 (top 40; rank 40; raw L12): Liquidity commonality: the first principal component of hourly log-spread changes across perps predicts next-hour market RV beyond HAR

- **H0 / H1:** no QLIKE gain / QLIKE gain.
- **Target:** next-hour RV of an equal-weight perp index.
- **Conditioner:** PC1 of spread changes (walk-forward loadings).
- **Horizon / universe:** 1h / 240 perps.
- **Data:** flow_3s.
- **Test and inference:** DM one-sided, NW lag 24. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.35 / 3 = 0.117, cap 'vol forecast' 0.199 -> **0.117**. V 2, F 0.6, L 1 -> EIV **0.160**.
- **Novelty (closest ids):** H-MS5 (own spread -> own vol; contradicts HO), H-LC2.
- **MDE (one-sided 5 %, power 80 %):** ~1,200 hours: d >= 0.07 sigma_d, but 51 days of one regime.
- **Look-ahead risks:** walk-forward PCA.
- **What a null teaches:** Market-wide liquidity carries no vol information beyond vol.

#### LIQ-6 (below the cut; rank 42; raw L14): A rising average trade size (quote volume / trade count) predicts lower next-day RV beyond HAR (institutional participation dampens vol)

- **H0 / H1:** coefficient >= 0 / < 0.
- **Target:** next-day log RV.
- **Conditioner:** z of log(qv/n) 7d.
- **Horizon / universe:** 1d / Binance 180 (2021+).
- **Data:** casclong bn1h (qv, n).
- **Test and inference:** panel DM / HAC slope. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST; DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'vol forecast' 0.199 -> **0.100**. V 1.5, F 0.8, L 1 -> EIV **0.140**.
- **Novelty (closest ids):** H-MS2 (power-law trade sizes), H-SIM3.
- **MDE (one-sided 5 %, power 80 %):** IS large: d >= 0.05 sigma_d.
- **Look-ahead risks:** survivorship of the Binance list.
- **What a null teaches:** Trade size is not a participation signal.

### 4.5 POS: Cross-venue positioning -> funding regime and vol (extends FUNDR-F1)

Candidates in the top 40: 5 of 5; summed EIV 1.32; primary **POS-1**.


#### POS-1 (PRIMARY; rank 8; raw P01): A walk-forward one-factor positioning index (Bybit funding, Deribit perp funding, CME basis over T-bill, RR25_30, Bybit account buy ratio) improves the 72h funding-regime forecast beyond the FUNDR-F1 design

- **H0 / H1:** Brier(F1 + factor) >= Brier(F1) / lower Brier.
- **Target:** FUNDR-F1 funding-regime class at t+72h (BTC, ETH; L coins where inputs exist).
- **Conditioner:** positioning factor (PCA or Kalman, refit monthly on past data).
- **Horizon / universe:** 72h (8h origins) / BTC, ETH (+ L coins without the options/CME inputs as an arm).
- **Data:** lake funding (Bybit 2020+), alt_series deribit perp_funding_8h (2019+), xfund cme_obs (daily), deribit_svi rr25_30, lake ls_ratio 4h (2021-08+).
- **Test and inference:** reproduce the published F1 Brier first; DM one-sided, NW lag 9 on the per-timestamp mean loss difference (F1's own rule). Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (new label POS; extends FUNDR-F); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a (measurement; monetisation = the existing H-DESK-FG1 gate).
- **Prior:** analyst 0.45 / 3 = 0.150, cap 'persistent' 0.156 -> **0.150**. V 2.5, F 0.85, L 2 -> EIV **0.359**.
- **Novelty (closest ids):** Extends a strict survivor (H-FUNDR-F1/F2: DM t 9 IS, 3.1 HO) with inputs it never used. Closest D-FUNDR-P1, D-XFUND-5, H-CARRY-2.
- **MDE (one-sided 5 %, power 80 %):** IS ~5,200 prints, N_eff ~580: d >= 0.10 sigma_d; HO ~540 prints, N_eff ~60: d >= 0.32 sigma_d.
- **Look-ahead risks:** CME basis is a daily settle (known next morning UTC); RR25 at 08:00 UTC; LS ratio known_ts.
- **What a null teaches:** Funding is self-contained; cross-venue positioning adds nothing, keep F1.

#### POS-2 (top 40; rank 20; raw P07): Crowding (|funding z|, account buy-ratio z, 72h OI build-up) predicts next-7d RV beyond log-HAR + DVOL

- **H0 / H1:** no QLIKE gain / QLIKE gain.
- **Target:** next-7d RV (1h returns).
- **Conditioner:** crowding block.
- **Horizon / universe:** 7d / BTC, ETH (+ L coins with HAR-only baseline).
- **Data:** lake funding, ls_ratio, open_interest, DVOL.
- **Test and inference:** DM one-sided NW lag 7; panel version for L. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (POS); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.40 / 3 = 0.133, cap 'vol forecast' 0.199 -> **0.133**. V 2, F 0.9, L 1 -> EIV **0.259**.
- **Novelty (closest ids):** H-LEV6 (registered, UNTESTED forward confirmation: funding z -> next-day RV, about +0.07 per z unit seen exploratorily, so the funding arm is partly a re-read: META2 rule 8), H-WS08-12 (positioning moves tails; supports both), H-RELX-15 (OI/volume -> vol, inconclusive), H-RELX-16, H-RELX-21. New here: the L/S and OI arms, the 7d horizon and the DVOL control. Read H-LEV6 in the same pass.
- **MDE (one-sided 5 %, power 80 %):** IS N_eff ~280 per asset: d >= 0.15 sigma_d; HO 0.49.
- **Look-ahead risks:** known_ts for each input.
- **What a null teaches:** Positioning moves tails but not variance.

#### POS-3 (top 40; rank 21; raw F02): 24h net taker imbalance predicts the next funding-print change beyond FUNDR-F1

- **H0 / H1:** no Brier / MSE gain / gain.
- **Target:** next 8h funding print minus current (and F1 class).
- **Conditioner:** 24h taker-buy share minus 0.5 (Binance bq; Bybit flow_bars 2026-05+).
- **Horizon / universe:** 8-72h / BTC, ETH, L.
- **Data:** casclong bn1h, lake funding, flow_bars.
- **Test and inference:** DM one-sided (F1 rule). Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (POS); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.40 / 3 = 0.133, cap 'persistent' 0.156 -> **0.133**. V 2, F 0.85, L 1 -> EIV **0.246**.
- **Novelty (closest ids):** H-CASCLONG-P2 (forced covering flow), H-FUNDR-F1.
- **MDE (one-sided 5 %, power 80 %):** as POS-1.
- **Look-ahead risks:** Binance funding differs from Bybit's: predict Bybit prints only.
- **What a null teaches:** Taker flow is already in the premium index.

#### POS-4 (top 40; rank 27; raw P02): Changes in options skew (dRR25_30) Granger-lead Bybit BTC/ETH funding changes at 8-72h beyond own lags and the basis

- **H0 / H1:** Wald test of RR lags = 0 (or wrong sign) / RR lags significant with the registered sign (richer calls -> funding up).
- **Target:** d funding over next 8-72h.
- **Conditioner:** dRR25_30.
- **Horizon / universe:** 8-72h / BTC, ETH.
- **Data:** deribit_svi, lake funding.
- **Test and inference:** VAR/ADL with HAC Wald; one-sided on the summed coefficient. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (POS); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.35 / 3 = 0.117, cap 'persistent' 0.156 -> **0.117**. V 2, F 0.9, L 1 -> EIV **0.231**.
- **Novelty (closest ids):** H-WS08-9 (RR -> returns), D-XFUND-5 (CME basis vs funding lead-lag, context).
- **MDE (one-sided 5 %, power 80 %):** daily: IS ~2,000 days: partial r >= 0.055; HO 0.19.
- **Look-ahead risks:** RR at 08:00 UTC precedes the 08:00 funding print by design: start the target at 16:00 UTC.
- **What a null teaches:** Options and perps are not linked by positioning at these horizons.

#### POS-5 (top 40; rank 28; raw P21): The running premium index (last vs index, 1h) since the last settlement nowcasts the next Bybit funding print beyond FUNDR-F1

- **H0 / H1:** no MSE gain / MSE gain.
- **Target:** next funding print.
- **Conditioner:** mean (last - index)/index since last settlement.
- **Horizon / universe:** <= 8h / 18 symbols with index bars since 2020; all 92 since 2026-10 (mark).
- **Data:** lake bars price_type=index 1h (18 symbols, 2020+), last 1h.
- **Test and inference:** DM one-sided. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (POS); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.80 / 3 = 0.267, cap 'persistent' 0.156 -> **0.156**. V 1.5, F 0.95, L 0 -> EIV **0.222**.
- **Novelty (closest ids):** mechanical (funding is computed from the premium index); a desk-tool increment only.
- **MDE (one-sided 5 %, power 80 %):** tiny.
- **Look-ahead risks:** use bars closed before the origin.
- **What a null teaches:** Would only mean the index bars are wrong.

### 4.6 COTR: Positioning (COT) -> futures risk, trend reversals and the futures sleeve

Candidates in the top 40: 5 of 5; summed EIV 1.24; primary **COTR-1**.


#### COTR-1 (PRIMARY; rank 5; raw P08): Speculator crowding (COT net/OI z156) predicts larger next-4-week semivariance against the crowd's side beyond HAR-RS, pooled over the COT-covered futures

- **H0 / H1:** beta(crowding) <= 0 in log RS_against on HAR-RS terms + crowding / beta > 0.
- **Target:** realised semivariance against the speculators' side over the next 4 weeks (downside RS if specs are net long, upside RS if net short), from daily log returns.
- **Conditioner:** |spec net/OI z over 156w| (managed money where available, non-commercial legacy otherwise).
- **Horizon / universe:** 4w (weekly origins) / 28 futures with PIT COT (cotx panel).
- **Data:** data/research/cotx/panel.parquet (release-dated, shifted/shutdown flags; legacy 1986+, disaggregated 2006+), futures panel daily (2000+).
- **Test and inference:** pooled panel OLS with market FE, Driscoll-Kraay SE (lag 4), one-sided; QLIKE DM vs HAR-RS as secondary; per-class 3a reads registered as own ids. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (new label COTR); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a (measurement).
- **Prior:** analyst 0.40 / 3 = 0.133, cap 'vol/risk' 0.165 -> **0.133**. V 3, F 0.85, L 2 -> EIV **0.379**.
- **Novelty (closest ids):** COTX tested positioning only against returns (H-COTX-1..9: contradicts/inconclusive) and METALS-8 the trend payer; positioning against realised risk is untested.
- **MDE (one-sided 5 %, power 80 %):** IS ~1,060 weeks x M_eff ~4.4 / 4 overlap: partial r >= 0.065; HO 26 weeks: r >= 0.46 (HO likely inconclusive; book-level / forward judgement per charter 8).
- **Look-ahead risks:** COT is released Friday 15:30 ET for Tuesday positions: use from the next session open; shutdown weeks use the actual release date (panel flags).
- **What a null teaches:** Crowding is a return story (already failed) and not a risk story; the futures sleeve's bad weeks are not foreseeable from COT.

#### COTR-2 (top 40; rank 25; raw U02): Trend maturity (signal age and stretch in sigma) predicts negative realised skewness in the trend direction over the next 4 weeks

- **H0 / H1:** slope of signed skew on maturity >= 0 / slope < 0.
- **Target:** skewness of daily returns multiplied by the V11 position sign, next 20 sessions.
- **Conditioner:** days since the V11 signal last flipped, distance of price from its 200d mean in sigma.
- **Horizon / universe:** 4w / 46 futures.
- **Data:** futures panel daily, V11 positions (trendsr).
- **Test and inference:** pooled OLS with market FE, Driscoll-Kraay SE; one-sided. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (COTR); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.40 / 3 = 0.133, cap 'mixed persistence' 0.073 -> **0.073**. V 3, F 0.9, L 2 -> EIV **0.237**.
- **Novelty (closest ids):** D-FUTTAIL found 83 % of bad weeks are late-trend reversals (descriptive); H-TR-23 (panic states) inconclusive. No registered test of maturity -> skew.
- **MDE (one-sided 5 %, power 80 %):** IS N_eff ~1,500: r >= 0.064; HO r >= 0.46.
- **Look-ahead risks:** V11 positions from the frozen spec.
- **What a null teaches:** Late trends are not more fragile than young ones; FUT-TAIL's pattern is hindsight.

#### COTR-5 (top 40; rank 26; raw P14): Halving V11 positions where COTR-1/COTR-3 flag crowding raises the walk-forward futures-sleeve and v1c Sharpe

- **H0 / H1:** WF net Sharpe difference <= 0 / > 0 (3a: p < 0.15).
- **Target:** WF net Sharpe / max drawdown of the V11 sleeve and of v1c.
- **Conditioner:** crowding flag (threshold fixed in advance).
- **Horizon / universe:** weekly / V11 sleeve; v1c.
- **Data:** as above + V11 cost model.
- **Test and inference:** paired block bootstrap of Sharpe difference (B 2,000); HO sign. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** TREND_OVERLAY (new label COTR-B); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** extra turnover cost (V11 cost model) below the gross gain; register break-even turnover.
- **Prior:** analyst 0.15 / 3 = 0.050, cap 'overlay' 0.045 -> **0.045**. V 5, F 0.85, L 2 -> EIV **0.231**.
- **Novelty (closest ids):** H-COTX-6 (positioning books) and H-METALS-8 were return books; a risk overlay on V11 is new but sits in the E8 overlay cell.
- **MDE (one-sided 5 %, power 80 %):** Sharpe diff MDE ~0.2.
- **Look-ahead risks:** flags from past data only.
- **What a null teaches:** Positioning cannot improve the futures sleeve; stop COT work for the book.

#### COTR-3 (top 40; rank 31; raw P09): COT crowding aligned with the V11 position raises the 4-week hazard of a 1.5-sigma adverse move beyond trend maturity

- **H0 / H1:** logit coefficient on aligned crowding <= 0 / > 0.
- **Target:** indicator: 20-session position-signed return < -1.5 sigma.
- **Conditioner:** aligned crowding z, maturity.
- **Horizon / universe:** 4w / 28 COT futures.
- **Data:** cotx panel, futures panel, V11 positions.
- **Test and inference:** pooled logit, time-clustered SE; AUC increment WF. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (COTR); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'near-martingale' 0.049 -> **0.049**. V 4, F 0.85, L 2 -> EIV **0.207**.
- **Novelty (closest ids):** H-COTX-3 (extremes contrarian for returns), D-FUTTAIL; hazard for the held position is new.
- **MDE (one-sided 5 %, power 80 %):** IS ~700 adverse events: AUC gain >= 0.03.
- **Look-ahead risks:** as COTR-1.
- **What a null teaches:** Crowding does not tell which trends will break.

#### COTR-4 (top 40; rank 35; raw P12): A common speculator-positioning factor aligned with V11 positions predicts the futures sleeve's bottom-decile weeks beyond FUT-TAIL's features

- **H0 / H1:** WF AUC(features + factor) <= WF AUC(features) / higher AUC.
- **Target:** bottom-decile weekly V11 sleeve P&L.
- **Conditioner:** PC1 of position-aligned crowding across markets.
- **Horizon / universe:** 1w / V11 futures sleeve.
- **Data:** cotx panel, trendsr daily_futures, futtail features.
- **Test and inference:** walk-forward logistic, DeLong one-sided on the AUC difference. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (COTR); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'near-martingale' 0.049 -> **0.049**. V 4, F 0.75, L 2 -> EIV **0.187**.
- **Novelty (closest ids):** FUT-TAIL's L-SLV gate failed (AUC 0.665 sleeve, 0.454 vol-standardised); positioning was not among its features.
- **MDE (one-sided 5 %, power 80 %):** IS ~110 bad weeks: AUC gain >= 0.06.
- **Look-ahead risks:** reproduce the FUT-TAIL AUC first.
- **What a null teaches:** Co-reversals are not a positioning phenomenon.

### 4.7 XMAC: Cross-asset and macro stress -> crypto and TradFi vol

Candidates in the top 40: 4 of 7; summed EIV 1.09; primary **XMAC-1**.


#### XMAC-1 (PRIMARY; rank 10; raw X04): Crypto weekend realised variance predicts Monday ES/NQ realised variance beyond Friday VIX9D and a log-HAR

- **H0 / H1:** QLIKE(HAR + VIX9D + crypto weekend RV) >= QLIKE(HAR + VIX9D) / lower QLIKE.
- **Target:** Monday Garman-Klass variance of ES=F and NQ=F daily bars (Sunday 18:00 ET open to Monday close).
- **Conditioner:** BTC+ETH realised variance Fri 21:00 UTC -> Sun 22:00 UTC from 1h Bybit bars, and the absolute weekend log return.
- **Horizon / universe:** Monday session / ES, NQ (YM/RTY as arms).
- **Data:** data/research/cotx/raw ES_F, NQ_F daily (2000+); data/raw/ext IDX_VIX9D_1d (2011+); lake Bybit 1h (2020-03+).
- **Test and inference:** DM one-sided on QLIKE (weekly obs, NW lag 2); slope on log weekend RV with HAC; holiday Mondays excluded by a rule fixed in advance. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (new label XMAC); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.55 / 3 = 0.183, cap 'vol forecast' 0.199 -> **0.183**. V 2, F 0.85, L 2 -> EIV **0.351**.
- **Novelty (closest ids):** No crypto-to-TradFi vol spillover id. Closest: H-EQ-2/3 (weekend stock-perp move vs the Monday gap, a level claim), H-WKMMX-1, H-W1/W3.
- **MDE (one-sided 5 %, power 80 %):** IS ~320 weekends: partial r >= 0.14; HO 26 weekends: partial r >= 0.49 (inconclusive likely; forward read recommended).
- **Look-ahead risks:** Use the 1h bar closing by Sun 22:00 UTC (CME reopen 23:00 UTC in winter, 22:00 in summer: use the earlier stamp all year).
- **What a null teaches:** Friday VIX9D already prices weekend information; crypto weekends are not a useful sensor for TradFi risk.

#### XMAC-2 (top 40; rank 18; raw X07): The weekly NFCI change (ALFRED vintage) improves next-week futures-class realised-variance forecasts beyond the pooled HAR

- **H0 / H1:** QLIKE(pooled HAR + dNFCI) >= QLIKE(pooled HAR) / lower QLIKE.
- **Target:** next-week realised variance per market (daily log returns), 46 markets, class-averaged.
- **Conditioner:** first-release NFCI and its weekly change (vintage known_ts).
- **Horizon / universe:** 1w / 46-market futures panel.
- **Data:** lake alt_series fred NFCI/ANFCI vintages (1971+); futures panel daily (2000+).
- **Test and inference:** panel DM with time-clustered (Driscoll-Kraay) SE; MCS by class. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (XMAC); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.40 / 3 = 0.133, cap 'vol forecast' 0.199 -> **0.133**. V 2, F 0.85, L 2 -> EIV **0.266**.
- **Novelty (closest ids):** H-VOLMON-F0 (futures HAR supports IS), H-MAC7 (credit/financial conditions for 12-m outcomes), H-TVTP4. No weekly vol id with financial conditions.
- **MDE (one-sided 5 %, power 80 %):** IS ~1,330 weeks, M_eff ~5: d >= 0.03 sigma_d; HO 26 weeks: d >= 0.22 sigma_d.
- **Look-ahead risks:** NFCI is published Wednesday for the week ending Friday: use the vintage known_ts, never the observation date.
- **What a null teaches:** Financial conditions are already in realised vol; macro adds nothing at weekly horizons.

#### XMAC-3 (top 40; rank 19; raw X01): The US-close change in log VIX improves the next-day BTC/ETH realised-variance forecast beyond log-HAR + DVOL

- **H0 / H1:** QLIKE(HAR + DVOL + dlogVIX) >= QLIKE(HAR + DVOL) / lower QLIKE.
- **Target:** next 24h RV from 21:00 UTC (1h returns).
- **Conditioner:** dlog VIX close-to-close, DVOL at 21:00 UTC.
- **Horizon / universe:** 1d (US trading days) / BTC, ETH.
- **Data:** data/raw/ext IDX_VIX_1d (1990+), DVOL hourly, Bybit 1h.
- **Test and inference:** DM one-sided, NW lag 1, date-averaged. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (XMAC); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.35 / 3 = 0.117, cap 'vol forecast' 0.199 -> **0.117**. V 2, F 0.95, L 2 -> EIV **0.262**.
- **Novelty (closest ids):** H-WS08-10 is about returns; H-VVX-3 is S&P only.
- **MDE (one-sided 5 %, power 80 %):** IS ~1,350 days: d >= 0.07 sigma_d; HO ~125: d >= 0.22 sigma_d.
- **Look-ahead risks:** VIX close is 20:15-21:00 UTC: start the target window at 21:00 UTC.
- **What a null teaches:** DVOL already absorbs equity implied-vol news within the day.

#### XMAC-4 (top 40; rank 30; raw X02): VIX term-structure inversion (VIX9D > VIX3M) predicts higher next-7d crypto RV beyond log-HAR + DVOL

- **H0 / H1:** coefficient on the inversion indicator / slope <= 0 / > 0.
- **Target:** next-7d BTC/ETH RV.
- **Conditioner:** ln(VIX9D/VIX3M).
- **Horizon / universe:** 7d / BTC, ETH.
- **Data:** IDX_VIX9D_1d, IDX_VIX3M_1d, DVOL, Bybit 1h.
- **Test and inference:** DM on QLIKE + HAC slope, one-sided. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (XMAC); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'vol forecast' 0.199 -> **0.100**. V 2, F 0.95, L 1 -> EIV **0.210**.
- **Novelty (closest ids):** no crypto id uses the VIX term structure.
- **MDE (one-sided 5 %, power 80 %):** IS N_eff ~270: d >= 0.15 sigma_d; HO 0.49 sigma_d.
- **Look-ahead risks:** as XMAC-3.
- **What a null teaches:** Equity term-structure stress does not travel to crypto beyond DVOL.

#### XMAC-5 (below the cut; rank 41; raw R01): Implied term inversion (IV7 > IV30), VIX inversion and funding crowding raise the 7-day hazard of BTC entering its high-vol regime

- **H0 / H1:** log score(duration + conditioners) <= log score(duration-only hazard) / higher log score.
- **Target:** entry into the top-tercile 30d-RV state (v0 high-vol cell) within 7d.
- **Conditioner:** IV7>IV30, VIX9D>VIX3M, |funding z|.
- **Horizon / universe:** 7d / BTC.
- **Data:** deribit_svi, VIX family, lake funding, Bybit 1h.
- **Test and inference:** discrete-time logit hazard, DM on log score, one-sided. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (XMAC); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'near-martingale' 0.049 -> **0.049**. V 3, F 0.7, L 2 -> EIV **0.143**.
- **Novelty (closest ids):** H-RL3 (duration dependence), H-WS07-1, H-DS2; no conditioners from implied term structure.
- **MDE (one-sided 5 %, power 80 %):** ~35 regime entries IS, ~3 HO: underpowered for HO; IS AUC gain >= 0.08 detectable.
- **Look-ahead risks:** regime label must be computed from trailing data at each origin (no smoothed states).
- **What a null teaches:** Regime entries are not forecastable from implied stress; keep duration-only priors.

#### XMAC-6 (below the cut; rank 45; raw X06): The weekly NFCI change predicts next-week BTC/ETH RV beyond log-HAR + DVOL

- **H0 / H1:** no QLIKE gain / QLIKE gain.
- **Target:** next-7d RV.
- **Conditioner:** dNFCI (vintage).
- **Horizon / universe:** 7d / BTC, ETH.
- **Data:** NFCI vintages, DVOL, Bybit 1h.
- **Test and inference:** DM one-sided. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (XMAC); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.25 / 3 = 0.083, cap 'vol forecast' 0.199 -> **0.083**. V 1.5, F 0.8, L 1 -> EIV **0.120**.
- **Novelty (closest ids):** H-MAC7, H-TVTP4.
- **MDE (one-sided 5 %, power 80 %):** IS ~280 weeks: d >= 0.15 sigma_d; HO 0.49.
- **Look-ahead risks:** vintage known_ts.
- **What a null teaches:** Macro conditions are irrelevant for crypto vol at weekly horizons.

#### XMAC-7 (below the cut; rank 47; raw X15): The GDELT geopolitical-risk index predicts next-week oil, gold and BTC realised variance beyond HAR

- **H0 / H1:** no QLIKE gain / QLIKE gain.
- **Target:** next-7d RV of CL, GC, BTC.
- **Conditioner:** gri_GLOBAL and its change (lexicon-based, native).
- **Horizon / universe:** 7d / CL, GC, BTC.
- **Data:** data/research/sent/features_market (2024-09..2026-12).
- **Test and inference:** DM one-sided per asset, Holm over 3. Segments: llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05, HO same sign and p < 0.05), §3a tier where it is a trading claim.
- **Multiple-testing family:** FORECAST (XMAC); DSR / Holm at `ledger.n_trials(family)` on the test date.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.25 / 3 = 0.083, cap 'vol forecast' 0.199 -> **0.083**. V 1.5, F 0.6, L 1 -> EIV **0.095**.
- **Novelty (closest ids):** H-PM1 (Polymarket Gulf odds), H-SPRFX-*; GRI never used for vol.
- **MDE (one-sided 5 %, power 80 %):** IS ~90 weeks: d >= 0.26 sigma_d; HO 26 weeks: 0.49.
- **Look-ahead risks:** check that GRI known_ts is the GDELT publication time; no LLM scores.
- **What a null teaches:** Geopolitical news counts do not move realised risk beyond its own persistence.

## 5. Recommendation: the first three programmes to run in parallel

**1. CORR (correlation and dispersion). Primary CORR-1, prior 0.165, EIV 0.485, the highest single candidate.**
- **Why first.**
  - The registry has no id that forecasts realised average correlation or dispersion. The target is persistent.
  - The data are on disk and light: lake 1h bars for 92 symbols, funding, OI, DVOL, the TRENDX panel and the V11 sleeves.
  - The result feeds two things the book actually uses:
    - the §3a allocator's covariance (CORR-6, the one book-level monetisation test);
    - FUT-TAIL's finding that bad weeks are co-reversals across about 5 of 7 classes (CORR-4).
- **A null still pays.** It closes correlation-forecast risk uses, the sibling of the E6 direction, in one book-level test instead of a variant treadmill.
- **Order.** CORR-1, CORR-2 and CORR-5 first (crypto, hourly, good power). Then CORR-4 and CORR-3. CORR-6 runs only if CORR-1 or CORR-4 passes in-sample.

**2. SURF (options surface → realised distribution). Primary SURF-1, prior 0.183, EIV 0.479.**
- **Why.**
  - It extends two holdout survivors: H-VCL4 and H-WS08-22 (DVOL in HAR), and H-WS08-12 (implied predictors move the tails).
  - It uses the irreplaceable Deribit history, which we can no longer re-download, for measurement rather than for another option trade (option monetisation is LOW-YIELD).
  - It upgrades the desk's density and touch tools (SURF-6 feeds FPT).
  - It needs almost no RAM: a daily SVI summary plus 1h/5m bars.
- **First step (META2 rule 5).** Reproduce one published SVI value and confirm that the 08:00 fit uses only earlier prints.
- **Order.** SURF-1, SURF-2 and SURF-3 together (one design matrix). Then SURF-4 (needs the BTC 5m gap policy), SURF-6 (needs the FPT pipeline reproduced) and SURF-5/7.

**3. COTRISK (positioning → futures risk). Primary COTR-1, prior 0.133, EIV 0.379.**
- **Why.**
  - It aims at v1c's identified weakness: the futures sleeve takes 70 % of the IS bad-week loss and 82 % of the HO (SQUEEZE-HEDGE), and those weeks are late-trend reversals (FUT-TAIL).
  - COT has only been tested against returns (COTX), never against realised risk.
  - Data back to 1986/2006, release-dated, light.
  - It matches the user's stated priorities (COT positioning, trend).
- **Holdout.** The holdout (26 weeks) cannot settle a 4-week-horizon claim. The block must state that the verdict is IS plus the §3a book test (COTR-5), followed by a forward read.
- **Order.** COTR-1 and COTR-2 first. COTR-3/4 next. COTR-5 only if COTR-1 or COTR-3 passes.
- **Shared test with CORR.** CORR-4 and COTR-4 study the same bad weeks with different conditioners. Run COTR-4 after CORR-4, with CORR-4's forecast as a control, and test CORR-6 and COTR-5 in one joint book run so the book is not tested twice on the same weeks.

**Next when a slot frees:**
- **XSPIT, with LIQ-1 as its first step.**
  - LIQ-1 is a small, clean-holdout-only measurement (240 symbols, a fixed formula). It gives XSP-7 and LIQ-2 their point-in-time costs.
  - flow_3s reads are the heaviest job in this set. Use the chunked reader (OF-CHUNK peak 0.95 GB) and a heavy slot.
  - In the same XSPIT pass, run the registered but untested H-PAN3.
- **Then POSFAC.** Read the registered, untested H-LEV6 in the same pass.
- **Then XMACRO.** XMAC-1's holdout has 26 weekends, so register its forward read at the same time.

**RAM and governor.** SURF and COTRISK are light (< 600 MB). CORR's 1h panel for 92 symbols plus DCC fits fits in a heavy slot at about 1 GB. Streaming bootstraps follow META2 rule 11. Three at once leaves more than 1.2 GB free at today's ~3.7 GB.

## 6. Registered but untested ids that overlap these ideas (run them instead of new ids)

The registry has 213 ids without any result row. These are the ones an idea above would otherwise have duplicated:
- **H-AS2.** Liquidity withdrawal precedes moves. flow_3s now has depth at 25/100 bp for 240 symbols.
- **H-F2, H-F3.** Depth beyond the touch adds to L1; spot-vs-perp taker divergence predicts the perp. flow_3s has spot and linear.
- **H-PAN3.** Within-sector funding crowding underperforms. Fold it into the XSPIT pass.
- **H-PAN5.** Cross-sectional order-book imbalance predicts next-hour relative returns (forward).
- **H-LEV6, H-LEV7.** Funding z and market down-days raise next-day vol (forward confirmations). Read them with POS-2.
- **H-MS5b.** Spread predicts own vol for free-spread perps (forward). Read it with LIQ-3 and LIQ-5.
- **H-NNX-10.** Book features lower the 1h quantile score.
- **H-AN1.** Analog days forecast next-week BTC vol. This is a SURF-style baseline competitor.

## 7. Registration notes for the desk

- **Ledger labels.**
  - New family labels (SURF, CORR, COTR, POS, XMAC) should be added to the FORECAST regex in `research/ledger/trials.yaml`; otherwise they fall into residual OTHER.
  - CORR-B and COTR-B (the book tests) go to TREND_OVERLAY.
  - XSP goes to XS.
  - LIQ needs either a new COST family or the FORECAST label. LEDGER found that execution ids (EXECV1C) have no family today.
- **Ids.** Register one id per candidate with `tier3a: true/false` at the top level of every trading row (META2 rule 3). Put the null polarity in the title where "supports" would mean "no effect" (rule 4).
- **Benchmarks.** None of these candidates is a carry or premium claim. If XSP-7 is run net of funding, it must state its excess over the T-bill (rule 1).
- **What was seen.** I saw no outcome for any candidate. Some mechanisms are known from the literature: the stock-bond correlation and inflation link, Amihud, MAX, skewness, VRP. Their in-sample segments are weak evidence by construction (protocol §1). Their priors carry the academic cap.
- **Post hoc rule.** A lead that appears while running a block becomes a new block with new assets, venue or definitions (META2 rule 2).

## 8. Caveats

- **Priors.** Priors are still likely optimistic: META2 found 2.6× even after the divide-by-3, and the cap rule used here is that report's correction. The top-40 mean prior is about 0.11 against a programme-wide strict survival of 5.6 % since META. The EIV ranking is a ranking, not a calibrated forecast.
- **MDEs.** MDEs use N_eff from the sample spans and horizon overlap, not from the data's variances, because computing those would mean looking. Treat them as orders of magnitude.
- **Holdout length.** Every claim with a weekly or longer horizon has a holdout of at most 26 non-overlapping observations. Most will read "inconclusive" there, so the blocks should register forward reads at the same time.
- **Survivorship.** The Binance 180-perp panel (`casclong/bn1h`) has not been checked. XSP-1, XSP-3, LIQ-6 and POS-3 must rebuild PIT membership first or restrict to the Bybit snapshots.
- **One regime.** flow_3s and liquidations cover one regime (Nov–Dec 2026, including Christmas). The LIQ claims are clean-holdout-only, with an internal date split, and should be read as such.


## Appendix A. Global EIV ranking of the 47 specified candidates

| rank | id | programme | prior | V | F | L | EIV | in top 40 |
|---|---|---|---|---|---|---|---|---|
| 1 | CORR-1 | CORR | 0.165 | 3 | 0.9 | 2 | 0.485 | yes |
| 2 | SURF-1 | SURF | 0.183 | 3 | 0.8 | 2 | 0.479 | yes |
| 3 | SURF-2 | SURF | 0.167 | 2.5 | 0.9 | 2 | 0.416 | yes |
| 4 | CORR-2 | CORR | 0.165 | 2.5 | 0.9 | 2 | 0.411 | yes |
| 5 | COTR-1 | COTR | 0.133 | 3 | 0.85 | 2 | 0.379 | yes |
| 6 | LIQ-1 | LIQ | 0.087 | 4 | 0.95 | 2 | 0.371 | yes |
| 7 | CORR-4 | CORR | 0.133 | 3 | 0.8 | 2 | 0.359 | yes |
| 8 | POS-1 | POS | 0.150 | 2.5 | 0.85 | 2 | 0.359 | yes |
| 9 | LIQ-2 | LIQ | 0.087 | 4 | 0.9 | 2 | 0.353 | yes |
| 10 | XMAC-1 | XMAC | 0.183 | 2 | 0.85 | 2 | 0.351 | yes |
| 11 | SURF-6 | SURF | 0.133 | 3 | 0.75 | 2 | 0.339 | yes |
| 12 | SURF-3 | SURF | 0.133 | 2.5 | 0.85 | 2 | 0.323 | yes |
| 13 | CORR-3 | CORR | 0.150 | 2.5 | 0.75 | 2 | 0.321 | yes |
| 14 | CORR-5 | CORR | 0.150 | 2.5 | 0.8 | 1 | 0.320 | yes |
| 15 | SURF-5 | SURF | 0.165 | 2 | 0.9 | 1 | 0.317 | yes |
| 16 | XSP-6 | XSP | 0.165 | 2 | 0.9 | 1 | 0.317 | yes |
| 17 | SURF-4 | SURF | 0.117 | 2.5 | 0.85 | 2 | 0.289 | yes |
| 18 | XMAC-2 | XMAC | 0.133 | 2 | 0.85 | 2 | 0.266 | yes |
| 19 | XMAC-3 | XMAC | 0.117 | 2 | 0.95 | 2 | 0.262 | yes |
| 20 | POS-2 | POS | 0.133 | 2 | 0.9 | 1 | 0.259 | yes |
| 21 | POS-3 | POS | 0.133 | 2 | 0.85 | 1 | 0.246 | yes |
| 22 | LIQ-3 | LIQ | 0.087 | 3 | 0.85 | 1 | 0.242 | yes |
| 23 | CORR-6 | CORR | 0.045 | 5 | 0.8 | 3 | 0.240 | yes |
| 24 | XSP-7 | XSP | 0.050 | 5 | 0.8 | 2 | 0.240 | yes |
| 25 | COTR-2 | COTR | 0.073 | 3 | 0.9 | 2 | 0.237 | yes |
| 26 | COTR-5 | COTR | 0.045 | 5 | 0.85 | 2 | 0.231 | yes |
| 27 | POS-4 | POS | 0.117 | 2 | 0.9 | 1 | 0.231 | yes |
| 28 | POS-5 | POS | 0.156 | 1.5 | 0.95 | 0 | 0.222 | yes |
| 29 | XSP-0 | XSP | 0.049 | 4 | 0.8 | 3 | 0.217 | yes |
| 30 | XMAC-4 | XMAC | 0.100 | 2 | 0.95 | 1 | 0.210 | yes |
| 31 | COTR-3 | COTR | 0.049 | 4 | 0.85 | 2 | 0.207 | yes |
| 32 | XSP-2 | XSP | 0.046 | 4 | 0.85 | 2 | 0.196 | yes |
| 33 | SURF-7 | SURF | 0.100 | 2 | 0.85 | 1 | 0.190 | yes |
| 34 | LIQ-4 | LIQ | 0.087 | 2 | 0.85 | 2 | 0.188 | yes |
| 35 | COTR-4 | COTR | 0.049 | 4 | 0.75 | 2 | 0.187 | yes |
| 36 | XSP-1 | XSP | 0.049 | 4 | 0.75 | 2 | 0.187 | yes |
| 37 | XSP-3 | XSP | 0.049 | 4 | 0.75 | 2 | 0.187 | yes |
| 38 | XSP-4 | XSP | 0.046 | 4 | 0.9 | 1 | 0.186 | yes |
| 39 | XSP-5 | XSP | 0.046 | 4 | 0.9 | 1 | 0.186 | yes |
| 40 | LIQ-5 | LIQ | 0.117 | 2 | 0.6 | 1 | 0.160 | yes |
| 41 | XMAC-5 | XMAC | 0.049 | 3 | 0.7 | 2 | 0.143 | no |
| 42 | LIQ-6 | LIQ | 0.100 | 1.5 | 0.8 | 1 | 0.140 | no |
| 43 | CORR-7 | CORR | 0.046 | 2.5 | 0.85 | 2 | 0.138 | no |
| 44 | CORR-8 | CORR | 0.045 | 3 | 0.8 | 1 | 0.128 | no |
| 45 | XMAC-6 | XMAC | 0.083 | 1.5 | 0.8 | 1 | 0.120 | no |
| 46 | XSP-8 | XSP | 0.049 | 3 | 0.6 | 1 | 0.108 | no |
| 47 | XMAC-7 | XMAC | 0.083 | 1.5 | 0.6 | 1 | 0.095 | no |

## Appendix B. All 213 raw ideas and their screen

Codes: **KEEP** kept as a candidate; **DUP** near-duplicate of a registered id; **EXH** exhausted / low-yield direction, no new angle; **POW** underpowered on the data we have; **DATA** needs data not on disk; **LAH** look-ahead / non-PIT source; **VAR** folded into a kept candidate as a variant or arm; **LOW** passes screens, information value too low.

| raw | idea | target | conditioner | horizon | universe | screen | closest ids / reason |
|---|---|---|---|---|---|---|---|
| V01 | Implied ATM term-structure slope ln(IV7/IV30) predicts the realised-vol term structure (vol expectations hypothesis) | RV 7d vs 30d | IV term slope | 7-30d | BTC,ETH | KEEP | H-VCL4, H-WS08-22, D-O6F-1e, H-OPTW1-10 |
| V02 | IV90/IV30 slope predicts 30-90d realised variance | RV 30-90d | IV term slope | 1-3m | BTC,ETH | VAR | arm of V01; monthly horizon underpowered (HO 2 obs) |
| V03 | Smile curvature BF25 predicts next-7d jump-variation share / realised kurtosis | jump share | BF25_7 | 7d | BTC | KEEP | H-WS05-1..5, H-VOLTF-2, H-JD2 |
| V04 | Skew RR25 predicts next-7d downside-semivariance share | RS-/RV | RR25_7 | 7d | BTC,ETH | KEEP | H-WS08-22 (rr25 adds nothing to RV level), H-WS08-12, H-VCL2, H-INTX-7 |
| V05 | Variance-premium-rescaled 7d risk-neutral density beats HAR-t for 7d return densities | density | full 7d smile | 7d | BTC,ETH | KEEP | no RND id; H-WS08-22, H-VCL4, H-JD1, H-FLD1, H-WS04-6 |
| V06 | Implied-vol inputs improve FPT touch-probability calibration | touch odds | IV7/RV, RR25 | 24-72h | BTC,ETH | KEEP | H-FPT-22 (funding/OI/basis/LS not needed), H-FPT-1 |
| V07 | ln(IV_ETH/IV_BTC) predicts ln(RV_ETH/RV_BTC) | relative vol (log ratio) | IV ratio | 7-30d | ETH/BTC | KEEP | H-OPTW1-12 (traded, not forecast) |
| V08 | DVOL vol-of-vol predicts next-7d BTC jump frequency | jump count | DVOL realised vol | 7d | BTC | KEEP | H-ACFR-F3, H-VVX-3 (S&P), H-JD2 |
| V09 | Deribit 30d futures basis as an RV predictor | RV | iv_basis_ann_30 | 7d | BTC,ETH | LOW | no mechanism beyond funding/DVOL |
| V10 | Option put/call volume ratio predicts RV beyond DVOL | RV | put/call volume | 1-7d | BTC | EXH | E5 gamma/flow option signals 0/10; H-IN3-05 |
| V11 | Options block-trade share predicts IV changes | IV change | block share | 1d | BTC | EXH | E5; flow-based option signal |
| V12 | Aggressor-signed vega flow predicts IV | IV change | signed vega | 1d | BTC,ETH | DUP | H-IN3-05 (NBP), D-IN3-4 |
| V13 | Option liquidation prints cluster before perp cascades | cascade | option liq flag | 1d | BTC | POW | rare prints since 2024-11 |
| V14 | VRP (IV - HAR) predicts RV beyond HAR | RV | VRP | 7d | BTC,ETH | DUP | H-VCL4, H-VOLS-1, H-WS08-22 |
| V15 | Short-dated IV misprices the weekend variance discount | weekend var | IV daily expiries | 2d | BTC | EXH | E3 option monetisation; H-GX-11, H-W1 |
| V16 | DVOL reaction at the US equity open predicts US-session RV | RV 8h | DVOL intraday | 8h | BTC | LOW | clock rule; DVOL already in HAR |
| V17 | Realised-vol forecasts predict DVOL changes | DVOL change | HAR | 1d | BTC | DUP | H-VOLTF-16, H-VOLTF-F1 |
| V18 | SVI wing slopes give crash probability | left tail | wing slope | 7d | BTC | VAR | arm of V05 (tail calibration) |
| V19 | ETH smile shape vs ETH RV (options_eth 2024-11+) | RV/jumps | ETH smile | 7d | ETH | VAR | ETH arms of V03/V04 (SVI summary has ETH from 2020) |
| V20 | BTC-ETH implied correlation | correlation | implied corr | 30d | BTC,ETH | DATA | no ETHBTC options |
| V21 | Quarterly-expiry weeks raise BTC realised vol | RV | expiry calendar | 7d | BTC | EXH | E1 clock rules; STRANGE1 expiries |
| V22 | 10-delta put IV predicts perp cascade frequency | cascade count | put wing IV | 7d | BTC | VAR | arm of V05; CASCADE proxies |
| V23 | Realised-vs-implied skew gap predicts RR changes | RR change | skew gap | 7d | BTC | EXH | H-OPTW3-4c; E3 |
| V24 | Hourly mark dispersion (mad_mark) as IV-uncertainty predictor of RV | RV | mark dispersion | 1d | BTC | LOW | noisy; no mechanism |
| X01 | US-close change in log VIX predicts next-day BTC/ETH RV beyond HAR+DVOL | RV 1d | dlog VIX | 1d | BTC,ETH | KEEP | H-WS08-10 (returns), H-VVX-3 (S&P) |
| X02 | VIX term-structure inversion predicts next-7d crypto RV | RV 7d | VIX9D/VIX3M | 7d | BTC,ETH | KEEP | none for crypto RV |
| X03 | VVIX/VIX predicts crypto RV | RV | VVIX/VIX | 1-7d | BTC | VAR | arm of X02; H-VVX-3 contradicted IS on S&P |
| X04 | Crypto weekend realised variance predicts Monday ES/NQ variance beyond Friday VIX | ES/NQ Monday var | BTC/ETH weekend RV | Mon | ES,NQ | KEEP | H-EQ-2/3 (direction of gap), H-WKMMX-1, H-W1/W3 |
| X05 | Weekend crypto RV predicts Monday ES open-to-close RV | ES var | weekend RV | Mon | ES | VAR | arm of X04 |
| X06 | NFCI weekly change predicts next-week crypto RV | RV 7d | NFCI vintage | 7d | BTC,ETH | KEEP | H-MAC7, H-TVTP4 |
| X07 | NFCI (vintage) predicts next-week futures-class RV beyond pooled HAR | RV 7d | NFCI | 7d | 46 futures | KEEP | H-VOLMON-F0, H-MAC7 |
| X08 | HY OAS changes predict crypto RV | RV | HY OAS | 7d | BTC | POW | HY OAS on disk only from 2023-11 |
| X09 | Real-yield changes predict crypto RV | RV | DFII10 | 7d | BTC | LOW | H-WS08-10 inconclusive; weak mechanism for vol |
| X10 | Dollar index changes predict crypto RV | RV | DTWEXBGS | 7d | BTC | LOW | weak mechanism |
| X11 | USDC/USDT basis deviations predict crypto RV | RV | stablecoin basis | 1d | BTC | POW | usdcusdt_1m only 2026-08..11 |
| X12 | Stablecoin supply growth predicts vol | RV | stablecoin supply | 30d | BTC | LAH | DefiLlama revisable; H-FU1, H-WS08-7, H-CB-ST1 |
| X13 | Fear & Greed predicts RV | RV | F&G | 7d | BTC | LOW | F&G is built from vol (mechanical); H-WS08-11 |
| X14 | GDELT attention predicts BTC RV | RV | GDELT | 1d | BTC | DUP | H-NEWS1, H-NEWS3 (contradicts) |
| X15 | GDELT geopolitical-risk index predicts oil, gold and BTC RV | RV | GRI | 7d | CL,GC,BTC | KEEP | H-PM1 (Polymarket), H-SPRFX-* |
| X16 | Wikipedia / HN attention predicts RV | RV | wiki/HN | 1d | BTC | DUP | H-NEWS3 |
| X17 | Mempool / fees predict BTC RV | RV | on-chain | 1d | BTC | LOW | H-NEWS1 inputs; revisable vendor |
| X18 | Vintage-model macro surprise size predicts futures RV on release days | RV event | surprise | 1d | futures | LOW | conditional event-vol (META2 rule 9, ~4 %); H-MAC8, H-WMN-12 |
| X19 | Options term structure prices a CPI bump | implied event var | IV TS | 1d | BTC | LOW | O6F found FOMC priced fairly; E3 |
| X20 | FOMC/CPI variance ratio in futures | RV event | calendar | 1d | futures | LOW | textbook; H-WMN-12, H-WS05-9 |
| X21 | ES intraday RV spills into BTC RV in US hours | RV 1h | ES RV | 1h | BTC | VAR | arm of X01 (ES 1h only from 2024-08) |
| X22 | Gold vol shocks predict BTC vol | RV | GC RV | 7d | BTC | LOW | no mechanism |
| X23 | Oil vol shocks predict crypto vol | RV | CL RV | 7d | BTC | LOW | no mechanism |
| X24 | Treasury realised vol predicts crypto RV | RV | ZN RV | 7d | BTC | VAR | arm of X06 |
| X25 | Real yields predict crypto-equity correlation regime | corr | DFII10 | 1m | BTC,NQ | VAR | conditioner inside C03 |
| X26 | Crypto risk-off spills into JPY vol | FX RV | BTC RV | 1d | 6J | LOW | no payer, low payoff |
| C01 | Futures class-sleeve correlation forecast (DCC + macro) beats DCC/EWMA | corr matrix 21d | DCC, NFCI, inflation regime | 21d | 7 V11 classes | KEEP | H-WS05-15, H-TVTP2, D-FUTTAIL |
| C02 | Stock-bond correlation sign predicted by first-release inflation (ALFRED) | corr ES/ZN | core CPI vintage | 63d | ES,ZN | KEEP | no id; academic |
| C03 | BTC-NQ correlation forecast with rates/dollar/VIX conditioners | corr BTC/NQ | DFII10, DTWEX, VIX | 7d | BTC,NQ | KEEP | H-WS08-20/21 (betas), H-TVTP4 |
| C04 | Average pairwise alt correlation forecast beyond EWMA/DCC | avg corr 7d | DVOL, funding dispersion, OI build | 7d | L universe | KEEP | H-WS05-15, H-RELX-21, H-INTX-10, H-TVTP2 |
| C05 | Cross-sectional dispersion of alt returns is forecastable beyond its own HAR | XS dispersion 7d | DVOL, funding dispersion | 7d | PIT perp panel | KEEP | none (dispersion ids are unrelated) |
| C06 | Absorption ratio predicts futures-sleeve drawdowns | bad weeks | PC1 share | 1w | futures | DUP | FUT-TAIL L-SLV (gate failed) |
| C07 | Crypto correlations rise in down moves | tail dependence | state | 1d | alts | DUP | H-INTX-10, H-RELX-11 |
| C08 | DVOL predicts co-jump probability | co-jumps | DVOL | 1h | alts | DUP | H-WS05-12 |
| C09 | Dispersion forecast times XS signal strength | XS IC | dispersion | 7d | PIT panel | KEEP | overlay; H-XS1, H-IX-1 |
| C10 | Correlation forecasts in the 3a allocator raise walk-forward book Sharpe | book Sharpe | C01/C04 forecasts | 1m | v1c structure | KEEP | H-TRISK-2, H-PORT-2; E6 sibling |
| C11 | Alt BTC-beta forecast from OI/funding | beta | OI, funding | 7d | alts | LOW | H-PX-6 contradicts; low payoff |
| C12 | Crypto-gold correlation regimes | corr | state | 1m | BTC,GC | LOW | no payer |
| C13 | Cross-class vol lead-lag (equity vol -> commodity vol) | RV | ES RV | 1w | futures | LOW | low payoff |
| C14 | TVTP mixture covariance beats DCC on crypto 1h | covariance 1h | TVTP | 1h | BTC,ETH,SOL,basket | KEEP | extends H-TVTP2 (supports both, gold/silver) |
| C15 | Funding co-movement predicts deleveraging | deleveraging | funding corr | 7d | alts | DUP | H-RELX-21 |
| C16 | BTC-ES correlation by time of day | corr | session | 1h | BTC,ES | LOW | descriptive, clock |
| L01 | Abdi-Ranaldo / Corwin-Schultz bar estimators predict measured quoted spreads | half-spread | 1h OHLC | 1d | 240 perps | KEEP | H-WS10-15 (Roll invalid), H-GEO8, H-MS5 |
| L02 | Point-in-time cost model re-scores breadth / XS results | net Sharpe | L01 costs | n/a | PIT panel | KEEP | TRENDX, XSEW, XSD, XSX |
| L03 | Next-hour spread forecast beats the hour-of-week profile | spread 1h | RV, turnover, funding clock | 1h | 240 perps | KEEP | H-GEO8 (contradicts), H-MS5 |
| L04 | Depth withdrawal precedes moves | depth | book | 1-5m | perps | DUP | H-AS2 is registered but untested: run it instead |
| L05 | Bar-close crowding: trend-aligned taker flow and impact at 4h closes | impact | 4h close windows | 10-30m | 240 perps | KEEP | none; EXEC-V1C context |
| L06 | Spreads widen around funding settlement | spread | funding clock | 30m | perps | DUP | H-STRANGE1-C09/C11 |
| L07 | Weekend liquidity thinning | spread/depth | weekend | 2d | perps | DUP | WKMM*, H-F4 |
| L08 | Amihud persistence and cross-sectional premium | XS return | illiquidity | 7d | PIT panel | VAR | = S02 |
| L09 | Time-varying Kyle lambda as liquidity state | lambda | state | 1h | perps | DUP | H-RELX-31, H-WS10-7 |
| L10 | Concave aggregate impact | impact | flow | 1m | perps | DUP | H-IX-21, H-WS10-8 |
| L11 | Spot vs perp spread/depth and price discovery | info share | spot vs perp | 1m | BTC,ETH | DUP | H-WS10-12 |
| L12 | Liquidity commonality (PC1 of spread changes) predicts market RV | RV 1h | liquidity factor | 1h | 240 perps | KEEP | H-MS5 (own spread, contradicts), H-LC2 |
| L13 | Maker fill probability vs queue | fill prob | queue | 1h | perps | DUP | EXEC-V1C, H-WMQ-2 |
| L14 | Average trade size share predicts next-day RV / spreads | RV | qv/n | 1d | 180 Binance perps | KEEP | H-MS2, H-SIM3 |
| L15 | Binance-vs-Bybit volume share as liquidity state | spread | venue share | 1d | perps | LOW | low payoff |
| L16 | Cascade slippage cost | slippage | liquidations | 1h | perps | POW | liquidations since 2026-11-08 |
| L17 | Stop slippage inside jumps | slippage | jumps | 1m | perps | DUP | H-WS05-13 |
| L18 | Slippage model from own desk fills | slippage | fills | n/a | desk | POW | few live fills |
| L19 | Spread-to-sigma ratio as a cost characteristic | cost | spread/sigma | 1d | perps | VAR | arm of L03 |
| F01 | Hourly taker-imbalance long memory is a persistent coin trait | Hurst of sign | flow | n/a | Binance 180 | LOW | descriptive; H-MS3, H-MD1 |
| F02 | 24h net taker imbalance predicts the next funding change beyond FUNDR-F1 | funding change | taker imbalance | 8-72h | BTC,ETH,L | KEEP | H-FUNDR-F1/F2, H-CASCLONG-P2 |
| F03 | Daily taker imbalance predicts next-day RV | RV 1d | imbalance | 1d | perps | DUP | H-RELX-26 (1h/4h, inconclusive) |
| F04 | Persistent net taker buying predicts XS underperformance | XS return | 7d taker share | 7d | Binance 180 | VAR | = S08 |
| F05 | VPIN on hourly bars | toxicity | VPIN | 1h | perps | DATA | needs trade-level history beyond 1h aggregates |
| F06 | Toxicity predicts next-hour spread widening | spread | imbalance | 1h | 240 perps | VAR | conditioner arm of L03 |
| F07 | Trade-count bursts as Hawkes vol driver | RV | trade count | 1h | perps | DUP | H-VB4, H-JD2 |
| F08 | Max-trade share (whale presence) predicts RV/returns | RV | max_trade | 1h | 240 perps | LOW | 51 days; no payer |
| F09 | Spot-perp taker divergence predicts the perp | return | spot vs perp flow | 5m | BTC | DUP | H-F3 registered, untested: run it instead |
| F10 | Flow anomalies flag volatility | RV | anomaly | 5m | perps | DUP | H-OF1, H-OF6 |
| F11 | Participant-type flow | return | types | 1m | 5 coins | DUP | H-PART* |
| F12 | Absorption (flow with no move) reverses | return | absorption | 1h | perps | DUP | H-RELX-27 |
| F13 | Cross-venue taker divergence | return | venues | 5m | BTC | DUP | H-RELX-37, H-XV1, H-PART7 |
| F14 | Binance-vs-Bybit OI divergence predicts the funding spread | funding spread | OI share | 1d | perps | LOW | XFUND: spread trading costs 2x gross |
| F15 | Order flow before liquidation clusters | liquidations | flow | 5m | perps | POW | liquidations since 2026-11-08 |
| F16 | Taker-imbalance autocorrelation sign flips with vol-of-vol | autocorr | vol-of-vol | 1h | perps | DUP | H-RELX-19 |
| P01 | Cross-venue positioning factor improves the funding-regime forecast | funding regime 72h | funding x2, CME basis, RR25, LS | 72h | BTC,ETH | KEEP | H-FUNDR-F1/F2, D-FUNDR-P1, D-XFUND-5, H-CARRY-2 |
| P02 | Options skew changes lead perp funding changes | funding change | dRR25 | 8-72h | BTC,ETH | KEEP | H-WS08-9 (RR -> returns), D-XFUND-5 |
| P03 | Account LS extremes set the funding reversion speed | funding half-life | LS z | 72h | BTC,ETH | VAR | arm of P01 |
| P04 | OI/volume latent leverage predicts RV and left tail | RV/tail | OI/volume | 7d | perps | DUP | H-RELX-15 (inconclusive) |
| P05 | Funding dispersion across coins predicts market RV | RV | funding dispersion | 7d | L | VAR | conditioner in C04/C05 |
| P06 | Funding regimes and trend payoff | trend R | funding | trade | perps | DUP | FUNDR (H-FUNDR-4/9/10) |
| P07 | Crowding (/funding z/, LS z, OI build) predicts next-7d RV beyond HAR+DVOL | RV 7d | crowding | 7d | BTC,ETH,L | KEEP | H-WS08-12, H-RELX-15/16/21, H-INTX-8 |
| P08 | COT speculator crowding predicts downside semivariance against the crowd | RS against crowd 4w | COT z156 | 4w | 28 COT futures | KEEP | H-COTX-1..9 (returns only), H-METALS-8, H-IN3-09 |
| P09 | COT crowding aligned with the trend raises the trend-reversal hazard | P(adverse 1.5 sigma) | COT x trend | 4w | 28 COT futures | KEEP | D-FUTTAIL, H-TR-23, H-COTX-3 |
| P10 | Hedger pressure predicts realised skewness | skew | hedger net | 4w | futures | VAR | arm of P08 |
| P11 | Total COT OI growth predicts RV | RV | COT OI | 4w | futures | VAR | arm of P08 |
| P12 | Common speculator positioning factor predicts futures-sleeve bad weeks | bad weeks | PC1 crowding | 1w | 28 COT futures | KEEP | FUT-TAIL L-SLV, H-SQZH-2 |
| P13 | CME BTC COT predicts crypto vol | RV | BTC COT | 1w | BTC | POW | weekly since 2017-12, ~450 obs, many regime changes |
| P14 | Halve V11 positions where COT crowding is flagged (book test) | book Sharpe | P08/P09 flags | 1w | V11, v1c | KEEP | overlay; H-COTX-6, H-METALS-8 |
| P15 | Deribit-vs-Bybit funding lead-lag | funding | venue | 8h | BTC | LOW | D-XFUND-5 context; no payer after cost |
| P16 | CME basis as positioning predictor of crypto RV | RV | CME basis | 7d | BTC | VAR | input of P01/P07 |
| P17 | Account-LS crowding cross-section (23 coins) | XS return | LS z | 72h | 23 coins | KEEP | H-RELX-16 (time series, supports both) |
| P18 | Vol decay after OI flushes | RV | OI drop | 24h | perps | DUP | H-S4, CASCADE |
| P19 | Liquidation imbalance predicts next-hour returns | return | liq imbalance | 1h | perps | POW | 2 months of liquidations |
| P20 | Liquidation intensity vs OI-drop proxy calibration | liquidations | OI proxy | 4h | perps | DUP | H-CASCADE-V1/V2 |
| P21 | Premium-index nowcast of the next funding print beyond FUNDR-F1 | funding print | premium index | 8h | BTC,ETH,18 idx | KEEP | H-FUNDR-F1, H-CARRY-2 |
| P22 | OI-VWAP 'pain level' attracts vol | RV | OI-weighted price | 1d | perps | LOW | geometry family; no payer |
| S01 | Leverage build-up (OI notional growth beyond turnover) predicts XS underperformance | XS return 7d | dOI vs turnover | 7d | Binance 180 / Bybit 92 | KEEP | H-RELX-21 (PC1 dlogOI -> market), H-P2, H-WS08-4 (time series) |
| S02 | Amihud illiquidity premium in perps | XS return 7d | illiquidity | 7d | TRENDX 614 PIT | KEEP | H-LC2 (vol), H-WMS-6 |
| S03 | Cross-sectional funding carry inside perps | XS return | funding level | 7d | PIT panel | EXH | E2 carry: CARRYX perp-only primaries contradict HO; H-C1 |
| S04 | Abnormal turnover (attention) predicts next-week returns | XS return | turnover shock | 7d | PIT panel | LOW | H-ALTWK-3 contradicts HO; H-SEC3/4 |
| S05 | Idiosyncratic vol predicts lower returns | XS return | IVOL | 30d | panel | DUP | H-PAN2 (contradicts IS) |
| S06 | MAX (lottery) effect weekly | XS return 7d | MAX 30d | 7d | TRENDX 614 PIT | KEEP | H-ALTWK-S3 (weekend only) |
| S07 | Realised skewness predicts lower XS returns | XS return 7d | skew 30d | 7d | TRENDX 614 PIT | KEEP | H-IN3-07/08 (futures FSKEW), H-ALTWK-1 |
| S08 | Taker chase: persistent net taker buying predicts XS underperformance | XS return 7d | taker share z | 7d | Binance 180 | KEEP | H-RELX-35 (time series, contradicts HO), H-CASCLONG-P1/P2 |
| S09 | Change in average trade size predicts XS returns | XS return | trade size | 7d | Binance 180 | LOW | no payer |
| S10 | Betting against beta in perps | XS return | beta | 30d | panel | DUP | H-WS08-18, PAPERX BAB (HO -1.32), H-PAPERX-F2 |
| S11 | XS momentum / reversal | XS return | momentum | 7-30d | panel | DUP | H-WS08-16, H-PAN1, H-TF-9 |
| S12 | New listings underperform | XS return | listing age | 30d | panel | DUP | H-CB-LS3 |
| S13 | Characteristics improve the cross-sectional relative-vol forecast beyond panel HAR | XS log RV 7d | OI/turnover, funding, age, illiquidity | 7d | PIT panel | KEEP | H-VM1 (panel HAR), H-XS1 (low-vol ranking) |
| S14 | Panel HAR + characteristics for relative vol | XS RV | chars | 7d | panel | VAR | = S13 |
| S15 | Weekly composite XS book (IX + XS1 + new survivors) at PIT costs | net Sharpe | composite | 7d | PIT panel | KEEP | H-IX-5, H-XSD-3, H-XSX-S2 |
| S16 | Downside beta XS | XS return | downside beta | 30d | alts | DUP | H-PX-6 |
| S17 | Coskewness with BTC | XS return | coskew | 30d | panel | LOW | weak and correlated with S07 |
| S18 | Sector / narrative momentum | XS return | sector | 7d | panel | DUP | H-SEC2/3/4 |
| S19 | Funding beta as characteristic | XS return | funding beta | 30d | panel | LOW | no mechanism |
| S20 | Stock perps cross-section | XS return | factors | 1m | stock perps | DUP | H-XSEQ-1, H-XSEQ-S1 |
| S21 | US-stock fundamentals | XS return | fundamentals | 1m | 2,568 stocks | EXH | FUNDX 0/14; H-FUNDX-* |
| S22 | Issuer sentiment cross-section (20 tickers) | XS return | GDELT issuer tone | 1w | 20 stocks | POW | 20 names x 2 years; H-SENT-1..5 |
| S23 | OI-weighted funding paid as XS signal | XS return | funding cost | 7d | panel | VAR | = S03 (EXH) |
| S24 | Venue-share shift XS | XS return | venue share | 7d | panel | LOW | no payer |
| S25 | Funding-adjusted momentum | XS return | momentum - funding | 7d | panel | DUP | H-TR-16, H-CB-SX2 |
| U01 | Pooled futures HAR with macro | RV | macro | 1w | futures | VAR | = X07 |
| U02 | Trend maturity predicts negative realised skewness in the trend direction | signed skew 4w | trend age/stretch | 4w | 46 futures | KEEP | D-FUTTAIL (83 % late-trend reversals), H-TR-23 |
| U03 | Number of classes reversing together | co-reversal | corr | 1w | futures | VAR | arm of C01/P12 |
| U04 | RV term structure as trend gate | trend R | RV5/RV63 | trade | futures | EXH | E6 vol risk uses; VOLTF |
| U05 | Futures carry / basis-momentum | return | roll yield | 1m | futures | DATA | needs second-nearby settles (paid) |
| U06 | Equity index overnight vs intraday | return | session | 1d | ES,NQ | EXH | E1 clock rules |
| U07 | Agricultural vol seasonality | RV | season | 1m | ags | LOW | textbook; no payoff |
| U08 | FX futures vol around ECB meetings | RV | ECBDFR | 1d | 6E | LOW | event-conditional; low payoff |
| U09 | VIX term structure predicts ES RV | RV | VIX TS | 1d | ES | LOW | known; H-VVX-3 |
| U10 | Metals vol vs real yields | RV | DFII10 | 1w | GC,SI | LOW | no payoff |
| U11 | Commodity inventories | return | inventory | 1m | energy | DATA | not on disk |
| U12 | Futures volume-based liquidity screens | cost | yfinance volume | 1d | futures | LAH | displayed-contract volume unreliable (v11u §2) |
| U13 | COT concentration predicts realised kurtosis | kurtosis | COT | 4w | futures | VAR | arm of P08 |
| R01 | Hazard of entering the high-vol regime from implied TS inversion and crowding | regime entry 7d | IV7>IV30, VIX TS, funding | 7d | BTC | KEEP | H-RL3 (duration), H-WS07-1, H-DS2 |
| R02 | DVOL-driven v0 transition matrices | transitions | DVOL | 1d | BTC | DUP | H-WS07-*, H-DS2, H-TVTP* |
| R03 | Calm duration predicts breakout size | breakout | compression | 1d | perps | DUP | H-RELX-17 |
| R04 | NFCI predicts futures risk-off transitions | regime | NFCI | 1w | futures | VAR | arm of X07 |
| R05 | Futures-sleeve bad-week probability model | bad weeks | many | 1w | futures | DUP | FUT-TAIL L-SLV |
| R06 | Roughness as vol-of-vol state | vol-of-vol | H | 1m | perps | DUP | H-ACFR-F3 |
| K01 | CME quarterly roll effects on Bybit basis/funding | basis | CME expiry | 1w | BTC | EXH | STRANGE1 (CME expiries) |
| K02 | Crypto index-fund month-end rebalancing | return | month-end | 1d | alts | DATA | D-STRANGE1-DB data-blocked |
| K03 | Spot ETF creation flows timing | return | ETF flows | 1d | BTC | DATA | ETF-FLOW queued, needs download |
| K04 | Options-expiry pinning | price | expiry | 1d | BTC | EXH | GEOM, OPTW3 |
| K05 | Token-unlock supply events | return | unlocks | 7d | alts | DATA | no PIT calendar on disk |
| K06 | Bybit listing / maintenance announcements | RV | announcements | 1d | alts | DUP | H-WMN-4 |
| K07 | Funding-settlement OI dodge | OI | settlement | 1h | perps | DUP | H-STRANGE1-C11/C12 |
| K08 | Treasury auction days and bond-futures vol | RV | auctions | 1d | ZN,ZB | DATA | auction calendar not on disk |
| K09 | Asian-session open liquidity | spread | session | 1h | perps | EXH | E1 clock rules |
| K10 | Holiday thin-liquidity spreads (Christmas 2026) | spread | holiday | 1w | perps | POW | one holiday season in flow_3s |
| D01 | RR25 predicts returns | return | RR25 | 1-7d | BTC | DUP | H-WS08-9 |
| D02 | VIX shocks predict next-day BTC returns | return | dVIX | 1d | BTC | LOW | direction 4.7 %; H-WS08-10 |
| D03 | COT predicts returns | return | COT | 1-4w | futures | DUP | H-COTX-1..9 |
| D04 | Funding predicts returns | return | funding | 1-30d | perps | DUP | H-WS08-2 |
| D05 | GDELT tone predicts returns | return | tone | 1d | BTC | DUP | H-SENT-*, H-NEWS* |
| D06 | Polymarket probabilities lead BTC | return | Polymarket | 1d | BTC | DATA | 2 snapshots on disk; H-PM1/PM2 |
| D07 | Miner capitulation (hash rate) predicts returns | return | hash rate | 30d | BTC | LOW | direction, revisable vendor |
| D08 | Macro surprises move BTC | return | surprise | 1d | BTC | DUP | H-MAC8 |
| D09 | Weekend crypto move predicts the Monday ES gap | return | weekend move | Mon | ES | DUP | H-EQ-2/3 |
| D10 | Pre-FOMC drift | return | FOMC | 1d | ES,BTC | DUP | H-O6F-P2, P2REREAD |
| D11 | BTC dominance trend predicts alt returns | return | dominance | 7d | alts | LOW | direction; H-PAPERX-F2 |
| D12 | Stablecoin depeg predicts BTC returns | return | depeg | 1d | BTC | POW | 3.5 months of USDC/USDT |
| D13 | Fear & Greed contrarian | return | F&G | 7-30d | BTC | DUP | H-WS08-11 |
| D14 | Further external trend/breakout strategies | return | external | various | various | EXH | E9 EXHAUSTED (4/150) |
| D15 | Small transformers on the new features for direction | return | features | 1d | perps | EXH | E7 2/38; direction 4.7 % |
| D16 | Pre-listing announcement drift | return | announcements | 1d | alts | DATA | announcement history not PIT on disk |
| M01 | VIP0 MM on low-vol alts | P&L | regime | 1h | alts | EXH | E4 market making |
| M02 | Weekly straddle with maker execution | P&L | VRP | 7d | BTC | EXH | E3; svix_fwd calibrates costs |
| M03 | RND-informed strike selection for VRP harvest | P&L | RND | 7d | BTC | EXH | E3 (V05 is the measurement only) |
| M04 | BTC-vs-ETH options dispersion trade | P&L | IV ratio | 30d | BTC,ETH | EXH | E3; H-OPTW1-12 |
| M05 | Gamma scalping | P&L | RV vs IV | 7d | BTC | EXH | E3 |
| M06 | Calendar spreads on the IV term slope | P&L | TS slope | 7-30d | BTC | DUP | H-OPTW1-10/11 |
| T01 | Gate trend entries on IV term inversion | trend R | IV TS | trade | crypto | EXH | E6/E8 overlays; VOLMON |
| T02 | Size trend by correlation forecasts | book Sharpe | corr | 1m | v1c | VAR | = C10 |
| T03 | Exit trends on COT crowding | book Sharpe | COT | 1w | V11 | VAR | = P14 |
| T04 | VIX-regime gates on futures trend | trend R | VIX | 1d | futures | EXH | E8; H-XVB-6 |
| T05 | Relative trend on log ratios | P&L | ratio trend | 1d | pairs | EXH | E10 pairs/spreads |
| T06 | Trend on the missing futures | book Sharpe | paid data | 1d | futures | DATA | FUT-BREADTH (paid, user's call) |
| E01 | Hour-of-week vol profile stability | profile | clock | n/a | perps | DUP | H-GEO1 |
| E02 | Roughness as state | RV | H | 1m | perps | DUP | H-ACFR-F3 |
| E03 | Funding half-life by regime | half-life | regime | n/a | perps | DUP | D-FUNDR-P1 |
| E04 | Deribit tick spreads vs model | spread | ticks | n/a | BTC,ETH | DUP | TCAL |
| E05 | Recorder quote spreads persistence (from 2026-12-25) | spread | quotes | 1d | BTC options | POW | 4 days of recorder data |
| E06 | Jump-variation share persists | jump share | own lag | 7d | BTC | VAR | baseline of V03 |
| E07 | Semivariance asymmetry persistence | RS- | own lag | 7d | perps | DUP | H-VCL2 |
| E08 | Fundamentals and stock-perp vol | RV | fundamentals | 1m | stock perps | LOW | low payoff |
