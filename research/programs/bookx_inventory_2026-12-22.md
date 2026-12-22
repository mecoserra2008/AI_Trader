# BOOKX inventory: every tradable return stream we have built (2026-12-22)

Program BOOKX, part A (harvest). Governing rule: docs/RESEARCH_PROTOCOL.md §3a, the book-candidate tier (user decision 2026-12-22, commit 8256340).

This file only extracts what the studies already produced. It computes no new statistic. All numbers below are the parent studies' own reported figures, copied from `research/hypotheses_results.jsonl` and the reports. Per-stream statistics in the BOOKX definitions (NW t, one-sided p, IS vs HO) are computed only after the BOOKX registration (part B). They are reported in `research/reports/bookx_2026-12-22.md`.

## 1. What counts as a strategy here

A strategy here is a **tradable daily net return stream** produced by a deterministic rule, net of that study's cost and funding model. Relationships used only for forecasting are listed in §4 but are not in the stream universe. That covers IC, hit rates, DM tests, vol forecasts, hold probabilities, regime labels and classifiers without a P&L book.

**Regenerable** means the producing module persisted the daily stream: a parquet or npz under `data/research/<study>/`, or the CMP re-walk cache. BOOKX reads that output; it does not re-run or re-fit anything.

- Every input file is hashed in `data/research/bookx/manifest.json`. That file has 323 streams and lists files with sha256.
- The universe file is `data/research/bookx/streams.parquet`, sha256 `54d7badb...ebc6f06`.
- The builder is `src/ai_trader/research/bookx/streams.py`.

## 2. Strategy-level harvest (parent studies' own numbers, net of costs)

IS = `llm_in_sample` (before 2026-07-01); HO = `clean_holdout`. "Trials" is the parent study's declared trial count where the code or registration states one.

| strategy (parent) | assets | tf | reported IS (net) | reported HO (net) | parent trials | parent verdict | why asset/class-specific could make sense | stream in U |
|---|---|---|---|---|---|---|---|---|
| TRENDSR V0 composite (trend + carry + skew/vov), Carver-style (H-TRENDSR-1) | 46 futures | 1d | Sharpe 0.33 (2000s 0.23, 2010s 0.25, 2020-26H1 0.52) | Sharpe -0.01 | 424 (global DSR N) | inconclusive | Trend premia differ by class (bond/FX trends are slower, ags are seasonal). Carry only exists where curves are informative. | yes (V0 + 7 classes + 46 instruments) |
| TRENDSR V11 trend-only (H-TRENDSR-F1 context row) | 46 futures | 1d | Sharpe 0.57, HAC t 2.37, DSR 0.24 at N 424; +42 % in 2008 | n/a here (forward read registered) | 424 | inconclusive (post hoc of 13 variants) | Trend on diversified futures is the best-documented premium | yes |
| TRENDSR sleeves: carry-only, skew-only, vov-only | 46 futures | 1d | sleeves reported in the TRENDSR report (carry failed to replicate) | - | 424 | - | - | yes (3) |
| TRENDSR ETF engine E1 (H-TRENDSR-3c) | ETF set | 1d | Sharpe 0.36 (1.5x cost 0.29) | Sharpe 0.34 | 424 | inconclusive | ETF proxies cover the same classes as the futures | yes (E1 + 7 classes) |
| TRENDSR crypto engine X (H-TRENDSR-3a/3b) | Bybit perps L | 4h / 1d | 4h: Sharpe 0.08 (maker 0.11); 1d: -0.09 (maker 0.13) | 4h: 1.88; 1d: -0.98 | 424 | inconclusive | - | yes (taker versions) |
| XTA = WS16 spec A carried to TradFi (H-XTA-1, 1b, 2, 3, 4) | 40 ETFs (E1), 11 CFDs (F4), 23 crypto (C) | 1d / 4h | E1 Sharpe -0.16; F4 0.11; crypto C 0.74; per class (H-XTA-4) 7 cells IS -0.50..+0.17 | E1 -1.34; F4 -2.62; C 1.38; classes -2.19..+1.00 | 207 | E1 contradicts HO; classes fx contradict | Spec A was designed on crypto. Per class: metals, commodities and rates trend; equity indices mean-revert. | yes (pooled + 74 per asset) |
| WS16 spec A / spec B (CMP re-walk) | crypto perps L (23) | 1h/1d | spec A DSR: zoo_ew SR 0.94 ann vs SR0 0.37 (H-WS16-11, contradicts on SPA); PORT: spec A Sharpe 0.77 IS | spec A 1.35 HO (PORT row) | WS16 zoo (DSR in H-WS16-11); PORT N 1000 | FRAGILE-positive (paper sleeve) | Per-coin trend persistence differs: majors vs high-beta alts | yes (pooled A, B + 23 per symbol A) |
| VOLTF 4h EW grid (CMP exit-booked; H-VOLTF-9) | crypto L | 4h | 4h t 1.20 (5m..1h strongly negative) | 4h t 0.11 | 105 rules (840 / 3202 in DSR rows) | contradicts (bar-size family) | - | yes (4h EW) |
| TRB crypto trend book, allocators (H-TRB-2..4) | crypto pairs/perps | 1d / 4h | 4h ERC 0.64, HRP 0.64; 1d ERC 0.31, HRP 0.29; 4-sleeve portfolio 0.99 | 4h ERC 0.71, HRP 0.80; 1d ERC 1.00, HRP 1.08; portfolio 1.49 | TRB 8 rows | inconclusive | - | yes (HRP, ERC x 1d, 4h) |
| RVX: TRB EW 4h with vol-forecast scaling (H-RVX-3) | crypto perps | 4h | TRX 0.54, M0 0.46, W 0.47 | TRX 0.58, M0 0.87, W 0.90 | RVX grid | inconclusive | - | yes (trx, W, overlay W) |
| OPTX short vol S1/S2/S3, gated S1z, condor C5 (H-OPTX-1,2,3,5) | BTC, ETH (Deribit) | weekly | S1 BTC -0.07 / ETH +0.10; S2 BTC -0.58 / ETH -0.37; S3 -0.25 / -0.50 | S1 BTC -0.18 / ETH +0.76; S2 ETH +0.43 | 32 | inconclusive / S2 contradicts IS | ETH vol premium vs BTC (different holder base). The registered hedge is taker; with a maker hedge, S1 is +0.09 / +0.17 %/wk IS (hypothesis only). | yes (14 cells, flagged short_vol) |
| OPTX trend through options T4 / G4 vs perp P4 (H-OPTX-4) | BTC, ETH | 4h / 1d | T4 Sharpe 0.29..0.66 (ETH 4h t 1.73) | T4 0.98..2.11 | 32 | inconclusive | - | yes (12 cells) |
| VOLX selected 7d always-short straddle, daily hedge (H-VOLX-1 reference, H-VOLX-2) | ETH | 1d | the always-on 7d short with daily hedge was the only positive reference in both coins and segments; the H-VOLX-2 forecast-driven straddles: weekly Sharpe -1.20 | -3.82 (H-VOLX-2) | 24 | VOLX-2 contradicts | ETH implied vol is rich vs realised | yes (1 persisted variant) |
| CARRY-F funding carry with real spot hedge (H-CARRY-1..3) | crypto spot-perp | 8h | perfect hedge Sharpe 2.99 (H-CARRY-1); real-cost cells (H-CARRY-2) t -0.83 | flat / t -8.6 (H-CARRY-2) | 8 cells | inconclusive | - | yes (8 grid cells) |
| PORT external streams: carry, XS momentum, IX quality (H-PORT-1,3) | crypto | 1d | the mix's Sharpe was 0.88 (p 0.15) | mix 0.66 | 1000 | inconclusive | - | yes (3) |
| COTX positioning fade / follow books and the learned book (H-COTX-1..9) | 28 CFTC futures | 1d (h 3..21) | FADE-1.5-h21 Sharpe -0.24, FOLLOW-1.5-h21 0.01, FADE-1.5-h5 -0.45. Per instrument: 12/112 cells at raw p<0.05 (chance rate). Live cattle follow (t +2.1..+2.6), Brent fade (t -2.1), softs/livestock follow L at 3d (t 2.9) | per class HO t mostly < 0 | 250 | inconclusive / contradicts | Positioning effects are class-specific: commercial hedging pressure differs in ags, energy and financials | yes (29 pooled + 49 class streams from the 7 exported trade lists) |
| XSEQ US equity cross-sectional books (H-XSEQ-1, S1) | US equities | 1d (W/M rebalance) | a_vw 0.53, a_ew 0.47; S1 best DSR SR -0.83 ann vs SR0 1.11 | a_vw -1.49; score_W +0.60 (p 0.22) | XSEQ S1 (T 548) | inconclusive | - | yes (14 net books) |
| RELX R3a statistical-spread books (ssc) | crypto pairs | 1h | see relx_r3a report | - | RELX r3a grid | inconclusive / contradicts | - | yes (8) |
| XSEW crypto XS books: H0 low-vol, F2 TSMOM30, XSMOM30 (H-XSEW-1..22) | crypto L | 1d | net of funding: H0/F2/XSMOM Sharpe -1.17..-3.44 (fees dominate), XSEW-22 0.60 | negative | 3015 | contradicts | - | yes (3 CMP picks) |
| WKMMR R* weekend MM, F0 (H-WKMMR-1..11) | TradFi perps on Bybit | weekend | t -0.26..+1.99 | t -1.53..+1.86 | WKMMR grid | inconclusive | - | yes (weekly, 37 bookings: too short to be eligible before 2027) |
| FUNDX walk-forward macro/fundamental portfolio (H-FUNDX-P1/P2) | 79 assets | monthly | see fundx report + correction 12-21 | - | FUNDX | - | - | yes (ls, lo, iv net) |
| XVB Podhajsky Nasdaq ATR breakout, added by addendum c (c5755b1) at the coordinator's request (H-XVB-2, 4, 5, 11, 12) | NAS100 1m (NQ costs), QQQ 1h, SPX500 1m (ES costs) | intraday | NAS100 1m default +0.064 R/day, t 1.06, Sharpe 0.64, random-entry null p 0.30. No-stop EOD x0.5: QQQ 1h t 1.9, NAS100 1m t 1.8. ZAB noise-area: QQQ t 1.6, NAS100 t 1.9, SPX500 ~0 | 1m tiers have no HO (5m proxy ~60 days, split both ways). QQQ 1h no-stop t 1.1, ZAB +0.020 | 408 | inconclusive; best DSR <= 0.36, PBO 0.44 | Intraday opening-range momentum is specific to index futures (Nasdaq more than S&P) and loses on crypto | yes (7 streams in `streams_xvb.parquet`; the Q1 default is excluded as a 1h resolution artefact) |
| XBWB broken-wing butterfly (H-XBWB-*) | BTC (real Deribit prints), SPX (model surface) | daily | BTC net -6.4 bp/day (t -17), negative every year | BTC -4.1 bp (t -3.9) | - | contradicts | - | no: negative net, cannot be a 3a candidate |

## 3. Strategies with a P&L in the parent study but NOT in this universe (and why)

| study | why not in U this round |
|---|---|
| DCX / DCXT intraday Kalman / CUSUM books (`data/research/dcx*/runs/*.daily.bin`) | Each is a parameter grid: books x instruments x 5 bar sizes, without a pre-selected spec. Most IS rows contradict (DCXT 15 of 22). Putting hundreds of grid cells in U would make the walk-forward a parameter search. A later block (BOOKX-b) can add one registered spec per instrument. |
| ALTWK S1..S4 alt weekend books | IS contradicts in all four (Sharpe -0.04..-2.27). The persisted trade file has signal times but no exit times, so a causal daily MTM cannot be built without a re-run. |
| INTX weekend continuation (forward lead), WKD, SRZ, FPT, SHMM / SHMM-B, JUMPX, HFFX, MODX, ACFR, NNX / NNE, IX, MACROSP, XG, RGM, TVTP | The verdicts are about forecasts (IC, DM, calibration, hold probabilities, vol forecasts). None persisted a daily net P&L book. Where a trading leg exists (SHMM-S1, MODX s4 fade / follow, HFFX P1/P2), its IS net t is < 1 or negative. |
| WKMM / WKMMX / WKMMF / WKMMQ / WKMMT weekend MM variants | Superseded by WKMMR R* (in U). Weekly replay files have no common daily book. |
| TRX rule zoo, TR, TF retest | TRB and RVX are built on TRX (in U), so adding the TRX cells would duplicate them. |
| Benchmarks: TRENDSR B1 long-only / B2 60-40, XSEQ baseline, XSEW bench_ew, FUNDX ew, TRB basket | Not strategies |
| Live / forward sleeves (spec A paper, TSMOM120 4h lead) | Forward data is weeks long. The backtest stream of the same rule is in U where it exists. |

## 4. Stream universe U (323 streams, plus 7 XVB streams of addendum c in `data/research/bookx/streams_xvb.parquet` / `manifest_xvb.json`), by family

Columns: sid (stream id), scope (pooled / class / asset), asset, bar size, booking calendar, span, number of non-zero bookings, flags.

Calendar handling, as declared in `streams.py`: one calendar-day grid. P&L is booked on the producer's date. Days inside the span without a booking are 0. A stream is NaN, and so not investable, outside its span. Weekly OPTX P&L is booked at the end Friday, WKMMR on the Sunday, FUNDX at month end, and COTX class trades at entry + h business days. Trades whose exit falls after 2026-12-22 are dropped.

### CARRY (8 streams; parent: CARRY-F (H-CARRY-*); parent trials: 8)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `CARRY|grid1_P_AR1_half` | pooled | crypto spot-perp | 8h | crypto | 2020-03-25 .. 2026-12-07 | 466 |  |
| `CARRY|grid1_P_AR1_zero` | pooled | crypto spot-perp | 8h | crypto | 2020-03-25 .. 2026-12-07 | 752 |  |
| `CARRY|grid1_P_HAR_half` | pooled | crypto spot-perp | 8h | crypto | 2020-03-25 .. 2026-12-07 | 444 |  |
| `CARRY|grid1_P_HAR_zero` | pooled | crypto spot-perp | 8h | crypto | 2020-03-25 .. 2026-12-07 | 827 |  |
| `CARRY|grid1_T24_med` | pooled | crypto spot-perp | 8h | crypto | 2020-03-25 .. 2026-12-07 | 1869 |  |
| `CARRY|grid1_T24_zero` | pooled | crypto spot-perp | 8h | crypto | 2020-03-25 .. 2026-12-07 | 1928 |  |
| `CARRY|grid1_T72_med` | pooled | crypto spot-perp | 8h | crypto | 2020-03-25 .. 2026-12-07 | 1731 |  |
| `CARRY|grid1_T72_zero` | pooled | crypto spot-perp | 8h | crypto | 2020-03-25 .. 2026-12-07 | 1903 |  |

Source (8 files): `data/research/carry/streams/grid1_P_AR1_half.parquet`, `data/research/carry/streams/grid1_P_AR1_zero.parquet`, `data/research/carry/streams/grid1_P_HAR_half.parquet`, `data/research/carry/streams/grid1_P_HAR_zero.parquet`, `data/research/carry/streams/grid1_T24_med.parquet`, `data/research/carry/streams/grid1_T24_zero.parquet` ...

### COTX (78 streams; parent: COTX (H-COTX-1..9); parent trials: 250)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `COTX|CHANGE-fade-h5|cls|energy` | class | energy | 1d | tradfi | 2007-06-25 .. 2026-12-08 | 324 |  |
| `COTX|CHANGE-fade-h5|cls|equity` | class | equity | 1d | tradfi | 2007-06-25 .. 2026-12-14 | 282 |  |
| `COTX|CHANGE-fade-h5|cls|fx` | class | fx | 1d | tradfi | 2007-06-25 .. 2026-12-08 | 433 |  |
| `COTX|CHANGE-fade-h5|cls|grains` | class | grains | 1d | tradfi | 2007-09-03 .. 2026-11-16 | 313 |  |
| `COTX|CHANGE-fade-h5|cls|metals` | class | metals | 1d | tradfi | 2007-06-25 .. 2026-10-19 | 366 |  |
| `COTX|CHANGE-fade-h5|cls|rates` | class | rates | 1d | tradfi | 2007-06-25 .. 2026-11-30 | 371 |  |
| `COTX|CHANGE-fade-h5|cls|softs_livestock` | class | softs_livestock | 1d | tradfi | 2007-07-09 .. 2026-12-21 | 325 |  |
| `COTX|FADE-1.5-h21|cls|energy` | class | energy | 1d | tradfi | 2007-07-17 .. 2026-12-22 | 506 |  |
| `COTX|FADE-1.5-h21|cls|equity` | class | equity | 1d | tradfi | 2007-07-24 .. 2026-12-16 | 466 |  |
| `COTX|FADE-1.5-h21|cls|fx` | class | fx | 1d | tradfi | 2007-07-10 .. 2026-12-22 | 665 |  |
| `COTX|FADE-1.5-h21|cls|grains` | class | grains | 1d | tradfi | 2007-07-10 .. 2026-11-18 | 494 |  |
| `COTX|FADE-1.5-h21|cls|metals` | class | metals | 1d | tradfi | 2007-07-27 .. 2026-12-22 | 515 |  |
| `COTX|FADE-1.5-h21|cls|rates` | class | rates | 1d | tradfi | 2007-07-10 .. 2026-12-22 | 760 |  |
| `COTX|FADE-1.5-h21|cls|softs_livestock` | class | softs_livestock | 1d | tradfi | 2007-08-08 .. 2026-12-22 | 555 |  |
| `COTX|FADE-1.5-h5|cls|energy` | class | energy | 1d | tradfi | 2007-06-25 .. 2026-12-21 | 510 |  |
| `COTX|FADE-1.5-h5|cls|equity` | class | equity | 1d | tradfi | 2007-07-02 .. 2026-12-21 | 468 |  |
| `COTX|FADE-1.5-h5|cls|fx` | class | fx | 1d | tradfi | 2007-06-18 .. 2026-12-21 | 668 |  |
| `COTX|FADE-1.5-h5|cls|grains` | class | grains | 1d | tradfi | 2007-06-18 .. 2026-10-27 | 494 |  |
| `COTX|FADE-1.5-h5|cls|metals` | class | metals | 1d | tradfi | 2007-07-05 .. 2026-12-21 | 519 |  |
| `COTX|FADE-1.5-h5|cls|rates` | class | rates | 1d | tradfi | 2007-06-18 .. 2026-12-21 | 764 |  |
| `COTX|FADE-1.5-h5|cls|softs_livestock` | class | softs_livestock | 1d | tradfi | 2007-07-17 .. 2026-12-21 | 559 |  |
| `COTX|FOLLOW-1.5-h21|cls|energy` | class | energy | 1d | tradfi | 2007-07-17 .. 2026-12-22 | 506 |  |
| `COTX|FOLLOW-1.5-h21|cls|equity` | class | equity | 1d | tradfi | 2007-07-24 .. 2026-12-16 | 466 |  |
| `COTX|FOLLOW-1.5-h21|cls|fx` | class | fx | 1d | tradfi | 2007-07-10 .. 2026-12-22 | 665 |  |
| `COTX|FOLLOW-1.5-h21|cls|grains` | class | grains | 1d | tradfi | 2007-07-10 .. 2026-11-18 | 494 |  |
| `COTX|FOLLOW-1.5-h21|cls|metals` | class | metals | 1d | tradfi | 2007-07-27 .. 2026-12-22 | 515 |  |
| `COTX|FOLLOW-1.5-h21|cls|rates` | class | rates | 1d | tradfi | 2007-07-10 .. 2026-12-22 | 760 |  |
| `COTX|FOLLOW-1.5-h21|cls|softs_livestock` | class | softs_livestock | 1d | tradfi | 2007-08-08 .. 2026-12-22 | 555 |  |
| `COTX|FOLLOW-1.5-h5|cls|energy` | class | energy | 1d | tradfi | 2007-06-25 .. 2026-12-21 | 510 |  |
| `COTX|FOLLOW-1.5-h5|cls|equity` | class | equity | 1d | tradfi | 2007-07-02 .. 2026-12-21 | 468 |  |
| `COTX|FOLLOW-1.5-h5|cls|fx` | class | fx | 1d | tradfi | 2007-06-18 .. 2026-12-21 | 668 |  |
| `COTX|FOLLOW-1.5-h5|cls|grains` | class | grains | 1d | tradfi | 2007-06-18 .. 2026-10-27 | 494 |  |
| `COTX|FOLLOW-1.5-h5|cls|metals` | class | metals | 1d | tradfi | 2007-07-05 .. 2026-12-21 | 519 |  |
| `COTX|FOLLOW-1.5-h5|cls|rates` | class | rates | 1d | tradfi | 2007-06-18 .. 2026-12-21 | 764 |  |
| `COTX|FOLLOW-1.5-h5|cls|softs_livestock` | class | softs_livestock | 1d | tradfi | 2007-07-17 .. 2026-12-21 | 559 |  |
| `COTX|LEARNED-h21|cls|energy` | class | energy | 1d | tradfi | 2010-02-03 .. 2026-12-22 | 434 |  |
| `COTX|LEARNED-h21|cls|equity` | class | equity | 1d | tradfi | 2009-02-04 .. 2026-12-16 | 431 |  |
| `COTX|LEARNED-h21|cls|fx` | class | fx | 1d | tradfi | 2009-02-04 .. 2026-12-22 | 588 |  |
| `COTX|LEARNED-h21|cls|grains` | class | grains | 1d | tradfi | 2009-02-04 .. 2026-11-18 | 459 |  |
| `COTX|LEARNED-h21|cls|metals` | class | metals | 1d | tradfi | 2009-02-04 .. 2026-12-22 | 473 |  |
| `COTX|LEARNED-h21|cls|rates` | class | rates | 1d | tradfi | 2009-02-04 .. 2026-12-22 | 686 |  |
| `COTX|LEARNED-h21|cls|softs_livestock` | class | softs_livestock | 1d | tradfi | 2009-03-25 .. 2026-12-22 | 515 |  |
| `COTX|LEARNED-h5|cls|energy` | class | energy | 1d | tradfi | 2010-01-12 .. 2026-12-21 | 438 |  |
| `COTX|LEARNED-h5|cls|equity` | class | equity | 1d | tradfi | 2009-01-13 .. 2026-12-21 | 433 |  |
| `COTX|LEARNED-h5|cls|fx` | class | fx | 1d | tradfi | 2009-01-13 .. 2026-12-21 | 591 |  |
| `COTX|LEARNED-h5|cls|grains` | class | grains | 1d | tradfi | 2009-01-13 .. 2026-10-27 | 459 |  |
| `COTX|LEARNED-h5|cls|metals` | class | metals | 1d | tradfi | 2009-01-13 .. 2026-12-21 | 477 |  |
| `COTX|LEARNED-h5|cls|rates` | class | rates | 1d | tradfi | 2009-01-13 .. 2026-12-21 | 690 |  |
| `COTX|LEARNED-h5|cls|softs_livestock` | class | softs_livestock | 1d | tradfi | 2009-03-03 .. 2026-12-21 | 519 |  |
| `COTX|CHANGE-fade-h10|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-19 .. 2026-12-22 | 4752 |  |
| `COTX|CHANGE-fade-h3|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-19 .. 2026-12-22 | 2778 |  |
| `COTX|CHANGE-fade-h5|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-19 .. 2026-12-22 | 4444 |  |
| `COTX|FADE-1.0-h10|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4784 |  |
| `COTX|FADE-1.0-h21|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4817 |  |
| `COTX|FADE-1.0-h3|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 2988 |  |
| `COTX|FADE-1.0-h5|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4734 |  |
| `COTX|FADE-1.5-h10|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4775 |  |
| `COTX|FADE-1.5-h21|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4817 |  |
| `COTX|FADE-1.5-h3|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 2959 |  |
| `COTX|FADE-1.5-h5|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4703 |  |
| `COTX|FADE-2.0-h10|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4544 |  |
| `COTX|FADE-2.0-h21|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4746 |  |
| `COTX|FADE-2.0-h3|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 2710 |  |
| `COTX|FADE-2.0-h5|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4324 |  |
| `COTX|FOLLOW-1.0-h10|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4784 |  |
| `COTX|FOLLOW-1.0-h21|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4817 |  |
| `COTX|FOLLOW-1.0-h3|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 2988 |  |
| `COTX|FOLLOW-1.0-h5|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4734 |  |
| `COTX|FOLLOW-1.5-h10|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4775 |  |
| `COTX|FOLLOW-1.5-h21|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4817 |  |
| `COTX|FOLLOW-1.5-h3|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 2959 |  |
| `COTX|FOLLOW-1.5-h5|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4703 |  |
| `COTX|FOLLOW-2.0-h10|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4544 |  |
| `COTX|FOLLOW-2.0-h21|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4746 |  |
| `COTX|FOLLOW-2.0-h3|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 2710 |  |
| `COTX|FOLLOW-2.0-h5|pooled` | pooled | CFTC futures | 1d | tradfi | 2007-06-12 .. 2026-12-22 | 4324 |  |
| `COTX|LEARNED-h21|pooled` | pooled | CFTC futures | 1d | tradfi | 2009-01-07 .. 2026-12-22 | 4419 |  |
| `COTX|LEARNED-h5|pooled` | pooled | CFTC futures | 1d | tradfi | 2009-01-07 .. 2026-12-22 | 4309 |  |

Source (8 files): `data/research/cotx/books_daily.parquet`, `research/reports/cotx_2026-12-22/trades_CHANGE-fade-h5.csv`, `research/reports/cotx_2026-12-22/trades_FADE-1.5-h21.csv`, `research/reports/cotx_2026-12-22/trades_FADE-1.5-h5.csv`, `research/reports/cotx_2026-12-22/trades_FOLLOW-1.5-h21.csv`, `research/reports/cotx_2026-12-22/trades_FOLLOW-1.5-h5.csv` ...

### FUNDX (3 streams; parent: FUNDX portfolio WF (H-FUNDX-*); parent trials: FUNDX)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `FUNDX|iv_net` | pooled | 132 assets | 1M | monthly | 2001-01-31 .. 2026-11-30 | 311 |  |
| `FUNDX|lo_net` | pooled | 132 assets | 1M | monthly | 2001-01-31 .. 2026-11-30 | 311 |  |
| `FUNDX|ls_net` | pooled | 132 assets | 1M | monthly | 2001-01-31 .. 2026-11-30 | 311 |  |

Source (1 files): `data/research/fundx/portfolio_wf.parquet`

### OPTX-SHORTVOL (14 streams; parent: OPTX (H-OPTX-1..5); parent trials: 32)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `OPTX|C5_BTC_1d` | asset | BTC | 1d | weekly | 2020-08-28 .. 2026-12-18 | 284 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|C5_BTC_4h` | asset | BTC | 4h | weekly | 2020-02-21 .. 2026-12-18 | 335 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|C5_ETH_1d` | asset | ETH | 1d | weekly | 2020-08-28 .. 2026-12-18 | 284 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|C5_ETH_4h` | asset | ETH | 4h | weekly | 2020-02-21 .. 2026-12-18 | 336 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|S1_BTC` | asset | BTC | 1w | weekly | 2020-01-10 .. 2026-12-18 | 363 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|S1_ETH` | asset | ETH | 1w | weekly | 2020-01-10 .. 2026-12-18 | 363 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|S1z_BTC_1d` | asset | BTC | 1d | weekly | 2020-01-10 .. 2026-12-18 | 105 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|S1z_BTC_4h` | asset | BTC | 4h | weekly | 2020-01-10 .. 2026-12-18 | 126 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|S1z_ETH_1d` | asset | ETH | 1d | weekly | 2020-01-10 .. 2026-12-18 | 93 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|S1z_ETH_4h` | asset | ETH | 4h | weekly | 2020-01-10 .. 2026-12-18 | 131 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|S2_BTC` | asset | BTC | 1w | weekly | 2020-01-10 .. 2026-12-18 | 226 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|S2_ETH` | asset | ETH | 1w | weekly | 2020-01-10 .. 2026-12-18 | 223 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|S3_BTC` | asset | BTC | 1w | weekly | 2020-01-10 .. 2026-12-18 | 363 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |
| `OPTX|S3_ETH` | asset | ETH | 1w | weekly | 2020-01-10 .. 2026-12-18 | 363 | short_vol; taker_hedge_registered; maker_hedge_is_hypothesis |

Source (1 files): `data/research/optx/weekly.parquet`

### OPTX-TREND (12 streams; parent: OPTX (H-OPTX-1..5); parent trials: 32)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `OPTX|G4_BTC_1d` | asset | BTC | 1d | weekly | 2020-08-28 .. 2026-12-18 | 199 |  |
| `OPTX|G4_BTC_4h` | asset | BTC | 4h | weekly | 2020-02-21 .. 2026-12-18 | 295 |  |
| `OPTX|G4_ETH_1d` | asset | ETH | 1d | weekly | 2020-08-28 .. 2026-12-18 | 207 |  |
| `OPTX|G4_ETH_4h` | asset | ETH | 4h | weekly | 2020-02-21 .. 2026-12-18 | 299 |  |
| `OPTX|P4_BTC_1d` | asset | BTC | 1d | weekly | 2020-01-10 .. 2026-12-18 | 331 |  |
| `OPTX|P4_BTC_4h` | asset | BTC | 4h | weekly | 2020-01-10 .. 2026-12-18 | 358 |  |
| `OPTX|P4_ETH_1d` | asset | ETH | 1d | weekly | 2020-01-10 .. 2026-12-18 | 324 |  |
| `OPTX|P4_ETH_4h` | asset | ETH | 4h | weekly | 2020-01-10 .. 2026-12-18 | 358 |  |
| `OPTX|T4_BTC_1d` | asset | BTC | 1d | weekly | 2020-08-28 .. 2026-12-18 | 330 |  |
| `OPTX|T4_BTC_4h` | asset | BTC | 4h | weekly | 2020-02-21 .. 2026-12-18 | 357 |  |
| `OPTX|T4_ETH_1d` | asset | ETH | 1d | weekly | 2020-08-28 .. 2026-12-18 | 323 |  |
| `OPTX|T4_ETH_4h` | asset | ETH | 4h | weekly | 2020-02-21 .. 2026-12-18 | 357 |  |

Source (1 files): `data/research/optx/weekly.parquet`

### PORT-EXT (3 streams; parent: PORT (H-PORT-1,3); parent trials: 1000)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `PORT|ext_carry` | pooled | crypto | 1d | crypto | 2020-04-20 .. 2026-11-29 | 2402 |  |
| `PORT|ext_ix_quality` | pooled | crypto | 1d | crypto | 2024-01-01 .. 2026-12-04 | 1069 |  |
| `PORT|ext_xs_mom` | pooled | crypto | 1d | crypto | 2020-04-08 .. 2026-12-03 | 2056 |  |

Source (3 files): `data/research/port/ext_carry.parquet`, `data/research/port/ext_ix_quality.parquet`, `data/research/port/ext_xs_mom.parquet`

### RELX (8 streams; parent: RELX R3a (H-RELX-*); parent trials: RELX r3a)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `RELX|ssc|m1.25_0.5` | pooled | crypto pairs | 1h | crypto | 2021-07-27 .. 2026-12-18 | 1969 |  |
| `RELX|ssc|m1.25_0.75` | pooled | crypto pairs | 1h | crypto | 2021-07-27 .. 2026-12-18 | 1969 |  |
| `RELX|ssc|m1.5_0.5` | pooled | crypto pairs | 1h | crypto | 2021-07-27 .. 2026-12-18 | 1954 |  |
| `RELX|ssc|m1.5_0.75` | pooled | crypto pairs | 1h | crypto | 2021-07-27 .. 2026-12-18 | 1954 |  |
| `RELX|ssc|s1.25_0.5` | pooled | crypto pairs | 1h | crypto | 2021-07-27 .. 2026-12-18 | 1971 |  |
| `RELX|ssc|s1.25_0.75` | pooled | crypto pairs | 1h | crypto | 2021-07-27 .. 2026-12-18 | 1971 |  |
| `RELX|ssc|s1.5_0.5` | pooled | crypto pairs | 1h | crypto | 2021-07-27 .. 2026-12-18 | 1970 |  |
| `RELX|ssc|s1.5_0.75` | pooled | crypto pairs | 1h | crypto | 2021-07-27 .. 2026-12-18 | 1970 |  |

Source (1 files): `data/research/relx_r3a/ssc_daily.parquet`

### RVX (3 streams; parent: RVX (H-RVX-3); parent trials: RVX)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `RVX|book_W` | pooled | crypto perps | 4h | crypto | 2021-01-01 .. 2026-12-18 | 1722 |  |
| `RVX|book_trx` | pooled | crypto perps | 4h | crypto | 2021-01-01 .. 2026-12-18 | 1722 |  |
| `RVX|overlay_W` | pooled | crypto perps | 4h | crypto | 2021-01-01 .. 2026-12-18 | 1722 |  |

Source (1 files): `data/research/rvx/h3_books.npz`

### TRB (4 streams; parent: TRB (H-TRB-2..4); parent trials: TRB 8 rows)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `TRB|erc|1d` | pooled | crypto pairs/perps | 1d | crypto | 2021-01-01 .. 2026-12-17 | 2176 |  |
| `TRB|erc|4h` | pooled | crypto pairs/perps | 4h | crypto | 2021-01-01 .. 2026-12-18 | 2178 |  |
| `TRB|hrp|1d` | pooled | crypto pairs/perps | 1d | crypto | 2021-01-01 .. 2026-12-17 | 2176 |  |
| `TRB|hrp|4h` | pooled | crypto pairs/perps | 4h | crypto | 2021-01-01 .. 2026-12-18 | 2178 |  |

Source (2 files): `data/research/trb/books_1d.npz`, `data/research/trb/books_4h.npz`

### TRENDSR-CRYPTO (2 streams; parent: TRENDSR (H-TRENDSR-1..4, F1); parent trials: 424)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `TRENDSR|CRYPTO|X_1d_taker` | pooled | crypto perps L | 1d | tradfi | 2022-11-27 .. 2026-12-17 | 1482 |  |
| `TRENDSR|CRYPTO|X_4h_taker` | pooled | crypto perps L | 4h | tradfi | 2021-02-26 .. 2026-12-18 | 2122 |  |

Source (2 files): `data/research/trendsr/daily_X_1d_taker.parquet`, `data/research/trendsr/daily_X_4h_taker.parquet`

### TRENDSR-ETF (8 streams; parent: TRENDSR (H-TRENDSR-1..4, F1); parent trials: 424)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `TRENDSR|ETF|cls|commod` | class | commod | 1d | tradfi | 2000-05-30 .. 2026-12-21 | 3972 |  |
| `TRENDSR|ETF|cls|energy` | class | energy | 1d | tradfi | 2000-05-30 .. 2026-12-21 | 3928 |  |
| `TRENDSR|ETF|cls|eq_index` | class | eq_index | 1d | tradfi | 2000-05-30 .. 2026-12-21 | 6681 |  |
| `TRENDSR|ETF|cls|eq_sector` | class | eq_sector | 1d | tradfi | 2000-05-30 .. 2026-12-21 | 5762 |  |
| `TRENDSR|ETF|cls|fx` | class | fx | 1d | tradfi | 2000-05-30 .. 2026-12-21 | 4009 |  |
| `TRENDSR|ETF|cls|metals` | class | metals | 1d | tradfi | 2000-05-30 .. 2026-12-21 | 4277 |  |
| `TRENDSR|ETF|cls|rates` | class | rates | 1d | tradfi | 2000-05-30 .. 2026-12-21 | 4859 |  |
| `TRENDSR|ETF|E1` | pooled | ETF set | 1d | tradfi | 2000-05-30 .. 2026-12-21 | 6681 |  |

Source (1 files): `data/research/trendsr/daily_etf.parquet`

### TRENDSR-FUT (55 streams; parent: TRENDSR (H-TRENDSR-1..4, F1); parent trials: 424)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `TRENDSR|FUT|inst|6A` | asset | 6A | 1d | tradfi | 2006-02-10 .. 2026-12-22 | 5225 |  |
| `TRENDSR|FUT|inst|6B` | asset | 6B | 1d | tradfi | 2006-01-25 .. 2026-12-22 | 5245 |  |
| `TRENDSR|FUT|inst|6C` | asset | 6C | 1d | tradfi | 2005-08-24 .. 2026-12-22 | 5308 |  |
| `TRENDSR|FUT|inst|6E` | asset | 6E | 1d | tradfi | 2005-09-22 .. 2026-12-22 | 5316 |  |
| `TRENDSR|FUT|inst|6J` | asset | 6J | 1d | tradfi | 2006-01-13 .. 2026-12-22 | 5229 |  |
| `TRENDSR|FUT|inst|6M` | asset | 6M | 1d | tradfi | 2006-07-17 .. 2026-12-22 | 5059 |  |
| `TRENDSR|FUT|inst|6N` | asset | 6N | 1d | tradfi | 2006-02-28 .. 2026-12-22 | 5220 |  |
| `TRENDSR|FUT|inst|6S` | asset | 6S | 1d | tradfi | 2006-02-03 .. 2026-12-22 | 5226 |  |
| `TRENDSR|FUT|inst|BRN` | asset | BRN | 1d | tradfi | 2012-10-19 .. 2026-12-22 | 3507 |  |
| `TRENDSR|FUT|inst|BTC` | asset | BTC | 1d | tradfi | 2023-01-20 .. 2026-12-22 | 957 |  |
| `TRENDSR|FUT|inst|CL` | asset | CL | 1d | tradfi | 2005-10-11 .. 2026-12-22 | 5286 |  |
| `TRENDSR|FUT|inst|DX` | asset | DX | 1d | tradfi | 2005-01-04 .. 2026-12-22 | 5495 |  |
| `TRENDSR|FUT|inst|ES` | asset | ES | 1d | tradfi | 2005-09-27 .. 2026-12-22 | 5289 |  |
| `TRENDSR|FUT|inst|ETH` | asset | ETH | 1d | tradfi | 2026-03-10 .. 2026-12-22 | 199 |  |
| `TRENDSR|FUT|inst|FDAX9` | asset | FDAX9 | 1d | tradfi | 2005-01-17 .. 2026-12-22 | 5538 |  |
| `TRENDSR|FUT|inst|FESX9` | asset | FESX9 | 1d | tradfi | 2012-05-08 .. 2026-12-22 | 3667 |  |
| `TRENDSR|FUT|inst|GC` | asset | GC | 1d | tradfi | 2005-10-21 .. 2026-12-22 | 5254 |  |
| `TRENDSR|FUT|inst|GF` | asset | GF | 1d | tradfi | 2006-05-31 .. 2026-12-22 | 5102 |  |
| `TRENDSR|FUT|inst|HE` | asset | HE | 1d | tradfi | 2006-01-27 .. 2026-12-22 | 5220 |  |
| `TRENDSR|FUT|inst|HG` | asset | HG | 1d | tradfi | 2005-10-19 .. 2026-12-22 | 5282 |  |
| `TRENDSR|FUT|inst|HO` | asset | HO | 1d | tradfi | 2005-10-19 .. 2026-12-22 | 5304 |  |
| `TRENDSR|FUT|inst|HSI` | asset | HSI | 1d | tradfi | 2005-03-11 .. 2026-12-22 | 5334 |  |
| `TRENDSR|FUT|inst|KC` | asset | KC | 1d | tradfi | 2005-03-02 .. 2026-12-22 | 5449 |  |
| `TRENDSR|FUT|inst|LE` | asset | LE | 1d | tradfi | 2006-05-03 .. 2026-12-22 | 5127 |  |
| `TRENDSR|FUT|inst|LFT9` | asset | LFT9 | 1d | tradfi | 2005-01-26 .. 2026-12-22 | 5523 |  |
| `TRENDSR|FUT|inst|NG` | asset | NG | 1d | tradfi | 2005-10-17 .. 2026-12-22 | 5275 |  |
| `TRENDSR|FUT|inst|NIY` | asset | NIY | 1d | tradfi | 2009-03-18 .. 2026-12-22 | 4405 |  |
| `TRENDSR|FUT|inst|NQ` | asset | NQ | 1d | tradfi | 2005-09-27 .. 2026-12-22 | 5312 |  |
| `TRENDSR|FUT|inst|PA` | asset | PA | 1d | tradfi | 2005-02-23 .. 2026-12-22 | 4977 |  |
| `TRENDSR|FUT|inst|PL` | asset | PL | 1d | tradfi | 2005-08-19 .. 2026-12-22 | 4736 |  |
| `TRENDSR|FUT|inst|RB` | asset | RB | 1d | tradfi | 2005-12-20 .. 2026-12-22 | 5234 |  |
| `TRENDSR|FUT|inst|RTY` | asset | RTY | 1d | tradfi | 2022-08-09 .. 2026-12-22 | 1099 |  |
| `TRENDSR|FUT|inst|SB` | asset | SB | 1d | tradfi | 2005-04-26 .. 2026-12-22 | 5391 |  |
| `TRENDSR|FUT|inst|SI` | asset | SI | 1d | tradfi | 2005-10-20 .. 2026-12-22 | 5271 |  |
| `TRENDSR|FUT|inst|SXF` | asset | SXF | 1d | tradfi | 2005-02-02 .. 2026-12-22 | 5483 |  |
| `TRENDSR|FUT|inst|UB` | asset | UB | 1d | tradfi | 2015-02-12 .. 2026-12-22 | 2953 |  |
| `TRENDSR|FUT|inst|YAP4` | asset | YAP4 | 1d | tradfi | 2005-01-20 .. 2026-12-22 | 5523 |  |
| `TRENDSR|FUT|inst|ZB` | asset | ZB | 1d | tradfi | 2005-10-25 .. 2026-12-22 | 5267 |  |
| `TRENDSR|FUT|inst|ZC` | asset | ZC | 1d | tradfi | 2005-10-06 .. 2026-12-22 | 5286 |  |
| `TRENDSR|FUT|inst|ZF` | asset | ZF | 1d | tradfi | 2005-10-24 .. 2026-12-22 | 5272 |  |
| `TRENDSR|FUT|inst|ZL` | asset | ZL | 1d | tradfi | 2005-08-11 .. 2026-12-22 | 5315 |  |
| `TRENDSR|FUT|inst|ZM` | asset | ZM | 1d | tradfi | 2005-10-05 .. 2026-12-22 | 5291 |  |
| `TRENDSR|FUT|inst|ZN` | asset | ZN | 1d | tradfi | 2005-10-24 .. 2026-12-22 | 5255 |  |
| `TRENDSR|FUT|inst|ZS` | asset | ZS | 1d | tradfi | 2005-10-20 .. 2026-12-22 | 5287 |  |
| `TRENDSR|FUT|inst|ZT` | asset | ZT | 1d | tradfi | 2005-08-08 .. 2026-12-22 | 5217 |  |
| `TRENDSR|FUT|inst|ZW` | asset | ZW | 1d | tradfi | 2005-09-22 .. 2026-12-22 | 5283 |  |
| `TRENDSR|FUT|cls|Ags` | class | Ags | 1d | tradfi | 2005-01-04 .. 2026-12-22 | 5492 |  |
| `TRENDSR|FUT|cls|Bond` | class | Bond | 1d | tradfi | 2005-01-04 .. 2026-12-22 | 5375 |  |
| `TRENDSR|FUT|cls|Crypto` | class | Crypto | 1d | tradfi | 2005-01-04 .. 2026-12-22 | 958 |  |
| `TRENDSR|FUT|cls|Equity` | class | Equity | 1d | tradfi | 2005-01-04 .. 2026-12-22 | 5666 |  |
| `TRENDSR|FUT|cls|FX` | class | FX | 1d | tradfi | 2005-01-04 .. 2026-12-22 | 5539 |  |
| `TRENDSR|FUT|cls|Metals` | class | Metals | 1d | tradfi | 2005-01-04 .. 2026-12-22 | 5495 |  |
| `TRENDSR|FUT|cls|OilGas` | class | OilGas | 1d | tradfi | 2005-01-04 .. 2026-12-22 | 5335 |  |
| `TRENDSR|FUT|V0` | pooled | 46 futures | 1d | tradfi | 2005-01-04 .. 2026-12-22 | 5676 |  |
| `TRENDSR|FUT|V11_trendonly` | pooled | 46 futures | 1d | tradfi | 2005-01-04 .. 2026-12-22 | 5676 |  |

Source (3 files): `data/research/trendsr/daily_futures.parquet`, `data/research/trendsr/inst_net_V0.parquet`, `data/research/trendsr/nav_V0.parquet`

### TRENDSR-SLEEVE (3 streams; parent: TRENDSR (H-TRENDSR-1..4, F1); parent trials: 424)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `TRENDSR|SLEEVE|D_carryonly` | pooled | 46 futures | 1d | tradfi | 2005-02-23 .. 2026-12-22 | 5503 |  |
| `TRENDSR|SLEEVE|D_skewonly` | pooled | 46 futures | 1d | tradfi | 2005-01-04 .. 2026-12-22 | 5677 |  |
| `TRENDSR|SLEEVE|D_vovonly` | pooled | 46 futures | 1d | tradfi | 2005-01-04 .. 2026-12-22 | 5676 |  |

Source (1 files): `data/research/trendsr/daily_sleeves.parquet`

### VOLTF (1 streams; parent: VOLTF (CMP exit-booked); parent trials: 105)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `VOLTF|ew4h|pooled` | pooled | crypto perps L | 4h | crypto | 2023-01-01 .. 2026-12-12 | 1440 |  |

Source (2 files): `data/research/compare_cache/voltf_grid_L_4h_exit.bin`, `data/research/compare_cache/voltf_grid_L_4h_exit.json`

### VOLX (1 streams; parent: VOLX (H-VOLX-*); parent trials: 24)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `VOLX|ETH_7d_24h_c6` | asset | ETH | 1d | crypto | 2022-07-02 .. 2026-11-13 | 966 | short_vol; daily_hedge |

Source (1 files): `data/research/volx/stream.parquet`

### WKMMR (1 streams; parent: WKMMR R* (CMP); parent trials: WKMMR grid)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `WKMMR|R*_F0|pooled` | pooled | TradFi perps on Bybit | weekend | weekly | 2026-03-29 .. 2026-12-12 | 37 |  |

Source (1 files): `data/research/wkmmr/rep.parquet`

### WS16-SPEC (25 streams; parent: WS16 spec A/B (H-WS16-*, CMP re-walk); parent trials: WS16 zoo; DSR in H-WS16-11)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `WS16|spec_a|AAVEUSDT` | asset | AAVEUSDT | 1h/1d | crypto | 2021-06-12 .. 2026-12-12 | 1395 |  |
| `WS16|spec_a|ADAUSDT` | asset | ADAUSDT | 1h/1d | crypto | 2021-04-15 .. 2026-12-12 | 1436 |  |
| `WS16|spec_a|ATOMUSDT` | asset | ATOMUSDT | 1h/1d | crypto | 2021-11-11 .. 2026-12-12 | 1339 |  |
| `WS16|spec_a|AVAXUSDT` | asset | AVAXUSDT | 1h/1d | crypto | 2021-10-13 .. 2026-12-12 | 1353 |  |
| `WS16|spec_a|BCHUSDT` | asset | BCHUSDT | 1h/1d | crypto | 2021-01-24 .. 2026-12-03 | 1346 |  |
| `WS16|spec_a|BNBUSDT` | asset | BNBUSDT | 1h/1d | crypto | 2021-07-31 .. 2026-12-12 | 1243 |  |
| `WS16|spec_a|BTCUSDT` | asset | BTCUSDT | 1h/1d | crypto | 2020-04-24 .. 2026-12-12 | 1804 |  |
| `WS16|spec_a|DOGEUSDT` | asset | DOGEUSDT | 1h/1d | crypto | 2021-07-08 .. 2026-12-12 | 1102 |  |
| `WS16|spec_a|DOTUSDT` | asset | DOTUSDT | 1h/1d | crypto | 2021-04-20 .. 2026-12-12 | 1273 |  |
| `WS16|spec_a|ENAUSDT` | asset | ENAUSDT | 1h/1d | crypto | 2024-05-16 .. 2026-12-12 | 634 |  |
| `WS16|spec_a|ETCUSDT` | asset | ETCUSDT | 1h/1d | crypto | 2021-08-01 .. 2026-10-10 | 1221 |  |
| `WS16|spec_a|ETHUSDT` | asset | ETHUSDT | 1h/1d | crypto | 2021-04-12 .. 2026-12-12 | 1581 |  |
| `WS16|spec_a|FILUSDT` | asset | FILUSDT | 1h/1d | crypto | 2021-08-01 .. 2026-12-12 | 1294 |  |
| `WS16|spec_a|HYPEUSDT` | asset | HYPEUSDT | 1h/1d | crypto | 2025-01-30 .. 2026-12-03 | 497 |  |
| `WS16|spec_a|LINKUSDT` | asset | LINKUSDT | 1h/1d | crypto | 2020-11-20 .. 2026-12-12 | 1435 |  |
| `WS16|spec_a|LTCUSDT` | asset | LTCUSDT | 1h/1d | crypto | 2020-11-18 .. 2026-12-12 | 1542 |  |
| `WS16|spec_a|NEARUSDT` | asset | NEARUSDT | 1h/1d | crypto | 2021-11-12 .. 2026-12-12 | 1345 |  |
| `WS16|spec_a|SOLUSDT` | asset | SOLUSDT | 1h/1d | crypto | 2021-11-18 .. 2026-12-12 | 1324 |  |
| `WS16|spec_a|SUIUSDT` | asset | SUIUSDT | 1h/1d | crypto | 2023-06-21 .. 2026-12-12 | 899 |  |
| `WS16|spec_a|TRXUSDT` | asset | TRXUSDT | 1h/1d | crypto | 2021-09-28 .. 2026-12-12 | 1252 |  |
| `WS16|spec_a|UNIUSDT` | asset | UNIUSDT | 1h/1d | crypto | 2021-12-28 .. 2026-12-12 | 1303 |  |
| `WS16|spec_a|XLMUSDT` | asset | XLMUSDT | 1h/1d | crypto | 2021-09-28 .. 2026-10-11 | 1287 |  |
| `WS16|spec_a|XRPUSDT` | asset | XRPUSDT | 1h/1d | crypto | 2021-06-12 .. 2026-12-12 | 1343 |  |
| `WS16|spec_a|pooled` | pooled | crypto perps L | 1h/1d | crypto | 2021-09-01 .. 2026-12-12 | 1929 |  |
| `WS16|spec_b|pooled` | pooled | crypto perps L | 1h/1d | crypto | 2021-09-01 .. 2026-12-12 | 1929 |  |

Source (23 files): `data/research/compare_cache/specs/AAVEUSDT.parquet`, `data/research/compare_cache/specs/ADAUSDT.parquet`, `data/research/compare_cache/specs/ATOMUSDT.parquet`, `data/research/compare_cache/specs/AVAXUSDT.parquet`, `data/research/compare_cache/specs/BCHUSDT.parquet`, `data/research/compare_cache/specs/BNBUSDT.parquet` ...

### XSEQ (14 streams; parent: XSEQ (H-XSEQ-1, S1); parent trials: XSEQ S1 (DSR T 548))

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `XSEQ|ind_M_net` | pooled | US equities | 1d | tradfi | 2011-01-04 .. 2026-12-11 | 4001 |  |
| `XSEQ|ind_W_net` | pooled | US equities | 1d | tradfi | 2011-01-04 .. 2026-12-11 | 4005 |  |
| `XSEQ|mom_M_net` | pooled | US equities | 1d | tradfi | 2011-01-04 .. 2026-12-11 | 4001 |  |
| `XSEQ|mom_W_net` | pooled | US equities | 1d | tradfi | 2011-01-04 .. 2026-12-11 | 4005 |  |
| `XSEQ|resmom_M_net` | pooled | US equities | 1d | tradfi | 2013-02-04 .. 2026-12-11 | 3478 |  |
| `XSEQ|resmom_W_net` | pooled | US equities | 1d | tradfi | 2013-02-05 .. 2026-12-11 | 3481 |  |
| `XSEQ|rev_idx_M_net` | pooled | US equities | 1d | tradfi | 2011-02-02 .. 2026-12-11 | 3981 |  |
| `XSEQ|rev_idx_W_net` | pooled | US equities | 1d | tradfi | 2011-01-11 .. 2026-12-11 | 4000 |  |
| `XSEQ|rsi_idx_M_net` | pooled | US equities | 1d | tradfi | 2011-02-02 .. 2026-12-11 | 3981 |  |
| `XSEQ|rsi_idx_W_net` | pooled | US equities | 1d | tradfi | 2011-01-25 .. 2026-12-11 | 3991 |  |
| `XSEQ|rsi_sec_M_net` | pooled | US equities | 1d | tradfi | 2011-02-02 .. 2026-12-11 | 3981 |  |
| `XSEQ|rsi_sec_W_net` | pooled | US equities | 1d | tradfi | 2011-01-25 .. 2026-12-11 | 3991 |  |
| `XSEQ|score_M_net` | pooled | US equities | 1d | tradfi | 2016-01-05 .. 2026-12-11 | 2743 |  |
| `XSEQ|score_W_net` | pooled | US equities | 1d | tradfi | 2016-01-05 .. 2026-12-11 | 2747 |  |

Source (1 files): `data/research/xseq/book_daily.parquet`

### XSEW (3 streams; parent: XSEW (CMP); parent trials: 3015)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `XSEW|xsew_f2|pooled` | pooled | crypto L | 1d | crypto | 2021-09-28 .. 2026-12-12 | 1561 |  |
| `XSEW|xsew_h0|pooled` | pooled | crypto L | 1d | crypto | 2021-09-28 .. 2026-12-12 | 1162 |  |
| `XSEW|xsmom30|pooled` | pooled | crypto L | 1d | crypto | 2021-09-28 .. 2026-12-12 | 1733 |  |

Source (1 files): `data/research/xsew/books/ix_1d.bin`

### XTA-CFD (12 streams; parent: XTA (H-XTA-1..4); parent trials: 207)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `XTA|F4|AUDUSD` | asset | AUDUSD | 4h | tradfi | 2022-09-06 .. 2025-12-31 | 542 |  |
| `XTA|F4|EURUSD` | asset | EURUSD | 4h | tradfi | 2021-07-22 .. 2026-11-09 | 1054 |  |
| `XTA|F4|GER30` | asset | GER30 | 4h | tradfi | 2023-09-21 .. 2024-12-30 | 234 |  |
| `XTA|F4|NAS100` | asset | NAS100 | 4h | tradfi | 2023-07-25 .. 2026-07-30 | 498 |  |
| `XTA|F4|SPX500` | asset | SPX500 | 4h | tradfi | 2023-07-31 .. 2025-12-01 | 524 |  |
| `XTA|F4|UKBRENT.F` | asset | UKBRENT.F | 4h | tradfi | 2023-11-23 .. 2026-08-26 | 542 |  |
| `XTA|F4|US500` | asset | US500 | 4h | tradfi | 2023-10-09 .. 2025-10-09 | 450 |  |
| `XTA|F4|USDJPY` | asset | USDJPY | 4h | tradfi | 2022-06-06 .. 2026-03-03 | 725 |  |
| `XTA|F4|USOIL.F` | asset | USOIL.F | 4h | tradfi | 2023-12-11 .. 2026-08-25 | 428 |  |
| `XTA|F4|XAGUSD` | asset | XAGUSD | 4h | tradfi | 2023-01-11 .. 2025-07-01 | 449 |  |
| `XTA|F4|XAUUSD` | asset | XAUUSD | 4h | tradfi | 2021-07-29 .. 2026-02-23 | 795 |  |
| `XTA|F4|pooled` | pooled | all | 4h | tradfi | 2021-07-22 .. 2026-11-09 | 1352 |  |

Source (1 files): `data/research/xta/daily_tradfi.parquet`

### XTA-CRYPTO (24 streams; parent: XTA (H-XTA-1..4); parent trials: 207)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `XTA|C|AAVEUSDT` | asset | AAVEUSDT | 4h | crypto | 2021-08-04 .. 2026-12-18 | 1392 |  |
| `XTA|C|ADAUSDT` | asset | ADAUSDT | 4h | crypto | 2021-06-11 .. 2026-12-19 | 1463 |  |
| `XTA|C|ATOMUSDT` | asset | ATOMUSDT | 4h | crypto | 2022-01-02 .. 2026-12-21 | 1326 |  |
| `XTA|C|AVAXUSDT` | asset | AVAXUSDT | 4h | crypto | 2021-12-07 .. 2026-12-19 | 1331 |  |
| `XTA|C|BCHUSDT` | asset | BCHUSDT | 4h | crypto | 2021-03-11 .. 2026-12-03 | 1350 |  |
| `XTA|C|BNBUSDT` | asset | BNBUSDT | 4h | crypto | 2021-09-20 .. 2026-12-21 | 1233 |  |
| `XTA|C|BTCUSDT` | asset | BTCUSDT | 4h | crypto | 2020-06-23 .. 2026-12-21 | 1787 |  |
| `XTA|C|DOGEUSDT` | asset | DOGEUSDT | 4h | crypto | 2021-08-24 .. 2026-12-21 | 1077 |  |
| `XTA|C|DOTUSDT` | asset | DOTUSDT | 4h | crypto | 2021-06-09 .. 2026-12-19 | 1265 |  |
| `XTA|C|ENAUSDT` | asset | ENAUSDT | 4h | crypto | 2024-07-10 .. 2026-12-21 | 605 |  |
| `XTA|C|ETCUSDT` | asset | ETCUSDT | 4h | crypto | 2021-09-20 .. 2026-10-10 | 1224 |  |
| `XTA|C|ETHUSDT` | asset | ETHUSDT | 4h | crypto | 2021-06-08 .. 2026-12-19 | 1572 |  |
| `XTA|C|FILUSDT` | asset | FILUSDT | 4h | crypto | 2021-09-21 .. 2026-12-18 | 1273 |  |
| `XTA|C|HYPEUSDT` | asset | HYPEUSDT | 4h | crypto | 2025-03-14 .. 2026-12-03 | 477 |  |
| `XTA|C|LINKUSDT` | asset | LINKUSDT | 4h | crypto | 2021-01-13 .. 2026-12-19 | 1490 |  |
| `XTA|C|LTCUSDT` | asset | LTCUSDT | 4h | crypto | 2021-01-14 .. 2026-12-21 | 1534 |  |
| `XTA|C|NEARUSDT` | asset | NEARUSDT | 4h | crypto | 2022-01-02 .. 2026-12-21 | 1329 |  |
| `XTA|C|SOLUSDT` | asset | SOLUSDT | 4h | crypto | 2022-01-06 .. 2026-12-21 | 1316 |  |
| `XTA|C|SUIUSDT` | asset | SUIUSDT | 4h | crypto | 2023-08-10 .. 2026-12-21 | 892 |  |
| `XTA|C|TRXUSDT` | asset | TRXUSDT | 4h | crypto | 2021-11-24 .. 2026-12-18 | 1258 |  |
| `XTA|C|UNIUSDT` | asset | UNIUSDT | 4h | crypto | 2022-02-21 .. 2026-12-18 | 1294 |  |
| `XTA|C|XLMUSDT` | asset | XLMUSDT | 4h | crypto | 2021-11-22 .. 2026-10-11 | 1273 |  |
| `XTA|C|XRPUSDT` | asset | XRPUSDT | 4h | crypto | 2021-08-04 .. 2026-12-21 | 1337 |  |
| `XTA|C|pooled` | pooled | all | 4h | crypto | 2020-06-23 .. 2026-12-21 | 2328 |  |

Source (1 files): `data/research/xta/daily_crypto.parquet`

### XTA-ETF (41 streams; parent: XTA (H-XTA-1..4); parent trials: 207)

| sid | scope | asset | tf | calendar | span | bookings | flags |
|---|---|---|---|---|---|---|---|
| `XTA|E1|BNO` | asset | BNO | 1d | tradfi | 2011-08-05 .. 2026-12-21 | 3062 |  |
| `XTA|E1|CPER` | asset | CPER | 1d | tradfi | 2013-01-31 .. 2026-12-21 | 2695 |  |
| `XTA|E1|DBA` | asset | DBA | 1d | tradfi | 2008-03-05 .. 2026-12-21 | 3832 |  |
| `XTA|E1|DBC` | asset | DBC | 1d | tradfi | 2007-04-05 .. 2026-12-21 | 4072 |  |
| `XTA|E1|DIA` | asset | DIA | 1d | tradfi | 1999-03-18 .. 2026-12-21 | 5839 |  |
| `XTA|E1|EEM` | asset | EEM | 1d | tradfi | 2004-06-15 .. 2026-12-21 | 4610 |  |
| `XTA|E1|EFA` | asset | EFA | 1d | tradfi | 2002-11-05 .. 2026-12-21 | 5049 |  |
| `XTA|E1|EWG` | asset | EWG | 1d | tradfi | 1997-05-13 .. 2026-12-21 | 6106 |  |
| `XTA|E1|EWJ` | asset | EWJ | 1d | tradfi | 1997-05-13 .. 2026-12-21 | 5945 |  |
| `XTA|E1|EWZ` | asset | EWZ | 1d | tradfi | 2001-09-17 .. 2026-12-21 | 5180 |  |
| `XTA|E1|FXA` | asset | FXA | 1d | tradfi | 2007-08-23 .. 2026-12-21 | 3990 |  |
| `XTA|E1|FXB` | asset | FXB | 1d | tradfi | 2007-08-30 .. 2026-12-21 | 3933 |  |
| `XTA|E1|FXC` | asset | FXC | 1d | tradfi | 2007-09-05 .. 2026-12-21 | 3887 |  |
| `XTA|E1|FXE` | asset | FXE | 1d | tradfi | 2007-02-14 .. 2026-12-21 | 4109 |  |
| `XTA|E1|FXF` | asset | FXF | 1d | tradfi | 2007-09-10 .. 2026-12-21 | 3865 |  |
| `XTA|E1|FXY` | asset | FXY | 1d | tradfi | 2008-04-14 .. 2026-12-21 | 3670 |  |
| `XTA|E1|GLD` | asset | GLD | 1d | tradfi | 2006-01-18 .. 2026-12-21 | 4156 |  |
| `XTA|E1|HYG` | asset | HYG | 1d | tradfi | 2008-06-17 .. 2026-12-21 | 3835 |  |
| `XTA|E1|IEF` | asset | IEF | 1d | tradfi | 2003-09-25 .. 2026-12-21 | 4767 |  |
| `XTA|E1|IWM` | asset | IWM | 1d | tradfi | 2001-07-25 .. 2026-12-21 | 5236 |  |
| `XTA|E1|LQD` | asset | LQD | 1d | tradfi | 2003-09-25 .. 2026-11-23 | 4789 |  |
| `XTA|E1|MDY` | asset | MDY | 1d | tradfi | 1996-06-28 .. 2026-12-21 | 6163 |  |
| `XTA|E1|QQQ` | asset | QQQ | 1d | tradfi | 2000-05-09 .. 2026-12-21 | 5656 |  |
| `XTA|E1|SHY` | asset | SHY | 1d | tradfi | 2003-09-25 .. 2026-12-21 | 4906 |  |
| `XTA|E1|SLV` | asset | SLV | 1d | tradfi | 2007-06-27 .. 2026-12-21 | 3857 |  |
| `XTA|E1|TIP` | asset | TIP | 1d | tradfi | 2005-02-07 .. 2026-12-21 | 4479 |  |
| `XTA|E1|TLT` | asset | TLT | 1d | tradfi | 2003-09-25 .. 2026-12-18 | 4666 |  |
| `XTA|E1|UNG` | asset | UNG | 1d | tradfi | 2008-06-13 .. 2026-12-21 | 3801 |  |
| `XTA|E1|USO` | asset | USO | 1d | tradfi | 2007-06-18 .. 2026-12-21 | 3865 |  |
| `XTA|E1|UUP` | asset | UUP | 1d | tradfi | 2008-05-21 .. 2026-12-21 | 3732 |  |
| `XTA|E1|VNQ` | asset | VNQ | 1d | tradfi | 2005-11-23 .. 2026-12-11 | 4191 |  |
| `XTA|E1|XLB` | asset | XLB | 1d | tradfi | 2000-02-18 .. 2026-12-21 | 5563 |  |
| `XTA|E1|XLE` | asset | XLE | 1d | tradfi | 2000-02-24 .. 2026-12-21 | 5347 |  |
| `XTA|E1|XLF` | asset | XLF | 1d | tradfi | 2000-02-18 .. 2026-12-21 | 5438 |  |
| `XTA|E1|XLI` | asset | XLI | 1d | tradfi | 2000-02-18 .. 2026-12-21 | 5452 |  |
| `XTA|E1|XLK` | asset | XLK | 1d | tradfi | 2000-02-18 .. 2026-12-21 | 5619 |  |
| `XTA|E1|XLP` | asset | XLP | 1d | tradfi | 2000-02-18 .. 2026-12-21 | 5444 |  |
| `XTA|E1|XLU` | asset | XLU | 1d | tradfi | 2000-02-18 .. 2026-12-21 | 5418 |  |
| `XTA|E1|XLV` | asset | XLV | 1d | tradfi | 2000-02-18 .. 2026-12-21 | 5337 |  |
| `XTA|E1|XLY` | asset | XLY | 1d | tradfi | 2000-02-18 .. 2026-12-21 | 5444 |  |
| `XTA|E1|pooled` | pooled | all | 1d | tradfi | 1996-06-28 .. 2026-12-21 | 7636 |  |

Source (1 files): `data/research/xta/daily_tradfi.parquet`