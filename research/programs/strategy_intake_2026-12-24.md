# Public strategy intake, 2026-12-24 (program INTAKE)

User request (2026-12-24, translated): "Let's keep searching the internet for strategies from other systematic traders. Most papers and strategies will have problems; we need to find the small subset that works and is also robust to overfitting."

This document covers:

- **Part A:** sourcing and triage, reading only.
- **Part B:** which candidates go into the first registered test batch.

The results of batch 1 are in [research/reports/intake1_2026-12-24.md](../reports/intake1_2026-12-24.md). The registration is block INTAKE1 (`research/hypotheses_pending/INTAKE1.yaml`, commit 5f87e7b).

## How the sources were read

- Public pages only, read the way a person would read them. No paywall or login was bypassed. LinkedIn, X and FinancialJuice were not used, and nothing was scraped in bulk. Two reading agents made about 80 page fetches in total.
- Where a page could not be read, the entry says so:
  - SSRN abstract pages returned HTTP 403 to the fetcher. Their abstracts were read through search snippets, Concretum summaries, RePEc / IDEAS, CXO public summaries or PDFs hosted by the authors.
  - Alpha Architect returned 403.
  - quantifiedstrategies.com showed a bot check, which was not bypassed.
- Numbers marked "(snippet)" come from a search engine's extract of a page, not from the page itself. Treat them as lower confidence.
- Coverage:
  - **read:** Quantpedia free summaries and blog; Carver (qoppac); Robot Wealth (public posts); Concretum / Zarattini; Allocate Smartly public descriptions; QuantConnect research and the strategy library; NY Fed Liberty Street; Man Group; AQR (summary only); arXiv; the authors' PDFs of JFE papers; CrackingMarkets public posts.
  - **not reached within the budget:** the Quantocracy front page, the Return Stacked site, and Robot Wealth's paid-course strategies.

## Triage rubric, declared before ranking

Each candidate gets a **triage score T** = green points minus red points, plus two extra terms: **testability D** and a **post-publication bonus B**.

**Red flags (overfitting risk):**

| flag | points |
|---|---|
| free parameters: 3-5 | -1 |
| free parameters: 6 or more | -2 |
| in-sample only / no out-of-sample | -1 |
| short history (under 10 years daily, or under 3 years intraday) | -1 |
| survivorship | -1 |
| missing costs / slippage | -1 (-2 if it trades daily or more often) |
| look-ahead risk | -1 |
| undisclosed "proprietary" filter | -2 |
| cherry-picked period or markets | -1 |
| author incentive (course, fund, subscription) | -1 |
| failed independent replication, or a published out-of-sample decay | -2 |
| contradictory literature | -1 |
| immaterial claimed effect (Sharpe gain under 0.1) | -2 |
| internally implausible numbers | -3 |

**Green flags:**

| flag | points |
|---|---|
| economic rationale | +1 |
| published out-of-sample or live record that is positive | +2 (+1 if unverified) |
| robust across parameters or markets | +1 |
| positive independent replication | +2 |
| simplicity | +1 |

**D, testability with data we have:**

- 0 = no data;
- 1 = proxy only or a short sample;
- 2 = good data.

Our data: crypto perps at 1m (Binance), the lake, Bybit funding, yfinance futures / ETFs / indices daily (long) plus 1h (2 years) and 5m (60 days), the BlackBull 1m CFD cache (2022-2026), Deribit BTC option prints, FRED.

**B, post-publication bonus:**

- +2 if at least 3 years of our data come after the source's sample ends, so we can test outside the author's selection;
- +1 if 1-3 years do.

**Overlap with tests we have already run: -1 when the core rule has been tested.** The full overlap list is below.

**Rank = T + D + B.** The rank orders the candidates; it does not prove anything. A low-scoring candidate can still be worth testing when the test itself is the overfitting check, as with S8.

## Candidates (62 sourced; duplicates merged to 56 lines)

Ids:

- X = pasted by the user (research/programs/external_strategies.md);
- S = practitioner sources;
- P = academic / researcher sources.

Full source notes, rules as published and URLs are in the two sourcing files. They are summarised here with the URLs actually read.

| rank | id | strategy (source, URL read) | asset / freq | rules | claimed | red | green | T | D | B | overlap | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | S30 + P20 | Month-end pension / 60-40 rebalancing flows. EDHEC SSRN 5122748 (snippet); Harvey-Mazzoleni-Melone (summaries) | equity / bond, daily | incomplete: the desk declares the trade | -16 bp equity / +4 bp bond at month end; -17 bp next day when stocks are overweight | incomplete rules, crowding | rationale, 2 independent papers, simple | +3 | 2 | 0 | partial (ToM on perps) | **5** |
| 2 | S13 + P7 | Dual VIX signal (eVRP + VIX / VIX3M): Zarattini-Mele-Aziz SSRN 5316487; quantconnect.com/research/21143 | VIX ETP + IVV, daily | complete (QuantConnect) | Sharpe ~1, CAGR 16.3 % (paper, 2008-25); 0.73 (QuantConnect, 2016-26); 25 / 25 parameter cells beat SPY | 3 params, incentive, short-vol tail | replication, robust grid, rationale, simple | +2 | 2 | 0 | partial (VIX filters, Deribit VRP) | **4** |
| 3 | S17 | Pre-holiday effect: quantpedia.com/strategies/pre-holiday-effect | index, daily | complete | 0.24 %/event, 1896-2002 | decayed in large caps, in-sample, about 10 events / year | rationale, simple, long history | 0 | 2 | +2 | none | **4** |
| 4 | X4 | Intraday vol breakout, full rules (CrackingMarkets, pasted) | index / ETF / BTC, 1m | complete except the filter | 2018+ Sharpe 1.04; live Sharpe 1.58 | 3 params, partly hidden filter, incentive, XVB base rule ~0 | live record, robust-parameter claim, rationale, simple | +1 | 2 | 0 | partial (XVB) | **3** |
| 5 | P5 | Rest-of-day predicts the last 30 min, 60+ futures: Baltussen-Da-Lammers-Martens JFE 2021, academicweb.nd.edu/~zda/intramom.pdf | futures, intraday | complete (sign rule) | asset-class Sharpe 0.87-1.73 (gross) | no costs (daily) | rationale (hedging demand), 60+ markets, 45 years, simple | +1 | 2 | 0 | none | **3** |
| 6 | S11 | Vigilant Asset Allocation G4: allocatesmartly.com/vigilant-asset-allocation-dr-wouter-keller-jw-keuning | ETF, monthly | complete | Sharpe ~1.1, max DD -16 % | 6 params, fragile (drop AGG: 0.83), simulated pre-ETF | breadth rationale, live tracking, simple | -1 | 2 | +2 | partial (PX-TS) | **3** |
| 7 | S28 | Carver stock / bond relative-momentum tilt: qoppac 2019/03 | ETF, monthly | complete | Sharpe 1.03 -> 1.07 (1954-2016) | immaterial gain, in-sample | long history, simple, rationale, robust | +1 | 2 | 0 | partial | **3** |
| 8 | P28 | Quarter-hour effect in crypto perps: Kim-Hansen arXiv 2607.09426 | crypto, intraday | partial | out-of-sample predictability (magnitude not read) | short history, no costs, unreplicated | rationale (algo clock slices), out-of-sample claimed, post-cutoff paper | 0 | 1 | +2 | none | **3** |
| 9 | S1 + P4 | First half-hour predicts the last half-hour: Gao-Han-Li-Zhou JFE 2018 (author PDF); QuantConnect intraday-etf-momentum | index ETF, intraday | complete | 6.67 %/yr; mean-variance Sharpe 1.22 (1993-2013, gross) | no costs, failed QuantConnect replication (Sharpe -0.63, 2015-20), crisis-concentrated | rationale, positive replication (P5), simple | 0 | 2 | 0 | registered H-TF4 on perps (never run) | **2** |
| 10 | S10 + P11 | Pre-FOMC drift, high-IV gate: Lucca-Moench JF 2015 (snippet); quantpedia.com/fomc-equity-drift-occurs-in-periods-of-high-uncertainty | index / BTC, event | complete (24 h) | +49 bp per event (1994-2011); 109 bp when IV is high | decay after 2015 documented, 8 events / year | rationale, replicated, simple | +1 | 1 | 0 | none | **2** |
| 11 | S12 | Growth-Trend Timing (FRED RRSFS / INDPRO + 10m SMA): allocatesmartly.com/philosophical-economics-growth-trend-timing | SPX, monthly | complete | charts only | look-ahead unless vintages are used, few switches | rationale, simple | -1 | 1 | +2 | none | **2** |
| 12 | P15 | Risk-managed / dynamic momentum (Barroso-Santa-Clara, Daniel-Moskowitz) (snippets) | overlay | complete | Sharpe about doubles | in-sample headline, 2-3 params | rationale, widely replicated | +1 | 2 | 0 | partial (XSEQ / XSX) | **2** (base streams lack an edge) |
| 13 | P1 | Catching Crypto Trends (Donchian ensemble, top-20 rotation): concretumgroup.com summary | crypto, daily | partial | Sharpe > 1.5, alpha 10.8 % | params, short history, incentive | ensemble, survivorship-free, rationale, simple | +1 | 2 | 0 | **high** (crypto trend zoo) | **2** |
| 14 | P25 | Same-time-of-day continuation (Heston-Korajczyk-Sadka) in crypto (snippets) | crypto, intraday cross-section | complete | significant at 40 daily lags | no costs, old evidence | rationale (clock-time flows), JF, robust | 0 | 2 | 0 | none | **2** |
| 15 | P26 | Same-calendar-month return seasonality (Keloharju et al.) (snippets) | multi-asset cross-section | partial | 13 %/yr (stocks) | params, short crypto history | rationale, JF, multi-asset | +1 | 1 | 0 | none | **2** |
| 16 | S4 / S6 | Carver aggregate momentum / breakout rule: qoppac 2017/06, 2016/05 | futures, daily | complete | none / withheld | no stats | simple, ensemble | +1 | 2 | 0 | **high** | 2 |
| 17 | X3 | NDX top-5 momentum (CrackingMarkets, pasted) | stocks, monthly | partial (momentum and filter definitions missing) | Sharpe 0.84 vs 0.42 (2000-26) | 3 params, our survivorship, incentive | rationale, "traded since 2018", simple | 0 | 1 | 0 | partial (XSEQ) | 1 |
| 18 | S3 | Carver relative carry (crypto: relative funding): qoppac 2017/06 | perps, daily | complete | Sharpe +0.016 | in-sample | rationale, simple | +1 | 1 | 0 | **high** (WS08-17, CARRY) | 1 |
| 19 | S9 | BTC overnight MAX(10): quantpedia.com/how-to-profitably-trade-bitcoins-overnight-sessions | crypto | partial | out-of-sample max DD ~12 % | params, cherry-picked nights, no costs, incentive | IS / OOS split, rationale | -2 | 2 | +1 | partial | 1 |
| 20 | S5 | Carver cross-sectional reversion within a class | futures / crypto, daily | complete | "isn't great" | weak, in-sample | simple | -1 | 2 | 0 | partial | 1 |
| 21 | S16 | Carry + trend blend (Carver #11): quantconnect.com/research/16001 | futures / perps, daily | complete | Sharpe 0.75 (2020-23) | 3-year replication, no costs | rationale, ex-ante params | 0 | 1 | 0 | partial | 1 |
| 22 | S19 | HAA (TIP canary): allocatesmartly.com/hybrid-asset-allocation | ETF, monthly | complete | charts | 5 params, in-sample (2023) | rationale, live tracking | -1 | 2 | 0 | partial | 1 |
| 23 | S22 | ES overnight drift at the European open: libertystreeteconomics 2026/07 | ES, intraday | complete | 3.7 %/yr (1998-2020); ~0 since 2021 | published decay | rationale, NY Fed | 0 | 1 | 0 | partial | 1 |
| 24 | P9 | A Century of Industry Trends: Zarattini-Antonacci (snippets), arXiv 2412.14361 | industries, daily | complete | 18.2 %/yr, Sharpe 1.39 | 5 params, weaker modern replication | rationale, long history, simple | 0 | 1 | 0 | partial | 1 |
| 25 | P14 | Volatility-managed portfolios (Moreira-Muir; Cederburg critique) (snippets) | overlay | complete | +25 % Sharpe | out-of-sample failure across 103 strategies | rationale, simple | -1 | 2 | 0 | registered H-VB1 (never run) | 1 |
| 26 | X6 | Swing breakouts (CrackingMarkets research note, pasted) | futures, 1m | partial (hidden swing filter) | gross 1h Sharpe 1.59 | hidden filter, no costs (intraday), incentive | rationale, 40 markets, simple | -2 | 2 | 0 | partial (MODX S4) | 0 |
| 27 | S8 | BTC long 22:00-00:00 UTC: quantpedia.com/strategies/intraday-seasonality-in-bitcoin | crypto, intraday | complete | Sharpe 1.58, 2015-21, no costs | no costs (daily), in-sample, the hour picked from 24, incentive | weak rationale, simple | -3 | 2 | +1 | none | 0 (tested as the overfitting check) |
| 28 | X5 | 0DTE vertical premium selling (CrackingMarkets) | SPX options | partial | Sharpe 1.43 | params, incentive | live bot, rationale | 0 | 0 | 0 | partial (XBWB) | 0 |
| 29 | S7 / P18 | Constant short vol / GARCH-vs-IV BTC options | options | complete / partial | small | negative skew | rationale | 0 | 1 | 0 | **high** (OPTX / VOLX / OPTW1) | 0 |
| 30 | S18 | Accelerating Dual Momentum: allocatesmartly.com/taa-strategy-accelerating-dual-momentum | ETF, monthly | complete | charts | params, cherry-picked SCZ, fragile | simple, live | -2 | 2 | 0 | partial | 0 |
| 31 | S20 | Man AHL crypto trend breadth: man.com/insights/in-crypto-we-trend | crypto, daily | partial | qualitative | incomplete, short, incentive | rationale, costs | -1 | 2 | 0 | **high** | 0 |
| 32 | S23 | RW "days since 20-day high" overlay: robotwealth.com/quantifying-and-combining-crypto-alphas | perps, daily | complete | none | no stats, no costs, short, incentive | simple | -2 | 2 | 0 | partial | 0 |
| 33 | S26 + P27 | VIX futures roll (Simon-Campasano): quantpedia Screener 198 | VIX futures | complete | 19.7 %/yr (2007-11) | out-of-sample deterioration, short | rationale, costs | 0 | 0 | 0 | partial | 0 |
| 34 | S29 | Faber GTAA AGG3 / AGG6: allocatesmartly.com/aggressive-global-tactical-asset-allocation | ETF, monthly | complete | 2.6-3.7 %/yr below the paper | overstated original, params | replication | -1 | 2 | 0 | **high** | 0 |
| 35 | P13 | Perp-vs-spot random-maturity arbitrage: arXiv 2212.06888 | perps + spot | complete | Sharpe 1.8-4.8 (2020-24) | short, decaying, borrow | rationale, 5 coins | 0 | 1 | +1 | **high** (CARRY) | 0 |
| 36 | P18 | GARCH vs IV delta-hedged BTC options (snippet) | options | partial | "robust profits" | short, no costs | rationale | -1 | 2 | 0 | partial (OPTW1 O1) | 0 |
| 37 | P6 | BTC first half-hour -> last half-hour (Shen-Urquhart-Wang; snippet) | crypto | incomplete (day definition) | not read | hidden day boundary, no costs | replication | -2 | 2 | 0 | none | 0 (folded into IM) |
| 38 | S14 | IBS + RSI(21) mean reversion (QuantifiedStrategies; snippet, paywalled) | index, daily | complete (snippet) | paywalled | params, incentive, no costs, in-sample, cherry-picked | simple | -3 | 2 | 0 | low | -1 |
| 39 | S21 | AQR macro momentum: aqr.com (summary only) | multi-asset, monthly | incomplete | Sharpe 1.4 blend (snippet) | undisclosed, incentive | rationale, long | -1 | 0 | 0 | none | -1 |
| 40 | S2 | Carver skew rule: qoppac 2020/01 | futures, daily | complete | Sharpe 0.33-0.35 | 20 variants, "patchy" | rationale, costs | -2 | 1 | 0 | low | -1 |
| 41 | P10 | All-time-high stock trend (Zarattini-Pagani-Wilcox; CXO) | stocks, daily | partial | 15 % gross CAGR | survivorship, gross, params, incentive | rationale, long history | -1 | 0 | 0 | partial | -1 |
| 42 | P12 | BTC 1-4 h reversal after large moves: ledger.pitt.edu/ojs/ledger/article/view/213 | crypto | incomplete | not read | incomplete, in-sample, no costs | rationale | -3 | 2 | 0 | partial | -1 |
| 43 | P16 | MAX effect in crypto (two papers, opposite signs) | crypto cross-section | partial | 1.5 %/week (one paper) | contradictory, survivorship | rationale | -3 | 2 | 0 | partial | -1 |
| 44 | P17 | BTC Monday effect (snippet) | crypto | partial | own simulation ≈ random | in-sample, cherry-picked | weak | -5 | 2 | +2 | partial | -1 |
| 45 | P19 | 0DTE SPX risk reversal (snippet) | SPX options | complete | qualitative | short, beta confound | rationale | -1 | 0 | 0 | partial | -1 |
| 46 | P22 | Concretum "fast alpha" overlay: concretumgroup.com | SPY 5m | undisclosed | Sharpe 0.87 -> 0.99 | hidden rules, incentive | rationale | -3 | 2 | 0 | partial (ZAB) | -1 |
| 47 | P24 | BTC "overnight" session (news / snippets) | crypto | partial | none | non-academic, decay | rationale | -2 | 2 | 0 | **high** | -1 |
| 48 | S15 | RW cross-sectional funding carry: edgealchemy.robotwealth.com | perps, daily | partial | +50 % (frictionless) | no costs, short, survivorship, incentive | rationale | -3 | 2 | 0 | **high** (WS08-17) | -2 |
| 49 | S25 | BTC around CME expiry: quantpedia | crypto, event | descriptive | averages only | unstable, cherry-picked, no costs | rationale | -4 | 2 | 0 | partial | -2 |
| 50 | S27 | Crypto rebalancing premium: quantpedia | crypto, daily | complete | Sharpe 2.93, "DD -99.99 %" | inconsistent, no costs, survivorship | rationale, simple | -4 | 2 | 0 | partial | -2 |
| 51 | P2 | Stocks-in-play 5m ORB: Concretum; CXO summary | US stocks, 5m | complete | Sharpe 2.81 | params, short, incentive, cost realism | rationale, simple | -2 | 0 | 0 | partial | -2 |
| 52 | P3 | QQQ 5m ORB: Concretum; mql5 replication | index, 5m | complete | TQQQ +1,484 % | failed net replication (~0 R), incentive | simple | -3 | 2 | 0 | **high** (XVB) | -2 |
| 53 | P21 | CrackingMarkets IV-scaled dip buying | stocks | undisclosed | 74 % win, DD -5 % | hidden filter, short, incentive | rationale | -3 | 1 | 0 | partial | -2 |
| 54 | S24 | BTC multi-timeframe MACD: quantpedia | crypto 1h | partial | Sharpe 1.07 (no costs) | no costs, params, in-sample | rationale | -5 | 2 | 0 | partial | -3 |
| 55 | P8 | VWAP trend on QQQ: Concretum; QuantConnect forum | index, 1m | complete | Sharpe 2.1 | failed replication, no slippage, incentive | simple | -5 | 2 | 0 | low | -3 |
| 56 | P23 | "Forecast-to-fill" gold: arXiv 2511.08571 | gold | complete | Sharpe 2.88, max DD 0.52 % | **implausible** | walk-forward claimed | -5 | 2 | 0 | partial | -3 |

Already tested in full (X1 → XVB, X2 → XBWB) and not re-scored.

## Overlap with what we already tested (listed explicitly)

| candidate | our earlier test |
|---|---|
| S1 / P4 / P6 intraday momentum | H-TF4 registered on equity perps (never run): this batch is its first test |
| S4, S6, S20, P1 (crypto / futures trend variants) | WS16 spec A, TRX, TRB, XTA, TRENDSR V11 (crypto trend zoo, EWMAC + XS momentum) |
| S3, S15, S16, P13 (funding / carry) | CARRY (H-C1 cash-and-carry), WS08-17 (cross-sectional funding carry), RELX |
| S7, S26 / P27, P18 (short vol) | OPTX, VOLX, OPTW1 (VRP timing O1, maker hedge O2), TCAL; VIX filters in XVB |
| S11, S18, S19, S29, S28 (tactical asset allocation) | PX-TS multi-asset TSMOM on ETFs, XTA ETF daily |
| P3, P8, P22 (ORB / VWAP / noise-area overlays) | XVB (ZAB noise area, ATR breakout), R-GEO-2 (30-min ORB), R-BOS-1 |
| P14 (vol-managed) | H-VB1 registered (never run); vol-standardisation is a house rule |
| P15, P16 (momentum crash / MAX) | XSEQ (12-1, 1-week reversal), XSX, H-PAN1 residual momentum |
| P24, S22 (overnight) | H-TF night effect on equity perps; overnight program 2026-11-12 |
| S9, S25 (crypto calendar) | PX-TOM (turn of the month on perps), weekend program (H-W*, WKMM*) |
| X3 | XSEQ |
| X4 | XVB |
| X6 | MODX stage 4, R-PX-4, R-BOS-1 |

## Batch 1 selection (registered in INTAKE1 before any statistic)

**Mandatory (the user's list):**

- **X4:** the exact rules, on 1m CFDs (NAS100, SPX500, XAUUSD, USOIL.F), ETF 5m (holdout only) and 1h (descriptive), and BTC / ETH at the US open, plus pre-declared low-vol filters.
- **X6:** gross and net; 1h, 10h and the 2-day control; crypto 1m and 9 CFDs.
- **X3:** point-in-time NDX membership rebuilt from public change lists, with survivorship gauges.

**From part A**, chosen by rank and testability with the data on disk:

| candidate | rank | why |
|---|---|---|
| **S30 / P20** month-end rebalancing flows | 1 | top score |
| **S13 / P7** dual VIX signal | 2 | the replication claims 25 of 25 parameter cells work: a direct "no magic combination" test |
| **S1 / P4 / P5 / P6** intraday momentum | 5 and 9 | one family; GHLZ and Baltussen definitions; 1m CFDs, ETF 1h with a 120-day holdout, crypto |
| **S10 / P11** pre-FOMC drift with the high-IV gate | 10 | cheap; low power, declared as such |
| **S8** BTC 22-24 UTC | score 0 | chosen because testing it **is** the overfitting check: an hour picked from 24 on 2015-2021 data, with 2022-2026 after publication |

**Deferred to batch 2:** S17 (pre-holiday), S11 (VAA), S28 (Carver tilt), P28 (quarter-hour effect, needs order-flow data), S12 (growth-trend timing, needs ALFRED vintages), P25 and P26 (clock-time and calendar seasonality, as part of the "strange rules" family mining in the 2026-12-24 plan, section 4).

## Rules of engagement that apply to every intake candidate

1. Transcribe as published; register before any statistic; disclose the claims as seen.
2. Realistic costs per instrument, or both gross and net when the claim is gross.
3. A declared parameter neighbourhood must pass ("no magic combination") before anything is called robust.
4. Random-entry or shuffled nulls where the rule has a timing component.
5. DSR counts every prior trend / breakout trial: N = 1,375 for batch 1.
6. Verdicts are on the 3a tier (one-sided p < 0.15, same sign in the holdout). A candidate is judged by its marginal contribution to Book v1b, not alone.
