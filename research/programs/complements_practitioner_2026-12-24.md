# Complements from practitioner and crypto-native sources, 2026-12-24 (program COMPB, agent B)

User request (2026-12-24, translated): "We need an agent researching strategies we don't yet have that could complement or even enhance our current strategies; two agents working on separate things, checking papers and ideas across the internet."

Lane split:

- **Agent B (this document):** practitioner write-ups and crypto-native / microstructure edges: funding and basis, cross-venue premia, listings, unlocks, positioning, liquidity timing, and execution enhancers for the existing sleeves.
- **Agent A:** academic and institutional papers. Where a paper appears below it is cited only as supporting context for a practitioner idea; A owns the paper-level review.

What the candidates must complement: **Book v1b** = crypto trend per coin (spec A on BTC / ETH / AVAX / SOL / ENA / SUI, plus TRB), futures trend V11, and a carry cell that is flat at notional size (docs/BOOK_V1.md). The book's weak spots:

- crypto is one bet (44 % of the variance);
- carry adds almost nothing at honest size and has been flat since 2025-10;
- nothing in the book earns money when crypto trends reverse, apart from FUT.

So the most useful additions are market-neutral crypto income, contrarian or regime timing that is not trend, and execution changes that raise the existing sleeves' net R.

## How the sources were read

- Public pages only, read the way a person reads them: about 45 searches and 20 page fetches. No paywall or login was bypassed. LinkedIn, X and FinancialJuice were not used, and nothing was scraped in bulk.
- **Pages that refused:**
  - Robot Wealth RW Pro posts: login wall, not bypassed. Only titles and tags were seen ("a broader crypto carry trade", tags carry / crypto / execution).
  - CryptoSlate: HTTP 403. Numbers come from search snippets and are marked (snippet).
  - Kaiko research: redirects to the app login.
  - Coinbase Institutional: HTTP 403.
  - Two BitMEX blog pages: 404. The BitMEX listing study was read through its press-release snippet.
- Numbers marked "(snippet)" come from a search engine's extract, not from the page itself. Treat them as lower confidence.
- Coverage: CryptoQuant (blog and quicktakes), Glassnode research, Keyrock, Four Pillars, BitMEX (snippets), Presto Labs, onekey.so, Chainstack / Hummingbot docs, askrubyai, DWF Labs (via Cointelegraph / Forklog), The Block, RockawayX / The TIE (snippets), TradingView idea pages (snippets), Blockscholes, BIS / BSIC (carry, snippets), a degen-ai GitHub strategy page, Flirting with Models (episode listing only).

## Triage rubric (declared before ranking; the same as program INTAKE, strategy_intake_2026-12-24.md)

**T = green − red:**

| red flag | points | green flag | points |
|---|---|---|---|
| free parameters 3-5 / 6+ | −1 / −2 | economic rationale | +1 |
| in-sample only / no out-of-sample | −1 | published positive OOS or live record | +2 (+1 unverified) |
| short history (< 10 y daily, < 3 y intraday) | −1 | robust across parameters or markets | +1 |
| survivorship | −1 | positive independent replication | +2 |
| missing costs (−2 if trading daily or faster) | −1 / −2 | simplicity | +1 |
| look-ahead risk | −1 | | |
| undisclosed proprietary filter | −2 | | |
| cherry-picked period or markets | −1 | | |
| author incentive (vendor, course, fund, exchange) | −1 | | |
| failed replication or published decay | −2 | | |
| contradictory literature | −1 | | |
| immaterial effect (Sharpe gain < 0.1) | −2 | | |
| internally implausible numbers | −3 | | |

**Other terms:**

- **D**, testability with our data: 0 none, 1 proxy / short, 2 good. Data: lake (Bybit bars, funding, OI, liquidations, ls_ratio, flow_3s / flow_1m), the RELX Binance USD-M 1m klines with taker flow plus 5m metrics and funding (180 symbols, 2021+), the DCX Bybit 5m klines including delisted names (778 symbols, 2024-12+), the ALTWK Bybit funding for the same 778, DefiLlama total stablecoin supply (lake, revisable), Deribit BTC prints, yfinance; plus tiny public downloads (Upbit, Coinbase and Binance spot daily candles, KRW=X: 1 MB, documented in `data/raw/ext/compb/manifest.json`).
- **B**, post-publication bonus: +2 if at least 3 years of our data come after the source's sample, +1 if 1-3 years.
- **Overlap:** −1 when the core rule was already tested here.
- **Rank = T + D + B + overlap.**
- **Complementarity C** (declared for this lane, used only for batch selection):
  - +2 if the expected |correlation| to Book v1b is below 0.2 and the stream is not trend;
  - +1 if it is an enhancer of an existing sleeve;
  - 0 otherwise.
- **Selection score = Rank + C.** Candidates with D = 2 are tested in score order, except that a candidate is taken out of order when its test *is* the check, as with a crowd-vs-rule conflict (memory: crowd-vs-rule leads).

Expected correlation to Book v1b is a prior written before any statistic, with its reason.

## Candidates (33)

Ids PB01..PB33. "corr" = expected correlation to Book v1b.

| # | id | strategy (source, URL read) | rules | claims as seen | red / green | T | D | B | ovl | rank | C | sel | corr (why) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | PB05 | **Stablecoin supply growth as a crypto regime gate.** CoinDesk analyst (snippet): coindesk.com/markets/2024/04/08/stablecoin-growth-is-more-important-cue...; CryptoSlate "USDC and USDT growth challenge bitcoin's dry-powder signal" (snippet; Coin Metrics caveat); TradingView "Stablecoin Supply Impulse" (snippet); context: arXiv 2603.23480 (agent A's lane) | complete enough: risk-on when the 30-day supply growth is > 0 | "rising stablecoin supply clearly preceded Bitcoin's upside" in 2021 and 2024-25; a 30 % drawdown in 2024 "preceded by a steep negative turn"; Coin Metrics: no model explains > 25 % of supply moves, and supply responds to past returns | IS only, contradictory, look-ahead (revisable series) / rationale, simple, academic support | 0 | 2 | 0 | 0 | 2 | +1 | **3** | n/a as a gate; it can only cut crypto size (crypto days with the gate off) |
| 2 | PB08 | **Maker exits for the trend sleeve.** Practitioner consensus (Hummingbot / Kraken fee docs; RW Pro execution tag, login wall); our EXE1 replicated the entry side | complete: PostOnly at the decision price, timeout, taker fallback | EXE1: limit entry +0.010 R per signal (fee gap +0.015, worse price −0.005) | immaterial / rationale, independent replication (EXE1), simple | +2 | 1 | 0 | −1 | 2 | +1 | **3** | enhancer of the crypto sleeve |
| 3 | PB09 | **Funding-timed exits and entries.** Exchange funding docs (Kraken, Bybit / Binance FAQ), Amberdata "funding rates: how they impact perpetual swap positions" (blog.amberdata.io/funding-rates-how-they-impact-perpetual-swap-positions, snippet) | complete: do not hold through a settlement you pay; enter just before one you receive | qualitative | immaterial / rationale, simple | 0 | 2 | 0 | 0 | 2 | +1 | **3** | enhancer |
| 4 | PB20 | Quarterly-futures cash and carry (BIS WP 1087 "Crypto carry", bis.org/publ/work1087.htm, snippet: ~7 % p.a. 2019-24, in-sample Sharpe 7-10; Glassnode 3M annualised basis; Cobo / BSIC: basis now 3-5 %, below T-bills) | complete | as stated | published decay / rationale, independent research, simple | +2 | 1 | 0 | −1 | 2 | +2 | 4 (D = 1) | ~0 (market neutral); our CARRY lesson: tiny at notional size |
| 5 | PB23 | ETH / BTC log-ratio trend ("alt season" rotation; desk lore) | complete (trend on log(P_ETH / P_BTC)) | none | params / rationale, simple | +1 | 2 | 0 | −1 | 2 | 0 | 2 | 0.3-0.5 (a trend stream on the same coins) |
| 6 | PB15 | Binance spot-listing fade. RockawayX "Bullish or bearish: what really happens when tokens list on a CEX" (rockawayx.com/insights/..., snippet); The TIE "What a Binance listing delivers for already-listed tokens" (snippet); Blockworks (snippet) | incomplete (announcement times needed) | returns front-loaded before the announcement; flat or negative after listing; first 7 days −11.3 % (20 tokens 2022-23) | short, incentive / rationale, consistent sources | +2 | 1 | 0 | −1 | 2 | +2 | 4 (D = 1) | low (idiosyncratic alt shorts) |
| 7 | PB10 | **Weekend / session entry timing** (liquidity). Kaiko via CryptoSlate (snippet): weekend share of BTC volume ~16 % in 2026 H1, weekday US hours ~47 %; Blockscholes "Volatility review Jan 2025" (blockscholes.com/research/volatility-review-january-2025, snippet): weekend RV ≈ 75 % of weekday | partial: gate entries by session | qualitative | mined calendar, IS / rationale, simple | 0 | 2 | 0 | −1 | 1 | +1 | **2** | enhancer |
| 8 | PB21 | Spot-perp basis 1h reversion (CryptoQuant quicktake "Spot-perpetual price gap", snippet) | complete | "negative gap = selling pressure" | / rationale | 0 | 2 | 0 | −1 (WS08) | 1 | +2 | 3 (dedupe) | ~0 |
| 9 | PB01 | **Cross-venue funding spread arbitrage, Binance vs Bybit, perp vs perp.** onekey.so "Hyperliquid vs Binance funding arbitrage" (onekey.so/blog/ecosystem/hyperliquid-binance-funding-arbitrage/, read); askrubyai "The funding rate free lunch (and why it's getting stale)" (askrubyai.github.io/blog/posts/2026-02-14-funding-rate-arbitrage, read); Hummingbot cross-perp funding script; Chainstack HL guide (snippets) | complete enough: enter when the funding spread exceeds a threshold, exit when it narrows or flips | onekey: "hourly funding spread > 0.02 %" trigger, "net annualised > 5 %" attractive; askruby: single-venue BTC carry ~4 % APY (from 30-80 % in 2021), alt extremes mean-revert in 11-18 h, "cross-exchange divergence ... remains viable"; reddit / indiehackers tools: "up to 200 % APR" (snippet) | params, IS, costs unclear, incentive / rationale, simple | −2 | 2 | 0 | 0 | 0 | +2 | **2** | ~0 (market neutral, income when crowding differs by venue) |
| 10 | PB03 | **Kimchi premium (Upbit vs Binance) as BTC timing.** CryptoSlate "Is the Korean kimchi premium still front-running Bitcoin price?" (403; snippet); CryptoQuant quicktake "Korea premium turns negative: no retail overheating, but not a bullish signal" (snippet); CoinDesk "kimchi premium distress signal" (snippet) | complete enough (flip and level rules) | 2025: zero-crossings up followed by +1.7 % over 7 d (67 % wins) and +6.2 % over 30 d (70 %); level vs forward return correlation −0.06; high readings = retail overheating | IS, short, cherry-picked year, contradictory / rationale, simple | −2 | 2 | 0 | 0 | 0 | +2 | **2** | low (contrarian / flow timing, not trend) |
| 11 | PB04 | **Coinbase premium regimes.** CryptoQuant blog "Coinbase Premium Index explained" (cryptoquant.com/blog/6b045e29..., read) | complete: z vs 365-day mean; streak flips; 200-day MA | 2020-01..2026-12-07, 2,533 days, 30-day medians: all days +1.7 % (55 %); z > +2: +9.5 % (73 %); z < −2 and below the 200-day MA: −6.3 % (42 %); flip up after ≥ 14 negative days: +4.5 % (61 %); flip down after ≥ 14 positive: −1.9 % (45 %); "daily sign alone carries no edge" | params, IS, short, vendor / rationale, simple | −2 | 2 | 0 | 0 | 0 | +2 | **2** | low-moderate (z > 2 days are trending days: partly trend) |
| 12 | PB07 | **OI-price quadrant gate** (leverage openings vs closures). Glassnode research "Inferring leveraged positioning from price and OI" (research.glassnode.com/leverage-position-openings-and-closures, read); degen-ai "OI drift divergence" (timbrinded.github.io/degen-ai/strategies/oi-drift-divergence.html, snippet: OI MA 8 / 34 against price, 3-bar persistence) | complete (quadrants) | "long closures often mark local bottoms"; "ramps in long positioning ... mark exuberance"; no forward returns quantified | params, no stats, vendor / rationale, simple | −1 | 2 | 0 | −1 (RELX-13, INTX-3) | 0 | +1 | **1** | enhancer |
| 13 | PB16 | CME gap fill (TradingView ideas, snippet: 427 weekends, 80 % fill in a week, 97 % eventually) | complete | as stated | obsolete: CME 24/7 since 2026-05-29 | −1 | 2 | 0 | −1 (H-W*) | 0 | 0 | 0 | — (no new gaps) |
| 14 | PB17 | Options max-pain pinning (CryptoQuant quicktakes / Benzinga, snippets: 40 of 56 expiries settled within 2 % of max pain) | complete | as stated | IS, vendor / rationale | 0 | 1 | 0 | −1 (options plan O7) | 0 | 0 | 0 | ~0 |
| 15 | PB19 | Funding level / change contrarian. Presto Labs "Can funding rate predict price change?" (prestolabs.io/research/..., read): 7-day funding change vs next 7-day price change R² ≈ 0 (2021-24); BitMEX "XBTUSD funding mean-reversion strategy" (404) | complete | no next-period predictability | failed (Presto, our WS08) / rationale | −1 | 2 | 0 | −1 | 0 | 0 | 0 | — |
| 16 | PB02 | Hyperliquid vs CEX funding arbitrage. onekey.so (read); BitMEX "Harvest funding payments on Hyperliquid" (404; snippet: SOL 15.6 % over 6 months) | complete | as stated | short, incentive, costs / rationale, simple | −1 | 1 | 0 | 0 | 0 | +2 | 2 (D = 1) | ~0 |
| 17 | PB06 | **New perp listings: short them.** The Block "ai16z and VVV see double-digit price drops since 'death-trap' perps listings" (theblock.co/post/339220, snippet); StockSharp "Analyzing performance post listing on perpetual contracts" (snippet: "almost all fall ... short on the first day"); **against:** BitMEX Q1 2025 derivatives report (press snippet): Bybit perp listings averaged +17 % after day 1, BitMEX +62.6 % (58 % rose), Binance "split" | complete (short day 2, hold H) | as stated, **contradictory** | cherry-picked, no costs (shorts pay negative funding), contradictory, short / rationale (unlock supply, MM withdrawal), simple | −2 | 2 | 0 | −1 (ALTWK age, SHMM drift prior) | −1 | +2 | **1** (taken out of order: crowd-vs-rule conflict) | low-negative (alt shorts) |
| 18 | PB11 | Token-unlock pre-short. Keyrock "From locked to liquidity: what 16,000+ token unlocks teach us" (keyrock.com/..., read): 90 % of unlocks show negative pressure, from −30 d; team unlocks −25 %; large unlocks 2.4x sharper; CryptoSlate / Tokenomist 236 events (snippet): median −16 % a month later | complete (short 30 d before, cover 14 d after) | as stated | survivorship (40 tokens), MM incentive, no costs / rationale, two independent sources, simple | +1 | 0 | 0 | 0 | 1 | +2 | 3 (D = 0) | low |
| 19 | PB14 | Upbit KRW listing fade. Four Pillars "The dying Upbit listing pump" (research.4pillars.io/..., read): 58 listings in 2026; median day-1 gain 42 % before 06-15 vs 10 % after; day-7 close 20-65 % (median 45 %) below the day-1 high | partial | as stated | short, decay / rationale, simple | −1 | 1 | 0 | −1 | −1 | +2 | 1 (D = 1) | low |
| 20 | PB18 | Buy long-liquidation spikes. The Block "What's next after crypto's largest long liquidation event" (snippet): 30-day BTC return after top-5 % liquidation days +0.78 % vs 5.9 % average; a quarter were bottoms | complete | as stated | contradictory, failed replication (our RB1) / rationale | −2 | 2 | 0 | −1 | −1 | +2 | 1 | — (dedupe) |
| 21 | PB29 | Cross-sectional funding momentum (Presto Labs, read: "favourable Sharpe ... excessive daily turnover") | partial | as stated | costs, incentive / rationale | −2 | 2 | 0 | −1 (WS08-17, PORT carry) | −1 | +2 | 1 | low |
| 22 | PB13 | Spot BTC ETF flows (Farside). DWF Labs via Cointelegraph / Forklog (snippet): flows correlate 0.54 with the prior 5 days, 0.03 with the next 5 (694 days) | complete | flows follow price | contradictory, immaterial / rationale | −2 | 1 | 0 | 0 | −1 | 0 | −1 | — |
| 23 | PB24 | Weekend option theta (Blockscholes, snippet: 1-week IV lowest around Saturday midday) | partial | as stated | / rationale | +1 | 1 | 0 | −1 (O7) | 1 | +2 | 3 (options wave) | ~0 |
| 24 | PB22 | Stablecoin depeg reversion (Kaiko "USDC depeg bots", snippet; The Block, USDT June 2023) | partial | few events | cherry-picked / rationale | 0 | 1 | 0 | 0 | 1 | +2 | 3 (D = 1, < 10 events) | ~0 |
| 25 | PB12 | Exchange netflows. CryptoQuant blog "Exchange netflow: when Bitcoin inflows actually matter" (snippet: raw inflow "close to useless"); CryptoQuant quicktake "Mean exchange inflow sell signal": 130 signals, 87.69 % (snippet); arXiv 2411.06327 (agent A) | partial | as stated | vendor, contradictory, IS / rationale | −2 | 0 | 0 | 0 | −2 | +2 | 0 (data paid) | low |
| 26 | PB30 | Scott Phillips, "Finding ugly edges in crypto markets" (Flirting with Models S7E15, listing only): trend following | incomplete | — | / rationale | 0 | 2 | 0 | −1 | 1 | 0 | 1 | high (trend) |
| 27 | PB31 | Liquidation heatmaps as targets (Glassnode research "Pressure points", snippet) | partial | qualitative | vendor | −1 | 2 | 0 | −1 (LQ2 / LQ3) | 0 | 0 | 0 | — |
| 28 | PB32 | BitMEX Q2 2026 "3 sources of funding-rate alpha" (404) | incomplete | — | — | 0 | 1 | 0 | 0 | 1 | +2 | 3 (unreadable) | — |
| 29 | PB25 | Binance pre-market perps (announcement pages) | incomplete | none | no data | 0 | 0 | 0 | 0 | 0 | +2 | 2 (D = 0) | — |
| 30 | PB26 | Funding-settlement minute drift ("longs close before paying") | complete | lore | / rationale | 0 | 2 | 0 | −1 (INTAKE2 CAL `FUND_pre5`) | 1 | 0 | 1 | — (dedupe) |
| 31 | PB27 | USDT-vs-USD discount as a flow gauge (Kaiko lore, unread) | incomplete | — | — | 0 | 1 | 0 | 0 | 1 | +2 | 3 (unread) | — |
| 32 | PB28 | Spot-perp cash and carry, single venue (askruby; Ledger / Kraken guides) | complete | 4 % APY BTC now | decay | −1 | 2 | 0 | −1 (CARRY) | 0 | +2 | 2 (dedupe) | ~0 |
| 33 | PB33 | Glassnode / CryptoQuant whale-ratio and on-chain signals (vendor dashboards) | incomplete | — | vendor | −1 | 0 | 0 | 0 | −1 | +2 | 1 (data paid) | — |

## Dedupe list: what we already tested (no new test unless the rule differs)

| candidate | our earlier test | why it is or is not re-tested |
|---|---|---|
| PB28 single-venue cash and carry; PB19 funding level contrarian; PB29 XS funding momentum | CARRY (H-CARRY-1..3), WS08-17 (XS funding carry), PORT ext_carry, WS08 positioning predictors (196 cells, 2 Romano-Wolf survivors, neither pays) | not re-tested. PB01 is different: two perps on two venues, no spot leg, so no spot fee and no borrow |
| PB21 spot-perp basis 1h reversion | WS08: BTC basis predicts −0.034 sd per sd next hour (RW p 0.029), 8 bp per hour at extremes, below taker | not re-tested |
| PB18 liquidation-spike longs | RB (H-RB1 contradicts in both segments; H-RB2 inconclusive; H-RB3 inconclusive), LQ2 / LQ3, INTX-5 | not re-tested |
| PB07 OI-price quadrant | RELX-13 (OI-flush reversal IS only), INTX-3 (OI shock LPs by regime, contradicts) | re-tested only as an **entry gate on spec A** inside the SAX family, never tested before |
| PB10 weekend / session | INTAKE2 CAL (42 calendar cells on returns, no discovery), WKD, INTX, the weekend program | re-tested only as **entry gates on spec A trades** (SAX), a different question: does entry timing change the sleeve's trade R |
| PB26 funding-minute drift; PB16 CME weekend | INTAKE2 CAL (`FUND_pre5`, CME weekend cells), H-W* | not re-tested |
| PB06 listing short | ALTWK (new tokens not more right-skewed; attention-breakout fades pay gross, funding eats it), SHMM (listing age in the drift prior; bottom quintile −5.1 % / 30 d IS) | re-tested as a direct event rule because the published sources contradict each other (crowd-vs-rule); ALTWK and SHMM never ran "short every new perp from day 2" |
| PB08 maker exits | EXE1 (entries only, +0.010 R) | exits never tested |
| PB30 crypto trend | WS16, TRX, TRB, XTA, VOLTF, TRENDSR crypto | not re-tested |
| PB17, PB24 options | options plan O7, OPTX, VOLX, OPTW1 | deferred to the options wave |
| PB23 ETH / BTC ratio trend | partial: TRX / TRB are single-coin trend; RELX pairs | not in this batch (expected to correlate with the trend sleeve) |

## Batch selection (registered as block COMPB before any statistic)

Rule: candidates with D = 2, by selection score, not deduped. A crowd-vs-rule conflict may be taken out of order (PB06). Enhancers are bundled into one block (SAX) because they act on the same trades.

| block | candidates | why |
|---|---|---|
| **STBL** | PB05 | top score; a gate that can only cut crypto size |
| **SAX** | PB08 + PB09 (execution) and PB10 + PB07 + funding / expiry / month-end gates (a "strange rules" entry-gate family with BH q 0.10 and Romano-Wolf) | enhancers of the existing sleeve, measured as the change in net R per trade and in the Book v1b Sharpe |
| **XVF** | PB01 | market-neutral income that the book lacks; local data for both venues |
| **KIMP** | PB03 | contrarian / flow timing; tiny public download |
| **CBP** | PB04 | the most completely specified premium rule (CryptoQuant read in full) |
| **LIST** | PB06 | crowd-vs-rule conflict: "death-trap listings" against BitMEX's positive Bybit listings |

**Not tested, with what would unlock them:**

- PB11 token unlocks: needs a point-in-time unlock calendar. Tokenomist is paid. DefiLlama emissions could be free but was not verified. This is a data decision for the user.
- PB12 / PB33 on-chain flows: paid data (Glassnode, CryptoQuant).
- PB20 quarterly basis: Binance dated-futures archives are small and public. It is the next candidate if the user wants another market-neutral stream, though the CARRY lesson says it will be small at notional size.
- PB02 Hyperliquid: its public funding history is free, but the price history is shallow.
- PB15 / PB14 listing announcements: need announcement timestamps, which would mean bulk reading of announcement pages.
