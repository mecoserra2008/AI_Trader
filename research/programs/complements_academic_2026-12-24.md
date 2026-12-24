# Academic and institutional complements / enhancers to Book v1b (program COMPA, 2026-12-24)

User request (2026-12-24, translated): "We need an agent researching strategies we don't yet have that could complement or even enhance our current strategies; two agents working on separate things, checking papers and ideas across the internet."

This is **agent A's lane: academic and institutional research** (SSRN, NBER, journals, AQR, Man, Robeco, Two Sigma, Research Affiliates, CFM, Alpha Architect summaries). Agent B covers practitioner and crypto-native ideas; crypto-native items below are listed only when the source is an academic paper, and marked so.

- **Part A** (this file): sourcing, triage, dedupe against what we already tested, and the expected correlation to Book v1b.
- **Part B**: the registered test batch (block COMPA, `research/hypotheses_pending/COMPA.yaml`) and its results in [research/reports/compa_2026-12-24.md](../reports/compa_2026-12-24.md).

Research only: no orders, no venue writes, no harness or config edits, never SPY / SPYUSDT, no IBKR or cTrader calls, `.env` not read.

## What Book v1b is, and what would complement it

Book v1b ([docs/BOOK_V1.md](../../docs/BOOK_V1.md)) is two trend clusters plus a carry cell that is almost irrelevant at honest size:

- crypto trend (spec A on six coins + TRB), capped at 6 % stand-alone vol;
- futures trend V11 (EWMAC + cross-sectional 256-day momentum, 46 markets);
- funding carry at notional (about +0.7 %/yr).

Cluster correlations are about 0 (CRYPTO-FUT 0.01 weekly). **Both big sleeves are trend.** Trend loses at turning points and in choppy, mean-reverting markets (Goulding-Harvey-Mazzoleni; Man's "trend wobbles before it delivers"), and it is long convexity (CFM). So the streams most likely to lower the book's drawdown are:

1. **non-trend premia that earn in choppy markets**: value (negatively correlated with momentum in AMP 2013), carry, short-term reversal;
2. **flow-driven calendar effects** with a mechanical cause unrelated to trends: auction cycles, month-end index extension, payment cycles, central-bank cycles;
3. **trend enhancers** that reduce the losses at turning points rather than adding a new premium.

Short-vol / VRP streams were *not* prioritised: they are negatively skewed, correlated with equity crashes, and our tests of them failed at realistic costs (OPTX, VOLX, XBWB, VIX2 holdout).

## How the sources were read

- Public pages only, read as a person would. No paywall or login was bypassed; SSRN pages were not fetched (403 for the fetcher in earlier blocks). No LinkedIn / X / FinancialJuice, no bulk scraping. About 35 searches and 8 page / PDF fetches.
- **read** = the paper (author-hosted or repository PDF) was opened and the rule section read; **summary** = a public abstract / repository page / institutional summary; **snippet** = only a search engine's extract. Snippet numbers are lower confidence.
- PDFs read in full for the rules: Goulding-Harvey-Mazzoleni "Breaking Bad Trends" (FAJ 2023, Duke host), Lou-Yan-Zhang (FMG DP684, LSE), Hartley-Schwarz (Rodney White 17-19). The others are summaries or snippets.

## Triage rubric (declared before ranking; same as strategy_intake_2026-12-24.md)

T = green points minus red points.

- **Red:** 3-5 free parameters -1, 6+ -2; in-sample only -1; short history -1; survivorship -1; missing costs -1 (-2 if daily or faster); look-ahead risk -1; undisclosed filter -2; cherry-picked -1; author incentive -1; failed replication or published OOS decay -2; contradictory literature -1; immaterial effect -2; implausible numbers -3.
- **Green:** economic rationale +1; published positive OOS / live +2 (+1 if unverified); robust across parameters or markets +1; positive independent replication +2; simplicity +1.
- **D** (testable with our data): 0 none, 1 proxy / short, 2 good. Our data: yfinance continuous futures 2000+ (46-market TRENDSR panel), ETFs / indices daily, FRED (lake + tiny public CSVs), Binance 1m crypto, Deribit BTC prints, BlackBull cache (read-only), US Treasury auction results (fiscaldata API, public).
- **B** (post-publication data in our sample): +2 if >= 3 years after the source sample, +1 if 1-3 years.
- **Overlap** with a core rule we already tested: -1.
- **Rank = T + D + B + overlap.** The rank orders; it proves nothing.

## Candidates (34)

Corr note = expected correlation to Book v1b and why it would complement or enhance (a prior, written before any test).

| rank | id | candidate (source, URL) | read | rules | claim (as seen) | red | green | T | D | B | ovl | score | corr note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A03 | **Futures value (5-year reversal) across commodities, FX, bonds, equity indices**: Asness-Moskowitz-Pedersen, "Value and Momentum Everywhere", JF 2013, pages.stern.nyu.edu/~lpederse/papers/ValMomEverywhere.pdf; out-of-sample over 200 years in Baltussen-Swinkels-van Vliet, "Global Factor Premiums", JFE 2021, papers.ssrn.com/abstract=3325720 (abstract) | summary | complete: value = log(avg price 4.5-5.5 years ago / price now), cross-sectional rank weights within class, monthly | value and momentum premia in all 8 markets; value and momentum negatively correlated within and across classes; GFP: limited OOS decay | value weak in the 2010s (-1) | rationale, GFP OOS +2, robust across classes, simple | 4 | 2 | 2 | 0 | **8** | **negative to trend by construction** (value buys 5-year losers that trend is short); AMP's value-momentum correlation is strongly negative. The best structural complement to V11. |
| 2 | A01 | **G10 FX carry, cross-sectional** (Koijen-Moskowitz-Pedersen-Vrugt "Carry", JFE 2018, research-api.cbs.dk/.../carry_acceptedmanuscript.pdf; Lustig-Roussanov-Verdelhan) | summary | complete: rank currencies by short-rate differential vs USD, long high / short low, monthly | high Sharpe carry in all classes; carry downturns coincide with recessions and liquidity crises | post-2008 G10 carry weak (-1) | rationale, replication +2, robust, simple | 4 | 2 | 2 | -1 (TRENDSR carry sleeve from roll gaps failed) | **7** | carry crashes in risk-off, when trend usually earns: **negative tail correlation** expected; ~0 on average. |
| 3 | A02 | **Dollar carry** (Lustig-Roussanov-Verdelhan, "Countercyclical Currency Risk Premia", JFE 2014, nber.org/papers/w16427) | summary | complete: long all foreign currencies vs USD when the average foreign short rate exceeds the US rate, else short | Sharpe > 0.5, uncorrelated with HML carry | one aggregate bet | rationale, simple, (+1 unverified replication) | 3 | 2 | 2 | 0 | **7** | a USD-direction bet keyed to rates, not price trends; ~0 to trend except when trend is itself long/short USD. |
| 4 | A16 | **Betting against beta in futures** (Frazzini-Pedersen, JFE 2014, nber.org/papers/w16601; asset-class BAB in bonds, FX, commodities, equity indices) | summary | complete: within class, beta to the equal-weight class index (1y vol, 5y correlation of 3-day returns, shrunk 0.6 / 0.4 to 1), long low beta levered to beta 1, short high beta de-levered to beta 1, monthly | BAB positive in each asset class; Sharpe declining in beta | GFP finds BAB weak outside equities (contradictory -1) | rationale, replication +2, robust, | 3 | 2 | 2 | 0 | **7** | beta-neutral, a leverage-constraint premium; in bonds it is a curve trade (long short end); low expected correlation with trend. |
| 5 | A04 | **Treasury auction cycle** (Lou-Yan-Zhang, RFS 2013; FMG DP684, fmg.ac.uk/sites/default/files/publications/DP684.pdf) | **read** | complete: Treasuries cheapen 5-10 days before each coupon auction and recover 5-10 days after | 5-day pre minus post: 2y 8.9 bp (t 2.9), 5y 22.5 bp (t 3.7), 10y 23.8 bp (t 1.8); issuance cost 9-18 bp of size | in-sample (1980-2008) (-1) | rationale (dealer capacity), robust across maturities, simple | 2 | 2 | 2 | 0 | **6** | a supply-calendar effect; no link to trends. Partly coincides with month-end (2/5/7y auctions in the last week). |
| 6 | A05 | **Treasury month-end (index extension)** (Hartley-Schwarz, "Predictable End-of-Month Treasury Returns", 2019, rodneywhitecenter.wharton.upenn.edu/wp-content/uploads/2019/12/17-19.Schwarz.pdf) | **read** | complete: long Treasuries (or 5/10/30y futures) over the last t days of each month | Sharpe ~1; futures last 5 days: ZF 0.15 %, ZN 0.22 %, ZB 0.33 % per month (1990-2018); insurers buy on index rebalancing dates | in-sample (-1) | rationale (index extension flows), robust (cash, futures, swaps), simple | 2 | 2 | 2 | -1 (MEF bond leg) | **5** | a flow calendar, long-only duration for 3-5 days a month; small positive correlation with MEF's bond leg; ~0 with trend. |
| 7 | A20 | Option-expiration week (Stivers-Sun, JBF 2013, ideas.repec.org/a/eee/jbfina/v37y2013i11p4226-4240.html; quantpedia.com/strategies/option-expiration-week-effect) | snippet | complete: long large caps in the week ending on the 3rd Friday | 0.45 % vs 0.12 %/week (1996-2008, snippet) | in-sample (-1) | rationale (hedge unwinds), simple | 1 | 2 | 2 | 0 | 5 | an equity-beta slice 1 week a month; the book has no equity beta, so it adds a premium, not a hedge. **Next batch.** |
| 8 | A21 | Halloween / Sell in May (Bouman-Jacobsen AER 2002; Zhang-Jacobsen 2021, mro.massey.ac.nz/... and cfainstitute blog) | snippet | complete: equities Nov-Apr, cash May-Oct | +4.5 %/yr winter minus summer, 81 of 108 countries | weak rationale, data-mined origin (cherry -1) | 300-year OOS +2, robust across countries, simple | 3 | 2 | 2 | 0 | 7* | *rank 7 by score but **excluded from tests**: a seasonal equity-beta switch with one bet per year; 26 years of our data give ~26 observations (no power). Listed for completeness. |
| 9 | A07 | **Dynamic trend at turning points** (Goulding-Harvey-Mazzoleni, "Momentum Turning Points", JFE 2023; "Breaking Bad Trends", FAJ 2023, people.duke.edu/~charvey/Research/Published_Papers/P167_Breaking_bad_trends.pdf) | **read** | complete: states from signs of 12m (slow) and 2m (fast) returns; bull / bear = static; after corrections / rebounds blend slow and fast with ex-ante mixing weights a_Co, a_Re (Appendix C formula), re-estimated every 30 months, >= 12 months per phase | 43 assets 1990-2022: Sharpe 0.80 vs 0.64 static 12m; post-GFC 0.22 vs 0.06; max DD -13.2 % vs -18.8 %; profitable vs static below 29 bp costs | 3-5 params (-1) | rationale, robust across subsamples (+1 unverified OOS), simple | 2 | 2 | 1 | -1 (V11 speeds; TRENDSR V1 lookback x0.5) | 4 | **enhancer**: it targets exactly where V11 loses (turning points). Expected high correlation with V11 (0.6-0.8); the question is whether its residual adds. |
| 10 | A11 | Stop-loss / drawdown control (Kaminski-Lo, JFM 2014, dspace.mit.edu/handle/1721.1/114876) | summary | complete (framework) | stop-loss adds value only under momentum; +50-100 bp/month in stop-out periods (equities 1950-2004) | in-sample, params (-1 each) | rationale, simple | 0 | 2 | 2 | -1 (folder trend_drawdown F1; Book v1 kill rules) | 3 | book-level enhancer; with a 5-year crypto book the test has almost no power. Next batch, on the V11 history. |
| 11 | A06 | **FOMC cycle** (Cieslak-Morse-Vissing-Jorgensen, JF 2019, stern.nyu.edu/.../cycle_paper_cieslak_morse_vissingjorgensen.pdf) | summary | complete: week 0 = days -1..+3 around a scheduled FOMC decision, weeks counted in 5-day blocks; even weeks 0/2/4/6 | 1994-2016: the whole equity premium earned in even weeks; even-week strategy Sharpe 0.92 (double buy-and-hold) | in-sample (-1), decay reported in later work (snippet; contradictory -1) | rationale (Fed put / information flow), simple | 0 | 2 | 2 | -1 (pre-FOMC drift H-IN1-29) | 3 | an equity-timing stream; its long-short (even minus odd) form is beta-neutral and ~0 to trend. Our FOMC dates start 2017, so **every one of our observations is post-publication**: a clean decay test. |
| 12 | A27 | Currency value (PPP; Menkhoff-Sarno-Schmeling-Schrimpf, RFS 2017, openaccess.city.ac.uk/id/eprint/14851) | summary | complete but needs CPI per country | fundamentals-adjusted RER Sharpe 0.8-0.9 | needs data we lack (productivity, NFA) | rationale, replication | 2 | 1 | 2 | 0 | 5* | *folded into A03 (FX leg = 5-year reversal, which AMP note is close to PPP); the full adjusted version needs data we lack. |
| 13 | A19 | Macro announcement days (Savor-Wilson, JFQA 2013, faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Draft20111128p_edited.pdf) | summary | complete: long equity on CPI / NFP / FOMC days | 11.4 bp vs 1.1 bp (1958-2009); > 60 % of the premium on announcement days | decay debate (-1) | rationale, replication +2, simple | 3 | 1 (events 2020+ for CPI / NFP) | 2 | -1 (pre-FOMC) | 5 | equity-beta slices on ~25 days a year; next batch when a longer event calendar is assembled. |
| 14 | A29 | Bond term-spread / carry timing (KMPV; Cochrane-Piazzesi AER 2005) | summary | complete | slope predicts bond excess returns | CP OOS failures (-2) | rationale | -1 | 2 | 2 | -1 (TRENDSR carry) | 2 | rates-direction timing; likely positively correlated with bond trend in V11. |
| 15 | A23 | Crypto carry predicts crashes (Schmeling-Schrimpf-Todorov, BIS WP 1087, bis.org/publ/work1087.pdf) | summary | partial: high basis -> future crashes | carry > 10 %/yr, up to 60 %; high carry predicts price crashes | (academic but crypto-native: agent B lane) | rationale, replication | 3 | 2 | 1 | -1 (CARRY, RELX crowding overlay) | 5* | *as an **enhancer** for crypto trend (cut longs when basis / funding is extreme), not a stream. Overlaps the shadow crowding overlay; handed to agent B / next batch. |
| 16 | A31 | Same-calendar-month seasonality in futures (Heston-Sadka; Keloharju-Linnainmaa-Nyberg JF 2016) | snippet | partial | multi-asset seasonality | params (-1) | rationale, multi-asset | 1 | 2 | 0 | 0 (P26 deferred) | 3 | ~0 to trend; deferred to the strange-rule family with FDR control. |
| 17 | A08 | Futures short-term reversal (Wang-Yu 2004 via quantpedia / quantconnect.com/tutorials/strategy-library/short-term-reversal-with-futures) | summary | complete (needs open interest; return-only variant possible) | 1.42 Sharpe (implementation claim) | contradictory (weekly momentum in commodities, Kwon et al. 2020, strathprints.strath.ac.uk/id/eprint/70084) -1; weekly costs -1; no OOS -1 | rationale (liquidity provision), simple | -1 | 1 (no OI) | 2 | -1 (XSEQ / XSX reversal in equities, crypto) | 1 | would be **negative to trend** if real; literature disagrees on the sign in commodities. Next batch. |
| 18 | A13 | Trend that follows carry (Research Affiliates "Should Trend Follow Carry"; snippet) | snippet | incomplete | simple trend benefits from agreeing with carry | incomplete (-1) | rationale | 0 | 1 (carry from roll gaps only) | 1 | -1 | 1 | enhancer; needs futures curves we do not have. |
| 19 | A09 | Correlation-adjusted TSMOM (Baltas-Kosowski 2017, spiral.imperial.ac.uk/handle/10044/1/41472) | summary | complete | post-2008 TSMOM weakness explained by rising pairwise correlations; Yang-Zhang vol cuts turnover | | rationale, replication | 2 | 2 | 2 | -1 (V11 already uses a correlation IDM) | 5* | *high overlap with V11's own construction; an engine-level variant, not a new stream. Next batch as a V11 variant. |
| 20 | A10 | Volatility targeting (Harvey et al., JPM 2018, people.duke.edu/~charvey/Research/Published_Papers/P135_The_impact_of.pdf) | summary | complete | improves Sharpe of equities / credit; negligible for bonds, FX, commodities | | rationale, replication, robust | 4 | 2 | 2 | -1 (house rule; book vol target) | 7* | *already implemented at every level of Book v1b; the paper predicts no gain on a futures-trend book. Not a new test. |
| 21 | A12 | Time-series momentum / a century of trend (Moskowitz-Ooi-Pedersen JFE 2012; Hurst-Ooi-Pedersen JPM 2017, aqr.com/.../a-century-of-evidence-on-trend-following-investing) | summary | complete | trend profitable for 110 years; good in 8 of 10 crises | | all green | 6 | 2 | 2 | -1 (V11 is this) | 9* | *this is V11; listed only as the reason trend is the book's core. |
| 22 | A22 | Dash for cash (Etula-Rinne-Suominen-Vaittinen, RFS 2020, beta.aalto.fi/.../dashforcashpaper_final_complete.pdf) | summary | partial | returns low before month-end payment dates, high after (global) | | rationale, global | 2 | 2 | 2 | -1 (MEF, PX-TOM) | 5* | *overlaps MEF / turn-of-month; would duplicate the month-end bet. |
| 23 | A32 | Risk parity stock / bond (Asness-Frazzini-Pedersen, FAJ 2012) | snippet | complete | leverage-aversion premium | 2022 failure (-1) | rationale, replication | 2 | 2 | 2 | -1 (TRENDSR B2 60/40, FUNDX) | 5* | *long beta and long duration: a premium, not a complement; it lost with the 2022 inflation shock when trend earned. |
| 24 | A15 | Commodity skewness (Fernandez-Perez et al., JBF 2018, openaccess.city.ac.uk/id/eprint/17843) | summary | complete | long most-negative skew, short most-positive: significant | | rationale, replication | 2 | 2 | 1 | -1 (Carver skew S2; TRENDSR skew sleeve) | 4* | *tested as the TRENDSR skew sleeve; not repeated. |
| 25 | A14 | Basis-momentum (Boons-Prado, JF 2019, ideas.repec.org/a/bla/jfinan/v74y2019i1p239-279.html) | summary | complete | beats carry and momentum in commodities | | rationale, replication | 3 | 0 (needs F1 and F2 histories) | 2 | 0 | 5* | *untestable without second-nearby prices (Tardis-style or paid futures curves = user decision). |
| 26 | A25 | Tail hedging with puts (Israelov, "Pathetic Protection", JAI 2019; AQR JSI 2021, aqr.com/.../Tail-Risk-Hedging-Contrasting-Put-and-Trend-Strategies) | summary | complete | puts cost ~-7.4 %/yr and rarely cut drawdowns; trend is the cheaper hedge | | rationale, replication | 3 | 1 (BTC options yes, SPX no) | 2 | -1 (plan O9) | 5* | *the evidence argues against adding puts to a trend book; the crypto version stays as plan item O9. |
| 27 | A26 | Trend convexity (Dao et al., CFM, arXiv 1607.02410) | summary | none (explanatory) | trend P&L ~ long-term minus short-term realised variance | | rationale | 1 | 2 | 2 | 0 | n/a | explains why trend is a long straddle; implies short-vol streams are anti-complements. |
| 28 | A33 | Turning-point count as a trend-regime gate (Breaking Bad Trends, Fig. 1-2) | **read** | descriptive | yearly trend Sharpe falls with the number of turning points (R² 0.69, across years) | contemporaneous, not predictive (-1) | rationale | 0 | 2 | 1 | 0 | 3 | folded into A07. |
| 29 | A34 | Kelly / fractional Kelly / correlation-aware sizing (book allocators) | — | complete | — | | | 0 | 2 | 0 | -1 (BOOKX HRP / ERC / shrunk MV) | 1 | tested at the book level in BOOKX. |
| 30 | A28 | Currency momentum (Menkhoff et al. JFE 2012) | snippet | complete | | | | 2 | 2 | 2 | -1 (V11 FX trend) | 5* | *inside V11. |
| 31 | A35 | VIX futures roll (Simon-Campasano) | snippet | complete | | OOS decay (-2) | | -1 | 0 | 0 | -1 (S26 / P27, VIX2) | -2 | short vol: anti-complement. |
| 32 | A36 | Volatility-managed portfolios (Moreira-Muir; Cederburg critique) | snippet | complete | | OOS failure (-2) | | -1 | 2 | 0 | -1 (P14, H-VB1) | 0 | deduped. |
| 33 | A17 | Quality-minus-junk / defensive equity (AFP 2019) | snippet | complete | | | rationale, replication | 3 | 0 (no PIT global fundamentals) | 2 | -1 (FUNDX) | 4* | *untestable here. |
| 34 | A24 | Crypto common risk factors (Liu-Tsyvinski-Wu, JF 2022, nber.org/papers/w25882) | summary | complete | crypto market, size, momentum factors | | | 2 | 2 | 1 | -1 (XSEW, PORT) | 4* | *crypto-native (agent B); cross-sectional crypto momentum already failed net of fees (XSEW). |

\* = the score is not the reason for the decision; the note says why.

## Dedupe against what we already tested

| candidate | earlier test |
|---|---|
| A01 FX carry, A29 bond carry, A13 trend-follows-carry | TRENDSR carry sleeve (roll-gap carry, all 46 markets): it lowered the composite (V12 0.47 vs V11 0.57). **A01 differs**: it uses actual short-rate differentials (OECD 3-month rates), not roll gaps, and only FX. |
| A07 dynamic trend, A09, A12 | V11 (EWMAC 16/64..64/256 + XS 256d), TRENDSR V1 (lookbacks x0.5: worse), WS16 / TRB / XTA crypto trend. A07 is a state-dependent blend, not a speed change. |
| A05 Treasury month-end, A22 dash for cash | MEF (H-IN1-27, month-end equity / bond relative flows; bond leg conditional), PX-TOM (turn of the month on crypto perps). A05 is unconditional long duration over the last days. |
| A06 FOMC cycle, A19 | pre-FOMC drift (H-IN1-29, 24 h before the decision); FOMCBASE (intraday press-conference text). A06 is the 7-week cycle. |
| A08 reversal | XSEQ (equity 1-week reversal), XSX / RELX (crypto within-sector reversal). |
| A10, A36 | house vol-standardisation; H-VB1 (registered, never run); Book v1b vol target. |
| A15 skew | TRENDSR skew sleeve, Carver skew S2. |
| A23, A24 | CARRY, RELX crowding, XSEW, PORT. |
| A25, A35 | OPTX, VOLX, VIX2, plan O9. |
| A34 | BOOKX allocators. |

## Part B: the test batch (selection made before any statistic)

Chosen by rank, testability with data on disk plus two tiny public downloads, and diversity of mechanism (two premia that should be negative to trend, two flow calendars, one central-bank calendar, one leverage premium, one trend enhancer):

| family | candidates | why |
|---|---|---|
| **FVAL** | A03 | rank 1; the textbook complement to momentum |
| **FXC** | A01 + A02 | rank 2-3; true rate differentials, distinct from the failed roll-gap carry |
| **BABF** | A16 | rank 4; a premium unrelated to trend |
| **TAUC** | A04 | rank 5; flow calendar with 15+ post-publication years |
| **TME** | A05 | rank 6; flow calendar; its overlap with MEF is measured |
| **DYNT** | A07 | the one published enhancer aimed at V11's weak spot |
| **FOMCC** | A06 | low score but a pure post-publication test (our dates start 2017), cheap |

Not tested now (next batch, in order): A20 OpEx week, A11 book-level stop-loss on V11 history, A19 announcement days (needs a longer calendar), A08 futures reversal, A09 as a V11 engine variant. Data decisions for the user: futures curve histories (second-nearby prices) would unlock A14 basis-momentum, A13 and true commodity carry.

Downloads (documented in `data/raw/ext/compa/manifest.json`, 0.2 MB in total): OECD 3-month interbank rates for 9 currencies plus ESTR and SONIA (FRED CSV), US Treasury coupon auction results 1979-2026-10 (fiscaldata.treasury.gov API).
