# IDEATION-10 2026-12-29j: TradFi perps under the crypto-built risk machinery, funding in the trend book's R, the day's microstructure survivors on new books, and the house sigma per coin (charter v3)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). Section 7 lists 12 exact checks (D-ids) that need no prior. Three ideas were closed by the pilot (section 5).

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - research/reports/meta3_2026-12-29.md (charter v3 caps; PS-1, TW-1, IP-1, RB-1, SC-1, AC-1), meta_2026-12-26.md and meta2_2026-12-27.md (exhausted list);
  - research/PIPELINE.md at origin/main 0f5dd52 (queue, forward reads, 'Done recently' for 2026-12-29);
  - the nine earlier ideation files research/ideation/2026-12-29{,b..i}_candidates.md and their CSVs (no candidate repeated; the closest earlier ids are named in each spec; earlier candidates never launched are listed, not re-specified, in section 5);
  - today's reports: liqgate, liqmap, liqcost, xvtf, sentaud, infraud, optrec, stoptape, stoptail, markstop, costaud, pktaud, readaud, gateaud, dchk9 (with premises and D-check reports), plus the survivor sections of tailx, fcap, fix, repl, untested2, xvrep and v1cfwd; the results file and registry at origin/main.
- **Live code read (comparators):**
  - gates: src/ai_trader/live/gates.py:1-56 (D2 / D3 design), :67-73 (D2: CPI / NFP / FOMC, PRE 5 min, POST 30 min, MIN_STOP_SIGMA 2.0, flag bars 1h / 4h), :79-93 (D3 constants, POOL, PROXY = BTCUSDT), :141-158 (release_flag_bars), :185-211 (release marks +5..+30 min), :505-556 (jump_states: pool from own flow; proxies only for symbols with liquidation prints); crates/at-risk/src/live.rs:304-320 (a symbol the gates file does not list reads GATE_FALLBACK_SYMBOL = BTCUSDT; GATE_MIN_STOP_SIGMA 2.0);
  - trend R: src/ai_trader/agent/trend_sleeves.py:304-310 (net_r: maker / taker, peg slip, no funding term); DCHK-5 D-PB-1 (no funding anywhere in paper or stream R; H-WS10-4's historical figure about 0.037 R per trend trade);
  - desk cards: src/ai_trader/live/players.py:1-12, :26-32 (PATTERN_RULES), :97-106 (liquidations: raw rows, no coverage mask), :137-178 (pattern words); src/ai_trader/desk/tape.py:190-243 (the players read on bulk inputs); src/ai_trader/desk/xs.py:1-60 (conventions, FLAG_RULES basis_abs_bp 25), :337-357 (v3_context: printed vol_1h / vol_4h q50 / q90 and rel ACI80 bands from data/journal/live_xs_v3); src/ai_trader/desk/geometry.py:14-17, :37-41 (liq_map: LIQ_LEVERAGE 10 / 25 / 50, LIQ_MMR 0.005 for every symbol);
  - cost and sessions: src/ai_trader/research/costaud/premise.py:118-140 (session_of: weekend, us_cash 09:30-16:00 ET, extended, closed_weekday).
- **Two light pilots** under the governor (`--mb 800 --slots light --threads 1 --name ideation10`, rc 0; the first one peaked at 784 MB on a DISTINCT over the liquidation table, which is why the exact-check block below asks for 600 MB and streams). They returned counts, ranges and hashes only. No outcome statistic of any candidate was computed.
  - **instruments**: linear symbol types: crypto 572, stock 260, innovation 114, ETF 71, commodity 8, forex 4 (342 TradFi). max_leverage of the latest row: 5x (31 symbols), 10x (15), 12.5x (33), 20x (147), 25x (489), 50x (191), 75x (87), 100x (27), 125-150x (6). geometry.py uses one maintenance margin (0.5 %) for all of them.
  - **TradFi data on disk**: lake last 1h bars for 37 TradFi perps (14 since 2026-03-09..06-15: XAU, XAG, CL, TSLA, INTC, GOOGL, AAPL, MSTR, NVDA, MU, QQQ, BZ, SOXL, SPCX, 5,097-7,456 bars each; 23 since 2026-11-05, about 1,653 bars each); index 1h bars for the same 14 (plus BTC, ETH, PAXG, XAUT); mark 1h bars for 92 symbols from 2026-10-01; 36 TradFi perps in flow_3s (2026-12-28); 23,652 distinct TradFi liquidation prints on 37 symbols since 11-08 (SOXL 9,622, XAU 4,306, NVDA 3,257, XAG 1,427, CL 689, MSTR 568, MU 517, SPCX 511, TSLA 296).
  - **liquidations**: 639,706 rows, 492,032 distinct prints (23 % duplicate rows). Per symbol-second: 193,258 seconds with one print, 28,104 with two, 10,555 with three, and a tail past 60 prints in one second. Per symbol-millisecond: 478,911 single, 5,868 double. The millisecond-of-second deciles hold 47,825..49,178 prints each (flat).
  - **flow_3s**: linear 238 symbols on 12-28; spot 20 symbols (AAVE, BEAM, BNB, BTC, DOGE, ENA, ETH, HYPE, LINK, LIT, NEAR, PEPE, PUMP, SOL, SUI, TRUMP, UNI, WLD, XAUT, XRP), 52 lake dates 11-07..12-29 and 50 archived; 18 of the spot symbols have a linear perp in flow (H-RV4's pairs). No inverse category.
  - **bars**: Bybit 5m only for BTC (2020-04..2026-09-27); 15m 2 symbols; Binance lake 1m 1 symbol. data/research/relx/binance_klines_1m: 180 symbols, 532 yearly files, BTC 2021-01-01 .. 2026-12-28 (3,150,720 minutes). casclong/by1h (the BY1H panel, 624 perps): 775 files.
  - **events.parquet**: cpi 95 / nfp 95 (all 08:30 ET), fomc 87 (all 14:00 ET), 2020..2027-12. 2021-01..2026-06: cpi 65, nfp 65, fomc 44. 2026-07-01..12-28: 6 / 6 / 4. In the flow window (11-07..12-28): 2 / 1 / 1.
  - **journals**: live_xs_v3 854 hourly lines, 2026-11-15 14:03 .. 12-29 19:03, 23 tokens per line, vol heads 'har' and 'v3' for 1h and 4h; live_xs_v4 1,804 lines; live_nn 3,344; sigma_shadow 18,836.
  - **xvenue journal**: 44 day files 11-15..12-29, 11 coins (BTC, ETH, SOL, XRP, DOGE, SUI, HYPE, ZEC, KAVA, SOPH, RARE) at about 54,370 minute rows each; venues bn, bs, by, cb, db, hl, ok, up; per-row Bybit funding / index / mark / mid / OI, Coinbase and Korea premia, lead scores and alerts ('div:<coin>:<venue>' divergence and 'prem:<coin>:...' premium alerts, about 900-1,200 each for the most frequent keys).
  - **PKTAUD trend trades** (data/research/pktaud/er_trades.parquet): 4,941 WS16 stream trades, 23 coins, entries 2020-04-24 .. 2026-12-27, median holding 99 h. Lake funding: 92 symbols, 2020-03-25 .. 2026-12-29, 173,344 settlements.
  - **ls_ratio**: 4h for 23 symbols 2021-08 .. 2026-12-29 12:00; 1h for 1 symbol from 2026-10-01. Binance metrics_5m: 180 symbols.
  - **disk**: 31.46 GB free (decimal).
  - sha256[:16] of the pinned comparators: gates.py 7b1fa65be5a4daa5, players.py e3e8ef8a5f2e38da, xs.py 3a11d099ec362003, geometry.py 3d2379510731e12e, trend_sleeves.py 8f942fc98a493223, at-risk live.rs 7e6255bf1748e9a3, tape.py c01be1abd7dfd399, risk.yaml eaf6db4b90207623, fees.yaml eb6eb5287a15e211, repl2/common.py 92cfc58cc39e19fa, flow_anomaly.py dd4d36ada03c5359.
- **Seen before writing (disclosed):** every verdict listed in the reports above; D-PB-1's 0.037 R per trend trade (H-WS10-4); D-UPD-1's kline-vs-trade range mismatch (4.9 % of 1h bars, mostly TradFi); MEC-LQPX's 45-49 bp median offset; the pilot counts. No TradFi, sigma, funding-R, spot-OFI, cross-venue or release-window outcome was computed.
- Files: this report and `research/ideation/2026-12-29j_candidates_top20.csv` (round 9's columns).

## 0. Summary

- **Raw ideas screened: 87.** 20 are specified candidates (section 6). 12 are exact checks (section 7). 3 were closed by the pilot.

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| D | exact check: a bug, a count, a replay or a mechanics count (section 7) | 12 |
| DUP | registered id, running programme, forward read, queued item or an earlier round's candidate | 14 |
| LOW | no decision would use the answer | 11 |
| VAR | folded into a kept candidate as an arm | 8 |
| EXH | on the exhausted list | 8 |
| POW | underpowered on the data on disk | 6 |
| DATA | needs a download, a recorder or a collector change (section 9) | 5 |
| CLOSED | checked by the pilot: no issue | 3 |

- **Seven programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-9). '(uncapped)' uses analyst / 3 without the v3 kind caps.

| # | programme | primary | prior | candidates | prior sum | power-weighted | programme EIV | (uncapped) |
|---|---|---|---|---|---|---|---|---|
| 1 | **TFRISK**: TradFi perps under the crypto-built sigma, correlation and jump gate | AUD-SIG-TFSESS | 0.233 | 4 | 0.78 | 0.53 | **1.05** | 1.05 |
| 2 | **MICROREP**: H-AS1 and H-RV4 on new books (spot, mid / illiquid perps, six more venues) and two RV traits | REP-AS1-SPOT | 0.200 | 5 | 0.88 | 0.72 | **0.88** | 0.93 |
| 3 | **V1CCOST**: funding inside the trend book's R and the engine's E[R] | AUD-ER-FUND | 0.250 | 2 | 0.38 | 0.31 | **0.80** | 0.80 |
| 4 | **SIGAUD**: the house sigma per coin and the printed v3 vol bands | TRT-SIGBIAS | 0.150 | 3 | 0.40 | 0.32 | **0.48** | 0.52 |
| 5 | **TFREP**: the day's survivors on TradFi perps (H-AS1, H-REP-WS05-10-NP, MEC-LQPX) and the US-open stop tail | REP-AS1-TF | 0.167 | 4 | 0.62 | 0.39 | **0.43** | 0.50 |
| 6 | **D2GATE**: the release gate's 30-minute window | AUD-D2-TAIL | 0.117 | 1 | 0.12 | 0.07 | **0.22** | 0.22 |
| 7 | **LQFOLLOW**: the liquidation map's flat maintenance margin | AUD-LQMAP-MMR | 0.100 | 1 | 0.10 | 0.06 | **0.10** | 0.10 |

Plus 12 exact checks in section 7. They have no prior and no EIV. Four of them are premise steps for TFRISK and V1CCOST and should run first.

- **What the screen found before any test:**
  1. **TradFi perps read BTC's jump state.** `atx live` gives any symbol the gates file does not list the state of GATE_FALLBACK_SYMBOL = BTCUSDT (at-risk live.rs:312-320). gates.py writes own states only for the 23-coin pool and proxies only for symbols with recent liquidation prints (gates.py:543-556). So gold, oil, index ETFs and single stocks refuse stops under 2 sigma whenever BTC's Hawkes state is elevated (about 12 % of 5m bins in D3X's counts), and are free when it is not. Every replication of the fallback so far (H-REP-D3PX-BN, H-REP-D3SE-BN, D3X) was on crypto perps. Nothing has tested it on TradFi (AUD-D3-TFPX).
  2. **The house sigma, the same-bet correlation and the stop-range estimator were all built on 24/7 crypto bars and are applied unchanged to 342 TradFi perps.** A 1h sigma pooled over cash, extended, closed and weekend hours must under-state cash-hour moves and over-state closed-hour ones. A 30-day 1h correlation that includes flat closed hours must under-state the co-movement of crypto equities with BTC. D-UPD-1 already found the TradFi kline ranges wider than the trades (AUD-SIG-TFSESS, AUD-CORR-TF, AUD-SIGRANGE-TF).
  3. **The trend book's R has no funding in it, and the entry threshold sits exactly on the prior.** net_r has no funding term (trend_sleeves.py:304-310; D-PB-1). H-WS10-4 put funding at about 0.037 R per trend trade. PKTAUD found PRIOR_NET_R = 0.10 equal to the live minimum E[R] of 0.10. A funding drag of that size would move every trend entry below the minimum. Nothing has measured it under registration on the 4,941 WS16 trades (AUD-ER-FUND).
  4. **H-AS1 and H-RV4 were measured on 20 Tier-A perps and 18-20 perp-spot pairs only.** The flow collector also records 20 spot books, 200+ mid and illiquid perps and 36 TradFi perps, and the xvenue tape holds 11 coins on 8 venues at 1-minute resolution for 44 days. These are the cheapest replications of the day's two mechanical survivors (REP-AS1-SPOT, REP-AS1-MID, REP-AS1-TF, REP-RV4-XV7).
  5. **The pilot closed one liquidation worry.** Bybit's allLiquidation stream is not throttled to one print per symbol per second: 28,104 symbol-seconds carry two prints and some carry more than 60, and the millisecond-of-second deciles are flat. So LIQMAP's 20x overstatement is not a one-per-second sampling artefact. Other under-reporting is still unmeasurable.
  6. **The release calendar is DST-correct.** All 190 CPI and NFP rows sit at 08:30 ET and all 87 FOMC rows at 14:00 ET in New York time. The D2 window is placed right.
- **Recommended first three** (section 8):
  1. **The exact-check block** D-TF-SIGFN, D-TF-FALLBACK, D-TF-CORR, D-ER-FUNDSIGN, D-LQPX-MMR, D-PLY-LIQ (light, under an hour). The first four are the PS-1(a) comparator steps of TFRISK and V1CCOST.
  2. **TFRISK** (premise D-TFRISK-P, then AUD-SIG-TFSESS, AUD-CORR-TF, AUD-D3-TFPX, AUD-SIGRANGE-TF). It audits four live numbers on an asset class they were never fitted on, and it is light (1h bars and flow_1m).
  3. **V1CCOST** (premise D-V1CCOST-P, then AUD-ER-FUND, TRT-TRENDFUND). One light run on 4,941 trades and the lake funding table, with a two-segment split at the knowledge cutoff.
- **Expected yield, honestly.**
  - The 20 priors sum to **3.28**; weighted by judged power, **2.39**.
  - META3 found two-segment measurement claims 2.7x optimistic and every kind other than incremental conditioners about right (0.9x). This round has no incremental conditioner, no XS characteristic and no monetisation. Read it as **3-5 strict supports**, mostly near-mechanical: AUD-ER-FUND (H-WS10-4 already saw the number), AUD-SIG-TFSESS (the session pattern of US equities is a known fact; the question is its size against the house sigma), REP-LQPX-TF, REP-AS1-SPOT / -MID and REP-RV4-XV7.
  - Seven candidates are two-segment (split at research.knowledge_cutoff 2026-07-01): AUD-ER-FUND, TRT-TRENDFUND, TRT-SIGBIAS, AUD-SIG-YOUNG, AUD-D2-TAIL, and the TradFi sigma pair (AUD-SIG-TFSESS, AUD-SIGRANGE-TF), whose Part A (March-June 2026) is before the cutoff. The flow-based ones are clean-holdout-only on one Nov-Dec regime with an internal split.
  - No candidate is a trade, a book overlay, a weekly XS characteristic or an 'X beyond Y's history' forecast.

## 1. Charter v3, and how this screen applies it

| v3 element | how this screen applies it |
|---|---|
| Kind caps (audit 0.30, replication 0.20, trait 0.15, mechanical 0.10, own structural vs alternative 0.10, event / overlay / post hoc 0.03, 'X beyond Y's history' 0.02) | Prior = min(analyst / 3, cap). Kinds kept: desk audits (7), replications of survivors (6), per-asset traits (4), mechanical (1), own structural vs alternative (2). Nothing at 0.02 or 0.03 survived the screen |
| PS-1 premise step | Each programme's D-P step reproduces its comparator before registration:<br>- TFRISK: the live sigma function on 3 TradFi symbol-days (D-TF-SIGFN), corr_cache values for 3 TradFi symbols (D-TF-CORR), the gates.json fallback path on 3 archived TradFi intents (D-TF-FALLBACK), D-UPD-1's mismatch count rebuilt;<br>- V1CCOST: net_r on 3 trades equal to PKTAUD's er_trades row; H-WS10-4's 0.037 R rebuilt; funding sign convention (D-ER-FUNDSIGN);<br>- MICROREP: H-AS1's frozen markout reproduced on its own Tier-A sample (COSTAUD did: +0.436 / +0.441 bp); H-RV4's closure on its 20 pairs; the xvenue mid joins checked by price scale per venue (Upbit via usdt_krw);<br>- SIGAUD: the house sigma rebuilt on 3 BY1H coin-days; the printed v3 q90 equal to the journal line for 3 xs.json snapshots;<br>- TFREP: as MICROREP plus LIQGATE's cluster-minute definition on 3 TradFi symbol-days; MEC-LQPX's offset code on 3 TradFi symbol-days; STOPTAPE's TradFi event set count;<br>- D2GATE: the gates.py release-window replay equal to gates_cache on the four flow-window releases; WS05's Lee-Mykland flags on Binance 1m equal to REPL-2's on 3 coin-days;<br>- LQFOLLOW: LIQMAP's replay (2,114 / 2,114 printed maps) and REP-LQ4F's +0.789 rebuilt |
| PS-1 proxy rule (b) | Named proxies and what a failed check decides: index 1h ranges for the external truth of TradFi ranges (AUD-SIGRANGE-TF: if index bars are themselves sparse off-hours, report off-hours as void); 1-minute xvenue mids for H-RV4's 3 s basis (REP-RV4-XV7: closure is measured at 1 minute, pre-stated as a lower-resolution replication); max_leverage-implied MMR for Bybit's tier-1 MMR (AUD-LQMAP-MMR: D-LQPX-MMR decides) |
| PS-1 mechanics (c) | Sessions from costaud.premise.session_of (NYSE holidays and early closes). Collector downtime masked as unknown (flow_anomaly.py:258-261 and INFRAUD's connection-wide mask before 11-28). Funding settlements counted in (entry, exit] at each settlement's own interval |
| PS-1 metric sanity (d) | Ratios of variances use log ratios with a floor (r^2 + (0.1 sigma)^2); funding in R uses net_r's own denominator; shares report their n; no ratio has a near-zero denominator without a floor stated here |
| TW-1 | Nothing is tuned. Every threshold (|OFI z| >= 2, 3 MAD and 5 bp, 4.30 LM, 0.7 correlation, 30 / 90 min, w = n / (n + 168)) is fixed here or inherited from the frozen parent |
| IP-1 | Later reads where holdout power is below 0.5: REP-AS1-TF-L and REP-WS05-10-TF-L (Jan-Feb flow and liquidations); AUD-D2-TAIL-L (2027-01..06 releases); AUD-CORR-TF-L (Jan-Feb 1h bars); AUD-XSV3-Q90-L (Jan-Feb journal); MEC-TFOPEN-SLIP-L (if a TradFi tape extraction runs in January) |
| RB-1 | Each run refuses to start until its D-P output exists with every check passed |
| SC-1 | None is a trading claim: `tier3a_eligible: false`, `tier3a: false` |
| AC-1 | This file was committed on a fetched base with one captured BASE, a push without force and compare-and-swap on local main |
| Exhausted list | Option monetisation, incremental conditioners (DVOL percentile, COT or macro for TradFi vol), clock rules (funding-settlement timing), RV trades, direction from tape labels and Coinbase / Korea premia as predictors were screened out (EXH) |
| Principle 1 (LLM never backtested) | No candidate scores an LLM decision. AUD-XSV3-Q90 audits a deterministic model's printed band, not the decisions that read it |

## 2. Data inventory (what these candidates read; nothing new is downloaded)

| dataset | location | verified today | consequence |
|---|---|---|---|
| TradFi 1h bars | lake bars bybit last / index / mark 1h | last: 37 TradFi (14 since Mar-Jun 2026); index: the same 14; mark: 92 symbols from 10-01 | TFRISK. Part A (Mar-Jun, before the cutoff) has 14 symbols; Part B has up to 37 |
| flow_3s / flow_1m | lake (Dec) and data/archive/flow_3s (Nov, sha-verified) | linear 238, spot 20, TradFi 36 symbols | MICROREP, TFREP, AUD-D3-TFPX. Read per day; dead books (CORZ, MARA) excluded as COSTAUD did |
| Liquidations | lake `liquidations` | 492,032 distinct prints; TradFi 23,652 on 37 symbols | REP-WS05-10-TF, REP-LQPX-TF, AUD-LQMAP-MMR. Dedupe and coverage mask mandatory |
| WS16 trend trades | data/research/pktaud/er_trades.parquet | 4,941 trades, 23 coins, 2020-04..2026-12, median hold 99 h | AUD-ER-FUND |
| Funding | lake funding (92 symbols, 2020-03..2026-12); altwk / allperp funding for the broad panel | 173,344 settlements in the lake | AUD-ER-FUND, TRT-TRENDFUND |
| BY1H panel | data/research/casclong/by1h (624 perps, 2024-12..) and allperp kline_1d | TAILX built it (8.79 M bars, 99.7 % valid) | TRT-SIGBIAS, AUD-SIG-YOUNG, TRT-TRENDFUND |
| Binance 1m klines | data/research/relx/binance_klines_1m | 180 symbols, BTC 2021-01-01..2026-12-28 | AUD-D2-TAIL |
| Release calendar | data/research/news/events/events.parquet | CPI / NFP 08:30 ET, FOMC 14:00 ET; 174 releases 2021-01..2026-06, 16 in 2026-07..12 | AUD-D2-TAIL |
| xvenue journal | data/journal/xvenue (44 days) | 11 coins x 8 venues, 1-minute rows | REP-RV4-XV7, TRT-RV4HL |
| xs v3 journal | data/journal/live_xs_v3 | 854 hourly lines, 23 tokens | AUD-XSV3-Q90 |
| Desk snapshot archive | research/desk/<date>/<HHMM>/ | xs.json (basis_bp per token) mostly 12-06..12-29 | TRT-BASISSD |
| ms-tape stop events | data/research/mstape (STOPTAPE's TradFi arm: 27 perps) | per-event S with trigger time | MEC-TFOPEN-SLIP |
| gates cache | data/live/gates_cache | live BTC D3 states (GATEAUD reproduced 18 / 18) | AUD-D3-TFPX |
| BTC D3 states | data/research/d3x/btc_state.parquet | 627,264 5m bins (IS, HO, 2021) | AUD-D3-TFPX fallback where the cache is missing; AUD-D2-TAIL's 'already elevated' arm |

## 3. Method

- **Generation.**
  1. For each number a live path or the desk acts on (stop sigma, same-bet correlation, D2 / D3 gates, E[R], printed bands and flags): which universe was it fitted or validated on, and which universe does it run on? Where those differ, an audit.
  2. For each of the day's survivors (H-AS1, H-RV4, H-REP-WS05-10-NP, MEC-LQPX, H-TAILX-1, H-FCAP-2, H-FIX-5, TRT-LQBURST) and the REP-WICK-TF-X contradiction: which data on disk is a new universe for it?
  3. For the surviving book v1c: which cost is missing from its R?
  4. For every journal and table the pilot listed: is there a number in it nobody has scored?
- **Screens, in order:** a live or desk decision uses the answer; novelty against the registry, the ledger, PIPELINE and rounds 1-9; the exhausted list; a measurable truth on disk; power; look-ahead; then prior and EIV.
- **Prior:** min(analyst / 3, v3 kind cap). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-9.
- **Statistics (house rules):** log returns, sigma-scaled; variance ratios as log ratios with a floor; Student-t / Lee-Mykland jump conventions from WS05; symbol-day or day clusters, release clusters for D2; two segments split at 2026-07-01 where the data allow, otherwise Part A / Part B on post-cutoff data (one regime, disclosed); Holm within a candidate's arms; Sidak / DSR at `ledger.n_trials(family)` as the harsh reading; TOST for null claims at margins fixed here; MDE = 2.49 x SE (one-sided 5 %, 80 % power).
- **Where a number has an exact answer it is a D-check, not a hypothesis.** Which function a live path calls, which symbols fall back, sign conventions and replays are exact.

## 4. The numbers TradFi perps inherit from crypto, laid out

| number | where it acts | fitted / validated on | what differs on TradFi | candidate / check |
|---|---|---|---|---|
| house stop sigma (1h robust sigma, per bar of the horizon) | every stop distance; the 2-sigma floors of D2 / D3; max_loss sizing | 24/7 crypto bars (H-SIGMA, MODELRISK, TAILX) | four sessions with different variance; weekend and holiday flat bars | AUD-SIG-TFSESS, D-TF-SIGFN |
| range input of the sigma (1h kline high / low) | the range estimator behind the in-force stop sigma | crypto klines | kline extremes beyond the trades on TradFi (D-UPD-1: IWM 242, SMH 230, XLE 216 bars) | AUD-SIGRANGE-TF |
| same-bet rule (30-day 1h correlation to BTC > 0.7) | corr_cache.json, read by `atx live` | crypto perps (AUD-CORR, AUD-SECT) | flat closed hours deflate correlation | AUD-CORR-TF, D-TF-CORR |
| D3 jump gate | 2-sigma stop floor while elevated | 23-coin pool; BTC fallback replicated on Binance crypto perps | TradFi perps read BTCUSDT's state | AUD-D3-TFPX, D-TF-FALLBACK |
| D2 release gate | 2-sigma stop floor from release -5 to +30 min | BTC 5m before 2026-07 (WS05) | 08:30 ET releases land in the stocks' pre-market | D-TF-D2; POW for a TradFi test (4 releases with flow) |
| tier stop budgets and slippage | max_loss, E[R] | venue rank across all perps | session-driven tails at the open | MEC-TFOPEN-SLIP (STOPTAPE measured the session means) |

## 5. Screening results

- **D (12 raw ideas).** Section 7.
- **DUP (14):**
  - per-coin adverse selection as a trait (MICRO: Spearman 0.77; L2-MKH);
  - the OFI sign-flip horizon (H-FWDREG-OFI5 forward);
  - per-coin hour-of-day sigma profiles (REP-HOD-X, AUD-HOD-4H);
  - per-coin weekend factors (H-TRT-WKND contradicts);
  - the sigma shadow against the in-force sigma (H-SIGMA forward reads);
  - xs_v4 skill (H-XS4 forward);
  - the TradFi stop trigger, mark vs last (queue 9; MEC-MARKTRADFI);
  - TradFi cost per symbol and tier (COSTAUD, H-AUD-TIERFLAP);
  - stop slip inside cascades (MEC-LQ-STOPSLIP-L);
  - the 1h vs 4h label mismatch (REP-REG2-X);
  - option OI per expiry and max pain (DESKFIX-6, H-GEOM-7);
  - liquidation duplicate rows in the tape and gate readers (DCHK-9, LIQGATE premise);
  - the weekend MM calm gate (AUD-WKM, the wkmm forward reads);
  - **earlier rounds' candidates that were specified but never launched** (not re-specified here; the desk can still pick them): AUD-D3FS, AUD-LATCOST, AUD-PEGT, COST-SESS, REP-D3SE-XV (rounds 5-6), TAILX-2, TAILX-5, SCALE-3, NEWL-1, TICK-1 (rounds 2-3).
- **LOW (11):** per-tier liquidation gamma from LIQGATE's turnover terciles (post hoc; the -L reads exist); the LQBURST-to-RR link (post hoc); a filtered TAILX-BN re-test on the same data (post hoc, 0.03); volume-profile POC / value area as levels (E12, R-PX-10 not S/R); ATR vs sigma distances in geometry (display only); the scalp_kava shadow journal (3 days); Deribit's 08:00 two-sidedness at expiry (no decision); Binance account long / short ratios as a trait (no decision); the players card's 'new longs' wording against account ratios (accounts, not size: a weak truth); the updater's 54-283 s write lag (no reader depends on it); funding-interval switches on TradFi perps (none seen).
- **VAR (8):** xvenue divergence alerts (an arm of REP-RV4-XV7, pending D-XV-CONS); the robust sigma's under-forecast of jumpy coins (an arm of TRT-SIGBIAS); the illiquid tier (an arm of REP-AS1-MID); per-symbol session ratios (an arm of AUD-SIG-TFSESS); the printed rel ACI80 bands (an arm of AUD-XSV3-Q90); long vs short funding drag (an arm of AUD-ER-FUND); BTC / ETH last vs index ranges (the crypto arm of AUD-SIGRANGE-TF); the Upbit KRW leg (an arm of REP-RV4-XV7).
- **EXH (8):** the DVOL percentile 'implied vol high' as a vol conditioner (incremental, 0.02); tape CVD / taker labels for direction (near-martingale); peg fill by touch imbalance (H-F5: never wait for a supportive book; a conditioner); H-RV4 spikes as a trade (E10, below one spread); the variance premium on the irreplaceable option history (E3); Coinbase and Korea premia from the xvenue tape as predictors (Upbit premium; H-CB-F1 forward); funding-settlement timing of trend entries (E1); COT or macro for TradFi perps' vol (incremental).
- **POW (6):** H-TAILX-1 on TradFi perps (14 symbols with six months of 1h bars); H-FCAP-2 on TradFi funding (14 symbols, 9 months); D2 on TradFi perps (4 releases inside the flow window); spread and depth at releases (4 releases with flow_3s); H-AS1 on peg decisions that follow an extreme OFI candle (rare at hh:09 / hh:39); TRT-LQBURST on TradFi (37 symbols, few clusters outside SOXL, XAU, NVDA).
- **DATA (5):** H-RV4 on more perp-spot pairs (the collector records 20 spot books, all already H-RV4's pairs); D2 for PPI / PCE / retail sales / GDP (no release-minute calendar on disk); REP-WICK-TF-X against Bybit's own TradFi index at 1 minute (no 1m index or mark klines); H-AUD-FREAD on OKX / Hyperliquid funding (no settled funding on disk); the futures sleeve's roll cost (second nearby is paid data).
- **CLOSED by the pilot (3):**
  - liquidation stream throttling: not throttled (28,104 symbol-seconds with two prints, a tail past 60; flat millisecond deciles);
  - D2 calendar DST: every CPI / NFP at 08:30 ET and every FOMC at 14:00 ET in New York time;
  - the players card's account ratio going stale: the 4h ls_ratio table is fresh to 12-29 12:00 for 23 symbols, inside the card's 12 h rule.

## 6. Full specifications, top 20 (ranked by EIV)

| rank | id | programme | kind | prior | V | F | L | EIV | judged power |
|---|---|---|---|---|---|---|---|---|---|
| 1 | AUD-ER-FUND | V1CCOST | desk audit | 0.250 | 3 | 0.9 | 1.5 | 0.705 | 0.90 |
| 2 | AUD-SIG-TFSESS | TFRISK | desk audit | 0.233 | 2.5 | 0.85 | 2 | 0.535 | 0.85 |
| 3 | REP-AS1-SPOT | MICROREP | replication | 0.200 | 2 | 0.9 | 2 | 0.400 | 0.90 |
| 4 | AUD-CORR-TF | TFRISK | desk audit | 0.183 | 2.5 | 0.8 | 1.5 | 0.396 | 0.60 |
| 5 | REP-AS1-MID | MICROREP | replication | 0.200 | 2 | 0.9 | 1.5 | 0.390 | 0.90 |
| 6 | AUD-D3-TFPX | TFRISK | desk audit | 0.200 | 2 | 0.8 | 2 | 0.360 | 0.60 |
| 7 | TRT-SIGBIAS | SIGAUD | per-coin trait | 0.150 | 2 | 0.85 | 2 | 0.295 | 0.90 |
| 8 | REP-RV4-XV7 | MICROREP | replication | 0.200 | 1.5 | 0.85 | 1.5 | 0.285 | 0.85 |
| 9 | AUD-SIGRANGE-TF | TFRISK | desk audit | 0.167 | 2 | 0.75 | 1.5 | 0.280 | 0.60 |
| 10 | AUD-XSV3-Q90 | SIGAUD | desk audit | 0.150 | 1.5 | 0.9 | 1.5 | 0.232 | 0.85 |
| 11 | REP-AS1-TF | TFREP | replication | 0.167 | 1.5 | 0.8 | 1.5 | 0.230 | 0.60 |
| 12 | AUD-D2-TAIL | D2GATE | desk audit | 0.117 | 2 | 0.75 | 2 | 0.216 | 0.60 (IS) / 0.25 (HO) |
| 13 | TRT-TRENDFUND | V1CCOST | per-coin trait | 0.133 | 1.5 | 0.8 | 1 | 0.180 | 0.60 |
| 14 | REP-WS05-10-TF | TFREP | replication | 0.150 | 1.5 | 0.6 | 1.5 | 0.165 | 0.40 |
| 15 | TRT-BASISSD | MICROREP | per-coin trait | 0.150 | 1 | 0.85 | 1 | 0.147 | 0.80 |
| 16 | AUD-SIG-YOUNG | SIGAUD | own structural vs alternative | 0.100 | 1.5 | 0.75 | 1 | 0.133 | 0.60 |
| 17 | TRT-RV4HL | MICROREP | per-pair trait | 0.133 | 1 | 0.8 | 1 | 0.126 | 0.50 |
| 18 | MEC-TFOPEN-SLIP | TFREP | mechanical | 0.100 | 1.5 | 0.7 | 1 | 0.125 | 0.50 |
| 19 | REP-LQPX-TF | TFREP | replication | 0.200 | 0.5 | 0.9 | 0.5 | 0.100 | 0.90 |
| 20 | AUD-LQMAP-MMR | LQFOLLOW | own structural vs alternative | 0.100 | 1 | 0.8 | 1 | 0.100 | 0.60 |

Families are registry `family` labels mapped to research/ledger/trials.yaml by its regexes: DESKAUD, TRAIT, jumps -> FORECAST; the H-AS1 and H-RV4 replications take their parents' families; xv_gap -> RV.

---

### 1. AUD-ER-FUND (V1CCOST primary): how much funding does a trend trade pay, in R?

- **Claim.** The WS16 trend stream's trades pay funding worth at least 0.02 R per trade on average, which the stream R, the paper R and the engine's E[R] prior all leave out.
- **H0 / H1.** mean funding cost in R <= 0 / > 0 with a one-sided 95 % lower bound above 0 and a point estimate >= 0.02 R, in both segments. Cost is positive when the position paid.
- **Comparator.** trend_sleeves.py:304-310 (net_r: fees and peg slip only; denominator |entry - stop| + entry x round-trip cost); PRIOR_NET_R 0.10 (trend_sleeves.py:78) against the live minimum E[R] 0.10 (PKTAUD); DCHK-5 D-PB-1 (no funding in paper or stream R); H-WS10-4's historical about 0.037 R per trend trade (seen; disclosed).
- **Data.** data/research/pktaud/er_trades.parquet (4,941 trades, 23 coins, entries 2020-04-24 .. 2026-12-27, median hold 99 h); lake funding (settlement rate and time) and lake mark 1h bars (lake last 1h before 2026-10-01, where mark bars do not exist; disclosed).
- **Statistic.** Per trade F = sum over settlements s in (entry, exit] of side x rate_s x P_s / entry, in R = F x entry / (|entry - stop| + entry x c_rt), with c_rt net_r's own round-trip cost. Positive F = paid (longs pay when rate > 0; D-ER-FUNDSIGN checks the convention).
- **Test.** Moving-block bootstrap of entry weeks (mean block 4 weeks, 2,000 draws); analytic companion: OLS on a constant with week-clustered SEs. Reported beside it: long vs short (VAR), by tier, by year, the share of trades whose sign of net R changes.
- **Segments.** llm_in_sample: entries before 2026-07-01; clean_holdout: entries on or after (the premise counts them; expect a few hundred).
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.75 (the historical number exists; the uncertainty is whether it holds after 2026-07 and above 0.02) -> **0.25** (cap 0.30). Informed by H-WS10-4, disclosed.
- **MDE.** Per-trade funding R sd about 0.08; IS effective n about 1,500 (clusters) gives SE about 0.002; HO with about 300 trades in about 26 weeks gives SE about 0.008, MDE about 0.02. Power about 0.9 IS, 0.6-0.7 HO at 0.03 R.
- **Cost break-even.** The engine's margin above the E[R] minimum is 0 today (PRIOR_NET_R = minimum). Any funding drag above 0 R breaks it; 0.02 R is fixed as the materiality margin.
- **Decision changed.** A funding term in net_r, the stream R and E[R] (a new version; changes pinned reads, so the user's call), or a documented PRIOR_NET_R adjustment beside PKTAUD's 0.092. A per-side term if longs pay materially more.
- **Null teaches.** Funding is a rounding error at the trend horizon after 2026-07 (funding regimes calmer); ex-funding R stands.

### 2. AUD-SIG-TFSESS (TFRISK primary): does the house sigma under-state TradFi cash hours?

- **Claim.** For stock and ETF perps, realised 1h variance in US cash hours is at least 1.5x the house sigma's variance for the bar, and in closed / weekend hours at most 0.67x.
- **H0 / H1.** cash-hour log ratio ln(mean(r^2) / mean(sigma^2)) <= ln 1.2 / > ln 1.2 with a one-sided 95 % lower bound above ln 1.2 and a point >= ln 1.5, in both segments. The closed-hour arm (<= ln 0.67) is reported and Holm-adjusted with the primary.
- **Comparator.** The live sigma the engine uses for a TradFi stop (sigma.per_bar; D-TF-SIGFN names the function and its bars). The house sigma has no session term; WS05's hour-of-day factor exists only inside the D3 gate.
- **Data.** Lake last 1h bars of the 37 TradFi perps (14 since 2026-03..06; 23 since 11-05); sessions by costaud.premise.session_of (NYSE holidays and early closes). Commodities (XAU, XAG, CL, BZ trade about 23 h) are a separate pre-stated arm with a smaller expected effect.
- **Statistic.** For each bar, sigma known at the bar's open (pinned function) and r = ln(C / O) of the bar; ratio per session class; floor r^2 + (0.1 sigma)^2 in the log-variance arm.
- **Test.** Symbol-day cluster bootstrap of the log ratio; analytic companion: OLS of ln(r^2 + floor) - ln sigma^2 on session dummies with symbol-day clustered SEs. Per-symbol ratios (VAR) reported.
- **Segments.** llm_in_sample: 2026-03-09 .. 06-30 (14 symbols); clean_holdout: 2026-07-01 .. 12-28 (up to 37).
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.70 (US equity intraday seasonality is large and a pooled sigma cannot hold it; the open question is its size after the robust estimator) -> **0.233**.
- **MDE.** About 14 symbols x 80 cash days in A and 37 x 120 in B; SE of the log ratio about 0.05-0.07 with clustering; MDE about 0.15 log units against the 0.18 needed for 1.2.
- **Decision changed.** A session factor in the TradFi stop sigma (so a k-sigma stop means the same in cash hours as in crypto), or a rule that TradFi entries in cash hours use the cash-session sigma. Risk-engine parameter: the user's call.
- **Null teaches.** The robust estimator already adapts within a day (the last hours dominate); sessions do not need their own sigma.

### 3. REP-AS1-SPOT (MICROREP primary): does an extreme OFI candle keep moving the mid on Bybit spot books?

- **Claim.** H-AS1 (supports: +0.44 bp at 30 s after |OFI z| >= 2 on 20 Tier-A perps, 1.1 M events) replicates on the 20 Bybit spot books the collector records: the 30 s mid markout in the OFI direction is positive.
- **H0 / H1.** mean markout <= 0 / > 0 with a one-sided 95 % lower bound above 0 in both parts; pre-stated smaller than the perps' (point >= 0.2 bp).
- **Comparator.** H-AS1's frozen code and definitions (OFI z over the trailing window, extreme candles, mid markout at 30 / 60 / 300 s), reproduced by COSTAUD's D-COSTAUD-0 (+0.436 / +0.441 bp).
- **Data.** flow_3s category=spot, 20 symbols (pilot list), lake 52 dates 11-07..12-29 and the archive's 50; candles with book coverage, collector downtime masked.
- **Test.** Symbol-day cluster bootstrap; analytic companion: OLS on a constant with symbol-day clustered SEs. Per-symbol t and the 60 / 300 s horizons reported.
- **Segments.** Clean only; Part A 11-07..12-02 / Part B 12-03..12-28 (H-AS1's split).
- **Family.** As H-AS1.
- **Prior.** Analyst 0.65 (adverse selection after one-sided flow is a venue mechanic, not a perp one) -> capped **0.20**.
- **MDE.** Hundreds of thousands of events; SE about 0.03-0.05 bp; MDE about 0.1 bp.
- **Decision changed.** Spot legs (the REP-COST-SPOT cost reads, any spot-hedged sleeve) price the same post-OFI adverse selection; AS1 is filed as a venue-wide fact.
- **Null teaches.** AS1 is a perp-book phenomenon (leverage, liquidation flow); spot books absorb one-sided flow.

### 4. AUD-CORR-TF (TFRISK): does the same-bet rule miss crypto equities?

- **Claim.** For crypto-linked equity perps, the live 30-day 1h correlation to BTC is at least 0.15 below the same correlation on cash hours only, so the same-bet rule (> 0.7 = btc_beta) under-flags them.
- **H0 / H1.** median (rho_cash - rho_live) <= 0.05 / >= 0.15 with a one-sided 95 % lower bound above 0.05, in both parts.
- **Comparator.** corr_cache.json (GATEAUD reproduced 9 / 9 values; D-TF-CORR checks TradFi entries); the live rule in `atx live` (same bet above 0.7).
- **Data.** Lake 1h bars; crypto-linked list fixed here: MSTR, MARA, IREN, CRCL, COIN, RIOT, HOOD and any other perp the premise finds in sectors.yaml's crypto-equity group (none added after seeing data). Control arm: index ETFs and metals (expected difference near 0).
- **Statistic.** Rolling 30-day windows at daily origins: rho_live as the cache computes it; rho_cash on bars inside us_cash only (log returns, same 30 days).
- **Test.** Symbol cluster bootstrap over origins; analytic companion: Fisher-z difference with origin-overlap-corrected SEs (Newey-West, lag 30).
- **Segments.** Clean only; Part A 2026-07-01..10-31 (MSTR and any other symbol listed by then), Part B 11-01..12-28.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.55 -> **0.183**.
- **MDE.** Few symbols (MSTR from April; the others from 11-05 in the lake): power about 0.6 overall, carried by MSTR in Part A.
- **Decision changed.** Compute TradFi correlations on co-trading hours (a corr_cache version); a crypto equity held with a BTC-beta position counts as the same bet.
- **Null teaches.** Closed hours do not deflate the measure enough to matter (crypto equities move with BTC off-hours too, through the perp itself).
- **IP-1.** AUD-CORR-TF-L on January-February 1h bars.

### 5. REP-AS1-MID (MICROREP): does H-AS1 hold outside the Tier-A perps?

- **Claim.** H-AS1's continuation holds on mid-tier perps (outside the 20 Tier-A): 30 s markout in the OFI direction > 0.
- **H0 / H1.** <= 0 / > 0, lower bound above 0, both parts. Illiquid tier as a Holm arm (VAR).
- **Comparator.** As REP-AS1-SPOT; tiers from the live tier rule as COSTAUD rebuilt it (97.7 % agreement).
- **Data.** flow_3s linear, mid tier (about 40-60 symbols a day) and illiquid tier; dead books and TradFi excluded.
- **Test.** As REP-AS1-SPOT; per-tier and per-symbol results reported.
- **Segments.** Clean only; H-AS1's split.
- **Family.** As H-AS1.
- **Prior.** Analyst 0.60 -> capped **0.20**. Pre-stated: the bp effect may be larger on thinner books; the sign is the test.
- **MDE.** Over a million events; MDE under 0.1 bp.
- **Decision changed.** Per-tier peg posting after an adverse extreme OFI candle (the peg rule says post at the touch; AS1 says the touch is about to move against a late poster); peg slip per tier in E[R].
- **Null teaches.** On thin books the extreme OFI candle is the whole move; posting rules need no tier term.

### 6. AUD-D3-TFPX (TFRISK): is BTC's jump state informative for TradFi perps?

- **Claim.** For non-crypto TradFi perps the BTC fallback is uninformative: their own 5m jump rate in BTC-elevated bins is at most 1.25x their rate in other bins of the same session and hour.
- **H0 / H1.** RR >= 1.5 / RR <= 1.25 with ub95 < 1.5 (TOST-style), in both parts. Contradicts iff lb95 > 1.25 (the fallback carries information). Crypto-linked equities are a separate pre-stated arm expected above 1.5.
- **Comparator.** at-risk live.rs:312-320 (GATE_FALLBACK_SYMBOL BTCUSDT for unlisted symbols); gates.py:543-556 (proxies only with liquidation prints); D-TF-FALLBACK counts how often TradFi intents actually read BTC.
- **Data.** flow_1m for the 36 TradFi perps (11-07..12-29; minutes with >= 17 candles); BTC elevated bins from data/live/gates_cache (first-seen), with the frozen gates.py replay (D3X / GATEAUD code) where the cache has gaps.
- **Statistic.** Lee-Mykland 5m jumps (|r / f| / sigma_bv > 4.30) with f each symbol's own session-hour factor; RR = observed jumps in BTC-elevated bins / expected from the symbol's non-elevated rate matched on session class x hour of week.
- **Test.** Symbol-day cluster bootstrap; analytic companion: Poisson GLM with symbol and session-hour fixed effects, symbol-day clustered SEs.
- **Segments.** Clean only; Part A November / Part B December.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.60 -> **0.20**.
- **MDE.** BTC elevated about 12 % of bins; TradFi jumps are concentrated in cash opens. About 36 symbols x 50 days: SE(ln RR) about 0.15-0.2; power about 0.6 for the TOST at a true RR of 1.0.
- **Decision changed.** TradFi perps get no D3 floor from BTC (own-flow state, a TradFi proxy, or none): a gates version, the user's call. With REP-WS05-10-TF it decides whether TradFi needs an own-liquidation term.
- **Null teaches.** BTC jump states spill into TradFi perps (crypto-margined traders on one venue); keep the fallback.

### 7. TRT-SIGBIAS (SIGAUD primary): is the house sigma's bias a coin trait?

- **Claim.** A coin's mean log ratio of realised 24h variance to the house 24h sigma squared is persistent half to half, beyond turnover, sigma level and listing age.
- **H0 / H1.** partial Spearman <= 0 / > 0, one-sided p < 0.05, with rho_partial >= 0.2 pre-stated, in both segments.
- **Comparator.** The pinned house sigma (1h robust sigma x sqrt(24), robust_bc; MRA-SIG-2 found the level unbiased in total but the sigma-unit read-outs about 15 % large). H-TAILX-1 measured tail rates, not the scale bias.
- **Data.** BY1H panel (624 perps, 2024-12..) for daily origins; turnover from the panel; listing age from instruments launch_ts (STOPTAIL premise verified it).
- **Statistic.** b_i,half = mean over origins of ln(RV_24h / sigma_24h^2) (RV from 1h log returns, floored); residuals from a pooled regression on ln turnover, ln sigma and ln age; Spearman of residuals across halves.
- **Test.** Permutation p (10,000 coin shuffles); analytic companion: Fisher z. Arm (VAR): rank correlation of b with the coin's TAILX 4-sigma rate (jumpy coins under-forecast by a robust estimator).
- **Segments.** llm_in_sample: 2024-12 .. 2026-06 (halves A / B within); clean_holdout: 2026-07 .. 12 (halves within).
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.50 -> capped **0.15**. Note H-TRT-WKND (per-coin weekend factors) contradicted; this is the scale, not the clock.
- **MDE.** About 480 coins in HO: SE about 0.046, MDE about 0.11.
- **Decision changed.** A per-coin sigma scale for stops (risk engine; the user's call) or a printed per-coin bias next to the sigma.
- **Null teaches.** The house sigma's errors are common, not coin-specific; one pooled calibration is right.

### 8. REP-RV4-XV7 (MICROREP): do cross-venue spikes against Bybit close within the hour on six more venues?

- **Claim.** H-RV4 (perp-spot spikes close about 85 % within the hour) and REP-RV4-XV (Binance-Bybit perps, 0.82 / 0.86) replicate on the xvenue tape's other venues: for spikes of b = 1e4 ln(mid_venue / mid_Bybit-perp), the mean clipped closure within 60 min is at least 0.6.
- **H0 / H1.** mean closure <= 0.5 / > 0.5 with lb95 > 0.5 and point >= 0.6, both parts; per-venue Holm arms (OKX, Coinbase, Hyperliquid, Deribit, Bybit spot, Upbit via usdt_krw).
- **Comparator.** repl/rv4xv.py (spike, events_of, pair_test); the xvenue tape's divergence alerts as a VAR arm once D-XV-CONS names their consumer.
- **Data.** data/journal/xvenue (44 days, 11 coins, 8 venues, about 54,370 rows per coin).
- **Spike.** |b - trailing 60-min median| >= 3 trailing MADs and >= 5 bp; events at least 60 min apart; both legs fresh in the minute.
- **Test.** Coin-day cluster bootstrap; analytic companion: one-sample t with clustered SEs.
- **Segments.** Clean only; Part A 11-15..12-07 / Part B 12-08..12-29.
- **Family.** As H-RV4 (cross-venue pair arm: xv_gap, RV).
- **Prior.** Analyst 0.70 -> capped **0.20**. Pre-stated: Upbit (KRW, kimchi premium) and Deribit expected weaker.
- **MDE.** Several hundred spikes per venue; MDE about 0.05-0.08.
- **Decision changed.** The xvenue tape's divergence alerts are labelled transient (or suppressed below 60 min); the basis mechanics are confirmed venue-wide.
- **Null teaches.** Off-Bybit divergences are persistent (different users, KYC or fiat rails), so a divergence alert is information.

### 9. AUD-SIGRANGE-TF (TFRISK): are TradFi kline ranges inflating the stop sigma?

- **Claim.** For TradFi perps, the house range-based sigma computed on Bybit last 1h klines exceeds the same estimator on the index 1h klines by at least 10 % (median), and forecasts the next 24 h of mark-price variance worse (QLIKE) than the index-range version.
- **H0 / H1.** median ln(sigma_last / sigma_index) <= ln 1.03 / >= ln 1.10 with lb95 > ln 1.03; and mean QLIKE difference (last minus index) > 0; both segments. Crypto arm (BTC, ETH last vs index; VAR) expected below 3 %.
- **Comparator.** The live sigma's range input (D-TF-SIGFN); INFRAUD D-UPD-1 (2,592 of 53,293 live 1h bars off the trades by more than one tick, mostly TradFi: IWM 242, SMH 230, XLE 216, GDX 185, CORZ 132, TLT 131; the bar range wider than the trades).
- **Data.** Lake last and index 1h bars for the 14 TradFi perps with index bars (2026-03..12); mark 1h bars (from 10-01) for the realised variance; flow_1m trade-built ranges for November-December as a third estimate.
- **Test.** Symbol-week cluster bootstrap; analytic companion: Diebold-Mariano on QLIKE with Newey-West (lag 24).
- **Segments.** llm_in_sample 2026-03..06 / clean_holdout 2026-07..12 (the QLIKE leg only from 10-01 where mark bars exist; before that the realised variance is from index closes, disclosed).
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.50 -> **0.167**.
- **MDE.** 14 symbols x 9 months; SE of the median log ratio about 0.02-0.03; power about 0.6 on the QLIKE leg.
- **Decision changed.** Compute the TradFi stop sigma on index (or trade-built) ranges; a per-class input switch in the sigma tool.
- **Null teaches.** The wide kline extremes are rare enough that the robust estimator ignores them.

### 10. AUD-XSV3-Q90 (SIGAUD): are the printed v3 vol bands calibrated?

- **Claim.** The xs card's printed vol_1h_q90 / vol_4h_q90 (|r| quantiles from the frozen xs_v3) under-cover: realised |r| exceeds the printed q90 in more than 13 % of token-windows.
- **H0 / H1.** exceedance <= 0.10 / > 0.13 with lb95 > 0.10, both parts, 4h verdict (1h reported). The 'har' head printed in the same line is the comparison arm; the rel ACI80 bands are a VAR arm.
- **Comparator.** xs.py:337-357 (v3_context: vol_1h_q50/q90_pct, vol_4h_q50/q90_pct printed per token with line age); the live_xs_v3 journal (854 lines).
- **Data.** data/journal/live_xs_v3 (first line per forecast hour; 23 tokens); lake 1h bars for the realised |r| over the line's windows.
- **Test.** Day-block bootstrap of the exceedance share (overlapping 4h windows handled by blocks); analytic companion: binomial with a design effect; Christoffersen independence LR reported.
- **Segments.** Clean only; Part A 11-15..12-06 / Part B 12-07..12-29.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.45 (MODELRISK: sigma is low just before vol returns; MRA-NN-3's band under-covers in high sigma) -> **0.15**.
- **MDE.** About 19,600 token-hours; with day clustering, SE about 0.01; MDE about 0.025.
- **Decision changed.** An ACI step on the vol head before printing, or a label that the band is a q90 of the frozen model.
- **Null teaches.** The printed band is calibrated; the desk can read it as a 90 % move bound.
- **IP-1.** AUD-XSV3-Q90-L on January-February lines.

### 11. REP-AS1-TF (TFREP primary): does H-AS1 hold on TradFi perps?

- **Claim.** The 30 s mid markout after |OFI z| >= 2 candles is positive on TradFi perps.
- **H0 / H1.** <= 0 / > 0, lb95 > 0, both parts; us_cash and off-hours as Holm arms.
- **Comparator.** As REP-AS1-SPOT.
- **Data.** flow_3s for the 36 TradFi perps (Nov archive, Dec lake); CORZ and MARA excluded (dead books, COSTAUD).
- **Test.** As REP-AS1-SPOT.
- **Segments.** Clean only; H-AS1's split.
- **Family.** As H-AS1.
- **Prior.** Analyst 0.50 -> **0.167**. Pre-stated smaller (point >= 0.1 bp): TradFi books follow an external price, so OFI is partly hedging flow.
- **MDE.** Tens of thousands of events; MDE about 0.15 bp; power about 0.6.
- **Decision changed.** TradFi peg posting after extreme OFI; REP-WICK-TF-X said TradFi moves are the underlying's, and this asks whether the venue still adds a micro-continuation.
- **Null teaches.** On TradFi perps the external quote sets the mid; OFI carries no continuation.
- **IP-1.** REP-AS1-TF-L on January-February flow.

### 12. AUD-D2-TAIL (D2GATE primary): does the release gate close too early?

- **Claim.** The 5m jump rate in (+30, +90] min after CPI / NFP / FOMC releases is at least 1.5x a matched baseline, so the D2 window (release - 5 to + 30 min) ends while jump risk is still elevated.
- **H0 / H1.** RR <= 1.2 / RR >= 1.5 with lb95 > 1.2, in both segments. Contradicts iff ub95 < 1.2.
- **Comparator.** gates.py:67-73 (PRE 5 min, POST 30 min), :185-211 (D3's release marks on +5..+30 min only); the M4b slow kernel (51 min) may already hold D3 elevated after +30: the share of (+30, +90] bins where the replayed BTC D3 state is elevated is reported as an arm.
- **Data.** relx Binance 1m klines for the 23 pool coins (BTC from 2021-01-01; 180 symbols in all); events.parquet (174 releases 2021-01..2026-06; 16 in 2026-07..12).
- **Statistic.** Lee-Mykland 5m jumps (WS05 conventions); baseline = the same coin's rate in the same clock window on the 8 previous same-weekday non-release days. RR pooled over coins with release clusters.
- **Test.** Release-cluster bootstrap; analytic companion: Poisson GLM with coin fixed effects and release-clustered SEs; separate kinds reported.
- **Segments.** llm_in_sample 2021-01..2026-06 (overlaps WS05's BTC fit period for BTC only; the verdict uses the 22 non-BTC pool coins, disclosed); clean_holdout 2026-07..12-28.
- **Family.** DESKAUD (FORECAST), as H-AUD-D3.
- **Prior.** Analyst 0.35 -> **0.117**.
- **MDE.** IS 174 clusters: SE(ln RR) about 0.1, power about 0.6 at RR 1.4; HO 16 clusters: power about 0.25.
- **Decision changed.** POST_MS 30 -> 60 or 90 min (a gates version; the user's call), or keep, if D3 already covers the tail.
- **Null teaches.** The release shock is absorbed within 30 minutes; D2's window is right.
- **IP-1.** AUD-D2-TAIL-L on 2027-01..06 releases, read on or after 2027-07-15 (needs a Binance 1m refresh: the user's call at read time).

### 13. TRT-TRENDFUND (V1CCOST): is a coin's funding drag on trend positions a trait?

- **Claim.** A coin's mean funding paid by a position on the side of its 30-day trend is persistent half to half beyond the coin's mean |funding|.
- **H0 / H1.** partial Spearman <= 0 / > 0, one-sided p < 0.05, rho >= 0.2 pre-stated, both segments.
- **Comparator.** AUD-ER-FUND's single funding term (this asks whether it should be per coin); FUNDR / FCAP (funding regimes persist; this asks about the trend-aligned part).
- **Data.** altwk / allperp funding and kline_1d for the broad panel (600+ perps from 2024-12), the lake funding for the 92.
- **Statistic.** d_i = mean over days of sign(ln C_t / C_t-30d) x daily funding_t (paid by a trend-side position); residual from a regression on mean |funding|.
- **Test.** Permutation p; Fisher z companion.
- **Segments.** llm_in_sample 2024-12..2026-06 (halves) / clean_holdout 2026-07..12 (halves).
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.40 -> **0.133**.
- **MDE.** n about 400: SE 0.05, MDE 0.12 on the IS halves; HO halves are 3 months each (power about 0.6).
- **Decision changed.** A per-coin funding term in E[R] instead of one flat number (with AUD-ER-FUND).
- **Null teaches.** Funding drag is a market-wide state, not a coin's habit; one term suffices.

### 14. REP-WS05-10-TF (TFREP): do TradFi perps' own liquidation clusters raise their own jump hazard?

- **Claim.** H-REP-WS05-10-NP (RR 2.5 / 4.3 on non-pool crypto) holds on TradFi perps: the 5m jump rate in (0, 60] min after a symbol's own R-FLOW-2 cluster minute exceeds a matched baseline.
- **H0 / H1.** RR <= 1 / > 1 with lb95 > 1 pooled over TradFi in each part; gate: at least 60 declustered episodes per part, else void and the later read carries it.
- **Comparator.** LIQGATE's frozen code (src/ai_trader/research/liqgate/; episodes merged within 10 min); gates.py's proxy rule (TradFi symbols with prints become proxies: BTC self terms plus own liquidations).
- **Data.** 23,652 distinct TradFi prints on 37 symbols (SOXL 9,622, XAU 4,306, NVDA 3,257, XAG 1,427, CL 689 ...); flow_1m; coverage mask.
- **Test.** As H-REP-WS05-10-NP (symbol-day cluster bootstrap; Poisson GLM companion); session-hour matched baseline added (TradFi jumps cluster at opens).
- **Segments.** Clean only; Part A November / Part B December.
- **Family.** jumps (FORECAST).
- **Prior.** Analyst 0.45 -> **0.15**.
- **MDE.** Perhaps 100-300 episodes, mostly SOXL and XAU: power about 0.4.
- **Decision changed.** With AUD-D3-TFPX: whether TradFi perps keep an own-liquidation D3 term when the BTC fallback goes.
- **Null teaches.** TradFi liquidations follow the underlying's moves and add no hazard of their own.
- **IP-1.** REP-WS05-10-TF-L on January-February.

### 15. TRT-BASISSD (MICROREP): should the basis flag be scaled per coin?

- **Claim.** The dispersion of a coin's printed basis (sd of basis_bp = 1e4 ln(mark / index) across snapshots) is a persistent coin trait beyond turnover.
- **H0 / H1.** partial Spearman <= 0 / > 0, p < 0.05, rho >= 0.3 pre-stated.
- **Comparator.** xs.py FLAG_RULES basis_abs_bp 25 (one threshold for all coins); H-TRT-BASIS (level persists, Spearman 0.90; 5 coins carry 89 % of flags); queue 4 ('centre the basis flag per coin').
- **Data.** Archived xs.json (research/desk/...; mostly 12-06..12-29, plus 11-15), first-seen; turnover from the same file.
- **Test.** Permutation p; Fisher z.
- **Segments.** Clean only; Part A 12-06..12-17 / Part B 12-18..12-29.
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.50 -> capped **0.15**.
- **MDE.** About 50-60 tokens: SE 0.13, MDE about 0.33.
- **Decision changed.** The basis flag as |basis - centre_i| / sd_i >= k per coin, instead of 25 bp for all.
- **Null teaches.** Basis noise is common; centring alone (queue 4) is enough.

### 16. AUD-SIG-YOUNG (SIGAUD): should young coins' sigma be shrunk to the pool?

- **Claim.** In a perp's first 180 days, a sigma shrunk toward the pooled sigma of its listing-age bucket forecasts next-24h variance better (QLIKE) than the house sigma.
- **H0 / H1.** mean QLIKE(house) - QLIKE(shrunk) <= 0 / > 0, both segments.
- **Comparator.** The pinned house sigma; the alternative fixed here: ln sigma_s = w ln sigma_own + (1 - w) ln sigma_pool(age bucket), w = n_h / (n_h + 168), n_h the coin's valid hours (no tuning, TW-1). H-L2-AGE-B found shrinkage, not age, carried LIFE-9's gain; STOPTAIL found recent listings dominate stop tails.
- **Data.** BY1H panel; instruments launch_ts; age buckets 0-30 / 30-90 / 90-180 days.
- **Test.** Diebold-Mariano with coin-day clusters; analytic companion: Newey-West.
- **Segments.** llm_in_sample 2024-12..2026-06 / clean_holdout 2026-07..12.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.40 -> capped **0.10** (own structural vs alternative).
- **MDE.** Hundreds of young coins in IS; power about 0.6.
- **Decision changed.** Shrink young coins' stop sigma (risk engine; the user's call), linked to AUD-STL-AGE's forward read.
- **Null teaches.** A coin's own few weeks of hours already carry its scale.

### 17. TRT-RV4HL (MICROREP): is spike closure speed a pair trait?

- **Claim.** A (coin, venue) pair's 60-min closure share of spikes is persistent Part A to Part B.
- **H0 / H1.** Spearman <= 0 / > 0, p < 0.05, rho >= 0.3.
- **Data and events.** REP-RV4-XV7's spikes; 66 pairs (77 with Upbit).
- **Test.** Permutation p; Fisher z.
- **Segments.** As REP-RV4-XV7.
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.40 -> **0.133**.
- **MDE.** n 66: MDE about 0.30; power about 0.5.
- **Decision changed.** Per-pair alert windows on the xvenue tape (quiet a pair whose spikes always close).
- **Null teaches.** Closure is a market-wide speed; one window fits every pair.

### 18. MEC-TFOPEN-SLIP (TFREP): does a stock perp's stop slip more at the US open?

- **Claim.** On stock and ETF perps, the p99 stop slip of triggers in the first 5 minutes of the US cash session is at least 2x the p99 of other cash-session triggers.
- **H0 / H1.** ratio <= 1 / > 1 with lb95 > 1 and point >= 2.
- **Comparator.** risk.yaml stop budgets per tier (TradFi tiered by venue rank: TSLA as illiquid); STOPTAPE's TRADFI arm (us_cash p99 21 bp, off-hours 12-19 bp; one live TSLA stop slipped 132.9 bp pre-market).
- **Data.** MSTAPE TradFi stop events (27 perps, Dec; Nov where present), trigger time classed by session_of; [09:30, 09:35) ET and the 04:00 ET extended-hours start as a second window.
- **Test.** Day-block bootstrap of the p99 ratio; order-statistic companion.
- **Segments.** Clean only; one month with an internal split by week parity (disclosed as weak).
- **Family.** DESKAUD (FORECAST), as STOPTAPE.
- **Prior.** Analyst 0.60 -> capped **0.10**.
- **MDE.** Open-window events are about 1-2 % of cash events: power about 0.5.
- **Decision changed.** A session term in TradFi max_loss, or no new TradFi entries with tight stops in the 30 min before the open.
- **Null teaches.** The open is priced by the index; stop tails at the open are ordinary.

### 19. REP-LQPX-TF (TFREP): are TradFi liquidation prints bankruptcy prices too?

- **Claim.** MEC-LQPX (supports: crypto prints 45-49 bp beyond the 3 s mid) holds on TradFi perps: medians beyond 20 bp on each side.
- **H0 / H1.** as MEC-LQPX.
- **Data.** 23,652 TradFi prints; flow_3s mid at event time.
- **Test.** Day-cluster bootstrap of the medians; by symbol and by max_leverage.
- **Segments.** Clean only; November / December.
- **Family.** LIQ (FORECAST).
- **Prior.** Analyst 0.85 -> capped **0.20**.
- **Decision changed.** Small: the tape card's TradFi largest-print label; feeds D-LQPX-MMR's per-class offsets.
- **Null teaches.** TradFi liquidations fill at traded prices (a different engine for TradFi).

### 20. AUD-LQMAP-MMR (LQFOLLOW primary): would the map locate better with each symbol's own margin?

- **Claim.** A liq_map whose liquidation prices use each symbol's tier-1 maintenance margin (from max_leverage, checked by D-LQPX-MMR) instead of the flat 0.5 % has a larger event-minus-placebo location score than the printed map.
- **H0 / H1.** paired difference in REP-LQ4F's d (new minus printed) <= 0 / > 0, both parts.
- **Comparator.** geometry.py:37-41 (LIQ_LEVERAGE 10 / 25 / 50, LIQ_MMR 0.005 for every symbol); instruments max_leverage spans 5x-150x (pilot); LIQMAP's replay equals the printed maps (2,114 / 2,114).
- **Data.** LIQMAP's replay inputs (lake 1h OI for BTC, the LQ2 cache with its halving bug corrected or excluded per D-LQ2-CACHE); lake liquidations; the archived geometry.json.
- **Test.** Day-cluster bootstrap of the paired difference; paired t companion.
- **Segments.** Clean only; LIQMAP's split (snapshots before / after 12-19).
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.30 (AUD-LQMAP-NET contradicted; locations already work) -> capped **0.10**.
- **Decision changed.** Per-symbol margins in geometry.py (a version), or keep the flat number.
- **Null teaches.** Leverage mix, not margin, sets where positions die.

## 7. Exact checks (no prior)

### 7.1 TradFi under the live machinery (run first: TFRISK's premise)

| id | check | where | decides |
|---|---|---|---|
| **D-TF-SIGFN** | Which sigma function, on which bars (last 1h klines? 4h?), with which range term, does the engine use for a TradFi stop; reproduce it on 3 TradFi symbol-days | crates/at-risk sigma.per_bar callers; the sigma tool in data/models | AUD-SIG-TFSESS / AUD-SIGRANGE-TF comparators |
| **D-TF-FALLBACK** | Count TradFi intents and paper / live decisions since 11-27 whose D3 state came from the BTC fallback, and how many were forced to >= 2-sigma stops (gates.json in data/live/gates_cache; data/exec/intents, decisions) | live.rs:312-320; gates.py:543-556 | Urgency of AUD-D3-TFPX |
| **D-TF-CORR** | TradFi entries in corr_cache.json: count, valid-hour counts in the 30-day window, share of zero-return hours | corr_cache.json; the cache builder | AUD-CORR-TF's comparator |
| D-TF-D2 | Count TradFi intents inside D2 windows (08:30 ET releases fall in the stocks' extended session) | gates.py:129-139; intents | Whether D2 binds on TradFi at all |

### 7.2 Trend book and cards

| id | check | where | decides |
|---|---|---|---|
| **D-ER-FUNDSIGN** | Funding sign convention (positive rate = longs pay) in lake funding against trend_sleeves' side; rebuild H-WS10-4's 0.037 R on its own trades | lake funding; trend_sleeves.py:304-310 | AUD-ER-FUND's premise |
| D-V1C-STOP | bookv1 marks stops on 1h last bars with gap fills at the open (walk), live stops trigger on mark: count v1c stop exits whose hour differs under a mark trigger (MARKSTOP: 5.8-7.4 % of crossings) | trend_sleeves.walk; bookv1_fwd | Whether v1c' forward marks need a mark-trigger version |
| **D-PLY-LIQ** | The players read (live/players.py:97-106 and tape.py's bulk path) sums liquidation USD on raw rows (23 % duplicates) and zero-fills downtime; 'long flush' / 'short squeeze' have no USD floor. Count archived pattern lines that change under dedupe, coverage and a 5k floor | players.py:97-106, :137-147; tape.py:226-243 | A players.v2 reader (display only; the card is 'information only') |
| D-PLY-2 | If ret_24h_pct is missing, pattern() prints 'into the drop (new shorts)'; count archived lines where that happened | players.py:163-166 | Display fix |
| D-XS3-PIN | The xs card prints v3 bands; the model line's version, refit quarter and age at print, across the 780 snapshots | xs.py:337-357; live_xs_v3 | AUD-XSV3-Q90's comparator; stale-line share |
| D-XV-CONS | Who reads the xvenue tape's alerts (desk, packet, dashboard) and their thresholds | research/xvenue.py; scripts/xvenue_tape.py | Whether REP-RV4-XV7's alert arm is a desk audit |

### 7.3 Liquidation follow-ups

| id | check | where | decides |
|---|---|---|---|
| **D-LQPX-MMR** | Per-symbol median bankruptcy offset (MEC-LQPX's code) against 1 / (2 x max_leverage) (Bybit tier-1 MMR proxy); share of symbols within 10 bp | instruments max_leverage; liqcost | AUD-LQMAP-MMR's alternative; whether geometry's flat 0.5 % is close |
| D-LQ2-CACHE | LIQMAP's premise found data/research/lq2/cache storing OI halved and one hour early. List every consumer (the LQ3 fit, the LQ2 site's 1.72x calibration, the challenge LQ3 card) and whether its numbers move | lq2 cache; scripts/lq3_record.py | A refit flag on the LQ3 map and the site |

## 8. Launch order and RAM

Disk: 31.5 GB free against a 20 GB floor; nothing below writes more than about 50 MB. The 2026-12-30 21:00 UTC scanner run (up to 9 GB) needs the pipeline paused: **every item must end by 2026-12-30 20:30 UTC or start after 2027-01-01 02:00 UTC.** Keep at least 1.2 GB free; at most two programmes at once beside the desk. The pilot's DuckDB DISTINCT over the liquidation table peaked at 784 MB under an 800 MB cap: liquidation readers should stream by month or set DuckDB's memory_limit to about 0.6 x the slot (D-GOV-2 is still open).

| order | item | when | slot / RAM | notes |
|---|---|---|---|---|
| 1 | **Exact-check block** D-TF-SIGFN, D-TF-FALLBACK, D-TF-CORR, D-TF-D2, D-ER-FUNDSIGN, D-LQPX-MMR, D-PLY-LIQ, D-PLY-2, D-XS3-PIN, D-XV-CONS, D-LQ2-CACHE, D-V1C-STOP | now | light, `--mb 600 --threads 1`; under an hour | D-LQPX-MMR reads LIQCOST's cached offsets, not the raw table |
| 2 | **TFRISK**: D-TFRISK-P, then AUD-SIG-TFSESS, AUD-CORR-TF, AUD-D3-TFPX, AUD-SIGRANGE-TF | now, beside item 1 | light, `--mb 1000 --threads 1` | 1h bars (small); flow_1m per symbol-day for D3. 2-3 h |
| 3 | **V1CCOST**: D-V1CCOST-P, then AUD-ER-FUND, TRT-TRENDFUND | after item 1 | light, `--mb 800` | 4,941 trades and the funding table; the broad panel per symbol. 1-2 h |
| 4 | **MICROREP**: D-MICROREP-P, then REP-AS1-SPOT, REP-AS1-MID, REP-RV4-XV7, TRT-RV4HL, TRT-BASISSD | start by 12-30 10:00 UTC, or after 01-01 02:00 | light, `--mb 1200 --threads 1`; flow_3s one day at a time | REP-AS1-MID is the longest (about 100 days x 50-100 symbols, 3-5 h); the xvenue part is small |
| 5 | **SIGAUD**: D-SIGAUD-P, then TRT-SIGBIAS, AUD-XSV3-Q90, AUD-SIG-YOUNG | any free light slot | light, `--mb 1000`; BY1H per symbol | 1-2 h |
| 6 | **TFREP**: D-TFREP-P, then REP-AS1-TF, REP-WS05-10-TF, REP-LQPX-TF, MEC-TFOPEN-SLIP | after TFRISK's premise (shares sessions, flow_1m and the TradFi list) | light, `--mb 1200` | flow_3s TradFi per day; MSTAPE TradFi events |
| 7 | **D2GATE**: D-D2GATE-P, then AUD-D2-TAIL | any free light slot | light, `--mb 800`; 1m klines read in windows around releases | about 1 h |
| 8 | **LQFOLLOW**: D-LQFOLLOW-P, then AUD-LQMAP-MMR | after D-LQPX-MMR and D-LQ2-CACHE | light, `--mb 1200` | geometry.json one file at a time |

Items 2-3 and 5 fit before the scanner. MICROREP fits if it starts by about 12-30 10:00 UTC; otherwise run it from 2027-01-01 02:00 UTC (flow_3s for November is in the archive, December in the lake until about 02-10).

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Disk path** (not a download; PIPELINE 12g: the Hugging Face archive is waiting for HF_TOKEN; 24.7 GB of flowmaintain undo copies in data/lake_backup) | frees 18-40 GB | every later read in this file that needs January data (the -L reads) | **high**: the 20 GB floor arrives early January |
| 2 | Bybit 1m mark and index klines for the TradFi perps (public REST; about 37 symbols since listing) | about 50-100 MB | sub-hour TradFi ranges for AUD-SIGRANGE-TF; a 1-minute REP-WICK-TF-X against Bybit's own index; the TradFi mark-trigger question (queue 9) | medium |
| 3 | Restart the read-only cTrader FIX QUOTE recorder (QUOTE session only; the user's process and credentials) | about 80 MB a day | REP-WICK-TF-X-L, REP-RV4-TF-X-L; a tick-level external truth for AUD-D3-TFPX and REP-AS1-TF | low-medium |
| 4 | OKX and Hyperliquid settled funding (public REST) | about 10 MB | REP-FREAD-XV (already listed by XVREP) | low |
| 5 | A release-minute calendar for PPI, PCE, retail sales, GDP and jobless claims 2021-2026 (BLS / BEA schedules) | KB | a D2 'kinds' audit (event, cap 0.03) | low |
| 6 | Bybit risk-limit tier tables per symbol (MMR by tier; public REST) | KB-MB | AUD-LQMAP-MMR with exact margins instead of the max_leverage proxy | low |
| 7 | More spot books in the flow collector (a config change for the desk / user, not a download) | about 0.2 GB a month per 20 books | H-RV4 and H-AS1 on more perp-spot pairs | low |
| 8 | A Binance 1m kline refresh at read time (2027-07) | a few hundred MB | AUD-D2-TAIL-L | low (at the read) |

## 10. Below the cut (kept for later rounds)

- A TradFi D3 model fitted on TradFi flow (only if AUD-D3-TFPX supports and REP-WS05-10-TF shows own-liquidation hazard).
- A session-aware TradFi sigma (only if AUD-SIG-TFSESS supports): its own registration as 'own structural vs alternative'.
- TRT-LQBURST and H-TAILX-1 on TradFi perps once a year of 1h bars exists (POW today).
- The xvenue tape's Coinbase / Korea premia as cost facts (not predictors) for the desk's venue notes.
- The ten earlier-round candidates that were never launched (section 5, DUP).

## 11. Caveats

- **One regime for the flow-based claims.** Everything on flow_3s, flow_1m, liquidations, the xvenue tape and the journals is November-December 2026, Christmas included. Parts are an internal split, not an LLM-cutoff holdout.
- **TradFi samples are small and young.** 14 TradFi perps have March-June history; 23 start on 11-05. Several TradFi claims are carried by a handful of symbols (SOXL, XAU, NVDA, MSTR). The premise must report per-symbol counts before registration.
- **The TradFi session effect is a known fact.** AUD-SIG-TFSESS's prior is informed by general market knowledge; the test is about its size against this house sigma.
- **AUD-ER-FUND's prior is informed** by H-WS10-4's 0.037 R and D-PB-1. The statistic is new on the frozen 4,941-trade set and its post-cutoff segment.
- **Judged powers are rough.** Each premise step must replace them with a pilot SE of the same estimator (PS-1e).
- **The exact checks were read from code and counts, not replayed.** The BTC fallback for TradFi follows from live.rs:312-320 and gates.py:543-556; how often it actually bound a TradFi entry is D-TF-FALLBACK's job.

## 12. Raw idea index (87)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | house sigma by US session on TradFi perps | KEEP | AUD-SIG-TFSESS |
| R02 | same-bet correlation on crypto equities | KEEP | AUD-CORR-TF |
| R03 | BTC D3 fallback on TradFi perps | KEEP | AUD-D3-TFPX |
| R04 | TradFi kline ranges inflating the stop sigma | KEEP | AUD-SIGRANGE-TF |
| R05 | H-AS1 on TradFi perps | KEEP | REP-AS1-TF |
| R06 | own-liquidation jump hazard on TradFi perps | KEEP | REP-WS05-10-TF |
| R07 | bankruptcy-price prints on TradFi | KEEP | REP-LQPX-TF |
| R08 | stop slip at the US open | KEEP | MEC-TFOPEN-SLIP |
| R09 | H-AS1 on spot books | KEEP | REP-AS1-SPOT |
| R10 | H-AS1 on mid-tier perps | KEEP | REP-AS1-MID |
| R11 | H-RV4 on six more venues | KEEP | REP-RV4-XV7 |
| R12 | spike closure as a pair trait | KEEP | TRT-RV4HL |
| R13 | basis dispersion as a coin trait | KEEP | TRT-BASISSD |
| R14 | house sigma bias as a coin trait | KEEP | TRT-SIGBIAS |
| R15 | printed v3 vol band calibration | KEEP | AUD-XSV3-Q90 |
| R16 | young-coin sigma shrinkage | KEEP | AUD-SIG-YOUNG |
| R17 | jump risk after the D2 window | KEEP | AUD-D2-TAIL |
| R18 | funding in the trend book's R | KEEP | AUD-ER-FUND |
| R19 | per-coin funding drag of trend positions | KEEP | TRT-TRENDFUND |
| R20 | per-symbol margin in the liquidation map | KEEP | AUD-LQMAP-MMR |
| R21-R32 | sigma function for TradFi; BTC fallback counts; TradFi corr cache; TradFi under D2; funding sign; v1c stop marking; players liquidation sums; players 'new shorts' wording; printed v3 line pin; xvenue alert consumers; bankruptcy offset vs margin; LQ2 cache consumers | D | D-TF-SIGFN, D-TF-FALLBACK, D-TF-CORR, D-TF-D2, D-ER-FUNDSIGN, D-V1C-STOP, D-PLY-LIQ, D-PLY-2, D-XS3-PIN, D-XV-CONS, D-LQPX-MMR, D-LQ2-CACHE |
| R33 | liquidation stream throttled to one print per second | CLOSED | pilot: 28,104 two-print seconds; flat ms deciles |
| R34 | D2 calendar DST errors | CLOSED | pilot: 08:30 ET / 14:00 ET throughout |
| R35 | players card account ratio stale | CLOSED | pilot: 4h ls_ratio fresh to 12-29 12:00 |
| R36 | H-RV4 on more perp-spot pairs | DATA | collector holds 20 spot books (section 9, item 7) |
| R37 | D2 for PPI / PCE / retail / GDP | DATA | section 9, item 5 |
| R38 | TradFi wicks against Bybit's own index at 1m | DATA | section 9, item 2 |
| R39 | H-AUD-FREAD on OKX / Hyperliquid | DATA | section 9, item 4 |
| R40 | futures sleeve roll cost | DATA | paid second nearby |
| R41 | H-TAILX-1 on TradFi perps | POW | 14 symbols with 6+ months |
| R42 | H-FCAP-2 on TradFi funding | POW | 14 symbols, 9 months |
| R43 | D2 on TradFi perps | POW | 4 releases with flow |
| R44 | spread and depth at releases | POW | 4 releases with flow_3s |
| R45 | H-AS1 against peg decisions | POW | rare coincidence at hh:09 / hh:39 |
| R46 | TRT-LQBURST on TradFi | POW | few clusters outside three symbols |
| R47 | xvenue divergence alerts | VAR | REP-RV4-XV7 arm |
| R48 | robust sigma vs jumpy coins | VAR | TRT-SIGBIAS arm |
| R49 | illiquid tier | VAR | REP-AS1-MID arm |
| R50 | per-symbol session ratios | VAR | AUD-SIG-TFSESS arm |
| R51 | printed rel ACI80 bands | VAR | AUD-XSV3-Q90 arm |
| R52 | long vs short funding drag | VAR | AUD-ER-FUND arm |
| R53 | BTC / ETH last vs index ranges | VAR | AUD-SIGRANGE-TF arm |
| R54 | Upbit KRW leg | VAR | REP-RV4-XV7 arm |
| R55 | per-tier liquidation gamma | LOW | post hoc; LIQGATE -L reads |
| R56 | LQBURST-to-RR link | LOW | post hoc |
| R57 | filtered TAILX-BN | LOW | post hoc re-test on the same data |
| R58 | volume-profile levels | LOW | E12; R-PX-10 |
| R59 | ATR vs sigma distances | LOW | display |
| R60 | scalp_kava shadow journal | LOW | 3 days |
| R61 | Deribit 08:00 two-sidedness at expiry | LOW | no decision |
| R62 | Binance account ratios as a trait | LOW | no decision |
| R63 | 'new longs' wording vs account ratios | LOW | weak truth |
| R64 | updater write lag | LOW | no reader |
| R65 | interval switches on TradFi funding | LOW | none seen |
| R66 | DVOL percentile as a vol conditioner | EXH | incremental |
| R67 | tape CVD / taker labels for direction | EXH | near-martingale |
| R68 | peg fill by touch imbalance | EXH | H-F5; conditioner |
| R69 | H-RV4 spikes as a trade | EXH | E10 |
| R70 | variance premium on the option history | EXH | E3 |
| R71 | Coinbase / Korea premia as predictors | EXH | Upbit premium; H-CB-F1 |
| R72 | funding-settlement timing of trend entries | EXH | E1 |
| R73 | COT / macro for TradFi vol | EXH | incremental |
| R74 | per-coin adverse selection trait | DUP | MICRO, L2-MKH |
| R75 | OFI sign-flip horizon | DUP | H-FWDREG-OFI5 |
| R76 | per-coin hour-of-day sigma | DUP | REP-HOD-X, AUD-HOD-4H |
| R77 | per-coin weekend factor | DUP | H-TRT-WKND |
| R78 | sigma shadow vs in-force | DUP | H-SIGMA reads |
| R79 | xs_v4 skill | DUP | H-XS4 |
| R80 | TradFi stop trigger | DUP | queue 9; MEC-MARKTRADFI |
| R81 | TradFi cost per symbol | DUP | COSTAUD; H-AUD-TIERFLAP |
| R82 | stop slip in cascades | DUP | MEC-LQ-STOPSLIP-L |
| R83 | 1h vs 4h labels | DUP | REP-REG2-X |
| R84 | option OI and max pain | DUP | DESKFIX-6; H-GEOM-7 |
| R85 | liquidation duplicates in tape / gate readers | DUP | DCHK-9; LIQGATE premise |
| R86 | weekend MM calm gate | DUP | AUD-WKM; wkmm reads |
| R87 | earlier rounds' unlaunched candidates (AUD-D3FS, AUD-LATCOST, AUD-PEGT, COST-SESS, REP-D3SE-XV, TAILX-2, TAILX-5, SCALE-3, NEWL-1, TICK-1) | DUP | rounds 2-6 |
