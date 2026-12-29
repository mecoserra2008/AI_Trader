# IDEATION-12 2026-12-30a: the sweep that fills our pegs, who closes a cross-venue gap at our own entries, spot legs against trend funding, and the later reads that must be on record before January (charter v3)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). Section 7 lists 11 exact checks (D-ids) that need no prior. Two ideas were closed by reading published numbers or code (section 5).

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - research/reports/meta3_2026-12-29.md (charter v3 kind caps; PS-1, TW-1, IP-1, RB-1, SC-1, AC-1; the exhausted-list additions), meta_2026-12-26.md and meta2_2026-12-27.md (E1-E13 directions and their reopen conditions);
  - research/PIPELINE.md at origin/main 4130975 (running: IDEATION-12, SESSIG, TRENDCOST; queue 0-13; the full 'Done recently' list); SESSIG's results (b42c1c0, fca818a) landed while this file was written and were not used, except to check that no id collides;
  - IDEATION-11 (research/ideation/2026-12-29k_candidates.md and _top20.csv, 53bd8d9), whose format this file follows, and its section 5 / 10 lists;
  - today's reports: execcost (+ premise), costsess (+ premise), xvbasis (+ premise), lqfollow (+ premise), d2gate (+ premise), tfrep, microrep, sigaud, tfrisk, v1ccost, v1cfwd, ideation11_dchecks, janrep_premise, optrec, optw2 / svix / surf (for the options cells), costaud, costrep, costtrt, pktaud, execv1c and compb (for the execution rules already measured);
  - research/hypotheses.yaml at origin (2,580 ids; every id proposed below was checked against it, and against SESSIG's (finished at fca818a) and TRENDCOST's (running) programmes).
- **Live and frozen code read (comparators):**
  - pegs and fills: src/ai_trader/research/costaud/measure.py:207-232 (queue-safe fill: a print strictly through the limit; 300-candle window; taker chase); src/ai_trader/research/execcost/common.py (EXStream port of H-AS1, peg_sim with posting-delay and window knobs); trend_sleeves.py:394-395 (stream peg window [4h close, +15 min));
  - book costs: src/ai_trader/research/stress.py:112-127 (Costs: maker 2.0, taker 5.5, slip 2.0, peg slip 1.3 bp), :147-197 (leg_costs, r_net; funding subtracted from the trade table's entry-priced `funding` column); src/ai_trader/research/bookv1/spec.py:1-31 (v_i, L_k, M, e_k; TGT 10 %, LEV_CAP 4, CRYPTO_CAP 0.60); src/ai_trader/research/bookx/book.py:101-117 (vol_scale: trailing 90 / 182 / 730-day std lagged one day); bookv1/forward_prime.py:1-50 (v1c' = v1c with LIQ6-H coins BTC ETH SOL ZEC XRP HYPE); research/reports/bookx_2026-12-22.md:681 ('vol-scaling turnover is not costed');
  - desk cards: src/ai_trader/desk/tape.py:1-40 (tape fields, R-FLOW-2 cluster minute, players.v2), :243-305 (players words incl. 'implied vol high' at DVOL pct >= 0.90); src/ai_trader/live/players.py:23-31 (DVOL_ENTITY, PATTERN_RULES); src/ai_trader/desk/xs.py:46 (FUNDING_PHI_8H), :194-242 (funding stats, decay cost); research/live/xs_v4_LATEST.md and scripts/live_xs_v4.py (the xs.v4 shadow line: 1h |r| q50 / q90 v4 beside log-HAR-t, 24h rel q10 / q50 / q90; model trained 2026-11-16, weights 787be7ca6d62addf);
  - gates: src/ai_trader/live/gates.py (D3 states; elevated entries need a stop >= 2 sigma; no execution effect).
- **Light pilot** under the governor (`--mb 800 --slots light --threads 1 --name ideation12`; two scripts, both rc 0). They returned counts, ranges, schemas and hashes only. No outcome statistic of any candidate was computed.
  - **EXECCOST outputs**: pegx.parquet and peg_flags.parquet 609,896 decision-sides each (526,362 filled; 183 symbols; crypto 367,784 / TradFi 242,112; peg_flags columns include f, dec_adv, fill_adv, fill_adv_strict, spread_dec, tier, part, day); events_peg_symbols.parquet 7,380,515 extreme-candle events (symbol, g, sign).
  - **COSTAUD tables**: peg 609,896 rows (184 files), peg4h 63,412, taker 626,752 (239 symbols), stop 1,817,574. **COSTREP spot**: peg and taker files for the 20 Bybit spot books (AAVE, BEAM, BNB, BTC, DOGE, ENA, ETH, HYPE, LINK, LIT, NEAR, PEPE, PUMP, SOL, SUI, TRUMP, UNI, WLD, XAUT, XRP).
  - **H-RV4 events** (data/research/untested2/rv4_events.parquet): 5,142 perp / spot spikes on the same 20 pairs, Part A 991 / Part B 4,151, 2026-11-07 .. 12-28. 13 of the 20 pairs are not on the xvenue tape (AAVE, BEAM, BNB, ENA, LINK, LIT, NEAR, PEPE, PUMP, TRUMP, UNI, WLD, XAUT).
  - **XVBASIS outputs**: leg_events 18,438 rows (11 coins, venues bn, bs, cb, db, hl, ok, up); d3_states 617,760 coin-minutes (the same 11 coins); xv_mids 491,920.
  - **LIQCOST outputs**: clusters.parquet 10,709 R-FLOW-2 cluster minutes on 185 symbols, 2026-11-08 .. 12-28; liq_prints 483,834.
  - **WS16 trades** (pktaud er_trades): 4,941; longs IS 2,200 / HO 174, shorts 2,397 / 170; 23 universe-L coins, 13 of them with a recorded Bybit spot book. Median stop distance of long trades 558 bp IS / 523 bp HO (p10-p90 306-952 / 178-792), so 1 bp of cost is about 0.002 R.
  - **Journals**: live_xs_v4 1,813 lines on 43 days (2026-11-16 ..), token fields vol1h_model / vol1h_pct, vol4h_*, har1h_*, har4h_*, rel4_bp, rel24_bp, ranks; live_xs_v3 3,644; xvenue 600,874 lines on 44 days; live_nn_v2 3,076; sigma_shadow 18,928.
  - **Lake**: flow_3s 52 dates (2026-11-07 .. 12-29), flow_1m 51 dates; options history read-only metadata: BTC 83 monthly files 2020-01 .. 2026-11 (5,371,664 rows), ETH 26 files 2024-11 .. 2026-12 (1,501,510 rows); deribit_rec 739 files, deribit_ticks 1,540 files.
  - **Book**: book_daily_v1c.parquet holds only the book columns (v1c, v1b, v1cP, v1bP; 2,182 days), so the exposures L_k, e_k must be recomputed with spec.compose for D-V1C-RESCALE.
  - **Disk**: 29.9 GB free.
  - sha256[:16] of the pinned comparators: stress.py ca2871231f45b374, bookv1/spec.py 90ffa6e7fc2191cb, bookx/book.py a0395fd86eb3aa2f, costaud/measure.py 7d187b0d3756a5de, trend_sleeves.py 8f942fc98a493223, desk/tape.py a136950d9a972efb, live/players.py e3e8ef8a5f2e38da, live/gates.py 7b1fa65be5a4daa5, fees.yaml eb6eb5287a15e211, risk.yaml eaf6db4b90207623, desk/xs.py bd3078535f377f17, live_xs_v4.py 411b80026e07f1b8.
- **Seen before writing (disclosed):** every verdict and arm in the reports above, in particular EXECCOST's sweep reading (adverse-candle fills -1.50 / -2.63 bp, strictly-before arm +0.07 / -0.79, 33-34 % of fills, TradFi -1.29 / -1.65 descriptive), MEC-RV4-LEG's per-venue legs (Bybit spot 7.29 / 3.63 bp, per-coin S Spearman 0.73 on 9 coins), TRT-BASISCTR's 0.881 and the TradFi descriptive 0.61, COSTSESS's TradFi stop-leg p90 2.33 / 1.53 (cash / off-hours), AUD-PEGT's +0.43 / +0.46 bp, MEC-TFOPEN-SLIP's R 1.41, AUD-ER-FUND's long / short split, SURF's post hoc 50 / 50 pool lead, the v1c backtest's realised vol (10.04 % IS / 10.12 % HO) and the pilot counts. No sweep share per symbol, liquidation-minute markout, extreme-candle clustering rate, 3 s perp leg, decision-time xvenue markout, spot-vs-perp carry, v4 band exceedance or TradFi basis centre was computed.
- Files: this report and `research/ideation/2026-12-30a_candidates_top20.csv` (round 10's columns).

## 0. Summary

- **Raw ideas screened: 86.** 20 are specified candidates (section 6). 11 are exact checks (section 7). 2 were closed by reading published numbers or code.

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| D | exact check: a bug, a count, a replay or arithmetic (section 7) | 11 |
| VAR | folded into a kept candidate as an arm | 14 |
| DUP | registered id, running programme, forward read, queued decision | 15 |
| LOW | no decision would use the answer | 10 |
| EXH | on the exhausted list | 7 |
| POW | underpowered on the data on disk | 4 |
| DATA | needs a download, a recorder or a collector change (section 9) | 2 |
| CLOSED | settled by published numbers or code | 2 |
| CUT | below the cut (section 10; one raw idea, two items) | 1 |

- **Five programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-11). '(uncapped)' uses analyst / 3 without the v3 kind caps.

| # | programme | primary | prior | candidates | prior sum | power-weighted | programme EIV | (uncapped) |
|---|---|---|---|---|---|---|---|---|
| 1 | **SWEEP**: what predicts that a resting peg is filled by the sweeping candle (per-symbol trait, liquidation minutes, extreme-candle clustering, own-history forecast, the D3 state), and whether a per-symbol taker list pays | TRT-SWEEP-SHARE | 0.150 | 6 | 0.58 | 0.42 | **0.54** | 0.80 |
| 2 | **LATEREAD2**: later reads that must be registered before January data exists (the Bybit leg, the basis centre, spot AS1, the posting lag, the US-open stop tail, the SURF pool) | MEC-RV4-LEG-L | 0.200 | 6 | 0.83 | 0.48 | **0.49** | 0.57 |
| 3 | **XVLEG**: the perp leg of the 3 s perp / spot spikes on 20 pairs, the cross-venue leg at our own decision times, a no-chase deferral, the TradFi basis centre | REP-RV4-LEG-3S | 0.200 | 4 | 0.50 | 0.25 | **0.48** | 0.61 |
| 4 | **SPOTCOST**: the sweep on spot pegs, and long trend legs in spot against the funding longs pay | REP-PEGFILL-SPOT | 0.200 | 2 | 0.30 | 0.19 | **0.35** | 0.42 |
| 5 | **AUDIT3**: the xs.v4 shadow vol band, and the TradFi stop-slip session ratio COSTSESS reported | AUD-XSV4-Q90 | 0.150 | 2 | 0.18 | 0.14 | **0.18** | 0.28 |

Plus 11 exact checks in section 7. They have no prior and no EIV. Five are premise steps (D-SWEEP-RULE and D-LIQ-COV-PEG for SWEEP, D-XV-COINC for XVLEG, D-SPOTLEG-BE for SPOTCOST, D-LATE-FEEDS for LATEREAD2) and should run first. D-V1C-RESCALE and D-V1C-FUNDMARK answer the brief's book v1c' question on their own.

- **What the screen found before any test:**
  1. **The sweep is the payment, so the useful question is who gets swept, not what happens after.** EXECCOST's strictly-before arm (+0.07 / -0.79 bp) says the cost is paid by the candle that trades through the limit. A wait cannot avoid it. What can change a decision is knowing, before posting, which symbols and which moments get swept: a persistent per-symbol share (TRT-SWEEP-SHARE), the symbol's own recent extreme candles (MEC-AS1-CLUSTER, OSA-SWEEP-OWN), forced flow (MEC-SWEEP-LIQ) and the D3 state the gate already computes (MEC-SWEEP-D3). Pre-posting spread, 3 s volatility and book imbalance as conditioners are on the exhausted list (incremental conditioners, cap 0.02; H-F5) and were screened out.
  2. **The sweep share is partly a property of the simulator.** COSTAUD fills a peg only on a print strictly through the limit (queue-safe), so every simulated fill is a trade-through. A real order near the front of the queue also fills on touches. D-SWEEP-RULE bounds how much of the 33-34 % share and the -1.5 / -2.6 bp penalty survives an optimistic touch-fill rule before anyone sizes a per-fill term on it.
  3. **The cross-venue leg has never been measured at our own decision times.** MEC-RV4-LEG measured the Bybit leg at spike times. Whether our entries ever start inside an adverse spike, and what that costs relative to the consensus, is D-XV-COINC (a count) and MEC-XV-ENTRY (a consensus-relative markout, which removes most of the direction noise of a raw 60-minute markout). The 13 perp / spot pairs outside the xvenue tape can be read at 3 s from the collector's own spot books (REP-RV4-LEG-3S).
  4. **Spot legs may beat perps for long trend trades, by about 0.01 R.** Arithmetic on published numbers (section 4): holdout longs paid 0.038 R of funding; a spot leg at Bybit's public VIP0 spot fee (0.10 % maker and taker, to be confirmed for the account) plus COSTREP's measured spot costs costs about 14 bp more per round trip than the perp, about 0.027 R at the median 523 bp stop. The margin is about 0.01 R, inside the noise of 174 holdout longs, so it is a candidate (AUD-SPOTLEG), not a fact.
  5. **The v1c' backtest leaves two costs out, both computable exactly.** BOOKX's own caveat says vol-scaling turnover is not costed (D-V1C-RESCALE). D-V1C-FWDFUND showed the books price funding at the entry, which understates long-held winners' funding (V1CCOST: 0.033 entry-priced vs 0.050 R mark-priced in sample). D-V1C-FUNDMARK re-prices it. The realised book vol is on target (10.04 % / 10.12 %, published), so a vol-target audit is closed.
  6. **Several of today's supports have no later read yet**, and January data starts on 2027-01-01 00:00 UTC: MEC-RV4-LEG, TRT-BASISCTR, REP-AS1-SPOT. AUD-PEGT and MEC-TFOPEN-SLIP were inconclusive with point estimates near their bars and no later read. Registering their later reads before any January data exists keeps them clean (LATEREAD2). Because of the scanner window, that registration has to be committed **before 2026-12-30 20:30 UTC**.
  7. **The options cells offer little that is not exhausted.** META's surviving cells were vol forecasts and relative value. On the option history, monetisation is exhausted (E3 audited; SVIX killed B6 on real prints), option-implied inputs to vol or tails are incremental conditioners (0.02), and the one open lead is SURF's post hoc 50 / 50 density pool, which can only be re-tested on 2027 data at 0.03 (SURF-POOL-L). The irreplaceable files are read-only in every candidate here.
- **Recommended first three** (section 8):
  1. **The exact-check block** (all 11, light, about an hour). The five premise checks gate their programmes. D-V1C-RESCALE, D-V1C-FUNDMARK and D-SPOTLEG-BE carry user decisions on their own.
  2. **LATEREAD2**, registration only, **before 2026-12-30 20:30 UTC** (and in any case before 2027-01-01 00:00 UTC). Six later reads, read 2027-02-03 .. 07-02.
  3. **SWEEP** (premise D-SWEEP-P with D-SWEEP-RULE and D-LIQ-COV-PEG, then six ids). It reads EXECCOST's and LIQCOST's stored tables, no new flow pass, and fits before the window.
- **Expected yield, honestly.**
  - The 20 priors sum to **2.39**; weighted by judged power, **1.47**.
  - META3 found two-segment measurement claims 2.7x optimistic. Fourteen ids here are two-part or two-segment measurements (every SWEEP, XVLEG and SPOTCOST id, AUD-XSV4-Q90 and MEC-TFSTOPSLIP-SESS; all but AUD-SPOTLEG on one November-December regime). Read it as **2-4 strict supports now**, most likely TRT-SWEEP-SHARE, MEC-AS1-CLUSTER and REP-PEGFILL-SPOT (near-mechanical), plus six later reads resolving 2027-02-03 .. 07-02.
  - No candidate is a trade, a book overlay, an XS characteristic or an 'X beyond Y's history' forecast. Three monetisations or post hoc re-tests are priced at 0.03.

## 1. Charter v3, and how this screen applies it

| v3 element | how this screen applies it |
|---|---|
| Kind caps (audit 0.30, replication 0.20, trait 0.15, mechanical 0.10, own structural vs alternative 0.10 or 0.20 with HO power >= 0.5 stated, event / overlay / monetisation / post hoc 0.03, 'X beyond Y's history' 0.02) | Prior = min(analyst / 3, cap). Kinds kept: replications (6, three of them later reads), trait (1), mechanical (6, two of them later reads), own structural vs alternative (2), desk audit (1), monetisation (2), post hoc re-tests (2). OSA-SWEEP-OWN and AUD-SPOTLEG stay at 0.10 unless the premise states HO power >= 0.5 |
| PS-1 premise step | Each programme's D-P step reproduces its comparator before registration:<br>- SWEEP: EXECCOST's MEC-AS1-PEGFILL D (-1.50 / -2.63 bp) and the 33 / 34 % share rebuilt from pegx / peg_flags; the sweep flag (extreme candle against the side at the fill candle f) rebuilt from events_peg_symbols on 3 symbol-days; D-SWEEP-RULE; D-LIQ-COV-PEG; LIQCOST's cluster minutes rebuilt on 3 symbol-days; the D3 states of XVBASIS re-read on 3 coin-days;<br>- LATEREAD2: each parent's statistic rebuilt exactly (MEC-RV4-LEG 3.19 / 2.06 bp, TRT-BASISCTR 0.881, REP-AS1-SPOT 0.375 / 0.415 bp, AUD-PEGT's cost differences +0.43 / +0.46 bp, MEC-TFOPEN-SLIP R 1.41, SURF's pool DM t 6.3 / 1.5) and D-LATE-FEEDS; every source sha256-pinned;<br>- XVLEG: H-RV4's 5,142 events re-read and three re-derived from flow_3s; MEC-RV4-LEG's Bybit-spot venue row rebuilt from leg_events; D-XV-COINC; the TradFi mark / index 1h join on 3 symbol-days;<br>- SPOTCOST: COSTREP's spot peg rows (3.44 / 3.81 bp) re-read; H-AS1's spot table (MICROREP) equal to EXStream on 3 spot book-days; AUD-ER-FUND's HO long mean (0.038 R) rebuilt; D-SPOTLEG-BE;<br>- AUDIT3: v4 lines re-parsed (count, forecast hour alignment, weights hash; D-XSV4-PIN), COSTSESS's TradFi stop p90 2.33 / 1.53 rebuilt |
| PS-1 proxy rule (b) | Named proxies: flow_1m mids for the 60-minute perp / spot leg (EXECCOST: flow_1m carries RV4 closure 0.88 / 0.84 against 0.85 / 0.88 at 3 s; if the premise's 3 s and 1-minute legs disagree in sign on more than 10 % of events, the 3 s leg is primary with a void flag on the 1-minute arm); the consensus of >= 3 other venues on 1-minute xvenue mids for MEC-XV-ENTRY; COSTAUD's queue-safe fill as the fill model, bounded by D-SWEEP-RULE |
| PS-1 mechanics (c) | Sessions from costaud.premise.session_of. Liquidation-collector downtime masked as unknown (INFRAUD's connection mask; D-LIQ-COV-PEG). Extreme candles by H-AS1's frozen rule (sha-pinned as1). Funding settlements in (entry, exit] priced at the mark (AUD-ER-FUND's convention) |
| PS-1 metric sanity (d) | Shares with Wilson bands and stated n; markout differences in bp with symbol-day fixed effects; odds ratios by conditional logit with Mantel-Haenszel as companion; leg shares only where the closure exceeds 2 bp; exceedance rates against nominal with day-cluster bands |
| TW-1 | Nothing is tuned. \|OFI z\| >= 2, [f - 10, f], 60 s, the R-FLOW-2 cluster rule, the D3 threshold 1.543, REP-RV4-XV7's spike rule and the 15-minute peg window are inherited; the 5-minute pre-posting window, the 3-day trailing window and the 0.5 x threshold closure rule are fixed here |
| IP-1 | LATEREAD2 is the IP-1 programme by construction. Within the others, the premise must state HO power; where a primary's joint power is below 0.5 (MEC-XV-ENTRY, TRT-BASISCTR-TF, AUD-SPOTLEG are the candidates), its later read is registered with the block |
| RB-1 | Each run refuses to start until its D-P output exists with every check passed |
| SC-1 | None is a trading claim: `tier3a_eligible: false`, `tier3a: false`. MON-SWEEP-TAKE and MON-XV-NOCHASE are execution-cost monetisations, still not trades |
| AC-1 | This file was committed on a fetched base with one captured BASE, a push without force and compare-and-swap on local main |
| Exhausted list | Pre-posting spread, 3 s volatility, book imbalance or DVOL as conditioners (incremental), the Bybit-vs-consensus gap as a direction predictor outside spike windows (premia as predictors), option-implied event variance or skew as inputs, funding-settlement timing of exits (E1) and sweeps at 4h closes (bar-close crowding) were screened out (EXH) |
| Principle 1 (LLM never backtested) | No candidate scores an LLM decision. D-XV-COINC and AUD-PEGT-L use AI session timestamps only as posting times |

## 2. Data inventory (what these candidates read; nothing new is downloaded)

| dataset | location | verified today | consequence |
|---|---|---|---|
| EXECCOST peg flags and markouts | data/research/execcost (pegx, peg_flags, events_peg_symbols) | 609,896 decision-sides, 526,362 filled; 7.38 M extreme events | SWEEP reads these without a new flow pass |
| COSTAUD tables | data/research/costaud/meas/full (peg, taker, stop), c3 cache | present | SWEEP, MON-SWEEP-TAKE, MEC-XV-ENTRY, MEC-TFSTOPSLIP-SESS |
| COSTREP spot | data/research/costrep/spot (peg, taker; 20 books) | present | REP-PEGFILL-SPOT, AUD-SPOTLEG |
| LIQCOST clusters and prints | data/research/liqcost (clusters, liq_prints) | 10,709 cluster minutes, 185 symbols | MEC-SWEEP-LIQ |
| XVBASIS outputs | data/research/xvbasis (leg_events, d3_states, xv_mids) | 11 coins | MEC-XV-ENTRY, MON-XV-NOCHASE, MEC-SWEEP-D3, MEC-RV4-LEG-L's comparator |
| H-RV4 events | data/research/untested2/rv4_events.parquet | 5,142 events, 20 pairs | REP-RV4-LEG-3S |
| flow_3s / flow_1m | lake (December) and data/archive/flow_3s (November) | 52 / 51 dates | REP-RV4-LEG-3S (flow_1m mids), REP-PEGFILL-SPOT (spot candles), one day at a time |
| WS16 trend trades | data/research/pktaud/er_trades.parquet | 4,941 trades; longs 2,200 / 174 | AUD-SPOTLEG, D-SPOTLEG-BE |
| Book v1 / v1c / v1c' | data/research/bookv1, bookv1_prime; BOOKX streams | book columns only | D-V1C-RESCALE, D-V1C-FUNDMARK, D-V1C-SWEEP recompute exposures with spec.compose |
| xs.v4 shadow journal | data/journal/live_xs_v4 | 1,813 lines, 43 days | AUD-XSV4-Q90 |
| TradFi mark / index 1h | lake bars (index 1h for 14 TradFi perps; mark 1h from 11-04) | present | TRT-BASISCTR-TF |
| xvenue journal, xs.json archive, deribit_svi live fits, session files | data/journal/xvenue, research/desk/<date>/<HHMM>/xs.json (796), lake alt_series, data/sessions (196) | present to 12-29 | LATEREAD2 (January files must keep being written: D-LATE-FEEDS) |
| Option history | data/research/options*, deribit_ticks (read-only, irreplaceable) | metadata only | SURF-POOL-L's comparator; nothing here writes to them |

## 3. Method

- **Generation.**
  1. For each of today's newest results (EXECCOST, COSTSESS, XVBASIS, LQFOLLOW, D2GATE, the IDEATION-11 checks, JANREP): who pays, what predicts the payment before we act, and which number the desk would change.
  2. For each support without a later read: which January sample replicates it, and what must be registered before 2027-01-01.
  3. For the book v1c': which costs the frozen backtest leaves out (code read: stress.r_net, bookx vol_scale, compare_build), and which of them is arithmetic rather than a hypothesis.
  4. For every desk card: has any printed number never been audited? (Most have: READAUD, DESKAUD2, SIGAUD, GATEAUD, PKTAUD, LIQMAP, TFRISK.) The xs.v4 shadow band has not.
  5. For the option history: which cell survives META / META3 (vol forecasts, relative value), and what on the irreplaceable files is not monetisation or an incremental input.
- **Screens, in order:** a live or desk decision uses the answer; novelty against the registry, the ledger, PIPELINE and rounds 1-11; the exhausted list; a measurable truth on disk; power; look-ahead; then prior and EIV.
- **Prior:** min(analyst / 3, v3 kind cap). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-11.
- **Statistics (house rules):** log returns and log ratios in bp; markouts with symbol-day (or pair-day, coin-day) fixed effects; cluster bootstrap 2,000 with an analytic CR1 companion; Wilson bands for rates; conditional logit / Mantel-Haenszel for odds ratios; Spearman with Fisher bands and unit bootstrap for traits; Part A / Part B on post-cutoff data (one regime, disclosed) where only clean data exist, IS / HO split at 2026-07-01 otherwise; Holm within a programme's secondaries; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading; MDE = 2.49 x SE.
- **Where a number has an exact answer it is a D-check, not a hypothesis.** Uncosted turnover, entry-priced funding, fill-rule bounds, coincidence counts and fee arithmetic are exact.

## 4. Today's results, and what each one predicts or costs, laid out

**The sweep against the budgets** (published EXECCOST numbers; tier penalty x share of 33 / 34 %; no data read for this table):

| tier | adverse-candle penalty D (bp, A / B) | per average fill (bp, A / B) | E[R] peg-slip budget (bp) | share of the budget |
|---|---|---|---|---|
| liquid | -1.83 / -2.18 | -0.60 / -0.74 | 2.0 | 30-37 % |
| mid | -1.33 / -3.21 | -0.44 / -1.09 | 3.5 | 13-31 % |
| illiquid | -1.53 / -2.48 | -0.50 / -0.84 | 4.5 | 11-19 % |
| TradFi stock / ETF (descriptive) | -1.29 / -1.65 | -0.43 / -0.56 | 1.3 booked; 3.1-3.4 measured (COSTREP) | 13-18 % of measured |

- The unconditional budgets were set from COSTAUD's measured means, which already include the sweeps. So the sweep adds nothing to an average E[R]. It matters only for a per-fill term or a per-symbol execution choice, and only if it can be predicted before posting. That is what SWEEP asks.
- Against a taker switch: the crypto fee gap is 3.5 bp (maker 2.0, taker 5.5) plus taker slip (0.36 / 1.46 / 2.91 bp by tier). A symbol is worth taking only if its expected peg cost including sweeps exceeds that. MON-SWEEP-TAKE counts how many do; the premise may find none.

**The cross-venue leg at our entries** (published MEC-RV4-LEG numbers):

| reference venue | Bybit leg C_by_rel at 60 min (bp, A / B) | Bybit share S | reading for an entry |
|---|---|---|---|
| Bybit spot | 7.29 / 3.63 | 0.41-0.62 | a Bybit perp entry that chases a gap to Bybit spot gives back about half the gap |
| Hyperliquid | 3.56 / 3.57 | 0.41-0.62 | same |
| Coinbase | 3.27 / 2.65 | 0.41-0.62 | same |
| OKX, Upbit, Deribit | 0.00-1.65 | small | the other venue closes; no entry cost |

- The xvenue tape covers 11 coins. The collector records Bybit spot books for 20 pairs, 13 of them off the tape, so the Bybit-spot reference is the only one available for those 13 (REP-RV4-LEG-3S).
- The leg is mostly done by 5 minutes (2.67 / 1.95 bp at 5 min). A no-chase deferral of a few minutes is therefore the only action that could capture it (MON-XV-NOCHASE, cap 0.03).

**Spot legs against trend funding** (published numbers; fees from config/fees.yaml for perps and Bybit's public VIP0 spot schedule, 0.10 % maker and taker, to be confirmed for the account):

| leg | perp (bp) | spot (bp) | difference (bp) |
|---|---|---|---|
| entry, peg | maker 2.0 + peg slip 1.75 (liquid, COSTAUD) | maker 10.0 + peg slip 3.4-3.8 (COSTREP) | +9.7 to +10.1 |
| exit, taker | taker 5.5 + slip 0.36 (liquid) | taker 10.0 + slip (COSTREP spot taker, per pair) | about +4.5 |
| round trip | | | **about +14 bp, about 0.027 R at the median 523 bp stop** |
| funding a long pays (AUD-ER-FUND, mark-priced) | IS 0.118 R / HO 0.038 R | 0 | spot saves it |

- The holdout margin is 0.038 - 0.027, about 0.01 R per long trade, with a holdout band of [0.012, 0.062] R on the funding alone. Spot legs cannot be short without margin borrowing, so the comparison is for longs only (raw idea R86, closed for shorts).
- A long perp also carries the basis: perp P&L minus spot P&L over a hold is minus the funding plus the change in the perp / index basis. TRT-BASISCTR says each coin's basis centre persists (typically -7 bp), so the basis term should be small for long holds. AUD-SPOTLEG reports it as an arm where index bars exist.

**The other newest results:**

| result | what it changes or predicts | candidate / check |
|---|---|---|
| COST-SESS supports (per-symbol cost ranks hold across sessions) | no session column; the sweep share is likely session-free too | VAR in TRT-SWEEP-SHARE; COST-SESS later read LOW |
| AUD-PEGT inconclusive (+0.43 / +0.46 bp at the real posting time) | point estimates near the 0.5 bp bar, no later read | AUD-PEGT-L |
| COSTSESS TradFi stop p90 cash / off-hours 2.33 / 1.53 (descriptive) | a session-aware TradFi stop budget (user) rests on a descriptive arm | MEC-TFSTOPSLIP-SESS (post hoc, 0.03) |
| TRT-BASISCTR supports (rho 0.881; TradFi medians 0.61 descriptive) | per-coin centring of the basis flag (queue 4); TradFi tokens untested | TRT-BASISCTR-L, TRT-BASISCTR-TF, D-XS-CTRFLAG |
| REP-AS1-SPOT supports (0.375 / 0.415 bp), no later read | spot-leg cost reads (MICROREP desk item) | REP-AS1-SPOT-L, REP-PEGFILL-SPOT |
| MEC-TFOPEN-SLIP inconclusive (R 1.41) | an open-session max_loss term for TradFi needs January data | MEC-TFOPEN-SLIP-L |
| AUD-LQMAP-MMR contradicts (keep LIQ_MMR 0.005) | bankruptcy prints are margins, not trigger prices; no further decision | LOW / DUP (section 5) |
| AUD-D2-TAIL inconclusive (FOMC press conference) | user: an FOMC-only 90-minute window; later read registered | option-implied FOMC variance EXH (0.02) |
| D-V1C-FWDFUND (forward v1c' books funding, entry-priced) and D-FUND-BASE | the books' funding convention understates long-held winners | D-V1C-FUNDMARK |
| BOOKX caveat: vol-scaling turnover uncosted | the v1c / v1c' backtest comparators may be optimistic | D-V1C-RESCALE |

## 5. Screening results

- **D (11 raw ideas).** Section 7.
- **DUP (15):**
  - the v1c' trend legs re-priced with measured costs (PKTAUD AUD-ER-MEAS: 0.005-0.010 R per trade, immaterial);
  - maker exits for signal exits (H-CB-SX1 inconclusive, EXECV1C: the maker exit leg loses in sample);
  - the peg window length, 1 / 5 / 15 / 60 minutes (EXECV1C; keep maker-first with a 15-minute taker chase);
  - a 30 s wait after an adverse candle (MON-AS1-DELAY, -L 2027-02-03);
  - a per-coin trend funding term (TRT-TRENDFUND contradicts);
  - a per-trade funding forecast (OSA-ERFUND-FC, TRENDCOST running);
  - per-symbol MMR in the liquidation map (AUD-LQMAP-MMR, -L 2027-03-08);
  - TradFi session sigma, first passage, the 4h horizon and the reopen hour (SESSIG, finished at fca818a);
  - the D3 gate on other venues (REP-D3SE-XV, -L);
  - the basis sd and closure-speed traits in January (TRT-BASISSD-L, TRT-RV4HL-L);
  - v1c' K1 phantom exits, flat-coin marks and the ZEC slot (V1CFWD user decisions);
  - an option half-spread redesign (D-TCAL-3, queue 2);
  - the Coinbase premium (H-CB-F1 forward);
  - the AS1 sweep penalty on January perps (MEC-AS1-PEGFILL-L).
- **LOW (10):** the bankruptcy offset growing with risk-limit tiers (prints are margins; no reader); the tape card's largest liquidation print at bankruptcy prices (IDEATION-11 LOW); tape depth against the measured taker walk (the depth cap never binds); the players word 'implied vol high' against next-day realised vol (information-only word; DVOL's information about RV is known); sweeps identified on flow_1m (MEC-AS1-1M contradicts at 1 minute; the extraction decision is already open); the xvenue leader score (no consumer); OPTW2-B5 residual reversion on real quote mids (no decision once monetisation is exhausted); the variance-premium shape per surface cell (no decision); printed geometry levels holding vs breaking (near-martingale, E12); a COST-SESS later read (rho 0.998; no decision moves).
- **VAR (14):** sweep share by session (TRT-SWEEP-SHARE); per-symbol sweep penalty persistence (TRT-SWEEP-SHARE); the strictly-before decomposition on spot (REP-PEGFILL-SPOT); TradFi pegs at zero maker fee (MON-SWEEP-TAKE); extreme candles with a liquidation print inside (MEC-SWEEP-LIQ); per-pair leg share persistence (REP-RV4-LEG-3S); 3 s vs 1-minute leg (REP-RV4-LEG-3S); WS16 entry times inside spike windows (MEC-XV-ENTRY); the basis change over a long hold (AUD-SPOTLEG); spot maker entries (AUD-SPOTLEG); v4 24h rel q10-q90 coverage (AUD-XSV4-Q90); v4 against the printed log-HAR-t band (AUD-XSV4-Q90); synthetic +13 min anchors at every close (AUD-PEGT-L); commodity vs stock / ETF stop slip (MEC-TFSTOPSLIP-SESS).
- **EXH (7):** pre-posting spread, 3 s volatility or book imbalance as sweep-hazard conditioners (incremental conditioners, cap 0.02; H-F5 'never wait for a supportive book'); the Bybit-vs-consensus gap as a direction predictor at all minutes (premia as predictors); option-implied FOMC event variance for the D2 window ('X beyond Y', 0.02); DVOL or ATM IV as the house sigma or the VOLTF gate input (incremental); option-implied skew for the stop prior (option-implied inputs); funding-settlement timing of trend exits (E1); sweeps around 4h closes (bar-close crowding, closed in substance).
- **POW (4):** sweeps on live maker fills (14 entries); an xvenue check on live entries (a handful); TradFi pegs on NYSE holidays (3 days); ETH-only option relative value since 2024-11 (31-44 signals in OPTW2).
- **DATA (2):** a perp / spot leg for coins beyond the 20 recorded spot books (a collector subscription change); the TradFi perp against its underlying stock tick (the cTrader QUOTE recorder is stopped; BiG360 is the user's process).
- **CLOSED (2):** v1c' realised book vol against its 10 % target (published: 10.04 % IS, 10.12 % HO); spot legs for trend shorts (spot cannot be short without margin borrowing; read from the venue's product rules, no data).
- **CUT (1 raw idea, two items):** a no-trade band on v1c' rescaling (a book overlay at 0.03; only if D-V1C-RESCALE is material); IDEATION-11's TRT-VOV-BN / AUD-STOP-VOV (post hoc, 0.03), carried.

## 6. Full specifications, top 20 (ranked by EIV)

| rank | id | programme | kind | prior | V | F | L | EIV | judged power |
|---|---|---|---|---|---|---|---|---|---|
| 1 | REP-RV4-LEG-3S | XVLEG | replication | 0.200 | 1.5 | 0.85 | 1 | 0.275 | 0.60 |
| 2 | REP-PEGFILL-SPOT | SPOTCOST | replication | 0.200 | 1.5 | 0.8 | 1 | 0.260 | 0.70 |
| 3 | MEC-RV4-LEG-L | LATEREAD2 | replication (later read) | 0.200 | 1.5 | 0.7 | 1 | 0.230 | 0.60 |
| 4 | TRT-SWEEP-SHARE | SWEEP | per-asset trait | 0.150 | 1.5 | 0.9 | 1 | 0.223 | 0.85 |
| 5 | MEC-SWEEP-LIQ | SWEEP | mechanical | 0.100 | 2 | 0.8 | 1.5 | 0.190 | 0.60 |
| 6 | MEC-XV-ENTRY | XVLEG | mechanical | 0.100 | 2 | 0.8 | 1.5 | 0.190 | 0.50 |
| 7 | AUD-SPOTLEG | SPOTCOST | own structural vs alternative | 0.100 | 2 | 0.7 | 1.5 | 0.170 | 0.50 |
| 8 | TRT-BASISCTR-L | LATEREAD2 | replication (later read) | 0.200 | 1 | 0.7 | 1 | 0.160 | 0.70 |
| 9 | MEC-AS1-CLUSTER | SWEEP | mechanical | 0.100 | 1.5 | 0.85 | 1.5 | 0.158 | 0.90 |
| 10 | AUD-XSV4-Q90 | AUDIT3 | desk audit | 0.150 | 1 | 0.9 | 1 | 0.155 | 0.80 |
| 11 | TRT-BASISCTR-TF | XVLEG | replication | 0.167 | 1 | 0.8 | 1 | 0.153 | 0.40 |
| 12 | OSA-SWEEP-OWN | SWEEP | own structural vs alternative | 0.100 | 1.5 | 0.85 | 1 | 0.148 | 0.70 |
| 13 | REP-AS1-SPOT-L | LATEREAD2 | replication (later read) | 0.200 | 1 | 0.6 | 1 | 0.140 | 0.60 |
| 14 | MEC-SWEEP-D3 | SWEEP | mechanical | 0.100 | 1.5 | 0.8 | 1 | 0.140 | 0.50 |
| 15 | AUD-PEGT-L | LATEREAD2 | mechanical (later read) | 0.100 | 1.5 | 0.6 | 1 | 0.110 | 0.50 |
| 16 | MEC-TFOPEN-SLIP-L | LATEREAD2 | mechanical (later read) | 0.100 | 1.5 | 0.6 | 1 | 0.110 | 0.40 |
| 17 | MON-SWEEP-TAKE | SWEEP | monetisation | 0.030 | 2 | 0.8 | 1.5 | 0.078 | 0.60 |
| 18 | MON-XV-NOCHASE | XVLEG | monetisation | 0.030 | 2 | 0.75 | 1.5 | 0.075 | 0.40 |
| 19 | MEC-TFSTOPSLIP-SESS | AUDIT3 | post hoc re-test | 0.030 | 1.5 | 0.85 | 1 | 0.058 | 0.50 |
| 20 | SURF-POOL-L | LATEREAD2 | post hoc re-test (later read) | 0.030 | 1.5 | 0.7 | 1 | 0.052 | 0.30 |

Families are registry `family` labels mapped to research/ledger/trials.yaml by its regexes, as in IDEATION-11: TRAIT and DESKAUD -> FORECAST; the H-AS1 children (the sweep ids, REP-PEGFILL-SPOT, REP-AS1-SPOT-L) take MM; the H-RV4 children (REP-RV4-LEG-3S, MEC-XV-ENTRY, MEC-RV4-LEG-L) take RV; execution costs (MON-SWEEP-TAKE, MON-XV-NOCHASE, AUD-PEGT-L, MEC-TFOPEN-SLIP-L, MEC-TFSTOPSLIP-SESS) -> TREND_OVERLAY; SURF -> FORECAST.

---

### 1. REP-RV4-LEG-3S (XVLEG primary): on the 20 recorded perp / spot pairs, how much of a 3 s basis spike does the perp give back?

- **Claim.** Over H-RV4's frozen perp / spot basis spikes on its 20 Bybit pairs (UNTESTED-2's rv4_events: Part A 991, Part B 4,151), the perp mid's 60-minute move toward the spot, C_perp = -sign(e0) x 1e4 ln(perp_mid(t + 60 min) / perp_mid(t)), has a mean of at least 1 bp, and the perp's share of the closure S = sum C_perp / sum (C_perp + C_spot) over spikes whose closure exceeds 2 bp is at least 0.25.
- **H0 / H1.** mean C_perp <= 0.5 bp / >= 1 bp with bootstrap p(mean <= 0.5) < 0.05, and S >= 0.25, in both parts; contradicts iff a part's p(mean >= 1 bp) < 0.05 (the spot closes the gap).
- **Comparator.** MEC-RV4-LEG's Bybit-spot venue row (7.29 / 3.63 bp, S 0.41-0.62; 11 coins, 1-minute xvenue mids) and the pending desk note 'no chase while Bybit diverges from Bybit spot, Hyperliquid or Coinbase'.
- **Data.** rv4_events (20 pairs); perp and spot mids from flow_1m at t, +5, +15, +60 min (EXECCOST: flow_1m carries the RV4 closure, 0.88 / 0.84), with the 3 s mids from flow_3s on the premise's check days (proxy rule, section 1).
- **Statistic.** Event-level mean of C_perp and the share S. Arms: the 13 pairs off the xvenue tape (the new universe proper, reported beside the pooled result); 5 / 15 min; per-pair S persistence A -> B (Spearman, pairs with >= 10 qualifying spikes per part); tick-bound pairs (tick above 1 bp of price) excluded; XAUT separately; perp-rich vs perp-cheap spikes.
- **Test.** Pair-day cluster bootstrap; analytic companion: OLS on a constant with pair-day CR1.
- **Segments.** Clean only; H-RV4's Part A / Part B.
- **Family.** RV (H-RV4's).
- **Prior.** Analyst 0.70 (the leg exists on the 11 xvenue coins against Bybit spot; a 3 s spike is smaller and may be mostly spot noise) -> 0.233, capped **0.20** (replication).
- **MDE.** C_perp sd about 8 bp, pair-day design effect about 4: SE about 0.5 bp (A), 0.25 bp (B); joint power about 0.6 at 1 bp (A is the binding part).
- **Cost break-even.** 1 bp is half the liquid peg-slip budget; S >= 0.25 means a perp entry that chases a spike gives back at least a quarter of it.
- **Decision changed.** Extends the no-chase note to the 20 recorded pairs with the Bybit spot book as the reference (desk), which needs no outside venue.
- **Null teaches.** At 3 s the spot moves to the perp: the perp leads its own spot book, and no spot-reference check is needed.

### 2. REP-PEGFILL-SPOT (SPOTCOST primary): does the sweep cost a spot peg what it costs a perp peg?

- **Claim.** On COSTREP's Bybit spot touch-peg rows (20 books), fills with an extreme OFI candle against the side in [f - 10, f] (H-AS1's frozen rule on the spot book's own 3 s candles, as MICROREP's spot table) have a 60 s post-fill markout at least 0.3 bp worse than other fills on the same pair-day.
- **H0 / H1.** D >= -0.1 bp / D <= -0.3 bp with bootstrap p(D >= -0.1) < 0.05, in both parts (MEC-AS1-PEGFILL's rule unchanged); contradicts iff p(D <= -0.3) < 0.05.
- **Comparator.** MEC-AS1-PEGFILL on crypto perps (-1.50 / -2.63 bp); COSTREP's spot peg cost (3.44 / 3.81 bp against the 1.3 bp the engine would book); the server package's planned spot class.
- **Data.** data/research/costrep/spot/peg (20 files); spot flow_3s candles (November archive, December lake) through EXStream, one day at a time.
- **Statistic.** Pair-day fixed-effect difference. Arms: the strictly-before window [f - 10, f - 1] (the sweep vs continuation split, VAR); 30 and 300 s; fills after supportive flow; per pair; the share of fills affected and the cost per average fill.
- **Test.** Pair-day cluster bootstrap; analytic companion: FE OLS with pair-day CR1.
- **Segments.** Clean only; Part A < 2026-12-03 / Part B.
- **Family.** MM.
- **Prior.** Analyst 0.75 (a trade-through fill is adversely selected on any book) -> 0.25, capped **0.20**.
- **MDE.** About 520 pair-days per part; SE about 0.25 bp; power about 0.7 at the expected size (about -1 bp), 0.4-0.6 at the -0.3 bar.
- **Cost break-even.** 0.3 bp on the affected third of fills is the 0.1 bp per-average-fill materiality used by EXECCOST.
- **Decision changed.** A flow-conditional term in a spot-class peg slip for the server package (user); the spot cost input of AUD-SPOTLEG.
- **Null teaches.** Spot books are swept less violently (fewer leveraged stops): perp numbers overstate spot peg risk.

### 3. MEC-RV4-LEG-L (LATEREAD2 primary): does the Bybit leg hold on January 2027?

- **Claim.** MEC-RV4-LEG's frozen LEG STATISTIC (consensus-relative Bybit leg C_by_rel at 60 min after REP-RV4-XV7's frozen spikes, pooled over the six venues, consensus of >= 3 other venues) on the xvenue journal of 2027-01-01 .. 02-01 has an event-level mean > 1 bp with a point >= 2 bp.
- **H0 / H1.** As registered: supports iff bootstrap p(mean > 1 bp) < 0.05 and mean >= 2 bp; contradicts iff p(mean < 2 bp) < 0.05. One part (new data).
- **Comparator.** The parent's 3.19 / 2.06 bp (Part B sat 0.06 bp above the point condition).
- **Data.** xvenue journal January files (feed: the xvenue recorder; D-LATE-FEEDS); the parent's code sha-pinned.
- **Test.** Coin-day cluster bootstrap as registered; per-venue Holm arm (Bybit spot, Hyperliquid, Coinbase expected to pass; OKX, Upbit, Deribit expected null).
- **Segments.** clean_holdout (new data); read on or after 2027-02-03.
- **Family.** RV.
- **Prior.** Analyst 0.65 (a mechanical leg; the point condition is close to Part B's value) -> 0.217, capped **0.20**.
- **MDE.** About 4,000-6,000 January spikes; SE about 0.2-0.3 bp; power about 0.6 at a true 2.5 bp, 0.5 at the bar.
- **Decision changed.** Makes the desk's no-chase note durable (or retires it) on data nobody has seen.
- **Null teaches.** The leg was a November-December regime property (Christmas liquidity).

### 4. TRT-SWEEP-SHARE (SWEEP primary): is getting swept a property of the symbol?

- **Claim.** A symbol's sweep share (the share of its filled pegs whose fill candle f is itself an extreme OFI candle against the side, H-AS1's frozen rule) in Part A predicts its share in Part B: Spearman >= 0.5, and the partial Spearman given the symbol's Part A mean peg cost and tier is >= 0.3.
- **H0 / H1.** rho < 0.3 or lb90 <= 0.3 / rho >= 0.5 with unit-bootstrap lb90 > 0.3 (COSTTRT's trait rule); the partial arm Holm-adjusted with it.
- **Comparator.** COSTAUD's unconditional per-tier peg-slip budgets (2.0 / 3.5 / 4.5 bp) and COSTTRT's per-coin peg slip (rho 0.91): if the sweep share is the same trait as the cost level, the partial arm fails and no new term is needed.
- **Data.** peg_flags (f, side, filled, tier, part, day) joined to events_peg_symbols (symbol, g, sign) for the flag at f; symbols with >= 30 fills per part (premise count; about 150 expected).
- **Statistic.** Per-symbol shares; Spearman and partial Spearman. Arms: the per-symbol penalty D_i (persistence, VAR); crypto Asia vs US and TradFi cash vs off-hours shares (VAR; COST-SESS predicts no session effect); a forecast MAE of the Part A share against the tier mean (as COSTTRT).
- **Test.** Unit bootstrap of rho (2,000) and Fisher band; permutation p.
- **Segments.** Clean only; Part A / Part B (H-AS1's split).
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.60 (book depth and leverage mix are symbol traits; the partial arm is the open part) -> 0.20, capped **0.15**.
- **MDE.** About 150 symbols: SE of rho about 0.06; power about 0.95 on rho, about 0.6 on the partial arm.
- **Cost break-even.** A 10-point spread in sweep share at a 2 bp penalty is 0.2 bp per average fill: the materiality of a per-symbol term.
- **Decision changed.** A per-symbol flow-conditional peg-slip term or a taker-preferred list (user; MON-SWEEP-TAKE prices it).
- **Null teaches.** Sweeps are market-wide events; the tier budget is enough.

### 5. MEC-SWEEP-LIQ (SWEEP): are the worst sweeps forced flow?

- **Claim.** Peg fills whose fill candle lies in a liquidation-cluster minute of the same symbol (the R-FLOW-2 rule: a minute above the trailing-24h 99th percentile of 1-minute liquidation notional with >= 3 prints) have a 60 s markout at least 1.0 bp worse than other fills of the same symbol-day.
- **H0 / H1.** D >= -0.3 bp / D <= -1.0 bp with p(D >= -0.3) < 0.05, in both parts; contradicts iff p(D <= -1.0) < 0.05.
- **Comparator.** R-FLOW-2 (a direction rule: do not fade a liquidation cluster within 60 minutes); MEC-AS1-PEGFILL's average penalty. No execution rule reads liquidations today.
- **Data.** pegx / peg_flags; liqcost clusters (10,709 minutes, 185 symbols, 11-08 .. 12-28) and liq_prints; minutes with the liquidation collector down are unknown, not zero (D-LIQ-COV-PEG).
- **Statistic.** Symbol-day FE difference. Arms: cluster side against the peg side (long liquidations are forced selling, adverse to a buy peg) vs same side; the 60 minutes after a cluster (R-FLOW-2's window); extreme candles with a liquidation print inside (VAR); TradFi.
- **Test.** Symbol-day cluster bootstrap; FE OLS with CR1.
- **Segments.** Clean only; Part A / Part B.
- **Family.** MM.
- **Prior.** Analyst 0.50 (liquidation engine orders are aggressive and one-sided; the clusters may be too rare among our fills) -> 0.167, capped **0.10**.
- **MDE.** Fills in cluster minutes perhaps 0.5-1 % of 526k (premise count): SE about 0.35 bp; power about 0.6 at 1 bp.
- **Cost break-even.** Waiting out a cluster is free if the peg still fills; a switch to taker costs the 3.5 bp fee gap plus slip, so only waiting can pay (the R-FLOW-2 window).
- **Decision changed.** An execution note 'no new peg against a liquidation cluster for N minutes' (user; the tape card already prints the cluster).
- **Null teaches.** Forced flow is absorbed like any other aggressive flow; the cluster flag is direction-only.

### 6. MEC-XV-ENTRY (XVLEG): do our entries ever start inside an adverse spike, and what does it cost?

- **Claim.** COSTAUD's frozen taker decisions on the 11 xvenue coins that start inside an adverse REP-RV4-XV7 spike window (Bybit perp rich against the spiking venue for a buy, cheap for a sell; spike open and not yet closed) have a consensus-relative 60-minute entry markout at least 1.5 bp worse than other decisions of the same coin-day: y = side x [1e4 ln(by(t + 60) / by(t)) - 1e4 ln(cons(t + 60) / cons(t))].
- **H0 / H1.** D >= -0.5 bp / D <= -1.5 bp with p(D >= -0.5) < 0.05, in both parts; contradicts iff p(D <= -1.5) < 0.05.
- **Comparator.** MEC-RV4-LEG (measured at spike times, not at our decision times); the desk's entry rule (pegs at the touch with no cross-venue check).
- **Data.** costaud taker rows (11 coins) and their decision times; xvbasis leg_events and the xvenue journal's 1-minute mids for the consensus.
- **Statistic.** Coin-day FE difference. Arms: the passing reference venues (Bybit spot, Hyperliquid, Coinbase) vs OKX / Upbit / Deribit (expected null); 5 / 15 min; aligned spikes (Bybit cheap for a buy; expected better); WS16 entry times on the 11 coins in November-December (VAR, small n); the raw (not consensus-relative) markout.
- **Test.** Coin-day cluster bootstrap; FE OLS with CR1.
- **Segments.** Clean only; REP-RV4-XV7's split.
- **Family.** RV.
- **Prior.** Analyst 0.45 (the leg exists; whether arbitrary decision times overlap enough spikes is the risk, D-XV-COINC) -> 0.15, capped **0.10**.
- **MDE.** If 5 % of about 30,000 decisions fall in adverse windows, the consensus-relative markout (sd about 5 bp) gives SE about 0.3 bp; power about 0.5 joint. IP-1 later read MEC-XV-ENTRY-L if the premise's power is below 0.5.
- **Cost break-even.** 1.5 bp at 0.002 R per bp is 0.003 R per affected entry: material only if affected entries are common (D-XV-COINC decides).
- **Decision changed.** A measurable entry check for the 11 coins (desk) and whether the live executor should ever read the xvenue tape (user; execution rule).
- **Null teaches.** Spikes do not overlap our decisions enough to matter; the no-chase note stays a desk habit, not a rule.

### 7. AUD-SPOTLEG (SPOTCOST): should long trend legs sit in spot instead of perps?

- **Claim.** For WS16 universe-L long trades on the 13 coins with a recorded Bybit spot book, holding the leg in spot would have cost less: mean (F_R - dC_R) >= 0.01 R per long trade, where F_R is AUD-ER-FUND's frozen mark-priced funding in R and dC_R the extra round trip of spot over perp in R (spot fees from the account's confirmed schedule; per-pair spot peg and taker costs from COSTREP minus perp costs from COSTAUD, trailing-month medians held constant over history; stop exits as taker).
- **H0 / H1.** mean <= 0 / >= 0.01 R with entry-week stationary-bootstrap p(mean <= 0) < 0.05, in both segments; contradicts iff p(mean < 0.01) < 0.05 in HO.
- **Comparator.** The server-package design (perps for both sides); AUD-ER-FUND (longs +0.118 / +0.038 R); trend_sleeves.py:304 (net_r without funding).
- **Data.** er_trades (longs on the 13 coins; the premise counts them), lake funding, COSTREP spot, COSTAUD perp tables, instruments.
- **Statistic.** Per-trade F_R - dC_R. Arms: the perp / index basis change over the hold where index 1h exists (BTC, ETH; perp P&L - spot P&L = -funding + delta basis); spot maker entry; holds longer than 7 days; liquid coins only; the 2020 winners excluded (V1CCOST: 2020 alone averages 1.03 R of funding).
- **Test.** Entry-week stationary bootstrap (mean block 4 weeks, 2,000); week-clustered OLS companion.
- **Segments.** llm_in_sample entries < 2026-07-01 / clean_holdout >= 2026-07-01.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.35 (section 4's margin is about 0.01 R against a holdout band of about 0.025 R) -> 0.117, capped **0.10** (0.117 if the premise states HO power >= 0.5).
- **MDE.** HO longs on the 13 coins perhaps 100: SE about 0.012 R; power about 0.5 at 0.02 R. IS about 1,300: SE about 0.01 R with heavy tails.
- **Cost break-even.** 0.01 R per long is half the 0.02 R materiality for E[R]; it is stated as the bar because it is the difference of two measured terms.
- **Decision changed.** Spot long legs in the server package (user; capital-agnostic research; spot needs full notional, no leverage), and whether long and short E[R] should differ.
- **Null teaches.** Spot fees eat the funding saved; perps stay the right instrument for both sides.

### 8. TRT-BASISCTR-L (LATEREAD2): does each coin keep its basis centre in January?

- **Claim.** TRT-BASISCTR's frozen BASIS STATISTIC with December 2026 snapshots (12-01 .. 12-31) as the base and January 2027 (01-01 .. 01-31) as the target: partial Spearman of per-token median printed basis given turnover >= 0.5 with Fisher lb90 > 0.3.
- **H0 / H1.** As registered: supports iff p_perm < 0.05, rho >= 0.5 and Fisher lb90 > 0.3; contradicts iff Fisher p(rho < 0.3) < 0.05.
- **Comparator.** The parent's 0.881 (Part A 12-06 .. 12-17 vs Part B 12-18 .. 12-29); the queue-4 per-coin flag.
- **Data.** The local xs.json archive (desk_sessions feed; D-LATE-FEEDS); the base overlaps the parent's Part B (disclosed); the target is new.
- **Test.** As registered (v1ccost.common.trait_test).
- **Segments.** clean_holdout (new data); read on or after 2027-02-03.
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.70 -> capped **0.20**.
- **MDE.** About 37 tokens: SE about 0.1; power about 0.7 at rho 0.6.
- **Decision changed.** Centring the per-coin basis flag on a trailing per-coin median (queue 4), on unseen data.
- **Null teaches.** Centres drift month to month; the flag needs a short trailing window, or none.

### 9. MEC-AS1-CLUSTER (SWEEP): do extreme candles come in bursts that a peg could see before posting?

- **Claim.** On a symbol, the odds that a 15-minute peg window contains a sweep fill (an extreme candle against the side at the fill candle) are at least 1.5x higher when two or more extreme candles against the side occurred in the 5 minutes before posting (candles i - 100 .. i - 1) than when none did, within symbol-day.
- **H0 / H1.** OR <= 1.1 / OR >= 1.5 with lb95 > 1.1, in both parts.
- **Comparator.** The unconditional per-tier budgets; EXECCOST's per-fill average; MON-AS1-DELAY (which looked only at the last candle before posting and found a 0.4-0.5 bp saving, not significant).
- **Data.** peg_flags (i, side, filled, f) and events_peg_symbols (7.38 M events). The predictor is the symbol's own event process, not an outside conditioner.
- **Statistic.** Conditional logit on symbol-day strata. Arms: exactly one prior candle vs none; supportive-side prior candles (expected below 1); the last 30 s before posting (overlaps MON-AS1-DELAY's decision candle, disclosed); by tier; TradFi.
- **Test.** Symbol-day cluster bootstrap of the OR; Mantel-Haenszel companion.
- **Segments.** Clean only; Part A / Part B.
- **Family.** MM.
- **Prior.** Analyst 0.65 (order-flow extremes self-excite) -> 0.217, capped **0.10**.
- **MDE.** About 600,000 decision-sides: SE of ln OR about 0.03; power about 0.9.
- **Cost break-even.** If the conditional sweep rate rises from 0.33 to 0.5 at a 2 bp penalty, expected peg cost rises 0.35 bp on those decisions: material for a per-fill term, not for a taker switch.
- **Decision changed.** The input a per-fill peg-slip term would use at posting time (user).
- **Null teaches.** A sweep is not foreseeable from the symbol's last minutes; only per-symbol shares (TRT-SWEEP-SHARE) can carry it.

### 10. AUD-XSV4-Q90 (AUDIT3 primary): is the xs.v4 shadow vol band a 90 % band?

- **Claim.** The xs.v4 shadow line's printed 1h |r| q90 (frozen model trained 2026-11-16) over-covers: the share of next-hour |log returns| (lake Bybit last 1h bars, forecast hour S) above the printed q90 is at most 0.07, with the day-cluster upper 95 % bound below 0.10, in both parts.
- **H0 / H1.** exceedance >= 0.10 / <= 0.07 with ub95 < 0.10, in both parts; contradicts iff lb95 > 0.07 in both parts with the point inside [0.08, 0.12] (calibrated).
- **Comparator.** The log-HAR-t q90 printed beside it (same rule, reported), and SIGAUD's AUD-XSV3-Q90 (v3 holds when fresh: 0.117 / 0.099). The v4 q90 prints above the log-HAR-t q90 for most tokens on the current card (for example BTC 0.66 vs 0.49 %).
- **Data.** data/journal/live_xs_v4 (1,813 lines, 43 days, 22 tokens per line); lake 1h bars.
- **Statistic.** Exceedance per part. Arms: q50 (nominal 0.5); 4h vol; 24h rel q10-q90 coverage (nominal 0.8, VAR); staleness (lines more than 120 minutes old); per token.
- **Test.** Day-cluster bootstrap; binomial with a design effect as companion.
- **Segments.** Clean only; Part A 2026-11-16 .. 12-07 / Part B 12-08 .. 12-29.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.45 (a frozen model in a calmer December; wider than HAR by eye) -> **0.15** (cap 0.30).
- **MDE.** About 900 hourly lines x 22 tokens per part, day clusters 21: SE of the exceedance about 0.01; power about 0.8 at 0.06.
- **Decision changed.** Whether the shadow line's vol column may be shown as a band anywhere the desk or the packet reads it, and a refit before H-XS4's read (desk).
- **Null teaches.** The frozen v4 still covers as stated.

### 11. TRT-BASISCTR-TF (XVLEG): do TradFi perps keep a basis centre too?

- **Claim.** For the 14 TradFi perps with lake index 1h bars (mark 1h from 11-04), the per-symbol median hourly basis 1e4 ln(mark / index) in Part A (2026-11-05 .. 12-01) predicts Part B (12-02 .. 12-28): Spearman >= 0.5 with lb90 > 0.3.
- **H0 / H1.** As TRT-BASISCTR's rule (permutation p < 0.05, rho >= 0.5, Fisher lb90 > 0.3); contradicts iff Fisher p(rho < 0.3) < 0.05. Arms: cash hours only; off-hours only.
- **Comparator.** TRT-BASISCTR's TradFi descriptive Spearman 0.61 on xs.json medians (seen, disclosed); the xs card's flat 25 bp basis flag applies to TradFi tokens too.
- **Data.** Lake bars mark 1h and index 1h (14 TradFi perps).
- **Test.** Spearman with permutation and Fisher band.
- **Segments.** Clean only; Part A / Part B.
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.50 (seen descriptively on another source; 14 units) -> **0.167** (replication cap 0.20).
- **MDE.** 14 symbols: SE about 0.2; power about 0.4 at rho 0.6. IP-1 later read TRT-BASISCTR-TF-L (January-February) with the block.
- **Decision changed.** Per-symbol centring for TradFi tokens in the basis flag (desk).
- **Null teaches.** TradFi basis follows the session (index stale off-hours), not the symbol.

### 12. OSA-SWEEP-OWN (SWEEP): can a symbol's last three days forecast tomorrow's sweep share?

- **Claim.** A symbol's trailing 3-day sweep share forecasts its next-day sweep share with a mean absolute error at most 0.8 x that of the Part A tier mean.
- **H0 / H1.** MAE ratio >= 1 / <= 0.8 with ub95 < 1, in both parts. Arms: trailing 1 and 7 days; trailing peg cost as the forecaster of next-day peg cost (COSTTRT measured monthly; daily is new).
- **Comparator.** COSTTRT's monthly refresh of per-coin peg slip (MAE ratio 0.48 against the tier value, monthly).
- **Data.** peg_flags.
- **Test.** Symbol-day paired absolute-error differences, day-cluster bootstrap; Diebold-Mariano companion.
- **Segments.** Clean only; Part A / Part B (no forecast crosses the split).
- **Family.** MM.
- **Prior.** Analyst 0.50 -> 0.167, capped **0.10** (0.167 only if the premise states power >= 0.5 on both parts).
- **MDE.** About 4,000 symbol-days per part: SE of the MAE ratio about 0.04; power about 0.7 at 0.8.
- **Decision changed.** Daily vs monthly refresh of a per-symbol peg-slip term (user; COSTTRT's monthly refresh is the default).
- **Null teaches.** Day-to-day sweep shares are noise around the symbol's trait; monthly is enough.

### 13. REP-AS1-SPOT-L (LATEREAD2): does H-AS1 hold on spot books in January?

- **Claim.** REP-AS1-SPOT's frozen AS1 STATISTIC on the 20 Bybit spot books for 2027-01-01 .. 02-01: event-level mean 30 s markout > 0 with a point >= 0.2 bp.
- **H0 / H1.** As registered: supports iff bootstrap p(mean > 0) < 0.05 and mean >= 0.2 bp; contradicts iff p(mean < 0.2) < 0.05. One part.
- **Comparator.** The parent's 0.375 / 0.415 bp.
- **Data.** January flow_3s spot candles (feed passive; D-LATE-FEEDS; data gap 1).
- **Test.** As registered (as1rep.stats).
- **Segments.** clean_holdout (new data); read on or after 2027-02-03.
- **Family.** MM.
- **Prior.** Analyst 0.70 -> capped **0.20**.
- **MDE.** About 700,000 spot events per month: SE about 0.04 bp; power about 0.9 if the data exist, hence F 0.6.
- **Decision changed.** The spot-leg AS1 cost (MICROREP desk item; the server spot class) on unseen data.
- **Null teaches.** Spot AS1 was a regime property of November-December.

### 14. MEC-SWEEP-D3 (SWEEP): does the D3 state the gate already computes mark sweep-prone minutes?

- **Claim.** Pegs posted when the symbol's D3 state is elevated (the state known at posting) are swept at least 1.3x as often as pegs posted in non-elevated states, with symbol fixed effects.
- **H0 / H1.** RR <= 1.05 / RR >= 1.3 with lb95 > 1.05, in both parts. Arms: the state at the fill minute; markout difference; pool coins via d3x coin states vs the 11 xvenue coins via xvbasis d3_states.
- **Comparator.** gates.py D3 (elevated entries need a stop >= 2 sigma; no execution effect today); REP-D3SE-XV (the gate over-reads intensity about 2x).
- **Data.** peg_flags; xvbasis d3_states (11 coins, minute) and d3x coin states (pool).
- **Test.** Pooled rate ratio with a symbol-day bootstrap; Mantel-Haenszel over symbol x hour strata as the companion (TFRISK's form).
- **Segments.** Clean only; Part A / Part B.
- **Family.** MM.
- **Prior.** Analyst 0.40 (D3 marks jump intensity, and sweeps are jumps at 3 s; the elevated share may be small) -> 0.133, capped **0.10**.
- **MDE.** Depends on the elevated share (premise count); judged power 0.5.
- **Decision changed.** A higher peg-slip budget or a taker preference for D3-elevated entries (user; a gates version).
- **Null teaches.** D3 marks 5-minute jumps that do not translate into 3 s sweeps of resting orders.

### 15. AUD-PEGT-L (LATEREAD2): does posting 13 minutes after the close cost pegs 0.5 bp in January?

- **Claim.** AUD-PEGT's frozen statistic (costsess.pegt; COSTAUD's peg simulator on a c3 cache rebuilt from January flow_3s with the frozen builder) at every 4h close of 2027-01-01 .. 02-01 on the 23 Universe L coins, anchor close + 13 min (the measured median lag; the recorded decided_at where sessions exist as the arm): y_cost >= 0.5 bp or y_fill >= 0.03 with the registered pigeonhole bootstrap.
- **H0 / H1.** As registered (a component's Holm-adjusted decisive p < 0.05); contradicts iff both components are below their bars. One part.
- **Comparator.** The parent's +0.43 / +0.46 bp and fill -0.015 / -0.023.
- **Data.** January flow_3s (data gap 1), session files.
- **Test.** As registered.
- **Segments.** clean_holdout (new data); read on or after 2027-02-03.
- **Family.** TREND_OVERLAY.
- **Prior.** Analyst 0.35 -> 0.117, capped **0.10**. Disclosed: this later read is added after the parent's inconclusive result; COSTSESS's IP-1 judgement (no extra read) is overruled here because the cost component's power was 0.49. The desk may price it at 0.03 if it judges the choice selected.
- **MDE.** About 4,000 pairs; cost SE about 0.1 bp; power about 0.5 at 0.5 bp.
- **Decision changed.** Re-anchoring the stream peg check and the peg-slip budget at the real posting time (user).
- **Null teaches.** The lag is free for pegs; COSTAUD's close-anchored numbers stand.

### 16. MEC-TFOPEN-SLIP-L (LATEREAD2): is the US-open TradFi stop tail twice the rest of the cash session in 2027?

- **Claim.** MEC-TFOPEN-SLIP's frozen statistic (R = p99 stop slip in [09:30, 09:35) ET / p99 in other us_cash minutes on stock / ETF perps; tfrep.slip at 681fa7c) on January-February 2027 MSTAPE events: lb95 > 1, R >= 2, p < 0.05.
- **H0 / H1.** As registered; contradicts iff ub95 < 1.25. One part.
- **Comparator.** The parent's R 1.41 (p99 26.8 vs 19.0 bp).
- **Data.** A January-February MSTAPE extraction from flow_3s (the user's decision, TFREP; data gap 4).
- **Test.** As registered (UTC-day block bootstrap).
- **Segments.** clean_holdout (new data); read on or after 2027-03-02.
- **Family.** TREND_OVERLAY.
- **Prior.** Analyst 0.30 -> **0.10**. Same disclosure as AUD-PEGT-L.
- **MDE.** About 40 trading days: judged power 0.4 at R 2.
- **Decision changed.** An open-session max_loss term for TradFi stops (user).
- **Null teaches.** The open's tail is no worse than the cash session's; one TradFi stop budget.

### 17. MON-SWEEP-TAKE (SWEEP): would a per-symbol taker list frozen on November pay in December?

- **Claim.** A rule frozen on Part A (take instead of peg on symbols whose Part A peg cost, fill or chase, plus maker fee exceeds their Part A taker slip plus taker fee) lowers Part B entry cost on the switched symbols by at least 0.2 bp per decision and does not raise total cost.
- **H0 / H1.** saving <= 0 / >= 0.2 bp with p(saving <= 0) < 0.05 in Part B; all-decision saving >= 0. Arms: TradFi (maker fee 0, so fewer switches); the switch set using TRT-SWEEP-SHARE's flag instead of the cost.
- **Comparator.** The live maker-first rule with a 15-minute taker chase (EXECV1C: keep it).
- **Data.** COSTAUD peg and taker tables; fees.yaml.
- **Test.** Paired difference on the same decisions, symbol-day bootstrap.
- **Segments.** Clean only; rule fixed on Part A, read on Part B.
- **Family.** TREND_OVERLAY.
- **Prior.** Analyst 0.20 -> capped **0.03** (monetisation). The premise may find no symbol that switches; then the id is closed, not tested.
- **MDE.** Depends on the switch set.
- **Decision changed.** A per-symbol execution list (user).
- **Null teaches.** Maker-first is right everywhere at our fee tier.

### 18. MON-XV-NOCHASE (XVLEG): does deferring an entry until the spike closes pay?

- **Claim.** Deferring COSTAUD decisions on the 11 xvenue coins that start inside an adverse spike window until the gap falls below half the spike threshold (at most 15 minutes, then taker) lowers the consensus-relative entry cost by at least 1 bp on affected decisions, and is not worse overall.
- **H0 / H1.** saving <= 0 / >= 1 bp with p(saving <= 0) < 0.05 on affected decisions, all-decision saving >= 0, in both parts.
- **Comparator.** No cross-venue check today.
- **Data.** As MEC-XV-ENTRY.
- **Test.** Paired, coin-day bootstrap.
- **Segments.** Clean only; REP-RV4-XV7's split.
- **Family.** TREND_OVERLAY.
- **Prior.** Analyst 0.25 -> capped **0.03** (monetisation).
- **MDE.** As MEC-XV-ENTRY's affected set; judged power 0.4.
- **Decision changed.** A no-chase deferral in the executor (user; execution rule).
- **Null teaches.** The leg is done within the deferral's own latency.

### 19. MEC-TFSTOPSLIP-SESS (AUDIT3): are TradFi stop fills worse in cash hours?

- **Claim.** On COSTAUD's TradFi stop rows (COSTAUD's 3 s method, an upper bound), the median per-perp ratio of p90 stop slip in us_cash to p90 off-hours is at least 1.5, in both parts.
- **H0 / H1.** ratio <= 1.1 / >= 1.5 with lb95 > 1.1, both parts. Arms: stock / ETF vs commodity (VAR); p99.
- **Comparator.** COSTSESS's descriptive 2.33 / 1.53 (seen: this is a post hoc lead); the single TradFi stop budget.
- **Data.** costaud stop rows (TradFi), session_of.
- **Test.** Perp bootstrap of the median ratio.
- **Segments.** Clean only; Part A / Part B.
- **Family.** TREND_OVERLAY.
- **Prior.** Analyst 0.55 -> capped **0.03** (post hoc re-test on the same data; a fresh sample would need January).
- **MDE.** About 37 perps: judged power 0.5.
- **Decision changed.** A session-aware TradFi stop budget (user; COSTSESS's pending decision). Not SESSIG's question: SESSIG measures how often stops are hit, this measures what a hit costs.
- **Null teaches.** Cash-hour stop slip is no worse per perp; the budget stays flat.

### 20. SURF-POOL-L (LATEREAD2): does the 50 / 50 density pool beat log-HAR-t in 2027?

- **Claim.** The 50 / 50 linear pool of SURF's RND* and log-HAR-t 1d densities has a higher mean log score than log-HAR-t at the 08:00 UTC origins of 2027-01-01 .. 06-30, date-averaged over BTC and ETH, from the live deribit_svi job's fits.
- **H0 / H1.** mean log-score difference <= 0 / > 0 with NW one-sided p < 0.05.
- **Comparator.** SURF's post hoc result (pool DM t 6.3 IS, 1.5 HO; seen).
- **Data.** The live deribit_svi surface (lake alt_series; the BTF fit, unchanged); lake 1d bars. The irreplaceable history is not touched.
- **Test.** Diebold-Mariano with NW lag 5.
- **Segments.** clean_holdout (new data); read on or after 2027-07-02.
- **Family.** SURF (FORECAST).
- **Prior.** Analyst 0.45 -> capped **0.03** (post hoc lead re-test).
- **MDE.** About 180 origins per coin: judged power 0.3.
- **Decision changed.** Whether the desk's BTC / ETH 1d density should be the pool (a new tool version).
- **Null teaches.** The pool's in-sample gain was the 2026-08 episode's mirror image.

## 7. Exact checks (no prior; registered as descriptive D-ids under DESKAUD)

| # | id | question | method | data | decides |
|---|---|---|---|---|---|
| 1 | **D-V1C-RESCALE** | What does the uncosted daily vol-scaling turnover cost v1c and v1c'? | recompute the daily exposure of every stream (lev_i x L_k x e_k, spec.compose and bookx vol_scale) on days its position is open; cost the absolute daily change at the liquid taker leg (5.5 + 0.5 bp) and at the measured per-tier leg; annual drag in % and the Sharpe change, IS and HO | bookv1 backtest inputs (BT.load_v), BOOKX streams, COSTAUD tiers | whether BOOKX's caveat matters for the Fc / FcP comparators; a rebalance band (user) only if the drag exceeds 0.5 % a year |
| 2 | **D-V1C-FUNDMARK** | How much funding does the books' entry-priced convention leave out of v1c' WS16 legs? | re-price each leg's settlements at the mark (AUD-ER-FUND's convention) instead of the entry; change in book return IS / HO | BOOKX stream trade tables, lake funding, mark 1h | a disclosure for the Fc / FcP reads (frozen code stays unchanged; user) |
| 3 | **D-V1C-SWEEP** | What would EXECCOST's sweep cost and AUD-PEGT's +0.4-0.6 bp add to WS16 peg entries? | add the per-tier per-average-fill cost and the posting-lag cost to each entry; change in mean R per trade | er_trades, published numbers | whether any book number moves (PKTAUD's 0.005-0.010 R suggests not) |
| 4 | **D-SWEEP-RULE** | How much of the sweep share and penalty survives an optimistic fill rule? | re-run the peg simulator with a touch-fill rule (fill on any print at the limit) on 3 symbol-days per tier; sweep share and D under both rules | c3 cache, peg_sim | SWEEP premise: whether a per-fill term may be sized on the queue-safe numbers |
| 5 | **D-LIQ-COV-PEG** | What share of peg fills falls in minutes the liquidation collector was down? | count fills against INFRAUD's connection mask | peg_flags, INFRAUD mask, liqcost | SWEEP premise (MEC-SWEEP-LIQ's coverage) |
| 6 | **D-XV-COINC** | How often do our decisions start inside an adverse spike window? | count COSTAUD taker decisions, WS16 entries (Nov-Dec) and AI session decided_at times on the 11 coins inside REP-RV4-XV7 spike windows, by side and venue | costaud taker, er_trades, data/sessions, leg_events | XVLEG materiality (MEC-XV-ENTRY, MON-XV-NOCHASE) |
| 7 | **D-SPOTLEG-BE** | Per long trade, does funding exceed the spot leg's extra cost? | arithmetic at the confirmed spot fee: share of HO and IS long trades with F_R > dC_R, and the totals | er_trades, lake funding, COSTREP / COSTAUD, the account's spot fees | SPOTCOST premise; the user's fee confirmation |
| 8 | **D-XS-CTRFLAG** | What does the per-coin basis flag look like centred on a trailing 7-day per-coin median? | replay on the xs.json archive with TRT-BASISSD's scale and k matching the flat flag rate; flag share and top-5 share | xs.json archive | queue-4 implementation parameters (desk) |
| 9 | **D-LATE-FEEDS** | Are the feeds the LATEREAD2 reads need being written, and when would the disk floor stop each? | last write and daily volume per feed (xvenue, xs.json, flow_3s perp and spot, session files, deribit_svi live fits) against the free-disk projection | file timestamps, disk | LATEREAD2 premise; data gap 1 |
| 10 | **D-XSV4-PIN** | Is every v4 line from the frozen 11-16 weights, aligned to its forecast hour, and are hours missing? | hash and timestamp checks; hourly gap count | live_xs_v4 journal | AUDIT3 premise |
| 11 | **D-DERIBIT-REC-RET** | Which deribit_rec days will the 60-day retention prune before D-TCAL-3 (about 01-25) and AUD-SVIX-INPUT's read (01-27)? | list recorder days and their prune dates at today's disk path | deribit_rec | data gap 3 (the user's decision) |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, about 2-3 at a time)

**No job may run from 2026-12-30 20:30 UTC to 2027-01-01 02:00 UTC** (the BiG360 scanner window, queue 13). SESSIG finished while this file was written (fca818a); TRENDCOST holds one light slot (started 23:10 UTC on 12-29), so one or two slots are free.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **Exact-check block** (11 D-ids) | the next free slot | light, `--mb 600 --threads 1`; about 1 h | D-V1C-RESCALE recomputes exposures with spec.compose (small); D-SWEEP-RULE runs peg_sim on 12 symbol-days |
| 2 | **LATEREAD2** registration (premise D-LATEREAD2-P: six parent reproductions + D-LATE-FEEDS; then the block and the ledger entries) | as soon as a slot frees, **and committed before 2026-12-30 20:30 UTC** | light, `--mb 1000`; 1-2 h | No statistic runs now. Reads 2027-02-03 (MEC-RV4-LEG-L, TRT-BASISCTR-L, REP-AS1-SPOT-L, AUD-PEGT-L), 03-02 (MEC-TFOPEN-SLIP-L), 07-02 (SURF-POOL-L) |
| 3 | **SWEEP** (D-SWEEP-P, then TRT-SWEEP-SHARE, MEC-SWEEP-LIQ, MEC-AS1-CLUSTER, OSA-SWEEP-OWN, MEC-SWEEP-D3, MON-SWEEP-TAKE) | after item 1 (needs D-SWEEP-RULE, D-LIQ-COV-PEG) | light, `--mb 1000`; 2-3 h | Stored tables only (pegx, peg_flags, events_peg_symbols with column selection, liqcost, d3 states). Fits before the window |
| 4 | **XVLEG** (D-XVLEG-P, then REP-RV4-LEG-3S, MEC-XV-ENTRY, TRT-BASISCTR-TF, MON-XV-NOCHASE) | start by about 12-30 14:00 UTC, otherwise from 2027-01-01 02:00 UTC | light, `--mb 1200`; 2-4 h | flow_1m mids for 5,142 events (light), flow_3s on 3 check days; xvenue 1-minute mids |
| 5 | **AUDIT3** (D-XSV4-PIN, then AUD-XSV4-Q90, MEC-TFSTOPSLIP-SESS) | any free slot before the window, or after it | light, `--mb 600`; under 1 h | journal + 1h bars; COSTAUD stop rows |
| 6 | **SPOTCOST** (D-SPOTCOST-P incl. D-SPOTLEG-BE, then REP-PEGFILL-SPOT, AUD-SPOTLEG) | from 2027-01-01 02:00 UTC, once the user confirms the account's spot fees | light, `--mb 1200 --threads 1`; 3-4 h | spot flow_3s one day at a time (November archive, December lake until the prune, about 02-10) |

Items 1-3 fit before the window in the slots SESSIG freed; item 2 has the hard deadline and goes first if only one slot is free. If TRENDCOST still holds its slot at 12-30 12:00 UTC and item 2 is not committed, run item 2 alone and move items 4-5 after the window.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Disk path** (PIPELINE 12g: the Hugging Face archive waits for HF_TOKEN; 24.7 GB of flowmaintain undo copies in data/lake_backup). Free today 29.9 GB; the 20 GB floor arrives about 2027-01-14 (D-JAN-FEEDS) | frees 18-40 GB | every LATEREAD2 read: January flow_3s (perp and spot), xvenue files and xs.json snapshots must be kept to 02-01 and beyond | **high**: the floor comes before the 02-03 reads |
| 2 | **The account's Bybit spot fee schedule** (maker / taker, and whether a VIP tier applies) | KB, no download | AUD-SPOTLEG, D-SPOTLEG-BE (section 4 assumes the public VIP0 0.10 % / 0.10 %) | medium (SPOTCOST runs after the window) |
| 3 | **deribit_rec retention** (60 days): archive recorder days before they are pruned | about 42 MB a day | D-TCAL-3 (about 01-25) and AUD-SVIX-INPUT's read keep their quote history | medium |
| 4 | A January-February MSTAPE extraction from flow_3s (TFREP's pending call) | a few hundred MB | MEC-TFOPEN-SLIP-L | low-medium |
| 5 | Spot book subscriptions for more perp coins in the flow collector (a config change) | about 0.1-0.3 GB a month | the perp / spot leg beyond 20 pairs (REP-RV4-LEG-3S's universe); spot cost for more server-package coins | low |
| 6 | Restart the read-only cTrader FIX QUOTE recorder (QUOTE session only; the user's process) | about 80 MB a day | a TradFi perp-vs-underlying leg | low |
| 7 | New listings in the flow collector (carried from IDEATION-11) | about 0.1-0.3 GB a month | NEWL-1 | low |

## 10. Below the cut (kept for later rounds)

- **A no-trade band on v1c' rescaling** (book overlay, cap 0.03): only if D-V1C-RESCALE finds a drag above 0.5 % a year.
- **TRT-VOV-BN and AUD-STOP-VOV** (IDEATION-11, post hoc, 0.03): carried unchanged.
- A sweep-conditional per-fill E[R] term as a paper version: only after TRT-SWEEP-SHARE or MEC-AS1-CLUSTER supports and D-SWEEP-RULE bounds the simulator.
- MEC-XV-ENTRY-L and TRT-BASISCTR-TF-L: registered with their blocks only if the premise's power is below 0.5 (IP-1).
- A spot-reference entry check on all 20 pairs: only if REP-RV4-LEG-3S supports on the 13 off-tape pairs.

## 11. Caveats

- **One regime for the flow-based claims.** SWEEP, XVLEG, SPOTCOST and AUDIT3 read November-December 2026, Christmas included. Parts are an internal split, not an LLM-cutoff holdout. LATEREAD2 is the out-of-regime check.
- **The fill model is a simulator.** Every sweep id inherits COSTAUD's queue-safe rule, under which every fill is a trade-through. D-SWEEP-RULE must bound the artefact before any per-fill term is sized.
- **Several candidates extend results seen today.** REP-PEGFILL-SPOT and REP-RV4-LEG-3S replicate supported mechanisms on new books; TRT-BASISCTR-TF was seen descriptively (0.61); MEC-TFSTOPSLIP-SESS and SURF-POOL-L are post hoc and priced at 0.03. AUD-PEGT-L and MEC-TFOPEN-SLIP-L are later reads added after inconclusive results (disclosed in each).
- **AUD-SPOTLEG rests on an assumed fee.** Section 4 uses Bybit's public VIP0 spot schedule. If the account pays less, the margin grows; if more, the candidate may close at D-SPOTLEG-BE.
- **Judged powers are rough.** Each premise must replace them with a pilot SE of the same estimator over at least two days (MICROREP's lesson: a one-day pilot under-stated the SE by 2x; COSTSESS's lag-4h pilot under-stated the fill SE).
- **The later reads depend on disk and feeds.** If the disk floor stops the xvenue recorder, the xs.json archive or flow_3s retention in January, LATEREAD2's reads become data-failed. D-LATE-FEEDS and data gap 1 decide.

## 12. Raw idea index (86)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | perp leg of 3 s perp / spot spikes on 20 pairs | KEEP | REP-RV4-LEG-3S |
| R02 | the sweep penalty on spot pegs | KEEP | REP-PEGFILL-SPOT |
| R03 | the Bybit leg on January 2027 | KEEP | MEC-RV4-LEG-L |
| R04 | per-symbol sweep share as a trait | KEEP | TRT-SWEEP-SHARE |
| R05 | sweeps in liquidation-cluster minutes | KEEP | MEC-SWEEP-LIQ |
| R06 | the cross-venue leg at our own decision times | KEEP | MEC-XV-ENTRY |
| R07 | long trend legs in spot vs perp funding | KEEP | AUD-SPOTLEG |
| R08 | basis centre in January | KEEP | TRT-BASISCTR-L |
| R09 | extreme-candle clustering before posting | KEEP | MEC-AS1-CLUSTER |
| R10 | xs.v4 shadow vol band calibration | KEEP | AUD-XSV4-Q90 |
| R11 | TradFi basis centre persistence | KEEP | TRT-BASISCTR-TF |
| R12 | own-history daily sweep forecast | KEEP | OSA-SWEEP-OWN |
| R13 | spot AS1 in January | KEEP | REP-AS1-SPOT-L |
| R14 | D3 state at posting and sweeps | KEEP | MEC-SWEEP-D3 |
| R15 | posting-lag peg cost in January | KEEP | AUD-PEGT-L |
| R16 | US-open TradFi stop tail in 2027 | KEEP | MEC-TFOPEN-SLIP-L |
| R17 | per-symbol taker list | KEEP | MON-SWEEP-TAKE |
| R18 | no-chase deferral during spikes | KEEP | MON-XV-NOCHASE |
| R19 | TradFi stop slip by session | KEEP | MEC-TFSTOPSLIP-SESS |
| R20 | SURF density pool in 2027 | KEEP | SURF-POOL-L |
| R21-R31 | uncosted rescaling turnover; entry-priced funding in the books; sweep and lag costs on WS16 entries; touch-fill bound; liquidation coverage of fills; spike coincidence with our decisions; spot-leg fee arithmetic; centred basis flag replay; LATEREAD2 feeds; v4 line pinning; deribit_rec retention | D | D-V1C-RESCALE, D-V1C-FUNDMARK, D-V1C-SWEEP, D-SWEEP-RULE, D-LIQ-COV-PEG, D-XV-COINC, D-SPOTLEG-BE, D-XS-CTRFLAG, D-LATE-FEEDS, D-XSV4-PIN, D-DERIBIT-REC-RET |
| R32 | sweep share by session | VAR | TRT-SWEEP-SHARE arm |
| R33 | per-symbol sweep penalty persistence | VAR | TRT-SWEEP-SHARE arm |
| R34 | strictly-before decomposition on spot | VAR | REP-PEGFILL-SPOT arm |
| R35 | TradFi pegs at zero maker fee | VAR | MON-SWEEP-TAKE arm |
| R36 | extreme candles with a liquidation print inside | VAR | MEC-SWEEP-LIQ arm |
| R37 | per-pair leg share persistence | VAR | REP-RV4-LEG-3S arm |
| R38 | 3 s vs 1-minute leg | VAR | REP-RV4-LEG-3S arm |
| R39 | WS16 entry times inside spike windows | VAR | MEC-XV-ENTRY arm |
| R40 | basis change over a long hold | VAR | AUD-SPOTLEG arm |
| R41 | spot maker entries | VAR | AUD-SPOTLEG arm |
| R42 | v4 24h rel band coverage | VAR | AUD-XSV4-Q90 arm |
| R43 | v4 vs the printed log-HAR-t band | VAR | AUD-XSV4-Q90 arm |
| R44 | synthetic +13 min anchors | VAR | AUD-PEGT-L arm |
| R45 | commodity vs stock / ETF stop slip | VAR | MEC-TFSTOPSLIP-SESS arm |
| R46 | v1c' trend legs at measured costs | DUP | PKTAUD AUD-ER-MEAS |
| R47 | maker exits for signal exits | DUP | H-CB-SX1, EXECV1C |
| R48 | peg window length | DUP | EXECV1C |
| R49 | 30 s wait after an adverse candle | DUP | MON-AS1-DELAY-L |
| R50 | per-coin trend funding | DUP | TRT-TRENDFUND |
| R51 | per-trade funding forecast | DUP | OSA-ERFUND-FC (TRENDCOST) |
| R52 | per-symbol MMR in the liquidation map | DUP | AUD-LQMAP-MMR, -L |
| R53 | TradFi session sigma, first passage, 4h, reopen | DUP | SESSIG |
| R54 | D3 on other venues | DUP | REP-D3SE-XV, -L |
| R55 | basis sd trait in January | DUP | TRT-BASISSD-L |
| R56 | closure speed in January | DUP | TRT-RV4HL-L |
| R57 | v1c' K1, flat-coin marks, ZEC slot | DUP | V1CFWD |
| R58 | option half-spread redesign | DUP | D-TCAL-3 |
| R59 | Coinbase premium | DUP | H-CB-F1 |
| R60 | AS1 sweep penalty on January perps | DUP | MEC-AS1-PEGFILL-L |
| R61 | bankruptcy offset by risk-limit tier | LOW | no reader |
| R62 | largest liquidation print at bankruptcy prices | LOW | IDEATION-11 |
| R63 | tape depth vs measured taker walk | LOW | depth cap never binds |
| R64 | 'implied vol high' vs next-day RV | LOW | information-only word |
| R65 | sweeps on flow_1m | LOW | MEC-AS1-1M contradicts |
| R66 | xvenue leader score | LOW | no consumer |
| R67 | OPTW2-B5 on real quote mids | LOW | monetisation exhausted |
| R68 | variance-premium shape per surface cell | LOW | no decision |
| R69 | printed geometry levels hold vs break | LOW | near-martingale (E12) |
| R70 | COST-SESS later read | LOW | rho 0.998 |
| R71 | pre-posting spread / 3 s vol / imbalance as sweep conditioners | EXH | incremental conditioners; H-F5 |
| R72 | consensus gap as a direction predictor | EXH | premia as predictors |
| R73 | option-implied FOMC event variance | EXH | 'X beyond Y' |
| R74 | DVOL / ATM IV as sigma or VOLTF input | EXH | incremental |
| R75 | option-implied skew for the stop prior | EXH | option-implied inputs |
| R76 | funding-settlement timing of trend exits | EXH | E1 |
| R77 | sweeps around 4h closes | EXH | bar-close crowding |
| R78 | sweeps on live maker fills | POW | 14 entries |
| R79 | xvenue check on live entries | POW | a handful |
| R80 | TradFi pegs on NYSE holidays | POW | 3 days |
| R81 | ETH-only option relative value | POW | 31-44 signals |
| R82 | perp / spot leg beyond 20 spot books | DATA | data gap 5 |
| R83 | TradFi perp vs underlying stock | DATA | data gap 6 |
| R84 | v1c' realised vol vs target | CLOSED | published 10.04 / 10.12 % |
| R85 | spot legs for trend shorts | CLOSED | spot cannot be short without borrowing |
| R86 | v1c' rescaling no-trade band; TRT-VOV-BN / AUD-STOP-VOV | CUT | section 10 |
