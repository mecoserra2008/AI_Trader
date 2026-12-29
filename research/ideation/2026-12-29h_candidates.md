# IDEATION-8 2026-12-29h: today's new data (ms-tape stop events, 1m mark klines, the all-perp panel, the announcements refresh), audits of the deterministic decision inputs, and the forward health of book v1c (charter v3)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). Section 7 lists 24 exact checks (D-ids) that need no prior. Several of them look like live bugs in the v1c forward loop; they should run first.

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - research/reports/meta3_2026-12-29.md (charter v3: kind caps, PS-1, IP-1, RB-1, SC-1, AC-1) and meta2_2026-12-27.md (exhausted list);
  - the seven earlier ideation files research/ideation/2026-12-29{,b,c,d,e,f,g}_candidates.md and their CSVs (no candidate repeated);
  - research/PIPELINE.md at origin/main 9501799 ('Done recently', the queue, the forward reads);
  - the 2026-12-29 reports rulelive (+ premise), costaud, costtrt, costrep, risktrt, modelrisk, dchk6, d3x, xvrep, repl2b and flow3s_archive (DATAOPS).
- **Live code read (comparators):**
  - sizing and the stop budget: crates/at-risk/src/live.rs:10, :598-609 (unit_loss, max_loss_usd), :884, :930-932; config/risk.yaml:28, :32-34, :61, :70, :80-83;
  - the E[R] gate: src/ai_trader/agent/session.py:90-112 (entry_cost_bps, net_er); agent/trend_sleeves.py:78 (PRIOR_NET_R), :296-310 (_costs, net_r); execution/gate.py:34-53, :553-596;
  - the packet: agent/decision.py:69 (MAX_PACKET_RULES 8), :350-366 (packet_rules; :361 hard-codes asset_class crypto; :364 cuts at 8 after the per-symbol loop); research/playbook.py:191 (cell parse), :549-583 (select);
  - stop triggers: config/settings.yaml:16-17 (stop MarkPrice, TP LastPrice); crates/at-bybit/src/trading.rs:165-175, :318-319; crates/at-exec/src/bybit.rs:105, :114;
  - the v1c forward loop: src/ai_trader/research/bookv1/forward.py:210-224 (spec_a_exits), :229-243 (kill_rules); bookv1/backtest.py:172 (K1 first 100 trades, mean R < -0.30); bookv1/v1c.py:24-25; bookv1/forward_prime.py:246, :258; research/compare_build.py:108-119 (per-day exit booking); scripts/ops/desk_start.sh:83 (bookv1_fwd loop);
  - the data preparation: src/ai_trader/research/mstape.py (docstring: event fields), costaud/common.py:42-44 (tiers), costaud/stats.py:115.
- **Loop state read directly (small files, no statistic):** data/research/bookv1/forward/{LATEST.md, status.json, status_v1c.json, cycles.jsonl, exits.jsonl}; data/research/bookv1_prime/forward/{status.json, cycles.jsonl, entries.json}; logs/bookv1_fwd_2026122{6,7,8}.log, logs/bookx_fwd_20261228.log.
- **One light pilot** under the governor (`--mb 900 --slots light --threads 1 --name ideation8`). It returned counts, ranges and hashes only. No slip value, quantile, mean or outcome was computed.
  - **mstape**: mid tier 210,266 events, 80 symbols, 36 days (2026-11-09..12-28), 1,020 symbol-days, 87,112 distinct trigger seconds, 261 not found, 6,376 with px_q NaN; by stop distance k = 1 / 2 / 4 sigma_1h: 95,137 / 72,347 / 42,782. Illiquid tier 489,139 events, 162 symbols, 2,328 symbol-days, 183,697 trigger seconds, 672 not found, 32,312 px_q NaN. **83,685 mid events (40 %) sit on 19 coins that have 1m mark klines**, including TSLAUSDT and XAUUSDT (see D-ST-1).
  - **markk**: 25 symbols x 84,200 minutes, 2026-11-01 00:00 .. 2026-12-29 11:19 UTC, columns ts / open / high / low / close.
  - **allperp**: 1,127 perps, 288 closed (188 crypto, 99 innovation, 1 stock). Closures by month 2024-12..2026-12: 4, 11, 5, 11, 13, 5, 7, 9, 3, 7, **58 (2025-10)**, 16, 11, 9, 14, 11, 21, 8, 14, 11, 4, 3, 9, 5, 19. Daily klines carry turnover.
  - **events_refresh**: 17,652 rows, 200 with known_ts after the WMN build: 21 delist_perp, 8 delist_spot, 8 x_delist, 15 x_listing, 44 maintenance, 29 tradfi, 11 macro, 46 other (154 Bybit, 29 KuCoin, 5 OKX, 11 macro, 1 DefiLlama).
  - **lake 1h (2026)**: 92 symbols; **ZECUSDT absent**; XRP, HYPE, ETH, BTC present.
  - **BOOKX spec cache last spec_a day**: **ETHUSDT 2026-12-19**, AVAXUSDT 12-24, BTCUSDT 12-25.
  - **sessions**: 194 on disk, 193 with more than one candidate symbol; candidates carry no asset_class field; sleeves: trend_tsmom30 1,222, trend_zoo_ew 843, trend_4h 290, bookv1_specA 48, shock_regime 8.
  - sha256[:16] of the pinned comparators: decision.py e7700e6c545b066f, playbook.py 932fa84ad0b64739, gate.py 37162ce138d1bde8, session.py c9fa89bb5c039e3e, trend_sleeves.py 8f942fc98a493223, risk.yaml eaf6db4b90207623, fees.yaml eb6eb5287a15e211, at-risk live.rs 7e6255bf1748e9a3, bookv1/forward.py 511bf60ed4b24f54, bookv1/v1c.py d04b5e1c405cd1d7, forward_prime.py ea816cb44696cda5 (equals its frozen hash), compare_build.py 079f5889640c23e6 (equals its frozen hash), mstape.py 6a8176ad1006805e, rules.yaml 3b8a7a98466ea130 (after RULEFIX 3533aea).
- **Seen before writing (disclosed):** COSTAUD's 3 s stop numbers and its calibrated reading (mid p99 about 31 bp against 25; illiquid about 31 against 60); COSTTRT's stop-tail trait result (0.21, contradicts); the v1c loop files listed above, including the 13 rows of exits.jsonl (their R values are quoted in D-V1C-1 because they are the evidence of a bug, not of an effect).
- Files: this report and `research/ideation/2026-12-29h_candidates_top20.csv` (round 7's columns).

## 0. Summary

- **Raw ideas screened: 72.** 20 are specified candidates (section 6). 24 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| D | exact check: a bug, a count, a replay or a mechanics count (section 7) | 24 |
| DUP | registered id, running programme, forward read, queued item or an earlier round's candidate | 11 |
| LOW | no decision would use the answer | 6 |
| POW | underpowered on the data on disk | 5 |
| VAR | folded into a kept candidate as an arm | 3 |
| EXH | on the exhausted list | 2 |
| POSTHOC | outcome already printed | 1 |

(The D row counts checks, several of which were born from one raw idea; KEEP + DUP + LOW + POW + VAR + EXH + POSTHOC = 48 raw ideas plus 24 D-ids.)

- **Five programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-7). '(uncapped)' uses analyst / 3 without the v3 kind caps.

| # | programme | primary | prior | candidates | prior sum | power-weighted | programme EIV | (uncapped) |
|---|---|---|---|---|---|---|---|---|
| 1 | **STOPTAPE**: the stop budgets on the millisecond tape (settles the mid 25 vs 35 bp decision) | AUD-STOPB-MID | 0.200 | 6 | 0.87 | 0.64 | **1.26** | 1.49 |
| 2 | **MARKSTOP**: MarkPrice vs LastPrice stop triggers on 1m mark klines (X01, registered 'the day mark 1m data exist') | AUD-TRIG-NET | 0.167 | 6 | 0.67 | 0.46 | **1.04** | 1.45 |
| 3 | **PKTAUD**: the deterministic decision inputs: E[R] costs, the packet's rule selection, paper fills | AUD-ER-MEAS | 0.250 | 3 | 0.65 | 0.50 | **0.91** | 0.91 |
| 4 | **SURVFREE**: survivorship-free and forward re-measurements on the all-perp panel and the notice feed | REP-FREAD-AP | 0.200 | 3 | 0.36 | 0.24 | **0.56** | 0.74 |
| 5 | **FWD8**: forward registrations (v1c later read; the D3 own-state lead) | BK-FC-L | 0.030 | 2 | 0.06 | 0.03 | **0.25** | 0.84 |

Plus **V1CFWD**, a block of 8 exact checks on the v1c forward loop (section 7.1). It has no prior and no EIV, but it is the most urgent item here.

- **What the screen found before any test (section 7):**
  1. **The v1c loop's spec-A kill monitor counts open trades as exits, once a day.** exits.jsonl holds 13 'exits' on 5 coins over 4 days; SUIUSDT 'exits' on 12-24, 12-25, 12-26 and 12-27 at +6.8, +6.8, +7.1, +7.1 R. compare_build.py books each walk's trades by exit day (:116-119), and the open trade appears to be booked at the latest bar, so it re-'exits' daily. K1 reports mean +5.09 R over '13 trades' while the book is down 0.69 %. K1 (first 100 trades, mean < -0.30 R) would reach its count in about 25 days on duplicates and could neither fire nor stay silent correctly (D-V1C-1).
  2. **ETHUSDT has no forward marks.** Its BOOKX spec cache stopped at 2026-12-19; coverage 0.0 on every forward day; bookx_fwd logs 'failed: []' (silent). H-BOOKV1-Fc's success rule needs streams holding 70 % of the budget marked on 80 % of days (D-V1C-2).
  3. **ZECUSDT is not in the lake**, so the v1c' (H-BOOKV1-FcP) ZEC slot, 1/6 of its crypto sleeve, can never mark (forward_prime.py:258, 'own_rewalk_skip_no_lake_data') (D-V1C-3).
  4. **H-BOOKV1-Fc's single 182-day read has power of roughly 0.3-0.4** at the backtest Sharpe (NW t >= 1.04 needed; t ≈ SR x sqrt(0.5 y)). No later read exists. BK-FC-L proposes one (D-V1C-6).
  5. **RULEFIX re-labelled the 4h / daily rules in text, but playbook.py:191 still reads any 'R9' in the WHEN.** If the new text says '4h cell R9', the packet still shows the rule on 1h-R9 states. A 63-state re-simulation on rules.yaml 3b8a7a98 settles it in seconds (D-PK8-3).
  6. **packet_rules fills its 8 slots symbol by symbol** (decision.py:358-364). In 193 of 194 sessions there are several candidate symbols; the later candidates' state rules are cut first (D-PK8-1). It also hard-codes asset_class 'crypto' (:361): latent for TradFi or stock trend candidates (D-PK8-2).
- **The decisive mid stop-budget test (AUD-STOPB-MID).** On the 210,266 mid-tier stop events, compute each event's slip beyond the stop level for the fill a live stop gets: the exit-side VWAP for USD 100 from the first through-print, or the last print 300 ms later if worse; events that do not reach USD 100 in the window take the window's worst print. Statistic: the pooled p99, with a 36-day block bootstrap. **Decision rule fixed in advance: the new budget is the smallest of {25, 35, 45, 60} bp that the one-sided 95 % upper bound of p99 does not exceed, in both November and December.** A mark-trigger bracket on the 19 coins with 1m mark klines (84k events) moves the answer one step up if the late-fill bracket exceeds it. The cost of raising is small (about 1.5 % smaller size at a 4σ_4h trend stop, about 10 % at a 1σ_1h desk stop), so a bound that straddles 25 resolves to 35 by the rule.
- **Recommended first three** (section 8):
  1. **V1CFWD exact checks** (light, minutes). D-V1C-1..3 are probable live bugs in a running forward read, and ZEC must be decided before its slot's first signal.
  2. **STOPTAPE** (premise D-STOPTAPE-P, then AUD-STOPB-MID and its secondaries). Light; reads 76 MB of per-symbol files. It settles a pending user decision.
  3. **MARKSTOP** (premise D-MARKSTOP-P, then AUD-TRIG-NET). It reuses the flow_3s archive for fills and settles PIPELINE queue items 4 and 9.

  PKTAUD takes the next light slot. SURVFREE and FWD8 are mostly registrations.
- **Expected yield, honestly.**
  - The 20 priors sum to **2.61**; weighted by judged power, **1.87**.
  - Replications and mechanical measurements ran above their priors today (REPL 3/4, REPL-2b 4/5, COSTREP 3/4). Read this round as **3-6 strict supports**, mostly the near-mechanical ones: MEC-3SCAL, MEC-STOPK, MEC-STOPLAT, REP-WICK-1M, AUD-ER-MEAS (a cost-immateriality claim on a large sample) and likely AUD-STOPB-MID.
  - The value is in decisions, not in survivors: the mid stop budget, the stop trigger, packet hygiene. The largest single value is in the V1CFWD checks, which need no prior.
  - No candidate is a trade, a monetisation, a new weekly XS characteristic or an 'X beyond Y's history' forecast.

## 1. Charter v3, and how this screen applies it

| v3 element | how this screen applies it |
|---|---|
| Kind caps (audit 0.30, replication 0.20, trait 0.15, mechanical 0.10, event / overlay / post hoc 0.03, 'X beyond Y's history' 0.02) | Prior = min(analyst / 3, cap). Kinds kept: desk audits (7), replications (3), mechanical measurements (8), a book later read priced as monetisation (0.03), two post hoc re-tests (0.03). REP-WICK-1M re-measures H-MEC-WICK on overlapping months at finer resolution, so it is priced as mechanical (0.10), not 0.20 |
| PS-1 premise step | Each programme's D-0 reproduces its comparator before registration:<br>- STOPTAPE: costaud.common.max_loss_usd = at-risk live.rs max_loss_usd on 3 journaled live trades; COSTAUD's 3 s p99 per tier rebuilt from meas/full/stop exactly; mstape's trigger print vs the 3 s candle on 3 symbol-days (DATAOPS did GRAM);<br>- MARKSTOP: markk 1m mark aggregated to 1h = lake mark 1h (from 10-01) on 3 coins x 3 days; trading.rs:319 and settings.yaml:16 confirm MarkPrice;<br>- PKTAUD: session.net_er on 3 journaled intents = the journaled net_er_r; trend_sleeves.stream on packet S20261229-0809 (RULELIVE did this exactly); packet_rules on 3 real sessions;<br>- SURVFREE: READAUD's fread.origin_features on 3 allperp perps = its altwk values on the overlap;<br>- FWD8: v1c.cycle replay of the existing first-seen marks |
| PS-1 proxy rule (b) | Two proxies are named and checked before any outcome: (i) the tape stop trigger is a last-price through-print, while live stops trigger on MarkPrice (handled by the mark bracket and MEC-MARKLAG); (ii) markk's mark is 1-minute OHLC, so in-minute order is unknown (bounds, never point values) |
| PS-1 metric sanity (d) | px_q NaN (6,376 mid / 32,312 illiquid) has a declared fill (worst_3000), and NaN is filtered explicitly before any quantile (COSTAUD's polars NaN slip) |
| TW-1 | Nothing is tuned. Budget grids, TOST margins and windows are fixed here |
| IP-1 | Later reads where HO power is below 0.5: REP-LOWVOL-AP-L (2027-07), AUD-PKT-AVOID-L (2028-01, with RULELIVE's later reads), BK-FC-L itself |
| RB-1 | Each run refuses to start until its D-0 output exists with every check passed |
| SC-1 | None is a trading claim: `tier3a_eligible: false`, `tier3a: false` |
| AC-1 | This file was committed on a fetched base with one captured BASE, a push without force and compare-and-swap on local main |
| Exhausted list | REP-LOWVOL-AP re-measures the low-vol survivor (E11's open region), not a new characteristic. MEC-MARKLAG is a cost measurement, not a forecast conditioner |
| Principle 1 (LLM never backtested) | PKTAUD audits what the packet and the engine compute (rules shown, card numbers, cost inputs). AUD-PKT-AVOID tests the rules' claims on the deterministic trend stream, never the LLM's decisions |

## 2. Data inventory delta (new on disk today)

| dataset | location | verified today | consequence |
|---|---|---|---|
| ms-tape stop events | data/research/mstape/events/<SYM>.parquet (76 MB) + events_index | 699,405 events; mid 210,266 / illiquid 489,139; 36 days 11-09..12-28; 45 columns incl. px_q, beyond_{0,100,300,1000,3000}, worst_{1000,3000}, trig_rpi | STOPTAPE. Liquid tier absent (H-WS10-3 already measured it). The public dumps stay online, so the tape is re-streamable (D-ST-3) |
| 1m mark klines | data/research/markk/ (22 MB) | 25 coins, 84,200 minutes each, 11-01..12-29 11:19, no gaps | MARKSTOP; the mark bracket of AUD-STOPB-MID (19 of the 25 have mid or illiquid events) |
| flow_3s archive | data/archive/flow_3s/ (17.9 GB) | 11-07..12-27, sha-verified | 3 s last-price paths for the mark-trigger fills and for AUD-PAPERFILL. Read per day and symbol; never copied |
| All-perp Bybit panel | data/research/allperp/ (56 MB) | 1,127 perps (288 closed); daily klines with turnover from 2024-12-01; funding; 4h OI | SURVFREE; D-AP-1 / D-AP-3. **Earlier survivorship work already used altwk (778 perps incl. closed, to 12-18)**, so allperp mainly adds 349 perps (TradFi and innovation types), 10 days, and a forward collector |
| Announcements refresh | data/research/wmn/events_refresh.parquet | +200 rows after 11-27 22:40; 21 delist_perp, 8 x_delist | D-AP-2 (notice-to-close lag), D-AP-4 (SURV unblocked), LIFE2A-F |
| Binance to 12-28 + 1h / 4h cache | relx, casclong/bn1h, data/research/rulelive/bn/ | 157 files extended; 7 held back | AUD-PKT-AVOID's Binance arm |
| v1c loop state | data/research/bookv1{,_prime}/forward | Fc days 0; v1b days 2 (12-24, 12-25); FcP days 0 | V1CFWD |

## 3. Method

- **Generation.**
  1. For each new dataset: which pending decision or registered later read it touches (PIPELINE queue 4, 5, 9, 10, 12; META3 data gaps 1, 2, 5).
  2. Every deterministic input on the path from candidate to order: the packet's rule list, the card numbers, net_er / PRIOR_NET_R, max_loss and its stop budget, the stop trigger, the paper fill model.
  3. The v1c forward chain end to end: BOOKX producers -> v1b marks -> v1c derivation -> kill rules -> the read's success clauses.
  4. Survivors and desk numbers whose evidence universe excluded closed perps.
- **Screens, in order:** a live decision uses the answer; novelty against the registry, the running programmes (SIGREP + OLDREAD), the ledger and rounds 1-7; the exhausted list; a measurable truth on disk; power; look-ahead; then prior and EIV.
- **Prior:** min(analyst / 3, v3 kind cap). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-7.
- **Statistics (house rules):** log returns where a return is involved; bp beyond the stop level for slips (side-signed, > 0 = worse); day clusters for stop events (stop tails follow crash episodes, COSTTRT); week or symbol x week clusters for panels; the 2026-07-01 split where data span it, otherwise Part A November / Part B December (one regime, disclosed); Holm within a candidate's arms; Sidak / DSR at `ledger.n_trials(family)` as the harsh reading; TOST for null claims at margins fixed here; MDE = 2.49 x SE (one-sided 5 %, 80 % power).
- **Where a number has an exact answer it is a D-check, not a hypothesis.** Bugs, roster counts, replays, notice-to-close lags and power calculations are exact.

## 4. The stop-budget and trigger decision, laid out

| item | now | evidence so far | what is open | candidate |
|---|---|---|---|---|
| mid stop budget | 25 bp (risk.yaml:82; inside the USD 2 worst case, live.rs:10) | COSTAUD 3 s p99 84.8 bp (an upper bound; fills 3-6 s late); calibrated by the liquid tier's 2.8x, about 31 bp | the user's 25 -> 35 call (queue 5) | **AUD-STOPB-MID** |
| illiquid stop budget | 60 bp | calibrated about 31 bp | could fall to 45 (larger illiquid sizes, unless the USD 50 cap binds first: D-ER-3) | AUD-STOPB-IL |
| TradFi off-hours budget | the tier's | one TSLA stop at 133 bp pre-market | COSTAUD's '60 bp whatever the tier' | AUD-STOPB-TF |
| the 3 s method as an upper bound | factor 2.8 inferred from the liquid tier | none paired | rescaling COSTAUD / COSTREP stop numbers after pruning | MEC-3SCAL |
| stop distance | budgets per tier only | none | live trend stops are 4σ_4h; desk stops 1-2σ_1h | MEC-STOPK |
| latency | 300 ms in H-WS10-3 | none on mid / illiquid | the server package will have another latency | MEC-STOPLAT |
| stop trigger | MarkPrice (settings.yaml:16) | H-MEC-WICK: last-only 1h crossings recover 80 % within 1 h; mark/last gap a coin trait (0.70) | the cost side: mark triggers later in real moves | **AUD-TRIG-NET**, MEC-MARKLAG |
| the H-STOP1 stop cap | 4σ prior; the posterior drifts toward 6.0 (GATEAUD) | MAE measured on last-price bars | under a mark trigger the relevant MAE is the mark's | MEC-MAE-MARK |

**The economics, for the user.** At the USD 100 mid notional, 10 bp of unbudgeted slip is USD 0.10 over the USD 2 limit (5 %). Raising the budget by 10 bp shrinks size by 10 / (stop distance + costs): about 1.5 % at a 4σ_4h trend stop (about 640 bp on a mid coin), about 10 % at a 1σ_1h desk stop (about 80 bp). So the asymmetry favours the higher budget when the evidence is unclear, and the decision rule says so in advance. Which quantile defines 'worst case' (p99 here, as COSTAUD used) is itself the user's call; p99.5 and p99.9 are reported beside it.

## 5. Screening results

- **D (24).** Section 7.
- **DUP (11):**
  - SURV (queue 1; now unblocked by events_refresh: D-AP-4);
  - H-LIFE-1L, H-FIX-1L (point their readers at allperp; DATAOPS queue 12);
  - REP-WICK-F and REP-MARKGAP-F (FWDREP, January-February 1h);
  - H-AUD-DECAY-L (the pooled phi 0.85 lead from RISKTRT);
  - the per-coin stop-tail trait on the tape (COSTTRT's H-TRT-STOPSLIP contradicted at 0.21 on the 3 s method; a tape re-test would answer the same question with the same crash clustering);
  - D-PNR-1 (PRIOR_NET_R equals the live minimum; DCHK-5);
  - the TP trigger (MEC-TPWICK supports; settings.yaml:17 TP on LastPrice);
  - H-AUD-PTP (p_tp calibrated); MRA-NN-3 / MRA-SIG-2 (packet NN band and sigma units).
- **LOW (6):** per-hour stop budgets (one budget per tier is what the engine can use); TradFi trend-sleeve packet rules (no TradFi candidates yet; D-PK8-2 covers the latent bug); the R-PX-10 parse fix (RULELIVE specified it exactly; a user packet call); spot stop budgets (spot is not traded); the illiquid notional cap itself (a user hard number); the funding-interval switch on closed perps beyond H-FIX-1L.
- **POW (5):** live stop fills vs trigger (12 trades); REP-FIX5 on allperp's 10 new days (no new switch events at the cap expected); TAILX on closed perps (allperp is daily, TAILX vanishes at daily units); XAU / TSLA alone for a TradFi trigger verdict (kept only as the MEC-MARKTF arm); the R9-episode rules on Bybit after 11-15.
- **VAR (3):** the RPI share among trigger prints (an arm of MEC-RPI-TRIG's main claim); illiquid mark bracket (arm of AUD-STOPB-IL); the Binance arm of AUD-PKT-AVOID.
- **EXH (2):** a funding / OI conditioner for the stop-slip tail (incremental conditioner); a weekly XS characteristic from allperp beyond low-vol (META3 E11 rule).
- **POSTHOC (1):** COSTAUD's 'calibrated p99 about 31 bp' as a claim on the same 3 s numbers. AUD-STOPB-MID measures the tape instead, so it is not post hoc in its statistic, but its prior uses that reading (disclosed).

## 6. Full specifications, top 20 (ranked by EIV)

| rank | id | programme | kind | prior | V | F | L | EIV | judged power |
|---|---|---|---|---|---|---|---|---|---|
| 1 | AUD-STOPB-MID | STOPTAPE | desk audit | 0.200 | 4 | 0.9 | 2 | 0.760 | 0.75 |
| 2 | AUD-TRIG-NET | MARKSTOP | desk audit | 0.167 | 4 | 0.8 | 2 | 0.573 | 0.60 |
| 3 | AUD-ER-MEAS | PKTAUD | desk audit | 0.250 | 2 | 0.9 | 2 | 0.490 | 0.95 |
| 4 | AUD-PKT-AVOID | PKTAUD | desk audit | 0.167 | 3 | 0.8 | 2 | 0.440 | 0.60 |
| 5 | AUD-PAPERFILL | PKTAUD | desk audit | 0.233 | 2 | 0.8 | 1 | 0.393 | 0.70 |
| 6 | AUD-STOPB-IL | STOPTAPE | desk audit | 0.200 | 2 | 0.9 | 1 | 0.380 | 0.80 |
| 7 | REP-FREAD-AP | SURVFREE | replication (forward) | 0.200 | 2 | 0.9 | 1 | 0.380 | 0.90 |
| 8 | MEC-MARKLAG | MARKSTOP | mechanical | 0.100 | 3 | 0.8 | 2 | 0.280 | 0.80 |
| 9 | REP-LOWVOL-AP | SURVFREE | replication | 0.133 | 2 | 0.8 | 2 | 0.253 | 0.40 |
| 10 | MEC-MAE-MARK | MARKSTOP | mechanical | 0.100 | 3 | 0.7 | 2 | 0.250 | 0.70 |
| 11 | AUD-STOPB-TF | STOPTAPE | desk audit | 0.167 | 2 | 0.6 | 1 | 0.220 | 0.35 |
| 12 | MEC-3SCAL | STOPTAPE | mechanical | 0.100 | 2 | 0.9 | 1 | 0.200 | 0.95 |
| 13 | MEC-STOPK | STOPTAPE | mechanical | 0.100 | 2 | 0.9 | 1 | 0.200 | 0.85 |
| 14 | MEC-STOPLAT | STOPTAPE | mechanical | 0.100 | 2 | 0.9 | 1 | 0.200 | 0.90 |
| 15 | REP-WICK-1M | MARKSTOP | mechanical (re-measurement) | 0.100 | 2 | 0.9 | 1 | 0.200 | 0.90 |
| 16 | MEC-RPI-TRIG | MARKSTOP | mechanical | 0.100 | 2 | 0.9 | 1 | 0.200 | 0.90 |
| 17 | BK-FC-L | FWD8 | book later read | 0.030 | 5 | 0.9 | 3 | 0.195 | 0.50 |
| 18 | MEC-MARKTF | MARKSTOP | mechanical | 0.100 | 2 | 0.5 | 1 | 0.120 | 0.30 |
| 19 | LIFE2A-F | SURVFREE | post hoc lead (forward) | 0.030 | 3 | 0.8 | 2 | 0.112 | 0.30 |
| 20 | REP-D3OWN-F | FWD8 | post hoc lead (forward) | 0.030 | 3 | 0.7 | 2 | 0.103 | 0.50 |

Families are registry `family` labels mapped to research/ledger/trials.yaml by its regexes: DESKAUD, TRAIT, LIFE -> FORECAST; ws16_trend, BOOKV1-Fc -> TREND; xs_network -> XS.

---

### 1. AUD-STOPB-MID (STOPTAPE primary): the mid-tier stop budget on the millisecond tape

- **Claim.** The p99 of the slip a live mid-tier stop pays beyond its level exceeds the 25 bp budget inside the USD 2 worst case.
- **H0 / H1.** p99 <= 25 bp / p99 > 25 bp, in both parts (one-sided 95 % lower bound > 25).
- **Decision rule (fixed now, the actual deliverable).** New mid budget = the smallest B in {25, 35, 45, 60} bp with the one-sided 95 % upper bound of p99 <= B in **both** parts. Then the mark bracket below: if its upper bound exceeds B, move one step up.
- **Comparator.** crates/at-risk/src/live.rs:10, :608-609 (max_loss = q (|e - s| + e entry_bps + s (taker + stop_slip_bps)) <= 2.00), :884, :930-932; config/risk.yaml:61, :82 (mid stop_slip_bps 25); costaud/common.py:43 and stats.py:115 (the registered 3 s version, H-AUD-SLIPT-S).
- **Data.** data/research/mstape/events, tier 1: 210,266 events, 80 coins, 36 days, 1,020 symbol-days.
- **Statistic.** Per event (side-signed bp beyond the level): S = max(slip of px_q, beyond_300), where px_q is the exit-side VWAP for USD 100 from the first through-print (the taker walk) and beyond_300 the last print 300 ms after it (H-WS10-3's latency). If px_q is NaN (USD 100 not reached within the window; 6,376 events), S = slip of worst_3000. Events with found = false (261) are excluded and counted.
- **Test.** Pooled p99 of S; 36-day block bootstrap (2,000 draws) for the bounds; analytic companion: the order-statistic CI with a day-cluster design effect from the bootstrap variance. Reported beside it: p99.5, p99.9, the share of events above 25 / 35 bp, and the result without the single worst day.
- **Mark bracket (registered arm).** On the 19 coins with 1m mark klines (83,685 mid events): keep events where the 1m mark crosses the level within the trigger minute or the next one (a live stop would fire). Lower bracket: S as above. Upper bracket: the worst last price (flow_3s archive, 3 s lows / highs) from the trigger to the end of the minute in which mark crossed, plus the USD 100 walk. Report both p99s; the upper one applies the step-up rule.
- **Segments.** Clean only; Part A November / Part B December (one regime, Christmas inside).
- **Family.** DESKAUD (FORECAST), as H-AUD-SLIPT-S.
- **Prior.** Analyst 0.60 (COSTAUD's calibrated reading about 31 bp; the mark trigger can only add slip) -> **0.20**.
- **MDE.** SE from COSTAUD's 3 s day-bootstrap bands on the same events (December 5-95 % band 75.0-98.9 bp over 28 days, so SE about 7 bp), scaled by its 2.8x and to 36 days: about 2.3 bp. MDE about 6 bp above 25. Power about 0.75 at 31 bp. The premise replaces this with the bootstrap SE of the 3 s statistic recomputed on mstape's exact event set (no tape value read).
- **Decision changed.** The pending user call on the mid budget (PIPELINE queue 5): 25, 35 or more. It also sets how much of the USD 2 hard limit is real.
- **Null teaches.** p99 at or below 25 bp: the 3 s method overstated by more than 2.8x on mid coins, and the budget stands.

### 2. AUD-TRIG-NET (MARKSTOP primary): does the MarkPrice trigger pay for itself?

- **Claim.** At the live stop geometries, a stop triggered on MarkPrice ends with a better exit than one triggered on LastPrice, net of the later trigger.
- **H0 / H1.** mean Δ <= 0 / mean Δ > 0, where Δ = R(mark trigger) - R(last trigger) per synthetic position, in both halves.
- **Synthetic positions.** Every 4h close on each of the 25 markk coins, 11-01..12-29, both sides. Geometries: (a) the live trend stop 4σ_4h (trend_sleeves.stop_k, robust_bc sigma); (b) desk stops at 1σ_1h and 2σ_1h. Exit: stop or a fixed 24 h horizon (the same horizon under both triggers, so only the stop decision differs). Last trigger: the first 3 s candle whose low / high crosses (flow_3s archive), fill at that candle's close plus the tier walk from COSTAUD's table. Mark trigger: the first 1m mark bar that crosses; fill at the worst last price inside that minute (conservative bound) and at the minute's first last-price candle after the mark cross could start (lenient bound). Both bounds are reported; the verdict uses the conservative one.
- **Comparator.** config/settings.yaml:16 (stop_trigger_by MarkPrice); crates/at-bybit/src/trading.rs:318-319; crates/at-exec/src/bybit.rs:105, :114; atx live.rs:571.
- **Data.** markk 1m (25 coins); flow_3s archive (last price); lake 1h for sigma.
- **Test.** Day-clustered bootstrap of mean Δ; Holm over the three geometries; analytic CR1 day-clustered z.
- **Segments.** Clean only; halves (11-01..11-30 / 12-01..12-29).
- **Family.** DESKAUD (FORECAST), as H-MEC-WICK.
- **Prior.** Analyst 0.50 (the wick benefit is established; the lag cost is unmeasured) -> **0.167**.
- **MDE.** About 25 x 59 days x 6 closes x 2 sides ≈ 17,700 positions per geometry; Δ is non-zero only where the triggers disagree (READAUD: about 7 % of crossings). Rough SE 0.006 R; MDE about 0.015 R. The premise replaces it.
- **Decision changed.** The live stop trigger (queue items 4 and 9; the user's call): keep MarkPrice, switch to LastPrice, or per class (RISKTRT says a per-class trigger is defensible).
- **Null teaches.** The mark's later trigger costs as much as the wicks it avoids; the trigger choice is then a matter of tail control, not of mean.

### 3. AUD-ER-MEAS (PKTAUD primary): are the engine's cost inputs material to the trend book's expected R?

- **Claim.** Re-pricing the WS16 spec A (zoo_ew) and spec B (tsmom_30d) unconstrained stream with the measured costs changes mean net R per trade by less than 0.02 R.
- **H0 / H1.** |Δ mean net R| >= 0.02 / < 0.02 (TOST), in both segments. Measured costs: COSTAUD's recommended table (taker slip 0.5 / 2.0 / 3.5 bp, peg 2.0 / 3.5 / 4.5 bp by tier), the trailing-month per-coin overrides from COSTTRT, and the stop exit charged the tape-calibrated tier mean.
- **Comparator.** agent/trend_sleeves.py:78 (PRIOR_NET_R 0.10), :296-310 (_costs, net_r: maker + peg 1.3, taker + slip 2.0); agent/session.py:90-112; config/risk.yaml:28, :32-34, :70.
- **Data.** Lake 1h / 4h, universe L (the stream's universe), all history; tiers from the turnover rank at each entry.
- **Test.** Paired per trade; week-clustered bootstrap of Δ; TOST.
- **Segments.** IS / HO at 2026-07-01.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.75 (at 4σ_4h stops a 2 bp cost change is about 0.003 R) -> **0.25**.
- **MDE.** Δ is nearly deterministic per trade; SE below 0.002 R. TOST power above 0.95.
- **Decision changed.** Whether PRIOR_NET_R, the stream monitor (H-WS16-15) and the paper book's cost model need re-pricing after COSTAUD. Supports: no; the cost recommendations only matter for tight-stop desk trades (D-ER-1). Fails: PRIOR_NET_R moves, and with D-PNR-1's zero margin every spec A entry would be blocked (a user decision).
- **Null teaches.** Costs matter even at trend stops, which would mean the trend sleeves trade far more often or on tighter stops than assumed.

### 4. AUD-PKT-AVOID (PKTAUD): do the cell-avoid rules the packet shows trend candidates carry information about them?

- **Claim.** Trend-stream entries in (cell, weekday) states where packet_rules would show at least one cell-avoid rule (R-BOS-3/4, R-STRESS-4, R-PX-8, R-RB-3/5 after RULEFIX) earn the same mean net R as entries in states where it shows none.
- **H0 / H1.** |Δ| >= 0.10 R / |Δ| < 0.10 R (TOST), in both segments. A significant Δ < 0 is reported as 'the rules inform trend candidates' (the packet keeps them).
- **Comparator.** agent/decision.py:350-366 with research/playbook.py:191, :549-583 and rules.yaml 3b8a7a98 (simulated exactly as packet_rules calls select; machine rules removed as at :363); R-TREND-1 ('no regime-cell filter', H-WS16-8).
- **Data.** Bybit universe L (lake) zoo_ew and tsmom_30d streams; Binance 1h / 4h cache (rulelive/bn, 180 perps) as the new-data arm.
- **Test.** Week-clustered bootstrap of Δ; TOST; Holm over the two streams.
- **Segments.** IS / HO at 2026-07-01. Later read AUD-PKT-AVOID-L on Bybit L entries 2027-01-01..12-24, read 2028-01-08 (with RULELIVE's later reads).
- **Family.** ws16_trend (TREND).
- **Prior.** Analyst 0.50 -> **0.167**.
- **MDE.** Trend trade R sd about 3; Bybit L alone gives SE about 0.11 R (too wide for a 0.10 margin), so the Binance arm is pooled: SE about 0.04 R IS, MDE 0.10. HO power about 0.3, hence the later read.
- **Decision changed.** Whether trend-candidate packets drop rules scoped to other strategies (RULELIVE's D-RL-PKT-4: every packet that shows R-TREND-1 also shows a cell-avoid rule). A packet change: PACKET_VERSION bump and a new LLM track record, the user's call. This audits the input, not the LLM's use of it.
- **Null teaches.** If Δ < 0 significantly, the avoid rules do bear on trend entries and R-TREND-1's 'no cell filter' needs a review.

### 5. AUD-PAPERFILL (PKTAUD): the paper book's entry cost against a real peg at the same timestamps

- **Claim.** At the paper book's actual trend-sleeve entries (Nov-Dec 2026), a REPEG-at-the-touch entry simulated on flow_3s at the decision timestamp costs more than the paper book's booked cost (first 1h open moved 1.3 bp).
- **H0 / H1.** mean (simulated peg cost vs decision mid - paper booked cost vs decision mid) <= 0.5 bp / > 0.5 bp, in both months. Arm: the paper's 'price staleness' share (DCHK-6 D-EXE-1: entries priced about 50 minutes stale) separated from the slip assumption.
- **Comparator.** crates/at-exec/src/paper.rs:513-529 (peg_slip_bps; px = open (1 + s slip / 1e4)); config/risk.yaml:28; COSTAUD's REPEG simulator (costaud/measure).
- **Data.** data/sessions (194) and the paper journal (entries, decision times); flow_3s archive.
- **Test.** Paired per entry; day-clustered bootstrap.
- **Segments.** Clean only; November / December.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.70 (COSTAUD: 1.75 / 3.3 / 4.2 bp by tier against 1.3) -> **0.233**.
- **MDE.** A few hundred paper entries; SE about 0.5 bp; MDE about 1.2 bp.
- **Decision changed.** The paper book's fill model (a new paper version; D-EXE-1's fix is already pending the user). It feeds H-AI1 / H-AI2's absolute R, the v1c specA marks and the scorecards. The paired AI-vs-RULE comparison mostly cancels it; absolute R does not.
- **Null teaches.** The paper's slip and staleness cancel, and the paper book's absolute R is usable as it is.

### 6. AUD-STOPB-IL (STOPTAPE): is the illiquid 60 bp budget too generous?

- **Claim.** The illiquid tier's p99 stop slip (as AUD-STOPB-MID, USD 50 walk) is at most 45 bp.
- **H0 / H1.** p99 >= 45 / < 45 (upper bound), in both parts. Same mark bracket on the 16 illiquid markk coins (78,021 events).
- **Comparator.** risk.yaml:83 (illiquid stop_slip_bps 60); live.rs as above.
- **Data.** mstape tier 2: 489,139 events, 162 coins, 2,328 symbol-days.
- **Test, segments, family.** As AUD-STOPB-MID. DESKAUD.
- **Prior.** Analyst 0.60 -> **0.20**.
- **MDE.** About 2.5 bp; margin about 14 bp; power about 0.8.
- **Decision changed.** Lower the illiquid budget to 45 bp (larger size where the stop budget binds; the user's hard number). D-ER-3 first counts how often the USD 50 notional cap binds before max_loss: if almost always, the change does nothing and the test can be dropped.
- **Null teaches.** The illiquid tail is fat enough that 60 bp is right.

### 7. REP-FREAD-AP (SURVFREE primary): the desk's funding run-rate bias on every perp, forward, closures included

- **Claim.** H-AUD-FREAD replicates on new origins: at trailing-90-day decile extremes the paying side's realised 7-day funding is at most 0.8 of the last-print run-rate.
- **H0 / H1.** median y >= ln 0.8 / < ln 0.8, y as H-AUD-FREAD, in both halves.
- **Comparator.** H-AUD-FREAD's frozen origin_features (readaud.fread); desk/xs.py:21, :43 (the decay-adjusted read-out).
- **Data.** data/research/allperp funding (all 1,127 perps incl. those that close during the window, via the daily allperp loop). Origins 2026-12-19..2027-06-30.
- **Test.** As H-AUD-FREAD (week-clustered bootstrap of the median).
- **Segments.** Clean forward; halves (Q1 / Q2 2027). Survivorship-free by construction: a perp that closes keeps its origins up to its last print.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.75 (READAUD and REPL-2b: realised 0.27-0.31 of the run-rate) -> 0.25, capped at **0.20**.
- **MDE.** Thousands of eligible origins over 27 weeks; the effect (ln 0.3 ≈ -1.2) is far beyond the bar. Power about 0.9.
- **Decision changed.** Keeps the decay-adjusted funding line in xs.json and proposals on every perp the desk can trade, including TradFi and innovation perps not in READAUD's 778. Read 2027-07-15.
- **Null teaches.** The run-rate bias is a 2025-26 regime artefact.

### 8. MEC-MARKLAG (MARKSTOP): how late does the mark cross, and what does that cost?

- **Claim.** For stop levels both prices cross, the mark's first crossing minute is later than last's, and the last price at the mark's crossing minute is beyond the level by a mean of at most 5 bp (lower bracket) on the 25 coins.
- **H0 / H1.** mean extra adverse bp >= 5 / < 5 (upper bound), per tier; secondary: the lag distribution in minutes (0, 1, 2, > 2).
- **Comparator.** settings.yaml:16; the mstape trigger print; markk.
- **Data.** markk 1m + flow_3s archive; synthetic levels at 1, 2, 4 σ_1h and 4σ_4h every hour.
- **Test.** Level-event bootstrap clustered by day; brackets as in AUD-TRIG-NET.
- **Segments.** Clean; halves.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.60 -> 0.20, capped at **0.10** (mechanical).
- **MDE.** Tens of thousands of crossings; SE about 0.3 bp at 1m resolution (the bracket width is the real uncertainty).
- **Decision changed.** Feeds AUD-STOPB-MID's mark bracket and AUD-TRIG-NET's cost side. If the lag cost is small, 'keep MarkPrice' needs no budget add-on.
- **Null teaches.** Mark lags last by more than a minute in real moves often enough to need its own budget term.

### 9. REP-LOWVOL-AP (SURVFREE): the low-vol survivor on a survivorship-free all-perp panel

- **Claim.** H-XS1's low-volatility secondary holds at the weekly horizon on all Bybit crypto USDT perps including the 188 closed crypto perps: weekly rank IC of -(trailing 30-day realised vol) with next-week relative return > 0.
- **H0 / H1.** mean IC <= 0 / > 0, in both segments.
- **Comparator.** desk/xs.py:350 (rank_lowvol printed for the desk); the xs_network IC code.
- **Data.** allperp daily klines 2024-12-01..2026-12-28 (crypto type only; innovation and TradFi excluded); closed perps' returns run to their last bar, and the final bar to the delivery price is flagged (sensitivity without it).
- **Test.** Weekly cross-sectional Spearman IC; HAC SE by week; liquidity floor at the illiquid tier's turnover (3M USD, at t).
- **Segments.** IS 2024-12..2026-06 (about 82 weeks) / HO 2026-07..12 (26 weeks). Later read REP-LOWVOL-AP-L (2027-01..06, read 2027-07-15, via the allperp loop).
- **Family.** xs_network (XS).
- **Prior.** Analyst 0.40 -> **0.133**.
- **MDE.** IC SE about 0.010 IS / 0.020 HO: MDE 0.025 / 0.05.
- **Decision changed.** Whether the desk's rank_lowvol read-out generalises beyond universe L, or is scoped to it.
- **Null teaches.** The low-vol effect lives in the survivor majors; on the full panel it is absent or reversed by delisting returns.
- **Exhausted-list note.** Re-measures an existing survivor (E11's open low-vol region); not a new characteristic.

### 10. MEC-MAE-MARK (MARKSTOP): the stop cap's MAE on the price that triggers the stop

- **Claim.** For WS16 spec A / spec B synthetic trades on the 25 coins (Nov-Dec), the maximum adverse excursion measured on 1m mark is at least 5 % smaller than on last price.
- **H0 / H1.** median ratio MAE_mark / MAE_last >= 0.95 / < 0.95; winners only (as H-STOP1's MAE floor uses winners).
- **Comparator.** The H-STOP1 posterior update (risk/sigma.py stop-cap posterior; GATEAUD's drift toward 6.0); trend_sleeves.walk.
- **Data.** markk 1m; flow_3s archive (last); lake for signals.
- **Test.** Paired per trade; day-clustered bootstrap of the median ratio.
- **Segments.** Clean; halves.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.65 -> 0.217, capped at **0.10**.
- **MDE.** A few hundred winners; SE of the log ratio about 0.01.
- **Decision changed.** The user-pinned stop cap question (GATEAUD, queue 6: keep, cap at the 4.0 prior, or raise the MAE floor). If the cap is learnt from last-price MAE while stops trigger on mark, the posterior is biased upward.
- **Null teaches.** Mark and last MAEs agree for winners; the drift is real, not a trigger artefact.

### 11. AUD-STOPB-TF (STOPTAPE): TradFi stops off-hours

- **Claim.** On TradFi perps the p99 stop slip outside US cash hours exceeds the TradFi symbols' tier budget.
- **H0 / H1.** p99 <= tier budget / > tier budget, off-hours. Sample: TradFi events present in mstape (TSLA, XAU at least; D-ST-1 counts and checks their tier).
- **Comparator.** COSTAUD's recommendation '60 bp whatever the tier' (costaud report section 6); risk.yaml tiers.
- **Data.** mstape TradFi rows if D-ST-1 confirms them; otherwise this candidate is void and needs a TradFi tape stream (a few GB streamed, under 10 MB kept).
- **Test.** As AUD-STOPB-MID, sessions from the desk calendar.
- **Segments.** Clean; halves.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.50 -> **0.167**.
- **MDE.** Unknown until D-ST-1 (likely few symbols); judged power 0.35.
- **Decision changed.** A 60 bp off-hours stop budget for stock perps (the user's call before the first live stock entry).
- **Null teaches.** TSLA's 133 bp was one pre-market print, not a session property.

### 12. MEC-3SCAL (STOPTAPE): the 3 s method's overstatement, paired on the same events

- **Claim.** On identical mid and illiquid stop events, p99(3 s method) / p99(tape S) lies in [2, 4] (COSTAUD inferred 2.8 from the liquid tier).
- **H0 / H1.** ratio outside / inside [2, 4] (two one-sided bounds), per tier.
- **Comparator.** costaud/stats.py:115 and the stop fill rule (first usable candle j+1..j+3).
- **Data.** COSTAUD meas/full/stop joined to mstape by (symbol, i, j, k, side).
- **Test.** Day-block bootstrap of the ratio of quantiles.
- **Segments.** Clean; halves. **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.60 -> 0.20, capped at **0.10**.
- **MDE.** The ratio's SE is small (paired events): about 0.1.
- **Decision changed.** Whether COSTAUD's, COSTTRT's and COSTREP's 3 s and minute stop numbers can be rescaled by one factor in later audits; and, with D-ST-3, whether stop audits need flow_3s at all after pruning (queue 10's stop arm).
- **Null teaches.** The overstatement varies by tier, so 3 s stop numbers cannot stand in for the tape.

### 13. MEC-STOPK (STOPTAPE): does stop slip grow with stop distance?

- **Claim.** p99 S at k = 4 σ_1h exceeds p99 S at k = 1 σ_1h by at least 5 bp (deep stops are hit in fast moves).
- **H0 / H1.** difference <= 5 / > 5, per tier.
- **Comparator.** mstape's k (1 / 2 / 4); live trend stops at about 8 σ_1h (4σ_4h), desk stops at 1-2 σ_1h.
- **Data.** mstape tiers 1-2 (k counts above). **Test.** Day-block bootstrap of the difference. **Segments.** Halves. **Family.** DESKAUD.
- **Prior.** Analyst 0.60 -> **0.10** (capped).
- **MDE.** About 3 bp.
- **Decision changed.** A budget by stop distance (trend sleeve vs desk ideas) instead of by tier alone. A supports also says AUD-STOPB-MID's pooled number understates the trend sleeve's tail.
- **Null teaches.** Slip is a book property at the trigger, not a function of how far away the stop sat.

### 14. MEC-STOPLAT (STOPTAPE): what a slower order path costs

- **Claim.** p99 of beyond_1000 minus p99 of beyond_0 is below 10 bp on mid coins (a 1 s slower path stays inside a 35 bp budget's margin).
- **H0 / H1.** >= 10 / < 10, per tier; the 100 and 300 ms points reported.
- **Comparator.** H-WS10-3's 300 ms; the server deployment plan (another latency).
- **Data / test / segments / family.** mstape; day-block bootstrap; halves; DESKAUD.
- **Prior.** Analyst 0.50 -> **0.10** (capped).
- **MDE.** About 2 bp.
- **Decision changed.** Whether the server package needs a latency margin in the stop budget.
- **Null teaches.** Latency matters at the tail; colocation-grade paths, or a larger budget, would be needed.

### 15. REP-WICK-1M (MARKSTOP): H-MEC-WICK at minute resolution, with the time to recover

- **Claim.** Of 1m bars where last crosses a synthetic stop level and mark does not (within that minute and the next), at least 60 % have last back on the safe side within 15 minutes, and more often than after both-crossed minutes by at least 0.10.
- **H0 / H1.** Delta <= 0.10 / > 0.10, both halves; secondary: the median time to recover.
- **Comparator.** REPL-2b's repl2b.wick (1h units).
- **Data.** markk 1m mark; flow_3s archive for last.
- **Test.** Day-clustered bootstrap. **Segments.** Halves. **Family.** DESKAUD.
- **Prior.** Analyst 0.75; the 1h version used the same months, so this is a re-measurement -> **0.10** (capped).
- **MDE.** About 0.02.
- **Decision changed.** It times the benefit side of AUD-TRIG-NET (minutes, not hours), which matters for desk stops on 1h ideas.
- **Null teaches.** Minute wicks are not the same events as hourly ones.

### 16. MEC-RPI-TRIG (MARKSTOP): would a LastPrice trigger fire on RPI prints?

- **Claim.** Among last-only crossings (no mark cross), the share whose first through-print is an RPI print (trig_rpi) is at least twice their share among both-crossed events.
- **H0 / H1.** ratio <= 2 / > 2, per tier.
- **Comparator.** mstape trig_rpi; settings.yaml:16.
- **Data.** mstape joined to markk on the 19 coins. **Test.** Day-clustered bootstrap. **Segments.** Halves. **Family.** DESKAUD.
- **Prior.** Analyst 0.40 -> 0.133, capped at **0.10**.
- **MDE.** About 0.3 in the ratio.
- **Decision changed.** A detail of the trigger choice: if LastPrice stops fire on retail-price-improvement prints that the account cannot trade against, that argues for MarkPrice or IndexPrice.
- **Null teaches.** RPI prints do not drive wick triggers.

### 17. BK-FC-L (FWD8 primary): an IP-1 later read for the surviving book

- **Claim.** H-BOOKV1-Fc's statement read on 364 book days: v1c net Sharpe > 0 with NW t >= 1.04 over 2026-12-27..2027-12-25.
- **H0 / H1.** As H-BOOKV1-Fc, longer window; the 182-day read stays as registered and is not replaced.
- **Comparator.** bookv1/v1c.py:24-25 (FORWARD_START, READ_DAY); the frozen spec; H-BOOKV1-Fc's success clauses.
- **Data.** book_marks.jsonl first-seen v1c rows (the loop; not recomputable). FOMCW already needs v1c rows through 2027-12-26.
- **Test.** As H-BOOKV1-Fc. **Segments.** Clean forward. **Family.** BOOKV1-Fc (TREND).
- **Prior.** Analyst 0.40 -> 0.133, capped at **0.03** (book / monetisation).
- **MDE.** Annual Sharpe SE about 1.0 at one year; power about 0.5 at Sharpe 1.0 (0.3-0.4 at the 182-day read; D-V1C-6).
- **Decision changed.** The server package (user-led) is built on holdout-passing strategies. The 182-day read alone is likely to be 'inconclusive' even if v1c works.
- **Null teaches.** A year of v1c at or below zero Sharpe ends the book case.
- **Register before the first v1c day is finalised** (about 2026-12-30), to keep it a pure forward read. Requires D-V1C-1..3 fixed first.

### 18. MEC-MARKTF (MARKSTOP): TradFi mark vs last off-hours

- **Claim.** On XAUUSDT and TSLAUSDT, last-only crossings are at least twice as frequent outside US cash hours as inside.
- **H0 / H1.** ratio <= 2 / > 2. **Data.** markk (2 symbols); flow_3s archive. **Test.** Day-clustered bootstrap. **Segments.** Halves. **Family.** DESKAUD.
- **Prior.** Analyst 0.50 -> **0.10** (capped). **MDE.** Wide; power 0.3.
- **Decision changed.** A per-class trigger for TradFi (RISKTRT's per-class option), before the first live stock entry.
- **Null teaches.** Off-hours books are no wickier than cash hours on these two names.

### 19. LIFE2A-F (SURVFREE): the OKX / KuCoin notice filter, forward

- **Claim.** A Bybit perp whose base coin gets an OKX or KuCoin delisting notice is closed on Bybit within 90 days at a hazard ratio > 2 against matched perps without a notice (LIFE-2A's in-sample HR 5.2).
- **H0 / H1.** HR <= 2 / > 2. **Data.** events_refresh and its daily loop (notices from 2026-11-28); allperp instruments (closures). **Test.** Cox with matched controls (turnover, age). **Segments.** Clean forward; read 2027-07-15. **Family.** LIFE (FORECAST).
- **Prior.** Analyst 0.30; an in-sample-only lead -> **0.03**.
- **MDE.** Few events (KuCoin 29 and OKX 5 announcements of all kinds in a month): power about 0.3.
- **Decision changed.** A universe filter for live trading (do not open a perp after another venue's delisting notice). Pending in META3 section 6.
- **Null teaches.** Cross-venue notices do not foreshadow Bybit closures.

### 20. REP-D3OWN-F (FWD8): the coin's own jump state for non-pool coins, forward

- **Claim.** For non-pool coins, bins where the coin's own self-excitation state (from Bybit flow, frozen spec from D3X's post hoc description) is elevated carry at least 2x the baseline 1h jump rate, January-March 2027.
- **H0 / H1.** RR <= 2 / > 2. **Comparator.** live/gates.py D3 (BTC proxy for non-pool coins); D3X report lines 91, 114. **Data.** lake 1h + flow_1m, forward. **Test.** As H-REP-D3PX-BN. **Segments.** Clean forward; read 2027-04-05. **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.45; post hoc lead -> **0.03**.
- **MDE.** About 0.4 in log RR. Power 0.5.
- **Decision changed.** A D3 gate upgrade for non-pool coins (a gate version; user/desk).
- **Null teaches.** The own-state sharpness was Binance-specific or a selection artefact.

## 7. Exact checks (no prior)

### 7.1 V1CFWD: the v1c forward loop (run first)

| id | check | where | decides |
|---|---|---|---|
| **D-V1C-1** | exits.jsonl holds 13 'exits' on 5 coins (BTC, AVAX, SOL, ENA, SUI) over 12-24..12-27, one per coin per day, with near-identical R on consecutive days (SUI +6.84, +6.77, +7.05, +7.12; SOL +10.97, +10.72; BTC +7.38, +7.06). Probable cause: compare_build.py:108-119 books every walk trade by its exit day and the walk's open trade is annotated at the latest bar, so each daily rerun re-books it. Confirm by rebuilding the exits from closed trades only, and count duplicates | bookv1/forward.py:210-224, :229-237; compare_build.py:116-119; backtest.py:172 (K1: first 100 trades, mean < -0.30 R) | Fix K1's input to closed trades (a new forward.py version, disclosed in the diary; K1 is report-only, but it is the spec A kill monitor). Check whether BOOKX's own forward monitors and FcP use the same per-day exit field |
| **D-V1C-2** | ETHUSDT's BOOKX spec_a cache ends 2026-12-19 (pilot); its coverage is 0.0 on every forward day while bookx_fwd logs 'failed: []' | bookx/forward.py (WORK cache); bookv1 status.json coverage | Repair the ETH producer, and make a stale cache a logged failure. Note H-BOOKV1-Fc's coverage clause (70 % of budget on 80 % of days) |
| **D-V1C-3** | ZECUSDT has no lake bars, so FcP's ZEC slot returns 'own_rewalk_skip_no_lake_data' every day | forward_prime.py:246, :258; frozen_spec_v1cprime set_2027H1 | Before the slot's first signal: add ZEC to ingestion (the user's call), or record the slot as unmarked by design in the diary |
| D-V1C-4 | v1b finalises 3 days late (pending_from 12-26 on 12-28), so v1c's first day (12-27) should appear on the 12-30 cycle. Confirm it does; alert otherwise | v1c.py cycle; cycles.jsonl | Loop health |
| D-V1C-5 | Replay: rebuild the v1b marks of 12-24 and 12-25 from the lake now with the frozen code; compare with the first-seen marks (revision drift) | forward.py; book_marks.jsonl | How far a lake replay can stand in for first-seen marks (it cannot for FOMCW, by design) |
| D-V1C-6 | Power of H-BOOKV1-Fc's read: NW t >= 1.04 over 182 days at the frozen backtest Sharpe | hypotheses.yaml H-BOOKV1-Fc | BK-FC-L |
| D-V1C-7 | FcP: XRP / HYPE 'no_entry_yet' and entries_open false since 12-27. Confirm from forward_prime.py that this is the intended wait for a fresh signal cross, not a gate stuck closed | forward_prime.py; entries.json `{"_state": {}}` | Loop health |
| D-V1C-8 | K2 for v1 uses threshold -1.11 (p95 0.556: carry at notional size). Confirm the unit and that v1c's -0.152 is the one that counts | forward.py kill_rules; status.json | Report hygiene |

### 7.2 PKTAUD: packet and decision inputs

| id | check | where | decides |
|---|---|---|---|
| **D-PK8-1** | packet_rules appends each symbol's state rules in candidate order, then cuts at 8. Over the 194 sessions, count candidates whose state-matched rules are all cut | decision.py:358-364 | A per-candidate or per-state budget (packet change; the user's call) |
| D-PK8-2 | decision.py:361 hard-codes asset_class 'crypto'. Today no candidate is TradFi (194 sessions), so the bug is latent; it bites when a TradFi or stock trend sleeve starts | decision.py:361 | Pass the candidate's class (with the next packet version) |
| **D-PK8-3** | After RULEFIX (3533aea), re-simulate the 63 crypto states on rules.yaml 3b8a7a98: are rules re-labelled '4h cell R9' / 'daily cell R9' still shown on 1h-R9 states, because playbook.py:191 reads any R digit? | playbook.py:191; rules.yaml | A label_tf filter in conditions (packet change) |
| D-PK8-4 | The 16 grade-A rules never shown: list each one's scope and whether it bears on a 4h trend decision or is machine-applied already | rules.yaml; RULELIVE D-RL-PKT-3 | Packet redesign scope |
| D-PK8-5 | Card vs engine replay: per session, PACKET.md / cards.txt numbers (stop, stop_sigma, sigma_per_bar, net_er_r, the 'blocked' reason) against intents.jsonl and the engine records | data/sessions/* | Whether the LLM saw the numbers the engine used |
| D-ER-1 | Desk bracket ideas with a target: recompute net_er with COSTAUD's measured tier costs; count ideas that cross the 0.10 gate either way | session.py:90-112; risk.yaml:32-34, :70 | Whether the cost recommendations change any desk decision |
| D-ER-2 | Live trades: recompute max_loss_usd with measured peg (3.3 / 4.2 bp) and the tape-calibrated stop p99; count above USD 2.00 | live.rs:608-609, :930; data/live/state.json | The real size of the USD 2 limit |
| D-ER-3 | For illiquid intents (journaled and simulated at 4σ_4h), the share where the USD 50 notional cap binds before max_loss | live.rs:884-932; risk.yaml:83 | Whether AUD-STOPB-IL can change anything |

### 7.3 STOPTAPE premise checks

| id | check | where | decides |
|---|---|---|---|
| D-ST-1 | TSLAUSDT and XAUUSDT appear among mid / illiquid mstape events, though mstape's docstring says TradFi carries tier -1. Count TradFi rows and check their tier source | mstape.py plan; costaud meas/full/taker | Exclude them from AUD-STOPB-MID / -IL; AUD-STOPB-TF's sample |
| D-ST-2 | px_q NaN 6,376 (mid) / 32,312 (illiquid): confirm worst_3000 exists for them; filter NaN explicitly before quantiles | mstape events | Metric sanity (PS-1d) |
| D-ST-3 | public.bybit.com still serves old day files (e.g. 2024-06 and 2025-06 for 3 symbols, HEAD requests only) | the dump URL | Stop-cost audits can re-stream the tape after flow_3s pruning: queue 10's stop arm needs no 3 s extraction |
| D-ST-4 | Event clustering: 87,112 distinct trigger seconds for 210,266 mid events; per-day event counts | mstape | The day block is the right cluster |

### 7.4 New data

| id | check | where | decides |
|---|---|---|---|
| D-AP-1 | Closure hazard of perps eligible for the illiquid tier (daily turnover >= 3M USD): closures within 30 days of eligibility, per month | allperp kline_1d, universe.json | Whether the engine needs a delisting filter at all |
| D-AP-2 | Notice-to-close lag for the 21 new delist_perp rows against allperp end_ms (LIFE-6's median was 2 days); and whether any desk or live symbol is on the list | events_refresh; allperp | The annfeed daily loop must run daily; desk awareness |
| D-AP-3 | 2025-10 had 58 closures (pilot): one batch event? | allperp | Treat it as one cluster in LIFE / SURV |
| D-AP-4 | SURV (queue 1) is unblocked: count notices in SURV's registered window from events_refresh | events_refresh; SURV block | Launch SURV |

## 8. Launch order and RAM

The governor saw 4.8 GB free with SIGREP + OLDREAD running (3 of 8 light slots busy). Keep at least 1.2 GB free. Disk: 32 GB free, 20 GB floor; nothing below writes more than about 100 MB.

| order | item | when | slot / RAM | notes |
|---|---|---|---|---|
| 1 | **V1CFWD** D-V1C-1..8 | now | light, under 400 MB, minutes | Reads small loop files and per-coin spec caches. D-V1C-3 needs a user decision (ZEC into the lake) |
| 2 | **STOPTAPE**: D-STOPTAPE-P (D-ST-1..4, comparator reproduction, the 3 s SE on mstape's event set), then AUD-STOPB-MID, -IL, -TF, MEC-3SCAL, MEC-STOPK, MEC-STOPLAT | now, beside SIGREP + OLDREAD | light, `--mb 900`; per-symbol files of at most a few MB; the mark bracket reads the flow_3s archive per day and symbol (peak about 600 MB) | Output under data/research/stoptape/ (under 50 MB) |
| 3 | **MARKSTOP**: D-MARKSTOP-P, then AUD-TRIG-NET, MEC-MARKLAG, MEC-MAE-MARK, REP-WICK-1M, MEC-RPI-TRIG, MEC-MARKTF | after STOPTAPE's premise (shares the flow_3s extraction for the 19 / 25 coins) | light, `--mb 1200 --threads 1` | A 25-coin 3 s last-price extract from the archive (about 80 MB) is built once and reused |
| 4 | **PKTAUD**: D-PK8-1..5, D-ER-1..3, then AUD-ER-MEAS, AUD-PKT-AVOID, AUD-PAPERFILL | the next free light slot (after SIGREP / OLDREAD) | light, `--mb 900` | Reuses rulelive/bn; streams per symbol |
| 5 | **SURVFREE**: REP-LOWVOL-AP now; REP-FREAD-AP and LIFE2A-F registrations (passive reads 2027-07-15) | any time | light, under 500 MB | allperp is 56 MB |
| 6 | **FWD8**: BK-FC-L (register by about 2026-12-30, after D-V1C-1..3) and REP-D3OWN-F (before 2027-01-01) | registration only | none | Ledger entries at registration |

At most two of these at once beside the running pair. The 12-30 21:00 UTC scanner run (queue 13, up to 9 GB) needs the pipeline paused: schedule STOPTAPE and MARKSTOP so they end before it.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **ZECUSDT into the lake** (1h bars from listing, as the other lake symbols) | a few MB | FcP's ZEC slot (1/6 of v1c' crypto); D-V1C-3 | **high**: before ZEC's first v1c' signal |
| 2 | 1m mark klines for all mid / illiquid mstape symbols, 2026-11-09..12-28 (markk has 25) | about 0.9 MB per coin: about 150 MB for 170 coins | the mark bracket on all 210k mid events (today 40 %) | medium: Bybit keeps mark klines, so nothing is lost by waiting |
| 3 | A daily markk update for the 25 coins (DATAOPS proposed it; not added) | about 0.4 MB a day | MARKSTOP later reads; REP-WICK-F at minute resolution | low |
| 4 | Bybit 1h klines for the all-perp panel (DATAOPS skipped them) | about 300 MB | survivorship-free TAILX and 4h XS re-measurements | low |
| 5 | A TradFi tape stream for AUD-STOPB-TF if D-ST-1 finds too few TradFi events (streamed, aggregated, deleted as mstape did) | a few GB streamed, under 10 MB kept | AUD-STOPB-TF | low-medium (before the first live stock entry) |
| — | Already pending: the archive's off-site copy and the disk floor (DATAOPS: C: reaches 20 GB around 2027-01-15..20) | — | everything | high (queue 12) |

## 10. Below the cut (kept for later rounds)

- A per-hour stop budget (only if AUD-STOPB-MID's hours differ by more than the tier gap).
- The stop budget on the January tape (re-stream after January; a later read if AUD-STOPB-MID's bounds straddle).
- REP-FIX5-AP once allperp has accrued interval switches at the cap (about 30 events).
- A live 'fill vs trigger' audit once 30 live stops have been logged (COSTAUD's logging recommendation).
- The R-PX-10 packet channel (with the parse fix, it reaches no packet state; desk geometry text only).

## 11. Caveats

- **The mark is minute data.** Every mark-trigger number is a bracket. If the brackets are wide, MARKSTOP's verdicts will be inconclusive, and data gap 2 does not fix that (it adds coins, not resolution).
- **One regime.** All tape, mark and flow data are November-December 2026, Christmas included. Halves are an internal split, not an LLM-cutoff holdout.
- **The p99 is driven by crash days.** COSTTRT found stop tails follow episodes, not coins. With 36 day clusters, one crash day moves the bound; the 'without the worst day' line is reported, but the decision rule uses the full sample.
- **AUD-STOPB-MID's prior uses COSTAUD's calibrated reading** (seen). Its statistic is new (the tape), so it is not post hoc, but the prior is informed.
- **The v1c findings come from reading the loop's own files.** D-V1C-1's mechanism is a strong reading of the code and the file, not yet a confirmed replay.
- **Judged powers are rough.** Each premise step must replace them with a pilot SE of the same estimator (PS-1e).
