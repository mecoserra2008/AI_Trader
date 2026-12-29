# IDEATION-5 2026-12-29e: desk-input audits, exact consistency checks, later-survivor replications, per-coin parameters (charter v3)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches the chosen programmes (docs/RESEARCH_PROTOCOL.md: register first, then test). Section 7 lists exact consistency checks (D-ids). They are deterministic, need no prior, and several look like bugs.

**Provenance.**
- Inputs read: CLAUDE.md; docs/RESEARCH_PROTOCOL.md; research/reports/meta3_2026-12-29.md (charter v3) and meta2_2026-12-27.md (exhausted list); the four earlier ideation files research/ideation/2026-12-29{,b,c,d}_candidates.md and their CSVs (no candidate repeated; section 4 extends the d-file's inventory of 35 desk numbers); research/PIPELINE.md at origin/main 42150f4 ('Done recently'), re-checked at 43a876d before committing (REPL and D-TCAL-2 had finished; REPL's lesson that two Binance files carry flat filler bars is applied to the Binance candidates); the 2026-12-29 reports of READAUD, GATEAUD (and its premise file), COSTAUD (and its premise file), REPL's premise file and the DESKFIX commit 12ced86; research/ledger/trials.yaml (family regexes) and forward_reads.yaml; research/hypotheses.yaml at origin/main (keyword search for every idea).
- Live code read for the inventory (all identical to origin/main, checked with git diff): src/ai_trader/desk (xs, geometry, snapshot, challenge, tape), src/ai_trader/agent (decision, session, trend_sleeves), src/ai_trader/live/gates.py, src/ai_trader/field/cards.py, src/ai_trader/risk/sigma_shadow.py, src/ai_trader/ops/liveness.py, src/ai_trader/research/calendar.py, src/ai_trader/execution/gate.py, crates/atx/src/live.rs, crates/atx/src/exec_intents.rs, crates/at-risk/src (live.rs, fees.rs, intent.rs), crates/at-exec/src/paper.rs, config/{settings,risk,fees,sectors,tape,live_xs_v4,live_nn_v2}.yaml, research/ledger/loops.yaml.
- **One light pilot** under the governor (`--mb 900 --slots light --threads 1 --name ideation5`). Counts, ranges and schemas only. It ran three times: the first crashed on a duplicate column name in its last section, and the second printed only its tail. No outcome statistic of any candidate target was computed. Two greps of the live risk journal for sector labels (counts only), and one read of session-file keys.
- **Seen before writing (disclosed):** the result rows and reports of READAUD, GATEAUD and COSTAUD (including the per-symbol cost means COSTAUD printed, the per-coin peg fill rates, the D3 calibration ratios and the decay-adjusted funding column); REPL's counts; the pilot counts in section 2. AUD-DECAY's prior is shaded because READAUD's decay column was seen.
- Files: this report and `research/ideation/2026-12-29e_candidates_top20.csv` (round 4's columns plus `kind`, `EIV_uncapped` and `judged_power`).

## 0. Summary

- **Raw ideas screened: 94.** 20 survive as specified candidates (section 6). **26 are exact consistency checks** (section 7), merged from 27 raw ideas.

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| D | exact consistency check or descriptive step (section 7) | 27 |
| LOW | no decision would use the answer, or no clean truth | 18 |
| DUP | registered id, running programme, forward read, or an earlier round's candidate | 12 |
| DATA | needs data not on disk (section 10) | 5 |
| VAR | folded into a kept candidate as an arm | 4 |
| FWD | forward-only, below the cut (section 11) | 4 |
| POW | underpowered on the data we have | 2 |
| EXH | closed by META2 / META3 or a programme | 2 |

- **Four programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3 and 4). '(uncapped)' uses analyst / 3 without the v3 kind caps.

| # | programme | primary | prior | candidates | prior sum | power-weighted | programme EIV | (uncapped) |
|---|---|---|---|---|---|---|---|---|
| 1 | **REPL-2** | REP-D3SE-BN | 0.200 | 7 | 1.28 | 1.07 | **0.88** | 1.01 |
| 2 | **COSTTRT** | TRT-TAKSLIP | 0.150 | 5 | 0.68 | 0.47 | **0.81** | 1.20 |
| 3 | **DESKAUD-2** | AUD-SECT | 0.200 | 4 | 0.62 | 0.38 | **0.75** | 0.82 |
| 4 | **RISKTRT** | TRT-JMP2 | 0.150 | 4 | 0.52 | 0.29 | **0.51** | 0.59 |

- **The top audits and the decision each changes:**
  - **AUD-SECT** (EIV 0.36): do the live same-bet rule's sector labels mark real common risk beyond BTC beta? It decides whether sector clusters stay in the rule. They bind max_same_direction 2 and the hedge refusal.
  - **AUD-FLD** (0.32): the BTC field card's touch probabilities are printed every cycle and never audited. IDEATION-4 mapped them to H-FPT-21 by mistake. It decides whether to keep, relabel or replace them.
  - **AUD-TIERFLAP** (0.26): the live tier comes from one spread reading at the decision. It decides whether the tier rule (notional cap, stop budget, refusals) should read a 15-minute median.
  - **AUD-DECAY** (0.19): the decay-adjusted funding cost DESKFIX just added to xs.json has not been tested out of sample. It decides whether the new cost line needs a correction.
- **The exact consistency checks that look like bugs** (section 7, all from code reading plus pilot counts):
  1. **D-CH-1. The challenge card still uses the 200-print funding window.** DESKFIX fixed the desk snapshot, not desk/challenge.py:549-551. All 1,334 recorded cards (12-11 .. 12-29) have a window under 80 days (median 66.3, minimum 33.2). Yet the card's CORE verdict was calibrated on 90-day lake windows, and P_funding is a CORE key. Its run-rates repeat READAUD's bug 2 as well.
  2. **D-PKT-1. The LLM packet states a retired rule.** agent/decision.py:718 says "one trend position in the book at a time". risk.yaml:7 has allowed 3 per family since 2026-12-27 (harness v5). All 14 packets since then carry the stale sentence.
  3. **D-SECT-1. GATEAUD's "BTC filed as meme" is probably a false alarm for the live rule.** The live engine reads `overrides` after `sectors` (crates/atx/src/live.rs:976-990). The override maps BTCUSDT to `btc`. The live risk journal shows `sector:btc` (9 times) and override-only labels (payments, defi). GATEAUD's reader read the base map only. PIPELINE queue item 5(a) should be withdrawn or reworded.
  4. **D-SECT-2. The desk's printed sector ignores the overrides.** desk/xs.py:119-124 reads `sectors` only. The printed sector differs from the live engine's on 3,596 of 33,720 recorded crypto token rows (10.7 %, 18 symbols). 92 printed crypto symbols are not in the file at all (D-SECT-3).
  5. **D-FEE-2. Paper and live fee classes disagree for innovation-zone perps.** The paper / replay path (exec_intents.rs:383) costs any non-empty symbol_type as TradFi. Live (live.rs:1086) treats `innovation` as crypto. The lake lists 106 innovation perps.
  6. **D-PB-1. The paper book books no funding.** crates/at-exec/src/paper.rs has no funding term, so paper R, the packet's "sum R" and the H-WS16-15 monitor exclude it (H-WS10-4: about 0.037 R per trend trade).
- **Recommended first three** (section 8). REPL and D-TCAL-2 finished while this file was written (43a876d), so the Binance data and flow_3s are free.
  1. **DCHK-5**, the D-checks: light, minutes, and several may be bugs to fix today.
  2. **REPL-2's Binance-kline pass** (primary REP-D3SE-BN, with RISKTRT's TRT-JMP2 on the same pass): REPL-2 is the top programme by EIV, and REP-D3SE-BN decides whether the live D3 gate may keep BTC's parameters for alts. REP-PEGF and REP-BASIS-F are January forward reads.
  3. **COSTTRT**: light; reads COSTAUD's per-decision files and no flow_3s. It tests the persistence that COSTAUD's pending per-symbol recommendations assume.

  **DESKAUD-2** (AUD-SECT, AUD-FLD) goes in the next free light slot.
- **Expected yield, honestly.**
  - The 20 priors sum to **3.10** (mean 0.155). Weighted by the judged power to pass the strict rule, that is **2.2**.
  - Today's three audit blocks ran far above their priors. GATEAUD, READAUD and COSTAUD returned 12 'supports' out of 20 audit, trait and replication claims, against about 3.5 expected. One of those is an artefact (AUD-CORR) and one is an upper bound (SLIPT-S).
  - So read this round as **3-7 strict supports**. Most of them will be near-mechanical confirmations: per-coin costs persist because spreads persist, the peg costs more than 1.3 bp, run-rates overstate on Binance too. Their value is the decision they unlock, not new knowledge.
  - The genuinely uncertain ones are AUD-SECT, AUD-FLD, REP-D3SE-BN (does BTC's self-excitation transfer to alts?), MEC-WICK, TRT-FPHI and TRT-STOPSLIP.
  - No candidate is a trade or a monetisation claim. Under the stated priors, P(no survivor) = 0.03.

## 1. Charter v3, and how this screen applies it

| v3 element | how this screen applies it |
|---|---|
| Kind caps (audit 0.30, replication 0.20, trait 0.15, mechanical 0.10, event / overlay / post hoc 0.03, incremental conditioner 0.02) | Every prior = min(analyst / 3, cap). Kinds kept: audit (3), replication (6), trait (9), mechanical (1), plus one audit with a post hoc origin (AUD-DECAY), which is shaded to 0.10. No candidate is an 'X beyond Y's history' forecast. TRT-FPHI is an own-parameter persistence check, and its prior is shaded because TAILX-4 and TRT-WKND contradicted that shape today |
| PS-1 premise step | Every spec names its comparator by file:line. D-DA2-0 / D-REP2-0 / D-TRT2-0 (section 7) reproduce each comparator from live code on at least 3 dates, count the mechanics and run the metric sanity checks before registration. The D-checks of section 7 double as part of the premise for AUD-SECT (D-SECT-1/2/3), AUD-FLD (D-FLD-1) and AUD-DECAY |
| TW-1 tuning window | Nothing is tuned except TRT-PEGWIN's per-coin choice among four a priori windows (hundreds of decisions per coin and choice). TRT-FPHI's shrinkage weight n / (n + 20) is fixed a priori |
| IP-1 holdout power | Later reads registered with the block where HO power is below 0.5: AUD-SECT (origins 2027-01 .. 06), AUD-FLD (printed lines 2027-01 .. 03), AUD-DECAY (Bybit printed numbers 2027-01 .. 02) |
| RB-1 reproduce first | Each run refuses to start until its D-0 output exists with every check passed. AUD-FLD's replay must equal the 1,065 printed field lines; REP-D3SE-BN's state builder must reproduce GATEAUD's 18 journaled gate states on the gate cache before it touches Binance klines |
| AC-1 agent commits | This file was committed with a fetched base, one captured BASE for read-tree and commit-tree, push without force, and compare-and-swap on local main |
| Exhausted list | Not touched. No incremental conditioners, option monetisation, XS characteristics, spread-forecast models or bar-close claims. The logged stop-sigma scale idea (AUD-NU's lead) was dropped: it re-reads AUD-NU's own bars, and DCAL-3's 2027 read will show the unconditional mean anyway |

## 2. Data inventory delta (pilot, 2026-12-29)

| dataset | location | verified today (counts / ranges) | consequence |
|---|---|---|---|
| Live field lines | `data/journal/live_nn/*.jsonl` | 1,065 lines with a field card, 2026-11-13 20:03 .. 12-29 07:03; levels +-1 / 2 / 3 % at 1h, 4h, 24h (the live card does not print +-5 %) | AUD-FLD's printed-line arm and the replay check |
| Recorded challenge cards | `data/desk/challenge/2026*.json` | 101 files, 1,334 cards, 12-11 01:39 .. 12-29 04:15; funding window_days min 33.2, median 66.3, max 66.3; all under 80 | D-CH-1 |
| Recorded desk snapshots | `research/desk/*/*/xs.json` | 765 files; 45,900 token rows; 187 symbols printed; 33,720 crypto rows compared with the live sector map, 3,596 differ (18 symbols); 92 printed crypto symbols absent from sectors.yaml | D-SECT-2 / 3; AUD-SECT coverage |
| Sector file | `config/sectors.yaml` | 112 base entries, 78 overrides, 36 differ; effective live BTCUSDT = `btc` (base `meme`); 12 live `meme` symbols; the priority list repeats `infra` and `l1`; updated 2026-11-08 | D-SECT-1 |
| Lake instruments | `data/lake/instruments/venue=bybit` | 50 daily snapshots; newest symbol_type counts: '' 496, innovation 106, stock 258, ETF 71, commodity 8, forex 4 | D-FEE-2, D-INST-1 |
| Decision sessions | `data/sessions/S2026*` | 192 sessions; 14 since 2026-12-27, all with the stale 'one trend position' sentence; candidates carry signal_close, sigma_per_bar, stop_sigma | D-PKT-1 / 3 / 4 |
| Sigma shadow | `data/journal/sigma_shadow` | 33 files, 18,559 lines, 2026-11-27 .. 12-29 | D-SIG-2, D-PKT-4 |
| Binance 1m klines | `data/research/relx/binance_klines_1m` | 180 symbols, 532 yearly files 2021-2026; BTC 2026 file ends 2026-12-19 23:59; 20 of the 23 D3 pool coins (TRX, ATOM, ETC missing); columns ts, OHLC, volume, quote_vol, buy_q, n_trades | REP-D3SE-BN, TRT-JMP2 |
| flow_1m | lake | 50 files; carries spread_bps, mid, depth_25 / 100, obi, book_cov per minute | AUD-TIERFLAP, REP-LQ4F-X price paths (light, not flow_3s) |
| Liquidation stream | lake `liquidations` | 14,272 files; 220 distinct symbols in the last 400 files | REP-LQ4F-X coverage |
| COSTAUD measurements | `data/research/costaud/meas/full/{taker,peg,peg4h,stop,stop_mid}` | taker 239 files (symbol, t, tier, slip, ...), peg 184 (filled, chase, cost), stop 184 (k, level, slip); 143 MB; the 3 s cache `data/research/costaud/c3` is 3.9 GB | COSTTRT runs without touching flow_3s |
| Release calendar | `data/research/news/events/events.parquet` | columns kind, name, scheduled_ts, schedule_known_ts, source; from 2026-07: cpi 18, nfp 18 (to 2027-12), fomc 12 (to 2027-11) | D-CAL-1 |
| trades_raw | lake | 51 symbols, one day (2026-11-10) | the ms-tape replication of the stop-slip audit is DATA-blocked (section 10) |

## 3. Method

- **Generation.**
  1. A line-by-line extension of IDEATION-4's inventory to the numbers, labels, config maps and lookup tables that no audit has touched (section 4).
  2. Each of today's later survivors (H-AUD-D3, H-AUD-FREAD, H-REP-LQ4F, H-MEC-MARK, H-AUD-RSF, H-AUD-SLIPT-P, H-TRT-PEG, H-TRT-BASIS) moved to a venue, coin set or period that did not produce it.
  3. Every per-coin parameter the desk is about to set from today's audits (slippage overrides, peg slip, peg window, stop budget, decay rate, trigger choice, guard), turned into a persistence test.
- **Screens, in order:** novelty against the registry, the running programmes (REPL, D-TCAL-2), the forward-read ledger and rounds 1-4; the exhausted list; a measurable truth on disk; power; look-ahead; then prior and EIV.
- **Prior:** min(analyst / 3, v3 kind cap). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-4.
- **Statistics:** house rules (log returns, vol-standardised; day or episode clusters; split at 2026-07-01; Holm within a candidate's arms; Sidak / DSR at `ledger.n_trials(family)` as the harsh reading). Clean-only claims need both internal parts (META3's strict rule). MDEs come from pilot counts or published SEs (one-sided 5 %, 80 % power, 2.49 x SE).
- **Trait rule:** every trait uses H-TRT-PEG's registered rule (Spearman >= 0.5 with a bootstrap 10th percentile above 0.3). Where possible it adds a forecasting secondary (the trailing value beats the pooled or tier value), because a trait only sets a parameter if it forecasts.

## 4. Inventory extension: numbers, labels, config maps and lookup tables not covered by IDEATION-4 section 4

Status: **KEEP** = candidate here; **D** = exact consistency check (section 7); **DUP** = already measured (id); **LOW** = no decision uses it, or no clean truth.

| number / label / map | where (file:line) | acted on by | status |
|---|---|---|---|
| Sector map, base vs overrides; `ignore_sectors [other]` | config/sectors.yaml:17-130 and overrides; crates/atx/src/live.rs:976-990; crates/at-risk/src/live.rs:645-662; config/risk.yaml:94-95 | live same-bet rule, hedge refusal | KEEP AUD-SECT; D-SECT-1 / 3 |
| Desk-printed sector | src/ai_trader/desk/xs.py:108-124 (sector_of, load_sectors: base map only) | xs.json / xs.md, geometry attention | D-SECT-2 |
| Paper-intent cluster map (10 symbols) | src/ai_trader/agent/session.py:45-46; agent/decision.py:567 | paper intent field `symbol_cluster` | D-SECT-4 |
| Live tier spread input (one REST touch at the decision) | crates/atx/src/live.rs:1038-1044; crates/at-risk/src/live.rs:240-241 | notional cap, stop budget, refusal | KEEP AUD-TIERFLAP |
| Fee class from symbol_type (paper vs live) | crates/atx/src/exec_intents.rs:383; crates/atx/src/live.rs:1085-1086; crates/at-risk/src/fees.rs:90-101 | paper / replay fills, live sizing | D-FEE-2 |
| Paper book funding | crates/at-exec/src/paper.rs (no funding term) | paper R, packet 'sum R', H-WS16-15, H-AI1/2 | D-PB-1 |
| Instrument rules for paper rounding | crates/atx/src/exec_intents.rs:372-387 (lake snapshot at now) | paper qty / tick rounding | D-INST-1 |
| BTC field touch probabilities and touch prices | desk/geometry.py:257-279; desk/snapshot.py:266-268; field/cards.py:39-63 | geometry.md, snapshot, livedash | KEEP AUD-FLD; D-FLD-1 |
| decay_24h_pct (DESKFIX, phi 0.85 for all coins) | desk/xs.py:43, :193, :201-231 | xs.json cost line | KEEP AUD-DECAY; KEEP TRT-FPHI |
| Challenge card funding block (window, run-rate, 72 h mean) | desk/challenge.py:284-297, :549-551; calibration :1448, :1557 | CORE verdict (P_funding), card text | D-CH-1 |
| Challenge CORE S score and verdict thresholds | desk/challenge.py:77-83, :142-199 | advisory hold / tighten | DUP H-CH3D-2 (contradicts HO) |
| Challenge zone touch / hold numbers | desk/challenge.py:966, :1359 (research.srz.card) | card text | DUP SRZ forward (H-SRZ-F1) |
| Challenge OI artefact filter OI_SUSPECT 1.0 | desk/challenge.py:84 | P_oi | LOW |
| Packet rule text 'one trend position' | agent/decision.py:718 vs config/risk.yaml:7 | the LLM's rules | D-PKT-1 |
| Session schedule and prompt_version labels | config/settings.yaml:87-88, :141; agent/decision.py:58-64, :149-153 | logged pins (principle 8) | D-PKT-2 |
| Packet signal close and sigma | agent/decision.py:299-313; agent/session.py:295-303 | the LLM's card | D-PKT-3 / 4 |
| Packet labels 'IC ~0.03', 'entry abs(s) >= 0.30' | agent/decision.py:310; agent/trend_sleeves.py:69 | the LLM's card | D-PKT-5 (expected pass) |
| PRIOR_NET_R 0.10 vs live min 0.10 (inclusive) | agent/trend_sleeves.py:78; config/risk.yaml:13, :70 | live E[R] gate for spec A | D-PNR-1; the value itself POW |
| Peg alert 0.70 over 20 checks | agent/trend_sleeves.py:85, :545 | peg-quality alert | D-PEG-1 |
| Kill monitor 100 trades / -0.30 R | agent/trend_sleeves.py:82 | spec A kill | D-KILL-1 (descriptive) |
| D3 fail-safe: stale flow 20 min = elevated | live/gates.py:91 and docstring :41-44 | live entries (stops >= 2 sigma) | D-D3-1 |
| D2 release calendar | live/gates.py:59 (EVENTS_PATH), :67-73 | live entries near CPI / NFP / FOMC; packet band flags | D-CAL-1 |
| TradFi weekend window, no holidays | research/calendar.py:10, :29 | R-PX-9(a), weekend flags | D-CAL-2 |
| Challenge recurring catalysts | desk/challenge.py (news block) | card text | D-CAL-3 |
| Liveness coverage and RED rule | ops/liveness.py:21-24; research/ledger/loops.yaml; forward_reads.yaml `feed` | data-loss detection | D-LIVE-1 / 2 |
| Universe L copies | config/settings.yaml:117-118, :249-250; live/gates.py:85-87; agent/trend_sleeves.py:80-81 | sigma, gates, sleeves | D-UNI-1 |
| Sigma shadow stale / late lines | risk/sigma_shadow.py:9-12, :38 | the stop sigma's inputs | D-SIG-2 |
| R-MAP-3..7 start-of-day cell | execution/gate.py:10-13; research/rules.yaml:1137-1235 | paper gate | LOW: no R-MAP rule names the live trend sleeves |
| Tape alert labels (spoof, iceberg, algo, sweep) | config/tape.yaml | console and journal only | LOW: the desk snapshot does not read them; intent has no truth |
| execution.default_leverage 5 vs live_small 10 | config/settings.yaml:18; config/risk.yaml:105 | margin only | LOW (documented) |

## 5. Screening results

- **D (27 raw, 26 checks).** Most new 'numbers' turned out to be consistency questions with an exact answer: a map read two ways, a label left behind by a version change, a fix applied to one copy of a computation and not the other, a fail-safe whose cost was never counted. They need no prior and no trial count. Section 7 lists them with the evidence already in hand.
- **DUP (12).** The challenge card's CORE verdict (H-CH3D-2), its zone numbers (SRZ forward), the live-network ACI bands (H-DCAL-2), the packet's weekend factor (H-VM6 / H-NN7 / H-DS4, UNTESTED-3), the R-FLOW-2 cluster rate (MICRO), the D3 forward read (H-AUD-D3-L) and REPL's own survivors.
- **LOW (18).** No decision reads the answer (tape alert labels, OI flag, depth cap, correlation cache, margin settings), there is no clean truth (players words), or the claim is near-martingale (printed levels 'break more than hold': cap 0.03).
- **POW (2).** The spec A net E[R] prior of 0.10 against realised R: WS16's per-trade sd is about 4 R, so +0.1 R needs about 10,000 trades. Per-coin liquidation-map hit ratios have too few events per coin.
- **DATA (5), FWD (4), VAR (4), EXH (2).** The stop-slip replication on a millisecond tape needs Bybit's public trade dumps (trades_raw holds one day). The minute-resolution mark-vs-last work needs 1m mark klines. Binance has no book or premium index on disk. Per-coin 4h tails and spread shapes are closed.
- **Dropped after drafting: AUD-SIGSCALE** (the logged stop sigma under-forecasts realised variance). It is AUD-NU's lead re-read on overlapping bars, so it is a post hoc re-test. H-DCAL-3's 2027 read will show the unconditional calibration in its state means anyway.

## 6. The programmes and their candidates (top 20, ranked by EIV inside each programme)

Global ranks are in Appendix A. Each block lists its primary first.

### 6.1 REPL-2

Candidates: 7; summed EIV 1.81; prior sum 1.28; programme EIV 0.88 (1.01 uncapped); primary **REP-D3SE-BN**.

Today's later survivors moved to data that did not produce them: Binance klines and funding (a venue the desk does not trade), the 106 printed liq_map symbols READAUD could not test, and new days (January 2027). MEC-WICK is a new measurement on MEC-MARK's units: it asks what the trigger disagreement costs. The v3 cap is 0.20, and every registration pre-states a smaller effect. Decision value is mixed. REP-D3SE-BN changes a live gate's parameters. REP-PEGF confirms a pending cost budget. The Binance replications mostly buy portability.

#### REP-D3SE-BN (PRIMARY; rank 2; raw R02; kind: replication): Replication of H-AUD-D3 on Binance 1m klines for the D3 pool's alts (coin-time the gate never saw): 5m bins that the frozen BTC M4b self-excitation (+ M5 release) state calls elevated carry at least 1.543x the baseline jump rate

- **H0 / H1:** R_el = sum of jumps / sum of mu in elevated bins <= 1 / R_el has a one-sided 95 % lower bound above 1 and a point estimate >= THRESHOLD 1.543, in both segments; the registration pre-states a smaller effect than Bybit's Part B (2.00). Secondary (the packet's 'intensity x' label): realised / predicted lambda in elevated bins < 1 in both segments (GATEAUD 0.73 / 0.48).
- **Target:** Lee-Mykland 5m jumps (|r / f| / sigma_bv > 4.3046) from Binance 1m klines aggregated to 5m with the gate's conventions; a minute is valid when its kline exists with n_trades > 0 (the premise step measures agreement with the 17-of-20 rule on the overlap with the gate cache).
- **Conditioner / event:** gate state from the frozen M4b / M5 terms; liquidation term set to 0 (no Binance liquidation stream: disclosed).
- **Exact live comparator (file:line; reproduced in the premise step before registering):** src/ai_trader/live/gates.py:76-84 (M4B_THETA, M5_RELEASE, LIQ terms, THRESHOLD 1.5429, LM_THR_5M 4.3046), :230 (self_series), :653 (replay), :85-88 (POOL; every pool coin uses BTC's fitted M4b parameters).
- **Horizon / universe:** 5 minutes (the gate's bin) / the 19 non-BTC pool coins on Binance (TRX, ATOM, ETC have no Binance klines on disk; BTC excluded as M4b's fit data).
- **Data path:** data/research/relx/binance_klines_1m (180 perps, 2021-01 .. 2026-12-19, 3.0 GB, streamed per symbol-year); data/research/news/events/events.parquet.
- **Test and inference:** Pooled ratio estimator with an episode-day bootstrap (2,000), one-sided; per-coin ratios descriptive.
- **Segments or internal split:** IS 2022-01-01 .. 2026-06-30; HO 2026-07-01 .. 2026-12-19.
- **Family (ledger):** jumps -> FORECAST.
- **Cost break-even:** n/a (gate calibration).
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'replication of a strict survivor' 0.20 -> **0.200**. V 2, F 0.75, L 2 -> EIV **0.340**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** GATEAUD Part B: 186 jumps in 20,295 elevated bins over 16 days. Here about 4.5 years x 19 coins in IS: ln-ratio SE about 0.03; HO about 5.5 months: SE about 0.06. Power is not the risk; transfer is (kline validity, no liquidation term). Judged power to pass the strict rule if true: 0.75.
- **Look-ahead risks:** Frozen parameters; vbar expanding; hour-of-day factor from past days only; releases from the pre-published schedule. REPL found flat filler bars in two Binance files that its premise missed (H-TAILX-1 replication): the premise step here counts and drops flat zero-volume runs before any jump is counted.
- **Novelty (closest ids):** H-AUD-D3 (Bybit pool, 31 post-fit days, supports both parts); H-WS05-10 / 11 / 11b (the fit). M4b was fitted on BTC lake 5m bars only; its transfer to alts, which the live gate assumes, was never tested.
- **Decision it changes:** Keep BTC's M4b parameters for every pool coin, or refit per coin or per liquidity group; relabel the gate's 'jump intensity x' read-out as an upper reading if the calibration arm confirms the overstatement on years of data.
- **What a null teaches:** BTC's self-excitation does not transfer to alts; on alts the elevated state is noise (refit or drop the self-excitation term for them).

#### REP-PEGF (secondary; rank 3; raw R11; kind: replication): Forward replication of H-AUD-SLIPT-P and H-TRT-PEG on new days: on the first 20 collected days of 2027 the pegged-entry cost beyond the decision mid exceeds the engine's 1.3 bp in the mid and illiquid tiers, and December fill-rate ranks persist

- **H0 / H1:** Mean peg cost <= 1.3 bp in both the mid and the illiquid tier / Mean > 1.3 bp in either tier (Holm over two), pre-stating 2.5-3.5 bp (mid) and 3-4.5 bp (illiquid). Secondary: Spearman(fill rate Dec, Jan) >= 0.5 with a bootstrap 10th percentile above 0.3.
- **Target:** REPEG cost at the touch with a taker chase after 15 minutes (COSTAUD definition, frozen code).
- **Conditioner / event:** tier from the previous day.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** config/risk.yaml:26-29 (paper_entry slip 1.3, window 15) and :96-100 (live entry slip 1.3); crates/at-risk/src/fees.rs:40-42 (round_trip_frac_pegged); crates/at-risk/src/live.rs:603-605 (entry_bps = maker + peg slip in the live budget); src/ai_trader/research/costaud/measure.py (frozen as run).
- **Horizon / universe:** 15-minute peg window / collected linear crypto perps with a tier.
- **Data path:** lake flow_3s linear 2027-01-01 .. 01-20, extracted daily into COSTAUD's c3 format (about 1.5 GB of disk) inside the 14-day retention. REPL's repl_as1f loop (0223d7e) copies only the 20 Tier-A perps, so this needs its own extraction of the tiered perps (a second loop or an extension: the desk's call).
- **Test and inference:** Symbol x day two-way clustered mean, one-sided; frozen code (hash pinned), one read after day 20.
- **Segments or internal split:** Forward only (new days).
- **Family (ledger):** execution -> TREND_OVERLAY.
- **Cost break-even:** the cost itself.
- **Prior (charter v3):** analyst 0.85 / 3 = 0.283, cap 'replication of a strict survivor' 0.20 -> **0.200**. V 2, F 0.8, L 1 -> EIV **0.340**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** COSTAUD's two-way SE 0.16-0.37 bp at 25 days; at 20 days about 0.3-0.45 bp, MDE about 1 bp above 1.3 (measured effects are 2-3 bp above). Judged power to pass the strict rule if true: 0.95.
- **Look-ahead risks:** Frozen code; previous-day tiers; no parameter chosen on January.
- **Novelty (closest ids):** H-AUD-SLIPT-P (supports, survives program-wide), H-TRT-PEG (supports), EXEC-V1C (v1c coins). New days only.
- **Decision it changes:** Apply COSTAUD's peg slip budget (2.0 / 3.5 / 4.5 bp) in E[R] and the per-coin peg window, both pending, with a forward confirmation on a new regime.
- **What a null teaches:** The peg cost was a Nov-Dec (Christmas) regime property.

#### REP-LQ4F-X (secondary; rank 5; raw R04; kind: replication): Replication of H-REP-LQ4F on the printed liq_map symbols READAUD could not test: for the about 106 printed symbols without lake 1h bars, hours that trade into a printed bin record more liquidation USD than matched moves that do not

- **H0 / H1:** Mean d (ln liquidation USD, event hour - matched hour) <= 0 / Mean d > 0 with a one-sided 95 % lower bound above 0 in both halves; the registration pre-states a smaller effect than READAUD's +0.79 ln units.
- **Target:** ln liquidation USD in hours whose 1m path trades into a printed bin vs matched hours with the same ln excursion that do not (READAUD's caliper design).
- **Conditioner / event:** printed bin of the snapshot in force.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** src/ai_trader/desk/geometry.py:37-40 (LIQ_LEVERAGE (10, 25, 50) equal weights, LIQ_MMR 0.005, LIQ_BIN_FRAC 0.0025) and docstring :12-15 (7 d of 1h OI rises, 50 / 50, removed once traded through); research/readaud lq4f code (frozen).
- **Horizon / universe:** 1 hour / printed map symbols without lake 1h bars, with flow_1m and liquidation-stream coverage (the stream carries 220 symbols, pilot).
- **Data path:** research/desk/*/*/geometry.json (765 snapshots); lake flow_1m (1m high / low); lake liquidations.
- **Test and inference:** READAUD's matched design, day-cluster bootstrap; halves by date.
- **Segments or internal split:** Clean holdout only: Part A / Part B by date, split so each half has at least 100 events (premise count).
- **Family (ledger):** lq2_validation -> FORECAST.
- **Cost break-even:** n/a (printed read-out).
- **Prior (charter v3):** analyst 0.55 / 3 = 0.183, cap 'replication of a strict survivor' 0.20 -> **0.183**. V 2, F 0.8, L 1 -> EIV **0.313**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** READAUD: 276 matched events, SE about 0.09 ln units. Small coins: perhaps 400-800 events with noisier liquidation counts, MDE about 0.25 ln units. Judged power to pass the strict rule if true: 0.60.
- **Look-ahead risks:** Bins as printed at each snapshot; outcome hours after the snapshot.
- **Novelty (closest ids):** H-REP-LQ4F (40 liquid symbols, supports), H-LQ2-4 / 4b. Small coins (higher leverage, thinner books) are untested.
- **Decision it changes:** Keep printing the liq_map for every token (146 printed) or only where validated (liquid coins); same for the challenge card's nearest-cluster line.
- **What a null teaches:** The estimated map locates forced flow only on liquid coins.

#### MEC-WICK (secondary; rank 13; raw R06; kind: mechanical): Last-only stop crossings are mostly wicks: when last crosses a desk-distance stop level and mark does not in that hour, last is back on the safe side at the next 1h close at least 10 points more often than after crossings where both prices cross

- **H0 / H1:** Delta = P(back inside at +1h | last-only) - P(back inside at +1h | both crossed) <= 0 / Delta > 0 with a one-sided 95 % lower bound above 0.10, in both parts. Secondary: the same at +4h; R the stop-out would have cost vs holding to +4h, in sigma units.
- **Target:** Close on the safe side of the level at +1h (+4h).
- **Conditioner / event:** crossing type (last-only vs both), from READAUD's frozen MEC-MARK units (1.5 / 2.5 / 4 sigma_1h from random entries).
- **Exact live comparator (file:line; reproduced in the premise step before registering):** config/risk.yaml:101 (live_small.stop_trigger_by MarkPrice); config/settings.yaml:16-17 (execution stop MarkPrice, tp LastPrice).
- **Horizon / universe:** 1h and 4h after the crossing hour / crypto perps with lake mark and last 1h bars (92; mark from 2026-10-01); TradFi descriptive.
- **Data path:** lake bars 1h price_type last and mark.
- **Test and inference:** Difference of proportions, day-clustered; one-sided.
- **Segments or internal split:** Clean holdout only: Part A Oct-Nov, Part B Dec (READAUD's split).
- **Family (ledger):** execution -> TREND_OVERLAY.
- **Cost break-even:** n/a (exit trigger choice).
- **Prior (charter v3):** analyst 0.45 / 3 = 0.150, cap 'mechanical measurement' 0.10 -> **0.100**. V 2, F 0.85, L 2 -> EIV **0.210**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** Part B about 1,500 last-only crossings: SE of Delta about 0.015, MDE about 0.04 beyond the 0.10 bar. Judged power to pass the strict rule if true: 0.85.
- **Look-ahead risks:** Hour bars only show which hour crossed (a lower bound of minute disagreement); outcomes strictly after the crossing hour.
- **Novelty (closest ids):** H-MEC-MARK (supports: 6-7 % of crossings differ, last crosses first about 10x more often). Whether those last-only crossings revert was not measured.
- **Decision it changes:** Keep MarkPrice for exchange-side stops (supports: mark skips stop-outs that revert) or switch to LastPrice (null: last-only crossings continue and mark only exits later). A user decision.
- **What a null teaches:** Last-only crossings are real moves; MarkPrice only delays the exit.

#### REP-BASIS-F (secondary; rank 14; raw R15; kind: replication): Forward replication of H-TRT-BASIS: in January 2027 the printed mark-index basis flags concentrate on the same coins as in December (Spearman of per-token flag rates >= 0.5; December's top five carry >= 50 % of January's flags)

- **H0 / H1:** Spearman < 0.5 or the top-five share < 0.5 / Spearman >= 0.5 with a bootstrap 10th percentile above 0.3, and the top-five share >= 0.5.
- **Target:** Per-token share of snapshot rows with |basis_bp(mark, index)| >= 25 bp.
- **Conditioner / event:** December rank.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** src/ai_trader/desk/xs.py:52 (FLAG_RULES basis_abs_bp 25.0), :253 (basis_bp: 1e4 ln(mark / index)), :374 (the flag reads the mark-index basis).
- **Horizon / universe:** one month / crypto tokens printed in both months.
- **Data path:** research/desk/*/*/xs.json (December recorded; January forward).
- **Test and inference:** Spearman with a token bootstrap; frozen code.
- **Segments or internal split:** Forward only (new month).
- **Family (ledger):** TRAIT -> FORECAST.
- **Cost break-even:** n/a (attention flag).
- **Prior (charter v3):** analyst 0.75 / 3 = 0.250, cap 'replication of a strict survivor' 0.20 -> **0.200**. V 1, F 0.95, L 1 -> EIV **0.210**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** About 40 tokens: Spearman SE about 0.13; December's 0.90 leaves a wide margin. Judged power to pass the strict rule if true: 0.90.
- **Look-ahead risks:** Frozen code; January rows only.
- **Novelty (closest ids):** H-TRT-BASIS (Spearman 0.90 within Nov-Dec; BTW, O, INIT, POWER, TRUMP took 89 % of flags).
- **Decision it changes:** Centre the basis flag on each coin's trailing basis or exclude the persistent coins (pending from READAUD).
- **What a null teaches:** The concentration was a December property.

#### REP-FREAD-BN (secondary; rank 15; raw R01; kind: replication): Replication of H-AUD-FREAD on Binance funding: at trailing-90-day decile extremes the payer's realised 7 d funding is at most 0.8 of the last-print run-rate

- **H0 / H1:** Median ln(realised 7 d / run-rate) >= ln 0.8 / Median < ln 0.8, one-sided, in both segments; arm (Holm): the 24 h version.
- **Target:** Signed payer funding over the next 7 d (24 h) vs xs.annualise(last, interval) / 365 x 7.
- **Conditioner / event:** last print in its trailing-90-day top / bottom decile; interval switches within +-7 d excluded.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** src/ai_trader/desk/xs.py:187 (annualise), :201-231 (funding_stats ann_pct_last).
- **Horizon / universe:** 7 d (24 h) / Binance USDT-M perps in relx.
- **Data path:** data/research/relx/binance_funding (shared pass with AUD-DECAY).
- **Test and inference:** Median ln ratio, week-clustered bootstrap; one-sided.
- **Segments or internal split:** IS 2021-04 .. 2026-06; HO 2026-07-01 .. 2026-11-23.
- **Family (ledger):** DESKAUD -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (charter v3):** analyst 0.80 / 3 = 0.267, cap 'replication of a strict survivor' 0.20 -> **0.200**. V 1, F 0.9, L 1 -> EIV **0.200**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** Binance IS about 50k extreme origins: SE about 0.03; HO about 0.06 (READAUD's effect is ln 0.17, far beyond). Judged power to pass the strict rule if true: 0.90.
- **Look-ahead risks:** Calc_ts semantics checked in REPL's premise (722,967 / 722,967 within 60 s).
- **Novelty (closest ids):** H-AUD-FREAD (Bybit, supports both segments, survives program-wide). New venue.
- **Decision it changes:** Whether the run-rate label and cost lines generalise beyond Bybit (a server package on another venue); nothing live otherwise.
- **What a null teaches:** The overstatement is a Bybit cap / decay property.

#### REP-RSF-BN (secondary; rank 16; raw R09; kind: replication): Replication of H-AUD-RSF on Binance 1h bars: |rs_sigma_4h| >= 2.5 fires at 1.3x nominal or more, and the empirical 1.24 % quantile lies in [2.8, 3.4] (the proposed 3.1 threshold transfers)

- **H0 / H1:** Flag ratio <= 1.3 / Flag ratio > 1.3 (lower bound above 1.3) and the 1.24 % quantile's 90 % CI inside [2.8, 3.4], both segments.
- **Target:** Share of coin-hours with |rs_sigma_4h| >= 2.5, rs against the Binance equal-weight crypto basket (xs.py definitions).
- **Conditioner / event:** none.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** src/ai_trader/desk/xs.py:8 (rs_sigma definition), :48 (FLAG_RULES rs_sigma_4h_abs 2.5), :145 (relative_strength), :365 (the flag).
- **Horizon / universe:** 4h relative return / Binance USDT-M perps in bn1h.
- **Data path:** data/research/casclong/bn1h (180 perps, 2021-01 .. 2026-12-19).
- **Test and inference:** Ratio with day-clustered SE; quantile by bootstrap.
- **Segments or internal split:** IS 2021-07 .. 2026-06; HO 2026-07 .. 2026-12-19.
- **Family (ledger):** DESKAUD -> FORECAST.
- **Cost break-even:** n/a (attention flag).
- **Prior (charter v3):** analyst 0.75 / 3 = 0.250, cap 'replication of a strict survivor' 0.20 -> **0.200**. V 1, F 0.9, L 1 -> EIV **0.200**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** Millions of coin-hours: the ratio's SE is under 0.05 in each segment. Judged power to pass the strict rule if true: 0.90.
- **Look-ahead risks:** 168 h trailing sd only; bn1h is built from Binance klines, so flat filler bars (REPL lesson) are counted and dropped in the premise step.
- **Novelty (closest ids):** H-AUD-RSF (Bybit, supports: 2.12 / 2.05x; quantile 3.14 / 3.09).
- **Decision it changes:** Adopt 3.1 as a venue-general 4h flag threshold (pending from READAUD).
- **What a null teaches:** The 2x misfire is specific to Bybit's universe.

### 6.2 COSTTRT

Candidates: 5; summed EIV 1.31; prior sum 0.68; programme EIV 0.81 (1.20 uncapped); primary **TRT-TAKSLIP**.

The per-coin cost parameters COSTAUD recommended (per-symbol slippage overrides, per-coin peg slip and window, per-symbol TradFi slippage, stop budgets) all assume that a coin's cost persists. None of that was tested. Four of the five candidates read COSTAUD's per-decision files (143 MB; no flow_3s); TRT-PEGWIN re-simulates on COSTAUD's 3 s cache. The likely outcome for the half-spread-driven ones is 'supports': spreads persist. Their value is the parameter they license.

#### TRT-TAKSLIP (PRIMARY; rank 6; raw T01; kind: trait): Per-coin taker exit slippage beyond the decision mid is a persistent coin trait (Spearman Part A vs Part B >= 0.5), so a trailing-month per-symbol slippage override is valid

- **H0 / H1:** Spearman < 0.5, or its bootstrap 10th percentile <= 0.3 / Spearman >= 0.5 with a bootstrap 10th percentile above 0.3 (H-TRT-PEG's rule). Secondary: the Part A per-symbol mean predicts Part B better than the tier mean (MAE ratio < 0.8).
- **Target:** Per-symbol mean two-sided taker slip at the tier notional (COSTAUD definition).
- **Conditioner / event:** none.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** config/fees.yaml:18 (crypto slippage_bps 2.0) and :25 (symbols: {} - no overrides); crates/at-risk/src/fees.rs:28-31 and :90-101 (class_of / rates: a symbol override beats the class).
- **Horizon / universe:** one month / crypto symbol-tiers with >= 200 decisions in each part.
- **Data path:** data/research/costaud/meas/full/taker/*.parquet (239 symbol files; per-decision slip, tier, time); derived from flow_3s, no lake read.
- **Test and inference:** Spearman with a symbol bootstrap (2,000); secondary paired MAE.
- **Segments or internal split:** Clean holdout only: Part A November, Part B December; sensitivity Dec 1-14 vs Dec 15-28 (Part A has 9 tiered days).
- **Family (ledger):** TRAIT -> FORECAST.
- **Cost break-even:** the cost itself.
- **Prior (charter v3):** analyst 0.80 / 3 = 0.267, cap 'persistent per-asset trait' 0.15 -> **0.150**. V 2, F 0.95, L 1 -> EIV **0.305**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** About 100 symbols: Spearman SE about 0.08; detects rho >= 0.65 against the 0.5 bar. Judged power to pass the strict rule if true: 0.85.
- **Look-ahead risks:** Disjoint months; no tuning.
- **Novelty (closest ids):** COSTAUD reported per-symbol means (seen: AKE 11.4, MOVR 9.8, VELO 9.3 bp ...) but never their persistence; IDEATION-4 T05 folded it into AUD-SLIPT as an arm that was not run; MICRO's L2-MKH is markouts, not slippage.
- **Decision it changes:** Per-symbol slippage overrides in fees.yaml from the trailing month (COSTAUD's recommendation assumes persistence), for live sizing and E[R].
- **What a null teaches:** Per-symbol slippage is noise around the tier mean; use tier values.

#### TRT-PEGCOST (secondary; rank 7; raw T02; kind: trait): Per-coin pegged-entry cost (fill vs decision mid, chase included) is a persistent coin trait (Spearman Part A vs Part B >= 0.5), so a per-coin peg slip in E[R] is valid

- **H0 / H1:** Spearman < 0.5, or its 10th percentile <= 0.3 / Spearman >= 0.5 with a bootstrap 10th percentile above 0.3. Secondary: Part A per-coin cost beats the tier mean for Part B (MAE ratio < 0.8).
- **Target:** Per-coin mean REPEG cost at 4h closes (COSTAUD's peg definition, 15-min window, taker chase).
- **Conditioner / event:** none.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** config/risk.yaml:26-29 and :96-100 (slip_bps 1.3 for every coin); crates/at-risk/src/fees.rs:40-42; crates/at-risk/src/live.rs:603-605.
- **Horizon / universe:** one month / crypto perps with >= 50 peg decisions in each part (COSTAUD: 67 coins in TRT-PEG).
- **Data path:** data/research/costaud/meas/full/peg (184 files; filled, chase, cost, symbol) and peg4h.
- **Test and inference:** Spearman with a coin bootstrap.
- **Segments or internal split:** Clean holdout only: Part A November, Part B December.
- **Family (ledger):** TRAIT -> FORECAST.
- **Cost break-even:** the cost itself.
- **Prior (charter v3):** analyst 0.75 / 3 = 0.250, cap 'persistent per-asset trait' 0.15 -> **0.150**. V 2, F 0.95, L 1 -> EIV **0.305**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** About 67-180 coins: Spearman SE 0.06-0.10. Judged power to pass the strict rule if true: 0.85.
- **Look-ahead risks:** Disjoint months.
- **Novelty (closest ids):** H-TRT-PEG (fill rate rho 0.85 and time to fill 0.90 persist; 5-min markout of fills not shown, rho 0.48); H-AUD-SLIPT-P (tier means). The cost per coin was never tested.
- **Decision it changes:** A per-coin peg slip in E[R] (instead of 1.3 or a tier value) for paper and live entries.
- **What a null teaches:** Peg cost differences across coins within a tier are noise.

#### TRT-TFSLIP (secondary; rank 8; raw T03; kind: trait): TradFi perps' taker slippage is a per-symbol trait that persists from November to December (Spearman >= 0.5 over the 37 perps), so a per-symbol TradFi slippage table is valid

- **H0 / H1:** Spearman < 0.5, or its 10th percentile <= 0.3 / Spearman >= 0.5 with a bootstrap 10th percentile above 0.3; secondary: the session effect within symbols is below 20 % (COSTAUD's reading) in Part B.
- **Target:** Per-symbol mean two-sided taker slip at USD 100, all sessions pooled.
- **Conditioner / event:** none.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** config/fees.yaml:19-22 (tradfi slippage_bps 2.0, 'not yet measured'); crates/atx/src/live.rs:1085-1086 (TradFi class).
- **Horizon / universe:** one month / the 37 collected TradFi perps (stocks, ETFs, metals, oil, FX).
- **Data path:** data/research/costaud/meas/full/taker (TradFi rows: cls / stype).
- **Test and inference:** Spearman with a symbol bootstrap; medians as a robustness reading (dead books drive means).
- **Segments or internal split:** Clean holdout only: Part A November (6-17 days by session), Part B December.
- **Family (ledger):** TRAIT -> FORECAST.
- **Cost break-even:** the cost itself.
- **Prior (charter v3):** analyst 0.70 / 3 = 0.233, cap 'persistent per-asset trait' 0.15 -> **0.150**. V 2, F 0.9, L 1 -> EIV **0.290**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** 37 symbols: Spearman SE about 0.15; detects rho >= 0.75 against the 0.5 bar. Judged power to pass the strict rule if true: 0.60.
- **Look-ahead risks:** Disjoint months.
- **Novelty (closest ids):** H-AUD-TFSLIP (sessions; inconclusive; 'cost belongs to the symbol' was descriptive), H-AUD-TFSLIP-L (sessions, 2027-04-05).
- **Decision it changes:** A per-symbol TradFi slippage table in fees.yaml (0.5 bp for index ETFs, mega-caps, gold and oil; 5-10 bp for sector ETFs; exclude CORZ and MARA), as COSTAUD recommended.
- **What a null teaches:** TradFi per-symbol costs move month to month; keep a class value.

#### TRT-STOPSLIP (secondary; rank 12; raw T04; kind: trait): Per-coin stop-exit slippage tail (p95 beyond the stop level, COSTAUD's 3 s method) is a persistent coin trait (Spearman Part A vs Part B >= 0.5)

- **H0 / H1:** Spearman < 0.5, or its 10th percentile <= 0.3 / Spearman >= 0.5 with a bootstrap 10th percentile above 0.3.
- **Target:** Per-coin p95 of stop slip (bp beyond the level; trade-through trigger at 1 / 2 / 4 sigma_1h).
- **Conditioner / event:** none.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** config/risk.yaml:80-83 (stop_slip_bps 10 / 25 / 60 per tier); crates/at-risk/src/live.rs:607-610 (max_loss_usd with the tier's stop slip).
- **Horizon / universe:** one month / crypto perps with >= 100 triggers in each part.
- **Data path:** data/research/costaud/meas/full/stop (184 files) and stop_mid (robustness).
- **Test and inference:** Spearman with a coin bootstrap; the mid-through trigger as robustness.
- **Segments or internal split:** Clean holdout only: Part A November, Part B December.
- **Family (ledger):** TRAIT -> FORECAST.
- **Cost break-even:** the cost itself.
- **Prior (charter v3):** analyst 0.35 / 3 = 0.117, cap 'persistent per-asset trait' 0.15 -> **0.117**. V 2, F 0.9, L 1 -> EIV **0.231**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** About 100 coins: Spearman SE about 0.08; but p95s are noisy because stops cluster in a few crashes. Judged power to pass the strict rule if true: 0.50.
- **Look-ahead risks:** Disjoint months; the 3 s method overstates levels about 2.8x (COSTAUD), which ranks do not care about.
- **Novelty (closest ids):** H-AUD-SLIPT-S (tier p99, supports as an upper bound); IDEATION-4 T05 (per-coin stop slip, folded, not run).
- **Decision it changes:** A per-coin stop budget in the 2 USD worst-case check (instead of the tier's).
- **What a null teaches:** Stop tails are crash-driven, not a coin property; keep tier budgets.

#### TRT-PEGWIN (secondary; rank 18; raw T05; kind: trait): A coin's cost-minimising peg window (from the a priori grid 5 / 15 / 30 / 60 min) chosen on November lowers its December entry cost against the fixed 15 minutes by 0.2 bp or more

- **H0 / H1:** Mean December cost(window chosen on Nov) - cost(15 min) >= -0.2 bp / The difference < -0.2 bp with a one-sided 95 % upper bound below 0.
- **Target:** Per-decision REPEG cost incl. the taker chase at the window's end.
- **Conditioner / event:** the per-coin window chosen on Part A.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** config/risk.yaml:96-100 (live entry window_min 15) and :26-29 (paper window 15); src/ai_trader/agent/trend_sleeves.py:73 (PEG_WINDOW_MIN 15.0).
- **Horizon / universe:** the window / crypto perps with >= 50 peg decisions in each part.
- **Data path:** data/research/costaud/c3 (COSTAUD's derived 3 s cache, 3.9 GB; not the lake), re-simulated with the frozen REPEG code at four windows.
- **Test and inference:** Coin-clustered paired mean difference, one-sided.
- **Segments or internal split:** Clean holdout only: choose on Part A (November), score on Part B (December).
- **Family (ledger):** TRAIT -> FORECAST.
- **Cost break-even:** the cost itself.
- **Prior (charter v3):** analyst 0.35 / 3 = 0.117, cap 'persistent per-asset trait' 0.15 -> **0.117**. V 2, F 0.7, L 1 -> EIV **0.184**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** About 100 coins x hundreds of decisions: SE of the mean difference about 0.08 bp. Judged power to pass the strict rule if true: 0.60.
- **Look-ahead risks:** Choice on November only; four a priori windows (TW-1: hundreds of decisions per coin and choice).
- **Novelty (closest ids):** H-TRT-PEG (fill-rate and time-to-fill persistence); EXEC-V1C (a taker chase after about 15 min, pooled). No per-coin window was tested.
- **Decision it changes:** A per-coin peg window and chase time for live and paper entries (COSTAUD's pending recommendation).
- **What a null teaches:** The fixed 15 minutes is as good as a per-coin choice.

### 6.3 DESKAUD-2

Candidates: 4; summed EIV 1.13; prior sum 0.62; programme EIV 0.75 (0.82 uncapped); primary **AUD-SECT**.

Desk inputs no audit has touched: the live sector clusters, the BTC field's touch probabilities, the tier rule's spread reading and the new decay-adjusted funding cost. Each has a truth on disk and a live decision attached. The D-checks of section 7 (D-SECT-1/2/3, D-FLD-1) are part of this block's premise step.

#### AUD-SECT (PRIMARY; rank 1; raw A03; kind: audit): The live same-bet rule's sector labels carry same-bet information beyond btc_beta: among pairs not already clustered by btc_beta, within-sector pairs have a BTC-residual 1h correlation at least 0.05 above cross-sector pairs

- **H0 / H1:** Delta = mean residual correlation (within-sector pairs) - (cross-sector pairs) <= 0.05 / Delta > 0.05 with a one-sided 95 % lower bound above 0, in both segments. Contradicts iff the upper 95 % bound of Delta is below 0.05 in both segments (the labels add no same-bet information).
- **Target:** Correlation over the next 720 h of 1h log returns after removing each coin's BTC beta (fitted on the trailing 720 h at the origin), for pairs whose legs are both non-btc_beta at the origin under the live rule (corr <= 0.7, min_obs 300). Secondary: the idiosyncratic co-stop rate (both legs move > 2 sigma_1h the same way in an hour with |BTC| < 1 sigma_1h), within vs cross.
- **Conditioner / event:** the effective live sector label (config/sectors.yaml overrides > sectors, D-SECT-1 first).
- **Exact live comparator (file:line; reproduced in the premise step before registering):** crates/atx/src/live.rs:976-990 (sectors(): reads 'sectors' then 'overrides', so overrides win); crates/at-risk/src/live.rs:645-662 (clusters_of adds 'sector:<s>' unless ignored, plus btc_beta; correlated(): one shared label = the same bet); config/risk.yaml:67 (max_same_direction 2), :94-95 (sector_file, ignore_sectors [other]); config/sectors.yaml (112 base entries, 78 overrides, 36 differ).
- **Horizon / universe:** next 720 h after weekly origins / crypto perps with an effective live sector other than 'other'.
- **Data path:** lake bars 1h last (92 perps from 2020); data/research/dcx/raw/k5 (Bybit 5m klines, 778 perps, 2024-12-01 .. 2026-12-18, aggregated to 1h) to widen the cross-section.
- **Test and inference:** Pair-level Delta with two-way clustering (origin month x sector); a label-permutation null within origins (2,000 draws) as robustness; per-sector secondaries (meme, l1, defi, ai, l2, gaming, exchange, payments, privacy, oracle, infra) under Holm.
- **Segments or internal split:** IS weekly origins 2021-01 .. 2026-05 (outcome windows end before 2026-07-01). HO origins 2026-07-01 .. 2026-11-28 (21 origins). IP-1 later read on origins 2027-01 .. 06 (the only label-clean origins: the labels date from 2026-11-08).
- **Family (ledger):** DESKAUD -> FORECAST.
- **Cost break-even:** n/a (live risk limit).
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'desk-number audit' 0.30 -> **0.200**. V 2, F 0.85, L 1 -> EIV **0.360**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** IS about 60 labelled coins x 280 origins: month-clustered SE of Delta about 0.012, so MDE about 0.03 above the 0.05 bar. HO 21 origins x about 150 coins (DCX): SE about 0.02, power about 0.5 at Delta 0.10. Judged power to pass the strict rule if true: 0.45.
- **Look-ahead risks:** The labels are a 2026-11-08 CoinGecko snapshot applied to all history (hindsight in the label, disclosed); betas from trailing hours only; outcome hours strictly after the origin; survivor list.
- **Novelty (closest ids):** H-AUD-CORR (btc_beta label; a Forbes-Rigobon artefact), H-WS05-17 (joint tail under the live limits), CORR (average correlation forecasts). IDEATION-4 A47 left sectors as 'definitional'. GATEAUD's 'BTC filed as meme' read the base map only (D-SECT-1).
- **Decision it changes:** Keep sector clusters in the live same-bet rule (and refresh the file), or drop them and keep btc_beta only. They bind max_same_direction 2 and the hedge refusal.
- **What a null teaches:** The file's sector labels mark no common risk beyond BTC beta; the sector clause costs entries for nothing.

#### AUD-FLD (secondary; rank 4; raw A01; kind: audit): The BTC field card's printed touch probabilities (+-1/2/3 % at 1h / 4h / 24h) are miscalibrated in the large by 0.03 or more

- **H0 / H1:** For each horizon h, bias_h = mean over origins and the six levels of (touched - p_touch) lies inside [-0.03, +0.03] / The 90 % CI of bias_h lies entirely outside [-0.03, +0.03] at one or more horizons after Holm over the three, with the same sign in both segments. Contradicts iff every horizon's 90 % CI lies inside the band in both segments.
- **Target:** touched = 1 if BTC's 1m high (low) over (as_of, as_of + h] reaches close x (1 + m) (close x (1 - m)), m in {1, 2, 3} %: the card's own simple-percent levels (field/cards.py:45-46).
- **Conditioner / event:** none (calibration in the large; per-level cells and a 10-bin reliability table are descriptive).
- **Exact live comparator (file:line; reproduced in the premise step before registering):** src/ai_trader/desk/geometry.py:20 and :257-279 (field_card: newest live_nn line <= as_of; p_touch; touch_prices = close x (1 + x %)); src/ai_trader/desk/snapshot.py:266-268 (prints 'touch 1h +-1 %, 4h +-1 / +-2 %'); src/ai_trader/field/cards.py:39-63 (card(): Kou-Hawkes field, 4,000 paths, levels ln(1 + m)); src/ai_trader/live/nn.py:483 (p_touch written into each line).
- **Horizon / universe:** 1h, 4h, 24h / BTCUSDT.
- **Data path:** data/journal/live_nn/*.jsonl (1,065 field lines 2026-11-13 20:03 .. 12-29 07:03, pilot); field.cards.card replayed with the frozen field on point-in-time BTC state frames every 4h; truth from data/research/relx/binance_klines_1m/BTCUSDT (to 2026-12-19) and lake flow_1m BTCUSDT (from 2026-11-07).
- **Test and inference:** bias_h pooled over the six levels, Newey-West HAC with lag = horizon / 4h origins; Holm over horizons. Secondary (descriptive): Brier against the analytic-t touch at the house sigma (research/fpt/analytic.py:33 p_touch_t).
- **Segments or internal split:** IS replay 2024-01-01 .. 2026-06-30 (4h origins; this is the field's own fit period, disclosed). HO replay 2026-07-01 .. 2026-12-28; the printed lines inside it (11-13 ..) must equal the replay to 1e-6 in the premise step. IP-1 later read on printed lines 2027-01-01 .. 03-31.
- **Family (ledger):** DESKAUD -> FORECAST.
- **Cost break-even:** n/a (a printed desk number).
- **Prior (charter v3):** analyst 0.50 / 3 = 0.167, cap 'desk-number audit' 0.30 -> **0.167**. V 2, F 0.85, L 2 -> EIV **0.324**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** HO about 1,070 4h origins; per-level sd of (y - p) about 0.4; pooled SE about 0.012 (1h), 0.02 (4h), 0.035 (24h, about 180 independent days), so the CI clears the band at |bias| >= 0.05 / 0.065 / 0.09. IS about 5,400 origins: SE 0.006 / 0.009 / 0.016. Judged power to pass the strict rule if true: 0.60.
- **Look-ahead risks:** The field fit must predate 2026-07-01 (read its fit stamp in the premise step); state frames point in time; truth strictly after as_of; overlapping 24h windows handled by HAC.
- **Novelty (closest ids):** H-FLD1 (density log score, supports), H-FLD2/3, H-WS05-6 (field P(jump) worse than a constant). IDEATION-4 filed the touch probabilities as a DUP of H-FPT-21, but H-FPT-21 scores GLM-L against the analytic t mixture, not the field card. No audit of the printed touch probabilities exists.
- **Decision it changes:** Keep printing the field's touch probabilities in geometry.md, the snapshot and livedash; print them with a measured bias label; or replace them with the analytic-t touch (FPT ANALYTIC-T).
- **What a null teaches:** The field's path probabilities are calibrated at desk levels; its jump overlay does not distort them.

#### AUD-TIERFLAP (secondary; rank 9; raw A08; kind: audit): The live tier rule's single spread reading misclassifies mid and illiquid candidates: in 10 % or more of decision rows, the tier from the spread at the decision minute differs from the tier from the trailing 15-minute median spread

- **H0 / H1:** Flip share <= 0.10 / Flip share > 0.10 with a one-sided 95 % lower bound above 0.05, in both parts.
- **Target:** Tier by the live rule (rank <= 10 / 50 / any, turnover >= 100M / 20M / 3M, spread <= 3 / 10 / 30 bp) from (a) the decision minute's spread vs (b) the median over the 15 minutes before it; rank and turnover from the previous day (COSTAUD's proxy, 97.7 % agreement). Secondary: share of flips into 'no tier' (refused).
- **Conditioner / event:** none.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** crates/at-risk/src/live.rs:240-241 (tier_for: the first tier whose rank, turnover AND spread conditions hold); crates/atx/src/live.rs:1038-1044 (ranks(): turnover rank plus the ticker's bid1 / ask1 at the decision); config/risk.yaml:80-83 (tiers: max_spread 3 / 10 / 30 bp; caps 200 / 100 / 50 USD; stop_slip 10 / 25 / 60 bp).
- **Horizon / universe:** decision instant (15-minute grid) / collected linear crypto perps tiered the previous day (COSTAUD: about 64 mid, 135 illiquid).
- **Data path:** lake flow_1m (spread_bps per minute, 1.1 GB, 2026-11-07 ..); research/desk/*/*/tape.json REST books (765 snapshots) for a premise check of minute vs instantaneous spreads.
- **Test and inference:** Share with symbol x day two-way clustered SE, one-sided.
- **Segments or internal split:** Clean holdout only, internal split: Part A November, Part B December (COSTAUD's split).
- **Family (ledger):** DESKAUD -> FORECAST.
- **Cost break-even:** n/a (tier sets the notional cap and the stop budget).
- **Prior (charter v3):** analyst 0.45 / 3 = 0.150, cap 'desk-number audit' 0.30 -> **0.150**. V 2, F 0.8, L 1 -> EIV **0.260**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** About 100k mid / illiquid decision rows per part; symbol-day clustered SE about 0.01, so MDE about 0.03 above 0.10. The minute series smooths 3 s draws, so the measured share is a lower bound (stated). Judged power to pass the strict rule if true: 0.85.
- **Look-ahead risks:** Trailing 15 minutes only; rank and turnover from the previous UTC day.
- **Novelty (closest ids):** COSTAUD's premise checked the rank / turnover part (97.7 %), not the spread condition's stability; LIQPIT (spread level and hour-of-week as the cost model); SCALE (depth). New.
- **Decision it changes:** Feed tier_for a 15-minute median spread (or add hysteresis) instead of one touch reading. It sets the notional cap, the stop budget and refusals of every live trade (hard limits: the user's call).
- **What a null teaches:** Spread readings are stable at the tier thresholds; the instantaneous rule is fine.

#### AUD-DECAY (secondary; rank 17; raw A09; kind: audit (post hoc origin)): The decay-adjusted 24 h funding cost DESKFIX added to xs.json (decay_24h_pct: AR(1) 0.85 per 8 h toward the 90-day mean) still overstates the payer's realised 24 h funding at decile extremes: median ln(realised / decay_24h) < ln 0.8

- **H0 / H1:** Median ln(realised / decay_24h) >= ln 0.8 / Median < ln 0.8, one-sided, in both segments. Contradicts iff the 90 % CI lies inside [ln 0.8, ln 1.25] in both segments (calibrated).
- **Target:** Signed funding paid by the payer over the next 24 h at origins where the last print sits in its trailing-90-day top or bottom decile (READAUD origin rules; interval switches within +-7 d excluded), against decay_cost computed with the live function.
- **Conditioner / event:** decile extreme of the last print.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** src/ai_trader/desk/xs.py:43 (FUNDING_PHI_8H 0.85), :193 (decay_cost), :201-231 (funding_stats: decay_24h_pct, ann_pct_decay_24h), docstring :15-22.
- **Horizon / universe:** 24 h / Binance USDT-M perps (new venue for the formula); Bybit printed tokens for the later read.
- **Data path:** data/research/relx/binance_funding (180 perps, 722,967 prints with interval_h, 2021-01 .. 2026-11-30); research/desk/*/*/xs.json from 2026-12-29 for Part C.
- **Test and inference:** Median ln ratio with a week-clustered bootstrap (2,000), one-sided; per-decile (top / bottom) descriptive.
- **Segments or internal split:** IS 2021-04 .. 2026-06-30 and HO 2026-07-01 .. 2026-11-29 on Binance; IP-1 later read: Bybit printed decay_24h_pct, origins 2027-01-01 .. 02-28.
- **Family (ledger):** DESKAUD -> FORECAST.
- **Cost break-even:** n/a (printed holding-cost line).
- **Prior (charter v3):** analyst 0.55 / 3 = 0.183; cap 'desk-number audit' 0.30, but the bias was first seen descriptively (READAUD), so it is shaded to **0.100** (between the audit cap and the 0.03 post hoc cap). V 2, F 0.85, L 1 -> EIV **0.190**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** Binance IS about 50k extreme origins, week-clustered SE of the median about 0.03, MDE about 0.08 beyond ln 0.8; HO about 5 months, SE about 0.06. Judged power to pass the strict rule if true: 0.60.
- **Look-ahead risks:** Deciles and the mean from prints known at the origin (calc_ts); realised from later settlements only.
- **Novelty (closest ids):** H-AUD-FREAD / -24H (the last-print run-rate overstates; supports); READAUD's descriptive decay column (0.64 IS / 0.50 HO on Bybit, seen: hence the shaded prior); DESKFIX (12ced86) made the number live. No test of the printed decay cost.
- **Decision it changes:** Keep decay_24h_pct as the desk's holding-cost line, or change it (per-decile multiplier, faster bottom-decile decay, or per-coin phi from TRT-FPHI).
- **What a null teaches:** The decay-adjusted cost is fair on another venue; READAUD's 0.64 / 0.50 was a Bybit sample property.

### 6.4 RISKTRT

Candidates: 4; summed EIV 0.75; prior sum 0.52; programme EIV 0.51 (0.59 uncapped); primary **TRT-JMP2**.

Per-coin versions of numbers the risk side pools: D3's BTC proxy for non-pool coins (re-specified from the blocked H-TRT-JMP onto years of Binance klines), the funding decay rate in the new cost line, the stop trigger, and the funding guard. Today own-parameter traits went 1 for 3 (TAILX-1 supports, TAILX-4 and TRT-WKND contradict), so TRT-FPHI is shaded and the others carry modest V.

#### TRT-JMP2 (PRIMARY; rank 10; raw T06; kind: trait): Re-specified H-TRT-JMP on Binance 1m klines: a non-pool coin's 5m jump rate relative to BTC is a persistent trait (Spearman year to year >= 0.5), and the top tercile jumps at 1.5x BTC's rate or more the next year

- **H0 / H1:** Spearman < 0.5, or the top tercile's next-year ratio <= 1.5 / Spearman >= 0.5 with a bootstrap 10th percentile above 0.3, and the top tercile's next-period jump-rate ratio to BTC has a lower bound above 1.5.
- **Target:** Lee-Mykland 5m jumps per valid 5m bin, relative to BTC's rate in the same bins.
- **Conditioner / event:** the coin's previous-period ratio.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** src/ai_trader/live/gates.py:85-88 (POOL of 23; PROXY = BTCUSDT: every other symbol gets BTC's self-excitation and release terms).
- **Horizon / universe:** next period / non-pool Binance USDT-M perps with full coverage in both periods (about 120 of 157).
- **Data path:** data/research/relx/binance_klines_1m (one shared pass with REP-D3SE-BN).
- **Test and inference:** Spearman with a coin bootstrap; tercile ratio with a day-clustered bootstrap.
- **Segments or internal split:** IS: ratio from 2024 predicts 2025-01 .. 2026-06; HO: ratio from 2025-07 .. 2026-06 predicts 2026-07 .. 2026-12-19.
- **Family (ledger):** TRAIT -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'persistent per-asset trait' 0.15 -> **0.150**. V 2, F 0.8, L 1 -> EIV **0.260**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** About 120 coins: Spearman SE about 0.07; HO thinner (5.5 months of jumps). Judged power to pass the strict rule if true: 0.70.
- **Look-ahead risks:** Ratios from past periods only; survivor list (disclosed); flat filler bars in Binance files dropped in the premise step (REPL lesson).
- **Novelty (closest ids):** H-TRT-JMP (inconclusive: 1 eligible coin on 10 days of flow); GATEAUD said a re-specified test would be a new id.
- **Decision it changes:** Widen the D3 pool or scale the proxy state per coin for live entries on non-pool symbols.
- **What a null teaches:** Non-pool coins do not jump persistently more than BTC; the BTC proxy is adequate.

#### TRT-FPHI (secondary; rank 11; raw T07; kind: trait): A coin's own funding decay rate is a persistent trait: phi per 8 h estimated on its earlier extreme episodes (shrunk to the pooled 0.85) forecasts its later realised 24 h funding at decile extremes better than the pooled 0.85

- **H0 / H1:** Median abs log error with the per-coin phi >= with the pooled phi / The per-coin error ratio < 0.9 with a one-sided 95 % upper bound below 1, in both segments.
- **Target:** Realised payer funding over 24 h at decile extremes (READAUD origins) vs decay_cost with phi_coin or 0.85.
- **Conditioner / event:** phi_coin = shrunk own estimate, weight n / (n + 20) episodes, fixed a priori.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** src/ai_trader/desk/xs.py:43 (FUNDING_PHI_8H = 0.85 for every coin), :193 (decay_cost).
- **Horizon / universe:** 24 h / Bybit perps with >= 20 extreme episodes in the estimation window.
- **Data path:** lake funding (23 coins from 2020); altwk Bybit funding (from 2024-12, to 12-18).
- **Test and inference:** Paired log-error ratio, coin-clustered bootstrap.
- **Segments or internal split:** IS: phi from 2021-2023 scored on 2024-01 .. 2026-06 (lake coins); HO: phi from 2024-12 .. 2026-06 scored on 2026-07-01 .. 12-11 (altwk coins).
- **Family (ledger):** TRAIT -> FORECAST.
- **Cost break-even:** n/a (printed cost line).
- **Prior (charter v3):** analyst 0.35 / 3 = 0.117, cap 'persistent per-asset trait' 0.15 -> **0.117**. V 2, F 0.85, L 2 -> EIV **0.239**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** IS 23 coins (thin); HO about 200 altwk coins: ratio SE about 0.03. Judged power to pass the strict rule if true: 0.50.
- **Look-ahead risks:** Estimation and scoring windows disjoint; deciles from known prints.
- **Novelty (closest ids):** AUD-DECAY (pooled phi, this round); FUNDR (pooled half-life about 34 h); TAILX-4 and TRT-WKND contradicted own-parameter traits, so the prior is shaded.
- **Decision it changes:** A per-coin phi in xs.json's decay_24h_pct and any desk cost line.
- **What a null teaches:** Funding decay is a pooled property; keep 0.85.

#### TRT-MARKGAP (secondary; rank 19; raw T08; kind: trait): A coin's mark-vs-last trigger disagreement share is a persistent trait (Spearman Oct-Nov vs Dec >= 0.5)

- **H0 / H1:** Spearman < 0.5, or its 10th percentile <= 0.3 / Spearman >= 0.5 with a bootstrap 10th percentile above 0.3.
- **Target:** Per-coin share of desk-distance stop crossings whose trigger hour differs between mark and last (READAUD units).
- **Conditioner / event:** none.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** config/risk.yaml:101 (one stop_trigger_by for every symbol).
- **Horizon / universe:** one month / perps with mark and last 1h bars and >= 100 crossings per part.
- **Data path:** lake bars 1h last and mark (shared pass with MEC-WICK).
- **Test and inference:** Spearman with a coin bootstrap.
- **Segments or internal split:** Clean holdout only: Part A Oct-Nov (sparse October mark bars), Part B Dec.
- **Family (ledger):** TRAIT -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (charter v3):** analyst 0.50 / 3 = 0.167, cap 'persistent per-asset trait' 0.15 -> **0.150**. V 1, F 0.85, L 1 -> EIV **0.147**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** About 60-90 coins: Spearman SE about 0.1. Judged power to pass the strict rule if true: 0.50.
- **Look-ahead risks:** Disjoint months.
- **Novelty (closest ids):** H-MEC-MARK (pooled share; TradFi 13.7 % vs crypto 6-7 %, descriptive).
- **Decision it changes:** A per-coin (or per-class) stop trigger: LastPrice where mark and last rarely differ, MarkPrice elsewhere. A user decision.
- **What a null teaches:** Disagreement is market-wide noise; one trigger for all.

#### TRT-FGUARD (secondary; rank 20; raw T09; kind: trait): Funding-guard sensitivity per coin: the share of negative-last-print hours followed by negative net funding over the next 72 h (the guard's premise holds) is a persistent coin trait (Spearman between halves >= 0.5)

- **H0 / H1:** Spearman < 0.5, or its 10th percentile <= 0.3 / Spearman >= 0.5 with a bootstrap 10th percentile above 0.3, in both segments.
- **Target:** Per-coin share of hours with last print < 0 whose next-72 h settled funding sums below 0.
- **Conditioner / event:** none.
- **Exact live comparator (file:line; reproduced in the premise step before registering):** H-DESK-FG1 guard (desk skips non-blocked crypto shorts when the tape says 'funding negative', i.e. the sign of the last print; registry family DESK-FG).
- **Horizon / universe:** 72 h / Bybit perps with >= 100 negative-print hours per window.
- **Data path:** lake funding (23 coins from 2020); altwk Bybit funding (2024-12 ..).
- **Test and inference:** Spearman with a coin bootstrap.
- **Segments or internal split:** IS: 2021-2022 vs 2023-2026H1 (lake coins); HO: 2024-12 .. 2026-06 vs 2026-07 .. 12-11 (altwk coins).
- **Family (ledger):** TRAIT -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (charter v3):** analyst 0.30 / 3 = 0.100, cap 'persistent per-asset trait' 0.15 -> **0.100**. V 1, F 0.85, L 1 -> EIV **0.105**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** HO about 200 coins: Spearman SE about 0.07; IS 23 coins: SE about 0.2. Judged power to pass the strict rule if true: 0.50.
- **Look-ahead risks:** Disjoint windows.
- **Novelty (closest ids):** H-DESK-FG1 (the guard, forward, pooled); FUNDR (regime persistence pooled); READAUD (payers received net funding in 34-36 % of extreme origins).
- **Decision it changes:** Apply the funding guard per coin (only where negative prints persist) instead of on every coin.
- **What a null teaches:** Sign persistence is a market-wide property; one guard for all coins.

## 7. Exact consistency checks (D-ids; no prior, no trial count)

Each is deterministic. 'Evidence in hand' is what code reading and the pilot already show. **Likely bug** means the evidence already shows a mismatch that the check only has to confirm and size.

| id | what is checked (file:line) | evidence in hand | decision | likely bug? |
|---|---|---|---|---|
| **D-CH-1** | desk/challenge.py:549-551 calls `funding_history(s, 200)` for every card. :291-297: interval_h = median spacing (it mixes intervals after a switch); ann_pct = last-print run-rate; mean_ann_pct_72h is annualised at the median interval. The calibration (--calibrate) uses 90-day lake windows (:1448, :1557). P_funding is a CORE key (:83, :157-160) | All 1,334 recorded cards have window_days < 80 (median 66.3, min 33.2). DESKFIX (12ced86) fixed desk/snapshot.py only | Route the card through desk.funding_cache (the 91-day pager) and the calendar run-rate. Count P_funding flips and CORE verdict changes on the 1,334 cards. Note it in H-CH3D-1's forward read (its live inputs differ from its calibration) | **yes** |
| **D-PKT-1** | agent/decision.py:718: "one trend position in the book at a time (risk.yaml max_positions_per_cluster)" vs config/risk.yaml:7 (3, user 2026-12-27) and HARNESS v5 (decision.py:58: family cap 3, risk split by 3) | 14 / 14 packets since 12-27 carry the sentence | Fix the text. It is a packet change, so bump PACKET_VERSION and log it (principle 8). Note the 14 sessions in the H-AI1 / H-AI2 record | **yes** |
| **D-SECT-1** | GATEAUD premise and PIPELINE queue item 5: "config/sectors.yaml files BTCUSDT under meme; 11 meme coins are the same bet as BTC". The live engine: crates/atx/src/live.rs:976-990 inserts `sectors`, then `overrides` (BTCUSDT: btc). GATEAUD's reader: research/gateaud/corr.py:168-173 reads `sectors` only | Effective live map BTC -> btc (pilot). The live risk journal shows `sector:btc` x9 and override-only labels (`sector:payments` x4, `sector:defi` x1) | Withdraw queue item 5(a), or reword it as "the desk's printed sector and GATEAUD's reader ignore overrides". No config change is needed for the live rule. Exact confirmation: clusters_of on a journaled BTC intent | **no: a false alarm in an audit** |
| **D-SECT-2** | desk/xs.py:119-124 `load_sectors` reads `sectors` only; :108-116 `sector_of` uses the v3 sector, else that map | Printed sector differs from the live engine's on 3,596 / 33,720 crypto token rows (10.7 %), 18 symbols | Apply overrides as research/xs_network_study.py:101-106 does. A desk code fix | **yes (label)** |
| D-SECT-3 | Coverage of config/sectors.yaml (updated 2026-11-08) | 92 of the crypto symbols the desk printed are absent, so the live rule gives them no sector cluster (only btc_beta) | Refresh the file (a config change: the desk's / user's call), or accept btc_beta-only for new tokens | coverage gap |
| D-SECT-4 | agent/session.py:45-46 CLUSTER (BTC / ETH 'majors', LINK 'defi', ...) written as `symbol_cluster` (decision.py:567); the paper family cap uses the sleeve family (at-risk intent.rs:413, :505) | A third sector map; LINK differs from the live 'oracle' | Retire it or align it with the live map | label only |
| **D-FEE-2** | Paper / replay: crates/atx/src/exec_intents.rs:383 (non-empty symbol_type -> tradfi). Live: crates/atx/src/live.rs:1085-1086 ('' or innovation -> crypto) | 106 innovation perps in the newest instruments snapshot would be costed at maker 0 / taker 2.75 bp instead of 2.0 / 5.5 in paper or replay | Count paper / replay fills on innovation symbols; align the mapping (a tool-version change) | **yes (latent)** |
| **D-PB-1** | crates/at-exec/src/paper.rs has no funding term | grep: no 'fund' in at-exec. H-WS10-4 measured about 0.037 R per trend trade | Sum lake funding over each closed paper trade's hold; label paper R 'ex funding' or add accrual (a tool-version change). The H-WS16-15 kill monitor and H-AI1 / 2 read paper R | **yes (omission)** |
| D-FEE-1 | Realised fee per fill (data/journal_mainnet) vs config/fees.yaml per class, including FX (carried from IDEATION-4 section 7; not yet run) | none yet | A mismatch is a config fix | unknown |
| D-PKT-2 | config/settings.yaml:87-88 (sessions 00:05 / 08:05 / 16:05) vs agent/decision.py:64 (six slots); settings.yaml:141 prompt_version v0.1 logged in every session (decision.py:149-153) while packet compact-3 and harness v5 changed | Code reading | Bump prompt_version with packet or harness changes, or document that it is frozen. The track-record split relies on packet_version and harness | label |
| D-PKT-3 | Sessions whose candidates' signal_close is not the 4h close at the session's slot (updater: settings.yaml:236-237, poll 20 s, grace 5 s) | 192 sessions have slot, signal_close | Count. Any stale case means the LLM decided on a 4h-old signal | unknown |
| D-PKT-4 | Candidate sigma_per_bar and the packet's 'risk sigma/4h' (agent/session.py:295-303) vs sigma_shadow's robust_bc 4h for the same symbol and bar (risk/sigma_shadow.py log): two code paths for the stop sigma | 18,559 shadow lines; candidates carry sigma_per_bar | Exact equality (1e-9). A mismatch means paper stops use a sigma nobody logs | unknown |
| D-PKT-5 | decision.py:310 'WS16: fragile edge, IC ~0.03' and 'entry abs(s) >= 0.30' vs WS16 (zoo_ew IC +0.028) and trend_sleeves.py:69 (THETA 0.30) | Reading: both match | None (pass expected) | no |
| D-PNR-1 | agent/trend_sleeves.py:78 PRIOR_NET_R 0.10 is sent as spec A's net_er_r; live min_net_expected_r 0.10 inclusive (risk.yaml:13, :70) | Spec A clears the live gate only at equality | Replay a live-mode decide on a spec A intent (pass / fail) and document. Any downward revision of the prior blocks every live spec A entry | fragility |
| D-INST-1 | crates/atx/src/exec_intents.rs:372-387 reads the lake instruments snapshot at 'now' for paper rounding | MICRO: tick changes happen inside snapshot gaps | Count tick_size / qty_step / min_notional changes between consecutive snapshots on universe L, and mismatches against REST rules recorded by atx live | low |
| D-D3-1 | Share of live pool minutes where jump.elevated is set by the fail-safe (live/gates.py:91 FLOW_STALE_MS 20 min; docstring :41-44) rather than by the model, from gates.replay (:653) on the gate cache | GATEAUD: 19.6 % of post-fit bins invalid (flow gaps) | Sizes the fail-safe's cost after laptop wake-ups (entries need >= 2 sigma stops) | unknown |
| D-CAL-1 | data/research/news/events/events.parquet (live/gates.py:59): CPI / NFP at 08:30 ET, FOMC at 14:00 ET with DST-correct UTC; schedule_known_ts < scheduled_ts; coverage to 2027-12; for 2026-H2 releases, a BTC 1m volume spike at the scheduled minute (Binance klines) to catch shifted releases | Counts present (cpi 18, nfp 18, fomc 12 from 2026-07) | A wrong time is a calendar fix for D2 and the packet's band flags | unknown |
| D-CAL-2 | research/calendar.py:10, :29 (TradFi weekend = Fri 17:00 ET .. Sun 18:00 ET; holidays not modelled) | Documented simplification; e.g. NYSE is closed on Friday 2026-12-25 | Count NYSE full-day closures in 2025-2026 that R-PX-9(a) does not block; decide whether to extend R-PX-9 and the TradFi off-hours stop budget (COSTAUD: TSLA 133 bp pre-market) to holidays | documented gap |
| D-CAL-3 | desk/challenge.py recurring catalysts (EIA, API, Baker Hughes, opex, Deribit, CME, NYSE) vs the published schedules for 2026-12 .. 2027-01, including holiday shifts | none yet | A calendar fix in the card | unknown |
| D-LIVE-1 | research/ledger/forward_reads.yaml live reads whose `feed` is none or a loop absent from loops.yaml | H-GX-1..6 / 11: feed none, recorder stopped 2026-12-18; H-LIVE1 / 2, H-CONF1 logs stopped 2026-12-04 | Add the recorders' outputs to loops.yaml so liveness (ops/liveness.py:21-24) can flag them, or mark the reads data-failed | **coverage gap** |
| D-LIVE-2 | The RED rule 'output older than 2 x cadence + lag' backdated on the outages since 12-04 (fpt_fwd, biases, SRZ overruns, GX recorder, live_claude logs) | LIVENESS: backdated, it would have caught fpt_fwd and biases within 2 h | Detection lag per episode (descriptive) | no |
| D-UNI-1 | Universe L copies: config/settings.yaml:117-118, :249-250; live/gates.py:85-87; agent/trend_sleeves.py:80-81 | Reading: the four look identical | Exact set and order equality (pass expected) | no |
| D-PEG-1 | agent/trend_sleeves.py:85 PEG_ALERT_RATE 0.70 over at least 20 checks (:545) vs COSTAUD's measured 15-min fill rates | TRX (in universe L) fills 0.72 (Nov) / 0.71 (Dec); with 20 checks the alert fires roughly 40 % of the time by construction | Compute per L coin; set a per-coin alert floor or the per-coin peg window (H-TRT-PEG, TRT-PEGWIN) | design flaw |
| D-KILL-1 | agent/trend_sleeves.py:82 (KILL_MEAN_N 100, KILL_MEAN_R -0.30) | WS16 per-trade sd about 4 R | P(kill given a true +0.10 R) and P(no kill given a true -0.10 R) (descriptive) | no |
| D-SIG-2 | Sigma-shadow lines with robust_bc null (stale updater) or late (> 15 min; risk/sigma_shadow.py:38), by day and symbol | 18,559 lines, 11-27 .. 12-29 | How often the live stop sigma's input was stale | unknown |
| D-FLD-1 | desk/geometry.py:257-279 prints touch prices relative to the live_nn line's close (up to about 60 min old) | 1,065 lines | Count snapshots where the line is older than 70 min or abs(ln(price / line close)) > 0.5 %. Fix: print the line's as_of and re-anchor | unknown |

Premise steps (per programme, before registration): **D-DA2-0** (DESKAUD-2: the field replay equals the 1,065 printed lines; sector maps per D-SECT-1; the tier rule from flow_1m vs the REST touches in tape.json; decay_cost reproduced on 3 recorded tokens). **D-REP2-0** (REPL-2: GATEAUD's 18 journaled D3 states reproduced on the gate cache, then on Binance klines over the overlap 11-07 .. 12-19; READAUD's FREAD, LQ4F, MEC-MARK, RSF and BASIS numbers reproduced exactly; COSTAUD's peg means reproduced from the c3 cache). **D-TRT2-0** (COSTTRT and RISKTRT: COSTAUD's tier means reproduced from the per-decision files; eligibility counts per coin and part; READAUD's FREAD origins rebuilt for TRT-FPHI).

## 8. Launch order, with RAM

The machine has 31 GB. Free RAM was 5.1 GB while REPL and D-TCAL-2 were still running; both have since finished (43a876d), so about three light slots are open. Keep at least 1.2 GB free. **No candidate below reads the lake's flow_3s now.** REP-PEGF reads January flow_3s from its own daily extraction (the repl_as1f loop copies only the 20 Tier-A perps).

**1. DCHK-5 now (light slot, `--mb 600 --threads 1`).**
- The 26 D-checks of section 7, in this order: D-CH-1, D-PKT-1, D-SECT-1 / 2 / 3, D-FEE-2, D-PB-1, then the rest.
- They read configs, code, recorded JSON (xs, challenge, sessions), the sigma-shadow journal and the gate cache. Peak under 0.4 GB. Minutes.
- Several are fixes the desk can make today, each with its own version bump where a pinned tool changes (principle 8).

**2. REPL-2's Binance-kline pass in parallel (light, `--mb 900`). Primary REP-D3SE-BN, with TRT-JMP2.** One pass per symbol-year over data/research/relx/binance_klines_1m (3.0 GB on disk), peak about 0.7 GB. The premise step first reproduces GATEAUD's 18 journaled gate states on the gate cache and drops flat filler bars.

**3. COSTTRT in parallel (light, `--mb 900`). Primary TRT-TAKSLIP.**
- TRT-TAKSLIP, TRT-PEGCOST, TRT-TFSLIP and TRT-STOPSLIP read COSTAUD's per-decision files (143 MB). Peak about 0.5 GB.
- TRT-PEGWIN re-simulates on the c3 cache (3.9 GB on disk) in 12-symbol processes at about 1.1 GB each. Run it last, and only while free RAM is at least 3 GB.

**4. DESKAUD-2 in the next free light slot (`--mb 900`). Primary AUD-SECT; AUD-FLD next to it.**
- AUD-FLD: the field simulation is CPU-bound. Run it at 1 thread in symbol-free origin chunks (about 0.5-0.8 GB).
- AUD-SECT: lake 1h plus DCX 5m aggregated per symbol, about 0.6 GB.
- AUD-TIERFLAP: flow_1m (1.1 GB on disk) by day partition, about 0.5 GB.
- AUD-DECAY: Binance funding (4 MB), tiny. Share the pass with REP-FREAD-BN.

**5. The rest of REPL-2.**
- REP-FREAD-BN shares AUD-DECAY's funding pass. REP-LQ4F-X needs flow_1m plus liquidations (about 0.5 GB). MEC-WICK and TRT-MARKGAP share one pass over lake mark / last 1h bars (under 0.3 GB). REP-RSF-BN reads bn1h (about 0.5 GB).
- **Forward:** REP-PEGF reads after about 2027-01-21 and needs January flow_3s of the tiered perps extracted daily in the c3 format (about 1.5 GB of disk; heavy slot, about 1.1 GB per process). Schedule it away from repl_as1f's 10:40 UTC slot: never two flow_3s passes at once. REP-BASIS-F reads on or after 2027-02-01.

**6. The rest of RISKTRT.** TRT-JMP2 rides the kline pass (step 2). TRT-FPHI and TRT-FGUARD read lake and altwk funding (under 0.2 GB); TRT-MARKGAP shares MEC-WICK's pass.

## 9. Expected yield

| candidate | prior | judged power to pass the strict rule if true | product |
|---|---|---|---|
| AUD-SECT | 0.200 | 0.45 | 0.090 |
| REP-D3SE-BN | 0.200 | 0.75 | 0.150 |
| REP-PEGF | 0.200 | 0.95 | 0.190 |
| AUD-FLD | 0.167 | 0.60 | 0.100 |
| REP-LQ4F-X | 0.183 | 0.60 | 0.110 |
| TRT-TAKSLIP | 0.150 | 0.85 | 0.128 |
| TRT-PEGCOST | 0.150 | 0.85 | 0.128 |
| TRT-TFSLIP | 0.150 | 0.60 | 0.090 |
| AUD-TIERFLAP | 0.150 | 0.85 | 0.128 |
| TRT-JMP2 | 0.150 | 0.70 | 0.105 |
| TRT-FPHI | 0.117 | 0.50 | 0.059 |
| TRT-STOPSLIP | 0.117 | 0.50 | 0.059 |
| MEC-WICK | 0.100 | 0.85 | 0.085 |
| REP-BASIS-F | 0.200 | 0.90 | 0.180 |
| REP-FREAD-BN | 0.200 | 0.90 | 0.180 |
| REP-RSF-BN | 0.200 | 0.90 | 0.180 |
| AUD-DECAY | 0.100 | 0.60 | 0.060 |
| TRT-PEGWIN | 0.117 | 0.60 | 0.070 |
| TRT-MARKGAP | 0.150 | 0.50 | 0.075 |
| TRT-FGUARD | 0.100 | 0.50 | 0.050 |
| **total** | **3.10** | | **2.21** |

- **Prior sum 3.10 over 20** (mean 0.155). By kind: audits 0.62 (4, AUD-DECAY shaded), replications 1.18 (6), traits 1.20 (9), mechanical 0.10 (1). **Power-weighted 2.2.**
- **Why the real number may be higher.** Today's audit blocks returned 12 supports from 20 claims, against about 3.5 expected. Most were near-mechanical. COSTTRT's three cost traits, REP-PEGF, REP-FREAD-BN, REP-RSF-BN and REP-BASIS-F are of the same kind. **Read it as 3-7 strict supports.**
- **Why that is not much knowledge.** A per-coin slippage that persists because spreads persist, or a run-rate that overstates on a second venue, confirms the mechanics. The value is that each unlocks a pending desk or user decision with a test behind it.
- **Where real uncertainty sits:**
  - AUD-SECT: crypto sector factors beyond BTC are weak in the literature.
  - AUD-FLD: the field's jump overlay scored worse than a constant for jumps.
  - REP-D3SE-BN: BTC's M4b applied to alts; no liquidation term.
  - MEC-WICK, TRT-FPHI, TRT-STOPSLIP, TRT-MARKGAP: own-parameter traits went 1 for 3 today.
- **Inconclusive is likely** for AUD-SECT's holdout (21 origins) and TRT-TFSLIP (37 symbols). IP-1 later reads cover the first.
- **No monetisation claim.** The payoff is correct cost tables, gates, stops, labels and per-coin parameters.

## 10. Data gaps (downloads are the user's decision)

| # | item | size / cost | unblocks | urgency |
|---|---|---|---|---|
| 1 | Bybit public trade dumps (ms tape) for the mid and illiquid perps, 2026-11-07 .. 12-28, streamed and reduced to stop-event fills (never raw into the lake) | about 30-50 GB streamed, under 100 MB kept; free | REP-STOPMS: H-AUD-SLIPT-S without the 3 s method's 2.8x inflation. It settles the mid-tier stop budget (25 -> 35 bp, the user's call). trades_raw holds one day | medium |
| 2 | Bybit 1m mark-price klines (carried: META3 gap 5, IDEATION-4 gap 1) | about 30 MB (25 coins) to 100-150 MB (92 perps); free | MEC-WICK and TRT-MARKGAP at minute resolution; the stop_trigger_by decision | medium |
| 3 | Binance funding refresh 2026-12-01 -> now (carried) | 1-2 MB; free | One more month of HO for REP-FREAD-BN and AUD-DECAY; REPL's later reads | low-medium |
| 4 | Binance 1m klines refresh 2026-12-20 -> now | about 40-60 MB a month for 180 perps (estimate); free | REP-D3SE-BN's premise overlap with the gate cache to 12-28; more HO | low |
| 5 | CoinGecko categories for the 92 unmapped desk symbols | under 1 MB; free (rate-limited) | D-SECT-3 and AUD-SECT coverage (a config refresh: the desk's / user's call) | low-medium |
| 6 | NYSE holiday calendar 2017-2027 | KB (or a pinned package) | D-CAL-2 | low |
| - | Not a download: January flow_3s of the tiered perps extracted daily in COSTAUD's c3 format, inside the 14-day retention (repl_as1f copies only the 20 Tier-A perps) | about 1.5 GB of disk, inside the 50 GB budget | REP-PEGF | watch |

## 11. Below the cut, and forward-only ideas worth registering later

- **REP-STOPMS** (DATA, gap 1): H-AUD-SLIPT-S on a millisecond tape for the mid and illiquid tiers. It has high decision value (a hard-limit budget). Prior about 0.20, V 3.
- **REP-LQ4F-F:** the printed liq_map on 2027 hours (all symbols). Register it with REP-LQ4F-X if that one passes.
- **REP-MARKF / REP-RSF-F:** forward re-reads with no decision beyond MEC-WICK and the threshold change.
- **AUD-D2F** (IDEATION-4 section 11) is still unregistered: D2 band coverage on the first 12 scheduled releases of 2027.
- **Spec A net E[R] prior (0.10) against realised R:** POW. WS16's per-trade sd is about 4 R. H-WS16-15 is the right forward monitor; D-PNR-1 records the fragility.
- **Players words, tape alert labels:** no clean truth. Wording decisions for the desk.

## 12. Registration notes for the desk

- **Charter v3 priors** as stated. AUD-DECAY's is shaded for its post hoc origin; TRT-FPHI's and TRT-STOPSLIP's are shaded for today's own-parameter record.
- **Premise first (PS-1, RB-1).** Commit D-DA2-0, D-REP2-0 and D-TRT2-0 before each registration commit. A failed reproduction voids the dependent candidate or re-specifies it under a new id. Run D-SECT-1 before AUD-SECT, because the test must use the effective live map.
- **IP-1 later reads with the block:** AUD-SECT (origins 2027-01 .. 06), AUD-FLD (printed lines 2027-01 .. 03), AUD-DECAY (Bybit printed numbers 2027-01 .. 02). REP-PEGF and REP-BASIS-F are forward reads. Add each to research/ledger/forward_reads.yaml with its loop or 'passive'.
- **TW-1:** only TRT-PEGWIN chooses (four a priori windows). Everything else is fixed a priori: TRT-FPHI's shrinkage (n / (n + 20)), the trait rule (H-TRT-PEG's), AUD-TIERFLAP's 15-minute median, AUD-FLD's +-0.03 band, MEC-WICK's 0.10 bar.
- **SC-1.** None is a trading claim: `tier3a_eligible: false`, `tier3a: false`.
- **Family labels:** DESKAUD and TRAIT are already in FORECAST (trials.yaml). Also used: jumps and lq2_validation (FORECAST), execution (TREND_OVERLAY). No regex change is needed.
- **Pinned code.** DESKCAL pins research.biases*, risk.sigma_shadow, research.regimes.label, scripts/meta_study.py and meta2/common.py. D-PKT-4 and D-SIG-2 import risk.sigma_shadow read-only. REPL pins its frozen functions (as1 by hash).
- **User-pinned and hard limits.** AUD-TIERFLAP (tiers), TRT-STOPSLIP (stop budgets), MEC-WICK and TRT-MARKGAP (stop trigger) and D-CAL-2 (TradFi stop budget) concern the user's hard numbers or live order parameters. Any change after the results is the user's call. No candidate changes a risk limit.
- **Config and desk code.** Agents never edit config/ or PIPELINE.md. The D-check fixes (challenge funding, packet text, desk sector map, paper fee map, paper funding) are desk code or tool changes, each with its version bump.
- **AC-1** for every registration and results commit.

## 13. Caveats

- **The caps are a charter choice.** Today's audit record (12 / 20 supports) suggests the audit and trait caps understate near-mechanical claims. But those claims were picked because they looked mechanical, so the record is not a calibration.
- **Clean-only claims** (AUD-TIERFLAP, REP-LQ4F-X, MEC-WICK, the cost traits) rest on one Nov-Dec regime, Christmas included. Their split is clean, but it is not an LLM-cutoff holdout.
- **Hindsight in labels.** AUD-SECT applies a 2026-11-08 sector snapshot to all history. Only its later read is label-clean.
- **Replications on Binance** test the formula or the model on a venue the desk does not trade. Their decision value is confidence and portability (the server package), not a live change.
- **D-check evidence** comes from code reading and counts. The 'likely bug' calls still need the exact check to confirm and size them. D-SECT-1 in particular corrects a finding of today's GATEAUD, so it should be confirmed on a journaled BTC intent before PIPELINE's queue item 5 is edited.

## Appendix A. Global EIV ranking of the 20 candidates

| rank | id | programme | kind | prior | V | F | L | EIV | (uncapped) | judged power | prior x power |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | AUD-SECT (primary) | DESKAUD-2 | audit | 0.200 | 2 | 0.85 | 1 | 0.360 | 0.360 | 0.45 | 0.090 |
| 2 | REP-D3SE-BN (primary) | REPL-2 | replication | 0.200 | 2 | 0.75 | 2 | 0.340 | 0.340 | 0.75 | 0.150 |
| 3 | REP-PEGF | REPL-2 | replication | 0.200 | 2 | 0.80 | 1 | 0.340 | 0.473 | 0.95 | 0.190 |
| 4 | AUD-FLD | DESKAUD-2 | audit | 0.167 | 2 | 0.85 | 2 | 0.324 | 0.324 | 0.60 | 0.100 |
| 5 | REP-LQ4F-X | REPL-2 | replication | 0.183 | 2 | 0.80 | 1 | 0.313 | 0.313 | 0.60 | 0.110 |
| 6 | TRT-TAKSLIP (primary) | COSTTRT | trait | 0.150 | 2 | 0.95 | 1 | 0.305 | 0.527 | 0.85 | 0.128 |
| 7 | TRT-PEGCOST | COSTTRT | trait | 0.150 | 2 | 0.95 | 1 | 0.305 | 0.495 | 0.85 | 0.128 |
| 8 | TRT-TFSLIP | COSTTRT | trait | 0.150 | 2 | 0.90 | 1 | 0.290 | 0.439 | 0.60 | 0.090 |
| 9 | AUD-TIERFLAP | DESKAUD-2 | audit | 0.150 | 2 | 0.80 | 1 | 0.260 | 0.260 | 0.85 | 0.128 |
| 10 | TRT-JMP2 (primary) | RISKTRT | trait | 0.150 | 2 | 0.80 | 1 | 0.260 | 0.340 | 0.70 | 0.105 |
| 11 | TRT-FPHI | RISKTRT | trait | 0.117 | 2 | 0.85 | 2 | 0.239 | 0.239 | 0.50 | 0.059 |
| 12 | TRT-STOPSLIP | COSTTRT | trait | 0.117 | 2 | 0.90 | 1 | 0.231 | 0.231 | 0.50 | 0.059 |
| 13 | MEC-WICK | REPL-2 | mechanical | 0.100 | 2 | 0.85 | 2 | 0.210 | 0.295 | 0.85 | 0.085 |
| 14 | REP-BASIS-F | REPL-2 | replication | 0.200 | 1 | 0.95 | 1 | 0.210 | 0.258 | 0.90 | 0.180 |
| 15 | REP-FREAD-BN | REPL-2 | replication | 0.200 | 1 | 0.90 | 1 | 0.200 | 0.260 | 0.90 | 0.180 |
| 16 | REP-RSF-BN | REPL-2 | replication | 0.200 | 1 | 0.90 | 1 | 0.200 | 0.245 | 0.90 | 0.180 |
| 17 | AUD-DECAY | DESKAUD-2 | audit (post hoc origin) | 0.100 | 2 | 0.85 | 1 | 0.190 | 0.331 | 0.60 | 0.060 |
| 18 | TRT-PEGWIN | COSTTRT | trait | 0.117 | 2 | 0.70 | 1 | 0.184 | 0.184 | 0.60 | 0.070 |
| 19 | TRT-MARKGAP | RISKTRT | trait | 0.150 | 1 | 0.85 | 1 | 0.147 | 0.162 | 0.50 | 0.075 |
| 20 | TRT-FGUARD | RISKTRT | trait | 0.100 | 1 | 0.85 | 1 | 0.105 | 0.105 | 0.50 | 0.050 |

## Appendix B. All 94 raw ideas and their screen

A = desk inputs and labels, R = replications of later survivors, T = per-coin traits.

| raw | idea | screen | note |
|---|---|---|---|
| A01 | Field card touch probabilities, calibration | KEEP | AUD-FLD |
| A02 | Field card staleness vs the snapshot price | D | D-FLD-1 |
| A03 | Sector labels as same-bet information | KEEP | AUD-SECT |
| A04 | GATEAUD's 'BTC filed as meme' | D | D-SECT-1 (likely a false alarm) |
| A05 | The desk's printed sector ignores overrides | D | D-SECT-2 |
| A06 | sectors.yaml coverage (92 unmapped) | D | D-SECT-3 |
| A07 | The session.py CLUSTER map | D | D-SECT-4 |
| A08 | Tier rule's single spread reading | KEEP | AUD-TIERFLAP |
| A09 | decay_24h_pct (DESKFIX) | KEEP | AUD-DECAY |
| A10 | Logged stop-sigma scale (AUD-NU's lead) | DUP | post hoc on AUD-NU's bars; DCAL-3's state means |
| A11 | Challenge card funding window (200 prints) | D | D-CH-1 |
| A12 | Challenge card run-rate and 72 h mean annualisation | D | merged into D-CH-1 |
| A13 | Challenge CORE S score calibration | DUP | H-CH3D-2 (contradicts HO) |
| A14 | Challenge continuation base rates | LOW | descriptive; few positions |
| A15 | Challenge OI_SUSPECT filter | LOW | no decision |
| A16 | Challenge zone touch / hold numbers | DUP | SRZ forward (H-SRZ-F1) |
| A17 | Packet 'one trend position' sentence | D | D-PKT-1 |
| A18 | Session schedule and prompt_version labels | D | D-PKT-2 |
| A19 | Packet signal-close staleness | D | D-PKT-3 |
| A20 | Packet sigma vs the sigma shadow | D | D-PKT-4 |
| A21 | Packet 'IC ~0.03' and THETA labels | D | D-PKT-5 (pass expected) |
| A22 | Spec A net E[R] prior vs realised R | POW | per-trade sd about 4 R |
| A23 | PRIOR_NET_R equals the live minimum | D | D-PNR-1 |
| A24 | Packet live-network ACI80 bands | DUP | H-DCAL-2 |
| A25 | Packet central sigma weekend m | DUP | H-VM6 / H-NN7 / H-DS4 (UNTESTED-3) |
| A26 | Paper fee class for innovation perps | D | D-FEE-2 |
| A27 | Realised fees vs fees.yaml | D | D-FEE-1 (carried) |
| A28 | Paper book omits funding | D | D-PB-1 |
| A29 | Lake instrument snapshot vs venue rules | D | D-INST-1 |
| A30 | Risk-limit (leverage) tiers | LOW | notionals of USD 50-400 |
| A31 | D3 fail-safe elevation share | D | D-D3-1 |
| A32 | D2 calendar times and coverage | D | D-CAL-1 |
| A33 | TradFi weekend window ignores holidays | D | D-CAL-2 |
| A34 | Challenge recurring catalyst calendar | D | D-CAL-3 |
| A35 | Liveness: reads without a monitored feed | D | D-LIVE-1 |
| A36 | Liveness RED-rule detection lag | D | D-LIVE-2 |
| A37 | Universe L copies | D | D-UNI-1 |
| A38 | Peg alert 0.70 vs measured fill rates | D | D-PEG-1 |
| A39 | Kill-monitor operating characteristic | D | D-KILL-1 |
| A40 | Sigma-shadow stale / late lines | D | D-SIG-2 |
| A41 | R-MAP-3..7 start-of-day cell | LOW | no R-MAP rule names the live sleeves |
| A42 | Tape alert labels | LOW | not read by the desk; intent has no truth |
| A43 | R-FLOW-2 cluster fire rate | DUP | MICRO D-MIC-0b |
| A44 | Players words | LOW | no truth (IDEATION-4 A22) |
| A45 | OI flag 10 % | LOW | no stated rate |
| A46 | Depth cap | LOW | never binds |
| A47 | Correlation cache 6 h | LOW | no decision |
| A48 | Stop-cap MAE floor alternative | LOW | a user decision, not a hypothesis |
| A49 | Funding-guard input (sign of the last print) | VAR | TRT-FGUARD |
| A50 | xs basket composition | LOW | no decision |
| A51 | SENT polarity in the challenge card | LOW | event kind (cap 0.03) |
| A52 | Release-hour band widening flag | FWD | IDEATION-4 AUD-D2F |
| A53 | R-PX-2 2-sigma fade rule | DUP | H-T1 |
| A54 | Field P(jump) | DUP | H-WS05-6 |
| A55 | live_nn ACI alpha floor | DUP | H-DCAL-2 |
| A56 | Printed levels 'break more than hold' (R-PX-4) | LOW | near-martingale (cap 0.03) |
| A57 | Paper stop fill model | LOW | liquid L coins; conservative |
| A58 | default_leverage 5 vs live 10 | LOW | margin only; documented |
| R01 | FREAD on Binance | KEEP | REP-FREAD-BN |
| R02 | D3 on Binance klines | KEEP | REP-D3SE-BN |
| R03 | D3 forward | DUP | H-AUD-D3-L |
| R04 | LQ4F on the untested printed symbols | KEEP | REP-LQ4F-X |
| R05 | LQ4F forward | FWD | section 11 |
| R06 | MEC-MARK: do last-only crossings revert? | KEEP | MEC-WICK |
| R07 | MEC-MARK at minute resolution | DATA | 1m mark klines (gap 2) |
| R08 | MEC-MARK forward | FWD | no decision beyond MEC-WICK |
| R09 | RSF on Binance | KEEP | REP-RSF-BN |
| R10 | RSF forward | FWD | low value |
| R11 | SLIPT-P forward | KEEP | REP-PEGF |
| R12 | SLIPT-P on Binance | DATA | no Binance book on disk |
| R13 | SLIPT-S on a millisecond tape | DATA | trades_raw holds one day (gap 1) |
| R14 | TRT-PEG forward | VAR | REP-PEGF secondary |
| R15 | TRT-BASIS forward | KEEP | REP-BASIS-F |
| R16 | TRT-BASIS on Binance | DATA | no Binance premium index on disk |
| R17 | FREAD-24H on Binance | VAR | REP-FREAD-BN arm |
| R18 | FREAD-PRED on Binance | DATA | no predicted-rate history |
| R19 | D3 calibration ('intensity x') on Binance | VAR | REP-D3SE-BN secondary |
| R20 | AS1, RV4, FIX-5, TAILX, FCAP | DUP | REPL |
| T01 | Per-coin taker slip | KEEP | TRT-TAKSLIP |
| T02 | Per-coin peg cost | KEEP | TRT-PEGCOST |
| T03 | TradFi per-symbol slip | KEEP | TRT-TFSLIP |
| T04 | Per-coin stop-slip tail | KEEP | TRT-STOPSLIP |
| T05 | Per-coin peg window | KEEP | TRT-PEGWIN |
| T06 | Per-coin jump intensity on Binance | KEEP | TRT-JMP2 |
| T07 | Per-coin funding decay phi | KEEP | TRT-FPHI |
| T08 | Per-coin mark-last gap | KEEP | TRT-MARKGAP |
| T09 | Per-coin funding-sign persistence (guard) | KEEP | TRT-FGUARD |
| T10 | Per-coin rs tail rate | LOW | attention flag only |
| T11 | Per-coin liq_map hit ratio | POW | few events per coin |
| T12 | Per-coin btc_beta stability | LOW | no decision |
| T13 | Per-coin peg markout | DUP | COSTAUD (rho 0.48 not shown); L2-MKH |
| T14 | Per-coin interval-switch propensity | LOW | FIX: no desk coin switched |
| T15 | Per-coin spread hour-of-week shape | EXH | cost model closed (LIQPIT) |
| T16 | Per-coin 4h tail / stop cap | EXH | TAILX |
