# IDEATION-6 2026-12-29f: execution path, forward-read health, survivor replications on new data, model-risk audits (charter v3)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). Section 7 lists 46 exact consistency checks (D-ids), and section 8 is a health table for the forward-read ledger. Both need no prior. Several items look like bugs or silent failures, and two have deadlines this week.

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - research/reports/meta3_2026-12-29.md (charter v3) and meta2_2026-12-27.md (exhausted list);
  - the five earlier ideation files research/ideation/2026-12-29{,b,c,d,e}_candidates.md and their CSVs (no candidate repeated);
  - research/PIPELINE.md at origin/main 79a9ea8 (re-checked at 5ad409e before committing: DESKAUD-2 had committed its premise step);
  - the 2026-12-29 reports of DCHK5, READAUD, COSTAUD, COSTTRT, REPL, REPL-2 and GATEAUD;
  - research/ledger/{forward_reads,loops,trials}.yaml;
  - research/hypotheses.yaml (keyword search for every idea; registry text of every later read).
- **Live code read:** crates/at-exec (paper.rs, bybit.rs), crates/at-risk (intent.rs, live.rs, fees.rs, stop_cap.rs, lib.rs), crates/atx (exec.rs, exec_intents.rs, exec_replay.rs, live.rs), scripts/decision_session.py, src/ai_trader/agent (decision, session, scorecard, live_scorecard, trend_sleeves, bookv1_sleeve), src/ai_trader/live (gates, nn, nn_v2), src/ai_trader/research (biases, regimes, ledger, deskcal, fwdreg, leads2, repl), src/ai_trader/risk (sigma_shadow, shadow_inputs), src/ai_trader/features/vol_models.py, src/ai_trader/ops/liveness.py, config/{settings,risk,fees,live_nn_v2}.yaml.
  - Two read-only code-reading sub-agents covered the execution chain and the live models. Their claims that carry a 'likely bug' label were spot-checked by hand: D-EXE-2, D-EXE-3, D-EXE-5, D-MR-3 and D-MR-6. The remaining file:line references come from reading only; each programme's premise step must reproduce them (PS-1).
- **One light pilot** under the governor (`--mb 900 --slots light --threads 1 --name ideation6`).
  - It returned counts, date ranges, file ages and hashes only. No outcome statistic of any candidate target was computed.
  - It covered: ledger statuses and overdue reads; `ai_trader.ops.liveness.check()`; per-day line counts of every loop output jsonl; the hash pins of every frozen forward read; and the date ranges of the retention-limited stores.
  - Cheap follow-ups outside the governor: `ls`, `du`, `wc` and `head` on small files (the last live_nn_v2 line's pins, forward_tests/status.json, the weekend-MM folders, xvenue fields).
- **Seen before writing (disclosed):** the pilot counts in sections 2 and 8; the paper book's 8 decisions and 9 fills (D-EXE-1's drift figures); the stream monitor's 15 closed trades (spec A 8 of 8 stops). That last one is why MRA-TZ-3F is forward-only with a shaded prior. Also READAUD's descriptive TradFi mark / last share, which is why the TradFi MEC-MARK replication was dropped as post hoc.
- Files: this report and `research/ideation/2026-12-29f_candidates_top20.csv` (round 5's columns).

## 0. Summary

- **Raw ideas screened: 108.** 20 are specified candidates (section 6). **46 are exact consistency checks** (section 7, from 49 raw ideas). The forward-read health table (section 8) covers every ledger entry at risk.

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| D | exact consistency check, reproduction or ledger fix (sections 7-8) | 49 |
| DUP | registered id, running programme, forward read, or an earlier round's candidate | 16 |
| POW | underpowered on the data we have | 6 |
| LOW | no decision would use the answer, or no clean truth | 6 |
| FWD | forward-only or conditional, below the cut (section 12) | 5 |
| DATA | needs data not on disk (section 11) | 3 |
| VAR | folded into a kept candidate as an arm | 3 |

- **Four programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-5). '(uncapped)' uses analyst / 3 without the v3 kind caps.

| # | programme | primary | prior | candidates | prior sum | power-weighted | programme EIV | (uncapped) |
|---|---|---|---|---|---|---|---|---|
| 1 | **MODELRISK** | MRA-SIG-2 | 0.200 | 6 | 0.85 | 0.54 | **0.88** | 0.94 |
| 2 | **COSTREP** | MEC-C1M | 0.100 | 7 | 0.98 | 0.70 | **0.86** | 1.24 |
| 3 | **D3X** | REP-D3PX-BN | 0.183 | 4 | 0.65 | 0.33 | **0.60** | 0.60 |
| 4 | **XVREP** | REP-FREAD-TF | 0.200 | 3 | 0.47 | 0.27 | **0.29** | 0.30 |

- **Execution-path checks that look like bugs** (section 7; the first three were confirmed by hand):
  1. **D-EXE-3. The live watchdog dies after its first time stop.** crates/atx/src/live.rs:2096 journals `time_stop`, but `time_stop` is not in EVENT_TYPES (crates/atx/src/exec.rs:149-164). The journal write errors, and the `?` ends the watchdog loop. The close is sent first, so that position closes, but later time stops are never fired.
  2. **D-EXE-2. The scorecard counts engine-rejected takes as AI trades.** src/ai_trader/agent/scorecard.py:183 marks a candidate 'ai' when its id is in submitted `ids`, not in `accepted`. 2 of the 8 AI ids ever submitted were rejected at the cluster cap and then retaken. So they count twice, at two entries. This feeds H-AI1 and H-AI2 and their 60-trade count.
  3. **D-EXE-5. Read-only `atx live status` re-journals closed trades.** It writes 'closed' events and exit fills on every call and never saves state (crates/atx/src/live.rs:860-923 vs :1175-1182). That gives 72,140 'closed' lines for 12 trades. It is the root cause of DCHK-5's fill.jsonl bloat. live_scorecard keeps the last line per trade, so H-LT1 is unaffected today.
  4. **D-EXE-1. Paper entries are sized on a price about an hour older than the fill.**
     - The entry is sized on the last completed 1h close at as_of; the fill is the next 1h open ± 1.3 bp.
     - The measured drift on the 6 paper entries is −51 to +68 bp. One BTC stop ended up 4.48σ from its fill, past the 4.0 cap.
     - H-STOP1's posterior measures stops from the fill, so it will see stops beyond the cap.
  5. **D-EXE-6/7/13. The scorecard's R is not the paper book's R.** It differs three ways:
     - no gap handling at stops;
     - a different R denominator (no cost);
     - different entry and exit times.

     The paired AI-vs-RULE test mostly cancels this, but absolute scorecard R is not comparable to PRIOR_NET_R or to the stream.
  6. **AUD-EXE-4 (a question for the user).** 8 of 11 closed live trades exited with Bybit exec type 'CreateByClosing'. atx never sent or journaled those closes, and no manual_action was logged. If they were app closes, the manual-action log rule was missed.
- **Model-risk checks that look like bugs:**
  - **D-MR-3. The bias ledger counts one hypothesis many times.**
    - src/ai_trader/research/biases.py:300-326 turns every result row into an item for every rule that cites the hypothesis.
    - H-STRESS0 has 46 per-unit rows, and all 46 reach each of the 14 rules that cite it. Those rules show n_eff 16-48 and P(claim) ≈ 1.
    - biases.v1 is pinned by H-DCAL-4, which starts 2027-01-01. **Decide before then:** fix it and re-pin, or read DCAL-4 on the known-inflated ledger.
  - **D-MR-6. The premise of NN audits so far was wrong.** The packet prints the v1 line (agent/decision.py:268-296, data/journal/live_nn). v2.1, which H-DCAL-2 audits, is a shadow the desk does not read.
  - **D-MR-1.** v2.1's 90 % band is wider than its 95 % band on 8 forecast bars.
  - **D-MR-2.** live_nn and live_nn_v2 hold duplicate lines from two processes (Dec 9-17).
- **Forward-read health (section 8). The silent failures:**
  1. **D-FWD-1. Seven registered later reads are missing from the ledger:** H-AUD-D3-L, -CAP-L, -CORR-L, -NU-L, -PTP-L, H-TRT-JMP-L and H-TRT-JMP2-L.
     - `ledger.validate()` passes because its detector keys on 'forward' in the title, and these say 'Later read'.
     - They are on no read calendar and in no false-success budget.
     - **H-AUD-D3-L must run between 2027-02-01 and 2027-03-31.** It reads data/live/gates_cache, which deletes files older than 90 days (gates.py:408-410).
  2. **D-FWD-3. The weekend-MM forward reads lost the 12-25 weekend.** These are nine reads, due 2027-02-01 / 02-08.
     - The WKMMQ L2 recorder's last file is 2026-12-20 22:30.
     - wkmmr, wkmmt and mmattr forward scoring stops at the 12-18 weekend.
     - Liveness cannot see this feed (D-LIVE-1).
     - **The next weekend starts Fri 2027-01-01 (a holiday weekend, which counts).** Re-arm before 20:00 ET that day, or a second weekend is lost.
  3. **D-FWD-4. H-MS5b has accrued 0 of 10 units in 48 days.** It needs book_100ms recordings that do not exist, yet the ledger says 'running'.
  4. **D-FWD-5. H-AI1 / H-AI2 accrue nothing while the trend cap is full.** All 145 decisions since 12-27 were engine-cap skips (DCHK-5). D-EXE-2 also inflates their count.
  5. **D-FWD-8. The lake will start pruning flow_3s around 2027-02-10.**
     - The lake is 24 GB of the 50 GB budget, flow_3s grows about 0.54 GB a day, and 3.85 GB of it is stale .tmp files.
     - From then on, only about 75-80 days of 3 s data survive.
     - Nov-Dec 3 s data will be gone by about mid-March, except COSTAUD's 4.2 GB c3 cache.
     - REP-PEG-TF and REP-COST-SPOT must run before then. MEC-C1M decides whether later cost work can live on flow_1m.
  6. **The GX reads (7) need a restart by about 2027-01-20.** They have 14 of 40 option days and need 40 by 2027-02-15.
- **Hash pins all intact (D-FWD-11).** Checked:
  - H-L2-R9F (regimes.py + v0 settings);
  - H-REP-AS1F, H-L2-XVD;
  - H-DCAL-2 (config + both model hashes on the 2026-12-29 09:00 line), H-DCAL-3, H-DCAL-4;
  - H-PROC-1..4;
  - the FUNDX-F3 ridge (75b7ccdf…);
  - the FWDREG settings.

  One latent fragility (D-FWD-2): H-PROC's file pins hash the CRLF working-tree bytes. scripts/meta_study.py has 1,016 CR lines in the working tree and 0 in git. A server checkout with LF endings, or any re-checkout, makes the PROC reads refuse with unchanged code.
- **Recommended first three** (section 9):
  1. **DCHK-6, the D-checks and ledger fixes**, now (light, minutes). Two items have deadlines: D-FWD-3 (re-arm the weekend recorder before Fri 01-01) and D-MR-3 (decide on H-DCAL-4 before 01-01). The exec bugs (D-EXE-3, -2, -5, -1) are next.
  2. **COSTREP's flow_3s-dependent part.** That is MEC-C1M (primary; it decides how cost work survives the pruning), REP-PEG-TF and REP-COST-SPOT. They must run before the budget pruning starts (about 2027-02-10). COST-SESS rides on COSTAUD's files.
  3. **MODELRISK** (primary MRA-SIG-2, with MRA-NN-3 and MRA-NN-2). Light, journals plus lake bars.

  D3X (primary REP-D3PX-BN) takes the next free light slot.
- **Expected yield, honestly.**
  - The 20 priors sum to **2.95**. Weighted by judged power, that is **1.83**.
  - Audit and replication blocks ran far above their priors today (12 of 20 at GATEAUD/READAUD/COSTAUD; COSTTRT and REPL-2 also supported), so read this round as **2-5 strict supports**.
  - The most likely ones are near-mechanical: REP-TAKF, COST-SESS, REP-PEG-TF and MRA-REG-2.
  - The real value of this round is in sections 7 and 8. The D-checks need no prior, and at least 9 of them look like bugs or silent failures.
  - No candidate is a trade, an incremental-conditioner forecast or a monetisation claim.

## 1. Charter v3, and how this screen applies it

| v3 element | how this screen applies it |
|---|---|
| Kind caps (audit 0.30, replication 0.20, trait 0.15, mechanical 0.10, own-history structural 0.10, event / overlay / post hoc 0.03, 'X beyond Y's history' 0.02) | Prior = min(analyst / 3, cap). Kinds kept:<br>- audits (6), replications (6), traits (2), mechanical (4) and one structural forecast (MRA-NNV2);<br>- one forward audit of post hoc origin (MRA-TZ-3F), shaded to 0.10 like round 5's AUD-DECAY.<br>The TradFi mark/last replication was dropped (READAUD printed that share descriptively, so it is a post hoc re-test at 0.03). No candidate is an 'X beyond Y's history' forecast |
| PS-1 premise step | Every spec names its comparator by file:line, and each programme's D-0 step reproduces it on at least 3 dates before registration:<br>- MODELRISK: D-MR-7 (NN replay), D-MR-8 (robust_bc spec), D-MR-12 (harness);<br>- COSTREP: COSTAUD's per-symbol means rebuilt from the meas files; TradFi presence in the c3 cache;<br>- D3X: gates.replay on proxy symbols; whether flow_1m carries n3;<br>- XVREP: TradFi funding history counts; READAUD origin overlap. |
| TW-1 tuning window | Nothing is tuned. MEC-C1M's impact form is fixed a priori (linear in notional / depth), and AUD-LATCOST's TOST bound (±0.02σ) is fixed |
| IP-1 holdout power | Later reads with the block where power is below 0.5: MRA-NN-2 (lines 2027-01..03), MRA-NN-3 (same), AUD-LATCOST's HO (2027 entries), AUD-D3PX (January 2027 flow_1m). MRA-TZ-3F and REP-TAKF are forward reads by construction |
| RB-1 reproduce first | Each run refuses to start until its D-0 output exists with every check passed |
| SC-1 | None is a trading claim: `tier3a_eligible: false`, `tier3a: false` |
| AC-1 | This file was committed on a fetched base, with one captured BASE for read-tree and commit-tree and compare-and-swap on local main |
| Exhausted list | Not touched: no conditioner forecasts, option monetisation, XS characteristics, spread-forecast models or bar-close claims |

## 2. Data inventory delta (pilot and listings, 2026-12-29)

| dataset | location | verified today | consequence |
|---|---|---|---|
| Forward-read ledger | research/ledger/forward_reads.yaml | 224 reads: running 95, running_passive 58, not_started 26, stalled 13, read 12, blocked 10, not_tracked 6, conditional 4. Feeds: loop 91, passive 65, none 37, desk_sessions 22, weekend_mm_runner 9. `validate()` returns 1 error (D-LIVE-1's title) | Section 8. PIPELINE's '172 entries' is stale |
| Registry later reads absent from the ledger | research/hypotheses.yaml:33118-33180, :34123 | 7 ids (H-AUD-D3-L, -CAP-L, -CORR-L, -NU-L, -PTP-L, H-TRT-JMP-L, H-TRT-JMP2-L) | D-FWD-1 |
| Loop liveness | ai_trader.ops.liveness | 0 RED. ENDED: xt_bybit, xt_ctrader, xg_rec (their 12 reads are blocked). AMBER (no pass yet): fundx_feed (acts 01-01), optms_f6, repl_as1f | Healthy where it can see |
| Loop outputs, lines per day | 21 jsonl outputs | biases 24 / day; carry_fwd 24; dcx_paper and altwk_fwd 96; optw1 24; daily loops 1 / day. fpt_fwd has a gap from 12-12 to 12-26 (known, FEEDFIX). tsx and pairs have no 12-26 line (2 on 12-27). rvx / acfr lines carry no ISO date, so they could not be counted | D-FWD-10 |
| forward_tests status | data/research/forward_tests/status.json (12-29 03:40) | LEV6 / VM6 48 / 120; NN7 / LEV7 / DS4 46 / 120; NN10 46 / 60 (due about 01-12); TP1b 60 / 150; PD5 5 / 26; SP4 1 / 3; **MS5b 0 / 10 since 11-11** | D-FWD-4 |
| Weekend MM forward | data/research/{wkmmq/rec, wkmmr/fwd, wkmmt/fwd, mmattr/fwd} | wkmmq recorder last file 2026-12-20 22:30; wkmmr / wkmmt fwd folders 12-11 and 12-18 only; mmattr fwd 2026-12-18.json only | D-FWD-3 |
| Stalled journals outside liveness | data/journal/{live_claude, brain, confluence, theses}, data/research/gx/raw/quotes | live_claude last 12-04; brain 11-19; confluence 11-15; theses 12-06; GX quotes 12-05..12-18 (1.16 GB) | D-FWD-9 |
| Lake size and growth | data/lake | 24 GB of 50 GB; flow_3s 22 GB (linear about 0.50 GB / day, spot 0.05 GB / day over 12-20..12-28); 6 stale *.parquet.tmp = 3.85 GB; flow_1m 1.2 GB (+0.035 GB / day) | D-FWD-8: budget reached about 2027-02-10 (about 2027-02-17 without the .tmp files) |
| flow_3s / flow_1m ranges | lake | flow_3s linear and spot 52 partitions 2026-11-07..12-29; flow_1m 51 partitions 11-07..12-28 | Nov-Dec 3 s data survive only until pruning reaches them |
| Gate cache | data/live/gates_cache | 51 daily files 2026-11-07..12-28; files older than 90 days are deleted by the live gate loop (gates.py:408-410) | H-AUD-D3-L window |
| Deribit recorder | data/research/deribit_rec | 5 days (2026-12-25..12-29), 60-day rolling retention | H-OPTMS-6 / svix: run at least every 50 days |
| COSTAUD 3 s cache | data/research/costaud/c3 | 52 files, 4.18 GB, 11-07..12-29 (outside the lake; not pruned) | AUD-PEGT, REP-PEG-TF (if TradFi is in it) |
| Cross-venue tape | data/journal/xvenue | 44 day files 2026-11-15..12-29, 2.2 GB; 11 symbols; per-minute mid, basis, funding, OI, flow for by, bn, bs, hl, cb, ok, up, db (hl in every line, ok about 73 %, db about 18 %) | REP-D3SE-XV, REP-FREAD-XV (the only OKX / Hyperliquid funding on disk) |
| Binance | data/research/relx | klines 1m 180 perps to 2026-12-19; funding; metrics 5m (180 files) | REP-D3PX-BN |
| Live NN journals | data/journal/live_nn, live_nn_v2 | v1 47 files, v2 52 files to 2026-12-29; the last v2 line's schema / config / model hashes equal H-DCAL-2's PIN | D-MR-* and MRA-NN-* |
| Sessions | data/sessions | 1,402 files; the newest S20261229-0809 | D-EXE-*, AUD-PEGT |
| Live journal | data/journal/live/*/position_update.jsonl | 72,140 'closed' lines | D-EXE-5 |

## 3. Method

- **Generation:**
  1. The paper and live execution chain read end to end: intent → engine → order → fill → journal → scorecard. Each number a forward read or the scorecard consumes was checked against its label.
  2. The forward-read ledger audited entry by entry: does the data accrue, are the pins intact, which retention windows bind?
  3. Today's newest survivors moved to venues, asset classes, periods or code paths that did not produce them. The paths REPL-2b is already running were excluded.
  4. The live models the desk reads, each given a measurable truth on disk.
- **Screens, in order:**
  - novelty against the registry, the running programmes (DESKAUD-2, RISKTRT + REPL-2b), the ledger and rounds 1-5;
  - the exhausted list;
  - a measurable truth on disk;
  - power;
  - look-ahead;
  - then prior and EIV.
- **Prior:** min(analyst / 3, v3 kind cap). **EIV** = prior × V × F + 0.02 × L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-5.
- **Statistics (house rules):**
  - log returns, vol-standardised;
  - day / episode / symbol × day clusters;
  - the split at 2026-07-01;
  - Holm within a candidate's arms;
  - Sidak / DSR at `ledger.n_trials(family)` as the harsh reading;
  - clean-only claims need both internal parts (META3's strict rule);
  - MDEs from pilot counts or published SEs (one-sided 5 %, 80 % power, 2.49 × SE).
- **Where a number has an exact answer it is a D-check, not a hypothesis.** Most of the execution path, the NN replay, the robust_bc spec and the trend reproduction are deterministic. Putting priors on them would only inflate the trial count.

## 4. Inventory: execution-path and model numbers not covered by rounds 4-5

Status: **KEEP** = candidate here; **D** = exact check (section 7); **DUP** = already measured or running (id).

| number / label | where (file:line) | consumed by | status |
|---|---|---|---|
| Paper entry price and sizing (last completed 1h close at as_of) vs fill (next 1h open ± 1.3 bp) | agent/session.py:277, agent/decision.py:926; at-risk intent.rs:566-606, :624-655; at-exec paper.rs:476, :513-529 | paper R, H-STOP1, H-WS16-15 | D-EXE-1 |
| Scorecard AI arm membership | agent/scorecard.py:183; agent/decision.py:1009-1013 | H-AI1 / H-AI2 n and R | D-EXE-2 |
| Watchdog time_stop journaling | atx live.rs:2096 vs atx exec.rs:149-164 (EVENT_TYPES) | live plan exits (H-LT1) | D-EXE-3 |
| Live exit attribution | atx live.rs:877-896 (reconcile) vs order.jsonl / manual_action.jsonl | H-LT1, H-LT2(c) | AUD-EXE-4 (user question) |
| `atx live status` journaling | atx live.rs:860-923 vs :1175-1182 | journal size; live_scorecard.py:103-107 | D-EXE-5 |
| Scorecard stop, R unit, timing | scorecard.py:87-116; paper.rs:476, :577-580; trend_sleeves.py:304-310, :355-357 | H-AI1 / H-AI2, RULE mean vs PRIOR_NET_R | D-EXE-6 / 7 / 13 |
| RULE arm cut by the AI book's own blocks | decision.py:557-561; scorecard.py:205, :248 | H-AI1 / H-AI2 | D-EXE-8 |
| Re-entry block per strategy only | trend_sleeves.py:251; bookv1_sleeve.py:87 | book vs stream | D-EXE-9 |
| Stream stop 4.0 vs book stop_k(cap) 3.93 | trend_sleeves.py:314, :351, :480 vs :237-239; session.py:238 | H-WS16-15 | D-EXE-10 |
| Live r_net denominator (planned qty) | atx live.rs:1583, :915, :1763-1770, :1871-1874 | H-LT1 | D-EXE-11 |
| live_small 'worst case at the stop' | at-risk live.rs:608-610, :930-937; risk.yaml:61 | daily loss budget | D-EXE-12 (label) |
| Stream peg window anchored at the 4h close | trend_sleeves.py:394-395 | peg alert, R-EXE-2 | KEEP AUD-PEGT; D-EXE-14 |
| Session latency (decision at slot + 26-38 min; fill at next 1h open) | decision.py:64, :926; exec_intents.rs:105-108 | paper and live entries | KEEP AUD-LATCOST |
| Gate fallback for non-pool symbols | at-risk live.rs:449-452; gates.py:88, :543-553, :636 | every non-pool live entry | KEEP REP-D3PX-BN, AUD-D3PX |
| D3 stale-flow fail-safe | gates.py:91, :41-44 | stops >= 2σ while blind | KEEP AUD-D3FS |
| Daily sigma = s1 × √24; 24h = 4h × √6 | execution/gate.py:503; desk/challenge.py:892, :947; risk/shadow_inputs.py:451 | gate stop placement, card ranges | KEEP MRA-SIG-2 |
| robust_bc estimator vs the H-V1b spec | features/vol_models.py:27-84; research/frame.py:76-90; hypotheses.yaml:330-337 | stop sigma | D-MR-8 |
| The NN band the packet prints (v1 ACI80) | agent/decision.py:268-296; live/nn.py:277-341 | the LLM's BTC band | KEEP MRA-NN-3, MRA-NN-2, MRA-NNV2; D-MR-6 |
| v2.1 band nesting | live/nn.py:57; live/nn_v2.py:340-348 | LATEST.md, livedash, H-DCAL-2 | D-MR-1 |
| Bias ledger items per result row | research/biases.py:300-326 | BIASES.md strengths, the prompt, H-DCAL-4 | D-MR-3; D-MR-9 |
| Bias half-life by area (single-dash ids) | research/biases.py:154-159, :24 | fast areas (MS, SP, OF) | D-MR-4 |
| Blocked-trade counterfactual window | research/biases.py:414, :459-471 | avoid-rule evidence | D-MR-5 |
| v0 labels on 1h (live) vs 4h (some research) | regimes.py:56-91; session.py:274; ml/features.py:110; forward_tests.py:420 | cell rules | KEEP MRA-REG-2 |
| Trend signal and stream vs the WS16 research harness | trend_zoo.py:48-71; trend_sleeves.py:69, :237-239, :304-357 | paper book, H-WS16-15 | D-MR-11, D-MR-12; KEEP MRA-TZ-3F |
| PRIOR_NET_R as the only E[R] for trend candidates | trend_sleeves.py:78; execution/gate.py:96, :553-554 | live EV gate | POW (sd about 4 R) |
| Forward-read ledger completeness and detector | research/ledger.py:141-160, :279; forward_reads.yaml | read calendar, false-success budget | D-FWD-1 |
| PROC file pins (raw bytes) | research/deskcal/common.py:124-126; deskcal/proc.py:65-66, :181 | H-PROC-1..4 | D-FWD-2 |
| Gate cache retention | gates.py:89, :408-410 | H-AUD-D3-L | D-FWD-1 (window) |
| flow_3s budget pruning | storage/flow.py:159-240; settings.yaml:207-210 | every flow_3s reader | D-FWD-8 |

## 5. Screening results

- **D (49 raw, 46 checks).** Most of what this round found has an exact answer:
  - a label that disagrees with its computation;
  - an event type a writer emits but the journal refuses;
  - an arm that counts rejected orders;
  - a ledger detector that misses a word;
  - a pin that hashes line endings.

  They need no prior and no trial count. Sections 7 and 8 list them with the evidence in hand.
- **DUP (16).** Five running items: funding decay / mark-last gap / guard (RISKTRT), REP-LQ4F-X, MEC-WICK, REP-FREAD-BN / RSF-BN, REP-PEGF / BASIS-F. Also:
  - H-DCAL-2 / -3 / -4 (marginal NN coverage, stop sigma by state, bias calibration);
  - D-CELL-1 (the session-cell recompute);
  - AUD-FLD (running);
  - REP-FREAD on small Bybit perps (READAUD's 32,168 origins already covered them);
  - AUD-GAPSTOP (COSTAUD's stop-slip and TradFi off-hours budgets);
  - AUD-PAPERFILL (H-AUD-SLIPT-P plus D-EXE-1);
  - the xs_v4 live model (H-XS4);
  - the challenge CORE verdict (H-CH3D-1 / 2);
  - SRZ zones (H-SRZ-F1).
- **POW (6):**
  - a Bayesian E[R] for trend candidates (per-trade sd about 4 R);
  - the stream's stop share on the 15 seen trades (now a forward read);
  - NN coverage on release bars (about 6 events);
  - TradFi holiday slippage (2-3 days);
  - live peg fills (14);
  - Claude's p_final calibration (forward-only and tiny).
- **LOW (6):**
  - the cross-venue basis concentration (11 coins);
  - an RSF flag for TradFi (no printed rule);
  - the H-AS1 spot replication (not a newest survivor; REP-AS1F exists);
  - D3 on Bybit spot;
  - a simulated p_success_null for every ledger read;
  - the exit-latency cost (a direction claim at the 0.03 cap; kept below the cut).
- **FWD (5), DATA (3), VAR (3).** Section 12 has the FWD items, section 11 the DATA items. The VAR arms are:
  - the 2021 robustness arm of REP-D3PX-BN, folded in because it is in-sample only and cannot be a strict survivor alone;
  - Christoffersen independence in MRA-NN-3;
  - the √6 arm in MRA-SIG-2.

## 6. The programmes and their candidates (top 20, ranked by EIV inside each programme)

Global ranks are in Appendix A. Each block lists its primary first.

### 6.1 MODELRISK

Candidates: 6; summed EIV 1.54; prior sum 0.85; programme EIV 0.88 (0.94 uncapped); primary **MRA-SIG-2**.

Model-risk audits of the live models the desk reads: the sigma conversions the gate and the card print, the NN band the packet actually shows (v1, not the v2.1 shadow: D-MR-6), the v0 label construction, and a forward audit of the trend stream the kill monitor reads. Exact reproductions (NN replay, robust_bc spec, bias-ledger dedupe and replay, trend signal and harness reproduction) are D-checks in section 7, and they double as the premise step.

#### MRA-SIG-2 (PRIMARY; rank 1; raw M07; kind: audit): The gate's and the challenge card's daily sigma (s1 x sqrt(24) from the 1h robust_bc) is biased against realised next-24h variance, overall or by hour of day

- **H0 / H1:** |median ln(RV24 / (24 s1^2))| < 0.10 and no hour-of-day dependence (joint HAC Wald on 23 hour dummies, p >= 0.05) / |median ln ratio| >= 0.10 with the 95 % CI outside +-0.05, or hour-of-day dependence p < 0.05, in both segments. Secondary (Holm over two): QLIKE(s1 x sqrt(24)) > QLIKE(native 1d robust_bc) for next-24h RV; arm (reported): the sqrt(6) 4h->24h scaling at risk/shadow_inputs.py:451
- **Target:** Realised next-24h variance (sum of squared 1h log returns), standardised by 24 s1^2
- **Conditioner / event:** Hour of day of the origin; v0 vol state (descriptive)
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/execution/gate.py:503 (risk_daily = s1 * sqrt(24), stop placement); src/ai_trader/desk/challenge.py:892, :947 (s24 = s1 * sqrt(24)); src/ai_trader/risk/shadow_inputs.py:451 (sqrt(6)); src/ai_trader/features/vol_models.py:27-84 (robust_bc)
- **Horizon / universe:** 24 h / Universe L (23 perps, gates.POOL)
- **Data path:** lake bars 1h / 1d last, universe L, 2021-2026-12-28; robust_bc recomputed point in time with features/vol_models.py (the shadow's own code); data/journal/sigma_shadow (34 files, 2026-11-27..12-29) to check that the recomputation equals the logged live value first
- **Test and inference:** Median ln ratio with a symbol x day two-way clustered bootstrap (2,000); hour-of-day Wald with HAC; QLIKE Diebold-Mariano with HAC (lag 24)
- **Segments or internal split:** IS 2021-07-01..2026-06-30; HO 2026-07-01..2026-12-28
- **Family (ledger):** vol -> FORECAST
- **Cost break-even:** n/a (risk input)
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'desk-number audit' 0.30 -> **0.200**. V 2, F 0.85, L 2 -> EIV **0.380** (uncapped 0.380).
- **MDE (one-sided 5 %, power 80 %):** IS about 23 coins x 1,800 days: SE of the median ln ratio about 0.02 (day clusters), MDE about 0.05 beyond the 0.10 bar. HO 180 days: SE about 0.06, MDE about 0.15. Judged power 0.85 if the true bias is >= 0.15. A 1h EWMA with lambda 0.94 has about 16 h of memory, so hour-of-day seasonality leaks into s1: hour dependence is plausible
- **Look-ahead risks:** s1 known at the origin close; RV from strictly later bars; hour dummies fixed a priori
- **Novelty (closest ids):** H-V1b (robust_bc), H-SIGMA-2/3, D-PKT-4 (equality only), H-DCAL-3 (forward, 4h stop sigma by vol state). Nobody has tested the sqrt(24) conversion the gate and the card print
- **Decision it changes:** Replace s1 x sqrt(24) by the native 1d sigma, or a variance-ratio / hour correction, in gate stop placement and the card's 24h range; keep it if null
- **What a null teaches:** Square-root-of-time from 1h to 24h is adequate at the desk's horizons; the card's 24h ranges are honest

#### MRA-NN-3 (secondary; rank 2; raw M02; kind: audit): The BTC band the decision packet prints (live NN v1, ACI80) under-covers in the top sigma tercile by at least 5 points: marginal ACI hides conditional miscalibration

- **H0 / H1:** Coverage of the 1h ACI80 band in the top issued-sigma tercile >= 0.75 / Coverage <= 0.75 (one-sided) in both internal parts. Secondaries (Holm over three): bottom tercile coverage >= 0.85; weekend vs weekday chi-square; Christoffersen independence of 1h misses (LR p < 0.05). 24h at 00:00 origins reported
- **Target:** Hit of the issued v1 ACI80 band at 1h (deduplicated, first line per id: D-MR-2)
- **Conditioner / event:** Issued sigma_pct tercile (known at issue); v0 vol_state; weekend
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/live/nn.py:277-341 (marginal ACI, gamma 0.005); src/ai_trader/agent/decision.py:268-296 (packet live_line reads data/journal/live_nn); spec research/reports/btc_pnn_2026-11-13.md:217-227 (alarm if > 3 pp off nominal)
- **Horizon / universe:** 1 h (24 h descriptive) / BTCUSDT
- **Data path:** data/journal/live_nn/*.jsonl and its scores (1,067 lines; 1,587 unique (id, horizon) after dedupe; 2026-11-13..12-29, 11-22 missing)
- **Test and inference:** Proportion vs 0.75 with a 24-hour block bootstrap; Christoffersen LR test
- **Segments or internal split:** Clean holdout only, internal split: Part A 2026-11-13..12-04, Part B 12-05..12-29
- **Family (ledger):** btc_pnn -> FORECAST
- **Cost break-even:** n/a (desk band)
- **Prior (charter v3):** analyst 0.50 / 3 = 0.167, cap 'desk-number audit' 0.30 -> **0.167**. V 2, F 0.9, L 2 -> EIV **0.341** (uncapped 0.341).
- **MDE (one-sided 5 %, power 80 %):** About 260 rows per tercile per part; SE about 0.035 with a design effect of 2, so MDE about 0.09 below nominal (coverage <= 0.71 detectable). Judged power 0.5
- **Look-ahead risks:** Terciles from the issued sigma; ACI state as issued; no refit
- **Novelty (closest ids):** H-DCAL-2 (forward from 2027-01-01, a conformal rescaling of the v2.1 shadow, marginal only), H-DCAL-3 (stop sigma). D-MR-6: the packet shows v1 (agent/decision.py:268-296), not v2.1, and v1's conditional coverage was never audited
- **Decision it changes:** Add a vol-conditional (Mondrian) conformal step to the packet band, or print a 'too narrow in high vol' caveat. A packet change starts a new LLM track record (user)
- **What a null teaches:** Marginal ACI is conditionally adequate for BTC at 1h; keep v1 as printed

#### MRA-NN-2 (secondary; rank 9; raw M03; kind: audit): The 24h band issued at non-midnight hours (rolling-day shift k = issue hour) covers worse than the 00:00 band the network was trained and validated on

- **H0 / H1:** cov(k != 0) >= cov(k = 0) - 0.03 / cov(k != 0) < cov(k = 0) - 0.03 and pinball loss(k != 0) > pinball(k = 0), paired by forecast day, in both parts
- **Target:** 24h ACI80 / ACI90 hit and pinball loss of the v1 lines (v2.1 descriptive)
- **Conditioner / event:** Issue hour k (0 vs the session slots 4, 8, 12, 16, 20)
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/live/nn.py:14-19, :249-270 (daily_row, shift k = S.hour; trained on UTC days); spec research/reports/btc_pnn_2026-11-13.md:24, :224
- **Horizon / universe:** 24 h / BTCUSDT
- **Data path:** data/journal/live_nn scores (v1, 24h, deduped); data/journal/live_nn_v2 scores (1,026 overlapping 24h rows)
- **Test and inference:** Coverage and pinball differences with a day-clustered bootstrap (day blocks absorb the overlap)
- **Segments or internal split:** Clean holdout only, internal split as MRA-NN-3; IP-1 later read on lines 2027-01-01..03-31
- **Family (ledger):** btc_pnn -> FORECAST
- **Cost break-even:** n/a
- **Prior (charter v3):** analyst 0.40 / 3 = 0.133, cap 'desk-number audit' 0.30 -> **0.133**. V 2, F 0.9, L 1 -> EIV **0.259** (uncapped 0.259).
- **MDE (one-sided 5 %, power 80 %):** About 46 days: SE of the coverage difference about 0.07, MDE about 0.17. Judged power 0.4 (low; hence the IP-1 later read)
- **Look-ahead risks:** As issued
- **Novelty (closest ids):** H-PNN2 (1d ACI90 0.880 on 132 UTC days), H-DCAL-2 (00:00 only). The extrapolation the desk sees in 5 of 6 sessions is untested
- **Decision it changes:** Show only the 00:00 24h band (or label it 'rolling day, untrained') in the packet and LATEST.md
- **What a null teaches:** The rolling-day shift is harmless

#### MRA-TZ-3F (secondary; rank 10; raw M12; kind: posthoc): Forward audit of the H-WS16-15 stream: among the first 30 stream trades closed from 2027-01-01, the stop share exceeds the research walk's stop share under the same censoring

- **H0 / H1:** Stop share <= the censoring-matched research share / Stop share > the research share; exact binomial test against the simulated null, one-sided 5 %
- **Target:** Exit type (stop vs signal) of closed stream trades
- **Conditioner / event:** Censoring-matched null: research walks from random start dates 2021-2026, keeping trades closed within the same elapsed time
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/agent/trend_sleeves.py:304-357 (stream walk, STOP_K 4.0, net_r), :82 (kill 100 trades / -0.30 R); research/reports/ws16_2026-11-27.md:20 (stop share 51-59 %), :32-45
- **Horizon / universe:** Trade life / Spec A and spec B streams (universe L)
- **Data path:** The trend_sleeves stream outputs (monitor.json, stream trades) from 2027-01-01; lake 4h bars; research walk via the WS16 harness
- **Test and inference:** Exact binomial vs the simulated censoring-matched share
- **Segments or internal split:** Forward only (new trades); premise D-MR-12 (harness reproduction)
- **Family (ledger):** ws16_trend -> TREND
- **Cost break-even:** n/a (monitor validity)
- **Prior (charter v3):** analyst 0.35 / 3 = 0.117, cap 'post hoc origin (shaded)' 0.10 -> **0.100**. V 2, F 0.8, L 2 -> EIV **0.200** (uncapped 0.227).
- **MDE (one-sided 5 %, power 80 %):** 30 trades; if the censored null share is about 0.7, a true 0.9 is detected with power about 0.5. Judged power 0.35
- **Look-ahead risks:** Frozen code; trades after the start only
- **Novelty (closest ids):** H-WS16-15 (mean-R kill rule), D-KILL-1 (its power), D-EXE-10 (stream stop 4.0 vs book 3.93). The current 15 closed trades (spec A 8 of 8 stops) were seen, so the prior is shaded for a post hoc origin and only new trades count
- **Decision it changes:** If the stream stops far more often than the tested spec under the same censoring, the kill monitor reads a different object; fix the stream (D-EXE-1, D-EXE-10) before its rule can fire
- **What a null teaches:** Early stops are censoring, as research predicts

#### MRA-NNV2 (secondary; rank 11; raw M04; kind: structural): The parallel-shadow v2.1 band beats the v1 band the packet prints on the 80 % interval score at 1h

- **H0 / H1:** Mean interval score(v2.1) >= mean interval score(v1) / Mean IS(v2.1) < mean IS(v1), paired per hour, DM with HAC one-sided p < 0.05 in both parts; 24h (00:00) secondary
- **Target:** 80 % interval score at 1h
- **Conditioner / event:** none
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/agent/decision.py:268-296 (v1 in the packet); config/live_nn_v2.yaml:1 (parallel shadow); src/ai_trader/live/nn_v2.py:340-348 (ACI gamma 0.02)
- **Horizon / universe:** 1 h / BTCUSDT
- **Data path:** data/journal/live_nn and live_nn_v2 scores, deduped to the same ids
- **Test and inference:** Paired Diebold-Mariano with HAC
- **Segments or internal split:** Clean holdout only, internal split as MRA-NN-3
- **Family (ledger):** btc_pnn -> FORECAST
- **Cost break-even:** n/a
- **Prior (charter v3):** analyst 0.45 / 3 = 0.150, cap 'own-history / pooled structural forecast' 0.10 -> **0.100**. V 2, F 0.9, L 1 -> EIV **0.200** (uncapped 0.290).
- **MDE (one-sided 5 %, power 80 %):** About 790 paired hours per part; the loss-difference SE comes from the premise pilot. Judged power 0.6
- **Look-ahead risks:** As issued
- **Novelty (closest ids):** nn_v2.compare (descriptive, unregistered), H-DCAL-2 (v2.1 conformal vs raw v2.1). Fix D-MR-1 (crossed 90 / 95 bands) first
- **Decision it changes:** Switch the packet's band to v2.1 (a packet change: new track record, the user's call)
- **What a null teaches:** v2.1's floors and faster ACI add nothing for the desk; keep v1

#### MRA-REG-2 (secondary; rank 14; raw M10; kind: audit): v0 cells built on 1h bars (live) and on 4h bars (several research studies whose rules the desk applies) disagree on the direction label at >= 20 % of common 4h closes

- **H0 / H1:** Disagreement < 20 % / Disagreement >= 20 % with the 95 % CI lower bound above 15 %, in both segments. Secondary: vol-state disagreement; a provenance map of the rules.yaml cell rules whose evidence used 4h labels (descriptive)
- **Target:** Direction (and vol) label agreement of label(f1, 1.0) vs label(f4, 4.0) at common 4h closes
- **Conditioner / event:** none
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/research/regimes.py:56-91 (pinned label); src/ai_trader/agent/session.py:274 (live, 1h); 4h-label studies: src/ai_trader/ml/features.py:110, src/ai_trader/research/forward_tests.py:420, research/bos_regimes_study.py:138, research/kalman_fv_study.py:109, research/intraday_geometry.py:170
- **Horizon / universe:** Bar / Universe L
- **Data path:** lake 1h / 4h bars 2022-2026; research.regimes.label (pinned; imported read-only)
- **Test and inference:** Share with a day-clustered bootstrap
- **Segments or internal split:** IS 2022-01..2026-06; HO 2026-07..2026-12
- **Family (ledger):** regime -> FORECAST
- **Cost break-even:** n/a
- **Prior (charter v3):** analyst 0.45 / 3 = 0.150, cap 'desk-number audit' 0.30 -> **0.150**. V 1, F 0.9, L 1 -> EIV **0.155** (uncapped 0.155).
- **MDE (one-sided 5 %, power 80 %):** About 10,000 4h closes per coin: day-clustered SE about 0.02. Judged power 0.9
- **Look-ahead risks:** Completed bars only; same 3-bar hysteresis
- **Novelty (closest ids):** D-CELL-1 (desk printed cells vs recomputed, same 1h construction, 0 mismatches). The 1h-vs-4h construction gap is new
- **Decision it changes:** Annotate or re-derive the cell rules whose evidence used 4h labels before the gate and the packet apply them to live 1h cells
- **What a null teaches:** The construction does not matter; cell rules transfer

### 6.2 COSTREP

Candidates: 7; summed EIV 1.68; prior sum 0.98; programme EIV 0.86 (1.24 uncapped); primary **MEC-C1M**.

Cost replications on data that did not produce them (TradFi pegs, spot, a new month, a session split) and one proxy check with retention value: the lake will start pruning flow_3s around 2027-02-10, so whether flow_1m can stand in for the 3 s truth decides how every later cost audit and the monthly cost refresh are run. Two exec-path timing audits (peg anchor, session latency) sit here because they share COSTAUD's machinery.

#### MEC-C1M (PRIMARY; rank 5; raw C01; kind: mechanical): flow_1m (minute spread and depth, kept 365 days) reproduces COSTAUD's flow_3s cost measurements: per-symbol taker slip and peg cost from minute data rank-match the 3 s truth (Spearman >= 0.9) within 0.5 bp

- **H0 / H1:** Spearman < 0.9, or mean absolute level error > 0.5 bp / Spearman >= 0.9 (bootstrap 10th percentile > 0.85) and MAE <= 0.5 bp, in both parts. Arms (Holm over three): taker slip at tier notional; peg fill rate and cost (touch crossed within 15 min from 1m high / low); stop-slip p99 from 1m high / low vs COSTAUD's calibrated 3 s method
- **Target:** COSTAUD per-symbol means (data/research/costaud/meas/full/{taker,peg,stop})
- **Conditioner / event:** Minute proxy: half-spread + notional / depth_25|100 at the decision minute
- **Exact live comparator (file:line; the premise step reproduces it before registering):** config/fees.yaml:18, :25 (slippage 2.0 bp; symbols {}); config/risk.yaml:26-29, :96-100 (peg slip 1.3); research/reports/costtrt_2026-12-29.md (refresh per-coin overrides monthly); src/ai_trader/research/costaud/measure.py (3 s truth, frozen)
- **Horizon / universe:** Per decision / COSTAUD's tiered crypto perps (about 180) and 37 TradFi perps
- **Data path:** lake flow_1m linear (1.2 GB, 2026-11-07..12-28); COSTAUD per-decision files (143 MB). No flow_3s read
- **Test and inference:** Spearman with a symbol bootstrap; paired MAE
- **Segments or internal split:** Clean holdout only: Part A November, Part B December
- **Family (ledger):** execution -> TREND_OVERLAY
- **Cost break-even:** the cost itself
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'mechanical measurement' 0.10 -> **0.100**. V 3, F 0.9, L 2 -> EIV **0.310** (uncapped 0.580).
- **MDE (one-sided 5 %, power 80 %):** About 180 symbols: Spearman SE about 0.02 near 0.9; MAE SE about 0.05 bp. Judged power 0.8
- **Look-ahead risks:** Same minutes; no tuning beyond the a-priori linear impact form
- **Novelty (closest ids):** COSTAUD and COSTTRT used flow_3s only. LIQ-1 (Abdi-Ranaldo on 1h bars: Spearman 0.016) and the TRENDX turnover proxy (0.72) are coarser. Minute spread + depth was never checked against the 3 s truth
- **Decision it changes:** Whether the monthly per-coin cost refresh, REP-TAKF and every later cost audit can run on flow_1m once the lake starts pruning flow_3s (about 2027-02-10 at the measured 0.54 GB/day), or need a daily 3 s extraction outside the lake (about 1.5 GB a month)
- **What a null teaches:** Costs need 3 s data: keep a daily c3 extraction loop before pruning starts

#### REP-PEG-TF (secondary; rank 4; raw C04; kind: replication): Replication of H-AUD-SLIPT-P on TradFi perps, a universe COSTAUD's peg pass did not cover: pegged entries at 4h closes cost more than the engine's 1.3 bp beyond the decision mid

- **H0 / H1:** Mean peg cost <= 1.3 bp / Mean > 1.3 bp, one-sided, in both parts; pre-stated 2-3 bp. Secondaries (Holm): cash hours vs off-hours; per-symbol persistence Nov -> Dec (H-TRT-PEG's rule)
- **Target:** REPEG cost at the touch with a taker chase after 15 min (COSTAUD definition, frozen code)
- **Conditioner / event:** Session (cash / off-hours / weekend) from costaud.premise.session_of
- **Exact live comparator (file:line; the premise step reproduces it before registering):** config/risk.yaml:26-29, :96-100 (peg slip 1.3, one value for every class); crates/at-risk/src/live.rs:603-605 (entry_bps = maker + peg slip); crates/at-risk/src/fees.rs:40-42
- **Horizon / universe:** 15-minute peg window / TradFi perps collected in flow_3s (36)
- **Data path:** lake flow_3s linear TradFi symbols 2026-11-07..12-29 (read by day partition), or COSTAUD's c3 cache if the premise finds TradFi in it. Must run before the budget pruning reaches November (about mid-February)
- **Test and inference:** Symbol x day two-way clustered mean, one-sided
- **Segments or internal split:** Clean holdout only: Part A November, Part B December
- **Family (ledger):** execution -> TREND_OVERLAY
- **Cost break-even:** the cost itself
- **Prior (charter v3):** analyst 0.55 / 3 = 0.183, cap 'replication of a strict survivor' 0.20 -> **0.183**. V 2, F 0.8, L 1 -> EIV **0.313** (uncapped 0.313).
- **MDE (one-sided 5 %, power 80 %):** About 36 symbols x 35 weekdays x 6 closes = 7,500 pegs (fewer in cash hours); two-way SE 0.3-0.5 bp, MDE about 1 bp above 1.3. Judged power 0.6
- **Look-ahead risks:** Frozen code; tiers and sessions from the previous day
- **Novelty (closest ids):** H-AUD-SLIPT-P (crypto tiers, supports), H-TRT-PEGCOST (crypto). COSTAUD's TradFi pass measured taker slip only (37 perps at USD 100)
- **Decision it changes:** A TradFi peg slip in E[R] beside the pending crypto values (2.0 / 3.5 / 4.5 bp), and whether to peg TradFi off-hours at all
- **What a null teaches:** TradFi pegs at the touch are cheap (tight index-ETF books); keep 1.3 bp for TradFi

#### COST-SESS (secondary; rank 6; raw C03; kind: trait): Per-symbol cost is one trait across sessions: per-symbol taker slip ranks in Asia hours equal those in US hours (crypto) and cash vs off-hours ranks agree (TradFi), so one per-symbol override needs no session term

- **H0 / H1:** Spearman < 0.5, or its bootstrap 10th percentile <= 0.3 / Spearman >= 0.5 with a 10th percentile above 0.3 (H-TRT-PEG's rule), crypto and TradFi arms (Holm), in both parts
- **Target:** Per-symbol mean taker slip at tier notional
- **Conditioner / event:** Crypto: 00-08 vs 13-21 UTC; TradFi: cash vs off-hours (costaud.premise.session_of)
- **Exact live comparator (file:line; the premise step reproduces it before registering):** config/fees.yaml:25 (symbols: {}); crates/at-risk/src/fees.rs:90-101 (class or symbol, no session term); src/ai_trader/research/costaud/premise.py session_of
- **Horizon / universe:** One month / Crypto symbol-tiers and TradFi perps with >= 100 decisions per session-part
- **Data path:** data/research/costaud/meas/full/taker (symbol, t, tier, slip). No flow_3s read
- **Test and inference:** Spearman with a symbol bootstrap (2,000)
- **Segments or internal split:** Clean holdout only: Part A November, Part B December
- **Family (ledger):** TRAIT -> FORECAST
- **Cost break-even:** the cost itself
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'persistent per-asset trait' 0.15 -> **0.150**. V 2, F 0.95, L 1 -> EIV **0.305** (uncapped 0.400).
- **MDE (one-sided 5 %, power 80 %):** Crypto about 100 symbols: SE about 0.08; TradFi 37: SE about 0.15. Judged power 0.7
- **Look-ahead risks:** Disjoint session blocks; no tuning
- **Novelty (closest ids):** COSTAUD's 'TradFi cost belongs to the symbol, not the session' was a level statement; COSTTRT tested months, not sessions
- **Decision it changes:** Whether the per-symbol override table needs a session dimension (TradFi off-hours especially)
- **What a null teaches:** Costs rank differently by session: a symbol x session (or tier x session) table

#### REP-TAKF (secondary; rank 7; raw C02; kind: replication): Forward replication of H-TRT-TAKSLIP and H-TRT-TFSLIP on January 2027: December per-symbol taker slip ranks persist and the December per-symbol mean beats the tier mean for January

- **H0 / H1:** Spearman(Dec, Jan) < 0.5 or its 10th percentile <= 0.3; or MAE ratio >= 0.8 / Spearman >= 0.5 with a 10th percentile above 0.3 and MAE(Dec per-symbol) / MAE(tier mean) < 0.8; crypto primary, TradFi arm (Holm)
- **Target:** Per-symbol mean taker slip at tier notional
- **Conditioner / event:** December rank and level
- **Exact live comparator (file:line; the premise step reproduces it before registering):** config/fees.yaml:18, :25; crates/at-risk/src/fees.rs:28-31, :90-101 (a symbol override beats the class)
- **Horizon / universe:** One month / Crypto symbol-tiers (and TradFi perps) with >= 200 decisions in each month
- **Data path:** January 2027 flow_1m through MEC-C1M's proxy if it passes; otherwise a daily c3 extraction of January flow_3s (as REP-PEGF)
- **Test and inference:** Spearman with a symbol bootstrap; paired MAE; frozen code, one read on or after 2027-02-05
- **Segments or internal split:** Forward only (new month)
- **Family (ledger):** TRAIT -> FORECAST
- **Cost break-even:** the cost itself
- **Prior (charter v3):** analyst 0.75 / 3 = 0.250, cap 'replication of a strict survivor' 0.20 -> **0.200**. V 2, F 0.7, L 1 -> EIV **0.300** (uncapped 0.370).
- **MDE (one-sided 5 %, power 80 %):** About 100 crypto symbols: SE about 0.08; 37 TradFi: 0.15. Judged power 0.85 (crypto)
- **Look-ahead risks:** Frozen code; tiers from the previous day; no parameter chosen on January
- **Novelty (closest ids):** H-TRT-TAKSLIP (Nov -> Dec 0.97), H-TRT-TFSLIP (0.99). REP-PEGF (REPL-2b) covers the peg only
- **Decision it changes:** Apply per-symbol slippage overrides with a monthly refresh (COSTTRT's pending recommendation), confirmed on a new month
- **What a null teaches:** December (Christmas) ranks do not carry; tier values only

#### AUD-PEGT (secondary; rank 12; raw E14; kind: mechanical): The peg measurements the desk uses are anchored at the 4h close, but entries are posted 9-39 minutes later: at the actual decision times the 15-minute fill rate is >= 3 points lower, or the cost >= 0.5 bp higher

- **H0 / H1:** Fill-rate difference < 3 points and cost difference < 0.5 bp / Either difference exceeds its bar (one-sided, Holm over two), paired by (symbol, 4h close), in both parts
- **Target:** 15-minute peg fill rate and cost (COSTAUD definition)
- **Conditioner / event:** Anchor: the 4h close vs the recorded session as_of (192 sessions) and synthetic offsets +9 and +39 min at every 4h close
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/agent/trend_sleeves.py:394-395 (stream peg window [4h close, +15 min)), :85, :541-545 (peg alert); config/risk.yaml:26-29; D-PKT-2's recorded slot times (0h38, 4h33, 8h33, 12h26, 16h29, 20h30)
- **Horizon / universe:** 15 minutes / Universe L
- **Data path:** COSTAUD c3 cache (3 s, Nov-Dec, 4.2 GB, outside the lake, persists); data/sessions/S2026*/session.json as_of times
- **Test and inference:** Paired differences with a symbol x day two-way clustered bootstrap
- **Segments or internal split:** Clean holdout only: Part A November, Part B December
- **Family (ledger):** execution -> TREND_OVERLAY
- **Cost break-even:** the cost itself
- **Prior (charter v3):** analyst 0.40 / 3 = 0.133, cap 'mechanical measurement' 0.10 -> **0.100**. V 2, F 0.85, L 1 -> EIV **0.190** (uncapped 0.246).
- **MDE (one-sided 5 %, power 80 %):** About 23 coins x 6 closes x 50 days = 7,000 pairs: SE of the fill-rate difference about 0.004, cost about 0.1 bp. Power is not the risk; the effect's existence is. Judged power 0.6
- **Look-ahead risks:** Same symbols and days; offsets fixed a priori
- **Novelty (closest ids):** D-EXE-14 (window timing, code reading), D-PEG-1 (pooling), COSTAUD / COSTTRT (close-anchored). Nobody measured the peg at the real posting time
- **Decision it changes:** Re-anchor the stream peg check and the peg-slip budget at the real posting time, or move trend sessions to close + 5 min
- **What a null teaches:** The 9-39 minute lag does not matter for pegs

#### REP-COST-SPOT (secondary; rank 15; raw C06; kind: trait): Replication of H-TRT-TAKSLIP and H-AUD-SLIPT-P on Bybit spot (20 Tier A spot pairs): per-coin spot taker slip persists Nov -> Dec, and spot pegs cost more than 1.3 bp

- **H0 / H1:** Spearman < 0.5 or its 10th percentile <= 0.3 / Trait rule passes; peg arm (Holm): mean peg cost > 1.3 bp, both parts
- **Target:** Per-coin spot taker slip and peg cost (COSTAUD definitions)
- **Conditioner / event:** none
- **Exact live comparator (file:line; the premise step reproduces it before registering):** config/risk.yaml:26-29 (peg slip 1.3, no spot class); config/fees.yaml spot class
- **Horizon / universe:** One month / flow_3s spot pairs (BTC, ETH + 18 Tier A)
- **Data path:** lake flow_3s spot 2026-11-07..12-29 (about 50 MB a day); run before the budget pruning reaches November
- **Test and inference:** Spearman with a coin bootstrap; two-way clustered mean
- **Segments or internal split:** Clean holdout only: Part A November, Part B December
- **Family (ledger):** TRAIT -> FORECAST
- **Cost break-even:** the cost itself
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'persistent per-asset trait' 0.15 -> **0.150**. V 1, F 0.85, L 1 -> EIV **0.147** (uncapped 0.190).
- **MDE (one-sided 5 %, power 80 %):** 20 coins: Spearman SE about 0.18, so only rho >= 0.8 passes. Judged power 0.6
- **Look-ahead risks:** Disjoint months
- **Novelty (closest ids):** COSTAUD / COSTTRT (linear perps only)
- **Decision it changes:** Spot legs of the server package (H-F3 spot-vs-perp) and spot hedges; nothing live today
- **What a null teaches:** Spot costs are not persistent at 20 coins

#### AUD-LATCOST (secondary; rank 19; raw E25; kind: mechanical): The 1-1.5 h lag between a trend signal's 4h close and the entry is free: the mean signed log move from the close to the entry time, in the signal's direction and sigma units, lies within +-0.02 sigma (TOST)

- **H0 / H1:** |mean| >= 0.02 sigma_4h / Both TOST one-sided tests reject at 5 %, in both segments; arms: +38 min (decision) and the next 1h open (paper fill)
- **Target:** ln(P_entry / P_close) x sign(signal) / sigma_4h
- **Conditioner / event:** Trend entries of spec A and spec B recomputed from frozen code
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/agent/decision.py:64 (SLOT_HOURS), :926 (entry = last completed 1h close at as_of); crates/atx/src/exec_intents.rs:105-108 (paper fill at effective_ts, next open)
- **Horizon / universe:** 38-90 minutes / Universe L
- **Data path:** lake 1h / 4h bars 2021-2026; trend_zoo / tsmom30 frozen code
- **Test and inference:** TOST with day-clustered SEs
- **Segments or internal split:** IS 2021-07..2026-06; HO 2026-07..2026-12
- **Family (ledger):** execution -> TREND_OVERLAY
- **Cost break-even:** the cost itself
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'mechanical measurement' 0.10 -> **0.100**. V 1, F 0.9, L 1 -> EIV **0.110** (uncapped 0.200).
- **MDE (one-sided 5 %, power 80 %):** About 4,000 IS entries (D-KILL-1: 2,170 for spec A); sd about 0.6 sigma_4h, SE about 0.01: TOST at +-0.02 passes if the true |mean| < 0.004. HO about 300 entries: SE 0.035 (HO underpowered: IP-1 later read)
- **Look-ahead risks:** Signals from completed bars; entry prices strictly later
- **Novelty (closest ids):** MICRO (spreads at :00-:02 only); EXEC-V1C (fills, not timing). An equivalence claim, so a pass keeps the schedule
- **Decision it changes:** Keep the :09 / :39 cycle (pass) or move trend entries to the close (fail)
- **What a null teaches:** Latency has a measurable cost (or benefit): re-time the sessions

### 6.3 D3X

Candidates: 4; summed EIV 0.87; prior sum 0.65; programme EIV 0.60 (0.60 uncapped); primary **REP-D3PX-BN**.

The D3 jump gate beyond the set GATEAUD and REPL-2 tested: the fallback path (BTC's state applied to every non-pool symbol, crates/at-risk/src/live.rs:449-452), the Bybit proxy entries, the stale-flow fail-safe's cost, and other venues.

#### REP-D3PX-BN (PRIMARY; rank 3; raw R01; kind: replication): Replication of H-AUD-D3 / H-REP-D3SE-BN on the live gate's fallback path: on Binance 1m klines of about 160 non-pool perps, 5m bins when BTC's frozen M4b + M5 state is elevated carry >= 1.543x the coin's baseline jump rate

- **H0 / H1:** R_el <= 1 / lb95 > 1 and R_el >= 1.543 in both segments; pre-stated smaller than the pool's 4.8x / 4.2x (about 2x). Secondaries (Holm): by liquidity tercile; realised / predicted lambda. 2021 robustness arm reported (a year REPL-2 never used)
- **Target:** Lee-Mykland 5m jumps on the alt (|r / f| / sigma_bv > 4.3046) from Binance 1m klines; REPL-2's filler-bar rule
- **Conditioner / event:** BTC's state from the frozen M4b / M5 terms on Binance BTCUSDT; liquidation term 0 (no Binance liquidations: disclosed)
- **Exact live comparator (file:line; the premise step reproduces it before registering):** crates/at-risk/src/live.rs:449-452 (gate_check: no own entry -> GATE_FALLBACK_SYMBOL BTCUSDT); src/ai_trader/live/gates.py:88 (PROXY), :543-553 (proxy entries = BTC self / release + own liquidations), :76-84 (M4B_THETA, THRESHOLD 1.5429, LM_THR_5M 4.3046), :636
- **Horizon / universe:** 5 minutes / Binance USDT-M perps in relx not in gates.POOL (about 160)
- **Data path:** data/research/relx/binance_klines_1m (180 perps, 2021-01..2026-12-19, 3.0 GB, streamed per symbol-year); data/research/news/events/events.parquet
- **Test and inference:** Pooled ratio estimator, episode-day bootstrap (2,000), one-sided; per-coin descriptive
- **Segments or internal split:** IS 2022-01-01..2026-06-30; HO 2026-07-01..2026-12-19 (REPL-2's split)
- **Family (ledger):** jumps -> FORECAST
- **Cost break-even:** n/a (gate calibration)
- **Prior (charter v3):** analyst 0.55 / 3 = 0.183, cap 'replication of a strict survivor' 0.20 -> **0.183**. V 2, F 0.8, L 2 -> EIV **0.333** (uncapped 0.333).
- **MDE (one-sided 5 %, power 80 %):** 160 coins x 4.5 years: ln-ratio SE about 0.02 IS, 0.05 HO. Transfer (idiosyncratic alt jumps) is the risk, not power. Judged power 0.7
- **Look-ahead risks:** Frozen parameters; vbar expanding; hour-of-day factor from past days; releases from the pre-published schedule; filler bars dropped in the premise
- **Novelty (closest ids):** H-REP-D3SE-BN (19 pool coins, each with its own state), H-AUD-D3 (Bybit pool). The fallback (BTC's state applied to a non-pool coin) is what the live engine does for every non-pool entry, and it was never tested
- **Decision it changes:** Keep the BTC fallback for non-pool entries, give non-pool coins their own state, or drop the gate for them (a gate change: desk / user)
- **What a null teaches:** BTC's elevated state does not mark alt jumps; the fallback forces >= 2 sigma stops on non-pool entries for nothing, or misses their own jumps

#### AUD-D3PX (secondary; rank 8; raw R02; kind: audit): Audit of the live gate's proxy entries on Bybit: for non-pool linear perps with liquidation prints, 5m bins marked elevated (BTC self / release + own liquidation term) carry >= 1.543x the baseline jump rate

- **H0 / H1:** R_el <= 1 / lb95 > 1 and R_el >= 1.543 in both internal parts
- **Target:** Lee-Mykland 5m jumps from lake flow_1m closes (validity rule from the premise: flow_1m must carry the gate's n3 >= 17 field or an equivalent)
- **Conditioner / event:** gates.replay proxy state (frozen live code)
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/live/gates.py:543-553 (source 'proxy:BTCUSDT+own_liq'), :653 (replay); crates/at-risk/src/live.rs:449-452
- **Horizon / universe:** 5 minutes / Non-pool Bybit linear perps with liquidation prints (premise count; the stream carries about 220 symbols)
- **Data path:** lake flow_1m linear 2026-11-07..12-28 (persistent); lake liquidations; gates replay
- **Test and inference:** Pooled ratio, episode-day bootstrap, one-sided
- **Segments or internal split:** Clean holdout only: Part A 11-07..12-03, Part B 12-04..12-28 (premise: >= 100 elevated-bin jumps per part)
- **Family (ledger):** jumps -> FORECAST
- **Cost break-even:** n/a
- **Prior (charter v3):** analyst 0.50 / 3 = 0.167, cap 'desk-number audit' 0.30 -> **0.167**. V 2, F 0.75, L 2 -> EIV **0.290** (uncapped 0.290).
- **MDE (one-sided 5 %, power 80 %):** About 100-150 symbols x 51 days; the elevated share is unknown until the premise pilot. Judged power 0.5
- **Look-ahead risks:** Frozen replay; liquidation quantiles trailing
- **Novelty (closest ids):** GATEAUD (pool only), D-D3-1 (fail-safe share, pool). The proxy path the gate writes for non-pool symbols is unaudited
- **Decision it changes:** As REP-D3PX-BN, on the live venue and with the own-liquidation term
- **What a null teaches:** The proxy state is noise on Bybit non-pool perps

#### AUD-D3FS (secondary; rank 16; raw R05; kind: audit): Minutes the D3 gate marks elevated only through the stale-flow fail-safe carry no excess jump risk: the jump rate in fail-safe hours is <= 1.2x baseline

- **H0 / H1:** Rate ratio > 1.2 / ub95 of the rate ratio <= 1.2 (one-sided), both parts
- **Target:** Lee-Mykland 1h jumps on lake bars collected by the REST updater (independent of the flow collector)
- **Conditioner / event:** Fail-safe-only elevated state from gates.replay (D-D3-1: 29.1 % of pool minutes)
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/live/gates.py:91 (FLOW_STALE_MS 20 min), docstring :41-44; crates/at-risk/src/live.rs GATE_MIN_STOP_SIGMA (stops >= 2 sigma when elevated)
- **Horizon / universe:** 1 hour / Universe L
- **Data path:** lake bars 1h last 2026-11-07..12-28; D-D3-1's per-minute replay states (data/research/dchk5)
- **Test and inference:** Rate ratio with a day-clustered bootstrap
- **Segments or internal split:** Clean holdout only: Part A November, Part B December
- **Family (ledger):** jumps -> FORECAST
- **Cost break-even:** n/a
- **Prior (charter v3):** analyst 0.50 / 3 = 0.167, cap 'desk-number audit' 0.30 -> **0.167**. V 1, F 0.7, L 1 -> EIV **0.137** (uncapped 0.137).
- **MDE (one-sided 5 %, power 80 %):** About 8,000 fail-safe pool-hours and about 80 jumps: ln-ratio SE about 0.15; the 1.2 bound passes only if the true ratio is near 0.85. Judged power 0.4
- **Look-ahead risks:** Replay states as of each minute
- **Novelty (closest ids):** D-D3-1 (sizes the fail-safe: 66.9 % of elevated minutes) but not its cost
- **Decision it changes:** Keep the fail-safe as is, or let stale flow mark 'unknown' with a smaller stop floor; and how much collector uptime is worth
- **What a null teaches:** Outages coincide with risk, or 1h bars are too coarse to tell

#### REP-D3SE-XV (secondary; rank 18; raw R04; kind: replication): Replication of H-AUD-D3 across venues: bins the live gate marks elevated (Bybit inputs) carry >= 1.543x baseline 5m jumps in Hyperliquid and OKX mids

- **H0 / H1:** R_el <= 1 / lb95 > 1 and R_el >= 1.543 in both parts, Hyperliquid primary, OKX arm
- **Target:** Lee-Mykland 5m jumps from the per-minute venue mids (minute sampling noise disclosed)
- **Conditioner / event:** gates replay state (pool coins own; ZEC / KAVA / SOPH / RARE via the BTC fallback)
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/live/gates.py:76-84, :543-553
- **Horizon / universe:** 5 minutes / The 11 xvenue symbols (BTC, ETH, SOL, XRP, DOGE, SUI, ZEC, HYPE, KAVA, SOPH, RARE)
- **Data path:** data/journal/xvenue (2026-11-15..12-29, 44 day files, 2.2 GB; venues by, bn, bs, hl, cb, ok, up, db; hl in every line, ok in about 73 %)
- **Test and inference:** Pooled ratio, day bootstrap
- **Segments or internal split:** Clean holdout only: internal split by date
- **Family (ledger):** jumps -> FORECAST
- **Cost break-even:** n/a
- **Prior (charter v3):** analyst 0.40 / 3 = 0.133, cap 'replication of a strict survivor' 0.20 -> **0.133**. V 1, F 0.7, L 1 -> EIV **0.113** (uncapped 0.113).
- **MDE (one-sided 5 %, power 80 %):** 11 coins x 44 days: few jumps per part; judged power 0.4
- **Look-ahead risks:** As issued
- **Novelty (closest ids):** H-REP-D3SE-BN (Binance klines). No venue other than Bybit and Binance has been tested
- **Decision it changes:** Whether a server package on another venue can reuse the Bybit-fed gate
- **What a null teaches:** The gate is venue-specific

### 6.4 XVREP

Candidates: 3; summed EIV 0.41; prior sum 0.47; programme EIV 0.29 (0.30 uncapped); primary **REP-FREAD-TF**.

Desk read-outs replicated on venues or asset classes the original audits did not use. Low decision value today (portability for the server package, TradFi cost lines); kept because they are cheap.

#### REP-FREAD-TF (PRIMARY; rank 13; raw X01; kind: replication): Replication of H-AUD-FREAD on Bybit TradFi perps (void if READAUD's 32,168 origins already include them): at trailing-90-day decile extremes the payer's realised 7 d funding is at most 0.8 of the last-print run-rate

- **H0 / H1:** Median ln(realised 7 d / run-rate) >= ln 0.8 / Median < ln 0.8, one-sided, in both segments (clean internal split if TradFi history starts after 2026-06); 24 h arm (Holm)
- **Target:** Signed payer funding over the next 7 d (24 h) vs xs.annualise(last, interval) / 365 x 7
- **Conditioner / event:** Last print in its trailing-90-day top / bottom decile; interval switches within +-7 d excluded
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/desk/xs.py:187 (annualise), :201-231 (funding_stats ann_pct_last), :43, :193 (decay_24h_pct)
- **Horizon / universe:** 7 d (24 h) / Bybit stock / ETF / commodity / FX perps with funding history (premise count)
- **Data path:** lake funding venue=bybit for TradFi symbols (premise: symbols, history start, settlement cadence)
- **Test and inference:** Median ln ratio, week-clustered bootstrap, one-sided
- **Segments or internal split:** IS to 2026-06-30 if history allows, HO 2026-07-01..2026-12-28; otherwise clean internal split
- **Family (ledger):** DESKAUD -> FORECAST
- **Cost break-even:** n/a
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'replication of a strict survivor' 0.20 -> **0.200**. V 1, F 0.75, L 1 -> EIV **0.170** (uncapped 0.170).
- **MDE (one-sided 5 %, power 80 %):** About 60 TradFi perps x about 1 year; perhaps 5,000 extreme origins: SE about 0.05 against READAUD's ln 0.17 effect. History length is the risk. Judged power 0.6
- **Look-ahead risks:** Calc_ts semantics as REPL's premise
- **Novelty (closest ids):** H-AUD-FREAD (crypto, all Bybit perps), REP-FREAD-BN (Binance, running)
- **Decision it changes:** The TradFi cost lines in xs (run-rate label, decay line); the desk trades TradFi perps live
- **What a null teaches:** TradFi funding is persistent (index-linked basis); the run-rate is a fair cost there

#### REP-FREAD-XV (secondary; rank 17; raw X02; kind: replication): Replication of H-AUD-FREAD-24H on OKX and Hyperliquid (xvenue tape): at a venue's extreme prints the realised 24 h funding is at most 0.8 of the last-print run-rate

- **H0 / H1:** Median ln(realised 24 h / run-rate) >= ln 0.8 / Median < ln 0.8 in both parts, Hyperliquid and OKX (Holm)
- **Target:** Funding at the venue's settlement minutes over the next 24 h (OKX 8 h, Hyperliquid hourly)
- **Conditioner / event:** Top / bottom decile of the coin's own |rate| within the 44-day window (deviation from 90 days, disclosed)
- **Exact live comparator (file:line; the premise step reproduces it before registering):** src/ai_trader/desk/xs.py:187, :201-231
- **Horizon / universe:** 24 h / The 11 xvenue symbols
- **Data path:** data/journal/xvenue (2026-11-15..12-29)
- **Test and inference:** Median ln ratio, day bootstrap
- **Segments or internal split:** Clean holdout only: internal split by date
- **Family (ledger):** DESKAUD -> FORECAST
- **Cost break-even:** n/a
- **Prior (charter v3):** analyst 0.50 / 3 = 0.167, cap 'replication of a strict survivor' 0.20 -> **0.167**. V 1, F 0.7, L 1 -> EIV **0.137** (uncapped 0.137).
- **MDE (one-sided 5 %, power 80 %):** 11 coins x 44 days x 2 venues: a few hundred extreme origins; SE about 0.15. Judged power 0.4
- **Look-ahead risks:** Settlement prints after the origin
- **Novelty (closest ids):** H-AUD-FREAD (Bybit), REP-FREAD-BN (Binance, running). OKX and Hyperliquid have no funding history on disk; the tape is the only source
- **Decision it changes:** Venue portability of the cost label for the server package
- **What a null teaches:** The overstatement is a Bybit / Binance property, or 44 days is too short

#### MEC-TPWICK (secondary; rank 20; raw X03; kind: mechanical): Take-profits trigger on LastPrice: TP-distance crossings by last that mark does not confirm in the same hour revert at least 10 points more often by the next 1h close than crossings both prices make

- **H0 / H1:** Delta = P(back inside at +1h | last-only) - P(back inside | both) <= 0 / Delta > 0 with lb95 above 0.10 in both parts
- **Target:** Close back inside the TP level at +1h
- **Conditioner / event:** Crossing type on READAUD's frozen MEC-MARK units (TP at rr x stop distance, rr 2 and 3)
- **Exact live comparator (file:line; the premise step reproduces it before registering):** config/settings.yaml:16-17 (stop MarkPrice, tp LastPrice); config/risk.yaml:101
- **Horizon / universe:** 1 h / Crypto perps with lake mark and last 1h bars (92, mark from 2026-10-01)
- **Data path:** lake bars 1h last and mark
- **Test and inference:** Difference of proportions, day-clustered
- **Segments or internal split:** Clean holdout only: Part A Oct-Nov, Part B Dec
- **Family (ledger):** execution -> TREND_OVERLAY
- **Cost break-even:** n/a
- **Prior (charter v3):** analyst 0.40 / 3 = 0.133, cap 'mechanical measurement' 0.10 -> **0.100**. V 1, F 0.85, L 1 -> EIV **0.105** (uncapped 0.133).
- **MDE (one-sided 5 %, power 80 %):** Similar counts to MEC-WICK (about 1,500 last-only crossings in Part B): SE about 0.015. Judged power 0.8
- **Look-ahead risks:** Hour bars give a lower bound of minute disagreement
- **Novelty (closest ids):** MEC-WICK (running, stop side), H-MEC-MARK. The TP side of the asymmetric trigger design was never measured
- **Decision it changes:** Keep TPs on LastPrice (they capture wicks) or move them to mark; a live order parameter (user)
- **What a null teaches:** Last-only TP crossings are not wicks; the asymmetry neither helps nor hurts

## 7. Exact consistency checks (D-ids; no prior, no trial count)

Each check is deterministic. The 'Evidence in hand' column shows what code reading and the pilot already found. **Likely bug** means the evidence already shows a mismatch that the check only has to confirm and size. ✔ marks a claim that was confirmed by hand in this round. The other file:line references come from code reading by the sub-agents.

### 7a. Execution path (intent → engine → order → fill → journal → scorecard)

| id | what is checked (file:line, both sides) | evidence in hand | decision / reads touched | likely bug? |
|---|---|---|---|---|
| **D-EXE-3** ✔ | atx live watchdog `self.jw("time_stop", …)?` (crates/atx/src/live.rs:2096) vs EVENT_TYPES (crates/atx/src/exec.rs:149-164: no `time_stop`); Journal::write ensures the type is listed | `time_stop` is absent from the list (checked). No time_stop.jsonl exists under data/journal/live | Add the event type, or don't `?` on the journal write. It is a tool-version change. Count the trades in data/live/state.json with time_stop_ms that passed their stop time unclosed. Touches the H-LT1 plan exits | **yes** |
| **D-EXE-2** ✔ | Scorecard 'ai' = id in submitted `ids` (agent/scorecard.py:183) vs engine-accepted ids (agent/decision.py:1009-1013); n_ai toward the 60-trade read (scorecard.py:248, :262) | S20261226-1610: tsm-ETHU and tsm-XRPU were rejected (max_positions_per_cluster), then retaken and filled at S20261227-0809. That is 2 of the 8 AI ids, counted twice at different entries | Use `accepted`. Re-count n_ai and the paired difference. Touches **H-AI1 / H-AI2** | **yes** |
| **D-EXE-5** ✔ | `atx live status` with a read-only venue still journals 'closed' events and exit fills in reconcile (atx live.rs:860-923, not gated by `write`), but state is only saved when writable (:1175-1182) | 72,140 'closed' lines in data/journal/live/*/position_update.jsonl for 12 unique trades (36,020 each for two of them). Root cause of DCHK-5's fill.jsonl bloat | Gate the reconcile journaling on `write`. live_scorecard.py:103-107 doesn't dedupe fills by exec_id, so make it do so. H-LT1 / H-LT2 are unaffected today (last line per trade) | **yes** |
| **D-EXE-1** | Entry and size use the last completed 1h close at as_of (agent/session.py:277, agent/decision.py:926). risk_usd and the sigma-cap check use it (at-risk intent.rs:566-606, :624-655). The fill is the **next** 1h open ± 1.3 bp (at-exec paper.rs:513-529). r_multiple = pnl / planned risk_usd (paper.rs:476). risk.yaml:22-24 says the re-peg window lies inside the first bar | Decision-to-fill drift on the 6 paper entries: +33, +68, +29, +5, −51, −10 bp. BTC 11-16 was planned at 3.956σ but sat 4.48σ from its fill, past the 4.0 cap. stop_posterior.py:249 measures stops from the fill | Re-size at the fill, or price the decision at the next open. Size the effect over all 2,387 recorded candidates (share of stops past the cap at the fill). Touches **H-STOP1**, H-WS16-15 book sum R and R-EXE-2 | likely |
| AUD-EXE-4 | Exit attribution: reconcile (atx live.rs:877-896) vs the journal. Bot closes go through close_qty with a `lsb-x-` link and a journaled `reduce_only_close` | 8 of 11 closed live trades have exit_kind 'CreateByClosing'. order.jsonl has 0 `reduce_only_close`, and no matching manual_action exists (9 in total) | **A question for the user.** Were these app closes? If so, the manual-action log rule was missed. Touches H-LT1, H-LT2(c) | likely (unlogged manual exits) |
| D-EXE-6 | Scorecard stop = −1 − cost_r with no gap (scorecard.py:92-93, :111-112) vs paper book and stream filling gaps at the open (paper.rs:577-580; trend_sleeves.py:355-357) | shk-ETHU: paper −1.284 R vs scorecard about −1.095 R | Count gap-throughs among scorecard candidates on lake 1h bars. Touches H-AI1 / H-AI2 (paired, so mostly cancels) and the RULE mean vs PRIOR_NET_R | likely |
| D-EXE-7 | Scorecard entry at the candidate price, scoring the bar that is forming at as_of, exits at the 4h close (scorecard.py:90, :95-96, :107) vs paper fill at effective_ts = next open (exec_intents.rs:105-108, :184-185), exit at the open after the next prepare (decision.py:396-397) | Code reading | Size scorecard R vs paper r_multiple on the accepted AI ids. Touches H-AI1 / H-AI2 | likely |
| D-EXE-13 | R unit: the scorecard divides by abs(entry − stop) only (scorecard.py:87-98, :104-116). at-risk, paper, net_r and live all divide by abs(entry − stop) + entry × round trip (intent.rs:603-606; paper.rs:476; trend_sleeves.py:304-310; at-risk live.rs:598-600) | cost_r 0.017-0.020 for trend, 0.095 for shock | One R definition everywhere, or a label | yes (about 2 %) |
| D-EXE-8 | The 'RULE (sleeves, no Claude)' arm is cut by the AI book's own blocks: 'family at the engine cap' / 'symbol already in the paper book' (decision.py:557-561; scorecard.py:205, :248) | 416 + 90 of 2,396 candidates carry those blocks | Relabel RULE as 'feasible set given the AI book'. Touches H-AI1 / H-AI2 | label |
| D-EXE-9 | The re-entry block looks at the same strategy only (trend_sleeves.py:251; bookv1_sleeve.py:87). The RULE dedupe runs after the blocked filter (scorecard.py:205) | After a trend_zoo_ew stop, bookv1_specA (the same spec-A bet) can re-enter at once. DUPLICATE_OF is a label only. No case has happened yet | A shared re-entry block per bet | likely (latent) |
| D-EXE-10 | Stream stop STOP_K 4.0 fixed (trend_sleeves.py:314, :351, :480) vs the book's stop_k(cap) = min(4, 0.99 × cap) (:237-239; session.py:238; bookv1_sleeve.py:67) | stop_cap.json 3.9699 → book 3.930σ; stream 4.0σ (about 1.8 % wider). The gap grows if the weekly posterior moves | Use one stop rule in the stream and the book. Touches **H-WS16-15** | likely |
| D-EXE-11 | Live r_net = realised / planned risk_to_stop_usd for the decided qty (atx live.rs:1583, :915), never rescaled for partial fills or chase shrink (:1763-1770, :1871-1874) | 12030030408deb: qty 4.0, filled 3.9 → r_net 0.685 vs 0.702 on a filled basis | Rescale on fills. Touches H-LT1 | likely (small) |
| D-EXE-12 | live_small `max_loss_usd` 'worst case at the stop' (at-risk live.rs:608-610, :930; risk.yaml:61) is not a worst case for gaps. The daily loss budget sums it (:935-937) | TSLA 1204084320b336: stop 399.88, exit 394.6, realised −1.647 USD vs max_loss 1.403 (−1.35 R). The 2 USD cap held | Relabel it as 'budgeted loss incl. slip'. Any buffer is the user's call (hard limit) | label |
| D-EXE-14 | Stream peg check window [4h close, +15 min) (trend_sleeves.py:394-395) vs real posting at close + 9-39 min (D-PKT-2) and paper fills at close + 1 h | Code reading | Measured by AUD-PEGT | likely |
| D-EXE-15 | The scorecard's AI arm resolves by stop / signal only and ignores Claude's early `close` decisions (scorecard.py:172-181 vs decision.py:941-950) | No close decision yet | Resolve AI trades at Claude's close | latent |
| D-EXE-16 | Paper fills are journaled twice: Rust exec-intents (exec_intents.rs:488-490) and Python prepare (decision.py:601-602) | data/journal/2026-12-27/fill.jsonl: 2 rows for c3a9c406 | Pick one writer. Affects journal-based paper counts | yes (low) |
| D-EXE-17 | 'Trades per day' means three things. Paper counts accepted orders, including later cancels, dated by effective_ts (exec_intents.rs:244, :280-282). Live counts attempts, including leverage_not_set (atx live.rs:1595, :1602-1612). Propose counts successful submits (exec.rs:506) | Code reading | One definition for the 20 / day limit audits | unknown (low) |
| D-EXE-18 | H-LT2(a)'s fill rate counts chase_limit / stop_breached / leverage / place_error / kill as model misses (live_scorecard.py:186-188). The paper model always fills, except gap cancels before the fill | entry_done reasons: 14 filled, 1 chase_limit | Separate venue misses from engine refusals. Touches H-LT2 | low |
| D-EXE-19 | Cost constants are duplicated: risk.yaml costs (session.py:93-99; scorecard.py:57; trend_sleeves.py:296-301; at-risk lib.rs:87-94) vs fees.yaml classes (intent.rs:588, PaperBook, live) | Matched today (2.0 / 5.5 / 2.0, peg 1.3). Python has no TradFi class | One source. COSTTRT's per-symbol overrides would split them | no (latent) |
| D-EXE-20 | at-exec/src/lib.rs:4 says the legacy PaperBroker is 'used for the paired baselines'. It is test-only (paper.rs:109-161: targets at a favourable gapped open, limit fills on touch). The PaperBook's intrabar rules (paper.rs:321-330, :559-587) follow the protocol (worst case) | Code reading | Fix the doc line | no (doc) |
| D-EXE-21 | positions.json unrealised_r leaves out the entry fee and exit costs (exec_intents.rs:438-439; paper.rs:591-594), while closed R and the stream R_mark are net. Claude sees it in the packet | Code reading | Label it 'gross' or net it | low |
| D-EXE-22 | Paper outputs are not atomic: jsonl appends (exec_intents.rs:426-430) happen before state.json (:444). A crash in between duplicates fills / trades on re-run | Code reading | Use core/atomic.py's run lock and write order. Touches H-STOP1 (reads trades.jsonl) | unknown |
| D-EXE-23 | Live min-lot sizing (at-risk live.rs:909-926): when the target qty is below the minimum lot, the engine takes the minimum lot if max_loss ≤ 2 USD, so risk_to_stop differs from the target | risk_to_stop_usd ranges 0.78-1.30 USD on small-lot entries | Share of live intents with min_lot_used, and the spread of USD risk per R. Descriptive: R is per-trade, so H-LT1 is fine, but USD aggregates are not R aggregates | no (descriptive) |

### 7b. Live models

| id | what is checked (file:line) | evidence in hand | decision / reads touched | likely bug? |
|---|---|---|---|---|
| **D-MR-3** ✔ | research/biases.py:300-326 `result_items`: each results row becomes an item for every rule citing its hypothesis, with no unit matching | H-STRESS0 has 46 'pooled' rows (one per stress unit; checked: 46 in HEAD), and all 46 reach each of 14 rules (R-AVOID-1, R-EXE-3, R-FLOW-2, R-MAP-3..6, R-PX-1..3, R-STRESS-1..4). Those rules show n_eff 16.5-47.9 and P(claim) 0.997-1.000 (history.jsonl 2026-12-29 09:05), against n_eff about 1-4 elsewhere. 152 (id, segment) keys repeat (294 extra rows of 4,206) | One item per (hypothesis, segment), or unit-matched rows. **biases.v1 is pinned by H-DCAL-4 (start 2027-01-01).** The desk must decide before then: fix and re-register DCAL-4's pins, or read DCAL-4 on the known-inflated ledger. Size it with D-MR-9 | **yes** |
| **D-MR-6** ✔ | The packet's BTC band = v1 (agent/decision.py:268-296 reads data/journal/live_nn; ACI80, gamma 0.005). v2.1 (config/live_nn_v2.yaml:1, 'parallel shadow') feeds LATEST.md, livedash and H-DCAL-2 only. Also: live_nn_v2.yaml:13 says 'alpha_t < 0 makes the interval infinite', but the code returns the largest window score (live/nn.py:301-302; ml/pnn.py:453) | Code reading (live_line checked) | Audits of 'the desk's band' must target v1 (MRA-NN-2 / -3). Fix the yaml comment | premise / doc |
| D-MR-1 | v2.1 1h: the 90 % band is wider than the 95 % band. Both share base quantiles (live/nn.py:57, BAND 90 / 95 = (q05, q95)) but run independent ACI alpha streams at gamma 0.02 (live/nn_v2.py:340-348) | 8 forecast bars (15 score rows): v21-20261120T03 / T04 and 20261211T16..T21. Alpha_t at T16: 90 % 0.0795 vs 95 % 0.0848. 24h: 0 crossings. v1 not checked | Enforce nesting (shared alpha or a monotone clip): a v2.x version change. Check v1 the same way | yes |
| D-MR-2 | Duplicate live_nn / live_nn_v2 lines from two processes about 2 s apart, mostly Dec 9-17 | v2: 131 duplicated ids, scores 2,075 rows for 1,587 unique (id, horizon). v1: 168 duplicated ids, 2,247 for 1,587. The ACI state is not corrupted. H-DCAL-2 dedupes (dcal2.py:101-109) | Any naive scores reader double-counts Dec 9-17. A dedupe in the scorer; liveness already flags duplicate copies | yes (process) |
| D-MR-4 | biases.py:154-159 `area_of` returns '' for single-dash ids, so H-MS5b and H-SP4 (areas MS / SP in FAST_AREAS) get half-life 180 d and stale 60 d instead of 60 / 30. OF is not in FAST_AREAS | Contradicts biases.py:24 and BIASES.md:3 | Fix with a pinned-code decision (H-DCAL-4) | yes (low) |
| D-MR-5 | The blocked-trade counterfactual window starts at signal_close t0, not at the session as_of, while the entry is at the session price (biases.py:414, :459-471) | 16 of 191 sessions ran more than 15 min off schedule | Pre-entry minutes count toward stop hits, which favours avoid rules. Size it on the vetoes | yes (low) |
| D-MR-7 | NN point-in-time replay: recompute the 19 hourly and 14 daily inputs and the quantiles from today's lake at each logged as_of (live/nn.py:201-213, :249-270; inputs and inputs_hash at live/nn_v2.py:525-535) | 1,067 v1 and 959 v2 lines. Weights match on disk (pt / frozen sha in every line) | max abs diff < 1e-9 on >= 99 % of lines, or a list of revised inputs. Premise for MRA-NN-* and a validity check of H-DCAL-2's sample | unknown |
| D-MR-8 | robust_bc vs its spec: (a) an independent re-implementation from H-V1b's text (hypotheses.yaml:330-337) equals the logged robust_bc (features/vol_models.py:27-84; research/frame.py:76-90); (b) the effective clip is 4 / √b × σ_corrected, not the spec's 4σ; (c) warm-start sensitivity (b has about 1,000 bars of memory: 42 d at 1h, 167 d at 4h, 2.7 y at 1d) by listing age; (d) challenge.py's 500-day window (desk/challenge.py:85) | 18,605 shadow lines | Whether the 4h stop sigma is the validated model. Premise for MRA-SIG-2 | unknown |
| D-MR-9 | The bias ledger state at 2026-12-29 09:05 recomputed with one item per (hypothesis, segment), and with unit-matched H-STRESS rows. Report the change in P(claim), strength and n_eff per rule, and any rank or direction flips | research/hypotheses_results.jsonl, rules.yaml, data/research/biases/history.jsonl (541 lines) | Sizes D-MR-3 for the desk's decision | descriptive |
| D-MR-10 | Bias ledger point-in-time replay of 5 past history lines (H0: equal to 4 dp), and the double forgetting: outcome items decay per day inside outcome_track (biases.py:500) and again in posterior (:528), against the docstring | history.jsonl.corrupt-20261227 and history.replay-20261227.json exist, so pre-12-27 lines may be replays | Whether the ledger history is reproducible and H-DCAL-4's read is valid | unknown |
| D-MR-11 | Trend signal reproduction: spec B from the WS16 formula implemented independently (tanh(ln(c_t / c_{t−180}) / (σ_next √180)); trend_zoo.py:48-71), spec A's ensemble recomputed point in time, and the entry rule (abs(s) >= 0.30, trend_sleeves.py:69) and stop geometry, vs the candidates' sleeve_signal | 2,098 candidates with sleeve_signal and signal_close (tsmom30 1,214, zoo_ew 839, bookv1 45). One sample matched (S20261229-0809 BTC, 3.9302σ) | Whether the paper book and the stream are the tested spec. Note that the 180-bar lookback counts bars, not time | unknown |
| D-MR-12 | The trend_sleeves unconstrained walk vs the research harness (trend_spec.walk / stress.walk_signal), trade for trade, 2025-11-27..2026-12-29 | Code reading | Premise for MRA-TZ-3F; validity of H-WS16-15 / 16 / 17 | unknown |

### 7c. Forward-read infrastructure (section 8 has the per-read table)

| id | what is checked | evidence in hand | decision | likely bug? |
|---|---|---|---|---|
| **D-FWD-1** ✔ | Registry later reads vs the ledger. `ledger.detect_forward_candidates` / `validate` (research/ledger.py:141-160, :279) key on forward wording in titles | 7 registered later reads are absent: H-AUD-D3-L, H-AUD-CAP-L, H-AUD-CORR-L, H-AUD-NU-L, H-AUD-PTP-L, H-TRT-JMP-L (hypotheses.yaml:33118-33180) and H-TRT-JMP2-L (:34123). Their titles say 'Later read'. validate() reports only D-LIVE-1 | Add the 7 entries (dates: D3-L 2027-02-01, window to 03-31; JMP-L 02-07; PTP-L 07-01; NU-L 07-15; CORR-L 08-01; CAP-L 09-06; JMP2-L 07-15, needs a Binance refresh). Make the detector also match 'later read' and 'read once, on or after'. Bookkeeping only; agents don't edit the ledger, so this is the desk's call | **yes** |
| **D-FWD-2** ✔ | H-PROC pins = sha256 of raw file bytes (research/deskcal/common.py:124-126; proc.py:65-66 for scripts/meta_study.py and meta2/common.py; proc.py:181 the registry prefix) | The working tree has CRLF (meta_study.py 1,016 CR lines; meta2/common.py 145), git has LF (0), and core.autocrlf=true. r9f / xvd normalise CRLF and DESKCAL's src_hash uses inspect (newline-normalised); PROC alone doesn't | A server or Linux checkout makes H-PROC-1..4 refuse with unchanged code. Add the two files to .gitattributes `-text`, or note the platform in the ledger. Don't change pinned code without a decision | yes (latent) |
| **D-FWD-3** ✔ | Weekend-MM forward feeds (weekend_mm_runner, not a desk_start loop) | wkmmq/rec last file 2026-12-20 22:30. wkmmr/fwd and wkmmt/fwd hold 12-11 and 12-18 only; mmattr/fwd 2026-12-18.json only. The 12-25 weekend is unrecorded and unscored | Re-arm before Fri 2027-01-01 20:00 ET. Decide, by the registered '8 complete weekends' wording, whether the reads slide one week or score 12-25 from public archives. WKMMQ's own recorder data for 12-25 is lost | **yes (silent)** |
| **D-FWD-4** ✔ | H-MS5b accrual (forward_tests) | n 0 of 10 'free-spread symbol-days' since 2026-11-11. It needs book_100ms recordings that don't exist (META3 gap 13) | Mark it data-blocked in the ledger, or start the recording | **yes (silent)** |
| D-FWD-5 | Decision-layer accrual (H-AI1, H-AI2; H-IC4, H-WS01-9 / 11 not_tracked) | All 145 decisions since 2026-12-27 06:40 were engine-cap skips (DCHK-5), so no new AI takes accrue while 3 trend positions are open. D-EXE-2 inflates n_ai | Project the read date at the current take rate; a user decision whether the cap or the read rule changes | silent stall |
| D-FWD-6 | Overdue reads without a closing row | H-XT-5 / 6 (read 12-12, 0 rows), H-XG-17..19 (12-19, 2 interim rows each), H-WMN-15 (12-21, 0 rows): all 'blocked'. Only H-XT-7 has a data-blocked row | Record data-blocked rows (FEEDFIX did so for XT-7) so the ledger stops carrying them as open | bookkeeping |
| D-FWD-7 | 'running_passive' reads whose data don't accrue on disk | H-REP-FIX5-BN-L, H-REP-TAILX-BN-L, H-REP-FCAP-BN-L, H-TRT-JMP2-L (Binance klines end 12-19, funding 11-23); H-COTR-1L, H-XMAC-1L, H-LEADS1-VI1L / RTYL (re-downloads at the read); H-LIFE-1L, H-FIX-1L, H-L2-XVD (closed perps, notice scrape stopped 11-27) | Relabel the feed as 'download at read', with the date by which the user must approve. Closed-perp data may stop being served (META3 gap 1) | label |
| D-FWD-8 | flow_3s budget pruning (storage/flow.py:159-240: oldest rolled-up days first, never under 14 days, while the lake exceeds 50 GB) | Lake 24 GB; flow_3s +0.54 GB / day; stale .tmp 3.85 GB. Budget reached about 2027-02-10; steady state about 75-80 days of 3 s data (shrinking as flow_1m grows 13 GB a year) | The readers at risk are listed in section 8. Archive Nov-Dec, or accept that only COSTAUD's c3 survives (user) | retention |
| D-FWD-9 | Feeds stopped outside liveness | live_claude (H-LIVE1 / 2, H-CONF1) 12-04; GX quotes 12-18 (H-GX-1..6 / 11); brain 11-19; confluence 11-15; theses 12-06 | Declare the outputs in loops.yaml (D-LIVE-1), or mark them data-failed. Check whether any read uses brain / theses | silent stall |
| D-FWD-10 | Accrual counts by day of daily status outputs | tsx and pairs have no 2026-12-26 line (2 on 12-27: a catch-up?). rvx_fwd / acfr_fwd lines carry no ISO date in their first 400 bytes, so the pilot could not count them (liveness is OK) | Confirm the 12-26 catch-up wrote the right as_of; add an ISO date field to rvx / acfr cycles | minor |
| D-FWD-11 | Hash pins of frozen forward reads, re-checked today | All intact: H-L2-R9F (regimes.py c7d1d442… + v0 settings), H-REP-AS1F (as1 source), H-L2-XVD (frozen LIFE object), H-DCAL-2 (schema live_nn.v2.1, config 2d4ba801a6363fe9, pnn 1h e7c756d5 / 56ae1e47, 1d 0f22c2a2 / 76037c1f on the 2026-12-29 09:00 line), H-DCAL-3 / -4 (src pins), H-PROC (file pins), FUNDX-F3 ridge (75b7ccdf…). FWDREG status() ran: S3R 0 / 80 clusters, OFI5 0 / 60, F3B 0 / 120 (all start 12-30 / 01-01, refuse until due) | Re-run before each read | pass |

## 8. Forward-read health table (every ledger entry at risk, plus the registered later reads the ledger lacks)

Ledger as of today: 224 reads. 'Silent' means nothing in liveness or validate() would flag it.

| read(s) | n | ledger status | finding | silent? | deadline | action (whose call) |
|---|---|---|---|---|---|---|
| H-AUD-D3-L, H-AUD-CAP-L, H-AUD-CORR-L, H-AUD-NU-L, H-AUD-PTP-L, H-TRT-JMP-L, H-TRT-JMP2-L | 7 | **absent** | Registered later reads are not in the ledger (D-FWD-1). D3-L reads gates_cache (90-day deletion) and January flow; JMP2-L needs Binance klines to 2027-07-01 | yes | D3-L: read in 2027-02-01..03-31 | Add to the ledger with loop / passive and the windows (desk). Binance refresh for JMP2-L (user) |
| H-WKMM-18, H-WKMMQ-10 / 11, H-WKMMR-F, H-WKMMR-F0, H-WKMMX-19 / 20, H-MMATTR-F1, H-WKMMT-F | 9 | running | The 12-25 weekend is unrecorded and unscored (D-FWD-3); liveness can't see the runner (D-LIVE-1) | yes | Fri 2027-01-01 20:00 ET for the next weekend; reads 02-01 / 02-08 | Re-arm recorder and runner (user process). Decide on the missing weekend (desk / user) |
| H-GX-1..6, H-GX-11 | 7 | stalled | 14 of 40 option days (12-05..12-18); the recorder process is gone | known, not monitored | Restart by about 2027-01-20 to reach 40 days by 02-15 | Restart atx-gx record (user), or record as data-failed |
| H-LIVE1, H-LIVE2, H-CONF1 | 3 | stalled | live_claude logging stopped 2026-12-04 (275 lines); confluence stopped 11-15 | known | none (count-based) | Restart or record as data-failed (user) |
| H-MS5b | 1 | running | 0 / 10 units since 11-11: book_100ms recordings don't exist (D-FWD-4) | **yes** | never | Mark data-blocked (desk) |
| H-AI1, H-AI2 (+ H-IC4, H-WS01-9 / 11, H-FOMC-1..3 not_tracked) | 2 (+6) | running | No AI takes since 12-27 (engine cap full); D-EXE-2 double counts; D-EXE-6 / 7 / 13 scorecard R (D-FWD-5) | yes | none | Fix D-EXE-2; project the date; a cap / read-rule decision (user) |
| H-WS16-15 / 16 / 17, H-CH3D-1 (stream R outcomes), H-STOP1 | 5 | running | Paper / stream R ex funding (D-PB-1), stream stop 4.0 vs book 3.93 (D-EXE-10), stale entry price (D-EXE-1) | partly known | before the kill rule can fire | Version decisions (user / desk). MRA-TZ-3F audits the stream forward |
| H-DCAL-4 | 1 | running_passive | Pins biases.v1, which has D-MR-3 / -4 / -5 | no (pins OK) | before 2027-01-01 | Fix and re-pin, or read on the known-inflated ledger (desk) |
| H-DCAL-2 | 1 | running_passive | Audits v2.1, which the desk doesn't read (D-MR-6); duplicate lines are deduped in code | no | 2027-01-01 start | Keep, and add MRA-NN-3 / -2 for v1 (desk) |
| H-PROC-1..4 | 4 | running_passive | File pins hash CRLF working-tree bytes (D-FWD-2) | latent | at any re-checkout | .gitattributes `-text` for the pinned files (desk) |
| FUNDX-F1..F5 | 5 | running_passive | The 12-31 snapshot will be stale unless the scanner is rerun (prices end 12-11); fundx_feed AMBER (first pass 01-01) | known | 2026-12-31 | Rerun the scanner (user process) |
| H-REP-FIX5-BN-L, H-REP-TAILX-BN-L, H-REP-FCAP-BN-L | 3 | running_passive | Binance data don't accrue on disk (D-FWD-7) | label | reads 2027-06-15..08-02 | Binance refresh before each read (user) |
| H-LIFE-1L, H-FIX-1L, H-L2-XVD | 3 | running_passive / stated | Need closed-perp klines / funding and the notice scrape (stopped 11-27); data may stop being served | known (META3 gap 1-2) | collect now; reads 07-15 / 08-02 | Continuous collector (user) |
| H-COTR-1L, H-XMAC-1L, H-LEADS1-VI1L / RTYL / SP1L | 5 | running_passive | Re-downloads at the read (yfinance, CFTC) | label | 2028 reads | User at the read |
| H-OPTMS-6, H-SVIX-F1, D-SVIX-F2 | 3 | running | Deribit recorder: 5 days on disk, 60-day rolling; optms_f6 AMBER (first pass pending) | watch | optms_f6 must run at least every 50 days; the first drop is about 2027-02-23 | Confirm optms_f6's first pass (desk) |
| H-REP-AS1F | 1 | not_started | repl_as1f copies January flow_3s before pruning; AMBER (no pass yet, acts from 01-02). The budget prune doesn't bind before about 02-10 | watch | 2027-01-21 read | Confirm the first copy on 01-02 (desk) |
| REP-PEGF, REP-BASIS-F (REPL-2b, being registered) | 2 | (not yet) | REP-PEGF needs a daily January flow_3s extraction (repl_as1f copies only 20 Tier-A perps) | watch | extraction must run daily from 01-01 | Ledger entries plus an extraction loop (desk) |
| Nov-Dec flow_3s for any reproduction (RB-1) of today's 3 s results (H-AS1, MICRO, COSTAUD numbers) | - | n/a | Budget pruning from about 2027-02-10 removes Nov first, then Dec. Only COSTAUD's c3 cache (4.2 GB) survives | yes | about 2027-02-10 | Archive Nov-Dec 3 s outside the lake (about 18 GB) or accept the loss (user) |
| H-FWDREG-S3R / OFI5 / F3B | 3 | running_passive | Read flow_1m (365-day, not prunable) and bars; pins OK; counts 0 (start 12-30 / 01-01) | no | backstop 2028-06-30 | none |
| H-NN10 (01-11), H-XS4 (01-15) | 2 | running | On track: NN10 46 / 60 forward days; xs_v4 OK | no | Jan 2027 | none |
| H-XT-5 / 6, H-XG-17..19, H-WMN-15 | 6 | blocked, overdue | No closing row (D-FWD-6) | bookkeeping | overdue | Record data-blocked (desk) |
| tsx (H-TSX-7 / 8, H-TSX2-1..5), pairs (H-PAIRS-6..9) | 11 | running | No 12-26 status line; 2 lines on 12-27 (D-FWD-10) | minor | none | Confirm the catch-up's as_of (desk) |
| rvx_fwd (H-RVX-F), acfr_fwd (H-ACFR-F1..F4) | 5 | running | Accrual by date could not be counted (no ISO date field); liveness OK | minor | 02-18 / 02-21 | Add a date field (desk) |

## 9. Launch order, with RAM

The machine has 31 GB. Free RAM was 4.9 GB with 2 light slots busy (DESKAUD-2 and RISKTRT + REPL-2b; governor status at about 09:40 UTC). Keep at least 1.2 GB free (the governor keeps 1.5 GB). So at most two more light jobs of about 0.9 GB each can run at once. Avoid two flow_3s passes at once, or one during the 08:20 flow maintain or repl_as1f's 10:40 slot.

**1. DCHK-6 now (light, `--mb 600 --threads 1`). Peak under 0.5 GB. Minutes.**
- **Order (deadlines first):**
  1. D-FWD-3 (weekend recorder: re-arm before Fri 01-01 20:00 ET);
  2. D-MR-3 with D-MR-9 (H-DCAL-4 decision before 01-01);
  3. D-FWD-1 (ledger entries; H-AUD-D3-L window);
  4. D-EXE-3, D-EXE-2, D-EXE-5, D-EXE-1;
  5. D-FWD-2, D-FWD-4..10;
  6. D-MR-1, -2, -4..8, -10..12;
  7. the rest of D-EXE.
- **Inputs:** code, configs, journals, sessions, the stream outputs and the bias history. D-EXE-1 / -6 / -7 and D-MR-8 / -11 / -12 read lake bars by symbol (under 0.4 GB).
- **Fixes:** most are desk-code or tool-version changes, each with its version bump (principle 8). D-EXE-2 and D-EXE-6 / 7 / 13 change H-AI1 / H-AI2's metric, so they are the user's call. Agents never edit config/, PIPELINE.md or research/ledger/.

**2. COSTREP's flow_3s-dependent part, in parallel (light, `--mb 900`). It must finish before about 2027-02-10.**
- MEC-C1M first: flow_1m by day partition plus COSTAUD's meas files, about 0.5 GB.
- Then REP-PEG-TF and REP-COST-SPOT: flow_3s TradFi / spot by day partition, about 0.8-1.1 GB per process; or the c3 cache if TradFi is in it.
- COST-SESS reads the meas files only (about 0.3 GB).
- AUD-PEGT reads the c3 cache (as COSTAUD, about 1 GB, 12-symbol chunks). Run it only while free RAM is at least 3 GB.
- AUD-LATCOST: lake bars, about 0.4 GB.

**3. MODELRISK in the next free light slot (`--mb 900`). Primary MRA-SIG-2.**
- MRA-SIG-2: lake 1h / 1d bars of 23 coins, robust_bc recomputed, about 0.6 GB.
- MRA-NN-3 / -2 / NNV2: journals, under 0.2 GB.
- MRA-REG-2: lake bars, about 0.5 GB.
- MRA-TZ-3F: register now (forward), read at 30 closed trades.

**4. D3X when a slot frees (`--mb 900`). Primary REP-D3PX-BN.**
- REP-D3PX-BN streams the Binance klines per symbol-year (about 0.7 GB, as REPL-2), after D-REPL2-0's state builder is reused unchanged.
- AUD-D3PX: flow_1m plus liquidations (about 0.5 GB).
- AUD-D3FS: lake 1h bars plus D-D3-1's states (under 0.3 GB).
- REP-D3SE-XV streams xvenue per day (about 0.4 GB).

**5. XVREP last (light).** REP-FREAD-TF: lake funding, tiny. REP-FREAD-XV: xvenue funding fields per day (about 0.4 GB). MEC-TPWICK shares MEC-WICK's mark / last pass once REPL-2b finishes.

**Forward:** REP-TAKF reads on or after 2027-02-05. MRA-TZ-3F reads at 30 closed trades. The IP-1 later reads of MRA-NN-2 / -3 cover lines 2027-01..03.

## 10. Expected yield

| candidate | programme | kind | prior | judged power to pass the strict rule if true | product |
|---|---|---|---|---|---|
| MRA-SIG-2 | MODELRISK | audit | 0.200 | 0.85 | 0.170 |
| MRA-NN-3 | MODELRISK | audit | 0.167 | 0.50 | 0.084 |
| REP-D3PX-BN | D3X | replication | 0.183 | 0.70 | 0.128 |
| REP-PEG-TF | COSTREP | replication | 0.183 | 0.60 | 0.110 |
| MEC-C1M | COSTREP | mechanical | 0.100 | 0.80 | 0.080 |
| COST-SESS | COSTREP | trait | 0.150 | 0.70 | 0.105 |
| REP-TAKF | COSTREP | replication | 0.200 | 0.85 | 0.170 |
| AUD-D3PX | D3X | audit | 0.167 | 0.50 | 0.084 |
| MRA-NN-2 | MODELRISK | audit | 0.133 | 0.40 | 0.053 |
| MRA-TZ-3F | MODELRISK | posthoc | 0.100 | 0.35 | 0.035 |
| MRA-NNV2 | MODELRISK | structural | 0.100 | 0.60 | 0.060 |
| AUD-PEGT | COSTREP | mechanical | 0.100 | 0.60 | 0.060 |
| REP-FREAD-TF | XVREP | replication | 0.200 | 0.60 | 0.120 |
| MRA-REG-2 | MODELRISK | audit | 0.150 | 0.90 | 0.135 |
| REP-COST-SPOT | COSTREP | trait | 0.150 | 0.60 | 0.090 |
| AUD-D3FS | D3X | audit | 0.167 | 0.40 | 0.067 |
| REP-FREAD-XV | XVREP | replication | 0.167 | 0.40 | 0.067 |
| REP-D3SE-XV | D3X | replication | 0.133 | 0.40 | 0.053 |
| AUD-LATCOST | COSTREP | mechanical | 0.100 | 0.80 | 0.080 |
| MEC-TPWICK | XVREP | mechanical | 0.100 | 0.80 | 0.080 |
| **total** | | | **2.95** | | **1.83** |

- **Prior sum 2.95 over 20.** Power-weighted, that is **1.83**.
- **Why the real number may be higher.** Audit, trait and replication blocks returned most of today's supports. Today's audits ran well above their priors: GATEAUD / READAUD / COSTAUD returned 12 supports from 20 claims, and COSTTRT and REPL-2 also supported. The likely near-mechanical passes:
  - REP-TAKF and COST-SESS (costs persist because spreads persist);
  - REP-PEG-TF (pegs cost more than 1.3 bp off-hours);
  - MRA-REG-2 (1h and 4h hysteresis labels will disagree);
  - MRA-SIG-2 (an hour-of-day term in s1 is likely).

  **Read it as 2-5 strict supports.**
- **Where the real uncertainty sits:**
  - REP-D3PX-BN and AUD-D3PX: does BTC's state carry over to unrelated small alts?
  - MRA-NN-3: about 46 days of BTC bands.
  - MEC-C1M: can minute depth stand in for the 3 s tape?
  - MRA-TZ-3F: 30 forward trades.
- **Inconclusive is likely** for MRA-NN-2, AUD-D3FS, REP-D3SE-XV and REP-FREAD-XV (low power). Their IP-1 later reads or the data gaps decide them.
- **Most of the value is not in the 20.** It is in the 46 D-checks: at least 9 look like bugs or silent failures, and 2 have deadlines this week. They cost minutes and add no trials.

## 11. Data gaps and recorder actions (the user's decision)

| # | item | size / cost | unblocks | urgency |
|---|---|---|---|---|
| 1 | Re-arm the weekend L2 recorder (WKMMQ) and the weekend_mm runner before Fri 2027-01-01 20:00 ET (your processes; no download). The 12-25 weekend is already lost for WKMMQ | none | 9 weekend-MM forward reads (read 02-01 / 02-08) | **high: this week** |
| 2 | Restart the GX recorder (`atx-gx record`) by about 2027-01-20 | none | H-GX-1..6 / 11 (14 of 40 days held; 40 needed by 02-15) | high |
| 3 | Archive Nov-Dec 2026 flow_3s outside the lake before the budget pruning starts (about 2027-02-10). Separately, decide on the 3.85 GB of stale *.parquet.tmp: removing them moves the budget date about 7 days later | about 18 GB of disk outside the 50 GB lake (22 GB minus the .tmp, plus about 1.6 GB for 12-29..12-31) | RB-1 reproductions of today's 3 s results; REP-PEG-TF / REP-COST-SPOT if they slip past February; any later Nov-Dec 3 s replication. Otherwise only COSTAUD's 4.2 GB c3 cache survives | high-medium (time-limited) |
| 4 | FUNDX scanner rerun before the 12-31 month-end snapshot (your process) | none | FUNDX-F1..F5's first forward month (prices end 12-11) | high: 2 days |
| 5 | Binance 1m klines refresh 2026-12-20 → now, and funding 12-01 → now (carried) | about 40-60 MB a month (180 perps); 1-2 MB | REP-D3PX-BN's HO extension; H-TRT-JMP2-L (needs klines to 2027-07-01); the three REP-*-BN-L reads | low-medium |
| 6 | Bybit 1m mark-price klines (carried) | 30-150 MB | MEC-TPWICK and MEC-WICK at minute resolution; the TradFi mark / last question | medium |
| 7 | OKX and Hyperliquid funding history (public REST) | under 10 MB | REP-FREAD-XV beyond 44 days of tape | low |
| 8 | Restart live_claude / confluence logging, or record H-LIVE1 / 2 and H-CONF1 as data-failed | none | 3 stalled reads | medium |
| 9 | book_100ms pilot recordings (H-MS5b), or mark it data-blocked | a recording | H-MS5b | low |
| - | Carried from META3 (still open): the closed-perp collector and the delisting-notice scrape (high), plus the Bybit premium-index, insurance-fund and trade-dump items | as META3 | H-LIFE-1L, H-FIX-1L, H-L2-XVD | high (data may stop being served) |

## 12. Below the cut, and forward-only ideas worth registering later

- **REP-MARK-TF.** H-MEC-MARK on TradFi perps. READAUD already printed the TradFi share descriptively (13.7 % / 11.5 %), so on the seen data it is a post hoc re-test (cap 0.03). Register it forward on 2027-01..02 bars if MEC-WICK supports; that decides the TradFi stop trigger (user).
- **REP-LQ4F-F.** The printed liq_map on 2027 hours, all symbols. Register it with REP-LQ4F-X's result (as round 5 said).
- **AUD-EXITLAT.** The cost of the paper exit at the open after the next prepare vs the research 4h close. A direction claim at the 0.03 cap; AUD-LATCOST's entry-side TOST comes first.
- **REP-PEG-LIVE.** H-AUD-SLIPT-P on real live pegged fills once 30 exist (14 now), with the fill vs decision mid logged (COSTAUD's pending 'log fill vs trigger').
- **AUD-D2F** (carried from rounds 4-5). D2 band coverage on the first 12 scheduled releases of 2027.
- **Bayesian E[R] for trend candidates** (replacing PRIOR_NET_R = 0.10). POW today (sd about 4 R). Revisit when the stream has 300 trades (the UB95 kill rule's horizon).

## 13. Registration notes for the desk

- **Priors** as stated. MRA-TZ-3F is shaded for its post hoc origin (the 8-of-8 spec A stops were seen). MEC-C1M is capped as mechanical, although its decision value is high (uncapped EIV 0.58).
- **Premise first (PS-1, RB-1).** Each programme commits its D-0 step before registering:
  - **MODELRISK:** D-MR-7, D-MR-8, D-MR-12 and the sigma recompute-equals-shadow check.
  - **COSTREP:** COSTAUD's per-symbol means rebuilt from the meas files; TradFi and spot present in c3 or flow_3s; session_of reproduced.
  - **D3X:** REPL-2's state builder unchanged; gates.replay on 3 proxy symbols equal to journaled gates.json entries; flow_1m carries the validity field.
  - **XVREP:** TradFi funding history counts; READAUD's origin list checked for TradFi symbols. If they are in it, REP-FREAD-TF is void.
- **IP-1 later reads with the block:** MRA-NN-2 and MRA-NN-3 (lines 2027-01-01..03-31), AUD-LATCOST (2027 entries), AUD-D3PX (January 2027 flow_1m). Add each to research/ledger/forward_reads.yaml with its feed. That is the desk's edit; agents don't touch the ledger.
- **TW-1.** Nothing is tuned.
- **SC-1.** No candidate is a trading claim: `tier3a_eligible: false`, `tier3a: false`.
- **Family labels:** all map in research/ledger/trials.yaml.
  - FORECAST: vol, btc_pnn, regime, jumps, TRAIT, DESKAUD.
  - TREND_OVERLAY: execution.
  - TREND: ws16_trend.
  No regex change is needed.
- **Pinned code:**
  - DESKCAL pins research.biases*, risk.sigma_shadow, research.regimes.label, scripts/meta_study.py and meta2/common.py. MRA-REG-2, D-MR-8 and D-MR-9 / -10 import them read-only. D-MR-3's fix needs the H-DCAL-4 decision first.
  - REPL pins its frozen functions; REP-D3PX-BN reuses REPL-2's builder unchanged.
- **User-pinned and hard limits.** These are the user's call: D-EXE-12 (the 'worst case' label and any gap buffer), MEC-TPWICK (the TP trigger), AUD-LATCOST (the session schedule), D-EXE-2 / 6 / 7 / 13 (the H-AI metric) and D-FWD-5 (cap vs read rule). No candidate changes a risk limit.
- **Packet and track record.** Fixes from MRA-NN-3 / -2 / NNV2 that change the packet start a new LLM track record (principle 8).
- **AC-1** for every registration and results commit.

## 14. Caveats

- **Sub-agent code reading.** 22 execution and 12 model findings came from two read-only sub-agents. Five 'likely bug' claims were confirmed by hand (D-EXE-2, -3, -5, D-MR-3, -6), and the D-FWD findings by the pilot. Every other file:line must be reproduced in a premise step before anything is fixed or registered.
- **Retention arithmetic.** The about-2027-02-10 budget date assumes growth stays at the 12-20..12-28 rate (0.50 GB linear + 0.05 GB spot per day) and the .tmp files stay. Adding the MM universe's depth or more symbols brings it forward.
- **Clean-only claims** (COSTREP, AUD-D3PX, MRA-NN-*) rest on one Nov-Dec regime with Christmas inside. Their split is clean, but it is not an LLM-cutoff holdout.
- **The caps are a charter choice.** Today's audit record suggests they understate near-mechanical claims. But those claims were picked because they looked mechanical, so the record is not a calibration.
- **Weekend-MM finding.** It rests on folder listings (no 12-25 recorder files, no 12-25 / 12-28 scoring output). A runner writing somewhere else would change it. The premise of D-FWD-3 checks the runner's log first.

## Appendix A. Global EIV ranking of the 20 candidates

| rank | id | programme | kind | prior | V | F | L | EIV | (uncapped) | judged power |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MRA-SIG-2 | MODELRISK | audit | 0.200 | 2 | 0.85 | 2 | 0.380 | 0.380 | 0.85 |
| 2 | MRA-NN-3 | MODELRISK | audit | 0.167 | 2 | 0.9 | 2 | 0.341 | 0.341 | 0.50 |
| 3 | REP-D3PX-BN | D3X | replication | 0.183 | 2 | 0.8 | 2 | 0.333 | 0.333 | 0.70 |
| 4 | REP-PEG-TF | COSTREP | replication | 0.183 | 2 | 0.8 | 1 | 0.313 | 0.313 | 0.60 |
| 5 | MEC-C1M | COSTREP | mechanical | 0.100 | 3 | 0.9 | 2 | 0.310 | 0.580 | 0.80 |
| 6 | COST-SESS | COSTREP | trait | 0.150 | 2 | 0.95 | 1 | 0.305 | 0.400 | 0.70 |
| 7 | REP-TAKF | COSTREP | replication | 0.200 | 2 | 0.7 | 1 | 0.300 | 0.370 | 0.85 |
| 8 | AUD-D3PX | D3X | audit | 0.167 | 2 | 0.75 | 2 | 0.290 | 0.290 | 0.50 |
| 9 | MRA-NN-2 | MODELRISK | audit | 0.133 | 2 | 0.9 | 1 | 0.259 | 0.259 | 0.40 |
| 10 | MRA-TZ-3F | MODELRISK | posthoc | 0.100 | 2 | 0.8 | 2 | 0.200 | 0.227 | 0.35 |
| 11 | MRA-NNV2 | MODELRISK | structural | 0.100 | 2 | 0.9 | 1 | 0.200 | 0.290 | 0.60 |
| 12 | AUD-PEGT | COSTREP | mechanical | 0.100 | 2 | 0.85 | 1 | 0.190 | 0.246 | 0.60 |
| 13 | REP-FREAD-TF | XVREP | replication | 0.200 | 1 | 0.75 | 1 | 0.170 | 0.170 | 0.60 |
| 14 | MRA-REG-2 | MODELRISK | audit | 0.150 | 1 | 0.9 | 1 | 0.155 | 0.155 | 0.90 |
| 15 | REP-COST-SPOT | COSTREP | trait | 0.150 | 1 | 0.85 | 1 | 0.147 | 0.190 | 0.60 |
| 16 | AUD-D3FS | D3X | audit | 0.167 | 1 | 0.7 | 1 | 0.137 | 0.137 | 0.40 |
| 17 | REP-FREAD-XV | XVREP | replication | 0.167 | 1 | 0.7 | 1 | 0.137 | 0.137 | 0.40 |
| 18 | REP-D3SE-XV | D3X | replication | 0.133 | 1 | 0.7 | 1 | 0.113 | 0.113 | 0.40 |
| 19 | AUD-LATCOST | COSTREP | mechanical | 0.100 | 1 | 0.9 | 1 | 0.110 | 0.200 | 0.80 |
| 20 | MEC-TPWICK | XVREP | mechanical | 0.100 | 1 | 0.85 | 1 | 0.105 | 0.133 | 0.80 |

## Appendix B. All 108 raw ideas and their screen (grouped)

| raw ids | idea | screen |
|---|---|---|
| M07, M02, M03, M12, M04, M10 | MRA-SIG-2, MRA-NN-3, MRA-NN-2, MRA-TZ-3F, MRA-NNV2, MRA-REG-2 | KEEP |
| C01, C04, C03, C02, E14, C06, E25 | MEC-C1M, REP-PEG-TF, COST-SESS, REP-TAKF, AUD-PEGT, REP-COST-SPOT, AUD-LATCOST | KEEP |
| R01, R02, R05, R04 | REP-D3PX-BN, AUD-D3PX, AUD-D3FS, REP-D3SE-XV | KEEP |
| X01, X02, X03 | REP-FREAD-TF, REP-FREAD-XV, MEC-TPWICK | KEEP |
| E01-E23 (23) | D-EXE-1..23 (two raw ideas merged into D-EXE-1 and D-EXE-6 / 7 / 13: stop-past-cap at the fill; scorecard R vs paper R) | D |
| M20-M31 (12) | D-MR-1..12 (MRA-NN-1, MRA-SIG-1, MRA-BIAS-1 / 2, MRA-TZ-1 / 2 became D-MR-7..12) | D |
| F01-F11 (11), F12 | D-FWD-1..11 (one raw idea, the liveness backdate for the weekend runner, merged into D-FWD-3) | D |
| U01-U16 | RISKTRT's decay / mark-last / guard; REP-LQ4F-X; MEC-WICK; REP-FREAD-BN / RSF-BN; REP-PEGF / BASIS-F; H-DCAL-2 / -3 / -4; D-CELL-1 (MRA-REG-1); AUD-FLD; REP-FREAD on small Bybit perps; AUD-GAPSTOP; AUD-PAPERFILL; the xs_v4 model (H-XS4); the challenge CORE verdict (H-CH3D); SRZ zones (H-SRZ-F1) | DUP |
| P01-P06 | Bayesian E[R]; the stream stop share on seen trades; NN coverage on release bars; TradFi holiday slippage; live peg fills; Claude's p_final calibration | POW |
| L01-L06 | Cross-venue basis concentration; an RSF flag for TradFi; H-AS1 on spot; D3 on Bybit spot; a simulated p_success_null for all reads; exit latency (moved below the cut) | LOW |
| W01-W05 | REP-MARK-TF (forward), REP-LQ4F-F, AUD-EXITLAT, REP-PEG-LIVE, AUD-D2F | FWD |
| G01-G03 | TradFi mark / last at minute resolution (1m mark klines); OKX / Hyperliquid funding history; Binance 2027 klines for JMP2-L | DATA |
| V01-V03 | 2021 arm of REP-D3PX-BN; Christoffersen independence (MRA-NN-3); the √6 arm (MRA-SIG-2) | VAR |
