# IDEATION-7 2026-12-29g: the rule book against the labels and units the desk actually uses, old grade-A/B rules on new data, replications of the newest survivors (charter v3)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). Section 7 lists 13 exact checks (D-ids) that need no prior. Section 4 is the rule-definition mismatch table the brief asked for.

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - research/reports/meta3_2026-12-29.md (charter v3) and meta2_2026-12-27.md (exhausted list);
  - the six earlier ideation files research/ideation/2026-12-29{,b,c,d,e,f}_candidates.md and their CSVs (no candidate repeated; round 6's D3X and XVREP ids are treated as taken: D3X registered at 37be4c4, XVREP reported at c4b259d);
  - research/PIPELINE.md at origin/main 2e4bf56 ('Done recently' and the queue);
  - the 2026-12-29 reports modelrisk, dchk6, costrep, risktrt, repl2b, deskaud2, readaud, repl;
  - research/rules.yaml (237 rules: 120 active, 113 provisional, 4 retired; 19 A, 101 B, 117 C), research/live/BIASES.md (biases.v1, as_of 2026-12-29 10:05), research/ledger/{forward_reads,trials}.yaml, research/hypotheses.yaml (origin/main).
- **Live code read (rule application paths):**
  - the packet: src/ai_trader/agent/decision.py:58-75, :296-311, :350-366 (packet_rules), src/ai_trader/research/playbook.py:151-200 (conditions), :549 (select), src/ai_trader/research/rules.py:97-102 (for_prompt);
  - the gate: src/ai_trader/execution/gate.py:1-60 (docstring), :90-101 (DEV_SPAN, MACHINE_RULES), :110-160 (RuleBook, cell rules, weekday factors), :470-490 (R-PX-2, R-PX-9), :506-586 (placement);
  - the live 1h cell: src/ai_trader/agent/session.py:274, :296, :304; src/ai_trader/desk/xs.py:285-320 (regime_cells), :48, :368, :392-394; src/ai_trader/tools/market_state.py:10, :356-359, :600-621; src/ai_trader/desk/contract.py:352-354;
  - live gates: src/ai_trader/live/gates.py:1-30; stop sigma: src/ai_trader/risk/sigma.py:150-161, :351-376, config/settings.yaml:111-118; trend sleeve: src/ai_trader/agent/trend_sleeves.py:71, :237-239, :313-351;
  - the evidence code of every cell-conditioned rule: research/post_cascade_study.py:7-8, :120-123, :145; research/bos_regimes_study.py:45, :135-138; research/strategy_panel.py:21-46, :238-243; research/regime_specs.py:9, :102-103; research/stress.py:572-576; research/analog_study.py:222-224; scripts/dow_regime_study.py:195.
- **A rule-usage map** (config parsing only, no data): every rule's parsed WHEN cells (playbook.conditions), membership of gate.MACHINE_RULES, the number of the 63 (9 cells x 7 weekdays) crypto states in which packet_rules' playbook step would show it (simulated with playbook.select exactly as decision.py:360-363 calls it, before fired rules are prepended), and citation counts in the live code. Plus the rules cited in desk ideas (24 ideas in 6 desk JSON files under research/desk/).
- **One light pilot** under the governor (`--mb 900 --slots light --threads 1 --name ideation7`). It returned counts, date ranges and hashes only:
  - lake bar ranges: bybit last 1h 92 symbols 2020-03-25..2026-12-29; **bybit mark 1h 92 symbols from 2026-10-01**; bybit index 1h 18 symbols from 2020-03-25; deribit 1h 2 symbols 2020-01-01..2026-10-10; binance lake 1h 1 symbol 2017-08-17..2026-08-01;
  - universe L v0 R9 counts (no outcome): 1h-R9 closes 78,407 of 901,919 (IS) and 9,953 of 100,165 (HO), 4,957 since 2026-11-15; 4h-R9 closes 17,548 of 225,488 (IS), 2,469 of 25,047 (HO); HO 1h cell counts R1..R9 = 5,152 / 5,842 / 10,794 / 15,886 / 16,112 / 16,409 / 9,643 / 10,374 / 9,953;
  - sha256[:16] of the pinned comparators: rules.yaml 59600dbd91ef55ba, playbook.py 932fa84ad0b64739, decision.py e7700e6c545b066f, gate.py 37162ce138d1bde8, contract.py 9603c20d80f03717, regimes.py c7d1d442dfe2804a.
  - The TradFi-perp count query failed (a DuckDB API slip); each programme's premise step counts the TradFi perps and their first bar.
  - Cheap listings outside the governor: data/research/relx/coverage.md (Binance 1m klines for 180 perps, majors from 2021-01-01, to 2026-12-19; 5m metrics with OI from listing; funding to 2026-11-30), `du` of data/research/{bos,post_cascade}.
- **Seen before writing (disclosed):** the R9 counts above; BIASES.md's blocked-outcome columns (R-PX-2: 41 blocked, mean -0.16 R, hit 0.46; R-PX-9: 636 blocked, +0.02 R, hit 0.48); REPL-2b's descriptive TradFi MEC-WICK Delta (0.39 / 0.31), which is why the TradFi wick replication is dropped as post hoc; the desk-idea rule citations (R-PX-4 8, R-RB-2 5, R-RB-1 4, R-BOS-3 2 of 24 ideas).
- Files: this report and `research/ideation/2026-12-29g_candidates_top20.csv` (round 6's columns).

## 0. Summary

- **Raw ideas screened: 74.** 20 are specified candidates (section 6). 13 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| D | exact check: a parse bug, a label provenance, a roster or a count (section 7) | 13 |
| DUP | registered id, running programme, forward read, or an earlier round's candidate | 13 |
| LOW | the rule binds no live decision, or no decision would use the answer | 11 |
| POW | underpowered on the data on disk | 6 |
| VAR | folded into a kept candidate as an arm | 4 |
| DATA | needs data not on disk (section 9) | 3 |
| POSTHOC | outcome already printed descriptively (0.03 at most) | 2 |
| EXH | on the exhausted list | 2 |

- **Four programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-6). '(uncapped)' uses analyst / 3 without the v3 kind caps.

| # | programme | primary | prior | candidates | prior sum | power-weighted | programme EIV | (uncapped) |
|---|---|---|---|---|---|---|---|---|
| 1 | **RULELIVE**: cell rules under the live 1h cell, and the one machine block that binds the live sleeve | RL-RB1-1H | 0.150 | 5 | 0.72 | 0.43 | **1.23** | 1.23 |
| 2 | **SIGREP**: sigma and label survivors at the stop unit, on new universes and TradFi | AUD-HOD-4H | 0.150 | 5 | 0.95 | 0.75 | **1.13** | 1.21 |
| 3 | **FWDREP**: forward replications on January 2027 data (register before 2027-01-01) | REP-WICK-F | 0.200 | 4 | 0.80 | 0.62 | **1.10** | 1.33 |
| 4 | **OLDREAD**: old grade-A/B rules on post-evidence data and new universes | AUD-WKM | 0.117 | 6 | 0.90 | 0.67 | **0.97** | 1.11 |

- **What the rule-book audit found** (section 4; the details are D-checks in section 7):
  1. **Every live consumer of the v0 cell uses the 1h label of the last closed 1h bar**: the packet (session.py:274), the desk snapshot and contract (xs.py:310, contract.py:352), the BTC card (market_state.py:600). The gate's R-MAP rules use the 1h label at 00:00 UTC (gate.py:11-13). **No live path computes a 4h or a daily cell.**
  2. **The cell rules the desk actually reads were evidenced on other labels.**
     - The post-cascade family R-RB-1..5 used **4h** labels plus a 4h flush event (post_cascade_study.py:120-123, :145). The desk cites R-RB-1 / R-RB-2 in 9 of 24 ideas, and the contract warns on any long when the **1h** cell is R9.
     - R-BOS-3 / R-BOS-4 used the last closed **4h** bar's cell (bos_regimes_study.py:135-138).
     - R-PX-8 used **daily** cells (dow_regime_study.py:195).
     - R-STRESS-4 used the **start-of-day** 1h cell; the packet matches it to the **current** 1h cell.
     - In a 1h-R9 state the packet's playbook rules are R-PX-8, R-RB-3, R-RB-5, R-BOS-3 and R-STRESS-4: all evidenced on a different label.
  3. **Two parse bugs in the packet's rule selection** (playbook.py:191 reads `\bR([1-9])\b` anywhere in the WHEN):
     - **R-PX-10 (grade A)** is filed under cell R1 because its WHEN names the floor pivot 'R1/S1'. The packet shows it only when the 1h cell is R1 (7 of 63 states), never next to a pivot.
     - R-MAP-1's 'any v0 cell (R1-R9)' parses as {R1, R9}. It is a machine rule, so the packet never shows it; the bias ledger may scope it wrongly.
  4. **The gate's cell rules (R-MAP-3..7) match their evidence definition but never bind a live candidate.** Every live sleeve gates as `zoo_ensemble` (decision.py:74-75), which no R-MAP rule names. The only machine rules that bind live entries are R-PX-2, R-PX-9 and the placement rules.
  5. **R-PX-2 binds the live trend sleeve on a population its evidence never covered.** Its evidence is 1h mean-reversion strategies with their own exits (zscore_reversion, H-T1). Live, it blocks 4h trend entries against a 2σ 1h deviation (gate.py:470-479; 41 blocks in BIASES.md).
  6. **Sigma units (MRA-SIG-2).** Only one printed threshold uses the √24 x 1h sigma that runs ~15 % large: the 4h RS flag. It is already replicated (REP-RSF-BN); TradFi is open (REP-RSF-TF). R-PX-2's deviation is scaled by its own empirical sd (gate.py:90), so it is immune.
- **The cheapest remedy needs no test.** Make the live check compute the evidence's label: show the 4h cell beside the 1h cell in the desk snapshot and the contract, and give cell rules an explicit `label_tf`. The re-tests below are worth running only where the desk wants to **keep** the live definition, because a packet change means a new PACKET_VERSION and so a new LLM track record (the user's decision).
- **Recommended first three** (section 8):
  1. **RULELIVE**: premise step D-RULELIVE-P with the D-checks of section 7 (light, minutes), then RL-RB1-1H, RL-RB2-1H and REP-RB1-BN. It builds a shared Binance 1h cache (outside the lake) that SIGREP and OLDREAD reuse.
  2. **FWDREP registration before 2027-01-01.** Its four windows start on 01-01. Registration takes no RAM, and the reads land in February and March 2027.
  3. **SIGREP** (primary AUD-HOD-4H), on the cache from step 1.

  OLDREAD takes the next free light slot.
- **Expected yield, honestly.**
  - The 20 priors sum to **3.37**. Weighted by judged power, that is **2.48**.
  - Replications ran above their priors today: REPL 3/4, REPL-2b 4/5, COSTREP 3/4 (mostly mechanical quantities). So read this round as **4-8 strict supports**.
  - The most likely ones are near-mechanical: REP-REG2-X, REP-HOD-X, REP-CSPOT-F, REP-WICK-F and REP-PX10-BN (a null claim with a large sample).
  - The RULELIVE audits are less likely to 'support', and their value does not depend on it. Each one decides whether a live check keeps its current definition or moves to the evidence's.
  - No candidate is a trade, a monetisation or an 'X beyond Y's history' forecast.

## 1. Charter v3, and how this screen applies it

| v3 element | how this screen applies it |
|---|---|
| Kind caps (audit 0.30, replication 0.20, trait 0.15, mechanical 0.10, event / overlay / post hoc 0.03, 'X beyond Y's history' 0.02) | Prior = min(analyst / 3, cap). Kinds kept:<br>- desk audits (5, two of them re-measurements on the original data);<br>- replications (13: 6 on new universes or asset classes, 3 on a new period, 4 forward);<br>- mechanical measurements (2).<br>Replications of a rule whose cited evidence is not a strict survivor (R-PX-4, R-VOL-3) are priced as mechanical (0.10), not 0.20. The TradFi wick replication is dropped as post hoc (REPL-2b printed its Delta). No 'beyond Y's history' claim |
| PS-1 premise step | Every spec names its comparator by file:line. Each programme's D-0 step reproduces it on at least 3 dates before registration:<br>- RULELIVE: packet_rules and contract.py's R9 warning on 3 dates; flush_events on Bybit vs the post_cascade report's counts; the gate's R-PX-2 block on 3 BIASES-listed blocks;<br>- SIGREP: MRA-SIG-2's y and HOD statistic reproduced on 3 Bybit days before moving to 4h or Binance;<br>- FWDREP: COSTREP / RISKTRT / REPL-2b frozen per-symbol numbers rebuilt from their outputs;<br>- OLDREAD: the printed central sigma × m (session.py:296) on 3 weekend dates; R-PX-10 and R-PX-4's event definitions on Bybit vs their reports |
| TW-1 tuning window | Nothing is tuned. Geometries are taken from the evidence code (post_cascade walk, trend_sleeves.walk, BoS trade tables). TOST margins are fixed here |
| IP-1 holdout power | Later reads registered with the block where HO power is below 0.5: REP-RB1-BN (needs the Binance refresh), RL-PX2-TREND (H-DCAL-1 already reads blocks forward from 2027-01-01, so the later read is that id plus a frozen copy of this statistic), OLD-VOL1-F (weekends 2027-01..06) |
| RB-1 reproduce first | Each run refuses to start until its D-0 output exists with every check passed |
| SC-1 | None is a trading claim: `tier3a_eligible: false`, `tier3a: false` |
| AC-1 | This file was committed on a fetched base, with one captured BASE for read-tree and commit-tree, a push without force, and compare-and-swap on local main |
| Exhausted list | Not touched. The cell is never a vol-forecast conditioner here, and REP-XS2-BN replicates the 4h short-term reversal survivor (H-XS1), not a new weekly characteristic |

## 2. Data inventory delta (pilot and listings, 2026-12-29)

| dataset | location | verified today | consequence |
|---|---|---|---|
| Binance 1m klines | data/research/relx/binance_klines_1m (3.2 GB) | 180 perps; majors 2021-01-01, alts from listing; all end 2026-12-19 | New universe for RULELIVE, SIGREP, OLDREAD. HO 2026-07-01..12-19 (5.6 months) |
| Binance 5m metrics | data/research/relx/binance_metrics_5m (0.63 GB) | sum_open_interest from listing, to 2026-12-19 | The flush event's OI leg (REP-RB1-BN) |
| Binance funding | data/research/relx/binance_funding | to 2026-11-30 | Not needed here |
| Binance BTC 1h in the lake | data/lake/bars/venue=binance/price_type=last/freq=1h | 1 symbol, 2017-08-17..2026-08-01 | Out-of-period arm for REP-HOD-X (2017-08..2020-03, before every Bybit sample; LLM in-sample only) |
| Deribit 1h | lake, venue=deribit | 2 perps, 2020-01-01..2026-10-10 | Venue arm for REP-HOD-X (BTC, ETH) |
| Bybit mark 1h | lake, price_type=mark | 92 symbols from **2026-10-01** | Mark data are clean-only and short. REP-WICK-F and REP-MARKGAP-F add January-February 2027 |
| Bybit last 1h | lake | 92 symbols, 2020-03-25..now | RULELIVE re-measurement arms; OLDREAD post-evidence windows |
| BoS trade tables | data/research/bos (1.2 GB) | per (symbol, timeframe) checkpoints | RL-BOS-1H re-labels these trades. Read per symbol |
| Post-cascade outputs | data/research/post_cascade (2 MB) | flush events and trade rows | D-RULELIVE-P reproduces H-RB1's counts from them |
| Universe L v0 counts | pilot | 1h-R9 is 9.9 % of HO closes, and so is 4h-R9 | Equal marginal shares. Their agreement is D-RULE-8's count |
| flow_3s | lake | 11-07..12-29; pruning starts about 2027-02-10, oldest first | January 2027 survives until about April, so REP-TFPEG-F and REP-CSPOT-F read safely in early February |

## 3. Method

- **Generation:**
  1. Every path where a rule reaches a decision, traced: the packet (packet_rules), the gate (MACHINE_RULES and the R-MAP cell rules), the desk contract, the desk snapshot text and the bias ledger. Plus the rules the desk cites in its ideas.
  2. For each rule on one of those paths: the label, unit and population of its evidence, read from the study code, against the live definition.
  3. The grade-A/B active rules whose last evidence predates 2026-11-28, and that have no forward read in the ledger, screened for a re-read with power on the post-evidence window or on Binance.
  4. The eight survivors named in the brief, moved to data that did not produce them: Binance, Deribit, BTC 2017-2020, TradFi perps, the 4h stop unit, or January 2027.
- **Screens, in order:**
  - does the rule bind a live decision;
  - novelty against the registry, the running programmes (D3X, registered 37be4c4; DESKFIX-3; XVREP reported c4b259d), the ledger and rounds 1-6;
  - the exhausted list;
  - a measurable truth on disk;
  - power;
  - look-ahead;
  - then prior and EIV.
- **Prior:** min(analyst / 3, v3 kind cap). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-6.
- **Statistics (house rules):**
  - log returns, vol-standardised;
  - net R at 7.5 bp per side where the evidence used it;
  - week or episode clusters, symbol x week for panels;
  - the split at 2026-07-01;
  - Holm within a candidate's arms;
  - Sidak / DSR at `ledger.n_trials(family)` as the harsh reading;
  - TOST for null claims, at margins fixed here;
  - MDE = 2.49 x SE (one-sided 5 %, 80 % power), with the SE from the pilot counts or the source study.
- **Where a number has an exact answer it is a D-check, not a hypothesis.** Parse results, label provenance, which rules the packet shows, which rules bind live, and cell cross-tabs are all exact.

## 4. Rule-definition mismatch table

'Used in decisions' means the rule reaches a live decision: a machine block or warning, the packet the LLM reads, the desk contract, or a desk idea citing it. 'Shown' alone means the packet prints it but nothing enforces it. States are out of the 63 crypto (cell x weekday) states of packet_rules' playbook step.

| rule (grade, status) | evidence definition (code) | live definition (code) | used in decisions | verdict / action |
|---|---|---|---|---|
| **R-RB-1** (B, active) | flush event: a 4h close with 48h log return below its trailing-1y 5th pct, 4h OI >= 5 % below its 72h high, **4h** v0 cell R9 (post_cascade_study.py:120-123, :145); long at the next 4h close, stop under the flush low, 2R, 5-day time stop | contract warns on **any long when the last closed 1h cell is R9** (contract.py:352-354; cell from xs.py:310) | **yes**: contract warning; 4 of 24 desk ideas cite it | **mismatch** -> RL-RB1-1H (re-test under the live definition); REP-RB1-BN (evidence definition, new universe) |
| **R-RB-2** (C) | same 4h flush event; path: 7-day low still ahead, then a rebound | desk reasoning on the 1h cell (the snapshot prints only the 1h cell, snapshot.py:179-186) | **yes**: 5 of 24 desk ideas | **mismatch** -> RL-RB2-1H |
| R-RB-3 (C) | 4h cell path after a 4h flush | packet in 1h-R9 states (7 / 63) | shown | mismatch; descriptive rule, no registered test -> D-RULE-8 (transfer share) and a packet fix |
| R-RB-4 (C) | 4h flush + funding / OI pattern | desk | yes (1 idea) | mismatch; holdout pattern n = 4 -> POW |
| R-RB-5 (C) | 4h flush, then a 4h EMA20 cross | packet in 1h-R9 states | shown | mismatch; folded into RL-RB2-1H's arms |
| R-PX-8 (C) | **daily** cells (dow_regime_study.py:195, label(..., 24.0)) | packet in 1h-R9 states | shown | mismatch; descriptive path rule -> D-RULE-8 (daily vs 1h R9 shares) |
| **R-BOS-3** (C) | cell of the last closed **4h** bar (bos_regimes_study.py:135-138) | packet in 1h cells R3 / R6 / R9 (21 / 63) | shown; 2 desk ideas | **mismatch** -> RL-BOS-1H (re-label the same trades: a re-measurement) |
| R-BOS-4 (C) | 4h cell or 4h vol tercile | packet in 1h cells R1 / R4 / R7 (21 / 63) | shown | mismatch -> RL-BOS-1H arm |
| R-STRESS-4 (C) | **start-of-day** 1h cell (the 00:00 UTC row; stress.py:572-576) | packet matches the **current** 1h cell R8 / R9 (14 / 63) | shown; the shock sleeves are not live | mismatch; LOW (no live shock sleeve) -> D-RULE-7 |
| R-ANA-3 (C) | 1h cell R9 **and** dd30 < -20 %, rv pct > 0.95, funding pct < 0.10, weekend, BTC | packet: 1h cell R9 on Sat / Sun for any crypto (2 / 63); the other conditions are dropped | shown | condition loss -> D-PKT-5 |
| **R-PX-10** (A, active) | first 1h close beyond the prior UTC day's **floor pivot** R1 / S1 (not a cell) | parsed as **cell R1** (playbook.py:191); shown only when the 1h cell is R1 (7 / 63); the geometry desk prints it as text | shown in the wrong context; 2 desk ideas | **parse bug** -> D-PKT-1; evidence re-read -> REP-PX10-BN |
| R-MAP-1 (B) | any v0 cell R1-R9 | parsed as {R1, R9} | no (machine rule, an 'expect') | parse bug -> D-PKT-2 |
| R-MAP-3..7 (B / C) | start-of-day 1h cell (strategy_panel.py:238-243; regime_specs.py:9) | gate: start-of-day 1h cell (gate.py:11-13, :118-130) | **no**: they name zscore / rsi reversion, tsmom, ema_stack, funding / OI, weekend fades, geo_struct and shock_regime; every live sleeve gates as zoo_ensemble (decision.py:74-75) | definitions match; LOW -> D-RULE-6 |
| R-TREND-1 (B) | 1h v0 cell at entry (H-WS16-8) | packet 56 / 63; live sleeve | yes | match. The packet also shows the cell-avoid rules above next to it, which contradicts it for trend candidates -> D-PKT-4 |
| **R-PX-2** (B, machine) | dev = log(c / EMA48) / sd240 on 1h (H-T1); evidence = 1h MR strategies with their own exits (zscore_reversion) | gate **blocks 4h trend-sleeve entries** whose side is against a >= 2σ 1h dev (gate.py:470-479, dev from :413) | **yes**: 41 blocks in BIASES.md (mean -0.16 R, hit 0.46, forward) | same formula, different population -> RL-PX2-TREND |
| R-PX-9 (B, machine) | weekend-move strategies; H-WS16-9 (trend weekend block: no effect) | gate block, with sleeve exemptions (decision.py:80-90) | yes (636 blocks) | match; DUP (H-GATEX-10/11) |
| **R-VOL-1** (A) | weekend RV / Friday σ̂ (H-W1, last evidence 2026-11-07) | packet prints central σ/h x weekend m (session.py:296; m = wk_m, frame.py:84) | yes (packet; weekend MM calls) | number differs from the rule's statistic -> AUD-WKM (the printed number) and OLD-VOL1-F (the rule on new weekends) |
| R-ML-1 (B, machine) | daily weekday factors on UTC days | gate central variance x factor (gate.py:151-160, :506) | yes | match; DUP (H-VM6, H-DS4, H-TRT-WKND-L) |
| R-VOL-2 / R-VOL-3 / R-WS04-1 (A) | WS04: clock log-HAR preferred at 1h / 4h; robust_bc is the fallback | stop sigma spec robust_bc, shadow loghar_cr_range, switch gated from 2026-12-11 (settings.yaml:111-115; sigma.py:150-161) | yes | the rule prefers the shadow; DUP (sigma shadow) -> D-RULE-3 (which spec is in force) |
| R-EXEC-1 (B) | H-X1: resting intrabar touch vs close-confirmed, on last-price 1h bars | resting stop, **MarkPrice** trigger | yes | trigger differs from the evidence; covered by H-MEC-WICK (mark avoids wicks); REP-WICK-F extends it |
| R-EXEC-2 (B, machine) | H-JD4: 1.5 daily σ stop, 3R, 168-bar cap | gate p_tp at the live stop, 3R reference, 1,344 bars (gate.py:41-48) | yes | geometry differs; DUP (H-AUD-PTP audited the live p_tp: calibrated) |
| R-WS05-2 (B) | release jump intensity; the THEN says 'stops tighter than 2 σ_1h' | D2 gate: 2σ **of the intent's horizon** (gates.py:3-4) | yes (atx live) | wording differs; for 4h intents the live floor is 2σ_4h -> D-RULE-4 |
| R-FLOW-2 (C) | 1m liquidation notional > trailing-24h p99 with >= 3 prints; 60 min | D3 Hawkes intensity gate; desk tape's 60-min test (tape.py:12, :108) | yes (desk: most cited) | evolved by design; DUP (H-AUD-D3, H-REP-D3SE-BN, D3X running) |
| R-XS-2 / R-XS-3 (B) | 23 universe-L perps, 4h / 24h, v3 / v4 | desk xs.py on the whole desk universe, incl. small alts; TradFi against its own basket (xs.py:10, :392-394) | yes (desk boilerplate; 3 + 2 ideas) | universe differs -> REP-XS2-BN |
| R-PX-4 (B) | levels within 1σ; prior-day / week extremes, first touch, 15 min (H-GEO9, H-VZ*) | desk geometry text and ideas | **yes**: the most cited rule (8 of 24 ideas) | definitions match; evidence on universe L only -> REP-PX4-BN |
| RS flag (xs.py:48, rs_sigma_4h_abs 2.5) | nominal 1.24 % | fires 2.1-2.2x nominal (READAUD, REP-RSF-BN) | yes | known; TradFi open -> REP-RSF-TF |

## 5. Screening results

- **D (13).** Most of what the rule audit found has an exact answer: two parse bugs, a dropped set of conditions, label provenance, which rules bind live, and cross-tabs. Section 7 lists them. They need no prior and no trial count.
- **DUP (13):**
  - R-PX-9 (H-GATEX-10/11, H-WS16-9);
  - R-ML-1 weekday factors (H-VM6, H-DS4, H-TRT-WKND-L);
  - R-EXEC-2's p_tp (H-AUD-PTP);
  - R-FLOW-2 / D3 (H-AUD-D3, H-REP-D3SE-BN, D3X);
  - R-WS04-1's switch (sigma shadow);
  - R-EXE-1 / R-EXE-2 peg costs (COSTAUD, COSTTRT, COSTREP);
  - REP-FREAD-TF (void by its own rule), REP-FREAD-XV (data-blocked), MEC-TPWICK (supports): XVREP, reported at c4b259d;
  - REP-D3PX-BN, AUD-D3PX, AUD-D3FS, REP-D3SE-XV (D3X, registered at 37be4c4);
  - the MRA-SIG-2 forward re-read (MRA-SIG-2-L);
  - R-VOL-8 (H-RL2 forward);
  - R-XS-3 for the v4 model (H-XS4);
  - the forward read of avoid-rule blocks (H-DCAL-1);
  - R-VOL-20 against robust_bc x 24 (MRA-SIG-2-QL).
- **LOW (11).** The rule binds no live decision or no decision would use the answer:
  - R-AVOID-4 (session tilt), R-AVOID-3 / -5 (Cipher dots), R-KFD-1 / -2, R-NEWS-5 / -7, R-BUDGET-1, R-PD-4 / -5;
  - R-SYN-2 (the live sleeve picks no champion);
  - R-STRESS-4 (no live shock sleeve);
  - an R-MAP-3..7 re-test (never binds live);
  - R-ROUGH-1.
- **POW (6):**
  - R-VOL-28 (7 Fridays since the evidence);
  - R-WS05-2 / R-GEO-3 (about 4 releases since November);
  - R-VOL-2's weekend Kupiec read (8 weekends);
  - H-RB1 on Bybit after 2026-11-15 alone (about 7 flush events);
  - RL-PX2-TREND on Bybit universe L alone (a handful of HO blocks; Binance is added instead);
  - R-EXEC-1 on live stops (12 trades).
- **POSTHOC (2):** the TradFi MEC-WICK replication (REPL-2b printed the TradFi Delta); TAILX on Binance without filler bars (REPL's post hoc lead).
- **EXH (2):** the v0 cell as a vol-forecast conditioner; a Binance taker-ratio cross-sectional characteristic (META3: the reopen condition names Bybit's own taker flow).
- **VAR (4):** BTC 2017-2020 and Deribit (arms of REP-HOD-X); the TradFi 1h / 4h disagreement (arm of REP-REG2-X); R-RB-5 (arm of RL-RB2-1H).
- **DATA (3):** section 9.

## 6. Full specifications, top 20 (ranked by EIV)

| rank | id | programme | kind | prior | V | F | L | EIV | judged power |
|---|---|---|---|---|---|---|---|---|---|
| 1 | REP-WICK-F | FWDREP | replication (forward) | 0.200 | 3 | 0.9 | 1 | 0.560 | 0.80 |
| 2 | REP-MARKGAP-F | FWDREP | replication (forward trait) | 0.200 | 3 | 0.9 | 1 | 0.560 | 0.75 |
| 3 | RL-RB1-1H | RULELIVE | desk audit | 0.150 | 4 | 0.8 | 2 | 0.520 | 0.70 |
| 4 | AUD-HOD-4H | SIGREP | desk audit (re-measurement) | 0.150 | 3 | 0.9 | 2 | 0.445 | 0.80 |
| 5 | RL-RB2-1H | RULELIVE | desk audit | 0.150 | 3 | 0.8 | 2 | 0.400 | 0.70 |
| 6 | REP-RB1-BN | RULELIVE | replication | 0.167 | 3 | 0.7 | 2 | 0.390 | 0.50 |
| 7 | OLD-VOL1-F | OLDREAD | replication (new period) | 0.200 | 2 | 0.9 | 1 | 0.380 | 0.40 |
| 8 | REP-REG2-X | SIGREP | replication | 0.200 | 2 | 0.9 | 1 | 0.380 | 0.95 |
| 9 | RL-PX2-TREND | RULELIVE | desk audit | 0.120 | 4 | 0.7 | 2 | 0.376 | 0.50 |
| 10 | REP-PX10-BN | OLDREAD | replication | 0.200 | 2 | 0.8 | 2 | 0.360 | 0.90 |
| 11 | REP-HOD-X | SIGREP | replication | 0.200 | 2 | 0.8 | 1 | 0.340 | 0.90 |
| 12 | REP-RSF-TF | SIGREP | replication | 0.200 | 2 | 0.8 | 1 | 0.340 | 0.70 |
| 13 | REP-TFPEG-F | FWDREP | replication (forward) | 0.200 | 2 | 0.8 | 1 | 0.340 | 0.70 |
| 14 | AUD-WKM | OLDREAD | desk audit | 0.117 | 3 | 0.8 | 2 | 0.320 | 0.80 |
| 15 | REP-XS2-BN | OLDREAD | replication | 0.183 | 2 | 0.8 | 1 | 0.313 | 0.85 |
| 16 | REP-SIG2-TF | SIGREP | replication | 0.200 | 2 | 0.7 | 1 | 0.300 | 0.60 |
| 17 | RL-BOS-1H | RULELIVE | desk audit (re-measurement) | 0.133 | 2 | 0.8 | 2 | 0.253 | 0.60 |
| 18 | REP-PX4-BN | OLDREAD | mechanical | 0.100 | 3 | 0.7 | 2 | 0.250 | 0.90 |
| 19 | OLD-VOL3-HL | OLDREAD | mechanical | 0.100 | 2 | 0.9 | 1 | 0.200 | 0.75 |
| 20 | REP-CSPOT-F | FWDREP | replication (forward trait) | 0.200 | 1 | 0.8 | 1 | 0.180 | 0.85 |

Families below are registry `family` labels. Each maps to one research/ledger/trials.yaml family by its regex: DESKAUD, TRAIT, vol, regime -> FORECAST; post_cascade, execution -> TREND_OVERLAY; ws16_trend, trend_breakout -> TREND; bos_regime, intraday_geometry -> GEOMETRY; calendar -> CALENDAR; xs_network -> XS.

---

### 1. REP-WICK-F (FWDREP primary): last-only stop crossings are wicks, on January-February 2027

- **Claim.** H-MEC-WICK replicates on a new period. At 1h resolution, after an hour in which last crossed a stop level and mark did not, last is back on the safe side at the next hour's close more often than after hours where both crossed.
- **H0 / H1.** Delta = P(safe at +1h | last-only) - P(safe at +1h | both) <= 0.10 / Delta > 0.10, in both internal parts (January, February).
- **Comparator.** REPL-2b's frozen `repl2b.wick` units and statistic (research/reports/repl2b_2026-12-29.md:45, :88-93), unchanged. Live: R-EXEC-1's MarkPrice trigger (crates/at-exec; R-EXEC-1 in rules.yaml).
- **Data.** Lake 1h mark and last bars, 92 Bybit perps, accruing passively. Window: 2027-01-01..2027-02-28. Synthetic stop levels exactly as REPL-2b defines them.
- **Test.** As REPL-2b: day-clustered bootstrap of Delta; Holm with REP-MARKGAP-F.
- **Segments.** Clean only, with an internal split by month (META3's strict rule: both parts).
- **Family.** DESKAUD (FORECAST), as H-MEC-WICK.
- **Prior.** Analyst 0.75 (Delta was 0.33 / 0.26 against a 0.10 bar on 1,903 / 15,650 units) -> 0.250, capped at **0.20**.
- **MDE.** REPL-2b's Part B SE was about 0.013 on 44 days. Two months of 92 perps give a similar SE, so MDE about 0.03 above the bar.
- **Decision changed.** The pending mark-vs-last stop trigger choice (PIPELINE queue items 4 and 9; the user's call). A replication on new months makes 'keep MarkPrice' a two-period fact.
- **Null teaches.** A December-only artefact (Christmas thin books) would show up as Delta near 0 in January. The trigger question then reopens with minute data (section 9, item 2).
- **Read.** On or after 2027-03-02. No loop needed, because the lake keeps 1h bars.

### 2. REP-MARKGAP-F (FWDREP): the per-coin mark / last disagreement persists into 2027

- **Claim.** H-TRT-MARKGAP replicates forward: each coin's share of stop crossings where mark and last disagree in December 2026 rank-predicts its share in January-February 2027.
- **H0 / H1.** Spearman <= 0.30 / > 0.30 (RISKTRT's registered bar), across the same 55 crypto coins.
- **Comparator.** RISKTRT's frozen per-coin December shares (src/ai_trader/research/risktrt/markgap.py; report :19).
- **Data.** Lake 1h mark / last, 2027-01-01..02-28.
- **Test.** Spearman with a coin bootstrap; Holm with REP-WICK-F.
- **Segments.** Clean only. Internal split: January and February each against December.
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.70 (rho 0.70 Oct-Nov -> Dec) -> 0.233, capped at **0.20**.
- **MDE.** With 55 coins, SE(rho) about 0.10, so MDE about 0.25 above the bar. That is adequate only if rho stays near 0.6-0.7.
- **Decision changed.** Whether a per-coin trigger (mark for high-disagreement coins) is defensible. That is the user's call (PIPELINE queue item 9).
- **Null teaches.** If the trait does not persist, the trigger choice must be per class at most, not per coin.

### 3. RL-RB1-1H (RULELIVE primary): R-RB-1 as the desk applies it (any long in a 1h-R9 cell)

- **Claim.** R-RB-1's warning holds under its live definition: longs taken at a close while the symbol's last closed **1h** v0 cell is R9 have negative mean net R, and are worse than matched longs outside R9.
- **H0 / H1.** Mean net R >= 0, or the difference vs matched non-R9 longs >= 0 / both < 0. One-sided 5 % in each segment; supports only if it holds in both segments.
- **Comparator (live).** src/ai_trader/desk/contract.py:352-354 (warning when side == long and cell == 'R9' and R-RB-1 not cited); the cell comes from src/ai_trader/desk/xs.py:285-320 (regime_cells, `label(enrich_min(b), 1.0)` at :310).
- **Evidence definition (for the companion arm).** post_cascade_study.py:120-123 (4h frame, `label(f, 4.0)`), :145 (flush_events).
- **Data.**
  - Primary: Binance 1m klines aggregated to 1h and 4h, 180 perps, 2021-01-01..2026-12-19. **This universe did not produce H-RB1.**
  - Arm: Bybit universe L, 1h (a re-measurement: the same bars as H-RB1, different events).
- **Test.**
  - Units: the first 1h close of each 1h-R9 episode (debounced as the labeller does); arm: every 4h close inside an episode, episode-clustered.
  - Trade: post_cascade_study's walk, with `flush_events` replaced by the 1h-R9 entry rule. Long at the close, stop under the episode's low to date minus 0.25σ_4h, 2R target, 5-day time stop, 7.5 bp per side.
  - Matched controls: longs at random closes outside R9, same symbol and month, same geometry.
  - SEs: week-clustered; Holm over the two arms.
- **Segments.** IS 2021-01..2026-06; HO 2026-07-01..2026-12-19.
- **Family.** post_cascade (TREND_OVERLAY), as H-RB1.
- **Prior.** Analyst 0.45. The flush effect was real (IS -0.19 R [-0.36, -0.00], HO -0.34), but a 1h-R9 cell is about ten times broader than a flush and dilutes it. -> **0.150** (cap 0.30).
- **MDE.**
  - IS: thousands of episodes, about 260 week clusters, sd about 1.2 R, SE about 0.02 R -> MDE about 0.05 R.
  - HO: 24 weeks, SE about 0.06 R -> MDE about 0.15 R.
- **Decision changed.**
  - Supports: keep the contract warning on the 1h cell.
  - Otherwise: move the warning to the evidence definition, i.e. a 4h flush event, which needs a 4h OI read in the desk contract. That is desk tooling, not the packet, so there is no LLM track-record reset.
  - Either way, R-RB-1's WHEN gets an explicit label.
- **Null teaches.** The flush effect does not extend to the broad 1h-R9 state. Desk ideas that cite R-RB-1 on a 1h-R9 read are leaning on evidence that does not apply.
- **Look-ahead.** The 1h cell uses closed bars only (xs.py `closed()`). The episode low to date is known at entry.

### 4. AUD-HOD-4H (SIGREP primary): does the hour-of-origin under-statement survive at the trend stop unit?

- **Claim.** MRA-SIG-2-HOD at the 4h stop unit. Measured from the six 4h-close origins with the live 4h stop sigma, the realised next-24h variance relative to 6 x σ_4h² depends on the origin hour. The 08 or 12 UTC origins under-state most.
- **H0 / H1.** Spread (max minus min over the six origin hours of the mean ln ratio) <= 0.08 / > 0.08, with the maximum at 08 or 12 UTC, in both segments. A permutation null over hour labels corrects the upward bias of max-minus-min.
- **Comparator.**
  - Stop distance: src/ai_trader/agent/trend_sleeves.py:71 (STOP_K 4.0), :237-239 (stop_k), :351 (stop = px x exp(-side k σ_t)).
  - σ_4h: the sleeve's sigma4 (agent/session.py:296 prints risk σ/4h).
  - MRA-SIG-2-HOD's statistic code (modelrisk `sig.hod_stat`), reused with 4h origins.
- **Data.** Bybit universe L 4h bars 2021-07..2026-12 (MRA-SIG-2's window), plus the Binance 4h cache as an arm on a new universe.
- **Test.** Wald test over hour dummies with day-clustered SEs; permutation p for the spread; Holm over the Bybit and Binance arms.
- **Segments.** IS / HO at 2026-07-01.
- **Re-measurement flag.** The Bybit arm uses the same bars as MRA-SIG-2 at a different unit and origin grid. The Binance arm is new data.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.45. TAILX showed 1h per-coin traits vanish at 4h, so a 1h-origin pattern may not survive a 4h sigma that already averages hours. -> **0.150**.
- **MDE.** MRA-SIG-2-HOD had p 3e-27 / 4e-22 at 1h. At 4h there are six times fewer origins. Spread SE about 0.02 IS / 0.05 HO -> MDE about 0.05 / 0.12. The HO is marginal against 0.08.
- **Decision changed.**
  - Supports: an hour-of-origin factor in the trend stop sigma (a risk-engine version, the user's call). Today 12 UTC entries are effectively tighter in true-σ units, and R-TREND-1 notes 12 UTC is the sleeve's best close.
  - Null: no change. The 1h HOD finding stays a read-out label only.
- **Null teaches.** The hour-of-day bias is a 1h-sigma artefact that the 4h stop already absorbs.

### 5. RL-RB2-1H (RULELIVE): R-RB-2's 'the low comes later' under the 1h-R9 entry the desk uses

- **Claim.** After the first 1h close of a 1h-R9 episode, the 7-day low is still ahead. The median further drop to it is at least 3 %, and it comes at least 24 hours later.
- **H0 / H1.** Median further drop >= -3 % or median time-to-low < 24 h / median drop < -3 % and time-to-low >= 24 h, in both segments.
  - R-RB-2's flush numbers were -8.7 % at 54 h. The bar is set lower for the broader state.
- **Arms.**
  - R-RB-5: a short at the first 1h close back below the 4h EMA20 after a >= 1.5σ rebound, net R vs matched random shorts.
  - The same statistic on 4h-flush events on Binance, shared with REP-RB1-BN.
- **Comparator.** As RL-RB1-1H (contract.py:352-354, xs.py:310). R-RB-2's numbers come from post_cascade_study's path code.
- **Data.** Binance 1h / 4h cache (primary); Bybit L arm (re-measurement).
- **Test.** Medians with an episode bootstrap, week clusters; Holm over the arms.
- **Segments.** IS / HO at 2026-07-01.
- **Family.** post_cascade (TREND_OVERLAY).
- **Prior.** Analyst 0.45 -> **0.150**.
- **MDE.** On the median drop, IS SE about 0.2 pp and HO about 0.6 pp, so about 1.5 pp in the HO.
- **Decision changed.** The desk's timing of long entries after a sell-off. 5 of 24 desk ideas cite R-RB-2. If it fails, the desk stops reading a 1h-R9 print as 'wait for a lower low', and R-RB-2's WHEN is restated as a 4h flush.
- **Null teaches.** The path claim belongs to forced-liquidation flushes, not to a high-vol down state.

### 6. REP-RB1-BN (RULELIVE): H-RB1, as registered, on 180 Binance perps

- **Claim.** The rebound long after a 4h flush (the evidence definition) loses on a new universe.
- **H0 / H1.** Mean net R >= 0 / < 0, in both segments. Secondary: worse than matched R9 random longs.
- **Comparator.** post_cascade_study.py:145 (flush_events) and its trade walk, run unchanged on Binance frames. The OI leg comes from 5m sum_open_interest resampled to 4h, known at the 4h close.
- **Data.** Binance 1m klines -> 4h; 5m metrics -> 4h OI. The trailing-1y percentile needs a year of history, so the effective start is 2022-01 for majors and listing + 1y for alts.
- **Test.** As H-RB1: week-clustered CI.
- **Segments.** IS 2022..2026-06; HO 2026-07..12-19.
- **Family.** post_cascade (TREND_OVERLAY).
- **Prior.** H-RB1 survived both segments. Analyst 0.50 -> **0.167** (cap 0.20). A smaller effect is expected on smaller coins.
- **MDE.**
  - IS about 2,000 events (Bybit's 4.9 per coin-year x about 450 coin-years): SE about 0.05 R -> MDE 0.12 R.
  - HO about 300-400 events in 24 weeks: SE about 0.12 R -> MDE 0.30 R. The HO is underpowered against -0.19 R.
- **Later read (IP-1).** Binance 2027-01..06, once the refresh lands (section 9, item 1).
- **Decision changed.** Whether R-RB-1 keeps grade B when RL-RB1-1H moves the contract to the flush definition. A contract check on a rule that fails replication would be pointless.
- **Null teaches.** H-RB1 is a liquid-coin or Bybit-specific fact. Restate R-RB-1's scope.

### 7. OLD-VOL1-F (OLDREAD): R-VOL-1 (grade A, last evidence 2026-11-07) on the weekends since

- **Claim.** H-W1's registered criterion on new weekends: median weekend rv_ratio < 0.9, and more than 60 % of coin-weekends below 1.
- **H0 / H1.** As H-W1's success rule (hypotheses.yaml H-W1), on weekends Fri 17:00 ET 2026-11-13 .. Sun 2026-12-27 (7 weekends).
- **Comparator.** H-W1's rv_ratio code (research.calendar weekend window; Friday-close σ̂ as H-W1 defines it).
- **Data.** Bybit 92 perps (lake 1h). Binance 180 perps to 12-19 (6 weekends) as a new-universe arm.
- **Test.** The registered criterion; a weekend-clustered sign test as the inference.
- **Segments.** One clean window. Internal split: November and December weekends.
- **Family.** calendar (CALENDAR), as H-W1.
- **Prior.** Analyst 0.65 -> 0.217, capped at **0.20**.
- **MDE / power.** With 7 weekend clusters, a sign test needs 7 of 7 for p < 0.01 and 6 of 7 for p 0.06. Judged power 0.4. Christmas and New Year weekends are atypical.
- **Later read (IP-1).** Weekends 2027-01..06, read on or after 2027-07-05 (passive, lake).
- **Decision changed.** The weekend multiplier in the packet's central sigma, and the desk's weekend calls ('calm weekend = MM'). A failure prompts a check of the multiplier's estimator, which AUD-WKM audits directly.
- **Null teaches.** With power 0.4, a null mostly teaches 'not yet'. A sign flip (more than half above 1) would matter.

### 8. REP-REG2-X (SIGREP): 1h vs 4h v0 label disagreement on new universes

- **Claim.** MRA-REG-2 replicates: the 1h and 4h v0 labels disagree at >= 20 % of common 4h closes (lower 95 % bound > 15 %).
- **Arms (Holm).**
  - Binance 180 perps (primary).
  - Bybit TradFi perps (sessions and gaps).
  - **The R9 transfer share:** P(4h cell = R9 | 1h cell = R9), and the reverse. Reported with its CI; this is the number RULELIVE needs.
- **Comparator.** MRA-REG-2's code (modelrisk; regimes.label at 1.0 and 4.0 on the same frames, compared at common 4h closes).
- **Data.** Binance 1h / 4h cache; lake TradFi 1h / 4h.
- **Test.** As MRA-REG-2: day-clustered CI of the share.
- **Segments.** IS from 2022-01-01 (MRA-REG-2's start); HO 2026-07..12-19.
- **Family.** regime (FORECAST), as MRA-REG-2.
- **Prior.** Analyst 0.80 (near-mechanical: same labeller, same thresholds) -> 0.267, capped at **0.20**.
- **MDE.** Lower bounds within 0.5 pp on Binance. The TradFi arm is smaller.
- **Decision changed.** Whether the RULELIVE label fixes are universal or a quirk of universe L, and how large the R9 transfer gap is on the coins the desk trades beyond L.
- **Null teaches.** If alts disagree less, the cell-rule mismatch matters mainly for majors.

### 9. RL-PX2-TREND (RULELIVE): does R-PX-2's block help the live trend sleeve?

- **Claim.** Under the live definition, the block saves R. A trend-sleeve entry taken at a 4h close where the 1h deviation opposes the side by >= 2σ does worse than the same signal entered at the next close where the block would not fire. That later entry is what the live gate produces.
- **H0 / H1.** Paired difference (immediate entry R minus delayed entry R, in units of the immediate stop) >= 0 / < 0, in both segments.
  - Signals that flip before an unblocked close count as 'no trade' (0 R).
- **Comparator.**
  - src/ai_trader/execution/gate.py:470-479 (block), :90 (DEV_SPAN 48, DEV_STD 240), :413 (dev_1h at the decision bar);
  - decision.py:74-75 (the sleeves gate as zoo_ensemble);
  - agent/trend_sleeves.py:313-351 (walk: entries, stops, signal-flat exits).
- **Data.** Bybit universe L 2020-2026 (the sleeve's own universe; re-measurement on known bars). Binance 180 perps on the cache, with the sleeve run unchanged (new data).
- **Test.**
  - Flag every walk entry where the R-PX-2 condition holds at the decision bar.
  - Replay the delayed entry as the gate would produce it.
  - Week-clustered paired t; Holm over the two universes.
- **Segments.** IS / HO at 2026-07-01.
- **Family.** ws16_trend (TREND).
- **Prior.** Analyst 0.36. The block's forward record (41 blocks, -0.16 R counterfactual) leans its way, but the evidence population is different. -> **0.120**.
- **MDE.**
  - The paired difference is mostly the price move between two closes, so its sd is about 0.3 R, far below a trade's 4 R.
  - Bybit L: about 100-150 flagged entries IS -> SE 0.03 R -> MDE 0.07 R. HO about 10 flagged entries.
  - Binance: about 8x the count, HO about 60 -> MDE about 0.10 R.
- **Later read (IP-1).** H-DCAL-1 (forward blocks vs taken trades from 2027-01-01) plus a frozen copy of this paired statistic on 2027 entries, read with H-DCAL-1.
- **Decision changed.** Keep, warn-only, or exempt the trend sleeves from R-PX-2 (a gate version; the user's call, because it touches the live sleeve).
- **Null teaches.** R-PX-2 is a rule about mean-reversion strategies. Applying it to trend entries is either neutral, so it can be exempted to save complexity, or costly.

### 10. REP-PX10-BN (OLDREAD): R-PX-10 (grade A) on 180 Binance perps

- **Claim.** Non-superiority replicates. After the first 1h close beyond the prior UTC day's floor pivot R1 / S1, signed drift over the next 4h minus a distance-matched placebo is below 0.10σ_1h.
- **H0 / H1.** Pivot minus placebo >= 0.10σ / < 0.10σ (H-D7F-3's margin), as TOST one side, in both segments. Secondary: the gross 4h drift is not above +0.05σ.
- **Comparator.** H-BO1 / H-D7F-3's event and placebo code (research/d7f.py; trend_state_space report). The geometry desk prints the rule as text (desk/geometry.py:1-2, :412).
- **Data.** Binance 1h cache, 180 perps.
- **Test.** As H-D7F-3: day-clustered SE, one-sided non-superiority.
- **Segments.** IS / HO at 2026-07-01. Plus Bybit 92 perps after 2026-11-28 (the post-evidence window) as an arm.
- **Family.** trend_breakout (TREND), as H-BO1.
- **Prior.** Analyst 0.60 -> **0.20** (cap).
- **MDE.** About 110k IS and 15k HO events. SE about 0.01σ, so power near 1 against the 0.10 margin.
- **Decision changed.** The geometry desk's 'pivots are not S/R'. The desk's 'S/R from many angles' prior keeps or drops floor pivots as an angle. Note D-PKT-1 first, because the packet files this rule under the wrong context.
- **Null teaches.** Pivots carry continuation on smaller coins (a crowding effect?). The rule gets a universe scope.

### 11. REP-HOD-X (SIGREP): MRA-SIG-2-HOD on new universes and periods

- **Claim.** The hour-of-origin pattern replicates: the spread of mean ln(realised 24h var / (24 x σ_1h²)) over origin hours > 0.10, peaking in 10-14 UTC.
- **Arms (Holm).**
  - Binance 180 perps 2021-2026 (primary, both segments);
  - BTC 2017-08..2020-03 from the Binance lake 1h (before every Bybit sample; LLM in-sample only);
  - Deribit BTC / ETH 1h 2020-01..2026-10.
- **Comparator.** modelrisk `sig.hod_stat` with robust_bc σ_1h computed by research.frame.add_robust_vol on each venue's 1h bars (pin_base, as market_state.py:590-600 does for the card).
- **Data.** As the arms.
- **Test.** Wald test over hour dummies, day clusters, permutation p for the spread.
- **Segments.** IS / HO at 2026-07-01 (the BTC 2017-20 arm is IS only and cannot carry a strict verdict).
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.70 -> 0.233, capped at **0.20**.
- **MDE.** On Binance about 0.02 IS / 0.04 HO. BTC 2017-20 about 0.08.
- **Decision changed.** Whether an hour-of-origin factor belongs in the sigma-unit read-out tool (a tool version, desk) for every venue the server package might use.
- **Null teaches.** The 12 UTC peak is a Bybit-universe or 2021-2026 feature.

### 12. REP-RSF-TF (SIGREP): the 4h relative-strength flag on TradFi perps

- **Claim.** H-AUD-RSF replicates on TradFi. The 4h flag (|rs_4h| / σ >= 2.5 against the TradFi basket) fires at more than 1.3x its nominal 1.24 %.
- **H0 / H1.** Firing ratio <= 1.3 / > 1.3 (READAUD's bar), in both segments. Secondary: the threshold that fires at 1.24 %.
- **Comparator.** src/ai_trader/desk/xs.py:48 (rs_sigma_4h_abs), :368 (flag), :392-394 (TradFi basket, >= 3 perps).
- **Data.** Lake 1h TradFi perps (count and first bar from the premise step).
- **Test.** As H-AUD-RSF: coin-hour panel, day clusters.
- **Segments.** IS / HO at 2026-07-01. If the TradFi history starts after 2025-07, IS is under a year.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.60 (gaps and session jumps likely make it misfire more) -> **0.20**.
- **MDE.** Depends on the TradFi count. At 20 perps x 1 year, SE(ratio) about 0.1.
- **Decision changed.** A separate TradFi threshold, alongside the pending crypto 3.1-3.25 (PIPELINE queue item 4).
- **Null teaches.** The TradFi basket's sigma is well scaled. Apply the crypto fix to crypto only.

### 13. REP-TFPEG-F (FWDREP): TradFi peg costs on January 2027

- **Claim.** H-REP-TFPEG replicates forward. Pegged entries on TradFi perps cost above the engine's 1.3 bp, and the two groups keep their order: index ETFs, mega-caps and gold (0.8-1.4 bp) cheaper than FX, sector ETFs and TLT (3.7-11 bp).
- **H0 / H1.** Pooled mean peg cost <= 1.3 bp, or the group order reverses / both > 1.3 bp and the order holds. January 2027 flow_3s; both halves of the month.
- **Comparator.** COSTAUD's peg simulator and COSTREP's frozen groups (commit 091d01a; research/reports/costrep_2026-12-29.md).
- **Data.** flow_3s TradFi, 2027-01-01..01-31. January survives pruning until about April.
- **Test.** As H-REP-TFPEG; Holm with REP-CSPOT-F.
- **Segments.** Clean only; internal halves.
- **Family.** execution (TREND_OVERLAY), as H-REP-TFPEG.
- **Prior.** Analyst 0.70 -> 0.233, capped at **0.20**.
- **MDE.** About 0.3 bp on the pooled mean (COSTREP's SE).
- **Decision changed.** The TradFi peg slip budget in E[R] (PIPELINE queue item 5).
- **Null teaches.** December holiday books inflated TradFi peg costs.
- **Read.** On or after 2027-02-03. **Register before 2027-01-01.**

### 14. AUD-WKM (OLDREAD primary): is the printed weekend central sigma calibrated?

- **Claim.** The packet's central sigma inside the TradFi weekend window (σ_rb,h x weekend m, session.py:296, frame.py:84) **under-states** realised weekend hourly variance. Median ln(realised / printed variance) > ln 1.15 per coin-weekend.
  - Why: R-VOL-2 and H-WS04-5 found weekend lower tails fatter than the shrunk sigma, and MRA-SIG-2 found sigma low just before vol returns.
- **H0 / H1.** Median ln ratio <= 0.14 / > 0.14, in both segments. Reported both ways: if it is < -0.14 the number over-states, which is also a finding, and the registration names it.
- **Comparator.** src/ai_trader/agent/session.py:296 and :304 (sigma_rb_h, wk_m in the state); research/frame.py:64-84 (wk_m = features.vol_models seasonal m); decision.py:307-308 (the packet line).
- **Data.** Bybit universe L 1h, 2020-2026, rebuilt point in time with add_robust_vol at each weekend's Friday 17:00 ET close. Binance 180 perps as an arm.
- **Test.** Weekend-clustered median CI; Holm over the arms.
- **Segments.** IS / HO at 2026-07-01 (about 26 HO weekends).
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.35 -> **0.117**.
- **MDE.** IS SE about 0.02 -> MDE 0.05. HO SE about 0.06 -> MDE 0.15. The HO is near the bar.
- **Decision changed.** A tool version for the weekend central sigma, if it is biased. It also informs the desk's 'calm weekend -> MM' read.
- **Null teaches.** The printed weekend number is fine, and weekend tail risk lives in the stop sigma (R-VOL-2), as designed.

### 15. REP-XS2-BN (OLDREAD): R-XS-2's backwards 4h momentum on 180 Binance perps

- **Claim.** H-XS1's mom24 rank IC at the 4h horizon is negative on a new, broader universe.
- **H0 / H1.** Mean IC >= 0 / < 0, in both segments. Secondary: low-vol IC > 0 at 4h.
- **Comparator.** H-XS1's IC code (research/xs_network report); the desk's xs text (desk/xs.py:24-25, :54).
- **Data.** Binance 1h cache -> 4h cross-sections, 180 perps (equal-weight basket relative).
- **Test.** Per-period Spearman IC, HAC SE.
- **Segments.** IS / HO at 2026-07-01.
- **Family.** xs_network (XS), as H-XS1.
- **Prior.** Analyst 0.55 -> **0.183**.
- **MDE.** IC SE about 0.002 IS / 0.005 HO -> MDE 0.005 / 0.013. Effect on L: -0.025 to -0.029.
- **Decision changed.** Whether the desk's 'read 24h relative outperformance as a mild fade' holds on the coins it scans beyond universe L, or gets scoped to L.
- **Null teaches.** Short-term reversal is a majors-only effect.
- **Exhausted-list note.** This replicates an existing survivor at a 4h horizon. It is not a new weekly characteristic (META3 E11 reopen rule untouched).

### 16. REP-SIG2-TF (SIGREP): MRA-SIG-2's sigma-unit scale on TradFi perps

- **Claim.** The printed 24h sigma-unit read-out (market_state.py:10, :356-359) runs large on TradFi perps too: B = E[y] - 1 > 0.15, with y = r_24² / (24 σ_1h²).
- **H0 / H1.** B <= 0.15 / > 0.15, in both segments. Secondary: ln of the mean ratio within ±0.05 (the level is unbiased).
- **Comparator.** MRA-SIG-2's code; market_state.py ret_sigma.
- **Data.** Lake 1h TradFi perps.
- **Test.** As MRA-SIG-2: day-block bootstrap.
- **Segments.** IS / HO, with a short IS if listings are recent.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.60 -> **0.20**.
- **MDE.** Depends on the count. About 0.1 at 20 perps x 1 year.
- **Decision changed.** The sigma-unit label for TradFi tokens in the desk card (a tool version).
- **Null teaches.** TradFi session structure changes the bias. Label crypto only.

### 17. RL-BOS-1H (RULELIVE): do R-BOS-3 / R-BOS-4's cell pools transfer from 4h to 1h cells?

- **Claim.** Re-labelling the same BoS trades with the 1h v0 cell at entry leaves each pool's mean net R within ±0.05 R of its 4h-cell value. The pools are R9 both sides, R6 both sides and R3 shorts (R-BOS-3), plus R1 / R4 / R7 longs (R-BOS-4).
- **H0 / H1.** |pool mean (1h) - pool mean (4h)| >= 0.05 R for some pool / < 0.05 R for every pool (TOST, Holm over pools).
- **Comparator.** research/bos_regimes_study.py:135-138 (4h labels) against the packet's 1h cell (decision.py:360-363 -> playbook.select with session.py:274's cell).
- **Data.** data/research/bos trade tables (1.2 GB, read per symbol).
- **Re-measurement flag.** Same trades, new labels; not new data.
- **Test.** Paired pool means with week-clustered bootstrap, both segments.
- **Segments.** IS / HO as the BoS study.
- **Family.** bos_regime (GEOMETRY).
- **Prior.** Analyst 0.40 -> **0.133**.
- **MDE.** In-sample pools of thousands of trades: SE of the paired difference about 0.02 R. HO pools are small (holdout z -0.3 to -1.0 originally).
- **Decision changed.** Keep showing R-BOS-3 / -4 on 1h cells, or restate their WHEN as '4h cell' and compute it in the packet (a packet version; the user's call). See also D-PKT-4: these rules sit next to R-TREND-1 for trend candidates.
- **Null teaches.** The BoS cell map is a 4h-label artefact, and the packet should stop showing it on 1h cells.

### 18. REP-PX4-BN (OLDREAD): R-PX-4's 'levels break slightly more often than they hold' on Binance

- **Claim.** At the first touch or sweep of the prior UTC day's high or low, the break rate (H-GEO9 / H-VZ definition) is >= 0.5 on 180 Binance perps.
- **H0 / H1.** Break rate < 0.50 / >= 0.50, one-sided at the lower bound, in both segments. Secondary: the 15-min continuation vs placebo (H-GEO9) has the same sign.
- **Comparator.** H-GEO9's level and placebo code (research/intraday_geometry report; desk/geometry.py:1-2, :298, :412).
- **Data.** Binance 1m klines (15-min outcome; read per symbol, never into the lake).
- **Test.** Day-clustered proportion.
- **Segments.** IS / HO at 2026-07-01.
- **Family.** intraday_geometry (GEOMETRY).
- **Prior.** Analyst 0.55. The cited holdout evidence is sign-only, so this is not a strict-survivor replication. -> 0.183, capped at **0.10** (mechanical).
- **MDE.** About 400k touches, about 1,100 day clusters: SE 0.005 -> MDE 0.012.
- **Decision changed.** R-PX-4 is the rule the desk cites most (8 of 24 ideas). If breaks are not >= 0.5 off universe L, the desk stops treating a level touch as 'more likely to break' on small coins.
- **Null teaches.** Holds beat breaks on thinner books, which would be the opposite prior for alts.

### 19. OLD-VOL3-HL (OLDREAD): R-VOL-3's 2-3 hour half-life on post-evidence data

- **Claim.** After a 1h bar with |z| >= 4, excess variance decays with a half-life below 6 h (R-VOL-3's review bar). The point estimate is in 1.5-4 h.
- **H0 / H1.** Half-life >= 6 h / < 6 h, on 2026-11-28..12-29 bars across 92 Bybit perps. Internal split by halves.
- **Comparator.** H-S4's decay fit (shock family code). The live D3 gate's slow kernel (half-life 51 min) and its ~2 h hold (gates.py:9-30) rest on the same physics.
- **Data.** Lake 1h, 92 perps (post-evidence window).
- **Test.** Exponential decay of the mean excess log variance with an event bootstrap, declustered.
- **Segments.** Clean only, internal halves.
- **Family.** vol (FORECAST).
- **Prior.** Analyst 0.60. H-S4 was 'not FDR-robust', so it is priced as mechanical. -> 0.20, capped at **0.10**.
- **MDE.** About 600 declustered events: SE(half-life) about 0.4 h.
- **Decision changed.** R-VOL-3 keeps grade A, or loses the half-life clause. It is a sanity check on the D3 gate's horizon.
- **Null teaches.** Post-shock vol lingers longer in this regime, so the gates' 2 h is too short.

### 20. REP-CSPOT-F (FWDREP): spot-book costs persist per pair into January 2027

- **Claim.** H-REP-COST-SPOT forward: December per-pair spot taker cost rank-predicts January's.
- **H0 / H1.** Spearman <= 0.50 / > 0.50.
- **Comparator.** COSTREP's frozen December per-pair costs (091d01a).
- **Data.** flow_3s spot, 2027-01.
- **Test.** Spearman, pair bootstrap.
- **Segments.** Clean; January halves.
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.80 (rho 0.986) -> 0.267, capped at **0.20**.
- **MDE.** Spearman SE about 0.05.
- **Decision changed.** Small: the spot cost overrides used by hedges and spot-perp work. Spot is not traded live.
- **Null teaches.** The trait is December-specific.
- **Register before 2027-01-01.**

## 7. Exact checks (no prior; run in D-RULELIVE-P, minutes)

| id | check | where | decides |
|---|---|---|---|
| **D-PKT-1** | R-PX-10's WHEN 'beyond R1/S1' parses as cell R1. Count the states that show it (simulated: 7 of 63, all R1) and confirm on 3 real packets | research/playbook.py:191 (`re.findall(r"\bR([1-9])\b", w)`); decision.py:350-366 | Fix the parser to read cells only from `regime.cell` / 'cell' phrases, or add `cells: []` to the rule. **This is a packet change -> PACKET_VERSION bump (the user's call)** |
| D-PKT-2 | R-MAP-1's 'R1-R9' parses as {R1, R9}. List every rule whose parsed cell set differs from its text's intent | playbook.py:191 | The same parser fix; bias-ledger scoping |
| D-PKT-3 | Packet rule roster per (cell, weekday) state, after MAX_PACKET_RULES = 8: which rules are cut, and which grade-A rules never appear | decision.py:69, :350-366 | Whether the 8-rule budget hides grade-A rules behind grade-C cell rules |
| D-PKT-4 | For trend candidates, the packet shows cell-avoid rules (R-BOS-3, R-STRESS-4, R-RB-*) beside R-TREND-1, which says 'no regime-cell filter'. Count the co-occurrences in the 1,402 journaled sessions | data/sessions; decision.py:350-366 | Packet hygiene: exclude rules whose scope names other strategies (packet version) |
| D-PKT-5 | R-ANA-3 is shown on any crypto in R9 at weekends. Its other conditions (BTC, dd30, rv pct, funding pct) are dropped by the parser | playbook.py:151-200 | Parser or rule scope |
| D-RULE-1 | For each active A/B rule: the latest verdict of each cited id per segment, and the rules whose grade rests on holdout rows that are 'inconclusive' under D7a | rules.yaml; hypotheses_results.jsonl | Grade review list for the desk (BIASES.md's 'grade overstates' table is the model) |
| D-RULE-2 | The provenance map of section 4 as data: `label_tf` and anchor (current / start-of-day / last-4h-close / daily) for every cell rule, from the evidence code | the files in section 4 | A `label_tf` field in rules.yaml (a schema change; desk) |
| D-RULE-3 | Which stop-sigma spec is in force today (spec_in_force(now)) and the switch gate's decision since 2026-12-11, against R-WS04-1's preference | risk/sigma.py:150-161; settings.yaml:111-115 | Whether R-WS04-1 / R-VOL-3 describe the live stop |
| D-RULE-4 | Does D2's '2σ of the intent's horizon' ever bind a live 4h trend intent (stop 4σ_4h >= 2σ_4h by construction) or a desk idea? R-WS05-2's text says 2σ_1h | live/gates.py:3-4; rules.yaml R-WS05-2 | Rule text vs gate wording |
| D-RULE-5 | R-EXEC-1's evidence (H-X1, last-price touch) vs the live MarkPrice trigger: state it in the rule's evidence and review fields | rules.yaml R-EXEC-1 | Rule text (H-MEC-WICK now carries the mark part) |
| D-RULE-6 | Confirm that no R-MAP cell rule can bind a live candidate (every live sleeve gates as zoo_ensemble) | gate.py:118-130; decision.py:74-75 | Mark R-MAP-3..7 as 'not applied live' in BIASES.md |
| D-RULE-7 | R-STRESS-4: start-of-day cell in its evidence vs current-hour cell in the packet. Count how often the two differ (Bybit L) | stress.py:572-576; session.py:274 | Packet text, if the shock sleeve returns |
| **D-RULE-8** | **Cross-tabs** on Bybit universe L, both segments: 1h-R9 vs 4h-R9 vs daily-R9 vs start-of-day-R9 at common timestamps, and the same for R3 and R6 (the cells R-BOS-3 names). Plus the lag from a 4h flush close to the first 1h-R9 close (D-RULE-9's hysteresis count) | regimes.py:56-91 (confirm_bars hysteresis) | Sizes the mismatch before RULELIVE registers: if 1h-R9 and 4h-R9 nearly coincide, RL-RB1-1H matters less |

## 8. Launch order and RAM

The machine has 31 GB. At 2026-12-29 the pilot saw about 4.6 GB free, with D3X + XVREP and DESKFIX-3 running (XVREP has since reported, c4b259d; D3X registered its tests at 37be4c4). Keep at least 1.2 GB free. Every job goes through `scripts/ops/governor.py`.

| order | item | when | slot / RAM | notes |
|---|---|---|---|---|
| 1 | **RULELIVE**: D-RULELIVE-P (D-PKT-1..5, D-RULE-1..8), then RL-RB1-1H, RL-RB2-1H, REP-RB1-BN, RL-PX2-TREND, RL-BOS-1H | now: the D-checks fit beside the running jobs; the tests start when D3X's run ends | D-checks light, under 400 MB. Tests `--mb 1200 --threads 1` | Builds the **Binance 1h / 4h cache** once: per symbol, 1m -> 1h / 4h, written to data/research/ide7_bn/ (outside the lake; about 0.4 GB), streaming one symbol at a time (peak about 300 MB). BoS tables are read per symbol |
| 2 | **FWDREP registration** (REP-WICK-F, REP-MARKGAP-F, REP-TFPEG-F, REP-CSPOT-F) | **before 2027-01-01 00:00 UTC** (their windows start then) | none now. Reads: WICK / MARKGAP from 2027-03-02, TFPEG / CSPOT from 2027-02-03, each under 600 MB | Ledger entries (passive) at registration. TFPEG / CSPOT read January flow_3s before pruning reaches it (about April) |
| 3 | **SIGREP**: AUD-HOD-4H, REP-REG2-X, REP-HOD-X, REP-RSF-TF, REP-SIG2-TF | after RULELIVE's cache exists | light, `--mb 900` | Lake 1h / 4h plus the cache. The TradFi arms are small |
| 4 | **OLDREAD**: AUD-WKM, OLD-VOL1-F, REP-PX10-BN, REP-XS2-BN, REP-PX4-BN, OLD-VOL3-HL | the next free light slot | `--mb 900`; REP-PX4-BN reads 1m klines per symbol (peak about 300 MB) | OLD-VOL1-F's later read is passive (2027-07) |

At most two of these at once beside the running pair. RULELIVE's cache build is the only step that touches the 3.2 GB klines, and it runs once.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Binance refresh**: 1m klines from 2026-12-19, 5m metrics from 12-19, funding from 11-30, 180 perps | about 110 MB a month of klines, about 30 MB a month of metrics, 1-2 MB funding | the HO extensions and later reads of REP-RB1-BN, RL-RB1-1H, REP-HOD-X, REP-XS2-BN, REP-PX10-BN, REP-PX4-BN; REPL-2b's FREAD-BN later read | medium: every month added raises HO power, and Binance keeps the history, so nothing is lost by waiting |
| 2 | Bybit 1m mark klines (repeated from META3 item 5) | 30-150 MB | minute-resolution MEC-WICK / REP-WICK-F | medium (the stop-trigger decision) |
| 3 | The Bybit all-perp collector (META3 item 1) | 20-40 MB now, about 1 MB a month | a longer mark / last history for MARKGAP-type traits; delisted coins for the R9 tests | high (retention), as META3 said |

Not needed: anything for FWDREP beyond the running lake. The TradFi arms use the lake as it is.

## 10. Below the cut (kept for later rounds)

- RL-STRESS4-SOD (if a shock sleeve returns).
- OLD-RB1-F: H-RB1 on Bybit flush events from 2026-11-15 (about 7 so far). Register as a later read when 40 have accrued.
- A meta-claim that cell-rule effects shrink when re-measured on 1h labels (pooled transfer ratio below 1). The decision is per rule, so it is folded into RULELIVE's per-rule tests.
- R-VOL-28 (Deribit Friday expiry) forward, once 26 Fridays have accrued after 11-15.
- The R-PX-2 block for desk ideas (not only the sleeve), once 30 desk ideas have been blocked or warned.

## 11. Caveats

- **The packet-state counts are simulated** from playbook.select over 63 states, before fired rules are prepended. D-PKT-3 replaces them with counts from real packets.
- **Desk-idea citations come from 24 ideas in 6 JSON files.** That is a small sample of what the desk cites. The snapshot boilerplate (R-FLOW-1 / -2 thousands of times) was excluded as text, not decisions.
- **Two RULELIVE candidates and AUD-HOD-4H re-use bars that produced earlier evidence.** They are flagged as re-measurements, and their Binance arms carry the new-data weight.
- **FWDREP's forward windows make it a February-March programme.** Its EIV ranks it high, but it yields nothing before then. Its only urgent step is registering before 2027-01-01.
- **The judged powers are rough.** They come from pilot counts and the source studies' SEs. Each premise step must replace them with a pilot SE of the same estimator (PS-1e).
