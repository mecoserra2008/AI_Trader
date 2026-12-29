# RULELIVE premise step D-RULELIVE-P (2026-12-29)

Charter v3 PS-1: comparators, reproductions, the 13 exact checks, counts, a pilot and PIT checks, committed **before** block RULELIVE is registered. Counts and mechanics only on the test windows. The pilot's outcomes come from Binance 2021, which every test excludes. They were seen before registering, and so were the label cross-tabs below. Nothing in rules.yaml, playbook.py, the packet, the gate, config or desk code was edited.

Code: `src/ai_trader/research/rulelive/` (common, bncache, frames, packets, core, premise, run, record). Outputs: `data/research/rulelive/premise_<part>.json` (git-ignored). Tests: `tests/test_rulelive.py`.

## 1. The 13 exact checks (descriptive D-ids)

| id | finding | where |
|---|---|---|
| **D-RL-PKT-1** | R-PX-10 (grade A) parses as cell {R1}: its WHEN names the floor pivot "R1 or S1" / "R1/S1". The packet shows it in 7 of 63 simulated states, all R1. In 191 real packets it was shown 23 times, every time because a symbol was in R1, and in every packet that had an R1 symbol. It never appears next to a pivot. | src/ai_trader/research/playbook.py:191; src/ai_trader/agent/decision.py:350-366 |
| **D-RL-PKT-2** | 17 active / provisional rules have parsed cells. Three parse wrongly: R-PX-10 (A) and R-PX-13 (B), pivot read as R1; R-MAP-1 (B), "R1-R9" read as {R1, R9}. | playbook.py:191 |
| **D-RL-PKT-3** | Real packets show 4-8 rules (8 in 92 of 191). Of 17 active grade-A rules that are not machine rules, **16 never appeared in any real packet**; the only one shown is R-PX-10, in the wrong context. The most shown are R-SYN-2 (181), R-BOS-3 (155), R-TREND-1 (138), R-EXIT-2 (136), R-OPX-4 (118), R-PX-8 (90), R-STRESS-4 (86). | decision.py:69 (MAX_PACKET_RULES 8), :350-366 |
| **D-RL-PKT-4** | All 191 packets had trend candidates. 138 show R-TREND-1 ("no regime-cell filter"). **All 138 also show a cell-avoid rule** (R-BOS-3 115, R-STRESS-4 69, R-BOS-4 60, R-PX-8 46, R-RB-3 40, R-RB-5 33). 190 of 191 show at least one. | data/sessions; decision.py:360-363 |
| **D-RL-PKT-5** | R-ANA-3 parses as {weekend, R9, drawdown}. Its BTC scope, dd30 < -20 %, rv pct > 0.95 and funding pct < 0.10 are dropped. It was shown in 20 packets, all on weekends with BTC in R9; the other three conditions were never checked. | playbook.py:151-200 |
| **D-RL-RULE-1** | 120 active / provisional A/B rules. 18 rest on no decisive holdout (every cited id's latest clean_holdout row is inconclusive or missing): R-EXEC-1, R-VOL-23, R-SIG-1, R-BUDGET-1, R-MAP-1, R-ML-5, R-SP-4, R-FLD-3, R-MMR-1, R-MMR-3, R-OPX-1, R-MMR-6, R-ANA-1, R-BOS-6, R-ROUGH-3, R-STRESS-3, R-WS05-2, R-EXE-3. None is grade A. | rules.yaml; hypotheses_results.jsonl at origin |
| **D-RL-RULE-2** | Label provenance (below). | evidence code vs live code |
| **D-RL-RULE-3** | The stop sigma in force is robust_bc on every date checked (12-10 to 12-29). The shadow loghar_cr_range has switch_on 2026-12-11, but the gated switch has not fired. R-WS04-1 / R-VOL-3 prefer the clock log-HAR, so they describe the shadow, not the live stop. | risk/sigma.py:150; config/settings.yaml:108 |
| **D-RL-RULE-4** | D2 floors a stop at 2 sigma of the intent's horizon. The 4h trend stop is 3.93-4.0 sigma_4h, so D2 can never bind it. R-WS05-2's THEN says "2 sigma_1h". | live/gates.py:3; rules.yaml R-WS05-2 |
| **D-RL-RULE-5** | R-EXEC-1's text says MarkPrice. Its evidence H-X1 used last-price touches. Live: slTriggerBy MarkPrice. The paper book uses the bar low / high as a stand-in. | crates/at-bybit/src/trading.rs:319; crates/at-exec/src/paper.rs:326 |
| **D-RL-RULE-6** | The gate's cell rules R-MAP-3..7 name zscore / rsi reversion, tsmom / ema_stack, funding / OI, weekend fades / geo_struct and shock_regime. None names zoo_ensemble, and every live sleeve gates as zoo_ensemble. **0 R-MAP applications in 191 journaled sessions.** R-PX-2 blocked 43 candidates there. | execution/gate.py:122; agent/decision.py:74 |
| **D-RL-RULE-7** | **Premise correction.** R-STRESS-4's evidence uses the 1h cell **at entry** (stress.py:884, join_asof backward on close_ts), not the start-of-day cell. The rule text says "start-of-day" and the ideation took the text. The packet's current 1h cell therefore **matches** the evidence; the rule text is what is wrong. For scale: the start-of-day cell differs from the current cell at 47 % of 1h closes (IS 47.4 %, HO 47.6 %, Bybit L). | research/stress.py:883-884; session.py:274 |
| **D-RL-RULE-8** | Cross-tabs on Bybit universe L (below). 1h-R9 is 4h-R9 only 57 % (IS) / 60 % (HO) of the time, and daily-R9 only 16 % / 11 %. | regimes.py:56-91 |

### D-RL-RULE-2: label provenance

| rule | evidence label | evidence code | live label | live code | match |
|---|---|---|---|---|---|
| R-RB-1 | 4h flush close | post_cascade_study.py:123 | 1h, last closed bar | desk/contract.py:353 (cell from desk/xs.py:310) | no |
| R-RB-2 | 4h flush close | post_cascade_study.py:145 | 1h | desk/xs.py:310 | no |
| R-RB-3 | 4h flush close, 4h cell path | post_cascade_study.py:123 | 1h | agent/session.py:274 | no |
| R-RB-4 | 4h flush close | post_cascade_study.py:259 | 1h | desk/xs.py:310 | no |
| R-RB-5 | 4h flush, 4h EMA20 cross | post_cascade_study.py:233 | 1h | session.py:274 | no |
| R-PX-8 | daily close | scripts/dow_regime_study.py:195 | 1h | session.py:274 | no |
| R-BOS-3 | last closed 4h bar | bos_regimes_study.py:138 | 1h | session.py:274 | no |
| R-BOS-4 | last closed 4h bar / 4h vol tercile | bos_regimes_study.py:301 | 1h | session.py:274 | no |
| R-STRESS-4 | 1h cell at entry (text: start of day) | stress.py:884 | 1h | session.py:274 | yes (text wrong) |
| R-ANA-3 | 1h + dd30 / rv / funding / weekend / BTC | analog_study.py:224 | 1h, cell + weekend only | session.py:274 | partial |
| R-MAP-3..7 | 1h, start of day | strategy_panel.py:243 | 1h, start of day | execution/gate.py:242 | yes (never binds) |
| R-TREND-1 | 1h cell at the 4h entry | stress.py:575 | 1h | session.py:274 | yes |

### D-RL-RULE-8: how often the labels agree (Bybit L)

Share of closes where the row label is X that also carry X in the column label, IS / HO:

| cell | 4h given 1h | 1h given 4h | daily given 1h | start-of-day given 1h | daily given 4h |
|---|---|---|---|---|---|
| R9 | 0.571 / 0.598 | 0.639 / 0.603 | 0.159 / 0.113 | 0.559 / 0.557 | 0.224 / 0.141 |
| R3 | 0.637 / 0.694 | 0.698 / 0.712 | 0.200 / 0.221 | 0.595 / 0.677 | 0.224 / 0.240 |
| R6 | 0.540 / 0.601 | 0.510 / 0.491 | 0.136 / 0.080 | 0.524 / 0.516 | 0.167 / 0.102 |

N: 225,471 / 25,047 common 4h closes. Flush events (post_cascade's definition on the lake, all of history): 679 (614 IS, 65 HO). At the flush close the 1h cell is R9 in 89 % of cases. The 1h-R9 episode starts a median 10 h **before** the 4h flush close (q10 -32 h, q90 +1 h); 6 flushes have no 1h-R9 within 14 days. So a 4h flush is nearly always inside a 1h-R9 episode, but most 1h-R9 episodes hold no flush.

## 2. Comparators and reproductions (PS-1a, META2 rule 5)

| item | result |
|---|---|
| decision.packet_rules on 5 real sessions (2 with today's rules.yaml, 3 with commit 62f3aa4's, patched into load_rules) | 5 / 5 rule lists equal |
| contract.py:353's R9 warning on 3 desk snapshots (12-06, 12-12, 12-28) + xs.regime_cells rebuilt from the lake | warning on the R9 symbol, none on the non-R9 symbol; rebuilt cells equal, 3 / 3 |
| R-PX-2 on 3 journaled blocks (of 38 trend-sleeve R-PX-2 vetoes): gate SymbolState dev now vs the journaled dev, and RULELIVE's dev_1h | equal within 0.006 sigma; all block |
| H-WS16-15 unconstrained stream in packet S20261229-0809 (trend_sleeves.stream) | zoo_ew 8 closed, -1.000 R; tsmom30 7, -0.605 R: exact |
| **H-RB1** from post_cascade_study's own functions as of its run | 649 events; IS n 614, mean -0.187397; HO n 22, mean -0.339254: exact |
| **R-RB-2** path numbers, same run | further drop median ln -0.0866 (-8.3 %), 54.5 h; HO ln -0.0679, 127 h: exact |
| H-T1 (R-PX-2's first evidence) | **not reproducible**: computed 2026-11-07 by code that predates the first repo commit (a69a940, 11-08). Current code gives -0.71 x100 vs the recorded -3.16 (same sign). RL-PX2-TREND does not reuse that code; this check is registered as an allowed failure. |

## 3. Data, counts and timing

- **Binance 1h cache** (`data/research/rulelive/bn/`, 99 MB, outside the lake): 180 perps from REPL-2's 1m klines after REPL-2's registered filler rule. 7,053,669 filler rows dropped; 185 hours dropped (an hour with any filler minute, or past the dead tail). 17 files end before 2026-12-19. 4h OI = the last 5m sum_open_interest with known_ts (create_time + 5 min) at or before the 4h close. 4h bars need all four hours.
- **Counts on the test windows** (no outcome read). Binance IS = 2022-01-01..2026-06-30, HO = 2026-07-01..12-19. Bybit L IS = all history to 2026-06-30, HO = to 2026-12-29 12:00.

| unit | Binance IS | Binance HO | Bybit L IS | Bybit L HO |
|---|---|---|---|---|
| first 1h close of a 1h-R9 episode (traded) | 12,831 (228 weeks) | 3,532 (25 weeks) | 4,675 | 658 |
| 4h flush events (rb1 traded) | 1,467 (155 weeks) | 397 (25 weeks) | - | - |
| R-PX-2 blocked zoo_ew candidates | 2,186 (191 weeks) | 517 (25 weeks) | 738 | 70 |
| ... of which unconstrained-stream entries | 0 | 0 | 1 | 0 |

- **R-PX-2 almost never meets a stream entry.** The walk enters when the signal first crosses 0.30, which follows a move in the trade's direction, so the 1h deviation rarely opposes it. Live, R-PX-2 blocks the candidates the harness re-proposes later in an episode, while the book has no position in that symbol. The registered unit is therefore the blocked candidate (any active close), not the stream entry.

## 4. Pilot and power (PS-1e)

Pilot = Binance 2021, excluded from every test. SEs are scaled to the test counts by the larger of unit and week scaling (R9 episodes are market-wide, so weeks bind).

| id | pilot | IS MDE | HO MDE | HO power at a plausible effect |
|---|---|---|---|---|
| RL-RB1-1H | 676 units, 30 weeks; mean R -0.05 (se 0.12); vs controls +0.14 (se 0.11) | 0.10 R | 0.31 R | 0.18 at -0.10 R |
| RL-RB2-1H | median ln drop -0.124, median 57 h to the low | 0.027 (ln), 6.9 h | 0.083, 21 h | 0.23 (drop at -6 %), 0.42 (36 h) |
| REP-RB1-BN | 26 trades in 2 weeks: too few, so H-RB1's CI is used | 0.20 R | 0.49 R | 0.25 at -0.19 R |
| RL-PX2-TREND | 179 blocked candidates, 28 weeks; mean D -0.23 (se 0.29) | 0.28 R | 0.77 R | 0.13 at -0.16 R |

Every holdout is below 0.5 power, so IP-1 applies: each id gets a later read in the block.

## 5. PIT and causality (12 per source, all pass)

Binance cache hour vs raw 1m; 4h OI vs metrics known_ts; 1h and 4h labels, sigma_risk_next, 1h deviation and zoo_ew unchanged under truncation at t; Bybit market_frame known_ts <= as_of; Bybit label at t unchanged under an earlier as_of. 9 x 12 = 108 checks pass.

## 6. What the premise changes before registration

- RL-PX2-TREND's unit is the **blocked candidate**, not the stream entry (section 3).
- No R-STRESS-4 re-test: the packet already matches its evidence. The rule text needs re-labelling.
- No RL-BOS-1H test in this pass (the brief names four tests). Its recommendation rests on D-RL-RULE-8.
- REP-RB1-BN's power comes from H-RB1's CI, not the pilot.
- Later reads (IP-1) for all four ids.
