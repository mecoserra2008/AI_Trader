# AIREC premise D-AIREC-P (2026-12-30)

Programme AIREC (IDEATION-17, research/ideation/2026-12-30f_candidates.md, programme 6; specs in 50c62ed). Charter v4 (research/reports/meta4_2026-12-30.md): PS-1, PS-1(d), RB-1, IP-1, TW-1, SC-1. This step runs before the registration and is committed alone.

**What AIREC is, and is not.** Principle 1 says the LLM decision layer is never backtested. AIREC does not test it. Its two forward reads audit the integrity of the decision record from 2027-01-01 on. AUD-AI-CITE-F asks whether the numbers in Claude's reasons come from the packet (principle 4: the LLM interprets, it does not compute). AUD-AI-STATE-F asks whether the market states Claude names are the ones the packet prints. Neither scores an outcome, and neither touches H-AI1 or H-AI2. The premise parses no real decision reason: every matcher is tested on SYNTHETIC reasons built from the real 2026 packets. Packets are deterministic tool output, not LLM text. The reason reader (`airec.common.session_reasons`) refuses any session whose as_of is before 2027-01-01 00:00 UTC (tests/test_airec.py).

**Result: 21 / 21 checks pass** (data/research/airec/premise.json, all_pass true). Code: src/ai_trader/research/airec/ (common, premise, later, v0cell). The 41 sha256 pins of the forward reads are frozen in `airec.later.PINS`. 15 offline tests are in tests/test_airec.py. Every job ran under the governor (light, `--mb 600`, 1 thread).

## a. Tokenizer and normalisation (frozen)

- **Numeric token.** A number with a sign, a unit (%, bp / bps, sigma / sd / σ, R, x), a k / M / B suffix, a '$', decimals or thousands commas.
- **Excluded tokens.**
  - Bare integers: counts, ids and years.
  - Numbers glued to an identifier, such as R5, WS16, H-WS16-15, q90 or v0.1.
  - Horizons and symbols, such as 4h, 30d or 1000PEPEUSDT.
  - Times and dates, such as 04:00Z or 2026-12-30.
- **Packet number set.** Every number printed in PACKET.md and cards.txt, bare integers included, plus every numeric leaf of candidates.json.
- **Match.** Some packet number p, rescaled by a unit factor s, has to round to the token at the token's shown precision: |token - s p| <= 0.5 x 10^-decimals, in suffix units. The factor s is always allowed to be 1. It can also be % <-> fraction (x100, x0.01), or bp <-> fraction (x1e4) and bp <-> percent (x100).
- **Sign.** The match ignores the sign. A sign-strict share is reported as an arm.
- **Fixture checks.** 6 tokenizer fixtures and 12 match fixtures pass, and the sign-strict arm behaves as specified. The cell labels equal research.regimes.CELL_LABELS. All 14 players.v2 phrases in the vocabulary appear in src/ai_trader/desk/tape.py.

## b. PS-1(d) for AUD-AI-CITE-F, on synthetic reasons from the real packets

The test used 198 sessions with a PACKET.md and candidates.json (2026-11-13 .. 12-30). Each session gives a pool of up to 300 distinct packet numbers in their shown format: printed numbers, plus candidates.json values rendered at 2-3 decimals. The numbers were put, 1-6 at a time, into fixed templates. The templates are loaded with distractors that must yield no token: R5, R-PX-2, H-WS16-15, 04:00Z, 4h, 30d, l1/10/25, v0.1, compact-3, 2026-12-30, BTCUSDT, 1000PEPEUSDT, "3 positions" and R:R.

| synthetic reasons | tokens | share matched | chance rate | pi_hat |
|---|---|---|---|---|
| packet numbers as printed | 50,876 | **1.000** (every inserted token, no stray token) | 0.346 | 1.000 |
| re-expressed: one decimal fewer, sign added or dropped, k suffix, bp <-> % | 96,075 | **1.000** | 0.465 | 1.000 |
| perturbed beyond rounding (x exp(U), at least 5 % and at most 2x away, same format) | 49,888 | **0.333** (95 % 0.327-0.339) | 0.342 | -0.012 |

- **Chance-match rate (stated before registration).** A random number in the same format matches some number in the packet **34.6 %** of the time. Per session the rate is 0.30-0.40 (10th-90th percentile), and the median packet holds 888 numbers.
- **What the perturbed numbers show.** A misquoted number lands on some packet number at the chance rate (0.333 against 0.342). The raw share therefore overstates compliance by about (1 - pi) x 0.35.
- **Design change, fixed here: the decisive statistic is chance-corrected.** pi_hat = (share - chance) / (1 - chance), with chance = the mean over tokens of the frozen generator's match rate (20 draws per token, a seed per session). Supports iff pi_hat >= 0.95 and the session-cluster bootstrap lb95 > 0.90. Contradicts iff ub95 < 0.95. The ideation's raw-share rule is kept as an arm.

**Null and power simulation with the real design.**
- Design: 180 sessions drawn from the 198 packets, as many reasons as each session had candidates, and 1 + Poisson(lambda) tokens per reason (at most 6).
- Session heterogeneity: pi_s ~ Beta(20 pi, 20 (1 - pi)). Compliant tokens are drawn from the exact pool and non-compliant ones from the perturbed pool.
- Each cell is 400 worlds, with 1,000 bootstrap draws each.

| true pi | P(supports) sparse / base / dense | P(contradicts) base | raw-share rule P(supports) base | mean pi_hat base |
|---|---|---|---|---|
| 0.85 | 0 / 0 / 0 | 1.00 | 0 | 0.847 |
| 0.90 (H0 boundary) | **0 / 0 / 0** | 1.00 | 0 | 0.898 |
| 0.93 | 0 / 0 / 0 | 0.98 | **0.76** | 0.928 |
| 0.95 | 0.48 / 0.43 / 0.44 | 0.03 | 1.00 | 0.949 |
| 0.97 | **1.00 / 1.00 / 1.00** | 0 | 1.00 | 0.970 |
| 0.99 | 1.00 | 0 | 1.00 | 0.990 |

- The raw-share rule would support a world that is only 93 % compliant 76-81 % of the time. That is why it is not the decisive rule.
- pi_hat is unbiased within 0.003.
- **IP-1 power at a true 0.97: 1.00.** The ideation's placeholder was 0.80, and no later read is needed.
- p_success_null at the 0.90 boundary: 0 of 1,200 worlds (stated 0.01).

## c. The state extractor (AUD-AI-STATE-F)

- **Mentions.** v0 cell codes R1..R9 that are not glued to an identifier, plus players.v2 phrases and a small frozen synonym table (for example 'negative funding' -> 'funding negative').
- **Quoted rules.** A cell code within 40 characters after a rule or hypothesis id is counted apart and not scored ('R-STRESS-4: R8 or R9 ...').
- **Cell labels.** A label without a code ('trend down', 'compression') is an arm only, because these are ordinary words.
- **Scorable.** A mention is scorable iff the packet prints that kind of state for an attributed symbol: the candidate's own symbol, or any packet symbol named in the reason. It matches iff it equals one of those printed states.
- **Fixtures and real packets.** All 6 fixtures pass. The real packets print a parseable cell for every candidate symbol: 2,492 of 2,492 across compact-1 / 2 / 3. **No 2026 packet prints a players.v2 phrase**, so under compact-3 only cells are scorable.
- **Synthetic checks.** Own-cell reasons score 1.000 and swapped-cell reasons 0.000. The chance rate of a uniform guess is 0.111.
- **Decisive statistic: the raw share.** A misnamed state is a different state and cannot match, so a chance correction would bias the share down. The chance rate is reported.
- **Null and power** (Poisson mentions per session, the same heterogeneity, 400 worlds):

| mentions / session | P(supports) at 0.90 | at 0.95 | at 0.97 | at 0.99 |
|---|---|---|---|---|
| 1 | 0.003 (guessing errors 0.03) | 0.55 | 0.93 | 1.00 |
| 3 | 0 | 0.51 | 0.98 | 1.00 |
| 0.5 | almost never reaches the minimum (run false) | | | |

- **Design change, fixed here: the minimum sample is now 120 scorable mentions in at least 30 sessions** (the first form was 30 / 15). At 0.5 mentions per session, the first form gave size 0.065 > 0.05: the percentile bootstrap undercovers below about 100 mentions.

## d. Engine-block categories (D-AI-BLOCK-F)

- All 1,189 blocked candidates in the 2026 packets map to a known category: TradFi weekend 732, family cap 521, symbol already held 118, EV gate 111, R-PX-2 fade 43. None is uncategorised.
- The reason keyword table and the negation rule ('not blocked' and 'unblocked' are not claims) pass 9 fixtures.
- **Fixture correction disclosed.** One fixture's expectation was wrong in the first run: 'TradFi weekend window, R-PX-9' names the category but no generic block word. The fixture was fixed. The matcher was not changed.

## e. D-AIREC-COUNT (counts only; sessions named before 2026-12-30 12:00 UTC)

No reason text was read, parsed or scored, and no outcome (R, P&L, scorecard) was computed.

| quantity | value |
|---|---|
| sessions (directories) | 199 (49 November, 150 December), 3.7 a day over 54 days |
| decision files | 190; the 9 sessions without one are 11-07 (2, pre-harness), 11-20, 11-25, 11-26 (refused), 11-27 (2), 12-14 00:26 and 12-16 00:10 (refused as late) |
| candidates | 2,486 (12.5 a session); 1,183 engine-blocked (47.6 %): weekend 741, family cap 506, symbol held 114, EV gate 111, fade 43 |
| decisions | 2,410, of which **8 takes** (3 November, 5 December); 3 closed AI trades in the paper book; 8 take intents |
| takes per week | 1, 1, 1, 0, 0, 0, 5, 0 (2026-W46 .. W53) |
| H-AI1 (60 closed AI trades) | at the closed-trade rate (0.39 a week): about 2029-10; if every take closed (1.04 a week): about 2027-12 |
| H-AI2 | 1,242 decided non-blocked candidates, so its count is reached; the taken arm holds 8 |

**The missing model id (principle 8).**
- **The count is 31 of 190 decision files.** In these files the decision document (decision.json 'input', which is Claude's submitted JSON) has no `model_id`. All 31 fall in one contiguous run, **S20261213-2009 .. S20261219-2008**: every decided session from 12-13 20:09 to 12-19 20:08, between S20261213-1609 and S20261220-0008, both of which carry it.
  - The ideation's 'five November sessions' are sessions without any decision file, not files without a model id.
- **What the 31 files hold.** The document is exactly `{"decisions": [...]}`, with only candidate_id / action / reason per decision: no session_id, no model_id and no close list. All 464 decisions are skips (0 takes). Harness decision_session.v2, packet compact-3.
- **The pin exists at session level.** session.json, submitted.json and the journal's session_start record all carry the pinned `claude-opus-5-5` for all 31. config/settings.yaml llm.model has not changed since 11-08.
- **Wider gaps.** 179 of 190 decision documents carry no prompt_version (the packet's answer template asks only for session_id and model_id), and none carries packet_version.

**Why.** The decision code was read only; nothing was changed.
- `agent/decision.py` validate_decisions compares model_id and prompt_version with the pin only when the document contains them (`if k in doc and doc[k] != pin[k]`). A missing id is accepted silently, because TOP_KEYS allows the keys but does not require them.
- `scripts/decision_session.py decide --take/--skip` builds a document without model_id or session_id (it has decisions and close).
- The 31 files match neither the packet's answer template (session_id, model_id, decisions, close) nor the CLI flag path (decisions, close). They were minimal `--file` documents written during the December paper hold. The diary of 12-14 records a 'skip-all decide' with 'paper on hold; crypto shorts paused per the user'.
- In short, a skip-all document was written by hand outside the template, and the harness let it through.

**Proposed fix: a decision for the desk or the user. Nothing was applied.**
1. **Desk procedure, now.** Always decide from the packet's answer template, which carries session_id and model_id. Never submit a hand-built minimal file, and never use `--take/--skip` for a real session.
2. **Harness, as a new version.** decision.validate_decisions refuses a document without model_id, prompt_version and session_id. The CLI flag path fills them from `pinned()`. The answer template adds prompt_version and packet_version.
   - Any harness or packet change starts a new track record (principle 8). It should therefore be bundled with the queued packet v2 switch (queue 12f), so that the record breaks once, not twice.
   - With about one take a week, little accrued sample is lost either way.
3. **Scorecard annotation.** Flag the 31 sessions as 'hold policy, all skip, decision document without a model id'. Whether their 464 skips stay in H-AI2's skipped arm is the user's call.

## f. Forward reads and pins

| id | window | read | rule | prior | power |
|---|---|---|---|---|---|
| AUD-AI-CITE-F | sessions with as_of >= 2027-01-01 00:00 UTC | on or after 2027-02-15 and at the 180th eligible session (W_END = the later of the two); backstop 2027-04-30 with >= 60 sessions, else data-failed | pi_hat >= 0.95 and lb95 > 0.90; contradicts iff ub95 < 0.95; >= 30 sessions with a numeric token | 0.300 (analyst 0.55 / 1.5 = 0.367, audit cap) | 1.00 at 0.97 |
| AUD-AI-STATE-F | same | same | raw share >= 0.95 and lb95 > 0.90; contradicts iff ub95 < 0.95; >= 120 scorable mentions in >= 30 sessions | 0.300 (analyst 0.60 / 1.5 = 0.40, cap) | 0.93-0.98 at 0.97 (if mentions accrue) |
| D-AI-BLOCK-F | same | weekly (`later weekly`) and a final descriptive row at the CITE read | descriptive | none | n/a |

- **What `airec.later.run` refuses.** It refuses before 2027-02-15, before the window ends, without premise all_pass, and when any of the 41 pins changed (`--allow-changed` records each changed pin as a deviation).
- **Data-failed sessions.** A session without PACKET.md or candidates.json is excluded and counted.
- **A changed packet.** If packet v2 or a new harness arrives inside the window, the read pools the sessions and reports them by packet and harness version. The matchers read whatever packet files the session holds.

## Disclosures

- **Seen before this file was written.**
  - The ideation's pilot counts.
  - One session's packet (S20261230-0801), read to learn its format. No decision reason in it was read.
  - The key sets of every decision file. Exploratory runs printed only keys, actions and counts.
  - One D-DESK-V0CELL timing pilot, before registration: snapshot 2026-12-20/1209, where 22 of 22 cells were equal.
- **Premise runs.** Three runs were made; this file reports the third.
  - Run 1 failed on two premise bugs: an unsortable key in the pinned constants, and double rounding of re-expressed candidates.json values. It also showed the wrong block fixture and the state-rule size at 0.5 mentions per session.
  - Run 2 found one synthetic token lost in a template ('0.25R:'). The tokenizer now accepts an R unit before ':' unless 'R:R' follows. It also showed that the D-AIREC-COUNT pilot check moved with a newly decided session, so the counts now stop at the cutoff S20261230-1200.
  - Every change was to a matcher, a fixture or a cutoff, made on synthetic reasons and counts only. No real reason and no outcome was involved.
- **Measurement only.** No orders, no downloads. Nothing was started, stopped or restarted. No config / crate / lake / engine / agent / decision-code / packet / desk-loop write. Outputs went to data/research/airec/ (under 1 MB).

## Registration, ledger and the checks run now (added after registration)

**Commits.** Registration df899cf, 12:24 UTC, before any 2027 session exists and well before the 20:30 UTC cut. Ledger d53b83e. The forward window therefore starts at 2027-01-01 00:00 UTC.

| id | kind | read | prior | ledger |
|---|---|---|---|---|
| AUD-AI-CITE-F (primary) | desk audit, forward | on or after 2027-02-15 and at the 180th eligible session (backstop 2027-04-30) | 0.300 | DECISION, decision_layer, p_success_null 0.01 |
| AUD-AI-STATE-F | desk audit, forward | same | 0.300 | DECISION, decision_layer, p_success_null 0.01 |
| D-AI-BLOCK-F | descriptive, forward | weekly; final row at the CITE read | none | DECISION, descriptive, at_other_read |
| D-AIREC-COUNT | descriptive | recorded now (section e) | none | not a forward read |
| D-DESK-V0CELL | descriptive | recorded now | none | not a forward read (FORECAST family) |

ledger.validate() on origin plus the AIREC entries shows no new finding. The five remaining items belong to other programmes.

**D-DESK-V0CELL.**
- **Method.** Every v0 cell printed in the 820 desk snapshots (2026-11-15 .. 12-30) was recomputed with the tool that printed it: desk.snapshot.lake_bars_1h plus desk.xs.regime_cells, at the snapshot's own lake cut (index.json started + the universe lap, available for all 820).

| | count | share |
|---|---|---|
| printed cells (status ok) | 21,440 | |
| cell equal | 21,402 | **0.9982** |
| cell and bar_close equal | 21,353 | 0.9959 |
| tape.json cell = xs.json cell (same snapshot and symbol) | 8,452 / 8,452 | 1.000 |

- **Where the differences sit.** All 38 cell mismatches and all 49 bar-only differences come from three snapshots taken right after the laptop woke: 2026-12-07/1952 (22), 2026-12-08/1406 (14) and 2026-12-08/2039 (2). These 87 are exactly the cells printed from a bar more than 2 hours old.
- **What happened.** On 12-07 the machine slept from 08:40 to 19:45 UTC. At 19:52 the lake held 1h bars only up to 08:00, and the desk printed cells from those bars. A point-in-time read at the same cut today returns the caught-up bars up to 19:00.
- **Two findings, both for the user or desk to fix. Nothing was changed.**
  1. **Lake (principle 3).** Rows the updater writes to catch up after a wake carry a known_ts at or before the moment the snapshot read the lake, yet they were not in the lake then. A replay of those hours is not point-in-time.
  2. **Desk read-out.** regime_cells prints a cell from a stale bar without a staleness flag. In these three snapshots it was 2-11 hours old.
- Outside these three snapshots, every printed cell reproduces.

**D-AIREC-COUNT** is section e above. The proposed fix for the missing model id is logged as a decision in the diary, for the desk and the user.
