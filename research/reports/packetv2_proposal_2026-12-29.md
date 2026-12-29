# PACKETV2: one ready-to-apply packet fix bundle (proposal, 2026-12-29)

**Status: proposal only. Nothing live was changed.** decision.py, playbook.py, session.py, scripts/decision_session.py,
rules.yaml, config/ and PACKET_VERSION are as on origin 4167b54. The patch was applied only to scratch git worktrees,
which were removed afterwards. Applying it is the user's decision: every item changes what the LLM reads, so it starts a
new LLM track record (CLAUDE.md principle 8).

Folder: [research/proposals/packet_v2/](../proposals/packet_v2/)
- `packet_v2_items1-6.patch`: items 1-6 against origin 4167b54 (`git apply` checked on a clean checkout).
- `packet_v2_item7_optional.patch`: item 7 only, applied on top of the first.
- `DESIGN.md`: what each item does, where, and how to keep or drop it.
- `test_packet_v2.py`: 24 tests, run against a patched copy only (they skip against live code).
- `rebuild_compare.py`, `before_after.md`, `before_after.json`: the rebuild of every past packet under v1 and v2.

**Principle 1.** Only the deterministic packet builder was run. No LLM was called. No decision was read, scored or
backtested. The rebuild compares what the packet would have shown, nothing else.

## Plain-language summary

1. **New version: `compact-4`** (from `compact-3`). The patch sets it. Apply all of items 1-6 together, or drop one with
   its switch (DESIGN.md).
2. **Almost every past packet would change**, mostly in the rules block. On the rules in force at each session, the
   bundle changes the rules block of **178 of 192** packets; on today's rules, **179**. The text items change more.
3. **The selection bug is fully fixed.** v1 cut every cell-matched rule for **42** candidate symbols. v2 cuts none. Every
   packet now carries 8 rules (v1 mean 7.0), because machine rules no longer use up slots.
4. **The 4h and daily cells matter.** In the past packets the 4h cell differed from the 1h cell on 733 of 1,533
   candidate-symbol lines, and the daily cell on 1,168. Of 369 lines in a 1h R9 cell, 273 were also 4h R9.
5. **No pinned code is needed.** regimes.label is called, not changed. Gate, biases, live_line and the other pinned
   functions are untouched.
6. **H-AI1 and H-AI2 restart** under compact-4. The compact-3 record had only 3 closed AI trades (H-AI1 needs 60), so
   little is lost. Everything that reads candidates, the gate or the engine continues.

## 1. Per-item effect on the past packets

Population: 192 sessions in data/sessions with session.json and PACKET.md: 190 real, 2 pipeline tests. By version:
compact-1 7, compact-2 29, compact-3 156.

Checks first:
- The v1 rebuild reproduces the journaled rules block (ids and order) in **182 of 182** sessions whose rules.yaml could be
  matched by hash. The 10 unmatched ones predate rules.yaml on origin (Nov 13-15).
- v2 with every switch off equals v1 line for line in **192 of 192**, on both rules versions.
- The fast 4h and daily cells used for the rebuild equal `decision.higher_cells` on **30 of 30** random symbol-sessions.

Rules block. "Packets changed" counts any difference in rule ids or order; "(real)" leaves out the 2 pipeline tests.
"Cut" counts candidate symbols whose own cell-matched rules were all cut.

| item | rules at session: changed (real) | today's rules: changed (real) | symbols with all cell rules cut (v1 -> v2) | what moves (today's rules) |
|---|---|---|---|---|
| 2 parse fix | 37 (36) | 39 (39) | 42 -> 42 | R-PX-10 leaves 23 packets (all its R1 showings); R-SYN-2 and R-BOS-4 take the slot |
| 3 timeframe-aware | 95 (94) | 171 (169) | 42 -> 34 / 51 | adds R-PX-8 (daily R9) in 77, R-RB-3 / R-RB-5 / R-BOS-3 where the 4h cell matches; removes R-BOS-4 in 34, R-RB-3 / R-RB-5 on 1h-R9 states without a 4h R9 |
| 4 round robin, machine rules out first | 161 (159) | 155 (154) | 42 -> **0** | fills the freed slots: R-STRESS-1 49, R-STRESS-5 33, R-EXIT-2 29, R-PD-5 27; mean rules 7.07 -> 8.0 |
| 5 asset class | 0 | 0 | - | 0 of 1,533 candidate-symbol lines are not crypto (latent until a TradFi trend candidate) |
| **bundle 2-5** | **178 (176)** | **179 (177)** | 42 -> **0** | R-PX-8 +87, R-RB-5 +37, R-EXIT-2 +37, R-BOS-4 +34 / -28, R-RB-3 +31; R-OPX-4 -56, R-PX-10 -23 |

Item 3 alone cuts more symbols on today's rules (51), because it creates new 4h and daily matches that then compete for
8 slots. Item 4 removes that, so items 3 and 4 belong together.

Text items:

| item | packets that change | how |
|---|---|---|
| 1 trend-cap text (D-PKT-1) | **156** (every packet with the old sentence) | "one trend position in the book at a time" becomes the risk.yaml text. It was factually wrong in **14** (from S20261227-0809, after the cap went to 3); in the 142 earlier ones the new text says the same thing ("up to 1 trend position") |
| 3 card line | **192** | each candidate symbol's line gains "| 4h cell Rx | daily cell Ry" (1,533 lines; no cell missing) |
| 6 net unrealised R (D-EXE-21) | **55** (all packets with an open position; 81 rows) | header "R now (net of fees)"; the printed value drops by 0.018 R on average (range 0.015-0.082). The journaled gross value equals the printed one in 55 of 55 |
| 7 trend-sleeve block (optional) | 192 | adds a header and 4 grade-A rules (R-KFD-1, R-AVOID-4, R-AVOID-3, R-PX-10), none of which v2's main block shows |

Packet length: v1 max 113 lines (median 103); v2 max 115 (median 105). **With item 7: max 121, and 2 past packets would
go over the ~120-line budget.** That is one reason item 7 is separate.

## 2. What the items do (short; details in DESIGN.md)

1. **D-PKT-1.** The trend line is built from risk.yaml (cap, pending rule, risk split), and its inputs are logged in
   session.json `trend_cap`.
2. **Parser.** "R1/S1" and "R1 or S1" are pivot levels, "R1-R9" is a range, all nine cells mean no condition. Exactly
   R-PX-10, R-PX-13 and R-MAP-1 change.
3. **Timeframes.** Each rule's cell gets a label timeframe read from its WHEN text (4h: R-RB-1..5, R-BOS-3/4; daily:
   R-PX-8; 1h: the rest). The packet state carries the last closed 4h and daily cell at as_of. A 4h rule matches only
   the 4h cell.
4. **Selection.** Machine rules leave the pool before the top-8 cut. Each distinct state gets its best cell-matched rule
   first, then slots go by score. Fired rules still come first.
5. **Asset class.** Each state carries the symbol's own class (the gate's `asset_class_of`).
6. **Net R.** Unrealised R minus the entry fee and the exit taker fee plus slippage at the mark.
7. **Optional.** A trend-sleeve rule block keyed on the sleeve.

The gate, cards, PLAYBOOK.md and the audit code keep the v1 parse (`conditions`, `facets` and `select` defaults are
unchanged; tested on every rule). candidates.json is unchanged in content.

## 3. Tests

- `test_packet_v2.py` on a copy with both patches: **24 passed**, including an end-to-end prepare -> decide -> prepare on
  the Rust paper book. On a copy with items 1-6 only: 23 passed, 1 skipped (item 7).
- The repo's own suites on the patched copy (decision_session, trend_sleeves, playbook, execution_gate, rulelive, rules,
  bias_shadow, biases, desk): **137 passed**. The patch changes two assertions there (`compact-3` -> `compact-4`).
- `cargo` is not affected (no Rust change).

## 4. Pinned code and other flags

- **No pinned function is needed.** regimes.label (called with bar_hours 4 and 24), research.biases,
  sigma_shadow.realised, scripts/meta_study.py and decision.live_line are untouched.
- **RULELIVE daily cells look mislabelled.** `rulelive/frames.py:108` labels the daily frame with `bar_hours 4.0`
  (`1.0 if freq == "1h" else 4.0`). So D-RL-RULE-8's "daily R9 given 1h R9 0.11-0.16" used 4h-scaled windows on daily bars.
  It should be re-read. It does not affect this proposal.
- **Not packet changes, left out:** `rule_exit_intents` also hard-codes asset class crypto on the flat intents (fix it
  before the first TradFi trend position); `decision.status()` still prints gross R (CLI); D-MR-6 needs no packet change
  (the packet correctly prints NN v1).
- **Freed slots are not all useful.** Item 4's 8th slot is often R-STRESS-1 (about mean-reversion and calendar units the
  packet never shows). Shown as is; a later rule-relevance tweak could exclude it.
- **Audit code.** PKTAUD and RULELIVE call the live `packet_rules`. After the switch they must pass the four switches as
  False to reproduce compact-3. Their card parsers still work.

## 5. Switch checklist (for the user)

1. **Apply.** On a clean main: `git apply research/proposals/packet_v2/packet_v2_items1-6.patch` (plus item 7 if wanted).
   Run `uv run pytest`, and the proposal tests in a scratch copy (see the test file's docstring). Apply between sessions
   (after an hh:09 session's deadline and before the next slot), never during one.
2. **Version.** The patch sets `PACKET_VERSION = "compact-4"`. Optionally also bump `HARNESS` to `decision_session.v6`
   (prepare now reads 4h and daily frames). Model ID and prompt version stay the same.
3. **Diary.** `uv run python -m ai_trader.research.diary add --kind decision --title "Packet compact-4 (PACKETV2) live: new
   LLM track record" --body "<items applied, first compact-4 session id, commit>" --hyp H-AI1,H-AI2,H-IC4 --link
   reports/packetv2_proposal_2026-12-29.md`.
4. **New track record.** The first session with `packet_version: compact-4` in session.json starts it. agent.scorecard
   pools all sessions today: before the next H-AI1 / H-AI2 read it needs a packet_version split, or the compact-3 and
   compact-4 sessions must be reported apart. Never pool them.
5. **Ledger.** In research/ledger/forward_reads.yaml, add to H-AI1, H-AI2 and H-IC4 notes: "compact-3 segment closed at
   <first compact-4 session>; compact-4 from <it>; counts restart".

Forward reads (research/ledger/forward_reads.yaml):

| read | kind | after the switch | why |
|---|---|---|---|
| **H-AI1** (AI vs RULE vs RANDOM, >= 60 closed AI trades) | decision_layer, running | **restart** under compact-4 | the LLM reads a different packet; principle 8. The compact-3 segment had 3 closed AI trades: report it apart, descriptive only |
| **H-AI2** (taken vs skipped, >= 100 resolved) | decision_layer, running | **restart** under compact-4 | same reason |
| H-IC4 (compact vs full arm) | decision_layer, not tracked | compact arm becomes compact-4; status unchanged | no scorer, no full arm |
| RULE and RANDOM baselines | inside H-AI1 | continue (same candidates) | candidate generation, gate and engine are unchanged; paired comparisons use compact-4 sessions only |
| H-LT1 (live desk trades) | decision_layer, running | **continue** | the live desk does not read PACKET.md |
| H-LIVE1 / H-LIVE2 | stalled | unaffected | not the packet |
| H-DCAL-1, bias ledger, shadow gate | forward | **continue** | they read candidates.json and the gate, which do not change |
| H-WS16-15 monitor, H-STOP1, sleeve forward tests, RULELIVE / PKTAUD later reads | forward | **continue** | deterministic; the packet is not their input |

## 6. Caveats

- The rebuild reads today's lake point in time. A bar ingested after a session but timestamped before it would be used.
  The rebuild is a description of what v2 would have shown, not a claim about those sessions.
- The 10 sessions before Nov 15 used a rules.yaml that is not on origin. They were rebuilt on the oldest origin version.
- Label timeframes are read from rule text (regex). Every cell rule's label is listed in DESIGN.md. A structured
  `label_tf` field in rules.yaml would be sturdier, but that is a rules.yaml change.
- The memoised `select` / `load_rules` / `facets` in the rebuild are exact (pure functions). The v1 dump with and without
  the memo is byte-identical.
