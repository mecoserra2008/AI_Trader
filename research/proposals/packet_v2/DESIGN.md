# PACKETV2: design note (proposal only; nothing applied)

Packet `compact-3` -> **`compact-4`**. One bundle, six separable items, one optional seventh. Every item changes what
the LLM reads, so applying any of them starts a new LLM track record (CLAUDE.md principle 8). That is the user's call.
The live code, rules.yaml, config/ and PACKET_VERSION are untouched.

Files here:
- `packet_v2_items1-6.patch`: unified diff against origin 4167b54 (decision.py, playbook.py, two test assertions
  `compact-3` -> `compact-4`). Applies with `git apply`.
- `packet_v2_item7_optional.patch`: item 7 only, applies on top of the first patch.
- `test_packet_v2.py`: 24 tests (23 + 1 for item 7). Run against a patched copy only (instructions in its docstring);
  against live code every test skips.
- `rebuild_compare.py`: the before / after rebuild of the past packets (deterministic builder only).
- `before_after.md` / `before_after.json`: its output.

## Items

| # | finding | change | where | switch |
|---|---|---|---|---|
| 1 | D-PKT-1 (DCHK5) | The trend line says "up to N trend positions ... (filled only ...); per-trade risk 0.5% / 3 = 0.167% (cluster_risk_split)", built from risk.yaml by `trend_cap_text`. The values are logged per session in `session.json` `trend_cap`, so the text can never drift from the engine again | decision.render_packet, prepare (meta) | text only |
| 2 | D-RL-PKT-1/2 (RULELIVE), playbook.py:191 | `playbook.fixed_cells`: a pivot "R1/S1", "R1 or S1" is a level, not a cell; "R1-R9" is a range; all nine cells = no condition. Changes exactly R-PX-10, R-PX-13, R-MAP-1 (test) | playbook.conditions(parse_v2=True) | `parse_v2` |
| 3 | D-PK8-3 (PKTAUD), RULELIVE D-RL-RULE-8, MRA-REG-2 | `playbook.label_tf` reads the timeframe of a rule's cell from its WHEN ("label_tf 4h", "4h R9", "on 4h bars", "last closed 4h bar", "4h flush", "daily closes", "1h v0 cell"; default 1h). With `tf_aware` the condition is keyed `cell` / `cell_4h` / `cell_1d`. `decision.higher_cells` adds the last closed 4h and daily v0 cell at as_of (research.regimes.label called unchanged, lake read point in time, LookAheadError on a future bar) to the state of every symbol with candidates, and the card line shows them (`... | cell R2 trend up | 4h cell R9 | daily cell R5`) | playbook.conditions / select / normalise_state; decision.higher_cells, prepare (step 3b), compact_card | `tf_aware` |
| 4 | D-PK8-1 (PKTAUD), RULELIVE fix B | Machine rules leave the pool **before** select's top-8 cut. Then each distinct state (asset, weekday, 1h / 4h / daily cell), in symbol order, gets its best cell-matched rule; remaining slots go by score across states. Fired rules still come first | decision.packet_rules | `round_robin` |
| 5 | D-PK8-2 (PKTAUD) | Each state carries `asset_class_of(symbol)` (execution.signals, the gate's own function); packet_rules uses it instead of the hard-coded "crypto" | decision.prepare (state), packet_rules | `per_asset` |
| 6 | D-EXE-21 (DCHK6) | Positions block prints `R now (net of fees)`: (unrealised - entry fee - qty x mark x (taker + slippage)) / risk_usd, comparable with a closed trade's r_multiple. Falls back to the gross value marked "(gross)" if a field is missing. positions.json (Rust) is unchanged | decision.net_unrealised_r, render_packet | text only |
| 7 (optional) | D-PK8-4 (PKTAUD) | "## Trend-sleeve rules" block, shown whenever a trend candidate is in the packet: active grade-A rules on overriding a trend entry by eye, keyed on the sleeve, not on the cell: R-KFD-1, R-AVOID-4, R-AVOID-3, R-PX-10 (never repeated if already in the main block). Vol-forecast and execution rules stay out (the engine applies them) | decision.trend_sleeve_rules, render_packet | separate patch |

**Separability.** The four rules-block items are keyword switches of `packet_rules` (all on in production). With all four
off, packet_rules reproduces compact-3 line for line (checked on every past packet and in a test). Items 1 and 6 are
independent text hunks. To ship a subset, apply the patch and set the unwanted switch's default to False (or drop the hunk
for 1 / 6). Item 2 and item 3 share `conditions` but each has its own flag.

**Gate and other callers.** `playbook.conditions`, `facets` and `select` keep their v1 defaults, so the bias gate
(RuleBook.cell_rules), `card_for`, PLAYBOOK.md and the audit code see no change (test: every rule's default cell set
equals the old regex). `normalise_state` passes `cell_4h` / `cell_1d` through, which only tf_aware facets read. The gate
is not part of this bundle; candidates.json (and so H-DCAL-1, the bias ledger and the shadow gate) is byte-identical in
content.

**Pinned code.** Nothing pinned is edited: research.regimes.label is called, not changed; research.biases,
sigma_shadow.realised, scripts/meta_study.py and decision.live_line are untouched. The PACKET.md parsers used by PKTAUD,
RULELIVE and MODELRISK still read the card line (test).

**Cost.** `higher_cells` reads two market frames per symbol with candidates: about 2 s per symbol, 10-20 s per session,
well inside the 30-minute window. A failed read never blocks a session (the card shows "-", the rules match on the 1h
cell only); a look-ahead raises.

## Label timeframes the parser assigns (current rules.yaml)

| rule | cells | label_tf | from |
|---|---|---|---|
| R-RB-1 | R9 | 4h | "label_tf 4h", "4h v0 R9" |
| R-RB-2, R-RB-4, R-RB-5 | R9 | 4h | "flush event: 4h close", "4h flush" |
| R-RB-3 | R9 | 4h | "4h R9 episode", "on 4h bars" |
| R-BOS-3 | R3, R6, R9 | 4h | "last closed 4h bar" |
| R-BOS-4 | R1, R4, R7 | 4h | "4h-bar v0 cells", "last closed 4h bar" |
| R-PX-8 | R9 | 1d | "daily-bar", "daily closes" |
| R-STRESS-4 | R8, R9 | 1h | "1h v0 cell at entry" |
| R-MAP-3/4/6/7 (machine) | various | 1h | default (start-of-day 1h cell; the gate's own reading is unchanged) |
| R-PX-10, R-PX-13, R-MAP-1 | none after the parse fix | - | - |

## Not in the bundle (flagged)

- `rule_exit_intents` (decision.py) also hard-codes `asset_class: crypto` on the flat intents it sends. That is an
  OrderIntent field, not packet text; fix it before the first TradFi trend position (engine/harness change, not a packet change).
- `decision.status()` prints the gross unrealised R (CLI output, not the packet).
- D-MR-6 (the packet prints NN v1) needs no packet change: the packet is right; the audits must target v1.
- RULELIVE's daily cells: `rulelive/frames.py:108` labels the daily frame with `bar_hours 4.0` (`1.0 if freq == "1h" else
  4.0`), so its daily cross-tab (D-RL-RULE-8, "daily R9 given 1h R9 0.11-0.16") used 4h-scaled windows on daily bars.
  The packet v2 code uses 24.0. The RULELIVE number should be re-read; it does not change this proposal.
- R-MAP-3..7 say "start-of-day cell"; the packet's state is the current cell (RULELIVE D-RL-RULE-7). They are machine rules,
  so they never reach the packet's rules block; no change here.
