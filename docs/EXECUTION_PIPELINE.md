# Strategy execution pipeline (contract for agents K and L, 2026-11-13)

**Goal:** run every registered deterministic strategy through one pipeline, with risk managed properly and the tested
biases (`research/rules.yaml`, `research/PLAYBOOK.md`) as the pillar of the edge. **Default mode is paper or replay.**
Mainnet stays off (`execution.allow_mainnet: false`), and the user has asked for research only, so nothing in this
pipeline may send live orders. Live use is a separate, later decision for the user.

```
strategies (REGISTRY, point-in-time signals)
   -> [K] bias gate: playbook rules + vol forecasts + calendar + placement -> OrderIntent (JSONL)
   -> [L] risk engine (Rust, at-risk): fixed-risk sizing + limits          -> RiskDecision (JSONL)
   -> [L] execution (at-exec PaperBook; replay or paper)                   -> fills, positions, P&L, journal
```

Ownership:
- **K (Python)** owns `src/ai_trader/execution/`: the signal service, the bias gate and intent writing, plus
  `scripts/strategy_runner.py`.
- **L (Rust)** owns the at-risk and at-exec extensions and a new `atx exec-intents` subcommand.

Each owns only these files. The JSON formats below are the contract. Change them only by writing a note to this file,
dated, under a "Changes" heading.

## OrderIntent (one JSON object per line, written by K)

```json
{"intent_id": "uuid", "ts_ms": 0, "as_of": "ISO8601", "mode": "replay|paper",
 "strategy": "tsmom", "family": "trend|mean_reversion|breakout|positioning|calendar|shock|carry",
 "symbol": "ETHUSDT", "asset_class": "crypto|tradfi", "side": "long|short|flat",
 "signal": 0.73, "entry": {"type": "market|limit", "price": 2130.5},
 "stop": 2061.2, "targets": [2250.0],
 "sigma": {"per_bar": 0.0061, "daily_logHAR": 0.031, "weekday_factor": 0.62, "source": "vol.har|vol_ml"},
 "p_tp": 0.41, "net_er_r": 0.18,
 "gate": {"decision": "pass|block|reduce", "rules_applied": ["R-MAP-3", "R-PX-2"], "reasons": ["..."]},
 "context": {"regime_cell": "R4", "weekday": "Sat", "vol_pctile": 0.83, "card": "next-day vol / crypto perp"}}
```

Rules for intents:
- An intent never carries a size. Sizing belongs to the risk engine (CLAUDE.md principle 4).
- The stop is a structural or vol-based price. L checks it against the placement constants in `config/risk.yaml`.

## RiskDecision (one JSON object per line, written by L)

```json
{"intent_id": "uuid", "decision": "accept|reject", "qty": 0.012, "notional_usd": 25.6, "risk_usd": 0.5,
 "risk_r": 1.0, "rejections": ["max_positions_per_cluster", "daily_loss_limit", "stop_too_far", "net_er_below_min"],
 "cluster": "trend", "portfolio": {"gross_x": 0.4, "open_positions": 2, "family_counts": {"trend": 1}}}
```

## Risk rules L must enforce

These come from `config/risk.yaml` plus the evidence:
- Fixed risk per trade (`risk_per_trade_pct`).
- Daily loss limit, maximum open positions and maximum new trades per day.
- Maximum gross exposure.
- Placement: stop distance in sigma between `min_stop_distance_sigma` and `max_stop_distance_sigma`, plus
  `max_stop_distance_pct`.
- The `min_net_expected_r` gate.
- **Cluster caps by strategy family** (`max_positions_per_cluster`). R-PD-1 says the equal-weight book is about one
  trend bet, so families are the clusters.
- A kill switch: a file flag `data/exec/KILL` cancels and flattens in paper mode.

## Bias gate K must apply

The gate selects rules through `research/playbook.py` (`card_for` and the playbook JSON) and applies the
machine-checkable ones:
- **Regime-cell avoid lists:** R-MAP-3..6, for example no 1h mean reversion in R1/R2/R4/R7, and no 1h trend in R5/R6.
- **Direction tilts:** never from calendar or regime cells (R-PX-6, R-SIG-*, R-ML-5).
- **No fading:** never fade 2-sigma hourly moves (R-PX-2).
- **Exits:** the strategy's own exit (R-EXIT-1).
- **Stops:** `sigma_risk_next`, with no weekend shrink (R-VOL-2).
- **Expectations:** log-HAR times the weekday factor (R-ML-1, R-DS-*).
- **Reward:** jump-aware `p_tp` (R-EXEC-2) and `net_er`.
- **Trace:** each intent records the rules it applied, so every decision is traceable.

Rules that are not machine-checkable are listed in the intent's context for the LLM layer, which is phase 4 and
forward-only.

## Changes

### 2026-11-13 (L): how the risk engine and paper broker read the contract

Additive only: no contract field was renamed or removed.

- **Rust types.** Intents parse into `at_risk::OrderIntent`. Decisions are `at_risk::IntentDecision` (the name
  `RiskDecision` was already taken by the batch `propose` API). Each decision line has the nine contract fields,
  plus `action` (open|close|none), `symbol`, `strategy`, `side`, `entry_type`, tick-rounded `entry`/`stop`/`target`,
  `stop_pct`, `stop_sigma`, `cost_r`, `net_er_r` (the value the engine checked), `fee_class`, `details`
  (rejection -> numbers), and, in the file, `decided_at`, `decided_at_ms`, `mode` and `run`. `portfolio` is the
  state after the decision.
- **Rejection names.** `kill_switch`, `gate_blocked`, `invalid_intent`, `no_equity`, `unknown_instrument`,
  `duplicate_symbol`, `daily_loss_limit`, `max_new_trades_per_day`, `max_open_positions`,
  `max_positions_per_cluster`, `max_gross_exposure`, `exceeds_max_leverage`, `stop_too_far`,
  `stop_inside_min_sigma`, `stop_beyond_max_sigma`, `missing_sigma`, `net_er_below_min`, `net_er_missing`,
  `below_min_qty`, `below_min_notional`, `no_position_to_close`, `stale_intent` and `duplicate_intent`. A
  rejected intent lists every rule it broke, not only the first.
- **Gate.** `block` produces `gate_blocked`. `reduce` sizes at 0.5 of the fixed risk (`risk_r` is about 0.5).
- **Clusters.** `family` is the cluster (R-PD-1). Resting entries count as positions for slots, symbols,
  clusters and gross exposure. Each symbol holds one position at a time, so there is no stacking and no flipping;
  to reverse, send `flat` first.
- **Exits.** `side: flat` closes what that `strategy` holds in the symbol (position plus resting entries) at the
  next bar open. Exits are never blocked by entry limits or by KILL.
- **Placement.**
  - `sigma.per_bar` is required: a log-return sigma for one bar of the strategy's own frequency.
  - The stop distance in sigma is `|ln(entry/stop)| / per_bar`. It must lie within `placement.min/max_stop_distance_sigma`.
  - `weekday_factor` is not applied to placement (R-VOL-2).
  - The engine rounds to the tick conservatively: the stop away from entry, the target toward it.
- **Expected value.**
  - `net_er_r` checked = min(engine recomputation, intent `net_er_r`).
  - The engine recomputes from `p_tp` and `targets[0]`, net of the `config/fees.yaml` round trip.
  - At least one of the two must be present. Strategies that use their own exit (no target) must send `net_er_r`.
  - Only `targets[0]` is used, as a resting take-profit.
- **Entry price.** A market entry with no `entry.price` is sized at the latest close.
- **Fees.** New `config/fees.yaml`. Crypto: maker 2, taker 5.5 and slippage 2 bp. TradFi perps: maker 0,
  taker 2.75 and slippage 2 bp. The class comes from, in order: the symbol override, then the lake instruments
  `symbol_type`, then the intent's `asset_class`, then the default (crypto).
- **Timing.**
  - Replay: the decision time is `ts_ms` rounded up to the `--freq` bar grid, and fills start at that bar's open.
  - Paper: the book first advances over completed bars, then every new intent is decided at now. Intents older
    than `--max-intent-age-bars` are rejected as `stale_intent`.
  - Limit entries expire after `--limit-ttl-bars` bars (default 3).
- **Refusals.** An intent with `mode: "live"` refuses the whole file. `--mode live` is refused, and so is a run
  while the environment is mainnet.
- **Kill switch.** `data/exec/KILL` cancels resting orders and flattens the paper book at the last close. Every
  new entry is then rejected with `kill_switch` until the file is removed.

### 2026-11-13 (K): what the bias gate writes

Additive only; matches L's note above.

- **Families.** `flow` is added to the enum (flow_momentum, cvd_divergence). Because `family` is the risk cluster,
  every R-PD-2 trend-cluster strategy (tsmom, ema_stack, donchian_breakout, geo_*, compression_breakout,
  zoo_ensemble) is sent as `trend`. K never emits `reduce`.
- **Exits.** `side: flat` intents carry `stop: null`, `targets: []`, `p_tp: null` and `net_er_r: null`. In replay,
  K does not write the exit that follows an entry the gate blocked, and the run summary counts these.
- **Targets.** Every registered strategy exits on its own signal (R-EXIT-1), so entries carry `targets: []` and always
  carry `net_er_r`. The 3R reference target that `p_tp` and `net_er_r` are computed against is in
  `context.reference_target`. With `BiasGate(resting_target=True)`, it is sent as `targets[0]` instead.
- **Stops.** The stop is `STOP_K` = 1.5 daily risk sigmas (`sigma_risk_next`, unshrunk, R-VOL-2), converted to
  per-bar sigmas of the strategy's frequency (`sigma.per_bar`, L's unit). It is clamped 1% inside
  `[min, max]_stop_distance_sigma` to allow for tick rounding, then capped at `max_stop_distance_pct`.
  - For 1h strategies the result is 3.96 sigma_1h, about 0.8 daily sigma (flagged `stop_clamped_max_sigma`).
  - For 4h strategies it is 3.67 sigma_4h, which is the full 1.5 daily sigma.
  - The cap-versus-wide-stop conflict in BELIEFS.md is still the user's decision.
- **p_tp.**
  - `p_tp` = P(reference target before stop), from `jump_diffusion.simulate_bracket`. The model is Kou + Hawkes,
    fitted monthly on the 2 years of 1h bars before the month. The run is 1344 1h bars, effectively no time barrier.
    The diffusion sigma is the 5-day log-HAR level times the mean R-ML-1 weekday factor.
  - TradFi falls back to `agent.session.p_first`.
  - A prior edge is added only for the `agent.session.PRIOR_EDGE` sleeves: shock_regime +0.05 and zoo_ensemble +0.03.
- **Extra keys.**
  - `sigma`: `risk_daily`, `freq` and `central_1h`.
  - `gate`: `blocked_by` and `stop_sigma` (per-bar units).
  - `context`: `cell_now`, `vol_state`, `dir_state`, `cluster`, `llm_rules` (playbook rules for the LLM that are not
    machine-checked), `rules_hash`, `p_source`, `p_null`, `edge_prior`, `flags`, `exit_policy`, `target_role` and
    `entry_gate` (on exits).
- **Intent ids.** `intent_id` is a deterministic uuid5 of (mode, strategy, symbol, decision time, kind, side), so
  re-runs are idempotent.

### 2026-11-14 (D): stop-cap posterior, `--as-of`, and the phase-4 decision harness

Additive only: no contract field was renamed or removed.

- **Stop cap.** `placement.max_stop_distance_sigma` (4.0) is now the PRIOR. When `data/models/risk/stop_cap.json` exists,
  at-risk enforces its `applied_cap_sigma` instead (`at_risk::stop_cap`), after checking it lies inside the new hard bounds
  `placement.stop_cap_bounds_sigma: [2.5, 6.0]`. A file that fails a check is an error (fail closed). The only writer is the
  weekly H-STOP1 update `ai_trader.risk.stop_posterior` (Monday 00:00 UTC, closed paper trades). `execution.gate.BiasGate` and
  `agent.session` place stops against the same value. The LLM never sets it.
- **`atx exec-intents --as-of <RFC 3339>`.** The pass runs as of that time instead of now: bars are read only if known by
  then, and stale-intent ages are measured from it. It is refused in the future, and refused if the paper book has already
  processed a bar that closes after it (a book never moves backwards). `summary.json` gains `as_of`, `as_of_override` and
  `stop_cap_source`.
- **Phase-4 book.** `scripts/decision_session.py` (agent.decision) writes OrderIntents for Claude's takes with
  `strategy` = sleeve (shock_regime | trend_4h), `family` = shock | trend, `targets` = [the sleeve's structural target]
  (resting TP), `p_tp` = min(p_quant, p_final) (a positive LLM tilt never loosens the E[R] gate), and `context` carrying the
  session, candidate, reason and tilt. Early closes are `side: flat` intents for the position's strategy. Book:
  `--out-dir data/exec/paper_book --run ai` (pipeline tests: `--run pipeline_test`).

### 2026-11-14 ~13:30 UTC (D): paper EV gate and per-sleeve edge posteriors (user decision, option 1)

Additive only.

- **Paper EV gate.** `config/risk.yaml` gains `min_net_expected_r_paper: 0.0`, an exclusive bound: net E[R] after costs
  must be > 0. `min_net_expected_r: 0.10` (inclusive) stays the gate for every other mode.
  - `at_risk::DecideConfig::for_mode(mode, mainnet)` swaps in the paper value only for mode paper or replay and only off
    mainnet; `atx exec-intents` calls it.
  - The rejection name is still `net_er_below_min`. `summary.json` `risk` now reports `min_net_expected_r` and
    `net_er_exclusive`.
  - This applies to strategy_runner paper/replay runs too. The 15 null-edge strategies are still rejected there, because
    their net E[R] = −costs < 0.
- **Edge posteriors.** `ai_trader.risk.edge_posterior` turns `agent.session.PRIOR_EDGE` (shock_regime +0.05,
  trend_4h +0.03) into the priors of a conjugate normal model worth 30 pseudo-trades.
  - **Data:** the AI book's closed trades of each sleeve (kill exits excluded). Each trade's net R is put on the edge scale
    as y = (R − E0[R]) / (1 + g), using `context.p_null` and `context.g_net` of its intent. Those two fields are now
    written by the decision harness, with `er_null`.
  - **Schedule:** weekly, Monday 00:00 UTC.
  - **Output:** `data/models/risk/edge_posterior.json`.
  - **Use:** `agent.session.analyse` uses the posterior mean in force at as_of for p_quant and net E[R]. A posterior that
    takes net E[R] to <= 0 blocks that sleeve again.
  - The bias gate's `PRIOR_EDGE` use (strategy_runner) is unchanged.

### 2026-11-15 (D): paper entries pegged to the touch (H-EXE1, R-EXE-1 / R-EXE-2)

Additive only. Tool-version change: the session packet is now `compact-2` and exec is `pegged-limit-v1`. The AI book
had 0 trades, so no record was lost.

- **Config.** `config/risk.yaml` `paper_entry: {mode: pegged_limit, slip_bps: 1.3, window_min: 15}`. The alternative mode
  `as_signal` keeps the sleeves' own entry types.
- **Intent.** `entry` may carry `peg: "touch"` (with `type: limit`). `price` is then the decision-time reference. The
  decision harness sends every shock_regime and trend_4h entry this way when the mode is pegged_limit.
- **Risk engine (at-risk).**
  - A pegged entry is costed as maker + `slip_bps`, plus the usual taker + slippage exit
    (`FeeRates::round_trip_frac_pegged`).
  - A peg on a market entry, an unknown peg, or a missing / non-pegged `paper_entry` is `invalid_intent`.
  - The decision line gains `peg_slip_bps`.
- **Paper fill (at-exec PaperBook).**
  - `BookOrder.peg_slip_bps` (serde default None) fills at the first 1h bar open after submission, moved `slip_bps`
    against the trade, as maker.
  - The pre-fill cancels match a market order's: stop or target gapped through.
  - **Approximation:** no 1m bars, so the 15-minute re-peg window lies inside that first bar. The fill is taken even if
    the bar range never reaches the peg price. Such a bar moved toward the resting order, which would have filled at
    least as well. Dropping those fills would keep only the entries that went our way first. H-EXE1 filled 275 of 275
    replayed entries within 37 s.
  - Exits are unchanged.
- **Python.**
  - `agent.session.entry_cost_bps` / `net_er` cost `pegged_limit` entries the same way.
  - `agent.scorecard` shadow R now uses each candidate's entry-type round trip. The old fixed market round trip remains
    for unknown types.

### 2026-11-15 (LIVE): the small live desk, `atx live` (user authorisation ~16:10 UTC)

Additive: the paper / replay path above is unchanged and still refuses live mode. Live orders go only through
`atx live`, on USDT linear perpetuals, under the `live_small` profile in `config/risk.yaml`. Mainnet needs the two-key
guard. Nothing is live until the main session turns the guard on.

- **Intent.** The same OrderIntent with `mode: "live"`, `entry: {type: limit, peg: touch, price: <decision-time ref>}`,
  a `stop`, an optional `targets[0]` (resting TP), `sigma.per_bar`, `p_tp` and/or `net_er_r`, and `context.model_id` +
  `context.prompt_version` (required, principle 8). One intent per file. There is still no size field.
- **Engine.** `at_risk::live::decide_live` is pure and runs before every venue write: at propose, and again at submit
  against fresh state and the current touch. Every violated rule is reported. The rejection names are `kill_switch`,
  `not_live_mode`, `missing_versions`, `invalid_intent`, `not_pegged_entry`, `excluded_symbol`, `not_usdt_linear_perp`,
  `foreign_activity_on_symbol`, `unknown_instrument`, `no_book`, `too_illiquid`, `duplicate_symbol`, `max_entries_per_day`,
  `daily_loss_stop`, `daily_loss_budget`, `max_open_positions`, `max_same_direction`, `max_gross_notional`,
  `correlated_hedge`, `stop_too_far`, `stop_inside_min_sigma`, `stop_beyond_max_sigma`, `missing_sigma`, `net_er_below_min`,
  `net_er_missing`, `min_lot_over_max_loss`, `max_loss_per_trade` and `insufficient_margin`.
- **Ceilings.** `at_risk::live::LIVE_CEILINGS` compiles in the user's numbers: 2 USD per trade, 20 entries a day, a 10 USD
  day stop, 3 open, 2 in one direction, 400 USD gross, a 200 USD tier cap, a 15 min window and 5 manual trades. A yaml that
  is looser than these fails to load. SPYUSDT is hard-coded as excluded.
- **Sizing.** qty = floor(min(1.70 / per-unit loss, notional cap / price)). The per-unit loss is |e - s| + e (maker + 1.3 bp
  peg) + s (taker + 2 bp). The notional cap is min(tier cap, 10% of the book depth within 50 bp). The 2 USD check uses the
  tier's `stop_slip_bps` instead of the 2 bp slippage. The minimum lot is used only if it fits 2 USD and the tier cap. Fee
  rates are max(config/fees.yaml, the account's /v5/account/fee-rate).
- **Tiers.** Rank by Bybit mainnet 24h turnover among Trading USDT linear perps, then turnover and spread floors (first
  tier that matches):
  - liquid: top 10, >= 100M, <= 3 bp, 200 USD;
  - mid: top 50, >= 20M, <= 10 bp, 100 USD;
  - illiquid: >= 3M, <= 30 bp, 50 USD;
  - otherwise not tradable.
- **Correlation.** Two symbols are the same bet when they share a `config/sectors.yaml` sector (overrides > sectors,
  `other` ignored) or both are `btc_beta`. `btc_beta` means a 30-day correlation of 1h log returns to BTC above 0.7, or BTC
  itself, or an unknown correlation (fail closed). `correlated_hedge` refuses an opposite-direction entry in a
  correlated token while a losing bot position is open. `max_same_direction` counts every bot position, which is
  stricter than counting per cluster.
- **Entry.** PostOnly at the touch, with `stopLoss` (MarkPrice, tpslMode Full) on every entry order. It is re-pegged
  every 1.5 s for 15 min, then cancelled. A chase may only shrink the order: risk to the stop stays <= 1.70 and the notional
  <= min(cap, decided + gross headroom). Touching the stop, KILL or the 2 USD check cancels it. After a fill the position's
  exchange stop is verified. If it is missing it is re-attached, and if that fails the bot quantity is closed reduce-only.
- **Ownership.** Bot orders carry `orderLinkId` `lsb-<proposal>-<n>`, and closes carry `lsb-x-...`. Bot positions are
  the ones in `data/live[/<env>]/state.json`. Position TP/SL orders on bot symbols are the bot's. Everything else is
  foreign. It is listed, never touched, and its symbols are never traded.
- **Gate.** The first 5 filled, user-approved trades need `atx live approve <id>` (stdin/stdout must be a TTY and the
  user types the code) or a user-created `approvals/<id>.ok` that contains the proposal's `confirm_code`. After that the
  gate is auto. The count is kept per environment in the state file.
- **Exits.** The exchange SL / TP, `atx live close --id <trade>` (reduce-only market) or `atx live flatten-bot --yes`.
  `atx live kill` writes `data/live/KILL`, which stops every environment, and cancels bot orders. Positions keep their
  stops.
- **Journal.** `data/journal/live` (mainnet) or `data/journal/live_<env>`. Every event carries `versions` (env,
  atx_version, `exec_version: live-pegged-v1`, `live_profile_hash`, model_id, prompt_version, packet_version,
  session_id). The events are:
  - `risk_decision`;
  - `decision` (proposal / expired);
  - `order` (place / repeg / venue_cancelled / cancel / entry_done / reduce_only_close / cancel_stale / cancel_orphan);
  - `fill` (leg entry / exit, slip vs mid and vs stop);
  - `position_update` (stop_verified / stop_attach / reattach_stop / revived / closed with closedPnl and R);
  - `snapshot`;
  - `manual_action`.
- **Scorecard.** `python -m ai_trader.agent.live_scorecard [--env demo]` covers H-LT1 and H-LT2 (live fills vs the paper
  model, which always fills at 1.3 bp beyond the decision-time mid). Tracks are split by model, prompt, exec version and
  profile hash.

### 2026-11-15 (GOLIVE): 10x leverage, no innovation zone, and the paper tools no longer key off the live flag

User decisions ~17:15 UTC. Every other `live_small` limit is unchanged; the profile hash changed, so this is a new live
track record.

- **Leverage 10.** `live_small.leverage: 10`, the compiled ceiling. It is a margin setting only: size still comes from
  the 1.70 / 2 USD budget and the tier caps, and the margin check is notional / 10 x 1.5. Before every entry `atx live`
  sets min(10, the symbol's max) on the symbol (Bybit's "leverage not modified" counts as success) and reads it back
  from `/v5/position/list?symbol=`. If the set fails, or the venue reports another value or none, no entry order is
  sent (`entry_end_reason: leverage_not_set`, fail closed; before this change a failed set was only a note). Tested on
  DEMO: ETHUSDT set to 10 and read back, then a pegged entry was placed and cancelled at the window with no fill.
- **Universe.** `excluded_symbol_types: [innovation]`. Crypto (`""`) and TradFi types (stock, ETF, commodity, forex)
  stay allowed. SPYUSDT stays excluded. Ranks are still taken over all Trading USDT linear perps, innovation
  included. Mainnet `atx live tiers` on 2026-11-15 ~17:18 UTC, 821 perps: liquid 9 (none lost), mid 35 (3 innovation
  tokens lost), illiquid 97 (13 lost), 680 not tradable. The 141 tradable perps are 109 crypto, 16 stock, 12 ETF and
  4 commodity.
- **Flag split.** `execution.allow_mainnet` is the live desk's config key. On its own it no longer stops the paper
  and research tools (`execution.runner.safety_check`, used by the strategy runner and the decision harness). Those
  tools refuse only when their own process is set up for mainnet: the environment resolves to mainnet, or
  `AI_TRADER_ALLOW_MAINNET` is set to anything but empty or 0. They still cannot reach a venue whatever the flag says,
  and `atx exec-intents` refuses a mainnet environment on its own. Tests:
  - `tests/test_execution_gate.py`: flag on and off;
  - `tests/test_decision_session.py`: a paper decision with the flag on lands in the paper book, and with either
    variable set it refuses;
  - `at-core` `mainnet_execution_needs_both_keys`: mainnet execution needs both keys.

  The live shell exports the two variables, so run the paper tools from another shell.

### 2026-12-29 (doc only): what "trades per day" counts, and PaperBroker (DCHK-6 D-EXE-17, D-EXE-20)

Documentation only: no code, limit or config changed.

- **Paper (`atx exec-intents`, the paper book).** The limit is `max_new_trades_per_day` (config/risk.yaml, top level;
  at-risk `MaxNewTradesPerDay` reads `trades_opened_today`).
  - The count (`day.trades_opened`, exec_intents.rs) goes up by one for each order the risk engine accepts and submits
    to the PaperBook.
  - It counts at submit, so an order that later cancels or never fills (TTL, stop or target gapped through before the
    fill) still counts.
  - The day is the UTC day of the intent's effective bar time (`effective_ts`), not the wall clock.
  - `atx exec` (exec.rs) counts the same way at a successful broker submit.
- **Live (`atx live`).** The limit is `live_small.max_entries_per_day` (20, capped by `LIVE_CEILINGS`).
  - The count (`LiveState.entries_today`, live.rs) goes up by one for each entry attempt that passes `decide_live` at
    submit. It is counted before the venue order is placed, whether the entry fills or not.
  - The day is the wall-clock UTC day (`roll_day(now)`).
  - It is a different key with a different number from the paper limit.
- **Consequence.** Paper "trades per day" and live "entries per day" are not the same quantity. A limit audit must name
  which one it uses, and must not compare one against the other's limit.
- **PaperBroker (at-exec paper.rs).** It has no caller outside its own `#[cfg(test)]` block.
  - The paper book and the decision harness use `PaperBook` (exec_intents.rs).
  - The scorecard's paired baselines (RULE / RANDOM / ALL) are resolved in Python (agent.scorecard). They do not run
    through PaperBroker.
  - The doc comment at crates/at-exec/src/lib.rs:4 still says PaperBroker runs the paired baselines. It is left as it is
    because crates were out of scope for this change; fix it with the next at-exec change.
