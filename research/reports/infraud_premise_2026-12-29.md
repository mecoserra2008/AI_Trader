# INFRAUD premise D-INFRAUD-P: what "a symbol goes silent while the collector looks healthy" can mean on disk (2026-12-29)

- Charter v3 PS-1 premise step for MEC-COL-STALL (IDEATION-9 2026-12-29i section 6 item 10), run and committed **before** the registration. Counts and mechanics only. No stall pair, silent run or event share was computed.
- Code: `src/ai_trader/research/infraud/` (`stall` estimators, `premise`, `run`, `record`, `later`), frozen with this commit. Tests: `tests/test_infraud.py` (15, offline, pass). Outputs: `data/research/infraud/premise_*.json`, `masks.npz` (packed minute masks), `grid.json` (git-ignored, 0.5 MB).
- Run: governor light slot, 1 thread, `--mb 600`.
- Read-only. The inputs were lake flow_1m (linear and spot, known_ts < 2026-12-29), `logs/collector_*.log`, and origin's settings.yaml, loops.yaml, collector.rs and candle.rs. Nothing was downloaded, written to the lake, started or stopped.

## 1. Comparator and mechanics (PS-1 a, c)

| item | finding | consequence |
|---|---|---|
| Rows for silent symbols | collector.rs:285-287 calls `advance()` on **every** configured symbol on each 500 ms tick. candle.rs:367-379 then emits a candle for each 3 s slot, an empty one if nothing arrived, and skips ahead without emitting only when a quiet symbol is more than 200 candles (10 min) behind. That happens only after the process was suspended. flow_1m linear on 12-20 holds 238 symbols x 1,440 minutes exactly | The spec's "gap of 2 minutes with no 3 s candle" cannot occur while the process ticks. A silent symbol shows up as rows with `book_updates = 0` and `n_buy + n_sell = 0`. The book state is carried forward, so book_cov stays high. **Silent minute = no row, or a row with no trade and no book update.** The literal no-row arm is kept as descriptive only |
| Silence limit | collector.rs:120-121, :126: the limit doubles after snapshot-only sessions up to 480 s, and a session keeps the limit it started with (D-COL-1, ca22a50: the 12-08 sessions ran at 480 s for 3.3 h) | Connection-level stalls of up to 8 min occur. The primary excludes them (it requires another symbol on the connection to flow). The secondary, MEC-COL-STALL-LV, includes them |
| "Collector looks healthy" | loops.yaml:20: liveness judges the collector by the newest `logs/collector_*.log` mtime, cadence 600 s. It turns RED past 2 x 600 + 300 s. D-LIV-5 (ca22a50): heartbeats advance the log every 60 s whatever flows | **liveness_ok(m)**: a collector log line in the 1,500 s before the minute's end. **process up(m)**: rows for at least 50 % of the category's symbols seen that day. Both are required in every arm |

The cited lines were all confirmed at origin.

## 2. Counts

| item | value |
|---|---|
| Grid | 2026-11-07 00:00 .. 2026-12-29 00:00 UTC, 74,880 minutes. flow_1m: 51 days per category (2026-11-22 missing). Linear: 9,548,268 rows, 0 duplicate (symbol, minute) revisions, 238 rows dropped for known_ts at or after the cut, 0 off-grid. Spot: 1,032,840 rows |
| Connections | 15 (settings.yaml at origin, chunks of 25). The streams carrying the liquid tiers and spot are identical in the D8 config (340a060). SPYUSDT has rows on 27 days and is not configured (removed 12-05); it is excluded (standing rule) |
| liveness_ok minutes | Part A (November): 18,113 of 34,560. Part B (December): 35,139 of 40,320. The collector was down about half of November (lid sleep) |
| process up (linear) | A 15,785, B 34,080. Up but not liveness_ok: 16 minutes. liveness_ok but not up: 3,403 minutes (the first 25 min of a suspend, and restarts); these are excluded |
| Activity rule | Declared in code before counting: rows on at least 80 % of each part's days, a median of at least 60 book updates and 5 trades per minute. **82** linear symbols pass: BTC/ETH 2, Tier A 18, Tier B 17, TradFi 13, TradFi wave 2: 4, sector 28 (23 + 5). Spot: 18 of 20 (not TRUMP, BEAM) |
| **Primary universe** | **37** linear symbols: the configured liquid tiers (streams 0-2: BTC/ETH, Tier A, Tier B, tiered by 7-day turnover), all of which pass the activity rule |
| Eligible symbol-hours, primary (connection flowing) | **A 8,425** (777 symbol-day clusters, 21 days); **B 20,572** (1,036 clusters, 28 days) |
| Eligible symbol-hours, secondary (liveness and process only) | A 8,806; B 20,646 |
| Power at the pre-stated 1.0 % share vs the 0.5 % bar | Part A: 0.998 / 0.846 / **0.426** / 0.211 at design effect 1 / 3 / 10 / 30; Part B: 1.000 / 0.994 / 0.737 / 0.371 |

## 3. Decisions taken here (before registration)

1. **The target is recast** from "no 3 s candle" to "no row, or a row with no trade and no book update", by the mechanics in section 1. The literal arm is reported as descriptive only.
2. **The primary universe is the configured liquid tiers (37 symbols), not the 82 that pass the activity rule.** This changed after the first count. TradFi perps and the sector stream passed on medians, but their markets close or thin out, so 2 silent minutes there can be the market, not the feed. Those tiers and spot stay descriptive arms. The change was made on counts and medians only, before any outcome.
3. **On the minute grid the event is a lower bound.** Two consecutive silent minutes are always detected from a 3-minute silence; a silence of 2-3 minutes is detected only if it covers two whole minutes.
4. **The power check fails in Part A at design effect 10 (0.43).** No pilot of the estimator was possible without computing the target, so the design effect is bracketed, not estimated (PS-1(e) disclosed). IP-1 applies: the later reads **MEC-COL-STALL-L** and **MEC-COL-STALL-LV-L** run the frozen statistic on January 2027 (`infraud.later`, refuses before 2027-02-02).
5. RB-1: `infraud.run` refuses unless every premise output exists with its checks passed. The only exemption is the Part A power check, which triggers the later read instead.

## 4. Seen before registering (disclosed)

- The D-check outputs (ca22a50): the 12-08 silence-doubling episode, the governor counts, and the bar comparison.
- The activity medians per symbol. The data symbol set. That the collector was down about half of November.
- Not seen: any silent run, stall pair, event count or share, on any universe.
