# BOOKRES premise (D-BOOKRES-P), 2027-01-02

IDEATION-27 (research/ideation/2027-01-02f_candidates.md, commit 9f38253), programme 4: section 6 items 4 (MEC-LIQ-BOOKRES) and 7 (MEC-LIQ-PERMIMP), section 7 row 6 (D-BOOKRES-P), the section 1 PS-1(d) and RB-1 rows, and section 10's later reads MEC-LIQ-BOOKRES-L / MEC-LIQ-PERMIMP-L. The premise ran before registration. It computed no statistic of either id on the real liquidation labels: no event-minus-control refill difference and no event-versus-control permanence slope. The null worlds use pseudo-events (random controls, shifted times, minutes drawn by size bin), never the real labels. Code: src/ai_trader/research/bookres/ (common, premise, run, later). Outputs: data/research/bookres/premise.json (final), premise_v1.json (first full run, superseded by fix c), premise_rb1.json. Tests: tests/test_bookres.py (10 offline tests pass).

**The sample is short.** Bybit liquidations in the lake start 2026-11-08 00:46 UTC (the WebSocket collector; Bybit has no historical REST source), so everything here is eight weeks of clean holdout: Part A 2026-11-08 .. 12-05, Part B 12-06 .. 2027-01-01.

## RB-1 reproduction (exact)

The spec asks for H-AS2's 866 event hours on LIQPIT's minute cache. liqpit.micro.as2_symbol (frozen, b7f37f4) re-run over data/research/liqpit/min (51 days, 239 symbols) reproduces H-AS2's stored row exactly:

| | events | event hours | symbols | h1 median | h5 median |
|---|---|---|---|---|---|
| full | 123,119 | 866 | 238 | 0.757757 | 0.785322 |
| Part A (Nov) | 20,188 | 284 | 104 | 0.819742 | 0.818396 |
| Part B (Dec) | 102,931 | 582 | 237 | 0.746754 | 0.778614 |

H-AS2's printed result columns (names only): n_events, n_event_hours, n_control, n_symbols, and per horizon median, ci, control_median, mean, control_mean. No post-event refill was printed.

**Finding: the spec's power premise used the wrong 866.** The 866 are distinct UTC clock hours holding at least one H-AS2 depth-withdrawal event (123,119 symbol-minute events). They are not liquidation cascades. The power below comes from the real liquidation counts instead.

The spec names no other parent numbers for BOOKRES (LEADS, LIQALL, CRLEAD, FRAGIL and OIEXH are not referenced by section 6 items 4 / 7 or section 7 row 6), so nothing else was reproduced.

## Date units and coverage

- flow_1m stores event_ts as Parquet timestamp(ms, UTC). Every row of the three partitions checked (2026-11-07, 12-15, 2027-01-01) lies inside its UTC date. No DuckDB is used, so the session time zone plays no part: every timestamp is handled as integer epoch milliseconds UTC.
- The first partition (2026-11-07) starts at 17:46 UTC. **The last one (2027-01-01) holds only 17:19-23:59 UTC** (95,438 rows against 342,720 on a full day), so Part B's last day is mostly missing.
- Liquidations are also timestamp(ms, UTC): 666,241 raw rows, 509,159 distinct prints after de-duplication on the primary key, 2026-11-08 00:46 to 2027-01-02 18:25 UTC. known_ts lags event_ts by 0 s at the median and 20 s at p99.
- Coverage on the full 239-symbol grid: **Part A 22 %** of symbol-minutes present (the collector covered far fewer symbols in November), **Part B 89 %**. On event symbols: 23 % and 87 %. book_cov >= 0.9 holds on 98 % of present minutes. SPOTLED's uptime of about 0.48 is consistent with this Part A / B mix.
- book_span_bps at events: median 309 bp (alts) and 73 bp (BTC / ETH). It is below 25 bp on 6 % and 0.6 % of events, where depth_25 is the truncated book.
- **Family.** H-AS2's label adverse_selection maps to ledger family MM (ledger.family_of on origin's research/ledger/trials.yaml).

## Counts and the three design fixes (made before registration, from counts only)

The spec's rule as written (trailing-7-day p99 of minute liquidation notional with zeros included, at least 3 days of history, events at least 30 minutes apart, book_cov >= 0.9) gives 35,007 events (A 10,510, B 24,497) on 239 symbols. Liquidation prints occupy 0.74 % of symbol-minutes.

1. **Fix (a): single prints are not bursts.** 74 % of the literal rule's events are one print. With zeros included, the p99 of a thin book is 0, so any print qualifies. The fix requires at least 3 prints in the minute, which is features.flow_anomaly's cluster rule and the event definition behind the desk's R-FLOW-2 blackout. That leaves **7,599 events on 200 symbols** (A 3,184, B 4,415; 2,440 symbol-days). 54 % of them dig a hole (trough below 0.9 D0), so 4,127 events have an R10.
2. **Fix (b): the top |r| decile is too coarse.** Under deciles, events' mean |1-min return| was 1.95 times their matched controls'. The fix refines the tail of the |r| bins (0.95, 0.99).
3. **Fix (c): the spec's cell leaves almost every event without a control.** The cell is hour-of-week x |r| bin x D0 decile within one symbol, with no print within +-30 minutes. On 54 days that matched only 200 of 4,127 R10 events (0.048; A 124, B 76). The fix matches on the 4-hour block of the UTC day x a weekend flag, D0 quintiles, and |r| edges refined further to 0.995 and 0.999.

Under the final design:

| | events | holes (R10 defined) | R10 matched | P matched |
|---|---|---|---|---|
| Part A, alts | 2,880 | 1,545 | 1,293 | 1,713 |
| Part A, BTC / ETH | 304 | 94 | 9 | 65 |
| Part B, alts | 4,074 | 2,371 | 1,615 | 2,058 |
| Part B, BTC / ETH | 341 | 127 | 3 | 35 |
| total | 7,599 | 4,127 | 1,419 (0.34) | 3,730 (0.51) |

Part totals of matched R10 events: A 640, B 779. The |r| balance of matched R10 events is now 1.13 (events 0.41 %, controls 0.37 % mean |1-min return|).

**BTC and ETH have almost no controls.** They print liquidations nearly every minute, so "no print within +-30 minutes" almost never holds (12 matched R10 events in eight weeks). The result is a statement about the 198 alt perps. The BTC / ETH arm is reported but empty.

Arm matches: spread refill 1,165 / 3,323; depth_100 refill 547 / 2,116 (where book_span_bps >= 100); BTC-hedged permanence 3,683 / 7,000.

## PS-1(d): null worlds, lines and false rates (final design)

Four families, each centred at its own mean; the registered lines are the widest q025 / q975 (zero-centred):

- **F1**, control-vs-control (the matched voluntary shocks as a null): for each event, one random eligible control of its cell is the pseudo-event, compared with the rest of the cell (300 worlds).
- **F2**, event times shifted by 1-7 days at the same minute of day, random sign (200 worlds).
- **F3**, symbol-day block bootstrap (1,000 draws; here on F4 world 0's pseudo rows, at the run on the real rows).
- **F4**, planted no-difference worlds: the liquidation labels are redrawn among minutes of the same |r| bin of the same symbol (300 worlds).

| id | F1 | F2 | F3 | F4 | lines | false support on F1 / F4 worlds |
|---|---|---|---|---|---|---|
| MEC-LIQ-BOOKRES (R10 delta) | -0.023 / +0.024 | -0.034 / +0.031 | -0.020 / +0.019 | -0.019 / +0.018 | **-0.034 / +0.031** | 0.003 / 0.000 |
| MEC-LIQ-PERMIMP (slope delta) | -0.23 / +0.26 | -0.68 / +0.70 | -0.33 / +0.33 | -0.37 / +0.40 | **-0.68 / +0.70** | 0.000 / 0.000 |

Each column gives the family's centred q025 / q975. Contradiction false rates are 0.007 / 0.000 (BOOKRES) and 0.000 / 0.000 (PERMIMP).

- A single naive iid t test on pseudo rows was wrong about the sign in world 0 (t -3.0 with no labels at all), because the **family centres are not zero**. F2's mean is -0.032 and F4's is -0.042: random or same-size minutes, which need not be quiet, refill about 0.03-0.04 less than matched quiet controls. This is a **quiet-control offset**. Requiring no print within +-30 minutes selects calmer stretches whose books refill faster. The registered rule keeps the lines zero-centred (the centring the brief asks for). The offset is registered as the interpretation bar: a negative delta within about 0.04 of zero cannot be read as forced flow refilling slowly. For PERMIMP the F2 / F4 centres are +0.22 / +0.21.
- In the superseded first run (fixes a and b only), F1 had only 137 valid pseudo-events per world, the R10 lines were -0.094 / +0.077, and the raw power at a 0.10 delta was 0.92.

## Power (DCHK22's 0.5 haircut) and IP-1

Power is computed on F4 worlds with a planted effect, under the registered rule including the both-parts clause.

- **MEC-LIQ-BOOKRES:** raw 0.98 / 1.00 / 1.00 at a delta of 0.05 / 0.10 / 0.15, so **x 0.5 0.49 / 0.50 / 0.50**. The spec's judged power was 0.11, but its basis was the misread 866 hours.
- **MEC-LIQ-PERMIMP:** raw 0.00 / 0.02 / 0.19 at 0.2 / 0.3 / 0.5, so **x 0.5 0.00 / 0.01 / 0.09**. The 60-minute mid move is far noisier than the 1-minute move it is scaled by.
- **Later reads on 2027 H1** (about 180 days, x 3.3 events; normal approximation from the F4 spreads):
  - MEC-LIQ-BOOKRES-L: x 0.5 0.50 at 0.05.
  - MEC-LIQ-PERMIMP-L: x 0.5 0.10 at 0.3 and 0.42 at 0.5.

  Both are registered: holdout power is below 0.5 at the smallest effect for BOOKRES and at every effect for PERMIMP, and the reads are passive because flow_1m and liquidations accrue through the collectors and daily_ops. They survive flow_3s pruning.

## Memory (a mistake fixed)

The first three premise attempts died at the `--mb 600` commit cap. Polars glob scans, and pyarrow's mimalloc pool, keep about 7-10 MB per parquet file read, and the liquidation table is about 6,000 small files. The fix is that every file is now read whole with pyarrow on the system allocator (common.read_pq; set in bookres/__init__.py). Peaks after the fix: 267 MB (RB-1) and about 350 MB (passes). Also, one exploratory shell call mistakenly invoked a bare `python3` (denied; nothing ran).

## What is registered (next commit)

D-BOOKRES-P, MEC-LIQ-BOOKRES, MEC-LIQ-PERMIMP, MEC-LIQ-BOOKRES-L and MEC-LIQ-PERMIMP-L, in family adverse_selection (ledger MM). The design is common.FROZEN (fixes a-c), the lines come from the same four families recomputed at run time, and the quiet-control offset is reported beside delta. Priors follow charter v4 (mechanical): 0.233 and 0.167.
