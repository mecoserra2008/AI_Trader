# LIQCOST premise step D-LIQCOST-P (2026-12-29)

**Provenance**
- Charter v3 PS-1. Committed **before** the registration of block LIQCOST. Counts and mechanics only.
- Source: IDEATION-9 (`research/ideation/2026-12-29i_candidates.md`), programme LIQCOST: MEC-LQ-STOPSLIP (primary), MEC-LQ-PEGCOST, MEC-LQPX.
- Code: `src/ai_trader/research/liqcost/` (`common`, `data`, `premise`, `run`, `record`, `later`). Tests: `tests/test_liqcost.py` (11, offline, pass).
- Run: `python -m ai_trader.research.liqcost.premise <step>` through the governor (light slot, 1,200 MB, 1 thread). Outputs: `data/research/liqcost/premise_<step>.json` (git-ignored).
- Nothing was downloaded or deleted. config/, the lake, the engine, crates, desk loops and the pinned functions are untouched. SPYUSDT is refused.

**Seen before registering (disclosed):** the counts below, the comparator lines, STOPTAPE's and COSTAUD's published numbers, the print offsets on 3 fixed symbol-days, and the SDs of the registered estimators on placebo labels (cluster windows shifted by 3 days).
**Not seen:** any statistic of the stop slip S, the peg cost or the print offset split by the true cluster labels, and any print offset beyond the 3 symbol-days.

## 1. Comparators (a)

| item | found |
|---|---|
| config/risk.yaml:82-83 | `stop_slip_bps` mid 25, illiquid 60 |
| crates/at-risk/src/live.rs:10, :608-609 | `max_loss = q (|e - s| + e entry_bps + s (taker + tier.stop_slip_bps))`; `max_loss_usd` adds the tier's stop_slip_bps |
| costaud/measure.py:207 | `def peg_rows` (execv1c f3_repeg semantics) |
| crates/at-flow/src/collector.rs:97 | `price: num(&x["p"])`: the print price is Bybit's `p` field, stored as is; `S = Buy` -> side `long` |

## 2. Reproductions

| what | result |
|---|---|
| LIQGATE prints | lake rows in window 631,508; deduplicated 483,834; **equal row for row** to `data/research/liqgate/liq_prints.parquet` |
| LIQGATE coverage | 1,224 hours, 335 with no print (250 Nov / 85 Dec); per-symbol covered minutes equal LIQGATE's for all 239 symbols; share of minutes covered 49.52 % / 86.29 % (LIQGATE 49.53 %: one minute, a flow row with a null close that the positive-close filter drops) |
| LIQGATE cluster minutes | recomputed through `live.gates.liquidation_flags`: **10,709 on 185 symbols, equal** to LIQGATE's clusters.parquet (3,511 Nov / 7,198 Dec) |
| STOPTAPE sample | rebuilt from MSTAPE with `stoptape.data.sample()`: exclusion counts equal STOPTAPE's premise; the sample equals `events_slim.parquet` (keys, S, t_trig) |
| STOPTAPE p99 | mid 29.05 / 52.04 bp, illiquid 29.46 / 51.59 bp (Nov / Dec): equal to the published numbers |
| COSTAUD peg rows | `costaud.measure.peg_rows` recomputed on BTCUSDT 12-12, WLDUSDT 12-10 and AAVEUSDT 11-15: 192 / 192 rows each, cost, fill and window equal (max abs diff 0) |
| COSTAUD peg means | mid 3.174 / 3.349 bp, illiquid 3.983 / 4.195 bp (n 16,428 / 77,184 and 30,401 / 211,249): equal to H-AUD-SLIPT-P |

Two first attempts failed for mechanical reasons, fixed before any outcome: the first COSTAUD picks (BTCUSDT 12-03, AAVEUSDT 11-20) are days without a tier (a tier needs the previous day at least 50 % covered), and the 00:00 decision's candle sits in the previous day's file (the loader now starts an hour early).

## 3. Proxy and sign checks (b)

- **c3 mid against the lake's flow_3s mid** (latest known row at COSTAUD's AS_OF) on the three MEC-LQPX symbol-days: every candle joins; mids are equal on 4,753 / 4,753 (BTC), 5,309 / 5,309 (ETH) and 20,558 / 20,559 (SOL). The one SOL candle is a re-ingested revision (known 33 s late) that the c3 build resolved to another known_ts.
  - Rule set here after seeing that one candle: the proxy passes at >= 99.9 % equal candles. Below it, MEC-LQPX would read flow_3s from the lake per day.
- **Print price against the 3 s mid** (sign only; symbol-days fixed in code before the read):

| symbol-day | side | prints | median o, pre mid | post mid | conservative o | share of prints inside the containing candle's traded range |
|---|---|---|---|---|---|---|
| BTCUSDT 12-01 | long | 215 | -32.6 | -30.9 | -30.4 | 0 % |
| BTCUSDT 12-01 | short | 4 | +33.5 | +31.1 | +31.1 | 0 % |
| ETHUSDT 11-21 | long | 1,886 | -36.4 | -30.5 | -28.0 | 17 % |
| ETHUSDT 11-21 | short | 34 | +33.8 | +29.9 | +28.5 | 6 % |
| SOLUSDT 12-18 | long | 113 | -49.6 | -48.1 | -47.7 | 0 % |
| SOLUSDT 12-18 | short | 204 | +51.8 | +49.3 | +48.2 | 0 % |

  - o = 1e4 ln(p / mid). "Pre" is the mid at the close of the last 3 s candle closed before the print; "post" the close of the candle containing it. The conservative o is the one nearer zero in the H1 direction.
  - The sign matches Bybit's documentation (p is the bankruptcy price). **Decision: MEC-LQPX is registered as stated** (long below -20 bp, short above +20 bp). Had o been near 0, it would have been registered the other way round.

## 4. Mechanics and windows (c)

- **Cluster window (STOPSLIP).** Trigger minute m = floor(t_trig / 1 min). Inside iff an own-coin cluster minute c has c <= m <= c + 5 (the cluster minute and the 5 after it). Outside iff no cluster minute in [m - 5, m] and every minute of it covered. Otherwise unknown (excluded).
- **Post-cluster window (PEGCOST).** The decision time t is a 3 s candle close on the 15-minute clock, so t is a whole minute tm. Post iff a cluster minute ended within the 60 minutes before t (c in [tm - 60, tm - 1]). Other iff none and all 60 minutes covered.
- **Print time (LQPX).** The print's event_ts; the pre candle closes at or before it, the post candle contains it. A candle is usable iff mid > 0 and book_cov >= 0.5.

## 5. Units after exclusions

**MEC-LQ-STOPSLIP** (events; days; symbols):

| tier, part | inside | outside | unknown | inside, one per symbol-second |
|---|---|---|---|---|
| mid, Nov | 4,817; 9; 30 | 16,345; 12; 33 | 5 | 2,044 |
| mid, Dec | 26,176; 24; 54 | 108,558; 24; 57 | 0 | 6,793 |
| illiquid, Nov | 5,837; 10; 50 | 30,762; 12; 52 | 9 | 2,142 |
| illiquid, Dec | 27,638; 24; 96 | 337,172; 24; 132 | 0 | 5,868 |

- Every MSTAPE symbol has flow_1m. Almost no event is unknown, because MSTAPE's events come from COSTAUD's c3 cache, which exists only when the collector was up.
- About a fifth of stop events fall inside cluster windows (mid 23 % / 19 %). Stops and cascades share their timing. The ideation's guess was 5-10 %.
- Events cluster within seconds: 4,817 inside mid events in November are 2,044 symbol-seconds.

**MEC-LQ-PEGCOST** (peg rows = decision x side; crypto; post / other / unknown):

| tier | Nov | Dec |
|---|---|---|
| liquid | 1,446 / 4,325 / 414 | 7,076 / 18,988 / 246 |
| mid | 2,226 / 13,224 / 978 | 8,688 / 67,764 / 732 |
| illiquid | 2,374 / 25,890 / 2,137 | 8,430 / 200,751 / 2,068 |

Post rows sit on 9 days in November and 24 in December.

**MEC-LQPX** (usable prints; days; symbols): long 133,922 / 227,287; short 20,241 / 102,172 (November / December). 22 and 28 days; 97-238 symbols. 136 prints lack a pre or post candle.

## 6. Metric sanity (d)

On synthetic extremes: an empty inside set and a zero outside p99 give NaN ratios (the part is then inconclusive, never a pass); an empty post set gives a NaN difference; the conservative offset picks the value nearer zero and is NaN if either candle is unusable; window labels give in / out / unknown as defined. Gates: at least 200 inside events (or post rows) on at least 5 days per part, and at least 1,000 prints per side-part; all hold.

## 7. Power from a pilot (e)

Placebo labels: own-coin cluster minutes shifted by +3 and -3 days. They carry no cascade, so the SDs size the tests without showing the target.

- **STOPSLIP.** The day-bootstrap SD of ln R on the placebo windows is 0.37-0.94 (November) and 0.19-0.54 (December). But the placebo windows hold only 53-1,657 events, against 4,817-27,638 inside the true windows. Scaling by the square root of the event count gives about 0.1-0.25 as a rough floor; day clustering keeps it above that. At R = 1.5 (ln 0.41) and SE 0.2-0.3, power is about 0.5-0.8 in December and lower in November (9 inside days). **IP-1 applies:** a later read on January-February stop events is registered (MEC-LQ-STOPSLIP-L, on STOPTAIL's forward events).
- **PEGCOST.** The placebo SD of the tier-matched difference is 0.38-0.42 bp (November) and 0.11-0.12 bp (December). MDE at 80 % power is about 1.0 / 0.3 bp, well below the pre-stated 2 bp. No later read is needed.
- **LQPX.** Over 20,000 prints per side-part. The MDE of a median is well under 1 bp. No later read is needed.

## 8. Weighting (fixed here)

| id | unit | weighting |
|---|---|---|
| MEC-LQ-STOPSLIP | a stop event (STOPTAPE's registered unit; it sets the p99 the budget is judged on) | per event; one event per (symbol, trigger second) reported as a sensitivity |
| MEC-LQ-PEGCOST | a peg row (decision x side, COSTAUD's unit) | tier-matched: within each tier post minus other, weighted by the tier's post rows |
| MEC-LQPX | a deduplicated print | per print; medians per side and part |

UTC-day cluster bootstrap throughout (B 2,000; resampling days within a part).

## 9. Splits and family

- Part A = November (11-08 .. 11-30), Part B = December (12-01 .. 12-28). Clean holdout only, one Nov-Dec regime, an internal split.
- The counts above justify the month split for every id: each part passes its gate.
- Family DESKAUD (FORECAST). Priors capped at 0.10 (mechanical measurement, charter v3).
