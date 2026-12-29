# REPL-2b premise step D-REPL2B-P and reproductions D-REPL2B-0 (2026-12-29)

Charter v3 PS-1 and RB-1, run **before** registration. Counts, mechanics, comparators and reproductions only. No statistic of a REPL-2b target was computed: no Binance funding ratio, no Binance flag rate or quantile, no liquidation difference on the new symbols, no reversion share after a crossing, no January number.

- Scope: the rest of programme REPL-2 (IDEATION-5 2026-12-29e section 6.1). Historical / clean-only: REP-FREAD-BN (+ 24 h arm), REP-RSF-BN, REP-LQ4F-X, MEC-WICK. Forward only: REP-PEGF (+ its fill-rank secondary), REP-BASIS-F. REP-D3SE-BN ran in REPL-2 (8b75b90 / 4c97d56).
- Code: `src/ai_trader/research/repl2b/` (common, freadbn, rsfbn, lq4fx, wick, pegf, basisf, premise, record, run). Tests: `tests/test_repl2b.py` (11, offline, pass; record logic included).
- Every job ran through the governor (light slot, 1,200-2,200 MB, 1 thread; one heavy slot for one flow_3s day). Raw output: `data/research/repl2b/premise_<part>.json` (git-ignored). **Every check passed.**
- Nothing was downloaded. Nothing was written to config/, the lake, a desk loop or a crate.

## 1. Filler rule (REPL-2's, cited, applied to every Binance file used)

The rule is REPL-2's, registered in `research/hypotheses_pending/REPL2.yaml` (fixed in cf402e9 before any outcome): drop a 1m kline row in a run of 30 or more flat, zero-volume, zero-trade rows, or after the file's last row with quote_vol > 0.

- Recomputed here with `repl2.common.filler_mask` on all 180 files: **236,646,084 rows, 7,053,669 filler rows, 6,288,807 in post-delisting tails, 150 runs. Equal to REPL-2's counts.**
- How it is applied to the other Binance files (fixed here, before any outcome):
  - **bn1h:** an hour is dropped when any of its 60 minutes is a filler row or lies in the tail. 12,865 of 3,839,351 hours dropped.
  - **Binance funding:** a print is dropped when its settlement minute is a filler row (687 prints) or lies in the tail (2,731 prints). 722,967 prints in all.

## 2. Comparators (PS-1 a), reproduced from live code

| id | live comparator | reproduction |
|---|---|---|
| REP-FREAD-BN | `desk/xs.py` funding_stats / annualise | live funding_stats on Binance prints = READAUD's origin builder at 18 random origins (6 coins x 3): pct, last, interval, n, ann_pct_last (to its 0.1 rounding) |
| REP-RSF-BN | `desk/xs.py` relative_strength (rs_sigma 4h), FLAG_RULES rs_sigma_4h_abs 2.5 | live relative_strength on the Binance panel at 3 random hours = the panel's rs_sigma_4h: 166-167 tokens each, max abs diff 8e-13 |
| REP-LQ4F-X | `desk/geometry.py` liq_map as printed in geometry.json | the printed map is read as printed (READAUD's design) |
| MEC-WICK | `config/risk.yaml` live_small.stop_trigger_by MarkPrice | READAUD's MEC-MARK units rebuilt (below) |
| REP-PEGF | `config/risk.yaml` paper_entry / live entry slip 1.3 bp; COSTAUD's frozen peg simulator | see section 4 |
| REP-BASIS-F | `desk/xs.py` FLAG_RULES basis_abs_bp 25, basis_bp = 1e4 ln(mark / index) | READAUD's TRT-BASIS reproduced (below) |

## 3. Reproductions of the source survivors (D-REPL2B-0, all exact)

| source | published | reproduced |
|---|---|---|
| H-AUD-FREAD (READAUD `fread_origins.parquet`) | 7 d median ln ratio -1.7579 IS / -1.9279 HO; 24 h -1.0628 / -1.1921; N 32,168 / 8,794 | identical (difference 0); 3 symbols' origins rebuilt from raw prints equal the saved file |
| H-AUD-RSF (lake bars at READAUD's as_of) | 4h flag ratio 2.12296 / 2.05154; quantile 3.13872 / 3.08551; 972,817 / 145,337 coin-hours | identical |
| H-REP-LQ4F (READAUD's maps, bars, liquidations) | 276 matched events, mean d +0.78905 | identical with REPL-2b's own matcher |
| H-MEC-MARK (readaud.mark.build) | crypto share 0.058077 (34,265 units) / 0.073888 (231,607) | identical; `wick.units_ext` (fl, fm) = `readaud.mark.units` on 4 symbols |
| H-TRT-BASIS (recorded snapshots) | 41 tokens, Spearman 0.896516 | identical when the snapshots are cut at 2026-12-29 03:00 UTC (READAUD's run) |
| COSTAUD peg (REP-PEGF's frozen code) | per-decision peg rows | see section 4 |

## 4. REP-PEGF mechanics (the January read cannot be checked on January, so it is checked on December)

- **Extractor.** `pegf.build_day` (COSTAUD's build_day with an explicit as_of and output directory) run on flow_3s 2026-12-27 into a scratch directory: **6,854,400 rows, 238 symbols, byte-for-byte equal to COSTAUD's c3 file** (compared in aligned batches). 30 s, peak 576 MB (heavy slot).
- **Turnover and tiers.** `pegf.turnover` equals COSTAUD's turnover.parquet on 8,467 symbol-days (relative difference below 1e-9; ranks equal wherever turnover > 0; 69 zero-turnover rows are ordinal ties).
- **Peg simulator.** `pegf.peg_symbol` on ADA, WIF, TRUMP (December) equals COSTAUD's peg rows (4,312 / 3,736 / 4,312 rows; cost within 1e-9; fill flags equal) and its 4 h-close rows (290 each).
- **The whole read pipeline** (`pegf.run_read` + `tier_tests`) on COSTAUD's December 1-20 cache: 209,553 decisions joined to COSTAUD's rows with **identical tiers and costs**. The only COSTAUD rows it lacks are the 146 decisions of 2026-12-20 23:45, whose 15-minute window runs past the read window (the same edge COSTAUD has at its end).
- **Instruments.** The lake keys instruments by symbol, so one read gives the latest snapshot only. A first dry run used that and differed on 56 LYNUSDT rows (its tick changed on 12-17). Fixed before registration: `pegf.instruments_history` reads the lake as known at each day's end. The rerun matched exactly. Lake instruments vs MICRO's history: 12 / 12 spot checks equal.
- **Disk.** A c3 day is a median 76 MB (238 linear symbols). The read needs 2026-12-31 plus 20 collected days of 2027: about 1.6 GB.
- **Retention.** flow_3s keeps 14 days, so the extraction must run daily from 2027-01-01 (section 7).

## 5. Counts per id (no outcome)

**REP-FREAD-BN** (Binance funding, 178 symbols with a 90-day history):
- Origins IS 113,727 / HO 23,565. Decile-extreme origins 19,805 / 3,162, on 166 / 165 symbols (before READAUD's eligibility filters).
- Segments: IS origins with t + 7 d <= 2026-07-01; HO origins 2026-07-01 .. 2026-11-23 (Binance funding ends 2026-11-30 16:00 UTC).
- Timing: every print sits on the hour grid; calc_ts within 60 s of ts for all 722,967 prints. The file's interval column differs from the print spacing at 199 prints. The desk (and READAUD) use the spacing, and switches within ±7 d are excluded anyway.

**REP-RSF-BN** (bn1h, 180 perps, basket = every Binance perp with a close):
- IS (closes 2021-07-01 .. 2026-06-30): 3,014,869 coin-hours, 1,826 days, 177 symbols, median 49 basket members.
- HO (2026-07-01 .. 2026-12-19): 683,297 coin-hours, 172 days, 168 symbols, median 165 members.
- Memory: the panel is computed on yearly time blocks with a 240-hour warm-up. On READAUD's lake panel it equals the unblocked function (max abs diff 1.2e-11, same finite mask).
- Timing: bn1h close = the hour's last 1m kline close, 12 / 12.

**REP-LQ4F-X** (READAUD's window 2026-12-09 12:00 .. 12-29 00:00 UTC):
- Printed map symbols 146, of which 40 have lake 1h bars (READAUD's) and **106 do not**.
- **Only 38 of the 106 have flow_1m in the window.** The collector does not record the rest. This caps the test at 38 symbols; 29 of them have events.
- Covered hours 450 of 468. Covered event rows 335 (long 201, short 134). Placebo pool 3,970 rows.
- Events by day put **the split at 2026-12-20 00:00 UTC: Part A 103 events, Part B 232** (each half >= 100, as the ideation requires).
- Proxy check on READAUD's 40 lake-bar symbols: hourly high / low from flow_1m equal the lake bars within 1 bp in 98.5 % / 98.9 % of hours, and the event flag agrees on 99.96 % of 9,522 rows (292 events either way). The open agrees less (59 %): flow_1m's open is the hour's first trade, the bar's open is the previous close. The event rule uses the open only to place bins above or below, so the flag still agrees.

**MEC-WICK** (lake 1h last and mark, crypto, READAUD's units):
- Part A (entries 2026-10-08 .. 11-14): 34,265 units; last-only 1,903, both 32,275, mark-first 87; 41 crossing days.
- Part B (entries 2026-11-15 .. 12-26 03:00, the last entry with 72 + 4 bars): 232,439 units; last-only 15,650, both 215,190, mark-first 1,599; 44 crossing days.
- TradFi units 177,139 (descriptive only).

**REP-BASIS-F:** 65 crypto tokens already have >= 100 December snapshot rows (48 snapshots a day now).

## 6. Metric sanity and decisions fixed here (PS-1 d)

- **MEC-WICK outcome moved off the crossing bar.** The ideation's "back on the safe side at the next 1h close" read literally is the crossing bar's own close. That is nearly mechanical: if mark did not cross in that hour, mark's close (which tracks last's) is on the safe side, so last's close mostly is too. The registered outcome is the close of the **next** bar (+1h, bar fl + 1), with +4h as the secondary and the crossing bar's close descriptive only.
- **Empty or thin samples:** every estimator returns no pass below its minimum (LQ4F-X 30 matched events per part, WICK 30 units per group, FREAD 30 origins, BASIS-F 10 tokens).
- **Bootstrap floors:** B = 2,000 (4,000 for LQ4F-X, 10,000 for the Spearman), so p floors at 5e-4 / 2.5e-4 / 1e-4. Each id registers an analytic companion p next to it: a week sign test (FREAD), a day-clustered delta-method z (RSF, WICK), a day-cluster t (LQ4F-X), Fisher z against 0.3 (PEGF-RK, BASIS-F).

## 7. The daily extraction REP-PEGF needs (the desk adds the loop)

No desk loop was added. The command, idempotent and read-only on the lake:

```
PYTHONIOENCODING=utf-8 timeout 3600 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1600 --slots heavy --threads 1 --name repl2b_pegf -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.repl2b.pegf extract
```

- It does nothing before 2027-01-01 02:00 UTC.
- It never rewrites a day already on disk. It writes through a .part file and renames.
- It stops once 2026-12-31 and 20 collected days of 2027 are on disk (backstop 2027-02-14).
- Run it daily, away from repl_as1f's 10:40 UTC slot (never two flow_3s passes at once). For example 11:40 UTC.

## Seen before registering (disclosed)

- The counts above, the reproductions and the proxy agreement.
- No target statistic. The flow_1m-vs-bar proxy and the December dry run of the peg read are on READAUD's / COSTAUD's own published data, not on a REPL-2b target.
