# XVREP premise step D-XVREP-P and reproductions D-XVREP-0 (2026-12-29)

Charter v3 PS-1 and RB-1, run **before** registration. Counts, mechanics, comparators and reproductions only. No statistic of an XVREP target was computed: no realised funding at a TradFi origin, and no outcome of a take-profit crossing. Code: `src/ai_trader/research/xvrep/` (common, premise, tpwick, fread_tf, later, run, record). Every job ran through the governor (light slot, 900-1,200 MB, 1 thread). Raw output: `data/research/xvrep/premise_<part>.json` (git-ignored). Every check passed.

Scope (IDEATION-6 2026-12-29f section 6.4): REP-FREAD-TF (primary), REP-FREAD-XV, MEC-TPWICK.

## 1. REP-FREAD-TF is void by its own rule

The ideation said: "void if READAUD's 32,168 origins already include them". They do.

| item | count |
|---|---|
| xs-TradFi instruments in the lake (stock 259, ETF 71, commodity 8, forex 4) | 342 |
| of which with lake funding | 37 (16,330 prints; first print 2026-03-09; 14 with a print before 2026-07-01) |
| settlement interval (mode) | 8 h for 34, 4 h for 3 |
| altwk funding files for TradFi symbols | 0 |
| **TradFi origins inside READAUD's origins file** | **1,965 (38 IS, 1,927 HO) on 14 symbols** |
| of which eligible decile extremes (READAUD's own rule) | **289 (1 IS, 288 HO)** |

READAUD's universe was "every lake funding symbol plus altwk", so the TradFi perps with 90 days of history were already in H-AUD-FREAD's pooled median.

**Re-specification checked, and too small.** TradFi origins that READAUD's file does not hold (2026-07-01 .. 2026-12-22, so that the 7-day outcome is on disk): 154 origins on 14 symbols, all between 12-12 and 12-22. Only **4** are decile extremes (all bottom decile, 2 symbols). No test is possible on that.

What is registered instead (IP-1): a passive later read **H-REP-FREAD-TF-L** on 2027 H1 TradFi origins (all new), with frozen code (`xvrep.later`).

**Comparator (a).** `desk/xs.py funding_stats` and `annualise` equal READAUD's `fread.origin_features` on 18 TradFi origins (6 symbols x 3 dates).

**Reproduction (b).** READAUD's published medians, exact from its frozen origins file with `readaud.fread`: 7 d -1.7579 / -1.9279, 24 h -1.0628 / -1.1921, N 32,168 / 8,794.

## 2. REP-FREAD-XV is data-blocked

- OKX: the cross-venue tape has **no funding field** (0 of 441,155 OKX venue-lines; the collector polls OKX tickers, which carry none).
- The only OKX settled-funding file on disk, `data/research/deep_analogs/NOW/okx_funding.parquet`, holds 100 prints of one unnamed contract over 33 days (2026-10-13 .. 11-15). That is not a 90-day window or a cross-section.
- Hyperliquid: the tape's field (484,364 of 592,395 lines) is `metaAndAssetCtxs` `funding`, the predicted current-hour rate polled once a minute. There is no settled-print history on disk to validate it against (PS-1 b). `data/research/altwk/cg/hist/hyperliquid.parquet` is HYPE's token price, not funding.
- Downloading OKX / Hyperliquid funding history is the user's call. Nothing is recorded for this id.

## 3. MEC-TPWICK

**Comparator.** `config/settings.yaml` takes profits on LastPrice, stops on MarkPrice (READAUD / REPL-2b cite :16-17).

**Reproduction (b), exact.** REPL-2b's H-MEC-WICK from its frozen unit file with `repl2b.wick.delta_stats`: Delta 0.32547 (A) / 0.26218 (B), lb95 0.26636 / 0.23982, last-only 1,903 / 15,650.

**Geometry check.** `xvrep.tpwick.units` with the level on the stop side (distances 1.5 / 2.5 / 4 sigma) equals `repl2b.wick.units_ext` (first crossing bars of last and mark, and the +1h close) on BTC, SOL, DOGE and SUI.

**Design fixed here (before any outcome).**
- Take-profit at rr x the stop distance on the favourable side: rr in {2, 3}, stop k in {1.5, 2.5, 4} sigma_1h. So TP distances are 3, 4.5, 5, 7.5, 8 and 12 sigma_1h.
- Crossing types as MEC-WICK: last-only, or both in the same hour.
- Outcome: the last close of the bar after the crossing hour is back inside the TP.
- Split by entry hour: Part A 2026-10-08 .. 11-30, Part B from 2026-12-01 (the ideation's Oct-Nov / Dec). Lake as of 2026-12-29 09:00 UTC (= MEC-WICK's).

**Counts (no outcome column was formed; the unit file saved here has none):**

| class, part | units | last-only | both | mark first | symbols | crossing days |
|---|---|---|---|---|---|---|
| crypto A | 157,956 | 10,360 | 147,024 | 572 | 55 | 57 |
| crypto B | 161,647 | 12,699 | 148,003 | 945 | 55 | 29 |
| TradFi A (descriptive) | 98,881 | 9,971 | 87,812 | 1,098 | 37 | 29 |
| TradFi B (descriptive) | 107,917 | 10,251 | 95,958 | 1,708 | 37 | 29 |

Crypto Part B last-only crossings by TP distance: 3,455 / 2,771 / 2,477 / 1,686 / 1,515 / 795 at 3 / 4.5 / 5 / 7.5 / 8 / 12 sigma.

**Power (e).** MEC-WICK's day-clustered SE of Delta was about 0.03 (A, 1,903 last-only) and 0.015 (B). Here there are 10-13k last-only crossings per part. At a pre-stated Delta of 0.20, power of "Delta > 0.10" is above 0.95 in each part. No later read is needed.

**Metric sanity (d).** Fewer than 30 crossings of either type returns no statistic and no pass.

## 4. PIT checks (12 per source)

| source | checked | ok |
|---|---|---|
| lake funding, TradFi symbols (invisible before known_ts, visible at it, same rate) | 12 | 12 |
| lake 1h last bars | 12 | 12 |
| lake 1h mark bars | 12 | 12 |

## Seen before registering (disclosed)

- The counts above, including the 4 new extreme TradFi origins (their percentiles only).
- READAUD's and REPL-2b's published numbers, reproduced exactly.
- MEC-WICK's published results on the stop side (Delta 0.26-0.33, flat across distance; TradFi 0.39 / 0.31). MEC-TPWICK is the mirror geometry at larger distances, so a support is likely. Its prior stays at the mechanical cap of 0.10.

No realised funding at a new TradFi origin and no TP outcome was computed or printed.
