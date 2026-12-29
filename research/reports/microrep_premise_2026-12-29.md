# MICROREP premise D-MICROREP-P (2026-12-29)

Charter v3 PS-1 / RB-1 step for programme MICROREP (IDEATION-10, research/ideation/2026-12-29j_candidates.md sections 6.3, 6.5, 6.8, 6.15 and 6.17; launch table section 8). It was run and committed before the registration. It covers reproductions, counts, coverage and the universe. No statistic on a MICROREP target was computed or printed: no markout on spot books or on mid / illiquid perps, no closure on the six XV7 venues, and no A-to-B correlation for either trait.

Code: `src/ai_trader/research/microrep/` (common, flow, premise, as1rep, xv7, basissd, record, later; frozen here). Tests: `tests/test_microrep.py` (14, offline, pass). Every job ran under the governor (`--mb 1200 --slots light --threads 1 --name microrep`). flow_3s was read one UTC day partition at a time through Lake.read_asof at the fixed read time 2026-12-29 20:00 UTC. Outputs go to `data/research/microrep/` (premise.json and the parts it gates).

## RB-1: the parents' published numbers, rebuilt with their own code

| check | rebuilt | published | pass |
|---|---|---|---|
| untested2.flow3s.as1 source sha256 | d20f0117...1ebb1 | repl.as1f.AS1_SHA256 | yes |
| H-AS1 Part A h30 / h60 (mean bp, t) | 0.43577 (13.27) / 0.37648 (7.58) | the same, to 1e-9 | yes |
| H-AS1 Part B h30 / h60 | 0.44136 (10.08) / 0.43648 (8.84) | the same | yes |
| H-AS1 events A / B | 359,460 / 736,466 | 359,460 / 736,466 | yes |
| H-RV4 Part A (pairs, median over pairs, t, events) | 20, 0.84874, 15.61, 991 | the same | yes |
| H-RV4 Part B | 20, 0.88410, 17.35, 4,151 | the same | yes |
| H-TRT-BASIS crypto rho (n), its own code over the snapshots before 07:16 UTC | 0.896516 (41) | 0.896516 (41) | yes |

The frozen functions were run on UNTESTED-2's 3 s cache. Their writers were redirected into MICROREP's folder, and nothing was written to the parents' folders.

## The ports (the code the tests use)

- **AS1Stream** computes as1's markout one UTC day at a time. It carries 1,300 candles per symbol: the 1,200-candle trailing OFI window plus the last 100 candles, whose 300 s markouts need the next day. On the parents' cache it equals `as1()` exactly. The events match in every part (359,460 / 736,466 / 1,095,926). The hourly counts, means and t at 3, 30, 60 and 300 s match to 1e-9. The offline tests check the same equality on synthetic grids with gaps and a missing day.
- **The same stream run on the lake** (the 20 Tier-A perps, one day partition at a time) gives the same 17,376 symbol-hours as the cache run. Counts are equal and the sums agree to 1e-9. The parent statistic is again 0.43577 / 0.44136 bp. So the lake has not changed since UNTESTED-2 read it.
- **rv4_events** with the 3 s constants equals rv4()'s events on all 20 pairs (same times, R to 1e-12).

## Mechanics found (disclosed before registering)

- **H-AS1's pooled statistic drops a whole hour when any symbol has an event whose markout is NaN.** Polars' mean propagates NaN, first within a symbol-hour and then across symbols. This is why Part A has 252 hours at h30 out of 624. On a broad universe almost every hour would be dropped. The MICROREP primary statistic is therefore the event-level mean over events with a valid markout, with symbol-day clusters, as the ideation specified. H-AS1's own statistic is reported beside it as the parent arm.
- **xvenue tape.** The tape's `prem_mid_bp` is 1e4 ln(mid_v / mid_Bybit-perp) (scripts/xvenue_tape.py), not a simple return. The log ratio rebuilt from the stored mids equals it within 0.02 bp on 100 % of rows for all seven venues. `venues.by.mid` equals `bybit.mid` on all 476,576 rows. Upbit's mid is already in USDT. Venue medians of b: OKX 0.0, Binance 0.3, Hyperliquid 0.7, Coinbase -3.3, Deribit -4.5, Bybit spot 6.1, Upbit 8.8 bp. One pair sits far off zero: Upbit KAVA, at a median +1,208 bp (a Korean premium of about 12 %, the same asset). It is kept, because the spike rule is relative to the trailing median.
- **Tape rows.** 598,544 rows in the window, 491,920 after removing duplicate (coin, minute) rows (keep last). 31 lines did not parse, 15,355 rows have no Bybit mid, and the tape covers 44 day files.
- **Freshness** (both legs have a mid and no poll error): Bybit spot 0.97, Binance 0.94, Coinbase 0.91, Hyperliquid 0.79, OKX 0.75, Upbit 0.73, Deribit 0.18. Coins per venue: Binance and Bybit spot 11, Coinbase 10, Hyperliquid, OKX and Upbit 9, Deribit 2 (BTC, ETH).
- **XV7 spike counts** (the registered rule; closures were not retained except on Binance). Part A / B: OKX 723 / 863, Coinbase 1,064 / 1,878, Hyperliquid 885 / 1,191, Deribit 232 / 457, Bybit spot 1,439 / 2,409, Upbit 1,366 / 2,819, Binance 1,167 / 1,945. TRT-RV4HL has 59 coin-venue pairs with at least 10 spikes in each part on the seven venues (48 on the six XV7 venues).
- **The mid tier is small.** Tiers come from live_small.tiers (COSTAUD's port) on the latest covered day in the previous 7 (COSTAUD's turnover / rank and this pass's median spread). Rank counts among collected perps, so the 20 Tier-A perps take the top ranks. Crypto perps outside Tier-A, by part (symbols, symbol-days):

  | tier | Part A | Part B |
  |---|---|---|
  | mid | 18, 86 | 42, 220 |
  | illiquid | 42, 560 | 123, 1,132 |
  | liquid (not Tier-A) | 1, 20 | 3, 34 |
  | below the floor | 22, 244 | 158, 2,806 |

  The ideation expected 40-60 mid symbols a day; there are about 8 a day in Part B. November has only 104 collected perps and heavy downtime, and COSTAUD's coverage gate leaves 11-07, 11-08 and 11-24..26 with no tier. The gate was first written as ">= 20 mid symbols per part". Part A has 18. The gate was re-specified, from counts only, to ">= 10 symbols and >= 50 symbol-days per part". The power is handled by the IP-1 later read REP-AS1-MID-L.
- **Spot books.** All 20 books are present on 51 days, and 99.7 % of candles are usable. OFI is present on 97.3 % of usable candles. Each book has 34 days with at least 50 % usable candles.
- **Linear:** 239 symbols, 8,467 symbol-days, no off-grid rows. Excluded TradFi types (symbols): stock 21, ETF 10, commodity 4, forex 2.
- **Desk snapshots.** From 2026-12-06 the snapshots are a local archive that git does not track. In the window there are 784 xs.json files: 249 in Part A and 535 in Part B. None was rewritten later than 2 h after its snapshot time, and the as_of inside each file sits within 0.94 min of its directory time (spot check of 42 files). TRT-BASISSD has 37 eligible crypto tokens (at least 100 prints in each part; median 248 / 535 prints) and 20 TradFi tokens, which are descriptive only. `xs.FLAG_RULES['basis_abs_bp']` = 25.

## Metric sanity (synthetic extremes)

All checks pass:
- an empty sample gives no verdict;
- when MAD is 0 and the excursion is under the 5 bp floor, there is no spike;
- when MAD is 0 and the excursion is at least the floor, there is one spike with R = 1;
- a stale closure minute drops the event;
- an OFI sd of 0 gives no event;
- three positive clusters give a finite p and finite bounds;
- a trait with n < 5 gives no verdict.

## Pilots and power

- **AS1.** The pilot is 2026-12-29 00:00-20:00, outside the window. Pilot means were computed inside the SEs and not printed. The sd of symbol-day mean 30 s markouts is: spot 0.27 bp (20 books), mid 2.28 bp (8 symbols), illiquid 0.71 bp (49).

  | book | projected SE A / B (bp) | power |
  |---|---|---|
  | spot | 0.014 / 0.012 | P(point >= 0.2) at a true 0.3 bp: about 1 |
  | mid | 0.25 / 0.15 | sign test: 0.20 / 0.37 at 0.2 bp; about 0.56 / 0.89 at H-AS1's 0.44 bp |
  | illiquid | 0.030 / 0.021 | about 1 at 0.2 bp |

  The mid tier is the only underpowered book, so its IP-1 later read is registered with the block.
- **XV7.** The pilot uses Binance, which is not an XV7 venue: 3,112 spikes, per-event sd of the clipped closure 0.316, coin-day design effect 2.43. Projected pooled SE is 0.0065 (A) and 0.0050 (B); per venue it is 0.009-0.032. Power at a true 0.7 against the 0.6 point condition is 0.93 or more for every venue (Deribit A 0.93).
- **Traits.** TRT-RV4HL: n 59, Fisher SE 0.134, power 0.80 at rho 0.4 and 0.96 at 0.5 under the rho >= 0.3 rule. TRT-BASISSD: n 37, partial SE 0.177, power 0.91 at rho 0.5.

## What the registration takes from here

- Primary statistic for AS1: the event-level mean with symbol-day clusters. The parent arm is reported.
- MID: per symbol-day tiers as above. The illiquid tier is the Holm arm. REP-AS1-MID-L is the IP-1 later read on January 2027 (`microrep.later`, pinned source hashes, refuses before 2027-02-03).
- XV7 / RV4HL: every pair is kept, including Upbit KAVA.
- TRT-BASISSD: the 37 tokens listed in premise.json.

Nothing live was changed and no process was touched.
