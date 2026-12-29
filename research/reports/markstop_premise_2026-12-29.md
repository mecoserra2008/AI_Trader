# MARKSTOP premise step D-MARKSTOP-P (2026-12-29)

**What this is.** Charter v3 PS-1 for programme MARKSTOP (IDEATION-8 2026-12-29h, programme 2): MarkPrice vs LastPrice
exchange-side stop triggers on the 1m mark klines. Counts and mechanics only, committed **before** the registration. The
pilots printed standard errors and counts, never a test-window mean, share or ratio. Everything below was seen before
registering.

- Code: `src/ai_trader/research/markstop/` (common, extract, units, mae, rpi, premise, run, record), frozen at this commit.
  Tests: `tests/test_markstop.py` (11, offline, pass).
- Outputs: `data/research/markstop/premise_{comparator,repro,proxy,counts,pilot,sanity}.json` (git-ignored). Every part passes.
- Every job ran through the governor (light slot, 800-1,200 MB, 1 thread). Nothing was downloaded. The lake, the archive,
  config, crates, the engine and desk loops are untouched. The only derived data is a 25-coin 3 s extract of the
  flow_3s archive (`data/research/markstop/x3/`, 154 MB, 50 day files).

## (a) Comparator: the live stop trigger

| where | value |
|---|---|
| config/settings.yaml:16 | `stop_trigger_by: MarkPrice` (tp_trigger_by LastPrice, :17) |
| config/risk.yaml:101 (live_small, the live engine) | `stop_trigger_by: MarkPrice` |
| crates/at-exec/src/bybit.rs:105, :114 | slTriggerBy = the configured trigger on the entry and on set_trading_stop |
| crates/at-bybit/src/trading.rs:169 | `body["slTriggerBy"] = json!(sl_trigger_by)` |
| crates/at-risk/src/live.rs:214 | validation: MarkPrice, LastPrice or IndexPrice |
| crates/atx/src/live.rs:839 | per-trade override (the scalper's stops) |
| config/scalp_kava.yaml:35 | the scalper's stops trigger on LastPrice |

So desk and trend stops trigger on MarkPrice; the scalper already uses LastPrice.

## Reproductions (before reuse)

- **H-MEC-MARK** (READAUD `mark.json`, readaud.mark.build at its LAKE_AS_OF): exact. Crypto share 0.058077 (A, 34,265 units) /
  0.073888 (B, 231,607); last-only 147 / 1,492; mark-only 21 / 158.
- **H-MEC-WICK** (REPL-2b `res_wick.json`, crypto, +1h): exact on all 13 statistics, max abs diff 0.0. Delta 0.3255 (A) /
  0.2622 (B); last-only 1,903 / 15,650; both 32,275 / 215,190.

## (b) Proxies

- **Mark.** markk 1m mark aggregated to hours equals the lake 1h mark bars (open, high, low, close; relative diff < 1e-9) in
  100 % of overlapping hours on all 25 coins (1,308 hours each; BTC 1,403). The 3 x 3 spec (BTC, SOL, XAU on 11-10, 12-05,
  12-20) is exact. So the mark side has no proxy error.
- **Last (3 s extract vs lake 1h last klines),** on hours with at least 1,100 of 1,200 rows: the extract's high / low lie inside
  the kline range in 99.6-100 % of hours. They equal it exactly in 93-97 %. The close is exact in 97-99 %. p99 of the absolute
  high / low difference is 3.6-23 bp. **So the collector misses some extreme prints.** A last-price trigger located on the 3 s
  data is therefore sometimes late or absent. The design below handles this.

## (c) Mechanics: the 3 s archive is gappy

The flow_3s archive covers 2026-11-07..12-27 with **2026-11-22 missing**. Only 23 of the 50 days are near-complete (BTC at
least 28,000 of 28,800 rows). The rest are partial, from collector outages (laptop sleep): 11-23 has 1,067 rows and 11-30 has 1,200.

A full 24 h window with no 3 s gap would discard most November positions. **The registered design therefore uses each source
only where it is complete:**

- **Whether, and in which hour, last crosses:** lake 1h last klines. They are complete, and an hour bar's extreme is the exact trade extreme.
- **Where inside that hour, and the last fill:** the 3 s extract. It is used only if no row is missing from the hour's start to the
  located crossing. Otherwise the unit is excluded:
  - `last_unlocated` if rows are missing before the crossing;
  - `last_missed` if the 3 s data hold no crossing in that hour.
- **Whether, and in which minute, mark crosses:** markk. It is complete.
- **The last-price bracket in the mark's crossing minute:** the 3 s extract, used only if that minute has at least 18 of its 20 rows
  (`mark_fill_missing` otherwise).
- **The horizon exit (24 h)** is the lake 1h close, the same for both arms.

Exclusions follow collector downtime, which is exogenous to prices. Every count is reported. The cost: Part A (November)
loses about half of its stopped positions.

**Counts after exclusions** (25 coins, entries at every 4h close 11-07..12-27, long and short; `ok` = at least one trigger
fired and every needed price was located; `none` = neither trigger fired within 24 h):

| geometry | part | none | ok | last_unlocated | last_missed | mark_fill_missing |
|---|---|---|---|---|---|---|
| 4 sigma_4h (live trend stop) | A | 6,101 | **335** | 76 | 398 | 2 |
| | B | 6,920 | **616** | 4 | 201 | 1 |
| 1 sigma_1h (desk) | A | 1,444 | **2,455** | 206 | 3,072 | 23 |
| | B | 1,594 | **5,283** | 42 | 926 | 5 |
| 2 sigma_1h (desk) | A | 2,580 | **1,934** | 192 | 2,473 | 21 |
| | B | 3,060 | **4,020** | 59 | 709 | 2 |

TSLAUSDT has no sigma_4h before its 4h frame starts in November, so its Part A 4 sigma_4h positions do not exist. The 4h frame close
equals the 1h close at every 4h entry (0 mismatches).

Other counts:

- **MEC-MARKLAG units** (both prices cross; entries every hour; 1 / 2 / 4 sigma_1h and 4 sigma_4h): `ok` 22,463 (A) / 47,477 (B),
  including TradFi. Excluded: last_missed 29,248 / 8,754, last_unlocated 2,587 / 732, mark_fill_missing 189 / 41.
- **REP-WICK-1M units** (crypto, 1.5 / 2.5 / 4 sigma_1h, outcome minute present):

  | part | last_only | both | next_minute (excluded) | mark_first |
  |---|---|---|---|---|
  | A | 2,098 | 12,430 | 1,282 | 1,543 |
  | B | 5,897 | 28,186 | 3,032 | 736 |

- **MEC-MARKTF units** (TSLA, XAU; last_only + both):
  - TSLA: 576 cash-hour units and 835 off-hour;
  - XAU: 331 cash-hour and 1,543 off-hour.
- **MEC-RPI-TRIG.** mstape events on the 22 markk coins it holds (19 crypto + TSLA, XAU, which D-ST-1 questions): 161,706
  events, 161,526 found. **RPI-triggered: 316 (0.20 %)**, counted without splitting by class. By class, all 22 coins:

  | part | last_only | both | next_minute | mark_first |
  |---|---|---|---|---|
  | A | 2,700 | 16,280 | 1,847 | 666 |
  | B | 21,760 | 103,549 | 11,860 | 2,864 |

  10,863 events are TradFi; they are excluded, because the tiers are crypto tiers.
- **MEC-MAE-MARK.** trend_sleeves.stream on the 23 crypto coins, entries after 11-01, closed by 12-29 11:00: **22 trades,
  8 winners, 7 eligible** (6 in A, 1 in B; 1 below the 0.05 stop-unit floor). **Below any usable sample: registered as
  gated, `run: false`.**

## (d) Metric sanity

The registered statistics were run on synthetic extremes:
- the empty sample gives data_short;
- constant zero gives a finite p and no analytic z;
- 0 / 0 RPI shares give NaN and no analytic p;
- x / 0 gives +inf on the H1 side;
- a constant median works;
- Holm handles a missing p.

All pass.

## (e) Pilots (October 2026, outside every test window; standard errors only)

- **AUD-TRIG-NET at hour resolution** (lake 1h last and mark; the October mark bars are sparse, so only n = 350 positions over 30
  days per geometry):

  | geometry | CR1 SE of mean Delta per position | share non-zero |
  |---|---|---|
  | 4 sigma_4h | 0.0070 R | 0.117 |
  | 1 sigma_1h | 0.0586 R | 0.83 |
  | 2 sigma_1h | 0.0372 R | 0.67 |

  Scaled to the test's stopped positions, the conditional SE is about 0.02-0.07 R for 1 sigma_1h in Part A. The lower end assumes
  independent coins, the upper end full within-day correlation. MDE = 2.49 x SE: about 0.05-0.17 R for 1 sigma_1h, about 0.05 R for
  4 sigma_4h (about 0.06 R conditional SE at 41 pilot stops, scaled to 335).
- **MEC-MARKTF and MEC-MAE-MARK:** no pilot was possible. The October TradFi mark bars are absent, and no October trade has
  complete mark bars. Their power is judged: MARKTF about 0.3; MAE-MARK is gated.
- **MEC-MARKLAG and MEC-RPI-TRIG:** no pilot outside the window (minute data start in the window). Power is judged:
  - MARKLAG: tens of thousands of units, so the SE is dominated by day clustering, about 0.5-1 bp;
  - RPI: 316 RPI events in all, so the ratio is wide and power is low.

## What the premise decides

1. **Fixed before any outcome:**
   - the gap-robust design above;
   - weighting: equal weight per unit;
   - clusters: the UTC entry day for AUD-TRIG-NET, the crossing day for the rest;
   - the primary statistic is the mean Delta per stopped position (status `ok`). The mean per synthetic position is that
     times the stopped share, and it is reported, not tested. Delta is exactly 0 when neither trigger fires, so the sign and
     test are the same, while exclusions cannot dilute the mean.
2. **MEC-MAE-MARK is registered as gated** (`run: false`), because 7 eligible winners are far below 20. The Holm set of the
   secondaries is MEC-MARKLAG, REP-WICK-1M, MEC-RPI-TRIG and MEC-MARKTF.
3. **MEC-RPI-TRIG runs on crypto events only,** with a data floor: at least 10 RPI-triggered both-crossed events per part.
4. **The 3 s last-trigger proxy misses some extreme prints.** A located last trigger may be late, and some last stops are
   excluded as `last_missed`. The registration states the expected direction: missed wicks favour LastPrice in Delta.
5. **The split is internal:** November vs December 2026, one regime, all post-cutoff. No January data are used, and no FWDREP
   id is duplicated.
