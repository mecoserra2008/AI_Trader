# STOPTAIL premise step D-STOPTAIL-P (2026-12-29)

**What this is.**
- Charter v3 PS-1 for block STOPTAIL. It is committed before the registration and holds counts, mechanics and reproductions only.
- STOPTAIL re-tests a post hoc lead from STOPTAPE (`research/reports/stoptape_2026-12-29.md`, section 4) on new data only, under META2 rule 2:
  - December's mid-tier stop-slip tail sits in a few coins.
  - On the 17 markk coins p99 is about 20 bp; on the other mid coins it is about 89 bp.
- **No statistic of a STOPTAIL target was computed.** No slip quantile by listing age was read on any data.
- Seen before registering, and disclosed:
  - STOPTAPE's published numbers, reproduced here;
  - the day-bootstrap SDs of STOPTAPE's post hoc markk-17 split in December, used for the power calculation (PS-1e);
  - event counts by listing-age group.

**Code and run.**
- Code: `src/ai_trader/research/stoptail/` (`common`, `extract`, `premise`, `read`). Tests: `tests/test_stoptail.py` (9, offline, pass).
- Output: `data/research/stoptail/premise.json` and `repro.json`. Every gating check passed (`all_pass: true`).
- Run under the governor (light slot, 1.2-1.5 GB cap, 1 thread). The peaks were 0.7-0.9 GB, and 1.25 GB for the events check, which loads both COSTAUD and MSTAPE reference files.
- Network use: one trade dump (GALAUSDT 2026-12-20, 2.1 MB), deleted after its rows were read back.
- Nothing was written to `data/lake` or `config/`. The December test outputs in `data/research/stoptail/` (c3, turnover, events, status) were removed afterwards. They are the extractor's own files.

## Plain-language summary

- **The January data can be built exactly like December's.**
  - The extractor's c3 build from the lake equals COSTAUD's cache.
  - Its event builder reproduces COSTAUD / MSTAPE's mid-tier crypto stop events key for key on two December days (6,999 and 8,944 events, 0 missing either way).
  - Its tape step reproduces MSTAPE's stored rows column for column (44 columns).
- **The read code reproduces STOPTAPE's numbers.** Mid p99 is 29.05 / 52.04 bp (published 29.1 / 52.0). The markk-17 split is 22.94 / 45.47 (November) and 19.94 / 89.23 (December), against published 22.9 / 45.5 and 19.9 / 89.2.
- **"Recent listings" is loose in the lead.** The five named tail coins were 193 (BTW), 418 (RIVER), 530 (ICNT), 610 (INIT) and 1,240 (WLD) days old in mid-December.
  - A round 90-day rule would put **none** of them, and almost no December mid-tier events, in the recent group.
  - So N is chosen from this premise and **declared post hoc: N = 730 days** (two years). That is the round value that puts four of the five named coins in the recent group. WLD stays established.
- With N = 730, December had **27,090 recent-listing mid events (18 symbols)** and **107,644 established ones (39 symbols)**. Both groups are well populated.
- **Coverage.** The flow_3s collector was down for parts of 5 of December's 24 days.
  - A 0.90 rule on D and D - 1 would have kept only 16 of 24 December days. A 0.50 rule keeps all 24, and STOPTAPE's December sample used all 24.
  - The qualifying rule is therefore coverage of day D ≥ 0.50.

## (a) Comparators and reproductions

| check | reference | result | pass |
|---|---|---|---|
| c3 build from the lake (`extract.build_c3` path: `DayPart.read_asof` + `costaud.build.compact`), 2026-12-20, GALA / DOGE / BTW / WLD | COSTAUD c3 cache (115,200 rows) | identical at COSTAUD's read time; also identical at STOPTAIL's read-time rule (D + 1 day + 4 h) | yes |
| turnover / rank (`extract.turnover_day`) | COSTAUD `turnover.parquet`, 12-04/05 and 12-18/19 | identical n and turnover; ranks identical wherever turnover > 0 (4 zero-turnover ties at the bottom are ordered arbitrarily in COSTAUD; they never reach a tier) | yes |
| events (`extract.events_for_day`), trigger day 2026-12-20 | MSTAPE index, mid tier, COSTAUD cls crypto | 6,999 = 6,999, 0 / 0 one-sided, max relative level difference 3.6e-13, 29 symbols | yes |
| events, trigger day 2026-12-06 | same | 8,944 = 8,944, 0 / 0, max relative level difference 1.5e-13, 30 symbols | yes |
| events, end to end from the lake (`extract.build_events`, 2026-12-20: c3 of 12-18..12-20 built from flow_3s, rolling c3 cleanup) | same | 6,999 = 6,999, 0 / 0; peak 801 MB; all listing times from the lake instruments table | yes (not in premise.json; run once, outputs removed) |
| tape (`extract.tape_symbol`), GALAUSDT 2026-12-20, 5 mid events | MSTAPE `events/GALAUSDT.parquet` rows | 44 of 44 columns equal (rtol 1e-12); raw file deleted after read-back; 0 temp files left | yes |
| read functions (`read.q99`, `read.joint_draws`) on STOPTAPE's sample | STOPTAPE report section 2 and section 4 | mid 29.05 / 52.04; markk-17 22.94 / 19.94; other 45.47 / 89.23 (all within 0.05 of the published values) | yes (repro.json all_pass) |

## (b) Proxies

- **Listing date = Bybit `launchTime`.** This is `launch_ts` in the lake instruments snapshots, which are daily and point in time.
  - Fallbacks, in order: `data/research/allperp/universe.json` `launch_ms`, then the first Bybit perp-listing announcement in `data/research/wmn/events_refresh.parquet`.
  - For December's 64 mid crypto symbols: the lake value exists for all 64 and equals allperp's for all 64.
  - A Bybit perp-listing announcement exists for 30 of them. All 30 are within 2 days of `launchTime`, and all 30 give the same age group.
- **What a failed proxy decides (registered).** An event whose listing time is unknown in every source is excluded and counted. It is never imputed.
- **The tape trigger is a last-price print; live stops trigger on MarkPrice.** This is unchanged from STOPTAPE. STOPTAIL measures the same S, so the comparison with December is like for like. MARKSTOP covers the mark question.

## (c) Counts and mechanics

**Mid-tier crypto events with a through-print, by listing age at the trigger candle (N = 730 days):**

| part | recent (< 730 d) | established (>= 730 d) | unknown |
|---|---|---|---|
| November (12 days) | 3,619 events, 7 symbols | 17,548, 27 symbols | 0 |
| December (24 days) | 27,090 events, 18 symbols (BARD, BTW, CFG, FARTCOIN, ICNT, INIT, LIT, MMT, PIEVERSE, PONS, PUMPFUN, Q, RIVER, SAHARA, USELESS, VVV, XAUT, XPL) | 107,644, 39 symbols (including WLD, STRK, TAO, ONDO, XMR and the 17 markk coins) | 0 |

- FARTCOIN crossed 730 days in late December. HYPE (listed 2024-12-04) is established throughout December.
- Inside the forward window, VVV and TRUMP cross 730 days. Age is computed per event, so their events switch group on the day.
- The group is fixed by the rule, not by name. XAUT (tokenised gold, listed 2025-04) is "recent", which dilutes the lead's effect. That is accepted as part of the registered definition.

**Coverage (flow_3s rows / (symbols x 28,800) per day, from COSTAUD's turnover file):**

| threshold on D (and D - 1) | December days kept (of 24) |
|---|---|
| 0.50 | 24 (24) |
| 0.70 | 21 (19) |
| 0.90 | 19 (16) |

- The registered qualifying rule is coverage of D ≥ 0.50, matching what STOPTAPE's December sample effectively used.
- The tier itself already needs ≥ 50 % coverage of the previous day per symbol (COSTAUD).
- Gaps of more than 10 candles censor the stop search, as in COSTAUD. A low-coverage day has fewer events, not different ones.

**Extraction mechanics for January** (`extract`, built and tested here):

| step | timing | disk |
|---|---|---|
| c3 day (flow_3s, linear, batches of 8 symbols, as of D + 1 day + 4 h) | about 30 s a day (COSTAUD's build log) | about 130-145 MB a day; only the last 2 days are kept |
| events of D (decisions on D - 1 and D, mid tier, crypto) | about 15 s | under 1 MB a day |
| tape of P (one dump per mid symbol, 2 workers, 16 MB chunks) | about 25-35 symbols a day | streamed and deleted; about 10-30 MB kept a month |

- A dump still 404 at P + 3 days is recorded missing. Before that, the run stops and retries the next day.
- MSTAPE kept a 9 s tail of each day's prints for the next day's first events. That truncated the windows of events in a day's last 13 s (about 0.015 % of events). STOPTAIL keeps 19 s, so those windows are complete. This is the one deliberate difference from MSTAPE.

## (d) Metric sanity (synthetic, `tests/test_stoptail.py`)

All pass:
- age-group boundaries (729.999 is recent, 730 established, NaN unknown);
- the write guard (refuses data/lake, config/ and anything outside `data/research/stoptail` and `data/raw/stoptail_tmp`);
- the joint day bootstrap (the same draw for both groups, deterministic by seed);
- the p floor of 1 / (B + 1);
- a supports case and a contradicts case for both ids;
- the primary's gate (fewer than 10 days: no run, and Holm then runs over the secondary alone);
- the qualifying-day walk (coverage, missing tape, pending, backstop);
- the read's refuse-before conditions (no repro, sample incomplete, rows already recorded; a void read at the backstop);
- the tape step on a synthetic dump (trigger price, px_q, raw deleted only after read-back, tail kept);
- a 404 that defers and then becomes missing.

## (e) Power from the pilot

Pilot = day-bootstrap SDs (2,000 draws) of STOPTAPE's post hoc markk-17 split on December's 24 days:
- markk p99 SD 1.33 bp;
- other p99 SD 16.4 bp;
- the difference's SD 16.3 bp (5-95 % band of the difference 49-101 bp).

| quantity | 30 days, same group sizes | 30 days, scaled to the age groups' December sizes |
|---|---|---|
| SE of D = p99(recent) - p99(established) | 14.6 bp | 23.0 bp (recent group 27,090 vs other 66,718 events: x 1.57) |
| MDE above the 10 bp margin (one-sided 5 %, power 0.8) | 36 bp (true D about 46) | 57 bp (true D about 67) |
| power if January repeats December's 69 bp gap | 0.99 | 0.82 |
| power at half that gap (35 bp) | 0.53 | 0.28 |
| SE of p99(established) | 1.2 bp (markk-like) | 1-5 bp (the heavy-tail old coins WLD, STRK and TAO are in the group) |
| MDE below 35 bp | about 3 bp | up to about 12 bp |

**What this means.**
- If January repeats December, the primary is well powered.
- If the post hoc gap shrinks by half, as post hoc gaps usually do, power is about 0.3-0.5.
- This is disclosed before registration. No extension is pre-registered (IP-1): an inconclusive primary stays inconclusive.

## Decisions fixed here (carried into the registration)

1. **N = 730 days, declared post hoc** (from the named tail coins' ages above). The margin is 10 bp, one step of the desk's budget grid. The secondary threshold is 35 bp, the pending budget candidate.
2. **Sample.** Trigger days from 2027-01-01. The first 30 qualifying days in calendar order, every earlier day decided.
   - A day qualifies iff three things hold: flow_3s coverage of D is ≥ 0.50; D has at least one event; and at most 1 % of D's events sit on symbol-days whose dump is missing.
   - Backstop: on or after 2027-03-04, read with the qualifying days through 2027-02-28 if there are at least 20. Otherwise the read is void.
3. **Event design, S, weighting (per event) and the day block** are exactly COSTAUD's, MSTAPE's and STOPTAPE's, apart from the 19 s tail.
4. **Gate for the primary.** Each group needs ≥ 1,000 events, ≥ 10 days and ≥ 3 symbols. Otherwise the primary does not run (`run: false`, `tier3a: false`, inconclusive).
5. **Risk.** C: had about 33 GB free on 2026-12-29. DATAOPS projects the 20 GB floor around 2027-01-15..20.
   - At the floor the extractor stops (it never goes below 20 GB) and resumes when space returns.
   - It can resume only while the January flow_3s days are still in the lake. Pruning starts around 2027-02-10.
   - The disk is the user's decision (DATAOPS 1.5). If it is not resolved, the backstop may leave fewer than 20 days, and the read is void.
