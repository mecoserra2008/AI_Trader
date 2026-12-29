# LQFOLLOW premise D-LQFOLLOW-P: the flat margin located, LIQMAP's replay and H-REP-LQ4F reproduced, the replay extended to 11,603 maps; counts and power (2026-12-29)

- Charter v3 PS-1 step before the LQFOLLOW registration (IDEATION-10 2026-12-29j, 411227f, item 20: AUD-LQMAP-MMR). **Counts and mechanics only.** No liquidation USD was summed over any hour of a margin version: `hours.y_table` and `hours.attach_d` were not called. The placebo match uses ln excursion only, so the matched events and their overlap are outcome-free. The H-REP-LQ4F reproduction recomputes a published number on the printed map with READAUD's frozen code; nothing was computed on a margin version.
- Code: `src/ai_trader/research/lqfollow/` (common, data, maps, hours, premise, run, record, later; frozen here). Tests: `tests/test_lqfollow.py` (13, offline, pass). Outputs: `data/research/lqfollow/premise_*.json` (10 MB in all, with the frozen input copies).
- Every job ran under the governor (light slot, `--mb 1200`, 1 thread). Nothing was downloaded, deleted, started or stopped. The lake, the archive, the LQ2 cache, fit and published site, config, crates, risk.yaml, the engine, desk loops and pinned functions were only read. The live `desk.geometry.liq_map` is imported read-only and called with its own `mmr` and `leverage` arguments.

## 1. Which map uses the flat 0.5 % (verified in the live code)

| map | margin | leverage | where (origin/main) |
|---|---|---|---|
| **geometry.json liq_map** (geometry.md every cycle; the challenge card's `oi_model_7d`) | **`LIQ_MMR = 0.005` for every symbol** | 10 / 25 / 50x, equal weights, never capped | `desk/geometry.py:39-40` (constants), `:223-224` (E (1 - 1/L + mmr), E (1 + 1/L - mmr)), docstring `:15`; the call at `:350` passes no margin |
| LQ2 / LQ3 map (the challenge card's LQ3 line) | each symbol's **lowest risk tier** `maintenanceMargin` from Bybit's risk-limit endpoint at build time | grid capped at the symbol's max leverage (`lev_eff`) | `research/lq2.py:6`, `:87-89`, `:188`, `:235`; `scripts/lq2_build.py:270` passes `meta["mmr"]` to `simulate`, `:250` writes it into the site data |

- The body of `liq_map` at origin/main is identical to the one at aff21eb, the code that printed the archive to AS_OF (eecc304 changed only the printed label). The working tree's copy equals origin's.
- **Margins on disk** (no table downloaded; IDEATION-10 data gap 6 stays the user's call): the `mmr` field of the three LQ2 site snapshots (site, built 2026-11-29 06:23; site_lq3, built 12-09 15:26; site_20261229, built 12-29 17:14), copied with sha256 into `data/research/lqfollow/inputs/`. Every symbol listed in two or more snapshots has the same value in all of them (31 / 31). The lake instruments' max_leverage gives the proxy 1 / (2 max_leverage).
- **D-LQPX-MMR decides the alternative.** Its registered rule says the proxy is usable iff at least 80 % of cells match; it found 96 / 290 (mismatch), and the proxy equals the risk-limit MMR within 1 bp on only 17 / 27 symbols (reproduced here: 17 / 27). At 75x the risk-limit MMR is 0.67-1.0 % against a proxy of 0.67 %. So the alternative map ("own") uses the LQ2 `mmr` field, taken from the latest site snapshot **built at or before** each printed snapshot, with **no proxy fallback**. The proxy map is a descriptive arm. This choice was fixed here, before any outcome.

## 2. RB-1: the reused code reproduces its published numbers

| reused code | check | result |
|---|---|---|
| LIQMAP's comparator replay | the live `liq_map` on every printed (symbol, snapshot) replayable on LIQMAP's horizon (each cached symbol's cache end under its latest pre-refresh LQ2 build) | **2,114 / 2,114** exact (746 BTC lake, 1,368 cache): equal to LIQMAP's |
| H-REP-LQ4F (READAUD `readaud/lq4f.py`, B 4,000) | run unmodified, `save` redirected | 276 matched, **+0.7891** [0.612, 0.966], halves 0.671 / 0.858, 16 days: **exact** |
| LIQMAP's deduplicated prints (LIQGATE's rule) | rows and sha256 of `liq_prints.parquet` / `flow1m_hl.parquet` | 483,834 rows; both sha256 pinned and equal |
| D-LQPX-MMR | proxy vs the 27-symbol risk-limit MMR | 17 / 27 within 1 bp: **exact** |

## 3. The replay extended (PS-1a)

- **The LQ2 cache was refreshed on 12-29 at 17:14 UTC** (the LQ2 site refresh, c9cd729). 27 symbols now carry 1h OHLC and OI to 12-29 16:00; 26 still end at 12-09 14:00 or 11-29 05:00. The cache keeps its convention on the new span: BTC cache oi[t] / lake oi[t + 1 h] = 0.5000000 (sd 4e-9) on 1,672 hours to LIQMAP's horizon and on 463 hours after it. LQFOLLOW copied the cache once, with sha256, so a later refresh cannot move its inputs.
- **The live `liq_map` reproduces 11,599 of 11,603 printed maps** (99.97 %; 746 BTC from the lake, 10,857 from the cache; 44 symbols; Part A 3,894 / 3,895, Part B 7,705 / 7,708). The 4 misses are BTWUSDT snapshots; the hours they map to are dropped (2 hours).
- HOMEUSDT and SKYAI1USDT have no flow_1m, so they have no coverage or minute path and are excluded, as LIQMAP excluded such symbols.

## 4. Counts and mechanics (PS-1c, d)

- **Hours.** REP-LQ4F's statistic under LIQMAP's coverage and dedupe, as H-AUD-LQ3-DECAY applied it: UTC hours whose 60 minutes are all covered (LIQGATE's rule), open / high / low from flow_1m, the latest printed map of the symbol at most 60 min old at the hour's open (REP-LQ4F `map_for`), never filled from an older snapshot. Map age at the hour: 4-54 min. 5,509 symbol-hours used; 10,875 hours have no map within 60 min (the 11-15 to 12-06 gap and journal gaps), 72 are not fully covered.
- **Comparison samples.** Each version is compared with the flat map only on hours whose snapshot gives it a different input. Symbols whose own margin is 0.5 % (SOLUSDT, XRPUSDT: 100x, MMR 0.005) give identical maps and are left out, so they cannot dilute the difference. Both versions are matched inside the same sample: placebo = the same version's non-event hour of the same symbol, side and part, nearest in ln excursion (caliper 0.25), with replacement.
- **Margins in the primary sample:** 150x 0.33 % (BTC, ETH); 75x 0.67-1.0 % (18 symbols); 25x 2 % (INIT, RIVER); 20x 2.5 % (PIEVERSE, VVV; 22 rows); 10x 5 % (BTW). Hours without an on-disk margin (the five 11-15 snapshots, ICNT) have no own map.

| AUD-LQMAP-MMR (own vs flat) | Part A (snapshots before 12-19) | Part B (from 12-19) |
|---|---|---|
| hour-side rows per version | 2,694 | 5,326 |
| events own / flat | 122 / 115 | 298 / 268 |
| matched own / flat | **110 / 103** | **278 / 246** |
| matched in both | 70 (7 with a different placebo) | 167 (27) |
| own only / flat only | 40 / 33 | 111 / 79 |
| symbols / days | 24 / 10 | 22 / 10 |

The descriptive arms have similar sizes: proxy 148 / 134 and 278 / 260 matched; own with leverage capped 106 / 103 and 292 / 246.

- **Mechanics.** At 150x the own margin moves every liquidation price 17 bp toward the mark (two thirds of a 25 bp bin); at 75x 17-50 bp away from it; at 25x / 20x / 10x 150-450 bp away, and a layer above the symbol's maximum leverage lands at or beyond entry and is mostly removed as already traded through (pure substitution, kept as the spec states; the capped-leverage arm shows the coherent version). About a third of each version's events are not events of the other.
- **Metric sanity (15 / 15).** Identical versions give Delta = 0 and fail (immaterial); a +0.6 shift passes; -0.6 fails; a +0.03 gain fails the materiality rule; under 30 matched events or 5 days gives no verdict; the proxy at 100x equals the flat margin; caps and version arguments behave; the live `liq_map` with its default equals an explicit 0.005 call, and a 1 / 300 margin moves the bins.
- **Point in time (6 / 6).** Every map is older than its hour (at most 60 min); hours end by AS_OF (2026-12-29 00:00 UTC); prints are known by 12-28 23:59:55; every own margin comes from a site built before the snapshot; instruments are known by AS_OF.

## 5. Power and what the premise fixes

- **Materiality.** A geometry version is worth it only if it raises d by at least **0.10 ln units** (LIQMAP's margin for a netted map; about 12 % of the printed map's +0.79). Since a third of events change, a tiny Delta is possible and must not count as a pass. A part passes iff lb95 > 0, p < 0.05 and Delta >= 0.10; it fails iff ub95 < 0.10.
- **Power (approximate).** It uses REP-LQ4F's per-event sd of d times the root design effect (1.53, LIQMAP's figure) on the discordant units (80 / 217): SE about 0.128 / 0.086, MDE 0.32 / 0.21. Power to pass a part is 0.46 / 0.75 at Delta = 0.20 and 0.19 / 0.31 at 0.10. Both parts together give about 0.35 at 0.20, under 0.5, so IP-1 applies: a later read **AUD-LQMAP-MMR-L** on January-February 2027 snapshots, read on or after 2027-03-08. Outside BTCUSDT it needs the LQ2 cache refreshed through February (the desk's or user's job; nothing is downloaded here).
- **Not independent of LIQMAP / READAUD.** The flat map's d on these hours is H-REP-LQ4F's object (published, reproduced). The new question is only the difference.

## 6. Seen before registering (disclosed)

These counts, the replay equality, the margins on disk, the event and match overlap between versions, H-REP-LQ4F's reproduced numbers, and the published LIQMAP, LIQCOST, TFREP and D-LQPX-MMR results. No liquidation USD was summed over any hour of a margin version.
