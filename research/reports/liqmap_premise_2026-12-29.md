# LIQMAP premise step D-LIQMAP-P (2026-12-29)

**What this is.** Charter v3 PS-1 step for programme LIQMAP (IDEATION-9 2026-12-29i, section 6: AUD-LQMAP-CAL primary; AUD-LQ3-DECAY, AUD-LQMAP-NET, MEC-LQ-OIDROP; exact checks D-LQM-1..3, D-LQ-SIDE, D-LQ-CARD). It is committed before the registration commit.

- Counts, mechanics, comparators and reproductions only. No realised liquidation USD was summed over any target's event, hour or bar: the outcome joins (`cal.attach_realised`, `decay.attach_y`, `oidrop.attach_forced`) were not called. The exact checks were not run.
- Code: `src/ai_trader/research/liqmap/` (common, data, cal, decay, oidrop, dchecks, premise, run, record, later). Tests: `tests/test_liqmap.py` (11, offline, pass). The code is frozen at this commit.
- Outputs: `data/research/liqmap/premise_<part>.json` (git-ignored). Every part has `all_pass: true`.
- Every job ran through the governor (light slot, 1,200 MB or less, 1 thread; peak 873 MB). Nothing was downloaded. Config, the lake, the desk code, desk loops and crates are untouched. So are the pinned functions (`regimes.label`, research.biases, sigma_shadow.realised, scripts/meta_study.py).
- Lake reads end at AS_OF = 2026-12-29 00:00 UTC, as LIQGATE's.

## (a) The comparator: the printed map

The archive up to AS_OF was printed by the desk code at **aff21eb** (origin/main when LIQMAP started). Line numbers are at that commit.

| what | where (aff21eb) |
|---|---|
| model docstring: 7 d of 1h OI increases, 50 / 50, 10 / 25 / 50x, mmr 0.5 %, "OI decreases are not attributed (so it overstates)" | `desk/geometry.py:14-17` |
| constants `LIQ_LEVERAGE`, `LIQ_MMR`, `LIQ_BIN_FRAC` (0.25 %) | `geometry.py:39-41` |
| `liq_map` | `geometry.py:195-236` |
| closed 1h bars over 7 d | `:200` |
| **OI decreases skipped** (`z <= a: continue`) | `:217` |
| USD = ΔOI × typical price | `:219` |
| bins relative to the snapshot price | `:224` |
| top 3 per side, `est_usd` | `:231` |
| called per token | `:348` |
| OI input: REST 1h × 200 | `desk/snapshot.py:454` |
| challenge card `oi_model_7d` (the same function on the card's OI) | `desk/challenge.py:975` |
| LQ3 card `lq_card` (drops bins swept since the map's as_of, `:367`) | `challenge.py:360-395` |
| LQ3 map choice: newest `data/research/lq2/site*/index.json` at or before as_of | `challenge.py:739-759` |
| tape `liq_summary`: 24 h q99, zero-filled, `cluster_60m` | `desk/tape.py:83-109` (q99 `:105`, cluster `:107`) |
| collector side label: Bybit S = "Buy" -> "long" | `crates/at-flow/src/collector.rs:92`; known_ts `:97` |

sha256[:16] of the LF text at aff21eb: geometry.py 676ca76e9ca19112, snapshot.py cc53b6212c803162, challenge.py eebe5c50f38588be, tape.py ea42dfde31f631dc, collector.rs d6064b294f260887.

**Changed during this premise (f64fa1c, DESKFIX for DCHK-9).** tape.py now marks collector downtime unknown (`nanquantile`, a coverage field). The card hides the LQ3 line once the map is older than `LQ3_SHOW_MAX_AGE_D = 7.0` days, a value set a priori. AUD-LQ3-DECAY now tests that cutoff. geometry.py and `lq_card` are unchanged. Every archived snapshot before AS_OF was printed by the old code.

**Replay of the live `geometry.liq_map` against the printed bins.**
- Inputs are rebuilt where the REST data are on disk:
  - BTCUSDT: lake 1h bars and lake 1h OI (BTC is the only symbol with 1h OI in the lake);
  - other symbols: the LQ2 REST cache (`data/research/lq2/cache`, 1h OHLC + OI to 2026-12-09 14:00), for snapshots at most 2 h after the cache's last bar.
- **2,114 of 2,114** replayable (symbol, snapshot) pairs reproduce all six printed bins exactly. 746 are BTC (lake); 1,368 are from the cache, across 746 snapshots. The worst `est_usd` difference is 0.045 %, from rounding of the cache's halved OI.
- **The LQ2 cache stores OI halved and one hour early.** cache `oi[t]` = desk / lake `oi[t + 1 h]` / 2. The ratio is 0.5000000 (sd 4e-9) over 1,672 BTC hours. Read raw, the replay is off by 2x and shifted. `cal.source_for` undoes it, after which every pair matches. This matters for anything else that reads the cache. The LQ3 maps' fitted scale k absorbs a constant factor, so the cards are unaffected.

## (b) Reproductions

| source | published | reproduced | check |
|---|---|---|---|
| **H-REP-LQ4F** (READAUD, frozen `readaud/lq4f.py`, B 4,000) | 276 matched, mean d +0.789, halves +0.67 / +0.86, USD ratio about 2 | 276, **+0.7891** [0.612, 0.966], halves 0.671 / 0.858, USD ratio 1.993, 16 days | exact |
| **LIQGATE coverage and dedupe** (liqgate_premise (c); `liqgate.data.build_liq` run into this programme's directory) | 1,224 hours; 335 with no print (250 / 85); 33 alive no-print hours; 483,834 distinct prints from 631,508 raw rows; covered-minute shares 49.5 % / 86.3 % | identical: 1,224; 335 (250 / 85); 33; 483,834 / 631,508; 0.4953 / 0.8629 | exact |

- REP-LQ4F summed **raw** lake rows. It ran before DCHK9 found that 23 % of rows are repeated ingestions. LIQMAP uses the deduplicated prints throughout.
- The lake now holds 638,746 rows in all (LIQGATE: 637,939); the window count is unchanged.

## (c) Coverage, splits and mechanics

**The rules (reused from LIQGATE, a85cc69 / liqgate_2026-12-29.md):**
- **Coverage.** A (symbol, minute) is covered iff the symbol has a flow_1m row in that minute AND at least one print on any symbol falls in its UTC hour. Uncovered minutes are unknown, never zero.
- **Dedupe.** One print per (symbol, event_ts, side, price, size), the earliest known revision.

**Counts:**
- The archive holds 782 snapshot directories with a geometry.json, and 747 snapshots before AS_OF. **Only 5 are in November, all on 2026-11-15**, then nothing until 12-06.
- 158 symbols were printed before AS_OF. **85 have flow_1m**. The other 73 have no minute path and no coverage, so they are excluded: mostly TradFi perps and new listings.
- 22,313 token-snapshots; 15,977 on symbols with flow_1m.
- The 75 minutes after a snapshot are fully covered for 96.3 % (Part A) and 99.5 % (Part B) of token-snapshots.
- For context: BTC's flow rows are missing for 30.2 % of minutes from 11-08 to AS_OF. DCHK9 found 29.5 % to 12-29 15:54.

**Splits (internal, post-cutoff, one Nov–Dec regime).**
- The brief asked for November vs December. That works only where November has data:
  - **MEC-LQ-OIDROP and D-LQ-SIDE use November / December** (lake OI and prints from 11-08).
  - **Snapshot-based ids** (CAL, NET, D-LQM-1..3, D-LQ-CARD) would have a November part of 5 snapshots on one day. They use a day-balanced split, fixed here on day counts: **Part A = snapshots before 2026-12-19 00:00 UTC** (11 days, 289 snapshots), **Part B = from 12-19** (10 days, 458 snapshots). That is close to REP-LQ4F's 12-19 06:00.
  - **AUD-LQ3-DECAY** has two maps: site, as_of 2026-11-29 06:00, and site_lq3, as_of 2026-12-09 15:00. The ideation made them the parts. But map A's young bucket (age under 3 days) has event hours on only **2 covered days** (11-29, 12-01), which is too few for a day-cluster test. So the verdict pools both maps into one statistic, with days resampled jointly. The per-map values are descriptive.

**Mechanics:**
- Snapshots print at hh:09 and hh:39 (`as_of` is 0-1 min after the directory name).
- A printed bin's first touch comes a median 17-18 min after the snapshot.
- Bins are wide in USD: the median printed `est_usd` at an event is USD 130k (A) and 96k (B).
- One event per (symbol, side, absolute bin, UTC day). 4 of 1,288 candidates are dropped for an uncovered realised window.

## (d) Units (no outcomes)

| id | unit | Part A | Part B | MDE / power (assumptions stated) |
|---|---|---|---|---|
| **H-AUD-LQMAP-CAL** | events: a printed top-3 bin entered within 60 min, realised window covered | **461** events, 11 days, 51 symbols (long 176 / short 285; dist < 2 % 222, 2-5 % 161, > 5 % 78) | **823**, 10 days, 54 symbols (467 / 356; 428 / 266 / 129) | sd of ln(1 + est / 1000) 1.6 / 1.8; MDE of the median 0.40 / 0.35 log units at design effect 3 (0.66 / 0.57 at 8), against a threshold the zero-realised case would clear by about 3.2-3.5 log units |
| H-AUD-LQMAP-NET | CAL's events with a replayable snapshot | **99**, 7 days, 16 symbols | **20**, 6 days, BTC only | every gross replay equals the printed est (119 / 119); **median netted / gross est = 0.97** |
| H-AUD-LQ3-DECAY | eligible hours with a printed LQ3 cluster entered | map A: young 59 (2 days), mid 87, old 54 (11 days); map B: young 71 (4 days), mid 51, old 67 (11 days) | **pooled: young 130 events on 6 days, old 121 on 20 days** | at LQ4F's scale (per-event sd × √DE ≈ 1.53): SE(T) 0.15, MDE 0.38; power about 0.8 at full decay (T = -0.40), lower with only 6 young days |
| H-MEC-LQ-OIDROP | 4h OI-decrease bars, all 240 minutes covered | **2,357** bars, 19 days, 91 symbols (34 % of decrease bars fully covered) | **6,619**, 26 days, 92 symbols (82 %) | MDE of the median share about 0.017 / 0.010 at sd 0.15, design effect 3 |

**Consequences fixed here, before any outcome:**
- **NET gets a materiality margin.** The netted map differs from the gross map by about 3 % at the events (median 0.97), so any gain in log error is mechanically tiny. A netted map is worth a geometry version only if it cuts the mean absolute log error by **≥ 0.10 ln units**. NET passes iff lb95 > 0 **and** the mean gain ≥ 0.10. It fails iff ub95 < 0.10. Its prior is lowered from the ideation's 0.10 to **0.03**, because this count makes a material gain implausible. The change is disclosed.
- **NET Part B is BTC only.** That is all the 1h OI on disk after 12-09.
- **DECAY's verdict is pooled** (above). Its later read waits for a refreshed LQ3 map.
- **CAL needs no later read for power**, but gets one anyway (Jan-Feb 2027), as the brief asks for short holdouts. So does OIDROP. NET's later read is BTC-only unless 1h OI of other symbols gets recorded.

## (e) Weighting (fixed)

| id | unit weight | statistic | clusters |
|---|---|---|---|
| CAL | one event = one unit | median of x = ln((1 + realised / 1000) / (1 + est / 1000)); ratio of sums descriptive | UTC day of the touch |
| NET | one replayable event = one unit | mean paired gain \|x_gross\| - \|x_net\| | UTC day |
| DECAY | one matched event = one unit | T = mean d(old) - 0.5 mean d(young), pooled over both maps | UTC day, resampled jointly across buckets |
| OIDROP | one covered OI-decrease bar = one unit | median share = forced USD / drop notional; ratio of sums descriptive | UTC day of the bar open |

## (f) Point in time and metric sanity

- **PIT, 7 / 7 checks pass:**
  - prints known by 12-28 23:59:55;
  - 0 prints with known_ts < event_ts;
  - flow ends 12-28 23:59;
  - the first touch is at least 1 min after the snapshot;
  - snapshots are first-seen (as_of 0-1 min after the directory time);
  - OI known by 12-28 20:00;
  - no realised window crosses AS_OF.
- **Sanity, 14 / 14 checks pass:**
  - empty and under-10 samples give no verdict;
  - zero realised passes CAL; realised = est fails it;
  - est = 0 stays finite (the ln(1 + USD / 1000) unit);
  - identical gross and net maps do not pass NET; an immaterial gain fails it;
  - DECAY handles an empty bucket and 2-day buckets (no verdict), full decay (pass) and no decay (fail);
  - OIDROP handles zero shares and a 0.5 share;
  - the relative-bin round trip holds.

## Seen before registering (disclosed)

- These counts.
- The printed `est_usd` distribution at the events.
- The netted / gross ratio at the replayable events.
- REP-LQ4F's reproduced numbers.
- The published READAUD, REPL2B, LIQGATE and DCHK9 results.

No realised liquidation USD at any event, hour or bar of a target was computed.
