# TRENDHS premise D-TRENDHS-P (2026-12-30)

Programme TRENDHS (IDEATION-13, research/ideation/2026-12-30b_candidates.md, programme 4; specs in 855c262) asks whether per-market V11 trend profitability is a trait: does a market's official V11 net Sharpe in 2005-2015 rank its 2016-2026H1 Sharpe (TRT-V11-MKT), and do the in-sample ranks carry into forward marks to 2027-12 (TRT-V11-MKT-L, IP-1)? This is its premise step (charter v3 PS-1 / RB-1), committed alone before the registration. The four TRENDHS D-checks (D-V11-PARAM, D-SPECA-PCTL, D-FUT-ROLL, D-V1C-DEBIAS3) already ran in IDEATION-13's exact-check block (c2bb962 / 1d032f8). They are not re-registered here; D-FUT-ROLL's output is only read for the roll caveat.

- **Seen before registering:** reproductions of V11's published numbers, counts of sessions per market, D-FUT-ROLL's missed rolls per half, the two controls (vol-of-vol and mean |forecast|) per market and half, synthetic metric checks and pilot powers. **No per-market Sharpe was computed**: `common.table(..., outcome=False)` leaves it out, and no persistence or rank statistic was run on data.
- **Inputs (read-only):** TRENDSR's frozen raw cache (trendsr.data.raw_path: trendsr/raw, cotx/raw), the forward producer's merged cache trendsr/forward/raw with marks_latest.parquet and marks_firstseen.jsonl, trendsr/daily_futures.parquet and results.json, TRENDSR's stored V0 per-instrument tables, IDEATION-13's D-FUT-ROLL.json and v11_official.npz.
- **Code:** src/ai_trader/research/trendhs/ (common, panel, premise, run, record, later), frozen in this commit. Tests: tests/test_trendhs.py (10, offline).
- **Outputs:** data/research/trendhs/premise.json (80 KB).
- **Runs:** both premise runs ran under the governor (light slot, 1 thread, `--mb 1200`, name trendhs). Nothing was downloaded, and no process, config, crate, engine, lake or forward-producer file was touched.

## RB-1 reproductions (all pass)

| check | result |
|---|---|
| a. `v11u.fastv11` official (all-ones universe, keep_inst) vs trendsr daily_futures `V11_trendonly` | 5,677 sessions, max abs diff 0.0 |
| a. V11's published perf (results.json) re-derived with `trendsr.run.perf` | IS 2005-01-04 .. 2026-06-30: Sharpe 0.566309, HAC t 2.36652, ann. return 7.49 %, vol 13.23 %, max DD 25.9 % (n 5,552); HO 2026-07-01 .. 12-22: Sharpe 0.759272 (n 125). Every field equal (abs diff 0.0) |
| a. Per-market contributions (NAV fractions, net of cost) sum to the book | max abs diff 2.1e-17 |
| a. Against IDEATION-13's cached official run (v11_official.npz, D-V11-PARAM) | per-market contributions equal (max abs diff 0.0) |
| b. TRENDSR's stored V0 per-instrument net P&L / previous NAV vs daily_futures `V0` | 5,677 sessions, max abs diff 1.4e-17 (the V0 arm is usable) |
| e. Forward rebuild from trendsr/forward/raw vs the producer's marks_latest.parquet | 5,681 sessions, max abs diff 0.0; per-market sum = book (2.1e-17); IS per-market contributions equal to the frozen cache's (0.0) |

## Counts (no outcome)

- **Markets.** 46 (FX 9, equity 10, ags 10, energy 5, metals 5, bonds 5, crypto 2). No STIR or vol futures are in the official panel.
- **Groups for the dummies** (trendsr.data classes merged to six): FX, Rates (bonds), Equity, Energy, Metals, Ags; crypto has no eligible market.
- **Eligible units (>= 504 active sessions in each half, finite controls): 42.** Ags 10, Equity 9, FX 9, Energy 5, Metals 5, Rates 4. Excluded: RTY (0 / 1,001 active sessions in half 1 / half 2), BTC (0 / 856), ETH (0 / 77), UB (229 / 2,706). An active session is one with a position held into it.
- **Active sessions per unit:** half 1 (2005-2015) median 2,631 (min 817, BRN from 2012-10; FESX9 from 2012-05, NIY from 2009-03); half 2 median 2,705 (min 2,676); HO median 125 of 125 (min 111). All 42 units meet the HO minimum of 60.
- **Per decade** (active sessions, in premise.json per market): every unit is active through 2010-2019 and 2020-2026H1; 2005-2009 is partial for 6M, LE, GF (from 2006), NIY (2009) and absent for FESX9 and BRN.
- **Partial controls: k = 7** (5 group dummies, vol-of-vol, mean |forecast|), so n - 3 - k = 32.

## Roll caveat (D-FUT-ROLL, read, not recomputed)

- yfinance front-month splices with TRENDSR's detected-roll rule. Missed expected-roll windows on tier-F markets: 67 in half 1, 57 in half 2, 8 in the HO. Tier-S index proxies (DX, FDAX9, FESX9, HSI, LFT9, SXF, YAP4) have no rolls.
- D-FUT-ROLL found no sleeve-level artefact (+1.1 % of sleeve IS P&L on missed candidates) and one material market: **BRN** (+0.96 % of NAV on missed candidates against its own +2.2 % IS P&L; all 5 of its misses in our IS fall in half 1). The per-market rule also fired for 6M, 6N and ETH as ratio artefacts.
- **Arm fixed here:** the IS statistic re-run without BRN, 6M and 6N (ETH is not a unit). It is reported, not the verdict.

## Forward feed (for TRT-V11-MKT-L)

- The forward producer (`trendsr.forward`, refreshed daily at about 23:15 UTC, last bar 2026-12-29) stores **book-level marks only** (marks_firstseen.jsonl: 5 rows from 2026-12-23). There are no per-market forward marks.
- So the later read rebuilds per-market contributions from the merged cache with the frozen code (`panel.official('forward')`). That cache keeps the newest value per date, so yfinance revisions up to the read are included. First-seen book marks already differ from the rebuilt book by up to 0.26 % of NAV on one day (late or revised bars). **Disclosed proxy:** the later read is on revised data, not on point-in-time marks. A per-market first-seen recorder would be a producer change (user / desk).
- The later window starts 2026-07-01, so it contains the HO (2026-07-01 .. 12-22), as the spec states. The rebuilt HO contributions differ from the frozen cache's by up to 0.17 % of NAV on a day, because the forward refresh revised bars from late September. Only the size of the difference was looked at.
- The read needs the producer to keep running through 2027-12-31: it fetches only 3 months per cycle, so an outage longer than about 3 months leaves a hole.

## Metric sanity (synthetic)

All pass:
- identical halves give rho = partial = 1 and the rule supports;
- independent halves give finite rho and partial;
- the class-block bootstrap stays finite with a singleton group (a collinear dummy);
- fewer than 10 units give NaN, and fewer than 20 units give inconclusive;
- a flat series has NaN Sharpe, constant returns have NaN vol-of-vol, and a never-held market is empty;
- the rank test supports a near-identical ranking and returns inconclusive below 20 units.

## Pilot power (synthetic, at the real unit count and session counts)

Assumption: true per-market annual Sharpe has a cross-sectional sd tau, a share phi of it persistent, and sampling SE sqrt((1 + S²/2) / years). Controls are ignored, so IS power is an upper bound.

| tau | phi | IS rule (upper bound) | HO (125 sessions) | later read (~380 sessions) |
|---|---|---|---|---|
| 0.15 | 1.0 | 0.21 | 0.07 | 0.12 |
| 0.25 | 1.0 | 0.67 | 0.17 | 0.33 |
| 0.25 | 0.5 | 0.16 | 0.09 | 0.14 |
| 0.35 | 1.0 | 0.96 | 0.30 | 0.56 |
| 0.35 | 0.5 | 0.36 | 0.13 | 0.25 |

The HO cannot decide the claim (0.07-0.30), which is why IP-1 registers TRT-V11-MKT-L. The later read itself has power of only 0.12-0.56.

## Runtime and pins

- One official run: 13 s; peak RSS 513 MB. The full premise took 30 s.
- `later.PINS` holds 24 sha256 pins: the function sources used by the read (trendsr.run futures_frames / set_costs / fx_dict, forward._use_forward_raw, trendhs panel and common functions, later.run and units_later), whole-file pins of trendsr/engine.py (cdd55f22...), v11u/fastv11.py (d732f181...) and trendsr/data.py (4d2467b6...), and a hash of the decision constants. They are equal to the pins computed in this run. premise.json also stores sha256 manifests of the 52 frozen and forward raw files.

## Fixed by this premise (for the registration)

- Units: the 42 markets above. Segments: half 1 2005-01-04 .. 2015-12-31, half 2 2016-01-01 .. 2026-06-30 (both llm_in_sample history), HO 2026-07-01 .. 2026-12-22 (frozen cache end), later window 2026-07-01 .. 2027-12-31, read on or after 2028-01-07.
- Per-market Sharpe: the daily net contribution in NAV fractions, from the market's first session with a position held into it to its last bar, zeros kept, x sqrt(252).
- Controls per half:
  - vol-of-vol: the sd of the ln sd of daily returns over non-overlapping 21-return blocks;
  - mean |forecast|: the mean |SIGNAL| on the market's bar sessions while tradable.
