# D2GATE premise D-D2GATE-P: the release gate's 30-minute window, comparator and counts (2026-12-29)

- **What this is.** Charter v3 PS-1 premise step for programme D2GATE (IDEATION-10, 411227f, section 12: AUD-D2-TAIL), run and committed **before** the registration commit. Counts and mechanics only. No jump count of any release day was computed: the counts pass reads valid-bin flags only, and the power pilot moves every release clock to the nearest earlier day without a calendar event.
- **Code:** `src/ai_trader/research/d2gate/` (common, data, stats, premise, run, record, later), frozen at this commit. Tests: `tests/test_d2gate.py` (11, offline, pass). Outputs: `data/research/d2gate/premise_{comparator,lm,counts,sanity,power}.json` (git-ignored).
- **Runs:** all under the governor (light slot, 1 thread, `--mb 800`). Nothing was written outside `data/research/d2gate/` (plus a dry run of the run code on placebo clocks into the agent's scratch folder). No lake write, no download, no process touched.
- **Pinned comparators (sha256[:16] of the origin blob):** live/gates.py bf7a672cb2a36736, crates/at-risk/src/live.rs 7e6255bf1748e9a3, research/ws05_tails.py 2604cd51e602e83b, research/repl2/common.py 92cfc58cc39e19fa, research/repl2/d3bn.py cfb1277409a54f19.

## 1. Comparator (PS-1 a)

The ideation described the gate. The live code was read instead, and each number was checked against it.

| item | live code (origin line) | check |
|---|---|---|
| kinds | gates.py:68 `RELEASE_KINDS = ("cpi", "nfp", "fomc")` | equal |
| window | gates.py:69 `PRE_MS, POST_MS = 5 * M_MS, 30 * M_MS`; :134 `a, b = t - PRE_MS, t + POST_MS` | release - 5 min to release + 30 min |
| floor | gates.py:70 `MIN_STOP_SIGMA = 2.0`; live.rs:318 `GATE_MIN_STOP_SIGMA: f64 = 2.0` | equal |
| how atx uses it | live.rs:308-310 and :446: an entry whose re-peg window [now, now + window_min] touches [start, end] needs a stop of at least 2 sigma of its horizon | the gate extends **earlier** with the re-peg window, never later than + 30 min |
| D3's release term | gates.py:185-197 `release_marks`: R0 on the release 5m bin, R1 on the next five bins | R1 offsets +5, +10, +15, +20, +25 min: D3's release term also ends at + 30 min |
| calendar file | gates.py `EVENTS_PATH` | the same events.parquet this study reads |

- **Replay on the four releases inside the flow window** (CPI 11-10 13:30, NFP 12-04 13:30, FOMC 12-09 19:00, CPI 12-10 13:30 UTC). `gates.release_windows` lists each window as not yet active at t - 6 min and active at t - 5, t and t + 30 min. It drops the window at t + 30 min + 1 ms. Start and end are -5 / +30 min. 4 / 4 pass.
- **gates.json now** (read-only, written 21:13 UTC): the one listed window (NFP 2027-01-08 13:30) is release - 5 / + 30 min.
- **Journaled live decisions.** Each of the 27 risk decisions in data/journal/live that carry a gate object was rebuilt with the Rust touch rule on `release_windows` at the gate file's written time. All 27 match the journaled `release` field. None fell inside a window, so the gate has never bound a live entry.
- **DST.** All 95 CPI and 95 NFP rows sit at 08:30 and all 87 FOMC rows at 14:00 New York time. This rebuilds the IDEATION-10 pilot.
- **What the decision would change.** POST_MS is one constant in gates.py (a new gates version). D3's release term would not move with it.

## 2. LM flags (PS-1 b)

- **Reader.** REPL-2's `read_klines` peaks near the 800 MB cap on six-year symbols, so the lean numpy reader `data.lean_klines` replaces it. It equals `repl2.common.read_klines` row for row (minute, close, valid) on HYPEUSDT (831,690 rows) and ENAUSDT (1,440,616 rows). REPL-2's filler rule applies unchanged.
- **Jump flag.** `ws05_tails.lm_detect` runs on the coin's full 5m series under the live gate's name convention (min_share 0.3). On the three non-event coin-days SOLUSDT 2024-03-13, ETHUSDT 2025-08-20 and HYPEUSDT 2026-10-21, it equals the live gate's 90-day-window replay (`repl2.d3bn.build`) on 288 / 288 bins. The window replay's day sums (ok bins, jumps, sum mu) also equal REPL-2's stored `d3_agg.parquet`, with mu to 1e-16.
- **Bulk check.** Two of those days hold no jump, so a bulk check was added: 20 more non-event days per coin, 5,760 bins each, with 22 / 32 / 19 jumps. 0 mismatched bins.

## 3. Mechanics and counts (PS-1 c)

- **Calendar.** CPI / NFP / FOMC rows with `schedule_known_ts <= scheduled_ts`: all 277.

| segment (by release time) | CPI | NFP | FOMC | eligible releases (verdict coins) | eligible coin-release pairs |
|---|---|---|---|---|---|
| llm_in_sample 2021-01-01 .. 2026-06-30 | 65 | 65 | 44 | 165 (62 / 61 / 42), 2021-04-13 .. 2026-06-17 | 2,816 |
| clean_holdout 2026-07-01 .. 2026-12-19 | 6 | 6 | 4 | 16 (6 / 6 / 4), 2026-07-02 .. 12-10 | 304 |
| later read 2027-01-01 .. 06-30 | 6 | 6 | 4 | needs a Binance 1m refresh | |

- **Coins.** The D3 pool's 23 coins, less TRX, ATOM and ETC (no Binance klines): 20 coins. The verdict uses the **19 non-BTC coins**, because BTC's in-sample release behaviour is WS05's fit data (the source of the 30-minute window). BTC is reported as an arm. SUI enters in 2023 (90 pairs), ENA in 2024 (61), HYPE in 2025 (25); the other 16 have all 165 IS releases. All 19 have all 16 HO releases.
- **Eligibility.** A pair needs 8 baseline days, the earliest at least 30 days after the coin's first kline day (the hour-of-day factor's warm-up), at least 6 of the 12 target bins valid on the release day and at least 48 of 96 on the baseline days. Every eligible pair has 12 / 96 valid target bins (median). The nine releases of January to March 2021 are lost to the warm-up.
- **Baseline days.** These are the 8 previous same-weekday days that hold **no row of the event calendar** (any kind), at the release's UTC clock. Every release finds 8 within 16 weeks; 380 candidate weeks were skipped as event days.
- **Mechanics the registration must state:**
  - **The 5m grid aligns with releases.** Releases sit at :00 or :30, so (+30, +90] is exactly the 12 bins opening at +30 .. +85 min.
  - **The FOMC press conference starts at 14:30 ET (+30 min) and runs about an hour**, so it lies inside the FOMC target window. A larger FOMC effect is mechanical, not a sign that the shock is slow. The kinds are therefore registered separately.
  - **Earlier evidence: R-GEO-3 / H-GEO3.** 5m variance 30-60 min after a release is 2.9x baseline IS and 1.7x HO (BTC). A jump rate is a different quantity: the LM flag is relative to the previous day's bipower sigma and the hour-of-day factor, so elevated variance raises it only through the tail. This is disclosed, not used.
  - **The baseline is at the same UTC clock.** In a week that straddles a DST switch, the baseline sits one New York hour off the release's clock. Weekly jobless claims (Thursday 08:30 ET) and PPI / retail sales are not in the calendar, so Thursday and other baselines can contain an unlisted 08:30 release. That biases RR toward 1, which is conservative.
  - **The D3 arm and AUD-D2-TAIL-UNC use the coin's own replayed D3 state with the liquidation term 0** (no Binance liquidation stream). Live elevation can only be higher, so "not elevated" bins are a superset of the live uncovered bins.
- **BTC D3 state replay** (`data/research/d3x/btc_state.parquet`, 2021-01-02 .. 2026-12-19): it covers all 2,280 target bins of the 190 releases from 2021 on, all state-ok.

## 4. Metric sanity (PS-1 d)

- An empty sample returns no ratio and neither pass nor fail.
- Zero baseline jumps return no ratio and no pass. A bootstrap draw with no baseline jump counts as above every threshold.
- A synthetic RR of 2.5 (170 releases x 19 coins with a release-level common shock) passes: 2.68, lb95 2.39, and the GLM matches the pooled RR to 1e-11.
- A synthetic null does not pass.
- `power(0.10, 1.5)` = 0.50.

## 5. Power from a pilot (PS-1 e)

**The ideation's power was wrong.** It assumed SE(ln RR) of about 0.1, with power about 0.6. The pilot ran the registered estimator and release-cluster bootstrap on the verdict coins, with every release clock moved to the nearest earlier non-event day (1-3 days back) and its own 8 baseline days. It gives SE(ln RR) **0.27 IS** (GLM clustered SE 0.27) and **1.39 HO** (GLM 0.99).

The cause is cross-coin co-jumps. A market-wide 5m jump flags many of the 19 coins at once, so the effective sample is the number of release windows with any jump. The design effect is about 13. The placebo RRs are 0.63 IS (ub95 0.94: the day before a release is quieter than its baseline) and 2.49 HO (0.12 .. 8.3). They are descriptive: those days carry no release.

| segment | SE ln RR | power to pass at true RR 1.5 / 1.75 / 2.0 / 2.5 | MDE (80 %) |
|---|---|---|---|
| llm_in_sample | 0.27 | 0.21 / 0.40 / 0.59 / 0.86 | RR 2.35 |
| clean_holdout | 1.39 | 0.07 / 0.08 / 0.10 / 0.13 | RR 38 |

- The pass rule needs the point estimate at or above 1.5, so power at a true RR of exactly 1.5 can never exceed 0.5.
- The holdout cannot decide anything short of a very large effect. IP-1 applies: the later read AUD-D2-TAIL-L (2027-H1 releases, 16 more) is registered but has the same power as HO alone. It needs a Binance 1m refresh (a download, the user's decision), so it is registered as blocked.
- The analytic companion (Poisson GLM, coin FE, release-clustered SEs) gives the same SE as the bootstrap in IS.

## 6. What the registration fixes from this premise

- **Verdict universe:** the 19 non-BTC coins; BTC as an arm.
- **Eligibility:** 8 baseline days, the 30-day warm-up, and minimum valid bins 6 / 48.
- **Pre-stated cuts:** the target window (+30, +90], and the RR thresholds 1.2 (H0) and 1.5 (H1).
- **Prior and kind:** analyst 0.35, a desk-number audit (cap 0.30), so **0.117**. The claim is a second-moment hazard after a scheduled event, tested against a constant the live gate uses. It is not a "near-martingale event / direction" claim (cap 0.03), because no direction is claimed. It is not "X beyond Y's history" (0.02), because the conditioner is a scheduled release, which META3 names as information a target's own history cannot hold. A reader who classes it as an event claim would use 0.03, and the verdict rules do not depend on the prior.
- **Secondaries, from the mechanics above:** FOMC alone (press conference inside the window), the 08:30 ET releases alone, and the bins where the coin's own D3 state is not elevated (whether D3 already covers the tail). Holm over the three.
