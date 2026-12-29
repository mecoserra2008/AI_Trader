# XVTF premise step D-XVTF-P (2026-12-29)

**Provenance**
- Charter v3 PS-1. Committed **before** the registration of block XVTF. Counts and mechanics only.
- Source: IDEATION-9 (`research/ideation/2026-12-29i_candidates.md`), programme XVTF: REP-WICK-TF-X (primary), REP-RV4-TF-X, MEC-XT-LEAD; launch row 6 (section 8) and data gap 3 (section 9).
- Code: `src/ai_trader/research/xvtf/` (`common`, `data`, `premise`, `run`, `record`, `later`). Tests: `tests/test_xvtf.py` (14, offline, pass).
- Run: `python -m ai_trader.research.xvtf.premise <step>` through the governor (light slot, 1,200 MB, 1 thread; peak 288 MB). Outputs: `data/research/xvtf/premise_<step>.json` (git-ignored).
- Nothing was downloaded, deleted, started or connected. The cTrader recorders (MCP poller, FIX QUOTE client) were not touched. config/, the lake, the engine, crates and desk loops are untouched. SPYUSDT is refused.

**Seen before registering (disclosed):** the counts below, the comparator lines, the source survivors' verdicts, unit counts at five wick thresholds, the SDs of the registered estimators on placebo truths (the cTrader series shifted by one day), and OILMM's earlier measurement on this same window (WTI vs CLUSDT minute basis: AR(1) half-life 4.3 min; 1-minute returns correlate 0.984; no 1-minute lead).
**Not seen:** any wick-locality share, any cTrader excursion or any spike closure on the aligned truth.

## 1. The premise of the spec was wrong: xt/live holds no usable external quote

The ideation (section 2) listed "cTrader polls from 11-28 (one partition)" in `data/research/xt/live` and asked the premise to count their cadence.

| xt/live directory | files | dates | rows |
|---|---|---|---|
| bybit_book | 187 | 11-28 .. 12-10 (13) | 78.3 M |
| bybit_depth | 171 | 11-29 .. 12-10 (12) | 11.6 M |
| bybit_trades | 224 | 11-28 .. 12-10 (13) | 3.86 M |
| bybit_clock | 178 | 13 | 885 |
| ctrader_polls | 1 | 11-28 | 160 (per-minute poll counters) |
| ctrader_quotes_SAMPLED | 1 | 11-28 | **6** |
| ctrader_clock | 1 | 11-28 | 5 |
| ctrader_fix | absent | | 0 |

- The 6 polled quotes are XAUUSD, BRENT, UKBRENT.F, NAS100, SPX500 and US500 at 2026-11-28 14:32:35-36 UTC, a **Saturday**. Every subscribed CFD was in state `closed` (19 polls, 1 change each: the first read of Friday's close). The other 10 symbols were `unsub`.
- The recorder log (`logs/xt_ctrader_quotes.log`, 9,184 lines, 11-28 .. 12-14) has 5,172 "cTrader app not reachable" retries from 11-28 14:38 and ends at the 12-14 stop with 0 rows. H-XT-1..4, 7, 8 were already recorded inconclusive on 12-27 for the same reason (0 CFD rows in 11-29 .. 12-13).
- No FIX ticks exist (`ctrader_fix/` was never created).
- **Session cadence per symbol: undefined** (0 session-hour quotes for every symbol).

**Decisions (the launch row's rule):**
- **MEC-XT-LEAD is void.** The only external quote on disk inside the lake's flow window is 60 s m1 bars, coarser than the 2 s floor. It is registered as void (run false) so that the trial is accounted for; reopening needs a new id on FIX ticks.
- **The two replications use the minute grid.** The minute-grid truth is the XT pilot's cTrader m1 trendbars, `data/research/xt/ctrader_m1_BARS` (fetched 2026-11-28 14:39 UTC). These are BID OHLC bars with a tick count per minute.
- xt/live's Bybit legs start 11-28 14:00, after the last m1 bar (11-27 ~19:44). So the Bybit leg is the lake's `flow_1m` (linear, known_ts <= 2026-12-29 00:00, latest revision per minute).
- **Deviation from the brief's data list, disclosed:** the m1 bars sit in `data/research/xt/`, not `xt/live`. They are on disk, came from the same XT programme, and nothing was downloaded. The desk can veto this before the run.
- Other on-disk BlackBull data (`data/raw/blackbull_cache`, the DCXT cache) were checked at the manifest level only. They end before 11-28 for every symbol except EURUSD (no Bybit perp), so they add nothing here.

## 2. Comparators (a)

| item | found |
|---|---|
| config/settings.yaml:16 | `stop_trigger_by: MarkPrice     # ... Mark avoids single-venue wick stop-outs` |
| H-RV4 rule (untested2.flow3s.rv4) | trailing 1-day mean / sd, `abs(z) >= 3`, events > 1,200 candles (60 min) apart, R at +60 min, median over pairs |
| H-REP-RV4-XV rule (repl.rv4xv.events_of) | the same on the 5m clock |
| source verdicts | H-MEC-WICK supports, H-RV4 supports, H-REP-RV4-XV supports (both segments) |

REP-RV4-TF-X differs from RV4 by design (the ideation's spec): a trailing 60-minute median / MAD instead of a 1-day mean / sd, and the mean clipped closure share instead of the median over pairs. RV4's 60-minute horizon and event separation are kept.

## 3. Overlap, sessions and joins (c, b)

**Pairs** (Bybit perp -> the cTrader truth, same underlying, cash CFD first). Futures CFDs roll (OILMM saw USOIL.F roll on 11-18). SPXLUSDT vs US500 is a 3x ETF proxy and is excluded. XAUTUSDT is a token and is excluded.

| perp | truth | jointly fresh minutes A / B | days A / B | scale: median b (bp) |
|---|---|---|---|---|
| XAUUSDT | XAUUSD | 3,034 / 2,565 | 6 / 5 | +18.7 |
| XAGUSDT | XAGUSD | 3,032 / 2,565 | 6 / 5 | +23.1 |
| BZUSDT | BRENT | 2,624 / 2,079 | 6 / 5 | -417.1 |
| CLUSDT | WTI | 3,031 / 2,560 | 6 / 5 | -138.8 |
| QQQUSDT | QQQ-24 (5,008 joint minutes; QQQ 190) | 3,143 / 1,865 | 5 / 5 | +16.2 |

- **Jointly fresh** means the Bybit flow_1m row has mid > 0 and book_cov >= 0.5, and the cTrader bar has ticks > 0.
- Part A = week 1 (11-16 .. 11-20); Part B = week 2 (11-23 .. 11-27, US Thanksgiving 11-26).
- **The binding constraint is the Bybit collector, not the CFD.** flow_1m holds 6,712 of 17,280 minutes in the window (39 %) for every perp: lid sleep. The cTrader bars cover 12,308-13,507 minutes per symbol.
- cTrader ticks per minute (median / p10): XAUUSD 468 / 319, XAGUSD 213 / 103, BRENT 71 / 28, WTI 78 / 22, QQQ-24 167 / 116. Session hours come from `ctrader_map.json`: metals and energy Sun 23:00 .. Fri 21:55 UTC with a daily break; QQQ-24 Mon 01:01 .. Fri 21:55.
- **Price-scale check:** |median b| < 500 bp on every join, so there is no unit or scale error. BZ and CL sit at -417 / -139 bp against the cash CFDs (contract-month basis). The RV4 rule uses deviations from a trailing median, so the level does not matter.
- **Proxy (b):** the truth is a BID series, not a mid. A spread change moves the bid, so down-wicks are biased toward "not local" and up-wicks toward "local". The two directions are reported separately.
- **Mark arm (VAR):** void. The lake holds Bybit mark bars at 1h / 4h / 1d only, with no 1m mark (META3 data gap 5).

## 4. Units after exclusions (c)

**REP-WICK-TF-X.**
- **sigma_1h** is H-MEC-WICK's unit: the sd of the previous 168 hourly log returns (>= 120 finite) from the lake's 1h LAST bars. It is defined on 100 % of window minutes.
- A first attempt took sigma from flow_1m hourly closes. It was defined on only 377 minutes per perp, because of collector gaps, so the lake's 1h bars were used instead.
- **Unit:** a one-minute Bybit last-price excursion x >= K sigma_1h beyond the previous minute's close that gives back at least half within 10 minutes. Units less than 10 minutes apart are deduplicated, and each unit needs a fresh truth at minutes i-2 .. i+1.

| K (x sigma_1h) | 2.0 (spec) | 1.5 | 1.0 | 0.75 | 0.5 |
|---|---|---|---|---|---|
| units with truth, A | 0 | 1 | 9 | 37 | **120** |
| units with truth, B | 0 | 1 | 4 | 8 | **40** |
| days A / B | 0 / 0 | 1 / 1 | 5 / 2 | 6 / 3 | **6 / 4** |

- **The spec's 2-sigma_1h one-minute wicks do not occur.** Across 5 perps and about 93 jointly covered hours each, there is not a single one. That is itself the first finding: TradFi perps had no desk-scale one-minute wicks in this sample.
- **K rule (declared in code before the scan ran):** the largest K in {2, 1.5, 1, 0.75, 0.5} at which both parts have >= 30 units on >= 3 days. **K = 0.5**: 120 / 40 units on 6 / 4 days, 25 / 16 symbol-day clusters.
- The median unit is x = 24 bp = 0.60 sigma_1h. These are **micro-wicks**, not stop-distance wicks. The registration says so, and the decision it can inform is correspondingly narrower.
- Units per perp (A / B): XAU 42 / 14, XAG 41 / 14, QQQ 16 / 0, CL 12 / 6, BZ 9 / 6. 134 / 41 Bybit-only candidates; 14 / 1 lack a fresh truth.

**REP-RV4-TF-X.**
- **Spikes:** b = 1e4 ln(Bybit mid / cTrader BID close) with both legs fresh; |b - trailing 60-minute median| >= 3 raw MADs and >= 5 bp; events > 60 minutes apart; b at +60 minutes must be valid.
- **Registered pairs** (XAU, XAG, BZ, QQQ): **24 / 11 spikes** on 6 / 4 days. That is below the 30-per-part gate, so both parts are gated (inconclusive) on this sample.
- Per pair (A / B): BZ 12 / 2, QQQ 7 / 2, XAG 3 / 6, XAU 2 / 1.
- **CLUSDT is descriptive only.** OILMM already measured the WTI vs CLUSDT basis on this exact window (half-life 4.3 min) before registration. It adds 5 / 5 spikes.
- 2-8 flags per pair were dropped for a missing b at +60 minutes. The median |excursion| is 5.7 bp.

## 5. Metric sanity (d)

On synthetic extremes:
- a flat or all-NaN series gives no wick;
- a zero MAD or an all-NaN b gives no spike;
- an empty part is inconclusive (never a pass);
- the trailing median needs 30 valid minutes;
- a wick needs the 50 % give-back and the K threshold;
- the 10-minute dedupe and the truth window i-1 .. i+1 behave as specified;
- the unit closure is clipped to [-1, 1], so a near-zero excursion cannot dominate the mean (unclipped mean and median are reported).

All pass.

## 6. Power from a pilot (e)

Placebo truths: the cTrader series shifted by +1 and -1 day. These carry no alignment, so only the SDs are kept; levels are not reported.

| estimator | part | placebo n | bootstrap SD | design effect |
|---|---|---|---|---|
| wick local share | A | 69 / 106 | 0.064 / 0.052 | 1.10 / 1.16 |
| wick local share | B | 28 / 40 | 0.100 / 0.076 | 1.36 / 0.94 |
| RV4 mean clipped closure | A | 98 / 103 | 0.083 / 0.081 | |
| RV4 mean clipped closure | B | 65 / 95 | 0.091 / 0.062 | |

- **Wick power.** At the true n (120 / 40) the SE is about 0.05 (A) and 0.08 (B). Passing needs lb95 > 0.6 and a share >= 0.7. Power is about 0.5 at a true share of 0.75 and about 0.2 at 0.70 (the pre-stated "smaller than crypto" effect). **IP-1 applies:** REP-WICK-TF-X-L.
- **RV4 power** is 0 on this sample, because the gate fails on counts. **IP-1 applies:** REP-RV4-TF-X-L.
- Both later reads need new external quotes. They are conditional on the user restarting the read-only cTrader FIX QUOTE recorder (data gap 3). They are frozen in `xvtf.later`: the first 10 qualifying weekdays of FIX ticks after 2026-12-30, mid-based minute bars, void if fewer than 10 exist by 2027-06-30.

## 7. PIT

- Every lake row read (flow_1m: 69,797 rows; 1h LAST bars) has known_ts <= 2026-12-29 00:00 UTC.
- Every m1 bar closed before the bars were fetched (file time 11-28 14:39 UTC; last bar 11-27 19:44).

## 8. Splits, families, priors

- **Splits.** Part A = week 1, Part B = week 2: an internal split of one November fortnight. Clean holdout only, not an LLM-cutoff holdout.
- **Families.** REP-WICK-TF-X is DESKAUD (FORECAST), as H-MEC-WICK. REP-RV4-TF-X is xt_gap (RV). MEC-XT-LEAD is xt_leadlag (RV).
- **Priors** (charter v3: min(analyst / 3, kind cap)).
  - REP-WICK-TF-X: replication cap 0.20, analyst 0.55, so 0.183 as in the ideation. It is kept although K moved to 0.5: the prior is about the claim (TradFi wicks are local), not the power.
  - REP-RV4-TF-X: 0.50 / 3 = 0.167.
  - MEC-XT-LEAD: mechanical cap, 0.10 (void).
