# TFREP premise D-TFREP-P: H-AS1, H-REP-WS05-10-NP, MEC-LQPX and STOPTAPE's TradFi arm reproduced; counts, overlap and power (2026-12-29)

- Charter v3 PS-1 step before the TFREP registration (IDEATION-10 2026-12-29j, 411227f, programme 5). **Counts and mechanics only.** No TradFi markout, TradFi liquidation hazard ratio, TradFi print offset or TradFi open-window slip ratio was computed. Power pilots are off target: Tier-A crypto perps for AS1, a 12:00 ET placebo window for the stop slip, the gate's own baseline rate for the hazard.
- Code: `src/ai_trader/research/tfrep/` (common, as1, ws05, lqpx, slip, premise, run, record, later; frozen here). Tests: `tests/test_tfrep.py` (10, offline, pass). Outputs: `data/research/tfrep/premise_*.json`.
- Every job ran under the governor (light slot, `--mb 1200`, 1 thread). Nothing was downloaded, deleted, started or stopped. The lake, the archive, config, crates, risk.yaml, the engine, desk loops and pinned functions were only read. SPYUSDT is excluded everywhere (it is in flow_1m; it is not in any TFREP universe).

## 1. RB-1: the reused code reproduces its published numbers

| reused code | check | result |
|---|---|---|
| H-AS1 `untested2.flow3s.as1` (sha256 d20f0117..., pinned in `repl.as1f`) | run unmodified on UNTESTED-2's own cache, only `save_json` captured | A +0.43577 / B +0.44136 bp, 1,095,926 events: **exact** (t 13.27 / 10.08) |
| TFREP's replica table of as1 | H-AS1's statistic rebuilt from the per (symbol, hour, arm) table | max abs difference 3.6e-15 over 39 numbers |
| COSTAUD / MICRO corrected pooling | the same table, markouts with a missing end dropped per event | +0.4439 / +0.4329 vs COSTAUD's +0.444 / +0.433 |
| LIQGATE H-REP-WS05-10-NP | `np_.rr_stats` on LIQGATE's events file | RR 2.4678 / 4.2849, bands [1.47, 2.95] / [2.97, 6.05]: **exact** |
| LIQGATE event code | `np_.symbol_events` (outcome off) on SOXL, XAU, NVDA vs LIQGATE's rows | 185 / 134 / 96 rows, every non-outcome column equal |
| LIQGATE cluster minutes (R-FLOW-2) | rebuilt from fresh `Lake.read_asof` liquidations and flow_1m through `live.gates.liquidation_flags` | SOXL 12-14 (24), XAU 11-14 (21), NVDA 12-04 (18) equal; equal on every day too; 483,834 prints = LIQGATE's |
| LIQCOST MEC-LQPX `run.lqpx` | run unmodified on px_units, `save` captured | medians -46.25 / +46.86 / -45.21 / +48.78 bp: **exact** |
| LIQCOST `data.px_join_day` | from fresh lake reads (flow_3s day partition + liquidations) on 3 TradFi symbol-days | SOXL 12-04 (732 prints), XAU 11-14 (423), NVDA 12-04 (534): o, o_pre, o_post and in_range equal row for row (equality only; nothing aggregated) |
| STOPTAPE TradFi arm | sample rebuilt from the 27 TradFi MSTAPE files; `stoptape.run.tradfi` | counts equal (final 54,104 mid / 87,049 illiquid); the by-session table equal (us_cash p99 21.17 / 21.66 bp) |

## 2. Counts and mechanics (PS-1c)

**Universe.** The 36 TradFi perps in flow_1m equal the fixed list (instruments symbol_type stock / ETF / commodity / forex). REP-AS1-TF uses 34: CORZ and MARA are excluded as COSTAUD's untradeable books (their book coverage is fine, 99 %; the exclusion is the spec's).

**REP-AS1-TF.** Every symbol has flow_1m minutes with book_cov >= 0.5 on >= 90 % of its minutes in both parts (A 11-07..12-02, B 12-03..12-28; H-AS1's split). November has collector gaps (lid sleep), as H-AS1's own sample had.

**REP-WS05-10-TF.** Eligible TradFi episodes (LIQGATE's rule, >= 3 per symbol-part): **210 (A, 17 days, 13 symbols) / 325 (B, 24 days, 13 symbols)**; SOXL 56 / 124, XAU 42 / 87, NVDA 33 / 58, XAG 27 / 11. The >= 60 gate holds in both parts.

**REP-LQPX-TF.** TradFi prints with a finite offset: long 6,617 / 9,369, short 2,188 / 4,965 (A / B; 21-28 days). The 1,000-print gate holds in every side-part.

**MEC-TFOPEN-SLIP.** STOPTAPE's TradFi sample: stock 99,508, ETF 15,934, commodity 25,711 events (23 stock / ETF symbols). Stock / ETF triggers in [09:30, 09:35) ET: **6,336 on 15 days**, against 18,528 other cash triggers; [04:00, 04:05) ET: 458 on 12 days. November holds 19 open-window events on 2 days, so the sample is effectively December. Week-parity halves: 4,098 / 2,238 open events on 9 / 6 days.

## 3. What the premise changes (findings)

1. **REP-WS05-10-TF is a subset of H-REP-WS05-10-NP's sample, not new data.** LIQGATE's non-pool universe included the TradFi perps: the 210 / 325 TradFi episodes are 18.2 % / 10.8 % of the published 1,151 / 3,020. The TradFi-only ratio was never computed, so the question stands, but the evidence is not independent of the parent (disclosed in the registration; the analyst prior is not raised for it). H-REP-WS05-10-NP-L (Jan-Feb) will again contain the TradFi episodes.
2. **REP-LQPX-TF is a subset of MEC-LQPX's sample, and its per-symbol outcome is already published in aggregate.** The 23,139 TradFi prints with an offset are 4.8 % of MEC-LQPX's units. LIQCOST's report states that every symbol with >= 50 prints per side and month was beyond 20 bp (79 / 79, 165 / 165, 41 / 41, 106 / 106): that includes the 14 / 5 / 15 / 10 TradFi symbols with >= 50 prints. The pooled TradFi median is not published, but it is close to implied. It is registered as a measurement that is not independent (prior capped at 0.20 unchanged); its new content is the TradFi offset by max_leverage. **The later read REP-LQPX-TF-L (January-February prints) is the independent test.**
3. **The open window is not 1-2 % of cash triggers; it is 25 %.** The ideation's MDE assumed 1-2 %. TradFi stop levels set during closed hours are crossed when the cash session opens, so the open window concentrates triggers. Events cluster in 15 days; the day bootstrap is the binding constraint, not the event count.
4. **AS1 power is high, so the IP-1 rule does not call for REP-AS1-TF-L.** The ideation planned it; under IP-1 (later read only when holdout power < 0.5) it is not registered.

## 4. Metric sanity (PS-1d)

All synthetic extremes behave: empty AS1 table gives no point and no verdict; all-zero markouts fail (ub95 < 0.1) and never pass; a zero outside p99 gives a NaN ratio and no pass; a tiny sample is gated; an empty LIQGATE event set gives RR None; the WS05 part rule gates, passes and fails as written; the vectorised session function equals tfrisk's on 3,000 instants; ET minutes are exact across the DST change.

## 5. Power (PS-1e, off target)

| id | pilot | SE | power |
|---|---|---|---|
| REP-AS1-TF | Tier-A corrected-statistic bootstrap SD (0.040 / 0.026 bp), scaled by the TradFi / Tier-A 1-minute return sd (12.1 / 17.3; 7.3 / 13.7 bp) and sqrt(20 / 34) | 0.021 / 0.011 bp | 0.999 / 1.00 at 0.1 bp (approximate: assumes the Tier-A event rate) |
| REP-WS05-10-TF | expected jumps in the eligible windows at the gate's own baseline: 8.6 / 15.1; SE(ln RR) = sqrt(2 / E) | 0.48 / 0.36 | **0.42 / 0.60** at RR 2 -> IP-1 later read REP-WS05-10-TF-L |
| REP-LQPX-TF | MEC-LQPX's day-bootstrap band, scaled by sqrt(prints) (crude: the day clusters do not shrink with the subset) | 6-41 bp | 0.15-0.99 at a true 45 bp -> IP-1 later read REP-LQPX-TF-L |
| MEC-TFOPEN-SLIP | placebo [12:00, 12:05) ET vs other cash triggers (157 events, 12 days): SD of ln R* 0.58 | 0.58 | **0.33** at R 2 (the point condition caps it near 0.5). The later read needs a January MSTAPE tape extraction (a heavy job, the user's call); not registered, so a pass would not be a lead |

## 6. Specification choices fixed here, before any outcome

- **REP-AS1-TF:** primary = the corrected pooling of H-AS1's statistic at 30 s (H-AS1's own statistic propagates a missing markout to the whole hour and drops it; on TradFi books with thin hours that would discard the sample unevenly). Symbol-day cluster bootstrap; Newey-West (lag 2) on the pooled hourly series as the analytic companion; H-AS1's literal statistic reported with its own verdict label. Part passes iff lb95 > 0 and p < 0.05; fails iff ub95 < 0.1 bp (the pre-stated size). Session arms cash / off with Holm.
- **REP-WS05-10-TF:** two arms must both pass: LIQGATE's frozen cells, and cells split by US session class (us_cash / extended / closed), because TradFi jumps and liquidations both cluster at the opens. With 27 cells per symbol-part the session arm uses the symbol-part-centred pseudo-count of LIQGATE's corrected later read (its registered +0.5 swamps small cells). Fails iff either arm has ub95 < 1.25.
- **MEC-TFOPEN-SLIP:** verdict on the pooled sample (both tiers, stock / ETF), with R > 1 required in both week-parity halves; gate >= 100 open-window events on >= 10 days. The 04:00 ET window is a Holm arm.
- **REP-LQPX-TF:** LIQCOST's rule and seeds unchanged, on the TradFi rows.

## 7. Disclosures

- **Seen before registering:** the reproductions and counts above, and LIQCOST's published per-symbol aggregate (section 3.2). No TradFi target statistic.
- **A recursion bug** in the first version of the STOPTAPE sample hook (the patched `symbols` called itself) crashed the first repro_slip job before it read any event; fixed and re-run.
