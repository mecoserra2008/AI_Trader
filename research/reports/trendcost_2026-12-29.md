# TRENDCOST: the trend sleeves' entry lag, and the form of a funding term (2026-12-29)

**Provenance**
- Programme TRENDCOST (IDEATION-11 programme 6, `research/ideation/2026-12-29k_candidates.md` sections 6.9 and 6.12; charter v3).
- Premise step D-TRENDCOST-P committed alone in **8f1004c** ([premise report](trendcost_premise_2026-12-29.md)).
- Block registered in **60381ed** before any statistic on a target. The draft `research/hypotheses_pending/TRENDCOST.yaml` was appended byte for byte to `research/hypotheses.yaml`.
- Ledger commit **767b86b**: OSA-ERFUND-FC under `not_forward` (the ledger's id detector flags the -FC suffix). No IP-1 later read was registered: both holdout powers were at least 0.5 (section 4).
- Ids: D-TRENDCOST-0 (descriptive), AUD-LATCOST (primary), OSA-ERFUND-FC (secondary).
- Code: `src/ai_trader/research/trendcost/` (common, data, premise, latcost, erfc, record; frozen at 8f1004c). Tests: `tests/test_trendcost.py` (11, offline, pass).
- Outputs: `data/research/trendcost/` (git-ignored, under 2 MB): premise.json, lat_table.parquet, res_lat.json, erfc_table.parquet, res_erfc.json, verdicts.json.
- 5 result rows (`tier3a: false`, `tier3a_eligible: false`) and 5 diary entries (premise test and mistake; result, decision, mistake).
- **Measurement only.** Nothing in the engine, the packet, trend_sleeves (net_r, walk, PRIOR_NET_R), the paper book, config/, crates/, desk loops, janrep or the lake was edited. Nothing was downloaded or deleted. No process was touched. Every job ran in the governor's light slot (`--mb 1000`, 1 thread).
- **Principle 1.** No LLM decision was evaluated (the session journal was read for timestamps only).
- Trial counts from origin's ledger at test time: TREND_OVERLAY 158, FORECAST 1,503, PROGRAM 13,766.

## Plain-language summary

1. **The live entry lag is not a material cost (AUD-LATCOST supports).**
   - Live trend intents are handed over about 13 minutes after the 4h close (COSTSESS), while the stream and PRIOR_NET_R enter at the close.
   - Entering 13 minutes late changes a trade's net R by **+0.0025 R** in-sample and **+0.0092 R** in the holdout (about 5 bp), both inside the 0.02 R materiality bound with TOST p 0.0005 and 0.010.
   - The holdout cost is positive and grows with the lag: about +0.007 R at 9 minutes, +0.008 at 24, +0.020 at 38 and +0.032 at 60. Prices kept drifting in the signal's direction after the close in July-December 2026.
2. **The paper book's late fill is the larger cost.** The paper engine fills a pegged entry at the next 1h open (60 minutes after the close). That costs +0.003 R in-sample but **+0.031 R in the holdout** (17 bp). It fails the 0.02 R equivalence test, without contradicting it at 5 %.
3. **Round 6's bound was four times too strict.** The ideation called 0.02 sigma_4h "about 0.02 R". With the stop 4 sigma_4h away, 1 R is about 4.19 sigma_4h, so that bound is 0.0048 R (about 3 bp). The premise restated the bound as 0.02 R (11.8 / 10.6 bp at the median trade) before registering. Round 6's bound, kept as an arm, fails (holdout +0.037 sigma_4h), as its power of 0.00 predicted.
4. **OSA-ERFUND-FC supports by its registered MAE rule, but that answer is weak for E[R].**
   - The per-trade forecast's mean absolute error is 36 % below the flat per-side term's in-sample and **10.5 %** below in the holdout (p 0.004), just above the 10 % bar.
   - However, a forecast of zero beats the flat term almost as much (34 % / 10 %). The forecast beats zero by only 3 % / 1 %.
   - MAE rewards forecasting the median, and funding R is skewed (median about 0.001 R, mean 0.042 / 0.0185 R). The forecast averages about 0 R. As an E[R] term, which needs the mean, it would erase the whole funding drag.
5. **A premise finding outside this programme.** DCHK5's D-KILL-1 "historical walk" checks no stop before 2025-11-27, because the stream's 1h stop path starts at WALK_START. Its kill-rule probabilities rest on a stop-less R distribution (mean 0.390 against 0.317 on er_trades).

## 1. Verdicts

| id | role | IS | HO | overall | key numbers | N |
|---|---|---|---|---|---|---|
| **AUD-LATCOST** | primary | **supports** | **supports** | **supports** | mean y_R: IS **+0.0025 R** [90 % -0.0005, +0.0053], TOST p 0.0005 (analytic 2e-23); HO **+0.0092 R** [+0.0023, +0.0167], TOST p 0.010 (analytic 0.007); contradiction p 1.0 / 0.99 | IS 3,879 entries / 1,208 days; HO 292 / 97 |
| **OSA-ERFUND-FC** | secondary | **supports** | **supports** | **supports** | MAE flat -> forecast: IS 0.108 -> 0.069 R, improvement **0.361** [0.260, 0.469], p(d > 0) 0.0005 (analytic 4e-18); HO 0.0376 -> 0.0336 R, **0.105** [0.032, 0.232], p 0.004 (analytic 0.019); p(ratio >= 0.10) 1.0 / 0.55 | IS 4,529 trades / 266 weeks; HO 344 / 23 |
| D-TRENDCOST-0 | descriptive | - | - | pass (placeholder inconclusive) | all 13 premise gates passed | - |

- AUD-LATCOST: y_R = side x (P_13 - entry) / (|entry - stop| + entry x 10.8 bp), with P_13 = entry x B(c + 13 min) / B(c) on Binance USDT-M 1m closes (the premise's proxy: Pearson 0.999 with Bybit at 60 minutes, 0.985 with Bybit flow_1m at 13 minutes). TOST of |mean| < 0.02 R; entry-day cluster bootstrap (2,000 draws; floor 1/2001) with the CR1 t(G - 1) companion. Bands are 5-95 %.
- OSA-ERFUND-FC: d = |F_R - flat| - |F_R - forecast|; ratio = mean d / MAE(flat); stationary bootstrap of entry weeks (mean block 4, 2,000 draws); Diebold-Mariano with entry-week CR1 SEs as the companion. Bands are 5-95 % of the ratio.

**AUD-LATCOST arms (reported, same rule, no verdict weight; mean in R unless marked).**

| arm | IS mean [90 %] | IS TOST p | HO mean [90 %] | HO TOST p |
|---|---|---|---|---|
| round 6's bound, 13 min, sigma_4h units (bound 0.02 sigma) | +0.0100 sigma [-0.002, +0.022] | 0.083 | +0.0374 sigma [+0.009, +0.069] | 0.84 |
| 9 min (as_of) | +0.0033 [+0.0008, +0.0060] | 0.0005 | +0.0068 [+0.0002, +0.0139] | 0.0025 |
| 24 min (decided_at p90) | +0.0020 | 0.0005 | +0.0078 [-0.003, +0.019] | 0.032 |
| 38 min (round 6) | +0.0015 | 0.0005 | +0.0199 [+0.006, +0.034] | 0.50 |
| 60 min (Binance) | +0.0034 | 0.0005 | +0.0321 [+0.010, +0.056] | 0.81 |
| 90 min (round 6) | +0.0067 | 0.005 | +0.0172 [-0.007, +0.041] | 0.42 |
| **paper fill** (Bybit open at c + 1 h vs the entry) | +0.0029 [-0.0015, +0.0077] (1.3 bp) | 0.0005 | **+0.0305** [+0.010, +0.053] (17.3 bp) | 0.78 (contradiction p 0.22) |
| paper fill, sigma_4h units | +0.011 sigma | 0.22 | +0.121 sigma [+0.035, +0.202] | 0.97 (contradiction p 0.031) |
| spec A / spec B | +0.0029 / +0.0022 | 0.0005 / 0.0005 | +0.0181 / +0.0017 | 0.40 / 0.0005 |
| long / short | +0.0046 / +0.0007 | 0.0005 / 0.0005 | +0.0107 / +0.0079 | 0.091 / 0.030 |
| tier liquid / mid / illiquid | -0.0012 / +0.0040 / +0.0046 | all 0.0005 | +0.011 / +0.010 / +0.005 | 0.14 / 0.069 / 0.039 |
| recorded decided_at (HO entries on a recorded AI slot) | - | - | +0.0093 (n 11) | 0.23 |
| signal exits at + 13 min (Binance) | +0.0044 [+0.0002, +0.0087] | 0.0005 | +0.0005 | 0.001 |
| signal exits at the Bybit open + 1 h | +0.0018 | 0.0005 | -0.0056 [-0.028, +0.021] | 0.15 |

- IS by entry year (mean y_R): 2021 +0.0024 (257), 2022 +0.0059 (761), 2023 +0.0089 (643), 2024 +0.0014 (859), 2025 -0.0050 (846), 2026 H1 +0.0039 (513).
- The registered primary stands on the median hand-over; the holdout's positive drift means the cost scales with the lag. The paper-fill arm in sigma units meets the contradiction condition (p 0.031) but carries no verdict weight.

**OSA-ERFUND-FC detail (reported arms; no verdict weight).**

| arm | IS ratio [90 %] | IS p | HO ratio [90 %] | HO p |
|---|---|---|---|---|
| **zero forecast vs flat** | **+0.339** [0.237, 0.461] | 0.0005 | **+0.097** [0.011, 0.251] | 0.029 |
| **forecast vs zero** | **+0.032** [0.016, 0.050] (contradicts a 10 % bar) | 0.001 | **+0.009** [-0.097, 0.089] (contradicts) | 0.43 |
| Huber loss (delta 0.05 R) | +0.382 | 0.0005 | +0.030 [-0.060, 0.188] | 0.31 |
| fixed 0.01 % / 8 h leg vs flat | +0.317 | 0.0005 | **-0.191** [-0.304, -0.096] (contradicts) | 1.0 |
| long side only | +0.418 | 0.0005 | +0.029 [-0.097, 0.189] | 0.33 |
| spec A / spec B | +0.312 / +0.400 | 0.0005 / 0.0005 | +0.003 / +0.197 | 0.50 / 0.0005 |

- Means (IS / HO): realised F_R 0.0420 / 0.0185 R; forecast 0.00005 / -0.0004 R; flat 0.068 / 0.014 R. Correlation with F_R: forecast 0.20 / 0.33; flat 0.27 / 0.19.
- The forecast is mean-zero because longs and shorts see the same trailing rates over the same median hold (about 10 settlements), so their forecasts cancel. The realised drag comes from long-held long winners whose notional grows (V1CCOST). The flat per-side mean tracks that mean; the forecast does not.
- In the holdout the forecast ranks trades better than the flat term (correlation 0.33 vs 0.19), but its level is wrong for an expectation.

## 2. Multiple testing

| id | decisive p (bootstrap) | Holm (secondaries) | Holm (both ids) | analytic p | analytic Holm (both) | Sidak family | Sidak PROGRAM (13,766) |
|---|---|---|---|---|---|---|---|
| AUD-LATCOST | 0.0100 (HO TOST) | primary (raw) | 0.0100 | 0.0073 | 0.0146 | TREND_OVERLAY (158): 0.80 (analytic 0.69) | 1.0 |
| OSA-ERFUND-FC | 0.0040 (HO) | 0.0040 | 0.0080 | 0.0189 | 0.0189 | FORECAST (1,503): 0.998 (analytic 1.0) | 1.0 |

- Both ids pass their registered rules after Holm over the block. Neither survives the family or program-wide Sidak; as near-mechanical audits they were never discovery claims.
- AUD-LATCOST is an equivalence claim. Its decisive p is the holdout TOST (97 day clusters); the in-sample cell sits at the bootstrap floor.
- `tier3a` is false on every row (no trading claim).

## 3. What this decides (nothing applied)

| finding | proposed change | who decides |
|---|---|---|
| AUD-LATCOST supports: the 13-minute hand-over costs under 0.02 R (HO +0.009 R) | Keep the :09 / :39 cycle and the hand-over timing; no re-timing is licensed. The holdout cost grows with the lag, so hand-overs later than about 25 minutes (38-60 min: +0.02 to +0.03 R in HO) should not become routine | desk / user |
| The paper fill at the next 1h open costs +0.031 R per entry in HO (17 bp), +0.003 R IS | Paper trend R understates the live sleeve's R in this regime. Filling pegged paper entries at the hand-over instead of the next 1h open (PKTAUD's staleness point) would be a new paper-engine version (crates/at-exec, pinned reads) | **user** |
| OSA-ERFUND-FC supports by MAE, but the forecast's mean is about 0 against a realised 0.042 / 0.0185 R | If funding enters net_r / E[R] (V1CCOST's open decision), use the flat per-side mean (unbiased for the expectation). A per-trade forecast would first need a mean-loss test (bias / MSE), which is a new, post hoc id (cap 0.03) and is not registered here | **user** (with the V1CCOST funding decision) |
| The fixed 0.01 % / 8 h leg loses to the flat term in HO (-19 %) | Confirms D-FUND-BASE: a constant baseline term is not a good flat comparator | none |
| D-KILL-1 (DCHK5) walks without stops before 2025-11-27 | Re-run D-KILL-1's kill-rule probabilities on er_trades before using them (mean 0.317 / 0.283 R, with stops) | desk |
| No later read registered | AUD-LATCOST-L was conditional on holdout power below 0.5; at the 0.02 R bound the power was 0.99 | none |

Engine, E[R] and PRIOR_NET_R changes are the user's. Nothing above was applied.

## 4. Power, segments and IP-1

- Placebo pilots of the same estimators (premise): AUD-LATCOST SE 0.0018 / 0.0047 R (realised CR1 SE 0.0017 / 0.0043 R), TOST power at a true 0 of 1.00 / 0.99. OSA-ERFUND-FC ratio SE 0.048 / 0.070 (realised bootstrap SDs in res_erfc.json), power at a true 15 % improvement 0.85 / 0.70.
- Both holdout powers are at least 0.5, so IP-1 required no later read. At round 6's literal bound AUD-LATCOST's holdout power was 0.00; that bound is an arm only.
- Segments: AUD-LATCOST llm_in_sample 2021-07-01 .. 2026-06-30 (IDEATION-11 6.9; the 129 earlier trades are outside the test) and clean_holdout from 2026-07-01 (Binance store to 2026-12-28). OSA-ERFUND-FC llm_in_sample entries before 2026-07-01, clean_holdout from then.

## 5. Deviations, mistakes and what was seen

- **Bound restated before registration (disclosed in the block).** AUD-LATCOST's bound is 0.02 R, not round 6's 0.02 sigma_4h, because the ideation's conversion ("about 0.02 R") was wrong by a factor of 4.19. This choice was made after the placebo powers at both bounds were seen; round 6's bound is reported as an arm.
- **Primary lag from the real hand-over.** The ideation's "38-90 minutes" came from D-PKT-2's session counts per slot hour (COSTSESS's correction). The primary is the median decided_at, 13 minutes; 38 and 90 minutes are arms.
- **A named proxy.** No sub-hour Bybit price exists for 2021-2026, so the 13-minute move is Binance's (20 of 23 coins; TRX, ATOM and ETC are outside the primary). The proxy rule was fixed in code before its checks ran, and passed.
- **OSA-ERFUND-FC's loss (mistake, also in the diary).** IDEATION-11 specified MAE for a term meant for an expectation, and I registered it unchanged. MAE rewards median forecasts; the zero arm shows that most of the gain is that effect. The registered verdict stands. The lesson for future registrations: judge an E[R] term by a mean loss, with MAE as an arm.
- **Premise mistakes (in the premise report and the diary).** My first D-KILL-1 gate rebuilt D-KILL-1 from er_trades rather than with its own code: the count matched but the mean did not. The rebuild with its own code is exact, and the difference became the D-KILL-1 finding.
- **Files.** `later.py` was drafted before the premise showed that no later read was needed. It was never committed and was moved to the agent's scratch area. `record.py` was committed with the premise.
- **Local main.** Each commit moved local main by compare-and-swap only after its push.

## 6. Caveats

- **The trade sample is the unconstrained research stream** (every signal on 23 coins, no slots, no weekend block), not the paper book's one-at-a-time position.
- **The holdout is one regime.** July-December 2026 showed post-close continuation (the cost grows with the lag); in-sample it is flat (2025 is negative). AUD-LATCOST's holdout passes at the median lag; a slower hand-over would not be free in this regime.
- **Proxy.** The lag move is measured on Binance. Its 13-minute agreement with Bybit flow_1m (Pearson 0.985, median |diff| 1.5 bp) is checked on November-December only.
- **Spec A and spec B overlap** (same coin, same close, same direction). Day clusters (AUD-LATCOST) and week blocks (OSA-ERFUND-FC) carry that dependence.
- **OSA-ERFUND-FC's holdout pass is at the margin** (ratio 0.105 against 0.10; 23 weeks).
