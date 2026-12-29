# COSTREP premise step D-COSTREP-P (2026-12-29)

**What this is.** The charter v3 premise step (PS-1) for programme COSTREP, flow_3s-dependent part (IDEATION-6, `research/ideation/2026-12-29f_candidates.md` section 6.2: MEC-C1M, REP-PEG-TF, REP-COST-SPOT). It is committed before the registration. Counts and mechanics only. No minute-proxy value, no TradFi or spot peg cost, no spot slip and no agreement statistic on the test window was computed.

- Code: `src/ai_trader/research/costrep/premise.py` (`comparators`, `repro`, `counts`, `sanity`, `pilot`, `power`). Outputs: `scratchpad/costrep/out/premise_*.json`.
- Runs went through the governor (light slot, `--mb 900`). Nothing was written to `data/lake` or `config/`. Nothing was downloaded, pruned or deleted.

## (a) Live comparators

| number | value | file:line |
|---|---|---|
| crypto market-leg slippage | 2.0 bp | config/fees.yaml:18 |
| TradFi slippage | 2.0 bp ("not yet measured") | config/fees.yaml:22 |
| per-symbol overrides | none (`symbols: {}`) | config/fees.yaml:25 |
| default class | crypto (maker 2.0, taker 5.5) | config/fees.yaml:12 |
| spot class | **none** | config/fees.yaml (no `spot` key) |
| peg slip in the cost model | 1.3 bp, one value for every class | config/risk.yaml:28 (paper_entry), :100 (live_small.entry) |
| peg window | 15 min | config/risk.yaml:29, :98 |
| entry cost = maker + peg slip | | crates/at-risk/src/live.rs:12 |
| exit cost = taker + slippage | | crates/at-risk/src/fees.rs:29 |
| COSTAUD's frozen constants | slip 2.0, peg 1.3, window 300 candles, taker 5.5 / 2.75, maker 2.0 / 0.0 | costaud/common.py (unchanged) |

All checks pass (`premise_comparators.json`).

## (a') Published numbers this block reuses (META2 rule 5)

| item | published | reproduced from `data/research/costaud/meas/full` | check |
|---|---|---|---|
| COSTAUD taker tier means | 0.36 / 1.46 / 2.91 bp | 0.3607 / 1.4592 / 2.9063 (N 16,348 / 47,042 / 121,445) | exact against `stats_results.json` |
| COSTAUD peg tier means | 1.75 / 3.32 / 4.17 bp | 1.7547 / 3.3184 / 4.1680 (N 32,495 / 93,612 / 241,650) | exact |
| COSTTRT H-TRT-TAKSLIP rho | 0.967 (60 units) | 0.9673 on 60 units | pass |
| COSTAUD per-symbol top 5 | AKE 11.4, MOVR 9.8, VELO 9.3, BERA 7.9, MON 7.0 | 11.45, 9.85, 9.28, 7.89, 6.99 | pass |
| per-day tier means on 3 dates (11-25, 12-10, 12-24) | | meas files equal COSTTRT's independent `taker.parquet` | pass |

## (b) Proxies, and what a failed check decides

- **MEC-C1M is the proxy check itself.** flow_1m (minute spread, depth, trade high / low, close mid) stands in for COSTAUD's 3 s truth.
  - If its taker and peg arms pass, the monthly per-coin cost refresh and later cost audits can run on flow_1m.
  - If either fails, those need 3 s data. The desk would then need a daily extraction of flow_3s into a c3-format cache outside the lake before pruning (about 2027-02-10). That is the desk's and the user's call. It is registered as the decision, not done here.
  - The stop arm decides only whether stop-slip work can move to minutes.
- **REP-TFPEG and REP-COST-SPOT use COSTAUD's definitions on the 3 s data.** They need no proxy.
- **Spot tick.** The lake's instruments table has no spot rows (47,380 rows, all linear). The peg's touch rule needs a tick. The registered rule takes each spot pair's tick from its trade prices on its first collected day: the smallest positive gap between distinct prices, snapped to a power of ten. Prices only, not costs.

## (c) Counts and mechanics

**flow_1m (lake, linear).**
- 51 day partitions, 2026-11-07..12-28.
- Every day has exactly the same symbols as COSTAUD's c3 cache: 104 a day in November, 238-239 in December.
- `event_ts` is the minute start: every row is minute-aligned, and known_ts ≥ event_ts + 60 s.
- So the decision at time t (a 15-minute mark) maps to the minute starting at t. COSTAUD's fill candle (the 3 s candle after the decision) lies inside that minute. The minute ending at t has the decision candle as its last candle, so its close mid is COSTAUD's decision mid whenever that candle is present.

**MEC-C1M eligible units** (truth side, ≥ 200 finite decisions or ≥ 100 finite triggers per part; crypto symbol-tiers with a tier, plus TradFi symbols):

| arm | Part A (Nov) | Part B (Dec) |
|---|---|---|
| taker | 100 | 180 |
| peg (both sides costed) | 99 | 180 |
| stop (3 s triggers) | 129 | 233 |

The proxy side's counts are known only after the proxies are computed. Units then need ≥ 100 minute triggers too.

**TradFi pegs are already in COSTAUD's frozen output.**
- COSTAUD's `measure.run_symbol` ran `peg_rows` for every TradFi decision on the 15-minute grid: USD 100, fee gap 2.75 bp (TradFi taker 2.75, maker 0).
- That gives 37 symbols, 37,342 decisions in Part A (23 days) and 82,174 in Part B (28 days). Every symbol has ≥ 200 decisions in each part.
- No published statistic used these rows: `costaud.stats.slipt_p` and `costtrt.build` filter `cls == "crypto"`. The ideation's line "COSTAUD's TradFi pass measured taker slip only" is right about what was reported, not about what was computed.
- So **REP-TFPEG reads no flow_3s.** It uses the frozen files (D-COSTREP-0 re-derives 3 TradFi symbols' rows from c3 and checks them for equality).
- COSTAUD found CORZUSDT and MARAUSDT untradeable at 2 bp on taker slip. They are excluded from the primary before any TradFi peg value exists. The 37-symbol mean is a recorded arm.

**Spot (lake flow_3s, category=spot).**
- 52 partitions, 2026-11-07..12-29.
- The same 20 pairs every day: BTC and ETH at depth 1000; SOL, XRP, HYPE, NEAR, PEPE, ENA, DOGE, SUI, TRUMP, WLD, UNI, LINK, BNB, AAVE, LIT, XAUT, BEAM and PUMP at depth 200.
- 143 k-488 k rows a day. No `.tmp` files in the spot tree.
- **Must be read before pruning.** It is read once here, at AS_OF 2026-12-29 09:00 UTC, by day partition into `data/research/costrep/s3/` (COSTAUD's c3 format). The test window is days < 2026-12-29.

**Other mechanics.**
- **Fees.** `fees.yaml` has no spot class, so the engine would cost a spot order at `default_class: crypto`. The spot peg chase therefore adds the crypto fee gap of 3.5 bp. A fee-free chase is a recorded arm.
- **Id renamed.** `ledger.detect_forward_candidates` flags any id ending in "F" (`_ID_PATTERN`), so REP-PEG-TF is registered as **H-REP-TFPEG**.
- **Grid.** IDEATION-6 wrote "pegged entries at 4h closes" for REP-PEG-TF. The survivor it replicates (H-AUD-SLIPT-P) was tested on the 15-minute grid. The primary therefore uses the 15-minute grid; 4 h closes are a recorded arm.
- **Stop arm statistic.** IDEATION-6 named "stop-slip p99". At 100 triggers a per-unit p99 is close to the maximum. The unit statistic is therefore the p95 (COSTTRT's stop unit statistic), and the tier-level p99 is a recorded arm.

## (d) Metric sanity (synthetic extremes)

All pass (`premise_sanity.json`):
- **Relative error floor.** The stop arm's relative error has a 5 bp floor on its denominator. A truth of 0 gives 0.6 for a 3 bp proxy, not infinity.
- **Degenerate inputs.** A constant proxy (degenerate ranks) gives no pass and no crash. An empty sample returns no statistic.
- **Bias.** An identical proxy passes. A proxy with a 1 bp bias and perfect ranks fails the MAE bar and fires the fail flag.
- **Analytic companions.** The Fisher z p is finite at rho = 1 (clipped). The t p handles a zero SD.
- **Tick rule.** The spot tick rule returns 0.01 on {100.01, 100.02, 100.05}, and NaN on a single price.

## (e) Power, from a pilot outside the test window

- **Taker pilot.** COSTAUD's partial pilot day (2026-12-29 00:00-06:00 UTC, outside every test window): 231 symbols with 24 decisions each, the 3 s truth against a minute rollup of the same candles.
  - The SD of the per-unit absolute error is 0.44 bp. So SE(MAE) is about 0.057 bp at 60 units and 0.036 at 150.
  - This is an upper reading: test units have ≥ 200 decisions.
  - Only the SD was computed and saved. No pilot mean or rank statistic was printed.
- **MEC-C1M taker and peg arms** (100 / 180 and 99 / 180 units):
  - power about 0.98 at a true rho of 0.93, and 0.9997 at 0.95, against the 0.85 bootstrap bar (Bonett-Wright SE);
  - about 1.0 for a true MAE of 0.25 bp against 0.5 bp.
- **REP-TFPEG.** The two-way SE is guessed at 0.3-0.5 bp (COSTAUD's crypto 0.16-0.37 used more symbols), so the MDE is about 0.75-1.25 bp above 1.3.
- **REP-COST-SPOT, 20 coins.** Power is 0.94 at a true rho of 0.8, and 0.57 at 0.6.
- Every power is ≥ 0.5, so no later read is needed (IP-1).

## Seen before registering

- IDEATION-6's COSTREP text and META3.
- The COSTAUD and COSTTRT reports, their `stats_results.json`, and the reproductions above (published numbers only).
- The counts above.
- The taker pilot's error SD.
- MICRO's report (read earlier today).
- Not seen:
  - no proxy value on the test window;
  - no TradFi peg cost;
  - no spot slip, peg cost or rank.
