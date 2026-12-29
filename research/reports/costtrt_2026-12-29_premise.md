# COSTTRT premise step D-COSTTRT-P (2026-12-29)

Charter v3 PS-1. Counts and mechanics only, committed before the COSTTRT registration. No per-unit cost, rank or correlation was computed. Code: `src/ai_trader/research/costtrt/` (`common`, `build`, `premise`). Outputs: `scratchpad/costtrt/out/premise_*.json`, `build.json`.

## Source

- COSTAUD's per-decision files in `data/research/costaud/meas/full/{taker,peg,peg4h,stop,stop_mid}`, read only.
- `costtrt.build` writes compact tables to `data/research/costtrt/`. No flow_3s, no lake read.
- H-TRT-PEGWIN alone will re-simulate on COSTAUD's 3 s cache (`data/research/costaud/c3`). It runs after the registration.

| table | rows | content |
|---|---|---|
| taker | 184,987 | crypto taker decisions with a tier (unit = symbol and tier) |
| tf | 122,347 | TradFi taker decisions, all sessions |
| peg | 183,872 | 15-min grid peg decisions, both sides costed, tiered crypto |
| peg4h | 31,690 | 4 h-close peg decisions, both sides costed |
| stop / stop_mid | 613,855 / 603,721 | stop triggers of tiered crypto decisions |

## (a) Comparators, from live config and code (unchanged since COSTAUD)

| number | where | value |
|---|---|---|
| crypto market-leg slippage | config/fees.yaml:18 | 2.0 bp |
| TradFi slippage | config/fees.yaml:22 | 2.0 bp ("not yet measured") |
| per-symbol overrides | config/fees.yaml:25; crates/at-risk/src/fees.rs (an override beats the class) | none (`symbols: {}`) |
| peg slip in E[R] | config/risk.yaml:28 (paper), :100 (live) | 1.3 bp |
| peg window | config/risk.yaml:29, :98; agent/trend_sleeves.py:73 | 15 min |
| stop budget by tier | config/risk.yaml:81-83 | 10 / 25 / 60 bp |

All seven checks pass. COSTAUD's constants in `costaud/common.py` still equal the live values.

## (b) Proxies

No new proxy. Two are inherited from COSTAUD and disclosed:
- the tier rank proxy (97.7 % agreement with the venue rule);
- the 3 s stop-fill method, which overstates stop slip about 2.8 times. Ranks are what COSTTRT tests, so a common scale factor does not matter. A coin-specific bias would.

## (c) Counts (eligible units: the threshold reached in both Part A = November and Part B = December 1-28)

| trait | unit | threshold per part | Part A units | Part B units | eligible | by tier (liquid / mid / illiquid) | days A / B |
|---|---|---|---|---|---|---|---|
| TAKSLIP | symbol-tier | 200 decisions | 63 | 143 | **60** | 6 / 19 / 35 | 9 / 24 |
| PEGCOST | symbol-tier | 200 decisions | 62 | 143 | **59** | 6 / 19 / 34 | 9 / 24 |
| PEGCOST (4 h closes) | coin | 50 decisions | 67 | 200 | 66 | no tier | 22 / 26 |
| TFSLIP | TradFi symbol | 200 decisions | 37 | 37 | **37** | no tier | 23 / 28 |
| TFSLIP session arm | TradFi symbol | 30 per session, Part B | | | 36 | | |
| STOPSLIP | symbol-tier | 100 triggers | 92 | 196 | **82** | 6 / 27 / 49 | 12 / 24 |
| PEGWIN (proxy count) | coin | 50 decisions | 64 | 142 | about 62 | | 9 / 24 |

- Part A is thin: 9 tiered days, because a tier needs the previous day at least 50 % covered.
- The B1 / B2 sensitivity (Dec 1-14 vs Dec 15-28, half the threshold in each) has 97 units (TAKSLIP, PEGCOST), 36 (TFSLIP) and 123 (STOPSLIP).

## (d) Metric sanity on synthetic extremes

All 12 checks pass:
- a constant input gives a NaN rank correlation, never a pass;
- ties give a finite value;
- an empty bootstrap gives no p;
- the rule takes the larger of the two bootstrap p values;
- a zero MAE denominator or an empty sample never passes the forecast arm;
- a weighted quantile with zero weights is NaN, and with unit weights it equals numpy's inverted-CDF quantile.

## (e) Power from the counts

Power is the probability that rho_hat >= 0.5 and the 10th percentile is above 0.3. It uses Fisher z with the Bonett-Wright SE.

| trait | n | true rho 0.6 | 0.65 | 0.7 | 0.8 |
|---|---|---|---|---|---|
| TAKSLIP | 60 | 0.84 | 0.94 | 0.98 | 1.00 |
| PEGCOST | 59 | 0.84 | 0.94 | 0.98 | 1.00 |
| TFSLIP | 37 | 0.78 | 0.88 | 0.95 | 1.00 |
| STOPSLIP | 82 | 0.88 | 0.97 | 0.99 | 1.00 |

- Every trait has power above 0.5 at a true rho of 0.6. IDEATION-5 specifies no later read for COSTTRT. So IP-1 asks for none, and none is registered.
- Caveat: a noisy per-unit statistic attenuates the measured correlation. Stop-slip p95s and the thin Part A are the main cases. That is not modelled.
- H-TRT-PEGWIN has no outcome-free pilot of its paired difference, so PS-1(e) is not met there. The SE (0.08 bp) is IDEATION-5's guess. Disclosed.

## Seen before registering

- The COSTAUD report and its stats_results.json: tier means, the per-symbol top list, the H-TRT-PEG fill-rate persistence (0.845) and the TradFi per-symbol groups.
- MICRO's H-L2-MKH (per-coin markout persistence 0.77). COSTTRT does not re-test markouts.
- The counts above.
- The D-COSTTRT-0 core reproductions, run once as a code check. They return only COSTAUD's published numbers: taker tiers 0.36 / 1.46 / 2.91 bp, peg 1.75 / 3.32 / 4.17 bp, TRT-PEG 0.845, all exact.
