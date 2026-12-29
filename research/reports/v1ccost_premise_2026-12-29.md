# V1CCOST premise step D-V1CCOST-P (2026-12-29)

**What this is.** The charter v3 premise step (PS-1) for programme V1CCOST (IDEATION-10, `research/ideation/2026-12-29j_candidates.md`, programme 3: AUD-ER-FUND and TRT-TRENDFUND), run and committed **before** the registration commit. The exact check **D-ER-FUNDSIGN** (section 7.2) is folded in here as a premise item. It is not registered as its own id.

Counts and mechanics only. No funding amount was computed on the 4,941 test trades, and no trend-side funding statistic was computed on the broad panel. Everything below was seen before registering.

- Code: `src/ai_trader/research/v1ccost/` (`common`, `fund`, `premise`, `erfund`, `trendfund`), frozen at this commit for the comparators, windows, statistics and unit lists.
- Output: `data/research/v1ccost/premise.json` (git-ignored). `all_pass` is true, and it gates every later run (RB-1).
- Runs: governor light slot, `--mb 800`, 1 thread, 692 s. Nothing was downloaded, deleted or written outside `data/research/v1ccost/`. Nothing live was touched.
- Principle 1: V1CCOST measures a cost that the deterministic R numbers leave out. It never scores an LLM decision.

## (a) Comparators, reproduced from live code

| item | result |
|---|---|
| config/risk.yaml costs | maker 2.0, peg slip 1.3, taker 5.5, slippage 2.0 bp, equal to `trend_sleeves._costs()`; net_r's round trip c_rt = **10.8 bp** (its denominator is \|entry - stop\| + entry x c_rt, checked) |
| PRIOR_NET_R vs the live minimum | 0.10 (trend_sleeves.py:78) and live_small.min_net_expected_r 0.10 (risk.yaml:70, inclusive) |
| `trend_sleeves.net_r` vs PKTAUD's frozen `r_engine` | equal on 3 named trades: the first BTC trade (A, 2020-04-24 .. 05-22, signal, +3.437 R), the first holdout stop exit (HYPE, B, 2026-07-01 .. 07-03, -1.001 R) and the last signal exit (BNB, A, 2026-10-30 .. 12-27, +5.376 R). Max difference over all 4,941 trades: 0 |
| the live walk on 3 symbols | `trend_sleeves.walk` re-run at 2026-12-29 12:00 UTC reproduces the er_trades rows of BTCUSDT (269), LINKUSDT (276) and HYPEUSDT (81): same sleeve, side, entry and exit times and exit type; prices identical |

**Where the R numbers and the E[R] prior come from. None of them carries funding.**

- **Stream R** (H-WS16-15 / -16 / -17, H-CH3D-1): `trend_sleeves.stream` books `net_r` (trend_sleeves.py:483). `net_r` (:304) has fees and the peg slip only. Neither function mentions funding.
- **Paper R** (H-AI1 / H-AI2, the scorecards): `crates/at-exec/src` has 0 mentions of funding (DCHK-5 D-PB-1, re-counted).
- **E[R] prior**: session.py:253 sends `expected_r = PRIOR_NET_R` as the candidate's net_er_r. The engine compares it with 0.10.
  - PRIOR_NET_R came from WS16's stream numbers (ws16 report point 5: in-sample +0.33, holdout +0.10, shrunk to "0 to +0.2, central +0.1").
  - Those numbers were computed before D7b added funding to `stress.r_net` (stress.py:188). Under D7b the same zoo_ew stream read **+0.28 R** (d7f report, R-PX-3), about 0.04-0.05 R lower.
  - So the research harness has carried funding since 2026-11-27. The live constant and the live stream function never picked it up.

## (b) D-ER-FUNDSIGN: the funding sign convention

| check | result |
|---|---|
| ingestion | at-bybit market.rs:265 stores Bybit's `/v5/market/funding/history` `fundingRate` unchanged as lake `funding.rate` |
| documented convention | Bybit: a positive rate is paid by longs to shorts |
| rate vs premium (all 18 lake symbols with index 1h bars: BTC and ETH since 2020-21, PAXG, XAUT, and 14 TradFi perps) | rate against the mean ln(last / index) over the settlement's own interval: **pooled Spearman +0.42** on 34,247 settlements (p ~ 0); positive on **18 / 18** symbols (BTC +0.80, ETH +0.79). Where \|premium\| >= 10 bp (outside Bybit's clamp band), rate minus the 8h interest leg has the premium's sign in **88 %** of 1,781 settlements (per symbol, with the interest leg scaled to the interval: 69-100 %). A perp above its index carries a positive rate, which pushes longs to pay. So a positive rate is paid by longs |
| trend_sleeves side | `walk()` gives side +1 to a long (s > 0); P&L = side x (exit - entry). Funding paid = side x rate x P_s: a long pays a positive rate and a short receives it (unit-tested) |
| **H-WS10-4 rebuilt** | 0.0372675 R on its own 2,170 closed zoo_ensemble trades (WS10's convention: settlements in (entry, exit], priced at the entry, denominator `stress.base_budget`), equal to reprice.json to 2e-16 |

**One finding about the comparator's own convention (seen, disclosed).**

On the same 2,170 WS10 trades, this programme's two conventions move the mean from 0.037 to **0.055 R**:
- The stop-window rule alone changes nothing (0.0372).
- Pricing each settlement at the mark / last price instead of the entry does all of it (0.0549).
- 67 % of the difference comes from the top 1 % of trades: long-held winners whose position value grew (BTC 2020-21-type trends). The median trade is unchanged (0.0026 vs 0.0024).
- A fixed-quantity position pays funding on qty x mark, so pricing at settlement is the correct economics. The ideation specifies it.
- The entry-priced number is registered as a reported arm.
- This affects what the comparator "0.037 R" means. It does not change the test sample. The AUD-ER-FUND prior stays at the ideation's 0.25.

## (c) Mechanics and counts

**AUD-ER-FUND** (PKTAUD's frozen er_trades.parquet; closed trades only):

| | spec A (zoo_ew) | spec B (tsmom_30d) | pooled |
|---|---|---|---|
| llm_in_sample (entry < 2026-07-01) | 2,039 | 2,558 | 4,597 (longs 2,200, shorts 2,397) |
| clean_holdout | 157 | 187 | 344 (longs 174, shorts 170) |

- 23 coins, entries 2020-04-24 .. exits 2026-12-28. Calendar entry weeks: 323 IS / 27 HO (294 / 23 with trades). Median hold 99 h.
- Exits: 2,513 signal, 2,428 stop. Entry years 2020 36, 2021 383, 2022 884, 2023 756, 2024 977, 2025 990, 2026 915.
- **Funding table**: 136,615 lake settlements on the 23 coins. Each coin's first settlement precedes its first trade. No gap above 8 h. Intervals: 8 h (131,834), 4 h (4,278), 2 h (480). Settlement hours are 00/08/16 UTC, plus 04/12/20 and the even hours for 4 h and 2 h coins (ENA's 4 h regime).
- **Windows.**
  - 12 settlements per trade (median; p10 2, p90 102). 84 trades have none.
  - 168,957 settlements in all: 5,790 at 4 h or 2 h intervals, priced at mark 3,191, last 165,766, fallback 0, entry 0.
- **Timing rules counted.**
  - 2,549 entries sit on a settlement instant (the 00/08/16 4h closes). The position opens after the close, so that settlement is not paid.
  - 394 stop exits have a settlement at the recorded exit_ms. walk() stamps a stop exit with the end of the 1h bar in which it triggered. The position was closed before that settlement, so the window ends at exit_ms - 1 h, and a settlement at the bar's open is paid.
  - Signal exits pay the settlement at their 4h close (the taker exit follows it).
- Near-zero denominator: the smallest (\|entry - stop\| / entry + c_rt) is 0.0100. No floor is needed.

**TRT-TRENDFUND** (allperp broad panel, as of 2026-12-29 11:19 UTC):
- 1,127 symbols, of which 786 are crypto types ('' 581, innovation 205); TradFi types (stock 259, ETF 70, commodity 8, forex 4) are excluded. 777 have both funding and 1d klines. 0 duplicate timestamps.
- Halves: IS 2024-12-01 .. 2025-09-14 (288 days) and 2025-09-15 .. 2026-06-30 (289); HO 2026-07-01 .. 09-30 (92) and 10-01 .. 12-28 (89). The first eligible day is 2025-01-01 (31 days of closes are needed).
- A coin enters a segment if both halves have eligible days >= 50 % of the half: **IS 384 coins** (82 since delisted), **HO 496** (18 delisted). All 23 universe-L coins are in both. Median eligible days per half: 257 (IS) and 89 (HO).

## (d) Metric sanity (synthetic extremes)

All pass:
- zero settlements give 0;
- a stop at the entry gives a finite F_R = rate / c_rt;
- a constant sample puts the bootstrap p at its floor 1/2001 and passes;
- an empty sample does not crash;
- a tiny positive constant contradicts the 0.02 margin;
- the partial Spearman returns about 1 for near-identical d with a floored permutation p, about 0 for independent d, None for n < 6;
- a pure-scale d (d proportional to m) is removed by the control.

## (e) Pilots (PS-1e)

- **AUD-ER-FUND**, from H-WS10-4's own trades (a seen comparator on 23 of the same coins; means not computed per segment) under this programme's conventions:

  | segment | trades | per-trade sd | week SE | design effect | projected SE on the test counts | power at 0.037 R / 0.03 / 0.025 |
  |---|---|---|---|---|---|---|
  | IS | 2,039 | 0.38 R | 0.016 | 3.6 | **0.011 R** (4,597 trades) | 0.95 / 0.82 / 0.68 |
  | HO | 131 | 0.07 R | 0.009 | 2.0 | **0.005 R** (344 trades) | >0.99 / 0.97 / 0.82 |

  - The pooled test sample holds spec A and spec B, which often hold the same coin in the same direction. That overlap can double the HO SE; power at 0.037 R is still about 0.89.
  - The gold pilot (PKTAUD's 199 PAXG / XAUT / XAU / XAG trades, never in the test) gives week SEs of 0.033 / 0.069 R on 129 / 70 trades.
- **TRT-TRENDFUND**: Fisher SE 0.051 (IS, 384 coins) / 0.045 (HO, 496). Power of the registered rule (p < 0.05 and rho >= 0.2) is 0.98 / 0.99 at rho 0.3 and 0.85 / 0.88 at rho 0.25. Short halves attenuate the true half-to-half correlation, so the ideation's judged HO power of 0.6 is kept as the honest figure.

**Consequence for the registration.**
- **No IP-1 later read.** Both holdout powers are above 0.5 at the effects the in-sample segment could plausibly show.
- AUD-ER-FUND is registered as the ideation states it. Spec A and spec B are pooled; each spec, each side, the entry-priced convention, the median and a 1 %-trimmed mean are reported arms.
- TRT-TRENDFUND's halves, crypto filter and 50 % eligibility are fixed here.
