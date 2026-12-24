# Book v1: the paper strategy book (spec, frozen 2026-12-24)

Status: **paper only.** No orders, no venue writes, no harness, risk-engine or config change exists for this book. Live trading of it needs the steps in section 10 and the user's approval.

Sources: program [research/programs/2026-12-24_robust_book_and_options_plan.md](../research/programs/2026-12-24_robust_book_and_options_plan.md) sections 1-2, [BOOKX](../research/reports/bookx_2026-12-22.md), [TRENDSR](../research/reports/trendsr_2026-12-22.md), [WS16](../research/reports/ws16_2026-11-27.md), [TRB](../research/reports/trb_2026-12-20.md), [XTA](../research/reports/xta_2026-12-21.md). Report: [research/reports/bookv1_2026-12-24.md](../research/reports/bookv1_2026-12-24.md).

## 0. Two registered books, one operative

| book | registration | what it is | status |
|---|---|---|---|
| **v1** | H-BOOKV1-F, commit `fa78461`, before any statistic | the construction below, with the carry cell vol-scaled like every other stream | read as registered at 26 weeks; **flawed** (section 3.5): the carry cell ends up levered about 37x |
| **v1b** | H-BOOKV1-Fb, commit `421053d`, post hoc, before any v1b statistic | v1 with the carry cell sized by notional | **the operative paper book** |

Forward window for both: 2026-12-24 .. 2027-06-23 (182 days), one read after the last day.

The components were chosen after seeing the BOOKX, TRENDSR, WS16, XTA, TRB and CARRY results, including the 2026-H2 holdout. Every backtest number below is therefore **in-sample**. The honest walk-forward reference is the BOOKX registered book: Sharpe **0.40** (t 0.78).

## 1. Sleeves

Each stream is a BOOKX stream id (`data/research/bookx/streams.parquet`, daily net returns to 2026-12-22), built from the persisted output of its parent study.

| cluster | stream | rule (code) | costs in the stream | forward producer |
|---|---|---|---|---|
| CRYPTO | `WS16\|spec_a\|{BTC,ETH,AVAX,SOL,ENA,SUI}USDT` (6 streams) | spec A `zoo_ew`, one symbol each (`compare_build.spec_symbol`, `trend_spec`, `stress`, `port_study.mtm`) | maker entry 2.0 bp + peg slip 1.3 bp; taker exit 5.5 bp + 2.0 bp slip; funding over the hold (`stress.r_net`) | BOOKX `WS16-SPEC` adapter (re-walk on lake bars); reconciled, correlation >= 0.9999 |
| CRYPTO | `TRB\|hrp\|4h` | unfiltered multi-pair trend book, HRP across pairs (`trb_run.day_weights` / `books`) | taker 5.5 bp + ALTWK half-spread; funding | **none** (not in BOOKX `producible.json`); flagged every day |
| FUT | `TRENDSR\|FUT\|V11_trendonly` | TRENDSR V11 trend-only Carver book (`trendsr.engine.Cfg(sleeves=("trend",))`) | 1 tick + USD 2.50 per side, both legs on rolls | BOOKX `TRENDSR-FUT` adapter; cross-checked against the H-TRENDSR-F1 marks |
| CARRY | `CARRY\|grid1_P_HAR_zero` | the CARRY-F frozen cell (`data/models/carry/carry_f_v1.json`, `h1_cell` P_HAR_zero) | spot fee 10 bp, perp taker 5.5 bp, spread tiers, impact | the CARRY-F runner's own log (`carry.forward`), read by the BOOKX `CARRY` adapter |

**Signal, sizing and execution per sleeve:**

- **Spec A (per coin)** (`agent.trend_sleeves`, `xta.py` docstring):
  - signal: `trend_zoo.ensemble` on 4h bars;
  - entry when flat and armed with |s| >= 0.30 at a 4h close, on the side of sign(s);
  - stop at 4.0 x `sigma_risk_next` from the fill, on the 1h stop path;
  - exit at the first close with s x side <= 0; after a stop, re-armed only once s x stopped side <= 0;
  - fixed risk per trade: P&L in R, marked to market daily at 00:00 UTC.
  - The paper desk's PostOnly peg at the touch is the modelled entry.
  - `XTA|C|<coin>` is the same rule in the deployed code (daily correlation 0.993-0.999 per coin). It omits funding, so it is a sensitivity only.
- **TRB HRP 4h:**
  - per pair, the TRX `ew_lev` position: the EW of 10 TRX rules, vol-targeted and membership-gated;
  - universe C: the 23 lake majors to 2024, then the DCX point-in-time tiers 1-3, at most 30 pairs active;
  - HRP across pairs on a 0.5-shrunk correlation from trailing bars;
  - P&L = lev x ret - lev x funding - cost x |d position|.
- **V11:**
  - signal: 0.5 time-series EWMAC {16/64, 32/128, 64/256} + 0.5 cross-sectional z of the 256-day return;
  - Carver normalisation, vol / drawdown gates, correlation IDM and a 10 % buffer;
  - decided at the close, filled at the next open;
  - 46 markets (39 yfinance futures + 7 index proxies), 'cal' rolls, USD 100m notional from 2005.
- **CARRY:**
  - spot-hedged funding carry, gated by a HAR forecast of funding at the zero threshold;
  - 8 slots, leverage 2, the frozen universe.
  - Its stream is return on the cell's own capital.

## 2. Book construction (`src/ai_trader/research/bookv1/spec.py`)

Fixed before any book statistic. No parameter was searched.

| step | v1 (registered) | v1b (operative) |
|---|---|---|
| stream scaling | v_i = BOOKX `book.vol_scale`: 10 % annual target, trailing 90-day std lagged one day, floors 0.25 x expanding median and 0.5 x expanding std; missing = 0 | same, for the crypto and FUT streams |
| cluster composite | c_k = sum_i w_ik v_i; CRYPTO equal per stream (1/7 spec, 1/6 forward without TRB) | same |
| cluster normaliser | L_k = min(4, TGT / sd_60(c_k) lagged 1 day), 0 if undefined | same for CRYPTO and FUT; carry not normalised |
| equal risk per cluster | b = sum_k (1/3) L_k c_k | b' = (1/3) L_CRYPTO c_CRYPTO + (1/3) L_FUT c_FUT |
| book vol target | M = min(4, TGT / sd_60(b) lagged 1 day); TGT = 10 % / sqrt(365) | M on b' |
| crypto cap | e_CRYPTO = min(M / 3, **0.60**); other clusters e_k = M / 3 | same |
| carry | e_CARRY L_CARRY c_CARRY (vol-scaled) | **contrib_CARRY = (1/3) x the cell's raw net return on its own capital**, outside L and M |
| book | sum_k e_k L_k c_k | e_CRYPTO L_CRYPTO c_CRYPTO + e_FUT L_FUT c_FUT + contrib_CARRY |

**The crypto cap and why.**

- The seven crypto streams are one bet. They are the same family of trend rules on coins that trend together:
  - the same rule in two codebases correlates 0.99;
  - across coins, weekly correlations run 0.16-0.66 (mean 0.34);
  - TRB correlates 0.29-0.61 with the coins;
  - they lose together when crypto trends reverse.
- Equal risk per cluster already treats them as one cluster. But the book vol target levers whatever is left when another cluster goes quiet. When the carry cell is flat, as in all of 2026-H2, crypto would rise to about 50 % of the book's variance.
- The cap holds the crypto cluster's stand-alone ex-ante vol at **6 % of capital** (0.60 x the 10 % target):
  - that is the level three uncorrelated equal-risk clusters would give (5.8 %), rounded up;
  - so the cap binds only when another cluster is quiet;
  - the unused budget stays in cash and is not redistributed.
- In the v1b backtest the cap binds on 65 % of days, because carry adds almost no risk at notional size (section 3.5). The crypto cluster then carries 44 % of the book's variance and FUT 56 %.

**Vol target and rebalancing.**

- Every multiplier (v_i scaling, L_k, M, e_k) uses data through the previous day. They are recomputed daily at 00:00 UTC.
- Within-cluster weights are fixed. There is no reselection: the book is static by design, and forward data judges it.
- Paper marks apply the multipliers daily, without a buffer and without charging book-level resizing costs. Mean exposure turnover is 0.04 risk units per day in v1b; see the nuances in section 9.

## 3. Backtest (BOOKX streams, declared weights)

Labels:

- **IS** = 2021-01-01 .. 2026-06-30. It is in-sample: the selection was made with hindsight.
- **HO** = 2026-07-01 .. 2026-12-22. It was used in the selection (the holdout sign), so it is not clean.

Sharpe is on daily calendar returns x sqrt(365), with Newey-West t at lag 10. The variants were fixed in the diary (2026-12-24 11:00 UTC) before the first run. Code: `src/ai_trader/research/bookv1/backtest.py`; output: `data/research/bookv1/backtest.json` (copied to `research/reports/bookv1_2026-12-24/`).

### 3.1 Books

| book | IS Sharpe (t) | IS CAGR | IS vol | IS max DD | IS worst month | HO Sharpe (t) | HO CAGR | HO max DD | p95 182-day DD |
|---|---|---|---|---|---|---|---|---|---|
| **v1b (operative)** | **1.47 (3.56)** | 15.3 % | 10.1 % | **-8.9 %** | -3.4 % | **1.43 (0.81)** | 15.0 % | -5.5 % | 6.8 % |
| v1bP (forward-producible, no TRB) | 1.46 (3.51) | 15 % | 10 % | -9 % | -3 % | 1.31 (0.76) | 14 % | -6 % | **7.5 %** (kill / success threshold 15.0 %) |
| v1 (registered) | 0.71 (1.64) | 14.1 % | 25.3 % | **-55.0 %** | -52.4 % | 1.43 (0.81) | 15.0 % | -5.5 % | 53.7 % |
| v1P | 0.67 (1.55) | 13 % | 26 % | -57 % | -54 % | 1.31 (0.76) | 14 % | -6 % | 55.6 % (threshold 111 %: vacuous) |
| *BOOKX honest walk-forward (reference)* | *0.40 (0.78)* | *3.8 %* | *10 %* | *-29 %* | | *0.38* | | | |

**Sensitivities (information only):**

| variant | IS Sharpe (t) | IS max DD | HO Sharpe |
|---|---|---|---|
| v1b_xta (XTA coins, no funding) | 1.49 (3.63) | -9 % | 1.41 |
| v1b_nocap (crypto cap off) | 1.51 (3.53) | -9 % | 1.54 |
| **v1b_wfgate** (a stream is live in year Y only if it passed p < 0.15 on data before Jan 1 of Y) | **1.15 (2.81)** | -10 % | 1.34 |
| v1_nocarry (2 clusters) | 1.40 (3.39) | -9 % | 1.43 |
| v1_wfgate | 0.41 (0.96) | -55 % | 1.34 |

The walk-forward gate switches streams on as they earn significance:

| year | streams live |
|---|---|
| 2021 | V11 only |
| 2022 | 3: + BTC, carry |
| 2023 | 4: + ETH |
| 2024-25 | 7: + AVAX, SOL, TRB |
| 2026 | 8: + ENA |

Only the candidate list is still hindsight in this variant.

### 3.2 Per year (v1b; v1 in brackets)

| year | return | Sharpe | max DD | crypto contribution | FUT contribution | carry contribution |
|---|---|---|---|---|---|---|
| 2021 | +14.9 % (+43.0 %) | 1.45 (3.09) | -4.3 % | +3.2 % | +10.0 % | +1.2 % (+24.7 %) |
| 2022 | +17.5 % (+12.5 %) | 1.72 (1.14) | -5.4 % | +7.9 % | +8.7 % | -0.0 % (-1.9 %) |
| 2023 | +13.5 % (+39.3 %) | 1.24 (2.98) | -8.9 % | +18.9 % | -6.7 % | +1.0 % (+23.8 %) |
| 2024 | +19.8 % (+54.8 %) | 1.84 (3.26) | -6.8 % | +8.5 % | +7.8 % | +2.3 % (+31.7 %) |
| 2025 | +10.4 % (-44.8 %) | 1.03 (-0.69) | -6.2 % | +5.1 % | +5.7 % | -0.4 % (-46.8 %) |
| 2026 to 12-22 | +15.3 % (+15.3 %) | 1.53 (1.53) | -5.7 % | +12.0 % | +2.7 % | 0.0 % |

Contributions are sums of daily contributions (not compounded). v1's yearly numbers are dominated by its levered carry cell.

### 3.3 Per sleeve (each stream vol-scaled to a 10 % ex-ante target; IS 2021-01 .. 2026-06 from each stream's start; HO 2026-07 .. 12-22)

| stream | first | IS Sharpe (t) | IS CAGR | IS max DD | IS worst month | HO Sharpe (t) |
|---|---|---|---|---|---|---|
| WS16 spec A BTC | 2020-04 | 0.97 (2.02) | 9 % | -11 % | -4 % | 0.95 (0.60) |
| WS16 spec A ETH | 2021-04 | 1.02 (2.15) | 11 % | -14 % | -4 % | 1.88 (1.17) |
| WS16 spec A AVAX | 2021-10 | 0.87 (1.70) | 9 % | -12 % | -4 % | 1.13 (0.81) |
| WS16 spec A SOL | 2021-11 | 0.86 (1.62) | 9 % | -11 % | -4 % | 2.54 (1.32) |
| WS16 spec A ENA | 2024-05 | 1.00 (1.39) | 12 % | -11 % | -4 % | 0.75 (0.50) |
| WS16 spec A SUI | 2023-06 | 0.75 (1.36) | 9 % | -9 % | -3 % | 0.70 (0.49) |
| TRB HRP 4h | 2021-01 | 0.84 (2.10) | 9 % | -7 % | -3 % | 0.99 (0.65) |
| TRENDSR V11 | 2005-01 | 0.51 (1.31) | 5 % | -19 % | -7 % | 0.57 (0.40) |
| CARRY P_HAR_zero, vol-scaled (v1) | 2020-03 | 3.08 (4.14) | 59 % | -25 % | -24 % | flat |
| **cluster CRYPTO** (L c) | | **1.31 (2.88)** | 15 % | -10 % | -3 % | 2.07 (1.05) |
| **cluster FUT** (L c) | | 0.58 (1.46) | 6 % | -20 % | -6 % | 0.24 (0.17) |
| cluster CARRY, vol-normalised (v1) | | 0.37 (0.83) | -19 % | **-95 %** | -95 % | flat |
| CARRY at notional, 1/3 of capital (v1b) | | 2.81 (3.74) | 0.7 % | -0.5 % | -0.5 % | flat |

### 3.4 Correlation (2021-01-01 .. 2026-12-22)

Weekly sums of the vol-scaled streams:

| | BTC | ETH | AVAX | SOL | ENA | SUI | TRB | V11 | CARRY |
|---|---|---|---|---|---|---|---|---|---|
| BTC | 1 | 0.66 | 0.39 | 0.42 | 0.21 | 0.26 | 0.57 | 0.06 | 0.12 |
| ETH | | 1 | 0.42 | 0.42 | 0.37 | 0.19 | 0.61 | -0.03 | 0.06 |
| AVAX | | | 1 | 0.48 | 0.29 | 0.26 | 0.44 | 0.09 | 0.16 |
| SOL | | | | 1 | 0.22 | 0.16 | 0.37 | 0.01 | 0.04 |
| ENA | | | | | 1 | 0.30 | 0.29 | 0.06 | 0.04 |
| SUI | | | | | | 1 | 0.31 | 0.08 | 0.01 |
| TRB | | | | | | | 1 | 0.03 | 0.04 |
| V11 | | | | | | | | 1 | 0.02 |

Clusters:

| clusters | daily | weekly | weekly, v1b contributions |
|---|---|---|---|
| CRYPTO-FUT | -0.01 | 0.01 | 0.01 |
| CRYPTO-CARRY | 0.06 | -0.01 | 0.04 |
| FUT-CARRY | 0.01 | 0.02 | 0.02 |

- Coins enter at their listing dates, with zeros before, which lowers the early correlations slightly.
- In the worst 10 % of weeks of the v1 cluster sum, CRYPTO-FUT is 0.06. Carry is -0.34 to both, because the carry loss days are the worst weeks.

### 3.5 What went wrong with v1 (the reason for v1b)

**The cause.**

- CARRY is a sparse, negatively skewed stream: 827 active days out of about 2,450, a tiny daily carry and rare jump losses.
- A trailing-std vol target cannot see that kind of risk. In calm spells the BOOKX scaling levers it about 17x.
- The cluster normaliser then adds its cap of 4, so the effective leverage was about 37x.

**The effect.**

- On 2025-03-02 the cell lost 1.38 % of its own capital, which cost the v1 book **51 %** in one day.
- 2024-11-10 cost -9.5 %.
- The years 2021, 2023 and 2024 look spectacular for the same reason.
- The registered p95 drawdown (54-56 %) makes v1's kill rule and success condition vacuous (2 x p95 = 111 %).

**The fix (v1b, post hoc).** v1b sizes the cell by notional: 1/3 of capital, at its own frozen leverage. That uses the cell's own capital convention, so no new parameter was introduced.

**The lesson.** At honest size the carry cell is almost irrelevant to the book: +0.7 % a year, 0.1 % of the variance. Its BOOKX role of cutting the drawdown came from the same leverage artefact.

## 4. Overlays (information only; they can only cut)

- **Source.** The latest `data/research/risk_shadow` run (shadow risk inputs v1, `src/ai_trader/risk/shadow_inputs.py`), with as_of before the day's 00:00 UTC and age <= 12 h.
- **Formula.** g_i = scale_mult(class) x crowding_mult(LS_mkt), where:
  - scale_mult is the run's median `scale_mult` per F4 class: T1 = BTC / ETH, T23 = the others;
  - crowding_mult (`shadow_inputs.crowding_mult`) applies to **long** positions only;
  - g_i is clipped to [0, 1].
- **Side.** sign(v_i) x sign(the coin's daily close-to-close log return), from the lake 4h closes. Unknown side gets no crowding cut.
- **Scope.** Crypto streams only. TRB would get the scale only.
- **What stays fixed.** L_k, M and e_k are the raw ones, so an overlay never adds size.
- **What is logged.** The raw and the overlaid book, and per day the inputs, the inferred sides and the g_i.
- **Not scored.** The overlaid book is not the scored book.
- The RVX / ACFR sigma forecasts are part of the shadow rows (stop sizing). They are information here, not a size input.

## 5. Kill rules (report only; no trading action exists)

| id | rule | unit / data |
|---|---|---|
| K1 | a sleeve's mean over its first 100 forward trades < -0.3 R | Spec A coins pooled: WS16 forward exits dated >= 2026-12-24, R as logged (exits.jsonl, first seen). FUT and CARRY have no discrete trades, so the unit is the vol-scaled daily return / TGT on active days (a -0.3 mean over 100 days is about t -3). TRB: not measurable (no producer). |
| K2 | book max drawdown since 2026-12-24 > 2 x backtest p95 | v1b: 2 x 7.51 % = **15.0 %** (v1bP p95, frozen); v1: 111 % (vacuous, reported) |
| K3 | a sleeve whose producer failed (or whose marks are stale) 3 days running is flagged | BOOKX cycles.jsonl family status, last cycle age, last mark age > 4 calendar days; TRB permanently flagged |

At the expected trade rate (about 100 spec A exits a year on the six coins), K1 for crypto will not be reached within the 26-week read.

## 6. What is measured

- Every finalised book day goes to `data/research/bookv1/forward/book_marks.jsonl`, first seen and never rewritten. Each row holds:
  - raw and overlaid v1 and v1b returns, cluster contributions, L / M / e;
  - each stream's vol-scaled and raw return, the overlay inputs and g;
  - the missing streams and the flags.
- **Read (H-BOOKV1-F / -Fb, once, after 2027-06-23):**
  - Sharpe, NW t, CAGR, max DD, worst month and per-sleeve contributions;
  - coverage: the budget share whose streams have marks on >= 80 % of days, and the days finalised with a missing stream;
  - the kill-rule log;
  - for information: overlaid vs raw, v1b vs v1, and the FUT sleeve vs the H-TRENDSR-F1 V11 marks.
- **Success:** Sharpe > 0 AND NW t >= 1.04 AND |max DD| <= 2 x p95 AND coverage. Over 182 days, t >= 1.04 needs an annualised Sharpe of about 1.5, so an inconclusive read is the likely outcome even for a real edge.

## 7. Forward marker (`src/ai_trader/research/bookv1/forward.py`)

- **Inputs.** It reuses the producers; it runs none itself and has no network access:
  - the BOOKX forward marks: `bookx.forward.pit_returns`, the cum-delta of first-seen marks, so revisions are booked on the day they are first known;
  - the stored BOOKX streams before 2026-12-23;
  - the WS16 forward work cache (exits), the risk_shadow log, and the lake (4h closes, read-only).
- **Finalising a day.** Book day d is written once when every forward stream has a mark dated >= d, or 3 days later with the missing streams at 0 and flagged. Days finalise in order.
- **Timing.**
  - Crypto day d is marked by bookx_fwd at d+1 23:35 UTC, so the book day d is finalised at the d+1 23:50 UTC cycle.
  - TradFi holidays and weekends resolve when the next session is marked.
- **Commands:**

```bash
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name bookv1_fwd -- \
    .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookv1.forward cycle      # idempotent; daily after bookx_fwd
.venv/Scripts/python.exe -m ai_trader.research.bookv1.forward status
```

- **Line for `scripts/ops/desk_start.sh`.** Daily at 23:50 UTC, 15 min after bookx_fwd (which takes about 4-5 min). Not added by this work; the user or coordinator decides:

```bash
# Book v1 forward marker (H-BOOKV1-F / H-BOOKV1-Fb: composes the paper book from the BOOKX sleeve marks; no network, no keys, no orders), daily 23:50 UTC after bookx_fwd
start bookv1_fwd 'while true; do now=$(date -u +%s); next=$(( (now/86400)*86400 + 85800 )); [ $next -le $now ] && next=$(( next + 86400 )); while [ $(date -u +%s) -lt $next ]; do sleep 60; done; L=logs/bookv1_fwd_$(date -u +%Y%m%d).log; echo "### $(date -u +%FT%TZ)" >> $L; PYTHONIOENCODING=utf-8 timeout 900 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name bookv1_fwd -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookv1.forward cycle >> $L 2>&1; echo "### exit $?" >> $L; done'
```

- **If bookx_fwd overruns 23:50,** the cycle simply finalises fewer days and the next one catches up. To remove the race entirely, append the same governor command to the end of the bookx_fwd loop body instead.

## 8. Frozen spec and code hashes

`data/research/bookv1/frozen_spec.json`, copied to `research/reports/bookv1_2026-12-24/frozen_spec.json`, holds:

- the cluster weights;
- the caps;
- the p95 thresholds (v1P 0.5560, v1bP 0.0751);
- the kill parameters;
- sha256 of every source and data file below.

The table shows the first 16 hex characters. A changed hash on any of these files changes the book, and so starts a new track record.

| file | sha256 (16) |
|---|---|
| `src/ai_trader/research/bookv1/spec.py` | `90ffa6e7fc2191cb` |
| `src/ai_trader/research/bookv1/backtest.py` | `97e4124c6aaf7a71` |
| `src/ai_trader/research/bookv1/forward.py` | `511bf60ed4b24f54` |
| `src/ai_trader/research/bookx/forward.py` | `b4b60230334162be` |
| `src/ai_trader/research/bookx/book.py` | `a0395fd86eb3aa2f` |
| `src/ai_trader/research/bookx/streams.py` | `927afc2288c54ea2` |
| `src/ai_trader/research/compare_build.py` | `079f5889640c23e6` |
| `src/ai_trader/research/trend_spec.py` | `34dee507670a80a7` |
| `src/ai_trader/research/stress.py` | `ca2871231f45b374` |
| `src/ai_trader/research/port_study.py` | `c58e2fc64a3c58d6` |
| `src/ai_trader/agent/trend_sleeves.py` | `8f942fc98a493223` |
| `src/ai_trader/research/xta.py` | `97df2d7349289064` |
| `src/ai_trader/research/trb_run.py` | `a41b1b384907fa9e` |
| `src/ai_trader/research/trb_core.py` | `a79665b050a68f8d` |
| `src/ai_trader/research/trb_data.py` | `11fda6af3b1a3657` |
| `src/ai_trader/research/trendsr/engine.py` | `cdd55f225898008d` |
| `src/ai_trader/research/trendsr/run.py` | `d38c909d20443c07` |
| `src/ai_trader/research/trendsr/data.py` | `4d2467b6b3057453` |
| `src/ai_trader/research/trendsr/forward.py` | `a7ba26bc6985ce00` |
| `src/ai_trader/research/carry/forward.py` | `1e94ae296f739926` |
| `src/ai_trader/research/carry/sim.py` | `696459917380d504` |
| `src/ai_trader/research/carry/models.py` | `23d6f37f9e7293e3` |
| `src/ai_trader/research/carry/data.py` | `37f925a51df4c81b` |
| `src/ai_trader/risk/shadow_inputs.py` | `c9dc1260b46f6daa` |
| `data/research/bookx/streams.parquet` | `54d7badbf0b34857` |
| `data/research/bookx/manifest.json` | `b597f1da3c145ad1` |
| `data/research/bookx/forward/producible.json` | `06eb376fb3807471` |
| `data/research/bookx/forward/frozen_book.json` | `019b742cf2b77673` |
| `data/models/carry/carry_f_v1.json` | `859909175bd37493` |

## 9. Nuances

- **One bet in crypto.**
  - Seven streams, one premium: crypto trend.
  - The cap limits that bet's stand-alone vol to 6 % of capital, yet it still carries 44 % of the v1b variance.
  - Diversification comes from FUT and nothing else. The correlation is about 0 even in bad weeks (0.06). Carry at honest size adds almost nothing.
- **2023-24 concentration.**
  - The crypto cluster earned +18.9 % of its +55.6 % sum over 2021 .. 2026-12-22 in 2023 alone. Its Sharpe was 2.27 in 2023, against 0.55 in 2021 and 0.82 in 2025.
  - The book's yearly Sharpes are more even (1.03-1.84), because FUT lost in 2023 (-6.7 %) and earned in 2021-22.
  - Judge the forward read per sleeve, not only in total.
- **Survivorship.**
  - The six coins were picked in 2026 from survivors of universe L. ENA (listed 2024) and SUI (2023) have short histories.
  - TRB's universe is point-in-time only from 2025.
  - Forward, the coin list is frozen. Nothing is added or dropped on performance.
- **Costs.**
  - All costs are modelled: spec A maker / peg entry, taker exit, funding; V11 tick + commission; carry fees, tiers and impact.
  - Nothing is measured at a venue yet.
  - Book-level resizing costs are not charged: 0.04 risk units of turnover a day.
  - The XTA implementation, without funding, is 0.02-0.03 Sharpe higher. That gap is the funding drag.
- **Hindsight.**
  - Static v1b: 1.47 IS.
  - The same streams switched on only once they had earned significance: 1.15.
  - The honest BOOKX walk-forward, which also had to choose the streams: **0.40**.
  - The realistic expectation sits nearer the bottom of that range. The 26-week read is low-powered.
- **Missing producer.** TRB is in the spec but not in the forward marks. The forward crypto cluster is the six coins; the v1bP backtest differs from v1b by 0.01 Sharpe IS and 0.12 HO.
- **Point in time.** The forward book uses first-seen marks only. Late data lumps into the day it arrives and is never back-dated.

## 10. How to run it live later (nothing below has been changed)

Prerequisites, in order:

1. The H-BOOKV1-Fb read at 26 weeks, not failing.
2. The user's explicit approval (program step 5).
3. A new pinned track record: book spec hash, code hashes, model / prompt / tool versions.

| need | today | what would change (user decision) |
|---|---|---|
| Venue for FUT (46 futures) | live is Bybit USDT perps only; cTrader FIX is QUOTE-only; IBKR not authorised | authorise a futures venue (e.g. IBKR TRADE), or a reduced FUT sleeve on Bybit TradFi perps (metals, indices, FX), which would need its own backtest and registration |
| Spot leg for CARRY | spot trading not authorised | authorise Bybit spot for the hedge leg, or drop carry (it adds ~0.7 %/yr at notional size) |
| Concurrent positions | `live_small.max_open_positions: 3`, `max_same_direction: 2`, `max_gross_notional_usd: 400` | spec A on six coins needs up to 6 positions, often in one direction: raise the limits, or run a capped subset; the paper book trades one trend position at a time |
| Sizing | fixed `risk_to_stop_usd` 1.30 / `max_loss_per_trade_usd` 2.00 per trade | a per-sleeve risk-unit multiplier = e_k x L_k x w_i x v-scale (capped <= 1x of the fixed risk, so the book can only shrink a trade); computed in Python, handed to Rust as JSON (`data/models/bookv1/targets.json`), enforced in `crates/at-risk` |
| Harness (`atx live`) | executes single trades from the desk / delegate | a book runner: daily target exposures per sleeve from bookv1, PostOnly peg entries at the touch, exchange-side stops on every position (laptop lid), restart + adopt, journaled per session |
| Risk engine | no cluster caps, no book DD rule | cluster caps (crypto <= 6 % stand-alone vol), K2 book DD stop (no new entries; flatten only if the user's rule says so), K1 sleeve pause, K3 producer-stale pause; the hard limits in `config/risk.yaml` stay above all of this and the LLM cannot override them |
| Approvals | first 5 live trades need approval; delegate 3 trades / 72 h | a new approval scope for book trades; first entries per sleeve confirmed |
| Hosting | laptop (Modern Standby stops everything) | server package per the deployment plan; server, keys and auto-start are the user's choices |
