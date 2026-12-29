# REPL-2 premise step D-REPL2-P and reproductions D-REPL2-0 (2026-12-29)

Charter v3 PS-1 and RB-1, run **before** registration. Counts, mechanics, comparators and reproductions only. No statistic of a REPL-2 target was computed: no jump count in gate-elevated Binance bins, no Binance R_el, no calibration on Binance, no jump-rate ratio. Code: `src/ai_trader/research/repl2/` (common, d3bn, jmp2, premise). Every job ran through the governor (light slot, 1,200 MB cap, 1 thread). Raw output: `data/research/repl2/premise_<part>.json` (git-ignored). Every check passed.

Scope of this pass (IDEATION-5 section 8, step 2): **REP-D3SE-BN** (primary), its calibration arm, and RISKTRT's **TRT-JMP2**. The other REPL-2 ids are not in this pass: REP-PEGF and REP-BASIS-F are January forward reads; REP-LQ4F-X and MEC-WICK read lake data; REP-FREAD-BN reads Binance funding (the ideation pairs it with AUD-DECAY); REP-RSF-BN reads bn1h but the ideation schedules it in step 5, not this pass.

## 1. What the live gate computes

| item | live code (`src/ai_trader/live/gates.py`, gates-v1) |
|---|---|
| frozen parameters | `M4B_THETA` :76 (M4b baseline and two-speed self-excitation, fitted on **BTC** lake 5m bars before 2026-07-01), `M5_RELEASE` :78, `THRESHOLD` 1.5429 :83, `LM_THR_5M` 4.3046 :84 |
| who gets them | `POOL` :85-87 (23 symbols, each with BTC's M4b parameters); `PROXY` = BTCUSDT :88 for every other symbol |
| bin and validity | `five_minute` :213 (1m closes to a UTC 5m grid; a 5m return needs five valid minutes) |
| state | `self_series` :230 (LM jumps, mu = M4b baseline, self-excitation), `ratio_now` :253: ratio = release multiplier + self / mu + liquidation term; elevated = ratio >= THRESHOLD |
| window | `HISTORY_DAYS` 90 :89 and `FlowCache.minutes` :371-375: the live series holds the UTC days from today - 90 to now, so vbar (the expanding mean of the hourly log spot vol) and the hour-of-day factor are computed inside that window |
| replay | `replay` :653 (the per-minute ratio, used by GATEAUD) |

**Can it be computed on Binance klines? Yes.** The gate needs 1m closes and a per-minute validity flag. Binance 1m klines (`data/research/relx/binance_klines_1m`) have both: the close and `n_trades`. A minute is valid when its row survives the filler rule and `n_trades > 0` (the stand-in for the gate's 17-of-20 3 s candle rule). Bars exist for **19 of the 22 non-BTC pool coins**; TRXUSDT, ATOMUSDT and ETCUSDT have no Binance klines on disk. BTC is excluded as M4b's fit data. Coverage: 16 coins from 2021-01-01, SUI from 2023-05-03, ENA from 2024-04-02, HYPE from 2025-05-30; every file ends 2026-12-19 23:59 UTC.

**The window is replicated exactly.** For each UTC day D the state builder runs the live formulas on the minutes of days [D - 90, D], with the window's first 1m return undefined, as in the live cache. `self_series_x` is a line-for-line mirror of `gates.self_series` that also returns z. It is checked equal (below).

**Liquidation term = 0.** There is no Binance liquidation stream. For a pool symbol with no cluster minute in the last 7 h, this is exactly the live state. The closest published comparator is GATEAUD's self-dominant elevated bins (3.4x / 2.5x the baseline).

## 2. Filler-bar rule (fixed here, before any outcome)

A 1m row is dropped when (a) it lies in a run of at least **N = 30** consecutive rows (1-minute spacing, no gap) that each have volume 0, n_trades 0, open = high = low = close, and close equal to the previous row's close; or (b) it lies after the file's last row with quote_vol > 0 (relx's post-delisting tail). Dropped minutes count as missing, so no 5m return spans them.

| scope | rows | filler rows dropped | runs | of which post-delisting tail |
|---|---|---|---|---|
| all 180 Binance files | 236,646,084 | **7,053,669** (81 symbols) | 150 | 6,288,807 |
| LITUSDT (broke TAILX) | 3,067,170 | **469,069** | 4 | 0 (mid-file) |
| ICPUSDT (broke TAILX) | 2,943,030 | **149,328** | 3 | 0 (mid-file) |
| each 2021-listed pool coin | 3,137,760 | 168 | 3 | 0 |
| BTCUSDT | 3,137,760 | 267 | 4 | 0 |
| SUI / ENA / HYPE | | 74 / 74 / 0 | 1 / 1 / 0 | 0 |

- The pool coins' 168 rows are the same three exchange-wide maintenance windows.
- **The rule is insensitive to N:** run rows at N = 5 / 10 / 60 are 7,061,635 / 7,059,764 / 7,050,930.
- After the drop, zero-trade minutes that remain (short runs) are invalid minutes, never returns.
- No off-grid or duplicate timestamps in any file.

## 3. D-REPL2-0 reproductions (all exact)

| check | result |
|---|---|
| GATEAUD's 18 journaled live gate states (`data/journal/live/*/risk_decision.jsonl`) on the gate cache, `gates.replay` + liquidations | 18 / 18 (ratio within 1e-3, mu within 1e-3 relative) |
| **H-AUD-D3's published numbers** with `gateaud.d3.part_stats` | exact (max abs diff 0): R_el A 3.7409 [1.5255, 6.0258], B 2.0032 [1.3919, 2.6027]; 210 / 186 jumps; 15,281 / 20,295 elevated bins; calibration 0.7252 / 0.4843 |
| REPL-2's day-aggregated estimator vs `part_stats` on GATEAUD's panel | max abs diff 7e-15 |
| `self_series_x` vs `gates.self_series` (y, mu, self, e1, e2, vbar), 23 cache symbols | max abs diff 0 |
| REPL-2 builder (liq 0) vs `gates.replay` with no liquidations | max abs diff 0 over 223,698 bins |
| 90-day window vs one expanding series on the cache (51 days, so they must agree) | max rel diff 0 |
| journaled states where the liquidation kernel is 0 at the decision minute | 9 / 9: the builder's ratio and mu equal the journal's |

The REPL code (`research/repl/`) is not reused beyond path conventions, so no REPL number needed reproducing.

**Timing and consistency (the lake holds no Binance perp data, as in REPL):**
- bn1h hourly close = the hour's last 1m kline close: 12 / 12 random perp-hours.
- Every D3 coin's and BTC's file ends 2026-12-19 23:59 UTC.
- **Close-time convention:** against the gate cache's Bybit closes on the overlap 2026-11-07 .. 12-19, the median |log difference| is smallest at shift 0 for **19 / 19 coins**. So kline ts = minute open, as the cache.
- Releases: 277 CPI / NFP / FOMC with schedule_known_ts <= scheduled_ts (none dropped); 142 in IS, 16 in HO.

## 4. Proxy checks on the overlap (Binance vs the Bybit gate cache, 2026-11-07 .. 12-19)

State only (both series started at 11-07, liquidation term 0 on both). Descriptive transfer context, not pass / fail (decision rule fixed in `repl2.premise` before running).

| measure | median over 19 coins |
|---|---|
| minute validity agreement | 99.7 % |
| Bybit-valid minutes that are Binance-valid | 100 % |
| elevated-state agreement | 96.1 % |
| Cohen's kappa of the elevated flag | **0.80** (min 0.69) |
| elevated share Binance / Bybit (mean) | 10.6 % / 12.7 % |

## 5. Counts per segment (gate state only; the outcome column was discarded unread)

Segments: llm_in_sample = bins opening in [2022-01-01, 2026-07-01); clean_holdout = [2026-07-01, 2026-12-20).

| segment | coins | valid bins | elevated bins (share) | release-driven elevated | episodes | sum mu, elevated | sum lambda, elevated |
|---|---|---|---|---|---|---|---|
| IS | 19 | 8,244,799 | 776,092 (9.4 %) | 14,844 | 27,053 | 3,199.9 | 17,541 |
| HO | 19 | 941,182 | 94,825 (10.1 %) | 1,824 | 3,331 | 380.5 | 2,043 |

- ok share 99.9 % on every coin; no non-positive or NaN mu in ok bins.
- Elevated share by coin: 5.8 % (HYPE IS) to 14.3 % (ETH HO).

**Planned power.** Pre-stated effects: R_el 1.75 (smaller than Bybit's Part B 2.00) and calibration 0.75. The design effect is GATEAUD's bootstrap SE of ln R_el over the Poisson SE 1 / sqrt(jumps): 3.0 (Part B, central) or 7.9 (Part A, one cascade, pessimistic).

| segment | expected elevated jumps | SE ln R_el (deff 3.0 / 7.9) | power, R_el rule | power, calibration rule |
|---|---|---|---|---|
| IS | 5,600 | 0.040 / 0.106 | 0.999 / 0.884 | 1.00 / 0.99 |
| HO | 666 | 0.116 / 0.306 | 0.861 / 0.573 | 0.98 / 0.41 |

HO power is at least 0.5 at the central design effect for both arms. So no later read is registered for REP-D3SE-BN; the Bybit later read H-AUD-D3-L already exists.

## 6. TRT-JMP2 coverage (valid bins only; jump counts zeroed in the premise)

- Universe: the 160 non-pool Binance perps (none is TradFi in the lake's instrument map).
- Eligible: valid 5m bins >= 0.5 x BTC's valid bins in both the predictor and the target period.
  - **IS** (predictor 2024, target 2025-01-01 .. 2026-06-30): **35** of 54 coins with data in both periods.
  - **HO** (predictor 2025-07-01 .. 2026-06-30, target 2026-07-01 .. 2026-12-19): **128** of 145.
- BTC's expected jumps from the M4b baseline (a state quantity): sum mu 2,013 over 2022-01 .. 2026-06, **200 in HO**.
- Planned power at a pre-stated rho 0.6 and top-tercile ratio 2.0:
  - The Spearman conditions have power about 0.8 in IS (35 coins) and above 0.9 in HO (128).
  - The tercile's lb95 > 1.5 rides on BTC's jump count: about 0.98 in IS, but **0.4-0.65 in HO** (SE of ln R_top about 0.14-0.21).
- So a later read **H-TRT-JMP2-L** is registered (IP-1): predictor 2026, target 2027-01 .. 06, read on or after 2027-07-15. It needs a Binance kline refresh (the user's decision).

## 7. Metric sanity

- An empty elevated set returns no ratio and no pass (`seg_stats`); an empty JMP2 sample (< 6 coins) returns no rho and no pass.
- The ratio estimator's denominator (sum mu over elevated bins) is 380 or more in each segment, so it is far from zero.
- R_top's denominator is BTC's jumps in common bins (expected 200 or more per segment).
- Unit tests (`tests/test_repl2.py`, synthetic): filler runs, gaps and tails; mirror and window equality; replay equality; full-series jumps equal the window's on its last day; estimator equality with `part_stats`; pass / fail logic; the later-read guard.

## Seen before registering (disclosed)

- The counts above.
- GATEAUD's published D3 numbers, reproduced exactly.
- The overlap state agreement: it is built from past Binance jumps through the self-excitation term, but no jump count was printed.
- BTC's sum mu.
- The eligible coin lists.

No Binance jump count, R_el, calibration or jump-rate ratio was computed or printed.
