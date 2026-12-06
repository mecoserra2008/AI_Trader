# FPT label-resolution audit: 3 s vs 1 m vs 1 h (2026-12-06)

The user authorised this audit and the 1m backfill directly on 2026-12-06 at about 17:45 UTC.

- **What it is.** A descriptive audit. No model is scored and no registered statistic is computed.
- **Window.** Origins from 2026-11-07 to 2026-12-04, which lies inside the clean_holdout period. The access is logged in `data/research/fpt/sealed/holdout_access.jsonl`, and any later FPT holdout read must cite this look.
- **Code.** `src/ai_trader/research/fpt/audit.py`.
- **Outputs.** In `data/research/fpt/out/`: `audit_labels.parquet`, `audit_vol_hours.parquet` and `audit_summary.json`.

## Setup

The audit compares labels built from the same prices at three resolutions:

- **3 s:** the lake's `flow_3s` candles. A window is used only when at least 99 % of its candles are present.
- **1 m:** IX public klines.
- **1 h:** lake bars.

Everything else is held fixed: 23 FPT tokens, the reference price c0 = log C(t-1), barriers at kσ̂_h with k ∈ {0.5, 1, 2, 3}, and windows of 15 min, 1 h, 4 h and 24 h. The sample is 665 hourly origins per token. The 3 s grids are loaded 4 symbols at a time, with DuckDB capped at 350 MB.

## Touch labels: no information is lost, and the 1 m / 1 h labels sit slightly above 3 s

| k / window | n | touch rate 3 s | 1 m | 1 h | 1 m ≠ 3 s | median delay of the 1 m first touch |
|---|---|---|---|---|---|---|
| 0.5 / 15 m | 13,846 | 0.568 | 0.582 | n/a | 1.7 % | 30 s |
| 0.5 / 1 h | 12,972 | 0.546 | 0.558 | 0.558 | 1.2 % | 28 s |
| 3 / 1 h | 12,972 | 0.024 | 0.026 | 0.026 | 0.2 % | 30 s |
| 1 / 4 h | 9,384 | 0.274 | 0.277 | 0.277 | 0.3 % | 27 s |
| any k / 24 h | 3,128 | — | = 3 s | = 3 s | 0 | — |

**1 h = 1 m.** On windows that are whole hours, the 1 h touch label equals the 1 m label in every row. Touch labels depend only on the window's high and low, so hourly bars lose no touch information.

**3 s never adds a touch.** Every disagreement is a 1 m touch that the 3 s grid missed: `only_3s` is 0 to 0.1 %. The 3 s candles are built from the trades our collector saw, which are a subset of the exchange's prints, and an empty 3 s candle has no extreme. The exchange kline is therefore the better reference for touches. This is not a bias of the bars.

The gap is 1 to 1.5 pp at k = 0.5 and at most about 8 % relative at k = 3 over 1 h. It shrinks with the window and vanishes at 24 h.

## Order of first touch: this is where hourly bars lose information

Ambiguous means that both barriers are hit in the same bar, so the order is unknown.

| k / window | exits (3 s) | ambiguous at 1 h | ambiguous at 1 m | order agreement 1 m vs 3 s |
|---|---|---|---|---|
| 0.5 / 1 h | 5,932 | **20.5 %** | 0.27 % | 99.85 % |
| 1 / 1 h | 3,291 | 2.4 % | 0.12 % | 99.97 % |
| 0.5 / 4 h | 4,341 | 2.0 % | 0.12 % | 99.98 % |
| 0.5 / 15 m | 6,334 | n/a | 0.35 % | 99.27 % |
| k ≥ 2, or 24 h | — | 0 | 0 | 100 % |

Hourly bars leave up to a fifth of first-passage orderings unresolved at small k and short windows. One-minute bars resolve almost all of them, and 3 s adds nothing material.

**Decision.** First-passage and ordering labels are rebuilt from the 1 m backfill. Same-minute double touches are kept as censored, which is 0.1 to 0.35 % of exits. Touch-only labels can stay on 1 h bars.

## Variance estimators against 3 s realised variance (mid), per hour

n = 7,015 token-hours.

| estimator | mean log ratio (bias) | corr (log) | next-hour R² |
|---|---|---|---|
| 1 m close-to-close RV | +0.28 | 0.52 | 0.178 |
| 1 m Parkinson | **−0.01** | 0.53 | **0.178** |
| 1 m Garman-Klass | −0.17 | 0.52 | 0.174 |
| 1 h Parkinson | −0.01 | 0.50 | 0.144 |
| 1 h Garman-Klass | +0.07 | 0.50 | 0.144 |
| 1 h Rogers-Satchell | +0.09 | 0.48 | 0.130 |
| 1 h close-to-close (r²) | −1.09 | 0.30 | **0.046** |
| 3 s RV (last trade) | +0.09 | 0.97 | 0.325 |

**Hourly close-to-close.** A single squared hourly return is biased by about E[log χ²₁] and is very noisy. As a one-hour-ahead vol feature it is about 3× worse than the hourly range estimators.

**Hourly Parkinson and Garman-Klass.** These are essentially unbiased and recover about 80 % of the 1 m next-hour R², which in turn is about 55 % of what the 3 s RV achieves.

**Recommendation.** Vol inputs and the σ̂ scaling should use range-based estimators: Parkinson or Garman-Klass on 1 h bars, and on 1 m bars once the backfill is in. Squared close-to-close returns should not be used. Sub-minute RV only exists from 2026-11 onward, so it can be used forward and nowhere else.

## Answer to the user's question: do bars lose information or bias the model?

- **Touch labels.** Bars lose no information. The small differences from 3 s come from our collector, not from the bars.
- **First-touch order.** Hourly bars lose real information, up to 20 % ambiguous at small k. One-minute bars fix it, so 3 s is not needed for the long history.
- **Vol features.** Hourly close-to-close does lose information and is biased. Range estimators from the same bars recover most of it.
- **Do we need 3 s?** The 3 s series cannot rebuild the history before 2026-11-07, but nothing above requires them for the history.
