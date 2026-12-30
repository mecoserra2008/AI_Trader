# D2SCOPE premise (D-D2SCOPE-P), 2026-12-30

IDEATION-18 (2026-12-30g, commit 79b23ce) programme 3, charter v4. The premise is committed alone, before registration and
before any statistic on a D2SCOPE target. Code: `src/ai_trader/research/d2scope/` (premise.py, data.py, stats.py, run.py,
cost.py, later.py, record.py); outputs `data/research/d2scope/premise_{a,b,c,e}.json`, `premise.json` (57 / 57 checks pass).
No target value was read: the Binance panel ran with every FOMC-date 15:00 / 16:00 ET value replaced by the sentinel -1, and
the Deribit panel with every 2020 CPI / NFP date blanked. Measurement only; no gate is changed by this programme.

## 1. What is measured

- **REP-D2FOMC-BN1H** (primary replication, prior 0.367): the crypto 1h bar opening 15:00 ET (+60 .. +120 min after the
  14:00 ET statement) on FOMC days against the same bar on D2GATE's 8 matched days, bn1h, 2021-01 .. 2026-06 in three eras.
  It is the missing number for the pending FOMC-only 90-min D2 post window.
- **PH-D2-NFP-2020** (post hoc re-test, cap 0.03): the 08:30 ET bar on NFP days on Deribit BTC- / ETH-PERPETUAL 1h in 2020,
  data RELGAP did not use.
- **D-FOMCWIN-COST** (exact check): which desk, live, paper and WS16 replay entries fall in (t + 30, t + 90] and
  (t + 90, t + 120] of a FOMC release.

## 2. Calendar and counts (step a)

- events.parquet: 87 FOMC rows, all scheduled, all at 14:00 ET. FOMC meetings per era: **E1 2021-22 16, E2 2023-24H1 12,
  E3 2024H2-26H1 16, HO 2026-07 .. 12-27 4** (= the ideation's). 2027: 8 (2027-01-27 .. 11-17). Every meeting is a
  Wednesday except 2024-11-07 (Thursday, after the US election).
- ET bars across DST: the 14:00 / 15:00 / 16:00 ET bars open at 18 / 19 / 20 UTC in EDT and 19 / 20 / 21 UTC in EST.
- bn1h: 180 coins (SPYUSDT out), 12,617 filler bars removed. Units (>= 2,000 valid bars in the era) and meetings with at least
  one pair for the 15:00 bar: **E1 36 units, 14 meetings (2021-01-27 and 03-17 have no pair: bn1h starts 2021-01-01, plus
  the 30-day warm-up and 8 baselines), 430 pairs; E2 56, 12, 516; E3 170, 16, 1,574; HO 167, 4, 647.** 42 IS meetings
  (the ideation said 44 before the warm-up). BTC + ETH pairs 28 / 24 / 32 / 8.
- Placebo pool: Tuesday .. Friday days without any calendar event in the same month; 72 months, median 15 days a month.
- Deribit 2020: BTC- and ETH-PERPETUAL 1h, 8,784 bars each (the lake starts 2020-01-01 00:00 UTC). NFP 2020: 12 rows at
  08:30 ET; **9 carry a pair** (01-10, 02-07 and 03-06 lack 8 baseline Fridays on the grid); every baseline is on or after
  2020-01-24, so no 2019 day (where the calendar has no CPI / NFP rows) can enter as a baseline. CPI 2020: 10 of 12.
- The later read's venue: the lake's Bybit LAST 1h bars of the 12 fixed symbols are live (last bar 2026-12-29 22:00 UTC at
  the as-of; 150 valid 15:00 ET bars each in 2026-08 .. 12).

## 3. RB-1 reproductions (step b, all to 1e-9)

| what | reproduced | reference |
|---|---|---|
| RELGAP FOMC statement-bar arm (14:00 ET; RELGAP's code) | 3.159 / 5.977 / 1.726 / 1.593 | res_bn.json (report: 3.16 / 5.98 / 1.73 / 1.59) |
| same, through d2scope's loader and stats | identical | |
| RELGAP AUD-D2-RELHR crypto release bar (08:30 ET) | 1.8927 / 3.2037 / 1.6274 / 1.4843 | 1.893 / 3.204 / 1.627 / 1.484 |
| d2scope loader vs RELGAP loader on the 14:00 bar | symbols, validity, values (atol 1e-15), first bar, bars per era equal | |
| D2GATE AUD-D2-TAIL-FOMC (1m jumps, (+30, +90], bins.parquet) | 13.858 / 8.000 | 13.858 / 8.000 |

## 4. PS-1(d) null simulations and the design change they forced (step c)

Same-month placebo (RELGAP's): every meeting replaced by a random event-free Tuesday .. Friday of the same month with its own
8 matched days; real calendar, real fat tails, real intraday profile, real vol state; an effect c is injected by multiplying
the placebo release values before the 50 x trailing-median cap. 1,000 draws per design (500 reference at the 1.2 boundary,
500 tested); size band 0.05 + 2.576 sqrt(2 x 0.05 x 0.95 / 500) = 0.086.

**Finding: the ideation's era contradiction clause is miscalibrated.** "Contradicts iff two eras have a point estimate below
1.0" contradicted 45 % of placebo draws at the boundary RR 1.2 and **11.6 % of draws carrying the pre-stated RR 1.5**: the
cap pulls the winsorised RR below the true multiplier (placebo median 0.885 at c = 1, 1.035 at 1.2, 1.249 at 1.5, 1.574 at 2),
and 12-16 meetings per era scatter widely. The ideation's percentile-bootstrap rule also contradicted 28 % of boundary draws
(RELGAP's finding 1 again; NFP design 19 %).

**Amendment, fixed here before registration (TW-1: chosen a priori from the null, not from any outcome):** the decision is
RELGAP's placebo-calibrated rule. Pass: pooled IS RR >= 1.5, calibrated p < 0.05 against 2,000 placebo draws at RR 1.2, and
every IS era's point RR > 1.0 (the ideation's era-direction clause kept on the winsorised scale, where it is stricter than it
looks). Contradicts: calibrated p_low < 0.05, **or two IS eras each with an era-level calibrated p_low < 0.05 against their
own placebo reference at 1.2**. The bootstrap bounds and a Poisson QMLE (exp(b) = RR, release-clustered CR1 SE) are
companions.

| design | boundary pass / contradict | power (pass rate) at RR 1.5 / 2 / 3 |
|---|---|---|
| REP-D2FOMC-BN1H, pooled IS (42 meetings), registered rule | 0.006 / 0.054 | **0.094 / 0.564 / 0.978** (calibration alone 0.118 / 0.620 / 0.990); contradiction at RR 1.5: 0.004 |
| REP-D2FOMC-BN1H, holdout (4 meetings) | 0.042 / 0.068 | 0.082 / **0.120** / 0.192 |
| BTC + ETH arm, pooled IS (400 draws) | 0.020 / 0.045 | - / 0.345 / - |
| PH-D2-NFP-2020 (9 NFPs, 2 instruments) | 0.076 / 0.054 | 0.140 / 0.306 / 0.578 |
| REP-D2FOMC-1H-L proxy (8 meetings 2025-07 .. 2026-06, the 12 later symbols on bn1h) | 0.056 / 0.056 | 0.122 / 0.280 / 0.568 |

The ideation's realistic power for the primary was 0.35 at RR 2 with the era clause; the premise gives 0.56. Its PH power
0.20 compares with 0.31 at RR 2.

## 5. IP-1

The holdout has 4 meetings and premise power 0.12 at RR 2 (< 0.5), so a later read is registered with the block:
**REP-D2FOMC-1H-L**, the same statistic on the 8 FOMC meetings of 2027 on the lake's Bybit LAST 1h bars of 12 fixed majors
(bn1h needs a Binance refresh, the user's decision; Bybit's 1h bars are updated hourly by the lake updaters), placebo-calibrated
at 1.2, read on or after 2028-01-10; proxy power 0.28 at RR 2, 0.57 at 3. 18 sha256 pins (`d2scope.later.PINS`).

## 6. Code checks (step e)

Synthetic: QMLE equals the ratio of sums; the era clause; the amended decision (two eras significantly below their boundary
reference contradict, the raw two-below-1.0 clause alone does not); the pair rule on a toy grid; era boundaries; pins frozen.
A code-path smoke test of run.py on masked data (sentinel values, nothing saved, nothing printed) passed before this commit.
Offline tests: `tests/test_d2scope.py` (6 pass).

## 7. Seen before registering (disclosed)

Every number in the D2GATE, RELGAP and FOMCX reports, including RELGAP's FOMC 14:00 ET bar 3.16 / 5.98 / 1.73 / 1.59, its NFP
arm 0.73 / 2.01 / 1.24 / 1.28, D2GATE's 1m profile (FOMC (+30, +90] 13.9x IS, the pooled +90 .. +120 bin 1.2x, IS by year
2021 0.3x) and FOMCX's ES / NQ 15:00 bar 7.0x / 28.6x; the counts and placebo distributions above. D2GATE's 1m bins already
covered FOMC (+30, +90] in 2021-26 on Binance 1m (a different sample of the same days: disclosed as an overlap; the 15:00 bar
adds +90 .. +120 and the 1h estimator). Not seen: any FOMC-day 15:00 or 16:00 ET bar return on bn1h, any Deribit 2020
release-bar return, any 2027 bar, any D-FOMCWIN-COST count.
