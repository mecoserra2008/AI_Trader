# D-KILL-1 re-run on the stop-correct WS16 trades (D-KILL-1R, 2026-12-30)

- Registered before any statistic: block DESKFIX9, commit **28a16fc** (`research/hypotheses_pending/DESKFIX9.yaml`, appended byte for byte to `research/hypotheses.yaml`). One descriptive D-id, family DESKAUD: no trial count, no DSR, no Holm / Sidak, no tier 3a. One `pooled` row with the placeholder verdict `inconclusive`; the outcome is `metrics.result = descriptive`.
- Why: TRENDCOST (premise finding 5) found that DCHK5's D-KILL-1 walked the H-WS16-15 sleeves with `trend_sleeves.stream`. That walk's 1h stop path starts at WALK_START (2025-11-27), so it checked no stop before then. Its kill-rule probabilities came from a stop-less R distribution: spec A mean +0.390 R vs +0.317 R on `er_trades`, spec B +0.351 vs +0.283.
- **Nothing was changed.** The kill rules (`agent/trend_sleeves.py:82-84`, `upper_bound` :498-516, `kill_rules` :519-540), the sleeves, the monitor and every loop were left alone. Any change is a user decision (section 4).
- Data: PKTAUD's `data/research/pktaud/er_trades.parquet` (sha256 `a2e15845...69ce`, checked at run time). Sleeves trend_zoo_ew (spec A) and trend_tsmom30 (spec B), using the trades closed by FORWARD_START: 2,170 and 2,734, the same counts as D-KILL-1. Of these, 972 and 955 are stop exits before WALK_START, which D-KILL-1's walk never saw. R = `trend_sleeves.net_r` (peg entry, base costs).
- Code: `src/ai_trader/research/deskfix9/kill.py` (run, record) and `diag_order.py` (a post-run diagnostic that was not registered; see section 3). Tests: `tests/test_deskfix9.py` (9, offline). Outputs: `data/research/deskfix9/dkill1r.json` and `diag_order.json`. Run under the governor (light slot, 800 MB, 1 thread): 72 min for 10,000 sequences.

## 1. The mean rule with D-KILL-1's own code (before / after)

This part reuses `dchk5.trend.d_kill_1` unchanged: iid bootstrap of the de-meaned R shifted to m, n 100, B 20,000, seed 20261229. P(mean of the first 100 trades < -0.30 R):

| true mean m | spec A before (stop-less) | spec A after (with stops) | spec B before | spec B after |
|---|---|---|---|---|
| +0.10 | 0.163 (normal 0.175) | **0.134** (0.159) | 0.149 (0.172) | **0.126** (0.160) |
| 0.00 | 0.260 (0.242) | 0.239 (0.227) | 0.254 (0.239) | 0.234 (0.228) |
| -0.10 | 0.363 (0.320) | 0.347 (0.309) | 0.364 (0.318) | 0.355 (0.310) |
| -0.30 | 0.561 (0.500) | 0.572 (0.500) | 0.576 (0.500) | 0.592 (0.500) |
| P(no kill \| -0.10) | 0.637 | **0.653** | 0.636 | **0.645** |
| historical mean / sd / skew | +0.390 / 4.28 / 8.8 | +0.317 / 4.01 / 9.7 | +0.351 / 4.24 / 10.5 | +0.283 / 4.02 / 11.8 |

With the stops restored, the per-trade sd falls from 4.28 to 4.01 R. That moves the iid probabilities by at most 0.03, so **under D-KILL-1's own model the correction is small**: the mean rule stays weak in both directions.

## 2. Both live rules on day-bootstrap sequences (new)

D-KILL-1's model assumes trades are iid and ignores the order in which they close. To test that, I built 1,000 sequences per (sleeve, m). Each one comes from a stationary circular bootstrap of calendar entry days, with the mean block taken from `upper_bound` (31.8 / 33.5 days). Within a drawn day, trades keep their order, time of day and holding time. R is de-meaned and shifted to m. Trades are ordered by synthetic exit time, the first 1,000 are kept, and the unchanged `trend_sleeves.kill_rules` runs on them: mean_100, then ub95 at 300 and 1,000. On top of that, `upper_bound` runs on the prefixes 400 to 900 in steps of 100, standing in for the current-count check. Monte Carlo SE is at most 0.016.

| spec A (trend_zoo_ew) | P(mean_100) | P(ub95_300) | P(ub95_1000) | **P(killed by 300)** | P(killed by 1,000) | ... with 100-step checks |
|---|---|---|---|---|---|---|
| m +0.10 | 0.592 | 0.226 | 0.098 | **0.615** | 0.631 | 0.662 |
| m 0.00 | 0.661 | 0.313 | 0.166 | 0.691 | 0.721 | 0.751 |
| m -0.10 | 0.690 | 0.352 | 0.242 | 0.715 | 0.752 (no kill 0.248) | 0.782 |
| m -0.30 | 0.775 | 0.479 | 0.388 | 0.798 | 0.835 | 0.862 |
| unshifted (+0.317) | 0.397 | 0.141 | 0.015 | 0.426 | 0.433 | 0.453 |

| spec B (trend_tsmom30) | P(mean_100) | P(ub95_300) | P(ub95_1000) | **P(killed by 300)** | P(killed by 1,000) | ... with 100-step checks |
|---|---|---|---|---|---|---|
| m +0.10 | 0.627 | 0.256 | 0.086 | **0.652** | 0.665 | 0.680 |
| m 0.00 | 0.712 | 0.318 | 0.153 | 0.737 | 0.755 | 0.782 |
| m -0.10 | 0.757 | 0.422 | 0.260 | 0.796 | 0.827 (no kill 0.173) | 0.849 |
| m -0.30 | 0.832 | 0.527 | 0.475 | 0.854 | 0.890 | 0.905 |
| unshifted (+0.283) | 0.438 | 0.104 | 0.009 | 0.465 | 0.467 | 0.480 |

Normal companion for the UB rule. It takes the day-bootstrap SE of the full-sample mean, with a variance design effect of 4.6 for A and 3.4 for B, and assumes the first k trades are a random sample. P(UB95_300 < 0) comes out as 0.032 / 0.050 / 0.074 / 0.149 for spec A at +0.10 / 0 / -0.10 / -0.30, and 0.030 / 0.050 / 0.079 / 0.173 for spec B. At k 1,000 it is 0.022 / 0.050 / 0.101 / 0.295 (A) and 0.019 / 0.050 / 0.112 / 0.358 (B). The simulated rule fires far more often than this because of the ordering effect in section 3.

**Reading.**
- **Under the rules as coded, a sleeve with a true +0.10 R edge is killed by trade 300 about 62-65 % of the time. One whose true edge equals its full history (+0.32 / +0.28 R) is killed about 43-47 % of the time.** Most of these kills come from the mean rule at 100.
- A sleeve at -0.10 R escapes a kill by trade 1,000 in 25 % (A) and 17 % (B) of sequences. The UB rule adds little after the mean rule, because most losing sequences have already been killed at 100.
- D-KILL-1 put P(kill | +0.10) at 0.16, and section 1 puts it at 0.13 once stops are restored. Those iid numbers **understate the false-kill risk by a factor of about 4**. The missing stops were the smaller error; the iid, order-free model was the larger one.

## 3. Why: the first closed trades are the quick losers (post-run diagnostic, not registered)

This was computed after the run (`diag_order.py`) to check that section 2 is not an artifact of the sequence builder.
- R rises with holding time. The correlation is 0.65 (A) and 0.62 (B). By holding-time tercile, mean R is -1.00 / -0.81 / +2.76 for A and -0.66 / -0.59 / +2.09 for B. Trend winners are held a long time, while stop-outs close fast.
- `kill_rules` orders trades by **exit**. The first 100 closed trades are therefore biased toward losers: the long winners entered in the same weeks are still open. In synthetic sequences at m +0.10, the median first-100 mean is -0.41 (A) and -0.43 (B) by exit order, against -0.18 and -0.05 by entry order. The first-1,000 mean is +0.07 for both, so the bias is mostly an early-sample effect.
- The real history shows the same effect. Taking 66 start dates every 30 days and the first 100 trades entered on or after each start, shifted to +0.10: P(mean < -0.30) is 0.42 (A) and 0.47 (B) by exit order, against 0.35 and 0.21 by entry order.
- Day clustering adds to this. The 23 coins enter on the same signal days, so the effective sample is about a quarter of the trade count (design effect 3.4-4.6). That is why even entry order fails 0.21-0.41 of the time.

The forward stream sits in exactly this position. It started empty at FORWARD_START, so its first 100 closed trades will be weighted toward early stop-outs.

## 4. Decisions (none applied)

| finding | option | who |
|---|---|---|
| The live mean rule (first 100 closed trades, mean < -0.30 R) kills a +0.10 R sleeve about 60 % of the time by trade 100, and a sleeve at its historical edge about 40 % of the time | Keep it as is, knowing this. Or evaluate it on entry cohorts: the first 100 **entered** trades, once all of them have closed. Or include open trades marked to market. Or drop it and rely on the UB95 rule. Each option changes a registered rule of H-WS16-15 (and H-WS16-17, which uses its rules by analogy) | **user** |
| The UB95 rule at 300 fires 23-26 % of the time at +0.10 under exit ordering, against about 3 % if the trades were a random sample | The same choice of cohort definition (entry cohort, or a block bootstrap of entry cohorts) | **user** |
| D-KILL-1's probabilities are cited in DCHK5 and TRENDCOST | Cite D-KILL-1R in their place. D-KILL-1's numbers fit neither the stop-correct trades nor the exit-ordered rule | desk |

Limits: the sequences resample history, so they inherit its regime mix (2019-2026) and its day clustering. A shift moves every trade's R by the same amount and leaves the hold-R link intact. Spec B had one draw in 5,000 with fewer than 1,000 trades; it was redrawn.
