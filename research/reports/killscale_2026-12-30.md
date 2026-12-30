# KILLSCALE: hold time against R by era, the trailing per-trade scale as a forecast, studentized and quarterly re-calibrated SPRTs across eras, and a calendar-time crypto kill unit (2026-12-30)

**Provenance.**
- IDEATION-16 2026-12-30e (`research/ideation/2026-12-30e_candidates.md`, 4a78624), programme 3 KILLSCALE: section 6 ids 5-6 and section 7 ids 1-3.
- Code and premise: **22108db** (`src/ai_trader/research/killscale/`; `research/reports/killscale_premise_2026-12-30.md`, 23 / 23 checks).
- Registration: **6fccf8b** (block `research/hypotheses_pending/KILLSCALE.yaml`, appended byte for byte to `research/hypotheses.yaml`). It came before any statistic of these ids and before any 2027 data.
- Ledger entry for OSA-RSD-ROLL-L: **e8a2936**. RISKDEC (registered in the same commit): **7cdf121**, `research/reports/riskdec_2026-12-30.md`. Results, this report and the record code: the commit that adds this file.
- Ids:
  - Two measured claims: MEC-HOLDR-XR (mechanical, prior 0.260) and OSA-RSD-ROLL (own structural, prior 0.200).
  - One later read: OSA-RSD-ROLL-L (read on or after 2027-09-01).
  - Four descriptive D-ids, family DESKAUD: D-KILLSCALE-P, D-SPRT-STUD, D-SPRT-ROLLC and D-KILL-CRYDAY. Each has one `pooled` row with the placeholder verdict `inconclusive`; the outcome is `metrics.result = descriptive`. They carry no prior, no trial count and no tier 3a.
- Trial counts for context (origin, as of 2026-12-30): `ledger.n_trials('FORECAST')` 1,599, PROGRAM 13,929. tier3a is false everywhere (tier3a_eligible false). Neither claim survived strictly, so no Sidak reading is needed.
- **Nothing was changed.** The kill rules (`agent/trend_sleeves.py`), BOOK_V1's K1 / K2, `config/`, the crates, the engine, every desk loop and every live file were all read only.
- Every job ran under the governor (light slot, `--mb 1200`, 1 thread). Outputs are in `data/research/killscale/` (4.1 MB; under the 30 MB budget). Tests: `tests/test_killscale.py` (13, offline). Nothing was downloaded, no exchange was called, and nothing was written to `data/lake`.
- **Every option below is the user's decision.**

## Plain-language summary

1. **The trend sleeves' winners are the long-held trades in every era, and the stop-outs close first.**
   - MEC-HOLDR-XR: Spearman(hold time, R) is 0.79-0.84 for spec A in all four eras. Spec B's rank relation is weaker (0.32-0.46): it passes in 2023-24 and 2025-26H1 but not in 2021-22 or the holdout.
   - The registered verdict is inconclusive in both segments.
   - The mechanism is the same everywhere: stop exits carry no hold-time gradient, while signal exits carry all of it. Exit-ordered kill rules stay biased toward early kills in every regime seen.
2. **The per-trade variance of R cannot be forecast one quarter ahead.**
   - OSA-RSD-ROLL: the trailing year's variance misses the next quarter's by a factor of about 4 in 2022-23 and about 0.6 in 2024-26H1. In the holdout it misses by about 2.5 (contradicts on spec A).
   - One long winner sets a quarter's variance and then inflates the forecast for a year.
   - The trade rate is forecastable (within 6-13 %); the variance is not.
3. **Dividing the SPRT by a running scale does not fix the era transfer and halves its power.**
   - D-SPRT-STUD: calibrated on 2020-23 and read on 2023-26, the studentized statistic still kills a working sleeve 32-41 % of the time (fixed c: 35-39 %). At its own 10 % it catches a -0.30 sleeve only 30-37 % of the time (fixed c: 70-76 %).
   - The scale it divides by is estimated from the quick stop-outs, so it is smallest exactly when the path is most negative.
4. **Re-setting c each quarter from the trailing year is worse than a fixed c.**
   - D-SPRT-ROLLC: 25-26 % false kills on average (up to 70-95 % in bad quarters), against 11-15 % for KILLMON's whole-sample c.
5. **A calendar-time, vol-scaled daily unit makes the kill rules close to era-stable.**
   - D-KILL-CRYDAY: CUSUM, SPRT and group-sequential rules on each sleeve's daily marked P&L over its trailing vol hold 9-11 % false kills across eras on spec A and 6-17 % on spec B (trade-count SPRT: 0.2-39 %).
   - Their thresholds move 2-19 % between eras instead of doubling.
   - They catch a -0.30 R sleeve 50-67 % of the time within 3 years and 73-90 % within 5, but at most 25 % within a year.
6. **No rule gives a fast kill decision.** As in KILLMON and KILLFUT, every calibrated rule needs 2-3 years to separate a working sleeve from a losing one.

## Decision-ready table: the H-WS16 kill-rule version (user; nothing applied)

| option | false kills at +0.10 R (own era; across eras) | power at -0.30 R | time | what it rests on |
|---|---|---|---|---|
| (1) live H-WS16-15 rule (first 100 closed < -0.30, then UB95) | 0.63-0.67 | 0.84-0.89 | median 3-4 months | KILLMON; exit order biased in every era (MEC-HOLDR-XR) |
| (2) trade-count SPRT, fixed c (KILLMON whole sample) | 0.10 own; 0.17-0.21 under 2023-26; 0.11-0.15 averaged over yearly reads | 0.70-0.76 | median 1-1.5 years | KILLFUT D-SPRT-XREG; this report section 4 |
| (3) studentized SPRT (scale from the sleeve's trades) | 0.10 own; 0.32-0.41 A -> B | **0.30-0.37** | kills mostly in the first months | section 3: **not recommended** |
| (4) SPRT with c re-set each quarter from the trailing year | 0.25-0.26 average, worst quarter 0.70-0.95 | 0.64-0.77 | | section 4: **not recommended** |
| **(5) calendar-time vol-scaled daily unit (CUSUM / SPRT / GS)** | **0.09-0.10 own; 0.06-0.17 across eras** | **0.50-0.67 in 3 years, 0.73-0.90 in 5** | 1 year 0.10-0.25 | section 5; the same unit as K1 FUT (KILLFUT), so one kill design could serve crypto, futures and the book |
| (6) UB95 only (d) | 0.20-0.21 | 0.55-0.56 | nothing inside 10 months | KILLMON |

**What the numbers favour.**
- If the kill rule must keep its stated false-kill rate when the market changes, (5) is the only design tested so far that does. Options (3) and (4) are worse than the fixed c they were meant to fix.
- If a trade-count rule is kept, a long-sample fixed c (2) is better than any recalibration from a short window. Its false-kill rate then varies by regime (about 0.02-0.21 per era).
- Any change to the registered H-WS16 rule is a new version and starts a new track record.
- **Neither (2) nor (5) can make a kill decision inside a year.**

## 1. MEC-HOLDR-XR: does trend R rise with holding time in every era?

Spearman(hold_h, R) on er_fund's WS16 trades by entry era. The interval is a week-cluster bootstrap with B 2,000. A cell passes iff rho >= 0.40 and lb90 > 0.30.

| spec / era | trades (weeks) | **rho** | lb90 | 90 % interval | passes |
|---|---|---|---|---|---|
| A 2021-22 | 564 (92) | **0.81** | 0.78 | 0.77-0.85 | yes |
| A 2023-24 | 782 (98) | **0.80** | 0.76 | 0.75-0.84 | yes |
| A 2025-26H1 | 677 (74) | **0.79** | 0.74 | 0.72-0.84 | yes |
| A HO | 157 (22) | **0.84** | 0.76 | 0.74-0.89 | yes |
| B 2021-22 | 703 (91) | **0.37** | 0.27 | 0.25-0.48 | no |
| B 2023-24 | 951 (95) | **0.46** | 0.40 | 0.38-0.54 | yes |
| B 2025-26H1 | 884 (74) | **0.41** | 0.33 | 0.30-0.50 | yes |
| B HO | 187 (21) | **0.32** | 0.20 | 0.17-0.46 | no |

**Verdict: llm_in_sample inconclusive, clean_holdout inconclusive.**
- Spec B fails in 2021-22 and in the holdout.
- No cell's interval lies wholly below 0.40, so neither row contradicts.

**Reading.**
- **Spec A (trend_zoo_ew): R rises steeply with holding time in every regime** (rho 0.79-0.84, Kendall 0.60-0.66).
- **Spec B (trend_tsmom30): the rank relation is about half as strong** (rho 0.32-0.46, Kendall 0.22-0.32). Its Pearson value (0.62, D-KILL-1R) is driven by a few long winners.
- Both sleeves show the same split by exit type:
  - Within stop exits, R is unrelated to holding time (rho -0.06 to +0.19).
  - Within signal exits it is strong (A 0.84-0.90, B 0.68-0.78).
  - Stop exits are 51-57 % of A's trades and 42-53 % of B's.
- The exit-order bias that made the live H-WS16 rule kill working sleeves comes from the stop-outs closing first. That holds in every era for both sleeves, more strongly for A.
- **For the kill rule:** an exit-ordered rule is biased toward early kills in every regime seen, so entry-cohort or marked variants stay preferable. On spec B the rank effect is weaker but present in every cell (lb90 0.17-0.40).
- R_fund in place of R changes no cell by more than 0.05.

## 2. OSA-RSD-ROLL: does the trailing year's per-trade variance forecast the next quarter's?

L = ln(sum of the quarter's squared deviations / sum of (n - 1) x the trailing-365-day variance), pooled over the era's quarters. The interval is a two-stage cluster bootstrap over quarters and entry days. The band is [ln 0.8, ln 1.25] = [-0.22, +0.22].

| spec / era | quarters (trades) | **L** (ratio) | 90 % interval | verdict cell |
|---|---|---|---|---|
| A 2022-23 | 8 (721) | **+1.40** (4.1x) | -0.30 to +2.32 | neither inside nor outside |
| A 2024-26H1 | 10 (1,108) | **-0.55** (0.58x) | -2.01 to +0.35 | neither |
| B 2022-23 | 8 (919) | **+1.43** (4.2x) | -0.27 to +2.33 | neither |
| B 2024-26H1 | 10 (1,430) | **-0.42** (0.65x) | -1.64 to +0.42 | neither |
| A HO (amended rule) | 2 (157) | **+0.95** (2.6x) | simulated range -0.97 to +0.66 | **outside band and range: contradicts** |
| B HO (amended rule) | 2 (187) | **+0.94** (2.5x) | simulated range -1.37 to +1.16 | outside band, inside range |

**Verdict: llm_in_sample inconclusive, clean_holdout contradicts.**
- The ideation's band rule on the HO cells (reported, no weight) also contradicts: A's interval is 0.31-1.34.
- MSLE(trailing) < MSLE(expanding) holds in IS for both specs (2.80 vs 3.17 for A, 2.77 vs 3.53 for B) and in HO (0.80 vs 1.16). The trailing window is the better of two poor forecasts.

**Reading.**
- **The per-trade variance of net R is not forecastable one quarter ahead.** The quarterly realised sd of R ranges from 0.9 to 11.1 R.
  - A single long trend winner sets a quarter's variance: 2023Q4 at 11.1 (A) and 7.6 (B), 2024Q4 at 9.2.
  - That winner then sits in the trailing window for four quarters and inflates the forecast. Spec A's forecast sd was 4.7-6.3 through 2024Q2-2025Q4, against realised 1.4-2.6 (except 2024Q4, 9.2).
  - The squared log errors average 2.8 per quarter, a typical miss of a factor of 5 in variance.
- **The entry rate is forecastable; the design effect is roughly forecastable.**
  - Trailing-year entry rate against the next quarter: log ratio +0.06 to +0.13 in IS (MSLE 0.04-0.24).
  - Design effect: -0.15 to +0.12.
  - Both miss in the holdout (rate -0.33 / -0.50, lower activity in H2 2026).
- **Robust variants help but do not rescue it.**
  - R winsorised at the full sample's 1 / 99 % gives L +0.42 / +0.37 (2022-23) and -0.25 / -0.19 (2024-26H1). L is about 70 % smaller in magnitude, but the intervals are still 1.0-1.2 wide.
  - A 180-day window is no better: it does not beat the expanding variance.
- **For a self-scaling SPRT this has two consequences.**
  - A scale estimated from recent per-trade variance will swing by factors of 2-5 from quarter to quarter.
  - A statistic that divides by it inherits that noise, unless the scale is robust (winsorised, MAD-type) and long-window. D-SPRT-STUD measures what that does to the false-kill rate.
- **The holdout contradiction is the expected direction.** A's two holdout quarters (sd 3.1-3.3 R) and B's 2026Q3 (3.8) held long winners after a quiet trailing year (forecast sd 1.7-2.3).
- Caveats:
  - 2026Q4 is censored: 49 / 46 trades, with late entries still open at er_fund's build.
  - The amended rule's premise false-contradiction rate was 0.12-0.18. This is one contradiction on a rule with that error rate.

## 3. D-SPRT-STUD: does a studentized sequential statistic hold its false-kill rate across eras?

**Design.** D-SPRT-XREG's sequences were rebuilt exactly (RB-1 inside the run: every pooled path's max(-S) and both era c equal KILLMON / KILLFUT).
- 1,000 per sleeve, pool and m. Horizon: the 1,000th trade.
- Each path re-estimates its scale every 7 days from its own closed trades (at least 50): s = sd of net R, deff = max(1, the entry-day design effect).
- Statistics:
  - **Z** = S / (s sqrt(N deff)), the studentized statistic (primary).
  - **Y** = S / (s sqrt(deff)), the SPRT shape in sd units (arm).
  - The fixed-c SPRT on the same paths, for comparison.
- Each boundary is set at 10 % false kills (m +0.10) on one pool and read on another. 'A -> B' = calibrated on 2020-04 .. 2023-06, read on 2023-07 .. 2026-06.

**P(kill) by the 1,000th trade, spec A / spec B:**

| statistic | calibrated -> read | false kill (+0.10) | kill at 0 | **power (-0.30)** | power within 365 days |
|---|---|---|---|---|---|
| fixed-c SPRT (D-SPRT-XREG) | own pool | 0.10 / 0.10 | 0.20-0.27 / 0.23-0.30 | **0.70 / 0.76** (pooled) | (KILLFUT: 0.17 / 0.37) |
| | A -> B | **0.39 / 0.35** | 0.56 / 0.52 | 0.84 / 0.88 | |
| | B -> A | 0.003 / 0.002 | 0.03 / 0.04 | 0.47 / 0.62 | |
| | pooled -> B | 0.21 / 0.17 | 0.33 / 0.32 | 0.73 / 0.77 | |
| **Z expanding** (b 10.1 / 9.1 pooled; A 7.1 / 5.1; B 13.4 / 11.9) | own pool | 0.10 / 0.10 | 0.16 / 0.15 | **0.30 / 0.37** (pooled) | 0.28 / 0.35 |
| | A -> B | **0.32 / 0.41** | 0.40 / 0.49 | 0.61 / 0.69 | 0.57 / 0.66 |
| | B -> A | 0.02 / 0.02 | 0.04 / 0.02 | 0.11 / 0.06 | 0.10 / 0.05 |
| | pooled -> B | 0.19 / 0.19 | 0.23 / 0.25 | 0.43 / 0.42 | 0.40 / 0.41 |
| Z trailing 365 days | A -> B / B -> A | 0.30 / 0.41; 0.02 / 0.02 | | pooled 0.34 / 0.39 | |
| **Y expanding** (scaled SPRT) | own pool | 0.10 / 0.10 | 0.18 / 0.18 | 0.43 / 0.51 (pooled) | 0.23 / 0.35 |
| | A -> B | 0.29 / 0.32 | 0.38 / 0.46 | 0.65 / 0.71 | |
| | B -> A | 0.02 / 0.01 | 0.04 / 0.03 | 0.24 / 0.28 | |
| Y trailing 365 days | A -> B / B -> A | 0.25 / 0.31; 0.03 / 0.01 | | pooled 0.51 / 0.55 | |

**Scale-error map** (Z expanding, pooled boundary, false kill at +0.10 when the scale is misestimated by the factor shown; A / B):

| scale x | 0.75 | 0.80 | 0.90 | 1.00 | 1.10 | 1.25 |
|---|---|---|---|---|---|---|
| read on pooled | 0.21 / 0.21 | 0.17 / 0.19 | 0.13 / 0.14 | 0.10 / 0.10 | 0.08 / 0.08 | 0.06 / 0.05 |
| read on era B | 0.29 / 0.32 | 0.26 / 0.29 | 0.21 / 0.24 | 0.19 / 0.19 | 0.16 / 0.15 | 0.12 / 0.11 |

**Reading.**
- **Self-scaling as specified does not fix the era transfer.**
  - Calibrated on era A and read on era B, Z still kills a working sleeve 32-41 % of the time (fixed c: 35-39 %). The scaled-SPRT arm Y: 25-32 %.
  - In the other direction all versions almost never misfire and lose most of their power (Z: 0.06-0.11 at -0.30).
- **It also costs most of the power.** At a 10 % false-kill rate on its own pool, Z catches a -0.30 sleeve 30-37 % of the time, against 70-76 % for the fixed-c SPRT. Y catches 43-55 %.
- **Why it fails: the scale is estimated from the quick stop-outs.**
  - The boundaries come out at 5-13 standard errors, not 1.5-2: the minimum of Z sits in the first months.
  - Most kills happen within 181 days (Z: 0.26 of 0.30 pooled power at -0.30 for A).
  - The first 50-100 closed trades are mostly stop-outs at about -1 R, with a small sd (MEC-HOLDR-XR: stop exits carry no hold-time gradient; signal exits carry the winners). So s is small exactly when S is most negative, and dividing by it magnifies the early, biased part of the path.
  - The known-scale null in the premise did transfer (0.128 / 0.079). The failure is specific to scale estimated from an exit-ordered, heavy-tailed trade stream.
- **The trailing 365-day scale is no better than the expanding one** (OSA-RSD-ROLL: the trailing variance mis-forecasts the next quarter by factors of 2-5).
- **The scale-error map gives the cost break-even the ideation asked for.** A 20-25 % under-estimate of the scale raises a 10 % false-kill rate to 17-21 %. In era-B conditions with the pooled boundary, it reaches 26-32 %.

## 4. D-SPRT-ROLLC: does re-setting c each quarter from the trailing year fix the transfer?

**Design.** 17 quarter starts from 2021-07 to 2025-07.
- c_q is the 10 % c from 500 sequences built on the trades entered in the trailing 365 days and closed before q.
- Each c is read on 500 sequences per m, built on the trades of the following 365 days. That is the condition the c will actually face.
- The same read paths score the expanding-history c, KILLMON's whole-sample c (249.5 / 206.4 R) and KILLFUT's era c.

**Mean over quarters (range), spec A / spec B:**

| c used | false kill at +0.10 | kill at 0 | power at -0.30 (min) |
|---|---|---|---|
| **c_q, trailing 365 days** | **0.25 (0.00-0.70) / 0.26 (0.00-0.95)** | 0.34 / 0.36 | 0.64 (0.10) / 0.77 (0.14) |
| c, expanding history | 0.23 (0.00-0.64) / 0.16 (0.00-0.52) | 0.33 / 0.27 | 0.71 (0.30) / 0.74 (0.14) |
| **KILLMON whole-sample c (fixed)** | **0.15 (0.00-0.42) / 0.11 (0.00-0.36)** | 0.22 / 0.23 | 0.68 (0.60) / 0.78 (0.72) |
| KILLFUT era A c (fixed) | 0.27 / 0.26 | 0.39 / 0.42 | 0.85 / 0.91 |
| KILLFUT era B c (fixed) | 0.10 / 0.07 | 0.15 / 0.16 | 0.53 / 0.67 |

- By era of the read (quarters starting by 2023-04 / from 2023-07): the trailing c misfires 0.33 / 0.18 on spec A and 0.26 / 0.27 on spec B. The whole-sample c misfires 0.11 / 0.19 and 0.09 / 0.13.
- **c_q swings.**
  - Spec A's trailing c runs 370 -> 43 R (2021-07 -> 2022-01), 105 -> 474 R (2023-01 -> 2024-07), then 349 R. Spec B's runs 473 -> 35 -> 375 -> 255 R.
  - Four quarters apart, the ratio ranges from 0.17 to 16.
  - The trailing c sits a factor of about 2.4 from the read window's own c on average (mean |log ratio| 0.86-0.89).

**Reading.**
- **Re-calibrating each quarter from the trailing year makes the SPRT worse, not better.**
  - It misfires on a quarter of working sleeves on average and on up to 70-95 % in the worst quarters.
  - A fixed whole-sample c misfires 11-15 % on average (worst 36-42 %), with about the same power.
- **The reason is OSA-RSD-ROLL's.**
  - The 10 % c is set by the dispersion of a year's trades, and that dispersion is driven by a handful of long winners. A trailing year that holds one sets c far too high for the next year; one that holds none sets it far too low.
  - Trade rate and design effect are more stable (section 2) but do not dominate c.
- **A one-year window is too short to calibrate a trend SPRT.** The longer the calibration sample, the closer c gets to the read conditions on average. The whole-sample c beats the expanding one, which beats the trailing one. None removes the regime dependence.

## 5. D-KILL-CRYDAY: does a calendar-time, vol-scaled daily unit make the crypto kill rules era-stable?

**Unit.**
- Each sleeve's real-calendar marked P&L in R: closed trades at net R, open trades at KILLMON's daily marks.
- Divided by its trailing 90-day sd, lagged one day.
- 2,168 / 2,154 days (2020-07 .. 2026-06). Unit Sharpe 1.19 / 1.20, lag-1 autocorrelation 0.005 / -0.001.

**Sharpe grid.** The per-trade edge is mapped to the unit through the pro-rata accrual of an R shift. +0.10 R per trade = Sharpe 0.21 (A) / 0.25 (B); -0.30 R = -0.63 / -0.76. By era: A 0.20 / 0.23, B 0.22 / 0.29 for +0.10 R.

**Design.** killfut.fut's CUSUM, SPRT and yearly group-sequential rules, calibrated to 10 % false kills within 3 years at +0.10 R, on 5-year paths.
- 20,000 paths for the full sample and 10,000 per era cell.
- Thresholds come from the full sample, era A (2020-07 .. 2023-06) and era B (2023-07 .. 2026-06), and are read on every shape.

**Thresholds** (CUSUM h / SPRT c / GS b): A full 48.0 / 36.9 / 1.27, era A 47.2 / 35.8 / 1.24, era B 48.3 / 36.5 / 1.28. B full 47.3 / 35.0 / 1.31, era A 44.4 / 31.8 / 1.20, era B 50.2 / 37.8 / 1.42. **The SPRT c moves 2 % (A) and 19 % (B) between eras, against 97 % / 95 % for the trade-count SPRT (D-SPRT-XREG).**

**P(kill within 3 years) / within 5 years, spec A / spec B:**

| thresholds -> shape | rule | false kill at +0.10 R | kill at 0 | **kill at -0.30 R** | kill at -0.30 within 1 year |
|---|---|---|---|---|---|
| full -> full | SPRT | 0.09 / 0.10 (5 y 0.14 / 0.14) | 0.17 / 0.20 | **0.55 / 0.63** (5 y 0.73 / 0.79) | 0.10 / 0.16 |
| full -> full | CUSUM / GS | 0.10 / 0.10; 0.09 / 0.10 | 0.19-0.20 / 0.17-0.19 | 0.59 / 0.67; 0.50 / 0.59 | |
| **A -> B** | SPRT | **0.10 / 0.15** | 0.20 / 0.27 | 0.57 / 0.69 | 0.11 / 0.25 |
| **B -> A** | SPRT | **0.09 / 0.06** | 0.17 / 0.13 | 0.54 / 0.57 | 0.11 / 0.10 |
| A -> B | CUSUM / GS | 0.11 / 0.17; 0.11 / 0.15 | | 0.62 / 0.75; 0.52 / 0.63 | |
| B -> A | CUSUM / GS | 0.09 / 0.05; 0.09 / 0.07 | | 0.57 / 0.58; 0.50 / 0.52 | |
| full -> B / full -> A | SPRT | 0.10 / 0.13; 0.08 / 0.08 | | 0.55 / 0.65; 0.54 / 0.61 | |
| rolling 365-day mean < 0 | daily | **0.97 / 0.97** | 0.98-0.99 | 1.00 | |

**Arm: the edge mapping.** Each era is read at its own S(+0.10 R) with the other era's thresholds; this is a +0.10 R sleeve in era B judged by era A's calendar thresholds.
- Spec A: A -> B false kills 0.09-0.10, B -> A 0.10-0.11.
- Spec B: A -> B 0.13-0.15, B -> A 0.07-0.08.
- Power at the era's own S(-0.30 R): 0.48-0.78.

**Reading.**
- **The calendar-time, vol-scaled unit makes the kill rules close to era-stable.**
  - Calibrated on either era and read on the other, the SPRT misfires 6-15 %, against 0.2-39 % for the trade-count SPRT on the same trades.
  - Spec A is almost exactly stable (9-11 %). Spec B drifts to 13-17 % when 2020-23 thresholds meet 2023-26 conditions: its own era-B calibration needs a wider c (37.8 against 31.8 in sd units), so the era's path shape (tails, clustering) still moves it.
  - The vol scaling absorbs the dispersion change, and the daily clock absorbs the rate change.
- **Power is comparable to the trade-count SPRT's (0.70-0.76 by the 1,000th trade, a median 2.4-3.0 years) though a little lower within 3 years.** The calibrated rules catch a -0.30 R sleeve 50-67 % of the time within 3 years and 73-90 % within 5; within one year 10-25 %. The best is CUSUM (0.59 / 0.67); GS is the weakest (0.50 / 0.59).
- **Rolling 1-year mean < 0 is not a kill rule here either** (97 % false kills within 3 years), as on the futures sleeve and the book.
- **What remains regime-dependent is the meaning of 'working'.**
  - The same +0.10 R per trade is Sharpe 0.20 in era A and 0.23-0.29 in era B, because the sleeves trade more often.
  - A calendar rule calibrated at a fixed Sharpe is therefore slightly stricter on a fixed per-trade edge in a busy era. The edge-mapping arm shows the effect is at most 5 points.

## 6. Records, mistakes and deviations

**Rows recorded:**
- D-KILLSCALE-P, D-SPRT-STUD, D-SPRT-ROLLC and D-KILL-CRYDAY: pooled, descriptive.
- MEC-HOLDR-XR: llm_in_sample inconclusive, clean_holdout inconclusive.
- OSA-RSD-ROLL: llm_in_sample inconclusive, clean_holdout **contradicts**.
- OSA-RSD-ROLL-L reads on or after 2027-09-01. Its premise power to support is 0.01-0.02, and it contradicts a correct forecast 0.12-0.18 of the time, so it mostly reads the 2027 L estimate.

**Mistakes and deviations:**
- **Premise (before registration).**
  - A reproduction check compared 25 paths against a 1,000-path batch, and the random stream depends on the batch size. The check was replaced by the full comparison, which is exact.
  - OSA-RSD-ROLL's holdout rule was changed twice after its PS-1(d) null simulation showed that the ideation's band rule contradicts a correct forecast about half the time on two quarters. Both are disclosed in `research/reports/killscale_premise_2026-12-30.md`. The ideation's band rule on the HO cells is reported beside the registered one: it also contradicts.
- **The ideation's power figures do not hold for OSA-RSD-ROLL** (0.30 stated, 0.00 to support). The ideation's 'pooled rho 0.62-0.65' for MEC-HOLDR-XR was a Pearson value. The Spearman values here are higher for spec A and lower for spec B.
- **D-SPRT-ROLLC's first two quarters** calibrate on only 53-87 closed trades (2021-07, 2021-10). Leaving them out does not change the conclusion: the trailing c misfires on average in both eras.
- **D-KILL-CRYDAY's marked sum** uses KILLMON's trade set (closed by FORWARD_START). The few trades entered by 2026-06-30 and still open at 2026-11-27 are absent from the last days of the unit.
- Nothing was changed outside `src/ai_trader/research/killscale/`, `tests/test_killscale.py`, the reports, the registry append, the ledger entry, the results and the diary. No process was started or stopped except the governor's own jobs.
