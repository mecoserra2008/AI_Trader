# DESKNUM premise D-DESKNUM-P: the printed relative 4h band and the printed predicted funding, counted, reproduced and simulated before registration (2026-12-30)

- **Programme:** IDEATION-18 2026-12-30g (79b23ce), programme 4 DESKNUM part 1: AUD-XSREL-4H (primary, desk audit), AUD-FPRED-SNAP (desk audit) and the exact check D-XSREL-FIELD (section 7 row 8). Part 2 (AUD-SRZ-HOLD-BN) is not run here.
- **Charter v4.** Audit cap 0.30, prior = min(analyst / 1.5, cap): AUD-XSREL-4H 0.267, AUD-FPRED-SNAP 0.300. PS-1 counts and mechanics, PS-1(d) null simulations of the registered rules, RB-1 reproduction, IP-1 with the premise's power.
- **What was not computed.** No printed band was compared with a realised relative return inside the snapshot period, and no printed predicted or last rate was compared with a realised next settlement inside it. Realised windows were checked for presence only (both closes, a next settlement on file).
- **Code:** `src/ai_trader/research/desknum/` (common, data, premise, run, later, record), frozen at this commit. Tests: `tests/test_desknum.py` (11, offline, pass). Outputs: `data/research/desknum/premise_{a..f}.json` and `premise.json` (git-ignored, 1.2 MB). **18 / 18 checks pass.** `desknum.run` refuses to start without them (RB-1).
- **Runs:** every job under the governor (light slot, 800 MB, 1 thread). Snapshot JSONs were read one slot at a time. Nothing was downloaded. Nothing was written to research/desk, the lake, config, crates, the desk code or the xs loop. No process was touched.

## 1. What the printed band is (D-XSREL-FIELD)

| item | finding |
|---|---|
| **Source** | `rel_4h_aci80_bp` comes from **xs v3**, not v4. desk/xs.py `v3_context` reads the latest `data/journal/live_xs_v3` line known at the desk's lake time and prints each token's `rel.4h.aci_bp` rounded to 0 dp. The ideation's "xs.v4" label is the card's name, not the model's |
| **Printed = journal** | 11,435 / 11,435 printed band rows equal the journal line's `aci_bp` rounded (every printed line was found by id and as_of: 321 / 321) |
| **ACI rule** | nn.OnlineACI (Gibbs-Candes), level 80, gamma 0.005, window 500 (spec.aci). Band = [q10 - Q, q90 + Q] in standardised units, times scale_bp = sqrt(4) x the line's 1h sigma x 1e4. Q is the ceil((m + 1)(1 - alpha_t))-th smallest of the last 500 scores max(q10 - y, y - q90). After each resolved origin, alpha_t += 0.005 (0.20 - miss). Updates happen only at the non-overlapping 4h origins (00, 04, .. UTC) once their window has closed, so lines issued between origins reuse the last state |
| **Basket** | equal-weight mean of the line's present tokens (the 23 universe-L coins) with both closes, minimum 5 (xs_v3.relative_realised). The lake has 1h closes for all 23. The desk's own `rs_bp` uses a different basket (crypto_ew of the desk universe), so the run reports that basket as an arm |
| **Coins** | 21 coins print a band (the v3 universe-L coins inside the desk universe): 21 in Part A, 18 in Part B |
| **Line age** | median 35 min in both parts. Stale (> 120 min) slots: 8 of 289 (A) and 100 of 508 (B). Bands were printed for stale lines until DESKFIX-8 (2026-12-29 20:43), so B carries 1,606 stale band rows. The printed age is measured to the desk's lake time, 0.5-2.8 min (max 8.4) before xs.json's as_of; it is used as printed |
| **Window** | W0 = the slot's as_of floored to the hour. On fresh rows W0 equals the line's forecast hour S on 8,994 rows and S + 1 h on 705 (7 %), so the as-read window is the line's own window 93 % of the time |
| **Overlap** | 1.92 rows per distinct (coin, 4h window): two slots per hour print the same line. Each 4h window overlaps the next three by 3, 2 and 1 hours, so one realised hour enters up to 8 rows of a coin. The null's day-cluster design effect is **about 30** (median 27.6 in A, 31.2 in B; range 4-117). The ideation assumed 4-7 |

## 2. Counts: the ideation's parts do not exist, so the parts are amended

- **826 slots on disk** (2026-11-15 .. 12-30). 797 fall before the cut (as_of < 2026-12-30 00:00 UTC); the 29 on 12-30, and every slot after the registration commit, are never used.
- **Snapshot days: 22.** 2026-11-15 (5 slots), then 12-06 .. 12-29 with gaps (12-10, 12-14 and 12-15 have none). **The ideation's Part A (11-15 .. 12-07) holds 3 snapshot days** (54 slots). The ideation's count of 825 slots was right, but it assumed they were spread over 11-15 .. 12-30.
- **Amendment (from counts, before any outcome):** Part A = 2026-11-15 .. 12-18 (11 days, 289 slots), Part B = 12-19 .. 12-29 (11 days, 508 slots). These are the two halves of the snapshot days. Both ids use the same parts.

| | Part A | Part B |
|---|---|---|
| slots / days | 289 / 11 | 508 / 11 |
| slots with a v3 line | 289 | 408 |
| fresh band rows (scorable) | 4,514 (4,514) | 5,185 (5,185) |
| stale band rows | 130 | 1,606 |
| distinct (coin, 4h window), fresh | 2,450 | 2,596 |
| funding rows registered (adjacent last, next on file) | 17,306 | 30,355 |
| funding symbols / settlements | 141 / 2,282 | 143 / 3,726 |
| funding rows with pred = last | 5,756 | 11,128 |

## 3. The funding field

- **797 / 797 slots** carry `ann_pct_predicted` (status ok on all 47,820 rows, 189 symbols, all present in allperp/funding). The intervals are 8 h on 28,813 rows, 4 h on 16,447 and 1 h on 2,560.
- **Printed last = allperp's rate at last_ts** on 47,820 / 47,820 rows. last_ts is the settlement just before next_funding_ts on 47,661 rows (99.7 %); the registration keeps only those.
- **pred = last on 35 % of rows.** Printed pred - last: median 0, IQR -0.32 .. +0.25 bp, 5-95 % -3.8 .. +3.2 bp.
- **Ties dominate the settlements.** Before the snapshots (2026-10-01 .. 11-14, 40,149 consecutive pairs), last = next on **58 %** of pairs: most coins settle at the 0.01 % baseline. The ideation's median |last - next| is therefore 0 on all rows, and its ratio is 0 / 0. **Amendment:** the ratio is computed on informative rows, dropping triple ties (pred = last = next, both errors 0), with 0 / 0 := 1 and x / 0 := inf, and quantiles that do not interpolate (inverted CDF).

## 4. RB-1: AUDIT3's 24h relative miss, rebuilt from its frozen code

| | Part A | Part B |
|---|---|---|
| AUDIT3 published / stored | 0.297 [0.235, 0.355] (431) | 0.240 [0.195, 0.287] (354) |
| rebuilt today on AUDIT3's windows | **0.296984 [0.234597, 0.354993]**, equal to 1e-9 | **0.240113 [0.194839, 0.286867]**, equal to 1e-9 |
| rebuilt today on every window | same | 0.239437 (355): one more window, TAOUSDT at the 12-28 00 UTC origin, whose 12-29 00:00 close entered the shadow loop's kline cache after AUDIT3 ran (a catch-up, not code) |

## 5. PS-1(d): the band rule under a calibrated null, and its power

- **Design.** The real fresh rows (slots, coins, line baskets, days) are shifted back 7 .. 46 weeks, so every window lies before the snapshots (40 realisations). The null band is +- k x the coin's trailing 168 h sd of its 1h relative return x 2, with one k (1.088) for all realisations. That makes the pooled miss exactly 0.20, while each realisation's miss varies as a calibrated-on-average band's would. Other k give true misses of 0.15 .. 0.25 and bands x0.8 / x1.25.
- **The registered rule** (both parts' day-cluster 90 % intervals inside [0.15, 0.25]) **has power 0.00** at a true miss of 0.18, 0.20 or 0.22. The mean interval width is 0.10 on 11 days with a design effect of about 30, as wide as the target band itself. False contradiction under the calibrated null is 0.025. The x0.8 band is caught (contradicts) 0.375 of the time, the x1.25 band 0.325.
- **Consequence.** AUD-XSREL-4H can only end inconclusive or contradicted on the data on disk; a support is out of reach. IP-1 applies (power < 0.5).
- **IP-1 later read AUD-XSREL-4H-L.** The same statistic on the 2027-01-01 .. 03-31 snapshots, parts = halves of the snapshot days, read on or after 2027-04-07 (`desknum.later`). Proxy: 4 placebo shifts per part (44 days), 200 draws. Power **0.545 at 0.20**, 0.23 at 0.18 and 0.245 at 0.22. Boundary pass rate 0.000 at 0.15 and 0.005 at 0.25. Interval width 0.056.

| true miss | 0.15 | 0.18 | 0.20 | 0.22 | 0.25 | x0.8 | x1.25 |
|---|---|---|---|---|---|---|---|
| supports (11 days / part) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| contradicts | 0.05 | 0.025 | 0.025 | 0.05 | 0.15 | 0.375 | 0.325 |
| later read supports (44 days / part) | 0 | 0.23 | 0.545 | 0.245 | 0.005 | 0 | - |
| later read contradicts | 0.135 | 0 | 0.005 | 0.015 | 0.145 | 0.83 | - |

## 6. PS-1(d): the funding rule under null and alternative predictors

- **Design.** The pre-snapshot settlement pairs (2026-10-01 .. 11-14, 188 symbols) are split at 10-23 into two parts. Each pair enters up to 4 rows, standing in for the slots of an interval. The noise d is drawn from the symbol's real printed pred - last, which is known at the slot. 40 simulations per predictor, symbol bootstrap with B = 200.
- **copy (pred = last):** R = 1, inconclusive 40 / 40. **noise (pred = last + d, independent of next):** R 39 / 9, contradicts 40 / 40. **Oracle:** R = 0, supports 40 / 40.
- **Mechanistic alternative** (pred stays on the last print when the settlement does not move, otherwise moves a share w toward it with noise d): at w = 0.3 R is 1.06 / 1.03 (inconclusive 0.85, contradicts 0.15); at w = 0.5 R is 0.76 / 0.74 (supports 1.0); at w = 0.7 R is 0.45 / 0.44 (supports 1.0).
- **Why not the ideation's form.** A first simulation drew the noise on every row, including rows whose settlement did not move. Every partially informative predictor then contradicted, because noise on a 0 / 0 row makes |pred - next| > 0 = |last - next|. The registered statistic keeps the ideation's ratio on informative rows; the run reports the MAE ratio, the win share and all rows as arms.
- **Power** at the alternative w >= 0.5 is 1.0, so no later read is needed for AUD-FPRED-SNAP.

## 7. Fixed before registration (each before any outcome)

1. **Parts:** the two halves of the 22 snapshot days (A 11-15 .. 12-18, B 12-19 .. 12-29) replace the ideation's dates, which leave 3 days in A. MIN_DAYS = 8 per part. Snapshot cut: as_of < 2026-12-30 00:00 UTC.
2. **Band rows:** fresh lines only (printed age <= 120 min). Stale rows printed before DESKFIX-8 are an arm. The window starts at the slot's hour (as read). The line's own window, unique lines and 4h origins (SIGAUD's arms), the desk basket and the raw q10-q90 band are arms.
3. **Funding rows:** status ok, last_ts adjacent to next_funding_ts, next settlement on file (<= 2026-12-30 00:00). Informative rows only (triple ties dropped). Symbol-cluster bootstrap, B 2,000, inverted-CDF quantiles.
4. **Seen before writing (disclosed).** SIGAUD (2026-12-29) reported the v3 rel 4h ACI80 miss on each line's own window: **0.167 / 0.177 (all lines / 4h origins) in its Part A (11-15 .. 12-07) and 0.188 / 0.188 in B (12-07 .. 12-29)**, which the ideation missed ("never checked"). The as-read window equals the line's own window on 93 % of rows, so AUD-XSREL-4H is largely a re-measure of a seen number on a different sampling (slot-weighted, fresh lines only, new parts). The prior stays at the specification's 0.267; the result row carries `seen_comparator` so a calibration study can leave it out. No funding outcome was seen. READAUD audited the last print and the run-rate labels, not pred against next.
5. **Ledger:** AUD-XSREL-4H-L goes to forward_reads before not_forward (feed desk_sessions); D-DESKNUM-P, D-XSREL-FIELD, AUD-XSREL-4H and AUD-FPRED-SNAP go under not_forward.
