# TSTOPBY premise (D-TSTOPBY-P): the Bybit-only stream and TSTOPX's cells reproduce, EDGE20's single-proxy overlay lines are miscalibrated on sparse real-noise worlds, and the registered lines are the widest across proxies and null families

IDEATION-22 2027-01-02a (commit f450e59), programme 5 TSTOPBY; charter v4.

- **Status.** Premise, committed alone, before registration and before any TSTOPBY statistic (no l - w, no sign or share of R at a mark, no overlay D was computed).
- **Stream.** BYSTREAM's frozen stream (D-BYSTREAM-P, result 80a83ab; data/research/bystream/stream.parquet, sha256 cc24e2850ee84d56), read through `bystream.common.gate()` and `read_stream()`.
- **Code.** src/ai_trader/research/tstopby/ (`common`, `premise`, `run`, `later`). `run.py` and `later.py` are frozen at this commit. Tests: tests/test_tstopby.py (7, offline, synthetic streams only).
- **Outputs.** data/research/tstopby/premise*.json (1.2 MB).
- **How it ran.** Every job ran under the governor (light slot, --mb 1000, 1 thread). Nothing was downloaded. No lake, config, crate, desk code, scripts/ops, frozen code, engine, gate, loop or process was touched.
- **One regime.** Bybit-only entries run 2025-02 .. 2026-06 (by1h starts 2024-12-01); HO 2026-07-01 .. 2026-12-28. IS is one cell; no cross-regime claim.

## 1. Checks (11 / 11 pass)

| check | result |
|---|---|
| RB-1 (i): D-BYSTREAM-P's stored counts from the stream | trades 9,371 / 2,375, closed 9,253 / 2,140, open at the end 118 / 235, held past 72 h 6,078 / 1,467 (IS / HO): exact |
| RB-1 (ii): TSTOP's by cells via `tstop.core.cell_sample` | winners 2,402 / 669, closed winners 2,300 / 459, losers 6,953 / 1,681, open 118 / 235, added by rule 102 / 210: exact |
| RB-1 (iii): stored time-stop columns from frozen code | six coins re-walked (`captrue.data.coin_stream` -> `tstop.core.walk_symbol` -> `edge20.book.time_stop_r`): 83 trades, entry / exit / net R / every mark and flag equal, max difference 0 |
| RB-1 (iv): TSTOPX's universe-L cells from frozen code | `tstopx.run.mec` / `cond` on `edge20.book`'s walk: l, w, l - w, n, winners, losers per era; OVL-TSTOPCOND-WS16's D and t and its R < -0.5 arm; EDGE20's 1,200 h arm D: max difference 1.4e-16; verdict inconclusive / inconclusive as stored |
| ledger labels | `ledger.family_of`: DESKAUD -> FORECAST (1,731), TRISK -> TREND_OVERLAY (168); PROGRAM 14,078 |
| inputs finite | signal R, and the 72 h / 1,200 h marks wherever they fired |
| MEC sample >= 200 with >= 50 winners per segment | 5,967 (2,300 winners) / 1,247 (459) |
| MEC shift worlds exist | admissible shifts >= 15 in every world (IS 4,000+, HO 320+) |
| MEC lines verified out of design (B 60, p 0.5) | false pass 0.026 / 0.050, contra 0.039 / 0.015 (with the 0.20 floor: 0 / 0) |
| overlay registered lines calibrated | false pass / contra <= 5 % on every proxy and skew |
| the backstop acts on trades | IS 386 trades held past 1,200 h |

## 2. Counts (no R, no sign at a mark)

| | IS | HO |
|---|---|---|
| trades (closed / open at the data end) | 9,371 (9,253 / 118) | 2,375 (2,140 / 235) |
| closed trades still open at the 72 h mark (MEC sample) | 5,967 | 1,247 |
| winners / losers among them | 2,300 / 3,667 | 459 / 788 |
| closed before the mark (all losers) | 3,286 | 893 |
| open-at-end trades past the 72 h mark | 111 | 220 |
| trades held past 1,200 h (closed / open) | 378 / 8 | 52 / 112 |
| 30-day entry blocks | 18 | 6 |

Every closed IS winner was still open at 72 h (2,300 of 2,300). **Open trades are mostly on coins whose data ended:** of the 118 IS trades open at the data end, only 8 are older than 1,200 h (elapsed median 377 h). Their 'end' is the coin's last by1h bar (delisting or a stale file), not 2026-12-28.

## 3. MEC-TSTOP-R72SIGN-BY: TSTOPX's construction reused (PS-1(d))

**Statistic.** l - w = share of eventual losers under water at the 72 h mark minus share of eventual winners under water there.

- The sample is closed trades still open at the mark (TSTOPX's population).
- pass iff l - w > max(0.20, hi); contra iff l - w < lo.

**Nulls.** The worlds use ranks only (no location).

- The outcome labels stay on the real trades.
- The u-scores are `tstop.core.rank_scores` of the mark's open R.
- Shift family (TSTOPX's): u-scores re-paired by a circular shift in entry order. B is 30 or 90 days; p is 0.3, 0.5 or 0.7, with the real share masked. 2,000 worlds each.
- Check family (new): u-scores permuted among trades entered in the same 30-day block. 1,000 worlds per p.

| segment | shift-only lines (hi / lo) | shift lines on block-permutation worlds, worst false pass | registered (widest over both) | B 60 check | naive z at 0.05 (false pass / contra, shift worlds) |
|---|---|---|---|---|---|
| IS | 0.0588 / -0.0645 | 0.019 | 0.0588 / -0.0645 | 0.026 / 0.039 | 0.235 / 0.311 |
| HO | 0.0563 / -0.0713 | **0.051** (p 0.3) | 0.0574 / -0.0713 | 0.050 / 0.015 | 0.045 / 0.178 |

**Findings.**

- The naive two-proportion z test is badly liberal in IS: it falsely passes 23.5 % and falsely contradicts 31 % on shift worlds, because it ignores same-day and serial dependence. It is not used.
- The block-permutation worlds are not centred on 0: the naive z passes 82 % of them in IS. Months in which trades end as losers are also months in which they sit under water at 72 h. This market-timing component of l - w is about 0.03, well inside the shift lines and the 0.20 floor.
- The shift lines falsely pass 5.1 % on HO permutation worlds (p 0.3), at the size limit. The registered lines are therefore the widest over both families.
- **The 0.20 floor binds everywhere.**

**Power** (planted (p_loser, p_winner), the smaller over B 30 / 90):

| true l - w | 0.20 | 0.30 (pre-stated) | 0.40 |
|---|---|---|---|
| IS | 0.48 | 1.00 | 1.00 |
| HO | 0.32 | 1.00 | 1.00 |

**IP-1.** HO power at the pre-stated 0.30 is 1.00 (>= 0.5), so no later read is required for MEC.

## 4. Overlays: EDGE20 / TSTOPX's studentized t, with the real design's sparse noise (PS-1(d))

**Population (amendment, disclosed).** Every trade entered in the segment.

- Trades open at the data end are included, with the last close's mark (`m2m_r`, taker exit, config costs) as their signal R.
- The parents (EDGE20, TSTOPX) used closed trades only. On this stream the open trades include the longest holds, and a backstop or a deep stop acts on exactly those (HO: 112 of 164 trades held past 1,200 h are still open).
- Closed trades only is an arm.

**Statistic.** D = mean per trade of R(overlay) - R(signal), with t = D / se (linearised CR1 over 30-day entry blocks).

- **OVL-TSTOPDEEP-BY.** R(deep) = the 72 h mark's R when open net R < -0.5 there, else the signal R. pass iff D > 0 and t > hi; contra iff D < 0 and t < lo.
- **OVL-BACKSTOP50-BY.** R(backstop) = the 1,200 h mark's R when the trade is open there, else the signal R. Non-inferiority at -0.05 R per trade: pass iff D > -0.05 and (D + 0.05) / se > hi; contra iff D < 0 and D / se < lo.

**Nulls.** Real-noise worlds of both skews (`edge20.common.boot_worlds`, 1,000 block resamples). Each proxy is the signal R centred on its subset and zero elsewhere; the block weights are all trades.

- p1: all trades (EDGE20's single proxy).
- p2: the trades open at the 72 h mark (where the deep stop acts).
- p3: the trades held past 1,200 h (where the backstop acts).

| segment | overlay | p1-only lines (EDGE20) | p1 lines on the sparse proxy (false pass / contra, left / right) | registered (widest) |
|---|---|---|---|---|
| IS | DEEP | 1.828 / -1.807 | p2: 0.059 / 0.035, 0.036 / **0.069** | **1.966 / -2.048** |
| IS | BACKSTOP | 1.828 / -1.807 | p3: **0.094** / 0.031, 0.024 / **0.100** | **2.278 / -2.688** |
| HO | DEEP | 3.032 / -3.241 | p2: **0.076** / 0.011, 0.012 / **0.071** | **4.286 / -4.286** |
| HO | BACKSTOP | 3.032 / -3.241 | p3: 0.024 / 0.013, 0.015 / 0.015 | 3.032 / -3.241 |

**Findings.**

- **Rule fix before registration.** EDGE20's single-proxy lines falsely pass or contradict up to 7.6 % (DEEP) and 10 % (BACKSTOP) on worlds whose noise sits only on the trades the overlay touches. The registered lines are the widest over the overlay's two proxies and both skews.
- Companion: the ideation-era block label-swap test at 0.05 falsely passes 8.0 % (IS, right skew) and 6.7 % (HO) on p1 worlds. It is not used.
- The ideation's D-scale non-inferiority line (D minus the p1 null's q95, 0.201 R in IS and 0.461 in HO, against -0.05) falsely passes at most 5.0 % at the margin. It is calibrated on these worlds but far wider than the margin.
- The studentized t reading is kept for one consistent reading with EDGE20 and TSTOPX.
- HO has only 6 blocks, so its t lines are wide.

**Power.** The smallest over proxies and skews.

- The sparse proxies carry the real noise of the touched trades; p1 carries all trades' R noise, which is pessimistic for an overlay that changes a few hundred trades.
- Both are shown.

| | IS | HO |
|---|---|---|
| DEEP pass at +0.10 R / trade (p1 / p2) | 0.17 / 0.17-0.25 | 0.01-0.05 / 0.005-0.07 |
| DEEP contra at -0.10 | 0.14 | 0.005 |
| BACKSTOP NI pass at a true D of 0 (p1 / p3) | 0.06 / 0.43-0.49 | 0.03-0.07 / 0.18-0.22 |
| BACKSTOP contra at -0.10 (p1 / p3) | 0.05-0.09 / 0.90-0.96 | 0.02-0.08 / 0.31-0.33 |

**IP-1.** HO power is below 0.5 for both overlays, so later reads OVL-TSTOPDEEP-BY-L and OVL-BACKSTOP50-BY-L are registered.

- They read 2027-01-04 .. 06-28 entries, on or after 2027-09-14.
- Their lines are recomputed on the window by the same construction (`common.mec_lines` / `ovl_lines`).
- Status: **blocked.** The Bybit-only universe is not in the lake, and a by1h refresh is a download and the user's decision (IDEATION-22 data gap 3).

## 5. What was seen before registration (disclosed)

- Every number of the TSTOPX, TSTOP, EDGE20, BYSTREAM and BYBOOK reports. That includes BYBOOK's admitted / refused mean R on this stream and TSTOP's by hold quantiles (q75 1,040 h, q90 1,364 h).
- This premise's counts (including winners / losers among trades open at 72 h, and the 1,200 h counts), null quantiles, sizes and powers.
- The elapsed-hours quantiles of the 118 IS open trades.
- The p1 / p3 world D quantiles (0.201 / 0.461 R) are noise widths, not the statistic.
- **Not computed:** the sign or share of R at any mark, l - w, or any overlay D on real R.
