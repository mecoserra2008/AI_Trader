# HOLMM premise (D-HOLMM-P): volume coverage, reproductions, a real-design null for holiday variance per unit of volume, and the inputs of two 2027 holiday reads

2027-01-01. IDEATION-21 2027-01-01a (commit eb92584) programme 4, charter v4. Code `src/ai_trader/research/holmm/` (common, data, stats, premise, run, later, record), outputs `data/research/holmm/` (premise*.json, pins_later.json, a frozen copy of the MM config; under 0.1 MB), tests `tests/test_holmm.py` (7, offline, pass). Every job ran under the governor (light slot, 800 MB, 1 thread; peak 474 MB). **22 / 22 checks pass (all_pass true).** This commit stands alone. It lands before registration and before any holiday value of v = RV24 / QV24, of QV24 or N24, or of any arm was computed. The only holiday statistic the premise touches is USHOL's realised-variance lr, which was already published and is reproduced here as RB-1.

**Timing (disclosed).** The ideation dates HOLMM from 2027-01-02 01:30 UTC, outside the BiG360 nightly window. The desk launched it on 2027-01-01 at about 22:20 UTC. Every job was light: the governor admitted each with 4.3-4.9 GB free.

## What was built

The design is HOLOPT's, reused through its frozen functions (`holopt.stats` at f07d8f4, pinned 2065c23a59454cef) on a new series. The holiday list is USHOL's frozen QQQ-gap rule: weekdays without a QQQ row, up to 2026-12-21, with the 12-22 artefact excluded. Matched days follow USHOL's registered rule, `frozen`: the same weekday at weeks -4 .. -1 and +1 .. +4, not a holiday, no FOMC statement within 3 days, not a CPI or NFP day, and at least 2 matched days holding a value. The segments are HOLOPT's: E1 2021-22, E2 2023-24H1, E3 2024H2-26H1, and HO 2026-07-01 .. 12-17.

The registered series is v(d) = RV24(d) / QV24(d):

- RV24 is USHOL's frozen `ushol.data.rv_daily`: the sum of the 24 squared 1h log returns of the UTC day, from DESKXR's bn1h frame, on gap-free days.
- QV24 is the summed quote volume of the 24 bn1h bars that open on that UTC day. These bars are casclong/bn1h main plus refresh, cut at vovrep BN_END and screened by `stresscorr.data.valid_bars`, exactly as `vovrep.data.bn_bars` does. QV24 is defined only when all 24 bars are valid.

The statistic is d = mean over holidays of [ln v(H) - mean ln v(matched)]. Because the log of a ratio splits, d = lr(RV) - lv(QV). USHOL printed the RV half, lr -0.68. So d < 0 says that volume fell by less than variance on holidays, which means holidays are calm. d > 0 says that volume fell by more than variance, which means holidays are thin.

| segment | NYSE holidays | with RV24 | 24 valid bn1h hours with qv and n | usable v (>= 2 matched) | matched per holiday | ETH usable |
|---|---|---|---|---|---|---|
| E1 2021-22 | 18 | 17 | 18 | 17 | 5.5 | 17 |
| E2 2023-24H1 | 16 | 16 | 16 | 16 | 5.5 | 16 |
| E3 2024H2-26H1 | 21 | 21 | 21 | 21 | 5.2 | 21 |
| HO 2026-07-01 .. 12-17 | 3 | 3 | 3 | 3 | 6.0 | 3 |

All 58 holidays carry 24 valid hours with non-null quote volume and trade count, 1,392 hours in all, as the ideation's pilot said. One E1 holiday has no gap-free RV24 day, so the registered cells hold 17 / 16 / 21 = 54 IS holidays and 3 HO. The ideation said 55. The trade-count arm covers the same days.

## RB-1 reproductions

- **USHOL, era lr.** Rebuilt from frozen `ushol.run._segs` on `ushol.data.rv_daily`, the stored values reproduce to 1e-12: E1 -0.5354 (17), E2 -0.7833 (16), E3 -0.7142 (21). USHOL's registered matched rule is `frozen`.
- **Own RV against USHOL's RV24.** HOLMM computes its own RV (`data.bn_day`, used only by the alt-basket arm) from the screened bn1h bars. On BTC it equals USHOL's frozen RV24 on all 2,186 days, with a largest log difference of 8e-11. The basket arm therefore uses the same realised-variance definition as the primary.
- **Ledger families.** On origin's trials.yaml (`ledger.family_of`), TRAIT maps to FORECAST, with n_trials FORECAST 1,708 and PROGRAM 14,054. WKMM maps to MM (4,910). HOLMM uses USHOL's label TRAIT for MEC-USHOL-VOLU, MEC-TFPERP-HOL-L and D-HOLMM-P. MNT-HOLMM-L takes WKMM, the weekend-MM label that trials.yaml maps to MM. FORECAST is not written as a registry label.
- **No duplicate.** MEC-IEV-USHOL-L is already registered by HOLOPT (d86ae35), with its ledger entry (7af20d8). HOLMM does not register it again. None of HOLMM's ids was on origin before this commit.

## PS-1(d): the design null was liberal again; the registered lines are the more conservative of both families

Two null families were built on real ordinary-day x of ln(RV24 / QV24), 1,311 ordinary weekdays in all; no holiday value was read:

1. **Design null.** Sets of pseudo-holidays, each an ordinary weekday matching its holiday's segment, weekday and month (20,000 sets). A key with fewer than 4 days widens to the neighbouring months; the smallest key held 4 days.
2. **Cluster-shift placebo worlds.** Each holiday cluster (holidays within 10 days of each other) moves by one random shift of ±2 to ±6 weeks, which keeps the weekdays, the spacing, the overlapping matched windows and roughly the season (4,000 worlds). Here 48 of 49 clusters had a valid shift. The Christmas 2022 / New Year 2023 pair (12-26 and 01-02) had none, because every shift crossed an era boundary.

| rule | pass rate on placebo worlds | contradiction rate on placebo worlds | pass / contradiction rate on design-null worlds |
|---|---|---|---|
| design-null lines alone (pass -0.0614, contradiction 0.1440 .. 0.1754) | **0.126** | 0.019 | 0.045 / 0.051 |
| **registered: the more conservative of both** (pass **-0.0987**, contradiction **0.1754**) | **0.050** | 0.019 | 0.014 / 0.051 |

The design-null pass line alone would falsely pass 12.6 % of real-design placebo worlds. This is HOLOPT's finding again (13.3 % there). As the task required, and as HOLOPT fixed its own lines, the registered lines are always the more conservative of the two families. That choice was made before any holiday value was read, so it cannot bend toward an outcome. The per-era lines (q95) are likewise the maximum of both: E1 0.3552, E2 0.3028, E3 0.1789.

**Power (IP-1).** Placebo worlds with an injected shift, under the registered rule:

| injected d | -0.10 | -0.20 | -0.30 |
|---|---|---|---|
| placebo worlds | 0.38 | 0.86 | 0.99 |
| design-null worlds | 0.22 | 0.74 | 0.98 |

Because the RV half is seen (-0.68), d reaches -0.20 if QV24 falls by about 0.48 on holidays or less. The ideation's realistic power of 0.75 matches this scale.

**HO.** HO has 3 holidays. Its lines are the more conservative pooled q05 / q95 of the two families, -0.6377 and 0.2850, with size 0.048. Its power is 0.08 / 0.15 / 0.22 at -0.10 / -0.20 / -0.30, below 0.5. So by IP-1, a later read **MEC-USHOL-VOLU-L** is added: the same v on the lake's Bybit BTCUSDT 1h bars (turnover as quote volume) on the 9 NYSE holidays of 2027 from 01-18. It reads on or after 2028-01-10 and is frozen in `holmm.later.read_volu`. This is an amendment to the ideation's list, which had no later read for the primary.

## The MM replay census (which replay reads what)

| replay | inputs | flow_3s / c3 |
|---|---|---|
| `atx mm-replay` (crates/atx/src/mm_replay.rs: the live `atx mm` quoter with the mm_weekend_auto.yaml rules; mm_replay_study, mm_weekend_study) | the public ob200 book archive and public trade tape per symbol-day | **needs downloads**; reads neither flow_3s nor c3 |
| `wkmm_replay.simulate` (WKMM's frozen 1 m bar fill model: mid-centred quotes with inventory skew, a fill on a one-tick trade-through, one lot per side per minute, 3-lot cap, 200 USD gross) | 1 m OHLC per symbol | reads **flow_1m**, the permanent exact rollup of flow_3s, or flow_3s rolled to 1 m; **no c3** |
| costaud c3 (`costaud.build`: a 3 s cache of mid, trade low / high, spread and depth bands from flow_3s) | flow_3s day partitions | used by the taker-walk, stop and peg simulations, not by an MM quoter; deleted 12-31; regenerable only while the flow_3s days exist (heavy slot, --mb 1600, outside 21:00-01:30 UTC) |

**Decision (D-HOLMM-P).** MNT-HOLMM-L's primary replay is `wkmm_replay.simulate` on flow_1m books. It needs no c3 and survives the flow_3s prune: flow_1m holds 54 days (2026-11-07 .. 12-31), including 11-26 and 12-25. The claim's 3 s resolution becomes an arm. That arm needs two things before the read: the flow_3s partitions of the 2027 holidays and their matched days kept or archived before the planned ~02-10 prune (about 0.1-0.5 GB a day; 11-26 is 139 MB, 12-25 496 MB, 01-01 117 MB), and c3 rebuilt by `costaud.build` under `--slots heavy --mb 1600`, outside 21:00-01:30 UTC. **Nothing is rebuilt now, and no prune configuration is changed.** Keeping or archiving those days is a user / desk action.

**Config.** config/mm_weekend_auto.yaml differs between the working copy and origin (sha256 prefixes 144baf0cda15a45e and 59329f5a121b7cb9), because `scripts/mm_select.py` regenerates it. The working copy, which the desk's MM uses, is frozen byte for byte at `data/research/holmm/mm_weekend_auto.frozen.yaml` (144baf0cda15a45e). The registration names this hash. The file was copied and nothing under config/ was edited.

## MEC-TFPERP-HOL-L at registration

- **Names (frozen in pins_later.json).** These are the lake's Bybit linear perps whose instruments symbol_type is stock, ETF, commodity or forex, SPY excluded, with at least 180 UTC days of LAST 1h bars before 2027-01-01. Fourteen qualify: AAPL, BZ, CL, GOOGL, INTC, MSTR, MU, NVDA, QQQ, SOXL, SPCX, TSLA, XAG and XAU (200-298 days each). The ideation said about 20. Twenty-two more TradFi perps were listed on 2026-11-05 and have only 57 days. They stay out under the rule fixed here.
- **Null stated from 2026 data.** This is the design null of the 9-holiday set with the 2027 holidays' weekday and month keys. It is drawn from 2026 ordinary weekdays (134 days, about 14 names a day; months m ± 1, then the weekday, where 2026 has no such month), and no 2026 holiday value was read. It gives sd 0.153, q05 -0.249 and q95 0.254, and power 0.36 / 0.83 / 0.99 at a pooled lr of -0.20 / -0.40 / -0.60. The 2027 read adds the cluster-shift placebo worlds and takes the more conservative lines.
- The data path (`later.daily_rv`, `later.panel_x`) was exercised on 2026 lake bars here. `later.btc_ratio` (MEC-USHOL-VOLU-L) was smoke-run on November 2026 and returned 29 days.

## Seen before writing (disclosed)

Every number in the USHOL, HOLOPT and CRYEQ reports was seen, including USHOL's holiday RV lr -0.68 (E1 -0.54 / E2 -0.78 / E3 -0.71; HO -1.14). That is the RV half of d. No holiday quote volume, trade count or v value has been tabulated by any programme.

## Pins

Code (sha256[:16] of the LF bytes): holmm/common 3f9cc4abbf19e92d, holmm/later 3f01540ebae243a0, holopt/stats 2065c23a59454cef, holopt/common 48441fb7c248f9f2, ushol/data 975098a5f0b1bb03, wkmm_replay 9b688268cee7ce0b (the later-read pins). The rest are in premise_e.json. Data (raw bytes): QQQ 1283d21a4a8a2cf8 (the ideation's pin), events 6133404fe9cba040, bn1h BTCUSDT 7d9158fd8af0342b, ETHUSDT b3323e06eee38134.
