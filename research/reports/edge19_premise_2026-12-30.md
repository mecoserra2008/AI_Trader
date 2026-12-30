# EDGE19 premise D-VENUE-P: the CME/perp venue switch and spec A with a 4.4 stop (2026-12-30)

IDEATION-19 2026-12-30h (08671d6), programme 9 EDGE19, items 16 (OVL-VENUE-SWITCH) and 17 (OVL-STOP44-WS16), charter v4. This premise was committed alone, before the registration and before any EDGE19 statistic. One premise cell did let the venue rule's in-sample saving be derived; section 2 sets this out.

- **Code.** `src/ai_trader/research/edge19/`: common, venue, stop, premise, run, later. `run.py` and `later.py` are frozen at this commit. Tests: `tests/test_edge19.py` (8, offline, pass).
- **Outputs.** `data/research/edge19/premise*.json` (under 0.1 MB, git-ignored).
- **Scope.** Every job ran under the governor (light slot, `--mb 800`, 1 thread; peak under 0.4 GB). Nothing was downloaded. There was no lake write. No config, crate, desk code, engine, gate, desk loop, live stop cap or process was touched.
- **Timing.** The ideation dates this programme after 2027-01-01 02:00 UTC. The desk launched it on 2026-12-30 so that it would finish before the 20:30 UTC scanner window (disclosed).
- **Result.** 15 / 15 checks pass.

## 1. RB-1 reproductions (frozen parent code, stored parent numbers)

| parent | rebuilt by | compared with | result |
|---|---|---|---|
| FUTCARRY MEC-CMEPERP-CARRY, yearly C 2020..2026: -7.26 / -35.75 / -4.12 / +0.80 / +0.43 / +2.87 / +2.41 %/yr; era cells E1 -16.44, E2 +1.15, GAP +3.41, HO +0.38 | `futcarry.run.carry` on `futcarry.data.panel((15, 0))` | `data/research/futcarry/res_carry.json` | max abs diff 0.0 (years, means, bootstrap and CR1 bounds); 1,527 intervals |
| STOPBN MEC-STOPCAP-BN, era-end caps 4.743 / 4.885 / 4.440 / 4.899, winners 155 / 114 / 171 / 48, replay trades 547 / 471 / 789 / 146, 6-sigma truth q90 4.445 / 4.310 / 4.526 / 4.059 | `stopbn.run.cell` on `stopbn.data.bn_stream` (20 universe-L symbols) | `data/research/stopbn/res.json` | exact (diff 0.0) |

## 2. OVL-VENUE-SWITCH

**Design.**
- The panel and intervals are FUTCARRY's, unchanged. On each interval, c = -(d ln(F / P)) minus the Bybit funding a long pays; positive c means the CME leg costs more.
- A decision is taken at the first valid row of each calendar month. The rule goes to CME iff the trailing 30-day Bybit funding (annualised, known at the decision) minus the CME basis x * 365 / tau is above 10 %/yr.
- The saving on an interval is state x (-c) against always-perp.
- **Costs are fixed here.**
  - A perp leg costs 7.5 bp (config taker 5.5 + slippage 2.0).
  - A CME leg costs 3 bp all in (fees, clearing, broker, half spread). This is conservative and fixed here because no CME fee schedule is on disk; the 6 bp arm doubles it.
  - A change of state costs 10.5 bp. A CME roll while holding CME costs 6 bp.

**Counts (inputs only: funding and basis).**

| segment | decisions | CME months | changes | rolls on CME | intervals | median spread (%/yr) |
|---|---|---|---|---|---|---|
| E1 2020-04 .. 2022 | 33 | 13 (2020-09, 2020-12 .. 2021-06, 2021-09, 2021-11 .. 2022-01, 2022-09) | 10 | 13 | 629 | +4.8 |
| E2 2023 .. 2025H1 | 30 | 1 (2024-04) | 2 | 1 | 561 | -1.1 |
| GAP 2025H2 .. 2026H1 | 12 | 0 | 0 | 0 | 224 | -2.7 |
| HO 2026-07 .. 12-22 | 6 | 0 | 0 | 0 | 111 | -0.5 |

Bybit funding starts 2020-03-25. The 2020-04 decision has 22 settlements in its window and defaults to perp; every decision from 2020-05 on has 90.

**PS-1(d).** Each null uses 2,000 draws, with the rule's monthly states permuted within each segment so that the CME share is kept.
- **Zero venue differential** (each segment's -c demeaned): S averages -0.92 %/yr in E1 and -0.16 %/yr in E2. That is the switching cost alone, so a positive saving cannot come from the mechanics. The joint IS pass rate is 0.000 (E1 alone 0.0005).
- **Timing null on the real c.** FUTCARRY's per-era venue cost was already seen.
  - E1 passes 46.5 % of the time under random timing, because the CME leg was 16 %/yr cheaper in E1 and any rule spending about 40 % of E1 on CME saves.
  - E2 passes 0 %, and the joint IS pass rate is 0.000.
  - So the registered joint rule is calibrated. **The E1 clause alone is not informative about the funding signal**; the timing null's q95 (E1 9.75 %/yr, E2 0.32 %/yr) is reported beside the verdict.
  - The precommitted assemble rule added a timing clause only if the joint timing pass exceeded 5 %, so no clause is added.

**Mistake (disclosed; kept as run).** The cell `zero_diff_rule_states` applied the rule's own states to the demeaned c. It is therefore not a null: it carries the rule's timing value net of costs, +5.42 %/yr in E1 and -0.34 %/yr in E2. Together with FUTCARRY's per-era means, it makes the rule's in-sample saving derivable before registration. **OVL-VENUE-SWITCH's llm_in_sample reading is therefore registered as seen** (post hoc). The prior stays at the 0.03 cap. The clean evidence can only come from the holdout and the later read.

**IP-1 power** at +3 %/yr net, by month-block parametric resampling of the demeaned data with the rule's states (400 draws):
- E1 0.118 and E2 0.110, so the joint IS power is 0.013.
- GAP and HO hold no CME month, so the saving is identically 0 and no test is possible (power 0).
- HO power is below 0.5, so **IP-1 calls for the later read OVL-VENUE-SWITCH-L** on calendar 2027 (`edge19.later.read_venue`; trendsr forward BTC=F copy and lake funding; read on or after 2028-01-10). It is inconclusive if the rule holds no CME month in 2027.

## 3. OVL-STOP44-WS16

**Design.**
- WS16 spec A (trend_zoo_ew) on STOPBN's Binance 4h stream is walked by the pinned `agent.trend_sleeves.walk` at stop_k_ 4.0 and 4.4, with fixed risk and no cap.
- Net R comes from `trend_sleeves.net_r` (peg entry, taker exit; config costs 2.0 / 5.5 / 2.0 / 1.3 bp, frozen in premise_s.json).
- D = mean net R (4.4) - mean net R (4.0) per era, by entry time.

**Counts.**
- Trades at 4.0 / 4.4: E1 560 / 560, E2 469 / 469, E3 790 / 790, HO 131 / 129.
- Entry days: 264 / 252 / 331 / 64.
- **In every IS era the two arms have identical entries.** The re-arm condition after a stop (s x side <= 0) is the signal-exit condition, so only the exits differ and the comparison is paired trade by trade. In HO, two 4.4 trades were still open at the data end.

**PS-1(d): the ideation's reading is miscalibrated, and it was fixed before registration.**
- **The ideation's bootstrap over-rejects.** The ideation's day-block percentile bootstrap (lb90 > 0) was tested on label-swapped data (arm labels exchanged on a random half of the blocks, 1,000 draws). It passes falsely at 7.1 / 5.8 / 8.5 / 8.2 % with 1-day blocks and 7.2 / 7.5 / 8.8 / 7.5 % with 10-day blocks (E1 / E2 / E3 / HO), against a nominal 5 %.
- **Replacement test (registered).** The block label-swap randomisation test: 10,000 swaps; pass iff D > 0 and the one-sided p_hi < 0.05; contra iff D < 0 and p_lo < 0.05. It is exact under exchangeable arms within blocks; the bootstrap is kept as a companion.
- **Block length.** The sign-flip variance relative to 30-day blocks (magnitudes only) is 1.16 / 1.06 / 0.85 / 0.62 at 1 day and 1.12 / 0.74 / 0.89 / 0.75 at 10 days. The registered length is the shortest whose ratio is at least 0.9 in every segment: **30 days**. That gives 23 / 19 / 25 / 6 blocks.
- **The replacement is calibrated.** At 30 days the false pass on label-swapped data is 6.4 / 3.4 / 4.0 / 3.8 %, and the false contra 4.4 / 5.2 / 4.6 / 3.8 % (500 outer draws, Monte Carlo SE about 1 pp).
- **The observed D was not computed.**

**IP-1 power** at +0.02 R per trade (a fifth of the 0.10 forward prior):
- E1 0.218, E2 0.143 and E3 0.180, so the joint IS power is 0.006.
- HO power is 0.058 (6 blocks). This is below 0.5, so **IP-1 calls for the later read OVL-STOP44-WS16-L** on the lake's Bybit universe-L bars, entries 2027-01-04 .. 06-28, read on or after 2027-07-13 (`edge19.later.read_stop`).

**Post hoc level.** 4.4 was chosen after STOPBN's 6-sigma truth (4.06-4.53) was seen, so the prior is kept at the 0.03 cap. The historical eras are the same bars on which that truth was measured.

## 4. Families

These were checked with `ledger.family_of` on origin's trials.yaml:
- OVL-VENUE-SWITCH takes `carry` (CARRY, N 83).
- OVL-STOP44-WS16 takes `TRISK` (TREND_OVERLAY, N 162). That is the trend risk-overlay label; `ws16_trend` would fall under the WS16 component's covers and not be counted.
- D-VENUE-P takes DESKAUD (FORECAST; descriptive).
- PROGRAM N is 14,019.

`tier3a_eligible`: OVL-VENUE-SWITCH only after a clean holdout pass net of every cost (SC-1); OVL-STOP44-WS16 false (no return claim beyond the R comparison).
