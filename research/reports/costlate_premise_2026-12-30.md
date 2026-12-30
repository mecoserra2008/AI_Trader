# COSTLATE premise D-COSTLATE-P (2026-12-30)

COSTLATE is programme 3 of IDEATION-15 (`research/ideation/2026-12-30d_candidates.md`, commit cc10017). It registers five later reads of the cost numbers that would feed E[R] (the desk's queue 5), on January 2027 data:

- **AUD-SLIPT-P-L** (primary): per-tier peg slip;
- **AUD-ER-MEAS-L**: the engine's E[R] leg costs against costs measured on the tape;
- **OSA-TAKSLIP-L**: December per-symbol taker slip as a forecast of January;
- **OSA-PEGCOST-L**: the same for per-coin peg cost;
- **TRT-SWEEP-SHARE-L**: the per-symbol sweep share.

All five parents are Nov -> Dec findings inside one regime. META4 found that within-regime traits survive 16 of 21 times, but only 2 of 13 across regimes. So none of these numbers should enter E[R] before a later read.

This file is the charter v4 premise step (PS-1 / RB-1 / IP-1 / PS-1(d)). It is committed alone, before the registration. **No 2027 data exists, and no statistic was computed on a January target.** It holds four things:

- the reproductions;
- a code-path check of the frozen January pass;
- D-JANFLOW-FEED;
- the counts-only power and the null simulations.

**Code and outputs**
- Code is in `src/ai_trader/research/costlate/` (`common`, `frozen`, `premise`, `later`), plus the frozen December base `base_dec.json`.
  - sha256 of the base: `b67c03ca62a1215214f0911a45b1e2ab3acec10f19f3f24a55962ed727602b5e`.
  - Its sources (sha256 inside the file) are COSTTRT's taker / peg / tf tables and EXECCOST's peg_flags / pegx with SWEEP's frame, all for 2026-12-01 .. 12-28.
- Tests: `tests/test_costlate.py` (15, offline, pass).
- **Pins:** 75 sha256 values in `costlate.later.PINS`. They cover:
  - every parent function a read calls: COSTAUD's compact / arrays / grid / tier / taker / touch / cluster2_mean / t_test, EXECCOST's peg_sim / events / as1_inputs, SWEEP's sweep_flag / trait_test / partial_spearman, COSTTRT's mae_arm / rank_rho / unit_boot, PKTAUD's tost and _entry_bps, and trend_sleeves.walk / symbol_signals;
  - every costlate function and rule;
  - a hash of the decision constants.
- `later.py` refuses to read:
  - before 2027-02-03;
  - without a passed premise (`data/research/costlate/premise.json`, `all_pass` true; RB-1);
  - if the base file changed;
  - if a pin changed. `--allow-changed` reads anyway and records each change as a deviation.
- **Runs:** every step ran under the governor (light slot, `--mb 1000`, 1 thread). Outputs are in `data/research/costlate/` (54 KB, git-ignored).
- Read-only throughout. Nothing was downloaded, deleted, started or stopped. Nothing in config/, crates/, the lake, the archive, the engine or the desk loops was touched.

## 1. Reproductions (RB-1): every parent number a read compares against, rebuilt exactly

| read | parent number rebuilt with the parent's own code (exact unless noted) |
|---|---|
| AUD-SLIPT-P-L | COSTAUD H-AUD-SLIPT-P tier means **1.7547 / 3.3184 / 4.1680 bp** on N 32,495 / 93,612 / 241,650 decision-sides. These equal the registered references 1.75 / 3.32 / 4.17 at 2 dp. Part A / B two-way (day x symbol) means, SE and p_gt for mid and illiquid, and the liquid arm vs 1.3 bp, all equal stats_results.json. December (Part B): liquid 1.722 (SE 0.197, df 11, **p_gt 0.028**, 12 symbols); mid 3.349 (0.187, df 23); illiquid 4.195 (0.211, df 23) |
| OSA-TAKSLIP-L | COSTTRT H-TRT-TAKSLIP rho **0.967**, forecast MAE ratio **0.497** [0.398, 0.612] on 60 units; Part B median 1.332 bp on 88,906 decisions |
| OSA-PEGCOST-L | COSTTRT H-TRT-PEGCOST rho **0.914**, MAE ratio **0.483** [0.377, 0.604] on 59 units; Part B median 3.324 bp on 87,907 decisions |
| both OSA reads | The frozen base equals COSTTRT's Part B unit means on its 60 / 59 units and its Part B tier references (taker 0.371 / 1.530 / 3.046 bp; peg 1.722 / 3.349 / 4.195 bp) |
| TRT-SWEEP-SHARE-L | SWEEP TRT-SWEEP-SHARE rho **0.875**, partial **0.806**, 10th percentiles 0.688 (unit) / 0.703 (day), 62 symbols. The base's December fills / sweeps per symbol equal SWEEP's frame |
| AUD-ER-MEAS-L | PKTAUD AUD-ER-MEAS: all four cells' mean delta (-0.0076 / -0.0055 / -0.0082 / -0.0099 R), TOST p and bands. The engine costs (maker 2.0, taker 5.5, slip 2.0, peg slip 1.3 bp) equal pktaud.common.ENGINE and today's config (trend_sleeves._costs). The frozen universe L equals trend_sleeves.UNIVERSE_L |

## 2. Code path: the frozen January pass on December days

The pass ran exactly as the read will run it, through Lake.read_asof at COSTAUD's read time. It covered 2026-12-10 .. 12-11 for BTCUSDT (liquid), LINKUSDT (mid) and GRAMUSDT (illiquid / untiered), with 12-09 as warm-up.

| check | result |
|---|---|
| turnover pass on 2026-12-11 vs COSTAUD's turnover table | 238 / 238 symbols: n, turnover and rank equal |
| taker decisions, tiers, two-sided slip | equal to COSTAUD's rows, 192 / 192 per symbol |
| peg rows (filled, cost) via execcost.peg_sim | equal to COSTAUD's peg_rows: 384 / 384 / 192 |
| sweep flag (sweep_flag on execcost.events) | equal to SWEEP's frame on every row after the first hour (376 / 376 / 184) |
| AUD-ER-MEAS-L unit path (peg at a 4h close, both sides) | equal to COSTAUD's row |
| rehearsal: every read-time function end to end on a December mini-window | ran (turnover, coverage, trend and candidate units, pass, all five statistics, the bars check). A crash test only: no statistic value was kept |

**Instruments: a deviation from COSTAUD, decided here.** `Lake.read_asof("instruments")` keeps only the latest revision per symbol. The read therefore applies the tick and type known at 2027-02-03 to every January candle, as a static attribute. EXECCOST's later read does the same.

- It agrees with MICRO's point-in-time history (COSTAUD's source) on the checked symbols.
- That history held 52 tick changes over 1,028 linear symbols in Nov-Dec. A few were on collected perps: BTW, CFG, CVX, DATA, LYN, ORCA, RIVER, SOMI and UAI.
- A January tick change would put the pre-change candles on the new tick grid. The effect on the touch is small, and it is disclosed.

## 3. D-JANFLOW-FEED: are the January feeds being written, and when does a prune reach them?

Result: **moved.** The feeds are live, and the lake keeps January through the reads under today's budget. The disk is the risk.

**The feeds**
- **flow_3s linear** was written 0.1 minutes before the check.
  - All 238 configured linear perps are in today's partition.
  - On the last full day (12-29), every universe-L perp and every configured perp had at least 90 % of its candles (median 100 %). That day counts as covered under the read's rule.
- flow_3s spot is live too.
- flow_1m is rolled up to 12-28 (daily maintain).
- Lake instruments: written 7.5 h earlier.
- Universe-L 1h / 4h bars: 0.6 / 3.6 h earlier, 23 / 23 symbols.
- Desk sessions: 6 a day, 42 with candidates in the last 7 days.
- Every parent input the reads import is present.

**The prune** (`storage.flow.maintain`). It prunes the oldest rolled-up flow_3s day first, only while the lake is above `storage.budget_gb` (50), and never a day younger than `flow_3s_min_days` (14).
- The lake is 21.3 GB, of which flow_3s is 19.3 GB.
- It grows about 0.58 GB a day in flow_3s plus 0.04 GB a day in other tables.
- Simulated forward:
  - the first prune is about **2027-02-15**, and it removes 2026-11-07;
  - 2026-12-31 goes about 03-19;
  - the first January day goes about **2027-03-20**.
- So the "~02-10 prune" does not reach January before the reads (02-03 .. 02-09).
- Nov 7 .. Dec 27 also sit in `data/archive/flow_3s`, 50 + 50 days, verified 12-29. The readers fall back to the archive for a day that has left the lake.
- January has no archive copy. `scripts/ops/archive_flow3s.py copy` is manual; the weekly cadence was proposed, not built.

**The disk (C:)**
- 30.0 GB free. Growth is about 0.72 GB a day, including about 0.1 GB a day from the GX recorder.
- The 20 GB floor is reached about **2027-01-13**. At that point deribit_rec and gx_rec stop.
- The disk is full about **2027-02-10**. The flow collector has no free-space guard.
- Any faster growth (a download, a copy of January into the archive on the same disk) brings the full-disk date inside January. That would cut January's tape and data-fail all five reads.

**Coverage rule for the reads (registered).**
- A January day is covered iff its linear partition exists (lake or archive) and the median universe-L perp has at least 25,920 of 28,800 candles.
- Fewer than 28 of 31 covered days means every read is **data-failed**: inconclusive, run false.
- AUD-ER-MEAS-L is also data-failed if fewer than 20 universe-L perps have lake 1h bars through 2027-01-31.

**User decision (on disk, pending): the reads need January 2027 flow_3s linear kept until they run.** That means 2026-12-31 .. 2027-02-01 01:00, kept in the lake or copied to the archive before any prune and before the disk fills. Data gap 1 (the disk path) decides this. The lake's own prune is not the binding constraint.

## 4. Power (IP-1, counts-only pilot) and the null simulations (PS-1(d))

Unit counts come from the December base. Dispersion comes from the parents' published standard errors and December design inputs (stop distances, side-level peg costs). No January number exists.

| read | basis | power |
|---|---|---|
| AUD-SLIPT-P-L | December two-way SE per tier scaled from 24 to 31 days: liquid 0.173 (df 11), mid 0.164, illiquid 0.186; every tier must clear 1.3 bp and stay within +-1 bp of its reference | **0.74** at December's means (liquid 0.74, mid and illiquid about 1.00); 0.99 if each tier is 0.5 bp dearer; 0.18 if each is 0.3 bp cheaper. The liquid tier carries the risk (12 symbols) |
| OSA-TAKSLIP-L | 143 December units with at least 200 decisions; about 122 expected in January; ratio SE 0.046 from COSTTRT's band | about 1.00 at COSTTRT's 0.50; 1.00 at 0.65; **0.86 at 0.75** |
| OSA-PEGCOST-L | 143 / about 122 units; ratio SE 0.048 | about 1.00 at 0.48; 1.00 at 0.65; **0.85 at 0.75** |
| TRT-SWEEP-SHARE-L | 144 December symbols with at least 30 fills (SWEEP had 62, limited by November); Fisher SE with 3 controls | about 1.00 at the parent's 0.806; 0.94 at 0.6; 0.50 at 0.5 |
| AUD-ER-MEAS-L | 26 December trend units (closed and open; PKTAUD's HO stream averages 57 a month). 1,368 gated candidates in 21 December days: all pegged, mostly trend sleeves. Entry-time delta: mean about 0.0015 R (trend) / 0.0009 R (candidates); sd 0.030 / 0.016 R. Inputs: universe-L December peg 2.65 bp, sd 9.9; slip 1.26 bp; median D 530 / 653 bp | trend cell **0.56** at 26 entries and 0.94 at 57 (deff 2); candidate cell about 1.00 (deff 20). Overall about 0.56-0.94, set by the January trend count |

**PS-1(d) null simulations.** On COSTTRT's units, shuffling the first part's unit values within tier gives an MAE ratio of 1.25 (TAKSLIP; 5-95 % 1.08-1.41) and 1.23 (PEGCOST). None of 200 shuffles passes 0.8. On the December sweep shares, permuting the second part gives a partial of -0.002 (95th percentile 0.14). None of 500 permutations reaches 0.5. Both registered metrics are null-calibrated.

## 5. Design decisions and corrections made here (before registration)

- **AUD-SLIPT-P-L's "inside +-1 bp" is a point condition** on each tier's January mean, not a TOST.
  - "Above 1.3" is each tier's own p_gt < 0.05: an intersection-union test, so no Holm adjustment is needed.
  - It contradicts iff a tier's one-sided upper 95 % bound is below 1.3 bp.
  - The ideation's realistic power of 0.90 is restated as **0.74**. The liquid tier passed only at p 0.028 in December, with df 11.
- **AUD-ER-MEAS-L is defined at entry.**
  - The engine legs (entry maker + 1.3 bp, or taker + 2 bp; exit taker + 2 bp) are compared with the measured legs, both on the entry notional, in R of the engine's sizing distance.
  - The measured entry leg is the peg cost, or the one-sided taker slip, at the unit's decision candle on the January tape. The measured exit leg is the symbol's January mean two-sided taker slip.
  - This makes every January entry measurable by the read date (exits after 02-01 do not matter). PKTAUD's realised-trade delta, which scales with the exit price of huge winners, was not used.
  - The cells are WS16 spec A + B stream entries on universe L, closed or open, and gated session candidates: gate pass, crypto, pegged or market.
  - The candidate cell is required only with at least 20 units.
  - Measurement uses USD 50 for the walk term.
- **The OSA reads use COSTTRT's unit definition (symbol|tier) and its forecast arm.** The December tier mean is the reference. "Symbol-cluster ub95" is mae_arm's unit-bootstrap 95th percentile; units are symbol-tiers, nearly one per symbol. The TradFi arm is reported only.
- **TRT-SWEEP-SHARE-L's lb90 > 0.3** is both bootstraps' 10th percentiles of the partial. Holm over {rho, partial} is not used (the claim is on the partial). rho is reported.
- **No Holm set across the five.** Each is a later read of a different parent, decided at its own rule, as in JANREP / LATEREAD2. Šidák at the ledger N is reported at the read.
- **Base window = December 1-28** (COSTAUD's END). SWEEP's own Part B started 12-03, so the base adds 12-01 / 02.
- **The tick snapshot** is applied as a static attribute (section 2).
- **The fixed read time** AS_OF_READ = 2027-02-03 00:00 UTC makes the read reproducible whatever day it runs.

**Seen before registering (disclosed):** every parent report and stored output; the reproductions above; December counts, stop distances and side-level peg dispersion for universe L (design inputs); the PS-1(d) null outputs; and a crash-test rehearsal on 2026-12-10 .. 11 whose values were not kept.

## 6. What is registered next (not here)

Block COSTLATE (`research/hypotheses_pending/COSTLATE.yaml`), appended byte for byte to `research/hypotheses.yaml` in its own commit, before 2026-12-30 20:30 UTC. The ledger entries go before `not_forward:`. Charter v4 priors, min(analyst / 1.5, cap):

| id | analyst / 1.5 | cap | prior |
|---|---|---|---|
| AUD-SLIPT-P-L | 0.65 / 1.5 | 0.30 (audit) | **0.300** |
| AUD-ER-MEAS-L | 0.55 / 1.5 | 0.30 (audit) | **0.300** |
| OSA-TAKSLIP-L | 0.75 / 1.5 | 0.20 (own structural) | **0.200** |
| OSA-PEGCOST-L | 0.65 / 1.5 | 0.20 (own structural) | **0.200** |
| TRT-SWEEP-SHARE-L | 0.60 / 1.5 | 0.15 (trait across regimes) | **0.150** |

The reads are scheduled for 2027-02-03 .. 02-09.
