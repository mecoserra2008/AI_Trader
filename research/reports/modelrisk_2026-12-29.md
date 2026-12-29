# MODELRISK: audits of live model numbers the desk reads (2026-12-29)

**Provenance.**
- Block MODELRISK (IDEATION-6 2026-12-29f section 6.1), charter v3.
- Premise step D-MODELRISK-P committed in **ba6a054** (research/reports/modelrisk_premise_2026-12-29.md). Registration **40ec75e**, before any statistic on a target. Ledger entries **b167d46**.
- Code: `src/ai_trader/research/modelrisk/` (common, premise, sig, nn, reg, later, pit, run, record). Tests: `tests/test_modelrisk.py` (12, offline).
- Every job ran through the governor (light slot, 900 MB cap, 1 thread). The largest run (the sigma panel, 1.03 M origins) took 151 s.
- Lake read as of 2026-12-29 00:00 UTC. Nothing was written to the lake, config, crates, the packet, a desk loop or the DESKCAL-pinned functions. Derived data: `data/research/modelrisk/` (git-ignored).

## Plain-language summary

1. **The desk's daily sigma is right on average, but its "sigma units" run large (MRA-SIG-2 supports).**
   - `tools.market_state` prints a daily sigma = robust_bc 1h sigma x sqrt(24), and the 24h move in those units.
   - Realised 24h variance divided by that sigma squared averages **1.33 (IS) and 1.36 (HO)**: ln 0.289 and 0.308, both far above the 0.10 bar.
   - So a printed "2 sigma" 24h move is on average about 1.7 sigma.
   - **Post hoc, and important for the fix:** total realised variance over total forecast variance is **1.00** in both segments. The level is unbiased. The ratio is high because the forecast is small just before variance comes back up (mean reversion, plus estimation noise). A flat x1.15 on sigma would make stops and ranges too wide.
2. **The bias depends on the hour of day (MRA-SIG-2-HOD supports).** Origins at 12 UTC under-state most (ln ratio 0.36 IS / 0.39 HO), and 16-18 UTC least (0.25). The spread is 0.11 IS / 0.13 HO.
3. **1h and 4h v0 direction labels disagree at 21 % of common 4h closes (MRA-REG-2 supports).** That is just above the 20 % bar in both segments. Almost all of it is "trend vs range". Opposite directions happen at about 0.4 % of closes. Vol states disagree more often (33-35 %, reported only).
4. **The packet's NN band does not under-cover in high vol (MRA-NN-3 contradicts).** Top-tercile coverage of the v1 ACI80 band is 0.78 (Part A) and 0.84 (Part B); B is significantly above 0.75. Post hoc: the *bottom* tercile is the under-covered one (0.69 / 0.77).
5. **Inconclusive:**
   - the challenge card's 24h sigma (passes in IS alone, fails the Holm gate);
   - native 1d sigma vs 1h x sqrt(24) on QLIKE (no difference);
   - the 24h band at session hours vs 00:00 (15 and 24 days);
   - v2.1 vs v1 interval score (no difference).
6. **Nothing was changed live.** Section "What the desk should do" lists the options. Packet changes are the user's decision (new LLM track record).

## Premise findings (what the live numbers really are)

- **robust_bc** in the sigma shadow equals `market_frame(...).sigma_risk_next`: 27 / 27 at 1h, 4h and 1d, with no revisions. The spec in force is robust_bc on every line.
- `tools.market_state` `robust_sigma_day` = sqrt(24) x robust_bc 1h (3 / 3).
- **The challenge card does not use robust_bc.** Its sigma_pct is the sample sd of the last 168 1h returns, times sqrt(24) for 24h (8 / 8 cards).
- **The ideation's comparator was dormant.**
  - The gate's `risk_daily` (gate.py:503) only feeds a display field.
  - `Gate.placement` runs only in execution.runner, which has never journaled a session.
  - The gate's stop is 1.5 x sqrt(bars per day) x sigma_per_bar.
- **The packet prints NN v1**: live_line reproduced on 6 / 6 sessions. v1 has 261 duplicate lines, all with identical bands. Scores hit flags equal the bands on 1,589 / 1,589.
- **Packet v0 cells** reproduce 9 / 9. The trend stream reproduces monitor.json.
- **PIT checks (D-MODELRISK-0):**
  - 36 / 36 lake bars (12 each at 1h, 4h and 1d) equal Lake.read_asof at their known_ts;
  - 0 bars used carry known_ts after the read time;
  - 12 / 12 NN r_pct values equal lake BTC 1h closes as of scored_at.

## Consistency with DCHK-6 (research/reports/dchk6_2026-12-29.md)

- **D-MR-6 (the packet prints v1).** MODELRISK's premise reached the same finding independently: live_line reproduced the PACKET.md line on 6 / 6 sessions. MRA-NN-3, MRA-NN-2 and their later reads were **registered against v1** (data/journal/live_nn), so no re-pointing was needed. Only MRA-NNV2 reads v2.1, and that is deliberate: it compares v2.1 with v1. The live_nn_v2.yaml comment about alpha_t < 0 is wrong (DCHK-6). MODELRISK uses only the issued lo / hi values, so the comment does not matter here.
- **D-MR-1 (v2.1's 1h 90 % band is wider than its 95 % band on 8 of 806 bars; v1 0 of 807).** MRA-NNV2 scores only the ACI80 bands, so the crossing does not enter its statistic. It is still a reason to fix v2.x nesting before any packet switch.
- **D-MR-2 (duplicate lines: v1 +261, v2 +153).** Every MODELRISK NN reader keeps the first journal line per id and the first scores row per (id, horizon). The premise found the duplicated v1 lines carry identical bands (168 / 168 ids), so the choice of line does not matter.

## Verdicts

| id | role | IS / Part A | HO / Part B | overall | key numbers (IS / HO or A / B) | N |
|---|---|---|---|---|---|---|
| D-MODELRISK-0 | reproductions + PIT | — | — | descriptive | premise checks all pass (card: 8 / 8 universe-L cards; 1 TradFi REST card out of scope); PIT 48 / 48 | 48 spots |
| **MRA-SIG-2** | primary | **supports** | **supports** | **supports** | B 0.289 [0.236, 0.352] / 0.308 [0.159, 0.521]; mean ratio 1.33 / 1.36; median ln -0.17 / -0.14; bootstrap p 0.0005 / 0.0005; analytic p ~1e-19 / 9.5e-5 | 902,321 / 99,360 origins; 1,826 / 180 days; 23 symbols |
| MRA-SIG-2-CARD | secondary | inconclusive (passes alone; Holm 0.54) | inconclusive | **inconclusive** | B 0.206 [0.129, 0.287] / 0.229 [-0.013, 0.558]; p 0.0005 / 0.108 | as above |
| **MRA-SIG-2-HOD** | secondary | **supports** | **supports** | **supports** | spread 0.108 (p95 0.144) / 0.133 (p95 0.238); Wald p 3e-27 / 4e-22; peak 12 UTC, trough 18 / 16 UTC | as above |
| MRA-SIG-2-QL | secondary | inconclusive | inconclusive | **inconclusive** | mean dQLIKE -0.011 (rel -2.3 %, p 0.71) / +0.002 (+0.5 %, p 0.48) | 36,246 / 4,140 daily origins |
| **MRA-REG-2** | secondary | **supports** | **supports** | **supports** | share 0.212 (lb95 0.207) / 0.214 (lb95 0.200); analytic p ~1e-17 | 211,687 / 24,978 closes; 1,642 / 181 days |
| MRA-NN-3 | secondary | inconclusive | **contradicts** | **contradicts** | top-tercile coverage 0.778 [0.70, 0.85] / 0.836 [0.79, 0.88]; bottom 0.69 / 0.77; middle 0.84 / 0.86 | 242 / 548 rows (81 / 183 top) |
| MRA-NN-2 | secondary | inconclusive | inconclusive | **inconclusive** | D_cov80 -0.037 / +0.051; D_pin7 +0.14 / -0.07; p 0.46 / 0.89 | 15 / 24 days |
| MRA-NNV2 | secondary | inconclusive | inconclusive | **inconclusive** | IS80 v1 2.298 vs v2.1 2.353 (+2.4 %) / 2.548 vs 2.544 (-0.2 %); DM p 0.94 / 0.38 | 207 / 548 pairs |
| MRA-TZ-3F | prospective | — | — | not read | first 30 spec A stream trades entered from 2027-01-01 | 0 |
| MRA-SIG-2-L, MRA-NN-3-L, MRA-NN-2-L | later reads | — | — | not read | read on or after 2027-07-02 / 2027-04-03 / 2027-04-03 | 0 |

**The sqrt(6) arm (reported only).** 4h robust_bc x sqrt(6) against RV24: ln mean ratio 0.241 IS / 0.234 HO (HO p 0.058). It has the same pattern as the 1h conversion.

## Multiple testing

- **Holm over the seven secondaries** (decisive p = the larger over segments / parts):

  | id | Holm p |
  |---|---|
  | HOD | 3e-21 |
  | REG-2 | 0.003 |
  | CARD | 0.54 |
  | the other four | 1.0 |

- **Harsh readings (Sidak).** Ledger N read from origin b167d46: FORECAST 1,299, PROGRAM 13,517.

  | id | decisive p | FORECAST Sidak | PROGRAM Sidak | analytic companion p | its FORECAST Sidak | its PROGRAM Sidak |
  |---|---|---|---|---|---|---|
  | MRA-SIG-2 | 0.0005 (floor) | 0.48 | 1.0 | 9.5e-5 (HO; IS ~1e-19) | 0.12 | 0.72 |
  | MRA-SIG-2-HOD | 4e-22 (Wald) | < 1e-15 | < 1e-15 | same | < 1e-15 | < 1e-15 |
  | MRA-REG-2 | 0.0005 (floor) | 0.48 | 1.0 | 5.5e-18 | < 1e-14 | < 1e-13 |
  | others | >= 0.11 | 1.0 | 1.0 | >= 0.07 | 1.0 | 1.0 |

- **Program-wide survivors on the analytic companion:** HOD and REG-2. MRA-SIG-2 survives on its IS companion, but not on the decisive (larger, HO) one, because the HO has only 180 days.
- No DSR: none of these is a Sharpe claim.

## Details

**MRA-SIG-2.**
- By year (IS): 0.29, 0.26, 0.37, 0.27, 0.26, 0.27 (2021-2026). It is stable.
- By symbol: 0.17 to 0.48 IS, median 0.27; HO up to 0.89 (one symbol).
- Winsorising y at its 99th percentile still gives 0.22 / 0.23.
- 41-43 % of origins have y > 1.
- The log ratio of means is -0.007 / +0.005, and -0.003 / -0.010 for the card.
- Reading: the 24h variance level is unbiased in aggregate. The ratio is high because the forecast is low just before variance rises.
  - This overlaps in spirit with H-DCAL-3, which reads forward bars from 2027 by v0 vol state at one bar. MODELRISK did not compute anything by vol state.

**MRA-SIG-2-HOD.** ln ratios by origin hour, 00..23 UTC:
- IS: 0.27, 0.26, 0.25, 0.25, 0.26, 0.28, 0.30, 0.31, 0.32, 0.32, 0.33, 0.34, **0.36**, 0.35, 0.33, 0.30, 0.26, 0.25, **0.25**, 0.26, 0.25, 0.26, 0.27, 0.27.
- HO: the same shape (peak 0.39 at 12 UTC, trough 0.25 at 16 UTC).
- Reading: a sigma measured in the quiet Asia and Europe hours, before the US session, under-states the next 24h most.

**MRA-REG-2.**
- IS cross-tab, 1h (rows) vs 4h (columns), as counts:

  | 1h \ 4h | down | range | up |
  |---|---|---|---|
  | down | 45,528 | 13,766 | 397 |
  | range | 10,098 | 81,764 | 8,995 |
  | up | 473 | 11,100 | 39,566 |

- Disagreement is about 1h "trend" vs 4h "range", in both directions.

**MRA-NN-3.** Reported arms:

| arm | Part A | Part B |
|---|---|---|
| overall coverage | 0.77 | 0.82 |
| weekend / weekday | 0.72 / 0.80 | 0.81 / 0.82 |
| Christoffersen independence p | 0.27 | 0.83 |
| 24h 00:00 coverage | 0.71 (17) | 0.75 (24) |

## Later reads (IP-1; frozen `modelrisk.later` / `modelrisk.sig` / `modelrisk.nn`; ledger b167d46)

| id | read on or after | needs |
|---|---|---|
| MRA-SIG-2-L | 2027-07-02 (origins 2027-01-01..06-29) | lake 1h / 4h / 1d bars (passive) |
| MRA-NN-3-L | 2027-04-03 (v1 lines 2027-01..03) | the live_nn loop |
| MRA-NN-2-L | 2027-04-03 | the live_nn loop |
| MRA-TZ-3F | when 30 spec A stream trades entered from 2027-01-01 have closed (backstop 2027-12-31) | desk sessions writing peg_checks.json before flow_3s is pruned; trend_sleeves.walk sha unchanged (1bd8710278d69fb5) |

## Mistakes and deviations

- **The registered decision for MRA-SIG-2 is too blunt.** It says "correct the printed daily sigma by the measured variance ratio". The registered statistic measures the scale of sigma-unit moves, not the variance level. Post hoc, the level is unbiased. The verdict stands as recorded. The decision is narrowed below.
- **The ideation's premise was wrong in two places** (found by the premise step, not after the results):
  - the gate's sqrt(24) stop placement is dormant;
  - the card uses a 168h sample sd, not robust_bc.
- **Code changed between the premise and the registration.** `sig.hod_stat` was changed after the premise commit and before registration: hours without rows broke the Wald test on synthetic data. The block discloses it, and the frozen hash is the registration's.
- **Part A of the NN split is sparse** (242 1h rows; 4-7 lines per hour at 9-20 UTC). That is why the later reads exist.
- **Two tight passes.** MRA-REG-2 passes the 20 % bar by 1.2 and 1.4 points. HOD's IS spread (0.108) is just above 0.10, and max-minus-min is biased upward. Both pass by the registered rules.
- **Bookkeeping.** The PIT script printed its row lists (cosmetic). Local main was moved by compare-and-swap after each push; the working tree was not checked out. My block was appended to the working-tree `research/hypotheses.yaml` so that `record()` could find the ids.

## What the desk should do

- **MRA-SIG-2 (supports):** do not rescale sigma levels; stops and ranges are unbiased in aggregate. Label `tools.market_state`'s "24h move in sigma units" as about 15 % too large on average, more in quiet periods. Or replace sqrt(24) x the 1h sigma with a mean-reverting 24h forecast. That is a tool version change (desk). MRA-SIG-2-L re-reads 2027-H1.
- **MRA-SIG-2-HOD (supports):** optional. If the sigma-unit readout is corrected, use an hour-of-origin factor (12 UTC origins under-state most). Tool version (desk).
- **MRA-REG-2 (supports):** annotate, or re-derive on 1h cells, the cell rules whose evidence used 4h labels before the gate and the packet apply them to live 1h cells. Most disagreements are trend vs range. Desk.
- **MRA-NN-3 (contradicts):** no "too narrow in high vol" caveat is needed. The post hoc low-vol under-coverage (0.69 / 0.77) would need its own registered id. **USER decision** for any packet change.
- **MRA-SIG-2-CARD (inconclusive):** keep the card's estimator. Its IS bias (0.21) is similar to the primary's and has the same cause. H-CH3D-1 depends on the card, so any change is a new card version.
- **MRA-SIG-2-QL (inconclusive):** no reason to switch to the native 1d sigma.
- **MRA-NN-2 (inconclusive):** keep the rolling 24h band for now; MRA-NN-2-L decides. A label change would be a packet change (**USER decision**).
- **MRA-NNV2 (inconclusive):** keep v1 in the packet. Switching is a **USER decision** (new LLM track record).
- **MRA-TZ-3F (prospective):** nothing now. Keep desk sessions running so the peg cache is written before flow_3s pruning.
