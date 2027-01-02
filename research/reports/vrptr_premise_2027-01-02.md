# VRPTR premise (D-VRPTR-P): BTC's front-end option state builds point in time from 2021, the inputs reproduce exactly, and both readings get calibrated lines after one amendment; power is low

**Status.** Premise of IDEATION-25 2027-01-02d (d9ee6dd) programme 6 VRPTR, charter v4. Committed alone, before registration and before any VRPTR statistic.
- **Code.** `src/ai_trader/research/vrptr/` (`common`, `premise`, `run`, `later`). `run.py` and `later.py` are frozen at this commit. Tests: `tests/test_vrptr.py` (10, offline, pass).
- **Outputs.** `data/research/vrptr/premise*.json` and `states.parquet` (git-ignored, about 3 MB).
- **How it ran.** Every job ran under the governor (light slot, `--mb 800`, 1 thread). Nothing was downloaded. No lake write (the lake's Deribit DVOL and SVI rows were read). The irreplaceable option history (`data/research/options*`, `deribit_ticks`) was not opened: OPTREL's estimator reads the fits derived from it. No config, crate, desk code, scripts/ops, engine, gate, loop or process was touched. EDGE20's, OIEXH's, DRVEXT's, OPTREL's, O6F's and DCHK19b's code was imported, never edited.
- **Not computed here.** No difference of R168 between real LOW and HIGH states, and no gated-book difference on the real gate. R168 entered only null worlds whose labels were placebo (the class series shifted in time), re-paired (circular shifts) or whose prices were random walks. `run.py`'s code paths were dry-run once on a world where every class series was shifted by 500 days (shapes and finiteness only).

## 1. The state, as built

- **w1**: OPTREL's D+1-expiry ATM total implied variance at day d 08:00 UTC (`data/research/optrel/days_BTC.parquet`). Only rows with `ok` and w1 > 0 are used. The fit's known instant is fit_day (fit_hh + 1):00. It is at or before d 08:00 on **every** ok row (2020: 314, E1: 718, E2: 541, E3: 730, HO: 169; none late). The file's `rv1` / `rv2` are **forward** realised variances (the 24 h after 08:00). They are never read.
- **RV24**: the sum of the 24 squared hourly log returns of the stream's BTCUSDT 1h bars (Binance, `bn_stream`'s screened path) closing in (d 08:00 - 24 h, d 08:00]. All 25 closes are required.
- **S_d = ln(w1_d / RV24_d)**. Both are one-day total variances. The state time is T_d = d 09:00 UTC. At a 4h close t the state is day d's with T_d <= t < T_d + 24 h (the 12:00 .. 08:00 closes). A missing day is not carried over.
- **Classes**: trailing-year terciles, H-TR-22's convention. pct_d is the share of valid values over the days (d - 365, d] that are <= x_d, with at least 180 valid days. LOW iff pct < 1/3, HIGH iff pct > 2/3. Era-pooled terciles are an arm.
- **Arms**: slope = ln(w1 / (DVOL / 100)^2 / 365), with DVOL the last lake print known by T_d under DCHK19b's W view, no older than 3 h; vrp = DVOL - RV30 (annualised points, 720 hourly returns); rr = the 25d risk reversal `deribit_svi iv_rr25_30` of event d 08:00 known by T_d (W view), aligned with the trade.
- **R168**: OIEXH's r72 at 168 h. side x (ln P_x - ln P_t) / |ln(stop / entry)|, where P_x is the stop if a 1h bar within 168 h touches it (the bar's open if it gapped through), else the close 168 h later. The rule exit is ignored. Rfix168 ignores the stop. The hedged arm uses DRVEXT's frozen replica of the card's 30-day 1h beta on BTC.

## 2. Checks (21 / 21 pass)

| check | result |
|---|---|
| EDGE20's stream | 20 symbols; 1,950 closed trades, 6 open |
| RB-1: EDGE20's counts | closed 560 / 469 / 790 / 131, open 0 / 0 / 0 / 6: **exact** |
| RB-1: SIDEH's pilot counts (IDEATION-25 section 2, from SIDEH's trades.npz) | BTC / ETH / SOL closed longs and shorts in every era: **exact** (12 / 12) |
| RB-1: OIEXH's open-state counts | states 40,282 / 33,692 / 49,130 / 13,050, trades and finite R72: **exact** |
| `r_h` at 72 h = OIEXH's frozen `r72` | on all 136,154 states |
| RB-1: OPTREL's w1 | rebuilt in memory by O6F's estimator (Ctx3 + fix_ext + price_day, 2,543 days): max abs log difference **0.0** on 2,472 pairs, ok flags 2,543 / 2,543; OPTREL's file = O6F's rows on O6F's 375 pairs (0.0) |
| RB-1: the lake DVOL | B view = FEEDQA's frozen input on all 101,158 common rows (max diff 0.0); DCHK19b's table holds the 302 late DVOL keys its late_keys.json states (151 BTC); the W view moves exactly those 302 rows' known_ts |
| w1's fit known by 08:00 | 100 % of ok rows in every era |
| S classed on >= 90 % of days, E2 and E3 | E2 541 / 547, E3 730 / 730 |
| state coverage >= 0.90, E2 and E3 | 0.990 / 1.000 |
| >= 300 LOW and HIGH states per IS era | E2 11,795 / 10,847; E3 17,155 / 14,833 |
| re-pairing worlds | 248-352 admissible shifts per era |
| MEC nulls: out-of-design resampled <= 0.06; raw in design <= 0.05; raw fresh <= 0.10; RW fresh <= 0.10 | all pass (after amendment A1) |
| OVL: the gate's day on-share in [0.15, 0.50] (E1-E3) | 0.304 / 0.309 / 0.310 |
| OVL: placebo gates match the real on-fraction (0.05) | G1 and G2 0.3375 = real 0.3375 (exact by construction) |
| OVL nulls: out-of-design false rates <= 0.10 | 0.02-0.08 in every cell |

**The check list was adjusted once before this commit (disclosed).** The pre-written coverage check asked for 90 % of days classed in E1-E3. E1 fails it (538 of 730 days) for a structural reason. The stream's Binance 1h bars, and every bn1h file on disk, start on 2021-01-01, so RV24 and S exist only from 2021-01-02. The trailing window then needs 180 days, and E1's first class is on 2021-06-30. The check now covers E2 and E3, the verdict eras. E1 stays an arm with 0.84 state coverage. **The ideation's 2020 arm cannot be built.** The stream holds no trades in 2020 and there are no BTC 1h bars for RV24. w1 itself exists for 314 days of 2020.

## 3. Coverage per era, and structural breaks (outcome-free)

| era | days | w1 ok | S | DVOL | 25d RR | S classed | on-share LOW / MID / HIGH | S q10 / q50 / q90 | median ln w1 / ln RV24 |
|---|---|---|---|---|---|---|---|---|---|
| E1 2021-22 (arm) | 730 | 718 | 717 | 648 (from 2021-03-24) | 730 | 538 | 0.29 / 0.29 / 0.41 | -0.49 / +0.33 / +1.15 | -6.62 / -6.99 |
| E2 2023-24H1 | 547 | 541 | 541 | 547 | 547 | 541 | 0.36 / 0.33 / 0.31 | -0.84 / +0.31 / +1.43 | -7.66 / -7.96 |
| E3 2024H2-26H1 | 730 | 730 | 730 | 730 | 730 | 730 | 0.34 / 0.35 / 0.31 | -0.95 / +0.16 / +1.12 | -7.67 / -7.81 |
| HO 2026-07 .. 12-17 | 170 | 169 | 169 | 167 | 149 | 169 | 0.34 / 0.32 / 0.34 | -0.96 / +0.05 / +1.06 | -8.05 / -8.21 |

- **Level breaks.** The front end's implied variance fell by about a factor of 3 from E1 to E3 (median ln w1 -6.6 -> -7.7 -> -8.1). Realised variance fell with it. The OPTW2 fits' quality also changed across eras: OPTREL's median fit RMSE was 0.0073 / 0.0048 / 0.0037 and strikes 7 / 10 / 10. The trailing-year classes absorb level drifts, so each era's on-shares stay near a third. Only E1's HIGH share (0.41) departs, in the early months after the class series starts.
- **S is a fast state.** HIGH runs last 1.6 days and LOW runs 1.5 days on average. Consecutive days share a class 35 % of the time, against 33 % for an independent draw. The slope arm is slightly slower (2.2 days). vrp (6.8 / 8.1 days) and the 25d RR (7.9 / 8.5 days) persist. RV24 is noisy, so S is mostly a statement about the last day's move.
- **The four states are nearly orthogonal.** The percentile correlations are S~slope -0.02, S~vrp +0.07, S~rr +0.01, rr~vrp +0.20.
- **The 25d RR history exists.** It is the daily 08:00 fit (vintage `btf_svi_v2`, 2020-01-01 .. 2027-01-01, 2,558 rows). The RR arm (VAR 10) therefore runs. 27 live-phase RR keys are late under the W view, so 21 HO days lose RR at 09:00. On trailing terciles the RR is trend-dominated (E1 LOW 52 %, E2 HIGH 58 %), so the aligned-RR arm's classes are unbalanced.

**State counts (no R168 contrast).** LOW / HIGH states with a finite R168: E1 9,788 / 13,949; E2 11,795 / 10,847; E3 17,155 / 14,833; HO 4,276 / 4,086. Distinct LOW / HIGH state days are E2 196 / 169, E3 251 / 226 and HO 58 / 58. The state is common to every open coin on a day, so the effective sample is a few hundred days per era, not tens of thousands of states.

## 4. PS-1(d): MEC-IVTS-TRGATE

**Statistic.** D = mean R168(LOW) - mean R168(HIGH), over the era's states. t = D / se, with se CR1 over 30-day state-time blocks (OIEXH's frozen contrast_t).

**Null families.** The widest line over all of them is registered: lo = the smallest q05, hi = the largest q95.
- **A, DRVEXT A1**: S's day-class series shifted by at least 90 days (circular over its 1,997-day span). The blocks are centred and resampled 250 times per shift, 40 shifts, both signs.
- **B**: circular re-pairing, B 30 / 90.
- **C**: raw shifted worlds, 200 in design, both signs and one-sided (DRVEXT's A1 fix).
- **RW, stop-geometry random-walk price worlds.** Every calendar day's hourly bar moves of every coin are multiplied by one common random sign (a flip swaps high and low). Each coin keeps its volatility path, gaps and within-day co-movement, while direction across days is random. The stop stays at the real log distance from the state's close. Labels are real. Raw, both signs and one-sided.

**Amendment A1 (premise run 1, before registration).** Run 1 used 150 RW worlds in design and 40 fresh ones. In E3, 5 of the 40 fresh RW worlds passed the line (12.5 %, above the 10 % bound). The RW family's t is wider there (sd 1.22), and its q95 was estimated too coarsely. Run 2 (registered) uses 400 worlds in design and 100 fresh ones. Its fresh false rates are 0.04 / 0.09 (E1), 0.05 / 0.00 (E2), 0.03 / 0.02 (E3) and 0.05 / 0.025 (HO), pass / contradict.

| era | **lo** | **hi** | A | B30 | B90 | C both | C one-sided | RW both | RW one-sided | DRVEXT's families only |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 (arm) | **-1.855** | **+1.871** | +-1.85 | +-1.48 | +-1.57 | +-1.71 | -1.62 / +1.76 | +-1.85 | -1.85 / +1.87 | +-1.85 |
| E2 | **-1.824** | **+1.824** | +-1.82 | +-1.78 | +-1.66 | +-1.80 | -1.68 / +1.82 | +-1.54 | -1.59 / +1.51 | +-1.82 |
| E3 | **-1.935** | **+1.861** | +-1.85 | +-1.74 | +-1.67 | +-1.69 | -1.66 / +1.84 | +-1.86 | -1.94 / +1.83 | +-1.85 |
| HO | **-2.746** | **+2.746** | +-2.69 | +-2.65 | +-2.75 | +-1.86 | -1.89 / +1.60 | +-2.02 | -2.02 / +1.99 | +-2.75 |

- **No miscalibrated rule was proposed.** The ideation's rule was already 'above the calibrated line'. The raw placebo worlds have a t mean of +0.09 to +0.11 in E1-E3. That is a small skew, and the one-sided family absorbs it.
- **A bare normal t (+-1.645) would falsely pass or contradict** 5.4-7.7 % on the raw placebo worlds and 4.4-9.2 % on the RW worlds (HO contradict 9.2 %). DRVEXT's families alone would leave the RW worlds at 5.2 / 5.8 % (E1). The registered lines hold at or below 5 % in design for every family.

**IP-1 power** (the smallest over A, B, C and RW; the effect is added to the LOW states):

| effect on D | E1 (arm) | E2 | E3 | joint IS | joint IS x 0.5 (DCHK22) | HO |
|---|---|---|---|---|---|---|
| +0.10 R168 | 0.09 | 0.09 | 0.15 | 0.01 | 0.007 | 0.00 |
| **+0.20 R168 (pre-stated)** | 0.20 | **0.26** | **0.35** | **0.09** | **0.05** | **0.02** |
| +0.30 R168 | 0.34 | 0.54 | 0.58 | 0.31 | 0.16 | 0.05 |

- The ideation assumed 0.20. The premise gives 0.09 jointly at the pre-stated effect, and **0.05 after DCHK22's haircut**. The state is shared by every open coin and changes daily, and R168 windows overlap seven days. **The modal outcome is inconclusive.** Only effects of 0.3 R168 or more are detectable at all.
- **HO power 0.02 < 0.5, so the later read MEC-IVTS-TRGATE-L is registered.** It uses EDGE20's frozen 2027 stream (the lake's Bybit universe L), states at 4h closes in [2027-01-04, 2027-07-01), and the premise's HO lines -2.746 / +2.746. It reads on or after 2027-09-14 via `vrptr.later.read_mec`.
  - It needs w1 for 2027 from O6F's estimator, which requires the BTC option fits extended through 2027-06 (ideation section 9, gap 7: a user-approved refresh).
  - It is data-failed with fewer than 120 w1 days in the window, fewer than 300 LOW or HIGH states, or no BTCUSDT bar opening on or after 2027-09-06.

## 5. PS-1(d): OVL-IVTS-GATE

**Book.** EDGE20's 3-slot book: candidates from 2021-01-01, first come, the live sector clause with btc_beta, no re-entry. The gated book refuses every candidate whose entry-time S class is HIGH, before the slot check. On the real gate, 220 / 118 / 300 / 44 candidates would be refused (E1 / E2 / E3 / HO) and 105 / 12 / 0 / 8 have no state; no book difference was formed. D = S_gated - S_ungated (net R per day of admitted closed trades, by entry), over every 30-day block. t uses EDGE20's CR1 t_stat. The verdict cell pools the blocks of E1-E3.

**The naive reading is miscalibrated (fixed before registration; the DCHK22 lesson).** Refusing a third of the entries of a book whose trades have a positive mean R lowers R per day mechanically. So placebo gates are not centred on zero.
- Pooled IS: the placebo t has mean -0.82 (G1) and -0.92 (G2), and D > 0 in only 8-10 % of placebo worlds.
- A bare reading against zero (t < -1.645) would falsely contradict 7.5-9.0 % in IS and 8.3-9.3 % in HO. In E1, where the placebo t is centred at +0.25, a bare t would falsely pass 5.3-5.8 %.
- **Registered:** lines from placebo gates with the real gate's on-fraction and persistence. G1 shifts S's day-class series by at least 90 days. G2 is a run-length-matched random gate: the real gate's on-runs and off-runs are shuffled separately and re-interleaved. 400 worlds per family; the widest q05 / q95 per cell. The ideation's 'EDGE20's widened design-null lines' were built on placebo same-bet structures and do not apply to a gate.

| cell | **lo** | **hi** | G1 t mean / sd | G2 t mean / sd | fresh false pass / contra (G1; G2) | bare t false pass / contra (G1; G2) |
|---|---|---|---|---|---|---|
| E1 | -1.040 | +1.787 | +0.25 / 0.82 | +0.23 / 0.80 | 0.04 / 0.02; 0.04 / 0.04 | 0.058 / 0.003; 0.053 / 0.010 |
| E2 | -1.670 | +0.687 | -0.70 / 0.74 | -0.82 / 0.65 | 0.04 / 0.03; 0.04 / 0.05 | 0.023 / 0.023; 0.003 / 0.053 |
| E3 | -1.390 | +1.273 | -0.37 / 0.78 | -0.48 / 0.75 | 0.06 / 0.06; 0.06 / 0.05 | 0.023 / 0.010; 0.008 / 0.020 |
| HO | -1.897 | +0.979 | -0.27 / 0.91 | -0.31 / 0.95 | 0.06 / 0.04; 0.05 / 0.07 | 0.013 / 0.083; 0.013 / 0.093 |
| **IS (E1-E3, verdict)** | **-1.735** | **+0.386** | -0.82 / 0.65 | -0.92 / 0.64 | 0.08 / 0.06; 0.06 / 0.05 | 0.010 / 0.075; 0.005 / 0.090 |

**IP-1 power** (the smaller of G1 and G2; a planted + effect in R per day): IS 0.10 / **0.20** / 0.44 at +0.01 / **+0.02** / +0.04. That is **0.10 after DCHK22's haircut** at the pre-stated +0.02. HO 0.09 / 0.15 / 0.32. **HO power 0.15 < 0.5, so OVL-IVTS-GATE-L is registered.**
- It uses the same 2027 stream and the book's labels as EDGE20's OVL-CLUSCAP-WS16-L builds them, with entries in [2027-01-04, 2027-06-28), the premise's HO lines -1.897 / +0.979, and a read on or after 2027-09-14.
- It is data-failed as above, or with fewer than 40 candidates or fewer than 4 'lab' origins.

## 6. What registers

- **MEC-IVTS-TRGATE** (mechanical, prior 0.133 = min(0.20 / 1.5, 0.26); family tr_bias, H-TR-22's label -> TREND, n_trials 2,049).
  - Per era: supports iff D > 0 and t > hi; contradicts iff D < 0 and t < lo.
  - IS supports iff E2 and E3 both support, and contradicts iff both contradict (the ideation's 'in both'). E1 is an arm.
  - HO supports iff IS supports and HO passes; HO contradicts iff HO contradicts.
  - p_sup / p_con = the largest over the families.
  - Companions (no verdict weight): class means (LOW / MID / HIGH); longs, shorts and the side-stratified D (CHML's lesson); BTC-hedged R168 on non-BTC states; Rfix168; the slope, vrp and aligned-RR arms; S on era-pooled terciles; BTC-only and non-BTC states; trade-weighted D; P(R168 < -0.5).
- **OVL-IVTS-GATE** (overlay, prior 0.03 = min(0.10 / 3, 0.03); family TRISK, EDGE20's label -> TREND_OVERLAY, n_trials 178).
  - The pooled IS cell supports iff D > 0 and t > +0.386, and contradicts iff D < 0 and t < -1.735.
  - HO supports iff IS supports and HO has D > 0 and t > +0.979; HO contradicts iff D < 0 and t < -1.897.
  - Companions: per-era cells; the refused trades' mean R in the ungated book; gates on the slope and vrp arms.
  - tier3a only after a clean holdout pass net of costs.
- **Multiplicity**: Holm over the two ids; Sidak at TREND 2,049, TREND_OVERLAY 178 and PROGRAM 14,151.
- **Later reads**: MEC-IVTS-TRGATE-L and OVL-IVTS-GATE-L (section 4 and 5).
- D-VRPTR-P: DESKAUD, descriptive.

## 7. Caveats and pins

- **One proxy.** The history uses Binance 1h bars for RV24 and the trades. The later reads use the card's own Bybit bars.
- **w1 comes from fits.** w1 is a fit on hour-07 trade aggregates (OPTW2 svi), then the SVIX tick fits after 2026-12-04. Its quality rises across eras.
- **Dependence.** Every open coin shares one state per day, and R168 windows overlap seven days. The 30-day block CR1 carries that dependence. The HO has 6 blocks.
- **Seen before writing.** The ideation's seen numbers, H-TR-22's contradiction in particular (trend paid less at high DVOL percentile). No front-end state split of any trend outcome has been computed.
- **Pins (sha256 of inputs)** are in `premise.json`: optrel/days_BTC.parquet, o6fomc/days_BTC.parquet, the edge20 and oiexh premise outputs, dchk19b's late keys, FEEDQA's DVOL input, the oiexh, drvext, dchk19b wrap and edge20 book code, states.parquet and the 20 bn1h files.
