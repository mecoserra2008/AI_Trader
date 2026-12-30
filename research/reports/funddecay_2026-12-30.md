# FUNDDECAY results (2026-12-30)

Programme FUNDDECAY (IDEATION-14, research/ideation/2026-12-30c_candidates.md, programme 2; specs in 9cedd84). Premise D-FUNDDECAY-P cd81b3a (research/reports/funddecay_premise_2026-12-30.md), registration ad4b52a, ledger 2ce7750, all before any statistic. The run code is the code frozen at the premise; RB-1's gate passed (43 / 43 premise checks), the allperp manifest and DBTFUND's F8 inputs were unchanged, and READAUD's timestamp eligibility equalled fread's own columns on every extreme row.

## Verdicts

| id | role | llm_in_sample | clean_holdout | overall | decisive p (bootstrap / analytic) | prior |
|---|---|---|---|---|---|---|
| OSA-FPHI-REFIT | primary | supports | supports | **supports** | 0.0005 / 5.6e-12 | 0.133 |
| REP-DECAY-DBT | secondary | inconclusive | inconclusive | **inconclusive** | 0.93 / 0.93 | 0.067 |
| D-FUNDDECAY-0 | descriptive | | | (all premise checks pass) | | |
| OSA-FPHI-REFIT-L | later read | | read on or after 2027-07-01 | pending | | 0.133 |
| REP-DECAY-DBT-L | later read (IP-1) | | read on or after 2027-07-08 | pending | | 0.067 |

- **Multiple testing.** The primary uses its raw p. Holm over {REP-DECAY-DBT} is its raw 0.93. Holm over both ids: OSA 0.0010 (analytic 1.1e-11), REP 0.93.
- **Sidak at the ledger counts** (FORECAST 1,553, PROGRAM 13,852): OSA 0.54 / 0.999 on the bootstrap p, which is floored at 1 / 2,001, and 8.7e-9 / 7.7e-8 on the analytic p.
- **tier3a** is false for every id. None of them is a trading rule (tier3a_eligible false).

## OSA-FPHI-REFIT: one pooled phi makes the median 24 h cost honest

**Fit.** On IS D(phi) (Bybit allperp crypto perps, decile extremes, cost positive under 0.85 and under phi), median calibration picks **phi_hat = 0.40** per 8 h. That is not a grid end. The objective |median ln(realised / cost)| is 0.27 at 0.25, 0.09 at 0.35, 0.001 at 0.40, 0.10 at 0.45 and 0.88 at the desk's 0.85. D(0.40) has 19,927 IS rows (686 symbols, 481 days) and 7,141 HO rows (519 symbols, 174 days).

| segment | median ln(realised / cost), refit | 90 % (day / symbol clusters) | under 0.85 | calibration gain | payer received | decisive p |
|---|---|---|---|---|---|---|
| IS (fit sample) | -0.001 (ratio 1.00) | [-0.054, 0.041] / [-0.035, 0.030] | -0.840 (0.43) | 0.839 | 20.6 % | 0.0005 |
| **HO** | **-0.024 (ratio 0.98)** | **[-0.065, 0.012] / [-0.069, 0.016]** | -0.835 (0.43) | 0.811 | 21.1 % | 0.0005 |

- **Size of the change.** In the holdout the desk's 0.85 cost is a median 2.3x the realised 24 h funding of the paying side. The 0.40 cost is calibrated, and its interval sits well inside [ln 0.8, ln 1.25].
- **Materiality.** The refit moves the printed cost by a median ln -0.93 (to about 0.40x). 96 % of rows move by at least 20 %, so H-AUD-DECAY's 20 % bar is met.
- **IS is in-sample by construction**: the fit zeroes its median, as disclosed at registration.
- **The premise's power was conservative.** Under the Binance pilot's drift it put the band power at 0.53. Bybit showed no comparable drift: the IS -> HO change under the refit is -0.02.
- **Accuracy** (descriptive, not the claim):
  - mean NAE improves (1.35 -> 1.21 IS, 1.86 -> 1.71 HO; bootstrap p 0.004 / 0.0005);
  - median |ln ratio| gets slightly worse (1.01 -> 1.05 IS, 0.96 -> 0.98 HO).
- **Sign flips.** Under 0.40, 23 % (IS) and 18 % (HO) of the rows with a positive 0.85 cost print a carry gain instead. The payer still paid net in 55 % / 52 % of them, so the refit's sign call there is a coin flip. These rows are outside D(0.40) and not scored by the claim.

### Arms (descriptive, never the verdict)

| arm | IS | HO | reading |
|---|---|---|---|
| 4 h perps, pooled 0.40 (own fit 0.36) | -0.081 | -0.130 (own phi -0.060) | calibrated or slightly over |
| **8 h perps, pooled 0.40** (own fit 0.50) | **+0.192** | **+0.369** (own phi +0.068) | the pooled phi **understates** 8 h perps by about 1.45x in HO |
| 1-2 h perps (own fit 0.14) | -0.433 (pooled) | 4 rows | too few HO rows |
| 30-day decay target (own fit 0.32) | -0.001 | +0.029 | equivalent |
| ideation's objective, min median \|ln\| (0.63) | -0.447 | -0.462 | does not calibrate, as the premise showed |
| mean calibration in run-rate units (0.35) | +0.092 | +0.070 | close to the median fit |
| 7-day horizon with 0.40 | +0.248 | +0.126 | understates (0.85: -0.43 / -0.47); funding persists longer than AR(1) at 0.40 implies |
| top decile | +0.202 | +0.078 | slight understatement |
| bottom decile | -0.102 | -0.153 | slight overstatement |
| IS halves (2025-03..10 / 2025-11..2026-06) | +0.075 / -0.074 | | stable |
| fixed set S (mean on the payer's side) | -0.003 | +0.003 | calibrated |
| outside S | +0.004 | -0.246 [-0.47, -0.02] | noisy |
| READAUD's type rule (innovation as TradFi) | -0.026 | -0.044 | unchanged |
| closed perps | +0.105 | +0.068 (428 rows) | fine |
| TradFi perps | 1 row | -2.73 (48 % of payers received) | not a funding-decay market; excluded |
| **Binance with Bybit's 0.40** | +0.407 | +0.168 | **understates** (0.85: -0.26 / -0.43) |
| **Deribit with Bybit's 0.40** | +0.708 | +0.765 | **understates badly** (0.85: -0.20 / -0.24) |

**Post hoc diagnostic (not registered).** For an expected-cost view, the ratio of sums Σ realised / Σ cost over D(0.40) per unit notional (day-cluster bootstrap, B 1,000):
- **0.85 overstates the total:** 0.60 [0.53, 0.67] IS, 0.67 [0.64, 0.69] HO.
- **0.40 understates it:** 1.41 [1.28, 1.53] IS, 1.60 [1.54, 1.67] HO; on 8 h perps 2.25 in HO.
- **Why:** the rows where funding persists carry most of the money. A constant that centres the typical token-day therefore undercounts the total.
- **Not tested:** a total-calibrated phi would sit between the two, roughly 0.6-0.7. That would need its own id.

## REP-DECAY-DBT: on Deribit the 0.85 cost is about right

| segment | n (cost > 0) | median ln(realised 24 h / 0.85 cost) | ratio | 90 % (week clusters) | p_reg / companion |
|---|---|---|---|---|---|
| IS | 872 (272 weeks) | -0.155 | 0.86 | [-0.229, -0.066] | 0.93 / 0.93 |
| HO | 56 (22 weeks) | -0.044 | 0.96 | [-0.387, 0.139] | 0.83 / 0.85 |

- **Both segments are inconclusive.** The overstatement is well short of 25 %, as the premise pre-stated (0.85 / 0.93). The IS interval misses the contradiction band [ln 0.8, ln 1.25] by 0.006 at its lower end. The HO interval is too wide to contradict.
- **Arms:**
  - BTC -0.147 / +0.220, ETH -0.171 / -0.264;
  - top decile -0.079 / -0.175, bottom -0.300 / +0.377;
  - the 24 h run-rate on the same rows -0.469 / -0.372, with the 0.85 cost 0.735 / 0.741 of the run-rate.
- **Reading:** on two large coins with continuous funding the 0.85 decay is roughly calibrated. READAUD's and H-AUD-DECAY's overstatement is a property of alt-perp funding at extremes.

## Reproductions (premise, all exact)

- `desk.xs.decay_cost` = READAUD's decay7 on 345,024 origins.
- READAUD's decay-adjusted 7 d: -0.442 / -0.689. H-AUD-FREAD-24H: -1.063 / -1.192.
- H-AUD-DECAY (Binance): -0.330 / -0.532; three symbols rebuilt from raw.
- D-FPHI-QA's 29,379 / 12,071 extremes and interval cells.
- DBTFUND's F8 equals the lake. REP-FREAD-DBT's 24 h arm: -0.468 / -0.372.

## Mistakes and changes

- **Before registration (premise; disclosed in it):**
  - The first premise draft scored only the fixed set S. The counts showed S covers 51 % of eligible extremes, so the population became D(phi), H-AUD-DECAY's own population, with S as an arm.
  - The first draft kept the ideation's absolute-error gain. The Binance pilot showed it conflicts with calibration in sample, so the registered gain became the calibration gain.
  - A lake-coverage check expected 60 crypto symbols (the ideation's 92 counts TradFi). There are 55, so the check was set to 50.
  - All three changes happened before registration, and no FUNDDECAY outcome was read.
- **After the run (descriptive arms only):**
  - NAE (H-TRT-FPHI's absolute error in units of |last| x n) and the mean bias in run-rate units blow up when |last| is near zero. The Deribit arm's NAE gain is -817.
  - The premise's metric checks did not cover a near-zero |last| for these accuracy arms. Read them only where |last| is not tiny; the ratio-of-sums diagnostic replaces them for the expected-cost question.
- **Post hoc:** the ratio-of-sums diagnostic was added after the results. It is labelled post hoc and does not touch any verdict.

## Desk / user decisions (none applied)

1. **FUNDING_PHI_8H (desk; a new desk version if changed).**
   - **What supports a change:** a pooled phi of 0.40 makes the printed 24 h cost a median-calibrated forecast on Bybit perps at decile extremes, in both segments. Today's 0.85 prints about 2.3x the typical realised cost.
   - **Caveats before adopting it:**
     - (a) It understates total funding by about 1.6x (post hoc). For expected-value use, label it "typical 24 h cost", or keep 0.85 as an upper bound beside it.
     - (b) It understates on 8 h perps; the cell fit is 0.50. An interval-specific phi (0.36 for 4 h, 0.50 for 8 h) would fit both. That is a new id.
     - (c) It does not transfer to Binance or Deribit, where 0.85 is closer.
     - (d) It is not a 7-day decay.
2. **Server package cost line (user).** Same caveats. Use the median cost for display, and a total-calibrated figure if the cost enters sizing or expected return.
3. **Venue scope of the decay label (desk).** On Deribit BTC / ETH, 0.85 is about right (REP-DECAY-DBT inconclusive at ratio 0.86 / 0.96).
4. **Later reads (user).**
   - Keep Bybit funding in the lake through 2027-06-30 and Deribit perp_funding_1h through 2027-07-07.
   - An allperp funding refresh before 2027-07-01 lifts OSA-FPHI-REFIT-L's power from about 0.15 (the lake's 55 crypto perps at the pilot drift) to about 0.5. With the drift seen here (near zero), the lake read's power is about 0.9.

## Files

- **Code:** src/ai_trader/research/funddecay/ (run code frozen at cd81b3a; record.py writes the rows).
- **Outputs:** data/research/funddecay/:
  - res_refit.json, res_dbt.json, verdicts.json;
  - eligible.parquet, panel_extremes.parquet, dbt_rows.parquet;
  - posthoc_ratio_of_sums.json.
- **Records:** 5 result rows (OSA and REP x llm_in_sample / clean_holdout, D-FUNDDECAY-0 pooled); diary entries (result, decision, mistake).
- **How it ran:** every job under the governor (light, 1 thread, --mb 800). Nothing was downloaded. No lake, config, crate, engine, desk code, desk loop or process was touched.
