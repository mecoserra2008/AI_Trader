# FUNDDECAY premise D-FUNDDECAY-P (2026-12-30)

Programme FUNDDECAY (IDEATION-14, research/ideation/2026-12-30c_candidates.md, programme 2; specs in 9cedd84) asks whether one refitted pooled decay constant makes the desk's printed 24 h funding cost (`desk.xs.decay_cost`, phi 0.85 per 8 h, fixed a priori) calibrated in the clean holdout, where 0.85 overstates (OSA-FPHI-REFIT, with the later read OSA-FPHI-REFIT-L), and whether the 0.85 cost also overstates on Deribit (REP-DECAY-DBT). This is the premise step (charter v3 PS-1 / RB-1), committed alone before the registration. IDEATION-14's exact check D-FPHI-QA (96f405e) found the pilot's extreme counts wrong and asked for restated counts and power, TradFi perps excluded or separated, and the 1 h / 2 h arms dropped or pooled; all three are done here.

- **Seen before registering:** reproductions of published numbers, allperp and Deribit counts and mechanics (features known at the origin only), synthetic metric checks, a pilot on Binance (H-AUD-DECAY's published rows) and on REP-FREAD-DBT's published Deribit 24 h arm, and code pins. No FUNDDECAY statistic was computed: no realised funding of an allperp Bybit origin was read, and no Deribit realised / decay-cost ratio. The premise panel (data/research/funddecay/premise_panel_noreal.parquet) holds no realised column, and the eligibility mechanics come from timestamps only.
- **Inputs (read-only):** data/research/allperp (1,127 funding files, 288 closed perps; manifest sha256 d4926bba...), READAUD's fread_origins / fread.json, DESKAUD-2's decay_rows / run_decay.json and the raw Binance funding files (rebuild), DBTFUND's frozen Deribit F8 inputs (checked against the lake), REP-FREAD-DBT's stored origins, IDEATION-14's D-FPHI-QA.json, and the lake's Bybit funding and instruments (coverage for the later read).
- **Code:** src/ai_trader/research/funddecay/ (common, data, premise, run, record, later), frozen in this commit. Tests: tests/test_funddecay.py (11, offline, pass).
- **Outputs:** data/research/funddecay/ (premise.json, premise_{repro,qa,synth,pilot,pins}.json, the no-outcome panel; 1.4 MB).
- **Runs:** every job ran under the governor (light slot, 1 thread, `--mb 800`, name funddecay). Nothing was downloaded, and no process, config, crate, engine, desk code, lake or archive file was touched. 43 / 43 premise checks pass.

## RB-1 reproductions (all exact)

| check | result |
|---|---|
| `desk.xs.decay_cost(last, mu, iv, 168)` against READAUD's decay7 | equal on all 345,024 stored origins (max relative difference 0.0), including BTCUSDT 2020-06-24 (8 h), 0GUSDT 2025-12-18 (1 h) and 2026-03-03 (4 h); desk phi = READAUD phi = 0.85 |
| this module's vectorised `decay_sum` | equal to `xs.decay_cost` at 168 h, 24 h and at random phi (2,000 origins, max relative difference <= 1e-12) |
| READAUD's decay-adjusted 7 d overstatement (descriptive in READAUD) | median ln(realised / decay cost) -0.4422 (ratio 0.643, n 23,636) IS, -0.6887 (0.502, n 7,154) HO; ci90 and p_reg equal to fread.json |
| H-AUD-FREAD-24H (run-rate) | -1.0628 (0.345, 32,168) / -1.1921 (0.304, 8,794); equal |
| H-AUD-DECAY (Binance, the 24 h decay cost) from its stored rows | -0.3298 (ratio 0.719, n 17,573) IS, -0.5323 (0.587, n 2,895) HO; p_reg, companion p and dropped counts equal to run_decay.json |
| H-AUD-DECAY rebuilt from the raw Binance files | BTCUSDT, WIFUSDT, ONDOUSDT: this module's generic `haud_build` equals `deskaud2.decay.build` on every column, and the eligible rows equal the stored rows (456 / 128 / 150) |
| D-FPHI-QA's restated counts (its windows, every type) | decile extremes 29,379 IS / 12,071 HO; interval cells 1 h 1,325 / 202, 2 h 578 / 1, 4 h 15,662 / 6,432, 8 h 11,808 / 5,436: equal |
| DBTFUND's Deribit F8 inputs | equal to a fresh lake build on DBTFUND's cut (BTC, ETH; 8,305 grid points each, last 2026-12-29 16:00) |
| REP-FREAD-DBT's 24 h run-rate arm (Deribit) | -0.468 (n 1,054) IS, -0.372 (n 69) HO; p_reg equal |

## Allperp counts (registered segments)

Origins are 00:00 UTC settlements with a 90-day history (READAUD's `fread.origins`). llm_in_sample: 2025-03-01 .. 2026-06-24, so every 7-day outcome window closes by the cutoff. clean_holdout: 2026-07-01 .. 2026-12-21 (7-day windows close by 12-28, before the data cut). Eligible: decile extreme, last != 0, no interval switch in [t - 7 d, t + 7 d], every settlement in (t, t + 7 d] and (t, t + 24 h] present (READAUD's `fread.eligible` plus H-AUD-DECAY's 24 h count).

| cell | origins | decile extremes | eligible | D(0.85) = cost > 0 under 0.85 | symbols / days in D(0.85) |
|---|---|---|---|---|---|
| crypto IS | 236,434 | 29,146 | 27,418 | 25,882 (top 7,483, bottom 18,399; 6,332 from closed perps) | 688 / 481 |
| crypto HO | 87,075 | 9,551 | 9,027 | 8,699 (top 2,720, bottom 5,979; 491 closed) | 522 / 174 |
| TradFi IS | 38 | 1 | 1 | 1 | 1 / 1 |
| TradFi HO | 17,563 | 2,520 | 2,517 | 2,477 | 214 / 148 |

- **Restated against the pilot.** The ideation's 171,549 IS / 61,934 HO extremes came from a tie-inclusive flag; the crypto counts under fread's flag are 29,146 / 9,551 (about a sixth), and the scored rows 25,882 / 8,699.
- **TradFi** perps are excluded from the claim. They have one IS extreme (they were listed in 2026 H2), and their zero-funding prints sit in runs (D-FPHI-QA). A descriptive HO arm reports them. Innovation-zone perps are crypto (0 % zero runs in D-FPHI-QA); READAUD's rule, which counts innovation as TradFi, is an arm.
- **Intervals.** D(0.85) rows by interval: 1 h 938 / 4, 2 h 480 / 0, 4 h 13,619 / 5,945, 8 h 10,845 / 2,750 (IS / HO). The 1 h and 2 h perps are pooled into one descriptive cell; its HO has 4 rows.
- **The scored set.** The decay cost is a positive cost under every phi only when the 90-day mean sits on the payer's side (set S). That holds for 51 % of eligible crypto extremes. 43.5 % have the mean on the receiver's side but a positive cost under 0.85: they are in H-AUD-DECAY's population, and a lower phi can turn their printed cost into a carry gain. Rows in D(phi) (cost > 0 under 0.85 and under phi), IS / HO: phi 0.3 18,498 / 6,579; 0.5 21,321 / 7,631; 0.67 23,516 / 8,294; 0.85 25,882 / 8,699.
- **Lake (later read).** 55 crypto Bybit symbols in the lake (37 TradFi excluded); 54 have funding to 2026-12-29. Their HO D(0.85) subset is 1,058 rows over 54 symbols and 171 days.
- **Deribit (H-AUD-DECAY's rows on F8).** Eligible extremes 1,060 IS / 69 HO, of which 872 / 56 have a positive 0.85 cost; 288 / 22 weeks. The 0.85 cost is a median 0.735 / 0.741 of the 24 h run-rate (known at t).

## Synthetic checks (all pass)

- The cluster bootstrap's weighted medians equal `np.median` of the concatenated drawn clusters (30 random cases, -inf values included); the bootstrap means likewise (tests).
- The median-calibration fit recovers phi 0.3 / 0.6 / 0.85 exactly on synthetic AR(1) costs with log-normal noise.
- **The ideation's objective does not calibrate.** With 25 % of payers receiving funding, the fit that minimises the median |ln ratio| (the ideation's wording) picks phi 0.61 and leaves the median ln ratio at -0.24; median calibration picks 0.48 and leaves 0.001. A median |ln ratio| minimiser centres the finite part of the distribution; the rows where the payer received sit at -inf and pull the median below it.
- The true phi passes the registered rule; phi 0.85 on a phi-0.5 world fails it and contradicts (below the band). Fewer than 30 rows: neither. More than half of payers receiving: no pass. All payers receiving: no fit.
- The set S keeps payer-side means and drops receiver-side ones, and every grid cost is positive inside it. The timestamp eligibility equals `fread.origin_features` on a series with a switch and gaps.

## Pilot (PS-1 e; seen published data, disclosed)

**Binance (H-AUD-DECAY's rows), the registered pipeline:**

| quantity | IS | HO |
|---|---|---|
| refit phi (median calibration, IS D(phi)) | 0.65 | (applied) |
| rows in D(0.65) | 15,253 | 2,598 |
| median ln(realised / cost), refit | 0.001 [-0.039, 0.037] | **-0.185 [-0.249, -0.120]** (ratio 0.83) |
| the same under 0.85 | -0.313 | -0.493 |
| calibration gain \|med y0\| - \|med y1\| | 0.312 | 0.308 |
| decisive p (registered rule) | 0.0005 (pass) | 0.196 (fails: the interval crosses ln 0.8) |
| mean NAE, 0.85 vs refit | 1.15 vs 1.36 (refit worse) | 0.81 vs 0.75 |
| median \|ln ratio\|, 0.85 vs refit | 0.558 vs 0.666 (refit worse) | 0.652 vs 0.684 |
| rows where the refit flips the cost to a carry gain | 13 % (payer paid net in 53 %) | 10 % (41 %) |

- Other objectives on Binance IS: minimum median |ln ratio| picks 0.89; mean calibration in run-rate units hits the grid edge 0.99.
- **The ideation's two conditions conflict.** The median-calibrated refit loses on absolute error in sample: realised / cost is right-skewed, and about 15 % of payers receive. A constant that centres the median moves the typical row closer and the persistent rows further away. The registered gain is therefore the calibration gain. NAE and median |ln ratio| are reported as arms.
- **Power.** Scaling the Binance HO SE (larger of day and symbol clusters, 0.041) to the allperp HO D(0.85) count gives SE 0.0225 for the HO median. The band condition's power is 0.53 at the Binance IS -> HO drift (-0.185), 1.00 with no drift, and 0.004 at READAUD's Bybit 7 d drift (-0.246; another horizon with the fixed 0.85, not the same estimator). The calibration gain has power 1.00. **Stated HO power: 0.53** (Binance, the same estimator), so the 0.20 cap applies. After this pilot the analyst prior falls from 0.55 to 0.40, so the prior is 0.133 = min(0.40 / 3, 0.20).
- **Later read.** On the lake's 55 crypto symbols (proxy 1,058 rows per half-year) the power is 0.15 at the Binance drift and 0.93 with no drift. If the user refreshes allperp, the read uses it instead.
- **REP-DECAY-DBT.** The SE of the median comes from REP-FREAD-DBT's published 24 h arm (0.050 IS / 0.154 HO, scaled to 872 / 56 rows). Shifted by ln(run-rate / cost) (median 0.735 / 0.741), the expected median ln ratio is -0.16 (ratio 0.85) IS and -0.07 (0.93) HO, against the bar ln 0.8. Power is 0.002 / 0.004, and a contradiction (interval inside the band) is possible in IS but not in HO (HO half-width 0.25). The analyst prior falls from 0.35 to 0.20, so the prior is 0.067 (replication cap 0.20). HO power is below 0.5, so IP-1 requires REP-DECAY-DBT-L, which is added to the block (power about as low; registered by rule).

## Pins

`later.PINS` holds the sha256 of 49 functions (READAUD's origins and features, the desk's decay_cost and pct_rank, DESKAUD-2's eligible / values / test / boot_median / segment_of / week_of / norm_sf, DBTFUND's funding_1h and build_f8, and this module's builders, statistics, rules and later-read functions) and two constant strings. The later reads refuse to run if a pin changed, unless run with `--allow-changed`, which records every change as a deviation. The premise checked that the pins equal the code.

## Decisions fixed here (before registration; deviations from the ideation disclosed)

1. **Fit by median calibration.** phi_hat = argmin over 0.01 .. 0.99 of |median ln(realised / cost(phi))| over IS D(phi), not the ideation's "minimise the median abs ln ratio", which does not calibrate (synthetic; Binance 0.89 vs 0.65). The ideation's objective is an arm. A grid-end choice is a failed tuning (TW-1): the claim can then contradict but not support.
2. **Calibration gain, not absolute-error gain.** G = |median y(0.85)| - |median y(phi_hat)|, paired by bootstrap. The ideation's abs-log-error gain conflicts with calibration (Binance IS); it is reported with NAE and the mean bias as arms.
3. **Population D(phi):** H-AUD-DECAY's population (cost > 0 under 0.85) where the refit's cost is also > 0. Rows where the refit prints a carry gain are counted with their realised sign. The fixed set S (mean on the payer's side, 51 %) is an arm.
4. **Contradiction on either side.** The ideation contradicts only when the refit's HO interval lies wholly outside the band on 0.85's side; a refit that overshoots is also not calibrated.
5. **TradFi excluded** (1 IS extreme); HO arm descriptive. Innovation zone counted as crypto; READAUD's rule as an arm.
6. **1 h / 2 h pooled** into one descriptive cell (4 HO rows).
7. **Clusters.** The decisive p is the larger of the day-cluster and symbol-cluster bootstrap p (B 2,000); the ideation had day clusters with a symbol companion. Analytic companions (cluster z) are reported beside each.
8. **OSA-FPHI-REFIT-L source:** the allperp files if the user refreshes them (>= 300 crypto perps to 2027-06-30), otherwise the lake's crypto perps.
9. **REP-DECAY-DBT-L** added under IP-1.
