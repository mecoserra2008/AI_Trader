# ETHOPT premise (D-ETHOPT-P): ETH option fits on every CPI, NFP and FOMC day since 2024-11-21, OPTREL reproduced, and the null behaviour of the registered rule

2027-01-01. IDEATION-20 (2026-12-30i, d560ecc) programme 5, charter v4. Code `src/ai_trader/research/ethopt/` (common, build, stats, premise, run, later, record), outputs `data/research/ethopt/` (rows, premise*.json, pins_later.json; 0.1 MB), tests `tests/test_ethopt.py` (7, offline, pass). Every job ran under the governor (light slot, 1,200 MB, 1 thread). **19 / 19 checks pass (all_pass true).** Committed alone, before registration and before any ETHOPT statistic.

**What was not read.** No ETH event-day w1 or lev was computed. Event days enter only as counts, matched-day counts and fit diagnostics (strikes, hour-07 D+1 trades, RMSE, source, fit hour). RB-1 compares the rebuilt ETH w1 with O6F's own days_ETH.parquet (which holds O6F's 17 FOMC days and their matched days) through the absolute log difference only. The option files (data/research/options*, opx, deribit_ticks) were not opened: O6F's estimator reads the OPTW2 fits derived from them, and the trade counts come from the derived OPTW2 rows panel. Nothing was downloaded, written to the lake, moved or deleted.

## 1. ETH rows and fit quality (step a)

- **Estimator.** O6F's, exactly as OPTREL's build: `optw3.common.Ctx3("ETH")` + `o6fomc.build.fix_ext`, then `o6fomc.build.price_day` for every calendar day 2024-11-21 .. 2026-12-17 (O6F's LAST: the D+1 expiry must settle inside the perp file). w1 = D+1-expiry ATM total implied variance at D 08:00 UTC from the svi smile fitted on the hour-07 trades (S(D, 07)), else the latest fit of that expiry within 24 h.
- **Rows.** 757 built, 754 ok (IS 587 / 587, HO 167 / 170).
- **Source labels (DCHK20's D-OPTFIT-SRC convention).** Every ok row, IS and HO, comes from the OPTW2 surface panel fitted on the ETH option history (`optw2<-options_eth`, the monthly files that run to 2026-12-23). The SVIX tick-built ETH extension starts 2026-12-24, after O6F's LAST, so no ETHOPT row uses it. Unlike BTC (DCHK20: 21 OPX rows, 13 SVIX rows after 2026-11-13), ETH has no source switch inside the test window. Every row carries its label (`src`).
- **Fit quality** (ok rows; IS / HO): median strikes 12 / 9 (p10 7 / 5); median hour-07 D+1 trades 83 / 42 (p10 35 / 17; share with >= 20 trades 0.98 / 0.86); RMSE median 0.0046 / 0.0032, p90 0.0103 / 0.0090, max 0.063 / 0.048; fit on S(D, 07) 99.5 % / 97.6 %. The feasibility checks fixed before the rows were inspected (ok share >= 0.90, median strikes >= 5, RMSE p90 <= 0.03 in IS) pass. ETH fits are thinner than BTC's but usable; the ideation's stop condition ("fits are poor") is not met.
- **Coverage per kind** (calendar days / ok row / usable with >= 2 matched days / mean matched / min matched):

| kind | IS 2024-11-21 .. 2026-06 | HO 2026-07 .. 12-17 |
|---|---|---|
| CPI | 18 / 18 / 18 / 6.0 / 4 | 6 / 6 / 6 / 5.8 / 5 |
| NFP | 18 / 18 / 18 / 5.6 / 4 | 6 / 6 / 6 / 4.8 / 3 |
| FOMC (scheduled) | 13 / 13 / 13 / 7.2 / 5 | 4 / 4 / 4 / 6.5 / 5 |

  The strict matched arm (no calendar event within 3 days) keeps every event. The pilot's "CPI 18 / 18, NFP 18 / 18, FOMC 13 / 13; HO 6 / 6, 6 / 6, 4 / 4" is reproduced as event counts. The pilot counted trades before 08:00 from the option files; the premise counts hour-07 prints on the D+1 expiry in the fit's snapshot (the fit's input). By that count two HO event days fall below 20 (NFP 2026-10-02: 16; FOMC 2026-09-16: 19). The registered rule has no trade or RMSE filter (as OPTREL); the strike-filtered arm uses the cut below.
- **Event-day fit diagnostics** (no w1): strikes 4-22, trades 16-244, RMSE 0.0005-0.048. The largest RMSE is NFP 2026-12-04 (0.048, 17 strikes), the same day DCHK20 flagged on BTC (RMSE 0.089); it lies inside ETH's IS range (max 0.063), so it is not an artefact candidate by the OPTREL / DCHK20 range rule. It is disclosed.
- **Strike-filtered arm, cut fixed here:** n_strikes >= 5, hour-07 D+1 trades >= 20, RMSE <= 0.01032 (the IS q90 of every ok row).

## 2. RB-1 (step b)

- **OPTREL's BTC lev from its rows with frozen code.** `optrel.common.events` on data/research/optrel/days_BTC.parquet gives OPTREL's res.json per-event lev for all 82 NFP and 82 CPI events exactly (max |diff| 0.0).
- **Five BTC event days re-priced from scratch** (event day and every matched day with `o6fomc.build.price_day` on a fresh `Ctx3("BTC")` + `fix_ext`), one per era and source: NFP 2021-06-04 (0.2055), CPI 2023-03-14 (1.1204), CPI 2025-06-11 (0.2373), NFP 2026-12-04 (2.4866; DCHK20 source OPX every-print), CPI 2026-12-10 (0.9376; SVIX ext). All five equal OPTREL's to 0.0. These are OPTREL's seen numbers, rebuilt.
- **Mistake caught before this commit (disclosed).** The first re-pricing did not stop at O6F's LAST (2026-12-17): it priced 2026-12-18 as a fourth matched day of NFP 2026-12-04 and gave 2.322 instead of 2.487. OPTREL's build stops at LAST by design, so the check was wrong, not OPTREL. Fixed (days after LAST dropped) and rerun: equal. Side note (descriptive, no verdict weight): with the 12-18 matched day the BTC 2026-12-04 lev would be 2.32; OPTREL's registered rule is unchanged.
- **ETH estimator vs O6F.** The rebuilt ETH w1 equals O6F's days_ETH.parquet on all 108 of its days (max |d ln w1| 0.0), and the ok flags agree on all 108.
- **Calendar.** The scheduled FOMC dates in the ETH window equal O6F's schedule (17: 2024-12-18 .. 2026-06-17 IS 13, 2026-07-29 / 09-16 / 10-28 / 12-09 HO). CPI / NFP rows use OPTREL's point-in-time calendar (schedule known before the release).
- **Ledger.** `ledger.family_of("O6FOMC")` on origin's trials.yaml = OPTIONS (n_trials OPTIONS 1,250, PROGRAM 14,038). ETHOPT takes OPTREL's registry family O6FOMC.

## 3. SEEN before registration: O6F already printed ETH's FOMC bump (disclosed; pricing fixed before registration)

O6F (research/reports/o6fomc_2026-12-27.md, H-O6F-1a) reported the FOMC implied bump per coin: "clear in BTC (+0.52) but absent in ETH IS (+0.01, 13 events); ETH HO is +0.58". That is mean(w_e / w_bar) - 1 on the same 13 IS and 4 HO ETH FOMC days, with the same estimator, O6F's matched days (which do not drop CPI / NFP days) and the ratio rather than the log. The ideation priced MEC-IEV-ETH-FOMC as mechanical 0.26 without noting it. **MEC-IEV-ETH-FOMC's IS and HO targets are therefore seen under a near-identical metric.** Fix before registration: MEC-IEV-ETH-FOMC is registered as a seen re-test (post hoc kind, prior min(0.60 / 3, 0.03) = 0.03), its result rows carry `seen_retest: true`, and the clean test is its later read MEC-IEV-ETH-FOMC-L on the 2027 meetings (prior 0.23 = 0.35 / 1.5: the seen IS near-zero lowers the analyst prior from 0.60). CPI and NFP ETH days were never printed (O6F read FOMC only; OPTREL read BTC only); they keep mechanical 0.26.

## 4. PS-1(d): the registered rule on nulls with the real design (step c)

**Rule (OPTREL's, frozen in ethopt.stats).** Per kind and segment: mean lev over events; the design null draws, per event, one matched day as the pseudo event against its other matched days (20,000 reps, two independent streams); pass iff mean lev > 0 and > the null's q95; fail iff mean lev < the independent null's q05; >= 5 IS events, >= 2 HO events. llm_in_sample supports iff IS passes, contradicts iff IS fails; clean_holdout by D2GATE's two-part logic.

**Thresholds (pass q95 / fail q05):** CPI IS 0.182 / -0.173, HO 0.331 / -0.334; NFP IS 0.211 / -0.195, HO 0.383 / -0.383; FOMC IS 0.188 / -0.187, HO 0.386 / -0.364.

**Size on real placebo days.** The pseudo null assumes the event day is exchangeable with its matched days. The premise checks this on real ETH days: each event is replaced by a random ok non-calendar day of the same weekday in its segment (no FOMC within 3 days; own frozen matched set, >= 2 days; 55-66 candidates per IS event, 14-20 per HO event), the rule is applied with the placebo set's own pseudo-null thresholds (2,000 draws each), 2,000 simulations per cell. A log bump b is added to the placebo mean for power.

| cell | size pass | size fail | b 0.1 | b 0.2 | b 0.25 | b 0.3 | b 0.4 | placebo sd of mean |
|---|---|---|---|---|---|---|---|---|
| CPI IS (18) | 0.046 | 0.031 | 0.23 | 0.62 | 0.78 | 0.91 | 0.99 | 0.095 |
| NFP IS (18) | 0.052 | 0.018 | 0.22 | 0.50 | 0.67 | 0.81 | 0.96 | 0.111 |
| FOMC IS (13) | 0.023 | 0.016 | 0.18 | 0.57 | 0.76 | 0.91 | 0.99 | 0.089 |
| CPI HO (6) | 0.023 | 0.035 | 0.09 | 0.22 | 0.32 | 0.43 | 0.66 | 0.164 |
| NFP HO (6) | 0.005 | 0.044 | 0.02 | 0.10 | 0.17 | 0.26 | 0.47 | 0.180 |
| FOMC HO (4) | 0.013 | 0.022 | 0.07 | 0.19 | 0.29 | 0.43 | 0.68 | 0.151 |

- **No liberal miscalibration.** Every cell's placebo size is at or below 0.05 (NFP IS 0.052, inside simulation error of 0.005). The pseudo null is mildly conservative for FOMC IS (0.023: placebo q95 0.154 against the rule's 0.188) and in HO. The rule is kept unchanged: it is the one the ideation named and OPTREL used, and a conservative rule cannot pass falsely. Disclosed.
- **Recovery.** An injected 0.25 log bump is recovered as 0.25 (pseudo design, within 0.02, all three kinds).
- **Power restated (IP-1).** IS at a 0.2 / 0.25 log bump: CPI 0.62 / 0.78, NFP 0.50 / 0.67, FOMC 0.57 / 0.76 (the ideation judged 0.45 / 0.30 / 0.45). BTC's E3 CPI lev was 0.23, so a BTC-sized ETH CPI bump is detected more often than not. **HO power at 0.25: CPI 0.32, NFP 0.17, FOMC 0.29, all below 0.5**, so each id gets a later read on the 2027 events (MEC-IEV-ETH-CPI-L, -NFP-L, -FOMC-L; read on or after 2028-01-10). They need a user-approved ETH option history pull for 2027 (Deribit keeps about 25 months; IDEATION-20 data gap 1), the OPTW2 fits and the ETH perp hourly file through 2028-01-01. Nothing is downloaded now.

## 5. Amendments to the ideation before registration (TW-1; none tuned on outcomes)

1. MEC-IEV-ETH-FOMC repriced from mechanical 0.26 to a seen re-test at 0.03 (section 3), clean test moved to MEC-IEV-ETH-FOMC-L.
2. Three later reads (HO power < 0.5), not only for holdouts below 0.3.
3. One IS segment (2024-11-21 .. 2026-06-30), one regime, disclosed in every id; HO events through 2026-12-17 (O6F's LAST): CPI 6, NFP 6, FOMC 4.
4. The strike-filtered arm's cut fixed (section 1).
5. Trade counts from the fit's hour-07 snapshot, not the pilot's before-08:00 option-file count; the rule has no trade filter.
6. No rule changed for size (none liberal).

## 6. Pins (sha256[:16])

events.parquet 6133404fe9cba040 (as the ideation); o6fomc/days_ETH.parquet 6daaebcad064008e; ethopt/days_ETH.parquet c7e714b351dbdc65; optrel/days_BTC.parquet 724e9f248ba41f96; optrel/res.json 67709a2a41e344db; OPTW2 ETH smiles (26 files, hash of hashes) f4f240401cef42d3; OPTW2 ETH rows (26 files) 13414b9e3f886383; optw3 cache ETH_perp.npz ec2b02f219346354. Later-read code pins (LF bytes): ethopt/stats.py 9e74a356b0590d19, ethopt/common.py 37c21d878d47e332, optrel/common.py 96805c66060b5da2, fomcx/stats.py 70c68d8e24525852, o6fomc/build.py c13b4c19e1daf78d.

Principle 1: nothing here reads an LLM decision. No config, crate, desk code, scripts/ops, engine, gate, loop or process was touched.
