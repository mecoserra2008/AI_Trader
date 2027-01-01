# WKIEV premise (D-WKIEV-P): Saturday option rows, reproductions and real-design null checks

**Programme.** WKIEV, IDEATION-22 2027-01-02a (commit f450e59), programme 1, charter v4. Code: src/ai_trader/research/wkiev/ (common, stats, premise, run, later; frozen at this commit). Output: data/research/wkiev/premise.json, **23 / 23 checks pass**. Every job ran under the governor (light slot, `--mb 600`, 1 thread). No Saturday, Sunday, Friday or holiday lev was computed: coverage reads only `day`, `ok`, value presence and matched counts, and every null and size check runs on relabelled ordinary Tuesdays (and Thursdays) or on HOLOPT's cluster-shift placebo worlds of ordinary weekdays. The option files were not opened; the programme reads OPTREL's built day rows.

## Coverage (part a)

| segment | Saturdays | ok w1 row | usable (>= 2 matched) | mean matched | fit source | Sunday / Friday usable | relabel Tuesdays | NYSE holidays usable |
|---|---|---|---|---|---|---|---|---|
| 2020 | 52 | 47 | 41 | 4.15 | OPTW2 47 | 33 / 40 | 33 | 7 |
| 2021-22 | 105 | 105 | 95 | 4.12 | OPTW2 105 | 89 / 95 | 85 | 18 |
| 2023-24H1 | 78 | 78 | 75 | 4.47 | OPTW2 78 | 74 / 75 | 68 | 15 |
| 2024H2-26H1 | 104 | 104 | 93 | 4.26 | OPTW2 104 | 93 / 93 | 88 | 21 |
| HO (to 12-17) | 24 | 24 | 21 | 3.86 | OPTW2 19, OPX 3, SVIX 2 | 21 / 21 | 19 | 3 |

The Saturday matched set is the ideation's: the Tuesday, Wednesday and Thursday of the Saturday's week and of the two adjacent weeks, not a NYSE holiday, no CPI / NFP / FOMC date within 3 calendar days, same side of the 2026-07-01 cut. About 10 % of Saturdays lose their matched set to the release exclusion (ideation pilot counts 47 / 105 / 78 / 104 / 24 were rows, not usable events). Saturday fits are as good as midweek fits (median RMSE 0.0092 / 0.0082 / 0.0045 / 0.0032 vs midweek 0.0111 / 0.0072 / 0.0047 / 0.0038; same-day hour-07 fit 85-96 %). ETH: 75 usable Saturdays in 2024H2-26H1, 21 in HO. bn1h RV_08 covers every Saturday from 2021 (none in 2020). The RMSE arm's cut is HOLOPT's (IS q90 0.014786, n_strikes >= 5).

## RB-1 reproductions (part b)

- **HOLOPT:** the pooled IS holiday lev rebuilt from frozen holopt code on OPTREL's rows is **-0.15966** on 61 holidays, equal to the stored value to 1e-12; period means +0.0370 / -0.1207 / -0.1268 / -0.2821 equal to 1e-12.
- **OPTREL:** every stored NFP and CPI event lev is rebuilt from OPTREL's frozen `events()` on the stored rows with max |diff| 0.0; the named day 2025-06-11 (CPI) is +0.23731 rebuilt and stored.
- **Ledger:** O6FOMC maps to OPTIONS on origin's trials.yaml (n_trials OPTIONS 1,250, PROGRAM 14,066 at the premise).

## PS-1(d): null families on the real design (part c)

Every rule is checked on worlds that keep the real design: relabelled ordinary Tuesdays (each Tuesday against its Saturday's matched set minus itself, cell means removed so the true effect is zero) resampled in **26-week blocks**, a block length that is not one of the line families (4-week blocks in HO, whose ~20 rows a 26-week block would cover whole). Size tolerance 0.06, fixed before the check.

**Level (MEC-IEV-WKND).** Four families for each cell mean: A the centred 4-week block bootstrap, S studentized (t with n_blocks - 1 df on the block-bootstrap se), W 13-week block worlds, B the relabelled-Tuesday design null (in the premise, Thursdays stand in for Tuesdays because Tuesdays are the pseudo-Saturdays). **Two single families were liberal:** B alone rejected 7.6 % in 2023-24H1 and W alone 16 % in HO. The registered line is the most conservative of the four families. Sizes with it: 0.000 / 0.004 / 0.030 / 0.001 per IS cell, 0.012 in HO, joint four-cell pass 0.000, pooled contradiction 0.018. Power of the joint rule: 0.001 / 0.27 / 1.00 at a per-cell lev of -0.05 / -0.10 / -0.20; HO 0.08 / 0.28 / 0.84.

**Trend (MEC-IEV-WKTREND).** The OLS slope of lev on years since 2020-01-01 and its Newey-West t (lag 4), against P (era labels permuted in 13-week blocks), T (the same permutation of the HAC t) and W (planted-zero-trend worlds: period means removed, residuals resampled in 13-week blocks within each period at the real times). Pass needs slope < min(P, W) q05 **and** t < min(T, WT) q05 **and** lev(2024H2-26H1) - lev(2021-22) < 0. No single family was liberal on the 26-week worlds (0.002-0.012). Final size 0.002 pass, 0.001 contradiction. Power 0.23 / **0.85** / 1.00 at -0.015 / **-0.03** / -0.05 per year (the spec's -0.03 is recovered with power 0.85, above the ideation's 0.45). HO rule (HO mean - 2021-22 mean, families A, S, W): size 0.006, power 0.05 / 0.19 / 0.74 at -0.05 / -0.10 / -0.20.

**Holiday vs Saturday (MEC-IEV-HOLWK).** Delta = sum_s w_s (lev_hol,s - lev_sat,s), w_s the period's holiday share. Families: A holiday clusters bootstrapped (in the premise replaced by the placebo, since no holiday value is read) minus the Saturday block bootstrap; PL HOLOPT's cluster-shift placebo worlds minus the Saturday block bootstrap; S studentized on A's se (56 clusters); W placebo minus 13-week Saturday worlds. On independent placebo-and-Tuesday worlds every single family sat at 0.052-0.056 and the final rule at **0.052 pass / 0.057 contradiction**: inside the tolerance but above the nominal 0.05 (disclosed; the HOLOPT lesson applies, and the most conservative line is registered). Power 0.20 / 0.46 / 0.93 at Delta +0.05 / +0.10 / +0.20. HO (3 holidays against 21 Saturdays): size 0.042, power 0.07 / 0.10 / 0.20.

## IP-1

All three holdouts have power below 0.5 at the middle effect: WKND HO 0.28 at -0.10, WKTREND HO 0.19 at -0.10, HOLWK HO 0.10 at +0.10. So each id gets a later read on the 2027 Saturdays and holidays (MEC-IEV-WKND-L, MEC-IEV-WKTREND-L, MEC-IEV-HOLWK-L; wkiev.later, frozen here, pins in data/research/wkiev/pins_later.json; read on or after 2028-01-10). They need 2027 BTC option fits, as HOLOPT's later reads do (IDEATION-22 data gap 2): that is a user decision, and nothing was downloaded.

## Fixes before registration (disclosed)

1. **Relabel-Tuesday filter.** The first pass kept only Tuesdays with no CPI / NFP / FOMC within 3 days, which left 19-46 per cell (the check `tue_usable_ge_30` failed). The filter is now HOLOPT's ordinary-day definition (not a holiday, not a release day): 33 / 85 / 68 / 88 / HO 19. The Saturday matched rule is unchanged.
2. **Degenerate HO worlds.** A 26-week block on HO's ~20 rows gave every world the same mean (HO size and power 0 or 1). HO worlds now use 4-week blocks.
3. **Liberal single families** (B in 2023-24H1 at 7.6 %, W in HO at 16 %): every registered line is the most conservative over all families, as HOLOPT / HOLMM required.
4. **Seen, disclosed:** HOLOPT's holiday lev (pooled -0.160, periods +0.04 / -0.12 / -0.13 / -0.28, HO -0.42) is the holiday side of MEC-IEV-HOLWK. No Saturday w1 or lev has been tabulated by any programme; H-W7's 7-day-option weekend reading is seen.

Nothing was downloaded. There were no lake writes and no exchange calls, and no config, crate, desk code, scripts/ops, frozen programme code, engine, gate, desk loop or process was touched.
