# WKDGAP premise (D-WKDGAP-P): Sunday and Friday gap rows, reproductions and real-design null checks

**Programme.** WKDGAP, IDEATION-23 2027-01-02b (commit 47a6c07), programme 3, charter v4. Code: src/ai_trader/research/wkdgap/ (common, stats, premise, run, later; frozen at this commit; read-only imports of wkiev.common / wkiev.stats and holopt.common / holopt.stats). Output: data/research/wkdgap/premise.json, **25 / 25 checks pass**. Every job ran under the governor (light slot, `--mb 600`, 1 thread). The option files were not opened. The programme reads OPTREL's built day rows and bn1h.

**What was not computed.** No Sunday, Friday or Monday gap, and no WKLEARN coefficient on the aligned real series. Coverage reads only value presence and matched counts. The gap null checks run on relabelled ordinary Tuesdays and Thursdays, using their own demeaned gaps. The WKLEARN checks run on worlds where D is 0 by construction. RB-1 rebuilt numbers WKIEV had already printed: the Sunday and Friday implied levs and the Saturday gap.

## Coverage (part a)

Gap rows need an ok w1 row, a bn1h RV_08 with 24 complete hours, and at least 2 matched Tuesday-Thursday days that hold both values (WKIEV's matched rule).

| segment | Sundays | Fridays (release Fridays excluded) | Mondays (arm) | relabel Tue / Thu |
|---|---|---|---|---|
| 2021-22 (E1) | 87 | 75 (26 excluded) | 79 | 84 / 87 |
| 2023-24H1 (E2) | 74 | 58 (18) | 63 | 68 / 70 |
| 2024H2-26H1 (E3) | 93 | 73 (22) | 86 | 88 / 80 |
| HO (to 12-17) | 21 | 18 (6) | 19 | 19 / 19 |

The ideation's pilot counted rows (97 / 76 / 104 Sundays, 105 / 78 / 104 Fridays), not usable events. Its Friday count did not yet drop the CPI / NFP / FOMC Fridays, which are about a quarter of all Fridays. bn1h starts in 2021, so 2020 has no gap rows. NYSE-holiday Fridays that are not release days stay in, as the spec says (3 / 1 / 3 / HO 1); an arm drops them. ETH: 75 Sundays and 60 Fridays in E3 (from 2024-11-21), 20 / 18 in HO. WKLEARN's weekly grid has 311 Saturdays from 2021-01-02 to 2026-12-12. y is usable in 284 weeks and r in 282. **245 IS weeks and 13 HO weeks** have y, xb and xf (xb and xf each need at least 8 of their 13 weeks; xf stays on its side of the cut; xb may reach back across it, since that is point in time).

## RB-1 reproductions (part b)

- **WKIEV (frozen wkiev code, OPTREL rows):** the Sunday lev -0.08697 / -0.16579 / -0.60486 / -0.37470, HO -0.31931; the Friday lev +0.03983 / +0.03128 / +0.06025 / +0.10072, HO +0.15862; the Saturday realised-implied gap **-0.62791 / -0.51559 / -0.06664, HO -0.15454**. All are equal to data/research/wkiev/res.json within 1e-12, with equal counts.
- **HOLOPT / OPTREL (wkiev.premise.part_b, frozen):** the pooled IS holiday lev is -0.15966 on 61 holidays, and the four period means match within 1e-12. Every OPTREL NFP / CPI lev matches (max |diff| 0.0; 2025-06-11 +0.23731).
- **Ledger:** O6FOMC maps to OPTIONS on origin's trials.yaml (n_trials OPTIONS 1,250, PROGRAM 14,093 at the premise).

## PS-1(d): gap rules on the real design (part c)

**Families.** Each period's gap mean gets four families: A, the centred 4-week block bootstrap; S, studentized (t(0.95, blocks - 1) times A's se); W, 13-week block worlds; and B, the relabelled-Tuesday design null (the period's demeaned ordinary-Tuesday gaps, with n drawn in 4-week blocks). The pooled lines combine A, W and B across E1-E3 by count. S is studentized at t(0.95, total blocks - 1) rather than WKIEV's 1.645.

**Worlds.** There were three world types, each with 1,000 worlds and its lines recomputed in every world (400 draws per family):
1. relabelled-Tuesday gaps in 26-week blocks, with B from Thursdays;
2. Thursday gaps with B from Tuesdays;
3. Thursday gaps times 1.5 against the unscaled Tuesday B. This is the dispersion mismatch a Sunday row could have against midweek (Tuesday gap sd 0.89 / 0.86 / 0.71, Thursday 0.74 / 0.86 / 0.67).

HO worlds use 4-week blocks.

| world type | IS pass size | IS contradiction size | single families, pass (A / W / S / B / bare 1.645) | HO pass / fail size |
|---|---|---|---|---|
| Tuesday, B Thursday | 0.014 | 0.024 | 0.020 / 0.033 / 0.017 / 0.015 / 0.017 | 0.004 / 0.000 |
| Thursday, B Tuesday | 0.006 | 0.012 | 0.012 / 0.026 / 0.010 / 0.006 / 0.010 | 0.029 / 0.011 |
| Thursday x 1.5, B Tuesday | 0.016 | 0.023 | 0.023 / 0.038 / 0.016 / **0.071** / 0.018 | 0.026 / 0.008 |

**Fix before registration (HO lines).** In the first pass the HO rule at the 0.05 lines had size **0.061** on Thursday worlds, above the 0.06 tolerance. In the rerun's before-fix copy it was 0.056 / 0.059. Single HO families ran at 11-20 % (W), 7-12 % (A) and up to 22 % (B under the dispersion mismatch). The cause is about 20 HO rows, which is HOLOPT's and WKIEV's small-cell lesson again. The registered HO lines are the same four families at the **0.025 / 0.975** quantiles (t(0.975) for S). Sizes after the fix are 0.004-0.029 pass and 0.000-0.011 fail. HO power was below 0.5 before the fix, so the wider lines cost little; the later reads carry the holdout.

**Also found (disclosed).** The relabelled-Tuesday family B alone is liberal (7.1 %) when the target row is noisier than midweek. That is why the registered line is the most conservative family and never B alone. Across IS worlds the bare 1.645 line on the block se was within tolerance.

**Power (IP-1).** For the IS joint rule (pooled below its line, no period above its q95) at a planted gap in every period, the minimum over world types is **0.40 / 0.92 / 1.00 at -0.10 / -0.20 / -0.30** (0.68 / 1.00 / 1.00 on Tuesday worlds). DCHK22's 0.5 haircut for era clauses gives 0.20 / 0.46 / 0.50. HO: 0.02-0.10 / 0.07-0.20 / 0.20-0.33. HO power is below 0.5 at every effect for both ids, so **MEC-IEV-SUNGAP-L and MEC-IEV-FRIGAP-L** (2027 Sundays and Fridays) are registered as later reads.

## PS-1(d): WKLEARN on D = 0 worlds (part d)

D = b_back - b_fwd from y = a + b_back xb + b_fwd xf on 245 IS weeks. The registered null families are: F1, both weekly series AAFT phase-randomised independently (autocorrelation and marginals kept); F2, symmetric planted worlds (r surrogated, y = c times the symmetric ±13-week mean plus AR(1) noise, with c and the noise fitted at run time); and F3, independent AR(1)-matched y and r. The line is the most conservative of the three. The check worlds are built differently, and each recomputes its lines (200 worlds, 200 surrogates per family):
- K: the realised series resampled in 26-week circular blocks, with y = c · m_sym + y's own demeaned values in 26-week blocks, for c 0 and 0.5;
- H: real y against the realised series circularly shifted by 52 to n-52 weeks.

| worlds | rule pass size | rule contradiction size | single families, pass (F1 / F2 / F3) |
|---|---|---|---|
| K, c 0 | 0.03 | 0.02 | 0.040 / **0.080** / 0.060 |
| K, c 0.5 | 0.04 | 0.02 | 0.045 / **0.095** / **0.075** |
| H, shifted | 0.00 | 0.06 (at the tolerance) | 0.00 / 0.00 / 0.00 (contradiction singles 0.07 / 0.105 / 0.065) |

F2 alone (symmetric planted worlds) is liberal at 8-10 %, and F3 reaches 7.5 %. This is the trend-on-trend trap, because the planted worlds miss part of the real low-frequency structure. The registered rule is the most conservative over F1-F3. The contradiction side sits at the 0.06 tolerance on shifted worlds; this is disclosed and not patched, since 200 worlds give an SE of about 0.017. A bare HAC t is not used anywhere.

**Power.** With planted learning y += beta · xb, the pass rate is **0.08-0.12 / 0.28 / 0.70-0.75 at beta 0.25 / 0.5 / 1.0** (beta 1 means the discount moves one for one with the trailing realised ratio). The forecasting contradiction (y += beta · xf) has the same profile: 0.09 / 0.27 / 0.72. The ideation's placeholder power was 0.20. The HO part has 13 weeks and power **0.00** at beta 1.0 (HO size 0.03), so **MEC-IEV-WKLEARN-L** (2027 weeks) is registered.

## Fixes and amendments before registration (disclosed)

1. **HO gap lines widened to 0.025 / 0.975** (above). The ideation's 'HO reported' becomes a registered two-part HO rule.
2. **Pooled studentized line** at t(0.95, total blocks - 1), not 1.645 (heavy-tailed ln RV gaps; the difference is small).
3. **The relabelled-Tuesday family B is never used alone**, because it is liberal under a dispersion mismatch.
4. **WKLEARN**: xb / xf each need at least 8 of 13 weeks, xf stays on its side of the cut, and xb may cross it (point in time: Saturday w-1's matched days end on Thursday before Saturday w, and their RV_08 ends Friday 08:00 UTC, before Saturday 08:00). The HO rule needs at least 12 weeks. The single-family F2 line is never used alone.
5. **Counts**: usable rows replace the pilot's row counts (Sundays 87 / 74 / 93 / HO 21; Fridays 75 / 58 / 73 / HO 18).
6. **Seen (disclosed)**: WKIEV's Sunday and Friday implied levs, the Saturday gap by era and the era means of the implied and realised Saturday ratios (WKLEARN's era-level co-movement). No realised Sunday or Friday window and no weekly lead-lag had been tabulated.

Nothing was downloaded. There were no lake writes and no exchange calls, and no config, crate, desk code, scripts/ops, frozen programme code, engine, gate, desk loop or process was touched.
