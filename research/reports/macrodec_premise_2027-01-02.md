# MACRODEC premise (D-SMILE-P, D-BOOK-MACROEXPO): V11's trend smile and Book v1c's macro tail, checked before registration (2027-01-02)

IDEATION-26 2027-01-02e (research/ideation/2027-01-02e_candidates.md, commit 6f68ac1), programme 2 MACRODEC: section 6 items 2 (MEC-V11-SMILE) and 5 (MEC-V1C-MACROTAIL), section 7 rows 3 (D-SMILE-P) and 4 (D-BOOK-MACROEXPO), the section 1 PS-1(d) / RB-1 rows and section 8 row 2. The programme has no edge ids, so there is nothing to price at 0.02-0.03. This premise is committed alone, before registration and before any outcome of either id.

**Not computed here:**
- the curvature, slope or correlation of V11's months on ES's months in any cell;
- the correlation of the two v1c sleeves in any cell, whether shock, calm or all weeks.

The null worlds use the real series only with the pairing broken: V11's months shifted by 24 or more months against ES, or planted worlds built from real marginals (vol paths, the macro factor F, and each sleeve's own loading on F).

- **Code:** `src/ai_trader/research/macrodec/` (common, premise, run, later). run.py and later.py are frozen at this commit.
- **Tests:** `tests/test_macrodec.py` (10, offline).
- **Outputs:** `data/research/macrodec/`, under 3 MB: premise.json, premise_build.json, premise_nulls.json, premise_nulls_q05_miscalibrated.json, factor_fit.json, innovations.parquet, panel_series.parquet, v1c_daily_contrib.parquet.
- **Jobs:** every Python call ran under the governor (`--mb 600 --slots light --threads 1 --name macrodec`).
- **Nothing was touched outside the programme:** nothing downloaded; no lake, config, crate, desk code, scripts/ops, engine, gate, loop, process or other programme's frozen code.
- **Checks: 18 / 18 pass** after one disclosed fix (section 4).

## 1. Reproductions (RB-1): all exact

| check | stored | reproduced |
|---|---|---|
| V11U OFFICIAL IS Sharpe (2005-01-04 .. 2026-06-30), frozen `fastv11.simulate` on V11HRP's setup | 0.5663 | **0.566309** |
| official stream sha16 | 1392e4c88ee00ff1 | **1392e4c88ee00ff1** |
| V11 2010-26H1 Sharpe / vol | 0.379 / 12.55 % | **0.37895 / 12.555 %** |
| futtail/v11_official.parquet vs the engine stream | equal | 5,677 rows, no gap, max abs diff 6.9e-18 (its byte sha256[:16] ad42297d491488d7 matches the ideation) |
| data files sha256[:16] (v11_official, weeks_v1c, book_daily_v1c, v11u/streams) | ad42297d491488d7, 9ebb76c909ec2f91, 90d3ae500c360744, 69fb30a0c0fa86fe | all equal |
| v1c's daily book recomposed by `futtail.common.load_book` vs bookv1/book_daily_v1c.parquet | equal | **max abs diff 0.0** (11,135 rows incl. variants) |
| weekly sums of the recomposed daily contrib_CRYPTO / contrib_FUT vs futtail/weeks_v1c | equal | **0.0 / 0.0** |

A caveat on stream identity: the futtail file equals the engine stream to 6.9e-18, not to the byte. So the run gates on the file's sha256[:16] and on this premise's equality check, not on the engine stream's sha16.

## 2. Counts, units and point in time

**Smile months.** V11 monthly net log returns and ES monthly log returns (the V11 panel's roll-cleaned ES, pre.ret, 6,630 sessions from 2000-09-19, 106 rolls) are each divided by the ex-ante sigma at the month's start. That sigma is the EWM variance of the daily log returns strictly before the month (halflife 42 sessions, seeded by the first 60 returns) times the month's session count. The counts:
- IS: **255 months**, 2005-04 .. 2026-06. The stream starts 2005-01-04 and its sigma needs 60 returns, so IS starts three months later than the ideation's 'about 258'.
- E05 (2005-09): 57. P1 (2010-18): 108. P23 (2019-26H1): 90. HO: 6 (2026-07 .. 12; December to 12-22).
- The date-unit check passes: 21 x 12 + 3 = 255.
- The panel is stored in datetime64[ms], weeks_v1c in [us] and FRED in tz-aware [us] UTC. Everything is normalised to naive ns before any join.

**Tail weeks.** futtail/weeks_v1c has 309 Monday-indexed Mon..Sun weeks: 286 IS, 23 HO (2021-01-04 .. 2026-12-07; every index is a Monday; every IS week ends by 2026-06-28).
- The spec says 'W-FRI'. The file's own week is Mon..Sun, and the FRED innovations are built Friday close to Friday close, so that is how the spec is read (disclosed).
- The sleeves are vol-standardised by their own weekly EWM (halflife 13 weeks, seeded by the first 8 weeks). That leaves **278 IS weeks** (8 burn-in) and 23 HO weeks.

**FRED point in time.** The value as of t is the latest obs_date with effective_ts <= t, at its latest revision with effective_ts <= t.
- No revised rows exist in the seven series used. effective_ts = obs_date + 1 day everywhere, so a Mon..Sun week's innovation runs Friday close to Friday close.
- Unit check: the VIX innovation of the week of 2020-03-09 equals log(VIX Fri 03-13 / VIX Fri 03-06) to 1e-16.
- WTI: no non-positive level falls on a week endpoint. The 2020-04-20 print of -37.63 was a Monday, so log changes are defined.
- The files end 2026-11-27 (DTWEXBGS) to 2026-12-04. HO weeks after that carry no macro innovation, which touches only HO.

**Stationarity (house rule).** On the nine weekly innovations, 2007-01 .. 2026-06, 1,017 weeks:
- ADF rejects a unit root for all nine (p < 1e-13).
- KPSS does not reject for eight. It **rejects for ΔDGS2 (p 0.023)**: the 2022 hiking cycle changed rate-change variance.
- This is reported, not gated. A second difference would over-difference, and ΔDGS2 sits outside F's cluster (below).

## 3. The macro factor (cluster compression, IS only) and D-BOOK-MACROEXPO

**Fit.** Ward linkage on 1 - |rho| of the nine standardised innovations (fit window 2007-01-01 .. 2026-06-28, 1,017 weeks), with k in 2..5 chosen by mean silhouette: k = **2** (silhouette 0.299; k = 3 gives 0.284).
- **Cluster 'risk'** (7 members): ES, NQ, ΔlogVIX, ΔBAA10Y, ΔlogDTWEXBGS, ΔT10YIE, ΔlogWTI. PC1 explains 50 % of the cluster's variance. Loadings: ES +0.50, NQ +0.47, VIX -0.41, BAA10Y -0.29, DTWEX -0.33, T10YIE +0.34, WTI +0.23. This is a risk-on / risk-off factor.
- **Cluster 'real rates'** (2 members): ΔDFII10, ΔDGS2, PC1 78 %.
- **F = the risk cluster's PC1**, oriented so that ES loads positive.

**Multicollinearity.**
- Raw innovations in the fit window: VIFs ES 8.1 and NQ 6.3, all others 1.2-2.4; condition number 6.9.
- On the tail study's IS weeks: ES 12.9, NQ 9.6, condition number 8.3.
- The two cluster PCs on the study weeks: VIFs 1.01, condition number 1.09. Compression removes the ES / NQ collinearity.

**Stability caveat.** Fitted on 2021-01 .. 2026-06 alone, the silhouette picks k = 3 with a different split: {ES, NQ, VIX, DTWEX}, {T10YIE, WTI}, {BAA10Y, DFII10, DGS2}. The registered fit is the 2007-26H1 one, and the 2021-only fit stays an arm.

**Shock weeks.** F in its IS top or bottom decile (cutoffs -1.984 / +1.895 over the study's IS weeks) gives **56 IS shock weeks** (the ideation said about 56) and 3 HO shock weeks.

**Shock weeks by ES vol-surprise quintile.** The vol-surprise is realised ES vol in the week over its ex-ante sigma. From the lowest to the highest quintile the shock weeks number 2 / 6 / 11 / 12 / 25, against about 56 weeks per quintile. Shock weeks are high-vol weeks, as the methodology expected, and the top quintile still holds 31 non-shock weeks for vol-matched placebos.

**D-BOOK-MACROEXPO** (descriptive; each sleeve's marginal loadings only):
- **Crypto sleeve** (joint OLS on the two standardised cluster PCs, IS): risk PC -0.034 (HAC t -0.33), real-rates PC -0.027 (t -0.51).
- **Futures sleeve:** risk PC -0.029 (t -0.37), **real-rates PC +0.235 (t 2.94)**. V11 is long bonds in falling-rate weeks and short them in rising-rate ones, a carry of trend in rates.
- **Rolling 52-week loadings** swing widely. On the risk PC, q10 / q50 / q90 are -0.24 / -0.08 / +0.29 for crypto and -0.40 / +0.06 / +0.26 for futures. On the real-rates PC they are -0.18 / -0.01 / +0.21 for crypto and -0.12 / +0.27 / +0.53 for futures.
- **Loadings on F alone:** corr(crypto, F) -0.025, corr(futures, F) -0.046. Neither sleeve carries much of the risk factor on average at the weekly horizon.

## 4. PS-1(d): null simulations of both registered rules, and the fix

**Miscalibration found and fixed before registration.** With lines at the widest **q05 / q95**, two rules failed the 5 % false-rate bound:
- the smile rule falsely supported in **5.7 %** of held-out shifted-pairing worlds;
- the tail rule falsely contradicted in **6.0 %** of planted Student-t (rho 0.25) worlds.

Both are in-family edge cases: the line is the q95 of the same family, and the run-time bootstrap adds variance. **The fix:** every family's line moves to **q02.5 / q97.5** (fixed families, run-time bootstraps and placebos), and the rule simulation was rerun with 400 worlds per family. The first run's rates are kept in premise_nulls_q05_miscalibrated.json.

### MEC-V11-SMILE (c = the e² coefficient in v = a + b e + c e² + u)

**Families** (c is computed only on worlds):
- (ii) 208 shifted-pairing worlds: V11's months circularly shifted by 24 or more months against ES, raw and centred;
- (iii) planted linear worlds v* = beta e + sqrt(1 - beta²) noise, beta in {-0.3, 0, +0.3}, where the noise is V11's own months shifted by 24 or more months, or Student-t(4), 1,000 each;
- at run time, (i) the real pair's centred month-block bootstrap (stationary, mean block 6 months);
- (iv) vol-standardisation is the primary construction; raw returns are an arm.

| | value |
|---|---|
| **fixed lines, IS (widest q02.5 / q97.5 of (ii) and (iii))** | **-0.118 / +0.110** |
| per family q02.5 / q97.5 | shift raw -0.113 / +0.107; shift centred -0.118 / +0.102; planted t4 beta 0: -0.108 / +0.110; others inside |
| period lines (shift raw and centred; descriptive) | E05 -0.431 / +0.400; P1 -0.125 / +0.138; P23 -0.165 / +0.163 |
| registered rule, false support / false contradict (400 worlds each, own centred bootstrap per world) | shifted **2.3 % / 1.5 %**; planted t4 beta 0: 0.3 % / 0.8 %; t4 beta +0.3: 0.3 % / 1.3 %; t4 beta -0.3: 0.3 % / 0.8 %; shifted-noise beta +0.3: **3.5 % / 1.8 %** |
| naive 'c > 0 and NW t > 1.645' | falsely passes **6.0-7.0 %** |
| the 2-of-3 period clause alone (shifted worlds) | **51 %**: nearly vacuous; the pooled line does the work |
| power of the full rule, planted c 0.05 / 0.10 / 0.15 / 0.20 (noise = V11's shifted months) | 0.085 / 0.43 / 0.81 / 0.94 -> **x 0.5 (DCHK22): 0.04 / 0.22 / 0.41 / 0.47** |
| IP-1: HO (6 months, descriptive) / a 24-month later window at c 0.10 / 0.20 | 0 / **0.02 / 0.07** (after the haircut) |

**Scale of the effect.** e has an IS standard deviation of 1, an excess kurtosis of 0.56 and sd(e²) = 1.17. A c of 0.15 means a 2-sigma equity month in either direction adds about 0.45 sigma of V11's month relative to a flat month. The realistic power of about 0.4 at that size is in line with the ideation's 0.30.

### MEC-V1C-MACROTAIL (gap = corr(crypto, fut | shock) - corr(crypto, fut | other))

**Families** (the gap is computed only on planted worlds):
- planted Gaussian and Student-t(4) (multivariate t, shared mixing) **constant-correlation worlds** with the real marginal vol paths, i.e. each sleeve's 5-week centred RMS of its own standardised series, rho in {0, 0.25, 0.5}, 1,000 each;
- planted **factor worlds** with the real F and each sleeve's marginal loading on F, idiosyncratic correlation rho_u in {0, 0.25}. These are constant loadings, so any gap is the Forbes-Rigobon mechanical rise;
- raw and centred versions of each;
- at run time, **vol-matched placebo weeks** (each draw replaces the 56 shock weeks by as many non-shock weeks from the shock weeks' own ES vol-surprise quintiles) and the centred week-block bootstrap (mean block 8).

| | value |
|---|---|
| **fixed lines, IS** | **-0.451 / +0.439** (set by Student-t rho 0.25) |
| per family q02.5 / q97.5 | Gaussian rho 0: -0.27 / +0.29; rho 0.5: -0.29 / +0.22; t rho 0: -0.42 / +0.42; t rho 0.25: -0.45 / +0.44; factor rho_u 0: -0.29 / +0.29 |
| registered rule, false support / false contradict (200 worlds each, own placebo and bootstrap per world) | Gaussian rho 0.25: 0.0 % / 0.5 %; t rho 0.25: **3.5 % / 1.5 %**; t rho 0.5: 0.5 % / 0.5 %; factor worlds 0.0 % / 0.0 % |
| naive Fisher-z (one-sided 5 %) / bootstrap-only rule | falsely pass **4.5-10 %** / **8.5-11 %** |
| power, planted gap (rho 0.1 calm, 0.1 + delta in shock weeks, real vol paths) at delta 0.1 / 0.2 / 0.3 / 0.4 | 0.00 / 0.01 / 0.03 / 0.05 -> **x 0.5: 0.00 / 0.00 / 0.02 / 0.03** |
| IP-1: HO (23 weeks, 3 shock weeks) / a 52-week later window, delta 0.3 / 0.4 | 0.04 / 0.04 and 0.05 / 0.06 (after the haircut) |

**The tail test is nearly powerless.** The ideation priced 0.15; the premise measures 0.02-0.03. With 56 shock weeks, fat-tailed sleeves and constant-dependence Student-t worlds in the null set, the correlation of 56 weeks is too noisy to separate a rise of 0.3-0.4 from the constant-dependence worlds.

The id stays registrable as a calibrated measurement. Its modal outcome is inconclusive. A supports verdict would need a gap above about +0.44, and a contradicts verdict a gap below about -0.45. The Fisher-z number a naive reading would quote falsely passes up to 10 %.

## 5. Seen before registration (D-SMILE-P)

- **FUTTAIL** (research/reports/futtail_2026-12-27.md), printed on bad weeks (names only):
  - the sleeve's bad-week threshold and counts (112 IS / 6 HO);
  - class shares of bad-week loss (equity, FX, energy) and the leading losing markets;
  - the alignment statistic A in bad vs losing weeks;
  - ex-ante feature medians, the walk-forward AUCs of H-FUTTAIL-P1 / P2;
  - v1c's 29 bad weeks and their futures share;
  - the 'vix' and 'dvix' columns of weeks_v1c.
- **V1CH:** the de-biased v1c Sharpe, coin and futures selection haircuts, and the forward-read odds.
- **V11HRP / V11VT / V11CAP:** V11's Sharpe, vol and drawdown.
- **VIXTIE:** crypto's tie to Nasdaq by VIX state, which is not the v1c sleeves' tie to each other.

**No curvature of V11 on equity months and no sleeve-to-sleeve correlation by macro state was printed.** This premise computed only marginal loadings (section 3).

## 6. Registration consequences

- **Families.** MEC-V11-SMILE takes V11U (ledger TREND; 2,050 trials at origin). MEC-V1C-MACROTAIL takes macro_models (ledger FORECAST; 1,799). PROGRAM 14,161. D-ids take DESKAUD (FORECAST; descriptive, no trial count). All were checked with ledger.family_of on origin's trials.yaml.
- **Priors (charter v4 measurement):** MEC-V11-SMILE 0.26; MEC-V1C-MACROTAIL 0.167. tier3a_eligible false.
- **Later reads (IP-1; HO power below 0.5 for both):**
  - **MEC-V11-SMILE-L:** 2027-01 .. 2028-12 months from the trendsr.forward cache, read on or after 2029-01-31, power 0.02-0.07.
  - **MEC-V1C-MACROTAIL-L:** 2027 weeks from bookv1/forward/book_marks_v1c.jsonl plus FRED files refreshed by the user, read on or after 2028-01-31, power about 0.05. It is data-failed unless FRED is refreshed through 2027-12.
  - Both are informative only pooled with the parents; they are registered because the rule asks for them and cost nothing (passive feeds).
- **Not run (disclosed):** the 'v1c daily book with 1-day shocks' arm. The daily contributions are persisted (v1c_daily_contrib.parquet); the arm is left for a follow-up.
