# ROBTIME premise D-PERSIST-P: V11 reproduces, the persistence design builds, and its lines are calibrated (2027-01-02)

IDEATION-26 2027-01-02e (research/ideation/2027-01-02e_candidates.md, commit 6f68ac1), programme 5 ROBTIME: section 6 items 7 (TRT-FUT-TRENDPERSIST) and 15 (OVL-V11-PERSISTFILT), section 7 row 7 (D-PERSIST-P), the section 1 PS-1(d) and RB-1 rows, section 8 row 5. Charter v4 (research/reports/meta4_2026-12-30.md). This premise is committed alone, before registration and before any outcome. Nothing in it computes the real statistic R, any real rank correlation, any real within-class, arm or per-class correlation, or any stream, Sharpe or tau multiplier of the real persistence-filtered book.

- **Code:** `src/ai_trader/research/robtime/` (`common`, `premise`, `run`, `later`). `run` and `later` are frozen at this commit. Tests: `tests/test_robtime.py` (10 offline, synthetic).
- **Outputs** (git-ignored, `data/research/robtime/`): `premise.json`, `premise_build.json`, `premise_feed.json`, `premise_tworlds.npz`, `premise_fworlds.npz` (under 1 MB).
- **Jobs:** every Python call ran under the governor (light slot, `--mb 700`, 1 thread). The whole premise took about 14 minutes of compute. One engine world takes 2.1 s.
- **Untouched:** nothing was downloaded. No lake write, and no change to config, crates, desk code, scripts/ops, the engine, gates, loops or processes. `v11u.fastv11`, `v11hrp`, `v11cap.common.simulate_c`, `futhz` and `xsfut.premise.futhz_xs_b` were imported, never edited.

## 1. RB-1: every parent number reproduces exactly

| check | stored | reproduced |
|---|---|---|
| V11U OFFICIAL IS Sharpe, 2005-01-04 .. 2026-06-30 | 0.566309 | 0.566309 |
| official stream sha256[:16] | 1392e4c88ee00ff1 | 1392e4c88ee00ff1 |
| V11 net Sharpe / realised vol, 2010-01 .. 2026-06 | 0.379 / 12.55 % | 0.37895 / 12.555 % |
| V11SIG panel file (v11sig/panel.npz) sha16 | bbba91f754cd5876 | bbba91f754cd5876 |
| FUTHZ stored XS 12-1 (week FE), IS / P1 / P2 / P3, from its frozen construction (code check) | +0.0173 / +0.0083 / +0.0290 / +0.0193 | identical (max abs diff 0.0) |
| weekly sleeve file (futtail/weekly_market_sleeve.parquet) sha16 | a5b395f81075b5e5 | a5b395f81075b5e5 |
| that sleeve rebuilt from the frozen engine (`fastv11.simulate(keep_inst)`, weekly sums on its Mondays) | | max abs diff 0.0, same 46 columns |
| v11u/streams.parquet sha16; its OFFICIAL column vs the rebuilt stream | 69fb30a0c0fa86fe | equal; max abs diff 0.0 |
| the engine copy `v11cap.common.simulate_c` vs `fastv11.simulate`; the filter mask with no drops | | 0.0; identity |

The 19 streams in v11u/streams.parquet (including LOO-Ags, LOO-Bond, LOO-Crypto, LOO-Equity, LOO-FX, LOO-Metals, LOO-OilGas and CLASS-EQ) span 2005-01-04 .. 2026-12-22 with 5,677 rows. The exceptions are LOO-FX (from 2005-01-17), FUT-ONLY (from 2005-02-23) and PIT-AGE10 (from 2011-12-30). None of them enters a verdict.

## 2. Counts and date units

- **Weeks.** The sleeve has 1,144 Monday-indexed weeks from 2005-01-10 to 2026-12-14 (datetime64, all Mondays, unique). A week belongs to a block iff its Monday is on or after the block start and Monday + 4 days is on or before the block end, so no week straddles two blocks or the IS / HO cut. HO holds 24 weeks (2026-07-06 .. 2026-12-14). The week of 2026-06-29 belongs to neither the stub nor HO. V11SIG's microsecond-vs-nanosecond leak cannot occur: every bound is a pandas Timestamp on a datetime64 index.
- **Live flag.** A market-week is live iff the market is in the engine's universe on at least one session of that week: 46,750 live market-weeks. No non-zero contribution falls in a non-live week; 192 live weeks have a zero contribution.
- **Classes** (official 46): Equity 10, Ags 10, FX 9, OilGas 5, Metals 5, Bond 5, Crypto 2. Crypto never reaches 100 live weeks in two consecutive blocks.

| design | weeks per block | markets eligible per block | markets per transition |
|---|---|---|---|
| **3-year (primary)** 2005-07 .. 2023-25 | 155, 156 x 6 | 34, 39, 40, 40, 42, 43, 43 (live >= 100) | **34, 39, 40, 42, 43, 43** |
| 2-year (arm) 2005-06 .. 2023-24 | 103-104 | live >= 67 | 15, 39, 40, 40, 42, 43, 43, 43, 43 |
| 5-year (arm) 2005-09 .. 2020-24 | 259-260 | live >= 167 | 39, 40, 43 |
| 2023-25 vs 2026H1 stub (arm) | 156 / 25 | >= 100 / >= 20 | 45 |
| 2023-25 vs HO | 156 / 24 | >= 100 / >= 20 | 45 |

The primary's transitions by class (Ags / Bond / Equity / FX / Metals / OilGas) run from 8 / 4 / 7 / 6 / 5 / 4 in 2005-07 -> 2008-10 to 10 / 5 / 9 / 9 / 5 / 5 in the last two. The median live weeks per market-block is 116 in 2005-07 and 156 after.

**The filter's footprint (counts only).** Trailing-6-year weekly Sharpe of the official sleeve, judged on markets live at least 100 weeks in the window:

| January | live | judged | dropped | kept live |
|---|---|---|---|---|
| 2011 / 2012 | 40 / 40 | 39 / 40 | 8 / 9 | 32 / 31 |
| 2013 / 2014 | 42 / 42 | 40 / 40 | 12 / 11 | 30 / 31 |
| 2015 .. 2022 | 42-43 | 42-43 | 12-13 | 30 (floor binds) |
| 2023 / 2024 / 2025 | 44 / 45 / 45 | 43 / 43 / 45 | 14 / 15 / 15 | 30 (floor binds) |
| 2026 | 45 | 45 | 10 | 35 |

The filter drops 197 market-years: Equity 53, Ags 49, FX 48, Metals 20, Bond 16, OilGas 11, Crypto 0. The 30-market floor binds in 2015-2025, so **in most years the filter amounts to "keep the 30 markets with the best trailing Sharpe"**: more than 13 markets had a non-positive trailing 6-year contribution (disclosed; a count, not an outcome of the filtered book). The re-fit target is V11's realised vol in P1 2011-18, 12.571 %. One ratio step reached it within 0.3 % in every placebo world (P1 vol ratio 0.997 .. 1.003), so the registered re-fit is one ratio step plus the final run.

**Feed of the later reads.** The trendsr.forward producer's merged cache builds the 46 markets from 2000-01-03 to 2027-01-01.

## 3. PS-1(d) for TRT-FUT-TRENDPERSIST

R is the mean over the six 3-year transitions of the Spearman rank correlation between consecutive blocks' per-market annualised weekly Sharpes. A market enters a transition iff it is live at least 100 weeks in both blocks, and a transition needs at least 8 markets. Null families, each with 2,000 worlds on the real block-Sharpe matrix with its structure destroyed:

- **PERM:** in each block, the Sharpes of the markets that have one are permuted among the markets of the same class. This keeps every block's set of Sharpes, the class means and the within-block cross-market dependence, and destroys market identity.
- **AR0:** each market-block Sharpe is drawn i.i.d. from its class's pooled real block Sharpes, giving zero persistence by construction. In the two-row designs each row draws from its own row's pool, because 20-26-week Sharpes are much noisier than 3-year ones.
- **Week bootstrap:** weeks are resampled within each block (stationary, 13-week mean blocks, the same weeks for every market), the real eligibility is kept, and the result is centred on its median. At the run it is computed on the real data. Here its expected size comes from 40 week-level PERM worlds (whole weekly columns and their live flags permuted within class per block, which keeps each market's vol and the cross-market correlation), with 200 draws each.

| cell | PERM q05 / q50 / q95 | AR0 q05 / q50 / q95 | bootstrap expected q05 / q95 | **lines lo / hi** |
|---|---|---|---|---|
| **3-year R (primary)** | -0.200 / **-0.129** / -0.053 | -0.100 / +0.010 / +0.126 | -0.102 / +0.108 | **-0.200 / +0.126** |
| within-class arm | -0.104 / -0.001 / +0.112 | -0.121 / -0.003 / +0.111 | -0.097 / +0.099 | -0.121 / +0.112 |
| HO: 2023-25 vs 2026-07 .. 12 | -0.306 / -0.136 / +0.036 | -0.346 / -0.133 / +0.089 | -0.230 / +0.261 | **-0.346 / +0.261** |
| 2-year arm | -0.049 / +0.032 / +0.118 | -0.084 / +0.009 / +0.109 | (none) | -0.084 / +0.118 |
| 5-year arm | -0.159 / -0.035 / +0.086 | -0.112 / +0.030 / +0.188 | (none) | -0.159 / +0.188 |
| 2026H1 stub arm | -0.154 / +0.057 / +0.265 | -0.171 / +0.060 / +0.282 | (none) | -0.171 / +0.282 |

Per-class arm lines (PERM / AR0 over markets of one class, at least 4 markets per transition): Ags -0.24 / +0.23, Equity -0.26 / +0.27, FX -0.26 / +0.26, Bond -0.38 / +0.38, Metals -0.35 / +0.35, OilGas -0.37 / +0.35.

**Seen, disclosed: the PERM family is centred at -0.129.** PERM keeps each block's class means and removes market identity, so its centre is the class-level part of R: **class-level trend performance reversed from one 3-year block to the next** (and from 2023-25 to HO, -0.136). This is a function of the real class-block Sharpes. It reveals the class component of the primary, not the market component, and it is disclosed as seen. It has two consequences:

1. **The primary mixes two things.** A market-level persistence must beat both the class reversal (PERM, centred -0.13) and zero (AR0, the bootstrap) to pass, because the registered hi is the widest line, +0.126. The within-class arm removes the class component and is centred at zero under both families.
2. **Power is asymmetric between the primary and the arm** (next table). The spec fixes the all-market R as the primary and the within-class ranks as an arm. Both were fixed before this premise, and the class reversal was found by it. **The primary is kept as specified** (changing it after seeing the class component would be a data-informed switch). The within-class arm is registered with its own lines and no verdict weight, and the report states its reading beside the verdict.

**Calibration of the registered rule** (supports iff R > 0 and R > hi; contradicts iff R < lo):

| rule, 3-year R | on PERM worlds | on AR0 worlds |
|---|---|---|
| registered, in family | 0.0 % | 5.0 % |
| registered, held out (own first-half lines + the other family + bootstrap, judged on the second half) | 0.0 % | 4.5 % |
| registered, held out, false contradicts | 5.4 % | 0.1 % |
| week-level PERM worlds (vol and correlation kept) vs the registered hi | 0.0 % of 40 | |
| bare R > 0 | 0.25 % | **55.8 %** |
| naive t over the six rhos > 2.015 (5 df) | 0.0 % | **8.5 %** |
| R above the bootstrap line alone | 0.0 % | **8.2 %** |
| the other family's q95 alone | 0.0 % | **55.8 %** |

The registered rule is calibrated for support. Its held-out false contradiction on PERM (5.4 %) is within Monte Carlo error of the 5 % it is built at (1,000 held-out worlds, standard error 0.7 points), because PERM alone sets lo. It is disclosed and not changed. The naive readings would falsely support 8-56 % of AR0 worlds. HO: registered false support 0.0 % / 0.1 % (PERM / AR0, held out), false contradicts 1.4 % / 4.8 %. Within-class arm: 4.8 % / 4.8 % held out.

**Power** (planted persistence: a week-level PERM world plus, for every market, a true annualised Sharpe s_m ~ N(0, tau^2) that persists across blocks, added to its weekly series at its own live weekly sd; 200 worlds per tau):

| true cross-market Sharpe dispersion tau | primary R: median / power / **x 0.5** | within-class arm: median / power / x 0.5 | HO: median / power |
|---|---|---|---|
| 0.1 | -0.097 / 0.00 / **0.00** | +0.029 / 0.16 / 0.08 | -0.129 / 0.00 |
| 0.2 | -0.013 / 0.02 / **0.01** | +0.127 / 0.58 / 0.29 | -0.111 / 0.00 |
| 0.3 | +0.102 / 0.36 / **0.18** | +0.264 / 0.97 / 0.48 | -0.050 / 0.00 |
| 0.5 | +0.330 / 1.00 / **0.50** | +0.485 / 1.00 / 0.50 | +0.067 / 0.04 |

The ideation's realistic power (0.20) corresponds to tau of about 0.3. A 3-year block Sharpe has a sampling sd of about 0.58 (sqrt(52 / 156)), so a persistent dispersion below 0.3 is mostly drowned in noise. HO power is about 0 at every size, so **IP-1 later read TRT-FUT-TRENDPERSIST-L**: the rank correlation between 2023-25 block Sharpes and the window 2026-07-01 .. 2027-12-31 (78 weeks; at least 50 live weeks), from the forward cache. It uses `robtime.later` (frozen here) and is read on or after 2028-01-15. Lines are recomputed on that transition: PERM, AR0 per row and the centred week bootstrap, 2,000 each.

## 4. PS-1(d) for OVL-V11-PERSISTFILT

Each January 2011 .. 2026 the judged markets with trailing-6-year Sharpe <= 0 leave the engine's universe for the year. This is V11U's mask mechanism: they are closed at the first session, and the XS z, 1/n and the IDM run over the rest. The best-Sharpe judged markets are re-admitted until 30 live markets are kept. Tau is re-fitted, and D = net Sharpe(filtered) - net Sharpe(V11) per cell (IS 2011-01-01 .. 2026-06-30; P1 2011-18, P2 2019-22, P3 2023-26H1; HO 2026-07-01 .. 2026-12-22). Placebo families, 150 worlds each, each a full engine run on its own reduced universe with its own tau re-fit:

- **RX:** each year, the same number of markets as the filter drops, drawn at random from that year's judged pool.
- **RXC:** class-matched: each year, the same number per class as the filter drops, drawn within class.

Both are used raw and centred on their medians. The real pair's centred stationary week bootstrap (13-week blocks, 2,000 draws, both skews) is computed at the run; its expected size from 40 placebo pairs (500 draws each) is IS -0.13 / +0.13.

| cell | RX raw median | RXC raw median | **expected lines lo / hi** |
|---|---|---|---|
| IS 2011-26H1 | -0.003 | -0.026 | **-0.151 / +0.133** |
| P1 | -0.020 | -0.015 | -0.223 / +0.181 |
| P2 | -0.042 | +0.108 | -0.282 / +0.355 |
| P3 | +0.051 | **-0.268** | -0.542 / +0.293 |
| HO | -0.079 | +0.142 | -0.716 / +0.595 |

Unlike V11CAP's caps, **random exclusions do not raise V11's Sharpe on average** (raw IS medians -0.003 / -0.026). The placebo streams correlate with V11 at 0.94-0.95 (minimum 0.935), so dropping about 12 of 43 markets is a large change. Tau multipliers had q05 / q50 / q95 of 0.93 / 0.97 / 1.03 (RX) and 1.00 / 1.03 / 1.07 (RXC).

| rule on no-persistence-information worlds | RX | RXC |
|---|---|---|
| registered, in family (centred / raw) | 2.7 % / 2.7 % | 1.3 % / 0.7 % |
| registered, held out | 2.7 % | 1.3 % |
| registered, held out, false contradicts | 1.3 % | 0.0 % |
| bare D > 0 | **48 %** | **33 %** |
| raw D above the bootstrap line alone | 2.7 % | 0.7 % |

The registered rule follows V11CAP / V11HRP. IS supports iff D_IS > 0, D_IS > hi_IS and every period's D >= its lo, and contradicts iff D_IS < lo_IS. HO supports iff IS supports, D_HO > 0 and D_HO > hi_HO, and contradicts iff D_HO < lo_HO. Lines per cell: lo = min(placebo lo, the real pair's bootstrap q05) and hi = max(placebo hi, bootstrap q95). **No fix was needed.**

**Power** (DCHK22 x 0.5): IS 0.14 / 0.32 / 0.56 / 0.78 at a true +0.05 / +0.10 / +0.15 / +0.20 Sharpe gives **0.07 / 0.16 / 0.28 / 0.39** (the ideation's 0.10 is about +0.07). HO is 0.01-0.03, so **IP-1 later read OVL-V11-PERSISTFILT-L**: the January 2027 decision (trailing 2021-26) applied on 2027-01-04 .. 2027-12-31, D vs V11, with lines from 100 RX and 100 RXC worlds plus the window's bootstrap. It uses `robtime.later` (frozen here) and is read on or after 2028-01-15.

**Order.** Per the spec, the filter runs only if the trait does not contradict.

## 5. Families, priors, kinds

- TRT-FUT-TRENDPERSIST: trait (cross-regime; seven blocks), analyst 0.20 -> 0.133 (under the 0.15 cap). Its later read keeps 0.133.
- OVL-V11-PERSISTFILT: overlay (edge kind), analyst 0.15 -> /3 -> cap **0.030**. Its later read keeps 0.030.
- Family: V11U (V11U -> TREND by `ledger.family_of` at the registration). D-PERSIST-P is descriptive (DESKAUD).
- `tier3a_eligible`: false for the trait (measurement). The overlay is eligible only after a clean holdout pass net of costs.

## 6. Checks

26 / 26 pass (premise.json `all_pass`). They cover the RB-1 rows above; date units and 1,144 weeks; non-zero contributions only in live weeks; seven blocks of 155-156 weeks with at least 34 markets per transition; 24 HO weeks; 16 filter years with at least 30 kept; the engine copy; the no-drop mask identity; trait false support at or below 5 % in family and held out (primary and HO); week-level PERM false support at or below 5 %; lines straddle zero; filter false support at or below 5 %; tau re-fit converged; the later feed builds.

## 7. Fixes before registration (disclosed)

1. **Re-fit steps.** V11CAP used two ratio steps. One step already lands within 0.3 % (build: 0.999), so the registered re-fit is one step plus the final run, the same in every world.
2. **AR0 in the two-row designs** (HO, stub) draws each row from its own row's class pool. A pool over both rows would mix 24-week and 3-year Sharpes.
3. **HO for the trait** (the CSV says "no HO"): the 2023-25 -> HO rank correlation is registered as the clean_holdout reading, with the research protocol's llm_in_sample / clean_holdout split, and is powerless, hence the later read.
4. No rule needed recalibration. The naive rules' false rates are printed so that none is read as evidence.
