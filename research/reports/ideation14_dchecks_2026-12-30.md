# IDEATION-14 exact checks: book v1c' stress correlation and drawdown expectation, trailing-p95 drawdown coverage on BOOKX, BOOKX families, and three premise checks (2026-12-30)

**Provenance.**
- Registered in **e2b6aae** (block IDEATION14-D, `research/hypotheses_pending/IDEATION14_D.yaml`, appended byte for byte to `research/hypotheses.yaml`) before any check ran. Specs: IDEATION-14 2026-12-30c (9cedd84), section 7.
- Seven descriptive D-ids: the BOOKFWD book checks D-V1CP-STRESS, D-V1CP-DD, D-DDP95 and D-BOOKX-FAM, and the premise checks D-BN1H-QA (VOVREP / STRESSCORR), D-TF-LAKE30 (TFLATE's 2027 reads) and D-FPHI-QA (FUNDDECAY). D-STRESS-HRS is computed inside STRESSCORR's premise, and the KILLMON / RISKIN D-ids belong to block 290e05a; neither is here.
- Code: `src/ai_trader/research/ideation14/` (`common`, `book`, `qa`, `record_d`). bookv1, bookx, v1ch, v11u, ideation13, readaud, desk.xs, tftrait and tflate are imported read-only. The three bookv1 frozen specs (39 hashes) match before and after the run.
- Machine outputs in `data/research/ideation14/` (1.3 MB, git-ignored): one `<D-id>.json` per check, `ddp95_pairs_primary.parquet`, the logs, and `superseded/` (the outputs replaced by the reruns listed under Mistakes).
- 7 result rows (`pooled`, verdict `inconclusive` as the D-id placeholder; the outcome is `metrics.result / premise / rate / fix_class`). Three diary entries.
- Every job ran under the governor (light slot, 1 thread, `--mb 1000`; `--mb 800` for the post hoc funding-flag diagnostic `qa fphi_tie`, name ideation14chk) and finished by 05:05 UTC. Nothing was downloaded or written to `data/lake`. No config, crate, engine, bookv1, producer or desk change was made, and no process was touched.

## Plain-language summary

1. **The two book clusters stay uncorrelated in stress.** Across 2021 to mid-2026 the crypto and FUT contributions of v1cP have a correlation of 0.01. On days with BTC more than 20 % below its high it is also about 0, and on VIX > 30 days it is 0.21, with an interval that includes 0. On the book's worst 10 % of days both clusters lose 69 % of the time, and FUT carries two thirds of the loss. Their correlation there is only slightly above what independence would give (+0.08 over the null). Nothing reaches the 0.30 bar of AUD-V1CP-CORR-L.
2. **What drawdown the FcP read should expect.** At the de-biased Sharpe 0.90, a typical 181-day window has a worst drawdown of about 5 %; 1 window in 10 sees about 9 % and 1 in 20 about 10 %. The longest spell below a previous high has a median of 83 days. The 18.11 % clause binds on 1 path in 20,000, so at the expected Sharpe it is nearly vacuous. Even at Sharpe 0 it binds only 0.12 % of the time.
3. **A trailing p95 of 26-week drawdown under-covers.** This is the K2 / FcP method as coded. On 296 BOOKX streams over 37 half-years, the next 26 weeks' drawdown exceeded the trailing-3-year p95 in about 12-13 % of cases instead of 5 %. A bootstrap p95 does better (7 %). Twice the p95 was exceeded in only 0.5 % of cases, so '2 x p95' still works as a rare-event threshold. It is a weaker one than its name suggests.
4. **BOOKX's 323 streams are about 30-55 independent strategies.** ONC chooses 56 clusters and the eigenvalue participation ratio is 52. Many streams are pooled, class and asset versions of the same rule.
5. **Premises.**
   - Binance 1h is clean. Filler is 0.33 % of bars, almost all of it in six coins (LIT, ICP, AIA, PUMPFUN, AERGO, BNX). The 7 refresh files can replace the old ones: prices are identical and they add up to 9 days. Premise confirmed.
   - All 30 lake TradFi perps are usable for TFLATE's 2027 reads: 24/7 bars, no gaps, collector listed and live. Premise confirmed.
   - The allperp funding prints are clean, and `decay_cost` = `decay7` exactly. But FUNDDECAY's decile-extreme counts are about a sixth to a fifth of the ideation's pilot: the pilot's flag counted tied baseline prints. The 1 h / 2 h interval arms have almost no HO extremes, and TradFi perps are mostly zero funding. Premise moved.

## 1. Exact-check table

| id | result | premise | key finding |
|---|---|---|---|
| D-V1CP-STRESS | descriptive (no stress flag) | | v1cP IS daily r: all 0.01 [-0.03, 0.06]; BTC DD > 20 % (1,263 d) -0.005 [-0.06, 0.06]; VIX > 30 (96 d) 0.21 [-0.05, 0.42]; worst 10 % -0.58 vs independence null -0.66 (excess +0.08); both lose on 69 % of worst days, FUT 66 % of their loss |
| D-V1CP-DD | descriptive | | RB exact; S_d3 0.90 over 181 d: max DD p50 / p90 / p95 **5.3 / 8.7 / 9.9 %**; longest under water p50 / p90 83 / 159 d; **P(DD > 18.11 %) 0.00005**, > 15 % 0.0013; S = 0: p95 12.5 %, 0.0012 |
| D-DDP95 | descriptive, fix_class user-decision (by rule) | | coded method **under-covers**: exceed p95 family-weighted **13.0 % [11.3, 14.6]** (pooled 11.8 %) vs 5 %; bootstrap 7.3 %; exceed 2 x p95 0.46 % [0.11, 0.96]; arms 11.6-13.3 % |
| D-BOOKX-FAM | descriptive | | ONC (Ward + silhouette) **n_eff 56** / 323; participation ratio 51.5, entropy 99.2, average-rho N 34.0; arms 53 (>= 4 y), 44 (vol-scaled), 29 (average linkage) |
| D-BN1H-QA | descriptive, fix_class safe-to-fix-now (merge rule) | **confirmed** | 3.87 M bars: 0 duplicates, 0 OHLC-bad; filler runs 0.326 % (LIT 7,815, ICP 2,486); 7 / 7 refresh files equal on all price / volume fields, OI differs on 23 h; units 98 (pilot IS halves) / 41 (2021-23 / 23-26 halves) / 163 HO |
| D-TF-LAKE30 | descriptive | **confirmed** | RB exact; 30 / 30 usable (24/7, 0 missing hours, in live.symbols, Trading, last bar 0.8 h old); klines = lake 99.94 %; W1 units 30 / 30 / 29; power 0.69 (gap) / 0.42 (vov); filler removal 13 % on CORZ, 8.5 % on XLE |
| D-FPHI-QA | descriptive | **moved** | 2.39 M prints clean (0 duplicates, 0 after end); decay identity exact on 1,003 origins; extremes IS 29,379 / HO 12,071 (pilot 171,549 / 61,934); HO 1 h cell 202, 2 h 1; zero runs 75 % of TradFi prints |

## 2. D-V1CP-STRESS: cluster co-movement in stress

v1cP is `bookv1.v1c.books('v1bP')`: the six coins, no TRB and carry 0, which is the construction AUD-V1CP-CORR-L reads. The correlation is between the contributions e_k L_k c_k, IS 2021-01-01 .. 2026-06-30. The intervals shown are the wider of the paired stationary block bootstrap (block 10 days or 4 weeks, 2,000 draws, set recomputed in each draw) and Fisher's.

| set (IS) | daily n | daily r [decisive 95 %] | weekly n | weekly r [decisive 95 %] |
|---|---|---|---|---|
| all | 2,007 | 0.014 [-0.030, 0.061] | 286 | 0.035 [-0.081, 0.150] |
| worst 10 % of book days / weeks | 201 | -0.577 [-0.671, -0.477]; null median -0.660 (p95 -0.582); excess **+0.083** | 29 | -0.491 [-0.895, 0.085]; null -0.709; excess +0.218 |
| BTC >= 20 % below its running high | 1,263 | -0.005 [-0.060, 0.055] | 183 | -0.018 [-0.162, 0.128] |
| VIX close > 30 | 96 | **0.210 [-0.052, 0.420]** (Fisher alone 0.01-0.39; Spearman 0.13) | 25 | 0.211 [-0.201, 0.743] |

- **The worst-decile set needs its null.** Selecting days on the sum of two series makes their correlation negative even when they are independent. The circular-shift null shows that the observed -0.58 is only slightly less negative than independence. It sits at the null's 95th percentile: mild tail dependence, not co-crashing.
- **Who loses on the worst days.** Both clusters lose on 69 % of them. FUT's summed contribution on those days is -1.21 against crypto's -0.62, so bad book days are mostly FUT days, as FUT-TAIL found.
- **VIX spikes are the one positive reading.** VIX > 30 days come from 2022 and April 2025: r 0.21, with the bootstrap interval reaching 0. At VIX > 25 (274 days) it is 0.10 [-0.04, 0.23]. This is the set to watch if 2027 H1 brings a VIX spike.
- **Arms agree.**
  - v1c with TRB: worst-decile excess +0.05, VIX 0.18.
  - The v1c' analog LIQ6-H|PIT-LIQ50 (contributions reconciled to the analog book at 0.0): worst-decile excess +0.09, VIX 0.20.
  - BTC drawdown from the trailing 365-day high: -0.01 on 966 days.
- **HO** (175 days, information): r -0.10 [-0.27, 0.08]. BTC was more than 20 % below its high on every HO day, and VIX closed above 30 on 3 days only.
- **No set reaches the flag** (IS conditional daily set, n >= 30, decisive lb95 > 0.30). fix_class null.

## 3. D-V1CP-DD: the drawdown to expect at the FcP read

- **Reproduction first.** D-V1C-DEBIAS3's FcP odds were reproduced exactly with its code path. P_K2 is 0.00005 / 0.0006 / 0 and P_success 0.3353 / 0.1887 / 0.5231 at S_d3 / p10 / p90 (official v1cP shape, 182 days).
- **The analog.** The de-biased analog is book(h_C 0, h_F 0.100). Its IS Sharpe, 0.4602, matches D-V1C-DEBIAS3 to 0.0, and its IS vol is 10.1 %.
- **The simulation.** 20,000 paths x 181 days of a stationary bootstrap (block 20) of the analog's standardised IS returns, with the mean set to each scenario's Sharpe.
- **Drawdown convention.** Drawdowns are compounded, with peaks counted from the first day's equity (`bookv1.spec.max_dd`, the FcP read's convention).

| scenario (S) | max DD p50 / p90 / p95 | longest under water p50 / p90 / p95 (days) | DD on the read day p50 / p90 | P(> 9.06 %) | P(> 15.0 %) | **P(> 18.11 %)** |
|---|---|---|---|---|---|---|
| S_d3 0.896 | 5.3 / 8.7 / 9.9 % | 83 / 159 / 172 | 2.4 / 6.7 % | 0.079 | 0.0013 | **0.00005** |
| p10 0.353 | 6.1 / 10.1 / 11.4 % | 103 / 172 / 178 | 3.5 / 8.4 % | 0.159 | 0.0055 | 0.0005 |
| p90 1.464 | 4.8 / 7.5 / 8.5 % | 67 / 138 / 158 | 1.7 / 5.2 % | 0.035 | 0.0003 | 0.00005 |
| predictive | 5.3 / 8.9 / 10.2 % | 83 / 161 / 173 | 2.4 / 7.0 % | 0.092 | 0.0027 | 0.0001 |
| 0 | 6.7 / 11.1 / 12.5 % | 116 / 175 / 179 | 4.4 / 9.7 % | 0.232 | 0.0116 | 0.0012 |

- **Arms change little.**
  - Rescaling to exactly 10 % vol: p95 9.75 %.
  - The official v1cP shape at 181 days: 9.85 %.
  - Mean block 10 / 40: 10.5 / 9.2 %.
  - The HO-inclusive analog sample: 10.05 %.
  - P(> 18.11 %) stays at or below 0.0005 in every arm.
- **Reading.** A healthy v1c' book should still show about a 5 % worst drawdown and a long spell under water: the median longest spell is 83 of 181 days. A 9-10 % drawdown happens 1 time in 10-20. The 18.11 % clause is close to vacuous: it cannot fail the read at any Sharpe in the 80 % band. This is information for the user; the clause is frozen.

## 4. D-DDP95: does a trailing p95 of 26-week drawdown cover the next 26 weeks?

**The method that matters.** The K2 (15.0 %) and FcP (18.11 %) thresholds are 2 x `bookv1.spec.dd_p95`: the empirical 95th percentile of the max drawdown of every rolling 182-day window in sample. The ideation called it a bootstrap p95. It is not, so both methods were registered.
- (A) is the coded method on the trailing 3 years. Its implementation equals `dd_p95` / `max_dd` exactly on the reproduction pairs.
- (B) is a stationary block bootstrap (1,000 x 182 days, block 20) of the same trailing window.

**Primary run.** Vol-scaled BOOKX streams (the book's unit), 296 streams with >= 4 years, semiannual origins 2008-01-01 .. 2026-01-01. That gives 6,428 pairs in 55 ONC families. 413 pairs were excluded for having fewer than 60 non-zero trailing days. The intervals resample origins: each half-year is one cluster.

| | pooled | origin mean | family-weighted [95 %] |
|---|---|---|---|
| exceed p95, method A (coded) | 11.8 % | 11.2 % | **13.0 % [11.3, 14.6]** |
| exceed 2 x p95, method A | 0.30 % | 0.26 % | 0.46 % [0.11, 0.96] |
| exceed p95, method B (bootstrap) | 7.2 % | 6.8 % | 7.3 % [6.4, 8.5] |
| exceed 2 x p95, method B | 0.11 % | 0.08 % | 0.31 % [0.02, 0.66] |

- **The under-coverage is broad.** 32 of 37 origins and 50 of 55 families exceed 5 %. Per-origin shares run from 3.6 % to 17.7 %. By calendar: crypto 16.2 % (272 pairs), tradfi 11.5 % (6,026), weekly 13.1 % (130).
- **Size of the miss.** Realised / p95 has a median of 0.54, a p95 of 1.24 and a p99 of 1.63.
- **Arms** (method A, family-weighted):
  - 5-year trailing window (about the K2 in-sample length): 11.6 % [8.0, 13.1]; 2 x: 0.8 %.
  - Raw returns: 13.0 % [9.7, 16.2]; 2 x: 1.2 %. 2,532 pairs on R-unit streams with daily returns <= -1 were excluded.
  - Origins from 2018: 13.3 % [11.5, 15.3].
- **Why.** Overlapping rolling windows over three years hold only a few independent drawdown episodes, so their 95th percentile behaves like a forward p87-p89. The bootstrap breaks the windows into blocks and covers better.
- **What it means for K2 / FcP.** '2 x p95' is still a rare event per stream-half-year (about 0.5 %). It is roughly the threshold the book wants for a kill rule, but not 'twice a 1-in-20 drawdown'. The rule says user-decision; the running reads keep their frozen thresholds.

## 5. D-BOOKX-FAM: independent strategies in BOOKX

- **Inputs.** Weekly sums, 2005-01-03 .. 2026-12-20 (1,146 weeks). 1,623 of 52,003 pairs (3 %) overlap less than 104 weeks and were set to 0.
- **ONC choice.** Ward linkage plus the silhouette mean / sd rule chooses **k = 56** of 2 .. 60. The silhouette q rises with k to 0.96 at 56, then falls.
- **Eigenvalue effective N:** participation ratio 51.5, entropy 99.2, average-correlation N 34.0 (mean off-diagonal rho 0.026).
- **Largest clusters:**
  - a mixed low-correlation group of 22 (COTX 8, TRENDSR-FUT 7 and others);
  - XTA-ETF 14;
  - crypto trend 13 (XTA-CRYPTO 5, WS16-SPEC 5, TRB 2, XSEW 1);
  - three COTX blocks of 13 / 12 / 12;
  - TRENDSR-FUT 10;
  - CARRY 8.
- **Arms:** >= 4 years 53; vol-scaled 44; average linkage 29. The k <= 20 arm stops at its bound (20), so it is not informative.
- **Reading.** About 30-55 independent families. For DSR, an effective N of about 50 is the honest count for BOOKX-level selection, not 323. The labels feed D-DDP95's family weighting.

## 6. D-BN1H-QA: Binance 1h for VOVREP and STRESSCORR

**Integrity.** 180 files plus 7 refresh files, 3,874,295 hourly bars to 2026-12-28 23:00 UTC:
- 0 duplicate ts, 0 off-hour ts, 0 OHLC-inconsistent bars;
- 182 missing hours and 105 incomplete hours (fewer than 60 minutes) in total;
- 76 consecutive-hour moves above 50 %.

**Filler.** Flat bars are 0.327 %, nearly all with zero volume. 12,617 of them (0.326 % of all bars) sit in runs of 3 h or more. They are concentrated in a few coins: LITUSDT 7,815, ICPUSDT 2,486, AIAUSDT 947, PUMPFUNUSDT 639, AERGOUSDT 470, BNXUSDT 260. REPL's lesson applies to these coins.

**Merge rule.** All 7 refresh files (EOS, NEAR, SAND, SUI, XLM, XMR, ZEC):
- equal the old files on open, high, low, close, c15, qv, bq and n for every common hour (0 mismatches);
- differ in OI on 23 hours;
- drop no hour, and add 0-216 hours, ending 2026-12-27 / 28.

Rule: the refresh file supersedes for price-based statistics. This is a read rule for the consuming premises; no data was written.

**Units** (valid = present, qv > 0, consistent, outside flat runs):

| halves | floor 1,000 | floor 2,000 | floor 3,000 |
|---|---|---|---|
| IS, pilot (2024-07 .. 2025-06 / 2025-07 .. 2026-06) | 107 | **98** | 88 |
| IS, equal 2021-01 .. 2023-09 / 2023-10 .. 2026-06 | 44 | 41 | 41 |
| HO 2026-07 .. 09 / 10 .. 12-28 (floors 500 / 1,000 / 1,500) | 166 | **163** | 163 |

Premise **confirmed** on the pilot halves. The long 2021-2023 halves leave only 41 units, because few of today's Binance perps listed before 2021. REP-VOV-BN's 'IS 2021-2023 / 2023-2026H1' design would rest on 41.

## 7. D-TF-LAKE30: lake TradFi coverage for the 2027 reads

- **Reproduction.** TFLATE premise d's first bar, last bar and bar count are reproduced exactly for all 30 symbols, as of its read time (04:11:33 UTC).
- **Coverage.** Up to 2026-12-30 00:00 UTC, every symbol trades 24/7. Each has 0 missing hours, 0 duplicates and 0 OHLC-inconsistent bars since its first lake bar. 10 symbols start between 2026-04-21 and 06-15, and 20 at 2026-11-05 21:00. Weekend bars are about 29 % of each series, and every December day holds 24 bars.
- **Filler.** Removal is 0 for 22 symbols, but 13.1 % CORZUSDT, 8.5 % XLEUSDT, 3.9 % TLTUSDT, 3.1 % GDXUSDT and 2.9 % IWMUSDT. Thin weekend hours cost these symbols valid bars in 2027.
- **Collector.** All 30 are in `config/settings.yaml` `live.symbols` and 'Trading' in instruments_info; the last bar was 0.8 h old at the run. 30 / 30 are usable.
- **Cross-checks.** klines = lake on 99.94 % of 49,358 overlap bars. W1 units are 30 (gap), 30 (close) and 29 (vov). 27 of the 30 are TFTRAIT units; CORZ, IBIT and TLT are not.
- **Power** at one-sided 5 %, with three controls: 0.69 for a partial of 0.41 (TRT-TFGAP's 0.62 shrunk by a third) at n 30; 0.42 for 0.29 (REP-VOV-TF's 0.44 shrunk) at n 29. Expected W2 bars per symbol: 4,152 at December's missing rate (0).
- **Disk.** 31.5 GB free against the 20 GB floor.

Premise **confirmed**. The coverage risks are the known ones: the updater must keep running through 2027-06-25 and the disk path must hold. The klines refresh would lift n to about 250.

## 8. D-FPHI-QA: allperp funding for the decay refit

**Integrity.** 1,127 files, 2,387,507 prints:
- 0 duplicate, off-minute or off-hour ts;
- 0 prints after a closed perp's end. 288 perps are closed; their last print is 0-9 h before the end, median 1 h.
- 769 interval switches and 208 gaps;
- 69 live perps have a modal interval that differs from their current `funding_interval_min`: they switched interval during the window.
- 4,178 prints have |rate| > 1 %.

**Zero runs.** 5.0 % of prints are zero, and 111,383 sit in runs of 3 or more. Almost all are TradFi:

| type | prints in zero runs |
|---|---|
| stock | 76 % |
| ETF | 75 % |
| commodity | 56 % |
| forex | 87 % |
| crypto | 0.2 % |
| innovation | 0 % |

**Decay identity.** `desk.xs.decay_cost(last, mean_90, interval_h, 168)` equals readaud's `decay7` on 1,003 origins (1,000 random plus BTCUSDT and a 1 h and a 4 h perp), with a maximum relative difference of 0.0. The 24 h form matches an independent AR(1) sum to 3.6e-16.

**Origins and extremes** (fread's mid-rank decile flag):

| segment | origins | decile extremes | 1 h | 2 h | 4 h | 8 h |
|---|---|---|---|---|---|---|
| IS 2025-03-01 .. 2026-06-29 | 239,005 | **29,379** | 1,325 | 578 | 15,662 | 11,808 |
| HO 2026-07-01 .. 12-21 | 104,638 | **12,071** | **202** | **1** | 6,432 | 5,436 |

- **Why the pilot was larger.** The ideation's pilot reported 171,549 / 61,934 extremes. A post hoc diagnostic (not registered) reproduces that size, 188,887 IS, with an inclusive flag (last >= trailing p90 or <= p10). Under that flag, tied baseline prints such as the 0.005 % floor count as extremes. fread's mid-rank flag, which FUNDDECAY names as its flag, gives about a sixth (IS) to a fifth (HO).
- **Premise moved.** The registered floors (100,000 IS / 40,000 HO) are missed, and the 1 h and 2 h interval arms have almost no HO extremes. TradFi perps should be excluded or analysed separately.
- **Power.** 12,071 HO extremes over about 400 symbols and 174 days is still a large sample for the pooled 4 h / 8 h refit. FUNDDECAY's power statement should be restated from these counts.

## 9. Mistakes and fixes

- **D-BOOKX-FAM first ran on a longer window than registered.** 34 streams start before 2005, so the first run used weekly data from 1996, against the registered start of 2005-01-03. It was corrected and rerun before any reading was written: n_eff 54 became **56**. D-DDP95 was rerun with the corrected labels and is unchanged to three decimals (13.0 %; 53 -> 55 families). The first outputs are kept in `superseded/`.
- **D-V1CP-STRESS crashed on its first run** (a polars date call). It was fixed and rerun. A cosmetic label (the VIX file's last close date, shown after forward fill) was then fixed and the check rerun; every number was identical.
- **Spec premises corrected by the checks:**
  - The K2 / FcP p95 is a rolling-window percentile, not a bootstrap. Both are reported.
  - The pilot's allperp extreme counts used a tie-inclusive flag.
  - The pilot's 'more Binance units with 2021-2023 halves' is wrong: there are fewer (41).
- **One rule turned out uninformative:** D-BOOKX-FAM's k <= 20 arm is bounded by its own range.

## 10. Desk / user decisions (none applied)

1. **AUD-V1CP-CORR-L context (desk).** Historically the clusters diversify in stress. The one set to watch in 2027 H1 is VIX > 30 days (IS r 0.21, interval reaching 0).
2. **FcP expectation (desk / user).** Expect a worst drawdown of about 5 % (1 in 10: 8.7 %) and a long spell under water (median 83 days) at the expected Sharpe. The 18.11 % clause is nearly vacuous (P 0.00005; 0.0012 even at S = 0). It is frozen for this read, so nothing changes now.
3. **Threshold method (user).** A trailing rolling-window p95 under-covers (13 % vs 5 %); '2 x p95' is a ~0.5 % per half-year event per stream. For future kill or success thresholds, prefer the block-bootstrap p95 (7 %), or state the threshold as a forward quantile. The K2 15.0 % and FcP 18.11 % stay frozen for the running reads; any change is a new id.
4. **DSR effective N (desk).** Use about 50 (ONC 56, participation ratio 52) for BOOKX-level selection, beside the ledger's n_trials.
5. **VOVREP / STRESSCORR (desk, premise).**
   - Adopt the 7 Binance refresh files as a read rule.
   - Exclude or flag LIT, ICP, AIA, PUMPFUN, AERGO and BNX filler runs.
   - Use the pilot halves (98 IS / 163 HO units). The 2021-2023 halves leave 41.
6. **FUNDDECAY (desk, before registration).**
   - Restate the extreme counts (29,379 IS / 12,071 HO).
   - Exclude TradFi perps (zero funding) or give them their own arm.
   - Drop or pool the 1 h / 2 h interval arms (202 / 1 HO extremes).
   - Keep the decay identity as the RB check.
7. **TFLATE 2027 reads (user).** Keep the updater running and the disk above the floor through 2027-06-25. The klines refresh (data gap 1) remains the way to lift the reads from 30 to about 250 symbols.
