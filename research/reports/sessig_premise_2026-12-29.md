# SESSIG premise D-SESSIG-P: TFRISK's session ratios rebuilt, the live stop mechanics, proxy, counts and power (2026-12-29)

- Charter v3 PS-1 / RB-1 step before the SESSIG registration (IDEATION-11 2026-12-29k, programme 1, commit 53bd8d9). **Counts and mechanics only.** No hit rate by origin session, no 4h variance ratio by cash overlap, no per-symbol Part A / Part B ratio and no reopen-hour ratio was computed. Power pilots use crypto placebos (BTC / ETH / SOL with the US session labels) or analytic formulas.
- Inputs: the IDEATION-11 exact checks (research/reports/ideation11_dchecks_2026-12-29.md: D-TF-4HBUILD match, D-TF-IDXWKND confirmed), TFRISK (premise f257fc7, registration cd080a5, results 32b7efc) and JANREP's frozen `session_factors.json` (sha256 1378aa88..., read only, not modified).
- Code: `src/ai_trader/research/sessig/` (common, data, fp, stats, premise, run, record, later; frozen here) and the frozen inputs `factors_crossfit.json` (sha256 f4f6bba0dc18c947c4bcfc9da198bc47c948fdd844c00641da88ec27af7f5325) and `pins.json` (11 source hashes for the later read). Tests: `tests/test_sessig.py` (10, offline, pass). Outputs: `data/research/sessig/premise_*.json`, `panel_1h.parquet`, `panel_4h.parquet` (git-ignored, about 3 MB).
- Every job ran under the governor (light slot, 1 thread, `--mb 800`). Nothing live was changed. SPYUSDT is excluded everywhere.

## 1. Comparators and the RB-1 reproduction (PS-1a): all exact

| comparator | check | result |
|---|---|---|
| house 1h stop sigma (robust_bc, in force) | SESSIG's 1h panel sigma at the bar open vs `risk.sigma.sigma_risk`, MSTR 06-15 / TSLA 10-15 / NVDA 12-15 15:00 | 3 / 3 exact (relative difference 0) |
| D-TF-SIGFN values | `sigma_risk` now vs the published NVDA 1h 0.0064628 (12-15) and XAU 1h 0.0022687 (12-28) | 2 / 2 exact |
| in-force 4h sigma (lake 4h bars) | SESSIG's `sig4_lake` vs `sigma_risk(sym, '4h')`, TSLA 12-15, NVDA 12-21, QQQ 12-28 | 3 / 3 exact. On the same bars the backfilled series' sigma is 1.02x, 1.16x and 1.02x the in-force value (longer history, different warm-up) |
| **TFRISK's session ratios (RB-1)** | AUD-SIG-TFSESS's L for stock / ETF and commodity x us_cash / extended / weekend / closed_weekday x IS / HO, rebuilt on TFRISK's own frozen code (`tfrisk.data.tfsess_symbol`, `tfrisk.stats.tfsess`) and again on SESSIG's own 1h panel | 32 / 32 equal to the published values (max abs difference 0.0) with equal bar counts. Stock / ETF cash ratio **2.5004 (IS) / 2.0513 (HO)** on both code paths |
| JANREP's frozen factors | `session_factors.json` (sha256 checked) vs exp(L) of TFRISK HO | 8 / 8 equal |

**Cross-fit factors frozen here** (`factors_crossfit.json`, f = exp(L) from TFRISK's published arms). Origins in IS use the HO table, origins in HO use the IS table:

| arm | table | us_cash | extended | closed_weekday | weekend |
|---|---|---|---|---|---|
| stock / ETF | IS ratios (used on HO origins) | 2.5004 | 0.8162 | 0.8197 | 0.3454 |
| stock / ETF | HO ratios (used on IS origins) | 2.0513 | 0.8586 | 0.6299 | 0.2560 |
| commodity | IS | 1.4061 | 0.9717 | 1.0723 | 0.7489 |
| commodity | HO | 1.2857 | 1.0279 | 1.0569 | 0.3885 |

## 2. Stop-hit mechanics from the live code (PS-1c)

- **Placement** (`execution/gate.py` placement, cited at origin): stop log distance = k x sigma.per_bar, with k = min(max(1.5 sqrt(bars per day), 0.5), cap). The cap is `stop_cap.json` applied_cap_sigma **3.970**. So a 1h strategy's stop sits about 3.97 sigma_1h from entry and a 4h strategy's 3.67 sigma_4h. Stop = entry x exp(-side x dist).
- **Trigger:** a resting exchange stop triggered by **MarkPrice** (`config/risk.yaml` live_small.stop_trigger_by). Paper fills trigger on the bar low / high as a stand-in (`crates/at-exec/src/paper.rs`).
- **Sigma:** `spec_in_force` at the data cut is robust_bc (close-to-close, no session term; the 1h and 4h values above).
- **What this means for the registered statistic.** IDEATION-11's k = 3 over a 4h window is 3 x sigma_1h x sqrt 4 = 6 sigma_1h, wider than live. The k = 2 arm (4 sigma_1h) is the live 1h placement. Both are kept as specified (TW-1). The window is fixed, so the live exit by strategy signal is not modelled.
- **First passage** (`stats.first_passage`): it returns the known answer on a synthetic 10-bar path with both sides, and it drops origins whose window has a missing hour.
- **4h aggregation** (`data.agg_4h`) equals the lake 4h bars on all 16,840 bars where both exist (0 field mismatches). This reproduces D-TF-4HBUILD on SESSIG's own code; its 17,020 included bars dropped here by the data cut and the SPY exclusion.
- **D-TF-IDXWKND** (cited): neither the index nor the mark is frozen off-hours (weekend mark range 0.94x the last range; 2.7 % zero-range weekend mark bars). A MarkPrice stop can therefore trigger on a weekend.

## 3. Proxy and counts (PS-1b / c)

**Proxy rule (b).** LAST vs MARK 1h first passage on the Nov-Dec windows where both exist (k = 3, house D, every origin, both sides). Side-level disagreement is **0.19 % (stock / ETF, 4h, 23,350 origins)** and 0.26 % at 24h. Commodities: 0.17 % / 0.06 %. That is far below the 10 % threshold, so **IS (LAST only) carries no void flag**. Only the disagreement share was printed.

**Origins** (1h bar opens with a house sigma and a complete window; origin class = session at the origin instant):

| segment | arm | us_cash | extended | closed_weekday | weekend | symbols | cash symbol-days |
|---|---|---|---|---|---|---|---|
| IS 03-09..06-30 | stock / ETF | 1,024 | 1,621 | 1,655 | 1,868 | 9 | 172 |
| HO 07-01..12-28 | stock / ETF | 9,118 | 14,557 | 14,187 | 15,592 | 30 | 1,540 |
| IS | commodity | 1,025 | 1,606 | 1,574 | 1,795 | 4 | 171 |
| HO | commodity | 2,976 | 4,720 | 4,568 | 5,100 | 4 | 500 |

- The 24h counts are 0-2 % lower (window completeness).
- Mark-trigger origins exist from 11-05 (stock / ETF cash 3,840).
- The 9 IS stock / ETF symbols are AAPL, GOOGL, INTC, MSTR, MU, NVDA, QQQ, SOXL and TSLA. IS covers late May-June for most of them because of the 30-day listing burn-in (as in TFRISK).

**4h bars** (backfilled exact series with a house sigma):

| segment | overlap >= 2 h of US cash | no cash overlap | partial |
|---|---|---|---|
| IS, stock / ETF | 304 bars (155 symbol-days) | 1,025 | — |
| HO, stock / ETF | 2,305 (1,458) | 9,417 | 1,180 |

- The in-force lake-only 4h sigma exists on only 340 HO cash bars (December) and on none in IS. That is why the backfilled series is the primary comparator, the user's 4h backfill option (D-TF-SIGFN), and the in-force path is an arm.

**Week reopen bars** (with a house sigma):

| segment | stock / ETF Monday 04:00 ET | commodity Sunday 18:00 ET | post-holiday 04:00 ET |
|---|---|---|---|
| IS | 39 bars in **5 weeks** | 37 bars in 12 weeks | 2 |
| HO | 328 in 25 weeks (160 with mark bars) | 104 in 26 weeks | 20 |

- **Deviation, disclosed.** The first counts check required at least 50 IS Monday bars and failed (39 bars in 5 weeks, because of the burn-in). It was replaced by 'both segments counted', with the IS power stated below, before registration. MEC-TFWKND-GAP's IS segment is thin.

**TRT-TFSESS** (stock / ETF perps with >= 15 cash days in Part A 11-05..12-01 and in Part B 12-02..12-28):
- 10 symbols: AAPL, GOOGL, INTC, MSTR, MU, NVDA, QQQ, SOXL, SPCX, TSLA.
- The 16 perps listed on 11-04/05 have no house sigma until early December (burn-in), so they miss Part A.
- The IS -> HO arm has 9 symbols.

## 4. Metric sanity (PS-1d)

All six synthetic checks behave:
- all-zero hits give a gap of 0 (no pass);
- a session ratio with no house gap is 'not evaluable' (neither pass nor fail);
- empty origins give NaN;
- Spearman with n < 4 gives None, and on identical ranks gives 1;
- an empty variance ratio gives None without failing.

## 5. Power (PS-1e; pilots off target)

| id | pilot | SE at the target | power |
|---|---|---|---|
| AUD-TFSTOP-HIT | crypto placebo, cash-minus-all difference of the k = 3 / 4h hit rate (symbol-day bootstrap) | 0.56 pp IS (172 cash symbol-days), 0.18 pp HO (1,540) | > 0.99 / 1.00 at 5 pp vs h0 2 pp |
| AUD-TFSTOP-SESS | SE(R) ~ SE(g) sqrt(1 + R^2) / g_house at an assumed g_house 6 pp and R 0.2 (assumption disclosed) | 0.095 IS, 0.030 HO | 0.93 / 1.00 |
| AUD-SIG-TF4H | crypto placebo 4h log ratio, cash-overlap bars | 0.082 IS, 0.050 HO | 0.65 / 0.95 at ln 1.3 vs ln 1.1 |
| MEC-TFWKND-GAP | crypto placebo Monday 04:00 ET bars, week clusters | IS 0.35 (5 weeks); HO 0.32-0.68 | IS 0.43; HO 0.19-0.47 at ln 2 vs ln 1.2 |
| TRT-TFSESS | Fisher analytic, n = 10 | 0.38 (z) | **0.17** at rho 0.6 |

TRT-TFSESS is far below 0.5. Its IP-1 later read **TRT-TFSESS-L** must therefore be registered before 2027-01-01 00:00 UTC:
- base: Nov-Dec 2026 at this premise's data cut;
- target: Jan-Feb 2027;
- read on or after 2027-03-02;
- code `sessig.later`, which refuses before the date or on a changed pinned source (`pins.json`).

MEC-TFWKND-GAP's power is also low and is disclosed. No later read is planned for it here.

## 6. What the registration fixes (before any outcome)

- **Origin class:** the session at the origin instant (the placement time). A variance factor uses the class at the origin (primary) or each window bar's midpoint class (window arm).
- **AUD-TFSTOP-SESS primary:** the origin factor. D = k sigma sqrt(f(origin class)) sqrt(H) is what a per-bar session sigma fed to the unchanged engine would place. The window-integrated factor is an arm.
- The ratio is evaluated only when g_house >= 2 pp. Bootstrap draws with g_house <= 0 count as R = +inf (conservative).
- **AUD-SIG-TF4H** uses the backfilled exact 4h series (sigma on it with the house filters and burn-in). Its no-overlap arm mirrors the cash arm: h0 ln(1 / 1.1), target ln 0.77.
- **MEC-TFWKND-GAP primary:** stock / ETF Monday 04:00 ET bars on NYSE trading Mondays. Commodity Sunday 18:00 ET is a ruled arm (Holm with the primary). Post-holiday 04:00 ET bars and stock / ETF Sunday 18:00 ET are reported.
- **Holm** within each id's segment as stated in the registry; Sidak at ledger n_trials as the harsh reading; analytic companion p beside every bootstrap p.

## 7. Disclosures

- **Seen before registering:** the counts above, the LAST / MARK disagreement share, the crypto placebo SDs, TFRISK's published ratios (also in the ideation) and the in-force / backfilled 4h sigma ratio on three bars.
- **Not seen:** any SESSIG target statistic.
- **One dry run of run.py's code paths** on crypto placebo panels (BTC / ETH / SOL labelled as TradFi arms; outputs discarded in memory) checked that the code executes before freezing. It touched no TradFi symbol.
- The counts check threshold change is in section 3.
