# V11CAP premise D-V11CAP-P: V11 reproduces, the equity cap builds, and the placebo-cap lines are calibrated (2027-01-02)

IDEATION-25 2027-01-02d (research/ideation/2027-01-02d_candidates.md, commit d9ee6dd), programme 8 V11CAP: section 6 item 14 (OVL-V11-EQCAP), the section 1 PS-1(d) and RB-1 rows, section 8 row 8. Charter v4 (research/reports/meta4_2026-12-30.md). This premise is committed alone, before registration and before any outcome of OVL-V11-EQCAP: no stream of the real equity-capped book, no Sharpe of it and no tau multiplier of it was computed.

- **Code:** `src/ai_trader/research/v11cap/` (`common`, `premise`, `run`, `later`; `run` and `later` are frozen at this commit). Tests: `tests/test_v11cap.py` (7 offline, synthetic).
- **Outputs** (git-ignored, `data/research/v11cap/`): `premise.json`, `premise_build.json`, `premise_worlds.npz`, `premise_feed.json` (under 0.1 MB). The held weekly correlation pairs (60 MB) are cached in the scratch directory only.
- **Jobs:** every Python call ran under the governor (light slot, `--mb 800`, 1 thread).
- **Untouched:** nothing was downloaded. No lake write, and no change to config, crates, desk code, scripts/ops, the engine, gates, loops or processes. The V11 engine (`v11u.fastv11`), `v11hrp`, `v11vt` and `trendsr` were imported, never edited.

## 0. The precondition and how the spec applies

The spec starts V11CAP "only after AUD-V11-VOLCAL (if it contradicts, the re-fit premise changes)". AUD-V11-VOLCAL was read by V11VT (research/reports/v11vt_2027-01-02.md): **inconclusive** (book VR5 0.966, lines 0.914 / 1.120). It did not contradict, so the spec's conditional clause does not fire and **the claim is registered as written**: the equity budget capped at 0.15, the excess spread pro rata, the IDM on weekly correlations, tau re-fitted to V11's realised vol.

Context disclosed: V11VT found the asynchronous-close effect concentrated in equities (equity sleeve VR5 1.13; the non-NA sleeve follows the NA sleeve with slope 0.020, NW t 3.8), while bonds (0.92), metals (0.86) and crypto (0.88) mean-revert within the week. Its bearing put the equity-cluster effect in V11CAP, as a mild equity cap rather than a book-wide IDM change, and said V11CAP's re-fit "can keep the daily IDM". The spec does not make the IDM choice conditional on that, so the weekly IDM stays in the registered claim and **the daily-IDM cap is an arm** (no verdict weight).

## 1. What is compared

V11 sizes every market by `SIGNAL / 10 x tau x wcopy x IDM / sigma`, with `wcopy` = 1/n over the markets in its universe (a risk budget on vol-normalised positions). The capped book changes three things and nothing else (same signals, gates, buffer, costs and engine loop):

- **Budgets.** On every session, if the official equity class's total 1/n share s exceeds 0.15, each equity market's budget is scaled by 0.15 / s and every other live market's by 0.85 / (1 - s). Budgets still sum to 1. The ten members are ES, NQ, RTY, SXF, NIY, FDAX9, FESX9, LFT9, HSI and YAP4.
- **IDM.** The engine's formula, min(4, 1 / sqrt(W' R W)), on the capped budgets, where R is V11VT's held weekly correlation pairs: `v11hrp.common.trailing_corr` of W-FRI week sums at each week's last session, over 252 sessions, pairwise complete, with fewer than 40 common weeks falling back to the engine's EWM correlation; held until the next week end.
- **Tau.** One scalar m on tau, so that the stream's P1 (2010-18) realised daily-sampled vol equals V11's (12.69 %). Two ratio steps are followed by the final run.

D = net Sharpe(capped) - net Sharpe(V11), per cell, on daily net returns (sqrt 252).

## 2. RB-1: every parent number reproduces exactly

| check | stored | reproduced |
|---|---|---|
| V11U OFFICIAL IS Sharpe, 2005-01-04 .. 2026-06-30 | 0.566 | 0.5663 |
| official stream sha256[:16] (V11HRP's registration) | 1392e4c88ee00ff1 | 1392e4c88ee00ff1 |
| V11 net Sharpe, IS 2010-01 .. 2026-06 | 0.379 | 0.3789 |
| V11 realised vol, same window | 12.55 % | 12.555 % |
| V11HRP's stored V11 stream (streams.parquet) | | max abs diff 0.0 |
| this module's engine copy (`simulate_c`), defaults and explicit 1/n budgets + IDM, vs fastv11.simulate | | max abs diff 0.0 / 0.0 |
| `simulate_c` with V11HRP's HRP budgets vs `v11hrp.run.hrp_stream` and V11HRP's stored HRP stream | | 0.0 / 0.0 |
| HRP IS vol vs V11 | 15.0 % vs 12.6 % | 14.98 % vs 12.55 % |
| HRP IS max drawdown vs V11 | 38.5 % vs 25.9 % | 38.54 % vs 25.87 % |
| class budgets, IS: Ags HRP vs V11 | 0.35 vs 0.23 | 0.348 vs 0.234 |
| class budgets, IS: Equity HRP vs V11 | 0.12 vs 0.21 | 0.123 vs 0.212 |
| V11VT: book VR5, IS | 0.966 | 0.9660 |
| V11VT: equity sleeve VR5, IS | 1.128 | 1.1280 |
| V11VT: non-NA sleeve on the lagged NA sleeve (slope, NW t) | 0.020, 3.8 | 0.0202, 3.83 |
| the IDM formula (`idm_of`) vs the engine's IDM; weekly pairs vs V11VT's stored IDM_week | | equal / equal |

The panel ends 2026-12-22. FUTHZ, FUTPC and V11SIG (research/reports/*_2027-01-02.md) were read as context; none of their numbers enters this design.

## 3. Counts and the cap's footprint (budgets only, no returns)

**Date-unit check.** The cells hold IS 4,260 sessions / 861 W-FRI weeks (2010-01-04 .. 2026-06-30), P1 2,324 / 470, P2 1,034 / 209, P3 902 / 183, HO 125 / 26 (2026-07-01 .. 2026-12-22). These equal V11VT's counts. The paired-difference code (`v11hrp.common.d_cells`) scores exactly these sessions per cell (check `pair_cells_use_segment_days`). V11SIG's microsecond-vs-nanosecond leak cannot occur here: every bound is a pandas Timestamp compared on the engine's DatetimeIndex.

| cell | equity 1/n share (mean; min / max) | cap binds | live markets (median) | live equity (median) | other markets' multiplier (median) |
|---|---|---|---|---|---|
| 2005-09 (engine warm-up, not scored) | 0.243 (0.0 / 0.8) | 99.3 % | 39 | 7 | 1.036 |
| IS 2010-26H1 | 0.212 (0.200 / 0.227) | 100 % | 43 | 9 | 1.075 |
| HO | 0.217 (0.209 / 0.217) | 100 % | 46 | 10 | 1.086 |

Class budgets, IS average, capped vs V11: Equity 0.150 vs 0.212, Ags 0.252 vs 0.234, FX 0.227 vs 0.210, Metals 0.126 vs 0.117, OilGas 0.122 vs 0.113, Bond 0.118 vs 0.109, Crypto 0.006 vs 0.005.

**IDMs over IS sessions:**

| IDM | q10 | q50 | q90 |
|---|---|---|---|
| V11, daily (engine) | 2.29 | 2.61 | 2.95 |
| V11 budgets, weekly pairs (V11VT) | 2.06 | 2.57 | 3.11 |
| capped budgets, daily pairs | 2.33 | 2.68 | 2.94 |
| capped budgets, weekly pairs (registered) | 2.15 | 2.63 | 3.16 |

The capped weekly IDM over V11's daily IDM has q10 / q50 / q90 0.89 / 1.01 / 1.12 (P1 1.01, P2 0.98, P3 1.05), with no cap hits. Budget x IDM per class (IS median): Equity 0.39 capped vs 0.55 V11; every other class gains about 9 %. So the cap moves about 0.16 of the book's sizing scalar out of equities, and the weekly IDM roughly offsets the diversification gain in the daily IDM.

**Fix (before any null world): YM.** The first build counted U47's YM (class Equity, never in the official mask) as an eleventh member. YM carried no budget either way, but the member list and the placebo size must be the official ten. `eq_members` was restricted to the official names and the build rerun.

## 4. PS-1(d): null families, lines and calibration

The ideation names "V11HRP's widest of six families". V11HRP's PERM and RTREE permute HRP budget vectors; they do not describe a cap on one cluster with a re-fitted vol target (V11VT had to replace them for its IDM change for the same reason). **Amendment (disclosed): the placebo families are caps of the same size and level on groups that carry no equity information.** Each world is a full engine run with its own capped budgets, its own weekly-correlation IDM and its own tau re-fit:

- **RCAP** (200 worlds): 10 markets drawn at random from the non-equity pool. The pool is the 33 non-equity official markets live in at least 80 % of IS sessions: FX 9, Ags 10, OilGas 5, Metals 5, Bond 4. Crypto is excluded.
- **RCLUS** (200 worlds): a random correlated cluster. A random pool market is the seed, and 9 more are drawn at random from its 15 most correlated pool markets (daily correlations over 2005-09, before IS). This asks whether capping *any* correlated cluster of ten does as well.
- Both families are used raw and centred on their medians. The sixth family is the real pair's centred stationary week bootstrap (13-week blocks, 2,000 draws, both skews), computed at the run. Its expected size from 60 placebo pairs (500 draws each) is IS +-0.058.

All 400 worlds re-fitted tau to within 0.1 % of the target (P1 vol ratio 0.9991 .. 1.0009). Their tau multipliers had q05 / q50 / q95 of 0.97 / 1.00 / 1.03 (RCAP) and 0.95 / 0.97 / 1.04 (RCLUS). The placebo streams correlate with V11 at a median of 0.99 in IS (minimum 0.984). There were 200 distinct sets in each family.

| cell | RCAP raw q05 / q50 / q95 | RCAP centred q05 / q95 | RCLUS raw q05 / q50 / q95 | RCLUS centred q05 / q95 | **registered placebo lines lo / hi** | expected with the bootstrap |
|---|---|---|---|---|---|---|
| IS | -0.018 / +0.019 / +0.065 | -0.038 / +0.046 | -0.010 / +0.039 / +0.074 | -0.049 / +0.035 | **-0.049 / +0.074** | -0.058 / +0.074 |
| P1 | +0.019 / +0.066 / +0.126 | -0.047 / +0.059 | +0.034 / +0.078 / +0.124 | -0.044 / +0.046 | **-0.047 / +0.126** | -0.075 / +0.126 |
| P2 | raw median -0.080 | | raw median -0.061 | | **-0.172 / +0.073** | -0.172 / +0.106 |
| P3 | raw median +0.049 | | raw median +0.072 | | **-0.082 / +0.133** | -0.083 / +0.133 |
| HO | raw median -0.073 | | raw median -0.006 | | **-0.401 / +0.213** | -0.401 / +0.213 |

**What the null worlds show (seen, disclosed).** Capping a random group of ten markets and spreading its excess raises V11's IS Sharpe on its own: raw medians are +0.019 (RCAP) and +0.039 (RCLUS). The gain comes mostly from P1 (+0.07 / +0.08), with P2 negative and P3 positive. So **a cap 'works' generically**, and a naive reading against zero is miscalibrated:

| rule on no-equity-information worlds | RCAP | RCLUS |
|---|---|---|
| bare D > 0 (raw) | **79 %** | **87.5 %** |
| raw D above the bootstrap's expected line alone | **9.5 %** | **17 %** |
| centred D above the bootstrap line alone | 1.5 % | 0.0 % |
| registered rule, in family (centred worlds) | 0.0 % | 0.0 % |
| registered rule, held out (own first-half lines + other family + bootstrap, judged on the second half) | 0.0 % | 0.0 % |
| registered rule, held out, false contradicts | 1.0 % | 3.0 % |
| other family + bootstrap lines | 0.0 % | 0.0 % |

The raw families therefore belong in the registered line: the real equity cap must beat what a cap on a random group of the same size earns. The registered rule follows V11HRP (`v11hrp.common.verdict_is` / `verdict_ho`). IS supports iff D_IS > 0 and D_IS > hi_IS, and every period's D is at or above its own lo. It contradicts iff D_IS < lo_IS. HO supports iff IS supports and D_HO > 0 and D_HO > hi_HO; it contradicts iff D_HO < lo_HO. Lines per cell: lo = min(placebo lo, the real pair's bootstrap q05), hi = max(placebo hi, the real pair's bootstrap q95). **No fix to the rule was needed: its false support is 0 % in family and held out.**

## 5. Power (DCHK22 x 0.5) and IP-1

A true Sharpe gap d is added to the centred placebo worlds (joint with the period clause) and, separately, to normal noise at the bootstrap's expected scale; the smaller of the two is taken, then halved.

| true d | IS placebo joint | IS bootstrap-normal | IS (min) | **x 0.5** | HO |
|---|---|---|---|---|---|
| +0.05 | 0.14 | 0.25 | 0.14 | **0.07** | 0.02 |
| +0.10 | 0.84 | 0.76 | 0.76 | **0.38** | 0.07 |
| +0.15 | 1.00 | 0.98 | 0.98 | **0.49** | 0.20 |
| +0.20 | 1.00 | 1.00 | 1.00 | **0.50** | 0.44 |

The ideation's realistic power (0.10) fits a gap of about +0.05 Sharpe, which is the size a 0.06 budget shift inside a 0.99-correlated stream can plausibly make. HO power is below 0.5 at every size, so **IP-1 later read OVL-V11-EQCAP-L**. It uses 2027 H1 (2027-01-04 .. 06-30) from the trendsr.forward producer's merged cache (the feed builds 46 markets to 2027-01-01 with all ten equity members), `v11cap.later`, frozen here, and is read on or after 2027-07-15. Lines are recomputed on the window from 100 RCAP and 100 RCLUS worlds (each with its own tau re-fit) plus the window's bootstrap.

**Cost break-even.** None material: the cap moves sizes, not signals. Both streams pay the engine's base costs, and a 2x-cost arm is reported.

## 6. Families, prior, multiplicity

- **OVL-V11-EQCAP:** overlay (an edge kind); analyst 0.15 -> / 3 0.05 -> cap **0.030**. Registry label V11U, which `ledger.family_of` maps to TREND (n_trials 2,050 at this premise, on origin's trials.yaml). PROGRAM 14,154.
- **D-V11CAP-P:** descriptive; DESKAUD (FORECAST), no trial count.
- **Multiplicity:** one historical id, so Holm equals its p. Sidak at TREND and at PROGRAM are the harsh readings.
- **tier3a:** only after a clean holdout pass net of costs.

## 7. Checks: 22 / 22 pass

RB-1 (10: V11U, sha, 0.379, 12.55 %, the V11HRP V11 stream, the engine copy, the IDM formula, the HRP stream, the HRP numbers, the V11VT numbers), week counts 861 / 26, the pair cells' sessions, ten official equity members, budgets summing to 1, the cap binding on IS, the weekly pairs equal to V11VT's, a pool of at least 20, the null families sized, tau re-fit converged, the lines straddling zero, the registered rule's false rate at or below 5 %, and the later feed.

## 8. Mistakes (disclosed)

1. The first build counted YM as an equity member (section 3). It was fixed and rerun before any null world.
2. Two interpreter calls of mine were refused by the permission layer before they ran: a bare `python3 -c "print(1)"` sanity call appended to a file read, and an ungoverned `governor.py status` call. Both broke the "every Python call under the governor" rule, and neither executed. Every other Python call ran under the governor.

Nothing was downloaded. There was no lake write, and no config, crate, desk code, scripts/ops, frozen code, engine, gate, loop or process was touched. No order was placed.
