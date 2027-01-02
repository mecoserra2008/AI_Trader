# V11SIG premise (D-V11SIG-P), 2027-01-02

IDEATION-25 (research/ideation/2027-01-02d_candidates.md, commit d9ee6dd), programme 4 V11SIG: section 6 items 5 (MEC-V11-RESPCURVE) and 17 (OSA-V11-RESPML), section 7 row 6 (D-V11SIG-P). This premise is committed alone, before registration and before any outcome of the two ids. No response per unit of the real forecast was computed in any IS or HO cell, and no D, shape fit or ML score was computed on the real forecast-target pairing. Code: `src/ai_trader/research/v11sig/` (common, premise, run, later; run.py and later.py are frozen at this commit). Tests: `tests/test_v11sig.py` (12 offline). Outputs: `data/research/v11sig/` (panel.npz, premise*.json|npz; under 5 MB). Every Python call ran under the governor (`--mb 800 --slots light --threads 1 --name v11sig`). Checks: **16 / 16 pass**; panel.npz sha256[:16] bbba91f754cd5876 (the run refuses a changed panel).

## 1. Reproductions (RB-1) and feature checks

| check | stored | reproduced |
|---|---|---|
| V11U OFFICIAL IS Sharpe, 2005-01-04 .. 2026-06-30 | 0.566 | 0.5663 |
| official stream sha256[:16] | 1392e4c88ee00ff1 | 1392e4c88ee00ff1 |
| V11 net Sharpe, IS 2010-01 .. 2026-06 (V11HRP) | 0.379 | 0.3789 |
| V11 realised vol, same window (V11HRP) | 12.6 % | 12.55 % |
| V11VT's book VR5 on 2010-26H1 (v11vt.common.vr_series, frozen) | 0.966 | 0.9660 |
| V11HRP's and V11VT's stored V11 streams (streams.parquet) | | max abs diff 0.0 / 0.0 |
| SIGNAL rebuilt from the engine's TS part and this module's cross-sectional part | | max abs diff 0.0 |
| TS_trend's normalisation rebuilt from the three speed components (6 markets) | | max abs diff 0.0 |
| targets start at the first own bar after the forecast's week end (every market-week) | | 0 violations |

The panel ends 2026-12-22 (Tuesday), so the grid's final partial week is never a target.

## 2. The weekly panel and D-V11SIG-P counts (forecasts only)

The forecast of week w is the market's SIGNAL at its last own bar on or before the week's last grid session. The market must be in the engine's universe and its last bar at most 10 sessions old. The target z is the move from the adjusted open of the market's first own bar in week w+1 to the adjusted close of its last own bar that week. It is divided by the engine's own ex-ante price-point vol (daily_vol_abs) times the square root of the week's own sessions. This is the engine's execution: a position set on the close fills at the next open, and the old position carries the weekend gap. The panel has 1,408 W-FRI weeks from 2000-01-07 to 2026-12-22. IS holds 859 weeks (P1 469, P2 209, P3 181), HO 25 and 2005-09 260. IS target weeks by own sessions: 31,302 of five, 6,454 of four and 190 of three or fewer.

Market-weeks with a forecast and a target, by |SIGNAL| bin:

| cell | all | [0, 5) | [5, 10) | [10, 15) | [15, 20] | capped at 20 |
|---|---|---|---|---|---|---|
| IS 2010-26H1 | 36,796 | 9,277 | 10,502 | 7,862 | **9,155** | 1,165 (3.2 %) |
| P1 2010-18 | 19,630 | 5,009 | 5,580 | 4,002 | 5,039 | 680 (3.5 %) |
| P2 2019-22 | 9,008 | 2,126 | 2,597 | 2,071 | 2,214 | 202 (2.2 %) |
| P3 2023-26H1 | 8,158 | 2,142 | 2,325 | 1,789 | 1,902 | 283 (3.5 %) |
| HO 2026-07 .. 12 | 1,104 | 297 | 258 | 211 | 338 | 50 (4.5 %) |
| 2005-09 (training only) | 8,557 | 2,359 | 2,330 | 1,687 | 2,181 | 372 (4.3 %) |

The mean |SIGNAL| in the bins is 2.57 / 7.48 / 12.29 / 18.51 (IS). **The top bin is not thin.** The ideation expected few strong-signal market-weeks, but a quarter of IS market-weeks sit at |SIGNAL| >= 15, because SIGNAL is normalised to a trailing mean |SIGNAL| of 10. Only 3.2 % sit at the cap itself. The top bin holds 279-731 market-weeks in every IS year (2026 is a half year). By class it holds Ags 2,178, FX 2,032, Equity 1,887, OilGas 1,070, Metals 1,006, Bond 951 and Crypto 31 (IS). So the per-class arm is informative except for crypto, which has 194 IS market-weeks in all.

The speed components are collinear: their correlations are 0.87 (fast / medium), 0.88 (medium / slow) and 0.61 (fast / slow), with VIF 7.4 / 20.4 / 7.8 (20.8 for the medium speed with the cross-sectional part added; the cross-sectional part itself has VIF 1.7). So no linear model in OSA-V11-RESPML uses the three speeds jointly. The linear baseline is z = b x SIGNAL; the MLP and LightGBM see them, and permutation importance is read inside folds only.

## 3. MEC-V11-RESPCURVE: null families, lines and the fixes made before registration

D = r_[15,20] - r_[5,10), where r_b = sum over the bin of sign(S) z divided by sum |S|. D is negative when the response is concave. The premise families use the real panel's forecasts and targets with the pairing destroyed or planted (1,000 worlds each):

| family (IS) | q05 | median | q95 |
|---|---|---|---|
| shifted-signal (each market's forecast circularly shifted >= 52 of its own valid weeks) | -0.00301 | -0.00076 | +0.00153 |
| **common-shift** (all markets shifted by one lag >= 52 weeks; added by the premise) | -0.00431 | -0.00077 | +0.00261 |
| forecast-shuffle within market | -0.00352 | -0.00119 | +0.00104 |
| sign-randomised (one sign per 13-week block for all markets) | -0.00348 | +0.00019 | +0.00345 |
| planted-linear (a common-shift world plus 0.004 x S') | -0.00433 | -0.00092 | +0.00259 |

Registered fixed lines are the widest q05 / q95 over these five families, raw and centred on each family's median:

| cell | lo | hi |
|---|---|---|
| IS | -0.00433 | +0.00351 |
| P1 | -0.00529 | +0.00481 |
| P2 | -0.01116 | +0.00904 |
| P3 | -0.01054 | +0.00705 |
| HO | -0.02411 | +0.02247 |

At the run, each cell's line is widened by two centred run-time families (2,000 draws each): the stationary week-block bootstrap (mean block 13 weeks, all markets jointly) and the market bootstrap (whole series drawn with replacement).

**Fix 1 (before registration): common-shift worlds.** The first pass had four families (shifted, shuffle, sign, planted on per-market shifts). Held out, the sign-randomised family falsely contradicted the rule 12.9 % of the time. Per-market shifts destroy the cross-market alignment of the forecasts: when many markets trend together, their signed targets co-move, and only the sign-randomised family kept that. I added common-shift worlds, which keep the alignment, and moved the planted and power worlds onto common-shift bases. The IS lo moved from -0.00359 to -0.00433. **Held-out false rates of the registered rule are now <= 5.0 % for every family** (support: shifted 0.3 %, common-shift 4.5 %, shuffle 1.2 %, sign 1.7 %, planted-linear 4.1 %; contradiction <= 4.9 %; HO contradiction <= 4.8 %).

**Finding 2: a no-information bias.** Every family without timing information has a negative median D in IS (about -0.0008; shuffle -0.0012). The sign family's median is zero. Markets drift (the z mean is not zero), forecasts are persistent and often lean one way, and that part of the response is sign-like. Dividing by |S| then makes the top bin's per-unit response smaller. The registered lines take both the raw families, which carry the bias, and the centred ones, so the rule must beat it. The run adds an arm with z demeaned by each market's trailing 260-week mean target (point in time). Planted D medians sit about 0.0007 below their theoretical values for the same reason.

**Naive single family (never the rule).** A week-block-bootstrap-only line falsely supports 18.3 % of the time on planted-linear worlds (60 worlds). This is in DCHK22's census range for bootstrap-only lines.

**Planted-linear worlds are called correctly (inconclusive) in 93.5 %** of cases, which meets the ideation's >= 90 % requirement.

**Planted saturating worlds and power** (300 common-shift worlds per setting; the 'with boot' column adds each world's own week-block bootstrap line on 30 of them):

| planted response g(S) (weekly z) | theoretical D | IS supports | with boot | x DCHK22 0.5 | HO D < lo_HO |
|---|---|---|---|---|---|
| 0.04 x tanh(S / 10) x 10 (mild saturation at V11's typical size) | -0.0012 | 0.12 | 0.07 | 0.03-0.06 | 0.04 |
| same, x 2 | -0.0025 | 0.21 | 0.13 | 0.07-0.11 | 0.05 |
| same, x 4 | -0.0049 | 0.65 | 0.53 | 0.27-0.33 | 0.06 |
| 0.004 x clip(S, -10, 10) (flat above 10) | -0.0017 | 0.18 | 0.07 | 0.03-0.09 | 0.04 |
| same, x 2 | -0.0034 | 0.44 | 0.43 | 0.22 | 0.05 |
| same, x 4 | -0.0069 | 0.82 | 0.80 | 0.40-0.41 | 0.05 |
| 0.04 x sign(S) (sign only, no magnitude information) | -0.0030 | 0.37 | 0.23 | 0.12-0.19 | 0.06 |
| same, x 2 | -0.0061 | 0.72 | 0.77 | 0.36-0.38 | 0.06 |
| same, x 4 | -0.0122 | 0.83 | **0.90** | 0.42-0.45 | 0.14 |

The planted sizes are fixed from a literature-scale per-market trend edge (weekly z of 0.04 at |SIGNAL| 10, about 0.3 annual Sharpe per market), not from this panel's outcomes. **The >= 90 % requirement for planted saturating worlds is met only by the strongest sign-only world.** At V11's plausible size a mild saturation is found 3-6 % of the time after the haircut, and a sign-only response 12-19 %. This is a power limit, not a calibration defect: the rule is calibrated on five families and cannot gain power without raising false rates. The realistic power of MEC-V11-RESPCURVE is therefore **0.03-0.19 after DCHK22's haircut**, not the ideation's 0.35, and HO power is 0.04-0.06. Both later reads go to the ledger: MEC-V11-RESPCURVE-L and OSA-V11-RESPML-L read calendar-2027 target weeks from the trendsr.forward cache on or after 2028-01-15.

## 4. OSA-V11-RESPML: whole-pipeline nulls

The whole pipeline, family choice included, was re-run on 16 shifted-signal worlds and 16 planted-linear worlds. In the shifted-signal worlds the forecast, speed parts, cross-sectional part and vol percentile are shifted jointly per market. The planted-linear worlds are common-shift worlds plus 0.004 x S'. One pipeline takes 73 s (18 origins, each fitting isotonic, LightGBM and the 5-seed MLP on the inner split, then the chosen family and the linear baseline). dMSE = MSE(best) - MSE(linear):

| cell | shifted-signal q05 / q50 / q95 | planted-linear q05 / q50 / q95 | registered lo / hi |
|---|---|---|---|
| IS | +0.00014 / +0.00075 / +0.00171 | -0.00057 / +0.00099 / +0.00241 | **-0.00057 / +0.00241** |
| P1 | +0.00140 / +0.00205 / +0.00383 | -0.00001 / +0.00276 / +0.00589 | -0.00001 / +0.00589 |
| P2 | -0.00103 / -0.00045 / +0.00082 | -0.00173 / -0.00078 / +0.00088 | -0.00173 / +0.00088 |
| P3 | -0.00209 / -0.00145 / -0.00071 | -0.00280 / -0.00126 / +0.00183 | -0.00280 / +0.00183 |
| HO | +0.00455 / +0.00707 / +0.01032 | -0.00379 / +0.00700 / +0.01339 | -0.00379 / +0.01339 |

With no information to find, the flexible pipeline overfits: its median dMSE is positive in IS, P1 and HO and negative in P2 and P3, because the linear slope fitted on earlier years is wrong there too. Isotonic is chosen at 75-77 % of origins, LightGBM at 9-11 % and the MLP at 1-6 %. The MLP's lbfgs solver sometimes stops at its fixed 200 iterations; the same budget applies in every world and in the run.

**Fix 3 (before registration): the ML lines need the planted-linear family.** A rule on the shifted-signal family's lines alone falsely supports 12.5 % of planted-linear worlds and falsely contradicts 25 % (held out; 16 worlds). The shifted-signal family destroys the forecasts' cross-market alignment, so it understates dMSE's spread, as in Fix 1. The registered lines are the widest over both families. On the registered lines the false support is 0 % on shifted-signal worlds and 6.3 % on planted-linear worlds (in sample to the lines). The rule also requires dMSE < 0. **Sixteen worlds per family are few**: each q05 / q95 sits near a family's extreme, so the lines are coarse. This is disclosed as a limit of the compute budget (one pipeline takes 73 s on one thread).

**Power (OSA-V11-RESPML).** As an outcome-free reference, take the true planted response and compare it with its best linear fit b x S on the IS forecasts. That is the gain of an oracle flexible model with no estimation error. It is dMSE -0.00004 (mild tanh saturation), -0.00007 (flat above 10) and -0.00043 (sign only) at the realistic size, and -0.0017 / -0.0069 for sign-only at two / four times the size. Every realistic oracle gain lies inside the registered IS lo (-0.00057), so the realistic power of OSA-V11-RESPML is **near zero (below 0.05 after the haircut)**, below the ideation's 0.15. Only a response with no magnitude information at twice V11's plausible edge would be visible. HO power is lower still, so OSA-V11-RESPML-L reads calendar 2027.

## 5. Dry run, what was seen, and what was not

Before the commit, run.py's code paths (curve and respml, every arm and check) were executed once on a common-shift world (no real pairing) to catch crashes: all keys present, all statistics finite. Only shapes and finiteness were printed; that world's ml_pred.parquet is overwritten by the run.

Seen before registration: the RB-1 numbers above, all of them already printed by V11U, V11HRP and V11VT; the counts and feature diagnostics in section 2; the null families' distributions, which contain no real pairing (the sign family flips the real signed targets in random blocks, so its median is zero by construction and its spread reveals no D); and the ML null pipelines' dMSE distributions and family choices. Not computed: any r_b or D of the real pairing, any shape fit, any ML score of the real panel, any per-class or 4-week response.
