"""VOLTF write-up: fills the narrative template with the tables of voltf_report and the numbers of eval.json / explore.json
and writes research/reports/voltf_2026-12-13.md (regenerable).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_report > data/research/voltf/tables.md
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_writeup
"""

from __future__ import annotations

import json

from ai_trader.research import voltf_data as V

REPORT = V.ROOT / "research" / "reports" / "voltf_2026-12-13.md"

TEMPLATE = r"""# VOLTF: forecast "vol keeps rising" and use it as a gate for trend rules, 2026-12-13

Agent VOLTF. This is research only: no orders, no venue calls, nothing in data/live, and no live or paper runner was touched.

**Registration.** H-VOLTF-1..23 were registered before any statistic was computed (research/hypotheses_pending/VOLTF.yaml, appended to the registry; diary "VOLTF design frozen before results", 2026-12-13 ~22:30 UTC). Implementation choices were fixed before results (diary "VOLTF implementation choices fixed before any result"). The forward-only ids H-VOLTF-F1/F2 were registered after the results (VOLTF_F.yaml).

**Code and data.**
- Python modules: `src/ai_trader/research/voltf_data.py`, `voltf_vol.py` (stage 1), `voltf_rules.py` (stage-2 runner), `voltf_eval.py`, `voltf_verdicts.py`, `voltf_explore.py` (post-hoc controls), `voltf_report.py` / `voltf_writeup.py`, `voltf_notebooks.py`.
- Rust crate `crates/at-voltf` (binary `atx-voltf`): the 9 MA families, the 105-rule zoo, the stop-aware walker, the breakout bracket and the aggregation.
- Tests: `tests/test_voltf.py` (7 pass). They include trade-for-trade parity of the Rust walker with `trend_spec.walk`, and of R with `stress.r_net`. The crate's own tests pass (5) and `cargo clippy -p at-voltf --all-targets` is clean.
- Data: `data/research/voltf/` (`eval.json`, `explore.json`, stage1/, gate/, rust/, tables.md).
- Notebooks: `research/notebooks/voltf/01..06`, all executed with no errors.
- Results: 67 rows in research/hypotheses_results.jsonl.

**Why Rust.** The registered grid is 105 rules x 5 gate modes x 23 symbols x 4 bar sizes. At 5 m that is about 5 x 10^5 bars x 525 walks per symbol, plus the 5 m stop path. The kernel walks BTC's whole 5 m grid (14.8 M trades) in 14 s, and the four L grids in about 25 minutes in total, mostly Python input preparation.

## Bottom line

1. **"Vol keeps rising" is predictable, almost entirely from persistence and the intraday clock.**
   - Define UP = RV(t, t+h] > RV(t-h, t]. A HAR(+diurnal)-implied probability cuts log loss from 0.693 (base rate) to 0.571 at 30 m and 0.604 at 24 h, in both segments (H-VOLTF-6 supports, t -80 to -3).
   - Adding vol-of-vol, leverage, jump, Garman-Klass, BTC, DVOL-VRP, funding and OI inputs in a calibrated logistic gains 0.5-0.8% more log loss at 30 m (t -8.6 in-sample, -2.9 holdout). It gains nothing at 1 h in the holdout and is worse at 24 h. H-VOLTF-5 pooled: inconclusive.
   - So beyond trivial persistence the answer is: **a sliver, at 30 m only**.
2. **The vol-up gate adds nothing to trend following.** Across 105 MA/Donchian/TSMOM rules at 5m/15m/1h/4h, trades entered while P(vol up) > 0.5 do no better than the rest:
   - At 5 m and 15 m they do *worse*: -0.032 R (t -13.6) and -0.018 R (t -4.7) in-sample, same sign in the holdout. The likely mechanism: those bars are quiet (sigma_bar about 25% lower), so the fixed 10.8 bp cost is a larger share of R (0.23 vs 0.18 R per trade on BTC 5 m).
   - At 1 h and 4 h the difference is zero, e.g. G50 vs A50 at 4 h: -0.0004 R (t -0.03).
   - H-VOLTF-9 contradicts.
3. **Spec A and spec B are not helped.**
   - Gated entries change mean net R per trade by -0.028 R (spec A, t -0.5) and -0.070 R (spec B, t -1.1) in-sample, and -0.065 / -0.027 in the holdout.
   - The literal "trade only while vol is forecast to rise" holding gate cuts spec A's daily Sharpe by 2.0 (annualised, t -3.0). It churns.
   - H-VOLTF-12/13: inconclusive. H-VOLTF-14: contradicts.
   - There is no case for a gate flag on the sleeves.
4. **"Buying vol" without options loses.** The long-gamma breakout bracket (OCO stop entries at +-k sigma_h, stop at the decision close) loses at every k and h. Pooled: -0.50 R in-sample, -0.55 R holdout. Gating makes it worse at short horizons (H-VOLTF-15 contradicts).
5. **Rising-vol forecasts predict *falling* implied vol.** Controlling for the VRP, a high P(vol up over 24 h) predicts a drop in log DVOL over the next 24 h:
   - BTC t -2.8 in-sample and -2.1 holdout; ETH t -4.0 and -2.7.
   - This is the opposite of the registered sign (H-VOLTF-16 contradicts). It is registered forward-only as H-VOLTF-F1.
6. **"Keep changing the rules and see how they perform" does not beat holding the equal-weight grid.**
   - Several registered validation tests "support" only mechanically (details below).
   - On the 4 h configs, the only bar where trend is roughly break-even net of costs, the picture is: PBO 0.44; deflated Sharpe 0.16 (N = 210); SPA of gated minus ungated p = 0.34; anchored walk-forward OOS Sharpe -0.20 against +0.89 for the equal-weight grid.
   - The robustness meta-filter *lowers* the Sharpe: in-sample 1.18 vs 1.54, random-filter p 0.94; holdout -0.30 vs +1.22.
7. **Costs dominate short bars.** The rule grid loses -0.146 R per trade at 5 m and -0.088 at 15 m (H-VOLTF-8 supports, both segments). It loses -0.034 at 1 h and is flat at 4 h (+0.018 R in-sample, 95% CI [-0.01, +0.05]; +0.030 holdout; H-VOLTF-7 inconclusive).

**Nothing is promoted and no engine change is proposed.** No parameters were written to data/models/voltf/.

The regime context is not applicable: this is a 2022-2026 historical study, not a market read.

## Prior evidence found (built on, not duplicated)

| id(s) | what it tested | result |
|---|---|---|
| H-VM1..5 (2026-11-10) | daily vol model tournament | per-asset log-HAR / HAR-Q best for crypto at 1 d; GK range inputs worse (H-VM3 contradicts both segments); 131 holdout days cannot separate models |
| H-VCL1 | multi-scale HAR vs robust EWMA (1 d) | HAR better by 0.079 QLIKE (t -7.4) in-sample and 0.087 (t -2.5) holdout |
| H-VB1 / H-VB2 | variance-managed exposure; daily vol surprises continue | no alpha (inconclusive); surprises do not continue (contradicts pooled) |
| H-VCL5, H-RL2 | compression under-predicts expansion; high-vol states | contradicts; high-vol states revert below forecast (supports both) |
| H-X3 | trailing RV predicts trend returns | contradicts both segments |
| H-VBOS1..5 (2026-11-13) | vol break-of-structure as a trend filter | contradicts (filtered strategy DSR 0.22, PBO 0.84) |
| H-WS16-1..17 (2026-11-27) | the trend signal and trade (spec A = zoo_ew, spec B = tsmom_30d) | zoo_ew +0.317 R/trade [-0.004, +0.701], fragile; IC ~0.03; no regime filter helps; SPA p 0.60; PBO 0.42 |
| H-TR1/2 | equal-weight zoo; walk-forward selection | EW positive in-sample only; WF selection loses to EW (contradicts both segments) |
| H-NN8, H-RFSV2 | ML next-hour vol; rough-vol kernel | ML beats robust sigma x hour-of-week (supports); RFSV ~ log-HAR (inconclusive) |

What VOLTF adds:
- the intraday horizons (30 m to 24 h) on 5 m RV, with the UP event and probability forecasts;
- a vol-up forecast tested as an entry gate and as a holding gate for nine MA families, Donchian and TSMOM at four bar sizes, and for spec A/B;
- the long-gamma breakout proxy and the DVOL diagnostic;
- CPCV, PBO, DSR, SPA and a meta-filter on a 3,202-config trial set.

The VOLTF spec A replica reproduces WS16: ungated spec A earns +0.343 R per trade (1,454 trades, 2023-01..2026-06), against WS16's +0.317.

## Data and design (frozen; see the registration for every detail)

- **Universes.** L is the 23 trend perps:
  - 5 m bars run 2022-01-01 .. 2026-11-15 from the kline cache, then to 2026-12-13 from 5 m bars aggregated from the lake's flow_3s (4,704 bars per symbol: collector gaps, and 11-22 is missing).
  - 1 h and 4 h frames come from Lake/market_frame.
  - T is 15 TradFi perps on 1 h lake bars (SPYUSDT excluded).
- **Horizons and segments.** Each rule bar is paired with a gate horizon: 5m with 30m, 15m with 1h, 1h with 4h, 4h with 24h. Segments split at 2026-07-01.
- **When the gate exists.**
  - The gate starts when P2's first quarterly fit exists: 2022-10-01 for h <= 4h, and 2023-01-01 for 24 h (so 4h bars and spec A/B start in 2023).
  - Because of the flow_3s gaps, the 24 h windows fail the 80% coverage rule after about 2026-11-16. The 4h-bar and spec A/B holdout therefore effectively ends on 2026-11-16 (139 days).
- **Stage 1.**
  - M0 EWMA; M1 log-HAR; M2 adds diurnal and weekend terms; M3 is HAR-RS-J-L; M4 adds GK (all per asset, monthly expanding refits, 180-day warm-up).
  - M5/M6 GARCH(1,1)-t and GJR-GARCH-t (D8, refit yearly).
  - P0 base rate; P1 HAR-implied with a Student-t; P2 pooled logistic with isotonic calibration (quarterly refits).
- **Stage 2.** The walker is spec A's trade layer: entry at the close, pegged maker 2.0 + 1.3 bp, rule exits taker 5.5 + 2.0 bp, gap-aware stop at 3.93 sigma_bar, funding charged, no re-entry after a stop until the signal resets. Spec A/B use their own WS16 settings (theta 0.30, 4.0 sigma, 1 h path, price fills).
- **Gate modes.**
  - U: ungated.
  - G50 / A50: enter only if p > 0.5 / p <= 0.5.
  - Gmed / Amed: the same at the in-sample median (0.427-0.471 by horizon).
  - H50: holding gate, spec A/B only.
- **Embargo** E = 23 days: p99 holding time of 4h trades 21.3 days, plus 1 day, rounded up.

## Stage 1: vol forecasts (pooled L; QLIKE, DM with Newey-West; t < 0 means the first model is better)

{STAGE1}

- **M2 vs EWMA and GARCH.** Log-HAR with diurnal terms beats EWMA everywhere (H-VOLTF-1 supports). It beats GARCH/GJR-t on D8 everywhere (H-VOLTF-3 supports).
- **Mincer-Zarnowitz.** M2's slope is 0.99 at 30 m and 0.97 at 24 h: the forecasts are efficient.
- **M3.** M3 is worse at 30 m/1 h and adds nothing at 4 h/24 h (H-VOLTF-2 contradicts). The 30 m in-sample QLIKE of 1.69 is a feature bug, not a property of semivariances: log(RS + 1e-14) = -32 when a window has no up (or no down) 5 m move (about 1.2% of 30 m windows), and the resulting extreme forecasts blow up QLIKE. Diary "mistake" entry.
- **M4 (GK).** M4 vs M3 is "better" at 30 m/1 h only because it partly repairs that (H-VOLTF-4 inconclusive).

### P(vol keeps rising): log loss, Brier, calibration

{PROB}

**Is "vol keeps rising" predictable beyond trivial persistence?**
- P1, which knows only the HAR level, the diurnal shape and the last-h RV, already captures 13-18% of the log loss.
- P2's extra information is real but tiny at 30 m, and absent or harmful at 24 h (fewer rows, so overfitting).
- Calibration is good at short horizons (ECE <= 0.016). At 24 h it is weaker (ECE 0.04).

## Stage 2 and the gate: rule grid, L pooled (mean net R per closed trade; CI from a day bootstrap with block E)

{GRID}

How to read the table:
- "R(p>.5)-R(p<=.5)" splits the trades of the *ungated* walk by the gate state at entry (H-VOLTF-9, the primary gate test).
- "EW SR U -> G50" is the annualised Sharpe of the equal-weight-of-105-rules daily R stream.
- vsr = vol-standardised net log return per trade, in sigma_bar units.

**By MA family** (mean R in U / the conditional gate difference, with t in parentheses):

{BRK_FAMILY}

- **By MA family.** No family shows a gate benefit that holds in the holdout.
- **By form, lookback and group.** By form, lookback (10/30/100) and group (D8 vs alts), the pattern is the same: the conditional difference is negative at 5 m/15 m and about zero at 1 h/4 h.
- **One exploratory exception.** At 4 h, lookback 100, the in-sample difference is +0.08 R (t 2.1) but the holdout is -0.06. It is one of many breakdown cells and does not carry over.
- **Tables.** The full tables are in notebooks 03/04 and data/research/voltf/tables.md.

**TradFi perps (T, 1 h bars only; holdout-dominated, never decides):**

{GRID_T}

- **T 4 h bars.** T's 24 h P2 never reached 2,000 training rows, so T has no gate on 4 h bars.
- **T 1 h.** At 1 h, T loses about -0.08 R per trade, and the gate difference is -0.059 (t -2.9) on 181 in-sample days (mostly PAXG/XAUT) and +0.002 in the holdout.
- **Verdict.** H-VOLTF-11 is inconclusive by construction.

## Spec A (trend_zoo_ew) and spec B (tsmom_30d) gated by P(vol up over 24 h)

{SPEC}

- **Method.** These are separate walks per mode, compared with a paired stationary day bootstrap (block 32 days = the p90 holding time) and Hansen SPA over the 5 variants.
- **Spec A.** Entering only on vol-up days *lowers* spec A's per-trade R slightly. The opposite gate (A50) is slightly higher. None of it is significant.
- **Conditional split.** Within spec A's own trades, those entered on p > 0.5 earn +0.24 R more (t 1.0) in-sample and +0.20 R more (t 0.5) in the holdout. This is not significant, and it disappears in the gated walk: once entries are restricted, the trades simply come later in the same trends.
- **Holding gate.** The holding gate (exit when p <= 0.5) roughly triples the number of trades and cuts the daily Sharpe by 2.0 (in-sample t -3.0, spec B t -4.0).

## "Buying vol" without options: the long-gamma breakout bracket BRK(k, h)

{BRK}

- **Losses.** Every configuration loses net of taker costs. The bracket's cost is a fixed taker round trip (15 bp), while its risk (k sigma_h) is small at short h.
- **Losses shrink with h.** At 24 h, k = 1 is close to zero (-0.04 R in-sample, -0.01 holdout).
- **The gate.** At short horizons the gate makes it worse. At 4 h/24 h it is slightly better in some cells, but those cells are not significant and are still negative or about zero.
- **Pooled verdict.** G50 - U = -0.010 R in-sample (H-VOLTF-15 contradicts).

## DVOL diagnostic (research only)

| asset | segment | slope of dlog DVOL(24 h) on P(vol up) | t (NW) | VRP slope (t) | n |
|---|---|---|---|---|---|
{DVOL}

The sign is the opposite of the registered one, in both segments and for both assets. Rising-vol forecasts come after quiet days relative to the HAR level, and implied vol keeps drifting down after quiet days even while realised vol is expected to rebound. This is a lead, not a trade: no options are authorised. It is registered forward as H-VOLTF-F1.

## Validation: CPCV, PBO, DSR, SPA, walk-forward and the robustness meta-filter

| test | registered universe S (840 configs: 420 L rule-bars x U/G50) | 4 h only, exploratory (210 configs) |
|---|---|---|
| CPCV (N 10, k 2, 9 paths) median path SR (ann) | {CPCV_S} | {CPCV_4} |
| purged 10-fold OOS SR (ann), NW t | {KF_S} | {KF_4} |
| PBO (CSCV, 16 blocks) | {PBO_S} | {PBO_4} |
| in-sample best config, SR (ann) | {BEST_S} | {BEST_4} |
| deflated Sharpe (N = 840 or 210 / N = 3,202) | {DSR_S} | {DSR_4} |
| best config's holdout SR (ann), one-sided p | {HO_S} | {HO_4} |
| SPA / Reality Check p for G50 - U (K 420 or 105) | {SPA_S} | {SPA_4} |
| anchored WF (2023, 2024, 2025, 2026H1) OOS SR vs EW | {WF_S} | {WF_4} |
| meta-filter IS: filtered vs all SR, random-filter p, trade share | {MF_IS_S} | {MF_IS_4} |
| meta-filter HO: filtered vs all SR, random-filter p | {MF_HO_S} | {MF_HO_4} |
| parameter stability: modal-lookback share (chance), mean consecutive-year Spearman | {STAB} | (not run) |

**Read the left column with care.** Six registered verdicts "support" only mechanically. The registered rules were applied as written, and each carries a note in the results file and a diary "mistake" entry.

- **H-VOLTF-10 and H-VOLTF-20 (gated vs ungated daily-stream Sharpe; SPA).** These compare daily *sums* of R. Where the ungated stream loses (5 m - 1 h, costs), any gate that trades less wins.
  - The control proves it: the *anti* gate A50 beats U by more than G50 does (5 m in-sample +5.8 vs +1.6 annualised Sharpe).
  - G50 - A50 is negative: 5 m t -7.1, 15 m t -5.0.
- **H-VOLTF-17, 18, 21, 22 (CPCV, PBO, meta-filter, stability).** S mixes cost-dominated 5 m - 1 h configs (Sharpe -31 to -1) with 4 h configs (about +0.8).
  - Every CPCV pick is a 4 h config, and PBO = 0.
  - Lookback 100 "wins" every cell because it trades least. The year-to-year rank stability (Spearman 0.92) is the stability of the cost ranking.
  - The in-sample meta-filter keeps 0.6% of the trades.
  - The DSR's cross-config Sharpe variance explodes, so DSR = 0.
- **The informative column is the right one.** On 4 h the selection procedure does not generalise:
  - PBO is 0.44.
  - The best config's DSR is 0.16.
  - Anchored walk-forward re-selection earns -0.20 against +0.89 for simply holding all 4 h rules.
  - The meta-filter "trade a rule only if it has been robust over the last 12 months" lowers the Sharpe in both segments. In-sample the random-filter p is 0.94, so it does worse than picking at random.
  - CPCV's positive paths reflect the equal-weight 4 h grid being mildly positive, not selection skill.

## Registered verdicts

{VERDICTS}

Each id has three rows in research/hypotheses_results.jsonl (llm_in_sample, clean_holdout, pooled), with metrics and caveat notes. H-VOLTF-18 and H-VOLTF-22 are single-segment statistics and have two rows each.

**Trial count.** 3,202 trading configs:
- L grid: 420 x 5 modes.
- T grid: 210 x 5.
- Spec A/B: 2 x 6.
- BRK: 8 x 5.
- Plus 7 point and 3 probability models x 4 horizons in stage 1.
- The exploratory controls (`voltf_explore.py`) re-use these configs; they are labelled post hoc and decide nothing.

## Forward-only registrations

- **H-VOLTF-F1:** P(vol up over 24 h) predicts a *fall* in log DVOL over the next 24 h (BTC, ETH; controlling for VRP). Scored from 2026-12-15 after at least 90 days; Stouffer z < -1.645.
- **H-VOLTF-F2:** P2 beats P1 on log loss at 30 m. Scored from 2026-12-15 after at least 60 days.

No gated trend config is registered forward. The in-sample best (4h ZLEMA_PMA_100 G50, SR 1.51 annualised) fails deflation (DSR 0.16). It sits in a family with PBO 0.44, and its gate does not beat the anti gate. Registering it would be registering noise.

## The engine change that would have been needed (not wired; nothing survived)

Had a gate survived, the sleeve change would have been:
- a boolean `vol_gate` on the trend sleeve spec, with theta and the horizon;
- P2 model parameters (scaler, logistic coefficients, isotonic knots per quarter) as JSON in `data/models/voltf/p2_<h>.json`;
- a Rust filter in at-filters computing the M2 HAR forecast and the P2 features per bar, applied as an entry mask in agent.trend_sleeves before candidates are built.

None of this is warranted.

## Honest unknowns

- **Cost mechanism untested.** The short-bar "anti-gate" effect is attributed to costs being a larger share of R on quiet bars (sigma 25% lower when p > 0.5). That decomposition was not tested trade by trade: R is aggregated in Rust, and gross R is not stored.
- **Late holdout coverage.** After 2026-11-15 the 5 m data come from flow_3s with about 40% missing bars. Because of the 80% coverage rule, the 24 h gate (4 h bars, spec A/B) effectively stops on 2026-11-16, and the late holdout is thin at every horizon.
- **M3 flaw.** M3's log-of-zero flaw means the semivariance/jump/leverage idea itself was not tested cleanly. A floored version (e.g. RS >= 1% of RV) would need a new id.
- **Theta and horizon.** The gate threshold was 0.5 or the in-sample median. Other thresholds were not tried (by design). The rule-bar-to-horizon pairing was fixed, and a 4 h bar gated on a 4 h horizon was not tested.
- **TradFi.** T is too short: the gate starts in 2026-01, the in-sample period is mostly gold tokens, and 4 h bars have no gate at all.
- **DVOL.** The DVOL finding is about the same-day dynamics of implied vs realised vol. Without options trading authorised, it is not actionable here.
- **Survivorship.** The research universe is today's survivors (docs/DATA_SOURCES.md).
"""


def fill() -> str:
    ev = json.loads((V.OUT / "eval.json").read_text(encoding="utf-8"))
    ex = json.loads((V.OUT / "explore.json").read_text(encoding="utf-8"))
    tab = (V.OUT / "tables.md").read_text(encoding="utf-8")

    def block(k: str) -> str:
        s = tab.split(f"<!-- {k} -->\n", 1)[1]
        return s.split("\n\n<!--", 1)[0].strip()

    rep = {k: block(k) for k in ("STAGE1", "PROB", "GRID", "SPEC", "BRK", "GRID_T", "VERDICTS")}
    rep["BRK_FAMILY"] = block("BREAKDOWN family")
    rep["DVOL"] = "\n".join(f"| {a} | {sg} | {d['b_p']:+.4f} | {d['t_p']:+.1f} | {d['b_vrp']:+.4f} ({d['t_vrp']:+.1f}) | {d['n']} |"
                            for a, v in ev["dvol"].items() for sg, d in v.items())
    va, s4 = ev["validation"], ex["s4"]
    cp, b, sp, wf = va["cpcv"], va["best"], va["spa"], va["wf"]
    rep.update({
        "CPCV_S": f"{cp['median']:+.2f} ({cp['n_pos']}/9 > 0)", "CPCV_4": f"{s4['cpcv']['median']:+.2f} ({s4['cpcv']['n_pos']}/9 > 0)",
        "KF_S": f"{va['kfold']['oos_sr_ann']:+.2f} (t {va['kfold']['t_nw']:+.1f})", "KF_4": f"{s4['kfold']['oos_sr_ann']:+.2f} (t {s4['kfold']['t_nw']:+.1f})",
        "PBO_S": f"{va['pbo']['pbo']:.2f}", "PBO_4": f"{s4['pbo']['pbo']:.2f}",
        "BEST_S": f"{b['name']} {b['sr_ann']:+.2f}", "BEST_4": f"{s4['best']} {s4['best_sr_ann']:+.2f}",
        "DSR_S": f"{b['dsr_840']['dsr']:.3f} / {b['dsr_3202']['dsr']:.3f} (SR0 {b['dsr_840']['sr0_ann']:.1f} ann)",
        "DSR_4": f"{s4['dsr_210']['dsr']:.3f} / {s4['dsr_3202']['dsr']:.3f} (SR0 {s4['dsr_210']['sr0_ann']:.2f} ann)",
        "HO_S": f"{b['holdout_sr_ann']:+.2f}, p {b['holdout_p_gt0']:.2f}", "HO_4": f"{s4['holdout_sr_ann']:+.2f}, p {s4['holdout_p_gt0']:.2f}",
        "SPA_S": f"SPA {sp['p_spa']:.3f} / RC {sp['p_rc']:.3f} (best {sp['best_name']}; mechanical)",
        "SPA_4": f"SPA {s4['spa_G50_minus_U']['p_spa']:.2f} / RC {s4['spa_G50_minus_U']['p_rc']:.2f} (best {s4['spa_G50_minus_U']['best_name']})",
        "WF_S": f"{wf['oos_sr_ann']:+.2f} (t {wf['t']:+.1f}) vs EW {wf['vs_ew']['sr_b_ann']:+.1f}",
        "WF_4": f"{s4['wf']['oos_sr_ann']:+.2f} (t {s4['wf']['t']:+.1f}) vs EW {s4['wf']['vs_ew']['sr_b_ann']:+.2f}",
    })
    for key, mf in (("S", va["meta_filter"]), ("4", s4["meta_filter"])):
        i, h = mf["llm_in_sample"], mf["clean_holdout"]
        rep[f"MF_IS_{key}"] = f"{i['sr_filtered_ann']:+.2f} vs {i['sr_all_ann']:+.2f}, p {i['p_random']:.2f}, {i['trade_share'] * 100:.1f}%"
        rep[f"MF_HO_{key}"] = f"{h['sr_filtered_ann']:+.2f} vs {h['sr_all_ann']:+.2f}, p {h['p_random']:.2f}"
    st = va["stability"]
    rep["STAB"] = f"{st['modal_share']:.2f} ({st['modal_chance_mean']:.2f}), {st['spearman_mean']:.2f} (mechanical: lookback 100 = least trading)"
    for k in ("BEST_S", "BEST_4", "SPA_S", "SPA_4"):
        rep[k] = rep[k].replace("|", " ")
    t = TEMPLATE
    for k, v in rep.items():
        t = t.replace("{" + k + "}", v)
    return t


def main() -> int:
    t = fill()
    left = [ln for ln in t.splitlines() if "{" in ln and "}" in ln and ln.strip().startswith(("{", "|")) and "{" + ln.split("{")[1].split("}")[0] + "}" in TEMPLATE]
    if left:
        raise SystemExit(f"unfilled placeholders: {left[:3]}")
    REPORT.write_text(t, encoding="utf-8")
    print(REPORT, len(t))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
