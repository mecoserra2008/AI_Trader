# FUTHZ premise (D-FUTHZ-P, D-V11-SPEEDS): the horizon structure of trend on V11's 46 futures

IDEATION-25 2027-01-02d (research/ideation/2027-01-02d_candidates.md, commit d9ee6dd), programme 3: section 6 items 3 (MEC-FUT-TSMTERM), 10 (OVL-V11-SPEEDTILT) and 12 (DIR-FUT-WKREV), section 7 rows 4-5 and the section 1 PS-1(d) / RB-1 rows. This premise was run and committed before registration and before any outcome of the three ids. Not computed: the pooled lag coefficients of the real panel in any IS, HO or period cell, any expanding-window coefficient, the real reversal book's mean or Sharpe, and the real speed tilt. Code is in src/ai_trader/research/futhz/ (common, premise, run, later; run and later are frozen at this commit). Outputs are in data/research/futhz/ (premise*.json, nulls.npz, wkrev_nulls.npz, tilt_placebo.npz; 0.4 MB). Every step ran under the governor (light slot, `--mb 800`, 1 thread). The assemble step passes 17 of 17 checks.

## 1. Reproductions (RB-1)

| quantity | stored | reproduced | check |
|---|---|---|---|
| V11U OFFICIAL net Sharpe, 2005-01-04 .. 2026-06-30 | 0.566 | 0.5663 | pass |
| official stream sha256[:16] (as V11HRP registered) | 1392e4c88ee00ff1 | 1392e4c88ee00ff1 | pass |
| V11 net Sharpe, 2010-26H1 | 0.379 | 0.3789 | pass |
| V11 realised vol, 2010-26H1 | 12.6 % | 12.55 % | pass |
| V11HRP's stored V11 stream vs the engine | - | max abs diff 0.0 | pass |
| H-COMPA-22 DYNT (dynamic) stream, IS 1988-05-31 .. 2026-06-30 | 0.4723 | 0.4723 (stored parquet diff 0.0) | pass |
| H-COMPA-22 'static' 12-month stream, same span | 0.3961 | 0.3961 (stored parquet diff 0.0) | pass |
| tilt code with equal speed weights vs V11's TS forecast | - | max abs diff 4e-14 | pass |
| tilt code with equal speed weights vs V11's net stream | - | max abs diff 0.0 | pass |

**Label fix (disclosed).** The ideation's RB-1 row calls 'Sharpe 0.47 since 1988' H-COMPA-22's *static* 12-month stream. In fact the 0.472 belongs to H-COMPA-22's DYNT stream, the dynamic blend. The static 12-month stream is 0.396 (H-COMPA-23 compares the two). The premise reproduces both exactly from compa.strategies.dynt_run.

## 2. The weekly panel (D-FUTHZ-P)

The panel is built from the engine's arrays (v11hrp.common.setup, the official 46). Weekly log returns are sums of log(1 + the engine's roll-gap-cleaned daily return) over each market's own bars in a W-FRI week, with at least 3 bars required. Each week's return is divided by the engine's blended daily vol in return units (vol_abs / |close|) at the previous week's last session, times sqrt(5). This gives z. Regressors are sign(sum of z over the last L weeks), with 80 % coverage required. A row belongs to a cell by its target week's last session.

- Weeks: 1,408 (2000-01-07 .. 2026-12-22), 46 markets, 56,250 finite z. One |z| > 10 was clipped. The IS distribution of z has sd 1.006, so the vol model is calibrated.
- Target weeks per cell: IS 860, P1 469, P2 209, P3 182, HO 26, 2005-09 261. The ideation counted 861 IS weeks. Because a row is assigned by its target week, the last IS week's target falls in HO.
- Market-weeks with a target in IS: 37,924 (Ags 8,598, Bond 4,246, Crypto 619, Equity 8,124, FX 7,740, Metals 4,297, OilGas 4,300). P1 has 20,116 and P2 9,445. The median number of live markets is 43. Lag coverage in IS: L = 1: 37,894; L = 52: 37,696.
- Family: H-COMPA-22's label COMPA maps to EXTERNAL, not TREND (ledger.family_of on origin's trials.yaml). Under the ideation's own condition, all three FUTHZ ids therefore take V11U's label, which maps to TREND (n_trials 2,049; PROGRAM 14,147 at the premise).

## 3. D-V11-SPEEDS: what V11's forecast holds

V11's pre-cap forecast is 0.5 x TS + 0.5 x XS. TS is the normalised mean of three raw EWMAC price differences: (16, 64), (32, 128) and (64, 256). XS is the normalised cross-sectional z of the 256-day return. The table shows each component's share of the forecast's variance over IS sessions, as cov(component, total) / var(total). It uses positions only, with no P&L.

| component | share (all 46) | Equity | Bond | FX | Ags | median turnover per year (|daily change| x 256 / mean |level|) |
|---|---|---|---|---|---|---|
| EWMAC 16/64 | 0.133 | 0.123 | 0.131 | 0.149 | 0.120 | 16.6 |
| EWMAC 32/128 | 0.186 | 0.169 | 0.197 | 0.205 | 0.175 | 8.7 |
| EWMAC 64/256 | 0.209 | 0.179 | 0.239 | 0.218 | 0.207 | 4.5 |
| XS 256-day | 0.472 | 0.529 | 0.433 | 0.428 | 0.498 | 27.3 |

The XS part carries almost half of the forecast. The fastest speed carries 13 %, because the raw price differences are averaged before normalisation, so the fast pair's smaller amplitude gives it less weight. A speed tilt therefore moves at most about half of the forecast, and the fastest speed is already small.

**Speed map (fixed before any coefficient).** The centroid of an EWMAC(f, s) price kernel is (f + s) / 2 - 1 sessions: 39, 79 and 159. A cumulative L-week window's centroid is 2.5 L sessions. By nearest log distance, lags 1, 4 and 13 map to 16/64, lag 26 maps to 32/128 and lag 52 maps to 64/256. Each January, each speed's weight is the sum of the positive coefficients mapped to it, normalised to 1. If every coefficient is <= 0, the weights fall back to V11's equal blend. The XS half is unchanged.

## 4. PS-1(d): null families, lines and false rates

### MEC-FUT-TSMTERM

Five families are used per lag and per cell. The widest q05 / q95 is the line, and families marked 'centred' are centred on their own median.

- (i) **Own-series shift**, 500 worlds: the whole regressor panel is circularly shifted by a common s >= 52 weeks against the real target. This destroys own autocorrelation and keeps the cross-section and vol path of both panels. Fixed here.
- (ii) **Week-block bootstrap**: a stationary bootstrap with a 13-week mean block resamples the whole cross-section of (target, regressor) pairs, centred on the real b. It runs at the run on the real data.
- (iii) **Planted 12-month world**, 300 worlds: y* = 0.025 x sign(52-week) plus the real target panel circularly shifted, with no short-horizon effect; centred. 0.025 is the ideation's stated slow scale, not an estimate. Fixed here.
- (iv) **Sign-flip placebo**, 500 worlds: the regressor is multiplied by random signs per 13-week block, common across markets. Fixed here.
- (v) **Market-block bootstrap**: markets are resampled with all their weeks, centred. It runs at the run.

Fixed-family lines (the widest of (i), (iii) and (iv); the run widens them further with (ii) and (v)):

| lag | IS | P1 | P2 | P3 | HO | 2005-09 |
|---|---|---|---|---|---|---|
| 1 | -0.016 / +0.015 | -0.021 / +0.024 | -0.040 / +0.042 | -0.038 / +0.035 | -0.092 / +0.099 | -0.034 / +0.034 |
| 4 | -0.020 / +0.018 | -0.023 / +0.023 | -0.044 / +0.042 | -0.037 / +0.037 | -0.105 / +0.102 | -0.040 / +0.040 |
| 13 | -0.023 / +0.017 | -0.025 / +0.026 | -0.039 / +0.045 | -0.031 / +0.036 | -0.205 / +0.205 | -0.050 / +0.046 |
| 26 | -0.023 / +0.019 | -0.032 / +0.025 | -0.043 / +0.045 | -0.036 / +0.038 | -0.176 / +0.191 | -0.042 / +0.045 |
| 52 | -0.023 / +0.020 | -0.029 / +0.027 | -0.054 / +0.051 | -0.041 / +0.052 | -0.206 / +0.227 | -0.051 / +0.050 |

**Registered rule (as the ideation states it, unchanged).** The claim **supports** iff, in each of P1, P2 and P3, b26 > hi, b52 > hi, b1 < lo and b4 < lo, **and** the Holm-adjusted per-lag p is <= 0.05 for all four lags. The per-lag p is the largest one-sided family tail in the claimed direction, taken as the maximum over periods. It **contradicts** iff b1 > hi and b4 > hi in at least two of the three periods.

**Held-out false rates.** Each held-out world was tested against the other fixed families plus its own week-block and market-block bootstraps (200 draws each).

| held-out worlds (150 each) | false support | false contradict | reversal called in all periods | in any period | per-condition false rate, registered lines (max of 12) | bootstrap-only (max) | iid OLS t > 1.645 (max) | market-clustered t (max) | Driscoll-Kraay t (max) |
|---|---|---|---|---|---|---|---|---|---|
| shift | 0.0 | 0.0 | 0.0 | 4.0 % | 6.0 % | 13.3 % | 32 % | 33 % | 12.7 % |
| sign-flip | 0.0 | 0.0 | 0.0 | 5.3 % | 9.3 % | 11.3 % | 27 % | 28 % | 10 % |
| planted 12-month, no short effect | 0.0 | 0.0 | **0.0** | 2.0 % | (slow power) | | | | |

Pooled OLS and market-clustered t-stats overstate badly (up to a third of null worlds 'pass' a single condition), and the week-block bootstrap alone fires up to 13 %. This confirms the lesson, so none of these is a rule. They are reported as diagnostics only. On the planted 12-month world the rule does not call reversal (0 / 150). Its slow condition on b52 alone passes in 39 / 18 / 31 % of worlds (P1 / P2 / P3). The planted medians show how the overlap of cumulative windows leaks the slow effect into shorter lags: b52 0.021, b26 0.011, b13 0.007, b4 0.004, b1 0.001. **No miscalibration was found.** The per-condition lines hold near 5 % and the joint rule's false rates are 0, so the rule is registered as specified.

**Power (IP-1).** Planted y* = a / 2 (x26 + x52) + c / 2 (x1 + x4) + the real target shifted; 100 worlds per cell of the grid.

| a (slow) / c (fast) | registered rule | x 0.5 (DCHK22) | best per-condition power (P1) | HO, all four conditions |
|---|---|---|---|---|
| 0.02 / -0.01 | 0.00 | 0.00 | 0.15 (b26) | 0.00 |
| 0.03 / -0.01 | 0.00 | 0.00 | 0.34 (b26) | 0.00 |
| 0.02 / -0.02 | 0.00 | 0.00 | 0.21 (b1) | 0.00 |
| 0.03 / -0.02 | 0.00 | 0.00 | 0.34 (b26) | 0.00 |

**The ideation's realistic power of 0.35 is not reproduced.** At its own effect scale, the twelve-condition joint claim plus Holm has essentially no power. The effective sample is a few hundred weeks per period, and the lines in P2 and P3 are +-0.04-0.05. The claim is registered as specified and its prior is left unchanged, with this disclosed. The pre-registered horizon aggregates (slow = (b26 + b52) / 2 and fast = (b1 + b4) / 2, each with shift and sign-flip lines aggregated draw by draw) are reported descriptively beside the verdict. HO power is 0, which triggers an IP-1 later read, MEC-FUT-TSMTERM-L. Its own power is also near 0, so it is informative only when pooled with the parent.

### DIR-FUT-WKREV

The sleeve holds -sign(4-week cumulative z) per market. Its notional per market is TAU / sqrt(n) / annual vol, scaled by a trailing 52-week realised-vol scalar (cap 4). The weekly book pays the engine's per-side cost fraction on notional changes, plus both legs in roll weeks.

- Families: 300 shifted-signal worlds (signal panel shifted by a common s >= 52 weeks) and 300 sign-flip worlds (13-week blocks). These are no-signal books net of costs, so they centre below zero (median Sharpe -0.22 and -0.17). The run adds the real book's centred week-block bootstrap.
- Fixed lines (shift; flip): IS -0.587 / +0.202; -0.515 / +0.209. P1 -0.70 / +0.34; -0.65 / +0.25. P2 -1.04 / +0.66; -1.06 / +0.89. P3 -1.21 / +0.52; -0.80 / +0.55. HO -2.49 / +2.20; -2.61 / +2.30.
- Cross-family held-out test (one family against the other family's lines): false support 4.3 % / 5.7 %, false contradict 10.7 % / 3.0 %. The registered widest-of-three rule is at or below these.
- Costs: 3.4 % of NAV a year at base (6.8 % at 2x) on a 20.5 % gross-vol book. That is a **Sharpe drag of 0.17 at base and 0.33 at 2x**. The sign changes in 19.5 % of market-weeks, and the median vol scalar is 0.56.
- Power: planted reversal c x sign x weekly vol on vol-rescaled, circularly shifted real returns. c = 0.01 / 0.02 / 0.03 sd per week gives 0.10 / 0.22 / 0.64. HO power is 0.12 / 0.18 / 0.21, which triggers the IP-1 read DIR-FUT-WKREV-L.

### OVL-V11-SPEEDTILT

- Placebo family: 40 full engine runs, each with random yearly speed weights (Dirichlet(1, 1, 1)) for 2010-2026. D = net Sharpe minus V11's. IS q05 / q95 -0.028 / +0.045 (median +0.003). P1 -0.050 / +0.052, P2 -0.078 / +0.071, P3 -0.074 / +0.067, HO -0.31 / +0.23. The run adds the real pair's centred stationary bootstrap of daily pairs (mean block 65 sessions).
- Power against the placebo lines alone: 0.63 at D +0.05 and 1.0 at +0.10. The bootstrap line will widen this. HO power is 0.10 / 0.25 / 0.45 at +0.05 / 0.10 / 0.20, which triggers the IP-1 read OVL-V11-SPEEDTILT-L.

## 5. Seen before writing (disclosed)

- V11U, V11HRP, V11VT, TRENDSR and COMPA reports, with the numbers quoted above.
- The distribution of z.
- The planted worlds' medians.
- The no-signal books' Sharpe distributions and costs, and the reversal book's turnover and gross vol (not its mean).
- The random speed-weight placebo's D distribution. Its median +0.003 says random speed blends do not differ from V11's.
- D-V11-SPEEDS.
- The IS mean of the 52-week sign regressor (+0.025, a regressor balance, not a coefficient).

## 6. Later reads (IP-1; in later.py, frozen here)

All three read calendar 2027 from the trendsr.forward producer's merged cache (trendhs.panel.inputs('forward') via v11hrp.later.setup_forward) on or after 2028-01-15. A read is DATA-FAILED if the panel ends before 2027-12-24 or holds fewer than 40 window weeks.

- MEC-FUT-TSMTERM-L: the four-lag rule in the single 2027 cell, with the five families recomputed on the window.
- DIR-FUT-WKREV-L: net weekly Sharpe against shift and sign-flip worlds and a centred bootstrap on the window.
- OVL-V11-SPEEDTILT-L: 2027 weights from the expanding coefficients through 2026; D against 30 random 2027-weight placebos and the pair's centred bootstrap.

Nothing is downloaded. The reads need the producer's daily cycle to continue.

Nothing here is applied. V11's lookbacks and speed weights are the user's decision. No lake write, download, config, crate, desk code, scripts/ops, engine, gate, loop or process was touched.
