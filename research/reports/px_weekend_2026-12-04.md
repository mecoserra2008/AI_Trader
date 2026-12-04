# PX: altcoin pairs and baskets as log ratios, stability gate, weekend, lead-lag and a bearish tilt (2026-12-04)

_Agent PX, 2026-12-04 22:30 UTC to 2026-12-05. Research only: no orders, nothing in data/live. Hypotheses H-PX-1..9 and
H-PX-4b were registered before any outcome (research/hypotheses_pending/PX.yaml); H-PX-10..17 (rank screen) were registered
after a discovery-only look showed the frozen screen would select nothing, and before any test-period number
(PX_b.yaml, diary "mistake" entry). Code `src/ai_trader/research/px_data.py`, `src/ai_trader/research/px_study.py`, tests
`tests/test_px.py`. Artefacts `data/research/px/out/`._

## Bottom line

**There is no tradeable pair edge.** No altcoin pair or basket measured as log(P_A / P_B) was stationary enough to pass the
registered screen in either fold. The 10 most stationary same-cluster pairs (rank screen) lose net of costs in June and in
the 22 validation days that include this week's sell-off. This holds with or without the stability gate, with the bearish
tilt, at 1m, with baskets, with a beta hedge and on weekends. The stability gate "earns its keep" only because it turns a
losing rule off 94% of the time. **There is no weekend strategy to run live.** The forward plan below is paper-only and needs
no runner.

## Verdicts

Holm is applied within each family to the clean_holdout one-sided p-values (px_pairs 13 ids, px_leadlag 2, px_tilt 3).
"Pooled supports" needs in-sample support and a Holm-significant holdout.

| id | what | llm_in_sample (June) | clean_holdout (11-13..12-04) | pooled | raw p / Holm p |
|---|---|---|---|---|---|
| H-PX-1 | ungated pairs, frozen screen | inconclusive (no pair passes) | inconclusive (no pair passes) | inconclusive | n/a |
| H-PX-2 | gate improves P&L, frozen screen | inconclusive (no pair) | inconclusive (no pair) | inconclusive | n/a |
| H-PX-3 | gated pairs, frozen screen | inconclusive (no pair) | inconclusive (no pair) | inconclusive | n/a |
| H-PX-4 | faster log-ratio reversion on weekends | supports | inconclusive | inconclusive | 0.37 / 1.0 |
| H-PX-4b | weekend entries earn more, frozen screen | inconclusive (no pair) | inconclusive (no pair) | inconclusive | n/a |
| H-PX-5 | 1m lead-lag, frozen screen | n/a | inconclusive (no pair) | inconclusive | n/a |
| H-PX-6 | downside-beta asymmetry persists | contradicts | contradicts | **contradicts** | 0.97 / 1.0 |
| H-PX-7 | bearish tilt, frozen screen | inconclusive (no pair) | inconclusive (no pair) | inconclusive | n/a |
| H-PX-8 | baskets, frozen screen | inconclusive (no basket) | inconclusive (no basket) | inconclusive | n/a |
| H-PX-9 | 1m rule, frozen screen | n/a | inconclusive (no pair) | inconclusive | n/a |
| H-PX-10 | ungated pairs, rank screen | contradicts | contradicts | **contradicts** | 1.00 / 1.0 |
| H-PX-11 | gate improves P&L, rank screen | supports | supports | **supports** | 0.0003 / 0.004 |
| H-PX-12 | gated pairs, rank screen | contradicts | contradicts | **contradicts** | 0.94 / 1.0 |
| H-PX-13 | weekend entries earn more, rank screen | inconclusive | contradicts | **contradicts** | 0.64 / 1.0 |
| H-PX-14 | 1m lead-lag, rank screen | n/a | inconclusive (significant but < costs) | inconclusive | <1e-6 / <1e-6 |
| H-PX-15 | bearish tilt, rank screen | supports | inconclusive | inconclusive | 0.23 / 0.68 |
| H-PX-16 | baskets, rank screen | contradicts | contradicts | **contradicts** | 1.00 / 1.0 |
| H-PX-17 | 1m rule, rank screen | n/a | contradicts | **contradicts** | 1.00 / 1.0 |

50 result rows are in research/hypotheses_results.jsonl. The secondary grid (z_in 1.5 / 2.5, time stops 24 / 96, all-taker,
tilt, asymmetric bearish z_in, beta-hedged, 5 single-component gates, gate + KPSS, gate with flatten, gated + tilt) adds
about 34 trials per fold. All of them are negative in the holdout. Nothing needs deflating.

## 1. Is any log ratio stationary? (screen, discovery data only)

- **Clusters.** On 5m returns most liquid alts form one block: 24 of 33 in Jan-May, 16 of 33 in Jul-Nov (BTC, ETH, SOL, XRP,
  PEPE, DOGE, SUI, LINK, BNB, ADA, AVAX, LTC, ETC, XLM, ONDO, TAO). UNI/AAVE and DOT/FIL pair off. The high-beta names stand
  alone in Jul-Nov: HYPE, ENA, ZEC, NEAR, WLD, TRUMP, INJ, ARB, ZRO, XMR, TRX, ATOM, BCH. So 276 and 122 same-cluster pairs
  were eligible.
- **Daily stationarity is at the noise floor.** The share of days on which ADF and KPSS agree that the day's 288-bar log ratio
  is stationary is 8-14% for the best pairs. A random walk produces about 5-10% by chance at n = 288. The median daily AR(1)
  half-life is 20-36 bars, against about 57 bars for a pure random walk's small-sample bias, so there is a little reversion.
  VR(12) is 0.80-0.97: mostly last-price bounce.
- **The frozen floors (share >= 0.25, VR z < -2) select 0 of 276 and 0 of 122 pairs, and 0 baskets.** This was seen on
  discovery data and led to the rank-screen ids H-PX-10..17 before any test number (diary "mistake").
- **Rank-screen pairs.**
  - In-sample: ADA/AVAX, DOGE/LINK, BNB/DOGE, DOGE/SUI, ADA/LINK, DOGE/SOL, PEPE/LINK, PEPE/INJ, AAVE/INJ, AVAX/ETC.
  - Holdout: DOGE/ETC, AVAX/XLM, BTC/DOGE, AVAX/ETC, ETH/LINK, ETC/ETH, SUI/XLM, LINK/XRP, ADA/AVAX, ETC/TAO.

  Only ADA/AVAX and AVAX/ETC appear in both lists: even "the most stable" pairs are not stable across folds.

## 2. Pairs and baskets net of maker costs (H-PX-10, -12, -16, -17)

Validation (clean_holdout, 22 days), 10 pairs. P&L is in bp of one leg's notional per round trip. "Daily" is the mean over
pairs of each pair's daily net.

| book | trades | per day | net bp / RT (t, day-clustered) | gross | costs | funding | R / trade | hit | daily bp (HAC t) | daily Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| ungated (H-PX-10) | 501 | 22.8 | **-18.2** (-3.7) | -7.0 | 11.3 | -0.1 | -0.20 | 0.45 | -41.5 (-4.4) | -14.7 |
| gated (H-PX-12) | 47 | 2.1 | **-14.3** (-1.0) | -2.6 | 11.9 | -0.2 | -0.19 | 0.38 | -3.1 (-1.6) | -5.2 |
| gate + KPSS | 14 | 0.6 | -16.4 | -2.9 | 13.5 | 0.0 | -0.34 | 0.36 | -1.0 | |
| all-taker entries / exits | 508 | 23.1 | -25.9 | **+4.1** | 30.0 | -0.1 | -0.28 | 0.40 | -59.7 | |
| beta-hedged (secondary) | 496 | 22.5 | -16.5 | -7.0 | 9.5 | -0.1 | -0.16 | 0.44 | -37.2 | |
| bearish tilt | 360 | 16.4 | -21.7 | -10.6 | 11.2 | -0.1 | -0.23 | 0.43 | -35.5 | |
| asymmetric bearish z_in | 550 | 25.0 | -20.9 | -9.6 | 11.4 | -0.1 | -0.21 | 0.43 | -52.3 | |
| baskets, ungated (H-PX-16) | 255 | 11.6 | **-16.1** (-4.6) | -4.6 | 11.7 | -0.1 | -0.23 | 0.44 | -37.4 (-5.5) | -18.6 |
| baskets, gated | 36 | 1.6 | -13.6 | -2.5 | 11.1 | -0.1 | -0.21 | 0.44 | -4.4 | |
| 1m rule (H-PX-17) | 562 | 25.5 | **-17.2** (-3.7) | -3.2 | 14.1 | -0.1 | -0.19 | 0.44 | -44.0 (-4.3) | -13.3 |

June (llm_in_sample), same rule on the in-sample pairs:
- ungated: 718 trades, net -14.2 bp (t -1.9), gross -3.0, daily -34.2 bp (t -2.7);
- gated: 104 trades, -32.5 bp;
- gate + KPSS: 31 trades, +1.5 bp (t 0.2);
- all-taker: gross +4.8, net -25.2;
- baskets: -15.3 bp.

**Why it loses, and why maker legs could not fix it:**

- **The reversion is tiny.** From |z| = 2 the log ratio gives back about 4-5 bp within the 4 h time stop when you trade at the
  next close (all-taker gross +4.1 holdout, +4.8 June). 75% of trades end on the time stop, not at z = 0. A deviation of 2
  sd from the 24 h mean (about 1%) behaves almost like a random walk.
- **Four maker legs cost at least 8 bp.** Even with no adverse selection, a 4-5 bp gross move cannot pay for them.
- **Trade-through maker fills turn +4 bp into -7 bp.** A resting limit at the close fills only when the next bar moves
  further against the position. When the ratio snaps back at once, the order is not filled. That adverse selection is about
  11 bp per round trip, the same mechanism as H-MMW4. Taker completions of one-legged fills (0.6 taker legs per trade) add
  about 3 bp.
- **Every pair is negative in the holdout ungated** (-1.3 to -27 bp). Per-pair results in the gated book swing from -56 to
  +49 bp on 2-10 trades each: noise.

## 3. The stability gate (H-PX-11 supports; H-PX-2 untestable)

- The gate is on only 6% of validation hours and 10% of June hours.
  - Holdout per-pair on-share: ADA/AVAX 16%, AVAX/XLM 13%, SUI/XLM 9%, LINK/XRP 7%, the rest 2-4%.
  - It switched on mainly on 11-17 (31% of pair-hours) and on 11-29/30 (20-21%). It was fully off 12-02 to 12-04 during
    the sell-off.
- The binding component is G1, the 3-day ADF (on 7% / 14% of hours). The others are half-life drift G2 (29% / 30%), mean
  break G3 (69% / 61%), |z| < 4 for 24 h G5 (88% / 83%) and leg correlation G4 (100% / 95%).
- The gate is on as often on weekends as on weekdays (5.4% vs 6.2% holdout).
- Gated minus ungated daily P&L: +22.9 bp/day in June (p 0.013) and +38.5 bp/day in the holdout (p 0.0003, Holm 0.004).
  So "stop trading the pair when the relationship breaks" earns its keep **against the ungated rule**. But the gated book
  is still negative (H-PX-12 contradicts): the gate mostly says "don't trade".
- Each component alone reduces losses roughly in proportion to how often it blocks entries, not by selecting good trades.
  For example, G1 alone gives -13.6 bp/RT, against -18.2 ungated.

## 4. Weekend vs weekday (H-PX-4 inconclusive, H-PX-13 contradicts)

- **Reversion speed.** Over all eligible same-cluster pairs, weekend daily half-lives are shorter in Jan-Jun (log HL -0.11,
  t -2.0, p 0.02), but not in Jul-Dec (-0.02, t -0.3). Inconclusive.
- **Amplitude.** Weekend log ratios move less: the daily sd is 20% lower in Jan-Jun (t -4.0) and 11% lower in Jul-Dec
  (p 0.03, descriptive). Smaller swings against the same fixed 8 bp of maker costs make weekends **more expensive** to
  trade relative to the move, not cheaper.
- **Per trade.** Ungated rank-screen book, holdout: weekend entries -22.1 bp/RT (n 128) vs weekday -16.9 (n 373), difference
  -5.3 bp (t -0.4): contradicts. June: weekend -8.9 vs weekday -15.7 (+6.8, t 0.5).

## 5. Lead-lag at 1m (H-PX-14 inconclusive)

- Leaders were picked on 10-30..11-12. Lag-1 cross-correlations are tiny (|rho| <= 0.037), and the leader is not always the
  more liquid leg: DOGE leads BTC, and TAO leads ETC.
- **Predictive power is real but far too small to trade.** On validation 1m bars, the leader's last-minute return predicts
  the lagger's next minute beyond the spread z and the lagger's own return: coefficient 0.147 (day-clustered t 14.6),
  positive on 22 of 22 days.
  - At 3 minutes (primary): 0.063 (t 6.9, 95% of days).
  - At 5 minutes: 0.035 (59% of days).
- **The economic test fails.** In the top decile of leader moves (|move| >= 17-39 bp), the lagger follows by **+0.2 bp
  (1 min), -0.6 bp (3 min) and -0.9 bp (5 min)**, against a 4 bp maker round trip. Stale last prices make the effect
  statistically certain and economically zero, as in H-TVTP6b.
- flow_3s was not used: it would not change an effect that is two orders of magnitude below costs.

## 6. Downturn similarity and the bearish tilt (H-PX-6 contradicts, H-PX-15 inconclusive)

- **Downside beta level persists; the down/up asymmetry does not.**
  - Rank correlation of beta_down between discovery and test: +0.34 in June (p 0.03) and +0.28 in the holdout (p 0.06).
  - Of beta_down - beta_up: -0.06 and -0.32. The asymmetry contradicts in both segments.
  - Alts with high discovery beta_down (BTC-down 4h bars, Jul-Nov): ENA 2.29, UNI 2.00, WLD 1.92, ZEC 1.88, NEAR 1.86,
    TAO 1.85. These are simply high-beta names, not names that fall disproportionately in downturns.
- **Tilt.** In down markets (BTC 24 h return < 0), skipping fades that are long the higher-beta_down leg cut losses in June:
  the skipped trades lost -20.6 bp (p 0.02). In the holdout they lost -10.4 bp (p 0.23), while the kept down-market trades
  lost -18.4 bp and up-market trades -25.2 bp. So in the sell-off weeks the tilt removed trades that lost *less* than the
  ones it kept. Inconclusive.
- The asymmetric bearish thresholds (1.5 short-high-beta / 2.5 the other way) lose more (-20.9 bp) than symmetric ones.

## 7. Weekend spec for 2026-12-05..07

**No tradeable pair edge: no live candidate.** The registered rule, its gated version, baskets, 1m and every secondary
variant lose in the clean holdout net of maker costs. The one supported result (H-PX-11) says the gate should keep the rule
switched off. The answer to "trade the pairs whose relationship is most stable" is that, on this data, none is stable
enough at 5m-4h for its reversion to pay four maker legs.

Paper-only forward plan (nothing live, no runner needed):
1. **Forward record, retrospective.** On Monday 2026-12-07, extend `px_data.END` to 2026-12-07 00:00 and re-run `px_study`
   (deterministic, public klines). Report the frozen holdout pair list (screen b, discovery Jul-Nov, unchanged), ungated
   and gated, weekend 12-05/06 only, as a forward data point for H-PX-10 / H-PX-12 / H-PX-13. The gate is currently off on
   all 10 pairs (12-02..12-04), so the expected gated book is no trades.
2. **What would have to change before any pair trade comes back:** a gross reversion above about 12 bp per round trip at
   trade-through maker fills (the measured cost, including taker leg completions), on a pair whose gate is on. Today's
   measured figure is -7 bp holdout, -3 bp in June.
3. **For the bearish view:** use the desk's own directional tools (spec A, TR) with the beta_down ranking as context only:
   ENA, UNI, WLD, ZEC, NEAR and TAO fall the most per unit of BTC decline. H-PX-6 says that ranking is a beta, not a
   downturn-specific asymmetry.

### How a pair trade would map onto the live limits (for the record; not proposed)

- **Position count.** A pair is 2 positions on opposite sides. With the TSLA long open, at most one pair fits under max 3
  open (and max 2 same side). Gross $400 caps each leg at about $200 or less.
- **Risk budget.** At $1.30 to the stop per trade, the spread stop (|z| 4 from entry at 2, i.e. 2 x sd ≈ 1-2% of the ratio) allows about $65-
  $130 notional per leg. Fees on four maker legs are about 0.08% of one leg (≈ $0.10); a taker stop on both legs adds
  0.15%. The $2.00 worst case fits.
- **Exchange-side stops.** Each leg needs its own stop, but a per-leg stop is not a spread stop. In a sell-off both legs fall
  together, and the long leg's stop can fire while the short leg stays open as a naked short (and vice versa in a squeeze).
  The per-leg stop has to sit far enough away (≥ 3 x the leg's 4 h sigma) to act as a catastrophe stop only. The spread
  stop must be run by the desk at bar closes, which the lid-closed / standby risk (memory: laptop lid) makes unreliable.
- **Legging.** In the backtest, 0.6 legs per trade had to be completed as taker. Live, a one-legged fill leaves a
  directional position until the second leg is crossed. That is a 5-minute naked exposure of about 1 x the leg's 5m sigma
  (30-60 bp on these alts in the sell-off), i.e. a ±$0.4-0.8 swing on $130, before costs.

## Rule candidates (proposed, not added to research/rules.yaml)

- **R-PX-P1 (avoid, B):** do not fade beta = 1 log-ratio deviations of liquid alt pairs or member-vs-cluster baskets at 1m-5m
  with maker legs. Gross reversion from 2 sd is about +4 bp when trading at the next close and turns negative under
  trade-through maker fills. Net -14 to -18 bp per round trip in June and in the clean holdout; extends R-KFD-3.
- **R-PX-P2 (expect, B):** a per-day ADF + KPSS stationarity screen on 5m log ratios selects at the noise floor (8-14% of
  days). The pairs that look most stable change between folds.
- **R-PX-P3 (expect, C):** weekend log-ratio swings are 10-20% smaller than weekday ones; reversion speed is not reliably
  faster.
- **R-PX-P4 (expect, C):** 1m alt-to-alt lead-lag is statistically strong and economically below 1 bp.

## Caveats

- The universe is today's survivors. Last-price klines, not mids: the trade-through fill rule guards against bounce, but the
  maker queue position is not modelled. A real resting order fills less often than "traded through", which would make it
  worse.
- The spread stop is evaluated at 5m closes. Funding is charged at the settlement inside the holding window.
- The rank-screen ids were registered after a discovery-only look (see the diary). The verdicts would be the same for any
  top-10 choice: every holdout pair is negative ungated.
- The validation window is 22 days (6 weekend days). June is 30 days.
- The H-PX-4 half-life is capped at 2880 bars for days with phi >= 1. That implementation detail was not in the registration.

## Design (as registered)

- **Spread.** s = log(C_A / C_B) on 5m closes (beta = 1, desk rule). z = (s - mean) / sd over the trailing 288 bars (24 h).
  Baskets: s = log P_i - mean of log P_j over the other members of i's cluster (geometric-mean index, beta = 1).
- **Universe.** 33 Bybit linear crypto perps: BTC, ETH and the tier A/B crypto symbols of `flow.streams` (no
  innovation-zone tokens, no XAUT, no TradFi, no SPYUSDT). Today's survivors.
- **Folds.** llm_in_sample: discover 2026-01-05..05-31, test June. clean_holdout: discover 2026-07-01..11-12, validate
  2026-11-13 00:00..12-04 22:00 (22 days, includes this week's sell-off). Signals computed on the full history.
- **Screen (discovery only).** Same cluster (average linkage on 1 - rho of 5m returns, cut 0.4); median daily OU half-life
  3-72 bars; VR(12) < 1 (frozen: Lo-MacKinlay z < -2); per-day ADF + KPSS agreement share (frozen: >= 0.25); top 10.
  Screen b (H-PX-10..17): no share floor, VR point estimate < 1.
- **Rule.** |z| >= 2 enters against the deviation, exit at z = 0 or after 48 bars (4 h), hard stop at |z| >= 4 (taker),
  12-bar cooldown after a stop.
- **Fills and costs.** Both legs rest at the bar's close; a leg fills only if the next bar trades through the limit. If only one
  leg fills, the other is crossed as taker at that bar's close. Exits are the same, with taker fallback. Maker 2 bp, taker
  5.5 bp + 2 bp slippage per leg per side; funding on both legs. P&L in bp of one leg's notional (simple returns, dollar
  P&L); R = P&L / (2 x sd at entry).
- **Stability gate** (hourly, blocks new entries): ADF t < -2.86 on 3 days; AR(1) half-life on 3 days <= 2x discovery
  median; mean-break ratio |mean(24 h) - mean(previous 48 h)| / (sd of 5m changes x sqrt(288)) <= 0.75; leg return
  correlation over 24 h >= 0.5; no |z| >= 4 in the last 24 h.

## What is different from H-KFD2, and why it could have worked

| | H-KFD2 (contradicts) | PX |
|---|---|---|
| signal | standardised one-step innovation of a dynamic-beta Kalman regression (the level adapts almost fully every bar, so z ~ the last bar's relative return) | deviation of the beta = 1 log ratio from its 24 h mean |
| hedge | KF beta | 1 : 1 notional (desk rule); beta-hedged only as a labelled secondary |
| pairs | 8 highest-correlation same-sector pairs on 2023-24 | screened on recent discovery data for stationarity (cluster, OU half-life, VR, ADF + KPSS), 33-perp universe |
| execution | maker entry, taker on most exits / stops (7.5 bp) | maker on all four legs at the close, trade-through fills, taker only for stops and for one-legged fills |
| relationship breaks | none | stability gate switches the pair off |
