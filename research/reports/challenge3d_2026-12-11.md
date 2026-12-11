# CHALLENGE3D: a 72 h challenge card for every open / prospective trend position (2026-12-11)

Agent CHALLENGE3D. Read-only: Bybit public GET endpoints, the lake and local research files. No orders, no keys, no
balances; nothing live (trading, desk loops, recorders, the oil MM, limits, config/schema.yaml) was touched.
Code `src/ai_trader/desk/challenge.py` (+ `tests/test_challenge.py`, 18 tests), how-to-read in
[docs/CHALLENGE3D.md](../../docs/CHALLENGE3D.md). Rule `challenge3d.v1` and the hypotheses H-CH3D-1 (forward) / H-CH3D-2
(history) were registered in research/hypotheses.yaml before anything was computed (diary 01:07 UTC).

## In plain words

1. **Spec A does not look at order flow at all.** `trend_zoo_ew` is the mean of 21 trend rules on 4h *closes*; it holds
   until a 4h close turns the signal (s x side <= 0) or the 4 sigma_4h exchange stop is hit. Flow_3s is only used to
   check whether a pegged entry would have filled. Nothing between entry and exit asks whether the move is still fuelled.
2. **The card now asks it every session**, per position, over the next 72 h: momentum health (signal level and slope,
   age, stop distance, historical base rates), order flow (taker imbalance, CVD vs price, large prints), positioning (OI
   vs price, funding, recorded liquidations, the LQ3 map), levels (pivots, SRZ zones), correlated drivers (BTC / ETH,
   CL <-> BZ, SMH / QQQ, USDJPY, gold, TLT) and news (SENT tuples) plus the scheduled catalysts. It ends in a verdict
   (*continuation intact / at risk / reversal warning*), the observations behind it, if-then conditions and an advisory
   action class. Never an order.
3. **History says: read the verdict as stop risk, not as a loss forecast.** On 160,089 open-position states of the spec A
   trade layer (universe L, 2,174 trades), the bar-only CORE "reversal warning" triples the chance the stop is hit in the
   next 72 h (31 % vs 9-12 %) but does not lower the mean 72 h R (IS +0.02 vs +0.06; HO +0.07 vs -0.12). H-CH3D-2:
   **inconclusive in-sample (p 0.21), contradicted in the holdout (p 0.85)**. The flow / news parts are forward only
   (H-CH3D-1).
4. **Base rates are sobering**: for every |s| x slope bucket the 72 h direction is near a coin flip (P(cont) 44-55 %,
   mean z +0.02 to +0.14) and a fresh 4 sigma_4h stop is touched within 72 h 28-39 % of the time (sigma_72h = 4.2
   sigma_4h). Spec A's edge is small per 3-day window; it is a long-holding rule (median trade 6.7 days, p90 32 days).

## The first cards (as of 2026-12-11 01:39 UTC; spec A at the 00:00 close)

Regime: SOL, DOGE, BTC, QQQ in v0 **R9 (liquidation, high vol)**; CL **R5 (balanced range)**, BZ **R4 (compression)**.
Players: crypto longs were flushed in the last 24 h (BTC $14.4 M long vs $4.1 M short liquidated, SOL $1.45 M vs $0.20 M),
SOL OI +16 % in 24 h while price fell 4.6 % (new shorts), funding turned negative (SOL -9.9 %, DOGE -12.6 % annualised, p7
and p1 of their windows): shorts are crowded and paying. Equity perps sold off after the all-hawkish FOMC and the sticky
CPI (QQQ -3.4 %, SMH -5.6 %, NVDA -7.0 % in 24 h; SENT top items are the Nvidia control-failure / China probe stories and
"S&P tumbles 2 %"), gold -3.7 %. The LQ3 map is from 12-09 15:00 (36 h old).

| position | verdict (S, core) | action (advisory) | what drives it |
|---|---|---|---|
| SOL short (live spec A, 59.84, stop 64.86) | **at risk** (4, 1) | no add | absorption (new 24 h low, CVD did not follow: +$5.0 M net taker buying), funding p7, SRZ zone 57.94-58.00 below, BTC sitting on its 72 h low 46,166 |
| DOGE short (live spec A, 0.04826, stop 0.05236) | **at risk** (2, 1) | no add | funding p1 (shorts paying), BTC at its 72 h low; flow still with the short (24 h imbalance -0.09, CVD confirmed the low, large prints -0.22) |
| CL short (oil MM, stop 85.0) | **at risk** (3, 0) | no add | absorption at the 72 h low 80.42 (CVD +$0.79 M while price made the low), SRZ zone 80.62-80.63 at the price, BZ at its 72 h low |
| BZ short (oil MM, stop 92.5) | **at risk** (2, 0) | no add | absorption (CVD +$0.35 M), CL at its 72 h low; OI +3.4 % 24 h / +58 % 72 h with price down (fuelled) |
| QQQ long (prospective) | **reversal warning** (7, 5) | no entry | spec A is SHORT QQQ (s -0.52, falling 0.32 in 24 h); OI +30 % in 24 h while price fell 1.8 sigma (new shorts); 4h taker flow -0.07; SMH s -0.57 |
| SPXL long (prospective) | **reversal warning** (5, 4) | no entry | spec A short (s -0.62, falling 0.28); funding p98 (longs paying); QQQ's spec A fading; no flow recorded for SPXL |
| BTC short (candidate, session S20261211-0008) | continuation intact (1, 0) | entry supported (rule permitting) | only QQQ at its 72 h low; s -0.70 strengthening, longs being liquidated |
| ADA short (candidate) | at risk (3, 0) | wait / smaller | 24 h taker buying, absorption at the new low, BTC at its 72 h low |

**SOL short.** Momentum is intact and strengthening (a +0.77, +0.18 in 24 h; base rate for this bucket: P(cont 72 h) 46 %
IS / 44 % HO, rule exit within 72 h only 1-2 %), position 14 h old against a 6.7-day median trend life, stop 5.3
sigma_4h (10.5 %) away, P&L +2.4 %. OI rising with the fall (fuelled) and longs liquidated. Against: price made a new
24 h low but CVD did not (net taker buying of $5.0 M in 24 h: passive buyers absorbing), shorts paying funding at p7,
SOL is on a confluence zone (57.94-58.00, prior close + round), and BTC (beta 0.95) sits within 0.5 sigma_24h of its
72 h low. If-then: a 4h close above the week open 61.16 turns the short-term structure (escalate); a break of 57.6 /
58 with OI rising and taker selling = continuation; BTC 4h close above 51,100 = the driver turns. LQ3: little resting
short liquidation above until 63.4-64.4 (8-10 %, near the stop); 714k of long clusters within 5 % below.

**DOGE short.** Same driver picture (BTC at support) and crowded shorts (funding p1), but flow still agrees: 24 h taker
imbalance -0.09, CVD confirmed the new low, large prints sell-side (-0.22). Strongest of the live pair on flow.
If-then: week open 0.04901 is the structure level; BTC 51,100 the driver level; stop 0.05236 (5.0 sigma_4h).

**CL / BZ shorts (MM).** Spec A agrees with the short on both (a +0.58 / +0.56, slope +0.10), vol is low (sigma_4h p7 /
p17), OI built with the decline (CL +22 % in 72 h, BZ +58 %): new shorts, fuelled. Against: both printed new 72 h lows
with CVD *rising* (taker buying into the low: absorption), and each is the other's driver at its 72 h low. Catalysts:
Baker Hughes Fri 18:00 UTC, the NYMEX weekend close Fri 22:00 UTC -> Sun 23:00 UTC (the perps keep trading on a stale
index: weekend gap risk at the reopen). Funding is deeply negative on BZ (-181 % annualised, shorts paying): carry
against the MM's short inventory.

**QQQ / SPXL long (the user's ~$300 S&P / Nasdaq idea).** The card says **no entry now**: spec A is short both (s -0.52
QQQ, -0.62 SPXL) and still falling; QQQ OI jumped 30 % in 24 h on the drop (new shorts, not capitulation), 4h taker flow
is sell-side, semis lead the fall (SMH -5.6 %, NVDA -7.0 %, Nvidia control-failure / probe headlines), SPXL longs pay
funding at p98, and the US cash market closes for the weekend at Fri 21:00 UTC (the perps then trade on a stale index
until Mon 14:30 UTC). QQQ sits on its 72 h / prior-day low (627.9-628.7, SRZ zone confluence 3, touch 24 h 96 %, hold if
touched 55 %): a long here is a bet on that level holding, against the trend rule. What would change it: QQQ 4h close
back above the prior-day high 657.6 with OI rising and taker buying; spec A slope turning up for several closes; SMH
holding its 72 h low 409.8. Sizing arithmetic (not a decision): with the hard limit of $2 worst-case loss per trade, a
4 sigma_4h stop means about **$62 of QQQUSDT** (4 x 0.81 % = 3.2 %) or **$24 of SPXLUSDT** (4 x 2.1 % = 8.4 %); $300 of
QQQ needs a stop within 0.67 % (< 1 sigma_4h). SPXL is a 3x product with thin perp liquidity (OI ~$135 k, no flow
recorded): QQQUSDT is the cleaner instrument for the same view.

## Calibration (history, descriptive; H-CH3D-2 recorded)

Universe L (23 perps), the WS16 trade layer walked on Bybit 4h bars (entry |s| >= 0.30, exit s x side <= 0, 4 sigma_4h
stop, gap fills at the open), every 4h close of every open position; R72 = side x 72 h log move (stop if touched) /
initial risk. CORE score from M_level, M_slope, M_stop, P_funding (lake funding, trailing 90-day percentile) and P_oi
(lake 4h OI, known_ts <= close). Split at 2026-07-01.

| segment | CORE verdict | states | trades | mean R72 | median R72 | P(R72 < 0) | P(stop in 72 h) |
|---|---|---|---|---|---|---|---|
| llm_in_sample | continuation intact | 111,834 | 2,025 | +0.057 | -0.047 | 52 % | 9 % |
| llm_in_sample | at risk | 32,185 | 1,903 | +0.059 | -0.045 | 52 % | 16 % |
| llm_in_sample | reversal warning | 6,520 | 1,346 | +0.024 | -0.153 | 57 % | 31 % |
| clean_holdout | continuation intact | 6,987 | 149 | -0.123 | -0.208 | 59 % | 12 % |
| clean_holdout | at risk | 2,061 | 138 | +0.055 | -0.097 | 54 % | 17 % |
| clean_holdout | reversal warning | 502 | 105 | +0.067 | -0.155 | 58 % | 31 % |

Test (registered): mean R72 warning - intact, day-block bootstrap (2,000, seed 20261211), one-sided.
IS -0.033 (95 % CI -0.11 to +0.05, p 0.21, 1,208 warning days) -> **inconclusive**; HO +0.190 (CI -0.13 to +0.55, p 0.85,
97 warning days) -> **contradicts**. The warning raises P(stop) and lowers the median, but the mean is carried by the
right tail. It must not be used to cut trades early (that would be a new rule, to be registered and tested first).

Base rates (all 4h states with |s| >= 0.30, overlapping 72 h windows; n in the JSON):

| bucket | IS P(cont) | IS z | IS P(rule exit 72 h) | IS P(stop) | HO P(cont) | HO z | HO P(stop) |
|---|---|---|---|---|---|---|---|
| 0.30-0.50 fading | 53 % | +0.05 | 22 % | 30 % | 65 % | +0.34 | 20 % |
| 0.30-0.50 flat | 50 % | +0.05 | 17 % | 32 % | 53 % | +0.07 | 28 % |
| 0.30-0.50 strengthening | 50 % | +0.09 | 13 % | 30 % | 53 % | +0.26 | 26 % |
| 0.50-0.70 flat | 49 % | +0.05 | 7 % | 32 % | 51 % | +0.05 | 28 % |
| >=0.70 flat | 46 % | +0.02 | 2 % | 35 % | 55 % | +0.14 | 29 % |
| >=0.70 strengthening | 46 % | +0.06 | 2 % | 39 % | 44 % | +0.10 | 36 % |

## Forward test (H-CH3D-1)

`python -m ai_trader.desk.challenge --universe L --record` builds full cards (with flow and news) for the open positions
of the unconstrained spec A stream and appends rows to `data/desk/challenge/forward.jsonl`, from the 2026-12-11 04:00
close. **It needs a loop entry** (every 4h close, after the decision session): this agent did not touch the desk loops.
Because flow_1m is permanent and every input is point in time, missed sessions can be replayed and are marked
`replayed`. Checkpoint at 30 warning days, final at 90.

## Caveats

- Live positions come from data/live/state.json (open, submitted in the last 14 days); the oil MM shorts are inferred
  from the live run folder and the config's stop_above (no account call, so no inventory or entry price).
- SPXLUSDT is not recorded by the collector (no flow card) and has no lake history (no SRZ, no v0 cell). QQQUSDT's lake
  4h history is 37 bars, so its spec A signal comes from Bybit REST 4h bars through the same market_frame (marked rest).
- Spec A for the card uses the last 500 days of 4h bars (checked: last 60 signal values identical to the full history,
  sigma within 0.6 %).
- LQ3 map 36 h old (the newest build, copied to data/research/lq2/site_lq3/ from the LQ3 scratch folder); bins traded
  through since are dropped. SENT polarity is per tuple target, a rough direction proxy. No earnings / OPEC calendar in
  the repo; the ET schedule has no holiday calendar.
- Thresholds of challenge3d.v1 were set by judgement before any test (not fitted). Any change is a new version and a new
  hypothesis.
