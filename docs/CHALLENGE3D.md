# The 72 h challenge card (CHALLENGE3D)

_v1, 2026-12-11. Code: `src/ai_trader/desk/challenge.py` (rule `challenge3d.v1`). Hypotheses: H-CH3D-1 (forward),
H-CH3D-2 (history). First cards: [research/reports/challenge3d_2026-12-11.md](../research/reports/challenge3d_2026-12-11.md)._

## Why it exists

Spec A (`trend_zoo_ew`) decides on **4h closing prices only**: the signal is the equal-weight mean of 21 trend rules
on the 4h frame; it never reads order flow, open interest, funding, liquidations, levels or news. The rule holds a
position until a 4h close puts `s x side <= 0` or the exchange stop (4 sigma_4h from entry) is hit. That is by design
(the tested spec), but it means nobody asks, between entry and exit, whether the move is still being fuelled or is
exhausting. The card asks that question for every open, candidate or prospective position over the next ~72 h. It is
**advisory and descriptive**: it never sends an order, never changes a stop and never overrides a rule or a limit.

## Run it

```bash
PYTHONIOENCODING=utf-8 uv run python -m ai_trader.desk.challenge                        # open live positions + live MM + 2 spec A candidates
uv run python -m ai_trader.desk.challenge --symbols QQQUSDT:long SPXLUSDT:long           # add prospective entries (SYMBOL[:side[:kind[:stop]]])
uv run python -m ai_trader.desk.challenge --srz-all                                      # SRZ zones for candidates / prospective too (+7 s each)
uv run python -m ai_trader.desk.challenge --calibrate                                    # rebuild base rates + CORE calibration (~3 min, weekly)
uv run python -m ai_trader.desk.challenge --universe L --record                          # H-CH3D-1 rows: all open positions of the unconstrained stream (~19 now; 4-5 min)
```

Outputs: `data/desk/challenge/<YYYYmmddTHHMMZ>.json` + `.md` and `LATEST.json`; base rates in
`data/desk/challenge/base_rates.json`; forward rows in `data/desk/challenge/forward.jsonl`; incremental caches in
`data/desk/challenge/cache/` (1 m flow partials of uncompacted flow_3s days, recorded liquidations). The desk snapshot
writes `challenge.md` (a compact table of the latest card set known at its as_of, flagged STALE after 5 h).

Cost: read-only (Bybit public GET through the `desk.public` whitelist, the lake, local files), 2 threads, about 300 MB.
About 55 s with warm caches for 8 cards (SRZ zones about 7 s per open position are the largest part); the first run of a
day that still has uncompacted flow_3s flush files takes about 45 s more (one pass over the day's files, then cached).

Positions come from `data/live/state.json` (open trades submitted in the last 14 days: symbol, side, entry, stop and
times only; no balances, no P&L fields), the live short-only MM run (newest `data/mm/mainnet-mm*/` with a leaderboard
written in the last 30 min; stop = `stop_above` in `config/mm_oil_short.yaml`), the newest decision session's
gate-passed spec A candidates (`data/sessions/S*/candidates.json`, <= 5 h old; LINK and AVAX skipped per the user's
2026-12-10 decision, `--skip`), and `--symbols`. SPY / SPYUSDT is refused.

## How to read a card

Header: `SYMBOL side (kind; source) -> VERDICT (S n, core m ...); action: ...`. Then one line per question.

1. **momentum**: `s` (spec A signal), `a = s x side` (> 0 = the signal agrees with the position; the rule enters at
   0.30 and exits at 0), `slope6` = change of `a` over the last 6 closes (24 h), the last 7 values, the source (`lake`;
   `rest` = Bybit 4h bars through the same `market_frame`, for perps the lake does not hold long enough), the v0 cell,
   sigma_4h and its 180-day percentile, the age against the walk's trend life (p50 6.7 d, p75 16.7 d over 2,174 trades),
   the stop distance in sigma_4h, and the **base rate**: for the current `a` bucket x slope bucket, how often a 4h state
   like this one continued over the next 72 h in history (P(cont)), its mean vol-standardised move (z), how often the
   rule exited within 72 h and how often a fresh 4 sigma_4h stop was touched. IS = before 2026-07-01, HO = after.
2. **flow** (flow_3s rolled to 1 m; flow_1m for compacted days): taker imbalance `(buy - sell) / (buy + sell)` over
   4 / 24 / 72 h with coverage; **CVD divergence** = price made a new 24 h extreme in the position's favour beyond the
   prior 48 h but cumulative delta did not (passive orders absorbing the aggressors: a classic exhaustion sign); large-
   print minutes (largest single trade notional >= the window's p95) and their imbalance. Flow with 24 h coverage < 0.5
   (a recorder gap, or a perp the collector does not record, e.g. SPXLUSDT) is shown but not scored.
3. **positioning**: OI change 4 / 24 / 72 h against the price move, read as *fuelled* (price with us, OI up: new
   positions on our side), *exhausting* (price with us, OI down: the other side closing), *covering* (price against us,
   OI down: our side closing), *building against* (price against us, OI up). An OI change beyond e-fold is treated as a
   data artefact. Funding (annualised, percentile of its window, 72 h ago). Recorded liquidations by the liquidated
   side ("own" = positions on our side). The LQ3 liquidation map: nearest and largest **still-resting** clusters (bins
   traded through since the map's as_of are dropped), in k USD (a model). LQ3 found clusters concentrate forced flow
   when hit (H-LQ2-4b) but do **not** attract price (H-LQ2-5b): places, not targets.
4. **levels**: plain pivots (prior UTC day H / L / C, day and week open, 72 h and 7 d extremes, round numbers) in
   sigma_24h; SRZ zones with touch / hold odds (zones break slightly more often than generic prices, R-PX-4).
5. **drivers** (`*` = primary): BTC / ETH for crypto, CL <-> BZ for oil, SMH / QQQ for equity perps, plus USDJPY, gold,
   TLT, XLE: price, 24 h / 72 h log moves, 30-day 1 h beta, their own spec A, and `AT-72h-EXTREME` when the driver sits
   within 0.5 sigma_24h of its 72 h extreme in the direction that helps us (a driver at support while we are short
   through it).
6. **news (SENT)**: weighted polarity (`magnitude x certainty x novelty`) of the LLM tuples for the asset, its drivers
   and the relevant scopes (crypto: crypto_wide + macro; equity: macro; oil: oil assets or oil words) in 0-24 / 24-48 /
   48-72 h buckets, with the top headlines. Polarity is for the tuple's target, so it is a rough direction proxy.
   **next 72h**: the events table (FOMC / CPI / NFP), calendar files, Deribit / CME / NYSE recurring, and a
   deterministic ET schedule (API Tue 16:30, EIA Wed 10:30, Baker Hughes Fri 13:00, monthly / quarterly opex, NYMEX and
   US cash weekend closes). There is no earnings or OPEC calendar in the repo.
7. **against / with**: the scored observations, then the if-then conditions that would change the read (rule exit,
   the nearest structural level against the position, the favourable break that confirms continuation, the stop, the
   primary driver's 72 h extreme, a flip of the taker flow).

### Verdict (rule challenge3d.v1, frozen in research/hypotheses.yaml)

Each point is one observation against the position:

| key | 1 point when | 2 points when |
|---|---|---|
| M_level | a < 0.30 | a < 0.15 |
| M_slope | a fell >= 0.15 in 24 h | a fell >= 0.30 |
| M_stop | stop < 1.5 sigma_4h away | |
| P_funding | short with funding <= p10, long >= p90 | |
| P_oi | exhausting, covering or building against (moves >= 0.5 sigma_24h, OI >= 1 %) | |
| F_imb | 24 h taker imbalance x side < -0.03 | |
| F_cvd | CVD divergence (absorption) | |
| F_large | large-print imbalance x side < -0.10 | |
| F_liq | own-side liquidations 24 h > 2 x the other side | |
| L_zone | SRZ zone (confluence >= 2) on the favourable side within 2 sigma_1h | |
| L_driver | primary driver at its 72 h extreme in our favour, or its spec A fading below 0.30 | |
| N_net | >= 3 tuples in 24 h, net polarity x side < -0.25 | |

**reversal warning** iff S >= 5, or M_level = 2 and S >= 3; **at risk** iff S >= 2; else **continuation intact**.
CORE = M_level + M_slope + M_stop + P_funding + P_oi (the part history can compute). Action classes (advisory): open
positions hold / no add / no add; tighten stop / tighten stop or scale out / scale out; entries: supported / wait or
smaller / no entry.

### What the history says (descriptive; H-CH3D-2)

Universe L, the WS16 trade layer walked on 4h bars, 160,089 open-position states (2,174 trades), R72 by initial risk:

| CORE verdict | IS mean R72 | IS P(stop in 72 h) | HO mean R72 | HO P(stop in 72 h) |
|---|---|---|---|---|
| continuation intact | +0.06 | 9 % | -0.12 | 12 % |
| at risk | +0.06 | 16 % | +0.06 | 17 % |
| reversal warning | +0.02 | 31 % | +0.07 | 31 % |

The CORE warning **triples the chance the stop is hit within 72 h** but does **not** lower the mean 72 h R (trend
winners in the right tail pay for the stops): H-CH3D-2 is inconclusive in-sample (diff -0.03, p 0.21) and
**contradicted** in the holdout (diff +0.19, p 0.85). So read the verdict as a *risk-of-stop / path* flag, not as a
forecast that the trade will lose; it is not a reason to override the rule exit. Whether the flow and news parts add
anything is H-CH3D-1, forward only (rows from `--universe L --record`; flow_1m is permanent, so missed sessions can be
replayed point in time and are marked `replayed`).

Base rates (all |s| >= 0.30 states): 72 h direction is close to a coin flip in every bucket (P(cont) 46-55 %, mean z
+0.02 to +0.14), and a fresh 4 sigma_4h stop is touched within 72 h 28-39 % of the time: the 4h stop is narrow against a
72 h horizon (sigma_72h = 4.2 sigma_4h).
