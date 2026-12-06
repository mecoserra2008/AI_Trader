# SRZ stage A: support / resistance zones are places, not magnets and not walls (2026-12-06)

_Agent SRZ = FPT S4 stage A, linear first. Registry H-SRZ-1..8 (+ forward-only H-SRZ-F1) in `research/hypotheses_pending/SRZ.yaml`, merged into `research/hypotheses.yaml` before any zone was built or any statistic computed. Code `src/ai_trader/research/srz/` (zones, build, outcomes, fit, card, forward); tests `tests/test_srz.py` (11). Data `data/research/srz/`. Frozen card model `data/models/srz/card_v1.json`. The LLM decision layer is not trained or backtested here._

## 0. The answer in plain words

The user asked for zones that "pull the kinetic energy of price", with touch and first-touch probabilities. We rebuilt the desk's whole level chain hour by hour, point in time, for 23 perps over five years. The levels are unswept swings, prior day/week/month extremes, period opens, untouched leg origins, volume-profile POC/VAH/VAL and round numbers. Nearby levels were merged into zones. Then we asked two questions:

1. **Does price reach a zone more often than its distance alone implies?** No. The calibrated vol model (FPT GLM-L) already gives the touch probability, and zones add almost nothing to it: 0.02-0.05 % of log loss, significant in-sample and not in the holdout. **Confluence zones are slightly *less* likely to be reached** than an ordinary price at the same distance (-0.5 pp, in-sample, t -3.9). There is no magnet; if anything, there is a weak repeller.
2. **Once touched, does a zone hold?** Only as often as a coin and the zone's width imply, and **slightly less than a generic price**. Zones break more than placebo prices by 0.56 pp in-sample (t -7.8) and 0.87 pp in the holdout (t -5.2). This confirms R-PX-4 on zones with 1-minute first-touch order. The trader lore points the wrong way:
   - more confluence → *more* breaks (relative to the geometry);
   - the *first* test breaks *more* often than later tests;
   - fast approaches and high vol change nothing measurable.

   Weekends behave like weekdays within ±0.2 logit in both segments.

**What this means for trading.**
- No zone deserves a directional bias by itself, either "fade the level" or "it will pull price".
- What zones *are* good for is **placement**: they are well-defined prices with a calibrated touch probability, which the card now gives.
- The probability of reaching a target or a stop zone should come from the vol model (the card's `p_touch`), not from the zone's "strength".
- A stop just beyond a zone is not protected by the zone. Zones break at least as often as random prices, and a break runs a median of about 1.9 σ beyond the far edge within 4 h.

## 1. Verdicts

One pre-specified statistic per hypothesis, so deflation is N = 1 (no variant selection). Holm is applied over the 8 in-sample p-values, and over the read hypotheses in the holdout. The holdout was read once, only for the stage-A passers.

| id | claim (registered direction) | llm_in_sample | clean_holdout | verdicts (IS / HO) |
|---|---|---|---|---|
| H-SRZ-1 | zone features improve touch log score beyond distance (GLM-L + spline) | ΔLL −0.000155/row (t −3.89), Holm p 0.0003; gain 0.04 % (4h), 0.02 % (24h) | −0.000165 (t −1.22), p 0.11; gain 0.05 % / 0.02 % | supports / inconclusive |
| H-SRZ-2 | confluence (≥ 2 kinds) zones touched MORE than p_base (magnet) | touch 84.5 % vs p_base 84.9 %: −0.52 pp (t −3.90), Holm p_contra 0.0003 | not read | **contradicts** / inconclusive |
| H-SRZ-3 | zones hold LESS than placebo prices (R-PX-4) | zone hold − null −0.98 pp; placebo − ½ −0.42 pp; daily diff −0.56 pp (t −7.8) | zone −0.64 pp, placebo +0.23 pp; diff −0.87 pp (t −5.2), Holm p 3e-7 | **supports / supports** |
| H-SRZ-4 | confluence raises hold | −0.033 logit per kind group (z −5.1) | not read (joint-fit coefficient −0.063, z −3.2, disclosed) | **contradicts** / inconclusive |
| H-SRZ-5 | first test holds more | −0.059 (z −4.3): first tests break more | not read (−0.116, z −2.7, disclosed) | **contradicts** / inconclusive |
| H-SRZ-6 | high-vol approaches break more | +0.009 (z +1.3) | not read | inconclusive / inconclusive |
| H-SRZ-7 | fast approaches break more | −0.001 (z −0.2) | not read | inconclusive / inconclusive |
| H-SRZ-8 | weekend ≈ weekday within ±0.20 logit (TOST) | +0.014 (SE 0.007), p 7e-140 | −0.078 (SE 0.025), p 5e-7 | **supports / supports** |

**Samples.**
- Touch: 1,239,271 in-sample approach rows over 1,863 days, and 120,032 holdout rows over 157 days.
- Hold/break: 972,840 resolved zone events against 1,422,171 placebo events in-sample; 93,982 against 139,328 in the holdout.
- All 23 tokens: the 1m backfill finished before the event build. Resolution rate 99.5 %. Censoring is 0.5 %, almost all "hold hit inside the touch minute".

**Disclosures.**
1. **The H-SRZ-8 holdout read refits the joint hold model.** That exposes the holdout coefficients of the failed H-SRZ-4..7 terms. They are shown above and stored in the result rows as `joint_fit_exposed`. They are not verdicts and steered nothing.
2. **The holdout touch lens table contains the confluence rows that H-SRZ-2 would have used.** It was written as part of the H-SRZ-1 read (`out/lens_touch_ho.parquet`). It is descriptive only and was not used.
3. **The holdout hold-model weekend term is significantly negative** (z −3.1). It is still inside the equivalence margin, so weekend touches held about 2 pp less in H2 2026.

## 2. What was built

**Zones** (`srz.zones`). This is one walk over a regular hourly grid. The same code serves the 5-year history and the live card, so the card's zones are exactly the zones that were tested.
- Every level kind of `desk/geometry.py` is included, with the desk's windows: 400 h of 1h swings, 200 days of 4h/1d swings, the last 4 unswept swings per side, untouched vecopen legs with the frozen config.
- 4h and 1d bars are UTC aggregates of complete hours.
- The volume profile uses 1h bars where the desk uses 1m/15m. This is a deviation.
- Estimated liquidation clusters are not rebuilt historically.
- Levels on each side are chained while gaps are ≤ 0.25 σ₁ and the width stays ≤ 1 σ₁.
- Confluence = the number of kind groups present (swing, prior extreme, period open, leg, profile, round).
- Point in time is tested: scrambling every bar after g leaves the levels at g unchanged, with and without legs.

**Touch reference.** FPT's GLM-L out-of-fold touch probabilities at k = 0.5-3 σ_h, carried to the zone's distance on the Student-t shape. This reference is calibrated off-grid: on vol barriers at 0.75 / 1.25 / 2.5 σ_h its error is at most 0.32 pp in-sample.

**Hold / break** (`srz.outcomes`).
- An event is the nearest zone touched in the origin's first hour.
- The touch minute and its order come from 1m bars.
- HOLD = price trades 1 σ₁ back outside the near edge before it trades 1 σ₁ beyond the far edge, within 24 h.
- The geometric null is p = (w + b) / (w + 2b).
- Placebo events are vol barriers at ±0.5 and ±1 σ₁ under the same rule.

## 3. Lenses (llm_in_sample, descriptive)

**Touch, as realised rate / distance-only reference.**

| lens | ratio 4h | ratio 24h |
|---|---|---|
| confluence 1 / 2 / 3 / 4+ | 0.994 / 0.983 / 0.977 / 0.954 | 0.999 / 0.996 / 0.994 / 0.988 |
| contains an unswept swing | 0.969 | 0.990 |
| contains an untouched leg origin | 0.954 | 0.981 |
| contains a round number | 0.996 | 1.002 |
| first visit (0 prior tests) vs 3+ | 0.979 vs 0.987 | 0.992 vs 0.997 |
| v0 vol low / normal / high | 0.988 / 0.987 / 0.995 | 0.991 / 0.998 / 1.008 |

Every structural kind is reached slightly *less* often than distance implies. Leg origins and swings are the strongest "repellers" at about −3 to −5 % at 4h. This fits resting liquidity absorbing the first approach, and it is far too small to trade on: a few tenths of a percentage point of probability.

**Hold rate vs geometric null** (resolved zone events; break overshoot = median excursion beyond the far edge within 4 h, σ₁).

| lens | hold | null | hold − null | overshoot after break | median minutes to resolve |
|---|---|---|---|---|---|
| all zones | 50.2 % | 51.1 % | −0.9 pp | 1.9 | 58 |
| placebo ±0.5σ / ±1σ | 49.7 / 49.2 % | 50 % | −0.3 / −0.8 pp | 2.0 / 2.2 | 52 / 38 |
| confluence 1 / 2 / 3 / 4+ | 49.4 / 51.8 / 54.6 / 59.2 % | 50.2 / 53.1 / 56.0 / 59.7 % | −0.7 / −1.3 / −1.4 / −0.5 | 1.95 / 1.88 / 1.80 / 1.80 | 56-77 |
| resistance (above) / support (below) | 51.4 / 49.0 % | 51.1 / 51.1 % | +0.3 / −2.0 | 1.87 / 1.98 | |
| v0 vol low / normal / high | 49.5 / 50.6 / 50.8 % | 51.0 / 51.1 / 51.1 % | −1.5 / −0.5 / −0.4 | 2.11 / 1.90 / 1.76 | 49 / 60 / 69 |
| unswept swing in zone | 50.2 % | 53.0 % | −2.8 | 2.09 | 43 |
| leg origin in zone | 60.1 % | 59.5 % | +0.6 | 1.87 | 60 |
| funding z < −1 / mid / > 1 | 50.4 / 50.2 / 50.4 % | 51.1 % | ≈ −0.7 | | |
| OI 24h falling / flat / rising | 50.3 / 50.1 / 50.3 % | 51.1 % | ≈ −0.9 | | |
| weekday / weekend | 50.2 / 50.3 % | 51.1 / 51.0 % | −0.9 / −0.7 | | |

**Reading the table.**
- **The raw "confluence zones hold more" (49 → 59 %) is geometry.** Confluence zones are wider, so a 1 σ rejection is easier to reach than a 1σ-plus-width break. Relative to the geometry, confluence holds *less*.
- **Support breaks more than resistance** (−2.0 vs +0.3 pp vs null). This is the 2021-26 down-skew FPT also found, and it is period-specific.
- **Calm states (v0 vol low) break more and run further after a break** (overshoot 2.1 σ). This matches FPT's vol mean reversion: after calm hours the next moves are bigger than the desk sigma says.
- **Unswept swings break more than anything** (−2.8 pp) and resolve fastest (43 min). Stops are resting there, and taking them is a break.
- **Funding and OI states change nothing.**

## 4. Zone card (desk-facing tool)

`ai_trader.research.srz.card.zone_card(symbol, as_of)` is pure, point in time and read-only.
- **Reads:** Bybit last 1h bars with close ≤ as_of (210 days); the desk sigma and v0 vol state of the last closed bar (`market_frame` + `regimes.label`, 400 days); `data/models/srz/card_v1.json`; the recorded SRZ verdicts.
- **Writes:** nothing.
- **Returns:** for each side, the two nearest zones with the fields below.

| field | meaning |
|---|---|
| lo, hi, kinds, groups, confluence, d_sigma, dist_pct, width_sigma, age_h, prior_tests | the zone and its geometry |
| p_touch {4h, 24h} | frozen card touch model, fitted in-sample: Student-t offset at d/√h, a spline in distance by side, vol state, 6-h UTC block, weekend and the zone features. It needs no NNX panel. |
| p_touch_vol_only | the t-mixture alone at that distance: what the distance implies |
| p_hold_if_touched / p_hold_null | the registered hold model as if touched now / the driftless-walk value for this geometry |
| evidence | grade of the primary claim (touch: H-SRZ-1; hold: H-SRZ-3), with related claims listed. A = supports in both segments; B = in-sample supports, holdout right sign but not significant; C = in-sample only; D = none / contradicted |

**Calibration.**

| model | in-sample ECE (out-of-fold) | holdout ECE | log loss |
|---|---|---|---|
| card touch | 0.0015 (4h) / 0.0011 (24h) | 0.011 / 0.005 | about 0.3 % above GLM-L-based p_base in both segments, below the t-mixture alone |
| hold model | | 0.0096 | 0.69190 vs 0.69197 for the null |

The hold model's log loss is essentially the null's: it is a description, not a forecast.

**Example: BTC at 2026-12-06 23:00 UTC origin.**
- Last close 45,785.7; σ₁ = 1.37 %/h; v0 vol high (R6).

```
**BTC zones** (sig1h 1.374%, vol high, srz-card-v1)
  up: 45900-46000 [pext+round] 0.18s: touch 4h 88% (vol 91%) 24h 96%; hold 55% (null 54%) ev B/A || 46319.3-46470.1 [profile] 0.84s: touch 4h 54% (vol 59%) 24h 83%; hold 57% (null 55%) ev B/A
  dn: 45000-45000 [round] 1.26s: touch 4h 40% (vol 44%) 24h 76%; hold 48% (null 50%) ev B/A || 44496.3-44695.1 [leg] 1.75s: touch 4h 25% (vol 30%) 24h 66%; hold 55% (null 57%) ev B/A
```

**Reading the example.**
- **Above.** The prior-day high merged with the 46,000 round number (+0.25 %) will very likely be visited within 4 h (88 %). If it is, it is a coin flip whether price backs off 1 σ or runs 1 σ through.
- **Below.** 45,000 is 1.26 σ away: 40 % within 4 h, 76 % within 24 h. In every case the vol model alone says about the same.

**Proposal for `desk/snapshot.py`** (not wired; for the desk owner).
1. In `digest_geometry`, after each token's `up: … || dn: …` line, append `card_lines(zone_card(sym, as_of))[1:]` for the geometry tokens already selected.
2. Put the card dict under a `zones` key of the token's geometry.json block.
3. Change the header note to: "zones carry odds (SRZ card): touch ≈ vol model; zones break slightly more than random prices (R-PX-4, H-SRZ-3 A); no zone is a bias by itself".
4. Cost: about 2-3 s per token (one lake read plus a 400-day `market_frame`). The snapshot can reuse the frame it already builds.

## 5. Forward evidence for the bias ledger

`srz.forward` builds the rows; it does not write them.
- `emit(symbol, as_of)` returns one row per (origin hour, symbol, side, rank).
- `resolve(row, as_of)` fills in `outcome`.
- `summarize(rows, as_of)` produces entries in the format of the ledger's forward-test items (`data/research/forward_tests/status.json` → `tests[]`): `hypothesis, registered, forward_from, need, unit, criterion, n, n_obs, est, t, se, interim_sign, verdict, status, as_of`, plus `z_claim` = t oriented by the registered sign. `biases.py` turns these into z items with weight 0.5 × min(1, n / need).

**Row schema `srz.forward.v1`.**

```
row_id        "<SYM>|<origin ISO>|<above|below>|<rank>"
symbol, origin_ts (decision time = open of the hour), emitted_ts, side, rank, model_version ("srz-card-v1")
context       {price, sigma_1h, v0_vol, cell}
zone          {lo, hi, kinds, groups, confluence, d_sigma, width_sigma, age_h, prior_tests}
pred          {p_touch_4h, p_touch_24h, p_touch_vol_ref_4h, p_touch_vol_ref_24h, p_hold, p_null}
biases        hypothesis ids the row is evidence for (H-SRZ-2 only when confluence >= 2)
resolve_after {touch_4h, touch_24h, hold}
outcome       null until resolved; then {touch_4h, touch_24h, touch_hour, hold_break?, resolved_ts,
               scores: {dll_4h, dll_24h, y24_minus_ref, hold_minus_null?, hold_minus_model?}}
```

**Claim per score.**

| hypothesis | score | claim |
|---|---|---|
| H-SRZ-1 | mean(dll_4h, dll_24h) | > 0 |
| H-SRZ-2 | y24_minus_ref | > 0 |
| H-SRZ-3 | hold_minus_null | < 0 |

Daily means are tested with NW t; forward_from is 2026-12-07; need is 60 days.

**Limitation.** The lake has no Bybit 1m bars, so `resolve` fills `hold_break` only when a 1m source is in the lake. Forward hold/break needs `flow_1m` or the IX 1m files wired into `resolve`. That is a small follow-up, and it is also what H-SRZ-F1 (flow imbalance into the zone, forward only) needs.

**Suggested `research/bias_links.yaml` entries** (not added).

| hypothesis | rule | sign |
|---|---|---|
| H-SRZ-3 | R-PX-4 | +1 |
| H-SRZ-2 | R-GEO-2 | −1 |
| H-SRZ-4 | R-GEO-2 | −1 |

## 6. Files and process

**Code and data.**
- Code: `src/ai_trader/research/srz/{zones,build,outcomes,fit,card,forward}.py`.
- Outputs in `data/research/srz/out/`:
  - `stageA.json`, `stageB.json`;
  - `lens_touch_{is,ho}.parquet`, `lens_hold_{is,ho}.parquet`;
  - `card_v1.json`, `card_holdout_check.json`, `stageB_tfit.json`.
- Rows `rows_{is,ho}/`, events `events_{is,ho}/`; about 0.25 GB in total.

**Holdout access.** Logged in `data/research/fpt/sealed/holdout_access.jsonl`: zone rows, IX 1m events, the stage-B read, and the card calibration check. The last was logged late, noted in its line.

**Not touched.** No flow_3s / flow_1m data. No desk, live or risk code. No SPYUSDT.

**Compute.**
- Zone rows: about 5 CPU-min per token × 23.
- Events: 10 s per token.
- Stage A: about 8 min.
- Three memory-cap failures (float64 temporaries) were fixed by float32 in-place standardisation, chunked p_base and a 35 % origin subsample for the card fit.

**Rules.** No rule was changed. Suggested updates for the rules owner:
- R-PX-4 gains a holdout-confirmed zone version (H-SRZ-3).
- A new avoid-rule candidate: "confluence / first-test / speed do not make a zone hold; do not size or fade on them" (H-SRZ-4/5 contradict in-sample).
