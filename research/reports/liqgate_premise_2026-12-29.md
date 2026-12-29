# LIQGATE premise step D-LIQGATE-P (2026-12-29)

**What this is.** Charter v3 PS-1 step for programme LIQGATE (IDEATION-9 2026-12-29i, section 6: REP-WS05-10-NP primary; AUD-D3LIQ-DECAY, TRT-LQBURST, TRT-LQELAST, MEC-LQ-LAG). It is committed before the registration commit.

- Counts, mechanics, comparators and reproductions only.
- No outcome statistic of a registered target was computed. In the units step the jump column, the cluster USD and the print lags were never read for a target's windows, bins or coins.
- Code: `src/ai_trader/research/liqgate/` (common, data, np_, decay, traits, lag, premise, run, record, later). Tests: `tests/test_liqgate.py` (11, offline, pass).
- Outputs: `data/research/liqgate/premise_<part>.json` (git-ignored). Every part has `all_pass: true`.
- Every job ran through the governor (light slot, 1,500 MB, 1 thread). Nothing was downloaded. Config, the lake, the live gate, desk loops and crates are untouched. The pinned functions (`regimes.label`, research.biases, sigma_shadow.realised, scripts/meta_study.py) were not touched.
- Reads end at AS_OF = 2026-12-29 00:00 UTC.

## (a) The comparator: the live liquidation term

All references are to `src/ai_trader/live/gates.py` at origin c4c86c7.

| what | where | value |
|---|---|---|
| pooled gamma | :79 `LIQ_GAMMA` | 0.005973 per minute (= liq.json `gamma_liq`) |
| half-life | :80 | 30.83 min (= liq.json) |
| ratio one minute after a cluster minute | :81 | 3.045 |
| 1m baseline | :82 `LIQ_BASE_1M` | gamma / (3.045 - 1) = 0.00292 |
| THRESHOLD | :26 (doc), :83 | 1.5429 = liq.json `excess_ratio_at_lag["60"]` |
| the term in the ratio | :257 `le = LIQ_GAMMA * liq_l / LIQ_BASE_1M` | added to release + self / mu |
| coverage doc (non-pool coins become proxies) | :33-36 | |
| proxy entries | :543-553 | `source=f"proxy:{PROXY}+own_liq"`: BTC's release + self state, the coin's own L |
| proxy flags only in the last 7 h | :521 | `score_from_min=end_min - 420` |

- The gate's term reproduces WS05's whole hazard table at lags 1, 5, 15, 30, 60, 90 and 120 min (1e-9).
- **What the gate implies for one lone cluster minute** (no self or release excess): a mean hazard ratio of **2.14 over (0, 60]**, 2.76 over (0, 15] and 1.93 over (15, 60].
- **Proxy and non-pool coins.** The term is the same pooled gamma for every coin. A non-pool coin with a cluster minute in the last 7 h gets BTC's self / release ratio plus its own liquidation term. With no cluster minute, the Rust engine falls back to BTCUSDT (D3X verified this path).

## (b) Reproductions

| source | published | reproduced | check |
|---|---|---|---|
| **H-WS05-10** (WS05 pool event study, 1m LM jumps, matched cell, 760 episodes) | RR by lag bin 14.45 / 5.56 / 6.96 / 6.31 / 4.69 / 1.88 with CIs | identical (1e-9), obs and exp identical; (0, 60] pooled = **7.08** | frozen `ws05_tails.pool_minutes` / `episodes` and stage_liq's block copied verbatim |
| **H-AUD-D3** (GATEAUD) | R_el A 3.7409 [lb 1.5255], B 2.0032 [1.3919]; 15,281 / 20,295 elevated bins; 210 / 186 jumps; calibration 0.725 / 0.484 | identical | `gateaud.run.compute_d3` |
| GATEAUD's liquidation-dominated elevated bins (descriptive) | 4.0x / 1.6x mu | 4.013 (8,054 bins, 123 jumps) / 1.576 (11,137 bins, 80 jumps) | same run |
| **H-REP-D3PX-BN** (D3X) | R_el 2.61 / 2.48, CAL 0.48 / 0.44, RR 2.66 / 1.97 | 2.6055 / 2.4814, 0.477 / 0.441, 2.657 / 1.969 (1e-9 against res_d3x.json) | `d3x.run.seg_block` on D3X's frozen day sums |
| D3X descriptive: coin's own state vs BTC's | own-elevated-only 4.94 / 5.56; BTC-elevated-only 1.45 / 1.48 | identical | same |

GATEAUD's replay read 294,721 pool prints and dropped 1,047 known more than 60 s after their minute. The median print lag was 0.0 s. That is disclosed as seen.

## (c) Coverage, the units and the mechanics

**The coverage rule (registered).**
- A (symbol, minute) is *covered* iff:
  - the symbol has a flow_1m row in that minute (the collector was up and subscribed), **and**
  - at least one liquidation print on any symbol falls in that UTC hour.
- Uncovered minutes are **unknown, never zero**:
  - the R-FLOW-2 detector (`gates.liquidation_flags`, the live function) sees them as null;
  - every liquidation sum runs over covered minutes only.

**Counts (2026-11-08 00:00 to 12-29 00:00 UTC):**

| | Part A (November) | Part B (December) | total |
|---|---|---|---|
| hours | 552 | 672 | 1,224 |
| hours with no print on any symbol | **250** | **85** | **335** (the brief's number, exact) |
| of which the flow collector was alive (discordant) | 26 | 7 | 33 |
| hours with prints but no flow row | 0 | 0 | 0 |
| covered minutes, share of the part | 49.5 % | 86.3 % | |
| prints (deduplicated, covered or not) | 154,287 | 329,547 | 483,834 |
| R-FLOW-2 cluster minutes, pool / non-pool | 1,536 / 1,975 | 2,653 / 4,545 | 10,709 |
| non-pool symbols with a cluster minute | 64 | 161 | |

- The 33 discordant hours have flow but no print. They are treated as missing under the rule. That is conservative: a quiet hour with 104-238 symbols subscribed is rare.
- **Raw rows vs deduplicated prints.** The lake holds 631,508 rows in the window (637,939 in all) against 483,834 distinct prints by primary key. The ideation's 636,853 counted rows, not prints. Duplicate ingestions carry later known_ts; the earliest is kept.
- 0 prints have known_ts < event_ts; 0 have known_ts > AS_OF.
- **The flow universe.** 104 symbols from 2026-11-08 (50 at 00:00, the rest by 21:55). 134 more from 2026-12-05 12:15. So November holds 81 non-pool coins and December 215.
- Cluster detection used the full 11-08 to 12-28 history. The trailing q99 needs 24 h of warm-up, so the first flags fall on 11-09. Statistics are then split by part (protocol 3b).

**Units after the coverage rule (no outcomes):**

| id | unit | Part A | Part B | power (pre-stated effect; design effect 3.0 / 7.9) |
|---|---|---|---|---|
| H-REP-WS05-10-NP | non-pool episodes (>= 3 per symbol and part, >= 1 valid window bin) | 1,151 events, 55 coins, 19 days; sum mu 51.7 | 3,020 events, 116 coins, 27 days; sum mu 135.4 | RR 2.0: 0.89 / 0.55 (A), 1.00 / 0.89 (B) |
| -NP-BTC | the same events on BTC-matched cells | 1,151 (BTC-elevated share of window bins 46 %) | 3,020 (27 %) | RR 1.5: 0.52 / 0.27 (A), 0.86 / 0.51 (B) |
| pool comparator (descriptive) | pool episodes | 863 events, 23 coins | 1,781 events | — |
| H-AUD-D3LIQ-DECAY | liq-dominated bins, (0, 60] (parts 11-27..12-12 / 12-13..12-28) | 6,303 bins, 14 days, sum lambda 81.5 | 9,149 bins, 16 days, sum lambda 138.0 | C 0.6: 0.66 / 0.35 (A), 0.85 / 0.50 (B) |
| H-TRT-LQBURST | coins (>= 100 prints, >= 3 cluster minutes, each part) | 75 coins (52 non-pool) | | rho 0.3: 0.83; rho 0.2: 0.52 |
| H-TRT-LQELAST | coins (lake OI 4h; >= 10 bars with >= 120 covered minutes, >= 20 prints, each part) | 47 of 92 | | rho 0.3: 0.65; rho 0.2: 0.38 |
| H-MEC-LQ-LAG | covered prints, cluster / other | 79,668 / 74,619; 22 days | 154,342 / 175,205; 28 days | count-based, high |

- Power uses sum mu (the gate's own baseline, not the jumps) as the expected count. The SE of the log ratio is sqrt(DE / E), with REPL-2's design effects for 5m jump ratios (3.0 central, 7.9 pessimistic).
- The DECAY sample is 100 % elevated in (0, 60]. The rule "liq >= 0.5 x (ratio - 1)" then means the term alone already puts the bin over the threshold.

**Weighting (fixed here):**
- NP and DECAY: pooled ratios, sum obs / sum exp. Events and bins are weighted by their expected count. The coin-equal-weighted RR is reported as descriptive.
- Traits: one coin = one unit.
- LAG: one print = one unit.
- Inference: UTC-day clusters everywhere, because cascades are cross-coin and same-day. These are harsher than the ideation's symbol-day clusters.

## (b) PS-1 proxy check: flow_1m jumps for flow_3s jumps

On the 23 pool coins, compare 5m LM jump flags from flow_1m (a present row counts as a valid minute) with those from the gate's own cache (flow_3s, n3 >= 17):

| | bins valid in both | jumps (cache / flow_1m / both) | Dice | kappa |
|---|---|---|---|---|
| all | 223,804 | 1,333 / 1,325 / 1,310 | **0.986** | 0.986 |
| Part A | 68,009 | 531 / 526 / 521 | 0.986 | 0.986 |
| Part B | 155,795 | 802 / 799 / 789 | 0.986 | 0.986 |

The registered rule was Dice >= 0.9, else read flow_3s from the archive per day. It passes, so flow_1m is used for the non-pool jumps. This is a whole-sample flag comparison, not conditioned on any cluster window.

## PIT and metric sanity

- **PIT, 18 / 18 checks.**
  - Cluster minutes recomputed on data truncated at three cuts (11-20 12:00, 12-10 08:00, 12-24 16:00) equal the full run's before each cut. Symbols: ZEC and STRK (the two non-pool coins with the most clusters) and SOL.
  - The same holds for the 5m jump flags, mu and sigma.
- **Sanity, 13 / 13 checks.**
  - An empty event set gives no ratio and no pass.
  - A zero numerator gives no analytic p.
  - Episode merging works.
  - The partial Spearman: recovers a signal, does not flag noise, and refuses n < 8.
  - p90 is floored at one 50 ms cell, and overflow is capped.
  - A synthetic lag case passes at the expected ratio.
  - CS with zero USD stays finite.
  - Zero denominators and an empty bootstrap are handled.
  - The gate's implied ratio at lag 1 equals 3.045.

## Deviations from the ideation (decided here, before registration)

1. **Parts.** The brief asks for an internal Nov / Dec split, which every id uses except H-AUD-D3LIQ-DECAY. November before 11-27 is the gate's own liquidation fit window, so DECAY keeps GATEAUD's post-fit parts (11-27..12-12 / 12-13..12-28). That way its totals decompose H-AUD-D3 exactly.
2. **Primary episodes and lags.** These follow WS05's stage_liq: cluster minutes merged within 10 min, and windows counted from the episode's last minute. Jumps are the gate's 5m LM jumps, not WS05's 1m jumps. The pool comparator is rerun on the same code, so the reference is like for like.
3. **A BTC-matched arm (H-REP-WS05-10-NP-BTC) is added.** The decision is "own term vs BTC proxy alone". The primary's matched cell ignores BTC's state, and BTC is elevated in 27-46 % of window bins.
4. **NP contradicts at a margin.** The primary contradicts iff ub95 < 1.25 in a part. The gate implies 2.14 over (0, 60] for one cluster minute.
5. **Inference uses UTC-day clusters, not symbol-day.** D3X and GATEAUD did the same, and cascades are cross-coin.
6. **The LQELAST bar rule was relaxed after the first units pass (counts only).** With ">= 216 of 240 minutes covered", only 28 coins were eligible, because November has 14 covered bars per coin at the median. The rule is now ">= 120 covered minutes, denominator scaled by cov / 240; >= 10 bars, >= 20 prints". That gives 47 coins.
7. **LAG p90s are floored at 0.05 s.** GATEAUD's median lag was 0.0 s, so an unfloored ratio could be infinite.
8. **Ids carry the H- prefix.** Later reads (IP-1, power below 0.8 at the pessimistic design effect, or a short single regime) are registered for NP, DECAY, LQBURST and LQELAST.

## Seen before registering (disclosed)

- The reproduced numbers above, including GATEAUD's liquidation-dominated 4.0x / 1.6x (against mu, not lambda) and D3X's own-state table.
- The IDEATION-9 pilot counts.
- GATEAUD's 0.0 s median print lag.
- Every count in this file.

No RR, C_liq, CS, E or lag quantile was computed on any registered target.
