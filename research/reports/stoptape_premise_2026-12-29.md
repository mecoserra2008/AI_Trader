# STOPTAPE premise step D-STOPTAPE-P (2026-12-29)

**What this is.** Charter v3 PS-1 for programme STOPTAPE (IDEATION-8 `research/ideation/2026-12-29h_candidates.md`, programme 1). It is committed before the registration. It holds counts, mechanics and reproductions only. **No tape slip value, quantile or share of any registered target was computed.** Seen before registering, and disclosed: COSTAUD's published 3 s stop numbers (they are reproduced here), H-WS10-3's published liquid p99s (reproduced here), and the day-bootstrap SE of the 3 s p99 on the exact event set (the pilot, PS-1e).

Code: `src/ai_trader/research/stoptape/` (`common`, `data`, `premise`). Output: `data/research/stoptape/premise.json`. Run under the governor (`--mb 1200 --slots light --threads 1 --name stoptape_premise`). Every gating check passed (`all_pass: true`).

## Plain-language summary

- The comparators reproduce exactly: the live risk numbers (mid 25 bp, illiquid 60 bp, caps USD 100 / 50, MarkPrice trigger), the live max-loss formula on 3 mid-tier live trades, COSTAUD's 3 s p99 per tier, and H-WS10-3's tape p99 per liquid coin (max 17.9 bp).
- **The ideation's mid count was wrong.** MSTAPE's 210,266 mid events include **54,166 TradFi events** (16 stock, ETF and commodity perps). MSTAPE's docstring says TradFi carries tier -1, but COSTAUD's taker file gives TradFi decisions a tier. They are excluded from the mid and illiquid budget tests and become AUD-STOPB-TF's sample.
- **After all exclusions: 155,901 mid events** (November 21,167 on 12 days; December 134,734 on 24 days) and **401,418 illiquid events** (36,608 / 364,810). Nothing empties.
- The November part is thin: 12 days, and one day holds 34 % of its mid events. Its scaled SE is about 6 bp, against about 2.5 bp in December. The pre-fixed rule needs both months, so November's bound will likely decide the budget. The rule is kept as the ideation fixed it (TW-1: nothing is tuned); the pooled 36-day bound is registered as a reported sensitivity only.
- Weighting is fixed now: **per event**, as COSTAUD's H-AUD-SLIPT-S.

## (a) Comparators

| item | live / published value | reproduced | pass |
|---|---|---|---|
| config/risk.yaml live_small tiers | mid stop_slip 25, illiquid 60; caps 100 / 50; stop_trigger_by MarkPrice; max loss USD 2.00 | read directly | yes |
| at-risk live.rs max_loss_usd (port costaud.common.max_loss_usd) | journaled max_loss_usd of live trades | LINKUSDT, DOGEUSDT, XRPUSDT (mid) to < 1e-6 at the trade's first peg price | yes (3 of 3 mid trades) |
| COSTAUD 3 s stop p99 (H-AUD-SLIPT-S descriptive) | liquid 69.2457, mid 84.7814, illiquid 83.6428; n 55,724 / 156,098 / 402,025 | identical (|diff| < 1e-9, same n) | yes |
| H-WS10-3 tape stop p99 (s300, TEST days) | BTC 15.71, ETH 16.72, SOL 17.90, XRP 10.36, DOGE 15.29 | identical to the recorded row | yes |

Some older live trades do not reproduce at the first peg price (BTC 11-15 short and others), because the journal entry moved with later re-pegs. The check needed 3 mid trades and has 3.

## (b) Proxies

- **The tape trigger is a last-price through-print; live stops trigger on MarkPrice.** Handled by the registered mark bracket (1m mark klines; in-minute order unknown, so bounds only).
- **Trigger timing.** On the three largest mid symbol-days (AAVE 12-22, DOGE 12-20, LINK 12-20), every trigger print fell inside its 3 s candle (1st-99th percentile 37-2,956 ms). Over all mid events, 99.29 % fall inside the candle and 0.01 % one candle late.
- **The event set is COSTAUD's.** MSTAPE's crypto events equal COSTAUD's triggered crypto stop rows with a mid / illiquid decision tier, key for key (symbol, i, side, k, j): 156,100 / 402,031, 0 on either side only. COSTAUD's published 156,098 / 402,025 are the rows whose 3 s fill exists.

## (c) Counts and mechanics

**Exclusions, in order (registered as is):**

| step | mid | illiquid |
|---|---|---|
| MSTAPE rows (SPYUSDT already refused at prep) | 210,266 | 489,139 |
| TradFi decisions removed (D-ST-1; AUD-STOPB-TF's sample) | 54,166 | 87,108 |
| other classes | 0 | 0 |
| no through-print found | 199 | 613 |
| S not finite | 0 | 0 |
| **final crypto sample** | **155,901** | **401,418** |

**By part:**

| tier, part | events | days | symbols | symbol-days | distinct trigger seconds | events per day (min / median / max) | largest day share |
|---|---|---|---|---|---|---|---|
| mid, Nov (11-09..11-30) | 21,167 | 12 | 34 | 190 | 8,050 | 70 / 674 / 7,111 | 33.6 % |
| mid, Dec (12-05..12-28) | 134,734 | 24 | 57 | 550 | 44,589 | 1,474 / 5,761 / 8,939 | 6.6 % |
| illiquid, Nov | 36,608 | 12 | 52 | 409 | 12,939 | 79 / 1,727 / 9,326 | 25.5 % |
| illiquid, Dec | 364,810 | 24 | 132 | 1,483 | 103,467 | 5,095 / 16,941 / 23,491 | 6.4 % |

- **D-ST-2.** px_q is NaN (the tier notional not reached within the window) for 2,219 mid and 19,118 illiquid events. worst_3000 exists for every one of them, so S takes the window's worst print there. beyond_0 / 300 / 1000 are never NaN in the final sample.
- **D-ST-4.** Events cluster within seconds (several stop distances and decisions trigger on one print), so the day block is the cluster.
- **D-ST-3** (dump URLs still served) was not run: this programme makes no network calls.
- **Mark bracket sample.** The markk coins with crypto mid events: 17 (TSLA and XAU are TradFi and drop out of the mid test). 78,680 mid events sit on them; on 67,761 the 1m mark crosses the level in the trigger minute or the next (November 9,628, December 58,133). Illiquid: 14 coins, 71,983 events, 61,389 crossing. COSTAUD's c3 3 s cache (built from the flow_3s archive) covers all 36 event days.
- **AUD-STOPB-TF sample.** 27 TradFi perps (stocks 99,508 events, commodities 25,711, ETFs 15,934). Off US cash hours: mid November 6,692 (11 symbols, 12 days), December 35,867 (16, 24); illiquid 12,695 (22, 12) and 58,507 (27, 24). The test is powered, so no later read is needed.

## (d) Metric sanity (synthetic extremes)

All pass:
- the px_q NaN fallback, the beyond_300 maximum, all-NaN inputs, and the short-side sign;
- the budget rule at a grid edge, above the grid and with a missing part, and the mark step-up, including the step from 60 to "above the grid";
- empty and single-day samples for the Woodruff and bootstrap functions;
- the bootstrap p floor (1/2001);
- the direction of the analytic p.

## (e) Power from the pilot (the 3 s statistic on the exact event set)

Day-bootstrap SE of the 3 s p99 (500 draws), scaled by 1 / 2.8 for the tape. MDE = 2.49 x the scaled SE.

| tier, part | paired events | days | SE of the 3 s p99 | scaled SE | MDE |
|---|---|---|---|---|---|
| mid, Nov | 21,165 | 12 | 17.3 | 6.2 | 15.4 |
| mid, Dec | 134,734 | 24 | 7.1 | 2.5 | 6.3 |
| illiquid, Nov | 36,607 | 12 | 12.8 | 4.6 | 11.4 |
| illiquid, Dec | 364,805 | 24 | 8.5 | 3.0 | 7.5 |

**What this means.** At COSTAUD's calibrated 31 bp, December alone would reject p99 <= 25, but November would not (MDE 15 bp). AUD-STOPB-MID's hypothesis test ("p99 > 25 in both parts") has power of about 0.2 overall (about 0.78 in December times about 0.25 in November). The budget rule is not a test of H0: it reads the two upper bounds. With a November bound roughly 10 bp above its point estimate, a true p99 near 30 bp would most likely pick 45, not 35. This is disclosed before registration. The rule is not changed.

## Decisions fixed here (carried into the registration)

1. Sample: crypto decisions only; TradFi to AUD-STOPB-TF; found = false and non-finite S dropped (counts above).
2. Weighting: per event; quantiles pooled within a part.
3. Cluster: the trigger day (UTC); a 36-day block bootstrap, with days resampled within each part (12 in November, 24 in December), 2,000 draws, seed 20261229.
4. The analytic companion: a Woodruff order-statistic bound and a t(G - 1) p on the day-clustered (CR1) share below the threshold, with the share's SE floored at the iid binomial SE.
5. The mark bracket runs on the 17 mid / 14 illiquid markk crypto coins. Its upper bracket reads COSTAUD's c3 3 s lows / highs (the flow_3s archive's last price) and depths.
