# ALTD2 premise (D-ALTD2-P): Binance 1m coverage of the FOMC windows for an alt basket, D2FINE reproduced, and the null behaviour of the registered rule

2027-01-01. IDEATION-20 (2026-12-30i, d560ecc) programme 4, charter v4. Code `src/ai_trader/research/altd2/` (common, data, stats, premise, run, later, record), outputs `data/research/altd2/premise*.json`, tests `tests/test_altd2.py` (9, offline, pass). Every job ran under the governor (light slot, 1,000 MB, 1 thread); the 1m files were read one symbol-year at a time. **34 / 34 checks pass (all_pass True).** This premise is committed alone, before registration and before any ALTD2 statistic.

No target value was read. Every FOMC-date value of the windows PC (+30 .. +60 min), A (+60 .. +90) and B (+90 .. +120) of every alt unit (basket columns, single coins, ETH) was replaced by a sentinel (validity kept, value never read). RB-1 read BTC's FOMC-day A and B: on Bybit 5m this is D2FINE's seen result rebuilt from frozen code; on Binance 1m it is the venue check the ideation asked for (pooled only, disclosed as seen).

## 1. Data, hashes and coverage (step a)

- **Source.** data/research/relx/binance_klines_1m: 180 symbols, 532 symbol-year files (manifest sha256[:16] 881f3f82bbb8ca67 over the per-file hashes), 2021-01-01 .. 2026-12-27 / 28 (164 files end 12-28, 14 end 12-27; one symbol ended 2026-07-23). REPL-2's frozen filler rule drops 7.24 M rows in 154 symbol-years (flat zero-trade runs of 30+ minutes and post-delisting tails).
- **The ideation's data row was wrong in two places (disclosed; design fixed before registration).**
  - The Binance files no longer end 2026-12-19: they have been appended to 12-27 / 28, so they cover all four holdout meetings (2026-07-29, 09-16, 10-28, 12-09).
  - `data/research/ix/raw/k1m` is not Binance: it holds **Bybit** public v5 linear 1m klines (198 symbols, 2026-06-01 .. 2026-12-05 16:59 UTC), so it covers 3 of the 4 holdout meetings, on another venue.
  - Consequence: the holdout is read from the same Binance files as the in-sample period (4 meetings). The Bybit file becomes a descriptive venue arm over its 3 meetings (194 / 195 / 196 alts with full windows).
- **Calendar.** 48 FOMC rows, all at 14:00 ET: 16 / 12 / 16 in E1 (2021-22) / E2 (2023-24H1) / E3 (2024H2-26H1), 4 in HO (2026H2), as the ideation says.
- **Pilot counts reproduced, with one correction (check amended before registration, disclosed).** Symbols with a full +60 .. +180 window (at least 118 of 120 1m rows, raw) at every meeting: 26 / 38 / 55; at 75 % or more of meetings: 30 / 41 / 83. The ideation printed 26 / 38 / 57 and 30 / 41 / 85. **Its counts include BTCUSDT and ETHUSDT.** E1 and E2 match exactly. E3 is 2 short in both rows. Coverage is all or nothing (0 or 120 rows at every meeting), so no threshold explains the gap; it is not traced. The check asks for E1 / E2 exact and E3 within 2. BTC and ETH are full at all 16 / 12 / 16 / 4 meetings.
- **The registered basket (alts only, rows kept after the filler rule, full window at 75 % or more of the segment's meetings): 27 / 39 / 77 members, HO 163.** The ideation's "30 / 41 / 85 symbols" counted the two majors. The 100 % arm has 24 / 36 / 51 / 161 members. The filler rule removes ICP from E1 and BNX, FTM, LIT and VINE from E3, against the raw count.
- **Meetings with a B pair: E1 14 of 16, E2 12 of 12, E3 16 of 16 (42 IS; the ideation said 44), HO 4 of 4.** 2021-01-27 and 2021-03-17 fail D2GATE's frozen matching: their 8 event-free baseline Wednesdays reach into December 2020, before the files start. PC and A have the same meeting counts. Every pair's baselines are complete (8 of 8). The smallest number of members with a full B window at any meeting is 23 (E1), 36, 52 and 160. The placebo pool has 72 months, with a median of 15 event-free Tuesday .. Friday days per month.
- **Warm-up amended before registration (disclosed).** A coin enters the basket 30 days after its first kept 1m row (new listings are wild). The first run also applied this to the 32 coins whose files start on 2021-01-01, which is the file's start and not a listing. That left the basket empty on 2021-01-27 and removed most of 2021-03-17's baselines. The rule now exempts coins whose first row falls on the grid's first day (D2FINE: "no warm-up, the file start is not a listing"). Step a was rerun; 42 is the count after the fix.

## 2. RB-1 (step b)

- **D2FINE's MEC-D2FOMC-5M rebuilt from frozen d2fine code** on the lake's Bybit BTCUSDT 5m bars: RR_A 2.7215, RR_B 2.3409 over 49 meetings, equal to the stored res.json to 1e-9 (2.721 / 2.341).
- **Venue check (BTC, same matching and cap, the 42 IS meetings both venues carry):**
  - Binance 1m gives A 2.76 and B 2.56; Bybit 5m gives 2.85 and 2.58 on the same meetings. This is a venue variant of a seen number and is disclosed.
  - On 2,049 non-FOMC days, the square-root window RVs of the two venues correlate 0.997 (A) and 0.998 (B); the median RV ratio is 0.99.
  - At this horizon the venue offset is negligible.

## 3. PS-1(d): the registered rule on nulls with the real design (step c)

**Design.** Every meeting is replaced by a random event-free Tuesday .. Friday of its calendar month (relgap.placebo) with its own 8 matched days, using its own segment's basket column. This keeps the real calendar, the basket composition, the fat tails, the intraday profile and the vol state. A multiplier c scales the placebo-day B value before the 50x cap. There are 1,000 reference draws at c = 1.2 and 1,000 tested draws per c.

**Rule.** It is the ideation's rule in its placebo-calibrated form:
- supports iff RR_B > 1.2, p = P(ref(1.2) >= RR_B) < 0.05, and no IS era's RR_B is below that era's placebo q05 at 1.2;
- contradicts iff RR_B < 1.2 and P(ref(1.2) <= RR_B) < 0.05;
- inconclusive otherwise, or with fewer than 30 IS meetings.

| c injected on B | IS pass | pass without era clause | era clause fails | IS contradict | placebo median RR | HO pass (4) | later proxy pass (8) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.008 | 0.008 | 0.305 | 0.179 | 0.90 | 0.021 | 0.026 |
| 1.2 | **0.046** | 0.047 | 0.125 | **0.049** | 1.08 | 0.054 | 0.057 |
| 1.5 | 0.227 | 0.227 | 0.028 | 0.002 | 1.33 | 0.123 | 0.097 |
| 2.0 | **0.666** | 0.666 | 0.000 | 0.000 | 1.75 | 0.239 | 0.206 |
| 2.5 | 0.913 | 0.913 | 0.000 | 0.000 | 2.16 | 0.368 | 0.325 |
| 3.0 | 0.987 | 0.987 | 0.000 | 0.000 | 2.56 | 0.494 | 0.450 |

- **Size is right at both boundaries:** 0.046 for passes and 0.049 for contradictions at c = 1.2 (band 0.07). There is no miscalibration to fix.
- **Thresholds:** a pass needs RR_B above 1.598; a contradiction needs it below 0.731. An era fails below 0.53 / 0.50 / 0.64 (E1 / E2 / E3).
- **The era clause almost never binds when the pooled clause passes** (pass 0.046 vs 0.047 at the boundary; identical from c 1.5).
- **The contradiction side is weak:** 0.18 even when the alts carry no excess at all (c = 1). "Over by +90" can barely be shown on 42 meetings.
- The capped ratio of sums reads below its multiplier (0.90 at c = 1), as D2FINE's did. The calibration uses the same design, so size is unaffected.
- **Power (IP-1):** IS 0.23 / 0.67 / 0.91 at c 1.5 / 2 / 2.5. The ideation placed power at 0.45. The basket is much better powered than BTC alone, where D2FINE's B clause had 0.19 at (2, 1).
- The A arm's calibrated reference (same draws) passes 0.040 at 1.2 and 0.567 at 2.
- **The holdout has 4 meetings and power 0.24 at c = 2 (below 0.5), so under IP-1 a later read is registered:** MEC-D2FOMC-ALT1M-L, on the 2027 meetings. Its proxy (the 8 meetings 2025-07 .. 2026-06) has power 0.21 at c = 2 and 0.45 at c = 3. It needs the Binance 1m files appended through 2027-12-31, a user decision (ideation data gap 3); nothing was downloaded.

## 4. Code checks and pins (step e)

Synthetic checks cover:
- 1m -> 5m bar returns, with a missing minute invalidating only its bar, and kept vs raw coverage;
- the basket's equal-weight mean, warm-up and half-members rule;
- window RV validity;
- the decision rule's five outcomes (pass, era block, contradiction, mid, too few meetings);
- the segment-column selector inside relgap.data.pairs_matrix;
- eras, and 14:00 ET across DST.

Eight sha256 pins of the later read's code are frozen in altd2.later.PINS: altd2 common / data / stats; relgap data / placebo / common; d2gate common; repl2 common. The relgap and d2gate pins equal D2FINE's, so the frozen parents are unchanged.

## 5. Checks

All 34 pass:
- **a:** fomc_all_1400_et, meetings_16_12_16_4, pilot_all_26_38_57 (amended), pilot_75_30_41_85 (amended), majors_full_every_is_meeting, basket_min_25_per_segment, IS_reach_min, HO_reach_min, masked.
- **b:** rb1_d2fine_rr_a, rb1_d2fine_rr_b, rb1_venue_corr_A_gt_0.9, rb1_venue_corr_B_gt_0.9.
- **c:** size_pass_null_1, size_pass_boundary_1.2, size_contradict_boundary_1.2, contradict_none_at_2.
- **e:** the 17 code checks listed in premise_e.json, including pins_frozen_match.

## 6. Design consequences for registration

- **Primary.** The pooled IS RR_B of the equal-weight alt basket:
  - the registered variance is 5m realised variance (sum of squared 5m log returns, every bar valid);
  - pairs use D2GATE's matching, RELGAP's pair rule and the 50x cap on the 56-day trailing median (FOMC dates left out);
  - each meeting uses its own segment's basket column;
  - 42 IS meetings, eras reported; HO 4 meetings.
- **Decision.** The rule in section 3, with 2,000 reference draws in the registered run.
- **Arms (no verdict weight):**
  - A (+60 .. +90), with its calibrated p at 1.2;
  - the press-conference half hour PC (+30 .. +60);
  - B uncapped;
  - the 100 % coverage basket;
  - ETH alone (B and A);
  - a coin-panel ratio of sums (D2SCOPE-style pooling over the basket's members; added because 'equal-weight basket' could also be read that way);
  - the Bybit ix venue arm over 3 HO meetings;
  - per-meeting ratios, leave-one-meeting-out, the share of meetings above 1.
- **Dropped as claims, as the ideation says:** +120 .. +180 and the CPI / NFP release half hour. Both were seen at 1h (D2SCOPE's 16:00 ET bar, RELGAP), so neither is computed.
- **Data caveats.**
  - The symbol list is relx's 180 Bybit-mapped perps (survivorship: a current list, though delisted coins such as FTM, EOS and BNX appear).
  - Binance, not Bybit.
  - 2024-11-07 was a Thursday.
- **Runs (disclosed).** Step a ran first with the original warm-up and pilot checks (7 / 12 then); it was rerun after both amendments. Step b ran before the warm-up edit and again after it, with identical numbers (b does not use warm-up). Steps c and e ran on the final code.
- Nothing was downloaded. No lake, config, crate, gate, engine or desk file was touched, and no process was started or stopped.
