# XVLEG premise D-XVLEG-P (2026-12-30)

Charter v3 PS-1 / RB-1 step for programme XVLEG (IDEATION-12, research/ideation/2026-12-30a_candidates.md sections 6.1, 6.6, 6.11 and 6.18; launch table section 8, item 4). It was run and committed before the registration. It covers reproductions, counts, coverage, mechanics and pilots. No statistic on an XVLEG target was computed or printed: no perp leg of an H-RV4 spike at its own anchors, no consensus-relative markout or deferral saving of a decision inside a spike window, and no A-to-B correlation of TradFi basis centres.

Code: `src/ai_trader/research/xvleg/` (common, premise, legs3s, entry, basisctr, record, later; frozen here). Tests: `tests/test_xvleg.py` (14, offline, pass). Every job ran under the governor (`--mb 1200 --slots light --threads 1 --name xvleg`). Read time: 2026-12-29 20:00 UTC (MICROREP's data cut; lake reads as of that time). Outputs: `data/research/xvleg/` (premise.json, event_prices.parquet sha256 9c15719c...5470). The lake's flow_3s was read one UTC day at a time through `Lake.read_asof`. Nothing was downloaded; nothing was written to the lake, the archive, UNTESTED-2's, MICROREP's, XVBASIS's or COSTAUD's folders.

The other agent running IDEATION-12's exact checks computes D-XV-COINC and D-XS-CTRFLAG, and LATEREAD2 registers MEC-RV4-LEG-L and TRT-BASISCTR-L. This premise computed its own copy of D-XV-COINC (section c), because its materiality decides MEC-XV-ENTRY and MON-XV-NOCHASE. It registers neither of the other agent's ids.

## RB-1: the parents' published numbers, rebuilt with their own code

| check | rebuilt | published | pass |
|---|---|---|---|
| H-RV4 events: frozen `untested2.flow3s.rv4` re-run on UNTESTED-2's 3 s cache, writes redirected (source sha256 412f0079..., equal to MICROREP's record) | 5,142 events, equal row for row to rv4_events.parquet | 5,142 | yes |
| H-RV4 per part (median over pairs, t, events) | A 0.848744, t 15.61, 991; B 0.884095, t 17.35, 4,151 | origin's H-RV4 row, identical | yes |
| three H-RV4 pair-days re-derived from the lake's flow_3s (Lake.read_asof, one day at a time; H-RV4's event loop port) | LINK 11-15: 13 events; BNB 12-25: 14; XAUT 12-16: 9; z, R and exc equal | the stored events of those pair-days | yes |
| MEC-RV4-LEG's Bybit-spot venue row (`xvbasis.legs._seg` on leg_events, same seed) | A 7.2946 bp (90 % 4.13 .. 11.89; 1,188 spikes), B 3.6304 bp (3.31 .. 3.96; 1,874); p and analytic p equal | res_leg.json | yes |
| REP-RV4-XV7 spike file | 18,438 spikes (15,326 on the six XV7 venues) | 18,438 | yes |
| the parent's closure identity on the lake prices: sign(exc) x 1e4 (b_t - b_t+60) = R x \|exc\| | every one of 5,142 events, max difference 1.4e-14 bp | H-RV4's R and exc | yes |

## Mechanics found (disclosed before registering)

- **The ideation's perp leg is mostly the coin's own hourly return.** C_perp = -sign(e0) x 1e4 ln(perp(t + 60) / perp(t)) is the perp's absolute 60-minute move. At placebo anchors (120 minutes before each event, with the event's sign) its event sd is 117 bp (A) / 114 bp (B), the pair-day CR1 SE 4.3 / 2.0 bp, and the power of the registered rule at a true 1.5 bp is 0.08 / 0.13 (joint 0.01). The ideation assumed an event sd of about 8 bp. This repeats IDEATION-11's MEC-RV4-LEG sizing error, which XVBASIS's premise found.
- **The reference.** The 13 off-tape pairs have no xvenue consensus. RELX's stored Binance USDT-M 1m klines cover 18 of the 20 pairs (all but BEAM and XAUT). The registration therefore states the primary on a **Binance-relative perp leg**: from tau0 (the first minute boundary at or after the event candle's close) to tau0 + 60 min, C_perp_rel = -sign(exc) x (1e4 dln perp_Bybit - 1e4 dln perp_Binance). The Binance close at T is the close of the kline that opens at T - 1 min, and the Bybit mid at T is the 3 s candle that ends at T, so both legs span the same interval. The spot's relative leg adds up with it to the basis closure over [tau0, tau0 + 60]. On placebo anchors its event sd is 8.3 / 3.7 bp and its SE 0.30 / 0.058 bp.
- **What the relative leg measures.** It is the Bybit perp's give-back relative to the most liquid other perp. If every perp is rich against spot and they revert together, the relative leg attributes that reversion to the spot. The absolute legs (from t, and from tau0) are reported as arms.
- **Proxy rule for the reference (PS-1 b, fixed before the check).** The rule: at placebo anchors, the Binance and Bybit 60-minute moves over the same interval must have Pearson >= 0.95 and median |diff| <= 5 bp in each part. Result: Pearson 0.9975 (A, 767) / 0.9995 (B, 3,811), median |diff| 1.21 / 1.26 bp, mean diff -0.59 / -0.12 bp: **pass**. Per pair the Pearson is 0.9978-0.9998; TRUMP has the widest median |diff| (7.2 bp; tick 13 bp).
- **Minute alignment.** tau0 is at most 57 s after the event candle closes. The closure in that interval is not in the relative leg. It is reported per part (`closure_pre_tau`), and the absolute 3 s leg from t keeps the ideation's anchor.
- **The flow_1m proxy is not needed.** The 3 s mids exist on all 52 days for every event, so the 3 s leg is primary. The ideation's 1-minute arm and its sign-agreement rule are dropped; the minute clock is used only to align with Binance.
- **Coverage.** Primary-usable events (Binance pair; perp, spot and Binance prices at tau0 and tau0 + 60): A 910 of 991, B 3,875 of 4,151; 18 pairs; 147 / 444 pair-days. Off-tape pairs: 510 / 2,144. Binance prices exist at 93.3 % of event anchors; the missing ones are BEAM and XAUT.
- **Ticks** (lake instruments at the read time; one tick size per perp in the window; tick / median event perp mid): 12 of 20 perps are tick-bound (>= 1 bp): AAVE 1.08, DOGE 2.06, LINK 1.30, NEAR 4.25, PEPE 2.65, PUMP 3.92, SOL 1.68, SUI 1.72, TRUMP 13.3, UNI 2.28, WLD 4.28, XRP 1.28 bp. The 'tick-bound excluded' arm keeps BTC, ETH, HYPE, ENA, BNB and LIT (BEAM and XAUT have no Binance klines).
- **The parent's closure (published R and exc; seen).** Mean |exc| 8.43 / 7.00 bp, median 4.70 / 4.93 bp, mean closure R x |exc| 7.41 / 6.06 bp. A 1 bp perp leg is therefore about a seventh of the mean closure, and S >= 0.25 is the binding bar.
- **Spike windows** (MEC-XV-ENTRY, MON-XV-NOCHASE). A window opens at the spike minute and closes once the spiking venue's gap is under half its spike threshold (at most 60 minutes). Median length 1 minute on every venue except Upbit (2). Capped at 60 minutes: 1.2 % (A) / 0.8 % (B). The window end uses the spiking venue's own path, which is REP-RV4-XV7's published closure.
- **COSTAUD's taker decisions are two-sided** on a 15-minute grid per symbol: 9 of the 11 tape coins (KAVA and SOPH have no taker file). The time and both sides give y_buy = -y_sell. So the 'aligned' arm is the mirror of the adverse rows at the same times, and the outside comparator's coin-day mean is mechanically near 0. The registered cost is still demeaned on it.
- **Tape timing.** A tape minute stamp is the journal poll time floored to the minute. A decision at t reads the minute stamped t - 60 s, the last poll before t.
- **Taker fee.** A deferred taker entry pays the same fee as an immediate one, so MON-XV-NOCHASE's saving is the consensus-relative price change alone.

## D-XV-COINC (premise copy)

| decisions | Part A | Part B |
|---|---|---|
| COSTAUD taker decision-sides (9 coins; t in the tape window, base + 60 inside it) | 17,926 | 34,594 |
| inside an adverse window | 374 (2.09 %; buy 205, sell 169) | 868 (2.51 %; 435 / 433) |
| of which the window venue is Bybit spot, Hyperliquid or Coinbase | 175 | 435 |
| coin-days with an adverse decision | 122 of 179 | 186 of 198 |
| aligned only / outside | 368 / 17,184 | 860 / 32,866 |

- **WS16 entries** (PKTAUD er_trades on the tape coins inside the tape window): 2, both outside a window at the 4h close and at +13 minutes. The ideation's WS16 arm has no sample and is dropped.
- **AI session posting times** (decided_at; timestamps only, Principle 1): 180 times x 11 coins x 2 sides = 3,960 coin-sides, 179 inside an adverse window (4.5 %). KAVA accounts for 69 of them and has no taker file.
- **Overlap with the exact-check agent's D-XV-COINC** (2cbfd3a, which landed while this premise ran). That check counted decisions in a fixed window [spike + 1 min, spike + 60 min]: 82.5 % of taker decision-sides fall within 60 minutes after a spike and 56.5 % after an adverse one. It recommended conditioning on the time since the last adverse spike. The ideation's MEC-XV-ENTRY window is 'spike open and not yet closed', and closes in a median 1 minute, which gives the 2.1-2.5 % above. Both counts are right for their definitions. This programme's count with a 60-minute look-back is 56.1 % (A) / 56.7 % (B) of decision-sides, which agrees with theirs. The registration keeps the ideation's window as the primary and adds a descriptive arm: the cost of every decision by the minutes since the latest adverse spike of its side (0, 1-4, 5-14, 15-59, 0-59). Its decision-side counts are 209 / 931 / 2,320 / 6,603 / 10,063 in A and 351 / 1,584 / 4,222 / 13,471 / 19,628 in B. The arm was added to entry.py before this commit, after only those counts were seen.

## TradFi mark / index (TRT-BASISCTR-TF)

- **Universe.** 341 TradFi linear instruments; 36 have mark 1h bars and 14 have index 1h bars: AAPL, BZ, CL, GOOGL, INTC, MSTR, MU, NVDA, QQQ, SOXL, SPCX, TSLA, XAG, XAU (SPYUSDT excluded, TFRISK). All 14 have more than 100 hours in each part: every symbol has 648 hours in A over [11-05, 12-02) and 648 in B over [12-02, 12-29).
- **Sessions per part** (all symbols): us_cash 1,470 / 1,470 hours, extended 2,394 / 2,436, closed weekday 2,464 / 2,422, weekend 2,744 / 2,744.
- **Join on 3 symbol-days** (AAPL 11-20, XAU 12-10, QQQ 12-22): the mark 1h close at each 4h boundary equals the mark 4h close, mark and index 1h share the same 24 hourly stamps, and known_ts is after close_ts for every bar. **Pass.**
- **Power.** With n = 14 and Fisher SE 1 / sqrt(11), the rule's power is 0.20 / 0.35 / 0.58 / 0.83 at rho 0.5 / 0.6 / 0.7 / 0.8.
- **Seen before:** TRT-BASISCTR's TradFi descriptive Spearman 0.61 on xs.json medians (20 tokens; published).

## Metric sanity (synthetic extremes)

All pass:
- leg signs for perp-rich and perp-cheap spikes, and the closure identity;
- the reference cancels in the relative legs, and a common move of all three prices gives zero legs;
- a missing price gives NaN;
- S is None with no qualifying closure and excludes a closure of exactly 2 bp;
- tau0 on and off minute boundaries;
- a window closes under half the threshold, a missing b keeps it open, and the cap is 60 minutes;
- the adverse side;
- the consensus needs >= 3 venues valid at both times, and the consensus difference has the right sign;
- the power functions are monotone, and an empty sample neither passes nor contradicts.

## Pilots and power (PS-1 e; placebo anchors 120 minutes earlier; SEs only)

| id | pilot | event sd | SE | power |
|---|---|---|---|---|
| REP-RV4-LEG-3S (Binance-relative, 60 min) | 767 / 3,811 placebo events; 141 / 443 pair-days | 8.3 / 3.7 bp | 0.30 / 0.058 bp | at 1.5 bp 0.95 / 1.00 (joint 0.95); at 1.0 bp 0.50 / 0.50 (joint 0.25, by construction of the point condition) |
| the ideation's absolute leg (arm) | 833 / 4,067 | 117 / 114 bp | 4.3 / 2.0 bp | joint 0.01 at 1.5 bp |
| MEC-XV-ENTRY (consensus-relative, 60 min) | adverse decisions shifted 120 min: 323 / 688; 109 / 164 coin-days | 2.6 / 1.8 bp | 0.19 / 0.068 bp | at 2.0 bp 0.996 / 1.00 (joint 0.996; the same at the block-Holm level); at 1.5 bp 0.25 joint |
| MON-XV-NOCHASE (the same deferral lengths) | 323 / 688 | 2.5 / 1.6 bp | 0.12 / 0.065 bp | at 1.5 bp 1.00 joint; at 1.0 bp 0.25 |
| raw (not consensus-relative) markout (arm) | 340 / 842 | 117 / 115 bp | 6.1 / 4.7 bp | none |
| TRT-BASISCTR-TF | n = 14 | | Fisher 0.30 | 0.35 at rho 0.6 (0.20 at the block-Holm level) |

Deferral lengths: median 1 minute (A) and 2 minutes (B); 3.5 % / 11.5 % reach the 15-minute cap.

**IP-1.** The rule, fixed here: a later read is registered with the block iff an id's joint power at the stated effect is below 0.5 at the raw or at the block-Holm level. The candidates are MEC-XV-ENTRY at 2.0 bp and TRT-BASISCTR-TF at rho 0.6, the ideation's IP-1 row.
- MEC-XV-ENTRY: power 0.996, so no later read. The ideation expected one (MEC-XV-ENTRY-L). The consensus-relative markout is much tighter than the ideation assumed: event sd 2-3 bp, against about 5.
- TRT-BASISCTR-TF: power 0.35, so **TRT-BASISCTR-TF-L is registered**. It reads January vs February 2027 on the same 14 symbols, on or after 2027-03-02. Code `xvleg.later`, with the sources of basisctr.hourly, basisctr.trait and spearman_trait sha256-pinned.
- REP-RV4-LEG-3S's later read on the 1-minute tape is LATEREAD2's MEC-RV4-LEG-L (another agent). None is registered here.

## What changes in the registration because of this premise

1. REP-RV4-LEG-3S's primary statistic is the Binance-relative perp leg from tau0 on the 18 pairs with Binance klines. The ideation's absolute leg from the event candle is an arm. BEAM has no reference and is dropped from the primary; XAUT has no reference and is reported on its absolute leg. The off-tape arm has 11 of the 13 pairs.
2. The flow_1m arm and its sign-agreement rule are dropped, because 3 s mids cover every event.
3. MEC-XV-ENTRY's WS16 arm is dropped (2 entries). The aligned arm is reported as the mirror it is.
4. TRT-BASISCTR-TF-L is registered with the block. MEC-XV-ENTRY-L is not.
5. MEC-XV-ENTRY carries a descriptive time-since-adverse-spike arm, which answers the exact-check agent's suggestion.
