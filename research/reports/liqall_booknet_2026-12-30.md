# LIQALL + BOOKNET: stops against isolated liquidation, and book v1c' net of every measured cost (2026-12-30)

**Provenance**
- Programmes LIQALL and BOOKNET are IDEATION-15's exact checks 1-6 ([candidates](../ideation/2026-12-30d_candidates.md), cc10017, section 7).
- Six descriptive D-ids were registered in **6cbc6c6** before any check ran. The block is `research/hypotheses_pending/LIQALL_BOOKNET.yaml`, appended byte for byte to `research/hypotheses.yaml`. Family DESKAUD; prior 0.5 is the schema placeholder; no Sidak, Holm or DSR (descriptive ids carry no trial count).
- Code: `src/ai_trader/research/liqall/` (`common`, `liq`, `booknet`, `risklim`, `record_d`). Outputs: `data/research/liqall/` (0.4 MB, git-ignored). Six result rows (verdict `inconclusive` as the D-id placeholder; the outcome is `metrics.result`, `rate`, `fix_class`).
- Every job ran under the governor (light slot, `--mb 1000`, 1 thread). Every check was run a second time on the committed code; the outputs were identical.
- The three bookv1 frozen specs (34 code hashes) match before and after.
- **Read only.** No engine, risk limit, leverage, kill rule, config, crate, desk loop, live file, bookv1 file or process was touched. Nothing was downloaded and the exchange was never called.
- **No balance, equity, wallet, available or margin amount** appears here, in the outputs or in the rows. The report shows only rates, distances in % of price, counts and flags. The only USD figures are config limits and the instrument catalogue's lot sizes.

## Plain-language summary

**LIQALL (safety).**

1. **If the account were on isolated margin at 10x, one trend stop in seven would sit past the liquidation price.**
   - 671 of the 4,941 WS16 trend trades (13.6 %) have their stop at or beyond the isolated liquidation price. Another 91 sit inside it by less than the tier's stop slip. Together that is 762 (15.4 %) that a fail-closed check would refuse.
   - At 10x the liquidation sits 8.0-9.7 % from entry. WS16 trend stops are 4 sigma_4h: median 5.8 %, p90 10.0 %, max 34.9 %.
   - 489 of the 762 have stops wider than 10 %, which the live engine already refuses (`stop_too_far`). The remaining 273 pass every live check today.
2. **The paper book, the replays and the live trades are mostly safe, because their stops are tight.**
   - AI paper book: 0 of 8 decisions at 5x or at 10x.
   - Replay: 0 of the 591 decisions with an entry and a stop (largest stop 4.6 %).
   - Live: RISKIN's 14-trade table reproduces exactly, with 1 stop beyond liquidation and 1 thin one, both AVAXUSDT.
3. **Under cross margin, which is the likely account mode, nothing is near liquidation.** The configured worst case (400 USD gross, 10 % adverse, plus maintenance margin) is covered by the latest live snapshot's buffer, with or without the user's own positions. That is a flag only; no amount is shown.
4. **The fail-closed check would not cost the trend sleeves anything.**
   - The trades it refuses earned -0.04 R on average, against +0.31 R for the stream. Refusing them raises the R-stream Sharpe: A in-sample 1.10 to 1.14, B in-sample 1.17 to 1.26.
   - The alternative is to lower leverage per trade until the check passes. That refuses nothing and leaves R unchanged. Initial margin rises by a median 1.25x (p90 1.67x).
   - A plain leverage cap of 9 would refuse 477 trades, but only 26 of them pass the 10 % stop cap.
5. **The market-maker configs exit after liquidation, not before, on most symbols.**
   - At the per-symbol inventory cap, the USD-loss exit lies at or beyond isolated liquidation on 116 of the 144 symbol-config pairs of the 20x and 10x configs: mm_illiq20 20/20, mm_multi 49/50, mm_weekend 16/20, mm_weekend_auto 29/30, mm_nvda 1/1. mm_mix20 (actually 10x) and mm_oil_short exit first.
   - In the actual MM runs at 10x, liquidation is closer than the USD exit in 1,054 of 1,709 inventory states.
   - At these sizes an isolated liquidation loses about the position margin, which is less than the USD limit. So the exchange would close the position before the bot does; it would not breach the limit.

**BOOKNET (money).**

6. **Every measured cost composed takes about 0.06 off book v1c''s Sharpe.**
   - v1cP in-sample: 1.391 to 1.324 (-0.067). v1c' replica: 1.242 to 1.179 (-0.063). Holdout -0.07. CAGR falls by about 0.75 points.
   - The crypto cost lines together come to about -0.03. The largest of them is funding priced at the mark (-0.015).
   - The largest single line, -0.038, is the FUT cost x1.5 sensitivity. No FUT cost has been measured; it is an arm.
   - The de-biased expectation becomes **S_d3 net 0.84** (80 % 0.29-1.41), down from 0.90. FcP odds at that net expectation: success 0.32, inconclusive 0.63, contradicts 0.05 (gross: 0.34 / 0.62 / 0.04).
7. **Re-pricing the E[R] gate trade by trade would wreck the trend sleeves.**
   - With measured costs and the flat per-side funding term at PRIOR_NET_R 0.10, the live gate blocks 56 % of entries: every long and 15 % of shorts.
   - The blocked trades earned +0.49 R and the passed ones +0.10 R. The gate would remove the best trades (long trend winners). In-sample Sharpe for spec A goes from 1.10 to 0.06.
   - With measured costs alone it blocks every mid- and illiquid-tier entry (73 %). At 0.081 every arm blocks everything.
8. **The live limits would block about 84 % of the unconstrained trend entries.**
   - The causes are the concurrency limits: 2 positions in one direction and 3 open. On v1c''s own coins it is 47 %.
   - BTC (65) and ETH (23) spec A entries cannot meet USD 2 at the minimum lot.
   - The paper set's cluster cap of 3 blocks 79 %.
   - Effect on the v1c' replica book (first order): in-sample 1.242 to 1.217, holdout 1.486 to 1.276.

## 1. Results table

| id | result | rate | fix_class | the number that matters |
|---|---|---|---|---|
| **D-LIQ-ALL** | descriptive | 671 / 4,941 (13.6 %) WS16 stops beyond isolated liquidation at 10x | user-decision | 762 fail a fail-closed check; 273 of them pass every live check today; paper 0 / 8, replay 0 / 591, live 1 / 14 |
| **D-LIQ-FIX** | descriptive | 762 / 4,941 refused by the fail-closed check | user-decision | refused mean R -0.04; Sharpe A IS +0.04, B IS +0.10; resize-L refuses 0 (margin x1.25 median) |
| **D-MM-LIQ** | descriptive | 116 / 144 pairs (20x / 10x configs) exit at or after liquidation | user-decision | runs at 10x: 1,054 / 1,709 states; mm_oil_short and mm_mix20 exit first |
| **D-V1CP-NETALL** | descriptive | v1c' replica IS Sharpe -0.063 | null (v1cP 2022-26H1 -0.058 > -0.10) | S_d3 net 0.84; FcP success 0.32; high arms -0.105 |
| **D-ER-GATE-NET** | descriptive | 2,761 / 4,941 (56 %) blocked at 0.10 (measured costs + funding) | user-decision | the gate blocks the long winners: blocked +0.49 R vs passed +0.10 R |
| **D-V1CP-RISKLIM** | descriptive | 1,843 / 2,196 (84 %) spec A entries blocked by the live limits | user-decision | the port reproduces every journaled code it can (26 live, 591 replay) |

## 2. LIQALL

### 2.1 D-LIQ-ALL: stop against isolated liquidation

Isolated-margin liquidation is RISKIN's formula, d_liq = 1/L - mmr from entry, with the lowest-tier mmr (riskin.liq.mmr_table). "Beyond" means d_liq - d_stop <= 0. "Thin" means 0 < d_liq - d_stop < the tier stop slip (10 / 25 / 60 bp).

| source | leverage | n | beyond | thin | fail-closed rejects | gap p1 / p5 / p50 (% of price) |
|---|---|---|---|---|---|---|
| WS16 trades (both specs, universe L) | min(10, max) = 10 | 4,941 | **671** | 91 | **762** | -7.3 / -2.7 / +3.2 |
| WS16 trades | 5 (paper exec default) | 4,941 | 21 | 1 | 22 | +2.7 / +7.3 / +13.2 |
| AI paper book | 5 / 10 | 8 | 0 / 0 | 0 / 0 | 0 / 0 | +13.4 (5x) |
| replay decisions with entry and stop | 5 / 10 | 591 | 0 / 0 | 0 / 0 | 0 / 0 | +15.0 (5x), +5.0 (10x) |
| live trades (RISKIN reproduced exactly) | 10 | 14 | **1** | 1 | 2 | -0.5 / -0.4 / +3.9 |

**WS16 at 10x, by group (beyond / n):**

| group | beyond / n |
|---|---|
| sleeve A / B | 323 / 2,196; 348 / 2,745 |
| tier liquid / mid / illiquid | 209 / 1,354; 350 / 2,125; 112 / 1,462 |
| long / short | 260 / 2,374; 411 / 2,567 |
| IS / HO | 649 / 4,597; 22 / 344 |
| 2021 / 2022 / 2023 / 2024 / 2025 / 2026 | 131 / 383; 166 / 884; 34 / 756; 121 / 977; 161 / 990; 57 / 915 |
| most affected symbols | FIL 68, AAVE 64, NEAR 54, ENA 43, LINK 41, UNI 37, LTC 36; BTC 2, ETH 10 |

- **The cause is the stop width.** A 4 sigma_4h stop exceeds the 8-9.7 % liquidation distance whenever 4h vol is above about 2.3 %. That happens in high-vol years and on alts. It is why the paper book's tighter stops (at most 6.1 %) and the replay's (at most 4.6 %) never come close.
- **mmr vintage.** 3,583 WS16 trades predate every LQ2 vintage and take the earliest on disk (2026-11-29 / 12-09). 1,346 use the 0.5 / max-leverage proxy (ATOM, BCH, DOT, ETC, FIL, TRX). The lowest-tier mmr has been stable across the three vintages, so this changes little. Historical tiers may still have differed.
- **Cross-margin arm.** The configured worst case is 3 open positions at 400 USD gross moving 10 % against the account, plus a maintenance margin of up to 2 %: 48 USD from config. The latest live snapshot's buffer (equity minus maintenance margin) covers it, and still covers it with the foreign gross added. Only the flag is recorded.
- **Post hoc, not registered (no verdict depends on it).** On the 1h last-price path, 394 of the 671 beyond trades reach d_liq before their exit (23 of them were winners). Converting them to a full margin loss changes the WS16 stream by -30 R out of +1,557 R (-0.006 R per trade). Under isolated margin the main cost is that the exchange, not the strategy, closes the trade. The P&L effect is small because most of these trades were stop-outs anyway.

### 2.2 D-LIQ-FIX: what the fixes would cost

| rule | refused | refused mean R (R_fund) | R-stream Sharpe A IS / HO | B IS / HO |
|---|---|---|---|---|
| none | 0 | - | 1.097 / 3.199 | 1.166 / 1.819 |
| **F: fail-closed check** (d_stop + slip <= 1/L - mmr, L = min(10, max)) | **762** (IS 737, HO 25) | -0.037 (-0.063) | 1.138 [Δ90 % -0.08, +0.15] / 3.180 | 1.262 [+0.003, +0.20] / 2.025 |
| C: leverage cap 9 | 477 | -0.122 (-0.147) | 1.166 / 3.198 | 1.238 / 1.941 |
| R: per-trade leverage lowered to clear the check | 0 (762 re-margined) | R unchanged | unchanged | unchanged |

- **Interplay with the 10 % live stop cap** (added after the D-LIQ-ALL run; not registered). 489 of the 762 F-refusals already fail `max_stop_distance_pct: 10`; those trades averaged -0.165 R. The check's own bite is on the other 273, which averaged +0.19 R. For rule C, only 26 refusals pass the 10 % cap.
- **Rule R's leverage**: L' = 9 (285 trades), 8 (206), 7 (133), 6 (74), 5 (42), 4 (11), 3 (10), 2 (1). The margin factor L / L' has median 1.25, p90 1.67 and max 5.
- **Leverage 10 to 9.** With margin_buffer 1.5, the margin required rises from 15.0 % to 16.7 % of notional (+11.1 %).
- AI paper book: 0 refused at 5x or 10x.

### 2.3 D-MM-LIQ: market-maker exits against liquidation

How to read the table:
- d_exit is the move that takes the symbol's fill-ledger loss to symbol_loss_limit_usd, starting from flat, at the per-symbol cap (bias caps where given) plus one lot.
- "liq first" means d_exit >= d_liq.

| config | leverage | symbols | d_liq min / median | d_exit (worst side) median | liq first | global exit at max gross |
|---|---|---|---|---|---|---|
| mm_illiq20 | 20 | 20 | 2.5 % / 4.0 % | 7.5 % | **20 / 20** | 2.5 % |
| mm_multi | 20 | 50 | 2.5 % / 4.3 % | 7.5 % | **49 / 50** | 2.5 % |
| mm_weekend | 10 | 20 | 9.0 % / 9.3 % | 11.5 % | **16 / 20** | 5.0 % |
| mm_weekend_auto (working-tree file) | 10 | 30 | 5.0 % / 9.0 % | 11.5 % | **29 / 30** | 5.0 % |
| mm_nvda, mm_nvda_micro | 10 | 1 | 9.5 % | 14-42 % | **1 / 1** | 12.5 % |
| mm_mix20 (10x despite the name) | 10 | 20 | 9.0 % / 9.3 % | 7.5 % | 0 / 20 | 2.5 % |
| mm_oil_short | 10 | 2 | 9.5 % | 3.2 % | 0 / 2 | 2.6 % |
| mm (2x) | 2 | 3 | 49 % | 8.8 % | 0 / 3 | 2.5 % |

**Inventory states.**

- **Actual runs.** Nine runs had executions and an embedded config, giving 1,723 states replayed fill by fill and truncated at the USD exit.
  - At 10x, liquidation is closer in 1,054 of 1,709 states: every one of the 492 states with at most 15 USD of inventory, 42 of 45 at 15-50 USD, and 520 of 1,172 above 50 USD (mostly the oil-short run).
  - At 2x: 0 of 14.
- **mm_replay what-if.** 4 symbols x 20 days, every variant, symbol limit 1.5 USD. Liquidation is closer in 69 % of states at 20x and 41 % at 10x, almost entirely at 50 USD of inventory or less.
- **Reading.** A small position with a fixed USD loss limit always has its USD exit far away in % terms. Under isolated margin, liquidation would close it first and lose about notional / L: 1.0-1.5 USD for the 20x configs at their caps, about 1.3 USD for the weekend configs and up to 3.5 USD for NVDA's 35 USD long. Each is within its config's USD limit (1.5 / 1.5 / 5), so the hard limit holds. What changes is who closes the position.
  - The global 10 USD exit at 400 USD of gross is 2.5 %. It comes first only if every symbol moves together.
  - Under cross margin (inferred) none of this applies at current sizes.

## 3. BOOKNET

### 3.1 D-V1CP-NETALL: the book net of every measured cost

**Method.** Each component is a per-trade change of net R on the books' WS16 spec A trades, in the stream's R unit. It is booked on the leg's UTC day and multiplied by the stream's book exposure X_i(d) = e_k L_k w_ik lev_i(d) (first order; ideation12.books()).

**Reproduction checks.**
- Composed v1c = `book_daily_v1c.parquet` to 0.0.
- D-V1C-DEBIAS3's odds reproduce exactly.
- v1cP 2022-01..2026-06 Sharpe is 1.379, equal to S_off.
- The BOOKX FUT stream equals `daily_futures.V11_trendonly` to 0.0.

**Per trade** (mean Delta R, IS / HO): peg -0.0034 / -0.0047; taker +0.0003 / +0.0006 (measured below the 2 bp booked); stop slip -0.0021 / -0.0035; funding at mark -0.0185 / -0.0040; 13-minute hand-over -0.0026 / -0.0154 (303 trades without Binance 1m data); sweep and peg lag -0.0025 / -0.0033. Gap-aware stop fills are already in the exit price.

| v1cP, Sharpe change (annual drag) | IS 2021-01..2026-06 | 2022-01..2026-06 | HO 2026-07..12-22 |
|---|---|---|---|
| official Sharpe | 1.391 | 1.379 | 1.308 |
| (1) peg 1.75 / 3.32 / 4.17 bp | -0.002 (0.02 %) | -0.003 | -0.004 |
| (2) taker 0.36 / 1.46 / 2.91 bp | +0.001 | +0.002 | +0.001 |
| (3) stop slip STOP_MEAN | -0.000 | -0.000 | -0.002 |
| (4) funding at mark | -0.015 (0.15 %) | -0.006 | -0.003 |
| (5) daily rescale | -0.005 (0.06 %) | -0.006 | -0.009 |
| (6) 13-minute hand-over | -0.005 (0.05 %) | -0.003 | -0.010 |
| (7) sweep + peg lag | -0.003 (0.03 %) | -0.004 | -0.005 |
| (8) FUT cost x1.5 (sensitivity) | -0.038 (0.38 %) | -0.038 | -0.037 |
| **composed (1)-(8)** | **-0.067 (0.67 %)**, CAGR -0.76 pp, max DD +0.4 pp | **-0.058** | **-0.068** |
| high arms (peg 2.0 / 3.5 / 4.5, FUT x2, adverse-OFI bound) | -0.114 | -0.105 | -0.133 |

- **The other books.**
  - v1c: in-sample -0.064, holdout -0.065.
  - v1c' replica: in-sample 1.242 to 1.179 (-0.063), holdout -0.066. The ZEC slot is missing from the stored BOOKX streams, so the replica holds five coins.
- **Interaction.** It is about 0 by construction: the drags add linearly, and the Sharpe interaction is at most 0.0001.
- **Where the cost is.** Crypto lines alone sum to about -0.03. Funding at the mark is the only crypto line above 0.01. The FUT x1.5 line is the largest single item, and it is not a measured cost.
- **Not composed (disclosed):**
  - D-FUT-ROLL's Brent roll (+0.96 % of NAV over 2005-2026H1; no daily series stored);
  - FUNDDECAY (desk funding prints, no book cost line);
  - COSTSESS (no session column needed).

**S_d3 restated net.** 0.896 - 0.058 = **0.838** (80 % 0.29-1.41). High arms: 0.79.

| odds (V11U / D-V1C-DEBIAS3 code path, 20,000 x 182 days) | gross (reproduced) | at S_d3 net |
|---|---|---|
| FcP at S_d3: success / inconclusive / contradicts / P_K2 | 0.335 / 0.621 / 0.044 / 0.00005 | **0.317 / 0.634 / 0.049 / 0.00005** |
| FcP at p10 | 0.189 / 0.707 / 0.105 | 0.176 / 0.711 / 0.113 |
| FcP at p90 | 0.523 / 0.462 / 0.015 | 0.504 / 0.480 / 0.016 |
| FcP predictive | 0.348 / 0.600 / 0.053 | 0.330 / 0.612 / 0.058 |
| Fc at S_d3 | 0.335 / 0.621 / 0.044 | 0.317 / 0.634 / 0.049 |
| high arms, FcP at S_d3 net 0.79 | | 0.303 / 0.645 / 0.052 |

**What it means for the forward reads.** The forward marks use the official cost model, so the FcP and Fc reads measure the gross book. Real execution would earn about 0.06 Sharpe less. The odds move by 1-2 points. Nothing in the frozen reads changes.

### 3.2 D-ER-GATE-NET: the live E[R] gate under measured costs

The trend sleeves send net_er_r = PRIOR_NET_R, and the live gate rejects anything below 0.10. Per entry, the gate input is set to PRIOR_NET_R plus the ex-ante cost change of a flat trade, and then minus a flat per-side funding term. Stop-exit shares used: IS 0.547 for A and 0.440 for B.

| arm | PRIOR 0.10: blocked | blocked / passed mean R | sleeve IS Sharpe A, B (all -> passed) | 0.092 | 0.081 |
|---|---|---|---|---|---|
| (a) engine costs (reproduces PKTAUD) | 0 | - / 0.315 | unchanged | 4,941 | 4,941 |
| (b) measured per-tier / per-symbol costs | 3,587 (73 %): all mid and illiquid | 0.275 / 0.422 | 1.10 -> 0.76, 1.17 -> 0.88 | 4,941 | 4,941 |
| **(c) (b) + flat funding (longs 0.118, shorts -0.011 R)** | **2,761 (56 %)**: every long, 387 / 2,567 shorts | **0.486 / 0.099** | **1.10 -> 0.06, 1.17 -> 0.31** | 4,147 | 4,941 |
| (c') HO funding (0.038 / -0.002) | 4,239 (86 %) | 0.339 / 0.168 | 1.10 -> 0.08, 1.17 -> 0.45 | 4,941 | 4,941 |

- **The flat-trade cost change by tier**: +0.0009 R liquid, -0.0059 mid, -0.0122 illiquid. With no margin above 0.10, any negative adjustment blocks the entry.
- **The funding term turns the gate into a side filter that drops longs.** The long trend winners carry the sleeves. Holdout Sharpe B falls from 1.82 to 0.64 under (c).
- **Reading.** PRIOR_NET_R is a sleeve-level expectation, not a per-trade forecast. Netting known costs into it trade by trade, with a zero margin to the gate, throws away the trend book's best trades.

### 3.3 D-V1CP-RISKLIM: the live and paper limits on the trend sleeves

**Port check.** The Python port of decide_live and the paper decide agrees with every journaled reason code it can rebuild from the journaled inputs.
- Live: 11 codes on 26 mainnet decisions, all at 100 %. The 8 learning-gate decisions are checked at the -0.15 threshold that was in force.
- Replay: 5 codes on the 591 decisions with a side, all at 100 %. The journaled portfolio is read as the post-decision state.
- Not reproducible from the journals: duplicate_symbol, daily_loss_budget, correlated_hedge, insufficient_margin and the replay's equity-sized checks.

**Replay.** Each stream runs as its own sequential book. Live sizing uses USD 1.30 risk, the tier caps 200 / 100 / 50 USD and the catalogue's minimum lot against USD 2. Paper sizing is 0.5 % / 3 of an equity normalised to 1.

| stream | limits | blocked | first reason (count) | mean R accepted / blocked | R-stream Sharpe IS (all -> limited) | HO |
|---|---|---|---|---|---|---|
| spec A, universe L | live | **1,843 / 2,196** | same direction 974, max open 631, correlated hedge 125, stop > 10 % 82, min lot 31 | 0.392 / 0.344 | 1.10 -> 0.55 | 3.20 -> 2.08 |
| spec A, universe L | paper | 1,744 / 2,196 | cluster cap 3: 1,696, trades per day 36, stop > 15 % 12 | 0.446 / 0.327 | 1.10 -> 0.76 | 3.20 -> 1.93 |
| spec B, universe L | live | 2,233 / 2,745 | max open 1,135, same direction 753, hedge 194, stop 113, min lot 38 | 0.503 / 0.236 | 1.17 -> 0.64 | 1.82 -> 2.04 |
| spec B, universe L | paper | 2,158 / 2,745 | cluster cap 2,087 | 0.709 / 0.171 | 1.17 -> 0.88 | 1.82 -> 2.70 |
| spec A, v1c' coins (BTC ETH SOL XRP HYPE) | live | 216 / 460 | same direction 107, **min lot 58**, hedge 29, stop 17, open 5 | 0.919 / 0.677 | 0.95 -> 0.73 | 2.82 -> 2.33 |
| spec A, v1c' coins | paper | 92 / 460 | cluster cap 90 | 0.754 / 1.012 | 0.95 -> 0.80 | 2.82 -> 2.88 |

- **Minimum lot against USD 2.** It rejects BTC 65 and ETH 23 spec A entries (BTC 88 in spec B). At BTC's 0.001 lot, a 4 sigma_4h stop of about 5 % costs more than USD 2.
  - SUI's lot (18) is also too coarse.
  - The lot rules come from the 2026-11-07 catalogue and are applied to all history.
- **The sigma cap never binds a trend entry.** The sleeve places its stop at min(4.0, 0.99 x cap) sigma.
- **Book effect (v1c' replica, blocked trades removed on their exit day, first order).** Live limits: in-sample 1.242 to 1.217, holdout 1.486 to 1.276. Paper limits: in-sample 1.237, holdout 1.564.
  - The per-coin book holds every coin's position, so the concurrency limits are the binding difference between the paper book (no limits) and any live deployment.

## 4. Deviations, mistakes and what was seen

- **Seen before registering.** The registration block lists what was seen: RISKIN, PKTAUD, V1CCOST, the D-V1C checks, D-V1C-DEBIAS3, the file heads and the configs. No LIQALL or BOOKNET count was computed before 6cbc6c6.
- **D-MM-LIQ state replay fixed before the final reading.** The first run kept counting states after a symbol's ledger loss had passed the USD limit. At that point the bot would have flattened and stopped, so those states do not exist. The states are now truncated at the exit. The config-level table, which is the rate, did not change. The mm_replay what-if share moved from 35 % / 21 % to 69 % / 41 % (20x / 10x), and the run states did not change. The first run's numbers were seen.
- **D-V1CP-RISKLIM port-check iterations (disclosed).** The first port check had two input-reading errors, both fixed before the replay was read.
  - It applied the live net E[R] threshold 0.10 to user-approved learning decisions; -0.15 was in force.
  - It read the journaled replay portfolio as the pre-decision state; for accepted opens it is the post-decision state.
  - The port's logic did not change. The replay result was identical before and after these fixes, because the stream replay does not use the journal.
- **Post-run additions, not registered.** D-LIQ-FIX's interplay with the 10 % stop cap. D-LIQ-ALL's post hoc MAE diagnostic. Per-symbol counts of min-lot and stop-cap rejections in D-V1CP-RISKLIM. All are labelled; no outcome rests on them.
- **Cosmetic.** Unused imports were removed after the first full run, and every check was then rerun on the committed code with identical outputs. The `note` field of the six result rows starts with a blank where the programme name should be (cosmetic; `metrics.programme` is set).

## 5. Decisions for the user (none applied)

| # | finding | options | who |
|---|---|---|---|
| 1 | **Margin mode unverified** (queue 00). Under isolated margin, 13.6 % of WS16 trend stops and 1 of 14 live stops sit beyond liquidation at 10x. Under cross margin, nothing does at current sizes | Confirm the mode in the Bybit UI. If it is isolated, or to be safe whatever the mode, take one of 2-4 | **user (safety)** |
| 2 | No liquidation check in at-risk | Add the fail-closed check (d_stop + tier slip <= 1/L - mmr). Historically it refuses 762 WS16 trades, which earned -0.04 R, so it costs nothing (Sharpe +0.04 / +0.10). Alternatively lower leverage per trade to clear it (0 refused, margin x1.25 median). A flat L <= 9 is weaker: 26 refusals inside the 10 % cap. Each is a crate change and a new live track record | user |
| 3 | MM USD exits sit beyond isolated liquidation on 116 / 144 symbol-config pairs (all 20x configs, the weekend configs, NVDA) | Under isolated margin the loss stays below the limit, but the exchange closes the position first. Options: set the MM leverage so that 1/L - mmr exceeds the USD exit at the cap; or tie the per-symbol cap to limit / (1/L - mmr); or confirm cross margin and note it. Config change | user |
| 4 | v1c' net of every measured cost: -0.06 Sharpe (crypto -0.03, FUT x1.5 sensitivity -0.04); S_d3 net 0.84; FcP success 0.32 | No cost line needs to enter the book by the registered rule (-0.058 > -0.10); the high arms reach -0.105. Before a server package, consider adding funding at mark and a measured FUT cost, the two lines that matter | user |
| 5 | **The E[R] gate cannot be re-priced per trade.** With measured costs and funding it blocks 56 % of entries, all the longs, and they are the best trades | Keep PRIOR_NET_R as a documented sleeve-level ex-cost expectation and give the trend sleeves an explicit margin rule (PKTAUD item 12e). Do not net costs or funding per trade into net_er_r | user |
| 6 | Live limits block 84 % of unconstrained trend entries (concurrency); the minimum lot blocks most BTC trend entries at USD 2 | For a trend server package: decide whether max_same_direction 2 / max_open 3 stay as backstops (the book holds up to 6 coins at once). BTC trend needs either a higher per-trade cap or a smaller notional instrument. Hard limits, so the user decides | user |
