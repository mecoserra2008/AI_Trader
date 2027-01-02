# CTRPTY premise D-ACTORS-P (2027-01-02)

IDEATION-26 (research/ideation/2027-01-02e_candidates.md, commit 6f68ac1), programme 7 CTRPTY: section 6 items 8 (MEC-LSR-SPECA-SIDE), 9 (MEC-OIQUAD-CORE) and 18 (PH-VRP-TREND-F), section 7 row 11 (D-ACTORS-P), and the section 1 PS-1(d) and RB-1 rows. Charter v4 (research/reports/meta4_2026-12-30.md). This premise runs before registration. No real statistic of any id was computed here: no group mean, D or t on the real labels, and no 2027 outcome.

Code: src/ai_trader/research/ctrpty/ (common, premise, run, later; run.py and later.py are frozen at this commit). Outputs: data/research/ctrpty/ (premise.json, premise_a.json, premise_rb1.json, panel_lsr.npz, panel_core.npz, oi_state.npz, premise_nulls.npz; about 3 MB). Tests: tests/test_ctrpty.py (12 pass). Every job ran under the governor (light slot, `--mb 600`, one thread). Peak use was under the cap once two allocation fixes were made; the first two attempts hit the cap and failed cleanly.

## RB-1 reproductions (all exact)

| check | result |
|---|---|
| EDGE20's stream re-walked (edge20.book.stream / walk, k 4.0) vs SIDEH's cached trades.npz | equal on every field (1,950 closed + 6 open); sha16 467bdeec6b2ace62 = BETATR's record |
| EDGE20's closed counts per era | 560 / 469 / 790 / 131 (E1 / E2 / E3 / HO) |
| SIDEH's hR recomputed with the frozen sideh.premise.hedge_moves + sideh.common.hedged_r | equal to features.npz for every trade (max abs diff 0.0) |
| VRPTR's DVOL view (DCHK19b W view via vrptr.common.read_alt_w; vrptr.common.build_states) vs states.parquet | dvol 2,092 / 2,092, rv30 2,148 / 2,148, vrp 2,092 / 2,092 stored finite rows equal (atol 1e-9); 50,652 DVOL rows, 151 late keys, none cut |

Input sha16: sideh trades 467bdeec6b2ace62, returns 72b97ac5942a02e9, features b9d689e9331c7d73; betatr core_basket 0a084aefc2d15319 (the ideation's value), basket 58d43a1b433d4b31, closes 745d71486e0943d0; vrptr states fe574b811966494d.

## Data checked (paths and spans)

- **ls_ratio**: data/lake/ls_ratio/venue=bybit/period=4h. There are 23 symbols, and all 20 universe-L coins are among them. The other three are ATOM, ETC and TRX. History starts 2021-08-08 for 15 coins, then AVAX 2021-09-15, NEAR / ATOM 2021-10-11, SUI 2023-05-03, ENA 2024-04-02 and HYPE 2024-12-05. Rows run to 2027-01-02 08:00. The stored known_ts is event_ts + 4 h + 2 s for every row. Lag min = median = max = 14,402,000 ms, which is milliseconds; there is no microsecond or nanosecond mix-up. At an entry, the latest usable row therefore has event = entry - 8 h. Duplicate events are dropped (keep first): about 90 per coin.
- **open_interest**: data/lake/open_interest/venue=bybit/interval=4h, with the same known_ts convention. The state uses e1 = t - 8 h for every close (the modal lag is 8.0 h in every era). First rows: BTC 2020-08-04; ETH / LTC / LINK 2020-10-21; BCH 2020-12-14; ADA / DOT / UNI 2021-03-18; AAVE / XRP 2021-05-13; DOGE 2021-06-02; BNB / SOL / FIL 2021-06-29; XLM 2021-08-17; AVAX 2021-09-15; NEAR 2021-10-11; SUI, ENA and HYPE later.
- **Coverage per era.** The state needs at least 10 coins. E1 has 3,577 of 4,380 closes with a state (coins q05 / q50 = 5 / 16: early 2021 is thin). E2 has 3,282 / 3,282 (17 / 18 coins), E3 4,380 / 4,380 (19 / 20) and HO 1,080 / 1,080 (20 / 20).
- **Prices for the OI weights**: BETATR's forward-filled hourly Binance closes (closes.npz, the 20 stream coins). ETC, TRX and ATOM have no price on disk and are dropped.
- **Funding** (the arm): data/lake/funding/venue=bybit, 8-hourly. The z uses the trailing 90 days (at least 216 of 270 prints) and goes stale after 24 h.
- **DVOL**: lake alt_series source=deribit dvol_close BTC, 2021-03-24 .. 2027-01-02 12:00 (51,011 rows).
- **Bybit 1h bars** for the 2027 reads: every universe-L coin runs to 2027-01-02 12:00.

## Counts (no outcome)

**LSR panel.** Non-BTC closed trades with a usable z. The first z at an entry is 2021-10-20, so E1's IS part effectively starts in 2021-Q4.

| cell | non-BTC closed | with z | long against / with | short against / with | neither | arm abs(z) >= 0.5 / >= 1.5 classified | BTC+ETH with z |
|---|---|---|---|---|---|---|---|
| IS | 1,726 | 1,566 | 233 / 78 | 219 / 72 | 964 | 1,069 / 292 | 173 |
| E1 | 527 | 367 | 62 / 21 | 43 / 24 | 217 | 266 / 74 | 45 |
| E2 | 444 | 444 | 53 / 28 | 74 / 11 | 278 | 289 / 89 | 56 |
| E3 | 755 | 755 | 118 / 29 | 102 / 37 | 469 | 514 / 129 | 72 |
| HO | 122 | 122 | 13 / 5 | 19 / 5 | 80 | 83 / 19 | 14 |

Retail leans against spec A's entries about three times as often as with them (452 vs 150 classified IS trades). This is the lessons' 'retail leans against trends' in counts. The 'with' groups are small: 11 shorts in E2, 5 per side in HO. That is why the primary is side-stratified and why the nulls include the swap family, which captures the small-group skew; its centre sits at t +0.38 in E3.

**OI quadrants** (4h closes with a state).

| era | BL / BS / CV / LQ (constant-price dOI, registered) | the same with the literal notional dOI | quadrant differs | corr(dOI, basket ret) constant / notional |
|---|---|---|---|---|
| E1 | 1,107 / 927 / 755 / 788 | 1,419 / 538 / 443 / 1,177 | 20.9 % | +0.08 / +0.58 |
| E2 | 1,049 / 792 / 717 / 724 | 1,338 / 513 / 428 / 1,003 | 19.3 % | +0.05 / +0.61 |
| E3 | 1,309 / 1,008 / 924 / 1,139 | 1,743 / 464 / 490 / 1,683 | 23.3 % | +0.24 / +0.75 |
| HO | 274 / 253 / 269 / 284 | 398 / 143 / 145 / 394 | 24.1 % | -0.08 / +0.67 |

**Core panel** (BETATR core: BTC, ETH and basket positions from 2021; 318 positions). States are 4h closes at least 24 h after entry and before the exit, with a finite R72.

| cell | states | positions | BTC / ETH / basket | long new / unwinding | short new / unwinding |
|---|---|---|---|---|---|
| IS | 23,096 | 273 | 7,681 / 7,820 / 7,595 | 4,095 / 2,587 | 3,042 / 2,805 |
| E1 | 8,206 | 93 | 2,767 / 2,795 / 2,644 | 1,087 / 783 | 1,300 / 1,123 |
| E2 | 6,344 | 73 | 2,265 / 1,927 / 2,152 | 1,580 / 995 | 605 / 455 |
| E3 | 8,546 | 111 | 2,649 / 3,098 / 2,799 | 1,428 / 809 | 1,137 / 1,227 |
| HO | 2,197 | 23 | 696 / 742 / 759 | 321 / 310 | 325 / 274 |

## Miscalibrations found and fixed before registration (disclosed)

1. **The literal OI definition is mechanically tied to price.** The ideation says "24-hour log change of summed OI (USD notional)". At each instant's own price, that change contains the price move itself: its correlation with the basket return is +0.58 to +0.75 in every era, against +0.05 to +0.24 at constant prices. It also pushes 19-24 % of states into build-long or liquidate by construction, and halves the build-short and cover counts. The quadrant would partly encode the price sign twice. **Fix:** dOI at constant e0 prices, ln(sum p0 OI1 / sum p0 OI0). This was written into common.py's design before any outcome was computed. The literal reading stays as a labelled arm in run.py (no verdict weight).
2. **The whole-block bootstrap collapses in cells with few blocks.** Both HO cells have 6 thirty-day blocks. Drawing few distinct blocks collapses the CR1 se: OIQUAD HO's q05 of t* was -10.7, which would have made contradiction impossible. **Fix:** in a cell with fewer than 10 blocks the bootstrap is a diagnostic only, and the lines are the widest over the other families. This applies to HO only; every IS cell has 16-67 blocks.
3. **Naive rules fail, so the verdicts use the widest line** (no recalibration was needed beyond fixes 1 and 2).
   - A bare t > 1.645 fires in 3-18 % of no-signal worlds across families and cells: up to 13.4 % (boot, LSR E1), 12.9 % (swap, LSR HO) and 17.5 % (rw, LSR HO).
   - Any single family's own q95 read on the other families fires in up to 14.6 % (LSR E3, shift family's line) and 10.7 % (OIQUAD E3, boot's line).
   - The widest line holds every family at or below 5 % by construction. On fresh out-of-design worlds (300 per family, new seeds), the registered rule's false support stays at or below 8.0 % in every verdict cell: LSR IS at most 6.0 %; OIQUAD E2 at most 4.0 % and E3 at most 8.0 % (rw); HO at most 6.0 %.
   - The OIQUAD rule needs E2 AND E3 both, so its joint false support is far below either.

## PS-1(d) lines (widest q05 / q95 of t* over the line families; 1,000 worlds per family, rw 400)

| id / cell | shift q05 / q95 | shift_c | swap | rw | boot | lo / hi |
|---|---|---|---|---|---|---|
| LSR IS | -1.70 / 1.61 | -1.63 / 1.69 | -1.49 / 1.85 | -1.74 / 1.84 | -1.71 / 1.66 | **-1.74 / +1.85** |
| LSR E1 | -1.82 / 1.68 | -1.69 / 1.87 | -1.64 / 2.06 | -1.96 / 2.17 | -1.94 / 2.56 | -1.96 / +2.56 |
| LSR E2 | -1.94 / 1.71 | -1.96 / 1.68 | -1.58 / 1.93 | -1.65 / 1.78 | -1.53 / 2.50 | -1.96 / +2.50 |
| LSR E3 | -1.56 / 1.44 | -1.46 / 1.55 | -1.34 / 1.92 | -1.82 / 1.87 | -1.76 / 1.71 | -1.82 / +1.92 |
| LSR HO | -2.91 / 2.81 | -2.92 / 2.80 | -2.63 / 2.58 | -3.31 / 2.81 | (diagnostic) | **-3.31 / +2.81** |
| OIQUAD E1 (arm) | -1.80 / 1.78 | -1.80 / 1.78 | -1.78 / 1.72 | -1.53 / 1.82 | -2.36 / 1.41 | -2.36 / +1.82 |
| OIQUAD E2 | -2.03 / 1.77 | -2.01 / 1.79 | -1.86 / 1.82 | -1.85 / 2.01 | -2.37 / 1.54 | **-2.37 / +2.01** |
| OIQUAD E3 | -1.93 / 1.64 | -1.83 / 1.73 | -1.77 / 1.79 | -1.88 / 1.81 | -2.03 / 1.51 | **-2.03 / +1.81** |
| OIQUAD IS (reported) | -1.79 / 1.77 | -1.74 / 1.82 | -1.73 / 1.55 | -1.53 / 1.67 | -1.79 / 1.52 | -1.79 / +1.82 |
| OIQUAD HO | -2.18 / 2.17 | -2.19 / 2.17 | -2.45 / 2.21 | -2.49 / 3.12 | (diagnostic) | **-2.49 / +3.12** |

Families:
- **shift**: each coin's z rows (LSR) or the market quadrant series (OIQUAD) rolled by at least 90 days. This keeps state persistence.
- **swap**: labels permuted within side x era.
- **rw**: random-walk worlds. Each day's hourly moves are sign-flipped together across coins. LSR uses the hedged residual over the real holding hours. OIQUAD re-simulates R72 with the stop at its real distance.
- **boot**: centred whole 30-day blocks.

The LSR rw family does not re-simulate the stop, because the exit is the signal's and every entry sits exactly 1 R from its stop. This is disclosed as a narrowing of the ideation's "stop-geometry" family for an entry-level design.

## IP-1 power (planted effect on D, centred block bootstrap, x DCHK22's 0.5 haircut)

| id | cell | delta 0.05 | delta 0.10 (reference) | delta 0.20 |
|---|---|---|---|---|
| MEC-LSR-SPECA-SIDE (hR) | IS | 0.04 | **0.06** | 0.10 |
| | HO | 0.00 | 0.01 | 0.02 |
| MEC-OIQUAD-CORE (R72) | E2 and E3 jointly | 0.00 | **0.01** | 0.09 |
| | E2 / E3 alone | 0.01 / 0.07 | 0.02 / 0.19 | 0.09 / 0.47 |
| | HO | 0.04 | 0.04 | 0.11 |

The ideation judged power at 0.20 / 0.15. The real design's noise is larger:
- The LSR bootstrap se of D is 0.29 R in IS and 0.58 R in E2. The 'with' groups are small because retail mostly leans against the trend.
- The core's states are dependent: there are only 19-25 blocks per era.

Both ids are measurements. Their nulls are informative only about large effects, and the reports must say so. **HO power is below 0.5 for both, hence the IP-1 later reads** MEC-LSR-SPECA-SIDE-L and MEC-OIQUAD-CORE-L on calendar 2027, read on or after 2028-01-15. Each has lines recomputed on its window (later.py).

## The 2027 producers (PH-VRP-TREND-F and the later reads)

- **Stream**: edge19.later.bybit_stream (lake Bybit universe L, 1h paths from 2026-06-01) plus tstop.core.walk_symbol at k 4.0 from 2026-09-01. This is the construction already used by EDGE20's, SIDEH's and BETATR's later reads.
- **Smoke run**: later.py ran with as_of 2027-01-02 on an out-of-window 2026-Q4 span. It produced inputs and counts only; no statistic was computed.
  - LSR-L: 43 non-BTC closed trades, 26 classified.
  - OIQ-L: 1,022 core states, 567 with a group; the basket walk is warm.
  - VRP-F: 212 days with a trailing-year vrp class (DVOL W view; RV30 from the lake's Bybit BTC 1h bars from 2025-10); 0 window states, as expected for a 2027 window.
- **Rates and power**: LSR-L should see about 100-120 classified trades over 2027, so it is powerless but clean. VRP-F reads a slow state (VRPTR: 8-day runs).
- **Data-failed rules**: written in later.py. BTC must have a Bybit 1h bar opening on or after 2028-01-07. LSR-L needs at least 40 classified trades. OIQ-L needs at least 1,000 states and a warm basket. VRP-F needs at least 300 classed days and at least 300 HIGH / LOW states.

## Registered choices carried into the registration

- **LSR primary**: non-BTC trades, following SIDEH's rule that BTC's hR uses the 19-alt basket and is never pooled. BTC + ETH is an arm.
- **Statistics**: both side-stratified with equal side weights. A side needs at least 5 trades or states per group.
- **OIQUAD target**: unhedged R72. The core legs are the market factor itself.
- **Cells**: E2 / E3 are the verdict cells; E1 and pooled IS are reported.
- **PH-VRP-TREND-F**: BTC-hedged R168 as the ideation. Its rw family runs on unhedged R168, which is conservative.

## Seen before this premise (disclosed)

The VRPTR report, including the vrp arm's E2 t -5.16 (the lead PH-VRP-TREND-F re-asks on 2027), and the SIDEH, BETATR, CHML, CRLEAD, OIEXH, FCROWD, FRAGIL and EDGE20 reports. H-WS08-5's verdict (LS ratio as a BTC return predictor, inconclusive). No split of trend trades by retail side and no OI-quadrant contrast had been computed before. The premise computed R72 and hR arrays and null distributions with the real labels' group sizes, but no real group mean, D or t.

Checks: 12 / 12 pass (data/research/ctrpty/premise.json, all_pass true).
