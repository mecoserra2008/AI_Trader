# XVBASIS premise D-XVBASIS-P (2026-12-29)

Charter v3 PS-1 / RB-1 step for programme XVBASIS (IDEATION-11, research/ideation/2026-12-29k_candidates.md sections 6.8, 6.10 and 6.14; launch table section 8, item 6). It was run and committed before the registration. It covers reproductions, counts, coverage, mechanics and pilots. No statistic on an XVBASIS target was computed or printed: no Bybit leg on the six XV7 venues, no A-to-B correlation of basis centres, and no jump ratio on Hyperliquid or OKX mids.

Code: `src/ai_trader/research/xvbasis/` (common, premise, legs, ctr, d3xv, record, later; frozen here). Tests: `tests/test_xvbasis.py` (12, offline, pass). Every job ran under the governor (`--mb 1200 --slots light --threads 1 --name xvbasis`, smaller caps for the light parts). Read time: MICROREP's data cut, 2026-12-29 20:00 UTC. Outputs: `data/research/xvbasis/` (premise.json, sha256 c42266d3...4ae5, and the parts it gates). Nothing was downloaded; nothing was written to MICROREP's, GATEAUD's or D3X's folders, the lake, config or the live gate.

## RB-1: the parents' published numbers, rebuilt with their own code

| check | rebuilt | published | pass |
|---|---|---|---|
| REP-RV4-XV7 spikes, rebuilt from xv_minutes with microrep.common.xv_events | 18,438 events, R equal on all | xv_events.parquet, 18,438 | yes |
| REP-RV4-XV7 pooled mean clipped closure A / B (microrep.xv7._seg on the stored events) | 0.764685 / 0.763899, band and p equal (diff 0) | 0.765 / 0.764 (res_xv.json and origin's result row) | yes |
| TRT-BASISSD partial Spearman (its reader, v1ccost.common.trait_test) | 0.900805, p_perm 0.0005 | 0.900805 (res_basis.json and origin's row) | yes |
| TRT-BASISSD eligible tokens / snapshots A / B | 37 / 249 / 535 | the same | yes |
| GATEAUD H-AUD-D3 (gateaud.d3.panel / part_stats on the gate cache) | R_el 3.7409 / 2.0032, 210 / 186 jumps (diff 0) | the same | yes |
| this programme's replayed Bybit state vs the live `gates.jump_states` (BTC 11-24, SOL 12-10, HYPE 12-22; 24 minutes each) | 72 / 72 equal, max diff 5.2e-4 (jump_state rounds to 4 decimals) | live function | yes |
| self-excitation vs D3X's builder (repl2.d3bn.build) on the same 3 coin-days | 864 bins, max diff 0, NaN pattern equal | D3X's code | yes |
| fallback proxy entries written by `jump_states` at the 72 minutes vs BTC's release + self + the replayed own liquidation kernel | 1,222 / 1,222 equal | live function | yes |
| proxy presence of ZEC / KAVA / SOPH / RARE vs this programme's 420-minute cluster-capable rule | 288 / 288 agree (57 on) | live function | yes |

The REP-D3SE-XV state is the live gate on Bybit inputs: `gates.replay` on the gate's own 1m cache with lake liquidations (GATEAUD's late-print rule). Pool coins on the tape (BTC, ETH, SOL, XRP, DOGE, SUI, HYPE) carry their own entry. The four fallback coins carry the live path: a proxy entry (BTC's release + self plus their own liquidation kernel) when they had a minute with at least 3 liquidation prints in the previous 420 minutes, otherwise BTC's own entry (the Rust fallback). ZEC is on the proxy path 79 % of minutes, RARE 0.7 %, KAVA and SOPH never (no Bybit liquidation prints).

## D-XS-BASISPRINT (premise copy; fails on its Spearman leg)

The IDEATION-11 exact check D-XS-BASISPRINT is run by another agent; TRT-BASISCTR needs its answer, so this premise computed it on its own (overlap noted). Printed `basis_bp.mark_index` in each first-seen xs.json (2026-12-06 .. 12-29 20:00) against 1e4 ln(mark / index) from the tape's top-level Bybit fields at the snapshot minute, on the 8 tape coins in the snapshots (KAVA, SOPH, RARE are never in them):

| measure | value |
|---|---|
| prints / matched | 6,272 / 6,264 |
| median abs difference | 0.40 bp |
| within 0.5 / 1 / 2 bp | 55 % / 71 % / 89 % |
| Spearman over matched pairs (gate: >= 0.9) | **0.80** |

The gate (median |diff| <= 1 bp **and** Spearman >= 0.9) fails on its Spearman leg. Its pre-stated consequence: TRT-BASISCTR is still run and its result row carries `basisprint_void_flag: true`; the failure does not stop the programme.

Descriptive diagnostics, added after the failure and disclosed: the 8 coins' median printed basis equals the median tape basis within 0.07 bp (for example BTC -4.6 vs -4.53, ZEC -3.7 vs -3.75), and the per-coin sd agree (BTC 1.05 vs 1.08 bp). Within-coin correlations are 0.59-0.85. Matching one minute later is worse (median 0.58 bp, Spearman 0.75). So the printer reads the market's level; the pooled Spearman is low because the snapshot's ticker and the tape's poll are seconds apart inside the minute while the basis range across these 8 coins is only a few bp. Seen before registering: these 8 coins' pooled (A + B) median prints.

## Mechanics found (disclosed before registering)

- **The ideation's Bybit leg is mostly the market's own 60-minute move.** C_by = -sign(e0) x 1e4 ln(mid_by,t+60 / mid_by,t) is Bybit's absolute return over the hour. On the Binance pilot spikes its event sd is 189 bp (A) / 97 bp (B), the coin-day CR1 SE 5.7 / 2.0 bp, and the power of the registered part rule at a true 2.5 bp is 0.08 / 0.19 (the ideation assumed an event sd of 10 bp). The registration therefore states the primary on a **consensus-relative leg**: Bybit's move toward the spiking venue relative to the median of b_k over the other venues in {Binance, OKX, Coinbase, Hyperliquid, Upbit, Deribit} that are valid at both t and t + 60 (Bybit spot is left out as the same exchange). The common market move cancels, and the leg still adds up with the venue's relative leg to the gap's closure. On the Binance pilot its event sd is 5.1 / 4.2 bp and its SE 0.22 / 0.13 bp.
- **Consensus size.** With a minimum of 2 venues the relative leg's event sd is 56 / 26 bp: KAVA's consensus is Upbit plus one venue (Upbit KAVA sits at +1,208 bp and swings), SOPH and RARE mostly have one. With a minimum of 3 it is 5.1 / 4.2 bp on 9 / 8 coins (KAVA, SOPH, RARE drop out). The minimum is set at 3 from these pilot counts and dispersions on Binance (no target venue); the minimum-2 version is an arm. The ideation's absolute leg is reported as an arm under the same rule.
- **Leg validity.** Every stored spike has both Bybit mids at t and t + 60 (a valid b_t+60 implies a valid Bybit mid). At 5 / 15 minutes 99.0-100 % of spikes have valid legs.
- **Tick sizes** (lake instruments, latest tick / median tape mid; the part of D-XV-TICK this programme needs, overlap noted): BTC 0.02, ETH 0.07, ZEC 0.13, HYPE 0.16 bp; RARE 1.05, XRP 1.27, SOL 1.67, SUI 1.72, DOGE 2.05, KAVA 3.81, SOPH 15.0 bp. Seven of 11 coins are tick-bound (>= 1 bp); the "tick-bound excluded" arm keeps BTC, ETH, HYPE, ZEC. No tick-size change on the 11 coins in the window. A first version estimated ticks from the tape's smallest mid change; it read float noise as ticks on four coins and was replaced before registration.
- **Tape coverage** (re-extracted at float64; 491,920 (coin, minute) rows, equal to MICROREP's xv_minutes): Bybit mid valid 99.9 % of rows (SOPH 66 %). Hyperliquid has no KAVA or RARE; OKX has no KAVA or RARE and SOPH on 23 % of rows; Binance has all 11 on 96.7 %. Zero-change minutes: Hyperliquid SOPH 57 % (a stale mid; kept, it is the venue's own price), tick-bound coins 8-12 % on Bybit, OKX and Binance, the rest under 5 %.
- **REP-D3SE-XV windows.** Bins 2026-11-20 .. 12-29 00:00 UTC (the gate cache holds complete days to 12-28; the first scored day has 5 days of tape behind it, the live 5-day rule); Part A < 12-08 <= Part B (REP-RV4-XV7's split). The tape and the gate cache both have gaps in Part A (the laptop lid): Bybit state ok on 12,297 minutes in Part A and 28,839 in Part B per coin.
- **Bybit state** (no outcome): elevated share in Part A / B BTC 38 / 47 %, ETH 42 / 45 %, SOL 34 / 40 %, XRP 36 / 37 %, DOGE 28 / 25 %, SUI 19 / 18 %, HYPE 33 / 23 %, ZEC 35 / 40 %; KAVA, SOPH, RARE follow BTC. Higher than H-AUD-D3's 20-22 % pooled share, because the tape's coins are the most liquidated pool coins (BTC 125,566 prints in the window).
- **Outcome-free panels** (ok bins, elevated bins, sum of the venue baseline mu over elevated bins), Part A / B: Hyperliquid 19,089 / 51,124 bins, 7,095 / 18,195 elevated, sum mu 26.1 / 86.1, 9 coins, 15 / 21 days; OKX 18,210 / 45,465, 6,720 / 15,558, 24.3 / 72.3, 9 / 8 coins; Binance 20,198 / 62,500, 8,146 / 23,463, 31.9 / 117.5, 11 coins.

## Metric sanity (synthetic extremes)

All pass: leg signs for Bybit-cheap and Bybit-rich spikes and their closure identity; a missing b at t + h gives a NaN closure; the Bybit share is None with no closure above 2 bp and excludes a closure of exactly 2 bp; an empty leg sample neither passes nor contradicts; no elevated bins give no pass and no fail-up; a venue series shorter than 5 days gives no bins; NaN or non-positive mids are invalid minutes; a trait test with n < 5 gives no verdict; the power functions are monotone.

## Pilots and power (PS-1 e)

| id | pilot | SE | power |
|---|---|---|---|
| MEC-RV4-LEG (relative, consensus >= 3) | Binance spikes (no XV7 venue), coin-day CR1; mean not printed | 0.22 bp (A, 681 events, 125 clusters) / 0.13 bp (B, 1,042, 176) | at 2.5 bp 0.99 / 1.00; P(lb > 1 bp) at 2 bp 0.998 / 1.00 |
| MEC-RV4-LEG absolute (the ideation's formula; arm) | the same spikes | 5.7 / 2.0 bp | at 2.5 bp 0.08 / 0.19 |
| REP-D3SE-XV (Hyperliquid) | Binance mids, SE of ln R_el from the day-bootstrap band (R not printed), projected by sum mu over elevated bins | ln-SE 0.37 (A) / 0.20 (B) | at R = 2: 0.59 / 0.90, joint 0.53; at the block-Holm level (alpha 0.025) joint 0.42 |
| REP-D3SE-XV OKX arm | the same | 0.38 / 0.22 | joint 0.50 (0.39 at alpha 0.025) |
| TRT-BASISCTR | Fisher, n = 37, SE 0.177 | | rule power 0.70 at rho 0.6, 0.93 at 0.7, 0.39 at 0.5 |

The pooled XV7 SE is projected at the Binance SE (the same coin-days and a common Bybit leg); the XV7 pool has 5,709 / 9,617 spikes on 215 / 231 coin-days.

**IP-1.** REP-D3SE-XV's joint power at R = 2 is 0.53 at the raw level and 0.42 at the block-Holm level (two secondaries). The rule "register the later read iff the joint power is below 0.5" was refined to "at the raw or the Holm level" after the raw 0.53 was seen; it can only add a read. **REP-D3SE-XV-L is registered** (January 2027 tape, read on or after 2027-02-03; code `xvbasis.later`, sha256-pinned). MEC-RV4-LEG's primary and TRT-BASISCTR are above 0.5; no other later read.

## What changes in the registration because of this premise

1. MEC-RV4-LEG's primary statistic is the consensus-relative Bybit leg (consensus >= 3 venues); the ideation's absolute leg and the consensus >= 2 version are arms.
2. TRT-BASISCTR carries `basisprint_void_flag: true` (the D-XS-BASISPRINT copy failed on its Spearman leg).
3. REP-D3SE-XV-L is registered with the block.
4. The fallback coins' state follows the live proxy / BTC-entry path exactly as replayed here.
