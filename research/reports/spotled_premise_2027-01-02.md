# SPOTLED premise D-SPOTLED-P: the spot and perp flow collectors exist and accrue, but the spec's perp-premium leg (log mark / index, 1h) exists for only 3 of the 20 coins, so DIR-SPOTLED-F is not registered (2027-01-02)

IDEATION-27 (2027-01-02f, 9f38253), programme 7 (SPOTLED), section 6 item 13 and section 7 row 9, charter v4.

- **Code:** `src/ai_trader/research/spotled/premise.py`. Output: data/research/tiershr/spotled/premise.json (not committed; 77 s; governor light slot, `--mb 700`, 1 thread).
- **No outcome was computed.** No next-day return, no continuation c and no spot-led versus perp-led contrast was formed on any day. The premise reads levels (net and gross taker notional, book coverage, closes), same-day signs for label frequencies, and the same-day cross-coin return correlation for the power worlds. No 2027 spot-share statistic was looked at (the 2027 flow_1m rollup does not exist yet).
- **Untouched:** nothing downloaded, nothing written to the lake, no config, crate, desk code, scripts/ops, loop or process touched.

## 1. What exists on disk

| input the spec needs | on disk | verdict |
|---|---|---|
| spot taker flow, flow_1m venue=bybit category=spot | 20 symbols, 2026-11-07 17:46 .. 2026-12-31 07:40 UTC (54 dates) | exists |
| perp taker flow, flow_1m category=linear | 239 symbols; 18 of the 20 spot coins (PEPEUSDT and PUMPUSDT have no linear leg under that name) | exists for 18 |
| accrual into 2027 | flow_3s (the collector's raw tier) has 20 spot / 238 linear symbols on 2027-01-01 (from 17:19 UTC) and 2027-01-02 (to the time of the run). The collector was down 2026-12-31 07:40 .. 2027-01-01 17:19 UTC. The flow_1m rollup (ai_trader.storage.daily, the desk loop daily_ops) has not run since 2027-01-01: it has waited on the governor for a heavy slot with 2,500 MB since 08:20 UTC (it needs about 4,000 MB free; free RAM has stayed near 2,100-2,600 MB) | accruing in flow_3s; rollup lagging |
| perp premium leg, bars venue=bybit price_type=mark freq=1h | 90 symbols in 2027; 14 of the 20 coins (not BEAM, LIT, PEPE, PUMP, TRUMP, WLD) | partial |
| perp premium leg, bars price_type=index freq=1h | **18 symbols in 2026 and 2027, mostly TradFi (AAPL, NVDA, QQQ, XAU, CL ...); of the 20 coins only BTCUSDT, ETHUSDT and XAUTUSDT** | **missing for 17 of 20 coins** |

**Date units.** event_ts is stored as Arrow `timestamp[ms, tz=UTC]`. A full partition (date=2026-12-30) spans 00:00 .. 23:59 UTC and matches its partition date. (DuckDB's default session time zone is the machine's local zone, which equals UTC in winter but not in summer; the premise sets UTC explicitly, and any read code must too.)

## 2. Counts on Part A / B (levels only)

- **Coin-days with both legs:** 972 on the 18 coins (54 dates each). **Full days** (at least 1,380 of 1,440 minutes on both legs): **26 of 54 per coin** (5 in Part A, 21 in Part B). The collector runs with the laptop awake; the median full-day uptime is 0.48. Every full day also passes book_cov >= 0.9 on both legs (mean book_cov 0.98-0.995).
- **Spot share of gross taker notional** (median over full days): 0.05 (TRUMP) .. 0.34 (AAVE); BTC 0.14, ETH 0.09, SOL 0.08. The spec's net share s = |NS| / (|NS| + |NP|) has medians 0.10 .. 0.42.
- **Label frequencies before the premium clause** (same-day signs and the share against its trailing 30-day median): spot-side agreement 0.26 of coin-days, perp-side 0.31. The premium clause was assumed to halve each (it cannot be evaluated for 17 coins).
- **Same-day cross-coin correlation** of perp log returns on full days: mean pairwise 0.63.

## 3. Realistic forward power (x 0.5, DCHK22)

Planted worlds on the observed design: vol-standardised next-day returns with a common factor (rho 0.63) and Student-t(5) innovations; a coin-day is spot-led with probability 0.13 and perp-led with 0.16; the planted effect is a difference in mean continuation between the two labels, in units of the daily sd. Lines: the widest q95 of (i) labels swapped within coin x week and (ii) a 7-day day-block bootstrap (centred). 200 worlds x 200 draws per cell. Size at effect 0: 0.02-0.07 raw.

| design | coins | usable days in the 178-day window | power x 0.5 at 0.05 / 0.10 / 0.20 sd |
|---|---|---|---|
| the spec as written (index leg) | 3 (BTC, ETH, XAUT; XAUT is gold) | 86 at the observed uptime | 0.02 / 0.06 / 0.08 |
| premium from mark only (no index) | 14 | 86 | 0.05 / 0.07 / 0.26 |
| both flow legs, a substitute premium | 18 | 86 at the observed uptime | 0.05 / 0.10 / 0.28 |
| both flow legs, collector always on | 18 | 178 | 0.09 / 0.18 / 0.41 |

A next-day continuation difference of 0.10 daily sd is large for crypto (daily autocorrelations are a few hundredths), so the realistic power of any design is at or below 0.10, in line with the ideation's 0.04.

## 4. Decision: DIR-SPOTLED-F is not registered

The spec defines perp-led days by a rise in the perp premium, log(mark / index) from the lake's 1h bars. The index collector covers only BTC, ETH and XAUT among the 20 coins, so the registered statistic cannot be computed on the spec's coin list; on the three coins it can, power is about 0.06. The launch brief says not to register when the collectors it needs do not exist, so the id is left unregistered and no window has started.

**What the desk can choose (the user's decision; nothing applied):**

1. **Let it lapse.** Power is at most about 0.10 in every design.
2. **Register by 2027-01-31 with the spec's alternative window 2027-02-01 .. 07-31** and a substitute premium: log(perp mid / Bybit spot mid), the hourly mean of flow_1m's minute mids on the two legs (both exist for 18 coins; same venue, so no cross-exchange index is needed). This changes the definition, so it needs its own registration text; mark / index stays an arm on BTC and ETH.
3. **Extend the index collector** to the 18 coins (config and crates: the user's decision) and register the spec as written for 2027-02-01 .. 07-31.

In every case the flow_1m rollup must catch up: daily_ops is blocked behind a 2,500 MB heavy request. flow_3s holds the raw days meanwhile.

D-SPOTLED-P is registered as a descriptive id in the TIERSHR registration commit (it needs a registry entry to be recorded) and recorded with TIERSHR's results.
