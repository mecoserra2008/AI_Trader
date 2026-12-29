# TRENDCOST premise D-TRENDCOST-P (2026-12-29)

Charter v3 PS-1 / RB-1 step for programme TRENDCOST (IDEATION-11, `research/ideation/2026-12-29k_candidates.md` sections 6.9 and 6.12, launch table section 8, item 5; AUD-LATCOST re-screened from round 6). It was run and committed before the registration. It covers reproductions, the entry-lag mechanics, counts, proxy checks, metric sanity and pilots. **No statistic on a TRENDCOST target was computed or printed:** no lag move after a 4h close was summarised (coverage counts only), and no forecast or flat-term error against F_R was computed. The pilots use placebo windows before the close and before the entry, and keep only their standard errors.

Code: `src/ai_trader/research/trendcost/` (common, data, premise, latcost, erfc, record; frozen here). Tests: `tests/test_trendcost.py` (11, offline, pass). Every job ran under the governor (`--mb 1000 --slots light --threads 1 --name trendcost`). Inputs are read-only: PKTAUD's `er_trades.parquet` (sha256 a2e15845...), V1CCOST's `er_fund.parquet`, the Bybit lake (last 1h bars, funding, flow_1m; `Lake.read_asof` at 2026-12-29 12:00 UTC), RELX's stored Binance USDT-M 1m klines (`data/research/relx/binance_klines_1m`), the session journal (timestamps only) and IDEATION-11's D-check outputs. Nothing downloaded, nothing written outside `data/research/trendcost/` (40 KB). Output: `premise.json`, `all_pass: true` (13 gates). Every test run refuses to start without it (`common.gate`), and each test re-checks its sample count against the premise.

## RB-1: the parents' numbers, rebuilt

| check | rebuilt | published | pass |
|---|---|---|---|
| er_trades counts (spec x segment) | A 2,039 / 157, B 2,558 / 187 (4,941) | PKTAUD | yes |
| er_trades re-walked by the frozen trend code (`pktaud.ermeas.symbol_trades`) | BTC 269, LINK 276, HYPE 81 trades; every key column equal | er_trades rows | yes |
| D-KILL-1 (DCHK5) rebuilt with its own code (`dchk5.trend.historical_stream`) | spec A 2,170 trades, mean 0.390269 R; spec B 2,734, 0.351268 R (exact) | the same | yes (but see the finding below) |
| AUD-ER-FUND's F_R rebuilt for all 4,941 trades (`v1ccost.fund` at its read time) | max abs difference against er_fund.parquet 0.0; IS 0.050428 R, HO 0.018526 R | 0.0504 / 0.0185 | yes |
| F_R on three trades | BTC 2020-04-24 08:00 long 0.17099 R; LINK 2020-11-20 08:00 0.49201 R; HYPE 2025-01-30 20:00 0.00500 R | er_fund rows | yes |
| D-FUND-BASE re-derived (its logic, its writer not called) | HO longs: 2,418 of 6,570 settlements at the baseline, 91.12 % of F_R | the same | yes |
| D-V1C-FWDFUND | read: result `match` (the forward v1c' books funding; the ideation's premise was wrong) | ideation11 | yes |
| COSTSESS posting lags (`costsess.pegt.posting_times`) | 179 sessions; as_of median 9.23 min; decided_at median 13.22, p10 10.83, p90 23.58 | the same | yes |
| sigma_4h recovered from the stop (|ln(stop / entry)| / 4) vs trend_sleeves' stop sigma at the entry close | 3 trades, differences 0 to 1.4e-17 | | yes |

**Finding (D-KILL-1, DCHK5; not a TRENDCOST id).** D-KILL-1's "historical walk" is `trend_sleeves.stream` at FORWARD_START with `walk_start=None`. The stream's 1h stop path (`path_1h` / `prefetch`) starts at `WALK_START` (2025-11-27), so that walk checks **no stop before 2025-11-27**. The entry list is unchanged (a stop's re-arm condition and the signal exit are the same event), so the trade count matches er_trades (2,170 / 2,734), but 972 / 955 er_trades stop exits become later signal exits. Mean net R is 0.390 / 0.351 there against 0.317 / 0.283 on er_trades. D-KILL-1's kill-rule probabilities (P(kill) at 100 trades) were computed on that stop-less distribution. Re-running D-KILL-1 on er_trades is the desk's call; nothing was changed.

## Entry-lag mechanics (PS-1 (c)), read from the live code

- Slots `decision.SLOT_HOURS` 0 / 4 / 8 / 12 / 16 / 20 UTC; session `DEADLINE` 30 min; the trend entry is a limit pegged to the touch for `PEG_WINDOW_MIN` 15 min from the hand-over; the stop is 4.0 x sigma_risk_next (`STOP_K`) from the entry. The stream (H-WS16-15, er_trades) enters at the 4h close price.
- **Live hand-over.** The real posting time is the session's `submitted.json` decided_at: median 13.2 min after the close (p10 10.8, p90 23.6). The ideation's "38-90 minutes" came from D-PKT-2's session counts per slot hour (COSTSESS's correction). The registered primary lag is **13 min** (the median, floored to the minute grid; gate `lag_primary`).
- **Paper fill.** `crates/atx/src/exec_intents.rs:106-107` `effective_ts` rounds the intent time up to the 1h grid, so a pegged paper entry fills at the open of the 1h bar starting at close + 60 min (trend_sleeves.py:13). This is a reported arm.
- **Exits.** Signal exits are rule exits sent by the harness at prepare (trend_sleeves.py:16); the paper book fills them at the next 1h open too. Exit-side lag is an arm (IDEATION-11 VAR R37).
- Recorded AI sessions (all, no COSTAUD window): 185, 2026-11-14 08:00 .. 12-29 20:00, decided_at median 13.1 min, p90 23.3. 11 holdout entries fall on a recorded slot (arm `real_decided_at`).

## The sub-hour price: a named proxy (PS-1 (b))

The lake holds no sub-hour Bybit price for 2021-2026 (Bybit 5m / 15m bars exist only for BTC / ETH and stop in 2026). The registered proxy is RELX's Binance USDT-M 1m klines: price at T = the close of the 1m kline opening at T - 1 min; the move is Binance's own (B(c + 13 min) / B(c)), applied to the Bybit entry price.

- Coverage: 20 of the 23 Universe L coins (**TRXUSDT, ATOMUSDT, ETCUSDT have no Binance klines**; their 677 trades are outside the primary). Common end 2026-12-28 00:00.
- Rule fixed in code before the checks ran: Binance's 60-minute move must track Bybit's (Pearson >= 0.95, median |difference| <= 5 bp, |mean difference| <= 0.5 bp per segment), and Binance's 13-minute move must track Bybit flow_1m's (Pearson >= 0.90, |mean difference| <= 0.5 bp). On failure the premise fails and the block is re-specified.

| check (unsigned moves at every 4h close, not entries) | n | Pearson | median abs diff | mean diff | pass |
|---|---|---|---|---|---|
| Binance vs Bybit 1h open, 60 min, IS (2021-07 .. 2026-06) | 197,481 | 0.9987 | 2.11 bp | -0.004 bp | yes |
| Binance vs Bybit 1h open, 60 min, HO (2026-07 .. 12-27) | 21,600 | 0.9994 | 1.41 bp | -0.060 bp | yes |
| Binance vs Bybit flow_1m close, 13 min (2026-11-07 .. 12-27, 20 coins) | 4,240 | 0.9850 | 1.54 bp | -0.144 bp | yes |

## Counts (no move computed)

| segment | trades | entry days | primary (Binance at c and c + 13) | other Binance lags (9, 24, 38, 60, 90) | Bybit paper fill | signal exits (Binance 13 / Bybit 60) | on a recorded slot |
|---|---|---|---|---|---|---|---|
| pre (2020-03 .. 2021-06, outside the test) | 129 | 93 | 93 | 93 | 129 | 49 / 61 | 0 |
| llm_in_sample (2021-07-01 .. 2026-06-30) | 4,468 | 1,294 | **3,879** (A 1,715, B 2,164) | 3,879 | 4,468 | 1,990 / 2,295 | 0 |
| clean_holdout (2026-07-01 .. 12-29) | 344 | 105 | **292** (A 134, B 158) | 292 | 344 | 135 / 157 | 11 |

Every IS / HO entry price equals the Bybit 1h close at its 4h close (4,468 / 344).

## Metric sanity (PS-1 (d)): the bound, in R, bp and sigma

**A premise correction.** The ideation states the TOST bound as 0.02 sigma_4h and calls it "about 0.02 R at a 1-sigma-per-R scale: the E[R] materiality". The stop is 4 sigma_4h away plus the round-trip cost, so 1 R is about 4.19 sigma_4h (median R per sigma 0.2388 in both segments). Round 6's literal bound is therefore **0.0048 R** (2.9 / 2.6 bp at the median trade), four times stricter than the E[R] materiality it was meant to be. The E[R] materiality, **0.02 R**, is 0.084 sigma_4h, or **11.8 bp (IS) / 10.6 bp (HO)** of price at the median trade (p10-p90 6.7-20.0 / 4.1-16.1 bp). The registration states the bound in R (0.02 R, as PKTAUD's AUD-ER-MEAS TOST) and keeps round 6's 0.02 sigma_4h as an arm.

| segment | sigma_4h median (p10, p90) | R per sigma_4h | 0.02 R in bp (median) | 0.02 R in sigma_4h | 0.02 sigma_4h in bp / R |
|---|---|---|---|---|---|
| IS | 145 bp (81, 247) | 0.2388 | 11.8 | 0.084 | 2.9 / 0.0048 |
| HO | 128 bp (49, 198) | 0.2388 | 10.6 | 0.084 | 2.6 / 0.0048 |

## OSA-ERFUND-FC inputs (counts and burn-in)

- Forecast at entry: side x the coin's mean rate over settlements in (entry - 7 d, entry] x (the spec's median hold of trades closed in (entry - 365 d, entry] / the interval in force) x entry / (|entry - stop| + entry x 10.8 bp). Flat: the side's mean F_R over trades (both specs) closed in (entry - 365 d, entry]. At least 30 closed trades in each window.
- Usable: IS 4,529 of 4,597 (68 early trades lack 30 trades of history; first usable entry 2021-03-01), HO 344 of 344. Weeks 266 / 23. Longs 2,164 / 174. Funding interval at entry: IS 8 h 4,476, 4 h 48, 2 h 5; HO 8 h 327, 4 h 17. Spec median hold 56-220 h (IS median 80 h), 60-168 h (HO median 64 h). 21 settlements in the median 7-day window.

## Pilots (PS-1 (e); placebo windows, SEs only)

- **AUD-LATCOST.** Placebo: the same entries' move over the 13 minutes **before** the close (Binance), and over the 1h bar ending at the close (Bybit), signed by the side; day-cluster bootstrap SD of the mean.

| | IS SE | IS power at true 0 / 0.01 | HO SE | HO power at true 0 / 0.01 |
|---|---|---|---|---|
| 13 min, in R, bound 0.02 R (registered) | 0.0018 R | 1.00 / 1.00 | 0.0047 R | **0.99** / 0.68 |
| 13 min, in sigma_4h, bound 0.02 sigma (round 6 arm) | 0.0073 | 0.73 / 0.39 | 0.020 | 0.00 / 0.00 |
| paper fill (60 min), in R, bound 0.02 R | 0.0046 R | 0.99 / 0.70 | 0.022 R | 0.00 / 0.00 |

  At round 6's bound the holdout can never pass (it would need an SE below 0.012 sigma, about 11 times today's holdout). At 0.02 R the holdout power is 0.99, so **IP-1 does not require AUD-LATCOST-L**.
- **OSA-ERFUND-FC.** Placebo target: the funding the same position would have paid over (entry - hold, entry] at a constant price, with forecast and flat formed at entry - hold; stationary week bootstrap SD of the MAE-improvement ratio: IS 0.048 (n 4,517), HO 0.070 (n 344). Power of the registered rule at a true 15 % improvement: IS 0.85, **HO 0.70** (0.89 at 20 %). HO power is at least 0.5, so the charter's 0.20 cap applies and **no later read is required**.

## Seen before registering (disclosed)

Counts, coverage, the proxy agreement, sigma_4h and bound conversions, D-KILL-1's stop-less walk, and the placebo SEs and powers above. The decision to state the AUD-LATCOST bound in R was taken after the placebo powers at both bounds were seen; its reason is the conversion error, and round 6's literal bound stays as a reported arm. Already public: AUD-ER-FUND's F_R distribution and D-FUND-BASE.

## Mistakes in this step (also in the diary)

- **The first D-KILL-1 gate used the wrong method.** The first run rebuilt D-KILL-1 from er_trades (trades closed by FORWARD_START): the count matched (2,170) but the mean did not (0.317 vs 0.390), and the gate failed. D-KILL-1 is now rebuilt with its own code (exact), and the difference is reported as the finding above. No TRENDCOST target was touched by either run.
- **The bound conversion** (above) is the ideation's, carried from round 6; it was caught by the sanity step before registration.
