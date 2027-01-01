# FCROWD premise (D-FCROWD-P): the card's funding point reproduces exactly, its real window is 200 prints (not 90 days), it fires on 70-78 % of spec A trades within hours of entry, and the overlay gets calibrated thresholds with almost no power

**Status.** Premise of IDEATION-21 2027-01-01a (eb92584) programme 7 FCROWD, charter v4. Committed alone, before registration and before any FCROWD statistic.
- **Code.** `src/ai_trader/research/fcrowd/` (`common`, `premise`, `run`, `later`). `run.py` and `later.py` are frozen at this commit. Tests: `tests/test_fcrowd.py` (8, offline, pass).
- **Outputs.** `data/research/fcrowd/premise*.json` (about 2 MB, git-ignored).
- **How it ran.** Every job ran under the governor (light slot, `--mb 800`, 1 thread). Nothing was downloaded. No lake write. No config, crate, desk code, scripts/ops, engine, gate, loop or process was touched. The desk's `challenge` module and EDGE20's code were imported, never edited.
- **Not computed here.** No card-exit R and no difference between the card exit and the signal exit. The real trigger was used only for counts (how often and how soon it fires). The placebo worlds below compute d at time-shifted triggers, but each placebo d vector was centred per era before use, and no placebo mean was printed or stored.

## 1. What the card's rule is, as coded

`src/ai_trader/desk/challenge.py` (challenge3d.v1) scores P_funding = 1 against an open position when the last funding print sits at or above the 90th percentile of its window for a long, or at or below the 10th for a short. The window is not the "trailing 90 days" the ideation and the card's docstring describe. `Data.funding` fetches the last **200** Bybit prints (`desk.public.Bybit.funding_history`, limit 200). `funding_features` then keeps prints with `event_ts > as_of - 90 d`, but 200 prints never span 90 days. The effective window is **66.3 days at an 8 h interval and 33.2 days at 4 h**, which is what every stored card's `window_days` shows. Two more properties of the code matter:
- pct = share of kept prints with rate `<=` the last one, rounded to 3 decimals. Ties count. When funding sits at the 0.01 % base rate and nothing higher printed in the window, the last print is at **p100**. So in a calm uptrend the long trigger fires on every card.
- P_funding is **one point**. On its own it never produces the card's "tighten stop / scale out" advice. That advice comes only with the verdict "reversal warning" (score >= 5, or M_level 2 and score >= 3). The ideation's primary tests the point itself as an exit. The core reversal verdict is an arm (section 5).

**Amendment 1 (before registration, disclosed).** The registered trigger is the rule as coded: the last 200 prints known at the close, the 90-day filter, >= 5 prints, 3-decimal rounding and `score_points`' thresholds. The ideation's literal 90-day window is an arm. The two fire on nearly the same trades (table below).

## 2. Checks (9 / 9 pass)

| check | result |
|---|---|
| EDGE20's stream | 20 symbols; 1,950 closed trades, 6 open at the data end |
| RB-1: EDGE20's counts | closed 560 / 469 / 790 / 131, open 0 / 0 / 0 / 6: **exact** |
| RB-1: three stored desk cards | rebuilt by the frozen `funding_features` + `score_points` from allperp Bybit funding (the last 200 prints at the card's as_of): SOLUSDT short 2026-12-11 01:39 (p7, 1 point), UNIUSDT short 2026-12-15 00:21 (p100, 0 points), ENAUSDT long 2026-12-28 08:15 (4 h interval, window 33.2 d, p100, 1 point). Last rate, interval, window days, pct and points are all **exact** |
| the same rebuild on every stored open card | **1,453 / 1,453** cards match pct and points (no card's coin lacked a Bybit file) |
| RB-1: the history replica | `common.pct_at` (vectorised) equals the frozen `funding_features`' pct on 400 random (symbol, 4h close) points of Binance funding: max diff **0**, no NaN mismatch |
| funding for every symbol | Binance prints (relx `binance_funding` to 2026-11-30 plus `binance_funding_rest` to 2026-12-29 08:00) for all 20 symbols; each at its own interval (SOL 8 h with 2 h / 4 h spells; ENA and HYPE 4 h) |
| pct coverage | 100 % of the trades' candidate closes carry a pct in every era |
| firings | >= 30 in every IS era (395 / 334 / 618) |
| RB-1: EDGE20's thresholds | EDGE20's real-noise worlds regenerated with EDGE20's seeds give its registered design-null t thresholds: **exact** |
| design null calibrated | false pass and false contra <= 5 % on all four null families in every era (by construction) |

**Point in time.** A Binance print is known at max(calc_ts, ts + 1 ms), so a print settling at a 4h close is not used at that close. Observed calc_ts lags are 26-47 ms. Bybit prints on the stored cards are settled well before the cards' hh:15 as_of.

**Proxy (ideation PS-1 rule (b)).** History uses Binance funding for the desk's Bybit funding. Binance's base rate is the same 0.01 % per 8 h, so the p100 tie behaviour carries over. The later read uses the card's own venue (the lake's Bybit funding).

## 3. Counts (no R)

Closed trades on which the trigger fires at a 4h close strictly after entry and strictly before the trade's own exit:

| era | closed (long / short) | fired (long / short) | share | fired at the first close (entry + 4 h) | hours to first firing q25 / q50 / q75 | arm: 90-day window fired | arm: core reversal verdict fired |
|---|---|---|---|---|---|---|---|
| E1 2021-22 | 560 (245 / 315) | 395 (171 / 224) | 0.71 | 145 | 4 / 12 / 52 | 389 | 343 |
| E2 2023-24H1 | 469 (242 / 227) | 334 (187 / 147) | 0.71 | 142 | 4 / 8 / 48 | 323 | 296 |
| E3 2024H2-26H1 | 790 (375 / 415) | 618 (304 / 314) | 0.78 | 296 | 4 / 8 / 20 | 608 | 513 |
| HO 2026H2 | 131 (63 / 68) | 101 (58 / 43) | 0.77 | 62 | 4 / 4 / 16 | 100 | 79 |

The trigger is not an occasional crowding alarm on spec A. It fires on most trades, for both sides, usually within a day of entry, and at the very first close on 26-47 % of trades. That is what one expects mechanically: spec A enters after a trend has run, and by then funding on the trend side is at the top (or bottom) of a 66-day window, often tied at the base rate. As an exit, the point mostly means "leave a few hours after entering". TSTOP and EDGE20 showed that early exits cut spec A's payoff, because all of its winners are held for more than 72 h. **Five of the six trades open in HO fire too** (LTC long, NEAR short, SUI short, ENA long, HYPE long).

## 4. PS-1(d): the reading and its null

The ideation's reading is EDGE20's block label-swap randomisation with identical entries. EDGE20 showed that this test false-passes 10.6-20.2 % on real-noise worlds. On this programme's placebo worlds it is miscalibrated again: false contra **13.7 / 13.0 / 24.7 %** on left-skewed worlds and false pass **14.3 / 14.7 / 25.3 %** on right-skewed worlds (E1 / E2 / E3; HO 6.7 / 7.7 %).

**Amendment 2 (before registration, disclosed): the registered reading is the studentized t from real-noise nulls of both skews plus placebo structures** (the EDGE20 / TSTOPX / CLUSRISK construction). t = D / se (CR1 over 30-day entry blocks; `edge20.common.t_stat`). pass iff D > 0 and t > hi; contra iff D < 0 and t < lo. hi and lo are the widest q95 and q05 of t over four families:
1. EDGE20's real-noise worlds, regenerated exactly: +-(R - mean R) of the signal-exit arm, 30-day block sums resampled as whole blocks, 1,000 per sign. These are the same trades and the same blocks.
2. Placebo-structure worlds. Every symbol's trigger series is shifted by the same whole number of days (96-436 days, circular over each symbol's funding span; 40 shifts). The resulting per-trade d = R(placebo exit) - R(signal exit), funding paid included, is centred per era. Both signs are used, with 250 block resamples per shift (10,000 per sign). The placebo triggers fire on 52-75 % of trades, against 71-78 % for the real one.

| era | blocks | EDGE20 q05 / q95 (left; right) | placebo q05 / q95 (left; right) | **registered lo / hi** |
|---|---|---|---|---|
| E1 | 23 | -1.29 / +2.75; -2.99 / +1.29 | -3.41 / +1.27; -1.26 / +3.42 | **-3.412 / +3.422** |
| E2 | 19 | -1.47 / +3.33; -3.08 / +1.40 | -5.79 / +1.36; -1.39 / +5.29 | **-5.788 / +5.286** |
| E3 | 25 | -1.31 / +4.31; -4.33 / +1.30 | -4.68 / +1.28; -1.23 / +4.62 | **-4.676 / +4.619** |
| HO | 6 | -2.86 / +1.81; -1.92 / +2.90 | -3.73 / +1.90; -1.87 / +3.79 | **-3.729 / +3.789** |

The placebo d's (truncated winners) are far more skewed than EDGE20's R proxy, which is why the placebo family sets every threshold. The ideation's contradiction clause (p_lo < 0.05) is read as t < lo.

**IP-1 power** (each family shifted by the effect per trade, t recomputed; the smaller over families):

| effect (R per trade) | E1 | E2 | E3 | HO |
|---|---|---|---|---|
| pass at +0.05 / contra at -0.05 (the ideation's MDE) | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.014 / 0.014 |
| pass at +0.10 / contra at -0.10 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.015 / 0.016 |
| contra at -0.50 (EDGE20-sized; context) | 0.011 (placebo-left family alone 0.42) | 0.00 (0.08) | 0.00 (0.36) | 0.037 (0.17) |

The ideation's "realistic power 0.30 on the contradiction side" does not survive calibration. Only an effect far beyond -0.5 R per trade could contradict. **Expected verdict: inconclusive on both segments.** HO power 0.014 < 0.5, so an IP-1 later read is registered: **OVL-FCROWD-EXIT-WS16-L**. It uses entries from 2027-01-04 .. 06-28 on the lake's Bybit universe-L stream (EDGE20's frozen 2027 stream) with the lake's Bybit funding, the card's own venue, and is read on or after 2027-09-14 (`fcrowd.later.read_exit`, frozen here).

## 5. Arms (no verdict weight)

- **Tighten instead of exit.** At the trigger close the stop moves to close x exp(-side x 2 sigma_4h) if that is tighter. The 1h bars from that close to the trade's own exit are then checked against the new stop (a gap fills at the open).
- **The card's core reversal-warning verdict** (`verdict_of` on CORE_KEYS). M_level and M_slope come from spec A's s (a = side x s; slope over six 4h closes), M_stop from the stop distance in sigma_4h, P_funding as above. P_oi is missing on history and scores 0, as the card scores missing inputs. This verdict fires on 61-65 % of trades.
- **The literal 90-day window.** All prints of the last 90 days.
- **HO with the 6 open trades marked at the last close.**
- **Dropped (time budget; disclosed):** the ideation's Bybit-funding arm on the by4h stream (2024-12 .., one regime). The later read covers Bybit funding on 2027 data instead.

## 6. Families, multiplicity, tier3a

`ledger.family_of` on origin's trials.yaml maps 'TRISK' to TREND_OVERLAY (N 167; the overlay, as EDGE19 / EDGE20 / TSTOPX) and 'DESKAUD' to FORECAST (N 1,715; D-FCROWD-P, descriptive, not counted). PROGRAM N is 14,061. There is one id, so Holm is the id's own p. Sidak applies at TREND_OVERLAY and PROGRAM. tier3a is possible only after a clean holdout pass net of every cost (SC-1).

## 7. Seen before writing (disclosed)

Every number in the EDGE20, TSTOP, TSTOPX and CLUSRISK reports, in particular:
- the unconditional 72 h stop's D of -0.178 / -0.740 / -0.147 / -0.452;
- winners keep 24-31 % of their R under it;
- the conditional stop's D is negative everywhere.

All stored desk cards (the 1,453 open-card funding blocks were read for RB-1). The premise's counts, firing timing, null thresholds and powers.

## 8. Mistakes / deviations

- The ideation's "trailing 90-day window" describes the card's docstring and `funding_features`' filter, not the fetch. The code's window is 200 prints. This was fixed by registering the rule as coded (amendment 1).
- The ideation's power estimate (0.30) was a guess made before calibration. The calibrated power is about 0 (section 4).
- The ideation's launch note said "after TSTOPX, --mb 1000". The programme ran at `--mb 800` as instructed (peak well under it).
