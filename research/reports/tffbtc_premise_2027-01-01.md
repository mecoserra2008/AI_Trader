# TFFBTC premise D-TFF-BTC: CME Bitcoin TFF coverage and point-in-time dating, the CME basis legs, FUTCARRY and C15 reproductions, and the null-world calibration of the basis and crowding rules (2027-01-01)

Programme TFFBTC (IDEATION-21, research/ideation/2027-01-01a_candidates.md, commit eb92584: section 6 items 7 MEC-TFFBTC-BASIS and 17 OSA-COTR-BTC, section 7 row 6 D-TFF-BTC). Premise step only: **no slope of positioning changes on basis changes and no crowding coefficient on real pairs was computed.** The null worlds pair the real positioning series with shifted or surrogate basis series (or shifted crowding with real returns), so no real-pair statistic enters them.

- **Code.** `src/ai_trader/research/tffbtc/` (common, data, stats, premise, run, later; run / later / common / data / stats pinned in `premise.json`: 8c9254242ac08048 / cda1587b254a2c22 / 169bd205babfe240 / 87153f292cdb8b84 / 2b49ea58a2e6c267, sha256[:16] of LF bytes). Tests `tests/test_tffbtc.py` (10, offline, pass).
- **Outputs.** `data/research/tffbtc/premise*.json` (0.02 MB, git-ignored). **15 / 15 checks pass.**
- **Inputs (sha256[:16]).** data/raw/cftc/gpe5-46if.parquet b9ed3da40d4de01e (the ideation's hash), cotx/raw BTC_F e0276e143b7920ed, BTC-USD fd6eaaa5d6e285b5; the lake's Bybit BTCUSDT 1h and funding through FUTCARRY's frozen readers (as of 2026-12-30); casclong/bn1h BTCUSDT.
- **Scope.** Every job ran under the governor (light slot, `--mb 800`, 1 thread), about 1 minute in all. Nothing was downloaded; no lake, raw, config, crate, desk, engine, gate, loop or process was touched. Launched about 22:55 UTC, inside the BiG360 nightly window (light jobs; disclosed).

## 1. D-TFF-BTC: is the file complete, correctly dated and the right contract?

| item | value |
|---|---|
| rows, market | 455 rows, all `BITCOIN - CHICAGO MERCANTILE EXCHANGE` (code 133741), 2018-04-10 .. 2026-12-16 |
| rows per year | 2018 39, 2019-2023 52 each, 2024 53, 2025 52, 2026 51 |
| duplicates | 0 report dates duplicated |
| Micro Bitcoin (133742) | absent: COTX's fetch (`cotx_data.fetch_cot`) asked only for its UNIVERSE codes; the 17 codes in the file are 16 financial futures plus 133741 |
| report weekday | Tue 448, Mon 6 (holiday weeks), Wed 1 (2026-12-16, the twice-weekly regime; 2026-12-14 is a Monday report, and `weekly_keep` keeps the Wednesday one) |
| release rule (FEEDQA's: `cotx_data.release_date`) | release - report = 3 days on 359 reports, 6 on 87, 7 on 7, 2 on 1 (the twice-weekly Wednesday); 94 holiday-shifted; none released after the fetch date 2026-12-22 |
| shutdown reports (release date unknown) | 26: 10 in 2018-12-24 .. 2019-02-26, 16 in 2025-09-30 .. 2026-01-13; **out of every primary** (the basis arm adds them back) |
| used weekly rows | P1 2018-04 .. 2020 133, P2 2021-22 104, P3 2023-24H1 78, P4 2024H2-26H1 89, HO 24 |
| sanity | OI > 0 everywhere, leveraged short <= OI, no nulls; leveraged money net short share median 0.37 (range -0.11 .. 0.66); asset managers net long share median 0.23 |
| cotx panel S_noi (BTC=F) vs this reader | 428 / 428 common reports, max abs difference 0 |

- **Why IDEATION-19 / 20 listed it as missing.** The file is named by the CFTC dataset id (`gpe5-46if`), not the market; COTX pulled BTC=F's code with the financial TFF markets in 2026-12-22. A search by market name finds nothing. IDEATION-21 already corrected the gap list (its section 9 row 7).

## 2. The CME basis and its spot legs (basis only; no positioning in these numbers)

- **Panel.** FUTCARRY's frozen daily panel (`futcarry.data.panel`): the BTC=F close is the 15:00 CT settlement (D-CME-ROLL), the spot leg is the Bybit BTCUSDT 1h LAST close at that minute, tau runs to 16:00 London on the contract's CME last trading day, and D-CME-ROLL's validity rule applies. B = ln(F / P) x 365 / tau. 2,268 rows, 2,152 valid; 108 CME last-trading-day rows (invalid by D-CME-ROLL).
- **No time-aligned BTC price before 2020-03-25 is on disk.** The lake's Binance 1h holds ETHUSDT only, Deribit 1h starts 2020-01-01, bn1h starts 2021-01-01. Before 2020-04-01 the spot leg is yfinance BTC-USD (the spec's named proxy; UTC-day close, 3-4 h after the CME settle).
- **That proxy is mostly timing noise.** Where both legs exist (2020-04 .. 2026-06):
  - daily x_yf - x_by: robust sd 68.5 bp (sd 110 bp);
  - weekly change of the annualised basis (229 common pairs): robust sd 0.234 / yr with yfinance against 0.057 / yr with Bybit; correlation 0.30, so about 9 % of the yfinance leg's weekly variance is basis signal.
  - Consequence: the P1 cell (71 of its 93 pairs use yfinance) has little power. Noise in the regressor attenuates the slope toward 0 and cannot create one, and the null worlds keep the rule's size.
- **Annualisation near expiry.** 24 % of valid rows have tau < 7 days, where 365 / tau exceeds 52 and multiplies the settle-timing noise accordingly. Rule: both endpoints need tau >= 7 days (XFUND's exclusion, FUTCARRY's arm).
- **Weekly pairs.** Consecutive usable reports 5 .. 16 days apart (one skipped report: the expiry-week Tuesday), changes scaled by sqrt(7 / gap), then each series divided by the sd of its previous 26 pairs (>= 8; house rule: vol-standardised). **Pairs: P1 93, P2 80, P3 60, P4 67 (IS 300), HO 19**; 95 are 14-day pairs across a contract change (roll); one report took the basis from the previous day.
  - First version (disclosed): pairs of consecutive reports only. It kept no pair that touched an expiry week, which dropped 46 % of weeks (IS 208). The skip rule was fixed on pair counts, before any slope.
- **Basis level** (median of B at the pairs' later dates): P1 7.3 %, P2 2.3 %, P3 10.9 %, P4 8.6 %, HO 4.5 % a year.

## 3. RB-1 reproductions (frozen code)

| reproduction | result |
|---|---|
| **FUTCARRY carry table** (MEC-CMEPERP-CARRY; `futcarry.run.carry` on the frozen panel, 10,000 month-cluster draws) | exact: E1 -16.44 %/yr [-25.13, -8.45] (629 intervals), E2 +1.15 [-1.11, +3.38] (561), GAP +3.41 [+1.81, +4.96] (224), HO +0.38 [-1.10, +1.83] (111); 1,527 intervals; verdicts contradicts / inconclusive; max abs difference 0 on n, mean, both intervals and NW t |
| **H-STRANGE1-C15's LM-high flags** (`strange1.ex.lm_table / lm_high`) | exact: 71 / 71 expiry flags equal, 60 LM-high (59 IS, the ideation's 59), S_noi difference 0 |
| cotx panel S_noi for BTC=F | exact (section 1) |

The launcher named FUTCARRY's table; the ideation named C15's flags; both were run.

## 4. PS-1(d) for MEC-TFFBTC-BASIS

- **Design.** y = zL (weekly change of leveraged money's net short share of OI, standardised), x = zB. Cell: OLS slope b, circular block bootstrap on pairs (block 6 weeks), percentile 90 % interval, se = sd of the draws, t = b / se.
- **Null worlds (real design).**
  - IS: the real zL against zB circularly shifted by 8 .. 292 pairs (285 worlds) or replaced by an amplitude-adjusted phase-randomised surrogate (AAFT: the real marginal and approximately the real spectrum; 400 worlds).
  - HO: the real HO zL against a random block of the IS zB (400 worlds), or against AAFT of the HO zB (400).
  - Each world runs the pooled cell and the four period cells, with 1,000 draws.
- **The bare rule is liberal** (b > 0 and lb90 > 0):

  | | shift | AAFT |
  |---|---|---|
  | pooled false pass | 8.4 % | 8.5 % |
  | pooled false contradiction | 7.4 % | 4.3 % |
  | period false pass | 8.1-10.2 % | 6.5-9.8 % |
  | pooled coverage of 0 | 84 % | 87 % |
  | HO false pass / contradiction | 9.3 / 10.3 % (block) | 16.3 / 13.8 % |

- **Registered fix: studentized lines**, the more conservative null quantile of t over both families, never looser than +-1.645. The rule is the bare condition AND the line:
  - pooled t > 2.123, contradiction t < -1.686;
  - period contradiction lines: P1 -1.933, P2 -1.786, P3 -1.765, P4 -2.196 (pass lines 1.92-2.04, reported only);
  - HO t > 2.722, contradiction t < -2.527.
  - Sizes after: joint IS supports 5.3 % (shift) / 2.3 % (AAFT), IS contradicts 4.9 / 3.8 %, HO pass 2.5 / 5.0 %, HO contradiction 3.3 / 5.0 %.
- **Power** (planted correlation rho on the real zB with surrogate noise for y):

  | rho | 0.10 | 0.20 | 0.30 |
  |---|---|---|---|
  | IS joint rule | 0.35 | 0.86 | 0.99 |
  | HO (19 pairs) | 0.10 | 0.14 | 0.30 |
  | later read, about 40 pairs in 2027 | 0.15 | 0.29 | 0.54 |

  The ideation's 0.50 was a placeholder. HO power is < 0.5 at every effect, so IP-1 adds **MEC-TFFBTC-BASIS-L** (calendar-2027 pairs). Its lines come from disjoint IS blocks: pass t > 1.791, contradiction t < -1.645, sizes 5.0 / 4.5 % after (bare 8.8 / 6.5 %).

## 5. PS-1(d) for OSA-COTR-BTC

- **Design (H-COTR-1 on CME Bitcoin).**
  - Origin = the close of the first UTC day after the release date.
  - Crowd z = z156 (>= 52 reports) of asset managers' net long share; side s = sign z, c = |z|.
  - y = log(against-crowd realised semivariance over the next 28 UTC days + f), f = 0.01 x 28 x EWMA(0.97) variance.
  - HAR-RS controls (28-day against / with semivariance, 7-day and 84-day variance, all with f terms) and a side dummy; Newey-West lag 4.
  - Daily closes: yfinance BTC-USD before 2021, bn1h BTCUSDT (23:00 UTC bar's close) from 2021.
  - Origins: IS 348 (2019-06-15 .. windows ending before 2026-07-01; P1 81, P2 104, P3 79, P4 84), HO 21 (to 2026-11-21); every origin is after its release; 67 % of IS origins have asset managers stretched long.
- **Null worlds.** The crowding series (s, c) is shifted circularly by 26 .. 322 origins against the return variables (297 worlds; the against-crowd target is recomputed for the shifted side). HO: IS blocks of (s, c) placed on the HO rows, with the IS-fitted baseline (400 worlds).
- **Bare HAC rule sizes.**
  - IS: false pass 5.7 % at t > 1.645, false contradiction 11.8 %.
  - HO: 27 % per side at the t(20) 5 % point (1.725). Overlapping 4-week windows on 21 weekly origins leave the HAC SE far too small.
- **Registered lines.**
  - IS: t > 1.783 / t < -2.155 (sizes 5.1 / 5.1 %).
  - HO: t > 3.779 / t < -3.799 (5.0 / 5.0 %).
  - Leveraged-money arm: IS 1.847 / -2.014, HO 3.116 / -4.113.
  - Later read (about 45 origins in 2027): 2.665 / -2.727 (bare 14 / 13 %, after 5 / 5 %).
- **Power** at a planted partial r of 0.10 / 0.20: IS 0.18 / 0.59, HO 0.08 / 0.09. IP-1 adds **OSA-COTR-BTC-L**, a 2027 read on the frozen IS baseline. It is expected to be inconclusive.

## 6. Family

TFFBTC takes COTRISK's registry label **COTR**; `ledger.family_of('COTR')` on origin's trials.yaml gives **FORECAST**. n_trials: FORECAST 1,715, PROGRAM 14,061.

## 7. Amendments to the ideation (before registration; disclosed)

1. **Spot leg.** The primary uses FUTCARRY's Bybit 1h close at the 15:00 CT settle from 2020-04-01 and yfinance BTC-USD only before it (the spec's proxy is about 91 % timing noise where both exist). Two arms cover the alternatives: yfinance throughout, and Bybit only.
2. **Annualisation and pairs.** tau >= 7 days at both ends. A pair may skip the expiry-week report (14-day pairs across the roll, scaled by sqrt(7 / gap)). A roll-pairs-out arm and a 7-day-only arm check both choices.
3. **Vol-standardised changes** (house rule; the spec wrote raw changes). Raw units are an arm.
4. **Studentized lines** for the CBB rule (liberal at 8-16 %) and for the COTR HAC rule (liberal at 12-27 %).
5. **Point in time.** Shutdown reports are out (FEEDQA's rule) and come back in an arm. The basis is taken at the report date's settle (Wednesday in the twice-weekly regime), not on a fixed Tuesday.
6. **Later reads added (IP-1).** MEC-TFFBTC-BASIS-L and OSA-COTR-BTC-L, both reading calendar 2027 on or after 2028-01-10.
   - They need the weekly CFTC TFF refresh, the cotx BTC_F / BTC-USD refresh and bn1h through 2027-12-31.
   - **These refreshes are user decisions.** Nothing is downloaded by this programme; the Bybit lake accrues passively.
7. **RB-1 ran both reproductions** (FUTCARRY's table and C15's flags).
