# TCAL: option cost calibration from Tardis.dev free first-of-month Deribit quotes (2026-12-24)

**Research and paper only. Options are not authorised live.** No orders were sent and nothing was written to a venue. This is a historical study, not a market read.

**Records**
- Registered before any TCAL statistic: block TCAL, commit **048d031** (draft `research/hypotheses_pending/TCAL.yaml`). Prior OPTX / OPTW1 / OPTW1-R results are disclosed in the block.
- 20 result rows; diary 2026-12-24.
- Code: `src/ai_trader/research/tcal/` (`download.py`, `analyse.py`, `record.py`). Tests: `tests/test_tcal.py`.

**Licence and data handling**
- Tardis.dev ToS §9.1–9.5 applies: internal research is allowed; **no redistribution**; derived data only in reports or as ≥ 10-minute aggregates.
- The repo is public. Every Tardis-derived file stays under `data/` (git-ignored) and none is committed. **This report contains aggregate statistics only.**
- Licence notes were added to `docs/DATA_SOURCES.md` and `config/datasources.yaml`.

## Plain-language summary

**1. Deribit's real quoted spreads are about twice what our cost model assumed.**
- The VOLX half-spread model drives every OPTX and OPTW1 option cost. It understates the half-spread quoted on Deribit by a factor of **2.0 for BTC** (2.2 at 08:00 UTC) and **2.4 for ETH** (2.8 at 08:00).
- It understates it in every tenor × delta bucket but one.
- Example: a BTC ATM option with 3–10 days to expiry quotes a half-spread of **2.9 % of mid** (median); at 1–2 days, 6.1 %.
- The print-based proxy (median |print − mark|) is closer, but quotes are still **1.5×** wider than it.
- **How to read this.** Trades happen inside the quoted spread: the proxy measures what traded, the quotes measure what an impatient taker pays. The truth for our size lies between the two.

**2. Working option orders passively helps a little, and only near the money.**
- A sell order resting at the ask of a BTC ATM 3–10 day option is hit within the hour **24 %** of the time; a buy at the bid, 28 %. Across all options the rate is 9 %.

**3. The SVI surface is slightly rich even against the real mid.**
- BTC: +0.45 vol pts at 7 days (p 0.014) and +0.72 at 30 days (p < 0.001).
- ETH: medians are +0.4 at both tenors. The registered means are not significant because a few bad quotes skew them.
- Against the **bid** (what a seller actually gets), SVI is **1.2–2.1 vol pts** rich (medians).
- So SVI-priced short-vol tests were optimistic, by the bias plus the spread.

**4. Short vol does not survive the calibrated (quoted) costs.**

| book | calibrated cost (IS) | proxy cost, same trades | verdict |
|---|---|---|---|
| H-OPTX-1 replica: always-on BTC weekly short straddle, 2020–26 | −0.19 %/wk | +0.01 | inconclusive |
| — at 1.5x costs | −0.44 (t −3.3) | | |
| OPTW1 B7 headline (gated) | +0.02 (p 0.39) | | inconclusive |
| OPTW1 B1 daily headline | −0.49 (t −3.9); HO −1.51 | | **contradicts** |
| Always-on B7 with the maker perp hedge | −0.08 | +0.10 | inconclusive |

**5. Selling monthly straddles at real quotes on the first of the month loses for ETH and is flat for BTC.**
- BTC straddle IS −0.39 %/month (p 0.76); BTC strangle +0.19 (p 0.34).
- ETH straddle IS −1.19 %/month (t −1.9; **contradicts** under the registered rule, with one holdout trade); ETH strangle −1.03.
- This test is **low power** by construction: 71 IS trades per cell and 1 HO trade.

**6. Bottom line.**
- On calibrated costs, the crypto short-vol family we tested is cost-dominated: OPTX, OPTW1 and this monthly test.
- What remains true:
  - the maker *perp* hedge saving (H-OPTW1-7);
  - the forecasters' information about the VRP at 1 day.
- Neither is a strategy at taker option costs.
- **The edge would have to come from executing the option legs passively**, which needs order-book data (paid) and a real queue model.

## Data

**Download**
- **Quotes:** 81 of 93 first-of-month days (2019-04-01 .. 2026-11-01), BTC and ETH options.
  - 72 days enter the panel: before 2020 there is no SVI fit / perp splice.
  - **16.75 GB downloaded** (8 runs, one file at a time, each temp `.csv.gz` deleted after parsing).
  - Final dataset **81 MB** of hourly aggregates, plus 18 MB of TCAL working files.
- **Missing days (12):** 2025-10, 2025-12, 2026-02 .. 2026-09, 2026-11 and 2026-12 (the 1st of each month).
  - After ~16.8 GB the free endpoint returned HTTP 429 code 277, "This account has reached its data transfer limit", with Retry-After ≈ 29.7 days. That is a quota, not a burst limit.
  - The downloader now stops on such a reply instead of retrying. A resume after the quota resets (~2027-01-23) would fill these days.
  - **Consequence:** holdout coverage is **one day** (2026-10-01). Every HO statistic below rests on it.
- **options_chain (2020-01, 2022-01, 2024-01):** not downloaded (same quota). The registered IV-inversion validation could therefore not be run.
  - Our inverted IVs use F = S·exp(b·τ), with S the perp-splice open and b the day's SVI basis.
  - That carries small basis error for long tenors and is the main unvalidated assumption.

**Panel**
- The prevailing top of book at 00 / 04 / 08 / 12 / 16 / 20 UTC: 398,804 instrument-hours, 72 days, BTC 130,671 and ETH 120,806 with valid IV and buckets.
- Spread statistics are taken at the hour start, a ≥ 10-minute aggregate.

**Storage and RAM rules (all held)**
- Free disk stayed ≥ 20 GB (70 GB free at the end).
- Dataset ≤ 2 GB.
- `data/lake` and `data/research/options*` were never touched; a code guard refuses those paths.
- 800–900 MB governor caps.
- The first parser (pyarrow streaming plus event-level hourly buffers) peaked above 1.2 GB on 50 MB files. It was replaced by 16 MB text chunks reduced to minute snapshots (peak ~350 MB).

## H-TCAL-1: quoted half-spread vs the VOLX model and the print proxy

The ratio is the day-clustered mean of per-day medians of ln(quoted half / model half). exp(ratio) gives the multiple.

| bucket (all IV regimes) | BTC ratio (t) | BTC quoted half, median % of mid | ETH ratio (t) | ETH quoted half % |
|---|---|---|---|---|
| ≤ 2d, Δ 0.40–0.60 | +0.52 (6.1) | 6.1 % | +0.76 (7.4) | 5.9 % |
| 3–10d, Δ 0.40–0.60 | +0.85 (8.8) | 2.9 % | +0.96 (11.0) | 2.8 % |
| 3–10d, Δ 0.25–0.40 | +0.57 (17.1) | 3.9 % | +0.67 (9.2) | 3.9 % |
| 3–10d, Δ 0.10–0.25 | +0.28 (9.9) | 6.3 % | +0.33 (7.1) | 6.4 % |
| 3–10d, Δ < 0.10 | +1.04 (18.9) | 20 % | +1.12 (16.9) | 20 % |
| 11–45d, Δ 0.40–0.60 | +1.04 (23.2) | 1.6 % | +1.26 (18.2) | 1.6 % |
| > 45d, Δ 0.40–0.60 | +0.25 (5.3) | 1.4 % | +0.52 (7.9) | 1.5 % |
| > 45d, Δ 0.25–0.40 | +0.09 (2.0) | 1.6 % | +0.38 (5.3) | 1.7 % |
| **all** | **+0.71 (22.1)** | 4.5 % | **+0.88 (16.9)** | 5.0 % |
| all, 08:00 UTC | +0.81 (27.2) | | +1.03 (16.6) | |

- **Verdict (registered descriptive rule).** The VOLX model understates the quoted half-spread in 31 of 32 coin × bucket cells (ratio > 0.10, p < 0.05). The exception is BTC > 45d Δ 0.25–0.40 (+0.09).
- **Against the print proxy** (BTC, matching instrument-hours): +0.40 (t 18.8), i.e. quotes are 1.49× the proxy. The ratio ranges from +0.23 (wings) to +0.72 (long-dated ATM).
- **Calibrated model** (per coin, OLS of ln(quoted half / mid) on [1, min(|ln K/S|, 0.5), ln dte, ln iv], IS days):
  - BTC: β = (−1.71, +4.28, −0.60, +0.50); R² 0.57 IS, 0.73 HO (1 day); HO mean log error +0.36 (quotes on 2026-10-01 wider than the model).
  - ETH: β = (−1.97, +4.12, −0.54, +0.53); R² 0.48 / 0.58; HO error +0.07.
  - Unlike VOLX (IV coefficient −1.01), quoted spreads **rise** with IV (+0.50 / +0.53): in stress, makers widen.

## H-TCAL-2: maker fill rates at the touch (BTC)

| bucket | sell at ask, filled within 1 h | buy at bid | sell at mid | instrument printed in the hour |
|---|---|---|---|---|
| ≤ 2d, Δ 0.40–0.60 | 29 % | 41 % | 37 % | 63 % |
| 3–10d, Δ 0.40–0.60 | 24 % | 28 % | 30 % | 49 % |
| 3–10d, Δ 0.25–0.40 | 29 % | 37 % | 36 % | 64 % |
| 11–45d, Δ 0.25–0.40 | 17 % | 22 % | 24 % | 41 % |
| > 45d, Δ 0.40–0.60 | 4 % | 4 % | 6 % | 10 % |
| all | 9 % | 13 % | 13 % | 24 % |

- **Rule.** A fill counts if a non-block print in the hour trades at or through the limit.
- **Limits of the rule.** It ignores queue position, so it is an upper bound for a resting order. It also ignores RFQ/block liquidity, which may be a lower bound for size.

## H-TCAL-3: SVI ATM vs the real book at 08:00 (vol pts, SVI − quoted)

| | vs mid, mean (t, p) | vs mid, median | vs bid, median | days |
|---|---|---|---|---|
| BTC 7d | +0.45 (2.5, 0.014) | +0.31 | +1.50 | 72 |
| BTC 30d | +0.72 (5.5, < 0.001) | +0.40 | +1.22 | 71 |
| ETH 7d | +0.08 (0.09, 0.93) | +0.40 | +2.11 | 71 |
| ETH 30d | −2.52 (−0.76, 0.45) | +0.36 | +1.41 | 70 |

- **Verdict (registered rule on the mean).** SVI is rich for BTC at 7 and 30 days. ETH is not significant.
- The ETH means are driven by 3–4 days with stale or one-sided quotes that produce absurd mid IVs: 2021-10-01 30d (330 % mid IV) and 2023-10-01 7d. **The medians (information only) are +0.4 for both coins and tenors.**
- A quote-quality filter was not registered, so the registered means are reported as they came out.
- The BTC per-year mean gap fell from +1.7 (2020) to about 0 (2024–26), consistent with the print-based audit.

## H-TCAL-4: books re-priced with the calibrated half-spread (BTC at prints, mid = Deribit mark)

| id | book | IS %/wk (t, p) | HO | 1.5x IS | proxy cost IS / HO | verdict |
|---|---|---|---|---|---|---|
| 4a | H-OPTX-1 replica: always-on B7, D24 taker, 2020-01 .. 2026-12 | −0.188 (−1.40, 0.92) | −0.138 | −0.442 (t −3.3) | +0.014 / −0.041 | inconclusive |
| 4b | OPTW1 B7 headline (M2, demeaned, c 0.25) | +0.016 (0.27, 0.39) | +0.070 | −0.032 | +0.048 / +0.075 | inconclusive |
| 4c | OPTW1 B1 headline | −0.489 (−3.95) | −1.512 | −0.786 | −0.173 / −1.232 | **contradicts** |
| 4d | always-on B7, D24 maker-chase perp hedge | −0.079 (−0.56, 0.71) | −0.108 | −0.274 | +0.104 / −0.012 | inconclusive |
| 4e | ETH E7 headline / always-on maker, SVI minus measured bias, calibrated ETH half (model-dependent) | +0.043 / −0.085 | −0.108 / +0.104 | | | inconclusive / inconclusive |
| 4f | 4d with expected-value maker option entry (fill p 0.24 at the ATM 3–10d touch) | +0.044 | −0.032 | | | information |

**Notes on the table**
- **4a calibrated minus proxy:** −0.20 %/wk (t −4.7), every year 2020–2024 negative under the calibrated cost.
- **DSR:** about 0 everywhere (N 455).
- **Tails (4a):** worst week −13.2 %, CVaR99 −11.2 %, max drawdown −88 % of capital over 2020–26 at 1x notional.

## H-TCAL-5: first-of-month monthly short at real quotes (LOW POWER)

Structure: sell the ATM straddle / 25Δ strangle of the Friday expiry nearest 28 days at the prevailing best bids at 08:00, with a daily taker hedge, held to expiry.

| cell | IS n | IS %/month (t, p) | IS at mid | half-spread paid, median % of capital | HO (1 trade) | verdict |
|---|---|---|---|---|---|---|
| BTC straddle | 71 | −0.39 (−0.70, 0.76) | −0.21 | 0.17 % | +1.30 | inconclusive |
| BTC strangle | 71 | +0.19 (0.41, 0.34) | +0.33 | 0.13 % | +1.62 | inconclusive |
| ETH straddle | 71 | −1.19 (−1.93) | −0.08 | 0.21 % (mean 1.14 %, stale-quote outliers) | −1.61 | contradicts |
| ETH strangle | 71 | −1.03 (−1.60, 0.95) | −0.83 | 0.15 % | +1.69 | inconclusive |

- **Worst months:** −16 % (BTC) and −20 to −28 % (ETH) of capital.
- **ETH straddle.** The "contradicts" rests on one HO trade. The large mid-to-bid gap in the mean comes from a few stale quotes; the median cost is 0.21 %.
- **Rule caveat.** Selling at a stale best bid can look *better* than the mid; the rule took the quoted bid as given.

## What this changes

- **Cost model.** Use the calibrated quoted half-spread (BTC / ETH β above) as the default taker option cost in future option research, with the print proxy as the optimistic bound. Report results under both.
  - The VOLX model should not be used alone: it is 2× too cheap against quotes.
- **SVI pricing.** Haircut SVI-priced short legs by about +0.4 vol pts (mid) and about +1.5 (bid) unless they are re-priced at quotes or prints.
- **Short-vol family.** OPTX / OPTW1 / TCAL together say the crypto VRP we can harvest at taker cost is about zero or negative. The remaining avenue is passive option execution, which needs order-book data and a queue model; that is paid data and a user decision.
- **Forward reads.**
  - Nothing here passes 3a, so no new forward read is registered.
  - H-OPTW1-F8 remains not recommended (OPTW1-R).
  - The OPTX H-OPTX-F forward book, if started, should log quoted costs. Its logger already records the real touch cost against the model cost.
- **Data follow-up.** Resuming the 12 missing days needs the quota to reset (Retry-After ≈ 30 days from 2026-12-24). The command is the same, and the downloader resumes by day:

  ```
  .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --name tcal -- .venv/Scripts/python.exe -m ai_trader.research.tcal.download quotes 2025-10 2026-12
  ```

## Assumptions and limits

- **Quotes are top of book only.** Size beyond the touch costs more, so this is optimistic for USD 250k notional on wings and back months.
- **Underlying and forward.** The underlying is the perp-splice open, not the Deribit index or the expiry's future. The forward uses the SVI 30d basis for every tenor. This was not validated against options_chain (quota).
- **Sampling.** Hour-start books at 4-hour spacing. The 08:00 row is the entry time used by the books.
- **Sample size.** 72 days (one per month) for the calibration; HO = 1 day. Calibration constants could drift; the HO day already shows quotes 1.4× wider than the IS-fitted BTC model.
