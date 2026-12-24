# Options data audit (2026-12-24)

Step 0 of options wave 1 (OPTW1; program [2026-12-24_robust_book_and_options_plan.md](2026-12-24_robust_book_and_options_plan.md) section 3). This is a coverage audit only: no strategy statistic was computed. Code: `src/ai_trader/research/optw1/audit.py`; machine output: `data/research/optw1/audit.json` (git-ignored). No network calls were made for this audit. Research only; options are not authorised live.

## Headline

- **BTC has real traded prices; ETH does not.** BTC carries every Deribit option print from 2020-01 to 2026-11-13: 24.2 M trades, aggregated per instrument and hour, with the Deribit mark, IV and index at each print. The OPX every-print files extend this to 2026-12-04, BTC only. ETH has no print in the repo. Every ETH option price is a model: the daily 08:00 SVI fit plus a half-spread model fitted on BTC.
- **Neither coin has a quote (bid/ask) history.** The half-spread is a proxy: the median |print − mark| in the hour. Deribit order-book or quote data is not stored for options.
- **The term structure is available for both coins, as a model.** SVI ATM / RR25 / BF25 at 7, 30 and 90 days exist every day from 2020-01-01 to 2026-12-24, with no missing day, for BTC and ETH. DVOL (30d) is hourly from 2021-03-24 with no gap over 2 h. BTC prints give 8–13 expiries with an ATM print per day.
- **Skew (25Δ RR) exists only as an SVI output.** It is a fit from at most 3,000 trades before 08:00, never a traded quote. The 7d RR25 is noisy: 53 (BTC) and 62 (ETH) one-day reversals of more than 5 vol points. The 30d RR25 is cleaner: 9 and 18 reversals.
- **Far-OTM sparsity is a strike-level problem, not a bucket-level one.** On every Friday the weekly expiry has prints in every |delta| bucket down to below 5Δ. The specific listed strike a rule wants is a different matter: the 25Δ strangle had both legs printed in the entry hour on 314 of 363 Fridays (OPTX). Back-month ATM straddles printed in the 08–09 h window on only 24–40 % of days.
- **Hedge execution data.** Binance USD-M 1m klines for BTC and ETH run from 2021-01-01 to 2026-12-19. Bybit 5m covers BTC only, to 2026-09-27. Bybit flow_3s with L2 fields (spread, depth) runs from 2026-11-07 only. So a maker-fill model can be backtested from 2021 on a Binance intrabar path, and checked against Bybit L2 for seven weeks.
- **The data decision.** The free Deribit history endpoint could add ETH prints at no cost: about 10–15 k requests and roughly 1 h, judged from the BTC download of 24 k requests in 2 h. That is a bulk download, so it is the user's decision. A paid tick source (Tardis-style options chain with quotes) would add what nothing free provides: real bid/ask spreads, quotes on strikes that never print, and maker-fill modelling on the option legs. Its cost and benefit are in section 7.

## 1. What we have, per coin

| item | BTC | ETH |
|---|---|---|
| Option prints | 2020-01-01 .. 2026-11-13 hourly per-instrument aggregates (`data/research/options/btc_YYYY-MM.parquet`, 89 months, 250 MB); 2026-09-25 .. 2026-12-04 every print (`data/research/opx/raw/opt`, 593 k prints) | **none** |
| Per print row | instrument, expiry, strike, C/P, n, volume, last / VWAP / min / max price, last IV, last Deribit mark, last index, median \|price − mark\| (`mad_mark`), block count | — |
| Daily SVI surface | 2020-01-01 .. 2026-12-24, 2,550 days, 0 missing; iv_{atm, rr25, bf25}_{7, 30, 90}, ts slopes, 30d basis | same, 2,550 days, 0 missing |
| SVI provenance | one causal fit per day at 08:00 UTC from ≤ 3,000 trades strictly before 08:00 (history.deribit.com); known_ts 08:01 | same |
| DVOL (30d index) | hourly, 2021-03-24 .. 2026-12-24, 50,791 h, no gap > 2 h | same |
| Quotes / order book | none | none |
| Perp for the hedge | Deribit perp 1h before 2020-03-25, Bybit 1h after (OPTX splice) | Deribit before 2021-03-15, Bybit after |
| Intrabar perp path | Binance 1m 2021-01-01 .. 2026-12-19; Bybit 5m 2020-04 .. 2026-09-27 | Binance 1m 2021-01-01 .. 2026-12-19; no Bybit 5m |
| L2 (Bybit perp) | flow_3s 2026-11-07 .. (median spread 0.021 bp) | flow_3s 2026-11-07 .. (median spread 0.067 bp) |

## 2. BTC prints by year

| year | trades | instrument-hour rows | instruments | expiries | volume (BTC) |
|---|---|---|---|---|---|
| 2020 | 1.32 M | 430 k | 10,624 | 348 | 4.04 M |
| 2021 | 2.93 M | 608 k | 10,323 | 376 | 4.69 M |
| 2022 | 2.96 M | 516 k | 8,689 | 376 | 4.68 M |
| 2023 | 3.56 M | 742 k | 14,302 | 377 | 5.25 M |
| 2024 | 5.06 M | 1,138 k | 20,058 | 377 | 5.61 M |
| 2025 | 5.30 M | 1,143 k | 16,031 | 377 | 5.62 M |
| 2026 (to 11-13) | 3.20 M | 795 k | 14,122 | 329 | 4.52 M |

Block and combo prints are excluded from the aggregates, and counted separately.

## 3. Can a given structure be priced at prints? (BTC, 08:00 or 09:00 UTC hour, both legs at one strike within 3 % of the index)

| year | days | next-day expiry listed | 1d ATM straddle printable | Fridays | 7d ATM straddle printable | ~30d ATM straddle printable |
|---|---|---|---|---|---|---|
| 2020 | 366 | 338 | 335 | 52 | 51 | 87 (24 %) |
| 2021 | 365 | 365 | 365 | 53 | 53 | 108 (30 %) |
| 2022 | 365 | 365 | 365 | 52 | 52 | 96 (26 %) |
| 2023 | 365 | 365 | 364 | 52 | 52 | 146 (40 %) |
| 2024 | 366 | 366 | 366 | 52 | 52 | 138 (38 %) |
| 2025 | 365 | 365 | 365 | 52 | 52 | 144 (39 %) |
| 2026 | 317 | 317 | 316 | 46 | 46 | 106 (33 %) |

**Reading.**
- Front-end BTC structures (1d, 7d) can be priced at prints almost every day.
- Back-month (30d) straddles cannot be priced at prints in the entry window on most days. So any calendar or vega trade on the back month is priced from the SVI fit, with BTC prints usable only as a partial robustness check.

## 4. Far-OTM sparsity (BTC, Friday, 7d expiry)

Rows are instrument-hours with a print, bucketed by |Black-76 delta| at the print IV:

| year | ATM 0.40–0.60, entry window / whole day | 0.20–0.40 | 0.10–0.20 | 0.05–0.10 | < 0.05 |
|---|---|---|---|---|---|
| 2020 | 5.7 / 50 | 7.8 / 69 | 7.7 / 61 | 7.2 / 47 | 8.2 / 46 |
| 2022 | 6.4 / 59 | 7.5 / 79 | 6.8 / 63 | 5.3 / 45 | 10.4 / 60 |
| 2024 | 9.7 / 89 | 12.1 / 119 | 9.4 / 87 | 7.9 / 63 | 18.1 / 111 |
| 2026 | 6.9 / 58 | 9.1 / 78 | 7.5 / 64 | 6.2 / 49 | 14.8 / 100 |

Every bucket has at least one printed strike on 98–100 % of Fridays, in the 08–10 h window and over the whole day.

**What is sparse is a specific strike at a specific hour.**
- The 25Δ strangle had both legs printed in the entry hour on 314 of 363 Fridays (87 %; OPTX). It is lower further out.
- The < 5Δ prints are mostly lottery tickets at one tick. Their `mad_mark` is half a tick or less, so the half-spread proxy understates the real spread on the wings: there are no quotes to check it against.
- **Consequence.** Wing-heavy structures (O9 tail hedges, O10 broken wings, O11 condors) rest on the spread model more than ATM structures do. XBWB already showed that the wing costs decide the result.

## 5. Term structure and skew

**Term structure.**
- Prints give the number of distinct BTC expiries with an ATM print per day: median 8 (2020), 9, 10, 11, 12, 12 and 13 (2026). The 10th percentile is 5 to 12.
- SVI gives fixed 7 / 30 / 90 d points for both coins, every day. The mean 30d − 7d ATM slope runs from +5.8 vol pts (BTC 2020) to −0.6 (BTC 2026). For ETH it runs from +4.6 (2020) to −0.7 (2025).
- **DVOL vs SVI 30d ATM.** DVOL sits above SVI 30d ATM by 8.2 / 7.4 / 3.6 / 1.9 / 1.9 / 2.4 vol pts for BTC (2021–2026), and 8.5 / 9.1 / 4.6 / 2.3 / 2.7 / 2.7 for ETH. DVOL is variance-swap-like, so it includes the wings; the gap is expected and is not an error. The day-to-day sd of ln(SVI30 / DVOL) is 0.037 (BTC) and 0.044 (ETH).
- **SVI vs prints (BTC 7d ATM, 361 Fridays).** SVI is +1.53 vol pts rich on average (sd 3.1). The gap shrinks from +2.3 (2020) to +0.5 (2026). The log correlation is 0.991.
  - SVI-priced short-vol books are therefore optimistic, and long-vol books pessimistic, by roughly this amount. The bias is larger in early years. VOLX found +1.3.

**SVI fit noise.** One-day reversals where both day-over-day moves exceed the threshold (20 % in log ATM, 5 vol pts in RR25 / BF25):

| series | BTC | ETH | example days |
|---|---|---|---|
| ATM 7d | 11 | 9 | 2022-02-24, 2022-05-12, 2024-08-05 (ETH) |
| ATM 30d | 1 | 1 | 2022-05-12 |
| RR25 7d | 53 | 62 | mostly 2020-21 |
| RR25 30d | 9 | 18 | |
| RR25 90d | 14 | 34 | |

- Several flagged ATM days are real events (Terra 2022-05-12, Ukraine 2022-02-24, 2024-08-05), not fit noise. Short-dated skew is the noisiest output.
- **Rule adopted for OPTW1.** When a leg is priced from the fit, the signal never uses that same fit. That way independent fit noise cannot manufacture mean-reversion profit.

**Skew level.** The 30d RR25 mean ranges from −0.10 (ETH 2022) to +0.03 (ETH 2020), with a within-year sd of 0.02–0.11. A skew study (O4) can use the 30d RR25 series. The 7d RR25 needs smoothing or the prior day's fit.

## 6. ETH vs BTC

| | BTC | ETH |
|---|---|---|
| Traded option prices | yes (2020-2026) | no |
| SVI 7 / 30 / 90 | yes | yes |
| DVOL | yes | yes |
| 1d tenor | prints for next-day expiries | **not available** (no prints, and no 1d SVI point) |
| Half-spread | measured, from `mad_mark` | modelled, from BTC |

**What this means for each study.**
- **O5 (log IV_ETH / IV_BTC).** It can use SVI 30d for both coins (symmetric model bias) or DVOL for both (model-free).
- **O1 / O2 on ETH.** They are model-priced at 7d only.
- **ETH capacity.** It cannot be measured: there is no ETH volume.

## 7. What more data would add (user decision)

**A. Free, bulk: ETH trade history from history.deribit.com.** This is the same endpoint and code as the BTC download (`ai_trader.research.options_download`, with currency = ETH).
- **Size.** BTC took about 24 k requests and 7,338 s for 24.2 M trades. ETH option trade counts are lower, so expect roughly 10–15 k requests and about 1 h at ≤ 4 requests/s, landing as about 100–150 MB of hourly aggregates.
- **What it adds.** Real ETH prints, IV and Deribit mark: ETH straddles, strangles and calendars at traded prices, an ETH half-spread measured instead of borrowed from BTC, an ETH 1d cell, and ETH capacity.
- **What it does not add.** Quotes.
- **Cost.** Zero money, about 1 h of wall time and about 0.15 GB of disk (the lake budget is 50 GB).
- **Recommendation.** Do it if any OPTW1 ETH result is close to the line. It is bulk, so it was not run here.

**B. Paid: a tick-level options chain with quotes (e.g. Tardis.dev "Options" data plan: Deribit, OKX, Binance and Bybit options).**
- **What it contains.** The tick-level options chain with bid/ask, IV, greeks and mark per instrument, plus trades and book snapshots.
- **Listed pricing, read 2026-12-24 from the vendor page.** Academic USD 350–650 / month, Solo 700–1,200, Professional 1,000–2,200, depending on the data plan. History is 4–5 years on those tiers, with a 20 TB / month transfer limit.
  - One month could download the whole 2021/22–2026 Deribit history within the transfer limit. Check the licence terms before relying on that.
- **What it adds that nothing free does:**
  1. real bid/ask spreads, replacing the `mad_mark` proxy and the BTC-fitted model that ETH now borrows;
  2. quotes on strikes that never print (wings, back months), which O4, O9, O10 and O11 need;
  3. maker-fill modelling of the option legs themselves (OPTW1 can model maker fills only on the perp hedge);
  4. the full surface at any timestamp, not one 08:00 fit a day.
- **Cost/benefit.**
  - Worth one month only if wave 1 shows a gross edge whose sign depends on the spread model. That is the OPTX / XBWB pattern, so it is plausible.
  - If wave 1 is clearly negative even at mid prices, quotes cannot rescue it, and the money is better spent elsewhere.
  - The verdict in the OPTW1 report says which case we are in.

**C. Not needed for wave 1:**
- Bybit / OKX option history: Deribit holds most of the volume.
- CME BTC options: a different product, and paid.

## 8. Implications fixed in the OPTW1 registration

- **O1 / O2.** BTC 1d and 7d at prints, ETH 7d at SVI; strangles at prints when both legs printed, else SVI.
- **Forecast window.** RVX forecasts start 2022-04 and ACFR V2 starts 2023-02, so O1 starts there.
- **Maker hedge.** The model runs on the Binance 1m path from 2021, validated against Bybit flow_3s from 2026-11-07.
- **O3 / O5.** Back-month legs are SVI-priced with the one-day signal lag, and BTC prints serve as a partial check. DVOL is a signal and never a price.
