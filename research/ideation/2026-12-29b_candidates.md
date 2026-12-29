# IDEATION-2 2026-12-29b: a second screen, aimed at the data least mined so far

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches the chosen programmes (docs/RESEARCH_PROTOCOL.md: register first, then test).

**Provenance.**
- Inputs read: CLAUDE.md; docs/RESEARCH_PROTOCOL.md (§3a); research/reports/meta_2026-12-26.md and meta2_2026-12-27.md (charter, prior table, exhausted directions); research/ideation/2026-12-29_candidates.md (round 1: inventory, screens, method); today's reports surf_, corr_, cotrisk_, posfac_, xmacro_, xspit_, leads1_ and untested_triage_2026-12-29; research/PIPELINE.md ("Done recently"); research/ledger/trials.yaml and `ledger.n_trials` / `ledger.family_of`; research/hypotheses.yaml (all 2,106 ids exported and searched by keyword for every idea); research/hypotheses_results.jsonl (latest verdicts of the closest ids).
- Data inventory: partition listings, parquet metadata (row counts, column statistics, null counts) and one light DuckDB coverage query under the governor (`--slots light --mb 900 --threads 1`, name `ideation2`; first attempt failed on an INT32 overflow in the SQL before reading data, the rerun completed). Only counts, date ranges and symbol matches were computed. No return, outcome or forecast statistic was looked at, so no candidate below has been seen in the data.
- Files: this report and `research/ideation/2026-12-29b_candidates_top30.csv` (one row per top-30 candidate, same columns as round 1 plus `segments`).

## 0. Summary

- **Raw ideas screened: 159.** 30 survive the screens and are fully specified below. 17 raw ideas were dropped because a programme closed that question today.

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | kept as a candidate (all 30 are specified below) | 30 |
| DUP | near-duplicate of a registered id, or owned by a running programme (LIQPIT, UNTESTED-1, LEADS-1) | 43 |
| EXH | META2 exhausted / low-yield direction, or closed by a programme today (SURF, CORR, POSFAC, COTRISK, XMACRO, XSPIT, LEADS-1) | 31 |
| VAR | folded into a kept candidate as an arm or a descriptive table | 14 |
| LOW | passes the screens, information value too low (no payer, no decision uses it, or trivially true) | 18 |
| DATA | needs data not on disk | 10 |
| POW | underpowered on the data we have | 9 |
| LAH | look-ahead or survivor-conditioned source | 4 |

- **Five programmes**, ranked by programme EIV. The rule from round 1 (primary EIV + ½ × the EIV of all secondaries) rewards programmes with many correlated secondaries, so the ranking uses a capped version: primary + ½ × its best four secondaries. Both are shown.

| # | programme | what | primary | prior | MDE of the primary | data | candidates | prior sum | programme EIV (capped) | (rule) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **LIFE** | Listing life cycle and delisting hazard | LIFE-1: A walk-forward delisting-hazard logit with liquidity-decay, cross-venue and life-cycle features forecasts Bybit perp delisting notices in the next 8 weeks better than a turnover-only logit | 0.133 | IS ~200-220 notices (2023-01..2026-06, symbol-matched) over ~170 weekly origins, N_eff ~45-60 after overlap: mean log-loss gain d >= 0.33-0.37 sigma_d | 614-perp TRENDX PIT panel, 775-perp Bybit 1h panel, Bybit/OKX/KuCoin listing and delisting notices (WMN) | 10 | 1.04 | **0.79** | 1.11 |
| 2 | **SCALE** | Depth, cost and capacity at larger notional | SCALE-1: Cross-sectional log depth within 100 bp is explained by log turnover and log RV (R^2 >= 0.7), and the coefficients fitted on 2026-11-07..12-02 predict 12-03..12-27 symbol depth with calibration slope in [0.8, 1.25] | 0.087 | n ~238: SE(slope) ~0.04-0.06 and SE(R^2) ~0.03 | flow_1m / flow_3s depth bands and spreads (post-cutoff), turnover panel, v1c books | 5 | 0.46 | **0.61** | 0.61 |
| 3 | **TAILX** | Per-coin tail heaviness and joint stop risk | TAILX-1: Per-coin tail heaviness is persistent: a coin's trailing-180d rate of 1h \|r\| > 4 sigma exceedances (vs the pooled Student-t rate) improves its next-30d exceedance forecast over the pooled-t rate | 0.100 | IS ~250 weekly origins, N_eff ~60-80: d >= ~0.3 sigma_d | Binance 180-perp and Bybit 775-perp 1h panels, futures panel | 5 | 0.44 | **0.48** | 0.48 |
| 4 | **OPTMS** | Deribit option market microstructure | OPTMS-1: The traded taker cost of Deribit BTC/ETH options (effective half-spread to mark, from 768 days of ticks) is at least 25 % below the quote-based cost model PAYSCAN/TCAL used, in the weekly VRP cells (the E3 reopen test) | 0.087 | HO 181 days, assumed sd(daily log ratio) ~0.3 with NW: a mean ~0.07 log below the bar (ratio <= ~0.70) is detectable | 768 days of Deribit BTC/ETH option ticks, the deribit_rec recorder, Tardis quote samples | 7 | 0.46 | **0.42** | 0.48 |
| 5 | **FCAP** | Funding extremes on the broad panel | FCAP-1: The onset of an extreme-funding episode (\|daily funding\| >= 0.30 %) within 7 days is forecast better by own funding state plus turnover change, OI build-up, 7d return, drawdown and listing age than by own funding state alone | 0.100 | IS ~1,900 days, N_eff ~270 after overlap: d >= 0.15 sigma_d | 614-perp TRENDX panel funding, Bybit 1h OI | 3 | 0.41 | **0.36** | 0.36 |

- **Recommended first three: LIFE, OPTMS, then SCALE** (SCALE once LIQPIT has released the flow tables). TAILX and FCAP follow. This departs from the EIV order in one place: OPTMS (0.42) goes ahead of TAILX (0.48), because OPTMS-1 is cheap, uses the least-mined data, and a null closes a direction (L 3), while TAILX-1 sits next to the contradicted H-VB4 and its payoff is bounded by H-WS05-13 (stop slippage is small in R). The two scores are within the noise of the EIV inputs. Section 6 gives the reasons and the RAM plan.
- **Expected yield, honestly.** The 30 priors sum to 2.80 (mean 0.093). META2's reliability table says priors of 0.05–0.10 have hit about 2 % and 0.10–0.20 about 11 %. Applied here, that gives **about 1.7 strict survivors, likely 0–2**, almost all measurement claims (LIFE-1, LIFE-5, LIFE-8, FCAP-2/3, TAILX-1, SCALE-1/4). Expected monetisation survivors (LIFE-3, LIFE-4, OPTMS-2, SCALE-2): about 0.2 together. Today's completed programmes (SURF, CORR, POSFAC, COTRISK, XMACRO, XSPIT, LEADS-1) produced no strict survivor, where round 1 expected about 4 from its top 40, so read even 1.7 as optimistic.
- **What is different from round 1.** Round 1 aimed at "conditioner X improves the forecast of persistent target Y". Today's results say that design fails here: own history wins and conditioners add nothing (section 1). This round aims at (a) targets that are event-rich and contract- or rule-driven (exchange delisting decisions, funding mechanics), where the holdout and forward reads have power; (b) measurements whose answer changes a decision the desk or the user has already flagged (capacity for a server deployment; the E3 reopen condition; per-coin stop caps); and (c) the least-mined data: the listing/delisting notices (never used except for one event study), the full-day Deribit ticks, and the depth bands.

## 1. What today's programmes taught, and how this round uses it

| lesson (evidence) | design rule for this round |
|---|---|
| **Own history beats conditioners.** CORR-1c (p 0.65), CORR-2, CORR-4 (IS contradicts), POS-1/1P/1L/2, XMAC-3/6/7, SURF-1/2: a HAR or the coin's own state already carries what the extra variables know. | No "exogenous X adds to HAR(Y)" claim unless X is mechanically tied to Y (exchange rules, contracts) or the baseline is genuinely weak (perps with a few weeks of history). Claims of that kind that remain (LIFE-1, FCAP-1, TAILX-2) carry shaded priors. |
| **In-sample passes the 26-week holdout cannot confirm.** CORR-1 (IS p 0.003, HO p 0.30), XMAC-1, COTR-1, LEADS1-TS1. | Prefer targets with many independent events in the holdout and after it: delisting notices arrive at 10–25 a month, option prints daily. Every weekly-or-longer claim states that its HO is underpowered and registers a forward read with a frozen model. |
| **Book overlays fail mechanically.** CORR-6, COTR-5: v1c's vol scaling absorbs any uniform cut. | No new v1c overlay. The one book-level claim (SCALE-2) is about capacity, not timing. LIFE-3 is a filter on the TRENDX broad book, not on v1c. |
| **Program-wide deflation is now prohibitive.** Sidak at FORECAST N 1,166–1,193 turns IS p 0.0005 into 0.47. | Within-block Holm stays the registered control. A new family is proposed only where the question is genuinely new (LIFECYCLE); everything else maps to an existing family. |
| **XS weekly characteristics are closed** (XSPIT), and panel B's illiquidity premium was partly survivorship. | No new characteristic. Survivorship itself becomes the object (LIFE-1/3/7). |
| **Inventory errors propagate.** Round 1 listed the Bybit 1h panel as carrying taker flow; its `bq` column is null in every row (verified today), which is why LEADS-1 had to defer the taker lead. | Columns were checked, not just files (section 2). |

## 2. Data inventory delta (verified on disk, 2026-12-29)

Only changes and corrections against round 1's section 1 are listed. Everything else there still holds.

| dataset | location | what was verified today | consequence |
|---|---|---|---|
| **Listing and delisting notices (new to the inventory)** | `data/research/wmn/events.parquet` | 17,464 events. Bybit: listing_perp 781 (2022-07..2026-11-13), delist_perp 294 (2022-07-21..2026-11-27; 5 / 15 / 34 / 128 / 112 per year 2022–26), delist_spot 221, premarket 109, maintenance 1,105. OKX + KuCoin delisting notices (x_delist) 158 (2023-03..2026-11). known_ts in ms for 92 %, date-only for 8 %. delist_perp symbols match 190 trendx and 238 by1h perps. | Enables a delisting-hazard model with notice timestamps (LIFE). IS ~170–200 notices; HO only 31–33 because **the scrape stopped on 2026-11-27** (data gap 1). |
| Bybit broad PIT panel | `data/research/trendx/daily_panel.parquet` | 614 perps, 2020-03-25..2026-12-17, 576,084 rows. 216 perps stop trading ≥ 30 days before the end (8 / 5 / 38 / 112 / 53 by year 2022–26). First bars by year: 5 / 94 / 80 / 110 / 183 / 121 / 21 (2020–26). Columns: o h l c, turnover, fund (daily sum), s_a, s_b, sigma. | Survivorship-safe for delistings, but **not new-listing-complete after mid-2026**: only 4 of 126 HO listing notices are in the panel. HO cross-sections (incl. XSPIT's) miss most new listings. |
| Bybit 1h panel | `data/research/casclong/by1h/` | 775 perps, 2024-12-01..2026-12, 9,345,167 rows; 265 stop ≥ 14 days before the end. OI is 4-hourly (1 row in 4). **`bq` (taker-buy volume) is null in every row.** 20 of 126 HO listing notices are covered. | Correction to round 1: there is **no Bybit taker split** before flow_1m (2026-11-07). Good for OI, turnover, trade counts and delistings. |
| Binance 1h panel | `data/research/casclong/bn1h/` | 180 perps; 26 start in 2021-01; only 15 stop before the end; `bq` complete. | Survivor-conditioned list (as XSPIT found). Used only where survivorship cannot bias the claim (TAILX-1, with by1h as the survivorship-safe panel). |
| Deribit option ticks | `data/research/deribit_ticks/{btc,eth}` | 768 daily files each, 2024-11-21..2026-12-28; **full 24 h coverage** per file; 9,595,306 BTC and 5,299,410 ETH prints (median 11,328 / 6,083 per day). Fields: ts, instrument, expiry, strike, call/put, price, **mark (price, not IV)**, trade IV, index, aggressor side, amount, block (~1–3 % of prints), combo, **liq (2–43 per day)**, tick direction. | Traded cost to mark on every print (OPTMS-1); liquidation prints (OPTMS-5). Mark IV must be backed out with a parity forward. IS 587 days, HO 181. |
| Deribit recorder | `data/research/deribit_rec/{trades,tob,fwd}` | 2026-12-25..2026-12-29 (5 days). | True quotes going forward: OPTMS-6 forward read. |
| flow_1m / flow_3s | lake | flow_1m: 50 day partitions 2026-11-07..12-27, 238 linear + 20 spot symbols (late December), 1.1 GB. flow_3s: 52 partitions to 12-29, 22 GB. | SCALE reads flow_1m (light) except SCALE-3 (flow_3s, heavy). |
| Liquidations | lake | 631,990 prints, 239 symbols, 2026-11-08..12-29 (51 days). | Unchanged conclusion: event claims underpowered; the area is densely registered (LQ2, INTX-5, OF3/7, WS05-10/11). |
| Instrument snapshots | lake `instruments` | 50 snapshot files since 2026-11 (max leverage, funding interval, status). | Leverage cuts and funding-interval changes are forward-only (data gap 4). |
| Announcement scrape freshness | `wmn/events.parquet` | Bybit and KuCoin to 2026-11-27, OKX to 2026-11-10. | Refreshing it is free and tiny but is the user's call (data gap 1). |

## 3. Method

Unchanged from round 1 (section 2 there) except where stated.
- **Generation.** Ideas were generated per data source (Deribit ticks, flow tables, liquidations, the Bybit/Binance panels and the notices, futures/COT/FRED, sentiment/fundamentals, events), crossing persistent or rule-driven targets with that source's natural conditioners.
- **Screens, in order:** novelty against the 2,106 registered ids and the three running programmes; META2's exhausted list plus **today's closures** (a separate reason in Appendix B); data sufficiency and power; look-ahead and survivorship; then prior and EIV.
- **Prior rule:** prior = min(analyst prior / 3, cap), with the META2 S_all cell rates: vol forecast 0.199; vol/risk 0.165; persistent 0.156; cost standalone 0.108; cost measure 0.087; mixed persistence 0.073; near-martingale and direction 0.049; academic 0.046; overlay 0.045; vol trade 0.038, × 0.5 inside an E3 LOW-YIELD direction. Analyst priors were set **after** reading today's nulls: any "conditioner beyond own history" claim starts at 0.30 or less.
- **EIV** = prior × V × F + 0.02 × L (V payoff 1–5, F feasibility 0–1, L what a null teaches 0–3), as in round 1. Programme EIV is reported both by round 1's rule and capped at the best four secondaries.
- **Statistics:** the house rules of round 1 §2.5 (log returns, vol-standardised; QLIKE, log score, Brier/log loss for hazards; one-sided DM with NW lags ≥ horizon; Driscoll–Kraay or time-clustered SEs; walk-forward fits; split at 2026-07-01; Holm within block; DSR at `ledger.n_trials(family)`). Hazard models use log loss and paired DeLong ΔAUC. MDEs follow the round-1 convention (one-sided 5 %, power 80 %, 2.49/√N_eff) and use sample spans, not data variances.

## 4. Screening results

- **DUP (43).** The registry and the running programmes already cover most microstructure on flow_3s (H-F1..F5, H-AS1/2, H-MS5, H-IX-20, H-WS10-*, LIQPIT's LIQ-3/4/5), liquidations (LQ2, INTX-5, OF3/7, WS05-10/11), option flow as a vol or direction signal (INTAKE3 GEX/NBP), new-listing shorts (COMPB LIST) and event-day vol (GEO3, WS04-4, WMN-12).
- **EXH (31)**, of which 17 were closed today: XS characteristics (XSPIT), positioning factors (POSFAC), COT and trend-stretch risk (COTRISK, LEADS-1), macro vol conditioners (XMACRO), correlation and dispersion (CORR), option-implied forecasts (SURF). The rest are META2's list: E3 option monetisation, E5 flow-based option signals, E1 clock rules, E8 trend overlays.
- **VAR (14).** Arms and descriptive tables inside kept candidates (cost by hour and coin inside OPTMS-1; delisting batches inside LIFE-1; liquidation sweeps inside SCALE-3).
- **LOW (18).** Claims with no payer and no decision that would use them: option flow persistence, OI half-lives, turnover persistence, textbook TradFi vol facts, fundamentals for untradeable names.
- **DATA (10), POW (9), LAH (4).** Missing history (leverage and funding-interval history, settlement prices, option OI, second-nearby futures, Bybit taker split), thin windows (liquidations, USDC/USDT, young coins in the flow window), survivor-conditioned lists (Binance panel) and revisable sources.

## 5. The programmes and their candidates (top 30, ranked by EIV inside each programme)

Global ranks are in Appendix A. Each block lists the primary first.

### 5.1 LIFE: Listing life cycle and delisting hazard

Candidates: 10; summed EIV 1.87; prior sum 1.04; programme EIV 0.79 capped (1.11 by the round-1 rule); primary **LIFE-1**.

#### LIFE-1 (PRIMARY; rank 1; raw P01): A walk-forward delisting-hazard logit with liquidity-decay, cross-venue and life-cycle features forecasts Bybit perp delisting notices in the next 8 weeks better than a turnover-only logit

- **H0 / H1:** Mean out-of-sample log loss of the full hazard model >= that of the turnover-only model / Lower out-of-sample log loss (and higher AUC) for the full model.
- **Target:** 1 if a Bybit delist_perp notice for the symbol has known_ts in (t, t+56d], else 0 (weekly origins t = Monday 00:00 UTC).
- **Conditioner:** log 30d median turnover, its 90d log change and cross-sectional rank (the baseline uses only these); plus log(OI/turnover) (by1h, from 2024-12, missing flag before), log listing age, drawdown from the 90d high and from the first-30d VWAP, log price, 30d realised vol, 30d mean funding and share of |funding| >= 0.3 %/day days, Bybit spot delisting notice in the past 90d, OKX/KuCoin delisting notice in the past 90d.
- **Horizon / universe:** 8 weeks, weekly origins / every Bybit USDT linear perp alive at t with >= 30 days of bars (trendx 614-perp panel 2022-07+; casclong by1h 775-perp panel 2024-12+, incl. 265 that stopped trading).
- **Data:** data/research/trendx/daily_panel.parquet; data/research/casclong/by1h/*.parquet (qv, n, oi 4h); data/research/wmn/events.parquet (bybit_ann delist_perp 294 and delist_spot 221 notices, okx_ann/kucoin_ann x_delist 158; known_ts in ms for 92 %).
- **Test and inference:** expanding walk-forward ridge logit refit every 13 weeks, ridge penalty fixed by CV on 2022-07..2023-12 only; per-origin mean log-loss difference over alive coins; Diebold-Mariano one-sided, NW lag 8 (overlapping 8-week targets); paired DeLong delta-AUC and reliability/Brier as secondaries.
- **Segments:** IS = origins 2023-01-02..2026-05-04 (targets end <= 2026-06-30); HO = origins 2026-07-06..2026-10-02 (targets end <= 2026-11-27, the last announcement scrape). Register a forward read of the frozen model at the same time (needs the scrape refreshed; user's call).
- **Multiple-testing family:** new label LIFE -> proposed new family LIFECYCLE (regex 'LIFE'); conservative alternative: add LIFE to FORECAST (N 1,193 today). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement).
- **Prior:** analyst 0.40 / 3 = 0.133, cap 'persistent' 0.156 -> **0.133**. V 3, F 0.8, L 2 -> EIV **0.359**.
- **Novelty (closest ids):** 0 registry ids forecast delisting. Closest: H-WMN-4 (event study after notices; bybit_delist IS t 2.22, n 57), H-SHMM-1 (low-cap drift prior with listing age), H-WS02-10 (bars are survivor-only; supports), D-V1CH-1, COMPB LIST (H-CB-LS1..4, new-listing shorts).
- **MDE (one-sided 5 %, power 80 %):** IS ~200-220 notices (2023-01..2026-06, symbol-matched) over ~170 weekly origins, N_eff ~45-60 after overlap: mean log-loss gain d >= 0.33-0.37 sigma_d; paired delta-AUC >= ~0.03. HO ~31 notices on 13 origins: delta-AUC >= ~0.07, so the HO read is likely inconclusive unless the gain is large; the forward read (10-25 notices a month in 2025-26) is the decisive one.
- **Look-ahead risks:** The target is the notice time, never the last bar (bars collapse after the notice). Date-only notices (8 %) are placed at 23:59:59 UTC. Rename, migration and re-denomination notices are dropped by a registered title filter. Alive status comes from bars, not from the trendx 'forced' list (built later). Check the WMN scrape's fetch date >= known_ts; deleted notices are a known gap. Ridge penalty fixed before 2024.
- **What a null teaches:** Turnover alone carries the delisting risk: the TRENDX turnover floor is a sufficient survivorship guard, and universe rules need no extra feature.

#### LIFE-5 (secondary; rank 2; raw P05): For perps in their first 90 days, a pooled listing-age prior for log RV, precision-weighted with the coin's own EWMA, beats the coin's own EWMA/HAR for next-7d realised variance

- **H0 / H1:** Mean QLIKE(age-prior blend) >= mean QLIKE(own EWMA/HAR) / Lower QLIKE for the blend.
- **Target:** next-7d realised variance from 4h log returns (trendx c4h) or 1h (by1h).
- **Conditioner:** log listing age, log turnover, log BTC RV (pooled curve fitted walk-forward on earlier listings only); coin EWMA (lambda 0.94 daily) with HAR once >= 30 days exist.
- **Horizon / universe:** 7d, weekly origins (non-overlapping) / every perp in days 1-90 after its first bar (about 580 listings 2021-2026H1).
- **Data:** data/research/trendx/c4h_panel.parquet; data/research/casclong/by1h; wmn listing_perp notices to cross-check listing dates.
- **Test and inference:** QLIKE per coin-week, date-averaged; Diebold-Mariano one-sided, NW lag 2; MCS {EWMA, HAR, age prior, blend}.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05); HO has only ~25 young coins because trendx/by1h miss most perps listed after mid-2026 (data gap 2).
- **Multiple-testing family:** FORECAST (new label LIFE-V; add to the FORECAST regex). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement).
- **Prior:** analyst 0.45 / 3 = 0.150, cap 'vol forecast' 0.199 -> **0.150**. V 2, F 0.85, L 1 -> EIV **0.275**.
- **Novelty (closest ids):** No listing-age vol curve id. Closest: H-SHMM-3 (vol vs price-to-listing within token; inconclusive), H-WS04-*, the HAR baselines.
- **MDE (one-sided 5 %, power 80 %):** IS ~280 weeks with >= 3 young coins: d >= 0.15 sigma_d; HO ~26 weeks, ~25 young coins: d >= 0.49 sigma_d.
- **Look-ahead risks:** Listing date = first bar, checked against the listing_perp notice; the curve uses only listings whose first 90 days ended before the origin.
- **What a null teaches:** A young coin's first weeks are as informative as a pooled prior; desk densities need no age adjustment.

#### LIFE-2 (secondary; rank 5; raw P02): An OKX/KuCoin delisting notice, or a Bybit spot delisting notice, in the past 90 days raises the 8-week Bybit perp delisting hazard beyond turnover (two arms, Holm)

- **H0 / H1:** log hazard ratio of the indicator <= 0 in the turnover-only walk-forward logit / log HR > 0, with a point HR >= 2 required for 'supports'.
- **Target:** as LIFE-1 (delist_perp notice within 56 days).
- **Conditioner:** arm A: x_delist (OKX or KuCoin notice for the same base asset) in (t-90d, t]; arm B: Bybit delist_spot notice in (t-90d, t] (same-day spot+perp notices excluded).
- **Horizon / universe:** 8 weeks, weekly origins / as LIFE-1.
- **Data:** data/research/wmn/events.parquet (x_delist 2023-03..2026-11; delist_spot 2022-07..2026-11); trendx and by1h panels.
- **Test and inference:** logit with the LIFE-1 baseline features plus the indicator; week-clustered SE; one-sided Wald; Holm over the two arms.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05); IS from 2023-03 (first x_delist notice); HO to 2026-11-27 (OKX scrape ends 2026-11-10).
- **Multiple-testing family:** LIFE (proposed LIFECYCLE). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement).
- **Prior:** analyst 0.36 / 3 = 0.120, cap 'persistent' 0.156 -> **0.120**. V 2, F 0.8, L 1 -> EIV **0.212**.
- **Novelty (closest ids):** None on hazard. H-WMN-4 used x_delist and delist notices only as return events.
- **MDE (one-sided 5 %, power 80 %):** IS ~85-110 exposed coins (arm A) and ~80-90 (arm B), base 8-week hazard ~2-3 %: HR >= ~2.5-3. HO 17 / 11 exposed: HR >= ~6.
- **Look-ahead risks:** Base-asset mapping to Bybit tickers (1000-prefix, renamed tokens) is registered before the statistic; venue scrape end dates differ (OKX 11-10, KuCoin and Bybit 11-27).
- **What a null teaches:** Venues decide independently, or on the same liquidity data turnover already carries; other venues' notices are no early warning.

#### LIFE-8 (secondary; rank 9; raw P08): At day 30 after listing, the turnover trajectory (slope of log turnover over days 1-30, drawdown from the first-day VWAP, mean funding) adds to the day-30 turnover level in forecasting delisting within 6 months

- **H0 / H1:** Log loss (level + trajectory) >= log loss (level only), one origin per listing / Lower log loss.
- **Target:** delist_perp notice within 6 months of listing day 30.
- **Conditioner:** day-30 log turnover (baseline); trajectory slope, drawdown from day-1 VWAP, mean funding days 1-30, spot-listing flag.
- **Horizon / universe:** 6 months, one origin per listing / perps listed 2021-01..2026-05 with >= 30 days of bars.
- **Data:** data/research/trendx/daily_panel.parquet; by1h; wmn listing_perp and delist_perp notices.
- **Test and inference:** cross-validated logit by listing-quarter blocks (walk-forward by listing date); paired log-loss difference with listing-quarter clustering; DeLong delta-AUC.
- **Segments:** IS = listings with day 30 <= 2025-12-31 (window ends <= 2026-06-30); HO = day 30 in 2026-01-01..2026-05-27 (window ends <= 2026-11-27).
- **Multiple-testing family:** LIFE (proposed LIFECYCLE). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement).
- **Prior:** analyst 0.36 / 3 = 0.120, cap 'persistent' 0.156 -> **0.120**. V 2, F 0.75, L 1 -> EIV **0.200**.
- **Novelty (closest ids):** None. COMPB H-CB-LS4 (share of listings that rise day 2->30) is the only listing-time descriptive.
- **MDE (one-sided 5 %, power 80 %):** IS ~500 listings, maybe 60-100 events: delta-AUC >= ~0.06; HO ~40-60 listings, few events: no power.
- **Look-ahead risks:** Day-30 features only; the listing date from the first bar; notices after day 30 only.
- **What a null teaches:** A new coin's 30-day trajectory says nothing beyond its turnover level; universe entry rules can use turnover alone.

#### LIFE-3 (secondary; rank 12; raw P03): Later-delisted perps explain at least half of the TRENDX broad-minus-L20 Sharpe gap (descriptive), and a walk-forward LIFE-1 hazard filter raises the broad spec-A book's net Sharpe (3a tier)

- **H0 / H1:** Sharpe(broad with top-decile-hazard entries skipped) - Sharpe(broad) <= 0 / > 0 with one-sided p < 0.15 IS (3a) and the same sign HO; the gain must beat a random-exclusion placebo's 90th percentile.
- **Target:** daily net P&L of the published TRENDX broad spec-A book (614-perp PIT panel).
- **Conditioner:** walk-forward LIFE-1 hazard at each entry; the decomposition uses ex-post delisting within 6 months (descriptive only).
- **Horizon / universe:** daily book, IS 2022-01..2026-06 / TRENDX broad (614 perps incl. 216 that stopped trading).
- **Data:** data/research/trendx/{daily,c4h}_panel.parquet, books_daily.npz, trades_daily.parquet; LIFE-1 hazards.
- **Test and inference:** paired stationary bootstrap (20-day blocks) on the daily difference; random exclusion of the same number of entries matched on turnover decile (500 draws); DSR at ledger.n_trials('TREND').
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05) (HO ends 2026-12-17, the trendx panel end).
- **Multiple-testing family:** TREND (label TRENDX-LIFE, matched by 'TRENDX(-.+)?'); N 2,033 today. Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** no extra trading: the filter only skips entries; break-even = a gain above the random-exclusion placebo (turnover-matched).
- **Prior:** analyst 0.15 / 3 = 0.050, cap 'overlay' 0.045 -> **0.045**. V 4, F 0.7, L 2 -> EIV **0.166**.
- **Novelty (closest ids):** TRENDX (broad 0.26 vs L20 0.65 IS), V1CH (about 20 % of v1c's Sharpe is coin hindsight), H-WS02-10. No id decomposes the gap by survival.
- **MDE (one-sided 5 %, power 80 %):** IS 4.5 years of daily differences between highly correlated books: delta-Sharpe >= ~0.2; HO (5.5 months): delta-Sharpe >= ~0.8 (inconclusive likely).
- **Look-ahead risks:** Reproduce TRENDX's broad IS 0.26 first (META2 rule 5). Hazards walk-forward only; the descriptive decomposition uses ex-post delisting and is labelled as such.
- **What a null teaches:** Broad trend is weak for reasons other than doomed coins; the hindsight in v1c's coin list is about trend quality, not survival, and a survival filter will not rescue a broad universe.

#### LIFE-10 (secondary; rank 14; raw P10): In their first 30 days, new perps' funding is more negative than that of matched seasoned perps by >= 0.10 % per day (payer: hedgers of locked or airdropped supply pay the long side)

- **H0 / H1:** Mean matched funding difference (new - seasoned) >= -0.10 %/day / < -0.10 %/day.
- **Target:** daily funding (trendx `fund`, daily sum).
- **Conditioner:** listing age <= 30 days; matched control = seasoned perp (age >= 180d) in the same turnover decile on the same date.
- **Horizon / universe:** days 1-30 after listing / perps listed 2021-2026.
- **Data:** data/research/trendx/daily_panel.parquet; lake funding 8h for the overlap check.
- **Test and inference:** matched-pair differences, listing-week clustered SE, one-sided; by-year stability table.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05); HO has few new listings in the panels (data gap 2).
- **Multiple-testing family:** LIFE (proposed LIFECYCLE). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement of a payment; no carry trade is proposed, E2 is closed).
- **Prior:** analyst 0.45 / 3 = 0.150, cap 'persistent' 0.156 -> **0.150**. V 1, F 0.9, L 1 -> EIV **0.155**.
- **Novelty (closest ids):** None on listing-age funding. COMPB LIST includes funding in returns but does not measure it.
- **MDE (one-sided 5 %, power 80 %):** IS ~550 listings, ~120 listing-weeks: a mean difference of ~0.3 sd of the matched differences; HO: no power.
- **Look-ahead risks:** Funding interval changes alter daily sums: use daily sums (interval-robust); funding known at its print.
- **What a null teaches:** New listings' funding looks like seasoned coins'; COMPB LIST's squeeze losses are not funding-driven, and no hedger payer is visible.

#### LIFE-9 (secondary; rank 17; raw P09): A new perp's BTC beta and its correlation with the alt index rise with listing age; an age-conditioned beta forecast beats a 30d rolling beta for coins younger than 180 days

- **H0 / H1:** MSE(age-conditioned beta) >= MSE(30d rolling beta) for the next-30d realised beta / Lower MSE.
- **Target:** realised OLS beta of 4h log returns on BTC over the next 30 days.
- **Conditioner:** log listing age, rolling beta, turnover; pooled age curve fitted walk-forward.
- **Horizon / universe:** 30d, weekly origins / perps aged 7-180 days.
- **Data:** trendx c4h panel; by1h.
- **Test and inference:** per coin-week squared error, date-averaged; DM one-sided NW lag 4.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** FORECAST (label LIFE-V). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement).
- **Prior:** analyst 0.45 / 3 = 0.150, cap 'vol / risk' 0.165 -> **0.150**. V 1, F 0.85, L 1 -> EIV **0.147**.
- **Novelty (closest ids):** H-RELX-9 (Kalman betas for seasoned alts) has no age angle.
- **MDE (one-sided 5 %, power 80 %):** IS ~280 weeks: d >= 0.15 sigma_d; HO ~26 weeks: d >= 0.49 sigma_d.
- **Look-ahead risks:** Ages from first bars; curve fitted on earlier listings only.
- **What a null teaches:** Young coins' betas are as stable as old ones'; rolling betas are fine for hedging new listings (LIFE-4, COMPB LIST).

#### LIFE-4 (secondary; rank 20; raw P04): Shorting the top-decile LIFE-1 hazard perps, BTC-beta-hedged and rebalanced weekly, earns a positive net return above the T-bill after costs and funding (monetisation; gated on LIFE-1 IS supports)

- **H0 / H1:** Mean weekly net excess return (over T-bill) <= 0 / > 0 (one-sided; 3a tier p < 0.15).
- **Target:** weekly net excess return of the hedged short book.
- **Conditioner:** walk-forward LIFE-1 hazard decile at each Monday.
- **Horizon / universe:** 1 week, weekly rebalance / LIFE-1 universe, alive and not yet noticed at t.
- **Data:** LIFE-1 hazards; trendx daily panel (prices, turnover, funding); lake BTC bars; lake alt_series FRED DGS3MO for the T-bill.
- **Test and inference:** Newey-West t (lag 4) one-sided; 3a tier; DSR at ledger.n_trials('XS'); random-short placebo matched on turnover decile.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05) (IS from 2023-01).
- **Multiple-testing family:** XS (label panel); N 75 today. Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** TRENDX turnover-model half-spread 0.5 exp(6.21 - 0.309 ln T24) bp + 5.5 bp taker per side + funding actually paid by shorts + BTC hedge 6 bp per turn; positions caught by a notice exit at the next 1h bar at 3x spread. Break-even ~0.3-0.5 % per week of beta-adjusted underperformance (fixed from IS turnover at registration).
- **Prior:** analyst 0.10 / 3 = 0.033, cap 'near-martingale (direction)' 0.049 -> **0.033**. V 4, F 0.7, L 2 -> EIV **0.132**.
- **Novelty (closest ids):** COMPB LIST (new-listing shorts: event mean +13.5 % but daily book p 0.25 IS, squeezes), H-IX-5 (short the junk decile; loses to funding), XSPIT (weekly XS closed). Payer named: holders who do not anticipate a delisting (forced exit at the notice; spot delisting removes demand).
- **MDE (one-sided 5 %, power 80 %):** IS ~180 weeks: annualised Sharpe >= ~1.3; HO ~24 weeks: Sharpe >= ~3.7 (HO inconclusive almost surely).
- **Look-ahead risks:** Hazards walk-forward; no entry after a notice; final exits at modelled stressed cost; funding from trendx `fund` of the day after entry.
- **What a null teaches:** Delisting risk is priced before the notice, or squeezes and funding eat it; use the hazard only as a filter.

#### LIFE-7 (secondary; rank 21; raw P07): On the 614-perp PIT panel (incl. delisted), at least half of the IX quality score's 7-day rank IC is explained by the walk-forward delisting hazard (IX as a survival-risk premium)

- **H0 / H1:** IC(S | hazard) / IC(S) >= 0.5 / < 0.5.
- **Target:** 7-day relative log return (vol-standardised), daily decisions.
- **Conditioner:** IX quality score S recomputed from its registered recipe on the trendx panel; LIFE-1 hazard (walk-forward).
- **Horizon / universe:** 7d, daily origins / trendx 614-perp PIT panel.
- **Data:** data/research/trendx/daily_panel.parquet; the IX recipe (data/research/ix, research/reports/ix_2026-12-05.md); LIFE-1 hazards.
- **Test and inference:** Fama-MacBeth slopes of y on z(S) with and without the hazard control; ratio CI by 8-week block bootstrap; one-sided.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05) (IS 2023-01..).
- **Multiple-testing family:** XS (label ix_quality); N 75 today. Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (explanation of an existing XS result).
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'near-martingale (returns IC)' 0.049 -> **0.049**. V 3, F 0.6, L 2 -> EIV **0.128**.
- **Novelty (closest ids):** H-IX-1..6 (quality score predicts underperformance on today's 198 survivors). No mediation test exists.
- **MDE (one-sided 5 %, power 80 %):** IS ~180 weeks: the ratio's SE is about 0.2, so only a shrink to <= ~0.4 is detectable; HO has no power (IX's HO IC was -0.0365).
- **Look-ahead risks:** Reproduce IX's daily IC on its own survivor universe first (META2 rule 5); S recomputed only from PIT inputs.
- **What a null teaches:** IX's signal is not survival risk; if IX matters, it is something else (or noise).

#### LIFE-6 (secondary; rank 26; raw P06): After a Bybit delist_perp notice, liquidity collapses before the delisting: 1h turnover falls below 30 % of its pre-notice 30d median from day 3 on, and the 1h Parkinson range doubles (exit-cost measurement)

- **H0 / H1:** Median post-notice turnover ratio (day 3 .. delisting) >= 0.30 / < 0.30 (range ratio >= 2 as a second registered threshold).
- **Target:** log ratio of post-notice to pre-notice 1h turnover and Parkinson range, per event.
- **Conditioner:** notice time (known_ts); delisting time parsed from the notice text or the last bar.
- **Horizon / universe:** notice to delisting (typically 7-14 days) / by1h perps with a delist_perp notice (202 IS, 31 HO); flow_1m spread/depth paths for the ~7 notices in 2026-11 (descriptive).
- **Data:** data/research/casclong/by1h; data/research/wmn/events.parquet; lake flow_1m (2026-11-07..12-27).
- **Test and inference:** Wilcoxon signed-rank on per-event log ratios vs log 0.30, clustered by notice batch (same-day notices), one-sided.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** LIFE (proposed LIFECYCLE). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement of the cost of being caught).
- **Prior:** analyst 0.50 / 3 = 0.167, cap 'cost (measure)' 0.087 -> **0.087**. V 1, F 0.85, L 1 -> EIV **0.094**.
- **Novelty (closest ids):** H-WMN-4 measured returns after notices; no id measures post-notice liquidity.
- **MDE (one-sided 5 %, power 80 %):** IS 202 events in ~120 batches: median log-ratio shift >= ~0.25; HO 31 events: >= ~0.6.
- **Look-ahead risks:** Delisting time from the notice text by a registered parser; no feature after the notice is used for any forecast.
- **What a null teaches:** Liquidity stays until delisting, so being caught costs only the price move.

### 5.2 SCALE: Depth, cost and capacity at larger notional

Candidates: 5; summed EIV 0.97; prior sum 0.46; programme EIV 0.61 capped (0.61 by the round-1 rule); primary **SCALE-1**.

#### SCALE-1 (PRIMARY; rank 4; raw F01): Cross-sectional log depth within 100 bp is explained by log turnover and log RV (R^2 >= 0.7), and the coefficients fitted on 2026-11-07..12-02 predict 12-03..12-27 symbol depth with calibration slope in [0.8, 1.25]

- **H0 / H1:** Part-B R^2 < 0.7 or calibration slope outside [0.8, 1.25] / R^2 >= 0.7 and slope inside the band (bootstrap 90 % intervals inside).
- **Target:** symbol-level median of log(depth_bid_100 + depth_ask_100), TWA over minutes with book_cov >= 0.9 and book_span_bps >= 100; depth_25 as an arm.
- **Conditioner:** log 24h turnover (buy + sell notional), log 1h RV from 1m mids, log tick-size-to-price.
- **Horizon / universe:** cross-section, per part / ~238 Bybit linear perps in flow_1m.
- **Data:** lake flow_1m (2026-11-07..12-27; LAKE-TIEBREAK reader for 12-09..12-18); lake instruments (tick size).
- **Test and inference:** OLS on Part A; Part-B R^2 and calibration slope (B outcome on A-predicted), symbol bootstrap 90 % CIs; interval rule as LIQ-1.
- **Segments:** post-cutoff only: all data are clean_holdout; internal split Part A 2026-11-07..12-02 / Part B 12-03..12-27.
- **Multiple-testing family:** LIQ (maps to FORECAST, as LIQ-1 did); proposed cleaner: a new EXECUTION family for cost/execution ids (today in residual OTHER). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement; it feeds SCALE-2).
- **Prior:** analyst 0.50 / 3 = 0.167, cap 'cost (measure)' 0.087 -> **0.087**. V 3, F 0.8, L 2 -> EIV **0.249**.
- **Novelty (closest ids):** H-MD2 (activity scaling: per-day exponents unstable, contradicts; LOO R^2 0.92), H-IX-20 (next-minute depth), H-WS10-1 (own impact at $50-200; contradicts), H-LIQ-1 (bar spread proxy; contradicts), XSPIT D-LIQ-1c (turnover model ranks spreads, Spearman 0.72, slope 1.41).
- **MDE (one-sided 5 %, power 80 %):** n ~238: SE(slope) ~0.04-0.06 and SE(R^2) ~0.03; a true slope <= 0.7 or >= 1.4 fails with power ~0.8.
- **Look-ahead risks:** Cross-sectional only (no forecast); exclude truncated books (book_span < 100 bp); skip the 4 GB of stale .tmp files.
- **What a null teaches:** Depth cannot be recovered from turnover and vol; historical capacity work must stay forward-only.

#### SCALE-2 (secondary; rank 3; raw F02): Under a square-root impact cost calibrated on flow_3s depth (SCALE-1 applied point in time), the v1c crypto sleeve keeps >= 90 % of its net Sharpe at USD 1M per trade; capacity curve at 0.1 / 1 / 10M reported (gated on SCALE-1)

- **H0 / H1:** Lower 90 % bound of Sharpe(1M) / Sharpe(base) < 0.9 / Lower bound >= 0.9.
- **Target:** v1c crypto sleeve daily net P&L re-costed per trade size.
- **Conditioner:** impact = Y sigma sqrt(Q / D100) with D100 from SCALE-1 and PIT turnover; Y fitted on flow_3s sweeps.
- **Horizon / universe:** v1c book, IS 2022-01..2026-06 / the six coins of v1c's crypto sleeve, and the v1c' coins (BTC, ETH, SOL, XRP, HYPE; ZEC is not in the lake).
- **Data:** data/research/bookv1, bookv1_prime; SCALE-1 model; lake flow_3s (Y calibration, chunked); trendx turnover.
- **Test and inference:** ratio of Sharpes with an SCALE-1 coefficient bootstrap (model uncertainty) and a stationary bootstrap (sampling).
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05); in the HO weeks of 2026-11/12 the depth is measured directly, not modelled.
- **Multiple-testing family:** TREND (label BOOKV1-CAP, matched by 'BOOKV1-.+'); N 2,033 today. Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** break-even notional = trade size at which impact per trade equals 50 % of the 0.26 R trend margin (PAYSCAN); reported.
- **Prior:** analyst 0.45 / 3 = 0.150, cap 'cost (standalone)' 0.108 -> **0.108**. V 3, F 0.7, L 2 -> EIV **0.267**.
- **Novelty (closest ids):** EXEC-V1C (execution at today's size: at most +-0.02 Sharpe), D-CARRYX-3 (capacity of the hedged alt sleeve), H-WS10-1. No capacity id for the book.
- **MDE (one-sided 5 %, power 80 %):** model-uncertainty interval, not sampling power; the decision rests on the lower bound.
- **Look-ahead risks:** Depth model fitted post-cutoff and applied to 2022+ (extrapolation, flagged); reproduce v1c 1.38-1.40 first.
- **What a null teaches:** At >= $1M per trade the crypto sleeve's edge is eaten; a server deployment must cap notional at the reported break-even (the futures sleeve is not measurable: no depth data).

#### SCALE-4 (secondary; rank 11; raw F04): The per-coin residual of the TRENDX turnover spread model is persistent across Part A and Part B (Spearman >= 0.7) and loads on tick-size-to-price (+) and listing age (-)

- **H0 / H1:** Spearman(residual_A, residual_B) < 0.7 / >= 0.7 (and the two registered signs).
- **Target:** log(measured quoted half-spread / turnover-model half-spread), symbol median per part.
- **Conditioner:** tick size / price, log listing age.
- **Horizon / universe:** cross-section / ~238 flow_1m linear perps.
- **Data:** lake flow_1m spread_bps; trendx turnover; lake instruments.
- **Test and inference:** Spearman with symbol bootstrap; OLS of residual_B on the two characteristics.
- **Segments:** post-cutoff only; internal split.
- **Multiple-testing family:** LIQ (maps to FORECAST). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement; use: a coin effect for PIT costs in book research).
- **Prior:** analyst 0.50 / 3 = 0.167, cap 'cost (measure)' 0.087 -> **0.087**. V 2, F 0.85, L 1 -> EIV **0.168**.
- **Novelty (closest ids):** XSPIT D-LIQ-1c (model slope 1.41, compresses wide spreads); H-LIQ-1 (contradicts).
- **MDE (one-sided 5 %, power 80 %):** n ~238: SE(Spearman) ~0.04.
- **Look-ahead risks:** None material (cross-section).
- **What a null teaches:** The residual is noise; keep the turnover model (with XSPIT's optional 1.4x elasticity).

#### SCALE-5 (secondary; rank 13; raw F05): In top-decile market-RV hours, depth within 100 bp falls by more than the SCALE-1 model predicts (mean residual < -0.3 log points): stress capacity is lower than calm capacity

- **H0 / H1:** Mean SCALE-1 residual in top-decile market-RV hours >= -0.3 / < -0.3.
- **Target:** hourly log depth_100 residual from the SCALE-1 model (hourly re-estimate of turnover and RV).
- **Conditioner:** equal-weight market 1h RV decile.
- **Horizon / universe:** hourly / flow_1m linear perps.
- **Data:** lake flow_1m.
- **Test and inference:** pooled symbol-hour residual mean, two-way clustered (symbol, hour); one-sided; replicated in Part B.
- **Segments:** post-cutoff only; internal split.
- **Multiple-testing family:** LIQ (maps to FORECAST). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement; use: stress haircut on SCALE-2 exits).
- **Prior:** analyst 0.45 / 3 = 0.150, cap 'cost (measure)' 0.087 -> **0.087**. V 2, F 0.8, L 1 -> EIV **0.159**.
- **Novelty (closest ids):** H-AS2, H-GEO8 (hour-of-day spread/depth profile), H-MS5 (spread -> own vol; contradicts).
- **MDE (one-sided 5 %, power 80 %):** ~120 top-decile hours per part, clustered: mean residual detectable at ~0.1 log points.
- **Look-ahead risks:** Market RV of the same hour (contemporaneous, descriptive); no forecast claim.
- **What a null teaches:** The turnover/RV model already captures stress depth; no stress haircut beyond it.

#### SCALE-3 (secondary; rank 22; raw F03): After a 3 s sweep removing >= 50 % of same-side depth within 25 bp, depth recovers with a per-coin half-life that is persistent (Part A vs B Spearman >= 0.6) and longer for low-turnover coins

- **H0 / H1:** Spearman(tau_A, tau_B) < 0.6 or turnover slope >= 0 / Spearman >= 0.6 and slope < 0.
- **Target:** per-coin median time for depth_25 (same side) to regain 90 % of its pre-sweep level.
- **Conditioner:** sweep events from taker notional vs depth; log turnover.
- **Horizon / universe:** seconds to minutes / Bybit linear perps with >= 30 sweeps per part.
- **Data:** lake flow_3s (2026-11-07..12-29; chunked reader by day and 40-symbol groups).
- **Test and inference:** Spearman with symbol bootstrap; cross-sectional OLS of log tau on log turnover; one-sided.
- **Segments:** post-cutoff only; internal split Part A / Part B as SCALE-1.
- **Multiple-testing family:** LIQ (maps to FORECAST). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement; use: slicing schedules for large exits).
- **Prior:** analyst 0.40 / 3 = 0.133, cap 'cost (measure)' 0.087 -> **0.087**. V 2, F 0.6, L 1 -> EIV **0.124**.
- **Novelty (closest ids):** 0 registry hits for 'resilience'. Closest: H-AS2 (withdrawal precedes moves; owned by LIQPIT), H-IX-20.
- **MDE (one-sided 5 %, power 80 %):** ~200 coins: SE(Spearman) ~0.05, detects 0.6 vs ~0.45.
- **Look-ahead risks:** Depth is a 3 s TWA (no snapshots), so recovery is measured on TWA candles; book_cov >= 0.9.
- **What a null teaches:** Recovery speed is not a stable coin property; generic slicing will do.

### 5.3 TAILX: Per-coin tail heaviness and joint stop risk

Candidates: 5; summed EIV 0.76; prior sum 0.44; programme EIV 0.48 capped (0.48 by the round-1 rule); primary **TAILX-1**.

#### TAILX-1 (PRIMARY; rank 7; raw P31): Per-coin tail heaviness is persistent: a coin's trailing-180d rate of 1h |r| > 4 sigma exceedances (vs the pooled Student-t rate) improves its next-30d exceedance forecast over the pooled-t rate

- **H0 / H1:** Mean negative-binomial log score (pooled-t offset + own tail term) <= that of the pooled-t rate / Higher log score.
- **Target:** count of 1h bars with |r| > 4 sigma_hat (sigma_hat = house EWMA known at t-1; the 4-sigma stop-cap level) over the next 30 days.
- **Conditioner:** log(1 + own 180d exceedances / expected under pooled t), shrunk; pooled nu fitted walk-forward.
- **Horizon / universe:** 30d, weekly origins / Binance 180 perps (2021+) and Bybit 775 perps (2024-12+, incl. 265 that stopped trading).
- **Data:** data/research/casclong/bn1h, by1h.
- **Test and inference:** per coin-origin log-score difference, date-averaged; DM one-sided NW lag 4.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05) (IS from 2021-07 after burn-in on Binance; HO origins to 2026-11).
- **Multiple-testing family:** FORECAST (label jumps). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement; use: per-coin stop caps and size haircuts).
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'vol / risk' 0.165 -> **0.100**. V 2, F 0.85, L 2 -> EIV **0.210**.
- **Novelty (closest ids):** H-VB4 (panel Hawkes on 1h 2-sigma exceedances vs HAR-t: contradicts, so temporal clustering does not help); H-JD2 (BTC; tiny skill), H-WS05-4/5, H-WS05-13 (stop slip at 4 sigma: median 1.7 bp, p99 40 bp). This claim is about cross-sectional heterogeneity, not clustering.
- **MDE (one-sided 5 %, power 80 %):** IS ~250 weekly origins, N_eff ~60-80: d >= ~0.3 sigma_d; HO ~22 origins: >= ~1 sigma_d (inconclusive likely).
- **Look-ahead risks:** sigma_hat to t-1; the Binance list may be survivor-conditioned (rows from by1h are survivorship-safe); nu walk-forward.
- **What a null teaches:** One pooled t tail fits every coin after vol scaling; stop caps need no per-coin tail adjustment.

#### TAILX-3 (secondary; rank 10; raw P33): A coin's share of 4-sigma exceedances that coincide with a BTC 2-sigma hour is persistent (Spearman across halves >= 0.5), and a co-exceedance model beats independence for joint 4-sigma hours among the v1c' coins

- **H0 / H1:** Spearman < 0.5, or joint-event log score (co-exceedance) <= independence / Both hold.
- **Target:** per-coin co-exceedance share; joint indicator that >= 2 v1c' coins exceed 4 sigma in the same hour (next 30d count).
- **Conditioner:** trailing co-exceedance shares; BTC exceedance rate.
- **Horizon / universe:** 30d / bn1h/by1h perps; v1c' coins for the joint arm.
- **Data:** casclong bn1h, by1h; lake bars for BTC.
- **Test and inference:** split-half Spearman with symbol bootstrap; DM on Poisson log score, NW lag 4.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** FORECAST (label jumps). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (use: the 3-open-positions limit's joint tail).
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'vol / risk' 0.165 -> **0.100**. V 2, F 0.8, L 1 -> EIV **0.180**.
- **Novelty (closest ids):** H-WS05-17 (live limits contain the measured joint tail), CORR-1 (average correlation HAR), H-LEV7.
- **MDE (one-sided 5 %, power 80 %):** ~180-400 coins: SE(Spearman) ~0.05; joint arm IS ~250 origins: d >= 0.3 sigma_d.
- **Look-ahead risks:** Same as TAILX-1.
- **What a null teaches:** Tail co-movement is just correlation; CORR's HAR-z is enough for joint risk.

#### TAILX-4 (secondary; rank 19; raw P34): Signed tail asymmetry (up vs down 4-sigma exceedances, trailing 180d) is persistent per coin (Spearman across non-overlapping halves >= 0.3) and beats the pooled ratio for next-30d asymmetry

- **H0 / H1:** Spearman < 0.3 or no log-score gain / Both hold.
- **Target:** share of next-30d 4-sigma exceedances that are up-moves.
- **Conditioner:** own trailing up-share (shrunk to the pooled share).
- **Horizon / universe:** 30d / bn1h, by1h.
- **Data:** casclong bn1h, by1h.
- **Test and inference:** split-half Spearman; binomial log-score DM, NW lag 4.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** FORECAST (label jumps). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (use: asymmetric long/short stop distances per coin).
- **Prior:** analyst 0.25 / 3 = 0.083, cap 'mixed persistence' 0.073 -> **0.073**. V 2, F 0.85, L 1 -> EIV **0.144**.
- **Novelty (closest ids):** H-XSP-5 (realised skew -> returns; null), H-SHMM-4 (pump gate). None on tail-asymmetry persistence.
- **MDE (one-sided 5 %, power 80 %):** ~180-400 coins: SE(Spearman) ~0.06.
- **Look-ahead risks:** As TAILX-1.
- **What a null teaches:** Tails are symmetric up to noise; one stop distance per coin is right.

#### TAILX-5 (secondary; rank 23; raw M07): Per-market tail heaviness (daily |r| > 4 sigma rate) in the 46 futures markets is persistent across 5-year blocks and improves next-year exceedance forecasts over the pooled-t rate

- **H0 / H1:** Log score (own tail term) <= pooled-t / Higher.
- **Target:** next-252-session count of daily |r| > 4 sigma_hat.
- **Conditioner:** own trailing 5y exceedance rate (shrunk).
- **Horizon / universe:** 1 year, annual origins (quarterly as robustness) / futures panel, 46 markets, 2000-09..2026-12.
- **Data:** data/research/cotx/raw, trendsr/raw (continuous fronts; COTRISK's gap/glitch rule).
- **Test and inference:** DM one-sided on annual origins pooled over markets, class-clustered.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05); the HO is one partial year, so the verdict rests on IS plus a forward read.
- **Multiple-testing family:** FORECAST (label jumps). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (use: V11 gap risk context).
- **Prior:** analyst 0.35 / 3 = 0.117, cap 'vol / risk' 0.165 -> **0.117**. V 1, F 0.85, L 1 -> EIV **0.119**.
- **Novelty (closest ids):** FUT-TAIL (sleeve vol predicts bad weeks), COTRISK (data-validity rule for gaps).
- **MDE (one-sided 5 %, power 80 %):** ~20 annual origins x 46 markets, class-clustered (7): d >= ~0.5 sigma_d.
- **Look-ahead risks:** Roll gaps and glitches removed by COTRISK's registered rule before counting.
- **What a null teaches:** Futures tails are homogeneous after vol scaling.

#### TAILX-2 (secondary; rank 25; raw P32): Listing age, turnover, OI/turnover, price level and funding extremity add to TAILX-1's own-history tail term

- **H0 / H1:** Log score (TAILX-1 + characteristics) <= log score (TAILX-1) / Higher (Clark-West, nested).
- **Target:** as TAILX-1.
- **Conditioner:** the five characteristics, rank-standardised.
- **Horizon / universe:** 30d, weekly origins / by1h perps (OI from 2024-12).
- **Data:** by1h; trendx (funding, listing age).
- **Test and inference:** Clark-West one-sided (nested); date-averaged.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** FORECAST (label jumps). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a.
- **Prior:** analyst 0.15 / 3 = 0.050, cap 'vol / risk' 0.165 -> **0.050**. V 2, F 0.85, L 1 -> EIV **0.105**.
- **Novelty (closest ids):** H-SHMM-3 (vol vs price-to-listing), H-VB4. Today's pattern: conditioners rarely add to own history.
- **MDE (one-sided 5 %, power 80 %):** IS ~80 weeks (by1h): d >= ~0.4 sigma_d; HO: no power.
- **Look-ahead risks:** Characteristics known at t.
- **What a null teaches:** Own history is enough; characteristics add nothing to tail forecasts.

### 5.4 OPTMS: Deribit option market microstructure

Candidates: 7; summed EIV 0.75; prior sum 0.46; programme EIV 0.42 capped (0.48 by the round-1 rule); primary **OPTMS-1**.

#### OPTMS-1 (PRIMARY; rank 8; raw D01): The traded taker cost of Deribit BTC/ETH options (effective half-spread to mark, from 768 days of ticks) is at least 25 % below the quote-based cost model PAYSCAN/TCAL used, in the weekly VRP cells (the E3 reopen test)

- **H0 / H1:** Median effective / modelled-quoted half-spread >= 0.75 in the 7d ATM cell / < 0.75.
- **Target:** per print e = side x (price - mark), in % of premium and in vol points (e / vega at the trade IV); cell daily medians.
- **Conditioner:** cells: 5-9 DTE |delta| 0.40-0.60 (primary), |delta| 0.20-0.30 (arm); non-block, non-combo, <= 25 contracts; quoted half-spread from the H-TCAL-1 calibrated model.
- **Horizon / universe:** per print, daily medians / BTC and ETH options.
- **Data:** data/research/deribit_ticks/{btc,eth} (2024-11-21..2026-12-28; 9.6M / 5.3M prints; aggressor side, IV, mark, index, block, combo, liq); data/research/tcal; PAYSCAN cost inputs; data/research/tardis_deribit first-of-month quotes for a mark-vs-mid check (licence: no row-level commit).
- **Test and inference:** daily median log(e / q_hat) per cell; one-sided t vs log 0.75 with NW lag 5; BTC and ETH pooled (date-averaged) with per-coin rows; Tardis days: |mark - quote mid| / half-spread reported, and if > 0.3 the claim uses quote mids on those days only and is flagged.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** OPTIONS (new label OPTMS; add to the OPTIONS regex); N 1,244 today. Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement); it decides whether OPTMS-2 may run.
- **Prior:** analyst 0.35 / 3 = 0.117, cap 'cost (measure)' 0.087 -> **0.087**. V 2, F 0.85, L 3 -> EIV **0.208**.
- **Novelty (closest ids):** H-TCAL-1 (quoted half-spread model on 72 Tardis days; R^2 0.57 IS), MKOUT (passive markouts negative after the 0.03 % fee), D-PAY-4 (PAYSCAN VRP gross 0.40 % vs cost 0.46 %), H-OPXR-3 (folder marks vs prints). No id measures traded costs on all days.
- **MDE (one-sided 5 %, power 80 %):** HO 181 days, assumed sd(daily log ratio) ~0.3 with NW: a mean ~0.07 log below the bar (ratio <= ~0.70) is detectable; IS 587 days: ~0.04.
- **Look-ahead risks:** Same-print comparison; prints within 1 s of an index jump are dropped (stale mark); `side` is the aggressor. Reproduce PAYSCAN's 0.46 % first (rule 5).
- **What a null teaches:** Traded costs are as wide as quotes: E3 closes for good at VIP0 costs, and no option monetisation is re-tested without a fee tier.

#### OPTMS-6 (secondary; rank 18; raw X04): FORWARD: on the deribit_rec 1-min top of book (from 2026-12-25), effective / true quoted half-spread is <= 0.75 in the 7d ATM cells (forward replication of OPTMS-1 with real quotes)

- **H0 / H1:** Median effective / quoted >= 0.75 / < 0.75.
- **Target:** per print effective half-spread over the prevailing recorder quote half-spread.
- **Conditioner:** as OPTMS-1.
- **Horizon / universe:** per print; read after 90 recorder days (2027-03-25) / BTC, ETH options.
- **Data:** data/research/deribit_rec/{trades,tob,fwd} (from 2026-12-25).
- **Test and inference:** daily median log ratio vs log 0.75, NW lag 5, one-sided.
- **Segments:** forward-only (all clean_holdout); one read on or after 2027-03-25.
- **Multiple-testing family:** OPTIONS (label OPTMS). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement).
- **Prior:** analyst 0.35 / 3 = 0.117, cap 'cost (measure)' 0.087 -> **0.087**. V 2, F 0.6, L 2 -> EIV **0.144**.
- **Novelty (closest ids):** OPTMS-1 (marks); H-TCAL-1 (quotes on 72 days).
- **MDE (one-sided 5 %, power 80 %):** 90 days: mean log ratio ~0.09 below the bar.
- **Look-ahead risks:** Recorder gaps (gaps.jsonl) excluded; quotes taken strictly before each print.
- **What a null teaches:** The mark-based OPTMS-1 number does not hold against real quotes.

#### OPTMS-2 (secondary; rank 24; raw D02): Re-costed at OPTMS-1's traded costs plus VIP0 fees, PAYSCAN's weekly ATM short straddle (delta-hedged as registered there) earns a mean net return above T-bill on its margin (gated on OPTMS-1 IS supports)

- **H0 / H1:** Mean net excess return per trade <= 0 / > 0 (one-sided; 3a tier p < 0.15).
- **Target:** per-trade net P&L over CAP notional minus T-bill accrual on margin.
- **Conditioner:** effective-cost ratio from OPTMS-1, estimated walk-forward; before 2024-11 the IS ratio is applied to quoted costs (extrapolation, flagged).
- **Horizon / universe:** weekly / BTC, ETH.
- **Data:** PAYSCAN VRP-7D-ATM build (data/research/payscan); OPTMS-1 outputs; lake alt_series FRED DGS3MO.
- **Test and inference:** NW t (lag 4) one-sided; 3a tier; DSR at ledger.n_trials('OPTIONS').
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** OPTIONS (label OPTMS). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** break-even: round trip <= 0.40 % of CAP notional (PAYSCAN gross) net of cash, i.e. >= 13 % below the 0.46 % PAYSCAN cost; taker fee 0.03 % of underlying per leg, capped at 12.5 % of premium.
- **Prior:** analyst 0.10 / 3 = 0.033, cap 'vol trade x 0.5 (E3 LOW-YIELD)' 0.019 -> **0.019**. V 4, F 0.6, L 3 -> EIV **0.106**.
- **Novelty (closest ids):** D-PAY-4, H-OPTW1-*, SVIX, O6FOMC, OPTW3, INTAKE3 GEX/NBP straddles: every option monetisation at our costs failed. This is the one re-test META2's E3 reopen condition allows.
- **MDE (one-sided 5 %, power 80 %):** IS ~330 weeks: annualised Sharpe >= ~1.0; HO 26 weeks: >= ~3.5.
- **Look-ahead risks:** Walk-forward cost ratio; reproduce PAYSCAN first; spike weeks (e.g. 2026-08-14..19) kept.
- **What a null teaches:** The variance premium does not cover even traded costs; E3 is exhausted at any VIP0 cost.

#### OPTMS-7 (secondary; rank 27; raw D07): Deribit's mark is biased for OTM wings (|delta| < 0.15): over the next hour the volume-weighted mid of buyer- and seller-initiated prints sits >= 0.5 vol pt above the mark-implied IV for puts

- **H0 / H1:** Mean (print-mid IV - mark IV) <= 0.5 vol pt for OTM puts / > 0.5 vol pt.
- **Target:** IV gap between the next-hour two-sided print mid and the mark-implied IV.
- **Conditioner:** moneyness and tenor buckets; forward from same-expiry put-call parity (OPTW2-B7 machinery).
- **Horizon / universe:** 1h / BTC, ETH options.
- **Data:** deribit_ticks.
- **Test and inference:** day-clustered mean, one-sided.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** OPTIONS (label OPTMS). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement; use: marking option P&L in svix_fwd and the desk).
- **Prior:** analyst 0.40 / 3 = 0.133, cap 'cost (measure)' 0.087 -> **0.087**. V 1, F 0.85, L 1 -> EIV **0.094**.
- **Novelty (closest ids):** H-OPXR-3 (folder-model marks vs prints), H-OPXR-5 (DVOL vs ATM IV).
- **MDE (one-sided 5 %, power 80 %):** IS 587 days: ~0.15 vol pt; HO 181 days: ~0.3 vol pt.
- **Look-ahead risks:** Mark-implied IV needs a forward: parity forward from the same timestamp only.
- **What a null teaches:** Deribit's mark is unbiased; no mark adjustment is needed.

#### OPTMS-5 (secondary; rank 28; raw D05): Deribit liquidation-flagged option prints trade at an effective half-spread >= 2x that of matched non-liquidation prints, and half of the gap reverts within 1h (a forced-flow payment)

- **H0 / H1:** Matched ratio (liq / non-liq effective half-spread) < 2 or reversion < 50 % / Ratio >= 2 and >= 50 % reverted by the next screen prints within 1h.
- **Target:** effective half-spread to mark; subsequent screen-trade price vs the liquidation print.
- **Conditioner:** liq flag; matches on instrument-hour, side and size decile.
- **Horizon / universe:** per print, 1h / BTC, ETH options.
- **Data:** deribit_ticks (liq prints 2-43 per day).
- **Test and inference:** matched log-ratio, day-clustered, one-sided; reversion share with bootstrap.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** OPTIONS (label OPTMS). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement; harvesting it needs a maker tier, E4).
- **Prior:** analyst 0.45 / 3 = 0.150, cap 'cost (measure)' 0.087 -> **0.087**. V 1, F 0.8, L 1 -> EIV **0.090**.
- **Novelty (closest ids):** 0 registry hits for option liquidation prints.
- **MDE (one-sided 5 %, power 80 %):** IS ~10k liq prints: ratio >= ~1.2x detectable; HO ~1k: >= ~1.4x.
- **Look-ahead risks:** None material (same-time matching).
- **What a null teaches:** The liquidation engine executes near fair; there is no forced-flow payment on Deribit options.

#### OPTMS-3 (secondary; rank 29; raw D03): Net taker demand for OTM puts over calls (30d, vega-weighted) explains the RR25_30 skew beyond realised skew, trailing return and DVOL, and its same-day IV impact is larger in puts (demand-pressure payer)

- **H0 / H1:** Slope of RR25_30 changes on demand changes >= 0 (no extra put richness) / < 0 (more put demand, more negative RR).
- **Target:** weekly change in RR25_30 (deribit_svi, 08:00 UTC).
- **Conditioner:** D = (net taker vega OTM puts - OTM calls) / total vega, from ticks before 08:00; realised skew 30d, 30d return, log DVOL.
- **Horizon / universe:** weekly changes (levels as a robustness row) / BTC, ETH.
- **Data:** deribit_ticks; lake alt_series deribit_svi and dvol.
- **Test and inference:** pooled OLS, Driscoll-Kraay SE; one-sided; impact asymmetry by event regression of next-print IV on signed vega x put.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** OPTIONS (label OPTMS). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement).
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'academic' 0.046 -> **0.046**. V 1, F 0.85, L 1 -> EIV **0.059**.
- **Novelty (closest ids):** H-IN3-05 / D-IN3-4 (NBP moves DVOL the same day, t 4.4 IS; no next-day reversal), SURF-3 (RR25 predicts a smaller, not larger, downside share). Source: Garleanu-Pedersen-Poteshman.
- **MDE (one-sided 5 %, power 80 %):** IS ~84 weeks x 2 coins: partial r >= ~0.2; HO 26 weeks: >= ~0.35.
- **Look-ahead risks:** Ticks strictly before the 08:00 surface fit (SURF verified the surface is PIT).
- **What a null teaches:** Skew at Deribit is not demand-driven; put richness reflects basis/funding (as OPTW3 found for RR trades).

#### OPTMS-4 (secondary; rank 30; raw D04): Per unit of vega, block prints move subsequent screen-trade IV less (1h, 24h) than screen prints of the same direction and size decile (blocks are less informed)

- **H0 / H1:** Block x signed-vega interaction >= 0 / < 0.
- **Target:** change in screen-trade IV of the same instrument over 1h and 24h.
- **Conditioner:** signed vega of the print, block flag, size decile, DVOL.
- **Horizon / universe:** 1h, 24h / BTC, ETH options.
- **Data:** deribit_ticks (blocks ~1-3 % of prints).
- **Test and inference:** event regression clustered by day; one-sided on the interaction.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** OPTIONS (label OPTMS). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement).
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'academic' 0.046 -> **0.046**. V 1, F 0.7, L 1 -> EIV **0.052**.
- **Novelty (closest ids):** None on block impact. H-OPXR-3 excluded blocks.
- **MDE (one-sided 5 %, power 80 %):** ~587 IS days clustered: an interaction of ~10 % of the screen impact; HO ~25 %.
- **Look-ahead risks:** Subsequent screen IV may be stale on illiquid strikes: require >= 3 screen prints in the window.
- **What a null teaches:** Blocks are as informed as screen trades.

### 5.5 FCAP: Funding extremes on the broad panel

Candidates: 3; summed EIV 0.52; prior sum 0.41; programme EIV 0.36 capped (0.36 by the round-1 rule); primary **FCAP-1**.

#### FCAP-1 (PRIMARY; rank 6; raw P23): The onset of an extreme-funding episode (|daily funding| >= 0.30 %) within 7 days is forecast better by own funding state plus turnover change, OI build-up, 7d return, drawdown and listing age than by own funding state alone

- **H0 / H1:** Out-of-sample log loss (full) >= log loss (own-funding-only logit: 90d percentile, level, 3d change) / Lower log loss (and higher AUC) for the full model.
- **Target:** 1 if |daily funding| >= 0.30 % (about 110 %/yr) on any day in (t, t+7d], given no episode on day t; robustness thresholds 0.15 % and 0.60 %.
- **Conditioner:** own funding state (baseline); 7d turnover change, 72h OI build-up (by1h, from 2024-12), 7d return, drawdown from 30d high, log listing age.
- **Horizon / universe:** 7 days, daily origins / trendx 614-perp panel (2021-01..2026-12-17); by1h for OI.
- **Data:** data/research/trendx/daily_panel.parquet (fund); lake funding 8h (92 symbols, interval check); data/research/casclong/by1h (oi).
- **Test and inference:** expanding walk-forward logit (quarterly refit); date-averaged log-loss difference; DM one-sided NW lag 7; DeLong delta-AUC; reliability.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** FORECAST (new label FCAP; funding states are in FORECAST's description). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement). Payer: the crowded side pays (shorts in squeezes, longs in manias).
- **Prior:** analyst 0.30 / 3 = 0.100, cap 'persistent' 0.156 -> **0.100**. V 2, F 0.85, L 2 -> EIV **0.210**.
- **Novelty (closest ids):** 0 ids on funding extremes or caps. Closest: H-FUNDR-F1/F2 (regime deciles, 19-23 coins; HO DM t 3.1), POSFAC (cross-venue positioning adds nothing), XSPIT HO (funding -91 bp/week from shorts at the cap).
- **MDE (one-sided 5 %, power 80 %):** IS ~1,900 days, N_eff ~270 after overlap: d >= 0.15 sigma_d; HO ~170 days, N_eff ~24: d >= 0.5 sigma_d.
- **Look-ahead risks:** Use funding known by the end of day t-1; OI known_ts 4h; listing age from the first bar; interval changes (8h -> 4h/1h) handled by daily sums.
- **What a null teaches:** Extreme funding onsets are as forecastable from funding alone as from anything; a funding-risk filter needs no flow or price inputs.

#### FCAP-3 (secondary; rank 15; raw P25): Extreme-funding episodes show positive duration dependence: the hazard of an episode ending falls with its age (Weibull shape < 1)

- **H0 / H1:** Weibull shape >= 1 (memoryless or negative dependence) / Shape < 1.
- **Target:** episode end (first day |funding| < 0.15 % after an onset at >= 0.30 %).
- **Conditioner:** episode age; coin frailty; turnover and sign of funding as covariates.
- **Horizon / universe:** episode duration / trendx 614-perp panel episodes.
- **Data:** data/research/trendx/daily_panel.parquet.
- **Test and inference:** discrete-time hazard with log-age term and gamma frailty; one-sided Wald on the age slope; cluster by onset week.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05) (episodes classified by onset date).
- **Multiple-testing family:** FORECAST (label FCAP). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement; use: exit timing of funding-paying shorts).
- **Prior:** analyst 0.45 / 3 = 0.150, cap 'persistent' 0.156 -> **0.150**. V 1, F 0.9, L 1 -> EIV **0.155**.
- **Novelty (closest ids):** FUNDR's regime half-life (~34h) is for deciles, not for extremes. None on durations.
- **MDE (one-sided 5 %, power 80 %):** IS (assumed >= 500 episodes): shape SE ~0.03, detects shape <= ~0.92; HO (~50 episodes): shape <= ~0.75.
- **Look-ahead risks:** Episodes still open at a segment end are right-censored, not dropped.
- **What a null teaches:** Episodes are memoryless; an episode's age carries no exit information.

#### FCAP-2 (secondary; rank 16; raw P24): A reduced FUNDR-F1 design beats Markov persistence for the 72h funding regime on >= 400 broad-panel perps FUNDR never used (incl. delisted) (replication on new assets)

- **H0 / H1:** Regime-class Brier (F1-lite) >= Brier (Markov) / Lower Brier for F1-lite.
- **Target:** 72h-ahead funding regime: bottom / middle / top decile of the coin's own trailing 90d funding.
- **Conditioner:** own 90d percentile, 3d change, OI build-up (by1h only), 7d return, trend sign (no account buy ratio).
- **Horizon / universe:** 72h, daily origins / trendx perps not among FUNDR's coins, >= 120 days of funding.
- **Data:** data/research/trendx/daily_panel.parquet; by1h; FUNDR code (reproduce F1 on its own coins first).
- **Test and inference:** date-averaged Brier difference; DM one-sided NW lag 3.
- **Segments:** llm_in_sample to 2026-06-30, clean_holdout from 2026-07-01; std verdict rule (IS one-sided p < 0.05; HO same sign and one-sided p < 0.05).
- **Multiple-testing family:** FORECAST (label FCAP). Holm within the block; DSR / Sidak at `ledger.n_trials(family)` on the test date as the harsh reading.
- **Cost break-even:** n/a (measurement).
- **Prior:** analyst 0.60 / 3 = 0.200, cap 'persistent' 0.156 -> **0.156**. V 1, F 0.85, L 1 -> EIV **0.153**.
- **Novelty (closest ids):** H-FUNDR-F1/F2 (survivor; same claim on 19-23 liquid coins); H-POS-1L (majors' factor on 18 alts, contradicts by DM, Clark-West +0.19).
- **MDE (one-sided 5 %, power 80 %):** IS ~1,900 days: d >= 0.10 sigma_d; HO ~170 days: d >= 0.3 sigma_d.
- **Look-ahead risks:** FUNDR reproduced first (rule 5); daily-sum funding instead of 8h prints.
- **What a null teaches:** Funding-regime forecastability is a property of liquid coins only; the funding guard should not be extended to small caps.

## 6. Recommended launch order, with RAM

The machine has 31 GB; keep at least 1.2 GB free; about 3 research agents at once. LIQPIT and UNTESTED-1 are running now, and LIQPIT reads flow_3s.

**1. LIFE now. Primary LIFE-1, prior 0.133, EIV 0.359 (the highest single candidate).**
- **Why first.** It is the least-mined data on disk: 294 delisting and 781 listing notices with millisecond timestamps, used so far only for one return event study (H-WMN-4). The target is rule-driven (exchanges delist on liquidity and project status), so features have a mechanical reason to work, unlike today's conditioners. It turns survivorship, a bias every XS and broad-trend programme has had to caveat, into a measured quantity (LIFE-3, LIFE-7).
- **A null still pays.** It certifies the turnover floor as a sufficient survivorship guard for every universe rule.
- **Order inside the block.** Build one weekly feature panel (trendx daily + by1h daily aggregates + notices). LIFE-1, LIFE-2, LIFE-5, LIFE-8 and LIFE-10 run on it together. LIFE-3, LIFE-7 and LIFE-4 use the walk-forward LIFE-1 hazards; LIFE-4 runs only if LIFE-1's IS segment supports. LIFE-6 is descriptive and cheap. Register the forward read of the frozen LIFE-1 model at the same time.
- **RAM.** Stream by1h per file into daily aggregates (needed columns only: ts, close, qv, n, oi). Peak about 0.8 GB; give it `--mb 1200`. Light slot.
- **First step (META2 rule 5).** Reproduce TRENDX's broad IS Sharpe (0.26) before LIFE-3, and IX's published IC before LIFE-7.

**2. OPTMS in parallel. Primary OPTMS-1, prior 0.087, EIV 0.208.**
- **Why.** It is the explicit reopen test META2 wrote for E3 ("a realised round-trip cost below the break-even: weekly straddle 0.40 % vs our 0.46 %"). The gap is only 13 %, and every cost so far came from quotes; traded prices usually sit inside the quotes. It uses the Deribit ticks, which are full-day, irreplaceable and almost unused, for measurement. It is cheap and decisive either way: a null closes E3 at VIP0 costs for good (L 3).
- **Order.** OPTMS-1 with OPTMS-5 and OPTMS-7 as arms in the same pass (same per-day loop). OPTMS-2 only if OPTMS-1's IS segment supports. Register OPTMS-6 (the recorder forward read, read on or after 2027-03-25) at the same time. OPTMS-3/4 only if a slot is idle.
- **RAM.** Process one day per coin at a time (~10–60k prints; vectorised Black-76 vegas). Peak under 0.5 GB; `--mb 900`, light slot. Never load all 15M prints at once (about 2 GB in pandas).

**3. SCALE when LIQPIT finishes. Primary SCALE-1, prior 0.087, EIV 0.249; SCALE-2 EIV 0.267.**
- **Why.** The user's charter is edge first and capital-agnostic, with a server deployment planned. Nobody has measured how much notional the only surviving book can carry. SCALE-2 answers that with a number and a break-even notional. SCALE-1 is the gate: if depth cannot be modelled from turnover, capacity stays forward-only.
- **Why third, not second.** It reads the same flow tables LIQPIT is reading; running both risks RAM contention, and LIQPIT may produce an hourly liquidity panel SCALE can reuse (reproduce it first, rule 5).
- **RAM.** SCALE-1/4/5 read flow_1m by day (~370k rows/day): peak ~0.6 GB, `--mb 900`. SCALE-2's impact coefficient needs flow_3s sweeps: chunked by day and 40-symbol groups as OF-CHUNK did (peak ~0.95 GB), `--mb 1500`, heavy slot, run alone. SCALE-3 (resilience) is the heaviest job here (flow_3s, all symbols); run it last and only if SCALE-1 passes.

**Next when a slot frees: TAILX, then FCAP.**
- TAILX-1 is light (bn1h + by1h streamed per file, peak ~0.6 GB) and gives the desk per-coin stop caps, but its parent idea is close to the contradicted H-VB4 and WS05-13 already showed stop slippage is small in R (p99 0.14 R), so its payoff is modest.
- FCAP reuses LIFE's daily panel (funding, OI, listing age): run it after LIFE has built and committed that panel. Peak ~0.6 GB.
- With LIFE (~0.8 GB) and OPTMS (~0.5 GB) running beside LIQPIT and UNTESTED-1, free RAM stays well above 1.2 GB at today's load.

## 7. Expected yield

| programme | candidates | prior sum | expected strict survivors (META2 reliability) | most likely survivor |
|---|---|---|---|---|
| LIFE | 10 | 1.04 | 0.72 | LIFE-5 or LIFE-1 (IS); HO underpowered |
| SCALE | 5 | 0.46 | 0.18 | SCALE-4 / SCALE-1 (internal split) |
| TAILX | 5 | 0.44 | 0.36 | TAILX-1 (IS) |
| OPTMS | 7 | 0.46 | 0.14 | OPTMS-1 (if traded costs really sit inside quotes) |
| FCAP | 3 | 0.41 | 0.32 | FCAP-2 (replication of a survivor) |
| **total** | 30 | 2.80 | **1.7** | |

- Read this as 0–2 strict survivors. Almost all will be measurements. A survivor among the four monetisation or book claims (LIFE-3, LIFE-4, OPTMS-2, SCALE-2) would be a surprise (about 0.2 expected together), and SCALE-2 is the most likely of those because it asks whether an existing edge survives cost, not whether a new one exists.
- Most HO reads at weekly or longer horizons will be inconclusive. LIFE is the exception in the medium term: at the 2025–26 notice rate, a refreshed scrape adds 10–25 delisting notices a month, so a frozen LIFE-1 model's forward read reaches ~80 events (ΔAUC MDE ~0.05) within about six months.
- The blocks are designed so that each null closes or bounds something: the survivorship guard (LIFE-1), E3 at VIP0 costs (OPTMS-1), forward-only capacity (SCALE-1), one pooled tail for stops (TAILX-1), funding-only risk filters (FCAP-1).

## 8. Data gaps that would unlock big ideas (downloads are the user's decision)

| # | data | size and cost | what it unlocks |
|---|---|---|---|
| 1 | Refresh of the Bybit / OKX / KuCoin announcement scrape (2026-11-27 -> now, then a daily feed) | < 5 MB, free (public announcement APIs) | LIFE's holdout grows from 31 notices, and the LIFE-1 forward read becomes decisive within ~6 months; LIFE-2's arms gain events |
| 2 | by1h extension to perps listed after mid-2026 (106 of 126 HO listing notices are missing) | ~20–40 MB, free (Bybit REST klines + OI) | HO power for LIFE-5, LIFE-8, LIFE-9, LIFE-10; and new-listing-complete HO cross-sections for any XS work |
| 3 | Bybit taker-buy split history (by1h `bq` is null) from Bybit's public daily trade dumps, aggregated on the fly to 1h | estimate: roughly 0.3–0.6 TB compressed to stream for all 775 perps over 2 years (BTC alone is ~50–150 MB a day; a low-cap-only subset is far smaller), ~1–2 GB kept; free but heavy; must not land in the lake raw (50 GB budget) | Tests XSPIT's taker-continuation lead on Bybit's own flow now (instead of H-LEADS1-TK1L on 2027-07-19); flow features for FCAP |
| 4 | Historical Bybit instrument metadata (max leverage, risk limits, funding-interval changes) | small; a third-party archive of contract specs (paid; availability to be checked) | Leverage cuts as a delisting early warning (P21) and funding-interval shortening as an extreme-funding warning (P22) on history, not only forward |
| 5 | Deribit option book / chain snapshots history (true quotes, OI) | large (hundreds of GB for full books; chain snapshots smaller), paid, licence forbids committing rows | OPTMS-1 against real quotes on every day (not marks); OI-weighted demand pressure (D29) |
| 6 | Second-nearby futures settlements | paid | Carry and basis momentum properly (M01, M02); still listed from round 1 |
| 7 | Token unlock calendars | paid | A direct test of LIFE-10's payer (hedgers of locked supply) and of post-listing decay |

Still open from earlier rounds: US BTC ETF NAVs (~2 MB, free) and USDT/USD + Coinbase 1h (< 50 MB, free).

## 9. Below the cut and forward-only ideas worth registering later

- **M01 roll-gap carry.** The continuous-front roll gaps of the yfinance futures carry the calendar spread on roll days. A carry signal could be rebuilt from them without second-nearby data, which would test the theory-of-storage payer on our data (META2 charter 5 allows that for an external idea). Kept below the cut because the roll dates are a vendor rule, one day's real move is as large as a month's carry, and the academic cap applies (prior ≤ 0.03, F ~0.4). Worth a data-validity check first (COTRISK's gap rule plus ETF proxies).
- **P21 / P22 forward reads.** From the lake instrument snapshots (since 2026-11): "a max-leverage cut precedes a delisting notice" and "a move to a shorter funding interval precedes an extreme-funding episode". Register once a few months of snapshots exist; they need no download.
- **D14 / D15 option flow states.** Kept out: no payer and no decision.

## 10. Registered ids that overlap (read them with the blocks instead of new ids)

- **H-WS05-13** (stop slip at 4σ on flow_3s; HO inconclusive: median 1.7 bp, p99 40 bp, 6.5 % over budget). TAILX should cite it and not re-test it.
- **H-VB4** (panel Hawkes vs HAR-t; contradicts) and **H-JD2**: TAILX-1 is framed as cross-sectional heterogeneity because temporal clustering already failed.
- **H-MD2** (activity scaling; contradicts on day-stability, LOO R² 0.92) and **H-IX-20** (next-minute depth; supports): SCALE-1 tests cross-sectional level stability, which MD2 did not.
- **H-AS2, H-F2, H-MS5b** belong to LIQPIT; **H-F1, H-F3, H-F4** to UNTESTED-1. SCALE avoids them.
- **H-WS02-10** (bars are survivor-only; supports) and **H-WMN-4** (delisting notice event study): LIFE builds on both.
- **H-CB-LS1..4** (COMPB new-listing shorts): LIFE does not re-test them; LIFE-9 and LIFE-10 measure the hedge ratio and funding they depend on.
- **H-TCAL-1** and **D-PAY-4**: OPTMS-1 reproduces PAYSCAN's 0.46 % and TCAL's model first.

## 11. Registration notes for the desk

- **Ledger labels.** LIFE -> a new LIFECYCLE family (regex `LIFE`), or FORECAST if the desk prefers the conservative mapping. LIFE-V and FCAP -> add to the FORECAST regex. OPTMS -> add to the OPTIONS regex. TRENDX-LIFE and BOOKV1-CAP already match TREND. LIQ already maps to FORECAST; a separate EXECUTION family for cost/execution ids (today in residual OTHER) would be cleaner. Labels `panel`, `ix_quality` and `jumps` already map to XS, XS and FORECAST.
- **Ids.** One id per candidate; `tier3a: true/false` at the top level of every trading row (LIFE-3, LIFE-4, OPTMS-2, SCALE-2); null polarity in the title where "supports" means "no effect".
- **Benchmarks (META2 rule 1).** LIFE-4 and OPTMS-2 state their excess over the T-bill in the success rule.
- **Gates.** LIFE-4 runs only if LIFE-1 IS supports; OPTMS-2 only if OPTMS-1 IS supports; SCALE-2 only if SCALE-1 passes; LIFE-3's filter needs LIFE-1's walk-forward hazards (its descriptive decomposition does not).
- **What was seen.** No outcome for any candidate. Coverage counts only (section 2). Known mechanisms: exchange delisting criteria, demand-pressure option pricing (Gârleanu–Pedersen–Poteshman), square-root impact. Their IS segments are weak evidence by construction (protocol §1).
- **Post hoc rule (META2 rule 2).** A lead found inside a block becomes a new block with new assets, venue or definitions.

## 12. Caveats

- **Priors are probably still optimistic.** META2 found new priors 2.6× too high after the divide-by-3, and today's seven programmes came in below their expected count. The EIV ranking is a ranking, not a calibrated forecast.
- **MDEs** use sample spans and horizon overlap, not data variances. Treat them as orders of magnitude.
- **LIFE's HO is short** because the notice scrape stopped on 2026-11-27, and the panels miss most perps listed after mid-2026. Its claims will be judged IS plus forward unless data gaps 1–2 are closed.
- **Marks are not mids.** OPTMS-1 measures cost against Deribit's mark. The Tardis check bounds the error on first-of-month days only; OPTMS-6 replicates against real quotes forward.
- **SCALE extrapolates.** Depth exists only from 2026-11-07; SCALE-2 applies a two-month depth model to 2022+ through turnover. The HO weeks use measured depth.
- **One regime for flow data** (Nov–Dec 2026, incl. Christmas); SCALE claims are clean-holdout-only with an internal split.

## Appendix A. Global EIV ranking of the 30 candidates

| rank | id | programme | prior | V | F | L | EIV |
|---|---|---|---|---|---|---|---|
| 1 | LIFE-1 | LIFE | 0.133 | 3 | 0.8 | 2 | 0.359 |
| 2 | LIFE-5 | LIFE | 0.150 | 2 | 0.85 | 1 | 0.275 |
| 3 | SCALE-2 | SCALE | 0.108 | 3 | 0.7 | 2 | 0.267 |
| 4 | SCALE-1 | SCALE | 0.087 | 3 | 0.8 | 2 | 0.249 |
| 5 | LIFE-2 | LIFE | 0.120 | 2 | 0.8 | 1 | 0.212 |
| 6 | FCAP-1 | FCAP | 0.100 | 2 | 0.85 | 2 | 0.210 |
| 7 | TAILX-1 | TAILX | 0.100 | 2 | 0.85 | 2 | 0.210 |
| 8 | OPTMS-1 | OPTMS | 0.087 | 2 | 0.85 | 3 | 0.208 |
| 9 | LIFE-8 | LIFE | 0.120 | 2 | 0.75 | 1 | 0.200 |
| 10 | TAILX-3 | TAILX | 0.100 | 2 | 0.8 | 1 | 0.180 |
| 11 | SCALE-4 | SCALE | 0.087 | 2 | 0.85 | 1 | 0.168 |
| 12 | LIFE-3 | LIFE | 0.045 | 4 | 0.7 | 2 | 0.166 |
| 13 | SCALE-5 | SCALE | 0.087 | 2 | 0.8 | 1 | 0.159 |
| 14 | LIFE-10 | LIFE | 0.150 | 1 | 0.9 | 1 | 0.155 |
| 15 | FCAP-3 | FCAP | 0.150 | 1 | 0.9 | 1 | 0.155 |
| 16 | FCAP-2 | FCAP | 0.156 | 1 | 0.85 | 1 | 0.153 |
| 17 | LIFE-9 | LIFE | 0.150 | 1 | 0.85 | 1 | 0.147 |
| 18 | OPTMS-6 | OPTMS | 0.087 | 2 | 0.6 | 2 | 0.144 |
| 19 | TAILX-4 | TAILX | 0.073 | 2 | 0.85 | 1 | 0.144 |
| 20 | LIFE-4 | LIFE | 0.033 | 4 | 0.7 | 2 | 0.132 |
| 21 | LIFE-7 | LIFE | 0.049 | 3 | 0.6 | 2 | 0.128 |
| 22 | SCALE-3 | SCALE | 0.087 | 2 | 0.6 | 1 | 0.124 |
| 23 | TAILX-5 | TAILX | 0.117 | 1 | 0.85 | 1 | 0.119 |
| 24 | OPTMS-2 | OPTMS | 0.019 | 4 | 0.6 | 3 | 0.106 |
| 25 | TAILX-2 | TAILX | 0.050 | 2 | 0.85 | 1 | 0.105 |
| 26 | LIFE-6 | LIFE | 0.087 | 1 | 0.85 | 1 | 0.094 |
| 27 | OPTMS-7 | OPTMS | 0.087 | 1 | 0.85 | 1 | 0.094 |
| 28 | OPTMS-5 | OPTMS | 0.087 | 1 | 0.8 | 1 | 0.090 |
| 29 | OPTMS-3 | OPTMS | 0.046 | 1 | 0.85 | 1 | 0.059 |
| 30 | OPTMS-4 | OPTMS | 0.046 | 1 | 0.7 | 1 | 0.052 |

## Appendix B. All 159 raw ideas and their screen

Codes: **KEEP** kept; **DUP** registered or owned by a running programme; **EXH** META2 exhausted/low-yield or closed today; **VAR** folded into a kept candidate; **LOW** low information value; **DATA** data not on disk; **POW** underpowered; **LAH** look-ahead or survivor-conditioned.

| raw | idea | data | screen | closest ids / reason / kept as |
|---|---|---|---|---|
| D01 | Traded (effective) option taker cost vs the quote-based cost model in the VRP cells | deribit_ticks | KEEP | OPTMS-1; H-TCAL-1, MKOUT, D-PAY-4 |
| D02 | Weekly ATM short straddle re-costed at traded costs | deribit_ticks + PAYSCAN | KEEP | OPTMS-2 (gated; E3 reopen test) |
| D03 | Net taker put-over-call demand explains RR25 (demand-pressure payer) | deribit_ticks + deribit_svi | KEEP | OPTMS-3; D-IN3-4, SURF-3 |
| D04 | Block prints carry less permanent IV impact than screen prints | deribit_ticks | KEEP | OPTMS-4 |
| D05 | Liquidation-flagged option prints pay a concession that reverts | deribit_ticks | KEEP | OPTMS-5; 0 registry hits |
| D06 | Recorder quotes vs traded costs, forward | deribit_rec | VAR | folded into OPTMS-6 (X04) |
| D07 | Deribit mark bias for OTM wings vs subsequent prints | deribit_ticks | KEEP | OPTMS-7; H-OPXR-3, H-OPXR-5 |
| D08 | Net customer vega buying predicts next-day DVOL reversal | deribit_ticks | DUP | H-IN3-05 (inconclusive) |
| D09 | Flow-based dealer gamma predicts next-day RV | deribit_ticks | DUP | H-IN3-01 (wrong sign) |
| D10 | Put/call volume ratio predicts BTC direction | deribit_ticks | EXH | E5 gamma/flow option signals 0/10 |
| D11 | Block-trade direction predicts next-day BTC return | deribit_ticks | EXH | E5 |
| D12 | 0-1DTE volume share predicts intraday RV beyond HAR + DVOL | deribit_ticks | EXH | E5; SURF: options add only the ATM level |
| D13 | Net vega by tenor predicts changes in the IV7/IV30 slope | deribit_ticks | EXH | E5; SURF-2 (slope adds nothing) |
| D14 | Daily net taker vega is autocorrelated (flow persistence) | deribit_ticks | LOW | no use without a payer or a decision |
| D15 | Trade-size mix (retail share) as a state for DVOL level | deribit_ticks | LOW | conditional vol claim, near-martingale (META2 rule 9) |
| D16 | Combo share as an institutional hedging state | deribit_ticks | LOW | no decision uses it |
| D17 | Taker P&L to expiry by size bucket (who pays the VRP) | deribit_ticks | DUP | D-PAY-4 (seller side) + MKOUT (maker markouts) |
| D18 | Intraday trade-IV residuals vs the 08:00 SVI revert | deribit_ticks | EXH | SVIX: B6 lead failed on real executions |
| D19 | Implied BTC-ETH correlation from options | none | DATA | no ETHBTC options |
| D20 | ETH vs BTC option costs | deribit_ticks | VAR | per-coin rows of OPTMS-1 |
| D21 | Day-ahead forecast of option effective cost (HAR-cost) | deribit_ticks | VAR | model arm of OPTMS-1 |
| D22 | Option cost by hour and around the 08:00 expiry window | deribit_ticks | VAR | arm of OPTMS-1 (clock rules E1 are closed for trading) |
| D23 | Option liquidation prints predict the next perp move | deribit_ticks | POW | ~10 prints/day; a direction claim |
| D24 | Put-call-parity forward vs perp basis persistence | deribit_ticks | DUP | H-OPTW2-B7 |
| D25 | Gamma scalping at traded costs | deribit_ticks | EXH | E3 option monetisation |
| D26 | Option-flow features in the desk FPT tool | deribit_ticks | EXH | SURF-6 null (2026-12-29); E5 |
| D27 | Block share of volume predicts next-week RV | deribit_ticks | EXH | E5 |
| D28 | Cumulative flow sign predicts expiry pinning | deribit_ticks | EXH | OPTW3: no pinning effect |
| D29 | OI-weighted demand pressure | none | DATA | no option OI history on disk |
| D30 | Sell rich puts when demand pressure is high | deribit_ticks | EXH | E3; OPTW3 RR trades = basis/funding |
| F01 | Depth within 100 bp from turnover and RV, internal split | flow_1m | KEEP | SCALE-1; H-MD2, H-IX-20, H-LIQ-1 |
| F02 | v1c crypto sleeve capacity at 0.1/1/10M per trade | flow_3s + bookv1 | KEEP | SCALE-2; EXEC-V1C, D-CARRYX-3 |
| F03 | Depth resilience half-life per coin | flow_3s | KEEP | SCALE-3; 0 hits for resilience |
| F04 | Turnover-model spread residual is a persistent coin effect | flow_1m | KEEP | SCALE-4; XSPIT D-LIQ-1c |
| F05 | Depth falls beyond the model in stress hours | flow_1m | KEEP | SCALE-5; H-AS2, H-GEO8 |
| F06 | HAR-spread next-hour forecast | flow_3s | DUP | H-LIQ-3 (LIQPIT, running) |
| F07 | Spread commonality predicts market RV | flow_3s | DUP | H-LIQ-5 (LIQPIT, running) |
| F08 | Bar-close crowding after 4h closes | flow_3s | DUP | H-LIQ-4 (LIQPIT, running) |
| F09 | OFI explains and predicts mid moves | flow_1m | DUP | H-F1 (UNTESTED-1) |
| F10 | Banded OBI beyond L1 | flow_3s | DUP | H-F2 (LIQPIT folds it) |
| F11 | Spot vs perp taker divergence | flow_1m | DUP | H-F3 (UNTESTED-1) |
| F12 | Weekend flow regimes | flow_1m | DUP | H-F4 (UNTESTED-1) |
| F13 | Liquidity withdrawal precedes moves | flow_3s | DUP | H-AS2 (LIQPIT) |
| F14 | Spread predicts own vol | flow_3s | DUP | H-MS5 (contradicts), H-MS5b (LIQPIT) |
| F15 | Next-minute depth forecast | flow_3s | DUP | H-IX-20 (supports) |
| F16 | Spot-perp information share | flow_3s | DUP | H-WS10-12 |
| F17 | Perp-spot basis reverts within the hour | flow_3s | DUP | H-RV4 (forward) |
| F18 | Microprice predicts the next minute | flow_3s | DUP | H-F1/F2 family, H-PART3 |
| F19 | Depth asymmetry predicts the next funding print | flow_1m | EXH | closed today: POSFAC (cross-venue and flow add nothing to F1) |
| F20 | Taker-flow continuation XS on flow_1m | flow_1m | DUP | H-LEADS1-TK1L (later read 2027-07-19) |
| F21 | Hour-of-day depth profile | flow_1m | DUP | H-GEO8 |
| F22 | Liquidation sweeps recover slower than organic sweeps | flow_3s + liquidations | VAR | arm of SCALE-3 |
| F23 | Young coins' spreads vs the turnover model | flow_1m | POW | few perps listed inside the flow window |
| F24 | Large-print presence predicts next-hour RV | flow_1m | LOW | conditional vol claim; no decision |
| F25 | Book truncation (book_span) as a stress flag | flow_3s | LOW | data quality, not a hypothesis |
| F26 | Depth around funding settlements | flow_3s | EXH | E1 clock rules (STRANGE1: 0.5-1.5 bp) |
| F27 | Depth around 4h closes | flow_3s | DUP | H-LIQ-4 |
| F28 | Stop overshoot at 4 sigma on flow_1m | flow_1m | DUP | H-WS05-13 (median 1.7 bp, p99 40 bp) |
| Q01 | Per-coin Hawkes branching of liquidations | liquidations | DUP | H-INTX-5 |
| Q02 | Liquidation clusters revert | liquidations | DUP | H-OF3, H-OF7 |
| Q03 | Leverage-map calibration | liquidations | DUP | H-LQ2-1..5 |
| Q04 | Liquidation clusters excite jumps | liquidations | DUP | H-WS05-10/11 |
| Q05 | Liquidation share as an XS characteristic | liquidations | EXH | closed today: XSPIT (weekly XS characteristics) |
| Q06 | Liquidation-driven depth depletion | liquidations + flow_3s | VAR | arm of SCALE-3 |
| Q07 | Liquidation size tail index persistence | liquidations | POW | 7 weeks, one regime |
| Q08 | Liquidation intensity predicts next-hour RV | liquidations | LOW | conditional vol; CASCADE: tail already priced |
| P01 | Delisting hazard beyond turnover | trendx + by1h + wmn | KEEP | LIFE-1 (primary) |
| P02 | Other-venue and spot delisting notices as warnings | wmn | KEEP | LIFE-2 |
| P03 | Survivorship decomposition of broad trend + hazard filter | trendx | KEEP | LIFE-3 |
| P04 | Pre-notice hazard short | trendx + wmn | KEEP | LIFE-4 (monetisation) |
| P05 | Listing-age vol curve for young perps | trendx c4h + by1h | KEEP | LIFE-5 |
| P06 | Liquidity collapse after delisting notices | by1h + wmn | KEEP | LIFE-6 |
| P07 | IX quality score as survival risk (mediation) | trendx + ix | KEEP | LIFE-7 |
| P08 | Day-30 trajectory predicts 6-month survival | trendx + wmn | KEEP | LIFE-8 |
| P09 | Beta/correlation integration with listing age | trendx c4h | KEEP | LIFE-9 |
| P10 | New-listing funding level (hedger payer) | trendx | KEEP | LIFE-10 |
| P11 | Short new listings | trendx | DUP | COMPB LIST H-CB-LS1..4 |
| P12 | Drift after delisting notices | wmn + bars | DUP | H-WMN-4 |
| P13 | Bybit listing notice pumps the coin on Binance | wmn + bn1h | LOW | external lore; event direction claim |
| P14 | Pre-market listings have higher first-week vol | wmn | DATA | no pre-market prices |
| P15 | Delisting batches are predictable | wmn | VAR | LIFE-1 arm |
| P16 | Listing-age spread curve | flow_1m | POW | see F23 |
| P17 | Listing-age jump intensity | by1h | VAR | TAILX-2 characteristic |
| P18 | Trend premium by listing age | trendx | VAR | LIFE-3 descriptive table |
| P19 | Bybit-first vs Binance-first listings survive differently | bn1h | LAH | bn1h list is survivor-conditioned |
| P20 | Gap between last trade and delisting settlement | none | DATA | settlement prices not on disk |
| P21 | Max-leverage cuts precede delisting | instruments | DATA | history absent; forward only from the 2026-11 snapshots |
| P22 | Funding-interval shortening precedes extreme funding | instruments | DATA | history absent; forward only |
| P23 | Extreme-funding onset hazard beyond own funding | trendx + by1h | KEEP | FCAP-1 (primary) |
| P24 | FUNDR-F1 on the broad panel (new assets) | trendx | KEEP | FCAP-2 |
| P25 | Duration dependence of extreme-funding episodes | trendx | KEEP | FCAP-3 |
| P26 | Funding blow-ups explain XS short losses | trendx | VAR | descriptive table in the FCAP block |
| P27 | Unpaid premium during capped funding converges | lake mark/index | POW | 18 index symbols; majors rarely capped |
| P28 | Extreme-funding exits are followed by a vol spike | trendx | LOW | conditional vol, near-martingale |
| P29 | OI/turnover leverage predicts relative returns | trendx + bn1h | EXH | closed today: XSPIT H-XSP-1 |
| P30 | Amihud, MAX, skew characteristics | trendx | EXH | closed today: XSPIT |
| P31 | Per-coin tail heaviness persistence | bn1h + by1h | KEEP | TAILX-1 (primary) |
| P32 | Characteristics add to tail forecasts | by1h | KEEP | TAILX-2 |
| P33 | Co-exceedance with BTC and joint stop risk | bn1h + by1h | KEEP | TAILX-3 |
| P34 | Signed tail asymmetry persistence | bn1h + by1h | KEEP | TAILX-4 |
| P35 | Hawkes clustering of 1h exceedances (panel) | lake 1h | DUP | H-VB4 (contradicts) |
| P36 | Cross-sectional RV HAR with characteristics | trendx | EXH | closed today: CORR-1c, POS-2 (conditioners add nothing) |
| P37 | OI build-up predicts next-7d RV | by1h | DUP | H-LEV6, POS-2 |
| P38 | Dynamic alt betas | lake | DUP | H-RELX-9 |
| P39 | Dispersion forecast | lake | EXH | closed today: CORR-2 |
| P40 | Average alt correlation forecast | lake | EXH | closed today: CORR-1 (IS supports, HO inconclusive) |
| P41 | Bybit own taker-share continuation | by1h | DATA | by1h `bq` is null for every row |
| P42 | OI half-life / leverage cycles | by1h | LOW | no decision uses it |
| P43 | Turnover persistence (HAR on log turnover) | trendx | LOW | trivially true |
| B01 | Taker-share continuation XS | bn1h | DUP | H-LEADS1-TK1L; XSPIT panel B |
| B02 | Binance taker imbalance predicts the funding regime | bn1h | EXH | closed today: POS-3 (dropped by LEADS-1) |
| B03 | Binance OI share predicts Bybit delisting | bn1h | LAH | survivor-conditioned list |
| B04 | Binance-Bybit 1h lead-lag on low caps | bn1h + by1h | DUP | H-WS10-13 |
| B05 | Cross-venue OI divergence predicts squeezes | bn1h + by1h | LOW | CASCADE / CASC-LONG closed |
| B06 | Long-IS tail persistence on Binance | bn1h | VAR | TAILX-1 panel |
| B07 | Illiquidity premium on Binance | bn1h | EXH | closed today: XSP-2 (survivorship explains B) |
| B08 | Taker-share persistence as a risk state | bn1h | LOW | no decision |
| M01 | Roll-gap-implied carry predicts commodity returns | cotx/raw | LOW | below the cut: data quality (yfinance roll dates), academic cap; see section 9 |
| M02 | Basis momentum | none | DATA | no second-nearby contracts |
| M03 | COT crowding predicts vol | cotx | EXH | closed today: COTRISK |
| M04 | Trend stretch predicts left skew | futures | EXH | closed today: LEADS1-TS1 |
| M05 | NFCI predicts futures vol | fred | EXH | closed today: XMAC-2 (0.4 % QLIKE) |
| M06 | Inflation regime predicts stock-bond correlation | fred + futures | EXH | closed today: CORR-4 contradicts |
| M07 | Per-market tail persistence in futures | futures | KEEP | TAILX-5 |
| M08 | Event-day vol multiples in futures | events + futures | DUP | H-WS04-4, H-GEO3, H-WMN-12 |
| M09 | ALFRED revision size predicts rates vol | fred | LOW | no decision uses it |
| M10 | Real-time macro state gates the trend premium | fred | EXH | E8 trend overlays |
| M11 | VIX term structure predicts futures vol | ext | LOW | textbook; no use |
| M12 | SKEW index predicts ES tails | ext | LOW | external lore |
| M13 | VVIX predicts BTC vol | ext | EXH | closed today: XMACRO family |
| M14 | Dollar index predicts crypto vol | fred | EXH | closed today: XMACRO pattern |
| M15 | Futures sleeve capacity | futures | DATA | yfinance volume unreliable |
| M16 | FOMC-week tails | events | DUP | H-FOMCW-1 (forward) |
| M17 | Metals trend payer | futures + cot | DUP | METALS |
| M18 | Hedger pressure premium | cot | DUP | COTX |
| M19 | HY OAS predicts crypto vol | fred | POW | from 2023-11 only |
| M20 | Yield-curve slope gates V11 | fred | EXH | E8 |
| G01 | GDELT attention predicts BTC vol | news | DUP | H-NEWS1 |
| G02 | GRI predicts commodity vol | sent | EXH | closed today: XMAC-7 |
| G03 | Issuer sentiment for stock perps | sent | POW | 20 tickers |
| G04 | LLM sentiment used historically | sent_llm | LAH | forward-only scores |
| G05 | Fundamental quality predicts stock idiosyncratic vol | fundx | LOW | no tradeable use; FUNDX 0/14 |
| G06 | Fundamentals predict stock returns | fundx | EXH | FUNDX 0/14 |
| G07 | Per-token attention predicts delisting | news/alt | DATA | per-token coverage thin |
| G08 | Fear & Greed predicts the funding regime | alt_series | EXH | closed today: POSFAC |
| G09 | Stablecoin supply gates the book | defillama | DUP | COMPB STBL (and revisable) |
| G10 | On-chain counts predict vol | onchain | LAH | revisable |
| E01 | Macro release vol multiples in crypto | events | DUP | H-GEO3, H-WS04-4, H-WMN-12 |
| E02 | Halving effects | events | LOW | n = 2 |
| E03 | ETF rulings | events | POW | a handful of events |
| E04 | Option costs spike around releases | events + ticks | VAR | OPTMS-1 arm |
| E05 | Release-minute stop slippage | events + flow | DUP | H-WS05-9, H-WS05-13 |
| E06 | CPI surprise direction | events | DUP | H-EV1, H-MAC8 |
| X01 | USDC/USDT basis | xvenue | POW | 3.5 months |
| X02 | TradFi perp weekend gaps | bars | DUP | H-EQ-2 |
| X03 | Leverage cuts in the instrument snapshots, forward | instruments | VAR | forward companion of LIFE-1 (needs months) |
| X04 | Recorder quotes vs traded option costs, forward | deribit_rec | KEEP | OPTMS-6 |
| X05 | Participant types | participants | DUP | H-PART-* |
| X06 | Tardis quote mid vs Deribit mark | tardis_deribit | VAR | validation step of OPTMS-1 |
