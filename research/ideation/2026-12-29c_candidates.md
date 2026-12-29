# IDEATION-3 2026-12-29c: today's leads on new data, and mechanical, event-rich targets

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches the chosen programmes (docs/RESEARCH_PROTOCOL.md: register first, then test).

**Provenance.**
- Inputs read: CLAUDE.md; docs/RESEARCH_PROTOCOL.md; research/reports/meta_2026-12-26.md and meta2_2026-12-27.md (charter, prior table, exhausted list, rule 2); research/ideation/2026-12-29_candidates.md and 2026-12-29b_candidates.md (rounds 1 and 2, inventories, screens); today's reports surf_, corr_, cotrisk_, posfac_, xmacro_, xspit_, leads1_, untested_triage_, untested1_, untested2_, liqpit_, fwdreg_, life_ and optms_2026-12-29; research/PIPELINE.md ("Done recently"); research/ledger/trials.yaml (family regexes) and forward_reads.yaml; research/hypotheses.yaml (all 2,139 ids exported and searched by keyword for every idea, including the SCALE and TAILX registrations of today); research/hypotheses_results.jsonl (latest verdicts of the closest ids). SCALE, TAILX and FCAP had no report when this file was written; their registrations were read.
- Data inventory: partition listings, parquet metadata, and one light coverage query under the governor (`--slots light --mb 900 --threads 1`, name `ideation3`). It ran three times: the first stopped on a DuckDB type error before reading any rows, the second printed truncated output, the third printed the instrument and funding counts compactly. It computed counts, date ranges and schemas only.
- **Seen before writing (disclosed, META2 rule 8):** (a) the live NN log's own alarm strings, which report 24h 90 % band coverage of 0.994-1.000 over the last 72-168 h; (b) research/live/BIASES.md, whose focus table shows blocked-candidate outcomes (for example R-PX-9: 636 blocked, +0.02 R, hit 0.48; R-PX-2: 41, -0.16 R); (c) round 1's realised yield. Each candidate built on these is forward-only. No return, forecast-error or outcome statistic was computed for any candidate.
- Files: this report and `research/ideation/2026-12-29c_candidates_top25.csv` (one row per top-25 candidate, the same columns as round 2).

## 0. Summary

- **Raw ideas screened: 128.** 25 survive and are fully specified in section 6. Five more are descriptive or tool items (section 7). One lead is dropped as a hypothesis because it is already the rule in force.

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 25) | 25 |
| DUP | registered id, a running programme, a forward read, or a round 1-2 candidate | 34 |
| EXH | META2 exhausted or low-yield direction, or closed by a programme today | 18 |
| LOW | passes the screens, but no decision would use the answer | 23 |
| DATA | needs data not on disk (section 10 has sizes) | 11 |
| VAR | folded into a kept candidate as an arm or a table | 5 |
| D | descriptive or tool step, not a hypothesis (section 7) | 5 |
| POW | underpowered on the data we have | 4 |
| LAH | look-ahead or revisable source | 2 |
| DROP | lead dropped as a hypothesis (already the rule) | 1 |

- **Six programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries; round 1's uncapped rule shown too). The two top scores tie; LEADS-2 is first on the uncapped rule.

| # | programme | what | primary | prior | candidates | prior sum | programme EIV (capped) | (rule) | expected strict survivors |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **LEADS-2** | Today's leads as new-data designs | L2-R9: After v0 cell R9 (liquidation) states, unambiguous first-passage exits are down-first in more than half of cases when exits are pooled with crash-day clusters (continuation, the opposite of the H-NNX-19 rebound story) | 0.049 | 6 | 0.64 | **0.48** | 0.52 | 0.47 |
| 2 | **DESKCAL** | Forward calibration audits of the desk's own rules and forecasts | DCAL-1: FORWARD: the desk's avoid rules add value: candidates they block earn less (counterfactual net R) than the candidates taken in the same sessions | 0.045 | 4 | 0.40 | **0.48** | 0.48 | 0.34 |
| 3 | **FIX** | Bybit funding-interval switches (the cap rule) | FIX-1: After Bybit shortens a perp's funding interval (the cap rule), the funding the paying side really pays over the next 24 h is at least twice the fixed-interval estimate the desk uses (last print x default settlements per day) | 0.087 | 4 | 0.24 | **0.44** | 0.44 | 0.08 |
| 4 | **PROC** | Process hypotheses about the research programme | PROC-2: Priors are still optimistic after META2: among effect ids registered from 2026-12-29 12:00 UTC onward, strict survivors number at most half the sum of their registered priors | 0.100 | 4 | 0.40 | **0.39** | 0.39 | 0.43 |
| 5 | **MICRO** | Execution timing and microstructure mechanics on flow_3s | MIN-1: Execution cost has a minute-of-hour shape: the quoted spread in the first two minutes after each hour (and after each 4h/8h funding boundary) exceeds the within-hour median minute by at least 10 % | 0.087 | 4 | 0.33 | **0.33** | 0.33 | 0.07 |
| 6 | **SURV** | Survivorship cost, measured directly | SURV-1: The survivorship cost of a broad perp backtest is a price move: from a Bybit delisting notice to the last tradable bar, the vol-standardised log return is negative on average | 0.049 | 3 | 0.18 | **0.26** | 0.26 | 0.06 |

- **LEADS-2 decisions (section 4).** Register five designs: R9 continuation (forward on the FPT universe plus a futures-panel arm with independent crash days), the OFI crossover (on books that produced neither lead), per-coin markout heterogeneity (TRUMP folded in), age priors on Binance young perps against a shrink-only baseline, and the cross-venue delisting notices (a forward read that needs the notice-feed refresh, plus an on-disk spot-delisting arm). The TCAL gap is a tool recalibration, not a hypothesis. H-F5's lesson is already the execution rule, so it gets no new id.
- **Recommended first three** (section 8): **FIX** (the best fresh historical test: a rule-driven state on hundreds of alts with a live decision attached), **DESKCAL with PROC** as one registration-only forward block (time-critical, almost no RAM, every day of delay loses forward sample), and the **light half of LEADS-2** (L2-R9, L2-AGE, L2-XVS, and the L2-XVD registration). The flow_3s items (L2-MKH, L2-OFIX, MICRO) run as one heavy pass after SCALE releases flow_3s.
- **Expected yield, honestly.** The 25 priors sum to 2.19 (mean 0.088). META2's reliability table (priors under 0.05 hit about 2 %, 0.05-0.10 about 2 %, 0.10-0.20 about 11 %) gives **about 1.4 strict survivors; read it as 0-2**. Today's programmes came in below their expected counts, and four of the priors (PROC) have no calibrated cell, so the true number is probably lower. Nearly all likely survivors are measurements or recalibrations. The one monetisation claim (FIX-4) has about a 2-4 % chance. Ten of the 25 are forward reads whose verdicts arrive between February and August 2027; the historical tests that can report this week (FIX, the light LEADS-2 ids, SURV, MICRO) carry about 0.5 expected strict survivors between them.
- **What is different from rounds 1-2.** Round 1 aimed at conditioners, round 2 at the least-mined data and rule-driven targets. Today's results sharpen round 2's direction: mechanical microstructure measurements (H-AS1, H-RV4) were the only clean supports, and in-sample-only passes did not confirm. So this round (a) audits the desk's own live objects forward, where events accrue daily and the decision is immediate; (b) aims at an exchange rule with a named payer (the funding-interval switch); (c) measures costs whose answer changes the desk or the server plan (minute-of-hour cost, tick changes, the exit move behind survivorship); and (d) asks process questions the programme keeps paying for (post hoc forward reads, prior calibration, power at registration).

## 1. Lessons from today, and the design rule each one sets

| lesson (evidence) | design rule for this round |
|---|---|
| **'X improves the forecast of Y beyond Y's own history' lost almost every time** (CORR-1c, POS-1, XMAC-3/6/7, SURF-1/2, LIQ-3, LIQ-3a, H-F2, H-LIFE-1 IS). | Only two candidates keep that shape (DCAL-3: state-conditional bias; L2-AGE: age beyond shrinkage). Both carry shaded analyst priors (0.30-0.35) and a baseline that must be beaten explicitly (L2-AGE adds the shrink-only baseline LIFE-9 lacked). |
| **The clean supports were mechanical microstructure measurements** (H-AS1 markouts, H-RV4 basis reversion), real but untradable. | Measurements are kept only where the answer changes a live number: the funding cost estimate (FIX-1), order timing (MIN-1), per-coin taker policy (L2-MKH), the cost model's tick term (TICK-1), the survivorship correction (SURV-1). |
| **In-sample-only passes were common; short holdouts almost never confirmed** (LIFE-5/9, LIFE-2A, FPT-8, FPT-10, CORR-1, XMAC-1, AN2). | Prefer forward reads with fixed sizes and frozen code (FWDREG's pattern): DESKCAL, PROC, L2-R9 Arm F, L2-XVD. Every historical claim states its HO MDE, and PROC-4 scores whether such statements predict verdicts. |
| **Rule-driven or mechanical targets with many events per day carry more power** (H-AS1: 1.1 M events; H-RV4: 5,142). | Event-rich targets first: daily desk candidates and forecasts, 3 s candles, funding settlements on hundreds of perps, tick changes about once a day. |
| **Leads must move to new data** (META2 rule 2; FWDREG). | Crash-state claims need new time or a new asset class, because crypto crash days are common shocks; microstructure claims can use other books on the same days. |

## 2. Data inventory delta (verified on disk, 2026-12-29)

Only changes against rounds 1 and 2 are listed.

| dataset | location | verified today | consequence |
|---|---|---|---|
| Instrument snapshots | `data/lake/instruments` | 50 snapshots, 2026-11-07 15:59 .. 2026-12-29 00:05 UTC; 1,028 linear symbols (572 crypto). Between consecutive snapshots: **69 funding-interval changes, 52 tick-size changes, 19 max-leverage changes**, 0 qty-step and 0 status changes. Last snapshot intervals: 480 min 504 symbols, 240 min 394, 60 min 5, 0 (no funding) 40. | Event sources for FIX (forward), TICK-1 and NEWL-1. Status changes are not recorded, so delistings still come from the notices. |
| Lake funding | `data/lake/funding/venue=bybit` | 92 perps, 173,052 prints, 2020-03-26 .. 2026-12-29. 91 perps have used a sub-8 h interval at some point (26,970 prints). Only 10 spacing switches in all, 6 among the 1/4/8 h grids (2 in 2025, 4 in 2026, none before 2025). | The interval-switch rule is recent and rarely touches liquid perps. FIX needs the broad panel. |
| Broad funding history | `data/research/altwk/raw/funding/` | 778 files (one per perp, incl. closed), columns ts and rate, 14 MB, last ts about 2026-12-18. | FIX's IS and HO source. The settlement spacing gives the PIT interval for every perp. A refresh is a free download (gap 2). |
| Mark / index bars | lake `bars/venue=bybit` | mark 1h: 92 symbols from 2026-10-01; index 1h: 18 symbols from 2020-03-25. No mark or index in flow_3s or flow_1m. | High-frequency mark-vs-last work (stop triggers) needs mark 1m klines (gap 5). |
| Liquidations | lake | 632,205 prints, 239 symbols, 2026-11-08 .. 2026-12-29. | MIN-2 has thousands of liquidation-bearing extreme candles. |
| Live and paper order journal | `data/journal_mainnet` | 11 days; 26,183 orders, 2,487 fills, 56 manual actions, 31 sessions; mostly the November market-making sessions. | Too few directional live fills for a new execution claim; H-LT2 owns live entries. |
| Desk forecast logs | `data/journal/live_nn_v2`, `data/journal/sigma_shadow`, `data/research/vol_ml_forward`, `data/research/risk_shadow`, `data/research/biases`, `data/research/acfr/forward`, `data/research/fpt/forward` | live NN v2: 47 files, 3,019 records from 2026-11-13; sigma shadow: 34 files, 18,491 lines from 2026-11-27; vol ML: 47 days, 22,954 lines; risk shadow: 9 days, 714 lines; biases history 536 passes, hourly passes 31, vetoes.parquet; ACFR forecasts 2,980; FPT forward 23 prediction files; live_claude 275 lines, last 2026-12-04 (stalled). | DESKCAL's forward feeds exist and are live, except the Claude forecast log (H-LIVE1/2 stalled). |
| Deribit ticks | `data/research/deribit_ticks` | Schema: ts, trade_id, instrument, exp_ms, K, cp, price, mark, iv, index, side, amount, block, combo, liq, tick_direction. | Unchanged from round 2; OPTMS used them. |
| flow_3s / flow_1m | lake | flow_3s: 52 linear and 52 spot day partitions; flow_1m: 50 linear partitions. | As round 2. |
| ls_ratio | lake | 4h: 23 symbols from 2021-08-08; 1h: 1 symbol from 2026-10-01. | Unchanged. |

## 3. Method

Unchanged from rounds 1 and 2 except where stated.
- **Generation.** Ideas came from four lists: (i) today's leads; (ii) exchange rules that create events (funding formula and intervals, tick and lot sizes, mark price, liquidation engine, insurance fund, delivery and expiry, index composition, listing and delisting); (iii) execution and cost questions the desk or the server plan must answer; (iv) the desk's own forecasts and rules, and the programme's own process.
- **Screens, in order:** novelty against the 2,139 registered ids, the running blocks (SCALE, TAILX, FCAP), the forward-read ledger and rounds 1-2; META2's exhausted list and today's closures; data sufficiency and power; look-ahead; then prior and EIV.
- **Prior rule (META2 D-META2-12 rule 10):** prior = min(analyst prior / 3, cell rate). Cells: vol forecast 0.199; persistent 0.156; cost measure 0.087; mixed persistence 0.073; standalone monetisation 0.071 (x 0.5 inside a low-yield or exhausted direction); near-martingale and direction 0.049; overlay 0.045. **New:** process claims have no cell; they are capped at 0.10 and flagged as uncalibrated.
- **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-2. Programme EIV = primary + half the EIV of the best four secondaries (round 1's uncapped rule shown alongside).
- **Statistics:** house rules (log returns, vol-standardised; QLIKE, interval score, Brier and log loss; one-sided DM with NW lags at least the horizon; cluster-robust SEs by day, session, batch or episode-day; walk-forward fits; split at 2026-07-01; Holm within the block; DSR or Sidak at `ledger.n_trials(family)` as the harsh reading). MDEs use the round-1 convention (one-sided 5 %, power 80 %, 2.49 / sqrt(N_eff)) and sample spans, not data variances.

## 4. LEADS-2: today's leads as new-data designs

| lead (source) | decision | design, on data that did not produce it |
|---|---|---|
| **R9 exits continue down**, about 60 % down-first pooled in both segments (UNTESTED-2, H-FPT-8) | **Register: L2-R9** | Exit-weighted down-first share with crash days as clusters. Arm F: the same 23-perp FPT universe, forward from 2027-01-01, first 60 R9 days. Arm T: the 46-market futures panel with v0 cells rebuilt on daily bars, IS 2000-2026H1, HO 2026H2. Not other crypto perps on the same dates: crash days are common shocks, so they would replicate, not test. |
| **OFI sign flips with horizon**: continuation at 3 s (H-AS1), weak reversal at 5 min (H-F1) | **Register: L2-OFIX** (low payoff, said plainly) | Event-time markout curve from 3 s to 60 min after extreme OFI candles, on the ~218 non-Tier-A perps and the 20 spot books, on the existing days (Part A/B). FWDREG-OFI5 already reads the 5-min reversal forward on flow_1m; this id does not touch its data or repeat its statistic. |
| **TRUMPUSDT** is the only Tier-A perp with strongly negative markouts | **Drop as a standalone; fold into L2-MKH** | A forward read on one coin cannot change a policy. The general question can: is per-coin adverse selection a stable trait, and does an ex-ante book trait (book updates per trade) predict it? Tested on the non-Tier-A perps; TRUMP excluded. |
| **Age-conditioned vol and beta priors** pass in-sample only (H-LIFE-5, H-LIFE-9) | **Register: L2-AGE** | Binance young perps listed 2021-02..2024-11, before LIFE's Bybit window. Adds the shrink-only baseline LIFE-9 lacked, so age must beat plain shrinkage. Forward on Bybit listings needs the by1h extension (gap 4). |
| **OKX/KuCoin delisting notices** raise Bybit delisting odds x5.2 (H-LIFE-2A, in-sample only) | **Register: L2-XVD (forward) and L2-XVS (on disk)** | L2-XVD: notices after 2026-11-27 with the frozen design, read with H-LIFE-1L on or after 2027-08-02; needs the notice-feed refresh (gap 1). L2-XVS: the same notices against a new target, Bybit spot delisting (221 notices), IS and HO on disk. |
| **TCAL overstates 2024-26 option spreads 1.6-2.2x** (OPTMS side finding) | **Recalibration, not a hypothesis: D-TCAL-2** | It is a deterministic tool that is wrong by a measured factor. Refit its half-spread model on real quotes (Tardis first-of-month samples; the deribit_rec top of book from 2026-12-25), bump the tool version, and validate forward as a descriptive check (median absolute log error of model vs real half-spread at most 0.2 on recorder days after the fit). No prior and no family trial. It changes svix_fwd's cost input only; E3 stays closed because OPTMS-2 failed even at the optimistic ratio. Under principle 8 the new tool version starts a new track record, so apply it to new reads only. |
| **Posting at the touch immediately beat waiting for a supportive book** (H-F5) | **No new id (decision logged)** | This is already the rule in force: EXEC-V1C recommends pegged entries at once with a taker chase after about 15 minutes, never waiting for the book. Live confirmation of pegged entries is H-LT2 (at least 50 live entries). A corrected-metric re-test would change no decision. The desk should log a diary decision saying so. |

## 5. Screening results

- **DUP (34).** Most desk-forecast audits are already registered (H-SIGMA-1/2/3, H-NN10, H-RVX-F, H-ACFR-F4, H-FPT-21, H-LIVE1/2, H-STOP1, H-AI1/2), as are the funding nowcast (H-POS-5), liquidation follow-through (H-OF3/OF7, LQ2), today's leads with forward reads (FWDREG) and round 2's forward ideas (max-leverage cuts, roll-gap carry).
- **EXH (18).** META2's list (clock rules, option monetisation and flow signals, carry vs cash) and today's closures (H-F2, H-LIQ-4, LIFE-10, LIFE-4's gate, the 'X beyond HAR' conditioners).
- **LOW (23).** Answers no decision would use: clamp-band funding, microprice leans, regime-transition calibration, ops checks, deterministic unit tests.
- **DATA (11).** Mark-price triggers, the insurance fund and ADL, index constituents, premium-index history, option OI, dated futures, pre-market bars, ETF flows. Section 10 sizes the free ones.
- **VAR (5), POW (4), LAH (2).** Arms inside kept candidates; Deribit and CME expiry windows with 7 Fridays of flow data; revisable or forward-only sources.

## 6. The programmes and their candidates (top 25, ranked by EIV inside each programme)

Global ranks are in Appendix A. Each block lists its primary first.

### 6.1 LEADS-2: Today's leads as new-data designs

Candidates: 6; summed EIV 0.90; prior sum 0.64; programme EIV 0.48 capped (0.52 by the round-1 rule); primary **L2-R9**.

Each lead from today is tested only on data that did not produce it (META2 rule 2). One point decides most designs here: crypto crash days are common shocks. Other perps on the same days are therefore not new data for a claim about crash states (L2-R9). New time (forward) or a new asset class with its own crash days is. For microstructure claims, where events are coin-specific and number in the millions, other books on the same days are new data (L2-OFIX, L2-MKH). Section 4 gives each lead's decision.

#### L2-R9 (PRIMARY; rank 12; raw L01): After v0 cell R9 (liquidation) states, unambiguous first-passage exits are down-first in more than half of cases when exits are pooled with crash-day clusters (continuation, the opposite of the H-NNX-19 rebound story)

- **H0 / H1:** Exit-weighted down-first share <= 0.5 / Share > 0.5, with UTC days as clusters (one crash day = one cluster).
- **Target:** Down-first (1) vs up-first (0) among unambiguous exits of the symmetric pairs k in {1, 1.5, 2} sigma, h in {4, 24} h (H-FPT-8 definitions).
- **Conditioner / event:** Origin's last bar in v0 cell R9.
- **Horizon / universe:** 4 h and 24 h / Arm F (primary): the FPT universe L (23 Bybit perps), forward. Arm T: the 46-market futures panel with v0 cells rebuilt on daily bars (a new asset class with independent crash days).
- **Data path:** fpt hourly labels pipeline (fpt.labels / targets) on lake 1h bars; data/research/cotx/raw + trendsr/raw futures daily OHLC.
- **Test and inference:** Cluster-robust test of the pooled share (day clusters), one-sided; Holm over the two arms.
- **Segments or internal split:** Arm F: forward, the first 60 days with >= 1 R9 exit from 2027-01-01 (no IS; H-FPT-8's own segments produced the lead). Arm T: IS 2000-09..2026-06-30, HO 2026-07-01..2026-12-22.
- **Family (ledger):** label LEADS2 -> add to FORECAST (fpt_dir would also match FORECAST).
- **Cost break-even:** n/a (measurement; the decision is H-TR-26 and the desk's long-avoid rules in R9).
- **Prior (META2 rule):** analyst 0.30 / 3 = 0.100, cap 'near-martingale / direction' 0.049 -> **0.049**. V 3, F 0.7, L 2 -> EIV **0.143**.
- **MDE (one-sided 5 %, power 80 %):** Arm F: 60 cluster-days, d >= 0.32 sd of the daily (down-up)/exits; Arm T: ~200-400 R9 days, d >= 0.12-0.18 sd.
- **Look-ahead risks:** Arm T's daily v0 cells use trailing quantiles only (180-day windows); yfinance roll gaps are excluded by the COTRISK gap rule; Arm F re-runs the H-FPT-8 reproduction (pooled share 0.402) before reading.
- **Novelty (closest ids):** H-FPT-8 (per-day share > 0.5 IS supports; the pooled share 0.402 IS / 0.408 HO produced the lead), H-TR-26 (forward R9 block on spec A), H-NNX-19, CASC-LONG (closed), H-S1/S2.
- **What a null teaches:** R9 is not a continuation state once crash days are weighted as single events; long-avoid rules in R9 have no support beyond the per-day result.

#### L2-MKH (secondary; rank 4; raw M04): Per-coin adverse selection is a stable coin trait: the 30 s markout after extreme OFI candles is persistent from Part A to Part B across non-Tier-A perps, and an ex-ante book trait (book updates per trade) predicts its sign

- **H0 / H1:** Spearman(per-coin mean 30 s markout, Part A vs Part B) < 0.5, or the book-trait slope is >= 0 / Spearman >= 0.5 (lower 90 % bound > 0.3) and a negative slope of markout on log(book updates per trade) (quote-heavy books are maker-dominated, like TRUMPUSDT).
- **Target:** Per-coin mean signed 30 s mid markout (bp) after |OFI z| >= 2 candles.
- **Conditioner / event:** Part A per-coin markout; Part A book traits (book updates per trade, spread in ticks, median trade / depth_25).
- **Horizon / universe:** 30 s (60 s descriptive) / Non-Tier-A linear perps with >= 200 events in each part.
- **Data path:** data/lake/flow_3s linear.
- **Test and inference:** Spearman with a coin bootstrap; cross-sectional OLS of Part B markout on Part A traits with HC3 SEs; Holm over the two parts of the claim.
- **Segments or internal split:** clean_holdout only (flow data start 2026-11-07): internal split Part A 2026-11-07..12-02, Part B 2026-12-03..12-29; supports only if both parts pass (the LIQPIT / UNTESTED-2 block rule).
- **Family (ledger):** label adverse_selection -> MM.
- **Cost break-even:** n/a (measurement; feeds per-coin taker policy).
- **Prior (META2 rule):** analyst 0.40 / 3 = 0.133, cap 'persistent' 0.156 -> **0.133**. V 2, F 0.7, L 1 -> EIV **0.206**.
- **MDE (one-sided 5 %, power 80 %):** ~150-200 coins: the Spearman lower-bound check has power ~0.9 at a true 0.6; slope t ~2.5 at R2 ~0.04.
- **Look-ahead risks:** Traits from Part A only; Part B outcomes only; collector coverage weighting fixed before reading.
- **Novelty (closest ids):** H-AS1 (pooled markouts; TRUMP negative, t -5), H-PART2 (taker types differ), H-SCALE-4 (spread residual persistence), H-MS7. TRUMPUSDT itself is excluded (it produced the lead).
- **What a null teaches:** Coin-level markout differences are noise; one pooled adverse-selection haircut is right for every coin.

#### L2-AGE (secondary; rank 5; raw L04): On Binance young perps (a venue and period LIFE never used), a listing-age prior beats both the coin's own estimate and generic age-free shrinkage for next-7d RV and next-30d BTC beta

- **H0 / H1:** Mean QLIKE (RV) and MSE (beta) of the age-conditioned blend >= those of the age-free shrinkage baseline / Lower loss than the age-free shrinkage baseline (and than own estimates), Holm over the two targets.
- **Target:** Next-7d realised variance (1h log returns); next-30d OLS beta of 4h log returns on BTC.
- **Conditioner / event:** Pooled age curves (ln age, ln turnover, ln BTC RV) fitted walk-forward on earlier listings only; baseline = own estimate shrunk to the cross-sectional mean with a weight fitted without age.
- **Horizon / universe:** 7d (RV), 30d (beta), weekly origins / Binance USD-M perps in bn1h in their first 90 (RV) / 180 (beta) days.
- **Data path:** data/research/casclong/bn1h (180 perps, 2021-01..; taker split complete).
- **Test and inference:** DM one-sided on date-averaged losses, NW lag 2 (RV) / 5 (beta).
- **Segments or internal split:** IS = listings with first bar 2021-02-01..2024-11-30 (before LIFE's by1h window, so no overlap with the data that produced the lead); HO = listings with first bar >= 2026-07-01 (few; likely underpowered); forward on Bybit listings once by1h is extended (data gap 4).
- **Family (ledger):** label LIFE -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (META2 rule):** analyst 0.35 / 3 = 0.117, cap 'vol forecast' 0.199 -> **0.117**. V 2, F 0.75, L 1 -> EIV **0.196**.
- **MDE (one-sided 5 %, power 80 %):** ~120-150 young perps, ~150-190 weeks with >= 3 young coins: d >= 0.18-0.20 sd IS.
- **Look-ahead risks:** bn1h is a survivor-conditioned list (only 15 of 180 stop): disclosed; the prior is fitted and tested on the same kind of coins; listing date = first bar.
- **Novelty (closest ids):** H-LIFE-5 (IS supports, HO p 0.30) and H-LIFE-9 (IS supports, HO Holm 0.095) on Bybit 2024-12+; LIFE-9's report notes no shrink-only baseline, which this id adds.
- **What a null teaches:** Age adds nothing beyond plain shrinkage: young-coin densities need shrinkage, not an age curve.

#### L2-XVD (secondary; rank 11; raw L05a): FORWARD: an OKX or KuCoin delisting notice in the past 90 days still multiplies Bybit's 8-week perp delisting odds by at least 2 on notices published after 2026-11-27 (frozen H-LIFE-2A design)

- **H0 / H1:** Log hazard ratio <= ln 2 in the frozen turnover-only logit plus the indicator / HR > 2, one-sided.
- **Target:** Bybit delist_perp notice within 56 days (LIFE definition).
- **Conditioner / event:** x_delist notice for the same base asset in (t-90d, t].
- **Horizon / universe:** 8 weeks, Monday origins / LIFE universe, origins 2026-11-30..2027-05-31.
- **Data path:** refreshed WMN announcement feed (data gap 1); by1h/trendx refresh as for H-LIFE-1L.
- **Test and inference:** Wald on the indicator re-estimated on forward origins only (baseline coefficients frozen), 8-origin block clusters; read with H-LIFE-1L on or after 2027-08-02.
- **Segments or internal split:** Forward only; inconclusive if fewer than 12 exposed-and-noticed perps.
- **Family (ledger):** LIFE -> FORECAST.
- **Cost break-even:** n/a (universe filter decision).
- **Prior (META2 rule):** analyst 0.40 / 3 = 0.133, cap 'persistent' 0.156 -> **0.133**. V 2, F 0.5, L 1 -> EIV **0.153**.
- **MDE (one-sided 5 %, power 80 %):** Base rate ~2-3 %, exposed rate ~18 % IS: HR >= ~2.5-3 detectable with ~12 noticed exposed perps.
- **Look-ahead risks:** Notice known_ts in ms; base-asset mapping frozen from LIFE; scrape fetch date >= known_ts.
- **Novelty (closest ids):** H-LIFE-2A (HR 5.18 IS, Holm 0.009; HO 6 events, inconclusive), H-LIFE-1L (same refresh and read date).
- **What a null teaches:** Cross-venue notices were an in-sample coincidence; no early-warning universe filter.

#### L2-XVS (secondary; rank 20; raw L05b): An OKX or KuCoin delisting notice raises the 8-week hazard of a Bybit SPOT delisting notice for the same asset (a new target on the same notices)

- **H0 / H1:** Log HR <= 0 in a turnover-only logit plus the indicator / HR > 2, one-sided.
- **Target:** Bybit delist_spot notice within 56 days.
- **Conditioner / event:** x_delist in (t-90d, t].
- **Horizon / universe:** 8 weeks, Monday origins / Assets with a Bybit spot listing alive at t (spot listings from WMN; turnover from the perp panel where the asset has a perp, else excluded).
- **Data path:** data/research/wmn/events.parquet (delist_spot 221, x_delist 158); trendx / by1h turnover.
- **Test and inference:** Pooled logit, 8-origin block clusters, one-sided Wald.
- **Segments or internal split:** IS 2023-03..2026-06-30; HO 2026-07-01..2026-11-27; std verdict rule.
- **Family (ledger):** LIFE -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (META2 rule):** analyst 0.35 / 3 = 0.117, cap 'persistent' 0.156 -> **0.117**. V 1, F 0.8, L 1 -> EIV **0.114**.
- **MDE (one-sided 5 %, power 80 %):** IS HR >= ~2.5-3; HO underpowered.
- **Look-ahead risks:** Same-day joint notices excluded; spot alive status from listing/delisting notices, not from later bars.
- **Novelty (closest ids):** H-LIFE-2A/2B used perp delisting as the target. Spot delisting as the target is new (META2 rule 2: new definition).
- **What a null teaches:** The cross-venue link is specific to perps, or absent.

#### L2-OFIX (secondary; rank 23; raw L02): After an extreme 3 s OFI candle, the cumulative signed mid markout peaks within 15 minutes and partly reverses by 60 minutes, on perps and spot books that produced neither lead

- **H0 / H1:** Mean signed mid return over (5 min, 60 min] after |OFI z| >= 2 candles >= 0 / Mean < 0 (reversal beyond 5 min), and the markout curve's argmax lies below 15 min (descriptive).
- **Target:** Signed ln(mid(t+h)/mid(t)) in bp at h = 3 s .. 60 min (curve); test on the (5, 60] min increment.
- **Conditioner / event:** 3 s candles with |OFI z| >= 2 vs trailing 1h (H-AS1 definition).
- **Horizon / universe:** 3 s to 60 min / Linear perps outside the 20 Tier-A perps of H-AS1 / H-F1 (~218), plus the 20 spot books.
- **Data path:** data/lake/flow_3s (linear and spot), via the OF-CHUNK day-partition reader with the LAKE-TIEBREAK order.
- **Test and inference:** Hourly-clustered mean per part, one-sided; per-symbol medians reported.
- **Segments or internal split:** clean_holdout only (flow data start 2026-11-07): internal split Part A 2026-11-07..12-02, Part B 2026-12-03..12-29; supports only if both parts pass (the LIQPIT / UNTESTED-2 block rule).
- **Family (ledger):** label flow -> FORECAST.
- **Cost break-even:** n/a (measurement).
- **Prior (META2 rule):** analyst 0.35 / 3 = 0.117, cap 'cost / execution, measure' 0.087 -> **0.087**. V 1, F 0.75, L 1 -> EIV **0.085**.
- **MDE (one-sided 5 %, power 80 %):** Millions of events; ~1,000 hourly clusters per part: d >= ~0.08 sd of hourly means (power is not the issue; economic size is).
- **Look-ahead risks:** z uses the trailing hour only; the LAKE-DUP window uses the asof-v2 tie-break; stale .tmp files skipped.
- **Novelty (closest ids):** H-AS1 (continuation to 300 s on Tier-A; supports), H-F1 (1m OFI EMA -> next 5 min negative; inconclusive), H-FWDREG-OFI5 (forward read of the 5-min reversal on flow_1m from 12-30, 181 perps). This id uses event-time markouts on existing days and other books, so it does not touch FWDREG's data.
- **What a null teaches:** OFI impact is permanent at these horizons on all books; the 5-min reversal on 1-minute bars is a sampling artefact of the EMA design.

### 6.2 DESKCAL: Forward calibration audits of the desk's own rules and forecasts

Candidates: 4; summed EIV 0.78; prior sum 0.40; programme EIV 0.48 capped (0.48 by the round-1 rule); primary **DCAL-1**.

These audit objects the desk uses every cycle. All four are forward-only: the registration must land before 2027-01-01 so that no outcome used in a verdict exists at registration. Two of them follow from things already seen and disclosed (the NN coverage alarms; the BIASES.md blocked-outcome columns). That is exactly why they are forward reads with fixed sizes, not tests on the existing logs. The block costs almost no RAM now; the reads cost minutes later.

#### DCAL-1 (PRIMARY; rank 8; raw C01): FORWARD: the desk's avoid rules add value: candidates they block earn less (counterfactual net R) than the candidates taken in the same sessions

- **H0 / H1:** Mean over blocked candidates of net R minus the same-session mean net R of taken candidates >= 0 / Mean difference < 0 (blocking helps); per-rule arms Holm for rules with >= 30 blocked candidates.
- **Target:** Counterfactual net R of each candidate under the biases scorer's own outcome function (entry at decision, house stop and target, costs and funding), applied identically to blocked and taken candidates.
- **Conditioner / event:** Block flag from the veto ledger (data/research/biases/vetoes.parquet) at decision time; rule id attached.
- **Horizon / universe:** Each candidate's own holding rule (the scorer's) / All desk candidates (shadow and paper sessions) from 2027-01-01 00:00 UTC.
- **Data path:** data/research/biases/vetoes.parquet, shadow/ sessions, history.jsonl (rule posteriors), lake bars/funding for scoring.
- **Test and inference:** Session-clustered mean difference, one-sided t (NW over sessions); read once at the first 400 blocked candidates (or a 2027-06-30 backstop with >= 150).
- **Segments or internal split:** Forward only (registration before any forward candidate exists); no IS. Descriptive halves for stability.
- **Family (ledger):** label DESK-BLK -> TREND_OVERLAY (extend 'DESK-FG' to 'DESK-(FG|BLK)'); Holm within the block.
- **Cost break-even:** n/a (rule audit; 'contradicts', or a point estimate >= 0, retires the rule).
- **Prior (META2 rule):** analyst 0.30 / 3 = 0.100, cap 'overlay (<= 0.05)' 0.045 -> **0.045**. V 3, F 0.85, L 3 -> EIV **0.175**.
- **MDE (one-sided 5 %, power 80 %):** ~400 blocked over ~100 sessions, sd(session difference) ~1 R: difference >= ~0.25 R.
- **Look-ahead risks:** Blocked and taken candidates must be scored by the same function; the scorer version is pinned (hash) at registration; no candidate decided before 2027-01-01 counts; rules added after registration enter only as descriptive rows.
- **Novelty (closest ids):** H-DESK-FG1 audits one guard (funding). No id audits the avoid-rule set. Seen before writing (disclosed): research/live/BIASES.md focus rows, e.g. R-PX-9 636 blocked / +0.02 R / hit 0.48 and R-PX-2 41 / -0.16 R. That is why the claim is forward-only.
- **What a null teaches:** Avoid rules block as many winners as losers: they cost opportunity and should be retired or relaxed.

#### DCAL-2 (secondary; rank 1; raw C02): FORWARD: a frozen split-conformal rescaling of the live NN (live_nn.v2.1) quantile bands lowers the interval score against the raw bands at 1h, 4h and 24h

- **H0 / H1:** Mean interval score (80 % and 90 % bands) of the conformal bands >= raw bands / Lower mean interval score for the conformal bands at each horizon (Holm over 3).
- **Target:** Realised log return of the forecast symbol over the band's horizon.
- **Conditioner / event:** Conformal scale = empirical quantile of |r - median| / half-width over the trailing 336 forecast hours whose outcome is known at the origin (no tuning).
- **Horizon / universe:** 1h, 4h, 24h (24h origins taken every 24 h, non-overlapping, for the test) / Symbols the live NN logs (data/journal/live_nn_v2).
- **Data path:** data/journal/live_nn_v2/*.jsonl (3,019 records 2026-11-13..12-29 so far), lake 1h bars.
- **Test and inference:** Gneiting-Raftery interval score; DM one-sided, NW lag >= horizon; coverage table with Kupiec tests as description.
- **Segments or internal split:** Forward only: forecasts with origin >= 2027-01-01; read at 60 days of valid forecasts.
- **Family (ledger):** label DESKCAL -> add to FORECAST.
- **Cost break-even:** n/a.
- **Prior (META2 rule):** analyst 0.45 / 3 = 0.150, cap 'vol forecast' 0.199 -> **0.150**. V 2, F 0.85, L 1 -> EIV **0.275**.
- **MDE (one-sided 5 %, power 80 %):** 1h: ~1,400 origins, d >= ~0.08 sd of the score difference; 24h: 60 origins, d >= 0.32 sd.
- **Look-ahead risks:** The conformal window uses only forecasts whose outcome is known at the origin (window lagged by the horizon). The model hash is pinned; a refit of the NN ends the read (new id).
- **Novelty (closest ids):** H-NNX-6 tested NNX-Q coverage on the backtest holdout (IS supports, HO inconclusive). No forward id on the live v2.1 bands. Seen: the NN log's own alarms report 24h 90 % coverage 0.994-1.000 over the last 72-168 h (bands too wide in the holiday window). So the claim is the fix, not the miscalibration.
- **What a null teaches:** The raw bands are as good as a simple recalibration; the over-coverage was a holiday artefact.

#### DCAL-3 (secondary; rank 3; raw C03): FORWARD: the in-force stop sigma (loghar_cr_range) is conditionally biased by v0 vol state: mean ln(RV / sigma^2) differs across low / normal / high states

- **H0 / H1:** Mean ln(RV_h / sigma_h^2) is equal across the three v0 vol states (joint Wald) / It differs, with the H-RL2 signs (high-vol states over-forecast, low-vol states under-forecast).
- **Target:** Realised variance of the forecast bar from 5m returns (the H-SIGMA-1 target).
- **Conditioner / event:** v0 vol state at the origin (regime_context, point in time).
- **Horizon / universe:** 1h and 4h bars / The sigma_shadow universe.
- **Data path:** data/journal/sigma_shadow/*.jsonl (18,491 lines since 2026-11-27), lake 5m/1h bars, regime labels.
- **Test and inference:** Pooled regression of ln(RV/sigma^2) on state dummies with Driscoll-Kraay SEs; one-sided on the registered signs, Holm over 1h/4h.
- **Segments or internal split:** Forward only from 2027-01-01; read at 60 days.
- **Family (ledger):** DESKCAL -> FORECAST (proposed).
- **Cost break-even:** n/a.
- **Prior (META2 rule):** analyst 0.30 / 3 = 0.100, cap 'vol forecast' 0.199 -> **0.100**. V 2, F 0.85, L 2 -> EIV **0.210**.
- **MDE (one-sided 5 %, power 80 %):** 60 daily clusters: a state difference in mean log ratio >= ~0.15 if the daily sd is ~0.3.
- **Look-ahead risks:** State label from bars closed before the origin; the sigma spec hash pinned; RV from bars after the origin only.
- **Novelty (closest ids):** H-RL2 (EWMA sigma over/under-forecasts by state; supports both segments) on the old sigma. H-SIGMA-1/2/3 compare specs and weekend coverage, not state-conditional bias. TAILX-1 is about tails, not the centre.
- **What a null teaches:** The range-augmented log-HAR already absorbs the state effect H-RL2 found in the EWMA; stop sigma needs no state multiplier.

#### DCAL-4 (secondary; rank 17; raw C04): FORWARD: the bias ledger's P(claim) is calibrated: rules with higher P(claim) see more confirming evidence in the next 30 days (Brier skill over each rule's grade prior)

- **H0 / H1:** Brier(P(claim) at t) >= Brier(grade prior) for the sign of the rule's next-30-day evidence / Lower Brier for P(claim).
- **Target:** 1 if the net z of evidence items added to the rule in (t, t+30d] is > 0, else 0 (rules with no new evidence dropped).
- **Conditioner / event:** P(claim) from data/research/biases/history.jsonl at t (monthly origins).
- **Horizon / universe:** 30 days / 233 live rules; only rules with >= 1 new evidence item in the window count.
- **Data path:** data/research/biases/history.jsonl (536 passes), rules.yaml, evidence items.
- **Test and inference:** Brier difference, rule-clustered bootstrap, one-sided.
- **Segments or internal split:** Forward only, origins 2027-01-01..2027-06-01 (6 monthly origins).
- **Family (ledger):** label live_desk -> DECISION.
- **Cost break-even:** n/a.
- **Prior (META2 rule):** analyst 0.30 / 3 = 0.100, cap 'persistent (no process cell; shaded)' 0.156 -> **0.100**. V 2, F 0.5, L 1 -> EIV **0.120**.
- **MDE (one-sided 5 %, power 80 %):** Perhaps 40-80 rule-windows with evidence: Brier skill >= ~0.05-0.08.
- **Look-ahead risks:** Evidence items dated by known_ts; P(claim) read from the pass before the window; forgetting parameters pinned.
- **Novelty (closest ids):** BIASES-REPLAY checked the point-in-time replay, not calibration. None.
- **What a null teaches:** The bias ledger's posterior adds nothing to the grade prior; the desk should read grades, not P(claim).

### 6.3 FIX: Bybit funding-interval switches (the cap rule)

Candidates: 4; summed EIV 0.64; prior sum 0.24; programme EIV 0.44 capped (0.44 by the round-1 rule); primary **FIX-1**.

Bybit shortens a perp's funding interval (to 1 h or 2 h) when funding hits the contract's cap, and restores it later. The cap per settlement stays, so the maximum daily payment rises several-fold. This is a rule-driven state with a named payer, it recurs on hundreds of alts, and it changes a live number: the funding cost the desk's guard and risk engine assume. Coverage check (counts only): the 50 instrument snapshots since 2026-11-07 show 69 interval changes, 52 tick changes and 19 max-leverage changes across 1,028 linear symbols; the 92 liquid lake perps show only 6 switches among the 1/4/8 h grids (2 in 2025, 4 in 2026, none earlier). So the rule looks recent and mostly hits illiquid alts. D-FIX-0 must count onsets on the 778-perp altwk funding files before the block is registered. If IS has fewer than about 100 onsets, the block becomes forward-heavy and FIX-4 is dropped.

#### FIX-1 (PRIMARY; rank 2; raw F01): After Bybit shortens a perp's funding interval (the cap rule), the funding the paying side really pays over the next 24 h is at least twice the fixed-interval estimate the desk uses (last print x default settlements per day)

- **H0 / H1:** Median over switch episodes of ln(realised 24h funding paid / fixed-interval estimate) <= ln 2 / Median log ratio > ln 2 (realised cost at least 2x the estimate), episode-day clustered.
- **Target:** Sum of signed funding rates over the settlements in (t, t+24h] for a position on the paying side opened at the first settlement after the switch t; estimate = |rate at t| x (1440 / default interval in min).
- **Conditioner / event:** Switch onset = first settlement whose spacing is shorter than the symbol's previous spacing (e.g. 480 -> 60 min), confirmed by the instruments snapshot where one exists.
- **Horizon / universe:** 24 h after each switch onset (also 8 h and 72 h, descriptive) / Every Bybit USDT linear crypto perp with funding history (altwk raw funding, 778 perps incl. closed; lake funding 92 perps).
- **Data path:** data/research/altwk/raw/funding/*.parquet (ts, rate; to 2026-12-18); data/lake/funding (92 perps, 2020-03..); data/lake/instruments (50 snapshots 2026-11-07..12-29, funding_interval_min); data/research/casclong/by1h (prices, OI).
- **Test and inference:** Per-episode log ratio; median test via the episode-day cluster bootstrap (block = UTC day, because switches cluster on market-wide squeeze days), one-sided at 5 %; HLN t on the mean log ratio as a check; descriptive split by side (longs pay / shorts pay) and by cap level.
- **Segments or internal split:** IS = onsets 2024-12-01..2026-06-30; HO = onsets 2026-07-01..2026-12-17 (altwk funding ends 2026-12-18); forward = lake funding (92 perps) plus the instruments snapshots, and all perps once the funding history is refreshed (data gap 2).
- **Family (ledger):** new label FIX -> add to the FORECAST regex (measurement); FIX-C (FIX-4) -> add to the CARRY regex. Holm within the block; Sidak at ledger.n_trials(family) as the harsh reading.
- **Cost break-even:** n/a (measurement of a carry cost).
- **Prior (META2 rule):** analyst 0.60 / 3 = 0.200, cap 'cost / execution, measure' 0.087 -> **0.087**. V 3, F 0.8, L 2 -> EIV **0.249**.
- **MDE (one-sided 5 %, power 80 %):** Episode count is the main unknown: the lake's 92 liquid perps show only 6 switches among the 1/4/8 h grids (2 in 2025, 4 in 2026), while the snapshots show 69 interval changes in 52 days across ~570 crypto perps. If IS has 150-380 onsets and N_eff 60-150 episode-days: d >= 0.20-0.32 sd of the log ratio; HO 40-110 onsets: d >= 0.3-0.45 sd. D-FIX-0 counts the onsets before registration (a count, not an outcome).
- **Look-ahead risks:** The interval change must be known at t: use the spacing of settlements already printed (two short spacings) or the snapshot known_ts, never the later settlement grid. altwk ts are settlement times; known_ts = ts + 2 s (check against the lake for the 92 overlap perps). Closed perps are kept. Rates after t are outcomes only.
- **Novelty (closest ids):** No registry id uses funding-interval changes. Closest: H-WS02-12 (settlements lie on the interval grid; data quality), H-LIQ-3 (funding clock in the spread model; contradicts), FCAP-1/3 (extreme-funding onsets and durations; running), H-FUNDR-F1/F2, H-DESK-FG1 (funding guard; forward), H-WS10-4 (funding over typical holds is small).
- **What a null teaches:** Bybit's switch normalises funding within hours, so the fixed-interval estimate is good enough and the funding guard needs no interval term.

#### FIX-4 (secondary; rank 13; raw F04): Taking the receiving side at a funding-interval switch (BTC-beta hedged, held 24 h or to the back-switch) earns a net return above the T-bill after taker costs and funding (monetisation, tier3a)

- **H0 / H1:** Mean per-episode net log return minus T-bill accrual <= 0 / > 0 with one-sided p < 0.05 IS and the same sign HO (std); tier3a at p < 0.15.
- **Target:** Net P&L per episode: price leg (FIX-3 sign) + funding received at the realised settlements - 2 x taker cost (TRENDX turnover cost model) - hedge cost - T-bill.
- **Conditioner / event:** Switch onset; receiving side = short when longs pay, long when shorts pay; hedge = rolling 30d beta to BTC.
- **Horizon / universe:** 24 h or until the interval switches back, whichever first / As FIX-1, excluding perps under a delisting notice.
- **Data path:** As FIX-1 plus the TRENDX cost model and lake funding/bars for BTC.
- **Test and inference:** Episode-day clustered bootstrap of mean net; DSR at ledger.n_trials('CARRY'); random-date placebo matched on |funding| decile.
- **Segments or internal split:** IS 2024-12-01..2026-06-30; HO 2026-07-01..2026-12-17; std verdict rule; tier3a: true.
- **Family (ledger):** FIX-C -> CARRY (proposed; family N about 74 plus ids).
- **Cost break-even:** Break-even registered: mean net >= 0 after 2 x half-spread + fee per leg; also report the gross funding received per episode.
- **Prior (META2 rule):** analyst 0.15 / 3 = 0.050, cap 'monetise, standalone x 0.5 (E2 carry vs cash: exhausted in substance)' 0.036 -> **0.036**. V 4, F 0.7, L 2 -> EIV **0.141**.
- **MDE (one-sided 5 %, power 80 %):** Per-episode net sd large (squeeze tails): mean net >= ~0.25-0.35 sd IS, 0.4-0.5 sd HO.
- **Look-ahead risks:** Costs at the PIT turnover-model half-spread of the day; no entry before the switch is observable; squeeze tails kept (no winsorising in the verdict).
- **Novelty (closest ids):** E2 measured carry at normal funding levels (CARRYX, PAYSCAN, XFUND: funding fades with a 3.6-day half-life). At the cap with hourly settlement the payment per day is 10-100x larger, which is the new angle. Closest: H-CARRY-2, H-P1, COMPB LIST, H-CB-LS*.
- **What a null teaches:** The cap-level payment does not cover the squeeze risk; E2 stays closed even at extreme funding.

#### FIX-2 (secondary; rank 15; raw F02): After a funding-interval switch, open interest falls by more than on matched extreme-funding days without a switch: the paying side deleverages

- **H0 / H1:** Mean (switch - matched control) 24h log OI change >= 0 / Mean difference < 0.
- **Target:** ln(OI(t+24h) / OI(t)) from by1h 4-hourly OI.
- **Conditioner / event:** Switch onset vs matched control: same perp or same turnover decile, |daily funding| >= 0.30 % (the FCAP threshold) on a day with no interval change, nearest date.
- **Horizon / universe:** 24 h (8 h, 72 h descriptive) / Bybit crypto perps in by1h with OI (775, 2024-12..).
- **Data path:** data/research/casclong/by1h (oi every 4 h, qv); altwk funding; lake instruments.
- **Test and inference:** Matched-pair differences, day-clustered SE, one-sided; Holm within the block.
- **Segments or internal split:** IS 2024-12-01..2026-06-30; HO 2026-07-01..2026-12-17; std verdict rule.
- **Family (ledger):** FIX -> FORECAST (proposed).
- **Cost break-even:** n/a (measurement).
- **Prior (META2 rule):** analyst 0.35 / 3 = 0.117, cap 'mixed persistence' 0.073 -> **0.073**. V 2, F 0.75, L 1 -> EIV **0.129**.
- **MDE (one-sided 5 %, power 80 %):** As FIX-1: d >= 0.20-0.32 sd IS, 0.3-0.45 sd HO.
- **Look-ahead risks:** OI is 4-hourly: the first OI after t must have event_ts >= t; controls chosen on information at t only (funding known at t).
- **Novelty (closest ids):** None on interval switches. Closest: CASC-LONG (OI-lagged cascade bar; closed), FCAP-1 (OI build-up as a conditioner of onsets).
- **What a null teaches:** The switch changes the payment schedule but not positions; the cap rule does not force deleveraging.

#### FIX-3 (secondary; rank 19; raw F03): After a funding-interval switch, price moves against the paying side over the next 24-72 h (the payer exits): the vol-standardised return signed against the payer is positive

- **H0 / H1:** Mean signed return (against the payer) over (t, t+24h] <= 0 / Mean > 0 (and at 72 h, Holm over the two horizons).
- **Target:** -sign(rate at t) x ln(P(t+h) / P(t)) / (sigma_t sqrt(h)), sigma_t = house robust_bc on 1h bars.
- **Conditioner / event:** Switch onset t (as FIX-1).
- **Horizon / universe:** 24 h and 72 h / As FIX-1, perps with by1h bars.
- **Data path:** by1h closes; altwk funding; lake bars for the 92 overlap perps.
- **Test and inference:** Day-clustered NW t, one-sided; Holm over horizons; placebo = same perp, random non-switch dates with |funding| in the same decile.
- **Segments or internal split:** IS 2024-12-01..2026-06-30; HO 2026-07-01..2026-12-17; std verdict rule.
- **Family (ledger):** FIX -> FORECAST (proposed).
- **Cost break-even:** n/a (measurement; the trade is FIX-4).
- **Prior (META2 rule):** analyst 0.25 / 3 = 0.083, cap 'near-martingale / direction' 0.049 -> **0.049**. V 2, F 0.8, L 2 -> EIV **0.118**.
- **MDE (one-sided 5 %, power 80 %):** d >= 0.20-0.32 sigma IS, 0.3-0.45 sigma HO.
- **Look-ahead risks:** Entry at the first settlement after the switch is known (not the switch decision time); returns from the next 1h bar open; delisted perps keep their last bars.
- **Novelty (closest ids):** Closest: STRANGE1 FS cells (price vs payer around settlements; all inconclusive), H-NS1, H-GEO5, H-P1 (funding_contrarian), COMPB LIST, SQZH. None conditions on the interval switch, which marks the extreme, rule-capped state.
- **What a null teaches:** Rule-capped funding is not followed by a payer exit in price; squeezed coins keep squeezing as often as they unwind.

### 6.4 PROC: Process hypotheses about the research programme

Candidates: 4; summed EIV 0.60; prior sum 0.40; programme EIV 0.39 capped (0.39 by the round-1 rule); primary **PROC-2**.

Questions about the programme itself. None is a market trial, so a separate PROCESS family keeps them out of the market Ns. There is no empirical cell for process claims, so priors are capped at 0.10 and flagged as uncalibrated. All four are forward-only: round 1's results (about 0 strict survivors against about 4 expected) have been seen, so the samples start with ids registered after 2026-12-29 12:00 UTC.

#### PROC-2 (PRIMARY; rank 7; raw P02): Priors are still optimistic after META2: among effect ids registered from 2026-12-29 12:00 UTC onward, strict survivors number at most half the sum of their registered priors

- **H0 / H1:** Strict survivors S >= 0.5 x sum of priors among the first 60 resolved effect ids / S < 0.5 x sum (one-sided Poisson-binomial test using each id's prior).
- **Target:** Strict-survivor indicator per id (META2 outcome rule, tier3a field).
- **Conditioner / event:** Registered prior.
- **Horizon / universe:** Until 60 effect ids registered after the cutoff time have verdicts / All effect ids registered after 2026-12-29 12:00 UTC (rounds 2-3 and later); descriptive ids excluded.
- **Data path:** research/hypotheses.yaml, research/hypotheses_results.jsonl, the ledger.
- **Test and inference:** Poisson-binomial lower tail at the observed S; calibration slope and AUC of the priors as secondaries (META3 style).
- **Segments or internal split:** Forward only (ids registered after the cutoff time; LIFE and OPTMS, which already have results, are excluded).
- **Family (ledger):** new family PROCESS (regex 'PROC'), excluded from the market-family Ns; Holm within the block.
- **Cost break-even:** n/a.
- **Prior (META2 rule):** analyst 0.60 / 3 = 0.200, cap 'process (no cell; uncalibrated, capped at 0.10)' 0.100 -> **0.100**. V 2, F 0.7, L 2 -> EIV **0.180**.
- **MDE (one-sided 5 %, power 80 %):** Sum of priors ~6 over 60 ids: power ~0.5 to detect a true ratio of 0.4.
- **Look-ahead risks:** Priors are fixed at registration; ids registered after the read are not counted; verdicts from the frozen outcome rule.
- **Novelty (closest ids):** META (D-META-*), META2 (D-META2-7: priors 2.6x too high). Seen: round 1's seven programmes had about 0 strict survivors against about 4 expected, which is why the sample starts after today.
- **What a null teaches:** The META2 prior rule is calibrated; no further shading.

#### PROC-1 (secondary; rank 10; raw P01): Post hoc forward reads succeed less often than pre-registered forward reads (and no more often than their null rate)

- **H0 / H1:** Success rate of post hoc reads >= that of pre-registered reads / Lower, one-sided Fisher exact; also post hoc rate <= mean p_success_null.
- **Target:** Success indicator of each resolved forward read (ledger outcome).
- **Conditioner / event:** Ledger post_hoc field ('no' vs 'registration' / 'selection').
- **Horizon / universe:** Read when >= 40 post hoc reads have resolved, or 2027-12-31 / research/ledger/forward_reads.yaml (172 entries, 109 live, 73 post hoc).
- **Data path:** ledger forward reads, results.
- **Test and inference:** Fisher exact, one-sided; exact binomial vs the mean null rate.
- **Segments or internal split:** Forward only (reads resolving after registration).
- **Family (ledger):** new family PROCESS (regex 'PROC'), excluded from the market-family Ns; Holm within the block.
- **Cost break-even:** n/a (decides whether post hoc leads deserve forward reads, monitoring and Sidak cost).
- **Prior (META2 rule):** analyst 0.50 / 3 = 0.167, cap 'process (no cell; capped at 0.10)' 0.100 -> **0.100**. V 2, F 0.6, L 2 -> EIV **0.160**.
- **MDE (one-sided 5 %, power 80 %):** 40 vs ~36 reads: a rate difference of ~20 pp.
- **Look-ahead risks:** post_hoc labels frozen at registration (ledger commit hash).
- **Novelty (closest ids):** LEDGER (expected 5.4 false successes), META2 rule 2. None tests the post hoc vs pre-registered difference.
- **What a null teaches:** Post hoc reads confirm as often as pre-registered ones; rule 2's forward reads pay their way.

#### PROC-3 (secondary; rank 14; raw P03): Winner's curse in the registry: for ids registered from today that support in-sample, the holdout effect averages at most half the in-sample effect (standardised)

- **H0 / H1:** Mean HO/IS effect ratio >= 0.5 / < 0.5, one-sided (bootstrap over ids).
- **Target:** Ratio of the registered statistic's standardised effect (t / sqrt(n) or the registered effect metric), HO over IS.
- **Conditioner / event:** IS supports.
- **Horizon / universe:** Until 20 such ids have HO rows / Ids registered after 2026-12-29 12:00 UTC with an IS supports verdict.
- **Data path:** research/hypotheses_results.jsonl metrics.
- **Test and inference:** Bootstrap over ids of the mean ratio; sign test as a check.
- **Segments or internal split:** Forward only.
- **Family (ledger):** new family PROCESS (regex 'PROC'), excluded from the market-family Ns; Holm within the block.
- **Cost break-even:** n/a (decides an IS-effect haircut before book use).
- **Prior (META2 rule):** analyst 0.60 / 3 = 0.200, cap 'process (no cell; capped at 0.10)' 0.100 -> **0.100**. V 2, F 0.6, L 1 -> EIV **0.140**.
- **MDE (one-sided 5 %, power 80 %):** 20 ids with sd(ratio) ~0.8: MDE ~0.45 below the 0.5 bar.
- **Look-ahead risks:** Effect metric registered per id; heterogeneous metrics standardised by a rule written before reading.
- **Novelty (closest ids):** META/META2 (rates, not effect sizes). None.
- **What a null teaches:** IS effects carry over at face value; no haircut beyond the verdict rule.

#### PROC-4 (secondary; rank 18; raw P04): Registered power predicts verdicts: ids registered with a holdout MDE at least twice their in-sample effect end inconclusive in >= 80 % of cases

- **H0 / H1:** Inconclusive share among low-power ids <= 0.8 / > 0.8 (one-sided binomial); logistic slope of inconclusive on ln(MDE / IS effect) > 0.
- **Target:** Inconclusive verdict indicator.
- **Conditioner / event:** Registered HO MDE vs realised IS effect.
- **Horizon / universe:** Until 40 ids with a registered MDE have HO verdicts / Ids registered after 2026-12-29 12:00 UTC that state an MDE.
- **Data path:** hypotheses.yaml (MDE text), results.
- **Test and inference:** Binomial and logistic, one-sided.
- **Segments or internal split:** Forward only.
- **Family (ledger):** new family PROCESS (regex 'PROC'), excluded from the market-family Ns; Holm within the block.
- **Cost break-even:** n/a (decides a minimum-power rule at registration).
- **Prior (META2 rule):** analyst 0.60 / 3 = 0.200, cap 'process (no cell; capped at 0.10)' 0.100 -> **0.100**. V 2, F 0.5, L 1 -> EIV **0.120**.
- **MDE (one-sided 5 %, power 80 %):** 40 ids: binomial power ~0.6 at a true 0.92.
- **Look-ahead risks:** MDE parsed from the registration text by a rule fixed now; ids without a numeric MDE excluded.
- **Novelty (closest ids):** None. Every block now states MDEs (rounds 1-3), but nothing scores them.
- **What a null teaches:** Registered MDEs do not predict outcomes; power statements are decoration.

### 6.5 MICRO: Execution timing and microstructure mechanics on flow_3s

Candidates: 4; summed EIV 0.48; prior sum 0.33; programme EIV 0.33 capped (0.33 by the round-1 rule); primary **MIN-1**.

Cost and mechanics measurements on the order-flow tables. All are clean-holdout only with the internal Part A / Part B split. They share one flow_3s pass with L2-OFIX and L2-MKH, and they must wait until SCALE releases flow_3s. LIQPIT's minute cache (data/research/liqpit/min, 503 MB) can serve MIN-1's spread side after a reproduction check, which saves a full flow_3s read.

#### MIN-1 (PRIMARY; rank 6; raw M01): Execution cost has a minute-of-hour shape: the quoted spread in the first two minutes after each hour (and after each 4h/8h funding boundary) exceeds the within-hour median minute by at least 10 %

- **H0 / H1:** Mean over symbol-days of ln(spread[min 0-1] / median-minute spread) <= ln 1.10 / > ln 1.10 in both parts; arm: a $10k taker's shortfall (half-spread + depth walk on depth_25) shows the same shape.
- **Target:** Time-weighted quoted spread (flow_3s spread_bps aggregated to minutes) and a simulated $10k taker shortfall.
- **Conditioner / event:** Minute of hour; funding-boundary flag from each symbol's PIT interval.
- **Horizon / universe:** Same minute / Bybit linear crypto perps in flow_3s (104 in Part A, 238 in Part B).
- **Data path:** data/lake/flow_3s (or flow_1m where book means suffice), lake instruments for intervals.
- **Test and inference:** Symbol-day log ratios averaged per day; NW over days, one-sided against ln 1.10; the desk's decision minutes (:09, :39) reported against the cheapest decile.
- **Segments or internal split:** clean_holdout only (flow data start 2026-11-07): internal split Part A 2026-11-07..12-02, Part B 2026-12-03..12-29; supports only if both parts pass (the LIQPIT / UNTESTED-2 block rule).
- **Family (ledger):** label execution -> TREND_OVERLAY today; a separate EXECUTION family is proposed (as round 2 suggested).
- **Cost break-even:** n/a (measurement; feeds desk and server order timing).
- **Prior (META2 rule):** analyst 0.35 / 3 = 0.117, cap 'cost / execution, measure' 0.087 -> **0.087**. V 2, F 0.85, L 2 -> EIV **0.188**.
- **MDE (one-sided 5 %, power 80 %):** ~25 valid days per part: d >= ~0.5 sd of the daily mean log ratio (a 10 % bar is well inside if the daily sd is ~5 %).
- **Look-ahead risks:** Minute bins from candle open times; Part A gaps (collector down) excluded by a coverage rule fixed before reading.
- **Novelty (closest ids):** H-LIQ-3 (hour-of-week dummies and a funding clock at hourly resolution; the clock terms were tiny), H-LIQ-4 (no 4h close crowding), H-NS4 (hour-of-week vol). No minute-of-hour cost id.
- **What a null teaches:** Order timing within the hour is free: the server and the desk can submit at any minute.

#### TICK-1 (secondary; rank 16; raw M03): When Bybit cuts a perp's tick size and the book was tick-bound, the quoted spread in bp falls by at least 30 % and touch depth falls (Harris tick-size mechanics)

- **H0 / H1:** Mean per-event ln(post / pre median spread_bps) >= ln 0.70 among tick-bound events / < ln 0.70; arm: ln(post / pre depth_25) < 0.
- **Target:** Median spread_bps and depth_25 over the 24 h before and after the change.
- **Conditioner / event:** Tick change between consecutive instruments snapshots; tick-bound = pre median spread <= 1.5 ticks.
- **Horizon / universe:** 24 h pre vs post (the snapshot gap day excluded) / Perps with a tick change and flow_3s coverage on both sides.
- **Data path:** data/lake/instruments (52 tick changes in 52 days, all linear incl. TradFi); data/lake/flow_3s.
- **Test and inference:** One-sample t on per-event log changes (events are mostly on separate days), one-sided; read at 20 tick-bound events (forward if the window has fewer).
- **Segments or internal split:** clean_holdout only: events 2026-11-07 onward; read at the first 20 qualifying events.
- **Family (ledger):** execution -> TREND_OVERLAY (or EXECUTION).
- **Cost break-even:** n/a (cost-model update rule).
- **Prior (META2 rule):** analyst 0.70 / 3 = 0.233, cap 'cost / execution, measure' 0.087 -> **0.087**. V 2, F 0.6, L 1 -> EIV **0.124**.
- **MDE (one-sided 5 %, power 80 %):** 20 events: d >= ~0.56 sd of the log change; a tick-bound halving is about -0.69 log.
- **Look-ahead risks:** Snapshot times bracket the change (up to a day); the change instant is unknown, so the snapshot day is dropped; cuts and raises split.
- **Novelty (closest ids):** H-SCALE-4 (spread residual loads on tick/price; running), H-MS5b (free-spread vs tick-bound). No event study of tick changes.
- **What a null teaches:** Bybit's tick changes do not bind the quoted spread; the turnover cost model needs no tick term.

#### MIN-2 (secondary; rank 24; raw M02): Extreme OFI driven by liquidations is less informed: 60 s markouts after |OFI z| >= 2 candles carrying >= 50 % liquidation notional are lower than after matched non-liquidation candles

- **H0 / H1:** Mean (liquidation - matched) 60 s signed markout >= 0 / < 0 by at least 0.3 bp (forced flow is uninformed).
- **Target:** Signed 60 s mid markout (bp).
- **Conditioner / event:** Liquidation notional share of the candle's taker notional on the OFI side (lake liquidations matched to 3 s candles).
- **Horizon / universe:** 60 s (30 s, 300 s descriptive) / Perps with recorded liquidations and flow_3s.
- **Data path:** data/lake/liquidations (632,205 prints, 239 symbols, 2026-11-08..12-29); data/lake/flow_3s.
- **Test and inference:** Matched pairs (same symbol, hour, |OFI z| decile), hourly clusters, one-sided.
- **Segments or internal split:** clean_holdout only (flow data start 2026-11-07): internal split Part A 2026-11-07..12-02, Part B 2026-12-03..12-29; supports only if both parts pass (the LIQPIT / UNTESTED-2 block rule).
- **Family (ledger):** adverse_selection -> MM.
- **Cost break-even:** n/a (measurement).
- **Prior (META2 rule):** analyst 0.40 / 3 = 0.133, cap 'cost / execution, measure' 0.087 -> **0.087**. V 1, F 0.75, L 1 -> EIV **0.085**.
- **MDE (one-sided 5 %, power 80 %):** Thousands of liquidation-bearing extreme candles, ~500 hourly clusters: d >= ~0.11 sd.
- **Look-ahead risks:** Liquidation prints matched by event_ts to the candle containing them; stream completeness checked first (D-MIC-0b).
- **Novelty (closest ids):** H-OF3 / H-OF7 (15-60 min returns after liquidation clusters), H-AS1, H-PART2, H-WS05-10/11, H-INTX-5. None compares the informedness of forced and voluntary extreme flow at the same size.
- **What a null teaches:** Forced and voluntary extreme flow move prices alike at 60 s.

#### MIN-4 (secondary; rank 25; raw F14): The perp-spot log basis compresses into each funding settlement and widens back after it (payment timing by arbitrageurs), on the 20 spot-perp pairs

- **H0 / H1:** Mean signed basis change over (T-30m, T] (signed by the payer) >= 0 / < 0 (the payer's premium shrinks into T), and the (T, T+30m] change is > 0, Holm over the two.
- **Target:** Signed change of ln(perp mid / spot mid) in bp around settlement T.
- **Conditioner / event:** Funding settlement T from each symbol's PIT grid; payer sign from the rate known before T.
- **Horizon / universe:** 30 min either side / The 20 Tier-A pairs with spot books.
- **Data path:** data/lake/flow_1m spot + linear; lake funding.
- **Test and inference:** Settlement-time clusters, NW, one-sided.
- **Segments or internal split:** clean_holdout only (flow data start 2026-11-07): internal split Part A 2026-11-07..12-02, Part B 2026-12-03..12-29; supports only if both parts pass (the LIQPIT / UNTESTED-2 block rule).
- **Family (ledger):** label relative_value -> RV.
- **Cost break-even:** n/a (measurement; the basis moves are expected to be sub-bp to a few bp).
- **Prior (META2 rule):** analyst 0.35 / 3 = 0.117, cap 'mixed persistence' 0.073 -> **0.073**. V 1, F 0.85, L 1 -> EIV **0.082**.
- **MDE (one-sided 5 %, power 80 %):** ~3,000-6,000 pair-settlements, 150-300 settlement clusters per part: d >= ~0.15-0.2 sd.
- **Look-ahead risks:** Rate sign known before T; spot and perp mids from the same minute.
- **Novelty (closest ids):** H-RV4 (basis spikes revert; supports, untradable), STRANGE1 FS cells and H-GEO5 (price vs payer around settlement; inconclusive). The basis, not the price, is the object here.
- **What a null teaches:** Settlement timing leaves no footprint in the basis; arbitrage is continuous.

### 6.6 SURV: Survivorship cost, measured directly

Candidates: 3; summed EIV 0.35; prior sum 0.18; programme EIV 0.26 capped (0.26 by the round-1 rule); primary **SURV-1**.

LIFE measured the delisting hazard and showed that volume holds between notice and delisting. The remaining unknown for correcting broad backtests is the exit price move. These reuse LIFE's panel and are light.

#### SURV-1 (PRIMARY; rank 9; raw S01): The survivorship cost of a broad perp backtest is a price move: from a Bybit delisting notice to the last tradable bar, the vol-standardised log return is negative on average

- **H0 / H1:** Mean z = ln(P_last / P_notice) / (sigma_daily sqrt(days)) >= 0 / Mean z < 0; the mean log return is reported in % as the exit-loss input for survivorship corrections.
- **Target:** Log return from the first 1h bar after notice known_ts to the last bar before delisting.
- **Conditioner / event:** Bybit delist_perp notice (LIFE's qualifying set, 276 in the universe).
- **Horizon / universe:** Notice to delisting (median about 2 days) / Bybit perps with a qualifying notice and bars after it.
- **Data path:** data/research/wmn/events.parquet; by1h (2024-12..), trendx daily (earlier); the LIFE panel.
- **Test and inference:** Batch-clustered mean (notices in the same batch = one cluster), one-sided.
- **Segments or internal split:** IS notices 2022-07..2026-06-30; HO 2026-07-01..2026-11-27; std verdict rule.
- **Family (ledger):** LIFE -> FORECAST.
- **Cost break-even:** n/a (measurement for the survivorship correction).
- **Prior (META2 rule):** analyst 0.60 / 3 = 0.200, cap 'near-martingale / direction' 0.049 -> **0.049**. V 3, F 0.85, L 2 -> EIV **0.165**.
- **MDE (one-sided 5 %, power 80 %):** ~120 batch clusters IS: d >= ~0.23 sd; HO ~28 notices: d >= ~0.5 sd.
- **Look-ahead risks:** Entry at the first bar after known_ts (date-only notices at 23:59:59); the last bar is the last traded bar, never a post-delisting value.
- **Novelty (closest ids):** H-WMN-4 (event study after notices: bybit_delist IS t 2.22 on |CAR| and variance, n 57), H-LIFE-6 (volume holds; ~2 days to delisting). The signed exit move over 276 notices, as a correction input, is new.
- **What a null teaches:** Delisted coins exit at roughly fair prices: survivorship corrections need only the hazard, not an exit loss.

#### SURV-3 (secondary; rank 21; raw S03): In the 30 days before a delisting notice, delisted perps underperform turnover-matched survivors (vol-standardised): part of the broad-universe survivorship bias accrues before the notice

- **H0 / H1:** Mean (delisted - matched) 30d pre-notice z >= 0 / < 0.
- **Target:** 30d vol-standardised log return ending at the notice.
- **Conditioner / event:** Matched control: same date, same turnover decile, no notice within 180 days after.
- **Horizon / universe:** 30 days before the notice / As SURV-1.
- **Data path:** trendx daily panel; by1h; WMN notices.
- **Test and inference:** Matched pairs, batch clusters, one-sided.
- **Segments or internal split:** IS 2022-07..2026-06-30; HO 2026-07-01..2026-11-27.
- **Family (ledger):** LIFE -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (META2 rule):** analyst 0.45 / 3 = 0.150, cap 'near-martingale / direction' 0.049 -> **0.049**. V 2, F 0.8, L 1 -> EIV **0.098**.
- **MDE (one-sided 5 %, power 80 %):** d >= ~0.23 sd IS.
- **Look-ahead risks:** The control's 'no notice in 180 days' uses future information by design: this is a descriptive decomposition of backtest bias, labelled so; it is not a tradable signal.
- **Novelty (closest ids):** XSPIT (illiquidity premium partly survivorship), V1CH, H-WS02-10. No id measures the pre-notice path.
- **What a null teaches:** Delisted coins look like matched survivors until the notice; the bias sits entirely in the exit move.

#### NEWL-1 (secondary; rank 22; raw S04): A new Bybit perp's quoted spread decays toward its turnover-model level with a half-life under 7 days after listing

- **H0 / H1:** Pooled half-life of ln(spread / TRENDX model spread) >= 7 days / < 7 days.
- **Target:** Daily median ln(spread_bps / model half-spread) by listing age.
- **Conditioner / event:** Listing age from instruments launch_ts.
- **Horizon / universe:** Days 1-30 after listing / Perps listed 2026-11-07 onward with flow_3s coverage from day 1 (count unknown until the collector's subscription rule is checked).
- **Data path:** data/lake/instruments (launch_ts), data/lake/flow_3s or flow_1m, the TRENDX cost model.
- **Test and inference:** Pooled exponential-decay fit with a listing-clustered bootstrap, one-sided.
- **Segments or internal split:** clean_holdout only; read at 30 listings (forward if needed).
- **Family (ledger):** LIFE -> FORECAST.
- **Cost break-even:** n/a (decides when a new listing may enter the desk or server universe).
- **Prior (META2 rule):** analyst 0.45 / 3 = 0.150, cap 'cost / execution, measure' 0.087 -> **0.087**. V 2, F 0.4, L 1 -> EIV **0.090**.
- **MDE (one-sided 5 %, power 80 %):** 30 listings: half-life CI roughly +-40 %.
- **Look-ahead risks:** Day 1 starts at the first candle with a valid book; collector additions after listing are excluded (not new listings).
- **Novelty (closest ids):** H-LIFE-5/9 (young-coin vol and beta), COMPB LIST. No liquidity-ramp id.
- **What a null teaches:** New listings stay expensive for weeks; a fixed seasoning period (e.g. 30 days) is the right universe rule.

## 7. Descriptive and tool steps (no prior, no trial count)

| id | what | why it matters |
|---|---|---|
| D-FIX-0 | Count switch onsets on the 778 altwk funding files by year; check that snapshot interval changes match settlement spacing for the overlap; check altwk vs lake rates for the 92 overlap perps (>= 10 spot checks) | Decides whether FIX has IS power. A count, not an outcome. |
| D-DCAL-0 | Feed liveness for live_nn_v2, sigma_shadow and vetoes; pin the scorer and model hashes; reproduce one published scorer number | Rule 7 (feeds need liveness) and rule 5 (reproduce before reuse). |
| D-L2-0 | Reproduce H-FPT-8's pooled up share (0.402 IS), H-AS1's 30 s markout (+0.44 bp, Part A), H-LIFE-2A's HR (5.18) and H-LIFE-5's QLIKE (0.517 -> 0.459) before the new designs read anything | Rule 5. |
| D-MIC-0a | flow_3s completeness vs activity: book_cov and missing candles against trade intensity and RV (missing not at random?) | If gaps cluster in busy candles, every flow result (H-AS1, SCALE) is biased toward calm periods. |
| D-MIC-0b | Liquidation stream completeness: liquidation notional per 3 s candle against same-side taker notional | The WebSocket liquidation stream may throttle bursts; MIN-2 and any liquidation research need this. |
| D-SURV-2 | TRENDX broad book re-scored with a point-in-time expected exit loss (hazard x SURV-1's exit move) | The survivorship correction LIFE proposed, as a sensitivity table. |
| D-TCAL-2 | TCAL refit on real quotes, forward validation on recorder days | Section 4. |

## 8. Launch order, with RAM

The machine has 31 GB; keep at least 1.2 GB free; about 3 research agents at once. Running now: SCALE (flow_3s heavy in SCALE-2/3) and TAILX+FCAP (light).

**1. FIX when a slot frees (likely when TAILX+FCAP finishes). Primary FIX-1, prior 0.087, EIV 0.249.**
- **Why first.** It is the only fresh historical test this round with a mechanical rule, a named payer, hundreds of possible events including post-cutoff ones, and a live decision: the funding cost the guard and the risk engine assume for a position in a capped alt. FIX-4 is the round's one monetisation claim, at a payment size E2 never measured.
- **First step.** D-FIX-0 counts onsets. Reproduce FCAP's extreme-funding episode count once FCAP reports (rule 5), because FIX-2's control uses FCAP's threshold.
- **RAM.** The altwk funding files are 14 MB in total. Stream by1h per file (ts, close, oi, qv). Peak about 0.6-0.8 GB; `--mb 1000`, light slot.

**2. DESKCAL with PROC now, as one registration-only forward block. Primary DCAL-1, prior 0.045, EIV 0.175; DCAL-2 has the round's highest EIV (0.275).**
- **Why now.** Their samples start on 2027-01-01. Registering late loses sample, and registering after looking would void them. The decisions are direct: retire avoid rules that block winners, recalibrate the NN bands, add or refuse a state multiplier to the stop sigma, and set process rules for priors, post hoc reads and power.
- **Work now.** Write the frozen read code with refusal before the counts (FWDREG's pattern), pin the hashes, and add ledger entries with liveness. No statistic on forward data.
- **RAM.** Negligible now (under 0.3 GB); each read later takes minutes.

**3. The light half of LEADS-2 in parallel. L2-R9 (Arm T now, Arm F registered forward), L2-AGE, L2-XVS, and the L2-XVD registration.**
- **Why.** It answers the leads the user asked about, on data that did not produce them, at light cost. L2-R9 bears on H-TR-26 and the desk's R9 long-avoid rules.
- **RAM.** The futures panel is small (under 0.2 GB); bn1h streamed per file (about 0.5 GB); L2-XVS reuses LIFE's panel (about 0.3 GB). `--mb 900`, light slot.

**4. After SCALE releases flow_3s: one heavy pass for L2-MKH, L2-OFIX, MIN-2, TICK-1 and D-MIC-0a/b, with MIN-1 from the LIQPIT minute cache.**
- They share the extreme-OFI event extraction. Chunk by day partition and 40-symbol groups (OF-CHUNK), peak about 0.95 GB; `--mb 1500`, heavy slot, run alone (never beside SCALE-2/3). MIN-4 reads flow_1m (about 0.4 GB, light).

**5. SURV when a light slot is idle.** It reuses LIFE's panel (about 0.5 GB). NEWL-1 waits until the collector's subscription rule is known (does it add new listings on day 1?).

## 9. Expected yield

| programme | candidates | prior sum | expected strict survivors (META2 reliability) | most likely survivor |
|---|---|---|---|---|
| LEADS-2 | 6 | 0.64 | 0.47 | L2-MKH or L2-AGE (IS); L2-R9 Arm T |
| DESKCAL | 4 | 0.40 | 0.34 | DCAL-2 (a recalibration against seen over-coverage) |
| FIX | 4 | 0.24 | 0.08 | FIX-1 (if episodes are numerous enough) |
| PROC | 4 | 0.40 | 0.43 | PROC-2 (priors still optimistic) |
| MICRO | 4 | 0.33 | 0.07 | TICK-1 or MIN-1 |
| SURV | 3 | 0.18 | 0.06 | SURV-1 (IS) |
| **total** | 25 | 2.19 | **1.4** | |

- Read this as 0-2 strict survivors. Today's completed programmes came in below expectation, and the PROC priors have no calibrated cell; without PROC the expectation is about 1.0.
- Ten of the 25 are forward reads (all of DESKCAL and PROC, L2-R9 Arm F, L2-XVD): verdicts arrive between February and August 2027, as their counts fill. The near-term yield (FIX, light LEADS-2, SURV, MICRO) is about 0.5 strict survivors.
- A FIX-4 survivor would be a surprise (about 2-4 %). It is in the block because the payment it measures is 10-100 times the funding E2 studied, and a null closes E2 even at extreme funding.
- Each block is designed so that a null still settles something: the funding guard needs no interval term (FIX-1); avoid rules that block winners are retired (DCAL-1); one pooled adverse-selection haircut is enough (L2-MKH); order timing within the hour is free (MIN-1); survivorship corrections need only the hazard (SURV-1); the prior rule needs no more shading (PROC-2).

## 10. Data gaps (downloads are the user's decision)

| # | data | size and cost | what it unlocks |
|---|---|---|---|
| 1 | Bybit / OKX / KuCoin announcement scrape, 2026-11-27 to now, then a daily feed (from round 2) | under 5 MB, free | L2-XVD, H-LIFE-1L, SURV-1 forward; the desk's first delisting-notice feed |
| 2 | Bybit funding history for all USDT perps incl. closed (altwk stops about 2026-12-18), then a daily append | about 15 MB now, about 1 MB a month, free (public REST) | FIX's holdout to date and its forward read on the broad panel. Closed perps may stop being served, so collect continuously |
| 3 | Bybit premium-index klines, 1h, all perps, 2024-12 to now | about 50-100 MB, free | The premium-compression arm after switches (F07) and a broad-panel H-POS-5 |
| 4 | by1h extension to perps listed after mid-2026 (from round 2) | about 20-40 MB, free | L2-AGE forward on Bybit, NEWL-1 cross-checks, LIFE's young-coin holdouts |
| 5 | Bybit mark-price 1m klines for the 92 lake perps from 2026-11-07 (or the desk's ~25 coins only) | about 100-150 MB (about 30 MB for 25 coins), free; must not land raw in the lake (50 GB budget) | X01: whether the desk's exchange-side stops should trigger on last or mark price (wick stop-outs vs gap risk) |
| 6 | Bybit insurance-fund history | under 5 MB, free | X02: insurance-fund draws and ADL as stress markers (below the cut) |
| 7 | Historical instrument metadata before 2026-11 (tick, leverage, interval changes) (from round 2) | small; paid or unclear | TICK-1 and FIX on history instead of forward only |

Not downloads, but blocking: the H-LIVE1/2 and H-CONF1 logs stopped on 2026-12-04, and the GX recorder is not running (UNTESTED-2). Both are the user's call.

## 11. Below the cut, and forward-only ideas worth registering later

- **X01 mark vs last stop triggers.** The highest-value idea that needs data (gap 5): it would decide a live order parameter. Register it the day mark 1m data exist.
- **F07 premium compression after a switch** (gap 3), as a FIX arm.
- **C12 regime-transition calibration** and **C16 regime statements vs realised**: kept out because no decision changes, although the desk states the regime every cycle.
- **M16 / M17 expiry windows**: re-screen when flow_3s holds 20 or more Deribit Fridays (about May 2027).

## 12. Registered ids that overlap (read them with the blocks instead of new ids)

- **Desk forecasts:** H-SIGMA-1/2/3 (stop sigma spec gate, weekend coverage), H-NN10 (ML hourly vol), H-RVX-F (M2 vs M0), H-ACFR-F4, H-FPT-21 (FPT forward, 20/90), H-NNX-6 (backtest coverage), H-STOP1 (stop cap posterior), H-AI1/2 (decision layer), H-LIVE1/2 and H-CONF1 (stalled). DESKCAL avoids all of them.
- **Desk rules:** H-DESK-FG1 (funding guard) is the one rule audit already running; DCAL-1 covers the rest and cites it. H-TR-26 (R9 block on spec A) is the decision L2-R9 informs.
- **Execution:** H-LT2 (live pegged entries and stop exits), H-EXE1, H-WS10-2, H-WS05-13 (stop slip at 4 sigma). MIN-1 and TICK-1 do not repeat them.
- **Funding:** H-POS-5 (premium nowcast; IS contradicts, HO supports), H-FUNDR-F1/F2, FCAP-1..3 (running), STRANGE1 FS cells, H-GEO5, H-WS02-12.
- **Leads:** H-FWDREG-S3R, -OFI5, -F3B (registered forward reads); H-LIFE-1L (later read, same refresh as L2-XVD); H-AS1, H-F1, H-FPT-8, H-LIFE-2A/5/9 (the parents).
- **Liquidations and markouts:** H-OF3, H-OF7, H-LQ2-*, H-INTX-5, H-WS05-10/11, H-PART2. MIN-2 compares forced and voluntary flow, which none of them does.
- **Survivorship:** H-WMN-4 (notice event study, n 57), H-LIFE-6 (volume holds), H-WS02-10.

## 13. Registration notes for the desk

- **Ledger labels.** FIX and DESKCAL -> add to the FORECAST regex; FIX-C -> add to CARRY; DESK-BLK -> extend TREND_OVERLAY's 'DESK-FG' to 'DESK-(FG|BLK)'; LEADS2 -> add to FORECAST; LIFE, flow, adverse_selection, relative_value, execution and live_desk already map (FORECAST, FORECAST, MM, RV, TREND_OVERLAY, DECISION). A new **PROCESS** family (regex 'PROC') keeps process claims out of market Ns. A separate **EXECUTION** family for cost and execution ids (today split between TREND_OVERLAY, GEOMETRY and residual OTHER) would be cleaner, as round 2 said.
- **Ids.** One id per candidate; `tier3a: true/false` at the top level of every trading row (only FIX-4 is a trading row); null polarity in the title where 'supports' means 'no effect'.
- **Benchmarks (META2 rule 1).** FIX-4 states its excess over the T-bill in the success rule.
- **Gates.** FIX-4 runs only if D-FIX-0 finds at least 100 IS onsets. L2-XVD reads only with the notice refresh. TICK-1 and NEWL-1 read at their fixed counts.
- **Forward reads.** DESKCAL, PROC, L2-R9 Arm F and L2-XVD go into research/ledger/forward_reads.yaml with a liveness link. That adds 10 entries and about 0.5 expected false successes to the ledger's 5.4.
- **What was seen.** The NN coverage alarm strings, the BIASES.md blocked-outcome columns, round 1's realised yield, and coverage counts (section 2). No outcome for any candidate was computed.
- **Post hoc rule (META2 rule 2).** A lead found inside one of these blocks becomes a new block on new data.

## 14. Caveats

- **Priors are probably still optimistic** (META2: 2.6x after the divide-by-3), and the process cap of 0.10 is a guess. EIV is a ranking, not a calibrated forecast; the top six scores are within the noise of their inputs.
- **FIX's power is unknown** until D-FIX-0 counts onsets. The lake shows the rule only from 2025 and mostly on illiquid alts.
- **DESKCAL audits moving objects.** If the desk changes a model or rule mid-read, the read ends and a new id starts (principle 8). Pinned hashes enforce this.
- **Flow claims cover one regime** (November-December 2026, including Christmas) and rest on clean-holdout data only, with an internal split.
- **Survivor-conditioned Binance list** in L2-AGE: disclosed; it limits generalisation, not internal validity.
- **MDEs** are orders of magnitude from sample spans and overlap, not data variances.

## Appendix A. Global EIV ranking of the 25 candidates

| rank | id | programme | prior | V | F | L | EIV |
|---|---|---|---|---|---|---|---|
| 1 | DCAL-2 | DESKCAL | 0.150 | 2 | 0.85 | 1 | 0.275 |
| 2 | FIX-1 | FIX | 0.087 | 3 | 0.8 | 2 | 0.249 |
| 3 | DCAL-3 | DESKCAL | 0.100 | 2 | 0.85 | 2 | 0.210 |
| 4 | L2-MKH | LEADS-2 | 0.133 | 2 | 0.7 | 1 | 0.206 |
| 5 | L2-AGE | LEADS-2 | 0.117 | 2 | 0.75 | 1 | 0.196 |
| 6 | MIN-1 | MICRO | 0.087 | 2 | 0.85 | 2 | 0.188 |
| 7 | PROC-2 | PROC | 0.100 | 2 | 0.7 | 2 | 0.180 |
| 8 | DCAL-1 | DESKCAL | 0.045 | 3 | 0.85 | 3 | 0.175 |
| 9 | SURV-1 | SURV | 0.049 | 3 | 0.85 | 2 | 0.165 |
| 10 | PROC-1 | PROC | 0.100 | 2 | 0.6 | 2 | 0.160 |
| 11 | L2-XVD | LEADS-2 | 0.133 | 2 | 0.5 | 1 | 0.153 |
| 12 | L2-R9 | LEADS-2 | 0.049 | 3 | 0.7 | 2 | 0.143 |
| 13 | FIX-4 | FIX | 0.036 | 4 | 0.7 | 2 | 0.141 |
| 14 | PROC-3 | PROC | 0.100 | 2 | 0.6 | 1 | 0.140 |
| 15 | FIX-2 | FIX | 0.073 | 2 | 0.75 | 1 | 0.129 |
| 16 | TICK-1 | MICRO | 0.087 | 2 | 0.6 | 1 | 0.124 |
| 17 | DCAL-4 | DESKCAL | 0.100 | 2 | 0.5 | 1 | 0.120 |
| 18 | PROC-4 | PROC | 0.100 | 2 | 0.5 | 1 | 0.120 |
| 19 | FIX-3 | FIX | 0.049 | 2 | 0.8 | 2 | 0.118 |
| 20 | L2-XVS | LEADS-2 | 0.117 | 1 | 0.8 | 1 | 0.114 |
| 21 | SURV-3 | SURV | 0.049 | 2 | 0.8 | 1 | 0.098 |
| 22 | NEWL-1 | SURV | 0.087 | 2 | 0.4 | 1 | 0.090 |
| 23 | L2-OFIX | LEADS-2 | 0.087 | 1 | 0.75 | 1 | 0.085 |
| 24 | MIN-2 | MICRO | 0.087 | 1 | 0.75 | 1 | 0.085 |
| 25 | MIN-4 | MICRO | 0.073 | 1 | 0.85 | 1 | 0.082 |

## Appendix B. All 128 raw ideas and their screen

| raw | idea | screen | outcome or reason |
|---|---|---|---|
| L01 | R9 exits continue down (pooled, crash-day clusters) | KEEP | L2-R9 |
| L02 | OFI sign crossover between 3 s continuation and 5 min reversal | KEEP | L2-OFIX |
| L03 | TRUMPUSDT negative markouts, as a one-coin forward read | VAR | folded into L2-MKH (per-coin heterogeneity on new coins); one coin decides nothing |
| L04 | Age-conditioned vol and beta priors (LIFE-5, LIFE-9) | KEEP | L2-AGE |
| L05a | OKX/KuCoin notices raise Bybit perp delisting odds, forward | KEEP | L2-XVD |
| L05b | OKX/KuCoin notices raise Bybit spot delisting odds (new target) | KEEP | L2-XVS |
| L06 | TCAL quote model overstates 2024-26 spreads 1.6-2.2x | D | recalibration of a tool (D-TCAL-2), not a hypothesis |
| L07 | Post at the touch immediately rather than wait for a supportive book (H-F5) | DROP | already the rule in force (EXEC-V1C); live confirmation is H-LT2 |
| L08 | LIFE-1 refit at C = 1.0 (post hoc diagnostic) | DUP | H-LIFE-1L later read; a C = 1.0 forward variant would be a new id with no new data |
| L09 | Calm-cell shocks reverse (H-S3) | DUP | H-FWDREG-S3R |
| L10 | Spot-led perp flow, Part B (H-F3) | DUP | H-FWDREG-F3B |
| L11 | SURF 50/50 density pool at 1 d | DUP | LEADS-1 later read (2028-01-06) |
| L12 | Trend stretch -> left skew (COTR-2) | EXH | LEADS-1 TS1 tested on new assets: inconclusive |
| L13 | Binance taker imbalance -> funding regime (POSFAC lead, HO t 2.28, IS -1.43) | EXH | in-sample sign wrong; LEADS-1 dropped POS-3 |
| F01 | Funding-interval switch: realised 24 h cost vs the fixed-interval estimate | KEEP | FIX-1 |
| F02 | Funding-interval switch -> OI falls (deleveraging) | KEEP | FIX-2 |
| F03 | Funding-interval switch -> price against the payer | KEEP | FIX-3 |
| F04 | Funding-interval switch -> receive-side carry above the T-bill | KEEP | FIX-4 |
| F05 | Switch rule identification and source agreement (snapshots vs settlement spacing) | D | D-FIX-0 |
| F06 | After the back-switch, funding stays below the cap for 7 days | LOW | no decision uses it |
| F07 | Switch -> premium (last / index) compresses within 24 h | DATA | index 1h only for 18 symbols; needs premium-index klines (gap 3) |
| F08 | Prints at the 0.01 % clamp baseline carry no information | LOW | definitional (Bybit formula) |
| F09 | Running premium nowcasts the next print | DUP | H-POS-5 (IS contradicts, HO supports) |
| F10 | Funding-interval group (4 h vs 8 h) flags tail risk beyond turnover and age | LOW | conditioner beyond own history (TAILX-2 class); lost repeatedly today |
| F11 | OI dips at settlement times | POW | OI is 4-hourly |
| F12 | Deribit perp funding vs Bybit funding spread | EXH | XFUND |
| F13 | Cap-hit frequency predicts delisting | DUP | H-LIFE-1 has funding extremity |
| F14 | Perp-spot basis compresses into settlements | KEEP | MIN-4 |
| F15 | Variance around settlements on hourly-interval coins | EXH | E1; H-GEO4, STRANGE1 |
| F16 | Funding sign flips predict price reversal | EXH | FUNDR, POSFAC |
| F17 | Funding forecast x spot-hedged carry (C7 FUNDR-CARRY) | EXH | META2 departure: carry vs cash about 0 IS, negative HO |
| C01 | Avoid-rule block audit (blocked vs taken, counterfactual R) | KEEP | DCAL-1 |
| C02 | Conformal recalibration of the live NN bands | KEEP | DCAL-2 |
| C03 | Stop sigma conditionally biased by vol state (forward H-RL2) | KEEP | DCAL-3 |
| C04 | Bias ledger P(claim) calibration | KEEP | DCAL-4 |
| C05 | Live NN raw coverage test | VAR | descriptive table inside DCAL-2 (miscalibration already seen in its alarms) |
| C06 | FPT forward touch calibration | DUP | H-FPT-21 (20/90) |
| C07 | Claude's own quantiles vs the network | DUP | H-LIVE1/2 (feed stalled since 2026-12-04) |
| C08 | Field P(jump) calibration | DUP | H-WS05-6/7 |
| C09 | ML hourly vol forward | DUP | H-NN10 |
| C10 | Stop sigma spec comparison, weekend coverage | DUP | H-SIGMA-1/2/3 |
| C11 | Risk shadow M2 vs M0 | DUP | H-RVX-F |
| C12 | v0 regime transition-probability calibration | LOW | no decision would change |
| C13 | Tape whale-bucket delta predicts the next hour | EXH | 'X predicts Y' class; H-PART2 |
| C14 | xs_v4 live cross-section forecasts | DUP | XS forward reads (H-XS4) |
| C15 | 4-sigma stop cap posterior | DUP | H-STOP1 |
| C16 | Desk regime statements vs the realised regime | LOW | descriptive only |
| C17 | Risk engine sizing realises the intended R | LOW | deterministic; a unit test, not a hypothesis |
| C18 | Shadow-session scorecard vs paper book | DUP | H-AI1/H-AI2 |
| M01 | Minute-of-hour spread and shortfall profile | KEEP | MIN-1 |
| M02 | Liquidation-driven extreme OFI is less informed | KEEP | MIN-2 |
| M03 | Tick-size cuts on tick-bound books | KEEP | TICK-1 |
| M04 | Per-coin markout heterogeneity, persistent and predictable | KEEP | L2-MKH |
| M05 | flow_3s completeness vs activity (missing not at random) | D | D-MIC-0a |
| M06 | Liquidation stream completeness vs taker flow | D | D-MIC-0b |
| M07 | Spread widening at the settlement minute | DUP | H-LIQ-3 funding clock (contradicts) |
| M08 | 4h close crowding | EXH | H-LIQ-4 |
| M09 | Book resilience after sweeps | DUP | H-SCALE-3 |
| M10 | Microprice lean predicts the next 3 s mid | LOW | textbook; no decision |
| M11 | Wait for a supportive book before posting | DUP | H-F5 |
| M12 | Queue fill realism | DUP | H-SIM1, WKMMQ |
| M13 | Spot vs perp venue cost for long entries | LOW | the desk trades perps |
| M14 | Trade-size clustering at round lots | LOW | no decision |
| M15 | Permanent vs temporary impact of large prints | DUP | SCALE-2 impact model |
| M16 | Perp cost in the Deribit expiry TWAP window | POW | 7 Fridays in flow_3s |
| M17 | Perp cost in the CME BRR window | POW | few expiries in the window |
| M18 | Depth flicker / spoofing | LOW | no decision |
| M19 | Banded depth imbalance | EXH | H-F2 contradicts |
| M20 | Liquidity withdrawal precedes moves | DUP | H-AS2 |
| M21 | Order acknowledgement latency for the server | LOW | ops measurement |
| M22 | Decision-time data staleness | LOW | ops check (liveness) |
| M23 | Spot-perp lead-lag at 3 s | DUP | H-F3, H-MS6, FWDREG-F3B |
| M24 | Markouts of the desk's own live fills | POW | few live fills; H-LT2 |
| M25 | Within-hour taker-flow seasonality | EXH | E1 class, no payment |
| S01 | Post-notice exit move (survivorship cost) | KEEP | SURV-1 |
| S02 | Survivorship-corrected TRENDX broad Sharpe | D | D-SURV-2 |
| S03 | Pre-notice decay vs matched survivors | KEEP | SURV-3 |
| S04 | New-listing liquidity ramp | KEEP | NEWL-1 |
| S05 | Max-leverage cut precedes delisting | DUP | round 2 P21 forward idea (do not repeat) |
| S06 | Pre-market -> perp conversion convergence | DATA | no pre-market bars on disk |
| S07 | Maintenance windows -> spreads and gaps | LOW | most WMN maintenance rows are wallet suspensions |
| S08 | Deposit suspension -> cross-venue spot spread | DATA | no cross-venue spot history |
| S09 | Re-denomination (1000x) events | LOW | LIFE filters them |
| S10 | Untagged 'Selected Perpetual Contracts' batches | VAR | batch clustering inside SURV-1 |
| S11 | Delisting-hazard short | EXH | H-LIFE-4 gate closed; COMPB |
| S12 | Listing-day funding | EXH | H-LIFE-10 contradicts |
| S13 | Spot delisting -> perp delisting | DUP | H-LIFE-2B |
| X01 | Last-price vs mark-price stop triggers for the desk's exchange-side stops | DATA | needs mark 1m klines (gap 5) |
| X02 | Insurance fund and ADL events | DATA | needs the insurance-fund history (gap 6) |
| X03 | Index constituent changes | DATA | D-STRANGE1-DB |
| X04 | Price-band rule and spreads in extreme moves | LOW | no decision |
| X05 | Liquidations at leverage-implied levels | DUP | H-LQ2-* |
| X06 | Deribit settlement vs index TWAP check | LOW | descriptive; E3 closed |
| X07 | Deribit expiry pin | EXH | H-OPTW3-7 contradicts; H-GEOM-7 |
| X08 | Deribit liquidation prints | DUP | H-OPTMS-5 |
| X09 | Option block informedness | LOW | E5 class |
| X10 | TradFi perp reference switch at the US open | DUP | H-WKMM-4 |
| X11 | Bybit dated futures delivery convergence | DATA | no dated-futures bars; XG-17..19 blocked |
| X12 | Risk-limit tiers and leverage | LOW | no data history, no decision |
| X13 | XAUT option delivery price | DUP | H-GX-7 |
| X14 | Instrument max_qty / min_notional binding for small desk trades | LOW | deterministic check |
| P01 | Post hoc vs pre-registered forward reads | KEEP | PROC-1 |
| P02 | Ideation priors still optimistic | KEEP | PROC-2 |
| P03 | IS -> HO effect shrinkage | KEEP | PROC-3 |
| P04 | Registered power predicts inconclusive verdicts | KEEP | PROC-4 |
| P05 | Reproduce-before-reuse catch rate | LOW | few events |
| P06 | CORRECTION rows per programme | LOW | no test value |
| P07 | Holm vs Sidak decisions differ | LOW | definitional |
| P08 | Diary mistake entries predict later corrections | LOW | few events |
| P09 | EIV ranking vs outcomes (AUC) | VAR | secondary table inside PROC-2 |
| T01 | Roll-gap carry | DUP | round 2 M01 below the cut |
| T02 | COT release-day reaction | EXH | E1 |
| T03 | Triple witching | EXH | E1 |
| T04 | Month-end rebalancing | DUP | H-COMPA-F1 |
| T05 | Crash continuation in futures (R9 analogue) | VAR | Arm T of L2-R9 |
| T06 | ETF creations as a payment | DATA | C6, ~2 MB download |
| T07 | VIX settlement mechanics | DATA | no VIX futures |
| T08 | Macro release minute volatility | DUP | H-GEO3, H-WS04-4 |
| D01 | Straddle at real quotes, forward | DUP | H-OPTMS-6, svix_fwd |
| D02 | Option aggressor imbalance -> IV | EXH | E5 |
| D03 | Option OI demand pressure | DATA | no option OI history |
| D04 | Mark vs mid bias by tenor | DUP | H-OPTMS-1 flag, Tardis check |
| D05 | Expiry hedging flow in perps | DATA | no option OI history |
| N01 | GDELT tone -> vol | EXH | 'X beyond HAR' class |
| N02 | News -> markouts | DUP | H-WMN-10 |
| N03 | Fear & Greed -> anything | EXH | attention conditioners closed |
| N04 | Stablecoin supply -> flows | LAH | revisable source (DefiLlama) |
| N05 | LLM sentiment used historically | LAH | forward-only by construction |
