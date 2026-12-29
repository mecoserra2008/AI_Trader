# IDEATION-4 2026-12-29d: desk-number audits, survivor replications, per-coin traits (charter v3)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches the chosen programmes (docs/RESEARCH_PROTOCOL.md: register first, then test).

**Provenance.**
- Inputs read: CLAUDE.md; docs/RESEARCH_PROTOCOL.md; research/reports/meta3_2026-12-29.md (charter v3: kind caps, PS-1, TW-1, IP-1, AC-1) and meta2_2026-12-27.md (exhausted list); research/ideation/2026-12-29{,b,c}_candidates.md and their CSVs (no candidate repeated); research/PIPELINE.md at origin/main 9d62766, re-checked at 14ec034 before committing ('Done recently', the five survivors; MICRO finished in 367305a while this file was written); the reports of TAILX, FCAP, FIX, UNTESTED-2, OPTMS and EXEC-V1C; research/ledger/trials.yaml (family regexes); research/hypotheses.yaml and research/hypotheses_results.jsonl at origin/main (keyword search for every idea; latest verdicts of the closest ids).
- Live code read for the desk-number inventory: src/ai_trader/desk (xs, geometry, tape, snapshot, contract, challenge), src/ai_trader/risk (sigma, stop_posterior, edge_posterior, shadow_inputs), src/ai_trader/live (gates, players), src/ai_trader/execution/gate.py, src/ai_trader/agent (session, trend_sleeves), crates/at-risk (fees.rs, intent.rs, live.rs), scripts/decision_session.py, scripts/desk_snapshot.py, config/risk.yaml, config/fees.yaml, config/settings.yaml.
- **One light pilot** under the governor (`--mb 900 --slots light --threads 1 --name ideation4`): counts, date ranges and schemas only (section 2). Plus parquet schemas of three files and the key list of one recorded xs.json.
- **Seen before writing (META2 rule 8, disclosed):** the result rows of H-JD4 (IS mean p_jd 0.097 against a hit rate 0.142 under a 7-day cap), H-WS10-1..5, H-WS05-6..11b and -17, H-LQ2-4 / 4b, H-EXE1, H-WS14-8 (pooled release-hour coverage 0.45), H-W1, H-FPT-21, H-CH3D-2, H-POS-5; the state of data/models/risk/stop_cap.json (n 2 winners, applied cap 3.970); the funding block of one recorded xs.json token (n 270, window 89.7 days). No outcome statistic was computed for any candidate's target.
- Files: this report and `research/ideation/2026-12-29d_candidates_top20.csv` (one row per candidate; round 3's columns plus `comparator_live_code` and `decision_changed`).

## 0. Summary

- **Raw ideas screened: 97.** 20 survive and are fully specified in section 6. Seven descriptive or tool steps, D-TCAL-2 among them, are in section 7.

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| DUP | registered id, running programme, forward read, or a round 1-3 candidate | 30 |
| D | descriptive or tool step, not a hypothesis (section 7) | 9 |
| VAR | folded into a kept candidate as an arm | 10 |
| LOW | passes the screens, but no decision would use the answer, or no clean truth exists | 12 |
| DATA | needs data not on disk (section 10) | 6 |
| EXH | META2 / META3 exhausted or closed by a programme | 4 |
| FWD | forward-only or below the cut (section 11) | 4 |
| POW | underpowered on the data we have | 2 |

- **Four programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in round 3). '(uncapped)' uses analyst / 3 without the v3 kind caps.

| # | programme | what | primary | prior | candidates | prior sum | programme EIV | (uncapped) | expected strict survivors (prior sum / power-adjusted) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **GATEAUD** | Live gates and risk-engine parameters: the D3 jump gate, the stop-cap posterior, the same-bet rule, the stop tails, the p_tp input | AUD-D3: The live D3 jump gate's frozen threshold still marks excess jump risk outside its fit window: in post-fit minutes the gate calls elevated, the realise... | 0.183 | 6 | 0.97 | **1.15** | 1.17 | 0.97 / 0.56 |
| 2 | **COSTAUD** | Cost numbers inside sizing and E[R]: slippage per liquidity tier, TradFi slippage, peg quality per coin | AUD-SLIPT: The engine's flat 2 bp market-leg slippage under-costs mid- and illiquid-tier perps: measured on flow_3s at the tier notional, the mean taker exit cos... | 0.233 | 3 | 0.60 | **0.90** | 0.93 | 0.60 / 0.51 |
| 3 | **READAUD** | Numbers the desk prints every cycle: funding read-outs, the liquidation map, weekend factors, stop triggers, flags | AUD-FREAD: The desk's last-print funding run-rate overstates the holding cost of the funding states the desk talks about: when the last print sits in its trailin... | 0.183 | 6 | 0.92 | **0.85** | 0.93 | 0.92 / 0.64 |
| 4 | **REPL** | Today's survivors on venues, coin-times or days that did not produce them | REP-FIX5-BN: Replication of H-FIX-5 on Binance: after Binance shortens a perp's funding interval, the desk's run-rate formula (last print x new settlements per day... | 0.183 | 5 | 0.97 | **0.54** | 0.58 | 0.97 / 0.66 |

- **The top desk-number audits and the decision each changes:**
  - **AUD-SLIPT** (EIV 0.53): the engine charges every crypto exit 2 bp of slippage and budgets 25 / 60 bp of stop slip for mid / illiquid coins, but nobody has measured either off the majors. It sets per-tier slippage and stop budgets, and every net-R number for non-liquid coins.
  - **AUD-TFSLIP** (0.53): fees.yaml says outright that TradFi slippage is 'not yet measured'. It sets TradFi costs and the hours the desk enters stock perps.
  - **AUD-D3** (0.51): the live D3 jump gate refuses or widens entries with a threshold fitted on November. It decides whether the gate still marks excess risk in December, or must be refit.
  - **AUD-CAP** (0.41): the pinned stop-cap posterior learns only from winners, whose adverse excursion is cut off at the cap, so it is biased down (the lognormal fit can offset part of that; the size was never measured). It decides whether H-STOP1's update rule needs a censored estimator (a user decision).
  - **AUD-CORR** (0.38) and **AUD-FREAD** (0.35): the live 'same bet' rule, and the funding cost read-outs the desk quotes in carry ideas.
- **Recommended first three** (section 8): **GATEAUD** (live gates and engine parameters; light), **COSTAUD** (the round's highest single EIVs; heavy flow_3s, now free because MICRO finished in 367305a), and **READAUD** (light; it also runs the deterministic checks D-CELL-1 and D-XS-1, which may simply be bugs). REPL goes fourth: its decision value is low, said plainly.
- **Expected yield, honestly.** The 20 priors sum to **3.45** (mean 0.172), far above earlier rounds, because charter v3 prices audits at up to 0.30 and replications at up to 0.20. Those caps rest on one survivor each (META3: kinds with n <= 7 carry no rate). Many holdouts here are short, so a true claim often ends 'inconclusive'. Weighting each prior by the stated power to pass the strict rule gives **about 2.4**. **Read it as 1-3 strict survivors.** Several likely survivors are near-mechanical (AUD-SLIPT on the illiquid tier, AUD-CAP's drift, AUD-FREAD at the extremes). For those, the value is the decision, not new knowledge. There is no monetisation claim in the set. Under the stated priors, P(no survivor) = 0.02.
- **D-TCAL-2** is specified as a tool refit with a reproduction (section 7). It needs no prior and no family trial. Its new version applies to new reads only (principle 8).

## 1. Charter v3, and what it means for this screen

| v3 element | how this screen applies it |
|---|---|
| Kind caps: audit 0.30, replication 0.20, trait 0.15, mechanical 0.10, event 0.03, XS characteristic 0.02, post hoc lead 0.03, overlay 0.03, incremental conditioner 0.02 | Only the four high kinds are kept. Every prior = min(analyst / 3, cap). No candidate is an 'X beyond Y's history' forecast. The two forecasting replications (REP-TAILX-BN, REP-FCAP-BN) re-run a survivor's frozen model, and the two traits (TRT-WKND, TRT-JMP) are own-history persistence checks |
| PS-1 premise step | Every spec names its comparator by file:line. D-AUD-0 and D-REP-0 (section 7) reproduce each comparator from live code on at least 3 dates, count the mechanics (fit-window ends, tier membership, trigger counts, Binance cap hits, winners per year), run metric sanity checks (zero mu, zero spread, empty tiers) and take MDEs from pilots, all before registration |
| TW-1 tuning window | No candidate tunes a hyperparameter. Shrinkage weights, thresholds, grids and queue models are fixed a priori and listed in section 13 |
| IP-1 holdout power | Where HO power at a plausible effect is below 0.5, a later read is registered in the same block: AUD-D3 (Part C), AUD-CORR, AUD-NU, AUD-PTP, TRT-WKND, REP-FIX5-BN, REP-TAILX-BN, REP-FCAP-BN |
| RB-1 reproduce first | Each programme's run refuses to start until its D-0 reproduction exists with every check passed |
| AC-1 agent commits | This file was committed with a fetched base, commit-tree and gitguard (section 13 repeats the rule for the registrations) |
| Exhausted list | Not touched: no incremental conditioners, option monetisation, XS characteristics, spread-forecast models or bar-close claims. A22 (players words) is dropped because it has no clean truth, not because it is exhausted |

## 2. Data inventory delta (verified on disk, 2026-12-29)

Only items that are new against rounds 1-3, or that this round depends on.

| dataset | location | verified today (pilot counts) | consequence |
|---|---|---|---|
| Binance funding with interval | `data/research/relx/binance_funding` | 180 files, 722,967 prints, columns ts / calc_ts / interval_h / rate; first 2021-01-01 (median first 2025-02-13), last between 2025-06-19 (closed perps) and 2026-11-30. Interval changes: **117 shortenings on 68 perps (99 before 2026-07-01, 18 after)**, 98 lengthenings; shortenings by year 2022: 2, 2023: 1, 2024: 4, 2025: 46, 2026: 64 | REP-FIX5-BN has IS power and a thin HO; REP-FCAP-BN has a second venue |
| Binance 1h bars | `data/research/casclong/bn1h` | 180 perps, 2021-01-01..2026-12-19; **45 perps outside universe L with a first bar before 2024-12-01, 781,677 coin-hours before 2024-12** | REP-TAILX-BN's in-sample is coin-time TAILX never used |
| Binance 1m klines / 5m metrics | `data/research/relx/binance_klines_1m`, `binance_metrics_5m` | 180 perps each; 3.0 GB and 604 MB on disk (yearly files 2021-2026) | REP-RV4-XV needs no download; stream per symbol-year |
| D3 gate cache | `data/live/gates_cache` | 51 daily flow1m files 2026-11-07..12-28 (columns symbol, minute, close, n3), 23 symbols | AUD-D3 runs on the gate's own inputs, light |
| Recorded desk snapshots | `research/desk/<date>/<HHMM>/` | 762 xs.json and 762 tape.json, 2026-11-15 16:40 .. 2026-12-29 06:09; xs tokens carry funding (predicted, last, n, window_days, ann_pct_*) and regime (cell, bar_close) | AUD-FREAD's predicted-rate arm and D-CELL-1 compare against what the desk actually printed |
| flow_3s | lake | 52 linear and 52 spot day partitions; 20 spot symbols; the linear streams include 36 TradFi perps and about 200 MM-eligible crypto perps (config/settings.yaml:160-200) | AUD-TFSLIP and the mid / illiquid tiers of AUD-SLIPT are measurable |
| Lake bars | `bars/venue=bybit` | last-price freq 5m / 15m / 1h / 4h / 1d; 5m partitions 2020-2026; mark 1h from 2026-10-01 (92 symbols, round 3); index 1h 18 symbols from 2020 | AUD-PTP (5m paths), MEC-MARK (mark vs last), TRT-BASIS (index) |
| Paper book | `data/exec/paper_book/paper/ai/trades.jsonl` | 3 lines | Desk calibration from paper trades is impossible for now; AUD-CAP replays the rule on the stream instead |
| Option quotes | `data/research/tardis_deribit/quotes`, `data/research/deribit_rec/tob` | first-of-month Tardis days; recorder top of book from 2026-12-25 | D-TCAL-2 |

## 3. Method

- **Generation.** (i) A line-by-line inventory of every number the live desk, the risk engine and the paper session compute and act on (section 4). (ii) Each of today's five survivors (and the earlier survivor H-LQ2-4b, whose read-out the desk prints) against every venue, coin-time or day on disk that did not produce it. (iii) Quantities the risk engine pools that could be per-coin. (iv) Exchange mechanics with many post-cutoff events.
- **Screens, in order:** novelty against the registry (keyword search over all ids), MICRO's ids (MIN-1/2/4, TICK-1, L2-MKH, L2-OFIX are not touched; MICRO reported in 367305a), the forward-read ledger and rounds 1-3; the exhausted list; whether a measurable truth exists on disk; power; look-ahead; then prior and EIV.
- **Prior:** min(analyst / 3, v3 kind cap). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-3. Audits are framed so that a 'supports' is the finding that changes the live number. Where the check is two-sided (AUD-NU, AUD-PTP, AUD-RSF), the band is stated.
- **Statistics:** house rules (log returns, vol-standardised; day or episode clusters; split at 2026-07-01; Holm within a candidate's arms; Sidak / DSR at `ledger.n_trials(family)` as the harsh reading). Clean-only claims need both internal parts to pass (META3's strict rule). MDEs come from the pilot counts above or from published SEs of the parent ids, using the round-1 convention (one-sided 5 %, power 80 %, 2.49 x SE).

## 4. Inventory: numbers the desk, the risk engine and the paper session act on

Status: **KEEP** = candidate here; **DUP** = already being measured (id); **D** = deterministic check or tool step (section 7); **no truth** = no measurable truth on disk; **LOW** = no decision uses it.

| number | where (file:line) | acted on by | status |
|---|---|---|---|
| Taker / maker fees 5.5 / 2.0 bp (crypto), 2.75 / 0 (TradFi) | config/fees.yaml:16-21; crates/at-risk/src/fees.rs:21-36 | sizing, E[R], paper fills | D (D-FEE-1) |
| Market-leg slippage 2.0 bp (crypto) | config/fees.yaml:18; config/risk.yaml:34 | sizing, E[R], R accounting | KEEP AUD-SLIPT (mid / illiquid); liquid tier done (H-WS10-3, EXEC-V1C) |
| TradFi slippage 2.0 bp 'not yet measured' | config/fees.yaml:22 | sizing, E[R] | KEEP AUD-TFSLIP |
| Peg slip 1.3 bp, peg window 15 min | config/risk.yaml:26-29, :96-100; fees.rs:40-42 | paper fills, live entries, E[R] | DUP EXEC-V1C on v1c coins; KEEP TRT-PEG (per coin) |
| Tier stop slip 10 / 25 / 60 bp; tier caps 200 / 100 / 50 USD | config/risk.yaml:80-83; live.rs:9-11, :240-241 | live max loss (2 USD) | KEEP AUD-SLIPT arm; joint tail DUP H-WS05-17 |
| E[R] = p (|tp - e| - cost) / eff - (1 - p); min 0.10 live, > 0 paper | crates/at-risk/src/intent.rs:589-618; config/risk.yaml:12-16 | every entry | inputs audited below |
| p_tp: driftless b / (a + b); contract tolerance 0.10 | desk/contract.py:35, :49-50; agent/session.py:114-118 | live desk proposals' E[R] | KEEP AUD-PTP |
| p_tp: Kou + Hawkes MC, STOP_K 1.5 daily sigma, TP_R 3 | execution/gate.py:83-84, :546-555 | bracket intents (legacy trend_4h) | VAR in AUD-PTP; H-JD4 earlier |
| PRIOR_NET_R 0.10 (own-exit sleeves) | agent/trend_sleeves.py:78 | paper and live E[R] gate | DUP H-WS16-15 |
| PRIOR_EDGE trend_4h 0.03; edge posterior n0 30, sd 0.5 | agent/session.py:52; risk/edge_posterior.py:43-44 | legacy sleeve only | LOW |
| Funding in E[R]: none | FIX report; crates/at-risk/src/live.rs:284 (realised only) | E[R], sizing | D (D-ER-FUND; H-WS10-4 measured 0.037 R) |
| Stop = 4.0 x sigma_risk 4h, capped by stop_cap.json | agent/trend_sleeves.py:71, :238-239; config/risk.yaml:38 | every trend stop | cap rule KEEP AUD-CAP |
| Stop-cap posterior (winners only, 20 pseudo-trades, q90) | risk/stop_posterior.py:8-36, :58, :213-269 | stop distance, live placement check | KEEP AUD-CAP |
| Stop cap bounds [2.5, 6.0]; min 0.5 sigma | config/risk.yaml:37-42 | placement | policy |
| Risk sigma spec (robust_bc / loghar_cr), D1 switch | risk/sigma.py; settings risk_sigma | stops, sizing | DUP H-SIGMA-1..3, H-DCAL-3 |
| Student-t nu 1h 3.80, 4h 3.53, 1d 3.57 | config/settings.yaml:116; risk/sigma.py:31 | VaR, desk-t densities, tail reading of the 4 sigma prior | KEEP AUD-NU |
| Weekday factors Sat 0.6, Sun 0.85, Mon 1.3 | execution/gate.py:98; research/rules.yaml:2035-2040 | central sigma (expectations) | pooled DUP H-VM6 / H-NN7 / H-DS4; per coin KEEP TRT-WKND |
| D3 jump gate THRESHOLD 1.543; MIN_STOP_SIGMA 2 | live/gates.py:70, :83 | every live entry | KEEP AUD-D3 |
| D3 pool of 23, BTC proxy for others | live/gates.py:85-88 | live entries on other symbols | KEEP TRT-JMP |
| D2 release window -5..+30 min, stop >= 2 sigma | live/gates.py:1-8, :68-71 | live entries near CPI / NFP / FOMC | POW (forward read, section 11) |
| btc_beta: corr > 0.7 over 720 h, min_obs 300 | crates/at-risk/src/live.rs:643-662; config/risk.yaml:87-95 | same-bet limit, hedge refusal | KEEP AUD-CORR |
| Depth cap 10 % of 50 bp depth | config/risk.yaml:84-86 | live notional | LOW (never binds at USD 50-200) |
| stop_trigger_by MarkPrice | config/risk.yaml:101 | every live exchange stop | KEEP MEC-MARK |
| Funding annualised run-rate (last, 7d, predicted) | desk/xs.py:178-205 | carry / positioning ideas | post-switch DUP H-FIX-5; KEEP AUD-FREAD |
| Funding percentile '90 d' (n, window_days) | desk/xs.py:13, :189-203; FLAG_RULES :40-41 | attention flags | D (D-XS-1) |
| rs_sigma flags 2.0 / 2.5 | desk/xs.py:8, :37-39, :164 | geometry attention (N_GEO 20) | KEEP AUD-RSF |
| Basis flag 25 bp | desk/xs.py:43, :227, :347 | attention flags | KEEP TRT-BASIS |
| v0 cell (desk: 200-day window; gate: start-of-day) | desk/xs.py:256-260; execution/gate.py:10-13 | regime statements, R-MAP gates | D (D-CELL-1) |
| Estimated liquidation map (10 / 25 / 50x equal, mmr 0.5 %) | desk/geometry.py:39-40, :195-196 | geometry.md, challenge card | KEEP REP-LQ4F |
| R-FLOW-2 cluster minute (p99 of trailing 24 h, >= 3 prints) | desk/tape.py:105-106 | tape, D3 liquidation mark | DUP D-MIC-0b (MICRO), H-WS05-10 / 11 |
| Players pattern words (thresholds 2x, 1 %, 2 %, 0.90) | live/players.py:26-32, :137-178 | desk regime narrative | no truth (A22) |
| Challenge-card base rates and verdict | desk/challenge.py (challenge3d.v1) | advisory hold / tighten | DUP H-CH3D-2 (contradicts HO) |
| BTC field touch probabilities | desk/geometry.py docstring (live_nn line) | geometry.md | DUP H-FPT-21, H-DCAL-2 |
| Option half-spread model (OPTW2 rolling on the TCAL panel) | research/optw2/cost.py:99-117; svix/forward.py:49-60 | svix_fwd cost input | D (D-TCAL-2) |
| Risk-shadow inputs (K_M0 sigma, crowding mult, NNX-Q) | risk/shadow_inputs.py | shadow only | DUP H-RVX-F; shadow |

## 5. Screening results

- **DUP (30).** Most forecast numbers the desk shows are already audited forward (H-SIGMA-1..3, H-DCAL-2/3, H-FPT-21, H-RVX-F, H-WS16-15), and the liquid-coin cost numbers were measured (H-WS10-3, EXEC-V1C, H-WS05-17). MICRO owned minute-of-hour cost, tick changes, settlement basis, liquidation-stream completeness and per-coin OFI markouts (reported in 367305a: the top-of-hour bump is about 5 %, per-coin 30 s markouts persist with Spearman 0.77). LEADS-2 and FWDREG own the R9 and calm-shock leads.
- **D (9 raw, 7 steps).** Deterministic checks (the desk's 200-day regime cells, the funding percentile window, realised fees) and two tool changes whose sizes are already known (funding in E[R], the TCAL / OPTW2 quote model).
- **VAR (10).** Arms inside kept candidates: per-coin stop slip and peg vs taker on mid-tier coins (AUD-SLIPT), stress beta (AUD-CORR), the LQ3 refit mix (REP-LQ4F), TradFi sessions (AUD-TFSLIP), the jump-MC p_tp (AUD-PTP).
- **LOW (12).** No decision uses the answer (depth cap, margin, kill thresholds, legacy edge posterior), or there is no clean truth. The players words are the clearest case: every contract has two sides, account ratios count accounts and taker flow counts aggressors, so neither can say who 'opened'. The honest fix is wording, not a test (section 11).
- **DATA (6), EXH (4), FWD (4), POW (2).** OKX histories, minute underlying prices for TradFi, insurance fund and index data are not on disk. Per-coin 4h tails, tail asymmetry, carry levels and Deribit settlement effects are closed. The D2 release rule has no unused historical releases left (WS14-8 pooled both segments), so it becomes a forward read.

## 6. The programmes and their candidates (top 20, ranked by EIV inside each programme)

Global ranks are in Appendix A. Each block lists its primary first.

### 6.1 GATEAUD: Live gates and risk-engine parameters: the D3 jump gate, the stop-cap posterior, the same-bet rule, the stop tails, the p_tp input

Candidates: 6; summed EIV 1.99; prior sum 0.97; programme EIV 1.15 (1.17 uncapped); primary **AUD-D3**.

These are the numbers that decide whether a live entry is allowed and how far its stop sits. Each has a truth on disk: realised jumps after the gate's fit window, the stream replayed under the stop-cap rule, realised correlations and breach counts, realised first passage. All six are light, and none reads flow_3s (TRT-JMP reads flow_1m).

#### AUD-D3 (PRIMARY; rank 3; raw A01; kind: audit): The live D3 jump gate's frozen threshold still marks excess jump risk outside its fit window: in post-fit minutes the gate calls elevated, the realised 5m jump rate is at least THRESHOLD (1.543) times the gate's own no-excitation baseline mu

- **H0 / H1:** In gate-elevated 5m bins after the WS05 fit window, realised Lee-Mykland jumps / sum(mu) <= 1 (the elevated state marks no excess) / The elevated-state ratio has a one-sided 95 % lower bound above 1 and a point estimate >= 1.543 in both halves. Contradicts iff the upper 95 % bound is below 1.543 in both halves (the gate over-blocks). Calibration arm (descriptive): realised / predicted lambda in elevated bins within [0.67, 1.5].
- **Target:** Lee-Mykland 5m jumps, |r / f| / sigma_bv > 4.30, built exactly as the gate builds them (17 of 20 3 s candles per valid minute).
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/live/gates.py:83 (THRESHOLD = 1.5429, the WS05 hazard ratio 60 min after one cluster minute); :70 (MIN_STOP_SIGMA 2.0: elevated -> new live entries need a stop >= 2 sigma); :79-80 (liquidation kernel); :653 replay() (ratio and elevated flag point in time with the live formulas); crates/at-risk/src/live.rs:859 (the refusal message).
- **Horizon / universe:** 5 minutes (the gate's bin) / The 23-symbol D3 pool (gates.py:85).
- **Data path:** data/live/gates_cache/flow1m_<day>.parquet (the gate's own 1m cache: 51 files 2026-11-07..12-28, 23 symbols); lake liquidations; data/research/news/events/events.parquet (pre-published release schedule).
- **Test and inference:** Pooled ratio estimator sum(jumps) / sum(mu) in elevated and in non-elevated bins (the H-WS05-11b estimator); bootstrap by episode-day, 2000 draws; one-sided.
- **Segments or internal split:** Clean holdout, post-fit only. The fit-window end is read from data/research/ws05/hawkes_fits.json in the premise step (the code refuses if any post-fit day precedes it). Post-fit days split in halves (Part A / Part B); supports only if both pass. Part C (IP-1 later read): the first 30 days from 2027-01-01, frozen code, registered with the block.
- **Family (ledger):** label jumps -> FORECAST.
- **Cost break-even:** n/a (gate calibration; the cost of a false 'elevated' is a refused or widened live entry).
- **Prior (charter v3):** analyst 0.55 / 3 = 0.183, cap 'desk-number audit' 0.30 -> **0.183**. V 3, F 0.85, L 2 -> EIV **0.507**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** From H-WS05-11b's published CI (ratio 1.257 [1.008, 1.559], 639 episodes over about three weeks): ln-ratio SE about 0.11; per half about 0.15, so MDE ln ratio about 0.37 (ratio about 1.45 against 1) at 80 % power. The point-estimate condition (>= 1.543) has power about 0.8 only if the true elevated ratio is about 1.9 or more.
- **Look-ahead risks:** replay() is point in time; mu uses the expanding mean vbar; the liquidation p99 is trailing 24 h; releases come from the pre-published schedule; the fit file's as_of must precede Part A.
- **Novelty (closest ids):** H-WS05-10 / -11 / -11b (fitted and read on the November pool, the fit data); the diary 'D2/D3 live gates' replay (cost on November data only); H-WS05-8 (Hawkes beats the field P(jump)); H-WS05-6 (field P(jump) contradicts, which is why D3 replaced it). No out-of-fit check of the live gate exists.
- **Decision it changes:** Keep D3 and THRESHOLD as they are (supports), or refit D3 on a rolling window or retire it (contradicts: it then refuses or widens live entries for no measured excess risk).
- **What a null teaches:** The Hawkes excitation fitted on November does not transfer to December; the live gate costs entries without protection and needs a rolling refit.

#### AUD-CAP (secondary; rank 4; raw A04; kind: audit): The pinned stop-cap posterior (H-STOP1) is biased down by truncation (it learns only from winners, whose MAE is cut off at the cap): replayed on the spec A stream, it falls below 3.5 sigma within 150 closed winners while the winners' MAE under the widest admissible stop keeps a 90 % quantile of at least 4 sigma

- **H0 / H1:** After 150 replayed winners the applied cap is >= 3.5 sigma, or the gap between the wide-stop truth q90 and the applied cap is < 0.5 sigma / Applied cap < 3.5 sigma at 150 winners AND truth q90 - applied cap >= 0.5 sigma, in both segments (HO: at the winners available, with the drift per 10 winners).
- **Target:** The applied-cap path from stop_posterior.compute() run weekly (Monday 00:00 UTC) on the winners closed so far, when every trade's stop is the cap in force (stop_k = min(4.0, cap x 0.99)); truth = q90 of MAE / sigma of the winners when the same entries are walked with stop_k = 6.0 (the hard upper bound).
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/risk/stop_posterior.py:8-12 (data = closed WINNING trades only, MAE in per-bar sigmas), :33-36 (its own known-limitation note: winners' MAE is truncated at the cap), :58 (20 pseudo-trades), :213-229 (closed_winners: r_multiple > 0), :257-269 (compute -> applied_cap_sigma); config/risk.yaml:38 (prior 4.0), :42 (bounds [2.5, 6.0]); src/ai_trader/agent/trend_sleeves.py:71 and :238-239 (stop = min(STOP_K, cap x 0.99)); state data/models/risk/stop_cap.json (n 2, applied 3.970, effective 2026-12-28).
- **Horizon / universe:** Trade life (spec A holds a median of about 6.7 days) / Universe L (trend_sleeves.py UNIVERSE_L, 23 perps); the unconstrained spec A stream (trend_sleeves.walk, :313), costs as H-WS16-15.
- **Data path:** Lake 1h / 4h bars (Lake.read_asof); sigma_risk_next from ai_trader.risk.sigma.
- **Test and inference:** Deterministic replay of the pinned rule; uncertainty from a stationary bootstrap of entry weeks (2000 draws): P(cap < 3.5 at 150 winners) and a bootstrap CI for the truth q90.
- **Segments or internal split:** IS: entries 2022-01-01..2026-06-30, replay starting from the 4.0 prior. HO: entries 2026-07-01..2026-12-28, replay restarted from the prior (report the winner count, the statistic at the winners available and the drift per 10 winners).
- **Family (ledger):** label DESKAUD -> add to FORECAST (as DESKCAL and FIX).
- **Cost break-even:** n/a (risk parameter).
- **Prior (charter v3):** analyst 0.65 / 3 = 0.217, cap 'desk-number audit' 0.30 -> **0.217**. V 2, F 0.85, L 2 -> EIV **0.409**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** Mostly not a sampling claim: the update is deterministic given the winners, but the lognormal fit can extrapolate above the cap when winners' MAE is widely spread, so the direction is not guaranteed. Power is whether a segment has 150 winners: IS certainly; HO probably 60-120 (the premise step counts spec A trades per year on L).
- **Look-ahead risks:** Only winners closed before each Monday enter (the pinned schedule); sigma per bar is the intent's at entry; the 6-sigma walk is a counterfactual on the same bars and never feeds the cap.
- **Novelty (closest ids):** H-STOP1 (registered, no result row; its own note says the posterior 'can drift down more easily than up' but the size was never measured); H-TAILX-1 (the pooled 4 sigma prior stays at 4h); H-DCAL-3 (stop-sigma bias, forward).
- **Decision it changes:** Replace the winners-only update with a censored estimator over all closed trades (MAE censored at the stop) before the paper book has enough winners to move the cap. The cap sets every trend stop and the live placement check. A user decision: H-STOP1 is user-pinned.
- **What a null teaches:** The truncation note is harmless at realistic sample sizes; the pinned posterior can stay as it is.

#### AUD-CORR (secondary; rank 5; raw A03; kind: audit): The live 'same bet' rule (30-day 1h correlation to BTC > 0.7 = btc_beta) misses stress co-movers: of crypto perps it classes outside btc_beta, at least 30 % move with BTC above 0.7 in the next 30 days' stress hours

- **H0 / H1:** Share of non-btc_beta symbol-origins whose next-720 h stress-hour correlation to BTC exceeds 0.7 is < 0.30 / Share >= 0.30 with a one-sided 95 % lower bound > 0.15, in both segments. Secondary: the co-stop rate (symbol falls > 2 sigma_1h in a BTC > 2 sigma_1h down hour) of non-btc_beta symbols is at least 0.5 of btc_beta symbols' rate.
- **Target:** Correlation of 1h log returns to BTC over the next 720 h restricted to stress hours (|BTC 1h return| in its trailing-90-day top decile).
- **Comparator (live code, reproduced in the premise step before registering):** crates/at-risk/src/live.rs:643-662 (clusters_of: btc_beta when corr > threshold, BTC itself, or unknown; correlated(): two symbols sharing a cluster are the same bet); config/risk.yaml:87-95 (threshold 0.7, freq 1h, window_hours 720, min_obs 300, cache_hours 6); :67 (max_same_direction 2).
- **Horizon / universe:** Next 720 h after each weekly origin / Lake crypto perps with >= 720 h of history at the origin (TradFi and SPYUSDT excluded).
- **Data path:** Lake 1h last bars (92 perps).
- **Test and inference:** Share with month-clustered SE, one-sided; secondary paired co-stop rates, day-clustered.
- **Segments or internal split:** IS: weekly origins 2021-01..2026-05 (outcome windows end before 2026-07-01). HO: origins 2026-07-01..2026-11-28 (about 21). HO power is low, so a later read (origins 2027-01..2027-06) is registered with the block (IP-1).
- **Family (ledger):** label DESKAUD -> FORECAST.
- **Cost break-even:** n/a (live risk limit).
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'desk-number audit' 0.30 -> **0.200**. V 2, F 0.90, L 1 -> EIV **0.380**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** About 50-70 perps x 280 weekly origins IS, month-clustered: share SE about 0.03, MDE about 0.08. HO 21 origins: SE about 0.09 (underpowered; IP-1).
- **Look-ahead risks:** The origin correlation uses hours <= origin with the live min_obs rule; outcome hours are strictly after; stress hours use BTC's trailing decile; the lake list is survivors (disclosed).
- **Novelty (closest ids):** H-WS05-17 (joint tail under the live limits: supports, no pair co-stop above 6 USD), H-TAILX-3 (joint tails are what a t-copula with trailing correlation implies), H-WS05-12 (co-jumps). None audits the live cluster rule's classification.
- **Decision it changes:** Tighten the live same-bet rule (stress correlation, a lower threshold or a longer window) or keep it. It drives the hedge refusal and the same-direction limit.
- **What a null teaches:** The 30-day 0.7 rule sorts stress co-movers well enough; no change.

#### AUD-NU (secondary; rank 9; raw A06; kind: audit): The frozen Student-t tails behind the house stop sigma (nu 4h 3.53, 1d 3.57) misprice the 4 sigma breach rate by 25 % or more in the clean holdout

- **H0 / H1:** Observed / implied 4 sigma breach-rate ratio lies within [0.8, 1.25] / The 90 % CI of the ratio lies entirely outside [0.8, 1.25] at 4h (primary) or 1d (Holm over the two).
- **Target:** Count of bars with |ln(C_t / C_t-1)| > k sigma_risk (k = 3, 4, 5; primary 4) against the implied count sum P(|T_nu| > k / s_nu) for a unit-variance t.
- **Comparator (live code, reproduced in the premise step before registering):** config/settings.yaml:116 (nu {1h 3.80, 4h 3.53, 1d 3.57}); src/ai_trader/risk/sigma.py:31 (Student-t innovations per horizon, WS04 R-WS04-2); the spec in force per bar (risk.sigma.spec_in_force).
- **Horizon / universe:** 4h and 1d bars / Universe L.
- **Data path:** Lake 4h / 1d bars; sigma via ai_trader.risk.sigma.sigma_risk (the call TAILX reproduced exactly, D-TAILX-0).
- **Test and inference:** Ratio with a block bootstrap by UTC day (common shocks), 2000 draws.
- **Segments or internal split:** Primary HO 2026-07-01..2026-12-28. IS is WS04's fit period: reported as an in-fit reproduction, not evidence. Later read 2027-01-01..2027-06-30 registered with the block (HO power < 0.5 at +-25 %; IP-1).
- **Family (ledger):** label DESKAUD -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (charter v3):** analyst 0.35 / 3 = 0.117, cap 'desk-number audit' 0.30 -> **0.117**. V 2, F 0.90, L 2 -> EIV **0.251**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** Implied 4 sigma rate at 4h about 0.5 %; HO about 24,000 bars, about 120 implied breaches, about 40 effective day clusters: ln-ratio SE about 0.16, MDE about 0.40 (ratio 1.5). Power at +-25 % about 0.3.
- **Look-ahead risks:** The forecast for bar b is made at the close of b-1 (TAILX's logged mistake); nu is frozen (no refit); the spec switch follows spec_in_force(as_of).
- **Novelty (closest ids):** H-TAILX-1 (per-coin vs pooled at 1h; 4h and 1d null), H-SIGMA-1/2 (forward 1h VaR 1 % hits), H-DCAL-3 (stop-sigma bias by vol state, forward), WS04 R-WS04-2 (the fit). None scores the frozen 4h / 1d nu on post-fit bars.
- **Decision it changes:** Refit nu (and the tail-risk reading of the 4 sigma prior and the desk-t densities) or keep it.
- **What a null teaches:** The frozen tails hold at 4h and 1d; the stop-risk reading stands.

#### TRT-JMP (secondary; rank 10; raw A42; kind: trait): Per-coin 5m jump intensity relative to BTC is a stable trait on perps outside the D3 pool, so the gate's BTC proxy under-protects high-jump coins

- **H0 / H1:** Spearman (Part A vs Part B) of per-coin ln(jump rate / BTC jump rate over the same minutes) < 0.5 / Spearman >= 0.5 with a one-sided 90 % lower bound > 0.3, AND the Part A top tercile's Part B jump rate >= 1.5 x BTC's.
- **Target:** Lee-Mykland 5m jumps per coin (the gate's definition), from 1m closes.
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/live/gates.py:85-88 (POOL of 23; PROXY = BTCUSDT: any other symbol gets BTC's self-excitation and release terms plus its own liquidation term; docstring 'Coverage').
- **Horizon / universe:** 5 minutes / Non-pool linear crypto perps in flow_1m with the gate's coverage rule and >= 30 jumps per part.
- **Data path:** data/lake/flow_1m linear (rollup of flow_3s), 2026-11-07..12-28.
- **Test and inference:** Spearman with a coin bootstrap; one-sided.
- **Segments or internal split:** Clean holdout only: Part A 2026-11-07..12-02, Part B 12-03..12-28; supports only if both conditions hold.
- **Family (ledger):** label jumps -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (charter v3):** analyst 0.55 / 3 = 0.183, cap 'persistent per-asset trait' 0.15 -> **0.150**. V 2, F 0.75, L 1 -> EIV **0.245**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** About 150-200 coins: Spearman SE about 0.07, so the 0.3 lower-bound check has power about 0.85 at a true 0.5.
- **Look-ahead risks:** The hour-of-day factor f and sigma_bv come from past days only (gate code); Part A traits, Part B outcomes.
- **Novelty (closest ids):** H-WS05-12 (co-jumps; BTC excites alts), H-TAILX-1 (the 1h tail rate is a coin trait); the D3 coverage choice was never tested.
- **Decision it changes:** Widen the D3 pool, or scale the proxy state per coin, for live entries on non-pool symbols.
- **What a null teaches:** Outside the pool, a coin's jump intensity is BTC's plus noise; the proxy is adequate.

#### AUD-PTP (secondary; rank 13; raw A05; kind: audit): The driftless first-passage p_tp the live desk must use (desk.contract, R-BUDGET-1) is miscalibrated in the large by 0.02 or more for desk-style brackets

- **H0 / H1:** |mean(realised P(target first) - p_tp)| < 0.02 pooled over the bracket grid / The pooled 90 % CI of mean(y - p_tp) lies outside [-0.02, 0.02]; per-cell results Holm-adjusted over 9 cells. Secondary: the same for gate.py's jump-MC p_null.
- **Target:** Realised first passage (target before stop) on 5m last-price bars, worst-case ordering (stop first when both fall in one bar); paths open at 8 weeks get the driftless odds (gate.py's rule).
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/desk/contract.py:35 (P_TP_TOL 0.10), :49-50 (p_tp_driftless, gambler's ruin in log space), :330-335 (warning); src/ai_trader/agent/session.py:114-118 (p_first = b / (a + b)); crates/at-risk/src/intent.rs:605-607 (engine E[R] = p (|tp - e| - cost) / eff - (1 - p)); src/ai_trader/execution/gate.py:546-555 (jump-MC p_null, secondary).
- **Horizon / universe:** Up to 8 weeks (no time barrier, as gate.py SIM_BARS) / Universe L; daily 00:00 UTC origins, both sides; grid stop k in {1.5, 2.5, 4} sigma_4h x target m in {1.5, 2, 3} R.
- **Data path:** Lake 5m last bars (2020-2026; symbol coverage counted in D-AUD-0); 4h sigma via ai_trader.risk.sigma.
- **Test and inference:** mean(y - p) by cell, day-clustered SE; pooled primary with equal cell weights.
- **Segments or internal split:** IS origins 2021-01..2026-04 (8-week purge before the cut, outcomes assigned by origin). HO origins 2026-07-01..2026-10-31. HO is underpowered for 0.02: later read registered (IP-1).
- **Family (ledger):** label DESKAUD -> FORECAST.
- **Cost break-even:** n/a (input of the live E[R] gate).
- **Prior (charter v3):** analyst 0.30 / 3 = 0.100, cap 'desk-number audit' 0.30 -> **0.100**. V 2, F 0.80, L 2 -> EIV **0.200**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** IS about 23 x 2,000 origin-days x 2 sides per cell; day-clustered SE of mean(y - p) about 0.01 per cell (MDE about 0.025), about 0.006 pooled. HO about 120 days: SE about 0.035.
- **Look-ahead risks:** Sigma from bars <= origin; brackets fixed at the origin; worst-case 5m ordering; the purge at the cut.
- **Novelty (closest ids):** H-JD4 (jump MC vs Gaussian MC Brier with a 7-day cap: JD better; seen: its IS mean p_jd 0.097 against a hit rate 0.142 under that cap); the contract's 0.10 tolerance was never measured.
- **Decision it changes:** Keep the driftless p_tp as the desk default (and the 0.10 tolerance), or replace it in the live E[R] gate with the jump-MC value or a calibrated table.
- **What a null teaches:** First passage in log price is martingale-like at desk bracket scales; the live E[R] gate's p_tp input is right.

### 6.2 COSTAUD: Cost numbers inside sizing and E[R]: slippage per liquidity tier, TradFi slippage, peg quality per coin

Candidates: 3; summed EIV 1.27; prior sum 0.60; programme EIV 0.90 (0.93 uncapped); primary **AUD-SLIPT**.

The cost numbers inside sizing and E[R] were measured only on the majors (H-WS10-3, EXEC-V1C). The live tiers also allow mid and illiquid coins, and fees.yaml itself says TradFi slippage was never measured. One flow_3s reconstruction pass (touch, depth bands, trades) serves all three candidates. It is heavy, so it runs as the only flow_3s job.

#### AUD-SLIPT (PRIMARY; rank 1; raw A07; kind: audit): The engine's flat 2 bp market-leg slippage under-costs mid- and illiquid-tier perps: measured on flow_3s at the tier notional, the mean taker exit cost beyond the mid exceeds 2.0 bp, and the tier stop-slip budgets (25 / 60 bp) are checked at p99

- **H0 / H1:** For mid- and illiquid-tier symbol-days, mean taker slip at the tier notional <= 2.0 bp / Mean taker slip > 2.0 bp (one-sided 95 % lower bound) in at least one of the two tiers (Holm over 2). Secondaries with their own verdicts: stop-market slip p99 vs the tier's stop_slip_bps; pegged-entry slip vs 1.3 bp per tier.
- **Target:** slip_bp = 1e4 ln(fill / mid) signed against the trade. Taker: USD 100 (mid tier) / 50 (illiquid) sent 1 s after the decision, walking the book's depth bands. Stop: trigger = first 3 s candle trading at or through the level; fill = exit-side touch one candle later plus walk (the H-WS10-3 method).
- **Comparator (live code, reproduced in the premise step before registering):** config/fees.yaml:18 (crypto slippage_bps 2.0 per market leg); crates/at-risk/src/fees.rs:28-31 (exit_bps = taker + slippage); crates/at-risk/src/intent.rs:589-604 (cost, eff, cost_r); config/risk.yaml:80-83 (tiers: max_spread 3 / 10 / 30 bp, stop_slip 10 / 25 / 60 bp, caps 200 / 100 / 50 USD); crates/at-risk/src/live.rs:9-11 (max_loss uses taker + tier.stop_slip_bps) and :240-241 (tier_for).
- **Horizon / universe:** 1 s to fill (taker); trigger to fill (stop) / Linear crypto perps in flow_3s (about 200 collected), classed daily by the live tier rule from the previous UTC day's trade-notional rank among collected crypto perps and median spread (rank <= 50 among collected approximates the venue rank: disclosed); decision times every 15 min; stops at 1, 2 and 4 sigma_1h from random entries.
- **Data path:** data/lake/flow_3s linear (book_cov, spread, depth bands, trades), chunked by day and 40-symbol groups.
- **Test and inference:** Per tier, mean with a day-clustered bootstrap CI (2000); one-sided against 2.0 bp; p99 with a bootstrap CI.
- **Segments or internal split:** Clean holdout only: Part A 2026-11-07..12-02, Part B 12-03..12-28; supports only if both parts pass.
- **Family (ledger):** label DESKAUD -> FORECAST.
- **Cost break-even:** The claim is the cost itself: every bp above 2.0 on the exit leg lowers net R by bp / stop distance.
- **Prior (charter v3):** analyst 0.70 / 3 = 0.233, cap 'desk-number audit' 0.30 -> **0.233**. V 3, F 0.70, L 2 -> EIV **0.529**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** Per tier about 30-150 perps x 26 days per part; H-WS10-3's per-symbol stop-slip CIs were about +-0.15 bp on the majors, so tier-level MDE about 0.3-0.5 bp on the mean. The p99 arm needs >= 2,000 triggers per tier per part (counted in D-AUD-0).
- **Look-ahead risks:** Tier from the previous day's data (point in time); collector gaps excluded and counted; reader asof-v2 (LAKE-TIEBREAK).
- **Novelty (closest ids):** H-WS10-3 (5 liquid PART perps: supports, the flat numbers are conservative there), H-WS05-17 (joint tail under the limits: supports), EXEC-V1C (2 bp overstates the half-spread on the v1c coins), H-WS10-1 (impact share: contradicts). Nothing measured on the tiers the live rules also allow.
- **Decision it changes:** Per-tier slippage in fees.yaml (symbol overrides) and per-tier stop_slip_bps in live_small; every net-R number for non-liquid coins and the server package's cost table.
- **What a null teaches:** 2 bp and the tier budgets are conservative off the majors too; the cost model stays flat.

#### AUD-TFSLIP (secondary; rank 2; raw A08; kind: audit): TradFi perps cost more than the 2.0 bp slippage the engine assumes for them ('not yet measured', fees.yaml): outside US cash hours the mean taker exit cost beyond the mid at USD 100 exceeds 2.0 bp

- **H0 / H1:** Mean taker slip at USD 100 <= 2.0 bp in US-closed weekday hours and in the weekend / Mean > 2.0 bp (one-sided 95 % lower bound) in either off-hours session (Holm over 2). US cash and extended hours reported as their own rows (expected <= 2.0). Secondary: stop-slip p99 vs the mid-tier budget.
- **Target:** As AUD-SLIPT (taker slip at USD 100), by session: US cash (exchange calendar, DST-aware), extended, closed weekday, weekend (research.calendar tradfi_weekend).
- **Comparator (live code, reproduced in the premise step before registering):** config/fees.yaml:19-22 (tradfi maker 0.0, taker 2.75, slippage_bps 2.0 'not yet measured for TradFi books; kept at the crypto value'); crates/at-risk/src/fees.rs:21-31 (entry / exit legs) and :90-103 (class resolution).
- **Horizon / universe:** 1 s to fill / The 36 TradFi perps in flow_3s (config/settings.yaml:171-178).
- **Data path:** data/lake/flow_3s linear (36 symbols only); research.calendar.
- **Test and inference:** Per session, mean with a day-clustered (weekend-clustered for weekends) bootstrap CI; Holm over sessions.
- **Segments or internal split:** Clean holdout only: Part A / Part B as AUD-SLIPT; both must pass.
- **Family (ledger):** label DESKAUD -> FORECAST.
- **Cost break-even:** As AUD-SLIPT.
- **Prior (charter v3):** analyst 0.65 / 3 = 0.217, cap 'desk-number audit' 0.30 -> **0.217**. V 3, F 0.75, L 2 -> EIV **0.528**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** 36 symbols x 26 days per part: weekday sessions day-clustered SE about 0.2-0.4 bp; weekends about 4 per part, MDE about 1.5-2 bp (the weekend arm is weak).
- **Look-ahead risks:** As AUD-SLIPT; session labels from the exchange calendar known in advance; holiday sessions flagged.
- **Novelty (closest ids):** H-XT-* (Bybit TradFi vs BlackBull CFDs: a data failure), the NVDA / oil MM sessions (maker side), the altwk 12-18 ticker snapshot spread model (one snapshot). No taker-cost measurement on TradFi books.
- **Decision it changes:** TradFi slippage in fees.yaml (per session or per symbol); the hours the desk enters TradFi perps (stock expansion via Bybit perps); weekend MM vs directional calls on TradFi.
- **What a null teaches:** TradFi books are as cheap as the crypto majors at our size, even off-hours.

#### TRT-PEG (secondary; rank 12; raw T03; kind: trait): Per-coin pegged-entry quality is a stable trait: the 15-minute fill rate of a PostOnly peg at the touch persists from Part A to Part B across collected perps

- **H0 / H1:** Spearman (Part A vs Part B) of the per-coin 15-minute fill rate < 0.5 / Spearman >= 0.5 with a one-sided 90 % lower bound > 0.3. Secondary: persistence of the 5-minute markout of filled pegs.
- **Target:** Per coin, share of simulated PostOnly pegs (both sides at each 4h close, re-pegged every 3 s, pessimistic queue: only trades at or through our price after the queue ahead advance us) filled within 15 min.
- **Comparator (live code, reproduced in the premise step before registering):** config/risk.yaml:96-100 (live entry PostOnly, window_min 15, slip_bps 1.3) and :26-29 (paper_entry pegged_limit, slip 1.3); crates/at-risk/src/fees.rs:40-42 (round_trip_frac_pegged); src/ai_trader/agent/trend_sleeves.py:73-74 (PEG_WINDOW_MIN 15, PEG_THROUGH_BPS 1.0).
- **Horizon / universe:** 15 minutes (fill), 5 minutes (markout) / Collected linear crypto perps with >= 60 simulated pegs per part.
- **Data path:** data/lake/flow_3s linear (the reconstruction pass shared with AUD-SLIPT).
- **Test and inference:** Spearman with a coin bootstrap; one-sided.
- **Segments or internal split:** Clean holdout only: Part A / Part B.
- **Family (ledger):** label execution -> TREND_OVERLAY (as H-EXE1).
- **Cost break-even:** n/a.
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'persistent per-asset trait' 0.15 -> **0.150**. V 2, F 0.65, L 1 -> EIV **0.215**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** About 150-200 coins x about 300 pegs per coin per part: per-coin fill-rate SE about 0.03; Spearman SE about 0.07.
- **Look-ahead risks:** Queue model fixed before reading; Part A traits, Part B outcomes.
- **Novelty (closest ids):** EXEC-V1C (pooled on the v1c coins: 90 % filled at 5 min, 98 % at 60 min; the paper model is 0.3 bp optimistic on the mean), H-EXE1, H-WS10-2 (5 majors), L2-MKH (per-coin 30 s markouts after OFI events persist Nov -> Dec, Spearman 0.77, MICRO 367305a: a different event, but it makes a per-coin execution trait more plausible).
- **Decision it changes:** A per-coin peg window and taker-chase time (15 min fixed now) for live and paper entries.
- **What a null teaches:** One peg rule fits every coin.

### 6.3 READAUD: Numbers the desk prints every cycle: funding read-outs, the liquidation map, weekend factors, stop triggers, flags

Candidates: 6; summed EIV 1.50; prior sum 0.92; programme EIV 0.85 (0.93 uncapped); primary **AUD-FREAD**.

These are numbers the desk prints every cycle and quotes in proposals. Their truth is cheap: realised funding, recorded liquidations, realised weekend volatility, mark and last bars. The block also carries the deterministic checks D-CELL-1 and D-XS-1 (section 7).

#### AUD-FREAD (PRIMARY; rank 6; raw A25; kind: audit): The desk's last-print funding run-rate overstates the holding cost of the funding states the desk talks about: when the last print sits in its trailing-90-day top or bottom decile, the next 7 days' realised funding is at most 0.8 of what the run-rate implies, outside interval switches

- **H0 / H1:** Median signed ln(realised next-7d funding / run-rate-implied 7d funding) >= -0.22 for decile-extreme origins / Median < -0.22 (the read-out overstates by >= 25 %), one-sided, in both segments. Secondaries (Holm over the set): the 7d-mean run-rate (ann_pct_7d) on the same origins; the 24 h horizon; the ticker's predicted rate against the next settled rate by time-to-settlement (snapshot arm).
- **Target:** Signed sum of settled funding over (t, t + 7 d] (and 24 h) for the paying side, against ann_pct_last / 365 x 7 (and ann_pct_7d).
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/desk/xs.py:178-181 (annualise = rate x 24 / interval_h x 365), :184-205 (funding_stats: predicted, last, mean_7d, ann_pct_last / _7d / _predicted), :40-41 (FLAG_RULES funding_pct_hi / lo).
- **Horizon / universe:** 24 h and 7 d / altwk broad perps (778 files incl. closed, 2024-12..2026-12-18) and the 92 lake perps (2020+); snapshot arm: tokens of the 762 recorded xs.json (2026-11-15..12-29).
- **Data path:** data/research/altwk/raw/funding; lake funding; research/desk/*/*/xs.json.
- **Test and inference:** Median signed log ratio with a symbol-day cluster bootstrap; one-sided; the 7 days after an interval switch excluded (FIX's domain).
- **Segments or internal split:** IS 2024-12..2026-06 (altwk) and 2020..2026-06 (lake); HO 2026-07-01..2026-12-11 (7-day windows end <= 12-18). Snapshot arm clean only, internal split 11-15..12-06 / 12-07..12-29.
- **Family (ledger):** label DESKAUD -> FORECAST.
- **Cost break-even:** n/a (read-out accuracy; feeds carry and positioning ideas).
- **Prior (charter v3):** analyst 0.55 / 3 = 0.183, cap 'desk-number audit' 0.30 -> **0.183**. V 2, F 0.90, L 1 -> EIV **0.349**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** altwk HO: about 500 perps x 160 days, extremes about 20 %: day-clustered SE of the median log ratio about 0.03 (MDE about 0.08). Snapshot arm about 130 settlements x 60 tokens, settlement-clustered: MDE about 0.1.
- **Look-ahead risks:** Read-outs built exactly as funding_stats at the origin (known_ts <= origin); realised cost from settlements with event_ts in (t, t + h]; switches flagged from settlement spacing.
- **Novelty (closest ids):** H-FIX-5 (after switches only: 2.5x overstatement, supports), FUNDR (regimes persist, half-life about 34 h), H-POS-5 (a model nowcast; contradicts overall). The unconditional accuracy of the displayed read-outs is not measured.
- **Decision it changes:** Label the read-outs and add a decay-adjusted 24 h / 7 d cost (FUNDR-F1) to xs.json for the carry and positioning ideas and the cost lines of desk proposals.
- **What a null teaches:** The run-rates are fair cost estimates outside switches; only FIX-5's post-switch label is needed.

#### REP-LQ4F (secondary; rank 7; raw A20; kind: replication): Replication of H-LQ2-4b on hours after LQ3's test window: trading into a cluster of the desk's geometry.liq_map liquidates more than the same move elsewhere (2026-12-09 onward)

- **H0 / H1:** Mean ln(recorded liquidation notional in the event / matched placebo) <= 0 / > 0, one-sided, with both halves of the new window positive (H-LQ2-4 design: assumed mix, T_s = 95th percentile, matched placebo by ln excursion, caliper 0.25).
- **Target:** Recorded liquidation notional when price trades into a modelled cluster bin, against matched placebo moves.
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/desk/geometry.py:39-40 (LIQ_LEVERAGE (10, 25, 50) equal weights, LIQ_MMR 0.005), :195-196 (liq_map: 7 days of 1h OI rises, 50 / 50 split, removed once traded through); printed in geometry.md every cycle and used by the challenge card. Secondary: the LQ3 refit mix the live page uses since 2026-12-08.
- **Horizon / universe:** Event hour / H-LQ2-1b..5b's test universe (Bybit linear crypto perps with 24h turnover >= USD 20M; calibrated-symbol rule counted in FIT2).
- **Data path:** Lake liquidations (632k prints to 12-29), lake open_interest 1h, lake 1h bars.
- **Test and inference:** As H-LQ2-4 (day-cluster bootstrap).
- **Segments or internal split:** Clean holdout only: TEST3 = 2026-12-09 12:00 .. 2026-12-29 00:00 UTC (LQ3's TEST2 ended 12-09), read once, split in halves; >= 30 matched events required.
- **Family (ledger):** label lq2_validation -> FORECAST.
- **Cost break-even:** n/a (desk read-out).
- **Prior (charter v3):** analyst 0.55 / 3 = 0.183, cap 'replication of a strict survivor' 0.20 -> **0.183**. V 2, F 0.85, L 1 -> EIV **0.331**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** H-LQ2-4b's published CI (0.403 [0.26, 0.59], 220 events over 10 days): SE about 0.083; about 400 events in TEST3 gives SE about 0.06, MDE about 0.15 ln units.
- **Look-ahead risks:** Map from OI known at each hour; event hours chosen by excursion only; placebo matching frozen.
- **Novelty (closest ids):** H-LQ2-4 (supports, p 0.032), H-LQ2-4b (supports on TEST2), H-LQ2-5 / 5b (no attraction). New hours only.
- **Decision it changes:** Keep printing the estimated liquidation map in geometry.md and the challenge card (and which mix), or drop it.
- **What a null teaches:** The concentration was a November pattern; geometry.md should stop presenting the map as a forced-flow locator.

#### TRT-WKND (secondary; rank 8; raw T01; kind: trait): Each coin's weekend volatility discount is its own: a coin's trailing 26-weekend Saturday / Sunday RV ratio forecasts its next 4 weekends' ratio better than the pooled R-ML-1 factors

- **H0 / H1:** Mean QLIKE of the own (shrunk) ratio >= QLIKE of the pooled factor / Lower QLIKE, one-sided DM (NW lag 4), Holm over Saturday and Sunday.
- **Target:** Weekend-day RV / mean Tue-Fri RV of the same week (sum of squared 1h log returns, complete days), per coin, next 4 weekends.
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/execution/gate.py:98 (WD_DEFAULT Sat 0.6, Sun 0.85, Mon 1.3); research/rules.yaml:2035-2040 (R-ML-1: central forecast = log-HAR x weekday factor; risk keeps the unshrunk sigma); crates/at-risk/src/intent.rs:60-66 (weekday factor for expectations only).
- **Horizon / universe:** Next 4 weekends / Lake crypto perps (by1h 624 perps from 2024-12 as a sensitivity); TradFi excluded.
- **Data path:** Lake 1h bars.
- **Test and inference:** One-sided DM on origin-averaged losses; shrinkage fixed a priori (TW-1): w = n / (n + 13 weekends), no tuning.
- **Segments or internal split:** IS origins 2021-07..2026-05 (targets end before 07-01); HO origins 2026-07..2026-11 (about 22 weekends; IP-1 later read 2027-01..06).
- **Family (ledger):** label TRAIT -> add to FORECAST.
- **Cost break-even:** n/a.
- **Prior (charter v3):** analyst 0.45 / 3 = 0.150, cap 'persistent per-asset trait' 0.15 -> **0.150**. V 2, F 0.90, L 1 -> EIV **0.290**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** TAILX-1's published SE (0.015 per coin-origin at 231 weekly origins) for a similar design: IS MDE about 2.5 % of QLIKE; HO about 3x larger (underpowered; later read).
- **Look-ahead risks:** UTC weekends; ratios from completed weeks only; TradFi-holiday weekends flagged.
- **Novelty (closest ids):** R-ML-1 (pooled, seen on all history), H-VM6 / H-NN7 / H-DS4 (pooled forward confirmations without result rows: run them first in UNTESTED-3), H-W1 (weekend RV ratio, supports). The per-coin trait is new.
- **Decision it changes:** Per-coin weekday factors in the gate's central sigma, and per-coin weekend calls (MM in calm weekends vs directional).
- **What a null teaches:** One pooled weekend discount fits every coin.

#### MEC-MARK (secondary; rank 11; raw A39; kind: mechanical): Mark-price and last-price stops disagree: at desk stop distances (1.5-4 sigma_1h from a random entry), at least 2 % of first crossings happen in a different hour (or only on one price) for mark than for last

- **H0 / H1:** Disagreement share < 2 % / Share >= 2 % with a one-sided 95 % lower bound > 1 %, in both parts. Secondary: the direction (last crosses, mark does not; and the reverse).
- **Target:** Per (symbol, entry hour, side, k): the first hour whose 1h low (long) or high (short) crosses entry x exp(-+k sigma) on mark bars vs on last bars, within 72 h.
- **Comparator (live code, reproduced in the premise step before registering):** config/risk.yaml:101 (live stop_trigger_by: MarkPrice on every exchange-side stop).
- **Horizon / universe:** Up to 72 h / The 92 lake perps with mark 1h bars (crypto and TradFi reported separately).
- **Data path:** Lake bars price_type=mark and price_type=last, freq=1h (mark from 2026-10-01).
- **Test and inference:** Share with an hour-clustered bootstrap; one-sided.
- **Segments or internal split:** Clean only: Part A 2026-10-01..11-14, Part B 11-15..12-28.
- **Family (ledger):** label DESKAUD -> FORECAST.
- **Cost break-even:** n/a (order parameter).
- **Prior (charter v3):** analyst 0.50 / 3 = 0.167, cap 'mechanical measurement' 0.10 -> **0.100**. V 2, F 0.90, L 2 -> EIV **0.220**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** About 92 x 2,100 hours x 2 sides x 3 distances, about 50k crossings, 2,100 hour clusters: share SE about 0.2 pp, MDE about 0.5 pp.
- **Look-ahead risks:** Bars only. Hour resolution sees whether an extreme crossed, not the order, so this is a lower bound of minute-level disagreement (1m mark klines, data gap 5, would sharpen it).
- **Novelty (closest ids):** META3 data gap 5 / X01 (mark or last triggers), H-WS10-3 (stop slip against the last-price tape). No measurement of trigger disagreement.
- **Decision it changes:** stop_trigger_by (MarkPrice vs LastPrice) for every live exchange-side stop; whether the 1m mark download (gap 5) is worth asking the user for.
- **What a null teaches:** Mark and last stops are interchangeable at our distances; the trigger choice does not matter.

#### AUD-RSF (secondary; rank 18; raw A27; kind: audit): The desk's relative-strength flags misfire: |rs_sigma_24h| >= 2 and |rs_sigma_4h| >= 2.5 fire at rates outside [0.77, 1.3] x their Gaussian nominal (4.55 %, 1.24 %)

- **H0 / H1:** Flag-rate ratio (observed / nominal) within [0.77, 1.3] / The 90 % CI of the ratio lies outside [0.77, 1.3] for either flag, both segments.
- **Target:** Share of coin-hours whose rs_sigma (as xs.py computes it) crosses the flag level.
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/desk/xs.py:8 (rs_sigma = rs_i(h) / (sd_i sqrt(h)), sd over 168 h of hourly relative returns), :164 (code), :37-39 (FLAG_RULES 2.0 / 2.5); src/ai_trader/desk/snapshot.py:36 (N_GEO 20 tokens get the geometry agent's attention).
- **Horizon / universe:** 4 h and 24 h / Lake crypto perps in the xs basket rule.
- **Data path:** Lake 1h bars.
- **Test and inference:** Rate with a day-clustered bootstrap.
- **Segments or internal split:** IS 2021..2026-06; HO 2026-07..12.
- **Family (ledger):** label DESKAUD -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (charter v3):** analyst 0.45 / 3 = 0.150, cap 'desk-number audit' 0.30 -> **0.150**. V 1, F 0.95, L 1 -> EIV **0.162**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** Hundreds of thousands of coin-hours: rate CI about +-0.2 pp.
- **Look-ahead risks:** Closed bars <= as_of as in xs.
- **Novelty (closest ids):** R-XS-2 / R-XS-3 (relative momentum is not a signal); the flag rates were never calibrated.
- **Decision it changes:** Set the flag thresholds at empirical quantiles so the geometry agent's attention budget goes where intended.
- **What a null teaches:** The sqrt(h) scaling is right; the flags fire at nominal rates.

#### TRT-BASIS (secondary; rank 19; raw T04; kind: trait): Perp-index basis level is a persistent coin trait, so the desk's fixed |basis| >= 25 bp flag keeps firing on the same coins

- **H0 / H1:** Mean month-to-month Spearman of per-coin mean basis < 0.5 / >= 0.5 with a one-sided 90 % lower bound > 0.3, both segments.
- **Target:** Per-coin monthly mean of 1e4 ln(last / index) (1h closes).
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/desk/xs.py:43 (basis_abs_bp 25.0), :227 (basis_bp: 1e4 ln(mark / index) and ln(last / index)), :347 (the flag reads mark_index).
- **Horizon / universe:** Next month / The 18 symbols with lake index 1h bars (2020+).
- **Data path:** Lake bars price_type=index and last, freq=1h.
- **Test and inference:** Mean monthly Spearman with NW SE; one-sided.
- **Segments or internal split:** IS 2020-04..2026-06 (about 75 month pairs); HO 2026-07..12 (5 pairs).
- **Family (ledger):** label TRAIT -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'persistent per-asset trait' 0.15 -> **0.150**. V 1, F 0.85, L 1 -> EIV **0.147**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** 18 coins: one month's Spearman SE about 0.24; averaged over 75 pairs with NW, about 0.05 IS; HO about 0.12 (weak).
- **Look-ahead risks:** Index bars as recorded; months complete.
- **Novelty (closest ids):** H-RV4 (spike reversion), positioning ids using basis; never measured as a per-coin flag property.
- **Decision it changes:** Centre the basis flag on each coin's own trailing basis (geometry agent attention).
- **What a null teaches:** Basis level is not a stable coin property; the fixed flag is fine.

### 6.4 REPL: Today's survivors on venues, coin-times or days that did not produce them

Candidates: 5; summed EIV 0.89; prior sum 0.97; programme EIV 0.54 (0.58 uncapped); primary **REP-FIX5-BN**.

Each of today's survivors is moved to data that did not produce it: a second venue (Binance funding, intervals and bars), coin-times TAILX never used (2021-24, outside L), a new pair type, or new days. The v3 cap is 0.20, and every registration must pre-state a smaller effect (META3: FCAP-2 kept about 1/6 of FUNDR's skill). The decision value is low across the block. These are confidence checks, not live changes.

#### REP-FIX5-BN (PRIMARY; rank 16; raw R13; kind: replication): Replication of H-FIX-5 on Binance: after Binance shortens a perp's funding interval, the desk's run-rate formula (last print x new settlements per day) over-states the next 24 h funding

- **H0 / H1:** Median ln(P / D) >= 0 / Median ln(P / D) < 0, one-sided, both segments; the registration pre-states a smaller effect than Bybit's (expected ratio 0.5-0.7 against FIX-5's 0.38-0.41).
- **Target:** P = signed funding paid by the paying side over the 24 h after the first settlement at the new interval; D = last rate x 24 / new interval (xs.annualise / 365).
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/desk/xs.py:178-181 (annualise); FIX's D definition (research/reports/fix_2026-12-29.md: last print x the new interval's settlements per day).
- **Horizon / universe:** 24 h / Binance USDT-M perps in data/research/relx/binance_funding; interval-shortening events.
- **Data path:** data/research/relx/binance_funding/*.parquet (ts, calc_ts, interval_h, rate; 180 files, 4.2 MB, 2021-01..2026-11-30). Pilot (counts only): 117 shortenings on 68 perps, 99 before 2026-07-01 and 18 after; 98 lengthenings.
- **Test and inference:** Day-cluster centred bootstrap, B 10,000 (FIX's), plus the cluster-t check.
- **Segments or internal split:** IS events before 2026-07-01 (99); HO from 2026-07-01 (18). HO MDE is weak: a later read after the Binance file is refreshed (IP-1).
- **Family (ledger):** label FIX -> FORECAST.
- **Cost break-even:** n/a (read-out).
- **Prior (charter v3):** analyst 0.55 / 3 = 0.183, cap 'replication of a strict survivor' 0.20 -> **0.183**. V 1, F 0.90, L 1 -> EIV **0.185**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** FIX-5's published cluster-t -11.4 at 210 IS events (median ln ratio -0.98, SE about 0.086): at 99 events SE about 0.125, MDE about 0.31; HO 18 events SE about 0.30, MDE about 0.74 (power about 0.6 at FIX-5's size).
- **Look-ahead risks:** The interval known at t is the last settlement's (check calc_ts semantics in the premise step); events from settlement data only.
- **Novelty (closest ids):** H-FIX-5 (Bybit, supports both segments), H-FIX-1 (contradicts), H-FIX-1L (Bybit later read). Binance interval changes are new data. Premise step: Binance announces interval changes and caps per perp, so count how many shortenings follow a print at the cap; if >= 60 IS events, the cap-hit subset is the primary.
- **Decision it changes:** Whether the pending run-rate label is venue-general; any later use of Binance funding in desk read-outs or the server package.
- **What a null teaches:** The 2.5x overstatement belongs to Bybit's cap rule (switch back, rate decay), not to run-rates after interval cuts in general.

#### REP-AS1F (secondary; rank 14; raw R08; kind: replication): Forward replication of H-AS1 on new days: on the 20 Tier-A perps, the 30 s mid markout after |OFI z| >= 2 candles is positive on the first 20 collected days from 2027-01-01

- **H0 / H1:** Mean signed 30 s markout <= 0 / > 0, one-sided; the registration pre-states an expected 0.2-0.45 bp.
- **Target:** Signed ln(mid(t + 30 s) / mid(t)) in bp after |OFI z| >= 2 candles (H-AS1 definitions).
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/research/untested2/flow3s.py:148-211 (as1(), frozen with its hash).
- **Horizon / universe:** 30 s (60 s and 300 s descriptive) / H-AS1's 20 Tier-A perps.
- **Data path:** data/lake/flow_3s linear, 2027-01-01..01-20 (forward). Retention: flow_3s is kept >= 14 days (settings.yaml:209) and pruned oldest-first only under the lake budget; read in two 10-day chunks or store the daily event tables.
- **Test and inference:** Day-clustered t, frozen code, one read after day 20.
- **Segments or internal split:** Forward only (new time).
- **Family (ledger):** label adverse_selection -> MM.
- **Cost break-even:** n/a (cost fact).
- **Prior (charter v3):** analyst 0.80 / 3 = 0.267, cap 'replication of a strict survivor' 0.20 -> **0.200**. V 1, F 0.90, L 1 -> EIV **0.200**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** H-AS1 Part B t 10.1 at +0.44 bp over about 13 days: SE about 0.044 bp; 20 days about 0.035, MDE about 0.09 bp.
- **Look-ahead risks:** Frozen code hash; OFI z against the trailing hour only.
- **Novelty (closest ids):** H-AS1 (supports), L2-OFIX / L2-MKH (other books; MICRO 367305a: no OFI reversal over (5, 60] min, per-coin markouts persist), H-FWDREG-OFI5 (5-min reversal forward on flow_1m). This id reads new days on the same books.
- **Decision it changes:** Whether the adverse-selection term in the peg and taker cost model survives a regime change (it feeds AUD-SLIPT's table and the server package).
- **What a null teaches:** The 3 s continuation was a Nov-Dec regime property.

#### REP-TAILX-BN (secondary; rank 15; raw R01; kind: replication): Replication of H-TAILX-1 on Binance perps outside universe L in 2021-24 (coin-times TAILX never used): a coin's own trailing 1h 4 sigma exceedance rate beats the pooled t forecast

- **H0 / H1:** Mean log-score gain per coin-origin <= 0 / > 0, one-sided; expected about half of P1's +0.057.
- **Target:** Weekly count of 1h bars with |r| > 4 sigma (house robust_bc sigma on Binance bars).
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/research/tailx/model.py:22 (fit_t), :36 (p_exceed), :41-69 (NB count model and refits), frozen as run; house sigma ai_trader.risk.sigma robust_bc.
- **Horizon / universe:** Next week / 45 Binance USDT-M perps in bn1h outside L with a first bar before 2024-12-01 (pilot count), TAILX's burn-in rules.
- **Data path:** data/research/casclong/bn1h (180 files; 781,677 coin-hours before 2024-12 for those 45).
- **Test and inference:** HLN-DM on coin-origin log scores; one-sided.
- **Segments or internal split:** IS 2021-07..2024-11 (new coin-times). HO 2026-07-01..2026-12-19 on the same coins where alive: these overlap TAILX's S2 Bybit holdout by venue copy (dependence disclosed); IP-1 later read 2027-01..06.
- **Family (ledger):** label TAILX -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (charter v3):** analyst 0.60 / 3 = 0.200, cap 'replication of a strict survivor' 0.20 -> **0.200**. V 1, F 0.85, L 1 -> EIV **0.190**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** P1's published SE 0.0149 (231 origins, 23 coins): with 45 coins and about 180 origins, SE about 0.012, MDE about 0.03 (half P1's effect).
- **Look-ahead risks:** bn1h is survivor-conditioned (15 of 180 stop): disclosed; sigma from bars <= origin.
- **Novelty (closest ids):** H-TAILX-1 (P1 23 coins; S2 624 Bybit perps from 2024-12; S3 daily null). New venue and new coin-times.
- **Decision it changes:** None live today (no 1h stops); it would back a per-coin 1h cap if the desk ever sizes stops on 1h sigma (TAILX report).
- **What a null teaches:** The 1h tail trait belongs to Bybit's liquid survivors.

#### REP-FCAP-BN (secondary; rank 17; raw R04; kind: replication): Replication of H-FCAP-2 on Binance funding: FUNDR's F1-lite regime forecast beats Markov persistence for the 72 h own-decile funding regime on Binance perps outside FUNDR's 20 coins

- **H0 / H1:** Brier(F1-lite) >= Brier(Markov) / Lower Brier, one-sided DM; expected skill about 1 % (FCAP-2's size).
- **Target:** 72 h own-decile funding regime (FCAP-2 definitions, pin rule as FCAP).
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/research/fcap/fcap2.py:107 (design), :122 (walk), frozen; fundr.persist F1 (reproduced exactly in D-FCAP-0).
- **Horizon / universe:** 72 h / Binance perps in relx/binance_funding outside FUNDR's 20; 8h origins.
- **Data path:** data/research/relx/binance_funding (per-settlement rates with interval_h); Binance 4h bars (casclong/bn4h) for the features.
- **Test and inference:** DM on Brier, perp-day clusters; one-sided.
- **Segments or internal split:** IS 2021-01..2026-06 with a fully-new-coin-time sensitivity (before 2024-12, outside FCAP's Bybit window); HO 2026-07-01..2026-11-27 (targets end <= 11-30); IP-1 later read after a refresh.
- **Family (ledger):** label FCAP -> FORECAST.
- **Cost break-even:** n/a.
- **Prior (charter v3):** analyst 0.55 / 3 = 0.183, cap 'replication of a strict survivor' 0.20 -> **0.183**. V 1, F 0.85, L 1 -> EIV **0.176**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** FCAP-2's published IS t 5.35 at a Brier gain of 0.0013 (about 1M perp-origins): SE about 0.00024. Binance about 0.25M origins IS: SE about 0.0005, MDE about 0.0012 (power about 0.5 at FCAP-2's size); HO about 0.1M: MDE about 0.002 (underpowered).
- **Look-ahead risks:** Features from bars and prints known at t; funding known at settlement (calc_ts).
- **Novelty (closest ids):** H-FCAP-2 (Bybit 655 perps), FUNDR (Bybit 20), XFUND (the Binance-Bybit funding spread). Binance funding regimes are new.
- **Decision it changes:** None live; it tells whether the funding-regime tool travels across venues (relevant if a server package trades elsewhere).
- **What a null teaches:** F1's skill on small perps is Bybit-specific.

#### REP-RV4-XV (secondary; rank 20; raw R10; kind: replication): Replication of H-RV4 on a new pair type: Binance-Bybit perp log-price spread spikes at 5m closes revert at least half-way within 60 minutes

- **H0 / H1:** Median reversion share at 60 min <= 0.5 / > 0.5 (RV4's t over pairs of median - 0.5), one-sided, both segments.
- **Target:** Reversion share of ln(P_bybit / P_binance) spikes (RV4's spike rule on 5m closes) after 60 min.
- **Comparator (live code, reproduced in the premise step before registering):** src/ai_trader/research/untested2/flow3s.py:212-274 (rv4(): spike and reversion definitions), adapted to 5m closes with a stale-print guard (both venues traded in the bar's last minute).
- **Horizon / universe:** 60 minutes / Lake symbols with Bybit 5m last bars that also have Binance 1m klines.
- **Data path:** Lake bars price_type=last freq=5m (2020-2026); data/research/relx/binance_klines_1m (3.0 GB on disk, aggregated to 5m on the fly per symbol-year).
- **Test and inference:** t over pairs of (median - 0.5); day-clustered sensitivity.
- **Segments or internal split:** IS 2021..2026-06; HO 2026-07..12-19.
- **Family (ledger):** label relative_value -> RV.
- **Cost break-even:** n/a (RV4 was untradable).
- **Prior (charter v3):** analyst 0.70 / 3 = 0.233, cap 'replication of a strict survivor' 0.20 -> **0.200**. V 1, F 0.60, L 1 -> EIV **0.140**.
- **MDE (one-sided 5 %, power 80 %; from a pilot count or a published SE):** RV4 had 5,142 events and t 15.6 over pairs; at 5m over six years events number in the tens of thousands, so MDE is tiny. The real risk is a stale-print artefact, hence the guard.
- **Look-ahead risks:** Spike thresholds from a trailing window; non-synchronous closes guarded.
- **Novelty (closest ids):** H-RV4 (perp-spot on Bybit at 3 s), XFUND (funding spread, not price), the RV family's cross-venue ids. New pair type and clock.
- **Decision it changes:** None (RV4 was untradable); at most a cross-venue reference check for the desk's basis read.
- **What a null teaches:** Basis-spike reversion is a same-venue microstructure fact.

## 7. Descriptive and tool steps (no prior, no trial count)

| id | what | reproduction / check | why it matters |
|---|---|---|---|
| **D-TCAL-2** | Refit the option quoted half-spread model that svix_fwd uses. That is OPTW2's rolling median regression (research/optw2/cost.py:1-11, :99-117; `data/research/optw2/cost_model.json`; read by research/svix/forward.py:49-60). It is fitted on the TCAL quote panel, which samples the prevailing book at each **hour start** of first-of-month days (research/tcal/analyse.py:9-10). OPTMS found the real **hourly median** half-spread is 0.62x (BTC) and 0.45x (ETH) the TCAL model in the 7-day ATM cell, and 0.20-0.49x on the recorder days. | (1) Reproduce OPTMS's ratios with `optms.repro.tardis_check` (research/optms/repro.py:123-153): 0.62 / 0.45 on the 13 Tardis days; refuse on a mismatch > 0.02. (2) Describe hour-start against hourly-median spreads on the same days, to locate the cause (start-of-hour widening, or misfit in the cell). (3) Refit with target = hourly median half-spread: same design matrix, same expanding monthly rule, MIN_DAYS 12. (4) Validate forward on deribit_rec top-of-book days **after** the fit (frozen before looking): median absolute log error at most 0.20 in the 7-day ATM cell and at most 0.35 overall. (5) Write `cost_model_v2.json` under a new tool version. H-SVIX-F1 keeps v1 (principle 8: a tool change starts a new track record), v2 runs beside it as a shadow column, and H-OPTMS-6 uses recorder quotes, so it is unaffected. Light slot, about 0.5-0.8 GB. | svix_fwd's cost input, and every later option-cost read. E3 stays closed: OPTMS-2 failed even at optimistic costs. |
| D-AUD-0 | PS-1 premise step for GATEAUD, COSTAUD and READAUD, committed before registration | (a) Comparators from live code on >= 3 dates: `gates.replay` against archived or live gates.json states; `stop_posterior.compute` reproduces stop_cap.json (n 2 -> 3.9699); at-risk sizing on 3 saved intents; `funding_stats` on 3 recorded xs.json tokens; `clusters_of` against data/live/corr_cache.json. (b) Proxy: flow_3s touch against the REST book recorded in tape.json at snapshot times. (c) Mechanics: the WS05 fit-window end, tier membership per day, stop-trigger counts per tier, spec A winners per year on L, TradFi session hours, 5m symbol coverage, sigma-store fallback share, liquidation-stream latency, OI REST revisions. (d) Metric sanity: zero-mu bins, zero-spread candles, empty tiers, open paths at 8 weeks. (e) Pilot SEs where a spec's MDE rests on a guess. | Three registrations on 12-29 rested on a wrong premise; this is META3's fix. |
| D-REP-0 | RB-1 reproductions before REPL reads new data | H-TAILX-1 +0.057 (t 3.82) IS; H-FCAP-2 Brier 0.1275 -> 0.1262; H-FIX-5 median ln ratio -0.98 / -0.89; H-AS1 +0.44 bp Part A / B; H-RV4 0.85 / 0.88; H-LQ2-4b 0.403. Counts: Binance shortenings after a cap-level print; Bybit 5m symbols also on Binance | Rule 5 and RB-1. |
| D-CELL-1 | The desk's v0 cell (xs.regime_cells, a 200-day window: xs.py:256-260 claims it 'gives the same last cell once the EWMA and the hysteresis have converged') against research.regimes.label on full point-in-time history at the same bar; plus how stale the gate's START-OF-DAY cell (gate.py:10-13) is at the session hours | All 762 recorded snapshots x tokens with >= 2,200 bars; mismatch count by cell. The share of 4h decision closes whose current cell differs from the start-of-day cell. Read-only import of the pinned research.regimes.label (DESKCAL pins it; never edit it) | Hysteresis is path-dependent, so the docstring's claim may fail. A mismatch is a bug in the desk's regime statements (memory: always state the regime), not a finding. |
| D-XS-1 | Funding percentile window and the 7-day run-rate | Count recorded token rows with window_days < 80, or n below the 90-day settlement count, by interval (1 / 4 / 8 h). Count rows whose 7-day mean mixes intervals after a switch while ann_pct_7d annualises at the current interval (xs.py:198-203) | A label or pagination fix; feeds AUD-FREAD's exclusions. |
| D-FEE-1 | Realised fee rate per fill against fees.yaml per class | data/journal_mainnet fills (2,487, mostly MM, incl. NVDA and oil TradFi) and the paper book: maker 2.0 / taker 5.5 crypto, 0 / 2.75 TradFi | A mismatch is a config fix. |
| D-ER-FUND | Funding in the E[R] gate | At-risk forecasts no funding (FIX report; live.rs:284 books it as realised only). H-WS10-4 measured +0.037 R per zoo_ensemble trade (median hold 6.7 days): 'contradicts' the negligible claim. Proposed tool change: add the FUNDR-F1 expected funding over the expected hold to net_er_r for own-exit sleeves, and to desk proposals with horizons >= 8 h. Reproduce H-WS10-4 first | A known size; a new tool version (principle 8); no trial. |

## 8. Launch order, with RAM

The machine has 31 GB; keep at least 1.2 GB free; about 3 research agents at once. **Nothing heavy is running at 14ec034:** MICRO reported in 367305a, LEADS-2 and META3 earlier (96ff3ef, 9d62766). No candidate here overlaps MICRO's ids. flow_3s is free, so COSTAUD can start at once, but only one flow_3s pass at a time.

**1. GATEAUD now (light slot, `--mb 1000 --threads 1`). Primary AUD-D3.**
- **Why first.** It covers decisions the live desk makes at every entry: the D3 gate, the stop cap, the same-bet rule. Each has a truth on disk, a light read, and no overlap with MICRO.
- **Order.** D-AUD-0 (counts and reproductions), then AUD-D3 (gates_cache, 51 files of about 33k rows: under 0.3 GB), AUD-CAP (spec A walk on L, 1h: about 0.6 GB), AUD-CORR and AUD-NU (lake 1h / 4h: under 0.4 GB), AUD-PTP (5m bars streamed per symbol-year: about 0.5 GB). TRT-JMP reads flow_1m in day chunks (0.4-0.9 GB). Run it last in the block, and hold it if free RAM is under 3 GB while COSTAUD runs.

**2. READAUD in parallel (light, `--mb 900`). Primary AUD-FREAD.**
- **Why.** Light; read-outs the desk prints every cycle; D-CELL-1 and D-XS-1 may simply be bugs worth fixing today.
- **RAM.** xs.json parsed one file at a time; altwk funding 14 MB; liquidations and OI for REP-LQ4F about 0.5 GB; mark / last 1h bars under 0.3 GB.

**3. COSTAUD now, as the one heavy job (heavy slot; `--mb 1500 --slots heavy`). Primary AUD-SLIPT.**
- **Why.** It has the round's highest single EIVs and answers fees.yaml's own 'not yet measured'. MICRO's flow_3s pass has finished, so nothing competes for the data.
- **RAM.** One reconstruction pass shared by AUD-SLIPT, AUD-TFSLIP and TRT-PEG, chunked by day partition and 40-symbol groups (the OF-CHUNK pattern), peak about 1.0-1.4 GB. Do the 36 TradFi symbols first: smaller, and they settle fees.yaml:22. Never run two flow_3s passes at once (REP-AS1F's January read included).

**4. REPL when a light slot is idle (`--mb 900`). Primary REP-FIX5-BN.**
- Binance funding (4 MB), bn1h (about 0.5 GB), Binance 1m klines for REP-RV4-XV (3 GB streamed per symbol-year, peak about 0.7 GB).
- REP-AS1F is registered now with frozen code, and its read runs about 2027-01-21 (flow_3s, 20 symbols x 20 days, chunked, about 0.8 GB). flow_3s must not be pruned before then.

**D-TCAL-2 in any idle light slot** (Tardis quotes per day plus recorder files; about 0.5-0.8 GB; no registration needed).

## 9. Expected yield

- **Prior sum 3.45 over 20 candidates** (mean 0.172). By kind: audits 1.60 (9), replications 1.15 (6), traits 0.60 (4), mechanical 0.10 (1).
- **Why the real number is lower.** The audit and replication caps each rest on one survivor. Strict survival also needs a passing holdout or both clean parts, and several holdouts are short. Weighting each prior by the judged power to pass the strict rule if the claim is true (below) gives **2.38**. Today's non-incremental kinds ran at about 0.9x their priors (META3). **Read it as 1-3 strict survivors, most likely about 2.**

| candidate | prior | judged power to pass the strict rule if true | product |
|---|---|---|---|
| AUD-SLIPT | 0.233 | 0.90 | 0.210 |
| AUD-TFSLIP | 0.217 | 0.80 | 0.174 |
| AUD-D3 | 0.183 | 0.75 | 0.137 |
| AUD-CAP | 0.217 | 0.70 | 0.152 |
| AUD-CORR | 0.200 | 0.40 | 0.080 |
| AUD-FREAD | 0.183 | 0.90 | 0.165 |
| REP-LQ4F | 0.183 | 0.80 | 0.146 |
| TRT-WKND | 0.150 | 0.35 | 0.052 |
| AUD-NU | 0.117 | 0.30 | 0.035 |
| TRT-JMP | 0.150 | 0.85 | 0.128 |
| MEC-MARK | 0.100 | 0.90 | 0.090 |
| TRT-PEG | 0.150 | 0.85 | 0.128 |
| AUD-PTP | 0.100 | 0.30 | 0.030 |
| REP-AS1F | 0.200 | 0.95 | 0.190 |
| REP-TAILX-BN | 0.200 | 0.60 | 0.120 |
| REP-FIX5-BN | 0.183 | 0.60 | 0.110 |
| REP-FCAP-BN | 0.183 | 0.35 | 0.064 |
| AUD-RSF | 0.150 | 0.95 | 0.142 |
| TRT-BASIS | 0.150 | 0.30 | 0.045 |
| REP-RV4-XV | 0.200 | 0.90 | 0.180 |

- **Where the survivors will come from.** Most likely AUD-SLIPT, REP-AS1F, REP-RV4-XV, AUD-TFSLIP, AUD-FREAD, AUD-CAP, REP-LQ4F, AUD-RSF and AUD-D3. Each is a cheap fact; most have a live decision attached (REP-RV4-XV and AUD-RSF barely do). Several are near-mechanical (an illiquid-tier half-spread above 2 bp, a winners-only posterior drifting down, run-rates overstating extremes that mean-revert, a cross-venue spread that arbitrage closes). A 'supports' there confirms what the mechanics imply; it is not new knowledge about markets.
- **Inconclusive is the likely verdict** for AUD-NU, AUD-PTP, AUD-CORR, TRT-WKND, TRT-BASIS and REP-FCAP-BN, because their holdouts are short. That is why IP-1 later reads are registered with them.
- **No monetisation claim.** No candidate is a trade, and none can add Sharpe directly. The payoff is correct sizing, stops, gates and read-outs.
- **Timing.** Everything except REP-AS1F (about 2027-01-21) and the IP-1 later reads can report within days of launch.

## 10. Data gaps (downloads are the user's decision)

| # | item | size / cost | unblocks | urgency |
|---|---|---|---|---|
| 1 | Bybit mark-price 1m klines (META3 gap 5): the desk's ~25 coins, or the 92 lake perps from 2026-10 | about 30 MB (25 coins) to 100-150 MB; free | MEC-MARK at minute resolution, and so the live stop_trigger_by decision | medium (decision value) |
| 2 | Binance funding refresh 2026-12-01 -> now (the relx files end on or before 11-30) | about 1-2 MB; free | One more month of holdout for REP-FIX5-BN and REP-FCAP-BN, and their IP-1 later reads | low-medium |
| 3 | Bybit all-perp klines, funding and OI incl. closed perps, then a daily collector (META3 gap 1) | 20-40 MB + 15 MB now, about 1 MB a month; free | H-FIX-5L (Bybit forward FIX-5) with H-FIX-1L | high (closed perps may stop being served) |
| 4 | OKX funding history for a third-venue FIX-5 | a few MB; the public API keeps about 3 months, so only a continuous collector builds history | a decisive venue-general FIX-5 | low |
| 5 | US-equity 1-minute prices for the TradFi underlyings | yfinance keeps about 30 days of 1m (tens of MB); longer is paid | separating perp spread from underlying-session effects in AUD-TFSLIP (optional) | low |
| - | Not a download: flow_3s retention for REP-AS1F's January days (pruned oldest-first only under the 50 GB budget, after 14 days) | none | REP-AS1F | watch |

Nothing else is needed. The Binance 1m klines (3.0 GB), the gate cache, the recorded snapshots and the Tardis quotes are already on disk.

## 11. Below the cut, and forward-only ideas worth registering later

- **AUD-D2F (forward, register now):** D2 release-hour band coverage on the first 12 scheduled CPI / NFP / FOMC releases from 2027-01-01 (universe L, release-clustered). WS14-8's 0.45 used both segments, so no historical holdout is left. Prior about 0.23 (audit cap), V 2.
- **H-FIX-5L:** H-FIX-5 on Bybit switches after 2026-12-18, read with H-FIX-1L (needs gap 3).
- **REP-TAILX-FUT:** H-TAILX-1 on the 46-market futures panel at daily bars. Crypto daily was null, so this is a new horizon rather than a replication. EIV about 0.13.
- **REP-TAILX-F / REP-RV4-F:** forward re-reads on 2027 Bybit data. TAILX-F only if the desk ever sets 1h stops; RV4-F has no decision.
- **Players words (A22):** no test. The desk could describe OI and price ('OI up 3 % with price up') instead of attributing them to longs or shorts. A wording decision for the desk.
- **Weekday factors (pooled):** run the registered H-VM6 / H-NN7 / H-DS4 in UNTESTED-3 rather than add an id. TRT-WKND then tests the per-coin trait on top.
- **liq_map mix:** the live page has used the LQ3 refit mix since 12-08, but desk/geometry.py still uses equal 10 / 25 / 50x weights. REP-LQ4F reports both. Which one the desk prints is a consistency decision.

## 12. Registered ids that overlap (read them with the blocks instead of new ids)

| registered id | overlaps | status / use |
|---|---|---|
| H-WS16-15 | PRIOR_NET_R 0.10 | forward kill monitor; no new id |
| H-JD4 | AUD-PTP | supports (Brier, 7-day cap); its calibration-in-the-large was never the claim |
| H-WS10-3 / H-WS10-4 / H-WS05-17 | AUD-SLIPT, D-ER-FUND | liquid perps only; funding measured; joint tail contained |
| EXEC-V1C | TRT-PEG, peg slip | pooled fill rates and peg slip on the v1c coins |
| H-SIGMA-1..3, H-DCAL-2 / 3 | AUD-NU (adjacent) | forward; different targets (1h VaR, bands, state bias) |
| H-STOP1 | AUD-CAP | registered, no result row; AUD-CAP measures its own known limitation |
| H-WS05-10 / 11 / 11b | AUD-D3 | the fit data; AUD-D3 reads post-fit days only |
| H-LQ2-4 / 4b | REP-LQ4F | survivors on earlier hours |
| H-CH3D-2 | challenge card | contradicts in the holdout; the card still prints a verdict class (a desk decision to label it 'not validated') |
| H-VM6 / H-NN7 / H-DS4 | TRT-WKND | untested forward confirmations of the pooled factors: run first |
| H-FPT-21 | field touch probabilities | forward supports both segments |
| H-DESK-FG1 | funding guard | weekly review; uses the sign of the last print only |
| H-RVX-F | risk-shadow stop | forward |

## 13. Registration notes for the desk

- **Priors under charter v3.** Note the adoption date in the diary (META3 section 8, item 10), so that PROC-2's read can be split before and after.
- **Premise first (PS-1, RB-1).** Commit D-AUD-0 / D-REP-0 before each registration commit. A failed reproduction voids the dependent candidate, or re-specifies it under a new id.
- **IP-1 later reads in the same block:** AUD-D3 Part C (2027-01, 30 days), AUD-CORR (origins 2027-01..06), AUD-NU (2027-01..06), AUD-PTP (origins 2027-01..04), TRT-WKND (2027-01..06), REP-FIX5-BN / REP-FCAP-BN (after the gap-2 refresh), REP-TAILX-BN (2027-01..06). Add each to research/ledger/forward_reads.yaml with its loop or 'passive'.
- **TW-1: nothing is tuned.** Fixed a priori: TRT-WKND's shrinkage (13 weekends) and 26-weekend window; AUD-PTP's bracket grid; AUD-SLIPT's notionals, stop distances and 15-minute decision grid; TRT-PEG's queue model; AUD-CORR's stress decile and 0.30 bar; the REPL models frozen as their parents ran.
- **SC-1.** None of these is a trading claim: `tier3a_eligible: false`, `tier3a: false`. Segment rows carry the registered segment verdict; Part A / Part B results go in metrics.
- **Family labels.** DESKAUD and TRAIT are new labels; the desk adds them to the FORECAST regex in research/ledger/trials.yaml (as it did for DESKCAL and FIX). The others map to existing families: jumps, lq2_validation, FIX, TAILX, FCAP -> FORECAST; adverse_selection -> MM; relative_value -> RV; execution -> TREND_OVERLAY.
- **Pinned code.** DESKCAL pins research.biases*, risk.sigma_shadow, research.regimes.label, scripts/meta_study.py and meta2/common.py. D-CELL-1 and AUD-NU import them read-only.
- **User-pinned rules.** AUD-CAP concerns H-STOP1 (user decision 2026-11-14), and MEC-MARK concerns a live order parameter. Any change after the results is the user's call. Hard risk limits are untouched by every candidate.
- **AC-1** for every registration and results commit: fetched base, one captured BASE for read-tree and commit-tree, origin blobs plus appended bytes for shared files, gitguard, re-fetch, push without force, compare-and-swap on local main.

## 14. Caveats

- **The high priors are a charter choice, not evidence.** The 0.30 and 0.20 caps come from one survivor each. If PROC-2 shows the v3 caps are still optimistic, these priors fall with them.
- **Clean-only claims** (AUD-D3, AUD-SLIPT, AUD-TFSLIP, TRT-PEG, TRT-JMP, REP-LQ4F, MEC-MARK) rest on one Nov-Dec regime, Christmas included. Their split is clean but is not an LLM-cutoff holdout.
- **Tier classification** in AUD-SLIPT ranks turnover among collected perps, not among all Bybit perps. For the top 50 the two should match, but it is a proxy, disclosed.
- **Overlap with survivor data.** REP-TAILX-BN's holdout and REP-FCAP-BN's 2024-12+ window share coins (on another venue) with TAILX's S2 and FCAP-2. Only their pre-2024-12 in-sample is fully new coin-time.
- **Near-mechanical audits** can 'support' without teaching anything about markets. They are kept because they change live numbers, and their EIV comes from V, not from novelty.
- **Seen before writing** (provenance) includes H-JD4's calibration numbers and H-WS14-8's coverage. AUD-PTP and the forward D2 read are designed around them, so their priors are shaded.

## Appendix A. Global EIV ranking of the 20 candidates

| rank | id | programme | kind | prior | V | F | L | EIV | (uncapped) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | AUD-SLIPT (primary) | COSTAUD | audit | 0.233 | 3 | 0.70 | 2 | 0.529 | 0.529 |
| 2 | AUD-TFSLIP | COSTAUD | audit | 0.217 | 3 | 0.75 | 2 | 0.528 | 0.528 |
| 3 | AUD-D3 (primary) | GATEAUD | audit | 0.183 | 3 | 0.85 | 2 | 0.507 | 0.507 |
| 4 | AUD-CAP | GATEAUD | audit | 0.217 | 2 | 0.85 | 2 | 0.409 | 0.409 |
| 5 | AUD-CORR | GATEAUD | audit | 0.200 | 2 | 0.90 | 1 | 0.380 | 0.380 |
| 6 | AUD-FREAD (primary) | READAUD | audit | 0.183 | 2 | 0.90 | 1 | 0.349 | 0.349 |
| 7 | REP-LQ4F | READAUD | replication | 0.183 | 2 | 0.85 | 1 | 0.331 | 0.331 |
| 8 | TRT-WKND | READAUD | trait | 0.150 | 2 | 0.90 | 1 | 0.290 | 0.290 |
| 9 | AUD-NU | GATEAUD | audit | 0.117 | 2 | 0.90 | 2 | 0.251 | 0.251 |
| 10 | TRT-JMP | GATEAUD | trait | 0.150 | 2 | 0.75 | 1 | 0.245 | 0.294 |
| 11 | MEC-MARK | READAUD | mechanical | 0.100 | 2 | 0.90 | 2 | 0.220 | 0.341 |
| 12 | TRT-PEG | COSTAUD | trait | 0.150 | 2 | 0.65 | 1 | 0.215 | 0.280 |
| 13 | AUD-PTP | GATEAUD | audit | 0.100 | 2 | 0.80 | 2 | 0.200 | 0.200 |
| 14 | REP-AS1F | REPL | replication | 0.200 | 1 | 0.90 | 1 | 0.200 | 0.260 |
| 15 | REP-TAILX-BN | REPL | replication | 0.200 | 1 | 0.85 | 1 | 0.190 | 0.190 |
| 16 | REP-FIX5-BN (primary) | REPL | replication | 0.183 | 1 | 0.90 | 1 | 0.185 | 0.185 |
| 17 | REP-FCAP-BN | REPL | replication | 0.183 | 1 | 0.85 | 1 | 0.176 | 0.176 |
| 18 | AUD-RSF | READAUD | audit | 0.150 | 1 | 0.95 | 1 | 0.162 | 0.162 |
| 19 | TRT-BASIS | READAUD | trait | 0.150 | 1 | 0.85 | 1 | 0.147 | 0.190 |
| 20 | REP-RV4-XV | REPL | replication | 0.200 | 1 | 0.60 | 1 | 0.140 | 0.160 |

## Appendix B. All 100 raw ideas and their screen (97 distinct after merges)

A = desk-number inventory, R = survivor replications, T = per-coin traits, M = mechanical measurements.

| raw | idea | screen | note |
|---|---|---|---|
| A01 | D3 jump-gate threshold outside its fit window | KEEP | AUD-D3 |
| A02 | D2 release-hour rule: band coverage on new releases | POW | WS14-8 pooled both segments (0.45 on 171 hours); about 4 releases after its end. Forward read in section 11 |
| A03 | btc_beta same-bet rule (corr > 0.7 over 720 h) | KEEP | AUD-CORR |
| A04 | Stop-cap posterior truncation (winners only) | KEEP | AUD-CAP |
| A05 | Driftless / jump-MC p_tp calibration for desk brackets | KEEP | AUD-PTP |
| A06 | Frozen Student-t nu at 4h / 1d | KEEP | AUD-NU |
| A07 | Flat 2 bp slippage and tier stop slips off the majors | KEEP | AUD-SLIPT |
| A08 | TradFi 2 bp slippage ('not yet measured') | KEEP | AUD-TFSLIP |
| A09 | Peg slip 1.3 bp on the v1c coins | DUP | EXEC-V1C: 0.3 bp optimistic on the mean |
| A10 | Paper book pegged fill model (next 1h open + 1.3 bp) | DUP | EXEC-V1C: matches REPEG on the median |
| A11 | Funding omitted from the at-risk E[R] | D | D-ER-FUND (H-WS10-4 already measured 0.037 R per zoo trade) |
| A12 | PRIOR_NET_R 0.10 sent as net_er_r | DUP | H-WS16-15 forward monitor |
| A13 | PRIOR_EDGE trend_4h 0.03 and the edge posterior | LOW | legacy bracket sleeve only |
| A14 | Weekday factors 0.6 / 0.85 / 1.3 (pooled) | DUP | H-VM6, H-NN7, H-DS4 registered, untested: run them |
| A15 | Risk sigma spec and the D1 switch | DUP | H-SIGMA-1..3 |
| A16 | Stop-sigma bias by vol state | DUP | H-DCAL-3 |
| A17 | Live NN band coverage | DUP | H-DCAL-2 |
| A18 | BTC field touch probabilities | DUP | H-FPT-21 forward (supports both segments) |
| A19 | Field P(jump) | DUP | H-WS05-6 contradicts; replaced by D3 |
| A20 | Estimated liquidation map on new days (also R16) | KEEP | REP-LQ4F |
| A21 | liq_map equal mix vs the LQ3 refit mix | VAR | secondary arm of REP-LQ4F; a consistency decision |
| A22 | Players words ('new longs', 'short covering') | LOW | no clean truth: account ratios count accounts, taker flow counts aggressors; neither identifies openers |
| A23 | Players funding interval = last spacing | DUP | FIX |
| A24 | Funding annualised run-rate after switches | DUP | H-FIX-5 |
| A25 | Funding read-outs (last, 7d, predicted) as cost forecasts | KEEP | AUD-FREAD |
| A26 | Funding percentile window vs its '90 d' label | D | D-XS-1 |
| A27 | rs_sigma flag rates | KEEP | AUD-RSF |
| A28 | OI-change flag (10 %) | LOW | attention flag; no stated rate |
| A29 | Basis flag (25 bp) | VAR | inside TRT-BASIS |
| A30 | Desk v0 cell (200-day window) vs full-history label | D | D-CELL-1 (deterministic) |
| A31 | Start-of-day cell latency in the gate | D | D-CELL-1 |
| A32 | R-FLOW-2 cluster-minute definition | DUP | D-MIC-0b in MICRO; H-WS05-10 / -11 |
| A33 | Tape flow lag and coverage | DUP | D-MIC-0a in MICRO |
| A34 | Challenge-card base rates and verdict | DUP | H-CH3D-2 contradicts in the holdout |
| A35 | Challenge-card LQ3 clusters | VAR | REP-LQ4F |
| A36 | Live depth cap (10 % of 50 bp depth) | LOW | USD 50-200 orders never bind |
| A37 | Live tier assignment (rank, turnover, spread) | VAR | AUD-SLIPT |
| A38 | 2 USD worst case containment | DUP | H-WS05-17 supports |
| A39 | Stop trigger MarkPrice vs last | KEEP | MEC-MARK (1h version; also M01) |
| A40 | Margin buffer 1.5 and leverage 10 | LOW | margin setting, not an estimate |
| A41 | 5m RV store fallback share | D | D-AUD-0 |
| A42 | BTC proxy for non-pool symbols in D3 (also T02) | KEEP | TRT-JMP |
| A43 | Risk shadow inputs (RVX k sigma, crowding, NNX-Q) | DUP | H-RVX-F forward; RELX-R3a inconclusive |
| A44 | Fee schedule vs realised fills | D | D-FEE-1 |
| A45 | Paper E[R] gate at > 0 | LOW | a policy (user decision 11-14), not an estimate |
| A46 | Kill-monitor thresholds | LOW | a rule, not an estimate |
| A47 | Sector clusters (config/sectors.yaml) | LOW | definitional; AUD-CORR covers btc_beta |
| A48 | XS v4 live forecasts | DUP | forward reads in the ledger |
| A49 | Contract p_tp tolerance 0.10 | VAR | AUD-PTP |
| A50 | TCAL / OPTW2 option quote model | D | D-TCAL-2 |
| R01 | TAILX-1 on Binance perps 2021-24 | KEEP | REP-TAILX-BN |
| R02 | TAILX-1 on the futures daily panel | FWD | below the cut (crypto daily was null; new horizon), section 11 |
| R03 | TAILX-1 forward on Bybit 2027 | FWD | section 11 |
| R04 | FCAP-2 on Binance funding | KEEP | REP-FCAP-BN |
| R05 | FCAP-2 on OKX funding | DATA | not on disk; OKX API keeps about 3 months |
| R06 | AS1 markouts on spot books | DUP | L2-OFIX (MICRO) |
| R07 | AS1 on non-Tier-A perps | DUP | L2-OFIX / L2-MKH (MICRO) |
| R08 | AS1 forward on new days | KEEP | REP-AS1F |
| R09 | AS1 on Binance 1m taker data | LOW | a different horizon (H-F1 territory) |
| R10 | RV4 on Binance-Bybit perp spreads | KEEP | REP-RV4-XV |
| R11 | RV4 on other spot books | DATA | the 20 collected spot books are RV4's |
| R12 | RV4 forward on new days | FWD | no decision; section 11 |
| R13 | FIX-5 on Binance interval changes | KEEP | REP-FIX5-BN |
| R14 | FIX-5 on new Bybit switches | FWD | H-FIX-5L with H-FIX-1L; needs gap 3 |
| R15 | FIX-5 on OKX | DATA | not on disk |
| R16 | LQ2-4b on new days | (merged) | counted as A20 |
| R17 | Peg vs taker on mid-tier coins | VAR | AUD-SLIPT arm |
| R18 | WS05-10 (clusters excite jumps) on December | VAR | AUD-D3 arm |
| R19 | FPT-8 R9 continuation | DUP | L2-R9 |
| R20 | S3 calm-shock reversal | DUP | H-FWDREG-S3R |
| T01 | Per-coin weekend discount | KEEP | TRT-WKND |
| T02 | Per-coin jump intensity vs BTC | (merged) | counted as A42 |
| T03 | Per-coin peg fill rate | KEEP | TRT-PEG |
| T04 | Per-coin basis level | KEEP | TRT-BASIS |
| T05 | Per-coin stop slip | VAR | AUD-SLIPT |
| T06 | Per-coin stress beta | VAR | AUD-CORR |
| T07 | Per-coin 4h tail rate | EXH | TAILX: null at 4h and daily |
| T08 | Per-coin up / down tail asymmetry | EXH | H-TAILX-4 contradicts |
| T09 | Per-coin adverse selection after OFI | DUP | L2-MKH |
| T10 | Per-coin spread hour-of-week shape | LOW | cost model closed (LIQPIT) |
| T11 | Per-coin funding level (carry) | EXH | carry vs cash |
| T12 | Per-coin liquidation / OI leverage trait | LOW | no setting uses it |
| T13 | Per-coin delisting hazard | DUP | LIFE |
| T14 | Per-coin listing-age vol prior | DUP | L2-AGE |
| M01 | Mark vs last trigger divergence | (merged) | counted as A39 |
| M02 | Liquidation stream latency | D | D-AUD-0 |
| M03 | OI REST revisions | D | D-AUD-0 |
| M04 | Minute-of-hour cost | DUP | MIN-1 |
| M05 | Tick-size changes | DUP | TICK-1 |
| M06 | Max-leverage changes | DUP | round 2 forward idea |
| M07 | Basis around funding settlement | DUP | MICRO |
| M08 | TradFi spread by underlying session | VAR | AUD-TFSLIP |
| M09 | TradFi perp vs underlying open gap | DATA | no minute underlying prices on disk |
| M10 | Release-minute spreads on crypto perps | POW | few post-cutoff releases |
| M11 | Forced share of OI drops | DUP | H-CASCADE-V1 / V2 validated the proxies |
| M12 | Book resilience after sweeps | LOW | H-AS2 inconclusive; no decision |
| M13 | Settlement-hour liquidation bursts | DUP | MIN-2 (MICRO) |
| M14 | Deribit 08:00 settlement vs perp | EXH | STRANGE-1 |
| M15 | Insurance fund / ADL | DATA | META3 gap 12 |
| M16 | Index composition changes | DATA | not on disk |
