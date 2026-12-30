# IDEATION-14 2026-12-30c: the funding decay constant, the same-bet rule in stress, trend-sleeve kill-rule redesign, unaudited risk-engine inputs, book v1c' forward audits, and session traits on long crypto histories (charter v3)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). Section 7 lists 14 exact checks (D-ids) that need no prior. Four of them carry the trend-sleeve kill-rule redesign the brief asked for, because operating characteristics of a declared rule are a simulation with an exact answer and no holdout (section 4).

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md (section 3a, the book-candidate tier);
  - research/reports/meta3_2026-12-29.md (charter v3 kind caps; PS-1, TW-1, IP-1, RB-1, SC-1, AC-1; the exhausted list and its reopen conditions), META / META2 exhausted directions as restated there;
  - research/PIPELINE.md at origin (running FUTPANEL and IDEATION-14 at 03:29 UTC; queue 0-13; the full 'Done recently' list through CRYTRAIT);
  - IDEATION-13 (research/ideation/2026-12-30b_candidates.md and _top20.csv, 855c262), whose format and columns this file follows;
  - every report dated 2026-12-29 and 2026-12-30, and in detail the newest: crytrait, dbtfund, trendhs, tftrait, ideation13_dchecks, dkill1_rerun, sweep, audit3, xvleg, execcost, costsess, xvbasis, futpanel_premise and the FUTPANEL results commit 8e83487 (all five ids inconclusive; REP-SIGBIAS-FUT does not replicate the crypto vol-of-vol trait on futures, partial 0.156 / 0.097; the range log-HAR supports in sample only);
  - research/hypotheses.yaml at origin d98944f (2,668 ids) and research/hypotheses_results.jsonl at origin (4,593 lines). Every id proposed below was checked against the registry at d98944f: none collides.
- **Live and frozen code read (comparators):**
  - kill rules: src/ai_trader/agent/trend_sleeves.py (KILL_MEAN_N 100, KILL_MEAN_R -0.30, KILL_UB_MIN_N 300, CHECKPOINTS 100 / 300 / 1000, `upper_bound`, `kill_rules` on closed trades ordered by exit time, FORWARD_START 2026-11-27 08:00 UTC), research/deskfix9/kill.py (D-KILL-1R's day-bootstrap sequence builder);
  - risk engine inputs: config/risk.yaml (risk_per_trade_pct, cluster caps, daily_loss_limit_pct 1.5, max_gross_exposure_x 3.0, max_stop_distance_pct 15 / live 10, slot_replacement_hurdle_r 0.15, live_small leverage 10 and margin_buffer 1.5, correlation threshold 0.7 / 720 h / min_obs 300 fail-closed, tiers); risk/stop_posterior.py (H-STOP1, closed winners only); crates/at-risk/src/live.rs and crates/atx/src/live.rs (no liquidation-distance check was found in either);
  - funding: desk/xs.py `decay_cost` (FUNDING_PHI_8H = 0.85, fixed a priori, toward the trailing 90-day mean), readaud/fread.py (PHI_8H 0.85);
  - book: bookv1/spec.py, BOOK_V1.md section 5 (K1, K2, K3), H-BOOKV1-FcP's registered clauses (2 x 9.057 % = 18.11 % drawdown), v11u/fastv11.py;
  - traits: sigaud/stats.py, tftrait/run.py, gateaud/corr.py (H-AUD-CORR's stress co-mover statistic).
- **Light pilot** under the governor (`--mb 800 --slots light --threads 1 --name ideation14`; one script, rc 0, 37 s). It returned counts, date ranges, cluster sizes and hashes only. Two conditioners were counted (BTC stress hours; trailing-90-day funding decile flags); no outcome of any candidate was computed. Section 2 has the numbers.
- sha256[:16] of the pinned comparators: agent/trend_sleeves.py 8f942fc98a493223, deskfix9/kill.py be9ddab8ca1ca678, risk/stop_posterior.py 6d002aee85c28e78, desk/xs.py bd3078535f377f17, readaud/fread.py de15185d50a053dd, sigaud/stats.py 020423b1930c38bf, tftrait/run.py 4803a025523be039, gateaud/corr.py 9c02a3dd451492c6, bookv1/spec.py 90ffa6e7fc2191cb, v11u/fastv11.py d732f18167dead5b, config/risk.yaml eaf6db4b90207623, crates/at-risk/src/live.rs 7e6255bf1748e9a3; data: pktaud/er_trades.parquet a2e15845e96b07b2, bookx/streams.parquet 54d7badbf0b34857, bookv1/book_daily_v1c.parquet 90d3ae500c360744, trendsr/daily_futures.parquet f94488a6fe82e4f0.
- **Seen before writing (disclosed):** every verdict in the reports above, in particular:
  - kill rules: D-KILL-1R (P(killed by 300) 0.62-0.65 at a true +0.10 R; exit order puts quick stop-outs first; hold-R rho 0.62-0.65; day design effect 3.4-4.6), V1CFWD (K1 counts open trades; closed-only K1 = 3 trades), GATEAUD H-AUD-CAP (the stop-cap posterior drifts up to 4.94 / 5.21 sigma);
  - funding: H-AUD-DECAY supports both segments on Binance (the 0.85 decay cost still overstates the payer's 24 h funding); H-TRT-FPHI contradicts in sample (no per-coin phi); REP-FREAD-DBT (7 d 0.40 / 0.35, 24 h 0.63 / 0.69 on Deribit); RISKTRT 0.27-0.31 on Binance; READAUD 0.15-0.17 on Bybit alts;
  - correlation: H-AUD-CORR supports (share of non-btc_beta perps with BTC stress correlation > 0.7 in the next 720 h: 0.86 IS / 0.72 HO), AUD-CORR-TF contradicts;
  - traits: TRT-SIGBIAS (0.34 / 0.51), REP-VOV-TF (0.44), TRT-TFGAP (0.62; open-bar mean |z| 2.30), REP-SIGBIAS-FUT (no replication), TRT-WKND-COIN and TRT-VR-COIN (not coin traits), SESSIG's post hoc pre-open stop finding (stops placed 06-09 ET hit within 4 h 10-20 % vs 0.2-2.4 %);
  - book: D-V1C-DEBIAS3 (S_d3 0.90, 80 % 0.35-1.46; predictive odds 0.35 / 0.60 / 0.05), D-V1C-LKCAL (book forward vol / 10 % median 1.02-1.07).

  No stress correlation per coin, US-open hour statistic on crypto, refitted phi, funding ratio, drawdown exceedance, sleeve correlation or kill-rule probability was computed for this file.
- Files: this report and `research/ideation/2026-12-30c_candidates_top20.csv` (round 10-13 columns; `judged_power` is the realistic power from the pilot counts, section 2).

## 0. Summary

- **Raw ideas screened: 88.** 20 are specified candidates (section 6). 14 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| D | exact check: a count, a replay, a simulation of a declared rule, or arithmetic (section 7) | 14 |
| VAR | folded into a kept candidate or a D-check as an arm | 12 |
| DUP | registered id, finished programme, forward read | 18 |
| LOW | no decision would use the answer | 8 |
| EXH | on the exhausted list | 6 |
| POW | underpowered on the data on disk, or no achievable holdout | 5 |
| DATA | needs a download, a recorder or paid data (section 9) | 4 |
| CLOSED | settled by published numbers or venue rules | 1 |

- **Eight programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-13). '(uncapped)' uses analyst / 3 without the v3 kind caps.

| # | programme | primary | prior | candidates | prior sum | power-weighted | programme EIV | (uncapped) |
|---|---|---|---|---|---|---|---|---|
| 1 | **TFLATE**: TradFi session traits (pre-market, close) and 2027 later reads of tonight's TradFi survivors, registered before 2027 data | TRT-TFPREMKT | 0.150 | 6 | 0.85 | 0.39 | **0.55** | 0.63 |
| 2 | **FUNDDECAY**: refit the desk's funding decay constant (phi 0.85 overstates on every venue measured) and test it out of sample | OSA-FPHI-REFIT | 0.183 | 3 | 0.48 | 0.31 | **0.52** | 0.52 |
| 3 | **STRESSCORR**: the same-bet rule in stress: is a coin's stress beta its own, does a stress-hour label classify better, does H-AUD-CORR hold on Binance | OSA-CORR-STRESS | 0.167 | 3 | 0.52 | 0.32 | **0.51** | 0.53 |
| 4 | **VOVREP**: TRT-SIGBIAS survivorship-free (allperp daily, closed perps) and on Binance 1h since 2021 | REP-VOV-ALLPERP | 0.200 | 2 | 0.40 | 0.17 | **0.37** | 0.37 |
| 5 | **CRYSESS**: the US-open hour and US-session variance share as crypto coin traits (Bybit 1h 775 perps) | TRT-USOPEN-CRY | 0.133 | 3 | 0.38 | 0.14 | **0.30** | 0.30 |
| 6 | **BOOKFWD**: v1c' forward audits of the vol target and the cluster correlation, plus the book's stress-correlation and drawdown D-checks | AUD-V1CP-VOL-L | 0.233 | 2 (+4 D) | 0.43 | 0.36 | **0.28** (+ D) | 0.28 |
| 7 | **KILLMON**: trend-sleeve kill-rule redesign as simulations of declared rules, and the exit-order bias on the forward stream | AUD-KILLORD-L | 0.100 | 1 (+4 D) | 0.10 | 0.05 | **0.16** (+ D) | 0.30 |
| 8 | **RISKIN**: risk-engine inputs never audited (liquidation distance at 10x, how often each limit binds) | (D only) | - | 0 (+2 D) | - | - | (D) | - |

KILLMON and RISKIN rank last by EIV, but they carry the round's most decision-relevant numbers in their D-checks (D-KILL-COHORT, D-KILL-SEQ, D-K1-OC, D-LIQ-STOP). Exact checks have no prior and no EIV.

- **What the screen found before any test:**
  1. **The kill-rule question is an operating-characteristic question, so it is a D-check.** D-KILL-1R showed the registered H-WS16-15 rules false-kill a +0.10 R sleeve 62-65 % of the time, because exit order front-loads quick stop-outs and same-day entries cluster (pilot: Kish size factor 3.9 / 4.1 IS, 3.5 / 4.4 HO; 2.2-2.6 entries per entry day). The user's pending choice (keep, entry cohort, marked-to-market, UB95 only) is a choice between declared rules whose false-kill and miss rates are exact simulations on the same sequences. A six-month holdout cannot rank them: the forward stream will produce one realisation. D-KILL-COHORT and D-KILL-SEQ simulate them; D-K1-OC does the same for BOOK_V1's K1 (crypto and FUT units) and K2 (18.11 %) under the de-biased S_d3 0.90; D-STOPCAP-ORDER asks whether H-STOP1's upward drift (H-AUD-CAP) is the same exit-order effect, since the posterior uses closed winners only. The one hypothesis kept, AUD-KILLORD-L, checks the mechanism on the forward stream (entries after 2026-11-27).
  2. **One live number the desk prints every cycle is known to be wrong and has no refit test.** `decay_cost` uses phi 0.85 per 8 h, fixed a priori. H-AUD-DECAY found it still overstates on Binance; REP-FREAD-DBT, RISKTRT and READAUD put realised funding at 0.15-0.40 of the run-rate on three venues; H-TRT-FPHI closed the per-coin route ('re-fit the pooled phi instead'). Nobody has tested a pooled refit out of sample. Bybit's own survivorship-free allperp funding has 171,549 IS and 61,934 HO decile-extreme symbol-days (646 symbols in HO), so this is one of the few candidates with real holdout power (judged 0.75), which is what lets its own-structural cap rise to 0.20 under v3.
  3. **The same-bet rule's known failure has no fix test.** H-AUD-CORR found 72-86 % of perps the rule calls 'not btc_beta' move with BTC above 0.7 in stress. Whether a stress-hour correlation is a persistent per-coin quantity (TRT-STRESSCORR), and whether a point-in-time stress-hour label ranks next-month stress co-movers better than the live all-hour 720 h rule (OSA-CORR-STRESS), are open. The by1h panel holds 460 / 495 units and 207 / 514 / 100 / 142 BTC stress hours per half.
  4. **Risk-engine inputs nobody audited.** At live leverage 10 the bankruptcy distance is about 10 % and the liquidation distance about 10 % minus the maintenance margin, while `max_stop_distance_pct` allows 10 % live and 15 % paper; no liquidation-distance check exists in at-risk or atx live. The pilot found a live stop at 9.62 % of entry (median 5.14 %, 15 live trades). Whether that stop sat beyond the liquidation price depends on the margin mode and account equity at the time, which is an exact check (D-LIQ-STOP). D-RISKCFG-BIND counts how often each of the other unaudited limits binds.
  5. **Trait replications: crypto vol-of-vol is crypto-specific, and the open crypto question is survivorship and venue.** FUTPANEL just found no futures replication (partial 0.156 / 0.097), while TradFi replicated (0.44). TRT-SIGBIAS has never been run with closed perps (allperp daily, 99 closed in IS) or on Binance's longer history (180 perps from 2021). REP-TAILX on futures daily is POW (about one 4-sigma day per market in the holdout).
  6. **Session traits transfer to crypto as a question, not an assumption.** TRT-TFGAP's open-hour trait is strong on TradFi. Crypto also has a pooled US-open vol peak (H-WS16-6 tested entry timing, not a coin trait). CRYSESS asks whether it is a per-coin trait. TradFi's pre-market and close hours are the natural neighbours of TRT-TFGAP and back SESSIG's post hoc pre-open stop finding.
  7. **Later-read designs for tonight's low-power and HO-only results.** Every TradFi survivor tonight (REP-VOV-TF, TRT-TFGAP) is holdout-only with an internal split inside one regime. A 2027 read is their first out-of-regime test, and it must be registered before 2027 data accrue. The lake carries 30 TradFi perps at 1h from 2026-04-21; with the TradFi klines refresh (data gap 1) the read covers about 250.
  8. **Book v1c' questions with a forward test.** The vol target (TGT 10 %) and the cluster diversification that equal-risk allocation assumes are measurable on 2027 H1 daily marks with useful power (about 174 book days). The drawdown questions (how often the trailing block-bootstrap p95 of 26-week max drawdown is exceeded; the 18.11 % K2 / FcP threshold's false-kill rate at S_d3) have one time cluster per half-year, so they are D-checks.
- **Recommended first three** (section 8):
  1. **KILLMON and RISKIN D-checks**, and the registration of AUD-KILLORD-L (forward entries since 11-27 are accruing). They inform two pending user decisions (kill-rule cohort; stop-cap drift) and one possible live-safety gap (stops beyond liquidation).
  2. **TFLATE** (premise, registration of all six ids before 2027-01-04, then TRT-TFPREMKT and TRT-TFCLOSE on the stored HO klines).
  3. **FUNDDECAY**, then STRESSCORR. BOOKFWD's two later reads must also be registered before 2027-01-04.
- **Expected yield, honestly.**
  - The 20 priors sum to **3.16**. Weighted by the pilot's realistic power, they sum to **1.73**.
  - META3 found two-segment measurement claims 2.7x optimistic, and tonight every ideation power figure that was not a pilot was optimistic (TFTRAIT, CRYTRAIT, TRENDHS). Read it as **1-2 strict supports now** (most likely REP-CORRST-BN and OSA-FPHI-REFIT), plus later reads resolving 2027-07 .. 2027-08.
  - The decision-relevant output of KILLMON and RISKIN is numbers, not verdicts.
  - No candidate is a trade, an overlay or an 'X beyond Y's history' forecast. One post hoc re-test is priced at 0.03.

## 1. Charter v3, and how this screen applies it

| v3 element | how this screen applies it |
|---|---|
| Kind caps (audit 0.30, replication 0.20, trait 0.15, mechanical 0.10, own structural vs alternative 0.10 or 0.20 with HO power >= 0.5 stated, event / overlay / monetisation / post hoc 0.03, 'X beyond Y's history' 0.02) | Prior = min(analyst / 3, cap). Kinds kept: replications 6 (two later reads), traits 7 (two later reads), own structural vs alternative 3 (one later read; OSA-FPHI-REFIT and OSA-CORR-STRESS at the 0.20 cap only because their premises must state HO power >= 0.5, judged 0.75 / 0.55 from pilot counts; otherwise 0.10), desk audits 2 (later reads), mechanical 1, post hoc 1 |
| 'X beyond Y's history' (0.02) | Screened. OSA-FPHI-REFIT forecasts funding from funding's own history with a refitted constant (own structural, not a conditioner). OSA-CORR-STRESS compares two estimators of the same pair's co-movement (stress-hour vs all-hour correlation), no outside series. Neither is priced at 0.02; the counter-reading (the stress-hour subset as a conditioner) would put OSA-CORR-STRESS at 0.02, disclosed |
| PS-1 premise step | Each programme's D-P step reproduces its comparator before registration:<br>- FUNDDECAY: `desk.xs.decay_cost` equals `readaud.fread` decay7 on 3 symbol-origins; H-AUD-DECAY's Binance median re-read from its output; D-FPHI-QA;<br>- STRESSCORR: H-AUD-CORR's shares (0.86 / 0.72) rebuilt with gateaud.corr; D-STRESS-HRS;<br>- VOVREP: TRT-SIGBIAS partials (0.343 / 0.512) rebuilt with sigaud.stats; CRYTRAIT's frozen allperp daily panel hash (daa3908a...); D-BN1H-QA;<br>- CRYSESS: house sigma from SIGAUD's frame; NYSE open hour from costaud.premise.session_of on crypto timestamps;<br>- TFLATE: TRT-TFGAP's and REP-VOV-TF's statistics rebuilt from tftrait outputs; D-TF-LAKE30;<br>- BOOKFWD: v1c' forward marks equal bookv1_prime's producer; D-V1C-LKCAL's medians re-read;<br>- KILLMON: D-KILL-1R's table rebuilt exactly (seed, B, blocks) |
| PS-1 proxy rule (b) | Named proxies: the trailing-90-day decile flag (READAUD's) for 'extreme funding'; BTC hours with abs log return above 2 x the trailing 720 h sd for 'stress' (H-AUD-CORR's definition is used if it differs; the premise reconciles); the 09:00-10:00 ET bar for the US open on crypto (as TRT-TFGAP) |
| PS-1 metric sanity (d) | Funding ratios on signed payer cash flows with a floor on abs decay cost; correlations with at least 60 stress hours per half; |z| with the house sigma's burn-in; book vol on calendar days (sqrt 365) as H-BOOKV1-FcP |
| PS-1 (e) power from a pilot | Every judged power in section 6 starts from the pilot's unit and day counts (section 2), not from a guessed SE. Where the parent result gives a point estimate, the power assumes shrinkage toward zero by a third (META3: replications show smaller effects) |
| TW-1 | Nothing is tuned on outcomes. OSA-FPHI-REFIT's refit uses IS origins only, one pooled phi plus the declared interval arm; the stress threshold, windows and halves are fixed before registration; the kill-rule alternatives are declared in full in D-KILL-COHORT / D-KILL-SEQ before any sequence is drawn |
| IP-1 | Later reads registered with their blocks where the stated HO power is below 0.5: TRT-USOPEN-CRY-L, TRT-TFCLOSE-L. OSA-FPHI-REFIT-L is registered because the 2026 H2 holdout is one funding regime. REP-TFGAP-L and REP-VOV-TF-L are the IP-1 reads TFTRAIT did not register |
| RB-1 | Each run refuses to start until its D-P output exists with every check passed |
| SC-1 | None is a trading claim. Every id: `tier3a_eligible: false` |
| AC-1 | This file was committed on a fetched base with one captured BASE, a push without force and compare-and-swap on local main |
| Exhausted list | Screened out (EXH): incremental conditioners for the funding regime (POSFAC, FCAP-1); option-implied inputs; COT crowding as a risk input; macro for vol; vol-forecast sizing of v1c / V11; crypto XS characteristics beyond IX / low-vol (a US-session share as a weekly XS predictor) |
| Principle 1 (LLM never backtested) | No candidate scores an LLM decision. The packet text is not touched |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| Bybit 1h perps (incl. stopped) | data/research/casclong/by1h | 775 files, 2024-12-01 .. 2026-12-18; flat filler 0.01 % of bars; **460** units with >= 2,000 valid bars in both IS halves (2024-07 / 2025-07 / 2026-07), **495** with >= 1,000 in both HO halves (07-01 / 10-01 / 12-18); 510 symbols live after 12-01 | STRESSCORR, CRYSESS |
| Binance 1h perps | data/research/casclong/bn1h (+ 7 refresh files) | 180 files, 2021-01-01 .. 2026-12-28; filler 0.33 %; **98** units with >= 2,000 valid bars in both IS halves above (more with 2021-2023 / 2023-2026 halves; premise counts), **163** in both HO halves | REP-CORRST-BN, REP-VOV-BN; D-BN1H-QA (REPL's filler lesson) |
| BTC stress hours (conditioner) | by1h BTCUSDT | abs log r > 2 x trailing 720 h sd: **207 / 514** in the IS halves, **100 / 142** in the HO halves | per-coin stress correlations from >= 100 hours per half (SE about 0.05 at rho 0.7) |
| US-open days | calendar (weekdays; holidays not removed, an upper bound) | IS 260 / 261, HO 66 / 63 per half | CRYSESS: each coin-half mean of about 60-260 open-hour |z| |
| allperp funding (survivorship-free) | data/research/allperp/funding | 1,127 files; median interval 8 h (590), 4 h (445), 1 h (60), 2 h (18); daily 00 UTC origins after 90-day burn-in: **239,067** symbol-days IS (2025-03 .. 06), **103,868** HO (07-01 .. 12-21); trailing-90-day signed decile extremes **171,549 IS / 61,934 HO**; 665 / 646 symbols with >= 60 origin days | FUNDDECAY (the interval arm has 4 cells) |
| Deribit perp funding | lake alt_series source=deribit | as DBTFUND: hourly 2019-06 .. 2026-12-29; 1,054 IS / 69 HO eligible decile extremes (7 d) | REP-DECAY-DBT (HO thin) |
| allperp daily panel (frozen) | data/research/crytrait/panel_daily.parquet | 396,430 rows, sha256 daa3908a..., closed perps included; 419 IS / 494 HO coins at CRYTRAIT's floors | REP-VOV-ALLPERP |
| TradFi 1h klines | data/research/eq/klines/1h | 317 files, last bar 2026-12-01; TFTRAIT's units 159-203 (HO internal split) | TRT-TFPREMKT, TRT-TFCLOSE |
| Lake TradFi 1h | data/lake/bars bybit last 1h | **30** stock / ETF perps, 2026-04-21 .. 2026-12-30, all 30 with >= 600 HO bars | the 2027 later reads (about 250 with the klines refresh, data gap 1) |
| WS16 trend trades | data/research/pktaud/er_trades.parquet | entries 2020-04-24 .. 2026-12-27; zoo_ew 2,039 IS / 157 HO on 915 / 72 entry days; tsmom30 2,558 / 187 on 1,064 / 73; mean 2.2-2.6 trades per entry day, max 16; Kish size factor 3.9 / 3.5 (A) and 4.1 / 4.4 (B) | KILLMON (design effect from sizes alone matches D-KILL-1R's 3.4-4.6) |
| BOOKX streams | data/research/bookx/streams.parquet | 323 sids, 1,735,598 rows; 199 span >= 10 years, 303 >= 4 years; 292 live in HO; 9,099 non-overlapping 26-week IS windows | D-DDP95 (one time cluster per half-year, hence a D-check) |
| Book v1c / v1c' | bookv1/book_daily_v1c.parquet (2,182 days), bookv1_prime/forward | present; forward producer running since 2026-12-28 | BOOKFWD |
| Futures panel | trendsr/daily_futures (6,289 rows), cotx/raw, trendsr/raw | 42 markets with >= 504 active sessions per IS half (TRENDHS); HO 125 sessions | REP-TAILX-FUTD screened POW |
| Live trades | data/live/done (15), data/live/state.json | stop_pct max 9.62 %, median 5.14 %; gross after entry max USD 64.8; at most 3 open | D-LIQ-STOP |
| Disk | C: | 29.5 GB free on 12-29; the 20 GB floor about 2027-01-13 | every later read here (data gap 2) |

## 3. Method

- **Generation.**
  1. The brief's five directions (kill-rule redesign; unaudited risk-engine inputs; v1c' book questions; trait replications on the futures panel and Binance / OKX; later reads for low-power inconclusives), plus a pass over every live number in config/risk.yaml and desk/xs.py asking 'formula vs outcome: tested?'.
  2. For each survivor (H-AS1 venue-wide; RV4 closure; vol-of-vol, basis centre / dispersion, sweep share and US-open jump traits; TradFi cash-hour variance; bankruptcy-price prints; run-rates overstate funding on every venue; de-biased v1c 0.90 / V11 0.47): which universe or period on disk has not been used, and which decision would change?
  3. For each closed direction tonight (per-coin weekend and trendiness traits, per-market trend persistence, D3 as a peg-slip conditioner, MMR in the geometry map, cash-hour stop hit-rate, no-chase at our entry times, futures vol-of-vol): screened out any neighbour that would only re-ask it.
- **Screens, in order:** a decision uses the answer; novelty against the registry, PIPELINE and rounds 1-13; the exhausted list; a measurable truth on disk; power from pilot counts, including whether any holdout can test the claim at all; look-ahead; then prior and EIV.
- **Prior:** min(analyst / 3, v3 kind cap). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-13.
- **Realistic power.** From the pilot's units, hours and days per half; SE(rho) about 1.05 / sqrt(n - 3) for partial Spearman; observed persistence = true persistence x reliability (0.3-0.5 for half-year traits with 60-260 observations per unit-half); the parent's effect shrunk by a third for replications; joint power = product of the segments' powers.
- **Statistics (house rules):** log returns and log ratios; Spearman and partial Spearman with unit and block bootstraps (2,000) and a Fisher companion; ln(realised / forecast) medians with day-clustered bootstraps for funding; paired differences with week clusters for classification; Holm within a programme; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading; MDE = 2.49 x SE.
- **Segments.** IS / HO split at 2026-07-01 wherever data straddle the cutoff (by1h, bn1h, allperp, Deribit). TradFi klines have no usable IS (D-TF-1H-QA), so TradFi ids are one clean_holdout row with an internal split, as TFTRAIT, plus a 2027 later read.
- **Where a number has an exact answer it is a D-check, not a hypothesis.** Operating characteristics of declared kill rules, drawdown-threshold exceedance with one time cluster per half-year, binding counts and liquidation distances are exact.

## 4. The kill-rule question, the risk inputs and the book, laid out

**Trend-sleeve kill rules (H-WS16-15 / -17, BOOK_V1 K1 / K2): what is answered and what is left** (published numbers; no data read for this table):

| question | answered by | what is left | form here |
|---|---|---|---|
| Does the registered rule false-kill a working sleeve? | D-KILL-1R: P(killed by 300) 0.62-0.65 at +0.10 R; 0.43-0.47 at the historical mean | the alternatives' false-kill and miss rates on the same sequences | **D-KILL-COHORT** |
| Why? | D-KILL-1R diagnostic: exit order (quick stop-outs first), hold-R rho 0.62-0.65, day clustering | a sequential test that handles both by construction | **D-KILL-SEQ** |
| Does the forward stream show the same exit-order gap? | not tested; forward entries since 2026-11-27 | the gap on the first 100 entered trades, once closed | **AUD-KILLORD-L** (mechanical, later read) |
| Do K1 (book) and K2 (18.11 %) misfire at the de-biased expectation? | V1CFWD (K1 counts open trades); BOOK_V1 ('K1 for crypto will not be reached within 26 weeks') | false-kill under S_d3 0.90 and V11 0.47; K1 on FUT daily units | **D-K1-OC** |
| Does H-STOP1's posterior drift up for the same reason? | H-AUD-CAP: drift up to 4.94 / 5.21; GATEAUD blamed the 0.05 sigma floor | the cap computed on completed entry cohorts vs exit-ordered winners | **D-STOPCAP-ORDER** |

**Why the kill-rule alternatives are D-checks.** The forward stream gives one path per sleeve. A rule's false-kill probability at a declared true edge is a property of the rule and of the trade-generating process, which D-KILL-1R's day-block bootstrap already reproduces (Kish factor from the pilot: 3.5-4.4). Choosing among rules is a user decision informed by those probabilities; nothing out of sample can rank them faster.

**Risk-engine inputs (config/risk.yaml): audited or not**

| input | audited by | status | form here |
|---|---|---|---|
| stop cap prior 4.0 and its posterior | TAILX, H-STOP1, H-AUD-CAP | audited (drift up, user decision pending) | D-STOPCAP-ORDER |
| per-tier stop slip 10 / 25 / 60 bp | COSTAUD (liquid keep 10), STOPTAPE (mid, illiquid, TradFi) | audited | DUP |
| tier rule (rank, turnover, spread) | H-AUD-TIERFLAP | audited | DUP |
| correlation same-bet rule (0.7, 720 h) | H-AUD-CORR (misses stress co-movers), AUD-CORR-TF | audited; **no fix tested** | STRESSCORR |
| min_obs 300 fail-closed (young listings counted btc_beta) | never | count only | D-RISKCFG-BIND |
| leverage 10, margin_buffer 1.5 vs max_stop_distance_pct 10 / 15 | **never; no liquidation check in code** | possible safety gap | **D-LIQ-STOP** |
| daily_loss_limit_pct 1.5, max_gross_exposure_x 3, max_open_positions 5, cluster cap 3, slot_replacement_hurdle_r 0.15 | never | how often each binds | **D-RISKCFG-BIND** |
| funding decay phi 0.85 (desk/xs.py) | H-AUD-DECAY (overstates), H-TRT-FPHI (no per-coin phi) | audited; **no refit tested** | FUNDDECAY |
| sigma: 1h house, 24h, TradFi 4h | SIGAUD, MODELRISK, AUD-SIG-TF4H, AUD-SIG-TFSESS | audited | DUP |

**Book v1c' (BOOK_V1, H-BOOKV1-FcP):**

| question | answered by | what is left | form here |
|---|---|---|---|
| de-biased expectation | D-V1C-DEBIAS3 (0.90; odds 0.35 / 0.60 / 0.05) | drawdown distribution at S_d3; K2's false-kill | **D-V1CP-DD**, D-K1-OC |
| does the bootstrap p95 of 26-week max DD (the K2 / FcP threshold method) under-cover forward? | never | exact on 199 ten-year BOOKX streams, one time cluster per half-year | **D-DDP95** (+ D-BOOKX-FAM for families) |
| sleeve correlation in stress | SQUEEZE-HEDGE and FUT-TAIL (bad weeks are FUT weeks) | crypto vs FUT cluster correlation conditional on stress days, IS | **D-V1CP-STRESS** |
| vol target calibration | D-V1C-LKCAL (historical 1.02-1.07) | forward | **AUD-V1CP-VOL-L** |
| cluster diversification forward | never | 2027 H1 daily correlation of the crypto and FUT clusters | **AUD-V1CP-CORR-L** |

## 5. Screening results

- **D (14 raw ideas).** Section 7.
- **VAR (12):**
  1. interval-specific phi (1 / 2 / 4 / 8 h) (OSA-FPHI-REFIT arm);
  2. a 30-day instead of 90-day decay target mu (OSA-FPHI-REFIT arm);
  3. Binance and Deribit arms of the refit (OSA-FPHI-REFIT);
  4. TRT-STRESSCORR on Binance 1h since 2021 (arm);
  5. per-sector exception labels for the same-bet rule (OSA-CORR-STRESS arm);
  6. Monday US opens on crypto (TRT-USOPEN-CRY arm);
  7. the Asia-open hour as a trait (TRT-USHRVAR-CRY arm);
  8. closed vs surviving perps, and the level arm (REP-VOV-ALLPERP arms);
  9. the 16:00 ET post-close bar on TradFi (TRT-TFCLOSE arm);
  10. SPRT vs group-sequential spending (D-KILL-SEQ arms);
  11. K2 at the S_d3 p10 / p90 (D-K1-OC arm);
  12. stop-cap MAE floor variants (D-STOPCAP-ORDER arm).
- **DUP (18):**
  1. per-coin funding phi (H-TRT-FPHI contradicts IS);
  2. decay audit on Binance (H-AUD-DECAY) and on the live printed field in 2027 (H-AUD-DECAY-L);
  3. run-rate overstatement on TradFi in 2027 (H-REP-FREAD-TF-L);
  4. same-bet rule misses stress co-movers on Bybit (H-AUD-CORR); TradFi correlation (AUD-CORR-TF / -L);
  5. tier flapping (H-AUD-TIERFLAP);
  6. liquid stop budget 10 bp (COSTAUD, H-WS10-3); mid / illiquid / TradFi budgets (AUD-STOPB-*);
  7. stop-cap drift direction (H-AUD-CAP);
  8. vol-of-vol on futures (REP-SIGBIAS-FUT, done 8e83487, and its later read);
  9. per-market trend persistence (TRT-V11-MKT, -L);
  10. V11 parameter haircut and the de-biased v1c (D-V11-PARAM, D-V1C-DEBIAS3);
  11. cluster normaliser calibration (D-V1C-LKCAL);
  12. re-entry block across sleeves (D-EXE-9);
  13. the kill rule on stop-correct trades (D-KILL-1R);
  14. not entering at the 12:00 UTC close (H-WS16-6, pooled);
  15. FUT-sleeve bad weeks across classes (FUT-TAIL);
  16. sector labels (H-AUD-SECT, -L);
  17. TradFi tails in 2027 (REP-TAILX-TF-L);
  18. TradFi cash-hour variance trait in 2027 (TRT-TFSESS-L), US-open stop slip (MEC-TFOPEN-SLIP-L), TradFi basis centre (TRT-BASISCTR-TF-L).
- **LOW (8):**
  1. the daily loss limit as an overlay test (an overlay at 0.03 with no consumer beyond D-RISKCFG-BIND's count);
  2. the slot-replacement hurdle as an overlay (same);
  3. the overshoot / undershoot TP quantiles (LLM-facing only, no rule consumer);
  4. the learning gate -0.15 (expired after the first five live trades);
  5. a per-symbol TradFi sweep-penalty term (TFTRAIT: 0.08-0.10 bp per fill, immaterial);
  6. hold-R correlation on the HO trades (already seen in D-KILL-1R's diagnostic: post hoc and mechanical);
  7. H-CORR-1's later read (no consumer since CORR-6 failed);
  8. AUD-TFSTOP-SESS's later read (AUD-TFSTOP-HIT contradicts, so the gap it would halve is about 0).
- **EXH (6):** incremental conditioners for the funding regime (POSFAC, FCAP-1); option-implied inputs to vol or tails; COT crowding as a risk input; macro for vol (XMACRO); vol-forecast sizing of v1c / V11 (VOLMON); a crypto US-session share as a weekly XS return predictor (0.02).
- **POW (5):**
  1. REP-TAILX-FUTD: per-market daily 4-sigma rate as a futures trait (IS decade halves possible; HO about one breach per market; TAILX already vanished at daily on crypto);
  2. the v1c' realised drawdown against D-V1C-DEBIAS3's band on the FcP window (one path);
  3. the bootstrap-p95 drawdown exceedance as a hypothesis (one time cluster per half-year; made D-DDP95);
  4. K1 on the FUT daily unit as a forward read (no kill expected in 26 weeks at 0.47);
  5. a crypto 4h-unit vol-of-vol replication (SIGAUD's statistic is already daily, and TAILX at 4h vanished: no decision left).
- **DATA (4):** the TradFi 1h klines refresh and continuous collection (lifts four later reads from 30 to about 250 symbols); Binance mark prices for the mark / last gap trait; OKX klines and funding history (only Nov-Dec mids are on disk); a Binance liquidation stream for a bankruptcy-print replication (section 9).
- **CLOSED (1):** the funding guard (META3: confirmed, nothing to change).

## 6. Full specifications, top 20 (ranked by EIV)

| rank | id | programme | kind | prior | V | F | L | EIV | realistic power |
|---|---|---|---|---|---|---|---|---|---|
| 1 | OSA-FPHI-REFIT | FUNDDECAY | own structural vs alternative | 0.183 | 2 | 0.9 | 1 | 0.349 | 0.75 |
| 2 | OSA-CORR-STRESS | STRESSCORR | own structural vs alternative | 0.167 | 2 | 0.85 | 1 | 0.304 | 0.55 |
| 3 | REP-VOV-ALLPERP | VOVREP | replication | 0.200 | 1.5 | 0.85 | 1 | 0.275 | 0.36 |
| 4 | OSA-FPHI-REFIT-L | FUNDDECAY | own structural (later read) | 0.183 | 2 | 0.6 | 0.5 | 0.230 | 0.70 |
| 5 | TRT-STRESSCORR | STRESSCORR | per-asset trait | 0.150 | 1.5 | 0.85 | 1 | 0.211 | 0.45 |
| 6 | TRT-TFPREMKT | TFLATE | per-asset trait | 0.150 | 1.5 | 0.8 | 1 | 0.200 | 0.65 |
| 7 | REP-TFGAP-L | TFLATE | replication (later read) | 0.200 | 1.5 | 0.6 | 1 | 0.200 | 0.50 (0.95 with refresh) |
| 8 | REP-VOV-TF-L | TFLATE | replication (later read) | 0.200 | 1.5 | 0.6 | 1 | 0.200 | 0.25 (0.80 with refresh) |
| 9 | AUD-V1CP-VOL-L | BOOKFWD | desk audit (later read) | 0.233 | 1 | 0.8 | 0.5 | 0.196 | 0.85 |
| 10 | REP-CORRST-BN | STRESSCORR | replication | 0.200 | 1 | 0.9 | 0.5 | 0.190 | 0.80 |
| 11 | REP-VOV-BN | VOVREP | replication | 0.200 | 1 | 0.85 | 1 | 0.190 | 0.50 |
| 12 | TRT-USOPEN-CRY | CRYSESS | per-asset trait | 0.133 | 1.5 | 0.85 | 1 | 0.190 | 0.40 |
| 13 | TRT-TFCLOSE | TFLATE | per-asset trait | 0.133 | 1.5 | 0.8 | 1 | 0.180 | 0.55 |
| 14 | AUD-V1CP-CORR-L | BOOKFWD | desk audit (later read) | 0.200 | 1 | 0.8 | 0.5 | 0.170 | 0.80 |
| 15 | AUD-KILLORD-L | KILLMON | mechanical (later read) | 0.100 | 2 | 0.7 | 1 | 0.160 | 0.50 |
| 16 | REP-DECAY-DBT | FUNDDECAY | replication | 0.117 | 1 | 0.85 | 1 | 0.119 | 0.35 |
| 17 | TRT-USHRVAR-CRY | CRYSESS | per-asset trait | 0.117 | 1 | 0.85 | 1 | 0.119 | 0.40 |
| 18 | TRT-TFCLOSE-L | TFLATE | per-asset trait (later read) | 0.133 | 1.5 | 0.5 | 0.5 | 0.110 | 0.30 |
| 19 | TRT-USOPEN-CRY-L | CRYSESS | per-asset trait (later read) | 0.133 | 1.5 | 0.5 | 0.5 | 0.110 | 0.30 |
| 20 | MEC-TFPREOPEN-L | TFLATE | post hoc re-test (later read) | 0.030 | 2 | 0.6 | 1 | 0.056 | 0.85 |

Families are registry `family` labels mapped to research/ledger/trials.yaml by its regexes:
- TRAIT, DESKAUD and FCAP map to FORECAST;
- the BOOKFWD later reads use label BOOKV1-AUD (the premise maps it; BOOK if no regex matches);
- the KILLMON and RISKIN D-ids are descriptive (DESKAUD, no trial count).

The programme primary of TFLATE is TRT-TFPREMKT, not one of the equal-EIV later reads: it is the only TFLATE id that runs now, and it carries the decision SESSIG's post hoc pre-open finding points at.

---

### 1. OSA-FPHI-REFIT (FUNDDECAY primary): does a refitted pooled decay constant make the desk's 24 h funding cost honest?

- **Claim.** A single pooled phi per 8 h, fitted on Bybit allperp IS decile-extreme origins (2025-03-01 .. 2026-06-30) by minimising the median abs ln(realised 24 h payer funding / decay cost), makes `decay_cost` calibrated in the clean holdout, where the desk's 0.85 overstates.
- **H0 / H1.** HO median ln(realised / decay_refit) outside [ln 0.8, ln 1.25] or no better than 0.85 / the HO median is inside [ln 0.8, ln 1.25] with its 90 % day-cluster interval inside, and the paired abs-log-error gain over phi 0.85 has day-bootstrap p < 0.05. IS must show the same (in-sample fit, reported for completeness). Contradicts iff the refit's HO interval lies wholly outside the band on the same side as 0.85.
- **Comparator.** `desk.xs.decay_cost` (phi 0.85, mu = trailing 90-day mean, readaud.fread decay7); H-AUD-DECAY (supports both segments on Binance); H-TRT-FPHI (no per-coin phi; 'refit the pooled phi instead').
- **Data.** data/research/allperp/funding (1,127 perps incl. closed); origins daily 00 UTC; payer side from the last print's sign; trailing-90-day signed decile flag. Pilot: 171,549 IS / 61,934 HO extreme symbol-days, 646 HO symbols.
- **Statistic.** Median ln ratio; paired abs-log-error difference.
  - Arms: phi per funding interval (1 / 2 / 4 / 8 h; 60 / 18 / 445 / 590 perps); mu on 30 days; Binance (repl2b fread_bn_origins) and Deribit (8h sums of 1h prints) with the Bybit-fitted phi; the 7-day horizon; top vs bottom decile.
- **Test.** Day-cluster bootstrap (2,000); symbol-cluster companion.
- **Segments.** IS fit 2025-03 .. 2026-06; HO 2026-07-01 .. 12-21 (24 h windows close by 12-22).
- **IP-1.** HO power is high but the HO is one funding regime, so OSA-FPHI-REFIT-L reads 2027 H1.
- **Family.** DESKAUD -> FORECAST.
- **Prior.** Analyst 0.55 (three venues agree on the direction; one constant may not fit 1 h and 8 h perps alike) -> **0.183**; the 0.20 cap applies only with HO power >= 0.5 stated (judged 0.75), otherwise 0.10.
- **Realistic power.** About 174 HO day clusters, 650 symbols; if the true calibration error under the refit is within +-ln 1.1, the 90 % interval half-width is about 0.03-0.05 log, so power about 0.75 (the interval arm can fail on 1 h perps).
- **Cost break-even.** A refit matters if it moves the printed 24 h cost by at least 20 % at decile extremes (the H-AUD-DECAY bar).
- **Decision changed.** FUNDING_PHI_8H in desk/xs.py (desk), and the funding cost line any server package uses (user).
- **Null teaches.** No single AR(1) constant fits: the cost line should be labelled a run-rate bound, or use an interval-specific or empirical decay table.

### 2. OSA-CORR-STRESS (STRESSCORR primary): does a stress-hour label find the same-bet exceptions better?

- **Claim.** At Monday origins, a coin's trailing stress-hour correlation to BTC (stress hours of the last 2,160 h) ranks its next-720 h stress correlation (H-AUD-CORR's outcome) better than the live rule's trailing all-hour 720 h correlation does.
- **H0 / H1.** Paired difference in Spearman (stress-hour minus all-hour estimator, against the next-720 h stress correlation) <= 0 / > 0 with week-cluster p < 0.05 in both segments, and the stress-label misclassification of the 0.7 cut at least 25 % lower. Contradicts iff the difference's ub95 < 0 in a segment.
- **Comparator.** The live rule (risk.yaml live_small.correlation; gateaud.corr); H-AUD-CORR (0.86 / 0.72 of non-btc_beta perps co-move in stress).
- **Data.** casclong/by1h (775 perps incl. stopped); BTC stress hours (pilot: 207 / 514 IS, 100 / 142 HO per half). Units: 460 IS / 495 HO.
- **Statistic.** Spearman difference, paired by origin; 0.7-cut confusion table.
  - Arms: per-sector exceptions; Binance 1h; a 1,440 h window.
- **Test.** Week-cluster bootstrap; Fisher companion.
- **Segments.** IS Monday origins 2025-03 .. 2026-06 (after 2,160 h burn-in); HO 2026-07 .. 11-18 (outcome windows close by 12-18).
- **Family.** DESKAUD -> FORECAST.
- **Prior.** Analyst 0.5 -> **0.167**; 0.20 cap only with HO power >= 0.5 stated (judged 0.55). Counter-reading: if the stress subset is read as a conditioner, 0.02 (disclosed).
- **Realistic power.** HO about 20 origins x 495 coins, week design effect large; per-origin Spearman SE about 0.045. Judged 0.55.
- **Cost break-even.** Matters if at least 10 % of candidate pairs change same-bet status at the 0.7 cut.
- **Decision changed.** The same-bet rule's estimator (stress-hour correlation, or 'all crypto is one bet in stress'), a new risk version (user).
- **Null teaches.** Trailing stress correlation adds nothing over all-hour correlation: if a fix is wanted, it is the blunt one (one crypto bet).

### 3. REP-VOV-ALLPERP (VOVREP primary): does TRT-SIGBIAS survive closed perps?

- **Claim.** SIGAUD's frozen per-coin bias statistic b, computed on daily log returns against the house daily sigma, persists half to half on the survivorship-free allperp crypto panel (closed perps included), beyond ln turnover, ln sigma and ln age.
- **H0 / H1.** Partial Spearman <= 0 / >= 0.3 with lb90 > 0.1 in both segments (SIGAUD's rule). Contradicts iff ub95 < 0.1 in a segment.
- **Comparator.** TRT-SIGBIAS (0.34 / 0.51 on Bybit, 1h-based daily RV); REP-VOV-TF supports (0.44); REP-SIGBIAS-FUT does not (0.156 / 0.097).
- **Data.** data/research/crytrait/panel_daily.parquet (frozen; 419 IS / 494 HO coins at CRYTRAIT's floors; TradFi and gold tokens excluded).
- **Statistic.** Partial Spearman. Arms: closed vs surviving; age < 180 days; the level arm (expected null).
- **Test.** Coin bootstrap; Fisher companion.
- **Segments.** CRYTRAIT's halves: IS 2024-12-01 / 2025-09-01 / 2026-07-01; HO 2026-07-01 / 10-01 / 12-29.
- **Family.** TRAIT -> FORECAST.
- **Prior.** Analyst 0.6 -> **0.200**.
- **Realistic power.** IS n 419, about 270 days per half: power 0.8 at an observed 0.34. HO halves hold about 90 daily returns per coin, so b's reliability falls (daily r^2 replaces 1h RV): observed about 0.25-0.35 at the parent's 0.51 -> power about 0.45. Joint 0.36.
- **Cost break-even.** As REP-VOV-TF: an allowance matters if it moves the top quintile's stop by >= 0.25 sigma.
- **Decision changed.** Whether the vol-of-vol trait is safe to build on for a server package's universe (closed perps are what a live universe loses), and SIGAUD's 'tail allowance = TAILX' reading.
- **Null teaches.** The crypto trait was a survivor property.

### 4. OSA-FPHI-REFIT-L (FUNDDECAY, later read)

- The refitted phi frozen at the parent's run; one part, origins 2027-01-04 .. 06-23 on Bybit lake funding (92 symbols) and allperp if refreshed; read on or after 2027-07-01. Same band rule. Prior 0.183. Power about 0.7 on the lake symbols.

### 5. TRT-STRESSCORR (STRESSCORR): is a coin's stress beta its own?

- **Claim.** A coin's stress-hour correlation to BTC, residualised on its all-hour correlation, persists from the first to the second half of each segment, beyond ln sigma, ln turnover and ln age.
- **H0 / H1.** Partial Spearman <= 0 / >= 0.2 with lb90 > 0.1 in both segments. Contradicts iff ub95 < 0.1 in a segment.
- **Comparator.** H-AUD-CORR (pooled); D-SECT-1 (sector labels).
- **Data.** by1h; units 460 / 495; stress hours >= 60 per coin-half.
- **Test.** Coin bootstrap; Fisher companion. Arms: Binance; sector dummies in the controls.
- **Segments.** IS halves 2024-12 .. 2025-07 / 2025-07 .. 2026-06; HO 07-01 .. 10-01 / 10-01 .. 12-18.
- **Family.** TRAIT -> FORECAST.
- **Prior.** Analyst 0.45 -> **0.150**.
- **Realistic power.** SE about 0.047; per-coin stress correlation from 100-500 hours, reliability of the residual about 0.3-0.5, so a true 0.5 shows as 0.15-0.25: power 0.55 per segment, 0.45 joint (IS halves are unequal in stress hours).
- **Cost break-even.** As OSA-CORR-STRESS.
- **Decision changed.** Whether per-coin exceptions to 'one bet in stress' are licensed.
- **Null teaches.** Stress beta is a market state: one crypto bet in stress.

### 6. TRT-TFPREMKT (TFLATE primary): is the pre-market jump a property of the symbol?

- **Claim.** A TradFi perp's mean |z| over the 06:00-09:00 ET bars on NYSE days (house sigma, DST-aware) persists between TFTRAIT's halves, beyond its cash-hour variance ratio, mean ln sigma and its open-bar |z| (TRT-TFGAP's quantity).
- **H0 / H1.** Partial Spearman <= 0 / >= 0.3 with lb90 > 0.1. Contradicts iff ub95 < 0.1.
- **Comparator.** TRT-TFGAP (0.62); SESSIG's post hoc pre-open stop finding (10-20 % vs 0.2-2.4 %).
- **Data.** eq/klines/1h; TFTRAIT's halves 07-01 .. 10-15 / 10-16 .. 11-30; units about 159-203.
- **Test.** Symbol bootstrap; Fisher companion. Arms: stocks vs ETFs; earnings weeks excluded if a calendar exists (data gap).
- **Segments.** One clean_holdout row with an internal split (no usable IS, D-TF-1H-QA); IP-1 later read MEC-TFPREOPEN-L covers the decision in 2027.
- **Family.** TRAIT -> FORECAST.
- **Prior.** Analyst 0.45 -> **0.150**.
- **Realistic power.** n about 200 (SE 0.074); the open-bar trait showed 0.62, pre-market likely weaker and confounded by the open: power about 0.65 at an observed 0.45.
- **Cost break-even.** A pre-open allowance matters if the top quintile's pre-open |z| exceeds 1.5.
- **Decision changed.** A per-symbol rule against placing TradFi stops or entries in 06:00-09:30 ET (user / desk), on top of the pending session factor.
- **Null teaches.** The pre-open risk is pooled (a time-of-day rule, not a symbol rule).

### 7. REP-TFGAP-L (TFLATE, IP-1 later read)

- TRT-TFGAP's statistic frozen; predictor = each symbol's 2026 H2 full-period open-bar |z| residual (known now), target = its 2027-01-04 .. 06-25 value; partial >= 0.3 with lb90 > 0.1. Universe: the 30 lake TradFi perps, or about 250 with the klines refresh (data gap 1). Read on or after 2027-07-06. Prior 0.200. Power 0.50 (lake) / 0.95 (refresh), at a shrunk 0.45.

### 8. REP-VOV-TF-L (TFLATE, IP-1 later read)

- REP-VOV-TF's statistic frozen; 2026 H2 b residual against 2027 H1 b, as above. Prior 0.200. Power 0.25 (lake) / 0.80 (refresh) at a shrunk 0.30. Read on or after 2027-07-06.

### 9. AUD-V1CP-VOL-L (BOOKFWD primary): does v1c' hit its 10 % vol target forward?

- **Claim.** On the v1c' forward marks 2027-01-04 .. 06-26, realised annualised vol (calendar days, sqrt 365) divided by TGT 10 % lies in [0.8, 1.25] with its 90 % block-bootstrap interval inside.
- **H0 / H1.** Ratio outside / inside the band as stated. Contradicts iff the interval lies wholly outside.
- **Comparator.** D-V1C-LKCAL (book 1.02-1.07 historically; crypto normaliser noisy, 26 % of IS days outside [0.7, 1.4]).
- **Data.** bookv1_prime forward producer (first-seen marks).
- **Family.** BOOKV1-AUD (premise maps).
- **Prior.** Analyst 0.7 -> **0.233** (audit).
- **Realistic power.** About 174 book days; relative SE of vol about 0.07-0.09 with fat tails and autocorrelation: power 0.85 if the truth is 1.05.
- **Decision changed.** The book's vol target and the FcP / K2 drawdown expectations that assume it (user).
- **Null teaches.** The normaliser misses its target out of sample: drawdown thresholds built on 10 % vol are mis-scaled.

### 10. REP-CORRST-BN (STRESSCORR): does H-AUD-CORR hold on Binance?

- **Claim.** H-AUD-CORR's statistic unchanged (gateaud.corr), on Binance 1h perps: s >= 0.30 with lb95 > 0.15 in both segments.
- **Data.** casclong/bn1h (98 IS units at the pilot's halves, more with 2021-2023 / 2023-2026; 163 HO). D-BN1H-QA first.
- **Family.** DESKAUD -> FORECAST.
- **Prior.** Analyst 0.75 -> 0.25, capped **0.200**.
- **Realistic power.** 0.8 (the parent's shares are far above the bar).
- **Decision changed.** Venue-general evidence for the same-bet fix in a server package on another venue (user).
- **Null teaches.** The miss is Bybit-specific (listing mix).

### 11. REP-VOV-BN (VOVREP): TRT-SIGBIAS on Binance 1h since 2021

- **Claim.** SIGAUD's frozen b on Binance 1h, house sigma rebuilt on Binance bars, persists half to half beyond SIGAUD's controls.
- **H0 / H1.** As REP-VOV-ALLPERP.
- **Data.** bn1h after D-BN1H-QA (flat filler 0.33 %); IS halves 2021-2023 / 2023-2026H1 (premise counts), HO halves as above (163 units).
- **Prior.** Analyst 0.6 -> **0.200**.
- **Realistic power.** IS about 100-150 units (SE 0.09-0.1; power 0.6 at 0.34 shrunk to 0.25: about 0.5); HO 163 (power 0.9). Joint 0.5.
- **Decision changed.** Venue-general basis for a per-coin tail-shape term in a server package.
- **Null teaches.** The trait is Bybit's (listing mix, venue liquidity).

### 12. TRT-USOPEN-CRY (CRYSESS primary): is the US-open hour a crypto coin trait?

- **Claim.** A coin's mean |z| in the bar containing 09:30 ET on NYSE days (house sigma) persists half to half beyond its vol-of-vol b, ln sigma, ln turnover and ln age.
- **H0 / H1.** Partial Spearman <= 0 / >= 0.2 with lb90 > 0.1 in both segments. Contradicts iff ub95 < 0.1.
- **Comparator.** TRT-TFGAP (TradFi 0.62); H-WS16-6 (pooled entry timing).
- **Data.** by1h; 460 / 495 units; 260 / 261 / 66 / 63 open days per half.
- **Test.** Coin bootstrap; Fisher companion. Arm: Monday opens; Binance.
- **Family.** TRAIT -> FORECAST.
- **Prior.** Analyst 0.4 -> **0.133**.
- **Realistic power.** HO halves hold about 63 open bars per coin: reliability about 0.3, so a true 0.5 shows as about 0.15-0.2: HO power 0.45, IS 0.9 (260 days). Joint 0.40. IP-1: TRT-USOPEN-CRY-L.
- **Cost break-even.** Matters if the top quintile's open-hour |z| exceeds the pooled by >= 0.5.
- **Decision changed.** A per-coin open-hour term for crypto entries and stops held into the US open (desk / user); otherwise pooled timing only.
- **Null teaches.** The US-open peak on crypto is a market state, not a coin property.

### 13. TRT-TFCLOSE (TFLATE): is the US-close hour a symbol trait?

- **Claim.** Mean |z| of the 15:00-16:00 ET bar on NYSE days persists between TFTRAIT's halves, beyond L_cash, ln sigma and the open-bar |z|.
- **H0 / H1, test, data, segments.** As TRT-TFPREMKT. Arm: the 16:00-17:00 ET post-close bar (earnings releases).
- **Prior.** Analyst 0.4 -> **0.133**. Realistic power 0.55 (n about 200).
- **Decision changed.** Stops held into the close; MOC-hour entry timing (user / desk).
- **Null teaches.** The close is part of the cash-hour ratio.

### 14. AUD-V1CP-CORR-L (BOOKFWD): are v1c''s clusters still diversifying?

- **Claim.** Daily correlation of the crypto cluster's and the FUT cluster's vol-scaled contributions over 2027-01-04 .. 06-26 is below 0.30 (ub95 < 0.30); arm: on the worst 10 % of book days.
- **Comparator.** SQUEEZE-HEDGE, FUT-TAIL; D-V1CP-STRESS (history).
- **Prior.** Analyst 0.6 -> **0.200**. Realistic power 0.8 (SE about 0.075). Read on or after 2027-07-01.
- **Decision changed.** The equal-risk-per-cluster allocator's diversification assumption (user).
- **Null teaches.** The clusters co-move: the book's vol and drawdown expectations need a correlation term.

### 15. AUD-KILLORD-L (KILLMON): does the forward stream show the exit-order gap?

- **Claim.** For trend_zoo_ew and trend_tsmom30 paper streams (trend_sleeves.stream), once the first 100 trades entered after FORWARD_START have all closed, the mean R of the first 100 by exit order is below the mean R of the same 100 by entry order by >= 0.15 R, pooled over the two sleeves.
- **Comparator.** D-KILL-1R (synthetic median gaps 0.23 / 0.38 at +0.10 R).
- **Data.** The forward stream; read when both cohorts close (judged 2027-06 .. 08; refuses earlier). Entries already closed at registration are disclosed as seen-count only.
- **Family.** DESKAUD -> FORECAST.
- **Prior.** Analyst 0.6 -> 0.2, capped **0.100** (mechanical).
- **Realistic power.** One realisation per sleeve; judged 0.5 from D-KILL-1R's synthetic spread.
- **Decision changed.** Evidence for the cohort definition in H-WS16-15 / -17 (user).
- **Null teaches.** The forward regime holds winners shorter (or stops later): the exit-order bias is smaller than history says.

### 16. REP-DECAY-DBT (FUNDDECAY): does the 0.85 decay cost overstate on Deribit too?

- **Claim.** H-AUD-DECAY's statistic on Deribit BTC / ETH (8h values from 1h prints): median ln(realised 24 h / decay cost) < ln 0.8 with p < 0.05 in both segments.
- **Prior.** Analyst 0.35 (Deribit's 24 h ratio to the run-rate is 0.63-0.69, the decay cost already near 0.75-0.85 of the run-rate) -> **0.117**. Realistic power 0.35 (HO 69 episodes).
- **Decision changed.** Venue scope of the decay label (desk). **Null teaches.** On large coins with continuous funding the 0.85 decay is about right.

### 17. TRT-USHRVAR-CRY (CRYSESS): is a coin's US-session variance share its own?

- **Claim.** The share of a coin's daily realised variance in 13:30-20:00 UTC (DST-aware NYSE cash hours) persists half to half beyond ln sigma, ln turnover, ln age and its US-open |z|.
- **H0 / H1.** Partial >= 0.2 with lb90 > 0.1 both segments. Arm: the Asia-open hour.
- **Prior.** Analyst 0.35 -> **0.117**. Realistic power 0.40.
- **Decision changed.** Whether a crypto session factor in the stop sigma needs a per-coin term (desk). **Null teaches.** Crypto's session profile is pooled.

### 18. TRT-TFCLOSE-L (TFLATE, IP-1 later read)

- TRT-TFCLOSE's statistic, 2026 H2 vs 2027 H1, as REP-TFGAP-L. Prior 0.133. Power 0.30 (lake) / 0.8 (refresh). Read on or after 2027-07-06.

### 19. TRT-USOPEN-CRY-L (CRYSESS, IP-1 later read)

- 2025-07 .. 2026-12 statistic vs 2027-01-04 .. 06-25 on the lake's crypto 1h perps (25 long-history plus 2026 listings, about 60 with both windows; premise counts). Prior 0.133. Power 0.30. Read on or after 2027-07-06.

### 20. MEC-TFPREOPEN-L (TFLATE, post hoc re-test, later read)

- **Claim.** On 2027-01-04 .. 06-25 TradFi 1h bars (lake 30, or all with the refresh), simulated k = 3 house-sigma stops placed at bar opens in 06:00-09:30 ET are hit within 4 h at least 3x as often as stops placed in 10:00-15:00 ET, with symbol-day cluster lb95 of the ratio > 1.5.
- **Comparator.** SESSIG (post hoc: 10-20 % vs 0.2-2.4 %), so the claim is post hoc.
- **Prior.** Analyst 0.55 -> 0.183, capped **0.030**. Realistic power 0.85 (about 3,600 pre-open placements on 30 symbols).
- **Decision changed.** No TradFi stop placement in the pre-open (desk / user). **Null teaches.** The 2026 pre-open finding was a regime artefact.

## 7. Exact checks (no prior; registered as descriptive D-ids)

| # | id | question | method | data | decides |
|---|---|---|---|---|---|
| 1 | **D-KILL-COHORT** | What are the false-kill and miss rates of the alternative kill rules? | D-KILL-1R's sequence builder, seed and blocks reproduced exactly; on the same 1,000 sequences per (sleeve, m in +0.10 / 0 / -0.10 / -0.30 / historical): (a) the live rule; (b) entry cohort: first 100 entered trades, judged when all have closed, then UB95 at 300 / 1,000 entered; (c) closed plus open trades marked to market at each check; (d) UB95 only, on entry cohorts; report P(kill by 300 / 1,000 entered), median trades and calendar days to a kill, P(no kill at -0.10 / -0.30) | pktaud er_trades (sha a2e15845...), deskfix9 | the user's pending cohort choice for H-WS16-15 / -17 |
| 2 | **D-KILL-SEQ** | Can a sequential test on daily marked R hold false kills below 10 % at +0.10 R and still kill a -0.30 R sleeve? | the sleeve's daily marked-to-market R (closed and open, entry-day clustered), one-sided SPRT (H0 m = +0.10 vs H1 m = -0.20) with thresholds set on the simulation for P(false kill) <= 0.10, and a 4-look O'Brien-Fleming group-sequential arm; operating characteristics on D-KILL-COHORT's sequences | same | a replacement rule specification, if the user wants one (new registration) |
| 3 | **D-K1-OC** | Do BOOK_V1's K1 and K2 misfire at the de-biased expectation? | K1 crypto (v1c' six coins, about 100 exits a year, exit-ordered as coded and entry-cohort) and K1 FUT (vol-scaled daily return / TGT on active days) at V11 0.47 and S_d3 0.90 (p10 / p90 arms); K2 P(max DD > 18.11 % within 181 days) at S_d3; block bootstrap of the de-biased analog | V11U / V1CH analog, D-V1C-DEBIAS3 outputs, bookv1 | the FcP read's kill log interpretation (desk / user) |
| 4 | **D-STOPCAP-ORDER** | Is H-STOP1's upward drift an exit-order effect? | replay of the pinned posterior (GATEAUD's replay) with (a) winners in exit order, as coded, (b) only winners of fully closed entry cohorts, (c) MAE floor 0.05 / 0.25 / 0.5 sigma; the cap path and its gap | pktaud er_trades, stop_posterior (sha 6d002aee...) | the pending user choice (keep, cap at 4.0, raise the MAE floor, or cohort the input) |
| 5 | **D-LIQ-STOP** | Can a live or paper stop sit beyond the liquidation price? | margin mode from the account config in the live journal (read-only files); per live trade (15) the liquidation price from entry, leverage 10, Bybit's maintenance-margin tier and the account's equity / open positions at entry (cross) or the position margin (isolated); stop vs liquidation distance; the risk.yaml worst case (10 % stop, 3 open, USD 400 gross, margin_buffer 1.5) | data/live/done, data/live/state.json, journal, risk.yaml | a liquidation-distance check in at-risk (user; crate change) |
| 6 | **D-RISKCFG-BIND** | How often does each unaudited limit bind? | over paper and replay risk decisions in data/exec and the live journal: rejections by reason for daily_loss_limit_pct, max_gross_exposure_x, max_open_positions, cluster cap, max_stop_distance_pct, slot_replacement_hurdle_r, min_obs fail-closed (young listings counted btc_beta), margin_buffer | data/exec/decisions, data/live | which limits are live constraints vs inert (note only; changing any is a user decision) |
| 7 | **D-V1CP-STRESS** | How do v1c''s clusters co-move in stress, historically? | daily and weekly correlation of crypto vs FUT cluster contributions, unconditional and on the worst 10 % of book days, BTC drawdown > 20 % days, VIX > 30 days (data/raw/ext); IS 2021-2026H1 and HO | bookv1 daily, bookx streams, ext VIX | AUD-V1CP-CORR-L's context |
| 8 | **D-V1CP-DD** | What drawdown should the FcP read expect? | p50 / p90 / p95 max DD and time under water over 181 days at S_d3 (and its 80 % band) from the de-biased analog's block bootstrap; the probability the 18.11 % clause binds | D-V1C-DEBIAS3 analog | the desk's expectation for 2027-06-26 |
| 9 | **D-DDP95** | Does a trailing block-bootstrap p95 of 26-week max DD under-cover? | for each BOOKX stream with >= 4 years, semiannual origins 2008-2026: the p95 from the trailing 3 years vs the next 26 weeks' realised max DD; exceedance share by family and by origin (families from D-BOOKX-FAM) | bookx streams (sha 54d7badb...) | whether '2 x p95' thresholds (K2 15.0 %, FcP 18.11 %) are meaningful (user) |
| 10 | **D-BOOKX-FAM** | How many independent strategies do the 323 BOOKX streams hold? | hierarchical clustering (ONC) of stream returns; family labels and effective N | bookx streams | D-DDP95's clusters |
| 11 | **D-BN1H-QA** | Is Binance 1h clean for VOVREP and STRESSCORR? | flat filler runs (>= 3 bars), zero-volume bars, gaps, duplicate ts; merge rule for the 7 refresh files; units per declared half | casclong/bn1h | VOVREP / STRESSCORR premises (REPL's filler lesson) |
| 12 | **D-TF-LAKE30** | Which TradFi perps can the 2027 reads use? | the 30 lake TradFi 1h symbols: first bar, gaps, overlap with TFTRAIT's units; the collector's TradFi coverage through 2027 H1 | lake bars, eq klines | TFLATE's later-read universe and power statement |
| 13 | **D-STRESS-HRS** | Stress hours and per-coin counts | stress hours per half under H-AUD-CORR's definition and the proxy's; per-coin stress-hour counts after listing; units at the 60-hour floor | by1h, bn1h | STRESSCORR premise |
| 14 | **D-FPHI-QA** | Are allperp funding prints usable for a decay refit? | intervals and switches per perp, gaps, zero runs, closed perps' last prints; decay_cost equals readaud decay7 on test origins; origin counts per interval cell | allperp funding | FUNDDECAY premise |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, about 2-3 at a time)

**No job may run from 2026-12-30 20:30 UTC to 2027-01-01 02:00 UTC** (the BiG360 scanner window, queue 13). At 03:45 UTC FUTPANEL had just finished (d98944f); IDEATION-14 held the only light slot in use.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **KILLMON** (D-KILL-COHORT, D-KILL-SEQ, D-K1-OC, D-STOPCAP-ORDER; register AUD-KILLORD-L first) and **RISKIN** (D-LIQ-STOP, D-RISKCFG-BIND) | now | light, `--mb 800 --threads 1`; KILLMON 2-3 h (D-KILL-1R took 72 min for 10,000 sequences; reuse them), RISKIN minutes | reads only stored trades and the live journal; no process touched |
| 2 | **TFLATE** (D-TF-LAKE30 premise; register all six ids; run TRT-TFPREMKT, TRT-TFCLOSE) | next free slot; **registration before 2027-01-04** in any case | light, `--mb 1000`; 1-2 h | eq klines HO (0.9 M rows) |
| 3 | **BOOKFWD** (D-V1CP-STRESS, D-V1CP-DD, D-BOOKX-FAM, D-DDP95; register AUD-V1CP-VOL-L and AUD-V1CP-CORR-L) | today; **registration before 2027-01-04** | light, `--mb 1000`; 1-1.5 h | BOOKX streams 1.7 M rows |
| 4 | **FUNDDECAY** (D-FPHI-QA premise; OSA-FPHI-REFIT, REP-DECAY-DBT; OSA-FPHI-REFIT-L with the block) | today | light, `--mb 800`; about 1 h | 1,127 small files, read per symbol |
| 5 | **STRESSCORR** (D-STRESS-HRS, D-BN1H-QA; OSA-CORR-STRESS, TRT-STRESSCORR, REP-CORRST-BN) | today if a slot frees by about 14:00 UTC, else after the window | light, `--mb 1200`; about 2 h | 775 + 180 hourly files, per symbol |
| 6 | **VOVREP** (REP-VOV-ALLPERP, REP-VOV-BN) | today or after the window | light, `--mb 1000`; about 1.5 h | shares D-BN1H-QA |
| 7 | **CRYSESS** (TRT-USOPEN-CRY, TRT-USHRVAR-CRY; TRT-USOPEN-CRY-L with the block) | after the window unless a third slot is free | light, `--mb 1000`; 1-1.5 h | reuses by1h |

Items 1-4 fit before 20:30 UTC with two slots. TFLATE and BOOKFWD must at least be registered before 2027-01-04 (their 2027 windows start then); if they slip past 20:30, register them between 2027-01-01 02:00 and 01-03.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Refresh the TradFi 1h klines** (eq/klines/1h ends 2026-12-01) and collect continuously (Bybit public REST) | about 5-10 MB a month | REP-TFGAP-L, REP-VOV-TF-L, TRT-TFCLOSE-L, MEC-TFPREOPEN-L on about 250 symbols instead of 30 (power 0.25-0.5 -> 0.8-0.95); also REP-TAILX-TF-L (IDEATION-13 gap 2) | **medium-high** (decide before the reads are registered) |
| 2 | **Disk path** (HF archive pending HF_TOKEN; 24.7 GB of flowmaintain undo copies); the 20 GB floor about 2027-01-13 | frees 18-40 GB | every later read here needs lake funding and 1h bars through 2027-07 | **high** |
| 3 | Keep the bookv1_prime forward producer and the Deribit / Bybit funding updaters running through 2027-07; the ZEC slot decision (V1CFWD 12d) | - | AUD-V1CP-VOL-L, AUD-V1CP-CORR-L, OSA-FPHI-REFIT-L, REP-FCAP-DBT-L | watch |
| 4 | A refresh of casclong/by1h (ends 2026-12-18) for 2027 crypto session reads | about 50 MB | TRT-USOPEN-CRY-L on 500 coins instead of about 60 lake coins | low |
| 5 | OKX klines and funding history; Binance mark prices; a Binance liquidation stream | free, MB-GB | OKX / Binance replications of the mark / last gap trait and bankruptcy-price prints (DATA ideas) | low |
| 6 | A TradFi earnings calendar (free) | KB-MB | earnings arms of TRT-TFPREMKT / TRT-TFCLOSE (post-close bar) | low |
| 7 | Off-disk backup of the option history (chosen; HF_TOKEN pending; D-OPT-HASH manifest ready) | about 0.7 GB | protects irreplaceable data | **high** (unchanged) |

## 10. Below the cut (kept for later rounds)

- A replacement kill rule as a registered rule change: only after D-KILL-COHORT / D-KILL-SEQ and the user's choice (a new H-WS16 version).
- A refitted phi in desk/xs.py: only after OSA-FPHI-REFIT, and as a new desk version.
- A per-coin stress label in at-risk: only if TRT-STRESSCORR and OSA-CORR-STRESS both support (a risk version, user).
- A per-coin crypto open-hour allowance: only if TRT-USOPEN-CRY supports.
- REP-TAILX-FUTD with a later read to 2028 if the user wants the futures tail question kept alive (POW today).

## 11. Caveats

- **Kill-rule numbers are simulations of history.** D-KILL-COHORT and D-KILL-SEQ inherit 2020-2026's regime mix and day clustering (as D-KILL-1R). They rank rules; they do not predict the forward path.
- **One funding regime in the holdout.** OSA-FPHI-REFIT's HO is 2026 H2. The later read is the regime test.
- **TradFi ids are holdout-only with an internal split**, as TFTRAIT. Their later reads on 30 lake symbols are weak without the klines refresh.
- **The same-bet ids test estimators, not the rule's purpose.** A supported stress label still needs a user decision on what 'same bet' should mean.
- **Two replications reuse coins already in their parents' samples** (REP-CORRST-BN and REP-VOV-BN on Binance; same coins, different venue). V is set at 1.
- **Survivorship.** by1h includes stopped perps; bn1h is today's Binance files (survivorship disclosed); allperp includes closed perps.
- **One post hoc candidate** (MEC-TFPREOPEN-L) is priced at 0.03 and disclosed.

## 12. Raw idea index (88)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | pooled phi refit for the desk's funding decay cost | KEEP | OSA-FPHI-REFIT |
| R02 | stress-hour vs all-hour correlation for the same-bet rule | KEEP | OSA-CORR-STRESS |
| R03 | TRT-SIGBIAS on the survivorship-free allperp daily panel | KEEP | REP-VOV-ALLPERP |
| R04 | the refit in 2027 | KEEP | OSA-FPHI-REFIT-L |
| R05 | stress beta as a coin trait | KEEP | TRT-STRESSCORR |
| R06 | TradFi pre-market jump trait | KEEP | TRT-TFPREMKT |
| R07 | TRT-TFGAP in 2027 | KEEP | REP-TFGAP-L |
| R08 | REP-VOV-TF in 2027 | KEEP | REP-VOV-TF-L |
| R09 | v1c' forward vol vs the 10 % target | KEEP | AUD-V1CP-VOL-L |
| R10 | H-AUD-CORR on Binance | KEEP | REP-CORRST-BN |
| R11 | TRT-SIGBIAS on Binance 1h since 2021 | KEEP | REP-VOV-BN |
| R12 | crypto US-open hour as a coin trait | KEEP | TRT-USOPEN-CRY |
| R13 | TradFi US-close hour trait | KEEP | TRT-TFCLOSE |
| R14 | v1c' forward cluster correlation | KEEP | AUD-V1CP-CORR-L |
| R15 | exit-order gap on the forward trend stream | KEEP | AUD-KILLORD-L |
| R16 | decay overstatement on Deribit | KEEP | REP-DECAY-DBT |
| R17 | crypto US-session variance share trait | KEEP | TRT-USHRVAR-CRY |
| R18 | TRT-TFCLOSE in 2027 | KEEP | TRT-TFCLOSE-L |
| R19 | crypto US-open trait in 2027 | KEEP | TRT-USOPEN-CRY-L |
| R20 | pre-open TradFi stop hits in 2027 | KEEP | MEC-TFPREOPEN-L |
| R21-R34 | kill-rule cohort alternatives; sequential kill test; K1 / K2 operating characteristics; stop-cap exit order; stop vs liquidation; limit binding counts; book stress correlation; FcP drawdown expectation; bootstrap-p95 drawdown exceedance; BOOKX families; Binance 1h QA; lake TradFi coverage; stress-hour counts; allperp funding QA | D | D-KILL-COHORT, D-KILL-SEQ, D-K1-OC, D-STOPCAP-ORDER, D-LIQ-STOP, D-RISKCFG-BIND, D-V1CP-STRESS, D-V1CP-DD, D-DDP95, D-BOOKX-FAM, D-BN1H-QA, D-TF-LAKE30, D-STRESS-HRS, D-FPHI-QA |
| R35 | interval-specific phi | VAR | OSA-FPHI-REFIT arm |
| R36 | 30-day decay target | VAR | OSA-FPHI-REFIT arm |
| R37 | Binance / Deribit arms of the refit | VAR | OSA-FPHI-REFIT arm |
| R38 | stress beta on Binance | VAR | TRT-STRESSCORR arm |
| R39 | per-sector same-bet exceptions | VAR | OSA-CORR-STRESS arm |
| R40 | Monday US opens on crypto | VAR | TRT-USOPEN-CRY arm |
| R41 | Asia-open hour trait | VAR | TRT-USHRVAR-CRY arm |
| R42 | closed vs surviving; level arm | VAR | REP-VOV-ALLPERP arms |
| R43 | TradFi post-close bar | VAR | TRT-TFCLOSE arm |
| R44 | SPRT vs group-sequential | VAR | D-KILL-SEQ arms |
| R45 | K2 at S_d3 p10 / p90 | VAR | D-K1-OC arm |
| R46 | stop-cap MAE floor variants | VAR | D-STOPCAP-ORDER arm |
| R47 | per-coin funding phi | DUP | H-TRT-FPHI |
| R48 | decay audit Binance; printed field 2027 | DUP | H-AUD-DECAY, -L |
| R49 | run-rate overstatement on TradFi 2027 | DUP | H-REP-FREAD-TF-L |
| R50 | same-bet rule stress misses (Bybit); TradFi correlation | DUP | H-AUD-CORR, AUD-CORR-TF |
| R51 | tier flapping | DUP | H-AUD-TIERFLAP |
| R52 | stop slip budgets per tier | DUP | COSTAUD, AUD-STOPB-* |
| R53 | stop-cap drift direction | DUP | H-AUD-CAP |
| R54 | vol-of-vol on futures | DUP | REP-SIGBIAS-FUT |
| R55 | per-market trend persistence | DUP | TRT-V11-MKT |
| R56 | V11 haircut; de-biased v1c | DUP | D-V11-PARAM, D-V1C-DEBIAS3 |
| R57 | cluster normaliser calibration | DUP | D-V1C-LKCAL |
| R58 | re-entry block across sleeves | DUP | D-EXE-9 |
| R59 | kill rule on stop-correct trades | DUP | D-KILL-1R |
| R60 | 12:00 UTC entry timing | DUP | H-WS16-6 |
| R61 | FUT bad weeks across classes | DUP | FUT-TAIL |
| R62 | sector labels | DUP | H-AUD-SECT, -L |
| R63 | TradFi tails 2027 | DUP | REP-TAILX-TF-L |
| R64 | TradFi cash-hour trait, open slip, basis centre 2027 | DUP | TRT-TFSESS-L, MEC-TFOPEN-SLIP-L, TRT-BASISCTR-TF-L |
| R65 | daily loss limit as an overlay | LOW | count only (D-RISKCFG-BIND) |
| R66 | slot-replacement hurdle as an overlay | LOW | count only |
| R67 | TP overshoot / undershoot quantiles | LOW | LLM-facing, no rule consumer |
| R68 | learning gate -0.15 | LOW | expired |
| R69 | per-symbol TradFi sweep penalty | LOW | immaterial (TFTRAIT) |
| R70 | hold-R correlation on HO trades | LOW | seen in D-KILL-1R (post hoc, mechanical) |
| R71 | H-CORR-1 later read | LOW | no consumer |
| R72 | AUD-TFSTOP-SESS later read | LOW | gap about 0 |
| R73 | funding-regime incremental conditioners | EXH | POSFAC, FCAP-1 |
| R74 | option-implied inputs | EXH | 0.02 |
| R75 | COT crowding as a risk input | EXH | COTRISK |
| R76 | macro for vol | EXH | XMACRO |
| R77 | vol-forecast sizing of v1c / V11 | EXH | VOLMON |
| R78 | US-session share as an XS predictor | EXH | crypto XS (0.02) |
| R79 | futures daily tail-rate trait | POW | REP-TAILX-FUTD (HO about one breach per market) |
| R80 | v1c' drawdown inside the de-biased band | POW | one path |
| R81 | bootstrap-p95 exceedance as a hypothesis | POW | made D-DDP95 |
| R82 | K1 FUT forward read | POW | no kill expected in 26 weeks |
| R83 | crypto 4h-unit vol-of-vol | POW | no decision left (SIGAUD daily; TAILX 4h null) |
| R84 | TradFi klines refresh | DATA | data gap 1 |
| R85 | Binance mark / last gap trait | DATA | data gap 5 |
| R86 | OKX history replications | DATA | data gap 5 |
| R87 | Binance bankruptcy-price prints | DATA | data gap 5 |
| R88 | funding guard changes | CLOSED | META3 confirmed |
