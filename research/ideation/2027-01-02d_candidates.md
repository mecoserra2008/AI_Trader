# IDEATION-25 2027-01-02d: V11's risk number under asynchronous closes, a trend core for the crypto beta, the term structure and response curve of futures trend, trend on macro factors, option-implied trend timing, two desk leads, and eleven priced edge ideas (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the eleventh round priced under charter v4. Section 7 lists 12 exact checks (D-ids) that need no prior. **No heavy job may start inside the BiG360 nightly window (about 21:00 .. 01:30 UTC).** This round was written at 05:35-06:10 UTC on 01-02; its pilot was two light count scripts under the governor (peak well under 800 MB). No deadline binds this round: the one forward id (OSA-SHORTBR-TAIL-F) reads calendar 2027 from lake funding and may be registered any time before 2027-02-01 (after that its window no longer starts at the year's first print; section 6 item 18).

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md (as applied by the last rounds);
  - the charter v4 paragraph of research/PIPELINE.md and research/reports/meta4_2026-12-30.md as applied by IDEATION-24 (research/ideation/2027-01-02c_candidates.md, 53d0c0d), whose structure and CSV columns this file follows;
  - research/PIPELINE.md at origin 9e41b48 (running: CHML, this round; queue item 0: HOLSTRAD and FRISTRAD wait for D-TCAL-3; Done rows through V11HRP, FRAGIL, SPECQ, LEADS, CHREST, SIDEH, FLOWPTS + CHMOM, MLFILT, IDEATION-24, TFMRV, TFFDIV, DRVEXT and the 01-01 rows);
  - research/reports/dchk22_2027-01-02.md (the null-calibration census, the 0.5 power haircut for joint-cell and dependence-heavy rules, the capacity finding and the later-read data list), as summarised in its Done row and applied by IDEATION-24;
  - today's results through their Done rows, and for the two this round builds on most, through their bearing sections: research/reports/sideh_2027-01-02.md (bearing 2: 'the capacity case points to trend on the basket or BTC / ETH for the beta, with alts kept for their long tail; that needs its own test') and research/reports/v11hrp_2027-01-02.md (the IDM paragraph, the asynchronous-close rule and the bearing); the Done rows of chmom, flowpts, chrest, leads, specq, fragil, mlfilt, tfmrv, tffdiv;
  - research/hypotheses.yaml at origin (3,147 ids, copied to the session scratchpad), research/ledger/forward_reads.yaml at origin, research/hypotheses_results.jsonl at origin (verdict lines of the closest ids named in section 5, quoted below as seen);
  - research/reports/trendsr_2026-12-22.md (V11's sizing formula: N = NAV x SIGNAL/10 x 0.20 x (1/n) x IDM / (vol_abs x ...), IDM = 1/sqrt(w'Cw) on daily EWM correlations; g_vol and g_dd gates) and src/ai_trader/research/v11hrp/common.py (the engine's timing and the week-sum correlation helper).
  - Every id and programme name below was checked against the registry, research/hypotheses_pending, PIPELINE, the ledger and the ideation files of rounds 1-24: none collides (the first programme name for the desk leads, LEADS2, collided with an existing data folder and programme and was renamed CRLEAD).
- **Data hashes** (sha256[:16], computed by the pilot): data/research/sideh/trades.npz 467bdeec6b2ace62 (symbol, side, entry_ms, exit_ms read; **net_r never loaded**); optrel/days_BTC 724e9f248ba41f96; cotx/daily_r ffaf276ce0ecefc1; cotx/macro_pit 081da4895dcd0436; eq/big360.csv 1ebe6b7871798ad4; svix ext_BTC_smiles ae85ceb31d91e66b. The V11 engine (v11u.fastv11 on v11u.common.panel_frames) and EDGE20's stream are hashed by each premise.
- **Light pilot.** Two scripts under the governor (`.venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name ideation25`), rc 0. They returned **counts, spans and schemas only**:
  - SIDEH's frozen trade file: closed trades by era and side for BTC, ETH and SOL; holding-time quantiles (timing only); first bars per coin;
  - the OPTREL day file: rows per era with both front expiries fitted, and the second expiry's tenor;
  - the svix smile files (schema and span), the stock files in data/research/eq (counts and spans), big360.csv (schema, rows);
  - cotx daily_r (tickers, span), macro_pit (columns);
  - V11's engine universe: the official 46 markets by class, the equity names, live markets per year, week counts in IS and HO, the V11HRP premise keys.
  - **No outcome of any candidate was computed:** no return, R, P&L, Sharpe, volatility, variance ratio, IDM value, correlation, QLIKE or option price. The engine's setup ran (it builds signals and EWM correlations in memory); only names, classes, dates and counts were printed.
  - Registry, ledger, PIPELINE and results copies from origin were written to the session scratchpad.
- **Seen before writing (disclosed):** every verdict and number in the reports above, in particular:
  - **V11HRP:** HRP vs V11 net Sharpe IS 0.491 vs 0.379 (D +0.112, lines +-0.191), P1 +0.244, P2 -0.098, P3 +0.020, HO +0.706; **HRP realised vol 15.0 % vs V11 12.6 %, max DD 38.5 vs 25.9 %**; stream correlation 0.90; class budgets (Ags 0.35 vs 0.23, Equity 0.12 vs 0.21); **'asynchronous closes understate the correlation of cross-zone equity indices with US equity by 0.17'** (premise); daily-correlation arm +0.012, Ward +0.019; vol-matched +1.4 % a year;
  - **SIDEH:** hedged shorts - longs -0.572 R (t -2.80), trailing-beta hedge -0.589; residual mean hR +0.12 (t 1.08), **raw mean +0.31 -> +0.12 once the basket is removed ('about 60 % of raw R is basket beta')**; BTC-only hedge +0.251, beta hedge +0.146; the longs' top-10 trades carry their whole hedged sum; long-only book not better (shorts admitted average +0.56 R);
  - **TRENDSR / V11U / COMPA:** V0 IS Sharpe 0.33, V12 0.47, V11U official IS 0.566 (2005-26H1); H-TRENDSR-2a lookback x0.5 Sharpe 0.10; **H-COMPA-22 (static 12-month futures trend since 1988) supports IS, Sharpe 0.47, HO 0.52 (inconclusive); H-COMPA-23 (dynamic vs static trend) diff Sharpe 0.03 IS**; H-PAPERX-1 (TSMOM on U14) IS Sharpe 0.33 supports, HO -1.11 contradicts;
  - **crypto trend neighbours:** H-TR-7 / 8 / 9 (horizon factor fast / medium / slow, inconclusive; IS estimates +0.010 / +0.053 / +0.045), H-TR-17 (alt trend beyond BTC trend, inconclusive, t 0.97), **H-TR-22 (trend pays more at high DVOL: IS contradicts, t -2.23; HO inconclusive)**, H-WS08-9 (25d RR as a return signal, inconclusive both);
  - **LEADS:** the same-close cascade gap (-0.16 R72 net) is busy-close timing; the basket hedge removes it; 94 % of cascades are btc_beta-class ('a market-wide stop burst'); **FRAGIL:** post hoc p10 short-crowding breadth IS t 1.64, HO t 2.07 (seen lead); B_f and AR1 inconclusive;
  - **SPECQ:** DIR-SPECA-RATIO-BN +0.28 R per pair at the IS line, -0.16 with intrabar ratio bars, shifted-BTC-leg pairs +0.38 (the ratio null lesson).
  Where a candidate's target or its neighbour was seen, it says so and either moves to data nobody read or is priced as what it is (section 5, SEEN).
- Files: this report and `research/ideation/2027-01-02d_top20.csv` (IDEATION-24's columns; `judged_power` is the realistic power after DCHK22's haircut where it applies; `before_2030_utc` states the launch window).

## 0. Summary

- **Raw ideas screened: 73.** 18 are specified candidates (section 6). 12 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 18) | 18 |
| D | exact check: a premise, replay, count or census (section 7) | 12 |
| VAR | folded into a kept candidate as an arm | 12 |
| DUP | registered id, finished or running programme, forward read | 15 |
| LOW | no decision would use the answer | 2 |
| COST | cost break-even unreachable or unmeasurable at our fees | 2 |
| POW | underpowered on the data on disk | 4 |
| DATA | needs a download first (section 9) | 4 |
| EXH | on the exhausted list | 1 |
| SEEN | its target or its data were already seen | 3 |

- **Eight programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-24).

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | start |
|---|---|---|---|---|---|---|---|---|
| 1 | **V11VT**: does V11's risk number understate the book's co-movement under asynchronous closes (weekly-sampled vs daily-sampled book variance), does a weekly-correlation IDM forecast the book's risk better, and does sizing on it change the drawdown at equal realised vol? (trend; a desk number audit; macro clustering) | AUD-V11-VOLCAL | 0.300 | 3 (+2 D) | 0.53 | 0.20 | **0.78** | any free slot, 02:00-20:00 UTC |
| 2 | **BETATR**: on EDGE20's Binance universe L, how much of spec A's alt book is spanned by a three-instrument trend core (BTC, ETH, the point-in-time alt basket), is the core non-inferior at matched vol, and does a basket-hedged long-only alt sleeve add the long tail? (SIDEH's bearing; edge-first, capacity) | MEC-BASKTR-SPAN-BN | 0.260 | 3 (+1 D) | 0.32 | 0.13 | **0.56** | any free slot |
| 3 | **FUTHZ**: the horizon structure of trend on the 46 V11 futures (pooled MOP regression by lag, per period), a walk-forward speed tilt, and a short-horizon reversal sleeve (trend on TradFi futures at other horizons) | MEC-FUT-TSMTERM | 0.233 | 3 (+2 D) | 0.29 | 0.09 | **0.52** | any free slot |
| 4 | **V11SIG**: does the return per unit of V11's forecast saturate at strong signals (the cap at 20), across several model families with assumption checks? (many model families; rigorous ML) | MEC-V11-RESPCURVE | 0.233 | 2 (+1 D) | 0.25 | 0.08 | **0.36** | any free slot |
| 5 | **FUTPC**: is time-series momentum stronger in the 46 futures' principal-component portfolios than in the markets, and does a trend on those factors earn? (macro modelling with PCA / clustering) | MEC-FUT-PCTSM | 0.200 | 2 (+1 D) | 0.23 | 0.07 | **0.32** | any free slot |
| 6 | **VRPTR**: does BTC's front-end option state (D+1 implied vs realised; D+1 implied vs DVOL) mark better or worse next-week trend outcomes on the crypto book? (options for trend timing) | MEC-IVTS-TRGATE | 0.133 | 2 (+1 D) | 0.16 | 0.03 | **0.16** | any free slot |
| 7 | **CRLEAD**: two seen desk leads re-asked cleanly (LEADS' market-wide stop burst as a basket continuation signal; FRAGIL's short-crowding breadth, forward only) | DIR-STOPBURST-BASK | 0.030 | 2 (+1 D) | 0.05 | 0.01 | **0.09** | any free slot; the forward id before 02-01 |
| 8 | **V11CAP**: a mild equity-index cluster cap for V11 with a re-fitted vol target (V11HRP's bearing) | OVL-V11-EQCAP | 0.030 | 1 | 0.03 | 0.00 | **0.07** | after AUD-V11-VOLCAL |

- **What the screen found before any test:**
  1. **Gap analysis (section 4a): the last three rounds (IDEATION-22..24, 27 programmes) spent one programme on TradFi futures trend (V11HRP) and none on horizons, signals or the sleeve's risk number; none on a trend core for the crypto beta; none on option-implied trend timing; none used PCA or clustering to build signals rather than forecasts or weights; none on a weekly horizon.** Those were 14 card-point, Bybit-only-stream, option-calendar, COT and BTC-NQ programmes, most now closed as nulls. This round weights the gaps: four of eight programmes are TradFi futures trend, one is SIDEH's beta bearing, one is options for trend timing.
  2. **V11's risk number rests on daily correlations, and six of its ten equity markets close in other time zones.** The official 46 are FX 9, Ags 10, Equity 10, Bond 5, Metals 5, OilGas 5, Crypto 2; the equity names are ES, NQ, RTY, SXF (North American closes) and **FDAX9, FESX9, LFT9 (European), NIY, HSI, YAP4 (Asian)**. V11HRP printed that asynchronous closes understate cross-zone equity correlation by 0.17 and that the engine's IDM (1/sqrt(w'Cw) on daily EWM correlations) let HRP run 19 % above V11's vol. What nobody measured is **V11 itself**: if daily-sampled book variance understates co-movement, the book's weekly-sampled variance exceeds five times its daily variance (a variance ratio above 1), the 20 % nominal target and the Book v1c risk budget are set on an understated number, and the drawdown budget is too small. The engine has 861 IS weeks (2010-26H1) and 26 HO weeks; live official markets per year rise from 40 (2005) to 46 (2022 on).
  3. **A crypto trend core cannot be tested at trade level; it can be tested on daily P&L.** EDGE20's stream holds, per era (E1 / E2 / E3 / HO), closed BTC trades 33 / 25 / 35 / 9 and ETH 33 / 31 / 37 / 5 (longs and shorts about equal). A three-instrument core (BTC, ETH, the basket) will have about 90-110 trades per IS era: too few for an R-per-trade claim, enough for daily P&L comparisons over about 2,000 IS days. 17 of the 20 coins are listed from 2021-01-01 (SUI 2023-05, ENA 2024-04, HYPE 2025-05), so a point-in-time basket has 15-16 constituents throughout IS. Median holding time is 161 h (10 % at 24 h, 90 % at 784 h), so daily P&L is heavily autocorrelated: block lengths of 20+ days.
  4. **Option-implied trend timing has only the front end on disk.** OPTREL's day file has both D+1 and D+2 fits on 718 / 541 / 730 / 169 days (E1 / E2 / E3 / HO; 314 in 2020); the second tenor is 2 days (median), so no 7-30 day term slope exists there; DVOL (30 day) is in the lake; svix smiles start 2026-12-04. The usable states are D+1 implied vs trailing realised and D+1 implied vs DVOL. H-TR-22 (DVOL level) contradicted IS, so the prior is low.
  5. **Stocks are not testable on disk.** data/research/eq holds 65 daily files and 317 hourly files for Bybit stock-perp underlyings, all starting 2026-04 (median start 2026-04-01 daily, 2026-07-31 hourly). A stock trend or cross-section test needs long history (section 9, gap 2). VIX term structure (VIX3M) is not on disk either (macro_pit holds VIXCLS only; gap 3).
- **Recommended first three** (section 8): **V11VT** (D-V11VT-P and D-ASYNC-MAP, then AUD-V11-VOLCAL / OSA-V11-IDMWK / OVL-V11-WKVT; V11 engine, `--mb 1000`, about 1 h), **BETATR** (D-BETATR-P; EDGE20's stream, SIDEH's basket code; `--mb 800`) and **FUTHZ** (D-FUTHZ-P, D-V11-SPEEDS; weekly panel; `--mb 800`). CHML is running: with it, two of these at a time keep 1.2 GB free. Then V11SIG and FUTPC (share the V11 panel), VRPTR, CRLEAD; V11CAP only after AUD-V11-VOLCAL.
- **Expected yield, honestly.**
  - The 18 priors sum to **1.87** under v4 (IDEATION-24: 1.80): eleven of 18 ids are edge kinds at 0.02-0.03. Weighted by realistic power (DCHK22's 0.5 haircut applied to joint-period and dependence-heavy rules), they sum to **0.61**. Apply META4's 1.4x single-id error to any one power.
  - Read it as **1-2 strict supports** among the seven measurement ids (AUD-V11-VOLCAL and MEC-BASKTR-SPAN-BN are the likeliest; both are measurements of structure that the seen numbers make plausible), inconclusive as the modal outcome for the horizon, response-curve and factor-momentum questions, and the edge ideas priced at 0.02-0.03.
  - Kinds: audit 1, mechanical 5, own structural 1, overlay 6, direction 3, post hoc 1, X beyond Y 2 (one forward). **A strict survival on a measurement kind is not an edge**: each licenses a vol-target re-fit, a capacity decision, a speed weighting, a forecast cap, a factor sleeve's registration or a context line; the money questions are their own ids.

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across, audit 0.30, own structural 0.20 | **No replication is claimed.** **Counter-readings disclosed:**<br>- AUD-V11-VOLCAL audits a desk number (V11's vol target / IDM inside Book v1c): audit, min(0.50 / 1.5, 0.30) = 0.30. Read as a mechanical measurement it would be capped 0.26.<br>- OSA-V11-IDMWK compares two risk forecasts for the same book: own structural (0.20).<br>- MEC-BASKTR-SPAN-BN could be read as a replication of SIDEH's '60 % basket beta' on daily P&L (the same stream): it is not a replication (a different statistic on the same data), priced mechanical 0.26.<br>- MEC-FUT-TSMTERM's slow leg is partly implied by the seen H-COMPA-22 (static 12-month trend Sharpe 0.47) and H-TRENDSR-2a (faster lookbacks weaker): the claim is joint (slow positive **and** short non-positive, in each of three periods), analyst 0.35 -> 0.233.<br>- MEC-V11-RESPCURVE: 0.35 -> 0.233; MEC-FUT-PCTSM: 0.30 -> 0.20; MEC-IVTS-TRGATE's closest id (H-TR-22) contradicted IS: 0.20 -> 0.133.<br>- No trait is kept (per-market horizon traits across 46 markets and three periods are POW and cross-regime 0.15). |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | OVL-BASKTR-NI-BN, OVL-V11-SPEEDTILT, OVL-V11-WKVT, OVL-V11-EQCAP, OVL-IVTS-GATE (overlays, 0.03); DIR-FUT-PCTREND, DIR-FUT-WKREV, DIR-STOPBURST-BASK (direction, 0.03; **a mean return claim is an edge kind even when it is phrased as a measurement**); DIR-ALTLONG-TAIL-BN (post hoc: SIDEH printed the longs' right tail; 0.03); OSA-V11-RESPML, OSA-SHORTBR-TAIL-F ('X beyond Y', 0.02). **Edge share**: 11 of 18 ids, each on a question with a measured parent (V11HRP's IDM overshoot and bearing; SIDEH's beta share and right tail; H-COMPA-22 / 23; LEADS' stop burst; FRAGIL's p10 lead). No 'X beyond Y' id is priced above 0.02 |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even in Sharpe, R per day, bp per round trip or QLIKE units |
| IP-1 uses the premise pilot's power | Every judged power is a placeholder from section 2's counts; the premise restates it with a real-noise simulation. Thin holdouts (V11's HO 26 weeks; EDGE20's HO 131 trades / 180 days; OPTREL's HO 169 days) get an IP-1 later read if the premise's HO power is below 0.5 (section 10). OSA-SHORTBR-TAIL-F is forward by construction |
| PS-1(d): null simulation of the registered metric with the real design | **No naive rule is proposed for a verdict, and every rule names its null families** (DCHK22 bearing 4). DCHK22's census: bootstrap 5.5-32 %, label-swap / permutation / replay 6.7-32 %, bare HAC 7.8-28.5 %, bare DM 21-32 %, single-family 7.5-13.3 %, naive z / binomial 12.5-31 %, day-cluster t 7-8 %; since then OIEXH's within-trade permutation 20-45 %, CLUSBR's placebo 15-45 %, SPECLIQ's label swaps 11-100 %, SIDEH's placebo hedge 12-34 % (not a null), LEADS' bootstrap-only lines 30-50 %, MLFILT's permuted pipeline 32-41 %, TFMRV's DM line (a no-signal challenger at q95 -3.29), FRAGIL's bare DM 12-23 %, V11HRP's two-line rule 12.7 %, SPECQ's ratio pairs without a shifted-leg null. **Per programme:**<br>- **V11VT**: for VR_book, (i) a stationary block bootstrap of daily book returns (20-day mean block) centred on a planted VR of 1, (ii) **lag-destroyed worlds**: each non-North-American market's return series circularly shifted by >= 1 year against the rest before the book is rebuilt (keeps each market's own dynamics and the engine; destroys cross-zone lead-lag), (iii) AAFT surrogates of the book's daily P&L (real marginal and spectrum of each market, no cross-market lag structure); the Lo-MacKinlay robust z is a diagnostic, never the rule; the widest line. For OSA-V11-IDMWK, **equal-accuracy-pair lines** (TFMRV / FRAGIL: two forecasts that differ only by noise of the observed size) and no-signal worlds (the weekly correlation matrix taken from a circularly shifted year); never a bare DM. For OVL-V11-WKVT, V11HRP's widest of six families (random-partition placebo weights, the real pair's centred week bootstrap, PERM / RTREE worlds raw and centred);<br>- **BETATR**: for the span, a centred stationary block bootstrap of paired daily P&L (20-day blocks), **shifted-core placebos** (the core's P&L shifted by >= 90 days) and **random three-instrument cores** (three universe-L coins drawn at random, walked identically); for the non-inferiority, the paired difference against the centred bootstrap and the random-core family; for the hedged long sleeve, SPECLIQ's whole-block lines (SIDEH's placebo hedge is a diagnostic only) and EDGE20's widened design-null lines for the book;<br>- **FUTHZ**: for the pooled lag regression, (i) own-series circular shifts by >= 1 year (destroys own autocorrelation, keeps the cross-section and the vol path), (ii) a week-block stationary bootstrap of the panel (13-week blocks) centred on planted zero coefficients, (iii) a planted world with the seen 12-month effect and no short-horizon effect (the rule must not call reversal there); bare HAC and market-clustered t are diagnostics; for the speed tilt and the reversal sleeve, V11HRP's families;<br>- **V11SIG**: shifted-signal worlds (each market's forecast circularly shifted >= 1 year), planted linear and planted saturating worlds (the rule must call each correctly at >= 90 %), week-block bootstrap; for OSA-V11-RESPML the whole pipeline (family choice included) re-run inside each null (CHML's rule);<br>- **FUTPC**: **random orthonormal rotations** of the vol-normalised market space with the same eigenvalue spectrum (do random 'factors' trend as much as PCs?), own-series shifts, week-block bootstrap; the widest;<br>- **VRPTR**: DRVEXT's A1 families (state-time block CR1 t over 30-day blocks; the state series shifted by >= 90 days; circular re-pairing B 30 / 90) and random-walk price worlds that keep the book's stop geometry; the state is market-level and the trades are many coins on the same days: dependence-heavy, haircut applied;<br>- **CRLEAD**: for the stop burst, placebo burst times (real bursts moved by whole weeks, keeping hour of week and the basket's vol state) and a centred block bootstrap; the seen LEADS arms are not reused; for the forward breadth id, FRAGIL's equal-accuracy and no-signal (1-year shift) families recomputed on the 2027 window;<br>- **V11CAP**: V11HRP's widest of six families |
| PS-1 premise step (RB-1 reproduction) | V11VT, V11SIG, FUTPC, FUTHZ (speed tilt) and V11CAP reproduce V11U's official IS Sharpe 0.566 and V11HRP's V11 stream (IS 0.379 on 2010-26H1; realised vol 12.6 %); FUTHZ reproduces H-COMPA-22's static 12-month stream (Sharpe 0.47 since 1988) as a code check of the panel; BETATR reproduces EDGE20's 560 / 469 / 790 / 131 closed trades, SIDEH's leave-one-out basket and the pilot's BTC / ETH counts; VRPTR reproduces OPTREL's w1 and the lake DVOL series under DCHK19b's W view; CRLEAD reproduces LEADS' cascade counts and FRAGIL's B_f series |
| PS-1 proxy rule (b) | Named proxies: yfinance continuous contracts and cash-index proxies for the 46 markets (as V11U; roll gaps cleaned by trendsr.data); EDGE20's Binance stream for spec A on alts; a point-in-time equal-weight universe-L basket index (constituents listed >= 30 days) as the tradable 'basket' (its cost is modelled as trading every constituent); OPTREL's D+1 fit for BTC front-end implied variance; lake Bybit funding for the forward breadth id |
| TW-1 | Nothing is tuned on outcomes: V11's frozen rule, tau, gates, buffer and costs; the 252-session window and W-FRI week sums (V11HRP's asynchronous-close rule); a 20-day bootstrap block for daily books and 13 weeks for weekly panels; lags 1, 4, 13, 26, 52 weeks (MOP 2012's grid); V11's signal bins at |SIGNAL| 0-5, 5-10, 10-15, 15-20 (the cap); k = 3 and 5 PCs, monthly refit on 252 sessions; spec A's k 4.0 and 3 slots; a Sharpe non-inferiority margin of 0.20 (about a third of V11U's IS Sharpe); a stop burst = at least 4 universe-L stops in one 4h bar (the 90th percentile of the count on IS is a premise output, fixed before any outcome); FRAGIL's p10 / 200-print window |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | No return claim among the measurement ids: `tier3a_eligible: false`. The overlays and the direction ids could be tier3a only after a clean holdout pass net of every cost |
| Exhausted list | EXH: option monetisation around CPI / FOMC (not proposed) |
| Principle 1 | Nothing here reads LLM decisions. Every id tests deterministic rules (V11, spec A, the card's stop stream) or data |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| V11 engine universe | v11u.common.panel_frames + fastv11.precompute (via v11hrp.common.setup) | **47 names, official 46: FX 9, Ags 10, Equity 10, Bond 5, Metals 5, OilGas 5, Crypto 2; equity ES, NQ, RTY, SXF, FDAX9, FESX9, LFT9, NIY, HSI, YAP4**; engine span 2000-01-03 .. 2026-12-22 (6,970 sessions); median live official markets 40 (2005), 42 (2010), 45 (2019), 46 (2022, 2026); **861 IS weeks (2010-26H1), 26 HO weeks**; engine attributes include corr, sigma, gvol, ret, rolled | V11VT, V11SIG, FUTPC, FUTHZ, V11CAP |
| cotx daily returns | cotx/daily_r (ffaf276ce0ecefc1) | 29 tickers (CL, BZ, NG, GC, SI, HG, PL, ZC, ZS, ZW, KC, SB, LE, ES, NQ, YM, RTY, ZT, ZF, ZN, ZB, 6E, 6J, 6B, 6A, 6C, 6S, DX, BTC), 14,232 rows, 1971-01-04 .. 2026-12-22 | FUTHZ long-history arm (pre-2005), D-ASYNC-MAP |
| macro series | cotx/macro_pit (081da4895dcd0436) | DGS3MO, DGS2, DGS10, T10YIE, DFII10, BAA10Y, DTWEXBGS, **VIXCLS**, DFF (no VIX3M) | VIX term structure is DATA (gap 3) |
| EDGE20 stream (SIDEH's frozen trades) | data/research/sideh/trades.npz (467bdeec6b2ace62) | closed BTC long / short E1 14 / 19, E2 13 / 12, E3 18 / 17, HO 5 / 4; ETH 13 / 20, 15 / 16, 18 / 19, 3 / 2; SOL 15 / 19, 16 / 13, 19 / 23, 4 / 3; holding hours q10 / q50 / q90 24 / 161 / 784; 17 coins listed from 2021-01-01, SUI 2023-05-03, ENA 2024-04-02, HYPE 2025-05-30 (**net_r never loaded**) | BETATR (daily P&L, not per trade), CRLEAD |
| BTC front-end implied variance | optrel/days_BTC (724e9f248ba41f96) | 2,543 rows; both front expiries fitted: 2020 314, E1 718, E2 541, E3 730, HO 169; **second tenor median 2 days** (q10 2, q90 7) | VRPTR (front-end states only) |
| BTC / ETH smiles | svix ext_*_smiles (ae85ceb31d91e66b / 39c0e3ba324e4433) | 157 / 9 rows, 2026-12-04 .. 12-25 | too short for history (forward only) |
| DVOL, funding | lake alt_series source=deribit (2019 ..), lake funding | partitions present (not opened) | VRPTR, CRLEAD (forward) |
| stocks | data/research/eq yahoo/1d (65 files), klines/1h (317 files), big360.csv (316 rows, 1ebe6b7871798ad4) | **all start 2026-04** (median start 2026-04-01 daily, 2026-07-31 hourly; none before 2020) | stock trend POW / DATA (gap 2) |
| CME TFF, cotx COT panel | cftc/gpe5-46if, cotx/panel | as IDEATION-24 (NQ, ES, Bitcoin only) | D-COTCROWD-WIN (carried) |
| BYSTREAM, by1h | data/research/bystream/stream.parquet | as IDEATION-23 | CRLEAD arm |

## 3. Method

- **Generation.** Seven directions, each walked against the data on disk, the done list, the running programme (CHML), the queued ones (HOLSTRAD, FRISTRAD after D-TCAL-3) and the exhausted list:
  1. **the gap analysis first** (section 4a): the user's standing priorities and the asset classes, horizons and data on disk that the last three rounds did not touch;
  2. follow-ups the reports name: SIDEH bearing 2 (a trend core for the beta, alts for the long tail); V11HRP's IDM paragraph and bearing (the weekly-correlation vol target; a mild equity cap); FRAGIL's p10 lead; LEADS' stop-burst note;
  3. the user's standing priorities: trend + options (FUTHZ, V11SIG, FUTPC, VRPTR), edge-first capital-agnostic (BETATR's capacity question, V11's risk number at size), COT (D-COTCROWD-WIN carried; the rest DUP), reflexivity / geometric (stop bursts, short-crowding breadth), macro modelling with PCA / clustering (FUTPC; D-ASYNC-MAP's cluster view), many model families with assumption checks (V11SIG, OSA-V11-IDMWK's estimator families), rigorous ML (OSA-V11-RESPML);
  4. desk numbers a pending decision would change (V11's vol target inside Book v1c; a server trend book's instruments; V11's speed blend and forecast cap);
  5. crowd-vs-rule leads from the desk (the stop burst; the short-crowding breadth);
  6. data on disk that earlier rounds missed (the engine's cross-zone equity markets; the 1971-2026 cotx returns for the horizon arm);
  7. honest edge ideas priced at analyst / 3.
- **Screens, in order:** a decision uses the answer; novelty (registry, pending, ledger, rounds 1-24, the running and queued programmes); the exhausted list; data actually on disk (pilot); power from pilot counts; seen data (every candidate checked against printed numbers, including numbers derivable by arithmetic from printed ones, section 5); cost break-even; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-24.
- **Realistic power** from the pilot's counts and noise already measured: V11's daily book returns (about 4,300 IS days; a VR(5) standard error of about 0.03-0.05 under heteroskedasticity); V11HRP's paired Sharpe-difference lines (+-0.19 IS) for every V11 overlay; spec A daily book P&L on bn (about 2,000 IS days, 20-day blocks); the 46-market weekly panel (about 38,000 market-weeks in IS); OPTREL's states with DRVEXT's lines (about +-1.9 t); effects shrunk by a third (META3); joint power = product over periods; **DCHK22's 0.5 haircut applied to every rule that needs two or more periods or rests on concurrent states** (AUD-V11-VOLCAL, MEC-BASKTR-SPAN-BN, MEC-FUT-TSMTERM, MEC-V11-RESPCURVE, MEC-FUT-PCTSM, MEC-IVTS-TRGATE).
- **Statistics (house rules):** log returns, vol-standardised returns for the panel regressions (VIXTIE's lesson: no correlations across vol states; slopes in raw log units as an arm), Student-t errors in the surrogates, ADF + KPSS on every regressor that enters a time-series model (the IV-RV state, breadth, PC returns), HAC / clustered SEs only as diagnostics beside calibrated lines, paired differences on the same days, non-inferiority against a stated margin, QLIKE with equal-accuracy lines, Holm within a programme, Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading.
- **Segments.** IS / HO split at 2026-07-01. V11 programmes: IS 2010-26H1 with periods P1 2010-18, P2 2019-22, P3 2023-26H1 (V11HRP's), 2005-09 an arm; HO 2026-07 .. 12-22 (26 weeks); FUTHZ's long arm 1988-2009 on cotx (seen H-COMPA-22's span). EDGE20 stream: E1 2021-22, E2 2023-24H1, E3 2024H2-26H1, HO 2026-07 .. 12-28. VRPTR: E1-E3 with 2020 an arm. OSA-SHORTBR-TAIL-F: calendar 2027.

## 4. What is on disk, what is closed, what is left

### 4a. Gap analysis (the last three rounds against the user's standing priorities)

| standing priority / dimension | programmes in IDEATION-22..24 (launched) | status | weighted here |
|---|---|---|---|
| trend (crypto, spec A) | SIDEH, SPECQ, SPECLIQ, TSTOPBY, TSTOPX, EDGE20, CLUSBR, CLUSEXIT, BYBOOK, MLFILT + 6 card-point programmes | heavily worked; five card-point nulls; side asymmetry measured; residual not established | **BETATR** only (SIDEH's own open question); no more card points |
| **trend (TradFi futures)** | V11HRP only | **gap**: horizons, signal shape, factor trend and the sleeve's risk number untested in three rounds | **V11VT, FUTHZ, V11SIG, FUTPC, V11CAP** |
| options | WKIEV, WKDGAP, EUHOL, HOLOPT, HOLMM, ETHOPT (calendar / event pricing) | calendar mined; money tests wait for D-TCAL-3 | **VRPTR** (options for trend timing: the one unexplored use) |
| edge-first, capital-agnostic | DCHK22 capacity, SPECLIQ | spec A small below 10-15k per trade; Bybit-only capacity-bound | **BETATR** (a core with capacity); V11VT (risk at size) |
| COT positioning | TFFBTC, TFFNQ, TFFDIV | mined on disk (TFF: NQ, ES, Bitcoin only); OSA-COTR-BTC needs an SC-2 note | D-COTCROWD-WIN (carried); new COT ideas are DATA |
| reflexivity / geometric | FRAGIL, OIEXH, FCROWD, DRVEXT, LEADS | crowding mined at trade and breadth level | **CRLEAD** (two seen leads, re-asked cleanly, priced as edges) |
| macro modelling, PCA / clustering | MACROPC, FRAGIL (absorption), V11HRP (HRP), CLUSX | PCA used for variance forecasts and weights, **never for signals** | **FUTPC** (trend on factors); D-ASYNC-MAP |
| many model families, assumption checks, rigorous ML | TFMRV, MLFILT, CHML (running) | ML on crypto streams: null or seed noise | **V11SIG** (response curve: linear, binned, isotonic, spline, boosted; assumption checks), OSA-V11-IDMWK's estimator families |
| **horizons** | 4h, 72 h, daily, D+1 options | **weekly and monthly never** in three rounds | FUTHZ (1-52 weeks), V11VT (weekly sampling), VRPTR (next week) |
| **asset classes** | crypto perps, BTC options, NQ / ES / BTC futures (beta and COT) | **FX, rates, ags, metals, energy, non-US equity not touched** except through V11HRP | all five V11 programmes span the seven classes with per-class arms |
| stocks | none | **not testable on disk** (history from 2026-04) | DATA (gap 2) |

### 4b. Directions

| direction | on disk | closed (DUP / done / running / exhausted) | left, and its form here |
|---|---|---|---|
| **V11's risk number** | V11 engine (corr, sigma, gvol), v11hrp helpers | HRP budgets (V11HRP), book vol targeting on crypto (H-TRB, folder trend_drawdown F1), V11's 96-config neighbourhood (D-V11-PARAM) | **AUD-V11-VOLCAL**, **OSA-V11-IDMWK**, **OVL-V11-WKVT**, **OVL-V11-EQCAP** |
| **a crypto trend core for the beta** | EDGE20 stream, SIDEH basket code, bn1h | alt trend beyond BTC trend (H-TR-17), long-only spec A (OVL-SPECA-LONGONLY-BN), residual (DIR-SPECA-RESID-BN), ratio trend (DIR-SPECA-RATIO-BN) | **MEC-BASKTR-SPAN-BN**, **OVL-BASKTR-NI-BN**, **DIR-ALTLONG-TAIL-BN** |
| **futures trend horizons** | V11 panel, cotx 1971-2026 | static vs dynamic 12-month (H-COMPA-22 / 23), lookback neighbourhood (H-TRENDSR-2a), TSMOM on U14 (H-PAPERX-1), crypto horizon legs (H-TR-7..9) | **MEC-FUT-TSMTERM**, **OVL-V11-SPEEDTILT**, **DIR-FUT-WKREV** |
| **V11's forecast shape** | V11 engine | TSMOM magnitude beyond sign on crypto (H-WS16-1), V11 lookbacks | **MEC-V11-RESPCURVE**, **OSA-V11-RESPML** |
| **trend on macro factors** | V11 panel | PCA for BTC variance (MACROPC), absorption (FRAGIL), HRP (V11HRP), PCA-residual s-score books (crypto) | **MEC-FUT-PCTSM**, **DIR-FUT-PCTREND** |
| **options for trend timing** | OPTREL, lake DVOL | DVOL level gate (H-TR-22), 25d RR as a return signal (H-WS08-9), trend-conditional vol book (H-OPTX-5), convex trend with options | **MEC-IVTS-TRGATE**, **OVL-IVTS-GATE** |
| **desk leads** | EDGE20 stream, BYSTREAM, lake funding | the cascade gap (LEADS, seen), breadth (FRAGIL, seen) | **DIR-STOPBURST-BASK**, **OSA-SHORTBR-TAIL-F** |

## 5. Screening results

- **D (12):** section 7.
- **VAR (12):**
  1. Ledoit-Wolf shrinkage, DCC-GARCH-t and EWM-weekly covariance families for the ex-ante book variance (OSA-V11-IDMWK, families);
  2. the US -> non-US next-session lead-lag as the mechanism (AUD-V11-VOLCAL, arm);
  3. BTC-only, ETH-only and basket-only cores (MEC-BASKTR-SPAN-BN, arms);
  4. random three-coin cores (OVL-BASKTR-NI-BN, null family and arm);
  5. per-class term structures (MEC-FUT-TSMTERM, arms);
  6. cross-sectional 12-1 momentum's term structure (MEC-FUT-TSMTERM, arm);
  7. binned, isotonic and natural-spline response shapes (MEC-V11-RESPCURVE, families);
  8. monotone-constrained LightGBM and a small MLP for the response (OSA-V11-RESPML, families);
  9. trend on Ward-cluster representatives instead of PCs (DIR-FUT-PCTREND, arm);
  10. the 25d risk reversal aligned with the trade, if D-VRPTR-P finds history (MEC-IVTS-TRGATE, arm);
  11. DVOL minus trailing 30-day realised instead of the D+1 state (MEC-IVTS-TRGATE, arm);
  12. the stop burst on the Bybit-only stream (DIR-STOPBURST-BASK, arm).
- **DUP (15):** static vs dynamic 12-month futures trend (H-COMPA-22 / 23); V11's lookback neighbourhood (H-TRENDSR-2a, D-V11-PARAM); HRP budgets for V11 (OVL-V11-HRP and -L); the crypto horizon factor (H-TR-7..9); alt trend beyond BTC trend (H-TR-17); the DVOL-level trend gate (H-TR-22); the 25d RR as a return signal (H-WS08-9); TSMOM on the TradFi-perp underlyings (H-PAPERX-1); a COT crowding-aware cap (H-COTR-3 / 5); funding-crowding breadth at p90 (OSA-FUNDBR-TAIL and its -L); a walk-forward model of the card (CHML, running); the Friday and holiday straddles (FRISTRAD, HOLSTRAD: wait for D-TCAL-3); a macro-state gate on V11 (FUTTAIL); the trend-conditional vol book (H-OPTX-5); convex trend with long options (H-OPTX-4).
- **LOW (2):** re-tuning V11's g_vol / g_dd gate thresholds (no decision without a user change to the risk budget; the gates are the replicated manager's); per-market IDM contributions (no sizing decision uses them).
- **COST (2):** a 1h intraday trend on ES / NQ (the 1h TradFi files start 2024: one regime, and taker costs per hourly flip exceed the measured per-bar drift of H-TFSESSX's cells); daily-rebalanced PC portfolios (turnover across 46 markets daily; the monthly refit is kept).
- **POW (4):** ETH / BTC ratio trend (one pair, about 30 trades per era); the alt basket / BTC ratio trend (one series, same); the option state split on BTC's own spec A trades (25-37 closed trades per era); per-market horizon traits across 46 markets and three periods.
- **DATA (4):** VIX term structure (VIX3M / VXV) for V11's crisis-alpha timing (macro_pit has VIXCLS only); long daily history for the Bybit stock-perp underlyings (files start 2026-04); CFTC TFF for VIX futures and CME Ether (carried); spot BTC ETF daily flows (carried).
- **EXH (1):** BTC / ETH event straddles (option monetisation around CPI / FOMC).
- **SEEN (3):**
  - **'Alts lag BTC's extension' on any stream** (DRVEXT printed bn, LEADS printed by): not proposed.
  - **The same-close cascade gap** (LEADS printed -0.16 R72 net, removed by the basket hedge, 94 % btc_beta): the open-trade reading is closed; the **basket's own continuation after a market-wide burst** is not printed and is kept as DIR-STOPBURST-BASK at 0.03 with L 0.5 (the seen hedge result implies its sign, so it is priced as a seen neighbour).
  - **A ratio trend of alts on BTC with close-only bars** (SPECQ printed +0.28 -> -0.16 intrabar; shifted legs +0.38): not proposed; any ratio test needs the shifted-leg null and an intrabar-stop arm.
- **Checked against printed numbers (the ideation-missed-seen-numbers lesson):** AUD-V11-VOLCAL: V11HRP printed V11's realised vol (12.6 %, daily-sampled), the 0.17 equity correlation gap and HRP's overshoot; **no weekly-sampled V11 vol, no variance ratio of the V11 book and no ex-ante vs realised comparison were printed** (TRENDSR printed realised about 0.65 of the 20 % nominal for V0 with the gates, which is the gates' effect, not the IDM's). OSA-V11-IDMWK: not printed. OVL-V11-WKVT: V11HRP's vol-matched arm (+1.4 % a year) was HRP's weights, not V11 resized. MEC-BASKTR-SPAN-BN: SIDEH printed the mean share of raw R explained by the basket move over each trade (about 60 %); no daily P&L span of a trend core was built; the two are related (a trend core long in basket up-trends carries the same beta), so the analyst prior is high and the claim is framed on daily P&L. OVL-BASKTR-NI-BN: no core book exists. DIR-ALTLONG-TAIL-BN: post hoc (SIDEH printed the longs' right tail). MEC-FUT-TSMTERM: H-COMPA-22 (12-month static Sharpe 0.47) and H-TRENDSR-2a (x0.5 lookbacks 0.10) imply the slow leg's sign; the 1-4 week leg and the per-period joint claim are unprinted. DIR-FUT-WKREV: H-TR-7's fast leg is crypto; nothing on futures. MEC-V11-RESPCURVE: no binned V11 response was printed. MEC-FUT-PCTSM / DIR-FUT-PCTREND: nothing on PC portfolios of futures. MEC-IVTS-TRGATE: H-TR-22 printed the DVOL-level split (contradiction); the D+1 front-end states are unprinted. DIR-STOPBURST-BASK: see SEEN. OSA-SHORTBR-TAIL-F: FRAGIL printed the IS and HO t; only 2027 is clean. OVL-V11-EQCAP: V11HRP printed class budgets; no cap was run.

## 6. Full specifications, top 18 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime | start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | AUD-V11-VOLCAL | V11VT | audit | 0.300 | 2 | 0.9 | 1 | 0.560 | 0.45 | yes (P1-P3) | any free slot, 02:00-20:00 UTC |
| 2 | MEC-BASKTR-SPAN-BN | BETATR | mechanical | 0.260 | 2 | 0.85 | 1 | 0.462 | 0.45 | yes (E1-E3) | any free slot |
| 3 | MEC-FUT-TSMTERM | FUTHZ | mechanical | 0.233 | 2 | 0.9 | 1 | 0.439 | 0.35 | yes (P1-P3) | any free slot |
| 4 | OSA-V11-IDMWK | V11VT | own structural vs alternative | 0.200 | 2 | 0.85 | 1 | 0.360 | 0.30 | yes (P1-P3) | with AUD-V11-VOLCAL |
| 5 | MEC-V11-RESPCURVE | V11SIG | mechanical | 0.233 | 1.5 | 0.9 | 1 | 0.335 | 0.35 | yes (P1-P3) | any free slot |
| 6 | MEC-FUT-PCTSM | FUTPC | mechanical | 0.200 | 1.5 | 0.85 | 1 | 0.275 | 0.30 | yes (P1-P3) | any free slot |
| 7 | MEC-IVTS-TRGATE | VRPTR | mechanical | 0.133 | 1 | 0.8 | 1 | 0.126 | 0.20 | yes (E1-E3) | any free slot |
| 8 | OVL-BASKTR-NI-BN | BETATR | overlay | 0.030 | 3 | 0.85 | 1.5 | 0.106 | 0.20 | yes (E1-E3) | with MEC-BASKTR-SPAN-BN |
| 9 | DIR-FUT-PCTREND | FUTPC | direction | 0.030 | 3 | 0.85 | 1 | 0.097 | 0.20 | yes (P1-P3) | with MEC-FUT-PCTSM |
| 10 | OVL-V11-SPEEDTILT | FUTHZ | overlay | 0.030 | 3 | 0.8 | 1 | 0.092 | 0.15 | yes (P1-P3) | after MEC-FUT-TSMTERM |
| 11 | DIR-ALTLONG-TAIL-BN | BETATR | post hoc | 0.030 | 3 | 0.85 | 0.5 | 0.086 | 0.15 | yes (E1-E3) | with MEC-BASKTR-SPAN-BN |
| 12 | DIR-FUT-WKREV | FUTHZ | direction | 0.030 | 2 | 0.9 | 1 | 0.074 | 0.20 | yes (P1-P3) | with MEC-FUT-TSMTERM |
| 13 | OVL-V11-WKVT | V11VT | overlay | 0.030 | 2 | 0.85 | 1 | 0.071 | 0.15 | yes (P1-P3) | with AUD-V11-VOLCAL |
| 14 | OVL-V11-EQCAP | V11CAP | overlay | 0.030 | 2 | 0.85 | 1 | 0.071 | 0.10 | yes (P1-P3) | after AUD-V11-VOLCAL |
| 15 | OVL-IVTS-GATE | VRPTR | overlay | 0.030 | 2 | 0.8 | 1 | 0.068 | 0.10 | yes (E1-E3) | with MEC-IVTS-TRGATE |
| 16 | DIR-STOPBURST-BASK | CRLEAD | direction (seen neighbour) | 0.030 | 2 | 0.85 | 0.5 | 0.061 | 0.20 | yes (E1-E3) | any free slot |
| 17 | OSA-V11-RESPML | V11SIG | X beyond Y | 0.020 | 2 | 0.8 | 1 | 0.052 | 0.15 | yes (P1-P3) | after MEC-V11-RESPCURVE |
| 18 | OSA-SHORTBR-TAIL-F | CRLEAD | X beyond Y (forward) | 0.020 | 2 | 0.7 | 1 | 0.048 | 0.15 | yes (a 2027 read of a lead first seen in 2021-26) | register before 2027-02-01; read on or after 2028-01-10 |

Analyst priors are in the CSV (`analyst_prior`). Families are registry labels mapped by research/ledger/trials.yaml (each premise checks with `ledger.family_of`): the V11 programmes (V11VT, FUTHZ, V11SIG, FUTPC, V11CAP) take V11U's label (V11U -> TREND) for the overlays and direction ids and H-COMPA-22's label for the FUTHZ measurements if the ledger maps it to TREND (premise check); AUD-V11-VOLCAL takes the desk-audit label used by the READAUD / GATEAUD audits; BETATR takes SPECLIQ's label for the mechanical id (DESKAUD -> FORECAST), EDGE20's for the overlay and ws16_trend for the post hoc direction id; VRPTR takes H-TR-22's label (tr_bias) for the measurement and EDGE20's for the overlay; CRLEAD takes LEADS' label for the burst and MACROPC's / FRAGIL's for the forward id. Do not write FORECAST or TREND as a registry label. D-ids are descriptive (DESKAUD, no trial count). **Cross-regime** means two or more IS periods or eras, or a 2027 read of a quantity first measured in 2026 or earlier.

---

### 1. AUD-V11-VOLCAL (V11VT primary): does V11's daily-sampled risk understate the book's co-movement?

- **Claim.** V11's frozen engine (v11u.fastv11 on the official 46, V11U's OFFICIAL run, base costs), net daily book returns r_t. VR5 = Var(5-session sums of r) / (5 x Var(r)) on non-overlapping W-FRI weeks (the engine's union grid). **H1: VR5 > 1 above the widest calibrated line (section 1, V11VT families) pooled 2010-26H1, and the point estimate > 1 in each of P1, P2, P3.** Contradicts iff VR5 < the lower line pooled (daily sampling overstates the book's weekly risk: trend P&L mean-reverts within the week). HO reported (26 weeks; IP-1 later read if HO power < 0.5).
- **Why.** V11's position size carries IDM = 1/sqrt(w'Cw) on daily EWM correlations. Six of its ten equity markets close in Europe or Asia; V11HRP printed that asynchronous closes understate cross-zone equity correlation by 0.17 and that the daily IDM let HRP run 19 % hot. If the same understatement runs through V11, its book variance per week is larger than five daily variances, the nominal 20 % target (realised about 12.6 % daily-sampled) understates the weekly risk, and Book v1c's futures risk budget and drawdown expectation are set on too small a number. The fix would be a weekly-correlation IDM and a re-fitted tau (the V11HRP bearing), not a new strategy.
- **Comparator.** The frozen engine and its daily returns (V11HRP's V11 stream, IS Sharpe 0.379 on 2010-26H1, as RB-1).
- **Arms.** Per-class books (VR5 within each class's stand-alone V11 book; the equity class is where the mechanism says it should sit); a US-only equity arm (ES, NQ, RTY, SXF only); the ex-ante / realised ratio per 13-week block under daily and weekly correlations (OSA-V11-IDMWK's statistic, descriptive here); VR10 and VR20; the US -> non-US next-session lead-lag coefficient (VAR 2, the mechanism); 2005-09.
- **Seen.** V11HRP's numbers (section 0); no V11 variance ratio or weekly-sampled vol printed.
- **PS-1(d).** The three families of section 1 (centred block bootstrap; lag-destroyed worlds; AAFT surrogates); planted worlds: (a) markets simulated with the real covariance and no lead-lag (VR5 = 1 by construction: the rule must pass <= 5 %), (b) a planted US -> non-US next-session coefficient equal to the premise's estimate shrunk by a third (power); the widest line.
- **Prior.** Analyst 0.50 (the mechanism is textbook and its face was seen in V11HRP; but trend P&L can be negatively autocorrelated within the week at reversals, and non-US equity is 6 of 46 markets at 1/n) -> 0.333, capped **0.300** (audit).
- **Realistic power.** About 4,300 IS days; a shrunk VR5 of 1.08-1.10 against a calibrated half-width near 0.07 is found at about 0.75 pooled; the per-period clause and DCHK22's haircut give **0.45**.
- **Cost break-even.** None (a risk number). A tau re-fit changes position sizes, not turnover per unit of risk.
- **Decision changed.** V11's vol target and IDM inside Book v1c (weekly-correlation IDM and a re-fitted tau), the sleeve's drawdown budget, and the futures share of the book's risk (user; risk limits stay hard).
- **Null teaches.** Daily sampling does not understate V11's risk: the 20 % nominal is honest up to the gates, and V11HRP's overshoot was HRP's over-budgeting, not the engine's correlation input.

### 2. MEC-BASKTR-SPAN-BN (BETATR primary): how much of spec A's alt book does a three-instrument trend core span?

- **Claim.** EDGE20's frozen stream and 3-slot book on bn universe L (the alt book: non-BTC symbols, R per day at equal initial risk per trade). The core: spec A (tstop.core.walk_symbol, k 4.0, the stream's costs) walked on BTCUSDT, ETHUSDT and a point-in-time equal-weight basket index of the universe-L alts listed >= 30 days (rebalanced daily from bn1h closes; highs and lows from the constituents' hourly closes, with an intrabar-extreme arm), each at equal initial risk. **H1: in each of E1, E2, E3, the daily P&L correlation between the alt book and the core exceeds 0.5 and lies above the q95 of the shifted-core placebo family; pooled E1-E3 the alt book's daily P&L regressed on the core's has R-squared >= 0.25 above the calibrated line.** Contradicts iff pooled correlation < 0.3 (the alt book's daily P&L is mostly idiosyncratic to coins: the beta SIDEH measured per trade does not show up as shared timing). HO reported.
- **Why.** SIDEH: about 60 % of spec A's raw R on alts is basket beta, and the residual is not established; DCHK22: spec A on bn is small below 10-15k per trade. If a three-instrument core spans most of the alt book's daily risk, the server's trend book can carry the beta in the most liquid instruments at any size and keep alts only for their long tail (SIDEH bearing 2). If it does not, the alt book is not a levered basket and the beta reading needs a different cause.
- **Comparator.** EDGE20's book (edge20.book.run_book) and walk; SIDEH's basket code (sideh.common.basket_mean / constituents).
- **Arms.** BTC-only, ETH-only and basket-only cores (VAR 3); the random three-coin cores (VAR 4; their median correlation tells whether any three trend-followed coins span the book as well); 10 slots; the long and short halves of the alt book separately; correlation of the core's trade signs with the alt book's open-side balance.
- **Seen.** SIDEH's per-trade beta share and right tail; H-TR-17's alt factor alpha over BTC trend (inconclusive). No core book exists.
- **PS-1(d).** Centred stationary block bootstrap of paired daily P&L (20-day blocks); shifted-core placebos (>= 90 days); random three-coin cores; planted worlds with the core's correlation set to 0.3 and to 0.6; the widest line.
- **Prior.** Analyst 0.50 (SIDEH's beta share points this way; but three slots admit few concurrent trades, so the alt book's daily P&L is lumpy and dominated by single trades, and the largest winners are idiosyncratic by SIDEH's own finding) -> 0.333, capped **0.260**.
- **Realistic power.** About 2,000 IS days; daily P&L autocorrelation from 161 h median holds cuts the effective sample to about 100 blocks; a correlation of 0.5 vs placebo spread near 0.1 is found at about 0.9 per era; three eras and the haircut give **0.45**.
- **Cost break-even.** None (measurement). The core's costs: BTC and ETH at the stream's taker cost; the basket index as 15-16 constituents per entry and exit plus daily rebalancing (premise: rebalancing cost per day at the stream's per-coin taker cost; a BTC / ETH-only core is the cheap arm).
- **Decision changed.** The server trend book's instruments: a BTC / ETH (/ basket) core plus a long-tail alt sleeve vs the 19-alt spec A book (user; capacity per DCHK22).
- **Null teaches.** The alt book's daily risk is coin-specific; the beta share SIDEH measured sits inside single trades' holding windows, not in shared timing; capacity must come from more coins, not from a core.

### 3. MEC-FUT-TSMTERM (FUTHZ primary): the horizon structure of trend on the 46 futures

- **Claim.** V11's panel (roll-gap-cleaned daily returns of the official 46), weekly vol-standardised log returns z_{i,w} = r_{i,w} / sigma_{i,w-1} (the engine's EWM sigma, known at the week's start). Pooled regression z_{i,w+1} on the signs (MOP 2012) and, as an arm, the levels of past cumulative vol-standardised returns over lags of 1, 4, 13, 26, 52 weeks (separate regressions per lag, market fixed effects, no time effects). **H1: the 26- and 52-week coefficients are > 0 and the 1- and 4-week coefficients are <= 0, each beyond its calibrated line, in each of P1, P2, P3.** Contradicts iff the 1- and 4-week coefficients are > 0 beyond the upper line in two of three periods (fast trend carries information; V11's slow weights are misplaced). HO reported (26 weeks: descriptive).
- **Why.** The only TradFi futures trend programme in three rounds weighted markets; V11's speed blend has never been asked what horizons carry its edge after 2010, when published trend returns fell. The seen H-COMPA-22 (static 12-month, Sharpe 0.47) and H-TRENDSR-2a (faster lookbacks weaker) suggest the slow leg; the short-horizon leg (reversal or not) decides whether V11's fastest EWMAC speeds pay for their turnover.
- **Arms.** Per class (VAR 5); cross-sectional 12-1 term structure (VAR 6); 1988-2009 on cotx's 29 tickers (the long arm); sign vs level regressors; raw log-return slopes (VIXTIE's units lesson).
- **Seen.** H-COMPA-22 / 23, H-TRENDSR-2a, H-PAPERX-1, the crypto horizon legs (section 1). No futures lag structure printed.
- **PS-1(d).** The three FUTHZ families of section 1; planted worlds as stated; the widest line per coefficient; Holm across the four lag tests.
- **Prior.** Analyst 0.35 (the slow leg is likely; a non-positive short leg in every period is less so, and P2 (2019-22) had fast reversals) -> **0.233**.
- **Realistic power.** About 38,000 market-weeks in IS, about 13,000 per period, but cross-market correlation and week-level shocks make the effective sample a few hundred weeks per period; a slow coefficient of 0.02-0.03 sd per week is found at about 0.7 per period; the joint clause over coefficients and periods and the haircut give **0.35**.
- **Cost break-even.** None (measurement). A speed tilt that removes the fastest speeds lowers turnover (about 1-2 bp a side on the 46 markets).
- **Decision changed.** V11's speed weights (OVL-V11-SPEEDTILT; user), and whether a short-horizon reversal sleeve is worth a registration (DIR-FUT-WKREV).
- **Null teaches.** After 2010 the futures trend lag structure is flat within noise; V11's edge is not horizon-specific and the speed blend stays as replicated.

### 4. OSA-V11-IDMWK (V11VT): does a weekly-correlation IDM forecast V11's risk better?

- **Claim.** Two ex-ante daily book variance forecasts at each session t from the same positions: h_daily (the engine's daily EWM correlations, as sized) and h_week (the 252-session W-FRI week-sum correlations, V11HRP's helper, with the engine's sigmas). Target: the realised variance of the next 13 weeks' weekly book returns, scaled to daily. **H1: mean QLIKE(h_week) < mean QLIKE(h_daily) beyond the equal-accuracy-pair line, in each of P1-P3 (point estimate) and pooled (line).** Contradicts iff h_daily wins beyond the line pooled. HO reported.
- **Why.** AUD-V11-VOLCAL asks whether the risk is understated; this asks whether the fix forecasts it better. A weekly correlation has fewer observations (252 sessions -> 52 weeks) and more noise, so the better-calibrated level could still lose on accuracy.
- **Arms.** Ledoit-Wolf shrinkage toward the weekly matrix, DCC-GARCH-t, EWM on week sums (VAR 1; families with assumption checks: PSD clipping counts, condition numbers, ADF + KPSS on the loss difference); the ex-ante / realised ratio's mean per period (calibration), not only QLIKE.
- **PS-1(d).** Equal-accuracy-pair lines and no-signal shifted-year worlds (section 1); never a bare DM.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.200**. **Realistic power 0.30** (about 860 weekly targets, overlapping 13-week windows, per-period clause). **Cost break-even.** None.
- **Decision changed.** Which correlation input V11's IDM uses (user; a new V11 version and a new forward track). **Null teaches.** Level bias (if AUD-V11-VOLCAL finds it) is better fixed by a scalar on tau than by noisier weekly correlations.

### 5. MEC-V11-RESPCURVE (V11SIG primary): does the return per unit of V11's forecast saturate at strong signals?

- **Claim.** V11's combined per-market forecast SIGNAL_{i,t} (capped at +-20, as sized), next-week vol-standardised return z_{i,w+1} signed by the forecast. Bins |SIGNAL| in [0, 5), [5, 10), [10, 15), [15, 20]. **H1: the mean signed z per unit of |SIGNAL| in the top bin is below that in the [5, 10) bin (concave response), beyond the calibrated line, in each of P1-P3 (point estimate) and pooled (line).** Contradicts iff the top bin's response per unit exceeds the middle bin's beyond the upper line pooled (convex: strong trends deserve more than linear size). HO reported.
- **Why.** V11 sizes linearly in SIGNAL up to the cap; literature on trend 'tanh' shapes (strong moves partially revert) and H-WS16-1 asks the same of crypto; on futures it decides whether V11's forecast should be compressed (or the cap lowered).
- **Arms.** Isotonic, natural spline (4 knots) and a linear-plus-cap fit (VAR 7; assumption checks: heteroskedasticity by bin, class composition per bin, residual autocorrelation); per class; 4-week horizon.
- **PS-1(d).** Shifted-signal worlds; planted linear and planted saturating worlds (>= 90 % correct); week-block bootstrap; the widest.
- **Prior.** Analyst 0.35 -> **0.233**. **Realistic power 0.35** (the top bin holds few market-weeks: premise count; haircut for the per-period clause). **Cost break-even.** Compressing the forecast lowers turnover at strong signals; none needed.
- **Decision changed.** A forecast compression or a lower cap in V11 (user; a new V11 version). **Null teaches.** V11's linear sizing is adequate; its cap is not where the edge is lost.

### 6. MEC-FUT-PCTSM (FUTPC primary): is time-series momentum stronger in the futures' principal components than in the markets?

- **Claim.** At each month's first session, the PCs of the 252-session correlation matrix of vol-normalised weekly returns of the live official markets (k = 5; signs fixed by the largest loading's sign, matched to the previous month's PCs by absolute cosine); PC portfolio returns = loadings x vol-normalised returns, held for the month. Statistic: the 52-week TSMOM coefficient (as MEC-FUT-TSMTERM, sign regressor) per unit of the series' vol, averaged over PC1-5 vs averaged over the 46 markets. **H1: the PC average exceeds the market average beyond the random-rotation family's q95, pooled 2010-26H1, and in two of three periods.** Contradicts iff below the q05.
- **Why.** The user's PCA / clustering priority has so far fed variance forecasts (MACROPC, FRAGIL) and weights (V11HRP), never signals. If trend lives in macro factors (risk-on / risk-off, dollar, rates, commodities), trend on factors concentrates it and trades less.
- **Arms.** k = 3; Ward-cluster representatives instead of PCs (VAR 9); each PC separately (descriptive).
- **PS-1(d).** Random orthonormal rotations with the same eigenvalue spectrum (the decisive family: do any rotations trend as much?), own-series shifts, week-block bootstrap; the widest.
- **Prior.** Analyst 0.30 (factor momentum is documented in equities; PC sign and identity instability can erase it in futures) -> **0.200**. **Realistic power 0.30.** **Cost break-even.** None (measurement).
- **Decision changed.** Whether DIR-FUT-PCTREND is worth money and a later read (user). **Null teaches.** Trend in futures is market-level; PCs add nothing a trend on the markets does not already hold.

### 7. MEC-IVTS-TRGATE (VRPTR primary): does BTC's front-end option state mark the crypto trend book's next week?

- **Claim.** Daily state S_d = ln(w1_d / RV24_d), where w1 is OPTREL's D+1 implied variance at the fit time and RV24 the trailing 24-hour realised variance of BTC (bn1h), both known before 09:00 UTC; S high = options price more movement than just happened. Target: EDGE20's open spec A states on universe L (OIEXH's panel: each 4h close of an open position >= 24 h old) and their R over the next 168 h (R168, floored at the stop). **H1: mean R168(S in its bottom tercile) - mean R168(S in its top tercile) > 0 above the calibrated line in E2 and E3 (both), E1 an arm** (cheap front-end options mark trend continuation). Contradicts iff below the lower line in both. HO reported.
- **Why.** The one untested use of the options data for trend: H-TR-22 found trend pays less, not more, when the 30-day DVOL is high in its year; the front end measures a different thing (the market's price of the next day vs what just happened).
- **Arms.** ln(w1 / DVOL^2 scaled to a day) (the front-end slope); DVOL - trailing 30-day RV (VAR 11); the 25d risk reversal aligned with the trade (VAR 10, if D-VRPTR-P finds a point-in-time RR history); BTC-hedged R168; the fixed-horizon direction arm (stop ignored).
- **PS-1(d).** DRVEXT's A1 families and stop-geometry random-walk worlds (section 1).
- **Prior.** Analyst 0.20 (H-TR-22 contradicted a related gate; front-end states are noisy and event-driven) -> **0.133**. **Realistic power 0.20** (about 1,300 state days in E2-E3 but one state for all coins on a day: dependence-heavy; haircut). **Cost break-even.** None (measurement).
- **Decision changed.** Whether an option-state line enters the trend packet's context (desk), and whether OVL-IVTS-GATE is run. **Null teaches.** Options for trend timing add nothing at the front end either; options stay a cost and calendar input.

### 8. OVL-BASKTR-NI-BN (BETATR): is the three-instrument core non-inferior to the alt book at matched vol?

- **Claim.** The core and the alt book of item 2, each scaled to the alt book's pooled IS realised vol (one scalar per book, fixed from E1 only; an arm fixes it per era). **H1: net Sharpe(core) - net Sharpe(alt book) > -0.20, i.e. the lower calibrated bound of the paired difference lies above -0.20, pooled E1-E3.** Contradicts iff the upper bound < -0.20 (the core is clearly worse). HO reported.
- **Prior.** Analyst 0.30 -> 0.10, capped **0.030**. **Realistic power 0.20** (about 100 independent blocks; the paired difference's bootstrap half-width near 0.3 Sharpe). **Cost break-even.** The basket core's rebalancing cost must stay below the Sharpe margin: at the stream's per-coin taker cost the premise states the core's cost per year; a BTC / ETH core is far cheaper than 19 alts at size.
- **Decision changed.** Whether the server's trend book replaces alts with a core (user). **Null teaches.** The alt book's diversification across 19 coins is worth more than the core's liquidity; keep alts, accept the capacity ceiling.

### 9. DIR-FUT-PCTREND (FUTPC): does V11's trend rule on the principal-component portfolios earn?

- **Claim.** V11's frozen trend rule (EWMAC speeds and forecast scaling) applied to the five monthly PC portfolios of item 6 (traded through the underlying markets at the engine's costs), equal risk per PC, vol-targeted at V11's tau. **H1: net Sharpe > 0 above the random-rotation and centred bootstrap lines (the wider), pooled 2010-26H1, no period below q05.** Contradicts iff below q05. Correlation with V11 and the Sharpe of a 50 / 50 blend are reported (the blend is an arm, not a verdict).
- **Prior.** Analyst 0.20 -> 0.067, capped **0.030**. **Realistic power 0.20.** **Cost break-even.** Monthly PC refits trade all markets; turnover per year is a premise output; break-even at about 2x V11's per-unit-risk turnover cost. **Decision changed.** A factor-trend sleeve beside V11 (user). **Null teaches.** Factor trend is V11 rotated; no sleeve.

### 10. OVL-V11-SPEEDTILT (FUTHZ): a walk-forward speed tilt for V11

- **Claim.** V11's frozen engine with its speed weights re-chosen each January from the expanding-window lag coefficients of item 3's regression (weights proportional to the positive coefficients mapped to the nearest EWMAC speed; negative ones set to zero), vs V11's fixed blend. **H1: net Sharpe(tilted) - net Sharpe(V11) > 0 above V11HRP's widest line, pooled 2010-26H1.** Contradicts iff below the lower line. **Prior.** Analyst 0.15 -> **0.030**. **Realistic power 0.15** (the streams will correlate above 0.9). **Cost break-even.** A slower tilt lowers costs; a faster one must beat its added turnover. **Decision changed.** V11's speed blend (user). **Null teaches.** Speed selection is noise after 2010; keep the replicated blend.

### 11. DIR-ALTLONG-TAIL-BN (BETATR): does a basket-hedged long-only alt sleeve add to the core?

- **Claim.** Spec A's alt longs only, each hedged by a short in the point-in-time basket over its holding window (beta 1; the trailing-beta hedge an arm), added at equal risk to the core of item 2. **H1: net Sharpe(core + hedged longs) - net Sharpe(core) > 0 above EDGE20's widened design-null lines and SPECLIQ's whole-block line (the wider), pooled E1-E3.** Contradicts iff below the lower line. **Prior.** Analyst 0.25 (post hoc: SIDEH printed that the longs' top 10 carry their hedged sum) -> 0.083, capped **0.030**. **Realistic power 0.15.** **Cost break-even.** The hedge leg adds one basket round trip per trade (about 0.01-0.03 R at the stream's costs). **Decision changed.** 'Alts for the long tail' as a server sleeve (user). **Null teaches.** The right tail is too rare to pay for its hedge and slots; the core alone carries the trend money.

### 12. DIR-FUT-WKREV (FUTHZ): a one-to-four-week reversal sleeve on the 46 futures

- **Claim.** Position -sign(4-week vol-standardised return) per market at equal risk, rebalanced weekly at the engine's costs, vol-targeted. **H1: net Sharpe > 0 above the centred week-block bootstrap and the shifted-signal worlds (the wider), pooled 2010-26H1, no period below q05.** Contradicts iff below q05. **Prior.** Analyst 0.15 (futures short-horizon reversal is weak and cost-sensitive) -> 0.05, capped **0.030**. **Realistic power 0.20.** **Cost break-even.** Weekly turnover on 46 markets: about 1-3 bp a side; the premise states the Sharpe cost at base and 2x. **Decision changed.** A reversal diversifier beside V11 (user). **Null teaches.** The short leg (if negative in item 3) is not tradable net.

### 13. OVL-V11-WKVT (V11VT): V11 sized on weekly correlations, at equal realised vol

- **Claim.** V11 with the weekly-correlation IDM of item 4 and tau re-fitted so that its IS realised weekly-sampled vol equals V11's (one scalar from P1 only; per-period re-fit an arm). **H1: the worst-5 % week loss (CVaR5 of weekly returns) of the weekly-IDM book is smaller than V11's beyond V11HRP's widest line, pooled 2010-26H1** (sizing that knows the co-movement cuts exposure when cross-zone equities move together). Contradicts iff larger beyond the line. Net Sharpe difference and max DD reported. **Prior.** Analyst 0.20 -> **0.030**. **Realistic power 0.15.** **Cost break-even.** None material (sizes only). **Decision changed.** Adopting the weekly IDM in V11 (user; new forward track). **Null teaches.** A better risk number does not change tail outcomes; fix the level with tau.

### 14. OVL-V11-EQCAP (V11CAP): a mild equity-index cluster cap with a re-fitted vol target

- **Claim.** V11 with the equity class's total risk budget capped at 0.15 (vs its 1/n share of about 0.21; V11HRP's HRP gave 0.12), the excess spread pro rata over the other classes, IDM on weekly correlations, tau re-fitted to V11's realised vol. **H1: net Sharpe(capped) - net Sharpe(V11) > 0 above V11HRP's widest line, pooled 2010-26H1.** Contradicts iff below the lower line. **Prior.** Analyst 0.15 -> **0.030**. **Realistic power 0.10** (streams correlate near 0.98). **Start** only after AUD-V11-VOLCAL (if it contradicts, the re-fit premise changes). **Decision changed.** The V11HRP bearing's 'mild equity cap' (user). **Null teaches.** No cluster tilt; V11's equal budgets stand.

### 15. OVL-IVTS-GATE (VRPTR): skip spec A entries when BTC's front end is rich

- **Claim.** EDGE20's 3-slot book with new entries refused while S_d (item 7) sits in its trailing-year top tercile. **H1: R per day (gated) - R per day (ungated) > 0 above EDGE20's widened design-null lines, pooled E1-E3.** **Prior.** Analyst 0.10 -> **0.030**. **Realistic power 0.10.** **Cost break-even.** Fewer entries lower costs; idle slots earn nothing. **Decision changed.** An option-state entry gate (user). **Null teaches.** Do not gate trend on option states.

### 16. DIR-STOPBURST-BASK (CRLEAD primary): does the alt basket continue after a market-wide stop burst?

- **Claim.** On EDGE20's stream, a burst at 4h close c = at least 4 universe-L spec A stops in the bar ending at c (the premise fixes the count at the IS 90th percentile before any outcome), with a dominant side (>= 75 % of the stops on one side); target = the basket's log move over the next 72 h signed against the stopped side (continuation of the move that stopped them), in units of the basket's sigma_72h. **H1: mean signed move > 0 above the placebo-burst and centred block-bootstrap lines (the wider), pooled E1-E3.** Contradicts iff below q05 (bursts mark exhaustion: reversal). HO reported.
- **Why.** LEADS: 94 % of same-close cascades are btc_beta-class, a market-wide stop burst, and the basket hedge removes the open-trade gap, so the basket moved. Whether a burst is a reflexive continuation signal (stops feeding the move) or an exhaustion point is a direction question nobody registered. Seen neighbour: the hedge result implies a sign on open trades' windows, so L 0.5.
- **Arms.** The Bybit-only stream (VAR 12); 24 h and 168 h horizons; bursts on either side without the dominance filter.
- **Prior.** Analyst 0.20 -> 0.067, capped **0.030**. **Realistic power 0.20** (a few hundred bursts; basket moves are heavy-tailed). **Cost break-even.** A basket position for 72 h at the stream's per-coin taker cost (about 0.1-0.2 sigma_72h per round trip: the premise states it). **Decision changed.** The desk's stop-burst risk note's wording (desk) and whether a burst-continuation id enters forward paper (user). **Null teaches.** Stop bursts are timing, not information, for the basket too.

### 17. OSA-V11-RESPML (V11SIG): does a flexible response beat V11's linear forecast?

- **Claim.** Walk-forward (yearly origins, 13-week purge and embargo) models of next-week signed z from V11's SIGNAL, its speed components, the market's class and its sigma percentile: linear (the baseline), isotonic, monotone-constrained LightGBM (depth 3), a 1-hidden-layer MLP (8 units, 5 seeds). **H1: out-of-sample MSE of the best pre-named family (chosen inside training folds) < the linear baseline beyond the null of the whole pipeline re-run on shifted signals, pooled 2010-26H1.** Checks: calibration by bin, seed variance, permutation importance inside folds only, VIF among speed components. **Prior.** Analyst 0.10 -> **0.020**. **Realistic power 0.15.** **Decision changed.** A model-based forecast scalar for V11 (user). **Null teaches.** V11's forecast holds nothing a flexible model can extract (MLFILT's and TFMRV's lesson on a new asset class).

### 18. OSA-SHORTBR-TAIL-F (CRLEAD): forward, does short-crowding breadth forecast the alt basket's downside beyond HAR-RS?

- **Claim.** FRAGIL's construction on calendar 2027 only: B_s(t) = share of universe-L coins whose funding sits at or below p10 of its own last 200 prints, at each 8 h print, from lake Bybit funding; target = the equal-weight basket's next-72 h downside semivariance; walk-forward HAR-RS with and without B_s (the HAR fitted on 2021-26 and rolled monthly through 2027). **H1: QLIKE(with) < QLIKE(without) beyond the lines of FRAGIL's equal-accuracy and 1-year-shift families recomputed on the 2027 window, read on or after 2028-01-10.** Contradicts iff worse beyond the lower line.
- **Why.** FRAGIL's post hoc lead (IS t 1.64, HO t 2.07) is seen in both segments; only a forward read is clean. Shorts crowded across the market is a squeeze setup (reflexivity), and the signed version of FRAGIL's p90 null.
- **Prior.** Analyst 0.15 -> 0.05, capped **0.020**. **Realistic power 0.15** (one year). **Start.** Register before 2027-02-01 (the window starts at the year's first print; FRAGIL's -L ids read the same window and code). **Decision changed.** A short-crowding context line (desk). **Null teaches.** The 2021-26 lead was selection; breadth stays descriptive.

## 7. Exact checks (no prior; descriptive)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-V11VT-P** | V11VT | Does the engine reproduce and do the two IDMs build point in time? | RB-1: V11U's IS Sharpe 0.566 and V11HRP's V11 stream (0.379, 12.6 %); h_daily and h_week per session; IDM_daily / IDM_week per session (distribution only, no returns); null-world sizes; the lag-destroyed worlds' VR centre | V11 engine | V11VT premise (power, centre) |
| 2 | **D-ASYNC-MAP** | V11VT | Which market pairs carry the daily-vs-weekly correlation gap beyond the equity cluster? | for every pair of the 46, the close-time zone and the week-sum minus daily correlation (2010-26H1; descriptive; correlations are inputs, not outcomes of any candidate); clusters of the gap matrix | V11 engine, cotx | which classes AUD-V11-VOLCAL's arms must report; V11CAP's cluster definition |
| 3 | **D-BETATR-P** | BETATR | Does the stream reproduce and does the core build? | RB-1: EDGE20's 560 / 469 / 790 / 131 closed trades and the pilot's BTC / ETH counts; the basket index's constituents per day (15-16 in IS); core trade counts per era (counts only); the basket's daily rebalancing turnover; random-core family sizes | EDGE20 stream, bn1h | BETATR premise |
| 4 | **D-FUTHZ-P** | FUTHZ | Does the weekly panel build and reproduce? | weekly z per market, market-weeks per period and class; RB-1: H-COMPA-22's static 12-month stream on its own panel as a code check; lag coverage; null-world sizes | V11 panel, cotx | FUTHZ premise |
| 5 | **D-V11-SPEEDS** | FUTHZ | What does V11's speed blend hold? | V11's EWMAC speeds and the XS 12-1 part; the share of position variance per speed and per class (positions only, no P&L); turnover per speed | V11 engine | the speed map OVL-V11-SPEEDTILT needs |
| 6 | **D-V11SIG-P** | V11SIG | How are V11's forecasts distributed? | market-weeks per |SIGNAL| bin, per class and period (counts); the share of capped forecasts | V11 engine | V11SIG premise (top-bin power) |
| 7 | **D-FUTPC-P** | FUTPC | Are the PCs stable enough to trend? | month-to-month absolute cosine of PC1-5, variance shares (descriptive), PC portfolio turnover, sign-flip counts | V11 panel | FUTPC premise |
| 8 | **D-VRPTR-P** | VRPTR | Do the front-end states build point in time, and is there a 25d RR history? | OPTREL w1 fit times vs 09:00 UTC; DVOL rows under DCHK19b's W view (late rows known at write time); tercile on-shares per era; a point-in-time 25d RR series search (ws08 outputs, read-only) | optrel, lake DVOL, bn1h | VRPTR premise |
| 9 | **D-CRLEAD-P** | CRLEAD | How many bursts, and does the forward breadth build? | burst counts per era at the premise's threshold, side dominance shares; RB-1: LEADS' cascade counts; lake Bybit funding coverage per universe-L coin for 2027 and FRAGIL's B_f code on B_s | EDGE20, BYSTREAM, lake funding | CRLEAD premise |
| 10 | **D-BOOKCAND-CENSUS** | (none) | Which book-tier (p < 0.15) candidates lack a clean out-of-sample read? | every stream admitted at the 3a tier (BOOKX's frozen book, XVB, VOLTF, COTX books, V1C' components): registration date, whether its 2026 H2 holdout was used in selection (BOOKX used it: not clean), its registered later read or forward id, and the data it waits on | registry, ledger, bookx / bookxr manifests | which long-standing candidates need an OOS read registered (the task's 'OOS checks' direction, done as a census first) |
| 11 | **D-COTCROWD-WIN** | (carried from IDEATION-24; unregistered) | Is 'crowded with the trend' the normal state of a mature futures trend? | share of V11 winning trend legs during which COT |z156| >= 1.5 sat on the position's side at least once, and median days from entry (counts) | cotx panel, V11 engine | a reading rule for COTR-style crowding caps |
| 12 | **D-STOCKHIST** | (none) | What would a stock trend test need that is not on disk? | per Bybit stock-perp underlying: first bar on disk (2026-04 ..), the listing's history length at the source, the rows a 2010-26 daily test needs; size of the download | data/research/eq (read-only), big360.csv | the size of data gap 2 (user) |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, 2-3 at a time)

**No heavy job in the BiG360 nightly window (about 21:00 .. 01:30 UTC).** The V11 engine's setup ran in this round's pilot under `--mb 800` (light); the V11 programmes with null worlds (engine re-runs per world) should use `--mb 1000` and run 02:00-20:00 UTC.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **V11VT**: D-V11VT-P, D-ASYNC-MAP; register three ids; run | any free slot, 02:00-20:00 UTC | light, `--mb 1000`; about 1-1.5 h (lag-destroyed worlds rebuild the book) | IP-1 later read AUD-V11-VOLCAL-L on 2027 H1 (trendsr.forward cache, as OVL-V11-HRP-L) if HO power < 0.5 |
| 2 | **BETATR**: D-BETATR-P; register three ids; run | beside item 1 | light, `--mb 800`; about 1 h | EDGE20's walk takes about 3 minutes; the basket walk adds one series |
| 3 | **FUTHZ**: D-FUTHZ-P, D-V11-SPEEDS; register three ids; run | when a slot frees | light, `--mb 800`; under 1 h | the speed tilt re-runs the engine per origin |
| 4 | **V11SIG**: D-V11SIG-P; register two ids; run | after FUTHZ (shares the weekly panel) | light, `--mb 1000`, 1 thread; 1-2 h with the ML families | the ML id alone or beside one light job |
| 5 | **FUTPC**: D-FUTPC-P; register two ids; run | any free slot | light, `--mb 800`; about 1 h | |
| 6 | **VRPTR**: D-VRPTR-P; register two ids; run | any free slot | light, `--mb 1000`; about 1 h | reuses OIEXH's panel code and DRVEXT's lines |
| 7 | **CRLEAD**: D-CRLEAD-P; register two ids; run the burst id | any free slot; **the forward id before 2027-02-01** | light, `--mb 600` | |
| 8 | **V11CAP**: register; run | after AUD-V11-VOLCAL | light, `--mb 1000` | its tau re-fit depends on item 1 |
| - | D-BOOKCAND-CENSUS, D-COTCROWD-WIN, D-STOCKHIST | any free slot | light, minutes | descriptive |

CHML is running: with it, two of the first three at a time keep 1.2 GB free.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Disk** (carried, queue 000 / 12g) and the off-disk option-history copy (carried) | - | every 2027 read; irreplaceable data | **high** |
| 2 | **Long daily history for the Bybit stock-perp underlyings** (new; files on disk start 2026-04) | tens of MB (about 300 names, 2010-26 daily) | any stock trend / cross-section test (the stock expansion via BiG360; edge-first on a capacity-rich class); D-STOCKHIST sizes it | medium |
| 3 | **VIX3M (FRED VXVCLS) and VIX9D** (new; macro_pit holds VIXCLS only) | KB | V11's crisis-alpha timing by VIX term structure (a TradFi option-implied trend gate, the futures twin of VRPTR) | low-medium |
| 4 | **CFTC TFF for VIX futures and CME Ether** (carried) | KB | MEC-TFFVIX-SPIKE, REP-COTR-ETH | medium |
| 5 | **bn1h refresh** (carried; first need 02-03) | about 0.2 GB | BETATR / VRPTR / CRLEAD HO extension past 12-28; 22 registered reads | medium |
| 6 | **V11 futures panel refresh** (the trendsr.forward cache covers V11's later reads; the official panel ends 2026-12-22) | small | AUD-V11-VOLCAL-L and the V11 programmes' 2027 reads | low (the forward cache serves OVL-V11-HRP-L already) |
| 7 | **BTC option fits for 2027** (carried; the day file ends 2026-12-17) | about 5 MB a month | VRPTR's later read; WKDGAP / WKIEV / HOLOPT -L; AUD-SVIX-INPUT 01-27 | medium |
| 8 | **flow_3s keep / archive** (carried; 14 reads on 02-03) | archive | the 02-03 reads | **high** (DCHK22) |

## 10. Below the cut (kept for later rounds)

- IP-1 later reads if the premises confirm thin holdouts: **AUD-V11-VOLCAL-L** and OSA-V11-IDMWK-L on 2027 H1 (trendsr.forward cache), MEC-BASKTR-SPAN-BN-L on the 2027 stream (needs gap 5 or the lake's Bybit universe-L bars), MEC-IVTS-TRGATE-L (needs gap 7).
- A V11 version with a weekly-correlation IDM and re-fitted tau: only after AUD-V11-VOLCAL and OSA-V11-IDMWK, and with a new forward track.
- A BTC / ETH / basket trend core on the server: after BETATR and its -L read; capacity per DCHK22; Rust at-risk / at-exec work only on a user decision.
- VIX-term-structure timing of V11: after gap 3.
- Stock trend and stock cross-section programmes: after gap 2 and D-STOCKHIST.
- OOS reads of long-standing book candidates: after D-BOOKCAND-CENSUS names which lack one.

## 11. Caveats

- **Survival here licenses a vol-target re-fit, a capacity decision, a speed weighting, a forecast cap, a factor sleeve's registration or a context line, not edges.** The overlays, the direction ids and the 'X beyond Y' ids are priced as what they are (0.02-0.03).
- **Five programmes read V11's engine** (V11VT, FUTHZ, V11SIG, FUTPC, V11CAP) and **three read EDGE20's stream** (BETATR, VRPTR, CRLEAD): their ids are not independent; Holm runs within each programme and the family count carries them all. A V11 finding is a finding about one replicated manager's rule on yfinance continuous contracts and cash-index proxies (TRENDSR's caveats apply: no second-contract carry, proxies for six equity indices).
- **The cash-index proxies matter for AUD-V11-VOLCAL.** Some of the six non-US equity series are cash indices rather than futures (TRENDSR: 7 cash-index proxies); their closes are the exchange's close, which is exactly the asynchronous structure the audit measures, but their daily returns omit overnight futures trading. D-ASYNC-MAP reports futures vs proxies separately.
- **Daily P&L of a three-slot book is lumpy** (BETATR): a few trades dominate; the span is read against random cores, not only against zero.
- **MEC-FUT-TSMTERM's slow leg is partly implied by seen results** (H-COMPA-22, H-TRENDSR-2a); the registered claim is joint and per period, and its prior was set with that in view.
- **Carry, options calendar and COT are mined on disk**; this round says so and routes their variants to DUP or DATA.
- **Pilot notes (disclosed).** Every data read ran under the governor (two scripts, rc 0). The V11 engine's setup computed signals and correlations in memory; only names, classes, dates and counts were printed. SIDEH's trade file holds net_r; it was never loaded (the script read symbol, side, entry_ms and exit_ms by key). The stock-file span scan printed spans and row counts only. One id collision was found and fixed before writing (LEADS2 -> CRLEAD).

## 12. Raw idea index (73)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | V11 book variance ratio under asynchronous closes | KEEP | AUD-V11-VOLCAL |
| R02 | three-instrument trend core spans the alt book | KEEP | MEC-BASKTR-SPAN-BN |
| R03 | futures trend lag structure per period | KEEP | MEC-FUT-TSMTERM |
| R04 | weekly-correlation IDM as a risk forecast | KEEP | OSA-V11-IDMWK |
| R05 | V11 response curve saturation | KEEP | MEC-V11-RESPCURVE |
| R06 | TSMOM stronger in futures PCs than markets | KEEP | MEC-FUT-PCTSM |
| R07 | BTC front-end option state and the trend book's next week | KEEP | MEC-IVTS-TRGATE |
| R08 | core non-inferior to the alt book at matched vol | KEEP | OVL-BASKTR-NI-BN |
| R09 | trend on PC portfolios | KEEP | DIR-FUT-PCTREND |
| R10 | walk-forward speed tilt for V11 | KEEP | OVL-V11-SPEEDTILT |
| R11 | basket-hedged long-only alt sleeve beside the core | KEEP | DIR-ALTLONG-TAIL-BN |
| R12 | 1-4 week reversal sleeve on futures | KEEP | DIR-FUT-WKREV |
| R13 | V11 on weekly IDM at equal vol: tail | KEEP | OVL-V11-WKVT |
| R14 | mild equity-index cap for V11 | KEEP | OVL-V11-EQCAP |
| R15 | option-state entry gate | KEEP | OVL-IVTS-GATE |
| R16 | basket continuation after a market-wide stop burst | KEEP | DIR-STOPBURST-BASK |
| R17 | flexible response models for V11 | KEEP | OSA-V11-RESPML |
| R18 | short-crowding breadth forward | KEEP | OSA-SHORTBR-TAIL-F |
| R19-R30 | V11VT premise; asynchronous-close map; BETATR premise; FUTHZ premise; V11 speed map; V11 signal census; PC stability; VRPTR premise; CRLEAD premise; book-candidate OOS census; COT crowding on V11 winners (carried); stock history census | D | D-V11VT-P, D-ASYNC-MAP, D-BETATR-P, D-FUTHZ-P, D-V11-SPEEDS, D-V11SIG-P, D-FUTPC-P, D-VRPTR-P, D-CRLEAD-P, D-BOOKCAND-CENSUS, D-COTCROWD-WIN, D-STOCKHIST |
| R31 | Ledoit-Wolf / DCC-GARCH-t / EWM-weekly covariance families | VAR | OSA-V11-IDMWK |
| R32 | US -> non-US next-session lead-lag | VAR | AUD-V11-VOLCAL |
| R33 | BTC-only, ETH-only, basket-only cores | VAR | MEC-BASKTR-SPAN-BN |
| R34 | random three-coin cores | VAR | OVL-BASKTR-NI-BN (null family) |
| R35 | per-class lag structures | VAR | MEC-FUT-TSMTERM |
| R36 | XS 12-1 lag structure | VAR | MEC-FUT-TSMTERM |
| R37 | binned / isotonic / spline response | VAR | MEC-V11-RESPCURVE |
| R38 | monotone LightGBM / MLP response | VAR | OSA-V11-RESPML |
| R39 | trend on Ward-cluster representatives | VAR | DIR-FUT-PCTREND |
| R40 | 25d RR aligned with the trade | VAR | MEC-IVTS-TRGATE (if D-VRPTR-P finds history) |
| R41 | DVOL minus trailing realised | VAR | MEC-IVTS-TRGATE |
| R42 | stop burst on the Bybit-only stream | VAR | DIR-STOPBURST-BASK |
| R43 | static vs dynamic 12-month futures trend | DUP | H-COMPA-22 / 23 |
| R44 | V11 lookback neighbourhood | DUP | H-TRENDSR-2a, D-V11-PARAM |
| R45 | HRP budgets for V11 | DUP | OVL-V11-HRP (-L) |
| R46 | crypto horizon factor | DUP | H-TR-7..9 |
| R47 | alt trend beyond BTC trend | DUP | H-TR-17 |
| R48 | DVOL-level trend gate | DUP | H-TR-22 |
| R49 | 25d RR as a return signal | DUP | H-WS08-9 |
| R50 | TSMOM on TradFi-perp underlyings | DUP | H-PAPERX-1 |
| R51 | COT crowding-aware cap | DUP | H-COTR-3 / 5 |
| R52 | funding-crowding breadth p90 | DUP | OSA-FUNDBR-TAIL (-L) |
| R53 | card feature model | DUP | CHML (running) |
| R54 | Friday / holiday straddles | DUP | FRISTRAD, HOLSTRAD (after D-TCAL-3) |
| R55 | macro-state gate on V11 | DUP | FUTTAIL |
| R56 | trend-conditional vol book | DUP | H-OPTX-5 |
| R57 | convex trend with long options | DUP | H-OPTX-4 |
| R58 | re-tune V11's g_vol / g_dd gates | LOW | the replicated manager's gates; no risk-budget decision pending |
| R59 | per-market IDM contributions | LOW | no sizing decision uses them |
| R60 | 1h intraday trend on ES / NQ | COST | one regime since 2024; flips cost more than per-bar drift |
| R61 | daily-rebalanced PC portfolios | COST | turnover; monthly refit kept |
| R62 | ETH / BTC ratio trend | POW | one pair, about 30 trades per era |
| R63 | alt basket / BTC ratio trend | POW | one series |
| R64 | option-state split on BTC's own trades | POW | 25-37 trades per era |
| R65 | per-market horizon traits | POW | 46 markets x 3 periods, thin per cell |
| R66 | VIX term structure for V11 timing | DATA | gap 3 |
| R67 | stock trend / cross-section | DATA | gap 2 (history from 2026-04) |
| R68 | VIX / CME Ether TFF | DATA | gap 4 |
| R69 | spot ETF flows | DATA | carried |
| R70 | BTC / ETH event straddles | EXH | CPI / FOMC option monetisation |
| R71 | alts lag BTC's extension | SEEN | DRVEXT / LEADS printed both venues |
| R72 | same-close cascade gap on open trades | SEEN | LEADS printed; basket continuation kept as R16 with L 0.5 |
| R73 | alt / BTC ratio trend with close-only bars | SEEN | SPECQ printed |
