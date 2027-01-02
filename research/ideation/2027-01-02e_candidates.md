# IDEATION-26 2027-01-02e: an audit of the book tier's own selection rule, the trend smile, the cross-sectional half of futures trend, the price of convexity in trend vs options, per-market trend persistence, crowding and the 2023-26 reversal, the counterparty angle on crypto trend, and V11's dead zone re-asked on unseen years (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the twelfth round priced under charter v4. Section 7 lists 12 exact checks (D-ids) that need no prior. **No heavy job may start inside the BiG360 nightly window (about 21:00 .. 01:30 UTC).** This round was written at 09:15-10:15 UTC on 01-02; its pilot was four light count scripts under the governor (peak well under 800 MB). **One deadline binds:** the three forward ids (OVL-V11-DEADZ-F, FWD-COTR5S-F, PH-VRP-TREND-F) read calendar 2027 and should be registered before 2027-02-01, before any 2027 outcome of their targets is looked at (section 8).

**Provenance.**
- **Inputs read:**
  - CLAUDE.md, docs/RESEARCH_PROTOCOL.md (as applied by the last rounds), the charter v4 paragraph of research/PIPELINE.md and research/reports/meta4_2026-12-30.md;
  - research/PIPELINE.md at origin 0e6fe9a (running: DESC25 and this round; queue item 0: HOLSTRAD and FRISTRAD wait for D-TCAL-3; every Done row of 2027-01-02, V11CAP through CLUSEXIT);
  - IDEATION-25 (research/ideation/2027-01-02d_candidates.md, d9ee6dd), whose structure and CSV columns this file follows, and the programme tables of IDEATION-24, -23, -22, -21 and -20 (2027-01-02c, 02b, 02a, 01-01a, 2026-12-30i);
  - today's reports through their result tables and bearings: **v11sig** (bins, drift arm, class split, the two post hoc leads), **futhz** (lag table, 2005-09 arm, XS term, per-class arms, the cotx long arm's 2 live tickers), **futpc**, **vrptr** (the vrp arm's E2 t -5.16), **betatr**, **v11vt**, **v11cap** (random 10-market caps), **crlead**, **chml**; and **desc25_2027-01-02.md** (landed on origin during this round: D-BOOKCAND-CENSUS, D-COTCROWD-WIN, D-STOCKHIST, folded in below);
  - research/hypotheses.yaml at origin (3,195 ids), research/hypotheses_results.jsonl and research/ledger/forward_reads.yaml at origin, copied to the session scratchpad; verdict rows of the closest ids quoted as seen (H-TR-13 / 14, H-TR-22, H-WS08-5, H-COMPA-22, H-COTR-1 / 2 / 3 / 5s, H-OPTMS-2, H-FIX-4).
  - Every id and programme name below was checked against the registry, research/hypotheses_pending, PIPELINE, the ledger, data/research and src/ai_trader/research folder names and the ideation files of rounds 1-25: none collides. (The first name for the counterparty programme, ACTORS, is a substring of a registry comment; it was renamed CTRPTY.)
- **Data hashes** (sha256[:16], computed by the pilot): bookx/streams.parquet 54d7badbf0b34857; bookx/streams_xvb.parquet 3f947bf397b6004f; futtail/v11_official.parquet ad42297d491488d7; futtail/weekly_market_sleeve.parquet a5b395f81075b5e5; cotx/panel.parquet 8a389bb3ffc92590; cotx/daily_r ffaf276ce0ecefc1; v11u/streams.parquet 69fb30a0c0fa86fe; v11sig/panel.npz bbba91f754cd5876; bookv1/book_daily_v1c.parquet 90d3ae500c360744; futtail/weeks_v1c.parquet 9ebb76c909ec2f91; betatr/series.npz 61d5d2c7d9734951; betatr/core_basket.npz 0a084aefc2d15319; options/btc_2023-06.parquet 95fc768314762065 (one month, schema check); liqpit/hourly.parquet e30f23ec2f701f8a.
- **Light pilot.** Four scripts under the governor (`.venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name ideation26`), rc 0. They returned **schemas, counts and spans only**:
  - BOOKX's stream file: stream ids by family prefix, first-date quantiles, streams alive at each candidate origin;
  - V11SIG's frozen weekly panel: **forecast (S) counts only** by period and |S| bin, live markets per period (the target arrays Z / Z4 were loaded with the file but never summarised or printed);
  - cotx panel: report span and tickers; lake open_interest 4h, ls_ratio 4h, funding, liquidations and alt_series (deribit): keys, spans, row counts; liqpit hourly span; FRED macro series spans; option month-file counts and one month's schema; Book v1c and BETATR file schemas.
  - **No outcome of any candidate was computed:** no return, R, P&L, Sharpe, correlation, slope, variance, option price or straddle value.
- **Seen before writing (disclosed):** every verdict and number in the reports above, in particular:
  - **V11SIG:** signed z per unit by bin IS -0.00647 / +0.00284 / +0.00097 / +0.00015; levels -0.017 / +0.021 / +0.012 / +0.003; P1 convex, P2 below lo, HO opposite sign ([0, 5) HO +0.0205); drift-demeaned D +0.0005; class D Metals -0.0094, Equity -0.0057, Ags +0.0036; the linear forecast does not beat zero in MSE; **no 2005-09 bin was printed** (the engine universe starts 2005; the ML pool starts 2011).
  - **FUTHZ:** TS lag slopes flat in IS (|b| <= 0.009); **P3 b13 / b26 / b52 = -0.046 / -0.072 / -0.049**; 2005-09 arm TS b4 +0.040 (at its upper line), b26 +0.027; **XS (week FE) 52-week +0.018 IS, 12-1 +0.017 vs shift line +0.020; 12-1 P1 +0.008, P2 +0.029, P3 +0.019**; per class: bonds b1 -0.064, FX b1 -0.035, equity negative at every lag; reversal sleeve net -0.21; the cotx long arm (1988-2009) had a median of 2 live tickers. **No XS number for 2005-09 was printed** (the arm column is TS only).
  - **FUTPC:** PCs no more trending than markets; every diversified portfolio escaped P3's reversal; PC trend Sharpe -0.10 IS, 2005-09 +0.55.
  - **V11CAP:** a cap on any 10 markets raises Sharpe (raw medians +0.019 / +0.039); bare D > 0 falsely supports 79-88 %.
  - **VRPTR:** vrp arm (DVOL - RV30) D E1 -0.01, **E2 -1.22 (t -5.16)**, E3 -0.03, HO +0.05; slow state (8-day runs).
  - **BETATR:** alt book vs core corr 0.571; core Sharpe 1.03 vs alt 0.68; basket leg spans most (0.61).
  - **H-TR-13** (spec A weekly P&L on x and x^2 of the underlying's vol-scaled move): x^2 coefficient +0.020, t 6.8 IS (supports), HO +0.013, t 1.99; **H-TR-14** (intercept): **-1.05, t -6.5 IS (contradicts)**, HO -0.48. Spec A buys convexity and pays for it.
  - **H-COTR-5s** (crowding-aware cap on V11): supports IS and HO by the **tail route** (dES5 < 0; dSR +0.018 IS, +0.145 HO, neither decisive); **H-COTR-1** supports IS (crowding raises next-4-week adverse semivariance), HO inconclusive; H-COTR-3 registered (aligned crowding and 4-week adverse-move probability). **D-COTCROWD-WIN:** 43 % of V11's IS winning legs become crowded at |z156| >= 1.5 (median 68 days in) vs 22 % of losers, mostly a leg-length effect; base rate 15.8 % of held sessions.
  - **D-BOOKCAND-CENSUS:** 9 of 17 book-tier rows lack a clean OOS read; every clean read lands 2027-06/07; H-FIX-4 was never run (its gate closed), H-OPTMS-2 has no P&L read.
  - **H-WS08-5** (Bybit account long/short ratio as a contrarian return predictor): inconclusive both segments (best cell BTC b -0.016, NW t -2.8, p_rw 0.33).
  - **LATERBK (landed on origin at 7edfe08 while this file was being written; read before commit):** of DESC25's nine rows, three later reads were registered: **LBK-VOLTF-EW4H-L** (the frozen-book VOLTF stream, 2027 H1, read 2027-07-15), LBK-COTX-ENERGY-L (data-failed unless the user refreshes CFTC + yfinance) and LBK-CARRYX1-L (data-failed unless altwk/raw is refreshed). Not registrable per its premise: BOOKX's other 15 non-producible streams, XVB, H-IN1-02 X4, **H-COTR-5s (engine bound to the frozen panel; a 1.5 GB run above the 800 MB cap)**, H-OPTMS-2 and H-FIX-4. This round's draft forward read of VOLTF's stream became a DUP of LBK-VOLTF-EW4H-L and was removed; FWD-COTR5S-F was kept with LATERBK's two obstacles written into its feasibility.
  Where a candidate's target or its neighbour was seen, it says so and either moves to data nobody read or is priced as what it is (section 5, SEEN).
- Files: this report and `research/ideation/2027-01-02e_top20.csv` (IDEATION-25's columns; `judged_power` is the realistic power after DCHK22's haircut where it applies; `before_2030_utc` states the launch window).

## 0. Summary

- **Raw ideas screened: 74.** 18 are specified candidates (section 6). 12 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate | 18 |
| D | exact check: a premise, census, count or decomposition (section 7) | 12 |
| VAR | folded into a kept candidate as an arm or null family | 12 |
| DUP | registered id, finished or running programme, forward read | 16 |
| EXH | on the exhausted / mined-out list (section 4) | 6 |
| LOW | no decision would use the answer | 2 |
| COST | cost break-even unreachable or unmeasurable at our fees | 1 |
| POW | underpowered on the data on disk | 3 |
| DATA | needs a download first (section 9) | 4 |
| SEEN | its target or its data were already seen | 0 (seen leads re-asked on unseen data are KEEP at post hoc prices) |

- **Eight programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-25).

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | start |
|---|---|---|---|---|---|---|---|---|
| 1 | **BKTIER**: does the book tier's own selection rule (IS p < 0.15 plus a same-sign holdout) pick streams that keep earning, replayed walk-forward at historical origins on BOOKX's 323 streams; a robustness-over-time stream filter at book level (DESC25's census and LATERBK's reads; the p < 0.15 tier; robustness over time) | AUD-BOOKTIER-WF | 0.233 | 2 (+2 D) | 0.26 | 0.08 | **0.68** | any free slot |
| 2 | **MACRODEC**: does V11 carry the trend smile (convex in equity's month) that Book v1c's diversification case assumes, and does the crypto sleeve's tie to V11 rise in macro-shock weeks? (cross-asset, macro decomposition, rigorous econometrics) | MEC-V11-SMILE | 0.260 | 2 (+2 D) | 0.43 | 0.10 | **0.63** | any free slot |
| 3 | **XSFUT**: the cross-sectional half of futures trend (FUTHZ's bearing): a within-class 12-1 term on the 2005-09 years nobody printed, a stand-alone XS sleeve and an XS tilt for V11 | MEC-FUT-XS121-CLS | 0.200 | 3 (+1 D) | 0.26 | 0.07 | **0.47** | any free slot, 02:00-20:00 UTC |
| 4 | **CONVX**: is trend's convexity cheaper than the option market's? Break-even moves of spec A's BTC / ETH legs vs a rolled 7-day ATM straddle at real Deribit marks; a convexity-neutral pair (trend + options, edge-first) | MEC-CONVX-COST | 0.233 | 2 (+1 D) | 0.26 | 0.06 | **0.43** | any free slot; the pair after D-TCAL-3 |
| 5 | **ROBTIME**: do per-market trend contributions persist from one 3-year block to the next (robustness over time as a filter, tested before it is used), and does a persistence filter beat random exclusions? | TRT-FUT-TRENDPERSIST | 0.133 | 2 (+1 D) | 0.16 | 0.03 | **0.31** | any free slot |
| 6 | **TRCROWD**: does speculator crowding on the trend's side lower futures trend continuation (the 2023-26 reversal as a crowding question), plus a forward paper read of the H-COTR-5s cap (tier 3a, no read of its own) | MEC-FUT-TSCROWD | 0.200 | 2 (+2 D) | 0.23 | 0.07 | **0.30** | any free slot; the forward id before 02-01 |
| 7 | **CTRPTY**: the counterparty angle on crypto trend: retail account positioning against spec A's entries, the OI-price quadrant (new money vs covering) under the core's trends, and VRPTR's DVOL - RV30 lead read forward (funding / OI / DVOL players) | MEC-LSR-SPECA-SIDE | 0.133 | 3 (+2 D) | 0.26 | 0.04 | **0.27** | any free slot; the forward id before 02-01 |
| 8 | **DEADZ**: V11SIG's dead-zone lead re-asked on 2005-09 (never printed) and forward on 2027 | PH-V11-DEADZ-0509 | 0.030 | 2 (+1 D) | 0.06 | 0.01 | **0.11** | any free slot; the forward id before 02-01 |

- **What the screen found before any test:**
  1. **Gap analysis (section 4a).** The last four rounds (IDEATION-22..25, 36 programmes) covered TradFi futures trend's risk number, horizons, signal shape and PC factors (all null today), crypto trend's card points (six nulls), option-calendar pricing and option-state timing (three nulls), COT on disk and crowding breadth. **Nobody audited the book tier itself**: the p < 0.15 tier admits streams on IS p plus a same-sign holdout, and DESC25 found that no book-tier candidate gets a clean OOS verdict before 2027-06-07. A walk-forward replay of the selection rule on BOOKX's 323 streams (199 alive before 2019) answers now whether that rule selects persistence or noise. Also untouched: **the trend smile / crisis alpha of V11** (the diversification premise of Book v1c), **the cross-sectional half of futures trend** on its own (FUTHZ and FUTPC both point there), **the price of convexity** (H-TR-13 / 14 measured that spec A buys convexity and pays for it, never against what options charge), **persistence of per-market trend edges**, and **counterparty positioning at trend entries** (ls_ratio has been used as a return predictor and in liquidation maps, never against the trend's side).
  2. **Mined out on disk (EXH, section 4a):** carry (CARRYX / FUTCARRY / FUNDX), the option calendar (WKIEV, WKDGAP, HOLOPT, EUHOL, ETHOPT), option-state trend timing (H-TR-22, H-WS08-9, VRPTR), COT direction rules (TFFDIV, COTX), V11 risk budgeting (V11HRP, V11VT, V11CAP: 'no cluster-level change beats noise'), V11's horizon and signal shape (FUTHZ, V11SIG, FUTPC) and card points (six nulls). This round proposes nothing in those cells except the two post hoc leads, on data nobody printed, at post hoc prices.
  3. **V11's 2005-09 years are the one unprinted historical segment on disk for the V11 leads.** The V11SIG panel has 8,674 live market-weeks in 2005-09 (median 38 markets; |S| < 5: 2,389; [5, 10): 2,376), about the size of P2 (9,008). V11SIG printed no 2005-09 bin and FUTHZ printed 2005-09 TS slopes only. This is llm_in_sample (pre-cutoff) data, not a clean holdout, but it is free of this pipeline's selection. The cotx long arm is not a substitute (median 2 live tickers before 2010).
  4. **Actor data are shallow before 2021.** Lake OI 4h: 92 symbols from 2020-08 (17 by 2021-09); ls_ratio 4h: the 23 majors from 2021-08-08 (ENA 2024-04, HYPE 2024-12, SUI 2023-05); funding from 2020-03; **liquidations only from 2026-11-08** (lake and liqpit alike); DVOL (dvol_close) from 2021-03-24. So the actor candidates run on E1 (from 2021-08) to E3; any liquidation-state test is DATA (gap 3).
  5. **Stocks remain untestable** (DESC25: gap 2 is about 1.3 M daily rows, roughly 0.1 GB; 239 of 316 names need their source start fetched). HY OAS on disk starts 2023-11 only; BAA10Y (1986-) serves the credit factor.
- **Recommended first three** (section 8): **BKTIER** (D-BKTIER-P, D-BKTIER-DESIGN; `--mb 800`, about 1 h), **MACRODEC** (D-SMILE-P, D-BOOK-MACROEXPO; `--mb 600`, under 1 h) and **XSFUT** (D-XSFUT-P; V11 engine, `--mb 1000`, 02:00-20:00 UTC). Register the three forward ids before 2027-02-01 regardless of order.
- **Expected yield, honestly.**
  - The 18 priors sum to **1.93** under v4 (IDEATION-25: 1.87): nine of 18 ids are edge kinds at 0.03. Weighted by realistic power (DCHK22's 0.5 haircut applied to joint-period and dependence-heavy rules), they sum to **0.46**. Apply META4's 1.4x single-id error to any one power.
  - Read it as **about one strict support** among the nine measurement ids (AUD-BOOKTIER-WF and MEC-V11-SMILE are the likeliest: both are measurements whose answer the literature or the pipeline's own history makes plausible either way), inconclusive as the modal outcome elsewhere, and the edge ideas priced at 0.03.
  - Kinds: audit 1, mechanical 7, trait 1, own structural 0, overlay 6, direction 1, post hoc 2 (one forward): nine measurement and nine edge ids. **A strict survival on a measurement kind is not an edge**: each licenses a tier rule, a risk-budget premise, a V11 version question, a pairing design, a filter's registration or a context line; the money questions are their own ids.

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across, audit 0.30, own structural 0.20 | **No replication is claimed.** **Counter-readings disclosed:**<br>- AUD-BOOKTIER-WF audits a desk procedure (the book tier's admission rule): audit, min(0.35 / 1.5, 0.30) = 0.233. Read as a mechanical measurement of stream persistence it would be capped 0.26 (prior 0.233 either way).<br>- MEC-V11-SMILE: the trend smile is textbook (Fung-Hsieh; trend's crisis alpha) but post-2010 trend was weak and FUTHZ found P3 reversal: analyst 0.40 -> 0.267, capped **0.26**.<br>- MEC-FUT-XS121-CLS: its IS neighbour (all-market XS 12-1, +0.017 vs line +0.020) was seen; the claim moves its decisive clause to 2005-09 and to within-class ranks: analyst 0.30 -> 0.20.<br>- MEC-CONVX-COST: 0.35 -> 0.233 (H-TR-13 / 14 seen; the option side is unmeasured).<br>- TRT-FUT-TRENDPERSIST is a cross-regime trait (seven 3-year blocks): analyst 0.20 -> 0.133 (under the 0.15 cap).<br>- MEC-FUT-TSCROWD: neighbour H-COTR-3 (adverse-move probability) and H-COTR-1 (semivariance) are registered; the mean-continuation slope is not: 0.30 -> 0.20.<br>- MEC-V1C-MACROTAIL: 0.25 -> 0.167; MEC-LSR-SPECA-SIDE: 0.20 -> 0.133; MEC-OIQUAD-CORE: seen neighbour OIEXH (OI exhausting carried no information at trade level): 0.15 -> 0.10. |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | OVL-BOOKX-ROBFILT, OVL-V11-XSTILT, OVL-V11-PERSISTFILT, OVL-CONVX-PAIR, OVL-V11-DEADZ-F, FWD-COTR5S-F (overlays, 0.03); DIR-FUT-XSSLV (direction, 0.03); FWD-COTR5S-F is priced as an overlay (**a forward read of a tier-3a rule's outcome is an edge claim, not a replication**); PH-V11-DEADZ-0509, PH-VRP-TREND-F (post hoc, 0.03; **a seen lead re-asked on unseen years or forward stays post hoc**). No 'X beyond Y' id this round |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even in Sharpe, R per trade or weekly sigma |
| IP-1 uses the premise pilot's power | Every judged power is a placeholder from section 2's counts; the premise restates it with a real-noise simulation. Thin holdouts (V11's 26 HO weeks; EDGE20's 180 HO days; the option file's HO weeks 2026-07 .. 11) get an IP-1 later read if the premise's HO power is below 0.5 (section 10). Three ids are forward by construction |
| PS-1(d): null simulation of the registered metric with the real design | **No naive rule is proposed for a verdict, and every rule names at least two null families; the line is the widest** (DCHK22 bearing 4: naive rules falsely pass 5.5-50 %; today's additions: V11CAP's bare D > 0 falsely supports 79-88 % against random caps; CRLEAD's ideation lines 27-35 %; CHML's single null exceeded by equal-accuracy worlds in 80 %; FUTHZ's pooled OLS t up to 32 %; V11SIG's missing common-shift family 12.9 %). **Per programme:**<br>- **BKTIER**: for AUD-BOOKTIER-WF, (i) **random same-size selections** from each origin's eligible set (the decisive family: does the tier beat picking as many streams at random?), (ii) **family-stratified label permutation** (selection flags permuted within family prefix, keeping family mix), (iii) a **centred stationary block bootstrap** of the paired forward difference (60-day blocks), (iv) **planted-persistence worlds** (each stream's forward mean set to its IS mean shrunk by a planted factor 0 / 0.5) to check the rule calls 0 at <= 5 % and 0.5 at the stated power; for OVL-BOOKX-ROBFILT the same (i)-(iii) with random inclusion at the filter's monthly count;<br>- **MACRODEC**: for the smile, (i) a month-block bootstrap centred on a planted zero quadratic, (ii) **shifted-pairing worlds** (V11's months paired with ES months shifted by >= 24 months: keeps both marginals, destroys co-movement), (iii) a **planted linear-only world** (V11 = beta x ES + noise with V11's real residual: the rule must not call a smile), (iv) **vol-standardised returns** (each month divided by the month's ex-ante EWM sigma: VIXTIE's lesson, no correlation or curvature across vol states without it); for the macro tail, exceedance-correlation lines from planted Gaussian and planted Student-t worlds with the real marginal vols (so a fat-tailed but constant-dependence world does not pass);<br>- **XSFUT**: the FUTHZ five families (own-series shift, sign-flip, planted 12-month, week-block and market-block bootstraps) plus **within-class rank permutation** per week; for the sleeve and the tilt, V11CAP's lesson: **random-reweight worlds matched in turnover** (any reweighting of two correlated halves moves Sharpe a little) and the centred week bootstrap;<br>- **CONVX**: (i) **shifted-move worlds** (the trend leg's weekly P&L paired with the underlying's move from a week >= 26 weeks away: destroys both convexities), (ii) a week-block bootstrap of the paired regressions (8-week blocks), (iii) **planted equal-cost worlds** (trend P&L simulated as a straddle with the option market's break-even plus the trend leg's real residual: the rule must call no difference at <= 5 %); for the pair, the same plus random-sign option overlays;<br>- **ROBTIME**: (i) **market labels permuted within class per block**, (ii) **AR(0) planted worlds** (each market's block Sharpes drawn i.i.d. from its class's distribution: zero persistence by construction), (iii) a block-bootstrap of weeks within blocks; for the filter, **random exclusions at the same count** (V11CAP's family: any 10-market change raises Sharpe a little) and the centred week bootstrap;<br>- **TRCROWD**: (i) **crowding flags shifted by >= 52 weeks** per market (keeps each market's crowding frequency, destroys alignment), (ii) **random flags at each market's real on-rate**, (iii) week-block and market-block bootstraps; Driscoll-Kraay t as a diagnostic only; for the forward cap, lines recomputed on the 2027 window from random-flag caps at the same on-rate and the window's week bootstrap;<br>- **CTRPTY**: (i) the **state series shifted by >= 90 days** (keeps state persistence), (ii) **label swaps within side x era**, (iii) **random-walk price worlds that keep spec A's stop geometry** (DRVEXT / CHML family: stop proximity alone makes splits look informative), (iv) state-time block bootstrap (30-day blocks); side-stratified, basket-hedged primaries (CHML's and MLFILT's bearing: never a side-mixed split);<br>- **DEADZ**: V11SIG's five families **including the common-shift worlds** (without them 12.9 % false contradiction) and **drift-demeaned targets as the primary** (V11SIG: most pooled concavity was drift); for the forward overlay, random-flatten worlds matched in flattened share and the window's week bootstrap |
| PS-1 premise step (RB-1 reproduction) | BKTIER reproduces BOOKX's 3a screen and its 65-stream frozen book from bookx/streams.parquet at the 2026-12-22 origin (the rule as BOOKX ran it); MACRODEC reproduces V11's official stream (IS 0.379 on 2010-26H1, futtail/v11_official sha ad42297d491488d7 against V11U's 0.5663 sha16 1392e4c88ee00ff1) and v1c's daily book; XSFUT, ROBTIME, TRCROWD and DEADZ reproduce V11U's 0.5663 and V11SIG's panel sha bbba91f754cd5876 (and FUTHZ's XS 12-1 IS +0.017 as a code check); CONVX reproduces BETATR's core series (betatr/series.npz 61d5d2c7d9734951) and OPTREL's w1 on 20 random days from the month files; CTRPTY reproduces EDGE20's 560 / 469 / 790 / 131 closed trades and VRPTR's DVOL view (DCHK19b's W view) |
| PS-1 proxy rule (b) | Named proxies: BOOKX's stream returns as recorded (each stream's own costs); yfinance continuous contracts and cash-index proxies for the 46 V11 markets (as V11U); ES from the V11 panel as the equity factor (FRED SP500 starts 2016); EDGE20's Binance stream for spec A; Bybit account buy ratio (lake ls_ratio 4h) for retail positioning; Bybit OI 4h summed over the majors for market-wide OI; Deribit marks for option premia |
| TW-1 | Nothing is tuned on outcomes: BOOKX's frozen 3a rule and its p < 0.15 threshold; origins every 1 July 2019-2025 and 2026-01-01; 6-month pseudo-holdouts and 12-month forward windows; a 36-month trailing window and a 2-of-3 yearly sign rule for the stream filter; calendar months for the smile; 7 non-overlapping 3-year blocks from 2005; a 6-year trailing window and a 30-market floor for the persistence filter; |z156| >= 1.5 (COTR-5's usable z); 12-1 = 52 weeks skipping 4; XS share 0.75 (vs V11's 0.50); Friday 08:00 UTC weekly straddles at the strike nearest the index; ls z on a trailing 90-day window with |z| >= 1; OI quadrants on 24-hour changes; |S| < 5 (V11SIG's bin edge) |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | No return claim among the measurement ids: `tier3a_eligible: false`. The overlays and the direction ids could be tier 3a only after a clean holdout pass net of every cost |
| Exhausted list | section 4a, EXH rows |
| Principle 1 | Nothing here reads LLM decisions. Every id tests deterministic rules (BOOKX's streams and selection rule, V11, spec A) or data |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| BOOKX stream file | data/research/bookx/streams.parquet (54d7badbf0b34857) | 1,735,598 rows (sid, date, r); **323 streams**, 1996-06-28 .. 2026-12-22; first-date quantiles 1996 / 2006-01 / 2008-06 / 2021-01 / 2026-03; **alive by 2012: 191; 2016: 197; 2019: 199; 2021: 247; 2023: 306**; families COTX 78, XTA 77, TRENDSR 68, OPTX 26, WS16 25, XSEQ 14, CARRY 8, RELX 8, TRB 4, FUNDX 3, PORT 3, RVX 3, XSEW 3, VOLTF 1, VOLX 1, WKMMR 1; frozen_book.json keys as_of, config, n, families, weights, rule | BKTIER (origins 2019-2026 have 199-306 eligible streams) |
| XVB streams | bookx/streams_xvb.parquet (3f947bf397b6004f) | 6,634 rows, 2023-04-19 .. 2026-12-21 | BKTIER arm (post hoc addendum streams) |
| V11 official stream | futtail/v11_official.parquet (ad42297d491488d7) | 5,677 daily rows 2005-01-04 .. 2026-12-22 | MACRODEC |
| V11 per-market weekly sleeve | futtail/weekly_market_sleeve.parquet (a5b395f81075b5e5) | 1,144 weeks x 46 markets, 2005-01-10 .. 2026-12-14 | ROBTIME, TRCROWD |
| V11U variants | v11u/streams.parquet (69fb30a0c0fa86fe) | 6,970 rows, 19 variants incl. LOO-class books, CLASS-EQ, PIT-COT | ROBTIME arms, RB-1 |
| V11SIG weekly panel | v11sig/panel.npz (bbba91f754cd5876) | S, Z, Z4, N, GV, VP, SP (3 speeds), XSN: 1,408 weeks x 47 names, 2000-01-07 .. 2026-12-22; **live market-weeks (S only): 2000-04 0; 2005-09 8,674 (|S| < 5: 2,389; [5, 10): 2,376; median 38 markets); 2010-18 19,632; 2019-22 9,008; 2023-26H1 8,204; HO 1,193** | DEADZ, XSFUT (XSN read as the XS component; D-XSFUT-P checks it against a rebuilt 12-1) |
| cotx panel | cotx/panel.parquet (8a389bb3ffc92590) | 48,032 rows, 66 columns (L52 / L156 / L260 z, cotidx, D1 / D4, HL ...), reports 1986-01-15 .. 2026-12-16, 29 tickers | TRCROWD (27 V11 COT markets, per DESC25) |
| Book v1c | bookv1/book_daily_v1c.parquet (90d3ae500c360744); futtail/weeks_v1c.parquet (9ebb76c909ec2f91) | daily v1c / v1b / v1cP / v1bP 2021-01-01 .. 2026-12-22; weekly v1c with contrib_CRYPTO, contrib_FUT, vix, dvix ... 309 weeks | MACRODEC (MEC-V1C-MACROTAIL) |
| BETATR core | betatr/series.npz (61d5d2c7d9734951), core_basket.npz (0a084aefc2d15319) | trade x day P&L matrices D, H (1,956 trades x 2,187 days); core basket trades 110; btc_ret, bsk_ret | CONVX, CTRPTY |
| BTC / ETH options | data/research/options btc_2020-01 .. 2026-11 (83 months); options_eth eth_2024-11 .. (26 months) | per instrument-hour: expiry, strike, cp, last_mark, last_iv, last_index, volume; 42 expiries in the 2023-06 file | CONVX (weekly ATM straddles; ETH arm from 2024-11). **Irreplaceable: read-only** |
| FRED macro | data/research/macro (29 series, vintage-aware: obs_date, value, rule_ts, first_seen_ts, effective_ts) | VIXCLS 1990-; DTWEXBGS 2006-; DFII10 2003-; BAA10Y 1986-; T10YIE 2003-; DGS2 1976-; THREEFYTP10 1990-; T10Y3M 1982-; SAHMREALTIME 1959-; DCOILWTICO 1986-; **HY OAS only 2023-11-**; SP500 2016- | MACRODEC (use effective_ts for point in time) |
| lake open interest | lake open_interest venue=bybit interval=4h | 92 symbols, 2020-08-04 .. 2027-01-02, 299,827 rows; 17 symbols by 2021-09 | CTRPTY (MEC-OIQUAD-CORE) |
| lake ls_ratio | lake ls_ratio period=4h | the 23 majors, 2021-08-08 .. (AVAX 09-15, ATOM / NEAR 10-11, SUI 2023-05-03, ENA 2024-04-02, HYPE 2024-12-05); 256,178 rows | CTRPTY (MEC-LSR-SPECA-SIDE) |
| lake funding, DVOL | lake funding (92 symbols, 2020-03-25 ..); alt_series deribit dvol_close 2021-03-24 .. (102,014 rows) | partitions and counts only | CTRPTY |
| liquidations | lake liquidations (239 symbols) and liqpit/hourly | **both start 2026-11-08** | liquidation-state tests are DATA (gap 3) |
| stocks | data/research/eq | DESC25: no name before 2026; gap 2 about 1.3 M rows / 0.1 GB | DATA (gap 2) |

## 3. Method

- **Generation.** Seven directions, each walked against the data on disk, the done list, the running items (DESC25, landed during this round), the queued ones (HOLSTRAD, FRISTRAD after D-TCAL-3) and the exhausted list:
  1. **the gap analysis first** (section 4a): what the last four rounds did not touch, and what is mined out;
  2. today's bearings and post hoc leads: V11SIG's dead zone and class split; VRPTR's DVOL - RV30; FUTHZ's XS half and P3 reversal; FUTPC's 'diversification escaped the reversal'; V11CAP's 'any cap raises Sharpe'; BETATR's core; CHML's 'judge on hedged or side-conditioned targets'; DESC25's nine rows without a clean read;
  3. the user's standing priorities: the book-level p < 0.15 tier and its OOS reads (BKTIER), trend + options edge-first and capital-agnostic (CONVX, XSFUT), robustness over time as a filter (ROBTIME, OVL-BOOKX-ROBFILT), cross-asset macro with rigorous econometrics (MACRODEC), COT positioning and reflexivity (TRCROWD), the regime / actor angle (CTRPTY), many model families with assumption checks (in the arms);
  4. desk numbers a pending decision would change (the tier rule; Book v1c's diversification premise; V11's XS share; the COTR-5s cap's status);
  5. crowd-vs-rule leads (retail leaning against the trend's entry; crowding arriving in a mature trend);
  6. data on disk that earlier rounds missed (V11's 2005-09 years; BOOKX's pre-2019 streams as a selection laboratory; the option month files for straddle P&L rather than implied variance);
  7. honest edge ideas priced at analyst / 3.
- **Screens, in order:** a decision uses the answer; novelty (registry, pending, ledger, rounds 1-25, running and queued programmes); the exhausted list; data actually on disk (pilot); power from pilot counts; seen data (every candidate checked against printed numbers, including numbers derivable by arithmetic from printed ones, section 5); cost break-even; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-25.
- **Realistic power** from the pilot's counts and noise already measured: BOOKX stream counts per origin and the book Sharpe-difference lines of V11HRP / V11CAP (about +-0.06 to +-0.19 per 10-16 years; a 12-month forward window is far noisier); about 258 V11 months (2005-26H1); V11's weekly panel per period (section 2); spec A trades per era (EDGE20) and about 270 IS weeks with a Deribit weekly expiry; effects shrunk by a third (META3); joint power = product over periods; **DCHK22's 0.5 haircut on every rule that needs two or more periods or rests on concurrent states** (AUD-BOOKTIER-WF, MEC-V11-SMILE, MEC-FUT-XS121-CLS, MEC-CONVX-COST, TRT-FUT-TRENDPERSIST, MEC-FUT-TSCROWD, MEC-LSR-SPECA-SIDE, MEC-OIQUAD-CORE, MEC-V1C-MACROTAIL).
- **Statistics (house rules):** log returns, vol-standardised returns for every regression and correlation across states, Student-t errors in the planted worlds, ADF + KPSS on every regressor that enters a time-series model (macro innovations, crowding z, ls z, OI growth), HAC / Driscoll-Kraay / clustered SEs only as diagnostics beside calibrated lines, paired differences on the same days, purged walk-forward for every fitted weight, Holm within a programme, Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading. For MACRODEC's factor set: hierarchical clustering (Ward on 1 - |rho| of the innovations, IS only) compresses the nine macro innovations to one PC per cluster before any regression (the user's 'clustering compression vs multicollinearity' rule), with VIFs and condition numbers reported and the raw-innovation regression as an arm.
- **Segments.** IS / HO split at 2026-07-01. V11 programmes: IS 2010-26H1 with periods P1 2010-18, P2 2019-22, P3 2023-26H1; **2005-09 is the decisive unprinted segment for the two V11 leads (still llm_in_sample)**; HO 2026-07 .. 12-22 (26 weeks). BKTIER: origins 2019-07 .. 2025-07 with forward windows ending by 2026-06-30 = IS; origin 2026-01-01's forward 2026-07 .. 12-22 = HO. EDGE20 stream: E1 2021-22 (actor ids from 2021-08-08), E2 2023-24H1, E3 2024H2-26H1, HO 2026-07 .. 12-28. Options: E1-E3 by the same dates, 2020 an arm (no spec A leg before 2021), HO 2026-07 .. 11. Book v1c: 2021-26H1 IS, HO 2026-07 .. 12. Forward ids: calendar 2027.

## 4. What is on disk, what is closed, what is left

### 4a. Gap analysis (IDEATION-22..25 against the user's standing priorities)

| standing priority / dimension | programmes in IDEATION-22..25 (launched) | status | weighted here |
|---|---|---|---|
| **book-level p < 0.15 tier, OOS reads** | BOOKX / V1C / FUTTAIL earlier; DESC25 census and LATERBK's three later reads today | **gap**: the tier's admission rule has never been tested for persistence; 9 of 17 rows lacked a clean read (LATERBK registered 3; 6 not registrable); every clean read lands 2027-06/07 or later | **BKTIER** (the rule audited now on history; a stability filter) |
| trend (TradFi futures) | V11HRP, V11VT, FUTHZ, V11SIG, FUTPC, V11CAP | **mined for risk budgets, horizons, signal shape and PCs** (all inconclusive); left: the XS half, the smile, per-market persistence, crowding | **XSFUT, MACRODEC, ROBTIME, TRCROWD** |
| trend (crypto, spec A) | SIDEH, SPECQ, SPECLIQ, TSTOPBY, EDGE20, CLUSBR, CLUSEXIT, BYBOOK, MLFILT, BETATR, CRLEAD + 7 card-point programmes | card points **EXH** (six nulls); left: counterparty positioning at entries, the OI-price quadrant | **CTRPTY** |
| options | WKIEV, WKDGAP, EUHOL, HOLOPT, HOLMM, ETHOPT, VRPTR | calendar **EXH**; state timing **EXH** (third null); money tests wait for D-TCAL-3 | **CONVX** (options as the price of trend's convexity: the one unmeasured use) |
| edge-first, capital-agnostic | DCHK22 capacity, SPECLIQ, BETATR | spec A small below 10-15k per trade; the core 'lean, not proven' | XSFUT (46 liquid futures), CONVX (BTC / ETH options and perps) |
| robustness over time as a filter | VOLTF's meta-filter (per config) | never at stream or market level | **ROBTIME**, OVL-BOOKX-ROBFILT |
| COT positioning | TFFBTC, TFFNQ, TFFDIV, COTR (earlier), D-COTCROWD-WIN | direction rules **EXH** on disk; the crowding cap is tier 3a with no read | **TRCROWD** (continuation slope; the cap's forward read) |
| reflexivity / actors (funding, OI, liquidations, DVOL) | FRAGIL, OIEXH, FCROWD, DRVEXT, LEADS, CRLEAD | crowding breadth and card points mined; **counterparty side at entry and market-wide OI quadrants untested**; liquidations DATA | **CTRPTY** |
| macro modelling, PCA / clustering | MACROPC, FRAGIL, V11HRP, FUTPC | PCA as signals null (FUTPC); never used to decompose the book's cross-asset tail | **MACRODEC** (cluster-compressed macro factors) |
| many model families / rigorous ML | TFMRV, MLFILT, CHML, V11SIG (ML) | ML on streams and card features null or worse than linear | arms only (smile: quadratic, piecewise-linear, isotonic, quantile; XS: sign, rank, level) |
| horizons | weekly (FUTHZ, V11VT) | done | monthly (MACRODEC), 3-year blocks (ROBTIME) |
| stocks | none | DATA (gap 2, about 0.1 GB) | - |

**Mined out (EXH) this round:** carry on disk; the option calendar; option-state trend timing; COT direction rules on disk; V11 risk budgeting; V11 horizon / signal shape / PCs; card points. **Post hoc leads** are the exception: re-asked on unseen years or forward, priced 0.03.

### 4b. Directions

| direction | on disk | closed (DUP / done / running / exhausted) | left, and its form here |
|---|---|---|---|
| **the book tier's selection rule** | bookx/streams.parquet, frozen_book.json, BOOKX code | BOOKX's one-shot selection (2026-12-22), the frozen book's forward read (H-BOOKX-F1 / F2, 06-22), DESC25's census, LATERBK's three later reads | **AUD-BOOKTIER-WF**, **OVL-BOOKX-ROBFILT** (VOLTF's stream already has LBK-VOLTF-EW4H-L) |
| **V11's smile and the book's macro tail** | futtail/v11_official, V11 panel ES, FRED macro, bookv1 v1c | FUTTAIL (v1c's bad weeks and a cluster cap), VIXTIE (crypto-Nasdaq tie by VIX state), MACROPC (PCA for BTC variance) | **MEC-V11-SMILE**, **MEC-V1C-MACROTAIL** |
| **the cross-sectional half of futures trend** | V11SIG panel (XSN), V11 engine | FUTHZ's pooled XS term (seen), V11's built-in 50 % XS | **MEC-FUT-XS121-CLS**, **DIR-FUT-XSSLV**, **OVL-V11-XSTILT** |
| **the price of convexity** | options month files, BETATR core, bn1h | H-TR-13 / 14 (convexity measured on price moves), H-OPTX-4 / 5 (options to express trend), H-OPTMS-2 (short straddle re-costed) | **MEC-CONVX-COST**, **OVL-CONVX-PAIR** |
| **per-market trend persistence** | futtail weekly sleeve, v11u LOO streams | TFTRAIT / CRYTRAIT (crypto traits), D-V11-PARAM | **TRT-FUT-TRENDPERSIST**, **OVL-V11-PERSISTFILT** |
| **crowding and the P3 reversal** | cotx panel, V11 panel | H-COTR-1 / 2 / 3 / 5 / 5s, D-COTCROWD-WIN | **MEC-FUT-TSCROWD**, **FWD-COTR5S-F**, D-P3REV-DECOMP |
| **counterparties of crypto trend** | lake ls_ratio, OI, DVOL; EDGE20 stream | H-WS08-5 (LS as a return predictor), H-RELX-16, LQ2 account ratio (liquidation map), OIEXH, FRAGIL, VRPTR | **MEC-LSR-SPECA-SIDE**, **MEC-OIQUAD-CORE**, **PH-VRP-TREND-F** |
| **V11's dead zone** | V11SIG panel 2005-09, trendsr.forward cache | V11SIG (seen IS / HO) | **PH-V11-DEADZ-0509**, **OVL-V11-DEADZ-F** |

## 5. Screening results

- **D (12):** section 7.
- **VAR (12):**
  1. XVB's seven post hoc streams as a separate origin set (AUD-BOOKTIER-WF, arm);
  2. a Sharpe-rank selection at matched count instead of the p rule (AUD-BOOKTIER-WF, arm: is the tier better than 'top-k by IS Sharpe'?);
  3. piecewise-linear (up / down ES months), isotonic and quantile (q10 / q90) smile shapes (MEC-V11-SMILE, families with assumption checks);
  4. the smile against BTC's month (crypto crisis alpha) and against the cluster-compressed macro factor (MEC-V11-SMILE, arms);
  5. per-class XS terms and sign / rank / level regressors (MEC-FUT-XS121-CLS, arms);
  6. a 50 / 50 blend of V11 and the XS sleeve (DIR-FUT-XSSLV, arm, not a verdict);
  7. ETH straddles from 2024-11 and 14-day straddles (MEC-CONVX-COST, arms);
  8. per-class persistence and the LOO-class books (TRT-FUT-TRENDPERSIST, arms);
  9. the crowding slope on legs younger vs older than 60 days (MEC-FUT-TSCROWD, arm: D-COTCROWD-WIN's leg-age confound);
  10. funding z at entry as a second counterparty measure (MEC-LSR-SPECA-SIDE, arm);
  11. V11SIG's class split (Metals / Equity concave, Ags convex) on 2005-09 (PH-V11-DEADZ-0509, arm);
  12. ETH DVOL - RV30 (PH-VRP-TREND-F, arm).
- **DUP (16):** BOOKX's frozen-book forward read (H-BOOKX-F1 / F2); a forward read of VOLTF's frozen-book stream (LBK-VOLTF-EW4H-L, registered by LATERBK during this round); spec A's straddle profile and intercept (H-TR-13 / 14); convex trend with long options (H-OPTX-4); the trend-conditional vol book (H-OPTX-5); COT crowding and adverse semivariance / adverse-move probability / maturity skew (H-COTR-1 / 3 / 2); the COTR-5 cap inside v1c (H-COTR-5, IS); the LS ratio as a BTC return predictor (H-WS08-5); LS z in relative-value rules (H-RELX-16); V11's HRP / weekly IDM / equity cap (V11HRP, V11VT, V11CAP); TS horizons and speed tilt (FUTHZ); PC trend (FUTPC); V11 response curve and ML scalar (V11SIG); option-state gate (VRPTR); the alt core vs alt book (BETATR, later read 09-14); crypto per-coin trend traits (TFTRAIT / CRYTRAIT).
- **EXH (6):** a seventh card point (crowd / OI / zone as verdict points); another option-state trend gate at a new tenor (term slope from deribit_svi: a fourth try of a thrice-null idea); a fourth V11 risk-budget change (cluster caps on other classes); COT direction rules on the 29 cotx tickers; weekend / holiday option pricing cells; futures carry on the 46 (FUTCARRY).
- **LOW (2):** re-tuning the 3a tier's p threshold by the audit's outcome (the audit answers 'does the rule select persistence'; choosing a new threshold on the same origins would be tuning); per-market COT crowding maps without a decision.
- **COST (1):** a daily-rebalanced convexity-neutral pair (daily straddle rolls at Deribit half-spreads far above any measured edge; the weekly roll is kept, and even that waits for D-TCAL-3).
- **POW (3):** liquidation imbalance on 2026-11 .. 12 only (eight weeks); XS momentum on the cotx long arm 1988-2009 (median 2 live tickers); ls_ratio on non-major coins (no history before 2026).
- **DATA (4):** historical market-wide liquidation prints before 2026-11 (gap 3); CFTC 2027 reports if no refresh path exists (gap 4, checked by D-COTR5S-FEED); stock history (gap 2, carried, sized by DESC25); MOVE-style rates-vol index (not on FRED; the DGS2 realised vol is used instead, so this one is noted, not needed).
- **SEEN (0):** every seen lead is re-asked on unseen data or forward and priced as post hoc.
- **Checked against printed numbers (the ideation-missed-seen-numbers lesson):** AUD-BOOKTIER-WF: BOOKX printed its one-shot selection at 2026-12-22 and the frozen book's IS / HO Sharpes; **no walk-forward replay of the rule at earlier origins and no 'selected vs random' forward difference was printed**. OVL-BOOKX-ROBFILT: VOLTF's per-config meta-filter is a different object; no stream-level filter printed. MEC-V11-SMILE: V11HRP / V11VT / V11CAP printed V11's Sharpe, vol and drawdown, FUTTAIL printed v1c's bad-week structure (weeks_v1c 'bad', 'vix', 'dvix' columns); **no monthly V11 curvature on equity was printed** (D-SMILE-P lists FUTTAIL's printed numbers before registration). MEC-V1C-MACROTAIL: VIXTIE printed crypto's tie to Nasdaq by VIX state, not the v1c components' tie to each other. MEC-FUT-XS121-CLS: FUTHZ printed the all-market XS 12-1 (IS +0.017, periods +0.008 / +0.029 / +0.019); **within-class ranks and the 2005-09 XS term are unprinted**; the IS clause is a seen neighbour, priced so. DIR-FUT-XSSLV / OVL-V11-XSTILT: no XS-only book was run. MEC-CONVX-COST: H-TR-13 / 14 printed spec A's convexity and negative intercept across 23 symbols on bn; **no option break-even, no straddle P&L and no comparison** printed. TRT-FUT-TRENDPERSIST: no per-market block persistence printed (V11CAP printed random-cap Sharpes). MEC-FUT-TSCROWD: H-COTR-1 / 3 printed semivariance and adverse-move results; D-COTCROWD-WIN printed counts; **no crowded-vs-uncrowded TS continuation slope was printed**. MEC-LSR-SPECA-SIDE: H-WS08-5 printed the LS ratio's BTC return slope; **no split of spec A trades by retail side was printed**. MEC-OIQUAD-CORE: OIEXH printed the 'OI exhausting' card point on open trades (no information); quadrants of market-wide OI under the core are unprinted. PH-VRP-TREND-F, PH-V11-DEADZ-0509, OVL-V11-DEADZ-F: post hoc by construction.

## 6. Full specifications, top 18 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime | start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | AUD-BOOKTIER-WF | BKTIER | audit | 0.233 | 3 | 0.85 | 1.5 | 0.625 | 0.30 | yes (7 origins 2019-25) | any free slot |
| 2 | MEC-V11-SMILE | MACRODEC | mechanical | 0.260 | 2 | 0.9 | 1 | 0.488 | 0.30 | yes (P1-P3) | any free slot |
| 3 | MEC-CONVX-COST | CONVX | mechanical | 0.233 | 2 | 0.8 | 1 | 0.393 | 0.25 | yes (E1-E3) | any free slot |
| 4 | MEC-FUT-XS121-CLS | XSFUT | mechanical | 0.200 | 2 | 0.9 | 1 | 0.380 | 0.30 | yes (2005-09 and P1-P3) | any free slot, 02:00-20:00 UTC |
| 5 | MEC-V1C-MACROTAIL | MACRODEC | mechanical | 0.167 | 2 | 0.8 | 1 | 0.287 | 0.15 | yes (E1-E3) | with MEC-V11-SMILE |
| 6 | MEC-FUT-TSCROWD | TRCROWD | mechanical | 0.200 | 1.5 | 0.85 | 1 | 0.275 | 0.30 | yes (P1-P3) | any free slot |
| 7 | TRT-FUT-TRENDPERSIST | ROBTIME | trait (cross-regime) | 0.133 | 2 | 0.9 | 1.5 | 0.270 | 0.20 | yes (7 blocks) | any free slot |
| 8 | MEC-LSR-SPECA-SIDE | CTRPTY | mechanical | 0.133 | 1.5 | 0.85 | 1 | 0.190 | 0.20 | yes (E1-E3) | any free slot |
| 9 | MEC-OIQUAD-CORE | CTRPTY | mechanical (seen neighbour) | 0.100 | 1.5 | 0.8 | 1 | 0.140 | 0.15 | yes (E1-E3) | with MEC-LSR-SPECA-SIDE |
| 10 | OVL-BOOKX-ROBFILT | BKTIER | overlay | 0.030 | 3 | 0.85 | 1.5 | 0.107 | 0.20 | yes (2012-26H1) | with AUD-BOOKTIER-WF |
| 11 | DIR-FUT-XSSLV | XSFUT | direction | 0.030 | 3 | 0.9 | 1 | 0.101 | 0.25 | yes (2005-26H1) | with MEC-FUT-XS121-CLS |
| 12 | PH-V11-DEADZ-0509 | DEADZ | post hoc | 0.030 | 2 | 0.9 | 1 | 0.074 | 0.30 | no (2005-09 only) | any free slot |
| 13 | OVL-CONVX-PAIR | CONVX | overlay | 0.030 | 3 | 0.6 | 1 | 0.074 | 0.15 | yes (E1-E3) | after D-TCAL-3 (~01-25) |
| 14 | OVL-V11-XSTILT | XSFUT | overlay | 0.030 | 2 | 0.85 | 1 | 0.071 | 0.10 | yes (P1-P3) | after MEC-FUT-XS121-CLS |
| 15 | OVL-V11-PERSISTFILT | ROBTIME | overlay | 0.030 | 2 | 0.85 | 1 | 0.071 | 0.10 | yes (2011-26H1) | after TRT-FUT-TRENDPERSIST |
| 16 | OVL-V11-DEADZ-F | DEADZ | overlay (forward) | 0.030 | 2 | 0.7 | 1 | 0.062 | 0.10 | yes (a 2027 read of a 2010-26 lead) | register before 2027-02-01; read on or after 2028-01-15 |
| 17 | FWD-COTR5S-F | TRCROWD | overlay (forward) | 0.030 | 2 | 0.4 | 1 | 0.044 | 0.15 | yes (a 2027 read of a 2005-26 rule) | register before 2027-02-01; read on or after 2028-01-15 |
| 18 | PH-VRP-TREND-F | CTRPTY | post hoc (forward) | 0.030 | 1 | 0.6 | 0.5 | 0.028 | 0.10 | yes (a 2027 read of an E2 lead) | register before 2027-02-01; read on or after 2028-01-15 |

Analyst priors are in the CSV (`analyst_prior`). Families are registry labels mapped by research/ledger/trials.yaml (each premise checks with `ledger.family_of`): AUD-BOOKTIER-WF takes the desk-audit label used by D-BOOKCAND-CENSUS (DESKAUD -> FORECAST); OVL-BOOKX-ROBFILT takes BOOKX's registry label (premise check); the V11 programmes (MACRODEC's smile, XSFUT, ROBTIME, DEADZ) take V11U's label (V11U -> TREND); MEC-V1C-MACROTAIL takes MACROPC's label (macro_models -> FORECAST); MEC-FUT-TSCROWD and FWD-COTR5S-F take H-COTR-1's / H-COTR-5s's labels (COTR-A / COTR-B, premise check); CONVX takes H-TR-13's label (tr_fac) for the measurement and OPTMS's for the pair; CTRPTY takes H-WS08-5's label for MEC-LSR-SPECA-SIDE, OIEXH's for MEC-OIQUAD-CORE and H-TR-22's (tr_bias) for PH-VRP-TREND-F. Do not write FORECAST or TREND as a registry label. D-ids are descriptive (DESKAUD, no trial count). **Cross-regime** means two or more IS periods, eras or origins, or a 2027 read of a quantity first measured in 2026 or earlier.

---

### 1. AUD-BOOKTIER-WF (BKTIER primary): does the book tier's admission rule select streams that keep earning?

- **Claim.** BOOKX's frozen 3a screen, applied as written (IS one-sided p < 0.15 pooled or per asset, plus a same-sign pseudo-holdout), replayed at origins T = 1 July of 2019 .. 2025 and 2026-01-01 on bookx/streams.parquet. At T, a stream is eligible if it has >= 36 months of returns before T - 6 months; its 'IS' is its history to T - 6 months and its 'pseudo-holdout' the 6 months to T; nothing after T is read. Selected set S_T, eligible set E_T. Forward window: T .. T + 12 months (the last IS origin's window ends 2026-06-30; origin 2026-01-01's window is 2026-07-01 .. 12-22 = HO). Each set is combined at equal ex-ante risk (each stream scaled by its trailing 252-day vol at T, one scalar per stream per window). **Statistic:** the mean over IS origins of the paired annualised Sharpe difference D_T = SR(S_T book) - SR(E_T book) over the forward window. **H1: mean D > 0 above the widest calibrated line (section 1, BKTIER families; random same-size selections decisive), with the selected book's forward Sharpe > 0 at the pooled level.** Contradicts iff mean D < the lower line (the tier selects streams that revert: selection is noise plus reversal). HO reported (one origin; IP-1 later read on the 2027 origin if HO power < 0.5).
- **Why.** The user's book-level p < 0.15 tier (12-22) admits streams that would have been discarded as inconclusive, judged by walk-forward joint book Sharpe. DESC25 found that no book-tier candidate gets a clean OOS verdict before 2027-06-07, and that 9 of 17 rows have no read at all. The rule itself can be audited now: BOOKX's 323 streams include 199 alive before 2019, so the rule can be replayed at seven historical origins with real forward windows. If selected streams beat random same-size picks out of sample, the tier has earned its place and Book v1c's admissions stand; if not, the tier's admissions need a haircut toward the eligible-set average (or a stricter rule) before any capital decision.
- **Comparator.** The eligible-set book E_T (equal risk) and random same-size draws from E_T.
- **Arms.** Sharpe-rank selection at matched count (VAR 2: is the p rule better than 'top-k by IS Sharpe'?); the p < 0.05 threshold (the pre-tier rule); per family (COTX, XTA, TRENDSR, OPTX, WS16 ...); XVB streams as their own set (VAR 1); forward windows of 6 and 24 months; an HRP combination instead of equal risk (BOOKX's recipe).
- **Seen.** BOOKX's one-shot selection and frozen book; DESC25's census. No replay, no random-selection comparison printed.
- **PS-1(d).** Random same-size selections; family-stratified label permutation; centred stationary block bootstrap of the paired forward difference (60-day blocks); planted-persistence worlds (0 and 0.5 of IS mean carried forward); the widest line. **Design-time look-ahead:** many streams were designed (parameters, universes) with knowledge of data after T; this biases persistence upward for both S and E, and the random-selection family absorbs the part common to all eligible streams; the audit measures the selection step conditional on the designs, and says so.
- **Prior.** Analyst 0.35 (selection on IS p is weakly informative in most literatures, and the same-sign holdout screen adds a little; but the streams' IS Sharpes are small and many families share factors) -> **0.233** (audit cap 0.30 not binding).
- **Realistic power.** Seven overlapping-universe origins; the paired difference of two correlated books over 12 months has a noise of about 0.3-0.5 Sharpe per origin, about 0.15 pooled after the cross-origin correlation; a shrunk selection effect of 0.25 Sharpe is found at about 0.6; DCHK22's haircut (dependence-heavy) gives **0.30**.
- **Cost break-even.** None (each stream carries its own recorded costs; the audit changes which streams are admitted, not their turnover).
- **Decision changed.** Whether the p < 0.15 tier stands as Book v1c's admission rule, and the haircut applied to tier streams' IS Sharpe when sizing (user; risk limits stay hard).
- **Null teaches.** The tier's admissions are indistinguishable from random picks of eligible streams out of sample: keep the tier as a list of candidates, size them at the eligible-set average, and rely on the forward reads (2027-06/07).

### 2. MEC-V11-SMILE (MACRODEC primary): does V11 carry the trend smile?

- **Claim.** Calendar-month net log returns of V11's official stream (futtail/v11_official) and of ES (the V11 panel's roll-cleaned ES), each divided by its ex-ante EWM sigma at the month's start. Regression v_m = a + b e_m + c e_m^2 + u. **H1: c > 0 above the widest calibrated line pooled 2005-26H1, and c > 0 in two of three of (2005-09, P1 2010-18, P2+P3 2019-26H1).** Contradicts iff c < the lower line pooled (V11 is concave in equity's month: it loses in equity crashes). HO reported (6 months: descriptive).
- **Why.** Book v1c's futures sleeve is there partly for diversification: the trend smile (Fung-Hsieh) says trend pays in both tails of the equity month, most in crashes. After 2010 published trend weakened and FUTHZ found TS reversal in 2023-26. Whether V11, as replicated on proxies, still carries the smile decides whether the sleeve's risk budget can lean on crisis alpha or must be judged on its stand-alone Sharpe.
- **Comparator.** The linear-only fit (c = 0) and planted linear worlds.
- **Arms.** Piecewise-linear (up and down months separately), isotonic and quantile fits (q10 / q90) (VAR 3; assumption checks: residual heteroskedasticity by |e| decile, influence of the five largest months, Student-t residual QQ); the smile against BTC's month (crypto crisis alpha for the v1c crypto sleeve, 2015-26 on bn / yfinance BTC) and against the cluster-compressed macro risk factor (VAR 4); per class (the LOO-class books in v11u/streams); quarterly horizon.
- **Seen.** V11's Sharpe, vol and drawdown (V11HRP / V11VT / V11CAP); FUTTAIL's v1c bad-week work (listed by D-SMILE-P before registration). No curvature printed.
- **PS-1(d).** Month-block bootstrap centred on c = 0; shifted-pairing worlds (>= 24 months); planted linear world with V11's real residuals; the widest line.
- **Prior.** Analyst 0.40 -> 0.267, capped **0.26**.
- **Realistic power.** About 258 months; the smile in the literature is about a standard error of 0.02-0.03 per unit on 30 years; on 21 years of a weaker trend with a third shrink, about 0.55 pooled; the 2-of-3 clause and the haircut give **0.30**.
- **Cost break-even.** None (measurement).
- **Decision changed.** The futures sleeve's risk budget inside Book v1c (user): a diversifier with crisis convexity vs a stand-alone sleeve judged on Sharpe; the desk's regime note on what V11 does in equity drawdowns.
- **Null teaches.** V11's month is linear in equity's month within noise: crisis alpha cannot be assumed for the budget; the sleeve stands or falls on its own Sharpe.

### 3. MEC-CONVX-COST (CONVX primary): is trend's convexity cheaper than the option market's?

- **Claim.** Weeks W from Friday 08:00 UTC to the next Friday 08:00 UTC (Deribit's weekly expiry), E1-E3 (2021-26H1). For BTC: (a) the trend leg = BETATR's BTC spec A leg (daily P&L from betatr/series.npz, summed over W, per unit of initial risk); (b) the straddle = long the 7-day ATM call and put at the strike nearest the index at Friday 08:00, premium at last_mark, held to expiry, payoff |S_T - K|, per unit of premium. Both are regressed on x_W^2, where x_W is BTC's weekly log move divided by its ex-ante weekly sigma (the house sigma known at Friday 08:00): P = a + b x^2 (+ d x for the trend leg). The break-even move is BE = sqrt(-a / b) in weekly sigma units. **Statistic: Delta = BE_straddle - BE_trend. H1: Delta > 0 above the widest calibrated line pooled E1-E3 and in two of three eras** (trend needs a smaller move than options to pay: its convexity is cheaper). Contradicts iff Delta < the lower line (options are the cheaper convexity). HO (2026-07 .. 11) reported.
- **Why.** H-TR-13 / 14 showed spec A is long convexity and pays for it (intercept -1.05, t -6.5). Options sell the same convexity at a price that includes a variance risk premium. If trend buys convexity cheaper than the option market, a trend book plus a short straddle is a convexity-neutral book with positive carry (edge-first: BTC / ETH options and perps are the most liquid crypto instruments); if options are cheaper, long options can replace part of the trend leg (H-OPTX-4's question, answered on costs).
- **Comparator.** The two regressions on the same weeks.
- **Arms.** ETH (2024-11 onward; straddle from options_eth) (VAR 7); 14-day straddles; the trend leg's flat weeks excluded vs included (spec A is flat much of the time; included is primary because the trend book's cost of being ready is part of its convexity price); the break-even in R per week at the straddle's notional; a straddle marked at bid / ask from OPTMS-1's cost ratio (arm only; D-TCAL-3 pending).
- **Seen.** H-TR-13 / 14 (spec A on bn, 23 symbols, weekly). No option-side break-even.
- **PS-1(d).** Shifted-move worlds; 8-week block bootstrap of the paired fits; planted equal-cost worlds; the widest line.
- **Prior.** Analyst 0.35 (options carry a positive VRP on average, which makes their convexity dear; but spec A's stop-loss whipsaw is a steep price and BTC's jumps favour options) -> **0.233**.
- **Realistic power.** About 270 IS weeks with a weekly expiry; BE_straddle is precise (premium is known), BE_trend is noisy (the leg is flat often and its weekly P&L is lumpy); a Delta of 0.3 sigma is found at about 0.5 pooled; the 2-of-3 clause and the haircut give **0.25**.
- **Cost break-even.** None (measurement). The pair (item 13) carries the costs.
- **Decision changed.** Whether a convexity-neutral trend-plus-short-straddle pair is worth a money test (OVL-CONVX-PAIR), and whether the desk's trend packet states the week's break-even move as context (desk).
- **Null teaches.** Trend and options price convexity alike within noise: no pair carry to harvest; options stay a cost and risk input.

### 4. MEC-FUT-XS121-CLS (XSFUT primary): the within-class cross-sectional 12-1 term, on years nobody printed

- **Claim.** V11SIG's weekly panel (vol-standardised next-week z, live markets), week x class fixed effects (within-class cross-section), regressor = the within-class rank of the 12-1 cumulative z (52 weeks skipping the last 4), scaled to [-0.5, 0.5]. **H1: the coefficient > 0 above the widest calibrated line in 2005-09 (8,674 market-weeks, unprinted), and > 0 above its line pooled 2010-26H1.** Contradicts iff below the lower line in 2005-09 and negative pooled IS. P1-P3 and HO reported.
- **Why.** FUTHZ and FUTPC both point to the cross-sectional half: after 2010 the TS term is flat and reversed in 2023-26 while the all-market XS 12-1 stayed positive in every period. The all-market term mixes classes (an equity index ranked against a bond future); the within-class rank is the form a tradable XS sleeve would use. 2005-09 is the one historical segment on disk not read by this pipeline's V11 leads.
- **Arms.** All-market ranks (FUTHZ's form, the seen neighbour); per class (VAR 5); sign and level regressors; the 52-week term without skip; 4-week target.
- **Seen.** FUTHZ's all-market XS terms (IS, P1-P3); FUTHZ's 2005-09 TS slopes. D-XSFUT-P confirms no 2005-09 XS number exists in futhz outputs' printed reports before registration.
- **PS-1(d).** FUTHZ's five families plus within-class rank permutation per week; the widest line.
- **Prior.** Analyst 0.30 (XS momentum in futures is documented (Asness-Moskowitz-Pedersen) and 2005-09 is pre-decay; the IS clause is a seen neighbour at the line's edge) -> **0.200**.
- **Realistic power.** 2005-09 is about P2's size; FUTHZ's P2 lines were about +-0.04 on the TS term, XS lines narrower with week FE; a within-class term of +0.02 shrunk is found at about 0.45 in 2005-09; joint with IS and the haircut: **0.30**.
- **Cost break-even.** None (measurement).
- **Decision changed.** Whether an XS sleeve (DIR-FUT-XSSLV) or an XS tilt in V11 (OVL-V11-XSTILT) is worth a registration and money (user; a new V11 version needs a new forward track).
- **Null teaches.** The XS half holds no within-class edge either: V11's 0.38 is diversification of tiny per-market edges (V11SIG's reading) and no half of the forecast deserves more weight.

### 5. MEC-V1C-MACROTAIL (MACRODEC): does the crypto sleeve's tie to V11 rise in macro-shock weeks?

- **Claim.** Weekly (W-FRI) vol-standardised returns of Book v1c's crypto and futures contributions (futtail/weeks_v1c contrib_CRYPTO, contrib_FUT; 2021-26H1). Macro shock weeks = weeks where the cluster-compressed risk factor F (first PC of the largest Ward cluster of weekly innovations in ES, NQ, Delta log VIX, Delta BAA10Y, Delta DFII10, Delta log DTWEXBGS, Delta T10YIE, Delta DGS2, Delta log WTI; fitted on IS only, effective_ts point in time) is in its top or bottom decile. **H1: corr(crypto, fut | shock) - corr(crypto, fut | other) > 0 above the widest line (planted Gaussian and planted Student-t constant-dependence worlds with the real marginal vols; week-block bootstrap), pooled IS.** Contradicts iff below the lower line.
- **Why.** Book v1c's risk budget assumes its two sleeves diversify. The budget is only as good as that assumption in the weeks that matter. A rise of co-movement in macro-shock weeks would mean the v1c drawdown budget is set on calm-week correlations.
- **Arms.** Exceedance correlations at the 20 % tails; the DCC-t conditional correlation regressed on |F|; raw innovations instead of the compressed factor (VIFs, condition numbers reported); v1c's daily book with 1-day shocks.
- **Prior.** Analyst 0.25 -> **0.167**. **Realistic power 0.15** (about 280 IS weeks, about 56 shock weeks; VIXTIE's lesson applied through vol-standardising and the planted-t family).
- **Cost break-even.** None. **Decision changed.** v1c's stress correlation input and drawdown budget (user). **Null teaches.** The two sleeves' tie does not change in macro-shock weeks within noise; v1c's average correlation is a fair budget input.

### 6. MEC-FUT-TSCROWD (TRCROWD primary): does speculator crowding on the trend's side lower futures trend continuation?

- **Claim.** V11's panel restricted to the 27 markets with a COT code (cotx panel; COTR-5's usable z156: the latest report released strictly before the week, stale > 16 weeks = missing). Crowded_{i,w} = 1 if |z156| >= 1.5 with the sign of the 26-week TS signal. Pooled regression of next-week z on sign(26-week z-sum) separately in crowded and uncrowded market-weeks (market FE). **Statistic D = b_crowded - b_uncrowded. H1: D < 0 below the widest lower line pooled 2007-26H1, and D < 0 in P3 (point estimate).** Contradicts iff D > the upper line pooled.
- **Why.** The 2023-26 reversal at 13-52 weeks (FUTHZ) is a regime watch item for V11's drawdown budget. One mechanism is reflexive: trends attract speculators until they are crowded, then continuation fails. H-COTR-1 / 3 measured crowding against tail risk, not against the mean continuation of the trend itself; D-COTCROWD-WIN showed crowding arrives about 68 days into a winning leg. If crowding predicts lower continuation, the P3 reversal may be a crowding story and the COTR-5s cap has a mean channel as well as a tail channel.
- **Arms.** Legs younger vs older than 60 days (VAR 9: the leg-age confound); |z156| >= 1.0 and 2.0; the 52-week signal; per class; non-commercial vs managed-money z where the report type allows.
- **Seen.** H-COTR-1 / 2 / 3 / 5s rows; D-COTCROWD-WIN counts; FUTHZ's P3 slopes (the P3 clause is a point estimate only, because P3's reversal was seen).
- **PS-1(d).** Crowding flags shifted by >= 52 weeks; random flags at each market's real on-rate; week- and market-block bootstraps; the widest line; Driscoll-Kraay t as a diagnostic.
- **Prior.** Analyst 0.30 -> **0.200**. **Realistic power 0.30** (crowded share about 16 % of held sessions: about 4,500 crowded market-weeks pooled; a slope gap of 0.03 found at about 0.6; haircut).
- **Cost break-even.** None. **Decision changed.** Whether the COTR-5s cap's justification includes a mean channel; the P3 watch item's reading (user). **Null teaches.** Crowding does not change trend continuation; the P3 reversal is not a crowding effect and the cap's case rests on its tail route.

### 7. TRT-FUT-TRENDPERSIST (ROBTIME primary): do per-market trend contributions persist?

- **Claim.** V11's per-market weekly sleeve returns (futtail/weekly_market_sleeve, 46 markets, 2005-26H1). Seven non-overlapping 3-year blocks (2005-07, ..., 2023-25; 2026H1 as a stub arm); per market and block, the annualised Sharpe of its contribution (markets live >= 100 weeks in both blocks). **Statistic: the mean over the six block transitions of the Spearman rank correlation between consecutive blocks' per-market Sharpes. H1: mean rho > 0 above the widest line (within-class label permutation; AR(0) planted worlds; week bootstrap within blocks).** Contradicts iff below the lower line (per-market performance mean-reverts: past winners are next block's losers).
- **Why.** The user's 'robustness over time as a filter' needs a persistence premise before it is applied to V11's markets. V11SIG found the per-market signal tiny and V11CAP found any 10-market cap raises Sharpe a little, so a filter built on trailing performance could be noise fitted to noise; this measures whether there is anything to filter on.
- **Arms.** Within-class ranks only (class effects removed); 2- and 5-year blocks; per class (VAR 8); gross vs net.
- **Prior.** Analyst 0.20 -> 0.133 (cross-regime trait cap 0.15 not binding). **Realistic power 0.20** (46 markets x 6 transitions; block Sharpes are noisy over 3 years; haircut).
- **Cost break-even.** None. **Decision changed.** Whether OVL-V11-PERSISTFILT is run and whether any market-level filter is ever admitted to V11 (user). **Null teaches.** Per-market trend performance does not persist across 3-year blocks: robustness-over-time filters at market level select noise; keep V11's full universe.

### 8. MEC-LSR-SPECA-SIDE (CTRPTY primary): does spec A do better when retail accounts lean the other way?

- **Claim.** EDGE20's frozen stream on bn restricted to the 23 majors with lake ls_ratio history (from 2021-08-08; per-coin start dates in section 2). At each entry, z = the Bybit account buy ratio's z-score over the trailing 90 days (known_ts rule: event_ts + 4h). 'Against' = retail leans opposite to the trade (z >= +1 at a short entry, z <= -1 at a long entry); 'with' = the mirror. Target: basket-hedged R at exit (SIDEH's leave-one-out basket; the beta-1 hedge). **Statistic: the side-stratified difference D = mean over sides of [mean hR(against) - mean hR(with)], equal weights per side. H1: D > 0 above the widest line pooled E1-E3 (E1 from 2021-08).** Contradicts iff below the lower line (retail is right against the trend). HO reported.
- **Why.** The regime / actor angle untested so far: who is on the other side of a trend entry. H-WS08-5 found the LS ratio weak as a BTC return predictor; a trend entry against retail positioning is a different, conditional question (retail supplies the liquidity the breakout consumes, and its stops feed continuation). Side-stratified and hedged per CHML's and MLFILT's bearing.
- **Arms.** Funding z at entry as a second counterparty measure (VAR 10); |z| >= 0.5 and 1.5; R72 at a fixed horizon (stop ignored) as the geometry check; BTC and ETH only.
- **Seen.** H-WS08-5, H-RELX-16, the LQ2 account-ratio map. No split of trend trades by retail side.
- **PS-1(d).** ls state shifted >= 90 days; label swaps within side x era; stop-geometry random-walk worlds; 30-day state-time blocks; the widest line.
- **Prior.** Analyst 0.20 -> **0.133**. **Realistic power 0.20** (about 900 classified IS trades on the majors; hedged R sd about 1.5; a shrunk 0.1 R gap found at about 0.35; haircut).
- **Cost break-even.** None (measurement; an entry filter would be its own overlay). **Decision changed.** A counterparty line on the trend packet's card (desk; a presentation choice, new track record only if it enters the verdict). **Null teaches.** Retail positioning at entry carries no information for trend trades; the LS ratio stays a descriptive regime reading.

### 9. MEC-OIQUAD-CORE (CTRPTY): does the core trend better on new money than on covering?

- **Claim.** Market-wide state at each 4h close: the sign of the 24-hour log change of summed OI (USD notional, lake OI 4h over the 17 majors with history from 2021-09, later listings added after 90 days) crossed with the sign of the basket's 24-hour return: build-long (OI up, price up), build-short (OI up, price down), cover (OI down, price up), liquidate (OI down, price down). For each open BETATR core position (BTC, ETH, basket legs), the state is 'new money with us' if the build quadrant matches its side and 'unwinding with us' if the cover / liquidate quadrant matches. Target: side-aligned core R over the next 72 h (R72, floored at the stop). **H1: mean R72(new money) - mean R72(unwinding) > 0 above the widest line in E2 and E3 (both), E1 an arm.** Contradicts iff below the lower line in both.
- **Prior.** Analyst 0.15 (OIEXH's 'OI exhausting' card point carried no information at trade level: seen neighbour) -> **0.100**. **Realistic power 0.15** (market-wide state, concurrent positions: dependence-heavy, haircut).
- **Decision changed.** The desk's 'what players are doing' line (the memory rule: always state the regime and the players) gets a tested reading or stays descriptive (desk). **Null teaches.** Whether a trend runs on new positions or on covering does not change its next 72 h; the quadrant is colour, not information.

### 10. OVL-BOOKX-ROBFILT (BKTIER): a robustness-over-time stream filter at book level

- **Claim.** From bookx/streams.parquet, each month m (2012-01 .. 2026-06) include stream s iff its trailing-36-month Sharpe > 0 **and** its Sharpe was positive in at least 2 of the 3 trailing 12-month sub-blocks; equal ex-ante risk. **H1: SR(filtered book) - SR(all-eligible book) > 0 above the widest line (random inclusion at the filter's monthly count; centred block bootstrap), pooled 2012-26H1.** Contradicts iff below the lower line. HO reported.
- **Prior.** Analyst 0.20 -> 0.067, capped **0.030**. **Realistic power 0.20.** **Cost break-even.** Monthly inclusion changes cost a stream's entry / exit at its own recorded cost (premise states the switching rate). **Decision changed.** A stability rule for book admissions (user). **Null teaches.** Trailing stability does not pick better streams; keep static admissions and forward reads.

### 11. DIR-FUT-XSSLV (XSFUT): a within-class 12-1 XS sleeve on the 46 futures

- **Claim.** Weekly rebalanced, within each class long the top third and short the bottom third by the 12-1 z rank, equal risk per leg, classes at equal risk, vol-targeted, V11's cost model. **H1: net Sharpe > 0 above the wider of the centred week-block bootstrap and the rank-permutation worlds, pooled 2005-26H1, no period below q05.** Correlation with V11 and a 50 / 50 blend reported (VAR 6; not a verdict).
- **Prior.** Analyst 0.20 -> 0.067, capped **0.030**. **Realistic power 0.25.** **Cost break-even.** Weekly turnover on 46 markets: about 2-4 % of NAV a year at V11's costs (premise states it); monthly rebalancing arm. **Decision changed.** An XS sleeve beside V11 (user). **Null teaches.** The XS term is not tradable net as a sleeve.

### 12. PH-V11-DEADZ-0509 (DEADZ primary): V11SIG's dead zone, re-asked on 2005-09

- **Claim.** V11SIG's panel, 2005-09 only (2,389 market-weeks with 0 < |S| < 5). Target: the forecast-signed next-week z demeaned by each market's trailing mean target (point in time; V11SIG's drift arm as the primary). **H1: the mean signed demeaned z in [0, 5) < 0 below the widest lower line (V11SIG's five families including common-shift worlds, recomputed on 2005-09).** Contradicts iff above the upper line. The class split (Metals / Equity concave, Ags convex) is an arm (VAR 11).
- **Prior.** Analyst 0.20 (seen IS; HO had the opposite sign; drift explained most of V11SIG's shape) -> 0.067, capped **0.030** (post hoc). **Realistic power 0.30** (2,389 market-weeks vs V11SIG's per-bin noise). **Cost break-even.** None here; the overlay carries it. **Decision changed.** Whether OVL-V11-DEADZ-F's forward read is worth keeping (user). **Null teaches.** The dead zone was IS noise or drift.

### 13. OVL-CONVX-PAIR (CONVX): a convexity-neutral trend-plus-short-straddle pair

- **Claim.** The BETATR BTC / ETH core plus a short weekly BTC ATM straddle sized each Friday so that the pair's x^2 exposure (trailing 52-week fits of item 3's regressions, walk-forward) is zero; the pair scaled to the core's IS realised vol (one scalar from E1). Costs: Deribit marks with the D-TCAL-3 half-spread design (the study waits for it). **H1: SR(pair) - SR(core) > 0 above the widest line (random-sign option overlays; centred week bootstrap), pooled E1-E3.** Contradicts iff below the lower line.
- **Prior.** Analyst 0.20 -> 0.067, capped **0.030**. **Realistic power 0.15.** **Cost break-even.** The straddle's round trip at D-TCAL-3's half-spread must stay below the pair's carry (premise states it). **Decision changed.** A convexity-neutral pair as a book candidate (user). **Null teaches.** Pairing trend with short options adds nothing beyond the VRP sleeve alone (H-OPTMS-2) and the core alone.

### 14. OVL-V11-XSTILT (XSFUT): V11 with the XS share raised to 0.75

- **Claim.** V11's frozen engine with its forecast blend's XS component weight raised from 0.50 to 0.75 (pre-fixed, no fit; forecast rescaled to V11's forecast scalar), tau unchanged. **H1: SR(tilt) - SR(V11) > 0 above the widest line (random-reweight worlds matched in turnover; centred week bootstrap; V11CAP's random-cap family), pooled 2010-26H1.** **Prior.** Analyst 0.15 -> **0.030**. **Realistic power 0.10** (streams will correlate above 0.95). **Decision changed.** A V11 version with more XS weight (user; new forward track). **Null teaches.** V11's blend stands; FUTHZ's bearing does not translate into a better book.

### 15. OVL-V11-PERSISTFILT (ROBTIME): V11 trading only persistently good markets

- **Claim.** Each January (2011 .. 2026) V11 drops markets whose trailing-6-year per-market contribution Sharpe <= 0 (at least 30 markets kept; dropped markets' risk spread over the rest by the engine's IDM), vs V11. **H1: SR(filtered) - SR(V11) > 0 above the widest line including random exclusions at the same count (V11CAP's lesson), pooled 2011-26H1.** **Prior.** Analyst 0.15 -> **0.030**. **Realistic power 0.10.** **Start** after TRT-FUT-TRENDPERSIST (if it contradicts, skip). **Decision changed.** A market filter in V11 (user). **Null teaches.** No market-level robustness filter.

### 16. OVL-V11-DEADZ-F (DEADZ): forward, V11 with the dead zone flattened

- **Claim.** On calendar 2027 (trendsr.forward cache), V11 with |SIGNAL| < 5 set to 0 (buffer and tau unchanged) vs V11. **H1: weekly net SR difference > 0 above lines recomputed on the window (random-flatten worlds matched in flattened share; the window's week bootstrap), read on or after 2028-01-15.** Turnover reduction reported. 2005-09 historical arm (with item 12). **Prior.** Analyst 0.15 -> **0.030**. **Realistic power 0.10** (one year). **Start** register before 2027-02-01. **Decision changed.** A dead zone in V11 (user; new version). **Null teaches.** No dead zone.

### 17. FWD-COTR5S-F (TRCROWD): forward paper read of the H-COTR-5s crowding cap

- **Claim.** H-COTR-5s's cap exactly as registered (V11 target halved where |z156| >= 1.5 on the position's side; release-lag rule), run on calendar 2027 from the trendsr.forward cache and the 2027 CFTC reports. **H1 (its tail route): weekly CVaR5(capped) - CVaR5(V11) < 0 below lines recomputed on the window (random-flag caps at the same on-rate; the window's week bootstrap), read on or after 2028-01-15;** the Sharpe difference reported. **Why.** DESC25: tier 3a in both segments, no read of its own (D-COTR-R asked for a paper shadow that was never registered). **Prior.** Analyst 0.25 -> 0.083, capped **0.030**. **Realistic power 0.15.** **Feasibility (F 0.4).** LATERBK found H-COTR-5s not registrable as built: its engine is bound to the frozen panel and its run needs about 1.5 GB, above the 800 MB light cap. This id is registrable only if D-COTR5S-FEED finds (a) a slimmer path that runs the cap on the trendsr.forward cache under 1.5 GB (the cap is a scale hook on V11's targets, so the V11 engine that V11CAP ran at `--mb 1000` should carry it), and (b) a 2027 CFTC path (LATERBK: LBK-COTX-ENERGY-L is data-failed unless the user refreshes CFTC; gap 4). If either fails, it moves to section 10. **Decision changed.** Whether the cap enters V11 (user; new version). **Null teaches.** The cap's tail gain does not recur out of sample.

### 18. PH-VRP-TREND-F (CTRPTY): forward, VRPTR's DVOL - RV30 lead

- **Claim.** On calendar 2027, state = DVOL - trailing 30-day realised vol of BTC (lake DVOL under DCHK19b's W view; lake 1h bars), trailing-year terciles; target = BTC-hedged R168 of open spec A positions on universe L produced from lake Bybit bars with EDGE20's frozen walk. **H1: mean hR168(top tercile) - mean hR168(bottom tercile) > 0 above lines built for a slow state (state-time blocks of 30 days; state shifted >= 90 days; stop-geometry worlds) recomputed on 2027, read on or after 2028-01-15.** ETH DVOL arm (VAR 12). **Prior.** Analyst 0.10 (one era of four, t -5.2 on a slow state) -> **0.030** (post hoc). **Realistic power 0.10.** **Decision changed.** None unless it passes (a context line, desk). **Null teaches.** E2's gap was one era's accident.

## 7. Exact checks (no prior; descriptive)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-BKTIER-P** | BKTIER | Does the 3a rule replay, and how many streams are eligible / selected per origin? | RB-1: BOOKX's 3a screen and the 65-stream frozen book from bookx/streams.parquet at 2026-12-22; eligible and selected counts per origin and family (counts only); random-selection family sizes; planted-world centres | bookx | BKTIER premise (power) |
| 2 | **D-BKTIER-DESIGN** | BKTIER | How much of each stream family's history precedes its design? | per family prefix: first registration commit of its design (git log -S on the registry), stream start, share of each origin's IS and forward window that lies before the design date (dates and counts only) | registry history, bookx streams | which families AUD-BOOKTIER-WF reads apart (design-time hindsight caveat) |
| 3 | **D-SMILE-P** | MACRODEC | Does the monthly V11 / ES pair build point in time, and what did FUTTAIL print? | RB-1: V11 official (0.379 IS 2010-26H1); month counts per period; ES source check; the list of FUTTAIL / V1CH numbers printed on bad weeks (names only) | futtail, V11 panel | MACRODEC premise (seen list) |
| 4 | **D-BOOK-MACROEXPO** | MACRODEC | What macro exposures do v1c's sleeves carry over time? | rolling 52-week loadings of contrib_CRYPTO / contrib_FUT on the cluster-compressed macro factors; the Ward dendrogram of the innovations (IS only); VIFs (descriptive; no verdict) | weeks_v1c, FRED macro | the factor set for MEC-V1C-MACROTAIL |
| 5 | **D-XSFUT-P** | XSFUT | Does the within-class rank build, and was any 2005-09 XS term printed? | class sizes per week, rank ties, XSN vs the rebuilt 12-1 (code check on IS vs FUTHZ's +0.017); a grep of futhz / futpc / v11sig reports for 2005-09 XS numbers | V11SIG panel, reports | XSFUT premise |
| 6 | **D-CONVX-P** | CONVX | How many weeks have a usable 7-day ATM straddle, and how often is the trend leg flat? | per era: Fridays with an expiry 6-8 days out and a strike within 1 % of the index at 08:00 (counts), mark staleness; trend legs' in-position share per week | options month files, betatr | CONVX premise (power) |
| 7 | **D-PERSIST-P** | ROBTIME | How many markets qualify per block? | live weeks per market per block; markets kept per transition; the LOO-class streams' spans | weekly sleeve, v11u | ROBTIME premise |
| 8 | **D-TRCROWD-P** | TRCROWD | How often is the trend crowded, by period and class? | crowded market-weeks per period / class (counts); stale-report shares; the z's release-lag check against COTR-5 | cotx panel, V11 panel | TRCROWD premise |
| 9 | **D-P3REV-DECOMP** | TRCROWD | Which markets and classes carry FUTHZ's 2023-26 reversal? | per class and market, the contribution to P3's b26 (post hoc, already seen in aggregate; descriptive); crowded vs uncrowded shares within P3 | V11 panel, cotx | the watch item's wording (user) |
| 10 | **D-COTR5S-FEED** | TRCROWD | Is there a path for 2027 CFTC reports? | cotx raw / fetch_log, the H-COTX-F2a-d producer, the trendsr.forward cache's COT column if any | cotx | FWD-COTR5S-F feasibility; gap 4 |
| 11 | **D-ACTORS-P** | CTRPTY | How many spec A entries have a usable ls z, and do the OI quadrants build? | per era: entries on the 23 majors with a 90-day ls history (counts by side and z class); OI coverage per 4h close; quadrant frequencies; RB-1: EDGE20's trade counts; the 2027 Bybit-bar producer for PH-VRP-TREND-F | EDGE20, lake ls / OI / DVOL | CTRPTY premise |
| 12 | **D-DEADZ-P** | DEADZ | Bin counts, flattened share and turnover in 2005-09, and was any 2005-09 bin printed? | pilot counts restated (2,389 / 2,376 / ...); share of position-time with |S| < 5; turnover attributable to |S| < 5 (positions only); report grep | V11SIG panel, V11 engine | DEADZ premise |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, 2-3 at a time)

**No heavy job in the BiG360 nightly window (about 21:00 .. 01:30 UTC).** V11-engine programmes with null worlds use `--mb 1000` and run 02:00-20:00 UTC; all others fit `--mb 600-800`. Keep at least 1.2 GB free; at most two of these beside any other agent.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 0 | **Register the three forward ids** (OVL-V11-DEADZ-F, FWD-COTR5S-F, PH-VRP-TREND-F) after their D-checks (D-DEADZ-P, D-COTR5S-FEED, D-ACTORS-P) | **before 2027-02-01** | light, `--mb 600`, minutes each (FWD-COTR5S-F's read code must fit `--mb 1000`-1500, D-COTR5S-FEED) | no 2027 outcome of any target may be looked at before registration; VOLTF's stream is already read by LBK-VOLTF-EW4H-L |
| 1 | **BKTIER**: D-BKTIER-P, D-BKTIER-DESIGN; register AUD-BOOKTIER-WF and OVL-BOOKX-ROBFILT; run | any free slot | light, `--mb 800`; about 1 h (random selections per origin are cheap: streams are precomputed) | IP-1 later read on the 2027-01-01 origin (forward window 2027) if HO power < 0.5 |
| 2 | **MACRODEC**: D-SMILE-P, D-BOOK-MACROEXPO; register two ids; run | beside item 1 | light, `--mb 600`; under 1 h | monthly and weekly series only |
| 3 | **XSFUT**: D-XSFUT-P; register three ids; run | when a slot frees, 02:00-20:00 UTC | light, `--mb 1000`; about 1 h (the tilt re-runs the engine per null world) | |
| 4 | **CONVX**: D-CONVX-P; register MEC-CONVX-COST; run | any free slot | light, `--mb 1000`; read option months one at a time (each file about 60k rows) | OVL-CONVX-PAIR only after D-TCAL-3 (~01-25) |
| 5 | **ROBTIME**: D-PERSIST-P; register two ids; run the trait, the filter only if the trait does not contradict | any free slot | light, `--mb 600`; under 30 min (the filter re-runs the engine yearly: `--mb 1000`) | |
| 6 | **TRCROWD**: D-TRCROWD-P, D-P3REV-DECOMP; register MEC-FUT-TSCROWD; run | any free slot | light, `--mb 800`; under 1 h | the forward id in step 0 |
| 7 | **CTRPTY**: D-ACTORS-P; register two ids; run | any free slot | light, `--mb 800`; about 1 h (OIEXH's panel code, SIDEH's basket) | the forward id in step 0 |
| 8 | **DEADZ**: D-DEADZ-P; register PH-V11-DEADZ-0509; run | any free slot | light, `--mb 800`; under 30 min | the forward id in step 0 |

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Disk** (carried, queue 000 / 12g) and the off-disk copy of the irreplaceable option history (carried) | - | every 2027 read; CONVX's data cannot be re-downloaded | **high** |
| 2 | **Long daily history for the Bybit stock-perp underlyings** (carried; DESC25 sized it: about 1.3 M daily rows, roughly 0.1 GB; 239 of 316 names need their source start) | about 0.1 GB | stock trend / cross-section tests (BiG360 expansion) | medium |
| 3 | **Historical market-wide liquidation prints before 2026-11-08** (new; lake liquidations and liqpit both start 2026-11-08; the source is the user's choice) | unknown until a source is chosen | liquidation-state tests of trend and the desk's 'players' line on history | low-medium |
| 4 | **CFTC 2027 weekly reports** (new; LATERBK found no passive path: LBK-COTX-ENERGY-L is data-failed unless the user refreshes CFTC + yfinance; KB) | KB | FWD-COTR5S-F, H-COTX-F2a-d, H-COTR-1L | medium (first needed for a 2027 read; the path should exist before 2027-03) |
| 5 | **BTC / ETH option fits and marks for 2027** (carried; the month files end 2026-11, the day file 2026-12-17) | about 5 MB a month | CONVX's later read; VRPTR / WKDGAP / HOLOPT later reads | medium |
| 6 | **bn1h refresh** (carried) | about 0.2 GB | CTRPTY's and BETATR's HO extension; 22 registered reads | medium |
| 7 | **VIX3M / VIX9D** (carried from IDEATION-25, to verify) | KB | a TradFi option-implied state for MACRODEC arms | low |
| 8 | **flow_3s keep / archive** (carried; 14 reads on 02-03) | archive | the 02-03 reads | **high** (DCHK22) |

## 10. Below the cut (kept for later rounds)

- IP-1 later reads if the premises confirm thin holdouts: **AUD-BOOKTIER-WF-L** (the 2027-01-01 origin, read after 2028-01-01), MEC-V11-SMILE-L (2027 months, trendsr.forward cache), MEC-CONVX-COST-L (needs gap 5), MEC-LSR-SPECA-SIDE-L (needs gap 6 or a Bybit-bar stream).
- The DESC25 rows LATERBK could not register (BOOKX's 15 other non-producible streams, XVB, H-IN1-02 X4, H-OPTMS-2): they need producers or ended sources; AUD-BOOKTIER-WF's answer says how much weight they deserve meanwhile. LBK-COTX-ENERGY-L and LBK-CARRYX1-L need the user's CFTC and altwk refreshes.
- A V11 version with more XS weight or a dead zone: only after XSFUT / DEADZ, with a new forward track.
- Liquidation-state trend timing and a liquidation-aware players line: after gap 3.
- Stock trend and stock cross-section: after gap 2.
- Regime-switching on the book (HMM on v1c's weekly returns with macro covariates): after MACRODEC (a many-model-families study if the smile or the macro tail holds).

## 11. Caveats

- **Survival here licenses a tier rule, a risk-budget premise, a pairing design, a filter's registration or a context line, not edges.** The overlays, the direction ids and the post hoc ids are priced as what they are (0.03).
- **BKTIER audits a selection step on streams designed with hindsight.** Design-time look-ahead inflates persistence for every stream alike; the random-selection family removes the common part, but a design bias that favours exactly the streams the tier selects would survive. The premise reports per-family results so that families designed late (OPTX, WS16, VOLTF) can be read apart from early ones (COTX, XTA, TRENDSR).
- **Five programmes read V11's panel or streams** (MACRODEC's smile, XSFUT, ROBTIME, TRCROWD, DEADZ): their ids are not independent; Holm runs within each programme and the family count carries them all. V11 is one replicated manager's rule on yfinance continuous contracts and cash-index proxies (TRENDSR's caveats apply).
- **2005-09 is llm_in_sample.** The dead-zone and XS claims move their decisive clause there because this pipeline never printed those numbers, not because the period is clean of the model's knowledge; published futures-trend results for 2005-09 are well known, which is why the XS prior stays at 0.20.
- **CONVX reads irreplaceable data** (Deribit history kept only about 25 months at the source): read-only, one month file at a time, no rewrite.
- **Actor data start in 2020-21** and liquidations in 2026-11: CTRPTY runs on three eras at most, and the OI quadrant is market-wide (one state for all positions), so its power is low by design.
- **Carry, options calendar, option-state timing, COT direction, V11 risk budgeting and card points are mined on disk**; this round says so and routes their variants to EXH, DUP or DATA.
- **Pilot notes (disclosed).** Every data read ran under the governor (four scripts, rc 0; one returned a dtype error on the lake timestamps and was rerun as pilot 3). The V11SIG panel file was loaded whole, so its target arrays were in memory, but only the forecast array S and the date index were summarised; no target statistic was computed or printed. The BETATR and Book v1c files were opened for schemas and spans only. DESC25's report landed on origin during this round and was read and folded in (sections 0, 4, 6, 7).

## 12. Raw idea index (74)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | walk-forward audit of the 3a tier's selection rule | KEEP | AUD-BOOKTIER-WF |
| R02 | V11's trend smile on equity months | KEEP | MEC-V11-SMILE |
| R03 | trend's vs options' break-even move | KEEP | MEC-CONVX-COST |
| R04 | within-class XS 12-1 on 2005-09 | KEEP | MEC-FUT-XS121-CLS |
| R05 | v1c sleeves' tie in macro-shock weeks | KEEP | MEC-V1C-MACROTAIL |
| R06 | crowding and trend continuation | KEEP | MEC-FUT-TSCROWD |
| R07 | per-market trend persistence across 3-year blocks | KEEP | TRT-FUT-TRENDPERSIST |
| R08 | retail account side at spec A entries | KEEP | MEC-LSR-SPECA-SIDE |
| R09 | market-wide OI-price quadrant under the core | KEEP | MEC-OIQUAD-CORE |
| R10 | book-level stability filter | KEEP | OVL-BOOKX-ROBFILT |
| R11 | within-class XS sleeve | KEEP | DIR-FUT-XSSLV |
| R12 | dead zone on 2005-09 | KEEP | PH-V11-DEADZ-0509 |
| R13 | convexity-neutral trend + short straddle | KEEP | OVL-CONVX-PAIR |
| R14 | V11 XS share 0.75 | KEEP | OVL-V11-XSTILT |
| R15 | V11 persistence filter | KEEP | OVL-V11-PERSISTFILT |
| R16 | dead zone forward | KEEP | OVL-V11-DEADZ-F |
| R17 | COTR-5s cap forward paper read | KEEP | FWD-COTR5S-F |
| R18 | VOLTF stream forward read | DUP | LBK-VOLTF-EW4H-L (LATERBK, registered during this round) |
| R19 | DVOL - RV30 lead forward | KEEP | PH-VRP-TREND-F |
| R20-R31 | BKTIER premise; stream-family design dates; smile premise; v1c macro exposures; XSFUT premise; straddle census; persistence premise; crowding census; P3 reversal decomposition; CFTC feed check; actor-data premise; dead-zone premise | D | D-BKTIER-P, D-BKTIER-DESIGN, D-SMILE-P, D-BOOK-MACROEXPO, D-XSFUT-P, D-CONVX-P, D-PERSIST-P, D-TRCROWD-P, D-P3REV-DECOMP, D-COTR5S-FEED, D-ACTORS-P, D-DEADZ-P |
| R32 | XVB streams as their own origin set | VAR | AUD-BOOKTIER-WF |
| R33 | top-k by IS Sharpe vs the p rule | VAR | AUD-BOOKTIER-WF |
| R34 | piecewise / isotonic / quantile smile | VAR | MEC-V11-SMILE |
| R35 | smile on BTC's month and on the macro factor | VAR | MEC-V11-SMILE |
| R36 | per-class XS, sign / rank / level | VAR | MEC-FUT-XS121-CLS |
| R37 | V11 + XS sleeve blend | VAR | DIR-FUT-XSSLV |
| R38 | ETH and 14-day straddles | VAR | MEC-CONVX-COST |
| R39 | per-class persistence, LOO-class books | VAR | TRT-FUT-TRENDPERSIST |
| R40 | crowding by leg age | VAR | MEC-FUT-TSCROWD |
| R41 | funding z at entry | VAR | MEC-LSR-SPECA-SIDE |
| R42 | class split on 2005-09 | VAR | PH-V11-DEADZ-0509 |
| R43 | ETH DVOL - RV30 | VAR | PH-VRP-TREND-F |
| R44 | BOOKX frozen-book forward read | DUP | H-BOOKX-F1 / F2 |
| R45 | spec A straddle profile / intercept | DUP | H-TR-13 / 14 |
| R46 | convex trend with long options | DUP | H-OPTX-4 |
| R47 | trend-conditional vol book | DUP | H-OPTX-5 |
| R48 | crowding vs adverse semivariance / move probability / skew | DUP | H-COTR-1 / 3 / 2 |
| R49 | COTR-5 cap inside v1c (IS) | DUP | H-COTR-5 |
| R50 | LS ratio as a BTC return predictor | DUP | H-WS08-5 |
| R51 | LS z in relative-value rules | DUP | H-RELX-16 |
| R52 | V11 HRP / weekly IDM / equity cap | DUP | V11HRP, V11VT, V11CAP |
| R53 | TS horizons, speed tilt | DUP | FUTHZ |
| R54 | PC trend | DUP | FUTPC |
| R55 | V11 response curve, ML scalar | DUP | V11SIG |
| R56 | option-state trend gate | DUP | VRPTR |
| R57 | alt core vs alt book | DUP | BETATR (later read 09-14) |
| R58 | per-coin crypto trend traits | DUP | TFTRAIT / CRYTRAIT |
| R59 | a seventh card point | EXH | six card-point nulls |
| R60 | option term slope as a trend gate | EXH | fourth try of a thrice-null idea |
| R61 | cluster caps on other V11 classes | EXH | V11HRP / V11CAP: no cluster change beats noise |
| R62 | COT direction rules on cotx tickers | EXH | TFFDIV, COTX |
| R63 | weekend / holiday option pricing cells | EXH | WKIEV, WKDGAP, HOLOPT, EUHOL |
| R64 | futures carry on the 46 | EXH | FUTCARRY |
| R65 | re-tune the tier's p threshold on the audit | LOW | tuning on the audit's own origins |
| R66 | per-market COT crowding maps | LOW | no decision |
| R67 | daily-rebalanced convexity pair | COST | Deribit half-spreads |
| R68 | liquidation imbalance on 2026-11 .. 12 | POW | eight weeks |
| R69 | XS on the cotx long arm 1988-2009 | POW | median 2 live tickers |
| R70 | ls_ratio on non-majors | POW | no history before 2026 |
| R71 | liquidation-state trend timing on history | DATA | gap 3 |
| R72 | COTR-5s forward without a CFTC path | DATA | gap 4 (D-COTR5S-FEED) |
| R73 | stock trend / cross-section | DATA | gap 2 |
| R74 | rates-vol (MOVE) state for the P3 reversal | DATA | not on FRED; DGS2 realised vol used instead (arm of D-P3REV-DECOMP) |
