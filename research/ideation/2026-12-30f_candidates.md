# IDEATION-17 2026-12-30f: scheduled US releases and TradFi stop risk, FOMC afternoons across assets, stock perps against their underlyings, crypto and equities in stress, the decision record's compliance (forward), feeds never audited, and two re-tests that gained real data (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the third round priced under charter v4. Section 7 lists 15 exact checks (D-ids) that need no prior.

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - research/reports/meta4_2026-12-30.md in full, and the charter v4 paragraph of research/PIPELINE.md at origin cdbfe41;
  - research/PIPELINE.md at origin cdbfe41: queue 000-13 and the full 'Done recently' list through DESKXR;
  - IDEATION-16 (research/ideation/2026-12-30e_candidates.md and _top20.csv, 4a78624), whose format and columns this file follows;
  - the reports of 2026-12-29 and 2026-12-30. In full: deskxr, costopx, fundven, tflong, xregcry, meta4. Through their decision sections and PIPELINE's done list: killfut, fundtot, wkcarry, tfsessx, liqall_booknet, d2gate, funddecay and the rest of the 12-29 / 12-30 list; META3's exhausted-list section;
  - research/hypotheses.yaml at origin cdbfe41 (2,803 ids), the files of research/hypotheses_pending and research/ledger/forward_reads.yaml at the same commit. Every id and programme name proposed below was checked against the registry, the pending blocks, PIPELINE and rounds 1-16: none collides.
- **Data and code hashes** (sha256[:16]): ES_F_1h 807b3dfea2d9be76, NQ_F_1h 0d36740d8a479e1b, QQQ_1h 8a7459a6bc672e13, IVV_1h 7e912ac80be03fe4; cotx/raw IVV 78ce5873f0865cb8, QQQ 1283d21a4a8a2cf8, TLT e6ec2ff331b348ec, BTC_F e0276e143b7920ed, BTC-USD fd6eaaa5d6e285b5; news/events/events.parquet 6133404fe9cba040; config/sectors.yaml 668865ac3abbc929; o6fomc/days_BTC c43ebceb33d0e9ee; trendsr/inst_net_V0 146c7d68c931feee; IDX_VIX 5e0f145cf2cf3fbd, IDX_VIX3M 329b02105fe531b1, IDX_VIX9D 7f72f8e41fcd3dc7, IDX_VVIX 1c70c6c006585d4c, IDX_SKEW 59fa2c492373dbe0; eq/klines 1h QQQUSDT 378365d74b73a094, IWMUSDT 7a9323c2669aa59a, TLTUSDT 45244108167e35e4; option-history listings (file names and sizes) BTC fead469dd7982f35, ETH 18bfad983e3cce48. Comparator code pins: TFLONG (76bfa6a), D2GATE (5998bab), DESKAUD-2 (deskaud2, as registered), O6FOMC (o6fomc, as registered), MODELRISK / MARKSTOP wick code.
- **Light pilot.** Four scripts ran under the governor (`--mb 800 --slots light --threads 1 --name ideation17`), rc 0, each under three minutes. They returned schemas, row counts, date ranges, distinct option-hours per year, release mornings and FOMC days per era, BTC stress-day counts (a conditioner count only), labelled Binance units per era, lake symbol ranges, forward-read ledger census counts, decision-record counts (sessions, candidates, take / skip actions, reasons that cite an engine block, decision files without a model id), alt-series duplicate-key and future-dated-row counts, and file hashes. **No outcome of any candidate was computed:** no gap, variance, ratio, beta, R^2, share, agreement, carry, Delta or reversal rate, and no decision reason was parsed for numbers or states.
  - Pilot errors: pilot 1 failed on one block (the eq/klines time column is `t`; redone in pilot 2) and touched the 800 MB cap at its end (peak 785 MB, while concatenating the FRED alt-series; it completed). Pilot 2 read the ledger with the wrong top-level key (redone in pilot 3). Pilot 3 had two code errors (a polars expression passed to `int()`, a duplicate column) and was rerun as pilot 3b. The system Python was used outside the governor only to print the pilot JSON and to write the CSV (no data read).
- **Seen before writing (disclosed):** every verdict and number in the reports above, in particular: TFLONG (G 2.3 / 4.3 / 4.9 cash hours; the Monday factor none in 2000-12 and 1.8x since 2013; OSA-TFWIN-FACT contradicts; D-ETFOPEN-QA's adjusted-vs-raw finding); D2GATE (AUD-D2-TAIL 4.64 / 1.99; AUD-D2-TAIL-FOMC 13.9 / 8.0 on 4 holdout releases; AUD-D2-TAIL-0830 1.62 / 1.46; after NFP the window is quieter than baseline); O6FOMC (event-day implied variance 1.49x a normal day; no measurable premium); FUNDDECAY's TradFi arm (ln ratio -2.73, 48 % of payers received); H-AUD-SECT (0.054 IS / 0.028 HO); H-MEC-WICK (last-only crossings safe at +1 h 33 / 26 points more often); DESKXR, COSTOPX, FUNDVEN, XREGCRY and META4 in full. To learn the decision-file schema one file (S20261230-0801) was opened and its first reasons were read (they quote R values); no reason was parsed or scored. No release-morning gap, FOMC-afternoon variance, release-hour crypto variance, perp discovery slope, weekend beta, BTC-equity tail asymmetry, sector Delta on Binance, wick excess, carry difference, F&G R^2, DVOL agreement or citation share was computed for this file.
- Files: this report and `research/ideation/2026-12-30f_candidates_top20.csv` (IDEATION-16's columns; `judged_power` is the realistic power from the pilot counts, section 2).

## 0. Summary

- **Raw ideas screened: 86.** 20 are specified candidates (section 6). 15 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| D | exact check: a replay, a count, a QA audit or a forward consistency check (section 7) | 15 |
| VAR | folded into a kept candidate or a D-check as an arm | 13 |
| DUP | registered id, finished or running programme, or forward read | 13 |
| LOW | no decision would use the answer | 7 |
| EXH | on the exhausted list | 6 |
| POW | underpowered on the data on disk | 5 |
| DATA | needs a download first (section 9) | 5 |
| SEEN / CLOSED | its target is already seen, or re-test data did not grow | 2 |

- **Eight programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-16).

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | (v3 prior sum) |
|---|---|---|---|---|---|---|---|---|
| 1 | **RELGAP**: CPI / NFP release mornings in the ETF overnight gap (2020-2025), the 08:30 bar on index futures, the live D2 gate's crypto premise across three eras, and two 2027 reads | MEC-RELGAP-ETF | 0.260 | 5 (+1 D) | 1.34 | 0.74 | **1.02** | 0.62 |
| 2 | **FOMCX**: FOMC afternoons on ES / NQ (replicating the crypto D2 tail), FOMC days on 2017-2025 ETFs, and the option term structure's CPI bump (O6F on CPI) | REP-D2FOMC-ES | 0.467 | 3 | 1.16 | 0.50 | **0.96** | 0.50 |
| 3 | **CRYEQ**: crypto and US equities in BTC stress across 2018-2025, and stock perps' weekend beta to BTC | MEC-CRYEQ-STRESS | 0.260 | 2 (+1 D) | 0.52 | 0.26 | **0.64** | 0.20 |
| 4 | **TFALLOW**: does the perp's overnight trading discover the ETF gap; is a trailing G a good allowance estimator on 25 years; a 2027 read | MEC-TFPERP-DISC | 0.260 | 3 (+1 D) | 0.72 | 0.50 | **0.58** | 0.35 |
| 5 | **REDATA**: two re-tests whose data really grew: sector labels on five years of Binance, and last-price stop wicks on BTC 5m 2020-2026 | REP-SECT-BN | 0.260 | 2 (+2 D) | 0.52 | 0.31 | **0.52** | 0.20 |
| 6 | **AIREC**: the desk's decision record, forward only from 2027-01-01: numbers and named states traceable to the packet; accrual and pin counts | AUD-AI-CITE-F | 0.300 | 2 (+3 D) | 0.60 | 0.45 | **0.51** | 0.38 |
| 7 | **FEEDQA**: feeds never audited: the tape card's implied-vol word, Fear & Greed as price, the option history, alt-series point-in-time, cotx, COT as-of, forward-read producers | AUD-DVOL-LABEL | 0.300 | 2 (+5 D) | 0.56 | 0.48 | **0.41** | 0.32 |
| 8 | **FUTCARRY**: carry measured as a cost (CME BTC basis vs perp funding), the CME roll and the futures sleeve's effective number of bets | MEC-CMEPERP-CARRY | 0.260 | 1 (+2 D) | 0.26 | 0.10 | **0.19** | 0.10 |

- **What the screen found before any test:**
  1. **The biggest unmeasured TradFi stop risk is the scheduled US release.** TFLONG and TFSESSX pooled every morning and every hour. CPI and NFP land at 08:30 ET inside the ETF's closed session (70 release mornings in 2020-2022 and 59 in 2023-2025H1) and inside the index futures' and perps' trading day. FOMC lands at 14:00 ET. The crypto D2 evidence is strong only for FOMC (and failed Sidak on 4 holdout releases) and inconclusive for CPI / NFP. None of this has been measured on TradFi instruments, which the first live stock entry will trade.
  2. **The decision record accrues too slowly for its own reads.** Since 2026-11-07 there are 199 sessions (4-hourly), 2,486 candidates and 2,410 decisions, of which **8 are takes** (3 in November, 5 in December). 877 skip reasons cite an engine block (mostly the 3-position trend cap). At about one take a week, a 60-closed-trade read of H-AI1 is about a year away, so switching to packet v2 (queue 12f) costs almost no accrued sample. Also, **31 of 190 decision files carry no model id** (13-19 December mostly, plus five November sessions): principle 8's pin is missing there (D-AIREC-COUNT).
  3. **Release calendars on disk start in 2017 (FOMC) and 2020 (CPI, NFP).** The 25 years of ETF bars TFLONG used cannot be used for release questions without a calendar download (data gap 4, KB). RELGAP and FOMCX therefore use 2017/2020 onward, which costs power.
  4. **Every stock-perp candidate is one regime.** QQQUSDT and NVDAUSDT start 2026-05 in the lake; IWM, TLT and SPY perps 2026-11-05. The eq/klines 1h files for 317 TradFi perps stop at 2026-12-01 (no refresher). Stock-perp ids are clean-holdout splits, provisional until their 2027 reads.
  5. **The option history is complete and closed.** BTC hourly trade aggregates 2020-01 .. 2026-11 (83 files, 208.6 MB, 8,758-8,783 distinct hours per full year) and ETH 2024-11 .. 2026-12. Monetisation and implied-input directions are exhausted. What is left is an integrity check before the off-disk copy (D-OPTHIST-QA) and one replication on a new event class (REP-IEV-CPI, from O6F's daily surface rows, without touching the history).
  6. **The futures panel has no term structure on disk.** Only front continuous contracts exist (cotx 57 markets, inst_net_V0 40 instruments), so commodity or FX carry as risk is DATA. The one carry measurable on disk is the CME BTC basis against perp funding (MEC-CMEPERP-CARRY), and it matters only at server-package scale.
  7. **Several feeds have never been audited.** The lake's alt series carry 25,975 duplicate FRED keys (vintages, ANFCI alone 1.06 M rows), 628 FRED rows dated after today (GDPPOT 340, NROU 288: CBO projections), 1,182 duplicate Deribit keys, and F&G known one hour after its stamp. COT raw files carry a Tuesday report date. 19 forward reads are blocked and 47 have no feed (D-ALTSERIES-PIT, D-COT-ASOF, D-LATER-FEEDS).
  8. **Re-tests: counted first, most did not gain data.** The 12-29 / 12-30 inconclusives gained 0-10 days. by1h holds no unit before 2024-07, so XREGCRY's cross-regime trait cannot grow its n. Two re-tests gain real data: H-AUD-SECT moves from Bybit December to Binance 2021-2026 (30 / 44 / 69 labelled units), and the wick question gains BTC 5m bars back to 2020-04, never used for it.
- **Recommended first three** (section 8):
  1. **AIREC registrations before 20:30 UTC today** (forward from 2027-01-01 00:00 UTC; tiny; the premise runs PS-1(d) on synthetic reasons only).
  2. **RELGAP** (D-RELCAL premise; register its two 2027 reads before 2027-01-03 23:00 UTC; run). About 1.5 h, light.
  3. **FOMCX** (O6F rows reused; ES / NQ 1h). About 1.5 h. Then TFALLOW (register MEC-TFPERP-DISC-L before 2027-01-01 00:00 UTC if possible), CRYEQ, REDATA, FEEDQA, FUTCARRY after the window.
- **Expected yield, honestly.**
  - The 20 priors sum to **5.68** under v4 (2.67 under v3). Weighted by the pilot's realistic power, they sum to **3.34**.
  - The kinds are measurement kinds with large expected effects (release bars, FOMC afternoons, F&G as price, label agreement). **A strict survival on these is not an edge.** They license allowance sizes, gate scopes, cluster membership and read-out labels.
  - Read it as **4-6 strict supports now** (MEC-REL0830-ES, MEC-FNG-PRICE, AUD-DVOL-LABEL, MEC-TFPERP-DISC, REP-SECT-BN, REP-IEV-CPI have power 0.55-0.85), **1-3 among the cross-regime release / stress measurements** (power 0.3-0.5 each), two forward AI audits in February, and the rest in July 2027 / January 2028.
  - No candidate is a trading rule, an 'X beyond Y's history' forecast or an edge claim. No id is priced at 0.03.

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across regimes, audit 0.30, own structural 0.20 | Kinds kept: replication 2 (REP-D2FOMC-ES, REP-IEV-CPI), mechanical 13 (three later reads), audit 4 (two forward), own structural 1. **Counter-readings disclosed:**<br>- REP-D2FOMC-ES's parent AUD-D2-TAIL-FOMC supports both segments by META3's strict rule but fails Sidak on a 4-release holdout; a stricter reading would price it as mechanical (0.26). Kept at replication 0.467, flagged.<br>- REP-SECT-BN re-tests an inconclusive (not a survivor): mechanical 0.26, not replication.<br>- MEC-WICK-XR's metric (excess over a martingale) is new; H-MEC-WICK measured mark vs last. Mechanical, not replication.<br>- No trait is kept: META4's 2 / 13 cross-regime base rate and n of 8-36 units made every trait idea POW. |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | None kept. Screened out: CME gap fill (clock rule, E1), CPI straddle harvesting (option monetisation), F&G or stablecoin supply as return forecasts ('X beyond Y'), VIX term structure as a crypto vol conditioner |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even in allowance, gate or cap units |
| IP-1 uses the premise pilot's power | Every judged power here is a placeholder from section 2's counts that the premise restates. Later reads are registered where the holdout row has power below 0.5 (MEC-RELGAP-ETF-L, MEC-REL0830-ES-L, MEC-TFPERP-DISC-L); REP-D2FOMC-ES's 4-release holdout gets an optional one (VAR R45) |
| PS-1(d): null simulation of the registered metric with the real design | Per programme:<br>- **RELGAP / FOMCX**: release-day values drawn from the matched control days of the same month (real calendar, real fat tails, real intraday profile) recover RR or Q = 1 and pass at most 5 %; injected effects 1.5 / 2 / 3 are recovered;<br>- **CRYEQ**: a zero-correlation null with a common vol factor (co-exceedance from shared vol states, Forbes-Rigobon's trap) gives D = 0, which is why the asymmetry form was chosen; the weekend-beta null keeps the real weekend vol ratio;<br>- **TFALLOW**: a perp path that tracks ES overnight with known noise recovers b and R^2; a 30-minute pre-open gap (09:00-09:30, invisible on 1h bars) is simulated to state the R^2 ceiling; for OSA-GTRAIL-ETF a constant-G null gives the small-sample bias of a 63-day variance ratio under t(4);<br>- **REDATA**: the wick excess is defined against a simulated martingale with the real 5m vol path and the registered detection (bar-resolution first crossings revert by construction about half the time); sector Delta at 0 under a one-factor null with the real labels;<br>- **AIREC**: synthetic reasons built from packet numbers score 1.0; perturbed numbers score low; random numbers in the same format give the chance-match rate, stated before registration;<br>- **FEEDQA**: two percentile rules on the same series agree at 1.0; on two independent AR(1) series with the real persistence they agree at the stated chance level;<br>- **FUTCARRY**: a basis that converges exactly to funding gives 0 |
| SC-2 annotation rows | Not triggered by this file |
| PS-1 premise step | Each programme's D-P step reproduces its comparator: TFLONG's G by era (2.3 / 4.3 / 4.9) for RELGAP and TFALLOW; D2GATE's matching and AUD-D2-TAIL-FOMC's 13.9 / 8.0 for FOMCX / AUD-D2-RELHR; O6F's H-O6F-1a value for REP-IEV-CPI; H-AUD-SECT's 0.054 / 0.028 for REP-SECT-BN; H-MEC-WICK's arm counts for MEC-WICK-XR; the players.v2 words on a replayed day for AUD-DVOL-LABEL |
| PS-1 proxy rule (b) | Named proxies: the perp's 09:00 ET bar close for 'the perp price before the open' (1h bars cannot see 09:00-09:30); BTC-USD's UTC day for 'BTC's day' before 2020-04 (exact 16:00 ET alignment from Bybit 5m afterwards); the yfinance continuous CME close for the front-month settle (D-CME-ROLL) |
| TW-1 | Nothing is tuned on outcomes: matching rules, windows (252 / 63 days), thresholds (-1.5 sigma, k = 4) and normalisation rules are fixed in advance |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | No return claim: `tier3a_eligible: false` for every id |
| Exhausted list | Screened out (EXH): CME gap fill (E1 clock rules); VIX term structure, VVIX and SKEW as crypto vol or tail conditioners (incremental conditioners, XMACRO); DVOL or ATM IV as a realised-vol forecast (SURF); CPI straddles (option monetisation); F&G or stablecoin supply as return forecasts; VIX-state sizing of the FUT sleeve (VOLMON, risk uses of forecasts) |
| Principle 1 (LLM never backtested) | AIREC's two candidates read only sessions from 2027-01-01 and score compliance (numbers and named states traceable to the packet), not outcomes. The pilot counted sessions and actions; it parsed no reason. H-AI1 / H-AI2 are untouched |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| release calendars | data/research/news/events/events.parquet | CPI 95 (2020-01 .. 2027-12), NFP 95 (2020-01 .. 2027-12), FOMC 87 (2017-02 .. 2027-11), unscheduled FOMC 3, halving 3, ETF regulatory 5. **On NYSE days: CPI 35 / 30 / 11 / 6 and NFP 35 / 29 / 10 / 6 in 2020-2022 / 2023-2025H1 / 2025H2-2026H1 / HO; FOMC 39 / 28 / 8 / 4 in 2017-2021 / 2022-2025H1 / 2025H2-2026H1 / HO.** One CPI and three NFP dates fell on NYSE holidays. 2027 H1: CPI 6, NFP 6, FOMC 4 | RELGAP, FOMCX; no calendar before 2017 / 2020 (data gap 4) |
| ETF daily OHLC | cotx/raw (adjusted OHLC; TFLONG's definitions) | as TFLONG: 3,269 / 3,142 / 121 NYSE days per era | MEC-RELGAP-ETF, MEC-FOMCDAY-ETF, OSA-GTRAIL-ETF |
| ES / NQ 1h, ETF 1h | data/raw/ext | ES / NQ 13,738 bars, 2024-08-01 .. 2026-12-22; in that span about 44 CPI / NFP releases IS and 12 HO; 15 FOMC IS and 4 HO; QQQ / IVV 1h raw to 2026-12-22 | MEC-REL0830-ES, REP-D2FOMC-ES, MEC-TFPERP-DISC |
| stock / ETF perps 1h | lake Bybit 1h; research/eq/klines/1h | lake: QQQUSDT 2026-05-07 .. 12-30 (6,049 bars), NVDAUSDT 05-06 .. (6,073), IWM / TLT / SPY 11-05 .. ; eq/klines: 317 perps, QQQ 4,999 bars 05-07 .. **12-01**, IWM 05-14 .., TLT 09-18 .., 30 Saturdays with bars (QQQ, NVDA); eq/klines 1m holds 13 scattered days. No underlying data for single stocks; SPY excluded | TFALLOW, MEC-TFPERP-WKBTC (one regime) |
| stock / ETF perp funding | allperp/funding | 317 perps, 8 h, 2024-12-01 .. 2026-12-30, 139,310 prints (median 456 per symbol); FUNDDECAY's arm (seen) | SEEN (R85) |
| BTC daily, stress days | cotx/raw BTC-USD (2014-09 ..); lake Bybit 5m BTCUSDT | BTC stress days at -2 trailing sd: **29 / 27 / 25 / HO 8** in 2018-2020 / 2021-2022 / 2023-2025H1 / 2026H2 (about twice at -1.5 sd) | MEC-CRYEQ-STRESS |
| Binance 1h perps | casclong/bn1h (180) | units with >= 2,000 bars: 36 / 56 / 170 / 167 (2021-22 / 2023-24H1 / 2024H2-26H1 / HO); **with a live sector label: 30 / 44 / 69 / 70**; releases 48 / 36 / 46 / 12 | REP-SECT-BN, AUD-D2-RELHR |
| Bybit 1h perps (by1h) | casclong/by1h (775) | **no unit before 2024-07**; 703 / 510 units in 2024H2-26H1 / HO (109 / 110 labelled) | XREGCRY re-test POW |
| intrabar bars | lake Bybit 5m BTCUSDT; lake Binance 1m | BTC 5m 682,771 bars 2020-04-01 .. 2026-09-27; ETH 1m (Binance, the only 1m symbol) 1,883,440 bars 2023-01 .. 2026-07 | MEC-WICK-XR |
| Deribit | lake bars deribit 1h; alt_series deribit / deribit_svi | BTC- / ETH-PERPETUAL 1h 2020-01 .. 2026-10-10 (118,780 rows); DVOL hourly 2021-03-24 .. (50,937 rows each); perp funding 1h / 8h 2019-06 ..; SVI daily 08:00 2020-01-01 .. (iv_atm_7 / 30 / 90, basis, bf25; 61,548 rows); 1,182 duplicate keys in the Deribit series | AUD-DVOL-LABEL, MEC-CMEPERP-CARRY arm, D-ALTSERIES-PIT |
| option history (read-only) | data/research/options, options_eth | BTC 83 files 2020-01 .. 2026-11, 208.6 MB, rows 0.43 M (2020) to 1.14 M (2024-25) a year; distinct hours 8,781 / 8,758 / 8,760 / 8,760 / 8,783 / 8,760 (2020-2025), 7,605 (2026 to 11-30). ETH 26 files 2024-11 .. 2026-12 (48.1 MB; 984 / 8,760 / 8,564 hours). Schema: hourly trade aggregates per instrument (n, volume, last / vwap / first / min / max price, last_iv, last_mark, last_index, last_ts, mad_mark, n_block) | D-OPTHIST-QA; REP-IEV-CPI uses o6fomc/days_* only |
| alt series | lake alt_series | alternative_me F&G 3,265 days 2018-02-01 .. 2026-12-30, known = event + 1 h, 8 duplicate keys; defillama stablecoins 3,334 days 2017-11-29 .., known + 24 h, 9 duplicates; FRED 47 series, 2,186,836 rows, 25,975 duplicate keys, 628 rows dated after 2026-12-30 (GDPPOT 340, NROU 288) | MEC-FNG-PRICE, D-ALTSERIES-PIT |
| VIX family | data/raw/ext IDX_* | VIX 1990 .., VIX3M 2006-07 .., VIX6M 2008 .., VIX9D 2011 .., VVIX 2007 .., SKEW 1990 .. | D-FUT-NEFF arm; the conditioner uses are EXH |
| CME BTC | cotx/raw BTC_F | 2,268 days 2017-12-18 .. 2026-12-22; zero-volume days 3 (2018), 6 (2025); Bybit BTCUSDT funding 7,459 prints from 2020-03-25 | MEC-CMEPERP-CARRY, D-CME-ROLL |
| COT | data/raw/cftc (3 sets: 50,996 / 14,718 / 16,587 rows, report_date_as_yyyy_mm_dd), data/cftc derived (`known` column) | report date is a Tuesday; releases are Friday | D-COT-ASOF |
| decision record | data/sessions (199 sessions), data/exec, research/desk (23 days, 820 snapshot slots 2026-11-15 .. 12-30) | **sessions 49 (Nov) / 150 (Dec); candidates 463 / 2,023; decisions 419 / 1,991 with takes 3 / 5; 877 reasons cite an engine block; 31 of 190 decision files carry no model id** | AIREC (forward only), D-AIREC-COUNT, D-DESK-V0CELL |
| forward-read ledger | research/ledger/forward_reads.yaml (origin) | 347 reads + 87 not_forward; feed loop 111 / passive 154 / desk_sessions 26 / weekend_mm 9 / none 47; status running 117 / running_passive 143 / stalled 13 / **blocked 19** / not_started 33 / read 12; read dates 205 in 2027, 14 in 2028 | D-LATER-FEEDS |
| resources | disk, RAM | 26.3 GB free disk; 2.4-2.7 GB free RAM at 11:13-11:32 UTC with three light slots busy (BOOKXR, KILLSCALE + RISKDEC, this round) | section 8 |

## 3. Method

- **Generation.** Five directions named by the brief, each walked against the data on disk and the exhausted list:
  1. options history: which measurement or replication questions remain once monetisation and implied inputs are closed;
  2. the futures panel beyond trend: what term structure or carry exists on disk to measure as a risk or cost;
  3. crypto-TradFi links: which risk decisions (cluster cap, allowances, gates) depend on how the two books move together;
  4. the desk's decision record: what can be measured forward without scoring the LLM's past decisions;
  5. data-quality audits: which feeds no programme has audited; and re-tests of inconclusives, counting the extra data first.
  Plus a sweep of pending TradFi decisions before the first live stock entry (session factor, 09:30 allowance, weekend carry, D2 for TradFi perps).
- **Screens, in order:** a decision uses the answer; novelty against the registry, pending blocks, PIPELINE and rounds 1-16; the exhausted list; a measurable truth on disk; power from pilot counts; look-ahead and seen data; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-16.
- **Realistic power.** From the pilot's release counts, stress days, units, bars and quarters: ratio statistics with event- or day-cluster SEs scaled from the parents' intervals (D2GATE, TFLONG), parents' effects shrunk by a third (META3); joint power = product of the segments' powers. META4: ideation power is right on average and off by about 1.4x for a single id.
- **Statistics (house rules):** log returns and log ratios; ratios of sums with cluster bootstraps and delta-method or GLM companions; TOST for equivalence bands; HAC for daily-stream statistics; Holm within a programme; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading.
- **Segments.** IS / HO split at 2026-07-01. ETF data give two IS eras by calendar availability (2020-2022 / 2023-2025H1 for CPI / NFP; 2017-2021 / 2022-2025H1 for FOMC). Binance data give three. TradFi intraday and perps give one IS era or a clean-holdout split. Later reads are one clean_holdout row in 2027.
- **Where a number has an exact answer it is a D-check:** counts, QA, cap replays, roll identification, forward consistency of engine-block reasons.

## 4. The five directions: what is on disk, what is closed, what is left

| direction | on disk | closed (exhausted, DUP or done) | left, and its form here |
|---|---|---|---|
| **options history** (read-only) | BTC hourly trade aggregates 2020-2026, ETH 2024-2026; O6F daily PIT surface rows; SVI series | monetisation (E3 audited, OPTW1-3, OPTMS, SVIX, INTAKE3), implied inputs as forecasts (SURF), FOMC event premium (O6F), max pain (forward), option cost refit (D-TCAL-3 waits) | integrity before the off-disk copy (**D-OPTHIST-QA**); the term structure's CPI bump as a replication (**REP-IEV-CPI**); the tape's implied-vol word against the surface (**AUD-DVOL-LABEL**) |
| **futures beyond trend** | front continuous contracts only (cotx 57, inst_net_V0 40), CME BTC daily, VIX term-structure indices | per-market Sharpe (TRENDHS), class / correlation caps (H-FUTTAIL-1..3), roll effects (D-FUT-ROLL), COT as risk (COTRISK), FUT RV sleeve (FUTPANEL), VIX-state sizing (VOLMON) | carry as a cost: **MEC-CMEPERP-CARRY** (+ **D-CME-ROLL**); effective bets by era and VIX state (**D-FUT-NEFF**); commodity / FX carry is DATA |
| **crypto-TradFi links** | BTC 2014-, ETH 2017-, ETF dailies 2000-, ES / NQ 1h 2024-, stock perps 2026 | macro for crypto vol (XMACRO), crypto weekend RV for Monday ES (XMACRO), cash-hour share (CRYSESS, XREGCRY), weekend gaps (WKCARRY, TFLONG) | stress co-movement for the cluster cap (**MEC-CRYEQ-STRESS**, **D-CRYEQ-CAP**); weekend stock perps as crypto (**MEC-TFPERP-WKBTC**); perp discovery of the gap (**MEC-TFPERP-DISC**, -L); releases and FOMC on TradFi (**RELGAP**, **FOMCX**) |
| **decision record** | 199 sessions with packets, candidates, decisions; 820 desk snapshots | LLM performance (H-AI1 / H-AI2, harness v5), avoid rules (H-DCAL-1), Claude's BTC forecasts (H-CONF1), scorecard bugs (DCHK-6) | forward compliance only: **AUD-AI-CITE-F**, **AUD-AI-STATE-F**; counts and pins (**D-AIREC-COUNT**); engine-block reasons (**D-AI-BLOCK-F**); the printed v0 cell (**D-DESK-V0CELL**) |
| **unaudited feeds** | alt series (F&G, stablecoins, DVOL, SVI, FRED), COT, cotx, option history, ledger producers | collectors (INFRAUD), printed desk numbers (READAUD), Binance 1h (D-BN1H-QA), Deribit funding column (IDEATION-13) | **MEC-FNG-PRICE**, **AUD-DVOL-LABEL**, **D-ALTSERIES-PIT**, **D-COT-ASOF**, **D-COTX-QA**, **D-OPTHIST-QA**, **D-LATER-FEEDS** |

**Re-tests of inconclusives: extra data counted first**

| inconclusive | data at its test | extra data on disk now | form here |
|---|---|---|---|
| H-AUD-SECT (0.054 / 0.028) | Bybit, December 2026 | Binance 1h 2021-2026: 30 / 44 / 69 labelled units per era | **REP-SECT-BN** |
| H-MEC-WICK family (mark vs last) | 1h / 1m, Oct-Dec 2026 | BTC 5m 2020-04 .. 2026-09 and ETH 1m 2023-2026 never used for wicks (last price only) | **MEC-WICK-XR** (a different metric) |
| REP-USHRVAR-XR (n 33) | Binance 2021-22 | by1h has no unit before 2024-07: none | POW (R75) |
| H-CORR-1 (HO 25 weeks) | Bybit L universe | +1 week; Binance 2021-2026 has about 290 weekly origins, but no live consumer of a mean-correlation forecast | LOW (R66) |
| MEC-WKGAP-ETF, OSA-TFWIN-FACT | ETF daily to 2026-12-21 | none | none |
| AUD-D2-TAIL (HO 16 releases) | Binance 1m | 0 releases since; its later read needs a 1m refresh (blocked) | DUP |
| MEC-COSTOP-TRAIL, OSA-FUNDTAB-ROLL, TRT-USOPEN-CRY, H-COTR-1, SENTAUD, SCALE, OSA-FUTRV-AR | various | 0-10 days, at most one partial month or weekly report | CLOSED (R86) |

## 5. Screening results

- **D (15 raw ideas).** Section 7.
- **VAR (13):**
  1. TLT and GLD arms of MEC-RELGAP-ETF (rates move most on CPI);
  2. CPI-only and NFP-only splits (RELGAP arms);
  3. the 09:00-10:00 ET bar after the release (MEC-REL0830-ES arm);
  4. IWM and TLT perps, weekends and NYSE holidays (MEC-TFPERP-DISC arms);
  5. ETH and NFP arms of REP-IEV-CPI;
  6. the ETH 1m arm of MEC-WICK-XR;
  7. IVV, IWM, ETH and -2 sigma arms of MEC-CRYEQ-STRESS;
  8. 126- and 504-day windows (OSA-GTRAIL-ETF arms);
  9. the press-conference bar (15:00-16:00 ET) alone (REP-D2FOMC-ES arm);
  10. REP-D2FOMC-ES-L, an optional IP-1 later read on the 4 FOMC meetings of 2027 H1 (power about 0.45);
  11. the crypto FOMC statement bar (AUD-D2-RELHR arm);
  12. the VIX term-structure state split of D-FUT-NEFF;
  13. a sector-vintage arm restricted to sectors stable by construction (REP-SECT-BN).
- **DUP (13):**
  1. O6F's FOMC implied bump split by era (H-O6F-1a);
  2. realised crypto FOMC-day variance (O6F's RV side, seen);
  3. the crypto post-release tail (AUD-D2-TAIL and -L);
  4. per-coin 1h tails with clean filler (H-REP-TAILX-BN-L);
  5. the sector audit's 2027 read on Bybit (H-AUD-SECT-L);
  6. minute-level wicks on 2026 mark data (REP-WICK-1M, H-MEC-WICK, H-MEC-MARK);
  7. FUT class and correlation caps (H-FUTTAIL-1..3);
  8. futures roll effects (D-FUT-ROLL);
  9. the variance risk premium by era (VOLS vrp_panel, PAYMENT-SCAN);
  10. Claude's take / skip performance and the avoid rules forward (H-AI1, H-AI2, H-DCAL-1);
  11. cross-venue funding and basis pairs (XFUND, XVBASIS);
  12. ETF Monday gaps and commodity reopen gaps (MEC-WKGAP-ETF, REP-SUNGAP-FUT);
  13. TradFi pre-market and open-hour perp traits (TRT-TFPREMKT, TRT-TFGAP).
- **LOW (7):**
  1. FUT-TAIL's late-trend reversal share by era (the caps it motivated failed; no decision left);
  2. Treasury futures vol ratio against duration (an identity);
  3. the options market's weekend time-weighting against the R-VOL-1 multiplier (the pooled multiplier is confirmed);
  4. a players.v2 audit of 'OI rising with price (new longs)' against taker flow (mechanically tied to price);
  5. H-CORR-1's HAR-z on Binance (no live consumer; 'risk uses of forecasts' is low-yield);
  6. stablecoin supply as a flow measure;
  7. ex-dividend drops on stock perps (about 0.3 % a quarter on ETFs).
- **EXH (6):** CME gap fill (E1 clock rules); VIX term structure, VVIX or SKEW as crypto vol or tail conditioners; DVOL or ATM IV as a realised-vol forecast (SURF); CPI straddles or event-premium harvesting (option monetisation); F&G or stablecoin supply as return forecasts; VIX-state sizing of the FUT sleeve (VOLMON).
- **POW (5):** the cash-hour share trait on more 2021-22 units (none exist); halving and ETF-approval events (3 / 5); a per-ETF release-sensitivity trait across regimes (n 8); FOMC on ETFs in 2027 alone (8 meetings); BTC stress days in 2027 H1 alone (about 8).
- **DATA (5):** earnings gaps on stock perps (no earnings history; the calendar covers 2026-11-30 .. 2027-01-15); gold-token weekend discovery against the GC Sunday reopen (no GC intraday; yfinance opens unreliable after 2025-07; PAXG on Bybit from 2025-01); FX carry crash risk (no foreign short rates beyond the ECB); commodity term-structure carry (front contracts only); release questions before 2017 / 2020 (no calendars).
- **SEEN / CLOSED (2):** stock-perp funding run-rate against realised (FUNDDECAY's TradFi arm, -2.73, 48 % of payers received: 'not a funding-decay market'); re-tests of the 12-29 / 12-30 inconclusives on 0-10 extra days.

## 6. Full specifications, top 20 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | REP-D2FOMC-ES | FOMCX | replication | 0.467 | 1.5 | 0.85 | 1 | 0.615 | 0.40 | no |
| 2 | MEC-CRYEQ-STRESS | CRYEQ | mechanical | 0.260 | 2 | 0.85 | 1 | 0.462 | 0.50 | yes |
| 3 | MEC-RELGAP-ETF | RELGAP | mechanical | 0.260 | 2 | 0.85 | 1 | 0.462 | 0.40 | yes |
| 4 | AUD-D2-RELHR | RELGAP | desk audit | 0.300 | 1.5 | 0.85 | 1 | 0.402 | 0.50 | yes |
| 5 | AUD-AI-CITE-F | AIREC | desk audit (forward) | 0.300 | 1.5 | 0.8 | 1 | 0.380 | 0.80 | no (forward only) |
| 6 | MEC-REL0830-ES | RELGAP | mechanical | 0.260 | 1.5 | 0.9 | 0.5 | 0.361 | 0.75 | no |
| 7 | MEC-FOMCDAY-ETF | FOMCX | mechanical | 0.260 | 1.5 | 0.85 | 1 | 0.352 | 0.30 | yes |
| 8 | MEC-TFPERP-WKBTC | CRYEQ | mechanical | 0.260 | 1.5 | 0.85 | 1 | 0.352 | 0.50 | no |
| 9 | REP-SECT-BN | REDATA | mechanical | 0.260 | 1.5 | 0.85 | 1 | 0.352 | 0.60 | yes |
| 10 | REP-IEV-CPI | FOMCX | replication | 0.433 | 1 | 0.75 | 1 | 0.345 | 0.55 | yes |
| 11 | MEC-TFPERP-DISC | TFALLOW | mechanical | 0.260 | 1.5 | 0.8 | 1 | 0.332 | 0.75 | no |
| 12 | MEC-WICK-XR | REDATA | mechanical | 0.260 | 1.5 | 0.8 | 1 | 0.332 | 0.60 | yes |
| 13 | OSA-GTRAIL-ETF | TFALLOW | own structural vs alternative | 0.200 | 1.5 | 0.9 | 1 | 0.290 | 0.55 | yes |
| 14 | AUD-DVOL-LABEL | FEEDQA | desk audit | 0.300 | 1 | 0.9 | 0.5 | 0.280 | 0.85 | yes |
| 15 | MEC-FNG-PRICE | FEEDQA | mechanical | 0.260 | 1 | 0.95 | 0.5 | 0.257 | 0.85 | yes |
| 16 | AUD-AI-STATE-F | AIREC | desk audit (forward) | 0.300 | 1 | 0.8 | 0.5 | 0.250 | 0.70 | no (forward only) |
| 17 | MEC-RELGAP-ETF-L | RELGAP | mechanical (later read) | 0.260 | 1.5 | 0.5 | 0.5 | 0.205 | 0.35 | yes (2027) |
| 18 | MEC-TFPERP-DISC-L | TFALLOW | mechanical (later read) | 0.260 | 1.5 | 0.5 | 0.5 | 0.205 | 0.75 | yes (2027) |
| 19 | MEC-CMEPERP-CARRY | FUTCARRY | mechanical | 0.260 | 1 | 0.65 | 1 | 0.189 | 0.40 | yes |
| 20 | MEC-REL0830-ES-L | RELGAP | mechanical (later read) | 0.260 | 1 | 0.5 | 0.5 | 0.140 | 0.75 | yes (2027) |

Analyst priors and the v3 equivalents are in the CSV (`analyst_prior`, `prior_v3`). Families are registry labels mapped by research/ledger/trials.yaml: DESKAUD maps to FORECAST, ai_decision to DECISION, O6FOMC to OPTIONS (do not write FORECAST as a registry label; COSTLATE's slip). The D-ids are descriptive (DESKAUD, no trial count). **Cross-regime** means two or more IS eras, or a 2027 read of a quantity first measured in 2026 or earlier; 7 of the 20 are not (TradFi intraday since 2024-08, perps since 2026-05, forward AI audits).

---

### 1. REP-D2FOMC-ES (FOMCX primary): do FOMC afternoons on index futures carry the excess the crypto D2 tail showed?

- **Claim.** AUD-D2-TAIL-FOMC found crypto 5m jumps in (+30, +90] min after FOMC statements at 13.9x IS / 8.0x HO the matched windows. On ES and NQ 1h bars, the variance of the two bars covering 14:00-16:00 ET on FOMC statement days is RR >= 1.5 times that of the same bars on the 8 previous same-weekday days without a CPI, NFP or FOMC event (D2GATE's matching).
- **H0 / H1.** RR <= 1.2 / RR >= 1.5 with release-cluster bootstrap lb95 > 1.2, in IS (2024-08 .. 2026-06, 15 FOMC days) and HO (2026-07 .. 12-22, 4). Contradicts iff ub95 < 1.2 in a segment (the parent's segment rule).
- **Comparator.** gates.py D2 (PRE 5, POST 30 min); research/d2gate (frozen 5998bab); TFSESSX's pooled hour profile (REP-TFSESS-ES), which mixes FOMC and normal afternoons.
- **Data.** ext ES_F_1h / NQ_F_1h (13,738 bars); events.parquet FOMC.
- **Arms.** The 15:00-16:00 ET bar alone (beyond +60 min); IVV / QQQ 1h cash bars; QQQUSDT / NVDAUSDT perps (HO arm).
- **Test.** Ratio of sums; release-cluster bootstrap (10,000) with a GLM companion; Holm within FOMCX.
- **PS-1(d).** FOMC-day bars drawn from the matched days with the real intraday profile and fat tails pass at most 5 %; injected RR 1.5 / 3 / 6 are recovered on 15 and 4 events.
- **Prior.** Analyst 0.70: FOMC afternoons on index futures are famously active; the open question is whether the excess spans both bars after D2's 30 minutes. 0.70 / 1.5 = **0.467**. Counter-reading (the parent failed Sidak on 4 holdout releases, so mechanical 0.26) disclosed.
- **Realistic power.** IS about 0.85 at RR 3 (relative SE about 0.35); HO 4 events about 0.45: joint **0.40**. VAR R45 adds an optional 2027 H1 read.
- **Cost break-even.** Allowance sqrt(1 + (RR - 1) s) for a TradFi stop whose horizon includes 14:00-16:00 ET (s about 0.5 for a 4h stop): 1.12x at RR 1.5, 1.41x at RR 3.
- **Decision changed.** Whether D2's FOMC window and a TradFi FOMC allowance extend to 16:00 ET for stock / ETF perps (user; TradFi session items before the first live stock entry).
- **Null teaches.** The crypto FOMC tail is crypto-specific; the house session factor covers TradFi afternoons.

### 2. MEC-CRYEQ-STRESS (CRYEQ primary): do US equities fall with BTC on BTC stress days, in every era since 2018?

- **Claim.** On days when BTC's log return is below -1.5 times its trailing 60-day sd, D = P(QQQ day return <= -1 sigma_Q) - P(QQQ >= +1 sigma_Q) > 0, in 2018-2020, 2021-2022 and 2023-2025H1 (HO reported).
- **H0 / H1.** D <= 0 / D > 0 with day-bootstrap lb90 > 0 in each IS era; pre-stated 0.20. Contradicts iff ub90 < 0 in an era.
- **Why the asymmetry form.** A conditional correlation or a co-exceedance rate is inflated by shared vol states even at zero correlation (Forbes-Rigobon, STRESSCORR's lesson). Down-minus-up on the same stress days cancels that: under a common-vol, zero-correlation null D = 0 (PS-1(d)).
- **Comparator.** D-V1CP-STRESS (FUT cluster vs crypto: 0.01 on all days, +0.21 on VIX > 30); REP-CORRST-BN and D-COSTOP-FIXSET (crypto is one bet in stress, 0.80-0.90 on a fixed set); BOOKXR's REP-V1CP-CORR17 (futures trend vs crypto trend, 2017-2020; recorded at 3d0815a while this file was being written, overall inconclusive; its numbers were not read here).
- **Data.** cotx/raw BTC-USD and QQQ daily; BTC stress days at -2 sd 29 / 27 / 25 / HO 8 (about twice at -1.5 sd). Exact 16:00 ET alignment from Bybit 5m BTCUSDT from 2020-04 as an arm (BTC-USD is a UTC day, four hours after the US close: disclosed proxy).
- **Arms.** IVV, IWM; ETH (lake spot 1h from 2017-08); -2 sd stress; QQQUSDT / NVDAUSDT perps in HO.
- **Prior.** Analyst 0.60: 2020 and 2022 coupled strongly; 2018-2019 is the doubtful era. 0.40, capped **0.260**.
- **Realistic power.** About 55 stress days per era at -1.5 sd: SE of D about 0.08; 0.95 per era at D 0.30, about 0.6 at 0.15: joint **0.50**.
- **Cost break-even.** D >= 0.20 adds a same-direction loss on at least one stress day in five beyond chance; D-CRYEQ-CAP prices what including stock perps in the cluster would block.
- **Decision changed.** Whether stock / ETF perps join the crypto stress cluster cap (one bet in stress, about 0.9) (user, after D-COSTOP-FIXSET).
- **Null teaches.** TradFi perps diversify the crypto book in stress; keep them outside the crypto cap.

### 3. MEC-RELGAP-ETF (RELGAP primary): do CPI and NFP mornings carry a larger ETF overnight gap?

- **Claim.** Q = mean(g^2 | CPI or NFP morning) / mean(g^2 | other Tuesday-Friday mornings, post-holiday days out) > 1.0, g = ln(open / previous close), pooled IVV / QQQ / DIA / IWM, in 2020-2022 (70 release mornings) and 2023-2025H1 (59); 2025H2-2026H1 (21) and HO (12) reported.
- **H0 / H1.** Q <= 1.0 / Q > 1.0 with lb95 > 1.0 in both IS eras; pre-stated 1.5. Contradicts iff ub95 < 1.0 in an IS era. The HO row follows the STD segment logic; its power is low, so MEC-RELGAP-ETF-L is registered with it (IP-1).
- **Comparator.** REP-ONGAP-ETF (G pooled over all mornings: 2.3 / 4.3 / 4.9 cash hours); MEC-WKGAP-ETF (Monday factor, inconclusive); TFLONG's code (frozen 76bfa6a) and definitions (adjusted OHLC, stale opens out).
- **Data.** cotx/raw daily; events.parquet (CPI, NFP from 2020-01).
- **Arms.** TLT and GLD (VAR R36); CPI vs NFP; raw opens on IVV / QQQ.
- **Test.** Ratio of sums; release-day block bootstrap within month blocks (2,000); delta-method companion.
- **PS-1(d).** Release-morning gaps drawn from the same month's control mornings with the real vol clustering pass at most 5 %; Q 1.5 / 2 / 3 injected are recovered.
- **Prior.** Analyst 0.60: CPI dominated 2022's equity opens; 2023-2025 is less certain. 0.40, capped **0.260**.
- **Realistic power.** About 65 mornings per era, fat tails: relative SE about 0.35; about 0.6 per era at Q 2: joint **0.40**.
- **Cost break-even.** TFLONG's allowance sqrt(1 + Q G / (k^2 H)): at G 4.3, k 3, a 1h stop held into the open goes from 1.39x to 1.71x at Q 2 (4h stop 1.11x to 1.22x).
- **Decision changed.** A release-morning multiplier on the TradFi overnight allowance, or 'no TradFi stop held into a CPI / NFP morning' (user, 09:30 allowance).
- **Null teaches.** One overnight allowance (TFLONG's trailing G) covers release mornings.

### 4. AUD-D2-RELHR (RELGAP): does the D2 gate's crypto premise still hold for CPI and NFP?

- **Claim.** Crypto's 1h bar containing 08:30 ET on CPI / NFP days carries RR >= 1.5 times the variance of the same clock bar on the 8 previous same-weekday event-free days, pooled over Binance 1h perps (READAUD's filler rule), in 2021-22 (48 releases), 2023-24H1 (36) and 2024H2-26H1 (46); HO (12) reported.
- **H0 / H1.** RR <= 1.2 / RR >= 1.5 with lb95 > 1.2 in each IS era (D2GATE's rule). Contradicts iff ub95 < 1.2 in an era.
- **Comparator.** gates.py D2; AUD-D2-TAIL-0830 (the window after D2's +30 min: 1.62 / 1.46, inconclusive); H-AUD-D3's release term; D-TF-D2.
- **Data.** casclong/bn1h (36 / 56 / 170 units; HO 167).
- **Arms.** BTC / ETH only; the bar after; CPI vs NFP; FOMC's statement bar (VAR R47).
- **Prior.** Analyst 0.65: 2021-22 surely; the recent era may have faded (after NFP the window was quieter than baseline). 0.433, capped **0.300** (audit).
- **Realistic power.** About 0.85 per era at RR 2.5, lower if 2024-26 sits near 1.5: joint **0.50**.
- **Cost break-even.** D2 blocks about 35 minutes of entries on about 24 days a year and forces a >= 2 sigma stop on new entries; the stake is the rule's scope.
- **Decision changed.** Keep or retire CPI / NFP in D2 (desk / user).
- **Null teaches.** CPI / NFP no longer move crypto at the release hour; D2 keeps FOMC only.

### 5. AUD-AI-CITE-F (AIREC primary, forward): are the numbers in Claude's reasons in the packet?

- **Claim (principle 4 compliance).** In sessions starting on or after 2027-01-01 00:00 UTC (or the first session after registration, if later), at least 95 % of numeric tokens in Claude's decision reasons (numbers with a unit or sign: R, %, bp, sigma, $, x, and bare decimals) match a number in the same session's PACKET.md, candidates.json or cards.txt after the registered normalisation (shown precision, sign, % vs fraction, k / M suffixes).
- **H0 / H1.** Share <= 0.90 / share >= 0.95 with session-cluster lb95 > 0.90. Contradicts iff ub95 < 0.95. Read at 180 sessions or on 2027-02-15, whichever is later.
- **What it is not.** It scores no decision's outcome and does not touch H-AI1 / H-AI2. No 2026 reason was parsed: the pilot counted sessions and actions only.
- **Comparator.** agent/decision.py and session.py (packet, reasons); RULELIVE's packet checks; DCHK-6 D-EXE-2.
- **Arms.** Take vs skip; engine-blocked vs not; R values vs prices; cards-only matches.
- **PS-1(d).** Synthetic reasons composed from packet numbers score 1.0; numbers perturbed beyond rounding score low; random numbers in the same format give the chance-match rate, stated before registration so that chance matches cannot carry a pass.
- **Family.** ai_decision -> DECISION.
- **Prior.** Analyst 0.55: the reasons quote packet figures (the sample reason read for the schema cites R values from the packet), but paraphrase and arithmetic (sums, differences) are likely. 0.367, capped **0.300**.
- **Realistic power.** 180 sessions x about 12 reasons, effective n = sessions: SE about 0.01: **0.80**.
- **Cost break-even.** None in money: a number in a take reason that is not in the packet is a principle-4 breach.
- **Decision changed.** A numeric-citation validator in the harness (a harness or prompt change starts a new track record: user).
- **Null teaches.** Claude computes or recalls numbers often enough that the validator should come before H-AI1 / H-AI2 accrue further.

### 6. MEC-REL0830-ES (RELGAP): how large is the 08:30 bar on index futures?

- **Claim.** On ES and NQ, the 1h bar containing 08:30 ET on CPI / NFP days carries RR >= 2 times the variance of the same bar on matched days, IS 2024-08 .. 2026-06 (about 44 releases) and HO (12).
- **H0 / H1.** RR <= 1.5 / RR >= 2 with lb95 > 1.5 in IS and HO. Contradicts iff ub95 < 1.5 in a segment.
- **Why it matters.** Stock and ETF perps trade at 08:30 like the futures; the ETF gap (MEC-RELGAP-ETF) is the closed-session view; this is the view a perp's stop sees.
- **Comparator.** AUD-D2-TAIL-0830 (crypto); REP-TFSESS-ES (pooled hour profile); SESSIG (stops placed before the open were the risky ones); D-TF-D2.
- **Arms.** The 09:00-10:00 ET bar after; CPI vs NFP; QQQUSDT / NVDAUSDT perps (HO arm).
- **Prior.** Analyst 0.85 -> 0.567, capped **0.260**.
- **Realistic power.** IS 0.95, HO 0.8: **0.75**.
- **Cost break-even.** A 1h stop over the release bar needs sqrt(RR) (2x at RR 4); a 4h stop with one release bar sqrt((3 + RR) / 4) (1.32x at RR 4).
- **Decision changed.** D2's CPI / NFP block and a release allowance for stock / ETF perps whose stops are placed before 08:30 ET (user).
- **Null teaches.** No TradFi release rule beyond the session factor.

### 7. MEC-FOMCDAY-ETF (FOMCX): are FOMC days more volatile on equity ETFs?

- **Claim.** The ratio of mean squared open-to-close log returns on FOMC statement days to the same weekday's previous 4 event-free weeks, pooled IVV / QQQ / DIA / IWM, is > 1.0 in 2017-2021 (39) and 2022-2025H1 (28); 2025H2-2026H1 (8) and HO (4) reported.
- **H0 / H1.** Ratio <= 1.0 / > 1.0 with lb95 > 1.0 in both IS eras; pre-stated 1.4. Contradicts iff ub95 < 1.0 in an era.
- **Comparator.** H-O6F-1a (crypto implied 1.49x); O6F's realised side (seen); H-FOMCW-H1 (V11 FOMC weeks); REP-D2FOMC-ES.
- **Arms.** TLT; close-to-close; the day after.
- **Prior.** Analyst 0.50 -> 0.333, capped **0.260**. **Realistic power** 0.30 (relative SE about 0.3 per era; lb > 1 at ratio about 1.6).
- **Cost break-even.** A daily-horizon TradFi stop on an FOMC day needs about 1.1x at ratio 1.4.
- **Decision changed.** An FOMC-day allowance for TradFi daily and 4h trend stops (user).
- **Null teaches.** Only the afternoon bars matter (REP-D2FOMC-ES), not the day.

### 8. MEC-TFPERP-WKBTC (CRYEQ): are weekend stock perps crypto in disguise?

- **Claim.** Bybit stock / ETF perps trade on weekends without their underlying. Their hourly beta to BTCUSDT over the weekend (Fri 20:00 ET .. Sun 18:00 ET) exceeds their weekday off-hours beta (20:00 .. 04:00 ET) by > 0.10, in Part A (2026-05-07 .. 08-31, about 17 weekends) and Part B (09-01 .. 12-27, about 17).
- **H0 / H1.** Difference <= 0 / > 0.10 with week-cluster lb90 > 0 in both parts. Contradicts iff ub90 < 0 in a part. Within one regime: provisional until a later read.
- **Data.** Lake Bybit 1h QQQUSDT and NVDAUSDT; eq/klines 1h (30 Saturdays with bars to 2026-12-01).
- **Why beta, not correlation.** Weekend and weekday vol differ, so a correlation comparison would carry the Forbes-Rigobon level effect; a beta on BTC does not.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.260**. **Realistic power** 0.50.
- **Cost break-even.** A weekend stock-perp position with beta >= 0.3 to BTC is a third of a crypto bet in the cluster cap.
- **Decision changed.** Whether a weekend stock-perp position counts as crypto exposure in the same-bet / cluster cap and uses the crypto weekend sigma (user).
- **Null teaches.** Weekend stock perps keep their own risk.

### 9. REP-SECT-BN (REDATA primary): do sector labels mark common risk beyond btc_beta over five years?

- **Claim.** H-AUD-SECT's Delta (within-sector minus cross-sector mean BTC-residual 1h correlation over the next 720 h, among pairs the live rule does not cluster by btc_beta; live map = sectors + overrides) is > 0.03 on Binance 1h in 2021-22 (30 labelled units), 2023-24H1 (44) and 2024H2-26H1 (69); HO (70) reported.
- **H0 / H1.** Delta <= 0 / Delta > 0.03 with origin-block lb95 > 0 in each IS era (pre-stated below the parent's 0.05). Contradicts iff ub95 < 0.03 in an era.
- **Comparator.** H-AUD-SECT (0.054 / 0.028, inconclusive); H-AUD-SECT-L (Bybit 2027); research/deskaud2 code (frozen).
- **Look-ahead in labels.** The labels are 2026 assignments; a coin labelled 'ai' in 2026 may not have traded as an AI coin in 2021 (D-SECT-VINTAGE). Arm: sectors stable by construction only (VAR R48).
- **Prior.** Analyst 0.50 -> 0.333, capped **0.260**. **Realistic power** 0.60.
- **Decision changed.** Keep sector labels in the live same-bet rule (and refresh the 92 unmapped symbols, D-SECT-3) or rely on btc_beta classes alone (user).
- **Null teaches.** Sector labels add nothing beyond BTC beta outside December 2026: simplify the rule.

### 10. REP-IEV-CPI (FOMCX): does the option term structure price a CPI bump, as it prices FOMC?

- **Claim.** H-O6F-1a (supports: the D+1 ATM total implied variance at D 08:00 exceeds the matched normal day's on FOMC dates) replicates on CPI days: mean IEV_e / w_bar > 0 on BTC in 2022-2023 (24 CPI days) and 2024-2026H1 (30); ETH 2024-12 .. 2026-06 (18) arm; HO (6) reported.
- **H0 / H1.** Mean <= 0 / > 0 with event-cluster lb95 > 0 in both IS eras; pre-stated 0.15. Contradicts iff ub95 < 0 in an era.
- **Data.** o6fomc/days_BTC and days_ETH (O6F's PIT surface rows per day); events.parquet CPI. The option history itself is not read.
- **Comparator.** H-O6F-1a; H-O6F-1 (no event premium: monetisation stays closed); AUD-D2-TAIL-0830; AUD-D2-RELHR.
- **Prior.** Analyst 0.65: CPI was a top crypto event in 2022; by 2024-26 the bump may be small. 0.65 / 1.5 = **0.433**.
- **Realistic power.** Per-event sd of IEV about 0.3 assumed: SE about 0.06 per era: **0.55**.
- **Cost break-even.** None in money; a market-priced CPI move supports keeping CPI in D2 even if the realised release hour weakens.
- **Decision changed.** Keep CPI in D2, and print the option-implied CPI move as a news-card label (desk).
- **Null teaches.** Options do not price CPI as a crypto event; D2's CPI part rests on realised evidence only.

### 11. MEC-TFPERP-DISC (TFALLOW primary): does the perp's overnight trading discover the ETF's opening gap?

- **Claim.** Regressing the QQQ 09:30 gap (raw 09:30 open over raw 16:00 close; ext QQQ 1h) on QQQUSDT's log move from the 16:00 ET bar close to the 09:00 ET bar close: slope b in [0.8, 1.2] and R^2 >= 0.6 (pre-stated 0.7), in Part A (2026-05-07 .. 08-31) and Part B (09-01 .. 12-22).
- **H0 / H1.** b outside the band or R^2 < 0.6 / b inside (TOST, day-cluster 90 %) and R^2 >= 0.6. Contradicts iff R^2's ub90 < 0.4 or b's interval lies outside the band in a part.
- **Proxy.** 1h bars cannot see 09:00-09:30 ET (pre-market); PS-1(d) simulates that half hour to state the R^2 ceiling.
- **Data.** Lake Bybit 1h QQQUSDT; ext QQQ_1h raw; about 155 weekdays and 33 weekends.
- **Arms.** IWM and TLT (eq/klines from 05-14 / 09-18); weekends (Fri 16:00 -> Mon 09:00); NYSE holidays. SPY excluded.
- **Prior.** Analyst 0.60 -> 0.40, capped **0.260**. **Realistic power** 0.75.
- **Cost break-even.** If the perp discovers >= 70 % of the gap variance, the perp's residual open jump is <= 30 % of the ETF's: TFLONG's 1h-stop allowance (1.39x at G 4.3) falls to about 1.13x for perps.
- **Decision changed.** Size the stock / ETF perp 09:30 allowance on the perp's residual instead of the ETF gap (user, 09:30 allowance). TFLONG's caveat ('daily ETF bars are not the perps') asked for exactly this.
- **Null teaches.** Perps jump at 09:30 like the ETF; TFLONG's allowance applies to them unchanged.

### 12. MEC-WICK-XR (REDATA): do last-price stop crossings revert more than a martingale in every regime?

- **Claim.** For synthetic stops at k = 4 house sigma_1h (robust_bc) from every hourly origin, both sides, on BTCUSDT 5m: the share of first crossings back on the safe side 15 minutes later, minus the same share on a simulated martingale with the real 5m vol path and the same detection, is > 0.05 in 2020-04 .. 2022, 2023-2024 and 2025-2026H1; HO (2026-07 .. 09-27) reported.
- **H0 / H1.** Excess <= 0.05 / > 0.05 with day-cluster lb95 > 0.02. Contradicts iff ub95 < 0.02 in an era.
- **Why a martingale benchmark.** A continuous martingale that just touched a level sits on either side of it later with probability one half, and bar-resolution detection adds its own bias; only the excess over the simulated null measures stop-level reversion.
- **Data.** Lake Bybit 5m BTCUSDT (682,771 bars); arm Binance 1m ETHUSDT (2023-01 .. 2026-07); arms k = 2.5, 5- and 30-minute horizons.
- **Comparator.** H-MEC-WICK, REP-WICK-1M (mark vs last, Oct-Dec 2026), H-MEC-MARK.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.260**. **Realistic power** 0.60.
- **Cost break-even.** An excess of 0.05 means about 1 stop in 20 is a reverting wick on last price: a cross-regime basis for the mark-trigger saving.
- **Decision changed.** Stop trigger mark vs last (user, queue 4 / 9).
- **Null teaches.** The mark-vs-last saving is a recent-regime feature.

### 13. OSA-GTRAIL-ETF (TFALLOW): is a trailing G a good allowance estimator?

- **Claim.** TFLONG recommended 'a level allowance with a trailing G'. The trailing-252-day G forecasts the next 63 days' G: the mean over quarters of ln(G_next / G_trail) has its 90 % quarter-cluster interval inside [ln 0.8, ln 1.25], and its mean squared log error is below the expanding G's, in 2001-2012 (about 48 quarters) and 2013-2025H1 (50); HO (2) reported.
- **H0 / H1.** As stated; DM p < 0.10 for the MSLE comparison. Contradicts iff the interval lies wholly outside the band in an era.
- **Comparator.** REP-ONGAP-ETF (the level doubled after the 2000s); MEC-COSTOP-TRAIL (a trailing ratio lagged and lost in a stable era); OSA-RSD-ROLL (running).
- **PS-1(d).** A constant-G null gives the small-sample bias of a 63-day variance ratio under t(4); a step in G (2008-2013) gives the stated lag bias.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.200**. **Realistic power** 0.55.
- **Cost break-even.** G off by 25 % moves a 1h k = 3 allowance by about 6 % and a 4h one by about 2 %: the estimator matters for short stops.
- **Decision changed.** The estimator behind the TradFi overnight allowance: trailing, expanding or worst-era (user).
- **Null teaches.** G moves faster than a year; size on the worst recent level.

### 14. AUD-DVOL-LABEL (FEEDQA primary): does the tape's 'implied vol high / low' word read the same state as the house surface?

- **Claim.** The players.v2 word (Deribit DVOL 90-day percentile >= 0.90 'implied vol high', <= 0.10 'low') agrees with the same rule on the SVI surface's 30-day ATM IV (iv_atm_30, 08:00 UTC) on >= 85 % of the days on which either prints a word, for BTC and ETH, in 2021-04 .. 2022, 2023-2024 and 2025-2026H1 (HO reported).
- **H0 / H1.** Agreement <= 0.80 / >= 0.85 with 20-day block-bootstrap lb95 > 0.80. Contradicts iff ub95 < 0.85 in an era.
- **Comparator.** live/players.py dvol() and PATTERN_RULES (0.90 / 0.10); DESKFIX-8 (players.v2); SURF (the surface is point in time).
- **Prior.** Analyst 0.65: percentile labels cancel DVOL's level offset over ATM, but skew and wing moves can flip a label near the cut. 0.433, capped **0.300**. **Realistic power** 0.85.
- **Decision changed.** The tape card's implied-vol word source (players version) (desk).
- **Null teaches.** DVOL words track wing pricing, not the ATM state: rename the word or read the surface.

### 15. MEC-FNG-PRICE (FEEDQA): is the printed Fear & Greed mostly BTC's own price path?

- **Claim.** OLS of the F&G level on BTC's trailing 30-day log return, ln 30-day realised vol, 7-day return and 90-day drawdown from high has R^2 >= 0.60 in 2018-02 .. 2020, 2021-2023 and 2024-2026H1 (HO reported). Contemporaneous and descriptive: not a forecast.
- **H0 / H1.** R^2 <= 0.50 / R^2 >= 0.60 with 30-day block-bootstrap lb90 > 0.50 in each era. Contradicts iff ub90 < 0.60 in an era.
- **Data.** Lake alt_series alternative_me (3,265 days; known 01:00 UTC); cotx/raw BTC-USD.
- **Comparator.** desk/news.py fear_greed (R-NEWS-7: 'not a direction signal').
- **Prior.** Analyst 0.55: the index's published components are volatility, momentum and volume, dominance, social and search; the last two may not track price. 0.367, capped **0.260**. **Realistic power** 0.85.
- **Decision changed.** Print F&G as 'price-derived' in the regime and players read, or drop it from the snapshot (desk; the user's 'always state the regime' rule).
- **Null teaches.** F&G holds information beyond price; it may count as a players' read.

### 16. AUD-AI-STATE-F (AIREC, forward): when Claude names a state, is it the packet's?

- **Claim.** In sessions from 2027-01-01, when a decision reason names a market state the packet also prints (players.v2 words, the v0 cell, funding sign), the named state matches the packet's word for that symbol and session in >= 95 % of mentions.
- **H0 / H1.** Share <= 0.90 / >= 0.95 with session-cluster lb95 > 0.90; read at 180 sessions or on 2027-02-15. Contradicts iff ub95 < 0.95.
- **PS-1(d).** A frozen synonym table, scored on synthetic reasons.
- **Prior.** Analyst 0.60 -> 0.40, capped **0.300**. **Realistic power** 0.70 (mentions per session unknown; the premise counts them on forward sessions only).
- **Decision changed.** A state-token validator in the harness (user).
- **Null teaches.** The packet should carry fixed state tokens.

### 17-20. The later reads and the carry measurement

- **MEC-RELGAP-ETF-L (RELGAP, IP-1).** The parent's statistic, frozen at its run, on the 24 scheduled CPI / NFP mornings of 2027 (IVV / QQQ / DIA / IWM): Q > 1.0 with lb95 > 1.0. Read on or after 2028-01-05; registered before 2027 data. Needs the daily ETF refresh (data gap 2). Prior **0.260** (analyst 0.55); power 0.35.
- **MEC-TFPERP-DISC-L (TFALLOW).** The parent's statistic on QQQ / QQQUSDT over 2027-01-04 .. 06-25; read on or after 2027-07-06. Register before 2027-01-01 00:00 UTC (the perp trades from then); if later, disclose the unread first hours. Needs the ext QQQ 1h refresh (data gap 2). Prior **0.260** (analyst 0.55); power 0.75 with the data.
- **MEC-REL0830-ES-L (RELGAP).** The parent's statistic on the 12 CPI / NFP releases of 2027-01 .. 06; read on or after 2027-07-06; register before 2027-01-03 23:00 UTC (the first 2027 ES session). Needs the ES / NQ 1h refresh. Prior **0.260** (analyst 0.80); power 0.75 with the data.
- **MEC-CMEPERP-CARRY (FUTCARRY primary).** Holding long BTC through the CME front month costs more than through the perp: over non-roll days (D-CME-ROLL), mean of (-d ln(F / S)) minus the perp funding a long paid that day, annualised, > +2 %/yr with month-cluster lb90 > 0, in 2020-04 .. 2022 and 2023 .. 2025H1 (HO to 2026-09-27, where the 5m spot leg ends). S is Bybit BTCUSDT at the matched settle minute; Deribit perp funding is an arm. Comparators: PAYMENT-SCAN (quarterly basis vs cash), POSFAC, DBTFUND. Prior **0.260** (analyst 0.45); power 0.40. **Break-even, honestly:** 2 %/yr over a 10-day trend hold is about 0.05 % of notional, about 0.01 R per trade at a 5 % stop; it matters only for a capital-scale server package. Decision: venue for a server-package crypto trend sleeve (perps vs CME futures) (user). Null teaches: venue choice rests on fees, margin and access.

## 7. Exact checks (no prior; registered as descriptive D-ids)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-AIREC-COUNT** | AIREC | How fast do the decision-layer reads accrue, and is every session pinned? | Sessions per day, candidates per session, engine-blocked share by reason, takes per week, closed AI trades; projected read dates of H-AI1 / H-AI2 at the current rate; decision files without model_id or prompt / packet version (31 of 190 lack a model id: 2026-11-07, 11-20, 11-25..27, 12-13..19) and why (fallback sessions, logging gap). Counts only; no outcome | data/sessions, data/exec, scorecard inputs | the packet v2 switch (queue 12f) and principle 8's pin (user) |
| 2 | **D-AI-BLOCK-F** | AIREC | Forward: do Claude's reasons for engine-blocked candidates name the engine's block, and is no unblocked candidate called blocked? | Exact category match between candidates.json block fields and reasons, sessions from 2027-01-01; reported weekly | data/sessions (forward) | harness checks (user) |
| 3 | **D-DESK-V0CELL** | AIREC / FEEDQA | Does every printed v0 cell equal a recompute? | Replay desk.xs.regime_cells at each of the 820 snapshot as-of times (a deterministic tool, so history is fine); forward from 2027-01-01, the cell named in the desk's cycle notes against tape.json / xs.json | research/desk/<date>/, lake | the 'always state the regime' read-out (desk) |
| 4 | **D-OPTHIST-QA** | FEEDQA | Is the irreplaceable option history intact before its off-disk copy? | Per month: missing hours (8,758-8,783 per full year seen), duplicate (instrument, hour), last_ts inside its hour, mark / index positivity and continuity, iv range, expiry >= hour, cp in {C, P}, strike grids, last_index against Deribit perp 1h closes, ETH 2024 (984 hours) and the partial 2026-12; re-hash against the IDEATION-13 manifest (sha ceeae401...). **Read-only; nothing under data/research/options* or deribit_ticks is written, moved or deleted** | options, options_eth (listing hashes fead469dd7982f35 / 18bfad983e3cce48) | the HF copy (data gap 10) |
| 5 | **D-ALTSERIES-PIT** | FEEDQA | Are the alt series point in time? | For each source: known_ts rule (F&G event + 1 h: is alternative.me's day value really out by 01:00 UTC?; stablecoins + 24 h; DVOL / funding + 1 h), duplicate keys (8 / 9 / 1,182 / 25,975) explained by vintage and pit_quality, Lake.read_asof's pick on duplicates, FRED projection rows dated after today (GDPPOT 340, NROU 288) and which readers could see them, which FRED series are latest-vintage only | lake alt_series, storage.read_asof | readers' PIT flags (desk) |
| 6 | **D-COTX-QA** | FEEDQA | Are the 57 cotx/raw markets clean? | Adjusted vs raw (TFLONG), stale-close runs, OHLC inconsistencies, roll jumps beyond k sigma, decimal errors (FUTPANEL's 2001 close), the yfinance futures convention break of 2025-07 (WKCARRY), zero-volume days (BTC_F 3 / 6) | cotx/raw | V11 / FUT inputs before a server package (user) |
| 7 | **D-COT-ASOF** | FEEDQA | Does any reader use the COT report date as the known date? | Report date (Tuesday) against release (Friday 15:30 ET) in the raw sets and the derived `known` column; grep readers (cotrisk, cotx, desk) | data/raw/cftc, data/cftc | a 3-day look-ahead flag (desk) |
| 8 | **D-LATER-FEEDS** | FEEDQA | Which 2027 reads will find no data? | For each of the 205 reads due in 2027 and 14 in 2028: producer, last refresh, whether a refresh is a download (the user's decision); the 19 blocked ids (H-SENTLLM-1..3, H-XT-5..7, H-XG-17..19, H-WMN-15, H-TRT-JMP-L, H-AUD-LQ3-DECAY-L, REP-WICK-TF-X-L, REP-RV4-TF-X-L, H-AUD-TONE-LLM-L, AUD-SIG-YOUNG-L, AUD-D2-TAIL-L, OSA-FPHI-BN-L, REP-MRASIG-BN-L), 47 with feed none, and the eq/klines 1h stop at 2026-12-01 | research/ledger, data paths | one list of data decisions for the user |
| 9 | **D-RELCAL** | RELGAP / FOMCX | Do the calendars match the data? | events.parquet against NYSE days (CPI 35 / 30 / 11 / 6, NFP 35 / 29 / 10 / 6, FOMC 39 / 28 / 8 / 4), the October 2025 shutdown (CPI 2025-10-24, the cancelled release, NFP 2025-11-20 / 12-16), holiday releases (1 CPI, 3 NFP), DST, schedule_known_ts; RB: TFLONG's G by era and D2GATE's matching | events.parquet, cotx, ext 1h | RELGAP / FOMCX premise |
| 10 | **D-TFPERP-ALIGN** | TFALLOW | Are perp and ETF clocks aligned? | Perp 1h stamps vs ET (DST), the last bar before 09:30, raw vs adjusted ETF prices (D-ETFOPEN-QA), holidays, half-days, the eq/klines vs lake overlap (IWM / TLT from 11-05), per-symbol day counts | lake, eq/klines, ext, cotx | TFALLOW premise |
| 11 | **D-CRYEQ-CAP** | CRYEQ | What would including stock perps in the crypto stress cluster block? | Replay on the 2026 desk candidates and a WS16-on-TradFi replay: entries blocked, positions affected, by session | data/sessions candidates, lake | the cluster cap scope (user) |
| 12 | **D-SECT-VINTAGE** | REDATA | How much of the sector map is hindsight? | Coins labelled per era (30 / 44 / 69 / 70), first-listing dates vs label dates, sectors stable by construction, the 92 unmapped symbols (D-SECT-3) | sectors.yaml, bn1h | REP-SECT-BN premise |
| 13 | **D-WICK-PATH** | REDATA | Are the intrabar bars clean? | BTC 5m and ETH 1m gaps, duplicates, alignment with lake 1h closes, the house sigma path at each origin; RB: H-MEC-WICK's arm counts | lake 5m / 1m / 1h | MEC-WICK-XR premise |
| 14 | **D-CME-ROLL** | FUTCARRY | When does the continuous CME series roll, and which minute is its close? | Jumps in ln(F / S) at candidate settle minutes (Bybit 5m), volume shifts, the last-Friday expiry rule; the zero-volume days | BTC_F, lake 5m | MEC-CMEPERP-CARRY premise |
| 15 | **D-FUT-NEFF** | FUTCARRY | How many independent bets does the FUT sleeve hold by era? | Eigenvalue effective number of the 40 instruments' vol-scaled returns and of class P&Ls, 2000-2012 / 2013-2025H1 / HO, split by VIX term-structure state (VIX / VIX3M > 1, from 2006-07); descriptive | inst_net_V0, IDX_VIX / VIX3M | book-level DSR N and drawdown planning (user) |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, 2-3 at a time)

**No job may run from 2026-12-30 20:30 UTC to 2027-01-01 02:00 UTC** (queue 13, the BiG360 scanner window). At 11:32 UTC three light slots were busy (BOOKXR, KILLSCALE + RISKDEC, this round), with about 2.4 GB free RAM and 26.3 GB free disk.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **AIREC**: premise (tokenizer, normalisation, synonym table and chance-match rate on synthetic reasons only; D-AIREC-COUNT); register AUD-AI-CITE-F, AUD-AI-STATE-F, D-AI-BLOCK-F | **before 20:30 UTC today** | light, `--mb 600`; under 1 h | forward from 2027-01-01 00:00 UTC; if it slips, the read starts at the first session after registration |
| 2 | **RELGAP**: D-RELCAL premise; register the three historical ids and **MEC-RELGAP-ETF-L, MEC-REL0830-ES-L**; run | registrations before 2027-01-03 23:00 UTC; run today if a slot frees and it can end by 20:30, else after 01-01 02:00 | light, `--mb 800`; about 1.5 h | bn1h streamed per symbol; daily files small |
| 3 | **FOMCX**: premise (O6F rows, D2GATE matching); register; run | next free slot | light, `--mb 1000`; about 1.5 h | reads o6fomc/days_* only; the option history is not opened |
| 4 | **TFALLOW**: D-TFPERP-ALIGN premise; register **MEC-TFPERP-DISC-L before 2027-01-01 00:00 UTC** if possible; run | today if it fits, else after the window | light, `--mb 800`; about 1 h | |
| 5 | **CRYEQ** (MEC-CRYEQ-STRESS, MEC-TFPERP-WKBTC, D-CRYEQ-CAP) | after the window unless a slot is free | light, `--mb 800`; about 1 h | |
| 6 | **REDATA** (REP-SECT-BN, MEC-WICK-XR, D-SECT-VINTAGE, D-WICK-PATH) | after the window | light, `--mb 1200`; about 2 h | 5m / 1m files read per year; pair correlations per origin |
| 7 | **FEEDQA** (AUD-DVOL-LABEL, MEC-FNG-PRICE, D-OPTHIST-QA, D-ALTSERIES-PIT, D-COTX-QA, D-COT-ASOF, D-LATER-FEEDS) | after the window; D-LATER-FEEDS can run any time (git and file metadata only) | light, `--mb 800`; about 1.5 h | the option QA reads one month at a time (the FRED concat touched 785 MB in this pilot: read per series) |
| 8 | **FUTCARRY** (D-CME-ROLL, D-FUT-NEFF, MEC-CMEPERP-CARRY) | after the window | light, `--mb 800`; about 1 h | |

If registrations slip past 20:30 UTC, register the 2027 reads between 2027-01-01 02:00 and 01-03 and disclose the first hours of January data as unread (AIREC's read then starts at the first session after registration).

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Disk** (queue 000; 26.3 GB free today; the 20 GB floor about 2027-01-13; HF_TOKEN or the lake_backup purge) | frees 18-40 GB | every 2027 read | **high** |
| 2 | **ext 1h and daily refresh through 2027** (ES, NQ, IVV, QQQ; yfinance keeps 730 days of 1h) | about 5-10 MB a month | MEC-REL0830-ES-L, MEC-TFPERP-DISC-L, MEC-RELGAP-ETF-L, REP-ONGAP-ETF-L | medium: append, never overwrite (yfinance serves only the last 730 days of 1h, so the 2024-08 .. 2025-01 bars on disk cannot be fetched again) |
| 3 | **eq/klines 1h refresh for the 317 TradFi perps** (stopped 2026-12-01; the lake holds 30) | about 50 MB | IWM / TLT arms, any per-symbol TradFi read | low-medium |
| 4 | **FOMC calendar before 2017 and CPI / NFP before 2020** (federalreserve.gov, BLS schedules) | KB | RELGAP and FOMCX on 2000-2016 (about 130 FOMC days, 400 release mornings): power about 0.4 -> 0.8 | medium |
| 5 | **Earnings history and a calendar past 2027-01-15** for the stock perps | small | an earnings-gap rule before stops are held through earnings on the first live stock entry | medium |
| 6 | **Second-month futures** (CL, NG, GC, ZN ...) | small-medium | carry / term structure as risk (DATA R83) | low-medium |
| 7 | **Foreign short rates** (AUD, JPY, GBP, CAD, CHF) | KB | FX carry crash risk in the FUT sleeve (DATA R82) | low |
| 8 | **CME BTC contract-level data** (by expiry) | small | an exact MEC-CMEPERP-CARRY instead of the continuous-series proxy | low |
| 9 | **Binance 1m, bn1h and Binance funding refreshes** (carried; D-LATER-FEEDS lists them with the other blocked reads) | small | AUD-D2-TAIL-L, REP-MRASIG-BN-L, OSA-FPHI-BN-L | medium |
| 10 | **Off-disk backup of the option history** (carried; D-OPTHIST-QA first) | about 0.7 GB | protects irreplaceable data | **high** (unchanged) |

## 10. Below the cut (kept for later rounds)

- A TradFi release rule (flatten or widen before CPI / NFP mornings; D2 scope for TradFi perps): only after RELGAP and FOMCX and the user's choice.
- Stock perps in the crypto stress cluster: only after MEC-CRYEQ-STRESS, MEC-TFPERP-WKBTC and D-CRYEQ-CAP.
- A citation / state validator in the decision harness: only after AUD-AI-CITE-F / AUD-AI-STATE-F, and as a new harness version.
- RELGAP / FOMCX on 2000-2016: only with data gap 4.
- An earnings-gap rule for stock perps: only with data gap 5.

## 11. Caveats

- **Survival here licenses allowance sizes, gate scopes, cluster membership and labels, not edges.**
- **The release and FOMC samples are small.** 28-70 events per era; the realistic powers (0.3-0.5 for the cross-regime ids) mean inconclusive is a likely outcome. Data gap 4 would roughly double the samples.
- **Seven ids are not cross-regime:** TradFi intraday starts 2024-08, the perps 2026-05, and the AI audits are forward only. Their passes are provisional until the 2027 reads.
- **AIREC reads the LLM's text, not its results.** It complies with principle 1 because it is forward only and scores traceability, never P&L or skill.
- **REP-IEV-CPI reads O6F's derived daily rows.** If the premise finds a CPI day missing from days_BTC, it must rebuild from O6F's frozen builder, which reads the option history read-only.
- **BTC-USD's UTC day is a proxy for BTC's US-session day before 2020-04** (CRYEQ); the exact-alignment arm from 2020-04 is reported beside it.
- **Sector labels are 2026 assignments** (REDATA); D-SECT-VINTAGE measures the hindsight.

## 12. Raw idea index (86)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | FOMC afternoons on ES / NQ (crypto D2 tail replicated) | KEEP | REP-D2FOMC-ES |
| R02 | CPI / NFP mornings in the ETF overnight gap | KEEP | MEC-RELGAP-ETF |
| R03 | equities in BTC stress, three eras | KEEP | MEC-CRYEQ-STRESS |
| R04 | D2's crypto release-hour premise by era | KEEP | AUD-D2-RELHR |
| R05 | numbers in Claude's reasons traceable to the packet (forward) | KEEP | AUD-AI-CITE-F |
| R06 | the 08:30 bar on index futures | KEEP | MEC-REL0830-ES |
| R07 | FOMC days on equity ETFs | KEEP | MEC-FOMCDAY-ETF |
| R08 | weekend stock perps' beta to BTC | KEEP | MEC-TFPERP-WKBTC |
| R09 | sector labels on five years of Binance | KEEP | REP-SECT-BN |
| R10 | the option term structure's CPI bump | KEEP | REP-IEV-CPI |
| R11 | perp overnight discovery of the ETF gap | KEEP | MEC-TFPERP-DISC |
| R12 | stop-level wick excess on BTC 5m 2020-2026 | KEEP | MEC-WICK-XR |
| R13 | trailing G as the allowance estimator | KEEP | OSA-GTRAIL-ETF |
| R14 | the tape's implied-vol word vs the surface | KEEP | AUD-DVOL-LABEL |
| R15 | Fear & Greed as BTC's price path | KEEP | MEC-FNG-PRICE |
| R16 | named states in Claude's reasons match the packet (forward) | KEEP | AUD-AI-STATE-F |
| R17 | release mornings in 2027 | KEEP | MEC-RELGAP-ETF-L |
| R18 | perp discovery in 2027 H1 | KEEP | MEC-TFPERP-DISC-L |
| R19 | CME basis vs perp funding as a holding cost | KEEP | MEC-CMEPERP-CARRY |
| R20 | the 08:30 bar in 2027 H1 | KEEP | MEC-REL0830-ES-L |
| R21-R35 | decision-record counts and pins; engine-block reasons (forward); printed v0 cell; option-history QA; alt-series PIT; cotx QA; COT as-of; forward-read producers; release calendars; perp / ETF alignment; cluster-cap replay with stock perps; sector-label vintage; intrabar path QA; CME roll; FUT effective bets | D | D-AIREC-COUNT, D-AI-BLOCK-F, D-DESK-V0CELL, D-OPTHIST-QA, D-ALTSERIES-PIT, D-COTX-QA, D-COT-ASOF, D-LATER-FEEDS, D-RELCAL, D-TFPERP-ALIGN, D-CRYEQ-CAP, D-SECT-VINTAGE, D-WICK-PATH, D-CME-ROLL, D-FUT-NEFF |
| R36 | TLT / GLD release-morning arms | VAR | MEC-RELGAP-ETF |
| R37 | CPI-only and NFP-only splits | VAR | RELGAP arms |
| R38 | the bar after the release | VAR | MEC-REL0830-ES |
| R39 | IWM / TLT perps, weekends, holidays | VAR | MEC-TFPERP-DISC |
| R40 | ETH and NFP arms of the implied bump | VAR | REP-IEV-CPI |
| R41 | ETH 1m wick arm | VAR | MEC-WICK-XR |
| R42 | IVV / IWM / ETH / -2 sigma stress arms | VAR | MEC-CRYEQ-STRESS |
| R43 | 126 / 504-day G windows | VAR | OSA-GTRAIL-ETF |
| R44 | press-conference bar alone | VAR | REP-D2FOMC-ES |
| R45 | FOMC on ES in 2027 H1 (optional IP-1 read) | VAR | REP-D2FOMC-ES |
| R46 | VIX term-structure state split | VAR | D-FUT-NEFF |
| R47 | crypto FOMC statement bar | VAR | AUD-D2-RELHR |
| R48 | stable-by-construction sectors | VAR | REP-SECT-BN |
| R49 | O6F FOMC bump by era | DUP | H-O6F-1a |
| R50 | realised crypto FOMC-day variance | DUP | O6F (seen) |
| R51 | crypto post-release tail | DUP | AUD-D2-TAIL, -L |
| R52 | per-coin 1h tails, clean filler | DUP | H-REP-TAILX-BN-L |
| R53 | sector audit in 2027 on Bybit | DUP | H-AUD-SECT-L |
| R54 | minute wicks on mark data | DUP | REP-WICK-1M, H-MEC-WICK |
| R55 | FUT class / correlation caps | DUP | H-FUTTAIL-1..3 |
| R56 | futures roll effects | DUP | D-FUT-ROLL |
| R57 | variance risk premium by era | DUP | VOLS, PAYMENT-SCAN |
| R58 | Claude's performance; avoid rules forward | DUP | H-AI1, H-AI2, H-DCAL-1 |
| R59 | cross-venue funding / basis pairs | DUP | XFUND, XVBASIS |
| R60 | ETF Monday / commodity reopen gaps | DUP | MEC-WKGAP-ETF, REP-SUNGAP-FUT |
| R61 | TradFi pre-market / open-hour perp traits | DUP | TRT-TFPREMKT, TRT-TFGAP |
| R62 | late-trend reversal share by era | LOW | FUT-TAIL caps failed |
| R63 | Treasury futures vol vs duration | LOW | identity |
| R64 | options weekend weighting vs R-VOL-1 | LOW | multiplier confirmed |
| R65 | 'OI rising with price' vs taker flow | LOW | tied to price |
| R66 | H-CORR-1 HAR-z on Binance | LOW | no consumer |
| R67 | stablecoin supply as flow | LOW | no decision |
| R68 | ex-dividend drops on stock perps | LOW | 0.3 % a quarter |
| R69 | CME gap fill | EXH | E1 clock rules |
| R70 | VIX-TS / VVIX / SKEW as crypto conditioners | EXH | incremental conditioners |
| R71 | DVOL / ATM IV as a realised-vol forecast | EXH | SURF |
| R72 | CPI straddles / event premium | EXH | option monetisation |
| R73 | F&G / stablecoins as return forecasts | EXH | X beyond Y |
| R74 | VIX-state sizing of the FUT sleeve | EXH | VOLMON |
| R75 | cash-hour trait on more 2021-22 units | POW | by1h starts 2024-07 |
| R76 | halving / ETF-approval events | POW | 3 / 5 events |
| R77 | per-ETF release-sensitivity trait | POW | n 8 |
| R78 | FOMC on ETFs in 2027 alone | POW | 8 meetings |
| R79 | BTC stress days in 2027 H1 alone | POW | about 8 |
| R80 | earnings gaps on stock perps | DATA | gap 5 |
| R81 | gold-token weekend discovery vs GC | DATA | no GC intraday |
| R82 | FX carry crash risk | DATA | gap 7 |
| R83 | commodity term-structure carry | DATA | gap 6 |
| R84 | releases before 2017 / 2020 | DATA | gap 4 |
| R85 | stock-perp funding run-rate vs realised | SEEN | FUNDDECAY TradFi arm |
| R86 | re-tests of 12-29 / 12-30 inconclusives on 0-10 extra days | CLOSED | section 4 |
