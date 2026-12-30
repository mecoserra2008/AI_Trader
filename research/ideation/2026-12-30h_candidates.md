# IDEATION-19 2026-12-30h: rates, dollar and gold shocks as crypto stress days, the state behind the up-side coupling, the house HAR on coins no test has seen, the stop-cap truth on the desk's wider universe, clusters against sector labels, US releases in BTC option prices, the FOMC window's last half hour, and three later reads to register before 2027 data (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the fifth round priced under charter v4. Section 7 lists 12 exact checks (D-ids) that need no prior. **Every programme here starts after 2027-01-01 02:00 UTC** (the BiG360 scanner window runs 2026-12-30 20:30 .. 2027-01-01 02:00); three later reads must be registered before the first 2027 data they read (section 8).

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - the charter v4 paragraph of research/PIPELINE.md and research/reports/meta4_2026-12-30.md, as applied by IDEATION-18 (research/ideation/2026-12-30g_candidates.md, 79b23ce), whose structure and CSV columns this file follows;
  - research/PIPELINE.md at origin 6dd9580: the running table (EDGE18, DESKNUM part 2, this round), queue 0a-13, the forward-reads paragraph and the full 'Done recently' list through STOPBN;
  - today's results through their bearing sections: research/reports/{discx, relfut, d2scope, cryup, dchk18, desknum, signat, stopbn}_2026-12-30.md. EDGE18 (MNT-WICKFADE-BTC) and DESKNUM part 2 (AUD-SRZ-HOLD-BN) were still running when this screen was done; EDGE18 finished at 16:15 UTC (contradicts in both segments: gross +2 to +5 bp against a 7.5 bp fee), read only at commit time and changing nothing here; nothing below touches wick fades or the SRZ hold probability;
  - research/hypotheses.yaml at origin 6dd9580 (2,892 top-level ids), research/hypotheses_pending and research/ledger/forward_reads.yaml. Every id and programme name below was checked against the registry, the pending blocks, PIPELINE, the ledger and the ideation files of rounds 1-18: none collides. The registry was also searched by topic (risk reversal, expiry variance, range estimators, PCA, hierarchical clustering, censoring, COT crowding, funding phi by venue, implied event variance) to route duplicates (section 5).
  - src/ai_trader/tools/market_state.py (the house HAR behind `har_sigma_day`: log-HAR on daily RV from 1h bars, at least 31 days, a 60-day short fit flagged `har_short_fit`, else `har_unavailable`).
- **Data hashes** (sha256[:16], computed by the pilot): cotx/raw BTC-USD fd6eaaa5d6e285b5, ZT_F 0fcf4b0ac6003853, ZN_F 73c8b8aab6bb8791, TLT e6ec2ff331b348ec, GC_F 3c9b35f5a97bc9bb, DX-Y.NYB a9befc1e26737cdd, UUP a1e861798b85739f, BTC_F e0276e143b7920ed; data/research/news/events/events.parquet 6133404fe9cba040. QQQ, bn1h, by1h, the option history and the Bybit 5m file are hashed by each premise (paths unchanged since IDEATION-17 / CRYUP / SIGNAT / STOPBN).
- **Light pilot.** Three scripts ran under the governor (`--mb 800 --slots light --threads 1 --name ideation19`), rc 0 on their final runs, each under three minutes. They returned file ranges and hashes; **conditioner counts** (days on which ZT_F, ZN_F, TLT, GC_F, DX-Y.NYB or UUP moved beyond +-1.5 trailing sd, on BTC-USD days; BTC up- and down-stress days split by the trailing 60-day BTC-QQQ correlation known the day before); coverage counts (bn1h and by1h units with >= 2,000 bars per era, by1h units absent from bn1h, bn1h units with open interest; Bybit 5m symbols and FOMC days with every 5m bar from +60 to +120 min; option-history days with >= 20 trades in the next-day expiry before 08:00 UTC, on CPI / NFP days and overall; futures files with daily data since 2006); the release / FOMC calendar per era; desk snapshot slots per day with a fresh xs v3 line; the D-KNOWNTS-IMPACT id lists. **No outcome of any candidate was computed:** no BTC, QQQ or futures return on a conditioning day, no D, QLIKE, cap, MAE quantile, implied variance, cluster, correlation Delta, variance ratio or carry.
  - Pilot notes (disclosed): two registry text searches started with a bare `python` hung on the Windows store stub and were killed before reading anything; pilot B's first run stopped on a syntax error (a backslash mangled in the heredoc) before reading data; pilot C's first run stopped on a timestamp dtype error after computing the conditioner counts, and the rerun recomputed them identically. All three final runs were under the governor. Scratch copies of the registry and PIPELINE were written under scratch names (hy.yaml, pl.md, grep_reg.py) that may already have existed from an earlier session; they are copies of git-tracked files and nothing in the repository was affected.
- **Seen before writing (disclosed):** every verdict and number in the eight reports above, in particular: MEC-RELDAY-ZN (RR 2.0 / 3.6, HO 0.81) and its ZT-alone FOMC arm (1.94 / 2.60 / 2.60 / GAP 3.86 / HO 1.00); REP-D2FOMC-BN1H (15:00 ET bar 2.17x IS; 16:00 bar 1.49x IS, 0.94 HO) and D2GATE's 1m bin at +90 .. +120 (about 1.2x, 2023+); MEC-CRYEQ-UP (D_up 0.057 / 0.303 / 0.217, HO 0.10; ordinary-day D_up +0.03 .. +0.05; the Forbes-Rigobon companion correlations on up-stress days); MEC-STOPCAP-BN (era-end caps 4.74 / 4.88 / 4.44 / HO 4.90; **6-sigma truth q90 4.45 / 4.31 / 4.53 / 4.06 on Binance and 4.30 / 4.28 on Bybit**; floors 0.25 / 0.5 arms); OSA-SIG1D-NATIVE and its arms (**house HAR-1d beat the corrected house by 6-19 % QLIKE on bn1h in every era**; c* 1.30 / 1.40 / 1.48 / 1.51); AUD-FPRED-SNAP's horizon arms (R 0.20-0.31 within 1 h, 0.94-1.10 beyond 4 h, 1.17-1.38 in the first slot); AUD-XSREL-4H (12-21 .. 12-24 printed no fresh v3 line); D-KNOWNTS-IMPACT (16 code-confirmed alt-series readers); D-SECT-AI ('ai' ranks 6th-12th of 12); D-RL8-REREAD; REP-TFDISC-ES and MEC-NQDISC-NVDA. Where a candidate's target or its neighbour was seen, the candidate moves to data the earlier test did not read, or becomes a 2027 read, and says so.
- Files: this report and `research/ideation/2026-12-30h_top20.csv` (IDEATION-18's columns; `judged_power` is the realistic power from the pilot counts, section 2; `before_2030_utc` states the launch window).

## 0. Summary

- **Raw ideas screened: 77.** 18 are specified candidates (section 6). 12 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 18) | 18 |
| D | exact check: a premise, replay, count or census (section 7) | 12 |
| VAR | folded into a kept candidate as an arm | 13 |
| DUP | registered id, finished programme, forward read or quantified D-check | 12 |
| LOW | no decision would use the answer | 4 |
| COST | cost break-even unreachable at our fees | 3 |
| POW | underpowered on the data on disk | 4 |
| DATA | needs a download first (section 9) | 5 |
| EXH | on the exhausted list | 2 |
| SEEN | its target or its data were already seen | 4 |

- **Nine programmes plus a check bundle**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-18). None may run before 2027-01-01 02:00 UTC.

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | start |
|---|---|---|---|---|---|---|---|---|
| 1 | **XCOUP**: 2-year-yield up-shocks, dollar up-shocks and gold stress days as crypto stress days (CRYEQ's asymmetry form, 2018-25H1, three eras) | MEC-RATESHOCK-CRY | 0.260 | 3 (+1 D) | 0.72 | 0.31 | **0.60** | 01-01 02:00 (first slot) |
| 2 | **SIGHAR**: the house HAR-1d against the corrected house on 534 Bybit coins SIGNAT never read, a coin-age factor, a 2027 read | OSA-HAR1D-BYNEW | 0.200 | 3 (+1 D) | 0.60 | 0.26 | **0.43** | after 01-01 02:00 (the -L read registered before any bn1h refresh) |
| 3 | **CAPTRUE**: the 6-sigma stop truth on the desk's wider universe (Bybit-only coins) and a shadow-truth cap rule against the as-coded and pinned caps | MEC-STOPTRUTH-BYNEW | 0.260 | 2 (+1 D) | 0.46 | 0.23 | **0.41** | after 01-01 02:00 |
| 4 | **CLUSTR**: point-in-time hierarchical clusters against sector labels (crypto same-bet rule) and against asset classes (futures sleeve) | OSA-CLUS-SECT | 0.200 | 2 (+1 D) | 0.40 | 0.22 | **0.38** | after 01-01 02:00 |
| 5 | **CRYSTATE**: is the equity up-side coupling a trailing-correlation state (the 2018-20 absence)? | MEC-CRYEQ-UPSTATE | 0.260 | 1 | 0.26 | 0.10 | **0.37** | 01-01 02:00 (with XCOUP) |
| 6 | **OPTREL**: do BTC options price NFP and every CPI day (the D2 narrowing question, from the option side)? | MEC-IEV-NFP | 0.260 | 2 (+1 D) | 0.52 | 0.18 | **0.34** | after 01-01 02:00 |
| 7 | **D2FINE**: does the crypto FOMC excess end by +90 min? BTC 5m, 2020-26 | MEC-D2FOMC-5M | 0.260 | 1 (+1 D) | 0.26 | 0.10 | **0.25** | after 01-01 02:00 |
| 8 | **LATER19**: the front-end rates FOMC read and the predicted-funding horizon read on 2027 data | REP-FOMCZT-L | 0.260 | 2 | 0.29 | 0.09 | **0.16** | **register 01-01 02:00 .. 01-03** (before 01-04 and 01-27) |
| 9 | **EDGE19**: a funding-regime venue switch (CME vs perp) and a truth-level stop for spec A, priced as edges | OVL-VENUE-SWITCH | 0.030 | 2 (+1 D) | 0.06 | 0.02 | **0.10** | after 01-01 02:00 |
| - | **DCHK19**: the 16 alt-series readers re-run on write-time availability, the v3 loop gap census, the option history manifest, where `har_sigma_day` is printed, RULELIVE's daily-frame census | (D only) | - | 0 (+5 D) | - | - | - | after 01-01 02:00 |

- **What the screen found before any test:**
  1. **Crypto stress is never conditioned on rates, the dollar or gold.** CRYEQ / CRYUP measured equities only. The futures daily files give 2-year-yield up-shock days (ZT_F <= -1.5 trailing sd, on BTC days) 27 / 42 / 34 (2018-20 / 2021-22 / 2023-25H1; GAP 18, HO 8), dollar up-shocks (DX-Y >= +1.5) 49 / 49 / 34 (HO 10) and gold stress days (|GC| >= 1.5) 102 / 65 / 88 (HO 20). The Bybit TradFi perps the cluster rule must classify include TLT-like rate products, FX and gold (XAUUSDT): whether they belong with crypto in stress is open.
  2. **The up-side coupling's 2018-20 absence lines up with a correlation state the desk can know in advance.** Up-stress days with the trailing 60-day BTC-QQQ correlation >= 0.2 number 22 / 30 / 38 (2018-20 / 2021-22 / 2023-25H1) against 31 / 3 / 22 below it; that state held on 35 % of QQQ days in 2018-20 and 69-94 % since. A within-era contrast (2018-20 and 2023-25H1 carry both states) separates 'the regime changed' from 'the coupling is a state', and the state rule is cheap to print.
  3. **SIGNAT's best print was an arm on data it had already read.** The house HAR beat the corrected house in every bn1h era (seen). by1h holds **534 coins in 2024H2-26H1 and 344 in HO that are not in bn1h** (>= 2,000 bars), so the HAR question can be asked on units no test has read.
  4. **The stop-cap truth was measured on universe L only.** The desk trades about 160 coins; the 6-sigma truth (4.06-4.53 on 20-23 large coins, both venues, seen) has never been read on young Bybit-only listings, where tails are fatter. The same coins carry a shadow-truth cap rule STOPBN said would need its own registration.
  5. **BTC options cover every US release day since 2020.** The option history has >= 20 next-day-expiry trades before 08:00 UTC on 11-12 of 12 CPI and NFP days every year 2020-2026 (and on 317-366 days a year overall). REP-IEV-CPI read only the 24 CPI days inside O6F's FOMC windows; NFP was never read from the option side, and NFP is the release whose D2 membership is in question.
  6. **BTC 5m bars cover the FOMC +60 .. +120 window on 52 meetings** (6 / 8 / 8 / 8 / 8 / 8 / 6 in 2020-2026; BTCUSDT is the only symbol in the 5m file). 1h bars could not split +60 .. +90 from +90 .. +120 (D2SCOPE).
  7. **The xs v3 loop printed no fresh line for four days** (2026-12-21 .. 12-24: 0 of 192 slots; 44-48 of 48 on the days around them). No loop-health census exists across producers.
  8. **`har_sigma_day` is not in the desk snapshot JSON** (0 hits in the 12-29 00:09 slot's eight JSON files); it is computed in tools.market_state and enters the packet text and the 4h zones. Any switch of the printed daily sigma to HAR first needs to know where it is printed and how often it is unavailable (D-HARCARD).
- **Recommended first three after 01-01 02:00** (section 8): **LATER19** registration (minutes; before 2027-01-04 for the snapshot read and 2027-01-27 for the FOMC read), **XCOUP + CRYSTATE** (cotx daily, one light slot, under 1 h), **SIGHAR** (by1h streamed, about 1.5 h).
- **Expected yield, honestly.**
  - The 18 priors sum to **3.57** under v4. Weighted by the pilot's realistic power, they sum to **1.52**; apply META4's 1.4x single-id error to any one power.
  - Read it as **1-3 strict supports** among the measurement ids with power 0.45-0.65 (OSA-CLUS-SECT, MEC-STOPTRUTH-BYNEW, OSA-HAR1D-BYNEW, the XCOUP pair), **inconclusive as the modal outcome** for the 20-40-event ids, and three 2027 reads.
  - Kinds: mechanical 9 (one later read), own structural 6 (one later read), overlay 2, post hoc 1 (a later read). **A strict survival on a measurement kind is not an edge**: each licenses a cluster membership, a printed sigma, a cap prior, a same-bet clause, a gate window or a label. The two edge ideas are priced at 0.03.

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across, audit 0.30, own structural 0.20 | **No replication is claimed.** The only strict-survivor parents available (MEC-RELDAY-ZN, REP-D2FOMC-BN1H IS, REP-IEV-CPI IS) are either not strict in both segments or change metric or unit here, so every child is priced mechanical (0.26) or own structural (0.20). **Counter-readings disclosed:**<br>- MEC-IEV-CPI-ALL extends REP-IEV-CPI (in-sample support, holdout 2 days) to every CPI day with the same estimator; a replication reading would give min(0.60 / 1.5, 0.50) = 0.40. Kept at mechanical 0.26 because the parent is not a strict survivor and 24 of its days are the parent's.<br>- REP-FOMCZT-L promotes RELFUT's ZT-alone arm (seen) to a primary on new data; the prefix names the question, the kind is mechanical.<br>- AUD-FPRED-HOUR-L reads a pattern found in DESKNUM's arms; an audit reading would price it 0.30. Priced post hoc (0.03) because the horizon split was chosen after it was seen.<br>- No trait is kept: META4's 2 / 13 cross-regime trait base rate, and the per-coin ideas (stop truth per coin, band miss per coin) have 5-10 winners or about 590 overlapping rows per coin (POW). |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | OVL-VENUE-SWITCH (overlay, 0.03) and OVL-STOP44-WS16 (overlay whose level was chosen after STOPBN's truth was seen: post hoc reading, 0.03). Screened out by cost: funding-settlement capture with the late predicted rate, a BTC fade of rate shocks, release-day perp grids |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even in cluster, sigma, cap, clause, window or label units |
| IP-1 uses the premise pilot's power | Every judged power is a placeholder from section 2's counts; the premise restates it. Later reads: OSA-HAR1D-L (the by1h-new test is one regime), REP-FOMCZT-L (in-sample ZT arm seen; only new meetings can test it), AUD-FPRED-HOUR-L (one regime, seen pattern) |
| PS-1(d): null simulation of the registered metric with the real design | Per programme:<br>- **XCOUP / CRYSTATE**: CRYUP's shift null (random ordinary-day sets of the same size per era) gives the era's q95; a common-vol, zero-correlation null gives D = 0 (Forbes-Rigobon); for the state contrast, permuting the state label within era gives Delta = 0;<br>- **SIGHAR**: SIGNAT's lesson applies: the null is calibrated on the real design's day-level QLIKE dispersion (block bootstrap of input-only pseudo targets), not on Gaussian log errors;<br>- **CAPTRUE**: a simulated MAE law with a known q90 recovers the truth; the shadow-truth cap on a simulated stream converges to it; the as-coded cap's floor drift is reproduced (STOPBN PS-1(d));<br>- **CLUSTR**: random labels give Delta 0; a planted block structure is recovered by the clusters; the hindsight advantage of today's labels is stated (it favours the labels, so it is conservative for the clusters);<br>- **OPTREL**: event days drawn from their matched days give lev 0; an injected 0.3 log bump is recovered on 18-24 events;<br>- **D2FINE**: matched-day draws pass at most 5 %; injected RR 1.5 / 2 on 52 meetings;<br>- **EDGE19**: switch dates drawn at random with the rule's frequency give the switching cost alone (negative), so a positive saving cannot come from the switching mechanics |
| PS-1 premise step (RB-1 reproduction) | XCOUP / CRYSTATE reproduce CRYUP's D_up 0.057 / 0.303 / 0.217 and its thresholds from frozen code; SIGHAR reproduces SIGNAT's HAR arm (-0.199 / -0.200 / -0.173 / -0.256 vs native) on bn1h; CAPTRUE reproduces STOPBN's era-end caps and truth q90s; CLUSTR reproduces REDATA's REP-SECT-BN Delta; OPTREL reproduces REP-IEV-CPI's per-event lev on its 24 days; D2FINE reproduces D2SCOPE's BTC 15:00 ET bar from 5m aggregation; EDGE19 reproduces FUTCARRY's yearly carry differences |
| PS-1 proxy rule (b) | Named proxies: BTC-USD's UTC day against the futures settlement day (ZT / GC settle 13:00-13:30 CT, DX-Y at 17:00 ET; 20 of 24 hours overlap; arm: BTC at 16:00 ET from bn1h 2020-04+); the option trades' hourly VWAP-based ATM fit for 'the implied variance at 08:00 UTC' (O6F's estimator); Bybit by1h as the desk's wider universe (not the desk's exact 160) |
| TW-1 | Nothing is tuned on outcomes: shock threshold 1.5 sd and tail 1 sd (CRYUP), correlation state 0.2 with 60 days, k = 12 sectors / 6 classes, the HAR spec frozen from tools.market_state, the age cut 365 days with factors 1.50 / 1.33 from DESKXR's arms, the shadow cap's n0 50 and bounds [3.5, 5.0] are fixed here |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | No return claim among the measurement ids: `tier3a_eligible: false`. OVL-VENUE-SWITCH is a cost claim and could be tier3a only after a clean holdout pass net of every cost |
| Exhausted list | EXH: CME gap fill; option monetisation around CPI / FOMC (incl. a straddle over FOMC +60 .. +120) |
| Principle 1 | Nothing here reads LLM decisions. D-HARCARD reads packet text for where a number is printed, not what the model did with it |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| release / FOMC calendar | data/research/news/events/events.parquet (6133404fe9cba040) | kinds nfp 95, cpi 95, fomc 87, fomc_unscheduled 3, etf_reg 5, halving 3. Per era: 2020 CPI 12 / NFP 12 / FOMC 7; 2021-22 24 / 24 / 16; 2023-24H1 18 / 18 / 12; 2024H2-26H1 23 / 23 / 16; HO 6 / 6 / 4. **First 2027 events: NFP 01-08, CPI 01-13, FOMC 01-27** | OPTREL, D2FINE, LATER19 |
| futures / ETF daily | data/research/cotx/raw (29 futures files, 25 with data since 2006) | ZT_F 2000-06 .. 2026-12-22; ZN_F 2000-09; TLT 2002-07; GC_F 2000-08; DX-Y.NYB 1971; UUP 2007-03; BTC_F 2017-12-18 .. 2026-12-22 (2,268 rows). **On BTC-USD days, 2018-20 / 2021-22 / 2023-25H1 / GAP / HO: ZT_F <= -1.5 sd (2y yield up) 27 / 42 / 34 / 18 / 8; >= +1.5 51 / 25 / 36 / 14 / 5. ZN_F <= -1.5 47 / 43 / 43 / 15 / 7. TLT <= -1.5 51 / 37 / 44 / 14 / 10. DX-Y >= +1.5 49 / 49 / 34 / 16 / 10; <= -1.5 55 / 33 / 42 / 14 / 10. UUP >= +1.5 63 / 54 / 37 / 13 / 10. GC_F <= -1.5 50 / 33 / 40 / 15 / 12; >= +1.5 52 / 32 / 48 / 17 / 8** | XCOUP, CLUSTR (futures), LATER19, EDGE19 |
| BTC / QQQ daily, correlation state | cotx/raw BTC-USD, QQQ | **BTC up-stress days (>= +1.5 sd) on QQQ days with trailing 60-day BTC-QQQ correlation >= 0.2 / < 0.2: 22 / 31 (2018-20), 30 / 3 (2021-22), 38 / 22 (2023-25H1), 14 / 0 (GAP), 8 / 2 (HO). Down-stress days with correlation >= 0.2: 19 of 45, 43 of 45, 19 of 32, 22 of 22, 10 of 11. Share of QQQ days in the >= 0.2 state: 0.35 / 0.92 / 0.69 / 0.94 / 0.94** | MEC-CRYEQ-UPSTATE |
| Binance 1h perps | casclong/bn1h (180) | units with >= 2,000 bars 36 / 56 / 170 / 167 (2021-22 / 2023-24H1 / 2024H2-26H1 / HO); with open interest on > 90 % of bars 6 / 56 / 168 / 167 | CLUSTR, SIGHAR (RB-1), CAPTRUE (RB-1) |
| Bybit 1h perps | casclong/by1h (775) | units with >= 2,000 bars: 0 before 2024H2; **703 in 2024H2-26H1, 510 in HO; of these not in bn1h: 534 and 344** | SIGHAR, CAPTRUE (one regime: 2024H2-26) |
| Bybit 4h | casclong/by4h | present (premise counts warm units, signals and 6-sigma winners per segment) | CAPTRUE |
| Bybit 5m | lake bars bybit last 5m (7 yearly files) | **BTCUSDT only**, 682,771 bars; **FOMC days with every 5m bar from +60 to +120 min: 6 / 8 / 8 / 8 / 8 / 8 / 6 (2020 .. 2026)** | MEC-D2FOMC-5M |
| BTC options history | data/research/options (83 monthly files 2020-01 .. 2026-11, 250 MB; hourly trade aggregates per instrument: expiry, strike, cp, n, vwap, last_iv, mark, index) and options_eth (26 files 2024-11 ..) | **days with >= 20 next-day-expiry trades before 08:00 UTC: 337 / 365 / 365 / 365 / 366 / 365 / 317 (2020-2026); on CPI days 11 / 12 / 12 / 12 / 12 / 11 / 11 of 12 / 12 / 12 / 12 / 12 / 11 / 11, NFP the same** | OPTREL, D-OPTHIST-MANIFEST |
| O6F rows | data/research/o6fomc/days_BTC.parquet | 384 rows (FOMC windows only) | REP-IEV-CPI's 24 days; OPTREL builds rows for every day from the history |
| desk snapshots | research/desk/<date>/<hhmm>/ | slots per day 23-48 since 12-06; **fresh xs v3 line (age <= 120 min): 0 of 48 on each of 12-21, 12-22, 12-23, 12-24**; 44-48 of 48 on 12-20 and 12-25 .. 12-29. `har_sigma_day`: 0 hits in the 12-29 00:09 slot's JSON files | D-XSV3-GAP, D-HARCARD, AUD-FPRED-HOUR-L |
| known_ts census | data/research/cryup/d_knownts.json | 924 rows read the lake or alt series; 105 alt-series ids by text, **16 code-confirmed** (AUD-DVOL-LABEL, H-AN1, H-AN2, H-ED-1..4, H-F1, H-F3, H-F4, H-PAN6, H-S3, H-VC7, MEC-FNG-PRICE, REP-FCAP-DBT, REP-FREAD-DBT) | D-KNOWNTS-RERUN |
| CME BTC futures | cotx/raw BTC_F | daily 2017-12-18 .. 2026-12-22 (FUTCARRY's input) | OVL-VENUE-SWITCH |
| intraday rates futures, premium-index history, CME COT for BTC | none | - | DATA (section 9) |

## 3. Method

- **Generation.** Five directions, each walked against the data on disk, the done list and the exhausted list:
  1. follow-ups today's reports name: HAR vs the corrected house as a registered test (SIGNAT), a truth-tracking stop cap (STOPBN), the funding 'pred' horizon effect (DESKNUM), the up-side coupling's 2018-20 absence (CRYUP), the front end on FOMC days (RELFUT), the 16 alt-series readers' sensitivity to late known_ts (DCHK18), the xs v3 loop gap (DESKNUM), NFP's place in D2 (D2SCOPE / RELGAP);
  2. the user's standing priorities: macro modelling with PCA and clustering, cross-asset stress structure (rates, dollar, gold), options history (irreplaceable), trend (stop cap, venue), many model families with assumption checks;
  3. desk numbers that a pending decision would change (printed daily sigma, sector clause, cap prior, D2 window);
  4. crowd-vs-rule leads from the desk cards (the 12-30 challenge card's 'funding at p100 of its window, our side crowded / paying' on an open ENA long: routed to H-FUNDR-6, DUP);
  5. honest edge ideas priced at analyst / 3.
- **Screens, in order:** a decision uses the answer; novelty (registry, pending, ledger, rounds 1-18); the exhausted list; data actually on disk (pilot); power from pilot counts; seen data; cost break-even; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-18.
- **Realistic power** from the pilot's counts: asymmetry statistics with episode-cluster SEs scaled from CRYUP (SE of D about 0.065 at 50 days), QLIKE differences with SIGNAT's real half-widths (8-20 % per era, not its optimistic premise), ratio statistics with event-cluster SEs scaled from RELFUT / D2SCOPE, era-end quantiles with STOPBN's bootstrap widths; effects shrunk by a third (META3); joint power = product over segments.
- **Statistics (house rules):** log returns, vol-standardised by the instrument's trailing sd known the day before; asymmetry differences with episode-cluster bootstraps and a calibrated shift null; QLIKE with HAC day-cluster intervals; ratios of sums with event-cluster bootstraps and a GLM companion; Holm within a programme; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading.
- **Segments.** IS / HO split at 2026-07-01. XCOUP / CRYSTATE: 2018-20, 2021-22, 2023-25H1 (GAP and HO reported); SIGHAR / CAPTRUE on by1h: 2024H2-26H1 and HO only (one regime, disclosed); CLUSTR crypto: 2023-24H1 and 2024H2-26H1 (2021-22 with 36 units reported); CLUSTR futures 2006-15 and 2016-26H1; OPTREL 2021-22, 2023-24H1, 2024H2-26H1 (2020 an arm); D2FINE 2020-22, 2023-24H1, 2024H2-26H1.

## 4. What is on disk, what is closed, what is left

| direction | on disk | closed (DUP / done / exhausted) | left, and its form here |
|---|---|---|---|
| **cross-asset stress structure** | cotx daily since 2000; BTC-USD 2014 .. | equities on BTC stress days (CRYEQ, both sides: CRYUP); stress correlation estimators (STRESSCORR); co-stop ratios (COSTOPX); macro predictors of crypto returns (H-WS08-10, direction) | **MEC-RATESHOCK-CRY**, **MEC-DXYSHOCK-CRY**, **MEC-GOLDSTRESS-CRY** (conditioned on the TradFi side, measured on crypto); **MEC-CRYEQ-UPSTATE** |
| **printed daily sigma** | bn1h (read by SIGNAT), by1h (unread for this question) | native 1d print (SIGNAT: do not switch); HAR vs corrected house on bn1h (SIGNAT arm: seen); range inputs to HAR (H-VM3, H-VOLTF-4); implied vol beyond HAR (H-VCL4, H-WS08-22) | **OSA-HAR1D-BYNEW**, **OSA-SIGFAC-AGE**, **OSA-HAR1D-L**; D-HARCARD |
| **stop cap (queue 6)** | bn4h / by4h, lake | cap drift on Bybit (GATEAUD) and Binance (STOPBN), exit order (D-STOPCAP-ORDER), floors 0.25 / 0.5 (STOPBN arms; AUD-STOPCAP-F025-L), the truth on universe L (seen) | **MEC-STOPTRUTH-BYNEW**, **OSA-STOPCAP-SHADOW**; the edge form OVL-STOP44-WS16 |
| **clustering (macro modelling, same-bet rule)** | bn1h; futures daily | sector labels beyond btc_beta (REP-SECT-BN supports); 'ai' (D-SECT-AI: no robust neighbour); macro PCA adds skill (H-COTX-9); book is a few bets (H-PD1); effective bets of the futures sleeve (D-FUT-NEFF) | **OSA-CLUS-SECT**, **OSA-FUTCLUS-CAP** |
| **D2 window and releases** | bn1h, BTC 5m, option history | CPI / NFP / FOMC bars on crypto (RELGAP, D2SCOPE), FOMC on ES (FOMCX), release days on futures (RELFUT), NFP 2020 (PH-D2-NFP-2020), the window's cost (D-FOMCWIN-COST), option-implied FOMC (O6F), CPI in O6F windows (REP-IEV-CPI) | **MEC-IEV-NFP**, **MEC-IEV-CPI-ALL**, **MEC-D2FOMC-5M**; **REP-FOMCZT-L** |
| **desk numbers and data hygiene** | snapshots, d_knownts.json, rulelive outputs | xs band (AUD-XSREL-4H, -L), predicted funding (AUD-FPRED-SNAP), known_ts census (D-KNOWNTS-IMPACT), daily cells (D-RL8-REREAD) | **AUD-FPRED-HOUR-L**; D-KNOWNTS-RERUN, D-XSV3-GAP, D-RL1D-CENSUS, D-OPTHIST-MANIFEST |
| **edges at analyst / 3** | BTC_F, funding; spec A stream | venue cost by era (FUTCARRY, measured), wick fades (EDGE18: contradicts, 16:15 UTC), CME gap fill (EXH) | **OVL-VENUE-SWITCH**, **OVL-STOP44-WS16** |

## 5. Screening results

- **D (12):** section 7.
- **VAR (13):**
  1. Garman-Klass HAR-1d and the squared day return as target (SIGHAR arms);
  2. Bybit coins that are also in bn1h, and universe L only (SIGHAR);
  3. 5-sigma truth instead of 6, and the cohort selector (CAPTRUE);
  4. shadow-cap floor 0.05 / 0.25 and n0 25 / 100 (OSA-STOPCAP-SHADOW);
  5. ZN_F and TLT in place of ZT_F; yield-down shocks (MEC-RATESHOCK-CRY);
  6. UUP in place of DX-Y; ETH as the crypto leg (XCOUP);
  7. the down side's state contrast (MEC-CRYEQ-UPSTATE);
  8. correlation cuts 0.0 / 0.4 and a 120-day window (MEC-CRYEQ-UPSTATE);
  9. CPI and NFP pooled; the D+2 expiry (OPTREL);
  10. Ward linkage, k 8 / 16 and a 2,160 h window (OSA-CLUS-SECT);
  11. PCA explained-variance share and a k chosen by the gap statistic (OSA-FUTCLUS-CAP);
  12. the +120 .. +180 min placebo and the press-conference half hour (MEC-D2FOMC-5M);
  13. the first-slot-after-settlement read beside the horizon split (AUD-FPRED-HOUR-L).
- **DUP (12):** crowded funding predicts next-day vol (H-LEV5 / H-LEV6); COT crowding and against-crowd semivariance (H-COTR-1, -1a); expiry compression and release (H-NS2, H-STRANGE1-C14); range-based HAR inputs (H-VM3, H-VOLTF-4); walk-forward macro PCA (H-COTX-9); venue-specific funding phi (OSA-FPHI-BN-L running); implied vol beyond HAR (H-VCL4, H-WS08-22); de-risk when the trade's side pays extreme funding, the ENA crowd-vs-rule lead (H-FUNDR-6); convex trend with options (H-OPTX-4); the 25d risk reversal as a return predictor (H-WS08-9); open-interest build-up and next-day variance (H-LEV5 / CASCADE); the FOMC window's blocked-entry count (D-FOMCWIN-COST).
- **LOW (4):** a 2027 Monday-slope read (TFALLOW keeps the 1.1x Monday allowance whatever it shows); per-coin xs band miss (labels only; the band stays as printed); a monthly re-read of kill option (5) (cannot act before about 2027-11, D-KILL5-NOW); a fresh 'ai' re-map test (D-SECT-AI found no robust target; subsumed by OSA-CLUS-SECT).
- **COST (3):** funding-settlement capture using the predicted rate in the last hour (two taker legs about 11 bp against a typical 1-3 bp settlement); fading BTC on rate-shock days (direction, one day, round trip); perp grids on release days (adverse selection on the release bar is 2-5x).
- **POW (4):** 2027-only dollar-shock read (about 10 days); per-coin stop truth (5-10 winners per coin); single-stock open tiers on TradFi perps (one regime, a handful of symbols); FX release allowance on the 2026 holdout alone (12 releases).
- **DATA (5):** intraday rates futures for a rate-perp D2 window (RELFUT bearing 1); predicted-funding / premium-index history before 2026 for a cross-regime 'pred' read; pre-2017 FOMC and pre-2020 CPI / NFP calendars (carried); CFTC TFF positions in CME BTC futures (crypto COT positioning); spot-ETF flow history for the rise in the US-session variance share (XREGCRY).
- **EXH (2):** CME gap fill; option monetisation around CPI / FOMC (including a straddle over FOMC +60 .. +120).
- **SEEN (4):** ZT on FOMC days in sample (RELFUT arm: re-routed to REP-FOMCZT-L on 2027 meetings); HAR vs the corrected house on bn1h 2021-26 (SIGNAT arm: re-routed to by1h coins absent from bn1h); stop-truth stability on universe L (STOPBN descriptive: re-routed to Bybit-only coins); the up-side coupling by era (CRYUP: re-routed to a within-era state contrast).

## 6. Full specifications, top 18 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime | start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MEC-RATESHOCK-CRY | XCOUP | mechanical | 0.260 | 1.5 | 0.9 | 1 | 0.371 | 0.45 | yes (3 IS eras, pooled + no era contradicted) | after 01-01 02:00 |
| 2 | MEC-CRYEQ-UPSTATE | CRYSTATE | mechanical | 0.260 | 1.5 | 0.9 | 1 | 0.371 | 0.40 | yes (within-era, 2018-20 and 2023-25H1) | after 01-01 02:00 |
| 3 | MEC-STOPTRUTH-BYNEW | CAPTRUE | mechanical | 0.260 | 1.5 | 0.7 | 1 | 0.293 | 0.55 | no (2024H2-26H1 + HO; new units) | after 01-01 02:00 |
| 4 | OSA-HAR1D-BYNEW | SIGHAR | own structural vs alternative | 0.200 | 1.5 | 0.85 | 1 | 0.275 | 0.50 | no (2024H2-26H1 + HO; new units) | after 01-01 02:00 |
| 5 | OSA-CLUS-SECT | CLUSTR | own structural vs alternative | 0.200 | 1.5 | 0.85 | 1 | 0.275 | 0.65 | yes (2 IS eras) | after 01-01 02:00 |
| 6 | MEC-DXYSHOCK-CRY | XCOUP | mechanical | 0.260 | 1 | 0.9 | 1 | 0.254 | 0.45 | yes (3 IS eras) | after 01-01 02:00 |
| 7 | MEC-IEV-NFP | OPTREL | mechanical | 0.260 | 1.5 | 0.6 | 1 | 0.254 | 0.35 | yes (3 IS eras) | after 01-01 02:00 |
| 8 | MEC-D2FOMC-5M | D2FINE | mechanical | 0.260 | 1 | 0.9 | 1 | 0.254 | 0.40 | yes (3 IS eras) | after 01-01 02:00 |
| 9 | OSA-STOPCAP-SHADOW | CAPTRUE | own structural vs alternative | 0.200 | 1.5 | 0.7 | 1 | 0.230 | 0.45 | yes (Binance 3 eras + Bybit IS) | after 01-01 02:00 |
| 10 | OSA-FUTCLUS-CAP | CLUSTR | own structural vs alternative | 0.200 | 1 | 0.9 | 1 | 0.200 | 0.45 | yes (2006-15, 2016-26H1) | after 01-01 02:00 |
| 11 | MEC-GOLDSTRESS-CRY | XCOUP | mechanical | 0.200 | 1 | 0.9 | 1 | 0.200 | 0.40 | yes (3 IS eras) | after 01-01 02:00 |
| 12 | OSA-SIGFAC-AGE | SIGHAR | own structural vs alternative | 0.200 | 1 | 0.85 | 1 | 0.190 | 0.40 | partial (bn1h 2023-26 + by1h HO) | after 01-01 02:00 |
| 13 | MEC-IEV-CPI-ALL | OPTREL | mechanical | 0.260 | 1 | 0.6 | 1 | 0.176 | 0.35 | yes (3 IS eras) | after 01-01 02:00 |
| 14 | REP-FOMCZT-L | LATER19 | mechanical (later read) | 0.260 | 1 | 0.5 | 0.5 | 0.140 | 0.25 | yes (2027) | register before 2027-01-27 13:00 UTC; read 2028-01 |
| 15 | OSA-HAR1D-L | SIGHAR | own structural (later read) | 0.200 | 1 | 0.5 | 0.5 | 0.110 | 0.40 | yes (2027) | register before any bn1h refresh; read 2027-07 |
| 16 | OVL-VENUE-SWITCH | EDGE19 | overlay | 0.030 | 3 | 0.7 | 0.5 | 0.073 | 0.40 | yes (2 IS eras) | after 01-01 02:00 |
| 17 | OVL-STOP44-WS16 | EDGE19 | overlay (post hoc level) | 0.030 | 2 | 0.8 | 0.5 | 0.058 | 0.30 | yes (3 IS eras) | after 01-01 02:00 |
| 18 | AUD-FPRED-HOUR-L | LATER19 | post hoc re-test (later read) | 0.030 | 0.75 | 0.9 | 0.5 | 0.030 | 0.70 | no (2027-01 .. 03, one regime) | register before 2027-01-04 00:00 UTC; read 2027-04 |

Analyst priors are in the CSV (`analyst_prior`). Families are registry labels mapped by research/ledger/trials.yaml: DESKAUD maps to FORECAST (do not write FORECAST as a registry label); XCOUP / CRYSTATE take CRYUP's label as the premise checks it with `ledger.family_of`; the overlays take the label the premise checks (proposed `venue_carry` and `stop_width`, residual OTHER). D-ids are descriptive (DESKAUD, no trial count). **Cross-regime** means two or more IS eras, or a 2027 read of a quantity first measured in 2026 or earlier; SIGHAR's and CAPTRUE's by1h tests are one regime on new units, disclosed in each id.

---

### 1. MEC-RATESHOCK-CRY (XCOUP primary): does crypto fall with a 2-year-yield up-shock?

- **Claim.** On days when the ZT_F (2-year Treasury future) daily log return is <= -1.5 times its trailing 60-day sd (a front-end yield up-shock), D_rs = P(z_BTC <= -1) - P(z_BTC >= +1) > 0, where z_BTC is BTC-USD's UTC-day log return over its trailing 60-day sd known the day before. CRYUP's asymmetry form, conditioned on the rates side.
- **H0 / H1.** H1: pooled IS (2018-01 .. 2025-06, 103 shock days: 27 / 42 / 34) D_rs > 0 with episode-cluster lb90 > 0 **and** above the pooled ordinary-day shift-null q95, **and** no IS era contradicted. Contradicts iff the pooled ub90 < 0 or an era's ub90 < 0. GAP (18) and HO (8) reported.
- **Why the asymmetry form.** As MEC-CRYEQ-STRESS / -UP: a co-exceedance or conditional correlation is inflated by shared vol states (Forbes-Rigobon); up-minus-down on the same days is 0 under a common-vol, zero-correlation null.
- **Comparator.** CRYUP's frozen loader and shift-null code (cryup.run); CRYEQ's D on QQQ (0.18 / 0.53 / 0.41).
- **Data.** cotx/raw ZT_F (0fcf4b0ac6003853), BTC-USD (fd6eaaa5d6e285b5).
- **Arms.** ZN_F and TLT as the rates leg (47 / 43 / 43 and 51 / 37 / 44 days); yield-down shocks (ZT >= +1.5: 51 / 25 / 36) for the mirror; BTC at 16:00 ET (bn1h, 2020-04+); ETH as the crypto leg.
- **Test.** Episode-cluster bootstrap (consecutive shock days one episode); shift null per era and pooled (random ordinary-day sets of the same size); Holm within XCOUP.
- **PS-1(d).** Shift null on the real calendar recovers D = 0 and passes at most 5 %; a common-vol zero-correlation DGP gives D = 0; injected D 0.15 on 103 days is recovered with the stated power.
- **Prior.** Analyst 0.45 (2022 made front-end shocks a risk-off event for crypto; 2018-20 likely weaker). 0.30, capped **0.260**.
- **Realistic power.** SE of D about 0.05 pooled (CRYUP's 0.065 at 50 days scaled), the null centre about +0.03: at a true D 0.12, pooled pass about 0.55; with the no-contradiction clause **0.45**.
- **Cost break-even.** D_rs >= 0.15 means a long rate perp (TLT-like, which falls on a yield up-shock) held beside crypto longs takes a same-direction loss on one shock day in seven beyond chance; CRYEQ's D-CRYEQ-CAP replay prices the cluster cap at 9-14 % of TradFi entries blocked.
- **Decision changed.** Whether rate-linked TradFi perps join the crypto stress cluster cap (longs with crypto longs), and whether a front-end shock is printed as a crypto risk event in the tape card (user; CRYEQ bearing extended).
- **Null teaches.** Crypto stress is an equity-risk phenomenon, not a rates one; rate perps stay their own bet.

### 2. MEC-CRYEQ-UPSTATE (CRYSTATE primary): is the equity up-side coupling a correlation state the desk can know?

- **Claim.** On BTC up-stress days (>= +1.5 trailing sd), D_up is higher when the trailing 60-day BTC-QQQ daily return correlation, known the day before, is >= 0.2 than when it is below: Delta_up = D_up(high) - D_up(low) > 0, with era fixed effects (the contrast is taken within era and pooled with era weights).
- **H0 / H1.** H1: pooled within-era Delta_up > 0 with lb90 > 0 over 2018-20 (22 high / 31 low) and 2023-25H1 (38 / 22); 2021-22 (30 / 3), GAP (14 / 0) and HO (8 / 2) reported. Contradicts iff ub90 < 0.
- **Seen (disclosed).** CRYUP's era D_up (0.057 / 0.303 / 0.217) and the era shares of the high state (0.35 / 0.92 / 0.69) imply an era-level association; that is why the contrast is within era. No D_up by state was computed.
- **Data.** cotx/raw BTC-USD, QQQ; CRYUP's frozen loader.
- **Arms.** The down side's state contrast (high 19 / 43 / 19 of 45 / 45 / 32); cuts 0.0 and 0.4; a 120-day window; IVV / IWM.
- **Test.** Episode-cluster bootstrap within era; permutation of the state label within era for the null (PS-1(d): Delta 0 recovered).
- **Prior.** Analyst 0.45 -> 0.30, capped **0.260**. **Realistic power** 0.40 (SE of Delta about 0.12 on 113 days; effect about 0.2 if the state explains the era pattern).
- **Cost break-even.** A state-gated rule costs nothing when the state is low; when high it carries CRYUP's 0.17-0.26 net same-direction exposure for TradFi shorts beside crypto shorts (above the 0.15 break-even).
- **Decision changed.** CRYUP's option 2 made state-dependent: stock / ETF shorts join the crypto short cluster at a reduced weight only while the trailing correlation is >= 0.2 (user).
- **Null teaches.** The 2018-20 absence was a regime, not a state; a fixed reduced weight (or waiting for MEC-CRYEQ-UP-L) is the choice.

### 3. MEC-STOPTRUTH-BYNEW (CAPTRUE primary): does the 6-sigma stop truth hold on the desk's wider universe?

- **Claim.** On Bybit perps that are not in bn1h (by4h / by1h; 534 units with >= 2,000 1h bars in 2024H2-26H1), WS16 spec A signals walked with a 6-sigma stop (GATEAUD's truth estimand) give a winners' MAE q90 (in sigma_4h units) whose entry-day bootstrap 90 % interval lies inside [3.8, 4.8], in 2024H2-26H1; HO reported.
- **H0 / H1.** H1 as stated. Contradicts iff lb90 > 4.8 (young coins need wider stops than the universe-L truth) or ub90 < 3.8.
- **Why.** The truth (4.06-4.53 on universe L, both venues, seen) is the target any cap rule should track. The desk trades about 160 coins, most of them young listings with fatter tails; if their truth sits above 4.8, a universe-L cap prior is wrong for most of the book.
- **Comparator.** gateaud.cap / stopbn (frozen); STOPBN's truth on Binance.
- **Data.** casclong/by4h, by1h (paths); the premise counts warm units, signals and 6-sigma winners and reproduces STOPBN's truth q90s (RB-1).
- **Arms.** 5-sigma truth; Bybit coins also in bn1h (the overlap control); coins listed < 365 days at entry.
- **Prior.** Analyst 0.45 (fatter tails raise the truth, but the truth is in sigma units, which absorb much of it). 0.30, capped **0.260**. **Feasibility 0.7** (534 per-symbol walks; per-symbol reads as STOPBN). **Realistic power** 0.55 (many winners; STOPBN's E3 interval width 0.96 on 171 winners).
- **Cost break-even.** A cap at 4.6 instead of 4.0 widens the widest stops by 15 % and cuts their size by 13 % (fixed risk); the stake is the share of trades at the cap.
- **Decision changed.** Queue 6 for the broad universe: one cap prior for all coins, or a tiered prior (universe L vs young listings) (user).
- **Null teaches.** If the interval lies above 4.8, the pinned 4.0 is too tight for young coins and a tiered cap is needed; if inside, one prior serves the whole book.

### 4. OSA-HAR1D-BYNEW (SIGHAR primary): does the house HAR beat the corrected house on coins SIGNAT never read?

- **Claim.** At 00:00 UTC origins on Bybit perps absent from bn1h (by1h, 534 units in 2024H2-26H1), the house HAR-1d variance (tools.market_state's har_forecast on daily RV from 1h bars, frozen; origins with `har_unavailable` dropped and counted) has lower QLIKE against next-day RV24 than the corrected house (1.33 x 24 sigma_1h^2) by at least 1 %: ub95 of z = QL_HAR - 0.99 QL_A below 0, in 2024H2-26H1; HO (344 units) reported.
- **H0 / H1.** H1 as stated. Contradicts iff lb95 of QL_HAR - QL_A > 0 (HAR worse).
- **Seen.** SIGNAT's HAR arm on bn1h (HAR better by 6-19 % in every era). This test reads none of those coins.
- **Comparator.** signat (frozen: design, QLIKE, RV24); DESKXR.
- **Arms.** Garman-Klass HAR-1d; the squared day return as target; Bybit coins also in bn1h (control); coins with `har_short_fit`.
- **Test.** HAC day-cluster interval; null calibrated on the real day-level QLIKE dispersion (block bootstrap of input-only pseudo targets: SIGNAT's mistake entry).
- **Prior.** Analyst 0.60 -> 0.40, capped **0.200** (own structural). **Realistic power** 0.50 (SIGNAT's real half-widths 8-20 %; HAR's seen advantage 6-19 %, shrunk by a third).
- **Cost break-even.** None in money: the risk engine sizes from the 1h stop sigma. The printed daily sigma feeds the packet's stop and target arithmetic and the 4h zones (market_state uses `har_sigma_day` there already).
- **Decision changed.** SIGNAT's proposal: `har_sigma_day` as the printed daily sigma, with sqrt(24) x sigma_1h x sqrt(1.33) as the fallback (user / desk; a packet version change).
- **Null teaches.** HAR's advantage is a bn1h (older-coin) feature; keep the corrected house print for young coins.

### 5. OSA-CLUS-SECT (CLUSTR primary): do point-in-time clusters mark common risk better than the sector labels?

- **Claim.** Monthly, from data known at the month start: BTC-beta residuals over the trailing 720 h, average-linkage hierarchical clustering on 1 - residual correlation, cut at k = 12 (the live label count, fixed). Among pairs the live rule does not already cluster (btc_beta, same coin), REDATA's Delta (within-group minus cross-group mean residual correlation over the next 720 h) is larger for the clusters than for config/sectors.yaml labels: Delta_clus - Delta_lab > 0 with lb95 > 0 in 2023-24H1 (56 units) and 2024H2-26H1 (170); 2021-22 (36) and HO (167) reported.
- **H0 / H1.** H1 as stated. Contradicts iff ub95 < 0 in an IS era (the labels mark more common risk than trailing clusters).
- **Why.** REDATA: labels carry common risk (Delta +0.05-0.06 IS) but are one 2026-11 snapshot (hindsight) and 'ai' is negative; D-SECT-AI found no robust re-map. Clusters are point in time by construction. The labels' hindsight favours them, so a cluster win is conservative.
- **Comparator.** redata (frozen REP-SECT-BN design); D-SECT-AI.
- **Data.** casclong/bn1h; config/sectors.yaml (as REDATA hashed it).
- **Arms.** Ward linkage; k 8 / 16; 2,160 h window; union rule (label or cluster).
- **Prior.** Analyst 0.55 -> 0.367, capped **0.200**. **Realistic power** 0.65 (many pairs; month clusters; REDATA's Delta SE).
- **Cost break-even.** The sector clause blocks same-sector entries; a cluster clause would block a different set of a similar size (premise counts the overlap).
- **Decision changed.** The same-bet rule's sector clause: labels, clusters, or both; dropping 'ai' becomes moot under clusters (user; REDATA item 1).
- **Null teaches.** Hand labels mark durable themes that trailing correlations miss; keep labels, keep a dated label history.

### 6. MEC-DXYSHOCK-CRY (XCOUP): does crypto fall on dollar up-shocks?

- **Claim.** On days when DX-Y.NYB's log return is >= +1.5 trailing sd (49 / 49 / 34; HO 10), D = P(z_BTC <= -1) - P(z_BTC >= +1) > 0 pooled IS with no era contradicted (as MEC-RATESHOCK-CRY).
- **Arms.** UUP as the dollar leg (63 / 54 / 37); dollar down-shocks; ETH.
- **Prior.** Analyst 0.40 -> 0.267, capped **0.260**. **Realistic power** 0.45 (132 pooled days).
- **Decision changed.** Whether Bybit FX perps (dollar crosses) join the crypto cluster on the dollar side (user). **Null teaches.** The dollar is not a crypto stress channel at the daily horizon; FX perps stay separate.

### 7. MEC-IEV-NFP (OPTREL primary): do BTC options price payroll days?

- **Claim.** For every NFP day D (12:30 / 13:30 UTC release), lev = ln w1(D) - mean ln w1(matched), with w1 the D+1-expiry ATM total implied variance at D 08:00 UTC (O6F's estimator, fitted from the option history's hourly trades) and matched days O6F's rule (same weekday, weeks -4 .. +4, no calendar event within 3 days); mean lev > 0 with event-cluster lb90 > 0 in 2021-22 (24), 2023-24H1 (18) and 2024H2-26H1 (23); 2020 (11 with coverage) an arm; HO (5: the option history ends 2026-11) reported.
- **H0 / H1.** H1 as stated (every IS era). Contradicts iff ub90 < 0 in an era.
- **Why.** RELGAP found crypto's NFP bar weak and CPI carrying D2's premise; PH-D2-NFP-2020 could not separate NFP. The option market's own pricing is independent evidence on whether NFP is a crypto event.
- **Comparator.** o6fomc / fomcx (frozen estimators); REP-IEV-CPI.
- **Data.** data/research/options (83 months); coverage 11-12 of 12 NFP days a year (pilot).
- **Prior.** Analyst 0.40 -> 0.267, capped **0.260**. **Feasibility 0.6** (rows for every day must be built from 250 MB of hourly trades; O6F's fit code reused read-only). **Realistic power** 0.35.
- **Cost break-even.** An option seller avoiding NFP days gives up 12 days of theta a year (about 5 % of days).
- **Decision changed.** Narrowing D2 to CPI + FOMC (RELGAP; user): a null here plus the weak realised bar is the case for narrowing.
- **Null teaches.** Neither the realised bar nor the options treat NFP as a crypto event; NFP can leave D2.

### 8. MEC-D2FOMC-5M (D2FINE primary): has the crypto FOMC excess ended by +90 min?

- **Claim.** On Bybit BTCUSDT 5m bars, with D2GATE / D2SCOPE matching (8 previous same-weekday event-free days), the variance ratio of the +90 .. +120 min window is below 1.5 (ub90 < 1.5) **while** the +60 .. +90 window's ratio is above 1.2 (lb90 > 1.2), pooled 2020-01 .. 2026-06 (50 meetings with full coverage) with each of 2020-22, 2023-24H1, 2024H2-26H1 reported; HO (2: the 5m file ends 2026-09-27) reported.
- **H0 / H1.** H1: the excess lasts past +60 and is over by +90 (the 90-min window is enough). Contradicts iff the +90 .. +120 ratio's lb90 > 1.5 (a 120-min window is needed).
- **Seen.** D2GATE's 1m pooled bin at +90 .. +120 (about 1.2x, 2023+); D2SCOPE's 15:00 ET bar (2.17x IS) contains both halves. 2020-22 at 5m was never read.
- **Arms.** +120 .. +180 placebo; the press-conference half hour (+30 .. +60); winsorised vs uncapped.
- **Prior.** Analyst 0.50 -> 0.333, capped **0.260**. **Realistic power** 0.40 (BTC only; 50 meetings).
- **Cost break-even.** 120 vs 90 min adds 18 WS16 entries in six years under a closed window, none under a half-open one (D-FOMCWIN-COST): the decision is the boundary, not money.
- **Decision changed.** 90 vs 120 min for the FOMC-only D2 post window (user; D2SCOPE recommends 90). **Null teaches.** If the +90 .. +120 excess is real across eras, the window should be 120 min with a half-open boundary.

### 9. OSA-STOPCAP-SHADOW (CAPTRUE): does a shadow-truth cap track the truth better than the as-coded and the pinned cap?

- **Claim.** A weekly cap = the trailing 52-week q90 of MAE among **shadow** 6-sigma winners (every spec A entry is also walked with a virtual 6-sigma stop; a shadow resolves only when its walk ends, so the estimate uses resolved shadows only), shrunk to 4.0 with n0 = 50 and bounded to [3.5, 5.0]. Its mean absolute error against the era's full-sample 6-sigma truth q90, over weekly marks, is smaller than both the as-coded H-STOP1 cap's (floor 0.05) and the pinned 4.0's, in Binance 2021-22, 2023-24H1, 2024H2-26H1 and Bybit IS; HO reported.
- **H0 / H1.** H1: MAE(shadow) < min(MAE(as-coded), MAE(4.0)) with an entry-week block bootstrap ub90 of the difference < 0 in every IS segment. Contradicts iff lb90 > 0 against the pinned 4.0 in a segment.
- **Seen.** The era truths and the as-coded overshoot (STOPBN). The weekly path of a shadow estimator was never computed.
- **Why it is a fair contest.** The pinned 4.0 errs low by 0.06-0.53 (seen); the shadow estimator pays for its noise (52 weeks of shadow winners) and its lag. Its causality is checked in the premise: a shadow enters the estimate only after its walk ends.
- **Prior.** Analyst 0.50 -> 0.333, capped **0.200**. **Feasibility 0.7**. **Realistic power** 0.45.
- **Decision changed.** Queue 6's 'truth-following cap' option STOPBN said needs a new rule and registration (user). **Null teaches.** Estimation noise and lag eat the truth gap; pinning at 4.0 is the better rule.

### 10. OSA-FUTCLUS-CAP (CLUSTR): do correlation clusters group the futures sleeve better than asset classes?

- **Claim.** Yearly, from the trailing 252 days of vol-standardised daily returns of the 25 futures with data since 2006, average-linkage clusters cut at k = 6 (the class count) give a larger next-quarter within-minus-cross mean correlation than the fixed classes (rates, FX, metals, energy, equity index, ags), in 2006-15 (40 quarters) and 2016-26H1 (42); HO (2) reported.
- **Arms.** PCA explained share of PC1-PC3 per year (descriptive); k by the gap statistic; Ward.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.200**. **Realistic power** 0.45 (classes are already good; the gain must come from regime shifts such as gold with rates, energy with equities).
- **Decision changed.** Group risk caps or effective-bet counting for the V11 futures sleeve (D-FUT-NEFF's 24-28 bets) (user). **Null teaches.** Asset classes are the right groups; no data-driven regrouping.

### 11. MEC-GOLDSTRESS-CRY (XCOUP): is BTC 'digital gold' on gold stress days?

- **Claim.** On |GC_F z| >= 1.5 days (102 / 65 / 88; HO 20), C = P(sign-matched BTC tail: z_BTC x sign(z_GC) >= 1) - P(opposite tail) > 0 pooled IS with no era contradicted.
- **Prior.** Analyst 0.30 -> **0.200**. **Realistic power** 0.40.
- **Decision changed.** Whether gold perps (XAUUSDT) belong in a crypto cluster or stay separate (COSTOPX: gold tokens migrated out of crypto's co-stop set) (user). **Null teaches.** Gold and BTC stress are separate bets; gold perps keep their own risk.

### 12. OSA-SIGFAC-AGE (SIGHAR): a coin-age variance factor

- **Claim.** A factor of 1.50 for coins listed < 365 days at the origin and 1.33 otherwise (both fixed from DESKXR's arms before this test) beats the single 1.33 on QLIKE by >= 1 % (ub95 < 0), on bn1h 2023-24H1 and 2024H2-26H1 and on by1h-new HO.
- **Seen.** c* by era (1.30 / 1.40 / 1.48 / 1.51), attributed by SIGNAT to the coin set; the age split was never computed.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.200**. **Realistic power** 0.40.
- **Decision changed.** The factor printed with the fallback sigma (SIGNAT: 'second order', but cheap) (desk). **Null teaches.** One factor serves; the level drift is not age.

### 13. MEC-IEV-CPI-ALL (OPTREL): every CPI day in BTC option prices

- **Claim.** As MEC-IEV-NFP on CPI days: 24 / 18 / 23 per IS era (2020 an arm; HO 5). An arm drops the 24 days REP-IEV-CPI read.
- **Prior.** Analyst 0.60 -> 0.40, capped **0.260** (counter-reading replication 0.40 disclosed). **Realistic power** 0.35.
- **Decision changed.** Confirms CPI's place in D2 from the option side; option-selling calendars (user). **Null teaches.** REP-IEV-CPI's support was a feature of CPI days near FOMC.

### 14. REP-FOMCZT-L (LATER19): the front end on 2027 FOMC days

- **Claim.** RELFUT's design on ZT_F alone: RR (FOMC day z^2 / matched days) > 1.0 above the registered design-null q95 on the 8 scheduled 2027 statements, one clean_holdout row, read on or after 2028-01-10 with frozen relfut code.
- **Seen.** The in-sample ZT arm (1.94 / 2.60 / 2.60; HO 1.00) is why only new meetings can test it.
- **Data.** Needs the cotx daily refresh of ZT_F through 2027-12-31 (data gap 3, carried).
- **Prior.** Analyst 0.60 -> 0.40, capped **0.260**. **Power** 0.25 (8 meetings). **Register before 2027-01-27 13:00 UTC** (the first 2027 statement day's open); from 01-01 02:00 is fine because no 2027 futures bar is on disk.
- **Decision changed.** An FOMC-day allowance for a front-end rate perp (RELFUT bearing 2). **Null teaches.** The ZT arm was an in-sample artefact.

### 15. OSA-HAR1D-L (SIGHAR, later read): HAR vs the corrected house in 2027 H1

- **Claim.** OSA-HAR1D-BYNEW's rule on bn1h 2027-01-01 .. 06-30 origins, one row, read on or after 2027-07-08 with frozen code. Needs a user-approved bn1h refresh (blocked, as OSA-SIG1D-NATIVE-L).
- **Prior.** **0.200**. **Power** 0.40. Register before any bn1h refresh lands (no 2027 bar exists on disk).

### 16. OVL-VENUE-SWITCH (EDGE19): hold the BTC long on CME when perp funding is rich

- **Claim.** A rule holding a constant BTC long exposure via the front CME future (BTC_F) instead of the Bybit perp whenever the trailing 30-day perp funding exceeds the CME annualised basis by > 10 %/yr (both known at the decision, switch at most monthly, CME round trip and roll costs from the premise), saves carry net of all switching costs: mean saving > 0 with month-block lb90 > 0 in 2020-22 and 2023-25H1; HO reported.
- **Why it might fail.** FUTCARRY's 2021 gap (-36 %/yr) dominates 2020-22; in calm regimes the venues cost the same within 3 %/yr, so switches there only pay costs.
- **Prior.** Analyst 0.25 -> 0.083 -> **0.030** (overlay cap). **Realistic power** 0.40.
- **Cost break-even.** About 2-4 %/yr funding differential per monthly switch (CME fees, roll, the basis at entry).
- **Decision changed.** Venue choice for trend long legs at scale (server deployment; edge-first, capital-agnostic) (user). **Null teaches.** Venue is a cost line to monitor, not a rule.

### 17. OVL-STOP44-WS16 (EDGE19): spec A with a truth-level stop

- **Claim.** WS16 spec A with STOP_K 4.4 (fixed risk) instead of 4.0 has higher mean net R per trade (day-block bootstrap lb90 > 0) in 2021-22, 2023-24H1 and 2024H2-26H1 on bn4h.
- **Prior.** Analyst 0.10 -> **0.030** (the level was chosen after STOPBN's truth was seen: post hoc reading). **Power** 0.30.
- **Decision changed.** STOP_K (user; a new trend track record). **Null teaches.** Fewer stop-outs are paid for by smaller size; the stop width is not where spec A's R comes from.

### 18. AUD-FPRED-HOUR-L (LATER19, post hoc): the predicted funding's horizon effect in 2027

- **Claim.** On desk snapshots of 2027-01-04 .. 03-31: R(<= 1 h to settlement) <= 0.5 and R(> 4 h) >= 0.9, with DESKNUM's frozen code; the first slot after a settlement reported.
- **Prior.** Analyst 0.50 -> **0.030** (post hoc; audit counter-reading 0.30). **Power** 0.70.
- **Register before 2027-01-04 00:00 UTC.** **Decision changed.** Print hours-to-settlement or grey 'pred' beyond 4 h (desk). **Null teaches.** The horizon split was a Nov-Dec artefact.

## 7. Exact checks (no prior; descriptive)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-XCOUP-P** | XCOUP / CRYSTATE | Do the clocks align, and does CRYUP reproduce? | Settlement times per futures class vs BTC's UTC day; roll days on shock days; shock-day and episode counts; the state counts above; RB-1: CRYUP's D_up and thresholds from frozen code | cotx/raw | XCOUP / CRYSTATE premise |
| 2 | **D-SIGHAR-P** | SIGHAR | Which by1h coins and origins qualify, and does SIGNAT reproduce? | by1h units absent from bn1h per segment, origins with HAR available / short fit / unavailable, listing ages; RB-1: SIGNAT's HAR arm on bn1h | by1h, bn1h | SIGHAR premise |
| 3 | **D-CAPTRUE-P** | CAPTRUE | Do the walks run on by4h, and does STOPBN reproduce? | Warm units, signals, 6-sigma winners per segment; shadow-walk resolution lags; RB-1: STOPBN's era-end caps and truth q90s | by4h, bn4h, lake | CAPTRUE premise |
| 4 | **D-CLUS-P** | CLUSTR | Does REDATA reproduce, and how stable are the clusters? | RB-1: REP-SECT-BN Delta; month-to-month adjusted Rand of the clusters and of k; futures classes vs files | bn1h, cotx/raw | CLUSTR premise |
| 5 | **D-OPTREL-P** | OPTREL | Can w1 be built for every day, and does REP-IEV-CPI reproduce? | Rebuild O6F's w1 on REP-IEV-CPI's 24 days (RB-1); per-day D+1 coverage, fit RMSE and strike counts; matched-day availability | options history, o6fomc | OPTREL premise |
| 6 | **D-D2FINE-P** | D2FINE | Does the 5m file cover the windows, and does D2SCOPE reproduce? | 5m coverage per meeting and matched day; RB-1: D2SCOPE's BTC 15:00 ET bar from 5m aggregation | lake 5m, bn1h | D2FINE premise |
| 7 | **D-VENUE-P** | EDGE19 | Are CME rolls, fees and basis reproducible? | BTC_F roll dates, fee schedule by date, funding series; RB-1: FUTCARRY's yearly carry differences | cotx/raw BTC_F, funding | EDGE19 premise |
| 8 | **D-KNOWNTS-RERUN** | DCHK19 | Do the 16 alt-series readers' holdout verdicts survive write-time availability? | Re-run each id's frozen holdout code in a scratch process with late rows made available only at their file write time (a read-only wrapper; src untouched); list verdict flips and statistic shifts; no new claim | d_knownts.json, lake file names, frozen code | queue 0a scope; SC-2 annotation rows where a verdict flips (desk / user) |
| 9 | **D-XSV3-GAP** | DCHK19 | How often were desk producers stale, and when? | Per producer (xs v3, xs v4, tape, feeds, funding, geometry) and day: slots with a line older than 2x its cadence, runs of stale slots (12-21 .. 12-24: 192 slots with no fresh v3 line), overlap with laptop sleeps and outages | research/desk snapshots | a loop-health flag (desk) |
| 10 | **D-OPTHIST-MANIFEST** | DCHK19 | Is the irreplaceable option history complete and pinned? | sha256 per file, rows per month, hours without trades, expiries per day; BTC 2020-01 .. 2026-11 (83 files) and ETH 2024-11 .. (26) | options, options_eth | the off-disk copy decision (user; carried) |
| 11 | **D-HARCARD** | DCHK19 | Where is `har_sigma_day` printed, and how often is it unavailable? | Packet text, snapshot cards and 4h zones since 2026-11-15: slots and coins with HAR / `har_short_fit` / `har_unavailable`, by listing age | data/sessions, research/desk | the HAR switch's fallback rule (desk / user) |
| 12 | **D-RL1D-CENSUS** | DCHK19 | Which outputs used RULELIVE's daily frame? | Every recorded row, packet text and playbook entry built through `rulelive.frames.bybit_frame(..., '1d')` (bar_hours 4); list them with D-RL8-REREAD's corrected figures beside | rulelive outputs, results, packets | packet v2 text (user) |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, 2-3 at a time)

**No job may run from 2026-12-30 20:30 UTC to 2027-01-01 02:00 UTC** (queue 13, the BiG360 scanner, up to 9 GB). This round's programmes all start after 01-01 02:00.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **LATER19**: register REP-FOMCZT-L and AUD-FPRED-HOUR-L (registration and ledger entries only; no data read) | **01-01 02:00 .. 01-03 23:59** | none (git only) | AUD-FPRED-HOUR-L before 2027-01-04 00:00 UTC; REP-FOMCZT-L before 2027-01-27 13:00 UTC. Disclose that no 2027 snapshot or futures bar was read |
| 2 | **XCOUP + CRYSTATE**: D-XCOUP-P; register four ids; run | 01-01 02:00 onward | light, `--mb 600`; under 1 h | cotx daily files are small; CRYUP's loader frozen |
| 3 | **SIGHAR**: D-SIGHAR-P; register three ids incl. **OSA-HAR1D-L**; run | 01-01 after 02:00 | light, `--mb 1000`; about 1.5 h | by1h streamed per symbol (534 + 344 units) |
| 4 | **CLUSTR** | when a slot frees | light, `--mb 1000`; about 1 h | monthly clustering on bn1h residuals; futures daily |
| 5 | **CAPTRUE** | when a slot frees | light, `--mb 1200`; about 2 h | per-symbol walks as STOPBN |
| 6 | **DCHK19 part 1** (D-XSV3-GAP, D-HARCARD, D-RL1D-CENSUS, D-OPTHIST-MANIFEST) | any free slot | light, `--mb 600`; under 1 h | JSON and file scans only |
| 7 | **OPTREL** | when a slot frees | light, `--mb 1200`; about 2 h | option history one month at a time |
| 8 | **D2FINE** | when a slot frees | light, `--mb 800`; under 1 h | BTC 5m read per year |
| 9 | **DCHK19 part 2** (D-KNOWNTS-RERUN) | last | light, `--mb 1200`; up to 3 h | each frozen programme in its own process; skip (and list) any id whose frozen run needs more than 1.2 GB |
| 10 | **EDGE19** | last | light, `--mb 800`; under 1 h | BTC_F + funding |

If 2027-01-04 00:00 passes before AUD-FPRED-HOUR-L is registered, move its read window to start at the first Monday after registration and disclose it; REP-FOMCZT-L has until 01-27.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Intraday rates futures** (ZT / ZN 1h or 5m, a vendor history) | 20-100 MB | a D2 window for rate perps on CPI / NFP / FOMC (RELFUT bearing 1: daily bars cannot size it) | medium |
| 2 | **bn1h refresh through 2027** (carried; append, never overwrite) | about 50 MB a quarter | OSA-HAR1D-L, OSA-SIG1D-NATIVE-L, MEC-STOPCAP-BN-L | medium |
| 3 | **cotx daily refresh through 2027** (carried) | KB-MB a month | REP-FOMCZT-L, MEC-RELDAY-ZN-L, MEC-CRYEQ-UP-L | medium |
| 4 | **FOMC calendar before 2017, CPI / NFP before 2020** (carried) | KB | RELFUT / REP-FOMCZT-style tests on 2000-2016 | medium |
| 5 | **CFTC TFF positions in CME BTC futures** (weekly, since 2018) | KB | crypto COT positioning (leveraged funds' basis-trade shorts) as a crowding measure | low-medium |
| 6 | **Predicted-funding or premium-index history before 2026** | MB | a cross-regime read of the 'pred' horizon effect | low |
| 7 | **Disk** (carried, queue 000) and **off-disk option-history copy** (carried; D-OPTHIST-MANIFEST prepares it) | - | every 2027 read; irreplaceable data | **high** |

## 10. Below the cut (kept for later rounds)

- A state-gated TradFi short weight in the cluster cap: only after MEC-CRYEQ-UPSTATE.
- Rate, dollar and gold perps in a cross-asset stress cluster: only after XCOUP and the user's choice.
- A tiered stop-cap prior (universe L vs young listings): only after MEC-STOPTRUTH-BYNEW.
- A cluster-based same-bet clause in at-risk: only after OSA-CLUS-SECT and a Rust change the user approves.
- NFP out of D2: only after MEC-IEV-NFP and the user's decision.
- Crypto COT positioning: only with data gap 5.

## 11. Caveats

- **Survival here licenses cluster memberships, printed sigmas, cap priors, clauses, windows and labels, not edges.**
- **SIGHAR's and CAPTRUE's by1h tests are one regime** (2024H2-26H1 and HO): by1h has no coin with 2,000 bars before 2024H2. They add new units, not a new era.
- **XCOUP uses daily closes on different clocks** (futures settlements vs BTC's UTC day; 20 of 24 hours overlap); the 16:00 ET arm checks it from 2020-04.
- **The shock samples are small** (27-49 days per era; HO 8-20). Inconclusive is the likely outcome for the per-era clauses; the pooled-with-no-contradiction rule is the honest design.
- **OPTREL builds implied variance from trade prints**, not quotes; O6F's estimator and its RMSE filter apply.
- **D2FINE is BTC only.**
- **The overlays and the post hoc read are priced as what they are** (0.03).

## 12. Raw idea index (77)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | crypto on 2y-yield up-shock days | KEEP | MEC-RATESHOCK-CRY |
| R02 | up-side coupling by trailing correlation state | KEEP | MEC-CRYEQ-UPSTATE |
| R03 | 6-sigma stop truth on Bybit-only coins | KEEP | MEC-STOPTRUTH-BYNEW |
| R04 | house HAR vs corrected house on unread coins | KEEP | OSA-HAR1D-BYNEW |
| R05 | point-in-time clusters vs sector labels | KEEP | OSA-CLUS-SECT |
| R06 | crypto on dollar up-shock days | KEEP | MEC-DXYSHOCK-CRY |
| R07 | NFP in BTC option prices | KEEP | MEC-IEV-NFP |
| R08 | FOMC +90 .. +120 on BTC 5m | KEEP | MEC-D2FOMC-5M |
| R09 | shadow-truth stop cap | KEEP | OSA-STOPCAP-SHADOW |
| R10 | futures clusters vs asset classes | KEEP | OSA-FUTCLUS-CAP |
| R11 | BTC on gold stress days | KEEP | MEC-GOLDSTRESS-CRY |
| R12 | coin-age variance factor | KEEP | OSA-SIGFAC-AGE |
| R13 | every CPI day in BTC option prices | KEEP | MEC-IEV-CPI-ALL |
| R14 | ZT on 2027 FOMC days | KEEP | REP-FOMCZT-L |
| R15 | HAR vs corrected house in 2027 | KEEP | OSA-HAR1D-L |
| R16 | CME vs perp venue switch by funding | KEEP | OVL-VENUE-SWITCH |
| R17 | spec A with a 4.4 stop | KEEP | OVL-STOP44-WS16 |
| R18 | predicted-funding horizon effect in 2027 | KEEP | AUD-FPRED-HOUR-L |
| R19-R30 | XCOUP premise; SIGHAR premise; CAPTRUE premise; CLUSTR premise; OPTREL premise; D2FINE premise; venue premise; known_ts re-run; producer gap census; option history manifest; where HAR is printed; RULELIVE daily-frame census | D | D-XCOUP-P, D-SIGHAR-P, D-CAPTRUE-P, D-CLUS-P, D-OPTREL-P, D-D2FINE-P, D-VENUE-P, D-KNOWNTS-RERUN, D-XSV3-GAP, D-OPTHIST-MANIFEST, D-HARCARD, D-RL1D-CENSUS |
| R31 | Garman-Klass HAR, day-return target | VAR | OSA-HAR1D-BYNEW |
| R32 | overlap coins, universe L only | VAR | OSA-HAR1D-BYNEW |
| R33 | 5-sigma truth, cohort selector | VAR | MEC-STOPTRUTH-BYNEW |
| R34 | shadow-cap floor and n0 variants | VAR | OSA-STOPCAP-SHADOW |
| R35 | ZN / TLT legs, yield-down shocks | VAR | MEC-RATESHOCK-CRY |
| R36 | UUP leg, ETH leg | VAR | MEC-DXYSHOCK-CRY |
| R37 | down-side state contrast | VAR | MEC-CRYEQ-UPSTATE |
| R38 | correlation cuts and window | VAR | MEC-CRYEQ-UPSTATE |
| R39 | CPI + NFP pooled, D+2 expiry | VAR | OPTREL |
| R40 | Ward, k 8 / 16, 2,160 h | VAR | OSA-CLUS-SECT |
| R41 | PCA share, gap-statistic k | VAR | OSA-FUTCLUS-CAP |
| R42 | +120 .. +180 placebo, press-conference half hour | VAR | MEC-D2FOMC-5M |
| R43 | first slot after settlement | VAR | AUD-FPRED-HOUR-L |
| R44 | crowded funding and next-day vol | DUP | H-LEV5 / H-LEV6 |
| R45 | COT crowding and semivariance | DUP | H-COTR-1 |
| R46 | expiry vol compression | DUP | H-NS2, H-STRANGE1-C14 |
| R47 | range inputs to HAR | DUP | H-VM3, H-VOLTF-4 |
| R48 | walk-forward macro PCA | DUP | H-COTX-9 |
| R49 | venue-specific funding phi | DUP | OSA-FPHI-BN-L |
| R50 | implied vol beyond HAR | DUP | H-VCL4, H-WS08-22 |
| R51 | ENA crowd-vs-rule: de-risk on extreme funding | DUP | H-FUNDR-6 |
| R52 | convex trend with options | DUP | H-OPTX-4 |
| R53 | risk reversal as a return predictor | DUP | H-WS08-9 |
| R54 | OI build-up and next-day variance | DUP | H-LEV5 / CASCADE |
| R55 | FOMC window blocked entries | DUP | D-FOMCWIN-COST |
| R56 | 2027 Monday slope | LOW | TFALLOW allowance unchanged |
| R57 | per-coin xs band miss | LOW | label only |
| R58 | monthly kill option (5) re-read | LOW | D-KILL5-NOW |
| R59 | fresh 'ai' re-map | LOW | subsumed by R05 |
| R60 | settlement capture with late 'pred' | COST | two taker legs vs 1-3 bp |
| R61 | BTC fade on rate shocks | COST | direction, round trip |
| R62 | release-day perp grids | COST | adverse selection |
| R63 | 2027-only dollar-shock read | POW | about 10 days |
| R64 | per-coin stop truth | POW | 5-10 winners per coin |
| R65 | single-stock open tiers on perps | POW | one regime, few symbols |
| R66 | FX release allowance on the 2026 holdout | POW | 12 releases |
| R67 | rate-perp intraday D2 window | DATA | gap 1 |
| R68 | cross-regime 'pred' read | DATA | gap 6 |
| R69 | pre-2017 FOMC on ZT | DATA | gap 4 |
| R70 | crypto COT positioning | DATA | gap 5 |
| R71 | ETF flows and the US-session share | DATA | no flow history on disk |
| R72 | CME gap fill | EXH | E1 |
| R73 | option monetisation around CPI / FOMC | EXH | OPTW / O6F |
| R74 | ZT FOMC in sample | SEEN | RELFUT arm (re-routed to R14) |
| R75 | HAR vs corrected house on bn1h | SEEN | SIGNAT arm (re-routed to R04) |
| R76 | stop truth on universe L | SEEN | STOPBN (re-routed to R03) |
| R77 | up-side coupling by era | SEEN | CRYUP (re-routed to R02) |
