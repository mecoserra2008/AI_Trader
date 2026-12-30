# IDEATION-16 2026-12-30e: the overnight and weekend gap on 25 years of ETFs, a self-scaling kill statistic, a trailing co-stop cap, a monthly funding table with venue-specific later reads, desk numbers re-read on Binance and on the trend sleeves' eras, and the book's diversification on 2017-2020 (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the second round priced under charter v4. Section 7 lists 16 exact checks (D-ids) that need no prior. As in IDEATION-15, several of the decision numbers this round can supply (the kill-statistic design, the cluster cap, the gate margin, the TradFi stop options) are replays and simulations of declared rules, so they are D-checks, not hypotheses.

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - research/reports/meta4_2026-12-30.md in full, and the charter v4 paragraph of research/PIPELINE.md at origin ee120a4;
  - research/PIPELINE.md at origin ee120a4: queue 000-13 (including the disk item 000 and the margin-mode item 00) and the full 'Done recently' list through KILLFUT;
  - IDEATION-15 (research/ideation/2026-12-30d_candidates.md and _top20.csv, cc10017), whose format and columns this file follows;
  - the reports dated 2026-12-29 and 2026-12-30. In full: killfut, fundtot, wkcarry, tfsessx, liqall_booknet and meta4. Through their summaries and decision tables (PIPELINE's done list and each report's decision section): costlate_premise, crysess, funddecay, stresscorr, vovrep, tflate, killmon, riskin, ideation14_dchecks, ideation13_dchecks, futpanel, trendhs, tftrait, sessig, tfrisk, costaud, costtrt, stoptape, pktaud, v1ccost and the rest of the 12-29 list;
  - research/hypotheses.yaml at origin ee120a4 (2,760 ids) and the 268 files of research/hypotheses_pending. Every id and programme name proposed below was checked against the registry, the pending blocks, PIPELINE and rounds 1-15 at ee120a4, and none collides. XREGCRY (REP-USHRVAR-XR, OSA-CORR-2160) is running and unregistered at ee120a4; nothing here reuses or overlaps those ids.
- **Data and code hashes** (sha256[:16]): IVV_1d e4aa82ebcd651e38, QQQ_1d 4e2fd81968d5bd75, cotx/raw IVV 78ce5873f0865cb8, QQQ 1283d21a4a8a2cf8, DIA f30027f9165f9d3a, IWM 5ce2c340950ec4ab, TLT e6ec2ff331b348ec, GLD b69ca0fe23b9b81b, BTC-USD fd6eaaa5d6e285b5, BTC_F e0276e143b7920ed; IVV_1h 7e912ac80be03fe4, QQQ_1h 8a7459a6bc672e13 (unchanged since IDEATION-15); v1ccost/er_fund 05ab664f841576d7; bookx/streams 54d7badbf0b34857; bookv1/book_daily_v1c 90d3ae500c360744; trendsr/daily_futures f94488a6fe82e4f0; trendsr/inst_net_V0 146c7d68c931feee; cotx/daily_close 8b725cd17e71bb16; repl2b/fread_bn_origins 1fc231be0087c045. The comparator code pins are IDEATION-15's table (unchanged at ee120a4 for the files reused here) plus the KILLFUT / FUNDTOT / TFSESSX / WKCARRY code frozen at 4eddc11, c1bf656, 4402c7f and 8425430.
- **Light pilot.** Two scripts ran under the governor (`--mb 800 --slots light --threads 1 --name ideation16`), rc 0, under a minute each. They returned schemas, row counts, date ranges, days and Mondays per era, trades per quarter and per tier x era, stream start counts, origin counts, interval mixes, file hashes and four data-QA flag counts. Two conditioners were counted: VIX close > 30 days per year, and Binance decile-extreme funding origins on symbols that Bybit also lists. **No outcome of any candidate was computed:** no gap, variance, ratio, R, slippage, sd, correlation, co-stop rate, funding total, drawdown or kill probability. Pilot errors: the first script failed once on a column name (er_fund's `entry_ms`), was fixed and rerun; a stray shell call to the system Python was stopped before it ran anything. Section 2 has the numbers.
- **Seen before writing (disclosed):** every verdict and number in the reports above, in particular KILLFUT's D-SPRT-XREG table (c 160 -> 315 R; era trade rates and per-trade sd 3.27 / 3.70 -> 4.48 / 4.25; era mean R), D-COSTOP-ERA (0.86 / 0.78 / 0.52 Binance, 0.89 / 0.82 / 0.63 Bybit, HO 0.62 / 0.77), D-DDMETH, FUNDTOT (phi_T 0.58; Binance L +0.33 / +0.27; per-venue fits 0.73-0.76; 8 h cell 0.66; 7-day 0.81), TFSESSX (ES / NQ 1.97 / 1.54; ETF open hour 9.0 / 22.6, gap alone 6.7 / 16.9; Monday arm 12.4 / 70; the hour profile; span ratios), WKCARRY (W 4.3 / 7.2, net 1.3 / 4.7; ES / NQ exact 1h 4.87 / 2.94; the yfinance futures open break of 2025-07), BOOKNET (S_d3 net 0.84; gate blocks 56 %; limits block 84 %) and LIQALL. No overnight gap on daily ETF data, Monday-to-weekday gap ratio, per-trade sd of R by quarter, hold-time correlation by era, stop gap-through rate, monthly funding table, co-stop ratio by 13-week block, crypto-trend vs futures-trend correlation before 2020, printed-sigma bias on Binance or 2027 number was computed for this file.
- Files: this report and `research/ideation/2026-12-30e_candidates_top20.csv` (IDEATION-15's columns; `judged_power` is the realistic power from the pilot counts, section 2).

## 0. Summary

- **Raw ideas screened: 85.** 20 are specified candidates (section 6). 16 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| D | exact check: a replay, a count, a simulation of a declared rule, or arithmetic (section 7) | 16 |
| VAR | folded into a kept candidate or a D-check as an arm | 12 |
| DUP | registered id, finished or running programme, or forward read | 14 |
| LOW | no decision would use the answer | 7 |
| EXH | on the exhausted list | 4 |
| POW | underpowered on the data on disk | 4 |
| DATA | needs a download, a recorder or a code change first (section 9) | 5 |
| SEEN / CLOSED | its target is already seen, or tonight's results settle it | 3 |

- **Seven programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-15). The last column is each programme's prior sum under the charter v3 rule.

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | (v3 prior sum) |
|---|---|---|---|---|---|---|---|---|
| 1 | **TFLONG**: the overnight gap and the weekend gap on 25 years of ETF daily bars (2000-2012, 2013-2025H1, HO), the 2027 reads of the gap level and of the 4h session audit, and the TradFi stop options replayed | REP-ONGAP-ETF | 0.500 | 5 (+3 D) | 1.56 | 1.18 | **1.50** | 0.75 |
| 2 | **DESKXR**: two desk numbers re-read across regimes: the printed daily sigma's bias on Binance 2021-2026, and the stop gap-through tail by era on the trend sleeves' own fills | REP-MRASIG-BN | 0.467 | 2 | 0.77 | 0.47 | **0.61** | 0.38 |
| 3 | **KILLSCALE**: a self-scaling kill statistic for the trend sleeves (does the trailing per-trade scale forecast the next quarter; studentized and re-calibrated SPRTs simulated across eras; a calendar-time crypto unit) | OSA-RSD-ROLL | 0.200 | 2 (+3 D) | 0.46 | 0.32 | **0.57** | 0.23 |
| 4 | **COSTOPX**: the stress co-stop ratio as a moving quantity (a trailing estimate for the cluster cap, a 2027 read, per-coin persistence, and the composition split) | MEC-COSTOP-TRAIL | 0.200 | 3 (+2 D) | 0.61 | 0.26 | **0.56** | 0.35 |
| 5 | **FUNDVEN**: an empirical monthly funding table by venue, interval and side, its 2027 read, and venue / interval / horizon constants read in 2027 (post hoc) | OSA-FUNDTAB-ROLL | 0.200 | 5 (+2 D) | 0.49 | 0.31 | **0.53** | 0.39 |
| 6 | **BOOKXR**: the book's diversification on 2017-2020 crypto history, its vol targeting by era, the V11 sleeve before 2005, and long-history drawdown thresholds and futures cost brackets | REP-V1CP-CORR17 | 0.260 | 3 (+3 D) | 0.59 | 0.45 | **0.48** | 0.31 |
| 7 | **RISKDEC**: the E[R] gate margin, the cross-margin worst case on history, and MM leverage that clears the USD exit | (D only) | - | 0 (+3 D) | - | - | (D) | - |

- **What the screen found before any test:**
  1. **The pending decisions now lack scale, not sign.** Every one of the six named decisions has an exact-check table. What is missing is whether the number those tables rest on stays put when the regime moves:
     - KILLMON's SPRT c doubled between eras because the per-trade sd of R and the entry rate rose. A self-scaling statistic needs the trailing scale to forecast the next one (OSA-RSD-ROLL), and its operating characteristics across eras are a simulation (D-SPRT-STUD, D-SPRT-ROLLC, D-KILL-CRYDAY).
     - The co-stop ratio slid from about 0.87 to 0.52-0.63. A cap at 0.9 covers every era seen; a trailing estimate (MEC-COSTOP-TRAIL) would track it if it forecasts the next quarter. D-COSTOP-FIXSET splits the slide into composition and within-coin change; D-COSTOP-CAP prices each cap.
     - FUNDTOT: no single constant prices totals across venues. Its own fits per venue, interval and horizon are post hoc, so they can only be read in 2027 at 0.03. The non-post-hoc option is the empirical monthly table (OSA-FUNDTAB-ROLL), which the FUNDTOT null branch named.
     - TradFi stops: TFSESSX supported the session factor and the open allowance across instruments, but the intraday history starts in 2024 and WKCARRY's weekend factor turned out regime-dependent. The disk holds 25 years of daily ETF bars with opens: the overnight gap (the bulk of the open allowance, three quarters of the open-hour variance in TFSESSX) and the Monday gap can be read in three eras (REP-ONGAP-ETF, MEC-WKGAP-ETF).
     - E[R] gate: BOOKNET showed per-trade netting destroys the sleeves; what margin rule to use is a replay (D-PRIORNET-MARGIN).
     - Liquidation: margin mode is the user's to confirm; what is left is the cross-margin worst case on history (D-XMARGIN-STRESS) and an MM leverage table (D-MMLEV-SET).
  2. **The longest histories are shorter than they look.** Continuous futures in cotx start in 2000 (DX 1971 and PL 1997 are the exceptions), so no V11 analog before 2000 exists on disk. BOOKX has 2-5 streams with four years of history at any origin before 2005 (23-33 from 2005), so the D-DDMETH quantile mapping cannot be tested on pre-2008 origins with power. The S&P 500 and Nasdaq-100 index opens are stale before 2013 (open equal to the previous close on 2,705 of 3,791 S&P days in 1985-1999 and 1,693 of 3,269 in 2000-2012). The ETF opens are clean (0-2 stale opens per era on IVV, QQQ, DIA and IWM). Crypto history before 2020 is ETHUSDT spot 1h from 2017-08 in the lake, BTC-USD daily from 2014-09 and CME BTC futures daily from 2017-12.
  3. **One data surprise for TFLONG's premise.** The ETF daily open never equals the 1h bar's 09:30 open to 1 bp (0 of 729 IVV days and 6 of 729 QQQ days, 2024-2026). It may be the opening auction against the first print, or a stamping convention. D-ETFOPEN-QA must settle it before any gap is computed; the result does not change the claim, which uses one definition throughout.
  4. **Most book-survivor replications on longer histories are DUP, POW or DATA.** The kept ones: the crypto-vs-futures trend correlation on 2017-2020 (REP-V1CP-CORR17, about 1,200 days, 85 VIX > 30 days, mostly March-May 2020), the book's vol targeting by era (AUD-V1CP-VOLX), and the V11 sleeve on 2000-2004 as an honestly priced edge (REP-V11-PRE05, power about 0.2).
  5. **XFUND already covered the cross-venue funding spread pair** (D-XFUND-1); a monetisation of FUNDTOT's venue persistence gap is DUP.
- **Recommended first three** (section 8):
  1. **TFLONG** (D-ETFOPEN-QA premise; register its two 2027 reads before 2027-01-04; run). About 1.5 h, light.
  2. **KILLSCALE's D-checks with RISKDEC** (simulations, 2-3 h; must end by 20:30 UTC or start after 01-01 02:00).
  3. **COSTOPX and FUNDVEN registrations** (their 2027 reads before 2027-01-04), then their runs; DESKXR and BOOKXR after.
- **Expected yield, honestly.**
  - The 20 priors sum to **4.47** under v4 (2.42 under v3). Weighted by the pilot's realistic power, they sum to **2.99**.
  - The top of the list is again measurement replications of mechanical facts with large expected effects: the overnight gap level, its 2027 read and the printed-sigma bias. **A strict survival on these is not an edge.** They license an allowance size or a read-out label.
  - Read it as **2-4 strict supports now** (TFLONG, DESKXR, MEC-HOLDR-XR), **1-2 among the own-structural forecasts** (OSA-RSD-ROLL, MEC-COSTOP-TRAIL, OSA-FUNDTAB-ROLL each have power 0.3-0.55), and the rest in July 2027.
  - No candidate is a trading rule or an 'X beyond Y's history' forecast. Five post hoc or edge ids are priced at 0.03.
  - The kill, cap, margin and stress outputs are numbers, not verdicts.

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across regimes, audit 0.30, own structural 0.20 | Kinds kept: replication 3 (REP-ONGAP-ETF, its later read, REP-MRASIG-BN), mechanical 4 (one a later read), audit 3 (one a later read), own structural 4 (three now, one later read), trait across regimes 1, post hoc / edge 5. **Counter-readings disclosed:** REP-V1CP-CORR17 could be read as a replication (its parent D-V1CP-STRESS is a descriptive D-check, not a survivor, so mechanical 0.26 is used); MEC-HOLDR-XR's pooled value (rho 0.62-0.65) is seen, its era rows are not (kept at the mechanical cap, flagged); OSA-FUNDTAB-ROLL's segment totals were seen at fixed constants, its month-by-month calibration was not (kept at 0.20, flagged); REP-COSTOP-L reads a level from a descriptive parent (mechanical) |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | Five ids at 0.03: OSA-FPHI-8H-L, OSA-FPHI-7D-L and OSA-FPHI-BN-L (constants chosen from FUNDTOT's arms after its result), OSA-TFWIN-FACT (an allowance fitted on the ES hour profile that TFSESSX printed for both segments) and REP-V11-PRE05 (a direction claim on the V11 sleeve). No overlay, event, monetisation or 'X beyond Y' candidate is kept; the one monetisation screened is DUP of XFUND |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even; no candidate claims a return except REP-V11-PRE05, priced as an edge |
| IP-1 uses the premise pilot's power | Every judged power here comes from section 2's counts and is a placeholder that each premise restates. MEC-WKGAP-ETF and OSA-RSD-ROLL carry the round's least certain power (fat tails; few quarters) |
| PS-1(d): a null simulation of the registered metric with the real design | Per programme:<br>- **TFLONG**: a no-overnight-information null (gap variance = c x one cash hour) recovers G = c; a no-weekend-news null gives M = 1; daily ETF rows keep their real calendar, holidays and half-days;<br>- **DESKXR**: an EWMA-calibrated null (returns drawn from the printed sigma with the real intraday profile removed) gives B = 0; a no-slip null (fills at the stop) gives a zero gap-through share, and the 1h-bar gap rule is checked against a simulated path with known slips;<br>- **KILLSCALE**: on iid-normal R with a known sd the trailing forecast's log ratio is 0 up to the chi-square small-sample bias, which the premise states; the studentized SPRT on a known-scale null holds its false-kill rate;<br>- **COSTOPX**: a constant-ratio null (co-stop indicators drawn at a fixed rate per class) gives a trailing-forecast error equal to sampling noise and per-coin partial 0 (STRESSCORR's u-transform lesson: no ratio of two noisy rates enters a rank statistic without the null check);<br>- **FUNDVEN**: an AR(1) funding null with a known, slowly drifting phi gives the table's ratio 1 when the drift is zero and a stated bias when it is not;<br>- **BOOKXR**: two independent trend streams give rho 0 with the HAC interval at nominal width; the vol ratio on a constant-vol null is 1 |
| SC-2 annotation rows | Not triggered by this file. MEC-HOLDR-XR's parent finding (D-KILL-1R) has no mistake entry calling it an artefact |
| PS-1 premise step | Each programme's D-P step reproduces its comparator before registering:<br>- **TFLONG**: TFSESSX's gap-alone 6.67 / 16.9 rebuilt from 1h bars; D-ETFOPEN-QA; SESSIG / TFRISK's AUD-SIG-TF4H 2.77x / 1.94x rebuilt for the later read;<br>- **DESKXR**: MRA-SIG-2's B rebuilt on Bybit with modelrisk.sig; READAUD's filler rule on bn1h; STOPTAPE / LIQALL tier slip tables reproduced;<br>- **KILLSCALE**: D-SPRT-XREG's 160.4 / 315.3 R and 128.8 / 251.6 R rebuilt exactly (KILLFUT's float64 path);<br>- **COSTOPX**: D-COSTOP-ERA's eight cells rebuilt exactly from rep_rows / corr_rows;<br>- **FUNDVEN**: FUNDTOT's phi_T 0.58 and its segment L values rebuilt;<br>- **BOOKXR**: book_daily_v1c reproduced; WS16 spec A signals on ETHUSDT spot reproduce the Bybit-perp signals on the overlapping 2020-2021 dates within a stated tolerance |
| PS-1 proxy rule (b) | Named proxies: the ETF daily open for the 09:30 open (D-ETFOPEN-QA); open-to-close variance / 6.5 for 'one average cash hour' on daily data; WS16 spec A applied to ETHUSDT spot for the crypto sleeve before perps; the 1h-bar open beyond the stop for stop gap-through (a lower bound on slippage: intrabar slip is invisible at 1h) |
| TW-1 | Nothing is tuned on outcomes. The kill boundaries are set at a declared false-kill rate on simulations; the co-stop and funding tables use trailing windows fixed in advance (52 weeks; 90 days); the session allowance in OSA-TFWIN-FACT is fitted on ES / NQ IS only |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | Only REP-V11-PRE05 is a return claim, and it is a measurement of an existing sleeve, not a new rule: `tier3a_eligible: false` for every id |
| Exhausted list | Screened out (EXH): a VIX-conditioned weekend factor (macro for TradFi session vol, XMACRO); option-implied stress for the cluster cap; vol-forecast sizing of the FUT sleeve (VOLMON); selecting futures markets by past trend Sharpe (TRENDHS closed it) |
| Principle 1 (LLM never backtested) | No candidate scores an LLM decision. Packet text is not touched |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| ETF daily OHLC with opens | data/research/cotx/raw (IVV, QQQ, DIA, IWM, TLT, IEF, GLD, SLV, USO, UNG, ...), data/raw/ext IVV_1d / QQQ_1d | IVV from 2000-05-19, QQQ 1999-03-10, DIA 1998-01-20, IWM 2000-05-26, TLT / IEF 2002-07-30, GLD 2004-11-18, SLV 2006-04-28, USO 2006-04-10, UNG 2007-04-18, all to 2026-12-21; **days per era: 3,168-3,269 (2000-2012) and 3,142 (2013-2025H1) for the four equity ETFs; HO 121; Mondays 595-614 / 588 / 24**. Stale opens (open = previous close): IVV 0 / 0, QQQ 2 / 0, DIA 0 / 0, IWM 0 / 0, TLT 1 / 1; GLD 26 / 13, USO 16 / 56, SLV 22 / 108 (non-equity arms only). Open = close: 8-32 per era per ETF | TFLONG (REP-ONGAP-ETF, MEC-WKGAP-ETF, -L) |
| index daily | data/raw/ext IDX_SPX_1d (1928-), IDX_NDX_1d (1985-), IDX_VIX_1d (1990-) | **S&P 500 open = previous close on 2,705 / 3,791 days (1985-1999), 1,693 / 3,269 (2000-2012), 69 / 3,142 (2013-2025H1)**; NDX 3,077 / 44 / 0 | index opens unusable before 2013 (VAR arm from 2013 only); closes usable for D-DDMETH-LONG |
| ETF daily open vs 1h 09:30 open | ext IVV_1h / QQQ_1h joined with cotx/raw daily | **matches within 1 bp: IVV 0 / 235 (2024), 0 / 250 (2025), 5 / 244 (2026); QQQ 0 / 0 / 1** | D-ETFOPEN-QA must identify the convention first |
| VIX > 30 days (conditioner) | IDX_VIX_1d | 2017 0, 2018 5, 2019 0, 2020 80; 2021 6, 2022 48, 2024 1, 2025 12, 2026 3; earlier: 2008 79, 2009 111, 2011 75 | REP-V1CP-CORR17 stress arm (85 days in 2017-2020) |
| ES / NQ 1h, ETF 1h, 5m | data/raw/ext | as IDEATION-15 (13,738 bars from 2024-08; 5,079 ETF bars from 2024-01); 5m files hold about 60 days | D-TFWIN-HIT, D-WKND-OPT, OSA-TFWIN-FACT |
| futures daily | cotx/daily_close (29 continuous contracts; **start 2000 except DX 1971 and PL 1997**), cotx/raw (57 markets), trendsr daily_futures (2002-07-31 .., 6,289 rows), inst_net_V0 (40 instruments, 2000-01-03 .., 6,970 rows) | no V11 analog before 2000 possible | REP-V11-PRE05 (2000-01 .. 2005-02 only), D-FUTCOST-AR, D-V11-PRE05-QA |
| BOOKX streams | bookx/streams.parquet (sid, date, r) | streams starting by 1997 / 1999 / 2001 / 2003 / 2004 / 2008: **2 / 4 / 23 / 29 / 33 / 158**; streams with >= 4 years of history at a 2001-2008 origin: 2, 4, 4, 5, 23, 28, 29, 33 | the pre-2008 drawdown-mapping test is POW; D-DDMETH-LONG uses long single series instead |
| WS16 trend trades | v1ccost/er_fund.parquet | 4,941 trades; per era and spec: 2021-22 A 564 / B 703, 2023-24 782 / 951, 2025-26H1 677 / 884, HO 157 / 187; **per quarter 46-195 (2021Q3 ..), 5-8 before 2021**; stop exits by tier and era: liquid 130 / 208 / 249 / HO 43, **mid 222 / 400 / 350 / 71**, illiquid 251 / 260 / 150 / 73; `gap` flag present on 2,407 stop exits; hold_h on 4,905 | OSA-RSD-ROLL, MEC-HOLDR-XR, AUD-STOPGAP-XR, D-SPRT-*, D-PRIORNET-MARGIN |
| book daily | bookv1/book_daily_v1c (v1c, v1b, v1cP, v1bP) | 2,182 days, 2021-01-01 .. 2026-12-22 (365-366 per year) | AUD-V1CP-VOLX |
| crypto before 2020 | lake Binance 1h (**ETHUSDT spot only**: 3,276 rows in 2017, 8,656-8,767 per year 2018-2025, 5,089 in 2026); cotx/raw BTC-USD daily (2014-09-17 .., 4,480 rows), BTC_F daily (2017-12-18 .., 2,268) | ETH from 2017-08; BTC daily from 2014 | REP-V1CP-CORR17 |
| Binance 1h perps | casclong/bn1h (180 files), by1h (775) | as IDEATION-15: units with >= 2,000 bars 2021-22: 36, 2023-24H1: 56, 2024-07 .. 2026-06: 170; HO 165 / 157 | REP-MRASIG-BN, TRT-COSTOP-XR |
| co-stop rows | stresscorr/rep_rows (21,707 coin-origins, Binance), gateaud/corr_rows (5,929, Bybit); stresscorr osa_rows IS / HO (40,897 / 15,069) | origins per era as D-COSTOP-ERA (Binance 84 / 105 / 69 / HO 20; Bybit 78 / 105 / 69 / 20) | MEC-COSTOP-TRAIL (about 17 rolling 13-week IS blocks per venue after a 52-week warm-up), REP-COSTOP-L, TRT-COSTOP-XR |
| Binance funding origins | repl2b/fread_bn_origins | 137,292 origins, **2021-04-01 .. 2026-11-23, 68 months**, 178 symbols, all 178 also on Bybit allperp; decile extremes since 2024-12 on those symbols: **13,281** (IS 10,119, HO 3,162; 716 days; 4 h 7,946, 8 h 5,160, 1 h 171) | OSA-FUNDTAB-ROLL; OSA-FPHI-BN-L needs a refresh (data gap 3) |
| Bybit allperp funding | allperp/funding (ts, rate) | 1,127 files, 2024-12-01 .. 2026-12-30; intervals 8 h 601, 4 h 447, 1 h 60, 2 h 18 | OSA-FUNDTAB-ROLL, OSA-FPHI-8H-L, OSA-FPHI-7D-L |
| lake mark / OI / LS | lake bars price_type=mark, open_interest, ls_ratio | **2026 only** | mark-vs-last across regimes is DATA |
| resources | disk, RAM | **27.4 GB free disk**; about 5.9 GB free RAM at 09:30 UTC, one light slot busy (XREGCRY) | data gap 1 |

## 3. Method

- **Generation.**
  1. For each pending decision (H-WS16 kill version, K2 / FcP threshold method, FUT and book kill design, stress cluster cap, stop cap, TradFi session factor / 09:30 allowance / weekend carry, funding cost line, PRIOR_NET_R margin, margin mode and MM exits), what number the exact-check table rests on, and whether that number moves across regimes.
  2. For each measured survivor that feeds the book or the risk engine, which longer history on disk holds the same quantity (section 2 shows how much shorter than expected most are).
  3. For each finished programme tonight, its 'needs its own id' sentences: the self-scaling statistic (KILLFUT), the venue, interval and horizon constants and the shorter funding window (FUNDTOT), the regime-dependent weekend factor (WKCARRY), the window allowance and the 4h holdout (TFSESSX), the FUT cost line and the gate margin (BOOKNET).
- **Screens, in order:** a decision uses the answer; novelty against the registry, the pending blocks, PIPELINE and rounds 1-15; the exhausted list; a measurable truth on disk; power from pilot counts; look-ahead and seen data; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-15.
- **Realistic power.** From the pilot's days, Mondays, trades, quarters, origins and units per segment: ratio statistics with day- or week-cluster SEs scaled from the parents' intervals; parents' effects shrunk by a third (META3); joint power = product of the segments' powers. META4: ideation power is right on average and off by about 1.4x for a single id, so every figure here is a placeholder the premise restates.
- **Statistics (house rules):** log returns and log ratios; ratios of sums with cluster bootstraps (2,000) and delta-method companions; Spearman with unit or week bootstraps; TOST for equivalence bands; HAC for correlations of daily streams; Holm within a programme; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading; MDE = 2.49 x SE.
- **Segments.** IS / HO split at 2026-07-01. The ETF daily data give two IS eras (2000-2012, 2013-2025H1) and a holdout. The trend-sleeve data give three IS eras (2021-22, 2023-24, 2025-26H1). Later reads are one clean_holdout row on 2027 H1.
- **Where a number has an exact answer it is a D-check:** kill-rule operating characteristics, cap replays, gate replays, stress windows against a config parameter, leverage arithmetic, QA.

## 4. The pending decisions, and what is left of each

**What changes a decision, what is answered, what is left** (published numbers; no data read for this table):

| pending decision | answered by | what is left | form here |
|---|---|---|---|
| H-WS16 kill version (user) | KILLMON, KILLFUT (SPRT 10 % / 0.70-0.76 on its own sample; c doubles 2020-23 -> 2023-26; whole-sample c gives 0.17-0.21 false kills under 2023-26) | a statistic whose false-kill rate does not depend on the era's trade rate and dispersion; whether the trailing scale forecasts the next one | **OSA-RSD-ROLL, D-SPRT-STUD, D-SPRT-ROLLC, D-KILL-CRYDAY**; MEC-HOLDR-XR (the exit-order bias across eras) |
| FUT and book kill designs (user) | KILLFUT (calibrated rules era-stable on FUT, 0.07-0.13) | nothing measurable on a longer history: continuous futures start in 2000 | none (DATA: R84) |
| K2 / FcP threshold method (user) | D-DDMETH (bootstrap q97 / q99.8 for a true 5 % / 1 %) | whether the mapping holds before 2008 | **D-DDMETH-LONG** (long single series); the BOOKX test is POW |
| stress cluster cap (user) | D-COSTOP-ERA (0.86-0.89 -> 0.52-0.63) | a trailing estimate's forecast skill; composition vs regime; a 2027 level; per-coin persistence; the cap's cost | **MEC-COSTOP-TRAIL, REP-COSTOP-L, TRT-COSTOP-XR, D-COSTOP-FIXSET, D-COSTOP-CAP** |
| funding cost line (desk) | FUNDDECAY, FUNDTOT (no single constant; Bybit 0.58 held on Bybit's next half-year, seen) | option (c) the monthly table, tested; options (a) venue / interval / horizon constants read in 2027; the arithmetic of each option on E[R] and the xs prints | **OSA-FUNDTAB-ROLL, -L, OSA-FPHI-8H-L, -7D-L, -BN-L, D-FUNDVEN-ARITH, D-BNFUND-FEED** |
| TradFi session factor (user) | TFSESSX (cash factor ~2 across instruments; off-hour factors perp-fitted; 4h HO undecided) | a 2027 read of the 4h audit on the perps | **AUD-SIG-TF4H-L** |
| 09:30 allowance (user) | TFSESSX (open hour 9-23x; three quarters overnight gap; span rule supported, post hoc) | the overnight gap's level across regimes on 25 years of data; the window allowance as an alternative to the rule; the options' costs | **REP-ONGAP-ETF, -L, OSA-TFWIN-FACT, D-TFWIN-HIT** |
| weekend carry (user) | WKCARRY (commodity W 4.3 / 7.2, regime-dependent; ES / NQ exact 4.87 / 2.94) | stock / ETF weekend gap across regimes; widen vs flatten priced | **MEC-WKGAP-ETF, D-WKND-OPT** |
| PRIOR_NET_R margin (user) | BOOKNET (per-trade netting blocks 56 %, the best trades) | a sleeve-level margin rule and its blocking share | **D-PRIORNET-MARGIN** |
| margin mode, MM exits (user) | LIQALL | cross-margin worst case against history; MM leverage table | **D-XMARGIN-STRESS, D-MMLEV-SET** |
| FUT cost line before a server package (user) | BOOKNET (no FUT cost measured; x1.5 sensitivity -0.038) | a measured bracket | **D-FUTCOST-AR** (a proxy bracket); a real measurement is DATA |
| printed daily sigma read-outs (desk) | MRA-SIG-2 (Bybit, strict) | whether the bias is venue-general | **REP-MRASIG-BN** |
| stop-slip budgets (user) | COSTAUD, STOPTAPE (December tape; mid p99 52 bp) | whether the tail is a December artefact: the 1h-bar gap-through floor by era | **AUD-STOPGAP-XR** |

**Book survivors on longer histories: what the disk allows**

| survivor | longest history holding the quantity | form here |
|---|---|---|
| crypto / FUT clusters uncorrelated (D-V1CP-STRESS 0.01; VIX > 30 +0.21) | ETHUSDT spot 1h 2017-08 .., BTC-USD daily 2014-09 .., V11 daily 2002 .. | **REP-V1CP-CORR17** (2017-09 .. 2020-12) |
| book vol near target (v1cP 10.0-10.1 %) | book_daily 2021-2026 | **AUD-V1CP-VOLX** (by era) |
| V11 expectation ~0.47 (D-V11-PARAM, TRENDHS) | inst_net_V0 2000-01 .. | **REP-V11-PRE05** (edge, 0.03) |
| trend R rises with holding time (D-KILL-1R) | er_fund 2021-2026 | **MEC-HOLDR-XR** |
| co-stop ratio (REP-CORRST-BN) | bn1h 2021 .. | COSTOPX |
| per-market V11 Sharpe (does not persist) | closed (TRENDHS) | EXH |
| drawdown mapping (D-DDMETH) | BOOKX pre-2008: 2-5 streams | POW; D-DDMETH-LONG on single series |

## 5. Screening results

- **D (16 raw ideas).** Section 7.
- **VAR (12):**
  1. TLT, GLD, SLV, USO overnight-gap arms (REP-ONGAP-ETF arm; stale opens disclosed);
  2. S&P / Nasdaq-100 index opens from 2013 only (REP-ONGAP-ETF arm);
  3. post-holiday gaps (MEC-WKGAP-ETF arm);
  4. the entry-rate forecast (OSA-RSD-ROLL arm);
  5. the same-day design-effect forecast (OSA-RSD-ROLL arm);
  6. Bybit's lake coins as a same-code control (REP-MRASIG-BN arm);
  7. the hour-of-day pattern on Binance (REP-MRASIG-BN arm, the MRA-SIG-2-HOD analog);
  8. illiquid tier at 60 bp and liquid at 10 bp (AUD-STOPGAP-XR arms);
  9. BTC-USD daily trend vs V11 2014-2017 (REP-V1CP-CORR17 arm);
  10. VIX > 30 days, 2018-2020 (REP-V1CP-CORR17 arm);
  11. altcoin turnover share as a descriptive co-stop conditioner (MEC-COSTOP-TRAIL arm, no verdict);
  12. 4 h vs 8 h and Deribit cells of the monthly table (OSA-FUNDTAB-ROLL arms).
- **DUP (14):**
  1. per-coin vol-of-vol on Binance (REP-VOV-BN);
  2. the 4h RS flag on Binance (H-REP-RSF-BN);
  3. co-stop ratio by era (D-COSTOP-ERA);
  4. SPRT across eras (D-SPRT-XREG);
  5. FUT and book kill rules (D-KILL-FUT, D-KILL-BOOK);
  6. drawdown methods on BOOKX (D-DDMETH);
  7. ES / NQ cash-hour excess and the ETF open hour (REP-TFSESS-ES, REP-TFOPEN-ETF);
  8. commodity and equity-index futures weekend gaps (REP-SUNGAP-FUT and its arms);
  9. Bybit total phi in 2027 (OSA-FPHI-TOTAL-L);
  10. the rolling trend funding term (OSA-ERFUND-ROLL);
  11. the 09:30 span rule in 2027 (MEC-TFOPEN-SPAN-L) and the 1h session sigma in 2027 (AUD-TFSIG-SESS-L, AUD-SIG-TFSESS-L);
  12. crypto cash-hour share across regimes and the 2,160 h window (XREGCRY, running);
  13. the stop-cap floor's 2027 read (AUD-STOPCAP-F025-L); v1c' vol and correlation forward (AUD-V1CP-VOL-L, AUD-V1CP-CORR-L);
  14. a cross-venue funding monetisation of FUNDTOT's persistence gap (XFUND D-XFUND-1, the XF-DN pair).
- **LOW (7):**
  1. an alt-long / BTC-short stress hedge from the co-stop decline (no pending decision; an edge at 0.02);
  2. per-trade sd of R against market vol (R is stop-normalised, so market vol should not set it);
  3. the ES 5m within-hour open profile (about 60 days, one regime);
  4. K1 repeated every 100 days (KILLFUT's arm: useless);
  5. rolling-Sharpe kill variants (KILLFUT: unusable);
  6. per-class FUT kill rules (KILLFUT's arm: same power);
  7. group-sequential look schedules (KILLFUT: rules about equal).
- **EXH (4):** a VIX-conditioned weekend factor (XMACRO); option-implied stress for the cluster cap; vol-forecast sizing of the FUT sleeve (VOLMON); selecting futures markets by past Sharpe (TRENDHS).
- **POW (4):** the q97 drawdown mapping on pre-2008 BOOKX origins (2-5 streams); a per-ETF overnight-gap trait across regimes (n 8-10); crypto trend on BTC-USD daily 2014-2020 as an edge (tens of trades); a self-scaled SPRT read on the clean holdout alone (344 trades).
- **DATA (5):** mark-vs-last stop crossings across regimes (lake mark bars only 2026); historical Bybit mmr tiers; a measured FUT execution cost (quotes or a broker schedule); a V11 analog before 2000 (continuous contracts start in 2000); per-symbol TradFi intraday history before 2024 (carried).
- **SEEN / CLOSED (3):** a sleeve-level PRIOR_NET_R audit by era (KILLFUT printed the era means); a single total phi across venues (OSA-FPHI-TOTAL contradicts); futures off-hour factors for perps (OSA-TFSESS-XFER: off-hours fail).

## 6. Full specifications, top 20 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | REP-ONGAP-ETF | TFLONG | replication | 0.500 | 2 | 0.85 | 1 | 0.870 | 0.80 | yes |
| 2 | MEC-WKGAP-ETF | TFLONG | mechanical | 0.260 | 2 | 0.85 | 1.5 | 0.472 | 0.55 | yes |
| 3 | REP-ONGAP-ETF-L | TFLONG | replication (later read) | 0.467 | 1.5 | 0.6 | 0.5 | 0.430 | 0.85 | yes |
| 4 | REP-MRASIG-BN | DESKXR | replication | 0.467 | 1 | 0.85 | 1 | 0.417 | 0.75 | yes |
| 5 | MEC-HOLDR-XR | KILLSCALE | mechanical | 0.260 | 1.5 | 0.95 | 0.5 | 0.381 | 0.99 | yes |
| 6 | OSA-RSD-ROLL | KILLSCALE | own structural vs alternative | 0.200 | 2 | 0.9 | 1 | 0.380 | 0.30 | yes |
| 7 | AUD-STOPGAP-XR | DESKXR | desk audit | 0.300 | 1.5 | 0.8 | 1 | 0.380 | 0.40 | yes |
| 8 | OSA-FUNDTAB-ROLL | FUNDVEN | own structural vs alternative | 0.200 | 2 | 0.85 | 1 | 0.360 | 0.55 | yes |
| 9 | MEC-COSTOP-TRAIL | COSTOPX | own structural vs alternative | 0.200 | 2 | 0.85 | 1 | 0.360 | 0.35 | yes |
| 10 | REP-V1CP-CORR17 | BOOKXR | mechanical | 0.260 | 1.5 | 0.75 | 1 | 0.312 | 0.90 | yes |
| 11 | AUD-SIG-TF4H-L | TFLONG | desk audit (later read) | 0.300 | 1.5 | 0.6 | 0.5 | 0.280 | 0.75 | yes |
| 12 | AUD-V1CP-VOLX | BOOKXR | desk audit | 0.300 | 1 | 0.9 | 0.5 | 0.280 | 0.70 | yes |
| 13 | OSA-FUNDTAB-ROLL-L | FUNDVEN | own structural (later read) | 0.200 | 2 | 0.6 | 0.5 | 0.250 | 0.70 | yes |
| 14 | REP-COSTOP-L | COSTOPX | mechanical (later read) | 0.260 | 1.5 | 0.6 | 0.5 | 0.244 | 0.60 | yes |
| 15 | TRT-COSTOP-XR | COSTOPX | trait across regimes | 0.150 | 1 | 0.85 | 1 | 0.147 | 0.25 | yes |
| 16 | OSA-TFWIN-FACT | TFLONG | post hoc re-test | 0.030 | 2 | 0.85 | 1 | 0.071 | 0.60 | yes |
| 17 | REP-V11-PRE05 | BOOKXR | edge (direction) | 0.030 | 1.5 | 0.7 | 1 | 0.052 | 0.20 | yes |
| 18 | OSA-FPHI-8H-L | FUNDVEN | post hoc re-test (later read) | 0.030 | 1.5 | 0.6 | 0.5 | 0.037 | 0.70 | yes |
| 19 | OSA-FPHI-7D-L | FUNDVEN | post hoc re-test (later read) | 0.030 | 1.5 | 0.6 | 0.5 | 0.037 | 0.60 | yes |
| 20 | OSA-FPHI-BN-L | FUNDVEN | post hoc re-test (later read) | 0.030 | 1.5 | 0.3 | 0.5 | 0.024 | 0.60 (0 without data gap 3) | yes |

Analyst priors and the v3 equivalents are in the CSV (`analyst_prior`, `prior_v3`). Families are registry labels mapped by research/ledger/trials.yaml: DESKAUD maps to FORECAST (COSTLATE's slip: do not write FORECAST as a registry label; it maps to OTHER). The D-ids are descriptive (DESKAUD, no trial count). **Every id is cross-regime by construction:** each has two or more eras of llm_in_sample data, or is a 2027 read of a quantity first measured in 2026 or earlier.

---

### 1. REP-ONGAP-ETF (TFLONG primary): does the overnight gap carry more than an average cash hour of variance in every era since 2000?

- **Claim.** TFSESSX's REP-TFOPEN-ETF found that about three quarters of the first cash hour's variance on IVV / QQQ / NVDA / TQQQ is the overnight gap (gap alone 6.67x IS / 16.9x HO a median cash hour, 2024-2026). On daily bars since 2000, the close-to-open gap carries more than one average cash hour of variance: G = mean(g^2) / (mean(oc^2) / 6.5) > 1.0, with g = ln(open / previous close) and oc = ln(close / open), pooled over IVV, QQQ, DIA and IWM, in 2000-2012, 2013-2025H1 and the holdout.
- **H0 / H1.** G <= 1.0 / G > 1.0 with day-cluster p < 0.05 in every segment. Pre-stated smaller effect 1.5. Contradicts iff ub95 < 1.0 in a segment. The level per era is reported as the decision number, whatever the verdict.
- **Comparator.** tfsessx's gap-alone arm (rebuilt in the premise from the 1h bars, 2024-2026); TRT-TFGAP; WKCARRY's lesson that a gap measured on a settlement close contains ordinary trading (ETF closes are 16:00 ET last trades and opens are 09:30 ET, so here the gap is the closed session only).
- **Data.** cotx/raw IVV / QQQ / DIA / IWM daily (3,168-3,269 days in 2000-2012, 3,142 in 2013-2025H1, 121 in HO; 0-2 stale opens per era). **D-ETFOPEN-QA first**: the daily open never matched the 1h 09:30 open to 1 bp in the pilot.
- **Arms.** TLT, GLD, SLV, USO (underlyings trade overnight; stale opens disclosed); S&P and Nasdaq-100 index opens from 2013; Mondays and post-holiday days (feeds MEC-WKGAP-ETF); per ETF.
- **Test.** Ratio of sums; day-cluster stationary bootstrap (2,000) and a delta-method companion; each segment must pass.
- **PS-1(d).** A null in which the gap has the variance of c cash hours, on the real calendar and with the real fat tails, recovers G = c; at c = 1 the rule passes at most 5 %.
- **Family.** DESKAUD -> FORECAST.
- **Prior.** Analyst 0.75: a closed session of 17.5 h carrying more than one average trading hour of variance is near-certain for index ETFs in every era since 2000; the open question is whether 2000-2012 (pre-HFT, wider opening auctions, the 2008 crash) shows the same order of size. 0.75 / 1.5 = 0.50 (cap).
- **Realistic power.** About 3,100 days x 4 ETFs per IS era: ratio SE about 0.08-0.12 under fat tails, power about 0.95 per era at 1.5; HO 121 days: SE about 0.3, power about 0.9 at the 2024-2026 level. Joint 0.80 after the QA risk.
- **Cost break-even.** At G >= 1, a stop held through the open needs an allowance of at least sqrt(1 + G / (k^2 H)) on the stop distance (k sigma, H hours): about 1.03x at k = 3, H = 4 when G = 1, and 1.2x at G = 6.
- **Decision changed.** The size of the 09:30 allowance for TradFi stops held overnight (TFTRAIT / TFSESSX user item), and whether that allowance must be regime-scaled.
- **Null teaches.** The 2024-2026 gap is a regime feature: size the allowance on recent data only and re-measure it.

### 2. MEC-WKGAP-ETF (TFLONG): does the weekend gap carry more variance than a weekday overnight gap on stock ETFs?

- **Claim.** M = mean(g^2 on Mondays) / mean(g^2 Tuesday-Friday) > 1.25, pooled over IVV / QQQ / DIA / IWM, in 2000-2012 and 2013-2025H1 (HO reported, 24 Mondays). Post-holiday gaps an arm.
- **H0 / H1.** M <= 1.25 / M > 1.25 with week-cluster p < 0.05 in both IS eras. Contradicts iff ub95 < 1.25 in an era.
- **Comparator.** TFSESSX's descriptive Monday arm (12.4 / 70 vs 7.9 / 14.2 on 1h bars, 2024-2026); SESSIG's post hoc stock / ETF reopen 2-4x; WKCARRY's equity-index futures arm (W 1.53 / 3.36). The classic result (French and Roll, 1986) is that weekend variance is far below three weekdays' and near one weekday's.
- **Data.** As REP-ONGAP-ETF; 595-614 / 588 Mondays per era per ETF.
- **Prior.** Analyst 0.45: the literature argues for a modest excess at best; the 2024-2026 arm argues for a large one. 0.45 / 1.5 = 0.30, capped **0.260** (mechanical).
- **Realistic power.** Ratio SE about 0.12-0.15 per era (Monday gaps are fat-tailed: 2008, 2020, 2025-04): power about 0.75 per era at 1.6; joint **0.55**.
- **Cost break-even.** At M >= 1.25, a stop carried over a stock or ETF weekend meets a reopen at least 1.12x the weekday overnight sd.
- **Decision changed.** The weekend-carry rule for stock and ETF perps (widen or flatten; SESSIG user item). WKCARRY answered for commodities only.
- **Null teaches.** Weekend news on US equities is no larger than a weekday night's: no extra weekend allowance for stock and ETF stops beyond the overnight one (the perps' frozen-index weekend is a separate matter).

### 3. REP-ONGAP-ETF-L (TFLONG, later read)

- **Claim.** REP-ONGAP-ETF's statistic, frozen at its run, gives G > 1.0 with day-cluster p < 0.05 on IVV / QQQ / DIA / IWM over 2027-01-04 .. 06-25. Read on or after 2027-07-06. Registered before 2027 data.
- **Prior.** Analyst 0.70 (parent REP-TFOPEN-ETF is a strict survivor) -> **0.467** (replication).
- **Realistic power.** About 120 days x 4 ETFs; SE about 0.3: 0.85, conditional on a refreshed daily file (the premise names the producer; data gap 4).
- **Decision changed.** Keeps or retires a regime-scaled open allowance (user). **Null teaches.** The 2026 gap level was a regime artefact.

### 4. REP-MRASIG-BN (DESKXR primary): is the printed daily sigma's bias venue-general?

- **Claim.** MRA-SIG-2 (strict, Bybit universe L, lake history 2020-2026) found the desk's printed daily sigma (1h robust_bc sigma_risk_next x sqrt(24)) biased against realised next-24 h variance by at least 0.10 log points. On Binance 1h perps the same statistic B = ln(sum y / n), y = RV24 / (24 sigma_1h^2), has |B| >= 0.10 with the same sign, in 2021-01 .. 2026-06 and in the holdout.
- **H0 / H1.** As MRA-SIG-2's rule with its sign fixed from the Bybit result. Contradicts iff the 90 % interval lies inside (-0.10, 0.10) in a segment, or the sign reverses significantly.
- **Comparator.** modelrisk.sig.build_panel (MRA-SIG-2, frozen), MRA-SIG-2-HOD, MRA-SIG-2-L (the Bybit later read).
- **Data.** casclong/bn1h with READAUD's filler rule and the refresh rule; D-BN1H-QA's filler coins excluded (36 units in 2021-22 rising to 170; HO 165).
- **Arms.** Bybit lake coins through the same code; hour-of-day; 2021-22 alone.
- **Prior.** Analyst 0.70: the bias comes from square-root-of-time on a mean-reverting EWMA, which is venue-independent; the 2021-22 mania could change its size. 0.70 / 1.5 = **0.467**.
- **Realistic power.** IS: millions of coin-hours, SE about 0.02-0.03; HO SE about 0.05-0.07: 0.95 / 0.80 at |B| = 0.15; joint **0.75**.
- **Cost break-even.** None in money: read-outs only (the risk engine does not use the 24 h conversion).
- **Decision changed.** Correct the printed daily sigma and the sigma-unit read-outs by a measured factor, or replace them with the native 1d sigma (desk; META4 desk item 8).
- **Null teaches.** The Bybit bias is universe-specific; label rather than correct.

### 5. MEC-HOLDR-XR (KILLSCALE): does trend R rise with holding time in every era?

- **Claim.** On WS16 trades, Spearman(hold_h, R) >= 0.40 with lb90 > 0.30 in 2021-22, 2023-24, 2025-26H1 and HO, for both specs.
- **Comparator.** D-KILL-1R (pooled rho 0.62-0.65, the reason exit-ordered monitors see quick stop-outs first and kill working sleeves).
- **Data.** er_fund (4,905 trades with hold_h; 564-951 per era and spec, HO 157 / 187).
- **Prior.** Analyst 0.85: by construction a trend sleeve's losers exit at the stop quickly and its winners ride; the pooled value is seen, the era values are not. 0.567, capped **0.260**.
- **Realistic power.** n >= 157 per cell: SE <= 0.08: 0.99.
- **Decision changed.** Whether any kill rule ordered by exit time is admissible in every regime (H-WS16 kill version; the entry-cohort and marked variants exist because of this).
- **Null teaches.** In some regime trend R does not rise with hold time, and exit-ordered rules are not biased there.

### 6. OSA-RSD-ROLL (KILLSCALE primary): does the trailing year's per-trade scale forecast the next quarter's?

- **Claim.** For each sleeve, the trailing-365-day per-trade variance of net R (and the trailing entry rate as an arm) forecasts the next quarter's realised variance of R: the pooled log ratio ln(sum of next-quarter (R - mean)^2 / sum of forecast variance) and its 90 % quarter-cluster interval lie inside [ln 0.8, ln 1.25], in 2022-2023, 2024-2026H1 and the holdout; and it beats the full-history expanding variance on mean squared log error.
- **H0 / H1.** As stated. Contradicts iff the interval lies wholly outside the band in an IS era.
- **Comparator.** D-SPRT-XREG (per-trade sd 3.27 / 3.70 in 2020-23 and 4.48 / 4.25 in 2023-26); OSA-ERFUND-ROLL (a trailing term lagged a moving drag); KILLMON's fixed c.
- **Data.** er_fund (quarters 2022Q1 .. 2026Q4 after a year's warm-up; 46-195 trades per quarter and spec).
- **Arms.** Entry-rate forecast; same-day design effect forecast; a 180-day window; winsorised R at 1 / 99 %.
- **PS-1(d).** On iid draws with a known, piecewise-constant variance the statistic is 0 up to the small-sample bias of a variance ratio (stated); on a drifting variance the lag bias is stated before registration.
- **Prior.** Analyst 0.40: dispersion trended up for three years and R is heavy-tailed (one long winner moves a quarter), so a trailing year may lag. 0.267, capped **0.200**.
- **Realistic power.** About 8 and 10 quarters in the IS eras, 2 in HO: log-ratio SE about 0.10-0.15 per era: **0.30** joint.
- **Cost break-even.** A self-scaling SPRT's false-kill rate moves from 10 % to about 15-20 % when its scale is off by 25 % (D-SPRT-STUD will state the exact map).
- **Decision changed.** Whether the H-WS16 kill rule can be a self-scaling SPRT (user; KILLFUT decision 1).
- **Null teaches.** The trailing scale cannot be trusted; a self-scaling rule needs a conservative scale (an upper quantile) or a calendar-time unit (D-KILL-CRYDAY).

### 7. AUD-STOPGAP-XR (DESKXR): is the mid-tier stop tail a December artefact?

- **Claim.** On WS16 stop exits in the mid tier, the share filled more than 35 bp beyond the stop at the 1h-bar level (bar opening beyond the stop; `gap` flag and the exit price) exceeds 1 % in each of 2021-22, 2023-24 and 2025-26H1, with week-cluster lb90 > 1 %.
- **H0 / H1.** Share <= 1 % / > 1 % in every era. Contradicts iff ub95 < 1 % in an era.
- **Comparator.** STOPTAPE (December 3 s tape: the pre-fixed rule says > 60 bp), COSTAUD (mid p99 52 bp), AUD-STOPB-MID, the queue 5 user item (mid budget 25 -> 35 bp).
- **Data.** er_fund stop exits: mid 222 / 400 / 350 (HO 71); arms liquid at 10 bp (130 / 208 / 249) and illiquid at 60 bp (251 / 260 / 150).
- **Proxy.** The 1h-bar gap is a lower bound on slippage: intrabar slip is invisible. A pass is therefore strong; a null is weak (stated).
- **Prior.** Analyst 0.55 -> 0.367, capped **0.300** (audit).
- **Realistic power.** At a true 3 %, about 7-12 expected exceedances per era: power about 0.7 per era; joint **0.40**.
- **Decision changed.** The mid-tier stop budget (user): a pass across eras says 35 bp is a floor, not a p99.
- **Null teaches.** Bar-level gap-throughs are rare outside December's tape; the tape tail is intrabar or regime-specific.

### 8. OSA-FUNDTAB-ROLL (FUNDVEN primary): does a trailing empirical funding table price next month's totals?

- **Claim.** A table of the trailing-90-day ratio of summed realised 24 h payer funding to summed printed cost (at the desk's 0.85), by venue x interval x side, applied to next month's printed costs, keeps ln(sum realised / sum table cost) and its 90 % month-cluster interval inside [ln 0.8, ln 1.25] on Binance 2021-07 .. 2022-12 and 2023-01 .. 2026-06, Bybit 2025-03 .. 2026-06, and both venues' holdout months 2026-07 .. 11.
- **H0 / H1.** As stated, each segment. Contradicts iff an interval lies wholly outside the band.
- **Comparator.** FUNDTOT (one constant fails across venues; Bybit 0.58 held on Bybit's next half-year, seen); OSA-FPHI-REFIT (median 0.40); desk.xs.decay_cost.
- **Seen data (disclosed).** Each segment's total was seen at fixed constants (0.40, 0.58, 0.85). The month-by-month calibration of a trailing table was not. The counter-reading (post hoc, 0.03) is disclosed and rejected: the table is FUNDTOT's pre-named null branch, not a value read off its results.
- **Data.** repl2b/fread_bn_origins (68 months); allperp funding (8 h 601, 4 h 447 perps).
- **Arms.** 30- and 180-day windows; 7-day horizon; Deribit.
- **PS-1(d).** AR(1) funding with a known, slowly drifting phi gives ratio 1 at zero drift and a stated lag bias otherwise.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.200**.
- **Realistic power.** 18 / 42 / 16 / 5 months: month-cluster SE about 0.06-0.08 in the IS segments, about 0.12 in HO: **0.55** joint.
- **Cost break-even.** The funding term in E[R] moving by >= 20 %.
- **Decision changed.** FUNDTOT option (c): a monthly empirical table as the funding cost line wherever cost feeds E[R] or sizing (desk).
- **Null teaches.** Funding persistence moves faster than a quarter: keep 0.85 as a labelled upper bound.

### 9. MEC-COSTOP-TRAIL (COSTOPX primary): can a trailing co-stop ratio size the cluster cap?

- **Claim.** The trailing-52-week co-stop ratio (gateaud.corr.segment_stat, frozen) forecasts the next 13 weeks' ratio: the pooled forecast-to-realised log ratio and its 90 % block interval lie inside [ln 0.8, ln 1.25], and its mean absolute error is lower than the expanding-window ratio's, on Bybit (near-fixed coin set) and Binance, in 2022-2023 and 2024-2026H1. HO (20 origins) is reported.
- **Comparator.** D-COSTOP-ERA (0.86-0.89 -> 0.52-0.63; the 2021-22 ratio covers every era); REP-CORRST-BN; KILLFUT decision 5.
- **Data.** stresscorr/rep_rows (Binance), gateaud/corr_rows (Bybit): about 17 rolling 13-week IS blocks per venue after the warm-up.
- **Prior.** Analyst 0.45: the slide was gradual (a trailing estimate should track it) but 13-week blocks are noisy. 0.30, capped **0.200**.
- **Realistic power.** 13-week block ratio SE about 0.08 (D-COSTOP-ERA's 2-year intervals scaled): **0.35**.
- **Decision changed.** Cluster cap in stress (user): a fixed 0.9 or a trailing estimate with a floor.
- **Null teaches.** The ratio cannot be tracked: size the cap at the worst era seen (0.9).

### 10. REP-V1CP-CORR17 (BOOKXR primary): were crypto trend and futures trend uncorrelated in 2017-2020 too?

- **Claim.** A vol-scaled crypto trend stream (WS16 spec A rules applied to ETHUSDT spot 4h from the lake, and BTC-USD daily as an arm) and the V11 futures sleeve have |rho| < 0.15 on daily returns over 2017-09 .. 2020-12, with the HAC 90 % interval inside (-0.15, 0.15).
- **Comparator.** D-V1CP-STRESS (0.01 on all days 2021-2026; +0.21 on VIX > 30 days); AUD-V1CP-CORR-L (forward).
- **Data.** Lake Binance ETHUSDT 1h (2017-08 ..), cotx BTC-USD daily (2014-09 ..), trendsr daily_futures V11 (2002-07 ..). About 1,200 overlapping days; 85 VIX > 30 days (5 in 2018, 80 in 2020).
- **Prior.** Analyst 0.65: crypto in 2017-2020 traded on its own cycle; March 2020 is the one shared stress. 0.433, capped **0.260** (mechanical; counter-reading 'replication 0.50' rejected because the parent is a D-check).
- **Realistic power.** rho SE about 0.035 with HAC: 0.90 for the equivalence band if the truth is near 0.
- **Decision changed.** The book's crypto / FUT risk split and the 'two independent clusters' assumption behind v1c''s cap (user, before a server package).
- **Null teaches.** Diversification between the clusters is regime-dependent: the VIX > 30 arm says when.

### 11. AUD-SIG-TF4H-L (TFLONG, later read)

- **Claim.** AUD-SIG-TF4H's statistic (tfrisk / sessig code frozen): on D-TF-LAKE30's perps, 4h bars on the desk's UTC grid with at least 2 h of NYSE cash carry R4 > 1.25 the house 4h sigma's variance over 2027-01-04 .. 06-25, symbol-day-cluster p < 0.05. Read on or after 2027-07-06; registered before 2027 data.
- **Comparator.** AUD-SIG-TF4H (2.77x / 1.94x), REP-TF4H-ES (2.02 IS supports, 1.37 HO inconclusive).
- **Prior.** Analyst 0.65 -> **0.300** (audit cap). **Realistic power.** 30 symbols x about 120 days x about 1.5 overlap bars: 0.75.
- **Decision changed.** The 4h trend-stop sigma for TradFi positions (D-TF-SIGFN, user): REP-TF4H-ES left it on the perps alone. **Null teaches.** The 4h excess was a 2026 H2 feature.

### 12. AUD-V1CP-VOLX (BOOKXR): does the book hit its vol target in every era?

- **Claim.** Realised annualised vol of v1cP and of the v1c' analog lies within [0.8, 1.25] of the 10 % target in 2021-2023 and in 2024-2026H1 (month-block bootstrap 90 % interval inside the band).
- **Comparator.** The book's frozen vol targeting (bookv1 spec); AUD-V1CP-VOL-L (forward, 2027).
- **Data.** book_daily_v1c (365-366 days per year); the analog from D-V1CP-DD.
- **Prior.** Analyst 0.55 -> 0.367, capped **0.300**. **Realistic power** 0.70 (3 years per era; vol ratio SE about 0.06).
- **Decision changed.** Book leverage scaling before a server package (user): an era where the book ran 1.3x its target would change the drawdown thresholds' meaning. **Null teaches.** The trailing-vol scaling lags regime breaks.

### 13. OSA-FUNDTAB-ROLL-L (FUNDVEN, later read)

- The parent's table code frozen at its run, on Bybit allperp (all intervals) origins 2027-01-04 .. 06-23; read on or after 2027-07-01; same band rule. Registered before 2027 data. Prior **0.200** (analyst 0.45). Power 0.70 (six months, about 1,000 perps), conditional on the allperp collector refreshing through 2027-06-30 (as OSA-FPHI-TOTAL-L).

### 14. REP-COSTOP-L (COSTOPX, later read)

- **Claim.** The Bybit co-stop ratio over Monday origins 2027-01-04 .. 06-28 (the 23-coin near-fixed set) lies below 0.86, the 2021-22 level, with block-bootstrap ub90 < 0.86. Read on or after 2027-07-30 (the last origin's 720 h window closes).
- **Prior.** Analyst 0.45 -> 0.30, capped **0.260** (mechanical; the parent is descriptive).
- **Realistic power.** 26 origins: interval about +-0.09; at a true 0.70 power 0.85, at 0.77 (Bybit HO) about 0.5: **0.60**.
- **Decision changed.** Whether a cap at the 2021-22 ratio is still needed for the 2027 regime (user). **Null teaches.** Stress co-movement is back at its 2021-22 level: keep 0.9.

### 15. TRT-COSTOP-XR (COSTOPX): is a coin's stress co-stop propensity its own across regimes?

- **Claim.** A coin's co-stop rate with BTC (share of 720 h windows with a joint > 2 sd fall), partial of ln sigma, ln turnover and btc_beta class, ranks the same coins in 2023-2024 as in 2021-2022 on Binance (36 units present in both): partial Spearman >= 0.3 with lb90 > 0.1. Row 2 (clean_holdout): 2025-07 .. 2026-06 -> 2026-07 .. 11 (about 160 units).
- **Comparator.** TRT-STRESSCORR (inconclusive; a small per-coin component, 0.14); META4's 2 / 13 cross-regime trait base rate.
- **Prior.** Analyst 0.30 -> 0.20, capped **0.150**. **Realistic power** 0.25 (row 1 n 36).
- **Decision changed.** Per-coin membership of the stress cluster (user). **Null teaches.** Stress co-movement is a market state, not a coin property: one cap for all.

### 16. OSA-TFWIN-FACT (TFLONG, post hoc re-test)

- **Claim.** A window allowance (the stop distance scaled by the square root of the summed hourly variance factors over the stop's first 4 h, factors fitted on ES / NQ IS 2024-08 .. 2026-06 by ET hour) equalises k = 3 stop-hit rates across origin hours on ES / NQ HO and IVV / QQQ HO: max / min origin-hour-bucket hit ratio < 2 with day-cluster ub95 < 3, against the unscaled stops' 5-13x.
- **Prior.** Analyst 0.60 -> 0.20, capped **0.030**: the hour profile was printed for both segments in TFSESSX. **Power** 0.60.
- **Decision changed.** TFSESSX's option (b), an open allowance, against option (a), the 'no stop spanning 09:30' rule (user).

### 17. REP-V11-PRE05 (BOOKXR, edge)

- **Claim.** The V11 sleeve (inst_net_V0's instruments, V11 parameters frozen) has a positive Sharpe on 2000-01 .. 2005-02, before KILLMON's K1 FUT unit begins: Sharpe > 0 with a one-sided block-bootstrap p < 0.10.
- **Gate.** D-V11-PRE05-QA: if 2000-2004 entered TRENDSR's selection or D-V11-PARAM's haircut, the id is void.
- **Prior.** Analyst 0.45 / 3 = 0.15, capped **0.030** (direction claim). **Power** 0.20 (five years at 0.47).
- **Decision changed.** The FUT sleeve's expected Sharpe used as H0 in a FUT kill rule (KILLFUT decision 3). **Null teaches.** Nothing new: five years cannot move 0.47.

### 18-20. OSA-FPHI-8H-L, OSA-FPHI-7D-L, OSA-FPHI-BN-L (FUNDVEN, post hoc later reads)

- **OSA-FPHI-8H-L.** FUNDTOT's 8 h cell phi 0.66, on Bybit allperp 8 h perps' decile extremes 2027-01-04 .. 06-23: ln(sum realised / sum cost) and its 90 % day-cluster interval inside [ln 0.8, ln 1.25]. Read on or after 2027-07-01. Prior 0.030 (analyst 0.50). Power 0.70.
- **OSA-FPHI-7D-L.** The 7-day horizon constant 0.81 (168 h cost, 7 d realised), same design on all allperp intervals. Prior 0.030 (analyst 0.45). Power 0.60.
- **OSA-FPHI-BN-L.** The Binance total phi 0.75 on Binance perps 2027-01-04 .. 06-23. **Needs a Binance funding refresh** (data gap 3; D-BNFUND-FEED). Prior 0.030 (analyst 0.50). Power 0.60 with the data, 0 without.
- **Decision changed.** FUNDTOT option (a): venue- and interval-specific expected-cost constants (desk). All three are post hoc (values chosen from FUNDTOT's arms after its verdict), registered before 2027 data.

## 7. Exact checks (no prior; registered as descriptive D-ids)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-SPRT-STUD** | KILLSCALE | Does a studentized sequential statistic hold its false-kill rate across eras? | D-SPRT-XREG's design (era A 2020-04 .. 2023-06, era B 2023-07 .. 2026-06; day-bootstrap sequences; m +0.10 / 0 / -0.10 / -0.30; 1,000 per cell) with Z(d) = (S(d) - m0 n_d) / (s_d sqrt(n_d x deff_d)), s and deff estimated from the sleeve's own trades to date (expanding, at least 50 trades; arm: trailing 365 days). Boundary set at 10 % false kills on the pooled sample; read A -> A, B -> B, A -> B, B -> A, pooled -> B. **RB:** D-SPRT-XREG's c 160.4 / 315.3 R and 128.8 / 251.6 R rebuilt exactly | killmon.cohort sequences, killfut.sprt | whether a self-scaling SPRT is the H-WS16 kill version (user) |
| 2 | **D-SPRT-ROLLC** | KILLSCALE | Does re-setting c each quarter from the trailing year's trades fix the transfer? | c re-simulated at each quarter start from the trailing 365 days' trades at 10 % false kills; operating characteristics on both eras and cross-era; drift of c over time | as 1 | as 1 |
| 3 | **D-KILL-CRYDAY** | KILLSCALE | Does a calendar-time, vol-scaled daily unit (as K1 FUT) make crypto kill rules era-stable? | Each crypto sleeve's daily marked P&L / trailing vol; KILLFUT's calibrated CUSUM / SPRT / group-sequential at 10 % false kills in 3 years; era shapes 2020-23 vs 2023-26; P(kill) at Sharpe working / 0 / losing | killmon marks, er_fund, killfut | the kill unit (trade count vs calendar time) for H-WS16 (user) |
| 4 | **D-COSTOP-FIXSET** | COSTOPX | How much of the co-stop slide is composition? | Shift-share split of the Binance era ratios into within-coin change on the 36 coins present in every era, entry of new coins and btc_beta relabelling; Bybit's 18-23 coins as the near-fixed control. **RB:** D-COSTOP-ERA's eight cells | rep_rows, corr_rows | whether a cap must follow the universe or the regime (user) |
| 5 | **D-COSTOP-CAP** | COSTOPX | What would each stress cluster cap do to the trend sleeves and v1c'? | Replay a 'one bet in stress' cap (all crypto one cluster when BTC is in stress; caps at ratio 0.9, pooled 0.63 / 0.76, trailing) on WS16 entries and v1c''s coins: entries blocked, their mean R, sleeve and book Sharpe | er_fund, BTC stress hours (H-AUD-CORR's definition), bookv1 | the cap size (user) |
| 6 | **D-FUNDVEN-ARITH** | FUNDVEN | What does each funding cost option do to E[R] and the desk prints? | Options (a) venue constants 0.58 / 0.75, (b) 0.85 bound, (c) the trailing table, (d) median 0.40: change in the WS16 funding term per trade, in xs.v4 printed 24 h costs (share of prints whose rank or flag changes), and in D-ER-GATE-NET's arm (c) | er_fund, xs_v4 outputs, allperp, fread origins | the funding line (desk) |
| 7 | **D-BNFUND-FEED** | FUNDVEN | Can Binance funding be read in 2027 without a download decision? | Last origin per symbol (2026-11-23), any collector or script that refreshes Binance funding, the size of a refresh; OSA-FPHI-BN-L refuses without it | repl2b, scripts, data/raw | data gap 3 |
| 8 | **D-ETFOPEN-QA** | TFLONG | Is the ETF daily open the 09:30 open? | The pilot's 0 / 729 match: compare the daily open with the 09:30 bar's open, the first 5 m print (60 days) and the 1h bar's stamp convention; half-days; ex-dividend days (adjusted vs raw opens); stale opens (GLD / SLV / USO) | cotx/raw, ext 1h / 5m | TFLONG premise |
| 9 | **D-TFWIN-HIT** | TFLONG | What do the TradFi stop options cost? | On ES / NQ 1h (24 h placements) and IVV / QQQ / NVDA / TQQQ (cash placements): k = 2 / 3 / 4, H = 1 / 4 / 24; options none, cash factor sqrt 2 as a forward-window factor, window-sum allowance, 'no stop spanning 09:30'; hit rates by origin hour, mean stop distance in house sigmas, placements refused | ext 1h, tfsessx code | the 09:30 allowance (user) |
| 10 | **D-WKND-OPT** | TFLONG | What do widen vs flatten cost through weekends? | ES / NQ exact 1h weekends (2024-08 ..; 109) and commodity / equity futures daily 2005 .. 2025-06 (WKCARRY's clean rows): through-weekend stop hits for k = 2 / 3 / 4 at H = 1 / 4 / 24 with no change, widen by sqrt(k^2 H + W) / (k sqrt H) at W = 3 / 5 / 7, and flatten at Friday 17:00 ET (forgone carry measured as the absolute Monday move) | ext 1h, wkcarry rows | weekend carry (user) |
| 11 | **D-DDMETH-LONG** | BOOKXR | Does D-DDMETH's bootstrap quantile mapping hold before 2008? | D-DDMETH's methods A / B / B10 / BPW / E on long single series: S&P 500 close (1928 ..), Nasdaq-100 (1985 ..), DX (1971 ..), and 12-month trend streams on them; semiannual origins 1935 .. 2007; exceedance at p90 / p95 / p97 / p99 / p99.8 | ext IDX dailies, cotx DX | the threshold method (user; K2 / FcP stay frozen) |
| 12 | **D-FUTCOST-AR** | BOOKXR | What does a high-low spread estimator say about futures costs? | Abdi-Ranaldo and Corwin-Schultz half-spreads per market and era from daily OHLC (2005 ..), against the V11 cost columns (V3_cost1.5, V4_cost2) and D-FUT-ROLL; reported as a bracket, flagged as a proxy | cotx/raw, trendsr | the FUT cost line before a server package (user; BOOKNET decision 4) |
| 13 | **D-V11-PRE05-QA** | BOOKXR | Is 2000-2004 unused by V11's selection? | TRENDSR's selection window, D-V11-PARAM / D-V11U inputs, instruments per year in inst_net_V0 2000-2005 | trendsr | REP-V11-PRE05 gate |
| 14 | **D-PRIORNET-MARGIN** | RISKDEC | Which E[R] margin rule keeps the sleeves intact? | On the 4,941 WS16 entries: (i) PRIOR_NET_R = the sleeve's expanding mean net R (measured costs and funding at the sleeve level) at its lower 80 % bound; (ii) 0.10 with an explicit margin 0.05 / 0.10 above the live minimum; (iii) costs kept out of net_er_r (status quo). Share blocked per era, side and tier, blocked / passed mean R, sleeve Sharpe. **RB:** D-ER-GATE-NET's arms | er_fund, pktaud, liqall | the PRIOR_NET_R margin (PKTAUD item 12e; user) |
| 15 | **D-XMARGIN-STRESS** | RISKDEC | Is a 10 % adverse move a safe cross-margin worst case? | For each day of 2021-2026, the worst 1 / 4 / 24 h adverse move of the WS16 positions actually open together (up to 3, same direction), from bn1h / by1h; share of windows beyond 10 %; flags only (no balance or equity is read) | er_fund, bn1h, by1h, config/risk.yaml | the cross-margin worst case in config (user) |
| 16 | **D-MMLEV-SET** | RISKDEC | Which leverage puts liquidation beyond each MM config's USD exit? | Per config and symbol: L* with 1/L* - mmr >= the USD exit distance at the cap plus a lot; the margin it costs; LIQALL's 116 / 144 pairs re-read | config/mm*.yaml (read only), lq2 mmr | MM leverage settings (user) |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, 2-3 at a time)

**No job may run from 2026-12-30 20:30 UTC to 2027-01-01 02:00 UTC** (queue 13, the BiG360 scanner window). At 09:30 UTC one light slot was busy (XREGCRY), with about 5.9 GB free RAM and 27.4 GB free disk.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **TFLONG**: D-ETFOPEN-QA premise; register REP-ONGAP-ETF, MEC-WKGAP-ETF, OSA-TFWIN-FACT, **REP-ONGAP-ETF-L and AUD-SIG-TF4H-L**; run the three historical ids and D-TFWIN-HIT / D-WKND-OPT | now (next free slot) | light, `--mb 800`, 1 thread; about 1.5 h | daily files are small (7k rows each); the two later reads must be registered **before 2027-01-04** |
| 2 | **KILLSCALE** (D-SPRT-STUD, D-SPRT-ROLLC, D-KILL-CRYDAY; OSA-RSD-ROLL, MEC-HOLDR-XR) with **RISKDEC** (three D-checks, under 30 min) | second slot, today if it can end by 20:30 UTC; otherwise after 01-01 02:00 | light, `--mb 1200` (KILLFUT's SPRT runs took 2-3 h at 1 GB); RISKDEC `--mb 800` | paths kept on disk under 30 MB |
| 3 | **COSTOPX** and **FUNDVEN** registrations (their later reads REP-COSTOP-L, OSA-FUNDTAB-ROLL-L, OSA-FPHI-8H-L, -7D-L, -BN-L), then their runs | registrations **before 2027-01-04** (best before 20:30 UTC today); runs today or after the window | light, `--mb 800`; about 1 h each | FUNDVEN's July reads need the allperp collector (as OSA-FPHI-TOTAL-L) |
| 4 | **DESKXR** (REP-MRASIG-BN, AUD-STOPGAP-XR) | after the window unless a third slot is free | light, `--mb 1000`; about 1.5 h | bn1h per symbol, streamed |
| 5 | **BOOKXR** (D-V11-PRE05-QA, D-FUTCOST-AR, D-DDMETH-LONG; REP-V1CP-CORR17, AUD-V1CP-VOLX, REP-V11-PRE05) | after the window | light, `--mb 1000`; 2 h (spec A on ETH spot needs a small adapter) | lake read only |

If registrations slip past 20:30 UTC, register every 2027 later read here between 2027-01-01 02:00 and 01-03 and disclose the first hours of January data as unread.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Disk** (queue 000; 27.4 GB free today; the 20 GB floor about 2027-01-13, full about 02-10; HF_TOKEN or the lake_backup purge) | frees 18-40 GB | every 2027 later read here; COSTLATE | **high** |
| 2 | **Margin mode** (queue 00) | - | D-XMARGIN-STRESS's reading (cross) vs LIQALL's (isolated) | **high (safety)** |
| 3 | **Binance funding refresh** for 2027 (REST pull of funding history for about 180 perps; a few MB a month) | about 5-10 MB | OSA-FPHI-BN-L; a Binance row in OSA-FUNDTAB-ROLL-L | medium |
| 4 | **Daily ETF and ext 1h refresh through 2027-06** (yfinance keeps 730 days of 1h; daily is unlimited) | about 5-10 MB a month | REP-ONGAP-ETF-L, MEC-TFOPEN-SPAN-L, a REP-TF4H-ES later read | medium |
| 5 | **Futures quotes or a broker cost schedule** (IBKR) | small | a measured FUT cost line (BOOKNET decision 4); D-FUTCOST-AR is only a proxy | medium |
| 6 | **Historical Bybit maintenance-margin tiers** | KB | D-LIQ-ALL's vintage caveat (LIQALL used 2026 vintages for 2021-2025 trades) | low |
| 7 | **Bybit mark-price klines before 2026** for the WS16 symbols | about 50 MB | mark-vs-last stop crossings across regimes (queue 9 decision) | low-medium |
| 8 | Longer intraday TradFi history (carried; 5-10 years of 1h) | 100-300 MB | per-symbol TradFi traits across regimes | medium |
| 9 | Off-disk backup of the option history (carried) | about 0.7 GB | protects irreplaceable data | **high** (unchanged) |

## 10. Below the cut (kept for later rounds)

- A self-scaling SPRT as a new H-WS16 version: only after D-SPRT-STUD / D-SPRT-ROLLC, OSA-RSD-ROLL and the user's choice.
- A trailing cluster cap in the risk engine: only after MEC-COSTOP-TRAIL, D-COSTOP-CAP and the user's choice; a floor at the worst era either way.
- A monthly funding table in desk.xs: only after OSA-FUNDTAB-ROLL and its -L read.
- A regime-scaled 09:30 allowance: only after REP-ONGAP-ETF and D-TFWIN-HIT.
- Per-symbol TradFi gap traits: only with data gap 8.

## 11. Caveats

- **Survival here licenses allowance sizes, cap sizes, cost lines and labels, not edges.** The top replications test mechanical facts with large expected effects; their value is the level they pin down by era.
- **Daily ETF bars are not the perps.** The overnight gap is the closed-session part of the open allowance; the perps trade overnight, so their open jump sits between the ETF gap and the futures' 09:00 bar (TFSESSX). The specification uses the ETF level for the allowance's ceiling, not as the perps' value.
- **The trend-sleeve eras overlap the data KILLFUT used.** OSA-RSD-ROLL and MEC-HOLDR-XR test statistics KILLFUT did not compute, on the same trades; the pooled hold-time correlation is seen (disclosed).
- **Seen segment totals in FUNDVEN** (FUNDTOT's constants) are disclosed; the post hoc constants are priced at 0.03 and read only on 2027 data.
- **D-check numbers are replays of 2020-2026 history** (2000- or 1928- for D-DDMETH-LONG): they rank options under that history's regime mix; they do not predict the forward path.
- **Five candidates are priced at 0.03** (three post hoc later reads, one post hoc re-test and one edge) and disclosed.

## 12. Raw idea index (85)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | overnight gap variance on ETF daily bars, three eras | KEEP | REP-ONGAP-ETF |
| R02 | Monday vs weekday gap on stock ETFs | KEEP | MEC-WKGAP-ETF |
| R03 | overnight gap level in 2027 | KEEP | REP-ONGAP-ETF-L |
| R04 | printed daily sigma bias on Binance | KEEP | REP-MRASIG-BN |
| R05 | trend R vs hold time by era | KEEP | MEC-HOLDR-XR |
| R06 | trailing per-trade scale forecasts the next quarter | KEEP | OSA-RSD-ROLL |
| R07 | mid-tier stop gap-through by era | KEEP | AUD-STOPGAP-XR |
| R08 | trailing monthly funding table | KEEP | OSA-FUNDTAB-ROLL |
| R09 | trailing co-stop ratio for the cluster cap | KEEP | MEC-COSTOP-TRAIL |
| R10 | crypto vs futures trend correlation 2017-2020 | KEEP | REP-V1CP-CORR17 |
| R11 | 4h TradFi session audit in 2027 | KEEP | AUD-SIG-TF4H-L |
| R12 | book vol vs target by era | KEEP | AUD-V1CP-VOLX |
| R13 | monthly funding table in 2027 | KEEP | OSA-FUNDTAB-ROLL-L |
| R14 | co-stop level in 2027 | KEEP | REP-COSTOP-L |
| R15 | per-coin co-stop propensity across regimes | KEEP | TRT-COSTOP-XR |
| R16 | window allowance from the ES hour profile | KEEP | OSA-TFWIN-FACT |
| R17 | V11 sleeve 2000-2004 | KEEP | REP-V11-PRE05 |
| R18 | 8 h funding constant in 2027 | KEEP | OSA-FPHI-8H-L |
| R19 | 7-day funding constant in 2027 | KEEP | OSA-FPHI-7D-L |
| R20 | Binance funding constant in 2027 | KEEP | OSA-FPHI-BN-L |
| R21-R36 | studentized SPRT; quarterly re-set c; calendar-time crypto kill unit; co-stop composition split; cluster cap replay; funding option arithmetic; Binance funding feed; ETF open QA; TradFi stop options replay; weekend widen vs flatten; long-history drawdown mapping; futures spread bracket; V11 pre-2005 QA; E[R] margin rules; cross-margin worst case on history; MM leverage table | D | D-SPRT-STUD, D-SPRT-ROLLC, D-KILL-CRYDAY, D-COSTOP-FIXSET, D-COSTOP-CAP, D-FUNDVEN-ARITH, D-BNFUND-FEED, D-ETFOPEN-QA, D-TFWIN-HIT, D-WKND-OPT, D-DDMETH-LONG, D-FUTCOST-AR, D-V11-PRE05-QA, D-PRIORNET-MARGIN, D-XMARGIN-STRESS, D-MMLEV-SET |
| R37 | non-equity ETF gaps (TLT, GLD, SLV, USO) | VAR | REP-ONGAP-ETF arm |
| R38 | index opens from 2013 | VAR | REP-ONGAP-ETF arm |
| R39 | post-holiday gaps | VAR | MEC-WKGAP-ETF arm |
| R40 | entry-rate forecast | VAR | OSA-RSD-ROLL arm |
| R41 | design-effect forecast | VAR | OSA-RSD-ROLL arm |
| R42 | Bybit lake coins as control | VAR | REP-MRASIG-BN arm |
| R43 | hour-of-day pattern on Binance | VAR | REP-MRASIG-BN arm |
| R44 | liquid / illiquid stop budgets | VAR | AUD-STOPGAP-XR arms |
| R45 | BTC-USD daily trend vs V11 2014-2017 | VAR | REP-V1CP-CORR17 arm |
| R46 | VIX > 30 days 2018-2020 | VAR | REP-V1CP-CORR17 arm |
| R47 | alt turnover share as co-stop conditioner | VAR | MEC-COSTOP-TRAIL arm |
| R48 | 4 h / 8 h / Deribit table cells | VAR | OSA-FUNDTAB-ROLL arms |
| R49 | per-coin vol-of-vol on Binance | DUP | REP-VOV-BN |
| R50 | 4h RS flag on Binance | DUP | H-REP-RSF-BN |
| R51 | co-stop by era | DUP | D-COSTOP-ERA |
| R52 | SPRT across eras | DUP | D-SPRT-XREG |
| R53 | FUT and book kill rules | DUP | D-KILL-FUT, D-KILL-BOOK |
| R54 | drawdown methods on BOOKX | DUP | D-DDMETH |
| R55 | ES / NQ cash hours; ETF open hour | DUP | REP-TFSESS-ES, REP-TFOPEN-ETF |
| R56 | futures weekend gaps | DUP | REP-SUNGAP-FUT |
| R57 | Bybit total phi 2027 | DUP | OSA-FPHI-TOTAL-L |
| R58 | rolling trend funding term | DUP | OSA-ERFUND-ROLL |
| R59 | span rule and 1h session sigma in 2027 | DUP | MEC-TFOPEN-SPAN-L, AUD-TFSIG-SESS-L, AUD-SIG-TFSESS-L |
| R60 | crypto cash-hour share; 2,160 h window | DUP | XREGCRY (running) |
| R61 | stop-cap floor; v1c' vol / corr forward | DUP | AUD-STOPCAP-F025-L, AUD-V1CP-VOL-L, AUD-V1CP-CORR-L |
| R62 | cross-venue funding persistence monetisation | DUP | XFUND D-XFUND-1 |
| R63 | alt-long / BTC-short stress hedge | LOW | no decision |
| R64 | sd of R vs market vol | LOW | R is stop-normalised |
| R65 | ES 5m open profile | LOW | 60 days, one regime |
| R66 | K1 repeated | LOW | KILLFUT arm |
| R67 | rolling-Sharpe kill variants | LOW | KILLFUT |
| R68 | per-class FUT kill | LOW | KILLFUT arm |
| R69 | group-sequential schedules | LOW | KILLFUT |
| R70 | VIX-conditioned weekend factor | EXH | XMACRO |
| R71 | option-implied stress for the cap | EXH | options |
| R72 | vol-forecast sizing of the FUT sleeve | EXH | VOLMON |
| R73 | market selection by past Sharpe | EXH | TRENDHS |
| R74 | q97 mapping on pre-2008 BOOKX | POW | 2-5 streams |
| R75 | per-ETF gap trait across regimes | POW | n 8-10 |
| R76 | crypto trend on BTC-USD daily as an edge | POW | tens of trades |
| R77 | self-scaled SPRT on the holdout alone | POW | 344 trades |
| R78 | mark-vs-last across regimes | DATA | gap 7 |
| R79 | historical mmr tiers | DATA | gap 6 |
| R80 | measured FUT cost | DATA | gap 5 |
| R81 | V11 analog before 2000 | DATA | continuous contracts start 2000 |
| R82 | per-symbol TradFi intraday before 2024 | DATA | gap 8 |
| R83 | PRIOR_NET_R audit by era | SEEN | KILLFUT era means |
| R84 | one total phi across venues | CLOSED | OSA-FPHI-TOTAL contradicts |
| R85 | futures off-hour factors for perps | CLOSED | OSA-TFSESS-XFER |
