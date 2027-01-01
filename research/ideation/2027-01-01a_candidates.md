# IDEATION-21 2027-01-01a: do BTC options price US market holidays, a conditional 72-hour time stop and slot recycling for spec A, whether same-cluster trades stop out together, holiday volume and stock perps on 2027 holidays, CME BTC positioning already on disk, BTC's US-hours tie to Nasdaq, and the desk's funding-crowding exit lead (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the seventh round priced under charter v4. Section 7 lists 12 exact checks (D-ids) that need no prior. **No programme may start inside the BiG360 nightly window (about 21:00 .. 01:30 UTC; it exhausted RAM on 12-31 / 01-01); the first slot is 2027-01-02 01:30 UTC.** Two deadlines: AUD-LOOPH-EV-F must be registered before 2027-01-04 00:00 UTC to share AUD-LOOPH-F's window; the three holiday later reads (MEC-TFPERP-HOL-L, MNT-HOLMM-L, MEC-IEV-USHOL-L) before 2027-01-18 00:00 UTC (Martin Luther King Day, the first 2027 NYSE holiday after today's).

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - the charter v4 paragraph of research/PIPELINE.md and research/reports/meta4_2026-12-30.md, as applied by IDEATION-20 (research/ideation/2026-12-30i_candidates.md, d560ecc), whose structure and CSV columns this file follows;
  - research/PIPELINE.md at origin 40e8334, re-checked at d190cff before commit (running at the screen: D-KNOWNTS-RERUN, EDGE20 + D-CLUSBLOCK, this round; queue 0a-13; the Done rows through ETHOPT, CLUSX, TSTOP, ALTD2, LOOPH, the 12-31 disk cleanup and the BiG360 night);
  - today's and yesterday's results through their bearing and mistake sections: research/reports/{tstop, altd2, clusx, ethopt}_2027-01-01.md, looph_2026-12-31.md, {ushol, dchk20, optrel, d2fine, clustr, captrue, sighar, stopbn, edge19, xcoup, crysess, relgap, cryeq}_2026-12-30.md;
  - **EDGE20's premise (7b0d5a1) and registration (f185880), pushed while this screen ran; re-read before writing.** OVL-TSTOP72-WS16, OVL-CLUSCAP-WS16, D-CLUSBLOCK and their -L reads. EDGE20 carries a labelled post hoc 1,200 h (winners' q90) backstop arm with identical entries and no re-entry after a time stop; it reports net R, not book risk. **EDGE20's results (5fb3e23, with D-KNOWNTS-RERUN's 0 of 16 flips, 4919e7b) landed after the candidates were drafted; they were read at commit time and are disclosed below as seen (they moved one L and one power, section 6 items 8 and 12; no candidate was added or dropped; the diary entry, written before they were read, quotes the earlier power-weighted sum 1.33).** Nothing below re-tests those ids or that arm: TSTOPX adds a conditional stop and slot recycling; CLUSRISK measures risk, not R;
  - research/hypotheses.yaml at origin (2,976 top-level ids before EDGE20's block), research/hypotheses_pending, research/ledger/forward_reads.yaml and hypotheses_results.jsonl (verdict lines of the routed ids only). Every id and programme name below was checked against the registry, the pending blocks, PIPELINE, the ledger and the ideation files of rounds 1-20: none collides. Topic searches routed duplicates (section 5): CME gap fill (H-W4), CME expiry and the BRR window with a TFF conditioner (H-STRANGE1-C15 / C16), slot choice by signal strength (H-TRENDX-5, contradicts), the release tail after 08:30 (AUD-D2-TAIL-0830), weekend implied variance (H-W7), funding crowding at entry (H-TR-20, H-TR-27), the challenge card's verdict (H-CH3D-1 / 2), crowding and semivariance on futures (H-COTR-1);
  - src/ai_trader/desk/challenge.py (the card's P_funding trigger: trailing 90-day window, p >= 0.90 on a long, <= 0.10 on a short) and src/ai_trader/research/edge20/ (book and arms, read for scope only);
  - data/research/_disk_audit_20261231.md (the folders deleted on 12-31 and their regenerate commands).
- **Data hashes** (sha256[:16], computed by the pilot): cotx/raw QQQ 1283d21a4a8a2cf8 (last row 2026-12-21); optrel/days_BTC 724e9f248ba41f96; ethopt/days_ETH c7e714b351dbdc65; o6fomc/days_BTC c43ebceb33d0e9ee; CFTC TFF futures-only (data/raw/cftc/gpe5-46if) b9ed3da40d4de01e; CFTC legacy (6dca-aqww) d0fd559a7160dfbc. bn1h / bn4h, by1h / by4h, the lake's Bybit 1h and flow_3s, cotx/raw futures and relx Binance funding are hashed by each premise.
- **Light pilot.** Two scripts under the governor (`.venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name ideation21`), rc 0 each, about three minutes in all. They returned **counts only**: NYSE-holiday weekdays per era (weekdays without a QQQ row); rows of the OPTREL / ETHOPT / O6F day files whose `ok` flag is set, on holidays and on all weekdays (only `day` and `ok` were read; **no w1, rv1 or sig value was read**); bn1h BTC hours with a non-null quote volume on holidays (the `qv` null flag, no level); row counts and report-date ranges of the CFTC files by market name; timestamp ranges of data/raw/ext ES / NQ / QQQ intraday files; lake Bybit 1h symbol names; flow_3s date partitions; Deribit recorder trade files per day; funding file ranges; macro series names; and from EDGE20's premise JSON the trade counts, time-stop fire counts and slot / clause block counts (see Seen). **No outcome of any candidate was computed:** no return, variance, implied variance, volume level, position level, basis, correlation, beta, stop-out, cluster, QLIKE or R.
  - Pilot notes (disclosed): registry, ledger, results and PIPELINE copies from origin were written to /tmp (copies of git-tracked files). The first pilot mis-parsed integer millisecond timestamps (bn1h, funding) and the lake symbol column; the second fixed both. The QQQ-gap rule counts 2026-12-22 as a holiday because QQQ's last row is 12-21; it is an artefact, so the holdout has 3 holidays (2026-07-03, 09-07, 11-26), as USHOL found.
- **Seen before writing (disclosed):** every verdict and number in the reports above, in particular:
  - USHOL: BTC lr -0.68 over 54 holidays, eras -0.54 .. -0.78, HO -1.14, ETH -0.67, alts -0.38, Good Friday quietest, the day after -0.12, a 0.8 sigma factor worsens QLIKE (1.24);
  - H-W7: weekend realised / Friday-implied 0.35 vs 0.84 on weekdays (BTC, IS);
  - OPTREL: CPI lev 1.34x / 1.56x / 1.26x, NFP 0.96-1.08x before 2024H2 and about 1.33x since; ETHOPT: ETH bumps 0.76-0.87 of BTC's for CPI / NFP, about 0.23 for FOMC IS;
  - TSTOP: share of winners held > 72 h 1.00 everywhere; winners' q50 / q75 / q90 about 24-31 / 38-52 / 50-65 days; 79-89 % reach 80 % of final MFE after 72 h; 49-76 % of winner R after 72 h; losers' median 65-96 h;
  - **from EDGE20's premise JSON (read by the pilot for counts): closed spec A trades 560 / 469 / 790 / 131 (HO 6 open); the 72 h time stop would fire on 385 / 324 / 518 / 89 of them (24 h 517 / 414 / 707 / 116, 120 h 328 / 275 / 427 / 74, 1,200 h 22 / 16 / 20 / 14); at the 3-slot cap with no clause 434 / 346 / 626 / 103 candidates are refused for full slots (admitted 126 / 123 / 164 / 34); with the sector clause 165 / 224 / 372 / 90 for slots and 294 / 148 / 274 / 16 for the clause.** These are counts of trades and refusals, not R; TSTOPX's power and D-SLOTBIND use them;
  - CLUSX: MEC-CLUS-UNMAP D +0.232 / +0.176; labels among labelled Bybit-only coins +0.004; OSA-ALTBETA-CLAUSE contradicts; BTC=F joins ES / NQ at 2 of 8 yearly origins, 'tie growing';
  - CRYEQ: QQQ falls on BTC stress days (D 0.18 / 0.53 / 0.41, HO 0.55), MEC-TFPERP-WKBTC contradicts on HO (weekend stock-perp beta to BTC lower); CRYSESS: a coin's cash-hour variance share is a trait (0.34 / 0.30) too small to move a stop;
  - H-STRANGE1-C15 (TFF-conditioned BRR window: inconclusive, 59 events) and H-COTR-1 (crowding -> semivariance on 28 futures: IS supports, HO inconclusive);
  - LOOPH: 7 false episodes, 4 from modern-standby sleeps the live_nn wake proxy reads as awake;
  - **EDGE20 (read at commit time): OVL-TSTOP72-WS16 inconclusive everywhere, D -0.178 / -0.740 / -0.147 R per trade, HO -0.452 (signal exit +0.201 / +0.851 / +0.119 / +0.887); winners keep 24-31 % of their R (HO 51 %); cut losers gain about +0.54 R; the post hoc 1,200 h backstop D about 0. OVL-CLUSCAP-WS16 inconclusive, D -0.029 / -0.076 R per day (HO +0.007). D-CLUSBLOCK: the cluster clause is nearly a subset of the sector clause on the same open positions (cluster-only refusals 1-7 per era); admitted sets differ by 28-57 trades each way through path dependence.**
  Where a candidate's target or its neighbour was seen, it says so and either moves to data nobody read or is priced as what it is (section 5, SEEN).
- Files: this report and `research/ideation/2027-01-01a_top20.csv` (IDEATION-20's columns; `judged_power` is the realistic power from the pilot counts; `before_2030_utc` states the launch window).

## 0. Summary

- **Raw ideas screened: 66.** 18 are specified candidates (section 6). 12 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 18) | 18 |
| D | exact check: a premise, replay, count or census (section 7) | 12 |
| VAR | folded into a kept candidate as an arm | 10 |
| DUP | registered id, finished or running programme, forward read | 10 |
| LOW | no decision would use the answer | 3 |
| COST | cost break-even unreachable or unmeasurable at our fees | 2 |
| POW | underpowered on the data on disk | 4 |
| DATA | needs a download first (section 9) | 3 |
| EXH | on the exhausted list | 1 |
| SEEN | its target or its data were already seen | 3 |

- **Nine programmes plus a check bundle**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-20).

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | start |
|---|---|---|---|---|---|---|---|---|
| 1 | **HOLOPT**: do BTC options price NYSE holidays? (the w1 day file already on disk, 2020-26; ETH arm) | MEC-IEV-USHOL | 0.260 | 3 (+1 D) | 0.78 | 0.43 | **0.58** | 01-02 after 01:30 |
| 2 | **CLUSRISK**: do same-cluster spec A trades stop out together, and does a cluster clause thin the book's loss tail? | MEC-CLUS-JOINTSTOP | 0.260 | 2 (+1 D) | 0.46 | 0.14 | **0.45** | 01-02 after 01:30 (EDGE20 has finished) |
| 3 | **TSTOPX**: is a trade underwater at 72 h a loser? A conditional 72 h stop, and time stops that recycle slots | MEC-TSTOP-R72SIGN | 0.260 | 3 (+2 D) | 0.32 | 0.13 | **0.44** | 01-02 after 01:30 (EDGE20 has finished) |
| 4 | **HOLMM**: is holiday quiet calm or thin (volume vs variance), and two 2027 holiday reads (stock perps, MM replay) | MEC-USHOL-VOLU | 0.260 | 3 (+2 D) | 0.55 | 0.28 | **0.36** | 01-02 after 01:30; **register the -L reads before 01-18 00:00** |
| 5 | **BTCEQ**: is BTC's tie to Nasdaq a US-hours tie? (NQ_F 1h 2024-08 ..), and the CME BTC-equity correlation on 2027 | MEC-BTCEQ-USHRS | 0.260 | 2 (+1 D) | 0.29 | 0.19 | **0.27** | 01-02 after 01:30 |
| 6 | **TFFBTC**: CME BTC positioning is on disk (TFF 2018-04 .. 2026-12): the basis-trade footprint, and crowding vs semivariance | MEC-TFFBTC-BASIS | 0.260 | 2 (+1 D) | 0.28 | 0.13 | **0.26** | any free light slot |
| 7 | **FCROWD**: the challenge card's 'funding at p90+ on our side' as an exit on spec A (a crowd-vs-rule lead) | OVL-FCROWD-EXIT-WS16 | 0.030 | 1 (+1 D) | 0.03 | 0.01 | **0.07** | after TSTOPX |
| 8 | **MACROPC**: walk-forward PCA / cluster-compressed macro factors beside HAR for BTC monthly variance (many model families) | OSA-MACROPCA-RV | 0.020 | 1 (+1 D) | 0.02 | 0.00 | **0.04** | any free light slot |
| 9 | **LOOPW**: the loop-health detector with an event-log wake source, as a forward audit; writes during modern standby | AUD-LOOPH-EV-F | 0.030 | 1 (+2 D) | 0.03 | 0.01 | **0.04** | **D-LOOPH-WAKE then register before 01-04 00:00** |
| - | **DCHK21**: D-SLOTBIND, D-TFF-BTC, D-STANDBY-WRITES, D-LATER21-CENSUS | (D only) | - | 0 (+4 D) | - | - | - | any free slot |

- **What the screen found before any test:**
  1. **The BTC option implied variance for every weekday since 2020 is already on disk, and nobody has read it on US holidays.** OPTREL built w1 (D+1 ATM total implied variance at 08:00 UTC) for 2,472 ok days (2020-01-01 .. 2026-12-17). Ok rows on NYSE holidays: **7 / 18 / 15 / 21 (2020 / 2021-22 / 2023-24H1 / 2024H2-26H1), HO 3**; ETH 19 IS and 3 HO. USHOL showed holidays deliver about half the variance; H-W7 showed options barely discount weekends. Whether options price the holiday is a new measurement that opens with no option file opened and no build cost.
  2. **CFTC Traders in Financial Futures for CME Bitcoin is on disk**: data/raw/cftc/gpe5-46if, 'BITCOIN - CHICAGO MERCANTILE EXCHANGE', **455 weekly rows 2018-04-10 .. 2026-12-16** (39 in 2018, 51-53 a year since), with leveraged-money and asset-manager columns (the legacy file has the same 455 rows). **IDEATION-19 and IDEATION-20 listed 'CFTC TFF positions in CME BTC' as a download gap; that row was wrong** (H-STRANGE1-C15 had already used it as a conditioner). No ether market is in either file.
  3. **Spec A's 3-slot book is capacity-bound.** EDGE20's premise counts show 434 / 346 / 626 of 560 / 469 / 790 candidates refused for full slots with no clause (77 / 74 / 79 %). TSTOP found winners hold weeks. So a time stop does two things EDGE20's identical-entry design does not price: it cuts winners and it frees slots for new entries. And the 72 h stop fires on 69 % of trades; if most trades still under water at 72 h end as losers, a **conditional** stop could keep the winners' tail and drop the dead trades.
  4. **ES / NQ 1h bars cover 2024-08-01 .. 2026-12-22** (13,737 rows; 5m only from 2026-10-13). That is enough for an hour-by-session beta of BTC to Nasdaq in one regime; CLUSX's 'growing tie' was measured on daily closes only.
  5. **The 2027 holidays are passive reads for three questions**: 20 TradFi-like perps (AAPL, COIN, CORZ, CRCL, GOOGL, HOOD, INTC, IWM, MARA, META, MSFT, MSTR, NVDA, PAXG, QQQ, SPY, TSLA, XAG, XAUT, XAU) are in the lake's Bybit 1h bars; flow_3s holds 55 days (2026-11-07 .. 2027-01-01) including three holidays (11-26, 12-25, 01-01); the Deribit recorder has logged trades since 12-25 (47-48 files a day, 16 on 12-31 and 22 on 01-01 while the laptop slept).
  6. **The desk's challenge card tells open spec A trades to tighten or scale out when funding sits at p90+ on their side** (ENA long, 12-20: 'funding at p100 of its window (our side crowded / paying)'). TSTOP says early exits cut the spec A payoff; the card says crowding predicts reversal. That is a crowd-vs-rule lead; nothing registered tests the funding point as an exit (H-TR-20 / 27 test it at entry; H-CH3D-1 / 2 test the card's verdict over 72 h).
- **Recommended first three after 01-02 01:30 UTC** (section 8): **LOOPW** (D-LOOPH-WAKE, minutes; register AUD-LOOPH-EV-F before 01-04 00:00), **HOLOPT** (day files only, one light slot, under 1 h), **HOLMM** part 1 (MEC-USHOL-VOLU, bn1h, under 1 h; the two -L reads registered before 01-18). TSTOPX and CLUSRISK reuse EDGE20's frozen book and streams (EDGE20 finished on 01-01).
- **Expected yield, honestly.**
  - The 18 priors sum to **2.76** under v4. Weighted by the pilot's realistic power, they sum to **1.32**; apply META4's 1.4x single-id error to any one power, and recall that the last three premises cut ideation powers by 1.5-3x (TSTOP 0.65 -> 0.07 at a true 0.60; ALTD2 0.45 -> 0.23 at c 1.5; USHOL 0.50 -> 0.20-0.30).
  - Read it as **1-3 strict supports** among the measurement ids with high power (MEC-HOLVRP-BTC, MEC-USHOL-VOLU, MEC-BTCEQ-USHRS, MEC-IEV-USHOL), inconclusive as the modal outcome for MEC-TSTOP-R72SIGN, MEC-CLUS-JOINTSTOP and MEC-TFFBTC-BASIS, four 2027 reads, and edge ideas priced at 0.02-0.03.
  - Kinds: mechanical 9 (two later reads), own structural 1, overlay 3, monetisation 1 (later read), post hoc 2 (one forward audit, one later read), X beyond Y 2. **A strict survival on a measurement kind is not an edge**: each licenses an option-cost line, a conditional time stop, a same-bet clause's justification, an MM calm-rule extension, a session tag or a monitor line.

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across, audit 0.30, own structural 0.20 | **No replication is claimed.** The strict-survivor parents available today (MEC-USHOL-CRY, MEC-TSTOP-TRUTH, MEC-CLUS-UNMAP, MEC-D2FOMC-ALT1M) change target in every child: implied instead of realised variance (HOLOPT), R at 72 h instead of hold time (TSTOPX), stop-out co-occurrence instead of residual correlation (CLUSRISK), volume instead of variance (HOLMM). Each child is mechanical (0.26) or own structural (0.20). **Counter-readings disclosed:**<br>- MEC-HOLVRP-BTC reads USHOL's realised side (seen: lr -0.68) over the option's 08:00 -> 08:00 window against the new implied side. A replication reading of USHOL would give min(0.75 / 1.5, 0.50) = 0.50; kept at mechanical 0.26 because the target (a ratio to implied variance) is new and half of it was seen.<br>- MEC-USHOL-VOLU pairs USHOL's seen variance with unseen volume; priced mechanical, with L 0.5 because the seen half makes one outcome likely.<br>- AUD-LOOPH-EV-F is the registered detector with one input changed (the wake source) after its false episodes were seen: an audit reading would give 0.30; priced post hoc (0.03).<br>- MEC-BTCEQ-CORR-L reads a trend CLUSX printed ('tie growing'); a mechanical reading would give 0.26; priced post hoc (0.03).<br>- No trait is kept: per-coin joint stop-outs and per-coin holiday volume have too few events per coin (POW). |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | OVL-TSTOPCOND-WS16, OVL-TSTOPSLOT-WS16, OVL-FCROWD-EXIT-WS16 (overlays, 0.03); MNT-HOLMM-L (monetisation, 0.03); OSA-COTR-BTC and OSA-MACROPCA-RV ('X improves the forecast of Y beyond Y's history', 0.02). Screened out by cost: a holiday short straddle (the half-spread model failed, D-TCAL-3 ~01-25); a TFF-signalled CME basis trade (CME contract data is paid; roll cost unmeasurable, FUTCARRY) |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even in R, slots, clauses, calm-rule days or monitor units |
| IP-1 uses the premise pilot's power | Every judged power is a placeholder from section 2's counts; the premise restates it with a real-noise simulation. Holdouts with 3-6 events (HOLOPT HO 3) get an -L read (MEC-IEV-USHOL-L) |
| PS-1(d): null simulation of the registered metric with the real design | **The last three rounds' lessons applied: TSTOP's entry-day bootstrap false-passed 26 % on real-noise worlds; USHOL's bare lb90 contradiction clause rejected 5.5 % of null sets; CLUSX's recovery check had no reference point; ETHOPT's RB-1 day re-pricing did not stop at O6F's LAST.** Per programme:<br>- **HOLOPT**: pseudo-holiday sets drawn from ordinary weekdays with the same weekday and month mix, real w1 (not Gaussian), give the design null's q05 / q95 of lev; the contradiction clause is read against the null, not a bare bound; >= 3 holidays per cell;<br>- **TSTOPX**: TSTOP's rank worlds on the real entry days (30 / 90-day blocks) give per-cell thresholds for l - w; the overlays use EDGE20's block label-swap randomisation with its registered t readings; slot recycling is checked on a planted stream where the answer is known;<br>- **CLUSRISK**: budget-matched random pairs give the joint-stop ratio's null (placebo 1.0 by construction is checked); the book arm reuses EDGE20's randomisation on ES5 differences;<br>- **HOLMM**: as USHOL's design null on real log QV24; the later reads state their nulls from 2026 data at registration;<br>- **BTCEQ**: day-cluster block bootstrap coverage checked on a simulated panel with the real hour-of-day variance pattern;<br>- **TFFBTC**: changes, not levels (spurious-regression guard); a circular block bootstrap on weekly pairs whose size is verified on phase-randomised surrogates;<br>- **FCROWD**: EDGE20's randomisation with identical entries;<br>- **MACROPC**: an expanding-window Diebold-Mariano with HAC and a size check on a no-signal factor panel;<br>- **LOOPW**: the D-LOOPH-REPLAY history calibrates the wake change (seen; it does not test) |
| PS-1 premise step (RB-1 reproduction) | HOLOPT reproduces OPTREL's five BTC days and one USHOL era lr from frozen code; TSTOPX reproduces TSTOP's winner counts (166 / 127 / 172 / 51) and EDGE20's trade counts (560 / 469 / 790 / 131); CLUSRISK reproduces CLUSX's E3 D and EDGE20's block counts; HOLMM reproduces USHOL's E3 lr; BTCEQ reproduces CRYEQ's D on one era; TFFBTC reproduces H-STRANGE1-C15's LM-high flag on its 59 expiries; FCROWD reproduces challenge.score_points' P_funding on three stored desk cards; MACROPC reproduces macro_models m1's stored evaluation; LOOPW reproduces D-LOOPH-REPLAY's 7 false episodes |
| PS-1 proxy rule (b) | Named proxies: weekdays without a QQQ row for 'NYSE holiday' (2026-12-22 is an artefact of QQQ's last row and is excluded); OPTREL's OPTW2 / SVIX fits for BTC implied variance after 2026-11-13 (D-OPTFIT-SRC: same Deribit print stream); Binance 8h funding (relx/binance_funding) for the desk's Bybit funding percentile; yfinance BTC=F and BTC-USD daily for the CME basis; NQ_F 1h (yfinance) for Nasdaq |
| TW-1 | Nothing is tuned on outcomes: matched rule (FOMCX / USHOL frozen), 72 h (the desk's modal plan stop), R72 < 0 (the sign, no threshold search), the card's own p90 / p10 and 90-day window, CLUSX's frozen partitions, 24 h for 'stopped together' (the D2-style day unit), US cash hours 13:30-20:00 UTC in EST / 14:30-21:00 in EDT by the exchange calendar, TFF lev-money net as published, 3 PCA factors fixed before fitting |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | No return claim among the measurement ids: `tier3a_eligible: false`. The overlays could be tier3a only after a clean holdout pass net of every cost |
| Exhausted list | EXH: option monetisation around CPI / FOMC (ETH / BTC event straddles) |
| Principle 1 | Nothing here reads LLM decisions. FCROWD tests a mechanical exit rule on spec A's stream, not the desk's choices; D-SLOTBIND counts slot refusals in a simulated book |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| NYSE holidays | cotx/raw QQQ (1283d21a4a8a2cf8), weekdays without a row, last row 2026-12-21 | **2020 8, 2021-22 18, 2023-24H1 16, 2024H2-26H1 21, HO 3** (12-22 artefact removed); 58 since 2021, each with 24 bn1h BTC hours carrying a non-null quote volume (1,392 hours) | HOLOPT, HOLMM |
| BTC implied variance per day | data/research/optrel/days_BTC.parquet (724e9f248ba41f96): `w1` at 08:00 UTC, D+1 expiry, OPTW2 / SVIX fits, built by OPTREL | **2,543 rows, 2,472 ok, 2020-01-01 .. 2026-12-17; ok on holidays 7 / 18 / 15 / 21, HO 3; ok weekdays 228 / 516 / 387 / 522 / 121** (only `day`, `ok` read) | MEC-IEV-USHOL, MEC-HOLVRP-BTC |
| ETH implied variance per day | data/research/ethopt/days_ETH.parquet (c7e714b351dbdc65) | 757 rows, 754 ok, 2024-11-21 .. 2026-12-17; ok on holidays E3 19, HO 3 | HOLOPT ETH arm (one regime) |
| CFTC TFF futures-only | data/raw/cftc/gpe5-46if.parquet (b9ed3da40d4de01e) | **Bitcoin (CME): 455 weekly rows, 2018-04-10 .. 2026-12-16; 2020 143 rows (from 2018-04), E1 104, E2 78, E3 105, HO 25**; lev_money and asset_mgr long / short columns; no ether market | TFFBTC, D-TFF-BTC |
| Binance 4h / 1h perps (spec A streams) | casclong/bn4h, bn1h (180 units); EDGE20's frozen stream and book (7b0d5a1) | closed trades 560 / 469 / 790 / 131 (HO 6 open); slot refusals at the 3-slot cap (no clause) 434 / 346 / 626 / 103 | TSTOPX, CLUSRISK, FCROWD |
| Bybit 4h / 1h (Bybit-only coins) | casclong/by4h, by1h; CAPTRUE / TSTOP frozen walks | TSTOP's by winners 2,402 / 669 (2024H2-26H1 / HO) | MEC-CLUS-JOINTSTOP arm |
| frozen clusters | data/research/clusx/clusters_{bn1h, by1h}.json (meta + rows, monthly) | present (CLUSX, 12-31 cleanup kept them) | CLUSRISK |
| ES / NQ intraday | data/raw/ext/{ES_F, NQ_F}_1h (13,738 / 13,737 rows, 2024-08-01 .. 2026-12-22); 5m from 2026-10-13; QQQ 1h from 2024-01-26 | one regime | MEC-BTCEQ-USHRS |
| futures daily | cotx/raw (BTC_F 2017-12-18 .. 2026-12-22, ES_F, NQ_F, BTC-USD) | as IDEATION-20 | MEC-TFFBTC-BASIS (basis), MEC-BTCEQ-CORR-L |
| funding | relx/binance_funding (180), relx/binance_funding_rest (168), allperp/funding (1,127 Bybit files; BTC 2024-12-01 .. 2027-01-01, 2,286 prints) | Binance 8h funding covers the bn universe L for spec A's eras | FCROWD |
| lake Bybit 1h | data/lake/bars/venue=bybit/price_type=last/freq=1h (1,215 files, year=2020 .. 2027) | **92 symbols, 20 TradFi-like** (history lengths not counted: D-LATER21-CENSUS) | MEC-TFPERP-HOL-L |
| flow_3s | data/lake/flow_3s | **55 days, 2026-11-07 .. 2027-01-01; holidays 11-26, 12-25, 01-01**; pruning planned ~02-10 (queue 8 / 10 / 12g) | MNT-HOLMM-L (2027 holidays must be kept or archived) |
| deleted 12-31 (regenerable) | costaud/c3 (4.2 GB, heavy rebuild), micro/f3, dcx / hffx / dcxt runs, obgen/gen, shmm, xsx, xseq (except raw), kalman_fv, ws12, intx, rough_vol | - | **only MNT-HOLMM-L may need one (c3-format inputs for an MM replay): `costaud.build` under `--slots heavy --mb 1600`, outside 21:00-01:30; D-HOLMM-P decides. No other candidate reads a deleted folder** |
| Deribit recorder | data/research/deribit_rec/trades | 8 days since 2026-12-25; 47-48 files a day, 16 on 12-31, 22 on 01-01 (sleep) | MEC-IEV-USHOL-L (needs recorder-built fits or a history pull) |
| macro panel | data/research/macro (26 FRED series, known_ts per row), macro_models m1-m3 | 26 series | MACROPC |
| desk snapshots, loop logs, System event log | research/desk/<date>/<hhmm>/, live_nn logs, Windows event log (Kernel-Power 506 / 507, Power-Troubleshooter 1, EventLog 6005) | D-LOOPH-REPLAY: 848 slots, 7 false episodes, 4 from modern standby | LOOPW |
| NFP consensus / surprise series, ES / NQ intraday before 2024-08, ETH option history pulls | none | - | DATA (section 9) |

## 3. Method

- **Generation.** Six directions, each walked against the data on disk, the done list, the running programmes and the exhausted list:
  1. follow-ups the reports name: the trend time-stop backstop after EDGE20 (TSTOP), the cluster clause's effect on book risk (CLUSX), CME BTC's growing tie to equities (CLUSX), ETH vs BTC option bumps and NFP priced only since 2024H2 (ETHOPT, OPTREL), holiday weekdays for MM (USHOL), the loop-health detector's deployment and the modern-standby wake misread (LOOPH);
  2. the user's standing priorities: trend (time stops, slot economics) and options (holiday implied variance; the irreplaceable history), edge-first capital-agnostic overlays at analyst / 3, COT positioning (TFF on disk), reflexivity (basis-trade positioning, crowding), macro modelling with PCA and clustering, many model families with assumption checks;
  3. desk numbers a pending decision would change (the time-stop default, the same-bet clause, the MM calm rule, stock-perp treatment on holidays);
  4. crowd-vs-rule leads from the desk (the challenge card's funding point on open trend trades);
  5. data on disk that earlier rounds missed (TFF, the w1 day file);
  6. honest edge ideas priced at analyst / 3.
- **Screens, in order:** a decision uses the answer; novelty (registry, pending, ledger, rounds 1-20, EDGE20 and D-KNOWNTS-RERUN, both running at the screen and finished by commit); the exhausted list; data actually on disk (pilot); power from pilot counts; seen data (every candidate checked against printed numbers, section 5); cost break-even; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-20.
- **Realistic power** from the pilot's counts and real noise already measured: implied-variance bumps with OPTREL / ETHOPT per-day dispersion (a CPI lev of 0.23 passed on 23 days; ETHOPT's placebo power 0.32 at a 0.25 bump on 6 days); hold and R shares with TSTOP's day-level rank ICC (0.40-0.69), which inflates binomial SEs about 1.5-2x; joint stop-outs with the pair counts D-CLUSRISK-P will count (unknown today, so the power is a placeholder); volume ratios with USHOL's design-null widths; betas with day-cluster widths; effects shrunk by a third (META3); joint power = product over segments.
- **Statistics (house rules):** log returns, vol-standardised; log ratios against pseudo-event design nulls; shares against design-null thresholds on real-noise worlds; paired overlay differences with EDGE20's block label-swap randomisation; betas with day-cluster bootstraps; weekly regressions in changes with HAC; QLIKE with HAC and calibrated multipliers; Holm within a programme; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading.
- **Segments.** IS / HO split at 2026-07-01. HOLOPT: 2020, 2021-22, 2023-24H1, 2024H2-26H1 (pooled + no era contradicted); TSTOPX, CLUSRISK, FCROWD: bn4h three eras (by4h one regime as an arm); HOLMM: three eras on bn1h; BTCEQ: 2024-08 .. 2026-06 (one regime); TFFBTC: 2018-04 .. 2020, 2021-22, 2023-24H1, 2024H2-26H1; MACROPC: 2015-2020 (BTC-USD daily) and 2021-26 (bn1h); LOOPW and the -L reads: 2027.

## 4. What is on disk, what is closed, what is left

| direction | on disk | closed (DUP / done / running / exhausted) | left, and its form here |
|---|---|---|---|
| **holiday options** | optrel w1 2020-26, ethopt w1 2024-26 | weekend implied variance (H-W7); CPI / NFP / FOMC implied bumps (OPTREL, ETHOPT, O6F); event straddles (EXH) | **MEC-IEV-USHOL**, **MEC-HOLVRP-BTC**, **MEC-IEV-USHOL-L** |
| **trend exits and slots** | bn4h / by4h streams, EDGE20's book | hold truth (TSTOP), 72 h vs signal with identical entries and a post hoc 1,200 h arm (EDGE20, inconclusive), slot choice by signal (H-TRENDX-5, contradicts), 30-day stop for zoo_ew (H-WS16-4) | **MEC-TSTOP-R72SIGN**, **OVL-TSTOPCOND-WS16**, **OVL-TSTOPSLOT-WS16**; D-SLOTBIND |
| **same-bet clause** | clusx partitions, streams | clusters vs labels / random (CLUSTR, CLUSX), alt-beta clause (contradicts), cluster cap net R (OVL-CLUSCAP-WS16, inconclusive), footprint (D-CLUSBLOCK, recorded) | **MEC-CLUS-JOINTSTOP**, **OSA-CLUSRISK-BOOK** |
| **holiday MM and stock perps** | bn1h qv, flow_3s (3 holidays), lake TradFi perps | holiday variance (USHOL), weekend MM nulls (WKMM), stock-perp weekend beta (MEC-TFPERP-WKBTC) | **MEC-USHOL-VOLU**, **MEC-TFPERP-HOL-L**, **MNT-HOLMM-L** |
| **crypto-equity tie** | NQ_F / ES_F 1h 2024-08 .., cotx daily | stress days (CRYEQ, CRYUP, CRYSTATE), cash-hour variance share as a coin trait (CRYSESS), ES overnight discovery (DISCX), BTC_F in futures clusters (MEC-FUTCLUS-BTC) | **MEC-BTCEQ-USHRS**, **MEC-BTCEQ-CORR-L** |
| **COT positioning** | TFF Bitcoin 2018-26; 28 COT futures | crowding and returns / semivariance on futures (H-COTX-1..9, H-COTR-1..5), BRR window conditioned on TFF (H-STRANGE1-C15) | **MEC-TFFBTC-BASIS**, **OSA-COTR-BTC**; D-TFF-BTC |
| **crowd-vs-rule** | funding, card code | funding at entry (H-TR-20 / 27), card verdict over 72 h (H-CH3D-1 / 2), funding guard on shorts (H-DESK-FG1) | **OVL-FCROWD-EXIT-WS16** |
| **macro models** | 26 FRED series, m1-m3 | macro PCA for positioning models (H-COTX-9); rates / dollar / gold shock days (XCOUP) | **OSA-MACROPCA-RV** |
| **desk loop hygiene** | snapshots, logs, event log | D-XSV3-GAP, D-LOOPH-REPLAY, AUD-LOOPH-F (registered) | **AUD-LOOPH-EV-F**; D-LOOPH-WAKE, D-STANDBY-WRITES |

## 5. Screening results

- **D (12):** section 7.
- **VAR (10):**
  1. ETH holiday w1 (19 IS holidays, one regime) (MEC-IEV-USHOL);
  2. D+2 expiry and strike-filtered holiday fits (MEC-IEV-USHOL);
  3. Monday holidays vs the year-end ones, Good Friday alone (MEC-IEV-USHOL);
  4. the conditional stop at 48 h and 120 h and at R72 < -0.5 (OVL-TSTOPCOND-WS16);
  5. the winners' q75 / q90 backstops with recycling (post hoc arms of OVL-TSTOPSLOT-WS16; the values were seen);
  6. same-label and random pairs as comparators, 12 h and 48 h windows (MEC-CLUS-JOINTSTOP);
  7. trade count n instead of quote volume (MEC-USHOL-VOLU);
  8. asset-manager net long instead of leveraged money (MEC-TFFBTC-BASIS);
  9. QQQ 1h instead of NQ_F; ETH instead of BTC (MEC-BTCEQ-USHRS);
  10. the card's full 'reversal warning' verdict as the trigger (OVL-FCROWD-EXIT-WS16).
- **DUP (10):** a q90 backstop on spec A's net R (EDGE20's labelled 1,200 h arm); slot choice by the strongest signal (H-TRENDX-5, contradicts IS); CME gap fill (H-W4); CME expiry and the BRR window with a TFF conditioner (H-STRANGE1-C15 / C16); the CPI / NFP tail after 08:30 including the US open (AUD-D2-TAIL-0830); the ETH / BTC bump ratio (ETHOPT arms; later reads MEC-IEV-ETH-*-L); funding crowding at entry (H-TR-20, H-TR-27); weekend implied variance (H-W7); crowding -> semivariance on 28 futures (H-COTR-1); the cluster cap's net R per day (OVL-CLUSCAP-WS16, inconclusive).
- **LOW (3):** Mincer-Zarnowitz regressions of the printed daily sigma (the QLIKE tests of SIGNAT / SIGHAR already decide the print); BTC-dominance regimes and alt beta (no rule would use it); US daylight-saving shifts (the D2 windows are already in ET).
- **COST (2):** a short D+1 straddle on holiday mornings (Deribit fees plus a half-spread model that failed D-TCAL-2; waits for D-TCAL-3 ~01-25, and only if HOLOPT finds holidays unpriced); a TFF-signalled CME basis trade (CME contract data is paid, the roll cost is unmeasurable on yfinance BTC=F, FUTCARRY).
- **POW (4):** CPI / NFP released on Good Friday (4 events since 2020); Chinese New Year week on crypto (6 events; a hand calendar would be allowed, but 6 multi-day events cannot separate it from January seasonality); spec A on stock perps with time stops (2025-26 only, a handful of signals); trend entries filtered by the BTC option term structure (about 10 BTC signals a year).
- **DATA (3):** NFP surprise size as the regime conditioner for 'NFP priced since 2024H2' (no consensus series on disk); ES / NQ intraday before 2024-08 (BTCEQ across regimes); stock-perp L2 / 3 s data on many holidays (flow_3s holds three).
- **EXH (1):** BTC / ETH event straddles around CPI / FOMC (option monetisation around CPI / FOMC).
- **SEEN (3):** 'NFP priced only since 2024H2' across policy regimes on BTC options (OPTREL's era levs and ETHOPT's NFP rows are printed; routed to the registered MEC-IEV-NFP-L / MEC-IEV-ETH-NFP-L, and the conditioner needs data, DATA); the BTC_F-ES_F correlation trend 2018-26 (CLUSX's arm printed it; routed to MEC-BTCEQ-CORR-L on 2027, priced post hoc); ETH's FOMC bump catching up with BTC's in 2026H2 (ETHOPT's seen re-test; MEC-IEV-ETH-FOMC-L reads 2027).
- **Checked against printed numbers (the ideation-missed-seen-numbers lesson):** MEC-HOLVRP-BTC and MEC-USHOL-VOLU each reuse USHOL's printed realised side and say so (L 0.5); MEC-TSTOP-R72SIGN's target (the sign of open R at 72 h, split by final outcome) is in no printed table: TSTOP printed hold times, MFE timing and R after 72 h for winners only, EDGE20 will print mean R at 72 h for all trades, not the split; MEC-CLUS-JOINTSTOP's target (stop-outs) is in no CLUSTR / CLUSX table (those read residual correlation); MEC-IEV-USHOL's w1 on holidays was never tabulated (OPTREL / ETHOPT read event and matched days only; O6F's file has 5 holiday rows, never reported as holidays); MEC-BTCEQ-USHRS's intraday beta is in no CRYEQ / CRYSESS table (daily stress days; per-coin cash-hour variance shares); MEC-TFFBTC-BASIS's basis-positioning link is in no table (C15 used TFF only as a high / low flag on expiry days).

## 6. Full specifications, top 18 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime | start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MEC-IEV-USHOL | HOLOPT | mechanical | 0.260 | 1.5 | 0.95 | 1 | 0.391 | 0.60 | yes (4 IS periods, pooled + no era contradicted) | 01-02 after 01:30 |
| 2 | MEC-TSTOP-R72SIGN | TSTOPX | mechanical | 0.260 | 1.5 | 0.85 | 1 | 0.352 | 0.45 | yes (3 IS eras) | after EDGE20 |
| 3 | MEC-CLUS-JOINTSTOP | CLUSRISK | mechanical | 0.260 | 1.5 | 0.8 | 1 | 0.332 | 0.45 | yes (bn 2 IS eras; by one regime as an arm) | after EDGE20 |
| 4 | MEC-USHOL-VOLU | HOLMM | mechanical | 0.260 | 1 | 0.95 | 0.5 | 0.257 | 0.75 | yes (3 IS eras) | 01-02 after 01:30 |
| 5 | MEC-HOLVRP-BTC | HOLOPT | mechanical | 0.260 | 1 | 0.95 | 0.5 | 0.257 | 0.80 | yes (4 IS periods) | 01-02 after 01:30 |
| 6 | MEC-BTCEQ-USHRS | BTCEQ | mechanical | 0.260 | 1 | 0.9 | 1 | 0.254 | 0.70 | no (2024-08 .. 2026-06, one regime) | 01-02 after 01:30 |
| 7 | MEC-TFFBTC-BASIS | TFFBTC | mechanical | 0.260 | 1 | 0.85 | 1 | 0.241 | 0.50 | yes (4 IS periods) | any free slot |
| 8 | OSA-CLUSRISK-BOOK | CLUSRISK | own structural vs alternative | 0.200 | 1.5 | 0.7 | 1 | 0.230 | 0.10 | yes (2 IS eras) | after EDGE20 |
| 9 | MEC-TFPERP-HOL-L | HOLMM | mechanical (later read) | 0.260 | 1 | 0.6 | 0.5 | 0.166 | 0.30 | yes (2027) | **register before 2027-01-18 00:00 UTC**; read 2028-01-10 |
| 10 | MEC-IEV-USHOL-L | HOLOPT | mechanical (later read) | 0.260 | 1 | 0.4 | 0.5 | 0.114 | 0.25 | yes (2027) | **register before 2027-01-18 00:00 UTC**; read 2028-01-10 |
| 11 | OVL-TSTOPSLOT-WS16 | TSTOPX | overlay | 0.030 | 3 | 0.75 | 1 | 0.088 | 0.20 | yes (3 IS eras) | after EDGE20 |
| 12 | OVL-TSTOPCOND-WS16 | TSTOPX | overlay | 0.030 | 3 | 0.85 | 0.5 | 0.086 | 0.30 | yes (3 IS eras) | after EDGE20 |
| 13 | OVL-FCROWD-EXIT-WS16 | FCROWD | overlay | 0.030 | 2 | 0.75 | 1 | 0.065 | 0.30 | yes (3 IS eras) | after TSTOPX |
| 14 | OSA-MACROPCA-RV | MACROPC | X beyond Y | 0.020 | 1.5 | 0.8 | 1 | 0.044 | 0.10 | yes (2015-20, 2021-26) | any free slot |
| 15 | AUD-LOOPH-EV-F | LOOPW | post hoc re-test (forward audit) | 0.030 | 1.5 | 0.7 | 0.5 | 0.042 | 0.40 | no (2027-01 .. 03) | **register before 2027-01-04 00:00 UTC**; read 2027-04-07 |
| 16 | MNT-HOLMM-L | HOLMM | monetisation (later read) | 0.030 | 2 | 0.5 | 0.5 | 0.040 | 0.15 | yes (2027) | **register before 2027-01-18 00:00 UTC**; read 2028-01-10 |
| 17 | OSA-COTR-BTC | TFFBTC | X beyond Y | 0.020 | 1.5 | 0.85 | 0.5 | 0.035 | 0.10 | yes (4 IS periods) | any free slot |
| 18 | MEC-BTCEQ-CORR-L | BTCEQ | post hoc re-test (later read) | 0.030 | 1 | 0.5 | 0.5 | 0.025 | 0.30 | yes (2027) | register before 2027-01-04 00:00 UTC if possible (first 2027 CME session), else window from registration; read 2028-01-10 |

Analyst priors are in the CSV (`analyst_prior`). Families are registry labels mapped by research/ledger/trials.yaml (each premise checks with `ledger.family_of`): HOLOPT takes OPTREL's label (O6FOMC -> OPTIONS); HOLMM takes USHOL's (TRAIT -> FORECAST); TSTOPX and FCROWD take TSTOP's / EDGE20's (DESKAUD -> FORECAST for the measurement, TRISK -> TREND_OVERLAY for the overlays); CLUSRISK takes CLUSX's; BTCEQ takes CRYEQ's; TFFBTC takes COTR's; MACROPC takes the macro_models label the premise finds; LOOPW takes LOOPH's (DESKAUD). Do not write FORECAST as a registry label. D-ids are descriptive (DESKAUD, no trial count). **Cross-regime** means two or more IS eras, or a 2027 read of a quantity first measured in 2026 or earlier.

---

### 1. MEC-IEV-USHOL (HOLOPT primary): do BTC options price NYSE holidays?

- **Claim.** For every NYSE-holiday weekday H (QQQ-gap rule, 12-22 artefact removed; 61 IS holidays with an ok w1 row: 7 / 18 / 15 / 21 in 2020 / 2021-22 / 2023-24H1 / 2024H2-26H1; HO 3), lev = ln w1(H) - mean ln w1(matched), w1 = OPTREL's D+1-expiry ATM total implied variance at H 08:00 UTC (it spans H 08:00 -> H+1 08:00, which holds the whole US session of H), matched = USHOL's frozen rule (same weekday, weeks -4 .. +4, no holiday, no CPI / NFP / FOMC within 3 days). **H1: pooled IS mean lev < 0 and below the design null's q05, with no IS period whose lev is above its null q95.** Contradicts iff pooled mean lev > the null's q95 (options price holidays as busier). Inconclusive otherwise, including the 'unpriced' outcome (lev inside the null band), which MEC-HOLVRP-BTC then reads.
- **Why.** USHOL: realised variance on holidays is about half (lr -0.68). H-W7: options barely discount weekends (weekend realised / implied 0.35 vs 0.84). If the option market prices the US calendar only through weekends, the holiday premium is a measurable gap; if it prices holidays, there is nothing to harvest and the desk's option narrative should say so.
- **Comparator.** optrel / o6fomc frozen estimators; ushol matched rule.
- **Data.** data/research/optrel/days_BTC.parquet (built; **no option file is opened**), cotx/raw QQQ, events.parquet. ETH arm: ethopt/days_ETH.parquet (one regime).
- **Arms.** ETH (19 IS holidays); D+2 expiry (w2); RMSE-filtered rows; Monday holidays vs Thanksgiving / Christmas / New Year; Good Friday alone; the day before a holiday (pre-positioning).
- **Seen.** OPTREL's event / matched rows (no holiday among its matched days by rule); O6F's file holds 5 holiday rows never reported as such. No holiday w1 was ever tabulated.
- **PS-1(d).** Pseudo-holiday sets with the real weekday and month mix on real w1 give the pass / contradiction lines; an injected lev of -0.10 on 61 days is recovered with the stated power; >= 3 holidays per cell.
- **Prior.** Analyst 0.40 (Deribit quotes calendar-time variance with some weekend weighting; single weekday holidays are likely ignored, so a priced effect is less likely than not, but dealers know Thanksgiving and Christmas) -> 0.267, capped **0.260**.
- **Realistic power.** If fully priced, the US session's share of daily variance (about 35-45 %) halving gives lev about -0.2; partial pricing (a third) -0.07. OPTREL's per-day lev dispersion puts the pooled SE near 0.03-0.04 on 61 days; with shrinkage **0.60**.
- **Cost break-even.** None in money for this id. The money case is a holiday short straddle (COST until D-TCAL-3) that needs MEC-HOLVRP-BTC first.
- **Decision changed.** The option-cost and option-narrative lines on holidays (desk); whether a holiday short-vol monetisation id is worth registering after D-TCAL-3 (user).
- **Null teaches.** Options ignore the NYSE calendar on weekdays; the holiday gap between realised and implied is then the open question (MEC-HOLVRP-BTC).

### 2. MEC-TSTOP-R72SIGN (TSTOPX primary): is a spec A trade under water at 72 h a loser?

- **Claim.** On EDGE20's frozen bn4h universe L stream (STOPBN's walk, live stop 4.0, signal exit; 560 / 469 / 790 closed trades, HO 131), let u = 1 if the trade's open net R (mark at the first 4h close after entry + 72 h, costs as EDGE20) is below 0. With l = share of eventual losers with u = 1 and w = share of eventual winners with u = 1, **H1: l - w > 0.20 and above the per-cell design-null threshold in each of 2021-22, 2023-24H1 and 2024H2-26H1**; HO reported. Contradicts iff l - w is below its null q05 in an era (being under water at 72 h says nothing about the outcome). Trades closed before 72 h (stopped early) are counted as losers with u = 1 by construction and reported separately; the primary uses trades open at 72 h (385 / 324 / 518 / 89 by EDGE20's fire counts).
- **Why.** TSTOP: every winner held > 72 h, so an unconditional 72 h stop truncates all of them. A conditional stop (exit at 72 h only if under water) keeps winners that are ahead and drops dead trades. Whether that is possible depends on how often winners are behind at 72 h.
- **Comparator.** tstop / edge20 frozen walks (7b0d5a1); TSTOP's rank worlds for thresholds.
- **Data.** casclong/bn4h, bn1h; by4h Bybit-only stream as an arm (one regime).
- **Arms.** 48 h and 120 h marks; u at R < -0.5; the by4h stream; the share of total winner R earned by winners with u = 1 (descriptive).
- **Seen.** TSTOP's MFE timing (79-89 % of winners reach 80 % of final MFE after 72 h) makes a high w possible: a winner can be flat or behind at 72 h. Not printed: u by outcome.
- **PS-1(d).** TSTOP's lesson: an entry-day bootstrap false-passed 26 %; thresholds come from 30 / 90-day block rank worlds on the real entry days, verified on 60-day worlds.
- **Prior.** Analyst 0.60 (trend losers tend to be losers early; but slow spec A winners often chop first) -> 0.40, capped **0.260**.
- **Realistic power.** Per era about 130-170 winners and 250-350 losers open at 72 h; a binomial SE of l - w near 0.05, about 0.08 after the day-level ICC; at a true 0.30 per era about 0.75, joint over three eras **0.45**.
- **Cost break-even.** None for this id; the money question is OVL-TSTOPCOND-WS16.
- **Decision changed.** The form of the plan time stop for trend intents: unconditional 72 h, conditional 72 h (exit only if under water), or the signal exit with a backstop (desk; `context.time_stop_h` plus a condition the watchdog would need: a Rust change the user approves).
- **Null teaches.** The state at 72 h carries no outcome information; a conditional stop is no better than a coin-flip exit, so the choice is the signal exit or a long backstop.

### 3. MEC-CLUS-JOINTSTOP (CLUSRISK primary): do same-cluster trades stop out together?

- **Claim.** On the unconstrained spec A stream (EDGE20's bn4h trades, no slot cap) in 2023-24H1 and 2024H2-26H1, for every pair of trades open at the same time in the same direction, J = 1 if both exit by their stop within 24 h of each other. With clusters from CLUSX / CLUSTR's frozen monthly partitions known at the later entry, **H1: P(J | same cluster) / P(J | different cluster, budget-matched random pairs) > 1.5 with calibrated lower bound > 1 in both eras**; HO reported. Contradicts iff the calibrated upper bound < 1 in an era.
- **Why.** The point of a same-bet clause is to avoid losing twice on one move. CLUSTR / CLUSX showed clusters mark residual correlation; whether that correlation shows up where money is lost (joint stop-outs of trend trades) was never measured, and it is the quantity the at-risk change would be justified by.
- **Comparator.** clusx.frozen partitions; budget-matched random pairs; same-label pairs (arm).
- **Data.** EDGE20 stream (frozen), data/research/clusx/clusters_{bn1h, by1h}.json.
- **Arms.** Same-label pairs; 12 h and 48 h windows; the by4h Bybit-only stream with by1h clusters (one regime); opposite-direction pairs (expected < 1).
- **Prior.** Analyst 0.60 (stops are hit on common moves; cluster mates share the move) -> 0.40, capped **0.260**.
- **Realistic power.** Placeholder **0.45**: the number of concurrent same-cluster pairs is unknown until D-CLUSRISK-P counts them (universe L has 20 coins, so same-cluster pairs may be few; the by4h arm has hundreds of coins).
- **Cost break-even.** None for this id; it is the risk justification of a Rust change.
- **Decision changed.** Whether the cluster clause (CLUSX option a / b) is justified by lower joint losses, not only by residual correlation (user; at-risk).
- **Null teaches.** Stops are hit by market-wide moves (btc_beta already covers them), not by cluster moves; the clause would not reduce joint losses.

### 4. MEC-USHOL-VOLU (HOLMM primary): is holiday quiet calm or thin?

- **Claim.** On NYSE-holiday weekdays 2021-26H1 (55 holidays), BTC's variance per unit of traded value falls: d = [ln RV24 - ln QV24](H) - mean [ln RV24 - ln QV24](matched) < 0 (QV24 = sum of bn1h quote volume over the UTC day), pooled below the design null's q05 with no era above its q95. Contradicts iff pooled d > the null's q95 (holidays are thin: volume falls faster than variance).
- **Why.** USHOL's bearing proposes letting the MM calm rule admit holidays. Market makers lose to adverse selection when flow is thin relative to moves. If volume falls by less than variance, holidays are calm (good for MM); if it falls by more, they are thin (a trap).
- **Seen.** The RV half (USHOL lr -0.68). d < 0 needs only lv > -0.68, so the supported outcome is likely; L 0.5.
- **Data.** casclong/bn1h (qv non-null on all 1,392 holiday hours); basket and ETH arms as USHOL.
- **Arms.** Trade count n instead of qv; the alt basket; ETH; Monday holidays vs year-end.
- **Prior.** Analyst 0.65 -> 0.433, capped **0.260**. **Realistic power 0.75.**
- **Decision changed.** The MM calm rule on holiday weekdays (desk / user), with MNT-HOLMM-L as the later money read. **Null teaches.** Holiday quiet is thinness; the weekend MM rule should not be extended to holidays.

### 5. MEC-HOLVRP-BTC (HOLOPT): the holiday variance gap between realised and implied

- **Claim.** g = ln(RV_08(H) / w1(H)) - mean ln(RV_08 / w1)(matched) < 0, RV_08 = bn1h realised variance over H 08:00 -> H+1 08:00 UTC (the option's window), pooled IS below the design null's q05; no period above its q95.
- **Seen.** USHOL's realised side on the UTC day. If MEC-IEV-USHOL finds lev near 0, g is close to the seen lr and nearly certain; if options price holidays fully, g is near 0. So g carries the joint answer, and its decision weight is conditional on item 1.
- **Prior.** Analyst 0.75 -> 0.50, capped **0.260**. **Realistic power 0.80.** **Decision changed.** Whether a holiday short-vol monetisation id is registered after D-TCAL-3 (user). **Null teaches.** Holiday variance is priced; no gap to harvest.

### 6. MEC-BTCEQ-USHRS (BTCEQ primary): is BTC's tie to Nasdaq a US-hours tie?

- **Claim.** On 2024-08-01 .. 2026-06-30 (one regime), the beta of BTC's bn1h log return to NQ_F's 1h log return (both vol-standardised by trailing 30-day 1h sigma) in US cash hours (bars inside 09:30-16:00 ET by the exchange calendar) exceeds the beta in Globex-only hours (18:00-09:30 ET, same days): b_cash - b_glob > 0 with day-cluster lb90 > 0; HO reported. Contradicts iff ub90 < 0.
- **Why.** CLUSX: BTC=F's tie to ES / NQ is growing on daily closes; CRYEQ: QQQ falls on BTC stress days. If the tie lives in US cash hours, a same-bet or group cap between crypto and stock perps matters then and not overnight; the desk's TradFi perp book trades mostly in cash hours.
- **Data.** data/raw/ext/NQ_F_1h (13,737 rows), ES_F_1h; casclong/bn1h BTCUSDT, ETHUSDT.
- **Arms.** ES instead of NQ; QQQ 1h (2024-01 ..); ETH; the first cash hour alone; BTC stress days only (CRYEQ's definition).
- **Prior.** Analyst 0.60 -> 0.40, capped **0.260**. **Realistic power 0.70** (about 3,000 cash and 6,000 Globex hours; day clustering halves the effective N).
- **Decision changed.** Whether a crypto / stock-perp group cap, if the user adopts one (CRYEQ bearing), is session-tagged (user). **Null teaches.** The tie is the same around the clock; a session tag adds nothing.

### 7. MEC-TFFBTC-BASIS (TFFBTC primary): the basis-trade footprint in CME BTC positioning

- **Claim.** Weekly (TFF report Tuesday, known the following Friday per cotx release_date, FEEDQA's rule), Delta L = change in leveraged money's net short as a share of open interest in CME Bitcoin; Delta B = change in the CME annualised basis, ln(BTC_F / BTC-USD) x 365 / days-to-roll proxy (yfinance continuous, Tuesday closes). **H1: slope of Delta L on Delta B > 0 with HAC lb90 > 0 pooled 2018-04 .. 2026-06, and no period (2018-20, 2021-22, 2023-24H1, 2024H2-26H1) with ub90 < 0**; HO reported.
- **Why.** The textbook reading of CME BTC positioning is that leveraged funds' short is the basis trade's hedge leg (long spot / ETF, short CME), so it should grow when the basis pays. If that holds on our data, TFF tells the desk who holds the other side of its funding-minus-basis monitor line (EDGE19's bearing) and when carry crowding is building (a reflexivity view).
- **Seen.** H-STRANGE1-C15 used the same series as a high / low flag on expiry days (inconclusive on its own target); the basis-positioning link was never estimated.
- **Data.** data/raw/cftc/gpe5-46if (455 rows), cotx/raw BTC_F and BTC-USD.
- **Arms.** Asset managers' net long instead; levels with a cointegration check (ADF + KPSS on both); the ETF era alone (2024-01 ..).
- **Prior.** Analyst 0.65 -> 0.433, capped **0.260**. **Realistic power 0.50** (about 110-140 weekly changes per period; yfinance basis is noisy around rolls: D-TFF-BTC flags roll weeks).
- **Decision changed.** Whether the funding-minus-CME-basis monitor line carries a positioning leg (desk / user). **Null teaches.** CME BTC's leveraged short is not basis-driven on weekly data; TFF is not a carry-crowding gauge.

### 8. OSA-CLUSRISK-BOOK (CLUSRISK): does a cluster clause thin the book's loss tail?

- **Claim.** EDGE20's 3-slot book with identical signals: ES5 (mean of the worst 5 % of daily book net R, marked to market) is smaller in magnitude with the cluster clause than with the sector-label clause: ES5_lab - ES5_clus < 0 is the loss-side difference; H1: the cluster book's ES5 is less negative with EDGE20's block label-swap randomisation p < 0.05 in 2023-24H1 and 2024H2-26H1. Contradicts iff the label book's ES5 is less negative at p < 0.05 in an era.
- **Why.** EDGE20 prices the clause in net R per day; the user's question is its effect on book risk. EDGE20's overlap counts show the clauses differ on about 30 % of admitted entries.
- **Prior.** Analyst 0.40 -> 0.267, capped **0.200**. **Realistic power 0.10** (ES5 on about 900 book days per era is noisy; EDGE20 found the cluster clause nearly a subset of the sector clause, so the two books differ only by 28-57 path-dependent trades each way). **Seen.** EDGE20's block counts and OVL-CLUSCAP-WS16's net R (D -0.029 / -0.076 R per day, inconclusive), read at commit time; this id reads only ES5, a statistic EDGE20 did not compute. If the premise finds the books' daily R nearly identical, the desk should drop it rather than run it.
- **Decision changed.** The risk case for the at-risk clause (user). **Null teaches.** At 3 slots the clause choice does not move the loss tail; decide it on simplicity.

### 9. MEC-TFPERP-HOL-L (HOLMM, later read): stock and metal perps on 2027 NYSE holidays

- **Claim.** On the 2027 NYSE holidays from 01-18 (MLK 01-18, Presidents 02-15, Good Friday 03-26, Memorial 05-31, Juneteenth 06-18, Independence 07-05, Labor 09-06, Thanksgiving 11-25, Christmas 12-24: 9 days), the lake's Bybit TradFi-like perps (20 names; those with >= 180 days of bars at registration) have lower UTC-day realised variance than on matched weekdays (pooled lr < 0 below a design null drawn from 2027 ordinary weekdays), and their beta to BTC is reported beside MEC-TFPERP-WKBTC's weekend reading.
- **Why.** A holiday is a weekday without the underlying. CRYEQ found weekend stock-perp beta to BTC lower; no rule says how stock perps behave on US holidays, and the desk trades them then.
- **Prior.** Analyst 0.60 -> 0.40, capped **0.260**. **Feasibility 0.6** (lake passive; the TradFi names' bar coverage is D-LATER21-CENSUS's job). **Power 0.30.** **Register before 2027-01-18 00:00 UTC; read on or after 2028-01-10.**
- **Decision changed.** Weekend rules (stops, MM, risk) applied to stock perps on holidays (desk / user). **Null teaches.** Stock perps keep trading like weekdays on holidays; no special treatment.

### 10. MEC-IEV-USHOL-L (HOLOPT, later read): the 2027 holidays in BTC option prices

- **Claim.** MEC-IEV-USHOL's rule on the 9 2027 holidays from 01-18, w1 from the Deribit recorder (OPTW2-style fits built read-only) or a user-approved history pull, null from 2027 ordinary weekdays.
- **Prior.** Analyst 0.40 -> **0.260** (mechanical later read). **Feasibility 0.4** (recorder gaps during sleep: 16 files on 12-31, 22 on 01-01; fit build needs a user decision). **Power 0.25.** **Register before 2027-01-18 00:00 UTC; read on or after 2028-01-10.** **Decision changed / null teaches.** As item 1, out of sample.

### 11. OVL-TSTOPSLOT-WS16 (TSTOPX): time stops that recycle slots

- **Claim.** EDGE20's 3-slot book (sector clause, as live), entries re-evaluated when a slot frees (a candidate refused earlier cannot enter late; only candidates arriving after the free slot are admitted, in entry order): book net R per day S with a 72 h time stop vs S with the signal exit; S_72 - S_sig > 0 with the block label-swap randomisation at p < 0.05 in each IS era. Contradicts iff p_lo < 0.05 in an era.
- **Why.** 74-79 % of candidates are refused for full slots under the signal exit (EDGE20 premise). A time stop cuts winners but admits refused signals; EDGE20's identical-entry design cannot price this.
- **Arms (post hoc, labelled).** Backstops at 900 h and 1,200 h (TSTOP's q75 / q90, seen; EDGE20's identical-entry 1,200 h arm printed D about 0); the conditional stop of item 12 with recycling.
- **Prior.** Analyst 0.25 -> 0.083, capped **0.030**. **Realistic power 0.20.** **Decision changed.** Whether slot occupancy argues for a time stop despite TSTOP (user). **Null teaches.** Slot turnover does not pay for cut winners; a long hold on three slots is the better book.

### 12. OVL-TSTOPCOND-WS16 (TSTOPX): a conditional 72-hour time stop on spec A

- **Claim.** Spec A on bn4h universe L, identical entries: exit at the first 4h close after entry + 72 h **only if** open net R < 0 there, else hold to the signal or stop; D = mean net R per trade (conditional) - (signal exit) > 0 with EDGE20's block label-swap randomisation (30-day blocks, registered t readings) in each IS era. Contradicts iff p_lo < 0.05 in an era.
- **Arms.** 48 h, 120 h; R < -0.5; the by4h stream.
- **Seen (EDGE20, read at commit time).** The unconditional 72 h stop cuts losers for about +0.54 R and leaves winners 24-31 % of their R. The conditional stop's D is, up to costs, those two printed pieces weighted by l and w (MEC-TSTOP-R72SIGN), so most of its answer follows from item 2; L lowered from 1 to 0.5 for that reason. Register it with item 2 or not at all.
- **Prior.** Analyst 0.30 (cutting trades under water at 72 h saves part of the losers' R; the cost is the winners that were behind) -> 0.10, capped **0.030**. **Realistic power 0.30.** **Cost break-even.** Costs are per trade and identical except the earlier exit's taker leg (EDGE20's cost model). **Decision changed.** The trend intent's time-stop form (desk; a watchdog condition is a Rust change the user approves). **Null teaches.** No cheap middle ground: the signal exit or a long backstop.

### 13. OVL-FCROWD-EXIT-WS16 (FCROWD): the challenge card's funding point as an exit

- **Claim.** Spec A open trades on bn4h universe L, identical entries: exit at the first 4h close at which the coin's last Binance funding print sits at or above the 90th percentile of its trailing 90-day prints for a long (at or below the 10th for a short), as challenge.score_points' P_funding; D = mean net R per trade (card exit, funding paid included) - (signal exit) > 0 with EDGE20's randomisation in each IS era. Contradicts iff p_lo < 0.05 in an era (the rule beats the crowd).
- **Why.** Crowd-vs-rule lead: the card tells open trend trades to tighten or scale out when their side is crowded; TSTOP says early exits cut spec A's payoff. H-TR-20 / 27 test crowding at entry and H-CH3D-1 / 2 the card's verdict over 72 h; neither tests the funding point as an exit over the full hold.
- **Arms.** Tighten instead of exit (stop to 2 sigma); the card's full reversal-warning verdict; Bybit funding on by4h (2024-12 .., one regime).
- **Prior.** Analyst 0.20 -> 0.067, capped **0.030**. **Realistic power 0.30** on the contradiction side. **Decision changed.** The card's text for open spec A trades (desk; card version change). **Null teaches.** Funding crowding on an open trend trade is noise against the signal exit; drop the point from the card's exit advice.

### 14. OSA-MACROPCA-RV (MACROPC): macro factors beside HAR for BTC monthly variance

- **Claim.** Monthly, expanding window from 2015, point in time (FRED rows by known_ts): three factors from a PCA of the 26 macro series after hierarchical-clustering compression (one representative per cluster at a 0.7 correlation cut, fixed before fitting) improve the out-of-sample QLIKE of next-month BTC log RV over HAR-RV alone: Diebold-Mariano with HAC, calibrated on a no-signal factor panel, in 2015-20 (BTC-USD daily RV) and 2021-26 (bn1h RV). Model families as arms: ridge, partial least squares, a small gradient-boosted tree, each with residual checks (Ljung-Box, ADF + KPSS on inputs, VIF before and after compression).
- **Prior.** Analyst 0.06 -> 0.020 (X beyond Y cap; 0 of 55 so far). **Power 0.10.** **Decision changed.** Whether a macro line earns a place in the printed regime context (desk). **Null teaches.** Monthly macro state adds nothing to crypto variance beyond its own history, as the charter's prior expects.

### 15. AUD-LOOPH-EV-F (LOOPW): the detector with an event-log wake source, as a forward audit

- **Claim.** AUD-LOOPH-F's frozen detector (k 1.5 / m 3 / P1 / E 2) with one change: wake / boot exemptions from the System event log (Kernel-Power 506 / 507, Power-Troubleshooter 1, EventLog 6005) instead of live_nn markers; same window (2027-01-04 .. 03-31), truth and rule. Supports iff every truth run is flagged within 2 slots and the false-episode upper bound <= 1 per producer-week, and its false-episode count is below AUD-LOOPH-F's on the same slots (reported).
- **Prior.** Analyst 0.50 -> **0.030** (post hoc: the change was chosen after 4 of 7 false episodes were seen; audit counter-reading 0.30). **Power 0.40.** **Register before 2027-01-04 00:00 UTC** after D-LOOPH-WAKE. **Decision changed.** Which wake source a deployed loop-health flag uses (desk). **Null teaches.** The event log does not mark modern-standby spans reliably either; judge artefact ages on the check's own clock.

### 16. MNT-HOLMM-L (HOLMM, later read): the weekend MM replay on 2027 holidays

- **Claim.** The frozen weekend MM simulator and config (config/mm_weekend_auto.yaml as hashed at registration) replayed on flow_3s for the 9 2027 NYSE holidays from 01-18 and on matched ordinary weekdays: mean net P&L per symbol-day (maker fees, inventory marked at the day's end) on holidays - matched > 0, paired sign test and a day-block bootstrap.
- **Prior.** Analyst 0.20 -> 0.067, capped **0.030** (WKMM nulls; five weekend TradFi MM studies null). **Feasibility 0.5** (the holiday days of flow_3s must survive the ~02-10 prune or be archived; if the replay reads c3-format files, `costaud.build` must be regenerated, heavy slot, since c3 was deleted on 12-31). **Power 0.15.** **Register before 2027-01-18 00:00 UTC.** **Decision changed.** The MM calm rule on holidays (desk / user). **Null teaches.** Holidays are not MM days at our fees.

### 17. OSA-COTR-BTC (TFFBTC): crowding in CME BTC and BTC's semivariance

- **Claim.** H-COTR-1's design (|z156| of the relevant group's net / OI; asset managers as the directional crowd, leveraged money as an arm) on CME Bitcoin: crowding predicts larger next-4-week realised semivariance against the crowd's side beyond HAR-RS (bn1h 2021 .., BTC-USD daily before), Driscoll-Kraay replaced by HAC (one market).
- **Prior.** Analyst 0.06 -> **0.020** (X beyond Y). **Power 0.10** (about 430 weekly rows, one market). **Decision changed.** A positioning line on the BTC card (desk). **Null teaches.** CME positioning carries no crash information for BTC beyond its own variance.

### 18. MEC-BTCEQ-CORR-L (BTCEQ, later read): CME BTC and equities in 2027

- **Claim.** On 2027 daily closes (cotx refresh), the correlation of vol-standardised BTC_F and ES_F returns exceeds the 2019-2022 mean of yearly correlations (frozen from history at registration), with a Fisher-z bound.
- **Prior.** Analyst 0.50 -> **0.030** (post hoc: 'tie growing' is CLUSX's printed trend; mechanical counter-reading 0.26). **Power 0.30.** Register before 2027-01-04 00:00 UTC if possible (the first 2027 CME session), else the window starts at registration. **Decision changed.** CLUSX's yearly re-check of CME BTC's grouping (user). **Null teaches.** The tie was a 2024-26 episode.

## 7. Exact checks (no prior; descriptive)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-HOLOPT-P** | HOLOPT | Do the holiday rows build, and do OPTREL and USHOL reproduce? | Holiday list (QQQ gap vs USHOL's rule-based list, 12-22 artefact); ok w1 and w2 rows per holiday and matched day; fit source per row (OPTW2 / SVIX); RB-1: OPTREL's five BTC days, USHOL's E3 lr; the design null on real w1 with its size | optrel / ethopt day files, QQQ, bn1h | HOLOPT premise |
| 2 | **D-TSTOPX-P** | TSTOPX | Do EDGE20's stream and counts reproduce, and can R at 72 h be marked point in time? | RB-1: TSTOP winners 166 / 127 / 172 / 51, EDGE20 trades 560 / 469 / 790 / 131 and fire counts; the 72 h mark masked until registration; rank-world thresholds for l - w; recycling on a planted stream | bn4h, EDGE20 code | TSTOPX premise |
| 3 | **D-SLOTBIND** | DCHK21 / TSTOPX | How often are all 3 slots full, and how many refusals does each exit rule create? | Share of book hours with 3 open trades and refusal counts under signal, 72 h, conditional 72 h and 1,200 h exits, with recycling (counts, no R) | EDGE20 book | the slot-occupancy side of the time-stop default (user) |
| 4 | **D-CLUSRISK-P** | CLUSRISK | How many concurrent same-cluster, same-label and random pairs exist? | Pair census by era and stream; RB-1: CLUSX E3 D, EDGE20 block counts; the joint-stop ratio's placebo | EDGE20 stream, clusx partitions, by4h | CLUSRISK premise (power) |
| 5 | **D-HOLMM-P** | HOLMM | Do volume and the MM replay inputs exist for every day? | qv / n coverage on holidays and matched days; which MM replay reads flow_3s directly and which needs c3 (costaud.build, deleted 12-31); config hash; RB-1: USHOL E3 lr | bn1h, flow_3s, mm_weekend code | HOLMM premise; the regeneration cost |
| 6 | **D-TFF-BTC** | DCHK21 / TFFBTC | Is TFF Bitcoin complete, correctly dated and the right contract? | Rows per year (pilot: 39, 52 ... 51), release_date mapping (FEEDQA's rule), duplicate weeks, the Micro Bitcoin contract's absence, roll weeks in yfinance BTC=F; RB-1: H-STRANGE1-C15's LM-high flags; why IDEATION-19 / 20 listed it as missing | data/raw/cftc, cotx | TFFBTC premise; corrects the data-gap list |
| 7 | **D-BTCEQ-P** | BTCEQ | Are the sessions tagged right? | NQ_F 1h timestamps vs the CME calendar (DST, holidays, the daily halt), overlap with bn1h, yfinance gaps; RB-1: CRYEQ's D on one era | ext, bn1h, cotx | BTCEQ premise |
| 8 | **D-FCROWD-P** | FCROWD | Does the card's trigger reproduce on history? | challenge.score_points' P_funding on three stored desk cards; Binance funding coverage per universe-L coin; trigger counts on open spec A trades per era (counts, no R) | relx funding, desk cards, EDGE20 stream | FCROWD premise (power) |
| 9 | **D-LOOPH-WAKE** | LOOPW | With event-log wake exemptions, how many of the 7 false episodes go, and are both truth runs still flagged? | D-LOOPH-REPLAY re-run with the wake source swapped (848 slots) | research/desk, loop logs, System event log | AUD-LOOPH-EV-F's registration (before 01-04) |
| 10 | **D-STANDBY-WRITES** | DCHK21 / LOOPW | What do scheduled loops write during modern standby? | Event-log standby spans vs lake rows' known_ts and write times and producer artefacts in those spans (counts) | lake, artefacts, event log | queue 0a's known_ts fix (user); principle 3 |
| 11 | **D-LATER21-CENSUS** | DCHK21 | Will the 2027 holiday reads have units? | TradFi perps in the lake with >= 180 days of bars and fresh 2027 bars; recorder coverage for holiday w1; flow_3s retention vs the ~02-10 prune | lake, deribit_rec, flow_3s | whether the -L reads are data-failed in advance (desk / user) |
| 12 | **D-MACROPC-P** | MACROPC | Is the macro panel point in time and well conditioned? | known_ts per row vs release lags; ADF + KPSS; VIF before and after cluster compression; RB-1: macro_models m1's stored evaluation | data/research/macro | MACROPC premise |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, 2-3 at a time)

**No job may run in the BiG360 nightly window (about 21:00 .. 01:30 UTC).** This round was written inside it (git and counts only). Heavy work (only MNT-HOLMM-L's possible c3 rebuild) goes outside the window and never beside two other jobs.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **LOOPW**: D-LOOPH-WAKE, then register AUD-LOOPH-EV-F; D-STANDBY-WRITES | **01-02 01:30 .. 01-03 23:59** | light, `--mb 600`; minutes | AUD-LOOPH-EV-F before 2027-01-04 00:00 UTC or it gets its own later window. Register MEC-BTCEQ-CORR-L in the same window if picked |
| 2 | **HOLOPT**: D-HOLOPT-P; register three ids; run | 01-02 after 01:30 | light, `--mb 600`; under 1 h | day files only; no option file opened |
| 3 | **HOLMM**: D-HOLMM-P; register three ids (the two -L reads **before 01-18 00:00**); run MEC-USHOL-VOLU | 01-02 after 01:30 | light, `--mb 600`; under 1 h | bn1h |
| 4 | **TSTOPX**: D-TSTOPX-P, D-SLOTBIND; register; run | 01-02 after 01:30 (EDGE20 finished 01-01) | light, `--mb 1000`; about 1 h | reuses EDGE20's frozen stream and book |
| 5 | **CLUSRISK**: D-CLUSRISK-P; register; run | when a slot frees (EDGE20 and D-CLUSBLOCK finished 01-01) | light, `--mb 1200`; about 1.5 h | by4h arm streamed per symbol |
| 6 | **BTCEQ**: D-BTCEQ-P; register; run | any free slot | light, `--mb 600`; under 1 h | |
| 7 | **TFFBTC**: D-TFF-BTC; register; run | any free slot | light, `--mb 600`; under 1 h | corrects the data-gap list whatever is picked |
| 8 | **FCROWD**: D-FCROWD-P; register; run | after TSTOPX | light, `--mb 1000`; about 1 h | |
| 9 | **MACROPC**: D-MACROPC-P; register; run | last | light, `--mb 800`; under 1 h | |
| - | **DCHK21** (D-LATER21-CENSUS) | before 01-18 | light, `--mb 600` | feeds the -L registrations |

D-KNOWNTS-RERUN and EDGE20 keep their places; nothing here runs beside them if it would take the third slot's RAM below 1.2 GB free.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **ETH option history, monthly pulls** (carried; the oldest month drops off Deribit every month) | about 10 MB a month | every ETH option later read | **high** |
| 2 | **BTC option fits for 2027** (recorder-built OPTW2-style fits, or a history pull; the history ends 2026-11-13, the day file 2026-12-17) | about 5 MB a month | MEC-IEV-USHOL-L, MEC-IEV-NFP-L, MEC-IEV-CPI-ALL-L | medium |
| 3 | **flow_3s for the 2027 holidays kept or archived** (prune planned ~02-10) | about 0.3 GB a day | MNT-HOLMM-L | medium |
| 4 | **cotx and CFTC TFF weekly refresh through 2027** (TFF ends 2026-12-16, QQQ 2026-12-21) | KB-MB a month | MEC-BTCEQ-CORR-L, TFFBTC later reads, the 2027 holiday calendar check | medium |
| 5 | **NFP consensus / surprise series** | KB | the 'NFP priced since 2024H2' regime question | low |
| 6 | **ES / NQ intraday before 2024-08** | MB | BTCEQ across regimes | low |
| 7 | **Correction**: 'CFTC TFF for CME BTC' is on disk (455 rows); strike it from the carried gap lists of IDEATION-19 / 20 | - | - | - |
| 8 | **Disk** (carried, queue 000 / 12g) and the off-disk option-history copy (carried) | - | every 2027 read; irreplaceable data | **high** |

## 10. Below the cut (kept for later rounds)

- A holiday short straddle: only if HOLOPT finds holidays unpriced and D-TCAL-3 gives a half-spread model.
- A conditional time stop in the watchdog: only after TSTOPX and the user's view on slots.
- A session-tagged crypto / stock-perp group cap: only after BTCEQ and a user decision on a group cap at all.
- A TFF carry-crowding line on the monitor: only after TFFBTC.
- The MM calm rule on holidays: after MEC-USHOL-VOLU, with MNT-HOLMM-L as the money read.
- An event-log wake source in a deployed loop-health flag: the desk may deploy it after D-LOOPH-WAKE; AUD-LOOPH-EV-F then reads the deployed version.
- Chinese New Year on crypto: after a hand calendar and more years.

## 11. Caveats

- **Survival here licenses option-cost lines, a conditional stop form, a clause's risk case, an MM calm-rule extension, a session tag and a monitor line, not edges.** The overlays, the monetisation read and the X-beyond-Y ids are priced as what they are (0.02-0.03).
- **Two of the strongest-powered ids reuse a seen half** (MEC-HOLVRP-BTC, MEC-USHOL-VOLU): a support there is partly USHOL's result again, which is why their L is 0.5.
- **TSTOPX and CLUSRISK read EDGE20's stream, and EDGE20's verdicts printed before this file was committed** (both inconclusive; disclosed in Seen). They compute statistics EDGE20 did not (the sign split at 72 h, recycling, joint stop-outs, ES5); OVL-TSTOPCOND-WS16 is largely arithmetic on EDGE20's printed pieces once l and w are known.
- **BTCEQ is one regime** (2024-08 ..) and yfinance NQ_F 1h has gaps around rolls and halts.
- **TFFBTC's basis is a yfinance continuous-contract proxy**; weekly roll weeks distort it (D-TFF-BTC flags them).
- **HOLOPT's fits after 2026-11-13 are OPTW2 / SVIX fits from the same print stream** (D-OPTFIT-SRC), not trade-built history; two HO holidays fall in that span.
- **MNT-HOLMM-L may cost a heavy rebuild** of a folder deleted on 12-31; it is the only candidate that does.

## 12. Raw idea index (66)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | BTC options on NYSE holidays | KEEP | MEC-IEV-USHOL |
| R02 | the sign of open R at 72 h by outcome | KEEP | MEC-TSTOP-R72SIGN |
| R03 | joint stop-outs of same-cluster trades | KEEP | MEC-CLUS-JOINTSTOP |
| R04 | holiday volume vs variance (calm or thin) | KEEP | MEC-USHOL-VOLU |
| R05 | holiday realised / implied gap | KEEP | MEC-HOLVRP-BTC |
| R06 | BTC's beta to NQ in cash vs Globex hours | KEEP | MEC-BTCEQ-USHRS |
| R07 | TFF leveraged short vs the CME basis | KEEP | MEC-TFFBTC-BASIS |
| R08 | cluster clause and the book's loss tail | KEEP | OSA-CLUSRISK-BOOK |
| R09 | stock and metal perps on 2027 holidays | KEEP | MEC-TFPERP-HOL-L |
| R10 | 2027 holidays in BTC option prices | KEEP | MEC-IEV-USHOL-L |
| R11 | conditional 72 h stop on spec A | KEEP | OVL-TSTOPCOND-WS16 |
| R12 | time stops that recycle slots | KEEP | OVL-TSTOPSLOT-WS16 |
| R13 | the card's funding point as an exit (crowd vs rule) | KEEP | OVL-FCROWD-EXIT-WS16 |
| R14 | macro PCA / cluster factors beside HAR | KEEP | OSA-MACROPCA-RV |
| R15 | loop detector with event-log wake, forward | KEEP | AUD-LOOPH-EV-F |
| R16 | weekend MM replay on 2027 holidays | KEEP | MNT-HOLMM-L |
| R17 | CME BTC crowding and semivariance | KEEP | OSA-COTR-BTC |
| R18 | CME BTC-equity correlation in 2027 | KEEP | MEC-BTCEQ-CORR-L |
| R19-R30 | HOLOPT premise; TSTOPX premise; slot binding census; CLUSRISK pair census; HOLMM premise; TFF Bitcoin check; session tagging; card trigger replay; event-log wake replay; standby writes; 2027 unit census; macro panel premise | D | D-HOLOPT-P, D-TSTOPX-P, D-SLOTBIND, D-CLUSRISK-P, D-HOLMM-P, D-TFF-BTC, D-BTCEQ-P, D-FCROWD-P, D-LOOPH-WAKE, D-STANDBY-WRITES, D-LATER21-CENSUS, D-MACROPC-P |
| R31 | ETH holiday w1 | VAR | MEC-IEV-USHOL |
| R32 | D+2 and strike-filtered holiday fits | VAR | MEC-IEV-USHOL |
| R33 | Monday vs year-end holidays, Good Friday | VAR | MEC-IEV-USHOL |
| R34 | conditional stop at 48 / 120 h and R < -0.5 | VAR | OVL-TSTOPCOND-WS16 |
| R35 | q75 / q90 backstops with recycling | VAR | OVL-TSTOPSLOT-WS16 (post hoc arms) |
| R36 | same-label / random comparators, 12 / 48 h | VAR | MEC-CLUS-JOINTSTOP |
| R37 | trade count instead of quote volume | VAR | MEC-USHOL-VOLU |
| R38 | asset-manager net long | VAR | MEC-TFFBTC-BASIS |
| R39 | QQQ 1h, ETH | VAR | MEC-BTCEQ-USHRS |
| R40 | the card's full reversal verdict as trigger | VAR | OVL-FCROWD-EXIT-WS16 |
| R41 | q90 backstop on spec A net R | DUP | EDGE20's 1,200 h arm |
| R42 | slot choice by strongest signal | DUP | H-TRENDX-5 (contradicts) |
| R43 | CME gap fill | DUP | H-W4 |
| R44 | CME expiry / BRR window with TFF | DUP | H-STRANGE1-C15 / C16 |
| R45 | CPI / NFP tail after 08:30 incl. US open | DUP | AUD-D2-TAIL-0830 |
| R46 | ETH / BTC option bump ratio | DUP | ETHOPT arms, MEC-IEV-ETH-*-L |
| R47 | funding crowding at entry | DUP | H-TR-20, H-TR-27 |
| R48 | weekend implied variance | DUP | H-W7 |
| R49 | crowding -> semivariance on futures | DUP | H-COTR-1 |
| R50 | cluster cap net R per day | DUP | OVL-CLUSCAP-WS16 (inconclusive) |
| R51 | Mincer-Zarnowitz of the printed sigma | LOW | QLIKE tests decide |
| R52 | BTC dominance regime and alt beta | LOW | no rule would use it |
| R53 | daylight-saving shifts | LOW | windows already in ET |
| R54 | holiday short straddle | COST | half-spread model failed; D-TCAL-3 |
| R55 | TFF-signalled CME basis trade | COST | CME data paid; roll unmeasurable |
| R56 | releases on Good Friday | POW | 4 events |
| R57 | Chinese New Year week | POW | 6 events |
| R58 | spec A on stock perps with time stops | POW | 2025-26 only |
| R59 | option term-structure trend filter | POW | ~10 BTC signals a year |
| R60 | NFP surprise size as regime conditioner | DATA | gap 5 |
| R61 | ES / NQ intraday before 2024-08 | DATA | gap 6 |
| R62 | stock-perp 3 s data on many holidays | DATA | flow_3s holds 3 |
| R63 | NFP priced since 2024H2 across policy regimes | SEEN | OPTREL / ETHOPT printed; MEC-IEV-NFP-L |
| R64 | BTC_F-ES_F correlation trend 2018-26 | SEEN | CLUSX arm; re-routed to R18 |
| R65 | ETH FOMC bump catching up in 2026H2 | SEEN | ETHOPT re-test; MEC-IEV-ETH-FOMC-L |
| R66 | BTC / ETH event straddles | EXH | option monetisation around CPI / FOMC |
