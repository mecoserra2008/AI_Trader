# IDEATION-22 2027-01-02a: whether BTC options' calendar discount is growing for weekends too, whether BTC's tie to Nasdaq is a shock tie, joint stops and refused trades on the Bybit-only spec A stream, European bank holidays on crypto, the card's 'OI exhausting' point, and a spec A time-stop form on unseen data (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the eighth round priced under charter v4. Section 7 lists 12 exact checks (D-ids) that need no prior. **No heavy job may start inside the BiG360 nightly window (about 21:00 .. 01:30 UTC).** This round was written inside it; its pilot was two light count scripts (peak well under 800 MB, seconds each). **One deadline: AUD-LOOPH-AWAKE-F must be registered before 2027-01-04 00:00 UTC to share AUD-LOOPH-F's and AUD-LOOPH-EV-F's window (D-LOOPH-AWAKE first).**

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - the charter v4 paragraph of research/PIPELINE.md and research/reports/meta4_2026-12-30.md, as applied by IDEATION-21 (research/ideation/2027-01-01a_candidates.md, eb92584), whose structure and CSV columns this file follows;
  - research/PIPELINE.md at origin e43147a (running: TFFBTC, FCROWD, this round; queue 0 names MACROPC next; the Done rows through BTCEQ, CLUSRISK, HOLMM, LOOPW, TSTOPX, HOLOPT, IDEATION-21, EDGE20, D-KNOWNTS-RERUN, ETHOPT, CLUSX, TSTOP, ALTD2, the sleep and BiG360 night, LOOPH, the 12-31 disk cleanup);
  - today's results through their bearing and mistake sections: research/reports/{tstopx, clusrisk, btceq, holmm, holopt, loopw, edge20, tstop, altd2, clusx, ethopt, dchk19b}_2027-01-01.md and their premises; the Done rows of {looph}_2026-12-31 and {costopx, stresscorr, cryeq, crysess, ushol, optrel, d2fine, clustr, captrue, sighar, stopbn, edge19, xcoup, crystate}_2026-12-30 (through PIPELINE and the reports where a candidate touches them);
  - **FCROWD's premise (7a7e2b9) landed on origin while this screen ran, and its results (a4d4083) and TFFBTC's premise, registration and ledger (eea9acc, f80f225, 124b16b) landed before commit (origin cd29360: FCROWD done, MACROPC running). They were read at commit time and are disclosed as seen: OVL-FCROWD-EXIT-WS16 inconclusive / inconclusive, D -0.055 / -0.467 / -0.103 R per trade, HO -0.791, against calibrated lines lo -3.41 / -5.79 / -4.68 / -3.73 (premise HO power 0.014). That moved one power (OVL-OIEXH-EXIT-WS16 0.35 -> 0.10); no candidate was added or dropped; the diary entry, written before they were read, quotes the earlier power-weighted sum 1.50.** Nothing below touches the funding point, FCROWD's or TFFBTC's ids; TFFBTC (MEC-TFFBTC-BASIS, OSA-COTR-BTC, D-TFF-BTC) and MACROPC (OSA-MACROPCA-RV, D-MACROPC-P) are not re-proposed; MEC-TFF-AMTIE starts only after TFFBTC's premise has checked the TFF file;
  - research/hypotheses.yaml at origin (3,011 top-level ids), research/hypotheses_pending, research/ledger/forward_reads.yaml (8,610 lines) and hypotheses_results.jsonl (verdict lines of the routed ids only). Every id and programme name below was checked against the registry, the pending blocks, PIPELINE, the ledger and the ideation files of rounds 1-21: none collides. Topic searches routed duplicates (section 5): weekend perp price discovery of the reopen (H-XT-5 / 6, H-XG-10), the Saturday option day's monetisation (H-GX-11), weekend variance risk premium on 7-day options (H-W7), the card's full verdict (H-CH3D-1 / 2), small sequence models against linear ones (H-MODX-S3), the stress co-stop ratio (COSTOPX, KILLFUT), the session beta (MEC-BTCEQ-USHRS, -L);
  - src/ai_trader/desk/challenge.py (challenge3d.v1: `oi_class` with OI_MIN 0.01 and MOVE_MIN_SIG 0.5; 'exhausting' = price with the position and 24 h OI falling) and the desk's challenge cards of 2027-01-01 (ENA long: '24h OI -2.2 % with price +1.7 sigma in our favour: exhausting'; DOGE and ENA: 'funding at p9 / p100 of its window (our side crowded / paying)');
  - data/research/_disk_audit_20261231.md (the folders deleted on 12-31 and their regenerate commands; **no candidate below reads a deleted folder**).
- **Data hashes** (sha256[:16], computed by the pilot): optrel/days_BTC 724e9f248ba41f96; ethopt/days_ETH c7e714b351dbdc65; cotx/raw QQQ 1283d21a4a8a2cf8 (last row 2026-12-21); cotx/raw NQ_F 0b118f5d8cc46be4; cotx/raw BTC_F e0276e143b7920ed; data/raw/ext/NQ_F_1h 0d36740d8a479e1b. bn1h / bn4h, by1h / by4h, the TFF file (b9ed3da40d4de01e per IDEATION-21) and IDX_VIX are hashed by each premise.
- **Light pilot.** Two scripts under the governor (`.venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name ideation22`), rc 0 each, seconds each. They returned **counts only**:
  - `ok` rows of the OPTREL / ETHOPT day files by weekday and on European holidays (only `day` and `ok` were read; **no w1, rv or sig value was read**);
  - European bank-holiday weekdays (Easter Monday, Ascension, Whit Monday, 1 May, UK early-May and summer bank holidays, 26 December; hand rules from the Easter date) with and without a QQQ row, and bn1h BTC hours with a non-null quote volume on them (the null flag only);
  - NQ_F days and 1h bars whose own return is beyond 2 or 3 trailing sds (the **conditioner** only; no BTC return was read), and BTC_F rows on those days;
  - by4h / by1h symbol counts and timestamp ranges; the 30 symbols of config/mm_weekend_auto.yaml (read-only) found in by1h / bn1h;
  - option history file names (no option file opened); TFF market names and row counts;
  - bn1h rows with a non-null `oi` per era (the validity flag only; no level or change);
  - whether torch and lightgbm import.
  - **No outcome of any candidate was computed:** no return, variance, implied variance, beta, correlation, R, stop-out, QLIKE or positioning level.
  - Pilot notes (disclosed): registry, ledger and PIPELINE copies from origin were written to the session scratchpad (copies of git-tracked files). The NQ |z| counts use a plain trailing sd (60 days; 22 days of 1h bars) on raw yfinance bars, not BTCEQ's QA (TFSESSX flags remove 1,294 of 13,737 1h bars); the premises restate them on QA'd bars. The European calendar's 2018-20 rows are counted but bn1h starts 2021-01-01, so the realised-variance design has 33 IS days, not 53.
- **Seen before writing (disclosed):** every verdict and number in the reports above, in particular:
  - HOLOPT: BTC D+1 implied variance on 61 NYSE holidays lev -0.160, by period +0.04 / -0.12 / -0.13 / -0.28, HO inconclusive on 3; MEC-HOLVRP-BTC g -0.42, the gap narrowing each era; ETH's holiday discount about a third (arm); the weekday x month null found 13 % liberal and replaced;
  - HOLMM: MEC-USHOL-VOLU supports IS (d -0.254; eras -0.28 / -0.30 / -0.20), alt basket weak (about 0 in E3); the trade-count arm void (bn1h `n` counts sub-bars);
  - BTCEQ: b_cash 0.538 vs b_glob 0.540 IS, HO 0.486 vs 0.605 (contradicts); Y1 +0.055 -> Y2 -0.046 -> HO -0.119; cash-hour equity-linked variance 4.2x IS / 1.4x HO; the 09:00 ET bar lowest; stress days (BTC's) no cash excess; the bare day-cluster rule 7-8 % liberal; **yearly BTC_F / ES_F daily correlations 2018-2026 0.070, -0.166, 0.330, 0.229, 0.554, 0.170, 0.330, 0.425, 0.529** (MEC-BTCEQ-CORR-L's premise);
  - CLUSRISK: same-cluster co-stop ratios 1.27 / 1.39 (HO 1.67) on universe L, below 1.63 / 1.70; the placebo null 9-24 % liberal; ES5 of R-unit marks dominated by one winner's giveback; **the by4h arm not run**;
  - TSTOPX: l - w +0.25 / +0.32 / +0.14 / HO +0.40; conditional 72 h stop -0.11 / -0.03 / -0.08 / -0.24 R per trade; recycling less R per day; the R < -0.5 and 120 h arms 'cost least' (printed, descriptive); book trades and R per day with the signal exit 126 / +0.052, 123 / +0.074, 164 / +0.027, HO 31 / +0.136; **the by4h arm not run**;
  - EDGE20: stream mean net R per trade with the signal exit +0.201 / +0.851 / +0.119 / HO +0.887 on 560 / 469 / 790 / 131 trades; a ~50-day backstop D about 0 on bn (post hoc);
  - TSTOP: by winners 2,402 IS / 669 HO; by winners' hold q50 / q75 / q90 648 / 1,040 / 1,364 h IS, 748 / 1,197 / 1,553 h HO;
  - LOOPW: the event-log wake source cuts false episodes 7 -> 3; the 12-31 .. 01-01 hibernation logged no Power-Troubleshooter event (only a Kernel-General clock jump); AUD-LOOPH-EV-F registered (1ff4435);
  - CLUSX: MEC-CLUS-UNMAP D +0.232 / +0.176 among unlabelled Bybit-only coins; COSTOPX: the fixed-set stress co-stop ratio 0.80-0.90 in every era;
  - SIGHAR: HAR much worse than the corrected house on short fits / young coins (+0.83 / +0.20 QLIKE).
  Where a candidate's target or its neighbour was seen, it says so and either moves to data nobody read or is priced as what it is (section 5, SEEN).
- Files: this report and `research/ideation/2027-01-02a_top20.csv` (IDEATION-21's columns; `judged_power` is the realistic power from the pilot counts; `before_2030_utc` states the launch window).

## 0. Summary

- **Raw ideas screened: 70.** 18 are specified candidates (section 6). 12 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 18) | 18 |
| D | exact check: a premise, replay, count or census (section 7) | 12 |
| VAR | folded into a kept candidate as an arm | 12 |
| DUP | registered id, finished or running programme, forward read | 11 |
| LOW | no decision would use the answer | 3 |
| COST | cost break-even unreachable or unmeasurable at our fees | 2 |
| POW | underpowered on the data on disk | 4 |
| DATA | needs a download first (section 9) | 3 |
| EXH | on the exhausted list | 1 |
| SEEN | its target or its data were already seen | 4 |

- **Nine programmes plus a check bundle**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-21).

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | start |
|---|---|---|---|---|---|---|---|---|
| 1 | **WKIEV**: do BTC options discount the weekend day, is that discount growing as the holiday one did, and is a holiday priced like a weekend day? (the w1 day file already on disk) | MEC-IEV-WKTREND | 0.260 | 3 (+1 D) | 0.78 | 0.55 | **0.65** | 01-02 after 01:30 |
| 2 | **BYBOOK**: joint stop-outs of same-cluster trades and the quality of slot-refused trades on the Bybit-only spec A stream (CLUSRISK's and TSTOPX's unrun arm) | MEC-CLUS-JOINTSTOP-BY | 0.260 | 3 (+1 D) | 0.78 | 0.25 | **0.55** | after D-BYSTREAM-P |
| 3 | **BTCNQ2**: is BTC's tie to Nasdaq a shock tie (beta on NQ big-move days, 2018-26), and does an NQ-variance tag beat a fixed cash-hours tag? | MEC-BTCNQ-TAILBETA | 0.260 | 2 (+1 D) | 0.46 | 0.20 | **0.51** | 01-02 after 01:30 |
| 4 | **EUHOL**: European bank holidays with NYSE open (33 IS days on bn1h; 39 ok w1 rows) | MEC-EUHOL-CRY | 0.260 | 2 (+1 D) | 0.46 | 0.15 | **0.35** | 01-02 after 01:30 |
| 5 | **TSTOPBY**: R at 72 h, the deeper conditional stop and the 50-day backstop on the unseen Bybit-only stream | MEC-TSTOP-R72SIGN-BY | 0.260 | 3 (shares D-BYSTREAM-P) | 0.32 | 0.16 | **0.31** | after D-BYSTREAM-P |
| 6 | **OIEXH**: the card's 'OI exhausting' point on open spec A trades (a crowd-vs-rule lead), as a 72 h measurement and as an exit | MEC-OIEXH-R72 | 0.233 | 2 (+1 D) | 0.26 | 0.12 | **0.24** | any free slot (FCROWD finished) |
| 7 | **TFFNQ**: does asset managers' share of CME BTC track BTC's tie to Nasdaq (positioning and coupling, 2018-26)? | MEC-TFF-AMTIE | 0.233 | 1 | 0.23 | 0.04 | **0.20** | after TFFBTC |
| 8 | **TFMRV**: a small panel transformer against the panel HAR for young Bybit-only coins' daily variance (model families with assumption checks) | OSA-TFM-YOUNG | 0.067 | 1 (+1 D) | 0.07 | 0.02 | **0.09** | any free light slot |
| 9 | **LOOPAW**: the loop-health detector with ages on an awake clock, as a forward audit | AUD-LOOPH-AWAKE-F | 0.030 | 1 (+1 D) | 0.03 | 0.01 | **0.04** | **D-LOOPH-AWAKE then register before 01-04 00:00** |
| - | **DCHK22**: D-SPECA-NOTIONAL, D-HOLGATE, D-ETHOPT-MONTHS, D-NULLCAL-CENSUS, D-LATER22-CENSUS | (D only) | - | 0 (+5 D) | - | - | - | any free slot |

- **What the screen found before any test:**
  1. **The w1 day file also covers every weekend.** OPTREL's days_BTC holds ok Saturday rows 47 / 105 / 78 / 104 (2020 / 2021-22 / 2023-24H1 / 2024H2-26H1), HO 24, and Sundays 39 / 97 / 76 / 104, HO 24 (ETH: 84 Saturdays in 2024H2-26H1, HO 24). HOLOPT found the holiday discount growing each era (+0.04 -> -0.28). Whether the weekend discount grew in step, and how a holiday compares with a Saturday, are new measurements that open no option file and cost no build. H-W7 used 7-day options over the TradFi weekend window; the D+1 Saturday day was never tabulated.
  2. **Both spec A risk programmes of 01-01 left the Bybit-only arm unrun** (CLUSRISK: 'the by4h arm was not run'; TSTOPX: 'by4h arm not run'), and CLUSRISK's bearing names it as the next candidate. by4h holds **708 symbols, 2024-12-01 .. 2026-12-19 (702 with bars in 2024H2-26H1, 521 in HO)**, and CLUSX's frozen by1h partitions exist. Outcomes there are unseen for joint stops, R at 72 h, the deeper conditional stop and refused-vs-admitted trades.
  3. **Nasdaq big-move days are countable on the same CME clock as BTC_F since 2018**: NQ_F days with |z| > 2 against a 60-day trailing sd are **57 / 35 / 16 / 43 (2018-20 / 2021-22 / 2023-24H1 / 2024H2-26H1), HO 11**, each with a BTC_F row (BTC_F 2017-12-18 .. 2026-12-22). 1h bars with |z| > 2: IS 320 cash / 129 Globex, HO 57 / 45. BTCEQ's bearing asks what drives the tie and whether a stress tag should follow NQ's variance; conditioning on NQ's moves (not BTC's, as CRYEQ did) was never tabulated.
  4. **European bank holidays on which NYSE trades are a second calendar nobody tested**: 54 such weekdays 2018 .. 2026-12-21 (Easter Monday 9, Ascension 9, UK summer 9, UK early May 8, Whit Monday 7, 1 May 7, 26 December 5; three more fell on NYSE closures), **33 of them in bn1h's IS span (10 / 10 / 13), HO 1**, each with 24 non-null BTC hours; OPTREL's file has ok w1 on 6 / 10 / 10 / 13, HO 1. The registry has no European, UK or Easter calendar id.
  5. **The desk's challenge card raises 'exhausting' (price with the position, 24 h OI falling) on open trend trades** (ENA long, 01-01). H-CH3D-1 / 2 test the card's whole verdict forward only (flow inputs since 2026-11), but the OI point alone can be replayed: bn1h `oi` is valid on 58 % of E1 rows and > 99 % from 2023 (symbols with >= 180 days of OI 33 / 49 / 160 / 144 by era).
  6. **Spec A's refused trades on bn are already priced by printed numbers.** EDGE20's stream mean and TSTOPX's book trades and R per day imply about +0.30 R per admitted and +0.17 R per refused trade in 2021-22 (arithmetic on printed figures), so that question is SEEN on bn and moves to the by4h stream (MEC-REFUSED-BY).
- **Recommended first three after 01-02 01:30 UTC** (section 8): **LOOPAW** part 1 (D-LOOPH-AWAKE, minutes; register AUD-LOOPH-AWAKE-F before 01-04 00:00), **WKIEV** (day files only, one light slot, under 1 h), **BTCNQ2** (cotx daily and ext 1h, under 1 h). D-BYSTREAM-P (the by4h stream from frozen code) next, then BYBOOK and TSTOPBY on that stream.
- **Expected yield, honestly.**
  - The 18 priors sum to **3.39** under v4. Weighted by the pilot's realistic power, they sum to **1.49**; apply META4's 1.4x single-id error to any one power, and recall that the last eight premises cut ideation powers repeatedly (TSTOP 0.65 -> 0.07; CLUSRISK's Bernoulli planting 0.89 -> about 0.25 at the observed ratio; BTCEQ's first fix cut IS power to 0.21 before the studentized lines) and that naive bootstrap, label-swap and HAC rules falsely passed 7-26 % on real-noise worlds (TSTOP, EDGE20, CLUSRISK, TSTOPX, HOLOPT, BTCEQ).
  - Read it as **1-3 strict supports** among the high-power measurement ids (MEC-IEV-WKND near-certain, MEC-IEV-HOLWK, MEC-TSTOP-R72SIGN-BY), inconclusive as the modal outcome for MEC-IEV-WKTREND, MEC-BTCNQ-TAILBETA, MEC-CLUS-JOINTSTOP-BY, MEC-EUHOL-CRY and MEC-OIEXH-R72, and edge ideas priced at 0.03.
  - Kinds: mechanical 12 (one later read), own structural 2, overlay 3, post hoc 1 (forward audit). **A strict survival on a measurement kind is not an edge**: each licenses an option-cost line, a stress-cap trigger, a same-bet clause's justification on the broad universe, a slot-count argument for a larger book, a calendar line, a card point or a time-stop form.

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across, audit 0.30, own structural 0.20 | **No replication is claimed.** The strict-survivor parents available (MEC-IEV-USHOL, MEC-HOLVRP-BTC, MEC-USHOL-VOLU, MEC-CLUS-UNMAP) change target or venue in every child: Saturdays instead of holidays (WKIEV), European instead of US holidays (EUHOL), joint stop-outs instead of residual correlation (BYBOOK). Each child is mechanical (0.26) or own structural (0.20). **Counter-readings disclosed:**<br>- MEC-IEV-HOLWK reads HOLOPT's printed holiday lev (-0.160) against the unseen Saturday lev; priced mechanical with L 0.5 because half is seen.<br>- MEC-TSTOP-R72SIGN-BY repeats MEC-TSTOP-R72SIGN's statistic on a new venue. R72SIGN was inconclusive (E3 below the 0.20 floor), so no replication cap applies; mechanical 0.26 with L 0.5 because every bn era was beyond its null.<br>- OVL-TSTOPDEEP-BY and OVL-BACKSTOP50-BY use conditions whose bn values were printed (TSTOPX arms; EDGE20's post hoc backstop) on a stream nobody read; priced as overlays (0.03), which is also the post hoc cap.<br>- AUD-LOOPH-AWAKE-F is a detector change chosen after the false episodes were seen (LOOPH bearing 5): an audit reading would give 0.30; priced post hoc (0.03).<br>- No trait is kept: per-coin joint stops and per-coin holiday quiet have too few events per coin (POW). |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | OVL-TSTOPDEEP-BY, OVL-BACKSTOP50-BY, OVL-OIEXH-EXIT-WS16 (overlays, 0.03); AUD-LOOPH-AWAKE-F (post hoc, 0.03). Screened out by cost: a Saturday D+1 short straddle and a European-holiday one (the half-spread model failed D-TCAL-2; D-TCAL-3 ~01-25). No 'X beyond Y' id is kept (MACROPC and TFFBTC carry this round's share) |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even in R, slots, calm-rule days, cap triggers or monitor units |
| IP-1 uses the premise pilot's power | Every judged power is a placeholder from section 2's counts; the premise restates it with a real-noise simulation. Holdouts with 1-11 events (EUHOL HO 1, TAILBETA HO 11 days) get an IP-1 later read if the premise's HO power is below 0.5 (section 10) |
| PS-1(d): null simulation of the registered metric with the real design | **This round's rule: no naive rule is proposed for a verdict.** Recent premises found the ideation's naive rules falsely passing 7-26 % (TSTOP's entry-day bootstrap 26 %; EDGE20's label swap 10-20 %; CLUSRISK's placebo 9-24 %; TSTOPX's slot randomisation 7-14 % and the two-proportion z 12.5 %; HOLOPT's weekday x month null 13 %; BTCEQ's day-cluster rule 7-8 %). Per programme:<br>- **WKIEV**: pseudo-Saturday sets are impossible (a Saturday is a Saturday), so the level claim uses a week-block bootstrap of the paired Saturday - matched differences, with size checked on worlds where ordinary Tuesdays are relabelled 'Saturday'; the trend claim uses era labels permuted in 13-week blocks, with size checked on a planted-zero-trend panel built from the real w1 series;<br>- **BYBOOK**: CLUSRISK's widest-of-three-structures placebo (renamed coins, budget-matched random pairs, same-size random partitions) on the by stream, and for refused vs admitted a book-replay null in which admission order is randomised within each day (real trades, real heavy tails);<br>- **BTCNQ2**: BTC's own z series shifted by whole weeks against the real NQ z's (keeps fat tails and volatility clustering), plus a common-vol zero-correlation world (the Forbes-Rigobon trap: the beta difference must be 0 there); studentized lines from the most conservative family, as BTCEQ's amendment;<br>- **EUHOL**: HOLOPT's replacement design null (the one registered after the weekday x month null failed), on real bn1h RV24 and real w1;<br>- **TSTOPBY**: TSTOPX's design nulls (30 / 90-day block rank worlds on the real entry days; EDGE20's design-null t for the overlays);<br>- **OIEXH**: labels permuted within trade in 30-day blocks, on the real open-state panel (keeps R72's overlap and the class persistence), size checked before registration;<br>- **TFFNQ**: phase-randomised surrogates of both weekly series (keeps autocorrelation; guards the trend-on-trend spurious regression), HAC size checked on them;<br>- **TFMRV**: a Diebold-Mariano-type statistic on day-clustered QLIKE differences, calibrated on a permuted-feature panel (no signal by construction), with seed variance (5 seeds) reported;<br>- **LOOPAW**: the D-LOOPH-REPLAY history calibrates the awake-clock change (seen; it does not test) |
| PS-1 premise step (RB-1 reproduction) | WKIEV reproduces HOLOPT's pooled lev -0.160 and one OPTREL day; BYBOOK / TSTOPBY reproduce TSTOP's by winners 2,402 / 669 and CLUSX's frozen by1h partition for one month; BTCNQ2 reproduces BTCEQ's IS b_cash 0.538 and CORR-L's 2024 correlation 0.330; EUHOL reproduces USHOL's E3 lr; OIEXH reproduces challenge.oi_class on three stored desk cards and EDGE20's 560 / 469 / 790 / 131 trades; TFFNQ reproduces D-TFF-BTC's row counts (after TFFBTC's premise); TFMRV reproduces SIGHAR's per-coin HAR QLIKE on one origin; LOOPAW reproduces D-LOOPH-WAKE's 3 residual false episodes |
| PS-1 proxy rule (b) | Named proxies: weekdays without a QQQ row for 'NYSE holiday'; hand rules from the Easter date for the European calendar (D-EUHOL-P cross-checks the ECB TARGET2 closing days and UK bank-holiday rules, including substitute days); BTC_F daily for BTC on the CME clock; OPTREL's OPTW2 / SVIX fits after 2026-11-13 (D-OPTFIT-SRC); Binance bn1h `oi` for the card's Bybit OI |
| TW-1 | Nothing is tuned on outcomes: |z| > 2 and <= 1 for NQ big / ordinary days (round numbers, fixed now), the card's own OI_MIN 0.01 and MOVE_MIN_SIG 0.5, R < -0.5 at 72 h (IDEATION-21's pre-stated arm), 1,200 h (50 days; EDGE20's and TSTOPX's stated backstop), CLUSX's frozen partitions, 24 h for 'stopped together', 13-week changes for TFF (one quarter), age < 365 days for young coins (SIGHAR's split), a 2-layer d 16 transformer (H-MODX-S3's size) |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | No return claim among the measurement ids: `tier3a_eligible: false`. The overlays could be tier3a only after a clean holdout pass net of every cost |
| Exhausted list | EXH: option monetisation around CPI / FOMC (the weekend and holiday straddles are COST, not EXH) |
| Principle 1 | Nothing here reads LLM decisions. OIEXH tests a deterministic card point on spec A's mechanical stream, not the desk's choices |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| BTC implied variance per day | data/research/optrel/days_BTC.parquet (724e9f248ba41f96): `w1` at 08:00 UTC, D+1 expiry | ok 2020-01-02 .. 2026-12-17; **Saturdays 47 / 105 / 78 / 104, HO 24; Sundays 39 / 97 / 76 / 104, HO 24; Fridays 46 / 105 / 78 / 104, HO 24; European holidays 6 / 10 / 10 / 13, HO 1** (only `day`, `ok` read) | WKIEV, MEC-IEV-EUHOL |
| ETH implied variance per day | data/research/ethopt/days_ETH.parquet (c7e714b351dbdc65) | ok 2024-11-21 .. 2026-12-17; Saturdays E3 84, HO 24; European holidays E3 12, HO 1 | WKIEV ETH arm (one regime) |
| NYSE days | cotx/raw QQQ (1283d21a4a8a2cf8), last row 2026-12-21 | as IDEATION-21 (61 IS holidays with ok w1) | matched rules, EUHOL's 'NYSE open' filter |
| European holidays with NYSE open | hand rules from the Easter date (dateutil) | **2018 .. 2026-12-21: 54 (2018-20 20, E1 10, E2 10, E3 13, HO 1); Easter Monday 9, Ascension 9, UK summer 9, UK early May 8, Whit Monday 7, 1 May 7, 26 December 5**; on NYSE closures: 26 December 1, Whit Monday 2; bn1h BTC with 24 non-null hours on all 34 days since 2021 | MEC-EUHOL-CRY |
| Binance 1h perps | casclong/bn1h (180 files; BTC 2021-01-01 .. 2026-12-28) | `oi` valid on 325,544 of 557,436 E1 rows (58 %), 604,553 / 605,800 E2, 1,982,225 / 1,992,673 E3, 716,915 / 717,114 HO; symbols with >= 180 days of OI 33 / 49 / 160 / 144 | OIEXH (E1 an arm), EUHOL |
| spec A bn stream | EDGE20's frozen stream and book (7b0d5a1) | closed trades 560 / 469 / 790 / 131 (printed) | OIEXH |
| Bybit 4h / 1h (Bybit-only coins) | casclong/by4h (708 files), by1h (775 files) | **by4h 2024-12-01 .. 2026-12-19; 702 symbols with bars in 2024H2-26H1, 521 in HO**; TSTOP's by winners 2,402 / 669 (printed) | BYBOOK, TSTOPBY, TFMRV |
| frozen clusters | data/research/clusx/clusters_{bn1h, by1h}.json | present (CLUSX; kept by the 12-31 cleanup) | BYBOOK |
| NQ / BTC_F daily | cotx/raw NQ_F (0b118f5d8cc46be4), BTC_F (e0276e143b7920ed, 2017-12-18 .. 2026-12-22), ES_F | **NQ days 756 / 503 / 375 / 503, HO 122; |z| > 2: 57 / 35 / 16 / 43, HO 11; |z| <= 1: 538 / 343 / 259 / 354, HO 86** (NQ only) | MEC-BTCNQ-TAILBETA |
| NQ / ES intraday | data/raw/ext/NQ_F_1h (0d36740d8a479e1b), ES_F_1h | IS hours 2,844 cash / 6,661 Globex, HO 727 / 1,698; |z| > 2 IS 320 / 129, HO 57 / 45; |z| > 3 IS 112 / 52, HO 22 / 14 (raw bars, before QA) | OSA-NQVAR-TAG, TAILBETA 1h arm |
| VIX daily | data/raw/ext/IDX_VIX_1d | 1990-01-02 .. 2026-12-22 | TAILBETA arm (state) |
| CFTC TFF futures-only | data/raw/cftc/gpe5-46if | Bitcoin (CME) 455 weekly rows; Nasdaq-100 mini 817, Nasdaq mini 255 | MEC-TFF-AMTIE (after TFFBTC) |
| MM symbol set | config/mm_weekend_auto.yaml (read-only) | 30 symbols, all in by1h, 23 in bn1h | D-HOLGATE |
| option histories | data/research/options (83 BTC files), options_eth (26 files, eth_2024-11 .. eth_2026-12) | names only; no file opened | D-ETHOPT-MONTHS |
| ML stack | .venv | torch and lightgbm import | TFMRV (RAM checked by D-TFM-P) |
| deleted 12-31 (regenerable) | costaud/c3, micro/f3, dcx / hffx / dcxt runs, obgen/gen, shmm, xsx, xseq (except raw), kalman_fv, ws12, intx, rough_vol | - | **no candidate here reads a deleted folder; no regeneration cost** |
| desk snapshots, loop logs, System event log | research/desk/<date>/<hhmm>/, live_nn logs, the 130-day circular event log | D-LOOPH-REPLAY 848 slots; D-LOOPH-WAKE 3 residual false episodes | LOOPAW |
| spot BTC ETF flows, ETH option history before 2024-11, stablecoin supply series | none | - | DATA (section 9) |

## 3. Method

- **Generation.** Six directions, each walked against the data on disk, the done list, the programmes running at the screen (TFFBTC, FCROWD; both registered, FCROWD finished by commit) and MACROPC (queued, running by commit), and the exhausted list:
  1. follow-ups the reports name: BTC-NQ beta drifting overnight and an NQ-variance session tag (BTCEQ); joint stops on the Bybit-only universe (CLUSRISK); a deeper or later conditional time stop as its own registration (TSTOPX); holiday MM eligibility (HOLMM); options' growing holiday discount and ETH option gaps (HOLOPT, ETHOPT); hibernation-aware loop health (LOOPW);
  2. the user's standing priorities: trend (time-stop form, slots under a larger book) and options (the calendar in BTC implied variance); edge-first, capital-agnostic research (refused trades on the broad universe; spec A's notional capacity); COT positioning (asset managers in CME BTC); reflexivity (positioning driving coupling; OI exhaustion); many model families with assumption checks and a small transformer as a challenger;
  3. desk numbers a pending decision would change (the stress-cluster cap's trigger, the cluster clause on the broad universe, the MM calm rule's calendar, the card's OI point, the time-stop form);
  4. crowd-vs-rule leads from the desk (the card's 'exhausting' point on ENA long, 01-01);
  5. data on disk that earlier rounds missed (weekend w1 rows; the European calendar over bn1h and w1);
  6. honest edge ideas priced at analyst / 3.
- **Screens, in order:** a decision uses the answer; novelty (registry, pending, ledger, rounds 1-21, the running programmes); the exhausted list; data actually on disk (pilot); power from pilot counts; seen data (every candidate checked against printed numbers, including numbers derivable by arithmetic from printed ones, section 5); cost break-even; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-21.
- **Realistic power** from the pilot's counts and real noise already measured: implied-variance levs with HOLOPT's per-day dispersion (pooled SE about 0.03-0.04 on 61 days); betas with BTCEQ's studentized widths and heavy-tailed residuals (x 1.5 on Gaussian SEs); joint-stop ratios with CLUSRISK's realised power (0.2-0.3 at ratios 1.3-1.4 on universe L), scaled up for the by universe's pair count but down for day clustering; shares with TSTOPX's rank-world widths; effects shrunk by a third (META3); joint power = product over segments.
- **Statistics (house rules):** log returns, vol-standardised; log ratios against design nulls; betas with studentized shift-null lines; shares against rank-world thresholds; paired overlay differences with EDGE20's design-null t; weekly regressions in changes with HAC sized on surrogates; QLIKE with calibrated DM; Holm within a programme; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading.
- **Segments.** IS / HO split at 2026-07-01. WKIEV: 2020, 2021-22, 2023-24H1, 2024H2-26H1; BYBOOK and TSTOPBY: 2024-12 .. 2026-06 (one regime) and HO; BTCNQ2: 2018-20, 2021-22, 2023-24H1, 2024H2-26H1 daily (1h: 2024-08 .. 2026-06); EUHOL: 2021-22, 2023-24H1, 2024H2-26H1; OIEXH: 2023-24H1 and 2024H2-26H1 (2021-22 an arm at 58 % OI coverage); TFFNQ: 2018-20, 2021-22, 2023-24H1, 2024H2-26H1; TFMRV: 2024-12 .. 2026-06 origins, HO; LOOPAW: 2027-01-04 .. 03-31.

## 4. What is on disk, what is closed, what is left

| direction | on disk | closed (DUP / done / running / exhausted) | left, and its form here |
|---|---|---|---|
| **calendar in BTC options** | optrel w1 2020-26 (weekends included), ethopt w1 2024-26 | NYSE holidays (HOLOPT, -L reads), CPI / NFP / FOMC bumps (OPTREL, ETHOPT, O6F), 7-day weekend VRP (H-W7), Saturday gold options (H-GX-11), event straddles (EXH) | **MEC-IEV-WKTREND**, **MEC-IEV-WKND**, **MEC-IEV-HOLWK**, **MEC-IEV-EUHOL** |
| **same-bet clause, broad universe** | by4h stream (frozen walk), clusx by1h partitions | co-stops on universe L (CLUSRISK, inconclusive), stress co-stop ratio (COSTOPX), residual correlation (CLUSTR, CLUSX) | **MEC-CLUS-JOINTSTOP-BY**, **MEC-CLUS-JOINTSTOP-BY-L** |
| **slots under a larger book** | by4h stream | slot choice by signal (H-TRENDX-5), recycling (OVL-TSTOPSLOT-WS16), refused vs admitted on bn (SEEN by arithmetic) | **MEC-REFUSED-BY**; D-SPECA-NOTIONAL |
| **trend exits** | by4h stream | 72 h vs signal (EDGE20), conditional 72 h and recycling on bn (TSTOPX), hold truth (TSTOP) | **MEC-TSTOP-R72SIGN-BY**, **OVL-TSTOPDEEP-BY**, **OVL-BACKSTOP50-BY** |
| **crypto-equity tie** | cotx daily 2017-26, ext 1h 2024-08 .., VIX | session beta (BTCEQ), BTC stress days (CRYEQ, CRYUP, CRYSTATE), rate / dollar / gold shocks (XCOUP), correlation in 2027 (MEC-BTCEQ-CORR-L) | **MEC-BTCNQ-TAILBETA**, **OSA-NQVAR-TAG** |
| **calendars** | bn1h, w1, the European rules | NYSE holidays (USHOL, HOLMM, HOLOPT), weekends (many), Chinese New Year / Golden Week (POW) | **MEC-EUHOL-CRY**, MEC-IEV-EUHOL; D-HOLGATE |
| **crowd vs rule** | bn1h `oi`, card code, EDGE20 stream | funding at entry (H-TR-20 / 27), the card's verdict forward (H-CH3D-1 / 2), funding point as exit (FCROWD, inconclusive) | **MEC-OIEXH-R72**, **OVL-OIEXH-EXIT-WS16** |
| **COT positioning** | TFF Bitcoin 2018-26 | basis footprint and crowding semivariance (TFFBTC, registered f80f225), futures crowding (H-COTX, H-COTR) | **MEC-TFF-AMTIE** |
| **model families** | by1h panel, torch, lightgbm | sequence models vs linear on direction / density (H-MODX-S3), Kronos probes (H-NNX), panel HAR later read (OSA-PANELHAR-L), macro PCA (MACROPC, queued) | **OSA-TFM-YOUNG** |
| **desk loop hygiene** | snapshots, logs, event log | D-LOOPH-REPLAY, AUD-LOOPH-F, D-LOOPH-WAKE, AUD-LOOPH-EV-F | **AUD-LOOPH-AWAKE-F**; D-LOOPH-AWAKE |

## 5. Screening results

- **D (12):** section 7.
- **VAR (12):**
  1. ETH Saturday w1 (84 in 2024H2-26H1; one regime) (MEC-IEV-WKND);
  2. Sunday and Friday w1 (the CME-reopen day and the US-session day) (MEC-IEV-WKND);
  3. the Saturday realised / implied gap by era, the weekend twin of MEC-HOLVRP-BTC (MEC-IEV-WKTREND);
  4. VIX top vs bottom tercile as the state instead of NQ's move (MEC-BTCNQ-TAILBETA);
  5. ES instead of NQ; down days only vs up days only (MEC-BTCNQ-TAILBETA);
  6. the 1h tail beta by session, cash vs Globex (MEC-BTCNQ-TAILBETA, OSA-NQVAR-TAG);
  7. Easter Monday and 26 December alone (Europe plus Hong Kong / Australia) vs UK-only vs continental-only days (MEC-EUHOL-CRY);
  8. London hours 07:00-16:00 UTC instead of the UTC day; volume (calm or thin, as HOLMM) (MEC-EUHOL-CRY);
  9. the card's 'covering' and 'building against' classes (MEC-OIEXH-R72);
  10. labelled Bybit coins, 12 h and 48 h windows, opposite-direction pairs (MEC-CLUS-JOINTSTOP-BY);
  11. the 120 h conditional mark on the by stream (OVL-TSTOPDEEP-BY);
  12. LightGBM, ridge, per-coin HAR and the house corrected sigma as model families (OSA-TFM-YOUNG).
- **DUP (11):** weekend perp price discovery of the Sunday reopen (H-XT-5 / H-XT-6 / H-XG-10); the Saturday option day's monetisation (H-GX-11, gold) and the 7-day weekend VRP (H-W7); the conditional 72 h stop and recycling on bn (TSTOPX and its -L reads); the cluster clause's book tail (OSA-CLUSRISK-BOOK); the TFF basis footprint and CME crowding semivariance (TFFBTC, registered); the funding point as an exit (FCROWD, inconclusive); macro PCA beside HAR (MACROPC, running); small sequence models against linear ones on direction and density (H-MODX-S3); the stress co-stop ratio across crypto (COSTOPX, KILLFUT); BTC's session beta to NQ (MEC-BTCEQ-USHRS, -L); the holiday MM replay on 2027 holidays (MNT-HOLMM-L).
- **LOW (3):** BTC's beta to NQ in Asian vs European Globex hours (BTCEQ's bearing: hedge ratios need no session tag); a 1h NQ -> BTC lead in Globex hours (no rule at our costs trades a one-hour lead; H-TVTP / H-OFX lead-lag families); the funding level on holidays (funding follows the premium; no decision).
- **COST (2):** a short BTC D+1 straddle on Saturday mornings (the half-spread model failed D-TCAL-2; waits for D-TCAL-3 ~01-25, and only if WKIEV finds the weekend under-discounted against realised); the same on European holidays.
- **POW (4):** Chinese Golden Week (7 multi-day events); Japanese holidays (about 16 a year, but Asia-hours effects on crypto are likely tiny and confounded with weekends); joint stops across crypto and stock perps (a handful of stock-perp spec A trades); a 2027 European-holiday later read (6 days: Easter Monday 03-29, UK early May 05-03, Ascension 05-06, Whit Monday 05-17, UK summer 08-30, UK substitute 12-28).
- **DATA (3):** spot BTC ETF daily flows as the driver of the overnight beta drift (no flow series on disk); Deribit ETH option history before 2024-11 (the ETH weekend discount across regimes); stablecoin supply (a reflexivity series).
- **EXH (1):** BTC / ETH event straddles (option monetisation around CPI / FOMC).
- **SEEN (4):**
  - **Refused vs admitted spec A trades on bn.** EDGE20 printed the stream's mean net R per trade and trade counts (E1 +0.201 on 560), TSTOPX printed the book's trades and R per day (E1 126, +0.052 R per day); the era length turns these into about +0.30 R per admitted and +0.17 R per refused trade in E1. The answer is derivable, so the bn version is not proposed; moved to the by stream (MEC-REFUSED-BY), whose R was never printed.
  - **The deeper (R < -0.5) and 120 h conditional stops on bn** (TSTOPX's arms printed 'cost least'); moved to the by stream (OVL-TSTOPDEEP-BY) and priced as an overlay.
  - **The 50-day backstop on bn** (EDGE20 post hoc D about 0; TSTOPX's book arm +0.017 / +0.022 / -0.003 / +0.015 R per day); moved to the by stream (OVL-BACKSTOP50-BY), where TSTOP's printed by hold quantiles (q75 1,040 h, q90 1,364 h) say 1,200 h cuts some winners, so the answer is not the bn one.
  - **Holiday calm vs thin on the 30 MM symbols**: 23 of the 30 are bn1h coins, and HOLMM printed its bn1h alt basket's d (about 0 in E3), so most of the answer is already read at the basket level; routed to D-HOLGATE (how often the vol gate would admit holidays at all).
- **Checked against printed numbers (the ideation-missed-seen-numbers lesson):** MEC-IEV-WKND / WKTREND: the Saturday w1 was never tabulated (OPTREL / ETHOPT / HOLOPT read event, holiday and matched weekdays only; H-W7 used 7-day options over Fri 17:00 -> Sun 18:00 ET); MEC-IEV-HOLWK reuses HOLOPT's printed holiday lev (L 0.5); MEC-BTCNQ-TAILBETA: CRYEQ conditioned on BTC's stress days and printed QQQ's asymmetry, BTCEQ printed session betas and yearly correlations, XCOUP printed rate / dollar / gold shock days; no table conditions BTC's beta on NQ's own big moves; OSA-NQVAR-TAG: BTCEQ printed the cash / Globex variance ratio (4.2x -> 1.4x) that motivates it, not a tag comparison; MEC-EUHOL-CRY: no European calendar in any table (USHOL's matched rule excludes NYSE holidays only, so European holidays sit among its matched days: disclosed in D-EUHOL-P); MEC-CLUS-JOINTSTOP-BY, MEC-REFUSED-BY, MEC-TSTOP-R72SIGN-BY: the by stream's R, stop-outs and refusals were never printed (TSTOP printed by winners' holds and MFE timing only); MEC-OIEXH-R72: no table splits spec A's open states by the OI class; MEC-TFF-AMTIE: no table relates positioning to coupling.

## 6. Full specifications, top 18 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime | start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MEC-IEV-WKTREND | WKIEV | mechanical | 0.260 | 1.5 | 0.95 | 1 | 0.391 | 0.45 | yes (4 IS periods) | 01-02 after 01:30 |
| 2 | MEC-BTCNQ-TAILBETA | BTCNQ2 | mechanical | 0.260 | 1.5 | 0.9 | 1 | 0.371 | 0.45 | yes (4 IS periods, daily) | 01-02 after 01:30 |
| 3 | MEC-CLUS-JOINTSTOP-BY | BYBOOK | mechanical | 0.260 | 1.5 | 0.8 | 1 | 0.332 | 0.45 | no (2024-12 .. 2026-06, one regime) | after D-BYSTREAM-P |
| 4 | MEC-REFUSED-BY | BYBOOK | mechanical | 0.260 | 1.5 | 0.8 | 1 | 0.332 | 0.25 | no (one regime) | after D-BYSTREAM-P |
| 5 | OSA-NQVAR-TAG | BTCNQ2 | own structural vs alternative | 0.200 | 1.5 | 0.85 | 1 | 0.275 | 0.40 | no (2024-08 .. 2026-06) | 01-02 after 01:30 |
| 6 | MEC-IEV-WKND | WKIEV | mechanical | 0.260 | 1 | 0.95 | 0.5 | 0.257 | 0.95 | yes (4 IS periods) | 01-02 after 01:30 |
| 7 | MEC-IEV-HOLWK | WKIEV | mechanical | 0.260 | 1 | 0.95 | 0.5 | 0.257 | 0.70 | yes (4 IS periods) | 01-02 after 01:30 |
| 8 | MEC-EUHOL-CRY | EUHOL | mechanical | 0.260 | 1 | 0.9 | 1 | 0.254 | 0.40 | yes (3 IS eras) | 01-02 after 01:30 |
| 9 | MEC-TSTOP-R72SIGN-BY | TSTOPBY | mechanical | 0.260 | 1 | 0.85 | 0.5 | 0.231 | 0.55 | no (one regime) | after D-BYSTREAM-P |
| 10 | MEC-OIEXH-R72 | OIEXH | mechanical | 0.233 | 1 | 0.8 | 1 | 0.207 | 0.50 | yes (2 IS eras; E1 an arm) | any free slot |
| 11 | MEC-IEV-EUHOL | EUHOL | mechanical | 0.200 | 1 | 0.95 | 0.5 | 0.200 | 0.25 | yes (4 IS periods) | 01-02 after 01:30 |
| 12 | MEC-TFF-AMTIE | TFFNQ | mechanical | 0.233 | 1 | 0.75 | 1 | 0.195 | 0.15 | yes (4 IS periods) | after TFFBTC |
| 13 | MEC-CLUS-JOINTSTOP-BY-L | BYBOOK | mechanical (later read) | 0.260 | 1 | 0.4 | 0.5 | 0.114 | 0.25 | yes (2027) | register with BYBOOK; read on or after 2027-09-14 |
| 14 | OVL-TSTOPDEEP-BY | TSTOPBY | overlay | 0.030 | 3 | 0.8 | 1 | 0.092 | 0.25 | no (one regime) | after D-BYSTREAM-P |
| 15 | OSA-TFM-YOUNG | TFMRV | own structural vs alternative | 0.067 | 1.5 | 0.7 | 1 | 0.090 | 0.25 | no (2024-12 .. 2026-06 origins) | any free light slot, outside 21:00-01:30 |
| 16 | OVL-OIEXH-EXIT-WS16 | OIEXH | overlay | 0.030 | 2 | 0.8 | 1 | 0.068 | 0.10 (FCROWD's calibrated lines) | yes (2 IS eras) | any free slot |
| 17 | OVL-BACKSTOP50-BY | TSTOPBY | overlay | 0.030 | 2 | 0.8 | 1 | 0.068 | 0.30 | no (one regime) | after D-BYSTREAM-P |
| 18 | AUD-LOOPH-AWAKE-F | LOOPAW | post hoc re-test (forward audit) | 0.030 | 1.5 | 0.7 | 0.5 | 0.042 | 0.40 | no (2027-01 .. 03) | **register before 2027-01-04 00:00 UTC**; read 2027-04-07 |

Analyst priors are in the CSV (`analyst_prior`). Families are registry labels mapped by research/ledger/trials.yaml (each premise checks with `ledger.family_of`): WKIEV and EUHOL's option id take HOLOPT's / OPTREL's label (O6FOMC -> OPTIONS); EUHOL's primary takes USHOL's (TRAIT -> FORECAST); BYBOOK takes CLUSRISK's for the joint stops and TSTOP's (DESKAUD -> FORECAST) for MEC-REFUSED-BY; TSTOPBY takes TSTOPX's (DESKAUD -> FORECAST for the measurement, TRISK -> TREND_OVERLAY for the overlays); BTCNQ2 takes BTCEQ's (DESKAUD -> FORECAST); OIEXH takes the challenge card's / FCROWD's label the premise finds; TFFNQ takes TFFBTC's; TFMRV takes SIGHAR's; LOOPAW takes LOOPH's (DESKAUD). Do not write FORECAST as a registry label. D-ids are descriptive (DESKAUD, no trial count). **Cross-regime** means two or more IS eras, or a 2027 read of a quantity first measured in 2026 or earlier.

---

### 1. MEC-IEV-WKTREND (WKIEV primary): is BTC options' weekend discount growing, as the holiday one did?

- **Claim.** lev_sat(d) = ln w1(Saturday d) - mean ln w1(matched), w1 = OPTREL's D+1 ATM total implied variance at 08:00 UTC (Saturday's w1 spans Sat 08:00 -> Sun 08:00, all weekend), matched = the Tuesday, Wednesday and Thursday rows of the same and the adjacent weeks with no NYSE holiday and no CPI / NFP / FOMC within 3 days. With t = years since 2020-01-01, **H1: the slope of lev_sat on t is negative below the design null's q05 (era labels permuted in 13-week blocks), and lev_sat(2024H2-26H1) - lev_sat(2021-22) < 0**; HO reported (24 Saturdays). Contradicts iff the slope is above the null's q95 (the weekend discount shrank). Inconclusive otherwise.
- **Why.** HOLOPT: the NYSE-holiday discount grew every era (+0.04 / -0.12 / -0.13 / -0.28) while the realised gap narrowed. If dealers learned the calendar in general, the Saturday discount grew too and the holiday result is one instance of it; if the Saturday discount was already deep and flat, only holidays were being learned. Either answer changes how the option narrative and any later calendar short-vol id are written.
- **Comparator.** optrel / holopt frozen estimators and matched rules.
- **Data.** data/research/optrel/days_BTC.parquet (built; **no option file is opened**), QQQ calendar, events.parquet. ETH arm: ethopt/days_ETH.parquet (one regime).
- **Arms.** Sunday (CME reopen inside) and Friday (US session inside) rows; the realised / implied gap on Saturdays by era (RV over Sat 08:00 -> Sun 08:00 from bn1h against w1), the weekend twin of MEC-HOLVRP-BTC; ETH; RMSE-filtered rows.
- **Seen.** HOLOPT's holiday trend; H-W7's 7-day-option weekend reading. No Saturday w1 was tabulated.
- **PS-1(d).** A planted-zero-trend panel built from the real w1 series (era means removed, residuals kept in week blocks) gives the size of the slope rule; a planted slope of -0.03 per year is recovered with the stated power.
- **Prior.** Analyst 0.50 (Deribit's daily options were thin in 2020-21 and market makers quoted weekends near weekday vol; the weekend discount plausibly deepened with the daily-expiry market, but it may have been priced early) -> 0.333, capped **0.260**.
- **Realistic power.** Per-era lev SE about 0.03 on 78-105 Saturdays (HOLOPT's dispersion); a trend of -0.1 over the span is detectable, a shrunk -0.07 is not reliably: **0.45**.
- **Cost break-even.** None for this id; the money case is a weekend short straddle (COST until D-TCAL-3).
- **Decision changed.** The option-cost and calendar lines of the narrative (desk); whether a calendar short-vol id is written for weekends, holidays or both after D-TCAL-3 (user).
- **Null teaches.** The weekend discount is stable; the holiday discount's growth is holiday-specific learning, not a general calendar trend.

### 2. MEC-BTCNQ-TAILBETA (BTCNQ2 primary): is BTC's tie to Nasdaq a shock tie?

- **Claim.** Daily on the CME clock, z_B = BTC_F daily log return / its trailing 60-day sd and z_N likewise for NQ_F. beta_tail = OLS slope of z_B on z_N over days with |z_N| > 2 (57 / 35 / 16 / 43, HO 11); beta_body = slope over days with |z_N| <= 1. **H1: pooled IS (2018-01 .. 2026-06) beta_tail - beta_body > 0 above the studentized shift-null line, with no period (2018-20, 2021-22, 2023-24H1, 2024H2-26H1) below its null q05.** Contradicts iff the pooled difference is below the null's q05 (BTC responds less to NQ's big moves than to its small ones). HO reported.
- **Why.** BTCEQ: the session beta is flat in IS and higher overnight in HO, and the cash-hour correlation is a variance effect. If the tie is a shock tie (a larger beta when Nasdaq moves a lot), the stress-cluster cap's trigger is NQ's big-move days or hours, whatever the session; if betas are the same, a fixed hedge ratio and a variance-scaled cap suffice.
- **Forbes-Rigobon.** Conditioning a correlation on large |x| inflates it even under a constant linear tie; an OLS beta conditioned on x is unbiased under linearity. The premise checks that the rule gives 0 on a common-vol, zero-correlation world and on a constant-beta world with the real heavy tails.
- **Comparator.** cryeq / btceq frozen clocks and QA; the CORR-L premise's daily series.
- **Data.** cotx/raw BTC_F (2017-12-18 ..), NQ_F, ES_F; IDX_VIX_1d; ext NQ_F_1h / bn1h BTCUSDT for the 1h arm.
- **Arms.** ES for NQ; down days vs up days (CRYEQ's asymmetry seen from the other side); VIX top vs bottom tercile as the state; the 1h tail beta by session (2024-08 ..; IS |z| > 2 hours 320 cash / 129 Globex).
- **Seen.** Yearly BTC_F / ES_F correlations (BTCEQ's CORR-L premise), BTCEQ's session betas, CRYEQ's BTC-stress asymmetry. Not printed: any beta conditioned on NQ's own move size.
- **PS-1(d).** Shift worlds (BTC z shifted by whole weeks against the real NQ z) and the heteroskedastic family give studentized lines, as BTCEQ's amendment.
- **Prior.** Analyst 0.45 (shock coupling is the usual risk-asset reading, and CRYEQ found QQQ falling with BTC stress; but BTCEQ found no cash-hour or BTC-stress excess) -> 0.30, capped **0.260**.
- **Realistic power.** About 151 IS tail days with |z_N| about 2.5 give SE(beta_tail) about 0.045 after a 1.5x tail factor; the body SE about 0.065; a difference of 0.2 is found at about 0.7, a shrunk 0.13 at about 0.45: **0.45** (HO 11 days: an IP-1 later read if the premise confirms).
- **Cost break-even.** None for this id; it sets a cap trigger.
- **Decision changed.** The trigger of the crypto / stock-perp stress-cluster cap, if the user adopts one: NQ big-move days (session-free) vs a fixed session tag vs none (user; at-risk). Also the hedge-ratio line on NQ shock days (desk).
- **Null teaches.** BTC's response to Nasdaq is proportional at all move sizes; a constant hedge ratio and a variance-scaled cap cover it.

### 3. MEC-CLUS-JOINTSTOP-BY (BYBOOK primary): do same-cluster trades stop out together on the Bybit-only universe?

- **Claim.** On the unconstrained spec A stream on by4h (TSTOP's frozen by walk, live stop, signal exit; 2024-12 .. 2026-06, HO reported), for every pair of trades open at the same time in the same direction on coins in the same CLUSX frozen by1h 'lab' cluster known at the later entry, J = 1 if both exit by their stop within 24 h of each other. **H1: P(J | same cluster) / P(J | budget-matched random pair) > 1.5 and above the widest-of-three-structures placebo line (CLUSRISK's amendment 1: renamed coins, random pairs, same-size random partitions), among unlabelled coins (CLUSX's core).** Contradicts iff the ratio is below the placebo's q05.
- **Why.** CLUSRISK found 1.27-1.39 on universe L, where 0-16 of 20 coins are eligible and most are btc_beta; CLUSX found clusters matter most among unlabelled Bybit-only coins (D +0.232). The clause's risk case lives there, and CLUSRISK's bearing names this arm.
- **Comparator.** clusrisk frozen metric and placebo; tstop / captrue walks; clusx.frozen partitions.
- **Data.** casclong/by4h (708 symbols), by1h, data/research/clusx/clusters_by1h.json.
- **Arms.** Labelled Bybit coins; 12 h and 48 h windows; opposite-direction pairs (expected near 0); btc_beta pairs (COSTOPX's stress co-stop as context).
- **Seen.** CLUSRISK's universe-L ratios and its power lesson; COSTOPX's stress co-stop ratio (0.80-0.90, a different statistic). No by-stream stop-out was printed.
- **PS-1(d).** CLUSRISK's widest-of-three lines restated on the by stream's real pair structure; a planted ratio of 2.0 placed in day clusters (not Bernoulli: CLUSRISK found Bernoulli planting optimistic).
- **Prior.** Analyst 0.50 -> 0.333, capped **0.260**.
- **Realistic power.** Placeholder **0.45**: the by universe gives hundreds of concurrent same-cluster pairs (D-BYSTREAM-P counts them), but co-stops cluster in a few crash days.
- **Cost break-even.** None; it is the risk justification of a Rust change.
- **Decision changed.** Whether a cluster same-bet clause in at-risk is justified on the broad universe by joint losses, not only by residual correlation (user).
- **Null teaches.** Even among unlabelled coins, stops are hit by market-wide moves; the clause adds nothing beyond btc_beta for losses.

### 4. MEC-REFUSED-BY (BYBOOK): are the trades a 3-slot book refuses as good as the ones it keeps?

- **Claim.** On the same by stream, a 3-slot first-come book (no class cap, as the live engine) admits A and refuses F (candidates arriving while 3 slots are full). **H1: mean net R(F) - mean net R(A) > -0.10 R per trade with the design null's lower line above -0.10 (non-inferiority)**, 2024-12 .. 2026-06; HO reported. Contradicts iff the difference is below the null's q05 (refused trades are worse: first-come keeps the better ones).
- **Why.** Edge-first, capital-agnostic: the server deployment and any larger book would raise the slot count. If refused trades are as good as admitted ones, R scales with slots; if they are worse (they arrive in crowded, late-trend moments), more slots dilute. On bn the answer is derivable from printed numbers (SEEN, section 5); on the broad universe it is not.
- **Comparator.** edge20.book (first-come, frozen) run on the by stream.
- **Data.** by4h stream (D-BYSTREAM-P).
- **Arms.** 5 and 10 slots; refused trades split by how long the book had been full; the sector-cap book.
- **PS-1(d).** Admission order randomised within each day on the real trades gives the null; heavy tails kept.
- **Prior.** Analyst 0.55 (the signal does not know the book's state; crowded moments may be late-trend) -> 0.367, capped **0.260**.
- **Realistic power.** Thousands of refused trades but only a few hundred admitted ones (holds of weeks), each with heavy-tailed R: **0.25**.
- **Cost break-even.** Costs are identical per trade by construction.
- **Decision changed.** The slot count argued for a larger book or the server deployment (user; risk limits stay hard).
- **Null teaches.** Refused trades are worse; a bigger book should filter, not just add slots.

### 5. OSA-NQVAR-TAG (BTCNQ2): an NQ-variance tag or a fixed cash-hours tag for joint BTC-NQ moves?

- **Claim.** On BTCEQ's QA'd 1h pairs (2024-08 .. 2026-06; HO reported), a joint move is an hour with |z_B| > 2 and |z_N| > 2 of the same sign. Tag A flags the six 10:00-15:00 ET cash bars; tag B flags hours whose point-in-time forecast NQ variance (log HAR on NQ 1h squared returns with trailing 60-day hour-of-week factors) is in its trailing top quantile chosen to match A's flag rate. **H1: recall(B) - recall(A) > 0 above the design null's q95 (BTC z shifted by whole days against real NQ).** Contradicts iff below the null's q05.
- **Why.** BTCEQ's bearing: a stress tag should follow NQ's realised session variance, not a fixed window (cash hours carried 4.2x the equity-linked variance per hour IS but 1.4x in HO). This is the direct comparison of the two tags the user would choose between.
- **Caveat.** Much of B's advantage can come from forecasting NQ's own big hours; that is the operational question (which tag flags the hours that matter), and the arm 'recall among NQ big hours only' isolates BTC's share.
- **Prior.** Analyst 0.55 -> 0.367, capped **0.200**. **Realistic power 0.40** (joint moves are rare; the premise counts them).
- **Decision changed.** The session tag of a stress-cluster cap (user). **Null teaches.** A fixed clock does as well; keep the simple tag.

### 6. MEC-IEV-WKND (WKIEV): do BTC options discount the Saturday?

- **Claim.** Pooled lev_sat < 0 below the week-block bootstrap's lower line in each of 2020, 2021-22, 2023-24H1 and 2024H2-26H1 (47 / 105 / 78 / 104 Saturdays). Contradicts iff the bootstrap's lower line of pooled lev_sat is above 0 (Saturdays priced above weekdays).
- **Why.** The reference level for items 1 and 7: without the Saturday's own discount the holiday comparison has no anchor. Nearly certain, which is why L is 0.5.
- **Prior.** Analyst 0.85 -> 0.567, capped **0.260**. **Realistic power 0.95.** **Decision changed.** The weekend option-cost line (desk). **Null teaches.** Options ignore the weekend at D+1: a large, surprising mispricing for D-TCAL-3's follow-up.

### 7. MEC-IEV-HOLWK (WKIEV): is a NYSE holiday priced like a Saturday?

- **Claim.** Within each IS period, Delta = lev_hol - lev_sat (holiday lev by HOLOPT's frozen rule; Saturday lev as item 6), pooled with period weights by holiday count: **H1: Delta > 0 above the bootstrap's upper line (holidays are discounted less than Saturdays).** Contradicts iff Delta < 0 below the lower line (holidays discounted more than a weekend day).
- **Seen.** The holiday side (HOLOPT lev -0.160 pooled). The Saturday side is unseen.
- **Prior.** Analyst 0.75 (a weekday holiday still has crypto-native flow and Asia / Europe sessions) -> 0.50, capped **0.260**. **Realistic power 0.70.**
- **Decision changed.** Whether the option narrative and the MM calm rule treat a NYSE holiday as a weekend day or as a half-step (desk / user). **Null teaches.** Options price a holiday as a full weekend day; the holiday short-vol case then rests only on the realised gap.

### 8. MEC-EUHOL-CRY (EUHOL primary): do European bank holidays quieten crypto when NYSE is open?

- **Claim.** On European bank-holiday weekdays with a NYSE session (33 IS days on bn1h: 10 / 10 / 13; HO 1), lr = ln RV24(H) - mean ln RV24(matched), matched = USHOL's frozen rule with European holidays also excluded from the matched pool. **H1: pooled IS lr below the design null's q05 (HOLOPT's replacement design on real RV24), with no era above its q95.** Contradicts iff pooled lr is above the null's q95.
- **Why.** USHOL: NYSE holidays halve BTC variance. If European desks matter to crypto flow, their holidays show on London hours; if not, the desk's calendar can stay US-only. Easter Monday and 26 December also close Hong Kong and Australia; 1 May closes mainland China.
- **Seen.** USHOL's matched rule did not exclude European holidays, so a few sat among its matched days (D-EUHOL-P counts them; they would bias USHOL toward 0, not away).
- **Arms.** London hours 07:00-16:00 UTC; Easter Monday + 26 December vs UK-only (early May, summer) vs continental-only (Ascension, Whit Monday, 1 May); ETH; the alt basket; volume (calm or thin).
- **Prior.** Analyst 0.45 -> 0.30, capped **0.260**. **Realistic power 0.40** (per-holiday sd of lr about 0.6 gives a pooled SE near 0.10; a shrunk effect of -0.2 is borderline).
- **Decision changed.** Whether European bank holidays join the MM calm-rule eligibility list and the calendar line (desk / user). **Null teaches.** Crypto keeps a US calendar; European desks do not set its rhythm.

### 9. MEC-TSTOP-R72SIGN-BY (TSTOPBY primary): is a Bybit-only spec A trade under water at 72 h a loser?

- **Claim.** MEC-TSTOP-R72SIGN's statistic on the by stream: among trades open at 72 h, l - w > 0.20 and above TSTOPX's rank-world threshold (30 / 90-day blocks on the real entry days), 2024-12 .. 2026-06; HO reported. Contradicts iff below the null's q05.
- **Why.** TSTOPX found l - w beyond its null in every bn era but below the 0.20 floor in E3; the by universe (younger, noisier coins) is where a conditional stop would act on most trades.
- **Prior.** Analyst 0.60 -> 0.40, capped **0.260**. **Realistic power 0.55** (thousands of trades; the 0.20 floor is the binding part, as in E3 on bn).
- **Decision changed.** The time-stop form for trend intents on Bybit-only coins (desk / user). **Null teaches.** On young coins the state at 72 h says little; a conditional stop has nothing to work with.

### 10. MEC-OIEXH-R72 (OIEXH primary): does the card's 'exhausting' state precede worse 72 h outcomes?

- **Claim.** On EDGE20's frozen bn4h universe-L stream, at every 4h close of an open spec A position that has been open >= 24 h, classify the state with challenge3d.v1's `oi_class` from bn1h (24 h dln OI, OI_MIN 0.01, MOVE_MIN_SIG 0.5, the card's sigma_24h). R72 = side x (ln P_min(t+72 h, exit) - ln P_t) / |ln(stop / entry)| (H-CH3D-1's unit). **H1: mean R72(exhausting) - mean R72(fuelled) < 0 below the design null's q05 in 2023-24H1 and 2024H2-26H1**; 2021-22 an arm (58 % OI coverage); HO reported. Contradicts iff above the null's q95 in an era (covering rallies continue).
- **Why.** Crowd-vs-rule lead: the card warns open trend trades when price moves with them while OI falls; the spec A rule ignores OI. H-CH3D-1 / 2 read the whole card forward (from 2026-12-11); the OI point alone replays point in time on five years.
- **Seen.** None; no table splits open states by OI class.
- **PS-1(d).** Labels permuted within trade in 30-day blocks on the real open-state panel.
- **Prior.** Analyst 0.35 (futures lore reads price up / OI down as covering that fades; trend evidence says continuation) -> 0.233. **Realistic power 0.50** (tens of thousands of states, a few hundred effective trades).
- **Decision changed.** Whether the card keeps the OI point in its open-trade challenge and with what weight (desk; a challenge version change). **Null teaches.** The OI class is noise for spec A's next 72 h; drop it from the card's exit advice.

### 11. MEC-IEV-EUHOL (EUHOL): do BTC options price European holidays?

- **Claim.** lev on European holidays with NYSE open (ok w1 6 / 10 / 10 / 13; HO 1) below HOLOPT's design null's q05 pooled, no period above q95. **Prior.** Analyst 0.30 (options price only a quarter of the NYSE quiet) -> **0.200**. **Realistic power 0.25.** **Decision changed / null teaches.** The option calendar line (desk); options do not know the European calendar.

### 12. MEC-TFF-AMTIE (TFFNQ): does asset managers' share of CME BTC track BTC's tie to Nasdaq?

- **Claim.** Weekly (TFF Tuesday, known the following Friday per FEEDQA's rule), y = 13-week change of the 63-day BTC_F-on-NQ_F daily beta (vol-standardised) ending on the known date; x = 13-week change of asset managers' long share of CME Bitcoin open interest. **H1: slope > 0 with HAC, above the phase-randomised-surrogate null's q95, pooled 2018-04 .. 2026-06, with no period below its q05.** Contradicts iff below q05 pooled.
- **Why.** Reflexivity / institutionalisation: if BTC trades as a risk asset because risk-asset holders own it, coupling rises with their share; the stress-cluster cap's yearly re-check (CLUSX) could key on positioning.
- **Prior.** Analyst 0.35 -> **0.233**. **Realistic power 0.15** (overlapping 13-week changes; about 30 independent quarters). **Start** after TFFBTC (its D-TFF-BTC checks the file). **Null teaches.** Coupling is not a positioning story on weekly data.

### 13. MEC-CLUS-JOINTSTOP-BY-L (BYBOOK, later read)

- **Claim.** Item 3's statistic on 2027-01-04 .. 06-28 entries, by1h clusters rebuilt monthly by clusx.frozen, lines from the premise's HO design. **Prior 0.260. Feasibility 0.4** (the by universe is not in the lake: it needs a by1h refresh, a user decision). **Power 0.25.** Register with BYBOOK; read on or after 2027-09-14 (CLUSRISK's -L date).

### 14. OVL-TSTOPDEEP-BY (TSTOPBY): a deeper conditional time stop on unseen data

- **Claim.** On the by stream, identical entries: exit at the first 4h close after entry + 72 h only if open net R < -0.5 there; D = mean net R per trade (deep conditional) - (signal exit) > 0 above EDGE20's design-null t line. Contradicts iff below the lower line.
- **Seen.** TSTOPX's bn arm for R < -0.5 ('costs least', still descriptive); this is why the id moves to the by stream and keeps the overlay cap.
- **Prior.** Analyst 0.20 -> 0.067, capped **0.030**. **Realistic power 0.25.** **Decision changed.** The time-stop form if the desk keeps a short stop for slot reasons (desk / user; a watchdog condition is a Rust change). **Null teaches.** No conditional middle ground on either venue; signal exit with a backstop.

### 15. OSA-TFM-YOUNG (TFMRV): a small panel transformer for young Bybit-only coins' daily variance

- **Claim.** Next-day log RV (by1h) for Bybit-only coins younger than 365 days at the forecast date (SIGHAR's split), monthly walk-forward origins 2025-01 .. 2026-06, HO reported. A pooled transformer (2 layers, d 16, 2 heads; 30-day window of daily log RV, log range, log quote value, age; per-window scaling; 5 seeds averaged) vs the pooled panel HAR (OSA-PANELHAR-L's frozen spec): **H1: QLIKE(transformer) < QLIKE(panel HAR) with the calibrated DM statistic above its permuted-feature null's q95 IS, HO sign agreeing.**
- **Arms (model families).** LightGBM on HAR features plus age; ridge; per-coin HAR (SIGHAR's); the house corrected sigma. **Assumption checks:** ADF + KPSS on the loss differences, Ljung-Box on them, PIT calibration of the Gaussian head, VIF on HAR inputs, seed variance.
- **Prior.** Analyst 0.10 (HAR is hard to beat; H-MODX's sequence models won only through inputs the baseline lacked; but pooling helps exactly where per-coin HAR fails, SIGHAR +0.83 / +0.20) -> **0.067**. **Realistic power 0.25.** **Decision changed.** The printed sigma for young coins (SIGHAR's fallback). **Null teaches.** A small transformer adds nothing over a pooled linear HAR; the challenger family can be retired for daily variance.

### 16. OVL-OIEXH-EXIT-WS16 (OIEXH): the card's 'exhausting' point as an exit

- **Claim.** Identical entries; exit at the first 4h close (after >= 24 h open) whose state is 'exhausting'; D = mean net R per trade (exit) - (signal exit) > 0 above EDGE20's design-null t in 2023-24H1 and 2024H2-26H1. Contradicts iff below the lower line in an era (the rule beats the crowd). **Prior.** Analyst 0.15 (exits during favourable moves cut winners mid-run, TSTOP) -> 0.05, capped **0.030**. **Realistic power 0.10**: FCROWD (read at commit time) found its funding exit behind the signal exit in every era (D -0.055 / -0.467 / -0.103, HO -0.791 R per trade) yet far inside calibrated t lines of about +-3.4 to +-5.8, so a similar card exit can neither pass nor contradict on this stream; keep it only as the money arm of MEC-OIEXH-R72. **Decision changed.** The card's exit advice (desk). **Null teaches.** As FCROWD for funding: the crowd signal does not beat the rule's exit.

### 17. OVL-BACKSTOP50-BY (TSTOPBY): does a 50-day backstop cost the by stream anything?

- **Claim.** Identical entries; signal exit with a 1,200 h backstop vs the signal exit alone; D = mean net R per trade. **H1 (non-inferiority): the design null's lower line of D above -0.05 R per trade.** Contradicts iff D is below the null's q05 (the backstop costs R).
- **Seen.** bn's D about 0 (EDGE20, TSTOPX). On by, TSTOP's printed hold quantiles (q75 1,040 h, q90 1,364 h) put 1,200 h inside the winners' tail, so the bn answer does not carry over.
- **Prior.** Analyst 0.40 -> 0.133, capped **0.030**. **Realistic power 0.30.** **Decision changed.** The backstop value the user leans to (c in TSTOPX's options), per venue (user; needs exchange-side stops). **Null teaches.** On young coins a 50-day backstop cuts real winners; a venue-specific value (about q90) is needed.

### 18. AUD-LOOPH-AWAKE-F (LOOPAW): the loop-health detector with ages on an awake clock, as a forward audit

- **Claim.** AUD-LOOPH-F's frozen detector (k 1.5 / m 3 / P1 / E 2) with one change: no wake exemptions; artefact ages count only awake time, taken from the checker's own clock (a gap between consecutive checks above 2x the check cadence counts as asleep). Same window (2027-01-04 .. 03-31), truth and rule. Supports iff every truth run is flagged within 2 slots and the false-episode upper bound <= 1 per producer-week; false episodes reported beside AUD-LOOPH-F and AUD-LOOPH-EV-F on the same slots.
- **Why.** LOOPW: the event log missed the 12-31 .. 01-01 hibernation (no Power-Troubleshooter event); LOOPH's bearing 5 proposed the awake clock, which needs no event log and no sleep kinds.
- **Prior.** Analyst 0.50 -> **0.030** (post hoc: chosen after the false episodes were seen; audit counter-reading 0.30). **Power 0.40.** **Register before 2027-01-04 00:00 UTC** after D-LOOPH-AWAKE. **Decision changed.** Which clock a deployed loop-health flag uses (desk). **Null teaches.** Check-to-check gaps misread short sleeps or long checks; the event log (with clock jumps) stays the better source.

## 7. Exact checks (no prior; descriptive)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-WKIEV-P** | WKIEV | Do the Saturday rows and matched sets build, and does HOLOPT reproduce? | ok w1 rows per Saturday, Sunday, Friday and matched weekday by era; fit source (OPTW2 / SVIX) per row; RB-1: HOLOPT's pooled lev -0.160 and one OPTREL day; the week-block bootstrap's and the era-permutation trend rule's size on relabelled-Tuesday and planted-zero-trend worlds | optrel / ethopt day files, QQQ, events | WKIEV premise |
| 2 | **D-BYSTREAM-P** | BYBOOK / TSTOPBY | Does the by4h spec A stream rebuild from frozen code, and what are its counts? | tstop / captrue walk on by4h; RB-1: TSTOP's by winners 2,402 / 669; trades, trades open at 72 h, concurrent same-direction same-cluster / random pair counts, 3-slot refusals (counts only, no R, no exit type); CLUSX partition for one month | by4h, by1h, clusx | BYBOOK and TSTOPBY premises (power) |
| 3 | **D-BTCNQ2-P** | BTCNQ2 | Are the daily and 1h conditioners and the nulls right? | NQ |z| day and hour lists on QA'd bars; BTC_F / NQ_F same-clock alignment and roll gaps; RB-1: BTCEQ's IS b_cash 0.538, CORR-L's 2024 correlation 0.330; shift-null and common-vol worlds; joint-move counts for OSA-NQVAR-TAG | cotx, ext, bn1h, VIX | BTCNQ2 premise |
| 4 | **D-EUHOL-P** | EUHOL | Is the European calendar right and how many European holidays sat in USHOL's matched pool? | the hand rules against the ECB TARGET2 closing days and UK bank-holiday rules (substitute days); NYSE-open filter; RB-1: USHOL's E3 lr; the count of European holidays among USHOL's matched days; the design null's size | QQQ, bn1h, w1 | EUHOL premise |
| 5 | **D-OIEXH-P** | OIEXH | Does the card's OI class reproduce on history, and how often does it fire? | challenge.oi_class on three stored desk cards (01-01 ENA); OI coverage per universe-L coin per era; state counts by class on open spec A positions (counts, no R72); OI_SUSPECT rows | bn1h, desk cards, EDGE20 stream | OIEXH premise (power) |
| 6 | **D-LOOPH-AWAKE** | LOOPAW | With awake-clock ages, how many of the history's false episodes go, and are both truth runs still flagged? | D-LOOPH-REPLAY re-run (848 slots) with no wake exemptions and ages on the check-to-check awake clock | research/desk, loop logs | AUD-LOOPH-AWAKE-F's registration (before 01-04) |
| 7 | **D-TFM-P** | TFMRV | Does the transformer fit in a light slot and does SIGHAR reproduce? | RAM and runtime under `--mb 1200` on one origin; young-coin counts per origin by listing age; RB-1: SIGHAR's per-coin HAR QLIKE on one origin; the permuted-feature null's size | by1h, SIGHAR code | TFMRV premise |
| 8 | **D-SPECA-NOTIONAL** | DCHK22 | At what notional does spec A stop being a small trader? | each spec A entry's notional at $10k / $100k / $1M against the entry hour's quote volume (bn and by streams); counts of trades above 0.5 % and 2 % of hour volume by era | bn1h, by1h, streams | the capacity line for the server deployment (user) |
| 9 | **D-HOLGATE** | DCHK22 | How often would the calm-MM vol gate admit NYSE holidays and weekends? | the gate in config/mm_weekend_auto.yaml (read-only) replayed on the 30 MM symbols' by1h bars for 2025-26 holidays and weekends (counts of admitted days, no P&L) | config (read), by1h | the size of HOLMM's bearing (user) |
| 10 | **D-ETHOPT-MONTHS** | DCHK22 | Which ETH option months are on disk and which later reads need months that are not? | the 26 ETH file names vs each ETH later read's window; the month that drops off Deribit next (from the manifest dates, no network) | options_eth (names and manifest) | data gap 1's urgency (user) |
| 11 | **D-NULLCAL-CENSUS** | DCHK22 | How badly did ideation rules and powers miss in the last week? | from the premise JSONs of 12-26 .. 01-01: false-pass / false-contradiction rates of each ideation rule on real-noise worlds and ideation power vs premise power | data/research/*/premise*.json | the default power haircut and calibrated-null requirement for IDEATION-23 on |
| 12 | **D-LATER22-CENSUS** | DCHK22 | Which registered later reads are blocked on which refresh? | the ledger's running reads by feed: bn1h, by1h, NQ / ES 1h, cotx, TFF, BTC and ETH option fits; counts by read date | research/ledger/forward_reads.yaml | the refresh list for the user (section 9) |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, 2-3 at a time)

**No heavy job in the BiG360 nightly window (about 21:00 .. 01:30 UTC).** Every item below is light; the one that could approach 1.2 GB (TFMRV) is placed outside the window and never beside two other jobs.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **LOOPAW**: D-LOOPH-AWAKE, write and freeze the awake-clock variant, register AUD-LOOPH-AWAKE-F | **01-02 01:30 .. 01-03 23:59** | light, `--mb 600`; minutes | before 2027-01-04 00:00 UTC or it gets its own later window |
| 2 | **WKIEV**: D-WKIEV-P; register three ids; run | 01-02 after 01:30 | light, `--mb 600`; under 1 h | day files only; no option file opened |
| 3 | **BTCNQ2**: D-BTCNQ2-P; register two ids; run | 01-02 after 01:30 | light, `--mb 600`; under 1 h | cotx daily, ext 1h |
| 4 | **D-BYSTREAM-P** (the by4h stream, counts) | when a slot frees | light, `--mb 1000`; about 1 h | streamed per symbol; feeds 5 and 6 |
| 5 | **BYBOOK**: register three ids; run | after 4 | light, `--mb 1200`; about 1.5 h | the -L read registered with it |
| 6 | **TSTOPBY**: register three ids; run | after 4 | light, `--mb 1000`; about 1 h | |
| 7 | **EUHOL**: D-EUHOL-P; register two ids; run | any free slot | light, `--mb 600`; under 1 h | |
| 8 | **OIEXH**: D-OIEXH-P; register two ids; run | any free slot (FCROWD finished 01-01) | light, `--mb 1000`; about 1 h | same stream as FCROWD |
| 9 | **TFFNQ**: register; run | after TFFBTC's results (its premise eea9acc already checked the TFF file) | light, `--mb 600`; under 1 h | |
| 10 | **TFMRV**: D-TFM-P; register; run | last, 02:00 .. 20:00 UTC only | light, `--mb 1200`, 1 thread; 1-2 h | alone or beside one light job |
| - | **DCHK22** (D-SPECA-NOTIONAL, D-HOLGATE, D-ETHOPT-MONTHS, D-NULLCAL-CENSUS, D-LATER22-CENSUS) | any free slot | light, `--mb 600` | D-NULLCAL-CENSUS before IDEATION-23 |

MACROPC (IDEATION-21) is running and TFFBTC awaits its results commit; nothing here takes the third slot's RAM below 1.2 GB free.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **ETH option history, monthly pulls** (carried; the oldest month drops off Deribit every month) | about 10 MB a month | every ETH option later read; an ETH weekend / holiday discount across regimes | **high** |
| 2 | **BTC option fits for 2027** (recorder-built or a history pull; the day file ends 2026-12-17) | about 5 MB a month | the 2027 holiday reads, any WKIEV later read | medium |
| 3 | **by1h / by4h refresh through 2027** (the Bybit-only universe is not in the lake) | about 0.5-1 GB | MEC-CLUS-JOINTSTOP-BY-L, MEC-TSTOP-TRUTH-BY-L, CAPTRUE's blocked read | medium |
| 4 | **NQ / ES 1h, cotx and TFF refresh through 2027** (carried; TFF ends 2026-12-16, NQ 1h 2026-12-22) | KB-MB a month | BTCNQ2 later reads, MEC-BTCEQ-*-L, TFFNQ | medium |
| 5 | **Spot BTC ETF daily flows** | KB | the overnight-beta driver question (DATA) | low |
| 6 | **Stablecoin supply series** | KB | a reflexivity line (DATA) | low |
| 7 | **Disk** (carried, queue 000 / 12g) and the off-disk option-history copy (carried) | - | every 2027 read; irreplaceable data | **high** |

## 10. Below the cut (kept for later rounds)

- IP-1 later reads if the premises confirm thin holdouts: MEC-BTCNQ-TAILBETA on 2027 NQ big-move days (about 20 a year), MEC-IEV-WKTREND on 2027 Saturdays (needs gap 2).
- A weekend or European-holiday short straddle: only after D-TCAL-3 and only where WKIEV / EUHOL find implied rich against realised.
- A session- or shock-triggered stress-cluster cap: only after BTCNQ2 and a user decision on a group cap at all.
- A cluster clause in at-risk: after BYBOOK, decided on the broad universe.
- A larger slot count: after MEC-REFUSED-BY and D-SPECA-NOTIONAL.
- European holidays in the MM calm rule: after MEC-EUHOL-CRY and D-HOLGATE.
- ETF flows as the driver of BTC's overnight beta: after gap 5.

## 11. Caveats

- **Survival here licenses calendar and option-cost lines, a cap trigger, a clause's risk case on the broad universe, a slot-count argument, a card point and a time-stop form, not edges.** The overlays and the audit are priced as what they are (0.03).
- **Two high-power ids reuse a seen half or an expected answer** (MEC-IEV-HOLWK reads HOLOPT's holiday lev; MEC-IEV-WKND is near-certain): their L is 0.5.
- **BYBOOK and TSTOPBY are one regime** (by4h starts 2024-12-01) and depend on one premise (D-BYSTREAM-P); if the stream does not rebuild, both fall together.
- **OSA-NQVAR-TAG partly measures NQ variance forecasting**; the arm restricted to NQ big hours isolates BTC's share.
- **EUHOL's calendar is hand-built** from the Easter date and fixed-date rules; D-EUHOL-P checks it against the published rules before any statistic. Dec 26 falls in year-end quiet; its arm and the design null's month mix guard against that.
- **MEC-TFF-AMTIE has the lowest power of any mechanical id here** (0.15) and trend-on-trend risk; it is kept for the user's COT and reflexivity priority and because its null is informative.
- **OIEXH reads the same stream as FCROWD** and tests a different card point; FCROWD's inconclusive funding exit (read at commit time) already shows how wide the calibrated overlay lines are on this stream, so OIEXH's value is in the 72 h measurement, not the exit.

## 12. Raw idea index (70)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | weekend discount trend in BTC D+1 options | KEEP | MEC-IEV-WKTREND |
| R02 | BTC's beta to NQ on NQ big-move days vs ordinary days | KEEP | MEC-BTCNQ-TAILBETA |
| R03 | joint stop-outs of same-cluster trades on Bybit-only coins | KEEP | MEC-CLUS-JOINTSTOP-BY |
| R04 | refused vs admitted trades of a 3-slot book on the by stream | KEEP | MEC-REFUSED-BY |
| R05 | NQ-variance tag vs fixed cash-hours tag | KEEP | OSA-NQVAR-TAG |
| R06 | the Saturday discount in BTC D+1 options | KEEP | MEC-IEV-WKND |
| R07 | holiday vs Saturday discount | KEEP | MEC-IEV-HOLWK |
| R08 | European bank holidays on crypto variance | KEEP | MEC-EUHOL-CRY |
| R09 | R at 72 h by outcome on the by stream | KEEP | MEC-TSTOP-R72SIGN-BY |
| R10 | the card's 'exhausting' state and next-72 h R | KEEP | MEC-OIEXH-R72 |
| R11 | European holidays in BTC option prices | KEEP | MEC-IEV-EUHOL |
| R12 | asset managers' CME BTC share vs BTC-NQ coupling | KEEP | MEC-TFF-AMTIE |
| R13 | joint stops on the by universe in 2027 | KEEP | MEC-CLUS-JOINTSTOP-BY-L |
| R14 | deeper conditional 72 h stop on the by stream | KEEP | OVL-TSTOPDEEP-BY |
| R15 | small panel transformer vs panel HAR on young coins | KEEP | OSA-TFM-YOUNG |
| R16 | the card's 'exhausting' point as an exit | KEEP | OVL-OIEXH-EXIT-WS16 |
| R17 | 50-day backstop on the by stream | KEEP | OVL-BACKSTOP50-BY |
| R18 | loop-health ages on an awake clock, forward | KEEP | AUD-LOOPH-AWAKE-F |
| R19-R30 | WKIEV premise; by stream rebuild and counts; BTCNQ2 premise; European calendar check; card OI replay; awake-clock replay; transformer premise; spec A notional capacity; holiday gate census; ETH option months; null-calibration census; later-read refresh census | D | D-WKIEV-P, D-BYSTREAM-P, D-BTCNQ2-P, D-EUHOL-P, D-OIEXH-P, D-LOOPH-AWAKE, D-TFM-P, D-SPECA-NOTIONAL, D-HOLGATE, D-ETHOPT-MONTHS, D-NULLCAL-CENSUS, D-LATER22-CENSUS |
| R31 | ETH Saturday w1 | VAR | MEC-IEV-WKND |
| R32 | Sunday and Friday w1 | VAR | MEC-IEV-WKND |
| R33 | Saturday realised / implied gap by era | VAR | MEC-IEV-WKTREND |
| R34 | VIX state instead of NQ's move | VAR | MEC-BTCNQ-TAILBETA |
| R35 | ES for NQ; down vs up days | VAR | MEC-BTCNQ-TAILBETA |
| R36 | 1h tail beta by session | VAR | MEC-BTCNQ-TAILBETA, OSA-NQVAR-TAG |
| R37 | Easter Monday / Dec 26 vs UK-only vs continental | VAR | MEC-EUHOL-CRY |
| R38 | London hours; holiday volume | VAR | MEC-EUHOL-CRY |
| R39 | 'covering' and 'building against' classes | VAR | MEC-OIEXH-R72 |
| R40 | labelled coins, 12 / 48 h, opposite direction | VAR | MEC-CLUS-JOINTSTOP-BY |
| R41 | 120 h conditional mark on by | VAR | OVL-TSTOPDEEP-BY |
| R42 | LightGBM, ridge, per-coin HAR, house sigma | VAR | OSA-TFM-YOUNG |
| R43 | weekend perp price discovery of the reopen | DUP | H-XT-5 / H-XT-6 / H-XG-10 |
| R44 | Saturday option day monetisation; 7-day weekend VRP | DUP | H-GX-11, H-W7 |
| R45 | conditional 72 h stop and recycling on bn | DUP | TSTOPX ids and -L reads |
| R46 | cluster clause and the book's loss tail | DUP | OSA-CLUSRISK-BOOK |
| R47 | TFF basis footprint; CME crowding semivariance | DUP | TFFBTC (registered) |
| R48 | funding point as an exit | DUP | FCROWD (inconclusive) |
| R49 | macro PCA beside HAR | DUP | MACROPC (running) |
| R50 | sequence models vs linear on direction / density | DUP | H-MODX-S3 |
| R51 | stress co-stop ratio across crypto | DUP | COSTOPX, KILLFUT |
| R52 | BTC's session beta to NQ | DUP | MEC-BTCEQ-USHRS, -L |
| R53 | holiday MM replay on 2027 holidays | DUP | MNT-HOLMM-L |
| R54 | Asian vs European Globex beta | LOW | hedge ratios need no session tag |
| R55 | 1h NQ -> BTC lead in Globex | LOW | no rule trades a one-hour lead at our costs |
| R56 | funding level on holidays | LOW | no decision |
| R57 | Saturday D+1 short straddle | COST | half-spread model failed; D-TCAL-3 |
| R58 | European-holiday short straddle | COST | as R57 |
| R59 | Chinese Golden Week | POW | 7 events |
| R60 | Japanese holidays | POW | tiny effect, confounded |
| R61 | crypto / stock-perp joint stops | POW | few stock-perp trades |
| R62 | 2027 European-holiday later read | POW | 6 days |
| R63 | ETF flows as the overnight-beta driver | DATA | gap 5 |
| R64 | ETH option history before 2024-11 | DATA | gap 1 (Deribit keeps about 25 months; likely unrecoverable) |
| R65 | stablecoin supply and reflexivity | DATA | gap 6 |
| R66 | BTC / ETH event straddles | EXH | option monetisation around CPI / FOMC |
| R67 | refused vs admitted trades on bn | SEEN | derivable from EDGE20 / TSTOPX printed figures; moved to R04 |
| R68 | deeper / 120 h conditional stop on bn | SEEN | TSTOPX arms printed; moved to R14 |
| R69 | 50-day backstop on bn | SEEN | EDGE20 / TSTOPX printed D ~0; moved to R17 |
| R70 | holiday calm vs thin on the 30 MM symbols | SEEN | 23 are bn1h coins; HOLMM's bn1h alt basket printed; routed to D-HOLGATE |
