# IDEATION-23 2027-01-02b: where spec A earns on the Bybit-only universe (liquidity, side, cluster breadth, a mate's stop), whether the VIX state raises crypto's tie to Nasdaq beyond BTC, the Sunday and Friday option gaps and whether dealers learn the weekend from trailing realised, the card's 'driver at a level' point, and five priced edge ideas (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the ninth round priced under charter v4. Section 7 lists 12 exact checks (D-ids) that need no prior. **No heavy job may start inside the BiG360 nightly window (about 21:00 .. 01:30 UTC).** This round was written across the end of that window; its pilot was three light count scripts under the governor (peak well under 800 MB, seconds to a minute each). **One deadline: AUD-LOOPH-HYB-F must be registered before 2027-01-04 00:00 UTC to share the window of AUD-LOOPH-F, AUD-LOOPH-EV-F and AUD-LOOPH-AWAKE-F (D-LOOPH-HYB first).**

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - the charter v4 paragraph of research/PIPELINE.md and research/reports/meta4_2026-12-30.md, as applied by IDEATION-22 (research/ideation/2027-01-02a_candidates.md, f450e59), whose structure and CSV columns this file follows;
  - research/PIPELINE.md at origin 798c4fc (running: OIEXH, DCHK22, this round; TFMRV queued for 02:00 UTC; Done rows through TFFNQ, TSTOPBY, EUHOL, D-BYSTREAM-P + BYBOOK, BTCNQ2, MACROPC, WKIEV, LOOPAW, TFFBTC, IDEATION-22, FCROWD and the 01-01 rows);
  - today's results through their bearing and mistake sections: research/reports/{wkiev, btcnq2, bystream, bybook, euhol, tstopby, tffnq, macropc, loopaw}_2027-01-02.md and their premises, research/reports/oiexh_premise_2027-01-02.md, and the Done rows of the 01-01 programmes (tstopx, clusrisk, btceq, holmm, holopt, loopw, edge20, tstop, altd2, clusx, ethopt, tffbtc, fcrowd);
  - **OIEXH's results (origin 6cab720) and DCHK22's registration (a5e4f67) landed while this screen ran.** OIEXH's result diary entry was read before section 6 was written and is disclosed as seen: MEC-OIEXH-R72 inconclusive / inconclusive (D -0.006 / +0.075 / -0.064, HO -0.049 R72, far inside calibrated lines of about +-1.9); the exit overlay fires on 98-99 % of eventual winners (FCROWD's pattern); the ideation's within-trade permutation would have falsely called E2 a contradiction and HO a pass; an unregistered lead that longs lean positive. It lowered the analyst prior of MEC-DRVEXT-R72 (0.35 -> 0.30) and fixed its null (section 6, item 11). **DCHK22's results (origin aef2511, research/reports/dchk22_2027-01-02.md) landed after the screen and section 6 were written, and were read at commit time** (disclosed as seen; see 'Commit-time note' below). Section 1's miscalibration list was drawn from the premises before it landed; DCHK22's hand-read census (bootstrap 5.5-32 %, label-swap / permutation 6.7-32 %, bare HAC 7.8-28.5 %, bare DM 21-32 % false contradictions, single-family nulls 7.5-13.3 %, naive z / binomial 12.5-31 %, day-cluster t 7-8 %) agrees with it and adds the naive z / binomial family, which no rule here uses;
  - **Commit-time note (DCHK22).** Three of its findings bear on this file and are applied as reading rules, not as re-pricing (the diary entry, written before they were read, quotes the sums below unchanged): **(a)** D-SPECA-NOTIONAL: spec A on Bybit-only coins is capacity-bound at any real size (median entry-hour quote volume about 48k USD; at 10k equity 67 % of entries exceed 0.5 % of the hour), so on that universe it is 'information, not a deployable sleeve'. For SPECLIQ this sharpens the question (is there a deployable liquid subset? MEC-SPECA-LIQ-BY's top tercile is exactly that test); for MEC-SPECA-SIDE-BY, CLUSBR, CLUSEXIT and MLFILT the money decisions apply only to such a subset or to a larger-venue replay, so their V should be read about one step lower. **(b)** Premise / ideation power has a median ratio of 0.69, with collapses for joint-cell or dependence-heavy rules; DCHK22 recommends a 0.5 haircut for those. It applies to MEC-VIXTIE-ALT, MEC-IEV-SUNGAP / FRIGAP and MEC-DRVEXT-R72 (era clauses) and to every by-stream id (same-day clustering), so the power-weighted sum 1.15 should be read as about **0.7**. **(c)** Data gap 1 (ETH option months) is downgraded to medium (no month on disk is about to drop off); section 9 follows. Its later-read census (103 reads needing a user data decision; earliest needs: flow_3s keep 02-03, BTC option fits from 01-27, bn1h 02-03, NQ / ES 1h 03-05, by1h 07-06 with 8 reads blocked) is the refresh list section 9 points to;
  - research/hypotheses.yaml at origin (3,060 top-level ids), research/hypotheses_pending, research/ledger/forward_reads.yaml (9,015 lines) and the verdict lines of routed ids in hypotheses_results.jsonl (H-WS12-6: IS contradicts, HO supports). Every id and programme name below was checked against the registry, the pending blocks, PIPELINE, the ledger and the ideation files of rounds 1-22: none collides (the first programme name, WKGAP, was already used and was renamed WKDGAP). Topic searches routed duplicates (section 5): CME FX carry (H-COMPA-05 / 06), futures carry (FUTCARRY), the trend-conditional option book (H-OPTX-5), a meta-label filter on bn trend trades (H-WS12-6), residual momentum (H-PAN1, H-RELX-8), multi-asset TSMOM (H-PAPERX-1 / 2), carry inside trend and funding carry (H-TR-16, H-C1, H-WS08-17), speculator positioning books (H-COTX-2 / 6);
  - src/ai_trader/desk/challenge.py (challenge3d.v1: `driver_block`, DRIVER_SIG24 0.5: 'X within 0.5 sigma_24h of its 72h low / high (a level test)' when the driver is at an extreme in the position's favour, and 'spec A for us ..., fading') and the desk's challenge card of 2027-01-02 00:39 (DOGE and ETC shorts: 'BTC within 0.5 sigma_24h of its 72h low 46974.2 (a level test)'; XRP, ATOM, ETC: 'exhausting').
- **Data hashes** (sha256[:16], computed by the pilot): bystream/stream.parquet cc24e2850ee84d56; IDX_VIX_1d 5e0f145cf2cf3fbd; IDX_VIX3M_1d 329b02105fe531b1; cftc/gpe5-46if (TFF) b9ed3da40d4de01e (as IDEATION-21). optrel/days_BTC 724e9f248ba41f96, cotx/raw NQ_F 0b118f5d8cc46be4 and BTC_F e0276e143b7920ed as IDEATION-22 (not re-read for hashes). bn1h / by1h, the clusx partitions, EDGE20's stream and the option history are hashed by each premise.
- **Light pilot.** Three scripts under the governor (`.venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name ideation23`), rc 0 (the second stopped on a date-parse error after its stream and VIX counts; the third re-ran its remaining counts). They returned **counts and schemas only**:
  - schemas of the by stream, by1h / bn1h, the OPTREL day file, VIX / VIX3M and the clusx partition file;
  - by stream trades by segment and side, distinct coins, entry range (only `symbol`, `side`, `entry_ms` were read; **no net_r, r72, mfe, exit type, hold or mark column was read**);
  - by stream trades by tercile of the coin's trailing 30-day by1h quote volume known before the entry day (the conditioner only), and by an age proxy (first by1h bar less than 180 days before entry);
  - NQ_F days per era by point-in-time VIX tercile (trailing 252 days, known the prior day; the conditioner only);
  - bn1h coverage of ETH, SOL, XRP, DOGE, ADA, BNB; NQ_F 1h range; TFF market names and row counts.
  - **No outcome of any candidate was computed:** no return, R, R72, variance, implied variance, beta, correlation, stop-out, P&L or positioning level.
  - Pilot notes (disclosed): registry, ledger and PIPELINE copies from origin were written to the session scratchpad (copies of git-tracked files). **Two bare interpreter calls ran outside the governor** (a `python -c "print(1)"` and an empty `python3 -` heredoc in a shell line); both were no-ops, read nothing and exited at once (section 11, and the diary's mistake note).
- **Seen before writing (disclosed):** every verdict and number in the reports above, in particular:
  - BTCNQ2: BTC_F's beta to NQ_F 0.234 on NQ |z| > 2 days vs 0.311 body (no shock tie); **the VIX arm: beta 0.355 in VIX's top tercile vs 0.222 in its bottom tercile (BTC_F, daily, IS)**; OSA-NQVAR-TAG 71 % vs 59 % IS, 60 % vs 42 % HO; the down-tail level asymmetry;
  - WKIEV: Saturday lev -0.16 / -0.18 / -1.01 / -1.25, HO -1.13; half-year means (the step over 2022H2-2024H1); **Sunday lev -0.09 / -0.17 / -0.61 / -0.38, HO -0.32; Friday +0.04 / +0.03 / +0.06 / +0.10, HO +0.16**; the Saturday realised-implied gap -0.63 / -0.52 / -0.07, HO -0.16; the Saturday realised drop -0.83 / -1.53 / -1.32, HO -1.28; ETH Saturday -0.97; HOLWK Delta +0.59;
  - BYBOOK: same-cluster co-stops 15.4 % vs 7.7 % (1.99x) IS, 1.27 HO, 'much is shared exit timing'; refused -0.11 R vs admitted +0.08 R (3 slots), admitted -0.03 R at 10 slots; arrivals after a long full spell look worst (arm); the clause binds 18 times at 3 slots;
  - TSTOPBY: l - w 0.238 IS / 0.248 HO; DEEP +0.002; BACKSTOP +0.003 (lb -0.013); cut winners cost 2.06 R each; winners under water at 72 h carry 16 % of winners' R;
  - BYSTREAM counts (9,371 / 2,375 trades; 14,222 / 3,032 same-cluster pairs; 107 / 24 admitted at 3 slots);
  - EUHOL: realised -0.39 / +0.40 / -0.12 (0.91 of normal), UK-only arm -0.42 (post hoc), option lev -0.154; TFFNQ: slope -0.20, the two TFF steps (2021-11-02, 2024-09-17), levels +0.27 / changes -0.08; MACROPC: DM t -1.06, the bare DM rule falsely contradicting 21-32 %;
  - OIEXH (above); FCROWD (the funding point fires on 93-97 % of eventual winners); HOLOPT (holiday lev -0.160, HOLVRP g -0.42); TFFBTC (leveraged short share vs basis HO +0.65, t 4.4; OSA-COTR-BTC IS t 3.1).
  Where a candidate's target or its neighbour was seen, it says so and either moves to data nobody read or is priced as what it is (section 5, SEEN).
- Files: this report and `research/ideation/2027-01-02b_top20.csv` (IDEATION-22's columns; `judged_power` is the realistic power from the pilot counts; `before_2030_utc` states the launch window).

## 0. Summary

- **Raw ideas screened: 72.** 18 are specified candidates (section 6). 12 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 18) | 18 |
| D | exact check: a premise, replay, count or census (section 7) | 12 |
| VAR | folded into a kept candidate as an arm | 12 |
| DUP | registered id, finished or running programme, forward read | 12 |
| LOW | no decision would use the answer | 3 |
| COST | cost break-even unreachable or unmeasurable at our fees | 3 |
| POW | underpowered on the data on disk | 4 |
| DATA | needs a download first (section 9) | 3 |
| EXH | on the exhausted list | 1 |
| SEEN | its target or its data were already seen | 4 |

- **Ten programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-22).

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | start |
|---|---|---|---|---|---|---|---|---|
| 1 | **VIXTIE**: does the VIX state raise crypto's tie to Nasdaq beyond BTC_F (ETH and an alt basket daily, BTC hourly), and which state variable forecasts the tie? (the stress-cluster cap's trigger) | MEC-VIXTIE-ALT | 0.260 | 3 (+1 D) | 0.72 | 0.29 | **0.62** | 01-02 after 01:30 |
| 2 | **SPECLIQ**: where does spec A earn on the Bybit-only universe: liquid vs illiquid coins, shorts vs longs (edge-first; the server universe) | MEC-SPECA-LIQ-BY | 0.260 | 3 (+1 D) | 0.55 | 0.23 | **0.59** | 01-02 after 01:30 |
| 3 | **WKDGAP**: the Sunday and Friday realised-implied gaps in BTC D+1 options, and whether the Saturday discount follows trailing realised (what changed in 2022H2-24H1) | MEC-IEV-SUNGAP | 0.260 | 3 (+2 D) | 0.75 | 0.27 | **0.52** | 01-02 after 01:30 |
| 4 | **CLUSBR**: do spec A entries confirmed by their cluster's breadth earn more (a geometric / reflexivity view), and does a breadth-priority book beat first-come? | MEC-CLUSBR-BY | 0.260 | 2 (+1 D) | 0.29 | 0.10 | **0.37** | after SPECLIQ's D |
| 5 | **CLUSEXIT**: after a same-cluster mate stops out, is the open trade's next 72 h worse, and does exiting it pay? (BYBOOK's 'shared exit timing') | MEC-CLUS-POSTSTOP-BY | 0.260 | 2 (+1 D) | 0.29 | 0.14 | **0.26** | any free slot |
| 6 | **DRVEXT**: the card's 'driver at a 72 h extreme in our favour (a level test)' point on open spec A alt trades (a crowd-vs-rule lead) | MEC-DRVEXT-R72 | 0.200 | 1 (+1 D) | 0.20 | 0.10 | **0.19** | any free slot (OIEXH finished) |
| 7 | **MLFILT**: a purged walk-forward entry filter (logistic, LightGBM, MLP, ridge) on the Bybit-only stream, which loses on average | OVL-MLFILT-BY | 0.030 | 1 (+1 D) | 0.03 | 0.01 | **0.09** | 02:00-20:00 UTC, not beside TFMRV |
| 8 | **HOLSTRAD**: a delta-hedged short BTC D+1 straddle on NYSE holidays at real Deribit prints (HOLVRP's money case) | MON-HOLSTRAD-BTC | 0.030 | 1 (+1 D) | 0.03 | 0.01 | **0.07** | after D-TCAL-3 (~01-25) |
| 9 | **TFFDIV**: asset managers vs leveraged funds in NQ and ES TFF positioning, a direction rule with the reporting steps handled (COT positioning) | DIR-TFF-AMLF-NQ | 0.030 | 1 (+2 D) | 0.03 | 0.00 | **0.07** | any free slot |
| 10 | **LOOPHYB**: the hybrid loop-health clock as a forward audit (LOOPAW's bearing) | AUD-LOOPH-HYB-F | 0.030 | 1 (+1 D) | 0.03 | 0.01 | **0.04** | **D-LOOPH-HYB then register before 01-04 00:00** |

- **What the screen found before any test:**
  1. **The Bybit-only stream's mean is negative and nobody has asked where it earns.** BYBOOK's printed means (refused -0.11 R, admitted +0.08 R at 3 slots, -0.03 R at 10 slots) imply the stream averages about -0.1 R per trade net in 2025-26, against +0.12 .. +0.89 R on the bn stream. The stream holds **5,484 shorts / 3,887 longs IS and 1,266 / 1,109 HO** on 531 / 350 coins, and splits into **3,096 / 3,185 / 3,090 IS trades (769 / 804 / 802 HO) by tercile of the coin's trailing 30-day quote volume**; **2,794 IS trades (86 HO) are on coins whose first by1h bar is less than 180 days old** (a lower bound on youth: by1h starts 2024-12-01). No R by liquidity, side or age was ever printed. BYBOOK's bearing says 'filter, not slots'; this round gives the filters their measurements.
  2. **The VIX state is where BTCNQ2 found the tie moving, but only BTC_F's IS arm was printed.** NQ days by point-in-time VIX tercile (trailing 252 days): **2018-20 335 top / 147 bottom, E1 175 / 219, E2 20 / 293, E3 234 / 96, HO 41 / 51**. bn1h holds ETH, SOL, XRP, DOGE, ADA and BNB hourly from 2021-01-01 (52,512 rows each), so an ETH / alt-basket tie on the NQ daily clock is unseen, as is BTC's hourly beta by VIX state (NQ_F 1h 2024-08-01 ..). E2's 20 top-tercile days make E2 an arm, not a segment, under the trailing-252 rule; the 756-day rule is the pre-stated arm.
  3. **WKIEV printed Saturday's realised-implied gap but only the implied side of Sunday and Friday.** Sunday (lev -0.38 E3) and Friday (+0.10) gaps need only the day file and bn1h (ok Sundays 97 / 76 / 104, HO 24; Fridays 105 / 78 / 104, HO 24 from IDEATION-22's pilot, 2021 on). They decide whether any weekend-adjacent option line (long Sunday, short Friday) is worth a cost-gated id now that the Saturday case is closed.
  4. **'What changed' in 2022H2-24H1 is mostly seen at era level** (the realised Saturday drop deepened -0.83 -> -1.53 while implied went -0.18 -> -1.01), so the question left is timing: do options follow trailing realised weekends with a lag (learning), or price the next weeks' realised (forecasting)? That weekly lead-lag was never tabulated (MEC-IEV-WKLEARN); the step's dating against the Deribit Saturday-expiry trade share is a descriptive check (D-WKSTEP).
  5. **The card's other open-trade point is untested.** Today's card flags DOGE and ETC shorts with 'BTC within 0.5 sigma_24h of its 72h low (a level test)'. OIEXH (OI point) and FCROWD (funding point) found the card's points fire on nearly every eventual winner; the driver point is a third card point with the same open-state panel and OIEXH's calibrated lines reusable.
  6. **OSA-COTR-BTC's in-sample support may partly reflect the two TFF steps** (TFFNQ's bearing). Re-computing its statistic with the steps neutralised is an exact check (D-COTR-STEP), not a new hypothesis.
- **Recommended first three after 01-02 01:30 UTC** (section 8): **LOOPHYB** part 1 (D-LOOPH-HYB, minutes; register AUD-LOOPH-HYB-F before 01-04 00:00), **VIXTIE** (cotx, VIX, bn1h, NQ 1h; one light slot, under 1 h), **SPECLIQ** (the frozen by stream and by1h quote volume; `--mb 1000`). WKDGAP next (day file and bn1h), then CLUSBR / CLUSEXIT on the by stream, DRVEXT on OIEXH's panel code.
- **Expected yield, honestly.**
  - The 18 priors sum to **2.92** under v4. Weighted by the pilot's realistic power, they sum to **1.15** (about **0.7** after DCHK22's 0.5 haircut for joint-cell and dependence-heavy rules, read at commit time); apply META4's 1.4x single-id error to any one power, and recall that the last nine premises cut ideation powers repeatedly (REFUSED-BY 0.25 -> 0.13; OIEXH's exit 0.35 -> 0.10 -> 0.015-0.064; TSTOPBY's backstop 0.30 -> 0.06-0.49; TFFNQ 0.15 -> 0.04 HO) and that naive rules falsely passed or contradicted 7-32 % on real-noise worlds (section 1).
  - Read it as **1-3 strict supports** among the mechanical ids (the liquidity and side splits, the alt VIX tie, the Sunday gap or the post-stop R72 are the likeliest), inconclusive as the modal outcome for WKLEARN, CLUSBR and DRVEXT, and the edge ideas priced at 0.03.
  - Kinds: mechanical 10, own structural 1, overlay 4, monetisation 1, direction 1, post hoc 1 (forward audit). **A strict survival on a measurement kind is not an edge**: each licenses a universe line for the server, a cap trigger, an option-cost line, a clause or exit proposal, or a card point; the money question is its own id (the overlays, MON-HOLSTRAD-BTC, DIR-TFF-AMLF-NQ).

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across, audit 0.30, own structural 0.20 | **No replication is claimed.** The strict-survivor parents available (MEC-CLUS-JOINTSTOP-BY IS, MEC-TSTOP-R72SIGN-BY, MEC-IEV-WKND / WKTREND, OSA-NQVAR-TAG) change target, asset or statistic in every child: ETH / alts instead of BTC_F and a state instead of a day move (VIXTIE), R72 after a mate's stop instead of the co-stop rate (CLUSEXIT), Sunday / Friday gaps instead of Saturday's (WKDGAP). Each child is mechanical (0.26) or own structural (0.20). **Counter-readings disclosed:**<br>- MEC-CLUS-POSTSTOP-BY is close to BYBOOK's printed co-stop rate (a mate's stop doubles the chance of one's own stop within 24 h), so part of its answer is derivable; priced mechanical with L 0.5.<br>- OSA-VIXTIE-TRIG asks which state forecasts the tie; the VIX level's IS beta split on BTC_F was printed. Priced own structural (0.20) with L 0.5.<br>- MEC-DRVEXT-R72 is a card point like OIEXH's and FCROWD's, whose results were seen; analyst 0.30 -> 0.20.<br>- AUD-LOOPH-HYB-F is a detector designed after LOOPAW's miss and LOOPW's false episodes: an audit reading would give 0.30; priced post hoc (0.03).<br>- No trait is kept: per-coin liquidity or side effects on one regime with few trades per coin (POW). |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | OVL-SPECA-LIQBOOK-BY, OVL-CLUSBR-BOOK-BY, OVL-CLUSEXIT-BY, OVL-MLFILT-BY (overlays, 0.03); MON-HOLSTRAD-BTC (monetisation, 0.03); DIR-TFF-AMLF-NQ (direction, 0.03); AUD-LOOPH-HYB-F (post hoc, 0.03). **Edge share**: 7 of 18 ids are edge kinds, each on a question with a measured parent (the by stream's negative mean, HOLVRP's rich holiday implied, TFF positioning), priced honestly. Screened out by cost: a Sunday D+1 long straddle and a Friday D+1 short straddle (COST until D-TCAL-3 and only if WKDGAP finds a gap), options instead of stops for trend trades (COST). No 'X beyond Y' id is kept |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even in R per trade, R per day, option premium, cap triggers or monitor units |
| IP-1 uses the premise pilot's power | Every judged power is a placeholder from section 2's counts; the premise restates it with a real-noise simulation. Thin holdouts (WKDGAP HO 24 Sundays, VIXTIE's HO 41 / 51 days, HOLSTRAD 3 holidays) get an IP-1 later read if the premise's HO power is below 0.5 (section 10) |
| PS-1(d): null simulation of the registered metric with the real design | **This round's rule, as IDEATION-22's and DCHK22's bearing 4: no naive rule is proposed for a verdict, and every rule names its null families.** The premises' printed list (DCHK22's census, read at commit time, agrees): TSTOP's entry-day bootstrap 26 %; EDGE20's label swap 10-20 %; CLUSRISK's placebo 9-24 %; TSTOPX's slot randomisation 7-14 % and the two-proportion z 12.5 %; HOLOPT's weekday x month null 13 %; BTCEQ's day-cluster rule 7-8 %; MACROPC's bare DM rule 21-32 % false contradictions; TFFNQ's bare HAC 8-27 %; OIEXH's within-trade permutation 23-30 % false passes; WKIEV's relabelled-Tuesday null 7.6 % and 13-week worlds 16 %; EUHOL's pseudo-event null liberal (the fourth calendar case); TSTOPBY's single-proxy t lines on sparse-touch worlds; BYBOOK's CLUSRISK placebo and non-inferiority line. **Per programme:**<br>- **VIXTIE**: BTCNQ2's studentized shift-null (the alt z series shifted by whole weeks against the real NQ z and the real VIX state), plus a common-vol zero-beta world and a constant-beta world with the real heavy tails (the state split must give 0 there; Forbes-Rigobon: slopes, never correlations); OSA-VIXTIE-TRIG's DM lines calibrated on no-signal state variables (VIX circularly shifted by at least a year), MACROPC's lesson;<br>- **SPECLIQ**: the liquidity tercile labels (and the side labels for SIDE) re-drawn from the real cross-section on circularly shifted entry days, keeping trade clustering and heavy tails; a coin-block bootstrap as a second family; the most conservative line wins;<br>- **WKDGAP**: WKIEV's most-conservative-of-families rule (relabelled-weekday design null, week-block bootstrap, 13-week era worlds) for the gaps; for WKLEARN, phase-randomised surrogates of both weekly series and AR(1)-matched planted worlds (the trend-on-trend trap TFFNQ met); a bare HAC t is forbidden;<br>- **CLUSBR / CLUSEXIT**: CLUSRISK's widest-of-three structures with BYSTREAM's renamed-coin lesson (real clusters concentrate co-held coins), and TSTOPBY's widened design-null t lines for the overlays;<br>- **DRVEXT**: OIEXH's calibrated lines (state-time block CR1 t; placebo labels from the driver series shifted in time; raw placebo worlds as a family); within-trade permutation forbidden;<br>- **MLFILT**: the whole walk-forward pipeline re-run on labels permuted within entry-month blocks gives D's null (model selection inside the null);<br>- **HOLSTRAD**: a holiday-block bootstrap of the real P&L with pseudo-holiday worlds as a second family (never alone);<br>- **TFFDIV**: phase-randomised surrogates of the weekly positioning and return series, with the two reporting steps placed in the surrogates;<br>- **LOOPHYB**: the D-LOOPH-REPLAY history calibrates the detector (seen; it does not test) |
| PS-1 premise step (RB-1 reproduction) | VIXTIE reproduces BTCNQ2's VIX arm (0.355 / 0.222) and IS b_tail / b_body 0.234 / 0.311; SPECLIQ reproduces BYSTREAM's counts (9,371 / 2,375 trades) and BYBOOK's admitted / refused means; WKDGAP reproduces WKIEV's Sunday and Friday levs and the Saturday gap -0.63 / -0.52 / -0.07; CLUSBR / CLUSEXIT reproduce BYSTREAM's 14,222 / 3,032 same-cluster pairs and BYBOOK's 15.4 % / 7.7 %; DRVEXT reproduces `driver_block` on stored desk cards and OIEXH's state counts; MLFILT reproduces H-WS12-6's IS / HO counts on bn as a code check; HOLSTRAD reproduces HOLOPT's 61 / 3 holidays and HOLVRP's g -0.42; TFFDIV reproduces TFFNQ's two step dates on the Bitcoin rows; LOOPHYB reproduces D-LOOPH-AWAKE's missed truth run |
| PS-1 proxy rule (b) | Named proxies: bn1h perps at the NQ_F settlement hour for ETH / alts on the CME daily clock (TFFBTC's lesson: yfinance spot legs are timing noise); by1h quote volume for liquidity; the first by1h bar for listing age (a lower bound); OPTREL's OPTW2 / SVIX fits after 2026-11-13 (D-OPTFIT-SRC); Binance bn1h BTC for the driver of alt positions |
| TW-1 | Nothing is tuned on outcomes: VIX terciles on a trailing 252-day window (756-day arm), VIX / VIX3M > 1 for inversion, trailing 30-day quote volume terciles, 180 days for 'young', cluster size >= 3 and 'half of mates' for breadth, 24 h for 'after a mate's stop', the card's own DRIVER_SIG24 0.5 and 72 h window, 13-week windows for WKLEARN, a 30-day embargo for MLFILT, z156 deciles for TFFDIV (H-COTR's window), the awake / wall split at a 1 h cadence for LOOPHYB |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | No return claim among the measurement ids: `tier3a_eligible: false`. The overlays, the monetisation id and the direction id could be tier3a only after a clean holdout pass net of every cost |
| Exhausted list | EXH: option monetisation around CPI / FOMC (the holiday straddle is not on it; it waits for D-TCAL-3 on the desk's own rule) |
| Principle 1 | Nothing here reads LLM decisions. DRVEXT tests a deterministic card point on spec A's mechanical stream, not the desk's choices |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| Bybit-only spec A stream | data/research/bystream/stream.parquet (cc24e2850ee84d56; BYSTREAM 80a83ab) | 11,746 trades, entries 2025-02-08 .. 2026-12-18; **IS shorts 5,484 / longs 3,887; HO 1,266 / 1,109**; coins 531 IS / 350 HO; columns include net_r, r72, why, ts*_r (**not read**) | SPECLIQ, CLUSBR, CLUSEXIT, MLFILT |
| liquidity at entry | casclong/by1h `qv` (775 files) | trailing 30-day quote volume known before the entry day, tercile among stream coins: **IS 3,096 / 3,185 / 3,090; HO 769 / 804 / 802** (low / mid / top) | MEC-SPECA-LIQ-BY |
| listing age proxy | first by1h bar (by1h starts 2024-12-01) | **first bar < 180 days before entry: IS 2,794, HO 86** (a lower bound on youth) | SIDE arm, MLFILT feature |
| frozen clusters | data/research/clusx/clusters_by1h.json (meta + monthly rows: origin, valid_to, btc_beta, parts; 774 symbols tagged bn / unlab / labels) | present | CLUSBR, CLUSEXIT |
| VIX, VIX3M, VIX9D, VVIX | data/raw/ext/IDX_VIX_1d (1990-01-02 .. 2026-12-22), IDX_VIX3M_1d (2006-07-17 ..), VIX9D, VVIX | NQ days by trailing-252 VIX tercile (top / mid / bottom): **2018-20 335 / 274 / 147; E1 175 / 109 / 219; E2 20 / 61 / 293; E3 234 / 171 / 96; HO 41 / 30 / 51** | VIXTIE |
| NQ / BTC_F daily | cotx/raw NQ_F, BTC_F, ES_F (as IDEATION-22; roll rows dropped per BTCNQ2) | NQ days 756 / 503 / 375 / 503, HO 122 | VIXTIE, TFFDIV |
| bn1h alts | casclong/bn1h ETH, SOL, XRP, DOGE, ADA, BNB | **2021-01-01 .. 2026-12-28, 52,512 rows each** | MEC-VIXTIE-ALT |
| NQ intraday | data/raw/ext/NQ_F_1h | 2024-08-01 .. 2026-12-22, 13,737 bars (before TFSESSX QA) | MEC-VIXTIE-BTC1H |
| BTC implied variance per day | optrel/days_BTC.parquet (724e9f248ba41f96; columns day, ok, w1, rv1, ...) | ok Sundays 39 / 97 / 76 / 104, HO 24; Fridays 46 / 105 / 78 / 104, HO 24 (IDEATION-22's pilot) | WKDGAP |
| BTC option history | data/research/options (83 monthly trade files, 2020-01 ..) | names only; **no file opened**; read-only use in D-WKSTEP (Saturday-expiry trade share) and HOLSTRAD (prints on holiday D+1 expiries) | D-WKSTEP, HOLSTRAD |
| EDGE20 bn stream and OIEXH's panel | EDGE20's frozen stream (7b0d5a1), OIEXH's open-state code (211a5f6) | closed trades 560 / 469 / 790 / 131; open states per era as OIEXH's premise | DRVEXT |
| CFTC TFF | data/raw/cftc/gpe5-46if (b9ed3da40d4de01e) | **NASDAQ-100 (MINI) 817 rows, E-MINI S&P 500 817, Bitcoin 455, NASDAQ MINI 255, E-MINI S&P 500 (new name) 255** | TFFDIV, D-COTR-STEP |
| desk cards, loop logs, System event log | research/desk/<date>/<hhmm>/ (challenge.md), live_nn logs, the 130-day event log | D-LOOPH-REPLAY 848 slots; D-LOOPH-AWAKE's miss (optx_fwd across the 39 h hibernation) | LOOPHYB, DRVEXT RB-1 |
| spot BTC ETF flows, stablecoin supply, ETH option history before 2024-11 | none | - | DATA (section 9) |

## 3. Method

- **Generation.** Six directions, each walked against the data on disk, the done list, the programmes running at the screen (OIEXH, finished during it; DCHK22; TFMRV queued) and the exhausted list:
  1. follow-ups the reports name: a VIX- or variance-state trigger (BTCNQ2); filters rather than slots on the Bybit-only stream (BYBOOK); shared exit timing among cluster mates (BYBOOK); Bybit-only joint stops and exit timing (TSTOPBY, BYBOOK); what changed in the Saturday discount (WKIEV); the UK-only holiday lead (EUHOL); the two TFF steps (TFFNQ); a hybrid loop-health clock (LOOPAW); ETF flows for reflexivity (TFFNQ; DATA);
  2. the user's standing priorities: trend (where spec A earns; entry filters; exits on a mate's stop) and options (Sunday / Friday gaps; the holiday straddle's money case at real prints); edge-first, capital-agnostic research (the server universe by liquidity and side); COT positioning (AM vs LF in NQ / ES); reflexivity / geometric views (cluster breadth as a shared narrative); many model families with assumption checks (MLFILT);
  3. desk numbers a pending decision would change (the stress-cluster cap's trigger, the server universe, the cluster clause, the card's open-trade points, the weekend option lines);
  4. crowd-vs-rule leads from the desk (the card's 'level test' on DOGE and ETC shorts, 01-02 00:39);
  5. data on disk that earlier rounds missed (by1h quote volume and side on the by stream; bn1h alts against NQ by VIX state; Sunday / Friday realised);
  6. honest edge ideas priced at analyst / 3.
- **Screens, in order:** a decision uses the answer; novelty (registry, pending, ledger, rounds 1-22, the running programmes); the exhausted list; data actually on disk (pilot); power from pilot counts; seen data (every candidate checked against printed numbers, including numbers derivable by arithmetic from printed ones, section 5); cost break-even; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-22.
- **Realistic power** from the pilot's counts and real noise already measured: by-stream net R per trade with sd about 2.5 R (TSTOPBY's winners average 5.3 R, losers about -1 R) and a x2 design effect for concurrent trades; betas with BTCNQ2's studentized widths (x 1.5 on Gaussian SEs); option gaps with WKIEV's per-era dispersion (Saturday gap E3 -0.07 at p 0.23 implies an SE near 0.1); R72 contrasts with OIEXH's calibrated lines (about +-1.9 t, power 0.66 at -0.20 R72 jointly); overlays with TSTOPBY's widened lines; effects shrunk by a third (META3); joint power = product over segments.
- **Statistics (house rules):** log returns, vol-standardised; betas on z-scores with studentized shift-null lines; log ratios against design nulls; R contrasts with state-time block CR1 t against calibrated lines; paired overlay differences with widened design-null t; QLIKE / MSE with calibrated DM; weekly regressions in changes with surrogate-sized HAC; Holm within a programme; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading.
- **Segments.** IS / HO split at 2026-07-01. VIXTIE: ETH / alts E1 2021-22, E3 2024H2-26H1 (E2 an arm under trailing-252 terciles), BTC_F 2018-26 for OSA-VIXTIE-TRIG, 1h 2024-08 .. 2026-06; SPECLIQ, CLUSBR, CLUSEXIT, MLFILT: entries 2025-02 .. 2026-06 (one regime) and HO; WKDGAP: 2021-22, 2023-24H1, 2024H2-26H1 (realised needs bn1h); DRVEXT: 2023-24H1 and 2024H2-26H1 (2021-22 an arm, as OIEXH); HOLSTRAD: 2020-26H1 holidays; TFFDIV: 2010-2018, 2019-2022, 2023-26H1 weekly; LOOPHYB: 2027-01-04 .. 03-31.

## 4. What is on disk, what is closed, what is left

| direction | on disk | closed (DUP / done / running / exhausted) | left, and its form here |
|---|---|---|---|
| **crypto-equity tie and the cap trigger** | cotx daily, VIX family, bn1h alts, NQ 1h | session beta (BTCEQ), shock tie (BTCNQ2 TAILBETA, inconclusive), NQ-variance tag (OSA-NQVAR-TAG), BTC_F VIX arm (seen), positioning key (TFFNQ) | **MEC-VIXTIE-ALT**, **OSA-VIXTIE-TRIG**, **MEC-VIXTIE-BTC1H** |
| **where spec A earns (server universe)** | by stream, by1h qv | 72 h stops and backstop (TSTOPBY), refused vs admitted (BYBOOK), H-WS12-6 on bn | **MEC-SPECA-LIQ-BY**, **MEC-SPECA-SIDE-BY**, **OVL-SPECA-LIQBOOK-BY**, **OVL-MLFILT-BY** |
| **clusters beyond the clause** | by stream, clusx partitions | co-stops (BYBOOK, CLUSRISK), residual correlation (CLUSX), the book tail (OSA-CLUSRISK-BOOK) | **MEC-CLUSBR-BY**, **OVL-CLUSBR-BOOK-BY**, **MEC-CLUS-POSTSTOP-BY**, **OVL-CLUSEXIT-BY** |
| **weekend calendar in BTC options** | optrel w1, bn1h, option trade files | Saturday level, trend, holiday contrast and Saturday gap (WKIEV), holidays (HOLOPT), 7-day weekend VRP (H-W7), Saturday gold option day (H-GX-11) | **MEC-IEV-SUNGAP**, **MEC-IEV-FRIGAP**, **MEC-IEV-WKLEARN**; D-WKSTEP |
| **option money cases** | option trade files (real prints) | event straddles (EXH), weekend straddles (H-OPT1-3), trend-conditional book (H-OPTX-5), weekly short straddle (H-VOLS-2) | **MON-HOLSTRAD-BTC** (after D-TCAL-3) |
| **crowd vs rule (card points)** | EDGE20 stream, OIEXH's panel, card code | funding point (FCROWD), OI point (OIEXH), the whole card forward (H-CH3D-1 / 2) | **MEC-DRVEXT-R72** |
| **COT positioning** | TFF NQ / ES / Bitcoin | basis footprint and crowding semivariance (TFFBTC), share vs beta (TFFNQ), speculator books (H-COTX), HAR-RS residual on |z156| (H-COTR-1) | **DIR-TFF-AMLF-NQ**; D-COTR-STEP |
| **desk loop hygiene** | snapshots, logs, event log | AUD-LOOPH-F, -EV-F, -AWAKE-F (registered) | **AUD-LOOPH-HYB-F**; D-LOOPH-HYB |

## 5. Screening results

- **D (12):** section 7.
- **VAR (12):**
  1. ETH Sunday and Friday gaps (ethopt, one regime) (MEC-IEV-SUNGAP, -FRIGAP);
  2. the Monday D+1 row (Mon 08:00 -> Tue 08:00; the week's first full session) (MEC-IEV-SUNGAP);
  3. the Saturday gap by half-year as WKLEARN's descriptive companion (MEC-IEV-WKLEARN);
  4. VIX / VIX3M > 1 (inversion) as the state (OSA-VIXTIE-TRIG);
  5. VVIX and VIX9D / VIX as states (OSA-VIXTIE-TRIG);
  6. 756-day trailing terciles (E2 gets 20 top days on the 252-day rule) (MEC-VIXTIE-ALT);
  7. listing age < 180 days and basket-hedged R (MEC-SPECA-SIDE-BY);
  8. 5- and 10-slot liquidity books (OVL-SPECA-LIQBOOK-BY);
  9. labelled Bybit coins and the bn stream with bn1h clusters (MEC-CLUSBR-BY);
  10. the card's 'spec A for us ..., fading' point and the by-stream version of the driver point (MEC-DRVEXT-R72);
  11. LightGBM, a 1-hidden-layer MLP and a ridge linear-probability model as model families (OVL-MLFILT-BY);
  12. ES instead of NQ TFF; leveraged funds alone (DIR-TFF-AMLF-NQ).
- **DUP (12):** CME FX carry (H-COMPA-05 / 06); futures carry from term structure and rolls (FUTCARRY, 12-30); a trend-conditional option book (H-OPTX-5); a LightGBM meta-label filter on bn trend trades (H-WS12-6: IS contradicts, HO supports); residual momentum (H-PAN1, H-RELX-8); multi-asset TSMOM on TradFi underlyings (H-PAPERX-1 / 2); carry inside trend and funding carry (H-TR-16, H-C1, H-WS08-17); the OI 'exhausting' point on Bybit-only coins (OIEXH done; MEC-OIEXH-R72-L reads the 2027 Bybit stream); conditional stops and the backstop on by (TSTOPBY done); TFF share vs beta and leveraged short share vs basis (TFFNQ, TFFBTC and their -L reads); a transformer vs panel HAR for young coins (TFMRV, queued); speculator positioning reversals on COT futures (H-COTX-2 / 6).
- **LOW (3):** BTC_F's tail beta split by VIX (TAILBETA null plus the printed VIX arm answer it together); BTC's Asian vs European Globex beta (IDEATION-22 LOW, unchanged); UK holidays in GBP futures' variance (true by construction, no crypto decision).
- **COST (3):** a Sunday D+1 long straddle and a Friday D+1 short straddle (the half-spread model failed D-TCAL-2; only after D-TCAL-3 and only if WKDGAP finds a gap); options instead of stops for spec A trades (premium plus half-spread per trade against a 2.06 R cost per cut winner is unmeasurable until D-TCAL-3).
- **POW (4):** the UK-only holiday lead on pre-2021 BTC-USD daily ranges (about 12 UK-only days 2015-20; the 2027 read MEC-EUHOL-CRY-L already carries the lead); a cluster clause's book tail on by at 3 slots (it binds 18 times, BYBOOK); a listing-decay short book on Bybit-only coins (by4h starts 2024-12, listing dates before it unknown; the SIDE arm covers what can be said); joint stops across crypto and stock perps (a handful of stock-perp trades).
- **DATA (3):** spot BTC ETF daily flows against BTC's beta to NQ (TFFNQ's recommended reflexivity test); stablecoin supply (a reflexivity series); ETH option history before 2024-11 (the Saturday step on ETH, which would separate a BTC-specific change from a market-wide one).
- **EXH (1):** BTC / ETH event straddles (option monetisation around CPI / FOMC).
- **SEEN (4):**
  - **BTC_F's beta by VIX tercile** (BTCNQ2 printed 0.355 vs 0.222 IS): not re-proposed on BTC_F; moved to ETH / alts daily and BTC hourly (MEC-VIXTIE-ALT, -BTC1H), whose state splits were never printed; the trigger comparison is priced with L 0.5.
  - **'Skip arrivals after a long full spell'** as a by-stream filter: BYBOOK's arm printed that they look worst; not proposed (it would be a post hoc re-test on the same trades).
  - **The Saturday realised-implied gap** (WKIEV printed it by era): not proposed; its Sunday and Friday twins are unseen (MEC-IEV-SUNGAP, -FRIGAP).
  - **Dating the Saturday step by half-year** (WKIEV printed the half-year means): only a descriptive break-dating check remains (D-WKSTEP), no prior.
- **Checked against printed numbers (the ideation-missed-seen-numbers lesson):** MEC-SPECA-LIQ-BY / SIDE-BY: BYBOOK printed admitted / refused means and TSTOPBY printed l - w, DEEP, BACKSTOP and winners' shares; no split by liquidity, side or age; BYBOOK's 'stream mean about -0.1 R' is arithmetic on printed numbers and is stated as seen. MEC-VIXTIE-ALT / BTC1H: BTCNQ2 printed BTC_F's VIX arm and the 1h tail beta by session; no ETH / alt tie and no hourly VIX split. MEC-IEV-SUNGAP / FRIGAP: WKIEV printed Sunday and Friday implied levs only; no realised for those windows. MEC-IEV-WKLEARN: era means of implied and realised Saturday ratios are printed (their co-movement at era level is seen); no weekly lead-lag. MEC-CLUSBR-BY: no table conditions R on cluster breadth. MEC-CLUS-POSTSTOP-BY: the co-stop rate is printed (L 0.5). MEC-DRVEXT-R72: no table splits open states by the driver point (OIEXH's and FCROWD's points are different, seen). MON-HOLSTRAD-BTC: HOLVRP's g -0.42 is printed (the money id's direction is implied by it; monetisation is its own hypothesis). DIR-TFF-AMLF-NQ: no table relates AM vs LF divergence to NQ returns; TFFNQ's NQ TFF arm was a placebo for the Bitcoin share, not a return test.

## 6. Full specifications, top 18 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime | start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MEC-VIXTIE-ALT | VIXTIE | mechanical | 0.260 | 1.5 | 0.9 | 1 | 0.371 | 0.40 | yes (E1, E3; E2 an arm) | 01-02 after 01:30 |
| 2 | MEC-SPECA-LIQ-BY | SPECLIQ | mechanical | 0.260 | 1.5 | 0.9 | 1 | 0.371 | 0.35 | no (2025-02 .. 2026-06, one regime) | 01-02 after 01:30 |
| 3 | MEC-SPECA-SIDE-BY | SPECLIQ | mechanical | 0.260 | 1.5 | 0.9 | 1 | 0.371 | 0.50 | no (one regime) | 01-02 after 01:30 |
| 4 | MEC-CLUSBR-BY | CLUSBR | mechanical | 0.260 | 1.5 | 0.8 | 1 | 0.332 | 0.35 | no (one regime) | after D-CLUSBR-P |
| 5 | MEC-IEV-SUNGAP | WKDGAP | mechanical | 0.260 | 1 | 0.95 | 1 | 0.267 | 0.45 | yes (3 IS periods) | 01-02 after 01:30 |
| 6 | MEC-IEV-FRIGAP | WKDGAP | mechanical | 0.260 | 1 | 0.95 | 1 | 0.267 | 0.40 | yes (3 IS periods) | 01-02 after 01:30 |
| 7 | OSA-VIXTIE-TRIG | VIXTIE | own structural vs alternative | 0.200 | 1.5 | 0.85 | 0.5 | 0.265 | 0.30 | yes (2018-26 rolling origins) | 01-02 after 01:30 |
| 8 | MEC-VIXTIE-BTC1H | VIXTIE | mechanical | 0.260 | 1 | 0.85 | 1 | 0.241 | 0.50 | no (2024-08 .. 2026-06) | 01-02 after 01:30 |
| 9 | MEC-IEV-WKLEARN | WKDGAP | mechanical | 0.233 | 1 | 0.9 | 1 | 0.230 | 0.20 | yes (2021-26H1 weekly) | 01-02 after 01:30 |
| 10 | MEC-CLUS-POSTSTOP-BY | CLUSEXIT | mechanical | 0.260 | 1 | 0.8 | 0.5 | 0.218 | 0.50 | no (one regime) | any free slot |
| 11 | MEC-DRVEXT-R72 | DRVEXT | mechanical | 0.200 | 1 | 0.85 | 1 | 0.190 | 0.50 | yes (2 IS eras; E1 an arm) | any free slot |
| 12 | OVL-CLUSEXIT-BY | CLUSEXIT | overlay | 0.030 | 3 | 0.8 | 1 | 0.092 | 0.15 | no (one regime) | any free slot |
| 13 | OVL-MLFILT-BY | MLFILT | overlay | 0.030 | 3 | 0.75 | 1 | 0.088 | 0.25 | no (one regime) | 02:00-20:00 UTC |
| 14 | MON-HOLSTRAD-BTC | HOLSTRAD | monetisation | 0.030 | 3 | 0.6 | 1 | 0.074 | 0.20 | yes (4 IS periods) | after D-TCAL-3 (~01-25) |
| 15 | OVL-CLUSBR-BOOK-BY | CLUSBR | overlay | 0.030 | 2 | 0.8 | 1 | 0.068 | 0.15 | no (one regime) | after D-CLUSBR-P |
| 16 | OVL-SPECA-LIQBOOK-BY | SPECLIQ | overlay | 0.030 | 2 | 0.8 | 1 | 0.068 | 0.15 | no (one regime) | 01-02 after 01:30 |
| 17 | DIR-TFF-AMLF-NQ | TFFDIV | direction | 0.030 | 2 | 0.8 | 1 | 0.068 | 0.15 | yes (3 IS periods, 2010-26) | any free slot |
| 18 | AUD-LOOPH-HYB-F | LOOPHYB | post hoc re-test (forward audit) | 0.030 | 1.5 | 0.7 | 0.5 | 0.042 | 0.40 | no (2027-01 .. 03) | **register before 2027-01-04 00:00 UTC**; read 2027-04-07 |

Analyst priors are in the CSV (`analyst_prior`). Families are registry labels mapped by research/ledger/trials.yaml (each premise checks with `ledger.family_of`): VIXTIE takes BTCNQ2's (DESKAUD -> FORECAST); SPECLIQ, CLUSBR and CLUSEXIT take BYBOOK's for the measurements (CLUSRISK's label for the cluster ids, DESKAUD -> FORECAST for the liquidity / side ids) and TSTOPBY's for the overlays (TRISK -> TREND_OVERLAY); WKDGAP and HOLSTRAD take WKIEV's / HOLOPT's (O6FOMC -> OPTIONS); DRVEXT takes OIEXH's; MLFILT takes H-WS12-6's label; TFFDIV takes TFFBTC's / H-COTR's; LOOPHYB takes LOOPH's (DESKAUD). Do not write FORECAST as a registry label. D-ids are descriptive (DESKAUD, no trial count). **Cross-regime** means two or more IS eras, or a 2027 read of a quantity first measured in 2026 or earlier.

---

### 1. MEC-VIXTIE-ALT (VIXTIE primary): does the VIX state raise ETH's and the alts' tie to Nasdaq?

- **Claim.** Daily on the CME clock (NQ_F daily settlement; the crypto leg is the bn1h close at the same hour, roll rows dropped per BTCNQ2), z = log return / its trailing 60-day sd for ETH, for an equal-weight basket of SOL, XRP, DOGE, ADA, BNB, and for NQ_F. State = VIX's close the prior day in its trailing 252-day top or bottom tercile (point in time). beta_top, beta_bot = OLS slopes of the crypto z on NQ z within each state. **H1: beta_top - beta_bot > 0 for ETH above the most conservative studentized line pooled over E1 and E3 (2021-22: 175 / 219 days; 2024H2-26H1: 234 / 96), with neither era below its null q05; the basket agreeing in sign.** Contradicts iff the pooled ETH difference is below the null's q05 (the tie is weaker in stress). HO reported (41 / 51 days).
- **Why.** BTCNQ2: the tie does not grow on NQ's big days, but BTC_F's beta is higher when VIX is high (0.355 vs 0.222, an arm). If that is a crypto-wide state effect, a stress-cluster cap between crypto and stock perps keys on the VIX state for every crypto leg; if it is BTC-only (CME institutional holders), the trigger is BTC's alone and alts stay in their own group.
- **Forbes-Rigobon.** Slopes on z-scores, never correlations; the common-vol zero-beta world and the constant-beta world with real heavy tails must give 0.
- **Comparator.** btcnq2 frozen clocks, roll-row rule and studentized lines; cryeq QA.
- **Data.** cotx/raw NQ_F; IDX_VIX_1d; casclong/bn1h ETH, SOL, XRP, DOGE, ADA, BNB (2021-01-01 ..).
- **Arms.** 756-day terciles (E2 then has enough top days); ES instead of NQ; down vs up NQ days within each state; BTC on bn1h at the same clock (a venue check of BTCNQ2's arm, labelled seen).
- **Seen.** BTC_F's VIX arm. ETH and alts never split by state.
- **PS-1(d).** Alt z shifted by whole weeks against the real NQ z and VIX state; the two planted worlds; most conservative line.
- **Prior.** Analyst 0.55 (alts carry more beta to risk appetite, and stress states synchronise leverage; but ETH's equity tie is weaker and noisier than BTC_F's) -> 0.367, capped **0.260**.
- **Realistic power.** Per-state beta SE about 0.06-0.09 after the 1.5x tail factor; BTC_F's printed gap 0.13 shrunk to 0.09 is found at about **0.40** pooled; each era alone is weaker (E3 has 96 bottom days).
- **Cost break-even.** None; it sets a cap trigger.
- **Decision changed.** The trigger of a crypto / stock-perp stress-cluster cap (user; at-risk): VIX state for all crypto legs vs BTC only vs scaling to realised variance alone (BTCNQ2's default).
- **Null teaches.** The VIX-state tie is BTC_F's (institutional holders), not crypto's; alts need no equity-state clause.

### 2. MEC-SPECA-LIQ-BY (SPECLIQ primary): does spec A earn more on liquid Bybit-only coins?

- **Claim.** On BYSTREAM's frozen stream (entries 2025-02 .. 2026-06; HO 2026-07 .. 12-18), each trade's coin is ranked by its trailing 30-day by1h quote volume known before the entry day among the stream's coins. **H1: mean net R per trade (top tercile) - (bottom tercile) > 0 above the most conservative line (tercile labels re-drawn on circularly shifted entry days; coin-block bootstrap), IS 3,090 vs 3,096 trades.** Contradicts iff below the null's q05 (illiquid coins earn more: the trend premium lives in the thin tail). HO reported (802 vs 769).
- **Why.** Edge-first, capital-agnostic: the server would trade a universe. The by stream loses on average (about -0.1 R per trade, arithmetic on BYBOOK's printed means) while bn's universe L earns; if the difference is liquidity (costs and stop slippage scale with thinness; TSTOPBY's cut-winner cost suggests fat right tails survive), the server universe is 'Bybit coins above a volume floor'; if not, the Bybit-only universe is simply worse.
- **Comparator.** BYSTREAM's frozen net R (costs as captrue / tstop); by1h qv.
- **Arms.** Continuous slope of net R on the rank; gross R (costs removed) to split cost from signal; quintiles; the entry-hour quote volume.
- **PS-1(d).** The two null families on the real stream with planted slopes of +0.1 and +0.2 R per tercile step.
- **Prior.** Analyst 0.50 -> 0.333, capped **0.260**. **Realistic power 0.35** (SE of the difference about 0.13 R with the x2 design effect; a shrunk 0.2 R is borderline).
- **Cost break-even.** The statistic is net of the stream's cost model; the gross arm says how much of any gap is costs.
- **Decision changed.** The server universe's liquidity floor and whether Bybit-only coins enter it at all (user; risk limits stay hard). **Null teaches.** Liquidity is not why the Bybit-only stream loses; look at age, side or the signal's fit to young coins.

### 3. MEC-SPECA-SIDE-BY (SPECLIQ): do spec A's shorts beat its longs on Bybit-only coins, beyond the basket's drift?

- **Claim.** Same stream. hR = net R minus the equal-weight by-basket's log move over the trade's own holding window, signed by side and divided by the trade's stop distance (basket-hedged R). **H1: mean hR(shorts) - mean hR(longs) > 0 above the most conservative line (side labels re-drawn within entry-week blocks; coin-block bootstrap), IS 5,484 shorts vs 3,887 longs.** Contradicts iff below q05. Raw net R by side reported (the money reading, confounded by the regime's drift).
- **Why.** Young Bybit listings bleed (unlocks, emission, fading attention): if spec A's edge on this universe is its shorts, a server book on Bybit-only coins is short-side; if sides are equal after hedging, the raw difference is the 2025-26 alt drift and says nothing for 2027.
- **Arms.** Coins with a first by1h bar < 180 days before entry (2,794 IS trades); liquidity terciles crossed with side; raw net R.
- **Prior.** Analyst 0.50 -> 0.333, capped **0.260**. **Realistic power 0.50** (hedging removes the common drift's noise; SE about 0.10 R).
- **Decision changed.** Whether a Bybit-only server book trades both sides or shorts only (user). **Null teaches.** Spec A's side asymmetry on young coins is the market's drift, not a property of the rule.

### 4. MEC-CLUSBR-BY (CLUSBR primary): do breadth-confirmed entries earn more?

- **Claim.** For each by-stream entry on a coin in a CLUSX frozen by1h cluster of size >= 3 known at entry, breadth B = share of the coin's cluster mates whose trailing 30-day log return has the trade's sign (as of the entry close). **H1: mean net R (B >= 0.5) - mean net R (B < 0.5) > 0 above CLUSRISK's widest-of-three structure line (renamed coins, budget-matched random partitions, same-size random partitions, with BYSTREAM's co-held-coin structure kept).** Contradicts iff below q05 (isolated moves earn more: idiosyncratic trends are cleaner). HO reported.
- **Why.** A geometric / reflexive reading: a move shared by a cluster is a narrative with holders and flows behind it and persists; an isolated move is noise or one-off news. CLUSX found clusters carry shared risk among unlabelled coins; whether they carry shared *trend* is unmeasured. It is also the filter BYBOOK asked for.
- **Arms.** Labelled coins; the bn stream with bn1h clusters (universe L, 4 eras); B as a continuous regressor; breadth of mates' spec A signals instead of returns.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.260**. **Realistic power 0.35** (placeholder; D-CLUSBR-P counts trades in clusters of size >= 3 and the B split).
- **Decision changed.** Whether spec A's candidate ranking (for a larger or server book) uses cluster breadth (user / desk). **Null teaches.** Cluster co-movement is risk, not trend information; use clusters only in the same-bet clause.

### 5. MEC-IEV-SUNGAP (WKDGAP primary): is Sunday's D+1 option priced rich or cheap against Sunday's realised?

- **Claim.** g_sun = [ln RV_08(Sunday) - ln w1(Sunday)] - mean over matched [ln RV_08 - ln w1], RV_08 = realised variance over Sun 08:00 -> Mon 08:00 UTC from bn1h (the window includes the CME reopen and Asia's Monday open), matched = WKIEV's Tuesday-Thursday rule. **H1: pooled g_sun (2021-22, 2023-24H1, 2024H2-26H1; 97 / 76 / 104 Sundays) < 0 below the most conservative line (options over-price Sunday relative to midweek), no period above its q95.** Contradicts iff pooled g_sun > q95 (Sunday under-priced). HO reported (24).
- **Why.** WKIEV closed the Saturday case (gap -0.07 in E3). Sunday's implied discount peaked in 2023-24H1 (-0.61) and eased (-0.38); whether its realised followed decides whether any weekend-adjacent option line survives (a long Sunday D+1 if cheap) and completes the weekend option-cost line.
- **Arms.** The Monday row; ETH Sundays (one regime); Sunday windows split at the CME reopen (realised before and after 22:00 / 23:00 UTC).
- **Seen.** Sunday's implied levs (WKIEV). Realised never printed for Sunday windows.
- **Prior.** Analyst 0.40 -> 0.267, capped **0.260**. **Realistic power 0.45** (pooled SE about 0.06; direction uncertain).
- **Cost break-even.** The money id (Sunday long or short D+1) is COST until D-TCAL-3; a gap below about -0.3 or above +0.3 in log variance is the size a straddle could carry over a modelled half-spread.
- **Decision changed.** The Sunday option-cost line (desk); whether a Sunday D+1 id is written after D-TCAL-3 (user). **Null teaches.** Sunday is priced in line with its realised; the weekend option case is closed on both days.

### 6. MEC-IEV-FRIGAP (WKDGAP): is Friday's D+1 option rich against Friday's realised?

- **Claim.** g_fri as item 5 for Fri 08:00 -> Sat 08:00, NFP / CPI / FOMC Fridays excluded (and from matched). **H1: pooled g_fri < 0 below the most conservative line (Friday's implied premium over midweek, +0.03 .. +0.10, exceeds its realised one), no period above q95.** Contradicts iff pooled g_fri > q95. HO reported.
- **Why.** Friday's window holds the US session and the start of the weekend's quiet. If options price Friday at or above midweek while Friday night realises the weekend start, a Friday short D+1 is the calendar trade left (COST-gated).
- **Prior.** Analyst 0.45 -> 0.30, capped **0.260**. **Realistic power 0.40.** **Decision changed.** The Friday option-cost line (desk); whether a Friday short D+1 id is written after D-TCAL-3 (user). **Null teaches.** Friday's small premium is fair; the calendar is priced day by day.

### 7. OSA-VIXTIE-TRIG (VIXTIE): which state forecasts BTC's tie to Nasdaq?

- **Claim.** On BTC_F and NQ_F daily z (2018-26; roll rows dropped), at monthly origins from 2020-01 (expanding fit), forecast the next 20 days' realised beta with (A) a regression on VIX's trailing tercile state (the house candidate, from BTCNQ2's arm) and (B) a regression on NQ's trailing 20-day realised variance (the alternative BTCNQ2's bearing defaults to). **H1: MSE(A) < MSE(B) with the DM statistic beyond its no-signal line (DM computed with VIX circularly shifted by at least a year as the null regressor), IS; HO sign agreeing.** Contradicts iff DM is below the no-signal q05 (NQ variance wins).
- **Why.** The cap's trigger must be a state the desk can read point in time. VIX is cheap and forward-looking; NQ realised variance is what BTCNQ2 said the cap should scale with.
- **Arms.** VIX / VIX3M > 1 (inversion); VVIX; VIX9D / VIX; BTC's own realised variance; a constant (both must beat it).
- **Seen.** The IS VIX split on BTC_F (L 0.5).
- **Prior.** Analyst 0.35 -> 0.233, capped **0.200**. **Realistic power 0.30** (about 80 monthly origins of overlapping 20-day betas; DM calibrated). **Decision changed.** Which state variable triggers a stress-cluster cap (user). **Null teaches.** NQ's own realised variance is the trigger; VIX adds nothing for crypto.

### 8. MEC-VIXTIE-BTC1H (VIXTIE): is BTC's hourly beta to NQ higher in high-VIX states?

- **Claim.** On BTCEQ's QA'd 1h pairs (bn1h BTCUSDT vs NQ_F 1h, 2024-08 .. 2026-06), hourly z on a trailing 60-day hour-of-week sd; state = prior day's VIX tercile. **H1: beta_top - beta_bot > 0 above the studentized shift-null line, in cash and Globex hours pooled, neither session below its q05.** Contradicts iff below q05. HO reported.
- **Why.** The cap acts hourly; a daily state split may come from overnight gaps. Unseen (BTCNQ2's 1h arms split by session only).
- **Prior.** Analyst 0.50 -> 0.333, capped **0.260**. **Realistic power 0.50** (about 9,000 QA'd hours; hourly betas are small, so the planted effect is 0.05). **Decision changed.** Whether an hourly cap trigger uses the VIX state (user). **Null teaches.** The daily state effect is an overnight / close-to-close artefact; hourly co-moves are state-free.

### 9. MEC-IEV-WKLEARN (WKDGAP): do options learn the weekend from trailing realised?

- **Claim.** Weekly from 2021, y = lev_sat(w); xb = mean Saturday realised log ratio (RV_08 Saturday vs matched) over weeks w-13 .. w-1; xf = the same over w+1 .. w+13. **H1: b_back > b_fwd in y = a + b_back xb + b_fwd xf, above the phase-randomised-surrogate line (both series' autocorrelation kept), with b_back > 0.** Contradicts iff b_fwd - b_back is above its q95 (options anticipate, not follow).
- **Why.** The Saturday discount stepped over 2022H2-24H1 while the realised drop deepened. If dealers price last quarter's weekends, the discount lags the realised regime, and a future weekend-regime change (e.g., spot ETF hours, CME 24/7) leaves a window where the Saturday D+1 is mispriced; if they anticipate, no such window.
- **Seen.** Era means of both series (their co-movement at era level).
- **Prior.** Analyst 0.35 -> **0.233**. **Realistic power 0.20** (collinear regressors; about 280 weeks, about 20 independent quarters). **Decision changed.** Whether a regime-change trigger for weekend option lines is written (desk). **Null teaches.** Options anticipate or match the weekend regime; no lag to harvest.

### 10. MEC-CLUS-POSTSTOP-BY (CLUSEXIT primary): is an open trade worse after a same-cluster mate stops out?

- **Claim.** On the by stream, for every open trade (>= 24 h old) at the 4h close following a stop exit of a same-direction trade on a coin in the same CLUSX 'unlab' cluster (known at the later entry), R72 as H-CH3D-1's unit. **H1: mean R72 (after a same-cluster stop) - mean R72 (after a placebo-cluster mate's stop, CLUSRISK's structures) < 0 below the calibrated line (state-time block CR1 t; OIEXH's construction).** Contradicts iff above q95. HO reported.
- **Why.** BYBOOK: co-stops double among unlabelled cluster mates, 'much is shared exit timing'. Whether the mate's stop is news for the survivor's next 72 h is what an exit rule would use.
- **Seen.** The co-stop rate (part of the answer: the survivor's own stop within 24 h is twice as likely). L 0.5.
- **Prior.** Analyst 0.55 -> 0.367, capped **0.260**. **Realistic power 0.50** (placeholder; D-CLUSEXIT-P counts the post-stop states). **Decision changed.** Whether a cluster-mate stop is a card point or an exit rule on Bybit-only coins (desk / user). **Null teaches.** The mate's stop is a coincident shock, not information about the survivor's next days.

### 11. MEC-DRVEXT-R72 (DRVEXT primary): is an open alt trade worse when BTC sits at its 72 h extreme in the trade's favour?

- **Claim.** On EDGE20's frozen bn stream, at every 4h close of an open spec A position >= 24 h old on a coin other than BTC, the card's driver point (challenge3d.v1 `driver_block`: BTC within DRIVER_SIG24 = 0.5 sigma_24h of its 72h low for a short, high for a long) replicated point in time from bn1h. **H1: mean R72 (point on) - mean R72 (point off) < 0 below OIEXH's calibrated lines in 2023-24H1 and 2024H2-26H1; 2021-22 an arm.** Contradicts iff above q95 in an era (trades continue after BTC's level test). HO reported.
- **Why.** Crowd-vs-rule lead: the card flags 'a level test' on open alt shorts (DOGE, ETC today), expecting BTC to bounce; the rule ignores BTC's levels. FCROWD and OIEXH found the card's funding and OI points fire on nearly every eventual winner and carry no R72 information; the driver point may behave the same, or it may not (a level test is about the driver, not the coin's crowd).
- **Seen.** OIEXH's and FCROWD's results (the analyst prior fell 0.35 -> 0.30).
- **PS-1(d).** OIEXH's families (placebo labels from BTC's series shifted in time; raw placebo worlds); never within-trade permutation.
- **Prior.** Analyst 0.30 -> **0.200**. **Realistic power 0.50** (OIEXH's joint IS power 0.66 at -0.20 R72; the point fires on more states than 'exhausting'). **Decision changed.** Whether the card keeps the level-test point in its open-trade verdict (desk; a challenge version change). **Null teaches.** The third card point in a row that is noise for spec A's next 72 h; the card's open-trade verdict should drop its crowd and level points for spec A.

### 12. OVL-CLUSEXIT-BY (CLUSEXIT): exit when a cluster mate stops out

- **Claim.** Identical by-stream entries; exit an open trade at the 4h close after a same-direction same-cluster mate's stop exit; D = mean net R per trade (overlay) - (signal exit), over all trades. **H1: D > 0 above TSTOPBY's widened design-null t line.** Contradicts iff below the lower line.
- **Prior.** Analyst 0.20 (TSTOPBY: cutting a winner costs 2.06 R; a stop-triggered exit cuts some) -> 0.067, capped **0.030**. **Realistic power 0.15.** **Cost break-even.** The exit costs one taker leg plus slippage; D must exceed about 0.02 R per affected trade. **Decision changed.** A cluster exit rule on Bybit-only coins (user; Rust). **Null teaches.** As TSTOPX / TSTOPBY: information without money.

### 13. OVL-MLFILT-BY (MLFILT): a purged walk-forward entry filter on a losing stream

- **Claim.** On the by stream, at monthly walk-forward origins (30-day purge and embargo), a logistic regression (L2, standardised features) predicts P(net R > 0) from features known at entry: spec A signal strength, sigma, stop distance, trailing 30-day quote volume rank, age proxy, side, cluster breadth B, BTC's 4h trend state, the coin's 30-day BTC beta. The book takes trades with predicted probability above the training median. **H1: D = mean net R per trade (kept) - (all candidates) > 0 above the null of the whole pipeline re-run on labels permuted within entry-month blocks, IS; HO sign agreeing.** Contradicts iff D is below that null's q05.
- **Model families (arms) and checks.** LightGBM (depth 3, 200 trees), a 1-hidden-layer MLP (16 units), a ridge linear-probability model; calibration (reliability, Brier vs base rate), VIF on the features, coefficient stability across origins, permutation importance inside folds only, seed variance (5 seeds) for the non-linear models.
- **Seen.** H-WS12-6 on bn (IS contradicts, HO supports); the by stream's features never linked to its R.
- **Prior.** Analyst 0.15 -> 0.05, capped **0.030**. **Realistic power 0.25.** **Cost break-even.** Identical per trade by construction; the kept book must beat 0 net. **Decision changed.** Whether a server book on Bybit-only coins uses a model filter (user). **Null teaches.** Entry conditions do not separate this stream's winners; the universe, not the filter, is the problem.

### 14. MON-HOLSTRAD-BTC (HOLSTRAD): sell the BTC D+1 straddle on NYSE holidays at real prints

- **Claim.** On each NYSE holiday weekday 2020-26H1 (61 with ok w1; HO 3), sell the D+1 ATM call and put at 08:00 UTC at the best bid among real Deribit prints within 08:00-08:30 (aggressor side inferred as H-VOLS-2 did), delta-hedge hourly with the perp at taker cost, hold to expiry. **H1: mean net P&L per holiday, in units of the straddle premium, > 0 above the holiday-block bootstrap's line and the pseudo-holiday worlds' line (the more conservative), IS.** Contradicts iff below the lower line. HO reported.
- **Why.** HOLVRP: holiday implied variance is rich against realised (g -0.42), and WKIEV / EUHOL said the measured short-vol case is NYSE holidays, not weekends or European days. Monetisation is its own hypothesis (charter).
- **Prior.** Analyst 0.30 -> 0.10, capped **0.030**. **Realistic power 0.20** (61 events with heavy-tailed P&L). **Cost break-even.** g -0.42 is about 19 % rich in vol terms; the half-spread plus hedging costs must stay below roughly 15 % of premium. **Start** after D-TCAL-3 (~01-25), the desk's rule, with D-TCAL-3's cost table as an arm beside the real-print fill. **Decision changed.** Whether a holiday short-vol id enters forward paper (user). **Null teaches.** The holiday premium does not survive real fills; keep it as an option-cost line only.

### 15. OVL-CLUSBR-BOOK-BY (CLUSBR): a breadth-priority book

- **Claim.** A 3-slot book on the by stream that admits candidates in order of breadth B (ties first-come) vs the first-come book; D = R per day. **H1: D > 0 above the admission-order null (order randomised within day on the real trades).** Also 5 and 10 slots. **Prior.** Analyst 0.20 -> **0.030**. **Realistic power 0.15** (107 admitted trades at 3 slots). **Decision changed.** Candidate ranking for a server book (user). **Null teaches.** Breadth does not rank candidates.

### 16. OVL-SPECA-LIQBOOK-BY (SPECLIQ): a liquidity-floor book

- **Claim.** A 3-slot (and 10-slot) book on the by stream admitting only top-tercile liquidity coins vs the unrestricted first-come book; D = R per day. **H1: D > 0 above the admission-order null.** **Prior.** Analyst 0.20 -> **0.030**. **Realistic power 0.15.** **Decision changed.** The server universe's volume floor (user). **Null teaches.** A floor does not rescue the Bybit-only book.

### 17. DIR-TFF-AMLF-NQ (TFFDIV): follow asset managers against leveraged funds in Nasdaq futures

- **Claim.** Weekly TFF for NASDAQ-100 (MINI), joined across the 2022 renaming with D-TFFDIV-P's step check: s = z156(AM net long share) - z156(LF net long share), known the Friday after the Tuesday report. Position +1 on NQ_F when s is in its trailing top decile, -1 in its bottom decile, else flat; hold 4 weeks. **H1: mean vol-standardised 4-week return of the rule > 0 above the phase-randomised-surrogate line, pooled 2010-26H1, no period (2010-18, 2019-22, 2023-26H1) below q05.** Contradicts iff below q05 pooled (fade the divergence).
- **Why.** COT positioning priority: TFF separates real-money holders from leveraged traders; the divergence is the classic 'smart vs fast money' read, never tested here on NQ / ES (H-COTX used speculator books; H-COTR the HAR-RS residual).
- **Arms.** ES; leveraged funds alone; 2- and 8-week holds; step quarters excluded.
- **Prior.** Analyst 0.15 -> 0.05, capped **0.030**. **Realistic power 0.15** (about 800 weeks, 20 % of them in a position, overlapping holds). **Cost break-even.** NQ futures round trip about 0.5 bp plus slippage; negligible against a 4-week hold. **Decision changed.** Whether a TFF line enters the TradFi trend context (desk / user). **Null teaches.** TFF divergence carries no 4-week direction in NQ.

### 18. AUD-LOOPH-HYB-F (LOOPHYB): the hybrid loop-health clock as a forward audit

- **Claim.** AUD-LOOPH-F's frozen detector (k 1.5 / m 3 / P1 / E 2) with the hybrid clock of LOOPAW's bearing: producers with cadence <= 1 h age on the awake clock (check-to-check gaps above 2x the check cadence count as asleep); slower producers age on the wall clock with wake exemptions from the System event log including Kernel-General clock jumps (LOOPW); the first slot after sleep is exempt when the awake ratio is infinite. Same window (2027-01-04 .. 03-31), truth and rule. Supports iff every truth run is flagged within 2 slots and the false-episode upper bound <= 1 per producer-week; false episodes reported beside the three registered audits on the same slots.
- **Why.** LOOPAW: the awake clock missed optx_fwd's stall across the 39 h hibernation and added three first-slot tape episodes; the event log missed the hibernation resume. The hybrid is the proposal left.
- **Prior.** Analyst 0.50 -> **0.030** (post hoc: designed after the misses were seen; audit counter-reading 0.30). **Power 0.40.** **Register before 2027-01-04 00:00 UTC** after D-LOOPH-HYB. **Decision changed.** Which clock a deployed loop-health flag uses (desk). **Null teaches.** No single clock is right; keep the event log plus a manual check after long sleeps.

## 7. Exact checks (no prior; descriptive)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-VIXTIE-P** | VIXTIE | Do the clocks, states and nulls build, and does BTCNQ2 reproduce? | bn1h alt closes at the NQ_F settlement hour; roll rows; VIX tercile days per era on 252- and 756-day windows; inversion days; RB-1: BTCNQ2's VIX arm 0.355 / 0.222 and b_tail / b_body; the shift-null and planted worlds' sizes; QA'd 1h hours by state | cotx, VIX family, bn1h, NQ 1h | VIXTIE premise (power) |
| 2 | **D-SPECLIQ-P** | SPECLIQ | Does the stream reproduce and how do liquidity, side and age split? | RB-1: BYSTREAM's 9,371 / 2,375 trades and BYBOOK's admitted / refused means; trades by tercile x side x age; the basket for hedged R; both null families' sizes on the real stream | bystream, by1h | SPECLIQ premise |
| 3 | **D-WKDGAP-P** | WKDGAP | Do Sunday / Friday realised windows build and does WKIEV reproduce? | ok w1 Sundays / Fridays with 24 bn1h hours; RB-1: WKIEV's Sunday and Friday levs and the Saturday gap -0.63 / -0.52 / -0.07; excluded event Fridays; surrogate sizes for WKLEARN | optrel, bn1h, events | WKDGAP premise |
| 4 | **D-WKSTEP** | WKDGAP | When did the Saturday step happen, and did Deribit's Saturday-expiry trade share move with it? | Bai-Perron break dates on weekly lev_sat and on the realised Saturday ratio; monthly share of BTC option trades on Saturday D+1 expiries (counts from the trade files, read-only); dates of known venue events (FTX 2022-11, the spot ETFs 2024-01) beside the breaks | optrel, options (read-only), bn1h | the narrative of what changed (desk) |
| 5 | **D-CLUSBR-P** | CLUSBR | How many by-stream entries have a cluster of size >= 3, and how does B split? | counts by B >= 0.5 / < 0.5 per segment; RB-1: BYSTREAM's 14,222 / 3,032 pairs; the widest-of-three lines' size | bystream, clusx, by1h | CLUSBR premise (power) |
| 6 | **D-CLUSEXIT-P** | CLUSEXIT | How many post-stop states and affected trades exist? | counts of open trades at the close after a same-cluster and a placebo-cluster stop; RB-1: BYBOOK's 15.4 % / 7.7 %; the calibrated lines' size | bystream, clusx | CLUSEXIT premise |
| 7 | **D-DRVEXT-P** | DRVEXT | Does the driver point reproduce on stored cards and on history, and how often does it fire? | `driver_block` on stored 01-01 .. 01-02 cards (DOGE, ETC shorts); point-on / off state counts per era on OIEXH's panel; firing share on eventual winners (counts, no R72) | bn1h, desk cards, EDGE20 stream | DRVEXT premise |
| 8 | **D-MLFILT-P** | MLFILT | Do the features build point in time and does the pipeline fit a light slot? | feature coverage per origin; RAM / runtime under `--mb 1200`; RB-1: H-WS12-6's trade counts on bn as a code check; the permuted-label pipeline's size | bystream, by1h, clusx | MLFILT premise |
| 9 | **D-HOLSTRAD-P** | HOLSTRAD | Are there real prints to fill the holiday straddles? | per holiday: D+1 ATM call / put prints within 08:00-08:30 UTC, their aggressor split and spread proxy (counts only); RB-1: HOLOPT's 61 / 3 holidays and HOLVRP's g | options (read-only), optrel | HOLSTRAD premise (after D-TCAL-3) |
| 10 | **D-TFFDIV-P** | TFFDIV | Are the NQ / ES TFF series continuous across the renaming, and where are their steps? | row joins across the 2022 market renaming; step detection on AM / LF shares (TFFNQ's method); RB-1: TFFNQ's two Bitcoin step dates; surrogate sizes | TFF, cotx | TFFDIV premise |
| 11 | **D-COTR-STEP** | TFFDIV | Does OSA-COTR-BTC's IS support survive the two TFF steps? | OSA-COTR-BTC's registered statistic re-computed with the z156 reset at 2021-11-02 and 2024-09-17 and with the step quarters dropped (a replay of a recorded result; no new verdict) | TFF, OSA-COTR-BTC's frozen code | an SC-2 annotation row for OSA-COTR-BTC (desk) |
| 12 | **D-LOOPH-HYB** | LOOPHYB | With the hybrid clock, are both truth runs and optx_fwd's stall flagged, and how many false episodes are left? | D-LOOPH-REPLAY re-run (848 slots) with the hybrid clock | research/desk, loop logs, event log | AUD-LOOPH-HYB-F's registration (before 01-04) |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, 2-3 at a time)

**No heavy job in the BiG360 nightly window (about 21:00 .. 01:30 UTC).** Every item below is light; MLFILT (up to 1.2 GB) runs only 02:00-20:00 UTC and never beside TFMRV.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **LOOPHYB**: D-LOOPH-HYB, freeze the hybrid variant, register AUD-LOOPH-HYB-F | **01-02 01:30 .. 01-03 23:59** | light, `--mb 600`; minutes | before 2027-01-04 00:00 UTC or it gets its own later window |
| 2 | **VIXTIE**: D-VIXTIE-P; register three ids; run | 01-02 after 01:30 | light, `--mb 600`; under 1 h | cotx, VIX family, bn1h, NQ 1h |
| 3 | **SPECLIQ**: D-SPECLIQ-P; register three ids; run | 01-02 after 01:30 | light, `--mb 1000`; under 1 h | frozen stream, by1h qv |
| 4 | **WKDGAP**: D-WKDGAP-P, D-WKSTEP; register three ids; run | when a slot frees | light, `--mb 800`; about 1 h | option trade files read-only (D-WKSTEP counts) |
| 5 | **CLUSEXIT**: D-CLUSEXIT-P; register two ids; run | any free slot | light, `--mb 1000`; about 1 h | |
| 6 | **CLUSBR**: D-CLUSBR-P; register two ids; run | after SPECLIQ (shares the basket and features) | light, `--mb 1000`; about 1 h | |
| 7 | **DRVEXT**: D-DRVEXT-P; register; run | any free slot (OIEXH finished 01-02) | light, `--mb 1000`; about 1 h | reuses OIEXH's panel code and lines |
| 8 | **TFFDIV**: D-TFFDIV-P, D-COTR-STEP; register; run | any free slot | light, `--mb 600`; under 1 h | |
| 9 | **MLFILT**: D-MLFILT-P; register; run | 02:00-20:00 UTC, after TFMRV | light, `--mb 1200`, 1 thread; 1-2 h | alone or beside one light job |
| 10 | **HOLSTRAD**: D-HOLSTRAD-P; register; run | after D-TCAL-3 (~01-25) | light, `--mb 1000` | option files read-only |

TFMRV (IDEATION-22) is queued for 02:00 UTC and DCHK22 is running; with them, at most one more light programme at a time keeps 1.2 GB free.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **ETH option history, monthly pulls** (carried; DCHK22: no month on disk is about to drop off; the 2027 months are needed before 2028-01-10) | about 10 MB a month | every ETH option later read; the ETH arms of WKDGAP across regimes | medium (DCHK22 downgrade) |
| 2 | **BTC option fits for 2027** (recorder-built or a history pull; the day file ends 2026-12-17) | about 5 MB a month | WKDGAP's later reads, the WKIEV / HOLOPT / EUHOL -L reads | medium |
| 3 | **by1h / by4h refresh through 2027-09** (carried; the Bybit-only universe is not in the lake) | about 0.5-1 GB | SPECLIQ, CLUSBR, CLUSEXIT and MLFILT later reads, BYBOOK's and TSTOPBY's -L reads, MEC-TSTOP-TRUTH-BY-L | medium |
| 4 | **NQ / ES 1h, cotx, VIX and TFF refresh through 2027** (carried) | KB-MB a month | VIXTIE and TFFDIV later reads, BTCNQ2 / BTCEQ / TFFNQ -L reads | medium |
| 5 | **Spot BTC ETF daily flows** (carried) | KB | the reflexivity test TFFNQ recommends | low |
| 6 | **Stablecoin supply series** (carried) | KB | a reflexivity line | low |
| 7 | **Disk** (carried, queue 000 / 12g) and the off-disk option-history copy (carried) | - | every 2027 read; irreplaceable data | **high** |

## 10. Below the cut (kept for later rounds)

- IP-1 later reads if the premises confirm thin holdouts: MEC-VIXTIE-ALT on 2027 days (needs gap 4), MEC-IEV-SUNGAP on 2027 Sundays (needs gap 2), the SPECLIQ ids on the 2027 by stream (needs gap 3).
- A Sunday long or Friday short D+1 straddle: only after D-TCAL-3 and only where WKDGAP finds a gap beyond about +-0.3.
- A VIX-state stress-cluster cap: only after VIXTIE and a user decision on a group cap at all.
- A liquidity floor, a short-only side or a breadth ranking for a server book on Bybit-only coins: after SPECLIQ / CLUSBR and their -L reads.
- The card's open-trade verdict without crowd and level points: after DRVEXT (with OIEXH and FCROWD).
- ETF flows as the driver of BTC's tie to NQ: after gap 5.

## 11. Caveats

- **Survival here licenses a cap trigger, a server-universe line, option-cost lines, a clause or exit proposal and a card point, not edges.** The overlays, the monetisation id, the direction id and the audit are priced as what they are (0.03).
- **Four programmes read the same frozen by stream** (SPECLIQ, CLUSBR, CLUSEXIT, MLFILT): one regime (entries 2025-02 .. 2026-06), one cost model, and their ids are not independent; Holm runs within each programme and the family count carries them all.
- **The side split is confounded with the 2025-26 alt drift**; the registered statistic is basket-hedged and the raw split is reported for money only.
- **MEC-CLUS-POSTSTOP-BY and OSA-VIXTIE-TRIG reuse a seen half** (BYBOOK's co-stop rate; BTCNQ2's VIX arm): their L is 0.5.
- **VIXTIE's E2 has 20 top-tercile days** on the trailing-252 rule, so E2 is an arm; the 756-day rule is pre-stated.
- **DRVEXT follows two null card-point results** (FCROWD, OIEXH) read before it was written; its prior reflects them.
- **Pilot mistake (disclosed).** Two bare interpreter calls ran outside the governor (no-ops; nothing read; exited at once). Every data read went through the governor. One pilot script stopped on a date-parse error after printing its stream and VIX counts; the remaining counts were re-run in a third script (no outcome column either time).
- DCHK22's null-calibration census and capacity check landed at commit time (aef2511) and were read then: the calibrated-null constructions above already avoid every naive family it lists; its 0.5 power haircut for joint-cell and dependence-heavy rules and its finding that spec A on Bybit-only coins is capacity-bound are applied as reading rules (Provenance, commit-time note), not as re-pricing. The Bybit-only money ids are therefore about a deployable liquid subset or a larger venue, not about the whole universe.

## 12. Raw idea index (72)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | ETH / alt-basket beta to NQ by VIX state | KEEP | MEC-VIXTIE-ALT |
| R02 | net R by liquidity tercile on the by stream | KEEP | MEC-SPECA-LIQ-BY |
| R03 | shorts vs longs on the by stream, basket-hedged | KEEP | MEC-SPECA-SIDE-BY |
| R04 | cluster breadth at entry and net R | KEEP | MEC-CLUSBR-BY |
| R05 | Sunday realised-implied gap | KEEP | MEC-IEV-SUNGAP |
| R06 | Friday realised-implied gap | KEEP | MEC-IEV-FRIGAP |
| R07 | VIX vs NQ realised variance as the tie's forecaster | KEEP | OSA-VIXTIE-TRIG |
| R08 | BTC hourly beta to NQ by VIX state | KEEP | MEC-VIXTIE-BTC1H |
| R09 | options follow trailing vs forward realised weekends | KEEP | MEC-IEV-WKLEARN |
| R10 | R72 after a same-cluster mate's stop | KEEP | MEC-CLUS-POSTSTOP-BY |
| R11 | the card's driver level-test point and R72 | KEEP | MEC-DRVEXT-R72 |
| R12 | exit on a cluster mate's stop | KEEP | OVL-CLUSEXIT-BY |
| R13 | walk-forward model filter on the by stream | KEEP | OVL-MLFILT-BY |
| R14 | holiday D+1 short straddle at real prints | KEEP | MON-HOLSTRAD-BTC |
| R15 | breadth-priority book | KEEP | OVL-CLUSBR-BOOK-BY |
| R16 | liquidity-floor book | KEEP | OVL-SPECA-LIQBOOK-BY |
| R17 | TFF AM vs LF divergence in NQ | KEEP | DIR-TFF-AMLF-NQ |
| R18 | hybrid loop-health clock, forward | KEEP | AUD-LOOPH-HYB-F |
| R19-R30 | VIXTIE premise; SPECLIQ premise; WKDGAP premise; Saturday step dating; CLUSBR premise; CLUSEXIT premise; DRVEXT premise; MLFILT premise; HOLSTRAD print census; TFF NQ / ES steps; OSA-COTR-BTC step replay; hybrid-clock replay | D | D-VIXTIE-P, D-SPECLIQ-P, D-WKDGAP-P, D-WKSTEP, D-CLUSBR-P, D-CLUSEXIT-P, D-DRVEXT-P, D-MLFILT-P, D-HOLSTRAD-P, D-TFFDIV-P, D-COTR-STEP, D-LOOPH-HYB |
| R31 | ETH Sunday / Friday gaps | VAR | MEC-IEV-SUNGAP, -FRIGAP |
| R32 | Monday D+1 row | VAR | MEC-IEV-SUNGAP |
| R33 | Saturday gap by half-year | VAR | MEC-IEV-WKLEARN |
| R34 | VIX inversion state | VAR | OSA-VIXTIE-TRIG |
| R35 | VVIX, VIX9D / VIX states | VAR | OSA-VIXTIE-TRIG |
| R36 | 756-day terciles | VAR | MEC-VIXTIE-ALT |
| R37 | listing age < 180 d; hedged R | VAR | MEC-SPECA-SIDE-BY |
| R38 | 5 / 10-slot liquidity books | VAR | OVL-SPECA-LIQBOOK-BY |
| R39 | labelled coins; bn stream breadth | VAR | MEC-CLUSBR-BY |
| R40 | 'spec A fading' point; by-stream driver point | VAR | MEC-DRVEXT-R72 |
| R41 | LightGBM, MLP, ridge LPM | VAR | OVL-MLFILT-BY |
| R42 | ES TFF; LF alone | VAR | DIR-TFF-AMLF-NQ |
| R43 | CME FX carry | DUP | H-COMPA-05 / 06 |
| R44 | futures carry from rolls / term structure | DUP | FUTCARRY |
| R45 | trend-conditional option book | DUP | H-OPTX-5 |
| R46 | LightGBM meta-label on bn trend trades | DUP | H-WS12-6 |
| R47 | residual momentum | DUP | H-PAN1, H-RELX-8 |
| R48 | multi-asset TSMOM on TradFi underlyings | DUP | H-PAPERX-1 / 2 |
| R49 | carry inside trend; funding carry | DUP | H-TR-16, H-C1, H-WS08-17 |
| R50 | OI 'exhausting' on Bybit-only coins | DUP | OIEXH (done), MEC-OIEXH-R72-L |
| R51 | conditional stops / backstop on by | DUP | TSTOPBY (done) |
| R52 | TFF share vs beta; LF short share vs basis | DUP | TFFNQ, TFFBTC and -L reads |
| R53 | transformer vs panel HAR, young coins | DUP | TFMRV (queued) |
| R54 | speculator positioning reversal books | DUP | H-COTX-2 / 6 |
| R55 | BTC_F tail beta by VIX | LOW | TAILBETA null plus the printed VIX arm |
| R56 | Asian vs European Globex beta | LOW | no decision (IDEATION-22) |
| R57 | UK holidays in GBP futures' variance | LOW | true by construction; no crypto decision |
| R58 | Sunday D+1 long straddle | COST | D-TCAL-3, and only if WKDGAP finds a gap |
| R59 | Friday D+1 short straddle | COST | as R58 |
| R60 | options instead of stops on trend trades | COST | premium and half-spread unmeasurable until D-TCAL-3 |
| R61 | UK-only holiday lead on pre-2021 BTC-USD ranges | POW | about 12 days; MEC-EUHOL-CRY-L carries the lead |
| R62 | cluster clause's book tail on by at 3 slots | POW | binds 18 times |
| R63 | listing-decay short book on by | POW | listing dates before 2024-12 unknown; SIDE arm |
| R64 | crypto / stock-perp joint stops | POW | few stock-perp trades |
| R65 | spot ETF flows vs BTC's tie to NQ | DATA | gap 5 |
| R66 | stablecoin supply and reflexivity | DATA | gap 6 |
| R67 | ETH Saturday step before 2024-11 | DATA | gap 1 (likely unrecoverable) |
| R68 | BTC / ETH event straddles | EXH | option monetisation around CPI / FOMC |
| R69 | BTC_F beta by VIX tercile | SEEN | BTCNQ2 arm printed; moved to R01 / R08 |
| R70 | skip arrivals after a long full spell | SEEN | BYBOOK arm printed |
| R71 | Saturday realised-implied gap | SEEN | WKIEV printed; twins R05 / R06 |
| R72 | dating the Saturday step by half-year | SEEN | WKIEV printed half-year means; D-WKSTEP only |
