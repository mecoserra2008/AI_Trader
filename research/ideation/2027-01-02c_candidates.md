# IDEATION-24 2027-01-02c: a momentum-only challenge verdict against the current card, the card's two remaining points (zone, flow), spec A's side asymmetry and residual edge on the Binance stream, two desk leads moved to unseen venues, market-level fragility, and seven priced edge ideas (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the tenth round priced under charter v4. Section 7 lists 12 exact checks (D-ids) that need no prior. **No heavy job may start inside the BiG360 nightly window (about 21:00 .. 01:30 UTC).** This round was written at 02:36-03:05 UTC on 01-02; its pilot was two light count scripts under the governor (peak well under 800 MB; the second walked EDGE20's stream in about three minutes). **One deadline: MEC-FLOWPTS-R72-F (and, if the CHMOM premise gives HO power below 0.5, MEC-CHMOM-R72-L) should be registered before 2027-01-04 00:00 UTC to share the 2027-01-04 .. 07-01 state window of MEC-OIEXH-R72-L and MEC-DRVEXT-R72-L.**

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md (as applied by the last rounds);
  - the charter v4 paragraph of research/PIPELINE.md and research/reports/meta4_2026-12-30.md as applied by IDEATION-23 (research/ideation/2027-01-02b_candidates.md, 47a6c07), whose structure and CSV columns this file follows;
  - research/PIPELINE.md at origin 54d1df7 (running: TFMRV, TFFDIV, this round; queue item 0: MLFILT waits for TFMRV, HOLSTRAD waits for D-TCAL-3; Done rows through DRVEXT, CLUSBR, CLUSEXIT, WKDGAP, SPECLIQ, VIXTIE, LOOPHYB, LATERRUN, IDEATION-23, DCHK22, OIEXH and the 01-01 rows);
  - research/reports/dchk22_2027-01-02.md (the null-calibration census, the 0.5 power haircut for joint-cell and dependence-heavy rules, the capacity finding and the later-read data list);
  - today's results through their bearing and caveat sections: research/reports/{drvext, clusbr, clusexit, wkdgap, specliq, vixtie, loophyb, laterrun, oiexh, tffnq, tstopby, bybook, euhol, btcnq2, wkiev, macropc}_2027-01-02.md, the premises of DRVEXT, TFFDIV and TFMRV (headers), and the Done rows of the 01-01 programmes (fcrowd, tstopx, edge20, tstop, clusrisk, clusx, holopt, holmm, btceq, tffbtc, ethopt, altd2, loopw, loopaw);
  - research/hypotheses.yaml at origin (copied to the session scratchpad), research/ledger/forward_reads.yaml at origin, research/hypotheses_results.jsonl (verdict lines of the closest ids named in section 5, and H-CH3D-2's two result rows, quoted below as seen);
  - src/ai_trader/desk/challenge.py (challenge3d.v1: `score_points`, `verdict_of`, `action_of`, CORE_KEYS, RISK_S 2 / WARN_S 5 / WARN_S_EXIT 3, A_WEAK 0.30 / A_EXIT 0.15, SLOPE_1 -0.15 / SLOPE_2 -0.30, STOP_NEAR_SIG 1.5, ZONE_SIG1H 2.0 / ZONE_CONF 2, DRIVER_SIG24 0.5) and the desk's challenge card of 2027-01-02 00:15 (research/desk/2027-01-02/0209/challenge.md: seven open spec A trades, **all seven 'at risk'**: XRP, DOGE, ATOM, ETC, SUI shorts and ENA, HYPE longs; the points behind them are funding crowding, OI 'exhausting', the BTC level test, SRZ zones ahead (ATOM, SUI, HYPE), a liquidation 'squeeze of our side' (HYPE) and one M_level point (ENA)).
  - **Commit-time note.** TFFDIV's results (origin 91d547f, 3dc76bc 'TFFDIV done') landed while this file was being committed; only the commit subject was read (DIR-TFF-AMLF-NQ inconclusive / inconclusive, IS +0.107 sd per active trade vs line 0.210, about half of it NQ's drift times the rule's long tilt; ES arm opposite; a bare HAC t of 3.83 in HO would have passed, the calibrated line does not). It changes nothing here: COT stays routed as DUP / DATA, and the 'running' mentions of TFFDIV below describe the screen's time.
  - Every id and programme name below was checked against the registry, research/hypotheses_pending, PIPELINE, the ledger and the ideation files of rounds 1-23: none collides.
- **Data hashes** (sha256[:16], computed by the pilot): data/desk/challenge/forward.jsonl 874c201244aaa99f; optrel/days_BTC 724e9f248ba41f96; cotx/panel 8a389bb3ffc92590; cftc/gpe5-46if (TFF) b9ed3da40d4de01e. EDGE20's stream (stopbn.data.bn_stream, tstop.core.walk_symbol at k 4.0), BYSTREAM's stream (cc24e2850ee84d56, IDEATION-23), bn1h / by1h, the clusx partitions and the V11 engine are hashed by each premise.
- **Light pilot.** Two scripts under the governor (`.venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name ideation24`), rc 0, plus one governed one-line read of IDEATION-23's CSV pricing columns. They returned **counts and schemas only**:
  - the stored challenge rows' schema, versions and dates; points switched on per key; a cross-tab of the stored verdict against the verdict recomputed with `challenge.verdict_of` on the M_* keys only and on CORE_KEYS (points only; the rows hold no outcome field, checked);
  - base_rates.json's key structure (no value printed), the key lists of the EDGE20 / OIEXH / DRVEXT premise files, the OPTREL day file's and the cotx panel's columns, the lake's alt_series sources and liquidations partitions, the TFF market names matching VIX / ETHER / BITCOIN;
  - EDGE20's closed trades by entry era and side (the walk computes each trade in memory; **only symbol, side and entry time were tallied; no net_r, exit, mae or R column was aggregated or printed**).
  - **No outcome of any candidate was computed:** no return, R, R72, hedged R, variance, QLIKE, Sharpe, P&L, positioning level or option price.
  - Pilot notes (disclosed): the second script's zone-by-side tally parsed the stored points as dictionaries when they are integers and printed 'zone off' for every row; the first script's count (L_zone on 652 of 1,456 rows) handles both and stands. Registry, ledger and PIPELINE copies from origin were written to the session scratchpad. **One bare interpreter call ran outside the governor** (`python3 --version`, a no-op; section 11).
- **Seen before writing (disclosed):** every verdict and number in the reports above, in particular:
  - **H-CH3D-2 (the CORE verdict on Bybit 4h, universe L, 2020-26):** IS warning - intact -0.033 R72 (p 0.21; intact +0.057 / at risk +0.059 / warning +0.024; P(stop in 72 h) 0.094 / 0.163 / 0.311), **HO contradicts** (+0.190: intact -0.123 / at risk +0.055 / warning +0.067; P(stop) 0.119 / 0.172 / 0.311); point rates IS M_level 0.20, M_slope 0.13, M_stop 0.013, P_funding 0.32, P_oi 0.30. **base_rates.json's 'base' cells (a-bucket x slope-bucket base rates, the card's `core_calibration` line) are printed on every desk card**: the momentum cells' in-sample R72 on Bybit 4h are a seen neighbour of CHMOM's target, though this round printed no value;
  - FCROWD (the funding point fires on 93-97 % of eventual winners; exits on it lose -0.06 / -0.47 / -0.10 / HO -0.79 R per trade); OIEXH (D -0.006 / +0.075 / -0.064, HO -0.049 R72; 98-99 % of winners); **DRVEXT** (D +0.021 / +0.075 / -0.025, HO -0.071; fires on 100 % of winners; **BTC-hedged R72 -0.20 in E2 (bare t -3.8) and -0.08 HO vs +0.07 / +0.01 in E1 / E3; shorts -0.11 / -0.19 R72 in E3 / HO**); TSTOPX (being under water at 72 h carries outcome information, l - w +0.25 / +0.32 / +0.14 / HO +0.40);
  - **SPECLIQ:** liquid and illiquid Bybit-only terciles earn the same (-0.102 vs -0.096 R per trade); **hedged of the alt basket's drift, shorts lose to longs by 0.55 R per trade (t -4.4, IS contradiction of its H1; every half-year, tercile and age group)**; the ideation's label-swap lines were off-centre (false 11-100 %), replaced by whole-block bootstrap lines;
  - **H-WS16-16's rationale (WS16, unregistered there): raw net R IS longs +0.64 vs shorts +0.05, HO shorts -0.81 on 53** (the raw side split on the bn universe is seen; H-WS16-16 reads the short side forward);
  - CLUSEXIT (post-stop R72 -0.031; the 'two or more mates stopped at once' cut negative in both segments, a lead); CLUSBR (breadth is side mix); WKDGAP (Friday D+1 rich by about 0.18 in log variance IS, HO -0.175 inconclusive; Sunday cheap in E3 then fair; **ETH Sundays +0.37 E3 / +0.06 HO, ETH Fridays -0.05 / -0.37**); VIXTIE (vol-standardised state splits are a units artefact; read raw slopes); TFFNQ (trend-on-trend trap; bare HAC false 8-27 %); MACROPC (bare DM false contradictions 21-32 %); DCHK22 (census below; capacity: spec A on Binance universe L is a small trader below about 10-15k per trade, Bybit-only capacity-bound at any size);
  - closest registered verdicts read for routing: H-RG1 (variance-ratio regimes, contradicts both segments), H-TR-22 (trend pays more when BTC DVOL is high; IS contradicts, HO inconclusive), H-TRB-3 (HRP / ERC / IV weighting of crypto trend, inconclusive both), H-OPTX-5 (trend-conditional vol book, inconclusive both), H-WS08-9 (25d risk reversal predicts returns, inconclusive both), H-COTR-1..5 (COT crowding; COTR-3, crowding aligned with the V11 position, inconclusive both).
  Where a candidate's target or its neighbour was seen, it says so and either moves to data nobody read or is priced as what it is (section 5, SEEN).
- Files: this report and `research/ideation/2027-01-02c_top20.csv` (IDEATION-23's columns; `judged_power` is the realistic power after DCHK22's haircut where it applies; `before_2030_utc` states the launch window).

## 0. Summary

- **Raw ideas screened: 75.** 18 are specified candidates (section 6). 12 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 18) | 18 |
| D | exact check: a premise, replay, count or census (section 7) | 12 |
| VAR | folded into a kept candidate as an arm | 12 |
| DUP | registered id, finished or running programme, forward read | 16 |
| LOW | no decision would use the answer | 2 |
| COST | cost break-even unreachable or unmeasurable at our fees | 3 |
| POW | underpowered on the data on disk | 3 |
| DATA | needs a download first (section 9) | 4 |
| EXH | on the exhausted list | 1 |
| SEEN | its target or its data were already seen | 4 |

- **Nine programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-23).

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | start |
|---|---|---|---|---|---|---|---|---|
| 1 | **SIDEH**: on EDGE20's Binance universe-L stream (four eras), do spec A's longs beat its shorts after hedging the alt basket (SPECLIQ's Bybit contradiction on a second venue), is there residual edge beyond the basket, and does a long-only book pay? (edge-first; trend) | MEC-SPECA-SIDEH-BN | 0.260 | 3 (+1 D) | 0.32 | 0.10 | **0.59** | 01-02 after 03:10 |
| 2 | **CHMOM**: is a momentum-only (M_*) open-trade verdict non-inferior to the current card, do the M_* flags carry information about the next 72 h, and does its advisory action pay? (the desk's 'challenge version change' question) | OSA-CHMOM-NI | 0.200 | 3 (+2 D) | 0.46 | 0.13 | **0.57** | 01-02 after 03:10 |
| 3 | **LEADS**: two seen desk leads on venues nobody read (DRVEXT's 'alts lag BTC's extension' on the Bybit-only stream; CLUSEXIT's cluster stop cascade on bn) | MEC-DRVHEDGE-BY | 0.167 | 2 (+1 D) | 0.33 | 0.07 | **0.22** (0.224) | any free slot |
| 4 | **CHREST**: the card's two remaining point groups (the SRZ zone ahead, replayable; the four flow points, forward only) | MEC-LZONE-R72 | 0.200 | 2 (+2 D) | 0.37 | 0.08 | **0.22** (0.220) | D-FLOWPTS-P and the forward id **before 01-04 00:00** |
| 5 | **SPECQ**: spec A entry quality and the log-ratio view on bn (variance ratio at entry; spec A on ln(alt / BTC) as a pair; an exit on the alt / basket ratio) | MEC-SPECA-VR-BN | 0.133 | 3 (+1 D) | 0.19 | 0.04 | **0.22** (0.215) | any free slot |
| 6 | **FRAGIL**: market-level fragility (funding-crowding breadth; absorption ratio) as a forecaster of the alt basket's downside beyond HAR-RS (reflexivity; macro PCA / clustering) | OSA-FUNDBR-TAIL | 0.020 | 2 (+1 D) | 0.04 | 0.01 | **0.08** | any free slot |
| 7 | **V11HRP**: hierarchical-clustering risk budgets for the V11 futures trend sleeve | OVL-V11-HRP | 0.030 | 1 (+1 D) | 0.03 | 0.01 | **0.07** | any free slot |
| 8 | **FRISTRAD**: sell the Friday BTC D+1 straddle at real prints (WKDGAP's one rich calendar cell) | MON-FRISTRAD-BTC | 0.030 | 1 (+1 D) | 0.03 | 0.00 | **0.07** | after D-TCAL-3 (~01-25), only if its Friday half-spread < 0.18 |
| 9 | **CHML**: a purged walk-forward model of the card's replayable features against the M_* score (logistic, ridge, LightGBM, MLP) | OSA-CHML-R72 | 0.020 | 1 (+1 D) | 0.02 | 0.00 | **0.05** | after CHMOM and MLFILT, 02:00-20:00 UTC |

- **What the screen found before any test:**
  1. **The current card flags almost everything; a momentum-only verdict would flag about one open state in seven.** On the 1,456 stored challenge rows (2026-12-11 .. 2027-01-02; 35 positions, 23 days, 1,273 short rows and 183 long rows; all challenge3d.v1, none replayed) the stored verdict is **intact 475 / at risk 728 / reversal warning 253**. Recomputed with `verdict_of` on the M_* keys alone it is **intact 1,234 / at risk 172 / warning 50**: **759 of the 981 flagged rows (77 %) would read 'continuation intact'** (685 'at risk' and 74 'warning' rows carry no momentum point). On CORE_KEYS it is 1,081 / 297 / 78. Points on: L_zone 652, L_driver 463, P_oi 419, M_level 351, F_liq 326, F_imb 310, F_cvd 261, M_slope 223, P_funding 220, F_large 188, M_stop 14. Three of the crowd / level points (P_funding, P_oi, L_driver) are now measured noise for spec A's next 72 h (FCROWD, OIEXH, DRVEXT); two groups are unmeasured: **L_zone, the most frequent point (45 % of rows), replayable from bars**, and **the four flow points (F_imb, F_cvd, F_large, F_liq), forward only** (flow_1m and the liquidations table start in 2026-11). The desk's version question needs (i) a test that the M_* verdict is not worse than the current one at separating the next 72 h, and (ii) the two missing points. H-CH3D-2's CORE table is seen (section 1): the version test moves to EDGE20's Binance stream and a 2027 forward read, and is priced with L for the seen neighbour.
  2. **A measurement trap the CHMOM premise must simulate first.** R72 is in units of the trade's initial risk and is floored at the stop. A state near its stop (M_stop; often M_level) has a truncated downside in R units and a much higher stop probability (H-CH3D-2's P(stop) 0.31 vs 0.09-0.12 is the seen face of this). Mean R72 can therefore favour flagged states with no directional information at all. Each CHMOM rule is centred on random-walk worlds that keep the real stop geometry (section 1, PS-1(d)), and a fixed-horizon direction arm (the stop ignored) is pre-stated.
  3. **Spec A's side asymmetry is measured hedged on one venue only.** SPECLIQ: hedged, Bybit-only longs beat shorts by 0.55 R per trade. On the bn universe the raw split is seen (WS16: longs +0.64 vs shorts +0.05 IS) and H-WS16-16 reads shorts forward, but **no hedged split, no residual (basket-hedged) mean and no long-only book exists for the bn stream**. EDGE20's closed trades by era and side (longs / shorts): **E1 245 / 315, E2 242 / 227, E3 375 / 415, HO 63 / 68** (non-BTC: 231 / 296, 229 / 215, 357 / 398, 58 / 64). If longs beat shorts hedged on both venues, the asymmetry is the rule's, not 2025-26's drift, and a long-only or hedged spec A is a book decision; if the bn stream has no residual edge beyond the basket, spec A on alts carries basket beta and a BTC / ETH trend would do.
  4. **Carry and options are nearly mined out on disk.** Funding, basis, FX and commodity carry, tenor VRP (PAYSCAN D-PAY-4), the trend-conditional option book, the 25d risk reversal, DVOL-gated trend and the weekend / holiday calendar are registered and read. What is left is money tests waiting for D-TCAL-3 (HOLSTRAD, and FRISTRAD on WKDGAP's Friday cell). COT on disk is mined too (COTX, COTR-1..5, TFFBTC, TFFNQ; TFFDIV running): **the TFF file holds only NQ, ES and Bitcoin** (pilot: no VIX futures, no CME Ether), so the two new COT questions (leveraged funds' VIX-short crowding as a spike precursor; OSA-COTR-BTC replicated on CME Ether) are data gaps (section 9).
  5. **Two seen leads have unseen venues.** DRVEXT's hedged R72 gap when BTC sits at its 72 h extreme in the trade's favour (E2 -0.20, HO -0.08 on bn) can be asked on the Bybit-only stream, which no one has split this way; CLUSEXIT's 'two or more same-cluster mates stopped at once' cut (by stream, seen) can be asked on bn with EDGE20's frozen bn1h clusters.
- **Recommended first three after 03:10 UTC** (section 8): **CHMOM** (D-CHMOM-P, D-CHCARD-CENSUS; EDGE20's stream, OIEXH's panel code and lines; `--mb 1000`), **SIDEH** (D-SIDEH-P; EDGE20's stream and book; `--mb 800`) and **CHREST part 1** (D-FLOWPTS-P, minutes, then register MEC-FLOWPTS-R72-F before 01-04 00:00 UTC). TFMRV and TFFDIV are running: with them, CHMOM and SIDEH may run one at a time beside one light job (keep 1.2 GB free). Then LEADS, CHREST part 2 (D-LZONE-P), SPECQ; FRAGIL and V11HRP in any free slot; CHML after CHMOM and MLFILT; FRISTRAD after D-TCAL-3.
- **Expected yield, honestly.**
  - The 18 priors sum to **1.80** under v4, the lowest of the v4 rounds: ten of 18 ids are edge kinds at 0.02-0.03 and four mechanical ids carry seen-neighbour or closest-id discounts. Weighted by realistic power (DCHK22's 0.5 haircut already applied to joint-era and dependence-heavy rules), they sum to **0.44**. Apply META4's 1.4x single-id error to any one power.
  - Read it as **0-2 strict supports** among the measurement ids (the hedged side split on bn and the M_* flag are the likeliest), with **OSA-CHMOM-NI's non-inferiority the most decision-relevant single reading** whichever way it falls, inconclusive as the modal outcome for the leads, the zone point and the forward flow points, and the edge ideas priced at 0.02-0.03.
  - Kinds: mechanical 7, own structural 1, overlay 4, direction 2, monetisation 1, X beyond Y 3. **A strict survival on a measurement kind is not an edge**: each licenses a card version, a side rule for a server book, a context line, a risk note or a cap trigger; the money questions are their own ids (OVL-CHMOM-ACT, OVL-SPECA-LONGONLY-BN, DIR-SPECA-RESID-BN, DIR-SPECA-RATIO-BN, OVL-SPECA-HEXIT-BN, OVL-V11-HRP, MON-FRISTRAD-BTC).

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across, audit 0.30, own structural 0.20 | **No replication is claimed.** The strict results a child could replicate (SPECLIQ's IS side contradiction, WKDGAP's IS Friday support, OSA-COTR-BTC's IS support) change venue, asset or statistic in every child here, or need data not on disk. **Counter-readings disclosed:**<br>- MEC-SPECA-SIDEH-BN could be read as a replication of SPECLIQ's contradiction on a second venue (min(0.45 / 1.5, 0.50) = 0.30); priced mechanical, capped 0.26.<br>- MEC-CHMOM-R72's neighbour (H-CH3D-2's CORE table; base_rates.json's momentum cells printed on every card) is seen: analyst 0.40 -> 0.35, L 1 kept only because the venue, the walk and the horizon rule differ and the 2027 read is clean.<br>- OSA-CHMOM-NI compares two verdict versions: own structural (0.20).<br>- MEC-DRVHEDGE-BY and MEC-CASC2-BN re-ask leads seen on other venues: analyst 0.25, L 0.5.<br>- MEC-SPECA-VR-BN's closest id (H-RG1) contradicted in both segments at the strategy level: analyst 0.20, L 0.5.<br>- No trait is kept (20 coins on bn, few trades per coin and era: POW). |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | OVL-CHMOM-ACT, OVL-SPECA-LONGONLY-BN (post hoc: the raw side split is seen), OVL-SPECA-HEXIT-BN, OVL-V11-HRP (overlays, 0.03); DIR-SPECA-RESID-BN and DIR-SPECA-RATIO-BN (direction, 0.03: **a mean return claim is an edge kind even when it is phrased as a measurement**); MON-FRISTRAD-BTC (monetisation, 0.03); OSA-FUNDBR-TAIL, OSA-ABSORB-TAIL, OSA-CHML-R72 ('X beyond Y', 0.02). **Edge share**: 10 of 18 ids are edge kinds, each on a question with a measured parent (the bn stream's raw side split, SPECLIQ's hedged asymmetry, WKDGAP's Friday cell, H-TRB-3's HRP lead, the three card-point nulls). No 'X beyond Y' id is priced above 0.02 |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even in R per trade, R per day, option premium, QLIKE units or Sharpe |
| IP-1 uses the premise pilot's power | Every judged power is a placeholder from section 2's counts; the premise restates it with a real-noise simulation. Thin holdouts (EDGE20's HO 131 trades; the Bybit-only HO 2,375; FRISTRAD's HO 24 Fridays) get an IP-1 later read if the premise's HO power is below 0.5 (section 10). MEC-FLOWPTS-R72-F is forward by construction |
| PS-1(d): null simulation of the registered metric with the real design | **No naive rule is proposed for a verdict, and every rule names its null families** (DCHK22 bearing 4). DCHK22's hand-read census: bootstrap 5.5-32 %, label-swap / permutation / replay spread 6.7-32 %, bare HAC 7.8-28.5 %, bare DM 21-32 % false contradictions, single-family nulls 7.5-13.3 %, naive z / binomial 12.5-31 %, day-cluster t 7-8 %; today's programmes add OIEXH's within-trade permutation 20-45 % (DRVEXT), OIEXH's symmetric lines on skewed raw worlds 6.7-8.3 % (DRVEXT's A1), CLUSBR's placebo line 15-45 %, CLUSEXIT's bare CR1 t and single placebo 7-15 %, SPECLIQ's label swaps off-centre 11-100 %. **Per programme:**<br>- **CHMOM**: DRVEXT's A1 construction (state-time block CR1 t over 30-day blocks; placebo flag series shifted by >= 90 days and resampled; TSTOPX's circular re-pairing B 30 / 90; raw placebo worlds both signed and one-sided, 200 shifts; the widest line wins) **plus a fourth family this round adds: random-walk price worlds that keep each state's real stop distance, sigma and side, so the mechanical R72 gap of near-stop flags under no information is the null's centre** (item 2 of section 0). For OSA-CHMOM-NI the same families applied to the paired difference D_M - D_v1 (both flags rebuilt inside each world). Within-trade permutation forbidden;<br>- **SIDEH**: SPECLIQ's whole-block bootstrap lines (30-day entry blocks, centred on a planted zero) and placebo hedges (the basket series circularly shifted by >= 90 days); the most conservative line; for the book, EDGE20's widened design-null lines (slot-order randomisation within day was 10-20 % false and is not used alone);<br>- **SPECQ**: SPECLIQ's whole-block lines for the VR split; for the pair direction id, centred whole-block bootstrap plus ratio series built from circularly shifted BTC legs (no-signal pairs with the real vol); for the exit overlay, TSTOPBY's widened design-null t lines;<br>- **LEADS**: DRVEXT's A1 families for DRVHEDGE; CLUSEXIT's replacement (renamed-cluster placebo worlds and size-matched random partitions, widest line) for CASC2;<br>- **CHREST**: as CHMOM for L_zone (placebo zones from the real zone geometry shifted in time); for the forward flow points, lines calibrated on the 2026-11 .. 12 flow series shifted by whole days against the 2027 states (premise);<br>- **FRAGIL / CHML**: MACROPC's rule: the loss difference judged against its distribution when the candidate regressor is replaced by no-signal regressors (circularly shifted by >= 1 year; AAFT surrogates with the real autocorrelation), never a bare DM; for CHML the whole walk-forward pipeline is re-run inside the null (model selection included);<br>- **V11HRP**: budget-matched random-partition weights (placebo clusters) and a stationary block bootstrap of paired weekly differences; the more conservative;<br>- **FRISTRAD**: HOLSTRAD's pair: a Friday-block bootstrap of the real P&L and pseudo-Friday (Tuesday-Thursday) worlds; the more conservative, never one alone |
| PS-1 premise step (RB-1 reproduction) | CHMOM reproduces the stored cards' M points (a, slope, stop_sig) on the 1,456 rows from the same bars, OIEXH's open-state counts (40,282 / 33,692 / 49,130 / 13,050) and the pilot's verdict cross-tab; SIDEH reproduces EDGE20's 560 / 469 / 790 / 131 trades and the pilot's side counts, and SPECLIQ's hedged construction on the by stream (-0.55 R, as a code check); SPECQ reproduces H-RG1's VR definition; LEADS reproduces DRVEXT's driver replica on by1h BTC and CLUSEXIT's cascade counts on by; CHREST reproduces L_zone on the 652 stored rows and the four F points on stored rows; FRAGIL reproduces MACROPC's HAR losses and BTCNQ2's roll rows; V11HRP reproduces V11U's IS Sharpe 0.566; FRISTRAD reproduces WKDGAP's Friday g and HOLSTRAD's print census code; CHML reproduces CHMOM's panel |
| PS-1 proxy rule (b) | Named proxies: EDGE20's Binance stream for the card's Bybit stream (the card's own venue enters only in the 2027 read); bn1h OI and funding as OIEXH / FCROWD used them; the leave-one-out equal-weight universe-L basket for 'the alt basket' on bn (BTC-only hedge an arm); by1h BTCUSDT for the driver on the by stream; real Deribit prints for fills (FRISTRAD) |
| TW-1 | Nothing is tuned on outcomes: the card's own thresholds (RISK_S 2, WARN_S 5, WARN_S_EXIT 3, A_WEAK / A_EXIT, SLOPE_1 / 2, STOP_NEAR_SIG, ZONE_SIG1H, ZONE_CONF, DRIVER_SIG24), a +0.05 R72 non-inferiority margin (half of the smallest effect the desk called material, 0.10), H-RG1's VR definition (7-day window, 1.2 / 1.0 cuts), the card's 200-print funding window and p90 for crowding, a 60-day correlation window and k = 1 / 3 PCs for the absorption ratio, V11's 252-day window for HRP, 24 h and one 4h close for 'a cascade', EDGE20's k 4.0 and slots 3 |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | No return claim among the measurement ids: `tier3a_eligible: false`. The overlays, the direction ids and the monetisation id could be tier3a only after a clean holdout pass net of every cost |
| Exhausted list | EXH: option monetisation around CPI / FOMC (FRISTRAD is a calendar day, not an event; it waits for D-TCAL-3 on the desk's own rule) |
| Principle 1 | Nothing here reads LLM decisions. CHMOM, CHREST and CHML test deterministic card points on spec A's mechanical stream, not the desk's choices; the stored challenge rows are used for counts and reproduction only |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| stored challenge rows | data/desk/challenge/forward.jsonl (874c201244aaa99f) | **1,456 rows, 2026-12-11 .. 2027-01-02, 35 positions, 23 days, short 1,273 / long 183, all challenge3d.v1, none replayed**; keys S, as_of, bar_close, core_verdict, entry, entry_ts, points, price, replayed, side, source, stop, symbol, verdict, version (no outcome field) | CHMOM RB-1, D-CHCARD-CENSUS, CHREST RB-1 |
| verdict cross-tab (points only) | the same rows, `verdict_of` on all / CORE / M_* keys | full intact 475 / at risk 728 / warning 253; **M-only 1,234 / 172 / 50**; CORE 1,081 / 297 / 78; 759 of 981 flagged rows carry no M point | CHMOM (what the version change would do on today's book) |
| point frequencies | the same rows | L_zone 652, L_driver 463, P_oi 419, M_level 351, F_liq 326, F_imb 310, F_cvd 261, M_slope 223, P_funding 220, F_large 188, M_stop 14 | CHREST, CHMOM (M_stop alone is POW) |
| card base rates | data/desk/challenge/base_rates.json | keys version, built, as_of, universe, split, base, core, tests_H-CH3D-2, life, n_trades, n_states, n_base, runtime_s, def (**no value printed**; its 'base' and 'core' cells are printed on desk cards: seen) | CHMOM seen-neighbour disclosure |
| EDGE20 bn stream | stopbn.data.bn_stream + tstop.core.walk_symbol k 4.0 (EDGE20 7b0d5a1); 20 symbols (AAVE, ADA, AVAX, BCH, BNB, BTC, DOGE, DOT, ENA, ETH, FIL, HYPE, LINK, LTC, NEAR, SOL, SUI, UNI, XLM, XRP) | **closed trades longs / shorts: E1 245 / 315, E2 242 / 227, E3 375 / 415, HO 63 / 68**; non-BTC 231 / 296, 229 / 215, 357 / 398, 58 / 64; 6 open; trade keys entry, entry_ms, exit, exit_ms, gap, mae_sigma, net_r, side, sigma, stop, stop_k, symbol, t_entry, why (only symbol, side, entry_ms tallied) | SIDEH, SPECQ, CHMOM, LEADS (CASC2) |
| OIEXH / DRVEXT open-state panel | oiexh.common (211a5f6), drvext (40ee64c); premise files hold checks, power and ip1 keys | open states 40,282 / 33,692 / 49,130 / 13,050 (OIEXH, printed); non-BTC E2 31,427 / E3 46,481 (DRVEXT, printed) | CHMOM, CHREST, CHML |
| BYSTREAM | data/research/bystream/stream.parquet (cc24e2850ee84d56) | 9,371 / 2,375 trades (IDEATION-23) | MEC-DRVHEDGE-BY |
| flow and liquidations | lake flow_1m (permanent), lake liquidations venue=bybit | **liquidations partitions 2026-11 .. 2027-01 (3 months)**; flow_1m from 2026-11 (H-CH3D-1's statement) | MEC-FLOWPTS-R72-F is forward only |
| BTC implied variance per day | optrel/days_BTC (724e9f248ba41f96) | 2,543 rows; columns day, S0, has_e1, rv1, rv2, ok, w1, sig1, tau1, fit_day, fit_hh, n_strikes, rmse, e2, w2, sig2, tau2 | FRISTRAD RB-1 |
| BTC option trade files | data/research/options (89 files, 2020-01 ..) | names only; **no file opened**; read-only use in D-FRISTRAD-P | FRISTRAD |
| COT panel and TFF | cotx/panel (8a389bb3ffc92590; 48,032 report rows, 29 tickers, L52 / L156 / L260, D1 / D4, HL, S_noi / H_noi); cftc/gpe5-46if | **TFF names matching VIX / ETHER / BITCOIN: only 'BITCOIN - CHICAGO MERCANTILE EXCHANGE' (455 rows, 2018-04-10 .. 2026-12-16)**; NQ / ES rows as IDEATION-23 | D-COTCROWD-WIN; the VIX and Ether TFF ideas are DATA |
| alt series sources | data/lake/alt_series | alternative_me, defillama, deribit, deribit_svi, fred | FRAGIL (funding and DVOL via the lake) |
| cotx daily futures | cotx/raw (49 tickers) and daily_r / daily_sigma | as IDEATION-22 / 23 (not re-hashed) | OSA-ABSORB-TAIL cross-asset arm, V11HRP |
| VIX futures TFF, CME Ether TFF, spot ETF flows, stablecoin supply | none | - | DATA (section 9) |

## 3. Method

- **Generation.** Six directions, each walked against the data on disk, the done list, the running programmes (TFMRV, TFFDIV), the queued ones (MLFILT, HOLSTRAD) and the exhausted list:
  1. follow-ups the reports name: the M_*-only verdict (DRVEXT bearing, OIEXH / FCROWD); hedged-R readings and 'the rule seems late against the basket' (SPECLIQ bearing 4); the cascade cut (CLUSEXIT bearing 5); side-stratified and hedged breadth on bn (CLUSBR bearing 5); the Friday short D+1 after D-TCAL-3 (WKDGAP bearing 2); the alts-lag-BTC lead (DRVEXT);
  2. the user's standing priorities: trend (side, residual edge, ratio trend, entry quality, V11 weighting), options (FRISTRAD; the rest routed as DUP), edge-first capital-agnostic (a long-only book; residual edge on the larger venue), COT positioning (D-COTCROWD-WIN; VIX / Ether TFF as data gaps), reflexivity / geometric (funding-crowding breadth; absorption; the zone point; ratio geometry), macro modelling with PCA / clustering (ABSORB's PCA and cluster-count families; V11HRP), many model families and assumption checks (CHML, FRAGIL);
  3. desk numbers a pending decision would change (the challenge version; a side rule for a server book; the card's zone and flow points; a Friday option line; a cap trigger);
  4. crowd-vs-rule leads from the desk (today's card: seven of seven open trades 'at risk' on crowd, level, zone and liquidation points, one momentum point);
  5. data on disk that earlier rounds missed (the stored challenge rows as a verdict census; EDGE20's sides);
  6. honest edge ideas priced at analyst / 3.
- **Screens, in order:** a decision uses the answer; novelty (registry, pending, ledger, rounds 1-23, the running and queued programmes); the exhausted list; data actually on disk (pilot); power from pilot counts; seen data (every candidate checked against printed numbers, including numbers derivable by arithmetic from printed ones, section 5); cost break-even; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-23.
- **Realistic power** from the pilot's counts and real noise already measured: R72 contrasts with DRVEXT's calibrated lines (about +-1.9 t; power 0.48 / 0.69 at -0.20 R72 with a 16-21 % on-share); per-trade net R on bn with sd about 3.5 R (EDGE20's E2 mean +0.85 rests on a few large winners) and a x1.4 design effect for concurrent trades; hedging removes part of the common drift (SPECLIQ); overlays with TSTOPBY's widened lines; QLIKE gains with MACROPC's calibrated spread; effects shrunk by a third (META3); joint power = product over eras; **DCHK22's 0.5 haircut applied to every rule that needs two eras or rests on concurrent states** (CHMOM, SIDEH, CHREST, LEADS, SPECQ's VR split).
- **Statistics (house rules):** log returns and log ratios (the pair series, the hedge), vol-standardised where units do not mislead (VIXTIE's lesson: slopes and R units, never correlations across states); R contrasts with state-time block CR1 t against calibrated lines; paired version differences inside the same worlds; non-inferiority against a stated margin; QLIKE with calibrated no-signal lines; Holm within a programme; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading.
- **Segments.** IS / HO split at 2026-07-01. EDGE20 stream: E1 2021-22, E2 2023-24H1, E3 2024H2-26H1 (2020 trades belong to no era and are reported), HO 2026-07 .. 12-28 (bn1h end); CHMOM / CHREST verdict eras E2 and E3 with E1 an arm (as OIEXH and DRVEXT), SIDEH pooled E1-E3 with an era clause; by stream 2025-02 .. 2026-06 and HO; FRAGIL 2021-26H1 walk-forward origins; V11HRP 2010-26H1; FRISTRAD 2021-22, 2023-24H1, 2024H2-26H1 Fridays; MEC-FLOWPTS-R72-F 2027-01-04 .. 07-01 states.

## 4. What is on disk, what is closed, what is left

| direction | on disk | closed (DUP / done / running / exhausted) | left, and its form here |
|---|---|---|---|
| **the challenge card's open-trade verdict** | stored rows, EDGE20 stream, OIEXH / DRVEXT panel code, card code | full card forward (H-CH3D-1), CORE history (H-CH3D-2: IS inconclusive, HO contradicts), funding (FCROWD), OI (OIEXH), driver level (DRVEXT), F_liq bug (D-CH-FLIQ) | **OSA-CHMOM-NI**, **MEC-CHMOM-R72**, **OVL-CHMOM-ACT**, **MEC-LZONE-R72**, **MEC-FLOWPTS-R72-F**, **OSA-CHML-R72** |
| **spec A's side and residual edge** | EDGE20 stream and book, bn1h | raw side split (WS16, seen), short side forward (H-WS16-16), Bybit hedged split (SPECLIQ) | **MEC-SPECA-SIDEH-BN**, **DIR-SPECA-RESID-BN**, **OVL-SPECA-LONGONLY-BN** |
| **trend quality and the ratio view** | bn1h, EDGE20 walk code | VR regimes at strategy level (H-RG1), residual / cross-sectional momentum (H-PAN1, H-RELX-8), pairs research, DVOL-gated trend (H-TR-22) | **MEC-SPECA-VR-BN**, **DIR-SPECA-RATIO-BN**, **OVL-SPECA-HEXIT-BN** |
| **desk leads on new venues** | BYSTREAM, by1h, EDGE20, frozen clusx | DRVEXT (bn), CLUSEXIT (by) | **MEC-DRVHEDGE-BY**, **MEC-CASC2-BN** |
| **market-level fragility** | lake funding, bn1h universe L, cotx daily_r | stress-cluster trigger by VIX state (VIXTIE null), NQ-variance tag (OSA-NQVAR-TAG), macro PCA for BTC variance (MACROPC null), FUTTAIL's bad-week model | **OSA-FUNDBR-TAIL**, **OSA-ABSORB-TAIL** |
| **futures trend sleeve** | V11 engine (v11u fastv11), cotx | V11U, FUTTAIL, COTR-3 / 5 (crowding-aware cap), HRP on crypto trend (H-TRB-3) | **OVL-V11-HRP**; D-COTCROWD-WIN |
| **options money cases** | option trade files, optrel | tenor VRP (D-PAY-4), weekend / holiday calendar (WKIEV, WKDGAP, HOLOPT), event straddles (EXH), trend-conditional book (H-OPTX-5), HOLSTRAD queued | **MON-FRISTRAD-BTC** (after D-TCAL-3) |
| **COT positioning** | TFF NQ / ES / Bitcoin, cotx panel | COTX, COTR-1..5, TFFBTC, TFFNQ; TFFDIV running | D-COTCROWD-WIN only; VIX and Ether TFF are DATA |

## 5. Screening results

- **D (12):** section 7.
- **VAR (12):**
  1. an M_* + flow verdict (the card without crowd and level points, flow kept) (OSA-CHMOM-NI, arm);
  2. crowd points re-based on the change since entry rather than absolute levels (a post hoc design after three nulls) (OSA-CHMOM-NI, arm, no weight);
  3. book-level alarm breadth (share of open positions M-flagged) against the next 72 h book R (MEC-CHMOM-R72, arm);
  4. stop probability within 72 h by verdict version (the seen P(stop) face; MEC-CHMOM-R72 companion);
  5. a BTC-only hedge and a 30-day-beta hedge instead of the equal-weight basket (MEC-SPECA-SIDEH-BN);
  6. side crossed with cluster and with the coin's trailing volume on bn (MEC-SPECA-SIDEH-BN);
  7. the ratio against ETH or the basket instead of BTC (DIR-SPECA-RATIO-BN);
  8. zone touch vs hold within 72 h as the outcome (MEC-LZONE-R72);
  9. the Bybit cascade cut (seen) beside the bn one (MEC-CASC2-BN, labelled seen);
  10. OI-growth breadth beside funding-crowding breadth (OSA-FUNDBR-TAIL);
  11. hierarchical-clustering effective number of clusters, ridge and PLS on cluster representatives (OSA-ABSORB-TAIL);
  12. logistic, ridge, LightGBM and MLP families (OSA-CHML-R72).
- **DUP (16):** COT crowding aligned with the trend position (H-COTR-3, inconclusive both); speculator positioning reversal and rule books (H-COTX-2 / 6); trend pays more at high DVOL (H-TR-22: IS contradicts); variance-ratio regimes at strategy level (H-RG1: contradicts both; the spec A entry split is kept as MEC-SPECA-VR-BN with its prior cut); tenor / forward VRP and ETH vs BTC 7D VRP (PAYSCAN D-PAY-4); the trend-conditional vol book (H-OPTX-5); the 25d risk reversal as a return signal (H-WS08-9, inconclusive both); funding and basis carry (H-C1, H-WS08-17, H-CARRYX-10 / 11, EDGE19's venue switch); FX and commodity carry (H-COMPA-05 / 06, FUTCARRY); HRP / ERC weighting of crypto trend (H-TRB-3: inconclusive; kept as the futures-sleeve twin at 0.03); a macro-state gate on V11 (FUTTAIL's 16-feature walk-forward model, AUC 0.665 IS and 0.454 on the vol-standardised label); the full card forward and CORE history (H-CH3D-1 / 2); the short side forward (H-WS16-16); MLFILT (queued), TFMRV and TFFDIV (running; TFFDIV carries LF-alone and ES arms); the holiday straddle (HOLSTRAD, queued); OI and funding points on open trades (OIEXH, FCROWD and their -L reads).
- **LOW (2):** the driver point on BTC's own trades (its driver is BTC itself; the point cannot fire); side-stratified cluster breadth on bn (CLUSBR is null after side, and D-CLUSBLOCK found universe-L clusters nearly equal to sectors, so no ranking decision would change).
- **COST (3):** a Sunday D+1 long straddle (WKDGAP: E3 cheapness did not carry into HO; not recommended); options instead of stops on trend trades (carried; unmeasurable until D-TCAL-3); a Friday D+1 short straddle **now** (WKDGAP's gap 0.18 sits below the modelled half-spread break-even until D-TCAL-3; kept only as MON-FRISTRAD-BTC gated on it).
- **POW (3):** M_stop alone (14 of 1,456 stored rows; H-CH3D-2's IS rate 1.3 %); per-coin side traits on bn (20 coins, about 10-20 trades per coin, side and era); CME Ether TFF z156 (the first z would fall in 2024-02 even with the data; DATA anyway).
- **DATA (4):** leveraged funds' VIX-futures short crowding as a VIX-spike / crypto drawdown precursor (TFF VIX rows are not in the file on disk); OSA-COTR-BTC replicated on CME Ether (TFF Ether rows are not on disk); spot BTC ETF daily flows (carried); stablecoin supply (carried).
- **EXH (1):** BTC / ETH event straddles (option monetisation around CPI / FOMC).
- **SEEN (4):**
  - **ETH Friday and Sunday D+1 gaps** (WKDGAP printed the ETH arms: Sundays +0.37 / +0.06, Fridays -0.05 / -0.37): not proposed.
  - **ETH vs BTC 7D VRP** (PAYSCAN printed both rows): not proposed.
  - **The cascade cut on the by stream** (CLUSEXIT printed its sign in both segments): moved to bn (MEC-CASC2-BN), priced with L 0.5.
  - **DRVEXT's hedged R72 at BTC extremes on bn** (printed E2 -0.20, HO -0.08): moved to the by stream (MEC-DRVHEDGE-BY), priced with L 0.5.
- **Checked against printed numbers (the ideation-missed-seen-numbers lesson):** OSA-CHMOM-NI / MEC-CHMOM-R72: H-CH3D-2 printed the CORE verdict's R72 and P(stop) by verdict and the point rates; base_rates.json's momentum cells are printed on cards; no table splits R72 by an M_*-only verdict on bn or compares versions on the same states; EDGE20, OIEXH and DRVEXT printed no momentum split. MEC-SPECA-SIDEH-BN: the raw bn side split is printed (WS16) and the hedged Bybit split (SPECLIQ); no hedged bn split. DIR-SPECA-RESID-BN: EDGE20 printed net R per era (+0.201 / +0.851 / +0.119 / HO +0.887 signal exit); no basket-hedged mean. OVL-SPECA-LONGONLY-BN: post hoc (the raw split implies the direction). MEC-LZONE-R72: no table splits open-state R72 by the zone point (the SRZ programme printed touch / hold rates of zones, not trend R72). MEC-FLOWPTS-R72-F: forward, nothing printed. MEC-DRVHEDGE-BY, MEC-CASC2-BN: see SEEN. MEC-SPECA-VR-BN: H-RG1's strategy-level contradiction is read; no spec A entry split. DIR-SPECA-RATIO-BN / OVL-SPECA-HEXIT-BN: no spec A walk on a ratio series exists. OSA-FUNDBR-TAIL / OSA-ABSORB-TAIL: FCROWD printed trade-level crowding, not breadth; no absorption series was built. OVL-V11-HRP: H-TRB-3 printed crypto-stream weightings; no V11 reweighting. MON-FRISTRAD-BTC: WKDGAP's Friday g (-0.18 IS, -0.175 HO) is printed (the money id's direction is implied by it; monetisation is its own hypothesis).

## 6. Full specifications, top 18 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime | start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MEC-SPECA-SIDEH-BN | SIDEH | mechanical | 0.260 | 2 | 0.9 | 1 | 0.488 | 0.35 | yes (E1-E3 pooled, era clause) | 01-02 after 03:10 |
| 2 | OSA-CHMOM-NI | CHMOM | own structural vs alternative | 0.200 | 2 | 0.85 | 1.5 | 0.370 | 0.30 | yes (E2, E3; E1 an arm) | 01-02 after 03:10 |
| 3 | MEC-CHMOM-R72 | CHMOM | mechanical | 0.233 | 1.5 | 0.85 | 1 | 0.317 | 0.30 | yes (E2, E3; E1 an arm) | 01-02 after 03:10 |
| 4 | MEC-LZONE-R72 | CHREST | mechanical | 0.200 | 1 | 0.7 | 1 | 0.160 | 0.25 | yes (E2, E3; E1 an arm) | after D-LZONE-P |
| 5 | MEC-DRVHEDGE-BY | LEADS | mechanical | 0.167 | 1 | 0.85 | 0.5 | 0.152 | 0.25 | no (2025-02 .. 2026-06, one regime) | any free slot |
| 6 | MEC-CASC2-BN | LEADS | mechanical | 0.167 | 1 | 0.8 | 0.5 | 0.144 | 0.15 | yes (E1-E3 pooled) | any free slot |
| 7 | MEC-SPECA-VR-BN | SPECQ | mechanical | 0.133 | 1 | 0.85 | 0.5 | 0.123 | 0.25 | yes (E1-E3 pooled) | any free slot |
| 8 | MEC-FLOWPTS-R72-F | CHREST | mechanical (forward) | 0.167 | 1 | 0.6 | 1 | 0.120 | 0.15 | yes (a 2027 read of a point first recorded in 2026) | **register before 01-04 00:00 UTC**; read on or after 2027-09-14 |
| 9 | DIR-SPECA-RESID-BN | SIDEH | direction | 0.030 | 3 | 0.9 | 1.5 | 0.111 | 0.25 | yes (E1-E3) | 01-02 after 03:10 |
| 10 | OVL-SPECA-LONGONLY-BN | SIDEH | overlay (post hoc) | 0.030 | 3 | 0.85 | 1 | 0.097 | 0.15 | yes (E1-E3) | 01-02 after 03:10 |
| 11 | OVL-CHMOM-ACT | CHMOM | overlay | 0.030 | 3 | 0.8 | 1 | 0.092 | 0.10 | yes (E1-E3) | after OSA-CHMOM-NI |
| 12 | DIR-SPECA-RATIO-BN | SPECQ | direction | 0.030 | 3 | 0.8 | 1 | 0.092 | 0.15 | yes (E1-E3) | any free slot |
| 13 | OVL-SPECA-HEXIT-BN | SPECQ | overlay | 0.030 | 3 | 0.8 | 1 | 0.092 | 0.15 | yes (E1-E3) | any free slot |
| 14 | OVL-V11-HRP | V11HRP | overlay | 0.030 | 2 | 0.8 | 1 | 0.068 | 0.20 | yes (2010-26H1, 3 periods) | any free slot |
| 15 | MON-FRISTRAD-BTC | FRISTRAD | monetisation | 0.030 | 3 | 0.5 | 1 | 0.065 | 0.15 | yes (3 IS periods) | after D-TCAL-3 (~01-25), gated |
| 16 | OSA-FUNDBR-TAIL | FRAGIL | X beyond Y | 0.020 | 2 | 0.85 | 1 | 0.054 | 0.15 | yes (2021-26H1 origins) | any free slot |
| 17 | OSA-ABSORB-TAIL | FRAGIL | X beyond Y | 0.020 | 2 | 0.85 | 1 | 0.054 | 0.15 | yes (2021-26H1 origins) | any free slot |
| 18 | OSA-CHML-R72 | CHML | X beyond Y | 0.020 | 2 | 0.7 | 1 | 0.048 | 0.15 | yes (E1-E3 walk-forward) | after CHMOM and MLFILT |

Analyst priors are in the CSV (`analyst_prior`). Families are registry labels mapped by research/ledger/trials.yaml (each premise checks with `ledger.family_of`): CHMOM and CHREST take DRVEXT's / OIEXH's label for the measurements (DESKAUD -> FORECAST) and FCROWD's for the overlay (as registered there); SIDEH takes SPECLIQ's label for the mechanical id (DESKAUD -> FORECAST), EDGE20's for the overlay and H-WS16-16's (ws16_trend) for the direction id; SPECQ takes SPECLIQ's for the VR split, EDGE20's for the overlay and ws16_trend for the ratio direction id; LEADS takes DRVEXT's and CLUSEXIT's labels; FRAGIL takes MACROPC's; V11HRP takes V11U's; FRISTRAD takes WKIEV's / HOLOPT's (O6FOMC -> OPTIONS); CHML takes H-WS12-6's. Do not write FORECAST as a registry label. D-ids are descriptive (DESKAUD, no trial count). **Cross-regime** means two or more IS eras, or a 2027 read of a quantity first measured in 2026 or earlier.

---

### 1. MEC-SPECA-SIDEH-BN (SIDEH primary): do spec A's longs beat its shorts on Binance universe L once the alt basket's drift is hedged?

- **Claim.** On EDGE20's frozen stream (stopbn.data.bn_stream, tstop.core.walk_symbol k 4.0, 20 symbols; BTC trades reported as an arm, not pooled), hR = net R minus the leave-one-out equal-weight universe-L basket's log move over the trade's own holding window, signed by side and divided by the trade's initial stop distance (SPECLIQ's construction). **H1: mean hR(shorts) - mean hR(longs) < 0, pooled E1-E3 (non-BTC shorts / longs 296 / 231, 215 / 229, 398 / 357), below the most conservative line, with no era above its q95.** Contradicts iff the pooled difference is above the null's q95 (shorts beat longs hedged: SPECLIQ's original H1 on a second venue). HO reported (64 / 58).
- **Why.** SPECLIQ found the Bybit-only shorts lose to longs by 0.55 R per trade hedged, in every half-year and group; the raw bn split (longs +0.64 vs shorts +0.05 IS, WS16) could still be crypto's up-drift. If the hedged gap also appears on the larger venue across three eras, the asymmetry belongs to the rule on alts (shorts enter late into basket-wide moves, or alt shorts are squeezed), and a long-only or basket-hedged spec A is a book decision for the server; if not, the Bybit result is a young-coin effect.
- **Comparator.** EDGE20's frozen walk and costs; SPECLIQ's hR code (bystream.common) applied to bn bars.
- **Arms.** BTC-only hedge; a trailing 30-day beta hedge; raw net R by side (the money reading, seen in WS16); side x cluster (EDGE20's frozen bn1h clusters); side x the coin's trailing 30-day quote-volume tercile; 2020 trades.
- **Seen.** The raw split (WS16), SPECLIQ's hedged Bybit split, DRVEXT's shorts at -0.11 / -0.19 R72 in E3 / HO (open states). No hedged bn split.
- **PS-1(d).** SPECLIQ's whole-block bootstrap (30-day entry blocks, centred on a planted zero) and placebo-hedge worlds (the basket circularly shifted by >= 90 days); planted gaps of -0.2 and -0.4 R; the most conservative line.
- **Prior.** Analyst 0.45 (SPECLIQ's contradiction is strong and in every group; the raw bn split points the same way; but the bn universe is larger and older coins, and hedging may absorb it) -> 0.30, capped **0.260** (counter-reading: replication 0.30).
- **Realistic power.** Pooled SE of the hedged difference about 0.17 R (sd 3.5 R, design effect 1.4, hedging credit); a shrunk 0.37 R gap is found at about 0.7 pooled; the era clause and DCHK22's haircut give **0.35**.
- **Cost break-even.** None (measurement); the long-only book (item 10) carries the money.
- **Decision changed.** Whether a server spec A book on alts trades both sides, longs only, or hedges the basket (user; risk limits stay hard).
- **Null teaches.** The side asymmetry is Bybit-only (young listings) or drift; keep both sides on the larger venue.

### 2. OSA-CHMOM-NI (CHMOM primary): is a momentum-only open-trade verdict at least as good as the current card?

- **Claim.** EDGE20's stream, OIEXH's open-state panel (every 4h close of an open position >= 24 h old and before its own exit; non-BTC and BTC states; DRVEXT's panel for the driver). For each state, two flags built point in time with challenge3d.v1's own code and thresholds: **F_M** = `verdict_of(points, ("M_level", "M_slope", "M_stop")) != "continuation intact"`; **F_v1** = `verdict_of` over every bar-replayable point (M_level, M_slope, M_stop, P_funding, P_oi, L_driver, and L_zone if D-LZONE-P builds it; the flow and news points are forward only and left out of both). D_X = mean R72(F_X on) - mean R72(F_X off), R72 in H-CH3D-1's unit (OIEXH's construction on bn1h). **H1 (non-inferiority): D_M - D_v1 < +0.05 R72, i.e. the upper calibrated bound of the paired difference lies below +0.05, in E2 and in E3 (both must support); E1 an arm.** Contradicts iff D_M - D_v1 > 0 beyond the calibrated upper line in both eras (the crowd and level points add separating information jointly, though each is noise alone). HO reported.
- **Why.** FCROWD, OIEXH and DRVEXT found three card points that fire on 93-100 % of eventual winners and carry no information about the next 72 h; today any two of them put a healthy trend trade 'at risk', and on the stored rows **759 of 981 flagged states carry no momentum point**. The desk's question (DRVEXT bearing) is whether the open-trade verdict should rest on the M_* points with the crowd and level points as context (challenge3d.v2). A version change needs more than three single-point nulls: points can matter jointly (an interaction the single contrasts cannot see), so the version itself is compared on the same states.
- **Measurement trap.** Near-stop states have a truncated R72 downside and a high stop probability. Both flags contain M_stop / M_level, so the paired difference partly cancels it, but the null's random-walk worlds with the real stop geometry set each line's centre; a fixed-horizon direction arm (side x log move over 72 h / initial risk, the stop ignored) is pre-stated.
- **Comparator.** challenge.py's `score_points` / `verdict_of` (imported read-only, frozen in premise.json); OIEXH / DRVEXT panel code; spec A's signal a and its 6 x 4h slope from the trend_sleeves market frame as the card computes them (D-CHMOM-P reproduces the stored M points).
- **Arms.** An M_* + flow verdict on the 2027 read (VAR 1); crowd points re-based on their change since entry (VAR 2, no weight); P(stop within 72 h) by version (companion; H-CH3D-2's P(stop) face is seen); side-stratified D; BTC-hedged R72 beside net; the own-exit R (rule exit honoured) arm; each version's flagged share of eventual winners (D-CHMOM-P counts).
- **Seen.** H-CH3D-2's CORE table (IS and HO) and the card's printed base-rate cells (section 1). The version comparison on bn states was never printed.
- **PS-1(d).** DRVEXT's A1 families applied to the paired difference (both flags rebuilt in each world: placebo flag series shifted >= 90 days; circular re-pairing B 30 / 90; raw placebo worlds signed and one-sided) plus random-walk price worlds with the real stop geometry; a planted world in which only the M_* points carry a -0.2 R72 effect and the crowd points none (NI must pass) and one in which the crowd points jointly carry -0.2 (NI must fail); the widest line.
- **Prior.** Analyst 0.55 (three single-point nulls make joint information unlikely; but the verdict's RISK_S 2 threshold with more points could still sort states by trend age) -> 0.367, capped **0.200**.
- **Realistic power.** The paired difference is small-variance because the flags overlap; a true difference of -0.03 R72 is found at about 0.55 per era; both eras and DCHK22's haircut give **0.30**.
- **Cost break-even.** None (card version).
- **Decision changed.** challenge3d.v2: the open-trade verdict for spec A on the M_* points, crowd / level / zone points shown as context (desk; a new card version and a new H-CH3D track record).
- **Null teaches.** The crowd and level points carry joint information that the single-point tests missed; keep v1 and look for the interaction.

### 3. MEC-CHMOM-R72 (CHMOM): do the momentum flags carry information about the next 72 h?

- **Claim.** Same panel and F_M. **H1: D_M < 0 below the calibrated line in E2 and in E3 (both), E1 an arm.** Contradicts iff D_M > the upper line in both eras (momentum-flagged states do better: the fading signal marks a pause inside a trend). HO reported.
- **Why.** If the M_* flag is itself noise for R72, a v2 resting on it would be a cosmetic change; the desk would then need a different open-trade question (the rule exit alone). TSTOPX says being under water at 72 h carries information; M_level (a < 0.30) is the card's nearest analogue.
- **Arms.** M_level alone (1 and 2 points); M_slope alone; book-level alarm breadth (VAR 3); the fixed-horizon direction arm; P(stop) companion.
- **Seen.** As item 2 (H-CH3D-2's CORE IS -0.033 includes the M points; base_rates' momentum cells on Bybit 4h).
- **PS-1(d).** As item 2 on the single contrast; the random-walk stop-geometry worlds are decisive here (the mechanical centre may be positive).
- **Prior.** Analyst 0.35 (analyst 0.40 before the seen neighbour; the seen CORE table moved little) -> **0.233**.
- **Realistic power.** On-share about 15-25 % (stored rows 15 %; H-CH3D-2's point rates 0.20 / 0.13); DRVEXT's power at a 16-21 % on-share was 0.48 / 0.69 at -0.20 R72; an M effect nearer -0.3 is plausible; **0.30** after the haircut.
- **Cost break-even.** None (measurement). **Decision changed.** Whether a v2 verdict has any content (desk). **Null teaches.** The card's open-trade verdict has no measurable content for spec A; the signal's own exit is the verdict.

### 4. MEC-LZONE-R72 (CHREST primary): is an open trade worse when an SRZ zone sits just ahead of it?

- **Claim.** Same panel. Z = the card's L_zone: an SRZ zone with confluence >= ZONE_CONF (2) on the favourable side within ZONE_SIG1H (2.0) sigma_1h, replayed point in time from bars (D-LZONE-P decides whether the zone kinds the card uses can be rebuilt from bn1h alone; if a kind needs flow, a bars-only zone set is frozen before any R72). **H1: D_Z = mean R72(Z on) - mean R72(Z off) < 0 in E2 and E3 below calibrated lines.** Contradicts iff D_Z > the upper line in both (zones ahead mark continuation: trend-pushed approaches break zones). HO reported.
- **Why.** The zone point is the card's most frequent (652 of 1,456 stored rows, 45 %) and today flags ATOM, SUI and HYPE. It is the last bar-replayable point never tested; the SRZ forward id (trend-pushed approaches hold less) suggests the crowd's 'level ahead' reading may be backwards for trend trades.
- **Arms.** Zone touch vs hold within 72 h as the outcome (VAR 8); confluence 2 vs >= 3; the zone's SRZ hold probability as a continuous conditioner; side-stratified D.
- **PS-1(d).** DRVEXT's A1 families with placebo zones (the real zone geometry shifted in time); random-walk stop-geometry worlds.
- **Prior.** Analyst 0.30 -> **0.200**. **Realistic power 0.25** (balanced split; zone rebuild noise; haircut). **Cost break-even.** None.
- **Decision changed.** Whether L_zone stays a point in v2 or becomes context (desk). **Null teaches.** Zones ahead do not stop spec A's trends; show them as targets, not warnings.

### 5. MEC-DRVHEDGE-BY (LEADS primary): on the Bybit-only stream, do alts lag when BTC sits at its 72 h extreme in the trade's favour?

- **Claim.** BYSTREAM's frozen stream; states every 4h close of an open trade >= 24 h old; the driver flag = BTC (by1h BTCUSDT) within DRIVER_SIG24 (0.5) sigma_24h of its 72 h extreme in the trade's favour (challenge3d.v1 `driver_block`, replicated as DRVEXT did). hR72 = R72 minus the basket's signed 72 h log move in initial-risk units. **H1: mean hR72(on) - mean hR72(off) < 0 below DRVEXT's calibrated lines, IS (2025-02 .. 2026-06).** Contradicts iff above the upper line. HO reported.
- **Why.** DRVEXT's unregistered lead: on bn, hedged R72 fell by 0.20 in E2 (bare t -3.8) and 0.08 in HO when BTC was extended in the trade's favour, while net R72 did not (alts lag BTC's extension). If true on a second venue, the card's driver line should read 'the alt is lagging BTC's move' as a hedging note, not a bounce warning.
- **Seen.** The bn numbers (E1 / E3 opposite, +0.07 / +0.01). Nothing on by.
- **Prior.** Analyst 0.25 (one era of four on bn, the other IS eras flat) -> **0.167**. **Realistic power 0.25** (one regime, same-day clustering, haircut). **Cost break-even.** None.
- **Decision changed.** The wording of the card's driver line (desk); a hedge note for alt positions when BTC runs (user). **Null teaches.** E2's hedged gap was era noise; the driver line carries nothing either way.

### 6. MEC-CASC2-BN (LEADS): on bn, is an open trade worse after two or more same-cluster mates stop out at once?

- **Claim.** EDGE20's stream with its frozen bn1h clusters (clusx frozen.py); a cascade at close c = two or more same-direction mates in the trade's cluster stopped within the 4h bar ending at c; states = open trades >= 24 h old at such closes vs at closes after exactly one mate's stop (CLUSEXIT's comparator) and vs placebo-cluster cascades. **H1: mean R72(cascade) - mean R72(one-stop) < 0 below CLUSEXIT's widest line, E1-E3 pooled.** Contradicts iff above the upper line. HO reported.
- **Why.** CLUSEXIT's only consistent cut (by stream, both segments negative, seen); if cascades carry information on a venue nobody split, a cascade risk note or a one-shot exit test is warranted; if not, the Bybit cut was noise.
- **Prior.** Analyst 0.25 -> **0.167**. **Realistic power 0.15** (rare events on 20 coins; D-CLUSBLOCK: universe-L clusters are nearly sectors, so cascades are sector sell-offs). **Decision changed.** A cascade risk note on the card (desk). **Null teaches.** Shared stops are timing, not information, on both venues.

### 7. MEC-SPECA-VR-BN (SPECQ primary): do spec A entries made in a trending microstructure earn more hedged R?

- **Claim.** EDGE20's stream; VR = Var(24 h log returns) / (24 x Var(1 h log returns)) over the 7 days before entry (H-RG1's definition), from bn1h. **H1: mean hR (VR > 1.2) - mean hR (VR < 1.0) > 0 above SPECLIQ's whole-block line, pooled E1-E3, no era below q05.** Contradicts iff below q05 (entries in choppy microstructure do better: a fresh break from a range). HO reported.
- **Why.** A geometric view of trend quality: a path whose daily variance exceeds the sum of its hourly variances is persistent; spec A's entry could use it as a filter on alts. H-RG1 contradicted at the strategy-family level on old data, so the prior is low; the spec A entry split on the larger venue is unmeasured.
- **Arms.** 30-day window; VR tercile slope; side-stratified.
- **Prior.** Analyst 0.20 -> **0.133**. **Realistic power 0.25.** **Cost break-even.** A filter changes no cost per trade. **Decision changed.** An entry-quality filter for a server spec A book (user). **Null teaches.** Microstructure persistence at entry does not sort spec A's trades (H-RG1's verdict extends to entries).

### 8. MEC-FLOWPTS-R72-F (CHREST): forward, do the card's flow points mark worse next-72 h outcomes?

- **Claim.** EDGE20's frozen 2027 stream on the lake's Bybit universe-L bars (as MEC-OIEXH-R72-L / MEC-DRVEXT-R72-L), states at 4h closes 2027-01-04 .. 07-01; flow points F_imb, F_cvd, F_large, F_liq computed with challenge3d.v1's code from lake flow_1m and liquidations as of each close (F_liq as coded and, as an arm, with a USD 5,000 floor per D-CH-FLIQ). F = any flow point on. **H1: D_F = mean R72(F on) - mean R72(F off) < 0 below the premise's lines, read on or after 2027-09-14.** Contradicts iff above the upper line. Each point reported.
- **Why.** The flow points are the card's forward-only half (flow_1m from 2026-11, liquidations from 2026-11) and today flag HYPE ('squeeze of our side'); they enter no CORE test. Registering them now, before any 2027 state, gives the v2 decision its flow answer in the same window as the OI and driver later reads.
- **Prior.** Analyst 0.25 (flow points measure the same 'trend has run' state as the crowd points) -> **0.167**. **Realistic power 0.15** (about 40 positions in six months). **Start.** **Register before 2027-01-04 00:00 UTC** after D-FLOWPTS-P. **Decision changed.** Whether v2 keeps the flow points (desk). **Null teaches.** The card's flow reading is context, not a warning; the forward card reduces to momentum.

### 9. DIR-SPECA-RESID-BN (SIDEH): does spec A on bn alts earn beyond the basket?

- **Claim.** EDGE20's stream, non-BTC trades, hR as item 1. **H1: mean hR per trade > 0, pooled E1-E3, above the centred whole-block line, no era below q05.** Contradicts iff below q05. HO reported.
- **Why.** Edge-first: if spec A's R on alts is basket beta (long in basket up-trends, short in down-trends), a trend on BTC / ETH or the basket would carry the same money with far more capacity (DCHK22: spec A is small below 10-15k per trade); residual edge is what justifies trading 19 alts.
- **Arms.** Longs and shorts separately; BTC-only hedge; gross of costs.
- **Prior.** Analyst 0.40 -> 0.133, capped **0.030** (a return claim). **Realistic power 0.25.** **Cost break-even.** Net of the stream's costs; a hedge leg adds one taker round trip on the basket (about 0.01-0.03 R per trade). **Decision changed.** Whether the server's trend book trades alts at all or a BTC / ETH / basket trend (user). **Null teaches.** Spec A on alts is basket beta; capacity argues for the basket.

### 10. OVL-SPECA-LONGONLY-BN (SIDEH): does a long-only spec A book beat the two-sided book?

- **Claim.** EDGE20's 3-slot book (edge20.book.run_book, first-come, the frozen clause), longs only vs both sides; D = R per day. **H1: D > 0 above EDGE20's widened design-null lines, pooled E1-E3.** Contradicts iff below the lower line. 10 slots an arm. HO reported.
- **Prior.** Analyst 0.25 (post hoc: the raw split is seen) -> 0.083, capped **0.030**. **Realistic power 0.15.** **Cost break-even.** Fewer trades lower costs; the idle slot earns nothing. **Decision changed.** A long-only sleeve (user; H-WS16-16 reads the short side forward). **Null teaches.** Shorts diversify the book even when they earn less.

### 11. OVL-CHMOM-ACT (CHMOM): does the M_*-only advisory action pay?

- **Claim.** EDGE20's trades; at the first 4h close where the M_*-only verdict reads 'reversal warning', scale out half (the card's action for M_level 2); D = net R per trade (overlay - signal exit). **H1: D > 0 above TSTOPBY's widened design-null t lines.** Contradicts iff below the lower line. 'Tighten stop' (stop to 1.5 sigma_4h) an arm.
- **Prior.** Analyst 0.15 (FCROWD / OIEXH: exits at card points cut winners; the M warning sits just before the rule exit at a < 0) -> 0.05, capped **0.030**. **Realistic power 0.10.** **Cost break-even.** One extra taker leg (about 0.02 R per affected trade). **Decision changed.** The card's advisory action text in v2 (desk). **Null teaches.** Act on the rule exit; the card's warning adds no money.

### 12. DIR-SPECA-RATIO-BN (SPECQ): does spec A on ln(alt / BTC) earn as a pair?

- **Claim.** Hourly ratio series ln(P_alt / P_BTC) from bn1h closes (ratio bars' highs and lows from closes, an arm with synthetic extremes); spec A walked by tstop.core.walk_symbol at k 4.0 on the ratio; each trade is long (short) the alt and short (long) BTC at equal notional, net of both legs' costs. **H1: mean net R per pair trade > 0, pooled E1-E3, above the centred whole-block line and the no-signal-pair worlds (ratios built from circularly shifted BTC legs), no era below q05.** Contradicts iff below q05. HO reported.
- **Why.** The user's spread rule (log ratios) and SPECLIQ's bearing ('the rule seems late against the basket'): trend on relative price is the market-neutral form of spec A and removes the drift that confounds side.
- **Prior.** Analyst 0.20 -> 0.067, capped **0.030**. **Realistic power 0.15.** **Cost break-even.** Two legs double the cost per trade (about 0.04-0.08 R). **Decision changed.** A market-neutral spec A sleeve (user). **Null teaches.** Spec A's money on alts is directional, not relative.

### 13. OVL-SPECA-HEXIT-BN (SPECQ): exit when the trade's alt / basket ratio signal turns

- **Claim.** Raw spec A entries; exit at the first 4h close where spec A's a on ln(alt / basket) crosses 0 against the trade, or at the signal exit if earlier; D = net R per trade (overlay - signal exit). **H1: D > 0 above TSTOPBY's widened lines.** **Prior.** Analyst 0.15 -> **0.030**. **Realistic power 0.15.** **Cost break-even.** Exits move, no extra legs. **Decision changed.** A hedged exit for alt trades (user; Rust). **Null teaches.** Lateness against the basket is not where spec A loses.

### 14. OVL-V11-HRP (V11HRP): hierarchical-clustering risk budgets for the futures trend sleeve

- **Claim.** V11's fast engine (v11u fastv11, 46 markets); monthly walk-forward weights by HRP on trailing 252-day correlations (single linkage as H-TRB-3; Ward an arm) vs V11's current weights; same signals. **H1: net Sharpe (HRP) - net Sharpe (V11) > 0 above the more conservative of the random-partition placebo line and the paired stationary block bootstrap, pooled 2010-26H1, no period (2010-18, 2019-22, 2023-26H1) below q05.** Worst-5 % week an arm.
- **Why.** The user's clustering priority on the sleeve that carries most of v1c's futures risk; H-TRB-3 left an HRP lead on crypto trend.
- **Prior.** Analyst 0.20 -> **0.030**. **Realistic power 0.20.** **Cost break-even.** Turnover from reweighting under about 0.5 bp per futures round trip. **Decision changed.** V11's weighting inside Book v1c (user). **Null teaches.** Clustering adds nothing to inverse-vol weights in a trend sleeve.

### 15. MON-FRISTRAD-BTC (FRISTRAD): sell the Friday BTC D+1 straddle at real prints

- **Claim.** On Fridays 2021-26H1 with ok w1, NFP / CPI / FOMC Fridays excluded (WKDGAP's 105 / 78 / 104; HO 24), sell the D+1 ATM call and put at 08:00 UTC at the best bid among real Deribit prints within 08:00-08:30 (aggressor side as H-VOLS-2), delta-hedge hourly with the perp at taker cost, hold to the Saturday 08:00 expiry. **H1: mean net P&L per Friday in premium units > 0 above the Friday-block bootstrap line and the pseudo-Friday (Tue-Thu) worlds (the more conservative), IS.** Contradicts iff below the lower line. HO reported.
- **Why.** WKDGAP: Friday D+1 is rich by about 0.18 in log variance IS; monetisation is its own hypothesis. **Gate.** Register only if D-TCAL-3's Friday half-spread is well below 0.18 of D+1 variance (WKDGAP bearing 2); otherwise leave it COST.
- **Prior.** Analyst 0.20 -> **0.030**. **Realistic power 0.15.** **Cost break-even.** 0.18 in log variance is about 9 % of premium; half-spread plus hedging must stay below it. **Decision changed.** Whether a Friday short-vol line enters forward paper (user). **Null teaches.** The Friday premium does not survive real fills; keep it as an option-cost line.

### 16. OSA-FUNDBR-TAIL (FRAGIL primary): does market-wide funding crowding forecast the alt basket's downside beyond HAR-RS?

- **Claim.** B_f(t) = share of universe-L coins whose funding sits at or above p90 of its own last 200 prints (the card's window) at each 8 h print; target = the equal-weight basket's next-72 h downside semivariance. Walk-forward HAR-RS with and without B_f (monthly origins 2021-26H1). **H1: QLIKE(with) < QLIKE(without) beyond the calibrated no-signal line (B_f circularly shifted by >= 1 year; AAFT surrogates).** Contradicts iff worse beyond the line. HO reported.
- **Why.** Reflexivity: FCROWD found trade-level crowding uninformative for spec A because a running trend is always crowded; market-wide crowding breadth is a different object (leverage built across the book) and could trigger a group cap.
- **Arms.** OI-growth breadth (VAR 10); p10 (short crowding) breadth; a logistic for P(basket 72 h < -2 sigma_HAR).
- **Prior.** Analyst 0.20 -> 0.067, capped **0.020**. **Realistic power 0.15.** **Cost break-even.** None (a cap trigger). **Decision changed.** A crypto group cap trigger (user; at-risk). **Null teaches.** Crowding breadth is priced in realised variance; scale caps to variance alone (BTCNQ2's default).

### 17. OSA-ABSORB-TAIL (FRAGIL): does the absorption ratio forecast downside beyond HAR-RS?

- **Claim.** AR(t) = share of variance in the first 1 (and 3) principal components of the trailing 60-day correlation matrix, two versions: universe-L crypto daily (bn1h) and cross-asset (cotx daily_r, 29 futures). Target and walk-forward as item 16 (basket downside semivariance; NQ_F downside semivariance an arm). **H1: QLIKE gain beyond the calibrated no-signal line; Forbes-Rigobon: a constant-correlation world with the real volatility and heavy tails must give no gain.** Families with assumption checks (stationarity of AR by ADF + KPSS, VIF among regressors): PCA AR, the hierarchical-clustering effective number of clusters, ridge / PLS on MACROPC-style cluster representatives (VAR 11).
- **Prior.** Analyst 0.20 -> **0.020**. **Realistic power 0.15.** **Decision changed.** As item 16. **Null teaches.** Rising correlation is vol in disguise; variance scaling is enough.

### 18. OSA-CHML-R72 (CHML): does a walk-forward model of the card's features beat the M_* score?

- **Claim.** CHMOM's panel; features known at each state (a, slope, stop_sig, fund_pct, dln_oi_24h, fav_sig_24h, the driver gap, the zone distance, side); yearly walk-forward with a 30-day purge and embargo; logistic (L2), ridge LPM, LightGBM (depth 3, 200 trees), a 1-hidden-layer MLP (16 units, 5 seeds) predicting R72 < 0. **H1: log loss (best pre-named family, chosen inside the training folds) < log loss of a logistic on the M_* score alone, beyond the null of the whole pipeline re-run on labels circularly shifted by >= 90 days within symbol, pooled E1-E3.** Checks: calibration (reliability, Brier vs base rate), VIF, coefficient stability across origins, permutation importance inside folds only, seed variance.
- **Prior.** Analyst 0.10 -> **0.020** ('X beyond Y'). **Realistic power 0.15.** **Start** after CHMOM (shares the panel) and MLFILT, 02:00-20:00 UTC, `--mb 1200`. **Decision changed.** Whether a model-based card point is worth a version (desk). **Null teaches.** The card's replayable features hold nothing beyond momentum, in any family.

## 7. Exact checks (no prior; descriptive)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-CHMOM-P** | CHMOM | Do the M points replay point in time, how often does each version flag, and how often does it flag eventual winners? | spec A a and slope at each 4h close on bn; RB-1: the stored rows' M points (a, slope, stop_sig) on the 1,456 rows, OIEXH's state counts, the pilot's cross-tab; F_M / F_v1 on-shares per era; each version's share of eventual winners flagged at least once (counts, no R72); the stop-geometry worlds' mechanical centre; the null families' sizes | EDGE20 stream, bn1h, stored rows | CHMOM premise (power, centre) |
| 2 | **D-CHCARD-CENSUS** | CHMOM | What would v2 print on the desk's stored book? | the 1,456 rows under v1 full, CORE, M_*-only and M_* + flow: verdict, action class (`action_of`), per-position hours in 'at risk', the points behind each flagged row (counts only) | stored rows, challenge.py | the v2 card text (desk) |
| 3 | **D-SIDEH-P** | SIDEH | Does the stream reproduce and does the hedge build? | RB-1: EDGE20's 560 / 469 / 790 / 131 trades and the pilot's side counts; SPECLIQ's hR code on by (-0.55 R, a code check); the leave-one-out basket; null sizes; the long-only book's admission counts | EDGE20, BYSTREAM, bn1h | SIDEH premise |
| 4 | **D-LZONE-P** | CHREST | Can the card's zone point be rebuilt from bars on history? | replay `pivots` / SRZ kinds on bn1h; RB-1: L_zone on the 652 stored rows (Bybit bars); which kinds need flow; a frozen bars-only zone set if needed; on / off state counts per era | bn1h, by1h, stored rows | MEC-LZONE-R72 (feasibility) |
| 5 | **D-FLOWPTS-P** | CHREST | Do the flow points reproduce and what power does the 2027 window give? | F_imb / F_cvd / F_large / F_liq on stored rows from lake flow_1m and liquidations (RB-1: 310 / 261 / 188 / 326); the F_liq floor arm; flow coverage per symbol; forward power from the 2026-11 .. 12 series shifted by whole days | lake flow_1m, liquidations, stored rows | MEC-FLOWPTS-R72-F (register before 01-04) |
| 6 | **D-LEADS-P** | LEADS | How many driver-on states exist on by, and how many cascades on bn? | the driver replica on by1h BTCUSDT (RB-1: DRVEXT's bn replica on 400 points); on / off counts; cascade closes and affected open trades on bn with frozen clusters; CLUSEXIT's by counts as RB-1 | BYSTREAM, by1h, EDGE20, clusx | LEADS premise |
| 7 | **D-SPECQ-P** | SPECQ | Do VR at entry and the ratio walk build? | VR coverage at entries (RB-1: H-RG1's definition); ratio bars and a spec A walk on them (trade counts per era); the exit overlay's affected-trade counts | bn1h, EDGE20 | SPECQ premise |
| 8 | **D-FRAGIL-P** | FRAGIL | Do the breadth and absorption series build point in time? | funding coverage per coin (200-print windows), AR series per window, tail-event counts, RB-1: MACROPC's HAR losses; the no-signal and AAFT worlds' sizes | lake funding, bn1h, cotx daily_r | FRAGIL premise |
| 9 | **D-COTCROWD-WIN** | V11HRP | Is 'crowded with the trend' simply the normal state of a mature futures trend, as the card's points were for spec A? | share of V11 winning trend legs during which COT |z156| >= 1.5 sat on the position's side at least once, and median days from entry (counts; the TradFi twin of FCROWD's 93-97 %) | cotx panel, V11 engine | a reading rule for COTR-style crowding caps (desk) |
| 10 | **D-V11HRP-P** | V11HRP | Does the V11 engine reproduce and how stable are the clusters? | RB-1: V11U's IS Sharpe 0.566; cluster counts and adjusted Rand index across monthly origins | cotx, V11 engine | V11HRP premise |
| 11 | **D-FRISTRAD-P** | FRISTRAD | Are there real prints to fill Friday straddles? | per Friday: D+1 ATM call / put prints within 08:00-08:30 UTC, aggressor split, spread proxy (counts only; shares HOLSTRAD's census code); RB-1: WKDGAP's Friday g | options (read-only), optrel | FRISTRAD premise (after D-TCAL-3) |
| 12 | **D-CHML-P** | CHML | Do the features build and does the pipeline fit a light slot? | feature coverage per origin; RAM / runtime under `--mb 1200`; the shifted-label pipeline's size | CHMOM panel | CHML premise |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, 2-3 at a time)

**No heavy job in the BiG360 nightly window (about 21:00 .. 01:30 UTC).** Every item below is light; CHML (up to 1.2 GB) runs only 02:00-20:00 UTC and never beside TFMRV or MLFILT.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **CHREST part 1**: D-FLOWPTS-P, register MEC-FLOWPTS-R72-F | **01-02 after 03:10 .. 01-03 23:59** | light, `--mb 600`; minutes | before 2027-01-04 00:00 UTC or it loses the shared 2027 window |
| 2 | **CHMOM**: D-CHMOM-P, D-CHCARD-CENSUS; register three ids; run | 01-02 after 03:10 | light, `--mb 1000`; about 1-2 h | reuses OIEXH / DRVEXT panel code and lines; IP-1 later read MEC-CHMOM-R72-L (same 2027 window) if HO power < 0.5 |
| 3 | **SIDEH**: D-SIDEH-P; register three ids; run | when a slot frees (TFMRV, TFFDIV running) | light, `--mb 800`; about 1 h | EDGE20 walk takes about 3 minutes |
| 4 | **LEADS**: D-LEADS-P; register two ids; run | any free slot | light, `--mb 1000`; about 1 h | |
| 5 | **CHREST part 2**: D-LZONE-P; register MEC-LZONE-R72; run | after CHMOM (shares the panel) | light, `--mb 1000`; about 1 h | stops at D-LZONE-P if zones need flow on history |
| 6 | **SPECQ**: D-SPECQ-P; register three ids; run | any free slot | light, `--mb 800`; about 1 h | |
| 7 | **FRAGIL**: D-FRAGIL-P; register two ids; run | any free slot | light, `--mb 800`; under 1 h | |
| 8 | **V11HRP**: D-V11HRP-P, D-COTCROWD-WIN; register; run | any free slot | light, `--mb 800`; under 1 h | |
| 9 | **CHML**: D-CHML-P; register; run | 02:00-20:00 UTC, after CHMOM and MLFILT | light, `--mb 1200`, 1 thread; 1-2 h | alone or beside one light job |
| 10 | **FRISTRAD**: D-FRISTRAD-P; register only if gated; run | after D-TCAL-3 (~01-25) | light, `--mb 1000` | beside HOLSTRAD (same print census code) |

TFMRV and TFFDIV (running) and MLFILT (queued after TFMRV) come first; with two of them running, one more light programme at a time keeps 1.2 GB free.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **CFTC TFF for VIX futures and CME Ether** (new; the TFF file on disk holds NQ, ES and Bitcoin only) | KB | MEC-TFFVIX-SPIKE (leveraged funds' VIX-short crowding as a spike / crypto drawdown precursor, 2009-26, cross-regime) and REP-COTR-ETH (OSA-COTR-BTC on CME Ether; first z156 in 2024) | medium (the best COT ideas this round wait on it) |
| 2 | **BTC option fits for 2027** (carried; the day file ends 2026-12-17) | about 5 MB a month | WKDGAP / WKIEV / HOLOPT -L reads; FRISTRAD's later read; AUD-SVIX-INPUT 01-27 | medium (first need 01-27) |
| 3 | **bn1h refresh** (carried; DCHK22: first need 02-03) | about 0.2 GB | SIDEH / CHMOM / SPECQ / LEADS HO extension past 12-28; 22 registered reads | medium |
| 4 | **by1h / by4h refresh through 2027-09** (carried) | about 0.5-1 GB | MEC-DRVHEDGE-BY-L and the Bybit-only -L reads (8 blocked) | medium |
| 5 | **flow_3s keep / archive** (carried; 14 reads on 02-03) | archive | the 02-03 reads; not this round's forward id (flow_1m is permanent) | **high** (DCHK22) |
| 6 | **Spot BTC ETF daily flows; stablecoin supply** (carried) | KB | reflexivity lines | low |
| 7 | **Disk** (carried, queue 000 / 12g) and the off-disk option-history copy (carried) | - | every 2027 read; irreplaceable data | **high** |

## 10. Below the cut (kept for later rounds)

- IP-1 later reads if the premises confirm thin holdouts: **MEC-CHMOM-R72-L** and OSA-CHMOM-NI-L on the 2027 states (lake Bybit bars, the card's own venue; register before 01-04 00:00 UTC to share MEC-DRVEXT-R72-L's window), MEC-SPECA-SIDEH-BN-L on the 2027 stream (needs gap 3 or the lake's Bybit universe-L bars), MEC-LZONE-R72-L.
- **challenge3d.v2** (M_* verdict, crowd / level / zone points as context): only after OSA-CHMOM-NI and MEC-CHMOM-R72, and with MEC-FLOWPTS-R72-F registered; a new H-CH3D track record.
- A long-only or basket-hedged spec A sleeve on the server: after SIDEH and its -L read; capacity per DCHK22.
- MEC-TFFVIX-SPIKE and REP-COTR-ETH: after gap 1.
- A Friday short straddle in forward paper: after FRISTRAD and D-TCAL-3.
- A fragility cap trigger: only if FRAGIL beats variance scaling out of sample, and after a user decision on a group cap at all.

## 11. Caveats

- **Survival here licenses a card version, a side rule, a context line, a risk note or a cap trigger, not edges.** The overlays, the direction ids, the monetisation id and the 'X beyond Y' ids are priced as what they are (0.02-0.03).
- **CHMOM's neighbour is seen.** H-CH3D-2 printed the CORE verdict's R72 by verdict, and the card prints base-rate cells for momentum buckets on every card. The bn states, the paired version comparison and the 2027 read are unseen; MEC-CHMOM-R72's analyst prior was cut for it.
- **R72 is floored at the stop in initial-risk units**: flags that mark near-stop states can look better in mean R72 with no information. Every CHMOM / CHREST line is centred on random-walk worlds with the real stop geometry, and a fixed-horizon direction arm is pre-stated.
- **Four programmes read EDGE20's stream** (SIDEH, CHMOM, SPECQ, LEADS' CASC2) and two read OIEXH's panel (CHMOM, CHREST): their ids are not independent; Holm runs within each programme and the family count carries them all.
- **The side split is confounded with drift**; the registered statistic is hedged, the raw split is seen and reported for money only.
- **MEC-DRVHEDGE-BY and MEC-CASC2-BN re-ask leads seen on other venues** (L 0.5); a pass would be a replication of a lead, not a discovery.
- **Carry, options and COT are nearly mined out on disk**; this round says so rather than proposing variants of registered ids (section 5, DUP). The new COT questions need gap 1.
- **Pilot mistake (disclosed).** The second pilot script's zone-by-side tally read integer points as dictionaries and printed 'zone off' for every stored row; the first script's L_zone count (652 of 1,456) is the one used. EDGE20's walk computed trades in memory (net_r exists in the dicts); only side, entry time and symbol were tallied. Every data read ran under the governor, but **one bare interpreter call ran outside it** (`python3 --version` in a shell line while locating lines to edit in this file): a no-op that read nothing and exited at once (the diary's mistake note).

## 12. Raw idea index (75)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | hedged shorts vs longs on the bn stream | KEEP | MEC-SPECA-SIDEH-BN |
| R02 | M_*-only verdict non-inferior to the current card | KEEP | OSA-CHMOM-NI |
| R03 | M_* flag and the next 72 h | KEEP | MEC-CHMOM-R72 |
| R04 | the SRZ zone point and the next 72 h | KEEP | MEC-LZONE-R72 |
| R05 | alts lag BTC's extension, Bybit-only stream | KEEP | MEC-DRVHEDGE-BY |
| R06 | cluster stop cascade on bn | KEEP | MEC-CASC2-BN |
| R07 | variance ratio at spec A entry | KEEP | MEC-SPECA-VR-BN |
| R08 | flow points forward | KEEP | MEC-FLOWPTS-R72-F |
| R09 | residual (basket-hedged) edge of spec A on bn alts | KEEP | DIR-SPECA-RESID-BN |
| R10 | long-only spec A book | KEEP | OVL-SPECA-LONGONLY-BN |
| R11 | the M_*-only advisory action | KEEP | OVL-CHMOM-ACT |
| R12 | spec A on ln(alt / BTC) as a pair | KEEP | DIR-SPECA-RATIO-BN |
| R13 | exit on the alt / basket ratio signal | KEEP | OVL-SPECA-HEXIT-BN |
| R14 | HRP risk budgets for V11 | KEEP | OVL-V11-HRP |
| R15 | Friday D+1 short straddle at real prints | KEEP | MON-FRISTRAD-BTC |
| R16 | funding-crowding breadth vs basket downside | KEEP | OSA-FUNDBR-TAIL |
| R17 | absorption ratio vs downside | KEEP | OSA-ABSORB-TAIL |
| R18 | walk-forward model of card features | KEEP | OSA-CHML-R72 |
| R19-R30 | CHMOM premise; stored-card v2 census; SIDEH premise; zone replay; flow points premise; LEADS premise; SPECQ premise; FRAGIL premise; COT crowding on V11 winners; V11 engine and clusters; Friday print census; CHML premise | D | D-CHMOM-P, D-CHCARD-CENSUS, D-SIDEH-P, D-LZONE-P, D-FLOWPTS-P, D-LEADS-P, D-SPECQ-P, D-FRAGIL-P, D-COTCROWD-WIN, D-V11HRP-P, D-FRISTRAD-P, D-CHML-P |
| R31 | M_* + flow verdict | VAR | OSA-CHMOM-NI |
| R32 | crowd points re-based on change since entry | VAR | OSA-CHMOM-NI (no weight) |
| R33 | book-level alarm breadth | VAR | MEC-CHMOM-R72 |
| R34 | stop probability by version | VAR | MEC-CHMOM-R72 (seen face) |
| R35 | BTC-only and beta hedges | VAR | MEC-SPECA-SIDEH-BN |
| R36 | side x cluster, side x volume | VAR | MEC-SPECA-SIDEH-BN |
| R37 | ratio vs ETH or the basket | VAR | DIR-SPECA-RATIO-BN |
| R38 | zone touch vs hold outcome | VAR | MEC-LZONE-R72 |
| R39 | Bybit cascade cut beside bn | VAR | MEC-CASC2-BN (seen arm) |
| R40 | OI-growth breadth | VAR | OSA-FUNDBR-TAIL |
| R41 | cluster count, ridge / PLS families | VAR | OSA-ABSORB-TAIL |
| R42 | logistic / ridge / LightGBM / MLP | VAR | OSA-CHML-R72 |
| R43 | COT crowding aligned with the trend | DUP | H-COTR-3 |
| R44 | speculator positioning reversal / rule books | DUP | H-COTX-2 / 6 |
| R45 | trend pays more at high DVOL | DUP | H-TR-22 |
| R46 | variance-ratio regimes at strategy level | DUP | H-RG1 (entry split kept as R07) |
| R47 | forward / tenor VRP | DUP | D-PAY-4 |
| R48 | trend-conditional vol book | DUP | H-OPTX-5 |
| R49 | 25d risk reversal as a return signal | DUP | H-WS08-9 |
| R50 | funding and basis carry | DUP | H-C1, H-WS08-17, H-CARRYX-10 / 11, EDGE19 |
| R51 | FX and commodity carry | DUP | H-COMPA-05 / 06, FUTCARRY |
| R52 | HRP on crypto trend | DUP | H-TRB-3 (futures twin kept as R14) |
| R53 | macro-state gate on V11 | DUP | FUTTAIL |
| R54 | full card forward; CORE history | DUP | H-CH3D-1 / 2 |
| R55 | short side forward | DUP | H-WS16-16 |
| R56 | ML filter on by; transformer for young coins; AM vs LF TFF | DUP | MLFILT (queued), TFMRV, TFFDIV (running) |
| R57 | holiday D+1 short straddle | DUP | HOLSTRAD (queued) |
| R58 | OI and funding points on open trades | DUP | OIEXH, FCROWD and -L reads |
| R59 | driver point on BTC's own trades | LOW | cannot fire |
| R60 | side-stratified cluster breadth on bn | LOW | CLUSBR null after side; clusters ~ sectors on universe L |
| R61 | Sunday D+1 long straddle | COST | WKDGAP: HO fair; not recommended |
| R62 | options instead of stops on trend trades | COST | unmeasurable until D-TCAL-3 |
| R63 | Friday D+1 short straddle now | COST | gap below break-even until D-TCAL-3 (R15 gated) |
| R64 | M_stop alone | POW | 14 of 1,456 rows |
| R65 | per-coin side traits on bn | POW | 10-20 trades per coin, side and era |
| R66 | CME Ether TFF z156 | POW | first z 2024-02 (and DATA) |
| R67 | VIX-futures TFF short crowding | DATA | gap 1 |
| R68 | OSA-COTR-BTC on CME Ether | DATA | gap 1 |
| R69 | spot ETF flows | DATA | gap 6 |
| R70 | stablecoin supply | DATA | gap 6 |
| R71 | BTC / ETH event straddles | EXH | CPI / FOMC option monetisation |
| R72 | ETH Friday / Sunday D+1 gaps | SEEN | WKDGAP printed the ETH arms |
| R73 | ETH vs BTC 7D VRP | SEEN | PAYSCAN printed both |
| R74 | cascade cut on by | SEEN | CLUSEXIT printed; moved to bn (R06) |
| R75 | hedged R72 at BTC extremes on bn | SEEN | DRVEXT printed; moved to by (R05) |
