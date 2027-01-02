# IDEATION-28 2027-01-02g: what the user's v6 paper-book rules do to the trend book (daily loss stop, same-side crowding, funding drag, the live 5-slot mirror), the per-coin haircut on Bybit-only spec A, weekend entries on unseen data, crypto vol calibration by DVOL, and three passive 2027 reads (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the fourteenth round priced under charter v4. Section 7 lists 11 exact checks (D-ids) that need no prior. **No governed job may start inside the BiG360 nightly window (20:45 .. 01:30 UTC).** Programmes run at `--mb 600-700`, light slots, at most two at a time, and yield to desk loops. This round was written 19:15-20:40 UTC on 01-02; its pilot was two light count scripts and one power script under the governor (rc 0, each well under 600 MB). **One deadline binds** (section 8): FWD-V6V5-F and the D-GATEX11-STATUS annotation must be settled before the first clean v6 weekend entry window (TradFi weekend from Friday 2027-01-08 evening), because v6 weekend entries of zoo_ew / bookv1_specA started with session S20270102-2000 inside today's window.

**Provenance.**
- **Inputs read:**
  - CLAUDE.md, the charter v4 paragraph of research/PIPELINE.md and research/reports/meta4_2026-12-30.md (caps as restated in the round's brief);
  - research/PIPELINE.md as of 19:14 UTC (running: this round only); every Done row dated 2027-01-02 (REALRT, DESC27, BOOKRES, VIXST, the user's paper-book rule row, HLAUD, TIERSHR, the two desk-ops rows, IDEATION-27, DEADZ, CTRPTY, TRCROWD, ROBTIME, XSFUT, CONVX, BKTIER, MACRODEC, IDEATION-26, LATERBK, DESC25, V11CAP, CRLEAD, VRPTR, V11SIG, FUTPC, FUTHZ, BETATR, V11VT, CHML, IDEATION-25, V11HRP, FRAGIL, SPECQ, LEADS, CHREST, SIDEH, FLOWPTS + CHMOM, MLFILT, IDEATION-24, TFMRV, TFFDIV, DRVEXT, CLUSBR, CLUSEXIT, WKDGAP, SPECLIQ, VIXTIE, LOOPHYB, LATERRUN, IDEATION-23, DCHK22, OIEXH, TFFNQ, TSTOPBY, EUHOL, D-BYSTREAM-P + BYBOOK, BTCNQ2, MACROPC, WKIEV);
  - **two rule changes landed today and are the centre of this round:** the paper book (95656bf, c8a6d36, 9eab023: no trend-family cap, 0.5 % per trade with the cluster split off, 10 open, no per-day count, zoo_ew and bookv1_specA enter in the TradFi weekend, harness decision_session.v6, new paper track from S20270102-2000) and **the live sub-account (d5dd1ad, on origin during this round): 'execute the paper trend book at 2 USD per trade without blocked trades', live_small 5 open / 5 per side, risk_to_stop 1.85 USD, the 10 USD daily stop and budget unchanged, 400 USD gross**;
  - IDEATION-27 (research/ideation/2027-01-02f_candidates.md) and IDEATION-26 (2027-01-02e), whose structure and CSV columns this file follows;
  - research/hypotheses.yaml, research/hypotheses_results.jsonl and research/ledger/forward_reads.yaml **as on origin/main d5dd1ad** (the main working tree is dirty; the origin copies were read, not edited); neighbours quoted as seen: H-TRISK-1/2, H-GATEX-10/11, the zoo_ew weekend-block id (registry line ~4100, seen), AUD-ER-FUND, CLUSRISK, STRESSCORR / REP-CORRST-BN, KILLFUT, COSTSESS, H-RL2, H-STOP1, AUD-V11-VIXCAL, MEC-TIER-SHRINK-1218, AUD-BIAS-HALFLIFE, D-RELEV-HALFLIFE, D-XSTS-DECOMP;
  - config/risk.yaml (paper and live_small sections), crates/at-risk/src/intent.rs:491 (the paper daily loss limit: day drawdown vs the UTC day start <= -1.5 % rejects new entries; it never flattens) and crates/at-risk/src/live.rs:750 (live daily loss stop and budget), src/ai_trader/agent/session.py:197 / :247 (WEEKEND_ENTRY_OK and the S4 block);
  - docs/ARCHITECTURE.md and research/live/BIASES.md for the open desk decisions (the biases ledger half-lives, the stop cap posterior, the server plan).
  - Every id and programme name below was grepped in the origin registry, the ledger, PIPELINE, research/ideation (rounds 1-27), research/hypotheses_pending and the data/research and src/ai_trader/research folder names: none collides. (PEGCOST is a registry substring, so the weekend programme is WKNDTR and the id carries the full name MEC-WKND-PEGCOST-F.)
- **Light pilot** (`.venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name ideation28`, three calls, rc 0). It returned **schemas, counts and spans only**:
  - **PKTAUD's frozen WS16 stream (data/research/pktaud/er_trades.parquet): 4,941 trades, trend_tsmom30 2,745 / trend_zoo_ew 2,196, 23 symbols, entries 2020-04-24 .. 2026-12-27** (per year 36 / 383 / 884 / 756 / 977 / 990 / 915); columns symbol, sleeve, spec, side, entry_ms, exit_ms, entry, stop, exit, why, gap, day, rank, turnover, tier, seg, week. This is the live trend_sleeves walk over the lake, i.e. the two sleeves the v6 book trades, and the replay panel for V6BOOK and LIVEMIR;
  - TRISK's older daily-marked panel (data/research/trisk): trades 8,691 (zoo_ensemble 2,193, spec_b_tsmom30 2,749, trend_4h 3,749; 2020-04 .. 2026-12-07) and inc.parquet 92,116 trade-days of incremental R (a daily-mark cross-check for V6BOOK);
  - GATEX replay history: 1,682 candidates 2022-26 (tsmom30 957, zoo_ew 725), PX9 (weekend-blocked) tags: tsmom30 271 IS / 22 HO, zoo_ew 180 IS / 12 HO (the weekend split was printed: seen); GATEX forward log 2,164 candidates 2026-11-07 .. 12-26 (bookv1_specA 3);
  - WS16 trades: 23 files, 611,495 variant trades 2020-04 .. 2026-11-26 with a `weekend` column (zoo_vote + tsmom_30d: 2,632 IS / 226 HO weekend entries); ws16/results.json prints weekend splits (85 keys): seen;
  - bystream (Bybit-only spec A): 11,746 trades, 552 symbols, entries 2025-02-08 .. 2026-12-18; entries by weekday Sun 1,273 / Mon 1,576 / Tue 1,434 / Wed 1,556 / Thu 1,692 / Fri 2,163 / Sat 2,052; columns include sigma, stop, net_r, r72, ts*_r;
  - lake collectors (passive forward feeds): funding 92 symbols 2020-03-25 .. 2027-01-02 16:00; open interest 4h 92 symbols 2020-08-04 .. 2027-01-02 12:00 (the 1h partition holds one symbol since 2026-10); long/short ratio 4h 23 symbols 2021-08-08 .. 2027-01-02; liquidations 154,288 (2026-11, 104 symbols) / 497,297 (2026-12, 239) / 14,773 (2027-01 so far, 226); **Deribit dvol_close 2021-03-24 .. 2027-01-02 18:00 (102,034 rows)**; alternative.me fear_greed daily 2018-02 .. 2027-01-02; flow_1m linear and spot 55 days each to 2027-01-01; trendsr.forward cycles to 2027-01-01 (per-market raw files incl. BTC_F);
  - the lake's source=fred partitions carry none of DFII10 / VIXCLS / T10YIE / DGS10 / DGS2 under those series ids (FRED refresh stays a gap);
  - paper book (ai): equity.jsonl 289 lines, trades.jsonl 4, fills 10 (the v6 track had not started at pilot time; last session S20270102-1608).
  - **No outcome of any candidate was computed:** no R mean, Sharpe, correlation, slope, variance, funding sum, hit rate or limit-firing rate.
- **Power script.** `power.py` (scratchpad, governed, rc 0) turns the noise levels printed by earlier programmes into realistic powers (effect shrunk by a third, the widest-family line at z 2.1 for q025 / q975 lines with 3-4 null families, joint clauses multiplied, then DCHK22's 0.5 haircut on every rule). Its inputs are listed per candidate; section 6 quotes its outputs.
- **Seen before writing (disclosed):**
  - **Weekend entries:** STRESS (zoo_ensemble -0.09 R weekend vs +0.49 weekday, both segments), GATEX's descriptive split (zoo_ew weekend -0.42 R, tsmom_30d +1.28 R), the WS16 weekend splits in ws16/results.json, the zoo_ew weekend-block id (confirmatory on seen data). **No weekend split of the Bybit-only spec A stream (bystream) appears in TSTOPBY, SPECLIQ, BYBOOK, SIDEH, CLUSBR or CLUSEXIT's PIPELINE rows**; D-WKND-BY-P confirms from their result files before registration.
  - **Concentration:** TRISK (vol targeting fails HO; 'the desk's fixed 2-name cap is as good as anything tested'; T-book concurrency mean 13.3, p90 19, max 23), WS05 (2-3 same-side positions about 1.3 bets), CLUSRISK (co-stop 1.27x / 1.39x random pairs, below the lines), BYBOOK (1.99x on Bybit-only), STRESSCORR / REP-CORRST-BN (in stress crypto is one bet; co-stop ratio 0.62-0.77), KILLFUT (co-stop ratio falls over eras 0.86-0.89 -> 0.52-0.63). **No statistic conditional on the number of same-side open positions, and nothing under the v6 rule set, was printed.**
  - **Funding:** AUD-ER-FUND (0.050 R per trade IS, 0.0185 HO; longs pay, shorts about 0; falling yearly 2023 0.078 -> 2026 0.008-0.019); TRT-TRENDFUND contradicts (no per-coin trait). **Not printed by same-side count.**
  - **Haircut and memory:** MEC-TIER-SHRINK-1218 (b 0.215, upper line 0.449: haircut about 0.8); AUD-BIAS-HALFLIFE (longer memory wins; arms incl. panel3_bystream printed as memory losses, **no per-coin forward-on-trailing slope**).
  - **Vol state:** AUD-V11-VIXCAL (Delta +0.398; 0.98x / 1.19x / 1.51x by VIX tercile), H-RL2 (for assets high-vol states realise below forecast: crypto -0.22 IS, -0.31 HO), VRPTR (option state S = ln(w1 / RV24) terciles vs spec A R168: seen, EXH).
  - **Actors:** D-RELEV-HALFLIFE (OI half rebuilt in a median 6.8 d, Bybit 8.0, BTC / ETH 3.1; funding back in a median 1.1 d), D-XSTS-DECOMP (80-86 % of V11's P3 weakness is class / market timing), FUTHZ (P3 b13 / b26 / b52 -0.046 / -0.072 / -0.049).
  Where a candidate's target or its neighbour was seen, it says so and either moves to data nobody read or is priced as what it is (section 5).
- Files: this report and `research/ideation/2027-01-02g_top20.csv` (IDEATION-27's columns; `judged_power` is the realistic power after DCHK22's haircut; `before_2030_utc` states the launch window).

## 0. Summary

- **Raw ideas screened: 65.** 14 are specified candidates (section 6). 11 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate | 14 |
| D | exact check: a premise, census, power table or decomposition (section 7) | 11 |
| VAR | folded into a kept candidate as an arm or null family | 10 |
| DUP | registered id, finished or running programme, forward read | 12 |
| EXH | on the mined-out list (section 4a) | 8 |
| LOW | no decision would use the answer | 3 |
| COST | cost break-even unreachable at our fees or lots | 1 |
| POW | underpowered on the data on disk | 3 |
| DATA | needs a download first (section 9) | 2 |
| SEEN | target already printed, nothing unseen to re-ask it on | 1 |

- **Six programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-27).

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | start |
|---|---|---|---|---|---|---|---|---|
| 1 | **V6BOOK**: under the user's v6 rules (10 open, no family cap, 0.5 %, 1.5 % daily loss stop), which entries does the daily loss stop block, what do they earn, and does co-movement rise as the book fills on one side? (replay on PKTAUD's frozen WS16 stream) | MEC-V6-DLSTOP-ROT | 0.260 | 3 (+3 D) | 0.69 | 0.06 | **1.05** | next free slot |
| 2 | **LIVEMIR**: does the live 5-slot / 10 USD-budget book mirror the v6 paper book it is meant to execute, what does funding cost a full same-side book, and the paired v6-vs-v5 forward read | AUD-LIVE5-TRACK | 0.233 | 3 (+1 D) | 0.52 | 0.12 | **0.81** | beside item 1 |
| 3 | **COINHC**: the tier haircut on a new panel: how much of a Bybit-only coin's trailing spec A record survives the next six months (the server plan's coin filter) | REP-TIERSHR-BYCOIN | 0.300 | 1 (+1 D) | 0.30 | 0.06 | **0.53** | any free slot |
| 4 | **DVOLCAL**: VIXCAL's question on crypto: does the crypto trend sleeve realise more than its ex-ante variance, and do stops hit more than the sigma model says, in high-DVOL weeks? | AUD-STOPCAP-DVOL | 0.167 | 3 (+1 D) | 0.33 | 0.01 | **0.45** | any free slot |
| 5 | **PASSV27**: two passive 2027 reads from the collectors: does the class-level reversal persist, and is the OI rebuild half-life stable? | TRT-V11-CLASSREV-F | 0.150 | 2 (+2 D) | 0.30 | 0.02 | **0.25** | registration only (no run until the read dates) |
| 6 | **WKNDTR**: weekend entries of trend sleeves on the one stream nobody split (Bybit-only spec A), and the weekend peg cost on flow_1m | MEC-WKND-PEGCOST-F | 0.200 | 2 (+2 D) | 0.23 | 0.01 | **0.23** | any free slot |

- **What the screen found before any test:**
  1. **Gap analysis (section 4a).** Today's 29 programmes measured the tier, the ledger's memory, V11 from every side, crypto card points, microstructure resilience and actors. **The user then changed the book itself** (v6 paper rules, and the live sub-account now mirrors the paper trend book at 5 slots). Nothing in the registry measures the v6 rule set: TRISK tested caps and vol targets on spec A at the old sizing; CLUSRISK / BYBOOK / STRESSCORR measured pairwise co-stops; AUD-ER-FUND measured funding per trade. **Three numbers the new rules make live are unmeasured:** how often and on which entries the 1.5 % daily loss stop binds once 10 same-side trades at 0.5 % (up to 5 % at risk) are allowed; whether co-movement and funding drag rise as the book fills on one side; and whether a 5-slot live book with a budget clause is a faithful execution of the 10-slot paper book.
  2. **Mined out (EXH, section 4a):** carry; options calendar; option-state trend timing; COT direction and crowding; V11 risk budgeting (HRP / VT / CAP), horizons, signal shape, PCs, persistence filters, XS tilt, dead zone; card points; retail long / short; OI quadrant and OI exhaustion; stop-burst direction; macro smile and tail; real-rate trait; cluster breadth; book refill after liquidations; VIX-state scaling of V11. Nothing here re-opens them.
  3. **The weekend question is mostly seen.** Zoo weekend splits are printed in three places (STRESS, GATEX, WS16). The only unsplit stream is the Bybit-only spec A stream (bystream, 3,300+ weekend-day entries); re-asking a seen lead there is post hoc (0.03). The mechanism with a passive forward read is the weekend entry cost (flow_1m), which COSTSESS did not split (it compared Asia / US and TradFi cash / off-hours only).
  4. **Passive 2027 feeds exist and are live:** DVOL (Deribit, hourly to 18:00 today), funding, OI 4h (92 symbols), long/short 4h (23), liquidations, flow_1m, fear_greed and the trendsr.forward cache. PASSV27's two reads and the later reads in section 10 use only these. FRED, CFTC, BTC option fits, bn1h and altwk still need the user's refreshes (section 9).
  5. **The live mirror is the round's most decision-relevant number.** d5dd1ad says the live sub-account executes 'the paper trend book without blocked trades', but with 5 slots, 5 per side and a 10 USD budget that refuses an entry whenever realised losses plus every open worst case plus the new worst case would pass -10 USD (at 2 USD each, any realised loss today blocks the fifth slot). Whether live P&L can be read as the paper book's execution check depends on how closely a first-come 5-slot subset tracks the 10-slot book.
- **Recommended first two** (section 8): **V6BOOK** (D-V6-P, D-V6-BIND, D-V6-DDCLOCK; `--mb 700`, about 1 h) and **LIVEMIR** (D-LIVE5-BUDGET; `--mb 700`, about 1 h; both replay the same 4,941 trades, so they can share the premise's hourly marks file). Then COINHC and DVOLCAL; WKNDTR and PASSV27 are mainly registrations.
- **Expected yield, honestly.**
  - The 14 priors sum to **2.38** under v4 (IDEATION-27: 2.03); four ids are edge kinds (0.03 each).
  - Weighted by realistic power (the power script: effects shrunk by a third, widest-family lines at z 2.1, joint clauses, DCHK22's 0.5 haircut), they sum to **0.28**. Today's programmes found ideation powers optimistic even after these corrections; apply META4's 1.4x single-id error to any one power.
  - Read it as **about one strict support in three to four rounds of this size**, inconclusive as the modal outcome; the value is in the measured numbers and the nulls: each primary names what the desk does on a null (keep the daily loss stop as is and stop describing it as a crowding guard; read live P&L as its own track; keep one haircut for coins; keep the stop cap as is across vol states).
  - Kinds: mechanical 4, audit 3, replication 2, trait 2, overlay 2, post hoc 1: ten measurement and four edge ids. **A strict survival on a measurement kind is not an edge**: each licenses a risk description, a sizing or stop input, a live-vs-paper reading rule, a cost budget or a context line.

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across, audit 0.30, own structural 0.20 | **Two replications are claimed:** REP-TIERSHR-BYCOIN re-asks MEC-TIER-SHRINK-1218 (supports, fragile) on a new panel (Bybit-only coins, a different rule and class): min(0.45 / 1.5, 0.50) = **0.30**; REP-VIXCAL-DVOL-CRY re-asks AUD-V11-VIXCAL (supports, clear) on crypto, where H-RL2 found the opposite sign for single assets and the correlation channel that drives V11's overshoot is weak (crypto is one bet already): analyst 0.20 -> **0.133**.<br>**Counter-readings disclosed:**<br>- MEC-V6-DLSTOP-ROT: on a day a one-sided book loses 1.5 %, the new signals are more likely the other side (trend flips), so the stop blocking rotation entries is plausible: analyst 0.40 -> 0.267, capped **0.26**.<br>- AUD-V6-DLSTOP-COST audits a risk-limit number's cost side (the limit stays the user's): two-sided, analyst 0.30 -> **0.20**.<br>- MEC-V6-CROWDRHO: with a constant correlation per-position tail risk *falls* with the count; the claim needs co-movement to rise with the count (crowding), which STRESSCORR's 'one bet in stress' supports and KILLFUT's falling co-stop ratio weakens: 0.35 -> **0.233**.<br>- MEC-V6-FUNDDRAG: broad same-side books coincide with crowded funding (longs pay), but AUD-ER-FUND's drag fell to 0.008-0.019 R per trade in 2026 (the era clause may fail in E3): 0.45 -> 0.30, capped **0.26**.<br>- AUD-LIVE5-TRACK audits a desk claim (live = the paper book at 2 USD): 0.35 -> **0.233**.<br>- AUD-STOPCAP-DVOL (the stop cap's sigma model by vol state; H-RL2 points the other way): 0.25 -> **0.167**.<br>- MEC-WKND-PEGCOST-F (COSTSESS found levels equal across the sessions it split): 0.30 -> **0.20**.<br>- TRT-V11-CLASSREV-F and TRT-RELEV-HL-F are cross-regime traits read forward in 2027: analyst 0.30 / 0.40 -> capped **0.15** each. |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | FWD-V6V5-F (overlay, forward, 0.03); OVL-CRY-DVOLSCALE (overlay, 0.03); DIR-SPECA-WKND-BY (post hoc: the zoo weekend lead was seen three times, **a seen lead re-asked on an unseen stream stays post hoc**, 0.03). No 'X beyond Y' id this round |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even in R, bp or USD |
| IP-1 uses the premise pilot's power | Every judged power is the power script's output, to be replaced by the premise's real-noise simulation. Thin holdouts get an IP-1 later read if the premise's HO power is below 0.5: V6BOOK and LIVEMIR (2027 H1 on the v6 paper candidate log and the lake bars, passive), WKNDTR (2027 H1 flow_1m), DVOLCAL (the DVOL collector plus a walker of the crypto sleeve on lake bars) |
| PS-1(d): null simulation of the registered metric with the real design | **No naive rule is proposed for a verdict; every rule names three or four null families and the line is the widest of their q025 / q975** (today's census: one-sided q05 / q95 lines misfired at 5-7 % in most programmes; single null families and bare t / bare D > 0 failed repeatedly). Per-candidate families are in section 6; every programme includes a **planted-boundary world** (the rule must call support in at most 5 % of worlds planted exactly at the claim's bound) and a **block bootstrap** at the design's dependence scale |
| PS-1 premise step (RB-1 reproduction) | V6BOOK / LIVEMIR reproduce AUD-ER-FUND's 4,941 trades and their IS / HO funding means (0.050 / 0.0185 R) and the at-risk daily-loss semantics (intent.rs:491) on a hand-built day; COINHC reproduces MEC-TIER-SHRINK-1218's statistic code on its 2010-07 origin and bystream's 11,746 trades; DVOLCAL reproduces AUD-V11-VIXCAL's Delta +0.398 with the frozen code before swapping in DVOL and the crypto sleeve; WKNDTR reproduces SIDEH's hedged basket and BOOKRES's flow_1m coverage counts; PASSV27 reproduces D-XSTS-DECOMP's 80-86 % and D-RELEV-HALFLIFE's 6.8 d / 1.1 d |
| PS-1 proxy rule (b) | Named proxies: PKTAUD's er_trades as the two v6 trend sleeves (the live walk on lake history; bookv1_specA is not in it: an arm uses EDGE20's Binance stream if the premise finds it fits in `--mb 700`); hourly marks from lake Bybit 1h bars where present, else bn1h; funding from the lake; DVOL close by known_ts; flow_1m for spreads and mids |
| TW-1 | Nothing is tuned on outcomes: v6 and v5 rule sets exactly as in config/risk.yaml at 95656bf / c8a6d36 and at the parent of 95656bf; live_small exactly as at d5dd1ad; k bins {1, 2-3, 4-5, >= 6}; DVOL terciles on a trailing 156-week window; 72 h stop horizon; six-month windows and monthly origins for COINHC; the TradFi weekend window from research.calendar; 4h closes and a 15-minute peg window (paper_entry window_min 15) |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | No return claim among the measurement ids: `tier3a_eligible: false`. FWD-V6V5-F, OVL-CRY-DVOLSCALE and DIR-SPECA-WKND-BY could be tier 3a only after a clean holdout pass net of every cost |
| Principle 1 | **Nothing here reads LLM decisions.** V6BOOK and LIVEMIR replay the deterministic candidate streams under each rule set; FWD-V6V5-F compares two deterministic shadow books built from the logged candidate list, not the AI-decided paper book; the AI book's own P&L is never a statistic (the POW row R61 records why) |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| WS16 stream, live walk | data/research/pktaud/er_trades.parquet | 4,941 trades (tsmom30 2,745, zoo_ew 2,196), 23 symbols, 2020-04-24 .. 2026-12-27 | V6BOOK, LIVEMIR replay panel (IS 2020-04 .. 2026-06, HO 2026-07 .. 12-27) |
| TRISK daily marks | data/research/trisk/trades.parquet, inc.parquet | 8,691 trades; 92,116 trade-days of incremental R (2020-04 .. 2026-12-07) | daily-mark cross-check (older engine) |
| GATEX candidates | data/research/gatex/history.parquet, forward.parquet | 1,682 replay candidates 2022-26; 2,164 forward candidates 2026-11-07 .. 12-26 | seen weekend split (disclosed); the forward candidate log format for FWD-V6V5-F |
| Bybit-only spec A | data/research/bystream/stream.parquet | 11,746 trades, 552 symbols, 2025-02-08 .. 2026-12-18; weekday counts above; sigma, stop, r72 | COINHC, WKNDTR, AUD-STOPCAP-DVOL |
| WS16 variants | data/research/ws16/trades (23 files) | 611,495 trades with `weekend`; weekend splits printed | SEEN (R36) |
| funding | data/lake/funding venue=bybit | 92 symbols, 2020-03-25 .. 2027-01-02 | MEC-V6-FUNDDRAG (passive later read) |
| open interest 4h | data/lake/open_interest interval=4h | 92 symbols, 2020-08-04 .. 2027-01-02 | TRT-RELEV-HL-F (passive) |
| long / short 4h | data/lake/ls_ratio period=4h | 23 symbols, 2021-08-08 .. 2027-01-02 | arms only (CTRPTY mined) |
| liquidations | data/lake/liquidations | 2026-11 154,288; 2026-12 497,297; 2027-01 14,773 | AUD-V6-DLSTOP-COST arm (liquidation days, Nov-Dec) |
| DVOL | data/lake/alt_series source=deribit, series dvol_close | 2021-03-24 .. 2027-01-02 18:00, 102,034 rows | DVOLCAL (FEEDQA: 14.8 % of DVOL hours written > 60 min after known_ts; use known_ts) |
| fear and greed | alt_series source=alternative_me | daily 2018-02 .. 2027-01-02 | LOW (R57) |
| flow_1m | data/lake/flow_1m linear / spot | 55 days each, to 2027-01-01 | MEC-WKND-PEGCOST-F (Part A / B, later read) |
| trendsr.forward | data/research/trendsr/forward | cycles to 2027-01-01; per-market raw incl. BTC_F | TRT-V11-CLASSREV-F (passive) |
| paper book (ai) | data/exec/paper_book/paper/ai | equity 289 lines, trades 4; v6 track from S20270102-2000 | not a statistic (principle 1); D-V6-DDCLOCK reads its cadence only |
| FRED in lake | alt_series source=fred | no DFII10 / VIXCLS / T10YIE / DGS10 / DGS2 under those ids | gap 3 stays open |

## 3. Method

- **Generation.** Seven directions, each walked against the data on disk, the done list, the ledger's later reads and the mined-out list:
  1. **the gap analysis first** (section 4a), with today's two rule changes (paper v6, live 5-slot mirror) as the new ground;
  2. **what a rule change does to risk, measured before the forward record speaks**: which entries the daily loss stop blocks, whether co-movement and funding scale with the same-side count, how a 5-slot live book tracks a 10-slot paper book;
  3. **follow-ups to today's strict supports on unseen panels**: TIER-SHRINK on Bybit-only coins (COINHC), VIXCAL on crypto (DVOLCAL); HLAUD's and XSFUT's later reads are already registered (DUP);
  4. **weekend entries**: the seen lead re-asked only where unseen (bystream), plus the cost mechanism with a passive read;
  5. **passive 2027 reads from the live collectors** (PASSV27);
  6. **actors and regime**: funding crowding behind one-sided books; forced flow on the days the stop fires; OI rebuild after flushes;
  7. **edge-first, capital-agnostic**: every V6BOOK / LIVEMIR statistic is in R or % of equity, not in the 2 USD live size.
- **Screens, in order:** a decision uses the answer; novelty (origin registry, ledger, rounds 1-27, running and queued programmes); the mined-out list; data actually on disk (pilot); power from the power script; seen data (section 5); cost break-even; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-27.
- **Realistic power:** the widest calibrated line (z 2.1 at q025 / q975 with 3-4 families), effect shrunk by a third, joint clauses multiplied (2-of-3 about 0.7, both parts same sign about 0.8), then DCHK22's 0.5 haircut on every id. Noise inputs: WS16 per-trade R sd about 2.0; AUD-ER-FUND's funding scale; VIXST's line width scaled by sqrt(weeks); CHREST's P(stop) about 0.12-0.15; BKTIER / TIERSHR slope noise.
- **Statistics (house rules):** log returns for every market series; R for trade outcomes with funding as a labelled separate term; vol-standardised returns for correlations across states; Student-t innovations in planted worlds; ADF + KPSS on DVOL level and funding; HAC / clustered SEs only as diagnostics beside calibrated lines; paired differences on the same days; Holm within a programme and Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading; side-stratified or hedged targets wherever a split could be a side mix (CHML / MLFILT / CLUSBR / SIDEH bearing).
- **Segments.** IS / HO split at 2026-07-01 (research.knowledge_cutoff). V6BOOK / LIVEMIR: eras E1 2020-04 .. 2022-12, E2 2023-01 .. 2024-12, E3 2025-01 .. 2026-06; HO 2026-07-01 .. 2026-12-27 (about 180 days). COINHC: IS origins 2025-08 .. 2025-12 (six-month forwards end by 2026-06-01); HO origin 2026-07-01 (forward to 12-18, thin, reported). WKNDTR bystream: IS 2025-02-08 .. 2026-06-30 in two halves; HO 2026-07 .. 12-18; flow_1m all clean holdout (Part A 2026-11-08 .. 12-05, Part B 12-06 .. 2027-01-01). DVOLCAL: IS 2021-04 .. 2026-06 in three periods (2021-04 .. 2022-12, 2023-01 .. 2024-06, 2024-07 .. 2026-06); HO 2026-07 .. 12. PASSV27: clean 2027 windows only.

## 4. What is on disk, what is closed, what is left

### 4a. Gap analysis (today's 29 programmes and two rule changes against the user's standing priorities)

| standing priority / dimension | programmes to date (today's in bold) | status | weighted here |
|---|---|---|---|
| **the paper book's rules (user, today)** | TRISK (caps / vol target, old sizing), CLUSRISK, **BYBOOK**, STRESSCORR, KILLFUT, GATEX | pairwise co-stops and fixed caps measured; **the v6 set (10 open, no family cap, 0.5 %, 1.5 % daily stop blocking entries) never replayed; no statistic by same-side count** | **V6BOOK** |
| **live execution of the paper book (user, today)** | RISKIN, D-RISKCFG-BIND, DCHK-6 | the live limits 'never bound on mainnet' at 3 / 2; **5 / 5 with the 10 USD budget clause never replayed against the book it mirrors** | **LIVEMIR** (AUD-LIVE5-TRACK) |
| funding cost of trend | AUD-ER-FUND, TRT-TRENDFUND, D-PB-1 (paper books no funding) | per-trade drag measured, shrinking; **not by book crowding** | **LIVEMIR** (MEC-V6-FUNDDRAG) |
| book-level tier and haircut | BKTIER, **TIERSHR**, LATERBK | haircut about 0.8 on BOOKX streams; **not on coins** | **COINHC** |
| dynamic biases (memory) | **HLAUD** (+ -L read registered) | longer memory wins (fragile) | DUP (later read registered) |
| vol forecast by state | **VIXST** (V11; + -L read), H-RL2 (assets), V11VT | V11 overshoots in high VIX; assets undershoot; **crypto trend sleeve and the stop cap by DVOL unmeasured** | **DVOLCAL** |
| weekend entries | GATEX, STRESS, WS16, H-GATEX-10/11 (forward) | zoo weekend split seen three times; **bystream unsplit; weekend cost unsplit** | **WKNDTR** |
| trend (TradFi futures) | **V11HRP, V11VT, FUTHZ, V11SIG, FUTPC, V11CAP, XSFUT, ROBTIME, TRCROWD, MACRODEC, DEADZ, REALRT, DESC27** | mined; XS sleeve -L read registered; **the class-level reversal's persistence has no forward read** | **PASSV27** (TRT-V11-CLASSREV-F) |
| reflexivity / actors | FRAGIL, OIEXH, FCROWD, DRVEXT, **LEADS, CRLEAD, CTRPTY, BOOKRES, DESC27 (D-RELEV-HALFLIFE)** | crowding, OI, retail, stop bursts, refill mined; **the OI rebuild clock has no 2027 read** | **PASSV27** (TRT-RELEV-HL-F) |
| microstructure | F1-F5, AS1 / AS2, OF1 / OF6 / OF7, PART, OFX, WS10, SCALE, LIQ-4, **BOOKRES**, COSTSESS | cost by session split only Asia / US and TradFi cash / off-hours | **WKNDTR** (MEC-WKND-PEGCOST-F) |
| options | **WKIEV, WKDGAP, EUHOL, VRPTR, CONVX** | EXH | none |
| server plan / capacity | **DESC27 (D-CORE-CAP)**, TRANCHE (queued), DCHK22 | core capacity-rich; Bybit-only 'filter, not slots' (BYBOOK) | COINHC (the coin filter's haircut) |
| stocks | none | DATA (carried) | - |

**Mined out (EXH) this round:** as listed in section 0; routed to EXH, DUP or DATA below.

### 4b. Directions

| direction | on disk | closed (DUP / done / running / exhausted) | left, and its form here |
|---|---|---|---|
| **the daily loss stop under v6** | er_trades, lake 1h bars / bn1h, at-risk semantics | none measured its blocked set; KILLMON / KILLSCALE are kill rules, not the day stop | **MEC-V6-DLSTOP-ROT**, **AUD-V6-DLSTOP-COST** |
| **same-side crowding** | er_trades, TRISK inc | H-TRISK-2 (correlation-aware cap), CLUSRISK / BYBOOK (pairwise co-stops), STRESSCORR, WS05 | **MEC-V6-CROWDRHO** (co-movement as a function of the count) |
| **funding of a full book** | er_trades, lake funding | AUD-ER-FUND (per trade), TRT-TRENDFUND | **MEC-V6-FUNDDRAG** |
| **live mirror** | er_trades, live_small at d5dd1ad | RISKIN (limits never bound at 3 / 2) | **AUD-LIVE5-TRACK**, FWD-V6V5-F (paired v6 vs v5 forward) |
| **the haircut on coins** | bystream | MEC-TIER-SHRINK-1218 (BOOKX streams), HLAUD panel 3 (memory losses only) | **REP-TIERSHR-BYCOIN** |
| **vol state on crypto** | DVOL, trendsr crypto sleeve, bystream | AUD-V11-VIXCAL (V11), H-RL2 (assets), VRPTR (option state timing, EXH) | **REP-VIXCAL-DVOL-CRY**, **AUD-STOPCAP-DVOL**, OVL-CRY-DVOLSCALE |
| **weekend entries** | bystream, flow_1m | GATEX / STRESS / WS16 splits (seen), H-GATEX-10/11, COSTSESS | **DIR-SPECA-WKND-BY** (post hoc), **MEC-WKND-PEGCOST-F** |
| **passive 2027** | trendsr.forward, lake OI / funding | later reads of XSFUT / HLAUD / VIXCAL / BOOKRES / REALRT registered | **TRT-V11-CLASSREV-F**, **TRT-RELEV-HL-F** |

## 5. Screening results

- **D (11):** section 7.
- **VAR (10):**
  1. day drawdown on daily-close marks (TRISK inc) beside hourly marks (MEC-V6-DLSTOP-ROT / AUD-V6-DLSTOP-COST, arm);
  2. blocked entries on liquidation-burst days, Nov-Dec 2026 only (AUD-V6-DLSTOP-COST, arm; CASCLONG's flush rebounds as the reason to look);
  3. the stop at 1.0 / 2.0 / 3.0 % (AUD-V6-DLSTOP-COST, money reading, not a verdict);
  4. book Sharpe and max drawdown with vs without the daily stop (AUD-V6-DLSTOP-COST, overlay money reading; not a separate id, since any reweighting moves Sharpe a little, V11CAP's lesson);
  5. effective number of bets N_eff(k) and co-stop within 24 h by k (MEC-V6-CROWDRHO, arms; CLUSRISK's definitions);
  6. funding drag by side (longs pay in bull regimes) and by era (MEC-V6-FUNDDRAG, arms);
  7. live slot choice first-come vs highest E[R] among same-bar candidates (AUD-LIVE5-TRACK, arm);
  8. per-coin haircut at 3- and 12-month windows, side-stratified, by liquidity tercile (REP-TIERSHR-BYCOIN, arms);
  9. the previous US close's VIX as a second conditioner for the crypto sleeve (REP-VIXCAL-DVOL-CRY, arm: the cross-asset channel);
  10. spec A on the WS16 er_trades (universe L) as a second panel for the stop-cap audit (AUD-STOPCAP-DVOL, arm; sigma rebuilt from lake bars).
- **DUP (12):** the tsmom30 weekend exemption forward (H-GATEX-10); blocked zoo_ew / bookv1 weekend entries scored as if taken (H-GATEX-11: now real entries, see D-GATEX11-STATUS); same-side and correlation-aware caps (H-TRISK-2; TRISK: the fixed cap is as good as anything); book vol targeting (H-TRISK-1); co-stops of same-cluster trades (CLUSRISK, MEC-CLUS-JOINTSTOP-BY); stress correlation (STRESSCORR, REP-CORRST-BN); funding per trend trade (AUD-ER-FUND, its JANREP later read); cost levels by session (COSTSESS); the later reads DIR-FUT-XSSLV-L, AUD-BIAS-HALFLIFE-L, AUD-V11-VIXCAL-L, MEC-LIQ-BOOKRES-L, TRT-V11-RRBETA-XREG-L (all in the ledger); kill rules for sleeves (KILLMON / KILLSCALE / KILLFUT); vol state vs forecast for assets (H-RL2); the stop cap's posterior drift (H-STOP1, GATEAUD).
- **EXH (8):** OI quadrant / OI exhaustion after flushes (CTRPTY, OIEXH); retail long / short crowding (CTRPTY); cluster breadth as a trend filter (CLUSBR); option-state timing with a DVOL term (VRPTR); V11 VIX-state scaling again (OVL-V11-VIXSCALE); class-level XS tilt (XSFUT, OVL-V11-XSTILT); stop-burst direction (CRLEAD); book refill after liquidations (BOOKRES).
- **LOW (3):** fear and greed as a context line (no decision uses it; on disk daily since 2018); ranking the v6 sleeves by forward Sharpe inside six months (no decision can use it: KILLFUT, nothing separates a working book from zero edge inside 181 days); funding recovery predicting OI rebuild speed (wording only).
- **COST (1):** tranching the live 5-slot book at 2 USD per trade (minimum lots).
- **POW (3):** the AI-decided paper book's weekend vs weekday P&L (principle 1 forbids it as a statistic, and 60 closed AI trades are months away); the v6 paper book's day-drawdown record on six months alone (kept as the IP-1 later reads in section 10); weekend trend entries on TradFi perps (few symbols, few weekends).
- **DATA (2):** depth and spreads on Binance or Bybit before 2026-11-07 (the flow collector's start; an IS for MEC-WKND-PEGCOST-F); the FRED refresh (carried, gap 3).
- **SEEN (1):** zoo_ew vs tsmom30 weekend splits on er_trades / WS16 / GATEX (printed three times; nothing unseen on those sleeves before 2027).
- **Checked against printed numbers (the ideation-missed-seen-numbers lesson):** MEC-V6-DLSTOP-ROT / AUD-V6-DLSTOP-COST: no programme replayed the paper daily loss limit (grep of PIPELINE and the origin registry for 'daily loss', DLSTOP: only the live budget's config comments and the at-risk tests). MEC-V6-CROWDRHO: TRISK printed concurrency quantiles and cap grids; CLUSRISK / BYBOOK printed pairwise co-stop ratios; **nothing by same-side count**. MEC-V6-FUNDDRAG: AUD-ER-FUND printed per-trade means by segment, side and year, **not by count**. AUD-LIVE5-TRACK: no replay of live_small at 5 / 5 exists (d5dd1ad is two hours old). REP-TIERSHR-BYCOIN: HLAUD's res_arms.json carries panel3_bystream memory losses (keys: two_speed, shrink_family_mean, rank_mean_spearman, by_family, by_period, target_30d, target_365d, panel2_v11_sleeves, panel3_bystream); a forward-on-trailing per-coin slope is not among them (the premise lists panel3's printed fields before registration; if a slope is derivable from them, the prior drops to the post hoc 0.03). REP-VIXCAL-DVOL-CRY / AUD-STOPCAP-DVOL: VRPTR printed spec A R168 by option-state tercile (a timing question, not calibration); H-RL2 printed asset-level log RV ratios; **no crypto book variance ratio or stop-hit calibration by DVOL was printed**. DIR-SPECA-WKND-BY: see the seen list. MEC-WKND-PEGCOST-F: COSTSESS's cost_sess.json / aud_pegt.json (session keys only; premise lists them). TRT-V11-CLASSREV-F: D-XSTS-DECOMP printed 2005-26H1 periods, no 2027 data exists. TRT-RELEV-HL-F: D-RELEV-HALFLIFE printed 2021-26 medians; no 2027 event exists yet.

## 6. Full specifications, top 14 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime | start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MEC-V6-DLSTOP-ROT | V6BOOK | mechanical | 0.260 | 3 | 0.75 | 1.5 | 0.615 | 0.16 | yes (E1-E3 + HO) | next free slot |
| 2 | AUD-LIVE5-TRACK | LIVEMIR | audit | 0.233 | 3 | 0.75 | 1.5 | 0.555 | 0.29 | yes (E1-E3 + HO) | beside V6BOOK |
| 3 | REP-TIERSHR-BYCOIN | COINHC | replication | 0.300 | 2 | 0.85 | 1 | 0.530 | 0.19 | yes (new panel, class and rule) | any free slot |
| 4 | AUD-V6-DLSTOP-COST | V6BOOK | audit | 0.200 | 3 | 0.75 | 1 | 0.470 | 0.02 | yes (E1-E3) | with MEC-V6-DLSTOP-ROT |
| 5 | MEC-V6-FUNDDRAG | LIVEMIR | mechanical | 0.260 | 2 | 0.85 | 1 | 0.462 | 0.19 | yes (E1-E3) | with AUD-LIVE5-TRACK |
| 6 | MEC-V6-CROWDRHO | V6BOOK | mechanical | 0.233 | 2 | 0.8 | 1 | 0.393 | 0.06 | yes (E1-E3) | with MEC-V6-DLSTOP-ROT |
| 7 | AUD-STOPCAP-DVOL | DVOLCAL | audit | 0.167 | 2 | 0.85 | 1 | 0.303 | 0.05 | yes (two halves + er_trades arm) | any free slot |
| 8 | REP-VIXCAL-DVOL-CRY | DVOLCAL | replication | 0.133 | 2 | 0.8 | 1 | 0.233 | 0.02 | yes (three periods) | with AUD-STOPCAP-DVOL |
| 9 | MEC-WKND-PEGCOST-F | WKNDTR | mechanical | 0.200 | 1 | 0.85 | 1 | 0.190 | 0.05 | yes (Part A / B + 2027 H1) | any free slot |
| 10 | TRT-V11-CLASSREV-F | PASSV27 | trait (cross-regime, forward) | 0.150 | 1.5 | 0.7 | 1 | 0.177 | 0.02 | yes (2027 vs 2023-26) | register now; read on or after 2028-01-15 |
| 11 | TRT-RELEV-HL-F | PASSV27 | trait (cross-regime, forward) | 0.150 | 1 | 0.8 | 1 | 0.140 | 0.12 | yes (2027 H1 vs 2021-26) | register before 2027-01-04; read on or after 2027-07-15 |
| 12 | DIR-SPECA-WKND-BY | WKNDTR | post hoc | 0.030 | 2 | 0.9 | 1 | 0.074 | 0.06 | yes (two halves + HO) | any free slot |
| 13 | OVL-CRY-DVOLSCALE | DVOLCAL | overlay | 0.030 | 2 | 0.8 | 0.5 | 0.058 | 0.01 | yes (three periods) | only if REP-VIXCAL-DVOL-CRY does not contradict |
| 14 | FWD-V6V5-F | LIVEMIR | overlay (forward) | 0.030 | 2 | 0.6 | 0.5 | 0.046 | 0.01 | yes (a 2027 read) | register before 2027-01-08 18:00 UTC; read on or after 2027-07-15 |

Analyst priors are in the CSV (`analyst_prior`). Families are registry labels mapped by research/ledger/trials.yaml (each premise checks with `ledger.family_of`): V6BOOK and LIVEMIR take AUD-ER-FUND's desk-audit label (DESKAUD) for the audits and TRISK's label for the mechanical ids; FWD-V6V5-F takes GATEX-F's label; COINHC takes MEC-TIER-SHRINK-1218's label; DVOLCAL takes AUD-V11-VIXCAL's label for the replication, H-STOP1's for the stop audit and OVL-V11-VIXSCALE's for the overlay; WKNDTR takes SIDEH's label (bystream) and COSTSESS's (cost); PASSV27 takes D-XSTS-DECOMP's parent label (V11U) and D-RELEV-HALFLIFE's (DESKAUD). Do not write FORECAST or TREND as a registry label. D-ids are descriptive (DESKAUD, no trial count). **Cross-regime** means two or more IS periods, eras or parts, or a 2027 read of a quantity first measured in 2026 or earlier.

**Common replay for V6BOOK and LIVEMIR (specified once).** Candidates: PKTAUD's er_trades in entry order (both sleeves; ties inside a 4h bar broken by the sleeve's logged rank, then symbol). Rule sets: **v6** (10 open, no family cap, one position per symbol, 0.5 % of equity at risk per trade, no per-day count, 3x gross, daily loss limit 1.5 % of the UTC day-start equity marked hourly, entries refused while it is breached, never flattened); **v5** (the parent of 95656bf: 5 open, family cap 3 with the cluster risk split, 3 entries a day, the rest equal); **live5** (live_small at d5dd1ad: 5 open, 5 per side, 2 USD worst case per trade (1.85 to the stop), the 10 USD daily stop on realised plus open losses, the budget clause, 400 USD gross, 20 entries a day; equity fixed so that 2 USD = 0.5 % to compare in R). Exits, stops and R come from er_trades unchanged; a refused candidate is scored as if taken at the same size for the blocked-set statistics. Hourly marks from lake Bybit 1h closes where present, else bn1h (both ending 2026-12-27/28); funding as AUD-ER-FUND's F_R, reported separately from R. The replay is deterministic and lives in the premise (D-V6-P), frozen by sha before any statistic.

---

### 1. MEC-V6-DLSTOP-ROT (V6BOOK primary): does the daily loss stop mostly block the other side?

- **Claim.** In the v6 replay, a candidate is **blocked** if at its entry hour the book's day drawdown is at or below -1.5 %; the book's **net side** at that hour is the sign of the summed signed risk of open positions. Share_opp(set) = share of candidates in the set whose side is opposite the book's net side. **Statistic S = Share_opp(blocked) - Share_opp(admitted, reweighted to the blocked set's sleeve x calendar-month mix). H1: S > the widest q975 line pooled over IS and S > 0 in two of three eras.** Contradicts iff S < the widest q025 line (the stop mostly blocks same-side adds). HO reported.
- **Why.** Under v6 a one-sided book can hold 10 positions at 0.5 % each (5 % at risk); a correlated adverse day passes 1.5 % quickly and the stop then refuses entries for the rest of the UTC day. If the refused entries are mostly the other side, the stop removes the book's rotation exactly when the trend may be turning and it acts as a concentration lock, not a brake; if they are same-side adds, it acts as intended. The user asked about this interaction directly.
- **Comparator.** Admitted entries, reweighted to the same sleeve and month.
- **Arms.** Daily-close marks (TRISK inc); the v5 replay's blocked set (the old rules rarely reach 1.5 %: the count itself is in D-V6-BIND); by sleeve; long-book vs short-book days.
- **Seen.** Nothing under v6; TRISK concurrency quantiles only.
- **PS-1(d) null families (widest q025 / q975).** (i) **Stop-day relabelling**: fire days re-drawn among days with the same open count bin and the same net side (keeps composition); (ii) **planted no-rotation worlds**: blocked labels assigned at random within the same day-of-week x month (S centred on 0 by construction); (iii) **entry-time shift**: each candidate moved 1-3 days keeping side (breaks alignment with the day's drawdown); (iv) week-block bootstrap for the interval. Planted boundary: S_true = 0 must give support in at most 2.5 %.
- **Prior.** Analyst 0.40 -> 0.267, capped **0.26**.
- **Realistic power.** About 200 blocked candidates IS (an assumption the premise replaces with D-V6-BIND's count), share gap 0.15 shrunk to 0.10, SE 0.05 with a day-cluster design effect of 2, 2-of-3 eras 0.7, haircut: **0.16**.
- **Cost break-even.** None (measurement).
- **Decision changed.** How the desk describes the daily loss stop under v6 and whether the user wants it to stay entry-blocking as is (risk limits stay the user's and stay hard): a support says the stop mostly locks in the book's side on bad days.
- **Null teaches.** Blocked and admitted entries share sides alike: the stop is side-neutral; describe it as a pause, not as a rotation lock.

### 2. AUD-LIVE5-TRACK (LIVEMIR primary): does the live 5-slot book mirror the paper book it executes?

- **Claim.** Daily book P&L in R (equity-normalised so 2 USD = 0.5 %) of the **live5** replay and the **v6** replay on the same candidates, IS 2020-04 .. 2026-06. **Statistic rho_LP = correlation of the two daily series. H1: the widest upper line of rho_LP < 0.85 pooled and in two of three eras** (the live record is not a faithful read of the paper book). Contradicts iff the widest lower line > 0.85. Reported beside it: tracking error (R per day), the share of v6 trades live takes, the mean daily R gap, and which live limit refuses each missing trade (slots, same side, budget clause, gross, daily stop).
- **Why.** d5dd1ad puts the paper trend book on the live sub-account 'without blocked trades', but at 5 slots with a budget clause that, at 2 USD per trade, refuses the fifth entry after any realised loss of the day. If live tracks paper closely, live fills are an execution check on the paper track (slippage, peg fills, stop slip); if not, live is its own track and its P&L says little about the paper book.
- **Comparator.** The v6 replay; planted worlds at rho 0.85.
- **Arms.** First-come vs highest-E[R] slot choice within a bar; HO 2026-07 .. 12-27; the live book's share of the paper book's top-decile trades (trend returns are right-tailed: missing a few runners decides the gap).
- **Seen.** None (the rule set is two hours old).
- **PS-1(d).** (i) 30-day stationary block bootstrap of the paired daily vector; (ii) trade-cluster bootstrap (trades as units, both books' copies resampled together); (iii) **planted worlds at rho 0.85** built by mixing a common and an idiosyncratic component of the real P&L (support at most 2.5 % there); (iv) random tie-break worlds (which 5 of the same-bar candidates live takes), as the dispersion of rho_LP under equivalent rules.
- **Prior.** Analyst 0.35 -> **0.233**.
- **Realistic power.** About 1,500 book days with both books active; a true rho of 0.72 shrunk toward the bound to 0.75, block-bootstrap SE about 0.03, 2-of-3 eras 0.75, haircut: **0.29**. If the true rho is 0.80 the power falls to about 0.06; the premise's real-noise simulation decides.
- **Cost break-even.** None (measurement); the live book's stop slip and peg costs are in the live cost model already.
- **Decision changed.** How the desk and the user read live P&L (as the paper book's execution check, or as a separate 5-slot track), and whether the live slot choice should follow E[R] rather than first-come (the user's call).
- **Null teaches.** Live tracks paper within the 0.85 band: live fills can be read as execution checks on the paper trend book.

### 3. REP-TIERSHR-BYCOIN (COINHC primary): how much of a coin's spec A record survives six months?

- **Claim.** bystream (Bybit-only spec A, 552 coins). Monthly origins T = 2025-08-01 .. 2025-12-01; per coin, trailing six-month record s_i = mean net R per trade / sd over entries in (T - 6 m, T] (at least 8 trades; winsorised at +-3), forward y_i the same statistic over (T, T + 6 m] (at least 3 trades). Cross-sectional slope per origin, equal weights; **statistic b = mean of b_T. H1: the widest upper line of b < 0.50** (at least half of a coin's record is haircut away). Contradicts iff the widest lower line > 0.50. The point 1 - b is the coin haircut. HO: origin 2026-07-01 (forward to 12-18), reported.
- **Why.** TIERSHR measured a haircut of about 0.8 on BOOKX streams; the server plan's Bybit-only universe needs 'a filter, not slots' (BYBOOK), and the obvious filter is the coin's own past spec A record. The same question on a different rule, class and unit of selection is a replication of a measurement claim.
- **Comparator.** b = 0 (no information) and b = 1 (no haircut).
- **Arms.** 3- and 12-month windows (12 months only at the two last origins); side-stratified; hedged net R (SIDEH's basket); liquidity terciles; the money reading (a top-tercile coin filter vs all coins, not a verdict).
- **Seen.** MEC-TIER-SHRINK-1218 (b 0.215); HLAUD panel 3's memory losses (no slope).
- **PS-1(d).** (i) within-origin coin-label permutation (centre b = 0); (ii) **planted worlds at b_true 0 / 0.3 / 0.5** with the real residuals (support at most 2.5 % at 0.5); (iii) coin-cluster bootstrap by sector label (DESKAUD-2's sectors; unmapped coins as one cluster); (iv) origin-block bootstrap. Overlapping origins share trades: the bootstrap resamples coins, not origins.
- **Prior.** Analyst 0.45 -> **0.30** (replication cap 0.50 does not bind).
- **Realistic power.** About 100 effective coins per origin, SE(b) about 0.15 across the five overlapping origins; a true b of 0.10 sits 0.40 from the bound, shrunk by a third: **0.19**.
- **Cost break-even.** None (measurement); a filter built on it would state its own.
- **Decision changed.** Whether the server plan's Bybit-only universe filters coins by their own spec A record (user / server plan): a support sizes any such filter at a haircut of at least a half.
- **Null teaches.** The coin record's forward value cannot be told from half: do not filter coins by past spec A results; use liquidity and listing age only.

### 4. AUD-V6-DLSTOP-COST (V6BOOK): what do the blocked entries earn?

- **Claim.** In the v6 replay, D = mean R of blocked candidates (scored as if taken at v6 size) - mean R of admitted candidates (reweighted to the blocked set's sleeve x month mix), funding excluded (reported as a separate term). **H1: D > the widest q975 line (the stop blocks entries at least as good as those it admits) and D > 0 in two of three eras.** Contradicts iff D < the widest q025 line (the stop screens out worse entries). HO reported.
- **Why.** The cost side of the 1.5 % limit under v6, in R: the user set the limit for capital protection; the audit says what it costs in expectancy, or whether it also screens bad entries.
- **Arms.** Stop at 1.0 / 2.0 / 3.0 %; book Sharpe and max drawdown with vs without (money reading); liquidation-burst days Nov-Dec 2026; side-stratified (opposite vs same side, the ROT split).
- **PS-1(d).** Stop-day relabelling (as item 1); **planted equal-mean worlds** (blocked R drawn from admitted R of the same sleeve x month); week-block bootstrap; a side-stratified version of each.
- **Prior.** Analyst 0.30 -> **0.20**.
- **Realistic power.** R sd about 2.0 per trade, about 200 blocked vs 4,000 admitted, design effect 2, D 0.15 shrunk to 0.10, both-sign clause 0.8, haircut: **0.02**. Registered for the measurement and its null, not for a likely pass; IP-1 later read on 2027 H1 adds little (section 10).
- **Cost break-even.** The stop's cost in R per blocked entry is the statistic itself.
- **Decision changed.** The user's view of the 1.5 % limit under v6 (hard limit; no desk change).
- **Null teaches.** Blocked and admitted entries earn alike within noise: the stop costs nothing measurable in expectancy; its case rests on capital protection alone.

### 5. MEC-V6-FUNDDRAG (LIVEMIR): does funding cost more per position when the book is full on one side?

- **Claim.** In the v6 replay, per open position-day, funding paid in R (AUD-ER-FUND's F_R split by settlement day; longs pay positive rates). k_same = number of open positions on the position's side at the day's start. **Statistic Fd = mean F_R per position-day (k_same >= 6) - mean F_R per position-day (k_same <= 3). H1: Fd > the widest q975 line and Fd > 0 in two of three eras.** Contradicts iff Fd < the widest q025 line.
- **Why.** Books fill on one side in broad trends, when the crowd is on the same side and funding is high (longs pay). If funding per position rises with the count, a full v6 book's net E[R] is lower than the per-trade prior (PRIOR_NET_R is ex-funding, V1CCOST) exactly when the book is largest. D-PB-1 (the paper book books no funding) becomes more important under v6.
- **Arms.** Long and short sides; by era (the drag fell to 0.008-0.019 R per trade in 2026); k as a continuous regressor; book-level funding per day in % of equity.
- **Seen.** AUD-ER-FUND's per-trade means by segment, side and year.
- **PS-1(d).** (i) funding series shifted >= 180 days per symbol (keeps persistence); (ii) k-label permutation within calendar month; (iii) **planted no-interaction worlds** (each position-day's funding drawn from the same symbol x side x month); (iv) 30-day block bootstrap; planted boundary Fd_true = 0.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.26**.
- **Realistic power.** A gap of 0.004 R per position-day (AUD-ER-FUND's 0.05 R per trade over about 10-15 days), SE about 0.0012 with regime blocks, 2-of-3 eras 0.7, haircut: **0.19**. E3's small drag is the main risk.
- **Cost break-even.** The statistic is a cost: at 0.004 R per position-day, a 10-position book pays about 0.04 R a day more than a 3-position book.
- **Decision changed.** The priority of the D-PB-1 fix (book funding in the paper book; user) and the net E[R] prior at full book (desk wording; PRIOR_NET_R stays the user's).
- **Null teaches.** Funding per position does not depend on crowding: the per-trade funding haircut applies at any book size.

### 6. MEC-V6-CROWDRHO (V6BOOK): does co-movement rise as the book fills on one side?

- **Claim.** In the v6 replay, for each day with k same-side open positions, the book's same-side daily P&L B (R) and each position's ex-ante daily sd sigma_i (house sigma at entry, in R). Implied average correlation rho(k) = (Var(B | k) - E sum sigma_i^2) / E sum_{i != j} sigma_i sigma_j, pooled over days in bin k. **Statistic G = rho(k >= 6) - rho(2 <= k <= 3). H1: G > the widest q975 line and G > 0 in two of three eras.** Contradicts iff G < the widest q025 line.
- **Why.** If positions move more alike when many are open, a full v6 book is fewer bets than its count (STRESSCORR: one bet in stress) and the 1.5 % stop binds more often than a constant-correlation model says; if rho is flat, the book's risk scales as the textbook sqrt(k + k(k-1)rho).
- **Arms.** N_eff(k); co-stop within 24 h by k (CLUSRISK's definition); vol-standardised returns; BTC-hedged positions (the shared part may be BTC's day).
- **Seen.** WS05 (2-3 same-side positions about 1.3 bets), CLUSRISK / BYBOOK pairwise ratios, STRESSCORR. Nothing by k.
- **PS-1(d).** (i) **planted constant-rho worlds** (Student-t daily position returns at the pooled rho with the real k path: G's null); (ii) k-label permutation within calendar month; (iii) position-return substitution from the same symbol and side on a random day of the same vol decile (breaks the joint timing); (iv) week-block bootstrap.
- **Prior.** Analyst 0.35 -> **0.233**.
- **Realistic power.** Gap 0.15 shrunk to 0.10, SE about 0.085 (block bootstrap, about 600 days per bin), 2-of-3 eras 0.7, haircut: **0.06**.
- **Cost break-even.** None (measurement).
- **Decision changed.** The desk's description of v6 book risk at full size (N_eff, the chance the stop binds) and the server plan's risk budget; no limit changes.
- **Null teaches.** Co-movement is flat in k: treat the book with one correlation number.

### 7. AUD-STOPCAP-DVOL (DVOLCAL primary): do stops hit more than the sigma model says in high-DVOL weeks?

- **Claim.** bystream trades with entry, stop and sigma at entry. Model p_i = P(a driftless Brownian path with the trade's sigma touches the stop within 72 h) (stop distance in sigma units, the house convention); observed h_i = 1 if the stop is hit within 72 h. Residual e_i = h_i - p_i. DVOL state = tercile of the last dvol_close with known_ts <= entry, on a trailing 156-week window. **Statistic A = mean e (top tercile) - mean e (bottom tercile). H1: A > the widest q975 line and A > 0 in both IS halves.** Contradicts iff A < the widest q025 line (H-RL2's direction: high-vol states realise below the model). HO reported.
- **Why.** The stop cap (4 sigma prior, posterior updated weekly, H-STOP1) is in sigma units and assumes sigma means the same in every state. VIXCAL found V11 realises about 1.5x its forecast variance in high-VIX weeks; H-RL2 found single crypto assets realise *below* forecast in high-vol states. Which holds at the stop's horizon decides whether the stop cap should depend on vol state.
- **Arms.** WS16 er_trades (universe L, sigma rebuilt from lake bars) as a second panel for an era clause 2021-26; the previous US close's VIX as the state; longs vs shorts.
- **PS-1(d).** (i) DVOL shifted >= 52 weeks; (ii) **planted calibrated worlds** (h_i drawn Bernoulli(p_i)); (iii) week-block bootstrap (co-stops cluster: BYBOOK); (iv) side-stratified version.
- **Prior.** Analyst 0.25 -> **0.167**.
- **Realistic power.** Stop-hit P about 0.15, gap 0.03 shrunk to 0.02, about 3,900 trades per tercile with a design effect of 6, both halves 0.8, haircut: **0.05**.
- **Cost break-even.** None (measurement).
- **Decision changed.** Whether the stop cap's posterior (H-STOP1) should be state-dependent (user; the bounds 2.5-6.0 sigma stay).
- **Null teaches.** The sigma model is equally calibrated across DVOL states: keep one stop cap.

### 8. REP-VIXCAL-DVOL-CRY (DVOLCAL): does the crypto trend sleeve overshoot its ex-ante variance in high-DVOL weeks?

- **Claim.** TRENDSR's crypto trend sleeve (trendsr/daily_crypto.parquet, a vol-targeted sleeve; the premise confirms its ex-ante variance from inst_N_V0 and the house sigma or rebuilds it). Week t: z_t = log(realised weekly variance / ex-ante variance at the week's start); state = DVOL tercile as in item 7 at the week's start. **Delta = mean z (top) - mean z (bottom). H1: Delta > the widest q975 line and Delta > 0 in two of three periods.** Contradicts iff Delta < the widest q025 line (H-RL2's direction). HO (26 weeks) reported.
- **Why.** VIXCAL's overshoot comes from correlations rising across V11's markets in high-VIX weeks. A crypto sleeve is nearly one bet already, so the replication tells the desk whether the overshoot is a diversification effect (absent in crypto) or a forecast-lag effect (present everywhere).
- **Arms.** VIX as the state (the cross-asset channel); the spec A core (BTC / ETH) from D-CORE-CAP's core; raw log-variance ratios.
- **PS-1(d).** (i) DVOL shifted >= 52 weeks; (ii) planted calibrated worlds (Student-t at the ex-ante vol); (iii) 8-week block bootstrap; (iv) random rank-preserving states.
- **Prior.** Analyst 0.20 -> **0.133**.
- **Realistic power.** VIXST's lines (+-0.2 on about 900 weeks) scaled to about 270 weeks (+-0.37); Delta 0.15 shrunk to 0.10, 2-of-3 periods 0.7, haircut: **0.02**.
- **Decision changed.** Whether any crypto sleeve's vol target gets a state note (desk wording; no sizing change without OVL-CRY-DVOLSCALE and its own forward track).
- **Null teaches.** No DVOL-state overshoot in crypto: VIXCAL is a diversification effect specific to multi-market books.

### 9. MEC-WKND-PEGCOST-F (WKNDTR primary): do weekend peg entries cost more?

- **Claim.** For the 23 er_trades symbols on flow_1m, at every 4h close in Part A (2026-11-08 .. 12-05) and Part B (12-06 .. 2027-01-01), a simulated PostOnly touch peg on the side of the symbol's 30-day momentum sign: cost C = half-spread at the close + the adverse mid move over the 15-minute peg window (bp), conditional on a fill rule (the opposite touch trades through the peg within 15 minutes, from flow_1m's buy / sell notional and mids). **Statistic W = mean C (closes inside the TradFi weekend window) - mean C (other closes). H1: W > the widest q975 line and W > 0 in both parts.** Contradicts iff W < the widest q025 line. Later read on 2027 H1 (passive from the collector).
- **Why.** v6 lets zoo_ew and bookv1_specA enter on weekends. COSTSESS found cost levels equal across Asia / US and TradFi cash / off-hours but did not split the weekend. If weekend peg costs are higher, the weekend entries' net E[R] needs a larger slip budget (paper_entry slip_bps 1.3).
- **Arms.** Fill rate; depth_25; Sunday's pre-CME-reopen hours vs post-reopen (WKDGAP's 2.3x variance hours).
- **PS-1(d).** (i) pseudo-weekend label shift (the window moved to Tuesday-Wednesday, same length); (ii) symbol-day block bootstrap; (iii) planted no-difference worlds (labels permuted within symbol x hour-of-day); (iv) a random-side version (momentum side replaced by coin flips).
- **Prior.** Analyst 0.30 -> **0.20**.
- **Realistic power.** 0.3 bp shrunk to 0.2, per-fill sd 5 bp, about 7,700 weekend vs 26,900 weekday symbol-closes, design effect 10, both parts 0.8, haircut: **0.05**.
- **Cost break-even.** 1 bp is about 0.002 R at a 5 % stop: the practical threshold is whether W exceeds the 1.3 bp paper slip budget.
- **Decision changed.** The paper and live peg slip budget on weekends (desk / user).
- **Null teaches.** Weekend peg costs equal weekday costs: keep one slip budget.

### 10. TRT-V11-CLASSREV-F (PASSV27 primary): does the 2023-26 class-level reversal persist in 2027?

- **Claim.** From the trendsr.forward cache, V11's weekly time-series P&L over 2027-01-04 .. 2027-12-27, decomposed with D-XSTS-DECOMP's frozen code into the class-mean component and the within-class component. **Statistic C = annualised Sharpe of the class-mean component. H1: the widest upper line of C < 0** (class-level timing loses again). Contradicts iff the widest lower line > 0 (the reversal ended). Read on or after 2028-01-15.
- **Why.** 80-86 % of V11's P3 weakness is class / market timing; the regime line now says 'class-level reversal in 2023-26'. A clean forward read says whether that is still the regime.
- **PS-1(d).** 8-week stationary bootstrap; planted zero worlds (the component sign-flipped by random 8-week blocks); random class partitions (markets reassigned across classes with the same sizes) as a centre.
- **Prior.** Analyst 0.30 -> capped **0.15** (cross-regime trait).
- **Realistic power.** One forward year, C about -0.6 shrunk to -0.4, SE about 1.0: **0.02**. Registered because the feed is passive and the null informs the regime line.
- **Decision changed.** The regime line's wording for TradFi trend (desk).
- **Null teaches.** 2027 alone cannot tell; keep 'reversal in 2023-26' as history, not as the current regime.

### 11. TRT-RELEV-HL-F (PASSV27): is the OI rebuild clock stable in 2027?

- **Claim.** Flush events 2027-01-04 .. 2027-06-30 on lake OI 4h (92 symbols) and lake funding, with D-RELEV-HALFLIFE's frozen event rule and clocks. **Statistic M = median days to half OI recovery; F = median days to funding sign return. H1: the widest 95 % interval of M lies inside [3.4, 10.2] days (+-50 % of 6.8) and that of F inside [0.5, 2.2] days.** Contradicts iff either interval lies wholly outside its band. Read on or after 2027-07-15.
- **Why.** The players line now says OI rebuilds in about a week and funding recovers in about a day after flushes. A clean 2027 read says whether that wording is a stable clock or a 2021-26 average.
- **PS-1(d).** Event-cluster bootstrap (events within 24 h pooled); planted worlds resampled from 2021-26 events with their real clustering (calibrates the band rule); placebo OI dips (random times matched on symbol and vol) as the no-flush centre.
- **Prior.** Analyst 0.40 -> capped **0.15**.
- **Realistic power.** About 40 effective events, SE of log M about 0.15, band margin 0.35, both clauses 0.8, haircut: **0.12**.
- **Decision changed.** The players-line wording after flushes (desk).
- **Null teaches.** The clock moved: quote it as a trailing-year median, not a constant.

### 12. DIR-SPECA-WKND-BY (WKNDTR): the seen weekend lead on the one unsplit stream

- **Claim.** bystream trades; weekend = entry inside research.calendar's TradFi weekend window. **D = mean hedged net R (SIDEH's leave-one-out alt basket) of weekend entries - weekday entries, averaged over sides. H1 (the seen lead's direction): D < the widest q025 line and D < 0 in both IS halves.** Contradicts iff D > the widest q975 line. HO reported.
- **Why.** v6 now enters zoo_ew and bookv1_specA on weekends against a seen zoo lead (weekend worse). bookv1_specA is spec A; the Bybit-only spec A stream was never split by weekend.
- **PS-1(d).** (i) pseudo-weekend shift (Tuesday-Wednesday); (ii) within-week permutation of entry-day labels; (iii) week-block bootstrap; (iv) planted equal-mean worlds.
- **Prior.** Post hoc: analyst 0.09 -> **0.03**.
- **Realistic power.** -0.10 R shrunk to -0.067, R sd 1.7, about 3,300 vs 8,400 trades, week-cluster design effect 4: **0.06**.
- **Decision changed.** The desk's read of v6 weekend entries for bookv1_specA (the forward read H-GATEX-11 / D-GATEX11-STATUS decides; this only adds context).
- **Null teaches.** No weekend penalty on Bybit-only spec A: the zoo lead does not generalise to spec A.

### 13. OVL-CRY-DVOLSCALE (DVOLCAL): the crypto sleeve scaled by its DVOL-state calibration

- **Claim.** Walk-forward multipliers exp(-/+ Delta_t / 2) in top / bottom DVOL-tercile weeks (Delta_t from item 8 on data before t) vs unscaled; **statistic: Sharpe difference, H1 > the widest q975 line.** Run only if REP-VIXCAL-DVOL-CRY does not contradict.
- **PS-1(d).** Random-state scalings matched in scaled share and size (V11CAP's lesson); centred week bootstrap; planted zero-gain worlds.
- **Prior.** 0.03 (overlay). **Realistic power 0.01.**
- **Decision changed.** None before its own forward track.
- **Null teaches.** No money in the state note even if the calibration moves.

### 14. FWD-V6V5-F (LIVEMIR): v6 vs v5 on the 2027 candidate list (forward, paired)

- **Claim.** From 2027-01-09 00:00 UTC to 2027-06-30, two deterministic shadow books built from the logged trend candidate list (all candidates as if approved; the AI book is not read), under v6 and v5 rules; daily P&L in % of equity with funding booked. **Statistic: Sharpe(v6) - Sharpe(v5); H1 > the widest q975 line.** Also reported: vol ratio, ES5 ratio, max drawdown, the number of daily-stop days. Read on or after 2027-07-15.
- **Why.** The forward record of the user's rule change against the rules it replaced, on identical candidates.
- **PS-1(d).** Paired stationary bootstrap (20-day blocks); random tie-break worlds; planted equal-Sharpe worlds.
- **Prior.** 0.03 (overlay, forward). **Realistic power 0.01** (six months, books correlated about 0.8).
- **Decision changed.** None alone; it is the forward companion to V6BOOK's replay.
- **Null teaches.** The forward half-year cannot separate the rule sets; V6BOOK's replay numbers carry the decision.

## 7. Exact checks (no prior; descriptive)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-V6-P** | V6BOOK / LIVEMIR | Does the replay reproduce its parents, and are marks point in time? | RB-1: er_trades 4,941 trades and AUD-ER-FUND's F_R means (0.050 IS / 0.0185 HO); at-risk day-drawdown semantics on a hand-built day (intent.rs:491); hourly marks coverage per symbol-year (lake 1h vs bn1h); replay file sha frozen | pktaud, lake bars, bn1h | both premises |
| 2 | **D-V6-BIND** | V6BOOK | How often does each limit bind under v6, v5 and live5? | counts only: share of candidates refused by slots, one-per-symbol, gross 3x, daily stop, per-day count (v5), budget clause and gross (live5); distributions of open count and same-side count; days in each k bin (no P&L, no R) | replay | the powers of items 1, 4, 6 (n blocked, days per k bin) |
| 3 | **D-V6-DDCLOCK** | V6BOOK | How does the paper book compute the day drawdown? | code reading (at-exec paper book, at-risk intent.rs) and equity.jsonl cadence: mark source, open P&L included or not, UTC day start, weekend days; whether a breach blocks pending pegs | config, crates, paper equity.jsonl | the replay's stop definition matches the engine |
| 4 | **D-LIVE5-BUDGET** | LIVEMIR | What does the budget clause do at 5 x 2 USD? | arithmetic from live.rs:750 and config at d5dd1ad: which entry is refused after a realised loss of x USD; the gross 400 USD cap vs er_trades stop distances (share of trades whose 2 USD size exceeds 80 USD notional) | config, crates, pktaud stops | AUD-LIVE5-TRACK's interpretation |
| 5 | **D-GATEX11-STATUS** | WKNDTR | What does H-GATEX-11 now measure? | H-GATEX-11 scores blocked zoo_ew / bookv1 weekend candidates 'as if taken'; since c8a6d36 (S20270102-2000) they are taken. List its episodes before / after the change and state the two options for the desk: close the shadow at the change and open a real-entry read, or keep one id with an annotation (ledger note, the desk's call) | gatex forward log, ledger | the ledger entry (before 2027-01-08) |
| 6 | **D-WKND-BY-P** | WKNDTR | How many bystream entries fall in the TradFi weekend window, and did any programme print a weekend split of bystream? | counts per half / side / liquidity tercile; keys of TSTOPBY, SPECLIQ, BYBOOK, SIDEH, CLUSBR, CLUSEXIT result files (names only) | bystream, result files | DIR-SPECA-WKND-BY stays at 0.03 or becomes SEEN |
| 7 | **D-WKNDPEG-P** | WKNDTR | Does flow_1m cover the weekend closes? | book_cov >= 0.9 share per symbol at weekend vs weekday 4h closes, Part A / B; COSTSESS's printed keys | flow_1m, costsess | MEC-WKND-PEGCOST-F feasibility |
| 8 | **D-DVOLCAL-P** | DVOLCAL | Is DVOL point in time, and does the crypto sleeve carry an ex-ante variance? | known_ts - event_ts lags of dvol_close (FEEDQA: 14.8 % > 60 min); weeks per tercile per period; daily_crypto / inst_N_V0 columns; bystream sigma coverage; RB-1 of AUD-V11-VIXCAL's Delta +0.398 | alt_series, trendsr, bystream, vixst | DVOLCAL premise |
| 9 | **D-COINHC-P** | COINHC | How many coins are eligible per origin? | per origin: coins with >= 8 trailing and >= 3 forward trades; sector-cluster sizes; HLAUD panel 3's printed fields (names) | bystream, hlaud | COINHC premise (power restated) |
| 10 | **D-CLASSRF-P** | PASSV27 | Does the forward cache carry V11's markets weekly in 2027, and does the frozen decomposition reproduce? | trendsr.forward per-market coverage from 2027-01-01; D-XSTS-DECOMP's 80-86 % reproduced on the stored panel | trendsr, v11sig | TRT-V11-CLASSREV-F registration |
| 11 | **D-FLUSH-P** | PASSV27 | Does the event rule reproduce on lake OI 4h alone? | D-RELEV-HALFLIFE's Bybit median (8.0 d) and funding median (1.1 d) on lake OI 4h + funding 2021-26; events per half-year (counts) | lake OI / funding | TRT-RELEV-HL-F registration (before 2027-01-04) |

## 8. Launch order and RAM (light slots, `--mb 600-700`, at most two at a time)

**Desk loops have priority** (the biases loop was starved on 01-02 at a 1,200 MB request): a research programme yields when the governor reports a desk loop waiting. **No governed job in the BiG360 nightly window (20:45 .. 01:30 UTC).** Keep at least 1.2 GB free. At most two of these programmes at once.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 0 | **Registrations with deadlines**: TRT-RELEV-HL-F (after D-FLUSH-P) before 2027-01-04; FWD-V6V5-F and the D-GATEX11-STATUS ledger note before 2027-01-08 18:00 UTC (the next TradFi weekend) | 01-03 02:00 UTC onward | light, `--mb 600`, minutes | registration only; no 2027 statistic may be looked at before |
| 1 | **V6BOOK**: D-V6-P, D-V6-BIND, D-V6-DDCLOCK; register three ids; run | next free slot from 01:30 UTC 01-03 | light, `--mb 700`; about 1 h (4,941 trades, hourly marks for 23 symbols built once) | write the marks file once; LIVEMIR reuses it |
| 2 | **LIVEMIR**: D-LIVE5-BUDGET; register AUD-LIVE5-TRACK and MEC-V6-FUNDDRAG (FWD-V6V5-F at item 0); run | beside item 1, or right after it | light, `--mb 700`; about 1 h | the live5 replay needs only the shared marks |
| 3 | **COINHC**: D-COINHC-P; register; run | any free slot | light, `--mb 600`; under 30 min | one parquet, 11,746 rows |
| 4 | **DVOLCAL**: D-DVOLCAL-P; register AUD-STOPCAP-DVOL and REP-VIXCAL-DVOL-CRY; run; the overlay only if the replication does not contradict | any free slot | light, `--mb 600`; under 1 h (the overlay's null worlds at `--mb 700`) | DVOL read by known_ts |
| 5 | **WKNDTR**: D-WKND-BY-P, D-WKNDPEG-P; register two ids; run | any free slot | light, `--mb 600`; about 1 h (one symbol-day of flow_1m at a time) | later read 2027 H1 registered with the primary |
| 6 | **PASSV27**: D-CLASSRF-P; register TRT-V11-CLASSREV-F | any free slot | light, `--mb 600`; minutes | no run until the read dates |

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **A walker for the v6 candidate log** (new, no download): the paper book logs decisions, but FWD-V6V5-F and the V6BOOK / LIVEMIR later reads need the full deterministic candidate list per session kept as a file (as GATEX's forward.parquet did to 12-26); confirm the gatex-style candidate log is still written under harness v6 or restart it | KB per day | FWD-V6V5-F, the IP-1 later reads in section 10 | **high before 01-08** |
| 2 | **Disk** (carried, queue 000: 20 GB floor about 01-13, full about 02-10) and the off-disk copy of the irreplaceable option history | - | every 2027 read, incl. the DVOL and flow_1m later reads | **high** |
| 3 | **FRED refresh** (carried; the lake's fred partitions do not carry DFII10 / VIXCLS / T10YIE) | KB | AUD-V11-VIXCAL-L, OVL-V11-VIXSCALE-L, TRT-V11-RRBETA-XREG-L; the VIX arm of REP-VIXCAL-DVOL-CRY's HO | medium |
| 4 | **bn1h refresh** (carried; ends 2026-12-28) | about 0.2 GB | hourly marks for the V6BOOK / LIVEMIR later reads where lake 1h bars are missing; TRANCHE; 22 registered reads | medium |
| 5 | **Pre-2026-11 depth history** (new, low: Bybit or Binance order-book snapshots with weekends) | GB | an IS segment for MEC-WKND-PEGCOST-F | low |
| 6 | **flow_3s keep / archive** (carried) | archive | the 02-03 reads (not needed by this round: flow_1m only) | **high** (DCHK22) |
| 7 | **CFTC 2027, BTC option fits 2027, altwk raw** (carried) | KB-MB | FWD-COTR5S-F, CONVX / VRPTR / WKDGAP later reads, LBK-CARRYX1-L | medium |

## 10. Below the cut (kept for later rounds)

- IP-1 later reads if the premises confirm thin holdouts (all passive once item 1 of section 9 holds): MEC-V6-DLSTOP-ROT-L and AUD-LIVE5-TRACK-L on the 2027 H1 candidate log (deterministic shadows, not the AI book), MEC-V6-FUNDDRAG-L (lake funding), MEC-WKND-PEGCOST-F's 2027 H1 part (registered with it), AUD-STOPCAP-DVOL-L (DVOL collector plus the Bybit-only walk, needs the by1h refresh named in BYBOOK).
- A v6 daily-stop variant (e.g. a stop that flattens, or one that blocks only same-side adds): only after V6BOOK, and only as the user's rule change with a new paper track.
- A coin filter for the server's Bybit-only universe: only after COINHC, as its own overlay id with a forward read.
- A state-dependent stop cap: only after AUD-STOPCAP-DVOL, as the user's change to H-STOP1's posterior rule.
- The live slot choice by E[R]: only after AUD-LIVE5-TRACK's arm, as the user's change (new live track).

## 11. Caveats

- **Survival here licenses a risk description, a stop or sizing input, a live-vs-paper reading rule, a cost budget or a context line, not edges.** The two overlays and the post hoc id are priced as what they are (0.03).
- **V6BOOK and LIVEMIR replay only two of the three v6 trend sleeves** (er_trades has tsmom30 and zoo_ew; bookv1_specA enters the paper book too). An arm adds EDGE20's Binance spec A stream if it fits `--mb 700`; otherwise the replay understates v6 concentration (a third same-direction sleeve adds positions).
- **The replay's day drawdown is marked on hourly closes**; the engine may mark differently (D-V6-DDCLOCK). Hourly marks miss intrahour troughs, so the replay fires the stop slightly less often than an engine marking on ticks.
- **er_trades is the live walk on lake history** (designed 2026-11/12 on the same history): hindsight inflates the sleeves' R means for every rule set alike; statistics here are differences within the same replay, so the bias mostly cancels, but blocked-vs-admitted R (item 4) inherits it.
- **The live5 replay ignores minimum lots, peg non-fills and live stop slip**; at 2 USD per trade some symbols cannot be traded at the intended size (D-LIVE5-BUDGET counts them).
- **2020-26 is llm_in_sample**; the HO halves are short (about 180 days for V6BOOK / LIVEMIR, 26 weeks for DVOLCAL, 5.5 months for bystream). Flow data are all post-cutoff and eight weeks long.
- **Powers are the script's, not the premise's.** Today's programmes found ideation powers optimistic even after the widest-line correction; V6BOOK's powers also rest on assumed blocked-set sizes that D-V6-BIND replaces.
- **Pilot notes (disclosed).** Every data read ran under the governor (two count scripts, one power script, rc 0). er_trades, trisk, gatex, ws16 and bystream were read for schemas, row counts, spans and label counts (sleeve, PX9, segment, weekday, weekend flag); no R, funding, sigma or hit column was aggregated. Lake tables were read for spans, row and symbol counts. Result files (hlaud, tiershr, vixst) were read for key names only.

## 12. Raw idea index (65)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | the daily loss stop blocks opposite-side (rotation) entries under v6 | KEEP | MEC-V6-DLSTOP-ROT |
| R02 | blocked entries' R vs admitted R | KEEP | AUD-V6-DLSTOP-COST |
| R03 | co-movement rises with the same-side count | KEEP | MEC-V6-CROWDRHO |
| R04 | funding per position-day rises with the same-side count | KEEP | MEC-V6-FUNDDRAG |
| R05 | the live 5-slot book tracks the paper 10-slot book | KEEP | AUD-LIVE5-TRACK |
| R06 | v6 vs v5 paired forward on the candidate list | KEEP | FWD-V6V5-F |
| R07 | per-coin spec A haircut on Bybit-only coins | KEEP | REP-TIERSHR-BYCOIN |
| R08 | spec A weekend entries on the Bybit-only stream | KEEP | DIR-SPECA-WKND-BY |
| R09 | weekend peg entry cost on flow_1m | KEEP | MEC-WKND-PEGCOST-F |
| R10 | crypto trend sleeve realised / ex-ante variance by DVOL tercile | KEEP | REP-VIXCAL-DVOL-CRY |
| R11 | stop-hit calibration by DVOL tercile | KEEP | AUD-STOPCAP-DVOL |
| R12 | crypto sleeve scaled by its DVOL calibration | KEEP | OVL-CRY-DVOLSCALE |
| R13 | the class-level reversal persists in 2027 | KEEP | TRT-V11-CLASSREV-F |
| R14 | the OI rebuild clock is stable in 2027 | KEEP | TRT-RELEV-HL-F |
| R15-R25 | replay premise; limit-binding census; day-drawdown clock; live budget arithmetic; H-GATEX-11 status; bystream weekend counts; flow_1m weekend coverage; DVOL timing and sleeve ex-ante; coin eligibility; forward-cache coverage; flush rule on lake OI | D | D-V6-P, D-V6-BIND, D-V6-DDCLOCK, D-LIVE5-BUDGET, D-GATEX11-STATUS, D-WKND-BY-P, D-WKNDPEG-P, D-DVOLCAL-P, D-COINHC-P, D-CLASSRF-P, D-FLUSH-P |
| R26 | day drawdown on daily-close marks | VAR | MEC-V6-DLSTOP-ROT, AUD-V6-DLSTOP-COST |
| R27 | blocked entries on liquidation-burst days | VAR | AUD-V6-DLSTOP-COST |
| R28 | the stop at 1 / 2 / 3 % | VAR | AUD-V6-DLSTOP-COST |
| R29 | book Sharpe with vs without the stop | VAR | AUD-V6-DLSTOP-COST (money reading) |
| R30 | N_eff(k) and co-stop by k | VAR | MEC-V6-CROWDRHO |
| R31 | funding drag by side and era | VAR | MEC-V6-FUNDDRAG |
| R32 | live slot choice by E[R] vs first-come | VAR | AUD-LIVE5-TRACK |
| R33 | per-coin haircut at 3 / 12 months, by side and liquidity | VAR | REP-TIERSHR-BYCOIN |
| R34 | VIX as a second state for the crypto sleeve | VAR | REP-VIXCAL-DVOL-CRY |
| R35 | universe-L er_trades as a second stop-cap panel | VAR | AUD-STOPCAP-DVOL |
| R36 | zoo_ew vs tsmom30 weekend splits on er_trades / WS16 / GATEX | SEEN | printed three times |
| R37 | tsmom30 weekend exemption forward | DUP | H-GATEX-10 |
| R38 | blocked zoo_ew / bookv1 weekend entries as if taken | DUP | H-GATEX-11 (D-GATEX11-STATUS) |
| R39 | same-side / correlation-aware caps | DUP | H-TRISK-2 |
| R40 | book vol targeting | DUP | H-TRISK-1 |
| R41 | same-cluster co-stops | DUP | CLUSRISK, MEC-CLUS-JOINTSTOP-BY |
| R42 | stress correlation, one bet | DUP | STRESSCORR, REP-CORRST-BN |
| R43 | funding per trend trade | DUP | AUD-ER-FUND and its JANREP read |
| R44 | cost levels by session | DUP | COSTSESS |
| R45 | later reads of XSFUT / HLAUD / VIXCAL / BOOKRES / REALRT | DUP | DIR-FUT-XSSLV-L, AUD-BIAS-HALFLIFE-L, AUD-V11-VIXCAL-L, MEC-LIQ-BOOKRES-L, TRT-V11-RRBETA-XREG-L |
| R46 | sleeve kill rules | DUP | KILLMON, KILLSCALE, KILLFUT |
| R47 | vol state vs forecast for single assets | DUP | H-RL2 |
| R48 | stop-cap posterior drift | DUP | H-STOP1, GATEAUD |
| R49 | OI quadrant / OI exhaustion after flushes | EXH | CTRPTY, OIEXH |
| R50 | retail long / short crowding | EXH | CTRPTY |
| R51 | cluster breadth as a trend filter | EXH | CLUSBR |
| R52 | option-state timing with a DVOL term | EXH | VRPTR |
| R53 | V11 VIX-state scaling again | EXH | OVL-V11-VIXSCALE |
| R54 | class-level XS tilt | EXH | XSFUT, OVL-V11-XSTILT |
| R55 | stop-burst direction | EXH | CRLEAD |
| R56 | book refill after liquidations | EXH | BOOKRES |
| R57 | fear and greed as context | LOW | no decision |
| R58 | ranking v6 sleeves by forward Sharpe inside six months | LOW | KILLFUT: nothing separates inside 181 days |
| R59 | funding recovery predicts OI rebuild speed | LOW | wording only |
| R60 | tranching the live 5-slot book at 2 USD | COST | minimum lots |
| R61 | AI-decided paper book weekend vs weekday P&L | POW | principle 1; 60 closed AI trades months away |
| R62 | v6 paper day-drawdown record on six months alone | POW | kept as IP-1 later reads |
| R63 | weekend trend entries on TradFi perps | POW | few symbols and weekends |
| R64 | pre-2026-11 depth history for weekend costs | DATA | gap 5 |
| R65 | FRED refresh | DATA | gap 3 (carried) |
