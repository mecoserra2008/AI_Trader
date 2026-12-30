# IDEATION-20 2026-12-30i: crypto on US market holidays, clusters for the coins no sector label covers and an alt-index beta clause, the FOMC +90 .. +120 tail on alts, how long trend winners need against the desk's 72-hour time stops, US releases and FOMC in ETH option prices, a loop-health audit, and three later reads to register before 2027 data (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the sixth round priced under charter v4. Section 7 lists 12 exact checks (D-ids) that need no prior. **Every programme here starts after 2027-01-01 02:00 UTC** (the BiG360 scanner window runs 2026-12-30 20:30 .. 2027-01-01 02:00). The three later reads in LATER20 must be registered before 2027-01-04 00:00 UTC, the start of the first 2027 data they read (section 8).

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - the charter v4 paragraph of research/PIPELINE.md and research/reports/meta4_2026-12-30.md, as applied by IDEATION-18 (2026-12-30g) and IDEATION-19 (research/ideation/2026-12-30h_candidates.md, 08671d6), whose structure and CSV columns this file follows;
  - research/PIPELINE.md at origin 17725af (re-checked at e71eae4 before commit): the running table (EDGE19, this round), queue 0a-13, the forward-reads paragraph and the 'Done recently' list through OPTREL;
  - today's results through their bearing sections and result commits: research/reports/{discx, relfut, d2scope, cryup, dchk18, desknum, desknum2, signat, stopbn, edge18, xcoup, crystate, sighar, captrue, clustr, dchk19, d2fine, optrel}_2026-12-30.md, and research/reports/edge19_premise_2026-12-30.md. **EDGE19 (OVL-VENUE-SWITCH, OVL-STOP44-WS16) was running when this screen was done; it finished at 18:21 UTC (both inconclusive in both segments: the venue rule never left the perp after 2023; the 4.4 stop D -0.009 / -0.017 / +0.040 R, HO -0.031), read only at commit time and changing nothing here; nothing below touches the venue switch or a truth-level stop for spec A** (EDGE20 reuses its block label-swap randomisation rule). DCHK19 part 2 (D-KNOWNTS-RERUN) is specified in IDEATION-19 and queued; it is not re-specified here;
  - research/hypotheses.yaml at origin 17725af (2,939 top-level ids), research/hypotheses_pending and research/ledger/forward_reads.yaml. Every id and programme name below was checked against the registry, the pending blocks, PIPELINE, the ledger and the ideation files of rounds 1-19: none collides. The registry was also searched by topic (holiday, time stop, straddle, alt index, weekend implied variance, ETH options, absorption, funding guard) to route duplicates (section 5);
  - crates/atx/src/live.rs (plan time stops: intent `context.time_stop_h`, enforced by `atx live watchdog`) and research/live/DESK_POLICY.md (the funding guard).
- **Data hashes** (sha256[:16], computed by the pilot): data/research/news/events/events.parquet 6133404fe9cba040 (unchanged since IDEATION-19), cotx/raw QQQ 1283d21a4a8a2cf8. The Binance 1m klines (relx/binance_klines_1m, ix/raw/k1m), by1h, bn1h, options_eth and the lake's Bybit 1h bars are hashed by each premise (paths stated in section 2).
- **Light pilot.** One script ran under the governor (`.venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name ideation20`), rc 0 on its only run, about two minutes. It returned **counts only**: Binance 1m bars inside FOMC +60 .. +180 min windows per symbol and era (a bar count against 118 of 120 minutes, no price read beyond the timestamp column); NYSE-holiday weekdays (weekdays without a QQQ row) per era and bn1h BTC hours on them; ETH option days with >= 20 next-day-expiry trades before 08:00 UTC, on CPI / NFP / FOMC days; by1h units with >= 2,000 bars per segment, with and without a bn1h file and a (non-'other') sector label; the lake's Bybit 1h symbols and history lengths. A text grep counted the plan time stops in data/journal and data/sessions (`"time_stop_h"`: 72 h fourteen times, 24 h twice, 120 h once). **No outcome of any candidate was computed:** no return, variance, ratio, implied variance, correlation, cluster, MAE, hold time, QLIKE or R.
  - Pilot notes (disclosed): registry, ledger and PIPELINE copies from origin were written to /tmp (hy.yaml, fr.yaml, pl.md, res.jsonl; copies of git-tracked files). The results file was grepped for the verdict words of the O6F / IEV ids only (to price ETHOPT's kinds); no statistic was read from it beyond what today's commits print.
- **Seen before writing (disclosed):** every verdict and number in the reports above, in particular: OSA-CLUS-SECT (D +0.038 / +0.170, HO +0.178; cluster and label pair sets overlap 20-24 %; CLUSTR's bearing names 'an alt-index beta clause' as a candidate test); OSA-FUTCLUS-CAP (IS only, linkage-dependent); MEC-D2FOMC-5M (BTC Bybit 5m: +60 .. +90 2.72x, +90 .. +120 2.34x, +120 .. +180 1.71x IS / 0.97 E3 / 1.20 HO, press-conference half hour 6.41x); REP-D2FOMC-BN1H (the bn1h coin panel's 15:00 ET bar 2.17x and 16:00 ET bar 1.49x IS, 0.94 HO); AUD-D2-RELHR (RELGAP: the release hour on a 36-coin bn1h panel); MEC-IEV-CPI-ALL / MEC-IEV-NFP (BTC lev by era; NFP 0.96x / 1.00x / 1.33x; the 2026-12-04 HO day lev 2.49, fit RMSE 0.089); MEC-STOPTRUTH-BYNEW (truth 4.33 / 4.21; listed < 365 days 4.37 / 4.64; age terciles); OSA-HAR1D-BYNEW and its arms (default 180-day fit -0.091 / -0.080; short fits -0.094 / +0.825; < 365 days +0.030 / +0.197; >= 365 days +0.118 / -0.084); XCOUP's 16:00 ET arm (dollar +0.135, gold +0.124 pooled, 2020-04 .. 2025H1); CRYSTATE (a regime, not a state); D-XSV3-GAP (the v3 hole 12-20 22:09 .. 12-25 01:39, 200 slots, 'not run (xs_v3 code hash mismatch ...)' every hour while live_nn exited 0); D-HARCARD (the packet's HAR is agent.session._daily_har, no fallback); AUD-SRZ-HOLD-BN; EDGE18; the EDGE19 premise (percentile bootstraps false-pass 5.8-8.8 %; the block label-swap randomisation at 30-day blocks replaced them). Where a candidate's target or its neighbour was seen, the candidate moves to data the earlier test did not read, or becomes a 2027 read, and says so (section 5, SEEN).
- Files: this report and `research/ideation/2026-12-30i_top20.csv` (IDEATION-19's columns; `judged_power` is the realistic power from the pilot counts, section 2; `before_2030_utc` states the launch window).

## 0. Summary

- **Raw ideas screened: 66.** 18 are specified candidates (section 6). 12 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 18) | 18 |
| D | exact check: a premise, replay, count or census (section 7) | 12 |
| VAR | folded into a kept candidate as an arm | 10 |
| DUP | registered id, finished programme, forward read or quantified D-check | 9 |
| LOW | no decision would use the answer | 3 |
| COST | cost break-even unreachable at our fees | 2 |
| POW | underpowered on the data on disk | 4 |
| DATA | needs a download first (section 9) | 3 |
| EXH | on the exhausted list | 1 |
| SEEN | its target or its data were already seen | 4 |

- **Eight programmes plus a check bundle**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-19). None may run before 2027-01-01 02:00 UTC.

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | start |
|---|---|---|---|---|---|---|---|---|
| 1 | **USHOL**: crypto variance on NYSE-holiday weekdays (bn1h 2021-26, three eras; BTC-USD daily 2015-20) and a holiday factor in the printed daily sigma | MEC-USHOL-CRY | 0.260 | 3 (+1 D) | 0.72 | 0.28 | **0.64** | 01-01 02:00 (first slot) |
| 2 | **CLUSX**: clusters for the 502 Bybit-only coins no sector label covers, an alt-index beta clause beside btc_beta, and where CME BTC sits among the futures | MEC-CLUS-UNMAP | 0.260 | 3 (+3 D) | 0.72 | 0.38 | **0.61** | after 01-01 02:00 |
| 3 | **TSTOP**: how long do spec A winners need, against the desk's 72-hour plan time stops (bn4h three eras; Bybit-only coins) | MEC-TSTOP-TRUTH | 0.260 | 2 (+2 D) | 0.52 | 0.33 | **0.47** | after 01-01 02:00 |
| 4 | **ALTD2**: does the FOMC +90 .. +120 min excess hold on alts? Binance 1m, 2021-26 | MEC-D2FOMC-ALT1M | 0.260 | 1 (+1 D) | 0.26 | 0.12 | **0.35** | after 01-01 02:00 |
| 5 | **ETHOPT**: do ETH options price CPI, FOMC and NFP days? (2024-11 .. 2026-12) | MEC-IEV-ETH-CPI | 0.260 | 3 (+1 D) | 0.78 | 0.31 | **0.35** | after 01-01 02:00 |
| 6 | **LOOPH**: a loop-health detector for producers that log 'not run' and exit 0, as a forward audit | AUD-LOOPH-F | 0.300 | 1 (+1 D) | 0.30 | 0.12 | **0.23** | register 01-01 02:00 .. 01-03 (read window from 01-04) |
| 7 | **LATER20**: a pooled-coefficient HAR for young coins, SIGHAR's split print rule, and the 16:00 ET dollar / gold coupling, on 2027 data | OSA-PANELHAR-L | 0.200 | 3 (+1 D) | 0.26 | 0.08 | **0.14** | **register 01-01 02:00 .. 01-03 23:59** (before 2027-01-04) |
| 8 | **EDGE20**: the cluster clause and the 72-hour time stop on spec A's book, priced as overlays | OVL-CLUSCAP-WS16 | 0.030 | 2 (+1 D) | 0.06 | 0.03 | **0.11** | after 01-01 02:00 |
| - | **DCHK20**: the source of the post-11-13 BTC option fits and the 2026-12-04 NFP fit, the desk's time-stop census, the HAR split's branch census | (D only) | - | 0 (+3 D) | - | - | - | after 01-01 02:00 |

- **What the screen found before any test:**
  1. **US market holidays have never been studied on crypto.** The registry's only holiday mentions are TradFi-side (overnight gaps, weekend definitions; H-V2 states 'NYSE holidays not modelled (known simplification)'). QQQ's calendar gives **18 / 16 / 21 NYSE-holiday weekdays in 2021-22 / 2023-24H1 / 2024H2-26H1 (HO 3: 07-03, 09-07, 11-26)**, every one with all 24 bn1h BTC hours, and 27 / 28 in 2015-17 / 2018-20 on BTC-USD daily. The desk prints a weekend multiplier (R-VOL-1) and runs weekend MM on calm weekends; a US holiday is a weekday with the same TradFi absence and no multiplier.
  2. **The sector labels cannot cover the desk's wider universe.** config/sectors.yaml has 112 entries (16 'other'). Of the 534 by1h coins without a bn1h file that have >= 2,000 bars in 2024H2-26H1, **502 have no label or 'other'** (HO 312 of 344); of all 703 by1h units, 609. CLUSTR showed clusters beat labels on bn1h; whether clusters mark common risk among unlabelled coins at all (against random pairs) was never measured, and it is the case a cluster clause in at-risk would have to cover.
  3. **The desk's trend trades carry 72-hour plan time stops; spec A exits on its signal.** 14 of the 17 plan time stops in the journal are 72 h (2 x 24 h, 1 x 120 h). Spec A's walks (STOPBN: 155 / 114 / 171 / 48 6-sigma winners per era on bn4h universe L; CAPTRUE: 2,660 / 528 on Bybit-only coins) have never reported how long winners take to reach their exit. Two live time-stop exits happened today (XRP, ETH).
  4. **Binance 1m klines cover the FOMC +60 .. +180 window for alts.** Symbols with full windows at every meeting: **26 / 38 / 57 (2021-22 / 2023-24H1 / 2024H2-26H1; 30 / 41 / 85 at >= 75 % of meetings)**, BTC and ETH at all 16 / 12 / 16; HO 196 symbols at 3 of 4 meetings (the k1m files end 2026-12-19). D2FINE was BTC only, and the bn1h panel's 15:00 ET bar cannot split +90 .. +120 out.
  5. **ETH options cover every US release and FOMC day since 2024-11-21.** Days with >= 20 next-day-expiry trades before 08:00 UTC: 763 (2024-11-21 .. 2026-12-23); **CPI 18 / 18 and NFP 18 / 18 in 2024-11 .. 2026-06, 6 / 6 each in HO; FOMC 13 / 13 and 4 / 4.** OPTREL read BTC only. The ETH history starts at Deribit's retention edge (DCHK19), so its oldest month falls off the source every month (data gap 1).
  6. **The lake's Bybit 1h bars are a passive 2027 feed for the desk's own coins:** 92 symbols, 25 with >= 365 days of history and 39 with >= 180 days at 2026-12-30 17:00. That is where SIGHAR's narrowed print rule (HAR only with the default fit on coins listed >= 365 days) can be tested on data nobody has seen.
  7. **OPTREL's holdout rests on fits after the option history ends.** The BTC history ends 2026-11-13 23:00 (DCHK19), yet OPTREL's HO NFP reading is carried by 2026-12-04 (lev 2.49, RMSE 0.089). Where those fits come from has not been written down (D-OPTFIT-SRC).
- **Recommended first three after 01-01 02:00** (section 8): **LATER20 + LOOPH** registration (git only, minutes; before 2027-01-04 00:00 UTC), **USHOL** (bn1h BTC / basket and BTC-USD daily, one light slot, under 1 h), **CLUSX** (by1h streamed, about 1.5 h).
- **Expected yield, honestly.**
  - The 18 priors sum to **3.62** under v4. Weighted by the pilot's realistic power, they sum to **1.64**; apply META4's 1.4x single-id error to any one power.
  - Read it as **1-3 strict supports** among the measurement ids with power 0.5-0.7 (MEC-CLUS-UNMAP, MEC-TSTOP-TRUTH, MEC-TSTOP-TRUTH-BY, OSA-ALTBETA-CLAUSE), **inconclusive as the modal outcome** for the 13-55-event ids (USHOL, ALTD2, ETHOPT), and three 2027 reads plus one forward audit.
  - Kinds: mechanical 10, own structural 3 (one later read), audit 1 (forward), overlay 2, post hoc 2 (later reads). **A strict survival on a measurement kind is not an edge**: each licenses a sigma factor, a same-bet clause, a time-stop default, a D2 scope, a label or a monitor. The two edge ideas are priced at 0.03.

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across, audit 0.30, own structural 0.20 | **No replication is claimed.** The strict-survivor parents available today (OSA-CLUS-SECT; MEC-STOPTRUTH-BYNEW; AUD-SRZ-HOLD-BN) change unit, target or metric in every child here, so each child is priced mechanical (0.26) or own structural (0.20). **Counter-readings disclosed:**<br>- MEC-IEV-ETH-CPI carries MEC-IEV-CPI-ALL's estimator and design to a new asset; a replication reading would give min(0.65 / 1.5, 0.50) = 0.43. Kept at mechanical 0.26 because the parent is not a strict survivor (HO inconclusive) and ETH's window is one regime.<br>- MEC-CLUS-UNMAP extends OSA-CLUS-SECT (strict) to unlabelled coins against a different comparator (random pairs, not labels); a replication reading would give 0.40. Kept at 0.26: the comparator changes, so it is a new measurement.<br>- AUD-HARSPLIT-L reads a rule SIGHAR found in its arms; an own-structural reading would price it 0.20. Priced post hoc (0.03) because the split was chosen after it was seen.<br>- MEC-XC16-L reads XCOUP's 16:00 ET arm (seen) on 2027 days; a mechanical reading would give 0.26. Priced post hoc (0.03).<br>- No trait is kept: per-coin holiday response and per-coin hold times have 16-21 events or 1-10 winners per coin (POW). |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | OVL-CLUSCAP-WS16 and OVL-TSTOP72-WS16 (overlays, 0.03). Screened out by cost: MM on US holidays at our fees with the 3 s data that exist (two holidays), a holiday short-vol straddle (exhausted / cost) |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even in sigma, clause, window, time-stop or label units |
| IP-1 uses the premise pilot's power | Every judged power is a placeholder from section 2's counts; the premise restates it with a real-noise simulation. Later reads: AUD-HARSPLIT-L and OSA-PANELHAR-L (SIGHAR's by1h test was one regime and its arms are seen), MEC-XC16-L (the 16:00 ET arm was seen; only new days can test it). Holdouts with 3-6 events (USHOL HO 3, ETHOPT HO 4-6) get -L reads at registration if the premise power is below 0.3 |
| PS-1(d): null simulation of the registered metric with the real design | **Today's lesson applied: SIGHAR's premise null was 2.6x too light in IS, CLUSTR's fixed-k rule produced giant clusters, EDGE19's percentile bootstrap passed falsely 5.8-8.8 %, CRYSTATE's contradiction clause had no minimum cell count.** Per programme:<br>- **USHOL**: pseudo-holiday draws from ordinary weekdays with the same weekday mix (Mondays dominate) give the design null's q95 of the log RV ratio; the null's dispersion is taken from real bn1h log RV24 (not Gaussian); a minimum of 3 holidays per cell is written into every clause;<br>- **CLUSX**: random budget-matched pairs give D 0 (placebo); a planted block structure is recovered; budget matching (CLUSTR amendment 1) and calibrated multipliers (amendment 2) are carried; for MEC-FUTCLUS-BTC a permutation of BTC_F's returns across years gives the chance rate of joining any one cluster;<br>- **TSTOP**: hold times of a simulated spec A stream with known durations are recovered; the entry-day bootstrap's coverage is checked by simulation before it is used (EDGE19's lesson);<br>- **ALTD2**: D2FINE's 2,000 same-month placebo draws on the alt basket (calibrated A at 1.2, B at 1.2 / 1.5); leave-one-out reported because BTC's B was carried by three meetings;<br>- **ETHOPT**: OPTREL's design null (20,000 pseudo-event reps from matched days) on the ETH fits; an injected 0.25 log bump recovered on 13-18 events;<br>- **LOOPH**: the detector on 11-15 .. 12-30 snapshots recovers the v3 hole (seen; it is the design target, so it calibrates, it does not test);<br>- **LATER20**: SIGHAR's calibrated multipliers re-derived on lake 1h noise (the lake's coins are the desk's, older on average than by1h-new);<br>- **EDGE20**: EDGE19's block label-swap randomisation at 30-day blocks for paired overlay differences (identical entries in both arms) |
| PS-1 premise step (RB-1 reproduction) | USHOL reproduces CRYTRAIT's pooled weekend ratio (the R-VOL-1 input) from frozen code; CLUSX reproduces CLUSTR's E3 D +0.170 and OSA-FUTCLUS-CAP's F2 +0.047; TSTOP reproduces STOPBN's winner counts (155 / 114 / 171 / 48) and CAPTRUE's (2,660 / 528); ALTD2 reproduces D2FINE's RR_A 2.721 / RR_B 2.341 from Bybit 5m with frozen code; ETHOPT reproduces OPTREL's BTC lev on five days; LATER20 reproduces SIGHAR's default-fit arm on by1h; EDGE20 reproduces spec A's signal-exit R on bn4h (STOPBN stream) |
| PS-1 proxy rule (b) | Named proxies: weekdays without a QQQ row for 'NYSE holiday' (half-days are trading days; Christmas 2026 is past QQQ's last row 2026-12-22); the Binance 1m perp for 'the alt' (Bybit has no 1m history before 2026-11); ETH option trades' hourly VWAP ATM fit for ETH implied variance at 08:00 UTC (O6F's estimator); the lake's Bybit 1h bars for the desk's universe in 2027 |
| TW-1 | Nothing is tuned on outcomes: matched-day rule (same weekday, weeks -4 .. +4, no event within 3 days; O6F / FOMCX), holiday factor 0.8 (fixed here, the decision value), 72 h (the desk's modal plan time stop), k at the labels' budget, the alt index (equal-weight, ex BTC / ETH / the coin), the alt basket (Binance coins with full windows at >= 75 % of the era's meetings), the HAR split (SIGHAR's bearing verbatim) |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | No return claim among the measurement ids: `tier3a_eligible: false`. The overlays could be tier3a only after a clean holdout pass net of every cost |
| Exhausted list | EXH: option monetisation around CPI / FOMC (an ETH event straddle) |
| Principle 1 | Nothing here reads LLM decisions. D-TSTOP-CENSUS counts the plan time stops written into intents (a parameter census); it does not evaluate the choices. OVL-TSTOP72-WS16 tests a mechanical rule on spec A, not the desk's decisions |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| release / FOMC calendar | data/research/news/events/events.parquet (6133404fe9cba040) | as IDEATION-19: CPI / NFP / FOMC per era; **FOMC meetings 2021-22 / 2023-24H1 / 2024H2-26H1 / HO: 16 / 12 / 16 / 4**; first 2027 events NFP 01-08, CPI 01-13, FOMC 01-27 | ALTD2, ETHOPT, USHOL (event exclusion) |
| NYSE holidays | cotx/raw QQQ (1283d21a4a8a2cf8), weekdays without a row, 2015-01 .. 2026-12-22 | **2015-17 27, 2018-20 28, 2021-22 18, 2023-24H1 16, 2024H2-26H1 21, HO 3 (2026-07-03, 09-07, 11-26)**; all 58 holidays since 2021 have 24 bn1h BTC hours (bn1h BTC starts 2021-01-01) | USHOL |
| Binance 1m perp klines | relx/binance_klines_1m (180 symbols, yearly files, IS) and ix/raw/k1m (198 symbols, through 2026-12-19, HO) | **FOMC +60 .. +180 min fully covered (>= 118 of 120 bars) at every meeting: 26 / 38 / 57 symbols (2021-22 / 2023-24H1 / 2024H2-26H1); at >= 75 % of meetings 30 / 41 / 85; BTC and ETH 16 / 12 / 16; HO 196 symbols at 3 of 4 meetings** | MEC-D2FOMC-ALT1M |
| ETH options history | data/research/options_eth (26 monthly files, 2024-11-21 .. 2026-12-23) | **days with >= 20 next-day-expiry trades before 08:00 UTC: 763; CPI 18 / 18, NFP 18 / 18, FOMC 13 / 13 (2024-11-21 .. 2026-06); HO 6 / 6, 6 / 6, 4 / 4** | ETHOPT |
| Bybit 1h perps | casclong/by1h (775) | **>= 2,000 bars: 703 in 2024H2-26H1, 510 in HO; without a bn1h file 534 / 344, of which unlabelled or 'other' 502 / 312**; sectors.yaml 112 entries (16 'other') | MEC-CLUS-UNMAP, MEC-TSTOP-TRUTH-BY |
| Binance 1h / 4h perps | casclong/bn1h (180), bn4h | units as IDEATION-19 (36 / 56 / 170 / 167 with >= 2,000 bars); spec A 6-sigma winners per era 155 / 114 / 171 / 48 (STOPBN) | OSA-ALTBETA-CLAUSE, MEC-TSTOP-TRUTH, EDGE20 |
| futures daily | cotx/raw (25 futures since 2006; BTC_F 2017-12-18 .. 2026-12-22) | BTC_F gives 8 full yearly origins 2018-2025 for the futures clustering (2026 partial) | MEC-FUTCLUS-BTC |
| lake Bybit 1h | data/lake/bars/venue=bybit/price_type=last/freq=1h (1,196 files) | **92 symbols, 25 with >= 365 days and 39 with >= 180 days; last bar 2026-12-30 17:00 UTC** (live, passive) | AUD-HARSPLIT-L, OSA-PANELHAR-L, MEC-XC16-L (BTCUSDT) |
| plan time stops | data/journal, data/sessions (`context.time_stop_h`) | **72 h x 14, 24 h x 2, 120 h x 1** (text count) | TSTOP, OVL-TSTOP72-WS16, D-TSTOP-CENSUS |
| desk snapshots and loop logs | research/desk/<date>/<hhmm>/, live_nn logs | DCHK19: 830 slots 2026-11-15 .. 12-30; stale xs v3 208, geometry 7, tape 3, funding 0 | LOOPH |
| BTC options history and fits | data/research/options (ends 2026-11-13 23:00), o6fomc / optrel rows | OPTREL's HO rows run to 2026-12; source of post-11-13 fits not stated | D-OPTFIT-SRC |
| Bybit 1m before 2026-11, TradFi perps' hourly history, CFTC TFF for CME BTC | none | - | DATA (section 9) |

## 3. Method

- **Generation.** Five directions, each walked against the data on disk, the done list and the exhausted list:
  1. follow-ups today's reports name: an alt-index beta clause (CLUSTR), the 16:00 ET dollar / gold coupling (XCOUP), the HAR split print rule (SIGHAR), a loop-health flag for 'not run' producers (DCHK19), NFP vs CPI option pricing since 2024H2 (OPTREL), the FOMC +90 .. +120 tail beyond BTC (D2FINE), young-listing stop truth (CAPTRUE);
  2. the user's standing priorities: trend (time stops, same-bet clause, stop truth) and options (ETH history, irreplaceable), edge-first capital-agnostic edges at analyst / 3, COT positioning, reflexivity, macro modelling with clustering, many model families (a pooled-coefficient HAR beside the per-coin HAR) with assumption checks;
  3. desk numbers that a pending decision would change (printed daily sigma on holidays, the sector clause for unlabelled coins, the plan time-stop default, the D2 window's scope);
  4. crowd-vs-rule leads from the desk (the funding guard on shorts: routed to H-DESK-FG1 / H-TRT-FGUARD, DUP);
  5. honest edge ideas priced at analyst / 3.
- **Screens, in order:** a decision uses the answer; novelty (registry, pending, ledger, rounds 1-19); the exhausted list; data actually on disk (pilot); power from pilot counts; seen data; cost break-even; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-19.
- **Realistic power** from the pilot's counts, with today's real-noise lessons: log-RV ratios with day-level dispersion taken from bn1h (a matched-day log RV24 residual sd of about 0.45-0.55 for BTC; SIGHAR showed simulated noise can be 2.6x too light, so each power is quoted at the heavier end); cluster Delta differences with CLUSTR's real SEs (0.016-0.025 per era); variance ratios with D2FINE's meeting-cluster widths (B 1.49-3.40 on 49 meetings); implied-variance bumps with OPTREL's era SEs; hold-time shares with binomial entry-day widths; effects shrunk by a third (META3); joint power = product over segments.
- **Statistics (house rules):** log returns, vol-standardised; ratios of sums with event-cluster bootstraps and a placebo-calibrated rule; log RV ratios against a pseudo-event design null; QLIKE with HAC day-cluster intervals and calibrated multipliers; Holm within a programme; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading.
- **Segments.** IS / HO split at 2026-07-01. USHOL: 2021-22, 2023-24H1, 2024H2-26H1 on bn1h (2015-17 and 2018-20 on BTC-USD daily); CLUSX: by1h 2024H2-26H1 (one regime) and bn1h 2023-24H1 / 2024H2-26H1; futures yearly 2018-2025; TSTOP: bn4h three eras, by4h 2024H2-26H1; ALTD2: three eras 2021-26; ETHOPT: 2024-11-21 .. 2026-06 (one regime); LATER20 and LOOPH: 2027.

## 4. What is on disk, what is closed, what is left

| direction | on disk | closed (DUP / done / exhausted) | left, and its form here |
|---|---|---|---|
| **calendar variance** | bn1h 2021-26; BTC-USD daily 2014 ..; QQQ calendar | weekends (H-W1, H-V2, R-VOL-1, CRYTRAIT: pooled multiplier, no per-coin term); weekend VRP and straddle (H-W7, H-OPT1); TradFi overnight and weekend gaps (TFLONG, WKCARRY) | **MEC-USHOL-CRY**, **OSA-USHOL-SIGMA**, **MEC-USHOL-BTCD** |
| **same-bet rule (clusters)** | by1h, bn1h, cotx | labels beyond btc_beta (REP-SECT-BN), clusters vs labels on bn1h (OSA-CLUS-SECT, strict), its 2027 read (OSA-CLUS-SECT-L), futures clusters vs classes (OSA-FUTCLUS-CAP), stress correlation (STRESSCORR: contradicts) | **MEC-CLUS-UNMAP**, **OSA-ALTBETA-CLAUSE**, **MEC-FUTCLUS-BTC**; D-CLUS-VENUE, D-CLUSBLOCK |
| **trend exits** | bn4h, by4h; journal intents | exit variants incl. a 30-day time stop for zoo_ew (H-WS16-4); stop cap and truth (STOPBN, CAPTRUE); truth-level stop (EDGE19, running) | **MEC-TSTOP-TRUTH**, **MEC-TSTOP-TRUTH-BY**, **OVL-TSTOP72-WS16**; D-TSTOP-CENSUS |
| **D2 window** | Binance 1m 2021-26, Bybit 5m BTC | BTC +90 .. +120 (D2FINE: contradicts the 90-min window); the bn1h panel's 15:00 and 16:00 ET bars (D2SCOPE, seen); the release hour on 36 coins (RELGAP, seen) | **MEC-D2FOMC-ALT1M** |
| **options** | BTC 2020-01 .. 2026-11, ETH 2024-11 .. 2026-12 | BTC FOMC (O6F), CPI in O6F windows (REP-IEV-CPI), every CPI / NFP day on BTC (OPTREL), event straddles (O6F-M1/M3: contradicts; EXH) | **MEC-IEV-ETH-CPI**, **MEC-IEV-ETH-FOMC**, **MEC-IEV-ETH-NFP**; D-OPTFIT-SRC |
| **printed daily sigma** | by1h, bn1h (read), lake 1h (2027 unread) | native print (SIGNAT), HAR vs house on bn1h (SIGNAT arm) and by1h-new (SIGHAR: inconclusive; arms seen), age factor (OSA-SIGFAC-AGE), OSA-HAR1D-L (bn1h 2027) | **AUD-HARSPLIT-L**, **OSA-PANELHAR-L**; D-HARSPLIT-CENSUS |
| **desk loop hygiene** | snapshots, loop logs | producer staleness census (D-XSV3-GAP), liveness of non-desk feeds (D-LIVE-1, queue 7) | **AUD-LOOPH-F**; D-LOOPH-REPLAY |
| **cross-asset coupling** | cotx daily, bn1h, lake 1h | rates / dollar / gold shocks on the UTC day (XCOUP; -L reads running), the up-side state (CRYSTATE) | **MEC-XC16-L** (2027) |
| **edges at analyst / 3** | spec A streams | wick fades (EDGE18), venue switch and truth stop (EDGE19, running), funding guard (H-DESK-FG1) | **OVL-CLUSCAP-WS16**, **OVL-TSTOP72-WS16** |

## 5. Screening results

- **D (12):** section 7.
- **VAR (10):**
  1. the day after a holiday, and Good Friday alone (MEC-USHOL-CRY);
  2. an alt basket and ETH beside BTC (MEC-USHOL-CRY);
  3. holiday factors 0.7 / 0.9 and the weekend multiplier itself (OSA-USHOL-SIGMA);
  4. Ward linkage, k at 1.5x the label budget, weekly re-clustering (MEC-CLUS-UNMAP);
  5. the alt index cap-weighted, and the union clause labels + alt beta (OSA-ALTBETA-CLAUSE);
  6. the time from entry to 80 % of final MFE; losers' hold times; 120 h (MEC-TSTOP-TRUTH);
  7. ETH alone and the +30 .. +60 press-conference half hour on alts (MEC-D2FOMC-ALT1M);
  8. the ETH / BTC implied-bump ratio on the same days (ETHOPT);
  9. strike-filtered and D+2 fits (ETHOPT);
  10. a GARCH(1,1)-t daily fit as a second challenger (OSA-PANELHAR-L).
- **DUP (9):** weekend implied variance and the weekend straddle (H-W7, H-OPT1); the funding guard on shorts, the desk's crowd-vs-rule lead (H-DESK-FG1, H-TRT-FGUARD); a 30-day time stop for spec A's family (H-WS16-4); stop truth on young listings (MEC-STOPTRUTH-BYNEW's age arms and its -L read); COT crowding and semivariance (H-COTR-1); walk-forward macro PCA (H-COTX-9); the 2027 NFP / CPI option reads (MEC-IEV-NFP-L, MEC-IEV-CPI-ALL-L); the bn1h cluster read on 2027 (OSA-CLUS-SECT-L); a truth-level stop (OVL-STOP44-WS16, running).
- **LOW (3):** NFP minus CPI lev on BTC since 2024H2 (both are recorded; the D2 decision already has OPTREL's bearing); an absorption ratio of the crypto panel as a state for the 3-slot cap (no rule would use it before a cluster clause exists); cluster membership persistence (D-CLUS-P already reported month-to-month agreement).
- **COST (2):** MM on US holidays (3 s data hold two holidays; maker spread capture on BTC is below the adverse move on thin days per WKMM's nulls); an ETH short straddle on non-event days at Deribit fees plus the failed half-spread model (D-TCAL-2).
- **POW (4):** per-coin holiday response (16-21 holidays per era); TradFi perps on US holidays (no TradFi files in by1h; 2025-26 only); per-coin time-stop truth (1-10 winners per coin); ETH NFP alone in HO (6 days).
- **DATA (3):** Bybit 1m history before 2026-11 (a Bybit-native alt D2 test); CFTC TFF positions in CME BTC futures (carried; crypto COT positioning); an exchange holiday calendar for Asian markets (a CNY / Golden Week crypto test).
- **EXH (1):** an ETH event straddle around CPI / FOMC (option monetisation around CPI / FOMC).
- **SEEN (4):** the FOMC +120 .. +180 tail on alts (the bn1h panel's 16:00 ET bar is that window: 1.49x IS / 0.94 HO, seen; dropped); the CPI / NFP release half hour on alts (RELGAP's release hour on 36 coins contains it; dropped); a pooled-coefficient HAR on by1h-new coins (SIGHAR computed the comparator's QLIKE there; re-routed to OSA-PANELHAR-L on lake 2027); the 16:00 ET dollar / gold coupling on 2020-04 .. 2025H1 (XCOUP arm; re-routed to MEC-XC16-L; no BTC intraday before 2020 on disk: Binance 1m starts 2021, Bybit 5m 2020).

## 6. Full specifications, top 18 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime | start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MEC-USHOL-CRY | USHOL | mechanical | 0.260 | 1.5 | 0.9 | 1 | 0.371 | 0.50 | yes (3 IS eras, pooled + no era contradicted) | after 01-01 02:00 |
| 2 | MEC-CLUS-UNMAP | CLUSX | mechanical | 0.260 | 1.5 | 0.85 | 1 | 0.352 | 0.70 | no (by1h 2024H2-26H1 + HO; new units) | after 01-01 02:00 |
| 3 | MEC-TSTOP-TRUTH | TSTOP | mechanical | 0.260 | 1.5 | 0.85 | 1 | 0.352 | 0.65 | yes (3 IS eras) | after 01-01 02:00 |
| 4 | MEC-D2FOMC-ALT1M | ALTD2 | mechanical | 0.260 | 1.5 | 0.85 | 1 | 0.352 | 0.45 | yes (3 IS eras) | after 01-01 02:00 |
| 5 | OSA-USHOL-SIGMA | USHOL | own structural vs alternative | 0.200 | 1.5 | 0.9 | 1 | 0.290 | 0.35 | yes (3 IS eras) | after 01-01 02:00 |
| 6 | OSA-ALTBETA-CLAUSE | CLUSX | own structural vs alternative | 0.200 | 1.5 | 0.85 | 1 | 0.275 | 0.55 | yes (2 IS eras) | after 01-01 02:00 |
| 7 | MEC-USHOL-BTCD | USHOL | mechanical | 0.260 | 1 | 0.9 | 1 | 0.254 | 0.30 | yes (2015-17, 2018-20) | after 01-01 02:00 |
| 8 | MEC-FUTCLUS-BTC | CLUSX | mechanical | 0.260 | 1 | 0.85 | 1 | 0.241 | 0.35 | yes (8 yearly origins 2018-25) | after 01-01 02:00 |
| 9 | AUD-LOOPH-F | LOOPH | desk audit (forward) | 0.300 | 1 | 0.7 | 1 | 0.230 | 0.40 | no (2027-01 .. 03) | register before 2027-01-04 00:00 UTC; read 2027-04 |
| 10 | MEC-TSTOP-TRUTH-BY | TSTOP | mechanical | 0.260 | 1 | 0.8 | 1 | 0.228 | 0.60 | no (by4h 2024H2-26H1 + HO; new units) | after 01-01 02:00 |
| 11 | MEC-IEV-ETH-CPI | ETHOPT | mechanical | 0.260 | 1 | 0.6 | 1 | 0.176 | 0.45 | no (2024-11 .. 2026-06, one regime) | after 01-01 02:00 |
| 12 | MEC-IEV-ETH-FOMC | ETHOPT | mechanical | 0.260 | 1 | 0.6 | 1 | 0.176 | 0.45 | no (one regime) | after 01-01 02:00 |
| 13 | MEC-IEV-ETH-NFP | ETHOPT | mechanical | 0.260 | 1 | 0.6 | 1 | 0.176 | 0.30 | no (one regime) | after 01-01 02:00 |
| 14 | OSA-PANELHAR-L | LATER20 | own structural (later read) | 0.200 | 1 | 0.5 | 0.5 | 0.110 | 0.30 | yes (2027) | register before 2027-01-04 00:00 UTC; read 2027-07 |
| 15 | OVL-CLUSCAP-WS16 | EDGE20 | overlay | 0.030 | 3 | 0.7 | 0.5 | 0.073 | 0.25 | yes (2 IS eras) | after 01-01 02:00 |
| 16 | OVL-TSTOP72-WS16 | EDGE20 | overlay | 0.030 | 2 | 0.85 | 1 | 0.071 | 0.60 | yes (3 IS eras) | after 01-01 02:00 |
| 17 | AUD-HARSPLIT-L | LATER20 | post hoc re-test (later read) | 0.030 | 1.5 | 0.5 | 0.5 | 0.033 | 0.35 | yes (2027) | register before 2027-01-04 00:00 UTC; read 2027-07 |
| 18 | MEC-XC16-L | LATER20 | post hoc re-test (later read) | 0.030 | 1 | 0.5 | 0.5 | 0.025 | 0.15 | yes (2027) | register before 2027-01-04 00:00 UTC; read 2028-01 |

Analyst priors are in the CSV (`analyst_prior`). Families are registry labels mapped by research/ledger/trials.yaml: DESKAUD maps to FORECAST (do not write FORECAST as a registry label); USHOL takes CRYTRAIT's label, CLUSX takes CLUSTR's, TSTOP takes STOPBN's, ALTD2 takes D2FINE's, ETHOPT takes OPTREL's (O6FOMC -> OPTIONS), as each premise checks with `ledger.family_of`; the overlays take the label the premise checks (TRISK -> TREND_OVERLAY, as EDGE19). D-ids are descriptive (DESKAUD, no trial count). **Cross-regime** means two or more IS eras, or a 2027 read of a quantity first measured in 2026 or earlier; CLUSX's by1h test, TSTOP's by4h test and ETHOPT are one regime, disclosed in each id.

---

### 1. MEC-USHOL-CRY (USHOL primary): is crypto quieter on US market holidays?

- **Claim.** On NYSE-holiday weekdays (weekdays without a QQQ row; 18 / 16 / 21 in 2021-22 / 2023-24H1 / 2024H2-26H1), BTC's UTC-day realised variance RV24 (sum of squared bn1h log returns) is below that of matched ordinary days: lr = mean over holidays of ln RV24(H) - mean ln RV24(matched), matched = same weekday, weeks -4 .. +4, no NYSE holiday, CPI / NFP / FOMC within 3 days excluded (O6F / FOMCX rule). H1: pooled IS lr < 0 with ub90 < 0 **and** below the design null's q05, **and** no IS era with lb90 > 0. Contradicts iff the pooled lb90 > 0 (crypto is busier on US holidays). HO (3 days) reported.
- **Why.** The desk scales sigma for the TradFi weekend (R-VOL-1) and makes markets only on calm weekends; a US holiday removes the same TradFi participants on a weekday and the desk prints nothing for it. ETF flows (US hours) are absent on holidays.
- **Comparator.** CRYTRAIT's frozen weekend ratio code (the R-VOL-1 input), FOMCX's matched rule.
- **Data.** casclong/bn1h BTCUSDT (2021-01-01 ..); cotx/raw QQQ (1283d21a4a8a2cf8); events.parquet.
- **Arms.** Equal-weight basket of bn1h coins with >= 2,000 bars in the era; ETH; the day after a holiday; Good Friday alone (it falls on a Friday with Asian and European markets also shut); Monday holidays only.
- **Test.** Holiday-cluster bootstrap (Thanksgiving and the following Friday are one cluster when both are in the window; no other clustering needed); design null = pseudo-holiday sets drawn from ordinary weekdays with the same weekday mix, real bn1h log RV24 (PS-1(d)); Holm within USHOL. Every clause needs >= 3 holidays per cell (CRYSTATE's mistake).
- **PS-1(d).** The design null on the real calendar passes at most 5 %; an injected lr of -0.15 on 55 days is recovered with the stated power; the null's dispersion is the real one (SIGHAR's lesson).
- **Prior.** Analyst 0.50 (thinner TradFi presence lowers crypto activity on weekends by about a third; weekdays keep Asia and Europe, so a smaller effect is likely). 0.333, capped **0.260**.
- **Realistic power.** Matched-day log RV24 residual sd about 0.5 for BTC, so the pooled SE of lr is about 0.07 on 55 holidays; at a true lr of -0.15 shrunk to -0.10, one-sided pass about 0.55, with the no-contradiction clause **0.50**. The HO (3 days) has no power: an -L read (2027, 9 holidays, lake BTCUSDT 1h, passive) is registered with the programme if the premise power stays below 0.3.
- **Cost break-even.** A holiday factor of 0.8 on daily sigma widens nothing and tightens printed ranges by 11 %; for MM, a calm-day rule that already admits weekends would admit holidays.
- **Decision changed.** Whether US holidays get the weekend treatment: R-VOL-1-style sigma scaling in the printed day sigma and the weekend MM calm rule extended to holiday weekdays (desk / user).
- **Null teaches.** Crypto's weekday activity is global; the TradFi weekend effect is a weekend effect, not a US-absence effect.

### 2. MEC-CLUS-UNMAP (CLUSX primary): do clusters mark common risk among the coins no sector label covers?

- **Claim.** Monthly, from data known at the month start: on by1h coins with >= 720 trailing hours and no sector label or 'other' (502 of 534 Bybit-only coins with >= 2,000 bars in 2024H2-26H1; 312 of 344 in HO), BTC-beta residuals over the trailing 720 h, average-linkage clustering on 1 - residual correlation cut at the k whose within-pair count matches a fixed budget (the label budget per coin that CLUSTR used on bn1h, amendment 1). D = Delta_clus - Delta_random, where Delta is the within-pair minus cross-pair mean residual correlation over the next 720 h and Delta_random uses budget-matched random pairs. H1: D > 0 with calibrated lower bound > 0 in 2024H2-26H1 (18 monthly origins from 2025-01); HO (6 origins) reported.
- **H0 / H1.** H1 as stated. Contradicts iff the calibrated upper bound < 0.
- **Why.** CLUSTR's clusters beat labels on bn1h, but the labels cover only 112 coins; the desk trades about 160 and by1h holds 609 unlabelled units. A cluster clause in at-risk is only worth a Rust change if it works where the labels are missing (D-SECT-3: 92 unmapped symbols).
- **Comparator.** clustr (frozen: budget matching, calibrated multipliers, NW lag 2), random budget-matched pairs.
- **Data.** casclong/by1h (unlabelled coins), config/sectors.yaml (as CLUSTR hashed it).
- **Arms.** Ward linkage; k at 1.5x the budget; weekly re-clustering; labelled Bybit-only coins (32) as a control; the young-listing subset (< 180 days).
- **Prior.** Analyst 0.60 (residual co-movement among young listings is strong: launchpad and theme waves) -> 0.40, capped **0.260**. **Realistic power** 0.70 IS (thousands of pairs; CLUSTR's E3 effect 0.17 against labels, larger against random); HO 0.40 on 6 origins (CLUSTR's calibrated HO power was 0.23 on 5).
- **Cost break-even.** A cluster clause at the label budget blocks a similar number of entries to the sector clause (D-CLUSBLOCK counts the overlap); the gain is avoiding same-bet doubles among coins the labels never see.
- **Decision changed.** The same-bet rule for unlabelled coins: a cluster clause (Rust, at-risk, user) or a hand label refresh (D-SECT-3).
- **Null teaches.** Young-listing residual correlation is transient noise; refresh labels by hand and leave unlabelled coins to btc_beta.

### 3. MEC-TSTOP-TRUTH (TSTOP primary): do spec A's winners need more than 72 hours?

- **Claim.** On bn4h universe L, WS16 spec A trades walked with the live stop (stop_k 4.0, STOPBN's stream, frozen), among winners (net R > 0 at the signal exit), the share whose signal exit comes more than 72 h after entry is >= 0.5: entry-day bootstrap lb90 > 0.5 in each of 2021-22, 2023-24H1 and 2024H2-26H1; HO reported. Contradicts iff ub90 < 0.5 in an era.
- **Why.** 14 of 17 plan time stops in the journal are 72 h; the desk's trend entries borrow spec A's signal but exit on a time stop. If most winners need longer, the time stop cuts the trend payoff where it is made.
- **Comparator.** stopbn / gateaud walks (frozen); H-WS16-4's 30-day time stop arm (zoo_ew).
- **Data.** casclong/bn4h, bn1h; STOPBN's winner counts as RB-1.
- **Arms.** 120 h and 24 h; the time from entry to 80 % of the final MFE; losers' hold times; the share of winners' total R earned after 72 h (descriptive, no verdict weight).
- **PS-1(d).** A simulated stream with known holding times recovers the share; the entry-day bootstrap's 90 % coverage is checked by simulation before use (EDGE19's lesson).
- **Prior.** Analyst 0.55 (4h trend signals typically hold for days) -> 0.367, capped **0.260**. **Realistic power** 0.65 (hundreds of winners per era; a binomial share's SE about 0.04 with entry-day clustering about 0.06).
- **Cost break-even.** None in money for this id: it fixes the time-stop default's unit. The money question is OVL-TSTOP72-WS16.
- **Decision changed.** The plan time-stop default for trend intents (desk; the desk writes `context.time_stop_h`): 72 h, or the winners' q75 / q90 hold.
- **Null teaches.** Winners resolve within three days; a 72 h time stop loses little and caps exposure.

### 4. MEC-D2FOMC-ALT1M (ALTD2 primary): does the FOMC +90 .. +120 min excess hold on alts?

- **Claim.** On Binance 1m perp klines, an equal-weight basket of alts (ex BTC, ETH) with full +60 .. +180 windows at >= 75 % of the era's meetings (30 / 41 / 85 symbols), the realised variance ratio of B (+90 .. +120 min after the 14:00 ET statement) against D2GATE's 8 matched days (RELGAP pairs, 50 x 56-day cap) exceeds 1.2: placebo-calibrated (2,000 same-month placebo draws) pass in pooled IS 2021-01 .. 2026-06 (44 meetings) with no era's ratio below its placebo q05. Contradicts iff the pooled B ratio is below the placebo-calibrated 1.2 line (the alt excess is over by +90). HO (3 meetings in k1m) reported.
- **Seen (disclosed).** D2FINE's BTC ratios (A 2.72, B 2.34, +120 .. +180 1.71 IS); the bn1h panel's 15:00 ET bar (2.17x), which aggregates A and B. B on alts was never computed and cannot be derived from the hour.
- **Why.** The D2 window gates every crypto entry, not only BTC. If alts finish by +90 while BTC does not, a BTC-only 120-min window is the cheaper rule.
- **Comparator.** d2fine (frozen design, placebo calibration), d2gate matched days.
- **Data.** relx/binance_klines_1m (IS), ix/raw/k1m (HO); events.parquet.
- **Arms.** ETH alone; A (+60 .. +90); the press-conference half hour (+30 .. +60); uncapped; the basket at 100 % coverage (26 / 38 / 57).
- **Prior.** Analyst 0.60 (alts follow BTC's macro moves with higher beta) -> 0.40, capped **0.260**. **Realistic power** 0.45 (BTC's B was lumpy: three meetings carried it, leave-one-out 1.95-2.53; the basket averages idiosyncratic noise but not the meeting clustering).
- **Cost break-even.** D-FOMCWIN-COST: under a half-open window a 120-min end blocks no clock entries; the stake is 30 extra minutes on 8 days a year for every coin.
- **Decision changed.** D2's FOMC window: 120 min for every crypto (D2FINE's bearing) or BTC / ETH only (user). **Null teaches.** Alts settle by +90; a 120-min window is needed only for the majors.

### 5. OSA-USHOL-SIGMA (USHOL): a holiday factor in the printed daily sigma

- **Claim.** At 00:00 UTC origins on NYSE-holiday weekdays, multiplying the corrected house daily variance (1.33 x 24 sigma_1h^2) by 0.8^2 lowers QLIKE against next-day RV24 by at least 1 %: ub95 of z = QL_hol - 0.99 QL_house below 0, pooled over bn1h coins with >= 2,000 bars, 2021-26H1 (55 holidays, day-cluster HAC, premise-calibrated multipliers). Contradicts iff lb95 of QL_hol - QL_house > 0.
- **Arms.** Factors 0.7 / 0.9; the R-VOL-1 weekend multiplier itself; BTC only.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.200**. **Realistic power** 0.35 (55 days; SIGNAT / SIGHAR showed QLIKE differences are skewed and need calibrated multipliers, so the nominal 1.96 is not used).
- **Decision changed.** A holiday line in the printed daily sigma (desk; a packet version change if adopted). **Null teaches.** The house sigma already absorbs holiday quiet (it is trailing 1h-based), so a factor adds nothing.

### 6. OSA-ALTBETA-CLAUSE (CLUSX): an alt-index beta clause beside btc_beta

- **Claim.** Monthly, on CLUSTR's bn1h panel: each coin's beta to an equal-weight alt index (ex BTC, ETH and the coin), orthogonalised to BTC, over the trailing 720 h; the clause pairs two coins whose alt-betas are both in the top tercile. Among pairs not already joined by btc_beta or the same coin, D = Delta_altbeta - Delta_labels (budget-matched to the labels' pair count, as CLUSTR) > 0 with calibrated lower bound > 0 in 2023-24H1 and 2024H2-26H1; HO reported. Contradicts iff the upper bound < 0 in an IS era.
- **Why.** CLUSTR's bearing names it: a two-number rule (btc_beta and alt_beta) is a small Rust change, where clustering needs a monthly job and a parameter hand-over. If the alt factor carries most of what the clusters found, the simple clause is enough.
- **Arms.** Delta_altbeta - Delta_clusters (expected negative; it prices what clustering adds); the union with labels; a cap-weighted alt index.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.200**. **Realistic power** 0.55 (CLUSTR's SEs 0.016-0.019 per era; the alt factor is a single common factor, so its gain over labels is likely smaller than the clusters').
- **Decision changed.** The same-bet clause's form in at-risk: alt_beta beside btc_beta, clusters, or labels (user). **Null teaches.** The common risk the clusters find is not one alt factor; a clause needs the cluster structure.

### 7. MEC-USHOL-BTCD (USHOL): holidays on BTC before the perp era

- **Claim.** On BTC-USD daily closes 2015-01 .. 2020-12 (27 + 28 NYSE holidays), mean ln |r|(H) - mean ln |r|(matched) < 0 (daily absolute log return, same matched rule; Pearson-type log-absolute target with its known bias cancelling in the difference), pooled with no sub-period (2015-17, 2018-20) contradicted.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.260**. **Realistic power** 0.30 (a single daily return is a noisy variance proxy: ln |r| has sd about 1.1). **Decision changed.** Whether a holiday effect is a durable feature or a post-ETF one (with MEC-USHOL-CRY). **Null teaches.** Before 2021 crypto ignored the US calendar; any effect is recent.

### 8. MEC-FUTCLUS-BTC (CLUSX): where does CME BTC sit among the futures?

- **Claim.** Yearly 2018-2025, with OSA-FUTCLUS-CAP's frozen design (trailing 252 days of vol-standardised daily returns, average linkage, budget-matched cut) on the 25 futures plus BTC_F, BTC_F falls in the cluster that holds ES_F / NQ_F in at least 6 of 8 years, against the permutation chance rate (BTC_F's returns shuffled across years).
- **Arms.** Ward; next-quarter correlation of BTC_F with the equity cluster vs the rest; 2026 (partial) reported.
- **Prior.** Analyst 0.45 (CRYEQ: equities fall on BTC stress days; outside stress the link is weak) -> 0.30, capped **0.260**. **Realistic power** 0.35 (8 discrete origins). **Decision changed.** Whether CME BTC (EDGE19's venue switch, the futures sleeve) counts against the equity group cap (user). **Null teaches.** BTC is its own group in the futures sleeve.

### 9. AUD-LOOPH-F (LOOPH): a loop-health detector, as a forward audit

- **Claim.** A fixed detector, replayed over the archived desk snapshots and loop logs of 2027-01-04 .. 2027-03-31: a producer is flagged when its artefact is older than 2x its cadence **or** its log carries a 'not run' / 'skip' line while the process exits 0. Truth = runs of >= 3 consecutive slots in which the producer's line is stale (artefact ages, as D-XSV3-GAP). H1: every truth run is flagged within 2 slots of its start (recall 1.0 with at least one run; if no run occurs, the recall clause is data-failed and reported) **and** the false-flag rate is <= 1 per producer-week (upper 90 % Poisson bound). Contradicts iff a truth run of >= 6 slots goes unflagged or the false-flag lower bound > 1 per week.
- **Seen.** The 12-20 .. 12-25 hole is the design target (D-LOOPH-REPLAY calibrates on it; it does not test).
- **Prior.** Analyst 0.55 -> 0.367, capped **0.300** (audit). **Feasibility 0.7** (the detector is a read-only replay; no desk code is edited; the read needs the snapshots and logs to keep being written). **Realistic power** 0.40 (stale runs are rare: 1 hole in 46 days).
- **Register before 2027-01-04 00:00 UTC.** **Decision changed.** Deploying a loop-health flag on producers' own artefacts and 'not run' lines (desk; DCHK19 bearing). **Null teaches.** The 'not run' line is not a reliable signal; monitor artefact ages only.

### 10. MEC-TSTOP-TRUTH-BY (TSTOP): the same on the desk's wider universe

- **Claim.** As MEC-TSTOP-TRUTH on by4h Bybit perps without a bn1h file (CAPTRUE's 595; 2,660 / 528 6-sigma winners), with the live stop walk, 2024H2-26H1; HO reported. One regime, new units.
- **Prior.** Analyst 0.50 -> 0.333, capped **0.260**. **Realistic power** 0.60. **Decision changed.** One time-stop default for every coin, or a shorter one for young listings (desk). **Null teaches.** Young-coin trends resolve faster; the default can differ by tier.

### 11. MEC-IEV-ETH-CPI (ETHOPT primary): do ETH options price CPI days?

- **Claim.** For every CPI day D from 2024-11-21, lev = ln w1(D) - mean ln w1(matched), with w1 ETH's D+1-expiry ATM total implied variance at D 08:00 UTC (O6F's estimator applied read-only to options_eth's hourly trades; no RMSE filter, as OPTREL disclosed) and FOMCX's matched rule; mean lev > 0 and above the design null's q95 (20,000 pseudo-event reps) on 18 days (2024-11-21 .. 2026-06); HO 6 reported. Contradicts iff mean lev < the null's q05.
- **Why.** CPI stays in D2 on BTC's option evidence in every era; ETH is the second-largest book coin and its own option market is independent evidence that the release is a crypto-wide event, not a BTC one.
- **Comparator.** optrel / o6fomc (frozen estimators).
- **Data.** data/research/options_eth (26 files; coverage 18 / 18 CPI days, pilot). Files opened read only.
- **Arms.** The ETH / BTC lev ratio on the same days; strike-filtered fits; D+2 expiry.
- **Prior.** Analyst 0.65 (BTC CPI lev 1.26x in 2024H2-26H1) -> 0.433, capped **0.260**. **Feasibility 0.6** (ETH fits must be built and validated: strikes, trades and RMSE per day in D-ETHOPT-P). **Realistic power** 0.45 (BTC's E3 passed on 23 days with lev 0.23; 18 days here).
- **Cost break-even.** None in money; D2 already applies to all crypto. **Decision changed.** None if supported (it confirms CPI in D2); if contradicted, ETH-specific D2 relief (user). **Null teaches.** ETH's option market does not separate CPI days; the release premium is a BTC-option feature.

### 12. MEC-IEV-ETH-FOMC (ETHOPT): ETH options on FOMC days

- **Claim.** As MEC-IEV-ETH-CPI on the 13 FOMC statement days 2024-11 .. 2026-06 (HO 4).
- **Prior.** Analyst 0.60 -> 0.40, capped **0.260**. **Realistic power** 0.45 (FOMC bumps are larger than CPI's on BTC; 13 days). **Decision changed.** The FOMC window's crypto-wide scope from the option side (with ALTD2). **Null teaches.** ETH options do not price the statement day.

### 13. MEC-IEV-ETH-NFP (ETHOPT): ETH options on payroll days

- **Claim.** As MEC-IEV-ETH-CPI on the 18 NFP days 2024-11 .. 2026-06 (HO 6).
- **Seen.** BTC's NFP lev in 2024H2-26H1 (1.33x, era pass); ETH's window lies inside that era, so this reads a different asset in the same regime.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.260**. **Realistic power** 0.30. **Decision changed.** NFP's D2 membership (OPTREL: keep it, or drop it with a re-check on 2027); an ETH null would weaken the BTC-only E3 pricing as evidence. **Null teaches.** NFP pricing since 2024H2 is a BTC-option feature.

### 14. OSA-PANELHAR-L (LATER20, later read): a pooled-coefficient HAR for young coins in 2027

- **Claim.** At 00:00 UTC origins 2027-01-04 .. 2027-06-30 on the lake's Bybit 1h coins whose per-coin HAR has no default fit (fewer than 180 days), a log-HAR with coefficients pooled across coins with a default fit (estimated point-in-time on lake and by1h history known at each origin, coin intercept shrunk to the pool) has lower QLIKE against next-day RV24 than the corrected house (1.33 x 24 sigma_1h^2) by >= 1 %, with SIGHAR's calibrated-multiplier rule re-derived on lake noise.
- **Why.** SIGHAR: per-coin short fits are much worse on young coins (+0.83 HO); the narrowed rule falls back to the corrected house for them. A pooled model is the standard fix for short histories and has never been fitted here.
- **Arms.** A GARCH(1,1)-t daily fit as a second challenger; coins of 30-90 vs 90-180 days.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.200**. **Feasibility 0.5** (lake bars accrue passively; the read needs no download; young-coin counts depend on 2027 listings in the lake: D-HARSPLIT-CENSUS). **Realistic power** 0.30.
- **Register before 2027-01-04 00:00 UTC; read on or after 2027-07-08.** **Decision changed.** The young-coin branch of the printed daily sigma (desk / user). **Null teaches.** Young-coin variance is idiosyncratic; the corrected house is the honest fallback.

### 15. OVL-CLUSCAP-WS16 (EDGE20): spec A's book with the cluster clause

- **Claim.** Spec A on bn4h with the live 3-slot cap and a same-bet clause: CLUSTR's budget-matched monthly clusters instead of sector labels (btc_beta unchanged), identical signals; net R per day of the book (S) higher with clusters: S_clus - S_lab > 0 with the block label-swap randomisation p < 0.05 at 30-day blocks in 2023-24H1 and 2024H2-26H1. Contradicts iff p_lo < 0.05 in an era.
- **Prior.** Analyst 0.25 -> 0.083, capped **0.030** (overlay). **Realistic power** 0.25 (the clause changes a minority of entries; D-CLUSBLOCK counts them). **Cost break-even.** Costs are per trade and identical in both arms; the difference is which trades the cap admits. **Decision changed.** The money case for the at-risk change (user). **Null teaches.** A better risk partition does not move the trend book at 3 slots.

### 16. OVL-TSTOP72-WS16 (EDGE20): spec A with the desk's 72-hour time stop

- **Claim.** Spec A on bn4h universe L with a 72 h time stop (exit at the first 4h close after entry + 72 h, unless the stop or the signal exit came first) vs the signal exit, identical entries; D = mean net R per trade (72 h) - (signal exit) > 0 with the block label-swap randomisation p_hi < 0.05 at 30-day blocks in each IS era. Contradicts iff p_lo < 0.05 in an era (the time stop costs R).
- **Prior.** Analyst 0.20 (time stops usually cut trend winners) -> 0.067, capped **0.030**. **Realistic power** 0.60 for the contradiction side (a large cost would be visible), 0.10 for H1. **Decision changed.** Whether the desk's 72 h plan time stops cost R on trend trades (desk; with MEC-TSTOP-TRUTH). **Null teaches.** If it contradicts, trend intents should carry the signal exit or the winners' q90 hold, not 72 h. Principle 1: this tests a mechanical rule on spec A, not the desk's decisions.

### 17. AUD-HARSPLIT-L (LATER20, post hoc): SIGHAR's narrowed print rule in 2027

- **Claim.** On the lake's Bybit 1h coins, 2027-01-04 .. 06-30, the split rule (har_sigma_day where the default 180-day fit exists and the coin is listed >= 365 days; har_short_fit treated as unavailable; else the corrected house) has lower QLIKE than the corrected house alone by >= 1 % (calibrated multipliers), and is not worse than HAR alone on the HAR branch.
- **Prior.** Analyst 0.50 -> **0.030** (post hoc; own-structural counter-reading 0.20). **Power** 0.35 (25 symbols with >= 365 days today, about 40 by mid-2027).
- **Register before 2027-01-04 00:00 UTC.** **Decision changed.** SIGHAR's narrowed proposal for the printed daily sigma (desk / user; a packet version change). **Null teaches.** The split was an artefact of SIGHAR's arms.

### 18. MEC-XC16-L (LATER20, post hoc): the 16:00 ET dollar and gold coupling in 2027

- **Claim.** On 2027 DX-Y >= +1.5 sd and |GC_F| >= 1.5 sd days (XCOUP's thresholds, frozen), BTC's log return from 16:00 ET the previous trading day to 16:00 ET (lake BTCUSDT 1h, passive) gives XCOUP's asymmetry D > 0 pooled over both shock types, with XCOUP's calibrated shift null.
- **Prior.** Analyst 0.40 -> **0.030** (post hoc: the 16:00 ET arm passed in sample and was seen; mechanical counter-reading 0.26). **Power** 0.15 (about 10 dollar and 20 gold shock days a year).
- **Register before 2027-01-04 00:00 UTC; read on or after 2028-01-10** (needs a user-approved cotx refresh). **Decision changed.** Whether FX and gold perps join the crypto stress cluster when the clocks are aligned (user; XCOUP bearing). **Null teaches.** The aligned arm was in-sample luck.

## 7. Exact checks (no prior; descriptive)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-USHOL-P** | USHOL | Is the holiday calendar right, and does CRYTRAIT reproduce? | QQQ-gap holidays vs a hand list of NYSE full closures 2015-2026 (half-days are trading days); matched days per holiday; bn1h coverage; RB-1: CRYTRAIT's pooled weekend ratio from frozen code; design-null calibration on real log RV24 | cotx/raw QQQ, bn1h, BTC-USD | USHOL premise |
| 2 | **D-CLUSX-P** | CLUSX | Do the unlabelled panels and the alt index build point in time, and does CLUSTR reproduce? | Unlabelled by1h units per month with 720 h; alt index composition; BTC_F in the futures panel per year; RB-1: OSA-CLUS-SECT E3 D +0.170 and OSA-FUTCLUS-CAP F2 +0.047 | by1h, bn1h, cotx | CLUSX premise |
| 3 | **D-CLUS-VENUE** | CLUSX | Do Bybit and Binance clusters agree on the same coins? | Monthly adjusted Rand of by1h vs bn1h clusters on the overlap coins, 2024H2-26H1 | by1h, bn1h | which venue's bars a cluster clause should read (desk / user) |
| 4 | **D-CLUSBLOCK** | CLUSX / EDGE20 | How many spec A entries would a cluster clause block that the sector clause does not, and vice versa? | Spec A entry counts on bn4h with each clause at the 3-slot cap; overlap; no R | bn4h, clusters | the Rust change's footprint (user) |
| 5 | **D-TSTOP-P** | TSTOP | Do the walks reproduce, and are hold times recoverable? | RB-1: STOPBN's winner counts (155 / 114 / 171 / 48) and CAPTRUE's (2,660 / 528); entry and exit bar times; bootstrap coverage on a simulated stream | bn4h, by4h | TSTOP premise |
| 6 | **D-TSTOP-CENSUS** | DCHK20 | Which plan time stops does the desk write, on which trades, and how do those trades end? | `context.time_stop_h` per intent (pilot: 72 h x 14, 24 h x 2, 120 h x 1) by kind (trend / other) and venue; exits by time stop vs stop / target / manual (counts) | data/journal, data/sessions, live state | the time-stop default (desk) |
| 7 | **D-ALTD2-P** | ALTD2 | Does the 1m file cover the windows, and does D2FINE reproduce? | Full-window counts per meeting and matched day (pilot: 26 / 38 / 57 at all meetings); RB-1: D2FINE's RR_A 2.721 / RR_B 2.341 from Bybit 5m with frozen code; Binance 1m BTC beside it as a venue check (descriptive) | relx 1m, ix k1m, lake 5m | ALTD2 premise |
| 8 | **D-ETHOPT-P** | ETHOPT | Can w1 be built for ETH, and does OPTREL reproduce? | O6F's price_day on ETH trades for every event and matched day: strikes, trades, fit RMSE; RB-1: OPTREL's BTC lev on five days; ETH matched-day availability | options_eth, options, optrel | ETHOPT premise |
| 9 | **D-OPTFIT-SRC** | DCHK20 | Where do OPTREL's post-2026-11-13 BTC fits come from, and is 2026-12-04 a fit artefact? | Trace the rows' source (recorder, optw3, live fits) and their hashes; 2026-12-04's trades, strikes and RMSE against its matched days; list every HO row built from a different source | o6fomc / optrel rows, deribit_rec, options | an SC-2 annotation on MEC-IEV-NFP's HO verdict if the day is an artefact (desk) |
| 10 | **D-HARSPLIT-CENSUS** | DCHK20 / LATER20 | How many desk coins fall in each branch of the split rule, now and by 2027-06? | Lake 1h and the desk's xs tokens: default fit and >= 365 days / short fit / unavailable, by month (projected from listing dates); the packet's _daily_har vs market_state's har_sigma_day branch by branch | lake 1h, desk snapshots | whether the -L reads have units (desk) |
| 11 | **D-LOOPH-REPLAY** | LOOPH | Does the detector catch the v3 hole, and how often does it cry wolf? | Replay on 2026-11-15 .. 12-30 (830 slots): flag latency on the 12-20 22:09 .. 12-25 01:39 run; flags per producer-week on fresh slots; 'not run' lines per loop | research/desk, loop logs | AUD-LOOPH-F's thresholds (fixed before registration) |
| 12 | **D-EDGE20-P** | EDGE20 | Do the overlay walks reproduce spec A? | RB-1: spec A's signal-exit R on bn4h (STOPBN stream); identical entries in both arms; randomisation coverage at 30-day blocks (EDGE19's rule) | bn4h | EDGE20 premise |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, 2-3 at a time)

**No job may run from 2026-12-30 20:30 UTC to 2027-01-01 02:00 UTC** (queue 13, the BiG360 scanner, up to 9 GB). This round's programmes all start after 01-01 02:00.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **LATER20 + LOOPH**: register OSA-PANELHAR-L, AUD-HARSPLIT-L, MEC-XC16-L and AUD-LOOPH-F (registration and ledger entries only; D-LOOPH-REPLAY first, under `--mb 600`, minutes) | **01-01 02:00 .. 01-03 23:59** | git only (+ one light replay) | **All four before 2027-01-04 00:00 UTC.** Disclose that no 2027 bar, snapshot or futures row was read. AUD-LOOPH-F's thresholds come from D-LOOPH-REPLAY before registration |
| 2 | **USHOL**: D-USHOL-P; register three ids (plus an -L read if HO power < 0.3); run | 01-01 02:00 onward | light, `--mb 600`; under 1 h | bn1h BTC and basket; BTC-USD daily |
| 3 | **CLUSX**: D-CLUSX-P, D-CLUS-VENUE; register three ids; run | 01-01 after 02:00 | light, `--mb 1200`; about 1.5 h | by1h streamed per symbol; monthly clustering one month at a time |
| 4 | **TSTOP**: D-TSTOP-P; register two ids; run | when a slot frees | light, `--mb 1000`; about 1 h | per-symbol walks as STOPBN / CAPTRUE |
| 5 | **ALTD2**: D-ALTD2-P; register; run | when a slot frees | light, `--mb 1000`; about 1 h | 1m files read per symbol per year, only the FOMC and matched windows |
| 6 | **DCHK20** (D-TSTOP-CENSUS, D-OPTFIT-SRC, D-HARSPLIT-CENSUS) and D-CLUSBLOCK | any free slot | light, `--mb 600`; under 1 h | JSON, journal and file scans only |
| 7 | **ETHOPT**: D-ETHOPT-P; register three ids; run | when a slot frees | light, `--mb 1200`; about 2 h | ETH option history one month at a time, read only |
| 8 | **EDGE20**: D-EDGE20-P; register; run | last | light, `--mb 800`; under 1 h | after CLUSX (needs its frozen clusters) |

IDEATION-19's queued D-KNOWNTS-RERUN (DCHK19 part 2) keeps its place in queue 0; it is not part of this round. If 2027-01-04 00:00 passes before LATER20 / LOOPH are registered, move each read window to start at the first Monday after registration and disclose it.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **ETH option history, monthly pulls** (Deribit keeps about 25 months; options_eth starts at the retention edge 2024-11-21, so its oldest month is already gone at the source; irreplaceable like the BTC history) | about 10 MB a month | ETHOPT's -L reads; every later ETH option question | **high** |
| 2 | **BTC option history 2026-11-14 ..** (the history ends 2026-11-13 23:00) | about 5 MB a month | MEC-IEV-NFP-L / MEC-IEV-CPI-ALL-L on trade-built fits; D-OPTFIT-SRC's comparison | medium |
| 3 | **Binance 1m klines after 2026-12-19** (append, never overwrite) | about 30 MB a month for the basket | an ALTD2 -L read on 2027 meetings | medium |
| 4 | **cotx daily refresh through 2027** (carried) | KB-MB a month | MEC-XC16-L, the XCOUP -L reads, the 2027 NYSE holiday calendar beyond QQQ's 2026-12-22 | medium |
| 5 | **Bybit 1m history before 2026-11** | large | a Bybit-native alt D2 test (ALTD2 reads Binance) | low |
| 6 | **CFTC TFF positions in CME BTC futures** (carried) | KB | crypto COT positioning | low-medium |
| 7 | **Disk** (carried, queue 000) and **off-disk option-history copy** (carried; D-OPTHIST-MANIFEST's sha256 list exists) | - | every 2027 read; irreplaceable data | **high** |

## 10. Below the cut (kept for later rounds)

- A holiday line in R-VOL-1 and the weekend MM calm rule on holidays: only after USHOL.
- A cluster or alt-beta clause in at-risk: only after CLUSX, D-CLUS-VENUE and a Rust change the user approves.
- A trend time-stop default from the winners' q90: only after TSTOP and OVL-TSTOP72-WS16.
- BTC / ETH-only FOMC 120-min window: only after ALTD2.
- An ETH-specific D2: only if ETHOPT contradicts.
- A loop-health flag in the desk loop: after D-LOOPH-REPLAY (the desk may deploy it before AUD-LOOPH-F reads; the audit then reads the deployed flag).
- TradFi perps on US holidays: needs TradFi hourly history in the research files.

## 11. Caveats

- **Survival here licenses sigma factors, clauses, time-stop defaults, D2 scope, labels and a monitor, not edges.**
- **CLUSX's by1h test, TSTOP's by4h test and ETHOPT are one regime** (2024H2-26 / 2024-11 .. 2026); they add units or an asset, not an era.
- **USHOL's holidays are few** (16-21 per era; HO 3) and include Thanksgiving, Christmas and New Year, when crypto may be quiet for reasons other than the NYSE; the arms separate Monday holidays from the year-end ones.
- **ALTD2 reads Binance**; the desk trades Bybit. The venue offset is small at 1h (DESKNUM2's 1m resolution offset was about 0.01 in hold probability), but it is a proxy.
- **ETHOPT builds implied variance from trade prints** on a thinner market than BTC's; D-ETHOPT-P can stop the programme if fits are poor.
- **The overlays and the post hoc reads are priced as what they are** (0.03).
- **MEC-TSTOP-TRUTH conditions on winners**, so it measures how long profitable trends take, not whether a time stop pays; OVL-TSTOP72-WS16 is the money question.

## 12. Raw idea index (66)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | crypto RV on NYSE-holiday weekdays | KEEP | MEC-USHOL-CRY |
| R02 | clusters among unlabelled Bybit-only coins | KEEP | MEC-CLUS-UNMAP |
| R03 | spec A winners' hold times vs 72 h | KEEP | MEC-TSTOP-TRUTH |
| R04 | FOMC +90 .. +120 on alts (Binance 1m) | KEEP | MEC-D2FOMC-ALT1M |
| R05 | holiday factor in the printed daily sigma | KEEP | OSA-USHOL-SIGMA |
| R06 | alt-index beta clause beside btc_beta | KEEP | OSA-ALTBETA-CLAUSE |
| R07 | holidays on BTC-USD daily 2015-20 | KEEP | MEC-USHOL-BTCD |
| R08 | CME BTC in the futures clusters | KEEP | MEC-FUTCLUS-BTC |
| R09 | loop-health detector, forward audit | KEEP | AUD-LOOPH-F |
| R10 | hold times on Bybit-only coins | KEEP | MEC-TSTOP-TRUTH-BY |
| R11 | ETH options on CPI days | KEEP | MEC-IEV-ETH-CPI |
| R12 | ETH options on FOMC days | KEEP | MEC-IEV-ETH-FOMC |
| R13 | ETH options on NFP days | KEEP | MEC-IEV-ETH-NFP |
| R14 | pooled-coefficient HAR for young coins (2027) | KEEP | OSA-PANELHAR-L |
| R15 | cluster clause on spec A's book | KEEP | OVL-CLUSCAP-WS16 |
| R16 | 72 h time stop on spec A | KEEP | OVL-TSTOP72-WS16 |
| R17 | SIGHAR's split print rule in 2027 | KEEP | AUD-HARSPLIT-L |
| R18 | 16:00 ET dollar / gold coupling in 2027 | KEEP | MEC-XC16-L |
| R19-R30 | USHOL premise; CLUSX premise; venue agreement of clusters; cluster-clause footprint; TSTOP premise; plan time-stop census; ALTD2 premise; ETHOPT premise; post-11-13 option fits and 2026-12-04; HAR split branch census; loop detector replay; EDGE20 premise | D | D-USHOL-P, D-CLUSX-P, D-CLUS-VENUE, D-CLUSBLOCK, D-TSTOP-P, D-TSTOP-CENSUS, D-ALTD2-P, D-ETHOPT-P, D-OPTFIT-SRC, D-HARSPLIT-CENSUS, D-LOOPH-REPLAY, D-EDGE20-P |
| R31 | day after a holiday, Good Friday alone | VAR | MEC-USHOL-CRY |
| R32 | alt basket and ETH on holidays | VAR | MEC-USHOL-CRY |
| R33 | holiday factors 0.7 / 0.9, the weekend multiplier | VAR | OSA-USHOL-SIGMA |
| R34 | Ward, 1.5x budget, weekly re-clustering | VAR | MEC-CLUS-UNMAP |
| R35 | cap-weighted alt index, union clause | VAR | OSA-ALTBETA-CLAUSE |
| R36 | time to 80 % of MFE, losers, 120 h | VAR | MEC-TSTOP-TRUTH |
| R37 | ETH alone, press-conference half hour on alts | VAR | MEC-D2FOMC-ALT1M |
| R38 | ETH / BTC implied-bump ratio | VAR | ETHOPT |
| R39 | strike-filtered and D+2 ETH fits | VAR | ETHOPT |
| R40 | GARCH(1,1)-t challenger | VAR | OSA-PANELHAR-L |
| R41 | weekend implied variance, weekend straddle | DUP | H-W7, H-OPT1 |
| R42 | funding guard on shorts (crowd-vs-rule lead) | DUP | H-DESK-FG1, H-TRT-FGUARD |
| R43 | 30-day time stop for the spec A family | DUP | H-WS16-4 |
| R44 | stop truth on young listings | DUP | MEC-STOPTRUTH-BYNEW arms, -L |
| R45 | COT crowding and semivariance | DUP | H-COTR-1 |
| R46 | walk-forward macro PCA | DUP | H-COTX-9 |
| R47 | 2027 NFP / CPI option reads | DUP | MEC-IEV-NFP-L, MEC-IEV-CPI-ALL-L |
| R48 | bn1h clusters on 2027 | DUP | OSA-CLUS-SECT-L |
| R49 | truth-level stop for spec A | DUP | OVL-STOP44-WS16 (running) |
| R50 | NFP minus CPI lev on BTC since 2024H2 | LOW | both recorded (OPTREL) |
| R51 | absorption ratio as a state for the 3-slot cap | LOW | no rule would use it yet |
| R52 | cluster membership persistence | LOW | D-CLUS-P reported it |
| R53 | MM on US holidays | COST | two holidays in 3 s data; WKMM nulls |
| R54 | ETH short straddle on non-event days | COST | fees + failed half-spread model |
| R55 | per-coin holiday response | POW | 16-21 holidays per era |
| R56 | TradFi perps on US holidays | POW | no TradFi files in by1h |
| R57 | per-coin time-stop truth | POW | 1-10 winners per coin |
| R58 | ETH NFP in HO alone | POW | 6 days |
| R59 | Bybit-native alt D2 | DATA | gap 5 |
| R60 | crypto COT positioning | DATA | gap 6 |
| R61 | Asian holidays (CNY, Golden Week) on crypto | DATA | no exchange calendar on disk |
| R62 | ETH event straddle around CPI / FOMC | EXH | option monetisation around CPI / FOMC |
| R63 | FOMC +120 .. +180 on alts | SEEN | the bn1h panel's 16:00 ET bar (D2SCOPE); dropped |
| R64 | CPI / NFP release half hour on alts | SEEN | RELGAP's release hour on 36 coins; dropped |
| R65 | pooled HAR on by1h-new coins | SEEN | SIGHAR's comparator; re-routed to R14 |
| R66 | 16:00 ET dollar / gold coupling in sample | SEEN | XCOUP arm; re-routed to R18 |
