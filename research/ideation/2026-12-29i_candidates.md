# IDEATION-9 2026-12-29i: liquidations, the option recorders, the sentiment and news cards, cross-venue TradFi quotes and the infrastructure itself (charter v3)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). Section 7 lists 31 exact checks (D-ids) that need no prior. One of them is already a confirmed display bug (D-LQ3-1). Four bear on forward reads registered today and should run first.

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - research/reports/meta3_2026-12-29.md (charter v3: kind caps, PS-1, TW-1, IP-1, RB-1, SC-1, AC-1) and meta2_2026-12-27.md (exhausted list);
  - the eight earlier ideation files research/ideation/2026-12-29{,b,c,d,e,f,g,h}_candidates.md and their CSVs (no candidate repeated; the closest earlier ids are named in each spec);
  - research/PIPELINE.md at origin/main 4b98239 ('Done recently' for 2026-12-29, the queue, the forward reads);
  - registry statements and recorded verdicts of the related ids (H-LQ2-*, H-REP-LQ4F(-X), H-WS05-10/11, H-MIN-2, H-INTX-5, H-GEO17, H-OF3/7, H-CASCADE-V1/V2, H-GX-*, H-XT-*, H-XG-*, H-WS10-13, H-NEWS*, H-SENT-*, H-OPTMS-5, H-TCAL-1/2, H-AUD-D3, H-REP-D3*), read from origin's results file.
- **Live code read (comparators):**
  - liquidation maps and cards: src/ai_trader/desk/geometry.py:14-17, :39-41, :195-236 (liq_map), :348; desk/snapshot.py:99-102, :279-282; desk/tape.py:83-110 (liq_summary, cluster_60m); desk/challenge.py:78 (LIQ_RATIO), :173-176 (F_liq), :301-312 (liq_features), :359-393 (lq_card), :683-735 (liquidation reader), :738-757 (lq_map: newest data/research/lq2/site*/index.json), :966-974; desk/contract.py:360-367;
  - the D3 jump gate: src/ai_trader/live/gates.py:9-36 (model, coverage, proxy rule), :79-83, :90, :103, :253-282, :416-468; features/flow_anomaly.py:231-272 (R-FLOW-2 clusters);
  - the collector: crates/at-flow/src/collector.rs:5-9, :73-99 (allLiquidation parse; S = Buy -> 'long'), :120-124 (silence doubling), :208-210, :220; config/schema.yaml:133-144; config/settings.yaml:83-85, :149-156, :208-210, :232, :237;
  - sentiment and news: desk/sentiment.py:46, :236-263 (trend), :266-299 (build_sentiment); desk/news.py:97-131 (RSS collector), :298-335 (option_expiries), :382 (stale flag); desk/text.py:13-60 (tone lexicon), :92-124 (TickerIndex); desk/challenge.py:81, :181-185, :397-417 (N_net);
  - options: src/ai_trader/research/svix/forward.py:3-9, :63-77, :91-135; research/geom/maxpain_log.py:1-15; scripts/ops/desk_start.sh:96-98 (deribit_rec), :109-110 (optms_f6), :126-130 (gx_rec);
  - infrastructure: src/ai_trader/ops/liveness.py:53-54, :88-104, :423; research/ledger/loops.yaml:17-18; scripts/ops/governor.py:32-33, :106-117, :146-180; src/ai_trader/storage/lake.py:54-59; crates/atx/src/updater.rs:7-13.
- **One light pilot** under the governor (`--mb 900 --slots light --threads 1 --name ideation9`, rc 0). It returned counts, ranges and hashes only. No outcome statistic of any candidate was computed.
  - **liquidations** (lake): 14,360 part files; 636,853 prints; 239 symbols; 2026-11-08 00:46 .. 12-29 15:20 UTC; sides {long, short}; prints per day 63 .. 92,970 (median 6,340); 140 symbols with at least 200 prints; 0 prints with known_ts < event_ts; 3,052 with known_ts - event_ts > 60 s. **335 of 1,240 UTC hours have no print on any of the 239 symbols** (the collector was down, mostly lid sleep). 216 non-pool symbols have prints after 11-27.
  - **desk archive**: 780 snapshot directories, 2026-11-15/1640 .. 12-29/1509. sentiment.json, geometry.json, tape.json, news.json in all 780; challenge.md in 689; feeds.json in 82 (liveness digests start 12-27).
  - **sentiment**: 60 tickers in every file; 646 'rising' labels in total; Reddit status 'pending keys' in **780 of 780**.
  - **geometry** (60 sampled files): 27-30 tokens, liq_map status ok on all of them.
  - **challenge cards**: 103 files; **all 1,087 printed LQ3 `map_as_of` values are 2026-12-09**. data/research/lq2/site_lq3/index.json as_of = 2026-12-09 15:00 UTC; no desk_start.sh loop refreshes it.
  - **governor log**: 10,121 starts, 10,047 ends. Peak MB by launcher: python n 9,397 (median 228, max 4,003; 1,695 below 100 MB); uv n 541 (median 613, max 3,000; 3 below 100 MB); other n 109.
  - **RSS store**: 3,542 items in 44 day files; 28 of 3,509 distinct normalised titles seen more than once. Alias check: items tagged OP / XLM / ATOM / JUP / POL / TRX = 0; AVAX 2 (both from the word 'avalanche' with no ticker).
  - **recorders**: GX quotes on about 15 option days (12-05..12-18 and 12-29); deribit_rec holds 5 days (12-25..12-29); xt cTrader polls in one partition dated 2026-11-28; xt Bybit trades 11-28..12-10 (13 days); xvenue journal 44 days (11-15..12-29); flow_1m 102 files.
  - **liveness parse** of desk_start.sh: 38 scheduled, 9 service, 6 restart, 4 bounded. gx_rec parses as **service**, wkmmq_rec as **restart**, stoptail_tape as **bounded with a daily slot**. **15 loops have no loops.yaml entry**: allperp, annfeed, dashboard, fwdrep_x, gx_rec, optms_f6, repl2b_pegf, repl_as1f, stoptail_tape, v1c_k1, watchdog, wkmmq_rec, xg_rec, xt_bybit, xt_ctrader.
  - **disk**: 32.7 GB free (decimal). Lake 20 GB (budget 50 GB); data/archive 23 GB.
  - Events calendar (data/research/news/events/events.parquet): NFP and CPI to 2027-12, FOMC to 2027-11. The D2 gate's calendar check is fine for 2027.
  - sha256[:16] of the pinned comparators: geometry.py 596c408084ddd169, tape.py 78c0c33eea5e2372, challenge.py eebe5c50f38588be, sentiment.py 0aa59e5b5f00261d, news.py 54ef15be8797df04, text.py afcfd5a229d63449, gates.py 7b1fa65be5a4daa5, flow_anomaly.py dd4d36ada03c5359, liveness.py 26687dd07e753267, governor.py 3602d783d6306350, lake.py 3b9c877ec3b888b7, loops.yaml 4a510a83c85cf101, desk_start.sh a8fa9e115268719a, collector.rs 4ebc288f87a2cb73, settings.yaml 6fe4a6c009a33310.
- **Seen before writing (disclosed):** the verdicts listed above; GATEAUD's reading that the gate's intensity reads 1.5-2x high; STOPTAPE's December mid p99 of 52 bp; COSTAUD's peg tier costs 1.75 / 3.32 / 4.17 bp; the pilot counts. No liquidation, sentiment, option or TradFi outcome was computed.
- Files: this report and `research/ideation/2026-12-29i_candidates_top20.csv` (round 8's columns).

## 0. Summary

- **Raw ideas screened: 88.** 20 are specified candidates (section 6). 31 are exact checks (section 7). 5 were closed by the pilot.

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| D | exact check: a bug, a count, a replay or a mechanics count (section 7) | 30 (31 D-ids) |
| DUP | registered id, running programme, forward read, queued item or an earlier round's candidate | 9 |
| LOW | no decision would use the answer | 8 |
| POW | underpowered on the data on disk | 6 |
| EXH | on the exhausted list | 6 |
| CLOSED | checked by the pilot: no issue | 5 |
| VAR | folded into a kept candidate as an arm | 2 |
| DATA | needs a download or a new recorder (section 9) | 2 |

- **Seven programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-8). '(uncapped)' uses analyst / 3 without the v3 kind caps.

| # | programme | primary | prior | candidates | prior sum | power-weighted | programme EIV | (uncapped) |
|---|---|---|---|---|---|---|---|---|
| 1 | **LIQGATE**: the D3 gate's liquidation term and per-coin liquidation traits | REP-WS05-10-NP | 0.200 | 5 | 0.77 | 0.50 | **1.00** | 1.20 |
| 2 | **LIQMAP**: the printed liquidation maps (geometry liq_map, challenge LQ3 and oi_model_7d) against what was liquidated | AUD-LQMAP-CAL | 0.233 | 4 | 0.62 | 0.44 | **0.76** | 0.82 |
| 3 | **LIQCOST**: what a liquidation cascade costs our orders, and what the print price is | MEC-LQ-STOPSLIP | 0.100 | 3 | 0.30 | 0.23 | **0.46** | 0.93 |
| 4 | **XVTF**: TradFi perps against the external cTrader quote (replications of H-MEC-WICK and H-RV4) | REP-WICK-TF-X | 0.183 | 3 | 0.45 | 0.22 | **0.39** | 0.42 |
| 5 | **SENTAUD**: how the sentiment and news cards are computed | AUD-SENT-CLOCK | 0.200 | 2 | 0.37 | 0.25 | **0.36** | 0.36 |
| 6 | **OPTREC**: the option recorders (svix_fwd's input, GX settlement) | AUD-SVIX-INPUT | 0.150 | 2 | 0.35 | 0.20 | **0.26** | 0.27 |
| 7 | **INFRAUD**: collectors, liveness, governor, updater, disk | MEC-COL-STALL | 0.100 | 1 | 0.10 | 0.09 | **0.21** | 0.33 |

Plus 31 exact checks in section 7. They have no prior and no EIV. Several matter more than any candidate here.

- **What the screen found before any test (section 7):**
  1. **The challenge card's LQ3 liquidation map is 20 days old on every card.** All 1,087 printed `map_as_of` values in the 103 card files are 2026-12-09. challenge.py:738-757 takes the newest data/research/lq2/site*/index.json at or before as_of, and nothing refreshes it. lq_card (:359-393) drops bins traded through since then, but 20 days of new positioning are missing and no age flag is printed (D-LQ3-1, confirmed). It is display only: LQ3 is not one of the verdict points.
  2. **27 % of hours since 11-08 have no liquidation print on any of 239 symbols** (335 of 1,240). That is the collector being down, mostly lid sleep. The tape card's 24 h sums and its q99 cluster threshold (tape.py:93-105), the challenge card's F_liq point (challenge.py:173-176) and the gate's liquidation reader all read those hours as zero liquidations, not as missing. Research code handles it (flow_anomaly.py:258-261 marks downtime unknown); the desk cards do not (D-LQ-COV).
  3. **The F_liq point of the frozen challenge rule has no USD floor and no 'not covered' state.** It fires when own-side 24 h liquidations exceed 2x the other side and are above zero, so USD 50 against USD 0 counts as a squeeze (D-CH-FLIQ). It feeds H-CH3D-1's verdict rows.
  4. **Liveness cannot see the loops that feed today's forward reads.** gx_rec parses as a 'service' (only its pid is checked), so a disk stop, which logs '### <ts> free disk ... not starting', shows green. stoptail_tape is 'bounded', and slot checks run only for 'scheduled' loops (liveness.py:423), so a missed January extraction day is invisible. wkmmq_rec's weekly slot does not parse. 15 loops have no loops.yaml output check (D-LIV-1..3).
  5. **The disk floor arrives before any prune.** The lake prune runs on the lake budget (50 GB), but the lake holds 20 GB, so it never runs, while data/archive (23 GB) duplicates the Nov-Dec flow_3s still in the lake. At 32.7 GB free, deribit_rec (stops below 20 GB), gx_rec (stops below about 21 GB) and the January extraction loops all meet the floor around 01-08..01-15 (D-DISK-1).
  6. **GX cannot reach its 40 option days by 2027-02-15 at this disk path.** About 15 days are recorded. The recorder stops near 01-10, which gives about 24-31 days. All GX reads are option monetisation, which META3 audits as EXHAUSTED. Keep the disk for it, or stop it: the user's call (D-GX-1).
  7. **The Lake's DuckDB ignores the governor's caps.** lake.py:54-59 sets memory_limit 2 GB and threads 4 from settings.yaml:83-85 whatever `--mb` and `--threads` say. A job capped at 900 MB lets DuckDB plan for 2 GB, so it fails at the job cap instead of spilling (D-GOV-2).
  8. **The sentiment card is RSS-only**, though it says 'reddit + RSS'. Reddit was 'pending keys' in all 780 snapshots (D-SENT-3). Its 'rising' label compares the last 6 hours with a 7-day all-hours baseline, so it can be a clock (AUD-SENT-CLOCK).
- **Recommended first three** (section 8):
  1. **The exact-check block** D-LQ3-1, D-LQ-COV, D-CH-FLIQ, D-LIV-1..4, D-DISK-1, D-GX-1, D-GOV-2 (light, under an hour). Two need a user decision soon: the disk path and GX.
  2. **LIQGATE** (premise D-LIQGATE-P, then REP-WS05-10-NP, AUD-D3LIQ-DECAY, TRT-LQBURST, TRT-LQELAST, MEC-LQ-LAG). It audits a live gate constant and its proxy rule for 216 non-pool coins.
  3. **LIQMAP** (premise D-LIQMAP-P, then AUD-LQMAP-CAL, AUD-LQ3-DECAY, AUD-LQMAP-NET, MEC-LQ-OIDROP). It sizes the two printed maps against what was actually liquidated.
- **Expected yield, honestly.**
  - The 20 priors sum to **2.95**; weighted by judged power, **1.93**.
  - Mechanical measurements and replications ran above their priors today. Read this round as **3-6 strict supports**, all near-mechanical: MEC-LQPX (if Bybit prints the bankruptcy price, the offset is near certain), MEC-LQ-OIDROP, AUD-LQMAP-CAL (the map says itself that it overstates), MEC-COL-STALL, MEC-LQ-STOPSLIP and possibly REP-WS05-10-NP.
  - Every liquidation and sentiment claim is clean-holdout-only, with an internal split, on one Nov-Dec regime. None is an LLM-cutoff holdout.
  - The value is in decisions and in the exact checks, not in survivors. No candidate is a trade, a monetisation, a weekly XS characteristic or an 'X beyond Y's history' forecast.

## 1. Charter v3, and how this screen applies it

| v3 element | how this screen applies it |
|---|---|
| Kind caps (audit 0.30, replication 0.20, trait 0.15, mechanical 0.10, event / overlay / post hoc 0.03, 'X beyond Y's history' 0.02) | Prior = min(analyst / 3, cap). Kinds kept: desk audits (6), own structural vs alternative (1), replications (4), per-coin traits (2), mechanical measurements (7). Nothing at 0.02 or 0.03 survived the screen. AUD-LQMAP-NET compares two map formulas on outcomes, so it is priced as 'own structural vs alternative' (0.10), not as an audit |
| PS-1 premise step | Each programme's D-P step reproduces its comparator before registration:<br>- LIQGATE: gates.py constants against data/research/ws05/liq.json; WS05-10's pool rate ratio rebuilt from frozen code; flow_1m-based 5m jump flags against flow_3s-based flags on the 23 pool coins (proxy check);<br>- LIQMAP: geometry.liq_map replayed on 3 archived snapshots equals the printed bins; REP-LQ4F's d rebuilt with research/readaud/lq4f.py on its own hours;<br>- LIQCOST: STOPTAPE's p99 rebuilt on mstape events; COSTAUD peg rows (costaud/measure.py:207) reproduced on 3 symbol-days; Bybit's print price checked against the 3 s mid on 3 symbol-days;<br>- XVTF: cTrader poll cadence per symbol, symbol overlap and session hours counted; ctrader_map.json joins checked by price scale;<br>- SENTAUD: build_sentiment replayed on 3 archived snapshots equals the printed labels; RSS-to-tuple title overlap counted;<br>- OPTREC: svix_fwd's 08:00 decision replayed on its first recorded days |
| PS-1 proxy rule (b) | Three proxies are named, with what a failed check decides: flow_1m mids for flow_3s jumps (LIQGATE: below 0.9 agreement, read flow_3s from the archive per day); the 1-minute mid range for 'price traded into a bin' (LIQMAP: report as a lower bound on hits); print-based IVs for quote-mid IVs (AUD-SVIX-INPUT is itself that check) |
| PS-1 mechanics (c) | Collector downtime is masked everywhere (hours with no flow candle are unknown, not zero), as flow_anomaly.py:258-261 does. Windows after a cluster are counted in covered minutes |
| PS-1 metric sanity (d) | Ratios use ln(1 + USD / 1000) (REP-LQ4F's unit), never raw ratios with near-zero denominators. Kappa and shares report their n |
| TW-1 | Nothing is tuned. Thresholds (cluster q99, k = 2 sigma wicks, 2 bp, 0.25 / 0.5 ratios) are fixed here |
| IP-1 | Later reads where holdout power is below 0.5: REP-WS05-10-NP-L and TRT-LQBURST-L on January-February liquidations; AUD-LQ3-DECAY-L after an LQ3 refresh; REP-WICK-TF-X-L if the cTrader recorder restarts |
| RB-1 | Each run refuses to start until its D-P output exists with every check passed |
| SC-1 | None is a trading claim: `tier3a_eligible: false`, `tier3a: false` |
| AC-1 | This file was committed on a fetched base with one captured BASE, a push without force and compare-and-swap on local main |
| Exhausted list | Liquidation direction claims (near-martingale), liquidations or news as vol conditioners (incremental conditioner), option monetisation (GX, E3) and sentiment as a return predictor were screened out (EXH) |
| Principle 1 (LLM never backtested) | SENTAUD audits deterministic card computations. No candidate scores an LLM decision |

## 2. Data inventory (what these candidates read; nothing new is downloaded)

| dataset | location | verified today | consequence |
|---|---|---|---|
| Liquidation prints | lake `liquidations` (70 MB, 14,360 parts) | 636,853 prints, 239 symbols, 11-08..12-29; 27 % of hours with no print anywhere | LIQGATE, LIQMAP, LIQCOST. A coverage mask is mandatory. Bybit has no historical REST source, so lost hours are lost (schema.yaml:134) |
| Desk snapshot archive | research/desk/<date>/<HHMM>/ (488 MB) | 780 snapshots 11-15..12-29: geometry.json (printed liq_map), tape.json (liquidation card), sentiment.json, news.json; feeds.json from 12-27 | LIQMAP, SENTAUD, D-checks. Printed values are first-seen, so no replay drift |
| Challenge cards | data/desk/challenge/*.json | 103 files; LQ3 map_as_of 12-09 on all rows | D-LQ3-1, AUD-LQ3-DECAY |
| flow_1m / flow_3s | lake flow_1m (1.2 GB, 102 files); flow_3s lake (18 GB) and data/archive/flow_3s (Nov-Dec, sha-verified) | per-minute mid, book coverage | jumps and hits (flow_1m first); 3 s mid only for MEC-LQPX and the PS-1(b) fallback |
| ms-tape stop events | data/research/mstape/events (76 MB) | mid 210,266 / illiquid 489,139, 11-09..12-28 | MEC-LQ-STOPSLIP |
| COSTAUD peg rows | data/research/costaud/meas/full | per symbol, 15-min decisions | MEC-LQ-PEGCOST |
| OI 4h, bars | lake open_interest (4h for live symbols; 1h only BTC, settings.yaml:232, :245), bars 1h / 4h | 92 lake symbols | TRT-LQELAST, MEC-LQ-OIDROP |
| RSS headlines | data/research/sentiment/news (1.5 MB) | 3,542 items, 44 days | SENTAUD |
| SENT LLM tuples | data/research/sent_llm/tuples (3.1 MB) | title, polarity, knowledge_ts | AUD-TONE-LLM, D-NEWS-2, D-SENT-4 |
| XT cross-venue | data/research/xt/live (1.1 GB): bybit_trades / book 11-28..12-10, cTrader polls from 11-28 (one partition) | the recorders ended 12-14 / 12-19 | XVTF (premise counts first) |
| xvenue journal | data/journal/xvenue (2.2 GB, 44 days) | minute summaries, 7 venues, 8-11 coins | screened LOW / POW (section 5) |
| Option recorders | deribit_rec (186 MB, 5 days from 12-25); gx/raw (1.2 GB, about 15 days) | — | OPTREC; D-GX-1, D-OPT-1 |

## 3. Method

- **Generation.**
  1. For each area the brief named: which number the desk prints or a gate uses, and where it comes from (file:line).
  2. For each such number: is there a truth on disk to audit it against, or a survivor whose mechanism it rests on?
  3. Today's survivors that could move to these data: H-WS05-10 (post-cluster jump hazard), H-REP-LQ4F / -X (map location), H-MEC-WICK, H-RV4, H-GX-7, H-AS1.
  4. Every loop and recorder in desk_start.sh: what checks it, and what forward read loses data if it stops silently.
- **Screens, in order:** a live or desk decision uses the answer; novelty against the registry, the ledger, PIPELINE and rounds 1-8; the exhausted list; a measurable truth on disk; power; look-ahead; then prior and EIV.
- **Prior:** min(analyst / 3, v3 kind cap). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-8.
- **Statistics (house rules):** log ratios ln(1 + USD / 1000) for liquidation magnitudes; bp beyond the level for slips; log returns sigma-scaled for jumps (WS05's Lee-Mykland convention); day clusters (cascades cluster by day) or symbol-day clusters; Part A / Part B internal splits on post-cutoff data (one regime, disclosed); Holm within a candidate's arms; Sidak / DSR at `ledger.n_trials(family)` as the harsh reading; TOST for null claims at margins fixed here; MDE = 2.49 x SE (one-sided 5 %, 80 % power).
- **Where a number has an exact answer it is a D-check, not a hypothesis.** Staleness, parse results, coverage, units and replays are exact.

## 4. The liquidation numbers the desk shows, laid out

| number | where printed / used | built from | known issue | candidate / check |
|---|---|---|---|---|
| geometry liq_map: top-3 bins each side, est_usd | geometry.md every cycle (snapshot.py:279-282); challenge oi_model_7d (challenge.py:971-974) | 7 d of 1h OI increases, 50 / 50, 10 / 25 / 50x, mmr 0.5 %, decreases never netted (geometry.py:14-17) | magnitude never audited (REP-LQ4F tested location); grid relative to price; forming hour ignored | AUD-LQMAP-CAL, AUD-LQMAP-NET, MEC-LQ-OIDROP, D-LQM-1..3 |
| LQ3 map: nearest / largest cluster, sum within 5 % | challenge cards (challenge.py:1369-1374) | the LQ3 refit (per-symbol k_s, b_s), one site directory | **frozen at 12-09 15:00** | D-LQ3-1, AUD-LQ3-DECAY |
| 24 h liquidations by side, largest print, cluster_60m | tape.md (tape.py:83-110); contract fallback (contract.py:365) | lake prints, zero-filled minutes | downtime read as zero; the print price may be the bankruptcy price | D-LQ-COV, D-LQ-CARD, MEC-LQPX |
| F_liq point | challenge verdict (challenge.py:173-176) | own vs other 24 h USD, ratio 2 | no floor; uncovered = zero | D-CH-FLIQ |
| D3 liquidation term | gates.json, `atx live` refuses stops < 2 sigma while elevated | pooled gamma 0.00597, half-life 30.8 min, fitted on the 23-coin pool in November (gates.py:79-83) | non-pool coins get the pooled term on their own clusters (gates.py:33-36); GATEAUD: intensity reads 1.5-2x high | REP-WS05-10-NP, AUD-D3LIQ-DECAY, TRT-LQBURST |

## 5. Screening results

- **D (30 raw ideas, 31 D-ids).** Section 7.
- **DUP (9):** the F_liq outcome (H-CH3D-1 forward rows); REP-LQ4F-F on 2027 hours (rounds 5-6); spread and depth after liquidations (D-CASCADE-P2, LIQPIT); long-to-short Hawkes cross-excitation (H-INTX-5 contradicts); a recorded-liquidation level map (H-GEO17 contradicts; MEC-LQPX's decision covers its offset); the option mark-to-mid offset as a trait (TCAL-3, queue 2); aggressor IV premium (OPTMS); XAUT 08:05 two-sidedness (H-GX-5); FIX-5 on OKX funding via the xvenue journal (REPL did Binance).
- **LOW (8):** per-coin long-liquidation share (driven by the price path; TAILX found asymmetry is not a trait); H-GX-8 on XAU perps (no decision: GX is E3); block-trade IV premium; F&G point-in-time (alt.py documents known_ts; nothing printed changes); HN Algolia revisions; the xvenue Bybit leg's undercount (descriptive alerts only); a price-discovery re-test (H-WS10-13 inconclusive, no decision); twin liquidation prints collapsed by the primary key (unobservable).
- **POW (6):** per-coin liq_map hit ratio and per-coin map calibration (about 30 printed tokens; round 5 T11); option liquidation prints before perp cascades (rare prints); H-AS1 on Binance (the journal is 1-minute, AS1 is 3 s); a Bybit-Binance premium half-life trait (11 coins); the USDC/USDT basis (3.5 months).
- **EXH (6):** direction after liquidation clusters (near-martingale, 0.03; H-OF3 / OF7 inconclusive); liquidations as a vol conditioner (incremental conditioner); liquidations at funding settlements (E1 calendar); GDELT attention for vol (H-NEWS1 / 3); sentiment for returns (H-SENT-2 / 5 contradict); the Upbit premium.
- **CLOSED by the pilot (5):** coin-name aliases (OP, XLM, ATOM, JUP, POL, TRX: 0 items; AVAX 2); syndicated RSS duplicates (28 of 3,509); the governor's Popen-before-assign race (uv-launched jobs show a median peak of 613 MB, only 3 of 541 below 100 MB, so children land in the job); the D2 gate's 2027 release calendar (NFP / CPI to 2027-12, FOMC to 2027-11, warning at 21 days); the governor headroom (1.5 GB at admission, above the 1.2 GB rule).
- **VAR (2):** the put-call-parity forward (an arm of AUD-SVIX-INPUT); the TradFi mark against cTrader off-hours (an arm of REP-WICK-TF-X).
- **DATA (2):** Binance liquidations (no recorder); Deribit delivery prices for a settlement check (section 9).

## 6. Full specifications, top 20 (ranked by EIV)

| rank | id | programme | kind | prior | V | F | L | EIV | judged power |
|---|---|---|---|---|---|---|---|---|---|
| 1 | REP-WS05-10-NP | LIQGATE | replication | 0.200 | 3 | 0.75 | 2 | 0.490 | 0.70 |
| 2 | AUD-LQMAP-CAL | LIQMAP | desk audit | 0.233 | 2 | 0.85 | 2 | 0.436 | 0.80 |
| 3 | AUD-D3LIQ-DECAY | LIQGATE | desk audit | 0.167 | 2.5 | 0.8 | 2 | 0.373 | 0.60 |
| 4 | AUD-LQ3-DECAY | LIQMAP | desk audit | 0.183 | 2 | 0.8 | 1.5 | 0.323 | 0.60 |
| 5 | AUD-SENT-CLOCK | SENTAUD | desk audit | 0.200 | 1.5 | 0.9 | 1.5 | 0.300 | 0.85 |
| 6 | MEC-LQ-STOPSLIP | LIQCOST | mechanical | 0.100 | 3 | 0.85 | 2 | 0.295 | 0.80 |
| 7 | TRT-LQBURST | LIQGATE | per-coin trait | 0.150 | 2 | 0.85 | 1.5 | 0.285 | 0.60 |
| 8 | REP-WICK-TF-X | XVTF | replication | 0.183 | 2 | 0.6 | 1.5 | 0.250 | 0.50 |
| 9 | AUD-SVIX-INPUT | OPTREC | desk audit (forward) | 0.150 | 2 | 0.6 | 2 | 0.220 | 0.50 |
| 10 | MEC-COL-STALL | INFRAUD | mechanical | 0.100 | 2 | 0.9 | 1.5 | 0.210 | 0.90 |
| 11 | MEC-LQ-PEGCOST | LIQCOST | mechanical | 0.100 | 2.5 | 0.7 | 1.5 | 0.205 | 0.60 |
| 12 | TRT-LQELAST | LIQGATE | per-coin trait | 0.150 | 1.5 | 0.8 | 1 | 0.200 | 0.55 |
| 13 | AUD-LQMAP-NET | LIQMAP | own structural vs alternative | 0.100 | 2 | 0.8 | 1.5 | 0.190 | 0.60 |
| 14 | REP-RV4-TF-X | XVTF | replication | 0.167 | 1.5 | 0.6 | 1 | 0.170 | 0.50 |
| 15 | MEC-LQ-LAG | LIQGATE | mechanical | 0.100 | 1.5 | 0.9 | 1 | 0.155 | 0.85 |
| 16 | MEC-LQ-OIDROP | LIQMAP | mechanical | 0.100 | 1.5 | 0.8 | 1 | 0.140 | 0.80 |
| 17 | MEC-LQPX | LIQCOST | mechanical | 0.100 | 1 | 0.9 | 1.5 | 0.120 | 0.90 |
| 18 | AUD-TONE-LLM | SENTAUD | desk audit | 0.167 | 1 | 0.6 | 1 | 0.120 | 0.50 |
| 19 | MEC-XT-LEAD | XVTF | mechanical | 0.100 | 1.5 | 0.6 | 1 | 0.110 | 0.50 |
| 20 | REP-GX7-F | OPTREC | replication (forward) | 0.200 | 0.5 | 0.6 | 0.5 | 0.070 | 0.60 |

Families are registry `family` labels mapped to research/ledger/trials.yaml by its regexes: DESKAUD, TRAIT, LIQ, SENT, jumps -> FORECAST; SVIX, gx_settle -> OPTIONS; xt_gap, xt_leadlag -> RV.

---

### 1. REP-WS05-10-NP (LIQGATE primary): does a non-pool coin's own liquidation cluster raise its own jump hazard?

- **Claim.** H-WS05-10 (supports, clean holdout) replicates on the coins outside WS05's 23-coin pool: after a coin's own R-FLOW-2 cluster minute, its 5m jump rate in (0, 60] min exceeds a matched baseline.
- **H0 / H1.** RR <= 1 / RR > 1, in each part, with the symbol-day cluster bootstrap one-sided 95 % lower bound above 1. Pre-stated smaller effect than the pool's (small coins jump more on their own news, as H-REP-D3PX-BN-LIQ pre-stated).
- **Comparator.** gates.py:33-36: a non-pool coin with a cluster minute in the last 7 h is written as a proxy, BTC's self-excitation and release terms plus its own liquidation term, with the pooled gamma 0.005973 (:79) and half-life 30.8 min (:80). Cluster minutes: liquidation_flags (:448-468) and flow_anomaly.liquidation_clusters (:247-272).
- **Data.** Lake liquidations, the 216 non-pool symbols with prints after 11-27 (pilot), restricted to symbols with at least 3 cluster episodes and a valid minute grid; flow_1m for the 5m mid returns. Post-fit window 2026-11-27..12-29 (WS05 was fitted on 11-08..11-26).
- **Statistic.** As H-WS05-10: Lee-Mykland 5m jumps (|r / f| / sigma_bv > 4.30); events = declustered cluster minutes; baseline = the same symbol's covered bins matched on hour-of-day factor and spot-vol tercile; RR = observed / matched-expected jumps in (0, 60] min.
- **Test.** Symbol-day cluster bootstrap (2,000 draws); analytic companion: a Poisson GLM with symbol fixed effects and symbol-day clustered SEs. Secondary arm: the implied liquidation gamma on non-pool coins against the pooled 0.00597 (ratio and CI).
- **Segments.** Clean only; Part A 11-27..12-12, Part B 12-13..12-29.
- **Family.** jumps (FORECAST), as H-WS05-10.
- **Prior.** Analyst 0.75 (the mechanism is mechanical: forced flow on thin books) -> capped **0.20**.
- **MDE.** Roughly 1,500-3,000 non-pool cluster episodes over 33 days. With a base 5m jump rate of a few % per hour, SE(ln RR) about 0.10-0.15, so MDE RR about 1.3-1.45 per part. The premise replaces this with the pilot SE.
- **Proxy (PS-1 b).** flow_1m mid jumps against flow_3s jumps on the 23 pool coins: below 0.9 agreement, read flow_3s from the archive per day (RAM stays under 1.2 GB).
- **Decision changed.** The gate's proxy rule for 216 non-pool coins: keep the own-liquidation term at the pooled gamma (supports), drop it (null: the BTC proxy alone), or scale it per tier (if the implied gamma differs; see TRT-LQBURST).
- **Null teaches.** Small coins' cascades do not raise their own jump hazard beyond what BTC's state already implies; the proxy can be BTC alone.
- **IP-1.** Register REP-WS05-10-NP-L on 2027-01-01..02-28 liquidations with the same frozen code.

### 2. AUD-LQMAP-CAL (LIQMAP primary): how much does the printed liquidation map overstate?

- **Claim.** When price trades into a printed geometry liq_map top-3 bin, the same-side liquidation USD recorded in that move is below 25 % of the bin's printed est_usd for the median event.
- **H0 / H1.** median ln((1 + realised / 1000) / (1 + est / 1000)) >= ln 0.25 / < ln 0.25, in both parts (one-sided 95 % upper bound of the median below ln 0.25).
- **Comparator.** geometry.py:195-236 (liq_map: each 1h OI increase over 7 d at the typical price, 50 / 50 sides, 10 / 25 / 50x equal weights, mmr 0.5 %, 0.25 % bins relative to the price, top 3 per side, est_usd); printed in geometry.md (snapshot.py:279-282) and as the challenge card's oi_model_7d (challenge.py:971-974). The module says itself that it overstates (:16).
- **Data.** The 780 archived geometry.json (11-15..12-29; 27-30 tokens with liq_map ok), first-seen. Lake liquidations. flow_1m mids for the path.
- **Event.** A printed bin (long below or short above) whose price range the 1-minute mid first enters within 60 min after the snapshot. One event per (token, bin centre rounded to the bin, UTC day). Realised = same-side liquidation USD on that token from the first touch to +15 min, in covered minutes only. Matching is by time, not by print price (see MEC-LQPX).
- **Test.** Day-cluster bootstrap of the median log ratio; analytic companion: the median's order-statistic CI with a design effect from the bootstrap. Reported beside it: by side, by distance (< 2 % / 2-5 % / > 5 %), by tier.
- **Segments.** Clean only; Part A 11-15..12-06, Part B 12-07..12-29.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.70 (gross 7-day OI, no netting, equal leverage weights) -> **0.233**.
- **MDE.** Assume a log-ratio sd of about 2 and 200-400 events per part over 20-22 day clusters (design effect about 3). SE about 0.2, so MDE about 0.5 log units. A 4x overstatement is 1.4 log units.
- **Decision changed.** Relabel est_usd as an upper bound with the measured deflator, or print a rank instead of USD, on geometry.md and on the challenge card.
- **Null teaches.** Where the map is hit, its gross estimate is about right. Recent, highly levered positions dominate what is liquidated, and the missing netting matters little near the price.

### 3. AUD-D3LIQ-DECAY (LIQGATE): is the gate's liquidation term calibrated after November?

- **Claim.** In bins where the liquidation term carries most of the gate's excess, the realised jump count is below what the gate projects: C_liq = sum y / sum lambda < 1 over (0, 60] min after the last cluster minute.
- **H0 / H1.** C_liq >= 1 / C_liq < 1, with a one-sided 95 % upper bound below 1 in both parts.
- **Comparator.** gates.py:79-83 (LIQ_GAMMA, LIQ_HALF_LIFE_MIN, LIQ_RATIO_LAG1 3.05, THRESHOLD 1.543), :103 (KAPPA_LIQ), :253-258 (ratio_now: liq = gamma L / base), :261-282 (project). H-AUD-D3 supported the gate's elevated bins overall and found the intensity reads 1.5-2x high. This candidate asks which component carries the over-read.
- **Data.** The 23 pool coins; flow_3s / flow_1m minute grid; lake liquidations; post-fit 11-27..12-29.
- **Statistic.** The gate's lambda replayed bin by bin with the frozen gates.py functions (the premise checks the replay against GATEAUD's elevated-bin numbers). Bins where liq / (ratio - 1) >= 0.5. C_liq by lag bucket (0, 15], (15, 60], (60, 180] min.
- **Test.** Day-cluster bootstrap; analytic companion: Poisson exact CI with a day-cluster design effect. Holm over the three buckets; the verdict uses (0, 60].
- **Segments.** Clean only; Part A 11-27..12-12, Part B 12-13..12-29.
- **Family.** DESKAUD (FORECAST), as H-AUD-D3.
- **Prior.** Analyst 0.50 -> **0.167**.
- **MDE.** About 23 coins x 33 days; liquidation-dominated bins perhaps 2-4 % of covered bins. SE(ln C) about 0.15, MDE about 0.37 (C about 0.69). Power about 0.6 at C = 0.6.
- **Decision changed.** If supported: rescale gamma in a new gate version (fewer refused tight stops after cascades) or keep it as a deliberate upper reading. If null: the over-read sits in the self-excitation or baseline terms.
- **Null teaches.** The liquidation mark is calibrated; GATEAUD's over-read comes from the jump self-excitation.

### 4. AUD-LQ3-DECAY (LIQMAP): how fast does a liquidation map go stale?

- **Claim.** The LQ3 map's location value decays with age: REP-LQ4F's event-minus-placebo d in hours 7-20 days after the map's as_of is below half its value in hours under 3 days.
- **H0 / H1.** mean d(age >= 7 d) >= 0.5 mean d(age < 3 d) / below it; day-cluster bootstrap one-sided p < 0.05.
- **Comparator.** challenge.py:359-393 (lq_card), :738-757 (lq_map); data/research/lq2/site_lq3 (as_of 2026-12-09 15:00), printed on every card (D-LQ3-1). REP-LQ4F's frozen code (research/readaud/lq4f.py) for d.
- **Data.** The one LQ3 map; lake liquidations and bars, 12-09..12-29 (age 0-20 days); the 11-29 'site' map as a second map (age 0-10 days before 12-09) if its symbols overlap.
- **Statistic.** d = Y_event - Y_placebo with Y = ln(1 + same-side liquidation USD / 1000), as H-REP-LQ4F, by age bucket.
- **Test.** Day-cluster bootstrap of the ratio; analytic companion: the difference in means with day-clustered SEs.
- **Segments.** Clean only. The two maps are the internal split (11-29 map, 12-09 map).
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.55 (positions open and close; 20 days is long against 7 d windows) -> **0.183**.
- **MDE.** Only about 3 days under age 3 d per map. SE of d per bucket about 0.15-0.2 ln units; MDE on the difference about 0.5 against REP-LQ4F's +0.79. Power about 0.6.
- **Decision changed.** The LQ3 refresh cadence (a loop), or an age cut that hides the line after N days. D-LQ3-1 fixes the display anyway; this sets N.
- **Null teaches.** The map's locations stay informative for weeks (positions are sticky). Staleness then matters less than its missing new positions.
- **IP-1.** AUD-LQ3-DECAY-L after the first refreshed map, with the same code.

### 5. AUD-SENT-CLOCK (SENTAUD primary): is the sentiment card's 'rising' label a clock?

- **Claim.** The 'rising' label carries no information about the next 6 hours' attention beyond the hour of day. Its forward hit rate is within 0.10 of the hit rate of flat-labelled tickers at the same clock hours.
- **H0 / H1.** |share_rising - share_flat_hour_matched| >= 0.10 / < 0.10 (TOST at margin 0.10), in both parts. A hit = next-6h mentions above the same six clock hours averaged over the previous 7 days.
- **Comparator.** sentiment.py:46 (RECENT_H 6, BASE_H 168, MIN_BASE_H 24), :236-263 (z = (mean x_recent - mean x_base) / sd(x_base), x = ln(1 + mentions per hour); rising if z >= 1), :266-299 (printed 'rising' / 'falling'); the RSS collector, news.py:97-131 (7 crypto feeds, every 15 min). Reddit is absent in all 780 snapshots (D-SENT-3).
- **Data.** 780 archived sentiment.json (11-15..12-29; 60 tickers; 646 rising labels); the RSS store (3,542 items) for the forward counts (seen_ts only, point in time).
- **Statistic.** One event per ticker per 6 h window labelled rising; hour-matched flat controls (same as_of hour, other tickers or the same ticker on other days).
- **Test.** TOST on the difference in shares, day-cluster bootstrap; analytic companion: a two-proportion z with a day-cluster design effect. Reported beside it: the exact replay of D-SENT-1.
- **Segments.** Clean only; Part A 11-15..12-06, Part B 12-07..12-29.
- **Family.** SENT (FORECAST).
- **Prior.** Analyst 0.60 -> **0.20**.
- **MDE.** About 300-400 deduplicated rising events; SE of the difference about 0.04-0.05 with clustering. Power about 0.85 for the 0.10 margin if the true difference is near 0.
- **Decision changed.** Replace the baseline with an hour-of-week one, or drop the label from sentiment.md. Sentiment has no decision weight (H-SENT1 proposed), so this is reading hygiene for the desk.
- **Null teaches.** The label does see attention bursts beyond the clock; keep it, and say so on the card.

### 6. MEC-LQ-STOPSLIP (LIQCOST primary): what does a stop cost inside a liquidation cascade?

- **Claim.** The p99 of mid-tier stop slip inside own-coin cluster windows (from a cluster minute to +5 min) is at least 1.5x the p99 outside them.
- **H0 / H1.** ratio <= 1 / > 1 with the one-sided 95 % lower bound above 1, and point ratio >= 1.5, in both parts.
- **Comparator.** crates/at-risk/src/live.rs:10, :608-609 (max_loss with stop_slip_bps per tier); config/risk.yaml:82 (mid 25 bp); STOPTAPE's slip definition (research/stoptape; AUD-STOPB-MID's S).
- **Data.** data/research/mstape/events: mid 210,266 and illiquid 489,139 events, 11-09..12-28; lake liquidations for own-coin cluster minutes (coverage-masked).
- **Statistic.** S per event as AUD-STOPB-MID (USD 100 walk from the first through-print, or the print 300 ms later if worse). p99 inside / outside, per tier.
- **Test.** 36-day block bootstrap of the ratio; analytic companion: order-statistic CIs with a day design effect. Holm over tiers; the verdict uses mid.
- **Segments.** Clean only; Part A November / Part B December.
- **Family.** DESKAUD (FORECAST), as STOPTAPE.
- **Prior.** Analyst 0.70 (cascades are where latency hurts) -> capped **0.10**.
- **MDE.** If 5-10 % of events fall in cluster windows (10-20k mid events), the in-window p99 has an SE of a few bp. MDE on the ratio about 1.2-1.3.
- **Decision changed.** A per-state stop budget (a higher stop_slip_bps while the gate's liquidation term is elevated), or a confirmation that the elevated gate's 2-sigma minimum already covers it. Both are risk-engine parameters: the user's call.
- **Null teaches.** STOPTAPE's December tail is latency on ordinary days, not cascades; one budget per tier is right.

### 7. TRT-LQBURST (LIQGATE): is liquidation clustering a coin trait? (the user's example)

- **Claim.** The share of a coin's liquidation USD that lands in R-FLOW-2 cluster minutes is a persistent coin trait beyond liquidity and vol.
- **H0 / H1.** partial Spearman rho(CS_A, CS_B | ln turnover, ln sigma_1h) <= 0 / > 0, one-sided p < 0.05, with rho_partial >= 0.2 pre-stated.
- **Comparator.** The gate's one pooled gamma for every coin (gates.py:79) and the proxy rule (:33-36); R-FLOW-2 desk guidance (contract.py:360-381).
- **Data.** Lake liquidations, 239 symbols, coverage-masked minutes; flow_1m turnover; lake / flow sigma. Coins with at least 100 prints and 3 clusters in each part (about 100-120 of the 140 with at least 200 prints).
- **Statistic.** CS per coin and part = USD in cluster minutes / total liquidation USD. Residuals from a pooled regression of logit(CS) on ln turnover and ln sigma in each part; Spearman of the residuals across parts.
- **Test.** Permutation p (10,000 coin shuffles); analytic companion: Fisher z of the partial rho. Raw Spearman reported beside it.
- **Segments.** Clean only; Part A 11-08..12-03, Part B 12-04..12-29.
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.60 -> capped **0.15**.
- **MDE.** n about 110 coins: SE about 0.096, MDE rho about 0.24.
- **Decision changed.** Licenses (with AUD-D3LIQ-DECAY) a per-tier or per-coin scaling of the gate's liquidation term; a per-coin note on R-FLOW-2.
- **Null teaches.** Clustering follows liquidity and vol; one pooled gamma is right.
- **IP-1.** TRT-LQBURST-L: Part B against January-February.

### 8. REP-WICK-TF-X (XVTF primary): are Bybit TradFi-perp wicks local to Bybit?

- **Claim.** H-MEC-WICK (supports: last-only crossings recover 80 % within 1 h) extends to TradFi perps against an external truth: in at least 70 % of Bybit last-price wicks, the BlackBull (cTrader) mid moves less than a third as far.
- **H0 / H1.** share <= 0.6 / > 0.6 (one-sided 95 % lower bound above 0.6); pre-stated smaller than the crypto effect.
- **Comparator.** config/settings.yaml:16 (stop trigger MarkPrice); fwdrep/wick.py:88-118 (H-MEC-WICK's frozen wick definition); PIPELINE queue 9 (a per-class trigger is defensible).
- **Data.** data/research/xt/live: Bybit TradFi-perp trades and book (11-28..12-10) and cTrader quote polls (from 11-28; the premise counts per-symbol cadence and overlap) for the overlapping symbols in ctrader_map.json (metals, energy, indices, the large US stocks), session hours only.
- **Event.** A Bybit last-price excursion beyond 2 sigma_1h of the trailing hour that reverts at least 50 % within 10 min. Truth: the cTrader mid's excursion in the same window, at its poll resolution.
- **Test.** Symbol-day cluster bootstrap of the share; analytic companion: a binomial CI with a design effect. Arm (VAR): the Bybit mark against the cTrader mid off-hours.
- **Segments.** Clean only; week 1 / week 2.
- **Family.** DESKAUD (FORECAST), as H-MEC-WICK.
- **Prior.** Analyst 0.55 -> **0.183**.
- **MDE.** Perhaps 60-150 wicks. SE of the share about 0.05-0.07, MDE about 0.15 above 0.6. Power about 0.5.
- **Decision changed.** Keep MarkPrice for TradFi stops (supports), or a per-class trigger (queue 9; the user's call).
- **Null teaches.** TradFi wicks are real moves in the underlying, so the mark trigger only delays the exit there.

### 9. AUD-SVIX-INPUT (OPTREC primary): does svix_fwd decide on prints what it would decide on quotes?

- **Claim.** On H-SVIX-F1 decision days, the B6 rule's fire / no-fire decision from the print-based surface agrees with the decision from the recorder's 08:00 mid IVs on at least 80 % of (coin, day, candidate strike) cells.
- **H0 / H1.** agreement <= 0.7 / > 0.7 (one-sided lower bound above 0.7), point >= 0.8.
- **Comparator.** svix/forward.py:3-9 (S(D, 07) from recorder prints known by 08:00:05, OPTW2 aggregation, fit_expiry, rule |r| >= 2 h0 / Vega), :63-77 (rec_ticks), :91-135 (decide).
- **Data.** deribit_rec prints and 1-minute top of book from 12-28; the read at the first 30 decision days (about 2027-01-27, with D-TCAL-3).
- **Test.** Exact binomial with a day-cluster design effect. Arm (VAR): the put-call-parity forward against the recorder's per-expiry forward.
- **Segments.** Clean only, forward; days 1-15 / 16-30.
- **Family.** SVIX (OPTIONS).
- **Prior.** Analyst 0.45 (prints are sparse and taker-signed; OPTMS found the mark is not the mid) -> **0.15**.
- **MDE.** About 30 days x 2 coins x a few candidate strikes (60-150 cells, clustered by day): SE about 0.05, MDE about 0.12.
- **Decision changed.** If agreement is low, re-specify svix_fwd under a new id before its 2027-06-30 read, instead of reading a print artefact. It is the one option read META2 kept open.
- **Null teaches.** Print-based IVs are a fair proxy at 08:00, and svix_fwd's read stands as registered.
- **Note.** The recorder stops writing below 20 GB free (desk_start.sh:96-98). D-DISK-1 decides whether 30 days are reachable.

### 10. MEC-COL-STALL (INFRAUD primary): how often does a symbol go silent while the collector looks healthy?

- **Claim.** In hours when the collector is up (other symbols on the same connection flow), at least 0.5 % of liquid-tier symbol-hours contain a gap of 2 minutes or more with no 3 s candle.
- **H0 / H1.** share <= 0.5 % / > 0.5 %, one-sided lower bound above 0.5 %, in both parts.
- **Comparator.** collector.rs:5-9, :120-124 (silence limit 30 s, doubled up to 16x after a session that delivered only snapshots), :208-210 (trade_deficit); settings.yaml:149-156 (grace 1.5 s, silence 30 s, 25 symbols per connection); loops.yaml:17-18 (liveness judges the collector by its log mtime, 600 s).
- **Data.** flow_1m per-minute candle counts (n3s / book coverage), 11-07..12-29; collector logs for up periods.
- **Test.** Symbol-day cluster bootstrap of the share; analytic companion: binomial with a design effect. By tier and by connection.
- **Segments.** Clean only; Part A November / Part B December.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.50 -> capped **0.10**.
- **MDE.** About 25 liquid symbols x 1,000 up hours: SE about 0.05 percentage points; MDE about 0.12 points.
- **Decision changed.** A per-symbol feed check in liveness (a lake freshness output instead of a log mtime); the gate's 20-min stale rule; the silence doubling.
- **Null teaches.** Silent stalls are rare; the log mtime is an adequate collector check.

### 11. MEC-LQ-PEGCOST (LIQCOST): what does a pegged entry cost right after a cascade?

- **Claim.** COSTAUD's simulated pegged entries whose 15-min window starts within 60 min after an own-coin cluster minute cost at least 2 bp more than the same tier's other entries.
- **H0 / H1.** difference <= 0 / > 0, one-sided lower bound above 0 and point >= 2 bp, in both parts.
- **Comparator.** costaud/measure.py:207 (peg_rows: execv1c f3_repeg semantics); the execution rule 'post at the touch, taker chase after about 15 min, never wait for a supportive book' (H-F5, EXEC-V1C); R-FLOW-2.
- **Data.** data/research/costaud/meas/full peg rows; lake liquidations (coverage-masked).
- **Test.** Day-cluster bootstrap of the difference; analytic companion: OLS with tier and hour fixed effects, day-clustered SEs. Fill-rate difference reported beside it.
- **Segments.** Clean only; Part A November / Part B December.
- **Family.** DESKAUD (FORECAST), as COSTAUD.
- **Prior.** Analyst 0.60 -> capped **0.10**.
- **MDE.** Peg cost sd about 10 bp per entry; perhaps 2-5 % of decisions post-cluster. SE about 0.6 bp, MDE about 1.5 bp.
- **Decision changed.** An entry rule after cascades: wait 60 min, or go taker. A desk execution rule; the 2-sigma minimum while elevated is unchanged.
- **Null teaches.** The touch is no worse after cascades; the standing execution rule needs no exception.

### 12. TRT-LQELAST (LIQGATE): is a coin's liquidation elasticity persistent?

- **Claim.** Liquidation USD per unit of OI notional per sigma-scaled 4h move is a persistent coin trait beyond turnover.
- **H0 / H1.** partial Spearman (Part A vs Part B, controlling for ln turnover) <= 0 / > 0, one-sided p < 0.05, rho >= 0.2 pre-stated.
- **Comparator.** geometry.py:39-40 (one leverage mix for every coin) against LQ3's per-symbol k_s (H-LQ2-1b supports a per-symbol count model). The trait asks whether the per-coin scale persists across halves on the 92 lake symbols.
- **Data.** Lake OI 4h and 4h bars (92 symbols); lake liquidations (coverage-masked 4h bars only).
- **Statistic.** E = sum liquidation USD / sum (OI notional x |r_4h| / sigma_4h) per coin and part.
- **Test.** Permutation p; Fisher z companion.
- **Segments.** Clean only; Part A 11-08..12-03, Part B 12-04..12-29.
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.45 -> **0.15**.
- **MDE.** n about 80 coins: SE about 0.11, MDE about 0.28.
- **Decision changed.** A per-coin scale on the geometry map's est_usd (with AUD-LQMAP-CAL), or keep one mix.
- **Null teaches.** Coins' leverage use is not stable across a month; per-coin scales would be noise.

### 13. AUD-LQMAP-NET (LIQMAP): would a netted map be closer to what gets liquidated?

- **Claim.** A map that removes positions pro rata on every 1h OI decrease has a smaller absolute log error against realised liquidations at hits than the printed gross map.
- **H0 / H1.** mean paired difference in |ln((1 + realised / 1000) / (1 + est / 1000))| (gross minus netted) <= 0 / > 0, one-sided, in both parts.
- **Comparator.** geometry.py:215-228 (OI decreases skipped, :217).
- **Data and events.** AUD-LQMAP-CAL's events; the netted map replayed from the same REST-equivalent inputs (lake bars plus the 1h OI the snapshot used; the premise checks that the gross replay equals the printed map).
- **Test.** Day-cluster bootstrap of the paired difference; analytic companion: paired t with day-clustered SE.
- **Segments.** Clean only; as AUD-LQMAP-CAL.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.40 -> capped **0.10** (own structural vs alternative).
- **MDE.** About 0.15-0.2 log units on the paired difference.
- **Decision changed.** Switch the printed map to netting (a geometry version), with MEC-LQ-OIDROP's share as the netting rate.
- **Null teaches.** Netting does not help where it matters (near the price, recent positions).

### 14. REP-RV4-TF-X (XVTF): do TradFi perp-vs-external basis spikes close within the hour?

- **Claim.** H-RV4 (supports: perp-spot basis spikes close about 85 % within the hour; REP-RV4-XV replicated it on 177 pairs) holds for Bybit TradFi perps against the cTrader quote: the mean share of a spike closed within 60 min is at least 0.6.
- **H0 / H1.** mean closure <= 0.5 / > 0.5 (one-sided lower bound above 0.5), point >= 0.6, both weeks.
- **Comparator.** repl/rv4xv.py:42-105 (spike, events_of, pair_test); the desk's TradFi basis flag (READAUD; queue 4 'centre the basis flag per coin').
- **Data.** xt/live Bybit TradFi book and cTrader polls; b = 1e4 ln(Bybit mid / cTrader mid), session minutes, both legs fresh.
- **Spike.** |b - trailing 60-min median| >= 3 trailing MADs and >= 5 bp.
- **Test.** Symbol-day cluster bootstrap; analytic companion: one-sample t with clustered SE.
- **Segments.** Clean only; week 1 / week 2.
- **Family.** xt_gap (RV).
- **Prior.** Analyst 0.50 -> **0.167**.
- **MDE.** Depends on poll cadence (premise); perhaps 100-300 spikes, MDE about 0.08.
- **Decision changed.** Flag only persistent TradFi basis deviations on the desk; spikes against the external quote are transient.
- **Null teaches.** TradFi basis deviations against the CFD persist (different session or reference), so a spike is information, not noise.

### 15. MEC-LQ-LAG (LIQGATE): do liquidation prints arrive late during cascades?

- **Claim.** In own-coin cluster minutes, the p90 of known_ts - event_ts is at least 2 s and at least 2x the p90 in other minutes.
- **H0 / H1.** ratio <= 1 / > 1 (lower bound above 1), point >= 2, in both parts.
- **Comparator.** collector.rs:85-97 (known_ts = max(received, T)); gates.py:416-447 (LiqCache reads prints with known_ts <= as_of; gates.json every 60 s).
- **Data.** Lake liquidations (pilot: 3,052 prints arrive more than 60 s late; D-LQ-LAG0 first separates reconnect replays).
- **Test.** Day-cluster bootstrap of the p90 ratio; order-statistic companion.
- **Segments.** Clean only; Part A / Part B.
- **Family.** LIQ (FORECAST).
- **Prior.** Analyst 0.50 -> capped **0.10**.
- **MDE.** Tens of thousands of prints in cluster minutes; MDE on the ratio about 1.1.
- **Decision changed.** If cluster-minute lags reach tens of seconds, the gate's liquidation term arrives a cycle late; key it to the first print's event time once it is known. Otherwise nothing changes.
- **Null teaches.** Bybit's push keeps up during cascades; the gate's lag is its 60 s cycle.

### 16. MEC-LQ-OIDROP (LIQMAP): how much of an OI decrease is forced?

- **Claim.** Over 4h bars with an OI decrease, the median share of |delta OI notional| matched by recorded liquidation USD is below 10 %.
- **H0 / H1.** median share >= 0.10 / < 0.10, one-sided upper bound below 0.10, in both parts.
- **Comparator.** geometry.py:217 (decreases are 'not attributed'); the netting rate AUD-LQMAP-NET needs.
- **Data.** Lake OI 4h (92 symbols), 4h bars, lake liquidations (covered bars only).
- **Test.** Day-cluster bootstrap of the median; by tier and by |move| bucket (decreases in large moves are more forced).
- **Segments.** Clean only; Part A / Part B.
- **Family.** LIQ (FORECAST).
- **Prior.** Analyst 0.45 -> capped **0.10**.
- **MDE.** About 92 coins x 300 bars x half with decreases: thousands of bars; MDE about 2 percentage points.
- **Decision changed.** The netting rule of a netted map (voluntary closes remove positions pro rata; forced closes remove the bins that were hit).
- **Null teaches.** Much of the OI that leaves is forced; netting should remove hit bins first.

### 17. MEC-LQPX (LIQCOST): is the printed liquidation price a traded level?

- **Claim.** Bybit's allLiquidation price is the bankruptcy price, not a fill: long liquidations print at least 20 bp below the 3 s mid at their event time, short liquidations at least 20 bp above (medians).
- **H0 / H1.** median o_long >= -20 bp or median o_short <= +20 bp / both beyond 20 bp, with one-sided bounds, in both parts; o = 1e4 ln(p_liq / mid_3s).
- **Comparator.** collector.rs:97 (price = p); tape.py:95-97 ('largest_24h' prints its price); every USD sum (price x size; tape.py:87-88, challenge.py:305, flow_anomaly.py:236).
- **Premise.** Bybit's v5 documentation describes p as the bankruptcy price; the premise checks the sign on 3 symbol-days before registering. If o is about 0, the claim is registered the other way round (p is a fill).
- **Data.** Lake liquidations; flow_3s mid at event_ts (lake for December, the archive for November, per day).
- **Test.** Day-cluster bootstrap of the medians; by tier (maintenance margin rises with risk tier).
- **Segments.** Clean only; Part A / Part B.
- **Family.** LIQ (FORECAST).
- **Prior.** Analyst 0.60 -> capped **0.10**.
- **MDE.** Hundreds of thousands of prints; MDE under 1 bp.
- **Decision changed.** Label the tape card's 'largest print' price as a bankruptcy price; shift any map built on recorded print prices by the offset; note the USD understatement.
- **Null teaches.** Prints are traded levels, so recorded prices can be used as places.

### 18. AUD-TONE-LLM (SENTAUD): does the printed lexicon tone agree with the LLM's polarity?

- **Claim.** On headlines scored by both, the sign of the lexicon tone agrees poorly with the LLM tuple's polarity: Cohen's kappa below 0.3.
- **H0 / H1.** kappa >= 0.4 / < 0.4 (one-sided upper bound below 0.4), point < 0.3.
- **Comparator.** desk/text.py:13-60 (LEXICON, tone(): VADER-style, |tone| < 0.05 neutral), printed per item in news.md and as z_tone in sentiment.md; the challenge card uses LLM tuples instead (challenge.py:397-417).
- **Data.** RSS items (3,542) and sent_llm tuples (3.1 MB), matched by normalised title. The premise counts the overlap: under 300 matched headlines, void.
- **Test.** Bootstrap by day; kappa with its analytic SE.
- **Segments.** Clean only; Part A / Part B.
- **Family.** SENT (FORECAST).
- **Prior.** Analyst 0.50 -> **0.167**.
- **MDE.** With 300-800 matches, SE(kappa) about 0.04-0.06.
- **Decision changed.** Drop or relabel the lexicon tone on the cards.
- **Null teaches.** The lexicon is a fair cheap proxy for headline polarity.

### 19. MEC-XT-LEAD (XVTF): does the external quote lead Bybit's TradFi perps?

- **Claim.** In US session hours, the cTrader mid leads the Bybit TradFi-perp mid by at least 1 s (Hayashi-Yoshida peak at a positive lag, bound excluding 0) for at least 3 of 5 symbols (NVDA, TSLA, QQQ, CL, one more by overlap). Gold is excluded (H-XG-12 did XAUT / XAU).
- **H0 / H1.** fewer than 3 symbols / at least 3.
- **Comparator.** The TradFi pegged-entry cost (REP-PEG-TF, FWDREP's TradFi peg read); the server package's entry style.
- **Data.** xt/live Bybit book; cTrader polls (resolution set by the premise: below 2 s per symbol, void).
- **Test.** HY cross-correlation per symbol on a lag grid; block bootstrap by 30-min blocks for the peak-lag CI.
- **Segments.** Clean only; week 1 / week 2.
- **Family.** xt_leadlag (RV).
- **Prior.** Analyst 0.50 -> capped **0.10**.
- **MDE.** Set by poll resolution; reported by the premise.
- **Decision changed.** A stale-quote guard for TradFi pegged entries (pull when the external quote moves).
- **Null teaches.** Bybit's TradFi books keep up with the external quote at our resolution.

### 20. REP-GX7-F (OPTREC): does the XAUT option settlement still equal the 30-minute index mean?

- **Claim.** H-GX-7 (supports both segments) holds on the recorder's new expiries: |ln(delivery / mean index 07:30-07:59)| <= 2 bp in at least 95 % of expiries.
- **H0 / H1.** as H-GX-7, on expiries from 2026-12-29, read at 40 expiries.
- **Comparator.** scripts/gx_facts.py:1-15 (settlement check); the GX design's hedge timing.
- **Data.** gx/raw/delivery and the index from the recorder's hedge-leg tickers.
- **Test.** Exact binomial; Wilson CI.
- **Segments.** Clean only, forward.
- **Family.** gx_settle (OPTIONS).
- **Prior.** Analyst 0.85 -> capped **0.20**.
- **MDE.** Binomial at 40 expiries.
- **Decision changed.** Small: the GX hedge timing. GX reads are option monetisation (E3). The candidate exists because the user asked about the GX recorder; D-GX-1 decides whether it can be read at all.
- **Null teaches.** Bybit changed or broke its settlement rule; any GX read would need re-specification.

## 7. Exact checks (no prior)

### 7.1 Liquidation maps and cards (run first)

| id | check | where | decides |
|---|---|---|---|
| **D-LQ3-1** | **Confirmed by the pilot.** All 1,087 LQ3 rows in the 103 challenge files carry map_as_of 2026-12-09; site_lq3/index.json is the newest map; no loop refreshes it; no age flag is printed | challenge.py:738-757, :359-393, :1369-1374; data/research/lq2/site_lq3 | A refresh loop (scripts/lq3_record.py on a cadence) or an age flag that hides the line after N days (AUD-LQ3-DECAY sets N). Display only: not a verdict point |
| **D-LQ-COV** | 335 of 1,240 hours have no print on any symbol. Count the desk snapshots, challenge cards and gate states whose 24 h / 72 h / q99 windows overlap a gap of 1 h or more | tape.py:93-105; challenge.py:301-312; gates.py:416-447 | A 'covered x % of the window' field on each card; treat uncovered minutes as unknown, as flow_anomaly.py:258-261 does |
| **D-CH-FLIQ** | F_liq fires when own > 2 x other and own > 0, with no floor. Count F_liq points with own_24h below USD 5k, and cards on symbols outside the 239-symbol stream (0 vs 0 counted as data) | challenge.py:173-176, :301-312 | A floor and a 'not covered' state in challenge3d.v2 (H-CH3D-1 rows split by version) |
| D-LQM-2 | liq_map uses closed bars only, so a cluster traded through in the forming hour stays printed up to 59 min. Count archived geometry.json bins lying between the forming hour's extreme and the price | geometry.py:200, :209-210 | Include the forming bar's high / low (display fix) |
| D-LQM-1 | Bins are relative to the snapshot price, so printed cluster prices jitter by up to one bin between cycles. Replay consecutive snapshots on a fixed absolute log grid; count top-1 changes due to the grid alone | geometry.py:214, :224-232 | An absolute grid, as liq_watch.py uses |
| D-LQM-3 | Share of snapshots where the printed long_below + short_above total exceeds the current OI notional | geometry.py:216-236 | The overstatement label (AUD-LQMAP-CAL / -NET) |
| D-LQ-SIDE | Share of 'long' liquidation USD in 1-minute bars with a negative return (expected well above 0.5) | collector.rs:73-97 (S = Buy -> long) | Nothing if it holds; every liquidation reader flips if not |
| D-LQ-CARD | Agreement of the tape card's cluster_60m (24 h window including the current hour, downtime as zero) with the gate / research R-FLOW-2 definition (trailing window, downtime unknown) on archived tape.json | tape.py:98-108; flow_anomaly.py:247-272; contract.py:362-367 | One definition (the fallback path only) |
| D-LQ-LAG0 | The 3,052 prints with known_ts - event_ts > 60 s: reconnect replays or exchange delay? Join to collector reconnect log lines | collector.rs:85-97; collector logs | MEC-LQ-LAG's sample |

### 7.2 Sentiment and news cards

| id | check | where | decides |
|---|---|---|---|
| **D-SENT-1** | Replay the 780 archived sentiment.json with an hour-of-week baseline (same items): share of 'rising' / 'falling' labels that flip | sentiment.py:236-263 | With AUD-SENT-CLOCK: the baseline |
| D-SENT-2 | Share of 'rising' labels triggered by 2 or fewer items in the last 6 h (60 tickers, many near zero mentions; sd of ln(1 + x) is small) | sentiment.py:250-262 | A minimum-count rule |
| **D-SENT-3** | The card's method says 'reddit (official OAuth API) + RSS headlines', but Reddit was 'pending keys' in 780 of 780 snapshots | sentiment.py:292-294; data/research/sentiment/status.json | Relabel the card as RSS-only, or add the Reddit keys (the user's) |
| D-NEWS-1 | The news collector is 'stale' after 45 min without a new item, which mixes quiet feeds with a dead collector. Count archived news.json flagged stale while desk_collect logged successful polls | news.py:382; sentiment status.json last_collect | Stale from poll success, not item arrival |
| D-NEWS-2 | N_net multiplies 'polarity for the tuple's target' by the position side. Weight share of N_net from macro-scope tuples whose target is not the asset (USD, yields, the Fed) | challenge.py:181-185, :397-417 | A target-aware sign map (challenge version) |
| D-NEWS-3 | option_expiries prices every expiry's OI in USD with the first row's underlying_price; largest relative error across expiries on archived news.json | news.py:298-335 (:315) | Display fix |
| D-SENT-4 | LLM tuple latency: knowledge_ts minus the source publication time | sent_llm tuples | Whether N_net's 0-24 h bucket is recent news |

### 7.3 Option recorders

| id | check | where | decides |
|---|---|---|---|
| **D-GX-1** | GX needs 40 option days by 2027-02-15 for H-GX-1..6, 11. About 15 are recorded (12-05..12-18, 12-29). gx_rec stops below about 21.0 GB free and restarts only above 22.0 GB. Project the stop date from D-DISK-1 and count reachable days | desk_start.sh:126-130; META3 data gap 3 | The user: free disk for GX or stop it (all GX reads are E3 option monetisation) |
| D-GX-2 | STOP_gx lifecycle: after a disk stop and a later restart above 22 GB, is STOP_gx cleared, or does atx-gx exit at once on the old file? | crates at-gx record; desk_start.sh:130 | A clean restart path |
| D-OPT-1 | deribit_rec holds 5 days (12-25..12-29). Confirm the 60-day retention, that optms_f6 cached every completed day, and the recorder's stop below 20 GB against TCAL-3's ~30 days by ~01-25 and AUD-SVIX-INPUT | desk_start.sh:96-98, :109-110 | Loop health; the disk decision |
| D-OPT-2 | H-GEOM-7's logger needs an archived snapshot in [E - 25 h, E - 23 h] per expiry (NEED 60 by 06-24). Count expiries since 12-25 with one | geom/maxpain_log.py:1-15, :90 | Whether lid sleep threatens H-GEOM-7 |

### 7.4 Infrastructure (INFRAUD)

| id | check | where | decides |
|---|---|---|---|
| **D-LIV-1** | gx_rec parses as 'service' (its body starts with `G=`, so the ^while anchor misses) and has no loops.yaml entry: liveness checks only its pid. Its disk-stop line '### <ts> free disk ... not starting' matches no pass pattern, so a stopped recorder shows green | liveness.py:53-54, :88-104 | A loops.yaml output for gx_rec (raw quotes mtime) and a WARN line on a disk stop |
| **D-LIV-2** | stoptail_tape parses as 'bounded' with a daily slot; slot checks run only for 'scheduled' loops; no loops.yaml entry. A missed January extraction day is invisible (AUD-STL-AGE / EST35 need 30 qualifying days) | liveness.py:92-93, :423 | Slot checks for bounded loops before their end; an output entry |
| **D-LIV-3** | 15 loops have no loops.yaml entry (pilot). 11 are live and feed forward reads registered on 12-29: allperp, annfeed (LIFE-1L, FIX-1L, SURVFREE), fwdrep_x (FWDREP), optms_f6 (H-OPTMS-6), repl2b_pegf (H-REP-PEGF), repl_as1f (H-REP-AS1F), stoptail_tape, v1c_k1, wkmmq_rec (H-WKMM*), gx_rec, watchdog | research/ledger/loops.yaml | Output entries (a ledger file: the desk's change, not an agent's) |
| D-LIV-4 | wkmmq_rec parses as 'restart' (`(now/86400 + d)` misses the slot pattern) and logs '### arm <ts>', which matches no pass pattern. A missed Friday arm is invisible (the 12-25 weekend was missed) | liveness.py:53, :92-99; desk_start.sh:115 | A weekly cadence override and an output check |
| D-LIV-5 | The collector and updater outputs are their log mtimes; the updater still writes logs/updater_20261219.log (the name is set per restart). A collector with silent symbols shows OK | loops.yaml:17-18; desk_start.sh:8-9 | A lake freshness output per table (MEC-COL-STALL sizes it) |
| **D-DISK-1** | The disk-floor map. Writers: deribit_rec (stops below 20 GB), gx_rec (about 21.0 GB), stoptail_tape (keeps 20 GB), repl2b_pegf (about 1.6 GB over 20 days), fwdrep_x, repl_as1f, the collector. The lake prune runs on budget_gb 50, but the lake is 20 GB, so it never runs; data/archive (23 GB) duplicates the Nov-Dec flow_3s still in the lake. Per-writer MB / day from file mtimes; each stop date; which forward reads lose days first | settings.yaml:208-210; desk_start.sh:96-130 | The user: prune the archived lake days (frees about 18 GB), move the archive off-site, or stop GX (DATAOPS queue 12) |
| **D-GOV-2** | lake.py:54-59 sets DuckDB memory_limit 2 GB and threads 4 from settings.yaml:83-85, whatever the governor's `--mb` / `--threads`. Count governor ends with rc != 0 and peak >= 0.98 x cap, by whether the job reads the lake | governor.py:146-180; lake.py:54-59 | Lake reads AI_TRADER_GOVERNOR_SLOT's caps (memory_limit about 0.6 x cap, threads = cap) |
| D-GOV-3 | Admission does not reserve RAM: two jobs admitted seconds apart both see the same free RAM. Count admissions within 10 s whose summed --mb exceeds the first one's headroom (free RAM is not logged: add it) | governor.py:106-117 | Log free RAM at admission; a short admission lock |
| D-GOV-4 | 74 starts have no end record (10,121 vs 10,047): jobs killed by `timeout` lose their rc and peak. List them by name | governor.py:146-180; data/run/governor.jsonl | Log a 'killed' end from the caller, or trap the signal |
| D-UPD-1 | Bars are fetched 5 s after close and never rewritten (cursor-forward). Compare live-written lake 1h bars (Nov-Dec) with flow_bars / trade-built bars: count bars whose high, low or close differ by more than one tick | settings.yaml:237; updater.rs:7-13 | A one-bar re-fetch on the next cycle, if the count is material |
| D-COL-1 | The silence limit doubles up to 16 x 30 s = 8 min on a session that delivered only snapshots. Count connections that reached 8x or more in collector logs | collector.rs:120-124 | A lower cap for liquid connections |

## 8. Launch order and RAM

Free RAM was 4.7 GB at the pilot (one heavy and two light slots busy). Keep at least 1.2 GB free. Disk: 32.7 GB free against a 20 GB floor; nothing below writes more than about 50 MB. The 2026-12-30 21:00 UTC scanner run (up to 9 GB) needs the pipeline paused, so every item below must end by about 20:30 UTC on 12-30.

| order | item | when | slot / RAM | notes |
|---|---|---|---|---|
| 1 | **Exact-check block**: D-LQ3-1, D-LQ-COV, D-CH-FLIQ, D-LIV-1..4, D-DISK-1, D-GX-1, D-GOV-2 | now | light, `--mb 600 --threads 1`; under an hour | Reads JSON archives, logs and the 70 MB liquidation table. D-DISK-1 and D-GX-1 go to the user the same day |
| 2 | **LIQGATE**: D-LIQGATE-P (gates.py constants, WS05-10 reproduction, flow_1m vs flow_3s jump agreement), then REP-WS05-10-NP, AUD-D3LIQ-DECAY, TRT-LQBURST, TRT-LQELAST, MEC-LQ-LAG | now, beside item 1 | light, `--mb 1500 --threads 2`; stream flow_1m per symbol-day | If the proxy check fails, flow_3s from the archive per day (peak about 1 GB). 2-4 h |
| 3 | **LIQMAP**: D-LIQMAP-P (liq_map replay on 3 archived snapshots; REP-LQ4F reproduced), D-LQM-1..3, then AUD-LQMAP-CAL, AUD-LQ3-DECAY, AUD-LQMAP-NET, MEC-LQ-OIDROP | after item 1 | light, `--mb 1200 --threads 1` | 780 geometry.json files read one at a time; flow_1m per token-day |
| 4 | **LIQCOST**: D-LIQCOST-P, then MEC-LQ-STOPSLIP, MEC-LQ-PEGCOST, MEC-LQPX | after LIQGATE's premise (shares the coverage mask and cluster minutes) | light, `--mb 1200` | MEC-LQPX reads flow_3s per day (archive for November); everything else under 300 MB |
| 5 | **SENTAUD**: D-SENT-1..4, D-NEWS-1..3, then AUD-SENT-CLOCK, AUD-TONE-LLM | any free light slot | light, under 400 MB | Small files; 30-60 min |
| 6 | **XVTF**: D-XVTF-P (cTrader cadence per symbol, overlap, session hours), then REP-WICK-TF-X, REP-RV4-TF-X, MEC-XT-LEAD | after items 2-3 finish | light, `--mb 1200`; xt/live read per day | If cadence is coarser than 2 s, MEC-XT-LEAD is void and the two replications use the minute grid |
| 7 | **OPTREC**: registrations only (AUD-SVIX-INPUT read about 2027-01-27; REP-GX7-F at 40 expiries if D-GX-1 keeps GX); D-OPT-1 / -2, D-GX-2 | any time | none / light, under 300 MB | Ledger entries at registration |
| 8 | **INFRAUD**: MEC-COL-STALL; D-LIV-5, D-GOV-3 / -4, D-UPD-1, D-COL-1 | any free light slot | light, under 600 MB | flow_1m candle counts only |

At most two programmes at once beside whatever the desk runs. LIQGATE and LIQMAP are the long ones; start both before about 12-30 12:00 UTC so they end before the scanner.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Disk path** (not a download): prune the lake's Nov-Dec flow_3s days already archived and sha-verified, or move data/archive off-site (DATAOPS queue 12) | frees about 18 GB | deribit_rec, gx_rec, stoptail_tape and the January extraction loops past mid-January (D-DISK-1) | **high**: the floor arrives around 01-08..01-15 |
| 2 | **Keep or stop the GX recorder** (no download) | about 100 MB a day | H-GX-1..6, 11 need 40 days by 02-15; about 24-31 are reachable at today's disk path | **high**: decide with item 1 |
| 3 | Restart the read-only cTrader QUOTE recorder (FIX QUOTE session only; the user's process and credentials) for TradFi replications, only if XVTF's premise finds the 11-28..12-14 sample usable but underpowered | about 80 MB a day (xt/live was 1.1 GB over two weeks, Bybit legs included) | REP-WICK-TF-X-L, REP-RV4-TF-X; MEC-XT-LEAD at a finer cadence | low-medium |
| 4 | Reddit API keys (REDDIT_CLIENT_ID / SECRET / USER_AGENT in .env), or relabel the card RSS-only | under 200 MB (the store's budget) | the sentiment panel as designed; D-SENT-3 | low |
| 5 | Deribit delivery prices, BTC / ETH, 2024-12 onward (public REST) | KB | a settlement check for H-GEOM-7's S_E (Bybit 1m mean over 30 min) against Deribit's own delivery price | low |
| 6 | A Binance liquidation (forceOrder) recorder | about 5-20 MB a day | liquidation replications on a second venue (LIQGATE-L, TRT-LQBURST on Binance) | low |
| — | Lost hours: 27 % of hours since 11-08 have no liquidation print, and Bybit keeps no liquidation history. Only uptime fixes it (the server plan) | — | every liquidation measurement | standing |
| — | LQ3 refresh: a computation on lake data (scripts/lq3_record.py), not a download | under 10 MB per map | D-LQ3-1, AUD-LQ3-DECAY-L | medium (the desk's call) |

## 10. Below the cut (kept for later rounds)

- REP-WS05-10-NP-L and TRT-LQBURST-L on January-February liquidations (IP-1), registered with the parents.
- A per-coin liq_map calibration trait once 3 months of the geometry archive exist (POW today: about 30 printed tokens).
- Liquidation replications on Binance (needs data gap 6).
- The tape card's liquidation USD at the fill price (after MEC-LQPX).
- A per-state stop budget proposal for the risk engine (only if MEC-LQ-STOPSLIP supports).

## 11. Caveats

- **One regime.** All liquidation, sentiment and TradFi data are November-December 2026, Christmas included. Parts are an internal split, not an LLM-cutoff holdout.
- **27 % of hours are missing** from the liquidation record. Coverage masks remove them, but a cascade during lid sleep is simply absent, and the remaining hours over-represent the times the laptop was awake (European and US days).
- **The printed archive is first-seen but irregular.** Snapshots stop during sleep, so events cluster in waking hours. Day clusters handle the dependence, not the selection.
- **Several priors are informed by today's reports** (GATEAUD's over-read, STOPTAPE's tail, COSTAUD's peg costs, the map's own docstring). The statistics are new, so they are not post hoc, but the priors are informed.
- **The cTrader sample may be too thin.** One partition dated 11-28 holds all polls; the premise must count per-symbol cadence before any XVTF registration. If it is coarse, XVTF shrinks to the minute grid.
- **Judged powers are rough.** Each premise step must replace them with a pilot SE of the same estimator (PS-1e).
- **The exact checks were read from code and counts, not replayed.** D-LQ3-1 is confirmed from the card files. D-LIV-1..4 follow from the parser's regexes and the pilot's parse output; their consequences (a missed day going unseen) are inferred, not observed.

## 12. Raw idea index (88)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | printed liq_map magnitude against realised liquidations | KEEP | AUD-LQMAP-CAL |
| R02 | netted map against the gross map | KEEP | AUD-LQMAP-NET |
| R03 | LQ3 map value by age | KEEP | AUD-LQ3-DECAY |
| R04 | share of OI decreases that is forced | KEEP | MEC-LQ-OIDROP |
| R05 | own-cluster jump hazard on non-pool coins | KEEP | REP-WS05-10-NP |
| R06 | the gate's liquidation term by lag | KEEP | AUD-D3LIQ-DECAY |
| R07 | per-coin cluster share as a trait | KEEP | TRT-LQBURST |
| R08 | per-coin liquidation elasticity as a trait | KEEP | TRT-LQELAST |
| R09 | push lag in cascades | KEEP | MEC-LQ-LAG (premise D-LQ-LAG0) |
| R10 | stop slip inside cluster windows | KEEP | MEC-LQ-STOPSLIP |
| R11 | peg cost after clusters | KEEP | MEC-LQ-PEGCOST |
| R12 | print price = bankruptcy price | KEEP | MEC-LQPX |
| R13-R20 | LQ3 staleness; forming hour; grid jitter; gross vs OI; side convention; coverage gaps; F_liq floor; tape cluster definition | D | D-LQ3-1, D-LQM-2, D-LQM-1, D-LQM-3, D-LQ-SIDE, D-LQ-COV, D-CH-FLIQ, D-LQ-CARD |
| R21 | per-coin liq_map hit ratio as a trait | POW | about 30 printed tokens; round 5 T11 |
| R22 | per-coin long-liquidation share | LOW | path-driven; TAILX |
| R23 | F_liq against 72 h outcomes | DUP | H-CH3D-1 forward rows |
| R24 | direction after liquidation clusters | EXH | near-martingale; H-OF3 / OF7 |
| R25 | REP-LQ4F on 2027 hours | DUP | REP-LQ4F-F (rounds 5-6) |
| R26 | spread and depth after liquidations | DUP | D-CASCADE-P2, LIQPIT |
| R27 | liquidation clusters as a vol conditioner | EXH | incremental conditioner |
| R28 | liquidations at funding settlements | EXH | E1 calendar |
| R29 | per-coin map calibration trait | POW | as R21 |
| R30 | long-to-short cross-excitation | DUP | H-INTX-5 |
| R31 | a recorded-liquidation level map | DUP | H-GEO17; MEC-LQPX covers the offset |
| R32 | Binance liquidations | DATA | section 9, item 6 |
| R33 | svix_fwd's print-based input | KEEP | AUD-SVIX-INPUT |
| R34 | GX-7 on new expiries | KEEP | REP-GX7-F |
| R35-R38 | GX days against the disk path; STOP_gx lifecycle; recorder retention; max-pain snapshot coverage | D | D-GX-1, D-GX-2, D-OPT-1, D-OPT-2 |
| R39 | GX-8 on XAU perps | LOW | no decision; E3 |
| R40 | option mark-to-mid offset as a trait | DUP | TCAL-3 (queue 2) |
| R41 | aggressor IV premium | DUP | OPTMS |
| R42 | block-trade IV premium | LOW | — |
| R43 | option liquidation prints before perp cascades | POW | round 1 V13 |
| R44 | put-call-parity forward | VAR | AUD-SVIX-INPUT arm |
| R45 | XAUT 08:05 two-sidedness | DUP | H-GX-5 |
| R46 | Deribit delivery against the Bybit 30-min mean | DATA | section 9, item 5 |
| R47 | the sentiment label as a clock | KEEP | AUD-SENT-CLOCK |
| R48 | lexicon tone against LLM polarity | KEEP | AUD-TONE-LLM |
| R49-R54 | hour-of-week replay; sparse labels; Reddit absent; stale flag; N_net target sign; OI USD underlying | D | D-SENT-1, D-SENT-2, D-SENT-3, D-NEWS-1, D-NEWS-2, D-NEWS-3 |
| R55 | coin-name alias false positives | CLOSED | pilot: 0 items for OP / XLM / ATOM / JUP / POL / TRX, 2 for AVAX |
| R56 | syndicated RSS duplicates | CLOSED | pilot: 28 of 3,509 titles |
| R57 | LLM tuple latency | D | D-SENT-4 |
| R58 | GDELT attention for vol | EXH | H-NEWS1 / 3 |
| R59 | sentiment for returns | EXH | H-SENT-2 / 5 |
| R60 | Fear and Greed point in time | LOW | alt.py documents it |
| R61 | HN Algolia revisions | LOW | — |
| R62 | TradFi wicks against an external quote | KEEP | REP-WICK-TF-X |
| R63 | TradFi basis spike closure | KEEP | REP-RV4-TF-X |
| R64 | TradFi lead-lag against the external quote | KEEP | MEC-XT-LEAD |
| R65 | the xvenue Bybit leg's undercount | LOW | descriptive alerts |
| R66 | H-AS1 on Binance from the journal | POW | 1-minute vs 3 s |
| R67 | Bybit-Binance premium half-life trait | POW | 11 coins |
| R68 | price discovery re-test | LOW | H-WS10-13 |
| R69 | Upbit premium | EXH | — |
| R70 | FIX-5 on OKX funding | DUP | REPL (Binance) |
| R71 | TradFi mark against cTrader off-hours | VAR | REP-WICK-TF-X arm |
| R72 | USDC / USDT basis | POW | 3.5 months |
| R73-R77 | gx_rec as a service; bounded loops without slot checks; loops missing from loops.yaml; wkmmq_rec's parse; log-mtime outputs | D | D-LIV-1, D-LIV-2, D-LIV-3, D-LIV-4, D-LIV-5 |
| R78 | silent symbol stalls | KEEP | MEC-COL-STALL |
| R79 | the disk-floor map | D | D-DISK-1 |
| R80 | the governor's Popen-before-assign race | CLOSED | pilot: uv jobs median peak 613 MB |
| R81-R85 | Lake DuckDB ignores the caps; admission race; starts without ends; provisional bars; silence doubling | D | D-GOV-2, D-GOV-3, D-GOV-4, D-UPD-1, D-COL-1 |
| R86 | twin liquidation prints collapsed by the key | LOW | unobservable |
| R87 | the D2 gate's 2027 calendar | CLOSED | pilot: NFP / CPI to 2027-12, FOMC to 2027-11 |
| R88 | governor headroom against the 1.2 GB rule | CLOSED | 1.5 GB at admission |
