# IDEATION-11 2026-12-29k: what today's survivors cost us, TradFi stops under the session-blind sigma, January later reads, and the never-launched cost candidates re-screened (charter v3)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). Section 7 lists 11 exact checks (D-ids) that need no prior. Three ideas were closed by the pilot or by reading code; the pilot also moved NEWL-1 to DATA and TICK-1 to POW (section 5).

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - research/reports/meta3_2026-12-29.md (charter v3 caps; PS-1, TW-1, IP-1, RB-1, SC-1, AC-1), meta_2026-12-26.md and meta2_2026-12-27.md (exhausted list);
  - research/PIPELINE.md at origin/main 30d1717 (running: D2GATE, LQFOLLOW, IDEATION-11; queue 0-13; 'Done recently' for 2026-12-29);
  - IDEATION-10 (research/ideation/2026-12-29j_candidates.md and _top20.csv, 411227f), including its section 5 DUP list of never-launched candidates, and the round-2, round-3 and round-6 specifications of those candidates (2026-12-29b, c and f CSVs);
  - today's reports: tfrisk (+ premise), v1ccost (+ premise), microrep (+ premise), sigaud (+ premise), tfrep (+ premise), ideation10_dchecks, d2gate_premise, and the DESKFIX-8 notes in PIPELINE (players.v2, stale v3 suppression).
- **Live code read (comparators):**
  - house stop sigma: src/ai_trader/risk/sigma.py `sigma_risk`, spec robust_bc (close-to-close robust EWMA, lambda 0.94, clip 4 sigma, no range and no session term; D-TF-SIGFN); sessions from src/ai_trader/research/costaud/premise.py:118 `session_of`;
  - trend R and timing: src/ai_trader/agent/trend_sleeves.py:78 (PRIOR_NET_R 0.10), :304 (net_r: fees and peg slip, no funding), :394-395 (stream peg window [4h close, +15 min)); src/ai_trader/agent/decision.py:64 (SLOT_HOURS); crates/atx/src/exec_intents.rs:105-108 (paper fill at the next open);
  - funding in the book: src/ai_trader/research/bookx/streams.py:151-156 (WS16 streams 'costs + funding on exit day', via stress.funding_paid, which prices settlements at the entry); src/ai_trader/research/bookv1/forward.py, forward_prime.py and v1c.py contain no funding reference (D-V1C-FWDFUND asks whether the forward v1c' marks omit it);
  - costs: config/fees.yaml (crypto maker 2.0 / taker 5.5 / slippage 2.0 bp; TradFi maker 0.0 / taker 2.75 / slippage 2.0 'not yet measured'); crates/at-risk/src/fees.rs:90-101 (class or symbol, no session term); src/ai_trader/research/costaud/measure.py:207-232 (peg rows: fill on a print strictly through the limit, 300-candle window, taker chase when unfilled);
  - H-AS1 and H-RV4 frozen code: src/ai_trader/research/untested2/flow3s.py:152 `as1` (sha-pinned by repl.as1f), MICROREP's ports (microrep.flow AS1Stream, rv4_events);
  - desk cards: src/ai_trader/desk/xs.py:55 (FLAG_RULES basis_abs_bp 25.0), :382 (flat basis flag);
  - gates: src/ai_trader/live/gates.py:76-84, :543-553 (D3 pool, BTC fallback); risk.yaml leverage 10, margin_buffer 1.5.
- **Light pilot** under the governor (`--mb 800 --slots light --threads 1 --name ideation11`; a third count script at `--mb 600`). The first run stopped on a column-name error after the instrument block (rc 1; nothing written); the rerun finished rc 0. They returned counts, ranges, schemas and hashes only. No outcome statistic of any candidate was computed.
  - **instruments**: 47,380 rows in 50 snapshots, 2026-11-07 .. 12-29. Linear perps with a tick-size change: crypto 28 / 572, ETF 5 / 71, stock 5 / 260, innovation 14 / 114, commodity and forex 0. 52 change events first seen after 11-07; only **9 events (9 crypto symbols)** fall on symbols the flow collector records.
  - **new listings** since 11-07: crypto 57, stock 21, ETF 11, commodity 4, innovation 3. **None of the 57 crypto listings appears in flow_1m** (the collector's subscription list is fixed).
  - **flow_1m** linear: 51 dates, 11-07 .. 12-28, 239 symbols.
  - **bars** (Bybit): index 1h for 18 symbols only (BTC from 2020, ETH 2021, PAXG 2025, XAUT 2025-04, and the 14 early TradFi perps from 03-09 .. 06-15); mark 1h for 92 symbols from 10-01 (the 37 TradFi perps from 11-04 23:00 UTC); last 1h / 4h / 1d for 92 symbols; TradFi last 4h 37 symbols, 20,537 bars, first bar 03-09; TradFi last 1h: 14 symbols before 07-01, 37 in all. Bybit 5m only for BTC (to 09-27).
  - **funding** columns: symbol, event_ts, rate, known_ts (the interval comes from instruments.funding_interval_min).
  - **xvenue journal**: 44 day files 11-15 .. 12-29; per row Bybit {funding, index, mark, mid, oi_usd}, venue mids for bn, bs, by, cb, db, hl, ok, up, lead_vs_bybit, leader_score, alerts.
  - **desk snapshot archive**: 792 xs.json files (787 in December, first 11-15); token fields include basis_bp, funding, oi, v3, flags.
  - **live journal** (data/journal/live, mainnet): fill.jsonl holds 108,172 lines over 20 days: **14 maker entry fills, 13 stop-loss exit fills and 108,145 'CreateByClosing' exit lines** on DOGE (72,040) and SOL (36,018), 12-13 .. 12-18. decision 18, order 43, risk_decision 41, position_update 72,155 lines. Too few real trades for any live-fill statistic (POW); the closing-line count is D-LIVE-FILLDUP.
  - **research outputs reused**: data/research/microrep (xv_events, xv_minutes, as1_linear, as1_spot, tiers), data/research/costaud/meas/full (peg, peg4h, stop, stop_mid, taker) and c3 (52 days), data/research/pktaud/er_trades.parquet (columns symbol, sleeve, spec, side, entry_ms, exit_ms, entry, stop, exit, why, gap, day, rank, turnover, tier_raw, tier, override, seg, week), data/research/mstape/events_index.parquet.
  - sha256[:16] of the pinned comparators: compare_build.py 079f5889640c23e6, bookv1/spec.py 90ffa6e7fc2191cb, trend_sleeves.py 8f942fc98a493223, trend_spec.py 34dee507670a80a7, fees.yaml eb6eb5287a15e211, risk.yaml eaf6db4b90207623, at-risk live.rs 7e6255bf1748e9a3, at-exec bybit.rs 42ce33948245138e, desk/xs.py bd3078535f377f17 (changed by DESKFIX-8 since IDEATION-10), costaud/premise.py bfcfe5b75701c858.
- **Seen before writing (disclosed):** every verdict and arm in the reports above, in particular TFRISK's session ratios (stock / ETF cash 2.50x IS / 2.05x HO, extended 0.82 / 0.86, closed weekday 0.82 / 0.63, weekend 0.35 / 0.26, commodity cash 1.41 / 1.29), AUD-ER-FUND's 0.050 / 0.0185 R and the long / short split, the H-AS1 markout profiles per book, REP-RV4-XV7's per-venue closures, TRT-BASISSD's 0.901 and the flat-vs-per-coin flag shares, SIGAUD's post hoc vol-of-vol diagnostic, and the pilot counts. No first-passage stop rate, 4h TradFi variance ratio, per-symbol session persistence, conditional peg markout, markout beyond 300 s, Bybit-leg closure share, basis centre persistence, session cost rank or funding forecast error was computed.
- Files: this report and `research/ideation/2026-12-29k_candidates_top20.csv` (round 10's columns).

## 0. Summary

- **Raw ideas screened: 89.** 20 are specified candidates (section 6). 11 are exact checks (section 7). 3 were closed by the pilot or by reading code.

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20), 4 of them re-screened from earlier rounds | 20 |
| D | exact check: a bug, a count, a replay or arithmetic (section 7) | 11 |
| VAR | folded into a kept candidate as an arm | 14 |
| DUP | registered id, running programme, forward read, queued decision | 12 |
| LOW | no decision would use the answer | 12 |
| EXH | on the exhausted list | 6 |
| POW | underpowered on the data on disk | 5 |
| DATA | needs a download, a recorder or a collector change (section 9) | 5 |
| CLOSED | settled by the pilot or by reading code | 3 |
| CUT | post hoc lead at cap 0.03, kept below the cut (section 10; two ids) | 1 |

- **Six programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-10). '(uncapped)' uses analyst / 3 without the v3 kind caps.

| # | programme | primary | prior | candidates | prior sum | power-weighted | programme EIV | (uncapped) |
|---|---|---|---|---|---|---|---|---|
| 1 | **SESSIG**: what the session-blind sigma does to TradFi stops (first passage, a cross-fitted session sigma, the 4h trend horizon, per-symbol persistence, the week reopen) | AUD-TFSTOP-HIT | 0.250 | 5 | 0.88 | 0.62 | **0.97** | 1.02 |
| 2 | **JANREP**: later reads registered before January data exists (session sigma out of sample, trend funding in 2027-H1, basis sd and closure-speed traits) | AUD-TFSIG-SESS-L | 0.200 | 4 | 0.73 | 0.49 | **0.67** | 0.76 |
| 3 | **EXECCOST**: what H-AS1 costs our pegs, at which horizon, whether flow_1m can carry it after the prune, and whether waiting 30 s pays | MEC-AS1-PEGFILL | 0.100 | 4 | 0.33 | 0.25 | **0.43** | 0.73 |
| 4 | **XVBASIS**: who closes a cross-venue gap, the basis centre per coin, the D3 gate on other venues' mids | MEC-RV4-LEG | 0.100 | 3 | 0.40 | 0.26 | **0.40** | 0.51 |
| 5 | **COSTSESS**: per-symbol cost across sessions and the peg measured at the real posting time (both re-screened from round 6) | COST-SESS | 0.150 | 2 | 0.25 | 0.17 | **0.32** | 0.41 |
| 6 | **TRENDCOST**: costs the trend R leaves out besides funding: entry latency (re-screened) and a per-trade funding forecast | AUD-LATCOST | 0.100 | 2 | 0.20 | 0.12 | **0.31** | 0.56 |

Plus 11 exact checks in section 7. They have no prior and no EIV. Five of them are premise steps (D-AS1-FREQ for EXECCOST, D-TF-4HBUILD and D-TF-IDXWKND for SESSIG, D-V1C-FWDFUND and D-FUND-BASE for TRENDCOST) and should run first.

- **What the screen found before any test:**
  1. **No trade at our tier can keep H-AS1's markout** (section 4, arithmetic on published numbers and fees.yaml). The largest published markout is 0.84 bp (illiquid perps, November, 30 s). A taker round trip costs 15 bp on crypto and 9.5 bp on TradFi; maker-in / taker-out costs 9.5 / 4.75 bp; only a two-sided maker on TradFi pays no fee, and weekend TradFi market making is null (five studies). So H-AS1 is a cost to whoever rests against the flow, and the only way to monetise it is to avoid paying it: size what our pegs pay after an adverse extreme candle (MEC-AS1-PEGFILL), and test whether waiting 30 s saves it (MON-AS1-DELAY, cap 0.03).
  2. **TFRISK's session ratios have not been turned into stop outcomes.** A 3-sigma TradFi stop placed in cash hours is about 2.1 sigma in cash terms (3 / sqrt 2.05), and about 5.9 sigma in weekend terms. Whether that changes how often stops are hit depends on the holding window: over 24 hours every weekday window holds one cash session, so the mismatch may wash out. Nobody has measured first passage by entry session, nor whether a cross-fitted session sigma would have equalised it (AUD-TFSTOP-HIT, AUD-TFSTOP-SESS). The 4h trend sleeves, which is what the 12-04 TSLA intent used, were never checked at their own horizon (AUD-SIG-TF4H).
  3. **The forward v1c' book may book no funding while its backtest streams did.** The BOOKX WS16 streams carry 'costs + funding on exit day' priced at the entry (bookx/streams.py:156; stress.funding_paid), but bookv1/forward*.py and v1c.py never mention funding. If so, the BOOKV1-Fb / Fc / FcP forward reads compare a no-funding forward against a with-funding backtest (D-V1C-FWDFUND). Separately, the 0.0185 R holdout drag is close to what the 0.01 % per 8h interest leg alone would give a long held 99 h; D-FUND-BASE counts how much of it is that fixed leg.
  4. **The live fill journal has 108,145 closing-fill lines for a handful of positions** (DOGE, SOL, 12-13 .. 12-18), next to 14 entries and 13 stop exits. It looks like DCHK-6's 'failing close retried every 60 s' loop written to fill.jsonl; any reader that sums fills would be wrong (D-LIVE-FILLDUP).
  5. **Two earlier cost candidates are cheap and still unanswered** (round 6, never launched): whether per-symbol cost ranks hold across sessions (COST-SESS; TFRISK makes the TradFi arm sharper) and whether peg costs measured at the 4h close hold at the real posting times 9-39 minutes later (AUD-PEGT). Both read COSTAUD's existing tables, no flow_3s.
  6. **The pilot re-classified three never-launched candidates.** NEWL-1 needs a collector change (0 of 57 new crypto listings are recorded); TICK-1 has 9 events (POW); AUD-D3FS lost its decision value after the 11-27 collector build cut whole-connection stalls to 0.24 % of symbol-hours (INFRAUD).
- **Recommended first three** (section 8):
  1. **The exact-check block** (all 11, light, about an hour): D-AS1-FREQ, D-TF-4HBUILD, D-TF-IDXWKND, D-V1C-FWDFUND and D-FUND-BASE are premises; D-LIVE-FILLDUP and D-V1C-FWDFUND carry user decisions on their own.
  2. **SESSIG** (premise D-SESSIG-P, then five ids). Light (1h bars), two segments, and it answers the user's pending session-factor decision in stop terms.
  3. **JANREP**, registration only, **before 2027-01-01 00:00 UTC** (and before the 12-30 20:30 UTC scanner window): four later reads must be on record before any January data exists.
- **Expected yield, honestly.**
  - The 20 priors sum to **2.80**; weighted by judged power, **1.90**.
  - META3 found two-segment measurement claims 2.7x optimistic and the other kinds about right. This round has eight two-segment ids (AUD-TFSTOP-HIT, AUD-TFSTOP-SESS, AUD-SIG-TF4H, MEC-TFWKND-GAP, AUD-LATCOST, OSA-ERFUND-FC and the later reads AUD-TFSIG-SESS-L and AUD-ER-FUND-L, whose segment is new data). Read it as **2-4 strict supports now**, mostly near-mechanical (AUD-TFSTOP-HIT, COST-SESS, TRT-BASISCTR, MEC-AS1-DECAY), plus four later reads that resolve 2027-02-03 .. 08-01.
  - No candidate is a trade, a book overlay, an XS characteristic or an 'X beyond Y's history' forecast. The one monetisation is priced at 0.03.

## 1. Charter v3, and how this screen applies it

| v3 element | how this screen applies it |
|---|---|
| Kind caps (audit 0.30, replication 0.20, trait 0.15, mechanical 0.10, own structural vs alternative 0.10 or 0.20 with HO power >= 0.5 stated, event / overlay / monetisation / post hoc 0.03, 'X beyond Y's history' 0.02) | Prior = min(analyst / 3, cap). Kinds kept: desk audits (3), replications (3), traits (3), mechanical (7), own structural vs alternative (3), monetisation (1). Two post hoc vol-of-vol re-tests sit below the cut at 0.03 |
| PS-1 premise step | Each programme's D-P step reproduces its comparator before registration:<br>- SESSIG: the house 1h sigma on 3 TradFi symbol-days (TFRISK's D-TF-SIGFN values), TFRISK's cash ratio rebuilt on its own code (2.50 / 2.05), D-TF-4HBUILD (4h aggregation equals lake 4h), D-TF-IDXWKND (weekend index and mark behaviour), the first-passage code on a synthetic path with a known answer;<br>- JANREP: each parent's statistic rebuilt exactly (TFRISK HO session ratios, AUD-ER-FUND 0.0185 R, TRT-BASISSD 0.901, TRT-RV4HL 0.819), and D-JAN-FEEDS (each feed a later read needs is still being written);<br>- EXECCOST: H-AS1's frozen markout on its Tier-A sample (+0.43577 / +0.44136 bp), COSTAUD's peg rows rebuilt on 3 symbol-days, D-AS1-FREQ;<br>- XVBASIS: REP-RV4-XV7's spike events and closures rebuilt from xv_events (0.765 / 0.764), TRT-BASISSD's snapshot reader (0.901), D-XS-BASISPRINT, the D3 replay states on 3 coin-days (D3X's code);<br>- COSTSESS: COSTAUD's taker and peg tables re-read (row counts and per-tier medians as published), session_of on 3 known timestamps, D-PKT-2's slot times;<br>- TRENDCOST: AUD-LATCOST's entries rebuilt from frozen trend code (D-KILL-1's 2,170 spec A count), AUD-ER-FUND's F_R rebuilt on 3 trades, D-FUND-BASE, D-V1C-FWDFUND |
| PS-1 proxy rule (b) | Named proxies and what a failed check decides: 1h last high / low for TradFi stop first passage where mark 1h bars do not exist (before 11-04; if mark and last first-passage disagree on more than 10 % of Nov-Dec windows, IS is reported on last with a void flag); 1-minute xvenue mids for leg attribution (MEC-RV4-LEG is pre-stated as a 1-minute measurement); flow_1m for the 3 s markout (MEC-AS1-1M is itself the proxy test) |
| PS-1 mechanics (c) | Sessions from costaud.premise.session_of (NYSE holidays, early closes, DST). Collector downtime masked as unknown (INFRAUD's connection mask). Funding settlements in (entry, exit] at each settlement's own interval, priced at the mark where mark bars exist |
| PS-1 metric sanity (d) | Variance ratios as log ratios with a floor (r^2 + (0.1 sigma)^2); hit rates with Wilson bands and stated n; leg shares only where the closure denominator exceeds 2 bp; markout differences in bp with their n |
| TW-1 | Nothing is tuned. Session factors are frozen from TFRISK's published ratios (cross-fitted between segments where they are used in-sample); |OFI z| >= 2, 30 s, 3 MAD and 5 bp, k = 3 stops and the 4h / 24h windows are fixed here or inherited |
| IP-1 | Later reads where holdout power is below 0.5: AUD-LATCOST-L (2027-H1 entries), REP-D3SE-XV-L (January xvenue tape), TRT-TFSESS-L (January-February TradFi bars). JANREP's four ids are later reads by construction |
| RB-1 | Each run refuses to start until its D-P output exists with every check passed |
| SC-1 | None is a trading claim: `tier3a_eligible: false`, `tier3a: false`. MON-AS1-DELAY is an execution-cost monetisation, still not a trade |
| AC-1 | This file was committed on a fetched base with one captured BASE, a push without force and compare-and-swap on local main |
| Exhausted list | Cross-venue spike trades (E10), premia as direction predictors, incremental conditioners for funding / vol / spread, funding-settlement clocks, option-implied inputs for TradFi sigma and characteristics beyond TAILX-1's own history were screened out (EXH) |
| Principle 1 (LLM never backtested) | No candidate scores an LLM decision. D-AS1-FREQ counts decision timestamps only |

## 2. Data inventory (what these candidates read; nothing new is downloaded)

| dataset | location | verified today | consequence |
|---|---|---|---|
| TradFi 1h / 4h bars | lake bars bybit last 1h / 4h, mark 1h (from 11-04), index 1h (14 TradFi) | last 1h 37 symbols (14 before 07-01); last 4h 37 symbols, 20,537 bars | SESSIG, AUD-TFSIG-SESS-L. IS (Mar-Jun) has 14 symbols, fewer after the 30-day burn-in (TFRISK: 9) |
| flow_3s / flow_1m | lake (Dec) and data/archive/flow_3s (Nov) | flow_1m 239 linear symbols, 51 dates | EXECCOST. One day at a time |
| COSTAUD tables | data/research/costaud/meas/full (peg, peg4h, stop, stop_mid, taker), c3 (52 days) | present | COSTSESS (no flow_3s), MEC-AS1-PEGFILL and MON-AS1-DELAY (peg rows joined to AS1 events) |
| MICROREP outputs | data/research/microrep (xv_events, xv_minutes, as1_linear, as1_spot, tiers) | present | MEC-RV4-LEG, REP-D3SE-XV, MEC-AS1-DECAY's event list |
| xvenue journal | data/journal/xvenue (44 days, 11 coins x 8 venues, 1 minute) | present to 12-29 | MEC-RV4-LEG, REP-D3SE-XV, TRT-RV4HL-L (needs January files) |
| Desk snapshot archive | research/desk/<date>/<HHMM>/xs.json (untracked local archive since 12-06) | 792 files | TRT-BASISCTR, TRT-BASISSD-L (needs January snapshots) |
| WS16 trend trades | data/research/pktaud/er_trades.parquet | 4,941 trades | OSA-ERFUND-FC, AUD-LATCOST's entry list |
| Funding | lake funding (92 symbols, 2020-03 .. 2026-12) | rate and time; interval from instruments | OSA-ERFUND-FC, AUD-ER-FUND-L, D-FUND-BASE |
| Gates replay | D3X code and data/research/d3x | present | REP-D3SE-XV |
| Sessions | data/sessions/S2026* (192 session as_of times) | present | AUD-PEGT's real posting times, D-AS1-FREQ |
| Live journal | data/journal/live (mainnet) | 14 entries, 13 stop exits, 108,145 closing lines | D-LIVE-FILLDUP, D-TF-FEE only |

## 3. Method

- **Generation.**
  1. For each of today's survivors (H-AS1 venue-wide, H-RV4 on six venues, TRT-BASISSD, TRT-RV4HL, AUD-SIG-TFSESS, MEC-LQPX / REP-LQPX-TF, AUD-ER-FUND's IS support, SIGAUD's persistent vol-of-vol): who pays it, at which horizon, and which number the desk would change if we knew the payment.
  2. For each supported id resting on one Nov-Dec regime or with a holdout at the margin: which January or 2027-H1 sample would replicate it, and what must be registered before that data exists.
  3. For each earlier candidate never launched (IDEATION-10 section 5): has today changed its decision value or its data?
  4. For every journal the pilot listed: is there a count nobody has checked?
- **Screens, in order:** a live or desk decision uses the answer; novelty against the registry, the ledger, PIPELINE and rounds 1-10; the exhausted list; a measurable truth on disk; power; look-ahead; then prior and EIV.
- **Prior:** min(analyst / 3, v3 kind cap). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-10.
- **Statistics (house rules):** log returns, sigma-scaled; first passage on bar extremes with the proxy rule above; variance ratios as floored log ratios; Wilson bands for rates; symbol-day, coin-day or week clusters; two segments split at 2026-07-01 where the data allow, otherwise Part A / Part B on post-cutoff data (one regime, disclosed); Holm within a candidate's arms; Sidak at `ledger.n_trials(family)` as the harsh reading; TOST for null claims at margins fixed here; MDE = 2.49 x SE.
- **Where a number has an exact answer it is a D-check, not a hypothesis.** Arithmetic on published numbers, which code books funding, journal line counts and bar equalities are exact.

## 4. Today's survivors, and what each one costs or changes, laid out

**H-AS1's markout against our fees** (published markouts in bp in the OFI direction, Part A / Part B; fees from config/fees.yaml; no data read for this table):

| book | 30 s | 60 s | 300 s | taker round trip | maker in, taker out | can a trade keep it? |
|---|---|---|---|---|---|---|
| crypto Tier-A perps | 0.44 / 0.44 | 0.38 / 0.44 | - | 2 x (5.5 + 2.0) = 15.0 | 2.0 + 7.5 = 9.5 | no |
| crypto mid tier | 0.54 / 0.31 | 0.56 / 0.40 | 0.72 / -0.25 | 15.0 | 9.5 | no |
| crypto illiquid | 0.84 / 0.47 | - | 0.82 / 0.29 | 15.0 | 9.5 | no |
| Bybit spot | 0.38 / 0.42 | 0.38 / 0.46 | 0.35 / 0.36 | spot fees are not in fees.yaml (higher than perps) | | no |
| TradFi stock / ETF | 0.42 / 0.24 | 0.46 / 0.24 (all TradFi) | 0.54 / 0.20 (all TradFi) | 2 x (2.75 + 2.0) = 9.5 | 0.0 + 4.75 = 4.75 | no |

- At no published horizon does the markout reach one tenth of a one-way taker cost. A maker who posts in the OFI direction after the candle is filled mostly when the continuation fails (conditional adverse selection), so the gross markout is not even available to a maker.
- **Who pays it:** the passive side resting against the flow. Our trend entries are touch pegs resting up to 15 minutes (trend_sleeves.py:394-395), so we are that side whenever an extreme candle runs against a resting peg. Against the E[R] peg-slip budgets (2.0 / 3.5 / 4.5 bp by tier) the markout is 10-20 %, material only if fills concentrate after adverse candles. That concentration is the measurable payment (MEC-AS1-PEGFILL); its frequency is D-AS1-FREQ; avoiding it is MON-AS1-DELAY.

**The other survivors:**

| survivor | who pays / what it changes | candidate / check |
|---|---|---|
| AUD-SIG-TFSESS (cash 2.05-2.50x, weekend 0.26-0.35x) | TradFi stops: a k-sigma stop is ~0.7k sigma in cash hours, ~2k on weekends; outcome size unmeasured | AUD-TFSTOP-HIT, AUD-TFSTOP-SESS, AUD-SIG-TF4H, TRT-TFSESS, MEC-TFWKND-GAP, AUD-TFSIG-SESS-L |
| H-RV4 on six venues, closure 0.76 in 60 min | a Bybit entry during a spike pays the Bybit leg's share of the closure (median excursion 8.4-8.9 bp) | MEC-RV4-LEG; TRT-RV4HL-L |
| TRT-BASISSD (rho 0.90) and the per-coin flag (queue 4) | the per-coin flag needs a persistent centre as well as a persistent scale | TRT-BASISCTR; TRT-BASISSD-L; D-XS-BASISPRINT |
| AUD-ER-FUND (IS 0.050 R supports; HO 0.0185 R, 0.0015 under the margin) | the user's funding-term decision hinges on the holdout; how to forecast it per trade if adopted | AUD-ER-FUND-L, OSA-ERFUND-FC, D-FUND-BASE, D-V1C-FWDFUND |
| REP-LQPX-TF / MEC-LQPX (prints are bankruptcy prices, offset ~ MMR) | labels done (desk); per-symbol margins are LQFOLLOW's (running); our own positions sit at leverage 10, liquidation >= 9 % away | none new (section 5: LOW / CLOSED) |
| SIGAUD's persistent vol-of-vol (post hoc) | a per-coin stop allowance would need a fresh-sample re-test at 0.03 | below the cut (section 10) |

## 5. Screening results

- **D (11 raw ideas).** Section 7.
- **DUP (12):**
  - a per-tier peg-slip term after adverse OFI (MICROREP decision, waits for REP-AS1-MID-L 2027-02-03);
  - spot-leg cost reads pricing AS1 (MICROREP desk decision; REP-COST-SPOT);
  - TradFi slippage per symbol and fees.yaml's unmeasured TradFi slippage_bps 2.0 (COSTAUD, queue 5);
  - a session-aware own-liquidation term for TradFi (REP-WS05-10-TF-L, 2027-03-08);
  - per-symbol bankruptcy offset as the per-symbol margin (LQFOLLOW, running);
  - the US-open stop tail (MEC-TFOPEN-SLIP: no later read; a January MSTAPE extraction is the user's call);
  - a per-coin trend funding term (TRT-TRENDFUND contradicts);
  - the v3 q90 band in January (AUD-XSV3-Q90-L);
  - per-coin adverse selection as a trait (MICRO, L2-MKH; COSTTRT's per-coin peg slip rho 0.91);
  - the TradFi stop trigger, mark vs last (queue 9; MEC-MARKTRADFI; MARKSTOP: keep MarkPrice);
  - the D2 window after +30 min (D2GATE, running);
  - young-coin sigma shrinkage in 2027 (AUD-SIG-YOUNG-L, blocked on a BY1H refresh).
- **LOW (12):** a taker monetisation of AS1 (section 4: 15 bp against 0.84 bp; D-AS1-BE writes the arithmetic down); a false-alarm rate for the basis flag (no outcome defines a true alarm); one common per-coin dispersion factor across basis sd, mark / last gap and xvenue spikes (MARKSTOP keeps MarkPrice, alerts have no reader); reconstructing the trigger mark from bankruptcy prints (LQFOLLOW owns margins; no decision); the tape card's liquidation USD at bankruptcy prices (about 0.5 % low); insurance-fund P&L from the offsets; the xvenue 'leader' score (D-XV-CONS: no consumer); xvenue spikes against liquidation clusters (alerts unread); SCALE-3 depth recovery half-life (re-screened: no execution rule waits on depth); a TradFi re-fit of the EWMA lambda (second order beside the session factor; TW-1); a per-coin share of baseline funding (TRT-TRENDFUND); a per-symbol AS1 trait on TradFi (per-coin peg slip already persists).
- **VAR (14):** the TradFi zero-maker-fee arm (MON-AS1-DELAY); per-coin persistence of the Bybit-leg share and the R cost of a spike-time entry (MEC-RV4-LEG); the 24h first-passage window (AUD-TFSTOP-HIT); commodity cash hours in 2027 (AUD-TFSIG-SESS-L); exit-side latency of signal exits (AUD-LATCOST); AS1 as a share of the half-spread per tier (MEC-AS1-PEGFILL); crypto Asia vs US hours (COST-SESS); REP-RV4-XV7 in January and tick-bound coins (TRT-RV4HL-L); per-symbol weekend ratios (TRT-TFSESS); NYSE holidays as reopen days (MEC-TFWKND-GAP); RV4 closure on flow_1m (MEC-AS1-1M); the session sigma on commodities (AUD-TFSTOP-SESS).
- **EXH (6):** cross-venue spike convergence as a trade (E10); the Bybit-vs-consensus premium as a direction predictor beyond the spike window (premia as predictors); TAILX-2 characteristics beyond TAILX-1's own history (re-screened; incremental, 0.02); basis or OI as funding-forecast conditioners (incremental); funding-settlement timing of trend entries and exits (E1); DVOL or VIX inputs to a TradFi session sigma (incremental).
- **POW (5):** TICK-1 tick-size cuts (re-screened: 9 events on recorded symbols); AS1 on our own live maker fills (14 entries); TAILX-5 futures tail persistence (re-screened: annual origins, and the futures sleeve is not live); D2 on TradFi (4 releases with flow; D-TF-D2: never bound a TradFi entry); live funding against journal R (14 trades).
- **DATA (5):** NEWL-1 new-listing spread decay (re-screened: 0 of 57 new crypto listings recorded; a collector subscription change, section 9); single-stock earnings risk for TradFi stops (no earnings calendar on disk); sub-hour TradFi first passage on the mark (no 1m mark klines); TradFi trend funding (TradFi funding is not in the lake funding table); cross-venue closure on TradFi (the cTrader QUOTE recorder is stopped).
- **CLOSED (3):** our own liquidation price against our stops (risk.yaml leverage 10 capped at the symbol maximum: liquidation sits at least about 9 % away before margin, beyond any 4-sigma stop; read from code, no data); AUD-D3FS (re-screened: stale-flow fail-safe hours fell to 0.24 % of symbol-hours after the 11-27 build, INFRAUD, so the gate's fail-safe cost has no forward decision); the never-launched list itself (all ten re-screened: COST-SESS, AUD-PEGT, AUD-LATCOST, REP-D3SE-XV kept; NEWL-1 DATA, TICK-1 and TAILX-5 POW, TAILX-2 EXH, SCALE-3 LOW, AUD-D3FS closed).
- **CUT (1 raw idea, two ids):** TRT-VOV-BN (vol-of-vol persistence on 180 Binance perps) and AUD-STOP-VOV (vol-of-vol against excess 4h stop-outs): both re-test SIGAUD's post hoc diagnostic, cap 0.03 (section 10).

## 6. Full specifications, top 20 (ranked by EIV)

| rank | id | programme | kind | prior | V | F | L | EIV | judged power |
|---|---|---|---|---|---|---|---|---|---|
| 1 | AUD-TFSTOP-HIT | SESSIG | desk audit | 0.250 | 2 | 0.85 | 1.5 | 0.455 | 0.85 |
| 2 | AUD-TFSIG-SESS-L | JANREP | own structural vs alternative (HO power stated) | 0.200 | 2.5 | 0.7 | 1.5 | 0.380 | 0.80 |
| 3 | AUD-TFSTOP-SESS | SESSIG | own structural vs alternative (HO power stated) | 0.200 | 2 | 0.8 | 1.5 | 0.350 | 0.80 |
| 4 | AUD-SIG-TF4H | SESSIG | desk audit | 0.183 | 2 | 0.8 | 1.5 | 0.323 | 0.60 |
| 5 | AUD-ER-FUND-L | JANREP | desk audit (later read) | 0.133 | 2.5 | 0.7 | 1.5 | 0.263 | 0.50 |
| 6 | MEC-AS1-PEGFILL | EXECCOST | mechanical | 0.100 | 2.5 | 0.75 | 2 | 0.228 | 0.60 |
| 7 | COST-SESS | COSTSESS | per-asset trait (re-screened) | 0.150 | 1.5 | 0.9 | 1 | 0.222 | 0.70 |
| 8 | TRT-BASISCTR | XVBASIS | per-asset trait | 0.150 | 1.5 | 0.9 | 1 | 0.222 | 0.80 |
| 9 | AUD-LATCOST | TRENDCOST | mechanical (re-screened) | 0.100 | 2 | 0.9 | 1.5 | 0.210 | 0.80 IS / 0.30 HO |
| 10 | MEC-RV4-LEG | XVBASIS | mechanical | 0.100 | 2 | 0.85 | 1.5 | 0.200 | 0.80 |
| 11 | TRT-TFSESS | SESSIG | per-asset trait | 0.150 | 1.5 | 0.8 | 1 | 0.200 | 0.50 |
| 12 | OSA-ERFUND-FC | TRENDCOST | own structural vs alternative | 0.100 | 2 | 0.85 | 1 | 0.190 | 0.60 |
| 13 | AUD-PEGT | COSTSESS | mechanical (re-screened) | 0.100 | 2 | 0.85 | 1 | 0.190 | 0.60 |
| 14 | REP-D3SE-XV | XVBASIS | replication (re-screened) | 0.150 | 1.5 | 0.7 | 1 | 0.177 | 0.40 |
| 15 | MEC-AS1-1M | EXECCOST | mechanical | 0.100 | 1.5 | 0.9 | 1.5 | 0.165 | 0.90 |
| 16 | TRT-BASISSD-L | JANREP | replication (later read) | 0.200 | 1 | 0.7 | 1 | 0.160 | 0.70 |
| 17 | TRT-RV4HL-L | JANREP | replication (later read) | 0.200 | 1 | 0.7 | 1 | 0.160 | 0.60 |
| 18 | MEC-AS1-DECAY | EXECCOST | mechanical | 0.100 | 1.5 | 0.85 | 1.5 | 0.158 | 0.80 |
| 19 | MEC-TFWKND-GAP | SESSIG | mechanical | 0.100 | 1.5 | 0.85 | 1 | 0.147 | 0.60 |
| 20 | MON-AS1-DELAY | EXECCOST | monetisation | 0.030 | 2 | 0.75 | 1.5 | 0.075 | 0.60 |

Families are registry `family` labels mapped to research/ledger/trials.yaml by its regexes: DESKAUD and TRAIT -> FORECAST; the H-AS1 children take MM (H-AS1's family); the H-RV4 children and xv_gap -> RV; execution costs -> TREND_OVERLAY (as COSTREP); jumps -> FORECAST.

---

### 1. AUD-TFSTOP-HIT (SESSIG primary): how much more often is a TradFi stop placed in cash hours hit?

- **Claim.** For stock and ETF perps, a stop at k = 3 house sigma over the holding window (3 x sigma_1h x sqrt 4, sigma known at the origin) placed at a US cash-hour origin is hit within 4 hours at least 5 percentage points more often than the same stop placed at an origin drawn from all hours.
- **H0 / H1.** hit-rate difference (cash origins minus all origins) <= 2 pp / >= 5 pp with a one-sided 95 % lower bound above 2 pp, in both segments.
- **Comparator.** The live TradFi stop sigma (risk/sigma.py sigma_risk, robust_bc; D-TF-SIGFN reproduced NVDA 1h 0.006463 and XAU 1h 0.002269); the engine sizes every stop with it and no session term (fees.rs and sigma.py have none). TFRISK's ratios say the effective k in cash hours is about 3 / sqrt 2.05 = 2.1.
- **Data.** Lake last 1h bars of the stock / ETF perps (IS 2026-03-09 .. 06-30, the symbols past the 30-day burn-in; HO 07-01 .. 12-28, up to 30); mark 1h bars where they exist (11-04 onward: first passage on mark, the live trigger; proxy rule in section 1). Origins at every bar open; both sides (long stop below, short stop above).
- **Statistic.** H = 1 if the bar extreme of any of the next 4 bars crosses the stop. Rates per origin-session class from session_of. Arms: k = 2 and 4; a 24h window (VAR: 6.5 cash hours sit in almost every weekday 24h window, so the gap may wash out, and that null is itself the decision); weekend origins (expected below the all-hours rate); commodities (separate arm).
- **Test.** Symbol-day cluster bootstrap of the difference (2,000); analytic companion: linear probability model on session dummies with symbol-day clustered SEs. Per-symbol rates reported.
- **Segments.** llm_in_sample 2026-03-09 .. 06-30 / clean_holdout 07-01 .. 12-28.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.75 (the variance ratio implies it; the open part is its size at the 4h window and with fat tails) -> **0.25** (cap 0.30). Informed by TFRISK, disclosed.
- **MDE.** HO about 30 symbols x 120 cash days x 6.5 origins, effective clusters about 1,500 symbol-days: SE of the difference about 0.6 pp, MDE about 1.5 pp. IS 9 symbols x about 30 days: SE about 2 pp (power about 0.6 at 5 pp).
- **Cost break-even.** A stopped trade costs 1 R plus the stop slip; 5 pp more stop-outs at k = 3 is about 0.05 R per cash-hour entry, more than the 0.02 R materiality used for E[R].
- **Decision changed.** Sizes the user's pending session-factor decision (TFRISK) in stop-outs and R. If the 24h arm is null, the factor matters only for intraday holds.
- **Null teaches.** The variance mismatch does not reach stop outcomes at the 4h window (the robust EWMA catches up within the session).

### 2. AUD-TFSIG-SESS-L (JANREP primary): does a frozen session sigma beat the house sigma on January-February 2027?

- **Claim.** On TradFi stock / ETF 1h bars of 2027-01-01 .. 02-28, sigma_s = sigma_house x sqrt(f_session), with f frozen now at TFRISK's HO ratios (cash 2.05, extended 0.86, closed weekday 0.63, weekend 0.26), has a lower QLIKE than the house sigma and a calibrated cash-hour variance ratio.
- **H0 / H1.** mean QLIKE(house) - QLIKE(session) <= 0 / > 0.05 nats per bar with a one-sided 95 % lower bound above 0, and the cash-hour realised / sigma_s^2 log ratio inside [ln 0.8, ln 1.25].
- **Comparator.** The house sigma as in force at the read (sigma_risk robust_bc; the premise pins its hash now and the read reports any later version).
- **Data.** Lake last 1h bars written by the updater (feed passive); sessions from session_of (January holidays: 01-01, 01-19 MLK; February 02-16).
- **Test.** Diebold-Mariano on per-bar QLIKE differences with symbol-day clustering; Holm with the calibration condition. Commodity arm with commodity HO factors (VAR).
- **Segments.** clean_holdout (new data); read on or after 2027-03-02 (with AUD-CORR-TF-L).
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.70 (the session pattern held IS and HO) -> 0.233, capped at **0.20** (own structural vs alternative, HO power about 0.8 stated: about 30 symbols x 40 cash days).
- **MDE.** QLIKE difference SE about 0.015 nats per bar at 1,200 symbol-days; MDE about 0.04.
- **Cost break-even.** n/a (risk parameter).
- **Decision changed.** An out-of-sample confirmation for adopting the session factor (user; risk engine). Registered before January exists, so its read is the cleanest evidence the desk can get.
- **Null teaches.** The session pattern was a 2026 property or the house sigma adapted.

### 3. AUD-TFSTOP-SESS (SESSIG): would a cash-session sigma have changed past TradFi stop outcomes?

- **Claim.** With the session-scaled sigma (factors cross-fitted: TFRISK's IS ratios applied to HO origins, HO ratios to IS origins), the 4h hit rate of a k = 3 stop at cash-hour origins is within 2 pp of the all-hours rate, while under the house sigma it is not (AUD-TFSTOP-HIT's gap shrinks by at least half).
- **H0 / H1.** gap_session / gap_house >= 0.5 / < 0.5 with a one-sided 95 % upper bound below 0.5, in both segments; equivalence arm |gap_session| < 2 pp (TOST).
- **Comparator.** As AUD-TFSTOP-HIT; the alternative is the user's proposed factor (TFRISK section 5).
- **Data, statistic.** As AUD-TFSTOP-HIT, paired on the same origins. Arms: commodities with their own cross-fitted factors; the R cost per entry under each sigma (stops wider in cash, so fewer stop-outs but smaller size under fixed risk).
- **Test.** Paired symbol-day cluster bootstrap of the ratio; analytic companion: delta-method SE.
- **Segments.** llm_in_sample / clean_holdout as above (cross-fitted, so neither segment uses its own factors).
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.60 -> **0.20** (own structural vs alternative, HO power about 0.8 stated).
- **MDE.** As AUD-TFSTOP-HIT; the ratio's SE about 0.15 in HO.
- **Decision changed.** The concrete form of the factor (class ratios vs a cash-only sigma) and its R effect.
- **Null teaches.** The factor equalises variance but not first passage (intraday paths matter); a cash-session sigma estimated from cash bars would be the next alternative.

### 4. AUD-SIG-TF4H (SESSIG): is the 4h trend sigma also session-blind on TradFi?

- **Claim.** On stock / ETF perps, realised 4h variance in 4h bars that overlap the US cash session by at least 2 hours is at least 1.3x the house 4h sigma's variance, and in bars with no cash overlap at most 0.77x.
- **H0 / H1.** ln(mean r^2 / mean sigma_4h^2) <= ln 1.1 / lb95 > ln 1.1 and point >= ln 1.3 in both segments; the no-overlap arm Holm-adjusted with it.
- **Comparator.** The trend sleeves' 4h stop sigma (sigma_risk on 4h frames, the path the 12-04 TSLA intent should have used; D-TF-SIGFN found it NaN at the time because of the burn-in).
- **Data.** Lake last 4h bars (37 symbols) and, where lake 4h is missing, 4h bars aggregated from 1h (D-TF-4HBUILD decides whether that is exact). UTC 4h grid (00, 04, ... 20).
- **Test.** Symbol-day cluster bootstrap; clustered OLS on overlap dummies.
- **Segments.** llm_in_sample 2026-03-09 .. 06-30 / clean_holdout 07-01 .. 12-28.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.55 (the 4h grid dilutes the session contrast; burn-in shortens IS) -> **0.183**.
- **MDE.** HO about 30 symbols x 120 days x 2 overlap bars: SE of the log ratio about 0.08; power about 0.6 at ln 1.3.
- **Decision changed.** Whether the session factor must also enter the 4h trend stop sigma for TradFi, before the first TradFi trend position.
- **Null teaches.** The 4h grid averages the session out; only intraday (1h) stops need the factor.

### 5. AUD-ER-FUND-L (JANREP): does trend funding reach 0.02 R in 2027-H1?

- **Claim.** AUD-ER-FUND's frozen statistic (spec A and B pooled, settlements in (entry, exit] at the mark, side-signed, in net_r's R units) on WS16 trades entered 2027-01-01 .. 06-30 is at least 0.02 R per trade.
- **H0 / H1.** mean <= 0 / > 0 with p < 0.05 and mean >= 0.02 R (the registered rule unchanged); contradicts iff p(mean < 0.02) < 0.05.
- **Comparator.** trend_sleeves.py:304 (net_r without funding); PRIOR_NET_R 0.10 (:78).
- **Data.** Frozen trend code on lake 1h / 4h bars and lake funding written by the updater (feed passive); trades still open on 07-31 are censored at the read and reported.
- **Test.** Entry-week stationary bootstrap (mean block 4 weeks, 2,000), week-clustered OLS companion. Long-side arm.
- **Segments.** clean_holdout (new data); read on or after 2027-08-01.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.40 (HO 0.0185 R sat 0.0015 under the margin; the drag fell yearly) -> **0.133**.
- **MDE.** About 340 trades in 26 weeks (as HO): bootstrap SD about 0.009 R, MDE about 0.022 R; power about 0.5 at 0.03 R.
- **Decision changed.** Whether funding enters net_r / E[R] as a new version (user), with the holdout question settled on data nobody has seen.
- **Null teaches.** 2026-H2's calm funding persists; ex-funding R stays a fair label.

### 6. MEC-AS1-PEGFILL (EXECCOST primary): what does an adverse extreme candle cost a filled peg?

- **Claim.** COSTAUD's simulated touch-peg fills that occur within 30 s (10 candles) after an extreme OFI candle against the resting side (|OFI z| >= 2, H-AS1's frozen definition) have a 60 s post-fill markout at least 0.3 bp worse than other fills.
- **H0 / H1.** mean difference (adverse-candle fills minus others) >= -0.1 bp / <= -0.3 bp with a one-sided 95 % upper bound below -0.1 bp, in both parts.
- **Comparator.** The E[R] peg-slip budgets (2.0 / 3.5 / 4.5 bp, COSTAUD queue 5) and COSTAUD's peg rows (measure.py:207-232: fill strictly through the limit, 300-candle window).
- **Data.** data/research/costaud/meas/full/peg (decision rows and fill candle) joined to AS1 events from flow_3s (Nov archive, Dec lake), one day at a time; Universe L tiers. Markout from the 3 s mid at fill + 20 candles, in bp, positive = good for us.
- **Statistic.** Difference of means per tier and pooled; the share of fills that follow an adverse candle; the expected cost per average fill = share x difference. Arms: 30 s and 300 s markouts; OFI-supportive candles (expected better); AS1 as a share of the half-spread per tier (VAR).
- **Test.** Symbol-day cluster bootstrap; analytic companion: OLS of markout on the adverse indicator with symbol-day clustered SEs.
- **Segments.** Clean only; Part A 11-07 .. 12-02 / Part B 12-03 .. 12-28 (H-AS1's split).
- **Family.** MM (H-AS1's).
- **Prior.** Analyst 0.60 (fills cluster after adverse flow, which is how queue-safe fills arise) -> capped **0.10**.
- **MDE.** About 23 coins x 6 closes x 50 days x 3 offsets of peg rows; adverse-candle fills perhaps 5-10 % of fills (D-AS1-FREQ counts them): SE about 0.1 bp; power about 0.6 at 0.3 bp.
- **Cost break-even.** Material if share x difference >= 0.1 bp per average fill (5 % of the liquid budget) or >= 0.3 bp on affected fills.
- **Decision changed.** A measured (not inferred) per-tier peg-slip term after adverse OFI for E[R] (user, beside REP-AS1-MID-L); the input MON-AS1-DELAY needs.
- **Null teaches.** Queue-safe fills already absorb AS1 (the print through the limit happens after the continuation); no peg term needed.

### 7. COST-SESS (COSTSESS primary; re-screened from round 6): does per-symbol cost keep its rank across sessions?

- **Claim (round 6, kept).** Per-symbol taker slip ranks in Asia hours (00-08 UTC) equal those in US hours (13-21 UTC) for crypto, and cash vs off-hours ranks agree for TradFi, so one per-symbol override needs no session term.
- **H0 / H1.** Spearman < 0.5 or its bootstrap 10th percentile <= 0.3 / Spearman >= 0.5 with the 10th percentile above 0.3 (H-TRT-PEG's rule), crypto and TradFi arms (Holm), in both parts. New arm: the TradFi cash / off-hours level ratio of slip (reported; TFRISK's variance ratio predicts cash slip above off-hours on stop legs).
- **Comparator.** config/fees.yaml `symbols: {}`; crates/at-risk/src/fees.rs:90-101 (class or symbol, no session term).
- **Data.** data/research/costaud/meas/full/taker (symbol, t, tier, slip). No flow_3s read.
- **Test.** Spearman with a symbol bootstrap (2,000).
- **Segments.** Clean only; Part A November / Part B December.
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.60 -> capped **0.15**.
- **MDE.** Crypto about 100 symbols: SE about 0.08; TradFi 37: about 0.15. Judged power 0.7.
- **Decision changed.** Whether queue 5's per-symbol override table needs a session column (TradFi especially).
- **Null teaches.** Costs rank differently by session: a symbol x session (or tier x session) table.

### 8. TRT-BASISCTR (XVBASIS): is each coin's basis centre persistent?

- **Claim.** The per-token median printed basis (xs.json basis_bp, mark / index) in Part A predicts Part B's, beyond turnover: partial Spearman >= 0.5.
- **H0 / H1.** partial rho < 0.3 or its 90 % lower bound <= 0.3 / partial rho >= 0.5 with lb90 > 0.3 (TRT-BASISSD's rule).
- **Comparator.** xs.py:55 / :382 (flat 25 bp flag around 0); the queue-4 proposal |basis - centre_i| / sd_i >= k needs a persistent centre_i as well as TRT-BASISSD's persistent sd_i.
- **Data.** The desk snapshot archive (TRT-BASISSD's reader and first-seen rule; 37 tokens; A 249 / B 535 snapshots), D-XS-BASISPRINT first.
- **Test.** Partial Spearman with turnover control; token permutation p (10,000); Fisher band.
- **Segments.** Clean only; TRT-BASISSD's split.
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.55 (premium centres follow the funding baseline and each coin's spot venue mix) -> capped **0.15**.
- **MDE.** 37 tokens: SE of rho about 0.13; power about 0.8 at 0.6.
- **Decision changed.** Centre the per-coin basis flag on a trailing per-coin median (pass) or on 0 (fail).
- **Null teaches.** The scale persists but the centre wanders: centre at a short rolling median.

### 9. AUD-LATCOST (TRENDCOST primary; re-screened from round 6): is the 38-90 minute entry lag free?

- **Claim (round 6, kept).** The mean signed log move from a trend signal's 4h close to the entry time, in the signal's direction and sigma_4h units, lies within +-0.02 sigma (TOST).
- **H0 / H1.** |mean| >= 0.02 sigma_4h / both TOST one-sided tests reject at 5 %, in both segments. Arms: +38 min (decision) and the next 1h open (paper fill); new exit arm: signal exits executed at the next session (VAR).
- **Comparator.** decision.py:64 (SLOT_HOURS), :926 (entry at the last completed 1h close at as_of); exec_intents.rs:105-108 (paper fill at the next open).
- **Data.** Lake 1h / 4h bars 2021-2026, Universe L; spec A / spec B entries from frozen trend code (er_trades as the entry list where it matches).
- **Test.** TOST with day-clustered SEs.
- **Segments.** llm_in_sample 2021-07 .. 2026-06 / clean_holdout 2026-07 .. 12; **IP-1 later read AUD-LATCOST-L** (2027-H1 entries, read on or after 2027-07-15): HO SE about 0.035 is underpowered.
- **Family.** execution -> TREND_OVERLAY.
- **Prior.** Analyst 0.60 -> capped **0.10**.
- **MDE.** IS about 4,000 entries, SE about 0.01 (TOST passes if |true mean| < 0.004); HO about 300 entries, SE 0.035.
- **Cost break-even.** 0.02 sigma_4h is about 0.02 R at a 1-sigma-per-R scale: the E[R] materiality.
- **Decision changed.** Keep the :09 / :39 cycle (pass) or move trend entries to the close (fail).
- **Null teaches.** Latency has a measurable cost or benefit: re-time the sessions.

### 10. MEC-RV4-LEG (XVBASIS primary): when a cross-venue gap closes, how much of it is Bybit's price moving?

- **Claim.** Over the 60 minutes after an H-RV4 / REP-RV4-XV7 spike, the Bybit perp mid moves toward the other venue by a mean of at least 2 bp (the Bybit leg's closure), pooled over the six venues.
- **H0 / H1.** mean C_by = -sign(e0) x 1e4 ln(mid_by,t+60 / mid_by,t) <= 1 bp / >= 2 bp with lb95 > 1 bp, in both parts. Reported beside it: the Bybit share S = sum C_by / sum (C_by + C_v) over spikes with closure > 2 bp; per venue (Holm over six); 5 / 15 / 60 min; Bybit-rich vs Bybit-cheap spikes; per-coin persistence of S (VAR); the R cost of a spike-time entry at a 1h sigma (VAR).
- **Comparator.** REP-RV4-XV7's frozen spike rule and events (data/research/microrep/xv_events, closure 0.765 / 0.764); the desk's entry rule (pegs at the touch with no cross-venue check).
- **Data.** xv_events and xv_minutes (1-minute mids, Bybit perp 'by' and bn, bs, cb, db, hl, ok, up).
- **Test.** Coin-day cluster bootstrap; analytic companion: OLS on a constant with coin-day clustered SEs.
- **Segments.** Clean only; REP-RV4-XV7's split.
- **Family.** RV (H-RV4's).
- **Prior.** Analyst 0.45 (Bybit is a large venue; against Upbit and Coinbase it should lead, against OKX or Binance it may lag) -> capped **0.10**.
- **MDE.** 5,709 / 9,617 spikes; C_by sd about 10 bp, coin-day design effect about 5: SE about 0.3 bp; power about 0.8 at 2 bp.
- **Cost break-even.** 2 bp is the liquid-tier peg-slip budget: a Bybit leg closing that much makes a spike-time entry cost a full budget.
- **Decision changed.** A desk rule not to chase when Bybit is rich against the other venues (or a per-venue note), and which venue's divergence matters.
- **Null teaches.** Bybit leads; the other venue closes the gap; no entry check needed.
- **Boundary.** Not a trade (E10) and not a direction predictor beyond the spike window: the claim is a cost attribution inside a frozen 60-minute event window.

### 11. TRT-TFSESS (SESSIG): is each TradFi symbol's cash-hour ratio its own?

- **Claim.** A stock / ETF perp's cash-hour variance ratio (realised / house) in Part A predicts its ratio in Part B: Spearman >= 0.5.
- **H0 / H1.** rho < 0.3 or lb90 <= 0.3 / rho >= 0.5 with lb90 > 0.3. Arms: the weekend ratio (VAR); IS -> HO on the 9 symbols with both (reported).
- **Comparator.** The class factors proposed by TFRISK (one ratio per class).
- **Data.** Lake last 1h bars; HO stock / ETF perps with >= 15 cash days per part (about 30).
- **Test.** Spearman with a symbol bootstrap; Fisher band.
- **Segments.** Clean only; Part A 11-05 .. 12-01 / Part B 12-02 .. 12-28; **IP-1 later read TRT-TFSESS-L** (Jan-Feb 2027 vs Nov-Dec, read on or after 2027-03-02).
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.50 (leveraged ETFs and single names should differ; a month is short) -> capped **0.15**.
- **MDE.** 30 symbols: SE about 0.17; power about 0.5 at 0.6.
- **Decision changed.** Per-symbol vs per-class session factors.
- **Null teaches.** One class factor suffices.

### 12. OSA-ERFUND-FC (TRENDCOST): if funding enters E[R], should it be a per-trade forecast or a flat per-side number?

- **Claim.** A per-trade funding forecast known at entry (side x the coin's trailing 7-day mean rate x the expected number of settlements over the sleeve's median hold, in the trade's own R denominator) predicts realised funding R better than a flat per-side term (trailing 12-month long and short means) by at least 10 % in mean absolute error.
- **H0 / H1.** MAE(flat) - MAE(forecast) <= 0 / >= 10 % of MAE(flat) with a one-sided 95 % lower bound above 0, in both segments. Arms: zero forecast; Huber loss; long side only.
- **Comparator.** AUD-ER-FUND's F_R (frozen, v1ccost.erfund) as the target; the user's options in V1CCOST section 4 (flat per side).
- **Data.** er_trades (4,941), lake funding (rate, time), instruments interval.
- **Test.** Diebold-Mariano on per-trade absolute-error differences, entry-week clustered.
- **Segments.** llm_in_sample entries < 2026-07-01 / clean_holdout >= 2026-07-01.
- **Family.** DESKAUD (FORECAST). It is an own-history forecast of funding paid (the target's own series), not 'X beyond Y'.
- **Prior.** Analyst 0.55 (funding persists, FUNDR-F1 survives; but a few long winners dominate) -> 0.183, capped at **0.10** (raised to 0.183 only if the premise states HO power >= 0.5).
- **MDE.** HO 344 trades: MAE ratio SE about 6 %; power about 0.6 at 15 %.
- **Decision changed.** The form of a funding term if the user adds one (per trade vs flat per side).
- **Null teaches.** Settlement noise and hold length dominate; a flat per-side term is enough.

### 13. AUD-PEGT (COSTSESS; re-screened from round 6): do peg costs measured at the 4h close hold at the real posting times?

- **Claim (round 6, kept).** At the actual decision times (9-39 minutes after the 4h close) the 15-minute peg fill rate is at least 3 points lower, or the cost at least 0.5 bp higher, than at the close.
- **H0 / H1.** fill-rate difference < 3 points and cost difference < 0.5 bp / either exceeds its bar (one-sided, Holm over two), paired by (symbol, 4h close), in both parts.
- **Comparator.** trend_sleeves.py:394-395 (stream peg window [4h close, +15 min)); D-PKT-2's recorded slot times (0h38, 4h33, 8h33, 12h26, 16h29, 20h30); the peg-slip budgets.
- **Data.** COSTAUD peg / peg4h rows and the c3 cache; data/sessions/S2026*/session.json as_of times; synthetic offsets +9 and +39 min at every 4h close.
- **Test.** Paired differences, symbol x day two-way clustered bootstrap.
- **Segments.** Clean only; Part A November / Part B December.
- **Family.** execution -> TREND_OVERLAY.
- **Prior.** Analyst 0.40 -> capped **0.10**.
- **MDE.** About 7,000 pairs: SE of the fill-rate difference about 0.4 points, cost about 0.1 bp. Judged power 0.6 (existence, not power, is the risk).
- **Decision changed.** Re-anchor the stream peg check and the peg-slip budget at the real posting time, or move trend sessions to close + 5 min.
- **Null teaches.** The 9-39 minute lag does not matter for pegs.

### 14. REP-D3SE-XV (XVBASIS; re-screened from round 6): does the Bybit-fed D3 gate flag jumps on other venues' prices?

- **Claim (round 6, kept).** Bins the live gate marks elevated (Bybit inputs) carry at least 1.543x baseline 5m Lee-Mykland jumps in Hyperliquid mids (primary) and OKX mids (arm).
- **H0 / H1.** R_el <= 1 / lb95 > 1 and R_el >= 1.543 in both parts.
- **Comparator.** gates.py:76-84, :543-553 (pool coins own state; ZEC / KAVA / SOPH / RARE via the BTC fallback); H-AUD-D3's 1.543 and D3X's supports on Binance.
- **Data.** xvenue journal 1-minute mids (hl in every line, ok in about 73 %); D3 replay states from D3X's code.
- **Test.** Pooled rate ratio with a day bootstrap; Mantel-Haenszel over coin x hour strata as the companion (TFRISK's form).
- **Segments.** Clean only; internal split by date; **IP-1 later read REP-D3SE-XV-L** (January tape, read on or after 2027-02-03).
- **Family.** jumps -> FORECAST.
- **Prior.** Analyst 0.45 (D3X replicated on Binance; AUD-D3-TFPX showed BTC's state carries information even on TradFi) -> **0.15**.
- **MDE.** 11 coins x 44 days, minute sampling: few jumps per part; judged power 0.4.
- **Decision changed.** Whether a server package on another venue can reuse the Bybit-fed gate (server deployment plan).
- **Null teaches.** The gate is venue-specific (it flags Bybit's own microstructure).

### 15. MEC-AS1-1M (EXECCOST): can flow_1m carry the AS1 cost after flow_3s is pruned?

- **Claim.** An AS1 markout computed from flow_1m (extreme 1-minute OFI candles, |z| >= 2 on the same trailing rule; markout to the next minute's mid) agrees with the 3 s measure: per symbol-day Spearman >= 0.6 and a pooled level ratio inside [0.5, 1.5].
- **H0 / H1.** rho < 0.4 or the ratio outside [0.33, 3] / rho >= 0.6 with lb95 > 0.4 and the ratio inside [0.5, 1.5], in both parts. RV4 closure on 1-minute Bybit perp / spot mids against the 3 s closure (VAR).
- **Comparator.** H-AS1's frozen 3 s statistic (MICROREP's as1 tables); COSTREP queue 10 (flow_3s pruned about 02-10; extraction or accept loss).
- **Data.** flow_1m (51 dates) and MICROREP's 3 s symbol-day tables.
- **Test.** Symbol-day Spearman with a day bootstrap; level ratio with symbol-day clusters.
- **Segments.** Clean only; Part A / Part B as H-AS1.
- **Family.** MM.
- **Prior.** Analyst 0.45 (a minute is twice the 30 s horizon; the effect is flat to 60 s on Tier-A) -> capped **0.10**.
- **MDE.** About 4,000 symbol-days: rho SE about 0.02; power 0.9.
- **Decision changed.** Whether later AS1 reads and cost refreshes after 02-10 may run on flow_1m (then no 3 s extraction is needed for them; queue 10, disk).
- **Null teaches.** The 3 s layer is irreplaceable for markouts: extract or lose them.

### 16. TRT-BASISSD-L (JANREP): does each coin's basis sd persist into January?

- **Claim.** TRT-BASISSD's frozen statistic with December 2026 as the base and January 2027 as the target: partial Spearman of per-token basis sd given turnover >= 0.5.
- **H0 / H1.** partial rho < 0.3 or lb90 <= 0.3 / rho >= 0.5 with lb90 > 0.3.
- **Comparator.** TRT-BASISSD (0.901 on Part A vs B, n 37).
- **Data.** The desk snapshot archive (local, untracked; first-seen rule) for 2027-01-01 .. 01-31.
- **Test.** As TRT-BASISSD (token permutation, Fisher band).
- **Segments.** clean_holdout (new data); read on or after 2027-02-03.
- **Family.** TRAIT (FORECAST).
- **Prior.** Analyst 0.75 -> capped **0.20** (replication of a survivor on a new sample).
- **MDE.** 37 tokens: SE about 0.12; power 0.7 at 0.6 (the month gap and a changing token list attenuate).
- **Decision changed.** Confirms the per-coin flag scale (queue 4) on data the desk had not seen when choosing k.
- **Null teaches.** The trait was a December regime property.

### 17. TRT-RV4HL-L (JANREP): does each pair's closure speed persist into January?

- **Claim.** TRT-RV4HL's frozen statistic with November-December 2026 as the base and January 2027 as the target: Spearman of pair closure speed >= 0.5; the REP-RV4-XV7 closure rule per venue in January as an arm (VAR).
- **H0 / H1.** rho < 0.3 or lb90 <= 0.3 / rho >= 0.5 with lb90 > 0.3. Tick-bound arm: pairs with tick / price above 1 bp (KAVA, RARE, SOPH) reported separately (D-XV-TICK).
- **Comparator.** TRT-RV4HL (0.819, 59 pairs; within venue 0.771).
- **Data.** xvenue journal January files (feed: the xvenue recorder; D-JAN-FEEDS).
- **Test.** As TRT-RV4HL.
- **Segments.** clean_holdout (new data); read on or after 2027-02-03.
- **Family.** RV.
- **Prior.** Analyst 0.70 -> capped **0.20**.
- **MDE.** 59 pairs: SE about 0.10; power 0.6 allowing for a shorter January window.
- **Decision changed.** Per-pair or per-venue alert windows for the xvenue tape (MICROREP desk item) on unseen data.
- **Null teaches.** Closure speed is a regime property; one window for all.

### 18. MEC-AS1-DECAY (EXECCOST): at which horizon does H-AS1 stop growing, and does it revert?

- **Claim.** On Tier-A perps the cumulative markout after an extreme OFI candle peaks by 120 s and is at most half its peak at 1,800 s (a transient cost, not permanent information).
- **H0 / H1.** M(1800) / M(peak) >= 0.75 / <= 0.5 with a one-sided 95 % upper bound below 0.75, in both parts; horizons 3, 30, 60, 120, 300, 600, 1,800 s. Arms: mid, illiquid, spot, TradFi stock / ETF.
- **Comparator.** H-AS1's frozen event definition; the published 30 / 60 / 300 s profile (mid tier Part B -0.25 bp at 300 s, descriptive).
- **Data.** flow_3s (Tier-A and the arm universes, MICROREP's tiers), one day at a time.
- **Test.** Symbol-day cluster bootstrap of the ratio; analytic companion: delta method.
- **Segments.** Clean only; Part A / Part B as H-AS1.
- **Family.** MM.
- **Prior.** Analyst 0.50 (microstructure impact after one-sided flow is usually partly transient; crypto trends may make it permanent) -> capped **0.10**.
- **MDE.** About 1.1 M Tier-A events; the 1,800 s markout's noise is about 6x the 30 s one: SE about 0.1 bp, ratio SE about 0.2; power about 0.8.
- **Decision changed.** The horizon any delay rule or peg term should use; whether the payment is a cost (transient) or information (permanent).
- **Null teaches.** AS1 is permanent price discovery: a maker on the wrong side loses it for good.

### 19. MEC-TFWKND-GAP (SESSIG): is the week's reopen hour the TradFi stop risk the weekend sigma hides?

- **Claim.** On stock / ETF perps the first hour of the week's extended session (Monday 04:00 ET) has realised variance at least 2x the house sigma's; on commodities, the Sunday 18:00 ET reopen hour.
- **H0 / H1.** ln(mean r^2 / mean sigma^2) in the reopen hour <= ln 1.2 / lb95 > ln 1.2 and point >= ln 2, in both segments. NYSE holidays as reopen days (VAR).
- **Comparator.** The house sigma after a weekend at 0.26-0.35x (TFRISK): a stop sized over the weekend is wide, then the reopen hour lands on it.
- **Data.** Lake last 1h bars; mark 1h bars from 11-04 for the trigger arm.
- **Test.** Week-cluster bootstrap; clustered OLS.
- **Segments.** llm_in_sample 2026-03-09 .. 06-30 / clean_holdout 07-01 .. 12-28.
- **Family.** DESKAUD (FORECAST).
- **Prior.** Analyst 0.50 -> capped **0.10**.
- **MDE.** HO about 25 weeks x 30 symbols, clustered by week: SE of the log ratio about 0.2; power about 0.6 at ln 2.
- **Decision changed.** A weekend-carry rule for TradFi positions (stop width or no new entries late Friday), beside the session factor.
- **Null teaches.** The reopen is priced by the perp over the weekend; no special hour.

### 20. MON-AS1-DELAY (EXECCOST): does waiting 30 s after an adverse extreme candle cut peg cost?

- **Claim.** Deferring a peg post by 30 s (10 candles) when the last candle before posting is an extreme OFI candle against the peg side, then posting at the touch, lowers COSTAUD's total peg cost (fill or chase) by at least 0.3 bp on the affected decisions, and is not worse overall.
- **H0 / H1.** mean saving on affected decisions <= 0 / >= 0.3 bp with lb95 > 0, and the all-decision mean saving >= 0, in both parts. Arm: TradFi stock / ETF books, where the maker fee is 0 (VAR).
- **Comparator.** The live peg-at-touch rule (no wait); COSTAUD's peg model.
- **Data.** As MEC-AS1-PEGFILL.
- **Test.** Paired difference on the same decisions, symbol-day cluster bootstrap.
- **Segments.** Clean only; Part A / Part B.
- **Family.** execution -> TREND_OVERLAY.
- **Prior.** Analyst 0.25 -> capped **0.03** (monetisation).
- **MDE.** Affected decisions perhaps 2-5 % of about 20,000: SE about 0.15 bp.
- **Decision changed.** A 30 s wait rule in the peg executor (desk / user; execution rule).
- **Null teaches.** The continuation is too small or too short to pay for the lost queue time.

## 7. Exact checks (no prior; registered as descriptive D-ids under DESKAUD)

| # | id | question | method | data | decides |
|---|---|---|---|---|---|
| 1 | **D-AS1-BE** | What survives of H-AS1's markout at our tier, per horizon and fee path? | arithmetic: published markouts (30 / 60 / 300 s, every book) against fees.yaml (crypto 2.0 / 5.5 / 2.0, TradFi 0.0 / 2.75 / 2.0) and COSTAUD's median half-spreads per tier | published numbers, fees.yaml, costaud meas | the brief's question; whether any monetisation beyond MON-AS1-DELAY is worth registering (section 4 expects none) |
| 2 | **D-AS1-FREQ** | How often does an extreme OFI candle against the side precede (a) a desk post and (b) a simulated peg fill? | count over the 192 session as_of times, live decision.jsonl (18) and COSTAUD peg rows, per tier | data/sessions, data/journal/live, costaud peg, flow_3s | EXECCOST materiality (premise) |
| 3 | **D-FUND-BASE** | How much of the holdout long-side funding paid is the fixed interest leg (0.01 % per 8h, interval-scaled)? | count of settlements at exactly the baseline among HO long trades and their share of F_R | er_trades, lake funding, instruments interval | whether a constant per-side term is exact rather than a forecast (TRENDCOST premise; V1CCOST user decision) |
| 4 | **D-V1C-FWDFUND** | Does the forward v1c' book (bookv1_fwd / forward_prime) book funding on WS16 legs, as the backtest streams do (exit day, entry-priced)? | read and replay 3 forward v1c' days against the BOOKX stream rows | bookv1/forward*.py, v1c.py, bookx/streams.py:151-156, stress.funding_paid | whether BOOKV1-Fb / Fc / FcP compare a no-funding forward with a with-funding backtest (user; frozen forward code) |
| 5 | **D-TF-4HBUILD** | Do lake 4h TradFi bars equal 4h aggregates of lake 1h bars where both exist? | count mismatches (OHLC, 1e-9 relative) per symbol | lake last 1h / 4h | SESSIG premise; the user's 4h backfill option for TradFi trend sigma (D-TF-SIGFN) |
| 6 | **D-TF-IDXWKND** | Do TradFi index and mark 1h bars move on weekends and NYSE holidays? | share of zero-range index / mark bars by session; mark vs last range on weekend hours | lake index 1h (14 TradFi), mark 1h (from 11-04) | whether a MarkPrice stop can trigger on a weekend (SESSIG premise; MEC-TFWKND-GAP's trigger arm) |
| 7 | **D-TF-FEE** | Do the live TSLA fills' fee rates equal fees.yaml's TradFi class (maker 0, taker 2.75 bp)? | compare fee_rate / exec_fee on the 6 TSLA fill lines | data/journal/live fill.jsonl | fees.yaml TradFi row (sizing) |
| 8 | **D-LIVE-FILLDUP** | Why does fill.jsonl hold 108,145 'CreateByClosing' lines on DOGE / SOL (12-13 .. 12-18) for a few positions, and which readers sum fill.jsonl? | distinct exec_id / order_id counts; grep readers (scorecard, liveness, journal tools) | data/journal/live, src/ai_trader | journal integrity; DCHK-6 (c) close-retry loop confirmation (user) |
| 9 | **D-XS-BASISPRINT** | Is the printed basis_bp equal to ln(mark / index) from the xvenue tape's Bybit fields at the snapshot minute? | replay on the overlapping coins and snapshots | xs.json archive, xvenue journal | whether TRT-BASISSD / TRT-BASISCTR measure the market or the printer (XVBASIS premise) |
| 10 | **D-XV-TICK** | Which xvenue pairs are tick-bound (tick / price above 1 bp) and what share of their spikes is under 2 ticks? | instruments tick size against median price; spike sizes from xv_events | instruments, microrep xv_events | TRT-RV4HL-L's tick arm; MICROREP's caveat on KAVA, RARE, SOPH |
| 11 | **D-JAN-FEEDS** | Are the feeds the later reads need still written, and does the disk floor stop any before its read? | last write and daily volume per feed (xs.json archive, xvenue journal, lake 1h TradFi bars, funding, flow_3s, flow_1m) against the free-disk projection | file timestamps, disk | JANREP premise; whether 12g (disk) must be decided before the reads |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, about 2-3 at a time)

**No job may run from 2026-12-30 20:30 UTC to 2027-01-01 02:00 UTC** (the BiG360 scanner window, queue 13). D2GATE and LQFOLLOW hold two light slots now.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **Exact-check block** (11 D-ids) | now, the free slot | light, `--mb 600 --threads 1`; under an hour | D-AS1-FREQ reads flow_3s only at the session minutes; D-LIVE-FILLDUP streams the journal |
| 2 | **JANREP** registration (premise D-JANREP-P: four parent reproductions + D-JAN-FEEDS; then the block and the ledger entries) | as soon as a slot frees, **and before 12-30 20:30 UTC** | light, `--mb 1000`; under an hour | Must be committed before any January data exists (2027-01-01 00:00 UTC). No statistic runs now; reads 2027-02-03 (TRT-BASISSD-L, TRT-RV4HL-L), 03-02 (AUD-TFSIG-SESS-L), 08-01 (AUD-ER-FUND-L) |
| 3 | **SESSIG** (D-SESSIG-P, then AUD-TFSTOP-HIT, AUD-TFSTOP-SESS, AUD-SIG-TF4H, TRT-TFSESS, MEC-TFWKND-GAP) | after item 1 (needs D-TF-4HBUILD, D-TF-IDXWKND) | light, `--mb 800`; 1-2 h | 1h / 4h bars only. Fits before the window |
| 4 | **COSTSESS** (D-COSTSESS-P, then COST-SESS, AUD-PEGT) | any free light slot before the window | light, `--mb 800`; about 1 h | COSTAUD tables and c3; no flow_3s |
| 5 | **TRENDCOST** (D-TRENDCOST-P, then AUD-LATCOST, OSA-ERFUND-FC) | after item 1 (D-V1C-FWDFUND, D-FUND-BASE) | light, `--mb 1000`; 1-2 h | 2021-2026 1h / 4h bars of Universe L per symbol; er_trades |
| 6 | **XVBASIS** (D-XVBASIS-P, then MEC-RV4-LEG, TRT-BASISCTR, REP-D3SE-XV) | any free light slot | light, `--mb 1200`; 2-3 h | MICROREP xv files (small); the D3 replay on 11 coins is the long part |
| 7 | **EXECCOST** (D-EXECCOST-P, then MEC-AS1-PEGFILL, MEC-AS1-DECAY, MEC-AS1-1M, MON-AS1-DELAY) | start by about 12-30 12:00 UTC, otherwise from 2027-01-01 02:00 UTC | light, `--mb 1200 --threads 1`; flow_3s one day at a time; 4-6 h | The longest. November flow_3s is in data/archive, December in the lake until the prune (about 02-10) |

Items 1-5 fit before the window with three slots. If D2GATE and LQFOLLOW are still running at 12-30 12:00 UTC, run EXECCOST after the window.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Disk path** (PIPELINE 12g: Hugging Face archive waiting for HF_TOKEN; 24.7 GB of flowmaintain undo copies in data/lake_backup) | frees 18-40 GB | every JANREP read and the IP-1 later reads here: they need January xs.json snapshots, xvenue files, TradFi bars and flow data kept on disk | **high**: the 20 GB floor arrives early January, before the 02-03 reads |
| 2 | **New listings in the flow collector** (a config change: subscribe new USDT perps on listing) | about 0.1-0.3 GB a month | NEWL-1 (spread decay after listing), STOPTAIL's young-coin tail on recorded books | medium |
| 3 | Bybit 1m mark and index klines for the TradFi perps (public REST, since listing) | about 50-100 MB | sub-hour TradFi first passage on the live trigger (AUD-TFSTOP-HIT at 1 minute); the weekend mark question at full resolution (D-TF-IDXWKND) | medium |
| 4 | A single-stock earnings calendar for the TradFi stock perps (public schedules, 2026-2027) | KB | earnings-day stop risk on TradFi (an event arm, cap 0.03) | low |
| 5 | Restart the read-only cTrader FIX QUOTE recorder (QUOTE session only; the user's process and credentials) | about 80 MB a day | cross-venue closure on TradFi (REP-RV4-TF-X-L), a tick-level truth for SESSIG's cash-hour moves | low |
| 6 | A BY1H refresh (2027) | a few hundred MB | AUD-SIG-YOUNG-L (blocked) and a fresh-sample vol-of-vol re-test (section 10) | low |
| 7 | TradFi funding history (Bybit public REST) | MB | TradFi trend funding drag (DATA in section 5) | low |

## 10. Below the cut (kept for later rounds)

- **TRT-VOV-BN** (cap 0.03, post hoc lead): SIGAUD's within-half sd of ln(RV / s^2) persists (0.50 / 0.38); re-test it on the 180 Binance perps (relx binance_klines_1m, 2021-2026) with the house function on 1h aggregates. Analyst 0.8, prior 0.03, EIV about 0.06.
- **AUD-STOP-VOV** (cap 0.03): whether a coin's vol-of-vol in half 1 predicts its excess 4h stop-out rate at 4 sigma in half 2. H-TAILX-1 vanished at 4h, so expect a null.
- A session-aware TradFi own-liquidation term (after REP-WS05-10-TF-L) and a cash-session sigma estimated from cash bars (after AUD-TFSTOP-SESS).
- A TradFi weekend-carry rule (only if MEC-TFWKND-GAP supports).
- NEWL-1 once the collector records new listings (section 9, item 2).

## 11. Caveats

- **One regime for the flow-based claims.** EXECCOST, XVBASIS and COSTSESS read November-December 2026, Christmas included. Parts are an internal split, not an LLM-cutoff holdout.
- **TradFi samples are small and young.** IS holds 9-14 stock / ETF symbols after the burn-in; several claims are carried by a handful of names. Each premise must report per-symbol counts.
- **Several candidates are consequences of known results.** AUD-TFSTOP-HIT follows from AUD-SIG-TFSESS; its prior is informed by it (disclosed). The value is the size in stop and R terms, and the 24h arm that may wash out.
- **The later reads depend on disk and feeds.** If the disk floor stops the xs.json archive, the xvenue recorder or the updater in January, JANREP's reads become data-failed. D-JAN-FEEDS and data gap 1 decide.
- **Judged powers are rough.** Each premise must replace them with a pilot SE of the same estimator over at least two days (MICROREP's lesson: a one-day pilot under-stated the SE by 2x).
- **The four re-screened candidates keep their round-6 claims and priors**; only their data notes and the arms flagged 'new' changed. Their earlier ids are reused so the registry stays traceable.
- **The exact checks were read from code and counts, not replayed.** The funding gap in the forward v1c' code and the closing-line loop are hypotheses for D-V1C-FWDFUND and D-LIVE-FILLDUP to confirm.

## 12. Raw idea index (89)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | first passage of TradFi stops by entry session | KEEP | AUD-TFSTOP-HIT |
| R02 | session sigma frozen now, read on Jan-Feb 2027 | KEEP | AUD-TFSIG-SESS-L |
| R03 | cross-fitted session sigma against past stop outcomes | KEEP | AUD-TFSTOP-SESS |
| R04 | the 4h trend sigma on TradFi by cash overlap | KEEP | AUD-SIG-TF4H |
| R05 | trend funding in 2027-H1 | KEEP | AUD-ER-FUND-L |
| R06 | conditional post-fill markout of pegs after adverse OFI | KEEP | MEC-AS1-PEGFILL |
| R07 | per-symbol cost ranks across sessions (round 6) | KEEP | COST-SESS |
| R08 | per-coin basis centre persistence | KEEP | TRT-BASISCTR |
| R09 | entry latency cost of trend trades (round 6) | KEEP | AUD-LATCOST |
| R10 | Bybit leg of cross-venue closure | KEEP | MEC-RV4-LEG |
| R11 | per-symbol TradFi session ratios | KEEP | TRT-TFSESS |
| R12 | per-trade funding forecast vs flat per side | KEEP | OSA-ERFUND-FC |
| R13 | peg at the real posting time (round 6) | KEEP | AUD-PEGT |
| R14 | D3 gate on Hyperliquid / OKX mids (round 6) | KEEP | REP-D3SE-XV |
| R15 | AS1 on flow_1m for the post-prune era | KEEP | MEC-AS1-1M |
| R16 | basis sd trait in January | KEEP | TRT-BASISSD-L |
| R17 | closure-speed trait in January | KEEP | TRT-RV4HL-L |
| R18 | AS1 decay horizon | KEEP | MEC-AS1-DECAY |
| R19 | the week reopen hour on TradFi | KEEP | MEC-TFWKND-GAP |
| R20 | 30 s wait after an adverse candle | KEEP | MON-AS1-DELAY |
| R21-R31 | AS1 break-even arithmetic; AS1 coincidence with posts and fills; baseline funding share; forward v1c' funding; 4h aggregation equality; weekend index / mark; live TradFi fee rates; closing-fill lines; printed basis replay; tick-bound pairs; January feeds | D | D-AS1-BE, D-AS1-FREQ, D-FUND-BASE, D-V1C-FWDFUND, D-TF-4HBUILD, D-TF-IDXWKND, D-TF-FEE, D-LIVE-FILLDUP, D-XS-BASISPRINT, D-XV-TICK, D-JAN-FEEDS |
| R32 | TradFi zero maker fee | VAR | MON-AS1-DELAY arm |
| R33 | per-coin Bybit-leg share | VAR | MEC-RV4-LEG arm |
| R34 | R cost of a spike-time entry | VAR | MEC-RV4-LEG arm |
| R35 | 24h first-passage window | VAR | AUD-TFSTOP-HIT arm |
| R36 | commodity cash hours in 2027 | VAR | AUD-TFSIG-SESS-L arm |
| R37 | exit-side latency | VAR | AUD-LATCOST arm |
| R38 | AS1 as a share of the half-spread | VAR | MEC-AS1-PEGFILL arm |
| R39 | crypto Asia vs US cost | VAR | COST-SESS arm |
| R40 | REP-RV4-XV7 in January | VAR | TRT-RV4HL-L arm |
| R41 | tick-bound pairs | VAR | TRT-RV4HL-L arm (D-XV-TICK) |
| R42 | per-symbol weekend ratios | VAR | TRT-TFSESS arm |
| R43 | NYSE holidays as reopen days | VAR | MEC-TFWKND-GAP arm |
| R44 | RV4 closure on flow_1m | VAR | MEC-AS1-1M arm |
| R45 | session sigma on commodities | VAR | AUD-TFSTOP-SESS arm |
| R46 | per-tier peg slip after adverse OFI | DUP | MICROREP decision; REP-AS1-MID-L |
| R47 | spot-leg cost reads | DUP | MICROREP desk item |
| R48 | TradFi slippage per symbol / fees.yaml 2.0 | DUP | COSTAUD; queue 5 |
| R49 | session-aware TradFi own-liquidation term | DUP | REP-WS05-10-TF-L |
| R50 | per-symbol bankruptcy offset | DUP | LQFOLLOW |
| R51 | US-open stop tail | DUP | MEC-TFOPEN-SLIP |
| R52 | per-coin trend funding | DUP | TRT-TRENDFUND |
| R53 | v3 band in January | DUP | AUD-XSV3-Q90-L |
| R54 | per-coin adverse selection | DUP | MICRO, L2-MKH, COSTTRT |
| R55 | TradFi mark vs last trigger | DUP | queue 9; MARKSTOP |
| R56 | D2 window past +30 | DUP | D2GATE |
| R57 | young-coin sigma in 2027 | DUP | AUD-SIG-YOUNG-L |
| R58 | AS1 taker monetisation | LOW | section 4; D-AS1-BE |
| R59 | basis flag false-alarm rate | LOW | no truth |
| R60 | one per-coin dispersion factor | LOW | no decision |
| R61 | trigger mark from bankruptcy prints | LOW | LQFOLLOW owns margins |
| R62 | tape liquidation USD at bankruptcy price | LOW | about 0.5 % |
| R63 | insurance-fund P&L | LOW | no decision |
| R64 | xvenue leader score | LOW | no consumer |
| R65 | xvenue spikes vs liquidation clusters | LOW | alerts unread |
| R66 | SCALE-3 depth recovery (round 2) | LOW | no execution rule |
| R67 | TradFi EWMA lambda re-fit | LOW | second order; TW-1 |
| R68 | per-coin baseline-funding share | LOW | TRT-TRENDFUND |
| R69 | per-symbol AS1 trait on TradFi | LOW | per-coin peg slip persists |
| R70 | cross-venue spike trade | EXH | E10 |
| R71 | Bybit premium as a direction predictor | EXH | premia as predictors |
| R72 | TAILX-2 characteristics (round 2) | EXH | incremental, 0.02 |
| R73 | basis / OI as funding conditioners | EXH | incremental |
| R74 | funding-settlement timing of trend trades | EXH | E1 |
| R75 | DVOL / VIX for TradFi session sigma | EXH | incremental |
| R76 | TICK-1 tick-size cuts (round 3) | POW | 9 events |
| R77 | AS1 on our live maker fills | POW | 14 entries |
| R78 | TAILX-5 futures tails (round 2) | POW | annual origins; sleeve not live |
| R79 | D2 on TradFi | POW | 4 releases; D-TF-D2 |
| R80 | live funding vs journal R | POW | 14 trades |
| R81 | NEWL-1 new-listing spread decay (round 3) | DATA | 0 / 57 listings recorded |
| R82 | earnings risk on stock perps | DATA | no calendar |
| R83 | sub-hour TradFi first passage on mark | DATA | no 1m mark klines |
| R84 | TradFi trend funding | DATA | no TradFi funding in the lake |
| R85 | cross-venue closure on TradFi | DATA | cTrader recorder stopped |
| R86 | our liquidation price vs our stops | CLOSED | leverage 10: >= ~9 % away |
| R87 | AUD-D3FS fail-safe hours (round 6) | CLOSED | stalls 0.24 % after 11-27 |
| R88 | the ten never-launched candidates as a list | CLOSED | all re-screened (section 5) |
| R89 | vol-of-vol re-tests (TRT-VOV-BN, AUD-STOP-VOV) | CUT | post hoc, 0.03 (section 10) |
