# IDEATION-15 2026-12-30d: the TradFi session factor and weekend carry on longer instruments, the book net of every measured cost, stops against liquidation on all trades, kill rules and drawdown thresholds on the futures sleeve, January later reads of the cost traits, and a total-calibrated funding cost (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the first round priced under charter v4. Section 7 lists 15 exact checks (D-ids) that need no prior. Most of this round's money questions are among them, because their answers are replays and simulations of declared rules with exact answers and no holdout (section 4).

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md (section 3a, the book-candidate tier);
  - research/reports/meta4_2026-12-30.md in full, and the charter v4 paragraph of research/PIPELINE.md at origin 6093a50;
  - research/reports/meta3_2026-12-29.md (exhausted list, reopen conditions, AC-1), and META / META2's exhausted directions as restated there;
  - research/PIPELINE.md at origin: queue 00-13, including the safety item 00 (margin mode), and the full 'Done recently' list through META4;
  - IDEATION-14 (research/ideation/2026-12-30c_candidates.md and _top20.csv, 9cedd84), whose format and columns this file follows;
  - every report dated 2026-12-29 and 2026-12-30. In detail, the programmes that finished after IDEATION-14: killmon, riskin, ideation14_dchecks, funddecay, stresscorr, vovrep, crysess, tflate, and bookfwd_premise. For the money questions: v1ccost, costaud, costtrt, execcost, stoptape, trendcost, pktaud, ideation12_dchecks, ideation13_dchecks, futpanel, trendhs, sessig and tfrisk;
  - research/hypotheses.yaml at origin 6093a50 (2,723 ids). Every id and programme name proposed below was checked against the registry and PIPELINE at 6093a50, and none collides.
- **Live and frozen code read (comparators).** sha256[:16] of the origin blobs:

  | file | hash | role |
  |---|---|---|
  | agent/trend_sleeves.py | 951081e7b938edbb | kill rules |
  | killmon/cohort.py | 1891e3a7b069525d | D-KILL-COHORT sequences |
  | killmon/k1oc.py | 8426f56601d77470 | K1 / K2 simulator |
  | riskin/liq.py | 47fe236345a2413e | D-LIQ-STOP |
  | riskin/bind.py | ca2b834e41452a7e | D-RISKCFG-BIND |
  | ideation14/book.py | 6c730e8881a49466 | D-DDP95, D-V1CP-DD |
  | bookv1/spec.py | 90ffa6e7fc2191cb | dd_p95, max_dd |
  | funddecay/run.py | 5df37ddae199d470 | phi refit |
  | desk/xs.py | 70fac5958ed0798e | decay_cost, rs flags |
  | sessig/run.py | 61ca912018999fc4 | TF4H, weekend reopen, stop hits |
  | tfrisk/stats.py | 09eb441218c19f44 | tfsess ratio |
  | tftrait/run.py | 4803a025523be039 | TRT-TFGAP |
  | crysess/run.py | ef27d91eb051a179 | TRT-USHRVAR-CRY |
  | stresscorr/run.py | 54edd7b9b1688664 | estimator comparison |
  | v1ccost/erfund.py | 04fe9a5ad523e108 | funding in R |
  | pktaud/ermeas.py | 63b9169b0039b5e7 | E[R] costs |
  | costtrt/stats.py | 6efc8eaa5d7113ca | per-symbol cost traits |
  | sweep/run.py | 6585cfb561df256f | sweep share |
  | risk/stop_posterior.py | 6d002aee85c28e78 | H-STOP1 cap |
  | config/risk.yaml | eaf6db4b90207623 | live limits |
  | crates/at-risk/src/live.rs | 7e6255bf1748e9a3 | decide_live |

  The working-tree copies of trend_sleeves.py and desk/xs.py carry CRLF endings; IDEATION-14's pins 8f942fc9... and bd307853... are those CRLF copies, and with the CR stripped they equal the origin blobs above. Nothing else differs.

  Data hashes: ES_F_1h 807b3dfea2d9be76, NQ_F_1h 0d36740d8a479e1b, IVV_1h 7e912ac80be03fe4, QQQ_1h 8a7459a6bc672e13, NVDA_1h d4788dd78637d919, TQQQ_1h 6c0aa91b01380b28, repl2b/fread_bn_origins 1fc231be0087c045, v1ccost/er_fund 05ab664f841576d7, pktaud/er_trades a2e15845e96b07b2, bookx/streams 54d7badbf0b34857, trendsr/daily_futures f94488a6fe82e4f0, trendsr/inst_net_V0 146c7d68c931feee, cotx/daily_close 8b725cd17e71bb16.
- **Light pilot.** Four scripts ran under the governor (`--mb 800 --slots light --threads 1 --name ideation15`), all rc 0, under 30 s each.
  - They returned schemas, row counts, date ranges, unit counts per declared block, symbols per year and hashes.
  - One conditioner was counted: BTC stress hours per year on Binance 1h (|r| at or above the trailing 2,160 h q90, H-AUD-CORR's definition).
  - No outcome of any candidate was computed: no variance ratio, gap, funding ratio, slippage, correlation, R, drawdown, stop distance or kill probability.
  - Two pilot errors, both fixed before any number was used. The first script compared epoch strings with date strings, so its 'starts before 2006' counts for the yahoo and allperp folders were wrong; the epochs were then read directly. The fourth script crashed once on a polars expression and was rerun. Section 2 has the numbers.
- **Seen before writing (disclosed):** every verdict in the reports above, in particular:
  - TradFi sessions: AUD-SIG-TFSESS (2.50x IS / 2.05x HO), AUD-SIG-TF4H (2.77x / 1.94x), AUD-TFSTOP-HIT (contradicts), SESSIG's post hoc pre-open stop finding, MEC-TFWKND-GAP (commodity Sunday reopen 11.1x / 12.5x, ruled arm), TRT-TFGAP (0.62; open bar |z| 2.30), TRT-TFPREMKT (0.48; pooled 0.80), TRT-TFCLOSE (inconclusive), and TFLATE's candidate 'no stop whose first 4 h span 09:30 ET';
  - funding: OSA-FPHI-REFIT (phi 0.40; the post hoc ratio-of-sums diagnostic 0.60 / 0.67 at 0.85 and 1.41 / 1.60 at 0.40 on Bybit), REP-DECAY-DBT, AUD-ER-FUND (0.050 / 0.0185 R), TRT-TRENDFUND (contradicts);
  - costs: COSTAUD (peg 1.75 / 3.32 / 4.17 bp; taker 0.36 / 1.46 / 2.91 bp), COSTTRT (taker 0.97, peg 0.91, TradFi 0.99, stop tails 0.21), STOPTAPE, SWEEP (0.88), EXECCOST, AUD-ER-MEAS, AUD-LATCOST, EXEC-V1C (±0.02 Sharpe), D-V1C-RESCALE / FUNDMARK / SWEEP;
  - risk and kill: D-LIQ-STOP (AVAX 12-04 0.31 % beyond under isolated; 177 / 179 symbols), D-RISKCFG-BIND (nothing bound on mainnet; trend stream never meets the limits), D-KILL-COHORT, D-KILL-SEQ (SPRT c 249.5 / 206.4 R), D-K1-OC (K1 FUT unit sd 1.25, a crash detector), D-STOPCAP-ORDER (MAE floor 0.25 tracks truth), D-DDP95 (rolling 13.0 % vs bootstrap 7.3 %), D-BOOKX-FAM (n_eff 56);
  - traits and replications: CRYSESS, VOVREP, STRESSCORR (including the post hoc 2,160 h window lead), REP-CORRST-BN (co-stop 0.62-0.77; its IS starts 2021-04-05);
  - book: D-V1C-DEBIAS3 (S_d3 0.90), D-V1CP-STRESS, D-V1CP-DD.

  No session ratio on futures or ETFs, weekend gap, total funding ratio on Binance, January cost, book net Sharpe, kill probability on the futures sleeve or liquidation share on backtest trades was computed for this file.
- Files: this report and `research/ideation/2026-12-30d_candidates_top20.csv` (IDEATION-14's columns plus `cross_regime`, `prior_rule` and `prior_v3`; `judged_power` is the realistic power from the pilot counts, section 2).

## 0. Summary

- **Raw ideas screened: 88.** 20 are specified candidates (section 6). 15 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| D | exact check: a replay, a count, a simulation of a declared rule, or arithmetic (section 7) | 15 |
| VAR | folded into a kept candidate or a D-check as an arm | 14 |
| DUP | registered id, finished programme or forward read | 17 |
| LOW | no decision would use the answer | 8 |
| EXH | on the exhausted list | 5 |
| POW | underpowered on the data on disk | 4 |
| DATA | needs a download, a recorder or a code change first (section 9) | 4 |
| CLOSED | settled by tonight's results | 1 |

- **Nine programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-14). The last column shows each programme's prior sum under the charter v3 rule, for comparison. KILLMON's lesson holds here: the two D-only programmes carry the round's most money-relevant numbers.

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | (v3 prior sum) |
|---|---|---|---|---|---|---|---|---|
| 1 | **TFSESSX**: the TradFi session factor and the 09:30 allowance replicated on ES / NQ futures 1h and on the ETF and stock underlyings (2024-2026), and transferred to the perps | REP-TFSESS-ES | 0.500 | 5 | 1.70 | 1.25 | **1.79** | 0.78 |
| 2 | **WKCARRY**: the Sunday-reopen gap on 21 years of commodity futures, plus a 2027 read on the perps | REP-SUNGAP-FUT | 0.500 | 2 | 1.00 | 0.85 | **1.12** | 0.40 |
| 3 | **COSTLATE**: January 2027 later reads of the within-regime cost traits feeding E[R] (peg slip per tier, per-symbol taker and peg overrides, E[R] vs measured, sweep share) | AUD-SLIPT-P-L | 0.300 | 5 (+1 D) | 1.15 | 0.97 | **0.83** | 0.95 |
| 4 | **FUNDTOT**: a total-calibrated funding cost for E[R], tested on Binance's 2021-22 regime, and a rolling per-side trend funding term | OSA-FPHI-TOTAL | 0.200 | 3 (+1 D) | 0.60 | 0.27 | **0.63** | 0.43 |
| 5 | **TFLATE2**: 2027 reads of the TradFi session audit and of the pre-market trait, registered before 2027 data | AUD-SIG-TFSESS-L | 0.300 | 2 | 0.45 | 0.34 | **0.42** | 0.40 |
| 6 | **XREGCRY**: crypto traits across regimes on Binance 1h since 2021 (cash-hour share, the 2,160 h window lead, co-stop ratio by era) | REP-USHRVAR-XR | 0.150 | 2 (+1 D) | 0.18 | 0.03 | **0.18** | 0.16 |
| 7 | **KILLFUT**: kill-rule operating characteristics on the futures sleeve and the book, the SPRT across eras, drawdown-threshold methods on BOOKX, and the stop-cap floor's 2027 read | AUD-STOPCAP-F025-L | 0.030 | 1 (+4 D) | 0.03 | 0.01 | **0.05** (+ D) | 0.03 |
| 8 | **BOOKNET**: v1c' and v1c net of every measured cost at once, the E[R] gate on measured costs, and the live limits applied to the trend sleeves | (D only) | - | 0 (+3 D) | - | - | (D) | - |
| 9 | **LIQALL**: stop against isolated liquidation on every paper, replay and backtest trade at its actual leverage, the cost of the fail-closed fix, and the market-maker configs (two at 20x) | (D only) | - | 0 (+3 D) | - | - | (D) | - |

- **What the screen found before any test:**
  1. **The round's money questions are exact checks.** The brief named four and the screen found three more:
     - whether the cost survivors change v1c' net Sharpe when applied together (D-V1CP-NETALL);
     - stop against liquidation on every trade at its actual leverage (D-LIQ-ALL, with the fix's cost in D-LIQ-FIX and the MM configs in D-MM-LIQ);
     - drawdown-threshold methods on BOOKX (D-DDMETH);
     - kill rules on the futures sleeve (D-KILL-FUT, with the book in D-KILL-BOOK and the SPRT across eras in D-SPRT-XREG);
     - two the screen added: the E[R] gate replayed with measured costs and funding (D-ER-GATE-NET; PKTAUD found PRIOR_NET_R 0.10 sitting on the live minimum, and V1CCOST's netted figure is 0.081 R), and the live limits applied to the trend sleeves, which RISKIN found have never met them (D-V1CP-RISKLIM).

     None has a holdout that could rank alternatives faster than a replay. Each is a number for a pending user decision.
  2. **The TradFi session evidence is all perps, all 2026 H2, one regime.** AUD-SIG-TFSESS, AUD-SIG-TF4H, TRT-TFGAP and the commodity Sunday-reopen arm all rest on Bybit perps from 2026-04 at the earliest; TFTRAIT found no usable in-sample segment. The disk has instruments nobody used for this:
     - ES and NQ futures 1h from 2024-08 (pilot: 3,327 IS / 849 HO cash bars per instrument);
     - IVV, QQQ, NVDA and TQQQ cash-hour 1h bars from 2024-01 (608 / 122 first cash bars);
     - 34 commodity and financial futures with daily OHLC since 2005.

     These give a real llm_in_sample segment across two vol regimes for the session factor, the 09:30 allowance and the weekend-carry rule. Those are three user decisions META4 ranks third, and they are due before the first live stock entry. Under v4 these replications carry the 0.50 cap, which is why TFSESSX and WKCARRY lead the EIV table.
  3. **Most crypto cross-regime replications the brief listed are already done or need data.**
     - Binance 1h since 2021 already holds the IS segments of VOVREP (the 2021-2024 halves, 44 coins), REP-CORRST-BN (IS from 2021-04-05), H-AUD-RSF and H-REP-RSF-BN (2021-2026).
     - Basis centre and dispersion have no per-coin index history before 2026: Bybit's index 1h holds only BTC and ETH before 2025, and bn1h has no basis.
     - Sweep share and the cost traits start with flow_3s on 2026-11-07.

     So: the cost traits get January later reads (COSTLATE), registered before January data accrue; the crypto cash-hour share gets a 2021-22 -> 2024-26 design (REP-USHRVAR-XR, honest power 0.15); the co-stop ratio gets a descriptive era split of REP-CORRST-BN's own sample (D-COSTOP-ERA); basis is a data gap (section 9).
  4. **Funding: the median is calibrated, the money is not.** FUNDDECAY's refit (phi 0.40) centres the typical token-day but understates the total 1.4-1.6x, and the 0.85 overstates it about 1.5x. E[R] needs the total. Bybit's holdout totals were seen at two phis, so a total-fit phi has no clean Bybit test. Its clean tests are Binance's 2021-04 .. 2022 mania-and-bear regime (3,333 decile extremes, 35 symbols) and Binance's 2026 H2, plus a 2027 later read. Honest joint power is about 0.3.
  5. **Within-regime cost traits need their later reads before they enter E[R].** META4: within-regime traits survive 16 / 21, but only 2 / 13 across regimes. The taker-slippage, peg-cost and sweep-share traits and the per-tier peg slip are Nov -> Dec findings with no registered later read; the desk's queue 5 would put them into E[R]. COSTLATE reads them on January 2027. It must be registered before 2027-01-01 00:00 UTC, so before the 20:30 UTC stop today, and the flow_3s January data must be read before the ~02-10 prune.
- **Recommended first three** (section 8):
  1. **LIQALL and BOOKNET** (D-checks; safety and money; minutes to 2 h each).
  2. **TFSESSX**: premise D-EXT1H-QA, then run. At the same session, register TFLATE2's and WKCARRY's later reads before 2027-01-04.
  3. **COSTLATE registration before 20:30 UTC today**, then KILLFUT and FUNDTOT.
- **Expected yield, honestly.**
  - The 20 priors sum to **5.11** under v4 (3.16 under v3). Weighted by the pilot's realistic power, they sum to **3.72**.
  - Most of it is five replications of mechanical facts with large expected effects: the cash-hour excess, the open-hour gap, the 4h excess and two weekend-gap reads. META4's warning applies in full: **a strict survival on these is not an edge.** It licenses stop-sizing factors, nothing more.
  - Read it as **3-5 strict supports now** (TFSESSX, WKCARRY), **3-5 at the February reads** (COSTLATE), and the rest in July 2027.
  - No candidate is a trading rule, an overlay or an 'X beyond Y's history' forecast. Three post hoc re-tests are priced at 0.03.
  - The book, risk-limit, liquidation and kill-rule outputs are numbers, not verdicts.

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across regimes, audit 0.30, own structural 0.20 | Kinds kept: replication 5 (all cross-regime), audit 3 (all later reads), own structural vs alternative 6, trait across regimes 3 (two later reads), mechanical 0. No within-regime trait is proposed: every trait here is a cross-regime read, so 0.15 applies. **Counter-readings disclosed:** REP-SUNGAP-TF-L could be read as a later read of a within-regime arm (still 0.50 as a replication); TRT-SWEEP-SHARE-L and TRT-TFPREMKT-L could be read as replications of survivors (0.50), but they are trait claims across a regime boundary, so 0.15 |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | Three post hoc re-tests at 0.03: MEC-TFOPEN-SPAN (TFLATE's post hoc rule on new instruments), OSA-CORR-2160 (STRESSCORR's arm lead) and AUD-STOPCAP-F025-L (the 0.25 floor chosen from KILLMON's grid). No overlay, event, monetisation or 'X beyond Y' candidate is kept: the only overlay screened, 'all crypto one bet in stress' on v1c', is moot because v1c''s six coins are already one btc_beta cluster (LOW) |
| 'A strict survival on a measurement claim is not an edge' | Each specification states the decision it feeds and its cost break-even. Survival only licenses a stop factor or a cost line; no candidate claims a return |
| IP-1 uses the premise pilot's power | Every judged power here comes from section 2's counts and is a placeholder that the premise restates. Later reads are registered with their blocks: TFLATE2, REP-SUNGAP-TF-L, OSA-FPHI-TOTAL-L, COSTLATE and AUD-STOPCAP-F025-L |
| PS-1(d): a null simulation of the registered metric with the real design before registering | Per programme:<br>- **TFSESSX**: bars with no intraday seasonality under the house sigma give R = 1 and G = 1; a GARCH null with the instrument's persistence gives the same; the first-bar gap definition on a constant-variance null gives G = 1;<br>- **WKCARRY**: a no-weekend-news null (gap variance = one hour) gives W = 1; roll-day gaps removed;<br>- **FUNDTOT**: an AR(1) funding null with known phi recovers phi under the total objective; the decile flag's tie rule (FUNDDECAY's pilot lesson) is checked on the null;<br>- **COSTLATE**: COSTTRT's statistics on a shuffled symbol null give error ratio 1 and partial 0;<br>- **XREGCRY**: a constant-share null gives partial 0 (the u-transform lesson of STRESSCORR applies to any ratio statistic);<br>- **KILLFUT and BOOKNET**: the D-checks reproduce their parents before any variant (RB-1) |
| SC-2 annotation rows | Not triggered by this file. OSA-CORR-2160 re-tests the arm STRESSCORR flagged; H-REP-TAILX-BN's filler re-test was screened LOW (decision unchanged at the 4h stop unit) |
| PS-1 premise step | Each programme's D-P step reproduces its comparator before registering:<br>- **TFSESSX**: AUD-SIG-TFSESS's 2.05x and AUD-SIG-TF4H's 1.94x rebuilt with tfrisk / sessig code; the house sigma on ES equals sigaud's on a perp test series; D-EXT1H-QA;<br>- **WKCARRY**: MEC-TFWKND-GAP's 11.1x / 12.5x rebuilt; D-FUTOPEN-QA (the Monday-row open is the Sunday 18:00 ET Globex open);<br>- **FUNDTOT**: OSA-FPHI-REFIT's 0.40 and its ratio-of-sums diagnostic rebuilt; D-BNFUND21-QA;<br>- **COSTLATE**: COSTAUD / COSTTRT / SWEEP / PKTAUD statistics rebuilt on Nov-Dec; D-JANFLOW-FEED;<br>- **XREGCRY**: TRT-USHRVAR-CRY's 0.337 / 0.304 rebuilt; REP-CORRST-BN's 0.725 / 0.485 rebuilt;<br>- **KILLFUT**: D-KILL-1R / KILLMON tables and D-DDP95's 13.0 % rebuilt exactly;<br>- **BOOKNET**: book_daily_v1c.parquet at zero added cost equals the official to 0; PKTAUD's gate replay reproduced;<br>- **LIQALL**: RISKIN's 14-trade table reproduced |
| PS-1 proxy rule (b) | Named proxies: the Monday-row open of a continuous futures contract for the Sunday 18:00 ET reopen (checked in D-FUTOPEN-QA); ln(10:30 close / previous 16:00 close) for the gap-inclusive open hour on cash-only ETF bars; fread's mid-rank decile flag for 'extreme funding' |
| TW-1 | Nothing is tuned on outcomes. The session multipliers are fitted on futures IS only and frozen before any perp bar is read. The total-fit phi uses Bybit IS only. The kill-rule thresholds are set on simulations at a declared false-kill rate, and the cross-era arm calibrates on one era and reads the other |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | None is a trading claim: `tier3a_eligible: false` for every id |
| Exhausted list | Screened out (EXH): option-implied inputs and option monetisation; vol-forecast sizing of v1c / V11 (a range-based crypto normaliser); macro for TradFi session vol; COT positioning in a futures kill rule; crypto XS characteristics beyond IX / low-vol |
| Principle 1 (LLM never backtested) | No candidate scores an LLM decision. Packet text is not touched |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| ES / NQ futures 1h | data/raw/ext/ES_F_1h, NQ_F_1h | 13,738 / 13,737 bars, 2024-08-01 .. 2026-12-22; cash bars (09-16 ET) **3,327 IS / 849 HO**, extended 3,812 / 974, closed 3,804 / 972; **578 / 147 days**; 09:00 ET bars 483 / 122 | TFSESSX (REP-TFSESS-ES, REP-TF4H-ES, OSA-TFSESS-XFER fit, MEC-TFOPEN-SPAN) |
| ETF / stock 1h (cash only) | data/raw/ext/IVV_1h, QQQ_1h, NVDA_1h, TQQQ_1h | 5,079 bars each, 2024-01-26 .. 2026-12-22, bars on :30; **608 / 122 first cash bars** | REP-TFOPEN-ETF, MEC-TFOPEN-SPAN |
| futures and index daily | data/raw/ext (ES, NQ from 2000; IVV 2000; QQQ 1999; SPX 1928; VIX 1990) | as listed | D-KILL-FUT arms; VIX conditioner |
| futures daily OHLC | data/research/cotx/raw (57 markets; **34 since 2005**, 5 since 2000), trendsr/raw (26; 20 since 2005); cotx/daily_close 29 continuous contracts 1971 .. 2026-12-22 | last bar 2026-12-21 / 22 | REP-SUNGAP-FUT (about 550 weekends per era per market) |
| FUT sleeve and V11 | trendsr/daily_futures (2002-07-31 .. 2026-12-22, 6,289 rows, cost-variant columns V3_cost1.5 / V4_cost2), daily_sleeves (2005-01-04 .., 5,677), inst_net_V0 (40 instruments, 2000-01-03 .., 6,970) | present | D-KILL-FUT, D-V1CP-NETALL's FUT cost arm |
| BOOKX streams | bookx/streams.parquet | 323 streams, 1996-06-28 .. 2026-12-22; **158 start by 2008, 199 by 2017** | D-DDMETH (era split 2008-2016 / 2017-2026) |
| book v1c / v1c' | bookv1/book_daily_v1c.parquet (2021-01-01 .. 2026-12-22, 2,182 days; v1c, v1b, v1cP, v1bP), bookv1_prime/forward (coin_marks, cycles, entries, status) | present | BOOKNET, D-KILL-BOOK |
| WS16 trend trades | pktaud/er_trades.parquet, v1ccost/er_fund.parquet | **4,941 trades**, 2020-04-24 .. 2026-12-27, 23 coins; A 2,039 IS / 157 HO, B 2,558 / 187; by tier and year: 2021 liquid 84 / mid 163 / illiquid 136 ... 2026 257 / 385 / 273; columns entry, stop, exit, why, gap, tier (er_fund adds F_R, R, hold_h) | D-LIQ-ALL, D-LIQ-FIX, D-ER-GATE-NET, D-V1CP-RISKLIM, OSA-ERFUND-ROLL |
| live, paper, replay, MM | data/live/done (15), data/exec/decisions (6 files: replays of 2026-11-13), exec/paper_book/decisions (2), journal live / live_demo / live_claude / live_nn* / live_xs_v3 / v4; config/mm*.yaml (9 configs; mm_illiq20 and mm_multi at 20x, six at 10x, mm.yaml at 2x); mm_replay/days (4) | present | D-LIQ-ALL, D-MM-LIQ, D-V1CP-RISKLIM |
| Binance 1h perps | casclong/bn1h (+7 refresh) | 180 files; units with >= 2,000 bars: **2021-22: 36**, 2023-24H1: 56, 2024-07 .. 2026-06: 170, HO halves 165 / 157; both 2021-22 and 2024-26: **36**; both HO halves at 1,000: **163** | REP-USHRVAR-XR, OSA-CORR-2160, D-COSTOP-ERA |
| BTC stress hours (conditioner) | bn1h BTCUSDT, \|r\| >= trailing 2,160 h q90 | 2021 **614**, 2022 **782**, 2023 958, 2024 978, 2025 869, 2026 958 | D-COSTOP-ERA (per-era co-stop rates from >= 600 stress hours) |
| Binance funding origins | repl2b/fread_bn_origins | 137,292 origins, 2021-04-01 .. 2026-11, 178 symbols; decile extremes (pct >= 0.9 or <= 0.1, **tie rule to be checked**): **2021-04 .. 2022: 3,333** (35 symbols, 640 days); 2023 .. 2026H1: 16,472 (170, 1,271); **HO 3,162** (165, 146) | OSA-FPHI-TOTAL (D-BNFUND21-QA) |
| Bybit allperp funding | allperp/funding | 1,127 perps from 2024-12-01; D-FPHI-QA's 29,379 IS / 12,071 HO extremes | OSA-FPHI-TOTAL fit |
| lake bars (long) | data/lake/bars | Bybit last 1h / 4h / 1d: 4 symbols in 2020, 20 in 2021-22, 21 in 2023, 23 in 2024, 25 in 2025, 92 in 2026; Bybit index 1h: BTC (2020), BTC + ETH (2021-24), + PAXG / XAUT (2025), 18 (2026); **Binance in the lake: ETHUSDT spot only** (2017-2026) | basis history is BTC / ETH only (DATA); lake Bybit funding 5 / 20 / 20 / 21 / 23 / 25 / 92 symbols per year |
| flow_3s / flow_1m | data/lake | flow_3s 53 days, **2026-11-07 .. 2026-12-30**; flow_1m 51 days to 12-28; archive flow_3s 100 files | COSTLATE (January; prune about 02-10) |
| allperp daily, yahoo 1d / 1m, eq klines 1h | allperp/kline_1d; eq/yahoo (65 symbols); eq/klines/1h (317) | allperp from 2024-12-01; **yahoo 1d starts 2026-04-01**; klines first bars 2026-04-01 .. 2026-11 | no long per-stock history on disk (DATA gap 4) |
| option history (read-only, listed only) | data/research/options (89 entries from btc_2020-01), options_eth (27, 2024-11 .. 2026-12) | not opened | nothing proposed (exhausted) |
| disk | C: | 29 GB free | the floor (20 GB) about 2027-01-13 (data gap 2) |

## 3. Method

- **Generation.**
  1. The brief's directions:
     - cross-regime replications of tonight's within-regime trait passes on the longest histories;
     - the cost survivors applied together to v1c';
     - stop against liquidation across all trades;
     - drawdown-threshold methods on BOOKX;
     - kill-rule alternatives on the futures sleeve.

     Plus a pass over META4's desk-impact ranking (margin mode, kill rules, TradFi session sigma, funding phi, cost table, stop-slip budgets, RS threshold, sigma read-outs), asking for each what decision is pending, what evidence is missing, and whether a holdout can supply it.
  2. For each within-regime pass of 12-29 / 12-30, which longer history on disk holds the same quantity: the inventory in section 2, with the symbols-per-year counts.
  3. For each finished programme tonight, its 'needs its own id' sentences: the total-calibrated phi (FUNDDECAY), the 2,160 h window (STRESSCORR), the span rule (TFLATE), the 0.25 floor (KILLMON), the fail-closed check's cost (RISKIN), the trend stream against the limits (RISKIN).
- **Screens, in order:** a decision uses the answer; novelty against the registry, PIPELINE and rounds 1-14; the exhausted list; a measurable truth on disk; power from pilot counts, including whether any unseen segment exists; look-ahead; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-14.
- **Realistic power.** From the pilot's bars, days, weekends, units and origins per segment:
  - ratio statistics with a day- or week-cluster SE scaled from the parents' intervals;
  - partial Spearman SE about 1.05 / sqrt(n - k - 3);
  - parents' effects shrunk by a third (META3: replications show smaller effects);
  - joint power = product of the segments' powers.
- **Statistics (house rules):** log returns and log ratios; ratios of sums with cluster bootstraps (2,000) and delta-method companions; partial Spearman with unit bootstraps; TOST for equivalence; Holm within a programme; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading; MDE = 2.49 x SE.
- **Segments.**
  - IS / HO split at 2026-07-01 wherever data straddle it. The ext 1h data give a real IS from 2024.
  - Futures daily give two IS eras (2005-2015, 2016-2026H1).
  - January later reads are one clean_holdout row.
  - The cross-regime trait design uses an earlier block predicting a later block with a gap.
- **Where a number has an exact answer it is a D-check, not a hypothesis:** book replays, gate replays, limit replays, liquidation distances, kill-rule operating characteristics and threshold coverage.

## 4. The money questions, laid out

**What changes money, what is answered, what is left** (published numbers; no data read for this table):

| money item | answered by | what is left | form here |
|---|---|---|---|
| v1c' / v1c net of every measured cost | EXEC-V1C (±0.02 Sharpe; official books 3.3 bp pegs and taker exits), D-V1C-RESCALE (-0.006 / -0.009), D-V1C-FUNDMARK (-0.17 / -0.03 %/yr), D-V1C-SWEEP (-0.03 / -0.04 %/yr), COSTAUD per-tier costs, STOPTAPE, AUD-LATCOST, V11 cost variants | each measured separately, never composed; the interactions and the de-biased S_d3 restated net; the FcP odds at the net expectation | **D-V1CP-NETALL** |
| the E[R] gate on trend entries | PKTAUD (PRIOR_NET_R 0.10 = live minimum), V1CCOST (netting funding: 0.043 IS / 0.081 HO), AUD-ER-MEAS (costs close) | the share of historical entries the gate blocks under measured costs and funding, and what the blocked trades earned | **D-ER-GATE-NET**; funding term OSA-ERFUND-ROLL |
| live limits on the trend sleeves | RISKIN D-RISKCFG-BIND: no limit bound on mainnet; the trend stream never meets the limits | how many trend entries the live limits would block, and the book effect | **D-V1CP-RISKLIM** |
| stops against liquidation | RISKIN D-LIQ-STOP: 14 live trades; 177 / 179 symbols' isolated liquidation inside the 10 % stop cap | the same on 4,941 WS16 trades, the AI paper book and the replays; the fix's cost; the MM configs (two at 20x) | **D-LIQ-ALL, D-LIQ-FIX, D-MM-LIQ** |
| kill rules | KILLMON (crypto sleeves; SPRT c 249.5 / 206.4 R; K1 FUT a crash detector; K2 near-vacuous) | the futures sleeve's rule set; one book-level rule; whether the SPRT's calibration holds across eras | **D-KILL-FUT, D-KILL-BOOK, D-SPRT-XREG** |
| drawdown threshold method | D-DDP95 (rolling 13.0 % vs bootstrap 7.3 % vs 5 % nominal) | block length, parametric and closed-form methods, coverage by era and family | **D-DDMETH** |
| TradFi stop sigma by session (user, before the first live stock entry) | AUD-SIG-TFSESS, AUD-SIG-TF4H: perps, 2026 H2 only | another instrument with a real IS; the transfer to perps; a 2027 read | **REP-TFSESS-ES, REP-TF4H-ES, OSA-TFSESS-XFER, AUD-SIG-TFSESS-L** |
| the 09:30 allowance (user) | TRT-TFGAP (per-symbol, perps, HO only) | the pooled open-hour level on the underlyings; TFLATE's span rule | **REP-TFOPEN-ETF, MEC-TFOPEN-SPAN** |
| weekend carry for TradFi stops (user) | MEC-TFWKND-GAP's commodity arm (5 IS weeks, 25 HO) | 21 years of reopens; a 2027 read | **REP-SUNGAP-FUT, REP-SUNGAP-TF-L** |
| funding cost in E[R] (desk) | OSA-FPHI-REFIT (median), its post hoc total diagnostic | a total-calibrated constant tested where totals are unseen | **OSA-FPHI-TOTAL, -L** |
| execution cost table in E[R] (user, queue 5) | COSTAUD / COSTTRT Nov -> Dec | the first cross-month read | **COSTLATE** |
| cluster cap in stress (user) | REP-CORRST-BN (co-stop 0.62-0.77, Binance IS from 2021-04) | the ratio by era, for sizing a 'one bet in stress' cap | **D-COSTOP-ERA** |
| stop cap (user) | D-STOPCAP-ORDER (0.25 sigma floor tracks truth) | an out-of-sample read of the chosen floor | **AUD-STOPCAP-F025-L** (post hoc) |

**Cross-regime replications of tonight's within-regime passes: what the disk allows**

| within-regime pass | longest history holding the quantity | form here |
|---|---|---|
| vol-of-vol (TRT-SIGBIAS crypto; REP-VOV-TF TradFi) | Binance 2021-2024 halves already tested (VOVREP REP-VOV-BN, 44 coins); futures tested (REP-SIGBIAS-FUT, no replication); TradFi has no per-symbol history before 2026-04 | DUP (REP-VOV-BN, REP-SIGBIAS-FUT, REP-VOV-TF-L) |
| basis centre / dispersion | Bybit index 1h: BTC / ETH only before 2025; bn1h has no basis | DATA (gap 5); TRT-BASISCTR-L, TRT-BASISSD-L, TRT-BASISCTR-TF-L registered |
| sweep share | flow_3s from 2026-11-07 | **TRT-SWEEP-SHARE-L** (January) |
| US-open jump | per symbol: no history; pooled on IVV / QQQ / NVDA / TQQQ from 2024-01 | **REP-TFOPEN-ETF**, **MEC-TFOPEN-SPAN**; REP-TFGAP-L registered |
| cash-hour variance (TradFi, pooled audit) | ES / NQ 1h from 2024-08 | **REP-TFSESS-ES, REP-TF4H-ES, OSA-TFSESS-XFER, AUD-SIG-TFSESS-L** |
| cash-hour share (crypto trait) | bn1h 2021-22 (36 units) | **REP-USHRVAR-XR** |
| pre-market jumpiness | none before 2026-04 | **TRT-TFPREMKT-L** (2027) |
| taker / peg cost traits, per-tier peg slip | flow_3s from 2026-11-07 | **OSA-TAKSLIP-L, OSA-PEGCOST-L, AUD-SLIPT-P-L, AUD-ER-MEAS-L** (January) |
| co-stop ratio | Binance from 2021-04 (inside REP-CORRST-BN's IS) | **D-COSTOP-ERA** (descriptive split) |
| commodity weekend reopen | futures daily 2005-2026 | **REP-SUNGAP-FUT** |
| stress beta, crypto US-open hour | parents inconclusive: nothing to replicate | - |

## 5. Screening results

- **D (15 raw ideas).** Section 7.
- **VAR (14):**
  1. NVDA / TQQQ vs index ETFs (REP-TFOPEN-ETF arm);
  2. ES / NQ 09:00 ET bar without a gap (REP-TFOPEN-ETF arm);
  3. post-holiday reopens (REP-SUNGAP-FUT arm);
  4. equity-index, FX and rates Sunday gaps, the analog of SESSIG's post hoc stock / ETF 2-4x (REP-SUNGAP-FUT arms);
  5. Deribit and the 4 h / 8 h split for the total phi (OSA-FPHI-TOTAL arms);
  6. Binance 2023-2026H1 (16,472 extremes, already in H-AUD-DECAY's sample) as an information arm of OSA-FPHI-TOTAL;
  7. TradFi per-symbol slippage overrides (OSA-TAKSLIP-L arm);
  8. the Asia-open share and Bybit's 20 lake coins (REP-USHRVAR-XR arms);
  9. the 1,440 h window (OSA-CORR-2160 arm);
  10. the 0.5 sigma floor (AUD-STOPCAP-F025-L arm);
  11. per-class futures kill rules (D-KILL-FUT arm);
  12. leverage capped at 9 (D-LIQ-FIX arm);
  13. the cross-margin shared pool at the configured worst case (D-LIQ-ALL arm);
  14. the adverse-OFI peg term and the FUT cost multiple (D-V1CP-NETALL arms).
- **DUP (17):**
  1. crypto vol-of-vol on Binance 2021-24 (REP-VOV-BN);
  2. RS flag across 2021-2026 (H-AUD-RSF, H-REP-RSF-BN);
  3. co-stop ratio on Binance since 2021 (REP-CORRST-BN);
  4. weekend central sigma audit (AUD-WKM, AUD-WKM-L);
  5. per-coin weekend trait (TRT-WKND-COIN, -L);
  6. basis centre later reads (TRT-BASISCTR-L, TRT-BASISSD-L, TRT-BASISCTR-TF-L);
  7. TradFi open jump per symbol in 2027 (REP-TFGAP-L);
  8. TradFi vol-of-vol in 2027 (REP-VOV-TF-L);
  9. TradFi per-symbol cash trait (TRT-TFSESS-L);
  10. mark / last gap trait and wick avoidance (H-FWDREP-MARKGAP, H-FWDREP-WICK);
  11. stop-slip tails by listing age (AUD-STL-AGE, AUD-STL-EST35);
  12. trend funding later read (AUD-ER-FUND-L);
  13. the jump gate's BTC fallback and Binance replication (H-REP-D3PX-BN, H-REP-D3SE-BN);
  14. liquidation burstiness (H-TRT-LQBURST-L);
  15. AS1 and peg-fill later reads (MEC-AS1-PEGFILL-L, REP-AS1-MID-L, REP-AS1-SPOT-L);
  16. TradFi slippage level (H-AUD-TFSLIP-L);
  17. v1c' vol target and cluster correlation forward (AUD-V1CP-VOL-L, AUD-V1CP-CORR-L), crypto kill-rule OC (D-KILL-COHORT, D-KILL-SEQ).
- **LOW (8):**
  1. a range-based HAR replication on crypto daily (FUTPANEL's decision is 'monitoring only');
  2. H-TAILX-1 on Binance with the filler fixed (the 4h stop unit is pooled either way);
  3. the D3 gate in 2021-23 (confirmed, nothing to change);
  4. the pre-market pooled level on ES (already correctly scaled on perps, 0.80);
  5. a min_obs fail-closed history count (not journaled; RISKIN's logging fix comes first);
  6. wiring slot_replacement_hurdle_r (a config decision, not research);
  7. 'all crypto one bet in stress' as an overlay on v1c' (its six coins are already one btc_beta cluster);
  8. a crypto US-open per-coin trait across regimes (parent inconclusive and immaterial).
- **EXH (5):** option-implied inputs and option monetisation (the options history offers nothing outside these); a range-based crypto vol normaliser for v1c (VOLMON: vol-forecast sizing); macro for TradFi session vol (XMACRO); COT positioning in a futures kill rule (COTRISK); a crypto session share as a weekly XS predictor.
- **POW (4):**
  1. VIX > 30 cluster correlation in 2027 H1 (few days expected);
  2. per-symbol TradFi traits on the six long-history instruments (n 6);
  3. the realised v1c' drawdown against D-V1CP-DD's band (one path);
  4. a basis-centre trait on BTC / ETH (n 2).
- **DATA (4):** longer intraday TradFi history (5-10 years of 1h for ES / NQ and about 50 stocks); per-coin premium-index history; Bybit's liqPrice logged by `positions()`; an earnings calendar (section 9).
- **CLOSED (1):** a stress-hour estimator for the same-bet rule (OSA-CORR-STRESS contradicts).

## 6. Full specifications, top 20 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | REP-TFSESS-ES | TFSESSX | replication | 0.500 | 2 | 0.9 | 1 | 0.920 | 0.80 | yes |
| 2 | REP-SUNGAP-FUT | WKCARRY | replication | 0.500 | 2 | 0.8 | 1 | 0.820 | 0.85 | yes |
| 3 | REP-TFOPEN-ETF | TFSESSX | replication | 0.500 | 1.5 | 0.85 | 1 | 0.657 | 0.80 | yes |
| 4 | REP-TF4H-ES | TFSESSX | replication | 0.467 | 1.5 | 0.9 | 1 | 0.650 | 0.68 | yes |
| 5 | REP-SUNGAP-TF-L | WKCARRY | replication (later read) | 0.500 | 2 | 0.6 | 0.5 | 0.610 | 0.85 | yes |
| 6 | AUD-SIG-TFSESS-L | TFLATE2 | desk audit (later read) | 0.300 | 2 | 0.6 | 0.5 | 0.370 | 0.90 | yes |
| 7 | OSA-TFSESS-XFER | TFSESSX | own structural vs alternative | 0.200 | 2 | 0.85 | 1 | 0.360 | 0.55 | yes |
| 8 | OSA-FPHI-TOTAL | FUNDTOT | own structural vs alternative | 0.200 | 2 | 0.85 | 1 | 0.360 | 0.30 | yes |
| 9 | AUD-SLIPT-P-L | COSTLATE | desk audit (later read) | 0.300 | 1.5 | 0.75 | 1 | 0.357 | 0.90 | yes |
| 10 | AUD-ER-MEAS-L | COSTLATE | desk audit (later read) | 0.300 | 1.5 | 0.7 | 1 | 0.335 | 0.70 | yes |
| 11 | OSA-ERFUND-ROLL | FUNDTOT | own structural vs alternative | 0.200 | 1.5 | 0.9 | 1 | 0.290 | 0.35 | yes |
| 12 | OSA-FPHI-TOTAL-L | FUNDTOT | own structural (later read) | 0.200 | 2 | 0.6 | 0.5 | 0.250 | 0.70 | yes |
| 13 | OSA-TAKSLIP-L | COSTLATE | own structural (later read) | 0.200 | 1.5 | 0.75 | 1 | 0.245 | 0.90 | yes |
| 14 | OSA-PEGCOST-L | COSTLATE | own structural (later read) | 0.200 | 1.5 | 0.75 | 1 | 0.245 | 0.85 | yes |
| 15 | REP-USHRVAR-XR | XREGCRY | trait across regimes | 0.150 | 1 | 0.85 | 1 | 0.147 | 0.15 | yes |
| 16 | TRT-SWEEP-SHARE-L | COSTLATE | trait across regimes (later read) | 0.150 | 1 | 0.75 | 0.5 | 0.122 | 0.90 | yes |
| 17 | TRT-TFPREMKT-L | TFLATE2 | trait across regimes (later read) | 0.150 | 1 | 0.6 | 0.5 | 0.100 | 0.45 | yes |
| 18 | MEC-TFOPEN-SPAN | TFSESSX | post hoc re-test | 0.030 | 2 | 0.85 | 1 | 0.071 | 0.90 | yes |
| 19 | OSA-CORR-2160 | XREGCRY | post hoc re-test | 0.030 | 1.5 | 0.85 | 1 | 0.058 | 0.30 | yes |
| 20 | AUD-STOPCAP-F025-L | KILLFUT | post hoc re-test (later read) | 0.030 | 2 | 0.6 | 0.5 | 0.046 | 0.35 | yes |

Analyst priors and the v3 equivalents are in the CSV (`analyst_prior`, `prior_v3`). Families are registry `family` labels mapped to research/ledger/trials.yaml by its regexes: TRAIT and DESKAUD map to FORECAST, and the KILLFUT / BOOKNET / LIQALL D-ids are descriptive (DESKAUD, no trial count). **Every id is cross-regime by construction:** the round proposes no within-regime claim.

---

### 1. REP-TFSESS-ES (TFSESSX primary): does the cash-hour variance excess hold on ES and NQ futures?

- **Claim.** AUD-SIG-TFSESS's statistic replicates on ES and NQ futures 1h bars. On the perps it is the pooled ratio R = mean(r^2 / s^2) over NYSE cash-hour bars, with s the house 1h sigma (2.50x IS / 2.05x HO). Here R > 1.25 in IS (2024-08 .. 2026-06) and HO (2026-07 .. 12-22).
- **H0 / H1.** R <= 1.25 / R > 1.25 with day-cluster bootstrap p < 0.05 in both segments. Pre-stated smaller effect 1.7. Contradicts iff ub95 < 1.25 in a segment.
- **Comparator.** tfrisk.stats.tfsess (AUD-SIG-TFSESS), sigaud's house sigma rebuilt on the futures' own bars; AUD-SIG-TF4H; TRT-TFSESS (inconclusive, n 10).
- **Data.** data/raw/ext/ES_F_1h, NQ_F_1h (3,327 IS / 849 HO cash bars per instrument; 578 / 147 days). D-EXT1H-QA first: bar alignment, DST, the 17:00-18:00 ET break, half-days.
- **Statistic.** Ratio of sums; delta-method companion.
  - Arms: extended (04:00-09:30, 16:00-20:00 ET) and closed weekday buckets (expected below 1); NQ alone.
- **Test.** Day-cluster stationary bootstrap (2,000).
- **PS-1(d).** On simulated bars with no intraday seasonality (and a GARCH null at ES's persistence) the house-sigma ratio must be 1 within its MC band.
- **Family.** DESKAUD -> FORECAST.
- **Prior.** Analyst 0.80. The mechanism is generic (intraday seasonality against an all-hours EWMA), and only the size is in doubt. 0.80 / 1.5 = 0.533, capped **0.500** (replication).
- **Realistic power.** IS ratio SE about 0.08-0.12 under fat tails (from the parent's intervals scaled by bars and days), so power 0.95 at 1.7. HO 147 days: SE about 0.2, power 0.85. Joint 0.80.
- **Cost break-even.** If R >= 1.25, a k-sigma stop placed in cash hours is <= 0.9k in cash terms.
- **Decision changed.** The TradFi session factor in the stop sigma before the first live stock entry (META4 desk item 3; user).
- **Null teaches.** The perp excess is a perp artefact (the index is frozen off-hours, so off-hour perp bars are quiet). A factor would have to be fitted on perps alone.

### 2. REP-SUNGAP-FUT (WKCARRY primary): does the weekend reopen carry hours of variance on 21 years of commodity futures?

- **Claim.** SESSIG's ruled commodity arm found the Sunday 18:00 ET reopen bar of XAU / XAG / CL / BZ perps at 11.1x / 12.5x a house hour. Here: on commodity futures (CL, BZ, NG, GC, SI, HG), the Friday-close -> Sunday-reopen gap carries at least 4 average trading hours of variance, W = mean gap^2 / (mean weekday daily r^2 / 23) > 4, in 2005-2015, 2016-2026H1 and the holdout.
- **H0 / H1.** W <= 4 / W > 4 with week-cluster p < 0.05 in every segment (smaller effect 6 pre-stated). Contradicts iff ub95 < 4 in a segment.
- **Comparator.** sessig.run.wknd (MEC-TFWKND-GAP); the weekday 17:00-18:00 reopen gaps as a control (expected about 1 hour).
- **Data.** cotx/raw and trendsr/raw daily OHLC (34 / 20 markets since 2005). D-FUTOPEN-QA first: the Monday-row open must be the Sunday 18:00 ET Globex open (checked against ES / NQ 1h, 2024-08 ..); roll-day gaps removed (D-FUT-ROLL's list).
- **Arms.** Equity-index futures (ES, NQ, YM, RTY: the analog of SESSIG's post hoc stock / ETF 2-4x); FX; rates; post-holiday reopens.
- **Test.** Ratio of sums with week clusters, per market and pooled; each segment must pass.
- **Family.** DESKAUD -> FORECAST.
- **Prior.** Analyst 0.75 -> 0.500 (cap).
- **Realistic power.** About 550 weekends per era x 6 markets: W SE about 0.5, power 0.99 per IS era at 6. HO 25 weekends x 6: SE about 1.5, power 0.85. Joint 0.85.
- **Cost break-even.** At W >= 4, a weekend-carried stop sized on the weekend sigma faces a reopen move of >= 2 hourly sigmas.
- **Decision changed.** The weekend-carry rule for TradFi stops (widen into Sunday 18:00 ET, or flatten before Friday 17:00 ET; SESSIG user item).
- **Null teaches.** Weekend information is priced smoothly: carry stops through weekends at the weekend sigma.

### 3. REP-TFOPEN-ETF (TFSESSX): is the open-hour jump on the underlyings?

- **Claim.** On IVV, QQQ, NVDA and TQQQ cash-only 1h bars, the first cash hour including the overnight gap carries more than twice the variance of the median cash hour. r_open = ln(10:30 close / previous 16:00 close). Pooled G > 2.0 and each symbol > 1.5, in IS (2024-01 .. 2026-06) and HO.
- **H0 / H1.** G <= 2.0 / G > 2.0 with day-cluster p < 0.05 in both segments. Contradicts iff ub95 < 2.0.
- **Comparator.** TRT-TFGAP (per-symbol, perps, HO only; pooled open-bar |z| 2.30); tftrait.run; MEC-TFOPEN-SLIP(-L).
- **Data.** data/raw/ext/*_1h (608 / 122 first cash bars per symbol).
- **Arms.** The gap alone vs the intraday first hour; ES / NQ 09:00 ET bars (no gap: expected smaller); Mondays; post-holiday opens.
- **Family.** DESKAUD -> FORECAST.
- **Prior.** Analyst 0.80 -> 0.500 (cap).
- **Realistic power.** G SE about 0.3 IS and 0.6 HO for an expected 3-5: power 0.95 / 0.85, joint 0.80.
- **Cost break-even.** At 2x, a stop held through 09:30 needs an allowance of at least sqrt(2).
- **Decision changed.** The per-symbol allowance for TradFi stops held into the 09:30 ET open (TFTRAIT user item). If the open-hour level is a property of the underlying, the allowance can be set from the pooled level plus TRT-TFGAP's per-symbol rank.
- **Null teaches.** The perps' open jump is perp microstructure (the index refreshes at the open), not overnight information. Size the allowance on perps only.

### 4. REP-TF4H-ES (TFSESSX): is the 4h trend sigma session-blind on ES and NQ too?

- **Claim.** AUD-SIG-TF4H replicates. 4h bars on the desk's UTC grid with at least 2 h of NYSE cash carry R4 = mean(r4^2 / s4^2) > 1.25 (perps 2.77x / 1.94x).
- **H0 / H1.** R4 <= 1.25 / R4 > 1.25 with day-cluster p < 0.05 in both segments (smaller effect 1.6). Contradicts iff ub95 < 1.25.
- **Data.** ES / NQ 1h aggregated (about 870 IS / 220 HO cash-overlap 4h bars per instrument). Arm: no-overlap 4h bars (expected < 1, as the parent's 0.52-0.62x).
- **Prior.** Analyst 0.70 -> **0.467**.
- **Realistic power.** 0.9 IS, 0.75 HO; joint 0.68.
- **Decision changed.** The 4h trend-stop sigma for any TradFi trend position (D-TF-SIGFN, user).
- **Null teaches.** The 4h excess is perp-specific; use the 4h backfill or a perp-fitted factor.

### 5. REP-SUNGAP-TF-L (WKCARRY, later read)

- **Claim.** On the lake's TradFi perps (commodity names among D-TF-LAKE30's 30; the premise counts them), the Sunday 18:00 ET reopen bar carries more than 3x the house hourly variance over the weekends of 2027-01-03 .. 06-27. LAST and MARK arms; stock arm reported.
- **Test.** sessig.run.wknd frozen, week clusters; read on or after 2027-07-06. Registered before 2027 data.
- **Prior.** Analyst 0.75 -> 0.500.
- **Realistic power.** About 25 weekends x 4-6 commodity symbols at an effect of 11x against a bar of 3: 0.85.
- **Decision changed.** As REP-SUNGAP-FUT. **Null teaches.** The 2026 reopen excess was a regime artefact.

### 6. AUD-SIG-TFSESS-L (TFLATE2 primary, later read)

- **Claim.** On D-TF-LAKE30's 30 perps, the house 1h sigma still under-states cash-hour variance by more than 1.5x over 2027-01-04 .. 06-25.
- **H0 / H1.** R <= 1.5 / R > 1.5 with symbol-day-cluster p < 0.05. Contradicts iff ub95 < 1.25.
- **Test.** tfrisk.stats.tfsess frozen; read on or after 2027-07-06.
- **Prior.** Analyst 0.75 -> **0.300** (audit cap).
- **Realistic power.** 30 symbols x about 120 days x 7 cash hours: 0.90.
- **Distinct from TRT-TFSESS-L,** which reads the per-symbol trait, not the pooled audit.
- **Decision changed.** Keeps or retires an adopted session factor (user).

### 7. OSA-TFSESS-XFER (TFSESSX): do futures-fitted session factors calibrate the perps?

- **Claim.** Session multipliers m_b for the cash, extended and closed weekday buckets are fitted on ES / NQ IS (2024-08 .. 2026-06) as ln mean(r^2 / s^2) per bucket and frozen. Applied to the Bybit TradFi perps' house sigma, they make every weekday bucket's HO ratio ln mean(r^2 / (m_b s)^2) and its 90 % symbol-day-cluster interval lie inside [ln 0.8, ln 1.25], and the abs-log calibration gain over the house sigma has p < 0.05.
- **H0 / H1.** As stated. Contradicts iff the cash bucket's interval lies wholly outside the band.
- **Data.** TFTRAIT's 159-203 HO perps (stocks and ETFs; gold tokens, SPYUSDT and the dead CORZ / MARA books excluded); klines and lake bars 2026-07-01 .. 12-29.
- **Weekend.** Excluded: ES is closed on weekends, and the perps' 0.26x weekend bucket has no futures analog.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.200** (own structural).
- **Realistic power.** The interval is narrow (about 0.05 log). The risk is level: an ES cash factor near 2.5 against the perps' 2.05 sits just inside the band. Judged 0.55.
- **Decision changed.** Which session factor the risk engine uses (user): futures-fitted now, or perp-fitted after TRT-TFSESS-L (2027-03).
- **Null teaches.** The perps' off-hour quietness dominates; a perp-only factor is needed.

### 8. OSA-FPHI-TOTAL (FUNDTOT primary): does one constant price the total funding a payer pays?

- **Claim.** A pooled phi is fitted on Bybit allperp IS decile extremes (2025-03 .. 2026-06) so that the summed realised 24 h payer funding equals the summed decay cost. On Binance perps it then keeps ln(sum realised / sum cost) and its 90 % day-cluster interval inside [ln 0.8, ln 1.25], both in the 2021-04 .. 2022 mania-and-bear regime and in 2026-07 .. 11.
- **H0 / H1.** As stated. Contradicts iff the interval lies wholly outside the band on one side in a segment.
- **Comparator.** desk.xs.decay_cost; OSA-FPHI-REFIT (median, 0.40). Its post hoc ratio-of-sums diagnostic (0.85 overstates the total 1.5x, 0.40 understates it 1.4-1.6x) is the reason for this id, and it is why Bybit's holdout is only an arm here: its totals were seen at two phis.
- **Data.** repl2b/fread_bn_origins (3,333 / 3,162 extremes; D-BNFUND21-QA checks the flag's tie rule, FUNDDECAY's pilot lesson); allperp funding for the fit.
- **Arms.** Deribit BTC / ETH; 4 h vs 8 h perps; the 7-day horizon; Binance 2023 .. 2026H1 (information: H-AUD-DECAY's sample); Bybit HO (seen, disclosed).
- **Test.** Day-cluster bootstrap (2,000); symbol-cluster companion.
- **PS-1(d).** On an AR(1) funding null with known phi, the total objective recovers phi; the flag's ties are handled.
- **Prior.** Analyst 0.45. Venues and regimes differ, Binance medians already deviate (+0.41 / +0.17 at 0.40), and totals are driven by persistent rows. 0.45 -> 0.30, capped **0.200**.
- **Realistic power.** Binance-early: 640 day clusters, 35 symbols, half-width about 0.12-0.15 log, power about 0.55. HO about 0.55. Joint about 0.30.
- **Cost break-even.** The funding term in E[R] moving by >= 20 %.
- **Decision changed.** The funding cost line wherever cost feeds E[R] or sizing (a desk.xs version; FUNDDECAY's recommendation to 'use a total-calibrated figure' needs this number).
- **Null teaches.** No single AR(1) constant prices totals across venues and regimes; E[R] needs an empirical per-side table refreshed monthly.

### 9. AUD-SLIPT-P-L (COSTLATE primary, later read)

- **Claim.** In January 2027 pegged entries still cost more than the engine's 1.3 bp in every tier, and each tier's mean is within +-1 bp of COSTAUD's 1.75 / 3.32 / 4.17 bp.
- **H0 / H1.** Some tier at or below 1.3 bp, or outside +-1 bp / every tier above 1.3 bp (symbol-day p < 0.05) and inside +-1 bp. Contradicts iff a tier's ub95 < 1.3 bp.
- **Data.** Lake flow_3s 2027-01-01 .. 31, read 2027-02-03 .. 02-09, before the ~02-10 prune. D-JANFLOW-FEED first.
- **Prior.** Analyst 0.65 -> **0.300** (audit cap). **Realistic power** 0.90.
- **Decision changed.** The per-tier peg slip in E[R] (queue 5; user). **Null teaches.** Nov-Dec peg cost was a holiday-thin-book regime.

### 10. AUD-ER-MEAS-L (COSTLATE, later read)

- **Claim.** In January 2027 the engine's E[R] cost per trend entry, and per gated candidate, stays within +-0.02 R of the cost measured on the 3 s tape (TOST).
- **Prior.** Analyst 0.55 -> **0.300**.
- **Realistic power.** About 40-80 forward entries plus gated candidates; cost sd per entry about 0.01 R: 0.70.
- **Decision changed.** Whether the E[R] cost table needs monthly refresh (desk / user).

### 11. OSA-ERFUND-ROLL (FUNDTOT): which funding term belongs in trend E[R]?

- **Claim.** A trailing-365-day per-side mean of funding paid per trade (V1CCOST's F_R at mark) forecasts the next quarter's per-side total within [0.67, 1.5]. It does so better than the flat full-history mean, in 2021-2023, 2024-2026H1 and the holdout.
- **H0 / H1.** As stated, with quarter-cluster 90 % intervals.
- **Comparator.** AUD-ER-FUND (0.050 / 0.0185 R), OSA-ERFUND-FC (MAE, weak), TRT-TRENDFUND (no per-coin term), PKTAUD's PRIOR_NET_R.
- **Data.** er_fund.parquet (4,941 trades).
- **Prior.** Analyst 0.35. The drag fell from 0.078 R in 2023 to 0.008 in 2026 H1, and a few long-held winners dominate. 0.35 -> 0.233, capped **0.200**.
- **Realistic power.** 0.35 (HO 344 trades in two quarters).
- **Decision changed.** The funding term in trend E[R] and PRIOR_NET_R's margin (user).
- **Null teaches.** Keep a flat per-side mean and label it.

### 12. OSA-FPHI-TOTAL-L (FUNDTOT, later read)

- The parent's total phi, frozen at its run, on lake Bybit crypto perps (55 at the premise), origins 2027-01-04 .. 06-23; read on or after 2027-07-01. Same band rule. Prior 0.200. Power 0.70 (about 1,900 extreme origins).

### 13. OSA-TAKSLIP-L (COSTLATE, later read)

- **Claim.** Per-symbol taker slippage overrides frozen from December 2026 forecast January's per-symbol mean better than the tier mean: error ratio < 0.8 with symbol-cluster ub95 < 1 on the crypto set. TradFi arm (H-TRT-TFSLIP's 0.99) reported.
- **Prior.** Analyst 0.75 -> 0.50, capped **0.200**. **Realistic power** 0.90 (about 200 symbols).
- **Decision changed.** Per-symbol slippage overrides in E[R] (queue 5).

### 14. OSA-PEGCOST-L (COSTLATE, later read)

- The same design for per-coin peg entry cost (H-TRT-PEGCOST, rho 0.91). Prior 0.200 (analyst 0.65). Power 0.85. Decision: per-coin peg slip in E[R] (queue 5).

### 15. REP-USHRVAR-XR (XREGCRY primary): is a coin's cash-hour share its own across regimes?

- **Claim.** TRT-USHRVAR-CRY's statistic (a coin's share of daily realised variance in NYSE cash hours, partial beyond ln sigma, ln turnover, ln age and open |z|) persists across regimes in two rows. Row 1 (llm_in_sample): from 2021-01 .. 2022-12 to 2024-07 .. 2026-06 on Binance 1h, 36 units. Row 2 (clean_holdout): from 2025-07 .. 2026-06 to 2026-07 .. 12-27, 163 units.
- **H0 / H1.** Partial <= 0 / >= 0.2 with lb90 > 0.1 in both rows. Contradicts iff ub95 < 0.1 in a row.
- **Data.** bn1h with the refresh rule; D-BN1H-QA's filler coins (LIT, ICP, AIA, PUMPFUN, AERGO, BNX) excluded.
- **Arms.** Asia-open share; Bybit's 20 lake coins (2021 ..).
- **Prior.** Analyst 0.40 -> 0.267, capped **0.150** (trait across regimes).
- **Realistic power.** Row 1: n 36, SE about 0.18, effect shrunk to 0.21 after a two-year gap: 0.25. Row 2: n 163, SE 0.08: 0.60. Joint **0.15**. Underpowered by design; kept because the brief asked for this cross-regime test and the IS rows are cheap.
- **Decision changed.** None at today's size (CRYSESS: <= 0.19 sigma). It says whether a per-coin session term could ever be licensed.

### 16. TRT-SWEEP-SHARE-L (COSTLATE, later read)

- December per-symbol sweep share ranks January's: partial net of cost and tier >= 0.5 with lb90 > 0.3. Prior 0.150. Power 0.90. V = 1: the per-fill sweep term is immaterial (0.35-0.53 bp).

### 17. TRT-TFPREMKT-L (TFLATE2, later read)

- TRT-TFPREMKT's statistic. The predictor is each lake symbol's 2026 H2 pre-market (07:00 / 08:00 ET) |z| residual; the target is its 2027-01-04 .. 06-25 value. Partial >= 0.3 with lb90 > 0.1. Read on or after 2027-07-06.
- Prior 0.150. Power 0.45 (n 30; D-TF-LAKE30 gave 0.42 at 0.29 and 0.69 at 0.41).
- This is the first cross-regime read of a within-regime pass, and META4's 2 / 13 is the base rate to beat.

### 18. MEC-TFOPEN-SPAN (TFSESSX, post hoc re-test)

- **Claim.** k = 3 house-sigma stops whose first 4 h span 09:30 ET are hit within 4 h at least 3x as often as stops whose window does not span the open (ratio > 3 with day-cluster lb95 > 1.5). Tested on ES / NQ (24 h placements) and IVV / QQQ (cash placements), in IS and HO.
- **Comparator.** SESSIG's post hoc finding (06-09 ET stops 10-20 % vs 0.2-2.4 %) and TFLATE's candidate rule; MEC-TFPREOPEN-L reads the perps in 2027.
- **Prior.** Analyst 0.60 -> 0.20, capped **0.030** (post hoc). **Power** 0.90.
- **Decision changed.** 'No TradFi stop whose first 4 h span 09:30 ET' as a desk rule (user).

### 19. OSA-CORR-2160 (XREGCRY, post hoc re-test)

- **Claim.** On Binance 1h (IS Monday origins 2021-07 .. 2026-05, HO 2026-07 .. 11-16), a 2,160 h all-hour correlation ranks next-720 h stress co-movement better than the live 720 h rule (mean per-origin Spearman gain > 0, week-cluster p < 0.05 in both).
- **Comparator.** STRESSCORR's decomposition arm (+0.004 IS / +0.014 HO on Bybit, p 0.06).
- **Prior.** Analyst 0.45 -> **0.030**. **Power** 0.30 (expected gain about 0.01 against an SE of about 0.006 per segment).
- **Decision changed.** The same-bet rule's window (a risk version; user).

### 20. AUD-STOPCAP-F025-L (KILLFUT, post hoc re-test, later read)

- **Claim.** With the MAE floor at 0.25 sigma, the replayed H-STOP1 cap lies within 0.25 sigma of the q90 adverse excursion of the 6-sigma winners entered 2027-01-04 .. 06-25. The bootstrap 90 % interval of the truth lies inside cap +- 0.25. Read on or after 2027-07-06.
- **Prior.** Analyst 0.60 -> **0.030**. The floor was picked from KILLMON's declared grid after seeing IS and HO.
- **Power.** 0.35 (about 40 winners; q90 SE about 0.3 sigma).
- **Decision changed.** The pending stop-cap choice (user). The floor change itself is a new H-STOP1 registration.

## 7. Exact checks (no prior; registered as descriptive D-ids)

| # | id | question | method | data | decides |
|---|---|---|---|---|---|
| 1 | **D-V1CP-NETALL** | What are v1c' and v1c's Sharpe net of every measured cost applied at once? | Compose the official books with, each at its measured value:<br>(1) per-tier peg slip 1.75 / 3.32 / 4.17 bp in place of the official 3.3 bp (arm: 2.0 / 3.5 / 4.5; per-coin overrides where flow covers);<br>(2) per-tier taker exit 0.36 / 1.46 / 2.91 bp plus per-symbol overrides in place of the flat 2 bp;<br>(3) stop exits at the measured mean stop slip per tier plus er_trades' bar gaps;<br>(4) funding at mark (D-V1C-FUNDMARK);<br>(5) daily rescale turnover (D-V1C-RESCALE);<br>(6) the 13-min hand-over (AUD-LATCOST);<br>(7) FUT at the V3_cost1.5 / V4_cost2 columns and D-FUT-ROLL's Brent roll;<br>(8) arm: the adverse-OFI peg term (MEC-AS1-PEGFILL; double-counts COSTAUD's means, reported as a bound).<br>Each component alone and composed, with the interaction (composed minus the sum of marginals). IS and HO Sharpe, CAGR, max DD. The de-biased S_d3 restated net, and D-V1C-DEBIAS3's FcP odds recomputed at the net expectation. **RB:** zero added cost reproduces book_daily_v1c.parquet to 0 | bookv1 (90d3ae50...), er_fund, costaud / costtrt outputs, trendsr daily_futures | whether the FcP / Fc reads should be judged against a net expectation; whether any cost line must enter the book before a server package (user) |
| 2 | **D-ER-GATE-NET** | How many trend entries does the live E[R] gate block under measured costs and funding, and what did they earn? | PKTAUD's gate replayed on all 4,941 WS16 entries:<br>(a) engine costs (reproduce PKTAUD);<br>(b) measured per-tier and per-symbol costs;<br>(c) (b) plus the flat per-side funding (V1CCOST: longs +0.118 R IS / +0.038 HO).<br>Each at PRIOR_NET_R 0.10 / 0.092 / 0.081 against the live minimum 0.10. Report the share blocked by sleeve, side and tier, the blocked and passed trades' mean R, and sleeve Sharpe | er_trades, er_fund, pktaud.ermeas | the PRIOR_NET_R margin (PKTAUD user item 12e) |
| 3 | **D-V1CP-RISKLIM** | What would the live and paper limits do to the trend sleeves? | A Python port of at-risk's decide_live checks. It must first reproduce RISKIN's 26 live / 913 replay decisions (RB). Replay spec A / B and v1c''s six coins through: max open (3 live / 5 paper), same-direction and cluster cap 3, gross 3x, daily loss 1.5 % / USD 10, stop cap 10 % / 15 %, the sigma cap and the USD 2 minimum lot. Report entries blocked per limit, their mean R, and sleeve and v1c' Sharpe with the limits binding | er_trades, config/risk.yaml (eaf6db4b...), live.rs (7e6255bf...) | whether the limits truncate the book the FcP read judges; which limits to keep as backstops (user) |
| 4 | **D-LIQ-ALL** | Can a paper, replay or backtest stop sit beyond the isolated liquidation price at its actual leverage? | Per trade: L = min(10, max leverage) for live-config replays, `default_leverage` 5 for paper, each MM config's own leverage (20 or 10). mmr = lowest tier from LQ2's snapshots (2026-11-29 / 12-09 / 12-29; older trades take the nearest, disclosed). Gap = (1/L - mmr) - stop distance - tier slip. Report the share beyond, by tier, year and sleeve, over 4,941 WS16 trades, the AI paper book, 913 replay decisions and 14 live trades (RISKIN reproduced). Arm: the account-level move under cross margin at the configured worst case (3 open, max notional) | er_trades, exec decisions, live done, lq2_site_mmr.json | sizing of the queue-00 safety fix (user); the reading if the account is isolated |
| 5 | **D-LIQ-FIX** | What would the fail-closed check (stop + slip <= 1/L - mmr) or L <= 9 cost? | On the WS16 streams and the AI book: trades the check rejects, their mean R, and the sleeves' Sharpe change. For L <= 9: extra margin per position (+11 %) against margin_buffer 1.5 | as D-LIQ-ALL | which fix the user adopts (crate / config) |
| 6 | **D-MM-LIQ** | Do the market-maker configs' USD-loss exits come before isolated liquidation? | mm_illiq20 and mm_multi (leverage 20: liquidation 5 % - mmr away) and the 10x configs (mm_mix20, mm_nvda*, mm_oil_short, mm_weekend*: 10 % - mmr) on mm_replay's 4 days and the MM journals: for each inventory state, the liquidation distance vs the USD-loss exit distance; share of states where liquidation is closer | config/mm*.yaml, mm_replay, journals | MM exit settings (user) |
| 7 | **D-KILL-FUT** | Which futures-sleeve kill rule separates a working sleeve from a losing one, and how fast? | On KILLMON's FUT unit (vol-scaled daily return / TGT on active days, 5,518 days 2005-02-18 .. 2026-06-30; RB: K1 FUT's 0.0012 at 0.47 reproduced). Stationary bootstrap (block 20, 20,000) at Sharpe 0.57 / 0.47 / 0.2 / 0 / -0.3. Rules:<br>(a) K1 FUT as coded;<br>(b) rolling 252-day Sharpe < 0;<br>(c) max DD > 2 x the bootstrap p95 (D-DDP95's method B);<br>(d) Page CUSUM with reference between 0.47 and -0.30, threshold set by simulation for P(false kill within 3 years at 0.47) = 0.10;<br>(e) SPRT 0.47 vs -0.30 calibrated the same way;<br>(f) yearly group-sequential looks.<br>Report P(kill within 1 / 3 / 5 years) and median time. Arms: the 7 class sleeves; era resampling (2005-2015 vs 2016-2026 days) | trendsr daily_futures / daily_sleeves, killmon.k1oc | a FUT-sleeve kill rule if the user wants one beyond K1's crash detector |
| 8 | **D-KILL-BOOK** | Which book-level rule separates S_d3 0.90 from 0 within one to two years? | D-KILL-FUT's rule set on the v1c' analog's daily returns (LIQ6-H PIT-LIQ50, D-V1CP-DD's bootstrap) at S 0.896 / 0.353 / 0 / -0.3 | D-V1C-DEBIAS3 analog | a book-level kill design for the next forward read (user) |
| 9 | **D-SPRT-XREG** | Does KILLMON's SPRT calibration hold across eras? | c calibrated on day blocks from 2020-04 .. 2023-06, operating characteristics read on 2023-07 .. 2026-06 blocks, and the reverse. Drift in P(false kill at +0.10) and in power at -0.30, for spec A and B | killmon.cohort sequences | whether option 5 of KILLMON's decision table is robust (user) |
| 10 | **D-DDMETH** | Which drawdown-threshold method covers forward? | On D-DDP95's 296 streams and 55 families, at p90 / p95 / p99:<br>(A) rolling 3 years (reproduce 13.0 %);<br>(B) stationary bootstrap block 20 (reproduce 7.3 %);<br>(B') blocks 5 / 10 / 40 and Politis-White automatic;<br>(C) iid bootstrap;<br>(D) GARCH(1,1)-t simulation;<br>(E) closed-form expected max DD of a drifted Brownian motion at the trailing Sharpe and vol;<br>(F) (B) at a haircut Sharpe (trailing x 0.5).<br>Report coverage by family, class, crypto vs TradFi and era (origins 2008-2016 vs 2017-2026), and the calibration slope | bookx streams (54d7badb...), ideation14.book | the method for future kill and success thresholds (user; K2 / FcP stay frozen) |
| 11 | **D-COSTOP-ERA** | Is the co-stop ratio stable across crypto regimes? | REP-CORRST-BN's frozen statistic (0.725 / 0.485; co-stop 0.63 / 0.62) and H-AUD-CORR's, split into 2021-04 .. 2022-12, 2023-2024, 2025-2026H1 and HO. Per era: co-stop ratio, share > 0.7, Forbes-Rigobon-adjusted share | bn1h, by1h, stresscorr | sizing a 'one bet in stress' cluster cap by regime (user) |
| 12 | **D-EXT1H-QA** | Are the ext 1h bars fit for TFSESSX? | Alignment (ES / NQ on :00, ETFs on :30), DST, missing hours, half-days, the 17-18 ET break, duplicates; mapping to TFTRAIT's buckets; the first-cash-bar gap definition; house sigma rebuilt on these bars equals sigaud's on a perp test series | data/raw/ext 1h | TFSESSX premise |
| 13 | **D-FUTOPEN-QA** | Is the Monday-row open the Sunday 18:00 ET reopen? | Match rate of daily opens to ES / NQ Sunday 18:00 ET 1h opens (2024-08 ..); markets whose open field is a pit open or a settlement; roll-day gaps | cotx/raw, trendsr/raw, ext 1h | WKCARRY premise |
| 14 | **D-BNFUND21-QA** | Are Binance 2021-22 funding origins usable for a total phi? | Intervals, gaps, payer sign, real24 / real7 coverage, the decile flag's tie rule (FUNDDECAY's pilot inflated extremes 5-6x with a tie-inclusive flag), counts per year | repl2b fread_bn_origins (1fc231be...) | FUNDTOT premise |
| 15 | **D-JANFLOW-FEED** | Will January's 3 s data be there for COSTLATE? | flow_3s coverage 2027-01-01 .. 31 per symbol; the lake prune date and the archive rule; COSTAUD / COSTTRT / SWEEP / PKTAUD inputs present; the reads refuse below 90 % coverage | lake flow_3s, data/archive | COSTLATE premise; COSTREP's extraction decision (queue 10) |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, 2-3 at a time)

**No job may run from 2026-12-30 20:30 UTC to 2027-01-01 02:00 UTC** (the BiG360 scanner window, queue 13). At 07:05 UTC one light slot was busy, with 4.7 GB free RAM.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **LIQALL** (D-LIQ-ALL, D-LIQ-FIX, D-MM-LIQ) and **BOOKNET** (D-V1CP-NETALL, D-ER-GATE-NET, D-V1CP-RISKLIM) | now | light, `--mb 800` / `--mb 1000`, 1 thread; LIQALL under 30 min, BOOKNET 1-2 h | stored trades, journals and configs read only; no process, config or crate touched |
| 2 | **TFSESSX** (D-EXT1H-QA premise; register its five ids; run) with **TFLATE2** and **WKCARRY** registrations (D-FUTOPEN-QA; run REP-SUNGAP-FUT) | next free slot; **later reads registered before 2027-01-04** | light, `--mb 800`; about 1 h each | ext 1h files are small (about 14k rows each); futures daily per market |
| 3 | **COSTLATE** (D-JANFLOW-FEED; register five ids with frozen code) | **before 20:30 UTC today** (January data starts 01-01 00:00) | light, `--mb 800`; registration only, about 30 min | reads 2027-02-03 .. 02-09, before the ~02-10 prune |
| 4 | **KILLFUT** (D-KILL-FUT, D-KILL-BOOK, D-SPRT-XREG, D-DDMETH; register AUD-STOPCAP-F025-L) | today if a slot frees by about 16:00 UTC, else after 01-01 02:00 | light, `--mb 1200`; 2-3 h (KILLMON's simulations took that long) | BOOKX 1.7 M rows; bootstrap paths kept on disk |
| 5 | **FUNDTOT** (D-BNFUND21-QA; OSA-FPHI-TOTAL, OSA-ERFUND-ROLL; register OSA-FPHI-TOTAL-L) | today or after the window; **-L registered before 2027-01-04** | light, `--mb 800`; about 1 h | |
| 6 | **XREGCRY** (D-COSTOP-ERA; REP-USHRVAR-XR, OSA-CORR-2160) | after the window unless a third slot is free | light, `--mb 1200`; about 1.5 h | 180 hourly files, per symbol |

Items 1-3 fit before 20:30 UTC with two slots, and item 4 or 5 with a third. If anything slips, register COSTLATE, TFLATE2, WKCARRY's -L and OSA-FPHI-TOTAL-L between 2027-01-01 02:00 and 01-03, and disclose the first hours of January data as unread.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Confirm the account's margin mode** (queue 00) | - | D-LIQ-ALL's live reading: cross makes it moot at current sizes, isolated makes it live | **high (safety)** |
| 2 | **Disk path** (HF archive pending HF_TOKEN; 24.7 GB of flowmaintain undo copies); the 20 GB floor about 2027-01-13 | frees 18-40 GB | COSTLATE's January flow_3s, every 2027 later read here | **high** |
| 3 | **January flow_3s extraction or archive** before the ~02-10 prune (COSTREP, queue 10) | about 1.5 GB a month | all five COSTLATE reads | **high** (deadline 02-09) |
| 4 | **Longer intraday TradFi history**: 5-10 years of 1h for ES / NQ and about 50 stocks / ETFs. Yahoo keeps 730 days, so ext 1h starts 2024 | about 100-300 MB | per-symbol TradFi traits across regimes (open jump, pre-market, cash share, vol-of-vol), today POW / DUP | medium |
| 5 | **Per-coin premium-index history** (Binance premium index klines, or Bybit index 1h for all perps) | about 50-100 MB | basis centre / dispersion across regimes (TRT-BASISCTR) | low-medium |
| 6 | **Log Bybit's liqPrice** in `positions()` and the margin mode with each entry (crate change) | - | an exact audit of the isolated formula against the venue's own number | medium (after item 1) |
| 7 | TradFi 1h klines refresh (IDEATION-14 gap 1, still open) | 5-10 MB a month | TFLATE2 and REP-SUNGAP-TF-L on about 250 symbols instead of 30 | medium |
| 8 | Earnings calendar (carried) | KB-MB | earnings arms of the open-hour and span tests | low |
| 9 | Off-disk backup of the option history (carried; HF_TOKEN pending) | about 0.7 GB | protects irreplaceable data | **high** (unchanged) |

## 10. Below the cut (kept for later rounds)

- A futures-fitted TradFi session factor in the risk engine: only after REP-TFSESS-ES and OSA-TFSESS-XFER, as a risk version (user).
- A total-calibrated phi in desk.xs: only after OSA-FPHI-TOTAL and its -L read.
- A per-symbol cost override table in E[R]: only after COSTLATE's February reads.
- A replacement kill rule (crypto SPRT, FUT CUSUM) as a new H-WS16 / BOOK version: only after D-KILL-FUT / D-SPRT-XREG and the user's choice.
- Per-symbol TradFi traits across regimes: only with data gap 4.

## 11. Caveats

- **Survival here licenses stop factors and cost lines, not edges.** The five top-ranked replications test mechanical facts with large expected effects. Their priors are high because v4 says such claims survive often, and their value is the factor size they pin down.
- **ES / NQ and the ETFs are not the perps.** A futures market trades 23 h and has no frozen index; ETF bars cover cash hours only. Each specification states what transfers and what does not, and OSA-TFSESS-XFER tests the transfer directly.
- **Bybit's 2026 H2 funding totals were seen** (FUNDDECAY's post hoc diagnostic). OSA-FPHI-TOTAL's verdict rows are Binance, and Bybit is an arm.
- **January is a mild regime change.** COSTLATE's reads are cross-month, not cross-cycle; a pass makes the traits less provisional, not permanent.
- **D-check numbers are replays of 2020-2026 history**: regime mix, day clustering, and today's cost and limit settings. They rank options; they do not predict the forward path.
- **Three post hoc candidates** are priced at 0.03 and disclosed.

## 12. Raw idea index (88)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | TradFi cash-hour excess on ES / NQ 1h | KEEP | REP-TFSESS-ES |
| R02 | 4h session excess on ES / NQ | KEEP | REP-TF4H-ES |
| R03 | open-hour gap on IVV / QQQ / NVDA / TQQQ | KEEP | REP-TFOPEN-ETF |
| R04 | futures-fitted session factor on perps | KEEP | OSA-TFSESS-XFER |
| R05 | span-09:30 stop rule on new instruments | KEEP | MEC-TFOPEN-SPAN |
| R06 | Sunday reopen gap on 21 years of commodity futures | KEEP | REP-SUNGAP-FUT |
| R07 | Sunday reopen on perps in 2027 | KEEP | REP-SUNGAP-TF-L |
| R08 | TradFi cash-hour audit in 2027 | KEEP | AUD-SIG-TFSESS-L |
| R09 | pre-market trait in 2027 | KEEP | TRT-TFPREMKT-L |
| R10 | total-calibrated phi on Binance 2021-22 and HO | KEEP | OSA-FPHI-TOTAL |
| R11 | total phi in 2027 | KEEP | OSA-FPHI-TOTAL-L |
| R12 | rolling per-side trend funding term | KEEP | OSA-ERFUND-ROLL |
| R13 | per-tier peg slip in January | KEEP | AUD-SLIPT-P-L |
| R14 | E[R] costs vs measured in January | KEEP | AUD-ER-MEAS-L |
| R15 | per-symbol taker overrides in January | KEEP | OSA-TAKSLIP-L |
| R16 | per-coin peg cost in January | KEEP | OSA-PEGCOST-L |
| R17 | sweep share in January | KEEP | TRT-SWEEP-SHARE-L |
| R18 | crypto cash-hour share across regimes | KEEP | REP-USHRVAR-XR |
| R19 | 2,160 h correlation window on Binance | KEEP | OSA-CORR-2160 |
| R20 | stop-cap 0.25 floor in 2027 | KEEP | AUD-STOPCAP-F025-L |
| R21-R35 | v1c' net of all costs; E[R] gate on measured costs; live limits on the trend sleeves; stops vs liquidation on all trades; the fix's cost; MM configs; futures kill rules; book kill rules; SPRT across eras; drawdown-threshold methods; co-stop ratio by era; ext 1h QA; futures open QA; Binance 2021 funding QA; January flow feed | D | D-V1CP-NETALL, D-ER-GATE-NET, D-V1CP-RISKLIM, D-LIQ-ALL, D-LIQ-FIX, D-MM-LIQ, D-KILL-FUT, D-KILL-BOOK, D-SPRT-XREG, D-DDMETH, D-COSTOP-ERA, D-EXT1H-QA, D-FUTOPEN-QA, D-BNFUND21-QA, D-JANFLOW-FEED |
| R36 | single stocks vs index ETFs at the open | VAR | REP-TFOPEN-ETF arm |
| R37 | ES / NQ 09:00 ET bar without a gap | VAR | REP-TFOPEN-ETF arm |
| R38 | post-holiday reopens | VAR | REP-SUNGAP-FUT arm |
| R39 | equity-index / FX / rates Sunday gaps | VAR | REP-SUNGAP-FUT arms |
| R40 | Deribit; 4 h vs 8 h total phi | VAR | OSA-FPHI-TOTAL arms |
| R41 | Binance 2023-26 totals | VAR | OSA-FPHI-TOTAL arm (information) |
| R42 | TradFi per-symbol slippage overrides | VAR | OSA-TAKSLIP-L arm |
| R43 | Asia-open share; Bybit lake coins | VAR | REP-USHRVAR-XR arms |
| R44 | 1,440 h window | VAR | OSA-CORR-2160 arm |
| R45 | 0.5 sigma floor | VAR | AUD-STOPCAP-F025-L arm |
| R46 | per-class futures kill rules | VAR | D-KILL-FUT arm |
| R47 | leverage capped at 9 | VAR | D-LIQ-FIX arm |
| R48 | cross-margin shared pool worst case | VAR | D-LIQ-ALL arm |
| R49 | adverse-OFI peg term; FUT cost multiple | VAR | D-V1CP-NETALL arms |
| R50 | crypto vol-of-vol on Binance 2021-24 | DUP | REP-VOV-BN |
| R51 | RS flag across 2021-26 | DUP | H-AUD-RSF, H-REP-RSF-BN |
| R52 | co-stop ratio on Binance since 2021 | DUP | REP-CORRST-BN |
| R53 | weekend central sigma audit | DUP | AUD-WKM, -L |
| R54 | per-coin weekend trait | DUP | TRT-WKND-COIN, -L |
| R55 | basis centre / dispersion later reads | DUP | TRT-BASISCTR-L, TRT-BASISSD-L, TRT-BASISCTR-TF-L |
| R56 | TradFi open jump per symbol 2027 | DUP | REP-TFGAP-L |
| R57 | TradFi vol-of-vol 2027 | DUP | REP-VOV-TF-L |
| R58 | TradFi per-symbol cash trait | DUP | TRT-TFSESS-L |
| R59 | mark / last gap and wick avoidance | DUP | H-FWDREP-MARKGAP, H-FWDREP-WICK |
| R60 | stop-slip tails by listing age | DUP | AUD-STL-AGE, AUD-STL-EST35 |
| R61 | trend funding later read | DUP | AUD-ER-FUND-L |
| R62 | jump gate replications | DUP | H-REP-D3PX-BN, H-REP-D3SE-BN |
| R63 | liquidation burstiness | DUP | H-TRT-LQBURST-L |
| R64 | AS1 / peg-fill later reads | DUP | MEC-AS1-PEGFILL-L, REP-AS1-MID-L, REP-AS1-SPOT-L |
| R65 | TradFi slippage level | DUP | H-AUD-TFSLIP-L |
| R66 | v1c' vol / correlation forward; crypto kill OC | DUP | AUD-V1CP-VOL-L, AUD-V1CP-CORR-L, D-KILL-COHORT, D-KILL-SEQ |
| R67 | range-HAR on crypto daily | LOW | monitoring only (FUTPANEL) |
| R68 | TAILX on Binance with filler fixed | LOW | 4h stop unit pooled either way |
| R69 | D3 gate in 2021-23 | LOW | confirmed, nothing to change |
| R70 | pre-market pooled level on ES | LOW | already correctly scaled |
| R71 | min_obs fail-closed history | LOW | not journaled (RISKIN fix first) |
| R72 | slot_replacement_hurdle wiring | LOW | config decision |
| R73 | 'one bet in stress' overlay on v1c' | LOW | six coins already one cluster |
| R74 | crypto US-open trait across regimes | LOW | parent inconclusive, immaterial |
| R75 | option-implied inputs / option monetisation | EXH | META3 |
| R76 | range-based crypto vol normaliser for v1c | EXH | VOLMON |
| R77 | macro for TradFi session vol | EXH | XMACRO |
| R78 | COT positioning in a futures kill rule | EXH | COTRISK |
| R79 | crypto session share as a weekly XS predictor | EXH | crypto XS (0.02) |
| R80 | VIX > 30 cluster correlation 2027 | POW | few days |
| R81 | per-symbol TradFi traits on six long instruments | POW | n 6 |
| R82 | v1c' drawdown against its band | POW | one path |
| R83 | basis-centre trait on BTC / ETH | POW | n 2 |
| R84 | longer intraday TradFi history | DATA | gap 4 |
| R85 | per-coin premium-index history | DATA | gap 5 |
| R86 | Bybit liqPrice logging | DATA | gap 6 |
| R87 | earnings calendar | DATA | gap 8 |
| R88 | stress-hour same-bet estimator | CLOSED | OSA-CORR-STRESS contradicts |
