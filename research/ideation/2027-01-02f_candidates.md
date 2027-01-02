# IDEATION-27 2027-01-02f: the size of the tier haircut, the forgetting rate of the biases ledger, bar-offset tranching for the server, V11's vol forecast in high-VIX weeks, order-book refill after forced flow, the real-rate exposure across regimes, and spot-led moves read forward (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the thirteenth round priced under charter v4. Section 7 lists 12 exact checks (D-ids) that need no prior. **No heavy job may start inside the BiG360 nightly window (about 21:00 .. 01:30 UTC).** Programmes run at `--mb 600-700`, light slots, at most two at a time, and yield to desk loops (the biases loop was starved 10:05-12:40 UTC today). This round was written 14:05-15:20 UTC on 01-02; its pilot was one light count script and one power script under the governor (peak well under 600 MB). **No deadline binds** (no forward id here reads a window that has started, except DIR-SPOTLED-F, whose 2027 window opens 2027-01-04 and must be registered before then or moved to 2027-02-01 .. 07-31, section 8).

**Provenance.**
- **Inputs read:**
  - CLAUDE.md, the charter v4 paragraph of research/PIPELINE.md and research/reports/meta4_2026-12-30.md (caps as restated in the round's brief);
  - research/PIPELINE.md as of 14:11 UTC (running: DEADZ and this round; **DEADZ landed on origin at 3307758 during this round**: PH-V11-DEADZ-0509 inconclusive, mean drift-demeaned z -0.0342 vs lines -0.0667 / +0.0574, all of it from 2008; OVL-V11-DEADZ-F registered forward, read on or after 2028-01-15; read before commit and folded into the mined-out list); every Done row dated 2027-01-02 (CTRPTY, TRCROWD, ROBTIME, XSFUT, CONVX, BKTIER, MACRODEC, the desk-ops row, IDEATION-26, LATERBK, DESC25, V11CAP, CRLEAD, VRPTR, V11SIG, FUTPC, FUTHZ, BETATR, V11VT, CHML, IDEATION-25, V11HRP, FRAGIL, SPECQ, LEADS, CHREST, SIDEH, FLOWPTS + CHMOM, MLFILT, IDEATION-24, TFMRV, TFFDIV, DRVEXT, CLUSBR, CLUSEXIT, WKDGAP, SPECLIQ, VIXTIE, LOOPHYB, LATERRUN, IDEATION-23, DCHK22, OIEXH, TFFNQ, TSTOPBY, EUHOL, D-BYSTREAM-P + BYBOOK, BTCNQ2, MACROPC, WKIEV);
  - IDEATION-26 (research/ideation/2027-01-02e_candidates.md) and IDEATION-25 (2027-01-02d), whose structure and CSV columns this file follows;
  - research/hypotheses.yaml (2,431 distinct ids by the three id formats grepped: top-level keys, `id:` fields and nested keys), research/hypotheses_results.jsonl (5,162 rows) and research/ledger/forward_reads.yaml, read in place (not edited); verdict rows of the closest ids quoted as seen (H-RL2, H-WS16-7, H-LIQ-4, H-AS1, H-AS2, H-F2, H-FPT-2, H-SCALE-5, H-WS10-11, H-TRX-1, H-OF7, H-CB-ST1, AUD-V11-VOLCAL);
  - data/research/bktier/res.json (BKTIER's published per-origin eligible / selected counts and line families; no stream return was read), src/ai_trader/research/biases.py's header in research/live/BIASES.md (half-lives 60 d fast / 180 d otherwise).
  - Every id and programme name below was grepped in the registry, research/hypotheses_pending, the ledger, PIPELINE, research/ideation (rounds 1-26) and the data/research and src/ai_trader/research folder names: none collides. (OFFSET, FORGET and VOLSTATE were first drafts; each is a substring of registry text, so they became TRANCHE, HLAUD and VIXST.)
- **Light pilot** (`.venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name ideation27`, rc 0). It returned **schemas, counts and spans only**:
  - BOOKX streams eligible at the **unprinted origins 2010-07 .. 2018-07** (36 months of history before T - 6 months and alive at T): 88 / 158 / 163 / 178 / 180 / 191 / 193 / 196 / 196 (families COTX 62-78, TRENDSR 59-62, XTA 26-41, XSEQ 10-12 from 2015, FUNDX 3); BKTIER's printed origins 2019-07 .. 2025-07 had E 196-295 and S 4 / 9 / 24 / 14 / 10 / 32 / 18;
  - lake liquidations: 154,288 rows (2026-11), 497,297 (2026-12), 11,549 (2027-01 so far); schema symbol, event_ts, side, price, size, known_ts;
  - flow_1m: 54 days each for linear and spot (2026-11-07 .. 12-31; flow_3s holds 56 days to 2027-01-02, 19 GB); **239 linear and 20 spot symbols** on a mid-window day; the flow_1m schema carries buy / sell notional, n_buy / n_sell, max_trade, spread_bps, micro_bps, obi_l1 .. obi_100, depth_bid / ask_25 / 100, ofi, book_span_bps, book_cov;
  - Bybit 1h bars (lake): 20-25 symbols a year 2021-25, 92 in 2026, no spot symbols; Bybit 5m bars: one symbol 2020-26;
  - bn1h (data/research/casclong/bn1h): 180 perps; BTC 2021-01-01 .. 2026-12-28, 52,512 hours, columns ts, OHLC, c15, qv, bq (taker buy quote volume), n, oi;
  - FRED on disk: DFII10 2003-01-02 .. 2026-12-03, VIXCLS 1990-01-02 .. 2026-12-03, T10YIE to 2026-12-04, DGS10 to 2026-12-03;
  - xsfut/sleeve_stream.parquet (1,408 weekly rows: net, gross, cost), futtail/v11_official.parquet (5,677 daily rows), bystream/stream.parquet (11,746 trades).
  - **No outcome of any candidate was computed:** no return, Sharpe, correlation, slope, variance, depth path or touch rate.
- **Power script.** `power.py` (scratchpad, governed, rc 0) turns the noise levels printed by today's programmes into realistic powers (effects shrunk by a third, the widest-family line at z about 2.1, joint clauses, then DCHK22's 0.5 haircut). Its inputs are listed per candidate; section 6 quotes its outputs.
- **Seen before writing (disclosed):**
  - **BKTIER:** D +1.913 vs line +1.884 (famperm q50 1.33, q95 1.88; random q50 0.80); sr_S pooled +0.27, sr_E -1.51; per-origin counts above; stricter p < 0.05 and a 6-month window 'do better', dropping the holdout clause or ranking by IS Sharpe 'do worse' (printed as arms on 2019-25, no numbers quoted here); HO +4.03 vs 4.05; 'tier streams forward-earn about +0.3 Sharpe whatever their IS Sharpe'; every stream family designed 2026-11-27 .. 12-22. **No origin before 2019-07 was replayed, and no slope of forward Sharpe on IS Sharpe was printed.**
  - **ROBTIME:** per-market 3-year-block Spearman -0.189 (class-level reversal); the trailing-record filter no better than random drops. **H-TRX-1** (strategy momentum, 4h pairs): slope -0.047, t -0.85 IS; HO flat.
  - **MACRODEC:** no mean smile; residual variance in big equity months about 2x (BP p 0.0006); futures sleeve loads +0.235 (t 2.9) on real-rate changes (v1c weekly, 2021-26). **V11VT / AUD-V11-VOLCAL:** V11's weekly variance ratio 0.966, inconclusive. **H-RL2:** across assets, high-vol states realise *below* the forecast (crypto high-minus-low log RV ratio -0.22 IS, -0.31 HO).
  - **XSFUT:** sleeve net Sharpe +0.396 (2005-26H1), HO -0.72 on 26 weeks. **CONVX, BETATR, CTRPTY, VRPTR, CRLEAD** bearings as in PIPELINE.
  - **Microstructure neighbours:** H-AS1 (large-OFI candles toxic) supports; H-AS2 (liquidity withdrawal precedes moves; LIQPIT events, 866 event hours) inconclusive; H-F2 (depth beyond the touch adds nothing over L1) contradicts; H-SCALE-5 (depth falls more than modelled in top-RV hours) contradicts; H-LIQ-4 (bar-close implementation shortfall) inconclusive; H-OF7 (liquidation clusters continue over 60 min, forward) inconclusive; H-WS10-11 (trade-sign memory, transient impact) supports; H-WS16-7 (missed pegs are the runners) contradicts.
  Where a candidate's target or its neighbour was seen, it says so and either moves to data nobody read or is priced as what it is (section 5).
- Files: this report and `research/ideation/2027-01-02f_top20.csv` (IDEATION-26's columns; `judged_power` is the realistic power after DCHK22's haircut; `before_2030_utc` states the launch window).

## 0. Summary

- **Raw ideas screened: 68.** 13 are specified candidates (section 6). 12 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate | 13 |
| D | exact check: a premise, census, power table or decomposition (section 7) | 12 |
| VAR | folded into a kept candidate as an arm or null family | 12 |
| DUP | registered id, finished or running programme, forward read | 13 |
| EXH | on the mined-out list (section 4a) | 8 |
| LOW | no decision would use the answer | 3 |
| COST | cost break-even unreachable at our fees | 1 |
| POW | underpowered on the data on disk | 3 |
| DATA | needs a download first (section 9) | 3 |
| SEEN | its target or data already seen | 0 (seen leads re-asked on unseen data are KEEP at post hoc prices) |

- **Seven programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-26).

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | start |
|---|---|---|---|---|---|---|---|---|
| 1 | **TIERSHR**: how much of a tier stream's IS Sharpe survives (the haircut BKTIER's bearing asks for, as a number), replayed on the nine origins 2010-07 .. 2018-07 nobody printed; BKTIER's primary replicated there; the honest power of the stricter-rule arms | MEC-TIER-SHRINK-1218 | 0.260 | 3 (+2 D) | 0.49 | 0.08 | **0.91** | any free slot |
| 2 | **HLAUD**: is the biases ledger's forgetting (half-life 60 d fast / 180 d otherwise) shorter than the persistence of stream performance supports? | AUD-BIAS-HALFLIFE | 0.300 | 1 (+1 D) | 0.30 | 0.07 | **0.80** | any free slot |
| 3 | **TRANCHE**: how correlated are spec A books built on 4h bars offset by 0-3 h (timing luck), is the 00-UTC book lucky, and does the XS sleeve's rebalance weekday matter (server deployment design) | MEC-SPECA-OFFSET-RHO | 0.200 | 3 (+2 D) | 0.43 | 0.09 | **0.62** | any free slot, 02:00-20:00 UTC |
| 4 | **BOOKRES**: does the book refill faster, and does price keep less of the move, after forced flow (liquidation bursts) than after equal-size voluntary shocks? (flow_1m, passive later reads) | MEC-LIQ-BOOKRES | 0.233 | 2 (+1 D) | 0.40 | 0.04 | **0.53** | any free slot |
| 5 | **VIXST**: does V11 realise more variance than it targets in high-VIX weeks (MACRODEC's variance smile as a sizing input), and does a VIX-state scale pay? | AUD-V11-VIXCAL | 0.200 | 2 (+1 D) | 0.23 | 0.03 | **0.42** | any free slot |
| 6 | **REALRT**: is the futures sleeve's real-rate loading a trait of V11 across 2005-09, 2010-18 and 2019-26 (unprinted before 2021)? | TRT-V11-RRBETA-XREG | 0.150 | 1 (+1 D) | 0.15 | 0.02 | **0.22** | any free slot |
| 7 | **SPOTLED**: do spot-led moves (spot takers leading, perp premium flat) continue more than perp-led ones? Read forward on flow_1m | DIR-SPOTLED-F | 0.030 | 1 (+1 D) | 0.03 | 0.00 | **0.05** | register before 2027-01-04 or shift the window |

- **What the screen found before any test:**
  1. **Gap analysis (section 4a).** Today's 20 programmes closed most of what the last rounds opened. What they left is a set of **sizing and procedure numbers** the desk now needs and nobody has measured: the size of the tier haircut (BKTIER said 'heavily', not how much), the forgetting rate the biases ledger uses (60 / 180 d, never audited, while ROBTIME, BKTIER and H-TRX-1 all point to weak or negative persistence), how lucky a single bar alignment is (the server plan runs one clock), and whether V11's vol forecast is calibrated across equity-vol states (MACRODEC's variance smile). In microstructure the flow programmes (F1-F5, AS1 / AS2, OF1 / OF6 / OF7, PART, OFX, WS10, SCALE, LIQ-4) covered imbalance, toxicity, impact laws, trader types, capacity and bar-close shortfall; **nobody measured resilience** (how fast depth refills) or the information content of forced vs voluntary flow, and nobody used the **spot half of the flow collector** (20 spot symbols) as an actor signal.
  2. **Mined out (EXH, section 4a):** carry; the options calendar; option-state trend timing; COT direction and crowding; V11 risk budgeting (HRP / VT / CAP), horizons, signal shape, PCs, persistence filters, XS tilt, dead zone (DEADZ: 2008 alone); card points; retail long / short and the OI quadrant; stop-burst direction; macro smile and tail; stablecoin gating (H-FU1, H-WS08-7, H-CB-ST1); funding-settlement pressure (the FS cells, H-FS / STRANGE1); strategy momentum (H-TRX-1). This round proposes nothing in those cells.
  3. **BOOKX's pre-2019 years are an unprinted laboratory for the tier.** 163-196 streams are eligible at each annual origin 2012-18 (88 at 2010, 158 at 2011): as many as at BKTIER's origins. They are llm_in_sample and the universe carries design-time hindsight (every family was designed in 2026-11/12), as BKTIER's were.
  4. **flow data are all clean holdout.** flow_3s / flow_1m start 2026-11-07; there is no llm_in_sample segment. Following H-AS1 / H-AS2 / H-LIQ-4, microstructure claims split Part A (2026-11-08 .. 12-05) / Part B (12-06 .. 2027-01-01) and add a passive later read on 2027 H1. **Every flow statistic here is built on flow_1m (permanent) or the liquidations table, so the later reads survive flow_3s pruning** (the flow_3s keep decision stays the user's).
  5. **The stricter tier arms cannot be powered on disk** (section 6, item 11; D-TIERSTRICT-POWER): a 0.3 Sharpe difference between two small books needs about 44 years of paired daily returns for t = 2; stream-level designs on the nine unprinted origins reach power 0.07. The honest design is in the file, with the advice not to launch it unless the D-check finds a design above 0.25.
- **Recommended first two** (section 8): **TIERSHR** (D-TIERSHR-P, D-TIERSTRICT-POWER; `--mb 700`, about 1 h, streams precomputed) and **HLAUD** (D-HLAUD-P; `--mb 700`, about 1 h). Then TRANCHE (spec A engine per offset; `--mb 700`, 02:00-20:00 UTC) and BOOKRES (one symbol-day at a time; `--mb 600`).
- **Expected yield, honestly.**
  - The 13 priors sum to **2.03** under v4 (IDEATION-26: 1.93); only three ids are edge kinds (0.03 each), because this round favours measurement and audit questions the desk will act on.
  - Weighted by realistic power (the power script: effects shrunk by a third, widest-family lines, joint clauses, DCHK22's 0.5 haircut), they sum to **0.33**. Today's lesson was that ideation powers ran 3-10x optimistic; these are computed against the widest calibrated line and are meant to be the premise's upper end, not its middle. Apply META4's 1.4x single-id error to any one power.
  - Read it as **about one strict support in three rounds of this size**, inconclusive as the modal outcome, and the value mostly in the null: each primary names what the desk does on a null (size tier streams at the pooled +0.3 prior; lengthen the ledger's memory; run one clock; keep the 60-min cascade blackout; keep V11's vol target).
  - Kinds: audit 3, mechanical 5, replication 1, trait 1, overlay 1, direction 1, post hoc 1: ten measurement and three edge ids. **A strict survival on a measurement kind is not an edge**: each licenses a sizing number, a ledger setting, a deployment design, an execution rule or a context line.

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across, audit 0.30, own structural 0.20 | **One replication is claimed:** REP-BOOKTIER-1218 re-asks AUD-BOOKTIER-WF (supports, fragile) on nine unprinted origins with frozen code: min(0.30 / 1.5, 0.50) = 0.20.<br>**Counter-readings disclosed:**<br>- MEC-TIER-SHRINK-1218: the 'flat +0.3' shape was seen on 2019-25 (BKTIER's bearing), so the claim (slope's upper band < 0.50) is plausible: analyst 0.50 -> 0.333, capped **0.26**. Read as an audit of the desk's sizing haircut it would cap at 0.30 (0.26 binds either way).<br>- AUD-BIAS-HALFLIFE audits a desk number (the ledger's half-lives): analyst 0.45 -> **0.30** (cap binds). Neighbours ROBTIME / BKTIER / H-TRX-1 make short memory unlikely to win; the claim is the direction those neighbours suggest, hence the high analyst prior.<br>- AUD-V11-VIXCAL: H-RL2 found the *opposite* sign for assets (high-vol states realise below forecast) while MACRODEC found V11's residual variance doubles in big equity months: a two-sided prior, analyst 0.30 -> 0.20.<br>- MEC-SPECA-OFFSET-RHO 0.30 -> 0.20; AUD-SPECA-ALIGN (audit of reported numbers) 0.15 -> 0.10; MEC-XSSLV-DAYLUCK 0.20 -> 0.133; MEC-LIQ-BOOKRES 0.35 -> 0.233; MEC-LIQ-PERMIMP (seen neighbour H-OF7) 0.25 -> 0.167.<br>- TRT-V11-RRBETA-XREG is a cross-regime trait (three periods) with a seen 2021-26 neighbour: analyst 0.35 -> 0.233, capped **0.15**. |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | OVL-V11-VIXSCALE (overlay, 0.03); DIR-SPOTLED-F (direction, forward, 0.03); PH-TIERSTRICT-1218 (post hoc: the stricter arms were seen on 2019-25, **a seen lead re-asked on unseen years stays post hoc**, 0.03). No 'X beyond Y' id this round (AUD-BIAS-HALFLIFE compares memories of the same series, not an exogenous predictor beyond Y's history; its comparator is the full-history mean, section 6) |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even in Sharpe, R per trade or minutes |
| IP-1 uses the premise pilot's power | Every judged power is the power script's output (section 0), to be replaced by the premise's real-noise simulation. Thin holdouts get an IP-1 later read if the premise's HO power is below 0.5: BOOKRES (2027 H1 on flow_1m), TRANCHE (needs the bn1h refresh, gap 4), VIXST / REALRT (FRED refresh, gap 3). TIERSHR has no registrable later read (bookx.forward marks 46 of 322 streams; BKTIER's power 0.01) |
| PS-1(d): null simulation of the registered metric with the real design | **No naive rule is proposed for a verdict; every rule names at least two null families; the line is the widest** (today's census of miscalibration: single null families falsely passed in almost every programme; bare t, bare D > 0 and q05 / q95 lines failed; CONVX's shifted families destroyed the property being measured). **Per programme:**<br>- **TIERSHR**: for the slope, (i) **family-clustered bootstrap** over (family x origin) cells, (ii) **within-family stream-label permutation** of IS Sharpes (centre b = 0, keeps family mix), (iii) **planted worlds** with forward Sharpe = intercept + b_true x IS Sharpe + the real residual structure, b_true in {0, 0.3, 0.5}: the rule must call support <= 5 % at b_true = 0.5 (boundary) and report power at 0 and 0.3; (iv) an origin-block bootstrap (whole forward windows); for the replication, BKTIER's four families frozen (random, random-persistent, famperm, centred bootstrap), widest line;<br>- **HLAUD**: (i) **equal-accuracy worlds** (each stream's daily returns block-shuffled in time with 63-day blocks: every half-life equally uninformative), (ii) **planted-persistence worlds** (stream means follow an AR(1) with a 60-day half-life: the rule must prefer 60 d there), (iii) **planted-constant worlds** (fixed stream means: the rule must prefer the full-history mean), (iv) month-block bootstrap across streams; DM-style t as a diagnostic only (MACROPC: bare DM falsely contradicts 21-32 % in nested comparisons);<br>- **TRANCHE**: (i) a **30-day stationary block bootstrap** of the 4-dimensional daily P&L vector (keeps cross-offset dependence), (ii) **trade-cluster bootstrap** (trades as units, overlapping offsets' trades resampled together), (iii) **planted worlds** with a known cross-offset correlation of 0.80 built from the real P&L by mixing a common and an idiosyncratic component (boundary calibration), (iv) for the alignment audit, **random relabelling of which offset is 'reported'** (the 00-UTC book vs a random offset, 4! labellings x bootstrap);<br>- **BOOKRES**: (i) **matched voluntary shocks** (same symbol, same hour-of-week, same decile of |1-min return| and of pre-shock depth, no liquidation within 30 min), (ii) **event times shifted by 1-7 days at the same minute of day** (keeps the intraday depth profile), (iii) **symbol-day block bootstrap**, (iv) **planted no-difference worlds** (liquidation labels re-drawn among shocks of equal size); H-AS2's event definition reused, its control design extended;<br>- **VIXST**: (i) **VIX shifted by >= 104 weeks** (keeps its persistence, destroys alignment), (ii) **planted calibrated worlds** (V11's weekly returns rescaled to its own ex-ante vol with Student-t innovations fitted to the real kurtosis: realised / forecast independent of VIX), (iii) 8-week block bootstrap, (iv) **ES-EWM-vol state** as a second conditioner (not a family); for the overlay, **random-state scalings** matched in scaled share and size (V11CAP's lesson: any reweighting moves Sharpe a little) and the centred week bootstrap;<br>- **REALRT**: (i) **ΔDFII10 shifted by >= 104 weeks**, (ii) **planted zero-beta worlds** (V11 residuals after ES and ΔT10YIE, re-paired with ΔDFII10 from a random block), (iii) 8-week block bootstrap, (iv) **vol-standardised returns** (VIXTIE: no slope across vol states without it) with raw log-return slopes as an arm;<br>- **SPOTLED**: (i) **spot-share series shifted by >= 7 days per coin**, (ii) **label swaps within coin x week**, (iii) coin-day block bootstrap, (iv) a **BTC-hedged** arm (continuation net of the market's day) |
| PS-1 premise step (RB-1 reproduction) | TIERSHR reproduces BKTIER's 2019-07 origin (E 196, S 4, the four TRENDSR streams) and its pooled D before extending backwards; HLAUD reproduces the biases ledger's EW weights on one rule (research/biases.py) and ROBTIME's feed (futtail/weekly_market_sleeve sha a5b395f81075b5e5); TRANCHE reproduces EDGE20's 560 / 469 / 790 / 131 closed trades on offset 0 and XSFUT's sleeve net Sharpe +0.396 on Friday rebalances; BOOKRES reproduces H-AS2's 866 event hours on LIQPIT's minute cache; VIXST reproduces V11's official IS Sharpe 0.379 (2010-26H1) and AUD-V11-VOLCAL's VR5 0.966; REALRT reproduces MACRODEC's +0.235 loading (2021-26) before extending backwards |
| PS-1 proxy rule (b) | Named proxies: BOOKX streams as recorded (their own costs); V11 on yfinance continuous contracts and cash-index proxies (TRENDSR's caveats); EDGE20's Binance stream (bn1h) for spec A; Bybit flow_1m for depth and taker flow; Bybit liquidations (lake) for forced flow; VIXCLS and DFII10 from FRED by effective_ts |
| TW-1 | Nothing is tuned on outcomes: BOOKX's frozen 3a rule; annual origins 1 July 2010-18; 12-month forward windows; IS Sharpe winsorised at +-3; half-lives {30, 60, 180, 365, 730} d and the full-history mean; 90-day targets; offsets 1, 2, 3 h; Monday-Friday rebalance days; p99 of the symbol's trailing-7-day minute liquidation notional; 10-minute refill horizon and 60-minute permanence horizon; VIX terciles on a trailing 156-week window; weekly ΔDFII10; spot share above the coin's trailing 30-day median |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | No return claim among the measurement ids: `tier3a_eligible: false`. OVL-V11-VIXSCALE and DIR-SPOTLED-F could be tier 3a only after a clean holdout pass net of every cost |
| Principle 1 | Nothing here reads LLM decisions. Every id tests deterministic rules (BOOKX's streams and tier rule, the biases ledger's weighting, spec A, V11, the XS sleeve) or data |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| BOOKX stream file | data/research/bookx/streams.parquet (sha16 54d7badbf0b34857, IDEATION-26) | 323 streams; **eligible at 2010-07 .. 2018-07: 88, 158, 163, 178, 180, 191, 193, 196, 196** (COTX from 2011, XSEQ from 2015) | TIERSHR (nine unprinted origins), HLAUD |
| BKTIER results | data/research/bktier/res.json | printed origins 2019-07 .. 2025-07: E 196-295, S 4-32; line families random / random_persistent / famperm / boot_centred | RB-1 for TIERSHR; seen list |
| V11 official stream | futtail/v11_official.parquet (ad42297d491488d7) | 5,677 daily rows 2005-01-04 .. 2026-12-22 | VIXST, REALRT |
| V11 per-market weekly sleeve | futtail/weekly_market_sleeve.parquet (a5b395f81075b5e5) | 1,144 weeks x 46 markets (IDEATION-26) | HLAUD (second panel), REALRT class arm |
| XS sleeve | xsfut/sleeve_stream.parquet | 1,408 weekly rows (net, gross, cost) | TRANCHE (RB-1; the weekday books need XSFUT's engine) |
| spec A Binance stream inputs | data/research/casclong/bn1h (180 perps) | BTC 2021-01-01 .. 2026-12-28 (52,512 h); ts, OHLC, c15, qv, bq, n, oi | TRANCHE (offset 4h bars built from hours) |
| Bybit-only stream | bystream/stream.parquet | 11,746 trades | HLAUD crypto arm |
| flow_1m (permanent) | data/lake/flow_1m venue=bybit category=linear / spot | 54 days each (2026-11-07 .. 12-31); **239 linear, 20 spot symbols**; depth_bid / ask_25 / 100, spread_bps, obi_*, ofi, buy / sell notional, book_cov | BOOKRES, SPOTLED; later reads accrue from the collector |
| flow_3s | data/lake/flow_3s | 56 days, 19 GB (pruned by the storage budget) | not needed by any statistic here (arms only) |
| liquidations | data/lake/liquidations venue=bybit | 2026-11: 154,288 rows; 2026-12: 497,297; 2027-01: 11,549 (so far) | BOOKRES (forced-flow events) |
| FRED | data/research/macro | VIXCLS to 2026-12-03; DFII10 to 2026-12-03; T10YIE to 12-04 | VIXST, REALRT (HO to 12-03; later reads need a FRED refresh, gap 3) |
| Bybit 1h bars (lake) | bars venue=bybit freq=1h | 20-25 symbols a year 2021-25, 92 in 2026; no spot | SPOTLED's perp-premium input (mark / index 1h also on disk) |
| stocks, spot history | - | no Binance / Bybit spot klines with taker volume before 2026-11 | SPOTLED has no IS; DATA (gap 1) |

## 3. Method

- **Generation.** Seven directions, each walked against the data on disk, the done list, the running items (DEADZ, this round) and the mined-out list:
  1. **the gap analysis first** (section 4a): what today's 20 programmes left, and the numbers their bearings ask for but did not measure;
  2. **sizing and risk questions the structural findings raise**: BKTIER's 'haircut heavily' (how much?), MACRODEC's variance smile (is V11's vol forecast calibrated across VIX states?), MACRODEC's real-rate loading (a trait or a 2021-26 accident?), the server plan's single clock (timing luck);
  3. **procedure numbers the desk uses without an audit**: the biases ledger's half-lives; the 60-minute cascade blackout (R-FLOW-2) as far as book refill bears on it;
  4. **microstructure with passive forward reads**: resilience and the information content of forced flow (flow_1m + liquidations); the spot half of the collector;
  5. **the regime / actor view**: forced vs voluntary flow, spot vs perp takers;
  6. **robustness over time**: memory length (HLAUD) and alignment luck (TRANCHE) as two forms of the same question;
  7. **edge-first, capital-agnostic**: tranching and capacity are judged on design, not on the $2 live size; honest edge ideas priced at analyst / 3.
- **Screens, in order:** a decision uses the answer; novelty (registry by three id formats, pending, ledger, rounds 1-26, running and queued programmes); the mined-out list; data actually on disk (pilot); power from the power script; seen data (every candidate checked against printed numbers, including numbers derivable from printed ones, section 5); cost break-even; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-26.
- **Realistic power** (today's lesson): computed against the widest calibrated line (z about 2.1, not 1.645), effect shrunk by a third, joint clauses multiplied (2-of-3 about 0.6-0.75, both parts same sign about 0.8), then **DCHK22's 0.5 haircut on every rule that needs two or more periods or rests on clustered states** (all 13 ids except PH-TIERSTRICT-1218, whose single pooled statistic is already at 0.07). The noise inputs come from printed results: BKTIER's line widths; V11's weekly log-variance noise (about 0.75 per week, HAC x 1.4); the XS sleeve's and spec A's daily P&L; H-AS2's 866 event hours for cascade clustering.
- **Statistics (house rules):** log returns; vol-standardised returns for every regression or correlation across states (raw log-return slopes as an arm, VIXTIE's lesson); Student-t innovations in planted worlds; ADF + KPSS on every time-series regressor (VIX level, ΔDFII10, spot share); HAC / Driscoll-Kraay / clustered SEs only as diagnostics beside calibrated lines; paired differences on the same days; purged walk-forward for every fitted scale; Holm within a programme, Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading; **side-stratified or hedged targets** wherever a split could be a side mix (CHML / MLFILT / CLUSBR bearing).
- **Segments.** IS / HO split at 2026-07-01. TIERSHR: nine origins 2010-07 .. 2018-07, forward windows ending by 2019-06-30 (all llm_in_sample; no HO in the unprinted part). HLAUD: monthly origins 2005-01 .. 2026-03 with 90-day targets ending by 2026-06-30 = IS; origins 2026-07 .. 2026-09 = HO (thin). TRANCHE: E1 2021-22, E2 2023-24H1, E3 2024H2-26H1; HO 2026-07 .. 12-28 (bn1h end); XS sleeve 2005-26H1, HO 26 weeks. BOOKRES and SPOTLED: all clean holdout; Part A 2026-11-08 .. 12-05, Part B 12-06 .. 2027-01-01; later read 2027 H1. VIXST / REALRT: periods 2005-09, 2010-18, 2019-26H1; HO 2026-07 .. 12-03.

## 4. What is on disk, what is closed, what is left

### 4a. Gap analysis (today's 20 programmes against the user's standing priorities)

| standing priority / dimension | programmes to date (today's in bold) | status | weighted here |
|---|---|---|---|
| **book-level p < 0.15 tier, OOS reads** | BOOKX, V1C, FUTTAIL; DESC25, LATERBK, **BKTIER** | the rule picks trend, not persistence; forward ~+0.3 regardless; **the haircut is unquantified and the stricter arms unpowered** | **TIERSHR** |
| **dynamic biases (priors with forgetting)** | biases.v1 (research/biases.py), DESKCAL | half-lives 60 / 180 d chosen, never audited; ROBTIME, BKTIER, H-TRX-1 say persistence is weak | **HLAUD** |
| **server deployment / robustness** | SERVER plan (memory 12-20), TSTOPBY backstop | one clock per strategy; **timing luck never measured** | **TRANCHE** |
| trend (TradFi futures) | **V11HRP, V11VT, FUTHZ, V11SIG, FUTPC, V11CAP, XSFUT, ROBTIME, TRCROWD, MACRODEC, DEADZ** | mined for budgets, horizons, shape, PCs, XS tilt, persistence, crowding, smile; **left: vol-forecast calibration by equity-vol state, the real-rate trait** | **VIXST, REALRT** |
| trend (crypto, spec A) | **SIDEH, SPECQ, SPECLIQ, TSTOPBY, CLUSBR, CLUSEXIT, BYBOOK, MLFILT, BETATR, CRLEAD, CTRPTY**, seven card-point programmes | card points, side, liquidity, retail, OI quadrant, stop bursts **EXH** | TRANCHE (bar alignment only) |
| options | **WKIEV, WKDGAP, EUHOL, VRPTR, CONVX** | calendar and state timing **EXH**; CONVX a lean; the pair waits for D-TCAL-3 | none new (OVL-CONVX-PAIR stays queued behind D-TCAL-3) |
| microstructure / order flow | F1-F5, AS1 / AS2, OF1 / OF6 / OF7, PART, OFX, WS10, SCALE, LIQ-4, XT, IX | imbalance, toxicity, impact law, trader types, capacity, bar-close shortfall covered; **resilience, forced-vs-voluntary information and the spot half untouched** | **BOOKRES, SPOTLED** |
| reflexivity / actors | FRAGIL, OIEXH, FCROWD, DRVEXT, **LEADS, CRLEAD, CTRPTY**, CASCLONG | crowding, OI, retail, stop bursts mined; liquidations before 11-08 DATA | BOOKRES (forced flow), SPOTLED (real money vs leverage) |
| macro modelling | MACROPC, **MACRODEC, VIXTIE** | smile and tail null; real-rate loading one sleeve, one era | REALRT |
| edge-first, capital-agnostic | DCHK22 capacity, SCALE, SPECLIQ | spec A small below 10-15k per trade on universe L; the core not sized | D-CORE-CAP (exact check) |
| stocks | none | DATA (gap 2 carried) | - |

**Mined out (EXH) this round:** as listed in section 0; routed to EXH, DUP or DATA below.

### 4b. Directions

| direction | on disk | closed (DUP / done / running / exhausted) | left, and its form here |
|---|---|---|---|
| **the tier haircut** | bookx streams (pre-2019 origins unprinted), BKTIER code and families | AUD-BOOKTIER-WF / OVL-BOOKX-ROBFILT on 2019-25, BOOKX's one-shot selection, D-V1CH-3 (V11's selection haircut among 13 variants), deflated Sharpes (D-V11U-6, D-METALS-3) | **MEC-TIER-SHRINK-1218**, **REP-BOOKTIER-1218**, PH-TIERSTRICT-1218 (with its power table) |
| **the ledger's memory** | bookx streams, V11 weekly sleeve, bystream | H-TRX-1 (strategy momentum), ROBTIME (3-year persistence), VOLTF meta-filter | **AUD-BIAS-HALFLIFE** |
| **timing luck** | bn1h, EDGE20 engine, XSFUT engine | H-LIQ-4 (bar-close shortfall), H-WS02-1 (bar grid alignment) | **MEC-SPECA-OFFSET-RHO**, **AUD-SPECA-ALIGN**, **MEC-XSSLV-DAYLUCK** |
| **forced flow and book refill** | flow_1m, liquidations, LIQPIT minute cache | H-AS2 (withdrawal before moves), H-OF7 (clusters continue), H-WS10-11 (transient impact), H-JUMPX-4 (thin books overshoot), CASCLONG (flush rebounds), H-WS05-11 (blackout covers jump excess) | **MEC-LIQ-BOOKRES**, **MEC-LIQ-PERMIMP** |
| **V11's vol forecast by equity-vol state** | v11_official, VIXCLS | AUD-V11-VOLCAL (unconditional VR5), H-RL2 (assets), MACRODEC (contemporaneous variance smile), V11VT (weekly VT overlay) | **AUD-V11-VIXCAL**, OVL-V11-VIXSCALE |
| **real-rate exposure** | v11_official, DFII10, T10YIE | MACRODEC's 2021-26 sleeve loading, H-TRENDX-8 (TIPS market breadth) | **TRT-V11-RRBETA-XREG** |
| **spot vs perp takers** | flow_1m spot (20) + linear | H-F3 (spot-perp divergence predicts the perp, short horizon), H-WS10-12 (perp leads spot), H-RV4 (basis extremes) | **DIR-SPOTLED-F** (daily horizon, forward) |

## 5. Screening results

- **D (12):** section 7.
- **VAR (12):**
  1. the slope on IS t-stat instead of IS Sharpe, and per family (COTX, TRENDSR, XTA, XSEQ) (MEC-TIER-SHRINK-1218, arms);
  2. a shrunk-Sharpe sizing book (weights proportional to b x IS Sharpe) vs equal risk (MEC-TIER-SHRINK-1218, arm: the money reading, not a verdict);
  3. the 2010-07 and 2011-07 origins with fewer families (REP-BOOKTIER-1218, arm);
  4. half-life on spec A's Bybit-only per-coin R and on V11's per-market sleeve (AUD-BIAS-HALFLIFE, panels 2-3);
  5. the ledger's two-speed scheme (60 d fast areas / 180 d) as one arm vs a single half-life (AUD-BIAS-HALFLIFE);
  6. 2h bars and 8h bars offset likewise (MEC-SPECA-OFFSET-RHO, arms); implementation shortfall at offset closes from flow_1m (arm; H-LIQ-4 neighbour);
  7. the XS sleeve's HO -0.72 read per weekday (MEC-XSSLV-DAYLUCK, arm: how much of it is rebalance-day luck);
  8. spread refill and obi_l1 normalisation next to depth_25 (MEC-LIQ-BOOKRES, arms); depth_100 where book_span_bps allows;
  9. long- vs short-liquidation bursts separately (both BOOKRES ids, side-stratified arms);
  10. ES-EWM-vol and DVOL-free crypto analogue (spec A core's realised / forecast by DVOL tercile: H-RL2's neighbour, arm only) (AUD-V11-VIXCAL);
  11. ΔT10YIE (breakevens) and ΔDGS10 (nominal) beside ΔDFII10; per-class decomposition (TRT-V11-RRBETA-XREG, arms; D-RRT-P);
  12. perp premium (log mark / index, 1h) as the second leg of 'perp-led' (DIR-SPOTLED-F, definition arm).
- **DUP (13):** funding-settlement pressure (H-FS cells, STRANGE1, line 1556 / 3168 ids); stablecoin supply as a crypto gate (H-FU1, H-WS08-7, H-CB-ST1); strategy momentum of stream P&L (H-TRX-1); bar-close implementation shortfall (H-LIQ-4); capacity of the v1c crypto sleeve (H-SCALE-2) and stress depth (H-SCALE-5); liquidity withdrawal before moves (H-AS2); liquidation clusters continue (H-OF7); thin books overshoot (H-JUMPX-4); depth beyond L1 (H-F2); cross-sectional OBI (H-PAN5); participant-type flow (PART, OFX); kill rules cut drawdowns (H-SB-10); vol state vs forecast for assets (H-RL2).
- **EXH (8):** a seventh card point; retail long / short and OI quadrants again (CTRPTY); stop-burst direction (CRLEAD); another V11 risk-budget change (cluster caps, weekly VT: V11HRP / V11VT / V11CAP); V11 horizons / shape / PCs / XS tilt; COT crowding at other thresholds (TRCROWD); option-state trend timing at a new tenor; macro smile / tail with other factors (MACRODEC).
- **LOW (3):** re-tuning the tier's p threshold on the new origins' outcome (tuning); per-symbol resilience rankings without a decision; a real-rate hedge of the futures sleeve (it hedges the trend's own bet).
- **COST (1):** tranching spec A at today's $2 live size (minimum lots make four quarter-size tranches infeasible live; the measurement is kept, edge-first, and the live use waits for the server plan).
- **POW (3):** liquidation-state trend timing on 8 weeks (carried); spot-led continuation judged on Part A / B alone (20 coins x 54 days; kept only as a forward id); a stricter-tier arm judged on book Sharpe over 7-9 years (kept as PH-TIERSTRICT-1218 with its power table, not recommended to launch).
- **DATA (3):** Binance / Bybit spot klines with taker volume 2021-26 (gap 1, new: an IS for SPOTLED); market-wide liquidations before 2026-11-08 (carried); SPX options or a VIX-futures curve for hedging V11's variance smile (gap 5, low).
- **Checked against printed numbers (the ideation-missed-seen-numbers lesson):** MEC-TIER-SHRINK-1218: BKTIER printed per-origin sr_S / sr_E, D and the arms' direction; **no forward-on-IS slope and no origin before 2019-07** (res.json keys: AUD IS / HO / arms, ROBFILT; per_origin carries T, window, days, E, S, sr_S, sr_E, D, random lines, selected list). REP-BOOKTIER-1218: the 2010-18 origins are unprinted. AUD-BIAS-HALFLIFE: ROBTIME printed 3-year block rank correlations and H-TRX-1 4h strategy-momentum slopes; **no half-life comparison of any kind was printed.** TRANCHE: EDGE20 printed offset-0 trades only; no offset book exists. BOOKRES: H-AS2 printed depth-change medians around events vs controls (h1 median 0.758 vs control 0.662, h5 0.785 vs 0.722) **before** events (withdrawal), not refill after; the refill path after liquidation bursts and the forced-vs-voluntary comparison are unprinted (the D-check lists H-AS2's printed columns before registration). AUD-V11-VIXCAL: AUD-V11-VOLCAL printed unconditional VR5 and per-class VRs; MACRODEC printed the contemporaneous BP test; **no split by ex-ante VIX was printed.** TRT-V11-RRBETA-XREG: MACRODEC printed the v1c futures-sleeve loading on 2021-26 only (D-RRT-P lists factor_fit.json's printed keys). DIR-SPOTLED-F: no spot-share statistic was printed anywhere.

## 6. Full specifications, top 13 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime | start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | AUD-BIAS-HALFLIFE | HLAUD | audit | 0.300 | 3 | 0.85 | 1.5 | 0.795 | 0.23 | yes (2005-26, three panels) | any free slot |
| 2 | MEC-TIER-SHRINK-1218 | TIERSHR | mechanical | 0.260 | 3 | 0.85 | 1.5 | 0.693 | 0.19 | yes (9 origins) | any free slot |
| 3 | MEC-SPECA-OFFSET-RHO | TRANCHE | mechanical | 0.200 | 3 | 0.7 | 1.5 | 0.450 | 0.29 | yes (E1-E3) | any free slot, 02:00-20:00 UTC |
| 4 | MEC-LIQ-BOOKRES | BOOKRES | mechanical | 0.233 | 2 | 0.85 | 1 | 0.417 | 0.11 | yes (Part A / B + 2027 H1) | any free slot |
| 5 | REP-BOOKTIER-1218 | TIERSHR | replication | 0.200 | 2 | 0.9 | 1 | 0.380 | 0.12 | yes (9 origins) | with MEC-TIER-SHRINK-1218 |
| 6 | AUD-V11-VIXCAL | VIXST | audit | 0.200 | 2 | 0.9 | 1 | 0.380 | 0.13 | yes (three periods) | any free slot |
| 7 | MEC-LIQ-PERMIMP | BOOKRES | mechanical (seen neighbour) | 0.167 | 1.5 | 0.85 | 1 | 0.232 | 0.11 | yes (Part A / B + 2027 H1) | with MEC-LIQ-BOOKRES |
| 8 | TRT-V11-RRBETA-XREG | REALRT | trait (cross-regime) | 0.150 | 1.5 | 0.9 | 1 | 0.223 | 0.16 | yes (three periods) | any free slot |
| 9 | MEC-XSSLV-DAYLUCK | TRANCHE | mechanical | 0.133 | 1.5 | 0.8 | 1 | 0.180 | 0.17 | yes (2005-26H1) | with MEC-SPECA-OFFSET-RHO |
| 10 | AUD-SPECA-ALIGN | TRANCHE | audit | 0.100 | 2 | 0.7 | 1 | 0.160 | 0.07 | yes (E1-E3) | with MEC-SPECA-OFFSET-RHO |
| 11 | OVL-V11-VIXSCALE | VIXST | overlay | 0.030 | 2 | 0.85 | 1 | 0.071 | 0.05 | yes (three periods) | after AUD-V11-VIXCAL, only if it does not contradict |
| 12 | PH-TIERSTRICT-1218 | TIERSHR | post hoc | 0.030 | 2 | 0.85 | 0.5 | 0.061 | 0.07 | yes (9 origins) | only if D-TIERSTRICT-POWER finds a design >= 0.25 |
| 13 | DIR-SPOTLED-F | SPOTLED | direction (forward) | 0.030 | 2 | 0.6 | 0.5 | 0.046 | 0.04 | yes (a 2027 read) | register before 2027-01-04, or shift to 2027-02-01 .. 07-31; read on or after the window's end + 7 d |

Analyst priors are in the CSV (`analyst_prior`). Families are registry labels mapped by research/ledger/trials.yaml (each premise checks with `ledger.family_of`): TIERSHR takes BKTIER's labels (AUD-BOOKTIER-WF's desk-audit label for the slope and the replication; BOOKX's for the stricter arm); AUD-BIAS-HALFLIFE takes the desk-audit label (DESKAUD -> FORECAST); TRANCHE takes EDGE20's spec A label for the two spec A ids and XSFUT's for the sleeve; BOOKRES takes H-AS2's label (LIQPIT block); VIXST and REALRT take V11U's label (V11U -> TREND; OVL-V11-VIXSCALE V11CAP's); DIR-SPOTLED-F takes H-F3's label. Do not write FORECAST or TREND as a registry label. D-ids are descriptive (DESKAUD, no trial count). **Cross-regime** means two or more IS periods, eras, origins or parts, or a 2027 read of a quantity first measured in 2026 or earlier.

---

### 1. AUD-BIAS-HALFLIFE (HLAUD primary): is the ledger's memory shorter than stream performance supports?

- **Claim.** Panel 1 (primary): BOOKX's 322 daily streams. At each month-end origin t (2005-01 .. 2026-03; a stream enters once it has 3 years of history), for each half-life h in H = {30, 60, 180, 365, 730} days and for the full-history mean (h = inf), the forecast f_h(t) = EW mean of the stream's daily log returns with half-life h divided by the stream's EW vol (63-day half-life, known at t), mapped to a forecast of the next-90-day Sharpe by one slope k_h fitted walk-forward on origins before t - 90 days (purged). Loss L_h = mean over streams and origins of (realised next-90-day Sharpe - k_h f_h(t))^2. **Statistic:** ΔL = L_180 - L_inf (the ledger's slow half-life against full memory). **H1: ΔL > the widest upper line (full memory forecasts next-quarter stream performance better than 180-day memory), and L_60 > L_180 (shorter is worse still).** Contradicts iff ΔL < the lower line (180-day memory beats full memory: performance drifts fast enough to need forgetting). HO reported (origins 2026-07 .. 09, thin).
- **Why.** The user's 'dynamic biases' rule: rules are priors updated continuously with forgetting. The ledger (biases.v1) forgets with a 60-day half-life in fast areas and 180 days otherwise; those numbers were chosen, not measured. Today three programmes pointed the same way: ROBTIME (per-market trend contributions reverse between 3-year blocks), BKTIER (tier streams forward-earn about +0.3 whatever their IS Sharpe) and H-TRX-1 (no strategy momentum at 4h). If stream performance carries little persistent signal at quarter horizons, short memory mostly adds noise, and the ledger over-reacts to recent results (it would swing a bias on a lucky month). If performance drifts, short memory is right. The audit answers which, on the only long multi-stream panel on disk.
- **Comparator.** The full-history mean (h = inf) and the ledger's two-speed scheme (arm).
- **Arms.** Panels 2-3: V11's 46 per-market weekly sleeves (ROBTIME's feed) and spec A's Bybit-only per-coin trades (bystream, R per trade aggregated monthly; side-stratified); 30- and 365-day targets; a Bayesian shrinkage target (the family mean) instead of zero; the ledger's two-speed scheme; rank (Spearman) loss.
- **Seen.** ROBTIME's block correlations, BKTIER's forward-vs-IS shape, H-TRX-1 slopes. No half-life comparison printed.
- **PS-1(d).** Equal-accuracy worlds (63-day block shuffles within stream); planted-persistence worlds (AR(1) means with a 60-day half-life); planted-constant worlds; month-block bootstrap across streams; the widest line. DM t as a diagnostic.
- **Prior.** Analyst 0.45 -> **0.30** (audit cap binds).
- **Realistic power.** 322 streams x about 250 origins, strongly cross-correlated (about 16 families); ΔL about 1 SE-unit per 1/3 of the panel -> pooled about 3 SE with the family clustering; shrunk by a third against a z 2.1 line: 0.47; the haircut gives **0.23** (power script).
- **Cost break-even.** None (measurement of a ledger setting).
- **Decision changed.** The biases ledger's half-lives (desk / user: lengthen to 365 d or full memory with a shrinkage target if H1 holds; keep if contradicted). Risk limits unchanged; the ledger never changes rules or limits.
- **Null teaches.** 180-day and full memory forecast stream performance alike within noise: the half-life is a presentation choice; keep 60 / 180 but stop reading DRIFT flags as evidence.

### 2. MEC-TIER-SHRINK-1218 (TIERSHR primary): how much of a stream's IS Sharpe survives the next year?

- **Claim.** BOOKX's streams at the nine unprinted origins T = 1 July 2010 .. 2018. At T, eligible streams (BKTIER's rule: >= 36 months before T - 6 months, alive at T); IS Sharpe s_i = annualised Sharpe on history to T - 6 months (winsorised at +-3); forward Sharpe y_i on T .. T + 12 months. Cross-sectional regression per origin y_i = a_T + b_T s_i + e_i, equal weights; **statistic: b = mean over origins of b_T**, reported with a = mean a_T. **H1: the upper line of b (widest family) < 0.50** (at least half of a stream's IS Sharpe is haircut away, at the tier's own horizon). Contradicts iff the lower line of b > 0.50. The point estimate 1 - b is the sizing haircut reported for the desk. Tier-selected streams (the 3a rule applied at each origin) reported as a subset (the haircut of what the tier actually admits).
- **Why.** BKTIER's bearing told the desk to 'haircut tier IS Sharpes heavily when sizing' without a number. A cross-sectional slope of forward on IS Sharpe is that number. The 2019-25 origins are spent (BKTIER's shape was seen), the 2010-18 origins are not.
- **Comparator.** b = 0 (no information: every stream is worth the pooled mean a) and b = 1 (no haircut).
- **Arms.** IS t-stat instead of IS Sharpe; per family (COTX / TRENDSR / XTA / XSEQ); 6- and 24-month forward windows; a shrunk-Sharpe sizing book vs equal risk (money reading, not a verdict); the tier-selected subset.
- **Seen.** BKTIER's per-origin sr_S / sr_E and the flat '+0.3' shape on 2019-25. No slope printed; no pre-2019 origin replayed.
- **PS-1(d).** Family-clustered bootstrap; within-family stream-label permutation; planted worlds at b_true 0 / 0.3 / 0.5 (support <= 5 % at 0.5); origin-block bootstrap; the widest line. **Design-time hindsight:** all families were designed in 2026-11/12, after every window; hindsight inflates b for every stream alike (a stream built to look good on 2005-26 has a positive IS and a positive forward by construction). The premise reports b per family and notes that a hindsight-inflated b makes the haircut claim conservative (the true haircut on new streams is larger).
- **Prior.** Analyst 0.50 -> 0.333, capped **0.26**.
- **Realistic power.** Per origin about 180 eligible streams, N_eff about 30 (family clustering), forward Sharpe noise about 1.0, IS Sharpe spread about 0.4: SE(b_T) about 0.45, nine origins about 0.15; true b about 0.10 (the BKTIER shape) sits 0.40 from the bound; shrunk by a third against z 2.1: 0.37; haircut **0.19**.
- **Cost break-even.** None (streams carry recorded costs).
- **Decision changed.** The haircut applied to tier streams' IS Sharpe when sizing them in Book v1c (user; risk limits stay hard): a measured 1 - b with its band instead of 'heavily'.
- **Null teaches.** b cannot be told from 0.5 on nine origins: keep the BKTIER reading (size tier streams at the pooled prior of about +0.3 Sharpe) and do not size by IS Sharpe at all.

### 3. MEC-SPECA-OFFSET-RHO (TRANCHE primary): how correlated are spec A books on 4h bars offset by 0-3 hours?

- **Claim.** EDGE20's frozen spec A engine on Binance universe L (bn1h), run four times on 4h bars built from hours with closes at 00 + k, 04 + k, ... UTC for k = 0, 1, 2, 3 (k = 0 is the reported book). Each run keeps the frozen slot rules and risk units. Daily book P&L B_k (R per day). **Statistic: ρ = mean pairwise correlation of B_k over the six offset pairs, pooled E1-E3. H1: the upper line of ρ < 0.80 pooled, and < 0.80 in two of three eras** (a four-tranche book with the same expected R has at least about 10 % more Sharpe than one clock). Contradicts iff the lower line of ρ > 0.90 (offsets are near-copies: tranching buys nothing). HO (2026-07 .. 12-28) reported.
- **Why.** The server plan packages holdout-passing strategies to run autonomously. Every spec A number in the pipeline comes from one bar clock (00 UTC). If books on other clocks are far from identical, a single clock carries timing luck (path risk unrelated to the edge) and running tranches lowers book variance at equal expected return; if they are near-copies, one clock is fine and simpler. Capital-agnostic: tranching costs nothing but lot granularity.
- **Comparator.** The k = 0 book and planted-correlation worlds.
- **Arms.** 2h and 8h bars offset likewise; shortfall at offset closes from flow_1m (H-LIQ-4 neighbour: offset closes avoid the crowded 4h close, Nov-Dec only); trade overlap (share of trades with the same symbol and side within 4h across offsets); the Bybit-only stream (bystream engine) as a second universe.
- **Seen.** EDGE20's offset-0 results. No offset run exists.
- **PS-1(d).** 30-day stationary block bootstrap of the 4-vector; trade-cluster bootstrap; planted worlds at ρ 0.80 (boundary) and 0.70; the widest line.
- **Prior.** Analyst 0.30 (spec A holds for days, so offsets share most trades; but stops, thresholds and slot competition diverge) -> **0.20**.
- **Realistic power.** About 2,000 days; SE of ρ about 0.03 with the block bootstrap; a true ρ of about 0.68 sits 0.12 from the bound; shrunk against z 2.1: 0.71; era clause 0.8; haircut **0.29**.
- **Cost break-even.** None (measurement). Live use needs four quarter-size tranches above minimum lots (COST screen at $2; the server plan decides).
- **Decision changed.** Whether the server deployment runs spec A on one clock or four tranches (user / server plan); whether spec A's reported Sharpe carries an alignment caveat.
- **Null teaches.** Offsets are near-copies: run one clock; timing luck is not a reason for spec A's dispersion.

### 4. MEC-LIQ-BOOKRES (BOOKRES primary): does the book refill faster after forced flow than after equal voluntary shocks?

- **Claim.** Events: symbol-minutes on the 239 linear flow_1m symbols where Bybit liquidation notional (lake liquidations, size x price, by event_ts) exceeds the symbol's trailing-7-day p99 of minute liquidation notional (point in time), at least 30 minutes apart per symbol, with book_cov >= 0.9 in the window. Pre-level D0 = median of depth_bid_25 + depth_ask_25 over minutes -30 .. -5. Refill share R10 = (depth at +10 min - trough depth in 0 .. +2 min) / (D0 - trough), capped to [0, 1.5], on events whose trough is below 0.9 D0. Controls: matched voluntary shocks (same symbol, hour-of-week, |1-min return| decile and pre-depth decile; no liquidation within +-30 min). **Statistic: Δ = mean R10 (liquidation events) - mean R10 (matched controls). H1: Δ > the widest upper line pooled (Part A + B) and Δ > 0 in both parts.** Contradicts iff Δ < the lower line (forced-flow holes refill more slowly). Later read on 2027 H1 (passive, flow_1m + liquidations).
- **Why.** Theory says forced flow carries no information, so liquidity providers should return faster after a liquidation hole than after an informed sweep of the same size. The desk keeps a 60-minute blackout after cascades (R-FLOW-2) and prefers limit entries at the touch: if the book refills within minutes after forced flow, the cost of a limit entry 10-15 minutes after a cascade is close to normal, and the blackout's cost side is smaller than assumed; if it refills slowly, the blackout also protects execution. H-AS2 measured withdrawal *before* moves; nobody measured refill after.
- **Comparator.** Matched voluntary shocks.
- **Arms.** Spread refill; obi_l1 normalisation; depth_100 where book_span_bps >= 100; long- vs short-liquidation bursts; BTC / ETH vs the rest; refill at 2, 5 and 30 minutes (curve reported, not decisive).
- **Seen.** H-AS2's pre-event depth medians (h1 0.758 vs control 0.662). Post-event refill unprinted.
- **PS-1(d).** Matched voluntary shocks; events shifted 1-7 days at the same minute of day; symbol-day block bootstrap; planted no-difference worlds (labels re-drawn among equal-size shocks); the widest line.
- **Prior.** Analyst 0.35 -> **0.233**.
- **Realistic power.** About 866 cascade hours in Nov-Dec (H-AS2); with clustering about 430 effective events per part; R10 spread about 0.5, SE about 0.045 pooled; a 0.10 difference shrunk against z 2.1 gives 0.27; both-parts clause 0.8; haircut **0.11**. The 2027 H1 later read roughly triples the events (IP-1).
- **Cost break-even.** None (measurement); the execution reading is in basis points of the touch cost at +10 min vs normal.
- **Decision changed.** The desk's post-cascade limit re-entry timing and the stated cost side of R-FLOW-2 (desk / user; the rule itself changes only through its own test).
- **Null teaches.** Forced and voluntary holes refill alike: liquidity providers do not price the flow's information at minute scale; keep the blackout on its jump-excess grounds alone.

### 5. REP-BOOKTIER-1218 (TIERSHR): BKTIER's primary on the nine unprinted origins

- **Claim.** AUD-BOOKTIER-WF's registered statistic (mean over origins of the paired forward-12-month Sharpe difference, tier-selected minus eligible, equal ex-ante risk), its frozen code and its four line families, at origins 2010-07 .. 2018-07 (forward windows end by 2019-06-30). **H1: D > the widest upper line (famperm decisive in BKTIER) and the selected book's forward Sharpe > 0 pooled.** Contradicts iff D < the lower line.
- **Why.** BKTIER's support cleared its line by 0.029 (within Monte Carlo error) and rested mostly on family mix. A replication on unseen origins decides whether the tier's selection step is worth anything beyond picking the trend family.
- **Arms.** 2010-07 / 2011-07 (fewer families); same-family random picks as a reported line.
- **PS-1(d).** BKTIER's families frozen; the widest line.
- **Prior.** Analyst 0.30 -> **0.20** (replication cap 0.50 not binding).
- **Realistic power.** BKTIER's excess over the famperm centre about 0.6 with band about 0.55; shrunk against a z 1.9 line on nine origins: 0.25; haircut **0.12**.
- **Decision changed.** Whether the tier keeps its same-sign holdout selection or becomes a family-level admission (user).
- **Null teaches.** The selection step adds nothing beyond family on unseen years: admit by family and size at the family's pooled prior.

### 6. AUD-V11-VIXCAL (VIXST primary): does V11 realise more variance than it targets in high-VIX weeks?

- **Claim.** Weeks (Friday close to Friday close) 2005-01 .. 2026-06. Target variance = V11's own ex-ante vol target for the week (the engine's forecast at the Friday close, reproduced from v11u.fastv11); realised variance = sum of the week's squared daily log returns of V11's official stream. z_w = log(realised / target). State = VIXCLS at the Friday close (effective_ts), in terciles of its trailing 156-week window. **Statistic: Δ = mean z (top VIX tercile) - mean z (bottom tercile). H1: Δ > the widest upper line pooled and > 0 in two of three periods (2005-09, 2010-18, 2019-26H1).** Contradicts iff Δ < the lower line (V11's forecast over-reacts in high-VIX weeks, as H-RL2 found for assets). HO (2026-07 .. 12-03) reported.
- **Why.** MACRODEC found V11's residual variance about doubles in big equity months (a contemporaneous variance smile). If that shows up ex ante, V11's vol target under-forecasts risk in high-VIX weeks and the book carries more risk than budgeted exactly when the crypto sleeve is also stressed; if H-RL2's sign holds instead, the target over-forecasts and V11 is under-risked in those weeks. Either way the risk engine's input changes.
- **Comparator.** Δ = 0 (calibration independent of VIX).
- **Arms.** ES-EWM-vol state instead of VIX; per class (equity, bonds, FX, commodities sleeves); two-week horizon; the crypto analogue (spec A core's realised / forecast by DVOL tercile, H-RL2's neighbour, arm only).
- **Seen.** AUD-V11-VOLCAL (unconditional VR5 0.966, inconclusive); MACRODEC's contemporaneous BP test; H-RL2. No VIX split printed.
- **PS-1(d).** VIX shifted by >= 104 weeks; planted calibrated worlds (Student-t); 8-week block bootstrap; the widest line.
- **Prior.** Analyst 0.30 -> **0.20**.
- **Realistic power.** About 1,120 weeks, 370 per tercile; weekly log-variance-ratio noise about 0.75, SE of Δ about 0.077 with HAC; a 0.20 effect shrunk against z 2.1: 0.36; 2-of-3 clause 0.75; haircut **0.13**.
- **Cost break-even.** None (measurement).
- **Decision changed.** Whether V11's risk input gets a VIX-state multiplier (user; V11 version change with a new forward track), and the desk's regime note ('V11 under- / over-risked in high-VIX weeks').
- **Null teaches.** V11's vol target is calibrated across VIX states within noise: MACRODEC's variance smile is not forecastable from VIX; keep the target.

### 7. MEC-LIQ-PERMIMP (BOOKRES): does price keep less of a forced-flow move?

- **Claim.** Same events and controls as item 4. Signed mid move in the flow's direction (liquidation side: long liquidations push down): m1 = log mid move over minute 0 .. +1, m60 over 0 .. +60. Permanence P = m60 / m1 (trimmed at the 1st / 99th percentiles), or the regression slope of m60 on m1. **Statistic: Δ = P(liquidation events) - P(matched controls). H1: Δ < the widest lower line pooled and < 0 in both parts** (forced flow leaves less permanent impact). Contradicts iff Δ > the upper line.
- **Why.** The information reading of item 4 on prices. H-OF7 (liquidation clusters continue over 60 min, forward) was inconclusive with its own design; CASCLONG measured rebounds after flushes at hours. The comparative version against equal voluntary shocks is unprinted.
- **Seen neighbour.** H-OF7 (inconclusive), H-WS10-11 (impact transient in general). Priced so.
- **PS-1(d).** As item 4, plus a BTC-hedged arm (the market's minute removed).
- **Prior.** Analyst 0.25 -> **0.167**.
- **Realistic power.** As item 4: **0.11**.
- **Decision changed.** Whether the desk fades forced-flow moves at minute scale in its limit-entry placement (a context line; any trade rule is its own id).
- **Null teaches.** Forced and voluntary moves are equally permanent at 60 minutes: do not treat liquidation-driven moves as discounts.

### 8. TRT-V11-RRBETA-XREG (REALRT primary): is the real-rate loading a trait of V11 across regimes?

- **Claim.** Weekly vol-standardised log returns of V11's official stream on ΔDFII10 (weekly change of the 10-year real yield, effective_ts), with ES's weekly return and ΔT10YIE as controls. **H1: the ΔDFII10 coefficient > the widest upper line pooled 2005-26H1 and > 0 in two of three periods (2005-09, 2010-18, 2019-26H1).** Contradicts iff below the lower line pooled. HO reported.
- **Why.** MACRODEC found the v1c futures sleeve loads +0.235 (t 2.9) on real-rate changes over 2021-26, an era of one large real-rate rise. Whether that is a trait of trend on the 46 (short duration when real rates trend up) or an accident of 2022 decides whether the desk names a standing real-rate exposure in the regime line and whether Book v1c's crypto sleeve (likely negatively tied to real rates) offsets it.
- **Arms.** ΔDGS10 and ΔT10YIE separately; raw log-return slopes; per class; 4-week horizon; the crypto sleeve's loading 2021-26 (book-level net, descriptive).
- **Seen.** MACRODEC's 2021-26 loading (D-RRT-P lists factor_fit.json's printed keys first). Pre-2021 unprinted.
- **PS-1(d).** ΔDFII10 shifted by >= 104 weeks; planted zero-beta worlds; 8-week block bootstrap; vol-standardised returns; the widest line.
- **Prior.** Analyst 0.35 -> 0.233, capped **0.15** (cross-regime trait).
- **Realistic power.** About 1,120 weeks; a 0.20 vol-standardised beta with SE about 0.06 per pooled fit; shrunk against z 2.1: 0.55; 2-of-3 clause 0.6; haircut **0.16**.
- **Decision changed.** The desk's regime line (name V11's real-rate exposure as standing or as a 2022 episode); Book v1c's stress input (user).
- **Null teaches.** The loading is a 2021-26 episode: do not carry it as a standing exposure.

### 9. MEC-XSSLV-DAYLUCK (TRANCHE): does the XS sleeve's rebalance weekday matter?

- **Claim.** XSFUT's within-class XS sleeve (frozen code), rebalanced on each weekday d = Mon .. Fri (Friday is the reported book). Daily P&L X_d. **Statistic: ρ = mean pairwise correlation of X_d. H1: the upper line of ρ < 0.85 pooled 2005-26H1, and in two of three periods.** Contradicts iff the lower line > 0.95. HO: the 26 weeks per weekday (how much of HO -0.72 is weekday luck, descriptive).
- **Why.** The XS sleeve is a lean pending DIR-FUT-XSSLV-L. If weekday books differ materially, its HO failure and any later read on one weekday carry timing luck, and a five-tranche sleeve is the deployable form.
- **PS-1(d).** As item 3 (block bootstrap of the 5-vector; planted ρ 0.85 worlds).
- **Prior.** Analyst 0.20 -> **0.133**.
- **Realistic power.** SE of ρ about 0.035; a true ρ of 0.75 sits 0.10 from the bound: 0.42; 2-of-3 clause 0.8; haircut **0.17**.
- **Decision changed.** Whether DIR-FUT-XSSLV-L's sleeve is read as a five-tranche average (a later-read amendment needs its own registration) and the server form of the sleeve.
- **Null teaches.** Weekday books are near-copies: the HO -0.72 is not rebalance-day luck.

### 10. AUD-SPECA-ALIGN (TRANCHE): is the reported 00-UTC spec A book lucky?

- **Claim.** From item 3's runs: A = SR(B_0) - mean of SR(B_1..3), pooled E1-E3 (paired, same days). **H1: A > the widest upper line** (the reported clock beat the other clocks by more than alignment noise). Contradicts iff A < the lower line.
- **Why.** The 00-UTC clock was a convention, not a choice, so no selection bias is expected; but every spec A Sharpe the desk quotes is that clock's. An audit is cheap once item 3 has run.
- **PS-1(d).** Random relabelling of the 'reported' offset; block bootstrap; the widest line.
- **Prior.** Analyst 0.15 -> **0.10**.
- **Realistic power.** SE of A about 0.19 Sharpe (offsets correlated); a 0.30 excess shrunk: 0.15; haircut **0.07**.
- **Decision changed.** An alignment haircut on quoted spec A Sharpes (desk).
- **Null teaches.** The reported clock is typical of its offsets.

### 11. OVL-V11-VIXSCALE (VIXST): V11 scaled by its VIX-state calibration

- **Claim.** V11 with positions scaled by exp(-Δ_t / 2) in top-VIX-tercile weeks and exp(+Δ_t / 2) in bottom-tercile weeks, Δ_t the expanding-window (purged) estimate of item 6's statistic. **H1: Sharpe(scaled) - Sharpe(V11) > the widest upper line pooled 2010-26H1 (2005-09 is the estimation burn-in), and max drawdown not worse.** Lines from random-state scalings matched in scaled share and size, and the centred week bootstrap.
- **Prior.** Analyst 0.09 -> **0.03** (overlay).
- **Realistic power.** A 0.06 Sharpe gain against about 0.05 noise after matching: **0.05**.
- **Run only if** item 6 does not contradict. **Decision changed.** A V11 version (new forward track). **Null teaches.** No money in the calibration.

### 12. PH-TIERSTRICT-1218 (TIERSHR): the stricter tier arms on unseen origins, with an honest power table

- **Claim.** On origins 2010-07 .. 2018-07 with monthly staggering (97 origins, 12-month overlapping windows, year-block bootstrap), stream-level pooled regression of forward Sharpe on indicators {passes p < 0.05 and a 6-month holdout} and {passes only the 3a rule}, IS Sharpe as control. **H1: the strict-only coefficient minus the 3a-only coefficient > the widest upper line.**
- **Why.** BKTIER's arms said stricter p and a 6-month window do better (seen on 2019-25). The user asked for a properly powered design. **D-TIERSTRICT-POWER computes the MDE of every design on disk first.** The power script's best design reaches 0.07 at a 0.3 Sharpe difference (strict-only and 3a-only groups about 5 streams per origin, N_eff about 20, forward noise about 1.0): the question cannot be answered on BOOKX's history.
- **Prior.** Post hoc **0.03**.
- **Advice.** Do not launch unless D-TIERSTRICT-POWER finds a design with power >= 0.25. The cheaper decision: adopt the stricter arm or not by prior (it admits fewer streams, so its cost is concentration, which the book's risk limits already bound), and say so in the tier's documentation.

### 13. DIR-SPOTLED-F (SPOTLED): forward, do spot-led moves continue more than perp-led ones?

- **Claim.** The 20 coins with both spot and linear flow_1m. Daily (00 UTC) per coin: net spot taker notional NS, net perp taker notional NP, spot share s = |NS| / (|NS| + |NP|), the day's log return r (vol-standardised by the coin's ex-ante daily sigma). A day is 'spot-led' if sign(NS) = sign(r), s above the coin's trailing 30-day median and the perp premium (log mark / index, 1h mean) did not rise; 'perp-led' if sign(NP) = sign(r), s below the median and the premium rose. Next-day signed continuation c = sign(r) x r_next (BTC-hedged arm). **Statistic: Δ = mean c (spot-led) - mean c (perp-led) on calendar 2027 H1 (or 2027-02-01 .. 07-31 if registered after 01-04). H1: Δ > the widest upper line.** Part A / B 2026 reported as descriptive only (POW).
- **Why.** The actor view: moves carried by spot buyers (real money) should persist; moves carried by perp takers with a rising premium (leverage) should fade. Nobody has used the spot half of the collector. The read accrues passively.
- **PS-1(d).** Spot-share series shifted >= 7 days; label swaps within coin x week; coin-day block bootstrap; BTC-hedged arm.
- **Prior.** Analyst 0.09 -> **0.03** (direction).
- **Realistic power.** About 20 coins x 180 days, with strong cross-coin correlation: **0.04**. Kept because the data cost nothing and the actor angle is new; the DATA gap 1 (spot klines with taker volume 2021-26) would give it an IS.
- **Decision changed.** A 'who is buying' context line in the desk's players line (spot vs perp takers), only on a clean forward pass.

## 7. Exact checks (no prior; descriptive)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-TIERSHR-P** | TIERSHR | Does BKTIER's rule replay, and how many streams are eligible / selected at 2010-07 .. 2018-07? | RB-1: BKTIER's 2019-07 origin (E 196, S 4) and pooled D; eligible / selected counts per unprinted origin and family; IS Sharpe spread (counts and spreads of the IS side only); family cluster sizes | bookx, bktier | TIERSHR premise (power restated) |
| 2 | **D-TIERSTRICT-POWER** | TIERSHR | What MDE can any stricter-arm design reach on disk? | MDE table by design (book Sharpe paired daily; stream-level pooled; monthly stagger; 2010-18 alone; 2010-25 with the seen half as an arm) from group sizes and the IS side's noise only | bookx | whether PH-TIERSTRICT-1218 is launched at all |
| 3 | **D-HLAUD-P** | HLAUD | Do the forecasts build point in time, and what does the ledger do today? | RB-1 of biases.v1's EW weights on one rule; stream entry counts per origin; the ledger's current fast / slow area lists; ROBTIME's feed sha | bookx, futtail, bystream, research/biases.py | HLAUD premise |
| 4 | **D-TRANCHE-P** | TRANCHE | Does the engine reproduce on offset 0, and how much do offsets share? | RB-1: EDGE20's 560 / 469 / 790 / 131; offset bar construction checked against bn1h hours; trade overlap counts across offsets (entries only, no P&L) | bn1h, EDGE20 | TRANCHE premise |
| 5 | **D-XSDAY-P** | TRANCHE | Does the XS sleeve reproduce on Friday, and does the weekday engine fit `--mb 700`? | RB-1: net Sharpe +0.396 (2005-26H1); memory per weekday run; turnover per weekday (positions only) | xsfut | MEC-XSSLV-DAYLUCK feasibility |
| 6 | **D-BOOKRES-P** | BOOKRES | How many liquidation events and matched controls per part, and what did H-AS2 print? | event counts per part / symbol tier at the p99 rule; troughs below 0.9 D0; book_cov coverage; control match rates; H-AS2's printed result columns (names only) | flow_1m, liquidations, liqpit | BOOKRES premise (power) |
| 7 | **D-VIXCAL-P** | VIXST | Does V11's weekly target reproduce, and how are VIX terciles spread by period? | RB-1: V11 IS 0.379 and VR5 0.966; weeks per tercile per period; VIX effective_ts gaps | v11u, futtail, macro | VIXST premise |
| 8 | **D-RRT-P** | REALRT | What did MACRODEC print, and which classes carry the loading? | factor_fit.json keys (printed list); weeks per period with a DFII10 print; per-class loading decomposition on 2021-26 only (seen era, descriptive) | macrodec, futtail, macro | REALRT premise (seen list) |
| 9 | **D-SPOTLED-P** | SPOTLED | Which coins have both spot and linear flow, with what coverage? | per coin: days with both legs at book_cov >= 0.9; spot / perp notional shares (levels only); mark / index availability | flow_1m, bars mark / index | SPOTLED registration (coin list frozen) |
| 10 | **D-CORE-CAP** | (edge-first) | At what notional does spec A's core (BTC / ETH) pay a cost equal to a tenth of its mean R? | square-root impact calibrated on flow_1m depth (H-IX-22 / H-SCALE-1 form) applied to the core's bn1h entry-hour volumes; capacity curve in USD (costs only; no P&L) | flow_1m, bn1h, betatr core | the server plan's size ceiling for the core |
| 11 | **D-RELEV-HALFLIFE** | (actors) | After OI flushes, how fast does OI rebuild and funding re-normalise? | events: 24h OI drop >= 2 sigma with |return| >= 2 sigma (bn1h oi, 2021-26; lake OI 4h); median days to half OI recovery and to funding sign return (descriptive) | bn1h, lake OI / funding | the desk's players-line wording after flushes |
| 12 | **D-XSTS-DECOMP** | (XSFUT bearing) | How much of P3's TS reversal is class-mean vs within-class? | decomposition of V11's TS P&L into class-mean and within-class components per period (P3 seen in aggregate; descriptive) | V11SIG panel | the regime line's wording on the 2023-26 reversal |

## 8. Launch order and RAM (light slots, `--mb 600-700`, at most two at a time)

**Desk loops have priority** (the biases loop was starved today at a 1,200 MB request; it now reserves 800 MB): a research programme yields when the governor reports a desk loop waiting. **No heavy job in the BiG360 nightly window (about 21:00 .. 01:30 UTC).** Keep at least 1.2 GB free. At most two of these programmes at once (DEADZ finished during this round, so both light slots are free for research when the desk loops are fed).

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 0 | **DIR-SPOTLED-F registration** (after D-SPOTLED-P) | **before 2027-01-04**, or register its window as 2027-02-01 .. 07-31 | light, `--mb 600`, minutes | no 2027 spot-share statistic may be looked at before registration |
| 1 | **TIERSHR**: D-TIERSHR-P, D-TIERSTRICT-POWER; register MEC-TIER-SHRINK-1218 and REP-BOOKTIER-1218 (PH-TIERSTRICT-1218 only if the power table allows); run | next free slot | light, `--mb 700`; about 1 h (streams precomputed; null worlds are resamples) | no later read registrable (disclose) |
| 2 | **HLAUD**: D-HLAUD-P; register AUD-BIAS-HALFLIFE; run | beside item 1 | light, `--mb 700`; about 1 h (322 streams x 6 memories x 255 origins; vectorised per stream) | read the stream file by row groups; no whole-panel copies |
| 3 | **TRANCHE**: D-TRANCHE-P, D-XSDAY-P; register three ids; run | when a slot frees, 02:00-20:00 UTC | light, `--mb 700`; about 1.5 h (four engine runs + five sleeve runs) | HO needs the bn1h refresh for a later read (gap 4) |
| 4 | **BOOKRES**: D-BOOKRES-P; register two ids; run | any free slot | light, `--mb 600`; about 1 h (one symbol-day of flow_1m at a time) | later read 2027 H1 registered with the primaries |
| 5 | **VIXST**: D-VIXCAL-P; register AUD-V11-VIXCAL; run; the overlay only if the audit does not contradict | any free slot | light, `--mb 600`; under 1 h (weekly series; the overlay re-runs V11 per null world, `--mb 700`) | later read needs a FRED refresh (gap 3) |
| 6 | **REALRT**: D-RRT-P; register TRT-V11-RRBETA-XREG; run | beside item 5 | light, `--mb 600`; under 30 min | later read needs a FRED refresh |
| 7 | D-CORE-CAP, D-RELEV-HALFLIFE, D-XSTS-DECOMP | any idle slot | light, `--mb 600`; minutes each | descriptive |

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Spot klines with taker volume for the 20 spot-collected coins, 2021-26** (new; Binance or Bybit spot; the collector holds spot only from 2026-11-07) | about 0.1-0.2 GB at 1h | an IS segment for SPOTLED; spot-vs-perp actor studies on history | low-medium |
| 2 | **Disk** (carried, queue 000: 20 GB floor about 01-13, full about 02-10) and the off-disk copy of the irreplaceable option history (carried) | - | every 2027 read | **high** |
| 3 | **FRED refresh** (carried from MACRODEC: VIXCLS / DFII10 / T10YIE end 2026-12-03) | KB | VIXST and REALRT HO extensions and later reads; MACRODEC's later reads | medium |
| 4 | **bn1h refresh** (carried; ends 2026-12-28) | about 0.2 GB | TRANCHE's HO and later read; 22 registered reads | medium |
| 5 | **SPX options or VIX-futures curve** (new, low: a hedge cost for V11's variance smile, only if VIXST supports) | small | a V11 tail-hedge cost study | low |
| 6 | **flow_3s keep / archive** (carried; 14 reads on 02-03) | archive | the 02-03 reads; not needed by BOOKRES / SPOTLED (built on flow_1m) | **high** (DCHK22) |
| 7 | **CFTC 2027, BTC option fits 2027, altwk raw** (carried) | KB-MB | FWD-COTR5S-F, CONVX / VRPTR / WKDGAP later reads, LBK-CARRYX1-L | medium |

## 10. Below the cut (kept for later rounds)

- IP-1 later reads if premises confirm thin holdouts: MEC-LIQ-BOOKRES-L / MEC-LIQ-PERMIMP-L (2027 H1, passive), MEC-SPECA-OFFSET-RHO-L (needs gap 4), AUD-V11-VIXCAL-L and TRT-V11-RRBETA-XREG-L (need gap 3), AUD-BIAS-HALFLIFE-L (the trendsr.forward cache's 2027 per-market weeks).
- A biases ledger version with the audited half-life: only after HLAUD, and as a ledger change the user signs (the ledger never changes rules or limits).
- Four-tranche spec A on the server: only after TRANCHE and the server plan's lot check.
- A V11 version with a VIX-state multiplier or a real-rate note: only after VIXST / REALRT, with a new forward track.
- Spot-vs-perp actor studies on history: after gap 1.
- Resilience as a market-making input (quote re-entry after cascades): after BOOKRES, with the MM replay harness.

## 11. Caveats

- **Survival here licenses a sizing number, a ledger setting, a deployment design, an execution rule or a context line, not edges.** The overlay, the direction id and the post hoc id are priced as what they are (0.03).
- **TIERSHR and HLAUD read BOOKX streams designed with hindsight** (every family designed 2026-11/12, after every window). Hindsight inflates measured persistence for all streams: it biases MEC-TIER-SHRINK-1218 toward a *smaller* haircut (so a support is conservative) and AUD-BIAS-HALFLIFE toward favouring full memory (a designed stream looks stable by construction); the per-family and per-panel arms (V11's sleeves, the Bybit-only stream) are the checks, and the premise states the direction of each bias.
- **Three programmes read V11's streams** (VIXST, REALRT, HLAUD's second panel): their ids are not independent of today's five V11 programmes; Holm runs within each programme and the family count carries them all. V11 is one replicated rule on yfinance continuous contracts and cash-index proxies.
- **2005-18 is llm_in_sample.** The unprinted origins and years are free of this pipeline's selection, not of the model's knowledge (published trend and selection-bias results for those years are well known).
- **Flow data are all post-cutoff** (clean holdout) and only eight weeks long; Part A / B share one market regime (a volatile December with large liquidation months). The later reads on 2027 H1 are the real test.
- **Microstructure is deeply mined**: BOOKRES and SPOTLED were kept only after checking F1-F5, AS1 / AS2, OF1 / OF6 / OF7, PART, OFX, WS10, SCALE, LIQ-4, JUMPX, CASCLONG and the FS cells (section 5). MEC-LIQ-PERMIMP sits next to H-OF7 and is priced as a seen neighbour.
- **Powers are the script's, not the premise's.** Today's programmes found ideation powers 3-10x optimistic; this round's powers are already computed against the widest line with the haircut, so they may be closer, but the premise's real-noise simulation decides.
- **Pilot notes (disclosed).** Every data read ran under the governor (one count script and one power script, rc 0). bktier/res.json was read for keys and per-origin counts (its D, lines and sr values were already printed in PIPELINE). BOOKX's stream file was read for sid and date only (no return column). flow_1m and liquidations were read for schemas, partition counts, one day's symbol counts and monthly row counts.

## 12. Raw idea index (68)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | slope of forward on IS Sharpe at unprinted origins (the tier haircut) | KEEP | MEC-TIER-SHRINK-1218 |
| R02 | BKTIER's primary replicated on 2010-18 origins | KEEP | REP-BOOKTIER-1218 |
| R03 | stricter tier arms on unseen origins, with a power table | KEEP | PH-TIERSTRICT-1218 |
| R04 | audit of the biases ledger's half-lives | KEEP | AUD-BIAS-HALFLIFE |
| R05 | correlation of spec A books on offset 4h clocks | KEEP | MEC-SPECA-OFFSET-RHO |
| R06 | is the reported 00-UTC clock lucky | KEEP | AUD-SPECA-ALIGN |
| R07 | XS sleeve rebalance-weekday luck | KEEP | MEC-XSSLV-DAYLUCK |
| R08 | book refill after forced vs voluntary shocks | KEEP | MEC-LIQ-BOOKRES |
| R09 | permanent impact of forced vs voluntary flow | KEEP | MEC-LIQ-PERMIMP |
| R10 | V11 realised / target variance by ex-ante VIX | KEEP | AUD-V11-VIXCAL |
| R11 | V11 scaled by its VIX calibration | KEEP | OVL-V11-VIXSCALE |
| R12 | V11's real-rate loading across three regimes | KEEP | TRT-V11-RRBETA-XREG |
| R13 | spot-led vs perp-led continuation, forward | KEEP | DIR-SPOTLED-F |
| R14-R25 | TIERSHR premise; stricter-arm power table; HLAUD premise; TRANCHE premise; XS weekday premise; BOOKRES premise; VIXST premise; REALRT premise; SPOTLED coverage; core capacity curve; OI re-leveraging half-life; XS vs TS decomposition of P3 | D | D-TIERSHR-P, D-TIERSTRICT-POWER, D-HLAUD-P, D-TRANCHE-P, D-XSDAY-P, D-BOOKRES-P, D-VIXCAL-P, D-RRT-P, D-SPOTLED-P, D-CORE-CAP, D-RELEV-HALFLIFE, D-XSTS-DECOMP |
| R26 | slope on IS t-stat; per family | VAR | MEC-TIER-SHRINK-1218 |
| R27 | shrunk-Sharpe sizing book vs equal risk | VAR | MEC-TIER-SHRINK-1218 |
| R28 | 2010 / 2011 origins with fewer families | VAR | REP-BOOKTIER-1218 |
| R29 | half-life on V11 per-market sleeves and Bybit-only per-coin R | VAR | AUD-BIAS-HALFLIFE |
| R30 | the ledger's two-speed scheme as an arm | VAR | AUD-BIAS-HALFLIFE |
| R31 | 2h / 8h offsets; shortfall at offset closes | VAR | MEC-SPECA-OFFSET-RHO |
| R32 | XS sleeve HO per weekday | VAR | MEC-XSSLV-DAYLUCK |
| R33 | spread and obi_l1 refill; depth_100 | VAR | MEC-LIQ-BOOKRES |
| R34 | long vs short liquidation bursts | VAR | MEC-LIQ-BOOKRES, MEC-LIQ-PERMIMP |
| R35 | ES-EWM-vol state; crypto core by DVOL | VAR | AUD-V11-VIXCAL |
| R36 | ΔT10YIE, ΔDGS10, per class | VAR | TRT-V11-RRBETA-XREG |
| R37 | perp premium as the leverage leg | VAR | DIR-SPOTLED-F |
| R38 | funding-settlement drift with flow | DUP | FS cells, STRANGE1, settlement-pressure ids |
| R39 | stablecoin supply as a crypto gate | DUP | H-FU1, H-WS08-7, H-CB-ST1 |
| R40 | strategy momentum of stream P&L | DUP | H-TRX-1 |
| R41 | bar-close implementation shortfall | DUP | H-LIQ-4 |
| R42 | v1c crypto sleeve capacity | DUP | H-SCALE-2 |
| R43 | depth in stress hours | DUP | H-SCALE-5 |
| R44 | liquidity withdrawal before moves | DUP | H-AS2 |
| R45 | liquidation clusters continue | DUP | H-OF7 |
| R46 | thin books overshoot | DUP | H-JUMPX-4 |
| R47 | depth imbalance beyond L1 / touch probability by OBI | DUP | H-F2 (contradicts), FPT / GEOM touch models |
| R48 | cross-sectional OBI for relative returns | DUP | H-PAN5 |
| R49 | trader-type flow | DUP | PART, OFX |
| R50 | vol state vs forecast for assets | DUP | H-RL2 |
| R51 | a seventh card point | EXH | six card-point nulls |
| R52 | retail long / short, OI quadrant again | EXH | CTRPTY |
| R53 | stop-burst direction at other thresholds | EXH | CRLEAD |
| R54 | V11 cluster caps / weekly VT | EXH | V11HRP / V11VT / V11CAP |
| R55 | V11 horizons / shape / PCs / XS tilt | EXH | FUTHZ, V11SIG, FUTPC, XSFUT |
| R56 | COT crowding at other thresholds | EXH | TRCROWD |
| R57 | option-state trend timing at a new tenor | EXH | VRPTR and two earlier nulls |
| R58 | macro smile / tail with other factors | EXH | MACRODEC |
| R59 | re-tune the tier's p threshold on the new origins | LOW | tuning |
| R60 | per-symbol resilience rankings | LOW | no decision |
| R61 | real-rate hedge of the futures sleeve | LOW | hedges the trend's own bet |
| R62 | four tranches at the $2 live size | COST | minimum lots |
| R63 | liquidation-state trend timing on 8 weeks | POW | liquidations from 2026-11-08 |
| R64 | spot-led continuation judged on Part A / B alone | POW | kept only as a forward id |
| R65 | stricter tier arms on book Sharpe over 7-9 years | POW | kept as PH-TIERSTRICT-1218 with its power table, not recommended |
| R66 | spot-vs-perp actor history 2021-26 | DATA | gap 1 |
| R67 | market-wide liquidations before 2026-11 | DATA | carried |
| R68 | SPX options / VIX futures for a V11 variance hedge | DATA | gap 5 |
