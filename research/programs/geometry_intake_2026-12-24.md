# Market-geometry intake, 2026-12-24 (program GEOM, draft)

Written in a claude.ai chat, outside the repo, from a read-only clone at `b05a13b`. It hands the desk a document the user built in that chat and asks for three things: check it against the registry, register what is new, and queue it. Nothing in the repo was changed and no statistic was computed on market data.

- **Source:** "Geometria de mercado: formalização, testes e variantes", https://claude.ai/artifact/Bva6MyYxgYSWHULmyeXTXB, tab "Spec para o harness" (sections 4 to 8: pivot pseudocode, placebos, 22 pattern hypotheses, 6 benchmarks, 12 mini-edges). The document was written before its author had read this repo, for a Binance 5-minute universe.
- **Draft block:** `research/hypotheses_pending/GEOM.yaml` (H-GEOM-1 to 7), same format as the registry, not appended.
- **Reading done for this map:** CLAUDE.md, docs/RESEARCH_PROTOCOL.md, research/KNOWLEDGE.md, programs/AGENT_RULES.md, the 2026-12-24 plan and options audit, vecopen SPEC / CLAUDE / phase 3 and 4 reports, the report heads of vector_candles, pivot_geometry, intraday_geometry, srz_stageA, modx_stage4, dcx, and the titles and recorded verdicts of all 1,563 registered ids. The map below rests on titles and report summaries, not on every test definition: **the desk should confirm or correct each row before acting on it.**

## Kickoff prompt for the Claude Code session

> Read `research/programs/geometry_intake_2026-12-24.md` and `research/hypotheses_pending/GEOM.yaml`. (1) Check the gap map row by row against the registry and reports and correct it where it is wrong. (2) Answer the five questions in section 5. (3) For each H-GEOM id: adapt the data tier to the lake, state the design freeze in the diary, then append the block under the registry lock before any fit. (4) Do not re-run anything the map marks as answered. (5) Report back with the corrected map, the frozen design and the run order. Research only; every rule of CLAUDE.md, RESEARCH_PROTOCOL.md, AGENT_RULES.md and vecopen/CLAUDE.md applies.

## 1. Headline

Of the document's 40 base tests, the registry already answers 27, another 6 wait on reads that are registered but not yet made, 6 are new and 1 is dropped. Most of the 27 go against the user's thesis: levels are places, not walls or magnets (R-PX-4, H-SRZ-3 in both segments), confluence lowers the hold rate relative to geometry (H-SRZ-4), first tests break more than later ones (H-SRZ-5), and no context or flow state changes that (MODX stage 4). Of the document's 18 simple rules, only trend and carry have support here, and both are already in the Book v1 proposal.

Three things are left that the registry does not answer:

1. **The leg-origin claim itself has never been read.** H-VO1 / H-VO2 have no result: vecopen's last registry line is gate G1 (leak audit, pass, 2026-11-14), and there is no report or registry line for phase 5 (G2, treated vs three placebo families). It is the powered test of the user's central object (349,259 matched pairs in phase 3). Two in-sample descriptive tables point the user's way, weakly: leg origins are the only level type above the geometric null (+1.4 pp, n 5,007, MODX stage 4; +0.6 pp in SRZ), while unswept swings are at −4.0 pp.
2. **Structure and compression were tested as strategies, never as statistics against their combinatorial nulls** (H-GEOM-1 to 3).
3. **The price side of the expiry pin** needs open interest by strike, which has no history in the lake (H-GEOM-7, forward only).

## 2. Gap map: pattern hypotheses (document section 7)

Verdicts are in-sample / holdout: S supports, X contradicts, ? inconclusive, – no result.

| Doc id | Claim | Registry | Verdict | Action |
|---|---|---|---|---|
| A1 | Leg-origin levels fill at a rate different from diffusion and placebo | H-VO2 (–), H-VZ4 (X/S), H-SRZ-1 (S/?), H-SRZ-2 (X/?), H-FPT-9, -10 (–) | zones add 0.02–0.05 % of touch log loss; confluence zones touched 0.5 pp less | **run vecopen G2** |
| A2 | First touch holds more than placebo | H-VO1 (–), H-VZ1 (X/X), H-GT3 (X/X), H-SRZ-3 (S/S: zones hold less) | refuted for levels in general; leg origins unread | **run vecopen G2**; H-GEOM-6 |
| A3 | Hold rate by touch order and age | H-SRZ-5 (X/?), H-VZ3 (X/X) | first tests break more | answered; by-kind lens inside G2 |
| A4 | Dose-response in timeframe and leg speed | none | – | **new: H-GEOM-4** (after G2) |
| A5 | Trend away lowers the fill hazard | H-FPT-7 (–), H-FPT-22 (S/S) | drift inputs not needed for touch odds | **new: H-GEOM-5** |
| B1–B3 | Confluence, level count and level-type count raise the hold | H-SRZ-4 (X/?), H-SRZ-2 (X/?) | −0.033 logit per kind group | answered, do not re-run |
| B4 | Breaks of confluent zones run further | SRZ table (overshoot 1.95 → 1.80 σ as confluence rises), H-MODX-50 (S/S) | descriptive, opposite sign | answered |
| C1 | Intact structure continues more than its null | H-GT1, H-GT2 (X/X) tested Sharpe only | – | **new: H-GEOM-1** |
| C2 | With-structure legs overshoot more | H-DCX-1 (?/?), H-DCX-6 (X/X) | real − null +0.081 (z 0.89) / +0.005 | answered |
| C3 | Trend pressure lowers the hold (Péclet interaction) | H-MODX-41 to 47 (?/?), H-MODX-43 (S on one of four / ?), H-MODX-58 (forward) | in-sample zero, holdout −2 to −3 pp | wait for H-MODX-58 |
| C4 | Pullback entry beats breakout and random entry | H-BOS5 (S/?), H-DCX-3 (X/?), H-MODX-31 (?/?) | mixed | stage 2 only if G2 passes |
| C5 | Hold depends on slow / fast state agreement | H-GEO15 (?/X), H-MODX-43 | no persistent dependence | answered |
| D1 | Contractions are over-represented | none | – | **new: H-GEOM-2** |
| D2 | Compression precedes expansion | H-VCL5 (X/X), H-VB3 (X/S/X), H-OPX1 (?/?), H-RELX-17 (?/?) | no gain | answered |
| D3 | Asymmetric patterns break their way, beyond trend | H-TF-2 (?/?), H-TF-3 (?/X) tested the FLAG_BO book | – | **new: H-GEOM-3** |
| D4 | Breakouts continue more than the null | H-GEO11 (X/?), H-BOS1 (X/?/X), H-XVB-5 (?/X) | no | answered |
| Abs1 | Absorption at a level predicts the bounce | H-MODX-46, -47 (?/?), H-RELX-27 (?/?), H-SRZ-F1, H-ICE1 (forward) | holdout-only hint (RELX-27 +0.15 σ, p 0.015) | wait for the forward reads |
| Abs2 | Origin-bar volume raises the hold | H-VZ2 (X/X), H-VC5 (X/X/X) | no | answered |
| Abs3 | Absorption lowers the next displacement | H-OF1 (–/X), H-NN5 | flow is an activity gauge | answered |
| Abs4 | Absorption reverses more in extended legs | H-RELX-24 (?/?), H-RELX-35 (?/X) | no | answered |

## 3. Gap map: benchmarks and mini-edges (document section 8)

| Doc id | Rule | Registry | Verdict | Action |
|---|---|---|---|---|
| CB1, CB2 | TSMOM 28d; MA 20d | H-TR1, WS16, TRB, TRX, zoo of 21 | the one surviving family; one bet (corr 0.97) | answered; in Book v1 |
| CB3 | XS momentum 3 weeks | H-WS08-15 (X/?), H-XSX-1 (S/?), H-XSEW-1 (X/X/X) | not net | answered |
| CB4 | Reversal in the illiquid half | H-WS08-16 (X/?), H-SEC2 (X/S), H-RELX-7 (S/S, book negative) | below costs | answered; confirm the liquidity-tier split was in XSX |
| CB5 | Funding carry | H-C1 (S/S, decayed), H-CARRY-1 to 3 (?/?) | in Book v1 | answered |
| CB6 | Intraday momentum | H-IN1-23 (X/X), H-TF4 (?/X/X) | no | answered |
| CE1 | Fade extreme funding | H-P1 (X/S), H-WS08-2 (X/?), H-RELX-16 (S/S, tails) | tail information, not direction | answered |
| CE2 | Drift around the funding print | H-NS1 (?/S), H-GEO5 (?/?) | +0.018 σ (t 1.8) | answered |
| CE3 | Fade liquidation cascades | H-OF3 (–/?), H-RB1 (X/X/X), H-RELX-13 (S/?), H-OF7 (forward) | clusters continued | wait for H-OF7 |
| CE4 | Return × ΔOI states | H-P2 (X/X), H-TR-21 (?/?), H-RELX-14, -29 (?/?) | no | answered |
| CE5 | Fade the premium z | H-WS08-3 (S/S), H-RV4 (–, forward), H-TSX-4 (–/X) | basis predicts lower returns | answered; H-RV4 has no result |
| CE6 | Binance leads | H-WS10-12, -13 (–/?), H-RELX-2 (?/?), H-TVTP6b (–/?), H-OF5 (–/X) | not exploitable | answered |
| CE7 | Max-pain pin | H-NS2 (X/X) tested vol only | – | **new, forward only: H-GEOM-7** |
| CE8 | Dealer gamma × intraday momentum | none; CB6 base effect refuted | – | **drop**: no OI by strike, no base effect |
| CE9 | Round numbers hold | H-GEO13 (X/X) | they break more (+0.050, t 2.9) | answered |
| CE10 | CME gaps fill | H-W4 (X/S) | random-walk rate in sample | answered (flip, watch) |
| CE11 | Session returns; first-hour breakout | H-NS3 (X/X), H-GEO2 (?/X), H-GEO11 (X/?), H-IN1-18 (X/X) | no | answered |
| CE12 | Return × volume and × taker imbalance | H-RELX-23 (X/?), H-RELX-35 (?/X), H-SEC3 (X/X) | no | answered; confirm the interaction form was covered |

## 4. Proposed run order

1. **vecopen phase 5 (gate G2), as specified, nothing changed.** It answers A1, A2 and H-VO1 / H-VO2 with the frozen baseline. If something blocks it (CFD data, a user decision still open after the timeframe-group decision of 2026-11-14), say what.
2. **H-GEOM-1, 2, 3** on the existing DC pivot stream (4h, 23 perps): cheap, bars only, one statistic each.
3. **H-GEOM-6** (post-hoc, holdout read once) on the stored MODX stage-4 events: one query. Expect "inconclusive" (about 470 holdout events).
4. **H-GEOM-5**, which needs the FPT GLM-L probabilities as the offset.
5. **H-GEOM-4** only after G2 is recorded.
6. **H-GEOM-7** registered now, first read at 26 weeks, if the desk snapshots are archived.

Stage 2 (execution forms E1 to E6 of the document) is not proposed: by R-PX-4 and H-GEO16 no geometry rule is executable, and a stage 2 would need G2 or H-GEOM-1 to pass first.

## 5. Questions for the desk

1. Why did vecopen stop after G1? Is phase 5 waiting for the user, for CFD data, or for compute?
2. Are the desk snapshots with Deribit max pain archived at a fixed time each day, and since when?
3. Was the liquidity-tier split of short-term reversal (CB4) inside the XSX multiverse?
4. Does the placebo set already include a time-shifted placebo (the same σ-distance at a matched other timestamp)? The document's P2 is that; the price-shifted one (P1) matches vecopen family 2.
5. Which of the 13 segment flips in KNOWLEDGE section 6 touch geometry (H-VZ4, H-VC2, H-W4, H-AU1) and have a forward runner?

## 6. For the options work (Deribit chat)

What this intake changes for the options research list of `2026-12-24_robust_book_and_options_plan.md`:

- **Strikes at levels carry no directional edge.** Use the card's `p_touch` (FPT GLM-L) for strike and barrier placement. A short strike behind a zone is not protected by it: zones break at least as often as random prices, and a break runs a median of about 1.9 σ beyond the far edge within 4 h (SRZ).
- **Do not key long vol on compression** (H-VCL5 X/X, H-OPX1 ?/?). H-GEOM-2 only asks whether compressions are over-represented.
- **Pinning:** the vol side is refuted (H-NS2); the price side is H-GEOM-7, forward only. Dealer-gamma conditioning is dropped.
- **ETH has no real option prints** in the lake; any ETH structure from the document is a model price until the user decides on the Deribit history download.
