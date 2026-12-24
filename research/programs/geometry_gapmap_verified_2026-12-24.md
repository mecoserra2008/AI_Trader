# Market-geometry gap map, verified against the registry (program GEOM, 2026-12-24)

This checks the intake's gap map (`research/programs/geometry_intake_2026-12-24.md`, sections 2 and 3) row by row against `research/hypotheses.yaml`, `research/hypotheses_results.jsonl` (state at commit f5efb05), the reports it cites and the forward runners. It also answers the intake's five questions (section 5). The registration that follows from it is block GEOM (`research/hypotheses_pending/GEOM.yaml`, commit f5efb05). The intake's draft `hypotheses_pending/GEOM.yaml` was never in the repo; the block there is new.

Verdicts are written in-sample / holdout (/ pooled where it exists). S = supports, X = contradicts, ? = inconclusive, – = no result.

## 1. What changed relative to the intake

The intake is right on almost every row. These are the corrections:

1. **vecopen G2 cannot run now (rows A1, A2).** It is blocked by a user decision, not by compute. On 2026-11-14 the user set the vecopen universe to "crypto plus BlackBull CFDs together". The G1 audit (`vecopen/reports/phase_4_g1.md`) passed on the 20 crypto assets only. It states that G1 "must be re-run when CFD data lands", and the diary entry of 2026-11-14 22:10 says: "Next: gate G2 (phase 5), which per the user decision waits for the BlackBull CFD data (cTrader token)." No CFD research data exists in `vecopen/data/research`, and this program may not call cTrader. Running G2 on crypto alone would change the user's universe decision and would need the user's written approval (vecopen rule 1). So G2 and H-GEOM-4 stay queued.
2. **Row CB4 (reversal in the illiquid half) is not answered.** The liquidity-tier split was never tested:
   - XSX's universe is DCX tiers 1-3 only (the 30 most liquid names). Its multiverse has no liquidity dimension, and T4 appears only in cluster fits and descriptive tables.
   - WS08-16 ran on names above 20 M USD of daily turnover.
   - The closest evidence is an unregistered XSX descriptive lead: within-sector 1-day reversal among T1-T4, IC −0.030 (p 0.004) in-sample and −0.032 (p 0.001) in the holdout.
   - CB4 goes to the INTAKE list (section 4).
3. **Row Abs1: two of the three forward reads it waits for are not being collected.**
   - H-SRZ-F1 and H-ICE1 are registered as forward tests, but no runner collects them. The SRZ forward runner scores H-SRZ-1..4 only, and nothing collects iceberg events.
   - H-MODX-58 is being collected: it reads the SRZ forward rows once on 2027-05-29.
   - So the only thing to wait for on Abs1 is the H-RELX-27 lead, which is holdout-only. Its forward check is not registered.
4. **Row C3 needs more detail.** H-MODX-41..47 are not all ?/?:
   - H-MODX-43 is S/? on D4 only (MS-AR drift, Holm 0.034).
   - H-MODX-45 is S/? on the vol ratio (Holm 0.008), which is not a context direction.
   - The rest are ?/?.
   - H-MODX-58 (forward) is the right thing to wait for; its events are collected by `srz.runner`.
5. **Row C4: H-DCX-3's "X" is not evidence against pullbacks.** H-DCX-3 registered the claim "Type I limit entries have no positive edge (negative mean)". "Contradicts" there means the in-sample mean was +0.009 R, not negative, and the holdout is inconclusive (−0.037 R). H-BOS5 is S/?/? (pooled inconclusive).
6. **Row A3: H-VZ3 is not a touch-order test.** It tests "taken levels are switched off". The only touch-order evidence is H-SRZ-5 (X/?).
7. **Row B4: the closer ids are H-MODX-51 and H-MODX-59.** H-MODX-51 (S/?, aligned breaks run about 4 % further) and H-MODX-59 (forward) fit B4 better than H-MODX-50 (S/S, ordinal score).
8. **Row CE5: H-RV4 is forward-registered but uncollected.** It is not in `forward_tests.py`, so "no result" will stay true.
9. **The A1 row's FPT entries (H-FPT-9, -10) have no result**, as the intake says. FPT stage S4 never ran.
10. **H-GT3 carries two records per segment.** The supports rows (flat 0.5 null) were superseded the same evening by a correction to X/X (per-event driftless null 0.55-0.57, excess z 0.8). The intake's X/X is the standing verdict.

Count after correction. Of the 40 base tests:

| status | count | which |
|---|---|---|
| answered | 26 | the intake's 27 minus CB4 (CE12 stays answered, but its exact interaction form is sent to INTAKE as a cheap check) |
| waiting | 6 | A1, A2 (vecopen G2, **blocked**; H-GEOM-6 / 6F are the cheap proxies), C3 (H-MODX-58, collected), C4 (needs G2 or H-GEOM-1 first), CE3 (H-OF7, collected), Abs1 (its forward ids are **not collected**: nothing usable will arrive unless they are wired up) |
| new in GEOM | 6 | C1, D1, D3, A4, A5, CE7 (plus the post-hoc A2 proxy H-GEOM-6 and its forward twin 6F) |
| to INTAKE | 1 | CB4 |
| dropped | 1 | CE8 |

## 2. Pattern rows (spec section 7), verified

| Doc id | Registry (verified) | Verdict | Action now |
|---|---|---|---|
| A1 | H-VO2 –; H-VZ4 X/S (flip); H-SRZ-1 S/?; H-SRZ-2 X/?; H-FPT-9, -10 – | magnet not shown; zones add 0.02-0.05 % touch log loss | vecopen G2 **blocked** (CFD decision); H-GEOM-6 / 6F as the cheap proxy |
| A2 | H-VO1 –; H-VZ1 X/X; H-GT3 X/X (after correction); H-SRZ-3 S/S (zones hold less) | refuted for levels in general; leg origins unread | H-GEOM-6 (post-hoc, holdout once), H-GEOM-6F (forward) |
| A3 | H-SRZ-5 X/? (H-VZ3 is a different claim) | first tests break more | answered |
| A4 | none | – | H-GEOM-4, after G2 |
| A5 | H-FPT-7 –; H-FPT-22 S/S | drift inputs beyond GLM-L not needed (funding / OI / basis) | H-GEOM-5 (60-day trend vs frozen GLM-L/1h) |
| B1-B3 | H-SRZ-4 X/?; H-SRZ-2 X/? | confluence lowers the hold relative to geometry | answered |
| B4 | SRZ overshoot table (1.95 → 1.80 σ); H-MODX-51 S/?; H-MODX-59 forward | descriptive, opposite sign | answered (H-MODX-59 collecting) |
| C1 | H-GT1 X/X, H-GT2 X/X (Sharpe only) | – | H-GEOM-1 |
| C2 | H-DCX-1 ?/?; H-DCX-6 X/X | real − null +0.081 (z 0.89) / +0.005 | answered |
| C3 | H-MODX-41..47 (43: S on D4 / ?; 45: S on vol ratio / ?; rest ?/?); H-MODX-58 forward | in-sample zero, holdout −2 to −3 pp | wait for H-MODX-58 (2027-05-29) |
| C4 | H-BOS5 S/?/?; H-DCX-3 X/? (its X means "not negative"); H-MODX-31 ?/? | mixed | stage 2 only if G2 or H-GEOM-1 passes |
| C5 | H-GEO15 ?/X; H-MODX-43 | no persistent dependence | answered |
| D1 | none | – | H-GEOM-2 |
| D2 | H-VCL5 X/X; H-VB3 X/S/X (flip); H-OPX1 ?/?; H-RELX-17 ?/? | no gain | answered |
| D3 | H-TF-2 ?/?, H-TF-3 ?/X (FLAG_BO book) | – | H-GEOM-3 |
| D4 | H-GEO11 X/?; H-BOS1 X/?/X; H-XVB-5 ?/X | no | answered |
| Abs1 | H-MODX-46, -47 ?/?; H-RELX-27 ?/? (holdout hint); H-SRZ-F1, H-ICE1 forward but **uncollected** | holdout-only hint | nothing usable is being collected; a forward H-RELX-27 check would need registering |
| Abs2 | H-VZ2 X/X; H-VC5 X/X/X | no | answered |
| Abs3 | H-OF1 –/X; H-NN5 ?/S/? | flow is an activity gauge | answered |
| Abs4 | H-RELX-24 ?/?; H-RELX-35 ?/X | no | answered |

## 3. Benchmark and mini-edge rows (spec section 8), verified

| Doc id | Registry (verified) | Verdict | Action now |
|---|---|---|---|
| CB1, CB2 | H-TR1 S/X; WS16, TRB, TRX, trend zoo | the one surviving family (corr 0.97) | answered; in Book v1 |
| CB3 | H-WS08-15 X/?; H-XSX-1 S/?; H-XSEW-1 X/X/X | not net | answered |
| CB4 | H-WS08-16 X/? (liquid names only); H-SEC2 X/S (flip); H-RELX-7 S/S (residual s-score; book negative) | **no liquidity-tier split anywhere** | **to INTAKE** |
| CB5 | H-C1 S/S (decayed); H-CARRY-1..3 ?/? | in Book v1 | answered |
| CB6 | H-IN1-23 X/X; H-TF4 ?/X/X | no | answered |
| CE1 | H-P1 X/S (flip); H-WS08-2 X/?; H-RELX-16 S/S (tails) | tail information, not direction | answered |
| CE2 | H-NS1 ?/S; H-GEO5 ?/? | +0.018 σ (t 1.8) | answered |
| CE3 | H-OF3 –/?; H-RB1 X/X/X; H-RELX-13 S/?; H-OF7 forward (collected by forward_tests) | clusters continued | wait for H-OF7 |
| CE4 | H-P2 X/X; H-TR-21 ?/?; H-RELX-14, -29 ?/? | no | answered |
| CE5 | H-WS08-3 S/S; H-RV4 forward, **uncollected**; H-TSX-4 –/X | basis predicts lower returns | answered |
| CE6 | H-WS10-12, -13 –/?; H-RELX-2 ?/?; H-TVTP6b –/?; H-OF5 –/X | not exploitable | answered |
| CE7 | H-NS2 X/X (vol only) | – | H-GEOM-7, forward only; logger built |
| CE8 | none | – | dropped (no OI by strike history, no base effect) |
| CE9 | H-GEO13 X/X | round numbers break more | answered |
| CE10 | H-W4 X/S (flip, no forward runner) | random-walk rate in sample | answered (watch) |
| CE11 | H-NS3 X/X; H-GEO2 ?/X; H-GEO11 X/?; H-IN1-18 X/X | no | answered |
| CE12 | H-RELX-23 X/?; H-RELX-35 ?/X; H-SEC3 X/X | no | the exact r_t × volume-z / r_t × taker-imbalance regression is **not in the registry**; to INTAKE as a cheap check |

## 4. Answers to the intake's five questions

**1. Why did vecopen stop after G1?** It is waiting for the user, through the CFD data. It is not waiting for compute.
- The universe decision (crypto plus BlackBull CFDs together, 2026-11-14) makes G2 wait for CFD research data.
- G1 itself has to be re-run once CFD data lands: `test_no_cfd_research_data_yet` fails on purpose as soon as a CFD file appears, and three CFD-only code paths have never run on real data (non-UTC sessions, `events.base_bars_per_tau` for non-24h sessions, the Panama roll columns).
- There are 12 registry lines, the last being G1 (seq 11, 2026-11-14 22:08). Nothing has been appended since.
- To unblock it, the user must either supply the CFD data (the read-only cTrader route; this program does not touch cTrader) or approve in writing a crypto-only G2 as a registered deviation (vecopen rule 1). G2 also needs the stats reviewer in a fresh context, per SPEC section 8.

**2. Are the desk snapshots with Deribit max pain archived at a fixed time each day, and since when?**
- They are archived every 30 minutes (hh:09 / hh:39) while the desk runs, not at one fixed time.
- Each `research/desk/<date>/<HHMM>/news.json` holds an `options` block for BTC and ETH, covering the 3 nearest Deribit expiries. Each expiry has max pain, OI in coins and USD, the put/call OI ratio and the top 3 call and top 3 put strikes by OI.
- Coverage: 5 snapshots on 2026-11-15, then from 2026-12-06 12:40 on. Days 12-10, 12-14 and 12-15 are missing, and 12-09 and 12-16 are partial (laptop standby).
- Full OI by strike is **not** archived, only the top 3 strikes.
- The archive is untracked in git; only 2026-11-15 is committed. A deleted folder is lost.
- The H-GEOM-7 logger extracts the E − 24 h snapshot for every expiry into `data/research/geom/maxpain/rows.parquet`. On its first run it found 22 pre-registration rows (11 BTC + 11 ETH expiries since 12-08), 16 of them resolvable from the lake.

**3. Was the liquidity-tier split of short-term reversal (CB4) inside the XSX multiverse?** No. XSX used tiers 1-3 only (30 names a day). Its multiverse dimensions are ranking, lookback, skip, book, weighting, rebalance, neutrality and sign. Liquidity is not one of them. See correction 2.

**4. Does a time-shifted placebo already exist?** Not for levels. The placebos that exist:
- Time-shifted placebos exist for **event studies**: news / precise-token events 7 days earlier, "previous-day clock time" in HFFX, per-auction and per-meeting time shifts in COMPA, circular time shifts in COMPB.
- For **levels**, every placebo is price-side:
  - vecopen family 2 (level displaced ±1-3 ATR, the spec's P1) and family 3 (other prices of the origin candle);
  - vecopen family 1 (non-origin opens matched on age, departure and ATR regime: other timestamps, but not "the same σ-distance at a matched instant");
  - SRZ / MODX vol barriers at ±0.5 / ±1 σ₁ at the same instant;
  - H-BO1's same-σ-distance level at the same time.
- GEOM declares the spec's P2 (same σ-distance, same symbol, σ tercile, hour bucket, > 5 days away, same segment). H-GEOM-7 uses it (window E − 36 h .. E − 12 h). For the level tests that run now (H-GEOM-6), the stored placebo is P1-type only. A P2 for zone events would need the SRZ chain rebuilt at shifted times, which is queued with H-GEOM-4.

**5. Which of the 13 segment flips touch geometry, and which have a forward runner?**
- The flips that touch geometry: H-VZ4 (vector-open magnet), H-VC2 (swept zones revisited), H-W4 (CME gap fill), H-AU1 (acceptance outside value), H-AU3 (balance / imbalance regimes) and H-VB3 (squeeze-release breakouts). H-VC1 (vector-candle continuation) and H-VB2 (vol surprise) are candle / vol-shape flips at the edge of geometry.
- **None of them has a forward runner.** The runners are `forward_tests.py` (H-LEV6, VM6, OF6, OF7, NN7, LEV7, NN10, DS4, SP4, PD5; TP1b and MS5b in the status file), `srz.runner` (H-SRZ-1..4, plus the rows H-MODX-58 / 59 and H-GEOM-6F will read) and the desk_start loops (none of these ids).
- These flips were read on 2026-11-07..10 with about 129 holdout days. The protocol forbids a second read of the same holdout. The honest re-check is a forward extension: the same test on data after the original read date, registered as a new id.
- **Suggestion for the desk:** register H-VZ4F, H-VC2F and H-W4F (CME gap: from 2026 the CME trades without the weekend pause, so H-W4F may have no events), all bar-only and cheap.

## 5. Spec items not yet tested, for the INTAKE pipeline

These are not tested here. Each was checked against this map, `strategy_intake_2026-12-24.md` and the registry (including the COMPA / COMPB blocks registered on 2026-12-24).

| spec id | rule | why it is new | data |
|---|---|---|---|
| CB4 | 1-day cross-sectional reversal by liquidity tercile (the illiquid half), with the 1-day momentum control in the 10 most liquid | never split by liquidity (Q3) | ALTWK / DCX T1-T5 universe (777 perps, delisted included) |
| CE12 / ME5 | next-day return on r_t, r_t × volume z and r_t × taker imbalance (Campbell-Grossman-Wang) | the interaction regression itself is absent; SEC3 / RELX-23 / RELX-35 are different forms | lake daily + flow_bars; ALTWK |
| ME11 | proximity to the 252-day (crypto 365-day) high, with spanning against TSMOM | no registry entry | lake daily; futures (TRENDSR set) |
| ME4 | pre-release momentum: the 30 min before CPI / NFP / FOMC predict the post-release move (TY, ES) | H-GEO3 is variance only; INTAKE1 pre-FOMC is a 24 h drift | BlackBull 1m CFDs (US500, bonds if offered), events_calendar |
| ME1 | FOMC window (t − 2 to t + 1) long duration in Treasury futures | COMPA FOMCC is ES; INTAKE1 pre-FOMC is equities | TRENDSR futures daily (TY, FV, US) |
| ME2 | post-FOMC drift following the day's surprise (20-50 days) | absent; needs a surprise series (fed funds futures or a public surprise dataset) | data gap: declare before registering |
| ME3 | intraday auction concession (the hours before a Treasury auction) | COMPA TAUC is daily | needs intraday Treasury futures: data gap |
| ME8 | overnight reversal of the closing-hour signed imbalance (ES) | the overnight program tested gaps and night drift, not this | BlackBull 1m CFD tick volume (no true sign): weak proxy |
| Bond 1-month momentum (Sihvonen) | long Treasuries after a positive month, flat otherwise | TRENDSR covers 12-month-style trend, not the 1-month bond rule | TRENDSR futures daily |
| Bond last-30-minutes momentum | Baltussen rule on bond futures | INTAKE1 P5 ran on index / metal / oil CFDs | BlackBull 1m bonds if offered |
| CB5 variant | cash-and-carry using BTC / ETH dated futures instead of funding | only XAUT dated futures were tested | Bybit / Deribit dated futures history: check availability |
| CE3 2 × 2 | large 15-min moves with vs without a liquidation cluster, faded for 1-4 h | H-RELX-13 / RB1 / OF7 do not run the with-without contrast | lake liquidations (2025+), 1m bars |

Already covered and not listed: auctions daily (COMPA TAUC), Treasury month-end (COMPA TME), slow/fast dynamic trend (COMPA DYNT), FX carry (COMPA FXC), pre-FOMC equities (INTAKE1), intraday momentum (INTAKE1), ORB (XVB, GEO11), round numbers / prior-day levels (GEO13, SRZ pext), gap fill (TF1, W4), pinning (H-GEOM-7), dealer gamma (dropped).
