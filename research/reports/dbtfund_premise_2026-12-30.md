# DBTFUND premise D-DBTFUND-P (2026-12-30)

Programme DBTFUND (IDEATION-13, research/ideation/2026-12-30b_candidates.md, programme 3; specs in 855c262) replicates two survivors on a third venue: H-FCAP-2 (FUNDR's F1-lite regime forecast against Markov persistence) and H-AUD-FREAD (the funding run-rate overstates realised funding at decile extremes), on Deribit BTC and ETH perpetual funding from 2019-06. This is its premise step (charter v3 PS-1 / RB-1), committed alone before the registration.

- **Seen before registering:** reproductions on the parents' own samples, Deribit data QA and counts, synthetic metric checks, pilot powers on seen parent data (Bybit BTCUSDT / ETHUSDT, FUNDR's L20 and READAUD's sample) and code pins. No DBTFUND statistic was computed: no Deribit Brier gain, skill or base rate, and no Deribit realised / run-rate ratio. The run code was exercised once on synthetic AR(1) funding series to check the code paths.
- **Inputs (read-only):** the lake (`Lake.read_asof`: alt_series source=deribit perp_funding_1h and _8h, Deribit perpetual 1h bars, Bybit funding for the pilot), FCAP's f2_panel and fcap2.json, REPL's fcap_panel_bn and fcap.json, REPL-2b's fread_bn_origins and res_fread_bn.json, READAUD's fread_origins and fread.json, altwk raw funding and casclong by1h (the feature rebuild).
- **Code:** src/ai_trader/research/dbtfund/ (common, data, premise, run, record, later), frozen in this commit. Tests: tests/test_dbtfund.py (12, offline, pass).
- **Outputs:** data/research/dbtfund/ (premise.json, premise_{repro,qa,synth,pilot,pins}.json, the frozen input files in `in/`; under 3 MB).
- **Runs:** every job ran under the governor (light slot, 1 thread, `--mb 600`, name dbtfund). Nothing was downloaded, and no process, config, crate, engine, lake or archive file was touched. data/research/options* and deribit_ticks were not read.

## RB-1 reproductions (all exact)

| check | result |
|---|---|
| H-FCAP-2: `fcap2.walk` on FCAP's stored f2_panel | Brier 0.126214 vs Markov 0.127543 (HLN t 5.3459, 542,650 perp-origins) IS; 0.122639 vs 0.123556 (t 4.5383, 242,648) HO: equal to fcap2.json |
| H-FCAP-2: `fcap2.perp_features` rebuilt from altwk funding + by1h | ARBUSDT, WIFUSDT, ONDOUSDT equal to the cached panel rows on t, pct, pct_fut, dpct24, dloi24, r24z, tsign |
| H-REP-FCAP-BN: `repl.fcapbn.walk` on REPL's Binance panel | Brier 0.146452 vs 0.150285 (t 6.138) IS, 0.127778 vs 0.129139 (t 2.529) HO: equal to fcap.json |
| this module's `origin_d` against walk's DM | HLN t equal on the Binance panel in both segments (so the week bootstrap reads the same per-origin gains as the registered DM) |
| H-REP-FREAD-BN: READAUD's frozen test on REPL-2b's origins | 7D median ln ratio -1.1656 (n 19,372) IS, -1.3000 (3,059) HO; 24H -0.6317 / -0.8078; p_reg equal |
| H-AUD-FREAD: the same on READAUD's origins | 7D -1.7579 (32,168) / -1.9279 (8,794); 24H -1.0628 / -1.1921; p_reg equal |

## Deribit data (D-DBT-FUND-QA re-measured on the registered cut)

- **Cut.** Lake rows with known_ts before 2026-12-30 00:00 UTC. Both coins have 66,453 hourly prints (2019-06-01 00:00 .. 2026-12-29 22:00), 2 missing hours, no NaN and no duplicates. Every print is known exactly 1 h 2 s after its event_ts.
- **Semantics** (crates/at-alt/src/deribit.rs). A print with event_ts e is Deribit's interest_1h for the hour [e, e + 1 h). The lake's perp_funding_8h is Deribit's rolling interest_8h stamped the same way. It tracks the sum of the eight 1h prints ending at its stamp (correlation 0.9989 / 0.9985), but equals it on only 2.5 % / 1.5 % of rows, as IDEATION-13 found.
- **Construction (fixed here).** F8(T) = the sum of the eight prints with event_ts T - 8 h .. T - 1 h on the 00 / 08 / 16 UTC grid: the interest accrued over [T - 8 h, T), known at T + 2 s. A grid point with a missing print is dropped, never filled (1 per coin). That leaves 8,305 grid points per coin, 2019-06-01 08:00 .. 2026-12-29 16:00 (= T_END). F8 against the lake's 8h figure stamped T - 1 h has correlation 0.9995 / 0.9994. Annualised mean 7.3 % (BTC) and 5.1 % (ETH); exact zeros 2.0 % / 1.0 % of grid points.
- **Desk comparator (PS-1 a).** `desk/xs.py funding_stats` on the F8 series equals READAUD's origin features (pct, last, interval 8 h, n and the annualised run-rate) on 6 random origins. The run-rate the claim tests is therefore exactly what the desk would print for this series: the last 8h value x 21 for 7 days.
- **Features.** The lake has no Deribit open interest, and its Deribit perpetual 1h bars end 2026-10-10 14:00 / 12:00. The registered F1-lite is therefore funding-only (pct, in_side, dpct24). It reuses `fcap2.perp_features` unchanged, fed a synthetic constant-close hourly bar file without OI. That makes r24z, tsign and the two OI terms constant, and the standardised logistic gives them no weight (checked on the synthetic run). The price features from the Deribit bars are a descriptive arm (14,558 rows, last origin 2026-10-07 08:00).
- **Pin rule.** FCAP's clamp-pin rule (every print in the last 24 h exactly 0.0001 per 8 h) marks nothing on Deribit, so the primary equals the no-pin-rule variant. Deribit's dead zone pays exactly zero instead: 12 (BTC) and 1 (ETH) states have three zero 8h values in a row (descriptive only).
- **Timing.** The FCAP-2 features at origin T use F8 values up to T, known at T + 2 s. FCAP-2 also treats a Bybit settlement as known at its stamp. Targets are the state 72 h later.

## Segments and counts

- **REP-FCAP-DBT.** pct is defined from 2019-07-16 08:00 (45 days of window). The first refit is 2020-01-01, with 996 training rows; refits are quarterly and expanding through 2026-10-01. llm_in_sample: origins 2020-01-01 .. 2026-06-28 00:00, 7,111 per coin. clean_holdout: origins 2026-07-01 00:00 .. 2026-12-26 16:00 (targets end at T_END), 537 per coin. Share of states in a decile side now: bottom 11 % / top 14 % IS, 15 % / 15 % HO.
- **REP-FREAD-DBT.** 00:00 origins with a 90-day history: 4,980 IS (t + 7 d <= 2026-07-01), 350 HO (2026-07-01 .. 12-22). Decile extremes before eligibility: 1,062 IS and 71 HO.

## Pilot power (PS-1 e; seen parent data, disclosed)

- **REP-FCAP-DBT.** The registered pipeline (funding-only, same segments, refits from 2021-01-01) was run on Bybit BTCUSDT + ETHUSDT lake funding. These two coins are in FUNDR's L20, the F1 parent sample. Mean gain 0.0054 IS (skill 3.3 %, week-bootstrap SE 0.00098, DM SE 0.00081) and 0.0056 HO (2.9 %, SE 0.0023 / 0.0021, 537 origins). Power with the larger SE: at the pilot's effect 1.00 IS, 0.77 HO; at half of it (0.0027) 0.86 / 0.32; at H-REP-FCAP-BN's HO skill of 1.05 % (0.0020) 0.67 / 0.23.
- **REP-FREAD-DBT.** READAUD's BTCUSDT / ETHUSDT eligible origins give a median ln ratio of -1.53 (n 777, SE 0.32) IS and -1.29 (n 61, SE 0.92) HO. Scaled to Deribit's extreme counts, the SEs are 0.27 IS and 0.85 HO. Power at a ratio of 0.3: 0.97 IS, 0.31 HO; at 0.5: 0.53 / 0.14.
- **IP-1.** Both holdouts have power below 0.5 at the effects the in-sample segment could plausibly show. So REP-FCAP-DBT-L and REP-FREAD-DBT-L (2027-01-04 .. 06-30 origins, read on or after 2027-07-08) are registered with the block, as the ideation proposed.

## Synthetic checks (all pass)

- F8 equals the sum of the eight prints before T, drops a window with a missing print, and respects t_end.
- The verdict rules behave on extremes: an empty sample, the decisive p as the maximum of two, a -inf median (every payer received funding), fewer than 30 origins, zero variance.
- End to end on synthetic AR(1) funding with a dead zone: the frozen feature builder, walk, origin_d (DM equal to walk's in both segments), and READAUD's origins. Every eligible origin has an 8 h interval and 21 settlements in 7 days.

## Pins

`later.PINS` holds the sha256 of 34 frozen functions (fcap2, fundr.data, life.dm, readaud.fread / common, repl2b.freadbn.week_sign_p, and this module's builders and rules) and two constant strings. The later reads refuse to run if any pin changed, unless run with `--allow-changed`, which records every changed pin as a deviation. The premise checked that the pins equal the code.

## Decisions fixed here (before registration)

1. **8h values come from the 1h prints** (F8 as above), not from the lake's rolling perp_funding_8h. This is IDEATION-13's own conclusion (D-DBT-FUND-QA).
2. **F1-lite is funding-only in both segments.** Using price features in IS but not in HO would test two different models. The price arm is descriptive.
3. **The FREAD run-rate** is the last F8 x 21 (interval 8 h): the desk's `funding_stats` on this series.
4. **Tests.**
   - REP-FCAP-DBT: the decisive p is the larger of the ISO-week cluster bootstrap p (the ideation's test) and FCAP-2's HLN-DM lag 9 p; it contradicts iff the bootstrap ub95 < 0.
   - REP-FREAD-DBT: repl2b.freadbn's week-cluster bootstrap of the median (B 2,000, READAUD's seed); it contradicts iff the bootstrap lb95 of the median ratio > 0.8 (the ideation's bound).
   - Both use REPL's STD rule across segments.
