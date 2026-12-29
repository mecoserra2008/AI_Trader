# UNTESTED-1 triage (2026-12-29)

Registered ids in research/hypotheses.yaml (at git HEAD) with no row in research/hypotheses_results.jsonl, matched exactly on `id`. Descriptive only: no statistic on any target was computed for this table. Script: `src/ai_trader/research/untested1/triage.py`; machine copy `data/research/untested1/triage.json`.

**214 untested ids.** testable: 25, forward: 162, owned: 6, data_blocked: 14, superseded: 6, not_operational: 1

Classes: *testable* = testable now on data on disk; *forward* = a forward read whose date or count lies ahead (ledger date where known); *owned* = a running programme (XSPIT, LIQPIT) or a phase-gated sub-project; *data_blocked* = needs data not on disk (downloads are the user's call); *superseded* = answered by a later id or report; *not_operational* = not testable without inventing a spec.

Testable ids are ranked by the META2 rule, prior = min(registered prior / 3, target x stage cell rate), times a feasibility weight (1 cheap, 0.5 medium, 0.25 heavy, 0.1 neural-network stage).

Findings while triaging:

- **H-ED-1..4 were computed on 2026-12-09 (research/reports/ecmdtw_2026-12-09.md) but never recorded.** They are the cheapest items: reproduce the published numbers from data/research/ecmdtw/summary.json and record them.
- **Forward reads missing from the ledger:** H-NNX-11 (2027-02-01), H-GX-1..6, 9, 11 (2027-02-15 at the earliest), H-FOMC-1..3 (>= 8 pressers), H-LIVE1/2, H-CONF1, H-STOP1, H-LT2 (count-based). Listed here as forward; the ledger itself is not changed by this triage.
- **Forward-from-2026-11-08 ids no runner collects:** H-S3, H-VC6, H-VC7 (testable now on lake bars), H-X2c (needs 90 days, 2027-02-06), H-C1b (26 weeks, 2027-05-09).
- **Ledger forward reads with no feed (status not_started, count-based):** H-OPT4, H-RV4, H-PAN4, H-PAN5, H-SEC4, H-MINE2a, H-MINE2b, H-VBOS5, H-FLD4, H-BR1, H-SENT1, H-XV1, H-XV2, H-ICE1, H-MAC9, H-PART9, H-OFX-9, H-GX-10. Several only need lake data that has accrued since registration; each can be read once when its count is met.

## Testable now, ranked

| rank | id | family | prior | META2 cell | META2 prior | feasibility | score | reason |
|---|---|---|---|---|---|---|---|---|
| 1 | H-ED-4 | ECMDTW | 0.6 | rv_measure | 0.151 | 1.0 | 0.151 | COMPUTED BUT NEVER RECORDED: ecmdtw report (inconclusive, 8/11); reproduce and record |
| 2 | H-ED-1 | ECMDTW | 0.3 | rv_standalone | 0.1 | 1.0 | 0.1 | COMPUTED BUT NEVER RECORDED: research/reports/ecmdtw_2026-12-09.md (inconclusive) and data/research/ecmdtw/summary.json; reproduce and record |
| 3 | H-F4 | flow | 0.6 | cost_measure | 0.087 | 1.0 | 0.087 | flow_1m depth_25 / ofi / mid by TradFi-weekend flag |
| 4 | H-ED-3 | ECMDTW | 0.2 | rv_standalone | 0.067 | 1.0 | 0.0667 | COMPUTED BUT NEVER RECORDED: ecmdtw report (contradicts); reproduce and record |
| 5 | H-ED-2 | ECMDTW | 0.15 | rv_standalone | 0.05 | 1.0 | 0.05 | COMPUTED BUT NEVER RECORDED: ecmdtw report (contradicts, no lag); reproduce and record |
| 6 | H-S3 | shock | 0.45 | direction_standalone | 0.049 | 1.0 | 0.049 | forward-from 2026-11-08 event study; 1h lake bars to 2026-12-29 on disk; count rule (>= 30 events per side); no runner collects it (knowledge_book flags it) |
| 7 | H-VC6 | microstructure | 0.45 | direction_standalone | 0.049 | 1.0 | 0.049 | forward-from 2026-11-08 event study on 1h lake bars (vector_study); >= 30 events; not collected by any runner |
| 8 | H-VC7 | microstructure | 0.45 | direction_standalone | 0.049 | 1.0 | 0.049 | forward-from 2026-11-08 event study on 1h lake bars (vector_study); not collected by any runner |
| 9 | H-F1 | flow | 0.55 | direction_measure | 0.047 | 1.0 | 0.047 | flow_1m (lake, 2026-11-07..12-27, 238 perps) has ofi, mid, depth; post-cutoff only -> internal date split |
| 10 | H-F3 | flow | 0.45 | direction_measure | 0.047 | 1.0 | 0.047 | flow_1m has Bybit spot (20 Tier-A symbols) and linear taker flow, 2026-11-07..12-27 |
| 11 | H-PAN6 | panel | 0.35 | direction_measure | 0.047 | 1.0 | 0.047 | hourly lake bars of the 23 long-history symbols (2020-2026); sector map in config |
| 12 | H-AS1 | adverse_selection | 0.65 | cost_measure | 0.087 | 0.5 | 0.0435 | flow_3s 3 s markouts on Tier-A perps (>= 14 days collected; 22 GB table, read per day, Tier-A only) |
| 13 | H-AN1 | volatility | 0.25 | vol_measure | 0.083 | 0.5 | 0.0417 | scripts/regime_context.py daily state vectors (lake + alt_series); weekly walk-forward from 2022-06; BTC 1h bars for RV |
| 14 | H-F5 | execution | 0.45 | cost_standalone | 0.108 | 0.25 | 0.027 | paper-execution simulation on flow_3s (>= 30 days collected); heavy; EXEC-V1C measured touch fills but not OBI/OFI-timed delays |
| 15 | H-FPT-8 | fpt_dir | 0.3 | direction_measure | 0.047 | 0.5 | 0.0235 | frequency test on FPT hourly labels after v0 cell R9 (no fitting); medium |
| 16 | H-FPT-10 | fpt_lvl | 0.45 | direction_measure | 0.047 | 0.5 | 0.0235 | FPT S4 linear: logistic with GLM-H offset; medium |
| 17 | H-AN2 | regime | 0.1 | direction_measure | 0.033 | 0.5 | 0.0167 | same machinery as H-AN1 (both feature sets) |
| 18 | H-NS7 | microstructure | 0.5 | cost_overlay | 0.038 | 0.25 | 0.0095 | replay on real 3 s paths (sim.replay, H-SIM1 fill model) after 2026-11-11; heavy; MM LOW-YIELD |
| 19 | H-FPT-9 | fpt_lvl | 0.2 | direction_measure | 0.047 | 0.1 | 0.0047 | FPT S4 DeepSets level model; heavy |
| 20 | H-FPT-11 | fpt_arch | 0.15 | direction_measure | 0.047 | 0.1 | 0.0047 | FPT S5 mixture of experts; heavy |
| 21 | H-FPT-12 | fpt_arch | 0.3 | direction_measure | 0.047 | 0.1 | 0.0047 | FPT S6 distillation; heavy |
| 22 | H-FPT-13 | fpt_mi | 0.25 | direction_measure | 0.047 | 0.1 | 0.0047 | FPT S7 sparse autoencoder; heavy |
| 23 | H-FPT-14 | fpt_jepa | 0.1 | direction_measure | 0.033 | 0.1 | 0.0033 | FPT S8 JEPA auxiliary; heavy |
| 24 | H-FPT-7 | fpt_dir | 0.08 | direction_measure | 0.027 | 0.1 | 0.0027 | FPT S3 network stage (CPU torch; purged CV x 3 seeds); heavy; LORD++ stream order in fpt_s3 (gen-2 ids 16..22 were tested first) |
| 25 | H-FPT-15 | fpt_dec | 0.05 | direction_standalone | 0.017 | 0.05 | 0.0008 | FPT S9 paper brackets on the best stage-A model; heavy, needs S3-S8 first |

## All untested ids

| id | family | prior | class | reason |
|---|---|---|---|---|
| H-S3 | shock | 0.45 | testable | forward-from 2026-11-08 event study; 1h lake bars to 2026-12-29 on disk; count rule (>= 30 events per side); no runner collects it (knowledge_book flags it) |
| H-F1 | flow | 0.55 | testable | flow_1m (lake, 2026-11-07..12-27, 238 perps) has ofi, mid, depth; post-cutoff only -> internal date split |
| H-F3 | flow | 0.45 | testable | flow_1m has Bybit spot (20 Tier-A symbols) and linear taker flow, 2026-11-07..12-27 |
| H-F4 | flow | 0.6 | testable | flow_1m depth_25 / ofi / mid by TradFi-weekend flag |
| H-F5 | execution | 0.45 | testable | paper-execution simulation on flow_3s (>= 30 days collected); heavy; EXEC-V1C measured touch fills but not OBI/OFI-timed delays |
| H-VC6 | microstructure | 0.45 | testable | forward-from 2026-11-08 event study on 1h lake bars (vector_study); >= 30 events; not collected by any runner |
| H-VC7 | microstructure | 0.45 | testable | forward-from 2026-11-08 event study on 1h lake bars (vector_study); not collected by any runner |
| H-AS1 | adverse_selection | 0.65 | testable | flow_3s 3 s markouts on Tier-A perps (>= 14 days collected; 22 GB table, read per day, Tier-A only) |
| H-AN1 | volatility | 0.25 | testable | scripts/regime_context.py daily state vectors (lake + alt_series); weekly walk-forward from 2022-06; BTC 1h bars for RV |
| H-AN2 | regime | 0.1 | testable | same machinery as H-AN1 (both feature sets) |
| H-PAN6 | panel | 0.35 | testable | hourly lake bars of the 23 long-history symbols (2020-2026); sector map in config |
| H-NS7 | microstructure | 0.5 | testable | replay on real 3 s paths (sim.replay, H-SIM1 fill model) after 2026-11-11; heavy; MM LOW-YIELD |
| H-FPT-7 | fpt_dir | 0.08 | testable | FPT S3 network stage (CPU torch; purged CV x 3 seeds); heavy; LORD++ stream order in fpt_s3 (gen-2 ids 16..22 were tested first) |
| H-FPT-8 | fpt_dir | 0.3 | testable | frequency test on FPT hourly labels after v0 cell R9 (no fitting); medium |
| H-FPT-9 | fpt_lvl | 0.2 | testable | FPT S4 DeepSets level model; heavy |
| H-FPT-10 | fpt_lvl | 0.45 | testable | FPT S4 linear: logistic with GLM-H offset; medium |
| H-FPT-11 | fpt_arch | 0.15 | testable | FPT S5 mixture of experts; heavy |
| H-FPT-12 | fpt_arch | 0.3 | testable | FPT S6 distillation; heavy |
| H-FPT-13 | fpt_mi | 0.25 | testable | FPT S7 sparse autoencoder; heavy |
| H-FPT-14 | fpt_jepa | 0.1 | testable | FPT S8 JEPA auxiliary; heavy |
| H-FPT-15 | fpt_dec | 0.05 | testable | FPT S9 paper brackets on the best stage-A model; heavy, needs S3-S8 first |
| H-ED-1 | ECMDTW | 0.3 | testable | COMPUTED BUT NEVER RECORDED: research/reports/ecmdtw_2026-12-09.md (inconclusive) and data/research/ecmdtw/summary.json; reproduce and record |
| H-ED-2 | ECMDTW | 0.15 | testable | COMPUTED BUT NEVER RECORDED: ecmdtw report (contradicts, no lag); reproduce and record |
| H-ED-3 | ECMDTW | 0.2 | testable | COMPUTED BUT NEVER RECORDED: ecmdtw report (contradicts); reproduce and record |
| H-ED-4 | ECMDTW | 0.6 | testable | COMPUTED BUT NEVER RECORDED: ecmdtw report (inconclusive, 8/11); reproduce and record |
| H-X2c | regime | 0.6 | forward | needs >= 90 days from test_from 2026-11-08: earliest read 2027-02-06 |
| H-C1b | carry | 0.35 | forward | needs >= 26 weeks from 2026-11-08: earliest read 2027-05-09 (carry vs cash is exhausted in substance, META2 E2) |
| H-OPT4 | options | 0.35 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-RV4 | relative_value | 0.6 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-PAN4 | panel | 0.4 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-PAN5 | panel | 0.35 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-SEC4 | panel | 0.3 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-IC4 | decision_budget | 0.5 | forward | ledger read at count (count); status not_tracked; feed desk_sessions |
| H-LEV6 | leverage | 0.55 | forward | ledger read at count (count); status running; feed loop |
| H-VM6 | vol_model | 0.75 | forward | ledger read at count (count); status running; feed loop |
| H-TP1b | tradfi_session | 0.3 | forward | ledger read at count (count); status running; feed loop |
| H-PD5 | pnl_attribution | 0.4 | forward | ledger read at count (count); status running; feed loop |
| H-NN7 | vol_model | 0.55 | forward | ledger read at count (count); status running; feed loop |
| H-LEV7 | leverage | 0.45 | forward | ledger read at count (count); status running; feed loop |
| H-NN10 | ml_models | 0.6 | forward | ledger read 2027-01-11 (derived); status running; feed loop |
| H-DS4 | state_space_discrete | 0.55 | forward | ledger read at count (count); status running; feed loop |
| H-SP4 | ml_sparsity | 0.65 | forward | ledger read at count (count); status running; feed loop |
| H-MINE2a | hypothesis_mining | 0.35 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-MINE2b | hypothesis_mining | 0.25 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-VBOS5 | vol_bos_trend | 0.45 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-FLD4 | btc_field | 0.4 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-LIVE1 | btc_live | 0.25 | forward | count-based: >= 300 forward forecasts per horizon; data/journal/live_claude holds 275 lines over both horizons; logging stalled |
| H-LIVE2 | btc_live | 0.3 | forward | count-based: >= 100 deviation forecasts from the same log (H-LIVE1); not reached |
| H-AI1 | ai_decision | 0.2 | forward | ledger read at count (count); status running; feed desk_sessions |
| H-AI2 | ai_decision | 0.25 | forward | ledger read at count (count); status running; feed desk_sessions |
| H-STOP1 | ai_decision | 0.35 | forward | count-based Bayesian update after >= 40 closed winning paper trades (desk sessions); not a historical test |
| H-BR1 | brain | 0.3 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-LT1 | live_desk | 0.2 | forward | ledger read at count (count); status running; feed desk_sessions |
| H-LT2 | live_desk | 0.5 | forward | count-based: >= 50 live entries; live entries are capped (delegate 3 / 72 h), far below 50 |
| H-SENT1 | live_desk | 0.2 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-CONF1 | confluence | 0.25 | forward | count-based: >= 300 logged confluence cycles; 1 logged (data/journal/confluence); feed not running |
| H-XV1 | cross_venue_flow | 0.35 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-XV2 | cross_venue_flow | 0.3 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-ICE1 | tape_footprints | 0.3 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-MAC9 | macro_models | 0.2 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-PART9 | participants | 0.4 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-WS01-9 | audit_refine | 0.4 | forward | ledger read at count (count); status not_tracked; feed desk_sessions |
| H-WS01-11 | audit_refine | 0.35 | forward | ledger read at count (count); status not_tracked; feed desk_sessions |
| H-WS16-15 | ws16_trend | 0.45 | forward | ledger read at count (count); status running; feed desk_sessions |
| H-WS16-16 | ws16_trend | 0.55 | forward | ledger read at count (count); status running; feed desk_sessions |
| H-WS16-17 | ws16_trend | 0.7 | forward | ledger read at count (count); status running; feed desk_sessions |
| H-WMN-15 | wmn_gate | 0.5 | forward | ledger read 2026-12-21 (derived); status blocked; feed none |
| H-SIGMA-1 | vol_model | 0.85 | forward | ledger read at count (count); status running; feed loop |
| H-SIGMA-2 | vol_model | 0.5 | forward | ledger read at count (count); status running; feed loop |
| H-SIGMA-3 | vol_model | 0.7 | forward | ledger read at count (count); status running; feed loop |
| H-XT-5 | xt_weekend | 0.55 | forward | ledger read 2026-12-12 (stated); status blocked; feed loop |
| H-XT-6 | xt_weekend | 0.6 | forward | ledger read 2026-12-12 (stated); status blocked; feed loop |
| H-OFX-9 | ofx_forward | 0.35 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-TR-26 | tr_fwd | 0.3 | forward | ledger read 2027-03-31 (stated); status running_passive; feed passive |
| H-TR-27 | tr_fwd | 0.35 | forward | ledger read 2027-03-31 (stated); status running_passive; feed passive |
| H-NNX-10 | nnx_of | 0.3 | forward | ledger read 2027-02-01 (stated); status running_passive; feed passive |
| H-NNX-11 | nnx_of | 0.08 | forward | registration: evaluate 2027-02-01 (forward from 2026-12-05); missing from the ledger |
| H-GX-1 | gx_vrp | 0.3 | forward | gx recorder forward data; read once at n >= 40 option days or 2027-02-15, whichever is later (gx_design_2026-12-05); missing from the ledger |
| H-GX-2 | gx_vrp | 0.25 | forward | as H-GX-1 (read 2027-02-15 at the earliest) |
| H-GX-3 | gx_vrp | 0.25 | forward | as H-GX-1 |
| H-GX-4 | gx_vrp | 0.35 | forward | as H-GX-1 |
| H-GX-5 | gx_fill | 0.5 | forward | as H-GX-1 |
| H-GX-6 | gx_fill | 0.3 | forward | as H-GX-1 |
| H-GX-9 | gx_mm | 0.3 | forward | as H-GX-1 (atx mm-replay on public archives from 2026-12-06; read with the block) |
| H-GX-10 | gx_hedge | 0.3 | forward | ledger read at count (count); status not_started; feed none; count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met |
| H-GX-11 | gx_vrp | 0.45 | forward | n >= 12 Saturdays or 2027-02-15, whichever is later |
| H-IX-23 | ix_fwd | 0.7 | forward | ledger read 2027-02-28 (stated); status running_passive; feed passive |
| H-IX-24 | ix_fwd | 0.15 | forward | ledger read 2027-02-28 (at_other_read); status running_passive; feed passive |
| H-SRZ-F1 | SRZ_fwd | 0.35 | forward | ledger read at count (count); status running; feed loop |
| H-SENTLLM-1 | SENTLLM | 0.3 | forward | ledger read at count (count); status blocked; feed none |
| H-SENTLLM-2 | SENTLLM | 0.2 | forward | ledger read at count (count); status blocked; feed none |
| H-SENTLLM-3 | SENTLLM | 0.1 | forward | ledger read at count (count); status blocked; feed none |
| H-TSX-7 | TSX | 0.12 | forward | ledger read at count (count); status running; feed loop |
| H-TSX-8 | TSX | 0.4 | forward | ledger read at count (count); status running; feed loop |
| H-TSX2-1 | TSX2 | 0.08 | forward | ledger read at count (count); status running; feed loop |
| H-TSX2-2 | TSX2 | 0.08 | forward | ledger read at count (count); status running; feed loop |
| H-TSX2-3 | TSX2 | 0.05 | forward | ledger read at count (count); status running; feed loop |
| H-TSX2-4 | TSX2 | 0.25 | forward | ledger read at count (count); status running; feed loop |
| H-TSX2-5 | TSX2 | 0.3 | forward | ledger read at count (count); status running; feed loop |
| H-PAIRS-6 | PAIRS | 0.2 | forward | ledger read at count (count); status running; feed loop |
| H-PAIRS-7 | PAIRS | 0.15 | forward | ledger read at count (count); status running; feed loop |
| H-PAIRS-8 | PAIRS | 0.7 | forward | ledger read at count (count); status running; feed loop |
| H-PAIRS-9 | PAIRS | 0.3 | forward | ledger read at count (count); status running; feed loop |
| H-S2-6 | SPREADS2 | 0.15 | forward | ledger read at count (count); status running; feed loop |
| H-SG-5 | SPRGB | 0.15 | forward | ledger read at count (count); status running; feed loop |
| H-FOMC-1 | fomc_live | 0.25 | forward | evaluated once >= 8 pressers are logged; first look after 2027-03 (registration); missing from the ledger |
| H-FOMC-2 | fomc_live | 0.2 | forward | as H-FOMC-1 |
| H-FOMC-3 | fomc_live | 0.2 | forward | as H-FOMC-1 |
| H-ED-5 | ECMDTW | 0.15 | forward | ledger read at count (count); status running; feed loop |
| H-CH3D-1 | challenge3d | 0.35 | forward | ledger read at count (count); status running; feed loop |
| H-WKMM-18 | WKMM | 0.15 | forward | ledger read 2027-02-01 (derived); status running; feed weekend_mm_runner |
| H-WKMMX-19 | WKMMX_F | 0.12 | forward | ledger read 2027-02-01 (derived); status running; feed weekend_mm_runner |
| H-WKMMX-20 | WKMMX_F | 0.12 | forward | ledger read 2027-02-01 (derived); status running; feed weekend_mm_runner |
| H-VOLTF-F1 | VOLTF-F | 0.5 | forward | ledger read 2027-03-15 (derived); status running_passive; feed passive |
| H-VOLTF-F2 | VOLTF-F | 0.6 | forward | ledger read 2027-02-13 (derived); status running_passive; feed passive |
| H-XSEW-F1 | XSEW | 0.2 | forward | ledger read 2027-03-15 (stated); status running_passive; feed passive |
| H-XSEW-F2 | XSEW | 0.15 | forward | ledger read 2027-03-15 (derived); status running_passive; feed passive |
| H-WKMMT-F | WKMMT_F | 0.12 | forward | ledger read 2027-02-08 (derived); status running; feed weekend_mm_runner |
| H-MMATTR-F1 | MMATTR_F | 0.15 | forward | ledger read 2027-02-08 (derived); status running; feed weekend_mm_runner |
| H-RGM-F1 | RGM_F | 0.25 | forward | ledger read 2027-06-18 (derived); status running_passive; feed passive |
| H-RGM-F2 | RGM_F | 0.3 | forward | ledger read 2027-03-19 (derived); status running_passive; feed passive |
| H-RGM-F3 | RGM_F | 0.15 | forward | ledger read 2027-12-17 (derived); status running_passive; feed passive |
| H-PAPERX-F1 | PAPERX_F | 0.25 | forward | ledger read 2027-12-31 (stated); status running_passive; feed passive |
| H-PAPERX-F2 | PAPERX_F | 0.15 | forward | ledger read 2027-06-22 (derived); status running_passive; feed passive |
| H-PAPERX-F3 | PAPERX_F | 0.1 | forward | ledger read 2027-12-03 (derived); status running_passive; feed passive |
| H-ALTWK-F1 | ALTWK_F | 0.1 | forward | ledger read 2027-03-08 (derived); status running; feed loop |
| H-ALTWK-F2 | ALTWK_F | 0.08 | forward | ledger read 2027-03-08 (derived); status running; feed loop |
| H-ALTWK-F3 | ALTWK_F | 0.2 | forward | ledger read 2027-03-08 (derived); status running; feed loop |
| H-ALTWK-F4 | ALTWK_F | 0.4 | forward | ledger read 2027-03-08 (derived); status running; feed loop |
| H-ALTWK-F5 | ALTWK_F | 0.15 | forward | ledger read 2027-04-05 (derived); status running; feed loop |
| H-DCX-F1 | DCX_F | 0.12 | forward | ledger read at count (count); status running; feed loop |
| H-FUNDX-F1 | FUNDX_F | 0.3 | forward | ledger read 2027-08-31 (stated); status not_started; feed loop |
| H-FUNDX-F2 | FUNDX_F | 0.12 | forward | ledger read 2027-08-31 (stated); status not_started; feed loop |
| H-FUNDX-F3 | FUNDX_F | 0.2 | forward | ledger read 2027-08-31 (stated); status not_started; feed loop |
| H-FUNDX-F4 | FUNDX_F | 0.35 | forward | ledger read 2027-09-30 (stated); status not_started; feed loop |
| H-FUNDX-F5 | FUNDX_F | 0.12 | forward | ledger read 2027-11-30 (stated); status not_started; feed loop |
| H-RELX-R3F | RELX-R3a | 0.2 | forward | ledger read at count (conditional); status conditional_void; feed none |
| H-RVX-F | RVX | 0.5 | forward | ledger read 2027-02-18 (derived); status running; feed loop |
| H-OPTX-F | OPTX-F | 0.3 | forward | ledger read 2027-06-18 (derived); status running; feed loop |
| H-XTA-F | XTA-F | 0.25 | forward | ledger read at count (count); status running_passive; feed passive |
| H-COTX-F | COTX-F | 0.25 | forward | ledger read at count (conditional); status conditional_resolved; feed passive |
| H-COTX-F2a | COTX-F2 | 0.1 | forward | ledger read 2027-12-21 (derived); status running_passive; feed passive |
| H-COTX-F2b | COTX-F2 | 0.1 | forward | ledger read 2027-12-21 (derived); status running_passive; feed passive |
| H-COTX-F2c | COTX-F2 | 0.1 | forward | ledger read 2027-12-21 (derived); status running_passive; feed passive |
| H-COTX-F2d | COTX-F2 | 0.1 | forward | ledger read 2027-12-21 (derived); status running_passive; feed passive |
| H-MODX-F | MODX-F | 0.3 | forward | ledger read at count (conditional); status conditional_resolved; feed passive |
| H-MODX-57 | MODX-57 | 0.3 | forward | ledger read 2027-05-29 (conditional); status conditional_resolved; feed passive |
| H-MODX-58 | MODX-58 | 0.1 | forward | ledger read 2027-05-29 (stated); status running_passive; feed passive |
| H-MODX-59 | MODX-59 | 0.2 | forward | ledger read 2027-05-29 (at_other_read); status running_passive; feed passive |
| H-MODX-61 | MODX-F2 | 0.3 | forward | ledger read 2027-06-14 (derived); status running_passive; feed passive |
| H-MODX-63 | MODX-F2 | 0.35 | forward | ledger read 2027-06-14 (derived); status running_passive; feed passive |
| H-MODX-64 | MODX-F2 | 0.1 | forward | ledger read at count (count); status running_passive; feed passive |
| H-BOOKX-F1 | BOOKX-F1 | 0.3 | forward | ledger read 2027-06-22 (stated); status running; feed loop |
| H-ACFR-F1 | ACFR-F1 | 0.4 | forward | ledger read 2027-06-01 (stated); status running_passive; feed passive |
| H-ACFR-F2 | ACFR-F2 | 0.25 | forward | ledger read 2027-06-01 (stated); status running_passive; feed passive |
| H-ACFR-F3 | ACFR-F3 | 0.15 | forward | ledger read 2028-01-05 (stated); status running_passive; feed passive |
| H-ACFR-F4 | ACFR-F4 | 0.3 | forward | ledger read 2027-02-21 (stated); status running; feed loop |
| H-BOOKX-F2 | BOOKX-F2 | 0.3 | forward | ledger read 2027-06-22 (stated); status running; feed loop |
| H-BOOKV1-F | BOOKV1-F | 0.25 | forward | ledger read 2027-06-23 (stated); status running; feed loop |
| H-BOOKV1-Fb | BOOKV1-Fb | 0.25 | forward | ledger read 2027-06-23 (stated); status running; feed loop |
| H-OPTW1-F8 | OPTW1-F | 0.2 | forward | ledger read 2027-06-18 (derived); status running; feed loop |
| H-OPTW1-F7 | OPTW1-F | 0.5 | forward | ledger read 2027-06-18 (at_other_read); status running; feed loop |
| H-IN1F-01 | INTAKE1F | 0.3 | forward | ledger read 2027-06-24 (stated); status running; feed loop |
| H-IN1F-02 | INTAKE1F | 0.35 | forward | ledger read 2027-06-24 (stated); status running; feed loop |
| H-IN1F-03 | INTAKE1F | 0.2 | forward | ledger read 2027-06-24 (stated); status running; feed loop |
| H-GEOM-6F | GEOM-A2F | 0.15 | forward | ledger read 2027-05-29 (stated); status running; feed loop |
| H-GEOM-7 | GEOM-CE7 | 0.1 | forward | ledger read 2027-06-24 (stated); status running; feed loop |
| H-CB-F1 | COMPB_F | 0.25 | forward | ledger read 2027-06-24 (stated); status running; feed loop |
| H-COMPA-F1 | COMPA_F | 0.35 | forward | ledger read 2027-07-01 (stated); status running; feed loop |
| H-DESK-FG1 | DESK-FG | 0.4 | forward | ledger read 2027-03-31 (stated); status running; feed desk_sessions |
| H-GATEX-9 | GATEX | 0.25 | forward | ledger read 2027-03-31 (stated); status running; feed desk_sessions |
| H-GATEX-10 | GATEX-F | 0.35 | forward | ledger read 2027-06-30 (stated); status running; feed desk_sessions |
| H-GATEX-11 | GATEX-F | 0.4 | forward | ledger read 2027-06-30 (at_other_read); status running; feed desk_sessions |
| H-BOOKV1-Fc | BOOKV1-Fc | 0.25 | forward | ledger read 2027-06-26 (stated); status running; feed loop |
| H-CARRYX-11F | CARRYX | 0.25 | forward | ledger read 2027-06-25 (derived); status running; feed loop |
| H-SVIX-F1 | SVIX | 0.1 | forward | ledger read 2027-06-30 (stated); status running; feed loop |
| D-SVIX-F2 | SVIX | 0.5 | forward | ledger read 2027-06-30 (at_other_read); status running; feed loop |
| H-V1CH-F1 | V1CH-F | 0.6 | forward | ledger read 2027-06-26 (stated); status running; feed loop |
| H-BOOKV1-FcP | BOOKV1-FcP | 0.25 | forward | ledger read 2027-06-26 (stated); status running; feed loop |
| H-V1C-FcP-vs-Fc | V1CPRIME | 0.5 | forward | ledger read 2027-06-26 (stated); status running; feed loop |
| H-P2RR-1 | P2REREAD | 0.05 | forward | ledger read 2027-12-31 (stated); status running_passive; feed passive |
| H-P2RR-2 | P2REREAD | 0.6 | forward | ledger read 2027-12-31 (stated); status running_passive; feed passive |
| D-P2RR-R | P2REREAD | 0.5 | forward | ledger read 2027-12-31 (stated); status running_passive; feed passive |
| H-FOMCW-1 | macro_event | 0.04 | forward | ledger read 2027-12-31 (stated); status running; feed loop |
| D-FOMCW-R | macro_event | 0.5 | forward | ledger read 2027-12-31 (stated); status running; feed loop |
| H-COTR-1L | COTR | 0.1 | forward | ledger read 2028-02-15 (stated); status running_passive; feed passive |
| H-XMAC-1L | XMAC | 0.1 | forward | ledger read 2028-03-06 (stated); status running_passive; feed passive |
| H-F2 | flow | 0.4 | owned | LIQPIT (if cheap) |
| H-AS2 | adverse_selection | 0.55 | owned | LIQPIT (if cheap) |
| H-MS5b | microstructure_dist | 0.45 | owned | LIQPIT (folded in, PIPELINE 2026-12-29) |
| H-VO1 | vecopen | 0.25 | owned | vecopen sub-project: its G2 gate after phase 4 (vecopen/CLAUDE.md; holdout locked until phase 9); not running |
| H-VO2 | vecopen | 0.25 | owned | vecopen sub-project: its G2 gate (as H-VO1); not running |
| H-GEOM-4 | GEOM-A4 | 0.15 | owned | conditional on the vecopen G2 records H-VO1/H-VO2 (registered text: runs only after they exist) |
| H-MM1 | microstructure | 0.15 | data_blocked | needs >= 4 TradFi weekends / >= 200 mainnet fills at the frozen 2026-11-08 02:30 config; only the 11-08 weekend ran it, later runs used other configs; VIP0 MM is LOW-YIELD (META2 E4) |
| H-PM1 | geopolitics | 0.25 | data_blocked | needs >= 60 daily Polymarket snapshots; data/polymarket holds 2 (2026-11-08); a CLOB price-history download would be ~10-50 MB |
| H-PM2 | geopolitics | 0.6 | data_blocked | needs resolved Polymarket price-level markets' CLOB price histories (download, ~10-50 MB) plus OVX history |
| H-MM3 | microstructure | 0.4 | data_blocked | needs >= 10 paired live MM runs on matched symbol halves; never run; MM LOW-YIELD (META2 E4) |
| H-XT-9 | xt_depth | 0.08 | data_blocked | needs >= 5 pair-sessions of joint Bybit depth + sampled CFD quotes; the XT recorder sample is a data failure (FEEDFIX 2026-12-27) |
| H-XT-10 | xt_depth | 0.05 | data_blocked | depends on the H-XT-9 episodes (as H-XT-9) |
| H-XT-11 | xt_volume | 0.4 | data_blocked | needs >= 100 events over >= 3 sessions of synchronous CFD quotes + Bybit flow; XT recorder sample is a data failure |
| H-XT-12 | xt_volume | 0.3 | data_blocked | as H-XT-11 (Bybit top-5 book + CFD quotes) |
| H-XT-13 | xt_volume | 0.55 | data_blocked | as H-XT-11 |
| H-XT-14 | xt_depth | 0.6 | data_blocked | needs >= 50 crossing episodes over >= 3 pair-sessions (XT recorder) |
| H-XT-15 | xt_carry | 0.35 | data_blocked | needs CFD swap rates (cTrader symbol terms); the registration itself says 'not testable (no swap data)' after 2026-12-13 |
| H-XT-16 | xt_fix | 0.05 | data_blocked | needs FIX true ticks with CFD depth (cTrader FIX QUOTE session recordings); none on disk |
| H-XT-17 | xt_fix | 0.5 | data_blocked | needs FIX true ticks at 100 ms (cTrader FIX QUOTE session recordings); none on disk |
| H-FOMCW-H1 | macro_event | 0.05 | data_blocked | needs the 2005-2016 FOMC schedule (~KB download; user approval pending, FOMCW-FWD) |
| H-ARB1 | xvenue_arb | 0.2 | superseded | re-specified and tested as H-XT-3 / H-XT-8 (executable and basis-adjusted crossings vs round trip; recorded, research/reports/xt_2026-11-28.md) |
| H-ARB2 | xvenue_arb | 0.15 | superseded | re-specified as H-XT-10 (latency-delayed convergence trade), itself data-blocked; the crossing premise failed in H-XT-3/8 |
| H-MODX-S2 | MODX-S2 | 0.12 | superseded | umbrella for stage 2; the stage-2 pending block registered and recorded the cells as H-MODX-21..31 |
| H-MODX-S3 | MODX-S3 | 0.08 | superseded | umbrella for stage 3; recorded as H-MODX-71..74 and 81..87 |
| H-MODX-S4 | MODX-S4 | 0.15 | superseded | umbrella for stage 4; recorded as H-MODX-41..56 (forward reads H-MODX-57..59) |
| H-OPTW2-E1 | OPTW2-E | 0.2 | superseded | conditional on qualifying OPTW2 greek books; none qualified (OPTW2 report 2026-12-25), so the condition is void |
| D-LEDGER-R | LEDGER | 0.5 | not_operational | a process rule (test: n/a), not a hypothesis |
