# TRCROWD premise: D-TRCROWD-P, D-P3REV-DECOMP and D-COTR5S-FEED (2027-01-02)

IDEATION-26 (research/ideation/2027-01-02e_candidates.md, commit 6f68ac1) names programme TRCROWD: MEC-FUT-TSCROWD (does speculator crowding on the trend's side lower futures trend continuation, the 2023-26 reversal framed as crowding) and FWD-COTR5S-F (a 2027 paper read of the H-COTR-5s crowding cap, registrable only if D-COTR5S-FEED finds a slim engine path and a 2027 CFTC path). This premise is committed alone, before any registration. No statistic of MEC-FUT-TSCROWD was computed on the real alignment of COT crowding with next week's move: the null worlds below use shifted COT z, random flags or a shifted target. The crowded-versus-uncrowded split of P3, which D-P3REV-DECOMP lists, is part of the registered statistic, so it moves to the run. Nothing was downloaded and nothing was written to the lake. Every Python call ran under the governor, in a light slot, at --mb 700 or less, with one thread; the peak was 590 MB. Code is in src/ai_trader/research/trcrowd/ (common, premise, run, later; run.py and later.py are frozen at this commit). Outputs are in data/research/trcrowd/ (premise.json, premise_build.json, premise_nulls.json, premise_feed.json, premise_intfix.json, nulls.npz). This is bookkeeping, not a market read, so no v0 cell is stated.

## RB-1 (all pass; 15 of 15 checks)

| check | result |
|---|---|
| V11U's official stream (fastv11.simulate on v11hrp.common.setup) | IS Sharpe 0.566309, sha16 1392e4c88ee00ff1 (exact) |
| V11SIG panel file | data/research/v11sig/panel.npz sha16 bbba91f754cd5876 (exact) |
| FUTHZ's stored b26 on the official 46 (futhz.common frozen) | IS -0.0088161, P1 -0.0093358, P2 +0.0107212, P3 -0.0717251: equal to res_tsm.json to 1e-12 |
| DESC25 D-COTCROWD-WIN (desc25.cotcrowd.legs / summarise on the same usable z) | 362 IS winning legs, 43.1 % crowded, median 68 days to first crowding: equal to the stored 43 % / 68 |
| H-COTR-5s's stored capped sleeve (cotrisk/sleeves.parquet) through the slim path | max abs diff 2.1e-17 over 5,677 sessions; IS Sharpe 0.58439 (capped) vs 0.56631 (V11), HO 0.90437, daily ES5 0.018710: the stored rows |

## Date units and the release lag

Pandas holds these dates in milliseconds (datetime64[ms]), not nanoseconds. cotrisk.v11.usable_z casts releases to ns and compares them through numpy, which converts units correctly. The lag table confirms that no value leaked. The z used at a Friday decision was released a median of 7 days earlier (minimum 2 days, under the twice-weekly regime since 2026-12-14; maximum 105). Its report date is a median of 10 days old (minimum 6, maximum 108; 96.5 % within 10 days). Release minus report is a median of 3 days (range 1 to 10). The z is never from a report released on the decision day or later, and never older than 112 days.

## D-TRCROWD-P: how often the trend is crowded

The panel is FUTHZ's weekly panel on V11's 27 COT markets. x = sign(26-week z-sum) and y = next week's z. A row belongs to the cell of its target week. Crowded means |z156| >= 1.5 with the sign of x.

| cell | weeks | usable market-weeks | crowded | share | stale / missing | crowded long / short | at \|z\| >= 1.0 / 2.0 | share of rows younger than 60 days: crowded vs uncrowded |
|---|---|---|---|---|---|---|---|---|
| POOL 2007-26H1 | 1,017 | 26,298 | 4,181 | 15.9 % | 1.0 % | 1,840 / 2,341 | 8,411 / 1,691 | 34 % vs 42 % |
| E07 2007-09 | 157 | 3,767 | 748 | 19.9 % | 1.3 % | 403 / 345 | 1,417 / 263 | 35 % vs 33 % |
| P1 2010-18 | 469 | 12,028 | 2,177 | 18.1 % | 1.3 % | 941 / 1,236 | 4,268 / 903 | 37 % vs 43 % |
| P2 2019-22 | 209 | 5,643 | 545 | 9.7 % | 0.0 % | 236 / 309 | 1,323 / 218 | 31 % vs 39 % |
| P3 2023-26H1 | 182 | 4,860 | 711 | 14.6 % | 1.1 % | 260 / 451 | 1,403 / 307 | 29 % vs 52 % |
| HO 2026-07 .. 12-22 | 26 | 675 | 75 | 11.1 % | 0.0 % | 40 / 35 | 181 / 29 | 41 % vs 41 % |

By class in POOL: Ags 21.4 %, Metals 18.3 %, OilGas 15.7 %, FX 14.4 %, Bond 12.2 %, Equity 9.0 %. The confound the lesson warns about is present. Crowded rows are older (median trend age 91 vs 84 days) and stronger (median |26-week level| 0.81 vs 0.61). In P3 only 29 % of crowded rows are younger than 60 days, against 52 % of uncrowded rows. The run therefore reports an age x strength stratified D_cond next to the registered D.

**Identification (a premise finding).** With market fixed effects fitted separately in each subset, as the spec states, the crowded slope uses only markets whose crowded rows carry both signs of x. That holds for all 27 markets in POOL, 25 of 26 in P1, 18 of 27 in P3 (525 of 711 crowded rows), 15 of 24 in E07 and 14 of 26 in P2. It holds for **none in HO** and for 1 of 21 in a one-year window (2025). The split form's HO clause is therefore undefined and will read inconclusive by construction. A 2027 read of the split form would be undefined too. The 2027 read (MEC-FUT-TSCROWD-L) uses the interaction form instead: D_int = d in y = a_i + b x + d x crowd, with market fixed effects fitted on all usable rows. D_int is identified from crowded and uncrowded weeks of the same sign. The IS run reports D_int for every cell as an arm.

## D-P3REV-DECOMP: who carries FUTHZ's P3 reversal (the aggregate was seen)

FUTHZ's P3 b26 = -0.0717 over the official 46. The market-FE numerator splits additively over markets. The 27 COT markets carry -0.0501 and the 19 others carry -0.0216. By class: FX -0.0176, Bond -0.0166, OilGas -0.0124, Equity -0.0109, Ags -0.0101, Crypto -0.0030, Metals -0.0012. The largest negative contributors are ZM, BRN, ZB, 6B, DX, ZT, UB and ZF (about -0.003 to -0.005 each). The positives are SB, HSI, 6M, GC and HE. The reversal is broad across rates, FX and energy, not one or two markets. The crowded-versus-uncrowded shares within P3 come in the run.

## PS-1(d): null worlds, calibration and a fix

Three families with the real design and no real alignment were computed, 1,000 worlds each: (i) each market's usable z circularly shifted within its own span by an independent 52 weeks or more (keeps frequency, persistence and distribution); (ii) random flags at each market's real on-rate; (iii) planted worlds, with the target shifted by a common s within the live span and g = 0 (centred). The week-block and market-block bootstraps need the real D and join at the run, where they can only widen the lines.

- Family medians of D in POOL: shift -0.0046, random -0.0001, planted -0.0006. The shifted-z family leans negative, so a raw D < 0 is expected under no alignment. DCHK22's lesson is confirmed: the naive rule 'D_POOL < 0 and D_P3 < 0' falsely supports in 37 % / 27 % / 31 % of the three families.
- Premise lines (widest over the three families): POOL -0.0382 / +0.0408, P3 -0.1183 / +0.1351.
- **Fix 1 (before registration).** With the widest q95 as the upper line, the planted family's leave-family-out false-contradiction rate was **6.9 %**, above 5 %. The upper (contradiction) line is now the widest **q975**. The support line stays at the widest q05. After the fix, leave-family-out false support is 4.5 / 1.3 / 3.3 % and false contradiction 1.9 / 0.5 / 3.4 % (shift / random / planted). In-sample, false support is 4.0 / 1.3 / 3.3 %.
- **Fix 2 (for the 2027 read's interaction form).** On a one-year window (2025 as the proxy), widest-q05 support lines falsely supported in 8.4 % of the planted family, leave-family-out (12.8 % for shift on the 26-week HO). At the widest **q025**, the 2025 proxy falls to 3.6 % (HO 7.4 %; the split-form HO is undefined anyway, and D_int's HO is an arm). The 2027 read uses q025 / q975.

## IP-1 power (with DCHK22's 0.5 haircut)

Planted gaps g on crowded rows, 300 worlds each. The registered rule is D_POOL < lo and D_P3 < 0.

| planted gap | rule power raw / x 0.5 | HO | D_int on a one-year window (2025 proxy), raw / x 0.5 |
|---|---|---|---|
| -0.02 | 0.15 / 0.075 | 0 | 0.06 / 0.03 |
| -0.03 | 0.32 / 0.16 | 0 | 0.08 / 0.04 |
| -0.05 | 0.58 / 0.29 | 0 | 0.12 / 0.06 |

The ideation's 0.30 (about 0.6 raw at a gap of 0.03) is not reproduced: the gap of 0.03 gives 0.32 raw and 0.16 after the haircut. HO power is 0, so a later read is added. The 2027 read's own power is about 0.04, so it is informative only pooled with the parent.

## D-COTR5S-FEED: is FWD-COTR5S-F registrable?

(a) **A slim engine path exists.** H-COTR-5s's cap is futtail.engine's scale hook: the target is multiplied by 0.5 where the session's usable z has |z| >= 1.5 and sign(z) = sign(target). The target's sign is SIGNAL's, and the engine's target is linear in SIGNAL. The same cap is therefore frozen fastv11.simulate with SIGNAL x s, with no engine copy. On the frozen panel it reproduces the stored capped sleeve to 2e-17. One run takes 0.5 s, and the whole feed step, including 40 random-cap engine runs and the forward setup, peaked at 590 MB (the parent needed 1.5 GB). On the trendsr.forward merged cache (v11hrp.later.setup_forward: 46 markets, the official names, 2000-01-03 .. 2027-01-01), the capped stream on sessions up to 2026-12-31 correlates 0.999995 with the frozen one. yfinance revisions touch 0.16 % of sessions (max 0.0012). The merged panel holds one 2027-01-01 row. No number from it was read.

(b) **The 2027 CFTC path.** No passive path exists. The COTX panel ends at report 2026-12-16 (release 2026-12-18; fetch log 2026-12-22). No scheduled script or desk loop calls the cotx producer. scripts/cftc_positioning.py is a manual TFF / disaggregated snapshot to data/cftc, last saved on 2026-11-03, without the legacy splice, and it is not the COTX panel. A user-run refresh path does exist: ai_trader.research.cotx_data `fetch` (network, the user's call) and then `build` rebuild data/research/cotx/panel.parquet, which cotrisk.v11.cot_z_table reads. The producer's release calendar covers 2027 (holidays to 2027-12-31) and handles the twice-weekly regime.

**Decision (small, logged; the user can overrule).** I count a user-run refresh path as a path, following LATERBK's precedent for LBK-COTX-ENERGY-L (same CFTC dependence). FWD-COTR5S-F is registered with its read marked **data-failed unless refreshed (user)**. If the user reads the instruction strictly as 'passive only', the id should move to section 10. The registration text says so.

(c) **Power of the forward read.** Calendar years 2007-2025 on the frozen panel were each treated as a 52-week window. Lines came from 40 random-flag caps (each market's real flags circularly shifted within the year) and the centred paired week bootstrap. The cap's weekly CVaR5 gain fell below the window's lower line in 8 of 19 years: 0.42 raw, 0.21 after the haircut. These are in-sample years in which the cap's tail gain was seen, so this is an upper bound. The ideation's 0.15 is plausible out of sample.

## Family labels (ledger.family_of on origin's trials.yaml)

H-COTR-1's registry label is **COTR**, which maps to FORECAST (1,807 trials at 2027-01-02). The ideation wrote 'COTR-A', which maps to OTHER and is not the parent's label, so MEC-FUT-TSCROWD and its later read use COTR. H-COTR-5s's label COTR-B maps to TREND_OVERLAY (179), which FWD-COTR5S-F uses. The D-ids use DESKAUD and carry no trial count.

## Mistakes caught in the premise

- The first unit check expected datetime64[ns] and failed on the ms dates. It now checks that units are consistent and that the lag table is sane. The values were never wrong.
- The first CFTC-path scan counted scripts/cftc_positioning.py as a passive producer because it calls the CFTC API. It is a manual snapshot, not the COTX panel, and it is now listed separately.
- One ungoverned `python3 -c 1` was attempted early in the session. The permission layer blocked it and nothing ran.
