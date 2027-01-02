# CHREST premise, part 2: D-LZONE-P (2027-01-02)

IDEATION-24 (research/ideation/2027-01-02c_candidates.md, commit 53d0c0d), programme 4 CHREST, part 2: is an open spec A trade worse
over the next 72 h when the challenge card's zone point (L_zone: an SRZ zone with confluence >= 2 within 2.0 sigma_1h on the favourable
side, i.e. ahead of the trade) is on (MEC-LZONE-R72)? Part 1 (D-FLOWPTS-P, MEC-FLOWPTS-R72-F) was done by the FLOWPTS agent. This
premise was committed alone, before the registration and before any CHREST R72 statistic. It computes no R72 contrast of the real zone
flag. Charter v4.

Code: src/ai_trader/research/chrest/ (common, zonebuild, premise, run, later; run and later frozen here), tests/test_chrest.py (8
offline tests). Output: data/research/chrest/ (premise.json, premise_a/b/c.json, premise_nulls.json, zones/<SYM>.npz; 7 MB).
**13 / 13 checks.**

## 1. Can the zone point be rebuilt from bars on history? Yes, exactly.

- **Every SRZ zone kind is bars-only.** The card's zones come from research.srz.card.zone_card: fractal swings (1h / 4h / 1d), prior
  day / week / month extremes, period opens, vecopen leg origins, 24 h / 7 d volume profiles of 1h bars and round numbers, clustered
  by the frozen srz.zones.cluster in units of the desk's 1h sigma. No kind needs flow, OI or liquidations, so no bars-only substitute
  zone set had to be frozen.
- **The card's rule.** desk.challenge.build_card reads the zone card's two nearest zones on the favourable side ('below' for a short,
  'above' for a long) and scores L_zone = 1 iff one of them has d_sigma <= 2.0 and confluence >= 2. On all 1,456 stored challenge rows
  the rule applied to the zone list stored in the same run's card file (data/desk/challenge/<run>.json, levels.srz) reproduces the
  stored point **1,456 / 1,456** (652 on, 804 off; every row has its card file).
- **The replica** (chrest.common.zone_walk): one walk of the frozen srz.zones.iterate over a symbol's whole 1h history, emitting at
  every 4h close, with sig_1 = robust_bc sigma_risk_next from research.frame.market_frame on the same bars (the spec in force before
  2026-12-11). On the lake's Bybit 1h bars (srz.build.lake_1h) it reproduces the stored L_zone on **1,456 / 1,456 rows** (cross-tab
  652 / 0 / 0 / 804), the nearest favourable zone's distance (within 0.05 sigma) and confluence on 1,456 / 1,456, and the stored
  sigma_1h_pct within 0.07 % (q05 / q95 of the relative difference -0.07 % / +0.08 %). The stored cards therefore used robust_bc, not
  the log-HAR shadow. With the stored sigma instead of the replica's, agreement is also 1,456 / 1,456.
- **The frozen zone card itself on Binance bars.** srz.card.zone_card(sym, as_of, lake=BarStand(bn1h)) at 100 seeded random 4h
  closes 2023-01 .. 2026-11 vs the full-history replica: **200 / 200 side flags agree**, the nearest zone's distance agrees on every
  side, sigma within 0.08 %. The 210-day window of the zone card and the replica's full history give the same zones.
- **EDGE20 / OIEXH.** Through chmom.panel.build (frozen): EDGE20's closed trades 560 / 469 / 790 / 131 exact, OIEXH's open-state
  counts 40,282 / 33,692 / 49,130 / 13,050 exact, R72 equal to oiexh.common.r72 on every state.

## 2. The history panel (counts only)

Z per state = the symbol's zone series at the state's 4h close (z_up for longs, z_dn for shorts). Every state is scored.

| era | states | Z on / off | on share longs / shorts | Z-on confluence 2 / 3 / >= 4 | Z-on states also F_M on / F_v1 on |
|---|---|---|---|---|---|
| E1 2021-22 (arm) | 40,282 | 16,943 / 23,339 | 0.45 / 0.41 | 13,394 / 2,924 / 625 | 0.10 / 0.28 |
| E2 2023-24H1 | 33,692 | 14,342 / 19,350 | 0.44 / 0.40 | 11,290 / 2,561 / 491 | 0.10 / 0.33 |
| E3 2024H2-26H1 | 49,130 | 20,056 / 29,074 | 0.42 / 0.40 | 15,859 / 3,483 / 714 | 0.12 / 0.34 |
| HO 2026-07 .. 12-27 | 13,050 (12,947 finite R72) | 5,500 / 7,447 | 0.41 / 0.43 | 4,348 / 988 / 164 | 0.10 / 0.29 |

Z is on in 41-43 % of states, the same share as on the desk's stored rows (652 / 1,456 = 45 %). It fires at least once on **100 % of
eventual winners** in every era (76-82 % of losers): like the crowd points, it marks nearly every trade at some point. It overlaps
little with the momentum flag (10-12 % of Z-on states are F_M-on).

## 3. The measurement trap, simulated first

R72 is floored at the stop in initial-risk units, so the ideation asked for lines centred on random-walk worlds that keep each state's
real stop distance, side and unit (chmom.common.rw_world, 120 worlds, real Z). CHMOM found near-stop flags stopped within 72 h at
0.27-0.30 vs 0.10 with no information. **The zone flag has no such geometry:** in the RW worlds P(stop within 72 h) is 0.122 / 0.121
(E1), 0.118 / 0.117 (E2), 0.128 / 0.130 (E3), 0.090 / 0.090 (HO) on vs off, and the mechanical centre of D_Z is +0.001 / +0.001 /
+0.003 / +0.001 R72 (t +0.09 / +0.07 / +0.21 / +0.02). A zone ahead sits on the profit side, not near the stop, so a nonzero D_Z cannot
come from stop geometry.

## 4. Null families and lines (PS-1(d))

For D_Z = mean R72(Z on) - mean R72(Z off), t = D / CR1 se over 30-day state-time blocks (OIEXH's contrast):
(A) placebo zones: each symbol's zone series (the real zone geometry) shifted in time by the same whole number of days (>= 90; 40
shifts, class sums centred and resampled as whole blocks, 250 per shift, both signs); (B) TSTOPX's circular re-pairing of R72 against
the real Z, B 30 / 90 days (124-352 admissible shifts per era), both signs; (C) 200 raw placebo-shift worlds, signed and one-sided;
(D) the RW stop-geometry worlds, one-sided. Lines = chmom.common.lines (the widest q05 / q95, and the RW centre plus the widest spread).

**Fix found by the premise, before registration.** The interpolated percentile let the discrete re-pairing B 90 family fall 5.1 %
beyond E3's lower line (and E2's fixed-horizon / HO lines by a similar hair). The lines were widened to the order statistics that keep
every family at <= 5 % (premise.discrete_safe; the raw lines are kept beside in premise_a.json). Final lines:

| era | D_Z lo / hi | fixed-horizon arm lo / hi | BTC-hedged arm lo / hi | false pass / contra, worst family |
|---|---|---|---|---|
| E1 (arm) | -2.039 / +1.929 | -2.004 / +1.861 | -2.010 / +2.010 | 0.050 / 0.043 |
| E2 | -1.974 / +1.915 | -2.028 / +2.167 | -1.996 / +1.886 | 0.050 / 0.050 |
| E3 | -1.930 / +2.136 | -2.066 / +2.087 | -1.961 / +1.869 | 0.050 / 0.033 |
| HO | -2.341 / +2.512 | -2.304 / +2.486 | -1.957 / +2.066 | 0.050 / 0.050 |

The E3 lower line moved from -1.923 to -1.930 and HO's from -2.337 to -2.341; E1 / E2 unchanged. A bare normal t (+-1.645) on the raw
placebo worlds falsely passes 6-11.5 % and contradicts 4.5-6.5 %; it is not used. The hedged arm's families are (B) and (C) only (the
RW worlds do not carry BTC's move); hedged R72 exists on non-BTC states (37,515 / 31,427 / 46,481 / 12,251).

## 5. Power and IP-1

Power = the smallest pass rate over the families when -x R72 is added to Z-on states:

| era | at -0.10 | at -0.20 | at -0.30 |
|---|---|---|---|
| E1 (arm) | 0.99 | 1.00 | 1.00 |
| E2 | 0.95 | 1.00 | 1.00 |
| E3 | 1.00 | 1.00 | 1.00 |
| HO | 0.73 | 0.99 | 1.00 |

Joint IS power 0.94 / 1.00 / 1.00, halved by DCHK22's haircut to 0.47 / 0.50 / 0.50. The split is balanced (41-43 % on), which is why
power is far above the ideation's 0.25 and CHMOM's (9-14 % on). **IP-1:** the raw HO power at -0.20 R72 is 0.99, but the holdout rests on
concurrent states, so DCHK22's haircut applies (0.495 < 0.5). The later read MEC-LZONE-R72-L is therefore registered, on the card's own
venue (the lake's Bybit bars), in the 2027-01-04 .. 07-01 state window of MEC-CHMOM-R72-L / MEC-OIEXH-R72-L / MEC-DRVEXT-R72-L /
MEC-FLOWPTS-R72-F, read on or after 2027-09-14 with the HO lines above (chrest.later, frozen here). This choice is disclosed: without the
haircut, IP-1 would not fire.

## 6. Context, choices and caveats

- DESKNUM2 found the zone card's printed hold probability calibrated and close to the geometric null, so the card's zones are
  honest places but carry little hold information beyond geometry. This measurement asks a different question: do zones ahead mark
  worse next-72 h outcomes for a trend trade?
- The zone series were built once (zonebuild) before any R72 and are pinned by sha256 in premise.json; the run reads them behind the
  RB-1 gate. They hold no outcome.
- Venue: history is Binance (bn1h: volume = quote volume / close, survivor-selected universe, TRX / ATOM / ETC absent); the card runs
  on Bybit. The replica is exact on both venues' bars, but the zones themselves differ by venue, and the 2027 read is on Bybit.
- Companions pre-stated for the run (no verdict weight): the fixed-horizon arm and BTC-hedged R72 against their own lines, P(stop) on
  / off beside the RW rates, side-stratified D, confluence 2 vs >= 3, the zone card's hold probability above vs at or below its
  geometric null, the own-exit arm, and touch / break of the zone within 72 h on Z-on states (VAR 8; descriptive).
- Cost: zone series 20 symbols in two governed jobs of about 17 min (about 100 s per symbol, peak RSS 0.3 GB); panel, placebo flags,
  RW worlds and lines about 3 min.
- Nothing downloaded; no lake or research/desk write; no config, crate, desk code, SRZ code, scripts/ops, frozen code, engine, gate,
  loop or process touched.
