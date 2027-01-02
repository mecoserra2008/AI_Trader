# DRVEXT premise (D-DRVEXT-P): the card's driver level-test point reproduces exactly on 1,381 stored cards and on history, fires on every eventual winner, and the 72 h measurement gets calibrated t lines after one fix to OIEXH's line construction

**Status.** Premise of IDEATION-23 2027-01-02b (47a6c07) programme 6 DRVEXT, charter v4. Committed alone, before registration and before any DRVEXT statistic.
- **Code.** `src/ai_trader/research/drvext/` (`common`, `premise`, `run`, `later`). `run.py` and `later.py` are frozen at this commit. Tests: `tests/test_drvext.py` (8, offline, pass).
- **Outputs.** `data/research/drvext/premise*.json` (git-ignored, about 1.1 MB).
- **How it ran.** Every job ran under the governor (light slot, `--mb 800`, 1 thread). Nothing was downloaded. No lake write (the lake's Bybit 1h bars were read for RB-1). No config, crate, desk code, scripts/ops, engine, gate, loop or process was touched. The desk's `challenge` module and EDGE20's and OIEXH's code were imported, never edited.
- **Not computed here.** No difference of R72 between real point-on and point-off states. R72 was computed in memory only to build the null worlds: with placebo labels (BTC's gap series shifted in time), or with R72 re-paired to the labels by a circular shift. No real-label contrast was formed, printed or stored.

## 1. The card's driver point, as coded

`src/ai_trader/desk/challenge.py` (challenge3d.v1) gives every crypto coin other than BTC the primary driver BTCUSDT. `driver_block` takes BTC's 1h bars closed at the card's as_of (the lake's Bybit bars, 200 days; REST klines when the lake is stale). It computes:

- c, the last close, and sigma_24h = sqrt(24) x the sd (ddof 1) of the last 168 hourly log returns;
- hi72 / lo72, the highest high and the lowest low of the bars that opened in the last 72 h;
- beta, the slope of the coin's 1h log returns on BTC's over the last 721 bars joined on close time (zero BTC returns dropped);
- fav = side x sign(beta), with an unknown beta counted as positive;
- the gap to the 72 h extreme in the trade's favour: ln(hi72 / c) / sigma_24h when fav is up, ln(c / lo72) / sigma_24h when fav is down.

`at_extreme_in_our_favour` is gap <= 0.5 (DRIVER_SIG24). `build_card` scores L_driver = 1 point when that holds or when BTC's spec A is 'fading' for the trade, and prints 'BTC within 0.5 sigma_24h of its 72h low ... (a level test)'. **The registered point is the level test alone.** The full L_driver flag (level test or BTC fading) is a VAR arm. L_driver is not a CORE point. On its own it cannot move the verdict: 'at risk' needs two points.

**History replica (PS-1 proxy rule (b), as OIEXH).** On history the card's Bybit bars are replaced by the stream's own Binance 1h bars, for both BTC and the coin (`bn_stream`'s screened path). The state at a 4h close t is read as of t, from the bars closed by t. A card run at t + 15 min would see the same closed bars. `common.btc_series`, `beta_at`, `fav_dir` and `point` implement the steps above exactly: the 200-day window, the 48-bar minimum, the 169-close sigma tail, the 72 h window on event time, the 721-row join, the beta guards (> 100 coin bars, > 100 joined rows, > 50 returns, var > 0), and the unrounded comparison with 0.5. No beta was missing and none was negative on any state, so fav = side everywhere.

**R72** is H-CH3D-1's unit, as in OIEXH: side x (ln P_x - ln P_t) / |ln(stop / entry)|. P_x is the stop if a 1h bar within 72 h touches it (the bar's open if the price gapped through), else the close 72 h later. The rule exit is ignored. `common.r72x` returns OIEXH's frozen `r72` on every state (checked). It also returns BTC's log change over the same window, for the hedged arm.

## 2. Checks (14 / 14 pass)

| check | result |
|---|---|
| EDGE20's stream | 20 symbols (BTCUSDT among them); 1,950 closed trades, 6 open at the data end |
| RB-1: EDGE20's counts | closed 560 / 469 / 790 / 131, open 0 / 0 / 0 / 6: **exact** |
| RB-1: OIEXH's open-state counts (OIEXH's frozen `card_series` / `panel`) | states 40,282 / 33,692 / 49,130 / 13,050, trades, finite R72 and every OI-class count: **exact** in every era |
| `r72x` = OIEXH's `r72` | on all 127,775 non-BTC states (same states, same times, same values) |
| RB-1: the named cards (frozen `driver_block` on the lake's Bybit 1h bars) | DOGEUSDT and ETCUSDT shorts on the 2027-01-01 17:24 and 20:16 cards (BTC 1.27 / 1.21 sigma_24h above its 72 h low: point off) and on the 2027-01-02 00:15 card (0.33 sigma above the low 46,974.2: **'a level test', point on**, the ideation's lead): price, hi72, lo72, both gaps, beta, fav_dir and the flag **exact** (6 / 6) |
| the same rebuild on every stored open card with BTC as primary driver | **1,381 / 1,381** exact on all eight fields (319 with the point on). All from the lake; no card needed the REST proxy. The other stored open cards are BTC or TradFi positions, whose primary driver is not BTC |
| RB-1: the history replica | `btc_series` + `beta_at` + `fav_dir` + `point` equal the frozen `driver_block` on 400 random (coin, 4h close, side) points of the stream's bn1h bars: flag, beta (2 decimals), fav_dir, both gaps and the levels **400 / 400** |
| every state on BTC's 4h grid | 1.000 |
| point scored in E2 and E3 | 1.000 (every state: BTC always has 48 bars and a sigma) |
| >= 300 point-on and point-off states with R72 per IS era | E2 4,997 / 26,430; E3 9,560 / 36,921 |
| re-pairing worlds exist | 126-352 admissible circular shifts per world |
| null out of design (20 fresh shifts, resampled) | false pass / contra <= 0.052 in every era |
| raw placebo worlds in design (200 shifts) | false pass 0.050 / 0.050 / 0.045 / 0.030, contra 0.035 / 0.030 / 0.035 / 0.015 (E1 / E2 / E3 / HO) |
| raw placebo worlds out of design (60 fresh shifts) | false pass 0.050 / 0.033 / **0.100** / **0.100**, contra 0.050 / 0.017 / 0.017 / 0 (pre-stated bound 0.10: at the bound in E3 and HO, disclosed in section 4) |

## 3. Counts (no R72 contrast)

**Open states** are the 4h closes of a non-BTC position at least 24 h old and before its own exit. They get the point as of the close. The era is set by the state time.

| era | states | trades | point on | point off | on share | on longs / shorts | off longs / shorts | trades with an on state | distinct on closes | L_driver VAR on |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 2021-22 (arm) | 37,515 | 485 | 6,909 | 30,606 | 0.18 | 2,926 / 3,983 | 10,295 / 20,311 | 367 | 988 | 10,228 |
| E2 2023-24H1 | 31,427 | 404 | 4,997 | 26,430 | 0.16 | 2,876 / 2,121 | 13,433 / 12,997 | 306 | 665 | 7,955 |
| E3 2024H2-26H1 | 46,481 | 689 | 9,560 | 36,921 | 0.21 | 4,840 / 4,720 | 14,369 / 22,552 | 507 | 1,317 | 14,314 |
| HO 2026H2 | 12,352 | 127 | 2,278 | 10,074 | 0.18 | 811 / 1,467 | 4,008 / 6,066 | 95 | 298 | 3,245 |

- The point is on in 16-21 % of states. It is common to every coin at a close: all open shorts share one label and all open longs the other. So the effective sample is the number of BTC episodes (665-1,317 distinct on closes per IS era), not the number of states.
- The stored desk cards show the same rate: 319 of 1,381 open cards (23 %).
- The point's on-share differs by side (E3: longs 25 %, shorts 17 %). If the sides' mean R72 differ, the pooled contrast carries a side composition. Section 4 shows this in the null worlds.

**Firing on eventual winners (FCROWD / OIEXH's lesson; counts only).** A closed non-BTC trade counts as fired when any of its states has the point on.

| era | closed | winners fired | losers fired | hours to the first on state q25 / q50 / q75 |
|---|---|---|---|---|
| E1 | 527 | **155 / 155 (100 %)** | 212 / 372 (57 %) | 24 / 32 / 68 |
| E2 | 444 | **119 / 119 (100 %)** | 188 / 325 (58 %) | 28 / 48 / 88 |
| E3 | 755 | **165 / 165 (100 %)** | 332 / 590 (56 %) | 24 / 32 / 64 |
| HO | 122 | **44 / 44 (100 %)** | 33 / 78 (42 %) | 24 / 40 / 80 |

The level test fires on every eventual winner, usually in the first two days after the 24 h minimum age. This is expected: a winning alt trade moves with BTC, and BTC then sits near its 72 h extreme in the trade's favour. As with the funding and OI points, firing on winners says nothing about the next 72 h. That is what MEC-DRVEXT-R72 measures.

## 4. PS-1(d): the reading and its nulls

**Statistic (OIEXH's).** D = mean R72(point on) - mean R72(point off) over the era's non-BTC states with a finite R72. t = D / se, with se from each 30-day state-time block's linearised influence on the two means (CR1 over blocks; OIEXH's frozen `contrast_t`). Overlapping R72 windows, concurrent coins and the shared BTC label sit inside one block.

**Null families.**
- **A, placebo structure (resampled).** BTC's two gap series (to its 72 h high and to its low, in sigma_24h) are shifted by the same whole number of days: at least 90, circular over BTC's 2,173-day span, 40 shifts. Each trade's side, age, beta sign and real R72 are kept. Per era, the two classes' block sums are centred and resampled as whole 30-day blocks (250 per shift), both signs.
- **B, circular re-pairing (TSTOPX).** The era's states are put in time order and R72 is re-paired to the real labels by a circular shift. A shift is admitted only when at least 95 % of re-paired states are at least B days apart (B 30 / 90, capped at a quarter of the era's span). Both signs.
- **C, raw placebo worlds.** The same BTC shifts, not resampled: 200 shifts in design, the first 40 being A's. Both signs (OIEXH's family) and, after amendment A1, also one-sided.

Registered lines: lo = the smallest q05, hi = the largest q95 over the families.

**Amendment A1 (premise run 1, before registration).** Run 1 used OIEXH's construction exactly, with 60 raw worlds, both signs. It left 5 / 4 / 4 / 4 of 60 raw worlds below lo (false pass 8.3 / 6.7 / 6.7 / 6.7 %, E1 / E2 / E3 / HO) and 1 / 2 / 2 / 0 above hi. The raw worlds are not centred: their t has mean -0.09 / +0.11 / -0.28 / -0.35 (sd 1.03-1.30). The reason is the side composition above. The shifted BTC series keeps a side-dependent on-share, and real R72 differ by side, so a no-information label still produces a non-zero pooled D. OIEXH's sign flip makes the family symmetric and hides that skew. Registered fix: the raw family also enters one-sided (its own q05 and q95, no sign flip), with 200 in-design shifts and 60 fresh shifts for an out-of-design check. A side-stratified D is added as a companion in `run.py` (no verdict weight).

| era | lo | hi | family q05 / q95: A | B30 | B90 | C both signs | **C one-sided** | OIEXH's symmetric lines |
|---|---|---|---|---|---|---|---|---|
| E1 (arm) | **-2.034** | **+1.934** | -1.79 / +1.79 | -1.69 / +1.69 | -1.70 / +1.70 | -1.93 / +1.93 | **-2.03** / +1.75 | -1.93 / +1.93 |
| E2 | **-1.870** | **+1.870** | -1.85 / +1.85 | -1.82 / +1.82 | -1.87 / +1.87 | -1.71 / +1.71 | -1.85 / +1.70 | -1.87 / +1.87 |
| E3 | **-1.870** | **+1.812** | -1.81 / +1.81 | -1.64 / +1.64 | -1.64 / +1.64 | -1.79 / +1.79 | **-1.87** / +1.37 | -1.81 / +1.81 |
| HO | **-2.425** | **+2.425** | -2.43 / +2.43 | -2.33 / +2.33 | -2.12 / +2.12 | -2.01 / +2.01 | -2.17 / +1.64 | -2.43 / +2.43 |

**False rates of the alternatives on the raw placebo worlds (no true association).**

| era | ideation's within-trade permutation (60 worlds): false pass / contra | bare normal t (+-1.645, 260): pass / contra | OIEXH's symmetric lines (260): pass / contra | registered lines, 60 fresh: pass / contra |
|---|---|---|---|---|
| E1 | 0.20 / 0.38 | 0.085 / 0.065 | 0.062 / 0.038 | 0.050 / 0.050 |
| E2 | 0.35 / 0.30 | 0.058 / 0.062 | 0.046 / 0.027 | 0.033 / 0.017 |
| E3 | **0.43** / 0.23 | 0.096 / 0.035 | 0.073 / 0.031 | 0.100 / 0.017 |
| HO | **0.45** / 0.27 | **0.173** / 0.054 | 0.046 / 0.012 | 0.100 / 0 |

- The ideation's within-trade permutation is forbidden, as in OIEXH. Here it is worse: it falsely passes 20-45 % and falsely contradicts 23-38 %, because the label is common across coins and persistent in time.
- A bare normal t falsely passes up to 17 % (HO).
- The registered lines hold 5 % in design for every family. On 60 fresh raw worlds they give 3-10 %. 10 % in E3 and HO is 6 of 60 worlds: about 1.8 binomial sd above 5 % with 60 draws. The lines were not widened on those fresh worlds, because that would spend the out-of-design check. **The effective one-sided size on raw-placebo-like worlds may be up to about 0.10 in E3 and in HO (disclosed).** A pass needs both E2 and E3, so the IS false-pass rate stays well below 0.05 unless the eras are dependent.

## 5. IP-1 power (the smallest over families A, B and C; effect added to the on states)

| effect on D | E1 (arm) | E2 | E3 | joint IS | joint IS x 0.5 (DCHK22 haircut) | HO |
|---|---|---|---|---|---|---|
| -0.10 R72 | 0.24 | 0.17 | 0.29 | 0.05 | 0.02 | 0.14 |
| **-0.20 R72 (pre-stated)** | 0.62 | **0.48** | **0.69** | **0.33** | 0.16 | **0.31** |
| -0.30 R72 | 0.90 | 0.81 | 0.92 | 0.75 | 0.37 | 0.51 |

At -0.20, family C gives E2's minimum (0.475). Families A / B give 0.59 / 0.67-0.68 in E2 and 0.69 / 0.83-0.85 in E3. Contradiction power at +0.20 is 0.57 / 0.71 (E2 / E3).

- The ideation assumed a realistic power of 0.50. At the pre-stated effect the premise gives 0.33 jointly, and 0.16 after DCHK22's haircut for dependence-heavy rules (a shared BTC label is one). **The modal outcome is inconclusive.** Effects of -0.30 R72 or larger are detectable.
- **HO power 0.31 < 0.5, so the later read MEC-DRVEXT-R72-L is registered.** It uses `drvext.later` (frozen here), EDGE20's frozen 2027 stream and the card's own venue (the lake's Bybit bars for BTC and the coin): states at 4h closes in [2027-01-04, 2027-07-01), read on or after 2027-09-14, with the premise's HO lines -2.425 / +2.425. It is data-failed with fewer than 300 on or off states, or no BTCUSDT 1h bar opening on or after 2027-09-06. The feed is passive: the lake's Bybit universe-L bars accrue, and no download is needed.

## 6. What registers (MEC-DRVEXT-R72)

- **Primary:** per era, supports iff D < 0 and t < lo; contradicts iff D > 0 and t > hi; lines as in section 4. IS = E2 and E3 (both must support; either contradicting contradicts). E1 is an arm. HO supports iff IS supports and HO supports.
- **p-values:** p_sup / p_con = the largest over the families of P(t_null <= t) / P(t_null >= t) (`premise_nulls.json`).
- **Companions (no weight):**
  - class means and counts;
  - the side-stratified D (A1);
  - BTC-hedged R72 (R72 - beta x side x BTC's log change over R72's window / |ln(stop / entry)|; SPECLIQ's lesson, net beside hedged);
  - BTC's own next 72 h in the trade's favour, in sigma_24h: does BTC turn at the level test, as the crowd expects?
  - the L_driver VAR flag;
  - trade-weighted D; longs / shorts; P(R72 < -0.5);
  - the own-exit arm (OIEXH's);
  - the forbidden permutation p, shown only to document it.
- **Not run:** the ideation's VAR 'by-stream version of the driver point' (BYSTREAM's Bybit-only coins). It would need BTC's point from by1h bars on a second stream and was left out for time. It is disclosed; no id depends on it.
- **Family:** DESKAUD (ledger.family_of -> FORECAST), as OIEXH's measurement. Prior 0.200: mechanical, analyst 0.30 / 1.5 under charter v4's cap of 0.26. tier3a not eligible.

## 7. Caveats

- One proxy: the history uses Binance bars for BTC and the coins where the card uses Bybit's. On stored cards the card's own Bybit computation is reproduced exactly. On history the replica equals the frozen function on the Binance bars. The venue basis itself is not tested.
- The point is a BTC state shared by every open trade. States are heavily dependent, and the 30-day block CR1 carries that dependence. The HO has only 6 blocks.
- Seen before writing: OIEXH's and FCROWD's results (the ideation lowered the prior for them), and the 01-02 00:15 desk card. No DRVEXT contrast has been computed.
