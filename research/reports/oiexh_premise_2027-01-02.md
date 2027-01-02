# OIEXH premise (D-OIEXH-P): the card's OI class reproduces exactly on 1,443 stored cards and on history, 'exhausting' covers 8-9 % of open spec A states, the ideation's within-trade permutation false-passes 23-30 %, and the 72 h measurement gets calibrated t lines with joint IS power 0.66 at -0.20 R

**Status.** Premise of IDEATION-22 2027-01-02a (f450e59) programme 6 OIEXH, charter v4. Committed alone, before registration and before any OIEXH statistic.
- **Code.** `src/ai_trader/research/oiexh/` (`common`, `premise`, `run`, `later`). `run.py` and `later.py` are frozen at this commit. Tests: `tests/test_oiexh.py` (5, offline, pass).
- **Outputs.** `data/research/oiexh/premise*.json` (about 3 MB, git-ignored).
- **How it ran.** Every job ran under the governor (light slot, `--mb 800`, 1 thread). Nothing was downloaded. No lake write (the lake's Bybit OI and bars were read for RB-1). No config, crate, desk code, scripts/ops, engine, gate, loop or process was touched. The desk's `challenge` module and EDGE20's and FCROWD's code were imported, never edited.
- **Not computed here.** No difference of R72 between the real 'exhausting' and 'fuelled' states and no card-exit R. R72 was computed in memory only to build the null worlds: with placebo labels (OI series shifted in time), or with R72 re-paired to the labels by a circular shift. No real-label contrast was formed, printed or stored.

## 1. The card's OI point, as coded

`src/ai_trader/desk/challenge.py` (challenge3d.v1) reads OI from Bybit's REST endpoint: the last **200 hourly snapshots** (`Data.oi`). `oi_features` takes the last snapshot t1 at or before the card's as_of, and the snapshots 4, 24 and 72 h earlier. It computes dln OI (rounded to 4 decimals) and the log price change between the 1h-bar closes at the same two timestamps. If any |dln OI| exceeds 1.0 (OI_SUSPECT), the 24 h read is not scored. fav_sig_24h = side x dln_px_24h / sigma_24h, rounded to 3 decimals, where sigma_24h = sqrt(24) x the sd of the last 168 hourly log returns. `oi_class` then applies:

| condition | class | points |
|---|---|---|
| \|dln OI\| < 0.01 or \|fav\| < 0.5 | neutral | 0 |
| price with the position, OI up | fuelled | 0 |
| price with the position, OI down | **exhausting** | 1 |
| price against the position, OI down | covering | 1 |
| price against the position, OI up | building against | 1 |

The point is one of five CORE points. On its own it does not produce the card's "tighten / scale out" advice: that comes only with the reversal-warning verdict. This is the same structure FCROWD found for the funding point.

**History replica (PS-1 proxy rule (b)).** History uses Binance bn1h `oi` for the card's Bybit OI. That is the relx `binance_metrics_5m` snapshot taken on the hour. The bars are the stream's own Binance 1h bars. **Point in time:** a Binance snapshot at T is taken as known at T + 5 min. The state at a 4h close t is therefore read as of t, with the t - 1 h snapshot as t1. A card run at t + 15 min would see the t snapshot, so the replica's OI is one hour older (disclosed). `common.card_series` implements the card's steps exactly, including the 200-row fetch, the 200-day bar window, the exact-timestamp price lookup with its fallback, the rounding and the suspect rule.

## 2. Checks (13 / 13 pass)

| check | result |
|---|---|
| EDGE20's stream | 20 symbols; 1,950 closed trades, 6 open at the data end |
| RB-1: EDGE20's counts | closed 560 / 469 / 790 / 131, open 0 / 0 / 0 / 6: **exact** |
| RB-1: FCROWD's P_funding firing counts (FCROWD's frozen premise code) | fired 395 / 334 / 618 / 101, longs / shorts, at the first close, hours to first firing, the 90-day-window arm: **exact** in every era |
| RB-1: three stored desk cards (frozen `oi_features` + `sigma_1h` + `oi_class`) | ENAUSDT long 2027-01-01 20:16 (24h OI -2.2 %, price +1.735 sigma: **exhausting**, the 01-01 lead), ENAUSDT long 2026-12-30 12:15 (-3.2 %, +0.531: exhausting), SUIUSDT short 2026-12-30 20:15 (exhausting): t1, dln_oi_24h, dln_px_24h, fav_sig_24h and class **exact** |
| the same rebuild on every stored open card | **1,443 / 1,443** match class, dln_oi_24h and fav_sig_24h. 77 used the lake's Bybit 1h OI (BTC only). 1,366 used the lake's Bybit 4h OI, whose rows equal the 1h snapshot at the same timestamp, on cards whose t1 falls on the 4h grid. 17 cards (t1 off the grid, not BTC) have no Bybit 1h OI on disk and were not rebuilt. The 01-01 17:24 ENA card is one of them |
| RB-1: the history replica | `card_series` + `fav_of` + `klass` equal the frozen `oi_features` / `sigma_1h` / `oi_class` on 400 random (symbol, 4h close, side) points of bn1h: class, dln and fav **400 / 400**, sigma_24h 400 / 400 |
| `klass` = `oi_class` on every state | 136,154 / 136,154 |
| class coverage in E2 and E3 | 0.9997 / 1.000 (E1 0.645: most coins' Binance OI starts 2021-12-01; BTC's starts 2021-01-01) |
| >= 300 exhausting and fuelled states with R72 per IS era | E2 2,992 / 4,858; E3 3,917 / 7,437 |
| re-pairing worlds exist | 124-352 admissible circular shifts per world |
| MEC null out of design (20 fresh shifts, resampled) | false pass / contra 0.035 / 0.053 / 0.045 / 0.035 (E1 / E2 / E3 / HO) (<= 0.06) |
| RB-1: EDGE20's registered thresholds | regenerated with EDGE20's seeds: **exact** |
| overlay design null calibrated; >= 30 firings per IS era | yes (by construction); 259 / 447 |

## 3. Counts (no R72 contrast)

**Open states** are the 4h closes of a position at least 24 h old and before its own exit. They are classified as of the close, and the era is set by the state time.

| era | states | trades | neutral | fuelled | **exhausting** | covering | building against | n/a | trades with an exhausting state | OI_SUSPECT |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 2021-22 | 40,282 | 517 | 14,399 | 4,046 | 2,392 | 3,020 | 2,121 | 14,304 | 232 | 1 |
| E2 2023-24H1 | 33,692 | 426 | 19,586 | 4,858 | 2,992 | 4,341 | 1,906 | 9 | 262 | 9 |
| E3 2024H2-26H1 | 49,130 | 720 | 28,581 | 7,437 | 3,917 | 6,027 | 3,168 | 0 | 458 | 0 |
| HO 2026H2 | 13,050 | 135 | 7,933 | 1,802 | 996 | 1,612 | 707 | 0 | 83 | 0 |

- 'Exhausting' is 8-9 % of scored states. 'Fuelled' is about 1.6-1.9 times as common.
- Longs make up 20-48 % of exhausting states and 30-63 % of fuelled ones.
- The stored desk cards show a similar mix: 141 exhausting, 175 fuelled and 866 neutral of 1,460 open cards.

**Overlay trigger.** This counts closed trades on which a state is 'exhausting' at a close at least 24 h after entry and before the trade's own exit.

| era | closed | fired (long / short) | share | hours to the first firing q25 / q50 / q75 |
|---|---|---|---|---|
| E1 | 560 | 233 (74 / 159) | 0.42 | 28 / 52 / 92 |
| E2 | 469 | 259 (124 / 135) | 0.55 | 32 / 56 / 96 |
| E3 | 790 | 447 (197 / 250) | 0.57 | 32 / 56 / 102 |
| HO | 131 | 77 (43 / 34) | 0.59 | 28 / 52 / 108 |

Unlike the funding point (71-78 % of trades, median 4-12 h), the OI point fires on about half of the trades, a median of 2-2.5 days after entry. That is still inside the first 72 h, where TSTOP / EDGE20 showed that early exits cut spec A's winners.

## 4. PS-1(d): the readings and their nulls

### MEC-OIEXH-R72

**Statistic.** D = mean R72(exhausting) - mean R72(fuelled) over the era's states with a finite R72. t = D / se, with se computed from each 30-day block's linearised influence on the two means (CR1 over state-time blocks; `common.contrast_t`). Overlapping R72 windows and concurrent coins are inside one block.

**R72** is H-CH3D-1's unit: side x (ln P_x - ln P_t) / |ln(stop / entry)|. P_x is the stop if a 1h bar within 72 h touches it (the bar's open if the price gapped through), else the close 72 h later. The rule exit is ignored.

**The ideation's rule fails on placebo worlds.** The ideation's rule was "labels permuted within trade in 30-day blocks". On 60 raw placebo worlds (real price side, OI series shifted in time, so no true association), the one-sided 5 % test falsely passes / contradicts as follows:

| era | false pass | false contradict |
|---|---|---|
| E1 | 23 % | 12 % |
| E2 | 23 % | 23 % |
| E3 | 30 % | 10 % |
| HO | 25 % | 32 % |

The permutation destroys the persistence of the class inside a trade and the overlap of R72, so its null is far too narrow. It is not used (amendment 1).

**Registered reading (amendment 1, before registration).** t against lines taken as the widest over four null families, all using both signs:
- **(A) Placebo-structure worlds.** Every symbol's OI-change series is shifted by the same whole number of days (90 or more, circular over its OI span; 40 shifts). The price side stays real. The two classes' 30-day block sums are centred and resampled as whole blocks, 250 per shift.
- **(B) Circular re-pairing worlds (TSTOPX's construction), B = 30 days.** The era's states in time order, with R72 re-paired to the real labels by a circular shift. A shift is admitted only when at least 95 % of the re-paired states are at least B days apart.
- **(C) The same re-pairing worlds with B = 90 days** (capped at a quarter of the era's span).
- **(D) The raw placebo worlds themselves**, not resampled: 60 shifts.

| era | blocks | lo / hi | out of design: false pass / contra (20 fresh shifts x 100) | raw placebo worlds below lo / above hi |
|---|---|---|---|---|
| E1 (arm) | 23 | -2.095 / +2.095 | 0.035 / 0.035 | 3 / 60, 1 / 60 |
| E2 | 19 | **-1.880 / +1.880** | 0.053 / 0.053 | 2 / 60, 2 / 60 |
| E3 | 25 | **-1.872 / +1.872** | 0.045 / 0.045 | 4 / 60, 1 / 60 |
| HO | 6 | **-2.824 / +2.824** | 0.035 / 0.035 | 1 / 60, 5 / 60 |

**Amendment 2 (before registration).** The first run used families A-C only. It left 6 of 60 raw placebo worlds below lo in E3 and 5 of 60 above hi in HO. A second run added the 40 in-design raw worlds, and E3 still had 6 of 60 below lo. The raw worlds of all 60 shifts were therefore made a family (D). E3's line moved from -1.824 to -1.872 and HO's from ±2.570 to ±2.824. The remaining raw counts (HO 5 / 60 above hi, a 6-block era) are within sampling noise of 60 worlds and are disclosed.

**Verdict rule.**
- supports iff D < 0 and t < lo in E2 and in E3;
- contradicts iff D > 0 and t > hi in E2 or E3;
- E1 is an arm;
- HO supports iff IS supports and HO's cell supports.

**IP-1 power.** Power is the share of worlds in which D, shifted by the effect, falls beyond the line. Each cell is the smaller over the families.

| effect on D (R72) | E1 (arm) | E2 | E3 | HO | joint IS (E2 x E3) |
|---|---|---|---|---|---|
| -0.10 | 0.32 | 0.31 | 0.44 | 0.17 | 0.14 |
| **-0.20 (pre-stated)** | 0.77 | 0.72 | 0.91 | **0.43** | **0.66** |
| -0.30 | 0.94 | 0.91 | 0.99 | 0.66 | 0.90 |
| contradiction at +0.20 | 0.74 | 0.78 | 0.90 | 0.41 | |

The ideation's realistic power of 0.50 is about right for an effect of -0.15 to -0.20. HO power is 0.43 < 0.5, so an IP-1 later read is registered: **MEC-OIEXH-R72-L** (`oiexh.later.read_mec`, frozen here). It covers states in 2027-01-04 .. 07-01 on EDGE20's frozen 2027 Bybit stream, with the lake's Bybit OI, and reads on or after 2027-09-14.

### OVL-OIEXH-EXIT-WS16

This is FCROWD's construction with the OI trigger:
- d = R(card exit) - R(signal exit), funding paid included in both arms;
- t over 30-day entry blocks;
- lines = the widest of EDGE20's real-noise worlds (regenerated exactly) and placebo-structure worlds (the same 40 shifts, d centred per era, 250 block resamples, both signs).

| era | lo / hi | the ideation's block label-swap test on placebo worlds (left: false contra; right: false pass) | real / placebo fire rate |
|---|---|---|---|
| E1 (arm) | -3.239 / +3.236 | 22.3 % / 23.0 % | 0.42 / 0.42-0.45 |
| E2 | -3.956 / +3.845 | 12.0 % / 13.3 % | 0.55 / 0.61-0.65 |
| E3 | -4.332 / +4.308 | 21.7 % / 20.7 % | 0.57 / 0.59-0.62 |
| HO | -2.861 / +2.896 | 9.0 % / 8.3 % | 0.59 / 0.56-0.63 |

**Power** is 0.00 at ±0.05, ±0.10 and ±0.25 R per trade in every IS era, and at most 0.017 at ±0.5. HO is 0.015-0.064.
- The overlay can neither pass nor contradict unless its effect is far larger than FCROWD's funding exit. The ideation expected this (power 0.10 "at FCROWD's calibrated lines").
- It is kept as the money arm of the measurement, as the ideation says.
- IP-1: **OVL-OIEXH-EXIT-WS16-L** (`oiexh.later.read_exit`), same window and read date.

## 5. Arms and companions (no verdict weight; computed by the frozen run.py)

**MEC:**
- E1, at 64 % coverage;
- covering - building against (the ideation's VAR arm);
- exhausting vs every other scored class;
- trade-weighted D (each trade's class means, then the mean over trades);
- longs / shorts;
- P(R72 < -0.5) by class;
- the ideation's literal "P_min(t + 72 h, exit)": R72 that ends at the trade's own exit when that exit comes first;
- the ideation's permutation p (miscalibrated; reported only).

**OVL:**
- E1;
- D without funding;
- fired winners / losers;
- longs / shorts.

## 6. Families, multiplicity, tier3a

On origin's trials.yaml, `ledger.family_of` maps:
- 'DESKAUD' -> FORECAST (N 1,731): MEC-OIEXH-R72, its -L read, and D-OIEXH-P (descriptive, not counted). This is TSTOPX's mechanical convention.
- 'TRISK' -> TREND_OVERLAY (N 168): the overlay, as FCROWD.
- 'challenge3d', the card's own registry label, also maps to TREND_OVERLAY. It is not used for the measurement id, because a trend-overlay count would misfile a measurement claim.

PROGRAM N is 14,078. Holm runs over the two ids. Sidak applies at FORECAST / TREND_OVERLAY and at PROGRAM as the harsh reading. `tier3a_eligible`: false for MEC (a measurement claim). For the overlay, tier3a is possible only after a clean holdout pass net of every cost (SC-1).

## 7. Seen before writing (disclosed)

- Every number in the EDGE20, TSTOP, TSTOPX, FCROWD and CLUSRISK reports. In particular, FCROWD's funding exit D was -0.055 / -0.467 / -0.103 / -0.791, and spec A's winners are all held beyond 72 h.
- All stored desk cards (1,460 open-card OI blocks, read for RB-1), including the 01-01 ENA 'exhausting' lines.
- The premise's counts, firing timing, null thresholds and powers.

## 8. Mistakes / deviations

- **Bare interpreter calls.** A first data peek ran the interpreter outside the governor: a read of one bn1h file, which failed on a console encoding error. A later shell line ran an empty `python -` heredoc, which hung on stdin for about 12 minutes and delayed part b. That process was my own shell's. It was stopped through my own task handle, and nothing had run under it. Every job after that went through the governor.
- **Card OI source.** The ideation and the task assumed the card's OI could be replayed from the lake's Bybit 1h OI. The lake holds 1h OI for BTC only. The RB-1 rebuild uses the lake's 4h OI on cards whose t1 is on the 4h grid, with 1,443 / 1,443 exact. The 01-01 17:24 ENA card (t1 17:00) is off the grid. Its 20:16 sibling, which also reads 'exhausting', reproduces exactly.
- **The ideation's permutation null and the overlay's label swap are miscalibrated** (23-32 % and 8-23 % false rates). Both were replaced before registration (amendments 1-2).
- **E1 coverage.** The ideation printed 58 % OI coverage in E1. On this stream's states it is 64.5 %: most coins start 2021-12-01. E1 stays an arm.
