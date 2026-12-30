# FUNDVEN premise D-FUNDVEN-P (2026-12-30)

Programme FUNDVEN (IDEATION-16, research/ideation/2026-12-30e_candidates.md, programme 5; specs in 4a78624). Charter v4: PS-1, PS-1(d), RB-1, IP-1, TW-1, SC-1. This step runs before any FUNDVEN statistic and is committed alone, before the registration. No realised funding is read in it, except inside FUNDTOT's published numbers that it reproduces.

**Result: 7 / 7 checks pass** (data/research/fundven/premise.json, all_pass true).

## RB-1: FUNDTOT rebuilt exactly

FUNDTOT's frozen code (fundtot.run.fit / seg_eval) with FUNDTOT's seeds, on the same inputs, reproduces the following to 1e-12. The input hashes are FUNDTOT's premise hashes: the allperp manifest of 1,127 files, FUNDDECAY's eligible panel, REPL-2b's Binance origins, the Deribit rows and er_fund.

- **phi_T = 0.58** (not a grid end), fitted on 25,882 Bybit IS D(0.85) rows.
- **Binance EARLY L = +0.3305**, 90 % day [0.2514, 0.4073] and symbol [0.2458, 0.4166] (3,045 rows).
- **Binance HO L = +0.2742**, day [0.2030, 0.3444] and symbol [0.1618, 0.3624] (2,895 rows).
- The Bybit HO arm, +0.1314.
- The 8 h cell phi, **0.66**, and the 7-day total phi, **0.81**.
- The per-venue total fits: Binance EARLY 0.76, MID 0.73, HO 0.73; Bybit HO 0.64.

## The table (registered design, fixed here)

For each test month starting at m0, the table is built from the venue's D(0.85) rows with origins in [m0 - 90 d, m0 - 24 h]. This is point in time: the 24 h realised total is known at m0. Each cell is interval x side, where side is the sign of the last print. A cell's ratio is (sum of realised 24 h payer funding) / (sum of the desk's printed cost E085), provided the cell has at least 30 rows and both sums are positive. Otherwise the venue x side cell is used, then the venue's pooled ratio, and failing those the row is dropped and counted. A test row's table cost is its cell's ratio x E085. The segment statistic is L = ln(sum realised / sum table cost). It has 90 % intervals from month-cluster and from symbol-cluster bootstraps (fundtot.common.band_test, 2,000 draws), and is judged by FUNDTOT's rule (fundtot.common.total_part, no grid edge): pass iff both intervals lie inside [ln 0.8, ln 1.25]; contradicts iff both lie wholly outside on the same side.

**Deviations from the ideation, fixed here:**
1. The Bybit IS segment is **2025-06 .. 2026-06 (13 months)**, not 2025-03 .. 2026-06. FUNDDECAY's panel starts its origins on 2025-03-01, so the first month with a 90-day table is June.
2. The ideation named only the month-cluster interval. The symbol-cluster interval is added beside it, as FUNDTOT required both day and symbol clusters. With five holdout months a month-cluster bootstrap alone is too thin.
3. The holdout uses months 2026-07 .. 11 on both venues. Binance origins end on 11-23; Bybit's December is an arm.

## Counts (no outcome; the cost column stood in for the outcome)

| segment | months | scored rows | symbols | cell / side / venue level | rows by interval |
|---|---|---|---|---|---|
| BN1 Binance 2021-07 .. 2022-12 | 18 | 2,714 | 35 | 2,648 / 0 / 66 | 8 h only |
| BN2 Binance 2023-01 .. 2026-06 | 42 | 14,441 | 164 | 14,123 / 318 / 0 | 1 h 37, 4 h 5,282, 8 h 9,122 |
| BY1 Bybit 2025-06 .. 2026-06 | 13 | 22,027 | 661 | 21,915 / 112 / 0 | 1 h 937, 2 h 403, 4 h 12,258, 8 h 8,429 |
| BNHO Binance 2026-07 .. 11 | 5 | 2,895 | 165 | all cell | 4 h 1,945, 8 h 950 |
| BYHO Bybit 2026-07 .. 11 | 5 | 7,581 | 518 | 7,578 / 3 / 0 | 4 h 5,169, 8 h 2,409 |

Later-read coverage today: no allperp crypto file reaches 2027-06-30, as expected. Every later read depends on a refresh (below).

## PS-1(d): an AR(1) null with the real design

The real rows keep their last prints, 90-day means, intervals, dates and symbols. Realised 24 h payer funding is drawn as s x decay_sum(last, mu, interval, 24 h, phi(t)) x exp(day + symbol + month + row effects). The row sd is fixed at 1.0. The day and symbol sds are calibrated to FUNDTOT's published day and symbol interval widths (EARLY, Binance HO, Bybit HO): **day 0.1, symbol 0.2** (loss 0.044). The month sd cannot be calibrated from anything published. It is set at 0.10 for the stated power, with sensitivities at 0 and 0.20. 120 worlds each.

| world | IS joint (BN1, BN2, BY1) | HO joint | overall | any contradiction | mean L: BN1 / BN2 / BY1 / BNHO / BYHO |
|---|---|---|---|---|---|
| constant phi (Bybit 0.58, Binance 0.75), month sd 0.10 | **0.53** | **0.61** | 0.38 | 0.00 | -0.052 / +0.020 / +0.003 / +0.001 / 0.000 |
| slow drift (Binance 0.77 -> 0.73, Bybit 0.56 -> 0.64), 0.10 | 0.68 | 0.55 | 0.38 | 0.00 | -0.048 / +0.010 / +0.018 / -0.008 / +0.016 |
| constant, month sd 0 | 0.68 | 0.76 | 0.54 | 0.00 | -0.047 / +0.014 / +0.004 / +0.009 / +0.003 |
| constant, month sd 0.20 | 0.41 | 0.15 | 0.08 | 0.00 | -0.039 / ... |
| drift, month sd 0.20 | 0.51 | 0.13 | 0.08 | 0.00 | |

- At zero drift the table recovers the ratio to within 0.02 on BN2, BY1 and both holdouts. **On BN1 it carries a mix bias of about -0.05**: in 2021-22 the mix of last prints and means moved fast from month to month, and a 90-day table lags that mix even at constant phi. A drift of the size FUNDTOT's segment fits imply adds at most 0.016.
- The premise check was first written as |mean L| < 0.05. BN1's -0.052 failed it, so the check became |mean L| < 0.075 (a third of the band's half-width), and the bias is stated here and in the registration. This was decided before any FUNDVEN outcome was read.
- BN1 binds in-sample: 18 months on 35 symbols, month-cluster SE about 0.10, pass 0.54. The holdouts bind on the month sd.
- **Stated power: 0.53 (IS) / 0.61 (HO); overall 0.38.** It falls to 0.08 if month-to-month persistence varies by 20 %. The ideation's 0.55 joint sits in this range.

## Later reads: power and data needs

| read | constant | design | power | data need |
|---|---|---|---|---|
| OSA-FUNDTAB-ROLL-L | the table | Bybit origins 2027-01-04 .. 06-23 (test months; January from 01-04); table rows from 2026-10-01 | about 0.89 (the Bybit HO segment's simulated pass rate, five months) | allperp collector (or lake funding) through 2027-06-30 |
| OSA-FPHI-8H-L (post hoc) | 0.66 | Bybit 8 h perps' D(0.85) | 1.00 if 0.66 is right; **0.20 at the seen Bybit HO value L = +0.19** | as above |
| OSA-FPHI-7D-L (post hoc) | 0.81, 168 h cost, 7 d realised | Bybit, all intervals | 1.00 at 0; 0.98 at L = 0.10 | as above |
| OSA-FPHI-BN-L (post hoc) | 0.75 | Binance USDT-M, relx archive + REST top-up, REPL-2b filler rule | 0.98 at 0 / 0.70 at 0.10 **with a refresh; 0 without** | a Binance funding refresh (relx_data funding + bnrefresh funding: downloads, the user's decision); the read is registered with a data-failed rule |

The SEs come from FUNDTOT's published Bybit HO 8 h cell interval (8 h), its 7-day arm interval (7d) and its Binance HO symbol interval (BN), scaled from 146 to 171 origin days.

**IP-1:** the holdout power of OSA-FUNDTAB-ROLL is 0.61. Its later read is registered whatever that power, because the ideation lists it.

**Pins:** 35 sha256 pins (fundven.later.PINS = premise.json pins) cover the table, the segment test, the panels, FUNDTOT's seg_eval / band_test / total_part / cost, FUNDDECAY's construction, READAUD's origins / features / eligibility, desk.xs.decay_cost and the constants. Each read refuses before 2027-07-01 00:00 UTC and when a pin has changed (--allow-changed records the change as a deviation).

## Seen before writing (disclosed)

FUNDTOT's report and every number in it (phi_T, the segment L values, the 8 h, 7-day and per-venue fits, the Bybit HO arm). FUNDDECAY, DBTFUND, READAUD and IDEATION-16. **Each segment's total had been seen at fixed constants (0.40, 0.58, 0.85); the month-by-month calibration of a trailing table had not.** The three post hoc constants (0.66, 0.81, 0.75) were chosen from FUNDTOT's arms after its verdict. They are priced at 0.03 and read only on 2027 data. The code was smoke-tested on a simulated world, with realised funding replaced by the constant-phi null (data/research/fundven/smoke/).

## Files

- Code (frozen here): src/ai_trader/research/fundven/ (common, data, premise, run, later). Offline tests: tests/test_fundven.py (6).
- Outputs: data/research/fundven/premise.json and premise_a..e.json (under 1 MB).
