# BKTIER premise D-BKTIER-P and D-BKTIER-DESIGN: the 3a rule replays, the streams were all designed after every IS window, and the lines are calibrated (2027-01-02)

IDEATION-26 (2027-01-02e, 6f68ac1), programme 1, charter v4.

- **Code:** `src/ai_trader/research/bktier/` (`common`, `premise`, `run`). `run` is frozen at this commit. Its gate checks that premise.json passed and that bookx/streams.parquet's sha256 is unchanged. Tests: `tests/test_bktier.py` (10 offline, synthetic).
- **Output:** data/research/bktier/premise.json (not committed; 202 s; governor light slot, `--mb 800`, 1 thread).
- **Untouched:** nothing was downloaded, and nothing was written to the lake or to bookx. BOOKX's `screen()` was re-run with its `save()` captured in memory. No config, crate, desk code, scripts/ops, frozen code, engine, gate, loop or process was touched.
- **No observed statistic was computed.** The selected books were scored only in planted worlds, where each stream's forward mean is replaced. The lines came from random or permuted selections and from bootstraps of random same-size pairs. One piece of comparator information was seen: see the last fix below.

## 1. RB-1 reproductions (4 / 4 exact)

| check | result |
|---|---|
| sha256 | streams.parquet 54d7badbf0b34857 and streams_xvb.parquet 3f947bf397b6004f, as in IDEATION-26 section 2 |
| BOOKX's 3a screen, re-run by its frozen code on U'' (330 cells) | every cell label equal; max abs diff of IS Sharpe, t and p 0.0; all family counts (n, k_is_pass, ho_same_sign) equal to screen.json |
| the 65-stream frozen book | `bookx.book.select(R15, ALL)` at 2026-12-23 on U' with ERF weights gives the same 65 streams; max weight diff 0.0 against frozen_book.json |
| bktier's replay code (`screen_at`) with BOOKX's split (IS < 2026-07-01, holdout to 2026-12-22) | all 330 cells equal screen.json; max abs diff 0.0 |

**Note:** the frozen book was selected by BOOKX's walk-forward R15 rule, which has no holdout-sign clause. The 3a screen is the rule with the holdout clause. AUD-BOOKTIER-WF replays the 3a screen: the tier as written.

## 2. Counts (D-BKTIER-P)

- **Universe:** 323 streams, 1996-06-28 .. 2026-12-22, with family prefixes exactly as IDEATION-26 section 2. Streams alive by 1 January (first booking on or before it): 2012 191, 2016 197, 2019 199, 2021 247, 2023 306, equal to the pilot.
- **Primary universe U' = 322 streams.** PORT|ext_carry is dropped, as BOOKX's addendum 0300e71 did for the frozen book: it is a perfect-hedge carry stream with IS Sharpe 6.29. U (323) is an arm.

**Per origin** (S = the tier as written, R15s: IS p < 0.15, IS mean > 0, and a same-sign pseudo-holdout with at least 10 bookings):

| origin T | forward window | days | eligible E | S (R15s) | with IS-only cells (R15io) | p < 0.05 (R05s) | S by family |
|---|---|---|---|---|---|---|---|
| 2019-07-01 | 2019-07 .. 2020-06 | 366 | 196 | **4** | 12 | 1 | TRENDSR 4 |
| 2020-07-01 | 2020-07 .. 2021-06 | 365 | 198 | 9 | 12 | 3 | TRENDSR 4, XTA 3, COTX 2 |
| 2021-07-01 | 2021-07 .. 2022-06 | 365 | 198 | 24 | 28 | 6 | TRENDSR 17, XTA 5, COTX 2 |
| 2022-07-01 | 2022-07 .. 2023-06 | 365 | 198 | 14 | 18 | 6 | TRENDSR 9, XTA 4, COTX 1 |
| 2023-07-01 | 2023-07 .. 2024-06 | 366 | 199 | 10 | 13 | 4 | TRENDSR 9, XTA 1 |
| 2024-07-01 | 2024-07 .. 2025-06 | 365 | 246 | 32 | 35 | 12 | TRENDSR 13, OPTX 7, CARRY 4, XTA 3, TRB 2, WS16 1, RVX 1, COTX 1 |
| 2025-07-01 | 2025-07 .. 2026-06 | 365 | 295 | 18 | 24 | 4 | TRENDSR 9, OPTX 4, WS16 3, XTA 2 |
| 2026-01-01 (HO) | 2026-07 .. 12-22 | 175 | 294 | 34 | 37 | 10 | TRENDSR 12, WS16 6, XTA 5, OPTX 5, TRB 2, RVX 2, CARRY 2 |

- **The tier mostly picks trend.** TRENDSR supplies 65 of the 111 IS selections. COTX, the largest family (78 streams), is picked 6 times.
- **The first origin is thin:** 4 streams. The pilot expected 199-306 eligible; the eligible count is 196-295 after the alive and scalar conditions below.
- **XVB arm: not computable.** No XVB stream has 36 months of history before any origin's pseudo-holdout: the streams start 2023-04.
- **Forward vol of the ex-ante-scaled streams:** median 0.84-1.35 of forecast per origin, 95th percentile 1.6-4.2, max 2.5-6.0. The E book's top five streams carry 8-20 % of its variance, so no single stream dominates E.

## 3. D-BKTIER-DESIGN: every stream was designed after every IS window

First registration commit of each family's hypotheses (`git log -S "H-<FAM>-"` on origin's registry history):

| family | first registered | streams | earliest stream start | share of the IS origins' histories before the design | share of the HO window (2026-07 .. 12-22) before the design |
|---|---|---|---|---|---|
| WS16 | 2026-11-27 | 25 | 2020-04-24 | 100 % | 85 % |
| PORT | 2026-12-07 | 3 | 2020-04-08 | 100 % | 91 % |
| CARRY | 2026-12-08 | 8 | 2020-03-25 | 100 % | 91 % |
| VOLTF / WKMMR | 2026-12-13 | 1 / 1 | 2023-01-01 / 2026-03-29 | 100 % | 94 % |
| XSEW | 2026-12-14 | 3 | 2021-09-28 | 100 % | 95 % |
| FUNDX | 2026-12-19 | 3 | 2001-01-31 | 100 % | 98 % |
| TRB, XSEQ, VOLX | 2026-12-20 | 4, 14, 1 | 2021 / 2011 / 2022 | 100 % | 98 % |
| XTA, OPTX, RELX, RVX | 2026-12-21 | 77, 26, 8, 3 | 1996 / 2020 / 2021 / 2021 | 100 % | 99 % |
| COTX, TRENDSR | 2026-12-22 | 78, 68 | 2007 / 2000 | 100 % | 99 % |

- **Every IS origin's history and every IS forward window (ending 2026-06-30) lies before every family's design.** The universe itself is also a look-ahead object: BOOKX collected the 323 streams on 2026-12-22 from studies designed in November and December 2026.
- So AUD-BOOKTIER-WF measures the selection step *conditional on streams designed with hindsight*. Hindsight that lifts all eligible streams alike is removed by the random-selection families. Hindsight that favours exactly the streams the rule selects would survive, and the audit cannot separate it.
- The early / late split named by IDEATION-26 is an arm: early = COTX, XTA, TRENDSR (long histories); late = every other family. It does not remove the hindsight, because all families were designed in the same six weeks.

## 4. Null families, lines and calibration (PS-1(d))

### AUD-BOOKTIER-WF

Families:

- (i) random same-size selections from each origin's E;
- (i-b) **persistent random selections**, added as overlap-aware. One random score per stream per replication, and the top-k eligible streams by that score at every origin. The same streams keep being picked across origins, as the tier's picks do;
- (ii) family-stratified label permutation (the same count per family prefix as S);
- (iii) a centred stationary block bootstrap of the paired daily books (60-day mean blocks), independent per origin because the 12-month windows are disjoint.

2,000 replications each. Lines: lo = the minimum q05 and hi = the maximum q95 over the families (the widest).

Real-data lines for the mean of D over the 7 IS origins (the selected book is not scored):

| family | q05 | q50 | q95 |
|---|---|---|---|
| random same-size | -0.136 | +0.787 | +1.610 |
| random persistent | -0.332 | +0.840 | +1.641 |
| family permutation | +0.721 | +1.332 | **+1.911** |
| bootstrap, expected size from 20 random pairs | -0.590 | | +0.642 |
| **registered IS lines (expected)** | **-0.59** | | **+1.91** |
| HO (one origin, 175 days): random / famperm / bootstrap expected q95 | | | +3.87 / **+4.11** / +1.39 (lo -3.02) |

**Calibration:**

- **Method.** Planted-persistence worlds were built for k = 0, 0.5 and 1. In each, every eligible stream's forward residuals get k x its IS daily Sharpe. IDEATION-26's 'IS mean carried forward' is applied in risk units, because the forward columns have about unit ex-ante vol. A common-drift world gives every stream the eligible average, so it has zero selection effect but positive drift.
- **Lines inside each world.** Each world's lines are recomputed from 300 replications per family. The rule is then read on 400 block-resampled draws.

| world | IS: supports rate (rule) | IS: bare D > 0 | HO: supports rate | HO: bare D > 0 |
|---|---|---|---|---|
| k = 0 (no persistence) | **0.015** | 0.47 | **0.0075** | 0.46 |
| common drift (no selection effect) | 0.0525 | 0.96 | 0.055 | 0.90 |
| k = 0.5 | **0.625** | 1.00 | **0.235** | 0.92 |
| k = 1 | 0.99 | 1.00 | 0.46 | 0.98 |

- **The registered rule is calibrated:** its false rate is 1.5 % IS and 0.75 % HO. The common-drift worlds are at 5.25 % and 5.5 %, which is nominal within Monte Carlo error (400 draws, SE 1.1 pp).
- **A bare D > 0 rule would be badly miscalibrated:** 47 % false at k = 0 and 96 % with a common drift. It is not used.
- **Power:**
  - **IS:** 0.625 at k = 0.5, **0.31 after DCHK22's x0.5 haircut**. IDEATION-26 judged 0.30.
  - **HO:** 0.235, **0.12 after the haircut**. HO is below 0.5, so IP-1 applies (section 6).

### OVL-BOOKX-ROBFILT

- **Filter counts:** 174 IS months (2012-01 .. 2026-06) and 6 HO months. Per month, eligible 162-302 (mean 210 IS) and filtered 51-132 (mean 74 IS). No month is empty.
- **Switching rate:** 20.9 streams enter or leave per month on 74 held (28 %); HO 25.2 on 117 (22 %). Switching a stream in or out of a book of persisted net streams costs nothing beyond each stream's own recorded costs. The ideation's 'entry / exit at its own recorded cost' has no separate number to charge here, which is disclosed.

Families (1,000 replications each):

- (i) random inclusion at the month's count;
- (i-b) 12-month-persistent random scores, the overlap-aware version;
- (ii) family-stratified permutation per month;
- (iii) the centred block bootstrap of the paired daily books (60-day blocks).

| family (IS) | q05 | q50 | q95 |
|---|---|---|---|
| random at count | -0.117 | +0.173 | +0.452 |
| random, 12-month persistent | -0.121 | +0.179 | +0.490 |
| family permutation | +0.545 | +0.773 | **+0.988** |
| bootstrap, expected | -0.288 | | +0.285 |
| **registered IS lines (expected)** | **-0.29** | | **+0.99** |
| HO lines (expected) | -2.38 | | +4.34 |

**Calibration** (in-world lines; 300 draws):

- **Size:** 0.0 IS and 0.0 HO.
- **Power:**
  - **IS:** k = 0.2 gives 1.0; k = 0.5 gives 1.0. The trailing-36-month Sharpe carried forward is a strong planted effect.
  - **HO:** k = 0.5 gives 0.26 (x0.5 = 0.13); k = 0.2 gives 0.04.
- The ideation judged 0.20. The IS power here is a planted-world power at a generous persistence. The realistic power against the streams' actual persistence is unknown.

### Fixes and amendments before registration (disclosed)

1. **Universe U' (322), not 323.** PORT|ext_carry is excluded as in BOOKX's frozen book; U (323) is an arm.
2. **Eligibility adds 'alive at T'.** The stream's last booking must be within 31 days before T, as in BOOKX's walk-forward. It also needs a trailing-365-calendar-day scalar from at least 20 rows. A stream that ended cannot be held.
3. **'Trailing 252-day vol' = 365 calendar rows.** That is 252 trading days on BOOKX's calendar-day grid.
4. **'Same-sign pseudo-holdout' = BOOKX's 'candidate' cell:** at least 10 bookings and mean > 0. The 'candidate_IS_only' cells (fewer than 10 bookings) are an arm (R15io).
5. **Persistent random families were added for both ids.** They are the overlap-aware nulls of the round's lessons.
6. **The first calibration was wrong and was replaced before any statistic.**
   - The first version read planted-world D against the *real-data* lines. That gave an IS power of 0.012 and looked like a dead rule.
   - The real-data families centre far from zero. A random same-size pick beats the eligible book by +0.79 Sharpe at the median, so real-data lines do not describe a world with different means.
   - Lines are now recomputed inside each world.
   - The planted mean was changed from 'IS mean / trailing vol' to 'IS daily Sharpe' in risk units. The first form made power fall as k rose, because a few streams with a tiny trailing vol dominated the random picks' right tail.
7. **Comparator information seen.** The random families' positive centres (+0.79 IS) imply that the eligible equal-risk book usually earns less out of sample than small random subsets of it. That is possible only if its forward Sharpe is low or negative. This was seen before registration. It says nothing about the selected book, but it makes the rule's 'D > 0' clause close to automatic. The binding lines are the random and family-permutation q95s and the pooled 'selected book's forward Sharpe > 0' clause.

## 5. Family labels (ledger.family_of on origin's trials.yaml)

- DESKAUD -> FORECAST: AUD-BOOKTIER-WF, D-BKTIER-P and D-BKTIER-DESIGN.
- BOOKX-1 -> TREND: OVL-BOOKX-ROBFILT, the book-level label.

## 6. IP-1 later reads: not registrable

- **No later universe can be scored.** bookx.forward marks only the 46 producible frozen-book streams. No producer extends the other 276 streams of U'.
- **The only feasible later read has no power.** It is the 2027-01-01 origin on those 46 streams: 39 eligible and 11 selected on the 2025-07 proxy. Its in-world size is 0.0875 (0.0925 even at q97.5 lines), and its power is 0.025 at k = 0.5 (x0.5 = 0.01).
- The same universe limit applies to OVL-BOOKX-ROBFILT.
- **Decision:** both ids are read once on the stored history, and no AUD-BOOKTIER-WF-L or ROBFILT later read is registered. A later read becomes possible only if producers exist for the wider universe; that is the user's call.

## 7. Registered rules (as frozen in `run`)

- **AUD-BOOKTIER-WF, IS.**
  - Statistic: the mean over the 7 IS origins of D_T = SR(S_T) - SR(E_T), over each origin's 12-month forward window (equal ex-ante risk).
  - **Supports** iff mean D > 0, mean D > hi (the widest q95 over random, persistent random, family permutation and the centred bootstrap), and the selected book's pooled forward Sharpe over the 7 windows is > 0.
  - **Contradicts** iff mean D < lo.
  - Otherwise inconclusive.
- **AUD-BOOKTIER-WF, HO.** The same rule on the 2026-01-01 origin alone.
- **OVL-BOOKX-ROBFILT, IS and HO.**
  - Statistic: D = SR(filtered) - SR(all eligible).
  - **Supports** iff D > 0 and D > hi (random at count, 12-month persistent random, family permutation, centred bootstrap).
  - **Contradicts** iff D < lo.
- **Arms** (no verdict weight): p < 0.05; R15io; top-k by IS Sharpe at matched count (and the p rule minus top-k); 6- and 24-month windows (24-month windows overlap, so they have no bootstrap family and the persistent random family applies); HRP combination; U (323); per family; early vs late families. For ROBFILT, D per period (2012-16, 2017-21, 2022-26H1).
