# SIDEH premise (D-SIDEH-P): EDGE20's Binance stream reproduces, the point-in-time alt-basket hedge builds, and the side test has about 0.2 realistic power

**Chain.** IDEATION-24 2027-01-02c (53d0c0d), programme SIDEH (section 6 ids 1, 9 and 10; section 7 row 3). This premise is committed alone, before registration and before any SIDEH statistic: no group mean of net R or hedged R (hR) by side, no mean hR, and no long-only book R was computed or printed. Code: `src/ai_trader/research/sideh/` (common, premise, run, later; run.py and later.py are frozen at this commit), tests `tests/test_sideh.py` (11 offline tests). Outputs `data/research/sideh/` (5.6 MB, git-ignored). Every job ran under the governor (light slot, `--mb 800`, 1 thread). Nothing was downloaded. There were no writes to the lake, config, crates, desk code, scripts/ops, frozen code (edge20, specliq, bystream), the engine, gates or desk loops. No process was started or stopped. Charter v4.

**Result: 13 / 13 checks pass.**

## 1. RB-1 reproductions

| check | reproduced | reference |
|---|---|---|
| EDGE20 closed trades E1 / E2 / E3 / HO | 560 / 469 / 790 / 131 (6 open) | EDGE20 report, exact |
| EDGE20 mean net R per era | +0.201 / +0.851 / +0.119 / +0.887 | EDGE20 report, 3 dp |
| pilot side counts, closed longs / shorts | 245 / 315, 242 / 227, 375 / 415, 63 / 68 | ideation section 2, exact |
| pilot side counts, non-BTC | 231 / 296, 229 / 215, 357 / 398, 58 / 64 | ideation section 2, exact |
| SPECLIQ's SIDE cells (code check on the by stream) | IS D -0.5447, se 0.1236, 5,383 / 3,870; HO D -0.9707 | SPECLIQ report (-0.545, 0.124; -0.971), and its stored res.json to 1e-12 |

The stream is `stopbn.data.bn_stream` walked once by the frozen `edge20.book.walk` (`tstop.core.walk_symbol`, k 4.0). The walk was cached to `trades.npz` and the stream's screened 1h closes to `returns.npz` (both sha-gated for the run).

**No 2020 trades exist.** The bn1h files start on 2021-01-01, so the ideation's '2020 trades' arm is empty. It is dropped; the arm code returns empty cells.

## 2. The hedge (stated before any hedged number was computed)

- **Returns.** Each coin's hourly log return comes from the stream's own screened 1h path, the bars the walk used. Only consecutive bars count. A coin's first 24 returns are dropped, and so is any |r| > 1.
- **Basket (point in time).** For a trade on coin i entered at T, the constituents are the non-BTC universe-L coins other than i whose first 1h bar opened at least 30 days before T. Membership is therefore known at T. The weights are equal among the constituents present in each hour, and an hour with fewer than 5 present contributes 0. This is a constant-weight basket rebalanced hourly, so it could be held in real time.
- **Move.** The basket's summed log return over the bars closing in (T, exit], SPECLIQ's `level_at` convention.
- **hR** = net R - side x move / (|entry - stop| / entry). This is SPECLIQ's construction with beta 1.
- **Arms.**
  - A BTC-only hedge.
  - A beta hedge. Beta is the OLS slope of the coin's hourly returns on its basket over the 720 hours before T. It needs at least 240 paired hours, otherwise beta is 1.
  - BTC trades hedged with the 19-alt basket, reported as an arm and never pooled.

**Census (counts only).**

| cell | non-BTC shorts / longs | BTC shorts / longs | constituents min / median / max | beta median (q05-q95) | 30-day blocks |
|---|---|---|---|---|---|
| IS (E1-E3) | 909 / 817 | 48 / 45 | 15 / 16 / 18 | 0.98 (0.61-1.28) | 67 |
| E1 | 296 / 231 | 19 / 14 | 15 / 15 / 15 | 0.95 | 23 |
| E2 | 215 / 229 | 12 / 13 | 15 / 16 / 17 | 0.96 | 19 |
| E3 | 398 / 357 | 17 / 18 | 17 / 17 / 18 | 1.00 | 25 |
| HO | 64 / 58 | 4 / 5 | 18 / 18 / 18 | 0.98 | 6 |

- Every closed non-BTC trade has a finite hR.
- No holding-window hour has fewer than 5 constituents.
- **Side x class (IS, shorts / longs):** btc_beta 516 / 469, frozen cluster 274 / 212, no class 119 / 136.
- **Side x the coin's 30-day quote-volume tercile among the 20 coins (IS):** low 341 / 334, mid 322 / 288, top 246 / 195.

## 3. PS-1(d): null simulation of the registered metrics with the real design

**Families.**
- **MEC (shorts minus longs hR; CR1 t over 30-day entry blocks, unique per era).**
  - Whole-block bootstrap of the group-centred hR, both skews (`blockboot+` / `blockboot-`).
  - Side labels permuted within 30-day blocks (`perm30`), centred.
  - Side labels taken from circularly shifted days, shift >= 30 days (`dayshift`), centred.
  - Coin and entry-day bootstraps of both skews.
  - Placebo hedges: hR rebuilt with the basket circularly shifted by >= 90 days. This is a diagnostic only; see fix 1.
- **DIR (mean hR, one-sample CR1 t).** The whole-block bootstrap of centred hR, both skews. Placebo hedges as a diagnostic.
- **OVL (long-only book minus two-sided book, R per day).**
  - Whole-block bootstrap of the centred daily-block difference, both skews.
  - Placebo long books from side labels permuted within 30-day blocks, and from day-shifted side labels. Both are centred at their own mean, which removes the idle-slot drift of a smaller book.

Worlds: 1,000 per family for MEC / DIR, 500 for the book. Lines are the widest q95 and the narrowest q05 over the line families.

**Registered lines (t).**

| cell | MEC lo / hi | DIR lo / hi | OVL lo / hi |
|---|---|---|---|
| IS pooled | -2.141 / 2.245 | -2.228 / 2.490 | -2.545 / 2.340 |
| E1 | -2.985 / 3.396 | -1.799 / 1.927 | -2.767 / 2.886 |
| E2 | -4.566 / 4.158 | -3.266 / 3.311 | -1.816 / 2.614 |
| E3 | -3.365 / 3.363 | -4.294 / 4.676 | -3.417 / 3.297 |
| HO | -4.429 / 5.059 | -6.217 / 6.390 | -3.187 / 3.039 |

**What the rules would have done uncalibrated.**
- **A bare CR1 t at +-1.645** falsely fires as follows:
  - MEC: 10-11 % (IS), 14-23 % (eras), 11-18 % (HO).
  - DIR: 9-12 % (IS), up to 27 % (E3).
  - Book: 13-14 % (IS), 15-24 % (eras), 27-28 % (HO).
- **One skew of the whole-block bootstrap alone** (SPECLIQ's line taken from one side) falsely contradicts or passes 8-30 % on the opposite skew (MEC 10-25 %, DIR 11-30 %, book 8-29 %). R on this stream is heavily right-skewed (EDGE20: a few very large winners), so both skews are needed. This is why every line here takes the widest of both.

**Fixes made before registration (disclosed).**
1. **The ideation's placebo-hedge null is not a null of the registered statistic.**
   - The placebo worlds keep every trade's real net R fixed and swap only the hedge. Their spread therefore measures hedge noise, not sampling noise: centred t* q05 / q95 are about -0.6 / +0.6 in IS.
   - Their se is about three times the real one, because a misplaced hedge adds roughly +-3 R of basket noise per trade. Power computed in them is 0 by construction.
   - A rule using their lines alone would falsely fire 12-34 % on the real-noise families.
   - They never set the widest line, so dropping them changes no line. It does change the ideation's 'min over families' power, which they pinned at 0.
   - They are kept as a diagnostic and as a run-time arm: the real hedged D against the uncentred placebo-hedge D distribution, i.e. does the real hedge matter at all. They are kept out of the lines, the p values and the power.
2. **Ledger family for DIR-SPECA-RESID-BN.**
   - The ideation names H-WS16-16's label `ws16_trend`. `ledger.family_of` maps it to TREND, but research/ledger/trials.yaml's WS16 component `covers: 'ws16_trend'`, so a new id with that label adds no trial to N: WS16's 111 already contain it.
   - The id is a new trial, so it is registered as `trend` (-> TREND, counted).
   - MEC keeps SPECLIQ's `DESKAUD` (-> FORECAST) and OVL keeps EDGE20's `TRISK` (-> TREND_OVERLAY). Both were checked with `ledger.family_of` on origin's trials.yaml.
   - Counts at 2027-01-02: FORECAST 1,767, TREND 2,047, TREND_OVERLAY 175, PROGRAM 14,122.
3. **Power is read on the real-statistic families.**
   - The ideation's 'min over families' includes the coin / day bootstraps, whose weighted duplicates inflate se by about 20 %. That minimum is reported as a floor.
   - The realistic figure is the average of the two whole-block skews, which is the registered real-noise family.

## 4. IP-1 power (planted effects; lines as registered)

| id | effect | pooled IS: block families (min over families) | era clause holds | x DCHK22 0.5 | HO |
|---|---|---|---|---|---|
| MEC | -0.20 R | 0.15 (0.00) | 0.97 | **0.07** | 0.06 |
| MEC | -0.37 R (ideation's shrunk gap) | 0.39 (0.04) | 0.99 | **0.19** | 0.08 |
| MEC | -0.40 R | 0.45 (0.07) | 0.99 | **0.22** | 0.09 |
| DIR | +0.10 R | 0.03-0.17 | 0.96 | 0.01 | 0.02 |
| DIR | +0.20 R | 0.20-0.37 | 0.99 | **0.10** | 0.02 |
| OVL | +0.2 R per long-book trade | 0.17 | - | 0.09 | 0.01 |
| OVL | +0.4 R per long-book trade | 0.25 | - | 0.13 | 0.01 |

- The ideation's realistic power for MEC was 0.35. The premise gives about 0.19 at the shrunk gap, because the pooled CR1 se is 0.20 R, not 0.17.
- At a SPECLIQ-sized gap (-0.55 R), power is higher. The registered read is expected to be inconclusive unless the bn gap is at least about as large as Bybit's.
- Every HO power is below 0.5, so **IP-1 adds three later reads**: MEC-SPECA-SIDEH-BN-L, DIR-SPECA-RESID-BN-L and OVL-SPECA-LONGONLY-BN-L.
  - They use spec A's 2027 H1 entries on the lake's Bybit universe-L bars: `edge19.later.bybit_stream` as of 2027-09-07, walked from 2026-09-01.
  - They are read on or after 2027-09-14.
  - Lines are recomputed on the window with the same families.
  - They are not blocked: the lake's Bybit bars accrue passively.

**Book counts (no R).**
- IS: 1,819 candidates (862 long). The two-sided book admits 342, of which 170 are long. The long-only book admits 215, 104 of them trades the two-sided book did not take.
- HO: 137 candidates. The two-sided book admits 31 and the long-only book 18.
- The clause is the live sector clause (`edge20.book.Classes('sector')`, btc_beta fail-closed).

## 5. Caveats

- The stream is shared with CHMOM, SPECQ and LEADS, so their ids are not independent.
- Universe L has 20 coins and the basket 15-18 constituents. A basket built from the same coins carries their own noise, and leave-one-out removes only the traded coin.
- **One venue, one cost model.** bn1h is survivor-selected (STOPBN's caveat: TRX, ATOM and ETC are absent).
- **Seen before writing (disclosed).** The raw side split on bn (WS16: longs +0.64 vs shorts +0.05 IS), SPECLIQ's hedged Bybit split, EDGE20's per-era means, DRVEXT's shorts' R72 and this premise's counts, lines and powers. No hedged bn split was computed.
- The smoke of run.py ran on a scrambled stream (net R and every hR replaced by t(3) noise) and printed key names only.
