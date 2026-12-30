# FUTCARRY premise D-FUTCARRY-P, with the exact check D-CME-ROLL (IDEATION-17 2026-12-30f programme 8, charter v4)

**Status.** Premise only, committed alone before registration. No statistic of a MEC-CMEPERP-CARRY target was computed: no mean of the change in ln(F / P), of the carry difference c or of the basis on the registered panel. Code `src/ai_trader/research/futcarry/` (common, data, roll, premise, run, neff, later; frozen at this commit), tests `tests/test_futcarry.py` (10, offline, pass), outputs `data/research/futcarry/premise*.json` (under 0.1 MB). Every job ran under the governor (light slot, `--mb 800`, 1 thread). **21 / 21 checks pass**; 8 input sha256 pins and 33 function pins sit in premise.json.

**Ids.** MEC-CMEPERP-CARRY (primary, mechanical), D-CME-ROLL and D-FUT-NEFF (exact checks, descriptive), the IP-1 later read MEC-CMEPERP-CARRY-L, and this premise D-FUTCARRY-P (descriptive). Family DESKAUD, which origin's `research/ledger/trials.yaml` maps to FORECAST (`ledger.family_of`).

**A cost measurement, not a carry strategy.** META's exhausted list closes carry / basis against cash as a strategy (PAYSCAN, XFUND, CARRYX). MEC-CMEPERP-CARRY asks a different question: a server-package trend sleeve that is long BTC can hold that exposure through the CME front month or through the Bybit perp, and the two venues charge different holding costs (the CME basis rolls down; the perp charges funding). The answer prices one venue against the other for the same directional position. Nothing is long one venue and short the other, nothing is sized on the basis, and no verdict can produce a trade. The long-perp / short-CME pair was measured once as information by XFUND (D-XFUND-4(iii)) and is not re-tested.

## 1. Data inventory: what CME BTC data is on disk

| file | rows | span | what it is |
|---|---|---|---|
| data/research/cotx/raw/BTC_F.parquet | 2,268 | 2017-12-18 .. 2026-12-22 | yfinance BTC=F, the continuous CME front month, daily OHLCV (the registered source) |
| data/research/trendsr/forward/raw/BTC_F.parquet | 2,272 | 2017-12-18 .. 2026-12-29 | the same series, refreshed daily by the trendsr_fwd loop (the later read's source) |
| data/research/xfund/cme_obs_BTC.parquet | 1,640 | 2017-12-18 .. 2026-12-16 | XFUND's observations derived from the cotx file |
| trendsr ETH_F (forward / raw) | 1,484 / 1,480 | 2021-02-05 .. | ETH=F (not used) |

- **Absent:** settlements by contract month (no expiry column anywhere), open interest or volume by contract, intraday CME bars, the micro contract, CF Benchmarks BRR fixings. STRANGE1 and XFUND recorded the same gap (a paid, user-led download; IDEATION-17 data gap 8). So the futures panel has no BTC term structure either.
- **What the continuous series is (D-CME-ROLL, below):** its close is the 15:00 CT daily settlement; on every row except the last trading day it is the front contract; on the last trading day the row's close is the expiring contract's final settlement (16:00 London), not a 15:00 CT price.
- **Consequence.** The holding cost of the CME leg can be measured honestly on the continuous proxy over non-roll intervals (consecutive valid rows of one contract), because the contract identity of every other row is known. What cannot be measured: the roll itself (the jump between contracts, the transaction cost of rolling, the second month's basis). No data-failed rule is needed for the primary; the roll cost stays a data gap.

## 2. D-CME-ROLL (exact check; dispersions and standardised jumps only)

- **Settle minute.** 61 CT minutes (12:00 .. 17:00, every 5 min) were tried on Bybit BTCUSDT 5m LAST closes, 2020-04 .. 2026-09-27, over 543 consecutive valid row pairs at least 7 trading rows from any last trading day. The robust sd (1.4826 x MAD) of dx = d ln(F / P) is **17.6 bp at 15:00 CT**, against 27.3 at 14:55, 32.9 at 15:05, 70.1 at 14:00 and 73.3 at 16:00 (ratio of the second best to the best 1.55). The yfinance close is the CME daily settlement (14:59-15:00 CT).
- **1h = 5m at 15:00 CT.** The Bybit 1h bar closing at 15:00 CT equals the 5m close on 1,629 of 1,633 rows (4 lake revisions in 2021, under 0.05 %). The registered panel uses the 1h bars (from 2020-03-25 to today), so the holdout runs to 2026-12-22 instead of the ideation's 2026-09-27 (where the 5m bars end); 5m is an arm.
- **Roll row.** dx standardised by its away-from-expiry robust sd (16.7 bp) at trading-row offsets k around each CME last trading day (k = 0 on the last trading day's row), 80 months with a perp price:

  | k | -6 .. -1 | 0 | +1 | +2 .. +4 |
  |---|---|---|---|---|
  | median abs z | 0.51-0.76 | **4.39** | **5.25** | 0.71-0.91 |
  | share abs z > 4 | 0-2.5 % | 55 % | 62 % | 0-3.8 % |
  | share positive | 35-46 % | 49 % | 62 % | 34-43 % |

  Of 65 months whose largest jump exceeds 4 sd, 62 have it at k = 0 or +1. At k = 0 the jump has a random sign: the row's close is the final settlement at 16:00 London, five hours before the perp's 15:00 CT price. At k = +1 it is mostly positive: the next contract's basis. The three exceptions are 2020-03-27 (k = +4, before E1), 2022-06-24 (k = +4, 4.2 sd) and 2024-12-27 (k = -1, 11.2 sd: the 2024-12-24 early close, whose 12:15 CT settlement gives +10.3 sd and then -11.2 sd; a single mis-timed row cancels in a ratio of sums because consecutive changes telescope within a contract).
- **Registered rule.** A row is valid iff the perp bar exists, volume > 0, it is not a repeat row, |ln(F / P)| <= 10 %, it is **not a CME last trading day**, and it is **not the file's last row** (2026-12-22: volume 1,891, an intraday snapshot fetched before the settlement). Rows before the last trading day belong to the expiring contract and rows after it to the next, so every interval across a roll is dropped. The 19 rows whose close lies outside [low, high] (all 2026-11-09 .. 12-21) are **kept**: their high / low are wrong but their close tracks the perp (median |dx| / rsd 0.42 against 0.34 on the other holdout rows). Dropping them is an arm.
- **QA counts.** Zero-volume rows: 3 (2018), 6 (2025). Repeat rows: 0. Same volume as the previous row: 6. Weekend rows: 0. Row gaps: 1,774 x 1 day, 409 x 3, 61 x 4, 23 x 2.

## 3. Counts (registered panel)

| segment | rows | valid | intervals | days | months (clusters) | contracts | Bybit funding prints |
|---|---|---|---|---|---|---|---|
| E1 2020-04-01 .. 2022-12 (llm_in_sample) | 694 | 661 | 629 | 869 | 33 | 33 | 2,607 |
| E2 2023-01 .. 2025-06 (llm_in_sample) | 626 | 594 | 561 | 779 | 30 | 30 | 2,337 |
| GAP 2025-07 .. 2026-06 (reported) | 252 | 237 | 224 | 308 | 12 | 13 | 924 |
| HO 2026-07-01 .. 12-22 (clean_holdout) | 122 | 116 | 111 | 153 | 6 | 6 | 459 |

Every interval holds at least one funding settlement. Exclusions: 108 last-trading-day rows, 9 zero-volume rows, 1 last row, 569 rows before the perp starts (2020-03-25), 0 bad prints. Deribit BTC-PERPETUAL hourly funding (arm): 66,453 prints from 2019-06-01.

## 4. RB-1 reproductions (all exact)

| comparator | expected | reproduced |
|---|---|---|
| Ideation pilot: BTC_F rows, zero-volume days by year, Bybit BTCUSDT funding prints | 2,268; 3 (2018) / 6 (2025); 7,459 | 2,268; 3 / 6; 7,459 raw rows (7,411 after de-duplication by settlement time) |
| **XFUND D-XFUND-4 (CME-PERP-BTC row)**, re-run with xfund.cme at its own as-of; observations equal the stored 1,640 rows | basis over the perp 7.485 / 3.968 %/yr; realised perp funding to expiry 13.039 / 4.657 %/yr (IS / HO) | identical to every digit (max difference 0.0) |
| V1CCOST AUD-ER-FUND: mean funding paid per WS16 trade, from er_fund.parquet | 0.0504 R (4,597) / 0.0185 R (344) | 0.05043 / 0.01853 |
| DBTFUND / FUNDDECAY: Deribit BTC 8h funding grid (dbtfund.common.build_f8 at its cut) | 8,305 points, last 2026-12-29 16:00 | 8,305, 2026-12-29T16:00Z |
| D-BOOKX-FAM (ideation14.book helpers on the BOOKX streams; the stored file untouched) | participation ratio 51.524, entropy N 99.233, ONC 56 | 51.524, 99.233, 56; this programme's eig_neff copy equal |
| TRENDSR V0: per-instrument P&L / prior NAV sums to V0 | 1e-17 | 1.0e-17 on 5,677 sessions |

**What the XFUND reproduction means for the primary (disclosed before registration).** XFUND's lock-to-expiry design already measured the same economic quantity, pooled: holding long BTC through the CME front month cost the basis over the perp (7.49 %/yr IS, 3.97 HO) while the long perp paid 13.04 / 4.66 %/yr of funding to the same expiries. In that design the CME leg was **cheaper by about 5.6 %/yr IS and 0.7 %/yr HO**. IDEATION-17 listed XFUND as the closest id but its claim points the other way (the CME costs more by over 2 %/yr). The primary keeps the ideation's direction (TW-1: no claim is turned to fit a seen number), its per-era daily design was not seen, and its pooled sign was. So the analyst prior is restated: **0.45 -> 0.05, prior = min(0.05 / 1.5, 0.26) = 0.033**. The historical rows are a re-measurement on a different estimator, not independent evidence; the clean read is MEC-CMEPERP-CARRY-L.

## 5. PS-1(d) null simulations

- **Exact convergence through the registered code.** On the real dates, contracts, validity mask and Bybit funding, a CME path that converges exactly to the realised funding (ln(F / P) at t = the funding a long pays from t to the contract's final settlement) gives a carry of **0 to machine precision in every segment** (largest |value| 9e-19). Adding a constant wedge of 4 %/yr to the basis returns 0.0400000 in every segment.
- **Simulated carry on the real interval design.** c = (delta + w_month) x e / 365 - (eps_i - eps_{i-1}): AR(1) tracking noise within each contract with sd(d eps) = 16.7 bp (D-CME-ROLL's dispersion), phi 0 or 0.8; a month-level wedge w with sd 0 or the segment's monthly sd of annualised Bybit funding (**E1 33.8 %/yr, E2 7.2, GAP 3.2, HO 1.0**: a basis that tracks funding only up to a monthly wedge as large as funding's own swings). 400 simulations per cell.
- **Amendment before registration (TW-1: no outcome used).** With the month-cluster bootstrap alone, false rates at delta 0 were 6-7 % (pass) and up to 10 % (holdout contradiction, 6 clusters). The registered cell therefore also requires the CR1 t(G - 1) 90 % interval: **pass iff mean > 2 %/yr and both lower bounds > 0; contradict iff both upper bounds < 0.** False pass is then at most 5.0 % in every cell (joint IS at most 0.2 %), false contradiction 2-7 % per era.
- **Power (IP-1, pre-stated case: phi 0.8, wedge sd = monthly funding sd; effect 4 %/yr):**

  | P(pass) | delta 0 | 2 %/yr | **4 %/yr** | 6 %/yr |
  |---|---|---|---|---|
  | E1 | 0.050 | 0.080 | 0.185 | 0.275 |
  | E2 | 0.037 | 0.338 | 0.748 | 0.970 |
  | joint IS | 0.002 | 0.027 | **0.138** (ideation 0.40) | 0.267 |
  | HO | 0.025 | 0.205 | **0.435** | 0.743 |

  Without the wedge the joint IS power is 0.97-1.00 at 4 %/yr: the noise in the CME leg telescopes, so what limits E1 is how far the basis strays from funding month by month in 2020-22. **HO power 0.435 < 0.5, so MEC-CMEPERP-CARRY-L is registered** (calendar 2027; on a one-year design power 0.46-0.77 at 4 %/yr, false pass 3-5 %).

## 6. D-FUT-NEFF design (run after registration)

| units | N1 2005-2012 | N2 2013-2025H1 | NGAP 2025H2-26H1 | NHO 2026-07 .. 12-22 |
|---|---|---|---|---|
| instrument P&L streams (TRENDSR V0) | 40 / 418 weeks | 45 / 653 | 45 / 53 | 46 / 26 |
| vol-scaled instrument returns | 43 | 46 | 46 | 46 |
| class P&Ls | 6 | 7 | 7 | 7 |
| iid ceiling of the participation ratio (instrument streams) | 36.6 | 42.2 | 24.4 | 16.4 |

- The ideation's 2000-2012 era starts in 2005 here: the sleeve's first position is in 2005.
- VIX term-structure state (VIX / VIX3M > 1 at the previous close, from 2006-07-18): backwardation on 306 of 1,626 N1 days, 234 of 3,142 N2 days, 13 of 251 NGAP days and 10 of 122 NHO days. The holdout state split is too thin for a matrix and is reported as counts only.

## 7. Seen before writing (disclosed)

- Every number in the XFUND, PAYSCAN, CARRYX, STRANGE1, POSFAC, DBTFUND, V1CCOST, FUNDDECAY, FUNDTOT, FUTPANEL, TRENDHS, BOOKX and IDEATION-14 (D-BOOKX-FAM) reports, in particular XFUND's CME-vs-perp numbers above.
- During this premise:
  - D-CME-ROLL's dispersions and standardised jumps, including their shares of positive signs (35-46 % before the last trading day: the basis mostly rolls down);
  - the standardised dx, F, P and flags of the rows around 2020-03-27, 2022-06-24, 2024-12-24 .. 27, 2026-11-16 .. 12-22, and of the six largest away-from-expiry jumps (2022-11-09 .. 14, the FTX days; 2022-11-30; 2024-12-24);
  - the monthly funding dispersion per segment, and the simulation results.
- Not computed: the mean of c, of dx or of the basis on the registered panel, per era or pooled.

## 8. What was not done

- Nothing was downloaded. Nothing was written to the lake, config/, crates/, the engine, desk loops or any process.
- The option history was not opened.
