# FEEDQA premise D-FEEDQA-P (2026-12-30): counts, schemas, reproductions of the printed labels, null simulations and power

IDEATION-17 2026-12-30f (commit 50c62ed) programme 7, charter v4 (PS-1, PS-1(d), RB-1, IP-1). This file comes before any registration. **No statistic on a target was computed:** no agreement between the DVOL and SVI words and no R^2 of the real Fear & Greed. The joint (DVOL, SVI) word table was never formed. Only each series' own word counts and its own lag-1 persistence were read.

Code: `src/ai_trader/research/feedqa/` (common, data, premise, run, later), frozen at this commit. Tests: `tests/test_feedqa.py` (9, offline, pass). Output: `data/research/feedqa/premise.json`, 16 / 16 checks pass. Run under the governor (light slot, `--mb 800`, 1 thread), about 4 minutes.

## 1. Frozen inputs (RB-1)

Every lake read of the tests is `Lake.read_asof('alt_series', DATA_ASOF = 2026-12-30 13:00 UTC)`. The premise wrote the reads once to `data/research/feedqa/inputs/` and pinned them by sha256, so the run cannot see a row the premise did not. The lake keeps growing hourly, so pinning the lake files themselves would fail RB-1.

| extract | rows | note |
|---|---|---|
| deribit dvol_close, BTC / ETH | 101,158 | the lake holds 101,876 rows; read_asof keeps one row per key, which removes the exact duplicates |
| deribit_svi iv_atm_30 / 7 / 90, BTC / ETH | 15,336 | 5,112 days per series and coin (5,129 rows on disk) |
| alternative_me fear_greed | 3,251 | 3,265 rows on disk; the 14 extra are exact duplicates |

`data/research/cotx/raw/BTC-USD.parquet` and the daily word table `words_daily.json` are pinned too. So are 17 function sources (`function_sha256`).

## 2. Reproductions (PS-1)

- `live.players._pct` equals this module's `pct` on 250 random arrays, ties included. `players.dvol(sym, as_of, Lake())` equals `data.window_pct` on the extract at 40 random as-of times from 2021-04 to today: 40 / 40 on ts, level and percentile.
- **Printed tape cards.** Every tape.json from 2026-11-15 to today was read: 821 snapshots, 1,642 BTC / ETH rows.
  - The word is reproduced on 1,642 / 1,642 rows. The cards printed 'implied vol high' 390 times and 'implied vol low' never.
  - ts, level and percentile are reproduced on 1,628 / 1,642. The 14 others come from three stale-feed episodes: 2026-12-24 10:09-12:09 (the card kept the 08:00 bar for four hours), 2026-12-27 10:09 and 2026-12-29 16:09.
  - In each episode the lake now holds a later bar whose known_ts (bar close + 1 h + 2 s) is earlier than the snapshot. That bar was not in the lake when the card was printed, so a replay sees a row the live desk could not see. D-ALTSERIES-PIT measures how often this happens.
- **Printed Fear & Greed** (news.json): 820 / 821 reproduced. At 2026-12-18 01:09 the card printed day 12-17 (value 8). The lake's 12-18 row (value 10) claims known 01:00, but it was written after 01:09.

## 3. Counts (no target statistic)

AUD-DVOL-LABEL. Day d is read at d 08:05 UTC. The SVI row is d 08:00 (known 08:01). The DVOL row is the 07:00 bar (known 08:00:02). A day is usable when both are present.

| cell | days | usable | DVOL words high / low | SVI words high / low |
|---|---|---|---|---|
| BTC E1 2021-06-22 .. 2022 | 558 | 558 | 28 / 125 | 31 / 128 |
| BTC E2 2023-2024 | 731 | 731 | 100 / 137 | 97 / 134 |
| BTC E3 2025-2026H1 | 546 | 546 | 59 / 176 | 56 / 178 |
| BTC HO 2026-07 .. 12-30 | 183 | 183 | 32 / 23 | 32 / 23 |
| ETH E1 | 558 | 558 | 39 / 135 | 30 / 135 |
| ETH E2 | 731 | 731 | 109 / 149 | 116 / 138 |
| ETH E3 | 546 | 546 | 59 / 116 | 55 / 115 |
| ETH HO | 183 | 183 | 32 / 18 | 30 / 16 |

MEC-FNG-PRICE. F&G days with complete BTC features: 1,062 (2018-02 .. 2020), 1,095 (2021-2023), 911 (2024-2026H1) and 176 (HO, to 2026-12-22, where BTC-USD ends).

- **BTC-USD's day is the UTC day.** Its close matches the end of the same UTC day (the lake's Bybit 23:00 bar close): median |ln| 0.064 % on 2,182 days, against 1.36 % for the previous day's close. There are no calendar gaps.
- F&G of day D (stamp D 00:00, known 01:00) is therefore matched with features built from closes through the end of D - 1.

Listings for the exact checks (names and sizes only; nothing under the option folders was opened):
- The IDEATION-13 manifest lists 1,793 files and its sha256 is `ceeae401...` (matches).
- On disk: options 146, options_eth 27, tardis_deribit 82 and deribit_ticks 1,540. The manifest has 1,538 deribit_ticks files, so 2 are new since it was written.
- cotx/raw has 57 markets. The CFTC raw files hold 50,996, 14,718 and 16,587 rows.
- The family label DESKAUD maps to ledger family FORECAST (`ledger.family_of` on origin's trials.yaml).
- No FEEDQA id is in origin's registry.

## 4. PS-1(d) null simulations

**AUD-DVOL-LABEL.** The simulation applies the registered word rule (trailing 90-observation percentile, 0.90 / 0.10) to AR(1) series with the real daily persistence: phi 0.987 for ln DVOL and 0.985 for ln iv_atm_30, both BTC.
- A series against itself agrees at exactly 1.0 (min over 60 runs).
- Two independent series agree at 0.115 on average (q95 0.194): the chance level is far below H0 (0.80).
- Operating characteristic of the cell rule. A cell passes iff agreement >= 0.85 and the 20-day block-bootstrap lb95 > 0.80. It contradicts iff ub95 < 0.85. The table uses correlated AR(1) pairs at the real era lengths, 80 runs each:

| innovation corr | mean agreement | P(pass) E1 / E2 / E3 / HO | P(contradict) E1 / E2 / E3 / HO |
|---|---|---|---|
| 0.98 | 0.76 | 0.01 / 0.01 / 0.01 / 0.06 | 0.49 / 0.59 / 0.50 / 0.26 |
| 0.99 | 0.82 | 0.25 / 0.15 / 0.14 / 0.14 | 0.13 / 0.10 / 0.09 / 0.10 |
| 0.995 | 0.86 | 0.48 / 0.55 / 0.46 / 0.26 | 0.04 / 0.00 / 0.03 / 0.04 |
| 0.998 | 0.90 | 0.86 / 0.85 / 0.85 / 0.39 | 0 |
| 0.999 | 0.915 | 0.90 / 0.98 / 0.95 / 0.50 | 0 |

- At true agreement at or below H0 the false-pass rate is at most 6 %, and at most 1 % in the IS eras. False contradiction at true agreement 0.86 is at most 4 %.
- Even at innovation correlation 0.98 the two percentile words agree only 76 % of the time: the word flips near its cuts. The bootstrap rule needs no amendment.

**MEC-FNG-PRICE.** Levels regressions of persistent series give spurious R^2 (Granger-Newbold), so the null keeps the REAL BTC regressors. F&G is replaced by an independent AR(1) with F&G's own lag-1 persistence (phi 0.957, IS days), 4,000 draws per era:

| era | n | null R^2 median | q95 | q99 | false pass of the bootstrap rule (R^2 >= 0.60 and lb90 > 0.50) |
|---|---|---|---|---|---|
| E1 2018-02 .. 2020 | 1,062 | 0.058 | 0.167 | 0.235 | 0 / 100 |
| E2 2021-2023 | 1,095 | 0.063 | 0.189 | 0.253 | 0 / 100 |
| E3 2024-2026H1 | 911 | 0.072 | 0.209 | 0.287 | 0 / 100 |
| HO 2026-07 .. 12-22 | 176 | 0.387 | **0.689** | 0.763 | 3 / 100 |

**Amendment before registration.** Pass additionally requires R^2 above the era's null q95: 0.167 / 0.189 / 0.209, and 0.689 in HO. It binds only in HO, where six months of persistent data give a median spurious R^2 of 0.39.

## 5. IP-1 power (premise pilot, real designs)

- **AUD-DVOL-LABEL.** It needs all six IS cells (2 coins x 3 eras) to pass. Joint power is 0.015 at true agreement 0.86, 0.39 at 0.90 and 0.69 at 0.915. The ideation's 0.85 assumed a single cell.
  - The holdout cell has power 0.26-0.50 (< 0.5), so IP-1 applies. The later read **AUD-DVOL-LABEL-L** is registered: the same rule on 2027-01-01 .. 06-30, read on or after 2027-07-06, reader `feedqa.later` (frozen here). Its feed is passive: the live DVOL and SVI updaters, both writing today.
- **MEC-FNG-PRICE.** Power per IS era at population R^2 0.6 is 0.54 / 0.60 / 0.54 (joint 0.17), and 1.0 at 0.7. HO power is 0.64 at 0.6 and 0.90 at 0.7, so no later read is needed. The ideation's 0.85 matches a true R^2 near 0.65-0.7.

## 6. Design fixed here (TW-1; nothing tuned on outcomes)

- AUD-DVOL-LABEL eras:
  - E1 starts 2021-06-22, the first full 90-day DVOL window (DVOL starts 2021-03-24), instead of the ideation's 2021-04: in April 2021 the 'percentile' would rank against a few days of history;
  - E2 2023-2024, E3 2025-01 .. 2026-06, HO 2026-07-01 .. 12-30.
- Sampling time d 08:05 UTC. Bootstrap: 20-day moving blocks, B 10,000, seed 20261837.
- Arms (no verdict weight): iv_atm_7, iv_atm_90, Cohen's kappa, the confusion table.
- MEC-FNG-PRICE:
  - features through D - 1 (closes known when the index is computed); same-day features are an arm;
  - 30-day blocks, B 4,000, seed 20261937;
  - arms (no verdict weight): HAC (Newey-West, 30 lags) coefficients, standardised coefficients, single-regressor R^2 and the R^2 of first differences.
- Exact checks (descriptive, run after registration): D-OPTHIST-QA, D-ALTSERIES-PIT, D-COTX-QA, D-COT-ASOF, D-LATER-FEEDS, as in section 7 of the ideation. The option history is only ever opened read-only.

Nothing downloaded. No lake write, and no config, crate, storage code, engine, gate, desk loop or process was touched.
