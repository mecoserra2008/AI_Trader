# COSTSESS premise D-COSTSESS-P (2026-12-29)

Charter v3 PS-1 / RB-1 step for programme COSTSESS (IDEATION-11, `research/ideation/2026-12-29k_candidates.md` sections 6.7 and 6.13, launch table section 8, item 4; both candidates re-screened from round 6, `2026-12-29f_candidates.md`). It was run and committed before the registration. It covers reproductions, comparators, posting times, session definitions, counts, metric sanity and pilots. **No statistic on a COSTSESS target was computed or printed:** no cross-session rank of per-symbol cost, no peg fill or cost at any anchor other than the 4h close.

Code: `src/ai_trader/research/costsess/` (common, premise, sess, pegt; frozen here). Tests: `tests/test_costsess.py` (10, offline, pass). Every job ran under the governor (`--mb 800 --slots light --threads 1 --name costsess`). Inputs are read-only: COSTAUD's per-decision files (`data/research/costaud/meas/full`), its 3 s cache (`data/research/costaud/c3`, outside the lake), COSTTRT's unit tables, the session journal (`data/sessions/S2026*`, timestamps only), MICRO's instruments history. No flow_3s or lake read, nothing downloaded. Output: `data/research/costsess/premise.json` (sha256 d015587801b2951f...), `all_pass: true`; every test run refuses to start without it (`common.gate`).

## RB-1: the parents' published numbers, re-read and rebuilt

| check | rebuilt | published | pass |
|---|---|---|---|
| COSTAUD taker tiers (crypto): N / mean / median | liquid 16,348 / 0.3607 / 0.1107; mid 47,042 / 1.4592 / 1.1943; illiquid 121,445 / 2.9063 / 1.8993 | stats_results.json, the same to 1e-9 | yes |
| COSTAUD peg tiers (15-min grid): N / mean cost / 15-min fill | 32,495 / 1.7547 / 0.99997; 93,612 / 3.3184 / 0.9837; 241,650 / 4.1680 / 0.9469 | the same | yes |
| COSTAUD TradFi taker by session: N / symbols / mean / median | us_cash 15,672 / 37 / 6.370 / 1.486; extended 25,717 / 37 / 9.555 / 1.376; closed_weekday 36,876 / 37 / 12.299 / 1.316; weekend 42,503 / 37 / 10.220 / 1.170 | the same | yes |
| H-TRT-PEG (costaud.stats.trtpeg on peg4h) | 67 coins, rho 0.845348 (exact); p10 0.765 | 0.845348; p10 0.767 | yes (p10 within 0.01, see mistakes) |
| COSTTRT unit tables rebuilt from COSTAUD's files | crypto 184,987 rows, TradFi 122,347 rows; same keys, slip and session equal (diff 0) | data/research/costtrt/taker.parquet, tf.parquet | yes |
| H-TRT-TAKSLIP / H-TRT-TFSLIP month-to-month rho | 0.967324 (60 units) / 0.985538 (37) | the same | yes |
| COSTAUD's peg rows at the 4h close rebuilt from c3 with `costaud.measure.peg_rows` (the AUD-PEGT simulator at offset 0), 23 Universe L coins | 9,956 rows (430-436 per coin); i, side, filled, w, cov, slip_fill, chase, cost, mark5, t all equal (max diff 0) | peg4h/<coin>.parquet | yes |

## Comparators (PS-1 (a))

- `config/fees.yaml` `symbols: {}`: no symbol override exists. `crates/at-risk/src/fees.rs` (lines 86-105: `class_of`, `rates`) keys a rate on the class or the symbol, with **no session term**. COST-SESS decides whether the per-symbol override table (queue 5) needs a session column.
- Peg: risk.yaml `live_small.entry` PostOnly, `window_min` 15, `slip_bps` 1.3; `paper_entry` pegged_limit, 1.3 bp, 15 min. `agent/trend_sleeves.py:394-395` anchors the stream peg window at the 4h close (`t0 = close`, `t1 = t0 + PEG_WINDOW_MIN`), with a 1 bp through rule (`PEG_THROUGH_BPS`). AUD-PEGT keeps COSTAUD's peg definition (strictly through the limit), as the ideation states.
- Universe L: the 23 coins of `trend_sleeves.UNIVERSE_L`; harness slots `decision.SLOT_HOURS` = 0, 4, 8, 12, 16, 20 UTC.

## Posting times (PS-1 (c)) and a premise correction

- **D-PKT-2's "recorded slot times" are session counts, not times.** `data/research/dchk5/D-PKT-2.json` field `recorded_slot_hours` is {0: 38, 4: 33, 8: 33, 12: 26, 16: 29, 20: 30}: the number of non-test sessions per slot hour (189 sessions; 191 today). Rounds 6 and 11 read them as posting times ("0h38, 4h33, ..."). The real lags come from the session journal.
- Real lags from the 4h slot, over the 179 AI sessions usable as anchors (session.json with book_run `ai`, not a pipeline test or dry run, `submitted.json` decided_at present, slot inside COSTAUD's window and the 15-minute window ending before 2026-12-29; excluded: 2 without session.json, 2 tests, 7 without decided_at, 6 outside the window; no duplicate slot):

| anchor | median | p10 | p90 | max | share in 9-39 min |
|---|---|---|---|---|---|
| as_of (packet prepared) | 9.2 min | 8.8 | 10.9 | 216 | 69 % |
| decided_at (intents handed over; the registered posting time) | 13.2 min | 10.8 | 23.6 | 222 | 97 % |

  Harness medians: v1 14.6 (29 sessions), v2 12.9 (135), v5 12.3 (10). Four sessions post more than 40 minutes late (S20261114-1136 222 min, S20261209-0044 54, S20261211-1631 44, S20261208-2040 43). The newest session (S20261229-2000, after the window) prepared at +0.9 min; it is outside the sample. The paper book fills at the next 1h open (+60 min; PKTAUD), a descriptive arm.
- Anchors by part: 40 sessions in Part A (from 2026-11-14 08:00), 139 in Part B (to 2026-12-28 20:00).

## Session definitions (PS-1 (c))

- TradFi: `costaud.premise.session_of` (the function COSTAUD's TradFi tables use) on 10 known timestamps (the live TSLA stop at 06:46 ET = extended; Thanksgiving = closed_weekday; Black Friday 14:00 ET after the 13:00 early close = extended; Christmas Eve 12:30 ET = us_cash; Friday 17:30 ET = weekend; 09:29 / 09:30 ET on 11-09 = extended / us_cash): all as expected, and equal to TFRISK's `session_of` (full 2026 NYSE tables) on all 10 and on all 122,347 TradFi decision times (agreement 1.0). Cash = us_cash; off-hours = extended, closed_weekday, weekend; arm: closed hours only (closed_weekday, weekend).
- Crypto: Asia = UTC [00, 08), US = UTC [13, 21), by the decision time (the 15-minute candle close); boundary checks pass.

## Counts (no outcome)

**COST-SESS** (units with at least MIN decisions with a finite slip in both sessions of a part):

| arm | MIN | Part A units | Part B units | decisions A (s1 / s2) | decisions B (s1 / s2) |
|---|---|---|---|---|---|
| crypto symbol-tiers, Asia vs US | 100 | 31 (Asia 52, US 33) | 120 | 11,999 / 7,363 | 52,266 / 52,745 |
| TradFi, cash vs off-hours | 100 | **0** | 36 | 2,285 / 36,050 | 13,387 / 69,046 |
| TradFi, cash vs off-hours | 30 | 37 | 36 | 2,285 / 36,050 | 13,387 / 69,046 |
| TradFi, cash vs closed hours | 30 | 37 | 36 | 2,285 / 30,494 | 13,387 / 48,885 |

- November has 6 cash days with TradFi data (56-63 cash decisions per perp) and 9 tiered crypto days. The round-6 minimum of 100 per session-part leaves **no** TradFi perp in Part A, so the TradFi minimum is set to **30** (COSTTRT's per-session minimum), by a rule fixed in code before any rank was computed (100 if Part A keeps at least 30 perps at 100, else 30). The MIN 100 version is reported as an arm (Part B only can run).

**AUD-PEGT** (Universe L pairs with the anchor valid, i.e. a usable decision candle, window coverage >= 80 % and a tick, and both sides costed at the close):

| anchor | Part A pairs / closes | Part B pairs / closes |
|---|---|---|
| decided_at (registered) | 814 / 36 | 3,082 / 134 |
| as_of | 837 / 37 | 3,082 / 134 |
| close + 9 min (every close) | 1,502 / 68 | 3,266 / 142 |
| close + 39 min | 1,367 / 61 | 3,266 / 142 |
| close + 60 min (paper fill) | 1,369 / 62 | 3,220 / 140 |

All 23 coins appear in every cell. These are upper bounds (the anchor's own sides may still be uncosted).

## Metric sanity (PS-1 (d))

Synthetic extremes: a perfect monotone pair gives rho 1; a constant side and an empty sample return no rho (no verdict); fill rates tied at the 1.0 ceiling rank correctly; the pigeonhole mean equals the sample mean and rejects a bar below the true mean; a single-symbol sample and an empty pair table run without error. All pass.

## Power (PS-1 (e))

- **COST-SESS** (Fisher-Hartley-Pearson SE sqrt(1.06 / (n - 3)); the rule rho >= 0.5 with a one-sided 90 % bound > 0.3): crypto 31 / 120 units, power 0.75 / 0.93 at rho 0.6, 0.94 / 1.00 at 0.7 (joint 0.94); TradFi 37 / 36, 0.79 / 0.79 at 0.6, 0.96 / 0.96 at 0.7 (joint 0.93).
- **AUD-PEGT**, pilot of the same estimator on offset-0 data only (each registered close paired with the same coin's next 4h close, both in COSTAUD's peg4h table; pigeonhole bootstrap SD, larger than the CGM SE): fill difference SE 0.0062 (A) / 0.0019 (B); cost difference SE 0.31 / 0.096 bp. Power of the one-sided test against the bar at twice the bar: fill 0.999 / 1.000; cost 0.49 / 1.000 (joint 0.49; 0.94 at three times the bar). The id passes on either component, so its power at a plausible effect is about 1; the cost component alone is thin in November. The cruder bound sqrt(2) x SE(close level), which ignores pairing, gives 0.37-0.61.
- **IP-1:** no id's stated power is below 0.5 (COST-SESS joint 0.93 at rho 0.7; AUD-PEGT 0.999 on fill), so no later read is registered. The cost component's November power (0.49) is disclosed and will be read as such.

## Seen before registering (disclosed)

- COSTAUD's per-symbol per-session TradFi means (stats_results.json `per_symbol_session`) and its statement that each perp "costs about the same at 3 am as at noon New York time" (within about 20 %); COSTTRT's TradFi session arm (within-symbol session medians differ by about 25 %, failing its 20 % rule); COSTAUD's per-UTC-hour tier means (flat). The TradFi rank answer is therefore largely known; the crypto per-symbol Asia / US ranks were never computed. Priors are capped at the trait cap anyway.
- The offset-0 Universe L peg levels at the registered closes (published per coin as peg4h): 15-minute fill 0.975 (A) / 0.969 (B), cost 2.87 / 2.10 bp at USD 100.
- The posting-lag table above and the D-PKT-2 reading.

## Mistakes and deviations

- **H-TRT-PEG p10 is not reproducible to the digit.** `costaud.stats.trtpeg` joins the A and B tables without sorting, so the bootstrap draws map to different rows in each run (0.7653, 0.7650, 0.7638 against the published 0.7673; rho is exact every time). The first premise run failed this item on a 1e-9 tolerance; the check now requires rho exact and p10 within 0.01, disclosed here.
- **Memory.** The first run (one process) peaked at 790 MB of the 800 MB cap; the second, which ran the c3 pass in child processes while the parent held the tables, hit 824 MB and failed (no output). The c3 pass now runs first, in child processes of 6 coins, before the parent loads anything. Two syntax slips in the restructure (a literal newline, an undefined name) failed at import or before writing anything.
- **The ideation's premise item "D-PKT-2's slot times"** was a misreading (counts, section above); the registration uses the journal's decided_at instead.
