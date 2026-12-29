# RISKTRT premise step D-RISKTRT-P and reproductions D-RISKTRT-0 (2026-12-29)

Charter v3 PS-1 and RB-1, run **before** registration. Counts, mechanics, live comparators and reproductions only. No RISKTRT target statistic was computed: no per-coin phi error ratio, no per-coin disagreement share, no per-coin guard share, no Spearman.

- Scope: the rest of programme RISKTRT (IDEATION-5 2026-12-29e section 6.4): **TRT-FPHI** (per-coin funding decay rate), **TRT-MARKGAP** (mark/last trigger disagreement trait), **TRT-FGUARD** (funding guard sensitivity per coin). The primary H-TRT-JMP2 already ran in REPL-2 (contradicts; 8b75b90 / 4c97d56).
- Code: `src/ai_trader/research/risktrt/` (common, fphi, markgap, fguard, premise, record, run). TRT-MARKGAP's units come from `repl2b.wick` (READAUD's MEC-MARK units, reproduced in D-REPL2B-0). Tests: `tests/test_risktrt.py` (7, offline, pass).
- Every job ran through the governor (light slot, 1,200 MB, 1 thread). Raw output: `data/research/risktrt/premise_<part>.json` (git-ignored). **Every check passed.**
- Nothing was downloaded. Nothing was written to config/, the lake, the funding guard, a desk loop or a crate.

## 1. Live comparators (PS-1 a)

| id | live number | reproduction |
|---|---|---|
| TRT-FPHI | `desk/xs.py` FUNDING_PHI_8H = 0.85 for every coin; decay_cost (:196) | (1) `fphi.decay24` = live decay_cost on 300 random READAUD origins with 1 / 2 / 4 / 8 h intervals: max abs diff 0. (2) The printed xs.json `decay_24h_pct` (first printed 2026-12-29 07:39) recomputed from lake funding for 84 lake-window tokens in 18 snapshots: 79 equal to the printed 4 decimals; the other 5 (all in the 08:09 snapshot) equal the state one settlement earlier, so the desk's source had not yet received the 08:00 print. The formula and the 0.85 are reproduced. |
| TRT-MARKGAP | `config/risk.yaml` live_small.stop_trigger_by MarkPrice (one trigger for every symbol) | MEC-MARK's units and published shares reproduced exactly (D-REPL2B-0: 0.058077 / 0.073888) |
| TRT-FGUARD | the tape's "funding negative" = last settled rate known at the cycle < 0 (`live/players.py` funding :67, pattern :151); H-DESK-FG1 skips non-blocked crypto shorts then | `live.players.funding` on 12 random (crypto lake perp, cycle time) pairs in 2026-07 .. 12, where the lake holds funding in the guard's 90-day read: the sign and the rate equal REPL's hourly builder (latest print with ts + 2 s <= tau) 12 / 12 |

## 2. Reproductions (D-RISKTRT-0)

- READAUD's descriptive decay-adjusted 7 d medians from its origins file: ln -0.44220 (IS, N 23,636) and -0.68869 (HO, N 7,154), i.e. 0.64 / 0.50. Exact.
- PIT: altwk funding vs lake funding `read_asof` (visible at ts + 60 s, not at ts - 1 s, same rate) 12 / 12. Lake funding known_ts - event_ts = 2,000 ms on all 9,531 December prints (the lag the guard builder uses).

## 3. Counts (no outcome)

**Universe decision (fixed here):** crypto perps only. The decay line and the guard concern crypto. TradFi perps (stock / ETF / commodity / forex / innovation in the latest lake instruments snapshot) are excluded from TRT-FPHI and TRT-FGUARD. Most TradFi funding is pinned at 0.

**TRT-FPHI** (READAUD's eligible decile-extreme origins: last != 0, no interval switch within ±7 d, every settlement present; series = lake before 2024-12-01 + altwk after):
- 36,794 eligible extreme origins in all; intervals 1 h 821, 2 h 506, 4 h 16,902, 8 h 18,565.
- IS: estimation 2021-01-01 .. 2023-12-31 (2,965 origins, 21 symbols); **20 coins with >= 20 episodes** (median 83.5); scoring 2024-01-01 .. 2026-06-30 (t + 24 h before the cutoff): 3,343 origins on 20 coins.
- HO: estimation 2024-12-01 .. 2026-06-30 (25,561 origins, 608 symbols); **408 coins with >= 20 episodes** (median 34); scoring 2026-07-01 .. 2026-12-11 (READAUD's last HO origin with a full 7 d): 5,627 origins on 338 coins.
- Metric sanity: NAE's denominator |last| x n > 0 on every eligible origin; real24 finite everywhere.

**TRT-MARKGAP** (MEC-MARK units, crypto):
- Part A = entries 2026-10-08 .. 2026-11-30, Part B = 2026-12-01 .. 2026-12-26 03:00 (the last entry with a full 72 + 4-bar path).
- 55 crypto coins in both parts, **all 55 with >= 100 units per part** (median 2,024 / 2,550). TradFi 37 coins (descriptive).

**TRT-FGUARD** (evaluation every hour + 10 minutes; outcome window 72 h):
- IS: 2021-01-01 .. 2022-12-31 vs 2023-01-01 .. 2026-06-28: **20 coins**, all with >= 100 negative-print hours in both windows (median 2,808 / 5,672).
- HO: 2024-12-01 .. 2026-06-28 vs 2026-07-01 .. 2026-12-15: 423 coins with data, **350 with >= 100 negative-print hours in both** (median 2,527 / 808).

## 4. Decisions fixed here (PS-1 d and TW-1)

- **TRT-FPHI error metric.** The ideation's "median abs log error" is undefined whenever the payer received net funding over the 24 h, or the decay prediction is <= 0. READAUD found the payer received net funding in 34-36 % of extreme origins over 7 d. The registered error is therefore NAE = |realised 24 h - decay24(phi)| / (|last| x n): the absolute error in units of the last-print 24 h run-rate. It is defined everywhere and still scale-free.
- **TRT-FPHI tuning (TW-1).** One parameter per coin, chosen on the coin's estimation window only, from the a-priori grid 0.00 .. 0.99. Eligibility needs >= 20 episodes (the TW-1 event floor). Shrinkage n / (n + 20) to 0.85 is fixed a priori. Grid-edge choices (0.00, 0.99) are a natural boundary of phi, not a tuning edge; their share is reported.
- **TRT-FPHI control.** A per-coin phi can beat 0.85 just because 0.85 is mis-set for everyone (the pattern TRT-WKND found). So the registration adds a pre-stated control: the per-coin phi against a pooled phi re-fitted on the same estimation window. "Trait" in the decision needs both.
- **TRT-FGUARD evaluation time.** hh:10 mirrors the desk cycles (hh:09 / hh:39). A print counts once ts + 2 s <= tau (the lake's known_ts lag).

## 5. Power (counts and published SEs; no pilot of a target)

- TRT-FPHI: HO 338 scoring coins, so a coin bootstrap of the median ratio is tight. IS has only 20 coins: judged power to pass is low there (the ideation's 0.5). No later read: IS cannot grow, and HO is the large segment.
- TRT-MARKGAP: 55 coins, Spearman SE about 0.1.
- TRT-FGUARD: IS 20 coins (SE about 0.2); HO 350 (SE about 0.05).

## Seen before registering (disclosed)

The counts and reproductions above. No target statistic.
