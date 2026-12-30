# LATEREAD2 premise D-LATEREAD2-P (2026-12-30)

Programme 2 of IDEATION-12 (70a90e9): six later reads that must be on record before any 2027 data exists. This is the charter v3 premise step (PS-1 / RB-1). It is committed before the registration and holds reproductions, code-path checks, mechanics and pilot powers only. **No statistic was computed on any 2027 target, and no 2027 data exists.**

- **Code:** `src/ai_trader/research/lateread2/` (common, frozen, premise, later) and the frozen input `surf_params_1d.json` (sha256 `bb0a3f63a04b60a63698079a3b665acb30fcb66f9164643e486c884be3581209`: SURF's fitted 1d parameters for BTC and ETH). Tests: `tests/test_lateread2.py` (15, offline, pass).
- **Pins:** 81 sha256 values in `lateread2.later.PINS`. They cover every source a read uses: janrep's extractor, spike and session code; microrep's AS1Stream, seg_test, symday, xs reader and spot flow reader; the xvbasis legs and ctr rule; v1ccost.trait_test; costaud's builder, loader, arrays, sym_meta and peg_rows; costsess's pegt and mean_vs_bar; tfrep's ratio_cell and et_minutes; stoptape's tape_slip; SURF's origins, density, forecasts, date_avg, models and DM. Every lateread2 frozen function is pinned, and so is a hash of the decision constants. `later.py` refuses before each read date, without a passed premise (RB-1), or when a pin or the SURF parameter file has changed (`--allow-changed` reads anyway and records the change).
- **Runs:** every step ran under the governor (light slot, `--mb 1000`, 1 thread). Outputs went to `data/research/ideation12/lateread2/` (git-ignored). Read-only. Nothing live, in config or in the lake changed, and nothing was downloaded. The option history and deribit_ticks were not read: SURF reads its own stored forecasts and the lake's deribit_svi summary.

## 1. Reproductions (RB-1): 21 checks, all pass

| read | parent number reproduced (exact) | code-path check |
|---|---|---|
| MEC-RV4-LEG-L | MEC-RV4-LEG Part A 3.192 bp (90 % 2.34 .. 4.39) / Part B 2.065 bp (1.95 .. 2.18); same bootstrap p | `leg_table` rebuilt XVBASIS's leg_events from MICROREP's minutes and spikes; every leg column is identical on 18,438 events. On 2026-12-27 the January extractor equals MICROREP's minutes (15,840 rows, every column), and the spikes equal those detected on the stored minutes over the same window |
| TRT-BASISCTR-L | partial rho 0.881 (Fisher 90 % lower bound 0.797), p_perm 0.0005, 37 tokens | `basisctr_trait` on the parent's Part A / B files |
| REP-AS1-SPOT-L | REP-AS1-SPOT 0.375 / 0.415 bp (same p) | AS1Stream re-run on spot 12-26 .. 12-27: symbol-hours of 12-27 identical for hours 00-22. Hour 23's 60 / 300 s markouts need the next day, so the read runs 02-01 as a tail day |
| AUD-PEGT-L | AUD-PEGT post / asof / m9 / m39 / m60 means and p for both components, both parts (post: y_cost +0.426 / +0.465 bp, y_fill +0.015 / +0.023) | the frozen c3 builder rebuilt 2026-12-20 for BTC / LINK / HYPE, equal to COSTAUD's cache (every column, the late flag included). Peg rows at the 04:00-20:00 closes are equal to COSTAUD's peg4h. Lake instrument ticks equal MICRO's file for all 23 coins. The posting rule reproduces the parent's December posts. January has 186 closes and 186 m13 anchors |
| MEC-TFOPEN-SLIP-L | R 1.413 (lb95 1.054, ub95 1.710), p 0.029, open 6,336 / other cash 18,528 events | the 2027 event path (`tfopen_events` on MSTAPE files plus COSTAUD's class, `tfopen_label`, `tfopen_stat`) applied to the 2026 files reproduces R exactly. janrep's session map gives the same labels as tfrep's on every 2026 event |
| SURF-POOL-L | pool vs log-HAR-t 1d DM t 6.279 (IS, n 2,342) / 1.458 (HO, n 180) | `surf_frames` at SURF's read time reproduces the stored 1d forecasts (ls_MIX, ls_HAR-t, ls_RND*) and fitted parameters to 1e-9. `pool_diff` equals `surf.run.date_avg` |

## 2. Mechanics and corrections found here (before registration)

- **Spike warm-up: 24 h, not 2 h.** With 2 h of minutes before 2026-12-27, 12 of 462 spikes that day (2.6 %) differed from the continuous run, because the 60-minute separation rule chains from earlier flags. With 24 h the spikes are identical. MEC-RV4-LEG-L therefore extracts from 2026-12-31 00:00. Note for the desk: JANREP's TRT-RV4HL-L (registered 5254573) uses a 2 h warm-up, so its January spike set can differ by a few percent from a continuous run. It is a registered definition and is not changed here.
- **AUD-PEGT's fill sign.** y_fill = fill(close) - fill(anchor), so a positive value means fewer fills when posting late. The parent's post arm is +0.015 / +0.023; the ideation wrote -0.015 / -0.023.
- **SURF's DM lag.** The parent's DM uses `surf.scoring.nw_lag(n, 1)`: lag 8 at n 2,342, about 4 at n 180. The registration keeps the parent's rule in place of the ideation's "NW lag 5".
- **AS1 tail day.** The read streams spot days 2026-12-31 .. 2027-02-01 and scores January hours, so the last January hour's 60 / 300 s markouts are complete.
- **Jan-Feb 2027 trading days: 38.** NYSE is closed 01-01, 01-18 and 02-15 (janrep's table).
- **TRT-BASISCTR-L's base** is December 2026 (first-seen snapshots from 12-06). It overlaps the parent's Part B (12-18 .. 12-29); the January target is new.
- **MEC-TFOPEN-SLIP-L has no feed yet.** The January-February MSTAPE extraction (data gap 4) is the user's decision. It must write MSTAPE-format files plus COSTAUD's `cls` / `stype` to `data/research/mstape/events_2027/`. Without them the read is recorded data-failed (inconclusive, run false).
- **AUD-PEGT-L rebuilds a 23-coin c3 cache** for 2026-12-31 .. 2027-02-01 at the read (about 0.4 GB under `data/research/ideation12/lateread2/c3_jan/`). The lake copy is preferred; the archive copy is the fallback for pruned days.

## 3. Pilot powers (same estimators, scaled to the 2027 samples)

| read | pilot | projected SE | power |
|---|---|---|---|
| MEC-RV4-LEG-L | Part B bootstrap sd 0.072 bp on 198 coin-days; Part A 0.65 on 187 | 0.055 bp (B) / 0.48 bp (A) on 341 coin-days | at the parent's Part B value 2.06 bp: 0.86 (B pilot) / 0.55 (A pilot); at 2.5 bp: 1.00 / 0.85 |
| TRT-BASISCTR-L | n 37, Fisher SE sqrt(1.06 / 34) | 0.18 | rho 0.6: 0.79; 0.7: 0.96; 0.881: 1.00 |
| REP-AS1-SPOT-L | bootstrap sd 0.025 bp on 498 / 520 symbol-days | 0.022 bp on 620 | at 0.25 bp: 0.99; at the parent's 0.375 / 0.415: 1.00 |
| AUD-PEGT-L | m9 arm (every close) cost bootstrap sd 0.43 (A) / 0.24 (B) bp, fill sd 0.008 / 0.010 | cost 0.21-0.26 bp; fill 0.005-0.009 on about 4,278 pairs | the parent's +0.46 bp sits under the 0.5 bp bar: power 0.03. True 0.8 bp: 0.32-0.41; 1.0 bp: 0.62-0.77. Fill at +0.05: 0.997 |
| MEC-TFOPEN-SLIP-L | ln R bootstrap sd 0.149 over 15 open days | 0.094 over 38 days | R 1.41: 0.0001; at the bar R 2: 0.50; R 2.5: 0.99 |
| SURF-POOL-L | HO DM: mean 0.0135, n 180 | 0.0092 at about 181 origins | at the HO effect: 0.42; at the IS effect: 0.46 |

Two reads can only support if 2027 moves away from the parent's point estimate. AUD-PEGT-L needs a lag cost materially above 0.5 bp (or a fill effect of about 0.05). MEC-TFOPEN-SLIP-L needs R of 2 or more, against the parent's 1.41. Both are priced at the post hoc cap (0.03).

## 4. Feeds and the disk (D-LATE-FEEDS, 2cbfd3a)

Seven of eight feeds are live. The MSTAPE 2027 extraction is missing (user). Free disk reaches the 20 GB floor about **2027-01-13**, before every read's data end (02-01 .. 07-01). Data gap 1, the disk path, decides all six reads. flow_3s in the lake is prunable after 14 days; `data/archive/flow_3s` holds copies on the same disk, and the readers fall back to it.

## 5. What is registered next (not here)

Block LATEREAD2 (`research/hypotheses_pending/LATEREAD2.yaml`). Priors: MEC-RV4-LEG-L 0.20, TRT-BASISCTR-L 0.20, REP-AS1-SPOT-L 0.20, and **AUD-PEGT-L, MEC-TFOPEN-SLIP-L and SURF-POOL-L at the post hoc cap of 0.03**: each is a later read added after an inconclusive or post hoc result. The ledger entries go before `not_forward:`. The registration and ledger are committed before 2026-12-30 20:30 UTC, ahead of any January data.
