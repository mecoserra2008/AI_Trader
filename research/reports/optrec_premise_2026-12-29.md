# OPTREC premise D-OPTREC-P: svix_fwd's input and the GX settlement record (2026-12-29)

**Provenance.**
- Charter v3 PS-1, committed alone before registration. It covers counts and mechanics only.
- Code: `src/ai_trader/research/optrec/`:
  - `premise`: this step;
  - `svixin`: the AUD-SVIX-INPUT arms and read;
  - `gx7`: the REP-GX7-F read;
  - `record`: the future result rows.

  All of it is frozen with the registration that follows.
- Tests: `tests/test_optrec.py` (13, offline, pass).
- Outputs: `data/research/optrec/premise_*.json` (git-ignored). `premise_D-OPTREC-P.json` holds `all_passed: true`, which both reads require (RB-1).
- Every job ran through the governor: light slot, `--mb 300`, 1 thread. The premise ran as separate stage jobs so that each fits the cap.
- Read-only on `data/research/deribit_rec`, `data/research/svix/forward`, `data/research/gx/raw` and `logs/`. No recorder, loop or process was touched.

**Not computed:** any quote-side IV, z or fire flag; any agreement between the print and quote arms; any delivery-minus-index deviation.

**Disclosed:** a schema dump while reading the GX tables printed one old delivery price (the 12-17 expiry) and one index row. No deviation was formed from them, and 12-17 is not in the forward sample.

## (a) Comparator (11 / 11 confirmed at origin)

**svix_fwd** (H-SVIX-F1, `svix/forward.py`):
- `:3-9`: decides at D 08:00 from prints known by 08:00:05.
- `:63-77`: drops block and combo prints.
- `:91-135`: fires iff z = |iv_mark - iv_svi| x vega / (2 h0) >= 1.
- The surface comes from `svix/signals.py:55-70` `hour_rows`. Per instrument, it takes the **mark and index at the instrument's last hour-07 print**, so a cell's input can be up to an hour old.
- `optw2/surface.py:100-114` builds the parity forward from those marks; `:117-160` applies the usable rule.

**GX recorder** (`crates/at-gx/src/lib.rs`):
- `:998-1015`: fetches each expiry's delivery price after 08:00.
- `:833`: does so only for expiries it saw while running.

**H-GX-7's index window** (`scripts/gx_facts.py:127-128`): 1m index-price closes with t in [E - 30 min, E).

H-GX-7 and H-SVIX-F1 are registered as cited.

## (b) svix_fwd's decision replayed on its recorded days (exact)

| coin-day | cells | svix_fwd fires | replay fires | status |
|---|---|---|---|---|
| BTC 12-28 | 82 (= ledger n_rows) | 1 | 1, same instrument, side and z (dz 0) | open / open |
| ETH 12-28 | 43 | 0 | 0 | — |
| BTC 12-29 | 46 | 0 | 0 | — |
| ETH 12-29 | 28 | 0 | 0 | — |

The replay uses svix_fwd's own functions: `rec_ticks` rule, `hour_rows`, `snapshot`, `warm_fits` on svix_fwd's fits directory, `fit_expiry`, `model_iv_svi`, `half_vec`, and `forward._entry` on the 08:01-08:03 rows.

`forward.decide` itself is not called. Its DuckDB reads scan every hour file of the day and exceed the 300 MB cap (svix_fwd runs at 500 MB). The arms therefore read only the hour files that can hold the window:
- `svixin.rec_ticks_light` reads prints;
- `svixin._rec_window` reads tob and fwd rows, under the same point-in-time rules.

**Reader proxy (PS-1 b).** On all 10 recorder coin-days, 12-25 .. 12-29, the light reader's hour rows equal `forward.rec_ticks`' exactly in every decision input: instrument, expiry, strike, cp, n, last_mark, last_index, last_ts and hour.

*Rule change, disclosed.* The first form of the check demanded exact equality of all columns and failed on BTC 12-25 and 12-27. The only difference was vwap, with a relative difference of 1.5-1.9e-16: one ulp, from a different float summation order. vwap feeds only `iv_vwap`, never the decision. The registered proxy rule is: decision inputs exact, other columns within 1e-12 relative.

## (c) Recorder coverage

**deribit_rec:**
- Hour files 07 and 08 are present for both coins on all five days.
- 12-25 starts at 01:37; 12-29 is partial at the read.
- One ETH websocket drop overlaps 07:00-08:05: 12-29 07:01:40-07:01:42, 1.9 s, with a trade backfill.
- status.json at 18:37 UTC: free 31.86 GB, floor 20 GB, retention 60 days, 41.7 MB per day, writing.
- D-OPT-1 (DCHK9) projects the floor around 01-01..01-11 at today's disk path.

**GX ref:** one hour-07 file on each of 12-06..12-17; none on 12-18 (the recorder had stopped) or 12-29 (restarted at 11:09).

## (d) Quote availability at the decision time

Counts on the print-side cells, 12-25 .. 12-29: 431 cells, 7 print fires.

| quote row | two-sided cells | two-sided print fires |
|---|---|---|
| the 08:00:00 snapshot | 350 / 431 (81.2 %); ETH 12-29 3 / 28 | 6 / 7 |
| **latest two-sided of 07:59:00 and 08:00:00 (registered)** | **427 / 431 (99.1 %)** | **7 / 7** |

The 08:00:00 snapshot coincides with Deribit's 08:00 expiry, and many books are one-sided in it. Both snapshots are known by 08:00:05. The rule was chosen on these availability counts only. Every cell expiry has a recorder per-expiry forward at 08:00, which the VAR arm needs.

## (e) Pilot counts (print side only) and the metric-sanity finding

| coin-day | cells | print fires |
|---|---|---|
| BTC 12-25 | 101 | 0 |
| ETH 12-25 | 28 | 0 |
| BTC 12-26 | 47 | 0 |
| ETH 12-26 | 16 | 4 |
| BTC 12-27 | 27 | 0 |
| ETH 12-27 | 13 | 2 |
| BTC 12-28 | 82 | 1 |
| ETH 12-28 | 43 | 0 |
| BTC 12-29 | 46 | 0 |
| ETH 12-29 | 28 | 0 |

Days 12-25..12-27 precede svix_fwd's start. They were replayed with no forward fits, so they warm-start from the SVIX fits only.

**Premise failure: the ideation's metric is mechanical.**
- The ideation's claim was agreement on at least 80 % of all (coin, day, strike) cells, with lb > 0.7.
- The print fire rate is 7 / 431 = 1.6 %. At an equal quote fire rate, agreement over all cells can be no lower than 1 - 2 x 0.016 = **0.968**, so the claim would pass even if the two arms never fired on the same cell.
- **Re-specified:** P = the share of print-fired, quoted cells that the quote rule also fires, with the same side q. This is the decision-relevant share: every svix_fwd trade is a print-fired cell.
  - H0: P <= 0.5.
  - **Supports** iff the gate holds, the one-sided 95 % Clopper-Pearson lower bound on the day-cluster effective n exceeds 0.5, the point is >= 0.7, and the exact one-sided binomial p < 0.05.
  - **Contradicts** iff the upper bound < 0.5.
- The ideation's all-cell agreement is reported beside it, with its marginal floor. Kappa, recall and the VAR forward arm are reported too.

**Power.**
- Print fires run at 0.7 per coin-day, and 100 % of fired cells are two-sided under the registered rule. The first 30 decision days (12-28 .. 2027-01-26) should give about **42 fired, quoted cells**.
- Pass power by simulation: **0.50 at P = 0.7**, 0.94 at 0.8, 0.09 at 0.6.
- The halves (days 1-15 / 16-30) would hold about 21 each, so they are descriptive and the verdict is pooled.
- IP-1 applies (power below 0.5 at P = 0.7): later read AUD-SVIX-INPUT-L on decision days 2027-01-27 .. 03-12 (about 63 cells; 0.47 / 0.97 at 0.7 / 0.8).
- Gates: 12 fired, quoted cells on >= 6 days, and >= 15 decision days. A deribit_rec disk stop (D-OPT-1) can push the first read under the decision-day gate.

**GX counts.**
- The 12 expiries recorded before the restart (12-06 .. 12-17) all have a recorder delivery price and all 30 index minutes 07:30..07:59 covered by the registered rule: the last ref XAUTUSDT index observation in each minute falls at or after second 45. They are not in the read.
- No new expiry has been recorded yet. The 12-29 expiry fell before the 11:09 restart, so the first possible expiry is 12-30 08:00.
- Qualifying ran at 12 / 12 per running day. Forty qualifying expiries would arrive about 2027-02-07 if the recorder runs without a stop. At D-DISK-1's stop dates (01-01..01-11), only about 2-12 arrive before the stop. That is the user's decision 12g, with data gaps 1-2.

## (f) Point in time

- On every pilot coin-day, the latest quote row used has snap_ts <= D 08:00:05.
- Every print row lies in [07:00, 08:00).
- Prints are admitted iff max(event_ts, recv_ts) <= 08:00:05, as in `deribit_rec.read_trades`.

## Consequences for the registration

- **AUD-SVIX-INPUT:** the re-specified P, the 07:59 / 08:00 latest-two-sided quote rule, the gates above, read on 2027-01-27 (run by 02-25, before the 60-day retention prunes 12-28), and the IP-1 later read on 2027-03-14 (run by 03-27).
- **REP-GX7-F:** expiries from 12-30 that qualify; read at the 40th, or on 2027-03-02 with a gate of 20. Void if the user stops the GX recorder.
