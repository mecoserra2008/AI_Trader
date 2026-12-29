# OPTREC exact checks: D-OPT-2, with D-OPT-1 and D-GX-2 from DCHK9 (2026-12-29)

**Provenance.** Block OPTREC-D registered in a5ea326 before the check ran (IDEATION-9 2026-12-29i section 7.3; launch item 7). Code `src/ai_trader/research/optrec/` (`common`, `dchecks`, `record_d`); tests `tests/test_optrec.py` (offline). Run through the governor (light slot, `--mb 300`, 1 thread). Output `data/research/optrec/D-OPT-2.json` (git-ignored). Read-only: the desk archive `research/desk/<date>/<hhmm>/news.json`, the logger's `data/research/geom/maxpain/{rows.parquet,status.json}`, and the lake's flow_1m partition dates (a 30-row lookup). The logger was not run. Nothing was fixed and nothing live changed.

**Scope.** Section 7.3 assigns three checks to OPTREC. Two of them, D-OPT-1 and D-GX-2, were already registered and recorded by DCHK9 (f0428aa; rows at 16:03 UTC). They are not registered again, as SENTAUD did with D-SENT-3. Their results are restated below, and OPTREC's premise step re-reads the recorder state without writing a new row.

## D-OPT-2: H-GEOM-7's archive coverage (new row: match)

H-GEOM-7's logger (`geom/maxpain_log.py`) measures each daily Deribit expiry E from the last archived desk snapshot whose as_of lies in [E - 25 h, E - 23 h] (`:90`). A missed window is lost. The read is on 2027-06-24 at NEED 60 valid BTC expiries (`:30-31`).

| window | currency | expiries | covered | valid |
|---|---|---|---|---|
| forward, 12-25 .. 12-29 | BTC | 5 | 5 | 4 |
| forward, 12-25 .. 12-29 | ETH | 5 | 5 | 4 |
| companion, 12-07 .. 12-29 | BTC | 23 | 16 | 13 |
| companion, 12-07 .. 12-29 | ETH | 23 | 16 | 13 |

- **Every forward expiry is covered.** The one forward expiry that is covered but not valid (E = 12-29) is a one-day lag, not a loss. The logger runs at 08:35 on day E, but lake flow_1m for day E is rolled up at E+1 08:20 by daily_ops. Its 1m-close count for [07:30, 08:00) is therefore 0 at the first run. The logger rebuilds every row daily, so E resolves at E+1 (12-28 did, at the 12-29 run).
- **All 7 uncovered companion expiries are archive gaps**, with no snapshot at all in the 2-hour window. They fall on 12-07, 12-11, 12-12, 12-15, 12-16, 12-17 and 12-20, when the desk was off or the lid was shut. None is an expiry missing from the options block.
- 12-18 and 12-19 were covered, but the lake had no BTCUSDT 1m closes in [E - 30 min, E): the collector was down.
- **Projection.** At the companion-window valid rate (13 / 23 = 0.565 per day), 4 + 176 x 0.565 gives **103 valid BTC expiries by 2027-06-24**. The forward rate gives 145. NEED is 60, and the break-even rate is 0.318 per day.
- **Result: match.** No covered expiry lacks a logger row. Lid sleep at December's pattern does not threaten H-GEOM-7's 60.

**Decides.** Nothing to change for H-GEOM-7. The desk should know that the 07:00-09:00 UTC archive window and the collector across 07:30-08:00 are what the read depends on.

## D-OPT-1 (DCHK9, f0428aa): deribit_rec retention, f6 cache, floor (gap)

- Retention 60 days and floor 20 GB are confirmed: crates/atx/src/main.rs:264-269 sets them, desk_start.sh:98 has no overrides, and the running binary's status.json reports `retention_days 60`, `min_free_gb 20.0`.
- Recorder days 12-25 .. 12-29: 5 in all datasets.
- The f6 cache is empty, correctly so: H-OPTMS-6 starts 12-30, and its first `collect` that can act is 12-31 09:40.
- **Gap.** At the disk path, deribit_rec stops on 01-01 / 01-06 / 01-11 (the registered rate, the writer sum, and the desk writers only). That leaves 7 / 12 / 17 recorder days by 01-25.
- Re-read at 18:19 UTC: free 31.9 GB, 41.7 MB per recorder day, write_enabled true. This is the same state.

## D-GX-2 (DCHK9, f0428aa): the GX restart path (match)

- atx-gx removes STOP_gx at start (`crates/at-gx/src/lib.rs:814`), before its first stop test (`:872`), and again at exit (`:1046`).
- The side loop writes the flag only below 20,500,000 KiB free. The main loop restarts only above 21,500,000 KiB, so a restart cannot exit on an old flag.
- Re-read: the recorder restarted at 11:09 and again at 16:26 UTC on 12-29. Neither restart was a disk stop: the second follows a loop restart with no `gx stopped` line, and no `not starting` line was logged.

## What goes to the user / desk

- D-OPT-1's disk gap, together with D-DISK-1 and D-GX-1: the disk path decides whether AUD-SVIX-INPUT, TCAL-3 and H-OPTMS-6 get their days (data gap 1).
- D-OPT-2: no action.
