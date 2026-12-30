# LATEREAD3 premise and registration: AUD-XSV4-REL24-L (2026-12-30)

LATEREAD3 (IDEATION-13, research/ideation/2026-12-30b_candidates.md, programme 6; spec in 855c262) registers one later read: does the xs.v4 shadow line's 24h relative q10-q90 band miss more than 25 % of next-24h relative returns on 2027 lines? The registration had to be committed before 2027-01-04 and before any 2027 data. This premise and the registration are in one commit, before any 2027 line exists.

- **Post hoc (disclosed).** AUDIT3's VAR arm already saw this band miss 0.297 in Part A and 0.240 in Part B. The claim was written after that, so its prior is capped at 0.03.
- **Read-only.** data/journal/live_xs_v4 (journal lines), data/research/xs_v4/raw (the shadow loop's own 1h kline cache), data/models/xs_v4/frozen/spec.json (its hashes only), data/research/audit3 (AUDIT3's stored arm and panel). scripts/live_xs_v4.py, live/xs_v4.py and the frozen model files are not edited, imported or run: the writer is hash-pinned by H-XS4's forward read.
- **Code:** src/ai_trader/research/lateread3/ (common, premise, later), frozen in the registration commit. Tests: tests/test_lateread3.py (7, offline, pass). Outputs: data/research/dbtfund/lateread3/premise.json. Run under the governor (light, 600 MB, 1 thread).

## Checks (all pass)

| check | result |
|---|---|
| AUDIT3's arm re-read from res_xsv4.json | A 0.29698 (lb95 0.2346, ub95 0.3550; 431 token-lines, 18 origins); B 0.24011 (0.1948, 0.2869; 354, 17) |
| the same arm rebuilt from AUDIT3's stored panel with the frozen share_arm and AUDIT3's seeds | exact in both parts |
| the later read's own code path (select + measure) on AUDIT3's windows, from the raw journal and kline cache | exact in both parts (18 / 17 lines selected) |
| the weights filter | keeps every pinned 00 UTC first line in A and B |
| WEIGHTS_PREFIX | equals spec.json files_sha256[:16] (v4_seed0 787be7ca6d62addf, seed1 f48f2e522071e6c3, seed2 ea6c25fcf6921131); spec.json sha256 b8f49d14... |
| journal now | 768 lines, S 2026-11-16 00:00 .. 2026-12-30 02:00; no 2027 line. Last 7 days: 169 lines, 72 % pinned (code flags), 100 % on the registered weights |
| kline cache | 104 files, history kept from 2024-07-01 (nothing pruned); every token of the last 7 days of lines has a file; median last close 2026-12-30 02:00 |
| rule on synthetic extremes; the read refuses before 2027-04-07; later.PINS (19 functions + 1 constant string) equal the code | pass |

## Power

- Up to 87 origins (2027-01-04 .. 03-31). AUDIT3's day-cluster SE scaled to that count gives about 0.016.
- Power to pass (e >= 0.25 and lb95 > 0.20): 0.998 at e 0.297, 0.89 at 0.27, 0.50 at 0.25, 0.27 at 0.24.
- In December, 23 of 28 00 UTC first lines were pinned. At 75 % of days, power at 0.27 is 0.85.

## Registered rule (block LATEREAD3)

- **Lines.** First line per 00 UTC forecast hour S in [2027-01-04, 2027-04-01), pinned by code flags and on the registered v4 weights (a refit is another model). AUDIT3's frozen panel code; closes from the shadow loop's kline cache; windows end by 2027-04-01 00:00.
- **Statistic.** Miss share e with audit3.stats.share_arm: stationary day bootstrap, block 3 days, B 2,000, seed 20261245.
- **Verdict.** Supports iff e >= 0.25 and lb95 > 0.20; contradicts iff ub95 < 0.25; inconclusive otherwise or with fewer than 30 scored origins.
- **Read.** Once, on or after 2027-04-07 (`lateread3.later.read`; refuses earlier, and refuses when a pin changed unless run with `--allow-changed`). One clean_holdout row. Prior 0.03, family DESKAUD.
- **Decision if supported.** A desk label or a refit of the v4 24h relative band (desk). Nothing live changes from the read.
