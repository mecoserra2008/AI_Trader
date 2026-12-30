# IDEATION-12 exact checks: 11 descriptive D-ids (2026-12-30)

- **Registered** in 942612d (block IDEATION12-D, `research/hypotheses_pending/IDEATION12_D.yaml` appended verbatim), before any check ran. Specs: IDEATION-12 section 7 (70a90e9).
- **Code:** `src/ai_trader/research/ideation12/` (common, dchecks, record_d). Outputs: `data/research/ideation12/<D-id>.json` (git-ignored, under 1 MB).
- **Runs:** every check under the governor (light slot, 1 thread, `--mb 600`, name ideation12chk). Data cut: lake rows known before 2026-12-30 00:00 UTC; journals, archives and logs as they were at the run.
- **Read-only.** No live file was written, no process was stopped, started or restarted, and the exchange was not called. Nothing in config/, crates/, the engine, the desk loops or the lake changed. data/research/options* and deribit_ticks were not read; deribit_rec was only listed.
- **Recording.** One `pooled` row per id, verdict `inconclusive` (the D-id placeholder). The outcome is in `metrics.result`, `bug`, `premise`, `rate` and `fix_class`.

## 1. Results

| id | result | key finding | premise |
|---|---|---|---|
| D-V1C-RESCALE | descriptive | Re-sizing open WS16 spec A legs every day (the uncosted vol-scaling turnover) costs **v1c 0.044 % (IS) / 0.081 % (HO) of capital a year** at the measured taker leg, **v1c' 0.058 / 0.112 %**. Sharpe changes -0.004 / -0.008 (v1c) and -0.006 / -0.009 (v1c'). 908 / 974 legs are resized at least once. The composed v1c equals `book_daily_v1c.parquet` to 0. TRB and FUT re-scale 9-14x their mean exposure a year but have no stored gross notional, so they are not costed | — (no rebalance band: below 0.5 % a year) |
| D-V1C-FUNDMARK | descriptive | Pricing each settlement at the mark instead of the entry adds +0.018 R per spec A trade in sample (longs +0.039, shorts -0.001) and +0.004 R in the holdout. Book effect: **v1c -0.135 % (IS) / -0.027 % (HO) a year, v1c' -0.170 / -0.033 %**; v1c IS Sharpe 1.396 -> 1.382. 67 settlements sit exactly at a stop exit (AUD-ER-FUND excludes them, the books include them) | — (no disclosure needed: below 0.25 % a year) |
| D-V1C-SWEEP | descriptive | EXECCOST's per-fill sweep cost plus AUD-PEGT's lag cost (Part B values) on every WS16 entry: **-0.0026 R (IS) / -0.0033 R (HO) per trade**, 0.8-1.0 % of the mean net R; v1c -0.03 / -0.04 % a year. An upper bound, since COSTAUD's measured means already contain sweeps | — (no book number moves) |
| D-SWEEP-RULE | descriptive | The queue-safe port **reproduces peg_flags and pegx exactly** on 9 symbol-days (1,616 decision-sides; filled, w and mark60 identical). Under a touch rule only 8 fills (0.5 %) are new; the rule mostly moves fills earlier. Pooled per-average-fill sweep cost: **-0.53 bp queue-safe** (share 22.0 %, D -2.39 bp) **vs -0.35 bp touch** (19.9 %, -1.73 bp), so 66 % survives | **confirmed** (touch keeps >= half) |
| D-LIQ-COV-PEG | descriptive | **All 525,885 fills inside the liquidation window are in LIQCOST-covered minutes**; 477 November fills precede LIQ_START. The 335 uncovered hours hold no peg fill: pegs need 3 s candles, and the flow and liquidation streams go down together. INFRAUD's live and up bits are set at 98.1 % of fills | **confirmed** |
| D-XV-COINC | descriptive | XV7 spikes are frequent. **82.5 % of COSTAUD's taker decision-sides fall within 60 minutes after a spike on the same coin, and 56.5 % after an adverse one** (5-minute arm: 5.9 %). The adverse spikes' mean relative Bybit leg is 2.0 bp, about 0.004 R at a 523 bp stop. Closed WS16 entries on the tape window: 2 (open trades are not in er_trades). AI intents: 3 of 8 after an adverse spike | **confirmed** (>= 1 %), but the target is a small cost on most decisions, not a rare event |
| D-SPOTLEG-BE | descriptive | At the **public VIP0 spot fee (0.10 % / 0.10 %; the account's fee is not on record)**, HO longs on the 13 spot-book coins gain a mean **+0.031 R (90 % -0.002 .. 0.074; n 86)** by holding spot; 38 % of trades gain individually. Break-even spot fee 16.6 bp a side (IS: +0.103 R, break-even 36.7 bp). The other 10 coins at pooled spot slips: HO -0.020 R | **confirmed** (HO mean > 0; the band touches 0) |
| D-XS-CTRFLAG | descriptive | 27,462 evaluable crypto prints (789 first-seen snapshots, 12-08 .. 12-29). The flat 25 bp flag fires on 9.6 %, and **64 % of its flags come from five coins** (BTW, INIT, O, EDEN, BARD). The trailing 7-day centred flag at the same share needs **k 1.73**, spreads over 68 coins (top-5 20 %) and keeps 19 % of the flat flags. TRT-BASISSD's k 2.01 flags 5.8 % | — |
| D-LATE-FEEDS | descriptive | 7 / 8 feeds are live. The **January-February MSTAPE extraction does not exist** (user, data gap 4). Free disk 29.8 GB at 0.68 GB a day reaches the **20 GB floor about 2027-01-13**, before every LATEREAD2 data end (02-01 .. 07-01). flow_3s older than 14 days is prunable from the lake, but `data/archive/flow_3s` holds the copies (through 12-27), on the same disk | moved (all six reads at risk through the disk) |
| **D-XSV4-PIN** | **mismatch** | 766 shadow lines on 44 days; weights and training time match the pins on every line. **102 lines** (2026-11-27 23:00 and 12-20 21:00 .. 12-25 01:00) report `code_sha256_ok` false for `src/ai_trader/ml/hourly.py`. That file has no commit since 11-15, so the running working copy differed from the pinned file in those hours. 7 duplicate ids; 759 of 1,057 hours (72 %) have a line, longest gap 66 h (November) | moved |
| D-DERIBIT-REC-RET | descriptive | The recorder holds 6 days (2026-12-25 .. 12-30, 208 MB, about 42 MB a day). At 60-day retention the first prune is 2027-02-24, so **nothing is pruned before D-TCAL-3 (about 01-25) or AUD-SVIX-INPUT's window** (decision days 12-28 .. 01-26). D-TCAL-3 is a queue item, not a registry id | — |

## 2. What the checks change

- **Book v1c / v1c'.** The three cost checks together (rescale 0.08-0.11 % a year in the holdout, funding mark -0.03 %, sweep and lag -0.04 to -0.05 %) are below every pre-stated bar. The Fc / FcP comparators need no disclosure or rebalance band. In sample, the funding convention is the largest (-0.13 / -0.17 % a year), driven by long-held long winners.
- **SWEEP** can start. Its fill model is not an artefact: the queue-safe sweep cost survives a touch rule at 66 %, and every fill has liquidation coverage. Two cautions: the illiquid tier shows no sweep cost on either rule in this small sample (2 symbol-days), and the touch rule cuts mid-tier cost by 40 %. Any per-fill term should be sized at the touch-rule number.
- **XVLEG.** Inside a 60-minute window is the norm, not the exception. MEC-XV-ENTRY should measure a consensus-relative markout on all decisions, conditioned on the time since the last adverse spike, rather than count a rare overlap. MON-XV-NOCHASE's 5-minute deferral affects about 6 % of decisions.
- **SPOTCOST.** The holdout margin at VIP0 (+0.031 R) is about three times the ideation's 0.01 R, because the spot-book coins paid more funding (0.061 R) than the full HO long sample (0.038 R). The 90 % band touches zero, and the answer turns on the account's real spot fee: the break-even is 16.6 bp a side in the holdout.
- **AUDIT3.** AUD-XSV4-Q90 must exclude the 102 lines whose `hourly.py` differed (or carry them as an arm) and state 72 % hour coverage.
- **LATEREAD2.** Every read is at risk through the disk floor (data gap 1). MEC-TFOPEN-SLIP-L has no feed until the user decides the MSTAPE extraction.

## 3. Deviations and fixes (before the outputs were read)

- **D-SWEEP-RULE: 9 symbol-days, not 12.** 2026-11-18 has no tiered crypto peg rows in EXECCOST's peg_flags (only TradFi), so that day gives one symbol-day. No substitute day was chosen.
- **D-SWEEP-RULE 00:00 decision.** The first run dropped each day's 00:00 decision, because its candle sits in the previous day's c3 file. The loader now starts an hour early, with the previous day's file. After this fix every row reproduced.
- **Memory.** D-SWEEP-RULE hit the 600 MB cap reading three day files and the event table in one process. Each symbol-day now runs in its own governor process, and an aggregate step follows. D-V1C-SWEEP likewise ran in its own process.
- **D-XS-CTRFLAG** failed once on a dtype: the flag column was inferred as float. It was fixed with an explicit schema.
- **D-V1C-SWEEP** takes the per-trade net R from er_fund.parquet (the same 4,941 trades), because er_trades has no R column. This was corrected in the block before registration.

## 4. Decisions (none applied)

| item | owner |
|---|---|
| The account's Bybit spot fee schedule: SPOTCOST's margin and break-even (16.6 bp a side in HO) depend on it | user |
| Disk path (data gap 1): the floor about 2027-01-13 precedes every LATEREAD2 data end | user |
| A January-February MSTAPE extraction (data gap 4) for MEC-TFOPEN-SLIP-L | user |
| Why the live xs.v4 loop ran with a different `hourly.py` on 12-20 .. 12-25: a local working-copy edit, line endings, or a stale copy. The weights were unaffected | desk |
| Queue 4: centred basis flag at k about 1.7 on a trailing 7-day median / sd, if the desk adopts the per-coin flag | desk |
| A per-fill sweep term, if any, sized on the touch-rule number (SWEEP's registration) | next programme |
