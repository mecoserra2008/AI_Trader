# CLUSEXIT premise D-CLUSEXIT-P: open trades after a same-cluster mate's stop on the frozen Bybit-only spec A stream (RB-1, post-stop census, PS-1(d), IP-1)

**Status.** Premise only (IDEATION-23 2027-01-02b, commit 47a6c07, programme 5 CLUSEXIT; section 7 row 6; charter v4). It is committed alone, before registration and before any CLUSEXIT statistic. **Not computed:** the same-cluster minus comparator difference in R72 (net or hedged), any group mean of R72, the overlay's difference in net R, and any mean of the overlay's exits. Nothing was downloaded. There were no writes to the lake, config, crates, desk code, scripts/ops, frozen code, the engine, gates or desk loops. No process was started or stopped.

**Inputs (read only).** BYSTREAM's frozen stream (data/research/bystream/stream.parquet; `bystream.common.gate` passes). CLUSX's frozen by1h clusters (`clusx.frozen._rows('by1h')`, partitions 'unlab' and 'all', 25 monthly origins 2025-01 .. 2027-01; never rebuilt). `clusrisk.common` (id_table, relabel, rename, same_code, joint_stop, ratio) and `bybook.common` (pair_frame, same_in, placebo), both frozen. casclong/by1h bars (ts, open, high, low, close) for the stream's 552 coins; none is missing. SPECLIQ's frozen basket (data/research/specliq/features.npz, `cum`) for the hedged arm. `specliq.common.wdiff`, and `trend_sleeves.net_r`'s cost model (config read, never written). Code: src/ai_trader/research/clusexit/ (common, premise, run, later; run.py and later.py are frozen at this commit). Outputs: data/research/clusexit/ (17 MB). Every job ran under the governor (light slot, `--mb 1000`, 1 thread).

## 1. RB-1 reproductions (all exact)

| stored number | source | reproduced |
|---|---|---|
| trades 9,371 / 2,375; closed 9,253 / 2,140; open at the end 118 / 235; coins 531 / 350 | D-BYSTREAM-P premise.json | equal |
| 'unlab' same-direction concurrent pairs: eligible 768,129 / 201,355; same-cluster **14,222 / 3,032** | BYBOOK premise (BYSTREAM's census) | equal |
| joint stops among same-cluster pairs 2,188 / 186: P(J \| same) **0.154 / 0.061**; pbar **0.0772 / 0.0484** (BYBOOK's seeded 400 persistent relabels); rho **1.994 / 1.267** | BYBOOK res.json (seen, printed in BYBOOK's report) | max abs difference 0 (pbar and rho to 1e-12) |

## 2. Design and census (counts only)

- **Trigger.** A spec A stop exit on the stream prints at the end of the 1h bar that touched the stop (`gateaud.cap.Stepper`). The trigger close is c = the first 4h close at or after that print (the same close if the print is itself a 4h close). Every trigger is within 4 h after the print; the code asserts this.
- **Survivors (MEC).** Every other trade on a different coin, same direction, entered at or before c - 24 h, whose own exit is strictly after c (open trades included). It was therefore open when the mate stopped.
- **Same cluster.** Both coins share a non-singleton code in CLUSX's 'unlab' partition at the origin in force at the later of the two entries (known before c). A pair is eligible when both coins are in the partition then.
- **States.** A state is a unique (survivor, c). It is same-cluster triggered (S) if any of its eligible pairs is same-cluster.
- **Comparator.** Each state's weight w is the share of 400 persistent size-preserving relabels (CLUSRISK / BYBOOK) under which at least one of its eligible pairs is same-cluster. The w-weighted mean of R72 is 'after a placebo-cluster mate's stop', pooled over relabels. This is BYBOOK's pbar construction applied to R72.
- **R72** (H-CH3D-1's unit, OIEXH's construction on by1h): side x (ln P_x - ln P_c) / |ln(stop / entry)|. P_c is the close of the last 1h bar ending by c. P_x is the stop if a 1h bar opening at or after c and ending by c + 72 h touches it (the bar's open if it gapped through); otherwise it is the close of the last bar ending by c + 72 h. The rule exit is ignored. R72 is NaN when the path does not reach c + 72 h.
- **Hedged R72 (arm).** R72 minus side x SPECLIQ's basket log move from c to the x instant, divided by |ln(stop / entry)|.
- **Overlay.** The pairs are the same, but with any survivor age (entered strictly before c). Each trade exits at its first same-cluster trigger close at that close's price (net_r: taker exit plus slippage). D is the mean over all segment trades of (overlay R - signal R), where signal R is net R, or the last close's mark for trades open at the data end. CR1 is over 30-day entry blocks (TSTOPBY's construction).

| segment (state time / entry time) | stop events | same-dir pairs (age >= 24 h) | eligible | same-cluster pairs | stops with a same-cluster survivor | eligible states (finite R72) | **S states** (trades, days) | comparator sum w | 30-day blocks | overlay: trades / triggered (open at end) |
|---|---|---|---|---|---|---|---|---|---|---|
| IS (2025-02 .. 2026-06) | 5,314 | 810,568 | 401,160 | 6,752 | 755 | 171,987 | **4,269** (1,117; 243 days) | 4,372 | 18 | 9,371 / **1,212** (19) |
| HO (2026-07 .. 12) | 1,388 | 244,216 | 108,085 | 1,405 | 183 | 52,460 | **1,110** (285; 70 days) | 1,354 | 6 | 2,375 / **256** (40) |

R72 is finite for 95 % of IS eligible states. The NaNs are states within 72 h of a coin's last bar.

## 3. PS-1(d): what the ideation's rules would do, and the fixes (before registration)

**MEC families** (1,000 worlds each; t = D / se with CR1 over 30-day state-time blocks):

- **persistent, rename, monthly.** S is redrawn under a placebo code table: CLUSRISK's persistent relabel, BYBOOK's renamed coins (which keep the real clusters' concentration on co-held coins) and a fresh monthly permutation. The real comparator is kept. These worlds are uncentred: they are the null 'real clusters carry no more than a placebo structure'.
- **dayshift.** Each state takes (S, w) from a random state 30 days or more away, circular within the segment (SPECLIQ's shift).
- **blockboot+ / blockboot-.** A whole-block bootstrap of the CR1 unit, with both groups centred, in both skews. This is SPECLIQ's lesson.

Within-block label permutation is not used, because SPECLIQ showed it is centred on the between-block part.

| MEC rule, read on the other families' worlds (IS) | false pass (t below its lo) | false contradiction (t above its hi) |
|---|---|---|
| bare CR1 t at +-1.645 | up to **11.2 %** (rename), 9.9 % (block+) | up to **9.0 %** (block-) |
| CLUSRISK's persistent placebo alone (the ideation-era single line) | **9.0 %** rename, **9.5 %** block+ | 8.9 % block- |
| the three placebo structures without bootstrap or shift | 6.7 % block+ | 8.1 % block- |
| **registered: widest over the six** | at most 5.0 % | at most 5.0 % |

**Fix 1 (disclosed):** the ideation names 'the calibrated line (state-time block CR1 t; OIEXH's construction)' with CLUSRISK's structures. A bare t, or the structures alone, is liberal by 2-6 points. The whole-block bootstrap is added and sets both IS lines and the HO lower line. The renamed-coin family sets the HO upper line.

**Seen (disclosed).** Renamed-cluster worlds are not centred at 0 in IS: their median t* is -0.22. States triggered by a renamed cluster's stop sit on busier stop closes than the relabel-weighted comparator, and have slightly lower R72. In HO the day-shift median is +0.43. These are centres of placebo worlds, not the real difference. Their signs are stated here; no real-D number was computed.

**OVL families.**

- **all+- / affected+-** are TSTOPBY's proxies (1,000 worlds each): a whole-block bootstrap of the centred signal R over all trades, or over the triggered trades, in both skews.
- **persistent, rename, monthly** are placebo-cluster overlays (500 worlds each).
- **dayshift** gives each trade the trigger status and trigger age of a trade entered 30 days or more away (500 worlds).

The four placebo families are centred at their own mean, so they contribute shape only. Exiting on a random mate's stop has its own value, which is not a null of D = 0; that centre is stored, not printed.

| OVL rule | IS | HO |
|---|---|---|
| bare CR1 t at +-1.645 | false pass up to 6.3 %, false contradiction 7.5 % | false pass up to **14.6 %** (dayshift), false contradiction **13 %** |
| TSTOPBY's proxies alone | at most 5.0 % on every family (the placebo families are narrower) | at most 5.0 % |
| **registered: widest over the eight** | at most 5.0 % | at most 5.0 % |

**Fix 2 (disclosed):** a bare t is not used for the overlay. The proxy families set every OVL line, so TSTOPBY's construction already held and nothing beyond it was needed. The placebo and day-shift families are kept as checks.

**Registered lines (t).**

| id | IS lo / hi | HO lo / hi | reading |
|---|---|---|---|
| MEC-CLUS-POSTSTOP-BY | **-2.355 / 2.170** | -2.328 / 2.444 | pass iff D < 0 and t < lo; contra iff t > hi |
| OVL-CLUSEXIT-BY | **-1.882 / 1.803** | -4.144 / 4.536 | pass iff D > 0 and t > hi; contra iff t < lo |

## 4. IP-1 power (planted on each family's worlds)

| id | effect | IS: min over families (block family) | HO | DCHK22 haircut (IS) |
|---|---|---|---|---|
| MEC | D = -0.10 R72 | 0.16 (0.16-0.31) | 0.02 | 0.08 |
| MEC | **D = -0.20 R72** (OIEXH's pre-stated) | **0.67** (0.67-0.84) | **0.20** | 0.34 |
| MEC | D = -0.30 R72 | 0.93 | 0.52 | 0.47 |
| OVL | +0.10 R per affected trade | 0.06 (affected proxy 0.10-0.11) | 0.00 | 0.03 |
| OVL | **+0.25 R per affected trade** | **0.08** (affected proxy 0.25; placebo families 0.79-0.99) | 0.00 | 0.04 |

- The ideation's placeholders were 0.50 (MEC) and 0.15 (OVL). MEC is better at the pre-stated effect. The overlay is worse.
- The all-trade proxy's se is the signal's noise over every trade, not the overlay's noise over the 13 % of trades it touches. Its power is a conservative floor. The affected-trade proxy (0.25) is the more realistic reading.
- **Both holdout powers are below 0.5**, so IP-1 later reads are registered for both ids (2027 H1, read on or after 2027-09-14, blocked on a by1h refresh; the user's decision).

## 5. Checks (11 / 11)

1. BYSTREAM gate.
2. RB-1: BYSTREAM counts.
3. RB-1: BYBOOK's pair census.
4. RB-1: BYBOOK's J, pbar and rho.
5. No by1h file is missing.
6. `net_r_vec` equals `trend_sleeves.net_r`.
7. R72 is finite for at least 90 % of IS eligible states.
8. At least 100 IS S states.
9. MEC lines calibrated (every family at or below 5.5 %).
10. OVL lines calibrated.
11. At least 100 triggered overlay trades in IS.

premise.json records the sha256 of the stream, BYSTREAM's premise, the by1h clusters, SPECLIQ's features.npz, BYBOOK's res.json, states.npz and the stored null t samples. run.py refuses to start if any of them changed.

## 6. Caveats and mistakes

- **One regime** (entries 2025-02 .. 2026-06; HO 2026H2), one cost model, one frozen stream shared with SPECLIQ, CLUSBR and MLFILT. The ids are not independent of BYBOOK's co-stop result. The survivor's own stop within 24 h is the seen part, and it is an arm here.
- **Capacity.** DCHK22: Bybit-only spec A is capacity-bound. Any exit rule found here is about a liquid subset or a larger venue.
- **The overlay's placebo centres are hidden by construction.** The value of exiting on any mate's stop is not part of this test. TSTOPBY's 'cutting a winner costs 2.06 R' is the prior reason to expect it to be negative.
- **Mistakes (disclosed).**
  - One bare `python -` call, meant as a file-edit helper, ran outside the governor. It hung (Windows' python alias), edited nothing, read no data, and was stopped. The edits were then made with the editor.
  - Every data read and every number in this report came from the governor.
