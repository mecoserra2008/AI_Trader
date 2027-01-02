# CLUSBR premise (D-CLUSBR-P): point-in-time cluster breadth on the frozen Bybit-only spec A stream, RB-1, null calibration and power

**Chain.** IDEATION-23 2027-01-02b (47a6c07), programme 4 CLUSBR: MEC-CLUSBR-BY (mechanical, charter v4 prior 0.26) and OVL-CLUSBR-BOOK-BY (overlay, 0.03). This premise is committed alone, before registration and before any CLUSBR statistic. One regime: entries 2025-02 .. 2026-06 (IS) and 2026-07 .. 12-18 (HO), one cost model, one venue, and the same frozen stream as SPECLIQ, CLUSEXIT and MLFILT. Nothing was downloaded. There were no writes to the lake, config, crates, desk code, scripts/ops, frozen code, the engine, gates or desk loops, and no process was started or stopped.

## What breadth is

For a stream entry on coin c at the 4h close t, the CLUSX frozen by1h partition 'unlab' in force at t gives c's cluster. That partition is the latest monthly origin at or before t, built from the 720 hours before the origin. The mates are the other members. Each mate's trailing 30-day log return at t uses only bars closed by t. The last valid by1h bar must close within 4 hours before t, and the 30-day-back bar within a day before t - 30 d. B is the share of mates with a valid return whose return has the trade's sign. A trade qualifies when c is in the partition, its cluster has at least 3 members and at least 2 mates have a valid return. F is B >= 0.5 and A is B < 0.5. Two details are fixed at this premise: the 'at least 2 valid mates' floor and the B = 0.5 boundary going to F (40 IS trades sit exactly at 0.5). Code: src/ai_trader/research/clusbr/common.py (`trailing_sign`, `breadth`). Unit tests in tests/test_clusbr.py check that no bar closing after t is read.

## RB-1 reproductions (all exact)

- BYSTREAM's same-cluster same-direction pairs, 14,222 (IS) and 3,032 (HO), via bybook.common.pair_frame / same_in on the frozen clusters. BYBOOK's joint stops among them are 2,188 and 186, so p_same is 15.38 % and 6.13 %, equal to data/research/bybook/res.json. pbar (7.72 % / 4.84 %) is the stored comparator; it is quoted, not recomputed.
- BYBOOK's 3-slot first-come book admits 107 / 24 trades (closed: 107 / 21), equal to the stored nA.
- SPECLIQ's three registered cells (LIQ, SIDE, the floor book): D, se and t recomputed by specliq.run (frozen) differ from data/research/specliq/res.json by 0.0, with equal verdicts. This also confirms the hedged R used below (SPECLIQ's features.npz).

## Census (counts only; no R summarised)

| | IS | HO |
|---|---|---|
| trades / closed | 9,371 / 9,253 | 2,375 / 2,140 |
| coin in the 'unlab' partition | 7,047 | 1,967 |
| cluster size >= 3 | 1,339 | 315 |
| qualified, closed | **1,318** (239 coins, 18 blocks) | **277** (113 coins, 6 blocks) |
| F (B >= 0.5) / A (B < 0.5), closed | **850 / 468** | 198 / 79 |
| F / A among shorts | 574 / 179 | 85 / 29 |
| F / A among longs | 276 / 289 | 113 / 50 |
| in the one giant cluster (size >= 20) / small clusters (3-19) | 877 / 441 | 189 / 88 |
| 'all' partition (labelled Bybit-only included), qualified closed | 1,477 (F 966) | 354 (F 248) |

- B is nearly bimodal: the IS quantiles at 5 / 25 / 50 / 75 / 95 % are 0.00 / 0.26 / 0.79 / 0.97 / 1.00. The median number of valid mates is 33. Each month has one cluster of about 30-40 coins plus a few small ones, so breadth mostly measures whether the trade agrees with that one block's 30-day move.
- F is short-heavy in IS, because the block fell through most of 2025-26. So net R by breadth is exposed to the side asymmetry that SPECLIQ measured, which is why hedged R is reported beside net R.
- Signal breadth (arm): 1,198 of 1,330 qualified trades have at least one mate holding an open same-side stream trade. 'Any versus none' is therefore unbalanced, and run.py also reports a median split.

## PS-1(d): null families on the real design, and the fix made before registration

Families, 1,000 worlds each:

- **Structure (uncentred).** CLUSRISK's three placebo partitions: renamed coins (the whole code table's columns permuted, so sizes, persistence and co-held-coin concentration are kept), persistent same-size random partitions, and monthly random partitions. Breadth is recomputed from the placebo mates' real returns. These are the spec's null: cluster identity carries nothing beyond a random group's breadth.
- **Centred (SPECLIQ's lessons).** Labels permuted within 30-day blocks, centred. Day-shifted labels. A whole-block bootstrap of the group-centred outcome with both skews.

The registered line is the widest q95 / q05 of t = D / se_CR1 over all seven families.

- **The ideation's rule alone (the widest structure line) is miscalibrated.**
  - IS net R: the structure worlds sit slightly above zero, with mean t +0.30 / +0.57 / +0.59. Random-group breadth has a small positive association with net R. This is SEEN, and it is a market-breadth effect. The structure-only line (hi 1.81, lo -0.90) falsely contradicts **15-20 %** of the time on the centred families and falsely passes up to 7.1 % (day-shift).
  - IS hedged R: the structure worlds sit well below zero (mean t -1.19 .. -1.48, SEEN). The structure-only line (hi 0.19) falsely passes **40-45 %** of the time on the centred families.
  - **Fix (before registration): lines = widest over the structure and centred families.** Every family's size is then <= 0.05 on both sides. The centred-only line read on the structure worlds gives 0-3 % false passes on net R.
- **A bare CR1 t at +-1.645 is liberal.** It falsely passes up to 8.8 % in IS (day-shift) and 22 % in HO (perm30), and falsely contradicts up to 41 % of the time on hedged-R structure worlds. It is not used.
- **Registered lines (t).** MEC net R: IS hi **2.012**, lo **-1.849**; HO 3.314 / -2.858. The hedged-R arm has its own lines: IS 2.085 / -2.610; HO 3.792 / -3.778. Book: IS **1.871 / -2.384**; HO 16.48 / -16.48 (10 breadth-book admissions in HO; unreadable).
- **Book families, 400 worlds each.** Placebo breadth from renamed and persistent-random partitions, breadth permuted within 30-day blocks, day-shifted breadth, the within-day arrival replay (both books re-run, centred) and the whole-block bootstrap with both skews. The ideation's admission-order null alone gives 0-0.8 % false passes on the placebo families in IS. It is narrow in the safe direction, and it is included in the widest line.

## Book counts (counts only)

At 3 slots the breadth-priority book admits 75 IS trades against the first-come book's 107. 42 admissions are only in the breadth book and 74 only in the first-come book, and the daily R differs on 89 of 508 days. HO: 10 against 24, with 20 of 171 days differing. Ranking simultaneous candidates by breadth changes which trades hold the slots, and therefore which later candidates are refused, so the two books diverge well beyond the tie instants. At 5 and 10 slots the admission counts are close: 190 / 194 and 400 / 404.

## IP-1 power (min over families; DCHK22's 0.5 haircut beside)

- **MEC, net R, IS:** **0.11** at +0.2 R (families 0.11-0.50) and **0.42** at +0.4 R (0.42-0.99). Haircut: 0.05 / 0.21. HO: 0.02 / 0.06.
- **MEC, hedged-R arm, IS:** 0.005 / 0.16. The structure families sit far below zero, so 'beating random-group breadth by delta' is hard there. The centred families alone give 0.42-0.80 / 0.82-1.00.
- **OVL, IS:** 0.03 at +0.5 R per breadth-only admission and 0.16 at +1.0 R (families up to 0.69). HO 0.

The ideation's placeholder of 0.35 was about right at +0.4 R and optimistic at +0.2 R. Because HO power is below 0.5 for both ids, the IP-1 later reads are **MEC-CLUSBR-BY-L** and **OVL-CLUSBR-BOOK-BY-L**. They cover 2027 H1 entries, are read on or after 2027-09-14, and are blocked on a by1h refresh, a user decision (IDEATION-23 data gap 3).

## Seen and not computed

- **Seen.** Every number of the BYSTREAM, BYBOOK, SPECLIQ, TSTOPBY and DCHK22 reports. This premise's census, null quantiles, sizes and powers. The sign and rough size of the structure worlds' centre: slightly positive for net R, clearly negative for hedged R. It is a random-group (market) breadth association, not the cluster statistic. A smoke of run.py and later.py on a SCRAMBLED stream (net R, marks and hR replaced by t(3) noise) printed key names only.
- **Not computed.** Any group mean of net R or hR by real breadth, the real D or t of either id, and the real breadth book's R.

## Mistakes (disclosed)

- At 01:59 UTC, before any code existed, one shell command invoked a bare `python -` with an empty heredoc and an ungoverned `.venv` fallback. It computed nothing. The stray shell was stopped by this agent. Every later Python call ran under the governor.
- The first RB-1 check compared all of BYBOOK's admitted trades (24 in HO) with its stored nA, which counts closed admitted trades (21). The check was redefined to closed admitted, and it passes exactly. The fix was made before this commit.
- The bn-stream arm with bn1h clusters (universe L, four eras) is not built in this programme, for time. It is left for a later round and is not claimed.

**Files.** Code: src/ai_trader/research/clusbr/ (common, premise, run, later; run.py and later.py are frozen at this commit). Tests: tests/test_clusbr.py (7, offline). Outputs: data/research/clusbr/ (premise.json 10 / 10 checks, features.npz, premise_*.json, logs; about 1.2 MB). Governor light slot, --mb 1000.
