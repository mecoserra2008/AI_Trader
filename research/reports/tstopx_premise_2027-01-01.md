# TSTOPX premise (D-TSTOPX-P): EDGE20's stream, book and thresholds reproduce; the sign test at 72 h gets a circular-shift rank-world null; two readings and one book definition are amended before registration

**Status.** Premise of IDEATION-21 2027-01-01a (eb92584) programme 3 TSTOPX, charter v4. Committed alone, before registration and before any TSTOPX statistic.
- **Code.** `src/ai_trader/research/tstopx/` (`common`, `premise`, `run`, `later`). `run.py` and `later.py` are frozen at this commit. Tests: `tests/test_tstopx.py` (7, offline).
- **Outputs.** `data/research/tstopx/premise*.json` (1.6 MB, git-ignored).
- **How it ran.** Every job ran under the governor (light slot, `--mb 1000`, 1 thread). Nothing was downloaded. No lake, config, crate, desk code, engine, gate, loop, live time stop, stop cap or process was touched. EDGE20's and TSTOP's code was imported, never edited.
- **Not computed here.** No sign of open R at the 72 h mark was counted: no u share, l, w or l - w, no conditional-stop difference and no recycled book's R. The mark's R values were computed in memory for two things only: (1) RB-1 of EDGE20's published D (the unconditional 72 h stop and the 1,200 h arm), and (2) their ranks (uniform scores, ties at random), which the rank worlds below use. Neither was stored or printed per trade.

## 1. Checks (12 / 12 pass)

| check | result |
|---|---|
| EDGE20's stream | 20 symbols; 1,950 closed trades, 6 open at the data end |
| RB-1: TSTOP's stored bn cells | winners 166 / 127 / 172 / 51 (E1 / E2 / E3 / HO, incl. the censoring rule), closed winners, losers 394 / 342 / 618 / 84 and the share of winner R after 72 h: **exact** |
| RB-1: EDGE20's stored counts | closed 560 / 469 / 790 / 131, open 0 / 0 / 0 / 6; time stop fires at 72 h 385 / 324 / 518 / 89, at 24 h, 120 h and 1,200 h: **exact** |
| RB-1: EDGE20's stored D | OVL-TSTOP72-WS16's D -0.178 / -0.740 / -0.147 / -0.452 and the 1,200 h arm's D: **exact** (max diff 8e-17) |
| RB-1: EDGE20's registered thresholds | the real-noise worlds regenerated with EDGE20's seeds give its design-null t thresholds and its 8,000 stored null t values: **exact** (diff 0) |
| MEC population | >= 60 trades open at 72 h and >= 20 winners among them in every era |
| MEC rank worlds exist | >= 15 admissible circular shifts in every world (HO: 34 at B 30, 18 at B 43) |
| MEC null verified out of design (B 60, p 0.5) | false pass 0.023 / 0.027 / 0.026 / 0.000, false contra 0.036 / 0.041 / 0.034 / 0.000 (<= 0.06) |
| RB-1: EDGE20's D-CLUSBLOCK counts | the no-clause and sector-cap books at signal exits: admitted and refused counts **exact** in every era |
| recycling on a planted stream | known answer reproduced (signal: A, B, C; 72 h: A-E; an early refusal never enters late) |
| SLOT design null | false pass and contra <= 5 % on all four proxy nulls in every era (by construction) |
| the 72 h stop changes the book | yes in every IS era |

## 2. Counts

**Trades open at the mark** (the primary population of MEC-TSTOP-R72SIGN): winners are TSTOP's seen winners; every winner is open at 48, 72 and 120 h, so every trade closed before a mark is a loser.

| era | closed | open at 72 h (winners / losers) | closed before 72 h | open at 48 h (W / L) | open at 120 h (W / L) | entry days (open at 72 h) |
|---|---|---|---|---|---|---|
| E1 2021-22 | 560 | 385 (166 / 219) | 175 | 434 (166 / 268) | 328 (166 / 162) | 197 |
| E2 2023-24H1 | 469 | 324 (127 / 197) | 145 | 367 (127 / 240) | 275 (127 / 148) | 197 |
| E3 2024H2-26H1 | 790 | 518 (172 / 346) | 272 | 606 (172 / 434) | 427 (172 / 255) | 239 |
| HO 2026H2 | 131 | 89 (47 / 42) | 42 | 105 (47 / 58) | 74 (47 / 27) | 45 |

**D-SLOTBIND (outcome-free: exit times only).** The 3-slot first-come book from 2021-01-01, no re-entry; a time stop frees its slot for later candidates. Admitted / refused for full slots, and the share of the era's hours with all 3 slots full:

| era | candidates | signal exit (no cap) | 72 h stop (no cap) | 900 h (no cap) | 1,200 h (no cap) | signal (sector cap) | 72 h (sector cap) |
|---|---|---|---|---|---|---|---|
| E1 | 560 | 126 / 434, 72 % full | 307 / 253, 20 % | 136 / 424, 68 % | 129 / 431, 70 % | 101 (+294 clause), 35 % | 207 (+278), 5 % |
| E2 | 469 | 123 / 346, 75 % | 294 / 175, 23 % | 133 / 336, 70 % | 125 / 344, 73 % | 97 (+148), 48 % | 231 (+152), 12 % |
| E3 | 790 | 164 / 626, 84 % | 390 / 400, 25 % | 173 / 617, 81 % | 166 / 624, 84 % | 144 (+274), 53 % | 304 (+325), 11 % |
| HO | 137 | 34 / 103, 83 % | 92 / 45, 23 % | 40 / 97, 74 % | 35 / 102, 80 % | 31 (+16), 74 % | 68 (+33), 11 % |

- With the signal exit the no-cap book is full 72-84 % of the time and refuses 74-79 % of candidates.
- The 72 h stop admits 2.4 times as many trades and leaves the book full only 20-25 % of the time.
- The 50-day backstop barely changes occupancy (3-8 more admissions per era).
- The conditional rule's rows need the sign at the mark, so `run.py` computes them after registration.

## 3. PS-1(d): nulls, amendments and power

**MEC-TSTOP-R72SIGN: circular-shift rank worlds.**
- **Construction.** This adapts TSTOP's rank worlds to an association statistic. The outcome labels stay on the real trades open at 72 h, in entry order. The u-scores are the ranks of the trades' open R at the mark. Ranks carry the real same-day and serial dependence but no location.
- The scores are re-paired by a circular shift of the trade order, admitted only when at least 95 % of the re-paired trades are at least B days apart (B 30 and 90, capped at a quarter of the era's span: HO 43). A world marks u* = score < p, at p 0.3, 0.5 and 0.7, because the real share is masked.
- **Thresholds.** hi is the largest q95 of l - w over the six worlds and lo the smallest q05. The registered pass also needs the ideation's floor: l - w > max(0.20, hi).

| era | lo | hi | naive two-proportion z at 0.05: false pass / contra | power at true l - w 0.30 (0.20 / 0.40) |
|---|---|---|---|---|
| E1 | -0.087 | +0.093 | 0.071 / 0.062 | 0.98 (0.48 / 1.00) |
| E2 | -0.097 | +0.110 | 0.085 / 0.062 | 0.97 (0.44 / 1.00) |
| E3 | -0.104 | +0.113 | **0.125 / 0.112** | 0.97 (0.50 / 1.00) |
| HO | -0.237 | +0.282 | **0.117** / 0.059 | **0.47** (0.19 / 0.83) |

- The naive binomial test (the ideation's power arithmetic) is miscalibrated on the real dependence: false pass up to 12.5 %. It is not used. This is the same lesson TSTOP found with its entry-day bootstrap.
- In sample the hi thresholds (0.09-0.11) sit below the 0.20 floor, so the floor decides a pass. Joint IS power at 0.30 is 0.93. The holdout power is 0.47, below 0.5, so an IP-1 later read follows (MEC-TSTOP-R72SIGN-L).

**OVL-TSTOPCOND-WS16: EDGE20's reading, reproduced exactly.** The conditional stop is evaluated on the same trades and the same 30-day blocks as OVL-TSTOP72-WS16. EDGE20's design-null t thresholds therefore apply unchanged: lo / hi -2.99 / +2.75, -3.08 / +3.33, -4.33 / +4.31 and HO -2.86 / +2.90. They were regenerated bit for bit from EDGE20's seeds.
- Power at +0.10 R per trade is 0.06-0.09 per IS era on the left-skew worlds and 0.00 on the right. HO is 0.03 / 0.07.
- An IP-1 later read follows (OVL-TSTOPCOND-WS16-L).

**OVL-TSTOPSLOT-WS16: own real-noise null, four proxies.**
- **Construction.** The signal-exit R of the admitted trades of (1) the signal book and (2) the 72 h-recycled book, centred. Both skews, summed over every 30-day block of the era with day weights, 1,000 block resamples each.
- **t thresholds** (lo / hi): E1 -2.58 / +2.60, E2 -3.76 / +4.12, E3 -2.19 / +2.06, HO -2.33 / +2.47.
- Power at +0.05 R per book day is 0.00-0.10 per era, so an IP-1 later read follows (OVL-TSTOPSLOT-WS16-L).

**Amendments before registration (disclosed in the registry block).**
1. **Reading (OVL-TSTOPSLOT-WS16, OVL-TSTOPCOND-WS16).** The ideation wrote "block label-swap randomisation at p < 0.05" for the slot overlay. On this design's own proxy worlds that test passes falsely 7.4-14.0 % and contradicts falsely 7.0-10.2 %, as EDGE20 found on its design.
   - Registered instead: design-null thresholds on the studentized t (EDGE20's construction).
   - For the conditional overlay, the ideation already named EDGE20's t readings. Its "p_lo < 0.05" contradiction clause is read as t < lo.
2. **Book (OVL-TSTOPSLOT-WS16).** The ideation wrote "EDGE20's 3-slot book (sector clause, as live)". The live engine has no per-class cap: EDGE20's amendment 2 found it uses the same-bet labels only to refuse hedges.
   - The book as live is therefore the 3-slot cap with no class cap. Max 2 in one direction and the hedge refusal are not simulated, as in EDGE20.
   - This is also the book behind the ideation's "74-79 % refused" premise. The sector-cap book is an arm.
3. **MEC null.** The ideation's "TSTOP's rank worlds on the real entry days (30 / 90-day blocks)" is made concrete as circular-shift rank worlds (above). TSTOP's worlds resample one sample's calendar; an association test must also break the pairing.
4. **Arm dropped.** The by4h Bybit-only stream arm (one regime, 595 coins) is not run in this programme because of the time budget. It carries no verdict weight.
5. **Later reads.** MEC-TSTOP-R72SIGN-L, OVL-TSTOPCOND-WS16-L and OVL-TSTOPSLOT-WS16-L cover 2027 H1 entries on the lake's Bybit universe L. They use EDGE20's frozen 2027 stream and are read on or after 2027-09-14. `later.py` is frozen here.

## 4. Mistakes found and fixed in this premise

1. **Walk order instead of entry order.** The first run of part a re-paired u-scores along the stream's trade list, which runs symbol by symbol, not in time.
   - The circular shift then lost its meaning: HO had no admissible shift, and E2's 60-day check had 16.
   - Trades are now sorted by entry time before the shift. All worlds and thresholds above come from the fixed run.
   - No statistic was computed in either run.
2. **Shift-count check.** The check "at least 20 admissible shifts per world" was written before the fixed run. HO's 90-day world, capped at 43 days on a 175-day span, has 18.
   - The check was relaxed to at least 15 before registration. This is outcome-free: it depends on entry days only.
   - HO's thresholds rest on 18-34 distinct shifts, which is coarse, and its 60-day verification (18 shifts) is degenerate (0 / 0).

## 5. Limits

- bn1h is survivor-selected (20 of 23 universe-L perps). Funding is not in net R.
- Sector labels are today's config/sectors.yaml (sector-cap arm only).
- The conditional and slot thresholds use proxies of the difference's noise: signal-exit R of both skews, as EDGE20 did. The true difference is expected to be less dispersed, and t is scale-free.
- Powers for both overlays are near the 5 % floor. Their in-sample verdicts will almost surely be inconclusive unless the effect is very large.
