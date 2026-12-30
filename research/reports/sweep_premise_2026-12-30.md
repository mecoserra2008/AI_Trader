# SWEEP premise D-SWEEP-P (2026-12-30)

Programme SWEEP (IDEATION-12, research/ideation/2026-12-30a_candidates.md, programme 1; specs in 70a90e9) asks what predicts that a resting touch peg is filled by the sweeping candle, and whether a per-symbol taker list pays. This is its premise step (charter v3 PS-1 / RB-1), committed alone before the registration.

- **Seen before registering:** reproductions, counts, mechanics and placebo standard errors only. No SWEEP statistic was computed: no per-symbol share correlation, no markout difference in cluster minutes, no odds ratio, no forecast error, no D3 rate ratio and no Part B saving.
- **Inputs (stored tables only, read-only):** EXECCOST's peg_flags, pegx, events_peg_symbols and res.json; LIQCOST's clusters and liq_prints; XVBASIS's d3_states; COSTAUD's taker files; the IDEATION-12 exact checks D-SWEEP-RULE and D-LIQ-COV-PEG. The RB-1 rebuilds also read LIQGATE's flow_1m slim cache, the live gate's 1m cache and lake liquidations through the parents' own readers. Every source is sha256-pinned in premise.json.
- **Code:** src/ai_trader/research/sweep/ (common, data, premise, run, record), frozen in this commit. Tests: tests/test_sweep.py (12, offline).
- **Outputs:** data/research/sweep/ (premise.json, frame.parquet).
- **Runs:** every part ran under the governor (light slot, 1 thread, `--mb 1000`, name sweep). Nothing was downloaded, and no process, config, crate, engine, lake or archive file was touched.

## RB-1 reproductions (all gates pass)

| check | result |
|---|---|
| a. EXECCOST MEC-AS1-PEGFILL rebuilt from pegx / peg_flags with its own estimator and seeds | D = -1.49996 / -2.63479 bp; bands, bootstrap p, analytic p, CR1 SE, G (471 / 1,771), counts, share (0.32578 / 0.34287) and cost per average fill (-0.4887 / -0.9034 bp): all equal to res.json |
| b. EXECCOST's five AS1 flags rebuilt from events_peg_symbols with `execcost.common.annotate` | equal on all 609,896 peg rows |
| b. The sweep flag (an AS1 event against the side at the fill candle f) and the pre-posting count, recomputed by a plain loop | equal on 3 symbol-days (ETH, ALGO, BTW on 2026-12-09; D-SWEEP-RULE's crypto picks). Every sweep fill is a filled fill_adv fill |
| c. D-SWEEP-RULE | reproduced peg_flags / pegx; premise confirmed. Touch / queue-safe per-fill cost -0.345 / -0.525 bp, ratio **0.656** (the scale for any per-fill term) |
| c. D-LIQ-COV-PEG | every fill inside LIQCOST's window is in a covered minute (A and B: 100 %) |
| d. LIQCOST cluster minutes rebuilt with `liqgate.data.cluster_minutes` on LIQCOST's coverage rule | equal on HYPE 2026-11-21 (18 minutes), BTC 12-09 (27) and MOVR 12-16 (21), and over each symbol's whole window |
| e. XVBASIS D3 states rebuilt with `xvbasis.d3xv.bybit_states` | equal on BTC 11-25, SOL 12-10 and ZEC 12-20 (ratio, elevated, state_ok, proxy_on), and elevated is equal on every minute of the three coins |
| h. Metric sanity on synthetic extremes | sweep flag, counts, Spearman, MH OR, conditional logit, MH RR, MAE ratio, trailing window and empty draws all behave |

## Counts (crypto live-tier pegs; parts are H-AS1's split at 2026-12-03)

**Sweep share of fills** (an AS1 event against the side at the fill candle):

| tier | Part A | Part B |
|---|---|---|
| liquid | 12.1 % of 6,184 (9 symbols) | 13.8 % of 26,310 (12) |
| mid | 18.7 % of 16,262 (34) | 20.0 % of 75,823 (57) |
| illiquid | 24.1 % of 29,123 (52) | 24.0 % of 199,701 (132) |
| TradFi stock / ETF | 17.1 % of 49,964 | 19.0 % of 98,136 |

- Pooled crypto: 20.9 % (A) and 22.1 % (B).
- Sweeps are 64 % of EXECCOST's 30 s adverse-candle fills (whose share is 33 / 34 %). The ideation's sweep share of 33-34 % referred to that wider window.

**Coverage of the days.** Crypto live-tier peg rows exist on 33 days: 9 in Part A (11-09, 11-10, 11-14 .. 11-17, 11-27, 11-29, 11-30) and 24 in Part B. The tiers need a covered previous day. Day-cluster bootstraps in Part A therefore rest on 9 days, and on 5 target days for OSA-SWEEP-OWN.

**Per id:**

- **TRT-SWEEP-SHARE.** 62 symbols have at least 30 fills in both parts, against about 150 in the ideation. All 62 also have at least 100.
- **MEC-SWEEP-LIQ:**
  - Fills in a cluster minute: 310 of 51,492 (0.60 %, Part A) and 1,133 of 301,684 (0.38 %, Part B).
  - Symbol-days with both kinds of fill: 103 / 430.
  - By cluster side, adverse / same: 151 / 159 and 546 / 587.
  - Fills within 60 minutes after a cluster: 5,828 / 23,394.
  - Sweep fills with a liquidation print inside the fill candle: 57 / 435.
  - TradFi: 25 / 89 fills in cluster minutes (descriptive only).
- **MEC-AS1-CLUSTER.** Share of decision-sides with K = 0 / 1 / >= 2 adverse events in the 5 minutes before posting:

  | part | K = 0 | K = 1 | K >= 2 | strata with both groups |
  |---|---|---|---|---|
  | A | 28 % | 21 % | 51 % | 469 symbol-days |
  | B | 23 % | 22 % | 55 % | 1,771 symbol-days |

- **OSA-SWEEP-OWN.** Eligible target symbol-days (>= 10 fills, and >= 10 fills in the trailing 3 days inside the part): 250 (A, 5 days) and 1,574 (B, 23 days).
- **MEC-SWEEP-D3:**
  - H-AS1's Part A holds only 3 D3-valid peg days. XVBASIS's states start on 11-20 and are often invalid before 12-04, and the peg rows have gaps. The id therefore takes its own split at **2026-12-15**, COSTTRT's sensitivity split. This was decided from these counts, before any statistic.
  - With that split: A has 81,604 decision-sides over 13 days (98 symbols, elevated 39.9 %); B has 112,886 over 14 days (114 symbols, 41.1 %).
  - Rows by state source: 36,542 from the 11 coins' own states, 223,430 on the BTC fallback.
  - Excluded: 66,976 rows of pool symbols outside the 11 coins (their own entries are not stored) and 65,482 rows where a proxy entry would be live.
- **MON-SWEEP-TAKE.** The Part A rule switches **1 of 63** crypto symbols: SEIUSDT, with a Part A margin of +0.0002 bp, which is a tie. That symbol has 866 Part B decision-sides on 5 symbol-days. TradFi switches 0 of 31. The flag arm (Part A share at least 10 points above the tier's) selects 7 symbols.

## Placebo pilots and power (standard errors only)

| id | placebo | SE (A / B) | power at the stated effect (A / B; joint) |
|---|---|---|---|
| MEC-SWEEP-LIQ | clusters shifted +1 day | 0.58 / 0.41 bp | D = -1.5: 0.67 / 0.89; 0.59 |
| MEC-AS1-CLUSTER | K from 24 h earlier | ln OR 0.032 / 0.012 | OR = 2.0 (the ideation's 0.33 -> 0.5): 1.0 / 1.0 |
| MEC-SWEEP-D3 | states shifted +1 day | ln RR 0.032 / 0.026 (day bootstrap) | RR = 1.5: 1.0 / 1.0 |
| OSA-SWEEP-OWN | another symbol's trailing share (same tier-day) | ratio 0.062 / 0.021 | ratio 0.7: 0.95 / 1.0 |
| TRT-SWEEP-SHARE | Fisher, n = 62 | — | rho 0.6: 0.85; partial 0.4: 0.79; joint 0.67 |
| MON-SWEEP-TAKE | Part A SE projected to B's 5 symbol-days | 0.37 bp | 0.5 bp: 0.39 |

What this means for the registration:
- **IP-1.** Every id that runs has a joint power of at least 0.5 at its stated effect, so no later read is registered. At a material bar itself the power is 0.5 by construction, which is why each stated effect sits above its bar.
- **MON-SWEEP-TAKE run gate** (registered with the block): the id runs only if at least 3 symbols switch and the Part B power at 0.5 bp is at least 0.5. Both fail, so it is closed, not tested (`run: false`), with no later read. That 62 of 63 symbols are cheaper to peg in Part A is itself the answer to the decision: no per-symbol taker list at our fee tier.

## Charter notes for the registration

- **Priors:** min(analyst / 3, v3 cap):
  - TRT-SWEEP-SHARE 0.15 (trait);
  - MEC-SWEEP-LIQ, MEC-AS1-CLUSTER and MEC-SWEEP-D3 0.10 (mechanical);
  - MON-SWEEP-TAKE 0.03 (monetisation);
  - OSA-SWEEP-OWN 0.10 (own-history versus alternative).
- **Why OSA-SWEEP-OWN is not an 'X beyond Y's history' claim (cap 0.02).** Its forecaster is the symbol's own trailing sweep share, and its comparator is the tier mean, so no outside conditioner is involved. Its Part B power is at least 0.5, so the charter allows up to 0.167. It is kept at 0.10 because the parts are an internal split in one regime (5 Part A target days), not a holdout, and META3 found two-segment measurement claims 2.7x optimistic.
- **Per-fill terms** derived from any SWEEP result are sized at the touch rule (x 0.656).

## Deviations and fixes (before any statistic)

- **MEC-SWEEP-D3's split** moved to 2026-12-15 (see the counts above).
- **The IP-1 stated effects were first set at the material bars,** where power is 0.5 by construction, so CLUSTER was flagged for a later read. They were reset to the ideation's expected sizes before registration.
- **MON-SWEEP-TAKE.** A "touch-rule haircut" arm was dropped before registration. The peg-versus-taker saving is measured from the decision mid, so it contains no post-fill markout. The sweep penalty therefore does not enter it.
- **Run code smoke-tested** end to end on the real joins with randomised sweep flags and markouts. Nothing was stored, and no target number was produced.
