# CRLEAD premise: LEADS' cascade census and FRAGIL's breadth series reproduce exactly; a burst is two same-side stops in one 4h bar, the no-signal centre is negative, and the near-placebo rule needed a far-shift family (D-CRLEAD-P)

**Chain.** IDEATION-25 2027-01-02d (d9ee6dd), programme 7 CRLEAD, charter v4. This is the premise D-CRLEAD-P. It is committed alone, before registration and before any CRLEAD statistic: no mean of the signed basket move at a real burst, and no QLIKE with short-crowding breadth on any 2027 row (none exists yet), has been computed.

- **Code.** `src/ai_trader/research/crlead/` (common, premise, run, later). `common.py`, `run.py` and `later.py` are pinned at this commit (sha16 in premise.json; the run and both reads refuse if they change). Tests: `tests/test_crlead.py` (8, offline).
- **Outputs.** `data/research/crlead/` (premise.json, premise_rb1.json, premise_census.json, premise_nulls.json, premise_nulls.npz, premise_forward.json, premise_laterpath.json; about 150 KB).
- **How it ran.** Governor light slot, `--mb 800`, 1 thread, 08:55-09:12 UTC. Nothing was downloaded. No lake write. No config, crate, desk code, scripts/ops, frozen code, engine, gate, loop or process was touched.
- **Checks.** 13 / 13 pass.

## 1. RB-1 reproductions (all exact)

| what | reproduced | stored |
|---|---|---|
| EDGE20's closed trades by entry era E1 / E2 / E3 / HO | 560 / 469 / 790 / 131 | 560 / 469 / 790 / 131 |
| **LEADS' Binance cascade census** (leads.common's frozen pairs, same-bet classes, states, labels and R72 finiteness), every field of every cell (IS, E1, E2, E3, HO) and arm ('lab', 'all', 'lab_nobb') | stop events IS 999; cascade / one-stop states IS 434 / 1,906 (87 cascade closes); E1 142, E2 78, E3 214, HO 20; 5,202 states | identical, 0 mismatches |
| **FRAGIL's B_f and p10 breadth (B_s) series** (fragil.data.build('bn') rebuilt) against data/research/fragil/panel.parquet | bf and bf10: 7,479 rows, 6,327 finite, equal with NaN positions; nfund and t equal; panel sha16 9d69f901b78e3f1a unchanged | identical |
| Ledger families (ledger.family_of on origin's trials.yaml) | DESKAUD -> FORECAST (LEADS' label, the burst ids); macro_models -> FORECAST (FRAGIL's label, the forward id); n_trials FORECAST 1,791, PROGRAM 14,151 | |

## 2. Census (counts only)

**The threshold.** Among the 726 IS 4h bars with at least one universe-L spec A stop, the per-bar count has q50 1, q75 1, **q90 2**, q95 3, q99 5. The registered clause ("the premise fixes the count at the IS 90th percentile") therefore gives **K = 2**. The ideation's illustrative "at least 4" is about the 99.7th percentile: only 21 IS bars reach four stops (E1 3, E2 7, E3 11, HO 0). With K = 2 and the 75 % dominance filter, a burst is two or more stops in one bar, all or nearly all on one side. On a 20-coin universe where 13-17 alts sit in the btc_beta class, that is a market move through several stops, but it is a lower bar than the word 'burst' suggests. K = 3 (q95) is a pre-stated arm.

| cell | bursts | longs stopped / shorts stopped | episodes (closes < 72 h apart) | 30-day blocks | bars with n >= K | no-dominance bursts |
|---|---|---|---|---|---|---|
| **IS (E1-E3)** | **167** | 104 / 63 | 121 | 58 | 172 | 168 |
| E1 2021-22 | 44 | 28 / 16 | 38 | 20 | 46 | 45 |
| E2 2023-24H1 | 50 | 32 / 18 | 38 | 18 | 52 | 50 |
| E3 2024H2-26H1 | 73 | 44 / 29 | 45 | 20 | 74 | 73 |
| HO 2026-07 .. 12-25 | **9** | 5 / 4 | 8 | 5 | 10 | 9 |

- The dominance filter keeps 97 % of bars with n >= K. Eight E1 bursts (January 2021) have no vol state yet (the basket's 720 h sigma needs 90 days of history): they enter the statistic but have no placebo shift (9 of 121 IS episodes lack an admissible shift).
- **Cost.** A 72 h basket round trip with every constituent traded at taker plus slip (5.5 + 2.0 bp per leg, config read only) costs 15 bp of log return. The basket's ex-ante sigma_72 at IS bursts is 6.3 % (q10 4.5 %, q90 9.1 %), so the cost is **0.024 sigma_72** (q10-q90 0.016-0.034), not the 0.1-0.2 the ideation guessed.
- **Bybit-only arm.** On BYSTREAM's frozen stream with SPECLIQ's frozen basket, K = 5 (its own IS q90), 203 IS bursts (97 long-stopped), 51 HO.

## 3. PS-1(d): the real-design nulls, and one fix made before registration

The statistic is M = mean y over bursts, y = -s x the basket's 72 h log move / sigma_72 (s = +1 when longs were stopped). Families (1,000 worlds each): placebo bursts (whole burst episodes moved by k whole weeks, k in +-1 .. +-13, same era, same vol tercile at the first close, no shifted close within 72 h of a real burst, the real stopped sides kept), raw and centred; a centred whole-block bootstrap (30-day blocks). In the premise the bootstrap is a proxy built from placebo worlds' values on the real blocks, so the real y was never read; the run uses the real y's bootstrap.

**Premise finding 1: the no-signal centre is negative, and moves with the regime.** The near-placebo worlds centre at **-0.085 sigma_72** in IS (sd 0.082): 62 % of bursts stop longs, so y is mostly a short basket position, and the basket drifted up in the weeks around the bursts. The CHML lesson holds here: the side alone gives the no-signal centre. A naive 'M > 0' rule would falsely pass 17.7 % of placebo worlds in IS (39 % in E3, 72 % in HO), and a bare CR1 t at +-1.645 falsely contradicts 27 % in IS and falsely passes 28 % in HO.

**Fix 1 (disclosed): a far-shift placebo family.** The first out-of-design check moved episodes by 14-26 weeks instead. Against the ideation's lines (near placebo plus bootstrap) those far worlds **falsely passed 34.7 % in E1 and 26.6 % in HO and falsely contradicted 18.4 % in E3** (IS 4.9 % / 0.6 %). Their centres differ from the near ones (E1 +0.20 vs -0.12; E3 -0.14 vs -0.03): the centre depends on which drift regime a shift lands in. The registered lines therefore add the far-shift placebo (raw and centred) as a fourth and fifth family. The held-out check is a placebo without the vol-state match (centre -0.038 IS). Under the fixed lines its false rates are 0.3 % / 0.7 % in IS and at most 4 % in every era and in HO.

| cell | near / far placebo centre | **fixed placebo lines lo / hi** (the run adds the real bootstrap) | bootstrap proxy q05 / q95 | held-out false pass / contra | naive M > 0 false pass |
|---|---|---|---|---|---|
| **IS** | -0.085 / -0.003 | **-0.223 / 0.137** | -0.126 / 0.129 | 0.3 % / 0.7 % | 17.7 % |
| E1 | -0.118 / +0.201 | -0.375 / 0.559 | -0.269 / 0.280 | 0 / 1.0 % | 21.3 % |
| E2 | -0.123 / +0.011 | -0.304 / 0.184 | -0.203 / 0.184 | 0.3 % / 4.0 % | 11.3 % |
| E3 | -0.030 / -0.143 | -0.357 / 0.232 | -0.228 / 0.250 | 1.0 % / 0.7 % | 39.3 % |
| **HO** | +0.107 / +0.145 | **-0.597 / 0.747** | -0.447 / 0.277 | 0.3 % / 0 | 71.7 % |

**Power** (y planted at +delta above the no-signal centre; noise from each centred family; the minimum over the near and far centres; DCHK22's 0.5 haircut for market-level concurrent states):

| cell | +0.10 sigma_72 | +0.20 | +0.30 | x 0.5 at +0.20 / +0.30 | planted above zero (+0.10 / +0.20 / +0.30) |
|---|---|---|---|---|---|
| IS | 0.007 | **0.32** | 0.81 | **0.16** / 0.41 | 0.24 / 0.76 / 0.98 |
| HO | 0.001 | 0.008 | 0.04 | 0.004 / 0.02 | 0.00 / 0.00 / 0.01 |

The ideation's realistic power was 0.20; the premise gives 0.16 at +0.20 sigma_72 after the haircut.

## 4. The forward id (OSA-SHORTBR-TAIL-F)

- **Data path.** All 23 universe-L coins already have Bybit funding prints for 2027 in the lake (5 each, one coin 9). The 'lake' panel as of now builds from the frozen fragil.data code: 6,170 common rows from 2021-05-14, 549 in 2026 H2. B_s is the stored bf10 column, the p10 arm FRAGIL printed: IS t 1.64, HO t 2.07, seen, which is why only 2027 is clean.
- **Regressor checks (no target).** ADF p < 1e-20, KPSS p > 0.10 (stationary). VIF with the four HAR terms at most 3.44. Mean 0.103, sd 0.139, zero in 36 % of rows.
- **Lines.** The registered rule recomputes its lines on the 2027 window at the read: B_s circularly shifted by >= 1 year, and equal-accuracy pairs from AAFT and shift worlds. For reference, 1-year blocks of the 2021-26 panel give pass 1.495 / contra -1.957. Size on those blocks is 4.2 % (shift) and 5.1 % (equal accuracy). A bare 1.645 gives 2.5-2.9 %.
- **Power** (FRAGIL's planted AAFT worlds, 1-year blocks): 0.09 / 0.17 / 0.55 at partial correlation 0.05 / 0.10 / 0.20, or 0.04 / 0.09 / 0.28 after the haircut.
- **Read** on or after 2028-01-10 (later.read_shortbr, frozen here; data-failed below 600 rows, 8 basket constituents or 8 funding coins, or if FRAGIL's pinned code changes).

## 5. IP-1

- **DIR-STOPBURST-BASK:** HO power at +0.20 sigma_72 is 0.008 (9 bursts), below 0.5, so **DIR-STOPBURST-BASK-L** is added. It reads calendar-2027 bursts (c in 2027-01-04 .. 12-28) on the lake's Bybit universe-L bars: edge19.later.bybit_stream as of 2028-01-08, walked at k 4.0 from 2026-09-01. K is the premise's, the lines are recomputed on the window, and it reads on or after 2028-01-15 (later.read_burst, frozen here). The IS rate is about 30 bursts a year, so expect about 30; the read is data-failed below 15. Its power is near the HO's, so it matters mainly pooled with the parent.
- The data path was exercised as of now (counts only): 23 symbols; 55 stops from 2026-09-01 to 2027-01-02; one burst in November-December 2026; vol state and target defined on every close of that window.
- **OSA-SHORTBR-TAIL-F** is forward by construction (calendar 2027).

## 6. Pricing, families, what was seen

- **DIR-STOPBURST-BASK:** direction (a mean return claim), analyst 0.20 -> 0.067 -> cap **0.03**. It is a seen neighbour: LEADS showed the basket hedge removes the open-trade cascade gap. **OSA-SHORTBR-TAIL-F:** X beyond Y, 0.15 -> 0.05 -> cap **0.02**. **DIR-STOPBURST-BASK-L:** 0.03. D-CRLEAD-P is descriptive.
- **Families:** DESKAUD (burst ids) and macro_models (forward id), both -> FORECAST. Holm within CRLEAD; Sidak at FORECAST and PROGRAM as harsh readings. tier3a is not eligible for the measurement reading. The direction id could be tier3a only after a clean holdout pass net of cost, and its holdout has power near zero.
- **Seen before writing:** LEADS' and FRAGIL's reports and stored results (the cascade gap is busy-close timing and 94 % btc_beta; the p10 breadth lead), plus this premise's counts, lines and powers. **Not computed:** any mean of y at a real burst (the run's first), any arm, any 2027 QLIKE.
- **Smoke.** run.py's code paths ran once with every outcome column replaced by t(3) noise. It printed keys only and saved nothing.

## 7. Mistakes (disclosed)

- The first rb1 pass compared FRAGIL's full file sha256 with its stored 16-character prefix. That was a false failure; the comparison was fixed and rb1 re-ran exactly.
- The vol-state coverage check was first written on the whole IS grid (0.93 < 0.95). That was miscalibrated: the relevant quantity is the bursts. It was rewritten before assemble (8 of 167 IS bursts lack a state).
- **One ungoverned interpreter call was attempted:** a `.venv` python with an empty heredoc, typed as a placeholder. The permission system refused it before it ran, so it read nothing and wrote nothing. Every data job ran under the governor.
