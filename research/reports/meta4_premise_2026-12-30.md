# META4 premise D-META4-P: the sample, the frozen codes and the counts, before registration (2026-12-30)

**What this is.** The premise step (charter v3 PS-1) for META4, the pre-registered meta-study of the research programmes registered and recorded after META3's evidence snapshot. It is committed alone, before the META4 registration and before any META4 statistic on an outcome. Counts and codes only: no strict-survival count, no verdict tally, no rate, no calibration ratio and no test was computed.

- **Code:** `src/ai_trader/research/meta4/` (`common`, `codes`, `frame`, `premise`), frozen here. Tests: `tests/test_meta4.py` (13, offline, synthetic, pass).
- **Run:** `.venv/Scripts/python.exe -m ai_trader.research.meta4.premise` under the governor (light slot, 1 thread, `--mb 800`). Outputs: `data/research/meta4/premise.json` (git-ignored) and the committed per-id codes `research/reports/meta4_2026-12-30_codes.csv` (439 rows; no outcome column).
- **Read from git only.** Results file and registry at origin/main **93db090** (PIPELINE "CRYSESS done; META4 running", 2026-12-30 06:16 UTC). Rows recorded after it are never read. META3's snapshot is **584b153**; charter v3 was adopted at **7818fac** (2026-12-29 05:58 UTC).

## Seen before writing the codes (disclosed)

The analyst read META, META2 and META3 and their code, the PIPELINE done list, the commit messages of the programmes in scope (which state their verdicts), the ideation files' candidate CSVs, and the power and design sections of the 55 premise reports. So the analyst knows the programme-level outcomes in broad terms. No count, rate or test of the META4 sample's outcomes was computed. That is why the codebook is mechanical wherever possible: the ideation round's own `kind` and `judged_power` columns (written before any test), the registered priors, title labels and id prefixes. Two hand-coded tables (premise design change per programme; premise-stated power of each programme primary) come from the premise reports' design and power sections, are frozen here, and are graded exploratory.

## Sample

| item | count |
|---|---|
| registry keys added after 584b153 (at 93db090) | 544 |
| with at least one result row | 439 |
| without a row (forward / later reads, pending January data) | 105 |
| descriptive or exact-check ids (`D-`) with rows | 249 (never claims) |
| hypothesis ids with rows | 190 (layout: 112 clean-holdout only, 78 two segments; no id has two rows for one segment) |
| registered before charter v3 (MICRO, IDEATION-3: H-MIN-1, -1a, -1s, -2, -4, H-L2-MKH, H-L2-OFIX) | 7 (reported, outside the charter-v3 population) |
| not run (a row says run false, gated or void: MEC-MAE-MARK, MEC-XT-LEAD, MON-SWEEP-TAKE) | 3 (outside every denominator) |
| **charter-v3 population P** | **180 claims in 50 programmes** |

The brief expected about 35 programmes from LIQGATE onward. The registration rule ("registered and recorded after META3's snapshot") also takes in the 12-29 morning programmes that followed META3 directly (GATEAUD, COSTAUD, READAUD, REPL, COSTTRT, REPL-2, DESKAUD-2, RISKTRT, REPL-2b, COSTREP, MODELRISK, XVREP, D3X, RULELIVE, SIGREP, OLDREAD, STOPTAPE, MARKSTOP, PKTAUD). They are kept: they were run under charter v3 and are exactly the population META3's caps were meant to price.

## Claim kinds (rule order in `codes.py`)

1. registered prior at most 0.02, so incremental ("X beyond Y's history"): 2 ids;
2. a title label (post hoc re-test, monetisation, own structural, mechanical audit): 11;
3. the ideation CSV `kind`: 125;
4. "Arm of X" / "Secondary: X", so the parent's kind: 13;
5. the id prefix (AUD / MRA / RL audit; REP / OLD replication; TRT / COST trait; MEC mechanical; OSA own structural; MON monetisation): 29.

| kind (META3 cap) | n | programmes | two segments | clean-holdout only | summed priors | mean prior |
|---|---|---|---|---|---|---|
| desk audit (0.30) | 54 | 20 | 30 | 24 | 9.12 | 0.169 |
| replication (0.20) | 45 | 21 | 25 | 20 | 8.13 | 0.181 |
| trait (0.15) | 34 | 22 | 13 | 21 | 4.75 | 0.140 |
| mechanical (0.10) | 31 | 19 | 2 | 29 | 3.10 | 0.100 |
| own structural vs alternative (0.10; 0.20 with HO power >= 0.5) | 10 | 9 | 6 | 4 | 1.21 | 0.121 |
| monetisation (0.03) | 3 | 3 | 1 | 2 | 0.09 | 0.030 |
| incremental, "X beyond Y's history" (0.02) | 2 | 2 | 1 | 1 | 0.04 | 0.020 |
| post hoc re-test (0.03) | 1 | 1 | 0 | 1 | 0.03 | 0.030 |
| **all** | **180** | **50** | **78** | **102** | **26.47** | **0.147** |

- No registered prior is above its kind's cap (compliance 180 / 180).
- The two "X beyond Y's history" ids are AUD-SIG-YOUNG (a pooled age-bucket sigma beyond the coin's own sigma, re-kinded by SIGAUD's premise) and H-REP-WS05-10-NP-BTC (a coin's own liquidations beyond BTC's jump state).
- META's frozen codebook (unchanged, via `meta2.common.code_ids`) on P: persistence persistent 65, near-martingale 29, mixed 26, na 60; claim type effect 110, diagnostic 60, null 10.

## Ideation power and premise power

- 156 of the 180 ids match an ideation candidate; 137 carry a `judged_power` (IDEATION-4, the 12-29d round, has no such column).
- **48 programme primaries.** For 37 of them both the ideation's judged power and a premise-stated power exist. The premise power is the binding segment or part power stated for the primary at its pre-stated or plausible effect, at the premise's central assumption; a range becomes its midpoint.
- Not stated as a number in the premise: H-TRT-JMP2, MRA-SIG-2 ("below 0.5"), AUD-TRIG-NET, MEC-LQ-STOPSLIP, REP-RV4-LEG-3S (0.95 at 1.5 bp, 0.25 at the 1.0 bp bar), TRT-WKND-COIN ("below 0.5"), REP-VOV-ALLPERP ("about 0").
- The table is in `codes.PREMISE_POWER` and `premise.json`. These are pre-registration quantities, so the ratio table D-META4-7 is descriptive by construction: it was seen while it was built.

## Premise design changes (hand codes, `codes.PREMISE_CHANGED`)

- Rule: 1 if the premise states at least one material change to the registered design relative to the ideation (statistic, universe or units, split or halves, controls, thresholds or verdict rule, or an id voided or added on premise facts). A corrected power figure, IP-1 later reads, an implementation detail or a prior change alone do not count.
- **Programmes: 31 changed, 18 unchanged, 1 without a premise step** (READAUD, registered directly; MICRO is pre-v3). **Ids in P: 107 in changed programmes, 64 in unchanged ones, 9 READAUD ids uncoded.**

## Overlap with the DESKCAL process reads (H-PROC-1..4)

META3 kept clear of PROC's population (ids first resolved at or after 2026-12-29 12:00 UTC). META4's population is mostly inside it.

- **PROC's reads are frozen code with fixed verdict rules,** so seeing these rows cannot change them. META4 does not run `deskcal.proc` reads, and its statistics differ:
  - H-PROC-2 uses META's frozen codebook, its own strict rule and half the priors;
  - META4 uses META3's strict rule, the registered priors and charter-v3 kinds.
- **`deskcal.proc.status()` (counts only; it reads the working tree):**
  - population 282;
  - H-PROC-3 upper bound 45 ids with IS and HO rows (needs 20);
  - H-PROC-4 upper bound 9 (needs 40);
  - H-PROC-1 0 resolved post hoc reads;
  - H-PROC-2's counter shows 0 post-META2 ids. That looks like a working-tree registry offset issue in `status()`. It is flagged for the desk and not investigated here.
- PROC-3 may already be readable. That read is the desk's call.

## Process window

- 66 diary entries of kind `mistake` between 584b153 (2026-12-29 05:39 UTC) and META4's start (2026-12-30 06:16 UTC).
- They are classified in the run, by the frozen regexes in `codes.MISTAKE_TYPES`.

Nothing was downloaded. Nothing was written to the lake, config, crates, desk loops, the engine or the charter files. No process was touched.
