# FACT SHEET: the AI_Trader pre-registered research programme (2026-11-07 .. 2026-12-28)

Compiled 2026-12-28 (UTC) at git HEAD `a0115d0` for the academic paper `research/papers/2026-12-28_program/`. Read-only: no study was re-run, nothing was downloaded, nothing in `data/` was written. Every number carries its source: a report path and section, a result row (`L<n>` = line number in `research/hypotheses_results.jsonl`), a data file, or a commit hash. Segments: **IS** = `llm_in_sample` (before 2026-07-01), **HO** = `clean_holdout` (from 2026-07-01). Signs are copied as written; nothing is rounded beyond the source.

**Correction (2026-12-29, after `review/paper_check.md` §0).** The counts above were first compiled from an uncommitted working-tree copy of `research/hypotheses_results.jsonl` that lacked one committed row (H-XT-7, HO, inconclusive, committed in `c3565fa`) and had about 240 lines reordered. The programme counts, Table 6.1 inputs, the XT block row and the ledger totals in this sheet and in `tables/` were re-derived from the committed file at `a0115d0` (3,863 rows; 1,798 tested; 1,652 with a segment verdict; ledger PROGRAM 13,268, RV 2,301). The `L<n>` line citations below still refer to the working-tree ordering and may be off by up to about 240 lines; cite rows by identifier and segment.

Machine-readable tables (same folder, `tables/`):

| file | content |
|---|---|
| `overview_counts.json` | registry / result counts, verdict counts by segment, forward-read ledger summary, non-standard label rows |
| `verdicts_by_segment.csv` | verdict × segment, all rows and latest row per (id, segment) |
| `is_ho_combinations.csv` | per tested id: latest IS verdict × latest HO verdict |
| `blocks.csv` | per registration block (id prefix): ids, tested, IS/HO verdict mix, ledger family |
| `trials_by_family.csv` | trial counts N per research family (`ai_trader.research.ledger.n_trials`) |
| `forward_reads.csv` | all 174 forward-read ledger entries (status, read date, post hoc flag, P(success given null)) |
| `meta_base_rates.csv` | META / META2 survival base rates (transcribed) |
| `book_v1_variants_metrics.csv`, `book_v1_variants_per_year.csv`, `book_v1c.json` | Book v1 / v1b / v1c / v1cP backtest metrics, construction, de-biasing, forward odds |
| `forward_evidence.json` | paper AI book, live harness trades (no balances), Book v1 forward marks |
| `primary_hypotheses_*.csv`, `backtests_*.csv` | per-programme primary hypotheses and strategy backtests (section 4/5) |

---

## 1. Programme overview

### 1.1 Dates and volume

| quantity | value | source |
|---|---|---|
| first result row | 2026-11-07T17:16:56Z (H-W1, IS and HO) | `L1`, `L2` |
| first commit containing the registry | `a69a940` 2026-11-08 (initial import; the first registrations predate git) | `git log -- research/hypotheses.yaml` |
| last result row in this snapshot | 2026-12-28T01:40:58Z (H-OF7, HO) | `L3862` |
| commits touching the registry | 166 | git log |
| registered ids | **2,011** (1,901 `H-` hypotheses, 110 `D-` descriptive/decision ids) | `research/hypotheses.yaml` |
| registry `family` labels | 503 | registry |
| registration blocks | 239 id-prefix blocks (atlas rule `scripts/build_atlas.py:block_of`); 180 pending-draft files in `research/hypotheses_pending/` | `tables/blocks.csv` |
| tested ids (≥ 1 result row) | **1,798**; untested 213 | results file |
| result rows | **3,863**: IS 1,605; HO 1,755; pooled 493; non-standard segment labels 10 (`llm_in_sample+clean_holdout` 8, `exploratory (perps...)` 2) | `overview_counts.json` |
| rows with a non-standard verdict or segment label | 30 (e.g. "descriptive", "supports (3a tier)", "information"); written outside `hypotheses.record()`, which only accepts supports / contradicts / inconclusive and segments IS / HO / pooled | `overview_counts.json: nonstandard_label_rows_list` |
| research families (ledger) | 12 + residual OTHER | `research/ledger/trials.yaml` |

Note on the registry `status` field: 1,983 entries still say `proposed` and 28 `testing`; the field is not maintained. Use the results file for status.

### 1.2 Verdict counts

**All rows** (`tables/verdicts_by_segment.csv`):

| segment | supports | supports (3a tier) | contradicts | inconclusive | other label |
|---|---|---|---|---|---|
| IS | 304 | 2 | 446 | 845 | 8 |
| HO | 265 | 2 | 382 | 1,097 | 8 |
| pooled | 87 | | 160 | 246 | |
| other segment labels | 1 | | 7 | 2 | |

**Latest row per (id, segment)** (the META resolution rule):

| segment | supports | supports (3a) | contradicts | inconclusive | other |
|---|---|---|---|---|---|
| IS | 292 | 2 | 409 | 786 | 8 |
| HO | 252 | 2 | 359 | 1,017 | 8 |
| pooled | 70 | | 138 | 218 | |

**Per id, all segments combined** (agree → that verdict; disagree → "mixed"): supports 217, supports (3a) 2, contradicts 306, inconclusive 828, **mixed 436**, other 8, **no result 214** (sum 2,011). "Mixed" here means any disagreement between segments, including supports vs inconclusive.

**IS × HO combinations** over the 1,798 tested ids (latest rows; `tables/is_ho_combinations.csv`): inconclusive/inconclusive 650; contradicts/contradicts 224; **supports/supports 155**; contradicts/inconclusive 149; (no IS or HO row, pooled only) 136; supports/inconclusive 120; HO only inconclusive 97; inconclusive/contradicts 81; inconclusive/supports 42; HO only contradicts 41; contradicts/supports 29; HO only supports 26; **supports/contradicts 13**; IS only inconclusive 13; IS only contradicts 7; IS only supports 4; others 8.

META's frozen sample (988 effect claims with both verdicts, at results commit `2c005f0`, 3,227 rows) had: inconclusive/inconclusive 389, contradicts/contradicts 170, contradicts/inconclusive 114, supports/supports 101, supports/inconclusive 81, inconclusive/contradicts 65, inconclusive/supports 31, contradicts/supports 27, supports/contradicts 10 [`meta_2026-12-26.md §2`].

### 1.3 Survival rates (META / META2 definitions)

Definitions [`meta_2026-12-26.md §2`]: **Y_strict** = IS supports and HO supports, or the §3a tier (a 3a verdict or metric flag, with the HO not contradicting). **Y_soft** = HO supports. Sample **S** = effect claims with an IS and an HO verdict (null/negative and descriptive claims excluded); latest row per (id, segment). Codebook: deterministic regex rules plus a blind manual pass (codes sha256 `cc243237...`, 18 id-level overrides). Inference: family-cluster bootstrap (B 2000) of an L2 logistic regression; 109 family clusters in S, Kish effective number 60.5, ICC 0.096, design-effect n_eff ≈ 556 of 988.

| sample | n | strict survival | soft (HO supports) | source |
|---|---|---|---|---|
| META S (registry at 1,664 → 1,673 ids; 1,456 tested) | 988 (109 clusters) | **10.5 % [8.8, 12.6]** (104 survivors in 50 clusters) | 15.6 % [13.6, 17.9] (S_ho n 1,088) | `meta_2026-12-26.md §2, §8` |
| META null/negative claims | 44 | 34 % "survive" (null held) | | §2 |
| META diagnostic/descriptive | 131 | 24 % | | §2 |
| META2 S_new (250 new ids, rows 3,228..3,736 at `ed2b87e`) | 180 (16 clusters) | **5.6 % [3.0, 9.9]** (10 survivors) | 8.8 % | `meta2_2026-12-27.md` summary, §1 |
| META2 S_all | 1,168 | | | §3 |

Replication given an IS pass (exploratory): persistent targets 70 % (n 94) old vs 62 % (n 8) new; near-martingale 26 % (n 53) vs 22 % (n 9); all 53 % vs 42 %. IS pass rate 19.4 % → 13.3 %; HO inconclusive 59 % → 68 % [`meta2 §1`, `meta §6`].

Base rates by target / source / stage (META2 §3, Wilson 95 %; full table `tables/meta_base_rates.csv`):

| feature | level | META (S_old) | new (S_new) | all (S_all) |
|---|---|---|---|---|
| target | direction | 25/494 = 5.1 % | 3/98 = 3.1 % | 28/592 = 4.7 % [3.3, 6.8] |
| | vol / risk | 55/297 = 18.5 % | 2/48 = 4.2 % | 57/345 = 16.5 % [12.9, 20.8] |
| | relative value | 17/113 = 15.0 % | 4/26 = 15.4 % | 21/139 = 15.1 % [10.1, 22.0] |
| | cost / execution | 7/84 = 8.3 % | 1/8 | 8/92 = 8.7 % [4.5, 16.2] |
| persistence | persistent | 17.6 % | 6.2 % | 15.6 % [12.6, 19.3] |
| | mixed | 7.3 % | 6.8 % | 7.3 % [5.0, 10.5] |
| | near-martingale | 5.1 % | 3.6 % | 4.9 % [3.1, 7.6] |
| source | internal | 13.6 % | 5.4 % | 12.0 % [10.0, 14.3] |
| | academic | 4.3 % | 1/9 | 4.6 % [2.4, 8.9] |
| | external strategy | 3.2 % | 0 ids | 3.2 % [1.1, 9.1] |
| | practitioner / social | 3.7 % | 0/3 | 3.5 % [1.0, 11.9] |
| stage | measure | 21.4 % | 6.1 % | 19.6 % [15.4, 24.6] |
| | monetise, standalone | 7.2 % | 6.2 % | 7.1 % [5.5, 9.2] |
| | monetise, overlay on a book | 4.8 % | 3.9 % | 4.5 % [2.2, 9.0] |

Other META facts: complexity tier low 8.3 % / mid 14.8 % / high 18.9 % (H-META-1 contradicts: M0 coefficient +0.354 [+0.139, +0.562]); the coefficient shrinks 64 % to +0.13 [-0.11, +0.34] once persistence is controlled; monthly+ horizon 3.4 %; cross-class breadth 0/28; vol-forecast risk uses 0/12 (META) → 0/21 counting every VOLMON use (META2 E6); vol trades 2/42 → 2/56; market making 2/50; execution 6/42 [`meta §4-§5`, `meta2 §3`]. Priors: META AUC 0.746 [0.682, 0.806], mean prior 0.30 vs hit rate 0.105 (gap +0.198); META2 new mean prior 0.147 vs hit 0.056 (ratio 2.6, gap +0.091 [+0.033, +0.165]), AUC 0.71 [0.58, 0.87] (D-META2-7 STILL-OPTIMISTIC). Frozen META M2 scored on the new ids: AUC 0.54 [0.29, 0.73] → FAILS [`meta2 §1-§2`].

META registered verdicts (H-META-1..9, block registered in `884953b`; evidence grade exploratory): H-META-1 contradicts; H-META-2 supports (marginal; +0.623 [-0.027, +1.257], one-sided p 0.029); H-META-3 inconclusive; H-META-4 inconclusive; H-META-5 supports (-0.685 [-1.402, -0.113], p 0.009); H-META-6 inconclusive; H-META-7 inconclusive; H-META-8 supports; H-META-9 supports (5/6 signs agree) [`meta §3`]. META2 registered in `13dae1b` (D-META2-1..12, D-META2-R; 13 descriptive pooled rows).

Exhausted / low-yield directions (D-META2-9; strict trading survivors): external strategies 4/150 (EXHAUSTED, upper 6.7 %); clock/calendar 1/48; option monetisation 3/85 audited; market making (VIP0) 5/99 audited; gamma/flow option signals 0/10; vol-forecast risk uses 0/21; relative value 5/84; trend per hypothesis 7/169 (all LOW-YIELD) [`meta2 §4`].

### 1.4 Trial counts N (`research/ledger/trials.yaml`, `ledger.n_trials`)

Rule: N_family(as_of) = Σ declared component counts k dated ≤ as_of + tested ids whose registry family matches the family regex and is not covered by a counted component; N_PROGRAM = Σ families + residual tested ids [`trials.yaml` header].

| family | N (LEDGER report, as of 2026-12-27) | N recomputed now for as_of 2026-12-27 | N as of 2026-12-28 | Σ declared k |
|---|---|---|---|---|
| TREND | 2,028 | 2,028 | 2,028 | see `trials_by_family.csv` |
| TREND_OVERLAY | 138 | 138 | 138 | |
| OPTIONS | 1,244 | 1,244 | 1,244 | |
| CARRY | 76 | 82 | 82 | |
| EXTERNAL | 866 | 866 | 866 | |
| CALENDAR | 196 | 196 | 196 | |
| RV | 2,295 | 2,300 | 2,300 | |
| MM | 4,894 | 4,895 | 4,895 | |
| FORECAST | 1,117 | 1,117 | 1,119 | |
| GEOMETRY | 107 | 107 | 107 | |
| DECISION | 3 | 3 | 3 | |
| XS | 60 | 60 | 60 | |
| residual OTHER | 142 | | | |
| **PROGRAM** | **13,166** (1,689 tested ids + declared grids) | 13,266 | **13,268** | |

The "recomputed" column differs from the report because ids recorded later on 2026-12-27 now count [`ledger_2026-12-27.md` summary]. 15 documented inconsistencies I1..I15 in programmes' own Ns (largest: TRENDSR's N 424 double-counts 189 trials, conservative) [`trials.yaml: inconsistencies`]. Programme lineage Ns: XTA 209; TRENDSR 424; BOOKX 216; INTAKE1 1,375; INTAKE2 1,497; COMPA 1,597; COMPB 1,932; INTAKE3 1,539; TRENDX 876; METALS 892; V11U 903; VOLTF 840; VOLMON 33; FUNDR 45/76; CASCADE 107/138; STRANGE1 65/105; CARRYX 60/64/70/74; OPTX 32; OPTW1 349/443/455; OPTW2 1,001; SVIX 1,020; OPTW3 1,140; O6FOMC 1,203; V1CH 13/424; PORT 1,000 (order of magnitude) [`trials.yaml: lineages`].

---

## 2. Protocol, exactly as implemented

### 2.1 Pre-registration mechanics

1. A block of ids is drafted as `research/hypotheses_pending/<BLOCK>.yaml` in the registry's own format: each id has `title`, `statement`, `rationale`, `test`, `success`, `prior`, `family` (and optionally `mechanism`, `notes`, `test_from`) [`docs/RESEARCH_PROTOCOL.md §2`; field counts: all 2,011 have title/statement/test/success/prior/family, 2,008 rationale, 268 mechanism].
2. `scripts/ops/append_hypotheses.py` (run under `governor.py lock registry`) validates the draft (parses, ids new, required fields `title, statement, test, success` present) and **appends it verbatim**, indented under the top-level mapping; it re-parses the registry and restores the old bytes if the structure broke [`scripts/ops/append_hypotheses.py` docstring and `main`].
3. The registry change is **committed alone, before any statistic of the block**; commit messages record "append-only, byte-identical prefix, yaml.safe_load OK" (CRLF preserved), i.e. the old registry is an exact byte prefix of the new one (examples: `fa78461`, `421053d`, `ae39979`; `shmm_b_2026-12-20.md` "registration 6ba7084 (CRLF kept, byte-identical prefix)"). Reports open with a provenance line naming the commit and what was seen before registering (e.g. `meta2 §Provenance`, `optw3`, `xfund`, `svix`).
4. **Recording is gated in code:** `ai_trader.research.hypotheses.record()` raises `KeyError` for any id not in the registry and only accepts segments `llm_in_sample | clean_holdout | pooled` and verdicts `supports | contradicts | inconclusive`; rows are appended to `research/hypotheses_results.jsonl`, never edited [`src/ai_trader/research/hypotheses.py: record`, `SEGMENTS`, `VERDICTS`]. Corrections are new rows (e.g. 21 CORRECTION rows from OPTW3-FIX) [`meta2 §6`].
5. Changing a hypothesis after seeing results means a **new id**, counted as an extra trial; post hoc ids are labelled `POST-HOC` in their titles (e.g. H-BOOKV1-Fb/Fc/FcP) [`RESEARCH_PROTOCOL §2`].
6. Failures are recorded ("An unrecorded failed test is data snooping") and every event goes to the append-only diary `research/diary/` [`RESEARCH_PROTOCOL §2, §4`].

### 2.2 The knowledge-cutoff split

- `config/settings.yaml: research.knowledge_cutoff: "2026-07-01"` with the comment "LLM training cutoff: data on/after this date is a clean holdout for LLM-generated hypotheses". The pinned model is `llm.model: claude-opus-5-5` (same file); its knowledge cutoff is June 2026, so 2026-07-01 is the first day it cannot have read about.
- Rationale [`RESEARCH_PROTOCOL §1`]: ideas proposed by the LLM are shaped by its training data about the test period, so IS ("Claude may have read about this period") is weak evidence and HO ("Claude cannot know what happened") is strong evidence that grows daily. PLAN §1 gives the parallel argument for why the LLM decision layer itself can never be backtested (non-determinism plus contamination).
- IS = dates < 2026-07-01; HO = dates ≥ 2026-07-01 up to each study's data edge (typically 2026-12-17..12-22). Signals are computed on the full history and P&L is then split by segment (avoids warm-up truncation) [`RESEARCH_PROTOCOL §3b`].
- "A holdout used for selection is in-sample": automated loops may select only on IS; the HO is read once per registered id [`RESEARCH_PROTOCOL §3b`]. Book v1's HO was used in component selection and is therefore labelled not clean [`docs/BOOK_V1.md §3`].

### 2.3 Verdict rules

- **Supported** = holds IS **and**, in HO, keeps its sign and passes a declared **one-sided test** at the registered level (5 % unless registered otherwise); right sign without the test = inconclusive; wrong sign = contradicts; fewer than `MIN_HOLDOUT = 8` HO observations = inconclusive [`RESEARCH_PROTOCOL §1`; `src/ai_trader/research/verdicts.py` docstring, `HOLDOUT_ALPHA = 0.05`, `MIN_HOLDOUT = 8`]. The one-sided p is stored as `p_one_sided` with `alpha`.
- This rule was tightened on **2026-11-27 (D7a)**; earlier HO verdicts were sign-only and are not rewritten; `research/reports/verdict_fix_diff_2026-11-27.md` lists those that would change.
- Each programme transcribes its success rule into a mechanical verdict function before results are inspected [`verdicts.py` docstring]; many blocks add programme-level rules (e.g. a discovery rule of BH q < 0.10 AND Romano-Wolf p < 0.10 AND second-venue sign AND walk-forward sign stability AND placebo in STRANGE1 [`strange1_2026-12-27.md` line 56]).

### 2.4 Statistical standards

- **Units.** P&L in risk units (position = signal / σ̂, fixed at entry), net of costs [`RESEARCH_PROTOCOL §3`]. House rules [`docs/ARCHITECTURE.md §1`]: log returns `r_t = ln(P_t/P_{t-1})`; vol-standardise `z_t = r_t / σ̂_{t|t-1}`; horizons in bars and vol units; **Student-t** errors by default (ν per asset by MLE, floored at 3, shrunk to the cluster ν; live sigma config ν 1h 3.80, 4h 3.53, 1d 3.57 [`settings.yaml risk_sigma.nu`]); robust estimators (median/MAD, Huber, Ledoit-Wolf); every model feature passes **ADF (reject unit root) and KPSS (fail to reject)**, else transform (difference/ratio → rolling z → rank → fractional differencing); PSI drift > 0.25 flags staleness; nonlinearity only via GARCH/EWMA, regime interaction, thresholds, quantile regression, shallow GBM as challenger; complexity budget OLS/Huber/logistic with ≤ 8 features. Dollar P&L uses simple returns, labelled (a disclosed deviation in PAYSCAN: diary 2026-12-27 line 522).
- **HAC / clustering.** Overlapping labels → Newey-West; panels → double-clustered (date and asset); cross-symbol pooling averages per timestamp (clusters by time) [`ARCHITECTURE §1.5`, `RESEARCH_PROTOCOL §3`]. Book reads use NW lag 10 on daily calendar returns × √365 [`docs/BOOK_V1.md §3`]. Effective sample size = regime episodes, with shrinkage `w = episodes / (episodes + κ)`, κ = `research.shrinkage_kappa` = 10 [`settings.yaml`].
- **Multiple testing.** Holm and Benjamini-Hochberg within families (e.g. INTAKE2 "0/42 cells pass BH q 0.10 (min q 0.376); Romano-Wolf 0" [`intake2_2026-12-24.md` line 129]); Romano-Wolf StepM where a joint resampling distribution exists (STRANGE1, INTAKE2, COMPB entry gates, RELX H-RELX-17; RELX R2a used Holm as the stand-in [`relx_r2a_2026-12-21.md` lines 87, 129]); Benjamini-Yekutieli in RELX R2a. Every variant counts in the trial ledger [`RESEARCH_PROTOCOL §3`].
- **Deflated Sharpe ratio.** "Deflate anything chosen from more than 5 variants" [`RESEARCH_PROTOCOL §3b`]; from 2026-12-27 N must come from `ledger.n_trials(family)` (META2 process rule 6) [`meta2 §6`]. Examples: V11 DSR 0.95 / 0.81 / 0.78 at N 13 / 424 / 903 using the 13-variant cross-trial variance 0.0157, and 0.98 at N 903 with the universe variance; TRENDSR reported 0.24 at N 424 (SR0 0.65) [`v11u §6`, `v1ch §4`]; O6FOMC DSR 0 at N 1,203; OPTW3 ≈ 0 at N 1,140.
- **Bootstrap.** Politis-Romano stationary bootstrap: paired block 5 for book reads [`H-BOOKV1-F test`]; block 20 days, 4,000 reps for V1CH / METALS / SQZH paired book comparisons [`v1ch §1`, `metals §3`]; 20,000 × 182-day paths for forward-read odds [`v1ch §6`]; mean block 7 days, 2,000 reps in SHMM-B [`shmm_b_2026-12-20.md` line 214]; family-cluster bootstrap B 2000 in META.
- **Walk-forward, purging, CPCV.** Validation is walk-forward only with purging and embargo when labels span bars [`ARCHITECTURE §1.5`]. CPCV is used where configuration grids are selected: e.g. VOLTF "CPCV (N 10, k 2, 9 paths)" with PBO, DSR and SPA on a 3,202-config set [`voltf_2026-12-13.md` lines 64, 220-251]; also WS16, TRX, DCX/DCXT, XSEW, ALTWK, SPREADS2 reports.
- **§3a book-candidate tier** (user decision 2026-12-22) [`RESEARCH_PROTOCOL §3a`]: a strategy failing the strict rule qualifies as a book candidate if one-sided p < 0.15 net of realistic costs, on the pooled universe or on one asset/asset class with an economic rationale, and with the same sign in walk-forward or holdout. Candidates are judged jointly: a candidate earns its place if it raises the book's net Sharpe or lowers its risk; the selection is itself tested out of sample (rolling/expanding walk-forward, declared allocator: equal-risk, HRP or shrunk mean-variance); the verdict is the walk-forward book's OOS Sharpe. Per-asset results are registered as their own ids with the parent trial count disclosed. Programmes implement this as a marginal walk-forward Δ Sharpe of the candidate inside Book v1c with a joint paired stationary bootstrap (e.g. METALS trade-off rule: Sharpe route IS ΔSR > 0 at p < 0.15 and HO ΔSR > 0; tail route on ΔES5 [`sqzh/metals §3`]). META2 rule 3 standardises a top-level `tier3a: true/false` metric field [`meta2 §6`].
- **Null models** must be explicit (e.g. reflection-principle baseline for CME gap fills, H-W4) [`RESEARCH_PROTOCOL §3`]; placebo dates and random-entry controls are standard in December blocks.
- **Survivorship** is disclosed: the research universe is today's survivors [`RESEARCH_PROTOCOL §3`]; quantified for Book v1c by V1CH/V11U (section 5).

### 2.5 Point-in-time data

- Every lake table is **bitemporal**: `event_ts` (what the row refers to) and `known_ts` (earliest time the system could have known it); reads filter `known_ts <= as_of` and keep the latest revision per primary key; revisions are new rows [`config/schema.yaml` header]. `Lake.read_asof(table, as_of, ...)` returns "rows knowable at `as_of`, latest revision per primary key" [`src/ai_trader/storage/lake.py:79-90`]. Principle 3 of CLAUDE.md: returning data after `as_of` is a bug.
- **LAKE-TIEBREAK** (2026-12-28, commit `0b27250`): one deterministic per-key order (known_ts DESC, then table completeness DESC, then every value column) in `storage/pit_order.py` (READER_VERSION asof-v2), used by every PIT reader; the Rust `lake_read` matches Python on a shared fixture [`pit_order.py` docstring; `PIPELINE.md` done table].
- Forward marks are first-seen and never back-dated (Book v1 forward marker) [`docs/BOOK_V1.md §7, §9`].

### 2.6 Cost models

| item | value | source |
|---|---|---|
| Bybit linear perps (VIP0) | taker 5.5 bp, maker 2.0 bp, slippage 2.0 bp per market leg | `config/risk.yaml costs`, `config/fees.yaml classes.crypto` |
| Bybit TradFi perps | maker 0.0 bp, taker 2.75 bp, slippage 2.0 bp | `config/fees.yaml classes.tradfi` |
| pegged limit entry (paper and live) | maker fee + 1.3 bp peg slip, 15-min window; exits taker + slippage | `config/risk.yaml paper_entry`; H-EXE1 (fills 1.1-1.6 bp beyond the decision mid) |
| spec A crypto trend streams | maker entry 2.0 bp + peg slip 1.3 bp; taker exit 5.5 bp + 2.0 bp slip; funding over the hold | `docs/BOOK_V1.md §1` |
| V11 futures | 1 tick + USD 2.50 per side, both legs on rolls | `docs/BOOK_V1.md §1` |
| carry cell | spot fee 10 bp, perp taker 5.5 bp, spread tiers, impact | `docs/BOOK_V1.md §1` |
| STRANGE1 round trip in liquid perps | 15 bp | `strange1` summary / PIPELINE |
| Deribit options | 0.03 % fee (MKOUT); real prints vs calibrated quoted-spread model | `svix_2026-12-27.md`; OPTW3 |
| live sizing | `risk_to_stop_usd` 1.30, `max_loss_per_trade_usd` 2.00, 20 entries/day, `daily_loss_stop_usd` 10, entry gate `min_net_expected_r` 0.10 | `config/risk.yaml live_small` |
| carry / basis / premium claims | must state excess over the T-bill (META2 rule 1) | `meta2 §6` |

Execution was itself tested: EXEC-V1C found execution moves v1c by at most ±0.02 Sharpe; the "17 % cost" share of trend gross was mostly funding [`PIPELINE.md` done table, `execv1c_2026-12-27.md`].

### 2.7 Forward reads and the forward-only LLM layer (context)

- The LLM decision layer is never backtested; it is measured forward against paired baselines (RANDOM_N, RULE_N, NO_TRADE) on the same candidate list, with shadow outcomes for untaken candidates [`docs/PLAN.md §1, §5`; CLAUDE.md principle 1]. Model id, prompt version and tool versions are pinned per session; changing any starts a new track record [`PLAN §4`]. Decision-layer reads H-AI1 (≥ 60 closed AI trades), H-AI2 are in the ledger (family DECISION, N 3).
- Forward reads of deterministic strategies and books are registered with fixed read dates and frozen specs; the ledger `research/ledger/forward_reads.yaml` holds 174 entries now (LEDGER report: 172 = 168 reads + 4 conditional) [`tables/forward_reads.csv`]. Status now: running 89, running_passive 32, not_started 23, blocked 10, read 10, stalled 3, not_tracked 3, conditional_resolved 3, conditional_void 1. **121 live**; of these 42 post hoc by registration, 42 selected after results, 37 ex ante. Expected false "successes" if nothing works: **5.70** over the 109 live reads with a P(success given null) (LEDGER report: 5.4 over 98 live edge reads); P(at least one) 0.997 under independence; `ledger.validate()` returns no problems [`overview_counts.json: forward_reads`; `ledger_2026-12-27.md` summary].

---

## 3. Data

### 3.1 Venues, instruments, frequencies, samples

| dataset | venue / source | instruments | frequency | sample on disk | used by (examples) | source |
|---|---|---|---|---|---|---|
| perp bars (last/mark/index/premium) | Bybit | USDT linear perps (research universe L: 23 coins; TRENDX panel 614 perps incl. 220 delisted) | 5m, 15m, 1h, 4h, 1d | 2020 .. 2026-12 | trend, XS, calendar, books | `data/lake/bars/venue=bybit`; `docs/DATA_SOURCES.md` P0; `v1ch §1` |
| funding, open interest, long/short ratio | Bybit | perps | 8 h funding; OI 5 min-1 d | 2020 .. 2026 (L/S self-archived) | FUNDR, CARRYX, CASCADE, PAYSCAN | `data/lake/funding`, `open_interest`, `ls_ratio` |
| liquidations | Bybit WebSocket only | perps | event | **from 2026-11-08** (no earlier history) | CASCADE used stand-ins | `cascade` (PIPELINE); `data/lake/liquidations` (2026-11, 12) |
| order flow `flow_3s` (+ derived `flow_1m`) | Bybit trade stream | 240 symbols | 3 s candles | 2026-11-07 .. 2026-12-28 | H-OF6/H-OF7, desk tape | `data/lake/flow_3s` partitions; `docs/ORDER_FLOW.md` |
| trade archive | Bybit daily files since ~2019 | perps | tick | partial | execution, MM | `DATA_SOURCES.md` |
| perp / spot bars | Binance | USD-M perps (CASC-LONG off-L20 universe), spot | 1m, 1h | 2017 .. 2026 | CASC-LONG, XFUND | `data/lake/bars/venue=binance` |
| options history (irreplaceable) | Deribit | BTC options (monthly parquet 2020-01 .. 2026-11) and ETH (`options_eth/`) | trades / quotes | 2020 .. 2026 (Deribit keeps ~25 months, cannot be re-downloaded) | OPTW1/2/3, VOLX, OPTX, TCAL | `data/research/options/`; user memory "Irreplaceable options history" |
| option ticks | Deribit | BTC/ETH | tick prints | from 2024-11-21 (OPTW3 "real own-side aggressor prints ... tick window 2024-11-21 ..") | OPTW3, O6FOMC, SVIX, MKOUT | `data/research/deribit_ticks/`; `optw3` |
| own options recorder | Deribit websocket | trades, top of book, forwards | 100 ms / 1 min | from 2026-12-25 | svix_fwd, OPTW1-F | `DATA_SOURCES.md` "Deribit options recorder" |
| DVOL | Deribit | BTC/ETH implied vol index | 1h | 2020 .. 2026 | regime context, RVX | `data/lake/bars/venue=deribit` |
| Tardis.dev | paid vendor; free first-of-month samples | Deribit book/trades | tick/L2 | sample days only | TCAL calibration | `DATA_SOURCES.md`; `tardis_calibration_2026-12-24.md` |
| futures panel | yfinance (`=F`) + 7 cash-index proxies | 46 markets (39 futures + 7 proxies; U47 adds YM) | daily | from 2000-01; V11 trades after 1,280 sessions (2005-01 for most) | TRENDSR/V11, TRENDX, METALS, V11U, FUT-TAIL | `v11u §1`; `docs/BOOK_V1.md §1` |
| COT | CFTC | futures positioning, open interest | weekly | cached (28 futures for PIT-COT) | COTX, V11U PIT-COT, METALS | `data/cftc/`; `v11u §8` |
| macro | FRED / ALFRED (vintage) | rates, dollar, Fed balance sheet, RRP, TGA, HY spreads | daily/weekly | | macro models, MACROSP | `DATA_SOURCES.md` P0 |
| events calendar | pre-published Fed schedule | FOMC dates | event | 2017 .. 2027 (`events.parquet`) | O6FOMC, P2REREAD, FOMCW | PIPELINE O6-FOMC row |
| CME BTC basis | CME (via public data) | BTC/ETH futures | daily | | XFUND, PAYSCAN | `xfund_2026-12-27.md` |
| stock fundamentals scanner | user's scanner, read-only snapshots | 2,568 names | monthly | 2012-06 .. 2026-05 training pool | FUNDX | diary 2026-12-27 line 771 |

### 3.2 The lake

- Parquet (zstd), hive partitions `<table>/<k=v>/...`, one contract `config/schema.yaml` shared by the Rust writers (`crates/at-store`) and Python readers; tables: instruments, bars, flow_bars, trades_raw, funding, open_interest, ls_ratio, liquidations, alt_series, text_items, events_calendar, snapshots, flow_3s, flow_1m [`config/schema.yaml`].
- Only 3 s order-flow candles are stored; 1 m rollups and SMA/EMA stacks are derived [CLAUDE.md; `docs/ORDER_FLOW.md`]. Size 23 GB on disk now; hard budget 50 GB (raised from 30 GB on 2026-12-05) [`du`; `settings.yaml storage.budget_gb`].

### 3.3 Known data issues (disclosed)

- **Duplicate collector, 2026-12-09 20:10 .. 12-18 01:15 (LAKE-DUP).** 39,964 ambiguous `flow_3s` keys across all 240 symbols from 2-3 concurrent collector copies; daily compaction made the pick a coin flip; one copy is more complete in 99.96 % of pairs; about 1.2 % of symbol-minutes in the window affected for raw volume/delta research; H-OF6/OF7 unchanged (ratio 1.4259 either way). Stopped 12-18. Fix: LAKE-TIEBREAK (`0b27250`). 4.04 GB of stale `*.parquet.tmp` files remain in flow_3s 12-10..13 [`lakedup_2026-12-28.md`; `PIPELINE.md`]. OF-CHUNK had found 14,299 ambiguous keys with equal known_ts.
- **Survivorship in coin choice.** v1c's six coins were picked in 2026 from survivors; at sleeve level they sit at the 98th percentile of random point-in-time six-coin sets (TRENDX), 87th at book level (V1CH); hindsight share ≈ 20 % of the book Sharpe [`v1ch`, `trendx`]. ENA (listed 2024) and SUI (2023) have short histories; TRB's universe is PIT only from 2025 [`BOOK_V1 §9`].
- **Survivorship in the futures list.** V11's 46 markets are today's liquid list (trends-research 63 minus 17 not on yfinance); no market was added or dropped after a result; missing 2005-era markets (Eurodollar, Bund/Bobl/Schatz, JGB, ...) bound the unmeasured part (oracle bound 0.157 book Sharpe) [`v11u §1, §4`].
- **yfinance displayed-contract volume** understates metals and major FX futures (e.g. GC median USD 3m in 2005 vs CFTC notional OI USD 15bn), so the registered PIT-LIQ50 rule drops liquid markets [`v11u §2`].
- **No Bybit liquidation history before 2026-11-08**; PAYSCAN/CASCADE's cascade bar uses OI lagged 4-8 h (found by CASC-LONG) [`PIPELINE.md` CASCADE, CASC-LONG rows].
- **Feed failures**: fpt_fwd failed silently for 16 days (one stray byte in a parquet), forward_tests runner stopped for a month, biases JSONL torn; repaired by FEEDFIX with atomic writes and run locks; 13 forward windows closed unread (XT-1..8, XG-17..19, WMN-15, SPREADMM-8) [`ledger_2026-12-27.md`; `PIPELINE.md` FEEDFIX].
- **Code bugs found by later programmes** (META2 rule 5): OPTW3 Ctx3 expiry drop (127 of 148 BTC expiry fits after 12-04 lost; 21 correction rows, no verdict changed; `64147f1`); OPTW2 B6 selection look-ahead and free surface hedge (found by SVIX); non-PIT O7 Thursday control; OPTW3 ITM cost model [`meta2 §6`; `PIPELINE.md`].
- **Verdict-rule change 2026-11-27** (sign-only HO before) [`verdict_fix_diff_2026-11-27.md`].
- **SRZ hourly overruns** silently dropped origins 07, 09, 11, 13, 15, 18 on 12-27 (not recoverable) [`PIPELINE.md` SRZ-PERF].
- **Label hygiene**: 30 result rows carry non-standard verdict/segment labels (section 1.1).
## 4. Hypothesis families (programme index)

The full per-programme entries are in `sections/` (each with registration commit, motivation as registered, primary hypotheses with H0/H1, test statistic and inference, data and sample, IS/HO numbers with `L#` row citations, verdicts, §3a flag, DSR with N, conclusion, strategy backtest, and an **Issues** line):

| file | programmes | sections |
|---|---|---|
| `sections/programmes_trend_xs.md` | WS16, TF re-test, TR re-test, TRX, TRB, XTA, VOLTF, XVB, TRENDSR (V11, F1), TRENDX, BOOKX (C0, F1/F1-P/F2), METALS, COTX, GATEX + DESK-FG, MODX stage 4, DCX, DCXT, XS / xs_v4, XSD / TRISK, XSEQ, XSX, XSEW, IX, FPT, SRZ, HFFX | 26 |
| `sections/programmes_options_vol_carry.md` | VOLS, OPX / GX / VVX, OPTX, VOLX, RVX, ACFR (F1..F4), OPTW1 (+R, F7/F8), OPTW2, SVIX + MKOUT, OPTW3 + FIX, TCAL, O6FOMC (+ P2REREAD, FOMCW, FOMCBASE), VOLMON, CARRY, CARRYX r0-r3b, FUNDR, FUNDX, XFUND, PAYSCAN, XBWB, GEOM | 23 programmes in 17 `##` sections + data issues |
| `sections/programmes_intake_tail_mm_rv.md` | INTAKE1 (+1F), INTAKE2, INTAKE3, COMPA (+F), COMPB (+F), PAPERX, STRANGE-1, CASCADE, CASC-LONG, SQUEEZE-HEDGE, FUT-TAIL, EXEC-V1C, post_cascade, calendar (WKD, ALTWK, TradFi sessions), WKMM family, WMQ/WMN/WMS, SHMM / SHMM-B, SPREADMM, MMATTR, SPREADS (2/3/B/C, SPRFX, SPRGB, ECMDTW, PAIRS), RELX, RGM, TSX, XG, XT, MODX 1-3, JUMPX, INTX, NNX/NNE, MACROSP, OFX / H-OF6 / H-OF7, WS01-WS14, META / META2, LEDGER, LAKE-DUP | 14 `##` sections (grouped) + data issues |

Tables: `tables/primary_hypotheses_{trend_xs,options_vol_carry,intake_tail_mm_rv}.csv` (82 + 74 + 117 rows) and `tables/backtests_{...}.csv` (105 + 34 + 49 rows). Book v1/v1b/v1c/v1c′, V1CH and V11U are in section 5.

**Reading the verdict fields.** Several December blocks (CASCADE, FUTTAIL, SQZH, EXECV1C, FUNDR, RVX, VOLMON, TRENDX) store a per-segment `verdict` and a separate `hypothesis_verdict` (block-level, under the registered rule) inside `metrics`; they can differ (e.g. H-CASCADE-1: IS row "contradicts", HO row "inconclusive", `hypothesis_verdict` "contradicts" in both, `L3407-L3408`; H-FUNDR-9 HO row "inconclusive" with `hypothesis_verdict` "supports", `L3345`). Cite the hypothesis-level verdict for a programme claim; the counts in section 1.2 use the per-segment field.

### 4.1 One line per programme: primary (or headline) hypothesis → IS / HO verdict, key number

"PRIMARY" = marked as primary by the registration or report; otherwise headline id. Full numbers and row citations are in the section files.

**Trend and books (TREND family, N 2,028)**

| programme | primary → IS / HO | key numbers | source |
|---|---|---|---|
| WS16 (spec A = zoo_ew, 4h crypto trend) | H-WS16-11 (SPA over trade-layer variants) → contradicts / –; H-WS16-12 synthetic null → pooled supports; H-WS16-13 → HO supports (uninformative) | zoo_ew +0.317 R/trade [−0.004, +0.701], 2,170 closed trades (IS +0.331, HO +0.099 on 131); SPA p 0.6015, PBO 0.4235; monthly DSR 0.93 at N 111; hit 26 %, 5 best trades 44 % of total | `ws16_2026-11-27.md`; `L823`, `L833`, `L835` |
| TF / TR re-tests, TRX, TRB | see sections 2-5 of the trend file | TRB HRP 4h feeds Book v1 | trend file |
| XTA | PRIMARY H-XTA-1 (spec A on TradFi) | see §6 of trend file | `xta_2026-12-21.md` |
| VOLTF (vol-gated trend) | PRIMARY H-VOLTF-9 | CPCV (N 10, k 2, 9 paths) median path SR +0.70 / +0.96, PBO 0; DSR at N 840 | `voltf_2026-12-13.md` |
| XVB (external Nasdaq ATR breakout) | PRIMARY H-XVB-1 (Q1) → contradicts (1h bars cannot resolve a 0.2 ATR stop; 1m HO empty) | N 400 → 408 → ledger 416 | `xvb_2026-12-22.md` |
| TRENDSR (trends-research futures replication) | H-TRENDSR-1 → inconclusive / inconclusive | net Sharpe 0.327 (HAC t 1.26, p 0.103) IS, −0.006 HO; DSR 0.041 at N 424; V11 trend-only 0.566 (HAC t 2.37 in TRENDSR; 2.68 TRENDX; 2.65 BOOKX), DSR 0.24 at N 424; all 11 ids inconclusive | `trendsr_2026-12-22.md`; `L2692-L2712` |
| TRENDX (crypto trend breadth, futures per class) | H-TRENDX-1 → contradicts / inconclusive (hypothesis-level inconclusive) | broad PIT universe (614 perps) 0.26 vs 0.65 IS; six v1c coins at the 98th percentile; only H-TRENDX-7-METALS passes §3a (0.352 IS, p 0.045; 1.111 HO); DSR 0.16 at N 876 | `trendx_2026-12-27.md`; `L3354-L3355`, `L3386-L3387` |
| BOOKX (§3a book screen) | H-BOOKX-1b → inconclusive / inconclusive | honest walk-forward book 0.397 (t 0.78) IS, 0.382 HO; DSR 0.0057 at N 216; H-BOOKX-1 WF 0.785 (p 0.078), HO 0.256 | `bookx_2026-12-22.md`; `L2831-L2841` |
| METALS | H-METALS-1 (metals as 4th cluster in v1c) → contradicts / inconclusive | Sharpe 1.087 vs 1.396 (Δ −0.31, 90 % −0.68 .. +0.06) IS; 1.40 vs 1.43 HO; stand-alone sleeve H-METALS-5/-6 support | `metals_2026-12-27.md §3`; `L3556-L3557` |
| COTX (CFTC positioning) | H-COTX-6 → contradicts / inconclusive | LEARNED WF mean −0.109 R at 21 d; DSR ≈ 0 (N 250); PBO 0.886 | `cotx_2026-12-22.md`; `L2581-L2582` |
| GATEX + DESK-FG | H-GATEX-1..10 → all inconclusive; H-DESK-FG1 forward | H-GATEX-1 +0.11 R [−2.0, +2.5] | `gatex_2026-12-26.md`; `L3209` |
| Book v1 / v1b / v1c / v1c′, V1CH, V11U | section 5 | | |

**Cross-section, geometry, forecasts of touches (XS / GEOMETRY / FORECAST)**

| programme | primary → IS / HO | key numbers | source |
|---|---|---|---|
| XS network v3 | H-XS1 → supports / supports | 4h IC 0.0554 (t 17.1, 1,461 days) IS, 0.0522 (t 4.14, 138 days) HO; largely a low-vol ranking | `xs_network_2026-11-15.md`; `L434`, `L437` |
| XSD / TRISK | H-XSD-1..4 → inconclusive / contradicts | HO Sharpe −0.32 / −3.10 / −1.85 / −0.22 | `xsd_trisk_2026-12-08.md` |
| XSEQ (US stocks) | H-XSEQ-1 → inconclusive / inconclusive | +1.09 %/month (t 2.11) IS, −8.32 %/month HO | `xseq_2026-12-21.md` |
| XSX | H-XSX-1 → supports / inconclusive | IS-best of 5,184 specs, DSR 0.009 | `xsx_2026-12-20.md` |
| XSEW | PRIMARY H-XSEW-1 → contradicts / contradicts | net Sharpe −1.17 (t −2.47) IS, −2.60 HO; DSR 0.013 at N 3,015; PBO 0.585 | `xsew_2026-12-14.md` |
| IX (token quality score) | H-IX-1 → supports / supports | rank IC −0.0335 (t −5.55) IS, −0.0365 (t −3.60) HO; H-IX-10 best of 240 trend trials contradicts, DSR 0.00 | `ix_2026-12-05.md` |
| FPT (touch probabilities) | H-FPT-1, -2, -16, -21 → supports / supports | H-FPT-1 deflated p 2.6e-34 IS, HO t −5.78 | `fpt_*.md` |
| SRZ (support/resistance zones) | PRIMARY H-SRZ-1 → supports / inconclusive; PRIMARY H-SRZ-3 → supports / supports | H-SRZ-1 Holm p 0.00031 IS, t −1.22 HO; H-SRZ-3 Holm p 1.8e-14, HO t −5.22 | `srz_stageA_2026-12-06.md` |
| MODX stage 4 | H-MODX-41 → inconclusive / inconclusive | −0.25 pp IS, −2.89 pp HO; strategy DSR 0.003 at N 63 | `L2622-L2623` |
| DCX / DCXT ("Market Precision Engine") | H-DCX-2 → contradicts / contradicts; H-DCXT-2 → contradicts / contradicts | meta-book Sharpe −1.66 IS, −0.14 HO; DCXT −7.36 / −1.50; H-DCX-8 (CUSUM detection) supports both | `dcx_2026-12-19.md`, `dcxt_2026-12-19.md` |
| HFFX | H-HFFX-9 → supports / supports; -1, -4, -11 contradict both | | `hffx_2026-12-20.md` |

**Options, volatility, carry, funding (OPTIONS N 1,244; CARRY 82; TREND_OVERLAY 138; FORECAST 1,119)**

| programme | primary → IS / HO | key numbers | source |
|---|---|---|---|
| VOLS | H-VOLS-1 → supports / inconclusive | b +0.267, t 5.88 vs DVOL (t 0.17 vs ATM30); always-on Sharpe −0.52 IS, −3.86 HO | `audit2_vols_2026-12-08.md` |
| OPTX | H-OPTX-1 → inconclusive / inconclusive | BTC −0.025 %/wk (t −0.19), ETH +0.048; DSR ≤ 0.03 at N 32 | `optx_2026-12-21.md` |
| VOLX | H-VOLX-2 → contradicts / contradicts | 0/18 variants positive; selected cell −0.61 % per trade | `volx_2026-12-20.md` |
| RVX | H-RVX-1 → inconclusive / supports | HO QLIKE 4h 0.341 vs 0.276, Holm p 0.016 (vs pooled HAR t 0.8) | `rvx_2026-12-21.md` |
| ACFR | no primary; H-ACFR-1 vol dependence supports both (230/230 cells); H-ACFR-9 return AR contradicts | | `acfr_2026-12-22.md` |
| OPTW1 | H-OPTW1-1 → inconclusive (5 cells); H-OPTW1-7 maker-hedge saving +0.079 %/wk (t 10.8) and H-OPTW1-8 WF +0.208 %/wk (p 0.025) recorded "supports (3a tier)"; ETH re-test of -8 +0.011 %/wk (p 0.46) | | `optw1_*` |
| OPTW2 | G1 → inconclusive / inconclusive (+0.019 %/wk, p 0.064; HO −0.012); B6 recorded supports, later overturned by SVIX (selection look-ahead, free surface hedge) | N 1,001 | `optw2_2026-12-25.md` |
| SVIX + MKOUT | H-SVIX-1 → contradicts / contradicts (−8.54 bp/day IS); H-MKOUT-1 supports / supports (passive markouts negative after the 0.03 % fee; break-even fee 0.005-0.016 %) | | `svix_2026-12-27.md` |
| OPTW3 (+FIX) | 5 primaries inconclusive; H-OPTW3-7 "contradicts" rests on a look-ahead control; H-OPTW3-8 v1c with spread-expressed trend 1.310 vs 1.375 IS, 1.494 vs 1.416 HO | every WF ΔSharpe ≤ 0; DSR ≈ 0 at N 1,140; 21 correction rows `L3624-L3644` (`64147f1`) | `optw3_2026-12-27.md` |
| TCAL | descriptive | quoted half-spreads 2.0× (BTC) / 2.4× (ETH) the cost model; OPTX replica −0.188 %/wk at calibrated cost | `tardis_calibration_2026-12-24.md` |
| O6FOMC | H-O6F-1 → inconclusive / inconclusive | event premium +0.142 normal-day variances (t 0.83); priced bump H-O6F-1a supports (t 2.8, BH q 0.026); M1 sell straddle −0.54 % CAP/event (t −3.8), M1b −0.62, M3 −0.97 → contradict; P2 pre-FOMC drift +0.28 (t 2.4, BH q 0.046) / HO +0.30 supports but ≈ 0 since 2024; DSR 0 at N 1,203 | `o6fomc_2026-12-27.md`; diary 2026-12-27 |
| VOLMON | H-VOLMON-1 → contradicts | ΔSharpe −0.235 IS, −0.305 HO (0.69 → 0.46 IS in PIPELINE summary); futures HAR F0 supports (QLIKE, DM t 2.5) | `volmon_2026-12-27.md`; `L3278` |
| CARRY | H-CARRY-1 → inconclusive / inconclusive | +2.47 %/yr vs 3.7 % T-bill; DSR 0.0002 | `carry_2026-12-08.md` |
| CARRYX r0-r3 | perp-only primaries contradict in HO (−23.4 %/yr, −75.3 %/yr); H-CARRYX-11 banded hedged +2.29 %/yr IS → +0.10 HO; basis +2.8 %/yr over cash IS, −1.0 HO | "no carry design beats cash out of sample"; carry removed → Book v1c | `carryx_2026-12-26.md` |
| FUNDR | H-FUNDR-1 → inconclusive (ΔSharpe +0.026, p 0.197); §3a passes H-FUNDR-4 (desk guard +0.057 IS / +0.044 HO, 14/19 coins), -9 (v1c +0.039 IS / +0.066 HO), -10; forecasts F1/F2 supports both (half-life ≈ 34 h; DM t 9 IS, 3.1 HO) | | `fundr_2026-12-27.md`; `L3344-L3345` |
| FUNDX (US-stock fundamentals) | 0/14 primary-family signals pass Holm; best IC +0.014 (Holm p 0.07); correction changed no verdict | | `fundx_2026-12-19.md`, `fundx_correction_2026-12-21.md` |
| XFUND / PAYSCAN | descriptive screens: 0 rows clear | funding-spread pair −10.67 %/yr after cash IS; CME basis +0.94 IS / −2.38 HO; weekly VRP gross 0.40 % vs cost 0.46 %; trend (spec A) margin 0.26 R [0.02, 0.51] IS, 0.65 HO | `xfund_2026-12-27.md`, `payscan` report |
| XBWB | H-XBWB-1 → contradicts / contradicts | −6.35 bp/day, max DD −78 %, DSR 0 | `xbwb_2026-12-22.md` |
| GEOM | H-GEOM-1 inconclusive both; H-GEOM-3 contradicts both; H-GEOM-7 max-pain forward (read ≈ 2027-06-24) | | `geom_2026-12-24.md` |

**External intake, tails, execution, calendar, MM, RV, forecast models, meta**

| programme | primary → IS / HO | key numbers | source |
|---|---|---|---|
| INTAKE1 | per candidate; MEF H-IN1-27 → supports / inconclusive (§3a) | Sharpe 0.5259 (NW t 2.725, p 0.0032) IS 2002-10..2026-06; 0.4098 (t 0.244) HO; DSR 0.22 at N 1,375; v1b +0.13 (p 0.127) | `intake1_2026-12-24.md`; `L2977-L2978` |
| INTAKE2 | CAL family → contradicts (0/42 cells pass BH q 0.10, min q 0.376; RW 0) | | `intake2_2026-12-24.md` |
| INTAKE3 | 0/18 BH discoveries; FSKEW-FIN Sharpe 0.26 (p 0.121) §3a flag but cuts v1c WF; DSR ≈ 0 at N 1,539 | | `intake3_2026-12-27.md` |
| COMPA | Treasury month-end H-COMPA-16 → supports / contradicts | Sharpe 0.9301 (t 4.79) IS, −2.77 (t −1.67) HO; DSR 0.909 at N 1,597; forward H-COMPA-F1 | `compa_2026-12-24.md`; `L3115-L3116` |
| COMPB | Coinbase premium H-CB-CB1 → supports (§3a) / inconclusive | Sharpe 0.4966 (p 0.072) IS, 1.10 HO; DSR 0.02 at N 1,932; forward H-CB-F1 | `compb_2026-12-24.md` |
| PAPERX | TSMOM 0.33 (t 1.77) IS vs −1.11 HO; BAB 1.29 vs −1.32 | classifier AUC 0.83 on 43 past claims | `paperx` report |
| STRANGE-1 | PRIMARY H-STRANGE1-1 → contradicts / contradicts | 0/23 discoveries; min BH q 0.654, min Romano-Wolf p 0.661; gross effects 0.5-1.5 bp vs 15 bp round trip | `strange1_2026-12-27.md`; `L3550`, `L3552` |
| CASCADE | PRIMARY H-CASCADE-1 → contradicts | v1c with cascade control 1.402 vs 1.423 IS | `cascade_2026-12-27.md`; `L3407-L3408` |
| CASC-LONG | PRIMARY H-CASCLONG-1 → inconclusive / inconclusive | +0.089σ (t 1.58, p 0.057) IS / +0.14σ (p 0.25) HO; DSR 0.003 | `casclong_2026-12-27.md` |
| SQUEEZE-HEDGE | PRIMARY H-SQZH-2 → inconclusive / inconclusive | ΔSharpe +0.010 (p 0.25); bad weeks 70 % futures-sleeve | `sqzh_2026-12-27.md` |
| FUT-TAIL | primary label L-SLV; gate failed, Stage 1 caps not tested | WF AUC 0.665 sleeve bad weeks (0.454 on vol-standardised label); v1c 0.509 | `futtail_2026-12-27.md` |
| EXEC-V1C | H-EXECV1C-1 → supports IS / inconclusive overall | +0.0030 R per entry (p 0.028); H-EXECV1C-B v1c 1.301 vs 1.315 | `execv1c_2026-12-27.md` |
| Calendar (WKD, ALTWK, sessions) | WKD-1 supports both; WKD-3 contradicts both; ALTWK-S1 contradicts (Sharpe −1.81 / −1.48) | | intake file |
| WKMM family (≈ 100 ids) | mid-centred quoter loses (−0.150 / −0.071 USD per symbol-weekend); R* ladder exploratory (+0.0020 / +0.0152, Holm 0.42); H-WKMMR-F 2 of 8 weekends in | | `wkmm*_2026-12-1x.md` |
| SHMM / SHMM-B, WMQ/WMN/WMS, SPREADMM | grids inconclusive, DSR ≈ 0 (N 403; 4,720); SPREADMM taker-taker −339 bp/day contradicts | | intake file |
| SPREADS (2/3/B/C, SPRFX, SPRGB, ECMDTW, PAIRS) | SP3-1 stationarity supports both; trading streams lose (pooled MT −103 bp/day); PAXG edge is stale prints | N phase A 1,080 | `spreads*` reports |
| RELX | RELX-16 crowding and RELX-7 residual reversal support both; R3a strategies fail | | `relx_*` reports |
| MODX 1-3 | Student-t HMM beats climatology, loses to log-HAR; H-MODX-62 direction trade contradicts | DSR N 232 / 344 | `modx_*` reports |
| INTX, NNX, JUMPX, MACROSP, OFX | INTX-1 TVAR supports both, trading it contradicts; NNX-1 supports both; JUMPX-7 contradicts; H-OF6 ratio 1.426 [1.296, 1.572] and H-OF7 +0.0445 (t 0.46) inconclusive | | `L3861-L3862` |
| WS01-WS14 | no directional edge survives; log-HAR on 5m RV beats the live sigma by 35-44 % QLIKE | | `synthesis_2026-11-27.md` |
| META / META2 / LEDGER / LAKE-DUP | section 1 and 3.3 | | |

### 4.2 Consolidated provenance and data caveats reported by the extraction (for the paper's limitations section)

1. **Registration timing is only verifiable from about 2026-12-20 on.** Before that, a pending YAML often enters git in the same commit as its results (e.g. WKMM: commit 15:18 UTC vs first result row 15:13; VOLS `ea87820`; CARRY `885a945`; DCX, XSD/TRISK, XSEW, SRZ (`5d5460b` 23:21 vs rows 23:17, diary 21:46), FPT stage 3 (`b109ac3`), H-XS1..3); the earliest ids sit in the bulk commit `ffeccc0`. For those blocks the evidence of registering first is the YAML header and diary timestamps. From mid-December every report names a registration commit made alone before any statistic.
2. **Two verdict fields** (segment `verdict` vs `hypothesis_verdict` in metrics) in CASCADE, FUTTAIL, SQZH, EXECV1C, FUNDR, RVX, VOLMON, TRENDX, METALS, MODX-43/45/51.
3. **Recorded supports later undermined, rows not rewritten:** OPTW2 B6/BK2 (`L3169-L3170`, `L3207-L3208`); H-OPTW1-8 ("supports (3a tier)", not confirmed on ETH prints); H-OPTW3-7 (look-ahead control); SPREADMM gross-of-fee rows next to corrected rows with opposite verdicts; HFFX stale-binary rows `L2256-L2268` (corrected `L2271-L2280`); FUNDX three row sets (corrections `L2395-L2436`, `6c46c42`); COMPB holdout-guard correction rows `L3137-L3138`. Always take the latest row.
4. **Trial-count inconsistencies** beyond the ledger's I1-I15: H-BOOKX-1 registered N 72, DSRs use 216; COTX declares 250 but evaluated ~600 cells; no ledger component for IX (~260 trials), FPT, HFFX, XSEQ, DCX, XSEW (XS family N 60 while XSX alone deflated at 5,184); programme N on 12-27 quoted as 13,166 (LEDGER) and 13,232 (SQZH).
5. **Same series, different t:** V11 IS HAC t 2.37 (TRENDSR), 2.68 (TRENDX), 2.65 (BOOKX calendar grid, lag 10) at the same Sharpe 0.566.
6. **Report vs row mismatches:** TRENDSR's own 2026 window (−0.20 / −2.0 % vs −0.12 / −1.2 %); TRENDX universe 617 at registration vs 614 in report; XVB Q1 HO 122 vs 120 days; XSEQ HO 22 vs 23 weeks; MODX-62 −1.9 vs −1.5589 bp/bar; VOLMON "p(diff > 0) 0.96" vs row p_le0 0.9605 (`L3278`); ECMDTW verdicts exist only in the report.
7. **Data artefacts:** a 6J −90 % print on 2001-12-17 in the shared futures panel (affects DYNT only); FUNDX market-cap share-count unit errors (found by XSEQ); PAPERX holdout rows vs report column disagree.
8. **Naming:** the XVB heading in `programmes_trend_xs.md` names the external (public) strategy author; the options file removed the same name. Decide one convention for the paper.
## 5. Strategy backtests and Book v1c

Per-programme strategy backtests (rules, costs, IS/HO metrics, §3a marginal contribution) are in section 4 and in `tables/backtests_*.csv`. This section documents the surviving book.

### 5.1 Lineage of the book

| step | id / commit | what | status |
|---|---|---|---|
| BOOKX screen | BOOKX block `509a68d` (2026-12-22), N_BOOKX 216 | §3a screen of every stream; honest walk-forward book (stream selection inside the walk-forward) | honest WF Sharpe **0.40 (t 0.78)** IS, 0.38 HO, CAGR 3.8 %, max DD -29 % [`docs/BOOK_V1.md §3.1`] |
| Book v1 | H-BOOKV1-F, `fa78461` (2026-12-24), before any book statistic | CRYPTO (WS16 spec A on BTC, ETH, AVAX, SOL, ENA, SUI + TRB HRP 4h, 1/7 each) + FUT (TRENDSR V11 trend-only) + CARRY (grid1_P_HAR_zero), equal risk per cluster, crypto cap 0.60, 10 % target | flawed: the carry cell levered ~37× by trailing-std vol scaling; one carry day (2025-03-02) costs -51 % [`BOOK_V1 §3.5`] |
| Book v1b | H-BOOKV1-Fb, `421053d` (2026-12-24), POST HOC, before any v1b statistic | v1 with carry sized by notional (1/3 × its raw net return, outside L and M) | operative paper book until 12-26 |
| **Book v1c** | **H-BOOKV1-Fc, `c24fa04` (2026-12-26), POST HOC** (user decision after CARRYX); code `6686c3f`; frozen spec `data/research/bookv1/frozen_spec_v1c.json` (git head at freeze `c24fa049...`, 2026-12-26T18:13:03Z) | **v1c = v1b − contrib_CARRY** (raw and overlaid): the carry budget goes to cash; same M, L_k, e_k and crypto cap | the surviving book [`src/ai_trader/research/bookv1/v1c.py` docstring] |
| Book v1c′ | H-BOOKV1-FcP, `d1243f1` (2026-12-27), POST HOC | v1c with coins chosen point in time by LIQ6-H (top 6 by 30-day median turnover among TRENDX-eligible coins, each 1 Jan / 1 Jul); 2027-H1 set BTC ETH SOL ZEC XRP HYPE; ZEC slot empty until the lake carries it | forward from 2026-12-28 |

Components were chosen after seeing BOOKX, TRENDSR, WS16, XTA, TRB and CARRY results **including the 2026-H2 holdout**, so every backtest number is in-sample and the HO is not clean (disclosed in each registration) [`BOOK_V1 §0, §3`].

### 5.2 Exact construction (`src/ai_trader/research/bookv1/spec.py`, sha256 `90ffa6e7fc2191cb...`)

Sleeves [`BOOK_V1 §1`]:

| cluster | streams (BOOKX ids) | rule | costs in the stream |
|---|---|---|---|
| CRYPTO | `WS16|spec_a|{BTC,ETH,AVAX,SOL,ENA,SUI}USDT` (+ `TRB|hrp|4h` in the backtest spec; no forward producer) | spec A: `trend_zoo.ensemble` on 4h bars; enter when flat and armed with \|s\| ≥ 0.30 at a 4h close on the side of sign(s); stop 4.0 × `sigma_risk_next` from the fill on the 1h stop path; exit at the first close with s × side ≤ 0; re-arm after a stop only once s × stopped side ≤ 0; fixed risk per trade, P&L in R marked daily 00:00 UTC; PostOnly peg at the touch is the modelled entry. TRB: per pair the TRX `ew_lev` position (EW of 10 TRX rules, vol-targeted, membership-gated), universe C (23 lake majors to 2024, then DCX PIT tiers 1-3, ≤ 30 pairs), HRP on 0.5-shrunk trailing correlation | maker entry 2.0 bp + peg slip 1.3 bp; taker exit 5.5 bp + 2.0 bp slip; funding over the hold |
| FUT | `TRENDSR|FUT|V11_trendonly` | 0.5 time-series EWMAC {16/64, 32/128, 64/256} + 0.5 cross-sectional z of the 256-day return; Carver normalisation, vol / drawdown gates, correlation IDM, 10 % buffer; decided at the close, filled next open; 46 markets (39 yfinance futures + 7 index proxies), 'cal' rolls, USD 100m notional from 2005 | 1 tick + USD 2.50 per side, both legs on rolls |
| (CARRY, v1/v1b only) | `CARRY|grid1_P_HAR_zero` | spot-hedged funding carry gated by a HAR funding forecast at the zero threshold; 8 slots, leverage 2 | spot 10 bp, perp taker 5.5 bp, spread tiers, impact |

Book arithmetic (fixed before any book statistic; no parameter searched) [`BOOK_V1 §2`; `frozen_spec.json`]:

1. **Stream scaling** v_i = BOOKX `book.vol_scale`: 10 % annual target, trailing 90-day std lagged one day, floors 0.25 × expanding median and 0.5 × expanding std; missing = 0.
2. **Cluster composite** c_k = Σ_i w_ik v_i; CRYPTO equal weight per stream (1/7 in the spec, 1/6 forward without TRB); FUT weight 1.
3. **Cluster normaliser** L_k = min(4, TGT / sd_60(c_k) lagged 1 day), 0 if undefined (`lev_cap` 4.0, `win` 60, `min_obs` 20).
4. **Equal risk per cluster**, K = 3 (carry slot kept, so e_k = M/3): b′ = (1/3) L_CRYPTO c_CRYPTO + (1/3) L_FUT c_FUT.
5. **Book vol target** M = min(4, TGT / sd_60(b′) lagged 1 day), TGT = 10 % / √365 (`tgt_daily` 0.005234239225902138).
6. **Crypto cap** e_CRYPTO = min(M/3, **0.60**); e_FUT = M/3. The cap holds the crypto cluster's stand-alone ex-ante vol at 6 % of capital; unused budget stays in cash.
7. **v1c book** = e_CRYPTO L_CRYPTO c_CRYPTO + e_FUT L_FUT c_FUT (v1b minus the notional carry contribution).
8. All multipliers use data through the previous day and are recomputed daily at 00:00 UTC; within-cluster weights fixed; no reselection; paper marks apply multipliers without buffer or book-level resizing cost (mean exposure turnover 0.04 risk units/day in v1b).

Overlays (shadow risk inputs: scale and crowding multipliers in [0, 1], crypto streams only) are logged for information and can only cut; the scored book is raw [`BOOK_V1 §4`]. Kill rules are report-only: K1 sleeve mean over its first 100 forward trades < −0.3 R; K2 book max DD > 2 × backtest p95; K3 producer stale 3 days [`BOOK_V1 §5`].

### 5.3 Backtest metrics (`data/research/bookv1/v1c_backtest.json`, ts 2026-12-26T18:13:01Z; label "IN-SAMPLE (components chosen with hindsight; HO used in the selection)")

Daily calendar returns × √365; NW t lag 10; IS 2021-01-01 .. 2026-06-30 (2,007 days); HO 2026-07-01 .. 2026-12-22 (175 days). Full precision in `tables/book_v1_variants_metrics.csv`.

| book | seg | Sharpe | NW t | one-sided p | CAGR | vol | max DD | worst month | p95 182-day DD (IS) |
|---|---|---|---|---|---|---|---|---|---|
| **v1c** | IS | **1.3958** | 3.390 | 0.00036 | 14.47 % | 10.04 % | **−9.00 %** | −3.40 % | 6.85 % |
| **v1c** | HO | **1.4274** | 0.813 | 0.209 | 14.96 % | 10.12 % | −5.54 % | −3.48 % | |
| v1cP (forward-producible, no TRB) | IS | 1.3906 | 3.352 | 0.00041 | 14.54 % | 10.14 % | −9.07 % | −3.47 % | **7.58 %** (frozen K2 / success threshold 2 × = **15.17 %**) |
| v1cP | HO | 1.3078 | 0.762 | 0.224 | 13.68 % | 10.20 % | −5.87 % | −3.52 % | |
| v1b | IS | 1.4671 | 3.556 | 0.00019 | 15.30 % | 10.05 % | −8.94 % | −3.40 % | 6.77 % |
| v1b | HO | 1.4274 | 0.813 | 0.209 | 14.96 % | 10.12 % | −5.54 % | −3.48 % | |
| v1bP | IS | 1.4609 | 3.515 | 0.00022 | 15.38 % | 10.15 % | −9.01 % | −3.47 % | 7.51 % (threshold 15.02 %) |
| v1 (registered, flawed) | IS | 0.71 | 1.64 | | 14.1 % | 25.3 % | −55.0 % | −52.4 % | 53.7 % [`BOOK_V1 §3.1`] |

(v1b and v1c are identical in HO because the carry cell was flat through 2026-H2.) **ES5** (daily expected shortfall at 5 %): v1c 117.6 bp IS / 119.5 bp HO (HO to 2026-12-18) [`metals_2026-12-27.md §3`; `sqzh_2026-12-27.md`]. Other programmes' rebuilds of v1c on their own windows: 1.396 / 1.428 (SQZH, FUT-TAIL, HO to 12-18), 1.375 / 1.416 (OPTW3, different window) — all reconcile to `book_daily_v1c.parquet` (METALS, VOLMON: max |diff| 0).

v1c per year (`book_v1_variants_per_year.csv`): 2021 +13.54 % (Sharpe 1.33, max DD −4.27 %); 2022 +17.60 % (1.73, −5.41 %); 2023 +12.39 % (1.14, −9.00 %); 2024 +17.10 % (1.61, −6.85 %); 2025 +10.89 % (1.08, −5.80 %); 2026 to 12-22 +15.33 % (1.53, −5.67 %). Every year positive. Worst IS days: 2021-11-26 −2.67 %, 2023-03-10 −2.52 %, 2022-03-09 −2.46 %, 2025-06-13 −2.43 %, 2026-04-08 −2.17 %.

Structure (v1b; identical for the two trend clusters in v1c) [`BOOK_V1 §2, §3.3-3.4, §9`]: CRYPTO cluster IS Sharpe 1.31 (t 2.88), HO 2.07; FUT cluster 0.58 (t 1.46), HO 0.24; per stream IS Sharpe BTC 0.97, ETH 1.02, AVAX 0.87, SOL 0.86, ENA 1.00, SUI 0.75, TRB 0.84, V11 0.51 (from 2005); CRYPTO-FUT correlation −0.01 daily, 0.01 weekly, 0.06 in the worst-decile weeks; coin pairwise weekly correlations 0.16-0.66 (mean 0.34); crypto cap binds on 65 % of IS days; variance shares crypto 44 %, FUT 56 %, carry 0.1 %; the crypto cluster earned +18.9 % of its +55.6 % sum in 2023 alone; FUT lost −6.7 % in 2023.

Sensitivities [`BOOK_V1 §3.1`]: v1b with streams switched on only after past-data p < 0.15 (`v1b_wfgate`) 1.15 (t 2.81) IS / 1.34 HO; crypto cap off 1.51 / 1.54; XTA coins without funding 1.49 / 1.41; v1_nocarry (2 clusters) 1.40 (t 3.39) / 1.43.

What the book's bad weeks are: futures-sleeve weeks (70 % of the IS bad-week loss, 82 % HO, e.g. the SVB week), mature trends reversing together across about 5 of 7 classes; not predictable ex ante beyond the sleeve's own vol (AUC 0.71 raw, 0.51 for v1c after vol scaling); BTC rally weeks are good for v1c [`PIPELINE.md` SQUEEZE-HEDGE, FUT-TAIL rows; `sqzh`, `futtail`].

### 5.4 De-biasing: from 1.40 to ≈ 1.0

| quantity | value | source |
|---|---|---|
| official v1cP IS Sharpe, 2022-01 .. 2026-06 (2021-01 .. 2026-06) | 1.38 (1.39); exact 1.379 | `v1ch §5`, `v11u §4` |
| official v1c with TRB, 2021-01 .. 2026-06 | 1.40 | `v1ch §5` |
| analog (daily spec A on the TRENDX survivorship-safe panel of 614 perps, 220 delisted; run through the frozen `spec.compose`) | six coins + V11: 0.94 (t 2.08), corr 0.93 with official IS (0.80 HO) | `v1ch §1-2` |
| LIQ6-H (primary PIT coin rule) analog | 0.66 (t 1.48) IS, 1.81 HO | `v1ch §2` |
| crypto hindsight gap Δ_crypto (delta method) | **0.28** (90 %: 0.04-0.51); hindsight share 0.205 | `v1ch §2, §5` |
| futures selection haircut (walk-forward choice among 13 TRENDSR variants picks V11 every year 2006-2026) | **0.00** (−0.001); DSR-based sensitivity −0.19 → S_d 0.90 | `v1ch §4` |
| six coins vs 500 random PIT six-coin sets at book level | 87th percentile (sleeve level 98th, TRENDX) | `v1ch §3` |
| **V1CH de-biased S_d** | **1.10** (80 % 0.55-1.65; 90 % 0.40-1.81); ratio method 0.97; across rules 1.05-1.22; random-set mean 1.22 | `v1ch §5` |
| V11 sleeve IS 2005-01 .. 2026-06: official vs PIT universes | 0.566 (HAC t 2.68) vs PIT-LIQ50 0.519 (−0.047, NW t −0.75), PIT-COT 0.577, PIT-ALL 0.576; official list at the 74th percentile of bootstrap universes; oracle 0.680 | `v11u §2-3` |
| market correction Δ_market at book level | primary 0.113 (90 % −0.05 .. +0.29); PIT-COT 0.063; PIT-ALL 0.049; interaction 0.014; Δ_total 0.397 | `v11u §4` |
| **V11U combined S_d2** | **0.98** (80 % 0.44-1.55; 90 % 0.28-1.71); 1.03 / 1.05 with PIT-COT / PIT-ALL; oracle-bound scenario 0.82; restated for the 1.40 book 1.00; combined hindsight share 0.29 | `v11u §4` |
| V11 DSR at N 903 | 0.78 (13-variant variance 0.0157, SR0 0.40); 0.98 (universe variance 0.0011) | `v11u §6` |
| family-level hindsight bound | BOOKX honest walk-forward 0.40 | `v1ch §5` |

V1CH registered `7653dfc` (D-V1CH-1..6, D-V1CH-R, H-V1CH-F1; 14 descriptive rows); V11U registered `ae39979` (D-V11U-1..6, D-V11U-R; 14 rows). Both are descriptive/calibration blocks (verdict field "inconclusive", `descriptive: true`). D-V1CH-R fired (share 0.205 ≥ 0.20 and the 2027-H1 LIQ6-H set differs by 3 coins) → v1c′ (H-BOOKV1-FcP). D-V11U-R R1 fired mechanically (Δ_market 0.113 ≥ 0.10) but the PIT-LIQ50 shadow was not recommended (volume artefact); R2 fired barely (oracle book gap 0.157 ≥ 0.15) → paid missing-market history is the user's call.

### 5.5 Forward reads of the book

| read | window | success rule | DD threshold | P(success given zero edge) | registered |
|---|---|---|---|---|---|
| H-BOOKV1-F (v1) | 2026-12-24 .. 2027-06-23 | Sharpe > 0 AND NW t (lag 10) ≥ 1.04 AND \|max DD\| ≤ 2 × backtest p95 AND streams holding ≥ 70 % of the risk budget marked on ≥ 80 % of days; contradicts iff (Sharpe < 0 AND t ≤ −1.04) or (DD breach AND Sharpe < 0); read once | 111 % (vacuous) | 0.12 (assumed) | `fa78461` |
| H-BOOKV1-Fb (v1b) | 2026-12-24 .. 2027-06-23 | same | 15.02 % | 0.12 | `421053d` |
| **H-BOOKV1-Fc (v1c)** | **2026-12-27 .. 2027-06-26 (182 book days)** | same | **15.17 %** | **0.12** (V1CH simulation) | `c24fa04` |
| H-BOOKV1-FcP (v1c′) | 2026-12-28 .. 2027-06-26 (181 book days) | same | 18.11 % (2 × 0.0906 LIQ6-H analog p95) | 0.12 (assumed) | `d1243f1` |
| H-V1C-FcP-vs-Fc | same | paired v1c′ − v1c (descriptive) | | | `d1243f1` |
| H-V1CH-F1 | at the Fc read | calibration: realised Sharpe scored under the de-biased vs the official predictive distribution (frozen `forward_expectation.json`, sha256 `e93a93fe...10219470`); crossover at realised Sharpe ≈ 0.89 | | | `7653dfc` |

Odds of the frozen rules (20,000 paths × 182 days, stationary bootstrap block 20 of the standardised v1cP IS returns at 10.1 % vol) [`v1ch §6`, `v11u §5`]:

| true Sharpe scenario | P(success) | P(inconclusive) | P(contradicts) |
|---|---|---|---|
| official 1.38 | 0.50 | 0.49 | 0.017 |
| V1CH predictive (S ~ S_d) | 0.40 | 0.56 | 0.038 |
| V11U S_d2 = 0.98 | 0.36 | 0.60 | 0.04 |
| **V11U predictive (S ~ S_d2), Fc = FcP = Fb** | **0.37** | **0.58** | **0.05** |
| BOOKX honest 0.40 | 0.20 | 0.70 | 0.098 |
| zero | 0.12 | 0.72 | 0.16 |

Power: P(success) 0.5 at a true Sharpe of 1.39 and 0.8 at 2.39; over 182 days t ≥ 1.04 needs an annualised Sharpe of about 1.5. P(K2 fires) is 0.0003-0.0016 (Fc) and ≤ 0.0013 (FcP) even at zero edge: K2 has no practical bite. Likelihood ratio of a success vs zero edge: 3.3 (LEDGER D-LEDGER-3; V1CH: 3.4 = 0.40/0.12); at the META charter prior a success raises P(edge) from 0.08 to 0.23; success vs official (1.0 vs 1.4) LR 1.35 [`ledger_2026-12-27.md`; `v11u §5`]. BOOKX F1-P / F2 honest expectation ≈ 20 % success.

---

## 6. Forward evidence so far (as of 2026-12-28)

| item | value | source |
|---|---|---|
| Book v1 forward marker | 1 book day finalised (2026-12-24): v1b raw −0.47 %; v1c: 0 days (starts 2026-12-27); K2 thresholds v1b −15.02 %, v1c −15.17 %; TRB permanently flagged (no producer) | `data/research/bookv1/forward/LATEST.md`, `status_v1c.json` |
| spec A forward exits | 11 logged (K1 mean 5.30 R); **caveat:** near-identical R repeat for the same coin on consecutive days (BTC 7.38 / 7.06; SOL 10.97 / 10.72; SUI 6.84 / 6.77 / 7.05; ENA 0.92 / 0.81 / 0.82), consistent with re-walk re-emission of the same trades; do not cite as 11 independent trades without verification | `data/research/bookv1/forward/exits.jsonl` |
| paper AI book (decision layer, notional paper capital) | 3 closed trades: ETH shock_regime short −1.2838 R (stop, 2026-11-15); BTC trend_4h short +2.5139 R (target, 11-16 → 11-21); BTC trend_4h short +2.5728 R (target, 11-25 → 12-04); sum +3.8029 R, mean +1.27 R; 3 open; marked +2.38 % on notional paper capital; H-AI1 needs ≥ 60 closed trades | `data/exec/paper_book/paper/ai/{trades.jsonl,summary.json}` |
| live harness (Bybit mainnet, $2 max loss per trade) | 15 records: 1 cancelled unfilled, 12 closed (2026-11-15 .. 12-11), 2 open (XRP and ETH shorts opened 2026-12-27 on the sub-account at minimum size); closed: 6 wins / 6 losses, **net realised +0.56 USD** (sum of harness `realised_usd`, ≈ +0.51 R at the stored risk-to-stop) | `data/live/state.json` (no exchange call); diary 2026-12-27 13:54 / 14:22 UTC |
| forward-read ledger | 174 entries, 121 live, 10 read, 23 not started, 10 blocked, 3 stalled; expected false successes 5.70 (109 live reads with p) | `tables/forward_reads.csv`, `overview_counts.json` |
| book read calendar | Fb / F 2027-06-23; Fc / FcP / V1CH-F1 2027-06-26; TRENDSR-F1 2027-06-22; COMPB_F (H-CB-F1) 2027-06-24; INTAKE1F 2027-06-24; CARRYX-11F 2027-06-25; FOMCW / P2REREAD on or after 2027-12-31 | `forward_reads.csv`; `PIPELINE.md` |

No forward read of a book or strategy has reached its read date; the forward evidence is anecdotal and must be reported as such.

---

## 7. Proposed figures and tables (not made yet)

Each lists the exact data and a sketch. Paths are relative to the repo root; all reads are read-only.

1. **Figure 1: The research funnel.** Registered 2,011 → tested 1,798 → IS supports 294 (latest, incl. 3a) → IS∧HO supports 155 → strict survivors (META 104/988; META2 10/180) → one book. Data: `tables/overview_counts.json`, `tables/is_ho_combinations.csv`, `meta_2026-12-26.md §2`, `meta2 §1`. Sketch: matplotlib horizontal funnel (bars with counts).
2. **Table 1: IS × HO verdict contingency** (3 × 3 + missing). Data: `tables/is_ho_combinations.csv`. Sketch: pandas pivot, chi-square of independence as a descriptive.
3. **Figure 2: Registrations and results over time.** Cumulative registered ids (first-add commit per id from `git log -p -- research/hypotheses.yaml` or `ledger.first_result_dates`) and cumulative result rows by `ts` from `research/hypotheses_results.jsonl`, coloured by verdict; mark the 2026-11-27 D7a rule change and the 2026-12-22 §3a decision. Sketch: `pd.read_json(lines=True)`, `cumcount` by date.
4. **Figure 3: Survival by target × persistence × stage** (META/META2 base rates with Wilson CIs, old vs new). Data: `tables/meta_base_rates.csv`; per-id codes `research/reports/meta_2026-12-26_codes.csv`, `meta2_2026-12-27_codes_new.csv`. Sketch: dot-and-whisker plot, two markers per level.
5. **Figure 4: Prior calibration (reliability diagram).** Data: `meta_2026-12-26_codes.csv` / `meta2` codes (prior, outcome) or `data/research/meta/results.json`, `data/research/meta2/results.json`. Sketch: binned mean prior vs hit rate, 45° line, META vs META2.
6. **Table 2: Trial counts N per family and DSR examples.** Data: `tables/trials_by_family.csv`, `trials.yaml: lineages`, DSRs from `v11u §6`, `o6fomc`, `optw3`. Sketch: table.
7. **Figure 5: IS vs HO effect sizes for primary hypotheses** (scatter of standardised IS statistic vs HO statistic, coloured by family, quadrant counts). Data: `tables/primary_hypotheses_*.csv` (t or estimate columns) and the rows they cite. Sketch: parse t from metrics; seaborn scatter with x = y line.
8. **Figure 6: Book v1c equity curve, IS/HO shaded, with cluster contributions.** Data: `data/research/bookv1/book_daily_v1c.parquet` (columns per cluster; reconciled exactly by METALS/VOLMON). Sketch: cumulative log return of v1c, stacked cumulative contributions of CRYPTO and FUT, vertical line at 2026-07-01; inset drawdown.
9. **Table 3: Book v1 variants** (v1, v1b, v1bP, v1c, v1cP, wfgate, nocap, BOOKX honest WF): Sharpe, t, CAGR, vol, max DD, worst month, p95 DD, IS and HO. Data: `tables/book_v1_variants_metrics.csv`, `BOOK_V1 §3.1`.
10. **Figure 7: De-biasing waterfall** 1.40 → 1.38 (v1cP 2022-) → −0.28 coins (V1CH) → −0.113 markets → −0.014 interaction → 0.98, with the 80 % interval and the BOOKX 0.40 floor. Data: `tables/book_v1c.json: debiasing`; bootstrap draws `data/research/v1ch/S_d_boot_primary.npy`, `data/research/v11u/S_d2_boot_primary.npy`. Sketch: waterfall bars + violin of S_d2.
11. **Figure 8: Random-universe placement.** Histograms of book Sharpe over 500 random PIT six-coin sets (V1CH) and 500 bootstrap futures universes (V11U), with the official values marked (87th and 74th percentiles). Data: `data/research/v1ch/rand.npz`, `data/research/v11u/rand.npz`, `book_rand.npz`. Sketch: two-panel histogram.
12. **Figure 9: Forward-read odds and power curve.** P(success / inconclusive / contradicts) vs true Sharpe for the frozen Fc rule. Data: `data/research/v1ch/odds.json` (copy `research/reports/v1ch_2026-12-27/odds.json`), `data/research/v11u/odds.json`. Sketch: stacked area over the scenario grid; mark 0.98, 1.10, 1.38.
13. **Table 4: Programme summary** (one row per programme: ids, primary id, IS/HO verdict, key estimate, DSR/N, conclusion). Data: `tables/primary_hypotheses_*.csv`, `tables/blocks.csv`.
14. **Figure 10: §3a marginal contributions to v1c.** Bar chart of walk-forward Δ Sharpe (IS, HO) with 90 % intervals for every candidate tested inside v1c (METALS −0.31, OPTW3 streams ≤ 0, FUNDR delay gate +0.039 IS / +0.066 HO, CASCADE, VOLMON −0.23, FSKEW, ...). Data: `tables/backtests_*.csv` column `book_delta_sharpe`, and the cited reports. Sketch: horizontal bar with error bars, sorted.
15. **Table 5: Forward-read ledger summary** (status × post hoc flag; expected false successes). Data: `tables/forward_reads.csv`. Sketch: crosstab.

---

## 8. Must NOT appear in a public paper

- **Secrets and credentials:** anything from `.env`, API keys, the key profile names, cTrader FIX credentials, the IBKR account, Bybit UIDs / sub-account ids, order ids, link ids, confirm codes (present in `data/live/done/*.json` and `data/live/state.json`), the LLM key.
- **Account balances and equity** of the live main account and sub-account (and the paper book's dollar equity; report it only in R or % of notional, as above). Small per-trade dollar P&L (≤ 2 USD risk per trade) and the net realised +0.56 USD are acceptable.
- **IP addresses, hostnames, machine names**, local Windows paths with the user name (`C:\Users\...`), the server deployment details.
- **The user's full name** and e-mail (the git author line, attribution in commits); refer to "the operator" / "the human principal".
- **Paid-data contents:** raw Tardis.dev rows or files (only aggregate statistics from the calibration), BiG360 / STOCK_SCANNER contents (user's processes; read-only), any IBKR market data covered by subscriptions.
- **Live operational detail that could be misused:** exact exchange-side stop prices of open positions, approval-gate mechanics and delegate tokens.
- Allowed: irreplaceable-data paths and descriptions (e.g. the Deribit BTC options history 2020-2026 under `data/research/options/`), commit hashes, registry ids, report paths, aggregate statistics.
