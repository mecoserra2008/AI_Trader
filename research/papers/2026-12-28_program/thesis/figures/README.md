# Figures

Made by `make_figures.py` (read-only on all inputs). Run from the repo root:

```
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 --name figs -- \
    .venv/Scripts/python.exe research/papers/2026-12-28_program/thesis/figures/make_figures.py [fig01 ... fig10]
```

Every figure is a vector PDF, 15 cm wide (text width), Times New Roman (STIX for mathematics), 8.5 to 9 pt labels, grayscale-safe (line style and marker vary as well as colour). Figures carry no title and no source text: the caption goes **below** the figure in LaTeX as "Figure N – Title.", followed by the Notes line and the source (style guide §3.4, item 16). `figures_data/figNN_*.csv` holds exactly what each figure plots, and `figures_data/figNN_*.json` holds sample sizes, exclusions and reconciliations.

| figure | file |
|---|---|
| 1 | `fig01_funnel.pdf` |
| 2 | `fig02_timeline.pdf` |
| 3 | `fig03_survival.pdf` |
| 4 | `fig04_calibration.pdf` |
| 5 | `fig05_is_ho.pdf` |
| 6 | `fig06_v1c_equity.pdf` |
| 7 | `fig07_debias.pdf` |
| 8 | `fig08_random_universe.pdf` |
| 9 | `fig09_forward_odds.pdf` |
| 10 | `fig10_marginal.pdf` |

---

## Figure 1: `fig01_funnel.pdf`

**Data:** `facts/tables/overview_counts.json` (registered, tested); `facts/tables/verdicts_by_segment.csv` (IS supports, latest row per id and segment); `facts/tables/is_ho_combinations.csv` (IS and HO supports); `data/research/meta/results.json` (n_S, S_rate); `data/research/meta2/results.json` (n_S_new, S_new_rate).

**Caption:** Figure 1 – The research funnel: from 2,011 registered hypotheses to one surviving book.

**Notes.** Counts are hypothesis ids; the horizontal axis is logarithmic. "IS supports" counts the latest in-sample row per id, including two §3a-tier rows (294). "IS supports and HO supports" counts ids whose latest IS and latest HO verdicts are both "supports" (155; the two §3a-tier pairs are excluded). The hatched bars are strict survivors (IS and HO supports, or the §3a tier with the HO not contradicting) within the coded effect-claim samples of META (104 of 988) and META2 (10 of 180 new ids), so their denominators differ from the bars above. IS = before 2026-07-01, HO = from 2026-07-01. Source: own calculations from the hypothesis registry and results ledger (snapshot 2026-12-28, git `a0115d0`) and the META/META2 outputs.

## Figure 2: `fig02_timeline.pdf`

**Data:** `git log -p -- research/hypotheses.yaml` (first commit adding each id); `research/hypotheses_results.jsonl` (row timestamps and verdicts).

**Caption:** Figure 2 – Cumulative registered hypotheses and recorded results, 7 November to 28 December 2026.

**Notes.** An id is dated by the first commit that adds it to the registry (committer time, UTC). The 78 ids in the initial import carry its date, 2026-11-08, although the first result rows are dated 2026-11-07. Result rows are counted by timestamp and split by verdict ("supports" includes the two "supports (3a tier)" labels; 16 rows with non-standard labels are counted in the total only). Before about 2026-12-20 a registration block often entered git in the same commit as its results: 653 ids have a first result row earlier than their first registry commit. Dashed vertical lines: 2026-11-27, when the HO verdict began to require a one-sided test (D7a; earlier HO verdicts were sign-only); 2026-12-22, when the §3a book-candidate tier was adopted. Source: own calculations from the registry's git history and the results ledger.

## Figure 3: `fig03_survival.pdf`

**Data:** `data/research/meta2/codes_old.csv` (META sample), `research/reports/meta2_2026-12-27_codes_new.csv` (META2 new ids); checked against `facts/tables/meta_base_rates.csv` (38 of 38 rates match).

**Caption:** Figure 3 – Strict survival rates by target, persistence of the target, idea source and stage.

**Notes.** Sample S: effect claims with an IS and an HO verdict (null, negative and descriptive claims excluded), latest row per id and segment. META: n = 988 (104 survivors); META2 new ids: n = 180 (10); all: n = 1,168. Strict survival: IS supports and HO supports, or the §3a tier with the HO not contradicting. The intervals are Wilson 95 % binomial intervals and ignore clustering by family (META reports a design effect of about 1.8). No new-id interval is shown for the external-strategy source (zero new ids). The dotted line marks the overall META rate, 10.5 %. Source: own calculations from the META and META2 codebooks.

## Figure 4: `fig04_calibration.pdf`

**Data:** `research/reports/meta_2026-12-26_codes.csv`, `research/reports/meta2_2026-12-27_codes_new.csv`; bins reproduce `data/research/meta/results.json` (`prior_S.reliability`) and `data/research/meta2/results.json` (`D7.reliability`) exactly (max abs diff 0).

**Caption:** Figure 4 – Calibration of the registered priors: (a) META sample, (b) META2 new ids.

**Notes.** Each point is a bin of registered priors: the bin's mean prior against its strict survival rate, with a Wilson 95 % interval; the numbers give the ids per bin. Bins are those of the original studies: [0, .2, .3, .4, .5, .6, 1] for META (priors clipped to [.01, .99]) and [0, .05, .10, .20, .30, 1] for META2 ([.005, .995]). The axes differ between panels. The diamond is the sample mean: prior .30 against rate .105 (META; AUC .75 [.68, .81]) and prior .147 against rate .056 (META2; AUC .71 [.58, .87], classified STILL-OPTIMISTIC). Points below the 45° line mean the prior was too optimistic. Source: own calculations from the META and META2 codebooks.

## Figure 5: `fig05_is_ho.pdf`

**Data:** `facts/tables/primary_hypotheses_{trend_xs,options_vol_carry,intake_tail_mm_rv}.csv` (is_stat/is_estimate, ho_stat/ho_estimate); for ids with no t in the text, the cited result rows in `research/hypotheses_results.jsonl` (metrics `t`, `nw_t`, `hac_t`, `z`, `stats.nw_t`, `stats.t`, `daily.t`, `test.t`).

**Caption:** Figure 5 – In-sample against holdout test statistics for the primary hypotheses.

**Notes.** One point per primary (or headline) hypothesis with a comparable standardised statistic in both segments: 146 of 273 table rows (127 dropped: 98 have no IS t or z, 119 no HO t or z; most of them report p-values, intervals, SPA or Holm values only). The statistic is the first t (or z) reported for the id, with its sign as reported, so a negative t can be the hypothesised direction. Both axes use a symmetric log scale (linear for |t| < 2). Quadrant counts: 45 (+,+), 60 (−,−), 13 (IS −, HO +), 28 (IS +, HO −); signs agree for 72 %, and for 80 % of the 86 ids with |t_IS| > 1.645; Spearman ρ = .65; median |t| is 2.01 IS and 1.27 HO. Markers show the programme group. Source: own calculations from the programme fact tables and the results ledger.

## Figure 6: `fig06_v1c_equity.pdf`

**Data:** `data/research/bookv1/book_daily_v1c.parquet` (column `v1c`); cluster contributions from `data/research/bookv1/book_daily_v1b.parquet` (`contrib_CRYPTO`, `contrib_FUT`; v1c = CRYPTO + FUT to 1.7e-18, and v1c = v1b − contrib_CARRY exactly); `data/research/bookv1/v1c_backtest.json`.

**Caption:** Figure 6 – Book v1c backtest: cumulative log return, cluster contributions and drawdown, 2021–2026.

**Notes.** Daily calendar returns, 2021-01-01 to 2026-12-22 (2,182 days), 10 % annual volatility target, net of costs. Cumulative log return Σ ln(1+r_t). Each cluster's contribution is scaled by ln(1+r_t)/r_t so that the two add up exactly to the book. Drawdown is from compounded equity. Shading marks the holdout from 2026-07-01, which is not clean because the components were chosen after seeing it. Annualised Sharpe (×√365) is 1.3958 IS (NW t 3.39, 2,007 days) and 1.4274 HO (t 0.81, 175 days); max drawdown is −9.0 % IS and −5.5 % HO. Source: own calculations from the Book v1c backtest (frozen spec `c24fa04`).

## Figure 7: `fig07_debias.pdf`

**Data:** `data/research/v11u/book.json` (`S_off_v1c_IS2021`, `S_off_v1cP_IS2022`, `debias.PIT-LIQ50`); `data/research/v11u/S_d2_boot_primary.npy` (4,000 draws); `data/research/v1ch/S_d_boot_primary.npy`; `facts/tables/book_v1c.json` (`debiasing`).

**Caption:** Figure 7 – De-biasing the Book v1c in-sample Sharpe ratio, from 1.40 to 0.98.

**Notes.** IS annualised Sharpe ratios. Steps: official v1c 2021-01 to 2026-06, with the TRB stream (1.396); forward-producible v1cP from 2022-01 (1.379); coin-selection correction Δ_crypto = 0.284 (V1CH; official six coins against the point-in-time LIQ6-H rule on the survivorship-safe analog), giving V1CH S_d = 1.10 (80 % interval 0.55–1.65); futures-universe correction on the six-coin basis, 0.099; interaction, 0.014; the result is V11U S_d2 = 0.98. The market correction Δ_market = 0.113 equals 0.099 + 0.014. The violin and the whisker show the 4,000 stationary-bootstrap draws of S_d2 and their 80 % interval, 0.44–1.55. The dashed line is the BOOKX honest walk-forward book (0.40), a family-level lower reference. Source: own calculations from the V1CH (`7653dfc`) and V11U (`ae39979`) outputs.

## Figure 8: `fig08_random_universe.pdf`

**Data:** (a) `data/research/v1ch/rand.npz` (`Y__WF13`, IS column; 500 sets), `data/research/v1ch/book.json` (`debias.A_six.WF13` 0.944, `by_rule["LIQ6-H|WF13"].A_rule` 0.660); (b) `data/research/v11u/book_rand.npz` (`BOOT`, IS column; 500 universes), `data/research/v11u/book.json` (`analog_sharpes["LIQ6-H|OFFICIAL"]` 0.659).

**Caption:** Figure 8 – Where the chosen universes sit among random ones: (a) random six-coin sets, (b) bootstrap futures universes.

**Notes.** Analog Book v1c Sharpe ratios, IS 2022-01 to 2026-06, through the frozen book composition. (a) 500 point-in-time six-coin sets drawn each 1 January from the eligible coins (futures sleeve = WF-13); the official six sit at the 87th percentile and the LIQ6-H liquidity rule at the 20th. (b) 500 bootstrap draws (with replacement, official size) of the 46-market futures universe, with LIQ6-H coins; the official list sits at the 70th percentile at book level. At sleeve level the official list is at the 74th (73.4 %) percentile of the same bootstrap (V11U §3). "P" = share of draws below the marked value. Source: own calculations from the V1CH and V11U outputs.

## Figure 9: `fig09_forward_odds.pdf`

**Data:** grid re-simulated with the frozen V1CH simulator (`src/ai_trader/research/v1ch/odds.py`: `path_idx`, `simulate`, `rules`, unchanged) on `data/research/bookv1/book_daily_v1c.parquet` (`v1cP`, IS 2021-01..2026-06). It reproduces `data/research/v1ch/odds.json` `power_curve_Fc` exactly (31 points, max abs diff 0; daily sd identical). Scenario markers from `data/research/v11u/odds.json` (`scenarios.*.Fc`) and `data/research/v1ch/odds.json` (BOOKX 0.40).

**Caption:** Figure 9 – Probability of each registered verdict of the frozen Book v1c forward read, as a function of the true Sharpe ratio.

**Notes.** H-BOOKV1-Fc, 182 book days from 2026-12-27. Success: Sharpe > 0, Newey–West t (lag 10) ≥ 1.04 and |max drawdown| ≤ 15.17 %. Contradicts: Sharpe < 0 and t ≤ −1.04, or a drawdown breach with Sharpe < 0. Otherwise inconclusive. Each point uses 20,000 paths from a stationary bootstrap (mean block 20 days) of the standardised v1cP IS returns, rescaled to 10.1 % volatility and shifted to the stated Sharpe; the paths are common across scenarios. Open markers are the registered scenarios. P(success) is 0.12 at zero edge, 0.36 at 0.98, 0.40 at 1.10 and 0.50 at 1.38. It reaches 0.5 at a true Sharpe of 1.39 and 0.8 at 2.39. Under the V11U predictive distribution the odds are 0.37 / 0.58 / 0.05. Source: own calculations with the V1CH simulator.

## Figure 10: `fig10_marginal.pdf`

**Data:** latest result row per id and segment in `research/hypotheses_results.jsonl` (paths per id in `make_figures.py: CANDS`; rows listed in `figures_data/fig10_marginal.csv`); two candidates without a Sharpe delta in their rows (H-IN3-08 FSKEW-FIN, H-CASCLONG-M1) from `facts/tables/backtests_intake_tail_mm_rv.csv` (`book_delta_sharpe`).

**Caption:** Figure 10 – Marginal contribution of each §3a candidate to the Book v1c Sharpe ratio, in-sample and holdout.

**Notes.** Δ Sharpe = Sharpe of v1c with the candidate minus Sharpe of v1c, annualised. IS runs 2021-01 to 2026-06 (H-OPTW3-8 from 2021-07) and HO from 2026-07 to each study's data edge. Rows are sorted by the IS value. Walk-forward-gated candidates enter only when their expanding-window test passes. Book variants (re-walked streams, resizing, execution) are paired comparisons against the same re-walk. Lines are 90 % paired stationary-bootstrap intervals where the row stores them; seven candidates have none (H-OPTW3-10bk, H-STRANGE1-M2, H-STRANGE1-M5, H-CARRYX-16, H-CARRYX-20, H-IN3-08, H-CASCLONG-M1), and intervals are cut at the axis limits (arrows). TRENDX uses a daily-analog v1c base. The CARRYX values are gains against v1c with the carry third in cash; against T-bills on that third they are +0.077 / −0.035 and −0.106 / −0.081. Not shown: eight candidates whose walk-forward gate never opened (Δ = 0 IS and HO: H-OPTW3-4bk, -7bk, H-O6F-BK, H-SVIX-5, H-STRANGE1-M1, -M3, -M4, -M6), and candidates measured against Book v1b (INTAKE1/2, COMPA/B, OPTW2, CARRYX-9a/9b/12). Source: own calculations from the results ledger and the programme fact tables.
