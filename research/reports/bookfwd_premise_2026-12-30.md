# BOOKFWD premise D-BOOKFWD-P (2026-12-30)

Programme BOOKFWD (IDEATION-14, research/ideation/2026-12-30c_candidates.md, programme 6; commit 9cedd84). Two forward audits of book v1c' are registered here, both read on the bookv1_prime producer's first-seen 2027 H1 marks:

- **AUD-V1CP-VOL-L:** does v1c' hit its 10 % vol target?
- **AUD-V1CP-CORR-L:** does the crypto / FUT cluster correlation stay below 0.30?

This file is the charter v3 PS-1 / RB-1 step before registration. No v1c' book day exists yet, and no 2027 statistic was computed. The book D-checks of the programme (D-V1CP-STRESS, D-V1CP-DD, D-DDP95, D-BOOKX-FAM) are not part of this step.

- **Code:** src/ai_trader/research/bookfwd/ (common, premise, later). It is frozen at this commit.
  - `bookfwd.later` pins 17 sha256 values: its own functions, bookv1/spec.py, bookv1/forward_prime.py, frozen_spec_v1cprime.json and a constants hash.
  - It refuses before 2027-07-01, without the premise's all_pass, or when a pin changed.
  - Tests: tests/test_bookfwd.py (7, offline).
- **Outputs:** data/research/bookfwd/premise.json (all_pass true, 10 / 10 checks) and premise_a .. e.json.
- **Run:** under the governor (light slot, 1 thread, `--mb 1000`, name bookfwd), about 10 s.
  - bookv1 (spec, forward, forward_prime, v1c, backtest), bookx and the producer were imported read-only and never modified. Their frozen hashes still match.
  - Nothing was downloaded or started.

## a. RB-1: D-V1C-LKCAL rebuilt exactly

The ratio is the forward 60-day realised vol over the 10 % target, computed on `bookv1.v1c.books('v1b')` with D-V1C-LKCAL's code path. All 48 numbers (4 series x 2 segments x 6 statistics) equal data/research/ideation13/D-V1C-LKCAL.json; the largest absolute difference is 0.0.

- v1c IS median 1.020.
- Book (M x b) IS median 1.069.
- The crypto normaliser's IS median is 1.064, with 26 % of IS days outside [0.7, 1.4].

## b. The producer and its frozen spec

- **frozen_spec_v1cprime.json:** all 6 listed code / data hashes match the files (`v1cfwd.common.frozen_hashes`).
  - Set 2027-H1: BTC ETH SOL ZEC XRP HYPE.
  - Read day 2027-06-26.
- **Producer:** 3 cycles so far; the last ran at 2026-12-29 23:50 UTC (4.4 h before the premise).
  - `book_marks.jsonl` does not exist yet: no v1c' book day is finalised. The 2026-12-28 day waits for BTC / SOL marks, last marked 12-25.
  - XRP and HYPE entered on 12-28.
  - ZEC's slot is empty (no lake data). It counts 0 at its 1/6 weight, as the producer's frozen rule says.
- **The window:** 2027-01-04 .. 06-26 is 174 calendar book days, and no window row exists today.

## c. Mechanics (synthetic)

- **compose_prime:** v1cp = contrib_CRYPTO + contrib_FUT (largest gap below 1e-12; carry exactly 0).
- **The first-seen reader** keeps the first line per day and sorts by day.
- **The rules recover known truths:**
  - vol at the target is not contradicted;
  - vol at half the target contradicts;
  - independent clusters support the correlation claim;
  - a correlation of 0.75 contradicts it.

## d. Ledger family

The registry label BOOKV1-AUD maps to **TREND** under trials.yaml's regex (BOOKV1-.+). On origin's files today, n_trials(TREND) = 2,041 and PROGRAM = 13,828. Sidak readings would use these; both ids are audits with no p-value-based success rule.

## e. Power from the v1c history (the registered rules on non-overlapping 174-day windows)

The analog is v1c: the BTC / ETH / SOL crypto cluster with carry 0. It is in-sample with hindsight, and the components were chosen on IS + HO.

| | windows | share supporting | distribution |
|---|---|---|---|
| AUD-V1CP-VOL-L (ratio in [0.8, 1.25] with the 90 % block-bootstrap interval inside) | 11 (IS 2021-01 .. 2026-06) | **0.82** | ratio mean 1.006, sd 0.055; 2 windows inconclusive (intervals reaching outside the band), none contradicting |
| AUD-V1CP-CORR-L (decisive ub95 < 0.30) | 11 | **1.00** | r mean 0.013, sd 0.110; largest decisive ub95 0.297 (the window from 2024-05-03) |
| 2026 H2 (175 days) | 1 | | vol ratio 1.012 [0.85, 1.20] supports; r -0.109 (ub95 0.065) supports |

- v1c' differs from the analog: it has six slots, XRP and HYPE enter forward, and ZEC is empty.
- The crypto normaliser is noisier than the book (D-V1C-LKCAL), so the realistic powers are below these shares.
- The ideation's 0.85 / 0.80 are in line.

## Registration consequences (fixed here, before any statistic)

- **Window and data.**
  - The window is book days 2027-01-04 .. 06-26 inclusive, the first-seen rows of book_marks.jsonl (the first line per day wins).
  - With fewer than 157 finalised window days (90 %), both reads are data-failed (run false).
  - Rows are used as finalised: missing streams count 0 after 3 days and empty slots count 0. Flag counts are reported.
- **AUD-V1CP-VOL-L.**
  - Ratio = sd(v1cp_raw, ddof 1) x sqrt(365) / 10 %. The interval is a 90 % circular block bootstrap (block 10 days, 2,000 draws).
  - Supports iff the ratio and its interval lie inside [0.8, 1.25]; contradicts iff the interval lies wholly outside.
  - Arms: blocks 5 / 20, a HAC delta-method interval, each cluster's L_k c_k against the target, and days with M = 0.
- **AUD-V1CP-CORR-L.**
  - Pearson r of contrib_CRYPTO and contrib_FUT, the vol-scaled cluster contributions e_k L_k c_k.
  - The decisive ub95 is the larger of the paired block-bootstrap p95 and the Fisher ub95.
  - Supports iff ub95 < 0.30; contradicts iff the decisive lb95 > 0.30.
  - Arms: the worst 10 % of book days, Spearman, FUT-active days and 7-day sums.
- **Read date:** both on or after 2027-07-01.

## Mistakes found and fixed

None in this step.
