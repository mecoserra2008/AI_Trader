# TFLATE premise D-TFLATE-P (2026-12-30)

Programme TFLATE (IDEATION-14, research/ideation/2026-12-30c_candidates.md, programme 1; commit 9cedd84). This is the charter v3 PS-1 / RB-1 step before registration. It holds reproductions, counts, the session function, the lake inventory and power. No pre-market, close-hour or 2027 statistic of a TFLATE target was computed.

- **Code:** src/ai_trader/research/tflate/ (common, data, premise, run, later, record). It is frozen at this commit. The later reads pin 61 sha256 values: their own functions, the TFTRAIT / SESSIG / TFRISK functions they call, TFTRAIT's three klines tables, instruments_info.csv and a hash of the constants (calendar, windows, floors, burn-in days read from config). Tests: tests/test_tflate.py (12, offline).
- **Outputs:** data/research/tflate/premise.json (all_pass true, 20 / 20 checks) and premise_a .. premise_g.json.
- **Run:** under the governor (light slot, 1 thread, `--mb 1000`, name tflate), about 30 s. Nothing was downloaded. The lake was only read (Lake.read_asof). No config, crate, engine, desk loop, producer or process was touched. SPYUSDT and the gold tokens PAXGUSDT / XAUTUSDT are excluded; none of the three is in the TradFi universe.

## a. RB-1: TFTRAIT's two TradFi survivors, rebuilt exactly

TFTRAIT's tables (bars_screen, days_screen, daily_screen) still match the sha256 its premise pinned. Rebuilt with TFTRAIT's frozen code and seeds:

| statistic | rebuilt | TFTRAIT (res_*.json) | units |
|---|---|---|---|
| TRT-TFGAP partial | 0.621730 (boot p10 0.562933) | 0.621730 (0.562933) | 203, list equal |
| REP-VOV-TF partial | 0.441417 (boot p10 0.348366) | 0.441417 (0.348366) | 159, list equal |

## b. RB-1: SESSIG's post hoc pre-open finding, rebuilt exactly

- `posthoc_hit_by_hour.json`: the hit rates by New York hour (weekdays) and by session class, in both segments, were rebuilt exactly from SESSIG's cached lake panel with SESSIG's frozen first-passage code.
- `tflate.data.preopen_rows` (MEC-TFPREOPEN-L's origin builder) equals SESSIG's `y_house_4_3` on all 13,854 compared HO origins (0 mismatches).
- **The 2026 parent** (post hoc, already published by SESSIG). The stop is k = 3 house sigma over 4 h, on the 30 stock / ETF perps, 2026-07-01 .. 12-28, NYSE days:
  - Hit rate when placed at the 06:00-09:00 ET opens: 15.6 % (6,156 origins). By hour: 12.1 / 17.0 / 16.9 / 16.2 %.
  - Hit rate when placed at the 10:00-14:00 ET opens: 2.66 % (7,698 origins). By hour: 5.7 / 2.4 / 1.7 / 1.9 / 1.7 %.
  - Ratio 5.86. The symbol-day bootstrap 90 % interval is 5.21-6.64; the day bootstrap interval is 4.86-7.29.

## c. Session function (TFRISK / JANREP calendar extended to 2027 H1)

- `tflate.common.session_of` equals `janrep.common.session_of` on all 4,634 bar hours of TFTRAIT's panel. It also matches on every hour from 2026-12-01 to 2027-02-28 (2,160 hours).
- TFTRAIT's open and session flags equal the new ET labels on every bar.
- **2027 January-June NYSE closures added:** 01-01, 01-18, 02-15, 03-26 (Good Friday), 05-31, and 06-18 (Juneteenth observed). All are weekdays, and no early close falls in the window.
- DST checks: 2027-03-12 14:00 UTC and 2027-03-15 13:00 UTC are both 09:00 ET.

## d. D-TF-LAKE30: what the 2027 reads can use

- **The lake has all 30 TradFi stock / ETF perps at 1h.** The last bar is 2026-12-30 03:00 UTC (1.1 h old when read), and no hour is missing on any symbol.
- **Only 10 of them have lake history before November.** For the other 20, the first lake bar is 2026-11-05 21:00 UTC. After the house sigma's 30-day burn-in, a lake-only 2026 H2 window would start around 2026-12-05 for those 20.
  - **Design consequence (fixed before registration):** the 2026 H2 predictor window W1 of REP-TFGAP-L, REP-VOV-TF-L and TRT-TFCLOSE-L comes from TFTRAIT's sha-pinned klines tables (bar opens 2026-07-01 .. 12-01). That data is known today.
  - The 2027 target window W2 (bar opens 2027-01-04 .. 06-25) comes from the lake, read point in time on 2027-07-06.
  - Klines equal lake LAST 1h OHLC (within 1e-6 relative) on 49,330 of 49,358 overlapping bars (99.94 %).
- **W1 eligibility in the universe:** gap 30, close 30, vov 29. CORZUSDT drops out of vov.
- **TFTRAIT's pipeline runs on lake bars:** 30 symbols have valid bars in December, and all 30 pass the gap floors there (counts only).
- Removed-hour shares since 07-01 are 0-13 %: CORZ 13 %, XLE 8 %, the rest 4 % or less. No symbol is dead.
- **The klines refresh (data gap 1) is not assumed.** The later reads run on the 30 lake symbols as registered. A read on about 250 refreshed symbols would be a new id.

## e. Counts on TFTRAIT's halves (07-01 .. 10-15 / 10-16 .. 11-30)

- **TRT-TFPREMKT:** 203 eligible symbols (161 stocks, 42 ETFs). Each needs at least 30 pre-market bars, 15 open bars and 30 us_cash bars per half, and must not be dead. Median pre-market bars per symbol: 129 / 93.
- **TRT-TFCLOSE:** 203 eligible symbols. The floors are at least 15 close bars on full NYSE days and at least 30 us_cash bars without the close bar. Median close bars: 43 / 30. The post-close arm also has 203.
- NYSE days: 75 in half 1 and 31 in half 2, one of them the 11-27 early close (its 15:00 bar is excluded).

## f. Metric sanity (synthetic)

- The trait rule passes a persistent synthetic trait and does not pass a null.
- A collinear control gives a finite partial.
- The cluster-ratio bootstrap recovers a true ratio of 5 (lower bound above 1.5) and a true ratio of 1 (upper bound below 3).

## g. Power (from the counts; Spearman SE sqrt(1.06 / (n - 3 - k)); pass = rho >= 0.3 and lower 10 % bound > 0.1)

| id | n | k | power |
|---|---|---|---|
| TRT-TFPREMKT | 203 | 3 | 0.99 at a true partial of 0.45 (the ideation's); 0.78 at 0.35 |
| TRT-TFCLOSE | 203 | 3 | 0.94 at 0.40; 0.50 at 0.30 |
| REP-TFGAP-L | 30 (lake) | 2 | 0.72 at a shrunk 0.45 (0.99 with about 200 refreshed symbols) |
| REP-VOV-TF-L | 29 (lake) | 4 | 0.37 at a shrunk 0.30 (0.50 at 159) |
| TRT-TFCLOSE-L | 30 (lake) | 3 | 0.49 at 0.35 (0.78 at 200) |
| MEC-TFPREOPEN-L | 30 symbols, about 120 NYSE days | | 1.00 at the 2026 ratio 5.86; 0.74 at a shrunk ratio of 3.25 (ln R x 2/3); day-cluster SE of ln R 0.124 |

- The ideation's realistic powers (0.65 / 0.55 for the two traits) assumed a weaker observed effect, and the table uses the ideation's own true effects. Read the trait powers as upper bounds: META3 found two-segment claims 2.7x optimistic.
- REP-TFGAP-L's lake power is higher than the ideation's 0.50 because W1 uses the stored klines, so all 30 symbols carry a full predictor window.

## Registration consequences (fixed here, before any statistic)

- **Segments.** Every TFLATE id is one clean_holdout row. The run-now traits use TFTRAIT's internal split. The later reads compare W1 (2026 H2) against W2 (2027 H1).
- **Rules.**
  - The traits use TRT-TFGAP's rule: supports iff rho >= 0.3 and the symbol-bootstrap P*(rho* <= 0.1) < 0.10. They contradict iff the Fisher ub95 and the bootstrap p95 are both below 0.1.
  - MEC-TFPREOPEN-L supports iff the ratio is at least 3 and the decisive lower bound exceeds 1.5. The decisive bound is the smaller of the symbol-day and day cluster bootstrap 5th percentiles, which is harsher than the ideation's symbol-day bound alone.
- **Controls.**
  - TRT-TFPREMKT controls for L_cash, mean ln sigma and the open-bar |z|.
  - TRT-TFCLOSE controls for L_cash_x (us_cash bars without the 15:00 ET bar, so the control never contains the target bar), mean ln sigma and the open-bar |z|. TFTRAIT's full L_cash is an arm.

## Mistakes found and fixed in this step

- **A lake-only W1 would have been one month long for 20 symbols.** The first D-TF-LAKE30 draft counted W1 eligibility on lake halves and found 10 symbols. The design moved W1 to the stored klines (see d). No statistic was involved.
- **The first klines-vs-lake comparison used a 1e-9 relative tolerance on closes and found 4 % equal.** TFTRAIT's tolerance is 1e-6 on OHLC; with it, the share is 99.94 %.
