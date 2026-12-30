# OPTREL premise D-OPTREL-P: can O6F's implied-variance row be built for every day, and does REP-IEV-CPI reproduce?

**Programme.** OPTREL, IDEATION-19 2026-12-30h (research/ideation/2026-12-30h_candidates.md, commit 08671d6), programme 6: MEC-IEV-NFP (primary) and MEC-IEV-CPI-ALL, with the IP-1 later reads MEC-IEV-NFP-L and MEC-IEV-CPI-ALL-L. This premise ran **before registration and before any OPTREL statistic**. Code: src/ai_trader/research/optrel/ (common, build, stats, premise, run, later, record). Outputs: data/research/optrel/premise*.json and days_BTC.parquet. Every job ran under the governor (light slot, `--mb 1200`, 1 thread). **14 / 14 checks pass.**

**Schedule (disclosed).** IDEATION-19 dates its programmes after 2027-01-01 02:00 UTC. The desk launched OPTREL on 2026-12-30 with a hard stop at 20:15 UTC, before the BiG360 scanner window. No design element depends on the date.

## 1. What was built, and from what

The spec asks for w1 on every day: the D+1-expiry ATM total implied variance at D 08:00 UTC, from O6F's estimator. O6F's estimator does not read the trade files directly. It reads the OPTW2 svi smiles, which were fitted on the option history's hour-07 trade aggregates for every day 2020-01-01 .. 2026-12-04, and then the SVIX tick-built fits. Those fits already exist for every day. So `optrel.build` calls O6F's own `o6fomc.build.price_day` on `optw3.common.Ctx3("BTC")` plus `o6fomc.build.fix_ext` for every calendar day from 2020-01-01 to O6F's LAST (2026-12-17), without the monetisation trades. The run took about one second.

**The irreplaceable option history (data/research/options) was not opened.** The spec's feasibility note ("rows built from 250 MB of hourly trades") overstated the work: the fits derived from those trades were already on disk. Nothing was moved, renamed or written there.

| year | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|
| rows built | 366 | 365 | 365 | 365 | 366 | 365 | 351 (to 12-17) |
| ok rows (D+1 smile with >= 3 strikes, w1 > 0) | 314 | 365 | 353 | 359 | 366 | 365 | 350 |

| segment | ok days | strikes median (p10) | fit RMSE median (p90) | fit on the same day's hour 07 |
|---|---|---|---|---|
| A2020 (arm) | 314 | 7 (4) | 0.0105 (0.0264) | 95.5 % |
| E1 2021-22 | 718 | 7 (5) | 0.0073 (0.0162) | 98.3 % |
| E2 2023-24H1 | 541 | 10 (6) | 0.0048 (0.0102) | 98.2 % |
| E3 2024H2-26H1 | 730 | 10 (6) | 0.0037 (0.0080) | 99.0 % |
| HO 2026-07 .. 12-17 | 169 | 9 (5) | 0.0031 (0.0082) | 98.8 % |

The remaining 1-4.5 % of days use O6F's fallback (the latest fit of that expiry ending within 24 h).

## 2. Coverage of release days (no event-day w1 read)

Calendar: data/research/news/events/events.parquet (sha256[:16] 6133404fe9cba040, as the ideation). CPI and NFP rows count when their schedule was known before the release, as in FOMCX. Matched days use FOMCX's frozen REP-IEV-CPI rule: same weekday at weeks -4..-1 and +1..+4; no FOMC statement within 3 calendar days; no calendar event of any kind on the day; an ok row with finite rv1. At least 2 matched days are required.

| kind | rule | A2020 | E1 | E2 | E3 | HO |
|---|---|---|---|---|---|---|
| NFP | usable / calendar | 11 / 12 | 24 / 24 | 18 / 18 | 23 / 23 | 6 / 6 |
| NFP | matched days, mean | 5.0 | 5.4 | 5.9 | 5.7 | 4.8 |
| NFP | strict-rule matched mean (arm) | 3.8 | 3.5 | 4.1 | 3.7 | 3.2 |
| CPI | usable / calendar | 11 / 12 | 24 / 24 | 18 / 18 | 23 / 23 | 6 / 6 |
| CPI | matched days, mean | 5.5 | 5.9 | 6.3 | 6.0 | 5.8 |
| CPI | strict-rule matched mean (arm) | 3.6 | 3.5 | 4.0 | 3.8 | 3.2 |

The one missing 2020 day of each kind (NFP 2020-01-10, CPI 2020-01-14) has no ok row. The holdout has **6** events per kind (the ideation said 5): the SVIX fits extend the rows to 2026-12-17, so NFP 2026-12-04 and CPI 2026-12-10 are covered.

**Matched rule: the ideation's wording versus the frozen rule (disclosed).** The ideation describes O6F's rule as "no calendar event within 3 days". The frozen rule that REP-IEV-CPI ran excludes FOMC within 3 days and any event on the day. The literal wording would cut the matched days from about 5.5-6 to about 3.5-4 per event. The window w1 prices (D 08:00 to D+1 08:00) cannot contain a release on another calendar day. The registered rule is therefore the frozen one, which RB-1 reproduces. The literal rule is an arm.

## 3. RB-1 reproductions

- **O6F's rows.** On O6F's 384 days (days_BTC.parquet), the rebuilt w1 equals O6F's exactly: max |ln ratio| 0.0 on 375 pairs with w1, and the ok flag agrees on 384 of 384.
- **REP-IEV-CPI's per-event lev on its 24 days** (E1 2022-23: 8; E2 2024-26H1: 14; HO: 2) is reproduced exactly (max |diff| 0.0, same 24 dates) from O6F's rows and from the rebuilt rows restricted to O6F's day set. On those 24 days, the full rebuild offers the same matched days as O6F's rows: O6F's ±4-week matching around FOMC already contained them. So REP-IEV-CPI's values carry into MEC-IEV-CPI-ALL unchanged. No lev was computed on the full rows.
- **Matched rule.** `fomcx.common.o6f_matched(D, every_fomc, every_utc - {D})` equals `optrel.common.matched(D)` on every CPI and NFP date. The CPI calendar equals FOMCX's.
- **Ledger family.** `ledger.family_of("O6FOMC")` maps to **OPTIONS** on origin's trials.yaml (n_trials OPTIONS 1,250, PROGRAM 14,022 today). This is the label REP-IEV-CPI used.

## 4. PS-1(d): the design null on the real matched sets, and power

Design null: for each event, one of its matched days becomes the pseudo event against its other matched days (fomcx.stats.pseudo_mean, 20,000 reps). Only matched-day w1 is read. The table shows the calibrated thresholds, the ideation's literal bootstrap rule (mean > 0 and event-bootstrap lb90 > 0, 1,000 null draws of 1,000 resamples) applied to null pseudo events, and the power of the calibrated rule at injected log bumps.

| kind / segment | pass above (q95) | fail below (q05) | null sd of the mean | literal rule: null pass / fail rate | power at bump 0.1 / 0.2 / 0.3 | mean at bump 0.3 |
|---|---|---|---|---|---|---|
| NFP E1 (24) | 0.174 | -0.173 | 0.104 | **0.064** / 0.066 | 0.25 / 0.59 / 0.89 | 0.299 |
| NFP E2 (18) | 0.177 | -0.171 | 0.106 | **0.056** / 0.071 | 0.24 / 0.58 / 0.88 | 0.302 |
| NFP E3 (23) | 0.185 | -0.176 | 0.110 | **0.054** / 0.091 | 0.21 / 0.53 / 0.85 | 0.301 |
| NFP HO (6) | 0.438 | -0.418 | 0.261 | 0.082 / 0.127 | 0.11 / 0.18 / 0.30 | 0.296 |
| NFP A2020 (11) | 0.297 | -0.268 | 0.172 | 0.066 / 0.100 | 0.13 / 0.28 / 0.49 | 0.300 |
| CPI E1 (24) | 0.149 | -0.149 | 0.091 | **0.070** / 0.064 | 0.30 / 0.70 / 0.95 | 0.298 |
| CPI E2 (18) | 0.173 | -0.169 | 0.103 | **0.057** / 0.067 | 0.25 / 0.59 / 0.89 | 0.299 |
| CPI E3 (23) | 0.166 | -0.156 | 0.097 | **0.064** / 0.067 | 0.25 / 0.63 / 0.92 | 0.299 |
| CPI HO (6) | 0.421 | -0.406 | 0.249 | 0.097 / 0.102 | 0.10 / 0.20 / 0.32 | 0.301 |

- **The literal rule is miscalibrated.** Its null pass rate is 0.054-0.070 per IS era against a nominal 0.05, and its fail rate is up to 0.091. This is the small-sample percentile bootstrap's usual anti-conservatism. **Fixed before registration:** the registered rule is the calibrated reading of the same 90 % band (FOMCX's REP-IEV-CPI construction). A segment passes iff mean lev > 0 and above the null q95. It fails iff mean lev is below an independent null draw's q05. The bootstrap band is a companion with no verdict weight.
- **An injected 0.3 log bump is recovered** (0.296-0.302) in every segment.
- **Joint IS power** (all three eras must pass): NFP 0.012 / 0.181 / 0.662, CPI 0.018 / 0.261 / 0.777 at bumps 0.1 / 0.2 / 0.3. The ideation's placeholder of 0.35 sits at a bump of about 0.22. REP-IEV-CPI's IS means (0.57 and 0.36) would be detected easily if CPI-ALL resembles them.
- **IP-1.** Holdout power is 0.18-0.20 at 0.2 and 0.30-0.32 at 0.3, below 0.5. Both ids therefore get a later read on the 2027 releases (MEC-IEV-NFP-L, MEC-IEV-CPI-ALL-L, read on or after 2028-01-10). These need a user-approved refresh of the option history and its fits through 2027. Nothing is downloaded here.

## 5. Pins (sha256[:16])

events.parquet 6133404fe9cba040; o6fomc/days_BTC.parquet c43ebceb33d0e9ee; optrel/days_BTC.parquet 724e9f248ba41f96; fomcx/res_fomcx.json 6ee72269c8e57e78; OPTW2 smiles (84 files, hash of hashes) 3fba3a294247b1ba; svix/ext_BTC_smiles.parquet ae85ceb31d91e66b.

## 6. Seen before writing (disclosed)

Seen: every number in the FOMCX, O6F, RELGAP, D2SCOPE and D2FINE reports, in particular REP-IEV-CPI's per-event lev on its 24 CPI days (IS means 0.572 / 0.362, HO -0.133; 2020-21 arm 0.058) and O6F's FOMC pricing (about 1.49x). Not computed: any NFP-day w1 or lev, and any lev on a CPI day outside REP-IEV-CPI's 24.

## 7. Mistakes (fixed before this commit)

- The first RB-1 comparison filtered events by OPTREL's eras instead of FOMCX's (2022-23 / 2024-26H1 / HO), so only 13 of 24 dates were compared (all equal). The filter was corrected to every event from 2022-01-01, and the check now compares all 24.
- One bare `python -c 1` probe was typed in a shell command during setup. It returned at once and read nothing, but the house rule is `.venv/Scripts/python.exe` only.
