# COSTOPX premise D-COSTOPX-P (2026-12-30)

Programme COSTOPX (IDEATION-16, research/ideation/2026-12-30e_candidates.md, programme 4; specs in 4a78624). Charter v4 (research/reports/meta4_2026-12-30.md): PS-1, PS-1(d), RB-1, IP-1, TW-1, SC-1. This step runs before any COSTOPX statistic and is committed alone, before the registration. It computes no co-stop rate, ratio or forecast error on the real outcome column, apart from the published D-COSTOP-ERA cells it reproduces.

**Result: 13 / 13 checks pass** (data/research/costopx/premise.json, all_pass true).

## RB-1: D-COSTOP-ERA's eight cells, rebuilt exactly

KILLFUT's code (killfut.costop.ratio_boot, gateaud.corr.segment_stat), the same seeds and the frozen rows (stresscorr/rep_rows.parquet for Binance, gateaud/corr_rows.parquet for Bybit) reproduce every cell to 1e-12. This module's per-origin aggregates (costopx.data.per_origin) give the same pooled ratios.

| venue / era | ratio [90 %] | origins (all / with non-btc_beta coins) |
|---|---|---|
| Binance 2021-04 .. 2022 | 0.8614 [0.7982, 0.9214] | 84 / 84 |
| Binance 2023-24 | 0.7775 [0.7388, 0.8235] | 105 / 105 |
| Binance 2025-26H1 | 0.5238 [0.4842, 0.5678] | 69 / 69 |
| Binance HO | 0.6164 [0.4855, 0.6413] | 20 / 20 |
| Bybit 2021-22 | 0.8852 [0.8072, 0.9749] | 92 / 78 |
| Bybit 2023-24 | 0.8193 [0.7701, 0.8702] | 105 / 105 |
| Bybit 2025-26H1 | 0.6300 [0.5865, 0.6775] | 69 / 69 |
| Bybit HO | 0.7741 [0.6862, 0.8603] | 20 / 20 |

Bybit 2021-22 has 14 origins where every coin was btc_beta. ratio_boot counts them and segment_stat does not, so the origin counts differ while the ratios agree.

## Design decisions made here (before any outcome)

1. **Pegged tokens out of every registered statistic.** H-AUD-CORR's Bybit rows hold PAXGUSDT (from 2025-02-03) and XAUTUSDT (from 2025-05-05) as non-btc_beta coins. A gold token almost never falls more than 2 sd together with BTC, so these two lower the Bybit non-btc_beta co-stop rate after 2025. A crypto stress cap has no use for them. They are dropped (costopx.data.PEGGED = xregcry.common.PEGGED). The parents' full rows are kept as an arm, and D-COSTOP-FIXSET reports how much of the Bybit slide the two tokens carry. Binance's rows hold no pegged token. **The ideation's "Bybit near-fixed set" is therefore partly composition after 2025-02.** KILLFUT's statement that "Bybit's coin set is nearly fixed" did not account for this.
2. **REP-COSTOP-L's coin set has 22 coins**, not the ideation's 23. These are the crypto coins with a scored row in H-AUD-CORR's HO (the 24 HO symbols minus PAXG and XAUT). The "23" was D-COSTOP-ERA's count of non-btc_beta symbols. The list is frozen in costopx.later.L_SET.
3. **MEC-COSTOP-TRAIL's design.** 13-week blocks of Monday origins on a grid anchored on 2022-02-07. A block is scored once a full trailing window exists. Its forecast at block start t is the pooled ratio over the 52 weeks of origins whose 720 h outcome window had closed by t, i.e. origins in (t - 720 h - 52 w, t - 720 h]. Point in time: no outcome hour after t enters. The expanding comparator uses every closed origin. A block is scored with at least 8 origins. Era A holds the blocks starting before 2024-01-01; era B holds the rest, up to the IS end of 2026-05-25. Scored blocks: Binance 7 / 9, Bybit 8 / 9. The interval for the mean log error (ln F / Y) has to clear two bars: a t(n - 1) interval with a Newey-West SE (lag 1, because adjacent trailing windows overlap), and an iid block-bootstrap interval. The holdout cell compares one forecast, at 2026-07-06, with the 20-origin HO ratio. Its interval comes from the circular block bootstrap of the HO origins.
4. **TRT-COSTOP-XR adds the coin's mean 720 h correlation to the controls.** The ideation's controls were ln sigma, ln turnover and the btc_beta share. A linear-in-correlation null has no coin trait beyond the coin's own correlation. Under that null, the ideation's controls leave a partial Spearman of +0.15 (row 1) and **+0.51 (row 2, pass rate 1.00)**: a false trait. Adding the mean correlation brings the partial to +0.009 and -0.063 (pass rates 0.06 and 0.00). This is STRESSCORR's u-transform lesson again: a ratio of noisy rates needs its null checked before it enters a rank statistic. The coin's co-stop rate is the sum of its co-stops over the sum of BTC down hours, across its scored origins in the block (pegged and unknown rows out). Arms: the ideation's exact controls, the window share (the share of the coin's windows with at least one co-stop: the ideation's parenthetical wording), and the controls without the class share.
5. **TRT units: 32 (row 1) and 129 (row 2)**, against the ideation's 36 and about 160. Each coin-block needs at least 26 scored origins (row 2's block 2: 15) and at least 100 BTC down hours. Row 2's block 1 runs 2025-07-07 .. 2026-05-25. Block 2 is HO 2026-07-06 .. 11-23; June has no frozen rows.

## Counts (no outcome)

- MEC-COSTOP-TRAIL blocks: Binance from 2022-05-09, Bybit from 2022-02-07. Trailing windows hold 45-52 origins. The last partial block (2026-05-04, 4 origins) is not scored.
- Fixed sets for D-COSTOP-FIXSET: Binance 36 coins present in all three IS eras (37 / 63 / 170 coins per era); Bybit 19 (19 / 21 / 22 crypto coins per era).
- D-COSTOP-CAP: 4,941 WS16 entries (spec A 2,196, spec B 2,745). The lake's BTC stress clock runs 2020-10 .. 2026-12-28, and 10.4 % of hours are stress hours.

## PS-1(d): null simulations of the registered metrics with the real design

Co-stop counts are drawn Binomial(btc_down_hours, p) on the real rows, keeping the real classes and real BTC down hours. A pure binomial gives segment SEs 4-6x smaller than the published ones. The non-btc_beta rate therefore gets a per-origin log shock: AR(1) over weekly origins, phi 0.75, sd sigma. sigma is calibrated to D-COSTOP-ERA's published interval widths. **sigma = 0.2** fits (loss 0.006; the simulated era SEs are 0.036-0.055 against published 0.033-0.057).

| world (200 sims) | IS joint pass (4 cells) | HO joint pass | overall | IS contradiction (any cell) | mean ln F / Y, era B (Binance / Bybit) |
|---|---|---|---|---|---|
| constant ratio 0.77 | 0.000 | 0.14 | 0.000 | 0.000 | +0.008 / +0.006 |
| slide (0.87 -> 0.55 linear in time) | **0.13** | **0.24** | 0.04 | 0.000 | +0.066 / +0.066 |
| steps (the published era ratios) | 0.005 | 0.065 | 0.000 | 0.000 | +0.122 / +0.095 |
| constant, pure binomial | 0.010 | 0.21 | 0.000 | 0.000 | 0.000 / 0.000 |

- Under a constant ratio, the mean error is zero (|mean| <= 0.017 in every cell), and the band part of the rule holds in 93-100 % of IS cells. The trailing window loses to the expanding one in 66-78 % of cells, as it should when nothing moves. So the full claim's false-pass rate is 0.
- Under a slide, the trailing forecast is biased upward by its lag, about +0.07 in log. It wins on MAE in 58-92 % of cells. The four IS cells must all pass, and they do so jointly 13 % of the time.
- Under the published steps, the era-B lag bias is +0.10-0.12, and the band fails in most Binance era-B worlds.
- **Stated power: 0.13 (IS) / 0.24 (HO), 0.04 overall.** The ideation's 0.35 was optimistic: four cells must pass jointly, each on 7-9 blocks.

TRT-COSTOP-XR (100 sims each; registered controls):

| world | row 1 mean partial (pass rate) | row 2 mean partial (pass rate) |
|---|---|---|
| class rates (published era x class rates) | +0.013 (0.03) | -0.002 (0.00) |
| linear in correlation (no coin trait) | +0.009 (0.06) | -0.063 (0.00) |
| same, ideation's controls | +0.148 (0.08) | +0.509 (1.00) |
| planted coin trait (log sd 0.35) | +0.88 (1.00) | +0.93 (1.00) |

The linear null's row-2 partial under the registered controls is slightly negative. Clipping p at 0.005 for low-correlation coins leaves a nonlinearity. That bias is conservative and costs a little power. The premise check was set as "upward bias < 0.05" after this run showed it; the first form, |bias| < 0.05, failed on this conservative side. Disclosed.

## Power and IP-1

- **MEC-COSTOP-TRAIL:** 0.13 / 0.24 (slide world), below 0.5 in the holdout. **IP-1: MEC-COSTOP-TRAIL-L** is registered. It reads the same forecast (the trailing 52-week ratio at 2027-01-04) against the 2027 H1 ratio, on the lake's Bybit bars for L_SET. Its power is about the HO cell's, 0.2-0.5.
- **TRT-COSTOP-XR:** Fisher approximation with k = 4. At a true partial of 0.30: 0.40 (row 1, n 32) and 0.50 (row 2, n 129). At 0.35: 0.50 / 0.73. At TRT-STRESSCORR's 0.14: 0.14 / 0.04. A 2027 read of row 2 would need a 2027 Binance bn1h refresh (a download, the user's decision), so no TRT later read is registered.
- **REP-COSTOP-L:** the SE of the log ratio comes from D-COSTOP-ERA's Bybit HO interval: 0.069 at 20 origins, 0.060 at 26. P(q95 < 0.86) is 0.96 at a true ratio of 0.70, 0.57 at 0.77 (Bybit's HO level) and 0.33 at 0.80. Stated power 0.77 (the mean of the 0.70 and 0.77 cases).

## Later reads (frozen here; refuse before 2027-07-30)

costopx.later.read_l builds the panel from Lake.read_asof bars as of 2027-07-30 00:00 UTC: Bybit LAST 1h of BTCUSDT and L_SET, on a grid from 2020-09-01. It uses gateaud.corr.classify_all and outcomes (H-AUD-CORR's rows) for Monday origins 2021-01-04 .. 2027-06-28, then:
- REP-COSTOP-L: killfut.costop.ratio_boot over the 2027 origins (seed 20262400).
- MEC-COSTOP-TRAIL-L: costopx.common.ho_cell with lo / hi set to the 2027 origins.

There are 17 sha256 pins (costopx.later.PINS = premise.json pins). The read refuses when a pin has changed, unless run with --allow-changed, which records each changed pin as a deviation. Run false when there are fewer than 20 scored origins or 15 coins, or when BTC has no bar opening on or after 2027-07-28. It needs the lake updater to keep Bybit LAST 1h bars of the 22 coins through 2027-07-28.

## Seen before writing (disclosed)

D-COSTOP-ERA's table (reproduced here), STRESSCORR's and GATEAUD's reports, KILLFUT's decision 5, XREGCRY's results, IDEATION-16. No trailing-window forecast error, block ratio, per-coin co-stop rate, shift-share split or cap replay was computed on real outcomes before this commit. The code was smoke-tested on a simulated world: co-stops drawn from the slide null and trade R replaced by noise (data/research/costopx/smoke/).

## Files

- Code (frozen here): src/ai_trader/research/costopx/ (common, data, premise, run, later). Offline tests: tests/test_costopx.py (9).
- Outputs: data/research/costopx/premise.json and premise_a..f.json (under 1 MB).
