# OPTW1-R: ETH re-test at real Deribit ETH prints (2026-12-24)

**Research and paper only. Options are not authorised live.** No orders were sent, nothing was written to a venue, and live limits were not touched. This is a historical study, not a market read.

**Records**
- Registered before any ETH print statistic in block OPTW1-R, commit **865e771** (draft `research/hypotheses_pending/OPTW1_R.yaml`). The block discloses the model-priced OPTW1 results it follows.
- Parent report: [optw1_2026-12-24.md](optw1_2026-12-24.md). Existing OPTW1 rows are unchanged.
- Results: 10 new rows (H-OPTW1-8R, -8Rp, -1R, -6R, -D1; IS and HO each).
- Diary 2026-12-24: test, result, decision and the data-limit observation.

**Code and data**
- `src/ai_trader/research/options_download.py` now takes a `currency` parameter. BTC behaviour, paths and manifest are unchanged, and `tests/test_options_download.py` proves it.
- `src/ai_trader/research/optw1/eth_retest.py`, `eth_record.py`.
- ETH dataset: `data/research/options_eth/` (git-ignored).

## Plain-language summary

**1. Free ETH history only goes back two years.**
- history.deribit.com now serves currency-level trade history only for a rolling window of about 25 months.
- Before about 2024-11-21 every page comes back empty, for ETH and for BTC alike. Our BTC history was fetched on 2026-11-14, when the older data was still served.
- So ETH could be re-priced only for Friday entries **2024-11-29 .. 2026-12-11**: 83 in-sample (IS) weeks and 24 holdout (HO) weeks.
- The 2021–23 weeks that produced most of H-OPTW1-8's in-sample P&L **cannot be re-priced from this free source**. Doing that would need a paid source, which is your decision.

**2. At real prices, nothing in the re-test reaches the 3a tier.**
- **The O2 walk-forward (H-OPTW1-8R):** IS +0.01 %/wk (p 0.46), HO +0.07. **Inconclusive.**
- **The frozen pick (H-OPTW1-8Rp),** the book the forward read would trade: IS +0.00 %/wk (p 0.48), HO +0.06. **Inconclusive.**
  - At 1.5x costs it is IS −0.02.
  - With the forward logger's signal (the Thursday SVI fit) it is IS −0.02.
- **The same pick priced from the SVI model on the same weeks** was barely positive too (IS +0.03, p 0.41). Its earlier in-sample edge (+0.16, p 0.033) came from weeks before this window.

**3. The always-on ETH short was the part the model inflated.**
- At prints the always-on ETH weekly short straddle with the maker hedge (H-OPTW1-6R) is IS +0.10 %/wk (p 0.36) and HO −0.07. **Inconclusive.**
- At SVI prices the same weeks showed IS +0.21 and HO +0.24.
- On a per-trade basis, the SVI-priced short made **+0.16 % of capital more per trade** than the print-priced one (sd 0.78, 107 trades).

**4. The O1-gated headline cells improve at prints, but stay short of the bar** (H-OPTW1-1R, inconclusive).
- The gate is now keyed on the entry-print IV, as the registered BTC rule specifies.
- ETH straddle: IS +0.12 %/wk (p 0.17), HO +0.23 (t 1.74).
- ETH strangle: IS +0.07 (p 0.18), HO +0.09 (t 1.80).
- Both miss p < 0.15 in-sample, and at 1.5x costs IS p is 0.24 / 0.30.
- This is a weak lead with 20 traded weeks in the window, not a book candidate.

**5. How rich the SVI model is for ETH (H-OPTW1-D1, descriptive).**
- The ETH SVI 7d ATM vol sits **+1.19 vol pts above traded ETH IV** (sd 2.3; 2024 +1.88, 2025 +0.97, 2026 +1.36).
- BTC on the same weeks: +0.62. So the ETH model bias is about twice BTC's in this window.
- The measured ETH half-spread is 1.05 % of mid, against 0.87 % from the BTC-fitted model. The model was optimistic on cost too.

**6. H-OPTW1-F8 (the forward read).**
- Its backtest basis did not reproduce at prices.
- The registration stands; it cannot be withdrawn under the protocol. The logger remains a cheap live measure of quotes and costs.
- But **I do not recommend starting it as a confirmation test**: there is no print-priced edge to confirm.
- If the desk wants one ETH options forward read, the better candidate is a newly registered test of the O1-gated E7 / E7s headline at prints (item 4). It would have to be registered before any forward day, disclosing everything in this re-test.

## Download (storage plan as instructed)

**Requests and data**
- **Requests.** 5,696 in the successful run (2024-11 .. 2026-12, 25 months).
  - A first run asking for 2021-01 onwards hit the empty window: 5 months, about 155 requests. It was stopped, and its five empty months were removed from the ETH manifest.
  - About 25 single probes located the boundary.
  - Total about **5,880 requests** at ≥ 0.25 s pacing with backoff, under the governor (`--mb 400`, one process).
- **Data.** 5.18 M ETH option trades, plus 0.10 M in the partial December. **Dataset size 46 MB** (26 monthly zstd parquet files and the manifest). Fetch time 28 min.

**Storage safeguards**
- Raw responses were never written to disk: each day goes from memory to an hourly aggregate, then to an atomic monthly file.
- Budgets are checked in code before every month: ETH dataset ≤ 1.0 GB, free disk ≥ 20 GB, data/lake ≤ storage.budget_gb (50; nothing was written to the lake).
- ETH has its own directory and manifest. The BTC manifest is byte-identical: md5 3504ab10… before and after.
- A guard added after the first run: an ETH month with 0 trades is never marked done, so a later fix or source can still fill it.

## Results (print window; weekly net % of USD 250k; NW lag 4)

| id | book | prints IS (t, p) | prints HO | SVI, same weeks, IS / HO | verdict |
|---|---|---|---|---|---|
| H-OPTW1-8R | O2 walk-forward, E7 at prints (90 books) | +0.011 (0.11, 0.46) | +0.071 | +0.025 / +0.051 | inconclusive |
| H-OPTW1-8Rp | frozen pick O2_G_E7_BAND10_MSKIP | +0.004 (0.04, 0.48) | +0.064 | +0.029 / +0.051 | inconclusive |
| | 8Rp at 1.5x costs | −0.022 | +0.048 | | |
| | 8Rp with the forward logger's SVI signal | −0.017 | +0.034 | | |
| H-OPTW1-1R | E7 O1 headline | +0.118 (0.94, 0.17) | +0.227 (t 1.74) | +0.048 / −0.098 | inconclusive |
| | E7s O1 headline | +0.071 (0.92, 0.18) | +0.086 (t 1.80) | −0.000 / −0.478 | inconclusive |
| H-OPTW1-6R | always-on E7, D24 maker-chase | +0.100 (0.35, 0.36) | −0.073 | +0.212 / +0.243 | inconclusive |
| | same, taker hedge | +0.064 | −0.093 | | |
| | same, 1.5x costs | +0.008 | −0.167 | | |

**Notes on the table**
- **8R walk-forward.** The holdout pick is now O2_G_E7_GAM2_MSKIP. PBO on the window's IS weeks is 0.11 (8 blocks). DSR with N = 443 is about 0.
- **Coverage.** E7 is priced at prints on 107 of 107 window entries. For E7s, both 25Δ legs printed on 83 of 107; the other 24 fell back to SVI and are flagged.
- **Tails at prints.**
  - Always-on E7: worst week −10.6 % (2026-08-14), CVaR95 −8.3 %, max DD −21 %.
  - Frozen pick: worst −4.6 %, max DD −5.1 %.

## Assumptions and limits

**Window and power**
- Only 107 weeks are testable, and the gated books trade 20–25 of them. A true edge of about 0.1 %/wk with the observed weekly sd (about 1.3 %) needs about 180 traded weeks to reach p < 0.15. **Inconclusive here means "not shown", not "absent".**
- **Demeaning seed.** Before the window, the signal history keeps the SVI-based values, because there are no ETH prints there. This is disclosed in the block.

**Pricing model**
- The pricing rule is the registered BTC one: mark at the last print in the entry hour, and a half-spread equal to the median |print − mark|, floored at half a tick.
- ETH prints cluster at the tick: most entry-hour half-spreads equal the half-tick floor. That proxy is a taker cost estimate, not a quote.

**Unchanged from OPTW1**
- Everything else is as in OPTW1: perp hedge, maker fill model, funding, settlement at the perp open, sticky-strike deltas.

## What this changes

- **H-OPTW1-8's 3a pass is not confirmed** on the data that can be priced.
  - The recorded verdict stays, as protocol requires.
  - This re-test is the new evidence, and it says the model-priced ETH short-vol edge does not show up at real prices in 2024-12 .. 2026-12.
- **The maker-hedge saving (H-OPTW1-7) is unaffected:** it is a perp-side result, and it held here (always-on E7: maker +0.10 vs taker +0.06 %/wk).
- **ETH SVI-priced research should be haircut** by about 1.2 vol pts, or re-priced at prints, from now on. ETH print data now exists for 2024-11 onwards, and it grows only if fetched before the rolling window drops each month.
- **Paid data.** Re-pricing 2021–23, and having any quotes at all, needs a paid source (a Tardis-style options chain, about USD 350–650 for an academic month).
  - On this evidence I would not buy it for H-OPTW1-8 alone.
  - The window we can price already shows no edge for that book, and the remaining weeks are the years in which the model was richest.
