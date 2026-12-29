# TFRISK premise D-TFRISK-P: the live sigma, correlation and BTC jump state reproduced on TradFi perps; counts, proxy and power (2026-12-29)

- Charter v3 PS-1 step before the TFRISK registration. **Counts and mechanics only.** No statistic of AUD-SIG-TFSESS, AUD-CORR-TF or AUD-D3-TFPX was computed on its target. Pilots used crypto placebos (BTC / ETH / SOL for the sigma ratio; six crypto perps for the correlation difference) or counts that ignore the target split (TradFi jumps in all BTC states).
- Inputs: exact checks recorded in 845e4f7 (registered d1371e6), above all D-TF-SIGFN, D-TF-FALLBACK and D-TF-CORR.
- Code: `src/ai_trader/research/tfrisk/` (data, stats, premise, run, record, later; frozen here). Outputs: `data/research/tfrisk/premise_*.json`.
- All jobs ran under the governor (light slot, 1 thread, `--mb 1000`; the counts job peaked at 928 MB). Nothing live was changed.

## 1. Comparators (PS-1a): all reproduced

| comparator | check | result |
|---|---|---|
| house 1h stop sigma (robust_bc, in force) | the TFSESS panel's sigma at the bar open vs `risk.sigma.sigma_risk` on MSTR 06-15 14:00, TSLA 10-15 14:00, NVDA 12-15 14:00 | 3 / 3 exact (relative difference 0) |
| live same-bet correlation | `stats.corr_pair` (live arithmetic, bars with open < t) vs the TSLA row of corr_cache.json (0.3403 at 12-04 08:43) | 0.3398, diff 0.0005 (the frozen statistic uses closed bars only) |
| BTC D3 state | gates.replay through GATEAUD's panel vs the BTC states journaled with live decisions (TSLA 12-04 08:43 x2, TAO 12-19 09:25, BTC 12-27 13:52) | ratio within 0.03 % on 4 / 4; elevated agrees on 3 / 3 model states. TAO's live 'elevated' came from a fail-closed reason ('flow stale'), not the ratio (1.0023) |

**What the mechanics change.**
- The live gate is also elevated on fail-closed minutes (stale BTC flow, no baseline). These are a data condition, not BTC information. AUD-D3-TFPX therefore uses the model state (ratio >= threshold) on bins where BTC's state is valid, and excludes the rest.
- **AUD-SIGRANGE-TF is not registered.** D-TF-SIGFN found that no in-force path reads the kline high / low for a TradFi stop. The range terms exist only in the shadow spec loghar_cr_range, which failed its gate on 12-11 and needs a 5m store that no TradFi perp has. The audit has no live target. A narrower re-specification would test close-only differences (91 close flags in INFRAUD D-UPD-1), which no decision would use.
- **The TradFi sigma is close-to-close, with no session term**, so AUD-SIG-TFSESS's comparator is exactly as the ideation described, except for the range input.

## 2. Proxy (PS-1b)

TradFi minute validity uses `flow_1m.book_cov >= 0.85`, because flow_1m carries no 3 s candle count. On the 23 pool coins over 12-01..12-07 it agrees with the gate's own rule (n3 >= 17) on **99.88 %** of 137,264 minutes (n3-valid 136,965, book_cov-valid 137,081, both 136,943). The proxy is used as registered.

## 3. Mechanics and counts (PS-1c)

**AUD-SIG-TFSESS.** 1h LAST bars. A bar's session is the session at its midpoint (`common.session_of`: costaud's rule with the full 2026 NYSE closure and early-close tables of `research/tradfi_session_study.py`; costaud's own table only lists Nov-Dec). The house sigma exists only after market_frame's 30-day listing burn-in.

| arm | segment | us_cash bars | closed_weekday | weekend | extended | symbols |
|---|---|---|---|---|---|---|
| stock / ETF | IS (2026-03-09..06-30) | 1,193 | 1,655 | 1,868 | 1,452 | 9 (AAPL, GOOGL, INTC, MSTR, MU, NVDA, QQQ, SOXL, TSLA) |
| stock / ETF | HO (07-01..12-28) | 10,657 | 14,187 | 15,592 | 13,108 | 30 |
| commodity | IS / HO | 1,195 / 3,476 | 1,574 / 4,568 | 1,795 / 5,100 | 1,436 / 4,232 | 4 (XAU, XAG, CL, BZ) |
| forex | HO | 204 | 288 | 294 | 262 | 2 (EURUSD, USDJPY; reported only) |

**AUD-CORR-TF.** Daily origins (00:00 UTC). A pair is counted when rho_live has >= 300 aligned returns and rho_cash has >= 60.

| symbol | Part A (07-01..10-31) | Part B (11-01..12-28) | median cash returns per window |
|---|---|---|---|
| MSTR | 123 | 58 | 147 / 144 |
| MARA, IREN, CRCL, COIN, HOOD | 0 (no lake bars before 11-05) | 40 each (from 11-18) | 102 |

Part A therefore rests on **MSTR alone**. RIOT is not listed on Bybit, and sectors.yaml has no crypto-equity group, so nothing was added to the list. The D-TF-CORR context matters here: TradFi perps are not flat off-hours (median zero-return share 2.0 %; TSLA 0.14 % in its window). That weakens the ideation's mechanism, so the prior below is lowered.

**AUD-D3-TFPX.**
- 36 TradFi perps are in flow_1m. Valid 5m bins: Part A (11-07..11-30) about 2,430-2,900 per symbol; Part B (12-01..12-28) about 6,440-6,760.
- The BTC state is valid on **2,952** Part A bins (the gate cache starts 11-07 and the replay needs about five days of history) and on **6,774** in Part B.
- **BTC is elevated on 40.6 % (A) and 45.9 % (B) of valid bins**, not the 12 % of D3X's 2021-2026 Binance counts (BTC fell from about 77k to 48k over the window). So the fallback binds a TradFi entry about half the time.
- The crypto-linked arm is the spec's list plus IBIT and CORZ (the crypto-equity comment in settings.yaml). It is named here, before any outcome.

## 4. Metric sanity (PS-1d)

All six synthetic extremes behave:
- all-zero returns give a NaN log ratio (never -inf), and the floor arm stays finite;
- an empty sample gives n 0;
- a constant correlation leg gives None;
- no elevated bins give a NaN rate ratio;
- a degenerate Mantel-Haenszel table gives NaN.

A near-zero sigma gives a large finite ratio, because the registered ratio of sums has no floor. The house sigma is never zero after warm-up, and the (0.1 sigma)^2 floor applies to the log-variance arm.

## 5. Power (PS-1e, pilots off target)

| id | pilot | SE at the target's size | power |
|---|---|---|---|
| AUD-SIG-TFSESS | crypto placebo (BTC / ETH / SOL, us_cash hours): bootstrap SD 0.070 (IS, 237 clusters), 0.056 (HO, 375) | 0.066 IS (263 symbol-days), 0.023 HO (2,235) | 0.96 / 1.00 at a true ratio of 1.5 vs h0 1.2 |
| AUD-CORR-TF | six crypto pairs vs BTC: SD of the median D 0.0073 (A), 0.0075 (B) | 0.018 (A, 123 MSTR origins), 0.009 (B, 258) | 1.00 / 1.00 at 0.15 vs h0 0.05. **Optimistic for Part A:** one symbol with 30-day overlapping windows has about 4 independent windows. So the IP-1 later read AUD-CORR-TF-L (Jan-Feb 2027) is registered anyway, as the ideation planned |
| AUD-D3-TFPX | TradFi jumps in all BTC states (non-crypto arm): 1,313 (A, 76,167 bins) and 2,647 (B, 188,410); BTC elevated 41 / 46 % | SE(ln RR) 0.079 (A) and 0.055 (B) at design effect 2 | > 0.99 for the TOST at a true RR of 1 |

## 6. What changes for the registration

- **Registered:** AUD-SIG-TFSESS (primary), AUD-CORR-TF and AUD-D3-TFPX, plus D-TFRISK-0 (descriptive) and the IP-1 later read AUD-CORR-TF-L.
- **Not registered:** AUD-SIGRANGE-TF (premise wrong; see section 1).
- **Priors (charter v3: min(analyst / 3, cap)):**
  - AUD-SIG-TFSESS: 0.70 / 3 = 0.233 (audit cap 0.30), unchanged.
  - AUD-CORR-TF: analyst lowered from 0.55 to 0.40, giving **0.133**, because closed hours are not flat.
  - AUD-D3-TFPX: 0.60 / 3 = 0.200, unchanged.
- **Specification choices fixed here, before any outcome:**
  - the bar's session is the session at its midpoint;
  - the closed arm pools closed_weekday and weekend;
  - D3's matched rate uses (symbol x session class x UTC hour) strata instead of hour of week, which would leave 3-4 hours of bins per cell per part. The registered RR is the Mantel-Haenszel ratio over those strata, because a plain O / E is biased upward in cells with no non-elevated jump. It is bootstrapped over symbol-day clusters, with the Greenland-Robins SE as the analytic companion, which replaces the ideation's Poisson GLM. The plain O / E is reported;
  - AUD-CORR-TF uses a day-block bootstrap (blocks of 30 origins), because Part A has one symbol.

## 7. Disclosures

- **Outside the governor.** Before the exact-check registration (d1371e6), three small DuckDB count queries (linear instrument types; TradFi 1h bar counts by price type) and reads of gates.json / corr_cache.json ran without the governor. Each returned counts only. A diary mistake entry was written at 845e4f7.
- **Seen before registering.** The exact-check results (all of 845e4f7) and the counts above. No TradFi session variance ratio, TradFi correlation difference or TradFi jump rate split by BTC state was computed.
- **Shared scratch file.** The scratchpad file used for the first two commits was later overwritten by another programme's own commit script (same session scratch directory). TFRISK now uses its own `tfrisk_commit.sh` and a separate temporary index. Both TFRISK commits were checked by gitguard before the push.
