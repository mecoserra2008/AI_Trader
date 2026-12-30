# DESKXR premise D-DESKXR-P (2026-12-30)

IDEATION-16 (`research/ideation/2026-12-30e_candidates.md`, commit 4a78624), programme 2 DESKXR: REP-MRASIG-BN (is MRA-SIG-2's printed-daily-sigma bias also there on Binance 1h perps 2021-2026?) and AUD-STOPGAP-XR (do more than 1 % of mid-tier WS16 stop fills land beyond 35 bp at the 1h-bar level in every era?). Charter v4 PS-1 / PS-1(d) / RB-1 / IP-1. This step computes reproductions, counts, null simulations and power only. **No REP-MRASIG-BN statistic** (no Binance RV24 or y was read; the premise panel keeps the origin grid and sigma only) and **no AUD-STOPGAP-XR share** was computed.

- Code: `src/ai_trader/research/deskxr/` (`common`, `data`, `premise`, `run`, `later`), frozen in this commit; 16 sha256 pins in `data/research/deskxr/premise.json` (deskxr common / data / run / later, modelrisk sig / common, vovrep data / common, stresscorr data, research.frame, features.vol_models, agent.trend_sleeves, pktaud ermeas / common, er_fund.parquet, stoptape events_slim.parquet).
- Tests: `tests/test_deskxr.py` (8, offline).
- Runs: under the governor (light slot, `--mb 1000`, 1 thread); about 8 minutes in all. Outputs `data/research/deskxr/premise_{a..e}.json`, `premise.json`, `design_bn.parquet` (9 MB). **all_pass: true (21 / 21 checks).**
- Nothing downloaded; no lake, config, crate, engine, desk-loop or process touched.

## a. RB-1: MRA-SIG-2 rebuilt exactly

| | B | n | days | coins | ci95 | SE analytic / boot |
|---|---|---|---|---|---|---|
| IS 2021-07 .. 2026-06 | 0.28886 | 902,321 | 1,826 | 23 | [0.2360, 0.3519] | 0.0264 / 0.0301 |
| HO 2026-07 .. 12-28 | 0.30754 | 99,360 | 180 | 23 | [0.1593, 0.5210] | 0.0690 / 0.0893 |

Equal to the published rows to 1e-12 (modelrisk.sig at its frozen sha a798bee0784f6c1c, lake as of 2026-12-29 00:00 UTC). The DESKXR builder (market_frame's code path on given bars: price sanity, burn-in, enrich_bars, add_robust_vol) equals market_frame's sigma_risk_next exactly on BTC, SOL and HYPE (max relative difference 0, same rows), so the Bybit arm and the Binance panel use the desk's estimator.

## b. Binance 1h panel (bn1h)

- READAUD / STRESSCORR's filler rule reproduced: 180 files, 3,870,647 bars before 2026-12-28, 12,617 removed (VOVREP's totals). The coins with removed bars are exactly D-BN1H-QA's six (AERGO, AIA, BNX, ICP, LIT, PUMPFUN): excluded from the primary panel (arm: kept). The pegged-token rule (vovrep's five) removes none (no bn1h file). Primary: 174 coins (166 with IS origins, 163 with HO origins); 155 of the 180 files start after 2021-01-01 and get market_frame's listing burn-in.
- Caveats carried: bn1h is survivor-selected (180 symbols chosen when CASCLONG built it); refresh files supersede (equal on every common hour); it is USD-M perps, not the lake's Binance spot.

| segment (origin t) | origins | days | coins (>= 2,000 origins) |
|---|---|---|---|
| IS 2021-01-01 .. 2026-06-30 (first origin 2021-02-11 after the 1,000-row warm-up) | 2,737,547 | 1,966 | 166 (157) |
| HO 2026-07-01 .. 12-27 | 682,503 | 180 | 163 (161) |
| arm 2021-22 | 481,808 | 689 | 35 (31) |
| arm IS from 2021-07 (MRA-SIG-2's start) | 2,650,348 | 1,826 | 166 |
| arm universe L on Binance (20 of 23 coins) IS / HO | 853,566 / 85,940 | | 20 |
| arm Bybit lake, same code, IS from 2021-01 / HO | 922,391 / 99,360 | 2,007 / 180 | 23 |

## c. RB-1: stop tables and the trade sample

- STOPTAPE's per-tier part tables (n, mean, p99, shares above 25 / 35 / 45 / 60 bp; mid and illiquid, November and December) rebuilt from `events_slim.parquet` to 1e-9: mid December p99 52.04 bp, share above 35 bp 1.73 %; November 29.05 bp, 0.77 %.
- PKTAUD's STOP_MEAN (LIQALL's per-tier stop-slip input) rebuilt: mid 4.571, illiquid 5.566 bp; STOP_P99_TAPE equals STOPTAPE's December p99.
- er_fund.parquet: 4,941 trades; stop exits by tier and entry era equal the ideation's (mid 222 / 400 / 350, HO 71; liquid 130 / 208 / 249 / 43; illiquid 251 / 260 / 150 / 73; 21 before 2021). Mechanics (pooled booleans, no shares): every non-gap stop exit fills exactly at the stop; every gap exit fills beyond it. Mid stop exits fall in 199 / 310 / 263 / 61 distinct exit hours and 81 / 89 / 69 / 20 exit weeks.

## d. PS-1(d) null simulations

| null | design | result |
|---|---|---|
| N1 printed-sigma null | the real Binance origin grid; RV24 replaced by sigma_1h^2 x the sum of 24 unit-variance Student-t(5) squares with a common factor (rho 0.5); 20 worlds | B mean 0.0001 (sd 0.008) IS, 0.007 (sd 0.023) HO; bootstrap 90 % interval covers 0 in 9 of 10 worlds checked |
| N2 robust_bc at flat variance | 8 synthetic coins x 3 years of iid Student-t(5) 1h returns at sigma 1 %, through the full builder and origins_1h | **B = 0.111 (90 % [0.101, 0.121])**; mean sigma / true sigma 0.984 |
| N3 1h-bar gap rule | trend_sleeves.walk on synthetic paths with known slips (5-150 bp, long and short) | a gap at the open is recovered exactly with the gap flag; an intrabar cross fills at the stop (slip 0): the bar rule is a lower bound |
| N4 no-slip null | exits replaced by the stops | share 0 in every era; the era rule's false-pass rate on a 1 % iid world 2.4 / 3.2 / 2.4 % |

**N2 is a material disclosure for REP-MRASIG-BN.** At constant variance, with no mean reversion and no intraday profile, robust_bc x sqrt(24) already gives B of about 0.11 against realised 24 h variance on t(5) returns. That is Jensen's inequality on a noisy variance estimate (E[1/sigma^2] > 1/E[sigma^2]) plus robust_bc's small level shortfall. So about 0.11 of MRA-SIG-2's 0.29 is estimator noise, not the mean-reverting variance path the ideation named. Heavier real tails would give more. The registered claim (|B| >= 0.10 for the printed sigma) is unchanged; the report will state B net of the N2 level as a reported arm, with no verdict weight.

## e. IP-1 power

- **REP-MRASIG-BN.** Planning SEs are MRA-SIG-2's two-way bootstrap SEs (0.030 IS, 0.089 HO). They are conservative: Binance has seven times the coins, but the day component dominates. Power at the Bybit effect shrunk by a third (0.193): IS 0.997, HO 0.48, joint 0.48. At the ideation's 0.15: IS 0.91, HO 0.30. **Holdout power is below 0.5, so a later read REP-MRASIG-BN-L is registered.** It needs a bn1h refresh through 2027-06-30. That refresh is a download and the user's decision; without it the read records run false.
- **AUD-STOPGAP-XR.** Simulated on the real rows and exit weeks (400 worlds per cell, 400 cluster-bootstrap draws). Per-era power at a true 3 %: 0.47 / 0.72 / 0.64 with gap-throughs clustered by exit hour, 0.59 / 0.86 / 0.81 iid. Joint power is 0.22 clustered and 0.41 iid (the ideation said 0.40). At 2.33 % (the effect above the bar shrunk by a third), joint power is 0.04 / 0.11. **HO power is 0.24, so a later read AUD-STOPGAP-XR-L is registered** on 2027 H1 WS16 mid stop exits (lake bars, no download).
- Joint power below 0.5 means an inconclusive result is the most likely outcome and is weak evidence. A null is weak in any case: the 1h-bar gap is a lower bound on slippage.

## Deviations from the ideation (fixed here, before any outcome)

1. The Binance IS starts at the first origin after the 1,000-row warm-up (2021-02-11), as MRA-SIG-2's rule implies.
2. Eras are assigned by entry time, which reproduces the ideation's counts; the bootstrap clusters on the exit week, because gap-throughs cluster in calendar time.
3. lb90 is the 5th percentile and ub95 the 97.5th percentile of the exit-week cluster bootstrap.
4. The sign reversal fail condition applies in both segments, because the sign is fixed from Bybit.
5. AUD-STOPGAP-XR's overall verdict is its llm_in_sample (three-era) verdict; the clean_holdout row is its own rule, under-powered and backed by the later read.
6. The later read REP-MRASIG-BN-L is data-gated.
