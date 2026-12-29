# REPL premise step (charter v3 PS-1) and reproductions (RB-1), 2026-12-29

Run before registering block REPL. Counts, mechanics, comparators and pilot SEs only. No REPL target statistic was computed. Code: `src/ai_trader/research/repl/premise.py` and `repro.py`. Machine output: `data/research/repl/premise.json` and `repro_*.json` (git-ignored).

## Does each survivor's definition transfer?

| id | source | transfers? | what changed, and why |
|---|---|---|---|
| REP-FIX5-BN | H-FIX-5 | **yes, verbatim** | Binance uses the same settlement grid (spacings 60/120/240/480 min). It also switches at the cap: the cap is ±2 % for non-major perps, and from 2025-05-02 a cap print moves the interval to 1 h. 95 of the 97 gated events have \|r_prev\| = 0.02, so H-FIX-5's gate (\|r_prev\| ≥ 0.002) already is the cap-hit set. The exact gate is kept; cap-hit only is a sensitivity. The comparator D equals `desk.xs.annualise(...) / 36,500` on 5 events. |
| REP-TAILX-BN | H-TAILX-1 | **yes** | Binance 1h bars run through the same TAILX functions. The 45 perps are outside L. The in-sample covers origins 2022-01 .. 2024-11, which is new coin-time. |
| REP-FCAP-BN | H-FCAP-2 | **yes** | Binance's clamp pin is 0.0001 × N/8 at every interval (modal prints 1.25e-5, 2.5e-5, 5e-5, 1e-4), the same as Bybit's per 8 h, so the pin rule transfers. Refits run quarterly from 2022-01, because FCAP-2's six refits started in 2025-07 on one year of Bybit data. |
| REP-RV4-XV | H-RV4 | **re-specified** | The ideation's Bybit source (lake 5m bars) holds BTCUSDT only. The Bybit leg is DCX's 5m klines instead (778 perps, 2024-12-01 .. 2026-12-18). That makes the in-sample 2024-12 .. 2026-06, not 2021. RV4's 3 s rule is rescaled to 5m (1-day window, 60-min horizon and spacing). A stale-print guard is added. All 180 Binance-kline perps are in DCX. A one-day price-scale check found no mapping errors. |
| REP-AS1F | H-AS1 | **yes (forward)** | The function is frozen by hash (`d20f0117…`). January days must be cached within the 14-day flow_3s retention window. |

## Binance rules cited

- Funding = [premium + clamp(interest − premium, ±0.05 %)] / (8/N). Interest is 0.01 % per 8 h, scaled by N/8. Cap/floor is ±2 % for non-major perps and 0.75 × MMR for the named majors. Source: [Binance FAQ 360033525031](https://www.binance.com/en/support/faq/introduction-to-binance-futures-funding-rates-360033525031).
- Effective 2025-05-02 08:00 UTC: if the previous settlement reaches the cap/floor, the interval moves from 8 h or 4 h to 1 h within about 15 minutes, with no announcement. Source: [Binance announcement 2025-05-02](https://www.binance.com/en/support/announcement/3243c81a35bd4f0c86a37315c3dc96cc).
- The FAQ says the interval reverts after 16 consecutive settlements with \|rate\| < 0.025 %. The data show 211 lengthenings.

## Counts

- **FIX5.**
  - There are 99 confirmed shortenings; the N_STAND sensitivity gives 227 / 101 / 96. No administrative batches.
  - Gated events with a full 24 h window: IS 79 (72 days, 53 perps), HO 17 (17 days, 14 perps).
  - T_END is 2026-11-30 16:00 UTC, so the holdout is about five months. Bybit's ran to 12-18.
  - Transitions are mostly 240 → 60 (91 of 97).
  - Binance's events sit on much more liquid perps than Bybit's: 30 of the IS events trade at least USD 50M a day.
- **TAILX.** 45 perps, 781,541 coin-hours before 2024-12, 148 IS origins and 20 HO origins.
- **FCAP.** 160 perps. IS has 234,096 perp-origins over 4,926 origins, 74,695 of them before 2024-12. HO has 64,094 over 447 origins.
- **Pilot SEs** come from the survivors' own outputs, scaled to the new counts. These are the planned MDEs, not results.
  - FIX5: MDE 0.20 ln IS, 0.42 ln HO.
  - TAILX: MDE 0.033 IS, 0.090 HO. HO power is 0.19, so a later read is registered.
  - FCAP: MDE 0.0009 IS, 0.0018 HO. HO power is 0.26 at the lower pre-stated effect, so a later read is registered.

## D-REPL-0 reproductions (all exact)

| survivor | published | reproduced |
|---|---|---|
| H-FIX-5 | median z −0.977 / −0.895, n 210 / 107, cluster-t −11.37 / −6.93 | identical (rebuilt from altwk funding with fix.study) |
| H-TAILX-1 | +0.05708 (t 3.822) / +0.07705 (t 4.512) | identical; tab_P1 rows rebuilt from the lake for BTC, HYPE and AAVE equal the cache |
| H-FCAP-2 | Brier 0.12754 → 0.12621 (t 5.346) / 0.12356 → 0.12264 (t 4.538) | identical; panel rows rebuilt for ARB, WIF and ONDO equal the cache |
| H-AS1 | A +0.43577 bp (t 13.27), B +0.44136 (t 10.08) | identical (frozen as1 on UNTESTED-2's cache, writes redirected) |
| H-RV4 | A 0.8487 (t 15.61, 991 events), B 0.8841 (t 17.35, 4,151) | identical |

**PIT checks.** Every check passed:

| check | result |
|---|---|
| DCX 5m vs lake 5m | 12 / 12 |
| DCX 5m → 1h vs lake 1h | 12 / 12 |
| altwk funding vs lake funding | 12 / 12 |
| Binance funding calc_ts − ts within 60 s | 722,967 / 722,967 prints |
| bn1h vs Binance 1m klines | 12 / 12 |
| 3 s cache vs `Lake.read_asof` | 10 / 10 |

The lake holds no Binance USDT-M perp data, so the Binance checks are timing and consistency checks, not lake comparisons.

**Mistake.** The first RV4 reproduction hit the 900 MB governor cap. It loads a perp leg and a spot leg at 3 s for 52 days. It was re-run at 1,400 MB and gave the same output.
