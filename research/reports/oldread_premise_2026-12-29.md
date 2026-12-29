# OLDREAD premise step D-OLDREAD-P (2026-12-29)

Charter v3 PS-1, committed **before** block OLDREAD is registered. Counts and mechanics only on the test windows. Pilot outcomes (Binance 2021 weekends; Bybit crypto shocks 2026-09-01 .. 11-27) were seen before registering and are excluded from the tests. Nothing in rules.yaml, playbook.py, the packet, config, desk code, crates, desk loops or the lake was edited.

Code: `src/ai_trader/research/oldread/` (common, weekend, xs2, vol3, premise, run, record). Outputs: `data/research/oldread/premise_<part>.json` (git-ignored). Tests: `tests/test_oldread.py` (7, offline). Every job ran through the governor (light slot, 1,200 MB cap, 1 thread).

**Scope.** AUD-WKM (primary), OLD-VOL1-NW (the ideation's OLD-VOL1-F, renamed: ids ending in F trip the ledger detector), REP-XS2-BN, OLD-VOL3-HL. REP-PX10-BN runs in SIGREP (the desk's PIPELINE row). **REP-PX4-BN is dropped here:** its registered statistic ("break rate ≥ 0.5 at the first touch of the prior day's high / low, H-GEO9 / H-VZ definition") has no source number to reproduce. H-GEO9 measured 15-min continuation against placebo levels, and its real continuation share was 0.467, below 0.5. The H-VZ races were run on 4h vector-candle opens. Re-specifying it as H-GEO9's PD_HL continuation cell on Binance 5m bars would be a separate candidate for a later round.

## 1. Reproductions and comparators

| item | result |
|---|---|
| the packet's `central σ/h x% (m y)` line on 3 sessions (12-27 16:09 and 20:09, both TradFi weekend; 12-29 12:09) | the last 1h row's sigma_rb_next and wk_m, 9 / 9 symbols within the printed rounding |
| H-W1 (R-VOL-1) at its run time (2026-11-07 17:16:56) | HO **exact** (median rv_ratio 0.81788, 83.3 % below 1, 18 weekends). IS 0.77329 / 78.1 % / 324 weekends vs the recorded 0.77347 / 77.9 % / 326. **Allowed failure:** H-W1 ran before the first repo commit (a69a940, 11-08), so its exact code and lake state are not on record. Sign and size are the same |
| H-XS1 baselines from XS-v3's stored panel and walk-forward test rows | mom24 4h IC −0.028685 (t −9.12, 1,461 days) IS / −0.024785 (t −2.49, 138) HO; mom7d and rev1 too: **exact** |
| H-S4 at its run time (2026-11-07 21:08:47), \|z\| ≥ 5 | excess_h1 9.678, half-life 3 bars, 3,396 events IS / 10.944, 2 bars, 253 HO: **exact** |
| oldread.vol3.events vs studies.post_jump_vol (BTC, SOL) | 288 / 139 events, x_1 and x_24 equal |
| Binance XS grid back returns vs direct per-symbol differences | 3 / 3 |

## 2. Metric sanity: the ideation's AUD-WKM statistic is biased

The ideation registered the **median** of ln(realised / printed variance) per coin-weekend, with a bar at ±ln 1.15. For a **calibrated** forecast that median is negative, because 49 hours of heavy-tailed returns make the realised variance right-skewed:

| forecast log-noise sd | median ln y | ln mean y | ln ratio of means |
|---|---|---|---|
| 0 (perfect) | −0.065 | +0.004 | +0.004 |
| 0.3 | −0.104 | +0.001 | −0.088 |
| 0.6 | −0.244 | −0.009 | −0.368 |

(49 t5 hours; printed² = true variance × exp(u + s²/2), so the level is unbiased.)

**Decision before registering:** the registered statistic is MRA-SIG-2's B = ln(mean y), which stays near 0 for a calibrated forecast. The median ln y and the ln ratio of means are reported.

Other checks: the half-life estimator recovers a known decay (true first crossing 3 bars → estimate 3, p 0.003); with no excess variance the half-life is noise and R5 is unstable (documented); empty samples give "no pass, no fail".

## 3. Counts (no outcome read)

| id | count |
|---|---|
| AUD-WKM, Bybit universe L | 5,662 coin-weekends IS (325 weekends) / 598 HO (26). Weekend length 49 bars (48 / 50 at DST weekends: 111 / 129) |
| AUD-WKM, Binance | 16,487 IS (from 2022) / 3,953 HO; pilot 2021 1,461 |
| OLD-VOL1-NW, Bybit | 23 symbols on each of the 7 weekends. The 30 crypto perps that entered the lake on 2026-11-05 have under 720 rows after burn-in and drop out, so the Bybit arm is universe L, H-W1's own universe |
| OLD-VOL1-NW, Binance | 165 symbols on 5 weekends (11-13 .. 12-11). The 12-18 weekend ends after the cache (12-19 23:00 UTC) |
| REP-XS2-BN | 11,951 IS / 1,032 HO 4h origins on 1,992 / 172 days; median 44 / 165 tokens; first origin 2021-01-16 |
| OLD-VOL3-HL | 131 events (\|z\| ≥ 4, declustered 24 bars) from 2026-11-28 on 46 of the 53 crypto perps. The ideation expected about 600 |

Data: RULELIVE's Binance cache (ends 2026-12-19; the refreshed 1m klines to 12-28 are not in it). `casclong/bn1h` and its seven held-back refresh files are not used.

## 4. Pilot and power

| id | pilot | IS | HO |
|---|---|---|---|
| AUD-WKM | Binance 2021, 50 weekends, 32 symbols: B 0.232 (SE 0.103); median ln y −0.256; ln ratio of means −0.177 | SE about 0.04, MDE 0.10 | SE about 0.13, MDE 0.32; power about 0.15 at B = 0.23 → later read AUD-WKM-L |
| OLD-VOL1-NW | — | — | 7 weekends: 7 / 7 gives p 0.0078, 6 / 7 gives 0.0625; power about 0.4 → later read OLD-VOL1-NW-L |
| REP-XS2-BN | source SE (0.0031 IS, 0.010 HO) scaled by days and tokens | SE about 0.0023 | SE about 0.0035; power above 0.9 at −0.025 |
| OLD-VOL3-HL | Bybit crypto 09-01 .. 11-27: 437 events, half-life 2 bars (bootstrap 2-2), R5 0.012 (SE 0.009) | — | R5 SE about 0.02 with 131 events; power near 1 if the half-life is 2-3 bars |

The AUD-WKM pilot points to under-statement (B 0.23) while the median ln points the other way. That is exactly the gap the sanity check explains.

## 5. PIT and causality (all pass)

| source | checks |
|---|---|
| Binance cache hour vs raw 1m (REPL-2's filler rule) | 12 / 12 |
| Bybit lake 1h bars vs Lake.read_asof; nothing after the read time | 12 / 12 |
| the printed weekend sigma at the Friday close unchanged when the frame is cut at that close | 12 / 12 |
| the XS mom24 input at row t unchanged when rows ≥ t are removed | 12 / 12 |
| the shock z at the event bar unchanged when the frame is cut at the event | 12 / 12 |

## 6. What the premise changes before registration

- AUD-WKM's statistic becomes B = ln mean y (the median ln y is reported). The Bybit arm is primary, Binance confirms.
- REP-PX4-BN is dropped. OLD-VOL1-F is renamed OLD-VOL1-NW.
- The H-W1 IS near-reproduction is registered as the one allowed premise failure.
- Priors: AUD-WKM 0.10 (analyst 0.30), OLD-VOL1-NW 0.20, REP-XS2-BN 0.183, OLD-VOL3-HL 0.10 (mechanical cap).
- Later reads (IP-1): AUD-WKM-L and OLD-VOL1-NW-L (Bybit, 2027-H1 weekends, passive).
