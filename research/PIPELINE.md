# Research pipeline

The user's standing instruction is that the research pipeline always has work running. The desk checks this file every cycle. When a slot is free, the desk launches the next queued item at the top. Each item is registered before any statistic (docs/RESEARCH_PROTOCOL.md) and prioritised by the META charter (research/reports/meta_2026-12-26.md):
- persistent targets first;
- name the payer and measure the payment directly;
- monetisation is its own hypothesis;
- external ideas carry a prior of 0.05 or less;
- validate per asset class;
- state the cost break-even in the registration.

Capacity: about 2–3 research agents at once, bounded by RAM (keep at least 1.2 GB free).

Last updated: 2026-12-27 17:00 UTC.

## Running

| Item | Started | What |
|---|---|---|
| OPTW3-FIX | 2026-12-27 | Fix the shared optw3 Ctx3 bug found by O6-FOMC: it kept only the first expiry of each SVIX extension snapshot (BTC after 12-04, ETH after 12-23). Rerun the affected OPTW3 holdout tail, append correction rows, and check other modules. |
| INTAKE3 | 2026-12-27 | External strategies, batch 3: at most about 8 candidates, each with a written payer and cost break-even; no calendar/clock rules; priors ≤ 0.05. |
| V11-UNIVERSE | 2026-12-27 | Market-universe hindsight in the V11 futures sleeve: point-in-time market lists and random subsets, then the combined de-biased v1c/v1cP expectation and updated Fc/FcP odds. |

## Queue (next first)

| # | Item | Why now (charter) | Prior |
|---|---|---|---|
| 1 | LEDGER: forward-trial ledger and a program-level multiple-testing account | No ledger file exists for forward trials (V1C-PRIME), and every program counts DSR trials its own way. One ledger of forward reads (F, Fb, Fc, FcP, BOOKX, ...) and the trial count per family, so every forward read is judged with the right number of tries. | - |
| 2 | P2-REREAD: register the pre-FOMC drift re-read for 2027 | O6-FOMC's P2 (pre-statement 24 h drift) is supported but decaying (BTC z +0.74 -> +0.44 -> −0.02). Register a re-read of the same statistic on the 2027 dates, read at 2027-12-31. Perp data only, no loop. | 0.03 |

## Forward reads running (paper; read dates are fixed at registration)

These are tracked in research/hypotheses.yaml; the forward loops are listed in scripts/ops/desk_start.sh.

- **Books:** BOOKV1-Fb, Fc and FcP (v1c', from 2026-12-28; all to 2027-06-26), BOOKX-F1-P/F2, TRENDSR-F1.
- **Strategies:** H-IN1F (MEF, VIX2, X6), H-COMPA-F1 (Treasury month-end), H-CB-F1 (Coinbase premium), H-CARRYX-11F (180 days).
- **Risk and options inputs:** ACFR-F1..F4, RVX, OPTX, OPTW1-F7, H-GEOM-7 (max-pain).
- **Desk rules:** H-DESK-FG1 (funding guard; weekly review, next 2027-01-02), H-GATEX-10/11 (weekend exemption), decision layer H-AI1/H-AI2 (harness v5).

## Done recently (see research/reports/)

| Date | Item | Outcome |
|---|---|---|
| 2026-12-27 | O6-FOMC | Options price FOMC days roughly fairly: event-day implied variance is 1.49× a normal day (supports), but there is no measurable premium (t 0.83) and no visible payer (takers don't buy vega beforehand). Selling, buying and calendars all lose after real costs (M1 −0.54 %, M1b −0.62 %, M3 −0.97 % per event); DSR 0 at N 1,203. The pre-FOMC perp drift (P2) supports but is decaying to 0 since 2024. It found the optw3 Ctx3 bug (now OPTW3-FIX). Dates come from the pre-published Fed schedule (events.parquet, 2017–2027), with the six fomcbase dates as a sensitivity. |
| 2026-12-27 | METALS | No place in v1c: as a 4th cluster at equal risk the primary contradicts (Sharpe 1.40 -> 1.09 IS, Δ −0.31 [−0.68, +0.06]; ES5 worse), because metals earned about 0 in 2021–26 and loses in v1c's bad weeks (−0.67 %/wk). The stand-alone sleeve holds up (4/4 sub-periods positive but decaying; every leave-one-out positive). The payer is not visible (COT t 0.31, roll yield not it). Pre-declared rule: no change, no forward read. |
| 2026-12-27 | V1C-PRIME | H-BOOKV1-FcP is registered (v1c' = LIQ6-H coins BTC, ETH, SOL, ZEC, XRP, HYPE; kill/success drawdown 18.11 %, from the honest analog's p95). The forward runner was added to the bookv1_fwd loop. The ZEC slot is empty until the lake carries ZEC (user decision). |
| 2026-12-27 | STRANGE-1 | 0/23 discoveries (min BH q 0.65). Every gross effect around funding settlements, Deribit/CME expiries and month-end is 0.5–1.5 bp against a 15 bp round trip. The payer exists but is small (median 2.3 bp per 8 h); the harvest trade nets −13.7 bp. Recommendation: stop clock/calendar rule mining in liquid perps until a measured payment covers the cost. Index rebalances and CME roll are data-blocked. |
| 2026-12-27 | V1C-HONEST | About 20 % of v1c's Sharpe is coin hindsight: the de-biased expectation is about 1.10 (80 % interval 0.55–1.65) against the official 1.38. The futures selection haircut is 0 (walk-forward picks V11 every year). At the Fc read: P(success) 0.40, P(inconclusive) 0.56. The read cannot tell 1.1 from 1.4, and the kill rule has almost no bite. Recommendation D-V1CH-R: a v1c' forward read beside Fc, launched as V1C-PRIME. |
| 2026-12-27 | OPTW3 | No options stream earns a place in v1c: every walk-forward delta Sharpe is ≤ 0, and DSR is about 0 at N 1,140. Skew risk reversals are really a basis/funding trade; expiry pinning shows no effect and short straddles into settlement lose; convex trend via spreads caps the winners; puts don't hedge v1c, whose bad weeks are short squeezes. Covered calls and cash-secured puts are negative in the holdout. O6 was data-blocked and is now queued as O6-FOMC. |
| 2026-12-27 | CASCADE | No entry-only cascade or crowding control improves v1c Sharpe or CVaR (the primary contradicts). In sigma units the left tail is thinner after cascades, so the tail is already priced by vol-scaled stops and size. Delays re-enter the same bad episode (as in FUNDR). Bybit has no liquidation history before 2026-11-08, so history used stand-ins. |
| 2026-12-27 | TRENDX | Breadth does not help crypto trend: a broad point-in-time universe (614 perps) gives 0.26 vs 0.65 IS, and only 5/69 coins pass. The v1c six are at the 98th percentile of random sixes (hindsight), so the honest IS expectation is about 0.3. Futures: only metals passes per class. Slots: first-come (in effect large-cap-first) beats strongest-signal and least-correlated; keep 3 slots. |
| 2026-12-27 | FUNDR | Funding regimes are persistent and forecastable (half-life about 34 h; DM t 9 in-sample, 3.1 in the holdout). Only the delay-form entry gate passes the §3a tier: the desk's short guard on history (+0.057 Sharpe IS, +0.044 HO, 14/19 coins), and the v1c marginal (+0.039 IS, +0.066 HO). The primary was inconclusive. The overlay cuts the winners; crowded-regime v1c scaling contradicts. Recommendation: keep H-DESK-FG1 as a delay, not a skip. |
| 2026-12-27 | SVIX + MKOUT | The B6 SVI-residual lead fails on real executions (IS -8.5 bp/day; OPTW2 had hedged the surface for free and had a look-ahead in its selection). Passive option markouts are negative at every horizon and in every cell after the 0.03 % fee; break-even fee 0.005–0.016 %. Forward paper read H-SVIX-F1 (svix_fwd) is running. |
| 2026-12-27 | VOLMON | No use of vol forecasts for sizing, resizing, spike cuts or the v1c normaliser passes (primary contradicts: Sharpe 0.69 -> 0.46 IS). The cause: forecast vol rises during the winning trend trades, so constant-risk sizing shrinks the winners. Futures HAR forecasts better (QLIKE, DM t 2.5) but does not improve V11 sizing. Risk uses of vol forecasts now stand at 0 of 21. |
| 2026-12-26 | CARRYX r0–r3 | Every carry family fails against cash out of sample; carry removed from the book (Book v1c). |
| 2026-12-26 | META | Persistence of the target predicts survival, not complexity; research charter written. |
| 2026-12-26 | GATEX | The "gates block winners" read was an artefact; tsmom_30d weekend exemption added. |
| 2026-12-26 | Long side | No bug; the bookv1_specA candidate source was added. |
| 2026-12-25 | OPTW2 | No greek-isolated book passes; SVI-residual lead (B6); market making loses to the fee. |
| 2026-12-24 | TCAL, COMPA/B, INTAKE1/2, GEOM, OPTW1, BOOKV1 | See research/reports/*_2026-12-24*. |
