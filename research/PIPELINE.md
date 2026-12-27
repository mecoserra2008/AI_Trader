# Research pipeline

The user's standing instruction is that the research pipeline always has work running. The desk checks this file every cycle. When a slot is free, the desk launches the next queued item at the top. Each item is registered before any statistic (docs/RESEARCH_PROTOCOL.md) and prioritised by the META charter (research/reports/meta_2026-12-26.md):
- persistent targets first;
- name the payer and measure the payment directly;
- monetisation is its own hypothesis;
- external ideas carry a prior of 0.05 or less;
- validate per asset class;
- state the cost break-even in the registration.

Capacity: about 2–3 research agents at once, bounded by RAM (keep at least 1.2 GB free).

Last updated: 2026-12-27 19:24 UTC.

## Running

| Item | Started | What |
|---|---|---|
| FUNDX-F3-RIDGE | 2026-12-27 | Freeze the F3 ridge baseline (deterministic refit, sha256-verified) before the first F3 outcome. |
| BIASES-REPLAY | 2026-12-27 | Point-in-time replay of the biases ledger 12-13..12-27, then recompute of the 85 shadow sessions (old scores kept as .stale). |
| SQUEEZE-HEDGE | 2026-12-27 | Stage 0: what distinguishes v1c's worst weeks ex ante. Stage 1: hedges that pay in squeeze/rally weeks (calls or call spreads on real prints, long vol when net short, a net-short cap when funding is negative, a small squeeze-candidate sleeve), each judged by the v1c Sharpe and tail trade-off. |

## Queue (next first)

| # | Item | Why now (charter) | Prior |
|---|---|---|---|
| 1 | FSKEW-FIN: the financial-futures skew sort (filler) | Hit the §3a flag in INTAKE3 (+0.26, p 0.12) but cut v1c walk-forward. Filler only. | 0.03 |
| 2 | ETF-FLOW: US spot-BTC ETF premium/discount and flows (measurement) | META2 item 3. Needs the user's approval of a ~2 MB free download (daily NAVs). | 0.05 |
| user | FUT-BREADTH: V11 on the missing futures markets (paid history) | The book-level prior is about 0.08 per META2; the paid data is the user's call. | 0.02–0.08 |
| deferred | VGATE: block spec A entries in BTC's top 30-day realised-vol tercile | The only main sub-row that clears (trend in low vol +0.68 R IS / +0.79 R HO), but 2 of 102 clears is consistent with chance, and VOLMON showed vol rules shrink winners. Wait for the Book v1c forward read (2027-06-26). | 0.05 |

## Forward reads running (paper; read dates are fixed at registration)

The full list is research/ledger/forward_reads.yaml: 172 entries, 109 live, of which 73 are post hoc or picked after results. Expected false successes under the null are about 5.4. Validate with ai_trader.research.ledger.validate(); use n_trials(family) for DSR. Loops are in scripts/ops/desk_start.sh. Main reads:

- **Books:** BOOKV1-Fb, Fc and FcP (v1c', from 2026-12-28; all to 2027-06-26), BOOKX-F1-P/F2, TRENDSR-F1.
- **Strategies:** H-IN1F (MEF, VIX2, X6), H-COMPA-F1 (Treasury month-end), H-CB-F1 (Coinbase premium), H-CARRYX-11F (180 days).
- **Risk and options inputs:** ACFR-F1..F4, RVX, OPTX, OPTW1-F7, H-GEOM-7 (max-pain).
- **Re-reads:** P2REREAD (H-P2RR-1/2, pre-FOMC drift on the 2027 dates, read once on or after 2027-12-31; no loop).
- **Desk rules:** H-DESK-FG1 (funding guard; weekly review, next 2027-01-02), H-GATEX-10/11 (weekend exemption), decision layer H-AI1/H-AI2 (harness v5).

## Done recently (see research/reports/)

| Date | Item | Outcome |
|---|---|---|
| 2026-12-27 | EXEC-V1C | Execution moves v1c by at most ±0.02 Sharpe; the best-to-worst gap is about 0.008 R per trade (1.3 % of gross), because the "17 % cost" was mostly funding. The official v1c already books pegged entries (3.3 bp) and taker exits, and is nearly realisable (no re-costing). Touch fills: 90 % at 5 min, 98 % at 60 min; misses are price running away (+0.3σ) but missed entries are not the winners (−0.42 R vs +0.69 R). Recommendation: pegged entries with a taker chase after about 15 min, never maker-or-skip, taker exits. Program closed. |
| 2026-12-27 | FUNDX-FEED | Month-end snapshots of the scanner (read-only copy, vintage manifests, staleness flags), and the FUNDX-F1..F5 forward scorer reading snapshots only. The dry run reproduces the registered panel exactly (2568/2568 names). The fundx_feed loop was added (daily 01:30, acts on days 1–7). Registration ambiguities were settled by the desk (diary ef4f036). The 12-31 snapshot will be stale unless the user reruns the scanner (prices end 12-11). |
| 2026-12-27 | META2 | The charter's predictors did not hold out of sample as a model (frozen META model AUC 0.54 on 250 new ids; survival halved to 5.6 %), though none reversed. Priors are still about 2.6× too high after ÷3. New rule: prior = min(prior/3, cell rate), ≤ 0.05 for overlays and vol trades. Effectively exhausted: external strategies, clock/calendar rules, carry vs cash, option monetisation at our costs, VIP0 MM, gamma/flow option signals, vol-forecast risk uses. What survives: Book v1c (≈ 1.0 de-biased) and the trend premium. 10 process rules (cash benchmarks, a `tier3a` field, ledger.n_trials, reproduce before reusing code, feed liveness checks...). |
| 2026-12-27 | CASC-LONG | Lead closed. On clean coins (Binance off-L20) the 24 h long after cascades is +0.09σ IS (p 0.057) / +0.14σ HO (p 0.25): inconclusive, nothing survives BH, DSR 0.003. The rebound is not proportional to the forced selling (no payer); squeeze continuation doesn't carry over off L20. It is not a v1c hedge (it loses in v1c's bad weeks). It found that the PAYSCAN/CASCADE "cascade bar" uses OI lagged 4–8 h: future cascade work must use the contemporaneous definition or recorded liquidations. |
| 2026-12-27 | FEEDFIX | Both broken loops are fixed (the root cause: two copies of a loop ran at once on 12-11/12). New core/atomic.py adds atomic writes and run locks. fpt_fwd: one stray byte in a parquet; restored, H-FPT-21 gap filled point in time (now 20/90). biases: torn JSONL repaired (146 rows). The forward_tests runner was added to desk_start (daily 03:40, OF6/OF7 excluded until chunked). SPREADMM-8 and XT-1/2/3/4/8 scored (all inconclusive; XT is a data failure, not evidence). XT-5/6/7, XG-17..19 and WMN-15 are data-blocked (XT-7 recorded as data-blocked by desk decision). |
| 2026-12-27 | XFUND | Neither relative-value payment clears its cost plus cash. Binance–Bybit funding-spread pair: gross 6.6 %/yr, cost 14 %/yr (the sign flips about every 11 days; half-life 1.6 days vs a 27-day break-even); −10.7 %/yr after cash IS, −20 HO; 0/20 coins positive. CME cash-and-carry BTC: +0.9 %/yr after cash IS (lower bound +0.04), −2.4 HO; beats cash only in crowded-funding years. Missing free data: Bybit pre-lake history (about 100 MB), USD/USDT (< 50 MB). |
| 2026-12-27 | PAYMENT-SCAN | No payment clears its cost by a margin (0/17 main rows). Funding is real but fades with a 3.6-day half-life, against 25.6 days to pay back its cost; quarterly basis beats cash only in leverage manias; the weekly variance premium is real (gross Sharpe 1.09) but costs slightly more than it pays (0.46 % vs 0.40 %); Coinbase premium, cascade fade and VIP0 market making are negative. Trend (spec A) clears everything but year stability. 2 of 102 regime sub-rows clear (consistent with chance). Free small data that would unlock rows: US BTC ETF NAVs (2 MB), USDT/USD + Coinbase 1h (< 50 MB). |
| 2026-12-27 | LEDGER | research/ledger/ built: 168 forward reads (109 live, 40 post hoc by registration, 33 picked after results), program-wide N 13,166 with per-family Ns (TREND 2,028, OPTIONS 1,244...), 15 N inconsistencies (largest: TRENDSR double-counted 189 trials, which is conservative). About 5.4 false "successes" are expected across the live reads; a Fc success has a likelihood ratio of 3.3 (P(edge given success) 0.23). Found broken feeds: now FEEDFIX. |
| 2026-12-27 | V11-UNIVERSE | Market-list hindsight in V11 is small: the list was fixed before any return (survivorship is the only residue). Point-in-time universes give −0.05 to +0.01 Sharpe; the official list sits at the 74th percentile of random lists. Combined with V1CH, the de-biased v1c/v1c' expectation is about 1.0 (80 % 0.44–1.55), against 1.38 official. Fc/FcP/Fb odds: P(success) 0.37, P(inconclusive) 0.58. Desk decision: no PIT-LIQ50 shadow (its trigger fires only because yfinance volume understates metals/FX). Paid history for the missing markets (bonds, STIRs, VX...) is the user's call. |
| 2026-12-27 | P2-REREAD | H-P2RR-1/2 registered (c67950b): pooled z on the 8 FOMC dates of 2027, read on or after 2027-12-31. MDE about +0.87 z (3× the IS mean), so the expected result under decay is "inconclusive". The dry run reproduces H-O6F-P2 exactly. |
| 2026-12-27 | INTAKE3 | 0/18 pass BH (min p 0.12). Dealer gamma from Deribit flow does not predict vol (wrong sign); the GEX and NBP straddle trades lose after costs; the commodity skew premium fails and its payer runs the other way (t −5.8); vol-control fund flows contradict in the holdout. FSKEW on financial futures hit the §3a flag (+0.26, p 0.12) but cuts v1c walk-forward. Basis-momentum, token unlocks and the kimchi premium are data-blocked (paid or KRW data). |
| 2026-12-27 | OPTW3-FIX | The Ctx3 bug dropped 127 of 148 BTC expiry fits after 12-04, but only one entry Friday (12-11) was lost. 21 correction rows were appended; no verdict changes and no §3a tier opens (O10 slightly less negative, O4 4d HO t 2.10 -> 2.05). No other module had the pattern. Commit 64147f1. |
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
