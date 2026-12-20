# RELX: relationships first, strategies second (program, 2026-12-20)

User request (2026-12-20, EN, condensed):
- Test common filters on order-flow breakouts, open-interest breakouts and price breakouts.
- Test LSTM-type models and more state-space models on the data already used.
- Use order flow, order book and exchange OHLCV, which is cheap to store.
- Look for threshold and quantile-regression relationships and mix ideas.
- Find the relationships first, then derive several strategies from the same relationships.
- Study the ACF / PACF of returns, log returns and log-differences between tokens' prices, and how these structures behave together.
- Use low-complexity transformers and PCA, and search the literature on PCA for automating strategies and finding uncorrelated predictive factors.
- "You can form hypotheses yourself. You're allowed to do it. And you should do it."

The rules are the same as for every study: CLAUDE.md, docs/RESEARCH_PROTOCOL.md and research/programs/AGENT_RULES.md.
- Hypotheses are registered before any statistic.
- Splits are llm_in_sample before 2026-07-01 and clean_holdout after.
- Validation uses purged CV / CPCV, DSR, Holm and HAC.
- Costs are real; every result is recorded, including failures.
- Research and paper only. Live limits are unchanged.

## Phases

| phase | content | status |
|---|---|---|
| R0 | Literature: PCA / factor automation in crypto and equities; order-flow imbalance (OFI) predictability (Cont-Kukanov-Stoikov and successors); OI and liquidation dynamics; breakout filters (Donchian / Bollinger / Keltner / volume / volatility) with out-of-sample evidence; LSTM / DeepLOB / small transformers on LOB and bars vs linear baselines; state-space (Kalman dynamic betas, local-level / trend, MS models); threshold / quantile regressions for return predictability; ACF / PACF and cointegration of log-ratio spreads. Output: research/reports/lit_relx_2026-12-20.md with concrete, testable hypothesis candidates. | started 2026-12-20 |
| R1 | Data. Order flow: lake flow_3s / flow_1m (collector, from 2026-11-07, clean_holdout only). Historical 1m signed taker flow (buy / sell volume, trade count, large-print count) aggregated from Bybit public trade archives for DCX PIT T1-T3. The archives are streamed, aggregated and the raw files deleted; only aggregates are kept, target < 3 GB. OI at 5m via public REST where the history exists. OHLCV klines from the existing stores. Order book: WMQ / WMS / WKMMQ ob200 replays and lake books where they exist. | after R0 / when RAM allows |
| R2 | Relationship map: each relationship registered as its own hypothesis before testing. Candidate families: (a) ACF / PACF of returns, abs / squared returns and log-ratio spreads at 1m..1d; (b) OFI -> future returns and volatility (linear, threshold, quantile); (c) OI breakouts and OI-price divergence -> returns / vol / liquidations; (d) price breakouts with common filters; (e) PCA factors of returns and of flow and their predictive content; (f) state-space dynamic betas / spreads; (g) LSTM / small transformer vs linear on the same features (complexity challenger only). | registered after R0 |
| R3 | Strategies derived from relationships that support: several rule shapes per relationship (continuation / fade, entry filter, sizing, pairs / spread, maker vs taker), each registered with the std rule (net > 0 Holm p < 0.05 IS, HO same sign t >= 1, DSR >= 0.95, PBO < 0.5, beats baselines). | gated on R2 |
| R4 | Mixing and the server package: survivors join the TRB mixing framework, then the server package (see memory: server-deployment-plan). | gated on R3 |

## Already known (do not re-test; build on it)

| finding | source |
|---|---|
| Trade signs have long memory (gamma ~0.64); a transient-impact propagator beats permanent impact. | H-WS10-11 |
| Sub-second lead-lag is synchronous. | H-MS6 |
| Spread does not forecast RV out of sample. | H-MS5 |
| Vol-BoS filter fails. | H-VBOS |
| Vol is forecastable (HAR / rough / TVAR / Markov state chains). | VOLTF, RFSV, INTX-1, HFFX-9 |
| Per-trade results are governed by cost / sigma; < 4h rarely pays. | HFFX-12, INTX-S1 |
| Weekend continuation (H-INTX-11) and unfiltered crypto trend 4h / 1d (TRB; HRP holdout) are open leads. | INTX, TRB |
| DC / grids / Hurst / Markov rules / weekend jumps / XS momentum on crypto / VOLX straddles fail after costs. | DCX, HFFX, JUMPX, XSEW, VOLX |
