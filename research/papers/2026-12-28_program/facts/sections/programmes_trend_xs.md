# Programmes: trend, cross-section, desk rules (parts A-D assembled 2026-12-28)


Conventions: IS = llm_in_sample (< 2026-07-01), HO = clean_holdout (>= 2026-07-01). `[Lnnnn]` = line in research/hypotheses_results.jsonl. Report refs are to research/reports/. "§3a" = docs/RESEARCH_PROTOCOL.md 3a book-candidate tier (one-sided p < 0.15 net, pooled or per asset, same sign in HO); every report below except XVB predates the 3a decision (2026-12-22, commit 8256340), so 3a flags come from the later BOOKX screen `[bookx_2026-12-22.md T2]` where one exists. Trial-ledger cross-checks use research/ledger/trials.yaml, family TREND.

## 1. WS16 — the 4h crypto trend signal and trade (spec A = zoo_ew)

**Programme / families / ids / registration / report:** WS16 TREND (+ WS15 generative core), specification programme 2026-11-27. Registry family `ws16_trend`; 17 ids: H-WS16-1..14 (historical) and H-WS16-15..17 (forward-only). No D-WS16 ids. H-WS16-1..14 entered research/hypotheses.yaml in `[commit bf1ea90]` (2026-11-27 00:05 UTC, a shared registry commit titled "WS04 VOL"); design frozen in the diary "WS16 design frozen before results", 2026-11-26 ~23:55 UTC `[hypotheses_pending/WS16.yaml header]`. The pending file itself was committed in `[commit b4e3343]` (2026-11-27). Forward ids H-WS16-15..17 registered 2026-11-27 ~07:50 UTC before any forward data `[hypotheses_pending/WS16b.yaml; commit 9d91445]`. Report `research/reports/ws16_2026-11-27.md` (FINAL 08:05 UTC; a partial version is commit 6537e8e).

**Economic motivation (as registered):** Time-series momentum (Moskowitz-Ooi-Pedersen sign vs Baltas-Kosowski scaled magnitude, H-WS16-1); 1/N is hard to beat (DeMiguel-Garlappi-Uppal; the zoo has "~2 effective bets", H-WS16-2); trend P&L is "a few large winners (hit 25-35%); trailing and time exits cut the right tail that pays for the losers" (H-WS16-4); GEO structural stops and US-open vol peak (H-WS16-5/6); adverse selection of passive orders (H-WS16-7); "Trend should pay in persistent directional cells" (H-WS16-8); a valid null for a multi-day trend edge must destroy multi-day persistence but keep intraday vol clustering (H-WS16-12, correcting H-STRESS8's 30-day blocks) `[WS16.yaml rationales]`. Report framing: "The signal's linear forecasting power is weak; the payoff comes from the trade layer's convexity" `[ws16 §In plain words]`.

**Primary hypothesis/hypotheses:** None marked in the registration. The report marks spec A (`zoo_ew`) as the "primary" spec and tsmom_30d as the "benchmark" `[ws16 §Recommended specs]`. Headline ids:
- H-WS16-11 (prior 0.15): "Some WS16 trade-layer variant beats zoo_ew after multiplicity control". Test: Hansen SPA (consistent, studentised) on the paired day bootstrap of mean R/trade differences; Romano-Wolf p per variant; deflated Sharpe of the selected spec with N = all trials (WS16 + STRESS 23 + trend_zoo 44); CSCV PBO (16 blocks). Success: supports iff SPA p < 0.05; contradicts iff SPA p >= 0.20.
- H-WS16-12 (prior 0.45): zoo_ew's real mean net R/trade on 6 sources exceeds the 95th percentile of (a) a stationary-block-bootstrap null with mean block min(Politis-White, 24 bars) and (b) a zero-drift GARCH(1,1)-t null; 100 reps each; MC p = (1 + #null >= real)/101. Supports iff p <= 0.05 under both.
- H-WS16-13 (prior 0.5): specs chosen on IS by a frozen rule keep HO mean net R/trade > 0 on closed trades.
- Forward H-WS16-15 (prior 0.45): spec A mean net R per closed trade > 0 on the unconstrained paper stream after 2026-11-27 08:00 UTC; checkpoints at 100 / 300 / 1000 closed trades; kill if mean < -0.30 R at 100 or one-sided 95% UB < 0 at >= 300.
Inference amendments disclosed before any trade result (red team RT-STRESS-1/2): closed trades only; bootstrap block = max(5, p90 holding days) (zoo_ew 32 d; paired tests use a common 54 d block; registration said 5 d); H-TR1 counted as a prior trial, N = 111; DSR reported on the monthly series because the daily entry-day series is strongly autocorrelated `[ws16 §Method; §What went wrong]`. IC regressions: pooled OLS, Driscoll-Kraay SE (NW lag 7).

**Data and sample:** Bybit linear USDT perps, universe L (23: BTC ETH SOL XRP DOGE ADA LINK LTC BCH AVAX DOT BNB TRX NEAR ATOM ETC FIL UNI AAVE XLM SUI ENA HYPE); native 4h bars for signals, 1h bars for the stop path and v0 cells, 5m bars 2022-01 .. 2026-11-25 for the peg-fill model only; as of 2026-11-26T23:00Z. Segments split by entry date at 2026-07-01: IS 2020 .. 2026-06 (75 monthly observations; IC reported by year 2020..2026), HO 2026-07-01 .. 2026-11-26 ("holdout 4.9 months"). Costs: pegged entry 2.0 + 1.3 bp, taker 5.5 + 2.0 bp. 1 R = 1.30 USD `[ws16 header, §Method]`.

**Key numbers:**
- zoo_ew, closed trades: +0.317 R/trade, 95% CI [-0.004, +0.701], 2,170 trades, one-sided P(mean <= 0) = 0.026; IS +0.331 (2,039), HO +0.099 (131), HO CI [-0.70, +0.87]; verdict FRAGILE (G6) `[ws16 §In plain words; §Scorecard]`.
- tsmom_30d: +0.283 R [+0.042, +0.582], IS +0.298 (2,558), HO +0.061 (176); "SURVIVES" `[ws16 §Scorecard]`.
- H-WS16-11 IS: SPA T 1.641, p 0.6015, K 38; PBO 0.4235 (12,870 splits); daily DSR of zoo_ew 0.9878 with N 110 (sr_ann 0.939, skew 17.2, kurt 390.8, T 2268) `[L823]`; report: "monthly DSR 0.93 (N 111)", PSR 0.99; "The daily DSR is invalid here" `[ws16 §Dossier 2; §What went wrong]`. Romano-Wolf min p over trade modifications 0.821 IS; HO SPA p 0.029, RW min p 0.018 `[ws16 §Scorecard, paired-difference tables]`.
- H-WS16-12 pooled: real +0.5268 R vs SBB null mean -0.032, q95 +0.127, MC p 0.0099; capped GARCH (persistence 0.99, labelled amendment) null q95 +0.205, p 0.0198; uncapped GARCH null q95 +0.769, p 0.089 (rejected by its own stylised-fact check: alpha+beta = 1.000, 1h kurtosis ~1,269 vs 24.8 real); discriminator AUC on trend features 0.507 `[L833; ws16 §Synthetic null]`.
- H-WS16-13 HO: spec1 = zoo_ew (no modifications passed RW p < 0.10), spec2 = tsmom_30d; HO closed zoo_ew +0.0986 (n 131, CI [-0.696, +0.866]), tsmom_30d +0.0605 (n 176, CI [-0.671, +1.108]); "uninformative (MDE ~1.1 R/trade)" `[L835]`.
- Signal IC with next-7d standardised return (IS, DK lag 7): zoo_ew +0.028 (t 1.0); tsmom_30d +0.056 (t 2.0); HO all |t| < 1 `[ws16 §Dossier 1]`.
- Payoff shape (zoo_ew IS): hit 26%, median -1.0 R, 55% of trades end at the stop, p95 +4.93 R, p99 +13.3 R, skew +9.8, 5 best trades 44% of total; by entry year 2021 +0.13, 2022 +0.00, 2023 +0.97, 2024 +0.59, 2025 -0.04, 2026 +0.04 R/trade `[ws16 §In plain words; §Dossier 2]`.
- Secondary ids (IS / HO): H-WS16-1 inconclusive / inconclusive (tanh t 0.42/0.16/1.26 at 7/14/30 d) `[L812, L813]`; H-WS16-2 supports / supports (best zoo_iv +0.033 [-0.001, +0.077], p_RW 0.20) `[L814, L824]`; H-WS16-3 supports / supports (kalman_llt - slope_30d -0.213 [-0.601, +0.102]) `[L815, L825]`; H-WS16-4 supports / contradicts (HO chandelier +0.302 [+0.166, +0.578], p_RW 0.024) `[L816, L826]`; H-WS16-5 contradicts / contradicts (-0.002 [-0.027, +0.020]) `[L817, L827]`; H-WS16-6 inconclusive / contradicts (+0.0006; HO -0.070) `[L818, L828]`; H-WS16-7 contradicts / contradicts (fill rate 0.918; unfilled - filled -0.175 [-0.584, +0.235]) `[L819, L829]`; H-WS16-8 contradicts / contradicts (-0.016 [-0.096, +0.072]) `[L820, L830]`; H-WS16-9 inconclusive / inconclusive (+0.012 [-0.036, +0.061]; confirmatory on seen data) `[L821, L831]`; H-WS16-10 inconclusive / supports (slope 4.02, t 1.13; HO slope 10.02, t 1.63) `[L822, L832]`; H-WS16-14 contradicts (max impact 3.79 bp at 200 USD, XLMUSDT) `[L834]`; H-WS16-15..17 forward, registered only (no rows).

**Verdict per segment:** H-WS16-11 IS contradicts (no HO row); H-WS16-12 pooled supports; H-WS16-13 HO supports (uninformative). zoo_ew itself: IS "SURVIVES", full-sample FRAGILE (G6) `[ws16 §Scorecard]`. DSR 0.93 monthly (N 111, report) / 0.9878 daily (N 110, row). §3a (BOOKX, later): `WS16|spec_a|pooled` IS Sharpe 0.62, t 1.28, p 0.100, HO Sharpe 1.44 -> candidate; `WS16|spec_b|pooled` p 0.079, HO 0.90 -> candidate; per coin BTC (t 2.14, p 0.016), ETH (1.82), AVAX (1.45), ENA (1.28), SOL (1.16) candidates; ADA, TRX fail HO sign `[bookx_2026-12-22.md T2]`.

**Conclusion (report):** "The 4h trend edge is real enough to keep testing and too weak to trust"; "Nothing beats the plain equal-weight zoo" (SPA p 0.60, PBO 0.42); "spec 1 is zoo_ew unchanged" `[ws16 §In plain words]`.

**Strategy backtests:**
- Spec A zoo_ew: s = mean of 21 trend_zoo variants; enter flat at the 4h close when |s| >= 0.30, side = sign(s), pegged limit at the touch 15 min (unfilled -> flat); exchange stop 4.0 x sigma_risk_next (per 4h bar), no trailing; exit taker at first close with s x side <= 0; no target/time stop; no re-entry after a stop until flat/flip; fixed 1 R = 1.30 USD. Universe L (23). Costs peg 2.0 + 1.3 bp, taker 5.5 + 2.0 bp (funding not separately stated in WS16; TR later measures it, see §3). Closed trades +0.317 R (2,170), IS +0.331 (2,039), HO +0.099 (131); +5 bp per side +0.298; hit 26%; median hold 6.7 d, p90 32 d. Engine (live_small, full history): 4.8 trades/month, +0.43 R/trade, max DD -22 R (-29 USD), one-year DD median -15 USD / 5th pct -31 USD, P(one-year P&L < 0) 20%, losing runs of 12 trades, worst day -2.6 USD. Monthly R: 75 months, 47% positive, t 1.72 `[ws16 §Recommended specs; §In plain words item 5; §Dossier 2]`. Daily Sharpe: sr_ann 0.939 (IS daily, N 110 DSR record) `[L823]`.
- Spec B tsmom_30d: same trade layer, s = tanh(z), z = ln(c_t/c_{t-180})/(sigma sqrt 180). +0.283 R [+0.042, +0.582]; IS +0.298, HO +0.061 (176); engine 6.6 trades/month, +0.51 R/trade, max DD -26 R, 1y DD -16 / -32 USD, losing run 21 `[ws16 §Recommended specs]`.
- No walk-forward design: selection on IS only by a frozen rule; HO read once. Book delta Sharpe: BOOKX leave-one-family-out "spec A per coin +0.14" `[bookx_2026-12-22.md "What made it into the book"]`.

**Issues:** (1) H-WS16-11 row records N = 110 and a daily DSR 0.9878 `[L823]`; the report quotes a monthly DSR 0.93 at N = 111 and calls the daily DSR invalid — the reported figure is not in the row; the ledger TREND component uses k = 111. (2) Registered bootstrap block was 5 days (pending header); results use p90-holding blocks (32 d / 54 d paired) per a disclosed pre-result amendment. (3) The GARCH arm of H-WS16-12 was changed after its stylised-fact check (labelled amendment; capped GARCH still too fat-tailed, kurtosis 132 vs 25). (4) The HO is "not clean for the family" (read by trend_zoo/STRESS earlier) `[ws16 §Caveats]`. (5) Segment-verdict labels sometimes exceed the registered rule's scope (H-WS16-10 HO "supports" with IS inconclusive; H-WS16-4 HO "contradicts" from a HO-only effect). (6) The ledger commit for WS16 (bf1ea90) carries a "WS04 VOL" commit message (shared registry commit).

## 2. TF re-test — the Sep-Oct 2026 trend-following folder

**Programme / families / ids / registration / report:** TF re-test (agent TF, 2026-12-04). Families `tf_geo` (H-TF-1..4), `tf_champ` (H-TF-5..8), `tf_book` (H-TF-9, 10), `tf_audit` (H-TF-11, 13, 14), `tf_pbo` (H-TF-12), `tf_opt` (H-TF-15); 15 ids (H-TF-<n>; not H-TF1..5, which are tradfi_session). No D-TF ids. Registered before any rerun of the folder's code: `[commit a5d9c51]` 2026-12-04 08:55 UTC ("TF stage 1: inventory and audit ... H-TF-1..15 registered before any rerun"); diary "TF retest design frozen" 08:52 UTC. Report `research/reports/tf_retest_2026-12-04.md`. 29 result rows `[L1048-L1076]`.

**Economic motivation (as registered):** Re-check a previous trend project (paper "Geometric Trend Following in Crypto Perpetual Futures", Sep 2026) whose headline STRUCT 1h Sharpe 1.55 is "the best of 30 model x timeframe cells and its sample was 1 year ... not the 4.4 years the paper states" (H-TF-1); the champion was "selected by min(IS, OOS) with the OOS inside the objective over 13 rounds of agent search, so the folder's whole sample is in-sample" (H-TF-5); audit fixes for costs, same-bar fills, selection (PBO), and the options-sleeve premise (VRP) `[TF.yaml rationales; tf_retest §2]`.

**Primary hypothesis/hypotheses:** None marked. Headline ids (the paper's headline claim and the champion):
- H-TF-1 (prior 0.2, family tf_geo): STRUCT K-ensemble 1h, EW BTC/ETH/SOL, net of 7.5 bp per unit traded notional and funding, positive mean daily P&L. Test: clean rebuild, daily P&L in sigma units, bootstrap one-sided p; DSR on IS with N = 30, V[SR] from 18 clean cells. Success: supports iff HO one-sided p < 0.05 (Holm in tf_geo) and IS mean > 0; contradicts iff HO upper 95% bound < 0.
- H-TF-5 (prior 0.15, tf_champ): champion_robust 9-cell book under clean costs and fixed 0.5% risk per trade has positive mean daily log return. DSR on IS with N = 100 (lower bound; N = 1000 sensitivity). Same success rule (Holm in tf_champ).
Other inference: NW lag 10 for spanning (H-TF-3); paired stationary bootstrap for comparisons; NW lag 30 for VRP (H-TF-15); CSCV PBO 16 blocks for H-TF-12.

**Data and sample:** Reproduction on the folder's CSVs; clean rebuild from the lake (Bybit linear last-price 1h, as of 2026-12-04 00:00 UTC; BTC from 2020-04-08, ETH 2021-03-29, SOL 2021-10-29; 4h/1d from complete 1h groups); funding, Fear & Greed, Deribit DVOL from the lake; XS universe 88 lake perps, point-in-time by trailing 30-day turnover. IS 2020-04-24 .. 2026-06-30 (2,259 days); HO 2026-07-01 .. 2026-12-03 (156 days); post-selection window 2026-09-28 .. 12-03 (67 days) reported, no verdict `[L1048; tf_retest §4.2]`. Clean costs: taker 5.5 + 2 bp, stop exits +10 bp, maker targets 2 bp filled only 1 bp through, funding at every settlement.

**Key numbers:**
- H-TF-1: IS mean 0.0392 (n 2,259), one-sided p 0.155, NW t 0.96, Sharpe 0.41, maxDD -75.0, DSR 0.3475 (N 30, sr0_ann 0.566) `[L1048]`; HO mean 0.0757 (n 156), p 0.307, NW t 0.45, Sharpe 0.73, Holm 1.0 `[L1049]`; post-sel Sharpe 2.07. Reproduced folder value 1.72 vs claimed 1.55 `[tf_retest §1 table row 1, §4.1]`.
- H-TF-5: IS mean -8.1e-06, p_gt0 0.664, NW t -0.44, Sharpe -0.19, DSR 0.0134 (N 100), 0.0033 (N 1000) `[L1056]`; HO Sharpe 0.64, p 0.339, NW t 0.34 `[L1057]`; post-sel -1.53. Claimed IS 0.82 / OOS 0.85; reproduced 0.8215 / 0.866 `[tf_retest §4.1]`.
- Secondary (IS / HO): H-TF-2 inconclusive / inconclusive (Sharpe 0.60, p 0.079 / -0.53) `[L1050, L1051]`; H-TF-3 inconclusive / contradicts (alpha t -0.64 / -3.41, hi95 -0.031) `[L1052, L1053]`; H-TF-4 inconclusive / contradicts (paired vs spec A Sharpe -0.55 / -2.78, hi95 -0.019) `[L1054, L1055]`; H-TF-6 inconclusive / inconclusive (-0.035 R, 665 trades / -0.217 R, 43) `[L1058, L1059]`; H-TF-7 inconclusive / inconclusive (HO raw p 0.047, Holm per report 0.19) `[L1060, L1061]`; H-TF-8 contradicts / inconclusive (champion - spec A, IS Sharpe -1.00, NW t -2.42; HO -1.85) `[L1062, L1063]`; H-TF-9 inconclusive / inconclusive (XS-MOM 0.29 / -1.76) `[L1064, L1065]`; H-TF-10 inconclusive / inconclusive (-0.06 / -0.61) `[L1066, L1067]`; H-TF-11 supports / supports (folder cost model flatters, NW t 10.07 / 5.09) `[L1068, L1069]`; H-TF-12 contradicts (PBO 0.526, 29 variants, champion IS rank 13, HO rank 15) `[L1074]`; H-TF-13 supports / inconclusive (same-close fills +1.16 Sharpe, p 0.0022 / -0.41) `[L1070, L1071]`; H-TF-14 supports / inconclusive (F1 vol targeting +0.76, p 0.048 / +0.33) `[L1072, L1073]`; H-TF-15 supports / inconclusive (VRP +0.0789 var units, NW t 2.50; HO +0.005, t 0.19) `[L1075, L1076]`.

**Verdict per segment:** H-TF-1 IS inconclusive / HO inconclusive, DSR 0.35 (N 30). H-TF-5 IS inconclusive / HO inconclusive, DSR 0.013 (N 100), 0.003 (N 1000). Tally from rows: supports 5 segment-rows (H-TF-11 x2, 13 IS, 14 IS, 15 IS), contradicts 4 (H-TF-3 HO, H-TF-4 HO, H-TF-8 IS, H-TF-12). §3a: not flagged in the report; no TF stream appears in the BOOKX 3a list.

**Conclusion (report):** "The folder's trend strategies do not hold up. Its numbers are real for its own code and data ... But they come from one or two good years and from a search that tuned against its own 'out-of-sample'." "Spec A (zoo_ew) beats every folder strategy on BTC/ETH/SOL with the same costs." `[tf_retest §Plain words first]`.

**Strategy backtests:** (daily Sharpe, net of clean costs and funding; IS / HO / post-sel) `[tf_retest §1 table; §4.2-4.3]`:
- Faithful STRUCT 1h EW BTC/ETH/SOL (position u = s/sigma, band 0.25): 0.41 / 0.73 / 2.07; maxDD -75.0 (sigma units) IS `[L1048]`; clean rule 1.42 over the folder's one-year window, 0.28 over 2022-26.
- Geometric book (3 rules x 1h/4h/1d): 0.60 / -0.53 / 1.30.
- Champion (regime switch, BOS, range fade, funding-z and F&G gates; 0.5% risk per trade; entry next open; intrabar stop-first; 9 cells): -0.19 / 0.64 / -1.53; by year 2020 -0.05, 2021 0.16, 2022 -2.95, 2023 1.43, 2024 -0.57, 2025 0.29, 2026 0.68; 1,390 closed trades, 87% stop out; mean net R trend +0.018, BOS -0.018, fade -0.086; maxDD IS -0.061 (log-return units) `[L1056]`.
- XS-MOM (4h, lookback 60, top/bottom 30%, rebalance 6 bars): 0.29 / -1.76 / -1.96.
- Deployable book (XS + TREND, ex-ante risk parity at 15% vol): -0.06 / -0.61 / -2.39.
- Desk spec A on BTC/ETH/SOL, same costs: 0.99 / 2.02 / 1.13; 299 IS closed trades +0.79 R (p 0.006), 18 HO trades +1.64 R (p 0.05). Spec B: 1.17 / 1.23 / -1.07; 364 IS trades +0.80 R; 21 HO +0.87 R.
- Walk-forward: none (folder's 60/40 split audited as selection on OOS). Book delta: not reported (correlation with spec A: geometric book 0.75, champion 0.31).

**Issues:** (1) Ledger splits TF into k 30 (tf_geo) + k 100 (other tf_*) under one commit a5d9c51; TRENDX's chain counts only 100 `[trials.yaml I7]`. (2) H-TF-8 IS row is "contradicts" although the registered contradicts rule is defined on the HO bound only (segment-verdict convention). (3) H-TF-10 IS row has `ann_mean: null, maxdd: 0.0` `[L1066]` (degenerate fields). (4) H-TF-7 Holm 0.19 is from the report; the HO row's Holm value is truncated in the dump (not verified). (5) Report text for the clean champion over the folder's window "Sharpe 0.13, not 1.13" refers to a different window than the H-TF-11 figures (0.06 folder costs vs -0.19 clean) — both are correct for their windows.

## 3. TR re-test — trend following in the light of the regimes

**Programme / families / ids / registration / report:** TR (agent TR, 2026-12-04), stage 1 design + registration, stage 2 results. Families `tr_reg` (H-TR-1..6), `tr_fac` (H-TR-7..17), `tr_bias` (H-TR-18..25), plus forward-only `tr_fwd` (H-TR-26, 27). 27 ids (H-TR-<n>; not the older H-TR1..6). No D-TR ids. Registration `[commit b05d80b]` 2026-12-04 20:29 UTC ("design and registration only ... before any outcome"); forward ids `[commit 6820c4d]` 2026-12-04, test_from 2026-12-05. Reports `research/reports/tr_design_2026-12-04.md` (stage 1) and `research/reports/tr_retest_2026-12-04.md` (stage 2). 50 rows `[L1077-L1126]`.

**Economic motivation (as registered):** User question: "is there a regime where trend following does best? Split trend returns into trend factors, and find other biases worth testing hard" `[tr_design §intro]`. Central design issue: "v0's direction is ... a vol-scaled TSMOM average ... So 'spec A makes money in R2/R8' is partly true by definition"; controls = causal timing, axes not built from the signal (vol axis, episode age, ghmm3, DVOL), |s| tercile x side fixed effects (K), a direction-free fitted model `[tr_design §2]`. Mechanisms registered: forced flows raise vol in large moves (H-TR-1); MOP decomposition into autocovariance / drift / cross-serial (H-TR-10..12); Fung-Hsieh lookback-straddle payoff (H-TR-13/14); vol scaling as source of TSMOM Sharpe (Kim-Tse-Wald 2016; Harvey et al. 2018; H-TR-15); trend pays the crowd's carry (H-TR-16); Daniel-Moskowitz momentum crashes (H-TR-23) `[TR.yaml rationales]`.

**Primary hypothesis/hypotheses:** None marked. Headline ids (the practical gate test and the only HO support):
- H-TR-6 (prior 0.15, tr_reg): of four pre-declared gates (G1 v0 vol state, G2 v0 cell, G3 ghmm3 state, G4 episode age), the one chosen on IS raises spec A's HO total net R per day (gated - ungated, paired by day) above 0. Shrinkage w = n/(n+50); DSR with N = 4 reported. Paired stationary bootstrap of days. Success: supports iff HO one-sided p < 0.05 (Holm in tr_reg) and the IS gain > 0.
- H-TR-16 (prior 0.6, tr_fac): mean side-signed funding paid per closed spec A trade (in R) > 0; one-sided bootstrap per segment; Holm in tr_fac.
General inference: PANEL tests pooled OLS with Driscoll-Kraay SE and K fixed effects; Holm within family and segment; TRADES tests block 31.8 days (p90 holding), DAY tests block 10 days; one-sided bootstrap p centred `[tr_retest §6 D2]`.

**Data and sample:** Lake as of 2026-12-04 00:00 UTC; universe L (23 perps); 4h bars from complete groups of four 1h bars; funding, 4h open interest, Deribit DVOL (BTC hourly from 2021-03-24); WS07 ghmm3 labels 2022-01-01 .. 2026-11-24. Bar panel 228,346 IS rows and 21,505 HO rows; spec A closed trades 2,039 IS and 134 HO; HO 2026-07-01 .. 12-03 (156 days) `[tr_retest header]`. Net R via stress.r_net (Costs() defaults; tier stop slip not applied, deviation D1).

**Key numbers:**
- H-TR-6: chosen gate G2 (block entries in v0 cell R9; IS R9 entries -0.14 R mean over 275 trades); IS +0.0131 R/day, p 0.0757, Holm 0.294, Sharpe 0.255 `[L1087]`; HO +0.0173 R/day, one-sided p 0.0167, Holm 0.1005, 90% bounds [+0.0044, +0.0301], Sharpe 1.437 `[L1088]`; DSR (N = 4) 0.74 `[tr_retest §1, §5]` (not in the row).
- H-TR-16: IS +0.0383 R per closed trade, p 0.0010, Holm 0.0100, mean net R 0.2915, gross 0.3299 `[L1107]`; HO +0.0188 R, p 0.0015, Holm 0.0165, mean net 0.0977, gross 0.1165 (n 134) `[L1108]`; "about 12-16% of gross trend R goes to funding" `[tr_retest §3]`.
- H-TR-13 (straddle x^2): IS +0.0201 (t 6.83, Holm 4.7e-11) supports; HO +0.0130 (p 0.023, Holm 0.23) `[L1101, L1102]`. H-TR-14 intercept IS -1.047 (t -6.55) contradicts; HO -0.476 `[L1103, L1104]`.
- Horizon legs: spec A R^2 on fast+medium+slow 0.969 IS / 0.978 HO; Shapley medium share 0.60 / 0.69; medium leg H-TR-8 IS +0.0528 (Sharpe 0.85, raw p 0.025, Holm 0.225), HO +0.078 (Sharpe 1.45, p 0.167) `[L1091, L1092; tr_retest §3]`.
- Other secondary (IS / HO; all HO inconclusive): H-TR-1 vol axis -0.0014 / +0.021 `[L1077, L1078]`; H-TR-2 +0.0079 (p 0.074) / -0.013 `[L1079, L1080]`; H-TR-3 best cell R7 +0.020 / -0.050 (opposite p 0.053) `[L1081, L1082]`; H-TR-4 ghmm3 -0.054 / -0.10 `[L1083, L1084]`; H-TR-5 episode age -0.0054 (raw p 0.048) / +0.010 `[L1085, L1086]`; H-TR-7 fast leg Sharpe 0.17 / -0.52 `[L1089, L1090]`; H-TR-9 slow leg 0.62 / -1.53 `[L1093, L1094]`; H-TR-10 own predictability +0.020 / +0.040 `[L1095, L1096]`; H-TR-11 drift term +0.0015 (27% of gross) / +0.0022 (19%) `[L1097, L1098]`; H-TR-12 BTC -> alts +0.031 / +0.046 `[L1099, L1100]`; H-TR-15 vol scaling Sharpe 0.34 vs 0.18 / 1.11 vs 1.14 `[L1105, L1106]`; H-TR-17 alt alpha over BTC +0.0146 (R^2 0.47) / +0.025 (R^2 0.56) `[L1109, L1110]`; H-TR-18 signal age `[L1111, L1112]`; H-TR-19 2-bar delay +0.027 / +0.015 R/day (mean R 0.292 / 0.289 / 0.285 at t / t+1 / t+2) `[L1113, L1114]`; H-TR-20 funding crowding -0.20 R per sd (raw p 0.034) / -0.76 (p 0.082) `[L1115, L1116]`; H-TR-21 OI build-up `[L1117, L1118]`; H-TR-22 DVOL upper - lower -0.0216 (contradicts, opposite p 0.013) / +0.087 `[L1119, L1120]`; H-TR-23 panic -0.114/day on 356 days (raw p 0.018) / +0.189 on 28 days `[L1121, L1122]`; H-TR-24 dispersion `[L1123, L1124]`; H-TR-25 4-sigma vs 10-sigma stop -0.003 / -0.049; stop shares 55% vs 3% `[L1125, L1126]`. Forward H-TR-26 (R9 block) and H-TR-27 (funding crowding): registered, no rows.

**Verdict per segment:** Tally: HO 1 supports (H-TR-16), 24 inconclusive, 0 contradicts; IS 2 supports (H-TR-13, 16), 2 contradicts (H-TR-14, 22), 21 inconclusive `[tr_retest §1 Tally]`. H-TR-6 IS inconclusive / HO inconclusive (raw HO p 0.017, Holm 0.10; same sign both segments; DSR 0.74 at N 4). §3a: not flagged in the report (predates 3a); by the numbers H-TR-6 has IS p 0.076 and HO same sign, but it is a gate, not a stream, and no TR stream appears in BOOKX T2.

**Conclusion (report):** "Is there a regime where trend following does best? Not one we can trade." "'Trend does best in trend cells' is mostly mechanical." "For the desk: change nothing in spec A. No gate, sizing or exit change has a supported holdout verdict." `[tr_retest §Plain words first]`.

**Strategy backtests:** Spec A (WS16 zoo_ew trade layer, rebuilt on stress._agg_frame 4h grid): IS 2,039 closed trades, mean net R +0.2915 (with funding; gross +0.330); HO 134 trades +0.0977 (gross +0.116), "matching WS16's +0.099" `[L1107, L1108; tr_retest §5]`. Gated book (no entries in R9): IS +0.013 R/day vs ungated (2,014 vs 2,039 trades), HO +0.017 R/day (132 vs 134 trades), paired-difference Sharpe 0.255 IS / 1.437 HO `[L1087, L1088]`. Vol-scaled spec A daily-factor Sharpe IS 0.337, unscaled 0.181; HO 1.111 / 1.141 `[L1105, L1106]`. Max DD, ES5, hit rate: not reported. Walk-forward: none (IS-chosen gate, one HO look). Book delta Sharpe: not reported.

**Issues:** (1) D1: registration named tier stop slip, implementation (stress.r_net Costs()) applied a flat 2 bp exit slip; affects all TRADES tests `[tr_retest §6]`. (2) H-TR-6 DSR(N=4) = 0.74 appears only in the report, not in `[L1087]`. (3) tr_bias/tr_fac/tr_reg have no TREND ledger component (counted as tested ids by regex); tr_fwd is in TREND_OVERLAY. (4) Design note says "151 holdout trades" (WS16 holdout entries incl. open) while stage 2 has 134 closed HO trades — different definitions, not an error. (5) Spec A is rebuilt on stress._agg_frame 4h bars rather than lake 4h bars (WS16), disclosed `[tr_retest §6]`.

## 4. TRX — simple trend rules, trend regimes and OLS-as-attention

**Programme / families / ids / registration / report:** TRX (2026-12-20). Families `TRX-S1` (H-TRX-1..4, stage 1) and `TRX-S2` (H-TRX-S1, H-TRX-S2, stage 2); 6 ids. No D-TRX ids. Pending draft `[commit 4605285]` 2026-12-20 (~20:20 UTC, "BEFORE any TRX statistic"); registration `[commit 2bddfde]` 2026-12-20 20:23 UTC with one operational-clarification block from coverage counts only. Report `research/reports/trx_2026-12-20.md` + `trx_tables_2026-12-20.md`. Rows `[L2348-L2359]` (12).

**Economic motivation (as registered):** User request: "test simple trend strategies and also OLS as attention mechanisms (it could help a lot with excessive complexity). Focus now on trend strategies that work in particular periods and then be able to classify correctly when those periods / regimes occur." OLS-as-attention per Goulet Coulombe (2025), arXiv:2504.09663 `[TRX.yaml header]`. H-TRX-1 rationale: "Precondition for 'trend works in particular periods': if trend P&L has no persistence, there are no regimes to classify." Priors to beat: trend_zoo/H-TR1-2, H-WS16, D7F, H-TR3/4, H-X3, H-VBOS, VOLTF.

**Primary hypothesis/hypotheses:** None marked. Headline ids:
- H-TRX-2 (prior 0.3): an L2 logit on registered state features predicts GOOD_t (= next-K EW-book net P&L > 0; K 30 at 4h, 20 at 1d) out of sample with AUC > 0.5 and Brier skill > 0 vs the expanding base rate per class x TF. Test: purged quarterly expanding walk-forward (purge K + embargo K); DM on K-bar block Brier (NW lag 1 block); Holm over 4 cells. Success: supports iff Brier skill > 0 with Holm p < 0.05 in >= half the cells IS and HO skill > 0 in >= half.
- H-TRX-S2 (prior 0.2): each rule at 4h and 1d per class has net mean per trade > 0 under the std rule; family supports iff >= 1 rule passes std in >= 2 classes. Purged WF per rule, CPCV PBO, DSR counting 78 trials, Holm over rules within class x TF.
- Gate: H-TRX-S1 (regime-gated book) runs only if H-TRX-2 or H-TRX-3 supports IS.

**Data and sample:** C (crypto perps): 2021-01-01 .. 2024-12-31 the 23 lake majors (survivors, flagged); from 2025-01-01 DCX PIT tier 1-3 symbol-days (188 perps, 22 closed); AS_OF 2026-12-18 21:00 UTC; member bars IS 260,391 (4h) / 43,402 (1d), HO 30,750 / 5,100; labelled origins IS 35,393 / 32,731, HO 4,793 / 4,300. F: 11 BlackBull CFDs, NY-time 4h/1d composites, only 4 symbols with HO bars (121 / 91 HO origins). P: Bybit TradFi perps, reported only. Costs: C taker 5.5 bp + ALTWK half-spread, funding charged; F DCXT Part C spreads + 0.5 bp + C6 commission + 2 bp/night swap. Rules: TSMOM 20/60/120, SMA (10,50), (20,100), (50,200), Donchian 20/55, ATR channel k 2/3; EW = mean of 10; next-open execution; size s/sigma (EWMA 0.94); R = 3 bar sigmas `[trx §Data actually used; §Methods]`.

**Key numbers:**
- H-TRX-2 IS: Brier skill C4h -0.0186 (AUC 0.510, DM t -2.50), C1d -0.0446 (0.513, -2.77), F4h -0.0247 (0.470, -4.26), F1d -0.0318 (0.536, -1.12); 0 supporting cells `[L2350]`; HO skill +0.0013 / +0.0418 (AUC 0.592) / -0.0041 / -0.208 `[L2351]`.
- H-TRX-S2 C4h (best cell): tsmom20 IS +0.015 R (t 2.93, Holm 0.019, DSR 0.0003), HO -0.047; tsmom120 IS +0.058 (t 2.79, Holm 0.027), HO +0.451 (t 3.09, 933 trades); ma50_200 IS +0.423 (t 2.09, Holm 0.149), HO +1.194 (t 2.78, 221 trades); EW IS +0.059 (t 1.68, Sharpe 0.618), HO +0.059 (t 1.38, Sharpe 0.445); CPCV PBO 0.178; 0 of 10 rules pass std in any cell `[L2356, L2357; trx_tables H-TRX-S2 C_4h]`.
- H-TRX-1 IS slopes C4h -0.047 (t -0.85), C1d +0.073 (0.80), F4h -0.016, F1d -0.018; dispersion p 0.951 / 0.790 / 0.728 / 0.17 `[L2348]`.
- H-TRX-3: attention form = OLS (max diff 1.6e-14); AR beats OLS on MSE in C4h (Holm 0.023) and F1d (0.007), never beats kNN; no model beats the zero/base-rate forecast in any IS cell (C4h MSE zero 0.6246, AR 0.6295, kNN 0.6346, OLS 0.6431) `[L2352; trx §Verdicts]`.
- H-TRX-4: best IS model AR (Brier 0.2437); pooled never worse (Holm p_worse >= 0.70), never beats base rate `[L2354, L2355]`.
- H-TRX-S1: not run (gate closed) `[L2358, L2359]`.
- VOLTF-gated EW worse than ungated in every cell (C4h Sharpe 0.27 vs 0.62) `[trx §Stage 2]`.

**Verdict per segment:** H-TRX-1 inconclusive / inconclusive; H-TRX-2 contradicts / inconclusive; H-TRX-3 inconclusive / inconclusive; H-TRX-4 inconclusive / inconclusive; H-TRX-S1 inconclusive (not run) both; H-TRX-S2 inconclusive / inconclusive. DSR <= 0.01 everywhere at N = 78 ("best is 0.72 even with crypto-only trial variance") `[trx §Verdicts]`. §3a: report predates 3a; TRX streams are not in the BOOKX T2 list. By the reported numbers, C4h tsmom120 (IS t 2.79, HO t 3.09) and ma50_200 (IS t 2.09, HO t 2.78) would have IS one-sided p < 0.15 with the same HO sign; the report calls MA(50,200) 4h "a lead for forward testing, not a result".

**Conclusion (report):** "Crypto trend at 4h is weakly positive and fragile. TradFi CFD trend loses net of costs. The good and bad trend periods cannot be classified ex ante with the registered state features." `[trx §Verdicts]`.

**Strategy backtests:** (net, base costs; R per trade (t), Sharpe; IS / HO) `[trx §Stage 2; trx_tables]`:
- EW book C4h: +0.059 (1.68) / 0.62 IS; +0.059 (1.38) / 0.45 HO; 8,925 / 1,024 trades; 1.5x costs IS +0.051 R, Sharpe 0.537.
- EW C1d: +0.055 (0.64) / 0.23; +0.209 (1.19) / 0.56; 1,282 / 203 trades.
- EW F4h: -0.036 (-0.87) / -0.38; +0.040 (0.10) / 0.82. EW F1d: -0.143 (-1.53) / -0.40; -0.071 / 0.02. C0 (no commission) EW F: -0.019 R (4h), -0.137 R (1d).
- tsmom120 C4h: IS 9,929 trades +0.058 R, Sharpe 0.253; HO 933 +0.451, Sharpe 2.826. ma50_200 C4h: IS 1,769 +0.423, Sharpe 0.472; HO 221 +1.194, Sharpe 1.695.
- VOLTF-gated EW C4h: IS n 3,406, R +0.018, Sharpe 0.273; HO n 409, R -0.030, Sharpe -0.644.
- WF design: quarterly purged expanding WF (classifiers); rules evaluated without selection. Max DD, ES5, hit rate: not reported. Book delta Sharpe: not reported.

**Issues:** (1) Draft listed 12 rules, 10 were enumerated; deflation keeps the registered 78 trials `[trx §Caveats; diary]`. (2) The H-TRX-S2 HO row repeats the IS DSR values `[L2357]`. (3) EW C4h book Sharpe differs by construction between H-TRX-1 (book_sharpe_ann 0.5874, K-block book) `[L2348]` and S2 (0.618, daily) — two definitions. (4) VOLTF baseline is the P1-form gate on 24h RV, not VOLTF's P2 logistic (disclosed). (5) The learned-Omega AR of the paper was not fitted (declared at registration). (6) Ledger TRX k 78, commit 2bddfde — consistent with the report.

## 5. TRB — unfiltered multi-pair crypto trend book at 4h and 1d

**Programme / families / ids / registration / report:** TRB (2026-12-20). Families `TRB-S1` (H-TRB-1..3) and `TRB-S2` (H-TRB-4); 4 ids. No D-TRB ids. Draft `[commit 8e48bee]` 2026-12-20 (~22:00 UTC, "BEFORE any TRB statistic"); registration `[commit 87ab719]` 2026-12-20 21:55 UTC, with one operational-clarification block from coverage counts. Report `research/reports/trb_2026-12-20.md` + `trb_tables_2026-12-20.md`. Rows `[L2360-L2367]`.

**Economic motivation (as registered):** User (PT, translated): "what if we run a 4h and 1d book in crypto without a filter for many pairs? What would the correlation between the pairs be? How much alpha could we earn? ... and see how these strategies mix." "A multi-pair trend book only adds value if the streams diversify each other" (H-TRB-1); separate trend alpha from being long crypto (H-TRB-2); risk budgeting vs 1/N (DeMiguel et al., H-TRB-3); diversification across mechanisms rather than pairs (H-TRB-4) `[TRB.yaml]`.

**Primary hypothesis/hypotheses:** None marked. Headline: H-TRB-2 (prior 0.3): EW book net returns regressed on BTC and the EW long basket (NW lag 5) have intercept > 0 at 4h and 1d, and book net Sharpe > basket's. Test: OLS NW; Holm over 2 TFs; std rule on the alpha series (DSR N 8, PBO over 4 constructions). Success: std on the alpha series at >= 1 TF and alpha point estimate > 0 at both TFs in HO. Also H-TRB-1 (prior 0.6; median correlation and ENB > 2x; stationary bootstrap mean block 20 bars).

**Data and sample:** TRX universe C reused (2021-01-01 .. 2024-12-31 23 lake majors, survivors; DCX PIT T1-T3 from 2025-01-01 incl. delisted); AS_OF 2026-12-18 21:00 UTC. Per-pair stream = TRX ew_lev position, P&L lev x ret - lev x funding - cost x |d position|, taker 5.5 bp + ALTWK half-spread. 4h panel 13,067 bars x 190 perps (248,223 active pair-bars IS, 30,138 HO); 1d 2,177 x 170 (33,688 / 4,888); at most 30 pairs active. IS 2,007 days; HO 171 days (4h) / 169 (1d). H-TRB-4 window 2025-03-06 .. 2026-12-07 (IS 482 d, HO 160 d) `[trb §Data actually used]`.

**Key numbers:**
- H-TRB-2 4h IS: alpha +6.53%/yr at 10% vol (BTC + basket), t 1.61, one-sided p 0.054, Holm 0.107, DSR 0.795 (N 8), PBO 0.444, std false; book Sharpe 0.616 vs basket 0.139, BTC 0.222; book - basket p 0.1425 `[L2362]`. 4h HO: +1.36%, t 0.12, p 0.454; book Sharpe 0.439, basket -0.492, BTC -1.082; alpha-series HO t 0.18 `[L2363]`. 1d IS +2.46%, t 0.59 (DSR 0.433); HO +0.62%, t 0.07.
- H-TRB-1: median corr trend / returns 4h IS 0.356 / 0.581 (diff -0.226, CI90 [-0.263, -0.207], p 0.0); 1d 0.379 / 0.650; ENB ratio 1.70 [1.61, 1.74] (4h) and 1.62 (1d) IS vs registered > 2x (p_enb 1.0); HO 1.84 / 1.68 `[L2360, L2361]`.
- H-TRB-3 IS 4h Sharpe EW 0.594, IV 0.608, ERC 0.640, HRP 0.639 (Holm >= 0.59); 1d EW 0.231 ... ERC 0.311 (IV Holm 0.351); HO 4h EW 0.425, HRP 0.797 (p 0.040); 1d HRP 1.077 (p 0.024) — HO does not count (IS gate not passed) `[L2364, L2365]`.
- H-TRB-4: portfolio T4+T1+LV+WK Sharpe 0.988 IS / 1.487 HO; best IS single WK 1.585 / 2.061; diff -0.598 (p 0.816) / -0.574 `[L2366, L2367]`.

**Verdict per segment:** All four ids inconclusive / inconclusive. DSR 0.79 (4h EW alpha, N 8). §3a (BOOKX, later): `TRB|hrp|4h` and `TRB|erc|4h` IS Sharpe 0.66, t 1.73, p 0.042, HO Sharpe 0.83 / 0.75 -> candidates `[bookx_2026-12-22.md T2]`. By the reported numbers, H-TRB-2 4h alpha (p 0.054, HO alpha +1.4%) also meets p < 0.15 with the same HO sign; not flagged in the TRB report (predates 3a).

**Conclusion (report):** "An unfiltered trend book on many pairs diversifies across them ... It still carries only about 7-8 effective bets"; alpha "about +6.5 % / yr at 10 % vol for 4h IS ... Neither is significant after deflation, and the HO alpha is close to zero"; risk-based weighting "a lead, not a result"; the mixed book "beats each trend book, but not the weekend-continuation stream" `[trb §Bottom line]`.

**Strategy backtests:** `[trb §H-TRB-2..4; trb_tables T4-T7]`
- EW trend book 4h (all eligible pairs, EW of 10 TRX rules, vol-targeted, rebalance each bar, weight-change/entry/exit costs, funding): net Sharpe 0.62 IS / 0.44 HO; return 6.2%/yr (IS) and 3.3%/yr (HO) at 10% vol; beta to BTC negative (IS t -3.2).
- EW 1d: 0.23 / 0.56; 2.3% / 4.0% per yr at 10% vol.
- HRP 4h: 0.639 IS / 0.797 HO; ERC 4h 0.640 / 0.713; HRP 1d 0.290 / 1.077.
- Inverse-vol mix T4+T1+LV+WK: 0.99 IS / 1.49 HO (sleeve reweighting costs not charged); T4+T1+LV 0.71 / 0.38; T4+T1 0.42 / 0.74.
- WK (weekend continuation, built here): +44 bp per pair-weekend IS (t 2.16, 78 weekends), +37 bp HO (t 1.73, 24 weekends); ~13 bp costs; without top-5 weekends +13 / -10 bp; HO hit 0.50.
- Max DD, ES5, trades: not reported. WF: weights from trailing 90 days (no parameter selection). Book delta Sharpe: BOOKX leave-one-family-out "TRB +0.08" `[bookx_2026-12-22.md "What made it into the book"]`.

**Issues:** (1) H-TRB-2 "contradicts" was not defined in the draft; the clarification block added a reading `[trb §Deviations]`. (2) Two mistakes caught before recording (1d BTC factor dropped last 2 HO days; warm-up mask) `[trb §Deviations]`. (3) VOLX stream not available for H-TRB-4. (4) Ledger TRB k 8, commit 87ab719 — consistent with DSR N 8.

## 6. XTA — spec A carried unchanged to TradFi

**Programme / families / ids / registration / report:** XTA (2026-12-21). Families `XTA-1` (H-XTA-1, H-XTA-1b), `XTA-2`, `XTA-3`, `XTA-4`, `XTA-F`; 6 ids (H-XTA-1..4, H-XTA-F, post-hoc H-XTA-1b). No D-XTA ids. Draft `[commit 7ef69ac]` 2026-12-21 (written ~23:30 UTC, "BEFORE any XTA statistic"); registration `[commit 29da586]` 2026-12-21 23:26 UTC; post-hoc H-XTA-1b `[commit 5952a4d]` 2026-12-21 ("POST-HOC, after H-XTA-1..4 were recorded; disclosed"; 2 extra trials). Report `research/reports/xta_2026-12-21.md`. 24 rows incl. 2 correction rows `[L2546-L2569]`.

**Economic motivation (as registered):** User (PT, translated): "Spec A - which assets do we apply it to, which were the backtest source, can we extend it to more assets like TradFi, and how does it perform there?" "Multi-asset time-series momentum is the best-documented trend premium and lives in TradFi; spec A was built and tested on crypto only" (H-XTA-1); "Trend books on unrelated asset classes diversify each other even when each is weak" (H-XTA-3); "Trend premia differ by class in the literature (commodities / FX / rates strongest pre-2010, equity indices weakest)" (H-XTA-4) `[XTA.yaml]`.

**Primary hypothesis/hypotheses:** The registration labels E1 / H-XTA-1 the "primary long history" and W1 the primary weighting inside H-XTA-3 `[XTA.yaml lines 31, 117]`.
- H-XTA-1 (PRIMARY, prior 0.35): spec A unchanged (|s| >= 0.30, 4.0 sigma stop, exit s x side <= 0, re-entry rule, fixed risk) on daily bars of 40 E1 ETFs (never SPY), next-open fills, E1 costs and excess-return financing, net mean R per closed trade > 0. Test: one-sided stationary bootstrap of entry days; daily-book HAC t, Sharpe, DSR (N 207); sensitivities S-close, S-cfd, S-1.5x. Success: std rule (Holm over H-XTA-1/2 for IS p), HO per D7a.
- H-XTA-3 (prior 0.45): C + E1 (W1 equal risk per trade) has higher Sharpe than C alone; paired stationary bootstrap (block max(5, p90 holding of C), 4,000 draws), one-sided.

**Data and sample:** E1: yfinance daily OHLCV, auto-adjusted, fetched 2026-12-21; 40 ETFs + ^IRX; trading starts 1996-06 (MDY) to 2013-01 (CPER), to 2026-12-21; 121 HO sessions (124 days in rows). F4: TRX BlackBull 4h composites, 11 CFDs, 2021-07 .. 2026-11-27, 10 HO trades. C: spec A on universe L with deployed trend_sleeves code, from 2020-06 (BTC) to the 2026-12-21 20:00 close; common window with E1 2020-06-23 .. 2026-12-21. E1 costs 2 / 5 / 10 bp per side by tier (doubled pre-2010), longs pay ^IRX, shorts earn ^IRX - 0.5%/yr `[xta §Data actually used; §How spec A was carried over]`.

**Key numbers:**
- H-XTA-1 IS: -0.0303 R (n 9,485; CI [-0.0687, +0.0116]; P(mean <= 0) 0.922), hit 0.305, longs +0.042 / shorts -0.113, Sharpe -0.158, HAC t -1.15, DSR 2.5e-09 (N 207) `[L2546]`; HO -0.180 R (n 190; CI [-0.320, -0.046]; one-sided p 0.00325), Sharpe -1.337 `[L2547]`.
- H-XTA-3 IS: corr 0.104 (Pearson), Sharpe C 0.741, E1 -0.477, C + E1 (W1) 0.502, diff -0.239 [-0.468, -0.020], p 0.017; W2 diff -0.563 (p 0.007) `[L2550]`; HO: C 1.383, C+E1 0.916, diff -0.468 (p 0.068) `[L2551]`.
- H-XTA-2 IS -0.150 R (n 436; CI [-0.346, +0.083]), corrected daily Sharpe -0.187, HAC t -0.55, DSR 0.0007 `[L2568]` (original rows L2548/L2549 superseded); HO -0.352 R (n 10) `[L2569]`.
- H-XTA-4 (Holm over 7 classes): fx IS -0.104 R (n 1,463; Holm p_neg 0.0438) contradicts, HO -0.289 (n 23) contradicts `[L2562, L2563]`; eq_index IS -0.0056, HO -0.277 (n 54, HAC t -3.80) contradicts `[L2552, L2553]`; others inconclusive (metals +0.023, energy +0.039, commod +0.044 IS) `[L2554-L2565]`.
- H-XTA-1b (post-hoc, N 209): IS -0.0651 R (n 10,856; P(mean >= 0) 0.0485), stop share 0.520, Sharpe -0.199 `[L2566]`; HO -0.220 R (n 223, p 0.0705) `[L2567]`.
- Crypto C recomputation: matches 99% of WS16 entries (2,088 / 2,106); IS +0.345 R (1,975), HO +0.462 R (146; one-sided p 0.08), daily Sharpe 0.74 IS `[xta §The user's questions]`.

**Verdict per segment:** H-XTA-1 IS inconclusive / HO contradicts; H-XTA-2 inconclusive / inconclusive; H-XTA-3 contradicts / inconclusive; H-XTA-4 fx contradicts / contradicts, eq_index inconclusive / contradicts, others inconclusive; H-XTA-1b contradicts / inconclusive; H-XTA-F registered only. DSR ~0 (N 207). §3a (BOOKX, later): crypto `XTA|C|pooled` IS t 1.71, p 0.043, HO Sharpe 1.38 -> candidate; per coin BTC (t 2.46, p 0.007), ETH (1.98), AVAX, SOL, ENA, SUI candidates; ETF `XTA|E1|DBC` (p 0.051, HO 1.22) and `XTA|E1|GLD` (p 0.128, HO 0.53) candidates; EWZ, XLK, USO, ADA, TRX, NEAR fail HO sign `[bookx_2026-12-22.md T2]`.

**Conclusion (report):** "Can it be extended to TradFi ...? Not profitably." "Do not extend spec A to TradFi in its current form. This repeats TRX (F: -0.036 / -0.143 R) and VOLTF T (about -0.08 R)." `[xta §The user's questions]`.

**Strategy backtests:** `[xta §Verdicts; §Results by period; §Capacity]`
- Spec A on E1 ETFs (daily, next-open fills): IS -0.030 R/trade (9,485), Sharpe -0.16; HO -0.180 (190), Sharpe -1.34; pre-2020 -0.025 (6,721), Sharpe -0.14; S-1.5x pre-2020 -0.050; S-cfd -0.212; gross base mean +0.023 R; hit 0.305 IS; median stop 4.0% of price; peak gross notional 14x capital (USD 10M book, 1 R = USD 50k).
- Spec A on F4 CFDs (4h): IS -0.150 (436), Sharpe -0.19; HO -0.352 (10).
- Spec A on crypto C (23 perps): IS +0.345 R (1,975), Sharpe 0.74; HO +0.462 (146), Sharpe 1.38.
- C + E1 (W1): Sharpe 0.50 IS / 0.92 HO.
- H-XTA-1b (time-unit stop 1.633 daily sigmas, cfg / 6): IS -0.065 (10,856), Sharpe -0.20; HO -0.220 (223), Sharpe -0.48.
- Max DD, ES5: not reported. WF: none (spec unchanged, no selection). Book delta Sharpe: H-XTA-3 says adding E1 lowers C's Sharpe by -0.24 IS; BOOKX leave-one-family-out "XTA crypto +0.16" `[bookx_2026-12-22.md]`.

**Issues:** (1) H-XTA-2's first rows (L2548, L2549) carried a wrong daily book (Friday 17:00 NY bar dropped, -50.6 R; Sharpe +0.11 vs -0.19); correction rows `[L2568, L2569]` supersede; verdicts unchanged `[xta §Mistakes]`. (2) XTA_b header date says 2026-12-22 ~00:30 UTC; written 2026-12-21 ~23:45 UTC `[xta §Mistakes]`. (3) Commit 7ef69ac message typo "PAXPERX" for "PAPERX". (4) DSR N 207/209 is cumulative (WS16 111 + TRX 78 + XTA 18/20); the ledger notes TRENDSR later double-counted it (+189) `[trials.yaml I1]`; the ledger XTA component k 20 matches. (5) H-XTA-1b is post-hoc (weaker evidence).

## 7. VOLTF — vol-forecast-gated trend following

**Programme / families / ids / registration / report:** VOLTF (agent VOLTF, 2026-12-13). Families `VOLTF` (H-VOLTF-1..23) and `VOLTF-F` (forward H-VOLTF-F1, F2); 25 ids. No D-VOLTF ids. Registered ~22:30 UTC 2026-12-13 "BEFORE any VOLTF statistic was computed"; entered research/hypotheses.yaml in `[commit 70d16e4]` 2026-12-13 22:55 UTC (a shared commit titled "WKMMR"); pending files and results committed in `[commit 2663231]` 2026-12-14. Forward ids written 2026-12-14 ~00:30 UTC after the results, scored from 2026-12-15. Report `research/reports/voltf_2026-12-13.md`. 67 rows `[L1823-L1889]` (3 per id: IS, HO, pooled; H-VOLTF-18 and -22 two each).

**Economic motivation (as registered):** User idea (2026-12-13 ~21:15 UTC): "forecast volatility; while we forecast that vol keeps rising over the next h, buy vol and/or go with the trend using moving averages ... keep changing the rules and see how they perform, with k-fold-style cross-validation, and check robustness over time as a filter" `[VOLTF.yaml header]`. H-VOLTF-9 rationale: "Trend following is long gamma: it pays when moves expand; entering when vol is forecast to rise should catch more of the expansion." Options not authorised: "buy vol" = long-gamma breakout proxy (Fung-Hsieh) plus DVOL diagnostic.

**Primary hypothesis/hypotheses:** H-VOLTF-9 is "the primary gate test" `[voltf §Stage 2 "How to read the table"]`; theta = 0.5 is primary `[VOLTF.yaml line 71]`.
- H-VOLTF-9 (PRIMARY, prior 0.3): on U-mode streams of all 105 rules, per rule bar b in {5m, 15m, 1h, 4h}: mean net R(p > 0.5) - mean net R(p <= 0.5) > 0. Test: difference of trade means, stationary day bootstrap (block E = 23 days), one-sided; Holm over 4 bars. Success: supports at a bar iff Holm p < 0.05 IS and HO difference > 0 with one-sided p < 0.05; contradicts iff < 0 with p < 0.05 IS; block supports iff >= 2 bars support.
Deflation: DSR of the IS-best config of S with N = 840 (and 3,202) (H-VOLTF-19); CPCV, CSCV PBO 16 blocks, SPA/RC, anchored WF, robustness meta-filter.

**Data and sample:** Universe L (23 perps); 5m bars 2022-01-01 .. 2026-11-15 (Bybit kline cache), then to AS_OF 2026-12-13 21:00 UTC from lake flow_3s (2026-11-22 missing); 1h/4h from market_frame; T = 15 TradFi perps (1h, reported, never decides). Gate exists from 2022-10-01 (h <= 4h) / 2023-01-01 (24h; 4h bars and spec A/B start 2023). HO effectively ends 2026-11-16 for the 24h gate (139 days) because of the 80% coverage rule. Stage-2 walker: entry at close, pegged maker 2.0 + 1.3 bp, rule exits taker 5.5 + 2.0 bp, gap-aware stop at 3.93 sigma_bar, funding charged `[voltf §Data and design]`.

**Key numbers:**
- H-VOLTF-9 IS: 5m diff -0.0316 R (t -13.57), 15m -0.0184 (t -4.66), 1h -0.006 (t -1.0), 4h +0.023 (t +1.2, Holm 0.462); unit_contra at 5m and 15m `[L1847; voltf §Stage 2 table]`. HO: 5m -0.033 (t -6.6), 15m -0.014 (t -1.9), 1h +0.006 (t +0.5), 4h +0.005 (t +0.1) `[voltf §Stage 2 table]`.
- H-VOLTF-7 (4h grid U): IS +0.0179 R (n 1,481,706; t 1.07, p 0.143; CI [-0.011, +0.053]), EW SR 0.785; HO +0.0299 (n 175,239; t 0.43), EW SR 0.829 `[L1841]`.
- H-VOLTF-12 (spec A G50 - U): IS -0.028 (t -0.47, n 1,248); HO -0.065 (t -0.48); conditional split IS +0.242 (t 0.96) `[L1856]`.
- H-VOLTF-19: IS-best 4h|ZLEMA_PMA_100|G50 SR 1.458 ann; DSR 0.0 at N 840 (SR0 34.85 ann) and N 3,202; HO SR 1.40, p 0.264; 4h-only exploratory DSR 0.16 (N 210), 0.007 (N 3,202) `[L1876]`.
- H-VOLTF-23: anchored WF OOS SR 0.409 (t 0.70) vs EW -23.6; 4h-only WF -0.20 vs EW +0.89 `[L1887; voltf §Validation]`.
- Stage 1: M2 (log-HAR + diurnal) vs EWMA QLIKE -12.6% (30m IS, t -11.8) to -38.2% (24h HO, t -2.5); P1 log loss 0.571 vs 0.693 base at 30m IS (t -79.6) `[voltf §Stage 1]`.
- 4h-only validation: PBO 0.44; SPA G50 - U p 0.34; meta-filter IS 1.18 vs 1.54 (random-filter p 0.94), HO -0.30 vs +1.22 `[voltf §Validation]`.
- DVOL (H-VOLTF-16): slope of dlog DVOL(24h) on P(vol up) BTC -0.0189 (t -2.8) IS, -0.0270 (t -2.1) HO; ETH -0.0297 (t -4.0), -0.0332 (t -2.7) — opposite of registered sign `[voltf §DVOL]`.

**Verdict per segment:** H-VOLTF-9 IS contradicts / HO contradicts / pooled contradicts `[L1847-L1849]`. Full table `[voltf §Registered verdicts]`: supports both segments H-VOLTF-1, 3, 5, 6, 8, 10, 20 (10 and 20 "mechanical"); IS supports only 17, 21 (mechanical), 18, 22 (single segment, mechanical); contradicts H-VOLTF-2 (IS), 9, 14, 15, 16 (both), 19 (IS); HO contradicts 12, 13; inconclusive 4, 7, 11, 23. Six "supports" are flagged mechanical (10, 17, 18, 20, 21, 22). DSR 0.000 (N 840) / 0.16 (4h only, N 210). §3a (BOOKX, later): `VOLTF|ew4h|pooled` IS Sharpe 1.14, t 1.42, p 0.078, HO Sharpe 1.48 -> candidate `[bookx_2026-12-22.md T2]`.

**Conclusion (report):** "'Vol keeps rising' is predictable, almost entirely from persistence and the intraday clock." "The vol-up gate adds nothing to trend following." "Nothing is promoted and no engine change is proposed." `[voltf §Bottom line]`.

**Strategy backtests:** `[voltf §Stage 2; §Spec A; §Breakout; §Validation]`
- 105-rule MA/Donchian/TSMOM grid, L pooled, U mode (mean net R per trade; EW-of-105 daily SR): 5m -0.146 (IS, 80.1M trades), SR -30.95; 15m -0.088, SR -13.26; 1h -0.034, SR -2.93; 4h +0.018 [-0.01, +0.05] (1.48M trades), SR +0.78 IS; 4h HO +0.030 (175,239), SR +0.83. Stop share 5.1% (4h IS).
- Spec A replica (VOLTF walker, 2023-01..2026-06): U +0.343 R (1,454) IS, +0.106 (133) HO; H50 holding gate cuts daily SR by 1.99 (t -3.0). Spec B U +0.310 (1,836) / +0.046 (176).
- IS-best config 4h|ZLEMA_PMA_100|G50: SR 1.46 IS (1.51 in the 4h-only set), HO SR 1.40 (p 0.26), DSR 0.0 / 0.16.
- Breakout bracket BRK (long-gamma proxy): pooled -0.500 R IS / -0.547 HO; best BRK_k1_24h -0.042 / -0.009.
- WF: CPCV (N 10, k 2, 9 paths), purged 10-fold, anchored yearly WF (2023, 2024, 2025, 2026H1). Max DD, ES5, hit rate: not reported. Book delta Sharpe: not reported (BOOKX frozen book holds 1 VOLTF stream).

**Issues:** (1) Ledger TREND component for VOLTF cites k 840 at commit 70d16e4, which is the registry commit but carries a WKMMR commit message; the report/results commit is 2663231. (2) Trial counts disagree across sources: VOLTF DSR N 840; registry note "3,202 trading configs counted"; TRENDX counts 210 `[trials.yaml I6]`. (3) Six registered verdicts "support" only mechanically (daily sums where the ungated stream loses; S mixes cost-dominated and 4h configs) — rows recorded as computed with notes `[voltf §Validation]`. (4) M3 feature bug (log(RS + 1e-14) when no up/down 5m move) inflates 30m QLIKE (1.692); H-VOLTF-2 therefore not a clean test `[voltf §Stage 1; §Honest unknowns]`. (5) Late HO thin: flow_3s ~40% missing bars after 2026-11-15; 24h-gate HO ends 2026-11-16.

## 8. XVB — Podhajsky Nasdaq intraday ATR breakout (external strategy X1)

**Programme / families / ids / registration / report:** XVB (2026-12-22). Families `XVB-1` .. `XVB-12` (one per id; H-XVB-6b in `XVB-6`); 13 ids (H-XVB-1..12 + post-hoc H-XVB-6b) and diagnostic D-XVB-1 (a registry comment, no verdict, no own row). Registration `[commit 1124aba]` 2026-12-22 18:42 UTC (with XBWB; "before any XVB / XBWB statistic"); post-hoc addendum H-XVB-6b + D-XVB-1 `[commit d21491b]` 2026-12-22 (N_XVB 400 -> 408). Report `research/reports/xvb_2026-12-22.md`. Rows `[L2749-L2774]`.

**Economic motivation (as registered):** Author's claims (LinkedIn post): no quantitative claim; qualitative: "Most trades are scratches or small losses, the outliers pay for the rest"; "intraday trends often start with range expansion away from the open, and ATR scales the setup to the current regime" `[XVB.yaml header]`. H-XVB-1 rationale: "Intraday momentum on US index ETFs is published (ZAB, ORB); our crypto analogues lose (R-BOS-1, R-GEO-2)."

**Primary hypothesis/hypotheses:** The report says "the registration still made Q1 the primary tier for H-XVB-1" `[xvb §Mistakes 2]`.
- H-XVB-1 (PRIMARY tier Q1, prior 0.2): default rule (ATR 14, x 0.5, stop 0.2 ATR, both sides, EOD exit, worst-case intrabar ordering) on QQQ 1h with QQQ cash costs: mean daily net R > 0. Test: daily R, NW HAC t (lags floor(4 (T/100)^(2/9))), one-sided; Q5 HO-only resolution check. Block verdict rule (D7a): supports iff IS one-sided p < 0.05 and HO same sign with one-sided p < 0.05; contradicts iff IS wrong side with p < 0.05.
- Headline (no-marked) H-XVB-2 (prior 0.2): default rule on NAS100 1m with NQ/MNQ costs (N1, IS 2023-04 .. 2025-09); HO read on NQ=F 5m.
- H-XVB-12 (prior 0.08): IS-best variant per tier has DSR >= 0.95 with N_XVB = 400 and PBO < 0.5 and HO > 0 (p < 0.05).

**Data and sample:** Q1 QQQ 1h yfinance 2024-01-26 .. 2026-12-21 (602 IS / 120 HO days in rows; registration says HO 122); N1 NAS100 CFD 1m BlackBull, 601 RTH days 2023-04-19 .. 2025-09-26 (IS only); Q5/NQ5/E5 5m HO only (57 / 47 / 47 days); I1 IVV 1h; S1 SPX500 CFD 1m 2023-04-24 .. 2025-10-27; crypto 8 majors on the Binance 1m path 2021-01-01 .. 2026-12-19 with Bybit costs (C00 00:00 UTC open, CUS US cash open); TF Bybit TradFi perps (QQQUSDT, TQQQUSDT, NVDAUSDT; IS 38 days). HO 2026-07-01 .. 12 `[XVB.yaml DATA; xvb §Setup]`. Costs: QQQ/IVV USD 0.005/sh + 0.5 cent half-spread + 1 bp stop slip; NQ 1 tick + USD 0.62/MNQ + 1 tick on stops; crypto taker 5.5 bp + 0.5/1.5 bp half-spread + 2 bp stop slip.

**Key numbers:**
- H-XVB-1: Q1 IS -0.5246 R/day (t -14.47, Sharpe -10.72, 399 trades); HO -0.4389 (t -7.39, 67 trades); Q5 HO +0.1452 (t 1.00, p 0.158, 36 trades); 85% of trades stopped in the entry bar under worst-case ordering (OHLC heuristic +0.10 R/day, t 1.6) `[L2749, L2750]`.
- H-XVB-2: N1 IS +0.0641 R/day (t 1.06, one-sided p 0.1447, Sharpe 0.641, 413 trades); NQ5 HO -0.0484 (t -0.12, 33 trades); N1 CFD costs +0.0366 (t 0.61) `[L2751, L2752]`. By year 2023 +0.065, 2024 +0.169, 2025 -0.080 `[xvb §Results by tier]`.
- H-XVB-12: Q1 best core_x0.25_seod IS +0.039 (t 2.16), HO -0.013, DSR ~0 (N 408), PBO 0.0; N1 best core_x0.5_seod IS +0.031 (t 1.82), DSR 0.3606 (N 408), PBO 0.444 `[L2773]`.
- H-XVB-5: N1 obs +0.064 vs random-entry null mean +0.0373, null p 0.296 `[L2757]`.
- H-XVB-11 (ZAB): Q1 IS +0.0188 (t 1.63, p 0.051), HO +0.0201 (t 0.85); N1 IS +0.0229 (t 1.94, p 0.026); Holm N1 0.105, Q1 0.154 `[L2771, L2772]`.
- H-XVB-8 C00: IS -0.1477 (t -6.58, 11,422 trades), HO -0.1592 (t -1.66); maker bound -0.0667 (t -3.01) `[L2765, L2766]`. H-XVB-9 CUS: IS -0.0529 (t -3.42), HO +0.0019 `[L2767, L2768]`.
- H-XVB-6b: Q1 hivol kept - removed +0.19 R/trade (raw p 0.015, Holm 0.12) but filtered book negative; N1 gap +0.19 (p 0.17) `[L2761, L2762; xvb §Verdicts]`.
- Secondary verdicts (IS / HO): H-XVB-3 contradicts / contradicts (N1 profile matches: hit 0.34, scratch + small loss 0.69, tail 5.0x; Q1 total < 0) `[L2753, L2754]`; H-XVB-4 inconclusive / contradicts (N1 Sharpe diff +0.56, p 0.27) `[L2755, L2756]`; H-XVB-6 supports / supports (ARTEFACT) `[L2759, L2760]`; H-XVB-7 inconclusive / contradicts (S1 -0.024, t -0.41; I1 -0.526) `[L2763, L2764]`; H-XVB-10 inconclusive / inconclusive (HO +0.0066, t 0.05) `[L2769, L2770]`.

**Verdict per segment:** H-XVB-1 IS contradicts / HO contradicts (flag: 1h resolution artefact, not evidence against the rule). H-XVB-2 inconclusive / inconclusive. H-XVB-12 contradicts / inconclusive; best DSR 0.36 (N1, N 408). §3a: N1 default IS p 0.1447 < 0.15 but HO (NQ5) has the opposite sign; BOOKX (later) lists `XVB|Q1|core_x0.5_seod` (no-stop EOD; IS t 1.83, p 0.034, HO Sharpe 1.72) and `XVB|Q1|zab` (t 1.63, p 0.051, HO 1.16) as candidates, N1 ZAB / no-stop / default as candidate_IS_only; H-BOOKX-C11 (post hoc) 5 of 7 XVB streams pass, binomial p 0.001 `[bookx_2026-12-22.md T1, T2]`.

**Conclusion (report):** "Mechanically, X1 is what the author says: lots of small losses paid for by a few big days. On Nasdaq at 1 minute it nets roughly zero to slightly positive, with no statistical support (t ≈ 1). It is no better than random entries with the same stop, and it does not transfer to crypto (negative even gross) or to the S&P. Nothing here is a strategy to promote." `[xvb §Plain words first]`.

**Strategy backtests:** `[xvb §Results by tier; §Book information]`
- Default X1 (levels open +/- 0.5 ATR(14), buy/sell-stop on first touch, stop 0.2 ATR beyond the level, exit at RTH close, max one long and one short per day, worst-case ordering; R = 0.2 ATR):
  - N1 NAS100 1m (NQ costs): +0.064 R/day IS (t 1.06, Sharpe 0.64), 413 trades; hit 0.34; gross +0.123 R, costs 0.030 R, net +0.093 R per trade (+2.2 bp); book info at 0.5% capital per R: CAGR +7.6%, max DD -9.1% over 2.4 years; no HO.
  - Q1 QQQ 1h: -0.525 (Sharpe -10.7) IS / -0.439 HO; 399 / 67 trades; hit 0.125 IS.
  - C00 crypto: -0.148 IS (Sharpe -2.62) / -0.159 HO; 11,422 / 989 trades; -17%/yr, max DD -81% (book info); gross -0.057 R, costs 0.148 R per trade.
  - CUS crypto: -0.053 IS (Sharpe -1.46) / +0.002 HO; 3,346 / 298 trades.
  - TF pooled: -0.253 (38 d) / +0.007 (120 d); 61 / 199 trades.
- EOD-only (x 0.5, no stop, R = 1 ATR): Q1 +0.032 R/day (t 1.9) IS, +0.039 (t 1.1) HO; N1 +0.031 (t 1.8).
- ZAB noise-area benchmark: Q1 +0.019 (t 1.6) IS / +0.020 HO; N1 +0.023 (t 1.9); crypto -0.087 (t -12).
- Selection: per-tier IS-best over ~32 variants, DSR N 408, CSCV PBO on the core grid (252 splits). Book delta Sharpe: BOOKX "Adding the 7 XVB Nasdaq streams leaves the walk-forward Sharpe unchanged (0.41) and doubles the small holdout Sharpe (0.38 to 0.76). That is not significant." `[bookx_2026-12-22.md]`.

**Issues:** (1) H-XVB-6 design flaw: Sharpe-difference test on a negative-mean base "supports" mechanically; rows recorded with flag; H-XVB-6b (post-hoc, 8 extra trials) replaces it `[xvb §Mistakes 1]`. (2) Primary tier Q1 (1h) cannot resolve a 0.2 ATR stop; Q1/I1 "contradicts" verdicts measure bar resolution `[xvb §Mistakes 2]`. (3) No 1m Nasdaq holdout (N1/S1 HO empty) `[L2751]`. (4) Registered DSR N_XVB = 400 (H-XVB-12 statement) but rows use N 408 (post addendum) `[L2773]`; the ledger counts XVB k 416 (408 + 8 from INTAKE1). (5) Registration says Q1 HO 122 days; rows have 120. (6) D-XVB-1 has no registry entry of its own (comment only) and no row; its numbers (Q1 OHLC +0.102, t 1.59 IS; +0.089, t 0.63 HO) appear only in the report.


Segments: IS = llm_in_sample (< 2026-07-01), HO = clean_holdout (>= 2026-07-01). Row refs L# = line in research/hypotheses_results.jsonl. Report paths are under research/reports/. Book v1/v1b/v1c, V1CH, V11U and V1CPRIME are covered in another part; they appear here only as cross-references.

## TRENDSR (trends-research futures book replication, incl. V11 and H-TRENDSR-F1)

**Programme / families / ids / registration / report:** TRENDSR is a replication and stress test of the public "trends-research" live futures book. Families TRENDSR-1 (1, 1b, 1c), TRENDSR-2 (2a-2d), TRENDSR-3 (3a-3c), TRENDSR-4 and TRENDSR-F1, 12 ids in all. 11 were registered at `[commit d0475f6]` on 2026-12-22, after the spec extraction and engine at 63e0564 and before any statistic. H-TRENDSR-F1 was registered later, at `[commit ec48832]` on 2026-12-22: it is forward-only and post hoc, and V11 is frozen at a18d893 (sha256 3017b68c...). Report: `trendsr_2026-12-22.md`. CSVs are in `trendsr_2026-12-22/`: variants_by_segment, annual_returns_pct, asset_class_sharpe, coverage, instrument_pnl_2026_vs_theirs_USDm, position_sign_agreement_2026. The spec is `research/programs/trendsr_spec_2026-12-22.md`. 21 rows: L2692-L2712.

**Economic motivation (as registered):** "Managed-futures trend, carry and skew premia are documented over decades". The claimed results were ~12 %/yr at Sharpe ~1.0 in the 1990-2025 backtest and a 2026 paper Sharpe of 1.78. The registration expected a lower Sharpe on our data (yfinance front-month splices, 46 of 63 markets, 2000+ only, gap-implied carry) and on our costs (~2x theirs). The question was whether the book is still positive `[H-TRENDSR-1 rationale]`. F1 rationale: multi-asset trend is "the best-documented futures premium". The trend sleeve was the only replicating part, but it was chosen post hoc from 13 variants, so the prior was set low `[H-TRENDSR-F1]`.

**Primary hypothesis/hypotheses:** None is marked PRIMARY; H-TRENDSR-1 is the headline.
- **H-TRENDSR-1** (prior 0.5). V0 is the live code ported line by line: U_Y = 39 yfinance futures + 7 cash-index proxies, 'cal' rolls, 1 tick + USD 2.50 per side (both legs on rolls), next-open fills, USD 100m compounding NAV, tau 0.20. H1: daily net mean > 0, excluding T-bill interest. Test: daily log net returns, one-sided NW HAC t, and DSR at N 424. Success: the protocol template, with DSR >= 0.95 in the IS gate.
- **H-TRENDSR-F1** (prior 0.2, forward). H1: on the first-seen daily marks of frozen V11 from 2026-12-23 to 2027-06-22, net Sharpe > 0 with NW t >= 1.5 (lag floor(4(n/100)^(2/9))) AND cost drag <= 1.44 % NAV/yr (1.5x the 0.96 % model drag). Contradicts iff Sharpe < 0 with t <= -1.5. Read once. The IS context row is forced to inconclusive.
- Other inference as registered: paired stationary bootstrap (block 20, 4000 draws) for 1b, 1c and 4; Holm over 2 variants for 2a/2b and over 3 decades for 2c.

**Data and sample:**
- Futures: yfinance '=F' series from 2000-01-01. A 1280-session warm-up means trading starts 2005-01-04. IS 2005-01-04..2026-06-30 (5,552 d); HO 2026-07-01..2026-12-22 (125 d).
- Crypto: Bybit universe-L perps (23), TRX C bars. 1d trades from 2022-11-27, 4h from 2021-02-26.
- ETFs: 40 XTA ETFs from 2000-05-30.
- Their live window: 2026-01-05..12-21 (250 d) `[§4, L2692]`.

**Key numbers:**
- **H-TRENDSR-1, IS:** Sharpe 0.32726 (log 0.27704), ann ret 3.249 %, vol 9.928 %, CAGR 2.793 % (4.593 % incl. T-bill), max DD 23.592 %, skew -0.62, HAC t 1.26389, p 0.10313, DSR 0.041 (SR0 0.65, N 424), PBO over the 13-variant grid 0.226 `[L2692]`.
- **H-TRENDSR-1, HO:** Sharpe -0.0063, HAC t -0.04657, max DD 8.435 % `[L2693]`.
- Decades (IS) `[L2702; §5.1]`:

  | period | Sharpe | t |
  |---|---|---|
  | 2005-09 | 0.230 | 0.39 |
  | 2010-19 | 0.254 | 0.65 |
  | 2020-26H1 | 0.522 | 1.15 |

- V11 trend-only (IS context for F1): Sharpe 0.56631, HAC t 2.36652, p 0.00898, ann ret 7.492 %, vol 13.229 %, max DD 25.872 %, DSR 0.2419 (N 424), cost 0.962 % NAV/yr, selected from 13 variants `[L2712]`. Annual returns: 2008 +42 %, 2014 +32 %, 2022 +18 %, 2026 +12.8 % `[§1]`. HO is not recorded in TRENDSR rows. TRENDX/BOOKX report V11 HO 0.76 / 0.77 `[L3391; bookx T2]`.
- Secondary ids:

  | id | IS | HO | key IS / HO |
  |---|---|---|---|
  | 1b vs long-only vol-target B1 | inconc. | inconc. | 0.327 vs 0.615, diff -0.288, p_neg 0.139 / diff +1.989, p_pos 0.199 `[L2694-95]` |
  | 1c vs 60/40 IVV/IEF | inconc. | inconc. | 0.302 vs 0.627, diff -0.325, p_neg 0.125 / +0.679, p_pos 0.342 `[L2696-97]` |
  | 2a lookbacks x0.5 / x1.5 | inconc. | inconc. | 0.104 (t 0.26) / 0.239 (t 0.86); HO x0.5 0.334 `[L2698-99]` |
  | 2b costs x1.5 / x2 | inconc. | inconc. | 0.264 (t 0.97) / 0.201 (t 0.69); HO x2 -0.123 `[L2700-01]` |
  | 2c each decade > 0 | inconc. | n/a | all three positive, none significant `[L2702]` |
  | 2d tracks their 2026 book | inconc. (pooled) | | Pearson 0.681, Spearman 0.627, weekly 0.48; ours -1.991 %/yr, Sharpe -0.197, t -0.27; theirs Sharpe 1.774 `[L2703]` |
  | 3a perps 1d | inconc. | inconc. | 0.077 (t 0.06, DSR 0.078) / 1.880 (t 1.26, p 0.104); maker 0.110 / 1.900 `[L2704-05]` |
  | 3b perps 4h | inconc. | inconc. | -0.087 (t -0.30, DSR 0.018) / -0.983 `[L2706-07]` |
  | 3c 40 ETFs | inconc. | inconc. | 0.355 (t 1.59, p 0.056, DSR 0.037) / 0.337 (t 0.24) `[L2708-09]` |
  | 4 futures + crypto (K1 equal risk) | inconc. | inconc. | K1 0.405 vs V0 0.730 (diff -0.324, p_neg 0.184); HRP +0.097; ERC +0.037; corr V0/X1 -0.044 / K1 1.310 vs -0.006 (p_pos 0.169); HRP -0.941 `[L2710-11]` |

- Robustness grid, IS Sharpe (t) [DSR] `[§5.3]`:
  - V5 their cost model 0.37 (1.44); V6 next-close fill 0.28; V7 futures only 0.17; V8 raw rolls 0.34; V9 COTX rolls 0.38; V10 no gates 0.38.
  - V11 0.57 (2.37) [0.24]; V12 no carry 0.47 (1.94) [0.14].
  - Benchmarks: B1 0.62 (2.26); B2 0.67 (2002+, t 3.30).
- Carry-only proxy: IS Sharpe -0.40; correlation with their 2026 book 0.06 `[§1, §6]`.

**Verdict per segment:**
- Every registered TRENDSR verdict is inconclusive in IS and HO.
- H-TRENDSR-1 DSR 0.041 at N 424.
- Section-3a: V0 has IS NW p 0.070 (BOOKX calendar-grid statistic), but its HO sign fails, so it is not a candidate `[bookx T2]`. V11 is a 3a candidate in BOOKX: IS t 2.65, p 0.004, HO 0.77 `[L2795; bookx T2]`.
- H-TRENDSR-F1: only the IS context row exists (inconclusive by rule, DSR 0.24 at N 424). The forward read is due after 2027-06-22. No HO row yet.

**Conclusion (report):** "Every registered verdict is inconclusive. Nothing here is a candidate for the desk. The one durable piece is the trend sleeve ... a post-hoc lead (DSR 0.24)" `[§1, §8]`. Their 2026 Sharpe of 1.78 is "a genuine paper result of their pipeline on their data". Its edge does not survive translation to the data we can source; the carry sleeve is "not replicable from yfinance" `[§6]`.

**Strategy backtests:** See partB_backtests.csv.
- V0 rules: EWMAC (16,64)/(32,128)/(64,256) TS + XS 256d z, carry, -skew, VoV; 0.25 each; FDM; inverse-vol sizing to tau 0.20 with g_vol/g_dd gates; 10 % buffer; next-open fill.
- Costs: 1 tick + USD 2.50 per contract per side, both legs on rolls. Realised 1.25 % NAV/yr.
- Gross notional 3.2x NAV (p95 5.0x); turnover 62x NAV/yr; IDM 2.6; FDM 1.81 `[§3, §4, §5.6]`.
- No ES5, hit rate or R per trade is reported. No walk-forward design: the registered fixed spec only. PBO 0.23 over 13 variants.

**Issues:**
- (1) The report gives two numbers for "their live window": §1/§2 say V0 -2.0 %, Sharpe -0.20 (= L2703, n 250, from 2026-01-05). §5.1 and §5.3 say Sharpe -0.12, -1.2 %, 251 days. The window definition differs and the report does not reconcile it.
- (2) The V11 IS HAC t differs across programmes on the same stream (n 5552, Sharpe 0.566): 2.37 at L2712 (TRENDSR) vs 2.68 at L3390 (TRENDX, "trendsr.run.nw_t"; report "2.7") vs 2.65 in BOOKX (calendar-day grid, lag 10).
- (3) DSR N 424 contains the +189 double count flagged by the ledger (I1). That N is conservative, and the bias propagates into F1's IS DSR of 0.24.
- (4) The report's "Sharpe 1.78" for their 2026 book vs 1.77418 at L2703 (rounding / window).
- (5) The report states "20 result rows". There are 21 rows including the F1 context row L2712, which is consistent once F1 is counted separately.

## TRENDX (crypto trend breadth and the 3-slot fill rule; futures per asset class)

**Programme / families / ids / registration / report:** TRENDX. Families TRENDX-1 (1, 1b, 1c), -2, -3, -4, -5 (5, 5b, 5c), -6, -7 (7 + 6 class ids FX/RATES/EQ/ENERGY/METALS/AGS), -8, -9, -11, plus D-TRENDX-N (family TRENDX). That is 20 ids + 1 descriptive. Registered at `[commit 4f75458]` on 2026-12-27, before any TRENDX statistic. Report: `trendx_2026-12-27.md`. 41 rows: L3354-L3394.

**Economic motivation (as registered):**
- Q1: "Trend is documented as broad in crypto; breadth lowers the idiosyncratic noise of a one-bet cluster (cross-coin weekly correlation ~0.34) and removes the hindsight in the six-coin pick." Counter-prior: alts trend worse net of costs, delist after crashes, and the six coins were WS16's best `[H-TRENDX-1]`.
- Q2: "A stronger trend z-score should carry a larger expected move per unit risk ... FC fills slots in an arbitrary symbol order" `[H-TRENDX-5]`.

**Primary hypothesis/hypotheses:**
- **H-TRENDX-1 (PRIMARY Q1, prior 0.2).** H1: Sharpe(B-ALL) - Sharpe(COINS6) > 0. B-ALL = daily spec A on every Bybit USDT perp with 30-day median turnover >= USD 20m, point-in-time and survivorship-safe. COINS6 = the six v1c coins. Both are net of the paper cost model and funding.
  - Test: paired stationary bootstrap (mean block 20 d, 4000 reps, seed 20261227), p = P(diff <= 0); NW (lag 10) t of the daily difference; P-SHIFT and P-RAND6 placebos; DSR N 876.
  - Success: supports iff IS one-sided p < 0.15 AND HO diff > 0 AND P-SHIFT placebo p < 0.15. Contradicts iff IS diff < 0 with p(diff >= 0) < 0.15 AND HO diff < 0.
- **H-TRENDX-5 (PRIMARY Q2, prior 0.15).** H1: Sharpe(SIG, K=3) - Sharpe(FC, K=3) > 0 on DESK10. DESK10 = 4h spec A on 10 coins + spec B on 8, weight 1/3.
  - Test: as above, plus an RND placebo over 200 random orders. Success additionally requires SIG's IS Sharpe above the 85th percentile of RND. Contradicts rule as for H-TRENDX-1.

**Data and sample:**
- Crypto daily: WMS daily klines (registration: 617 perps, 220 delisted; report: 614 perps incl. 220 delisted) spliced with ALTWK 15m after 2026-11-25, and lake TRX C_1d for BTC/ETH. IS 2022-01-01..2026-06-30 (1,642 d); HO 2026-07-01..2026-12-17 (170 d).
- H-TRENDX-2: DCX PIT top-30 at 4h, IS 2025-03-01..2026-06-30 (487 d).
- Futures (V11 per class): IS 2005-01-01..2026-06-30, HO to 2026-12-22.
- Sharpe annualisation: x sqrt(365) for crypto and books, x sqrt(252) for futures `[§1]`.

**Key numbers:**
- **H-TRENDX-1, IS:** B-ALL 0.2637 vs COINS6 0.6548, diff -0.3911, p_ge0 0.05175, 90 % CI [-0.741, +0.002], NW t of diff -1.616. P-SHIFT p 0.315 (placebo mean 0.074, p95 0.697). P-RAND6: COINS6 at the 98th percentile, B-ALL at the 37.5th; random-six mean 0.325 IS. DSR at N876: B-ALL 0.160, COINS6 0.435, TSM8 0.604 (N3868 sensitivity 0.117 / 0.360 / 0.527) `[L3354]`.
- **H-TRENDX-1, HO:** 1.548 vs 1.411, diff +0.1377, p_le0 0.426 `[L3355]`.
- **H-TRENDX-5, IS:** SIG3 0.589 vs FC3 0.922, diff -0.3326, p_ge0 0.1135, NW t -0.959. SIG3 mean R 0.257, 404 trades; RND percentile 31 % `[L3366]`.
- **H-TRENDX-5, HO:** 1.043 vs 1.865, diff -0.8228, p_ge0 0.168 `[L3367]`.
- Secondary ids:

  | id | IS | HO | overall | key IS / HO |
  |---|---|---|---|---|
  | 1b B-ALL > TSM8 | contra. | inconc. | contradicts | 0.26 vs 0.86 / 1.55 vs 1.65 `[L3356-57]` |
  | 1c broad tsmom30 > TSM8 | contra. | inconc. | contradicts | 0.54 vs 0.86 / 1.46 vs 1.65 `[L3358-59]` |
  | 2 4h DCX top-30 > COINS6 | contra. | inconc. | contradicts | 0.215 vs 0.653 / 1.914 vs 2.067 `[L3364-65]` |
  | 3 per-coin binomial | inconc. | inconc. | inconclusive | 5/69 pass, binomial p 0.984; HO mean R of passers -0.374 (6 trades) `[L3362-63]` |
  | 4 WF-gated breadth | inconc. | contra. | inconclusive | -0.082 vs 0.264 / empty book 0.00 `[L3360-61]` |
  | 6 v1c broad block | contra. | inconc. | inconclusive | 0.856 vs 1.014 / 1.346 vs 1.004 `[L3374-75]` |
  | 5b CORR > FC | contra. | inconc. | contradicts | 0.274 vs 0.922 / 1.533 vs 1.865 `[L3368-69]` |
  | 5c LIQ > FC | inconc. | inconc. | inconclusive | 0.822 vs 0.922 / 1.571 vs 1.865 `[L3370-71]` |
  | 9 3 slots > 1 slot | inconc. | inconc. | inconclusive | 0.922 vs 1.016 / 1.865 vs 1.617 `[L3372-73]` |
  | 11 v1c SIG vs FC block | contra. | contra. | contradicts | 0.869 vs 1.256 / 0.752 vs 1.724 `[L3376-77]` |
  | 7 >= 4 of 6 classes pass | inconc. | inconc. | inconclusive | 1 passes; V11 full 0.566, HAC t 2.68 / 0.759 `[L3390-91]` |
  | 7-FX | inconc. | inconc. | inconclusive | -0.012 (p 0.52) / 0.669 `[L3378-79]` |
  | 7-RATES | inconc. | inconc. | inconclusive | 0.113 (p 0.29) / 0.838 `[L3380-81]` |
  | 7-EQ | inconc. | contra. | inconclusive | 0.188 (p 0.18) / -2.362 `[L3382-83]` |
  | 7-ENERGY | inconc. | contra. | inconclusive | 0.174 (p 0.22) / -2.507 `[L3384-85]` |
  | **7-METALS** | supports | inconc. | **supports** | 0.352 (HAC t 1.694, p 0.045) / 1.111 (p 0.217); 3/5 instruments pass, binomial p 0.027 `[L3386-87]` |
  | 7-AGS | supports | inconc. | inconclusive | 0.259 (p 0.126) / -0.445 `[L3388-89]` |
  | 8 V11 + 16 ETFs > V11 | contra. | inconc. | contradicts | 0.457 vs 0.605, NW t 2.29 (book) / 0.418 vs 0.735 `[L3392-93]` |
  | D-TRENDX-N | descriptive | | | `[L3394]` |

- Cost grid (IS): B-ALL x0 0.29, x1 0.26, x4 0.18; COINS6 0.68 / 0.65 / 0.58. There is no break-even cost multiplier k* `[§2]`.
- Slots: contention 98-99 % of closes, idle < 0.2 %. FC3 sits at the 96.5th RND percentile (RND mean 0.65, sd 0.17) `[§4]`.

**Verdict per segment:**
- H-TRENDX-1: IS segment row "contradicts", HO inconclusive, hypothesis **inconclusive**. 3a tier: no (HO diff +, but placebo fails).
- H-TRENDX-5: IS contradicts, HO inconclusive, hypothesis **contradicts**.
- Only 3a pass: H-TRENDX-7-METALS (per-class tier).
- DSR at N 876: COINS6 0.43, TSM8 0.60, B-ALL 0.16, FC3 0.55, SIG3 0.28 `[§7]`.
- Strict 5 % rule: inconclusive for every id `[§1]`.

**Conclusion (report):** "A broader universe does not beat the current coin lists. The trend edge in crypto sits in a few large coins." "Keep first-come"; keep 3 slots. Metals is "the one per-asset-class section-3a candidate". No forward read is registered `[summary; Recommendation]`.

**Strategy backtests:**
- Rules: spec A = trend_zoo ensemble (21 variants); spec B = tsmom_30d. Entry |s| >= 0.30 at the close, next-open fill; stop 4.0 sigma_risk; exit when s x side <= 0. Fixed risk per trade; book weight 1/N.
- Costs: maker 2.0 bp + 1.3 bp peg slip at entry; taker 5.5 bp + max(2 bp, half-spread) at exit; funding charged. Stress: stop slip tiers and costs x1.5 `[TRENDX.yaml header]`.
- Books with IS / HO Sharpe, IS max DD (R) and trades `[§2, §4]`:

  | book | IS Sharpe | HO Sharpe | IS max DD (R) | IS trades | other |
  |---|---|---|---|---|---|
  | B-ALL | 0.26 | 1.55 | 5.9 | 2,423 | |
  | COINS6 | 0.65 | 1.41 | 6.3 | 317 | |
  | TSM8 | 0.86 | 1.65 | 5.7 | 580 | |
  | FC3 | 0.92 | 1.87 | 16.2 (family R) | | 91 entries/yr; mean R 0.39 IS / 0.89 HO |
  | SIG3 | 0.59 | 1.04 | 28.2 | | |
  | CORR3 | 0.27 | 1.53 | | | |
  | LIQ3 | 0.82 | 1.57 | | | |
  | FC1 | 1.02 | 1.62 | 17.7 | | |
  | unconstrained K=10 | 0.85 | 1.45 | | | |

- Futures class books: see the secondary table above.
- Section-3a book effects: H-TRENDX-6 IS -0.16 / HO +0.34; H-TRENDX-11 IS -0.39 / HO -0.97 (both on v1c composites); H-TRENDX-8 -0.15 IS.

**Issues:**
- (1) Universe count: registration says 617 perps (220 delisted); report says 614 (220 delisted). No explanation is given for the 3-perp difference.
- (2) Segment-row labels differ from hypothesis verdicts in several rows. Example: H-TRENDX-7-AGS IS row = "supports" but the hypothesis is inconclusive (HO negative); H-TRENDX-1 IS row = "contradicts" vs hypothesis inconclusive. This is by rule, but anyone reading only segment labels will misread them.
- (3) V11 HAC t of 2.68 at L3390 vs 2.37 at L2712 on the identical series (see TRENDSR).
- (4) N 876 counts VOLTF as 210, while the ledger says 840 (I6). It also includes TSX/TSX2 64, which the ledger puts in RV (I8), and VOLMON 33. It omits XVB, BOOKX and MODX-4 (I2), and it inherits the +189 double count (I1). The ledger component for TRENDX is k 37, consistent.
- (5) The HO is 170 days in one regime (BTC -45 %), as the report itself flags.

## BOOKX (section-3a book of candidate streams; incl. C0..C11 screens, F1/F1-P and F2)

**Programme / families / ids / registration / report:**
- Families and ids: BOOKX-C (C0..C11, 12 ids), BOOKX-1 (1, 1b, 1c), BOOKX-2 (2, 2b, 2c), BOOKX-3 (3, 3b, 3c), BOOKX-F1, BOOKX-F2. That is 23 ids. D-BOOKX-1 exists only as a diagnostic comment, not a registry id.
- Registrations:
  - `[commit 509a68d]` 2026-12-22: block BOOKX, universe U = 323 streams (streams.parquet sha256 54d7badb...), C0..C10, 1/2/3, F1; N_BOOKX 72.
  - `[commit 0300e71]` 2026-12-22: addendum b, POST HOC (after the screen, before any book). U' = U minus PORT|ext_carry, giving 322 streams; 1b/2b/3b; N 144.
  - `[commit c5755b1]` 2026-12-22: addendum c, POST HOC at the coordinator's request, after the U/U' books were seen. U'' = U' + 7 XVB streams; C11, 1c/2c/3c; N 216; screening 330.
  - `[commit fd997be]` 2026-12-22: H-BOOKX-F2, plus the dated clarification of F1 as F1-P.
- Report: `bookx_2026-12-22.md`. 63 rows: L2795-L2857.

**Economic motivation (as registered):** "3a: weak, low-correlation streams are what diversified books are built from; the selection procedure is what must be tested out of sample, and the controls show whether selection on noise alone manufactures Sharpe" `[H-BOOKX-1 rationale]`. The C-screens ask whether per-asset or per-class streams are being discarded by looking only at pooled results. For example, "Trend / carry premia differ by class" `[BOOKX.yaml C1]`.

**Primary hypothesis/hypotheses:** PRIMARY = H-BOOKX-1. Its primary configuration is ERF-VT (equal risk per family, book vol-targeted to 10 %), rule R15 (p < 0.15), annual reselection, universe ALL (prior 0.35). After the addenda, 1b on U' is the report's headline, shown in bold.
- H1, three conditions: walk-forward OOS 2021-01-01..2026-06-30 Sharpe > 0 with one-sided HAC p < 0.15; Sharpe above the walk-forward best single stream; Sharpe above the 85th percentile of both control nulls (C1 block bootstrap of demeaned streams, C2 random sign per quarter; 200 reps each).
- Inference: stream statistic = one-sided NW t (lag 10) of the raw daily net mean; book DSR "at N 72" as registered.
- Success: IS supports iff all three hold; contradicts iff OOS Sharpe <= 0. HO supports iff Sharpe > 0 with p < 0.15; contradicts iff Sharpe < 0 with p(> 0) > 0.85.
- Forward reads:
  - **F1** (prior 0.3): frozen 65-stream book, marks 2026-12-23..2027-06-22. Supports iff Sharpe > 0, NW t >= 1.04 AND >= 70 % of the risk budget is marked.
  - **F2** (prior 0.3): quarterly-reselected HRP on the 46 producible streams. Same t bar. The report says the recipe was chosen after seeing the grid.

**Data and sample:**
- 323 persisted daily net streams from 22 families: 90 pooled, 63 class, 170 asset. With XVB, 330.
- Calendar-day grid; covariances use weekly sums; each stream is vol-scaled ex ante to 10 %.
- Walk-forward OOS ("IS" rows, labelled llm_in_sample by date) 2021-01-01..2026-06-30 (T 2007 d). HO 2026-07-01..2026-12-22 (175 d).

**Key numbers:**
- **H-BOOKX-1 (U), IS:** WF Sharpe 0.7845, NW t 1.419, p 0.078, CAGR 8.13 %, max DD -30.8 %. Best single 2.776. Nulls: C1 p85 0.525 (p 0.085), C2 p85 0.826 (p 0.17). DSR 0.053 at N 216. Grid best MVLW|R05|Q|ALL 2.64 `[L2831]`.
- **H-BOOKX-1 (U), HO:** 0.256, t 0.13 `[L2832]`.
- **H-BOOKX-1b (U'), IS:** 0.397, t 0.783, p 0.217, CAGR 3.76 %, vol 10.76 %, max DD -29.3 %, worst month -7.2 %.
  - Per year: 2021 +0.24, 2022 -1.99, 2023 +1.66, 2024 +2.70, 2025 -0.96, 2026H1 +1.31.
  - Best single 1.815; book minus best -1.418 (p_le0 0.97).
  - C1 p85 0.532 (p 0.20); C2 p85 0.726 (p 0.31).
  - DSR 0.0057 (SR0 1.486, N 216, kurtosis 18.1).
  - Grid: 72 configs, median 0.927, all > 0; best HRP|R15|Q|P 1.783 (DSR 0.760) `[L2840]`.
- **H-BOOKX-1b, HO:** 0.382, t 0.189 `[L2841]`.
- **H-BOOKX-1c (U''):** IS 0.410, t 0.81, p 0.209; C1 p 0.195, C2 p 0.295; DSR 0.0061. HO 0.760, t 0.39 `[L2849-50]`.
- H-BOOKX-2 / 2b / 2c (R15 vs R05):
  - IS diff -0.698 / -0.601 / -0.605 (p_le0 0.987 / 0.971 / 0.975), contradicts. HO diff -0.275 / -0.307 / -0.397, inconclusive.
  - Max DD R15 -0.308 vs R05 -0.283 (U); raw ER vol 3.1 % vs 3.8 % `[L2834-35, L2843-44, L2852-53]`.
- H-BOOKX-3 / 3b / 3c (ALL vs pooled-only P):
  - IS diff -0.225 / -0.250 / -0.237 (p_le0 0.77 / 0.78 / 0.76), inconclusive.
  - P book 1.010 (U) / 0.647 (U'); per-asset-only book 0.027.
  - HO diff -0.343 / -0.298 / +0.080 `[L2837-38, L2846-47, L2855-56]`.
- C screens (IS k pass of n, binomial p; HO same sign) `[T1; L2795-L2830]`:

  | id | scope | IS pass | binomial p | HO same sign | verdict IS / HO |
  |---|---|---|---|---|---|
  | C0 | pooled | 19/90 | 0.074 | 10/12 | supports / supports |
  | C1 | futures classes | 3/7 | 0.074 | 1/3 | supports / inconc. |
  | C2 | futures instruments | 13/46 | 0.015 | 7/13 | supports / inconc. |
  | C3 | ETF classes | 3/7 | 0.074 | 1/3 | supports / inconc. |
  | C4 | XTA ETFs | 5/40 | 0.737 | | inconc. / inconc. |
  | C5 | CFDs | 0/11 | | | contradicts / inconc. |
  | C6 | XTA crypto | 9/23 | 0.004 | 6/9 | supports / inconc. |
  | C7 | WS16 spec A per coin | 7/23 | 0.046 | 5/7 | supports / inconc. |
  | C8 | OPTX cells | 7/26 | 0.083 | 7/7, HO binomial 0.0078 | supports / supports |
  | C9 | COTX classes | 0/49 | | | contradicts / inconc. |
  | C10 | VOLX | 0/1 | | | contradicts / inconc. |
  | C11 | XVB (post hoc) | 5/7 | 0.001 | 2/2 | supports / inconc. |

- Leave-one-family-out on U' (delta Sharpe) `[T4-Ub]`:
  - Positive: FUNDX +0.21, XTA-CRYPTO +0.16, WS16 +0.14, OPTX-TREND +0.08, TRB +0.08, TRENDSR-FUT +0.07.
  - Negative: COTX -0.44 (book 0.84 without it), TRENDSR-CRYPTO -0.08, OPTX-SHORTVOL -0.04.
  - CARRY: 0.00 on Sharpe, but max DD -29 % -> -17 % without it.
- Correlations: average pairwise family 0.08; -0.01 in the 32 worst-decile weeks. Static full-sample book (optimistic): IS 2.23 (t 4.05), HO 1.02 `[T5]`.

**Verdict per segment:**
- H-BOOKX-1 / 1b / 1c: IS inconclusive / HO inconclusive.
- 2-family: IS contradicts / HO inconclusive.
- 3-family: inconclusive / inconclusive.
- Book DSR at N 216: 0.053 (1), 0.0057 (1b), 0.0061 (1c).
- 3a candidates named (cell = IS p < 0.15 and HO same sign) `[T2; "Per-asset" section]`:
  - V11 (t 2.65, HO 0.77).
  - Futures instruments HG, HSI, ZN, UB, SI, SXF, 6B and class Metals.
  - ETF class rates, E1, DBC, GLD.
  - Crypto spec A BTC/ETH/AVAX/SOL/ENA/SUI, TRB HRP/ERC 4h, RVX, VOLTF.
  - OPTX T4/P4 cells; XVB QQQ 1h.
- F1 / F1-P / F2: no rows; read after 2027-06-22.

**Conclusion (report):** "Point (1) is right": per-asset trend passes 3a more often than chance. "Point (2) is not supported by an honest test": the pre-declared walk-forward book had Sharpe 0.40, below the best single stream and inside what noise selection produces. "Most of the apparent book Sharpe is selection with hindsight" `[summary]`.

**Strategy backtests:** See partB_backtests.csv (1b primary, 1, 1c, best grid config, static book).
- Allocators: ERF-VT; ER; HRP (156 weeks); MVLW (Ledoit-Wolf, mean shrunk by half, cap 25 %).
- Rules: R15 / R15s / R05.
- Walk-forward: annual or quarterly reselection on past data only; eligibility >= 1 yr history, alive, >= 20 bookings.
- Costs: each stream's own costs. Vol-scaling turnover is not costed (flagged).
- Kurtosis of the primary book 18 `[Method; Mistakes]`.

**Issues:**
- (1) H-BOOKX-1 registered "book DSR at N 72" (509a68d), but every recorded DSR uses N 216, reached only after addenda b and c. This is conservative, but it is not as registered.
- (2) Addenda b and c are post hoc (c was registered after the U/U' books were seen). The headline 1b exists because the registered U contained an unrealistic-cost stream (PORT|ext_carry, IS Sharpe 6.29).
- (3) F1 as registered cannot meet its 70 % coverage condition: the producible streams are 43.75 % of the risk budget. F1-P (fd997be) is a post-registration operational redefinition.
- (4) C-family binomials assume independent cells, while crypto streams correlate 0.7-0.97 (report-flagged).
- (5) The ledger dates the BOOKX k 216 component at 509a68d, though 216 was reached at c5755b1.
- (6) The streams inherit the parents' own selection (V11 is 1 of 13), so the walk-forward is OOS only for BOOKX selection.

## METALS (futures metals trend as a sleeve and as a Book v1c add-on)

**Programme / families / ids / registration / report:** METALS, family label METALS. 10 hypotheses (H-METALS-1, 2, 3, 3b, 4, 5, 6, 7, 8, 9) + 5 descriptive (D-METALS-1..4, D-METALS-R). Registered at `[commit 2c6351b]` on 2026-12-27, before any METALS statistic. Report: `metals_2026-12-27.md`. 30 rows: L3556-L3585.

**Economic motivation (as registered):**
- TRENDX found metals to be the only futures class passing per class (0.35, HAC p 0.045, HO 1.11), with class books correlating 0.00-0.25. Section 3a judges a per-class candidate by its marginal walk-forward contribution to the book.
- Payer: "hedging pressure / slow commodity information" `[H-METALS-1]`. H-METALS-8: hedgers selling into rallies fund trend. H-METALS-9: slow diffusion of supply/inventory information.

**Primary hypothesis/hypotheses:** **H-METALS-1 (PRIMARY, prior 0.05).**
- H1: Book v1c with a fourth METALS cluster (MET-SA = the V11 engine on GC/SI/HG/PL/PA, nothing re-fitted, walk-forward gate "mean > 0 and NW p < 0.15 on past data", equal total risk through the frozen v1c compose, K = 4) has a higher Sharpe than v1c.
- Test: paired stationary bootstrap (mean block 20 d, 4000 reps, seed 20261227), joint 90 % interval, NW t of the daily difference. BH q 0.10 over the family; DSR N 892.
- Success (3a rule): supports iff IS diff > 0 with p(diff <= 0) < 0.15 AND HO diff > 0; contradicts iff IS diff < 0 with p(diff >= 0) < 0.15 AND HO diff < 0.
- Stated power: MDE ~0.48 Sharpe; "expected Delta ~0".

**Data and sample:**
- Cached yfinance continuous futures: GC/SI/HG from 2000-08, PL/PA from 2000-01, all to 2026-12-22. CFTC disaggregated COT for GC/SI/HG/PL from 2006-06. Bybit XAU/XAG perps and funding from 2026-03-09.
- Books: IS 2021-01-01..2026-06-30 (2007 d), HO 2026-07-01..2026-12-22 (175 d).
- Futures-only: IS 2006-01-01..2026-06-30. Stand-alone: IS 2005-01-01..2026-06-30.

**Key numbers:**
- **H-METALS-1:** IS A4-WF 1.0868 vs v1c 1.3958, Delta -0.309, p(>0) 0.918 (p_ge0 0.082), 90 % [-0.68, +0.06]. HO 1.4005 vs 1.4274, Delta -0.027 (90 % -1.24..+1.41) `[L3556-57; §3]`.
- Exposures: crypto 1.22 -> 1.03, V11 0.70 -> 0.52, metals 0.58 `[§3]`.
- Secondary ids:

  | id | IS | HO | verdict | key IS / HO |
  |---|---|---|---|---|
  | 2 ES5 lower with A4 | contra. | contra. | contradicts | 129.3 vs 117.6 bp / 163.0 vs 119.5 bp `[L3558-59]` |
  | 3 RW50 tilt | contra. | inconc. | inconclusive | 1.163 vs 1.396 (p(>0) 0.89) / 1.692 vs 1.427 `[L3560-61]` |
  | 3b RW50 ES5 | inconc. | inconc. | inconclusive | 117.0 vs 117.6 / 133.3 vs 119.5 `[L3562-63]` |
  | 4 futures-only FB2 vs FB1 (2006-) | inconc. | inconc. | inconclusive | 0.728 vs 0.732 (90 % -0.21..+0.20) / 0.48 vs 0.07 `[L3564-65]` |
  | 5 MET-SA > 0 and sub-periods | supports | inconc. | supports | 0.352 (HAC t 1.694, p 0.045); sub-periods 0.83 / 0.31 / 0.07 / 0.21 / 1.111 (p 0.217) `[L3566, L3569]` |
  | 6 leave-one-out | supports | inconc. | supports | LOO IS 0.25-0.40 (GC 0.252, SI 0.263, HG 0.402) / 0.37-1.43 `[L3567, L3570]` |
  | 7 shifted placebo | inconc. | inconc. | inconclusive | p 0.18 (p95 0.470); random-sign p 0.035 / HO placebo median -0.195 `[L3568, L3571]` |
  | 8 hedger flow | inconc. | supports | inconclusive | b +0.0126 (t 0.31, n 4044, 836 clusters) / b +0.663 (t 2.05, n 96, 19 clusters) `[L3572-73]` |
  | 9 TSMOM slope | supports | supports | supports | b +0.0585 (t 1.44, p 0.075, 329 clusters) / b +0.484 (t 2.16, 5 clusters) `[L3574-75]` |
  | D-1..4, R | descriptive | | | `[L3576-85]` |

- BH q 0.10 adjusted p: H-1 0.995, H-2 0.995, H-3 0.995, H-3b 0.83, H-4 0.83, H-7 0.72, H-8 0.83, H-9 0.60. None rejected `[§1; L3580]`.
- DSR of MET-SA at N 892: 0.41 (TRENDX class-book variance, SR0 0.40); 0.73 with own variants; 0.85 at N 16. A4-WF book 0.95 / 0.94, but the report notes this reflects the v1c base, not the increment `[§6; L3578]`.
- D-METALS-2 (v1c worst-decile weeks, n 29): metals -0.67 %/week (t -2.4), positive 31 %. Weekly correlations: crypto -0.05, futures sleeve 0.30 `[§4]`.

**Verdict per segment:**
- H-METALS-1: IS contradicts / HO inconclusive, hypothesis **contradicts**. No 3a pass for the add-on; k*_book = 0.
- MET-SA stand-alone is a documented per-class 3a candidate (H-5, H-6 support); its IS figure replicates H-TRENDX-7-METALS.
- Strict rule: "not supported" for every Sharpe id.

**Conclusion (report):** "Metals trend is real but weak on its own, and it does not improve Book v1c." D-METALS-R: "no change, no forward read (charter 9)". Keep metals inside V11 `[summary; L3580]`.

**Strategy backtests:**
- MET-SA: V11 rules on 5 metals. Cost grid IS Sharpe: x0 0.39, x1 0.35, x2 0.32, x4 0.25, x8 0.11, x16 -0.16, x32 -0.68, so k* 11.3. Drag 0.40 % NAV/yr; turnover ~11.6x gross notional/yr; mean gross leverage 0.69 `[§2]`.
- Per year, worst: 2012 -1.94, 2022 -1.23, 2023 -1.21 `[§2]`.
- Books (IS / HO Sharpe, ES5 IS / HO bp, max DD IS) `[§3]`:

  | book | IS / HO Sharpe | ES5 IS / HO (bp) | max DD IS |
  |---|---|---|---|
  | v1c base | 1.396 / 1.427 | 117.6 / 119.5 | 9.0 % |
  | A4-WF | 1.087 / 1.400 | 129.3 / 163.0 | 11.1 % |
  | A4-ATTR-WF | 1.012 / 1.532 | | 12.8 % |
  | RW50-WF | 1.163 / 1.692 | 117.0 / 133.3 | 10.7 % |
  | RW25-WF | 1.289 / 1.583 | | 9.7 % |

- Walk-forward gate on MET-SA: off 2006-07, on every year 2008-2026.

**Issues:**
- (1) H-METALS-9's HO "supports" rests on 5 period clusters (report-flagged). H-METALS-8 HO "supports" on 19 clusters gives an inconclusive overall verdict.
- (2) DSR N 892 = TRENDX 876 + 16, which inherits ledger I1 (+189 double count) and I2. The ledger METALS component is k 16, consistent.
- (3) The H-METALS-5 stand-alone Sharpe is a disclosed replication of H-TRENDX-7-METALS, not new evidence.
- (4) The base book depends on frozen Book v1c (covered elsewhere).

## COTX (CFTC positioning as a futures signal; incl. COTX-F and COTX-F2)

**Programme / families / ids / registration / report:**
- Families and ids: COTX-1..9 (9 ids), COTX-F (1), COTX-F2 (F2a-F2d, 4). That is 14 ids.
- Registrations: `[commit b31d335]` 2026-12-22 for H-COTX-1..9 and F, before any statistic, with N_COTX = 250 fixed. `[commit dac423f]` 2026-12-22 for COTX-F2: POST HOC after the IS/WF/HO results, forward-only, prior 0.1 each, N 254.
- Report: `cotx_2026-12-22.md`. CSVs in `cotx_2026-12-22/`: books_summary, pairs_summary, prob_summary, instrument_slopes, class_map, cum_*, trades_*.
- 19 rows: L2570-L2588. F and F2 have none.

**Economic motivation (as registered):**
- H-COTX-1: Bessembinder 1992 and de Roon-Nijman-Veld 2000. Hedgers pay speculators an insurance premium, so speculator net-long goes with higher expected returns (follow).
- H-COTX-2: Kang-Rouwenhorst-Tang 2020 liquidity premium (fade changes).
- H-COTX-3: practitioner COT-index extremes / MOP 2012 (contrarian).
- H-COTX-5: the user's question "fixed effect or a long, instrument-specific effect".
- H-COTX-7: cross-positioning on log(Pa/Pb).
- H-COTX-8/9: positioning may move tails more than the mean; macro-state dependence.

**Primary hypothesis/hypotheses:** No block-level primary is marked. The registration marks the PRIMARY rule book inside **H-COTX-6** (prior 0.2): the walk-forward sign-learned LEARNED book at h = 21 and h = 5.
- Rule: side = sign(b_class,h) x sign(L) when |L| > 1.5, with b estimated strictly before the trade (expanding, purged, refit each January).
- Test: trade-level mean R with a block bootstrap over report dates (10-report blocks); HAC t of the daily vol-targeted book; DSR N 250; CSCV PBO over the 27 grid books + 2 primary.
- Success (IS): supports iff WF mean R > 0 with one-sided p < 0.05 AND full-IS daily HAC t > 0 AND DSR >= 0.95 AND PBO < 0.5 AND mean > 0 at S-1.5x and S-fri. Contradicts iff WF mean < 0 with p < 0.05. Grid books use Holm over 27. HO per D7a.
- Headline relationship id **H-COTX-1** (prior 0.3): pooled FE slope of y_h on L > 0 at h 10/21, Driscoll-Kraay. Supports iff Holm p < 0.05 over 4 horizons with the same sign in OLS/Huber/LAD.

**Data and sample:**
- CFTC COT: disaggregated + TFF from 2006-06; legacy from 1986/2000.
- yfinance continuous front futures from 2000: 28 instruments in 7 classes. Cocoa was dropped; DX-Y.NYB spot was used for DX.
- Entry at the first close after the Friday 15:30 ET release; 3 shutdown windows excluded (31 weeks).
- IS: entries < 2026-07-01 with the window ending before then. Book IS 2007-06..2026-06; WF test years 2016..2026H1 (refit each January). HO from 2026-07-01: ~20-24 weekly reports, ~670 rows `[§2]`.

**Key numbers:**
- Pooled L slope (sd per sd, DK t) `[§3; L2570]`:

  | horizon | slope | DK t |
  |---|---|---|
  | 3d | +0.009 | 1.2 |
  | 5d | +0.002 | 0.3 |
  | 10d | +0.005 | 0.5 |
  | 21d | +0.012 | 0.8 (Huber 1.5, LAD 0.7) |

  - n 26,148, T 963. WF 21d -0.020 (t -1.2).
  - HO 21d DK -0.083; per-date (FMB) tests p > 0.15 `[L2571]`.
- **H-COTX-6 LEARNED-h21:** IS mean R -0.0986 (5,030 trades, 872 dates, hit 0.459). WF -0.1090 (2,893 trades, p_neg < 0.001, 95 % CI [-0.179, -0.041]). Daily IS Sharpe -0.712, HAC t -3.196. DSR 6.1e-09 (N 250). HO per-date mean +0.131 (t 0.52, T 20); trade-level +0.249 (p_pos 0.085) `[L2581-82; books_summary.csv]`.
- **H-COTX-6 LEARNED-h5:** IS -0.0569. WF -0.0648 (p_neg 0.0025). Daily IS Sharpe -0.721, HAC t -3.08. HO per-date -0.004 (t -0.04) `[L2581-82]`.
- Grid: no grid book passes Holm. PBO 0.886 (27 books), 0.843 with LEARNED `[L2581]`.
- Secondary ids:

  | id | IS | HO | key |
  |---|---|---|---|
  | 2 D1/D4 reversal | inconc. | inconc. | D4 5d -0.009 (t -1.1); Friday-close entry t -2.0 at 3d, not tradable `[L2572-73]` |
  | 3 COT-index extremes | inconc. | inconc. | 21d +0.024 (t 0.7); HO DK t -2.75 at 10d, per-date p 0.08 `[L2574-75]` |
  | 4 hedgers add information | **contra.** | inconc. | partial abs t < 1 at h 10/21 `[L2576-77]` |
  | 5 heterogeneity | **contra.** | inconc. | Swamy / delta p 0.15-0.63; intercept FE chi2 52.7/27 df, p 0.002 `[L2578, L2580]` |
  | 5 persistence (pooled row) | inconc. | | legacy L 21d: 2000-05 +0.032, 2006-15 +0.026, 2016-26H1 -0.004; Wald p 0.37 `[L2579]` |
  | 7 cross-positioning RV | **contra.** | inconc. | 4/96 cells raw p < 0.05, binomial p 0.713, none Holm; ES/NQ 21d book WF +0.21 R (p 0.011), DSR 0.70, HO -0.26 R `[L2583-84; §5]` |
  | 8 probabilistic vs climatology | **contra.** | inconc. | ordered logit RPS skill 5d -0.07 % (DM t -1.78), 21d -0.19 % (t -2.72); QR pinball 5d t -2.50 `[L2585-86; §6]` |
  | 9 macro + positioning PCA | inconc. | inconc. | OWN+M+P+INT vs OWN WF t -0.49 / +0.75 (5d ologit / QR), 21d ologit t -1.50; macro-only QR 5d skill +0.19 %, t 1.36 `[L2587-88]` |
  | F, F2a-d | no rows | | F: nothing passed; F2 read at 52 new reports |

**Verdict per segment:**
- H-COTX-6: IS **contradicts** / HO inconclusive.
- H-COTX-1: inconclusive / inconclusive.
- Contradicts in IS: 4, 5 (heterogeneity), 6, 7, 8. Everything else is inconclusive. No HO verdict other than inconclusive.
- No 3a tier (BOOKX C9: 0 of 49 COTX class streams pass).
- DSR at N 250 is about 0 for every book (books_summary dsr <= 0.003).

**Conclusion (report):** "Short version: no. Stretched CFTC positioning ... does not tell you where to buy or sell". The only real effects are instrument drift (fixed effects) and own-spread mean reversion, both outside the positioning hypotheses `[§1, §8]`.

**Strategy backtests:**
- Costs: 1 tick + USD 2.50 per side per contract, plus rolls; S-1.5x as a sensitivity. Notional USD 10M.
- Sleeves at 10 % vol while active, equal across instruments. Realised vol ~1 %/yr.
- Per trade P&L in R = sigma_e sqrt(h).
- Books (mean R IS / WF / HO; Sharpe IS; trades) `[§5; books_summary.csv]`:

  | book | trades | mean R IS | mean R WF | mean R HO | Sharpe IS |
  |---|---|---|---|---|---|
  | FADE-1.5-h21 | 5,636 | -0.032 | +0.042 | +0.173 | -0.24 |
  | FOLLOW-1.5-h21 | 5,636 | -0.001 | -0.074 | -0.208 | +0.01 |
  | FADE-1.5-h5 | 5,649 | -0.033 | +0.002 | +0.048 | -0.45 |
  | FOLLOW-1.5-h5 | 5,649 | -0.020 | -0.053 | -0.102 | -0.24 |
  | CHANGE-fade-h5 | 3,160 | -0.012 | -0.011 | +0.088 | -0.13 |
  | LEARNED-h21 | | -0.099 | -0.109 | | -0.71 |
  | LEARNED-h5 | | -0.057 | -0.065 | | -0.72 |

- Cumulative return 2007-06..2026-06: FADE-1.5-h21 -4.1 %, FOLLOW +0.2 %, FADE-h5 -10.0 %.
- Pair book ES/NQ 21d: WF +0.21 R (p 0.011), DSR 0.70, HO -0.26 R. It was short log(ES/NQ) on all 483 WF trades, i.e. it earned the drift `[§7]`.

**Issues:**
- (1) N_COTX 250 is declared, while the report says ~600 cells were actually evaluated. The report argues this is harmless because nothing passes before deflation.
- (2) HO trade-level bootstrap p-values in books_summary.csv are anti-conservative. Example: FADE-1.5-h21 HO p_pos 0.0025, while the per-date test is used for verdicts (report-flagged).
- (3) The HO Driscoll-Kraay over-rejection was caught before recording (DK t -2.75 vs per-date p 0.08).
- (4) The ledger places COTX in EXTERNAL, not TREND, even though the H-COTX-6 rule books are directional futures strategies. COTX-F and F2 ids are outside the COTX component's covers regex ('COTX-\d'), so they count as ids once tested.
- (5) There are two price-series deviations found after registration (CC=F dropped; DX-Y.NYB used), both disclosed.
- (6) LEARNED HO: the trade-level mean +0.249 R and the per-date mean +0.131 R are both reported; the report table uses +0.13 per date.

## GATEX + DESK-FG (decision-session gates; desk funding guard)

**Programme / families / ids / registration / report:**
- GATEX (family GATEX): H-GATEX-1..9. Registered at `[commit 1e9274b]` on 2026-12-26, before any GATEX statistic. The header says "Trial count: 9 ids; BH within the family".
- GATEX-F (family GATEX-F): H-GATEX-10, -11. Registered at `[commit d795f5c]` on 2026-12-26, before the code change. It refers to GATEX results commit 3554ae4.
- DESK-FG (family DESK-FG): H-DESK-FG1. Registered at `[commit a5e5e39]` on 2026-12-26, before any forward day.
- 12 ids in all. Report: `gatex_2026-12-26.md`. 10 rows: L3209-L3218. H-GATEX-9..11 and H-DESK-FG1 have no rows.

**Economic motivation (as registered):**
- "The gates were adopted to remove losing entries; the 2026-12-26 desk read suggests the opposite before 2026-12-11, post hoc and not time-controlled" `[H-GATEX-1]`.
- R-PX-9: weekend moves carry no information `[H-GATEX-2]`. R-PX-2: never fade a >= 2 sigma hourly deviation `[H-GATEX-6]`.
- DESK-FG: "Negative funding means the crowd is already short and paying; squeeze risk is highest there" `[H-DESK-FG1]`.

**Primary hypothesis/hypotheses:** None is marked PRIMARY ("primary" in the block refers only to resolving open episodes marked to market). The headline ids are H-GATEX-1 (pooled), -2 (R-PX-9 forward) and -7 (R-PX-9 replay).
- Estimator: week-FE difference of mean R (gated minus clean episodes; arms deduplicated per symbol + side). Day-clustered bootstrap (2,000 draws, seed 20261226), p_one = share >= 0. Within-week label-permutation placebo (1,000). BH q 0.05 over the family's primary p_one. Minimum 10 gated + 10 clean episodes in weeks holding both arms.
- Success: supports iff effect < 0 with BH p_one < 0.05; contradicts iff effect > 0 with BH p_opp < 0.05.
- H-GATEX-7/8 additionally require HO p_one < 0.05.
- H-DESK-FG1 (prior 0.4): mean R of guard-skipped short episodes < mean R of taken short episodes. Supports if the 95 % day-clustered CI of (skipped - taken) is entirely < 0. Read at >= 30 episodes per arm or on 2027-03-31.
- H-GATEX-10 (0.35): tsmom30 weekend minus weekday entries >= 0. H-GATEX-11 (0.4): zoo_ew/bookv1 weekend minus weekday < 0. Read at >= 30 weekend episodes or on 2027-06-30.

**Data and sample:**
- Forward: 2,164 non-test candidates, 2026-11-07..2026-12-26 12:10 UTC, all HO; 2,163 shorts and 1 long.
- Block reasons: PX9 714, FAM 225, NER 93, HELD 53, PX2 41, clean 1,288.
- Replay: trend_sleeves.walk, spec A + spec B on 8 session perps, entries 2022-01-03..2026-12-22, 1,682 trades. IS < 2026-07-01 `[report "Data and method"]`.

**Key numbers:**

| id | segment | gated / clean (in FE weeks) | raw diff R | week-FE effect R [95 % CI] | p_one | placebo p | row |
|---|---|---|---|---|---|---|---|
| 1 pooled | HO | 40/30 (28/26, 5 wk) | +0.681 | +0.111 [-2.00, +2.46] | 0.532 | 0.59 | L3209 |
| 2 PX9 | HO | 39/30 (27/30, 6 wk) | +0.677 | +0.073 [-2.42, +2.52] | 0.414 | 0.57 | L3210 |
| 3 FAM | HO | 8/30 (8/3, 1 wk) | +1.506 | +1.698 (degenerate) | 1.0 | 0.96 | L3211 |
| 4 NER | HO | 13/30 (13/14, 3 wk) | +1.123 | +0.482 [-3.66, +3.76] | 0.516 | 0.83 | L3212 |
| 5 HELD | HO | 4/30 (4/14) | +1.345 | +1.045 [-2.02, +3.67] | 0.820 | 0.94 | L3213 |
| 6 PX2 | HO | 11/30 (3/11, 2 wk) | -1.027 | -0.258 [-0.73, -0.005] | 0.015 (below minimum) | 0.19 | L3214 |
| 7 PX9 replay | IS | 391/841 (360/669, 133 wk) | +0.071 | +0.418 [-0.16, +1.15] | 0.912 (p_opp 0.0885) | 0.95 | L3215 |
| 7 PX9 replay | HO | 32/65 (28/47, 10 wk) | +0.244 | +0.324 [-0.99, +2.36] | 0.674 | 0.75 | L3216 |
| 8 PX2 replay | IS | 2/1,048 | -0.075 | n/a | | | L3217 |
| 8 PX2 replay | HO | 0/85 | n/a | n/a | | | L3218 |

- BH-adjusted p (helps / hurts): H-1 0.71 / 0.59, H-2 0.71 / 0.59, H-4 0.71 / 0.59, H-7 0.91 / 0.35 `[verdict table]`.
- Descriptive, unregistered per-sleeve PX9 replay split: zoo_ew weekend -0.42 R [-0.92, +0.09] (placebo 0.009); tsmom_30d +1.28 R [+0.25, +2.65] `[R-PX-9 note]`.

**Verdict per segment:**
- All 10 rows are inconclusive.
- H-GATEX-3, -5, -6 and -8 fall under "insufficient data".
- 3a-tier lean: H-GATEX-7 IS p 0.088 against the gate.
- DSR: not applicable / not reported (BH m = 4).
- H-GATEX-9, -10, -11 and H-DESK-FG1: no rows yet (forward).

**Conclusion (report):** "The 'gates blocked winners' read does not survive a time control." "Nothing is significant either way." Recommendations: relax R-PX-9(a) for the trend sleeves (candidate; per-sleeve forward test first); keep the family cap, the net E[R] gate, held and R-PX-2 `[Bottom line; Recommendations]`. GATEX-F then implemented a tsmom30-only exemption, with a desk stop rule: revert if the first 10 weekend episodes average < -0.5 R `[GATEX_F.yaml]`.

**Strategy backtests:**
- Not a strategy study. The only replay is the WS16 spec A/B trade layer (1,682 trades, 2022-2026) used to measure gate effects.
- Arm win rates (IS): PX9 entries 24.0 %, others 28.1 % `[L3215]`.
- No Sharpe, DD or book is reported.

**Issues:**
- (1) H-GATEX-1..6 are confirmatory on forward data that had already been seen in aggregate (disclosed).
- (2) H-GATEX-6's CI excludes 0 (p_one 0.015), but the verdict is inconclusive under the registered minimum-episode rule. H-GATEX-3's bootstrap is degenerate.
- (3) Post-12-11 counts differ from the desk read (dedup restart), as disclosed.
- (4) One session (12:08 UTC, 2026-12-26, 12 PX9 candidates) is in both the H-GATEX-1..6 run and the H-GATEX-9 window.
- (5) The ledger has no GATEX/DESK-FG component in TREND_OVERLAY; the 8 tested GATEX ids count as tested ids.
- (6) **DESK-FG: zero rows exist** (forward-only; read at >= 30 episodes per arm or on 2027-03-31).

## MODX stage 4 (geometry x reflexivity at SRZ levels; ledger family GEOMETRY)

**Programme / families / ids / registration / report:**
- Families MODX-41..MODX-57 (17 ids, H-MODX-41..57), refining parent H-MODX-S4 (family MODX-S4, registered 0a5f09c, no rows).
- Registered at `[commit 0919430]` on 2026-12-22, before any stage-4 statistic.
- Forward leads H-MODX-58/59 (families MODX-58/59) were registered at `[commit 2ff1b80]` on 2026-12-22: POST HOC from the stage-4 results 25c3687, forward-only, N_S4 63 -> 65.
- Report: `modx_stage4_2026-12-22.md`. 31 rows: L2622-L2652. H-MODX-57/58/59 have none.
- In the ledger, MODX-(4\d|5\d) falls under GEOMETRY, component k 63 `[trials.yaml]`.

**Economic motivation (as registered):** The user's geometric / reflexivity view: "a level breaks when the context pushes into it and order flow is in a self-reinforcing state, and holds when the context opposes the approach and flow is dissipative" `[H-MODX-41 rationale]`. User quote, translated: "I see the market geometrically ... We can use reflexivity theory for the autocorrelation of order flow, even if it is a hidden variable" `[MODX_S4.yaml header]`.

**Primary hypothesis/hypotheses:** **H-MODX-41 (PRIMARY, prior 0.12).**
- Statement: at SRZ zone touches (k = m = 1), Delta = mean excess hold(aligned D1, persistent flow) - mean(opposed D1, not persistent) < 0, for flow-state variants F-a1, F-a2, F-b, F-c1, F-c2.
- Test: OLS on 4 cell dummies, SE clustered by UTC day, one-sided, Holm over 5 variants.
- Success: supports iff some variant has IS Holm p < 0.05 AND the same variant has HO Delta < 0 with one-sided p < 0.05. Contradicts iff >= 3 of 5 have IS Delta > 0 with Holm p < 0.05.
- DSR / trials: N_S4 = 63 inferential cells. Descriptive H-MODX-54/55 are not counted.

**Data and sample:**
- Events: SRZ stage-A zone events on 8 Bybit perps (BTC, ETH, SOL, XRP, DOGE, BNB, ADA, LINK), resolved on 1m bars.
  - IS 2022-01..2026-06: 339,020 events, 336,896 resolved.
  - HO 2026-07-01..2026-12-05: 32,221 / 31,965.
- Hidden flow: hour-of-week-deseasonalised Binance 15m taker imbalance. Flow-state models: MS-AR(1)-t/-g (EM, 8 starts), Kim switching AR(1), TV-AR(1) Kalman (MLE / fixed).
- Predictive models: monthly purged walk-forward, 54 months.
- Hold rate 50.40 % vs geometric null p0 51.03 % in IS, so excess -0.63 pp `[§2]`.

**Key numbers:**
- **H-MODX-41, IS:** F-a1 Delta -0.25 pp (est -0.002514, SE 0.00584, z -0.430, p_lt0 0.333). All variants: IS |z| < 0.7, Holm 1.0 `[L2622]`.
- **H-MODX-41, HO:** F-a1 -2.89 pp (z -1.666, p 0.048); F-a2 p 0.050; F-b p 0.119 `[L2623]`.
- The IS SE of 0.58 pp gives an MDE of ~1.5 pp `[§3]`.
- Secondary ids:

  | id | IS | HO / hyp. | key |
  |---|---|---|---|
  | 42 zones vs placebo DiD | inconc. | inconc. | +0.53 pp (z +1.66, wrong sign) / -1.5 pp `[L2624-25]` |
  | 43 aligned hold less | supports (D4) | inconc. | D4 Holm 0.034, HO p 0.29; D2 tsmom HO p 0.011 `[L2626-27]` |
  | 44 signed intensity | inconc. | inconc. | beta +0.0007 (z 0.03) / -0.096 `[L2628-29]` |
  | 45 intensity covariates | supports (vol ratio) | inconc. | vol ratio +0.053 (Holm 0.008) / +0.071 (z 1.14) `[L2630-31]` |
  | 46 flow into level | inconc. | inconc. | beta -0.003 (z -0.31) `[L2632-33]` |
  | 47 persistent x flow | inconc. | inconc. | Holm >= 0.60 `[L2634-35]` |
  | 48 models beat B1 | inconc. | inconc. | M1 -0.00012 nats (t -1.9), M2 -0.00029 (t -3.3), M4 -0.00092 (t -5.7) `[L2640-41]` |
  | 49 M1 within group | inconc. | inconc. | pext -0.00035 (t -2.6) `[L2642-43]` |
  | **50 ordinal RPS** | supports | **supports** | +0.000296 (t 4.00) / +0.00050 (p 0.013) `[L2644-45]` |
  | 51 aligned breaks run further | supports | inconc. | log C4 +0.039 (z 3.6; all Holm < 0.007) / +0.035 (p 0.14) `[L2636-37]` |
  | 52 k/m grid | inconc. | inconc. | IS 8/9 negative, 0 Holm-significant; HO 9/9 negative, 7/9 p < 0.05 `[L2638-39]` |
  | **53 flow state beats AR(1)-t** | supports | **supports** | F-b +0.022 nats/bar (t 23.8) / +0.014 (t 9.1); F-c2 fails `[L2646-47]` |
  | 54 persistent regime (descriptive) | inconc. | inconc. | 2 of 4 criteria; MS-AR phi gap >= 0.10 in 0 % of IS fits `[L2648-49]` |
  | 55 Binance-Bybit corr >= 0.5 | | inconc. | median 0.49 (BTC 0.596 .. BNB 0.31) `[L2650]` |
  | 56 fade/follow strategy | inconc. | inconc. | gate failed; tau 0.05 fade -0.040 R (n 447), DSR 0.0027 (N 63) / -0.09 (n 2) `[L2651-52]` |
  | 57, 58, 59 forward | no rows | | 58/59 read 2027-05-29 or at 120 event-days (latest 2027-08-31) |

**Verdict per segment:**
- H-MODX-41: IS inconclusive / HO inconclusive.
- Supports in both segments: H-MODX-50 and H-MODX-53 only. Neither concerns level respect by context.
- IS-only supports (overall inconclusive): 43, 45, 51.
- DSR of the strategy selection: 0.003 at N 63.
- No section-3a strategy candidate.

**Conclusion (report):** "No: context plus a persistent-flow state does not predict level respect." "The 'hidden reflexive state' is not persistence": the switching models find flow-volatility regimes. Keep levels as places for orders, not directional biases. Hints in the user's direction appeared only in the holdout `[summary]`.

**Strategy backtests (H-MODX-56):**
- Rules: M* = M1. Fade = limit at the near edge, TP 1 sigma_1, stop 1 sigma_1 beyond the far edge. Follow = taker at the touch.
- Costs: maker 2.0 bp, taker 5.5 bp, +1 bp slippage per taker leg. One position per symbol.
- Variants (IS n, gross / net R; HO n, net R) `[§5]`:

  | variant | IS n | IS gross / net R | HO n | HO net R |
  |---|---|---|---|---|
  | tau 0.02 fade | 11,489 | +0.018 / -0.051 | 527 | -0.122 |
  | tau 0.02 follow | 54,642 | +0.045 / -0.155 | 4,100 | -0.222 |
  | tau 0.02 both | 62,199 | +0.042 / -0.140 | 4,522 | -0.211 |
  | tau 0.05 fade (selected) | 447 | +0.003 / -0.040 | 2 | -0.090 |
  | tau 0.05 follow | 8,207 | +0.114 / -0.084 | 454 | -0.201 |
  | tau 0.05 both | 8,600 | +0.110 / -0.082 | 456 | -0.200 |

- Median risk distance 61-166 bp. No Sharpe or DD is reported.

**Issues:**
- (1) The parent H-MODX-S4 has family label "MODX-S4", which the ledger's FORECAST regex matches, not GEOMETRY. It has no rows, so it does not count.
- (2) The ledger GEOMETRY component k 63 does not include the +2 of MODX_S4F (65). Those count only when tested.
- (3) Ledger I13: the INTAKE chain counted MODX-4 as trend.
- (4) Segment rows "supports" (43, 45, 51 IS) vs hypothesis_verdict "inconclusive".
- (5) The HO effect contradicts the IS null (not a pass). The report suggests H-MODX-58, which was then registered post hoc.
- (6) Disclosed deviations: confluence dropped (collinear); own MLE estimators; F-c1 threshold artefact; news tone unused; liquidations proxied by OI flush.


Conventions: IS = llm_in_sample (< 2026-07-01), HO = clean_holdout (>= 2026-07-01). L# = line in research/hypotheses_results.jsonl.
No D-<BLOCK>-* ids exist for any of these blocks (registry and results grep: 0 hits). Ledger = research/ledger/trials.yaml (as_of 2026-12-27).

## DCX (Market Precision Engine on Bybit crypto perps)

- **Programme / families / ids / registration / report:** DCX; registry families DCX (H-DCX-1..9, 2a, 11, 12), DCX_D (H-DCX-10, descriptive), DCX_F (H-DCX-F1, forward); 14 ids (12 pooled-test ids, 1 descriptive, 1 forward). Registration block `research/hypotheses_pending/DCX.yaml`, header "registered 2026-12-19 ~11:15 UTC, BEFORE any DCX leg ... was computed"; only git commit is eacebd3 (2026-12-19 12:40 UTC), which also carries the results (rows stamped 12:28) `[commit eacebd3]`. Reports: research/reports/dcx_2026-12-19.md, dcx_tables_2026-12-19.md.
- **Economic motivation (as registered):** test of the user's engine (vol-scaled directional change DC_L/DC_H, CUSUM drift alarm, learned overshoot law vs Exp(delta), Type I swing-extreme forecast, Type II confirmed-turn entries). The page's synthetic results were the hypotheses: nu/delta 1.28 on with-trend legs vs 1.00 random walk; Type II +19 bp/trade (t 7.9) on trending data, -4 bp on a random walk; Type I ~0 with 34 % stop-outs; TP at q75 hurts; CUSUM ~110 bars vs DC_H ~200 `[DCX.yaml header; dcx_2026-12-19.md intro]`. Literature: Guillaume et al. 1997, Glattfelder-Dupuis-Olsen 2011, Page 1954, Graversen-Peskir-Shiryaev 2001. Prior evidence against: P4, P7/R-TREND-1, R-BOS-1, R-XS-2/3, R-PD-6, ALTWK. PAPERX ex-ante base survival ~0-5 % for Type II / XS, ~10-15 % for H-DCX-1 `[DCX.yaml header]`.
- **Primary hypothesis/hypotheses:** none marked as primary (each hypothesis has "ONE primary pooled test per segment" `[DCX.yaml VERDICTS]`). Headline ids:
  - H-DCX-2 (prior 0.08): meta-book (EW over 21 cells) of Type II books, variant selected in-fold among 108, mean daily net return > 0. NW(5) one-sided t on meta-book daily series; DSR with N = family size; PBO. Success: IS t > 1.645 and HO t > 1.645.
  - H-DCX-2a (prior 0.07): same at page defaults E0 (no selection). NW(5) t.
  - H-DCX-1 (prior 0.3): with-trend nu/delta_eff (real) minus sign-randomised null > 0; weekly block bootstrap (1000) SEs, pooled over 21 cells with conservative SE; success pooled IS z > 1.645 and HO z > 1.645.
  - H-DCX-6 (prior 0.35): Type I pinball skill vs Exp(delta_eff) > 0; SE clustered by leg end day.
  - H-DCX-8 (prior 0.65): CUSUM alarm before DC_H confirmation; one-sided sign test; success IS p < 0.05 and HO p < 0.05.
  - H-DCX-11 (prior 0.1): long-only XS momentum among trend-intact names (6-grid, in-fold) net > 0; NW(5) t.
  - Verdict rule: supports iff IS p < 0.05 (registered direction) AND HO same sign p < 0.05; right sign without test = inconclusive; wrong sign = contradicts; Holm across 5 tiers noted, not a verdict `[DCX.yaml VERDICTS]`.
- **Data and sample:** ALTWK universe, 777 Bybit USDT crypto perps (276 delisted; ETHBTC, TradFi, stablecoins, SPY excluded), funding for all. Bars: 1m (T1 only: BTC, ETH), 5m, 15m, 1h/4h aggregated from 15m. PIT daily liquidity tiers T1 (BTC, ETH), T2 alt ranks 1-8, T3 9-28, T4 29-98, T5 99+ (T5i Innovation Zone reported inside T5, current status). 21 cells: T1 x {1m,5m,15m,1h,4h}, T2..T5 x {5m,15m,1h,4h}. IS 2025-01-01..2026-06-30 (546 days); HO 2026-07-01..2026-12-18 (171 days, read once) `[dcx_2026-12-19.md "Data"]`.
- **Key numbers:**
  - H-DCX-2: IS t -1.955, meta Sharpe -1.66 `[L2081]`; HO t -0.075, Sharpe -0.14 `[L2093]`. Per tier IS/HO Sharpe: T1 -1.41/+0.54, T2 -0.94/-0.29, T3 -1.05/-1.05, T4 -2.04/-3.42, T5 -0.46/-1.60 `[dcx §Short answer 1]`. CPCV median path Sharpe <= 0 in 16 of 21 cells.
  - H-DCX-2a: IS t -1.154, Sharpe -0.98 `[L2082]`; HO t -0.404, Sharpe -0.79 `[L2094]`.
  - H-DCX-1: IS pooled +0.0813, SE 0.0917, z 0.887 (n 21) `[L2080]`; HO +0.0052, z 0.043 (n 20) `[L2092]`. nu/delta_eff aligned 1.01-1.16 (T1 4h 1.57 on 23 legs) vs null 0.86-1.13; real-null > 0 in 17 of 21 IS cells.
  - H-DCX-6: IS skill mean -0.00601, z -8.66 `[L2087]`; HO -0.00694, z -4.87 `[L2099]`; worse than Exp(delta) in 40 of 42 cell-segments (skill down to -3.5 %).
  - H-DCX-8: IS CUSUM first 38,356 vs 9,223, med lag CUSUM 122 vs DC_H 213 bars, p 0.0, wrong side DC 0.40 / CUSUM 0.36 `[L2089]`; HO 5,430 vs 1,144, lags 113.5 vs 247, p 0.0 `[L2101]` (81 % / 83 % first).
  - H-DCX-11: IS t -21.53, Sharpe -19.20 `[L2083]`; HO t -10.98, Sharpe -19.87 `[L2095]`.
  - Trade decomposition R = A - eps_e - eps_x (delta_L units): A ~2.3-2.6, eps_e ~1.2, eps_x ~1.1, gross 0 to +0.17 (capture 0-7 %); round-trip cost 16 bp (T1) to 40-50 bp (T5); triple-barrier up/down 0.33-0.42 / 0.30-0.42 `[dcx §Short answer 2; trade decomposition table]`.
  - Secondary ids:

    | id | IS | HO |
    |---|---|---|
    | H-DCX-3 Type I net < 0 | contradicts, +0.0092 R, z 0.07 [L2084] | inconclusive, -0.0371 R, z -0.21 [L2096] |
    | H-DCX-4 tier gradient (2-sided) | inconclusive, net slope -0.00966, t -1.18 [L2085] | supports, -0.0347, t -2.32 [L2097] |
    | H-DCX-5 CUSUM agreement | inconclusive, t 1.18 [L2086] | inconclusive, t 1.55 [L2098] |
    | H-DCX-7 TP q75 lowers E[R] | contradicts, +0.0139, z 0.11 [L2088] | inconclusive, -0.0524, z -0.26 [L2100] |
    | H-DCX-9 GPS vs DC (2-sided) | inconclusive, t -1.76 [L2090] | inconclusive, t 0.72 [L2102] |
    | H-DCX-10 co-occurrence (descr.) | pooled row: ratio 1.5-2.0 (4h 1.0-1.3) [L2104] | - |
    | H-DCX-12 DC - XS (2-sided) | supports, t 5.41 [L2091] | supports, t 6.68 [L2103] (4h cells only t 0.63 / 1.74) |
    | H-DCX-F1 paper momentum (forward) | no result row; confirmatory read at >= 60 closed trades or 2027-01-31 | interim descriptive (not verdict): 4 closed, mean R -0.457 [forward_scoring_2026-12-21.md §8] |
- **Verdict per segment:** H-DCX-2 contradicts / contradicts; H-DCX-2a contradicts / contradicts; H-DCX-1 inconclusive / inconclusive; H-DCX-6 contradicts / contradicts; H-DCX-8 supports / supports; H-DCX-11 contradicts / contradicts. Section-3a tier: none flagged (report predates the 2026-12-22 decision). DSR: per cell with N = family size (108 Type II, 27 Type I, 9 GPS, 6 XS); best cell T3 1h Type II DSR 0.72, PBO 0.41 `[dcx §8; dcx_tables II T3]`.
- **Conclusion (report):** "On real perps the engine has no tradable edge in any tier or timeframe once costs and fills are realistic"; "None of the engine claims is supported. Only the detection-speed claim replicates, and so does the XS-vs-DC contrast, for the wrong reason." Candidate R-AVOID-DC `[dcx §What this changes]`.
- **Strategy backtests:** Engine: Type II = enter at DC_L confirmation aligned with DC_H if bucket edge > predicted round-trip cost; stop at confirmed extreme then trailing flip level; DC_H flip exits; fills at next bar open. Type I = resting limit at forecast pullback quantile, 1 delta_L hard stop, maker 2 bp, through-fill rule. GPS z* 1.12, T 25. Sizing: R = net log return / delta_L, risk 1 %/N_slots (N_slots 2/8/20/70/432). Costs per side: taker 5.5 bp + half ALTWK spread exp(6.21 - 0.309 ln turnover24h) + impact sigma_d sqrt($300/turnover24h) + 2 bp (~7.8 bp BTC, 9-10 bp $30-80M alt, >= 13 bp at $5M); funding at every settlement; 2x-cost runs. Validation: purged K5/K10, CPCV (10,2; 9 paths), PBO (CSCV 16), WF anchored/rolling 180/30 and 270/60, FINAL on HO. Meta-books (Sharpe, sqrt 365): Type II selected IS -1.66 / HO -0.14; E0 -0.98 / -0.79; XS momentum -19.20 / -19.87. Best cell T3 1h Type II: K5 Sharpe +1.77 (NW t 2.06, DSR 0.72, maxDD -0.2 %, 197 trades, hit 0.45, net +204.5 bp/trade), CPCV median +1.06 [p05 +0.25], HO +1.38 (t 1.02, 69 trades, hit 0.38, maxDD -0.3 %) `[dcx_tables II T3]`. Max DD/CAGR for meta-books: not reported in the report text (per-cell in tables). ES5: not reported. Book delta Sharpe: not reported.
- **Issues:** (1) Registration and results are in the same git commit (eacebd3); pre-registration rests on the YAML header/diary, not on git order. (2) H-DCX-12 "supports" in both segments but the report attributes it to XS cost drag (verdict label vs economic reading). (3) H-DCX-4 HO row "supports" while IS inconclusive; report calls it "inconclusive overall". (4) H-DCX-3 IS "contradicts" by the registered positive-mean rule though the estimate is ~0 (+0.009 R). (5) T3 1h Type II numerically meets §3a thresholds (K5 NW t 2.06 one-sided, HO same sign +1.38) but is one of 63 cell-families, not registered as its own id, DSR 0.72. (6) Ledger: DCX/DCX_D/DCX_F are in TREND's regex but no DCX component is declared, so the 3,171 book series x 9 schemes (report §Trials) enter N only as tested ids. (7) H-DCX-1 HO n = 20 (T1 4h HO missing).

## DCXT (DCX engine on Bybit TradFi perps, BlackBull CFD ticks, BlackBull cTrader cache)

- **Programme / families / ids / registration / report:** DCXT; families DCXT (13 ids: H-DCXT-1, 2, 2a, 2s, 3, 6, 8, 11, 13, 14, 14a, 14m, 15; commit message says "H-DCXT-1..15", numbering non-contiguous) and DCXT_C (9 ids: H-DCXT-C1, C1a, C2, C2a, C3..C7). Registration: Parts A/B 24e9246 (2026-12-19, "before any test"; results b58077c Part A, c9841af Part B); Part C 036ccff (2026-12-20 04:35 UTC; rows 05:07; results fe5d400) `[git log]`. Reports: research/reports/dcxt_2026-12-19.md, dcxt_tables_2026-12-19.md, dcxt_c_2026-12-20.md, dcxt_c_tables_2026-12-20.md.
- **Economic motivation (as registered):** user: "what if we test the same strategy on TradFi perps and TradFi CFDs?" The DCX crypto results "ARE the prior here: priors are low"; question whether TradFi microstructure (sessions, gaps, lower fees, real CFD spreads) changes the outcome; H-DCXT-13 tests session handling, H-DCXT-15 venue `[DCXT.yaml header]`. Part C reruns the battery on continuous cTrader cache data because Part B's holdout was 8 days `[dcxt_c intro]`.
- **Primary hypothesis/hypotheses:** none marked. Headline ids: H-DCXT-2 (prior 0.05; Type II in-fold selected, S24 meta-book net > 0; NW(5) one-sided), H-DCXT-2a (prior 0.05; E0), H-DCXT-2s (prior 0.05; session-only series), H-DCXT-14 (prior 0.06; CFD Type II at C6), H-DCXT-C1 (prior 0.05; cache bars Type II C6 x S1, 24 cells), H-DCXT-C2 (prior 0.05; cache ticks, 16 cells), H-DCXT-C7 (prior 0.05; per-cell decision rule: (i) Holm across 40 cells FWER 5 %, (ii) DSR >= 0.95, (iii) CPCV median > 0 and PBO < 0.5, (iv) BC also under 2x spread, (v) HO NW t > 1.645). Success for pooled claims: IS t > 1.645 and HO t > 1.645 (as DCX). Holm across Part C pooled claims reported alongside.
- **Data and sample:** Part A: 335 Bybit TradFi perps (stock/ETF/commodity/forex; none delisted; SPY refused), 5m klines (1m for 17 TT1 perps), tiers TT1 ranks 1-5, TT2 6-15, TT3 16-40, TT4 41+ (TT4 holdout-only); IS 2026-03-12..06-30 (111 days, few names), HO 2026-07-01..12-18 (171 days); secondary late25 split. Part B: BlackBull NAS100 CFD ticks, 13.3M ticks, segments 2023-05-03..05-23, 2023-11-10..2024-02-11, 2026-07-21..07-30; IS 115 data days, HO 10 calendar days (8 tradable). Part C: cTrader cache m1 bid bars (BC: NAS100, SPX500, XAUUSD in-sample only; USOIL.F, UKBRENT.F HO 2026-07-01..08-30 with ASSUMED 5 bp spread; EURUSD HO 07-01..11-27) and ticks (TC: SPX500, XAUUSD IS only; NAS100 HO 8 days; EURUSD HO 08-01..11-27) `[dcxt §Part A data; §Part B; dcxt_c §Data]`.
- **Key numbers:**
  - H-DCXT-2: IS t -3.77, Sharpe -7.36 (111 days, 13 cells) `[L2106]`; HO t -1.17, Sharpe -1.50 `[L2115]`. Per tier IS/HO: TT1 -6.9/-1.1, TT2 -3.4/-1.2, TT3 -2.7/-2.5.
  - H-DCXT-2a: IS t -3.17, Sharpe -6.05 `[L2107]`; HO t -1.52, Sharpe -2.28 `[L2116]`. H-DCXT-2s: IS t -5.01, Sharpe -9.84 `[L2108]`; HO t -1.00, Sharpe -1.48 `[L2117]`.
  - H-DCXT-14: IS t -0.30, Sharpe -0.50 `[L2123]`; HO t NaN, Sharpe 0.0 (no trades, 10 days) `[L2127]`.
  - H-DCXT-C1: IS t -3.57, Sharpe -1.82 (1,361 days, 24 cells) `[L2236]`; HO t -0.93, Sharpe -1.73 (150 days, 12 cells) `[L2237]`. C1a: IS t -2.29 / HO t -2.92 `[L2238; L2239]`. C2: IS t -3.12, Sharpe -1.82 `[L2240]`; HO t +0.74, Sharpe +1.16 (127 days; EURUSD 15m, 10 trades) `[L2241]`. C2a: IS t -1.99 / HO t -0.19 `[L2242; L2243]`.
  - H-DCXT-C7: 0 of 40 cells pass (i)-(iv); mean K5 Sharpe -0.736; min p 0.0252 (TC EURUSD 1h, Holm 0.96); 0 cells DSR >= 0.95 (max 0.11); 8 cells CPCV>0 & PBO<0.5 `[L2252; dcxt_c §Decision rule]`.
  - Mechanism: A ~2.0-2.3 delta, eps_e ~1.1-1.2, eps_x ~1.1 (Part A); BC IS A 2.28 = eps_e 1.11 + eps_x 1.11, gross +0.05 delta / +2.7 bp vs cost 4.8 bp + swap 2.6 bp `[dcxt §A3; dcxt_c trade decomposition]`. CFD round trip 2.0 bp (C0) / 5.6 bp (C6) vs QQQUSDT 12.5 bp.
  - Secondary ids:

    | id | IS | HO |
    |---|---|---|
    | H-DCXT-1 overshoot vs null | contradicts, -0.0167, z -0.12 [L2105] | contradicts, -0.0130, z -0.09 [L2114] |
    | H-DCXT-3 Type I net < 0 | inconclusive, -0.153 R, z -0.83 [L2110] | inconclusive, -0.028 R, z -0.19 [L2119] |
    | H-DCXT-6 pinball skill | contradicts, z -3.10 [L2111] | contradicts, z -5.45 [L2120] |
    | H-DCXT-8 CUSUM first | supports, 84 %, p 8.7e-101 [L2112] | supports, 83 %, p 2.0e-214 [L2121] |
    | H-DCXT-11 XS momentum | contradicts, t -11.74, SR -17.01 [L2109] | contradicts, t -12.40, SR -17.45 [L2118] |
    | H-DCXT-13 SESS - S24 (2-sided) | supports, t 2.52 [L2113] | inconclusive, t 1.37 [L2122] |
    | H-DCXT-14a CFD E0 | contradicts, t -0.08 [L2124] | contradicts, t -1.86 (10 days) [L2128] |
    | H-DCXT-14m CFD long momentum | contradicts, t -6.91 [L2125] | contradicts, t -0.80 [L2129] |
    | H-DCXT-15 CFD vs perp | inconclusive (no common days) [L2126] | inconclusive [L2130] |
    | H-DCXT-C3 Type I < 0 | inconclusive, z -0.32 [L2244] | inconclusive, z -1.05 [L2245] |
    | H-DCXT-C4 overshoot | inconclusive, z 0.45 [L2246] | inconclusive, z 0.13 [L2247] |
    | H-DCXT-C5 pinball | contradicts, z -7.21 [L2248] | contradicts, z -2.12 [L2249] |
    | H-DCXT-C6 CUSUM first | supports, 84 %, p 0 [L2250] | supports, 82 %, p 2.2e-10 [L2251] |
- **Verdict per segment:** H-DCXT-2, 2a, 2s contradict / contradict; H-DCXT-14 contradicts / inconclusive; H-DCXT-C1 contradicts / contradicts; C1a contradicts / contradicts; C2 contradicts / inconclusive; C2a contradicts / contradicts; C7 contradicts / inconclusive. Only CUSUM-before-DC_H (H-DCXT-8, C6) supports in both. §3a tier: none. DSR: per cell over family variants (N = 108 etc.); Part C max DSR 0.11.
- **Conclusion (report):** "same result as crypto. No edge in any tier, timeframe or session treatment once costs are paid; the mechanism is identical; only the CUSUM detection-speed claim replicates" (Part A); "the venue sets the size of the loss, not its sign" (Part B); "Three asset classes, one answer ... the confirmed-turn engine keeps about 0 of the leg" (Part C).
- **Strategy backtests:** Engine/grids as DCX. Costs Part A: TradFi taker 2.75 bp + half TradFi spread ln(spread bp) = 7.28 - 0.386 ln(turnover24h) (R^2 0.55) + impact + 2 bp; maker 0; funding. Part B: real bid/ask fills, C0 spread only, C6 $3/lot/side (assumed 1 index unit per lot), swap 2 bp/night. Part C: C6 = modelled hour-of-week spread + 0.5 bp slippage + $3/lot/side, swap 2 bp/side/night; S2 = 2x spread. Validation Part A/B: purged K5/K10, CPCV+PBO, WF 60/20 and 90/30 (deviation from DCX). Meta Sharpe IS/HO: Part A Type II S24 -7.36/-1.50, E0 -6.05/-2.28, SESS -9.84/-1.48, XS -17.01/-17.45; Part B NAS100 C6 Type II K5 -2.13/+0.41/+1.00 at 1m/5m/15m, always-long +1.88..+4.08; Part C BC II -1.82/-1.73, BC E0 -1.16/-3.94, TC II -1.82/+1.16, TC E0 -1.32/-0.32; BC C0 II -0.94/-3.82. Max DD, ES5, hit, book delta Sharpe: not reported in report text.
- **Issues:** (1) Part B HO is 8 tradable days (flagged in report); H-DCXT-14 HO row has t NaN. (2) Part C: NAS100/SPX500/XAUUSD are IS-only; oil HO spread assumed 5 bp. (3) Report says "Holm across the 8 in-sample pooled p-values" while the Part C registration says Holm across "the 9 Part C pooled claims" (C7 is a count rule). (4) Commit message "H-DCXT-1..15" but only 13 Part A/B ids exist (no 4, 5, 7, 9, 10, 12). (5) Ledger: DCXT / DCXT_C in TREND regex without a declared component. (6) Part C cache ticks one-sided; forward-fill deviation logged.

## XS (cross-sectional network v3) and xs_v4

- **Programme / families / ids / registration / report:** Block XS (agent X3) and XS4; family xs_network; 4 ids H-XS1, H-XS2, H-XS3, H-XS4. xs_v4 has no separate registry id beyond H-XS4 (grep of research/hypotheses.yaml for xs_v4: only H-XS4, the XSD rationale, and interpretability ids H-WS14-5 / H-WS14-10, family ws14_interp). H-XS1..3: first in git in bulk commit ffeccc0 (2026-11-15 16:28 UTC), after the result rows (13:08/13:21); report: "Design frozen in the diary before any fit". H-XS4: added in commit 14d6138 (2026-11-16 00:22 UTC), before rows L484/485 (00:38) `[git log -S]`. Reports: research/reports/xs_network_2026-11-15.md (+ .json), xs_v4_2026-11-16.md; strategy definition research/live/xs_v4_LATEST.md (shadow, context only).
- **Economic motivation (as registered):** "The user wants the network as a cross-sectional relative-strength view. Time-series direction has never been predictable here; relative returns remove the market factor and might be" (H-XS1); panel models are the best vol tools, a shared encoder + cross-token context is the nonlinear version (H-XS2); ETH/SOL transmit volatility (R-SPILL), test intraday nonlinear spillovers (H-XS3); H-XS4: extend to every liquid pair; R-XS-2/3 say v3's ranking is mostly low-vol, "Prior is low" `[hypotheses.yaml block XS]`.
- **Primary hypothesis/hypotheses:** none marked. Headline:
  - H-XS1 (prior 0.20): Spearman IC of v3 predicted median relative return vs realised (4h, 24h) > 0 and > best of mom24, mom7d, rev1; mean per-origin rank IC (non-overlapping), NW t by day, paired IC difference; success IC > 0 and IC - best > 0 each t > 2 at >= 1 horizon in both segments; Holm over H-XS1..3.
  - H-XS2 (prior 0.35): v3 1h/4h vol quantile pinball < panel log-HAR-t x hour-of-week; NW t clustered by day; success t < -2 at >= 1 horizon both segments.
  - H-XS3 (prior 0.35): ablation without mixing layer raises non-BTC vol pinball; success t > 2 both segments.
  - H-XS4 (prior 0.2): FORWARD: xs.v4 rel median IC beats low-vol ranking; evaluated once at 60 daily origins (~2027-01-15); supports iff at >= 1 horizon IC(v4) > 0 NW t > 2 AND IC(v4) - IC(low-vol) > 0 NW t > 2; WF rows are secondary.
- **Data and sample:** v3: Bybit 1h bars, funding, 4h OI, 23 universe-L perps, 2021-05-25..2026-11-14; 18 quarterly purged WF refits 2022Q3..2026Q4, 3 seeds; IS 1,461 days (2022Q3-2026Q2), HO 138 days (2026Q3-Q4) `[xs_network header; L434/L437]`. v4: Bybit public REST 1h klines/funding/OI from 2024-07-01, 45 candidate symbols, ~27.8 perps/hour pass 24h turnover >= 20M USD (live also spread <= 5 bp); WF test quarters 2025Q4..2026Q4; WF IS 273 days, HO 138 days `[xs_v4 §Build; L484/L485]`.
- **Key numbers:**
  - H-XS1: IS IC 4h 0.0554 (t 17.15), 24h 0.0773 (t 9.85); v3 - rev1 4h +0.0229 (t 5.53), 24h +0.0674 (t 6.61); Holm p 3.8e-11 `[L434]`. HO IC 4h 0.0522 (t 4.14), 24h 0.0605 (t 2.26); v3 - rev1 4h +0.0291 (t 2.61), 24h +0.0431 (t 1.39); Holm p 0.009 `[L437]`. Descriptive (post-IS-look): v3 - low-vol HO 4h +0.0131 (t 2.37), 24h +0.0007 (t 0.08) `[xs_network §H-XS1]`.
  - H-XS2: IS 1h v3 - HAR -0.00200 (t -14.09, gain 1.40 %), 4h -0.00109 (t -4.01) `[L435]`; HO 1h -0.00220 (t -3.39, 1.42 %), 4h -0.00017 (t -0.19) `[L438]`.
  - H-XS3: IS 1h no-mix - mix (non-BTC) +0.000183 (t 2.92) `[L436]`; HO -0.000404 (t -1.95), 4h -0.00056 (t -1.55), 24h -0.00226 (t -1.38) `[L439]`.
  - H-XS4 (secondary WF only): IS 4h IC v4 0.0497 (t 6.31), diff vs low-vol +0.0075 (t 1.85); 24h diff -0.0128 (t -1.08) `[L484]`; HO 4h diff +0.0050 (t 0.89), 24h -0.0141 (t -1.13); 1h vol pinball v4 - HAR -0.0018 (t -4.09) `[L485]`. Registered forward verdict not yet recorded.
  - Pooled rows: H-XS1 supports [L440], H-XS2 supports [L441], H-XS3 contradicts [L442].
  - Related xsect ids (WS08/WS09 core, family xsect, other block): H-WS08-15 momentum contradicts / inconclusive [L773/L774]; -16 reversal contradicts / inconclusive [L775/L776]; -17 carry inconclusive / inconclusive [L777/L778]; -18 BAB inconclusive / inconclusive [L779/L780]; -19 XS rank in trend sleeve contradicts / inconclusive [L781/L782].
- **Verdict per segment:** H-XS1 supports / supports (pooled supports); H-XS2 supports / supports; H-XS3 supports / contradicts (pooled contradicts); H-XS4 WF rows inconclusive / inconclusive, forward pending. §3a: not applicable (forecast claims; spreads negative). DSR: not used (Holm over H-XS1..3).
- **Conclusion (report):** "The network ranks tokens better than momentum and reversal, but mostly by ranking low volatility first"; "The ranking does not make money"; 1h vol head is the only head worth taking live (as dashboard context); mixing layer no. Rules R-XS-1..4 (B/B/B/C). xs_v4: "Like v3, it does not beat the plain low-vol ranking"; R-XS-5 `[xs_network FINDINGS/RULES; xs_v4 WF]`.
- **Strategy backtests:** Top-minus-bottom quintile relative-return spread (descriptive, research only): EW, rebalanced at each non-overlapping origin, 7.5 bp per side per leg on turnover. kan_mix log returns: IS 4h gross 2.14 / net -9.74 bp, Sharpe -3.72 (t -7.70), 24h net -6.76 bp, Sharpe -0.41; HO 4h net -9.93 bp, Sharpe -3.69 (t -2.03), 24h net -16.90 bp, Sharpe -1.06; turnover 0.66-0.83. Low-vol ranking: IS 4h Sharpe -1.14, HO -1.15. Simple returns HO: kan_mix 4h -12.10 bp (t -2.40), 24h -28.63 bp (t -1.21) `[xs_network §quintile spread]`. v4: no cost-adjusted spread test. xs_v4 live shadow (definition only): hourly at HH:02:30, universe Bybit crypto perps with 24h turnover >= 20 M USD and spread <= 5 bp, outputs 24h rel q10/q50/q90, ranks, low-vol rank, 1h vol quantiles vs log-HAR-t; no orders; frozen model trained 2026-11-16 `[xs_v4_LATEST.md header]`. Max DD, ES5, hit: not reported.
- **Issues:** (1) H-XS1..3 first appear in git (ffeccc0) after the result rows; pre-registration rests on the diary. (2) H-XS1 "supports" but the low-vol check (added after the IS look, descriptive) shows no v3 gain at 24h in HO (t 0.08). (3) H-XS4 forward read due ~2027-01-15 (ledger_2026-12-27.md calendar); live running scores exist in xs_v4_LATEST.md but are not a verdict and are not quoted. (4) v3/v4 universes are today's survivors (acknowledged).

## XSD / TRISK (defensive beta-neutral cross-section; trend risk layer)

- **Programme / families / ids / registration / report:** Families XSD (H-XSD-1..4) and TRISK (H-TRISK-1..2); 6 ids. Registration `research/hypotheses_pending/XSD.yaml` ("registered 2026-12-08 BEFORE any XSD book or TRISK overlay was computed"), single git commit e3d9d2a (2026-12-08 01:19 UTC) with results (rows 01:15) `[git]`. Report: research/reports/xsd_trisk_2026-12-08.md.
- **Economic motivation (as registered):** PORT found the book is one bet (crypto 10-30 d trend, pairwise corr 0.5-0.9). XSD = decorrelated market-neutral defensive cross-section; mechanisms: betting-against-beta / lottery demand (H-XSD-1), persistent underperformance of young, illiquid, high-vol "junk" tokens with funding paid by crowded longs (H-XSD-2). TRISK = book-level risk layer, not alpha: vol clustering (Moreira-Muir 2017, Harvey et al. 2018) for H-TRISK-1; same-side trend positions ~one bet for H-TRISK-2 `[XSD.yaml header; ids]`.
- **Primary hypothesis/hypotheses:** none marked at hypothesis level (registered "primary cell" per hypothesis: H-XSD-1 LV60 tercile; H-TRISK-1 h 20, c 2; H-TRISK-2 V_max 3, W 60). Tests: tested cell = highest IS Sharpe in own grid; NW(5) one-sided t on daily net P&L; DSR with N = grid size (12, 8, 8, 20); stationary bootstrap (block 20, 5000) ub95 corr with spec A; econ gate before HO (fail caps at inconclusive). Supports iff IS p < 0.05, DSR >= 0.95, corr ub95 < 0.30 and stress corr < 0.30, AND HO mean > 0 p < 0.05 (Holm within XSD) with corr < 0.30; contradicts iff Sharpe <= 0 or corr >= 0.30. Priors: XSD-1 0.20, XSD-2 0.15, XSD-3 0.12, XSD-4 0.08, TRISK-1 0.35, TRISK-2 0.25.
- **Data and sample:** Lake Bybit 1h bars and funding, as_of 2026-12-08; U_L = lake crypto perps with 180 d history and 30-d median turnover >= $20M (median 14 eligible, from 2022-04-12); H-XSD-3 on xs_v4 cache (82-84 perps from 2024-07, membership chosen 2026-11-16). IS 1,541 days (U_L), 638 days (cache, 2024-10..2026-06), TRISK 1,856 days; HO 2026-07-01..12-07 (160 days) `[L1367..L1378]`.
- **Key numbers:**
  - H-XSD-1: IS Sharpe 0.445, NW t 0.94, p 0.174, ann ret 8.8 %, vol 19.7 %, maxDD -31.6 %, corr spec A 0.048 [ub95 0.188] `[L1367]`; HO Sharpe -0.319, t -0.23, ann -6.7 %, maxDD -16.1 % `[L1368]`; DSR 0.65.
  - H-XSD-2: IS 0.709, t 1.41, p 0.079, maxDD -23.3 % `[L1369]`; HO -3.097, t -2.11, ann -55.4 % `[L1370]`; DSR 0.78.
  - H-XSD-3: IS 0.793, t 1.05, p 0.148 `[L1371]`; HO -1.847, t -1.30, ann -94.2 %, maxDD -58.0 % `[L1372]`; DSR 0.77.
  - H-XSD-4: IS 0.222, t 0.44, p 0.328, +$0.05/week `[L1373]`; HO -0.218, t -0.12, -$0.05/week `[L1374]`; DSR 0.36.
  - H-TRISK-1 (selected h 10, c 2): IS overlay 0.799 vs base 0.647, diff +0.152, p 0.0388, Holm 0.078, CI [-0.025, 0.322] `[L1375]`; HO 1.141 vs 1.478, diff -0.337, p 0.746; scaled vol 18.8 -> 26.2 `[L1376]`; PBO 0.77.
  - H-TRISK-2 (selected V_max 6, W 60): IS 0.891 vs 0.647, diff +0.244, p 0.267 `[L1377]`; HO 1.449 vs 1.478, diff -0.029, p 0.508 `[L1378]`; primary cell HO +0.56 (p 0.279).
- **Verdict per segment:** H-XSD-1..4 inconclusive (gate cap) / contradicts; H-TRISK-1 inconclusive (gate cap) / contradicts; H-TRISK-2 inconclusive / contradicts. Holm XSD IS 0.44/0.32/0.44/0.44, HO 1.0. §3a: none (XSD-2 IS p 0.079 and XSD-3 p 0.148 < 0.15 but HO sign negative; TRISK-1 p 0.039, HO negative). DSR 0.65 / 0.78 / 0.77 / 0.36 with N = 12 / 8 / 8 / 20.
- **Conclusion (report):** "XSD is decorrelated from spec A, but it does not make money"; "TREND-RISK: no rule beats the unconstrained spec A stream in the holdout"; proposal: one crypto trend budget, at most 2 concurrent same-direction trend positions; no vol targeting `[xsd_trisk §Bottom line, §6]`.
- **Strategy backtests:** XSD book: weekly, signal Monday 00:00 UTC, execution Monday 01:00 1h close; long best bucket / short worst; beta-neutral (90-d beta shrunk 0.6 beta + 0.4), short gross <= 50 %, <= 15 % per short name; squeeze buy-stop at m sigma_week clipped 10-30 %; costs maker entries 2.0 + 1.3 bp, taker exits 5.5 bp + tier slip 2/6/16 bp, stops +10/25/60 bp; funding both ways. Results above; IS costs + funding 20-24 % of price P&L; all-taker sensitivity IS/HO 0.42/-0.35, 0.66/-3.17, 0.75/-1.88. H-XSD-4 live 1x1: ~$20 legs, 9.5 % stops, $2 worst case; IS maxDD -$15.6, HO -$7.9; stop rate ~50 % IS / 39 % HO. TRISK base spec A: IS Sharpe 0.65 (2,039 trades), HO 1.48 (154 trades); comparators (equal IS risk): fixed 2 names IS 0.66 / maxDD -20.2, HO 1.90 / -8.7; fixed 3 names 0.68 / 1.66. CVaR5 (TRISK-1): IS -2.27 -> -2.24, HO -1.94 -> -2.77. Book delta Sharpe: TRISK-1 +0.15 IS / -0.34 HO, TRISK-2 +0.24 / -0.03 (vs unconstrained spec A).
- **Issues:** (1) Registration and results share commit e3d9d2a; pre-registration rests on the YAML header/diary. (2) Ledger XS component "XSD k 20" ("DSR (N = 12), then N = 20 (12 + 8)") omits H-XSD-3's separate 8-cell grid (12 + 8 + 8 = 28 cells, plus H-XSD-4). (3) TRISK verdict uses the selected cell while the gate cards evaluate the overlay stream itself (process note §7). (4) H-XSD-3 membership look-ahead / survivorship (disclosed). (5) $2 worst case exceeded in 27 of 198 IS episodes (max $2.29).

## XSEQ (US stock cross-sectional momentum / reversal / RSI; Bybit stock-perp L/S)

- **Programme / families / ids / registration / report:** XSEQ; registry family labels XSEQ-S1 (H-XSEQ-1..3) and XSEQ-S2 (H-XSEQ-S1); 4 ids. Draft 8e48bee (2026-12-20 21:49 UTC, "before any statistic"), registration 24ed23b (2026-12-20 22:51 UTC) with operational-clarification block; rows 23:52 `[git; xseq intro]`. Reports: research/reports/xseq_2026-12-21.md, xseq_tables_2026-12-21.md.
- **Economic motivation (as registered):** user: "cross-sectional momentum for stocks, considering future expected outperformance relative to the index ... RSI ... since correlation between assets is lower". H-XSEQ-1 "Reference effects on the long panel before restricting to the tradable U_BY set"; H-XSEQ-2 the user's RSI relative-strength idea; H-XSEQ-3 "future expected outperformance vs the index"; H-XSEQ-S1 "Implementable version on the venue we trade". Priors on record: FUNDX UMD +0.16 %/month (weak); crypto XS books fail (XSEW) `[XSEQ.yaml header]`.
- **Primary hypothesis/hypotheses:** none marked (inside H-XSEQ-S1 the "registered primary = the H-XSEQ-3 score"). Headline:
  - H-XSEQ-1 (prior 0.45): monthly decile L/S on U_US, 12-1, residual 12-1, industry 6-1, VW and EW, net > 0 at 5 bp/side; NW(3) t, FM with size; Holm over 6 cells; supports iff >= 1 cell Holm p < 0.05 IS with HO spread > 0; contradicts iff all negative p < 0.05.
  - H-XSEQ-2 (prior 0.4): weekly 1-week reversal and XS-RSI(14) on ln(P/index), ln(P/sector) predict next-week relative return beyond 12-1 and size; FM, NW, two-sided, Holm; supports iff >= 1 Holm p < 0.05 IS and keeps sign HO.
  - H-XSEQ-3 (prior 0.4): ridge expected-outperformance score OOS rank IC > 0 and calibrated; purged monthly WF; Holm over horizon x universe; supports iff Holm p < 0.05 on U_US IS and HO IC > 0.
  - H-XSEQ-S1 (prior 0.2): index-hedged quintile L/S on U_BY at the D+1 open, net of Bybit fees, spread model, funding; std rule (net > 0 Holm p < 0.05 IS, HO same sign t >= 1, DSR >= 0.95, PBO < 0.5, beats index-hedged baseline); DSR over 14 variants; gated on H-XSEQ-1/2/3.
- **Data and sample:** STOCK SCANNER (read-only) daily total-return closes and opens; U_US = FUNDX eligibility (close >= 5, >= 250 sessions, 21-d median dollar volume >= 1M, PIT mcap >= 300M), 753..2,652 names, 192 month-ends 2010-12..2026-11, 832 weeks; U_BY = U_US members mapping to 228 Bybit US stock perps (193 map; mean 125). IS monthly 186 months 2011-01..2026-06; ridge OOS from 2016-01; HO 5 months / 22 weeks. In-house VW index (never SPY); QQQ hedge `[xseq §1; L2387]`.
- **Key numbers:**
  - H-XSEQ-1: IS 12-1 VW +1.09 %/month (t 2.11, p_one 0.018, Holm 0.092), EW +0.71 % (t 2.18, Holm 0.092), residual VW +0.13 (t 0.35), industry VW -0.07 `[L2387; xseq §2]`; HO 12-1 VW -8.32 %/month (t -1.74), residual VW -5.78 (t -3.28), industry VW -7.55 (t -3.52) `[L2388]`.
  - H-XSEQ-2: IS rev vs index FM -7.0 bp/week per rank-sd (t -2.98, Holm 0.009), rev vs sector t -3.09 (Holm 0.008), XS-RSI vs index -4.4 bp (t -2.3, Holm 0.021), vs sector (t -2.6, Holm 0.021) `[L2389; xseq §Bottom line 2]`; HO all four slopes positive (rev_idx FM t 0.44) `[L2390]`.
  - H-XSEQ-3: IS weekly U_US IC +0.016 (t 2.47, Holm 0.028), calibration slope 0.90; monthly U_US +0.0147 (t 1.00, Holm 0.48) `[L2391; xseq §4]`; HO weekly U_US +0.022 (t 1.21, p 0.12), U_BY +0.074 (t 2.43); monthly U_US +0.060 (t 1.52) on 5 dates `[L2392]`.
  - H-XSEQ-S1: selected score_M IS -0.328 %/week (t -3.13, Sharpe -0.83), HO +0.310 %/week (t 0.73, 22 weeks); DSR 1.48e-14 (N 14, SR0 ann 1.11, skew -5.32, kurt 91.6); PBO 0.072; vs baseline IS diff -0.268 %/wk (p(diff <= 0) 0.962) `[L2393; xseq_tables T4]`.
- **Verdict per segment:** H-XSEQ-1 inconclusive / inconclusive; H-XSEQ-2 supports / contradicts (sign flip); H-XSEQ-3 supports / inconclusive; H-XSEQ-S1 inconclusive / inconclusive. §3a: none (12-1 VW IS p 0.018 but HO negative; only positive U_BY book 12-1 M +0.047 %/wk, t 0.71). DSR 1.48e-14 (N 14).
- **Conclusion (report):** "Nothing is promoted ... cross-sectional momentum / RSI on the Bybit US stock perps is not a tradable edge at our costs and with the conservative funding assumption; the user's RSI intuition maps onto the 1-week reversal ... sign-flipped in the holdout" `[xseq §7]`.
- **Strategy backtests:** U_BY books: 14 variants (7 signals x weekly/monthly), EW quintiles at 0.5/0.5 gross, QQQ hedge by trailing 252-d beta, fills D+1 open; costs taker 5.5 bp + DCXT half-spread (median 9.0 bp, QQQUSDT 2.1 bp); funding realised 8h prints from launch (2026) else 10 %/yr on long notional. score_M: IS -0.328 %/wk (Sharpe -0.83), HO +0.310; IS decomposition gross -7.0, cost -1.4, funding -9.0 %/yr. mom_M (12-1 monthly): IS +0.047 %/wk (t 0.71, Sharpe +0.17), gross +9.5 %/yr, HO -0.291 %/wk (t -0.52). score_W: IS -0.351 (t -5.07), HO +0.129. Baseline QQQ-hedged EW U_BY basket IS -0.091 %/wk (t -1.98), HO -0.063. U_US reference score L/S (5 bp): M IS +0.215 %/month (t 1.06), W +0.038 %/week (t 0.89). Maker sensitivity score_M IS -0.305 / HO +0.322. Jan-2021 GME squeeze cost the monthly book 30 % of NAV on 2021-01-27. Max DD, ES5, hit: not reported. Book delta Sharpe: not reported.
- **Issues:** (1) Bottom line phrase "vs the QQQ-hedged EW U_BY basket -0.27 %/week" is the IS difference (-0.268); the baseline itself is -0.091 %/wk (§5 / tables). (2) Report says HO 22 weeks; tables show 23 weeks for weekly variants, 22 for monthly. (3) Data-quality finding: FUNDX PIT market caps contain share-count unit errors (505 of 336,236 rows dropped); FUNDX factor table and its "UMD +0.16 %/month" prior should be recomputed. (4) Ledger XS regex covers XSEQ-S\d tested ids but XSEQ's 14-variant DSR grid is not a declared component. (5) Survivorship: no delisted US names before 2024-11; U_BY is a 2026 attention selection.

## XSX (cross-sectional momentum multiverse, sectors/clusters, XS-RSI)

- **Programme / families / ids / registration / report:** XSX; registry family labels XSX-S1 (H-XSX-1..5) and XSX-S2 (H-XSX-S1, S2); 7 ids. Draft b043a55 (2026-12-20 20:14 UTC), registration cf5366e (2026-12-20 20:25 UTC, "before any XSX statistic"); rows 23:41 `[git]`. Reports: research/reports/xsx_2026-12-20.md, xsx_tables_2026-12-20.md, CSVs research/reports/xsx_2026-12-20/ (xsx_spec_curve.csv, xsx_specs.csv, xsx_robust_region.csv).
- **Economic motivation (as registered):** user: "could cross-sectional momentum have a tradeable signal given a certain permutation in strategy rules? Can we generalise concepts ... throughout crypto sectors ...? Could we use the cross-sectional RSI to determine relative strength and weakness in correlated assets?" Priors on record: XSEW XSMOM books negative, xs_v3 = low-vol ranking, token map PC1 low-vol vs alts, sectors weak organisers `[XSX.yaml header]`.
- **Primary hypothesis/hypotheses:** none marked. Headline:
  - H-XSX-1 (prior 0.2): specification curve of 5,184 specs vs 500 date-wise permutation null (turnover-matched primary); statistics median net Sharpe and share > 0, per sign half, Holm over 2; supports iff for >= 1 sign both statistics exceed null p95 IS (Holm) and HO median net Sharpe > 0; contradicts iff both below null p5 for both signs.
  - H-XSX-2 (prior 0.35): robust region, deviation-coded OLS on the spec curve, permutation p, Holm over levels; supports iff >= 1 level passes IS and keeps sign HO; contradicts iff no level significant IS.
  - H-XSX-3 (0.3) sector/cluster DerSimonian-Laird; H-XSX-4 (0.3) group vs within-group FM; H-XSX-5 (0.25) XS-RSI beyond relative return; H-XSX-S1/S2 (0.15) stage-2 books (std rule, DSR trials 5,184), gated.
- **Data and sample:** Bybit USDT perps, DCX PIT liquidity tiers T1-T3 (30 names/day, 166 perps ever, delisted included; T4 for clusters/descriptive); ALTWK 15m klines -> 1h; decisions every 4h from 2025-03-01; IS 487 days, HO 170 days (to 2026-12-17); costs 5.5 bp taker + ALTWK half-spread; funding `[xsx §Design]`.
- **Key numbers:**
  - H-XSX-1 momentum: IS median net SR +0.156 vs null p95 -0.303 (p 0.002), share > 0 0.564 vs 0.395 (p 0.002), Holm 0.004; HO median 0.000 (p 0.854), share 0.291 (p 0.250) `[L2373; L2374]`. Reversal IS median -1.021. Only 1.5 % of momentum specs individually NW t > 1.96.
  - H-XSX-2: no level Holm-significant positive; sign=mom +0.547 (Holm 0.114); reb=4h -0.688 (Holm 0.050); R^2 0.55 IS / 0.21 HO; grand mean net SR -0.60 IS / -0.42 HO `[L2375; xsx §H-XSX-2]`. PBO 0.311; IS-best spec DSR 0.009 (N 5,184) `[xsx_tables §Overfitting]`.
  - H-XSX-3: 0 of 12 cells pass; largest pooled IC residual 14 d at 7 d +0.046 (p 0.10, I^2 0.14) `[L2377]`. H-XSX-4: IS sector group t 0.12, within t -0.22; cluster -0.49 / -0.37 `[L2379]`. H-XSX-5: smallest IS p 0.41 `[L2381]`.
  - Funding: non-cluster LSQ medians IS gross 7.7, funding +7.8, cost 9.4 bp/day vs HO 5.2, +0.8, 9.4 `[xsx §Short answer 2]`.
- **Verdict per segment:** H-XSX-1 supports / inconclusive; H-XSX-2 inconclusive / inconclusive (strict reading: contradicts IS); H-XSX-3 inconclusive / inconclusive; H-XSX-4 contradicts / inconclusive; H-XSX-5 inconclusive / inconclusive; H-XSX-S1, S2 not run (gate), inconclusive / inconclusive `[L2373..L2386]`. §3a: none flagged. DSR 0.009 (N 5,184) for IS-best spec.
- **Conclusion (report):** "XS momentum ranks in the right direction, but after costs, and without the 2025 funding carry, no rule permutation in this space is a standalone book. Reversal rules should not be used as XS books. The XS-RSI is not worth a feature slot beyond relative return."
- **Strategy backtests:** Multiverse: ranking {raw, vol-scaled, BTC-residual, XS-RSI} x lookback {1,3,7,14,30,60 d} x skip {0,1 bar} x book {LSQ dollar+beta-neutral with BTC hedge, LO top quintile minus EW, RW rank-weighted} x weighting {EW, 1/sigma} x rebalance {4h,1d,7d} x neutrality {none, sector, cluster} x sign; taker fills at decision close; constant weights between rebalances. IS-best spec (vol-scaled 7 d, LSQ, EW, 7d rebalance, no neutrality, momentum): net SR IS +2.51 (NW t 2.696), HO +0.91 (t 0.662); gross bp/day 47.4 IS / 25.3 HO; cost 3.3 / 3.6; funding +16.1 / +1.8 bp/day `[xsx_specs.csv row vs,7d,0,LSQ,EW,7d,none,mom]`. Median net SR by rebalance (momentum, non-cluster): 4h -0.13 / -0.42, 1d +0.34 / +0.05, 7d +0.54 / -0.46. Stage 2 books not run. Max DD, ES5, hit, book delta Sharpe: not reported.
- **Issues:** (1) H-XSX-2 verdict reading ("literal") "was chosen after seeing the numbers; the strict reading (contradicts IS) is stored alongside it". (2) Cluster-neutral third of the multiverse is flat for the whole HO (registered 0.6 cut), pulling HO medians to exactly 0. (3) Ledger: XS family N = 60 (XSD 20 + 40 tested ids) with no XSX component, while XSX's own DSR uses N = 5,184. (4) IS-best spec numerically meets §3a p < 0.15 with same-sign HO, but it is the max of 5,184 (DSR 0.009); report predates §3a and does not flag it. (5) Sector map static (not PIT).

## XSEW (hierarchical-EWMA cross-sectional trend ranking)

- **Programme / families / ids / registration / report:** XSEW; family XSEW; 24 ids (H-XSEW-1..22 tested; H-XSEW-F1, F2 forward). Registration `research/hypotheses_pending/XSEW.yaml` header "registered 2026-12-14 ~11:20 UTC, BEFORE any XSEW statistic"; F1/F2 in XSEW_F.yaml registered after the results. Single git commit 38e0eca (2026-12-14 12:02 UTC) carries registration and results (rows 11:56) `[git]`. Report: research/reports/xsew_2026-12-14.md.
- **Economic motivation (as registered):** user idea: hierarchical EWMA across timeframes, rank uptrends (slope > 0, price above EWMA) and downtrends, with/without vol breakout, long strongest uptrends / short downtrends. Mechanism (H-XSEW-1): "Slow diffusion of information and herding across perps: names in aligned uptrends keep attracting flow ... the state filter avoids ranking names that merely spiked." Prior for positive net L-S low (0.10-0.20) given WS08-15, TF-9, XS1, XSD `[XSEW.yaml header]`.
- **Primary hypothesis/hypotheses:** PRIMARY config fixed ex ante = H-XSEW-1: U_PIT, H2e, B0, q 5, daily, EW, dollar-neutral, S-mode; mean daily P&L net of fees and funding > 0 (prior 0.12). Test: NW(5) one-sided t on daily net stream; Holm over {1,2,3}; verdict (D7a) supports iff IS Holm p < 0.05 AND HO same sign one-sided p < 0.05; contradicts iff IS point estimate wrong side. Trial count N = 3,015 for DSR; selection sets S_1d / S_4h (616 each); CPCV/PBO/SPA in H-XSEW-12..18.
- **Data and sample:** Lake Bybit linear 1h bars + funding, as_of 2026-12-14; U_PIT = crypto perps >= 90 d, 30-d median turnover >= 20M USD, top 15 by mean turnover (median 14 names, from 2021-09-28); U_L 23 perps; T 16 TradFi perps (descriptive); U_IX 196 survivors daily. IS 1,737 days; HO 2026-07-01..12-12 (165 days) `[xsew §Data]`.
- **Key numbers:**
  - H-XSEW-1: IS net mean -0.000331/day, NW t -2.47, Sharpe -1.166, -12.1 %/yr `[L1890]`; HO -0.000676/day, t -1.66, Sharpe -2.601, -24.7 %/yr `[L1891]`; gross IS Sharpe +0.10; fees 13.2 %/yr.
  - H-XSEW-7 (vs XSMOM30): IS diff -1.225 Sharpe (t -2.44) `[L1908]`; HO -0.906 (t -0.47) `[L1909]`. H-XSEW-8 (multi-TF vs 1d): IS -1.210 (t -4.23) `[L1911]`. H-XSEW-11 (vs zoo_ew): IS -1.136 (t -2.72) `[L1917]`.
  - H-XSEW-9 (breakout confirmation): passes only via 4h Keltner: IS +0.066 (t 2.82, Holm 0.033), HO +0.123 (t 3.92, Holm 0.0006) `[L1920; L1921; xsew §Breakout]`; mean Keltner 4h book net SR -0.97 IS / -2.66 HO.
  - H-XSEW-12/13/14: CPCV median OOS path SR -0.61 (0/9 > 0) `[L1923]`; PBO 0.585 (1d), 0.406 (4h) `[L1926]`; IS-best DSR 0.013 at N 3,015 (SR ann 0.542, SR0 1.546), 0.037 at N 616 `[L1928]`; SPA p 0.503, RC 0.639 `[L1931]`.
  - Other ids:

    | id | IS | HO |
    |---|---|---|
    | H-XSEW-2 (4h) | contradicts, t -7.06 [L1893] | contradicts, t -4.80 [L1894] |
    | H-XSEW-3 (U_L) | contradicts, t -2.14 [L1896] | contradicts, t -2.81 [L1897] |
    | H-XSEW-4 LO vs EW | contradicts, t -0.11 [L1899] | contradicts, t -0.65 [L1900] |
    | H-XSEW-5 bottom q | contradicts [L1902] | inconclusive [L1903] |
    | H-XSEW-6 LO alpha vs BTC | contradicts, alpha -10.0 %/yr, beta 0.52 [L1905] | contradicts, beta 0.61 [L1906] |
    | H-XSEW-10 | contradicts, t -1.70 [L1914] | inconclusive [L1915] |
    | H-XSEW-15/16/17/18 | inconclusive [L1931/L1934/L1937/L1940] | inconclusive (18: IS only) |
    | H-XSEW-19 trend vs range regimes | inconclusive, t 0.83 [L1942] | supports, t 2.61 [L1943] |
    | H-XSEW-20 funding cost | contradicts, t 0.54 [L1945] | inconclusive [L1946] |
    | H-XSEW-21 TradFi | inconclusive, 25 days [L1948] | inconclusive [L1949] |
    | H-XSEW-22 IX breadth | inconclusive, t 1.06, p 0.144 (n 1,187) [L1951] | inconclusive, t 0.07 [L1952] |
    | H-XSEW-F1, F2 (forward) | no rows; scored from 2026-12-15, AS_OF >= 2027-03-15 | |
- **Verdict per segment:** H-XSEW-1 contradicts / contradicts (pooled contradicts [L1892]). §3a: none flagged by the report (predates 3a). DSR 0.013 (N 3,015) for IS-best config; primary DSR not reported.
- **Conclusion (report):** "The hierarchical-EWMA trend-state long-short book loses money net of costs, in both segments"; "The ranking adds nothing over plain cross-sectional momentum"; "The hierarchy hurts"; breakouts "do not rescue trend following here; they only reduce how much it trades"; "Nothing is promoted."
- **Strategy backtests:** S-mode: long top q with score > 0 (and breakout +1), short bottom q with score < 0; q {3,5}; rebalance 4h/1d, execution next 1h close; EW or 1/sigma; DN or BTC-beta-neutral; costs taker 5.5 bp + tier slip 2/6/16 bp, funding every settlement; maker 2.0 + 1.3 bp sensitivity; simple returns not compounded. Primary: IS Sharpe -1.17 / HO -2.60, IS net -12.1 %/yr, fees -13.2 %/yr, BTC beta -0.01 / +0.02; by year 2021Q4 +1.35, 2022 -1.30, 2023 -2.01, 2024 +0.16, 2025 -2.45, 2026 -1.43. 4h version gross +0.58, net -3.44 (fees 40 %/yr). H0 S (1d only): +0.32 / -2.06. XSMOM30 X +0.06 / -1.69; TSMOM30 S LO +0.14 / +1.71. IS-best (H0 + Keltner 1, q5, EW, DN): +0.54 IS, HO -1.60. IX H0 q5: +0.60 IS (t 1.06) / +0.13 HO. Sensitivities: zero delay -1.04 / -1.85; maker -0.34 / -1.47; slower EWMA -0.54 / -0.56. Capacity ~$2.4-2.7M gross. Max DD, ES5, hit: not reported. WF: anchored WF OOS SR -0.47 vs EW grid -0.83 (1d). Book delta Sharpe: not reported.
- **Issues:** (1) Registration and results share commit 38e0eca; F1/F2 registered after results (stated). (2) H-XSEW-9 "supports" mostly mechanically via turnover; frozen constant-vol statistic blew up (~±1e4) in sparse cells (diary mistake). (3) Ledger: XSEW is in TREND's regex with no component; XSEW's own N = 3,015 is not declared. (4) H-XSEW-22 numerically meets §3a (IS one-sided p 0.144, HO same sign +0.13) but is survivorship-capped (IX survivors, membership snapshot) and not flagged. (5) Report text count: 64 rows = 20 ids x 3 + 2 single-segment ids x 2 (consistent with registry).


## IX (intraday trend 1m-4h, token quality score, downside grid, impact)

**Programme / families / ids / registration / report:** IX (agent IX, 2026-12-05). Families ix_quality (H-IX-1..9), ix_trend (H-IX-10..16), ix_grid (H-IX-17..19), ix_impact (H-IX-20..22), ix_fwd (H-IX-23..24, forward-only). 24 ids (22 tested, 2 forward-only untested). Registration: H-IX-1..22 `[commit c4390ae]` 2026-12-05 17:11 UTC ("before any outcome"; result rows 20:40); H-IX-23/24 `[commit 7680926]` 2026-12-05 20:45, registered after the IX results, forward window 2026-12-06..2027-02-28 (H-IX-24 post hoc, "one extra trial"). No D-IX-* ids. Report `research/reports/ix_2026-12-05.md`; pending `IX.yaml`, `IX_b.yaml`. 40 result rows L1233-L1272.

**Economic motivation (as registered):** Asked by the user after stopping MM; that day's MM losses came from thin tokens trending hard (UAI, CKB, BTW) `[IX.yaml header]`. Quality score: "Thin, young, illiquid, high-vol, persistently losing tokens attract supply (unlocks, emissions, sellers) and are the first to be sold in de-risking; lottery demand (high RV) predicts low returns (Bali-Cakici-Whitelaw)... Against: short-horizon reversal and squeezes of crowded shorts" `[H-IX-1 rationale]`. Trend: the user's literal question "find a model that has been performing well on the 1-minute time frame"; prior low given H-NN6 (1m AUC ~0.505), PX (1m lead-lag +0.2 bp vs 4 bp costs), TR (fast 1-5 d TSMOM leg ~0 after costs) `[IX.yaml header; H-IX-10/11 rationale]`. Grid: weak tokens in downtrends bounce and fade; maker shorts above an AR forecast centre with a squeeze stop `[H-IX-17]`. Impact: expected liquidity at order arrival sets impact; square-root law universal `[H-IX-20/21]`.

**Primary hypothesis/hypotheses:** none marked (registration and report give a verdict table only). Headline ids:
- H-IX-1: mean daily Spearman IC(S at d 00:00, next-day relative log return) < 0; NW lag 5, one-sided; Holm within ix_quality per segment; fixed rule, clean_holdout = whole clean period 07-01..END; supports iff HO Holm p < 0.05 and IS IC < 0; prior 0.4.
- H-IX-5: daily short D10 / long EW universe, taker costs + funding, mean daily net log return > 0; NW lag 5; prior 0.3.
- H-IX-10: best of 240 trend trials chosen on discovery (>= 2,000 trades) has validation net bp/trade > 0; NW lag H/5+12; DSR N = 240 reported; SELECTED (HO = validation only); prior 0.15.
- H-IX-11: pure 1m TSMOM_5 / H 5 min / no filter / taker net > 0; NW lag 12; prior 0.05.
- H-IX-17: D10 downtrend grid daily P&L > 0 in validation; NW lag 3; DSR N = 8 (and program N); prior 0.3.
- H-IX-21: aggregate 1m impact exponent delta < 1; day-block bootstrap B 1000 (seed 20261205); flow-only; prior 0.8.
Verdict rule (all): HO supports iff one-sided Holm p < 0.05 AND IS estimate on registered side; contradicts iff opposite raw one-sided p < 0.05 `[IX.yaml header]`.

**Data and sample:** Bybit public v5, 198 USDT perps (200-perp universe snapshot 2026-12-05 16:23 UTC minus SPYUSDT, XAUT, PAXG; survivorship of today's list stated). 1m klines 2026-06-01..2026-12-05 17:00 UTC; 1d klines from 2023 (panel 2024-01-01..); funding and 4h OI from 2026-04-17; lake flow_1m from 2026-11-07 (104 streamed symbols) `[ix §Data]`. IS: daily panel 2024-01-01..2026-06-30, 1m tests June 2026. HO: discovery 07-01..11-13, validation 11-14..12-05 17:00 (21.7 days, includes crash, BTC -17% in last 24 h). Costs: taker 5.5 bp/side + half-spread + 1 bp floor (median round trip 15.8 bp liquid / 21.8 bp thin), maker 2 bp, stops at bar high + half-spread + 10 bp, funding booked `[ix §Data]`.

**Key numbers:**
- H-IX-1: IS IC -0.0335 (t -5.55, n 912, Holm p 1.1e-7) `[L1233]`; HO -0.0365 (t -3.60, n 157, Holm p 0.00078; disc -0.0323 t -2.86, val -0.0636 t -2.70) `[L1234]`.
- H-IX-2 (7d): IS -0.0601 (t -4.24) `[L1235]`; HO -0.0790 (t -4.00, Holm p 0.00019) `[L1236]`. H-IX-3 (4h): IS -0.0230 (t -3.12) `[L1237]`; HO -0.0255 (t -5.20, Holm 7.0e-7) `[L1238]`. H-IX-4 (1h): IS -0.0156 (t -4.26) `[L1239]`; HO -0.0161 (t -6.67, Holm 1.1e-10) `[L1240]`.
- H-IX-5: IS -0.140%/day (t -2.17, Sharpe_ann -1.34, maxdd -1.559) `[L1241]`; HO -0.410%/day (t -1.42, p_lt 0.077, Sharpe_ann -1.99, maxdd -0.465; disc -0.548%/d t -1.64; val +0.488%/d t +1.42, funding -0.303%/d in val) `[L1242]`.
- H-IX-7 (squeeze rate D10 - rest): IS +2.43 pp (t 8.03; 6.41% vs 3.76%) `[L1245]`; HO +3.38 pp (t 5.58; val +6.18 pp) `[L1246]`.
- H-IX-10: pick BRK60|H5|F2|LIQ|maker; IS (June, descriptive) -13.8 bp (t -5.09) `[L1251]`; validation -24.0 bp per decision (t -4.67), per trade gross -16.9, cost 9.8, net -26.6 bp (1,714 trades); disc net -12.7 bp; DSR(disc) 0.0; 0 of 240 trials positive net in discovery `[L1252]`.
- H-IX-11: IS -21.0 bp (t -114.3; gross -0.42, cost 20.59 bp; 1,519,519 trades) `[L1253]`; HO -20.8 bp (t -346.0; disc gross -0.35, 6.93M trades) `[L1254]`.
- H-IX-13: IS -28.3 bp (t -4.93) `[L1257]`; HO -21.5 bp (t -8.67; val -3.9 bp t -0.33, val gross +21.6 bp) `[L1258]`.
- H-IX-15 ridge IC: IS +0.0324 (t 4.71) `[L1260]`; val +0.0276 (t 6.25, alpha 1e5) `[L1261]`. H-IX-16 traded: IS -8.4 bp (t -0.53) `[L1262]`; val -54.9 bp (t -2.03; 1,748 trades, long -49.4, short -74.8 bp) `[L1263]`.
- H-IX-17 grid (k 1, m 1, J 5): IS -0.0162 (t -1.29) `[L1264]`; val -0.0365 daily (t -2.46); 328 sessions, mean -0.27%, median 0.00%, q01 -4.2%, worst -5.3%, stop rate 28.4%, short-and-hold +1.13%; DSR(pick) 5.6e-23 `[L1265]`.
- H-IX-20 depth forecast: DM t -31.9, MSE 0.01499 vs 0.01661 `[L1270]`. H-IX-21: delta val 0.33 [0.3095, 0.35], disc 0.30 [0.27, 0.34] `[L1271]`. H-IX-22: R2 depth 0.0075 vs volume 0.165, DM t +1.50, Holm p 0.933 `[L1272]`.

| id | IS | HO | note |
|---|---|---|---|
| H-IX-6 weekly persistence | inconclusive (-0.015, t -1.26) L1243 | inconclusive (-0.017, t -1.10) L1244 | wrong sign |
| H-IX-8 ridge-weighted S | inconclusive (-0.0095, t -0.78) L1247 | supports (val -0.0762, t -3.41, Holm 0.0013) L1248 | selected |
| H-IX-9 funding -> 1d | inconclusive (+0.013) L1249 | inconclusive (+0.0074) L1250 | wrong sign |
| H-IX-12 HTF filter | inconclusive (-0.63 bp) L1255 | inconclusive (-0.41 bp; val +3.13) L1256 | |
| H-IX-14 flow confirmation | n/a | inconclusive (-0.11 bp, t -0.14) L1259 | flow-only |
| H-IX-18 quality filter on grid | inconclusive L1266 | contradicts (-0.0017, t -2.16) L1267 | |
| H-IX-19 grid vs short-and-hold | inconclusive L1268 | contradicts (-0.0107, t -1.88) L1269 | disc +0.0036 (t 1.91) |
| H-IX-23/24 | forward-only, no rows | read 2027-02-28 | forward_reads.yaml status running_passive |

**Verdict per segment:** H-IX-1..4 supports / supports; H-IX-5 contradicts / inconclusive (HO p_lt 0.077 in the wrong direction for the registered claim); H-IX-7 supports/supports; H-IX-10, -11, -13 contradicts/contradicts; H-IX-15 supports/supports; H-IX-16 inconclusive/contradicts; H-IX-17 inconclusive/contradicts; H-IX-20, -21 HO supports (flow-only). Section-3a tier: no tradable strategy qualifies (all P&L tests negative); no 3a flag in report. DSR: selected trend trial 0.00 at N = 240; selected grid 0.00 at N = 8; program total "about 260 trials" `[ix §Trials and deflation]`.

**Conclusion (report):** "Nothing here is a strategy to trade." No 1m-4h trend edge; the quality score "works as a ranking and as a risk flag, not as a short book"; the grid loses in every variant and block; impact is concave (delta 0.33) and a slippage function is delivered `[ix §Bottom line]`.

**Strategy backtests:** short D10 vs EW (H-IX-5); 240 intraday trend trials (best H-IX-10; fixed H-IX-11, H-IX-13); ridge with cost hurdle (H-IX-16, 1,748 val trades); downside grid (H-IX-17: sessions at 4h closes on D10 tokens in downtrend, AR(1) centre, t-GARCH spacing k·j·σ_1h, J maker sell levels with >= 1 bp trade-through fills, buy-backs m·σ, stop (J+1)·k·σ or +8%, exit 24 h; 8 variants; disc 1,575 sessions mean -0.23%, val 328 sessions mean -0.27%) `[ix §3]`. Walk-forward: discovery-select / validation-test (single split). Hit rate, ES5, annual return/vol: not reported. Book delta Sharpe: not reported. Sizing note: D10 short worst session loss 14% of notional => max $14 notional at $2 risk `[ix §5]`.

**Issues:** (1) Ledger: ix_trend is in TREND, ix_quality/grid/impact/fwd in XS, but trials.yaml has no IX component, so IX's 240 trend trials and 8 x 3 grid variants (program ~260) are not in either family N (ledger counts only the 22 tested ids). (2) H-IX-5 IS row has maxdd -1.559 (cumulative log units, >100%), unit not stated. (3) H-IX-10 pick was a maker variant, so the registered long/short and BTC-beta split was not produced (disclosed §6.5). (4) Debug runs on ~38 symbols before the full run; impact study run in full early and its slippage law switched after H-IX-22 (as registration prescribed) `[ix §6]`. (5) META2 (D-META2-9, L3788) lists H-IX-1..4 as "cross-section" survivors.

## FPT (first-passage / touch probabilities ladder)

**Programme / families / ids / registration / report:** FPT (agent FPT). Families fpt_base (H-FPT-1..3), fpt_net (4-6), fpt_dir (7-8), fpt_lvl (9-10), fpt_arch (11-12), fpt_mi (13), fpt_jepa (14), fpt_dec (15), fpt_s3 (16-22). 22 ids; tested 13 (1-6, 16-22); H-FPT-7..15 registered, untested (no rows). Registration: H-FPT-1..15 `[commit 4ee56d1]` 2026-12-06 11:05 UTC (rows from 11:44); H-FPT-16..22 + amendment A1 registered per diary 2026-12-07 22:56 UTC, first committed in `[commit b109ac3]` 2026-12-08 02:00 together with results. No D-FPT-* ids. Reports: `fpt_stage0_2026-12-06.md`, `fpt_label_audit_2026-12-06.md` (descriptive), `fpt_s1s2_2026-12-06.md`, `fpt_s3_2026-12-07.md`; pending `FPT.yaml`, `FPT_S3.yaml`. Rows L1281-L1283, L1304-L1312, L1379-L1392.

**Economic motivation (as registered):** user direction to forecast sparse facts ("it touches A with x %, B with y %; A first with w %, B first with z %") instead of the path; structure added one step at a time, each kept only if it beats the previous step AND the linear benchmark `[FPT.yaml header; stage0 §0]`. S0: "Window returns are fat-tailed... with a variance mixture the reflection principle survives" `[H-FPT-1]`; S1: predictable range beyond desk sigma (vol clustering, jumps, intraday seasonality, funding/OI) is linear-first `[H-FPT-2]`; S3a: label audit found hourly close-to-close vol biased and ~3x noisier than range estimators `[H-FPT-16]`; H-FPT-21: forward scorer must run on 1h bars only `[H-FPT-21]`.

**Primary hypothesis/hypotheses:** none marked. Headline ids (ladder steps): H-FPT-1 (S0, ANALYTIC-T TLS < ANALYTIC-N; prior 0.75), H-FPT-2 (S1, GLM-L < ANALYTIC-T; prior 0.85), H-FPT-4 (S2 network beats previous step and GLM-L, IUT; prior 0.30), H-FPT-16 (GLM-L+RV < GLM-L; prior 0.6), H-FPT-21 (bar-only GLM-L/1h < t mixture, IS/HO and 90-day forward; prior 0.8). Test: per-UTC-day mean of row TLS difference, NW lag 5, one-sided. Stage A: purged embargoed blocked 5-fold CV on IS (24 h purge/embargo), 3 seeds for networks; pass = IUT p < 0.05 AND deflated p < 0.05 (deflated over all FPT trial rows; amended by A1 to per-hypothesis grid N, N = 1 for 16-22). Stage B: one clean_holdout read per stage-A passer; one LORD++ stream (q 0.05, W0 q/2); Holm within family. HO supports iff LORD++ rejects AND Holm confirm p < 0.05 AND IS on registered side. Forward gate 60/90 days before desk use `[FPT.yaml header lines 49-77; FPT_S3.yaml A1]`.

**Data and sample:** universe L, 23 Bybit linear perps; hourly origins; NNX/NNE panel inputs (59 used, 60 registered). IS: origins with t + 24 h <= 2026-07-01, 2021-05-25..2026-06-30, 898,436 origins, 1,863 days. HO: 2026-07-01..2026-12-04 21:00, 86,618 origins, 157 days (registered end t+24h <= 2026-12-06, cut by panel snapshot 2026-12-04 22:40) `[s1s2 §3]`. 30 touch targets k in {0.5,1,1.5,2,3} x up/down x {1,4,24} h; FPS-1m from 1m backfill (S3). Label audit window 2026-11-07..12-04 (clean period, descriptive, logged) `[label_audit]`.

**Key numbers:**
- Stage-0 descriptive (IS): window t nu 3.84/3.46/3.65, c 0.731/0.719/0.795 at 1h/4h/24h; TLS Gaussian 0.4175, t-mix 0.4089 (-2.1%, daily t -21.8), best constant 0.4075; 3σ touched 6-13x more than Gaussian; down-touches 5-49% above prediction `[stage0 §0, §3]`.
- H-FPT-1: IS ΔTLS -0.00846 (t -21.22, deflated p 2.6e-34, N 3, t* 9.06) `[L1281]`; HO -0.00863 (t -5.78, p 3.7e-9, LORD α 0.0035 reject) `[L1307]`.
- H-FPT-2: IS -0.01011 (-2.5%, t -18.26, p_defl 1.8e-20) `[L1282]`; HO -0.00957 (-2.3%, t -5.07, p 2.0e-7, α 0.0042) `[L1308]`.
- H-FPT-3 (NI 0.25%): IS -0.00042 (t -1.52, p 0.065) fails `[L1283]`; HO not read (statistic computed in error: t -2.28, flagged `confirm_computed_in_error`) `[L1309]`.
- H-FPT-4: IS +0.00034 (t +0.75, IUT p 0.77; chosen s2_w128_bern; N 9, t* 14.08) `[L1304]`; HO not read `[L1310]`. H-FPT-5: aux hurts +0.00043 (t +3.04, Holm p_contra 0.0035) `[L1305]`. H-FPT-6: -0.00078 (t -1.58, p 0.057) `[L1306]`.
- Mean TLS IS CV / HO: AN 0.41753/0.42782; AT 0.40914/0.41923; GLM-L 0.39896/0.40962 `[s1s2 §0]`. ECE GLM-L HO 0.005/0.007/0.013 vs t-mix 0.017/0.026/0.025 `[s1s2 §1]`.
- H-FPT-16: IS -0.00242 (0.39637 vs 0.39896, -0.65%, t -17.71) `[L1379]`; HO -0.00369 (-0.90%, t -9.71, α 0.0017 reject) `[L1386]`.
- H-FPT-17 (FPS-1m): IS -0.00907 (t -19.82) `[L1380]`; HO -0.01405 (t -11.25) `[L1387]`.
- H-FPT-18: vs GLM-L+RV +0.00134 (t +2.82, IUT p 0.998); vs GLM-L -0.00108 (t -2.14); Holm p_contra 0.056 `[L1381]`; HO not read `[L1388]`. H-FPT-19: +0.00035 (t +1.00) `[L1382]`. H-FPT-20: not run (gate 7p18 = 1.0) `[L1383, L1390]`.
- H-FPT-21: IS -0.00998 (-2.4%, t -19.04) `[L1384]`; HO -0.00913 (-2.2%, t -5.05, α 0.0029) `[L1391]`. Forward interim (status file, not a verdict): n 21 of 90 days, est -0.00414, t -1.99, p 0.023, gain 1.12%, late_share 0.82, verdict pending `[data/research/fpt/forward/status.json as_of 2026-12-28]`.
- H-FPT-22 (NI 0.25%): IS gap +0.04%, t -6.74 `[L1385]`; HO gap +0.11%, t -2.85, Holm p 0.0088 `[L1392]`.

**Verdict per segment:** H-FPT-1, -2, -16, -17, -21, -22 supports / supports; H-FPT-3, -4, -6, -18, -19, -20 inconclusive / inconclusive (HO not read); H-FPT-5 contradicts / inconclusive; H-FPT-7..15 untested. Section-3a tier: n/a (forecasting tools, no P&L claim tested; H-FPT-15 bracket P&L untested). DSR: deflated-t rule, N = 3 (H-FPT-1..3, t* 9.06), N = 9 (H-FPT-4..6, t* 14.08), N = 1 per hypothesis for H-FPT-16..22 under A1.

**Conclusion (report):** "analytic and linear touch models confirm; the pruned hazard network adds nothing yet" `[s1s2 title]`; "range-based vol inputs confirm; the calibrated 5-seed network still does not beat the linear model" `[s3 title]`. Desk: GLM-L+RV best evidenced; bar-only GLM-L/1h forward-scored, decision earliest ~2027-03-07; no direction claim `[s3 §5]`.

**Strategy backtests:** none run (H-FPT-15 paper brackets registered, untested). All fields not reported.

**Issues:** (1) H-FPT-16..22 first appear in git in the results commit b109ac3 (02:00, after stage-A rows 01:37 and stage-B 01:56); pre-registration rests on diary entry 2026-12-07 22:56 UTC. (2) H-FPT-3 holdout statistic computed in error (disclosed; entered LORD++ with p = 1). (3) Registered 60 inputs vs 59 used (sector with no member; disclosed before scores). (4) Pooled deflation made t* = 14.1 for S2 (report flags rule as too strict) -> amendment A1. (5) Label audit read clean-period data (11-07..12-04) before S3 stage B; S3 read cites it. (6) Ledger: fpt_.+ in FORECAST, no FPT component; FPT's own trial rows (9 + pilot) not declared as k. (7) H-FPT-21 forward: 82% of forward rows flagged `late` (emitted retrospectively).

## SRZ (support / resistance zones; FPT S4 stage A, linear first)

**Programme / families / ids / registration / report:** SRZ (agent SRZ). Families SRZ (H-SRZ-1..8), SRZ_fwd (H-SRZ-F1, forward-only). 9 ids; 8 tested. Registration `[commit 5d5460b]` 2026-12-06 23:21 UTC (diary "SRZ registered" 21:46 UTC; result rows 23:17). No D-SRZ-* ids. Report `research/reports/srz_stageA_2026-12-06.md`; pending `SRZ.yaml`. Rows L1321-L1336.

**Economic motivation (as registered):** user asked for zones that "puxam a energia cinetica do preco" with touch / first-touch probabilities, and to trade only what fits the biases `[SRZ.yaml header]`. H-SRZ-1: a zone matters only if its touch rate differs from what the calibrated vol model implies at that distance; Osler (2003) order clustering at round numbers / prior extremes `[H-SRZ-1]`. H-SRZ-3: R-PX-4 (levels break slightly more than placebo) rebuilt with zones, 1m first-touch order and geometric null `[H-SRZ-3]`. H-SRZ-4..7: trader lore (confluence, first test, vol, speed). H-SRZ-8: user prefers weekend MM; does zone evidence transfer `[H-SRZ-8]`.

**Primary hypothesis/hypotheses:** report marks "the primary claim (touch: H-SRZ-1; hold: H-SRZ-3)" for the zone-card evidence grade `[srz §4]`.
- H-SRZ-1: logistic touch model (offset logit p_base = GLM-L at the zone distance, spline in log d by side) PLUS zone features has lower log loss (4 h and 24 h) than without; daily mean ΔLL, NW lag 5, one-sided; prior 0.45.
- H-SRZ-3: daily mean_zone(HOLD - p_null) - mean_placebo(HOLD - 0.5) < 0, p_null = (w+b)/(w+2b), b = 1 σ1; NW lag 5, one-sided; prior 0.4.
Validity: one pre-specified statistic per id, deflation N = 1; Holm over the 8 IS p-values; HO read once per stage-A passer, Holm over those read; forward gate 60 days `[SRZ.yaml header lines 45-50]`.

**Data and sample:** FPT hourly origins, 23 Bybit perps; zones from desk geometry rebuilt hour by hour (swings, prior day/week/month extremes, opens, vecopen leg origins, volume profile from 1h bars [deviation], round numbers); 1m backfill for touch order. IS: t + 24 h <= 2026-07-01 (1,863 days); touch rows 1,239,271; hold events 972,840 zone / 1,422,171 placebo. HO: 2026-07-01..2026-12-04 21:00 (157 days); 120,032 touch rows; 93,982 zone / 139,328 placebo events `[srz §1]`.

**Key numbers:**
- H-SRZ-1: IS ΔLL -0.000155/row (t -3.89, Holm p 0.00031; gain 0.039% 4h, 0.025% 24h) `[L1321]`; HO -0.000165 (t -1.22, p 0.112) `[L1322]`.
- H-SRZ-2: IS touch 84.5% vs p_base 84.9%, -0.52 pp (t -3.90, Holm p_contra 0.00029) `[L1323]`; HO not read `[L1324]`.
- H-SRZ-3: IS -0.56 pp (t -7.82, Holm 1.8e-14; zone hold 50.2% vs null 51.1%, placebo 49.6%) `[L1325]`; HO -0.87 pp (t -5.22, Holm 2.7e-7; zone 50.5% vs null 51.1%, placebo 50.2%) `[L1326]`.
- H-SRZ-4 conf coef IS -0.0334 (z -5.06) `[L1327]`; HO not read (joint-fit exposed -0.063, z -3.17) `[L1328]`. H-SRZ-5 first-test IS -0.0593 (z -4.30) `[L1329]` (HO exposed -0.116, z -2.68) `[L1330]`. H-SRZ-6 +0.0087 (z 1.28) `[L1331]`. H-SRZ-7 -0.0014 (z -0.19) `[L1333]`.
- H-SRZ-8 TOST ±0.20 logit: IS coef +0.0135 (SE 0.0074), p 6.7e-140 `[L1335]`; HO -0.0777 (SE 0.0249, z -3.12), p 4.6e-7, Holm 9.3e-7 `[L1336]`.
- Card calibration ECE touch IS 0.0015/0.0011, HO 0.011/0.005; hold model log loss 0.69190 vs null 0.69197 `[srz §4]`.
- Forward interim (pending, srz.runner status, not verdicts): H-SRZ-1 est +0.0054 t 3.45 (n 22 days); H-SRZ-2 +0.0244 t 2.75 (n 21); H-SRZ-3 -0.0177 t -0.94; H-SRZ-4 -0.0182 t -1.98 `[data/research/srz/forward/status.json as_of 2026-12-28]`.

**Verdict per segment:** H-SRZ-1 supports / inconclusive; H-SRZ-2 contradicts / inconclusive; H-SRZ-3 supports / supports; H-SRZ-4, -5 contradicts / inconclusive; H-SRZ-6, -7 inconclusive / inconclusive; H-SRZ-8 supports / supports; H-SRZ-F1 untested (forward). Section-3a: n/a (no P&L test). DSR N = 1 per id.

**Conclusion (report):** "support / resistance zones are places, not magnets and not walls"; zones add 0.02-0.05% log loss beyond distance (not significant in HO); confluence zones slightly less likely reached; zones break more than placebo prices (0.56 pp IS, 0.87 pp HO); "No zone deserves a directional bias by itself" `[srz §0]`.

**Strategy backtests:** none (zone card is a probability tool). All fields not reported.

**Issues:** (1) Registration commit 5d5460b (23:21) postdates the result rows (23:17); pre-registration evidenced by diary 21:46 UTC entry. (2) H-SRZ-8 HO read refit the joint hold model, exposing HO coefficients of failed H-SRZ-4..7 (disclosed, rows carry `joint_fit_exposed`). (3) HO weekend term significantly negative (z -3.1) yet inside equivalence margin. (4) Forward runner criteria differ from registered statistics: H-SRZ-1 forward = LL(vol reference) - LL(card), H-SRZ-2 vs p_vol_ref, H-SRZ-3 = hold - p_null without the placebo difference; and the H-SRZ-2 forward interim sign (+) is opposite to the IS contradiction. (5) Ledger: SRZ/SRZ_fwd in GEOMETRY, no component; consistent with N = 1 per id. (6) Volume profile built from 1h bars (desk uses 1m/15m): disclosed deviation.

## HFFX (2025 HF-finance coursework ideas)

**Programme / families / ids / registration / report:** HFFX. Families HFFX-F0 (H-HFFX-0), HFFX-F1 (1-2), HFFX-F2 (3-5), HFFX-F3 (6-8), HFFX-F4 (9-11), HFFX-X (12). 13 ids, all with rows (H-HFFX-2, -7, -8 "not run (gate)"; H-HFFX-5 descriptive). Draft `[commit 80003f5]` 2026-12-20 04:48 UTC; registration `[commit d568adb]` 2026-12-20 05:16 UTC "before any statistic" (rows from 05:43). 'std' operational reading for P2 logged in diary 05:45 before any P1/P2 statistic. No D-HFFX-* ids. Report `research/reports/hffx_2026-12-20.md`; pending `HFFX.yaml`. Rows L2254-L2289 (L2256-L2261, L2263-L2268 superseded by corrected run L2271-L2280).

**Economic motivation (as registered):** test the user's own coursework (Aarhus 2025-09-15) "on lower and higher time-frames for multiple tokens and assets / asset pairs" `[HFFX.yaml header]`. F0: tick Hurst 0.007 on XAG = bid-ask bounce; F1: DFA Hurst regime switch (paper sections 3-7); F2: US-open grid (paper PF 1.72 on 42 IS trades) with DST bug fixed, VR < 1 precondition ("A grid is short gamma over the window"); F3: extension fade in strong trends; F4: return x vol Markov chain with look-ahead qcut and sparsity fixed; X: paper's scale-invariance thesis `[H-HFFX-0..12 rationales]`.

**Primary hypothesis/hypotheses:** none marked. Headline ids (P1 per family + P2 strategy tests run):
- H-HFFX-0: |VR(2)-1| and (0.5 - DFA H) shrink >= 80% on mid-quotes; binomial share of instruments; prior 0.9.
- H-HFFX-1: DFA H beats intercept-only and trailing rho1 for next-window autocorrelation sign / VR(4); DM, NW lag 5, one-sided; Holm over W x TF within class; prior 0.2.
- H-HFFX-3: within-window VR < 1 at session opens; Lo-MacKinlay robust z; Holm within session; prior 0.3.
- H-HFFX-4: sigma-scaled session-open grid net > 0; 'std' rule + beats both placebos; prior 0.15.
- H-HFFX-6: extension fade hit rate > cost-adjusted break-even at ADX > 45; Holm over cells; prior 0.2.
- H-HFFX-9: pooled 15-state Dirichlet-shrunk chain beats marginal in OOS log score; DM NW; Holm over P x class; prior 0.35.
- H-HFFX-11: Markov-state rules net > 0; 'std'; prior 0.1.
'std' rule: IS net > 0 with Holm p < 0.05 AND HO same sign t >= 1 AND DSR >= 0.95 AND PBO < 0.5 AND beats random-entry, ungated, VOLTF-gated baselines `[HFFX.yaml lines 9-12]`; per cell expanding 5-block purged WF, DSR with N = all variants x cells of the family, PBO from CPCV (10 groups, k 2) `[diary 2026-12-20 05:45]`.

**Data and sample:** BlackBull CFD (cTrader) ticks (bid/ask only) and bars, Bybit crypto perps (T1 1m; T2-T3 5m PIT tiers), Bybit TradFi perps (TT12), log-ratio pairs; 1m..1d. IS < 2026-07-01 (TradFi perps 2026-03-12..06-30; NAS100/SPX500/XAUUSD/US500 CFD bars end before cutoff -> IS only); HO from 2026-07-01 (171 days per rows L2270, L2286); IS start dates per class not found. Costs: Bybit taker 5.5 / maker 2.0 bp + DCX/DCXT spread models, trade-through fills; BlackBull C0/C6 + swap; 1.5x cost sensitivity `[HFFX.yaml header; hffx §Caveats]`.

**Key numbers:**
- H-HFFX-0: 0/12 symbols meet the 80% rule, CP95 [0.00, 0.265] `[L2254]`; HO not run (6 post-cutoff tick days) `[L2255]`.
- H-HFFX-1 (corrected): 0 of 55 cells pass Holm; H worse than trailing rho1 in 32 of 55 `[L2271]`; HO 13 of 55 favour H vs both `[L2272]`.
- H-HFFX-3: 0 of 22 market x session units pass; 0 with VR > 1 significant; 43 cells with IS VR < 1 go to P2 `[L2258]`.
- H-HFFX-4: 43 cells x 6 variants; pooled IS R/session -0.972 (t -16.59, n 86,940, 1,047 days); gross -3.48 bp, cost 15.82 bp, net -19.30 bp per session `[L2269]`; HO pooled R -1.223 (t -12.03, n 24,708, 171 days), 0 cells pass `[L2270]`. Best WF cell XAUUSD/CME/120: WF R +0.079 (t 0.85), IS Sharpe 0.96, DSR ~0 (5.3e-34), IS only `[hffx §F2; L2269]`.
- H-HFFX-5 (descriptive, SPX500 CFD): paper clock 36 trades, PF 1.16, net +0.99%; DST-correct 46 trades, PF 0.65, net -3.72% (IS 2024-08-01..2025-05-01) `[L2262; hffx §F2]`.
- H-HFFX-6 (corrected): 0 of 32 cells pass; below break-even in 29; pooled IS hit 0.501 vs be (cost-adj.) 8.77, t -6.92 `[L2273]`; HO pooled hit 0.455, x mean -13.56, t -13.19 `[L2274]`.
- H-HFFX-9: 12 of 15 cells pass Holm IS (e.g. crypto_T23/1h DM t +25.47) `[L2281]`; HO DM p < 0.05 in 13 of 15, same sign 14 `[L2282]`.
- H-HFFX-10: DOW better in 1 of 5 IS, 0 HO `[L2283, L2284]`.
- H-HFFX-11: 0 of 14 cells pass; pooled IS R/trade -0.376 (t -62.65, 567,346 trades); gross +0.40 bp, cost 18.87 bp, net -18.50 bp `[L2285]`; HO R -0.421 (t -57.62, n 239,680) `[L2286]`.
- H-HFFX-12: F2 Q 38.0, p 5.5e-9, I2 0.95 `[L2287]`; F4 Q 548.4, p 8.3e-120, I2 1.00 `[L2288]`.

**Verdict per segment:** H-HFFX-0 contradicts / inconclusive (not run); H-HFFX-1 contradicts / contradicts; H-HFFX-2, -7, -8 not run (gate) / not run; H-HFFX-3 inconclusive / inconclusive; H-HFFX-4 contradicts / contradicts; H-HFFX-5 descriptive (row label inconclusive); H-HFFX-6 contradicts / inconclusive; H-HFFX-9 supports / supports; H-HFFX-10 inconclusive / inconclusive; H-HFFX-11 contradicts / contradicts; H-HFFX-12 contradicts (F2, F4) / not run. Section-3a: no candidate (all P&L tests pooled negative net, no cell passes). DSR: per cell, N = all variants x cells of the family (numeric N not reported; derived 43 x 6 = 258 for H-HFFX-4 and 14 x 6 = 84 for H-HFFX-11); reported DSR ~0.00 in every listed cell.

**Conclusion (report):** "Only the F4 state machine has skill... mostly in the range (volatility) dimension... far too small to trade (gross +0.4 bp per one-period trade). Use it, if at all, as a cheap discrete vol-state feature, not as a signal. Everything else... fails or cannot be told from noise after costs" `[hffx §What is worth keeping]`.

**Strategy backtests:** H-HFFX-4 session-open grid (geometric grid P0(1+α)^(±i), n 2/3/5, α = c·σ_L, c 0.5/1.0, TP one level back, flat at window end; trade-through fills; bar-vs-tick fill check corr 0.987-1.000); H-HFFX-5 paper reproduction; H-HFFX-6 extension fade (TP 1.0 ATR, SL 1.5 ATR, time stop 20 bars, ADX14 > 45); H-HFFX-11 Markov rules (MR / momentum / vol-breakout, θ 0.25/0.35). WF: expanding 5-block purged WF per cell, CPCV PBO. Annual return/vol, max DD, ES5: not reported. Book delta Sharpe: not reported.

**Issues:** (1) Superseded rows from a stale atx-hffx binary (L2256-L2257, L2260-L2261, L2263-L2268) remain in the results file; report uses corrected L2271-L2280 (e.g. H-HFFX-1 57 -> 55 cells, 39 -> 32 worse; H-HFFX-6 HO hit 0.505 -> 0.455). (2) H-HFFX-6 HO verdict "inconclusive" although pooled HO x is -13.56 (t -13.19): the rule keys on cells passing IS. (3) H-HFFX-5 (descriptive, prior None) and H-HFFX-12 HO (not run) carry the placeholder label "inconclusive". (4) H-HFFX-11 row note says GB beat the chain "only at 1h"; diary correction: also 4h in 3 of 5 classes; GB-probability rules not run. "v0 beaten in 12 of 15" is a point estimate (10 of 15 at DM p < 0.05) `[diary 2026-12-20 06:12]`. (5) Ledger: regex `HFFX-.+` places all HFFX families (incl. F0 microstructure, F1/F4 forecasts) in TREND, with no component k; the family's variant grids (e.g. 258 grid configs) are not counted. (6) VOLTF baseline is a persistence proxy, not VOLTF's model (disclosed). (7) Registration file used for the commit trail: pending draft 80003f5, registry append d568adb (report cites d568adb).

