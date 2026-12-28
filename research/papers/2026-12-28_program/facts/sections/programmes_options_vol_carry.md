# Fact sheet: options / volatility / carry / funding / payment programmes

Compiled 2026-12-28 from the reports in `research/reports/`, the registry `research/hypotheses.yaml` (pending copies in
`research/hypotheses_pending/`), the result rows in `research/hypotheses_results.jsonl` (cited as `[L<line>]`) and the trial
ledger `research/ledger/trials.yaml`. Read-only compilation: no study was rerun. Numbers are copied as written in the cited
source; "not found" means the number was not located in the report or the rows. Segments: IS = `llm_in_sample` (before
2026-07-01), HO = `clean_holdout` (from 2026-07-01). "std" = the strict registered rule; "§3a" = the book-candidate tier of
`docs/RESEARCH_PROTOCOL.md` §3a (one-sided p < 0.15, same sign in walk-forward/holdout; user decision 2026-12-22).
Registration commit = the first commit that adds the block's pending file `research/hypotheses_pending/<BLOCK>.yaml`
(`git log`), unless the report names another commit.

Ledger OPTIONS family regex (`research/ledger/trials.yaml`) covers OPTX, OPTW1/2/3, O6FOMC, P2REREAD, TCAL, SVIX, MKOUT,
VOLX-S, ACFR-12, opx_*, gx_*, VVX, VOLS, GEOM-CE7. Running DSR N chain in the OPTIONS family: VOLS 20 (not in the chain) ->
VOLX 18 -> OPTX 14 -> ACFR-12 7 -> OPTW1 310 (349 cumulative) -> OPTW1-R 94 (443) -> TCAL 12 (455) -> OPTW2 546 (1,001)
-> SVIX 19 (1,020) -> MKOUT 39 (1,059) -> OPTW3 81 (1,140) -> O6FOMC 63 (1,203) [ledger OPTIONS components]. CARRY family:
CARRY-F grid 8, forecast grid 3, XVF 24, CARRYX r1 22 (+4 addendum), r2 6, r3 4 (N 74). FUNDR (26) and VOLMON (33) sit in
TREND_OVERLAY; RVX and ACFR (except ACFR-12) in FORECAST.

---

## VOLS (AUDIT2 / VOLS): selling vol when the own forecast is below implied

- **Programme / family / ids:** VOLS; registry family label `VOLS`; 4 ids (H-VOLS-1..4), plus H-AUD2-1/2 (audit of an external
  folder, not options). Registered "before any statistic or rerun"; the pending file `research/hypotheses_pending/VOLS.yaml`
  first appears in commit ea87820 (2026-12-08), the same commit as the results [audit2_vols_2026-12-08.md header; commit ea87820].
  Report: `research/reports/audit2_vols_2026-12-08.md`.
- **Economic motivation:** "Option sellers are paid for bearing variance risk; implied vol embeds a risk premium plus the
  market's forecast. When a calibrated statistical forecast is well below implied, more of the implied level is premium (or the
  market over-reacts to recent shocks)" (H-VOLS-1 mechanism). Payer: the option buyer (variance-risk premium). Rationale: TF-15
  found the unconditional premium +6 to +8 vol pts IS and ~0 HO; the user's idea is to sell vol when the model says vol will
  fall [registry H-VOLS-1, H-VOLS-3].
- **Primary hypotheses:** none marked PRIMARY; H-VOLS-1 (premise) and H-VOLS-2 (tradable form) are the lead tests.
  - H-VOLS-1 (prior 0.55): pooled BTC/ETH daily panel at 08:00 UTC; OLS VRP = a + b·G with G = 1{sigma_hat_30 <= 0.85 x DVOL};
    Driscoll-Kraay SE lag 30; b one-sided > 0 and a+b one-sided > 0. Success: both p < 0.05 IS and same sign with p < 0.05 HO
    (Holm); contradicts iff IS b <= 0. VRP = IV^2 - forward 30-day RV^2 from 1h perp returns; forecast = direct-horizon desk
    log-HAR (h = 30, 7 days).
  - H-VOLS-2 (prior 0.2): weekly BTC delta-hedged short ATM straddle at real Deribit prints (bid proxy = 08:00-hour mark minus the
    median |price - mark|), Deribit fees (0.03% of index capped at 12.5% of price; delivery 0.015%), hourly Black-76 delta hedge on
    the Bybit perp (band 0.10, taker 5.5 + 2 bp), Bybit funding; (a) gated mean > 0, NW(2) t one-sided; (b) OLS P&L = a + b·G,
    NW(2), b one-sided; DSR reported at N = 20 and N = 100.
  - H-VOLS-3 (prior 0.35): falling-vol days F (forecast < trailing 30d RV) are followed by lower forward RV and VRP > 0; DK lag 30.
  - H-VOLS-4 (prior 0.08): perp-only maker grid on universe L (23 perps) profitable on falling-vol days; NW(5).
- **Data and sample:** BTC/ETH daily panel (DVOL; ATM30 / ATM7 from the svi_v2 surface), 1h perp returns, real Deribit BTC
  weekly prints. IS n = 3,677 asset-days / 1,925 dates and 299 weekly cycles; HO n = 260 asset-days / 130 dates and 22 cycles
  [L1356-L1359]. H-VOLS-4: universe L, IS 2,107 days, HO 159 days [L1362, L1363]. Exact first IS date: not found in the report.
- **Key numbers:**
  - H-VOLS-1 IS: gate on 8.9% of days; b +0.26703812080273326, t 5.878657119296463 (lag 45: t 6.05); a+b +0.32586319080097775,
    t 7.317988897400211; Holm p 8.27e-09 [L1356]; VRP on gate days +0.326 vs +0.059 var units; "With ATM30 instead of DVOL:
    b +0.018, t 0.17" [report §B1]. HO: gate fired on 0 of 260 asset-days; mean VRP -0.006134241072714581 (DVOL), -0.025 (ATM30)
    [L1357; report §B1].
  - H-VOLS-2 IS: 299 cycles, 19 gated; gated mean +0.805809352510632 %/wk, t 1.9143 (report p 0.028); diff b +0.98862, t 1.8744
    (report p 0.030); Sharpe always-on -0.5191, gated book 0.6119; worst cycle -7.467%; Holm p 0.0913 [L1358]; DSR 0.15 (N 20) /
    0.04 (N 100) [report §B1]. HO: 22 cycles, 1 gated (+0.326%); always-on Sharpe -3.8607; report: always-on -0.56 %/wk, t -2.3
    [L1359; report §B1].
  - H-VOLS-3 IS: log(RVfwd/RVtrail) on F days a+b -0.2175 (t -4.34), b -0.2528 (t -4.72); VRP on F days +0.0694, t 1.18,
    p 0.1188; Holm p 0.2375 [L1360]. HO: a+b -0.2818 (t -5.25); VRP_F +0.0639 (t 12.30; 10 asset-days) [L1361].
  - H-VOLS-4 IS: mean on F1 days -1.4242 sigma-units/day (t -26.82), b -0.1261 (t -1.92) [L1362]; HO mean_F1 -1.3852 (t -8.26) [L1363].
- **Verdicts:** H-VOLS-1 IS supports / HO inconclusive (untestable: gate never fired); H-VOLS-2 inconclusive / inconclusive;
  H-VOLS-3 inconclusive / inconclusive; H-VOLS-4 contradicts / contradicts [L1356-L1363]. Holm within VOLS, IS: 1 < 0.001,
  2 0.091, 3 0.24, 4 1.0. DSR (H-VOLS-2) 0.15 at N = 20, 0.04 at N = 100. §3a flag: none found.
- **Conclusion (report):** "Selling vol on our forecast is not an edge at traded prices in this data. The one in-sample signal
  belongs to DVOL's wings, which an ATM seller does not own." DVOL - ATM30 = +8.3 (BTC 2021), +7.6 (2022), +9.4 (ETH 2022),
  ~2 pts since 2024 [report §A4, §B3].
- **Strategy backtests:** weekly delta-hedged BTC short ATM straddle (H-VOLS-2): IS always-on -0.12 %/wk (Sharpe -0.52), gated
  +0.81 %/wk (19 weeks); HO always-on -0.56 %/wk (Sharpe -3.9), gated 1 week +0.33%; worst weekly cycle -7.5% of notional (IS,
  entry 2021-02-05), -4.2% (HO, entry 2026-11-20); -30% gap at IV x2: loss 20.9% of notional. Pricing at the svi ATM7 level
  instead of the traded strike overstates the entry premium by +3.0% and flips IS always-on Sharpe from -0.52 to +0.16
  [report §B1-§B3]. ETH (model price, descriptive): IS always-on +0.01 %/wk, gated (8 weeks) +0.53%; HO always-on -0.11%.
  Perp grid (H-VOLS-4): daily book Sharpe -14.62 IS, -13.96 HO [L1362, L1363]. Book delta: not reported.
- **Disclosed issues:** Part A found the external folder's options income priced on a wall-clock-selected 5.5-DTE smile
  (non-reproducible: income sleeve -1.69 run 2026-12-08 vs +3.28 pinned to 2026-09-26) [report §A2]. This is a finding on
  the external folder, not a bug in VOLS.

## OPX / GX / VVX (brief)

### OPX (options_compression H-OPX1..4) and OPX retest (H-OPXR-1..8)
- **Ids / registration:** H-OPX1..4 (family `options_compression`, results 2026-11-14 [L413-L420]); H-OPXR-1..6 registered in
  `OPX.yaml` "before any option print of the sample was downloaded"; H-OPXR-7/8 post-hoc (`OPX_b.yaml`, registered after seeing
  the cycle outcomes and before computing them); both files first in commit cff97c1 (2026-12-05). Families opx_pnl, opx_mark,
  opx_stop, opx_vol. Report `research/reports/opx_retest_2026-12-05.md`.
- **Motivation:** replay the external folder's C2h short strangle (10-delta 7D BTC, Fri 08:00, daily perp hedge, stop at 2x
  credit; folder Sharpe 2.34 with an hourly stop / 0.57 with an 08:00 stop, on a modelled svi_v2 surface) on real Deribit prints;
  "the premise (VRP, H-TF-15) was ~0 in the clean holdout, so the real-price result could be ~0 or negative" [registry H-OPXR-1].
- **Primary:** none marked; H-OPXR-1 (prior 0.35): R-1h net P&L > 0, one-sided p < 0.05; contradicts iff the 95% upper bound
  < 0; stated power ~15-25%.
- **Data:** HO only: 9 complete weekly cycles (entries Fri 2026-10-02 -> 11-27), 3,759 prints; data as of 2026-12-04 23:54 UTC.
- **Key numbers (all HO):** H-OPXR-1 mean -0.118% NAV per cycle, t -1.35 (df 8), p 0.89, 95% CI [-0.32, +0.08]%, Sharpe -2.9
  [L1177]; H-OPXR-3 model - real -2.21 vol pts, t -2.69, p 0.015, CI [-3.94, -0.48] (supports) [L1179]; H-OPXR-5 DVOL - real
  ATM-30D +2.50 vol pts, NW(7) t 5.12, n 69 days (supports) [L1181]; H-OPXR-6 condor -150 USD per 1 BTC per leg per cycle,
  t -1.34 [L1182]; H-OPXR-7 Rm-1h +0.003% per cycle, t 0.05, Sharpe +0.17 [L1183]; H-OPXR-2/4/8 inconclusive [L1178, L1180,
  L1184]. Holm (opx_pnl family): every adjusted p >= 0.57. H-OPX1 IS hedged diff +0.0247 (CI [-0.038, 0.094]) inconclusive, HO
  inconclusive [L413, L417]; H-OPX2 contradicts IS [L414]; H-OPX4 contradicts IS and HO [L416, L420].
- **Conclusion:** "On real prices, C2h did not make money over these 10 weeks, whichever way the stop is monitored"; the
  folder's frozen marks are biased low by about 2 vol pts, and about 15 on the put leg after a >= 3% drop; not deployable
  [opx_retest §Plain words].
- **Disclosed defect:** the registered real-smile marks (SVI on trade IVs) produced artifact stops (3 of 6 minute-check stops,
  2 of 5 hourly); verdicts stand as recorded; post-hoc mark-smile variants H-OPXR-7/8 counted as extra trials [opx_retest §4.1].

### GX (XAUT gold options, design stage)
- **Ids:** H-GX-1..10 registered 2026-12-05 13:00 UTC "before the market-facts output was read"; H-GX-11 post-hoc (GX_b);
  commit 643254c (2026-12-05). Families gx_vrp, gx_fill, gx_settle, gx_mm, gx_hedge. Report `gx_design_2026-12-05.md`.
- **Motivation:** user request to market-make gold with 0DTE XAUT options as hedge and vol leg; "Option sellers usually earn a
  variance risk premium; gold's VRP is small (a few vol points)" (H-GX-1, prior 0.3).
- **Tested:** only H-GX-7 (delivery = 07:30-08:00 XAUT index mean): IS 18/18 within 2 bp, HO 158/158; supports both
  [L1217, L1219]; H-GX-8 (Mon-08 option day variance > Sun-08): IS ratio 31.57 (BF p 0.092), HO ratio 10.16, CI [1.92, 103],
  p 0.0013; supports both [L1218, L1220]. H-GX-1..6 and 9..11 are forward-only (no rows found). Strategy backtest: none.

### VVX (VVIX/VIX as an S&P 500 signal)
- **Ids:** H-VVX-1..4 (family VVX), registered before any number; commit 09dff81 (2026-12-09). Report `vvx_2026-12-09.md`.
- **Motivation:** "VVIX rich vs VIX means option buyers pay up for convexity on vol while spot vol is still low: hedging demand
  ahead of a vol event" (H-VVX-1, prior 0.2).
- **Data:** yfinance daily ^VIX, ^VVIX, ^VIX3M, ^GSPC, ES=F, 2007-01 to 2026-12-08; IS ~4,769 days (2007-07..2026-06), HO
  2026-07-01..12-08 (110 days, ~4 independent 20-day windows). Inference: `econ_gate.predictive_gate` (Hansen-Hodrick/NW,
  stationary bootstrap, circular-shift placebo, breaks, quarterly stability).
- **Key numbers:** H-VVX-1 IS slope +0.036 (wrong sign), NW t 0.96, p 0.83; HO -0.286, t -1.07, p 0.15 (n 91) [L1437, L1438];
  H-VVX-2 IS slope -0.338, t -2.49 (opposite sign) [L1439]; H-VVX-3 IS OOS R^2 gain -0.0053 [L1441]; H-VVX-4 IS Sharpe rule 0.322
  vs buy-and-hold 0.412, diff CI [-0.217, 0.034], p 0.92; HO -0.355 vs -0.416, p 0.21 [L1443, L1444].
- **Verdicts:** all four contradict IS / inconclusive HO. Conclusion: "No. The VVIX / VIX ratio does not predict S&P 500
  returns, drawdowns or next-day realised variance once VIX is known, and a long/flat rule on it loses Sharpe without cutting
  drawdown" [vvx §Answer].

## OPTX: Deribit BTC/ETH options books on USD 250k notional, 2020-2026

- **Programme / family / ids:** OPTX; family labels `OPTX-V` (H-OPTX-1..3), `OPTX-T` (H-OPTX-4, -5), `OPTX-F` (H-OPTX-F); 6 ids.
  Draft 27e44c0 (2026-12-21); registry block commit 3c12936, "Registered before any statistic" [optx_2026-12-21.md header].
  Report `research/reports/optx_2026-12-21.md` (+ `optx_tables_2026-12-21.md`).
- **Motivation:** H-OPTX-1 "The VOLX lead; the variance risk premium is the classic options edge"; H-OPTX-4 "Trend following
  with bounded downside; user: trend and options are where the working algos are" [registry].
- **Primary:** none marked; H-OPTX-1 is the lead (the VOLX lead), success "std + HO one-sided p < 0.05". Test: weekly
  Fri-to-Fri marked P&L, NW HAC t; Holm within each hypothesis; DSR with N = 32 (14 OPTX books + 18 VOLX variants); CPCV PBO
  over the 14 books 0.47 (1.5x costs: 0.38); walk-forward selection over the 14 books OOS Sharpe -0.92 over 245 weeks; paired
  stationary block bootstrap (mean block 4 weeks, 2,000 reps). Priors: H-OPTX-1 0.3, -2 0.35, -3 0.3, -4 0.25, -5 0.25, -F 0.3.
- **Data:** Fridays 2020-01-03..2026-12-11, 363 weeks (IS 339, HO 24); hourly perp (Deribit perpetual until the first Bybit 1h
  bar: BTC 2020-03-25, ETH 2021-03-15; Bybit after); BTC straddles at real Deribit prints (361/363 weeks), BTC strangles 314/363;
  ETH and all other legs priced from the daily 08:00 SVI smile plus the VOLX half-spread model (model prices). Fees: option
  min(0.03% S, 12.5% price), delivery min(0.015% S_T, 12.5%), hedge Bybit taker 5.5 + 2 bp + funding; Deribit standard margin
  reported only.
- **Key numbers (weekly % of capital; base costs) [report "Results per hypothesis"; L2536-L2545]:**

  | id / cell | IS mean | IS t | IS Sharpe | DSR | HO mean | HO t | HO Sharpe | verdict IS / HO |
  |---|---|---|---|---|---|---|---|---|
  | H-OPTX-1 BTC | -0.025 | -0.19 | -0.07 | 0.009 | -0.041 | -0.13 | -0.18 | inconclusive / inconclusive |
  | H-OPTX-1 ETH | +0.048 | 0.25 | +0.10 | 0.027 | +0.222 | 0.63 | +0.76 | |
  | H-OPTX-2 BTC gated | -0.176 | -1.71 | -0.58 | 0.000 | -0.109 | -0.69 | -0.95 | contradicts / inconclusive |
  | H-OPTX-2 ETH gated | -0.153 | -0.94 | -0.37 | 0.000 | +0.107 | 0.37 | +0.43 | |
  | H-OPTX-3 BTC strangle | -0.093 | -0.71 | -0.25 | 0.002 | -0.064 | -0.18 | -0.27 | inconclusive / inconclusive |
  | H-OPTX-3 ETH strangle | -0.239 | -1.29 | -0.50 | 0.000 | -0.417 | -0.89 | -0.93 | |
  | H-OPTX-4 BTC 4h | +0.018 | 0.73 | +0.29 | 0.066 | +0.154 | 1.34 | +2.11 | inconclusive / inconclusive |
  | H-OPTX-4 BTC 1d | +0.029 | 1.14 | +0.50 | 0.171 | +0.089 | 0.94 | +1.51 | |
  | H-OPTX-4 ETH 4h | +0.048 | 1.73 | +0.66 | 0.288 | +0.071 | 0.79 | +0.98 | |
  | H-OPTX-4 ETH 1d | +0.029 | 1.15 | +0.49 | 0.164 | +0.117 | 1.08 | +1.65 | |
  | H-OPTX-5 BTC 4h | -0.012 | -0.15 | -0.05 | 0.010 | -0.136 | -0.63 | -0.75 | inconclusive / inconclusive |
  | H-OPTX-5 BTC 1d | -0.077 | -1.03 | -0.44 | 0.000 | -0.256 | -1.22 | -1.65 | |
  | H-OPTX-5 ETH 4h | +0.024 | 0.22 | +0.09 | 0.026 | +0.131 | 0.44 | +0.52 | |
  | H-OPTX-5 ETH 1d | +0.004 | 0.05 | +0.02 | 0.021 | +0.086 | 0.50 | +0.69 | |

  H-OPTX-1 Holm p 0.81 (BTC holm_is 0.8068 [L2536]); ETH HO one-sided p 0.26. H-OPTX-2 gated minus always-on Sharpe BTC -0.52
  (bootstrap p(diff <= 0) 0.97), ETH -0.47 (0.98); CVaR95 better by +0.62 (p 0.003) / +0.80 (p 0.011). H-OPTX-4 best IS cell
  ETH 4h t 1.73, Holm p 0.17; against vol-matched perps the options are ahead only in ETH 4h (+0.07, p 0.36); on the 24 HO weeks
  BTC 4h options beat perps on Sharpe by +1.39, p 0.002. Perp baseline P4 IS Sharpe 0.56-0.62.
- **Verdicts:** as in the table; H-OPTX-F (forward 26-week paper book of H-OPTX-1, the registered fallback) set up, not started,
  no rows. §3a flag: none found.
- **Conclusion (report):** "The always-on weekly short straddle (the VOLX lead) does not survive 2020-2023 or realistic
  execution"; "Gating does not help, and wings are worse"; "Long options on the trend signal make money, slightly, but not
  better than perps"; "No OPTX book passes std."
- **Strategy backtests:** S1 always-on weekly ATM straddle (quantity floor(250k/S0) per leg, ~1x notional; once-daily 08:00
  taker perp hedge). Tail: S1 BTC worst week -13.0% (2021-01-01), CVaR95 -7.5%, CVaR99 -10.9%, MDD -47% (not recovered), IM
  peak 81%; S1 ETH worst -25.9% (2021-04-16), CVaR99 -15.9%, MDD -55%, IM peak 125%; -30% one-day gap worst -44.1% / -41.1%.
  Cost decomposition S1 BTC per week (% of capital): premium 5.78, half-spread 0.10, fees 0.06, delivery 0.015, hedge 0.16,
  funding 0.07. Maker-hedge (2 bp) sensitivity: S1 BTC +0.09 / ETH +0.17 %/wk IS, +0.07 / +0.34 HO. T4 long options on the TRX
  EW trend sign (0.5% premium per signal): MDD -4.4 to -6.0% vs perps -3.0 to -5.2%. Capacity (BTC): per-leg execution cost
  doubles at ~USD 4.0 M (straddle) / 5.9 M (strangle). Per-year S1 BTC: 2020 -0.050, 2021 -0.047, 2022 -0.078, 2023 -0.221,
  2024 +0.039, 2025 +0.129, 2026 +0.050 %/wk. Book delta: not reported.
- **Disclosed issue:** the first build extrapolated the VOLX half-spread model outside its domain (deep-ITM trend options sold at
  0); inputs clamped, all books rebuilt and the first build's statistics discarded before any verdict [optx §Caveats].

## VOLX: vol forecasts vs option-implied vol; two-sided delta-hedged straddles at real Deribit prices

- **Programme / family / ids:** VOLX; family labels `VOLX-S1` (H-VOLX-1), `VOLX-S2` (H-VOLX-2, -3); 3 ids. Draft 8e48bee
  (2026-12-20); registry block commit d399297 "before any statistic", plus one dated operational-clarification block "from
  coverage counts only" [volx_2026-12-20.md header]. Report `research/reports/volx_2026-12-20.md` (+ `volx_2026-12-20_tables.md`).
  Ledger: VOLX counted as k = 18 in OPTIONS ("VOLX's own nominal 24").
- **Motivation:** H-VOLX-1 "Precondition for two-sided vol trading: the forecast must tell when implied is rich or cheap";
  H-VOLX-2 "Extends the audit2 one-sided gated test to both directions, two tenors, ETH, and real costs" [registry].
- **Primary:** none marked.
  - H-VOLX-1 (prior 0.45): VRP_T = IV_ATM - RV_realised on (IV_ATM - RV_hat), NW SEs; OOS R^2 vs IV-only with DM; Holm over
    underlying x tenor; supports iff slope > 0 and OOS gain > 0 with Holm p < 0.05 in >= half the cells IS and HO signs agree.
  - H-VOLX-2 (prior 0.15): long straddle if RV_hat > IV + c, short if RV_hat < IV - c, c in {2,4,6} vol pts, hedge every {4h,
    24h}; success "std" on the IS-selected variant; purged walk-forward, CPCV PBO, DSR (N 24); HAC t on weekly P&L.
  - H-VOLX-3 (no prior): short-branch tails, descriptive, not counted.
- **Data:** entries 2022-07-01..2026-11-15; BTC 1d (1,460 IS / 137 HO), BTC 7d and ETH 7d (209 IS / 19 HO); BTC at real Deribit
  prints (strike nearest index, 08:00 hour); ETH at deribit_svi iv_atm_7 + a half-spread model fitted on BTC prints (2021-01..
  2026-06, IS only, 186,691 rows, R^2 0.63); ETH 1d not available (excluded). Forecast = VOLTF M2 log-HAR; realised = 5 m Bybit
  perp RV. Fees: option min(0.03% S, 12.5% price) per leg; delivery min(0.015% S_T, 12.5%); hedge Bybit taker 5.5 + 2 bp + funding.
- **Key numbers:**
  - H-VOLX-1 [report table; L2368, L2369]: BTC 1d IS mean VRP -2.49 vol pts, b +0.143, t 3.46, OOS gain +0.004, DM t 0.71;
    HO VRP -3.74, b +0.155, t 2.25, gain +0.015, DM t 0.81. BTC 7d IS b +0.144, t 1.01, gain -0.063; HO b +0.408, t 3.14,
    gain +0.363 (19 weeks). ETH 7d IS b +0.096, t 0.80, gain -0.029; HO b +0.230, t 0.73. Holm IS 0.71 / 1 / 1.
  - H-VOLX-2 [L2370, L2371]: selected ETH_7d_24h_c6: IS 124 trades, -0.6115 % per trade (t -2.84), weekly Sharpe -1.20,
    DSR 6.7e-14 (N 24, SR0 2.57 annualised), CPCV PBO 0.333, purged walk-forward OOS Sharpe -1.45; HO 14 trades, -0.9937 % per
    trade (t -3.17), weekly Sharpe -3.82. 0 of 18 variants positive IS, 0 of 18 HO. Long branch pooled IS -0.41 % per trade
    (n 7,230), HO -0.20 % (792); short branch IS -0.16 % (1,348), HO -0.17 % (82).
  - H-VOLX-3: BTC 1d CVaR99 -6.8 to -9.9 % of notional per trade; worst -10.3 % (2024-08-04); worst day at 0.1 BTC -677 to
    -1,051 USD [report §H-VOLX-3; L2372].
- **Verdicts:** H-VOLX-1 inconclusive / inconclusive; H-VOLX-2 contradicts / contradicts; H-VOLX-3 descriptive (verdict field
  "inconclusive by convention") [L2368-L2372]. §3a: none found. DSR as above (N 24).
- **Conclusion (report):** "The forecast mostly says 'buy vol', and buying vol loses at traded prices"; "The forecast-implied
  spread carries a little information, but not enough to trade"; the always-on 7d short with a once-daily hedge (unregistered
  reference: BTC +0.12 %/wk IS t 0.9, +0.11 % HO; ETH +0.23 % t 1.3, +0.47 % t 1.3) "is a lead, not a result" (became H-OPTX-1).
- **Strategy backtests:** VOLX stream (ETH_7d_24h_c6, IS-selected): daily Sharpe -1.31 IS (1,460 days, -77 % of notional
  cumulative), -3.51 HO (136 days, -13 %) [report §stream]. Gap stress: short 7d ATM BTC straddle (S0 75.5k, IV 40 %) at -30 %
  gap loses 25.5 % of notional. Book delta: not reported ("a documented negative, not a candidate").
- **Disclosed corrections:** the H-VOLX-3 row's `fits_any_variant_2usd_trade = true` is an artefact (variant with 3 winning
  short trades; worst marked day -139 USD), corrected in a diary "mistake" entry, row not rewritten [report §H-VOLX-3]; an
  in-segment minimum of 20 rows skipped the 19-week holdouts, lowered to 10 before recording, no verdict changed [report §Caveats].

## RVX: realised-vol forecasts from cross-venue 1m data as a risk input

- **Programme / family / ids:** RVX; family label `RVX` (ledger FORECAST); 4 ids (H-RVX-1..3, H-RVX-F). Draft 6a34216
  (2026-12-21); registry commit 10e631d (2026-12-21) "before any RVX statistic" [rvx_2026-12-21.md header; commit 10e631d].
  Report `research/reports/rvx_2026-12-21.md` (+ `rvx_tables_2026-12-21.md`).
- **Motivation:** "Higher-frequency, higher-volume venue data should measure and forecast vol better" (H-RVX-1); "a better
  sigma_hat should help the risk engine input" (H-RVX-3). No payer/premium (forecast programme). Disclosure: RELX-R2b had
  already shown (unregistered) that a Binance-1m ridge beat the Bybit-5m log-HAR, so the registered verdicts for H-RVX-1/-2 rest
  on the HO; the confirmatory test is the forward read H-RVX-F.
- **Primary:** none marked; H-RVX-1 (prior 0.6): QLIKE(M2) < QLIKE(M0) at 1h/4h/24h; DM on date-averaged QLIKE differentials
  (HLN, NW lag 5 days), Holm over 3 horizons; supports iff HO one-sided p < 0.05 at >= 2 of 3 horizons. H-RVX-2 (prior 0.5)
  venue decomposition (MCS 90 %); H-RVX-3 (prior 0.45) stop coverage (Kupiec/Christoffersen) and non-inferior TRB EW 4h Sharpe
  (margin 0.05).
- **Data:** RELX-R2b hourly panel: Bybit 5m hourly RV, Binance 1m hourly RV, |TFI|, VPIN; universe C, 84 symbols (88 at 24h);
  monthly expanding refits; 737k IS / 113k HO rows per horizon; 1,551 IS days, 170-171 HO days; data edge 2026-12-18 21:00 UTC.
- **Key numbers [L2530-L2535; report verdict notes]:**
  - H-RVX-1 IS: QLIKE 1h M0 0.4728 vs M2 0.4719 (z 0.07, p 0.47); 4h 0.4610 vs 0.4587 (z 0.21, p 0.415). HO: 1h 0.4770 vs
    0.3765 (z 2.58, p 0.0053, Holm 0.0156); 4h 0.3409 vs 0.2760 (z 2.59, p 0.0052, Holm 0.0156); 24h z 1.11, p 0.134.
  - Against pooled M0p, M2's HO edge: 1h t +1.9 (p 0.03), 4h t +0.8 (p 0.23), 24h t -0.4. HO gain concentrated in T3 alts
    (QLIKE 1h 0.528 vs 0.379; 4h 0.382 vs 0.287).
  - H-RVX-2 HO: M1 vs M0 1h z 2.83 (Holm 0.0079), 4h z 2.38 (Holm 0.0183); IS 1h z -0.41, 4h z -0.90.
  - H-RVX-3: HO Sharpe M2 0.899 vs M0 0.871 (diff +0.03, 90 % CI [-0.17, +0.20]); IS 0.470 vs 0.455 (+0.01, [-0.05, +0.08]);
    P(diff <= -0.05) = 0.24 HO, 0.052 IS. Coverage miss M0 9.89 % HO / 9.82 % IS; M2 9.63 % / 9.51 % (Kupiec p 0.045 HO, 2e-4 IS).
- **Verdicts:** H-RVX-1 IS inconclusive / HO supports (registered verdict supports, on HO); H-RVX-2 inconclusive / supports;
  H-RVX-3 inconclusive / inconclusive; H-RVX-F set up, not started [L2530-L2535]. No DSR (forecast comparison).
- **Conclusion (report):** "H-RVX-1 and -2 pass their registered HO rule. But the win is mostly an estimator effect on
  short-history alts"; "at the risk-relevant 4h horizon, a pooled Bybit log-HAR is statistically as good as the Binance ridge."
- **Strategy backtests:** TRB EW 4h trend book with sigma swapped (paper risk-input test): net annualised Sharpe HO M2 0.899 /
  M0 0.871 / TRX-native sigma 0.578; IS 0.470 / 0.455 / 0.542. Other statistics not reported. Book delta: not reported.
- **Disclosed issues:** first H-RVX-3 run used float32 `ew_sig` (TRB reconciliation corr 0.997); recomputed in float64,
  verdict unchanged; registry clarification timestamp misstated ("~12:30 UTC", committed 11:00 UTC) (diary mistake entry).
  Data note: rows L2530/L2532 carry verdict "inconclusive" (IS) with `metrics.overall = "supports"` (the hypothesis-level verdict).

## ACFR (incl. ACFR-F1..F4): regime-specific dependence in returns, volatility and order flow

- **Programme / family / ids:** ACFR; family labels `ACFR-1`..`ACFR-12`, `ACFR-F1`..`ACFR-F4`; 16 ids. H-ACFR-1..12 registered in
  commit 99335a1 (2026-12-22) "before any ACFR statistic" [acfr_2026-12-22.md Provenance]; H-ACFR-F1..F4 in commit 7c34037
  (2026-12-22), "POST-HOC from the ACFR results 3fc52f5 / 47aa9d0, disclosed; forward-only, data from 2026-12-23" [git log
  ACFR_F.yaml]. Report `research/reports/acfr_2026-12-22.md` (+ `acfr_tables_2026-12-22.md`). Ledger: ACFR-12 in OPTIONS (k 7);
  the rest in FORECAST.
- **Motivation:** user question: "Return autocorrelation may well not exist ... but in volatility it almost certainly exists, as
  in Volterra processes. We can have regime-specific ACF and PACF." H-ACFR-1 rationale: "Volatility clustering / rough (Volterra)
  volatility predicts persistent positive dependence of vol proxies"; H-ACFR-12: "the variance risk premium should be harvested
  better by trading only when implied exceeds the forecast" [registry]. Payer/premium only in H-ACFR-12 (VRP of the OPTX straddle).
- **Primary:** none marked. Priors: -1 0.95, -2 0.6, -3 0.45, -4 0.3, -5 0.35, -6 0.25, -7 0.3, -8 0.2, -9 0.15, -10 0.05,
  -11 0.15, -12 0.1; F1 0.4, F2 0.25, F3 0.15, F4 0.3. Inference: within-regime pooled ACF with Driscoll-Kraay (NW over UTC days,
  lag 7 days returns/flow, 20 days vol series); Wald across regime values; IS-largest contrast carried to HO one-sided; Holm
  within hypothesis; simulated single-H rough (fOU) labelling null, 200 replications; DM tests on QLIKE for forecasts. "DSR trial
  count for ACFR strategies: N_ACFR = 107 as registered. No strategy reached the DSR stage."
- **Data:** Binance USD-M 1m klines (stored for RELX), 2021-01-01..2026-12-19; universe A20 (BTC ETH SOL XRP DOGE BNB ADA LINK + 12
  universe-L tokens); bars 5m/15m/1h/4h/1d; vol forecasts on the RELX-R2b hourly Bybit RV panel (RVX target).
- **Key numbers [report §1 verdict table; L2713-L2748]:**

  | id | IS | HO | pooled | key numbers |
  |---|---|---|---|---|
  | H-ACFR-1 | supports | supports | supports | DK lower bound > 0 in 230/230 IS cells, 191/192 HO |
  | H-ACFR-2 | supports | supports | supports | weekend 1h log-RV rho1 +0.034 IS (Holm 1e-5), +0.10 HO; 4h +0.093 / +0.23; trend 1h +0.028 (Holm 0.01) / +0.090 |
  | H-ACFR-3 | supports | inconclusive | inconclusive | 5/51 cells pass Holm IS; best HO p 0.39 |
  | H-ACFR-4 | supports | supports | supports | LeBaron c t -2.3 / -2.5 / -2.6 (1h/4h/1d) IS; 1h HO t -2.3 (p 0.011) |
  | H-ACFR-5 | supports | inconclusive | inconclusive | flow 5m +0.018, 15m +0.014 IS (Holm < 0.002); HO p 0.054 / 0.051 |
  | H-ACFR-6 | inconclusive | inconclusive | inconclusive | max H range 0.028 daily (null p95 0.046) |
  | H-ACFR-7 | supports | inconclusive | inconclusive | monthly d slope on high-vol share +0.060 (t 3.5) IS, -0.031 (t -0.7) HO |
  | H-ACFR-8 | inconclusive | inconclusive | inconclusive | DM t V2 vs HAR -0.7 / -0.7 / -0.6 IS; +0.7 / -1.6 / -3.5 HO (1h/4h/24h) |
  | H-ACFR-9 | contradicts | inconclusive | contradicts | no IS cell better (best 15m trend t -1.5); 5m t +0.5..+7.0 worse |
  | H-ACFR-10 | inconclusive | inconclusive | inconclusive | gate failed (H-ACFR-9); not run |
  | H-ACFR-11 | inconclusive | inconclusive | inconclusive | Sharpe V2 0.30 vs M0 0.34 IS (non-inferiority p 0.43); 0.60 vs 0.64 HO (p 0.44) |
  | H-ACFR-12 | inconclusive | inconclusive | inconclusive | IS rule a Sharpe 0.31 vs always-on 0.09 (p 0.32), vs HAR-timed -0.30; HO 24 weeks: V2 a 2.03 vs always 0.39 |

  Pooled rho1 of vol-standardised returns: 5m -0.006, 15m -0.003, 1h +0.003, 4h +0.013, 1d +0.014. Local-Whittle d of hourly log
  RV ~0.43; structure-function H ~0.08 (hourly) / 0.14 (daily). DK SEs are 2.6-4x the Taylor SE; with Bartlett bands about a
  third of return-ACF cells would be called significant [report §2].
- **ACFR-F1..F4 (forward, post-hoc):** F1 weekend vs weekday hourly log-RV rho1 > 0; F2 5m/15m flow persistence higher in v0-high;
  F3 monthly roughness H_m predicts next-month RV level/vol-of-vol (read 2028-01-05); F4 forward 60-day QLIKE(V2_g2, 24h) <
  QLIKE(HAR_log, 24h), with an explicit §3a risk-input tier (0.05 <= p < 0.15 recorded inconclusive with tier flag). No result rows
  found for F1..F4.
- **Verdicts:** see table. §3a: only the registered tier rule in H-ACFR-F4 (not yet read). DSR: not reached (N 107 registered).
- **Conclusion (report):** "Keep a long-memory vol model (HAR or GJR kernel). Add regimes as level constants ... Do not add
  regime-specific roughness"; "Treat regime-conditional return ACF as descriptive. It is smaller than estimation noise and far
  smaller than costs."
- **Strategy backtests:** H-ACFR-11 vol targeting of the TRB EW 4h book (20 symbols): Sharpe IS M0 0.34 / HAR_log 0.32 / RFSV 0.35
  / V2 0.30 / M2 0.36; HO 0.64 / 0.69 / 0.63 / 0.60 / 0.64; book vol (ann.) M0 23.3 % vs V2 21.4 % IS, 21.4 % vs 20.1 % HO; worst
  week -6.6 % vs -5.9 % IS, -2.2 % vs -2.1 % HO. H-ACFR-12 VRP timing of the OPTX weekly ATM straddle (BTC+ETH EW): IS 327 weeks,
  Sharpe always-on 0.09, HAR-timed a/b 0.61/0.31, RFSV 0.37/0.16, V2 0.31/-0.01; HO 24 weeks 0.39, -0.22/-0.48, 0.10/0.31,
  2.03/0.72 [report §5.6]. Book delta: not reported.
- **Disclosed deviations:** H-ACFR-9 Holm family 23 cells, not the registered 22 (miscount); the simulation null plugs daily H
  0.140 into an hourly fOU whose measured daily H is 0.245 (smoother than data; indirect-inference variant reported, no conclusion
  changes); two memory-cap aborts never recorded and rewritten to stream per symbol; H-ACFR-2 has 18 eligible cells instead of
  22 [report §3, §6]. "Level problem": mean Bybit 168h RV (0.0073 IS) exceeds mean implied weekly variance (0.0062), so the
  H-ACFR-12 rule fires in 13 % of weeks (definition mismatch) [report §5.6].

## OPTW1 (+ OPTW1-R ETH re-test, OPTW1-F7/F8): crypto options wave 1

- **Programme / family / ids:** OPTW1; family labels `OPTW1-O1` (H-OPTW1-1..5), `OPTW1-O2` (-6..8), `OPTW1-O3` (-9..11, -13),
  `OPTW1-O5` (-12), `OPTW1-F` (-F7, -F8), `OPTW1-R` (-8R, -8Rp, -1R, -6R, -D1); 20 ids. Draft 3abdcbc (2026-12-24); the registry
  block "landed byte-identical in 421053d, because of a concurrent-commit race" (diary mistake entry); step-0 coverage audit
  0dfb654 [optw1_2026-12-24.md Registration]. F7/F8 registered with the results in ce92cda (2026-12-24) "before the logger's first
  forward day". OPTW1-R registered in 865e771 (2026-12-24) "before any ETH print statistic", disclosing the model-priced results.
  Reports `research/reports/optw1_2026-12-24.md`, `research/reports/optw1_eth_retest_2026-12-24.md`.
- **Motivation:** H-OPTW1-1 "This is the use the RVX / ACFR forecasters were built for: the VRP should be largest when implied
  variance is high relative to what realised variance is expected to be"; H-OPTW1-7 "Isolates the hedge-execution effect; adverse
  selection could eat the fee saving"; H-OPTW1-8 "Hedge frequency trades cost against variance; the optimum depends on cost and
  gamma (Whalley-Wilmott style bands)" [registry]. Payer: option buyers (VRP); the maker hedge earns the perp spread.
- **Primary:** the block's headline is H-OPTW1-1 (O1 "pre-specified headline (M2, demeaned signal, threshold 0.25, short only)"),
  success "3a per cell (headline IS p < 0.15 and HO mean > 0); std reported". Statistics: weekly net P&L in % of USD 250k (flat
  weeks = 0), NW HAC t lag 4; DSR N = 349 (310 OPTW1 variants + 39 prior options trials); CSCV PBO 10 blocks; purged monthly
  expanding walk-forward (HO uses the selection frozen at the last IS refit); BH q per family; paired stationary block bootstrap
  (block 4, 2,000 reps); placebo gates (2,000). Priors: -1 0.25, -2 0.25, -3 0.2, -4 0.1, -5 0.2, -6 0.3, -7 0.45, -8 0.25,
  -9..-12 0.2, -13 0.15, -F8 0.2, -F7 0.5, -8R 0.2, -8Rp 0.25, -1R 0.2, -6R 0.2, -D1 0.5.
- **Data:** cells B1 (BTC next-day ATM straddle, 2,159 entries 2021-01-04..2026-12-04, prints), B7/B7s (BTC weekly straddle /
  25-delta strangle, 310 entries, prints 308/310 and 263/310), E7/E7s (ETH, SVI smile + VOLX half-spread model, 310 entries); HO =
  23-24 weeks. Costs: option fee min(0.03% S, 12.5% price) per leg per side + delivery; half-spread with tick rounding; perp hedge
  taker 7.5 bp + funding; maker model: post at the hourly touch, fill iff Binance 1m trades 1 bp through within the hour, maker
  fee 2 bp; 1.5x sensitivity. OPTW1-R: real Deribit ETH prints only available 2024-11-29..2026-12-11 (83 IS / 24 HO weeks;
  5.18 M ETH option trades, 46 MB; free history.deribit.com window ~25 months).
- **Key numbers [optw1 §Verdicts; L2887-L2912]:**

  | id | verdict IS / HO | key numbers |
  |---|---|---|
  | H-OPTW1-1 | inconclusive / inconclusive (all 5 cells) | IS %/wk (p): B1 -0.17 (0.92), B7 +0.05 (0.21), B7s +0.00 (0.47), E7 +0.11 (0.155), E7s +0.01 (0.46); HO B1 -1.23, B7 +0.08 (1 trade), E7 -0.10 (3 trades); DSR 0 |
  | H-OPTW1-2 | inconclusive / inconclusive | vs always-on Sharpe diff B1 +1.13 (p 0.004), others p >= 0.10; placebo p 0.23 / 0.28 / 0.41 / 0.31 / 0.26 |
  | H-OPTW1-3 | inconclusive / inconclusive | 1d OOS R^2 gain M2 5.6 %, V2 6.1 %, HAR 2.3 % (DM t 3.7 / 3.1); slope t 9.0 (M2), 9.5 (V2), 5.6 (HAR) IS |
  | H-OPTW1-4 | contradicts / contradicts (B1, E7, E7s) | IS -0.22 to -0.44 %/wk |
  | H-OPTW1-5 | contradicts / contradicts | WF IS -0.13 %/wk (t -2.28); HO 0 (frozen pick never fired); PBO 0.11 |
  | H-OPTW1-6 | inconclusive (B7, E7); B1 contradicts | B7 +0.10 (p 0.23), E7 +0.16 (p 0.22), B1 -1.13 %/wk |
  | H-OPTW1-7 | supports (3a tier) / supports (3a tier) | maker - taker B7 +0.079 %/wk (t 10.8), E7 +0.044 (t 1.8), B1 +0.085 (t 17.4); HO pooled +0.05; B7 HO +0.0298 (t 1.34, p 0.090) [L2901, L2902] |
  | H-OPTW1-8 | supports (3a tier) / supports (3a tier) | WF IS +0.208 %/wk (t 1.96, p 0.025, Sharpe 0.92); HO +0.051 (t 0.92, p 0.18); PBO 0.19; DSR ~0 [L2897, L2898] |
  | H-OPTW1-9 | contradicts (BTC) / inconclusive (ETH) | BTC IS -0.13 (t -2.26), HO -0.30; ETH IS -0.13 (t -1.26), HO +0.09 |
  | H-OPTW1-10 | inconclusive | BTC -0.10 (t -1.6), ETH -0.09 (t -1.3) |
  | H-OPTW1-11 | contradicts (BTC) / inconclusive (ETH) | BTC -0.16 (t -1.94), HO -0.32; ETH +0.08 (p 0.24), HO -0.24 |
  | H-OPTW1-12 | contradicts / contradicts | IS -0.36 %/wk (t -4.6), HO -0.40 |
  | H-OPTW1-13 | inconclusive / inconclusive | O3 IS -0.16 (t -1.4), HO -0.24; O5 IS -0.07, HO -0.17 |

  Grid book candidates under the non-headline rule (IS p < 0.15, HO > 0, BH q < 0.10): none; 22 variants had IS p < 0.15 with HO
  > 0, BH q 0.58-0.99; all DSRs ~0 (N 349).
- **OPTW1-R (ETH at prints) [optw1_eth_retest Results; L2913-L2922]:** H-OPTW1-8R WF IS +0.011 %/wk (t 0.11, p 0.46), HO +0.071;
  H-OPTW1-8Rp frozen pick IS +0.004 (t 0.04, p 0.48), HO +0.064 (1.5x costs IS -0.022); H-OPTW1-1R E7 IS +0.118 (t 0.94, p 0.17),
  HO +0.227 (t 1.74); E7s IS +0.071 (p 0.18), HO +0.086 (t 1.80); H-OPTW1-6R always-on E7 maker IS +0.100 (p 0.36), HO -0.073 (SVI
  same weeks +0.212 / +0.243). All inconclusive / inconclusive. H-OPTW1-D1: ETH SVI 7d ATM - traded ETH IV +1.19 vol pts (sd 2.3,
  n 107; 2024 +1.88, 2025 +0.97, 2026 +1.36); BTC same weeks +0.62. DSR with N = 443 ~0; PBO 0.11 (8 blocks).
- **Verdicts / tiers:** §3a tier flags: H-OPTW1-7 and H-OPTW1-8 "supports (3a tier)" in both segments (recorded verdict strings
  [L2897-L2902]). H-OPTW1-8's pass is "fragile": post-hoc ETH haircut drops WF IS to +0.082 (p 0.20), failing 3a; "H-OPTW1-8's 3a
  pass is not confirmed on the data that can be priced" [optw1_eth_retest §What this changes]. Recorded verdict stays. DSR ~0
  (N 349; N 443 for OPTW1-R).
- **Conclusion (report):** "Timing short straddles with our vol forecasters (O1) does not make money that survives costs"; "The
  maker hedge is real money. It is the one robust finding, and it is a cost component, not a strategy." OPTW1-R: "At real prices,
  nothing in the re-test reaches the 3a tier"; H-OPTW1-F8 forward read not recommended as a confirmation test.
- **Strategy backtests:** always-on short baselines (%/wk, base): B1 -1.22 (t -4.6) IS / -3.07 HO; B7 +0.03 (t 0.2) / -0.04; E7
  +0.12 (t 0.5) / +0.22. Cost decomposition always-on short (% of capital per trade): B7 premium 5.70, payoff -5.38, fees 0.06,
  delivery 0.01, hedge P&L -0.02, hedge cost 0.16, funding 0.05; E7 premium 7.39, payoff -7.13. Tails: B7 always short (maker)
  worst week -11.8 % (2021-02-05), CVaR95/99 -6.8/-9.8, max DD -28.7 %; E7 worst -25.7 % (2021-04-16), max DD -44.4 %; O2 WF stream
  worst week -6.1 % (2022-11-04), CVaR95/99 -3.8/-6.0, max DD -12.9 %. H-OPTW1-8 WF per-year: 2021 +0.44, 2022 +0.51, 2023 +0.10,
  2024 -0.06, 2025 -0.12, 2026 +0.19 %/wk; 94 % of its cumulative P&L (51.1 of 54.6 %-pts) from always-on ETH picks 2021-08..
  2023-03. Frozen HO pick (G_E7_BAND10_MSKIP) IS +0.161 (p 0.033), traded 3 times in HO. OPTW1-R tails at prints: always-on E7
  worst week -10.6 % (2026-08-14), CVaR95 -8.3 %, max DD -21 %; frozen pick worst -4.6 %, max DD -5.1 %. Book delta: not reported.
- **Forward reads:** H-OPTW1-F8 (frozen pick on live ETH quotes, 26 Friday decisions, supports iff mean > 0, NW t >= 1.04, cost
  <= 1.5x model) and H-OPTW1-F7 (maker - taker on live tape): registered, logger "built, NOT started"; no rows found.
- **Disclosed issues:** registry concurrent-commit race (421053d); ETH model bias (SVI ~1.2 vol pts rich, half-spread 1.05 % vs
  0.87 % modelled) [optw1_eth_retest §5]; free ETH history window does not reach 2021-23.

## OPTW2: greek-isolated, delta-hedged crypto options with model fair value, judged against Book v1b

- **Programme / family / ids:** OPTW2; family labels `OPTW2-FV` (B1..B7), `OPTW2-K` (K1), `OPTW2-G` (G1, G1a, G1h, G2, G3),
  `OPTW2-V` (V1..V3), `OPTW2-R` (R1, R2), `OPTW2-W` (W1, W2), `OPTW2-P` (P1, P2), `OPTW2-M` (M1), `OPTW2-E` (E1), `OPTW2-BK`
  (BK1, BK2); 26 ids (25 tested; E1 not run). Registered alone "before any OPTW2 statistic" in 44f16a4 (2026-12-25); user review
  amendment (items 1-11) folded in before registration; 3 operational clarifications logged before any book statistic
  [optw2_2026-12-25.md Records]. Report `research/reports/optw2_2026-12-25.md`.
- **Motivation:** H-OPTW2-BK1 "The user's goal: an uncorrelated return stream relative to the book that passed the walls";
  H-OPTW2-G1 "30-45 d costs ~0.9 vol pts vs 1.6 at 3-10 d; holding to expiry pays the spread once; the gate only sells when the
  forecast VRP clears cost + bias + margin"; H-OPTW2-B1 "a dynamic model with jumps (crypto short-tenor skew) may extrapolate the
  surface one day ahead better; that is what a quoting model needs" [registry]. Payer: option buyers (VRP) for G; mispriced marks
  for B6.
- **Primary (as marked in the registry/report):** B1 (PRIMARY FV, prior 0.3: Bates beats per-expiry SVI on next-day mark-IV
  RMSE); G1 (PRIMARY, prior 0.2: gated S35 short 25-delta strangle ladder, 30-45 d, held to expiry, maker band hedge, stress-sized,
  net > 0 pooled BTC+ETH by week); V2 (primary V), R2 (primary R), W2 (primary W), P1 (primary P), BK1 (PRIMARY BK, prior 0.12:
  G1 earns a place in Book v1b, walk-forward). Statistics: weekly net P&L in % of USD 250k per coin, one-sided NW p; DSR N = 1,001
  (455 prior + 182 variants x 3 streams), DSR ~0 for every book; BH within family (no non-headline variant q < 0.10; G1a GAM2 and
  G1a H16 meet the 3a numbers but q 0.26). Book test: stream vol-scaled to 10 %, added to v1b at 1/3, gated half-yearly by its own
  3a test on past data.
- **Data:** Deribit BTC options (prints/marks) 2020-01..2026-12-03 (FV: 2,513 BTC days, 759 ETH days); books pooled by week over
  BTC (2021-01..) and ETH (2024-11..); HO 22 BTC and 25 ETH weeks. Entry Friday 08:00 on per-expiry SVI surface, mid +/- rolling
  half-spread (median-regression cost model K1), fees min(0.03 % S, 12.5 % premium) (maker = taker = 0.0003 verified 2026-12-25),
  hourly perp hedge at entry IV (BAND10 maker chase headline), funding paid, tranche stress-sized (worst of 12 gap x IV scenarios =
  2 % of capital). Markout pilot: 71 BTC tick days 2026-09-25..12-04 (HO only).
- **Key numbers [report Verdicts table; L3159-L3208]:**

  | id | verdict IS / HO | key numbers (IS / HO) |
  |---|---|---|
  | B1 (primary FV) | inconclusive / inconclusive | Bates - SVI -0.20 vol pts (t 3.5) / +0.07 |
  | B2 | contradicts / contradicts | Heston - SVI next hour +0.80 (t 11.8) / +0.40; next day +0.63 / +0.65 |
  | B5 | supports / supports | residual reversion daily slope SVI -0.95, Bates -0.53, Heston -0.33; all t > 30 IS, > 8 HO |
  | B6 | supports / supports | SVI taker +10.0 bp/day (t 6.1) / +10.7 (t 2.5); maker-EV +12.1 / +12.2; Bates taker -0.9 / +3.1 |
  | G1 (primary) | inconclusive / inconclusive | +0.019 %/wk (p 0.064) / -0.012 |
  | G1a | inconclusive / inconclusive | +0.056 %/wk (p 0.039, weekly Sharpe 0.71) / -0.006 |
  | G2 | contradicts / contradicts | short -0.088 (t -7.2), long -0.197, gated -0.092 |
  | V1 | contradicts / contradicts | long vega -0.27 / -0.13; short -0.26 / -0.23 |
  | V2 (primary V) | contradicts / contradicts | -0.134 (t -8.7) / -0.126; signal-sign placebo p 0.001 |
  | V3 | contradicts / contradicts | -0.073 / -0.090 |
  | R1 | inconclusive | long -0.032 (p 0.73) / -0.003; short -0.196 |
  | R2 (primary R) | contradicts / contradicts | -0.043 (t -2.3) / -0.018 |
  | W1 | contradicts / contradicts | long -0.59, short -0.53 |
  | W2 (primary W) | inconclusive / inconclusive | -0.103 (t -2.5) / +0.002 |
  | P1 (primary P) | inconclusive / inconclusive | +0.044 (p 0.24) / -0.27 (t -2.0) |
  | M1 | descriptive (HO only) | net markout -1.74 / -1.85 / -1.90 / -2.48 bp at 1m / 10m / 1h / 1d |
  | BK1 (primary BK) | inconclusive / inconclusive | walk-forward dSharpe IS +0.08 (p 0.23), HO -0.20 [L3205, L3206] |
  | BK2 | supports / supports (B6 SVI only) | B6 SVI walk-forward dSharpe IS +0.85, HO +1.72 (p ~0) [L3207, L3208] |

- **Verdicts:** primary G1 inconclusive/inconclusive; BK1 inconclusive/inconclusive; B1 inconclusive. §3a: G1/G1a not 3a
  (holdout sign wrong). DSR ~0 at N 1,001.
- **Conclusion (report):** "No greek-isolated, delta-hedged option book passes the walls"; "Gamma and theta are the same trade";
  "B6 SVI residual reversion is the one result worth chasing ... It needs verification on real quotes or ticks before anyone
  believes it"; "Option market making at Deribit fees: not viable at the touch"; quoting model: per-expiry SVI anchored to each
  instrument's own last mark.
- **Strategy backtests:** S35 G1 gated: 112 tranches; worst week -2.4 %, CVaR95 week -0.7 %, max DD -2.4 % (stress sizing); G1a
  always-on: 364 tranches, worst week -2.5 %, CVaR95 -1.5 %, max DD -4.6 %; per year G1a 2021 +0.10, 2022 +0.14, 2023 0.00, 2024
  +0.09, 2025 -0.03, 2026 +0.01 %/wk. G1a BTC decomposition: gamma-weighted VRP +0.087 % per tranche, hedge error +0.061 (t 5.5),
  control-variate t 0.07 vs raw t 1.76. Book test (v1b Sharpe IS 1.40, HO 1.43): B6 SVI corr -0.02, walk-forward dSharpe +0.85
  (p 0.00) IS / +1.72 HO; G1 corr -0.14, dSharpe +0.08 (p 0.23) / -0.20; G1a corr -0.13, +0.05 (p 0.33) / +0.03. B6 at 1x USD 250k
  notional (information): v1b Sharpe 1.55 -> 2.04 IS, 1.43 -> 2.11 HO, ~5.7 %/yr added; vol-scaled stream ~7x leverage on trade
  days. B6: 353 BTC and 31 ETH trades in 6 years (report), top 5 % of trades = 44 % of P&L.
- **Disclosed corrections (later):** SVIX found B6's next-day selection look-ahead ("It used only instrument-days whose instrument
  also traded in hour 07 of the next day, and its threshold used the next day's half-spread") and a trade-count discrepancy
  (parquet 367 BTC / 44 ETH vs report 353 / 31); "noted in the diary. Recorded rows are not rewritten" [svix_2026-12-27.md §3,
  §What this changes; commit 19df2c8 registration]. B6 OPTW2 rows L3169/L3170 and BK2 rows L3207/L3208 remain "supports".
  The tick download was approved via the coordinator but blocked by the session permission system (not downloaded in OPTW2).

## SVIX + MKOUT: the OPTW2 SVI-residual lead on real Deribit executions; passive option markouts over 25 months

- **Programme / family / ids:** SVIX (family `SVIX`: H-SVIX-1, -2, -4, -5, -6, -F1, D-SVIX-3, D-SVIX-F2; 8 ids) and MKOUT (family
  `MKOUT`: H-MKOUT-1..6, D-MKOUT-7; 7 ids). Registered alone "before any SVIX or MKOUT statistic" in 19df2c8 (2026-12-27),
  disclosing what was seen (OPTW2 B6 and markout-pilot results, signal counts without outcomes, fee check) [svix_2026-12-27.md
  Records]. Report `research/reports/svix_2026-12-27.md`.
- **Motivation:** H-SVIX-1 "OPTW2 B6 assumed execution at mark +/- modelled half-spread and a free hedge of the surface move; real
  prints settle whether the residual can be harvested by a taker"; H-MKOUT-1 "The pilot (71 BTC HO days) said the fee, not adverse
  selection, kills it; the full window and ETH test it" [registry].
- **Primary (marked in report):** H-SVIX-1 (prior 0.12): B6 on real aggressor prints, PIT set, delta-hedged, net; NW lag 5 on the
  daily series one-sided; trade-level day-clustered t; sign and time-shift placebos (both p < 0.15 needed for supports/3a); DSR
  N = 1,020 (1,001 + 19). H-MKOUT-1 (prior 0.85): passive net markout < 0 at 1m/10m/1h/1d; NW lag 5 pooled daily; supports iff all
  four horizons mean < 0 with one-sided p < 0.05 IS and HO.
- **Data:** free Deribit tick data (aggressor-side prints) 2024-11-21..2026-12-26; SVIX signal days BTC 490, ETH 154 qualifying
  instrument-days; MKOUT ~7.1 M non-block non-combo prints matched at 1 h. Fee check 2026-12-27: 944 BTC and 722 ETH options,
  maker = taker = 0.0003; min size 0.1 BTC / 1 ETH.
- **Key numbers [report Verdicts; L3298-L3323]:**
  - H-SVIX-1: daily -8.54 bp (t -1.90, p_neg 0.029, 74 days) IS / -5.43 (t -0.78, 34 days) HO; trades -16.1 (t -3.7, n 152) /
    +4.5 (t 0.5, n 86); placebos sign p 0.96, shift p 0.48 [L3298, L3299].
  - H-SVIX-2 (OPTW2 replica set): daily -12.33 (t -3.91) / +3.19 (t 0.27); OPTW2 model P&L on the same trades +5.2 / +4.7
    [L3300, L3301]. H-SVIX-4 (free SVI-level hedge): -7.17 (t -1.96) / +1.82 (t 0.56) [L3302, L3303]. H-SVIX-5: walk-forward gate
    never opens, dSharpe 0 / 0; static 1x -1.50 (v1c 1.39 -> -0.12) / +0.02 [L3306, L3307]. H-SVIX-6: 12/12 cells negative IS,
    10/12 HO; median cell -8.1 / -6.5 bp [L3308, L3309]. D-SVIX-3: entry cross vs mark +0.13 / +0.83 bp; model half-spread 4.8 /
    6.1 bp; fill rate 40 % / 32 % [L3304, L3305].
  - H-MKOUT-1: -1.37 / -1.52 / -1.82 / -1.84 bp IS (t -61 / -69 / -72 / -16); -1.47 / -1.62 / -1.72 / -1.88 HO (t -40 / -34 / -26
    / -8) [L3310, L3311]. H-MKOUT-2 zero-fee 1m +1.08 (t 42) / +0.74 (t 20) [L3312, L3313]. H-MKOUT-4: 0 of 32 cells positive;
    best BTC <= 2 d / |delta| < 0.10 at -0.38 bp [L3316, L3317]. H-MKOUT-3, -5, -6 inconclusive [L3314-L3321]. Break-even fee
    0.005-0.007 % (BTC), 0.010-0.016 % (ETH) vs 0.03 % charged [D-MKOUT-7, L3322, L3323].
- **Verdicts:** H-SVIX-1 contradicts / contradicts; H-SVIX-2, -4, -5 inconclusive; H-SVIX-6 supports (of the negative sign);
  H-MKOUT-1 supports / supports; H-MKOUT-2 supports; H-MKOUT-4 contradicts; others inconclusive. H-SVIX-F1 / D-SVIX-F2 pending (read
  2027-06-30). DSR ~0 (N 1,020). §3a: never passes (stream never enters v1c).
- **Conclusion (report):** "The B6 SVI-residual trade does not survive real executions"; "Execution cost is not what kills it; the
  missing hedge is"; "Market making at the touch loses at Deribit's 0.03 % fee, at every horizon, in both coins and both segments".
- **Strategy backtests:** B6 on real prints (taker, delta hedge set once at entry, median holding 25 h): IS 152 trades net -16.1
  bp, HO 86 trades +4.5 bp per trade; stand-alone return -15.2 %/yr IS, +8.0 %/yr HO; corr with v1c +0.03 daily; book dSharpe 0
  (gate shut). By direction IS buys -21.0 bp (n 110), sells -3.1 (n 42); HO buys +32.1 (n 54), sells -42.2 (n 32). Sensitivities
  IS/HO: hedge cost 0 bp -7.7 / -4.5; 60 s latency -8.9 / -5.9. Max DD / ES5 / Sharpe: not reported.
- **Caveat stated:** "The mark-based B6 holdout was already used by OPTW2. Only the execution layer is new information there."

## OPTW3 + OPTW3-FIX: options wave 2 remainder on real execution (skew, expiry pinning, convex trend, tail hedge, structured income)

- **Programme / family / ids:** OPTW3; family labels `OPTW3-O4` (4a, 4, 4b, 4c, 4d, 4bk, D-4n), `OPTW3-O7` (7, 7b, 7c, 7d, 7m, 7bk,
  D-7n), `OPTW3-O8` (8, 8b, 8c, D-8n), `OPTW3-O9` (9, 9b, 9c, 9d, D-9n), `OPTW3-O10` (10, 10a, 10b, 10c, 10bk, D-10n), `OPTW3`
  (BK, D-6, D-0); 32 ids (25 H + 7 D). Registered alone "before any OPTW3 statistic" in d1ce55f (2026-12-27), with "real-print
  execution hierarchy, cost break-evens, power and DSR count stated" [optw3_2026-12-27.md Records; commit d1ce55f]. Results commit
  a968252; bug-fix rerun OPTW3-FIX commit 64147f1 (2026-12-27). Report `research/reports/optw3_2026-12-27.md` (with the
  "Correction 2026-12-27 (OPTW3-FIX)" section). Ledger: OPTW3 k = 81 (N 1,140).
- **Motivation:** H-OPTW3-4a "Charter: measure the payment before any rule. A positive mean says put buyers pay a skew premium";
  H-OPTW3-4 "If insurance demand overshoots both its history and what realised skew justifies, selling the rich wing and buying the
  cheap wing earns the overshoot"; H-OPTW3-10 "Call buyers pay for upside convexity"; H-OPTW3-9 "If v1c's tail days coincide with
  BTC sell-offs, cheap convex puts cut the tail more than they cost"; H-OPTW3-8 "convexity and capped losses can lower book risk
  even if the stand-alone mean is lower" [registry].
- **Primary (marked in report):** H-OPTW3-4 (prior 0.04: RR when z_rr and z_e both beyond +/-1; payment H-OPTW3-4a "first");
  H-OPTW3-7 (prior 0.05: pin to K* vs Thursday control); H-OPTW3-8 (prior 0.06: v1c with spread-expressed BTC/ETH trend has a
  higher Sharpe); H-OPTW3-9 (prior 0.05: BTC put-spread overlay raises v1c's mean/|ES5|); H-OPTW3-10 (prior 0.06: BTC 25-delta 7 d
  covered call overlay > 0). Block rule (OPTW2): supports iff IS p < 0.05 and HO one-sided p < 0.05; 3a iff IS p < 0.15 and HO > 0;
  contradicts iff IS < 0 with p_neg < 0.05 and HO <= 0; placebos and the ALL-MODEL IS sign must pass. NW lag 4 weekly; book ids
  by paired stationary bootstrap; DSR N = 1,140 (1,059 + 81); BH within each neighbourhood (lowest q 0.53, BTC CSP 10-delta 35 d).
- **Data:** BTC options 2021-01..2026-12, ETH 2024-11..2026-12; execution hierarchy: real prints in the tick window (2024-11..),
  calibrated quote model before (model era 2021-01..2024-11); HO 25 weeks (BTC 61.7k on 2026-07-03, peak 86k, 44.8k on 12-18,
  -48 % peak to trough). Perp hourly data to 2026-12-21. Real-print entry costs 35-45 % lower than the model (BTC O4 legs 65 vs
  115 USD per tranche).
- **Key numbers [report Verdicts; L3426-L3489; corrections L3624-L3644]:**

  | id | verdict IS / HO | key numbers (IS / HO) |
  |---|---|---|
  | H-OPTW3-4a | inconclusive / inconclusive | per vega -6.8 vol pts (t -1.6) / -0.0; % CAP -0.21 (t -2.9) / +0.01; hedge funding +0.22 % CAP per tranche offsets it [L3426, L3427] |
  | **H-OPTW3-4** | inconclusive / inconclusive | -0.018 %/wk (t -1.14) / -0.015; placebos p 0.49 / 0.54; DSR ~0 [L3428, L3429] |
  | H-OPTW3-4b | contradicts | -0.040 (t -1.86) / -0.020 |
  | H-OPTW3-4d | inconclusive | -0.011 (t -2.35) / +0.025 (t 2.1, 4 trades) -> corrected +0.029 (t 2.05) [L3624, L3625] |
  | **H-OPTW3-7** | contradicts / contradicts (registered rule; "not interpretable") | x(Fri) - x(Thu) +0.27 (t 4.34) / +0.36 (t 2.25) [L3440, L3441] |
  | H-OPTW3-7c | contradicts | settlement-hour vol +0.183 log (t 4.55) / +0.034 |
  | H-OPTW3-7m | contradicts / contradicts | 8 h short straddle -0.364 % CAP per Friday (t -3.76) / -0.249 (t -3.13); gross mid -0.16 / -0.03 |
  | **H-OPTW3-8** | inconclusive / inconclusive | v1c Sharpe 1.310 vs 1.375 (d -0.065, p_ge0 0.15) / 1.494 vs 1.416 (+0.079 -> corrected +0.077) [L3454, L3455, L3628] |
  | H-OPTW3-8b | contradicts | -0.50 R per trade (t -2.16, n 99) / -0.38 (n 9) -> corrected -0.386 |
  | H-OPTW3-8c | inconclusive | trade CVaR10 -0.56 vs -1.15 R (p < 0.001) both segments; book ES5 d +0.00008 (p 0.24) / -0.00016 |
  | **H-OPTW3-9** | inconclusive / inconclusive | d(mean/|ES5|) -0.0004 (p_le0 0.86) / +0.0003; timing placebo p 1.00; cost 0.1 %/yr [L3462, L3463] |
  | **H-OPTW3-10** | inconclusive / inconclusive | -0.036 %/wk (t -0.19) / -0.363 -> corrected -0.305 (t -0.44, 24 wk); DSR ~0 [L3472, L3473, L3632, L3633] |
  | H-OPTW3-10a | inconclusive | gross premium +0.174 (p 0.062) / -0.231 -> -0.151 |
  | H-OPTW3-10c | inconclusive | CSP 25-delta 7 d +0.151 (p 0.19) / -0.178 -> -0.101 |
  | H-OPTW3-10bk | contradicts / contradicts | WF dSharpe -0.98 (p_ge0 0.016) / 0; static HO -1.63 -> -1.49 [L3482, L3483, L3640, L3641] |
  | D-OPTW3-6 | data-blocked | event vol not tested (no PIT event calendar 2021-2026) |

- **Verdicts:** no primary supports; no 3a tier; "Nothing in OPTW3 earns a place in Book v1c, and no forward loop is recommended."
  DSR ~0 (N 1,140).
- **Conclusion (report):** "Skew trades on Deribit with a perp hedge are basis/funding trades"; "Keep expressing crypto trend with
  perps"; "Do not buy downside puts to protect v1c. Its tail is not BTC crashes" (v1c's worst week coincided with BTC +31 %);
  "Covered calls / cash-secured puts: no"; "pinning to heavy strikes is not visible."
- **Strategy backtests / book contribution (H-OPTW3-BK ranking, 1x CAP, half-yearly WF 3a gate):** WF dSharpe IS/HO and static
  dSharpe IS/HO: O9 P3 0/0, -0.013/-0.017; O9 P1 0/0, -0.024/+0.011; O9 P2 backspread 0/0, -0.035/+0.053; O4 7 d RR 0/0,
  -0.058/+0.109 (corrected +0.128); O8 spread trend (replacement) -0.065/+0.079; O4 primary 0/0, -0.159/-0.127; ETH CC 25-delta
  -0.43/-1.38; ETH CSP -0.94/-0.65; BTC CSP 25-delta WF -0.45/0, static -0.45/-1.06 (corrected -0.87); BTC CC 25-delta WF -0.98/0,
  static -0.88/-1.63 (corrected -1.49); O7m -1.79/-1.07. O8: mean R per trade +0.03 (options) vs +0.53 (perps); v1c max DD IS
  -9.0 % vs -8.7 %; v1c daily ES5 IS 1.185 % vs 1.177 %. O9 overlay vs cost-equivalent size cut (IS): max DD -9.27 % vs -8.93 %,
  ES5 1.18 % vs 1.17 %, worst week -5.34 % vs -5.22 %. v1c mean 13.3 %/yr; P1 put spreads cost 2 bp/wk (~1.04 %/yr), net cost
  0.10 %/yr.
- **Disclosed bugs/corrections:** (1) an ITM cost-model bug found and fixed before any verdict (diary); (2) the registered O7
  Thursday control has a look-ahead (K* uses volume through Friday 00:00, including Thursday's own trading); verdict recorded as the
  rule gives it with the flaw stated; post-hoc Friday diffusion null: BTC excess +0.001 (t 0.03), ETH +0.03 (t 0.3), "no measurable
  pin"; (3) OPTW3-FIX: `optw3.common.Ctx3` kept only the first expiry of each SVIX extension snapshot (BTC after 2026-12-04: 127
  of 148 fits dropped; found by O6FOMC); fixed in commit 64147f1 with a new test; bug-fix rerun, no new registration; 21 CORRECTION
  rows appended (L3624-L3644; 43/64 rows unchanged); "No verdict changes, no 3a tier opens" [optw3 §Correction; commit 64147f1].

## TCAL: option cost calibration from Tardis.dev free first-of-month Deribit quotes

- **Programme / family / ids:** TCAL; family label `TCAL`; 10 ids (H-TCAL-1, -2, -3, -4a..-4f, -5). Registered "before any TCAL
  statistic" in 048d031 (2026-12-24), prior OPTX/OPTW1/OPTW1-R results disclosed [tardis_calibration_2026-12-24.md Records].
  Report `research/reports/tardis_calibration_2026-12-24.md`. Ledger k = 12 (DSR N 455).
- **Licence:** Tardis.dev ToS §9.1-9.5: internal research allowed, no redistribution, derived data only in reports or as
  >= 10-minute aggregates; all Tardis-derived files under git-ignored `data/`; the report "contains aggregate statistics only".
  This fact sheet reproduces aggregate statistics only.
- **Motivation:** calibrate the option cost model that drives OPTX/OPTW1 (the VOLX half-spread model) against real quoted
  spreads; measure maker fill rates and SVI richness against the real book; re-price the short-vol books. No payer stated (cost
  measurement programme).
- **Primary:** none marked. H-TCAL-1/-2/-3 descriptive (registered descriptive rules, e.g. "the VOLX model understates the quoted
  half-spread" iff day-clustered mean log ratio > +0.10 with p < 0.05); H-TCAL-4a..4d book re-pricings with "3a / contradicts as
  in the block header"; H-TCAL-4e MODEL-DEPENDENT; H-TCAL-4f information; H-TCAL-5 low power. Priors: 1 0.6, 2 0.5, 3 0.6, 4a 0.2,
  4b 0.2, 4c 0.1, 4d 0.2, 4e 0.15, 4f 0.3, 5 0.2.
- **Data:** Tardis.dev free first-of-month Deribit BTC/ETH option quotes, 81 of 93 days (2019-04-01..2026-11-01) downloaded
  (16.75 GB, reduced to 81 MB hourly aggregates); 72 days in the panel; 398,804 instrument-hours (BTC 130,671, ETH 120,806 valid);
  12 days missing after the free quota (HTTP 429, "data transfer limit"); HO coverage one day (2026-10-01). options_chain samples not
  downloaded (quota), so the IV-inversion validation was not run.
- **Key numbers [report §H-TCAL-1..5; L3139-L3158]:**
  - H-TCAL-1: log(quoted half / VOLX model half), all buckets: BTC +0.71 (t 22.1) [quotes 2.0x the model; 08:00: +0.81, t 27.2],
    ETH +0.88 (t 16.9) [08:00 +1.03, t 16.6]; understated in 31 of 32 coin x bucket cells; vs the print proxy (BTC) +0.40 (t 18.8),
    quotes 1.49x the proxy. Calibrated model BTC beta (-1.71, +4.28, -0.60, +0.50), R^2 0.57 IS / 0.73 HO; ETH (-1.97, +4.12, -0.54,
    +0.53), R^2 0.48 / 0.58 [L3139, L3140].
  - H-TCAL-2: BTC maker fill within 1 h: all options sell-at-ask 9 %, buy-at-bid 13 %; ATM 3-10 d 24 % / 28 % [L3141].
  - H-TCAL-3: SVI - quoted mid at 08:00: BTC 7d +0.45 (t 2.5, p 0.014), BTC 30d +0.72 (t 5.5, p < 0.001), ETH 7d +0.08 (p 0.93),
    ETH 30d -2.52 (p 0.45; outlier-driven, medians +0.4); vs bid medians +1.22 to +2.11 [L3143].
  - H-TCAL-4 (weekly % of USD 250k): 4a H-OPTX-1 replica IS -0.188 (t -1.40, p 0.92), HO -0.138, 1.5x IS -0.442 (t -3.3),
    inconclusive [L3145, L3146]; 4b OPTW1 B7 headline +0.016 (p 0.39) / +0.070, inconclusive [L3147, L3148]; 4c OPTW1 B1 headline
    -0.489 (t -3.95) / -1.512, contradicts [L3149, L3150]; 4d always-on B7 maker hedge -0.079 (p 0.71) / -0.108, inconclusive
    [L3151, L3152]; 4e ETH (model-dependent) headline +0.043 / -0.108, always-on maker -0.085 / +0.104 [L3153, L3154]; 4f maker
    option entry +0.044 / -0.032 (information) [L3155, L3156]. 4a calibrated minus proxy -0.20 %/wk (t -4.7).
  - H-TCAL-5 (first-of-month monthly short at real quotes, %/month, IS n 71, HO 1 trade): BTC straddle -0.39 (t -0.70, p 0.76);
    BTC strangle +0.19 (p 0.34); ETH straddle -1.19 (t -1.93, contradicts); ETH strangle -1.03 (p 0.95) [L3157, L3158].
- **Verdicts:** 4c contradicts / contradicts; 4a, 4b, 4d, 4e inconclusive; H-TCAL-5 ETH straddle contradicts (on one HO trade),
  others inconclusive. DSR ~0 everywhere (N 455). No §3a pass ("Nothing here passes 3a, so no new forward read is registered").
- **Conclusion (report):** "Deribit's real quoted spreads are about twice what our cost model assumed"; "On calibrated costs, the
  crypto short-vol family we tested is cost-dominated"; "The edge would have to come from executing the option legs passively."
- **Strategy backtests:** 4a always-on BTC weekly short straddle 2020-01..2026-12 at calibrated cost: IS -0.188 %/wk, Sharpe
  -0.496 [L3145]; worst week -13.2 %, CVaR99 -11.2 %, max drawdown -88 % of capital at 1x notional; every year 2020-2024 negative.
  H-TCAL-5 worst months -16 % (BTC), -20 to -28 % (ETH). Book delta: not reported.
- **Data note:** TCAL verdict fields are free-text strings (e.g. "descriptive: the VOLX model understates the quoted half-spread",
  "BTC_ST inconclusive; BTC_SG inconclusive; ETH_ST contradicts; ETH_SG inconclusive (LOW POWER ...)") rather than the standard
  vocabulary [L3139-L3158].

## O6FOMC (+ P2REREAD, FOMCW, FOMCBASE / fomc_live / fomcv2): FOMC event volatility in BTC/ETH options

- **Programme / family / ids:** O6FOMC; family label `O6FOMC`; 19 ids (11 tested H + 8 D: H-O6F-1, 1a, 1c, 2, 3a, M1, M1x, M1b, M3,
  P1, P2, BK; D-O6F-1d, 1e, 2b, P3, BKn, 0, N). Registered alone "before any O6FOMC statistic" in c0b4a9c (2026-12-27); "the
  unblocked continuation of OPTW3's data check D-OPTW3-6" [o6fomc_2026-12-27.md Records]. Results commit 548f8ea. Report
  `research/reports/o6fomc_2026-12-27.md`. Ledger k = 63 (N 1,203).
- **Motivation:** H-O6F-1 "The named payer (buyers of short-dated convexity into a scheduled macro release) pays a premium for the
  jump if the term structure prices more event variance than is realised, beyond the ordinary daily variance premium. This is the
  payment itself, measured before any rule" [registry]. Cost break-even registered: "M1 needs 1 - RV/IV >= ~9-19 % BTC / 7-15 % ETH"
  [commit c0b4a9c message].
- **Primary:** H-O6F-1 (prior 0.1): event premium pi_e = [(w_e - RV_e) - mean_M (w_m - RV_m)] / w_bar > 0; w = D+1 ATM total implied
  variance at D 08:00 on the PIT SVI surface; RV = 24 hourly squared perp log returns; M = same-weekday non-FOMC days, weeks -4..-1,
  +1..+4. NW HAC lag 1 one-sided t + Student-t location MLE sign check; HO is a sign check (4 dates; MDE ~2.5 SD); MDE 0.35-0.70
  normal-day variances registered (realised MDE 0.44). BH q 0.10 over 11 family ids. DSR N = 1,140 + 63 = 1,203.
- **Data:** event dates from the pre-published FOMC schedule (`data/research/news/events/events.parquet`; its 2026 rows match
  `research.fomcbase`'s six presser dates, plus 04-29 and 12-09), admitted as PIT by desk decision 2026-12-27; IS 50 event dates
  (BTC 50 from 2020-04, ETH 13 from 2024-12), HO 4 (2026-07-29, 09-16, 10-28, 12-09); Deribit options via the OPTW3 execution
  hierarchy (real prints in the tick window), BAND10 MCHASE perp hedge with funding; 1x CAP notional per leg.
- **Key numbers [report Verdicts; L3586-L3623]:**
  - H-O6F-1: pi +0.142 (t 0.83, p 0.20, n 50, MDE 0.44; Student-t loc +0.10) / HO +0.868 (n 4, t 1.57, p 0.058) [L3586, L3587].
  - H-O6F-1a (bump priced): IEV +0.493 (t 2.82; median ratio 1.24) / +0.557; BH q 0.026 [L3588, L3589].
  - H-O6F-1c log form -0.094 (t -1.03) / +0.358 [L3590, L3591]. H-O6F-2 taker vega excess +0.001 (t 0.05, n 13) / -0.028
    [L3592, L3593]. H-O6F-3a payment at mid event - matched -0.167 % CAP (t -1.11) / -0.040 [L3594, L3595].
  - H-O6F-M1 sell straddle -0.543 % CAP per event (t -3.81) / -0.314; ALL-MODEL -0.586; DSR 0 [L3596, L3597]; M1x -0.229
    (t -1.54) / -0.090; M1b buy -0.617 (t -4.39) / -0.313; M3 calendar -0.965 (t -8.82) / -0.664 [L3598-L3603].
  - H-O6F-P1 perp log RV ratio +0.052 (t 0.46, n 51) / -0.266 [L3604, L3605]; H-O6F-P2 pre-FOMC 24 h vol-standardised drift +0.279
    (t 2.39, n 50; BTC +0.34, ETH +0.22) / +0.297; BH q 0.046 [L3606, L3607]; BTC z by sub-period +0.74 (2020-21), +0.44 (2022-23),
    -0.02 (2024-26H1).
  - H-O6F-BK: gate never opens, WF dSharpe 0 / 0; static -0.44 / -0.27 [L3608, L3609].
- **Verdicts:** H-O6F-1 inconclusive / inconclusive; 1a supports / supports; M1, M1b, M3 contradicts / contradicts; P2 supports /
  supports ("stale"); others inconclusive. No §3a. DSR 0 (N 1,203; M1 annualised SR -1.38; best configuration unhedged M1 SR -0.21).
- **Conclusion (report):** "The options market does price FOMC days, roughly fairly, and nothing in this program can be sold at a
  profit. Nothing earns a place in Book v1c, and no forward loop is recommended." Pre-FOMC drift: "a decayed published anomaly ...
  do not trade it".
- **Strategy backtests:** M1 sell straddle: net -0.54 % CAP/event (t -3.8), gross at mid -0.02, option + fee cost 0.42; IS-model era
  -0.62 (n 37), IS-ticks -0.32 (n 13, t -1.8); every year negative (2020 -0.91 ... 2025 -0.06). Round-trip cost of a 1-day straddle
  0.42 % of S IS (real prints 0.16 sell / 0.06 buy) + hedge 0.08 %; break-even (1 - RV/IV) >= 35 % (BTC IS, model era) or ~18 % on
  real prints vs measured -5 %. STR25 sell -0.28 (t -2.5); M1 unhedged -0.24 (t -0.5). Book: M1 corr +0.00 with v1c; unhedged M1
  (descriptive) WF dSharpe +0.10 (p 0.29) IS / +0.50 (p 0.04) HO, explained as a 2021-window artefact (2020 events averaged -4.7 %
  CAP) and "no FOMC specificity". Max DD / ES5: not reported.
- **Disclosed bug:** found the `optw3.common.Ctx3` extension-loader bug (dropped the BTC 2026-12-09 event's D+1 expiry); fixed
  locally in `o6fomc.build.fix_ext`; led to OPTW3-FIX (commit 64147f1) [o6fomc §6].
- **P2REREAD** (registered c67950b, 2026-12-27, "before any 2027 FOMC date"; family `P2REREAD`; 3 ids): H-P2RR-1 (primary, prior
  0.05): forward re-read of H-O6F-P2 on the 8 frozen 2027 FOMC dates, read once on/after 2027-12-31; supports iff mean > 0, one-sided
  p < 0.05 and Student-t location > 0 (n >= 5). H-P2RR-2 (prior 0.6): decay alternative, 2027 z <= z_ref = +0.0323 (20 dates
  2024-01..2026-06); Welch one-sided. D-P2RR-R: no trading or loop follows from the read. No result rows (pending).
- **FOMCW** (registered 50c73bc, 2026-12-27, "before any 2027 FOMC week and before the first v1c forward book day"; family
  `macro_event`; 3 ids): H-FOMCW-1 (primary, prior 0.04, post hoc disclosed): v1c bad weeks (frozen threshold -1.28 %) more frequent
  in the 8 2027 FOMC weeks than other 2027 weeks; one-sided Fisher exact; source lead from FUT-TAIL: bad-week rate 20.5 % in FOMC
  weeks vs 8.3 % otherwise (IS 2021-2026H1, OR 2.85, two-sided Fisher p 0.026, uncorrected); read on/after 2027-12-31. D-FOMCW-R:
  nothing trades from the read. H-FOMCW-H1 (prior 0.05): BLOCKED pending user approval of a 2005-2016 FOMC schedule download. No
  result rows (pending).
- **FOMCBASE / fomc_live / fomcv2** (family `fomc_live`; H-FOMC-1..3, priors 0.25 / 0.2 / 0.2; registered before the 2026-12-09
  meeting; FOMCBASE commit 687ca07, 2026-12-09; live pipeline b6b1d89): speaker baselines (text, acoustic, speech-rate features over
  4 pressers of the current Chair, 396 Chair windows) for a live press-conference pipeline. H-FOMC-1: live hawkishness drift predicts
  the sign of the next 5-15 min BTC/ETH/XAUT move; H-FOMC-2: a "nervous" Chair predicts higher 1-min RV; H-FOMC-3: Q&A-minus-opening
  delivery shift predicts |move|. Each "Evaluated once >= 8 pressers are logged (first look possible after 2027-03; no verdict
  before)". The 2026-12-09 live read is "n = 1, so it is descriptive only and carries no verdict" [fomc_live_2026-12-09.md];
  fomcv2 (2026-12-10) fixed pipeline issues offline, "no hypothesis status changes" [fomcv2_2026-12-10.md]. No result rows.

## VOLMON: monetising the validated vol forecasts as sizing decisions

- **Programme / family / ids:** VOLMON; family labels `VOLMON-1`..`VOLMON-9`, `VOLMON-F0`; 10 ids. Registered in 8ccdc7b
  (2026-12-27) "before any VOLMON statistic" [volmon_2026-12-27.md Provenance]. Report `research/reports/volmon_2026-12-27.md`.
  Ledger: TREND_OVERLAY k = 33 (VOLMON-F0 in FORECAST).
- **Motivation:** "We have vol forecasts that beat their baselines out of sample: RVX M2, ACFR V2_g2 and the per-asset log-HAR. Do
  they make money when used to size positions? The META charter (rule 4) treats each use as its own hypothesis, because 0 of 12
  earlier risk uses survived" [report]. No payer (risk-use programme).
- **Primary:** H-VOLMON-1 (PRIMARY, prior 0.06): spec A within-trade constant-risk resizing with the ACFR V2_g2 24h forecast beats
  fixed R (crypto L20). Rule: §3a tier, supports iff IS one-sided p < 0.15 AND HO difference > 0 AND P-shuffle placebo p < 0.15 AND
  the real IS difference > the P-lag difference. Also marked bold in the report: H-VOLMON-6 (§3a marginal contribution to v1c, prior
  0.05) and H-VOLMON-F0 (futures forecast test, prior 0.35). Inference: paired stationary bootstrap (mean block 20 days, 4,000 reps,
  seed 20261227), NW lag 10 for difference series, NW lag 20 for the futures DM test; DSR N = 33. Other priors: -2 0.06, -3 0.06,
  -4 0.05, -5 0.05, -7 0.25, -8 0.06, -9 0.05.
- **Data:** crypto L20 spec A daily R book, IS 2023-02-01..2026-06-30, HO 2026-07-01..2026-12-18 (1,255 IS / 124 HO entries);
  Book v1c re-walks; futures: 46 TRENDSR markets ('cal' rolls, cached yfinance), HAR refitted every January from 2008. Costs:
  entry maker 2.0 bp + peg slip 1.3 bp; exit taker 5.5 bp + slip 2.0 bp; each resize 7.5 bp; funding omitted (XTA convention).
- **Key numbers [report §1; L3278-L3297]:**

  | id | IS | HO | verdict | key numbers |
  |---|---|---|---|---|
  | H-VOLMON-1 | contradicts | inconclusive | contradicts | dSharpe -0.235 (p(>0) 0.04 [p_le0 0.96], NW t -1.5, CI90 [-0.429, -0.014]) / -0.305; placebo p 0.81; lag placebo -0.02 / +0.19; DSR 0.69 (A0 0.82) |
  | H-VOLMON-2 | inconclusive | inconclusive | inconclusive | -0.093 (p 0.79) / -0.261 |
  | H-VOLMON-3 | inconclusive | inconclusive | inconclusive | -0.104 (p 0.85) / -0.113 |
  | H-VOLMON-4 | inconclusive | inconclusive | inconclusive | -0.043 (p 0.78) / -0.051 |
  | H-VOLMON-5 | inconclusive | contradicts (row) | inconclusive | v1c 1.229 vs 1.167 (+0.063, p 0.23) / 1.067 vs 1.428 (-0.362) |
  | H-VOLMON-6 | contradicts | contradicts | contradicts | 1.071 vs 1.241 (-0.170, p(<0) 0.012) / 1.083 vs 1.419 (-0.337) |
  | H-VOLMON-7 | inconclusive | inconclusive | inconclusive | ES5/sd 2.275 vs 2.251 IS; 2.128 vs 1.957 HO |
  | H-VOLMON-F0 | supports | inconclusive | supports | QLIKE 0.2418 vs 0.2569, DM t 2.51 (p 0.006); HO 0.168 vs 0.180, t 0.51 |
  | H-VOLMON-8 | inconclusive | inconclusive | inconclusive | V11 Sharpe 0.472 vs 0.477 (-0.006, p 0.57) / 0.817 vs 0.759 (+0.057, p 0.30) |
  | H-VOLMON-9 | inconclusive | inconclusive | inconclusive | v1c 1.409 vs 1.394 (+0.015, p 0.30) / 1.430 vs 1.422 (+0.008) |

- **Verdicts / §3a:** primary contradicts; §3a marginal contributions to v1c: H-VOLMON-6 -0.170 IS / -0.337 HO (contradicts),
  H-VOLMON-9 +0.015 / +0.008 (inconclusive), H-VOLMON-5 +0.063 / -0.362. DSR (N 33): primary 0.69, A0 0.82.
- **Conclusion (report):** "The forecasts are better forecasts but not better sizing inputs"; "Use none of these as a sizing input";
  record "now 0 / 21 for risk uses of vol forecasts". Exploratory mechanism (not registered): log(sigma_exit/sigma_entry) correlates
  +0.17 with trade R, so constant-risk sizing shrinks the winning trend legs.
- **Strategy backtests:** L20 spec A book (daily R, Sharpe x sqrt(365)): A0 fixed R IS Sharpe 0.693, max DD 173 R, ES5/sd 2.25;
  HO 1.601, max DD 49 R; U1-ACFR (primary) IS 0.458, max DD 186 R, resize cost 30.8 R; HO 1.297, max DD 52 R. Per year A0 / U1-ACFR:
  2023 1.40 / 1.33; 2024 0.90 / 0.63; 2025 -0.18 / -0.42; 2026 0.86 / 0.51. CV of 30-day book vol 0.44 vs 0.61 (p 0.001 IS). v1c
  IS max DD H-6 alt/base 9.3 % / 8.3 %. Futures V11 IS max DD 27.0 % (HAR) vs 25.9 %; traded notional x1.25 IS.
- **Disclosed implementation notes:** the first futures run hit the 900 MB cap; bootstrap index builder rewritten, crypto p-values
  recomputed through one code path, no verdict changed; BTC re-walk correlates only 0.81 with WS16 (data-source difference,
  disclosed); funding omission slightly favours U1.

## CARRY (CARRY-F): funding carry with a real spot hedge

- **Programme / family / ids:** CARRY; family label `CARRY`; 3 ids (H-CARRY-1..3). "Registration: the CARRY block of
  research/hypotheses.yaml, written before any book was computed" [carry_2026-12-08.md]; the block first appears in commit 885a945
  (2026-12-08, the same commit as the results; no pending yaml). Report `research/reports/carry_2026-12-08.md`. Ledger CARRY: CARRY-F
  grid k 8 + forecast grid k 3.
- **Motivation:** user decision 2026-12-08 ("funding carry with a real spot hedge"); H-CARRY-1 mechanism: "Leveraged long
  speculators pay shorts to hold perp exposure when demand is one-sided (perp trades above spot); a delta-neutral holder of spot +
  short perp is paid that premium for warehousing the imbalance and providing the leverage. It is large only in manias";
  rationale: "the always-on premium decayed to ~0 (H-C1 2025-26), so only the high-funding regime (leverage mania) can plausibly
  clear ~35-60 bp of round-trip spot + perp costs" [registry].
- **Primary:** none marked; H-CARRY-1 (prior 0.30) is the lead: grid of 8 cells (tercile gates k in {24h, 72h} x 2 exits; predicted
  gates AR1/HAR x 2 exits), tested cell = highest IS Sharpe; NW lag 5 one-sided t on the mean daily net return on capital; DSR (N 8);
  econ gate card; supports iff IS p < 0.05 and DSR >= 0.95 and HO p < 0.05 after Holm within CARRY. H-CARRY-2 (prior 0.35): HAR +
  basis + dOI forecast beats persistence (DM, NW lag 5) and its book beats the persistence book. H-CARRY-3 (prior 0.65): correlation
  with spec A < 0.2, also on BTC-stress days (stationary bootstrap, block 20, 5,000 draws).
- **Data:** universe L (23 Bybit USDT perps with Bybit spot; today's survivors); Bybit spot 1h klines from 2021-07 (BTC/ETH) to
  2025-07 (HYPE); perp/funding/OI from the lake as of 2026-12-08; IS 2021-08-12..2026-06-30 (1,784 days), HO 2026-07-01..12-07
  (160 days, read once). Costs: spot taker 10 bp + tier 1-8 bp; perp taker 5.5 bp + tier 2-16 bp; IX square-root impact; MMR 1 %;
  L = 2 isolated; 8 slots. T-bill benchmark: 3-month T-bill 3.7 % over the IS period.
- **Key numbers [report §2; L1393-L1398]:**
  - H-CARRY-1 IS (selected P_HAR_zero): +2.47 %/yr on capital, Sharpe 2.99, NW t 4.54, p 2.8e-06 (Holm 8.3e-06), max DD -1.47 %,
    DSR 0.0002 (N 8; skew -18, kurtosis 606), gate card fail (placebo shift p 0.088) [L1393]. HO: never ON (0 of 160 days), return 0,
    Sharpe undefined [L1394].
  - H-CARRY-2 IS: MSE ratio 0.84, DM t -0.83, hypothesis p 0.99; book difference -0.68 %/yr (t -2.5) [L1395]. HO: MSE ratio 0.77,
    DM t -8.6; book difference 0 (neither traded) [L1396].
  - H-CARRY-3 IS: corr -0.068 (ub95 0.033), stress days -0.27 (ub -0.13), 1,692 days [L1397]; HO undefined (flat) [L1398].
- **Verdicts:** H-CARRY-1, -2, -3 all inconclusive / inconclusive; H-CARRY-3 capped by the H-CARRY-1 card. DSR 0.0002 (N 8). No §3a.
- **Conclusion (report):** "Real hedge costs cut the carry by more than half. In the holdout they turn it negative"; "The best gate
  earns less than T-bills on capital"; recommendation "Do not ask for these limits yet".
- **Strategy backtests:** selected cell P_HAR_zero IS: +2.5 %/yr, Sharpe 2.99, max DD -1.5 %, 74 entries, median hold 23 days, time in
  market 46 %; cost decomposition (%/yr): funding +3.38, basis -0.13, entry/exit -0.64, rebalances -0.11, liquidations -0.03, net
  +2.47; by year 2021 +9.1 %, 2022 -0.1 %, 2023 +2.9 %, 2024 +6.9 %, 2025 -1.2 %, 2026H1 0. One squeeze (2025-03-02) cost 1.4 % of
  capital in a day. Grid cells IS: T24_med -17.0 %/yr (Sharpe -11.1, max DD -86 %, 2,748 entries) ... P_HAR_half +1.3 % (Sharpe 2.71).
  H-C1's own rule through the real-cost simulator: IS +2.13 %/yr, Sharpe 3.2 (perfect hedge 3.66 %, Sharpe 10.9); HO -0.66 %/yr,
  Sharpe -1.5 (perfect 1.68 %, Sharpe 19.6). Book delta: not reported here (see CARRYX §2.4: v1b carry +0.67 %/yr).
- **Disclosed mistake:** the verdict code first read an undefined HO Sharpe as "<= 0" and returned contradicts for H-CARRY-1; fixed
  before recording to treat undefined statistics as inconclusive (diary) [carry §7].

## CARRYX (rounds r0-r3/r3b): review of the carry sleeve

- **Programme / family / ids:** CARRYX; family label `CARRYX`; 27 registered ids per the report (H-CARRYX-1..20 incl. 9a/9b, 10L,
  11F; D-CARRYX-1..3; plus H-BOOKV1-Fc registered with r3); 23 H + 3 D ids carry the CARRYX label in the registry. Registrations,
  each committed alone before any statistic of its round: r1 5724cfa (2026-12-26), r2 41d773d (2026-12-26, "post hoc to the round-1
  IS results; before any round-2 statistic and before the round-1 holdout was opened"), r3 c24fa04 (2026-12-26, with BOOKV1_c),
  r3b 39c8283 (2026-12-26) [carryx_2026-12-26.md header, §9; git log]. Round 0 is a descriptive audit. Report
  `research/reports/carryx_2026-12-26.md` (+ `carryx_2026-12-26/` JSON outputs). DSR N: 60 (r1), 64 (r2), 70 (r3a), 74 (r3b).
- **Motivation:** user concern 2026-12-26 ("the carry strategy feels very volatile, has periods of large drawdown and few trades").
  H-CARRYX-1: "crowded longs on high-funding perps pay shorts, and low/negative-funding perps pay longs. This isolates the payment
  from the price leg"; H-CARRYX-13: "The term premium is paid by leveraged dated-futures buyers"; H-CARRYX-14: "Charter: a premium
  that only matches cash is not an edge" [registry].
- **Primary:** r1 registration: "PRIMARY q 0.20, W 7" (XS perp-only basket; H-CARRYX-1/-3 on universe W, -2/-4 on L) and "PRIMARY H
  30, zero" (hedge sleeve H-CARRYX-7) [CARRYX_r1.yaml]. Common rules: one-sided NW t (lag 7) on daily returns; supports = IS
  criterion and HO passes at 5 %; 3a flag = IS p < 0.15. Registered cost break-evens: XS "about 2.5 %/yr (L) and 5 %/yr (W) of
  gross"; hedge c_rt ~37 bp (BTC/ETH) to 55-80 bp (mid alts), H 30 entry hurdle ~4.5 %/yr to 10 %/yr. Priors: -1 0.3, -2 0.25, -3
  0.07, -4..-6 0.06, -7/-8 0.1, -9a 0.08, -9b 0.06, -10 0.06, -10L 0.05, -11 0.15, -12 0.1, -11F 0.25, -13 0.45, -14 0.15, -15 0.15,
  -16 0.1, -17 0.15, -18/-19 0.1, -20 0.08.
- **Data:** universe L (23 majors, 2021-01..2026-06 IS for XS; hedge 2021-08..), universe W (778 perps incl. 265 delisted, IS
  2025-01..2026-06); HO ~160-176 days (to 2026-12-07 / 12-25 / 12-17). r3a: Bybit inverse BTC/ETH quarterly futures + spot (download
  approved by the user). r3b: 276 ALTWK perps with Bybit spot (survivorship upward). T-bill mean 3.6-3.7 % IS, 3.85-3.9 % HO.
- **Key numbers [report §3-§9; L3228-L3277]:**

  | id | claim | IS | HO | key numbers |
  |---|---|---|---|---|
  | H-CARRYX-1 | W payer: funding - costs > 0 | supports | supports | +47.5 %/yr (t 10.0) / +35.1 %/yr (t 5.2) [L3228, L3243] |
  | H-CARRYX-2 | L payer | contradicts | contradicts | -2.5 %/yr / -11.1 %/yr [L3229, L3244] |
  | H-CARRYX-3 | W total net > 0 | contradicts | contradicts | -7.1 %/yr (Sharpe -0.31) / -75.3 %/yr (Sharpe -2.16) [L3230, L3245] |
  | H-CARRYX-4 | L total net > 0 | inconclusive (p 0.16, not 3a) | contradicts | +7.1 %/yr (Sharpe 0.41, t 0.98) / -23.4 %/yr (Sharpe -1.42) [L3231, L3246] |
  | H-CARRYX-5 | W price leg > 0 | contradicts (t -2.7) | contradicts (t -2.3) | [L3232, L3247] |
  | H-CARRYX-6 | L neighbourhood + WF | inconclusive | contradicts | 4 / 9 cells positive IS, 0 / 9 HO [L3233, L3248] |
  | H-CARRYX-7 | hedge H30_zero | contradicts | contradicts | -6.5 %/yr (Sharpe -10.4, 4,253 entries) / -13.1 % [L3234, L3249] |
  | H-CARRYX-8 | hedge neighbourhood | contradicts | contradicts | 0 / 4 cells positive [L3235, L3250] |
  | H-CARRYX-9a | v1b with H-CARRYX-7 sleeve | contradicts | contradicts | Sharpe 1.20 vs 1.47 (p 1.00) / 1.03 vs 1.43 [L3236, L3251] |
  | H-CARRYX-9b | v1 construction, XS-L cluster | inconclusive | contradicts | 1.38 vs 1.47 (p 0.65) / 0.83 vs 1.43 [L3237, L3252] |
  | H-CARRYX-10 / 10L | short crowded longs, BTC hedge | inconclusive (IS selected design) | contradicts | HO W -47.6 %/yr (Sharpe -1.51); L -41.2 %/yr (Sharpe -1.92) [L3239, L3240, L3254, L3255] |
  | H-CARRYX-11 | banded hedge sleeve, L 1, 23 slots | supports | inconclusive (p 0.27) | +2.29 %/yr, Sharpe 6.2 (vs zero), NW t 8.0, DSR 0.99997 (N 64) / +0.10 %/yr [L3241, L3256] |
  | H-CARRYX-12 | v1b with H-CARRYX-11 | inconclusive | inconclusive | 1.464 vs 1.467 (gain -0.003, p 0.57) / 1.430 vs 1.427 (+0.003, p 0.31) [L3242, L3257] |
  | H-CARRYX-13 | basis cash-and-carry net > 0 | supports | inconclusive | +6.4 %/yr, Sharpe 1.84 (t 5.0) / +2.8 %/yr, Sharpe 0.73 (p 0.09) [L3258, L3263] |
  | H-CARRYX-14 | basis beats T-bill | supports | contradicts | +2.8 %/yr excess (p 0.015) / -1.0 %/yr [L3259, L3264] |
  | H-CARRYX-15 | hurdle neighbourhood | inconclusive | contradicts | 3 / 3 cells beat cash IS, 0 / 3 HO [L3260, L3265] |
  | H-CARRYX-16 | v1c + basis sleeve (1/3 notional) | supports | supports | 1.58 vs 1.40 (+0.18, p 0.000) / 1.52 vs 1.43 (+0.09, p 0.045); vs v1c with T-bills on the same third +0.08 (p 0.03) / -0.035 [L3261, L3266] |
  | H-CARRYX-17 | wide hedged alt carry net > 0 | inconclusive | inconclusive | +0.76 %/yr, Sharpe 1.03 (p 0.051) / +1.40 %/yr, Sharpe 6.6 [L3268, L3273] |
  | H-CARRYX-18 / 19 | wide alt sleeve beats cash / neighbourhood | contradicts | contradicts | excess -3.2 %/yr / -2.4 %/yr [L3269, L3270, L3274, L3275] |
  | H-CARRYX-20 | v1c + wide alt sleeve | supports | supports (as registered) | vs v1c with T-bills on the same third -0.106 IS, -0.081 HO [L3271, L3276] |

  D-CARRYX-1 (payer, descriptive): cross-sectional funding spread top minus bottom quintile 23 %/yr (L IS), 11 (L HO), 191 (W IS),
  175 (W HO); weekly rank persistence 0.53 / 0.43 / 0.65 / 0.61 [L3238, L3253]. D-CARRYX-2: ~90-day annualised basis mean BTC 6.6 %
  IS, 4.0 % HO; ETH 5.8 % / 2.7 % [L3262, L3267].
- **Verdicts / §3a / DSR:** XS family contradicted in HO in every cell and in the walk-forward selection; H-CARRYX-4 IS p 0.16 "not
  3a". Book "supports" for H-CARRYX-16/-20 carry the report's cash-rate caveat ("The registered base holds that third at zero yield,
  so the 'support' is mostly the cash rate"). DSR: XS L 0.40, XS W 0.007, H-CARRYX-11 0.99997 (N 64), frozen cell 0.0002, basis
  0.9998 (N 70), wide alts 0.30 (N 74).
- **Conclusion (report):** "No carry design beats cash out of sample. The program is closed"; holdout per year: majors hedged +0.1 %,
  majors XS -23 %, wide XS -75 %, BTC/ETH basis +2.8 % vs a 3.85 % T-bill, wide alts hedged +1.4 %. The funding payment in the wide
  universe "is fair pay for the price drift".
- **Strategy backtests:**
  - Frozen CARRY-F cell (round 0, IS): +2.47 %/yr, vol 0.83 %, Sharpe 3.0, skew -17.9, excess kurtosis 603, max DD -1.47 %, CVaR 1 %
    -0.16 %, CVaR 5 % -0.05 %; worst episode open 718 days (from 2024-12-20); without 2025-03-02 Sharpe 5.2. In Book v1 the vol-scaled
    stream (~37x the cell) carried 84 % of book variance; one squeeze cost the book -51 % in a day (2025-03-02 book -52.5 % / carry
    -51.3 %); in v1b (notional, 1/3 of capital) carry = 0.13 % of variance, +0.67 %/yr, correlation 0.03 with the rest.
  - XS perp-only primary (q 0.20, W 7, beta-neutral, banded): U-L IS +7.1 %/yr per unit gross, vol 17.3 %, Sharpe 0.41, max DD -37 %
    (1,128 days under water), turnover 74x/yr, 12.8 bp per unit traded; HO -23.4 %, max DD -17 %. U-W IS -7.1 %, vol 22.5 %, max DD
    -40 %; HO -75.3 %, max DD -43 %. Funding/price/costs U-W IS +59.9 / -54.6 / -12.3 %.
  - H-CARRYX-11 banded sleeve: IS +2.29 %/yr, vol 0.37 %, max DD -0.42 %, worst day -0.42 %, 98 entries (~20/yr), median hold 110
    days, 0 liquidations; HO +0.10 %/yr, max DD -0.08 %; by year 2021 +1.1, 2022 +0.6, 2023 +2.6, 2024 +5.7, 2025 +1.1, 2026 +0.1 %;
    excess over cash ~+1 %/yr IS, ~-3.5 %/yr HO.
  - Basis cash-and-carry (r3a, h 0): IS +6.4 %/yr, vol 3.5 %, Sharpe 1.84, max DD -2.6 %, 22 episodes all positive (+2.9 % per ~6
    months); HO +2.8 %/yr, vol 3.9 %, Sharpe 0.73, max DD -0.8 %.
  - Wide alt sleeve (r3b): IS +0.76 %/yr, vol 0.74 %; HO +1.40 %/yr, vol 0.21 %; 2 liquidations at L 1 IS; capacity median 1.8M USD.
  - Book v1c (v1b without carry; H-BOOKV1-Fc forward read 2026-12-27..2027-06-26): IS Sharpe 1.40 (t 3.39), CAGR 14.5 %, vol 10.0 %,
    max DD -9.0 %; HO Sharpe 1.43, CAGR 15.0 %, max DD -5.5 %; v1b IS 1.47 / HO 1.43.
- **Disclosed issues:** round-1 hedge design mistake (HAR forecast puts 59 % weight on the last print; low hurdle with f <= 0 exit
  causes churn; diary); round-1 block appended with CRLF line endings (parses identically); commit mistake 787de0c stored a file twice,
  fixed in ed0e15d; r3b dropped 41 never-tradable names before the run to fit memory ("changes no result").

## FUNDR: the funding regime as a persistent target, monetised as entry filters and size cuts on the crypto trend book

- **Programme / family / ids:** FUNDR; family label `FUNDR`; 15 ids (H-FUNDR-1..11, -F1, -F2; D-FUNDR-P1, D-FUNDR-N). Registered in
  0caa404 (2026-12-27) "before any FUNDR return statistic"; only data coverage and flag counts (no returns) seen beforehand,
  disclosed [fundr_2026-12-27.md Provenance]. Report `research/reports/fundr_2026-12-27.md`. Ledger TREND_OVERLAY k = 26.
- **Motivation:** H-FUNDR-1 rationale: "The crowd paying an extreme funding is a persistent, measured positioning state (payer: the
  crowded side pays the funding; the squeeze risk sits with whoever joins it). H-TR-20 and SAX G06 had the right sign without
  significance; the desk guard H-DESK-FG1 is the live short-only analogue" [registry]. Report correction: FUNDX "studied US-stock
  filings, not perp funding"; counted only in the conservative DSR N = 76.
- **Primary:** H-FUNDR-1 (prior 0.1): G1 delay filter (delay a trend entry while that side pays a top/bottom-decile 24h funding;
  90d window, f24, q 0.10) beats A0 on the L20 spec A book. §3a rule: supports iff IS p < 0.15 and HO diff > 0 (+ placebo gate).
  Paired stationary bootstrap (block 20 days, 4,000 reps, seed 20261227), NW lag 10; DSR over the 26 FUNDR variants with N = 45
  (funding/crowding gates on trend) and N = 76 (adding FUNDX). Report bolds H-FUNDR-4, -7, -9, -10, -F1, -F2 as well. Priors: -2
  0.1, -3 0.08, -4 0.1, -5 0.05, -6 0.05, -7 0.06, -8 0.3, -9 0.08, -10 0.08, -11 0.06, -F1/-F2 0.15.
- **Data:** L20 spec A daily R book including funding; IS 2022-01-01..2026-06-30 (1,588 A0 entries), HO 2026-07-01..2026-12-20
  (124 entries, 173 days); PIT features (known_ts <= close); Book v1c re-walks.
- **Key numbers [report §1; L3324-L3353]:**

  | id | IS | HO | verdict | key numbers (IS / HO) |
  |---|---|---|---|---|
  | H-FUNDR-1 (primary) | inconclusive | supports | inconclusive | dSharpe +0.026 (p 0.197, NW t 0.73) / +0.242 (p 0.107); placebo shuffle p 0.045, shift90 -0.013; DSR 0.912 (N 45), 0.909 (N 76) |
  | H-FUNDR-2 | supports | inconclusive | inconclusive | drop +0.124 (p 0.006, t 2.17) / -0.031 |
  | H-FUNDR-3 | supports | inconclusive | inconclusive | half size +0.061 (p 0.005, t 2.22) / -0.0001 |
  | H-FUNDR-4 | supports | inconclusive | supports (3a) | desk sign guard on shorts, delay +0.057 (p 0.014, t 2.02) / +0.044 (p 0.26); drop form +0.083 / -0.215 |
  | H-FUNDR-5 | supports | inconclusive | supports (3a, nominal) | +0.020 (p 0.077) / +0.00002; binds on 3 % of entries |
  | H-FUNDR-6 | inconclusive | inconclusive | inconclusive | +0.100 (p 0.174) / -0.026; cuts 54 % of trades carrying 90 % of top-quintile R |
  | H-FUNDR-7 | contradicts | inconclusive | contradicts | v1c 1.316 vs 1.411 (-0.094) / 1.223 vs 1.420 (-0.197) |
  | H-FUNDR-8 | inconclusive | inconclusive | inconclusive | top-quintile share among flagged 0.17 (p_depl 0.17) / 0.19 |
  | H-FUNDR-9 (§3a) | supports | inconclusive | supports (3a) | v1c 1.462 vs 1.423 (+0.039, p 0.097) / 1.456 vs 1.390 (+0.066, p 0.33) |
  | H-FUNDR-10 | supports | inconclusive | supports (3a) | tsmom_30d 0.801 vs 0.770 (+0.032, p 0.112) / 1.092 vs 1.030 (+0.062) |
  | H-FUNDR-11 | inconclusive | inconclusive | inconclusive | WF +0.027 (p 0.43) / +0.214 (p 0.16) |
  | H-FUNDR-F1 | supports | supports | supports | Brier 0.0965 vs 0.1024 (t 9.1) / 0.1009 vs 0.1036 (t 3.06, p 0.001) |
  | H-FUNDR-F2 | supports | supports | supports | 0.0684 vs 0.0755 (t 9.2) / 0.1038 vs 0.1092 (t 3.07, p 0.001) |

  Persistence (D-FUNDR-P1): f24 AR(1) 0.848 at 8h steps (half-life ~34 h); half-life 85 h in low-vol up-trends vs 22-32 h in
  down-trends; top decile stays 56 % at 24 h (base 8.9 %) IS, 39 % HO [L3350, L3352].
- **Data note:** per-segment row verdicts differ from the hypothesis-level verdict (e.g. H-FUNDR-1 HO row "supports",
  hypothesis "inconclusive"; H-FUNDR-2/-3 IS rows "supports", hypothesis "inconclusive"); `metrics.hypothesis_verdict` holds the
  latter [L3324-L3329].
- **Verdicts / §3a:** primary inconclusive; §3a tier: H-FUNDR-4, -5 (nominal), -9, -10. DSR primary 0.912 (N 45) / 0.909 (N 76).
- **Conclusion (report):** "Funding extremes carry information about the episode, not the entry moment. A gate that only delays
  inherits the episode's loss. A gate that drops the episode looked good in-sample and failed in a holdout where crowded trends kept
  running." Keep the live guard H-DESK-FG1 as a delay-type guard; do not adopt the de-risk overlay or crowded-regime v1c scaling.
- **Strategy backtests (L20 spec A, Sharpe daily x sqrt(365), R units):** A0 IS Sharpe 0.703, total 494 R, max DD 176 R, ES5 18.3,
  CVaR1 33.9, worst week -73.4; HO 1.551, max DD 48.9. G1 delay IS 0.729, 502 R, max DD 166, ES5 17.9; HO 1.793, max DD 51.1. G1 drop
  IS 0.827 / HO 1.520. GUARD delay IS 0.760 / HO 1.595. O5 overlay IS 0.803, max DD 108, ES5 11.3; HO 1.525. tsmom_30d A0/G1 IS
  0.770/0.801, HO 1.030/1.092. Mean net R per A0 entry +0.289 IS, +0.638 HO; flagged entries IS -0.19 R vs +0.36 unflagged; HO +0.98
  vs +0.52. Book §3a contribution: H-FUNDR-9 v1c +0.039 IS / +0.066 HO (daily corr 0.997); H-FUNDR-7 -0.094 / -0.197. Funding paid
  by the whole book: 39 R over 4.5 IS years (~8 % of 494 R).
- **Implementation notes:** persist run hit a 350 MB governor cap while importing scipy/sklearn, re-run at 550 MB with no partial
  output used; BTC re-walk correlation 0.81 with WS16 (data-source difference, disclosed).

## FUNDX (+ FUNDX correction): filings, DCF/moat, events, news and macro scenarios vs abnormal returns of US stocks

- **Note on scope:** despite the name, FUNDX is a US-stock fundamentals programme (STOCK SCANNER data, read-only), not perp funding
  ("FUNDX ... studied US-stock filings, not perp funding" [fundr_2026-12-27.md]).
- **Programme / family / ids:** FUNDX; family labels `FUNDX_SIG` (H-FUNDX-1..16, 20), `FUNDX_SIG2` (e.g. H-FUNDX-17),
  `FUNDX_MACRO_D` (e.g. M8), `FUNDX_PORT` (P1, P2), plus macro and forward labels; 36 ids (H-FUNDX-1..20, M1..M9, P1..P2, F1..F5).
  Registered in `research/hypotheses_pending/FUNDX.yaml` (H-FUNDX-1..20, M1..M9, P1..P2 "before any return was computed";
  amendment FUNDX-A1 "before any scenario outcome was viewed"; forward tests F1..F5 "after all results"); first commit d40914e
  (2026-12-19). Correction commit 6c46c42 (2026-12-21). Reports `research/reports/fundx_2026-12-19.md`,
  `research/reports/fundx_correction_2026-12-21.md`. Ledger EXTERNAL regex covers `FUNDX_.+`.
- **Motivation:** user request to use the company filings (DCFs, moat) to find models that predict abnormal returns, plus news and
  macro scenarios with a best portfolio per scenario. Example rationales: H-FUNDX-13 "Bernard-Thomas 1989; dating at the filing (not
  the press release) is conservative"; H-FUNDX-17 "Brav-Jiang-Partnoy-Thomas 2008 (+7 % announcement, no reversal)" [registry].
- **Primary:** the registration names a primary family: "Holm across the primary family F1 (S1-S9, S12-S16) at 5 %; BH reported
  too"; primary outcome AR_sec (sector-adjusted log return, h21, one-day skip); monthly Spearman IC, NW(3) t. No single primary id
  marked. Priors 0.08-0.30 from the PAPERX checklist (e.g. S6 GM stability 0.15, S13 SUE 0.18, S17 13D 0.20, H-FUNDX-20 0.15, M8
  0.65, P1/P2 0.15).
- **Data:** U_US ~1,000-2,600 liquid US stocks per month, IS 186 months (2011-01..2026-05), HO 5 months (2026-07..11); scanner
  fundamentals (SEC XBRL, PIT by filed date + 2 days), prices 2009-2026; DCF only from 2026-10-09; moat back-filled 2026-10-11;
  macro: 17 US variables with ALFRED vintages 1971-2026. Survivorship: delisted names only from 2024-11. Portfolio costs: 2.75 bp
  taker + modelled half-spread (0.6-5.6 bp) per side; funding = realised Bybit mean.
- **Key numbers (IS / HO) [fundx §2-§4; L2131-L2235; corrected rows L2395-L2436]:** best IS ICs: S6 GM stability +0.014 (t 2.60,
  Holm p 0.07), S5 ROIC +0.015 (t 2.04, Holm 0.26), S13 SUE +0.010 (t 2.23, Holm 0.17), S3 FCF yield +0.010 (t 1.56); S14 insider net
  buying -0.020 (t -3.25, wrong sign); S10 scanner moat -0.013 (t -0.70; AR_ff IC -0.041, t -3.0). HO ICs (5 months): FCF yield
  +0.125, gross profitability +0.098, GM stability +0.088 ("one common 'anti-junk' episode"). Events: initial 13D CAR(+2,+63) -5.96 %
  (t -4.72; HO -9.3 %, 31 events); EAR tercile spread CAR(+2,+63) +1.36 % (t 2.61). H-FUNDX-20 GBR(d3) IC +0.016 (t 3.1) but adoption
  rule fails (15 of 28 splits), PBO 0.37, DSR 0.71 (120 trials) -> contradicts. Macro M1..M7 all fail (largest |t| 0.85). Portfolios
  (walk-forward 2001-01..2026-05, 305 months): L/S scenario MV +0.19 %/m (t 1.21), Sharpe 0.22, vol 10.1 %, max DD 37 %, HO -1.03 %/m
  (H-FUNDX-P1 inconclusive / contradicts [L2188, L2189]); scenario LO minus EW -0.38 %/m (t -2.96) (H-FUNDX-P2 contradicts / inconclusive
  [L2190, L2191]).
- **Verdicts:** 0 of 14 F1 signals pass Holm IS; all HO verdicts inconclusive except S12 (contradicts), S14 and S17 (contradicts);
  H-FUNDX-M8 recorded contradicts IS "only because energy shocks are short-lived" (quadrant stay probabilities 0.86-0.93) [L2185].
  F1..F5 forward (first month-end 2026-12-31), no rows. No §3a flag found.
- **Conclusion (report):** "No filing-based signal predicts sector-adjusted returns after multiple-testing control"; "Macro scenarios
  are persistent but carry no tradable conditional premia"; "The 'best portfolio per scenario' does not beat equal weight after
  costs in walk-forward."
- **Strategy backtests:** scenario L/S MV (|w| <= 5 %, gross <= 2, |net| <= 10 %, 10 % ex-ante vol): net +0.19 %/m, t 1.21, Sharpe 0.22,
  vol 10.1 %, max DD 37 %, turnover 0.61/m; long-only scenario MV (minus rf) +0.97 %/m, Sharpe 0.65, max DD 61 %; equal weight (minus rf)
  +1.35 %/m, Sharpe 0.78, max DD 71 %. Book delta: not reported.
- **Disclosed bugs/corrections:** three data-plumbing bugs fixed before outcomes were viewed and one after (16 duplicated securities,
  0.7 % of rows): all statistics recomputed and re-recorded on 2026-12-19 (diary 20:27, 20:35, 20:43 UTC), hence two sets of
  2026-12-19 rows (20:29-20:33 and 20:42). Correction 2026-12-21 (commit 6c46c42): market-cap unit errors (e.g. share counts in the
  wrong unit giving caps of 3.6e15 USD) fixed with the XSEQ filter (mcap/dv21 > 2e4 or mcap > 6e12; drops 505 of 336,236 rows, 81
  securities); 42 rows re-recorded (H-FUNDX-1..20 and M9, both segments) as L2395-L2436 with the note "supersedes the 2026-12-19 row";
  "no verdict changes"; primary IC moved by at most 0.0009; in-house factors corrected (MKT +0.92 -> +1.07 %/m, UMD +0.16 -> +0.34 %/m,
  t 1.53). Frozen H-FUNDX-F3 model not refit (sha256 pinned).

## XFUND: the cross-venue funding spread and the CME basis, against what they cost to collect

- **Programme / family / ids:** XFUND; registry family label `carry`; 6 ids (D-XFUND-1..5 descriptive, D-XFUND-R screen = D-PAY-R
  verbatim with its row list replaced). Registered in 8ff8a56 (2026-12-27), committed alone before any XFUND statistic; seen
  beforehand: PAYSCAN, CARRYX, FUNDR, STRANGE1 reports and data coverage "and four individual price rows printed while listing file
  heads" [xfund_2026-12-27.md Provenance]. Report `research/reports/xfund_2026-12-27.md`.
- **Motivation:** "PAYSCAN left two payments measurable but unmeasured": the Binance-vs-Bybit perp funding gap (delta-neutral pair)
  and the CME futures basis (spot vs short CME future). Payers: the venue's crowded perp longs (funding gap); leveraged dated-futures
  buyers (basis).
- **Primary / rule:** no primary (all descriptive, prior 0.5 each); screen D-XFUND-R: a payment passes iff its after-cash margin's
  lower 80 % NW bound > 0 IS (S1), HO margin > 0 (S2) and persistence/year-stability (S3). Deflated Sharpe for information with
  N = ledger n_trials('CARRY') 76 + 21 XFUND cells = 97.
- **Data:** Bybit and Binance USDM perps, L40 (2021-01-06..2026-11-29; IS 2,002 days, HO 152) and W180 (2024-12-06..); CME BTC/ETH
  front-month futures vs Bybit spot (2021-07-06..2026-12-16 / 12-26); TB3MS cash.
- **Key numbers [report §1; L3726-L3736]:**
  - XF-DN (trailing 7-day sign, L40): IS gross 6.58 %/yr, cost 14.02 %/yr, margin -7.44 [-8.79, -6.09], after cash -10.67 [lower
    -12.09]; HO gross 1.78, after cash -20.00; spread half-life 0.8 days (AR(1) 0.41/day); round trip ~48 bp; 20 of 20 coins
    negative in both segments [L3726, L3727].
  - CME-BASIS-BTC: IS gross 5.88 %/yr, cost 1.41, margin +4.47 [+3.52, +5.43], after cash +0.94 [lower +0.04] (passes S1 by 4 bp);
    HO gross 2.85, after cash -2.38 (fails S2). CME-BASIS-ETH: IS after cash +0.40 [-0.74]; HO -3.25 [L3730, L3731].
  - CME->funding lead (D-XFUND-5): standardised loading 0.22, HAC t 4.0 IS; t 0.2 HO [L3734, L3735].
  - Screen: 0 of 3 rows and 0 of 18 regime sub-rows clear; expected false clears 1.05 (registered count), 0.17 (refined) [L3736].
  - DSR (information, N 97): XF-DN 0.00, CME-BASIS-BTC 0.025, CME-BASIS-ETH 0.013.
- **Verdicts:** all rows descriptive (verdict field "inconclusive"); screen: nothing clears. No §3a.
- **Conclusion (report):** "neither clears its cost and cash by a margin"; "Register no strategy from XFUND"; "Carry beats T-bills
  only in mania regimes ... It is not a standing payment."
- **Strategy backtests (descriptive rows):** XF-DN as above; sensitivities after cash IS/HO: amortised H 90 +1.37 / -4.11, maker legs
  -0.66 / -6.68 %/yr. CME-BASIS-BTC by year after cash: 2021 +4.4, 2022 -7.4, 2023 +3.4, 2024 +5.0, 2025 +1.8, 2026 -1.5 %/yr;
  after-cash margin per unit of mtm vol 0.25 (BTC, mtm vol 3.8 %/yr). Sharpe/max DD/trades: not reported as such.

## PAYSCAN: every payment we can measure, against what it costs us to collect

- **Programme / family / ids:** PAYSCAN; registry family label `PAYSCAN`; 10 ids (D-PAY-1..9 descriptive, D-PAY-R screen rule).
  Registered in d4483d2 (2026-12-27), committed alone before any PAYSCAN statistic; seen beforehand: earlier reports and data
  coverage only [payscan_2026-12-27.md Provenance]. Report `research/reports/payscan_2026-12-27.md`.
- **Motivation:** "INTAKE3 taught us that naming a payer is not enough: we have to measure the payment first. So, before writing any
  more strategies: who pays us, how much, for how long, and what does it cost us to collect?"
- **Primary / rule:** none (all descriptive, prior 0.5); screen D-PAY-R: S1 margin's lower 80 % NW bound > 0 IS (after cash for
  capital-heavy carry), S2 HO margin > 0, S3 persistence/year stability; regime sub-rows at a Bonferroni bound (1.67 % point).
- **Data:** FUND rows 2021-07-21..2026-12-23; BASIS 2021-08-05..2026-12-25; VRP 1-day/7-day 2021-01..2026-12-11, 28-day 2020-01..
  2026-10-01 (Tardis first-of-month quotes, via TCAL outputs); CBP 2018-10..2026-12-04; CASC 2020-11..2026-12-19; TREND 2021-01..
  2026-12-03; MAKER 2026-11-07..12-26 (flow_3s, HO only). T-bill 3.57 % IS, 3.85 % HO.
- **Key numbers [report §1; L3708-L3725]:**

  | row | IS gross | IS cost | IS margin [80 %] | after cash IS [lo] | HO margin (after cash) | screen |
  |---|---|---|---|---|---|---|
  | TREND-L20 (spec A trades) | 0.315 R | 0.052 R | +0.262 R [+0.015, +0.509] | n/a | +0.651 R | FAILS (S3: 3/6 IS years) |
  | TREND-V1C book (info) | 14.0 %/yr | inside | 14.0 %/yr [8.6, 19.5] | n/a | 14.4 %/yr, Sharpe 1.43 | info |
  | FUND-DN (long spot / short perp, L23) | 6.47 %/yr notional | 1.84 %/yr | +3.09 %/yr capital [+2.1, +4.0] | -0.48 [-1.48] | +0.02 (-3.83) %/yr | FAILS (S1, S2, S3) |
  | FUND-N (naked short perp) | 6.83 %/yr | 0.61 %/yr | -13.4 %/yr [-52, +25] | n/a | -5.0 %/yr | FAILS |
  | BASIS-Q-BTC (~90 d) | 6.59 %/yr | 2.06 %/yr | +4.53 [+3.17, +5.89] | +0.93 [-0.43] | +1.72 (-2.13) | FAILS (S1, S2) |
  | BASIS-Q-ETH | 5.80 | 2.10 | +3.70 [+2.25, +5.15] | +0.10 [-1.38] | +0.48 (-3.37) | FAILS (S1, S2) |
  | VRP-1D-ATM-BTC | +0.007 %/trade | 0.292 % | -0.285 % [-0.343, -0.228] | n/a | -0.521 % | FAILS |
  | VRP-7D-ATM-BTC | +0.397 %/wk | 0.464 % | -0.067 % [-0.250, +0.116] | n/a | -0.088 % | FAILS |
  | VRP-7D-ATM-ETH (SVI) | +0.457 % | 0.464 % | -0.007 % [-0.280, +0.265] | n/a | +0.153 % | FAILS (S1, S3) |
  | VRP-28D-25D-BTC | +0.327 % (lower bound) | 0.138 % | +0.189 % [-0.408, +0.786] | n/a | +1.62 % (1 trade) | FAILS (S1, HO-thin) |
  | CBP-Z2-7D (Coinbase premium) | +0.266 %/event | 1.000 % | -0.734 % [-0.856, -0.612] | n/a | -0.916 % | FAILS |
  | CASC-FADE-24H | +24.4 bp/event-day | 15.0 bp + funding | +9.4 bp [-18.2, +36.9] | n/a | +13.9 bp | FAILS (S1) |
  | MAKER-PERP-1M (HO only) | -3.07 bp/unit volume | 2.0 bp | n/a | n/a | -5.07 bp [-5.21, -4.94] | UNSCREENABLE |
  | ETFP (US spot-BTC ETF premium) | data-blocked (no NAV history) | | | | | D-PAY-6 |

  Screen: 17 screenable rows, 0 CLEAR, 0 WATCH; regime sub-rows 102 screened, 2 CLEAR (TREND-L20 | vol_low: IS +0.68 R, HO +0.79 R;
  CASC-FADE-24H | vol_mid: IS +86 bp, HO +44 bp); expected false clears ~6.0 (registered crude count) / ~1.0 (refined); Poisson
  P(>= 2) ~0.25 [L3725]. Weekly VRP break-even cost 0.40 % per week (proxy cost 0.37 %, Tardis-quoted 0.56 %).
- **Verdicts:** descriptive (verdict field "inconclusive"); "no payment clears its cost by a margin". No §3a.
- **Conclusion (report):** "The trend premium is the only payment whose margin survives its cost"; "Funding is a real, persistent
  payment that is about what cash pays"; "The option variance premium is real at 7 days, and our cost to collect it is just larger.
  ... Execution cost, not the premium, decides this trade"; "Making markets on Bybit perps loses before fees."
- **Strategy backtests:** descriptive payment rows only (above); TREND-L20 win rate 25 % IS, 33 % HO; fees 0.019 R and funding
  0.034 R per trade IS. Post-hoc lead CASC-LONG (+0.14 sigma per event IS, ~+0.28 sigma HO) not registered; candidate VGATE (prior
  0.05) not run.

## XBWB: an external practitioner's SPX put broken-wing butterfly (external strategy X2)

- **Programme / family / ids:** XBWB; family labels `XBWB-1`..`XBWB-10`; 10 ids. Registered before any statistic, block XBWB, commit
  1124aba (2026-12-22; registered together with XVB) [xbwb_2026-12-22.md]. Report `research/reports/xbwb_2026-12-22.md`. Spec:
  `research/programs/external_strategies.md` entry X2. N_XBWB = 70.
- **Motivation:** external practitioner claim (SPX put BWB, ~20 %/yr, Sharpe 1.32, 17 % max DD); H-XBWB-1 rationale "Best data.
  Crypto put skew is milder than SPX and short-vol books lost 2020-23 (OPTX), so the structure's premium is uncertain"; H-XBWB-4
  "Separates 'the structure works' from 'the claimed numbers replicate'" [registry]. Payer: put-skew buyers (short 20-delta puts).
- **Primary:** registration names arm (a) "Deribit BTC on prints (primary, best data)" [XBWB.yaml line 60] -> H-XBWB-1 (prior 0.25).
  Daily P&L in bp of equity, NW t; Holm per arm for comparisons; DSR / PBO over N = 70 variants (H-XBWB-10).
- **Data:** Deribit BTC real prints, 4,717 daily SVI smiles (85-240 DTE) 2020-01..2026-12-04 (IS 2,372 days); ETH from OPTX 3-point
  SVI fits (model); SPX modelled from VIX/VIX3M/VIX6M + SKEW (4,761 of 4,773 days, IS 2008-2026H1, 4,640 days). Structure -2 x P20,
  +1 x P30, +1 x P5 at the smallest DTE >= 100; TP 30 % of credit, stop = credit, max hold 10 days; E1 one at a time, max-loss
  budget 10 % of equity. Costs: Deribit half-spread by |delta| bucket (3.3 % to 0.41 % of mid) + fee min(0.03 % S, 12.5 % price)
  per leg per side; SPX USD 0.10 + 0.5 % of mid, USD 1.30 per contract per side.
- **Key numbers [report Verdicts; L2775-L2794]:** H-XBWB-1 BTC IS -6.35 bp/day (t -16.97), CAGR -20.7 %, max DD -78 %; HO -4.13
  (t -3.91); H-XBWB-2 ETH IS +0.61 (t 0.08; driven by one bad SVI fit, excluding it -7.3 bp, Sharpe -7.9), HO -4.38 (t -3.89);
  H-XBWB-3 SPX model IS -1.55 (t -6.49), Sharpe -1.82, max DD -58 %; HO +1.33 (t 1.26); H-XBWB-4 IS Sharpe -1.82, 90 % CI [-2.31,
  -1.32]; H-XBWB-7 backspread Sharpe - BWB BTC +7.75 IS / +3.93 HO; H-XBWB-9 model-trust corr 0.09 IS / -0.08 HO; H-XBWB-10 DSR 0.00 in
  all arms. BTC no-fee mid-fill diagnostic +0.80 bp/day (t 3.26, Sharpe 1.27).
- **Verdicts (IS / HO):** 1 contradicts / contradicts; 2 inconclusive / contradicts; 3 contradicts / inconclusive (model failed trust
  checks: "not evidence against the strategy"); 4 contradicts / inconclusive; 5 contradicts / inconclusive; 6 inconclusive /
  inconclusive; 7 supports / supports ("a negative BWB, not a positive backspread"); 8 contradicts / inconclusive; 9 contradicts /
  contradicts; 10 contradicts / supports ("a mid-fill cell on the failed SPX model"). DSR 0.00 (N 70). No §3a.
- **Conclusion (report):** "On the one market with real prints (BTC), the posted SPX broken-wing butterfly is a small gross edge
  (Sharpe about 1.2 before fees at mid) that is wiped out by Deribit fees and spreads. The SPX claim cannot be tested with a model
  surface: ours prices the structure's credit at a third of the real chain's."
- **Strategy backtests:** BTC default IS -6.35 bp/day (Sharpe -8.1), CAGR -20.7 %, max DD -78 %, worst week -2.5 %; 47 % of trades
  stopped; take-profit exits mean -470 USD after exit costs; every year 2020-2026 negative. BTC mid fills -2.36 (t -9.18), max DD -43 %.
  BTC backspread -0.45 (t -0.99), max DD -25 %. SPX default Sharpe -1.82, max DD -58 %. Gap stress at the 10 % budget (BTC): -10 %
  move -2.8 %, -20 % -4.8 %, -30 % -6.2 % of equity. Book delta: not reported.
- **Disclosed deviations:** skip when the executed credit <= 0 ("not written into the registration; it is disclosed here"); SPX run on
  USD 10M instead of 1M (E2 budgets could not buy one contract); one bad ETH SVI fit on 2023-10-21 drives the ETH IS result.

## GEOM (incl. H-GEOM-7 max pain): market geometry against its proper nulls

- **Programme / family / ids:** GEOM; family labels `GEOM-C1`, `GEOM-D1`, `GEOM-D3`, `GEOM-A4`, `GEOM-A5`, `GEOM-A2`, `GEOM-A2F`,
  `GEOM-CE7`; 8 ids (H-GEOM-1..7, H-GEOM-6F). Registered in f5efb05 (2026-12-24) before any GEOM statistic (block header time
  "~21:30 UTC" should read ~20:30; diary and commit authoritative) [geom_2026-12-24.md]. Report `research/reports/geom_2026-12-24.md`.
  Ledger: GEOM-CE7 in OPTIONS; A2/A2F/A4/A5/C1/D1/D3 in GEOMETRY.
- **Motivation:** the user's "Geometria de mercado" document: structure continues, price contracts before it moves, asymmetric
  triangles break their way, leg-origin levels hold, trend makes levels less likely to be reached, options expiries pin price to max
  pain; "Each of these has to beat a null that already contains what a random walk with volatility clustering does by itself."
  H-GEOM-7 rationale: "Spec CE7 / ME6 (pinning). H-NS2 refuted the vol side; the price side needs OI by strike, which has no history
  in the lake" [registry].
- **Primary:** none marked. Rule "rel": IS Holm p < 0.05 and HO one-sided p < 0.05; exact combinatorial null N0 plus vol-path-
  preserving surrogates N2a / day-sign-flip N2b (200 draws each). Priors: -1 0.2, -2 0.2, -3 0.15, -4 0.15, -5 0.25, -6 0.15, -6F
  0.15, -7 0.1. DSR "does not apply: none of these is a strategy".
- **Data:** Bybit 4h closes, 23 perps of universe L (as of 2026-12-24; HO 2026-07-01..12-24); FPT label rows for H-GEOM-5 (1.2 M IS
  barrier-rows); MODX leg-origin zones (8 majors) and 23-perp SRZ for H-GEOM-6; H-GEOM-7: desk max-pain archive (30-minute snapshots
  since 2026-12-06, top 3 strikes only) + Bybit 1m TWAP as delivery proxy.
- **Key numbers [report §1; L3075-L3084]:** H-GEOM-1 rate 0.620 vs N0 0.625 (T -0.0047, z -0.51, N2a p 0.70) IS; 0.643 vs 0.625
  (T +0.017, z 0.63, N2a p 0.16) HO. H-GEOM-2 f 4.60 % vs 1/24 = 4.17 % (z 2.96; N2a p 0.065, N2b p 0.57) IS; 5.21 % (z 2.58; N2a p
  0.025, N2b p 0.015) HO. H-GEOM-3 beta_asym -0.47 (z -4.2, n 387 breaks; N2a mean -0.36, p 0.18) IS; -1.04 (z -2.8, n 44; N2a p 0.07)
  HO. H-GEOM-5 beta_away +0.025 (z 0.95; 1.20 M rows) IS; -0.060 (z -0.68) HO. H-GEOM-6 +1.37 pp (z 1.66, n 5,007) IS; -2.14 pp
  (z -0.76, n 533; MDE 7.0 pp) HO.
- **Verdicts (IS / HO):** H-GEOM-1 inconclusive / inconclusive; H-GEOM-2 inconclusive / supports (HO row only; id not supported);
  H-GEOM-3 contradicts / contradicts (sign matched by surrogates: "geometry of the drawing, not of the market"); H-GEOM-5
  inconclusive / inconclusive; H-GEOM-6 inconclusive / inconclusive (post-hoc, leaning against). H-GEOM-4 not run (waits for vecopen
  G2, blocked by a user decision); H-GEOM-6F forward (read 2027-05-29); H-GEOM-7 forward only.
- **H-GEOM-7 (max pain, forward only, prior 0.1):** statistic D = mean(d_MP - d_placebo) < 0, d = normalised change in distance to max
  pain from the snapshot in [E-25h, E-23h] to the [E-30min, E) TWAP; placebos P1 (strikes two listed strikes above/below MP) and P2
  (time-shifted window); per-expiry paired differences, NW lag 1, Holm over 2; read once at 26 weeks (2027-06-24) if >= 60 valid BTC
  expiries (latest 2027-12-31). Logger first run: 24 rows, 22 pre-registration (never counted), 0 forward rows. No result rows yet.
- **Conclusion (report):** "Structure does not persist beyond chance"; "'Ascending triangles break up' is backwards here, and mostly an
  artefact"; "The leg-origin lead did not survive its one clean read"; "Stop: reading 'intact structure', 'ascending triangle' or
  'trend away' as direction or touch information."
- **Strategy backtests:** none (not strategies). OPTW3's O7 later found no pin to the volume-heaviest strike in a post-hoc check and
  defers to H-GEOM-7 for the clean pin test [optw3_2026-12-27.md §O7].

## Cross-programme data issues and inconsistencies noticed while compiling

1. **Registration and results in one commit.** VOLS (ea87820) and CARRY (885a945) add their registry blocks in the same commit as
   their results; the reports assert registration came first (diary), but git alone cannot order them. OPTW1's registry block landed
   in 421053d "by a concurrent-commit race" (draft 3abdcbc earlier).
2. **Row verdict vs hypothesis verdict.** Several blocks record per-segment verdicts that differ from the hypothesis-level verdict
   stored in metrics: RVX L2530/L2532 (row "inconclusive", `overall` "supports"); FUNDR L3324-L3329 (e.g. H-FUNDR-1 HO row
   "supports", hypothesis "inconclusive"); VOLMON L3289 (H-VOLMON-5 HO row "contradicts", hypothesis "inconclusive"). Any
   machine tally should use the hypothesis-level field.
3. **Non-standard verdict strings.** TCAL rows (L3139-L3158) use free text ("descriptive: ...", "BTC_ST inconclusive; ... ETH_ST
   contradicts ..."); OPTW1 uses "supports (3a tier)" (L2897-L2902) and "descriptive" (L2921, L2922); PAYSCAN/XFUND/O6FOMC descriptive
   ids carry "inconclusive" as a placeholder.
4. **Recorded supports later undermined, rows not rewritten.** OPTW2 B6 and BK2 (L3169, L3170, L3207, L3208) remain "supports" although
   SVIX disclosed a next-day selection look-ahead and a trade-count mismatch (report 353/31 vs parquet 367/44) and B6 fails on real
   prints. OPTW1-8 (L2897, L2898) remains "supports (3a tier)" although the ETH print re-test does not confirm it.
5. **Rule-mechanical verdicts flagged as not interpretable.** H-OPTW3-7 "contradicts" rests on a Thursday control with a look-ahead;
   H-FUNDR-5 "supports (3a)" has an HO difference of +0.00002; H-FUNDX-M8 "contradicts" only because energy shocks are short-lived;
   H-XBWB-10 HO "supports" is a mid-fill cell on a failed model; H-VOLX-3's `fits_any_variant_2usd_trade = true` is an artefact.
6. **Superseding rows.** FUNDX has three row sets for the same ids (2026-12-19 ~20:29, re-recorded ~20:42 after a duplicated-securities
   bug, and the 2026-12-21 correction rows L2395-L2436); OPTW3 has 21 CORRECTION rows (L3624-L3644). Readers must take the latest row.
7. **p-value labelling in VOLMON.** The report's summary table labels 0.96 as "one-sided p(diff > 0)" for H-VOLMON-1, but the row has
   p_le0 0.9605 and p_ge0 0.0395 [L3278]; 0.96 is p(diff <= 0).
8. **Trial counts.** VOLS's DSR (N 20 / 100) is "not in the options chain" (ledger); OPTW1's "39 prior" = VOLX 18 + OPTX 14 + ACFR-12 7.
   CARRYX's DSR N grows by round (60 -> 64 -> 70 -> 74) while the ledger's CARRY family later counts 76 (XFUND uses 76 + 21 = 97).
   ACFR-9's Holm family had 23 cells, not the registered 22.
9. **Naming.** FUNDX is a US-stock fundamentals programme, not perp funding (FUNDR's report makes the same correction).
10. **Pending / no rows.** H-OPTX-F, H-OPTW1-F7/F8, H-RVX-F, H-ACFR-F1..F4, H-SVIX-F1, D-SVIX-F2, H-CARRYX-11F, H-GEOM-4/6F/7, H-GX-1..6,
    9..11, H-FOMC-1..3, P2REREAD (H-P2RR-1/2), FOMCW (H-FOMCW-1, -H1) and H-FUNDX-F1..F5 have no result rows as of 2026-12-28.
11. **Holdout reuse.** SVIX re-reads the B6 holdout already used by OPTW2 (only the execution layer is new); RVX's IS was seen (RELX-R2b),
   so its registered verdict rests on HO only; ACFR-F1..F4 and FOMCW are post hoc forward reads (disclosed).

