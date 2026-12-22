# TRENDSR: specification extracted from Lucas Joly's "trends-research" (2026-12-22)

Source: https://lucas-joly-gh.github.io/trends-research/ (index, journal, pnl, mapping, expectations pages, fetched
2026-12-22) and the public repository https://github.com/Lucas-Joly-GH/trends-research, cloned read-only at commit
`e91a7f3` ("Publish 2026-12-21") into a scratch folder outside this repo. The code was read, not executed, and nothing
from it was installed. Citations are `path:line` in that commit. "Live" means the code that runs the 2026 paper book on
the website. "S183" means the thesis strategy file. **They are not the same implementation** (section 6).

Everything below is what their code and pages say. None of it is a statistic of ours.

## 1. What the website actually runs

The overview page says "A diversified trend-following book across 63 futures markets... sized to a 20% annualised
volatility target and rebalanced daily; orders are decided on the close and execute at the next open... a paper
portfolio from a $100m notional" (index.html). The code shows that the book is **not** a pure trend book. It is a
four-sleeve composite: trend, carry, skew and vol-of-vol, each weighted 25%. Only the trend sleeve (half time-series
EWMAC, half cross-sectional 12-month momentum) is trend-following, so it carries 25% of the signal. The VoV sleeve also
carries the sign of the 64-day price change, which makes it partly directional.

- Pipeline: `Live/Update.py` drives stage 1 (`Live/1_Roll`, roll and front contract from the Norgate panel), stage 2
  (`Live/2_Engine/trading_book.py`, per-instrument signals), stage 3 (`Live/3_Portfolio/portfolio.py`, sizing and P&L),
  then bookkeeping and publishing.
- Data: NorgateData individual contracts. The cleaned 1978-2026 panel and its roll logic are private (`Live/README.md:3-5,
  27-29`). Only 2026 opens and closes are published (`Live/README.md:9-21`).

## 2. Signals (Live/2_Engine/trading_book.py)

Every instrument is processed on its own "held contract" sessions, on a Panama (additive back-adjusted) continuous series
(`panama()` at `:373-400`; `Continuous_O/C = open/close + cumulative roll gaps`, `:456-459`).

| item | formula | citation |
|---|---|---|
| TS trend (raw) | mean over (16,64), (32,128), (64,256) of EWMA_fast(P) - EWMA_slow(P), alpha = 2/(n+1), adjust=False, **on the price level (not divided by vol)** | `:88`, `:132-143` |
| daily return | (P_t - P_{t-1}) / raw close_{t-1} | `:465-468` |
| price vol (sizing) | 0.70 x EWM std(dP, span 32, min 32) + 0.30 x rolling std(dP, 2560, min 256) | `:90-95`, `:146-154` |
| vol gate s_g_vol | ratio = EWM std(dP, span 64) / blended vol; gate = 1 - 0.5 x sigmoid(10 x (ratio - 1)); null -> 1 | `:100-103`, `:157-163` |
| skew | -rolling skew(daily return, 256, bias=False, min 256) | `:128-129`, `:172-174` |
| VoV | inner = rolling std(ret, 21); smooth = rolling std(inner, 64); mean = rolling mean(smooth, 256); VoV = sign(P_t - P_{t-64}) x -(smooth/mean - 1) | `:105-111`, `:177-202` |
| XS trend | r256 = (P_t - P_{t-256}) / raw close_{t-256}; z-scored across instruments on the union date grid (>= 3 names, ddof 1) | `:123-124`, `:344-370`, `:981-994` |
| carry | (F1 - F2) / F1 x 256 / (calendar days between expiries), F2 = the next listed contract after the held one | `:403-435`, `:501-510` |
| normalisation | x x 10 / mean(abs x) over the trailing 256 non-null values (NaN until 256 are present), cap +-20 | `:113-115`, `:205-225` |
| trend sleeve | clip(0.5 x norm(TS) + 0.5 x norm(XS), +-20), both normalised uncapped | `:228-230`, `:1000-1007` |
| blend | Sign_raw = 0.25 x (Trend + Carry + Skew + VoV); null in any sleeve -> null (polars) | `:1012-1015` |
| pooled FDM | EWM correlation (span 512, min 256) of the four cross-sectional mean sleeve series; FDM = clip(1/sqrt(w'Cw), 1, 2), w = 0.25, var floor 0.01 | `:117-121`, `:238-287`, `:1017-1036` |
| master | normalise(Sign_raw x FDM) (cap 20) -> EWM alpha 0.5 (adjust=False) -> clip +-20 = SIGNAL | `:1041-1060` |

## 3. Portfolio construction (Live/3_Portfolio/portfolio.py)

| item | rule | citation |
|---|---|---|
| NAV, risk target | NAV0 = USD 100m, compounding; tau = 0.20 annualised | `:23-25`, `:452-454` |
| universe gate | an instrument trades after >= 1280 sessions of its own history (5 x 256) and from START_DATE (2026-01-02 live; default help text "1990-01-01") | `:39-40`, `:167-180`, `:464-466` |
| IDM | equal-weight w'Cw over the active set, C = EWM correlation of daily returns (span 512, min 256, undefined pairs count as rho 1); IDM = min(4, 1/sqrt(w'Cw)) | `:27-30`, `:52-124`, `:182-185` |
| position (contracts) | N = trunc(NAV x SIGNAL/10 x tau x (1/n_active) x IDM / price_vol_USD_ann x s_g_vol x s_g_dd); price_vol_USD_ann = vol_abs x pointsize x 16 x FX | `:187-194`, `:256-258`, trading_book `:340-341`, `:1090-1092` |
| drawdown gate s_g_dd | dd = instrument's cumulative P&L over the last 64 sessions / (NAV x w x IDM); gate = 1 - 0.5 x sigmoid(10 x (-0.10 - dd)) | `:32-35`, `:248-255` |
| buffer | trade only if \|target - current\| > 0.10 x \|current\| (so any trade from 0) | `:37`, `:259-261` |
| inactive instrument | keeps its previous position | `:262` |
| execution | decided on close t, filled at open t+1: P&L_{t+1} = N_{t-1} x (O_{t+1} - C_t) + N_t x (C_{t+1} - O_{t+1}), x pointsize x FX | `:196-205`, `:268-295` |
| costs | per contract per side = total_avg_cost_rt / 2 (local ccy, x FX); on a roll day both legs (\|prev\| + \|new\|) | `:231-232`, `:263-266`; `Live/instrument_mapping.csv` |
| cost model text | "one full tick + a fee floor of about $5 equivalent" per round trip (mapping.html) | mapping page |
| interest | NAV earns the 13-week T-bill (bond-equivalent from %IRX) per calendar day; reported Sharpe is on net returns **excluding** interest ("excess of IRX") | trading_book `:676-748`; portfolio `:285-310`, `:533-536` |

Note on the gates in steady state: with ratio = 1 the vol gate is 0.75, and with dd = 0 the drawdown gate is
1 - 0.5 x sigmoid(-1) = 0.866. Together they size the book at about 0.65 of the nominal 20% target in normal times. That
explains why their realised vol is about 9-12%, not 20% (section 5).

## 4. Universe (Live/instrument_mapping.csv, 63 rows)

FX 6A 6B 6C 6E 6J 6M 6N 6S DX; STIR SR3 LEU9 SO3; Vol VX; bonds ZT ZF ZN ZB UB FGBS9 FGBM9 FGBL9 LLG CGB YXT4 SJB; equity
ES NQ EMD RTY FESX9 FDAX9 LFT9 NIY HSI YAP4 SXF; energy CL BRN RB HO NG GAS; carbon EUA; metals GC SI HG PL PA; ags ZC ZS ZL
ZM ZW CC KC SB CT RS LE HE GF; crypto BTC ETH. The cost column `total_avg_cost_rt_LocalCurrency` is in local currency per
contract per round trip (for example ES 17.5, ZN 20.63, CL 15, GC 15, KC 42.5, VX 80, NIY 6000 JPY). Roll rules per
instrument are hard-coded lists (`Live/1_Roll/contract_cycles.py:501-516`). `Mean_Auto_Best_V` is a volume-fidelity
score, not a performance score (`:530-563`, `front_contract.py:475-495`).

## 5. Claimed performance (seen before registration; disclosed)

- **Live 2026 paper book** (`docs/data/latest.json` meta, as of 2026-12-21, 252 sessions): equity USD 100m -> 122.3m
  including interest; net annual return 17.15 % excluding interest (+3.78 % interest); net annual vol 9.61 %; **net Sharpe
  1.78**; max DD -5.6 %; costs 1.52 % of NAV per year (USD 1.64m); 62 positions. Benchmarks on the site (qa.json): buy and
  hold of the same universe -1.3 % (Sharpe -0.34), S&P 500 TR +7.8 % (0.32). Correlation with the S&P -0.18.
- **Backtest of the live pipeline, 1990-01-02 to 2025-12-31** (`docs/data/expectations.json`): daily mean 0.0476 %, sd
  0.738 % (about 12.2 % a year at 11.8 % vol, Sharpe about 1.0). Worst DD -18.1 % (2003-03 to 2005-09). Annual returns
  2005-2025: 8.2, -5.4, 5.0, 35.2, 0.4, 19.3, 14.7, -1.0, 12.6, 21.9, 13.1, 5.0, 6.9, 5.6, 11.4, 13.6, 10.6, 18.5, -2.7,
  10.9, 6.6 %. 1998-2025 from hist_bench_stats: book Sharpe 0.99, vol 11.6 %, max DD -18.1 %; buy and hold of the same
  universe 0.55; S&P TR 0.41.
- **Thesis S183** (README.md): 62 futures, 1990-2026, raw Sharpe 0.97 (BHY-corrected 0.78, K = 118 trials), CAGR 15.5 %,
  vol 12.9 %, max DD 21.6 %, decade Sharpes 0.90 / 1.02 / 1.19 / 0.74 (1990s / 2000s / 2010s / 2020s). Paper trading on
  2026-01-02..05-26: Sharpe +0.44, +7.33 % a year, vol 8.56 %, max DD -4.33 %.
- **In-sample / out-of-sample split.** The thesis calls everything after a per-instrument 5-year warm-up "OOS"
  (`flagship_S183/ig_strategy_183.py:373-375`, `OOS_START = 1280`). That is a warm-up, not a holdout: every design choice
  was made on the full 1990-2026 sample through a 70-variant ablation matrix and three "stage" rounds (docstring `:5-19`,
  `:66-200`). The only real out-of-sample period is the 2026 paper run.

## 6. Thesis S183 vs the live code (differences that matter)

| item | S183 (`flagship_S183/ig_strategy_183.py`, `engine/ig_shared_config.py`) | Live |
|---|---|---|
| EWMAC | `compute_ewmac_raw(close, vol, f, s)` per speed, each scaled by `rolling_forecast_scalar` and capped, then averaged (`:805-821`); private helpers, not shipped | raw price differences averaged, then one normalisation |
| vol gate | instrument realised 64d vol / VOL_TARGET (20 %) (`:1065-1075`) | short/long vol ratio (`:157-163`) |
| DD gate | instrument 64d price return (shifted 1) vs -10 % (`:1068`, `:1076-1078`) | instrument P&L drawdown |
| IDM | Carver lookup by n_active (`ig_shared_config.py:112-130`, `:588`) | correlation-based, cap 4 |
| buffer | private `compute_buffer` | 10 % of the current position |
| smoother | halflife 1 = alpha 0.5 (`:517`) | alpha 0.5 |
| carry | private `compute_carry` from the contracts folder | F1 vs next contract |
| warm-up | 1280 sessions per instrument (`:374-375`) | 1280 sessions |

The README says the `production/` folder holds "a lean reimplementation... with a differential test suite"
(README.md, repository map). That folder is **not** in the public repository, so the claimed equivalence cannot be
checked. Several S183 building blocks (`shared_config.py`: `compute_ewmac_raw`, `rolling_forecast_scalar`,
`blended_volatility`, `compute_carry`, `buffered_position`, `compute_pnl_day`) are private (`ig_shared_config.py:72-96`),
so S183 cannot be audited line by line. The live code can, and it is what we replicate.

## 7. Look-ahead and design audit of the published code

- **Signals and sizing (live)**: no look-ahead found. Every window is trailing and includes the decision close. The XS
  z-score, FDM and IDM use data up to and including t. Fills are at the next open (`portfolio.py:268-295`, traced: the
  overnight gap is earned by N_{t-1} and the new N_t starts at the open of t+1).
- **Roll selection**: the `forced_roll_hold` and `confirm_forced_roll_hold` rules pick the held contract on day t using
  day t's end-of-day volume and open interest (`front_contract.py:342-406`; OI is normally published the next morning).
  That is a small same-day timing look-ahead in *which* contract is held on the roll day, not in direction. The expected
  P&L effect is small.
- **alive mask**: `last_bar` uses the instrument's final bar in the whole sample (`portfolio.py:174-178`). It only stops
  trading after the data ends, so it is not a performance look-ahead.
- **Selection / data-snooping (thesis)**: parameters were chosen and "confirmed" on the full sample (steepness "sits at
  the plateau edge", XS restored after it gave "the highest sr_10 in the entire 70-variant matrix", the Kalman smoother
  was rejected despite being better, and so on; `ig_strategy_183.py:8-19`, `:89-94`, `:476-516`). The universe is
  today's list of liquid contracts, including markets that did not exist for most of the sample (SR3 2018, BTC 2017,
  ETH 2021, EUA). The headline Sharpe is in-sample for design.
- **Gates**: both live gates are below 1 in steady state (section 3), so realised vol runs well below the stated 20 %
  target.

## 8. What we can source (yfinance) and the replication mapping

Coverage was probed before registration (row counts, first and last dates, open-field quality only; no returns computed):

- **Same future on yfinance (F, 39)**: 6A 6B 6C 6E 6J 6M 6N 6S, ZT ZF ZN ZB UB, ES NQ RTY NIY, CL BRN(BZ=F) RB HO NG, GC
  SI HG PL PA, ZC ZS ZL ZM ZW KC SB LE HE GF, BTC ETH. Mostly 2000+; UB 2010, BZ 2007-07, RTY 2017-07, BTC 2017-12, ETH
  2021-02.
- **Spot / cash-index proxy (S, 7)**: DX -> DX-Y.NYB (ICE spot index); FESX9 -> ^STOXX50E (2007+); FDAX9 -> ^GDAXI;
  LFT9 -> ^FTSE; HSI -> ^HSI; YAP4 -> ^AXJO; SXF -> ^GSPTSE. These are price indices: no futures basis, no dividends,
  no carry.
- **Gaps (17)**: SR3 (1 row), LEU9, SO3, VX (not served), FGBS9, FGBM9, FGBL9, LLG, CGB, YXT4, SJB, EMD (no history),
  GAS, EUA, CC (1 row), CT (1 row), RS.
- **Open-field quality**: share of bars with a missing open, or an open equal to the close, is 57 % for 6M, 61 % for NIY,
  49 % PL, 57 % PA, 29 % SI, 27 % DX, 22 % YAP4, 20 % GF, 15 % FDAX/GC/LE, and at most 11 % elsewhere. Those bars are
  filled at their close (a conservative one-session lag).
- **Rolls**: yfinance `=F` is the front contract spliced without adjustment. Roll detection and the gap-implied carry are
  described in `src/ai_trader/research/trendsr/data.py` and the registration. Detected rolls per year, inspected before
  registration: CL 10.1, NG 10.0, ES 4.0, GC 5.5, KC 4.2, BTC 9.0 (expected 12 / 12 / 4 / 6 / 5 / 12). The volume-switch
  dates showed Yahoo's actual roll days (CL ~20th of the prior month, grains ~13th of the contract month, US bonds ~15th-21st
  of the contract month, GC/SB end of the prior month, LE end of the contract month, HE ~14th), and the calendar anchors
  were set from them before any return was computed.
