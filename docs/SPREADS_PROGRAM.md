# The spread program: single reference

_Status 2026-12-09. Maintained by the spread agents (phase A: SPREADS3). This document consolidates the studies listed in
§9. If a number here disagrees with a report, the report wins: fix this document, don't edit the report._

House rule: every spread is **s = log(P_A/P_B)**, or **s = log P_A − β log P_B**. Dollar P&L comes from simple returns via
exp() and is always labelled as dollar P&L. "bp" means basis points of the leg-A notional unless stated otherwise.

Research only: nothing in this program places orders, changes live limits or touches the desk contract.

---

## 1. What the program is trying to find

We are looking for a linear combination of log prices that a **mechanism** forces back to a band. The question is whether
the excursions outside that band pay more than the round trip **at fills we could actually get**.

We learned three things the hard way (§4):

1. **The mechanism is necessary but not sufficient.** The tightest mechanisms (gold tokens, USDT/USDC quotes) produce
   2-6 bp deviations. No fee level we can reach pays for those.
2. **Maker-fill assumptions create most of the paper edge.** With a 6 % fill probability and a taker completion, almost
   every edge measured at the "i" level disappears.
3. **Stale thin-leg prices create the rest.** A last price with no print in the bar is not a quote. The two survivors
   (PAXG ECM, IBIT ECM) are upper bounds until quote-marked forward data says otherwise.

---

## 2. Methodology (the shared machinery)

### 2.1 Data

| source | what | where |
|---|---|---|
| Bybit public v5 | 5m / 1h last- and index-price klines, funding, 50-level book snapshots, for linear perps (USDT and USDC) and dated futures | `data/research/pairs/raw/bybit/`, `data/research/tsx/raw/bybit/`, `data/research/spreads3/raw/bybit/` |
| Bybit public archives | ob200 + trade tape, reduced to 3 s (SPREADMM) | `data/research/spreadmm/` |
| lake `flow_3s` | 3 s candles, our own collector | lake |
| spreadmm recorder | 1 s L1 book + prints from the public websocket (§6) | `data/research/spreadmm/forward/rec/` |
| yfinance | daily continuous futures (CL=F, BZ=F, GC=F, ...); daily / 1h cash ETFs, stocks, ADRs, FX, crypto references | `data/research/pairs/raw/yahoo/`, `data/research/spreads3/raw/yahoo/` |
| EIA | RCLC1/2 (to 2024-04) for SPRFX | SPRFX |
| IBKR (pending, agent IBKRDATA) | longer intraday history, bid/ask, contract-level futures | `src/ai_trader/data/ibkr/`, `data/ibkr/` (not ready on 2026-12-09) |

**Segments.**
- `llm_in_sample` is everything before 2026-07-01. `clean_holdout` starts on that date.
- Most Bybit TradFi perps listed after the cutoff. Their studies are **exploratory**: the folds choose on the same
  post-cutoff data, so they are not evidence.
- Only the gold tokens, BTC/ETH USDT-USDC, BZ/CL and (SPREADS3) the yfinance cash pairs and a few crypto relations have a
  clean holdout read once.

### 2.2 Spread construction (hedge ratio from theory, not regression)

| kind | construction | used for |
|---|---|---|
| same underlying / NAV / quote currency | d = log P_A − log P_B (β = 1) | XAUT/PAXG, PAXG_USDC, IBIT_BTC, BTC_USDC |
| calendar | d = log(F/P) − c·τ, with c = trailing 7-day perp funding annualised and τ = time to delivery | BTC_CAL, XAUT_CAL |
| leveraged ETF | d = log x_A − log x_B, with x = 1 + (P/P_close − 1)/k, re-anchored at every US close (d = 0 at the anchor by construction) | SOXL/SOXX, NVDL/NVDA, CONL/COIN, TQQQ/QQQ, SOXL/SOXS |
| ADR / dual listing (SPREADS3) | d = log(P_ADR / ratio) − log(P_home × FX) | TSM/2330, BABA/9988, ... |
| ETF wrappers (SPREADS3) | d = log P_A − log P_B + (er_A − er_B)·t, with the expense-ratio drift added back ex ante | GLDM/GLD, FBTC/IBIT, ... |
| triangles (SPREADS3) | d = log P_ETHBTC − (log P_ETH − log P_BTC); d = log BTCUSDT − log BTCPERP − log USDCUSDT | crypto |
| controls / near replication | β from Johansen on the **training window only** | BZ_CL (0.96), SPCX_TSLA (1.63), IEFA/EFA, SPTL/TLT, SMH/SOXX, EWY/KODEX200, GC/SI |

Two further construction rules:
- **LETF hedge.** The registered LETF hedge is $1 of A against $(−k_A/k_B) of B. The geared hedge
  h = −gearing_A/gearing_B (`pairs.spread.geared_hedge`) replaced it after the SOXL/SOXS 11-23 loss (−1338 bp fixed,
  −729 bp geared).
- **Cash legs.** Cash legs use total-return (dividend-adjusted) prices, except ADR and DLC legs. Those use raw closes,
  because yfinance misses dividends on some home lines (SPREADS3 decision, §7).

### 2.3 Stationarity, cointegration, half-life, breaks

- **ADF + KPSS joint verdict** (`econ_gate.adf_kpss`):
  - stationary = ADF rejects and KPSS does not;
  - "both reject" = reverting around a shifting mean.
  - Tested on the **level**. Δs is stationary for every pair, controls included, so testing the difference cannot tell a
    tradable spread from a random walk (SPRGB).
- **Cointegration:** Engle-Granger and Johansen trace (r = 0).
- **Other tests:** Phillips-Perron, Lo-MacKinlay variance ratio and Zivot-Andrews (SPRGB).
- **Half-life:** AR(1) / OU, Δs = a + b·s₋₁, HL = ln 0.5 / ln(1 + b), with a Newey-West 95 % CI. The upper bound is ∞ when
  b + 1.96·se ≥ 0. PAIRS also used a 300-draw bootstrap CI.
- **Rolling stationarity share:** 30-day windows (Bybit) or 2-year windows (cash) in SPRGB; 250-bar windows in SPREADS3.
- **Breaks:** CUSUM and CUSUM-of-squares (Brown-Durbin-Evans), and Bai-Perron sup-F / UDmax with up to 3 breaks.
  These come from `econ_gate.breaks`, block-averaged.
- **Every registered test carries an econ-gate-v1 card** (`econ_gate.strategy_gate`). A gate "fail" caps the verdict at
  inconclusive.

### 2.4 Trading rules (unchanged since ECMDTW; SPREADS3 reuses them as they are)

**S (static-mean z-band; `spreads2.core.find_trades` / `run_rule`)**
- e = d − m, where m is the training mean.
- σ = robust rolling sd: 1.4826·MAD over 1 day of bars, lagged one bar.
- Enter when |e| > z·σ. Exit when e crosses 0, at the time stop, or (LETF) at the next US close.
- Grid: z ∈ {1.5, 2, 3} × 3 time stops.
  - Stops for SAME / NAV / LETF: 1, 4 and 24 h. Stops for CAL / CTRL: 4, 24 and 72 h.
  - SPREADS3 daily: 5, 10 and 20 bars, with σ over 60 bars. SPREADS3 h1: 7, 21 and 70 bars, with σ over 70 bars.

**E** is the same rule with m = an EWMA of d, lagged one bar. Half-life is 1 day (3 days for CAL/CTRL); 20 bars daily and
35 bars h1 in SPREADS3.

**C** is the same rule with m = an OLS fit on 4 lagged regressors (SPREADS2 only; it did not help).

**ECM (`ecmdtw.core`)**
- Legs u = log P (LETF: log implied index).
- z = u_A − β·u_B − μ, with μ the training mean.
- VECM by OLS: Δu_X,t = c_X + α_X·z_{t−1} + Σ_{i≤p}(γ·Δu_A,t−i + δ·Δu_B,t−i). p is chosen by system BIC over 0..6.
- Companion-form h-step forecast E[ΣΔu]. Expected $ edge = 1e4·[g_A(e^{E ΣΔu_A} − 1) + h·g_B(e^{E ΣΔu_B} − 1)].
- Enter when |edge| > m × the MT round trip, with m ∈ {1, 1.5, 2}. Exit on a sign change of the forecast edge or at the
  time stop h.
- The limit-price anchors are P·exp(E ΣΔu) (`price_targets`).
- κ = α_A − β·α_B. Half-life = ln 2/|κ|.

**DTW (ECMDTW).** Causal, band-limited DTW lead-lag found a 0-bar lag in 13/13 pairs, so ECM+DTW is identical to ECM
(H-ED-2 contradicts). It is dropped from new work.

**Common to all rules**
- There is one bar between signal and fill.
- Both legs must print in the signal bar and the fill bar. The exit fills at the first bar where both legs print.
- Caveat: Bybit emits zero-volume bars, so "printed" there means only that a bar row exists. See §2.7.

### 2.5 Cross-validation and selection

- **Blocked K-fold:** K = 6 contiguous day blocks (4 if there are fewer than 60 days).
  - Purge / embargo = max time stop + 2 bars on each side of a test block.
  - The cell is chosen by training Sharpe (√365) at the selection level (MT for Bybit, TT for cash legs in SPREADS3).
- **CPCV:** 2 of 6 blocks gives 15 splits, assembled into 5 López de Prado paths. PBO = the share of splits where the
  training-best cell's OOS rank logit is ≤ 0.
- **Expanding walk-forward** over blocks 1..K−1.
- **Long-history pairs:** fold only on `llm_in_sample`, then refit on all of it, then read the holdout **once**.
- Signals are computed on the full history and P&L is split by mask, so indicator warm-up never empties the holdout.

### 2.6 Costs and fill scenarios (`pairmetrics.engine`)

**Fees and cost levels.** Bybit VIP0 fees are crypto maker 2 / taker 5.5 bp and TradFi 0 / 2.75 bp. The leg costs per
fill (`spreads2.core.leg_costs`) are:
- taker = fee + max(1, half-spread), with the half-spread taken from the median of `book_snapshots.jsonl`;
- maker = fee + 2 bp of adverse selection.

The levels are:

| level | legs |
|---|---|
| **TT** | taker / taker |
| **MT** | the thinner leg (lower median turnover) makes, the other takes. This is the realistic level on Bybit. |
| **MM** | maker / maker |
| **VIP** | maker at 0 fee + 2 bp adverse selection |
| **REB** | maker at −0.5 bp + 2 bp adverse selection |

**Fill scenarios** (declared before any number; PAIRMETRICS). At TT nothing rests, so all three are identical.
- **i:** every maker order fills at its bar and pays 2 bp of adverse selection. This is the studies' original assumption
  and an upper bound.
- **ii_taker:** the maker leg fills with probability f = 6 % (the top of SPREADMM's measured 0-6 %) and pays the measured
  markout (4 bp on crypto and NAV thin legs, 8 bp on LETF thin legs). If unfilled, both legs go taker one bar later at that
  bar's prices; a trade whose delayed entry lands on its exit bar is skipped. Reported as the median of 100 (SPREADS3: 20)
  simulations.
- **ii_miss:** as ii_taker, but an unfilled **entry** is a missed trade. An unfilled exit still completes as taker.

**Other cost inputs.**
- **Futures cash legs** (SPRGB): 1.5 / 1.25 / 1.0 / 0.5 / 0 bp per leg per fill for TT / MT / MM / VIP / REB.
- **IBKR-type cash legs** (SPREADS3):
  - Commission or tax per fill from the universe. Examples: UK stamp duty 0.5 % on buys (26 bp averaged per fill); Taiwan
    0.3 % sell tax plus commission (16 bp); HK stamp 0.1 % (11 bp).
  - Half-spread from a dollar-volume tier with a half-tick floor.
  - Short borrow per leg, and the stETH staking carry.

**Capital (PAIRMETRICS).** E0 = $1,000 per book; N_A = L·E/(1 + |h̄|); r = bp/1e4·L/(1 + |h̄|). L = 1 means gross notional =
equity. Sharpe uses √365 on calendar days.

### 2.7 Stale prices and the printed-only variant (PAIRSTRESS / BLEND)

- **Stale flag:** the thin leg's bar has volume 0. The no-print share of live bars was 77 % for PAXGPERP and 32 % for
  IBITUSDT.
- **Printed-only (PO) variant:** keep only trades whose thin-leg **signal bar** printed. Under PO:
  - PAXG ECM ii_taker goes from Sharpe 3.65 (574 trades) to −2.79 (60 trades);
  - IBIT ECM goes from 1.31 to 0.87.
- **Diagnostic split:** PAXG trades where the thin leg printed at both entry and exit lost −18.4 bp each (t −8.0).
- **Consequence:** every Bybit backtest with a thin leg is an **upper bound** until it is re-marked at recorded L1 quotes
  (§6).

### 2.8 Multiple testing

- **Deflated Sharpe** (Bailey and López de Prado; `econ_gate.deflated_sharpe`) with an honest trial count:
  - PAIRMETRICS: N = 128 configurations / 936 cells;
  - SPREADS3: N = 1,080 = 40 candidates × 3 rules × 9 cells.
- **PBO** via CSCV, and **Holm** within each hypothesis family.
- A holdout used for selection is in-sample (RESEARCH_PROTOCOL §3b).

---

## 3. Trading workflow (shadow only; no live spread book exists)

| stream | what is frozen | hypothesis | loop (`scripts/ops/desk_start.sh`, UTC) | output |
|---|---|---|---|---|
| PAIRS forward | PAIRS shortlist books | H-PAIRS-6..9 | pairs 21:20 | `data/research/pairs/forward/` |
| SPREADMM shadow | variant (b) "make the thin leg, take the deep one" on XAU/XAUT (H 24 h, z_in 2.5) and CL/BZ (H 24 h, z_in 1.5) | H-SPREADMM-8 (14 days, each ≥ 20 h of coverage) | recorder continuous; scorer hh:17 | `data/research/spreadmm/forward/status.json` |
| SPREADS2 forward | S model on PAXG_USDC (z 3, 24 h), BTC_CAL (1.5, 72 h), NVDL_NVDA (3, 24 h), CONL_COIN (2, 24 h) | H-S2-6 (pooled MT, 20 days) | 21:40 | `data/research/spreads2/forward/` |
| ECMDTW forward | VECMs for PAXG_USDC and IBIT_BTC fitted to 12-08 20:35; margin 2 × round trip, 24 h | **H-ED-5** (from 12-10, 20 days, prior 0.15) | 21:45 | `data/research/ecmdtw/forward/status.json` (includes the limit-price anchors) |
| SPRGB forward | SOXL_SOXX CG (k 1.5 / 24 h), IBIT_BTC UR (k 2.5 / 24 h) | **H-SG-5** (from 12-10, 20 days, prior 0.15) | 22:00 | `data/research/sprgb/forward/` |
| TSX / TSX2 forward | SPCX/TSLA primary books, IPO anchor, EWMA anchor, TSMOM | H-TSX-7/8, H-TSX2-1..5 | 22:30 | `data/research/tsx/forward*/` |

All forward rows were at n = 0-1 on 2026-12-09.

**Quote recording (the validity gate).** Since 2026-12-09 12:01 UTC the spreadmm 1 s book recorder also records PAXGUSDT,
PAXGPERP, IBITUSDT and BTCUSDT (`record_extra` in `spreadmm/shadow.py`). It writes the touch, L1 sizes, print high/low and
taker notional per second.

**PAIRSTRESS proposed rule 1.** Re-mark the H-ED-5 shadow fills at the recorded quotes. If the quote-marked P&L on trades
where the thin leg printed is still negative after 20 forward days, retire the book.

**Rules proposed by PAIRSTRESS (not adopted; no live book):**
- PAXG: pause when |log USDCUSDT| > 10 bp; hard flatten at 50 bp; keep collateral in USDT.
- IBIT: pause off-hours when the BTC move since the US close exceeds 2σ.
- Stop a sleeve for 5 days after a drawdown > 2 %.
- Pause when the rolling 7-day κ ≥ 0, or when the half-life exceeds 3× its median.
- Flatten before any settlement with predicted funding > 0.5 % per 8 h.
- Use a $30 daily stop at L3.

**Sizing under our limits.**
- A pair uses 2 of the 3 open slots.
- The $2 worst case through an 11.6-12 % one-leg gap allows about $16-17 a leg.
- At those sizes the expected edge is cents a day (PAIRMETRICS: $1.46 a day for PAXG ECM at $500 a leg).

**Registry gaps to fix.**
- H-ED-1..5 exist only in `research/hypotheses_pending/ECMDTW*.yaml`.
- `bias_links.yaml` does not track H-SPREADMM-8, H-S2-6, H-ED-5 or H-SG-5.

---

## 4. Scoreboard before SPREADS3

**Survivors (upper bounds).** Sharpe is MT, K-fold OOS, L = 1; all are post-cutoff and exploratory.

| book | i | ii_taker | ii_miss | printed-only (ii_taker) | CAGR ii_taker | MaxDD | PBO | status |
|---|---|---|---|---|---|---|---|---|
| PAXG_USDC ECM | 10.7 | **3.6** | 1.9 | **−2.8** | 17 % | 5.7 % | 0.13 | shadow (H-ED-5); **phase B: quote-marked trades lose (−35 / −32 bp net), haircut Sharpe −9.2: retire after H-ED-5's 20 days unless quotes say otherwise** |
| IBIT_BTC ECM | 5.5 | **1.3** | 0.3 | **0.9** | 8 % | 2.5 % | 0.07 | shadow (H-ED-5, H-SG-5); 32 % no print; phase B: mid-based edge 0.57x the last-price edge |

- Their combined book (ii_taker, ivol30) has Sharpe 3.54 and CAGR 16.8 %; it is about 94 % PAXG.
- The combined book's DSR is ≈ 0.
- On the 83-day overlap the combined book's Sharpe is 1.88.
- Correlation with spec A is −0.02.

**Failed or not tradeable, and why**

| pair / idea | result | why |
|---|---|---|
| XAUT/PAXG, XAUT/XAU, PAXG/XAU, BTC/ETH USDT-USDC (H-PAIRS-1..3, H-S2-5) | contradicts in IS and holdout | deviations of 2-6 bp against a 26 bp four-leg taker round trip; break-even 0.03-1.2 bp per fill; gross falls to 0 with one bar of delay |
| BTC_CAL | i Sharpe 4.7-5.5 → ii_taker −6.7 / −8.3 | the thin leg is the future (about 50 bp spread); fill break-even f 0.65-0.83 |
| LETF pairs: CONL/COIN, NVDL/NVDA, SOXL/SOXX (S) | i 10.3 / 5.1 / 1.8 → ii_taker −2.5 / −3.1 / −2.1 | last-price bounce on thin perps; markouts of 4-13 bp; latest fold negative; SOXX funding of 1.4 % per 8 h once wiped out a trade |
| WTI-Brent, long CL / short BZ (SPRFX; H-PAIRS-4/5, H-SG-3/4) | carry −7.5 % to −10.6 % a year; fold-selected OOS Sharpe −0.63, 0/6 folds positive | the gap is a level (grade differential plus a one-month index mismatch), not a premium; same-month cash is stationary (HL 2.8 months) but is not the traded instrument |
| SPCX/TSLA (TSX, TSX2) | unit root everywhere; sign flips by regime | no mechanism after the merger was terminated on 12-07; one controlling shareholder does not make a cointegrating force |
| Maker execution (SPREADMM) | (a) −339 bp/day; (b) −8; (c) −9.7 bp per round trip | fills on only 0-6 % of the notional worked, −3.9 bp markout at 60 s, one-tick books |
| DTW lead-lag (ECMDTW) | lag 0 in 13/13 | any lead-lag sits below 5 minutes |
| GARCH bands (SPRGB) | trade rarely | φ near 1 makes the bands about 10σ wide |

**Hypothesis verdicts so far**

| hypothesis | verdict |
|---|---|
| H-PAIRS-1..4 | contradict |
| H-PAIRS-5 | supports in-sample, inconclusive in the holdout |
| H-SPREADMM-6 (maker fills are adversely selected) | supports |
| H-SPREADMM-1, -2 | inconclusive |
| H-SPREADMM-3, -4, -5, -7 | contradict |
| H-S2-1 | inconclusive |
| H-S2-2..5 | contradict |
| H-ED-1 | inconclusive (+4.0 Sharpe, Holm 0.12, driven by abstention) |
| H-ED-2, -3 | contradict |
| H-ED-4 | inconclusive |
| H-SG-1 | supports (mechanically) |
| H-SG-2, -3 | contradict |
| H-SG-4 | supports in-sample |
| H-SPRFX-1, -2 | support |
| H-SPRFX-3..7, -11, -12 | contradict |
| H-SPRFX-8..10 | inconclusive |
| H-TSX-6 | supports |
| H-BLEND-4, -7 | support |
| Forward hypotheses (H-ED-5, H-SG-5, H-S2-6, H-SPREADMM-8, H-TSX-7/8, H-TSX2-*) | pending |

---

## 5. SPREADS3 (phase A, 2026-12-09)

Report: [research/reports/spreads3_2026-12-09.md](../research/reports/spreads3_2026-12-09.md). Code:
`src/ai_trader/research/spreads3/`. Data: `data/research/spreads3/`.

**Universe.** There are 40 new candidates: 39 with a written mechanism and 1 control. Families:

| family | pairs |
|---|---|
| ETF wrappers | GLDM/GLD, SIVR/SLV, FBTC/BITB/ARKB vs IBIT, FETH/ETHA, IVV/VOO, QQQM/QQQ, IEFA/EFA, SPTL/TLT |
| NAV hourly | ETHA/ETH, GLD/XAU |
| LETF on Bybit | TMF/TLT, TBT/TLT, TZA/IWM, AMDL/AMD |
| share classes | GOOGL/GOOG, BRK-A/B, FOXA/FOX, NWSA/NWS, LEN/LEN-B |
| DLC | CUK/CCL, RIO/RIO.AX |
| ADR | TSM, BABA, JD, ASML, NVO, SHEL |
| index on Bybit | SMH/SOXX, EWY/KODEX200 |
| crypto 5m | ETHBTC triangle, USDC triangle, BTC perp-spot basis |
| crypto daily | stETH/ETH, WBTC/BTC, USDC/USDT |
| futures | 3-2-1 crack, soy crush |
| control | GC/SI |

The ranking score is mechanism (0-3) × tradability (0.5-3), fixed before any result.

Hypotheses H-SP3-1..6 were registered before any data was fetched. The scoreboard and verdicts are in the report and in §5a
below.

### 5a. SPREADS3 results (2026-12-09)

**The mechanism predicts stationarity, not profit.**
- H-SP3-1 supports. M = 3 spreads are ADF-stationary in 19/22 cases against 3/11 for M ≤ 2 (in-sample, p 0.0014), and in
  23/26 against 4/13 in the holdout (p 0.0005).
- The pre-registered rank does not predict realistic out-of-sample Sharpe (H-SP3-5 contradicts, ρ −0.22). The tightest
  arbitrages have deviations of 1.7-11 bp against round trips of 8-34 bp, so the rules abstain or lose.

**The long daily cash book earns nothing** (H-SP3-2 contradicts):
- 30 long-protocol candidates;
- mean TT Sharpe −0.02 in purged CV in-sample, −0.07 in the holdout;
- no candidate passes Holm.

**New Bybit LETF pairs fail at ii_taker** as the old ones did (TMF/TLT, TBT/TLT, TZA/IWM, AMDL/AMD).

**Survivors** (thin evidence, DSR ≈ 0 at N = 1,080):
- **EWY_KODEX200** (exploratory, 116 days): MT ii_taker Sharpe 9.2, printed-only 7.4, 296 trades at +25 bp. This is the
  top phase-B lead: a perp anchored to a stale KRX index against the US-session EWY perp.
- **GLD_XAU**: 5 holdout trades.
- **CRACK321** and **CRUSH**: continuous-front roll artefacts are likely; they need contract-level data.

**Other verdicts:**
- ECM beats S again (H-SP3-6 supports), mostly by abstaining.
- The stale-price test is inconclusive (H-SP3-4).
- The pooled Bybit 5m book is inconclusive (H-SP3-3: Sharpe 1.67, p 0.041, DSR ≈ 0).
- Daily ADR spreads are asynchronous-close noise. They need IBKR synchronous intraday quotes (report §7).


### 5b. SPREADSB (phase B, 2026-12-10)

Report: [research/reports/spreadsb_2026-12-10.md](../research/reports/spreadsb_2026-12-10.md). Code:
`src/ai_trader/research/spreadsb/`. Data: `data/research/spreadsb/`. Hypotheses: H-SB-1..11 (registered before any number) and
H-ED-1..5 (backfilled verbatim from `hypotheses_pending/ECMDTW*.yaml`).

**Model ladder** (V0 VECM, V1 Johansen β, V2 Engle-Granger ECM, V3 VAR in log differences, V4 cointegration-gated, V5 FAVECM
with lagged rolling PCA, V6 FAVECM k 1, V7 threshold VECM, V8 MS-VECM; rule tweaks E1-E5):
- FAVECM adds nothing: OOS log-likelihood −0.005 nats/day (H-SB-1 contradicts), Sharpe 0/6 better (H-SB-2 contradicts).
  Factors never needed the VIF filter (core VIF ≤ 2.3); Bai-Ng over-selects k with 6-7 series.
- TVECM is a wash (H-SB-3 inconclusive). MS-VECM fits far better (+4.6 nats/day) but on the controls too: it models
  fat-tailed volatility, not correction, and does not trade better (H-SB-4 inconclusive).
- The EC term is the whole edge: without it (V3) every strategy loses.
- The controls stay dead under all 14 variants (Holm p = 1; H-SB-5 supports).
- Cumulative trials N = 2,097; every DSR < 0.35.

**Stress map.** PAXG, IBIT and EWY all die at costs x2. PAXG and IBIT also die at one bar of latency; EWY survives one bar
but dies at five. The 1 s recorder shows PAXGPERP's no-print last price outside the quote in 85 % of bars (median 12.4 bp
off the mid). The two forward PAXG trades were +54 / +80 bp at last prices and −35 / −32 bp at the touch.
Kill rules: K4 (vol / liquidity) gives the best trade-off; none passes the registered test (H-SB-10 contradicts).

**EWY_KODEX200.** Rule E Sharpe 9.2, and 8.2 with the recorded session spreads (H-SB-7 supports as a cost test). But:
- KODEX200USDT quotes 28-34 bp with $36-54 at L1 and prints in a third of bars;
- its index is not stale in US hours, and the perp prices 0.57 of EWY's US move before the KRX open;
- only 22 % of the capture comes at reopenings (H-SB-6 inconclusive);
- KODEX does all the correcting, in every session (H-SB-11 inconclusive).

It is a lead, not a strategy, until about 20 days of quote-marked shadow fills exist.

**Streams for phase C:** `data/research/spreadsb/streams/phaseC_streams.parquet` (+ README): primary and chosen variant per
strategy; realistic / MT_i / ii_miss / printed-only / quote-haircut; cv and ho segments.

### 5c. SPREADSC (phase C, 2026-12-10)

Report: [research/reports/spreadsc_2026-12-10.md](../research/reports/spreadsc_2026-12-10.md). Code:
`src/ai_trader/research/spreadsc/` (core: capped EW / IV / ERC / HRP / min-var / max-diversification weights, past-only
walk-forward backtest, effective bets). Tests: `tests/test_spreadsc.py`. Data: `data/research/spreadsc/`. Hypotheses: H-SPC-1..8
(registered before any number).

**Design.**
- Sleeves:
  - long history: 60/40 core (^GSPC / IEF), spec A, spec B, CRACK321, CRUSH;
  - spread era: + GLD_XAU, PAXG_USDC, IBIT_BTC ⚠, EWY_KODEX200 ⚠.
- Cases:
  - R: realistic, with PAXG at its quote haircut;
  - UB: MT_i, labelled upper bound;
  - S: IBIT / EWY printed-only.
- Allocation: monthly, past-only 90-day Ledoit-Wolf, long-only, cap 40 %, 5.5 / 2 bp costs. M7 = the IS-best method at a 10 %
  vol target (gross ≤ 2). Benchmark: BLEND's 60/40 + spec A overlay.
- Trials: N = 2,097 + 60 = 2,157.

**Results.**
- **Uncorrelated: yes.**
  - The long-history sleeves hold 3.8 effective bets of 5 (mean |ρ| 0.12), and 3.7-4.0 on the worst BTC / S&P days.
  - Only spec A and spec B are one bet (ρ 0.89).
  - No excess co-loss days (450 observed vs 493 expected under independence). H-SPC-1 supports.
- **Better risk-adjusted return without cutting return: no, only shallower drawdowns.**

  | | CAGR | Sharpe | MaxDD | Calmar |
  |---|---|---|---|---|
  | M7 (max diversification at 10 % vol) | 10.2 % | 0.69 | 9.5 % | 1.07 |
  | benchmark | 11.9 % | 0.64 | 21.2 % | 0.56 |

  - In-sample Sharpe difference −0.06: H-SPC-2 contradicts.
  - Against the best single sleeve at 10 % vol: +0.26 IS (p 0.29), −0.54 HO (H-SPC-3 inconclusive).
  - Risk-based methods vs EW: +0.13 IS (p 0.19; H-SPC-6 inconclusive).
  - The six methods sit within 0.11 Sharpe of each other.
- **The spread sleeves subtract at realistic fills.**
  - Spread-era M7: R −1.07, S −1.31, UB +3.41. UB − R = +4.48, p < 0.001 (H-SPC-5 supports).
  - All 9 sleeves vs the 3 non-spread ones: −1.55 (H-SPC-4 contradicts).
  - PAXG at its haircut alone costs −7.7 pp.
- **The long-history gain rests on CRACK321 and on trend.**
  - Leave-one-out: −0.23 Sharpe each for CRACK321 and for spec A + spec B together; spec A alone −0.07 (H-SPC-7 inconclusive).
  - CRACK321 is the roll-artefact suspect.
  - Without the commodity spreads (post hoc) M7 has Sharpe 0.49.
- **Multiple testing.** DSR 0.69 (IS), PBO 0.54 (H-SPC-8 inconclusive). The econ-gate cards fail (NW t 1.53).

**Desk.**
- No new sleeve or allocation is ready. Spec A stays on paper as it is.
- Use ERC or max diversification with a 40 % cap as the research allocation. Inverse vol, min-var and HRP over-load low-vol
  sleeves that earn below the T-bill.
- Under the live limits a pair can take at most $16.7 a leg ($33 gross) and 2 of the 3 open slots.
- The diversifying sleeves (60/40, CRACK, CRUSH, GLD) have no venue under the live delegate.
- Forward data first:
  1. EWY quote-marked fills (20 days);
  2. the IBIT stale-bar re-mark;
  3. IBKR contract-level crack / crush futures.

  Then re-run `python -m ai_trader.research.spreadsc.study` unchanged.

---

## 6. Open issues

1. **Thin-leg quotes.** Every Bybit thin-leg backtest is an upper bound. The quote recorder is live for
   PAXG/PAXGPERP/IBIT/BTC since 12-09, and it should be extended to any SPREADS3 survivor's thin leg.
2. **Fill model for cash legs.** f = 6 % and the 4/8 bp markouts were measured on Bybit thin perps. For IBKR cash legs,
   closing-auction (MOC) fills are the realistic baseline, so SPREADS3 uses TT.
   - Needs IBKR bid/ask to replace the tiered half-spread assumption.
3. **Short borrow** is assumed (0.5-4 %/yr) and is not measured. It needs IBKR's shortable / fee data for LEN-B, the
   home-market lines and token shorts.
4. **History.** Bybit TradFi perps listed after 2026-03. Long history exists only for the cash references (yfinance daily
   since 2014) and for crypto. IBKR intraday history would allow intraday tests of the cash pairs.
5. **Futures data.** yfinance continuous fronts roll on different dates per contract (crack and crush legs, CL vs BZ).
   Contract-level data (IBKR) is needed for clean calendar and crack spreads.
6. **Registry hygiene.** H-ED-1..5 backfilled into `hypotheses.yaml` (SPREADSB, 12-10). `bias_links.yaml` still does not link
   H-SPREADMM-8 / H-S2-6 / H-ED-5 / H-SG-5 to rules (they are tracked as ledger streams in `biases.STREAMS`).
7. **Capacity.** Thin legs carry $0.2-2.4 k at L1. At our $16-17-a-leg worst-case size the edges are worth cents a day.
   The program is research until a venue or fee tier changes the arithmetic.

---

## 7. Decisions log (pointers)

| date | decision | where |
|---|---|---|
| 12-08 | LETF hedge switched to geared after the SOXL/SOXS loss | PAIRS |
| 12-08 | Shortlist rule revised after a first look (logged as a mistake) | PAIRS |
| 12-09 | Fill scenarios i / ii_taker / ii_miss declared before any number | PAIRMETRICS |
| 12-09 | Quote recording for the PAXG/IBIT legs | spreadmm recorder |
| 12-09 | SPREADS3 cost inputs | diary 2026-12-09, "SPREADS3 cost and data inputs" |
| 12-09 | SPREADS3 carry-unit bug | diary 2026-12-09, mistake |

The SPREADS3 cost inputs decision has three parts:
- a dollar-volume tier half-spread replaces the Abdi-Ranaldo estimator (24 bp for IBIT, which is noise);
- ADR and DLC legs use raw closes (yfinance misses LSE dividends);
- SHEL starts 2022-02-01.

---

## 8. Phase plan

| phase | owner | scope |
|---|---|---|
| **A (this)** | SPREADS3 | Consolidate (this document). At least 20 new mechanism-backed candidates (40 here). Battery + cost-aware first pass with the existing rules and fills (TT/MT × i/ii_taker/ii_miss), stale-price haircut, deflated Sharpe over 1,080 trials. Keep every failure. |
| **B** (done 12-10, SPREADSB, §5b) | SPREADSB | **Stress-test the survivors**: PAIRSTRESS-style loss drivers, scenarios, kill rules, Monte Carlo. **Small feature iterations**, one variable at a time, each registered as a new id and counted as a trial: band width, time stop, hedge refresh, session filters. **Regime- and factor-augmented VECM**: add lagged PCA factors (lagged principal components of the cross-section of leg returns, fitted on the training window) as exogenous terms to the ECM equations, and let α and the band depend on the v0 regime cell (TVTP / Markov-switching VECM, reusing `research/msr` and `tvtp`). Quote-marked re-runs once IBKR / recorder data exist. |
| **C** (done 12-10, SPREADSC, §5c) | SPREADSC | **Portfolio of uncorrelated spread returns**: the survivors' daily streams (`data/research/spreads3/streams/*.parquet`; PAIRMETRICS / BLEND sleeves), correlation and drawdown clustering, inverse-vol or risk-parity weights shifted one day, the combined book's DSR, correlation with spec A, and capacity at our size. |

---

## 9. Sources

**Reports** (`research/reports/`):
- `pairs_2026-12-08.md`
- `spreadmm_2026-12-08.md`
- `spreads2_2026-12-08.md`
- `ecmdtw_2026-12-09.md`
- `sprgb_2026-12-09.md`
- `pairmetrics_2026-12-09.md`
- `stress_2026-12-09.md` (PAIRSTRESS)
- `sprfx_2026-12-09.md`
- `blend_2026-12-09.md`
- `vvx_2026-12-09.md` (no spread content; SPXLUSDT is mechanically usable)
- `tsx_2026-12-08.md`, `tsx2_2026-12-08.md`
- `spreads3_2026-12-09.md`
- `spreadsb_2026-12-10.md` (phase B)
- `spreadsc_2026-12-10.md` (phase C)

**Code** (`src/ai_trader/research/`):

| module | contents |
|---|---|
| `pairs` | universe, data, spread battery, book, forward |
| `spreadmm` | fill model, engine, strategies, shadow recorder / scorer |
| `spreads2` | `core.Panel`, rules, folds |
| `ecmdtw` | VECM, forecast, DTW |
| `sprgb` | stationarity battery, GARCH bands |
| `pairmetrics` | fill engine, tear-sheets |
| `pairstress` | stale split, scenarios, kill rules |
| `sprfx` | WTI-Brent carry |
| `blend` | sleeves, panel |
| `spreads3` | phase A |
| `spreadsb` | phase B: model ladder, stress map, quote re-mark, phase-C streams |
| `spreadsc` | phase C: allocation methods, walk-forward portfolio, effective bets |
