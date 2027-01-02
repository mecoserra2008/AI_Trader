# D-BETATR-P: BETATR premise (RB-1 reproductions, the basket core, counts, PS-1(d) null simulations, IP-1 power)

IDEATION-25 2027-01-02d (d9ee6dd), programme 2 BETATR; charter v4. Descriptive, committed alone, before registration and before any
BETATR statistic: no correlation or R-squared between the alt book and any core, no Sharpe ratio or Sharpe difference of any book
was printed or stored. Only centred null distributions, rates in planted worlds and counts left the premise. Code:
`src/ai_trader/research/betatr/` (common, premise, run, later; run and later frozen here); tests `tests/test_betatr.py` (12, offline).
Outputs: `data/research/betatr/` (premise.json and parts, series.npz, basket.npz, closes.npz, core_basket.npz; 4.6 MB).

**16 / 16 checks pass.**

## RB-1 reproductions (all exact)

- **EDGE20's stream re-walked** (edge20.book.walk on stopbn.data.bn_stream, tstop.core.walk_symbol k 4.0, frozen) equals SIDEH's cache
  data/research/sideh/trades.npz field by field (symbol, side, entry, stop, entry_ms, exit_ms, net_r; sha256[:16] 467bdeec6b2ace62, the
  ideation's hash).
- **EDGE20's closed trades per era**: 560 / 469 / 790 / 131 (E1 / E2 / E3 / HO), as printed.
- **The pilot's BTC / ETH side counts** (closed long / short): BTC 14 / 19, 13 / 12, 18 / 17, 5 / 4; ETH 13 / 20, 15 / 16, 18 / 19, 3 / 2.
- **SIDEH's leave-one-out basket**: returns.npz recomputed from the stream's 1h paths (sideh.common.coin_returns) is identical; the
  stored per-trade basket moves, BTC moves and trailing betas (features.npz) recomputed by sideh.premise.hedge_moves are identical.
- The daily marks of every closed trade sum to its net R (max error 3e-6 R, float32 storage).

## The core and the books (construction in common.py's docstring, fixed before any statistic)

- **Basket index**: point-in-time equal weight over the non-BTC universe-L coins listed >= 30 days, reset to equal at each 00:00 UTC,
  drifting within the day; built on SIDEH's returns. Constituents per day (min / median / max): E1 0 / 16 / 16 (flat in January 2021
  until five coins pass the 30-day rule), E2 16 / 17 / 18, E3 18 / 19 / 19, HO 19. The ideation's "15-16 in IS" was E1's; E2 and E3
  carry more.
- **Basket walk** (as a coin, BASKETUSDT, through frame_4h / signals_from_frame / path_1h / walk_symbol at k 4.0): 52,008 1h bars,
  warm from 2021-04-24 04:00 UTC; 110 closed trades (intrabar-extreme arm 105).
- **Core trades per era** (entered in the era; BTC / ETH / basket): E1 33 / 33 / 31, E2 25 / 31 / 25, E3 35 / 37 / 45, HO 9 / 5 / 9.
- **Basket rebalancing turnover** (one way per day): E1 1.16 %, E2 0.89 %, E3 0.92 %, HO 0.82 %; at taker + slip (7.5 bp) that is
  22-32 bp of notional per year held, charged in the run on every basket position held through a 00:00 rebalance. The basket's
  entry and exit trade every constituent at the stream's per-coin cost (the same fraction of notional as one coin).
- **Books** (admissions entered from 2021-01-01; E1 / E2 / E3 / HO): the 3-slot non-BTC alt book (sector clause) 100 / 111 / 147 / 30
  (388 in all, of 1,854 non-BTC candidates); 10 slots 130 / 166 / 212 / 36; ex-ETH 108 / 110 / 145 / 25; EDGE20's 20-coin book 101 /
  97 / 144 / 31; the long-only non-BTC book (the hedged sleeve) 59 / 75 / 97 / 16.
- **Days**: IS 2,007 (E1 730, E2 547, E3 730), HO 180. Random three-coin cores: all 1,140 triples of the 20 stream coins.

## PS-1(d): null simulations of the registered rules on the real design

### MEC-BASKTR-SPAN-BN (the span)

Families per cell: shifted-core placebos (the core's daily P&L circularly shifted by >= 90 days, 1,000), independent stationary
bootstraps of the two series (20-day mean block, 1,000: real marginals and autocorrelation, zero cross-correlation), the 1,140
random three-coin cores, and planted worlds at core correlations 0, 0.3, 0.4, 0.5, 0.6 under two generators: (a) mixtures of
independent bootstraps (b z(core*) + sqrt(1 - b^2) z(alt*)) and (b) the real pair's centred paired stationary bootstrap shifted to b
(keeps the real joint lumpiness; the real value never left the function).

- The no-span families are tight: the pooled IS correlation's q95 is 0.038 (shift) / 0.036 (independent); eras 0.06-0.08; HO
  0.12-0.14. The "above the placebo q95" clauses are far below 0.5, so the 0.5 magnitude binds. The bare Fisher-z (iid) line falsely
  passes 4.6-6.7 % on these families (no material miscalibration at zero correlation).
- **Generator (a) understates the spread** (pooled q05-q95 at b = 0.5: 0.477-0.523) against (b) (0.418-0.624; E3 0.439-0.717,
  right-skewed: a few co-moving days dominate the real pair). Rates below use the worse generator.
- **Ideation rule** (every era corr > 0.5 and above the placebo q95; pooled R2 >= 0.25 above the no-span q95; contradicts iff pooled
  corr < 0.3): joint support at rho 0.3 is 0, contradiction at rho 0.5 is 0.0 (HO 0.1 %), HO clause at 0.3 0.5 %. But **E3's era
  clause alone passes 7.4 % of rho = 0.3 worlds** under generator (b).
- **Premise fix 1 (applied, disclosed):** every single clause must fire in <= 5 % of rho = 0.3 worlds (worse generator). E3's line
  rises to **0.517** (its rho 0.3 q95); the pooled R2 line to **0.180** (the rho 0.3 q95 squared; it does not bind under R2 >= 0.25).
  E1, E2 and HO stay at 0.5; the contradiction line stays at 0.3 (rho 0.5 worlds never fall below it). Registered lines: E1 0.5,
  E2 0.5, E3 0.517, HO 0.5, pooled R2 0.25 (line 0.180), contradiction 0.3.
- **Disclosed property, not fixed:** at the exact boundary (rho = 0.5 in every era) the fixed rule supports in 6.9 % of the worse
  generator's worlds (2.7 % of the better one's). The ideation specifies rho 0.3 as the no-claim world and rho 0.6 as the power world;
  a true 0.5 meets the claim's spirit, and at rho 0.4 support is below 0.01 %.
- **Spanning alpha (arm):** the bare Newey-West t of the OLS intercept falsely passes |t| > 1.96 in 4-14 % of alpha-removed paired
  bootstrap worlds (E3 14 %); the arm is read against calibrated t lines (the widest q05 / q95 over the paired, shifted and centred
  random-core families: IS -1.80 / +1.12; E3 -2.74 / +1.14).
- **Power** (fixed rule, the better generator, i.e. the conservative one): rho 0.6 supports IS 0.88 (era clause 0.90, pooled 0.98),
  **0.44 after DCHK22's haircut**; rho 0.5 0.03. HO clause at rho 0.6 0.96 -> **no IP-1 later read for MEC**.

### OVL-BASKTR-NI-BN (non-inferiority at the -0.20 Sharpe margin)

Families: centred paired stationary bootstrap (20-day mean), centred paired whole-block bootstrap (30 days), centred random
three-coin cores (their Sharpe minus the alt book's, minus the median). Widest centred quantiles: IS q05 -0.549 (random cores) /
q95 +0.608 (paired stationary); HO -1.417 / +0.870.

- **Premise fix 2 (applied, disclosed):** the "lower calibrated bound" read as the percentile bound (dsr + q05) falsely supports at the
  margin in 7.1 % of the paired stationary worlds (right-skewed noise). The registered bounds are the basic (pivotal) ones, LB = dsr -
  q95_widest and UB = dsr - q05_widest (supports iff LB > -0.20; contradicts iff UB < -0.20): each family <= 5 % by construction
  (IS 2.0-4.2 %). The bare Memmel iid bound is not worse here (0.4-3.4 %).
- **Power** at a true difference of 0 (the core as good as the alt book): IS 0.08 (family minimum; 0.11-0.14 on the bootstraps); at
  +0.2: 0.25. HO 0.02 / 0.09 -> **IP-1: OVL-BASKTR-NI-BN-L**.

### DIR-ALTLONG-TAIL-BN (the hedged long sleeve)

Families: centred whole-block bootstrap (30 days, both skews), the sleeve's 30-day blocks sign-flipped (centred), placebo sleeves
from side labels permuted within 30-day blocks (200, hedged, centred). Lines (widest): IS -0.364 / +0.350 (sign flips widest), HO
-0.494 / +0.507. Sizes <= 5 % per family and tail. The bare Memmel z is conservative here (<= 1.4 %). Power: at +0.4 Sharpe IS 0.58,
at +0.2 0.08; HO 0.34 / 0.10 -> **IP-1: DIR-ALTLONG-TAIL-BN-L**.

## Families and trial counts (ledger.family_of on origin's trials.yaml)

MEC-BASKTR-SPAN-BN: DESKAUD -> FORECAST (1,781); OVL-BASKTR-NI-BN: TRISK (EDGE20's label) -> TREND_OVERLAY (177); DIR-ALTLONG-TAIL-BN:
ws16_trend -> TREND (2,049); PROGRAM 14,140. D-BETATR-P descriptive (DESKAUD, no trial). tier3a_eligible false for every id.

## Caveats

- The alt book contains ETH, which is also a core leg (the ideation's "non-BTC" book); the ex-ETH book is a run arm.
- The book is three slots: 388 admissions in six years. Its daily P&L is lumpy, hence the paired generator and the random-core reading.
- bn1h is survivor-selected (3 of 23 universe-L perps absent); the basket is built from the 19 present alts.
- Costs: peg entry and taker exit as the stream; basket rebalancing at taker + slip; no funding.

## Mistakes (disclosed)

- Two interpreter calls outside the governor run wrapper while writing the code: one bare `python -c "print(1)"` probe and one bare
  `python3` with an empty heredoc. Neither read data or wrote files. Every other call ran under the governor.
- The first nulls run crashed on a singular HAC matrix (a random core with no trades in HO); the HAC helper now returns NaN when the
  regressor is constant.
