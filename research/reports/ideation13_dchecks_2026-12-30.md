# IDEATION-13 exact checks: parameter hindsight in the v1c trend sleeves, roll gaps, and seven premise checks (2026-12-30)

**Provenance.**
- Registered in **c2bb962** (block IDEATION13-D, `research/hypotheses_pending/IDEATION13_D.yaml`, appended byte for byte to `research/hypotheses.yaml`), before any check ran. Specs: IDEATION-13 2026-12-30b (855c262), section 7.
- Code: `src/ai_trader/research/ideation13/` (`common`, `v11param`, `dchecks`, `record_d`). Frozen modules (trendsr engine / data, v11u.fastv11, v11u.book, v1ch, bookv1, bookx, stress, trend_spec, tailx, fcap) are imported, never edited.
- Machine outputs in `data/research/ideation13/` (21 MB, git-ignored): one `<D-id>.json` per check, `v11grid.parquet` (96 daily V11 streams), `v11_official.npz`, `opt_manifest.jsonl`, and `ledger_root/` (origin's registry, results and trials.yaml, so that `ledger.n_trials` reads origin, not the stale working tree).
- 13 result rows (`pooled`, verdict `inconclusive` as the D-id placeholder; the outcome is `metrics.result / premise / rate / fix_class`). Three diary entries.
- Every job ran under the governor (light slot, 1 thread, name ideation13chk; `--mb 800`, `--mb 1200` for D-V11-PARAM). D-V11-PARAM finished at 02:07 UTC (367 s), so nothing is left unrun. No download, nothing written to `data/lake`, no config / crates / engine / bookv1 / desk change, no process touched. The option folders were opened read-only by D-OPT-HASH only.

## Plain-language summary

1. **V11's parameters carry about 0.10 Sharpe of hindsight.** In its declared 96-configuration neighbourhood the official V11 (IS 0.566) ranks 7th. The median neighbour earns 0.466 and the equal-weight ensemble 0.475. Almost all of the gap comes from the lookback: x1 is a local peak (x0.75 gives 0.46, x1.25 gives 0.43). The gates, the buffer and the fill timing each move it by less than 0.02. CSCV PBO is 0.43. Re-selecting the best configuration each year never picks the official and does worse than simply keeping it (−0.054 over 2010-2026H1). So there is no case for a re-selection overlay.
2. **Spec A shows no measurable parameter hindsight**, once the comparison is like for like (see the mistake below). On the 8 coins its neighbours were run on, zoo_ew sits mid-neighbourhood: rank 5 of 7, haircut −0.06 (it is slightly worse than its neighbours, so there is nothing to remove).
3. **The de-biased v1c / v1c' expectation moves from 0.98 to 0.90** (80 % 0.35-1.46). Fc / FcP / Fb predictive odds: 0.35 success / 0.60 inconclusive / 0.05 contradicts, against 0.36 / 0.60 / 0.04 before. Judge the 2027-06-26 reads against about 0.9, and the V11 sleeve against about 0.47.
4. **Roll gaps are not a sleeve-level problem.** 10.5 % of expected roll windows have no accepted roll. The V11 P&L on those windows' strongest-gap sessions is +1.1 % of the sleeve's IS P&L. Brent is the one market where it matters (+0.96 % of NAV against its own +2.2 %).
5. **Premise checks.** TAILX's 60-day window keeps 57 % of the trait (confirmed). FUTPANEL's list holds (18 of 19 spreads). allperp is point in time. Four premises moved or failed:
   - The **TradFi 1h panel is too young for an April-June IS**: 242 of 317 symbols listed after June, and only 50 have 600 valid bars in both segments (**wrong**).
   - Deribit's `perp_funding_8h` is an hourly rolling figure, not settlements (**moved**).
   - yfinance OHLC fails for 18 of 47 futures markets (**moved**: 29 remain for the range forecast).
   - A 3-month CRYTRAIT HO half cannot hold 30 weekend days.

## 1. Exact-check table

| id | result | premise | key finding |
|---|---|---|---|
| D-V11-PARAM | descriptive | | official 0.566, rank 7 / 96 (94th pct); neighbour median 0.466, ensemble 0.475 → **h_F 0.100** (ensemble 0.092, walk-forward 0.054); PBO 0.43; DSR 0.87 (TREND N 2,034) / 0.97 (ONC N_eff 16) / 0.82 (PROGRAM 13,795); WF − official −0.054 (se 0.056) |
| D-SPECA-PCTL | descriptive | | registered 23-coin h_C −0.68 is **invalid** (neighbours exist on 8 coins only); like for like (post hoc): rank 5 / 7, h_C −0.06 (8 coins), +0.07 (4 v1c coins); WF in neighbourhood ties zoo_ew (+0.003 R) |
| D-FUT-ROLL | descriptive, fix_class user-decision (by rule) | confirmed | 495 / 4,706 IS windows missed; P&L on missed candidates +1.1 % of sleeve IS P&L (windows +0.2 %); no missed candidate z > 2; rule fires for 6M, 6N, ETH (near-zero own P&L) and BRN (real) |
| D-V1C-DEBIAS3 | descriptive | | **S_d3 0.90** (80 % 0.35-1.46); parameters −0.086 (9 % of S_d2); restated 1.40 → 0.91; predictive Fc 0.35 / 0.60 / 0.05; DSR of S_d3 0.80 (TREND) / 0.75 (PROGRAM) |
| D-TF-1H-QA | descriptive | **wrong** | clean (0 duplicates, 0 inconsistent, filler 2.7 % of bars) but 50 / 317 symbols with ≥ 600 valid bars in IS and HO; IS median 0 bars; 293 have ≥ 600 HO bars; lake carries 31 |
| D-TAILX-W60 | descriptive | confirmed | exact rebuild; 60-day window IS +0.0324 (t 2.54) vs 180-day +0.0571 (ratio 0.57); HO +0.0772 vs +0.0770 |
| D-DBT-FUND-QA | descriptive | **moved** | 8h series = rolling 8h figure each hour, equal to the 1h sum only approximately (corr 0.9989; exact on 2.5 %); 2 missing hours in 66,453; pin rule marks 0; 1h bars end 2026-10-10; no OI |
| D-FUTRV-LIST | descriptive | confirmed | 18 / 19 spreads ≥ 2,520 IS overlap sessions; ES / RTY 2,259 |
| D-FUT-OHLC | descriptive | **moved** | 18 / 47 dropped (inconsistent bars in metals, grains, softs, livestock; h = l in 6M, NIY, PA, PL, SI); 29 remain (< 35) |
| D-ALLPERP-PIT | descriptive | confirmed | 674 / 680 first kline on listing day; 285 / 285 closed perps end within 1 day; no gaps or filler; 424 coins (99 closed) eligible in both IS halves; **0 in HO halves** (≈ 26 weekend days per 3-month half < 30) |
| D-OPT-HASH | match | | 1,793 files, 710.2 MB; stat identical before / after; manifest sha256 `ceeae4011563fd69dfea386f7e6ba6251401a1490f4ef008522abeb4abab524a` |
| D-V1C-LKCAL | descriptive | | forward 60-day vol / 10 %: crypto 1.06 (26 % of IS days outside [0.7, 1.4]; L at cap 9 %), FUT 1.07 (14 %), book 1.07 (6 %), v1c 1.02 (4 %): not gross |
| D-V11-CAP | descriptive | | > 1 % of yfinance ADV on 30 % (USD 100m) / 60 % (USD 1bn) of IS market-days, dominated by the displayed-contract volume artefact; ES, CL, NG < 0.5 % at USD 1bn (p95) |

## 2. D-V11-PARAM: V11's parameter neighbourhood

**Reconciliation.** One `fastv11.precompute` per lookback multiplier. The simulation is a line-by-line copy of `fastv11.simulate` that honours `use_gvol`, `use_buffer` and `exec_mode` (fastv11 hard-codes all three). It reproduces V11_trendonly to 0.0 on 5,677 days, and the trendsr engine to 0.0 on lb 0.5, exec close, no buffer, and no gvol + no gdd.

| | IS 2005-01 .. 2026-06 | HO 2026-07 .. 12-22 |
|---|---|---|
| official | 0.566 (rank 7 / 96, 94th percentile) | 0.759 (76th percentile) |
| neighbour median (95) | 0.466 | 0.500 |
| equal-weight ensemble (96) | 0.475 | 0.475 |
| grid 5 / 25 / 75 / 95 % | 0.27 / 0.43 / 0.53 / 0.57 | |

**Where the gap comes from** (IS Sharpe, one switch away from the official):

| switch | value |
|---|---|
| lb 0.5 / 0.75 / 1.25 / 1.5 / 2 | 0.29 / 0.46 / 0.43 / 0.54 / 0.51 |
| no gvol / no gdd / no buffer / next-close fill | 0.565 / 0.585 / 0.568 / 0.550 |

The gates, buffer and fill timing are nearly free choices. The lookback is not: x1 sits on a spike between two weaker neighbours, which is the signature of a lookback picked in-sample. TRENDSR-2a saw the same thing for V0.

**Overfitting statistics.**
- CSCV PBO (16 blocks, 12,870 splits) is 0.43, close to WS16-11's 0.42 for spec A.
- ONC clusters the 96 configurations into 16 (mean off-diagonal correlation 0.92).
- DSR with V[SR] = 0.0090 across the grid: 0.97 at N_eff 16, 0.94 at N 96, 0.87 at ledger TREND N 2,034, 0.82 at PROGRAM N 13,795.

**Walk-forward re-selection** (expanding, yearly from 2010):
- It never picks the official. From 2015 it mostly holds lb1 without the drawdown gate.
- 2010-2026H1: 0.325, against 0.379 for the official (difference −0.054, bootstrap se 0.056, correlation 0.97).
- The ≥ 0.15 bar for a later re-selection overlay is not met.

**Decay.**
- Rolling 3-year Sharpe slope: −0.35 per decade for the official (NW t −1.67), −0.29 for the grid median (t −1.13).
- The official's lead over the grid median shrank from about 0.25-0.45 (2013-2020) to about −0.1 (2023-2025).

**Haircut.** h_F = 0.100 (primary, official minus the 95-neighbour median). Arms: 0.092 (ensemble), 0.054 (walk-forward).

## 3. D-SPECA-PCTL: spec A's neighbourhood, and the coverage mistake

The registration compared zoo_ew with its six stored neighbours on all 23 WS16 coins and on the six v1c coins. **The stored perturbed variants (256 of 298) were simulated on 8 coins only**: ADA, AVAX, BTC, DOGE, ETH, LINK, SOL, XRP. Only zoo_ew and 41 base variants cover all 23. So the registered numbers compare zoo_ew's 23-coin trades with the neighbours' 8-coin trades:
- rank 7 / 7, IS mean R 0.331 vs 0.557;
- h_C −0.68;
- the six-coin set has the same problem (ENA and SUI exist only for zoo_ew).

They are recorded as registered, and they are void. Under the registered floor they give h_C = max(−0.68, 0) = 0 anyway.

**Like-for-like arms** (post hoc, disclosed), net R per closed trade, exec base, funding not charged:

| coin set | zoo_ew IS mean R | neighbour median | rank / 7 | h_C | Sharpe rank / 7 | HO mean R (zoo / nbr median) |
|---|---|---|---|---|---|---|
| 8 common coins | 0.527 (772 trades) | 0.557 | 5 | −0.06 | 6 | 0.746 / 0.533 |
| 4 common v1c coins | 0.877 (384) | 0.815 | 3 | +0.07 | 3 | 1.372 / 0.910 |

- **Walk-forward re-selection, 8 coins.**
  - Inside the neighbourhood it picks `stop_k@0.8` five years out of six and ties zoo_ew: +0.003 R IS (95 % −0.07 .. +0.09), +0.02 R HO.
  - Over all 298 variants it loses: −0.13 R IS, −0.33 R HO (95 % −0.66 .. −0.04).
- **Reading.** zoo_ew is an ordinary member of its neighbourhood, and the frozen choice beats re-selection. Spec A's parameters carry no measurable hindsight. The crypto haircut stays at 0, and V1CH's coin correction remains the crypto sleeve's only de-biasing term.

## 4. D-FUT-ROLL

Tier-F markets; expected roll windows from trendsr.data's contract cycle; accepted rolls from `roll_frame('cal')`.

**Counts.**
- 4,847 windows from 2005, of which 4,706 are in IS; 4,334 accepted, 513 missed (495 in IS).
- No window has two flags.
- **No missed window has a candidate |gap| / sigma above 2.** So the detector never declined a gap its own rule should take. The misses are windows where yfinance's switch left no visible gap and no volume jump.

**P&L on missed windows** (V11 official per-market P&L in NAV fractions):
- on the strongest-gap session of each missed window: +1.12 % of the sleeve's IS P&L;
- over every session of missed windows: +0.24 %.
- **Premise confirmed**: no sleeve-level roll artefact.

**Most misses by market:** NIY 58 of 88, 6M 47 of 88, BRN 47 of 233, NG 37, CL 35, RB 31, BTC 28, ETH 28, PA 27.

**The per-market rule** (> 20 % of own IS P&L with ≥ 3 misses) fires for 6M, 6N, BRN and ETH:
- 6M, 6N and ETH are ratio artefacts. Their own IS P&L is −0.26 %, −0.86 % and +0.16 % of NAV.
- **BRN is real**: +0.96 % of NAV on missed candidates against its own +2.2 %.
- By rule a roll fix is a user decision (fix_class user-decision). On the numbers, it would change one market's history, not the sleeve's.

## 5. D-V1C-DEBIAS3: the de-biased expectation

**Method.**
- V1CH's analog (frozen `bookv1.spec.compose`), with V11U's PIT-LIQ50 FUT stream shifted by `dsr_shift` so that its 2005-2026H1 Sharpe falls by h_F = 0.100. Coins are unchanged (h_C = 0).
- Reconciled: the unadjusted analog equals V11U's `LIQ6-H|PIT-LIQ50` book and S_d2 to 0.0.

| quantity | value |
|---|---|
| S_off (official v1cP IS 2022-01 .. 2026-06) | 1.379 |
| V11U S_d2 (coins + market list) | 0.982 |
| Delta_param_F (book) / Delta_param_C / interaction | 0.086 / 0 / 0 |
| **S_d3** | **0.896** (80 % 0.35-1.46; 90 % 0.19-1.62) |
| parameter share of S_d2 | 9 % |
| restated for the 1.40 (v1c IS from 2021) | 0.91 |
| arms: ensemble / walk-forward FUT haircut | 0.90 / 0.94 |
| arms: crypto six / Sharpe / walk-forward / 8 common / 4 common coins | 0.90 (all floored at 0) |
| arm 'signed' (uses the void 23-coin h_C) | 1.11 (void) |

**Forward odds** (V11U's code path, 20,000 × 182 days; P success / inconclusive / contradicts):

| scenario | Fc | Fb | FcP |
|---|---|---|---|
| S_d2 0.98 | 0.36 / 0.60 / 0.04 | same | same |
| **S_d3 0.90** | 0.34 / 0.62 / 0.04 | same | same |
| S_d3 p10 / p90 | 0.19 / 0.71 / 0.10; 0.52 / 0.46 / 0.02 | same | same |
| **predictive at S_d3** | **0.35 / 0.60 / 0.05** | 0.35 / 0.60 / 0.05 | 0.35 / 0.60 / 0.05 |

**DSR.** N comes only from `ledger.n_trials`, on origin's files: TREND 2,034, PROGRAM 13,795. V[SR] = 0.0216, the variance of IS book Sharpe across the 96 FUT parameter streams composed into the LIQ6-H analog.

| | TREND N 2,034 | PROGRAM N 13,795 |
|---|---|---|
| official v1cP | 0.97 | 0.96 |
| S_d3 | 0.80 | 0.75 |

**A caveat on the book window.** Over 2022-2026H1 alone, the 96 FUT configurations' book analogs have a median IS Sharpe of 0.68, above the official's 0.66. In that window, neighbour configurations did as well as V11. The registered method transfers the 2005-2026 sleeve haircut (the more stable measure, as V11U argued) rather than the book-window rank. A haircut taken from the book window alone would be about 0.

## 6. Premise checks

**D-TF-1H-QA: wrong. This changes TFTRAIT's design.**
- Data quality is good: 884,706 bars, 0 duplicates, 0 inconsistent bars, 2-5 missing hours per symbol. Flat filler runs (≥ 3 bars, o = h = l = c, v = 0) cover 2.7 % of bars on 253 symbols; the worst is VRTXSTOCKUSDT with 618.
- The panel is young. First bars by month: April 14, May 26, June 35, July 85, August 61, September 33, October 38, November 25. The median symbol has **0** IS bars, and only 50 (42 stocks, 7 ETFs) have ≥ 600 valid bars in both IS and HO. 293 have ≥ 600 HO bars.
- REP-TAILX-TF's IS (05-31 .. 06-28, "about 1,250 symbol-origins") cannot exist at that size. REP-VOV-TF's and TRT-TFGAP's April-June halves are the same.
- The lake carries 31 of the 317 at 1h.

**D-TAILX-W60: confirmed.**
- The 180-day table and the H-TAILX-1 gains are rebuilt exactly.
- 60-day window on the same 4,712 coin-origins: IS +0.0324 (t 2.54), HO +0.0772 (t 2.06); ratio 0.57 ≥ 0.5.
- On its own origins: +0.036 / +0.083.

**D-DBT-FUND-QA: moved.**
- Both series are hourly (66,453 rows each, 2019-06-01 .. 2026-12-29, 2 missing hours).
- `perp_funding_8h` is an hourly rolling 8h figure. It tracks the sum of the previous eight 1h prints (correlation 0.9989, median |diff| 7.6e-8 against a median level 2.6e-5) but matches to 1e-12 on only 2.5 % of rows. So the registered identity fails.
- DBTFUND should build its 8h values from the 1h prints.
- Other facts: the FCAP pin rule marks nothing (Deribit has no clamp pin); annualised mean about 7 % for BTC; Deribit 1h price bars end 2026-10-10; no OI. HO 8h origins: about 540 per coin.

**D-FUTRV-LIST: confirmed.** 18 of 19 spreads have ≥ 2,520 overlapping IS sessions; ES / RTY has 2,259. One-leg roll days and 20-day windows crossing a roll are counted per spread in the JSON. No ratio statistic was computed.

**D-FUT-OHLC: moved.** These 18 markets fail the pre-set rule (IS inconsistent > 1 % or degenerate > 5 %):
- 6M, BRN, GC, GF, HE, HG, KC, LE, NIY, PA, PL, SI, ZC, ZL, ZM, ZS, ZT, ZW.
- Worst: KC inconsistent 13 %; PA, NIY, PL and 6M have h = l on 54-69 % of sessions.
- 29 markets remain, below the 35 the premise asked for. OSA-FUTVOL-RANGE must be registered on 29 markets, with its power restated.

**D-ALLPERP-PIT: confirmed.**
- 674 of 680 post-start listings begin on the listing day (6 later, none earlier).
- All 285 closed perps with an end time stop within a day of it.
- No gaps, duplicates or filler bars.
- 424 coins (99 closed) are eligible in both IS halves.
- **No coin is eligible in the HO halves**: a July-September half holds about 26 weekend days, below the spec's 30. TRT-WKND-COIN's HO floor must be lowered (for example to 20) before registration.

## 7. Notes

**D-OPT-HASH.** Every file under options (146), options_eth (27), deribit_ticks (1,538) and tardis_deribit (82) was hashed read-only:
- 1,793 files, 710,226,459 bytes;
- (size, mtime) identical before and after;
- manifest sha256 `ceeae4011563fd69dfea386f7e6ba6251401a1490f4ef008522abeb4abab524a`.

The manifest stays in `data/research/ideation13/`; its paths are folder-relative file names only. It is ready to verify the off-disk copy (data gap 6) once HF_TOKEN exists.

**D-V1C-LKCAL.** Forward 60-day realised vol over the 10 % target:
- the crypto normaliser runs close to target (median 1.06) but is noisy: 26 % of IS days fall outside [0.7, 1.4], and it sits at its cap of 4 on 9 % of days;
- the book itself is well calibrated (v1c median 1.02, 4 % outside).

A note only.

**D-V11-CAP.**
- At USD 1bn, V11 positions exceed 1 % of yfinance ADV on 60 % of IS market-days (30 % at USD 100m). Even without V11U's ten flagged artefact markets, the share is still 51 %.
- yfinance `=F` volume is the displayed contract's, so for metals, FX and thin contracts the ratio is meaningless (6M, PL and PA have p95 of 300-800 times ADV).
- For the liquid core it is tiny: ES, CL and NG stay below 0.5 % of ADV at USD 1bn.
- A capacity note for the server package needs CFTC open interest or exchange volume.

## 8. Mistakes and fixes

- **D-SPECA-PCTL's registered coin sets were not like for like.** The registration did not know that the 256 perturbed WS16 variants cover 8 coins. The registered numbers are recorded and declared void, and 8-coin and 4-coin arms were added post hoc and disclosed. The outcome for DEBIAS3 is unchanged (h_C floored at 0 under every valid reading).
- **Run fixes (no effect on any number).**
  - `d_dbt_fund_qa` referenced a key before it was set (re-run).
  - The first `d_speca_pctl` run hit the 800 MB cap reading all WS16 columns; it was rerun with a column projection.
  - A minimum of 30 trades per variant in the walk-forward pick was not in the registration and emptied the 2021 pool. It was removed to match the registered rule.
- **A rule that fires on a ratio artefact.** D-FUT-ROLL's per-market rule divides by the market's own IS P&L, so markets with near-zero P&L (6M, 6N, ETH) trip it. A later version should require an absolute floor (for example |P&L| ≥ 0.25 % of NAV).
- **Spec premises found wrong by the checks.** The TradFi IS length, Deribit's 8h series and the weekend-day floor came from the ideation's pilot counts, which never looked at per-symbol start dates, the 8h series' cadence, or days per half.

## 9. Desk / user decisions (none applied)

1. **Expectation (desk / user).** Judge H-BOOKV1-Fc / FcP / Fb on 2027-06-26 against **S_d3 ≈ 0.9** (80 % 0.35-1.46; predictive 0.35 / 0.60 / 0.05), and the V11 sleeve reads against about **0.47** (official 0.57 minus h_F 0.10).
2. **No V11 re-selection overlay** (walk-forward loses). V11 stays frozen.
3. **Roll fix (user).** Only Brent shows a material missed-roll share. A new TRENDSR version is not needed for the sleeve; a Brent-only check is optional.
4. **TFTRAIT (desk, before or at registration):** the April-June IS is not available for most of the panel. Options:
   - restrict IS to the 50 symbols with history;
   - move the split inside the post-cutoff period (both segments clean, as REP-SWEEP-TF's Part A / B);
   - or wait for more data (data gap 2).
5. **DBTFUND (desk):** use 8h sums of the 1h prints.
6. **FUTPANEL (desk):** OSA-FUTVOL-RANGE on the 29 markets that pass D-FUT-OHLC, with power restated (the 0.20 cap only if HO power ≥ 0.5).
7. **CRYTRAIT (desk):** lower TRT-WKND-COIN's HO weekend-day floor before registration.
8. **Capacity (user):** a FUT capacity note needs CFTC OI or exchange volume; yfinance volume cannot answer it.
9. **Option backup (user):** the manifest is ready for the HF copy (data gap 6, pending HF_TOKEN).
