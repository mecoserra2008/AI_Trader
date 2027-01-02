# HLAUD premise (D-HLAUD-P), 2027-01-02

IDEATION-27 (research/ideation/2027-01-02f_candidates.md, commit 9f38253), programme 2: section 6 item 1 (AUD-BIAS-HALFLIFE), section 7 row 3 (D-HLAUD-P), and the section 1 PS-1(d) and RB-1 rows. The premise ran before registration. It computed no statistic of AUD-BIAS-HALFLIFE on the real streams: no real loss and no real pairing of forecasts with targets. The walk-forward slope was fitted with targets set to zero, only to count which origins are scored. Code: src/ai_trader/research/hlaud/ (common, premise, run, later). Outputs: data/research/hlaud/premise*.json. Tests: tests/test_hlaud.py (8 offline tests pass). Result: **17 of 17 checks pass, after eight fixes disclosed below.** D-RELEV-HALFLIFE is not part of HLAUD: the spec lists it under "(actors)" in section 7 and puts it in the idle-slot row of section 8.

## RB-1 reproductions (all exact)

- **BOOKX streams.** bookx/streams.parquet has sha16 54d7badbf0b34857. It holds 322 streams after BKTIER's U' drop (PORT|ext_carry).
- **Date units.** The file stores `datetime64[us]`. Every index is converted to ns before any comparison. The daily grid runs contiguously from 1996-06-28 to 2026-12-22 (11,135 rows).
- **biases.v1 EW weights and posterior**, taken from the live state.json (as_of 2027-01-02T15:06Z). Each rule was reproduced twice: once with research/biases.py's own functions (result_items + posterior) and once with an independent re-implementation of w = segment weight x 0.5^(age / half-life). Both match state.json to 7e-16.
  - Slow rule R-ANA-1 (half-life 180 d): mu 1.0375, sd 0.6670, n_eff 1.2475.
  - Fast rule R-EXE-1 (half-life 60 d): mu 1.8748, sd 0.4578, n_eff 3.7710.
- **The ledger today.** 290 targets: 223 with a 180-day half-life and 67 with 60 days. The fast areas are EXE, EXEC, FLD, FLOW, KFD, MD, MINE, MM, MMR, MS, OBG, SIM, SP and WS05. One target is drifting (R-PX-4). The hourly loop's files were read only; its script was never run.
- **ROBTIME's feed.** futtail/weekly_market_sleeve.parquet has sha16 a5b395f81075b5e5 (1,144 Mondays x 46 markets). It was rebuilt from V11's frozen engine with max abs difference 0.0. V11U reproduces at 0.566309 with sha16 1392e4c88ee00ff1. The engine's weekly live flags were saved for panel 2.
- **Bybit-only stream.** Its sha256 matches BYSTREAM's premise.
- **Point in time.** Changing every row after the 2015-06-30 origin leaves that origin's forecasts and eligibility unchanged.

## Counts (eligibility only)

- **Panel 1 (BOOKX), the primary.** Burn-in origins run from 1999-06. The IS window has 255 month-end origins (2005-01 .. 2026-03), all scored (k is defined from 2005-01), giving 34,519 stream-origin pairs. Streams per origin range from 23 (2005) to about 290 (2026). Pairs come mostly from COTX (about 13k), TRENDSR-FUT (about 10k) and XTA-ETF (about 9k). The HO window has 3 origins and 753 pairs; its last window is cut at 2026-12-22 (83 days). The ledger's two-speed arm gives 95 streams the fast half-life (intraday bars or market making).
- **Panel 2 (V11 sleeves).** 219 IS origins from 2008, with 8,741 pairs. HO has 135 pairs.
- **Panel 3 (Bybit-only, coin x side).** 1,257 IS pairs and 405 HO pairs. The stream starts in 2024-07, so units enter after 180 days instead of 3 years.

## PS-1(d): what the null simulations found, and the fixes (all made before registration)

Each world reruns the whole design: forecasts, walk-forward k, losses, and the run-time families. The run-time families are F2, a circular block bootstrap of origins (6-origin blocks, centred), and F3, an equal-accuracy pair swap (3-origin blocks, covering the 90-day overlap). Panel 1 used 80 no-information worlds, 20 worlds shuffled as the spec wrote them, and 40 planted worlds each at constant tau 0.25 and 0.5 and at AR(1) 60-day tau 0.5 and 1.0.

1. **Fixes 1-5 and 8: the design as written blew up numerically.** In the no-information worlds the mean loss reached about 1e18. There were two causes:
   - Sparse streams (weekly, monthly, trade-booked) have 90-day windows with almost no bookings, where the target's sd is near 0 and |Sharpe| reaches about 1e9.
   - In quiet spells the 63-day EW vol goes to about 0, so f_inf = full mean / EW vol explodes.

   The fixes:
   1. A target needs at least min(10, 60 % of the window's rows) non-zero bookings (BKTIER's pseudo-holdout count).
   2. Targets are winsorised at +-10 annualised Sharpe.
   3. The EW vol is floored at 0.5 x the unit's expanding sd.
   4. The no-information shuffle demeans bookings only, so zero days stay zero.
   5. Forecasts are capped at +-10 in annualised-Sharpe units.
   8. Planted means go on booking days only, so that tau -> 0 is exactly the no-information world.
   7. Panel 3 is too sparse for 10 closes per window, so it needs 3.

   After these fixes every loss is of order 5.
2. **Fix 6: the spec's "equal-accuracy" worlds are not equal-loss.** The spec's 63-day block shuffle without demeaning keeps each stream's constant mean, so it is a planted-constant world: mean dL +0.173 (sd 0.024). Even the demeaned shuffle, where nothing persists, gives **dL = +0.0538 (sd 0.0122)**, with L_inf lowest and L_180 > L_inf in every world. When performance is pure noise, full memory still has the lower loss, because forgetting only adds noise. So a no-information world is not a null for this claim: there the claim is true in loss terms, and the decision it feeds (lengthen the memory) is the right one. As a result:
   - the bare DM t rejects in 100 % of no-information worlds;
   - a first attempt to centre the lines at +0.054 made the rule call "contradicts" in 100 % of planted-constant tau 0.25 worlds, which is wrong.

   **The registered fix.** The lines stay zero-centred. The equal-accuracy null is the pair swap (the lesson's "equal-accuracy-pair null") with the block bootstrap and the F1 spreads. False rates are read on the **equal-loss world**, planted-constant tau 0.25, where the mean dL is -0.0022 (about 0, at a twenty-fifth of the noise margin). A support therefore means "180-day memory has a higher next-quarter loss than full memory". It does not, on its own, mean "stream performance persists". The noise margin +0.054 is reported beside dL as a descriptive reference.

### Registered rule (quantiles q05 / q95; q025 / q975 are reported as an arm)

- **Lines.** lo and hi are the widest of three centred families:
  - F1, the registered fixed spreads: no-information -0.0207 / +0.0197; spec shuffle, centred, -0.0460 / +0.0292;
  - F2 at run time;
  - F3 at run time.
- **Verdict.** Supports iff dL > hi and G = L_60 - L_180 > 0. Contradicts iff dL < lo.

| world (40 each; panel 1) | mean dL | support | contradict |
|---|---|---|---|
| equal-loss (planted constant tau 0.25) | -0.0022 | **0.000** | **0.000** |
| no-information (held-out half) | +0.054 | 0.875 (correct direction: full memory is the better forecast) | 0.000 |
| planted constant tau 0.5 | +0.082 | 1.000 | 0.000 |
| planted AR(1), 60-day half-life, tau 0.5 | +0.037 | 0.000 | 0.000 |
| planted AR(1), 60-day half-life, tau 1.0 | -0.013 | 0.000 | 0.000 |

G < 0 (60 days beats 180 days) in 100 % of the AR worlds, and G > 0 in 80-100 % of the long-memory worlds.

**The contradiction side has no power.** Even a strong 60-day drift (tau 1.0) gives dL of only -0.013 against lo about -0.046. A contradiction verdict is therefore close to unreachable on this panel. A null means "no evidence that forgetting helps", not "forgetting is right".

### Power (x 0.5, DCHK22)

- **IS.** 0.50 at a planted constant tau 0.5, 0.44 in no-information worlds, 0.00 at tau 0.25 (equal loss by construction). The contradiction side is 0.00 against 60-day AR drift. The ideation estimated 0.23.
- **HO.** 3 origins: effectively no power.
- **Later read on panel 2** (9 origins x 46 markets, proxy window 2025-01 .. 09, 40 worlds each). Power 0.00 at tau 0.5 and tau 1.0; held-out false support 0.00. The later read AUD-BIAS-HALFLIFE-L is registered under IP-1 (HO power < 0.5) with this power disclosed. It is passive, on the trendsr.forward cache.

## Biases that the design carries (disclosed)

- **Hindsight.** Every BOOKX family was designed in 2026-11/12, after every window. That biases toward full memory, because a stream designed to look good over 2005-26 looks stable by construction. Panels 2 and 3 are the checks, and both are weaker.
- **Loss pooling.** The loss pools stream-origins equally, so 2012-26 (about 180-290 streams per origin) dominates 2005-09 (23-81).
- **Units.** Streams are kept in their producers' units. Log returns cannot be taken of R units, and every forecast is a ratio, so it is scale-free.

## Family

ledger.family_of('DESKAUD') on origin's trials.yaml gives FORECAST. The prior is 0.30 (audit cap); tier3a is false.
