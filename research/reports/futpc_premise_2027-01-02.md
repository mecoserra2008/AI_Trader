# FUTPC premise (D-FUTPC-P), 2027-01-02

IDEATION-25 2027-01-02d (research/ideation/2027-01-02d_candidates.md, commit d9ee6dd), programme 5 FUTPC: section 6 items 6 (MEC-FUT-PCTSM) and 9 (DIR-FUT-PCTREND), section 7 row 7 (D-FUTPC-P), section 1 PS-1(d) / RB-1 rows. This premise ran before registration. It computed no PC-average or market-average coefficient of the real target in any IS / HO cell, no D, no random-frame coefficient on the real target, and no mean or Sharpe of the real factor book. Code: src/ai_trader/research/futpc/ (common, premise, run, later; run.py and later.py are frozen at this commit). Outputs: data/research/futpc/premise*.json, nulls.npz, book_nulls.npz. Every step ran under the governor (light slot, `--mb 800`, one thread). **15 / 15 checks pass.**

## RB-1 reproductions

| check | value | stored |
|---|---|---|
| V11U OFFICIAL IS Sharpe (2005-26H1) | 0.5663 | 0.566 |
| official stream sha16 | 1392e4c88ee00ff1 | 1392e4c88ee00ff1 |
| V11 net Sharpe 2010-26H1 | 0.3789 | 0.379 |
| V11 realised vol 2010-26H1 | 12.55 % | 12.6 % |
| V11HRP stored V11 stream, max abs diff | 0.0 | equal |
| weekly panel vs FUTHZ premise | 1,408 weeks, 1 clip | 1,408, 1 |

Family labels (ledger.family_of on origin's research/ledger/trials.yaml): V11U -> TREND (n_trials 2,049; PROGRAM 14,149), COMPA -> EXTERNAL, DESKAUD -> FORECAST. Both FUTPC ids take V11U. D-FUTPC-P takes DESKAUD.

## Construction (fixed here)

- **Panel.** futhz.common.weekly_panel (frozen): 46 official markets, W-FRI weeks, z = weekly log return / (the engine's daily vol in return units at the previous week end x sqrt 5). The 52-week sign regressor and the next-week target are exactly FUTHZ's. IS 860 target weeks (P1 469, P2 209, P3 182), HO 26.
- **Refits.** At every week end whose following week ends in a new month: 298 refits from 2002-01-25 to 2026-11-27, 198 in IS. The correlation matrix of z over the trailing 52 weeks (252 sessions) of live markets (finite z in at least 42 of the 52 weeks and in one of the last two). Median 43 live markets in IS; minimum 10 (2002). Top five eigenvectors.
- **Current-loadings statistic.** For every week w' from a refit to the next, the regressor is sign(sum over w'-51 .. w' of v_j' z) (the current portfolio's own past year) and the target is v_j' z_{w'+1} / s_j, where s_j is the sd of v_j' z over the refit window. A sign flip v -> -v leaves regressor x target unchanged (code check: max abs diff 0.0). Per-series OLS slopes with intercept. PCavg is the mean over the five slots. MKTavg is the mean over markets with at least 26 paired weeks in the cell (20 in HO). **D = PCavg - MKTavg.**
- **Factor-trend book.** V11's TS rule on each PC portfolio: the mean over the three speeds of the EWMAC of the cumulative vol-normalised return, applied through current loadings. EWM is linear, so the portfolio's EWMAC equals its loadings times the market EWMACs (code check 2.9e-13). Then V11's scaling: x10 / trailing mean |.| over 256 sessions, cap 20, renormalise, EWM 0.5, cap 20. The XS half is dropped. Equal risk per PC: F/10 x (0.20 / sqrt 5) / (PC daily vol over the 252 sessions to the refit x 16). Each market's notional is its z-exposure divided by its daily vol. The engine's per-side cost fractions apply, with both legs charged on roll days. A trailing 252-session vol scalar (at least 126 sessions, cap 4) targets 20 %.

## D-FUTPC-P: are the PCs stable enough to trend?

| | PC1 | PC2 | PC3 | PC4 | PC5 |
|---|---|---|---|---|---|
| month-to-month abs cosine, median (IS) | 0.992 | 0.987 | 0.943 | 0.920 | 0.938 |
| abs cosine, q10 | 0.959 | 0.911 | 0.731 | 0.753 | 0.728 |
| variance share, median (IS) | 0.237 | 0.154 | 0.070 | 0.064 | 0.077 |
| sign flips per refit under the largest-loading convention | 5.6 % | 7.6 % | 23.7 % | 18.2 % | 17.2 % |
| 52-week windows containing a flip | 35 % | 58 % | 92 % | 77 % | 82 % |
| turnover sum of abs weight change per refit (aligned) | 0.66 | 0.83 | 1.82 | 2.10 | 1.88 |

The five PCs hold a median 63 % of the correlation matrix's variance. The eigenvalue rank of the matched slots changes at 13.6 % of refits, and after the first such change the slots stay out of eigen order (95 % of refits). PC1 and PC2 are stable; PC3-5 rotate among themselves.

**Construction defect in the ideation's literal series, fixed before registration.** Under the stated convention (loadings held for the month, signs fixed by the largest loading), 52 % of refits flip at least one PC. The chained series' 52-week sign regressor agrees with the current-loadings regressor in only **65 %** of weeks (78 % with the chain sign-aligned to the previous month). Those flips would inject spurious reversal or trend into a chained TSMOM coefficient. The registered statistic therefore uses current loadings, which no sign flip can affect. The literal chain and the aligned chain are reported as arms.

## PS-1(d): null families and calibration

**MEC-FUT-PCTSM.** The line per cell is the widest q05 / q95 over six families:

1. random-rotation frames: Haar 5-frames in each refit's live market space, raw; D* = their PC average minus the real market average; 500 at the run;
2. variance-weighted random frames: five directions drawn from N(0, C_t), i.e. the market space's own eigenvalue spectrum, orthonormalised, raw; 500 at the run;
3. own-series shifts: every series' regressor circularly shifted by a common s >= 52 weeks; 500, fixed here;
4. sign-flip placebos: 13-week blocks, common across series; 500, fixed here;
5. the week-block stationary bootstrap of D: 13-week mean block, centred; 2,000 at the run.

Fixed-family IS lines: shift -0.030 / +0.032, flip -0.017 / +0.015. Shift-family lines by period: P1 -0.031 / +0.042, P2 -0.081 / +0.080, P3 -0.057 / +0.077, HO -0.28 / +0.25.

Calibration worlds replace the target panel by the real one circularly shifted by a common s >= 52 weeks, which keeps the cross-section and the vol path and removes own predictability. Each world gets its own 100 rotation draws, 100 variance-weighted draws and a 200-draw bootstrap.

| world (100 each) | registered rule: support / contradict | the ideation's single rotation-family rule |
|---|---|---|
| no trend | 0.00 / 0.00 | 0.00 / 0.01 |
| planted market-level trend (0.025 on each market's own 52-week sign; no factor structure) | 0.00 / 0.01 (median D -0.003) | 0.00 / 0.02 |

No miscalibration was found. The rule is registered as the ideation states it (pooled line plus two of three periods), with the widest line over the five families.

**Power** (planted factor trend: each PC's target gains c x its own regressor, on the shifted target; 60 worlds each):

| c (sd per week, per PC) | median D | rule | x 0.5 (DCHK22) | IS line alone | HO |
|---|---|---|---|---|---|
| 0.02 | 0.018 | 0.00 | 0.00 | 0.07 | 0.02 |
| 0.03 | 0.020 | 0.00 | 0.00 | 0.12 | 0.00 |
| 0.05 | 0.030 | 0.03 | 0.02 | 0.42 | 0.02 |

**The ideation's realistic power of 0.30 is not reproduced.** Random variance-weighted directions carry part of any trend in PC1 and PC2, and markets carry part of it too, so a planted c shows up as about 0.6 c in D. The two-of-three-period clause then removes most of the remaining power. The prior is left at 0.200. HO power is at most 0.02, so an IP-1 later read on calendar 2027 is registered (MEC-FUT-PCTSM-L).

**DIR-FUT-PCTREND.**
- **Families.** 300 random-rotation and 300 variance-weighted frame books through the same construction and costs, fixed here in book_nulls.npz; only their spreads were printed. The run adds the real book's centred stationary bootstrap (mean block 20 sessions, 2,000). Spreads about the family median, IS: rotation -0.35 / +0.32, variance-weighted -0.26 / +0.22. HO: rotation -2.2 / +2.1.
- **Held-out false rates** (100 books per family, each against the other draws and its own bootstrap): support 5 % / 0 %, contradict 6 % / 0 % (rotation / variance-weighted). The contradiction rate of 6 % is within binomial noise of 5 % and is disclosed.
- **Costs, from positions only** (no mean return printed): gross vol 20.5 %, turnover 89 x NAV a year in notional (low-vol markets carry large notionals), cost 2.0 % a year, Sharpe drag 0.10 at base and 0.20 at 2x, median vol scalar 0.80. Positions start on 2002-04-01.
- **Power** (normal approximation, IS Sharpe se 0.24 from a random book's bootstrap): 0.21 / 0.34 / 0.66 at a true Sharpe of +0.2 / +0.3 / +0.5 above the random families' median. HO: 0.07 / 0.08 / 0.10. An IP-1 later read is registered (DIR-FUT-PCTREND-L).

## Later reads (IP-1)

futpc.later.read is frozen here and refuses to run before 2028-01-15. It uses V11's 46 markets from the trendsr.forward producer's merged cache (v11hrp.later.setup_forward) and calendar 2027 (target weeks / sessions 2027-01-04 .. 12-31), with the lines recomputed on the window. The read is data-failed if the panel ends before 2027-12-24 or holds fewer than 40 window weeks.
- **MEC-FUT-PCTSM-L:** supports iff D > hi, contradicts iff D < lo. Families: 200 shift, 200 flip, 200 rotation, 200 variance-weighted, and a 1,000-draw week bootstrap.
- **DIR-FUT-PCTREND-L:** supports iff S > 0 and S > hi, contradicts iff S < lo. Families: 100 rotation books, 100 variance-weighted books, and a 2,000-draw bootstrap.

## Seen before registration (disclosed)

- The V11U, V11HRP, V11VT, FUTHZ and TRENDSR reports. In particular FUTHZ's pooled 52-week FE slope (IS +0.004, P3 -0.049), which is close to this programme's market average.
- The PC stability numbers above, the shift / flip families' quantiles, the calibration and power worlds' rates, and the random books' spreads. Their locations are stored but were not printed.
- The factor book's costs, turnover and gross vol, but not its mean.

## Mistake disclosed

One ungoverned interpreter call (a bare `python3` used to read a JSON file) was refused by the permission system before it ran. Nothing executed; the value was then read with grep.
