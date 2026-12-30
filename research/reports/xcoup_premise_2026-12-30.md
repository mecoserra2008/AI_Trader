# XCOUP + CRYSTATE premise D-XCOUP-P (IDEATION-19 2026-12-30h programmes 1 and 5, charter v4)

**Status.** Premise only, committed alone before registration. No statistic of a target was computed: no BTC or ETH outcome on a futures shock day was counted, and no QQQ outcome on a BTC up-stress day was split by correlation state. Code `src/ai_trader/research/xcoup/` (common, data, stats, premise, run, later) and `src/ai_trader/research/crystate/run.py`, frozen at this commit. Tests: `tests/test_xcoup.py` and `tests/test_crystate.py` (16, offline, pass). Outputs: `data/research/xcoup/premise*.json` (44 KB). Every job ran under the governor (light slot, `--mb 600`, 1 thread). **13 / 13 checks pass**; premise.json holds 12 input sha256 pins and 40 function pins.

**Timing (disclosed).** The ideation scheduled both programmes to start after 2027-01-01 02:00 UTC, once the BiG360 scanner window had closed. The desk asked for them now, so they run on 2026-12-30 and must end by 20:15 UTC, before the scanner starts at 20:30.

**Ids.** XCOUP has MEC-RATESHOCK-CRY (primary), MEC-DXYSHOCK-CRY and MEC-GOLDSTRESS-CRY, all mechanical. CRYSTATE has MEC-CRYEQ-UPSTATE (primary, mechanical). D-XCOUP-P (this premise, descriptive) serves both programmes, as the ideation specifies. Family DESKAUD (CRYUP's label), which `ledger.family_of` maps to FORECAST.

## 1. RB-1 reproductions (all exact)

| comparator | expected | reproduced |
|---|---|---|
| Ideation pilot conditioner counts, 2018-20 / 2021-22 / 2023-25H1 / GAP / HO. ZT_F <= -1.5 sd (2y yield up) | 27 / 42 / 34 / 18 / 8 | 27 / 42 / 34 / 18 / 8 |
| ZT_F >= +1.5; ZN_F <= -1.5; TLT <= -1.5 | 51 / 25 / 36 / 14 / 5; 47 / 43 / 43 / 15 / 7; 51 / 37 / 44 / 14 / 10 | identical |
| DX-Y >= +1.5; DX-Y <= -1.5; UUP >= +1.5 | 49 / 49 / 34 / 16 / 10; 55 / 33 / 42 / 14 / 10; 63 / 54 / 37 / 13 / 10 | identical |
| GC_F <= -1.5; GC_F >= +1.5 | 50 / 33 / 40 / 15 / 12; 52 / 32 / 48 / 17 / 8 | identical (two-sided 102 / 65 / 88 / 32 / 20) |
| Pilot state counts: BTC up-stress days in the high / low state (trailing 60-row BTC-QQQ correlation >= 0.2) | 22 / 31, 30 / 3, 38 / 22, 14 / 0, 8 / 2 | identical |
| Down-stress days in the high state; high-state share of QQQ days | 19 / 43 / 19 / 22 / 10; 0.35 / 0.92 / 0.69 / 0.94 / 0.94 | identical |
| CRYUP's MEC-CRYEQ-UP cells from frozen code (`cryup.run._cells`), every key of `res_up.json` | D_up 0.057 / 0.303 / 0.217, thresholds 0.1522 / 0.2210 / 0.1633 | identical in every key and era |

The pilot's definitions were identified and frozen in `xcoup.data`:
- the futures z is the log return over consecutive file rows divided by the sd (ddof 1) of the previous 60 row returns, all 60 finite;
- design rows are futures rows on BTC-USD days with a finite CRYEQ z_B;
- the state is the correlation of r_b and r_q over the previous 60 paired rows of CRYUP's design.

## 2. Counts, rolls and clocks

| conditioner | E1 | E2 | E3 | GAP | HO | pooled IS episodes |
|---|---|---|---|---|---|---|
| ZT_F <= -1.5, roll days removed (registered) | 25 | 36 | 34 | 18 | 8 | 81 of 95 days |
| DX-Y >= +1.5 | 49 | 49 | 34 | 16 | 10 | 119 of 132 |
| GC_F two-sided | 102 | 65 | 88 | 32 | 20 | 179 of 255 |

- **Roll gaps.** 8 of ZT_F's 103 IS yield-up shock days (2 / 6 / 0) are proxy-confirmed roll gaps of the yfinance continuous contract (`cotx_data` roll_conf: |r| > 4 sigma, and the move is absent from SHY). All 8 fall on the yield-up side, because the roll steps the continuous price down. None fall on a GC_F shock day. DX-Y and the ETFs have no rolls.
- **Stale rows.** 0-5 shock days per era follow a repeated-close row. A stale-rows-dropped arm covers this.
- **Clocks (documentation).** CBOT rates settle at 15:00 ET, gold at 13:30 ET, the dollar index closes about 17:00 ET, and the ETFs at 16:00 ET. BTC-USD's UTC day ends at 19:00 / 20:00 ET. The 16:00 ET BTC arm (lake Bybit BTCUSDT 1h, 2020-04 onward) checks the alignment.

## 3. PS-1(d): null simulations

- **Zero-correlation common-vol world** (300 worlds, ZT-like one-sided shocks):
  - BTC's tail rate is 0.315 on shock days against 0.230 on ordinary days. This is the co-exceedance trap: a co-exceedance or correlation reading would see coupling that is not there.
  - D is +0.0025 (sd 0.068), so the asymmetry cancels the trap.
  - The calibrated rule falsely passes 0.043 of worlds and falsely contradicts 0.037.
- **Real design.** The ordinary-day shift null rolls the shock flags over each segment onto days with |z_F| < 1.5 (circular offsets >= 30 rows, >= 5 pseudo days per set).
  - It is centred below zero for rates and the dollar: medians -0.042 / 0.000 / -0.031 (rates E1-E3) and -0.023 / 0.000 / -0.034 (dollar). BTC's upward drift makes large up days slightly more common than large down days.
  - The calibrated rule (D > 0, episode lb90 > 0, D > the null's q95) falsely passes 0.005-0.059 of pseudo sets across the three ids' eras and pooled cells.
- **CRYSTATE.** The ordinary-day state shift null of the pooled within-era Delta (E1 and E3, each era rolled on its own offset grid, 400 points) has median -0.022 and q95 0.155.
  - On the ordinary days themselves, QQQ's asymmetry is lower in the high state in E1 (Delta_ordinary -0.048).
  - The calibrated rule falsely passes 0.030 of 200 pseudo sets.
  - On parametric outcomes with no state effect (four tail / base settings) it falsely passes 0.050-0.087.

## 4. Amendments before registration (from counts and nulls only)

1. **Roll days removed.** Proxy-confirmed roll days are dropped from the XCOUP designs: they count as neither shock nor ordinary days, and z_F keeps the pilot's definition. This changes ZT_F's counts from 27 / 42 / 34 to 25 / 36 / 34. The pilot's design stays as an arm.
2. **Contradiction against the baseline.** Because the no-link null is centred below zero, the ideation's contradiction clause 'ub90 < 0' fired on 2.6-8.2 % of no-link pseudo sets (CRYSTATE 8.0 %). A cell now contradicts iff its episode ub90 < the shift null's **median**, which is the ordinary-day baseline. False contradiction falls to 2.6-6.5 % (CRYSTATE 5.5 %).
3. **CRYSTATE's calibrated form.** The ideation's rule (Delta > 0, lb90 > 0) gains the parent's ordinary-day null threshold (Delta > q95 0.1547). Pooling uses weights n_high n_low / (n_high + n_low), which the ideation left unstated. The clean_holdout row needs IS support plus HO Delta > 0 with lb90 > 0.

## 5. Registered thresholds (shift-null q95 / median; the runs recompute the q95 and must match exactly)

| id | pooled IS | E1 | E2 | E3 | HO |
|---|---|---|---|---|---|
| MEC-RATESHOCK-CRY | 0.0706 / -0.0233 | 0.1266 / -0.0417 | 0.1714 / 0.0000 | 0.1429 / -0.0313 | 0.3310 / 0.0000 |
| MEC-DXYSHOCK-CRY | 0.0539 / -0.0252 | 0.0909 / -0.0227 | 0.1000 / 0.0000 | 0.1290 / -0.0345 | 0.2500 / 0.1000 |
| MEC-GOLDSTRESS-CRY | 0.0586 / 0.0000 | 0.0899 / 0.0000 | 0.1053 / 0.0000 | 0.1053 / 0.0000 | 0.1642 / 0.0000 |
| MEC-CRYEQ-UPSTATE (pooled E1 + E3 Delta) | 0.1547 / -0.0221 | | | | |

## 6. IP-1: power

These are parametric outcomes on the real shock days, states and episodes, 300 draws per cell.

| id | P(pass) at D 0.10 / 0.15 (tail mass 0.30), pooled with no era contradicted | HO P(pass) at 0.15 | later read |
|---|---|---|---|
| MEC-RATESHOCK-CRY | 0.51 / 0.86 | 0.17 | MEC-RATESHOCK-CRY-L (2027) |
| MEC-DXYSHOCK-CRY | 0.70 / 0.96 | 0.20 | MEC-DXYSHOCK-CRY-L (2027) |
| MEC-GOLDSTRESS-CRY | 0.91 / 1.00 | 0.31 | MEC-GOLDSTRESS-CRY-L (2027) |

- The pooled design is far stronger than the ideation's 0.45, which priced each era separately. Every holdout power is below 0.5, so IP-1 registers three 2027 reads.
- The ideation had screened a 2027-only dollar read out as underpowered (POW). IP-1 registers it anyway, and the low power is stated.
- **MEC-CRYEQ-UPSTATE**: P(pass) is 0.39 / 0.57 / 0.92 at Delta 0.15 / 0.20 / 0.30 (tail mass 0.35, low-state D_up 0.05). The ideation's estimate was 0.40.
- HO has 8 high-state and 2 low-state up-stress days, and 2027 will hold few low-state days (the high state covered 94 % of days since 2025). The CRYSTATE later read MEC-CRYEQ-UPSTATE-L therefore carries a data-failed clause: it fails as data if either state has fewer than 5 up-stress days.

## 7. Disclosures

- **Seen before writing:** every number in the CRYEQ, CRYUP, RELFUT and IDEATION-19 reports. That includes CRYUP's D_up by era, which is why CRYSTATE's contrast is taken within era.
- **Not seen:** any crypto outcome on a futures shock day, and any D_up by state.
- **No data access beyond reading:** nothing was downloaded, and nothing was written to the lake, config, crates, desk code or any process.
