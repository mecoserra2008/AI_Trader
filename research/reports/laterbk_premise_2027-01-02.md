# LATERBK premise D-LATERBK-P (2027-01-02)

IDEATION-25 section 10 planned "OOS reads of long-standing book candidates: after D-BOOKCAND-CENSUS names which lack one". DESC25 (ae6b496) named nine rows. This premise is descriptive and is committed alone, before any registration. It reproduces each row's stored statistic from frozen code (RB-1), records the feed each later read needs, and computes the IP-1 power of a read on a 2027 window. No 2027 data are used. Code: src/ai_trader/research/laterbk/ (common, premise, later; later.py is frozen here). Outputs: data/research/laterbk/ (premise.json, bookx.json, voltf.json, cotx.json, carryx.json, fix.json). Every Python call ran under the governor, light slot, --mb 800, one thread. Nothing was downloaded and nothing was written to the lake. This is bookkeeping, not a market read, so no v0 cell is stated.

## RB-1

All eight checks pass.

| check | result |
|---|---|
| Rows 1 and 2: the 19 non-producible frozen-book streams and the 7 XVB streams, rebuilt in memory from the parents' persisted outputs by bookx.streams' frozen loaders (build_xvb with its OUT redirected here) | every stream equals BOOKX's stored stream (max abs diff 0.0); IS Sharpe and NW t equal screen.json to its 6 stored decimals |
| Row 3: the VOLTF grid re-run by compare_build.build_voltf from the persisted 4 h bars (CACHE redirected) | grid .bin byte-identical (sha256 bc5f43ef...); stream diff 0.0; IS Sharpe 1.1382, t 1.4212, p 0.078 |
| Row 4: COTX CHANGE-fade-h5 trades rebuilt from data/research/cotx/panel.parquet (cotx_books' definition, trades_R) | 3,241 trades equal the stored trades file (R diff 0.0, same 4 NaN); energy stream diff 0.0; IS Sharpe 0.2205, t 0.968, p 0.167 (selected into the frozen book by the R15 walk-forward rule, not the 3a screen) |
| Row 6: H-CARRYX-1 primary (W, q 0.20, W 7) re-run by carryx.xs on the cached W panel | funding minus cost: IS Sharpe 15.2832, NW t 10.048 (546 days); HO 11.7037 / 5.170 (170 days), both equal to the stored rows |
| Row 9: H-FIX-4's gate | read from the stored study.json, not recomputed: 210 IS events, H-FIX-1 median y 0.3383 (p_lt 0.0036) <= ln 2. H-FIX-4 never ran. |

## Power

IP-1 power is the share of window-length stationary-bootstrap windows (20-day blocks, 1,000 draws) drawn from the IS stream that pass the registered bar. The "false" column is the same share on the demeaned stream, which gives the line's size. DCHK22's 0.5 haircut is applied.

| row | bar | 2027 H1 raw / x0.5 (false) | full 2027 raw / x0.5 (false) |
|---|---|---|---|
| 3 VOLTF | mean > 0, NW lag 10, p < 0.15 | 0.31 / 0.155 (0.15) | 0.395 / 0.198 (0.17) |
| 4 COTX energy | the same | 0.185 / 0.093 (0.14) | 0.20 / 0.10 (0.14); about 16 energy trades a year |
| 6 CARRYX-1 payer | NW lag 7, p < 0.05 | 1.00 / 0.50 (0.18: NW over-rejects on this autocorrelated stream in 181 days) | - |
| 1 (19 streams, H1) | 3a bar | 0.17 - 0.69 raw | - |
| 2 (XVB, H1) | 3a bar | N1 0.25 - 0.44, Q1 0.37 - 0.40, S1 0.08 - 0.12 raw | - |

## Feeds and registrability

| row | feed | state | registrable |
|---|---|---|---|
| 1 BOOKX 19 streams | OPTX P4 / T4 need Deribit chains and fits (optx_forward marks only H-OPTX-1). TRB / RVX books need a bn1h refresh. FUNDX has no walk-forward producer. Three CARRY grid cells are not logged (CARRY-F logs only grid1_P_HAR_zero). | no producer | **no**. Stored numbers reproduce from persisted outputs, but no frozen construction runs forward for 15 of the 19. The VOLTF and COTX members are rows 3 and 4. |
| 2 XVB | N1 / S1 come from the BlackBull m1 cache (data to 2025-09 / 10; no recorder). Q1 comes from a QQQ 1h yfinance file (refresh needs the user). | not refreshing | **no**. N1 / S1 have no accruing source. Q1's end-to-end run (xvb.run.group_us) was not reproduced in this run. |
| 3 VOLTF stream | lake flow_3s (the collector) -> voltf_data frames -> atx-voltf grid | refreshing (passive) | **yes**, 2027 H1 |
| 4 COTX energy cell | CFTC + yfinance energy futures via cotx_data.build_panel | data-failed unless refreshed (user) | **yes**, full 2027 (H1 holds about 8 trades) |
| 5 H-IN1-02 X4 N1 | NAS100 m1 from the same source as XVB N1 (ends 2025-09-26) | not refreshing | **no** |
| 6 H-CARRYX-1 XS payer | altwk/raw 15 m klines + funding, all USDT perps incl. delisted (last file 2026-12-18) | data-failed unless refreshed (user) | **yes**, 2027 H1 |
| 7 H-COTR-5s cap | trendsr.forward cache + CFTC | no forward construction | **no**. futtail.stage1.Ctx is bound to the frozen TRENDSR panel, so a later read would need a new engine setup rather than the parent's frozen code. The parent's documented run takes 1.5 GB, above this run's 800 MB cap. Not reproduced. |
| 8 H-OPTMS-2 straddle | data/research/deribit_ticks (irreplaceable, read-only) + OPTX surface fits (gap 7); the f6 recorder keeps only 7d-ATM quotes | not refreshing | **no**. Not reproduced. |
| 9 H-FIX-4 | altwk funding + casclong by1h | data-failed unless refreshed (user) | **no**. The candidate has no statistic of its own, because its registered gate closed. The gate's 2027 read already exists (H-FIX-1L, 2027-07-15), and a FIX-4 read conditional on it would have power near 0 (the IS median sits 2.1 SD below ln 2). |

## Mistakes

- **Output size.** voltf() wrote a 29 MB grid copy to data/research/laterbk/voltf_cache, above the 10 MB output limit. It was moved, not deleted, to the session scratchpad. At read time, later.py writes its own grid under data/research/laterbk/voltf_fwd/.
- **Too strict first checks.** The first RB-1 comparison used a 1e-12 tolerance against screen.json's 6-decimal rounding, and a positional trade comparison that broke on tied sort keys. Both checks were fixed before assembling. The underlying values were equal in both cases.
