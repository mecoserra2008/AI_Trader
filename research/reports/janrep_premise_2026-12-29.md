# JANREP premise D-JANREP-P (charter v3 PS-1, before the JANREP registration; 2026-12-29)

**What this step is.** JANREP registers four later reads before any January 2027 data exists:
- AUD-TFSIG-SESS-L (primary),
- AUD-ER-FUND-L,
- TRT-BASISSD-L,
- TRT-RV4HL-L.

This premise step checks, before registration, that the frozen code rebuilds each parent's published number exactly on the parent's own data. It computes no later-read statistic, and no 2027 data was read (none exists).

**Where things are.**
- Code: `src/ai_trader/research/janrep/` (common, frozen, premise, later), frozen at this commit.
- Tests: `tests/test_janrep.py` (7, offline, pass).
- Outputs: `data/research/ideation11/janrep/premise.json` and `premise_parts.json` (git-ignored).
- Every run used the governor (light slot, 1 thread, `--mb 1000`).

## Frozen inputs (sha256)

| file | sha256 | content |
|---|---|---|
| `session_factors.json` | 1378aa882b2ad15f142af58bf52a30110abf664834bd4d41c7387cd7f99972b9 | TFRISK clean-holdout session factors f = exp(L). Stock / ETF: us_cash 2.051309567308735, extended 0.8585540532704785, closed_weekday 0.6298851146975408, weekend 0.25596767812518734. Commodity: 1.2857475483726226 / 1.027873382910094 / 1.0569019087516978 / 0.3884963380711997. Also the 30 stock / ETF and 4 commodity symbols |
| `rv4hl_base.json` | aed8b01e8fed38ca3acbc24901e6316b5358b3cc4c559fb18be7f3fc42574b31 | Nov-Dec 2026 mean clipped closure and spike count per coin-venue pair (61 pairs, 60 with 10 or more spikes); the xv_events.parquet sha256 is recorded inside |

- 37 source hashes are pinned in `janrep.later.PINS`. They cover the house sigma (tfrisk), the funding statistic (v1ccost), the trait tests and xvenue event code (microrep), trend_sleeves.walk / symbol_signals, and every janrep function.
- The tick-bound arm list comes from D-XV-TICK: DOGE, KAVA, RARE, SOL, SOPH, SUI, XRP.

## Checks (all pass)

| check | result |
|---|---|
| TFRISK HO session log ratios, rebuilt with frozen.panel_symbol and the 2027-aware session_of | All 8 classes (stock / ETF and commodity × us_cash, extended, closed_weekday, weekend) equal to 1e-9, with identical bar counts. Example: stock / ETF cash L 0.7184784025 on 10,657 bars |
| AUD-ER-FUND F_R, rebuilt with frozen.er_priced on PKTAUD's trades | IS 0.0504281347, HO 0.0185264872 (equal to 1e-12) |
| Trend walk: frozen.symbol_trades on LINKUSDT at PKTAUD's read time | 276 / 276 trades identical to er_trades |
| TRT-BASISSD, rebuilt with frozen.basis_trait | rho 0.9008045762, n 37, p_perm equal |
| TRT-RV4HL A vs B | rho 0.8187609585, n 59; the xv_events sha256 matches the frozen base |
| xvenue extractor: frozen.xv_extract_window on 2026-12-20 | 15,840 / 15,840 rows; every column equal to MICROREP's minutes |
| Events: frozen.coin_series_window + xv_events | Equal to xv_events for hl BTC, up KAVA and bn SOPH |
| Synthetic metric checks | QLIKE formula and f = 1 give 0; synthetic calibration L -0.012 (TOST p 0.0005); an empty sample is handled |
| Sessions | session_of equals tfrisk's on 2026; 2027-01-01, 01-18 and 02-15 are closed; 01-19 is cash |
| Live stop sigma | spec robust_bc; file hashes recorded (report-only at the read) |
| D-JAN-FEEDS (420b5c0) | All four feeds are live. The disk floor date is about 2027-01-14 |

## Power

| read | power |
|---|---|
| AUD-TFSIG-SESS-L | Pilot of the same estimator on 2026-H2 bars with cross-fitted IS factors: SE 0.0161 nats over 2,235 symbol-days. Projected SE 0.022 at about 1,200 January-February symbol-days, so power above 0.99 at a true 0.10. The pilot mean was not printed |
| AUD-ER-FUND-L | HO bootstrap SD 0.009 R. Power of the rule is 0.30 at a true 0.03 R; the ideation's 0.5 was optimistic. Underpowered at the margin, by design |
| TRT-BASISSD-L | Power of the lb90 > 0.3 condition: 0.70 at rho 0.6, 0.93 at 0.7 (n 37) |
| TRT-RV4HL-L | 0.89 at rho 0.6 (60 pairs) |

## Spec notes, fixed before registration

- **2027 closures.** IDEATION-11 gave the January / February NYSE closures as 01-19 and 02-16, which are the 2026 dates. The 2027 closures are 01-01, 01-18 and 02-15.
- **TRT-RV4HL-L base.** The base is frozen now: the Nov-Dec pair means are committed. TRT-BASISSD-L's base is December 2026, which is not over yet, so it is computed at the read from snapshots dated before 2027-01-01.
- **Family.** TRT-RV4HL-L takes its parent's family, TRAIT. IDEATION-11 listed RV.
- **Left out of this block** (each belongs to its own programme): AUD-LATCOST-L, REP-D3SE-XV-L and TRT-TFSESS-L. TRT-TFSESS-L reads January-February bars, so it stays clean only if SESSIG registers it before 2027-01-01.
