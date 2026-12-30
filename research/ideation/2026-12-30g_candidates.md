# IDEATION-18 2026-12-30g: index futures as the stand-in for stock-perp gap discovery, scheduled releases on futures since 2017, the crypto FOMC hour beyond +60 min across three eras, the up-side of the crypto-equity stress coupling, the stop cap on Binance, the printed daily sigma, and three desk numbers never audited (charter v4)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). This is the fourth round priced under charter v4. Section 7 lists 11 exact checks (D-ids) that need no prior.

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md;
  - the charter v4 paragraph of research/PIPELINE.md and research/reports/meta4_2026-12-30.md (through IDEATION-17's section 1, which applies it);
  - research/PIPELINE.md at origin cd45199: queue 0a-13 and the full 'Done recently' list through REDATA;
  - IDEATION-17 (research/ideation/2026-12-30f_candidates.md and _top20.csv, 50c62ed), whose format and columns this file follows;
  - the reports of 2026-12-30 through their decision / bearing sections: redata, feedqa, cryeq, tfallow, airec, fomcx, relgap, killscale, riskdec, bookxr, deskxr, plus audit3 (xs.v4 bands), readaud, gateaud, deskaud2, rulelive, srz_stageA and dchk6 for the desk-number inventory;
  - research/hypotheses.yaml at origin cd45199 (2,858 ids), research/hypotheses_pending and research/ledger/forward_reads.yaml. Every id and programme name below was checked against the registry, the pending blocks, PIPELINE, the ledger and the ideation files of rounds 1-17: none collides.
  - The desk cards (src/ai_trader/desk/: challenge, contract, geometry, xs, tape, snapshot) were walked field by field against the audit reports to find printed numbers never audited (section 4).
- **Data hashes** (sha256[:16], computed by the pilot): cotx/raw ZT_F 0fcf4b0ac6003853, ZF_F 301193140630a47d, ZN_F 73c8b8aab6bb8791, ZB_F c24e02341c6b3446, ES_F dca6539f292196bc, NQ_F 0b118f5d8cc46be4, YM_F 5505bf0667957a8f, RTY_F 26983a2b78ebac98, 6E_F b1cd9c3b03c17d92, 6J_F 9360b1a02a7e5391, 6B_F a3b4ccdd828bfc7f, GC_F 3c9b35f5a97bc9bb, SI_F 418cd201dc289d17, CL_F 2e3a8ea979a76628, TLT e6ec2ff331b348ec; data/raw/ext ES_F_1h 807b3dfea2d9be76, NQ_F_1h 0d36740d8a479e1b, IVV_1h 7e912ac80be03fe4, QQQ_1h 8a7459a6bc672e13, NVDA_1h d4788dd78637d919, TQQQ_1h 6c0aa91b01380b28, ES_F_5m 2d42123b24ed51a1. events.parquet, BTC-USD, QQQ and bn1h as hashed in IDEATION-17 (unchanged paths; the premise re-hashes them).
- **Light pilot.** Two scripts ran under the governor (`--mb 800 --slots light --threads 1 --name ideation18`), rc 0, each under two minutes. They returned schemas, row counts, date ranges, release / FOMC days per era present in each futures file, ES-ETF and NQ-stock 1h aligned days per half-year, FOMC days with both 14:00 and 15:00 ET bars on Binance BTCUSDT 1h, BTC up- and down-stress day counts on QQQ trading days (conditioner counts only), xs.v4 journal line counts and keys, desk snapshot slots carrying a predicted funding field, SRZ row / event file schemas and counts, file-name searches (MSTR, COIN, trade files) and file hashes. **No outcome of any candidate was computed:** no variance ratio, slope, R^2, gap, beta, D, miss rate, QLIKE, hold rate, cap, MAE quantile or reversion rate.
  - Pilot notes: three schema peeks were tried with the system interpreter before the governor and failed on a console encoding error before reading any data; everything after ran under the governor. Pilot 2 found the xs.v4 journal lines carry no relative band (keys id, S, h, n, pin_v4, pin_har): the band AUD-XSREL-4H needs is in the desk snapshots' xs.json (D-XSREL-FIELD confirms).
- **Seen before writing (disclosed):** every verdict and number in the reports above, in particular REP-D2FOMC-ES (8.3x / 25x; leave-one-out 3.1-11), MEC-REL0830-ES (4.3x / 4.9x), AUD-D2-RELHR with its arms (**the crypto FOMC statement bar 14:00 ET 3.16 / 5.98 / 1.73 / 1.59** and CPI vs NFP 3.10 / 4.39 / 2.04 / 1.69 vs 0.73 / 2.01 / 1.24 / 1.28), MEC-RELGAP-ETF and MEC-FOMCDAY-ETF (inconclusive; nothing in 2017-21), MEC-TFPERP-DISC (QQQUSDT slope 0.98-1.00, R^2 0.97-0.98; Monday G_res 0.78; NVDA 6-9 %, IWM 13 %, TLT 18 % undiscovered), MEC-CRYEQ-STRESS (D 0.18 / 0.53 / 0.41, HO 0.55; 55 down vs 2 up), REP-MRASIG-BN (B 0.37 / 0.40; variance factor about 1.33 / 1.45), H-STOP1 drift (GATEAUD IS 4.94 / HO 5.21), AUDIT3's xs.v4 bands (1h q90 0.0996 / 0.0825, 1h q50 0.513 / 0.437, 24h rel q10-q90 miss 0.297 / 0.240), GATEAUD's p_tp, H-CH3D-2 (inconclusive / contradicts), H-TF1 (gap fill contradicts) and H-TF2 (night effect inconclusive), KILLSCALE's option table, D-MR-9's bias-ledger re-count. None of the targets proposed below was computed for this file; the 15:00 ET crypto bar on FOMC days was never reported by RELGAP or D2GATE (D2GATE's 1m profile to +120 min on 2023+ was: it fades to about 1.2x by +90 .. +120).
- Files: this report and `research/ideation/2026-12-30g_candidates_top20.csv` (IDEATION-17's columns plus `before_2030_utc`; `judged_power` is the realistic power from the pilot counts, section 2).

## 0. Summary

- **Raw ideas screened: 72.** 18 are specified candidates (section 6). 11 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 18) | 18 |
| D | exact check: a premise, replay, count or census (section 7) | 11 |
| VAR | folded into a kept candidate as an arm | 12 |
| DUP | registered id, finished programme, forward read or quantified D-check | 11 |
| LOW | no decision would use the answer | 4 |
| COST | cost break-even unreachable at our fees | 2 |
| POW | underpowered on the data on disk | 5 |
| DATA | needs a download first (section 9) | 5 |
| EXH | on the exhausted list | 3 |
| SEEN | its target or its data were already seen | 1 |

- **Eight programmes plus a check bundle**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-17).

| # | programme | primary | prior (v4) | candidates | prior sum | power-weighted | programme EIV | before 20:30? |
|---|---|---|---|---|---|---|---|---|
| 1 | **DISCX**: ES / NQ overnight trading as the stand-in for stock-perp gap discovery (2024-08 .. 2026-12, two IS years), NVDA's undiscoverable part, the Monday residual, a 2027 read | REP-TFDISC-ES | 0.500 | 4 (+1 D) | 1.52 | 1.12 | **1.14** | yes (the -L read is registered now, read 2027-07) |
| 2 | **RELFUT**: CPI / NFP and FOMC days on futures daily since 2017 / 2020 (rates, FX and metals, equity index), a 2027 read | MEC-RELDAY-ZN | 0.260 | 5 (+1 D) | 1.30 | 0.39 | **1.09** | yes (the -L read is registered now) |
| 3 | **D2SCOPE**: the crypto FOMC hour beyond +60 min on Binance 1h in 2021-22 / 2023-24H1 / 2024H2-26H1 (the pending FOMC-only 90-min window), an NFP-only post hoc re-test on 2020 Deribit, the window's cost | REP-D2FOMC-BN1H | 0.367 | 2 (+1 D) | 0.40 | 0.13 | **0.66** | yes |
| 4 | **DESKNUM**: three desk numbers never audited: the xs.v4 relative 4h band, the predicted funding column, the SRZ hold probability out of its fit universe | AUD-XSREL-4H | 0.267 | 3 (+1 D) | 0.87 | 0.58 | **0.45** | first two yes; AUD-SRZ-HOLD-BN after 01-01 02:00 |
| 5 | **CRYUP**: the up-side of the crypto-equity stress coupling, 2018-2025 | MEC-CRYEQ-UP | 0.260 | 1 | 0.26 | 0.09 | **0.37** | yes |
| 6 | **STOPBN**: the H-STOP1 cap posterior on Binance 2021-26 by era (is the drift above 4.0 structural?) | MEC-STOPCAP-BN | 0.260 | 1 (+1 D) | 0.26 | 0.13 | **0.29** | after 01-01 02:00 |
| 7 | **SIGNAT**: corrected house sigma vs native 1d sigma for the printed daily sigma, three eras | OSA-SIG1D-NATIVE | 0.200 | 1 (+1 D) | 0.20 | 0.12 | **0.28** | either (prefer after) |
| 8 | **EDGE18**: fading last-price stop wicks with resting limits (monetisation, BTC 5m 2020-26) | MNT-WICKFADE-BTC | 0.020 | 1 (+1 D) | 0.02 | 0.01 | **0.06** | after 01-01 02:00 |
| - | **DCHK18**: known_ts impact census, the rulelive daily re-read, kill option (5) on the live sleeve now, the 'ai' sector's neighbours | (D only) | - | 0 (+4 D) | - | - | - | yes |

- **What the screen found before any test:**
  1. **The stand-in for 2026-only stock-perp evidence is the index future, and it is on disk for two years.** ES / NQ 1h run 2024-08-01 .. 2026-12-22 with 104-128 aligned NYSE mornings per half-year against IVV / QQQ / NVDA / TQQQ 1h (2024-01 ..). That turns MEC-TFPERP-DISC (one regime) into a two-IS-year replication that spans the April 2025 tariff shock. Nothing older exists intraday: ES_F_5m and the ETF 5m files start 2026-09 / 2026-10, so the 08:30 bar and the FOMC afternoon cannot be pushed before 2024-08 without a download (data gap 1).
  2. **Futures daily bars carry every release since the calendar starts.** All 21 futures / ETF files hold CPI 35 / 30 / 11 / 6 and NFP 35 / 29 / 10 / 6 days (2020-22 / 2023-25H1 / 2025H2-26H1 / HO) and FOMC 25 / 24 / 20 / 8 / 4 (2017-19 / 2020-22 / 2023-25H1 / 2025H2-26H1 / HO). The 08:30 release sits inside the futures session, which the ETF overnight gap (MEC-RELGAP-ETF, inconclusive) could not see. Rates, FX and gold are the classes the Bybit TradFi perps add beyond equities (TLTUSDT, XAUUSDT, FX perps), and no release study has touched them.
  3. **The crypto FOMC +60 .. +120 min bar is the missing number for the pending 90-min window.** Binance 1h holds 16 / 12 / 16 / 4 FOMC days with both the 14:00 and 15:00 ET bars. The 14:00 bar was seen (RELGAP arm); the 15:00 bar was not.
  4. **CRYEQ measured only the down side.** BTC up-stress days (>= +1.5 trailing sd) on QQQ trading days number 53 / 33 / 60 / HO 10 (2018-20 / 2021-22 / 2023-25H1 / 2026H2), about as many as the down days. Whether short stock perps join crypto shorts in one up-stress bet is open (CRYEQ bearing item 1).
  5. **Desk numbers: almost every printed field has an audit now.** Walking the cards found three that never had one: the xs.v4 relative 4h band (`rel_4h_aci80_bp`; AUDIT3 audited the 1h q90 / q50 and the 24h relative band, which missed 0.297 / 0.240 against 0.20), the snapshot's predicted funding column (`ann_pct_predicted`, 824 of 825 slots; READAUD audited the last print), and the SRZ hold-if-touched probability printed in the challenge card (fit in-sample on 23 Bybit symbols; never checked outside that universe).
  6. **Most pending user decisions are already measured.** The bias-ledger multi-count is quantified (D-MR-9), the stop cap's exit-order effect is measured (D-STOPCAP-ORDER), PRIOR_NET_R and cross-margin are in RISKDEC, the kill-rule table is in KILLSCALE. What a measurement can still narrow: the FOMC-only window (D2SCOPE), the cap prior across eras (STOPBN), the printed daily sigma option (SIGNAT), the short side of the stress cluster (CRYUP), the 'ai' label (D-SECT-AI) and which recorded verdicts the known_ts catch-up stamping touches (D-KNOWNTS-IMPACT).
  7. **No single-stock daily history is on disk** (MSTR / COIN exist only as 2026 perps in allperp): MSTR-as-crypto cannot be checked across regimes (data gap 3).
- **Recommended first three** (section 8): **DISCX** (tiny; register REP-TFDISC-ES-L before 2027-01-01 00:00 UTC), **RELFUT** (cotx daily; register MEC-RELDAY-ZN-L before 2027-01-01 00:00 UTC), **D2SCOPE** (bn1h streamed). All three fit before 20:30 UTC if started by about 18:00.
- **Expected yield, honestly.**
  - The 18 priors sum to **4.82** under v4. Weighted by the pilot's realistic power, they sum to **2.58**; apply META4's 1.4x single-id error to any one power.
  - Read it as **3-5 strict supports now** (REP-TFDISC-ES, MEC-NQDISC-NVDA, AUD-FPRED-SNAP, AUD-XSREL-4H, OSA-SIG1D-NATIVE have power 0.6-0.85), **1-2 among the cross-regime release ids** (power 0.2-0.4 each, because 20-35 events per era), and two 2027 reads in July.
  - Kinds: replication 3 (one later read), mechanical 9 (one later read), audit 3, own structural 1, monetisation 1, post hoc 1. **A strict survival on a measurement kind is not an edge**: each licenses an allowance, a gate scope, a cluster membership, a cap prior or a label. The one edge idea (MNT-WICKFADE-BTC) is priced at 0.02.

## 1. Charter v4, and how this screen applies it

| v4 element | how this screen applies it |
|---|---|
| Measurement kinds: prior = min(analyst / 1.5, cap); caps mechanical 0.26, replication 0.50, trait 0.43 within one regime / 0.15 across, audit 0.30, own structural 0.20 | Replication is used only where the parent is a strict survivor and the metric is the parent's: REP-TFDISC-ES (MEC-TFPERP-DISC, both segments), REP-TFDISC-ES-L. **Counter-readings disclosed:**<br>- REP-D2FOMC-BN1H's parents (AUD-D2-TAIL-FOMC, REP-D2FOMC-ES) are strict survivors that failed Sidak on 4 holdout meetings; a stricter reading prices it mechanical (0.26). Kept at replication 0.367 (analyst 0.55), flagged.<br>- REP-FOMCDAY-ZN uses a new metric (daily close-to-close on rates) and is priced mechanical despite its REP prefix (the prefix names the question, not the kind; the CSV `kind` column is authoritative).<br>- No trait is kept: META4's 2 / 13 cross-regime base rate and the 4-symbol TradFi intraday panel make every trait idea POW. |
| Edge kinds keep analyst / 3 and the 0.02-0.03 caps | MNT-WICKFADE-BTC (monetisation, 0.02) and PH-D2-NFP-2020 (post hoc re-test of an arm already seen, 0.03). Screened out by cost: the ETF night effect and the overnight-gap reversal (break-even far above the effect; H-TF1 contradicted, H-TF2 inconclusive) |
| 'A strict survival on a measurement claim is not an edge' | Each specification names the decision it feeds and its break-even in allowance, gate, cap or label units |
| IP-1 uses the premise pilot's power | Every judged power is a placeholder from section 2's counts that the premise restates. Later reads are registered where the holdout row's power is below 0.5 or the evidence is one regime: REP-TFDISC-ES-L (the perps' own 2027 read already exists as MEC-TFPERP-DISC-L; this one reads the futures stand-in), MEC-RELDAY-ZN-L |
| PS-1(d): null simulation of the registered metric with the real design | Per programme:<br>- **RELFUT / D2SCOPE**: event-day values drawn from the same month's matched control days (real calendar, real fat tails, real vol clustering) recover RR = 1 and pass at most 5 %; injected RR 1.5 / 2 / 3 are recovered on 20-35 events;<br>- **DISCX**: an ETF gap generated as b x (futures overnight move) + noise with the real noise level recovers b and R^2; a 09:00-09:30 drift with the real 1h variance share states the R^2 ceiling the 09:00 bar can reach;<br>- **CRYUP**: a zero-correlation null with a shared vol factor (Forbes-Rigobon) gives D_up = 0, the reason for the asymmetry form;<br>- **STOPBN**: the cap posterior on simulated winners from a fixed MAE law recovers the law's cap; under the 0.05 MAE floor and exit-order selection (D-STOPCAP-ORDER) the bias is stated;<br>- **SIGNAT**: a known-variance path recovers the QLIKE ranking; constant-factor scaling of a biased sigma is checked to give the stated QLIKE gain;<br>- **DESKNUM**: a band built from the true conditional quantiles misses 0.20; a deliberately narrow band (x0.8) is detected; a predicted rate equal to the next settlement scores 1.0;<br>- **EDGE18**: fills simulated on a Brownian bridge with the real 5m vol path give the martingale's net P&L (negative by the fee), so a positive result cannot come from the fill rule |
| PS-1 premise step (RB-1 reproduction) | DISCX reproduces TFALLOW's QQQUSDT b 0.98-1.00 / R^2 0.97-0.98 from its frozen code; RELFUT reproduces FOMCX's MEC-FOMCDAY-ETF era ratios with the same matching on IVV / QQQ; D2SCOPE reproduces RELGAP's FOMC statement-bar arm (3.16 / 5.98 / 1.73 / 1.59); STOPBN reproduces GATEAUD's cap stepper (4.94 / 5.21) on Bybit before switching to bn4h; SIGNAT reproduces DESKXR's B 0.37 / 0.40; DESKNUM reproduces AUDIT3's 24h relative miss on its own windows |
| PS-1 proxy rule (b) | Named proxies: the ES / NQ 08:00-09:00 ET bar close for 'the futures price before the open' (1h bars cannot see 09:00-09:30); the yfinance continuous front-month settle for 'the futures day' (CME settle times differ by class; the premise lists them); BTC-USD's UTC day for BTC's day (CRYUP, as CRYEQ) |
| TW-1 | Nothing is tuned on outcomes: matching (8 previous same-weekday event-free days, D2GATE), vol standardisation (trailing 60-day EWMA of the instrument), thresholds (+1.5 sd, k = 4) and windows are fixed in advance |
| RB-1, AC-1 | Each run refuses to start until its D-P output passes. This file was committed on one fetched base with commit-tree, gitguard, a push without force and compare-and-swap on local main |
| SC-1 | No return claim among the measurement ids: `tier3a_eligible: false`. MNT-WICKFADE-BTC is the only id that could be tier3a and only with a clean holdout pass after costs |
| Exhausted list | EXH: CME gap fill; VIX term structure as a crypto conditioner; option monetisation around CPI / FOMC |
| Principle 1 | Nothing here reads LLM decisions. D-KILL5-NOW reads the deterministic trend sleeve's marked P&L, not the LLM layer |

## 2. Data inventory and pilot counts (counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| release calendars | data/research/news/events/events.parquet | CPI 95 (2020-01 .. 2027-12), NFP 95 (2020-01 .. 2027-12), FOMC 87 + 3 unscheduled (2017-02 .. 2027-11) | RELFUT, D2SCOPE; nothing before 2017 / 2020 (data gap 4, carried) |
| futures / ETF daily | data/research/cotx/raw (21 files checked) | ZT / ZF / ZN / ZB, ES / NQ / YM, 6E / 6J / 6B, GC / SI / HG, CL from 2000; RTY from 2017-07; TLT / IEF / SHY 2002, GLD 2004, UUP 2007; all to 2026-12-21/22. **Event days present in every file: CPI 35 / 30 / 11 / 6, NFP 35 / 29 / 10 / 6 (2020-22 / 2023-25H1 / 2025H2-26H1 / HO); FOMC 25 / 24 / 20 / 8 / 4 (2017-19 / 2020-22 / 2023-25H1 / 2025H2-26H1 / HO)**; RTY FOMC 21 in 2017-19 | MEC-RELDAY-ZN, -FXM, -ES, REP-FOMCDAY-ZN |
| index futures 1h | data/raw/ext ES_F_1h / NQ_F_1h | 13,738 / 13,737 bars, 2024-08-01 .. 2026-12-22. **CPI 5-6, NFP 4-6, FOMC 3-4 per half-year** | DISCX |
| ETF / stock 1h | data/raw/ext IVV, QQQ, NVDA, TQQQ 1h | 5,079 bars each, 2024-01-26 .. 2026-12-22. **Aligned with an ES / NQ 08:00 ET bar: 104 / 122 / 125 / 123 / 121 mornings (2024H2 / 2025H1 / 2025H2 / 2026H1 / 2026H2); 116 Mondays** | REP-TFDISC-ES, MEC-NQDISC-NVDA, MEC-TFDISC-MON-ES |
| intraday 5m | ES_F_5m / NQ_F_5m 2026-10-13 ..; IVV_5m / QQQ_5m 2026-09-29 .. | about 13,400 / 4,600 bars | too short for any cross-regime use (data gap 1) |
| Binance 1h perps | casclong/bn1h (180) | BTCUSDT 52,512 bars; **FOMC days with both 14:00 and 15:00 ET bars: 16 / 12 / 16 / 4** (2021-22 / 2023-24H1 / 2024H2-26H1 / HO); units per era as IDEATION-17 (36 / 56 / 170 / 167) | REP-D2FOMC-BN1H, OSA-SIG1D-NATIVE, AUD-SRZ-HOLD-BN |
| Binance 4h | casclong/bn4h | present (premise counts warm units per era) | MEC-STOPCAP-BN |
| Deribit perps 1h | lake bars deribit | BTC- / ETH-PERPETUAL 2020-01 .. 2026-10 (IDEATION-17) | PH-D2-NFP-2020 (2020: 12 NFP, 12 CPI) |
| BTC daily, stress days | cotx/raw BTC-USD, QQQ | **on QQQ days: up >= +1.5 sd 53 / 33 / 60 / HO 10; up >= +2 sd 27 / 16 / 31 / 8; down <= -1.5 sd 45 / 45 / 32 / 11** (2018-20 / 2021-22 / 2023-25H1 / 2026H2) | MEC-CRYEQ-UP |
| desk snapshots | research/desk/<date>/<hhmm>/ (xs.json, tape.json, ...) | **825 slots 2026-11-15 .. 12-30; 824 carry `ann_pct_predicted`**; xs.json carries the relative bands | AUD-FPRED-SNAP, AUD-XSREL-4H |
| xs.v4 journal | data/journal/live_xs_v4 | 49 files, 1,849 lines (keys id, S, h, n, pin_v4, pin_har): **no relative band** | AUD-XSREL-4H reads the snapshots instead |
| SRZ rows | data/research/srz rows_is / rows_ho, events_is / events_ho | 23 symbols; rows 3.59 M IS / 0.35 M HO; events 2.41 M / 0.24 M (columns: side, near / far edge, conf, groups, p_null, outcome code) | AUD-SRZ-HOLD-BN uses bn1h coins outside these 23 |
| BTC 5m | lake Bybit 5m BTCUSDT | 682,771 bars 2020-04 .. 2026-09-27 (IDEATION-17) | MNT-WICKFADE-BTC |
| single stocks daily | none (MSTR / COIN only as allperp 2026 perps) | - | DATA (gap 3) |

## 3. Method

- **Generation.** Four directions named by the brief, each walked against the data on disk, the done list and the exhausted list:
  1. cross-regime replications of today's single-regime passes, using the longest stand-in on disk (MEC-TFPERP-DISC -> ES / NQ 2024-26; MEC-REL0830-ES and REP-D2FOMC-ES -> futures daily since 2017 / 2020 and Binance 1h since 2021; MEC-CRYEQ-STRESS's untested side);
  2. desk numbers never audited (every printed field of the challenge, contract, geometry, xs, tape and snapshot cards checked against READAUD, SIGAUD, DESKAUD-2, GATEAUD, AUDIT3, INFRAUD and the 12-30 reports);
  3. the pending user decisions in PIPELINE's queue that a measurement could still narrow;
  4. honest edge ideas priced at analyst / 3.
- **Screens, in order:** a decision uses the answer; novelty; the exhausted list; data actually on disk (pilot); power from pilot counts; seen data; cost break-even; then prior and EIV.
- **Prior:** v4 (section 1). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-17.
- **Realistic power** from the pilot's counts: ratio statistics with event-cluster SEs scaled from the parents' intervals (FOMCX, RELGAP, TFALLOW, CRYEQ), parents' effects shrunk by a third (META3); joint power = product over segments.
- **Statistics (house rules):** log returns, vol-standardised by the instrument's trailing EWMA sigma; ratios of sums with event-cluster bootstraps and a GLM companion; TOST for equivalence bands; HAC for daily streams; Holm within a programme; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading.
- **Segments.** IS / HO split at 2026-07-01. Futures daily give two or three IS eras by calendar availability; ES / NQ 1h give two IS years (2024H2-25H1, 2025H2-26H1); Binance 1h three IS eras. Later reads are one clean_holdout row in 2027.

## 4. What is on disk, what is closed, what is left

| direction | on disk | closed (DUP / done / exhausted) | left, and its form here |
|---|---|---|---|
| **single-regime passes -> cross-regime** | ES / NQ 1h 2024-08 ..; futures daily 2000 ..; bn1h 2021 ..; BTC-USD 2014 .. | REP-SECT-BN (done 2021-26), REP-MRASIG-BN (done), MEC-FOMCDAY-ETF (equities, inconclusive), the crypto statement bar (RELGAP arm, seen), TradFi per-symbol traits (4 stock series: POW) | **REP-TFDISC-ES**, **MEC-NQDISC-NVDA**, **MEC-TFDISC-MON-ES**; **MEC-RELDAY-ZN / -FXM / -ES**, **REP-FOMCDAY-ZN**; **REP-D2FOMC-BN1H**; **MEC-CRYEQ-UP** |
| **desk numbers never audited** | 825 snapshots; SRZ rows; bn1h | rs_sigma flags, funding run-rates and windows, v0 cells (READAUD, D-DESK-V0CELL), touch fields and p_tp (DESKAUD-2, GATEAUD), xs.v4 1h q90 / q50 and 24h relative band (AUDIT3, AUD-XSV4-REL24-L), D3, players.v2 DVOL word (FEEDQA), liq_map MMR (LQFOLLOW), sentiment (SENTAUD), challenge CORE (H-CH3D-2) | **AUD-XSREL-4H** (relative 4h ACI band), **AUD-FPRED-SNAP** (predicted funding), **AUD-SRZ-HOLD-BN** (hold-if-touched outside the fit universe) |
| **pending user decisions** | as above | bias ledger (D-MR-9), stop cap exit order (D-STOPCAP-ORDER), PRIOR_NET_R and cross-margin (RISKDEC), kill-rule table (KILLSCALE), sector clause (REDATA), mark vs last (REDATA: regime-sized), 09:30 allowance (TFALLOW) | FOMC-only window: **REP-D2FOMC-BN1H**, **D-FOMCWIN-COST**, **PH-D2-NFP-2020**; cap prior: **MEC-STOPCAP-BN**; printed daily sigma: **OSA-SIG1D-NATIVE**; short side of the stress cluster: **MEC-CRYEQ-UP**; 'ai' label: **D-SECT-AI**; known_ts: **D-KNOWNTS-IMPACT**; rulelive daily figures: **D-RL8-REREAD**; kill rule now: **D-KILL5-NOW** |
| **edges at analyst / 3** | BTC 5m; ETF daily | gap fill (H-TF1 contradicts), night effect (H-TF2), sector momentum (registered), CME gap fill (EXH) | **MNT-WICKFADE-BTC** |

## 5. Screening results

- **D (11):** section 7.
- **VAR (12):**
  1. FX-only, metals-only and energy (CL) arms of MEC-RELDAY-FXM;
  2. CPI-only and NFP-only splits in every RELFUT id;
  3. the day after FOMC (REP-FOMCDAY-ZN arm);
  4. TLT / IEF close-to-close as the cash-bond arm of MEC-RELDAY-ZN;
  5. the 14:00 ET statement bar re-reported (seen) beside the 15:00 bar in REP-D2FOMC-BN1H;
  6. BTC / ETH only and equal coin weights (REP-D2FOMC-BN1H);
  7. TQQQ as the fully-discoverable control of MEC-NQDISC-NVDA;
  8. IVV vs QQQ split and the open-to-10:30 bar (REP-TFDISC-ES);
  9. post-holiday mornings (MEC-TFDISC-MON-ES);
  10. -2 sd up-stress, IVV / IWM and ETH arms (MEC-CRYEQ-UP);
  11. HAR-1d as a third sigma (OSA-SIG1D-NATIVE);
  12. MAE floors 0.25 / 0.5 and the cohort selector (MEC-STOPCAP-BN, D-STOPCAP-ORDER's arms).
- **DUP (11):** the bias-ledger multi-count (D-MR-9 quantified it); FOMC days on equity ETFs (MEC-FOMCDAY-ETF); the sector clause before 2024 (REP-SECT-BN ran 2021-26); the crypto FOMC statement bar (RELGAP arm); the stop cap's exit order (D-STOPCAP-ORDER); paper-book funding (D-PB-1); model ids of the 31 sessions (AIREC); the TradFi fail-closed class (D-CRYEQ-CAP); xs.v4 1h q50 (AUDIT3); the 24h relative band (AUD-XSV4-REL24-L); sector momentum (registered, IDEATION-era block).
- **LOW (4):** per-component signs of the challenge CORE (the CORE contradicted in HO; no decision rests on a component); the challenge pivot list's 0.25-sigma filter (no claim); an ES off-hours sigma for perps (OSA-TFSESS-XFER showed futures off-hours factors do not transfer); MEC-WICK-XR's ETH arm extended (no decision beyond queue 9).
- **COST (2):** the ETF night effect held through perps (two round trips a day at 5.5 bp taker each need about 22 bp a day against a published overnight premium of a few bp); the overnight-gap reversal on ETFs 2013-2025 (H-TF1 contradicted on perps; even a positive ETF result would not clear the perp round trip on a 1-sigma gap).
- **POW (5):** FOMC second-hour direction on ES (19 meetings); the MSTR-BTC spread (2026 perps only); per-symbol TradFi traits on 4 stock 1h series; the 08:30 bar by half-year (5-6 releases per half); a 2027-only FOMC crypto read (4 meetings in H1).
- **DATA (5):** ES / NQ / ETF intraday before 2024-08 (gap 1); MSTR / COIN / miners daily since 2018 (gap 3); release calendars before 2017 / 2020 (gap 4, carried); BTC 5m after 2026-09-27 (gap 5); mid stop budget across regimes (stop slippage needs 3 s or tick data, none before 2026-11).
- **EXH (3):** CME gap fill; VIX term structure as a crypto conditioner; option monetisation around CPI / FOMC.
- **SEEN (1):** an NFP-only re-test on Binance 1h 2021-26 (RELGAP's arm already read those exact data); kept only as a post hoc re-test on data RELGAP did not use (PH-D2-NFP-2020).

## 6. Full specifications, top 18 (ranked by EIV)

| rank | id | programme | kind | prior (v4) | V | F | L | EIV | realistic power | cross-regime | before 20:30 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | REP-TFDISC-ES | DISCX | replication | 0.500 | 1.5 | 0.9 | 1 | 0.695 | 0.85 | yes (2 IS years 2024-26, incl. 2025-04; not pre-2024) | yes |
| 2 | REP-D2FOMC-BN1H | D2SCOPE | replication | 0.367 | 2 | 0.85 | 1 | 0.644 | 0.35 | yes (3 IS eras) | yes |
| 3 | MEC-RELDAY-ZN | RELFUT | mechanical | 0.260 | 2 | 0.9 | 1 | 0.488 | 0.40 | yes (2 IS eras) | yes |
| 4 | REP-FOMCDAY-ZN | RELFUT | mechanical | 0.260 | 1.5 | 0.9 | 1 | 0.371 | 0.25 | yes (3 IS eras) | yes |
| 5 | MEC-RELDAY-FXM | RELFUT | mechanical | 0.260 | 1.5 | 0.9 | 1 | 0.371 | 0.35 | yes (2 IS eras) | yes |
| 6 | MEC-NQDISC-NVDA | DISCX | mechanical | 0.260 | 1.5 | 0.9 | 1 | 0.371 | 0.70 | yes (2 IS years) | yes |
| 7 | MEC-CRYEQ-UP | CRYUP | mechanical | 0.260 | 1.5 | 0.9 | 1 | 0.371 | 0.35 | yes (3 IS eras) | yes |
| 8 | MEC-STOPCAP-BN | STOPBN | mechanical | 0.260 | 1.5 | 0.7 | 1 | 0.293 | 0.50 | yes (3 IS eras) | no (after 01-01 02:00) |
| 9 | OSA-SIG1D-NATIVE | SIGNAT | own structural vs alternative | 0.200 | 1.5 | 0.85 | 1 | 0.275 | 0.60 | yes (3 IS eras) | either |
| 10 | REP-TFDISC-ES-L | DISCX | replication (later read) | 0.500 | 1 | 0.5 | 0.5 | 0.260 | 0.80 | yes (2027) | register yes; read 2027-07 |
| 11 | MEC-RELDAY-ES | RELFUT | mechanical | 0.260 | 1 | 0.9 | 1 | 0.254 | 0.20 | yes (2 IS eras) | yes |
| 12 | MEC-TFDISC-MON-ES | DISCX | mechanical | 0.260 | 1 | 0.9 | 1 | 0.254 | 0.45 | yes (2 IS years) | yes |
| 13 | AUD-XSREL-4H | DESKNUM | desk audit | 0.267 | 1 | 0.85 | 1 | 0.247 | 0.60 | no (2026-11 .. 12) | yes |
| 14 | AUD-FPRED-SNAP | DESKNUM | desk audit | 0.300 | 0.75 | 0.9 | 0.5 | 0.212 | 0.80 | no (2026-11 .. 12) | yes |
| 15 | MEC-RELDAY-ZN-L | RELFUT | mechanical (later read) | 0.260 | 1.5 | 0.5 | 0.5 | 0.205 | 0.30 | yes (2027) | register yes; read 2027-07 |
| 16 | AUD-SRZ-HOLD-BN | DESKNUM | desk audit | 0.300 | 1 | 0.6 | 1 | 0.200 | 0.60 | yes (2021-22, 2023-24H1, out of universe) | no (after 01-01 02:00) |
| 17 | MNT-WICKFADE-BTC | EDGE18 | monetisation | 0.020 | 3 | 0.8 | 0.5 | 0.058 | 0.30 | yes (3 IS eras) | no (after 01-01 02:00) |
| 18 | PH-D2-NFP-2020 | D2SCOPE | post hoc re-test | 0.030 | 1 | 0.8 | 0.5 | 0.034 | 0.20 | partial (2020 only, new data) | yes |

Analyst priors are in the CSV (`analyst_prior`). Families are registry labels mapped by research/ledger/trials.yaml: DESKAUD maps to FORECAST (do not write FORECAST as a registry label); the monetisation id takes the label the premise checks with `ledger.family_of` (proposed `wick_fade`, residual OTHER). D-ids are descriptive (DESKAUD, no trial count). **Cross-regime** means two or more IS eras, or a 2027 read of a quantity first measured in 2026 or earlier; DISCX's 'two IS years' do not reach before 2024-08 (disclosed in each id).

---

### 1. REP-TFDISC-ES (DISCX primary): do index futures' overnight trading discover the ETF 09:30 gap, in two years before the perps existed?

- **Claim.** MEC-TFPERP-DISC found QQQUSDT's overnight move explains the QQQ 09:30 gap (slope 0.98-1.00, R^2 0.97-0.98) in 2026 only. Replace the perp with the future: g = ln(ETF 09:30 open / previous 16:00 close) regressed on f = ln(futures close of the 08:00-09:00 ET bar / futures close of the 15:00-16:00 ET bar of the previous session), IVV on ES and QQQ on NQ pooled (Tuesday-Friday, post-holiday out).
- **H0 / H1.** H1: slope 90 % interval inside [0.85, 1.15] **and** R^2 lb95 >= 0.70 in 2024H2-25H1 (226 mornings) and in 2025H2-26H1 (248); HO (121) reported. Contradicts iff the slope interval excludes [0.85, 1.15] or R^2 ub95 < 0.70 in an IS year. Leftover jump G_res (cash hours, TFLONG units) reported per year.
- **Comparator.** TFALLOW (frozen code, MEC-TFPERP-DISC); TFLONG's G (2.3 / 4.3 / 4.9 cash hours); D-ETFOPEN-QA (raw vs adjusted opens).
- **Data.** ext ES_F_1h, NQ_F_1h, IVV_1h, QQQ_1h (hashes above).
- **Arms.** IVV vs QQQ separately; open-to-10:30 bar; NYSE days after a futures halt.
- **Test.** OLS with day-block bootstrap (2,000) for the slope and R^2; G_res with a delta-method companion; Holm within DISCX.
- **PS-1(d).** g simulated as b f + noise with the real noise level recovers b and R^2; a 09:00-09:30 drift with the real variance share states the R^2 ceiling (expected 0.85-0.95, below the perps' 0.97 because the perp is read at 09:00 too but trades to 09:30).
- **Prior.** Analyst 0.85 (index futures are the textbook discovery venue; the only risk is the 30 unseen minutes). 0.567, capped **0.500** (replication of a strict survivor).
- **Realistic power.** About 230-250 mornings a year; R^2 SE about 0.02: **0.85**, unless the 09:00-09:30 share is larger than expected (the premise states it).
- **Cost break-even.** TFLONG's level allowance sqrt(1 + G / (k^2 H)): at G_res 0.3 vs G 4.4, k 2, H 1 the allowance falls from 1.45x to about 1.04x for a stop referenced to the futures-implied price.
- **Decision changed.** (i) The futures-implied 09:00 price as the fallback open reference when a perp is thin or stale (IWM / TLT perps: 9-14 % flat bars; TFALLOW item 4). (ii) Whether the 09:30 allowance relaxation licensed on 2026 perps rests on a mechanism that held in 2024-25 (TFALLOW's 'provisional, one regime').
- **Null teaches.** The 2026 perp result depends on the perp itself (its 09:00-09:30 trading), so allowances should not be copied to symbols whose perps are thin.

### 2. REP-D2FOMC-BN1H (D2SCOPE primary): does crypto's FOMC excess last beyond +60 min in every era since 2021?

- **Claim.** On Binance 1h perps, the variance of the 15:00-16:00 ET bar (+60 .. +120 min after the statement) on FOMC days is RR >= 1.5 times that of the same clock bar on the 8 previous same-weekday days without a CPI, NFP or FOMC event (D2GATE matching), pooled over units with >= 2,000 bars (READAUD's filler rule).
- **H0 / H1.** RR <= 1.2 / RR >= 1.5 with release-cluster lb95 > 1.2 on IS pooled 2021-01 .. 2026-06 (44 meetings) **and** the point estimate > 1.0 in each of 2021-22 (16), 2023-24H1 (12) and 2024H2-26H1 (16); HO (4) reported. Contradicts iff the pooled ub95 < 1.2, or two eras have a point estimate below 1.0.
- **Why this bar.** D2 ends at +30 min; the pending proposal is a FOMC-only 90-min post window. The 14:00 bar (statement and the first 60 min) was read by RELGAP (3.16 / 5.98 / 1.73 / 1.59, seen) and contains D2's own window; the 15:00 bar holds +60 .. +90 (inside the proposal) and +90 .. +120 (outside it). D2GATE's 1m profile (2023+) fades to about 1.2x by +90 .. +120, so a pass says the excess beyond +60 min is general across eras, not 2023+.
- **Comparator.** gates.py D2 (PRE 5, POST 30); research/d2gate (frozen 5998bab); AUD-D2-TAIL-FOMC; REP-D2FOMC-ES (ES / NQ 15:00 bar 7.0x / 28.6x).
- **Data.** casclong/bn1h (16 / 12 / 16 / 4 FOMC days with both bars on BTCUSDT; the premise counts per unit).
- **Arms.** BTC / ETH only; equal coin weights; the 14:00 bar re-reported beside it (seen); the 16:00 bar (beyond the proposal, a placebo for 'press conference over').
- **Test.** Ratio of sums of vol-standardised squared log returns; release-cluster bootstrap (10,000) with a GLM companion; Holm within D2SCOPE.
- **PS-1(d).** FOMC-day bars drawn from the matched days pass at most 5 %; injected RR 1.5 / 2 / 3 on 44 events are recovered with the stated power.
- **Prior.** Analyst 0.55 (the ES 15:00 bar was elevated in both segments; crypto's 1m profile fades by +90 .. +120). 0.367 (replication). Counter-reading (parents failed Sidak on 4 holdout meetings: mechanical 0.26) disclosed.
- **Realistic power.** At RR 2, relative SE about 0.42 on 44 meetings: pooled 0.45; with the era-direction clause **0.35**.
- **Cost break-even.** A 90-min window blocks entries for about 60 extra minutes on 8 days a year (D-FOMCWIN-COST counts the trades); a 4h crypto stop over the bar needs sqrt(1 + (RR - 1) / 4): 1.12x at RR 1.5.
- **Decision changed.** The FOMC-only 90-min D2 post window (user; pending since D2GATE).
- **Null teaches.** The crypto excess beyond +60 min is a 2023+ feature; keep D2 at 30 min or make the window era-reviewed.

### 3. MEC-RELDAY-ZN (RELFUT primary): do CPI and NFP days carry more variance on rates futures, in 2020-22 and 2023-25?

- **Claim.** RR = mean(z^2 | CPI or NFP day) / mean(z^2 | the 8 previous same-weekday event-free days) >= 1.5, z = daily log return of the front continuous future / its trailing 60-day EWMA sigma (known at the previous close), pooled ZT / ZF / ZN / ZB (one cluster per date).
- **H0 / H1.** RR <= 1.0 / RR > 1.0 with lb95 > 1.0 in 2020-22 (70 release days) and 2023-25H1 (59); pre-stated 1.5. Contradicts iff ub95 < 1.0 in an IS era. 2025H2-26H1 (21) and HO (12) reported; MEC-RELDAY-ZN-L reads 2027 H1.
- **Why futures daily.** The release (08:30 ET) sits inside the futures session, so the daily bar sees it whole; ETF overnight gaps (MEC-RELGAP-ETF) see only part. The futures daily file goes back to 2000; the calendar limits the test to 2020 (data gap 4 would add 2000-2019).
- **Comparator.** MEC-REL0830-ES (ES / NQ 08:30 bar 4.3x / 4.9x, 2024-26); FOMCX matching code; FUTPANEL's vol definitions.
- **Data.** cotx/raw ZT_F, ZF_F, ZN_F, ZB_F (2000 .. 2026-12-22; hashes above); events.parquet.
- **Arms.** CPI-only and NFP-only; TLT / IEF close-to-close; the day after.
- **Test.** Ratio of sums; date-cluster bootstrap within month blocks (2,000); gamma GLM companion; Holm within RELFUT.
- **PS-1(d).** Release days drawn from the same month's control days recover RR = 1; injected 1.5 / 2 recovered on 59-70 days.
- **Prior.** Analyst 0.75 (rates are the asset class most moved by CPI and payrolls). 0.50, capped **0.260**.
- **Realistic power.** Relative SE about 0.33 per era with fat tails: about 0.65 per era at RR 2, **0.40** joint.
- **Cost break-even.** A daily-horizon stop over a release day needs sqrt(RR) on that day: 1.22x at RR 1.5, 1.41x at RR 2; for the V11 futures sleeve, release days at RR 2 add about 10 % to annual variance (24 of 252 days at twice the variance; about 5 % in vol), so the decision is the stop allowance and the D2 scope for rate perps, not sizing.
- **Decision changed.** D2 (or a release allowance) for rate-linked TradFi perps (TLTUSDT and peers) and the futures sleeve's stop on release days (user; D-TF-D2 scope).
- **Null teaches.** Release days are not special for rates at the daily horizon beyond vol clustering; no rate-perp release rule.

### 4. REP-FOMCDAY-ZN (RELFUT): are FOMC days more volatile on rates futures in every era since 2017?

- **Claim.** As MEC-RELDAY-ZN on FOMC statement days: RR > 1.0 in 2017-19 (25), 2020-22 (24) and 2023-25H1 (20); pre-stated 1.4; 2025H2-26H1 (8) and HO (4) reported.
- **H0 / H1.** RR <= 1.0 / lb95 > 1.0 in each IS era. Contradicts iff ub95 < 1.0 in an era.
- **Counter-evidence seen.** MEC-FOMCDAY-ETF found nothing on equity ETFs in 2017-21. Rates react to the statement directly, so the prior is kept above the equity one but at the mechanical cap.
- **Arms.** The day after; ZT (front end) alone; unscheduled meetings excluded (3).
- **Prior.** Analyst 0.55 -> 0.367, capped **0.260**. **Realistic power** 0.25 (20-25 meetings per era; about 0.6 per era at RR 1.8).
- **Cost break-even.** A daily stop on FOMC day: sqrt(RR), 1.18x at 1.4.
- **Decision changed.** An FOMC-day allowance for rate-linked perps and the futures sleeve (user); the TradFi FOMC window of FOMCX extended to rates.
- **Null teaches.** FOMC matters intraday (FOMCX) but not at the daily horizon on rates either.

### 5. MEC-RELDAY-FXM (RELFUT): CPI / NFP days on FX and metals futures

- **Claim.** RR > 1.0 pooled over 6E / 6J / 6B / GC / SI (date clusters), in 2020-22 and 2023-25H1; pre-stated 1.4.
- **H0 / H1, test, PS-1(d)** as MEC-RELDAY-ZN.
- **Arms.** FX-only, metals-only, CL as energy (expected near 1: a placebo).
- **Prior.** Analyst 0.60 -> 0.40, capped **0.260**. **Realistic power** 0.35.
- **Decision changed.** D2 / release allowance for Bybit FX and gold perps (XAUUSDT, PAXG excluded as a crypto-traded token) (user).
- **Null teaches.** Releases are a rates-and-equity matter; FX and gold perps keep the house sigma.

### 6. MEC-NQDISC-NVDA (DISCX): how much of a single stock's gap can the index future not discover?

- **Claim.** For NVDA, the gap left after the NQ-implied move, g_res = g_NVDA - b_hat f_NQ (b_hat the trailing 60-day beta of NVDA open-to-open returns to NQ, known before the morning), carries G_res_idio >= 1.5 cash hours of NVDA's own cash-hour variance, in 2024H2-25H1 and 2025H2-26H1.
- **H0 / H1.** G_res_idio <= 1.0 / >= 1.5 with lb90 > 1.0 in both IS years; HO reported. Contradicts iff ub90 < 1.0 in a year. An arm drops the four largest |g_res| nights a year (earnings nights; no earnings calendar on disk, data gap 3's sibling).
- **Why.** TFALLOW found NVDAUSDT leaves 6-9 % of its gap undiscovered and thin perps more. The index future discovers the market part of any stock's gap; what is left is what a single-stock perp must discover itself.
- **Data.** ext NVDA_1h, NQ_F_1h (aligned 104 / 122 / 125 / 123 / 121 mornings); TQQQ_1h as a control (should be about 0).
- **Prior.** Analyst 0.70 (single-stock overnight news is idiosyncratic). 0.467, capped **0.260**. **Realistic power** 0.70.
- **Cost break-even.** A 1h stop at k 2 over the open for a single-stock perp whose own perp is thin: sqrt(1 + G_res_idio / 4): 1.17x at 1.5, 1.32x at 3.
- **Decision changed.** A per-tier open allowance for single-stock perps (TFALLOW item 4): index-like (QQQ, IVV) about 1.0x; single stocks sized by G_res_idio (user).
- **Null teaches.** The index future discovers nearly all of a mega-cap's gap; one allowance for all US stock perps.

### 7. MEC-CRYEQ-UP (CRYUP primary): do US equities rise with BTC on BTC up-stress days?

- **Claim.** On days when BTC's log return is >= +1.5 times its trailing 60-day sd, D_up = P(QQQ day return >= +1 sigma_Q) - P(QQQ <= -1 sigma_Q) > 0 in 2018-20 (53 days), 2021-22 (33) and 2023-25H1 (60); HO (10) reported.
- **H0 / H1.** D_up <= 0 / D_up > 0 with day-bootstrap lb90 > 0 in each IS era; pre-stated 0.15. Contradicts iff ub90 < 0 in an era.
- **Why the asymmetry form.** As MEC-CRYEQ-STRESS: a co-exceedance or conditional correlation is inflated by shared vol states (Forbes-Rigobon); up-minus-down on the same days is 0 under a common-vol, zero-correlation null (PS-1(d)).
- **Seen.** MEC-CRYEQ-STRESS's down-side numbers (55 down vs 2 up). The coupling could be asymmetric (equities fall with BTC but do not rally with it), which is why the up side is a separate question.
- **Data.** cotx/raw BTC-USD, QQQ (BTC-USD's UTC day as BTC's day: disclosed proxy, as CRYEQ).
- **Arms.** +2 sd (27 / 16 / 31); IVV, IWM; ETH.
- **Prior.** Analyst 0.50 -> 0.333, capped **0.260**. **Realistic power** 0.35 (SE of D_up about 0.07-0.10 per era).
- **Cost break-even.** D_up >= 0.15 adds a same-direction loss for short stock perps held beside crypto shorts on one up-stress day in seven beyond chance.
- **Decision changed.** Whether short stock / ETF perps join crypto shorts in the stress cluster cap (CRYEQ bearing: 'shorts not addressed') (user).
- **Null teaches.** The coupling is a down-side phenomenon; the cluster rule for TradFi applies to longs only.

### 8. MEC-STOPCAP-BN (STOPBN primary): is H-STOP1's drift above the 4.0 prior structural, era by era, on Binance?

- **Claim.** GATEAUD's cap stepper (pinned weekly H-STOP1 posterior from winners' MAE in sigma_4h units, MAE floor 0.05) run on the trend sleeves' spec A signals from Binance 4h bars ends each era with a posterior cap whose lb90 > 4.0, in 2021-22, 2023-24H1 and 2024H2-26H1.
- **H0 / H1.** Cap <= 4.0 / lb90 > 4.0 in each IS era (bootstrap over entry days). Contradicts iff ub90 < 4.0 in an era. HO reported.
- **Comparator.** gateaud.cap (IS 4.94 / HO 5.21 on Bybit), killmon.stopcap (D-STOPCAP-ORDER: exit-order vs cohort selection, floors 0.05 / 0.25 / 0.5).
- **Data.** casclong/bn4h (signals), bn1h (paths); the premise reproduces GATEAUD's 4.94 on Bybit first (RB-1).
- **Arms.** Cohort selector; floors 0.25 / 0.5.
- **Prior.** Analyst 0.55 (the Bybit drift appeared in both segments; the exit-order effect is real but partial). 0.367, capped **0.260**. **Realistic power** 0.50.
- **Cost break-even.** A cap at 5 instead of 4 widens the widest stops by 25 % and cuts their size by 20 % (fixed risk); the stake is the share of trades at the cap.
- **Decision changed.** Queue 6: keep the cap pinned at the 4.0 prior, let it drift, or raise the MAE floor (user).
- **Null teaches.** The drift is a Bybit-2026 or selection feature; pin the cap at 4.0.

### 9. OSA-SIG1D-NATIVE (SIGNAT primary): corrected house sigma or native 1d sigma for the printed daily sigma?

- **Claim.** For the desk's printed daily sigma, the house 1h-aggregated sigma scaled by sqrt(1.33) (the factor DESKXR measured on universe L; fixed in advance) is non-inferior to a native 1d-bar EWMA sigma: QLIKE(corrected house) <= QLIKE(native) + 1 % of QLIKE(native) on next-day realised squared log returns, in 2021-22, 2023-24H1 and 2024H2-26H1 on Binance (bn1h aggregated to 00:00 UTC days).
- **H0 / H1.** H1 as stated (non-inferiority with HAC day-cluster ub95). Contradicts iff the corrected house sigma is worse by > 1 % with lb95 > 0 in an era. Uncorrected house sigma reported (expected worst).
- **Comparator.** DESKXR (REP-MRASIG-BN: B 0.37 / 0.40); MRA-SIG-2; vol.garch_t models.
- **Arms.** Factor 1.45 (broad universe); HAR-1d as a third sigma.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.200** (own structural). **Realistic power** 0.60.
- **Cost break-even.** None in money; the printed sigma feeds the trader's stop and target arithmetic in the packet.
- **Decision changed.** DESKXR's option (correction factor vs native 1d print) (user; desk read-outs).
- **Null teaches.** A constant factor does not fix a biased aggregation across eras; print the native 1d sigma.

### 10. REP-TFDISC-ES-L (DISCX, later read): the futures stand-in in 2027 H1

- **Claim.** REP-TFDISC-ES's slope and R^2 criteria on 2027-01-04 .. 2027-06-25 (about 120 mornings), one clean_holdout row; read on or after 2027-07-06 with the frozen code.
- **Data.** Needs the ext ES / NQ / IVV / QQQ 1h refresh through 2027-06-25 (data gap 2, carried; yfinance keeps 730 days of 1h, so append, never overwrite).
- **Prior.** 0.500 (replication). **Power** 0.80. **Register before 2027-01-01 00:00 UTC** (or between 02:00 and the first 2027 NYSE morning, 2027-01-04, with nothing read).

### 11. MEC-RELDAY-ES (RELFUT): CPI / NFP days on equity index futures

- **Claim.** RR > 1.0 pooled ES / NQ / YM / RTY daily, in 2020-22 and 2023-25H1; pre-stated 1.3.
- **Why include it.** MEC-REL0830-ES shows a 4-5x bar; whether the day as a whole is more volatile (the daily stop's question) is not implied: one 1h bar is a small share of the day's variance.
- **Prior.** Analyst 0.45 -> 0.30, capped **0.260**. **Realistic power** 0.20.
- **Decision changed.** A release-day allowance for daily-horizon equity perp stops (user). **Null teaches.** The release bar matters, the release day does not (consistent with MEC-FOMCDAY-ETF for FOMC).

### 12. MEC-TFDISC-MON-ES (DISCX): does the Sunday futures session discover the Monday gap?

- **Claim.** On Mondays, the futures move from Friday's 16:00 ET close to Monday's 09:00 ET bar close explains the Monday ETF gap with R^2 no more than 0.05 below the same year's Tuesday-Friday R^2 (TOST-style: lb of the difference > -0.05), in both IS years (about 50 Mondays a year).
- **Seen.** TFALLOW's Monday G_res 0.78 (1.09x) and weekend perp under-movement (b 1.17).
- **Prior.** Analyst 0.50 -> 0.333, capped **0.260**. **Realistic power** 0.45.
- **Decision changed.** The Monday 1.1x open allowance for 1h stops (TFALLOW item 3) (user). **Null teaches.** Mondays keep an undiscovered residual even with a liquid Sunday session; keep the Monday allowance or the 'no 1h stop spanning Monday 09:30' rule.

### 13. AUD-XSREL-4H (DESKNUM primary): is the printed xs.v4 relative 4h band an 80 % band?

- **Claim.** The desk's `rel_4h_aci80_bp` (an adaptive conformal 80 % band for a coin's 4h return relative to the market) misses the realised 4h relative return at a rate in [0.15, 0.25] (nominal 0.20), in Part A (2026-11-15 .. 12-07) and Part B (12-08 .. 12-30), from the snapshot xs.json lines (825 slots).
- **H0 / H1.** Miss rate outside / inside [0.15, 0.25] with day-cluster 90 % interval inside the band in both parts. Contradicts iff the interval lies above 0.25 (or below 0.15) in a part.
- **Seen.** AUDIT3's 24h relative band missed 0.297 / 0.240 (VAR there). The 4h band was never checked.
- **Data.** research/desk/<date>/<hhmm>/xs.json; realised from lake 1h closes (the premise checks stale lines, > 120 min, as AUDIT3).
- **Prior.** Analyst 0.40 -> 0.267 (audit cap 0.30). **Realistic power** 0.60 (design effect 4-7).
- **Decision changed.** The band's label ('80 %' or its measured coverage) or a widening factor (desk).
- **Null teaches.** The relative bands under-cover at both horizons; the read-out should say so.

### 14. AUD-FPRED-SNAP (DESKNUM): does the printed predicted funding carry information beyond the last print?

- **Claim.** On the desk snapshots, the ticker's predicted next funding rate is closer to the realised next settlement than the last settled rate: median |pred - next| / median |last - next| <= 0.8, in Part A and Part B (symbols x settlements, symbol-cluster bootstrap).
- **H0 / H1.** Ratio >= 1.0 / <= 0.8 with ub90 < 1.0 in both parts. Contradicts iff lb90 > 1.0 in a part.
- **Data.** 824 snapshot slots with `ann_pct_predicted`; realised settlements from allperp/funding (8 h and 4 h / 1 h intervals as listed).
- **Prior.** Analyst 0.60 (Bybit's predicted rate is the running premium average for the current interval). 0.40, capped **0.300**. **Realistic power** 0.80.
- **Decision changed.** Keep, relabel or drop the 'pred' column in the funding read-out (desk). **Null teaches.** The predicted rate is noise around the last print; one column is enough.

### 15. MEC-RELDAY-ZN-L (RELFUT, later read): CPI / NFP days on rates futures in 2027 H1

- **Claim.** MEC-RELDAY-ZN's ratio on 2027-01 .. 06 (6 CPI + 6 NFP), one clean_holdout row, read on or after 2027-07-06 with the frozen code. Needs the cotx futures daily refresh through 2027-06-30 (data gap 2).
- **Prior.** **0.260**. **Power** 0.30 (12 events). Register before 2027-01-01 00:00 UTC (the first 2027 release is NFP on 2027-01-08, so a slip to 01-01 02:00 .. 01-07 loses nothing).

### 16. AUD-SRZ-HOLD-BN (DESKNUM): is the printed SRZ hold-if-touched probability calibrated outside its fit universe?

- **Claim.** The challenge card prints the SRZ card's p_hold_if_touched (fit in-sample on 23 Bybit symbols, origins before 2026-07-01). On Binance 1h coins **outside** those 23, zones built by the frozen srz.zones code and scored by the frozen card: mean(realised hold - printed p_hold) within +-0.05 in 2021-22 and 2023-24H1 (touch events, coin-day clusters).
- **H0 / H1.** |mean error| >= 0.08 / within +-0.05 (TOST) in both eras. Contradicts iff the 90 % interval lies outside +-0.05 in an era.
- **Why outside the universe.** Binance prices of the same 23 coins over the same years are nearly the same paths as the fit sample; only other coins are an out-of-sample check. H-SRZ-3 / -8 supported the hold model on Bybit HO; the printed probability's calibration elsewhere was never read.
- **Prior.** Analyst 0.45 -> 0.30 (audit cap). **Feasibility 0.6**: srz.zones reads the lake; the premise must feed it bn1h bars without editing src (a scratch adapter). **Realistic power** 0.60.
- **Decision changed.** The L_zone point in the challenge card and the printed hold % (desk; a challenge-card version change if the probability is replaced).
- **Null teaches.** The hold model is a Bybit-23 fit; print it with 'fit universe only' or drop it for other coins.

### 17. MNT-WICKFADE-BTC (EDGE18): can resting limits monetise last-price stop-wick reversion?

- **Claim.** A post-only limit order resting 1 tick beyond the k = 4 sigma_1h level (MEC-WICK-XR's detection, frozen), filled only on a 1-tick trade-through of the BTC 5m low / high, exited at +15 min at the 5m close as taker, earns mean net > 0 after maker 2.0 bp in and taker 5.5 bp out, in 2020-22, 2023-24H1 and 2024H2-26H1 (the premise maps the eras to MEC-WICK-XR's E1-E3).
- **H0 / H1.** Mean net <= 0 / > 0 with day-bootstrap lb90 > 0 in each IS era. Contradicts iff ub90 < 0 in an era. HO 2026-07 .. 09-26.
- **Why it might fail.** The measured excess is a probability of reverting (+0.05-0.10 over a martingale), not a size in bp; adverse selection on trade-through fills and the taker exit can absorb it. The cost break-even: the mean reversion at +15 min must exceed about 7.5 bp per fill.
- **PS-1(d).** The same rule on Brownian-bridge paths with the real vol path loses the fee, so a positive result cannot come from the fill rule.
- **Prior.** Analyst 0.06 -> **0.020** (monetisation cap 0.03; META3: monetisation of a measurement survives rarely). **Realistic power** 0.30.
- **Decision changed.** Whether wick fades become a strategy candidate (user; only after a clean holdout pass, never live without its own registration and limits).
- **Null teaches.** Wick reversion is a stop-placement fact (mark vs last, queue 9), not a trade.

### 18. PH-D2-NFP-2020 (D2SCOPE, post hoc): is NFP's weak release bar a recent feature?

- **Claim.** RELGAP's arm (seen) found NFP's crypto 08:30 bar weak (0.73 / 2.01 / 1.24 / 1.28) while CPI carries D2's premise. On Deribit BTC- / ETH-PERPETUAL 1h in 2020 (12 NFP, 12 CPI; data RELGAP did not use), the NFP release bar's RR >= 1.5 vs matched days.
- **H0 / H1.** RR <= 1.2 / lb95 > 1.2. Contradicts iff ub95 < 1.2.
- **Prior.** Analyst 0.30 (post hoc, chosen after the arm was seen) -> **0.030** (post hoc cap). **Power** 0.20.
- **Decision changed.** Narrowing D2 to CPI + FOMC (RELGAP: 'a registered NFP-only re-test would be needed') (user). **Null teaches.** NFP's crypto bar was never strong; the narrowing case rests on more than one era.

## 7. Exact checks (no prior; descriptive)

| # | id | programme | question | method | data | decides |
|---|---|---|---|---|---|---|
| 1 | **D-DISCX-P** | DISCX | Are futures and ETF clocks aligned, and does TFALLOW reproduce? | DST, bar stamps (ES 1h stamped at the start: the 08:00 bar closes 09:00), half days, holidays, futures halts, raw vs adjusted ETF 1h opens (D-ETFOPEN-QA), the 09:00-09:30 share of variance on the 2026 5m files (descriptive ceiling); RB-1: TFALLOW's QQQUSDT b / R^2 from frozen code | ext 1h / 5m, lake | DISCX premise |
| 2 | **D-RELFUT-P** | RELFUT | Do the calendars match the futures days, and does FOMCX's matching reproduce? | Event days per file and era (counts above), settle-time conventions per class (the release must fall inside the daily bar), roll days on release days (D-FUT-ROLL list), matched-control availability; RB-1: MEC-FOMCDAY-ETF's era ratios on IVV / QQQ | cotx/raw, events.parquet | RELFUT premise |
| 3 | **D-FOMCWIN-COST** | D2SCOPE | What would a FOMC-only 90-min window block? | Desk candidates since 2026-11-07 and WS16 replay entries 2021-26 inside FOMC +30 .. +90 (and +120) min; positions whose stop would be forced to >= 2 sigma; forward weekly | data/sessions, trend replays | the window decision (user) |
| 4 | **D-KNOWNTS-IMPACT** | DCHK18 | Which recorded verdicts read rows the live system did not have? | For every result row since 2026-11-15 whose code reads alt_series (DVOL, Deribit funding, SVI, F&G, stablecoins) or catch-up lake bars: share of input rows in its HO window written > 60 min after known_ts (file write times, FEEDQA's method); list ids above 1 %; no statistic recomputed | hypotheses_results, code pins, lake file names | queue 0a scope (desk / user) |
| 5 | **D-RL8-REREAD** | DCHK18 | What are D-RL-RULE-8's daily figures with daily bar_hours? | Re-run the frozen D-RL-RULE-8 with bar_hours 24 for daily frames in a scratch copy (src untouched); the R-PX-8 / R-RB-3 re-label table | rulelive inputs | packet text (user, with packet v2) |
| 6 | **D-KILL5-NOW** | DCHK18 | Where would KILLSCALE's option (5) stand today? | The calendar-time vol-scaled daily CUSUM / SPRT / group-sequential statistic on the live trend sleeve's marked daily P&L and on the paper sleeve since 2026-11-07; value vs threshold; days of data | data/exec, paper book | the kill-rule version (user) |
| 7 | **D-SECT-AI** | DCHK18 | Where do the 'ai' coins belong? | Residual (beyond btc_beta) correlation of each 'ai' coin with each sector basket on bn1h E3 / HO; nearest sector and its margin; descriptive, post hoc | bn1h, config/sectors.yaml (668865ac3abbc929) | re-map or drop 'ai' (user, REDATA item 1) |
| 8 | **D-XSREL-FIELD** | DESKNUM | Is the relative 4h band in every slot, and how is it built? | Slots and coins with `rel_4h_aci80_bp`, line ages, the ACI update rule in xs.py, overlap of consecutive 4h windows (design effect); RB-1: AUDIT3's 24h relative miss on its windows | desk snapshots | AUD-XSREL-4H premise |
| 9 | **D-SIGNAT-P** | SIGNAT | Where do the 1.33 / 1.45 factors come from, and do the days align? | Fit window of the factors (DESKXR / MRA-SIG-2), native 1d sigma definition (EWMA half-life as the house), 00:00 UTC day alignment, coins per era; RB-1: DESKXR's B 0.37 / 0.40 | bn1h | SIGNAT premise |
| 10 | **D-STOPBN-P** | STOPBN | Does the cap stepper run on Binance as on Bybit? | Reproduce GATEAUD's 4.94 / 5.21 on Bybit (RB-1), then warm units, signals and winners per era on bn4h; the 800 MB per-symbol read of D-STOPCAP-ORDER | lake, bn4h, bn1h | STOPBN premise |
| 11 | **D-WICKFADE-P** | EDGE18 | How many fills, and is the fill rule honest? | Crossings per era from D-WICK-PATH's frozen detection, trade-through fills, tick sizes by date, maker / taker fees by date (config/fees.yaml) | lake 5m | EDGE18 premise |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, 2-3 at a time)

**No job may run from 2026-12-30 20:30 UTC to 2027-01-01 02:00 UTC** (queue 13, the BiG360 scanner, up to 9 GB). At 14:10 UTC FUTCARRY held one light slot and this round another.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **DISCX**: D-DISCX-P; register the four ids incl. **REP-TFDISC-ES-L**; run | **today, start by 18:30** | light, `--mb 600`; under 1 h | ext 1h files are a few MB |
| 2 | **RELFUT**: D-RELFUT-P; register the five ids incl. **MEC-RELDAY-ZN-L**; run | **today, start by 18:30** | light, `--mb 600`; about 1 h | 21 daily files |
| 3 | **D2SCOPE**: D-FOMCWIN-COST; register REP-D2FOMC-BN1H, PH-D2-NFP-2020; run | today if a slot frees by 19:00, else after 01-01 02:00 | light, `--mb 800`; about 1 h | bn1h streamed per symbol; Deribit 1h 2020 only |
| 4 | **CRYUP + DCHK18** (MEC-CRYEQ-UP; D-KNOWNTS-IMPACT, D-RL8-REREAD, D-KILL5-NOW, D-SECT-AI) | today if a slot frees by 19:30, else after the window | light, `--mb 600`; about 1 h | CRYUP reuses CRYEQ's loader (frozen) |
| 5 | **DESKNUM part 1** (D-XSREL-FIELD, AUD-XSREL-4H, AUD-FPRED-SNAP) | today if a slot frees by 19:30, else after the window | light, `--mb 800`; under 1 h | 825 snapshot JSONs read one slot at a time |
| 6 | **SIGNAT** | after 01-01 02:00 (or today if all above finish early) | light, `--mb 1000`; about 1 h | 180 bn1h files streamed |
| 7 | **STOPBN** | after 01-01 02:00 | light, `--mb 1200`; about 1.5 h | per-symbol reads, as D-STOPCAP-ORDER |
| 8 | **DESKNUM part 2** (AUD-SRZ-HOLD-BN) | after 01-01 02:00 | light, `--mb 1200`; about 2 h | zone building per coin-year |
| 9 | **EDGE18** | after 01-01 02:00 | light, `--mb 1000`; about 1 h | BTC 5m read per year |

Every job that is still running at 20:15 UTC must be stopped by its own agent and resumed after 01-01 02:00 (nothing is left running into the scanner window). If a registration slips past 20:30, register the two later reads between 2027-01-01 02:00 and the first 2027 data they read (NYSE 2027-01-04 for DISCX; NFP 2027-01-08 for RELFUT) and disclose that nothing of 2027 was read.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **ES / NQ / ETF intraday before 2024-08** (1h or 5m, a vendor history; yfinance cannot serve it) | 50-200 MB | MEC-REL0830-ES, REP-D2FOMC-ES and REP-TFDISC-ES before 2024 (truly cross-regime: 2008, 2020, 2022) | medium |
| 2 | **ext 1h and cotx daily refresh through 2027** (carried; append, never overwrite) | 5-10 MB a month | REP-TFDISC-ES-L, MEC-RELDAY-ZN-L, the other 2027 reads | medium (yfinance's 730-day 1h window) |
| 3 | **Single-stock daily history since 2018** (MSTR, COIN, miners, NVDA) and an earnings calendar | KB-MB | MSTR-as-crypto across regimes (CRYEQ item 2), earnings nights in MEC-NQDISC-NVDA | medium |
| 4 | **FOMC calendar before 2017, CPI / NFP before 2020** (carried) | KB | RELFUT on 2000-2019 (about 470 release days, about 135 FOMC): power about 0.3 -> 0.8 | **medium-high now** (RELFUT is the only release programme the daily files could double) |
| 5 | **BTC 5m lake refresh after 2026-09-27** | small | MNT-WICKFADE-BTC's and any wick later read | low |
| 6 | **Disk** (carried, queue 000) and **off-disk option history copy** (carried) | - | every 2027 read; irreplaceable data | **high** |

## 10. Below the cut (kept for later rounds)

- A rate / FX / gold perp release rule: only after RELFUT and the user's choice.
- A single-stock open allowance by tier: only after MEC-NQDISC-NVDA and data gap 3.
- Short stock perps in the stress cluster: only after MEC-CRYEQ-UP.
- A replacement for the SRZ hold model outside its universe: only after AUD-SRZ-HOLD-BN.
- Pre-2024 intraday replications: only with data gap 1.

## 11. Caveats

- **Survival here licenses allowances, gate scopes, cluster membership, a cap prior and labels, not edges.**
- **DISCX's two IS years are 2024-26 only.** They add the April 2025 shock and a pre-perp year, not a pre-2020 regime (data gap 1).
- **Release and FOMC samples are small** (20-35 events per era; HO 4-12). Inconclusive is the likely outcome for REP-FOMCDAY-ZN and MEC-RELDAY-ES.
- **Futures daily bars are yfinance continuous front contracts.** Roll days can coincide with release days; the premise lists them and an arm drops them.
- **REP-D2FOMC-BN1H shares RELGAP's data.** Its target bar was not read, but its neighbour (14:00) was; disclosed.
- **AUD-XSREL-4H and AUD-FPRED-SNAP are one regime** (the live desk since 2026-11-15).
- **MNT-WICKFADE-BTC and PH-D2-NFP-2020 are priced as what they are**: an edge idea at 0.02 and a post hoc re-test at 0.03.

## 12. Raw idea index (72)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | futures overnight discovery of the ETF gap, 2024-26 | KEEP | REP-TFDISC-ES |
| R02 | crypto FOMC +60 .. +120 min bar, three eras | KEEP | REP-D2FOMC-BN1H |
| R03 | CPI / NFP days on rates futures | KEEP | MEC-RELDAY-ZN |
| R04 | FOMC days on rates futures, three eras | KEEP | REP-FOMCDAY-ZN |
| R05 | CPI / NFP days on FX and metals futures | KEEP | MEC-RELDAY-FXM |
| R06 | NVDA's gap left after the index future | KEEP | MEC-NQDISC-NVDA |
| R07 | equities on BTC up-stress days | KEEP | MEC-CRYEQ-UP |
| R08 | H-STOP1 cap posterior on Binance by era | KEEP | MEC-STOPCAP-BN |
| R09 | corrected house vs native 1d sigma | KEEP | OSA-SIG1D-NATIVE |
| R10 | futures discovery in 2027 H1 | KEEP | REP-TFDISC-ES-L |
| R11 | CPI / NFP days on equity index futures | KEEP | MEC-RELDAY-ES |
| R12 | Monday discovery by the Sunday futures session | KEEP | MEC-TFDISC-MON-ES |
| R13 | xs.v4 relative 4h band coverage | KEEP | AUD-XSREL-4H |
| R14 | predicted funding vs last print | KEEP | AUD-FPRED-SNAP |
| R15 | rates release days in 2027 H1 | KEEP | MEC-RELDAY-ZN-L |
| R16 | SRZ hold probability outside its universe | KEEP | AUD-SRZ-HOLD-BN |
| R17 | resting-limit wick fades | KEEP | MNT-WICKFADE-BTC |
| R18 | NFP release bar in 2020 | KEEP | PH-D2-NFP-2020 |
| R19-R29 | DISCX premise; RELFUT premise; FOMC window cost; known_ts impact census; rulelive daily re-read; kill option (5) now; 'ai' neighbours; relative-band field check; SIGNAT premise; STOPBN premise; wick-fade fill premise | D | D-DISCX-P, D-RELFUT-P, D-FOMCWIN-COST, D-KNOWNTS-IMPACT, D-RL8-REREAD, D-KILL5-NOW, D-SECT-AI, D-XSREL-FIELD, D-SIGNAT-P, D-STOPBN-P, D-WICKFADE-P |
| R30 | FX / metals / energy split | VAR | MEC-RELDAY-FXM |
| R31 | CPI-only / NFP-only | VAR | RELFUT arms |
| R32 | day after FOMC | VAR | REP-FOMCDAY-ZN |
| R33 | TLT / IEF cash-bond arm | VAR | MEC-RELDAY-ZN |
| R34 | 14:00 statement bar beside the 15:00 bar | VAR | REP-D2FOMC-BN1H |
| R35 | BTC / ETH only, equal weights | VAR | REP-D2FOMC-BN1H |
| R36 | TQQQ control | VAR | MEC-NQDISC-NVDA |
| R37 | IVV vs QQQ, 10:30 bar | VAR | REP-TFDISC-ES |
| R38 | post-holiday mornings | VAR | MEC-TFDISC-MON-ES |
| R39 | +2 sd, IVV / IWM / ETH | VAR | MEC-CRYEQ-UP |
| R40 | HAR-1d third sigma | VAR | OSA-SIG1D-NATIVE |
| R41 | MAE floors, cohort selector | VAR | MEC-STOPCAP-BN |
| R42 | bias-ledger multi-count | DUP | D-MR-9 |
| R43 | FOMC days on equity ETFs | DUP | MEC-FOMCDAY-ETF |
| R44 | sector clause before 2024 | DUP | REP-SECT-BN |
| R45 | crypto statement bar by era | DUP | RELGAP arm |
| R46 | stop cap exit order | DUP | D-STOPCAP-ORDER |
| R47 | paper-book funding | DUP | D-PB-1 |
| R48 | model ids of 31 sessions | DUP | AIREC |
| R49 | TradFi fail-closed cluster class | DUP | D-CRYEQ-CAP |
| R50 | xs.v4 1h q50 | DUP | AUDIT3 |
| R51 | 24h relative band | DUP | AUD-XSV4-REL24-L |
| R52 | sector momentum | DUP | registered |
| R53 | challenge CORE component signs | LOW | H-CH3D-2 contradicted |
| R54 | challenge pivot filter | LOW | no claim |
| R55 | ES off-hours sigma for perps | LOW | OSA-TFSESS-XFER |
| R56 | ETH wick arm extended | LOW | queue 9 only |
| R57 | ETF night effect via perps | COST | ~22 bp a day break-even |
| R58 | overnight-gap reversal on ETFs | COST | H-TF1 contradicted; round trip |
| R59 | FOMC second-hour direction on ES | POW | 19 meetings |
| R60 | MSTR-BTC spread | POW | 2026 only |
| R61 | TradFi per-symbol traits on stock 1h | POW | 4 series |
| R62 | 08:30 bar by half-year | POW | 5-6 per half |
| R63 | 2027-only crypto FOMC read | POW | 4 meetings |
| R64 | pre-2024 intraday release / FOMC / discovery | DATA | gap 1 |
| R65 | MSTR-as-crypto across regimes | DATA | gap 3 |
| R66 | releases before 2017 / 2020 | DATA | gap 4 |
| R67 | wick later read | DATA | gap 5 |
| R68 | mid stop budget across regimes | DATA | no 3 s data before 2026-11 |
| R69 | CME gap fill | EXH | E1 |
| R70 | VIX-TS as crypto conditioner | EXH | XMACRO |
| R71 | option monetisation around CPI / FOMC | EXH | OPTW / O6F |
| R72 | NFP-only re-test on bn1h 2021-26 | SEEN | RELGAP arm (re-routed to R18 on new data) |
