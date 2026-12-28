# Fact sheet: external intake, tail/hedge, execution, calendar, market-making, relative-value, forecast-model and META programmes

Conventions. IS = `llm_in_sample` (before 2026-07-01), HO = `clean_holdout` (from 2026-07-01). `[Lnnnn]` = line number in
`research/hypotheses_results.jsonl`. `[file §x]` = `research/reports/<file>`. Registration commit = the report's provenance
line where stated, otherwise the first commit adding `research/hypotheses_pending/<BLOCK>.yaml`. Numbers are copied from the
report or the result row; "not found" means the number was not located in either. "§3a" = RESEARCH_PROTOCOL §3a book-level
tier (IS one-sided p < 0.15, same sign in HO, judged by marginal contribution to the book). Book v1b / v1c = the walk-forward
joint book used as the benchmark at the time.

---

## INTAKE1: public strategy intake, batch 1

- **Family label:** `INTAKE1` (H-IN1-01..30, 30 ids) plus forward block `INTAKE1F` (H-IN1F-01..03, registered with INTAKE2).
- **Registration:** commit 5f87e7b, 2026-12-24, "written ~16:15 UTC before any INTAKE1 statistic" (`research/hypotheses_pending/INTAKE1.yaml` header). Report: `research/reports/intake1_2026-12-24.md`; program `research/programs/strategy_intake_2026-12-24.md` (62 sourced candidates, triage rubric).
- **Motivation / sources:** user request to search other systematic traders' public strategies and find the robust subset [INTAKE1.yaml header]. Batch 1 = the user's three CrackingMarkets strategies (X4 intraday volatility breakout, X6 swing breakouts, X3 NDX top-5 momentum) + five top-ranked web candidates: BTC long 22:00-00:00 UTC (Quantpedia, claimed Sharpe 1.58 on 2015-21), intraday momentum (Gao-Han-Li-Zhou "GHLZ"; Baltussen et al.), dual-VIX VIX2 (Zarattini-Mele-Aziz), month-end equity/bond rebalancing flows MEF, pre-FOMC drift [intake1 §Plain-language summary]. Author claims recorded at registration, e.g. X4 2018+ Sharpe 1.04, live Sharpe 1.58, max DD -32 % / -10.9 %; X6 gross 1h Sharpe 1.59, 10h 1.55, 2-day 0.21 on 40 futures [INTAKE1.yaml header].
- **Primary hypotheses:** no single block-level PRIMARY; the registration defines a *primary stream* per candidate: X4 H-IN1-01, X6 H-IN1-07..10 (k 1.0, 1h hold), X3 H-IN1-14, HOD H-IN1-18, IM H-IN1-20, VIX2 H-IN1-25, MEF H-IN1-27, pre-FOMC H-IN1-29 (high-VIX-gated equity), plus the book test H-IN1-30.
- **Inference (block rule):** IS supports iff mean > 0 and one-sided Newey-West p < 0.15 (§3a tier); IS contradicts iff mean < 0 with p(neg) < 0.05; HO supports iff mean > 0 with one-sided p < 0.05; "3a book candidate" also needs HO same sign. NW lags 5 (trading-day) / 7 (calendar-day) / 2 (monthly); event studies use event-level t. "No magic combination": ≥ 75 % of declared neighbourhood cells positive AND cell-average stream one-sided p < 0.15. DSR with N = 1,375 (1,119 prior trend/breakout trials + 256 INTAKE1 cells). Marginal test: stream scaled ex ante to 10 % (trailing 120-d sd), added to Book v1b at weight 1/√3; paired stationary bootstrap (block 20 d, 2,000 reps); walk-forward gate (on only while expanding past p < 0.15) [INTAKE1.yaml lines 52-70].
- **Priors:** 0.1-0.5 (MEF 0.3, VIX2 0.4, X3 0.5, X4 0.2, HOD 0.15) [registry].
- **Data:** BlackBull 1m RTH CFDs NAS100 (601 days), SPX500 (623), XAUUSD (755), USOIL.F (720, 42 HO); ETF 5m (56 HO days), ETF 1h (718 days); crypto majors (Binance 1m, Bybit costs); yfinance daily (IVV, TLT, VIXY, ^IRX, QQQ, QQQE...); PIT NDX membership (MIT change files). IS spans by stream: MEF 2002-10-01..2026-06-30; VIX2 2011-02-22..; X3 2010-02-01..; X4 2022-10-10..; HOD 2021-01-01..; HO 2026-07-01..2026-12-21/22 [intake1 §Candidate detail; L2923-L2984].
- **Key numbers** (IS / HO) [intake1 §Verdicts]:
  - H-IN1-27 MEF: Sharpe 0.53 (NW t 2.725, p 0.0032), 291 episodes, hit 59 % [L2977] / HO Sharpe 0.4097, t 0.2441, p 0.4037, same sign [L2978]. IS supports (3a candidate) / HO inconclusive. Neighbourhood H-IN1-28 10/10 > 0, avg p 0.0003 [L2979].
  - H-IN1-25 VIX2: excess Sharpe 0.81 (t 3.33, p 0.0004), max DD -31 %, worst day -13.45 % [L2973] / Sharpe -0.7735 (t -0.6075, 122 d) [L2974]. IS supports / HO inconclusive (sign flip). Neighbourhood 25/25 (Sharpe 0.75-0.88) [L2975].
  - H-IN1-14 X3: excess Sharpe 0.74 (t 3.15, p 0.0008), CAGR excess 13.7 %, max DD -59 % [L2951] / Sharpe -1.7052 (115 d) [L2952]. Does not beat QQQ buy-and-hold (Sharpe 0.92); survivorship gauge: covered EW - QQQE +1.7 %/yr (t 3.0), survivors - PIT +22.5 %/yr (H-IN1-17) [L2957].
  - H-IN1-01 X4 1m CFD book: -0.0102 R/day, Sharpe -0.2276, NW t -0.4706 [L2923] / +0.0342, t 0.4689 [L2924]; neighbourhood 2/12 positive (contradicts) [L2927]; low-vol filter F1 kept - removed -0.1098 R/trade, p(neg) 0.011 (contradicts) [L2931]. NAS100 per-market +0.0702 R/day, p 0.0524 (3a per-asset lead) [L2925].
  - H-IN1-09/10 X6 CFD: gross Sharpe 1.8706 (t 2.886) [L2941], net Sharpe 0.3798 (t 0.5853, p 0.279) [L2943]; HO net +0.0806 R/day (p 0.113, 37 days) [L2944]. Net neighbourhood CFD 17/20 positive, avg p 0.130 (after a disclosed post-first-run fix) [L2947]. Crypto X6 net -0.0034 R/day (t -1.15) [L2939].
  - H-IN1-18 BTC 22-24 UTC: net -10.9 bp/day (t -5.91) [L2959] / -22 bp (t -3.27) [L2960]: contradicts / contradicts.
  - H-IN1-20..24 intraday momentum: net t -4.9 to -12.4 IS, all contradicts; H-IN1-21 and -23 also contradict in HO [L2963-L2972].
  - H-IN1-29 pre-FOMC: gated +14 bp (11 events, t 0.55), all +11 bp (26, t 0.80) [L2981]: inconclusive.
  - H-IN1-30 marginal to Book v1b: MEF +0.13 Sharpe (p 0.127; gated +0.11; max DD -16.7 % -> -15.1 %; HO gain -0.34); VIX2 +0.18 (p 0.071; HO gain -0.80); X6 CFD 10h (post-hoc) +0.39 (p 0.065; HO +1.33) [intake1 §Marginal contribution; L2983-L2984].
- **DSR (N = 1,375):** MEF 0.22, VIX2 0.43, X3 0.36, X6 CFD net 0.003, X4 ≈ 0, HOD ≈ 0 [intake1 §Verdicts].
- **§3a:** MEF only full survivor (IS p < 0.15, HO same sign, helps the book); VIX2 fails on HO sign; X6 CFD 10h is a post-hoc lead [intake1 §What survived].
- **Conclusion:** "Of 62 public candidates and eight tests, one new stream qualifies for the book: MEF. Two more are worth forward reads: VIX2, and the X6 CFD 5-10 hour breakout" [intake1 §Bottom line].
- **Deviations / mistakes disclosed:** X6 neighbourhood averaging fixed after the first number (p 0.81 -> 0.130); H-IN1-13 random-entry null flawed (keeps realised side); VIX2 lag-0 look-ahead row discarded; YAML parsed ticker "ON" as boolean; registered ex-ante scaling explodes for intermittent streams (floored variant disclosed) [intake1 §Mistakes].
- **Backtests:** MEF (IVV/TLT, 5 sessions before month end, 10 % vol per leg), VIX2, X3, X4, X6; see `backtests_intake_tail_mm_rv.csv`. Combined information table: Book v1b 0.94 (IS 0.92, HO 1.43, max DD -16.7 %); + MEF 1.13 (HO 1.09, DD -14.9 %); + VIX2 1.12 (HO 0.63); + both 1.29 (HO 0.48, DD -13.5 %); MEF-VIX2 corr -0.05 [intake1 §Marginal contribution].

### INTAKE1F: forward reads (registered in the INTAKE2 commit)

- H-IN1F-01 MEF-F (prior 0.3), H-IN1F-02 VIX2-F (prior 0.35), H-IN1F-03 X6F (prior 0.2, explicitly "POST-HOC spec", 300/600-min holds on 9 yfinance futures/FX proxies). Forward window 2026-12-25 .. 2027-06-24, single read on 2027-06-24 with §3a rules plus marginal test vs forward Book v1b marks; frozen spec `research/reports/intake2_2026-12-24/intake1f_frozen_spec.json` (frozen marginal scales: MEF 7.95 %, VIX2 23.2 %, X6F 2.10 R IS annual vol) [intake2 §Forward marker]. No result rows yet (not started at report time) [registry; c_in1 dump].

## INTAKE2: public strategy intake, batch 2

- **Family label:** `INTAKE2` (H-IN2-01..18, 18 ids). Registration commit 33c0046, 2026-12-24 (also holds INTAKE1F). Report `research/reports/intake2_2026-12-24.md`.
- **Sources:** pre-holiday effect (Hansen-Lunde), growth-trend timing GTT (Philosophical Economics; ALFRED UNRATE/PAYEMS vintages), VAA-G4 (Keller-Keuning; Allocate Smartly), Carver stock/bond relative-momentum tilt CT, quarter-hour order imbalance QH (Kim-Hansen, post-cutoff paper; flow_3s lake), 42-cell crypto calendar/clock family CAL [intake2 §Plain-language summary].
- **Primary hypotheses:** per-candidate primaries: H-IN2-01 (PH IVV W1), H-IN2-04 (VAA Sharpe > 60/40), H-IN2-07 (CT tilt - fixed), H-IN2-10 (QH slope), H-IN2-13 (GTT beats SMA timing), H-IN2-16 (CAL ≥ 1 discovery), book test H-IN2-18. No block-level PRIMARY.
- **Inference:** block rule as INTAKE1; nulls side-randomised or time-shifted; CAL uses Benjamini-Hochberg q 0.10 and Romano-Wolf; DSR N = 1,497 [intake2 §Batch-2 verdicts; INTAKE2.yaml line 76].
- **Priors:** 0.1-0.4 (PH 0.3, GTT 0.4, CAL 0.15) [registry].
- **Data:** IVV / ^GSPC (1970-), IVV TR 2000+, S&P price index 1961-2026H1 (GTT), VAA ETFs 2004-10+, CT 2005-08+, flow_3s 8 coins Nov-Dec 2026 (all HO; mean day 65 % coverage), Binance/Bybit 1h crypto for CAL [intake2 §Candidate detail].
- **Key numbers** (IS / HO):
  - H-IN2-01 PH: +10.3 bp/event (236 events, t 1.72, p 0.043), ^GSPC 1970-2002 +15.0 bp (t 3.0), 2003-26H1 +13.4 bp (t 2.3) [L2985] / -27.8 bp (3 events, t -2.97) [L2986]: supports / contradicts (3 events, flagged).
  - H-IN2-02 PH vs random days: obs +10.3 vs null +1.5 bp, p 0.108 [L2987]. H-IN2-03 neighbourhood 15/15, avg p 0.003 [L2989].
  - H-IN2-04 VAA Sharpe 0.62 vs 0.65 (diff -0.0287, p 0.56) [L2991]; H-IN2-06 neighbourhood 1/12 beat 60/40: contradicts [L2995].
  - H-IN2-07 CT: +0.8 %/yr (t 0.975, p 0.165), Sharpe 0.68 vs 0.64 [L2997]: inconclusive.
  - H-IN2-10..12 QH (HO only): slope +0.0009 (t 0.05, 44 days) [L3004]; strategy net t -4.88, 4/12 cells positive: HO contradicts [L3008].
  - H-IN2-13 GTT: +1.12 %/yr (t 1.22, p 0.111) since 1961; IVV TR 2000+ +3.0 %/yr (p 0.024) [L3009] / HO no switches [L3010]; H-IN2-14 placebo p 0.04 [L3011]; H-IN2-15 neighbourhood 11/12, avg p 0.23 [L3013].
  - H-IN2-16 CAL: 0/42 cells pass BH q 0.10 (min q 0.376), Romano-Wolf 0: contradicts [L3015]. US first hour -6.2 bp (placebo p < 0.001, 8/8 coins, HO -6.1 bp) fails BH and cost.
  - H-IN2-18 book: no stream earns a place; floored gains PH +0.03 (p 0.40), VAA +0.04, CT -0.09, GTT +0.12 (p 0.09, HO -0.59) [intake2 §Marginal; L3019-L3020].
- **DSR (N = 1,497):** PH daily 0.05; all others < 0.1 or n/a.
- **§3a:** none ("No primary is both a §3a candidate and a book improver") [intake2 §Marginal].
- **Conclusion:** "Across 14 public candidates in two batches, MEF is still the only stream that qualifies for the book"; leads: GTT, pre-holiday, maker-only short-US-first-hour [intake2 §Bottom line, §What this changes].
- **Deviations:** PAYEMS replaced INDPRO/RRSFS (FRED-MD download timeouts); Bybit index conversion bug fixed before recording; H-IN2-01 HO verdict rests on 3 events [intake2 §Mistakes].

## INTAKE3: external strategies, batch 3 (named-payer screen)

- **Family label:** `INTAKE3` (18 confirmatory H-IN3-01..13, 14a..e + 5 descriptive D-IN3-1..4, D-IN3-R). Registration commit 6e3ae84, 2026-12-27 [intake3 §Provenance]. Report `research/reports/intake3_2026-12-27.md`. 46 result rows.
- **Motivation / payers (as registered):** 12 candidates screened, 4 families with a named measurable payer tested [intake3 §1]: (1) dealer gamma GEX from Deribit taker flow -> realised vol (Ni-Pearson-Poteshman-White 2021 RFS; Barbon-Buraschi 2021; Glassnode/Deribit notes; payer = dealers' delta hedge); (2) net buying pressure -> IV reversal (Bollen-Whaley 2004; Alexander-Deng-Feng-Wan arXiv 2109.02776; payer = vega buyers paying dealers); (3) commodity skewness premium (Fernandez-Perez-Frijns-Fuertes-Miffre 2018 JBF; payer = lottery-seeking speculators); (4) vol-control fund rebalancing (S&P DJI risk-control methodology; payer = vol-control funds at the close). Data-blocked: basis-momentum (Boons-Prado 2019), token unlocks, kimchi premium.
- **Primary hypotheses:** none designated as PRIMARY; all 18 confirmatory ids form one BH family.
- **Inference:** IS supports = registered sign, one-sided p < 0.05 (both assets same sign); BH q 0.10 over the 18 IS p-values; Driscoll-Kraay / HAC OLS for panel slopes; side-randomised and circular-shift placebos; book test = walk-forward-gated fourth v1c cluster (A4 construction); DSR N = 1,539 (1,497 + K_IN3 42) [intake3 §2, §3].
- **Priors:** 0.02-0.05 [registry].
- **Data:** Deribit ticks with aggressor side 2024-11-21.. (IS 546 days, HO ~170 days), DVOL (lake); futures panel 20 commodities / 24 financial futures 2001/2005-2026, COT; ^GSPC, ^STOXX50E, ES 1990-2026 [intake3 §1, §3].
- **Key numbers** (IS / HO) [intake3 §2]:
  - H-IN3-01 GEX -> RV: slope +15.2 (DK t +1.36), wrong sign [L3645] / +33.8 (t +1.38) [L3646]: inconclusive / inconclusive.
  - H-IN3-03 M-GEXP perp rule: -18.7297 bp/trade net, 865 trades, daily t -2.88, gross -3.73 bp [L3649] / -19.91 bp (306 trades, t -3.35) [L3665]: contradicts / contradicts.
  - H-IN3-04 M-GEXV short 1-d straddle on long-gamma days: -0.21 % CAP/day (326 days, t -4.2266) [L3650] / -0.38 % (112, t -4.979) [L3666]: contradicts / contradicts.
  - H-IN3-05 NBP reversal: +0.0005 (t +0.4947), wrong sign [L3652]; D-IN3-4 contemporaneous NBP -> ΔlogDVOL +0.0041 (t 4.43) replicates Alexander et al. [L3684].
  - H-IN3-06 M-NBP straddle: -0.17 % CAP (254 days, t -3.535) [L3651] / -0.28 % (87, t -4.4965) [L3667]: contradicts / contradicts.
  - H-IN3-07 FSKEW commodities: Sharpe -0.23 (t -1.0793) [L3653] / -0.89 [L3669]: inconclusive.
  - H-IN3-08 FSKEW-FIN: Sharpe +0.26 (t 1.1697, p 0.121) [L3654] / +0.72 (t 0.8343) [L3670]: inconclusive / inconclusive, §3a flag = true.
  - H-IN3-09 speculators overweight high-skew: Spearman -0.2036 (240 months, t -5.8365) [L3655]: contradicts.
  - H-IN3-10 VCF: +0.003 (t 0.1649) [L3656] / -0.1584 (t -6.0679) [L3672]: inconclusive / contradicts.
  - H-IN3-13 M-VCF ES trade: +0.3 bp/trade (1,016 trades, t 0.082) [L3659] / -46 bp (20 trades, t -1.4653) [L3675].
  - H-IN3-14a..e book: gate never opened; WF alt Sharpe 1.3916 vs base 1.3958 IS (Δ -0.004 empty-cluster artefact), HO Δ 0 [L3660-L3664, L3676-L3680]. Exploratory unregistered FSKEW-FIN book test Δ -0.06 IS (p 0.61), -0.31 HO.
- **BH:** 0 of 18 discoveries (smallest p 0.12, every q ≈ 1.0). **DSR:** every stream ≈ 0 (best SR FSKEW-FIN 0.26) [L3683].
- **Conclusion:** "nothing earns a place, and no forward read is warranted ... naming a payer is not enough"; D-IN3-R forward-read list empty [intake3 §Plain-language summary; L3685].
- **Deviations:** Driscoll-Kraay grouping bug caught before recording; VCF placebo shift grid 252×k instead of registered "21 .. 252 x k"; FSKEW-FIN book test exploratory [intake3 §4].

## COMPA: academic / institutional complements to Book v1b (+ COMPA_F forward read)

- **Family labels:** `COMPA` (H-COMPA-01..26) + `COMPA_F` (H-COMPA-F1); 27 ids. Registration commit 7d2be92, 2026-12-24 ("written before any statistic"); COMPA_F commit 2f11574, 2026-12-24 (post-hoc selection disclosed, before any forward day) [compa §Registration]. Report `research/reports/compa_2026-12-24.md`; program `research/programs/complements_academic_2026-12-24.md` (34 candidates).
- **Motivation (as registered):** strategies that should do well when trend following does badly, plus one trend enhancer: FVAL futures value (Asness-Moskowitz-Pedersen 2013), FXC currency carry and dollar carry (Koijen et al. 2018; Lustig et al. 2014), BABF betting-against-beta in futures (Frazzini-Pedersen 2014), TAUC Treasury auction cycle (Lou-Yan-Zhang 2013; payer = primary dealers absorbing supply), TME Treasury month-end index extension (Hartley-Schwarz 2019; payer = index-benchmarked duration buyers / insurers), FOMCC even-week FOMC cycle (Cieslak et al. 2019), DYNT dynamic trend (Goulding-Harvey-Mazzoleni 2023) [compa §Plain-language summary, §TME].
- **Primary hypotheses:** per-family primary streams H-COMPA-01 (FVAL), -05 (FXC-XS), -06 (FXC-USD), -09 (BABF), -12 (TAUC), -16 (TME), -19 (FOMCC), -22 (DYNT) and the book test -26; no block-level PRIMARY.
- **Inference:** IS supports = mean > 0 and one-sided NW p < 0.15; HO supports needs the IS pass and HO p < 0.05; neighbourhood rule; side-randomised / permutation / date-shift nulls; DSR N = 1,597 (conservative all-registry N = 3,100 also reported); marginal test as INTAKE1 (intermittent streams TAUC / TME / FOMCC judged on the floored scaling, declared before the run) [compa §Verdicts, §Marginal].
- **Priors:** 0.15-0.5 (TME 0.35, DYNT 0.5, FOMCC 0.15) [registry].
- **Data:** TRENDSR futures panel (43 markets, yfinance continuous futures from 2000, cash-index proxies earlier, roll-cleaned); OECD 3-month rates (9 currencies) + ESTR / SONIA (FRED CSV); US Treasury auctions 1979..2026-10-22 (fiscaldata). IS spans: FVAL 1992-03-31.., FXC 2000-10-31.., BABF 1991-04-30.., TAUC 2000-07-31.., TME 2000-11-27.., FOMCC 2017-01-31.., DYNT 1988-05-31.., all to 2026-06-30; HO 2026-07-01..2026-12-22 (TAUC to 2026-10-28) [L3085-L3134].
- **Key numbers** (IS / HO) [compa §Verdicts]:
  - H-COMPA-16 TME (last 3 trading days, ZF / ZN / ZB equal risk): net Sharpe 0.9301 (NW t 4.7899, p 8.5e-07), gross 1.12, costs x1.5 0.83, 2019+ 0.82 (p 0.011), 308 month-ends, 64 % of months positive [L3115] / Sharpe -2.7718 (t -1.6741, p(neg) 0.048; 4 of 5 month-ends lost) [L3116]: supports / **contradicts**. H-COMPA-17 random-window placebo p < 0.001 [L3117]; H-COMPA-18 neighbourhood 12/12, avg t 4.59 [L3119].
  - H-COMPA-01 FVAL: Sharpe -0.1712 (t -1.0679) [L3085] / 2.6119 (p 0.024, not counted because IS failed) [L3086]; neighbourhood 0/12, contradicts [L3089]; H-COMPA-04 corr with momentum -0.2332 and with V11 -0.2058, supports [L3091].
  - H-COMPA-05 FXC-XS Sharpe -0.1464 [L3093]; -06 dollar carry 0.0303 [L3095]; -08 neighbourhood 0/12, contradicts [L3099].
  - H-COMPA-09 BABF Sharpe -0.0608 (t -0.4068) [L3101].
  - H-COMPA-12 TAUC net Sharpe -0.1467 (gross 0.34, p 0.04) [L3107]; -13 beats shifted calendars p 0.004 [L3109]; -15 without month-end days Sharpe -0.5832 (t -3.0167), contradicts [L3113].
  - H-COMPA-19 FOMCC Sharpe -0.4093 (t -1.25) [L3121]; -20 placebo p 0.923, contradicts [L3123].
  - H-COMPA-22 DYNT Sharpe 0.4723 (t 2.5199, p 0.0058), tier3a true, DSR 0.3323 [L3127] / 0.5213 [L3128]; -23 vs static trend +0.0762 Sharpe (bootstrap p 0.35) [L3129]; -25 neighbourhood 3/12, contradicts [L3133].
  - H-COMPA-26 marginal to Book v1b: TME +0.28 (p 0.003; gated +0.27; 0.91 -> 1.19; max DD -16.7 % -> -15.8 %; CVaR95 -1.25 % -> -1.40 %; HO gain -1.60); DYNT +0.06 (p 0.27); all others negative (FVAL -0.20, FXC-XS -0.20, FOMCC -0.31, TAUC -0.14, BABF -0.10, FXC-USD -0.06) [compa §Marginal; L3135-L3136]. Over Book v1b + MEF, TME still +0.24 (p 0.015); TME-MEF corr 0.04.
- **DSR (N = 1,597):** TME 0.91 (0.88 at N = 3,100), DYNT 0.33 (0.27), others ≈ 0.
- **§3a:** none. TME earns a place by the book test but is not §3a because its HO is negative [compa §Bottom line].
- **Conclusion:** "No new stream earns a §3a place today. TME is the strongest lead any intake has produced ... but its holdout is negative, so forward data decides" [compa §Bottom line].
- **Forward read H-COMPA-F1 (TME-F):** prior 0.35; H-COMPA-16 spec unchanged; public yfinance daily ZF / ZN / ZB; window 2026-12-25 .. 2027-06-30, read on/after 2027-07-01 (7 month-ends); reconciled with the research stream (corr 0.99999995 over 2025-06..2026-11); not started at report time; no result rows [compa §What this changes; registry].
- **Flags:** (i) `intake1.common.verdict_3a` docstring says HO "supports" needs the IS pass but the code does not check it; COMPA applied the registered text (FVAL HO p 0.024 recorded inconclusive), INTAKE1 / INTAKE2 rows "may have used the unguarded function" (no INTAKE1/2 HO "supports" exists, so no recorded verdict is affected) [compa §Mistakes 2]; (ii) 6J bad print -90 % on 2001-12-17 in the shared futures panel (enters DYNT only); (iii) auction data end 2026-10-22, TAUC HO 84 days [compa §Mistakes].
- **Backtests:** TME, DYNT, FVAL in the backtest table.

## COMPB: practitioner / crypto-native complements to Book v1b (+ COMPB_F forward read)

- **Family labels:** `COMPB` (27 ids: H-CB-ST1..4, SX1..6, XV1..4, KP1..4, CB1..4, LS1..4, M1) + `COMPB_F` (H-CB-F1). Registration commit 01b3d12, 2026-12-24; COMPB_F commit 1e016c9, 2026-12-24 [compb §header]. Report `research/reports/compb_2026-12-24.md`; program `research/programs/complements_practitioner_2026-12-24.md` (33 candidates).
- **Sources / payers:** CryptoQuant (Coinbase premium CBP), Glassnode, Keyrock, BitMEX (new-listing report), Four Pillars, Presto Labs, onekey / Hummingbot funding-arbitrage guides, Kaiko, Blockscholes; paywalls not bypassed [compb §Plain-language summary]. Blocks: STBL (stablecoin-supply gate on the crypto sleeve), SAX (spec A execution enhancers: maker exits, funding timing, 12 entry gates), XVF (Bybit vs Binance funding spread; payer = venue funding segmentation), KIMP (Upbit vs Binance kimchi premium; Korean flow), CBP (Coinbase premium rules), LIST (short new Bybit perp listings; listing supply overhang).
- **Primary hypotheses:** block primaries named in titles: H-CB-ST1 "STBL primary", H-CB-XV1 "XVF primary", H-CB-XV2 (U2 primary cell), H-CB-KP1 "KIMP KF primary", H-CB-KP2 "KIMP KZ primary", H-CB-CB1 (CBP combined book), H-CB-LS1 "LIST primary"; SAX H-CB-SX1..3; book test H-CB-M1.
- **Inference:** IS supports = mean > 0 and one-sided p < 0.15; HO supports = p < 0.05 (IS-pass guard added after results commit 5d85463); SAX gate family BH q 0.10 and Romano-Wolf; DSR N = 1,932; marginal test as INTAKE1 (enhancers via `bookv1.spec.compose`, reconciliation corr 1.000) [compb §Verdicts, §Marginal].
- **Priors:** 0.1-0.6 [registry].
- **Data:** Upbit, Coinbase, Binance spot daily candles, KRW=X (1 MB public); DefiLlama stablecoin supply (single revisable vintage, 2-day lag); Bybit listings 2024-12..; RELX Binance funding archive (to 2026-12-01); Binance USD-M 1m path proxy; CBP / KIMP IS 2017-08-18..2026-06-30, HO to 2026-12-24 [compb §Candidate detail; L3049-L3066].
- **Key numbers** (IS / HO) [compb §Verdicts]:
  - H-CB-CB1 CBP combined book: Sharpe 0.4966 (NW t 1.4586, p 0.0723), 74 events [L3057] / 1.1029 (t 0.8109; 2 events) [L3058]: supports (3a) / inconclusive. CB3 neighbourhood 9/9, avg t 2.16 [L3061]; CB4 random-entry null p 0.225 [L3063]. The source's sample runs to 2026-12-07, so the HO overlaps the author's selection.
  - H-CB-KP1 kimchi flip long: +2.2 %/event (126 events, t 2.9658) [L3049] / -2.2 % (8 events, t -1.1855) [L3050].
  - H-CB-LS1 short new listings (from day 2, H 30): daily-book Sharpe 0.408 (t 0.6737); events +13.53 % (302) [L3065] / Sharpe 1.5755 (t 1.4871); events +18.15 % (27) [L3066]. LS4: 23.5 % of listings higher on day 30, median -33 % [L3071]; worst book day -83 % (2025-10-15).
  - H-CB-XV1 XVF U1: Sharpe 0.2981 (t 0.4963); funding +0.95 bp/day, price -0.11, costs -0.77 [L3041] / Sharpe -2.5597 [L3042]; XV2 U2 -14.4 bp/day (t -10.64) / -7.4 (t -7.84): contradicts / contradicts [L3043-L3044]; XV4 direction null p < 0.002 [L3047]; maker-both-legs sensitivity Sharpe 1.26 (t 1.94).
  - H-CB-ST1 stablecoin gate: Book v1b Sharpe 1.4670 -> 1.2275 (gain -0.2395, p(<=0) 0.895) [L3021] / 1.4273 -> 0.2735 [L3022]; ST2 0/8 cells, contradicts [L3023].
  - H-CB-SX1 maker exits: +0.00002 R/trade (15-min timeout, fill 95 %) IS; HO first recorded supports [L3030], corrected to inconclusive [L3137]. SX2 funding timing +0.0004 R (p 0.0252) / +0.0010 R (p 0.0057): supports / supports, immaterial (+0.0006 book Sharpe) [L3031-L3032]. SX3 HO corrected to inconclusive [L3138]. SX4 gate discoveries: weekend -1.2963 R (BH q 0.0189, RW 0.038, 118 trades), expiry Friday -1.02 R (q 0.033) [L3035]; SX5 both flip sign in HO [L3038]; SX6 gated book +0.1038 Sharpe (p 0.0405) / -0.6863 [L3039-L3040].
  - H-CB-M1: none earns a place under registered scaling; CBP floored +0.21 (p 0.13; HO +0.33), registered -1.64 (intermittent-stream scaling artefact) [compb §Marginal; L3073-L3074].
- **DSR (N = 1,932):** CBP 0.02, KIMP KF ≈ 0.0, XVF U1 0.003, LIST 0.001.
- **§3a:** CBP only, sent to forward read H-CB-F1.
- **Conclusion:** "no new stream or enhancer earns a place in Book v1b under the registered rules. CBP is the one §3a candidate and is on a forward read"; every tested stream has |corr| < 0.1 with the book [compb §Bottom line].
- **Forward read H-CB-F1 (CBP-F):** prior 0.25; 26 weeks; read on/after 2027-06-24; not started; no result rows [compb §Forward read].
- **Integrity correction:** holdout guard missing in `compb.common.verdict_trade` and inline SX3 / SX6 rules; CORRECTION rows appended for H-CB-SX1 and H-CB-SX3 (HO supports -> inconclusive) [L3137, L3138]; LIST daily book first marked as a daily-rebalanced short (fixed before recording; Sharpe 0.21 -> 0.41); G02 identical to G01, kept in the BH family [compb §Mistakes].

## PAPERX: paper-survival classifier and three low/mid-frequency candidates

- **Family labels:** `PAPERX_TS` (H-PAPERX-1..4), `PAPERX_TOM` (-5..7), `PAPERX_BAB` (-8, -9), `PAPERX_F` (F1..F3); 12 ids. Registration commit c02f63f, 2026-12-17; H-PAPERX-1..9 "written before any return was computed; F1..F3 written after the results" (post hoc) [paperx header]. Report `research/reports/paperx_2026-12-17.md`.
- **Motivation:** user request to find papers with a higher chance of working, classify them and confront them with our rules. Phase 1: a nine-feature unit-weight checklist (mech, second_moment, hurdle, replicated, decay(-), cost_ok, venue_match, dof_low, hf(-)) calibrated on 43 published claims already tested (14 survived): AUC 0.83 (bootstrap 95 % CI 0.70-0.94); score ≥ 5 survived 13/23 (57 %), ≤ 4 survived 1/20 (5 %); volatility/risk/microstructure claims survived 11/20 vs direction claims 3/23 (Fisher p 0.008); documented decay 7 % vs 46 % survival (p 0.015) [paperx §Bottom line, §Phase 1]. Phase 2 sources: Hurst-Ooi-Pedersen 2017 TSMOM; McConnell-Xu 2008 / Etula 2020 turn of the month; Frazzini-Pedersen 2014 BAB with Novy-Marx-Velikov 2022 check.
- **Primary hypotheses:** per-family: H-PAPERX-1 (TSMOM all), H-PAPERX-5/6 (TOM), H-PAPERX-8 (BAB FP). Classifier ex-ante probabilities 0.25 / 0.42 / 0.25.
- **Inference:** NW(10) one-sided tests at 5 %; holdout read once; execution lag 2 (signal close t, trade close t+1); costs per side TradFi 2.75 + 2 bp, crypto 5.5 + 2 bp; DSR for M_all at N = 7 and N = 30; CSCV PBO over 6 variants [paperx §Phase 2].
- **Priors:** 0.15-0.7 [registry].
- **Data:** 14 underlyings of the Bybit TradFi perps (ETF/FX proxies) + BTC/ETH, 2000-2026H1 IS; QQQ/IWM 1999/2000-2026H1; 23 Bybit crypto perps weekly (survivor universe); HO 118 days (TradFi) / 168 days (crypto) [paperx §Phase 2, §Limitations].
- **Key numbers** (IS / HO):
  - H-PAPERX-1 TSMOM M_all: ann. return 3.78 %, vol 11.32 %, Sharpe 0.3342, t 1.7658, p 0.0387, max DD -0.3568 [L2028] / Sharpe -1.1104, t -0.7159 [L2029]. Row verdicts supports / contradicts; report: "inconclusive: holdout sign lost, |t| < 1" under the registered criterion [paperx §Verdicts].
  - H-PAPERX-4 convexity: return-squared coefficient t 3.6335 [L2034].
  - H-PAPERX-5 TOM difference: +3.2 bp/day (t 0.6909) [L2036] / +47.9 bp/day (t 2.0475) [L2037] (GLD shows +55.7, t 2.13: market-wide, not the mechanism).
  - H-PAPERX-8 BAB FP: ann. return 43.0 %, vol 33.46 %, Sharpe 1.2851, t 2.8222, max DD -0.5756 [L2042] / Sharpe -1.3217, t -0.9676 [L2043]; dominance loading t 6.1 IS, t 12 HO.
- **DSR:** TSMOM M_all 0.82 at N = 7, 0.67 at N = 30; PBO 0.32; BAB t 2.8 below the HLZ t = 3 hurdle.
- **§3a:** not evaluated (programme predates the §3a tier).
- **Conclusion:** "none of the three best low/mid-frequency candidates is supported under the protocol ... Getting 0 of 3 is unremarkable at those odds" [paperx §Bottom line].
- **Forward reads:** H-PAPERX-F1 TSMOM 12 months from 2027-01-05 (prior 0.25), F2 BAB 26 weeks from 2026-12-22 (0.15), F3 TOM 12 month turns from 2026-12-31 (0.10); no result rows [paperx §Forward tests].
- **Inconsistency flag:** result rows L2029, L2031, L2033, L2043, L2045 record HO "contradicts" (sign flip, p 0.76-0.85) while the report's registered-criterion column says inconclusive.

## STRANGE-1: scheduled flows with a named payer in crypto perps

- **Family label:** `STRANGE1` (H-STRANGE1-1, -2, C01..C17, M1..M6; D-STRANGE1-P, D-STRANGE1-DB): 27 ids. Registration commit 74f1d9c, 2026-12-27, "before any STRANGE1 return, taker-imbalance or OI-change statistic" (only data coverage and feature-only funding counts seen) [strange1 §Provenance]. Report `research/reports/strange1_2026-12-27.md`. 52 result rows.
- **Motivation / payers:** clock-scheduled flows where the payer's position is known in advance: traders dodging/harvesting funding around 00/08/16 UTC settlements (sign and size of funding), option/futures holders around Deribit Friday 08:00 and CME BTC expiries (expiring option volume; CME leveraged-funds short), spot-ETF multi-asset holders rebalancing at month-end (BTC MTD excess over equities). Built because INTAKE2 failed the unconditional clock cells; every cell is conditional on the payer [strange1 §Plain-language summary].
- **Primary hypothesis:** **H-STRANGE1-1 (PRIMARY)**: "at least one scheduled-flow cell (funding settlement, expiry, rebalance) is a discovery that keeps its sign in the holdout"; prior 0.08. Secondary H-STRANGE1-2 (TRADEABLE): a monetisation stream passes §3a net of taker costs and raises Book v1c walk-forward; prior 0.03.
- **Inference / discovery rule:** BH q < 0.10 over 23 cells AND Romano-Wolf p < 0.10 AND same sign on the second venue/asset AND walk-forward sign stability AND placebo; Driscoll-Kraay slopes; bootstrap t; IS contradicts = opposite sign p < 0.05; HO supports = registered sign p < 0.05; HO contradicts = opposite sign p < 0.10; DSR at N 65 and N 105 [strange1 §1].
- **Data:** Binance funding/1m (18 coins; 114,056 settlement-coin events; 3,877 IS / 349 HO HIGH settlement times; funding ends 2026-11-30), Bybit (111,039 events; 4h OI), Binance 5m OI, Deribit option volume (max pain by volume proxy; ETH from 2024-11), CME TFF leveraged funds, BTC month-ends (35 BTC / 28 ETH) [strange1 §3, §5].
- **Key numbers** (IS / HO) [strange1 §1]:
  - H-STRANGE1-1: 0 discoveries; min BH q 0.6536, min RW p 0.661 [L3550] / [L3552]: **contradicts / contradicts**.
  - H-STRANGE1-2: no stream passes §3a; M5 IS mean > 0 [L3551, L3553]: inconclusive / inconclusive.
  - C02 pre-60m drift against payer +0.011 sigma (t 0.70) [L3506]; C07 slope on payment size +0.039 (t 1.53, p 0.063) [L3516]; C08 slope post-60 +0.029 (t 0.99) / +0.240 (t 2.26, HO supports, mechanical) [L3518-L3519].
  - C11 Binance OI dodge wrong sign (+0.0001, t 0.55); Bybit 4h second venue -0.0017 (t -2.42) [L3524].
  - C13 Deribit 72 h drift to volume max pain +0.2458 sigma (t 1.2387, 54 events, 6/6 years) [L3528]; C17 month-end ETF rebalance -0.0518 (t -0.20) / +0.5829 (t 3.89, 5 month-ends) [L3536-L3537].
  - M1 pre-leg net -14.0 bp (t -9.30) / -16.1 bp (t -4.69); M2 -14.1 bp (t -8.37) / -11.5 bp; M3 harvest -13.7 bp (t -5.86) / -20.8 bp: all contradicts / contradicts [L3538-L3543]. M5 max-pain hold +33.1 bp/72 h (t 0.67) [L3546]; M6 -22.8 bp (t -1.76) / +14.4 bp (t 2.72, 5 events) [L3548-L3549].
  - Gross break-even per event M1-M3 1.0 / 0.9 / 1.4 bp vs 15 bp taker and 6.6 bp maker round trip; MDE about 0.04 sigma; taker break-even for a 60 m leg about 0.17 sigma [strange1 §2, §3].
- **DSR:** ≈ 0 at N 65 (M4 0.005, M5 0.04) and N 105.
- **§3a / book:** no stream passes; every walk-forward v1c gate shut (Δ 0 or negative; static ΔSharpe M1 -1.36, M2 -1.44, M3 -0.93, M4 -0.24, M5 -0.05, M6 -0.11) [strange1 §2].
- **Conclusion:** "None of the 23 cells is a discovery ... Calendar and clock rule mining in liquid crypto perps should stop until a payer with a measured payment of at least the cost break-even is named"; no forward read [strange1 §Plain-language summary].
- **Deviations / flags:** month-in-progress excluded from RB before any statistic; registered T+4h placebo overlaps the 240 m windows (C03/C06 contrasts uninformative, kept as registered); D-STRANGE1-DB: crypto index rebalances and CME roll by contract data-blocked [strange1 §5, §6].

## CASCADE: liquidation-cascade and crowding tail control on new entries (Book v1c)

- **Family label:** `CASCADE` (H-CASCADE-1, 1s, 2, 2b, 3, 3s, 4, 5, W, T1..T3, V1, V2; D-CASCADE-P1, P2, N): 17 ids. Registration commit 3941682, 2026-12-27, "before any CASCADE return statistic" (data coverage and feature-only flag counts disclosed) [cascade §Provenance]. Report `research/reports/cascade_2026-12-27.md`. 31 result rows.
- **Motivation / payer:** trend entries that chase a fresh liquidation cascade (F1), open with an extreme adverse estimated liquidation cluster inside the stop (F2), or chase a top-decile 72 h OI build-up (F3) might carry extra tail risk; question is whether acting only on new entries (a) delay, (b) tighter 2.5-sigma exchange stop at unchanged notional, (c) half size can cut that tail without cutting trend winners [cascade §Plain-language summary].
- **Primary hypothesis:** **H-CASCADE-1 (PRIMARY)**: "Book v1c with the six coin streams re-walked under the FLAG entry delay beats the A0 re-walk on Sharpe OR CVaR, without cutting the winners"; prior 0.06. Co-primary book rule: Sharpe or ES5 at 0.075 each, the other not significantly worse, plus placebo / winner gates.
- **Inference:** paired stationary bootstrap (block 20 days, 4,000 reps), one-sided p(diff ≤ 0); tail tests week-cluster bootstrap (2,000 reps), p < 0.05 per segment; NW lag 10; L20 placebo = 200 shuffles + 90-day shift; DSR over 37 L20 variants at N = 107 and N = 138; BH not stated as the decision rule [cascade §1, §5].
- **Data:** Bybit L20 4h bars/OI since 2022 (history uses two proxies: 4h cascade bar = OI forced out `pct_doi_90 <= 0.10` on a ≥ 2-sigma move; desk estimated-liquidation map on 4h OI); recorded liquidations only 2026-11-08..2026-12-20 (validation); v1c six coin streams re-walked; IS to 2026-06-30, HO 173 days [cascade §Data limits, §6].
- **Key numbers** (IS / HO) [cascade §1]:
  - H-CASCADE-1: v1c Sharpe 1.402 vs base 1.423 (p(≥0) 0.086; p(diff ≤ 0) 0.91) / 1.387 vs 1.390; ES5 1.174 % vs 1.173 % IS, 1.189 % vs 1.199 % HO; placebo gate fails [L3407] / [L3408]: **contradicts** (block verdict; HO row verdict inconclusive).
  - H-CASCADE-T1 chase-a-cascade worse left tail: ES5 diff -0.44 IS (p(≥0) < 0.001), -0.32 HO; T2 -0.23 (p 0.04) / -0.44 (p < 0.001); T3 -0.15 (p 0.03) / +0.12: all **contradict** (tail is thinner, not fatter) [L3413-L3418].
  - H-CASCADE-1s L20 FLAG delay -0.020 Sharpe (p 0.76, NW t -0.73) / -0.074; placebo p 0.77 [L3395-L3396]; H-CASCADE-2 TIGHT -0.021 / -0.084, ES5 +0.18 R/day IS (p < 0.001) / -0.03 [L3397-L3398]; H-CASCADE-2b v1c TIGHT 1.403 / 1.468 vs 1.423 / 1.390 [L3409-L3410]; H-CASCADE-3 v1c HALF 1.400 / 1.425 [L3411-L3412]; H-CASCADE-4 F3 delay -0.007 / +0.100 (p 0.011) but cuts 14 % of top-quintile R [L3401-L3402]; H-CASCADE-5 WF selection +0.014 (p 0.15) / +0.121 [L3403-L3404].
  - H-CASCADE-W: flagged IS trades top-quintile share 0.16 vs 0.20 base (p_depleted 0.20); top-quintile R removed FLAG 4.6 %, TIGHT 2.4 %, HALF 2.3 %, F3 14 % [L3405].
  - H-CASCADE-V1 cascade bars carry more recorded liquidations: +0.61 ln (p 0.058, 18 vs 133 bars over 23 days) [L3419]; V2 est-liq map Spearman 0.063 (p 0.086) [L3420]; proxy bars hold 2.1 % of recorded liquidation USD; top 1 % of hours carry 70 %.
- **DSR:** H-CASCADE-1s L20 0.91 (N 107 / 138) [cascade §1].
- **§3a:** nothing passes with its gates.
- **Conclusion:** "No entry-only monetisation improves Book v1c ... The risk these controls target is already priced by sigma-scaled stops and sizes (T1-T3)"; no forward read [cascade §Plain-language summary].
- **Strategy backtest (L20 spec A sleeve, daily R book incl. funding):** A0 IS Sharpe 0.703, total 494 R, max DD 176 R, ES5 18.33 R, CVaR1 33.94, worst week -73.4 / HO Sharpe 1.551, max DD 49, ES5 15.59 [cascade §3]. v1c re-walk max DD 8.3 % IS / 5.5 % HO for every variant [cascade §4].
- **Flag (found later, CASC-LONG §5):** the cascade bar reads the OI snapshot from t - 8 h, so "OI forced out" precedes the move's bar by 4-8 h; no recorded CASCADE verdict changes.
- **Row-level note:** result rows carry both a segment `verdict` and a block `hypothesis_verdict` that differ (e.g. L3396 verdict contradicts vs hypothesis_verdict inconclusive; L3402 supports vs inconclusive; L3408 inconclusive vs contradicts).

## CASC-LONG: is there a 24 h long premium after liquidation cascades?

- **Family label:** `CASCLONG` (H-CASCLONG-1, 1F, 1S, 1R, 1D, 2, 3, 4, 5, P1, P2, M1..M3, B; D-CASCLONG-0, -P, -H, -R): 19 ids. Registration commit d8564f0, 2026-12-27, "committed alone before any CASCLONG return statistic" [casclong §Provenance]. Report `research/reports/casclong_2026-12-27.md`. 37 result rows.
- **Motivation:** a post-hoc PAYSCAN lead: after a liquidation-cascade bar a 24 h long earned about +0.14 sigma per event vs ≈ 0 unconditional (found by splitting PAYSCAN's CASC-FADE-24H row by direction after seeing it). Question: is it real on assets/venues/definitions PAYSCAN never used, and who pays? PAYSCAN set (Bybit L20) contaminated in both segments, so used only as replication (D-CASCLONG-0) [casclong §Provenance, §Plain-language summary].
- **Primary hypothesis:** **H-CASCLONG-1 (PRIMARY)**: a 24 h long after a cascade bar (either direction) beats a matched random long (same coin, close hour, vol tercile) on Binance USD-M perps outside L20 (S1, DEF-P verbatim); prior 0.04.
- **Inference:** z_long = log return / (sigma4·√6); excess = event mean minus matched random-long expectation; one-sided p from a CR1 day-cluster t with Student-t(days - 1); segment verdicts D7a (5 % one-sided); supported only if both segments support; BH q 0.10 over the 15-id family; DSR of the S1 M1 daily stream at N 162 (ledger TREND_OVERLAY 138 + 24) [casclong §1].
- **Data:** Binance USD-M 1h/4h panels (177 names; S1 = 39+ names outside L20), Bybit panels (708 names; S3 from 2024-12), Binance 1m taker flow, recorded Bybit liquidations 2026-11-08..12-20; IS ≤ 2026-06-30, HO from 2026-07-01 [casclong §2, §8].
- **Key numbers** (IS / HO) [casclong §1]:
  - H-CASCLONG-1: 882 / 77 events; excess +0.0887 sigma (t 1.5843, p 0.0569; permutation p 0.003; +7d placebo -0.056; 25/39 assets positive) [L3743] / +0.1375 (t 0.6751, p 0.2512; HO MDE 0.335 sigma) [L3744]: inconclusive / inconclusive.
  - 1R BTC-beta-relative +0.0299 (p 0.2381) [L3749]; 1D days without an L20 cascade -0.1187 (159 events) [L3759]; 1F flushes +0.1328 (p 0.0763) / +0.275 [L3745-L3746]; 1S squeezes +0.0498 (p 0.2038) / +0.0103 [L3747-L3748].
  - H-CASCLONG-2 Binance L20 (not clean) +0.1162 (t 1.9882, p 0.0237): IS supports / HO +0.3697 (p 0.0572) [L3751-L3752].
  - P1 flush rebound slope on forced taker selling -0.0478 sigma/sd (t -0.888) [L3763]; P2 net taker buying after squeezes +0.6 pp (t 5.29) but OI -0.2 pp (p 0.33) [L3765].
  - M1 taker 24 h: +0.036 R/trade (p 0.18), gross 69.5 bp, cost 27.3 bp, funding -13.2 bp (received), win rate 0.51 / +0.162 R [L3769-L3770]; M2 with 3.97-sigma stop +0.028 R / +0.105 R [L3771-L3772]; M3 maker +0.039 R (fill 99 %) / +0.173 R [L3773-L3774]; day-weighted S1 stream -0.006 R/day IS.
  - H-CASCLONG-B: walk-forward gate never opened 2021-2026; v1c Δ -0.0041 (p 0.8175) / 0.000 [L3775-L3776]; always-on Δ -0.179 IS / +0.122 HO.
  - D-CASCLONG-H: weekly corr with v1c crypto sleeve +0.05 IS / +0.78 HO; squeezes stream -0.21 R/week in v1c's 24 worst IS weeks [L3777-L3778].
- **BH:** nothing survives (smallest clean IS p 0.057, smallest HO p 0.053). **DSR:** 0.003 at N 162; 0.00004 at the programme N.
- **§3a:** no monetisation reaches the tier (IS p < 0.15 not met).
- **Conclusion:** "no confirmed premium, and no identifiable payer. The lead is closed"; what remains is "a market-wide 'buy the broad flush' direction bet"; no forward read (D-CASCLONG-R) [casclong §Plain-language summary; L3779].
- **Deviations / findings:** history-restart data-quality rule added after first outputs (LITUSDT sigma4 ≈ 1e-14 gave |z| up to 8e11; 4 of 177 Binance names); cascade proxy uses the t - 8 h OI snapshot (section 5); cost tiers assume Bybit volume ≈ Binance / 4 [casclong §5, §6].

## SQUEEZE-HEDGE (SQZH): a stream that pays in Book v1c's bad weeks?

- **Family label:** `SQZH` (H-SQZH-1..6 MONETISE + 1M..6M MEASURE; D-SQZH-0..3, D-SQZH-R): 17 ids. Registration commit 3976744, 2026-12-27, "committed alone before any SQZH statistic"; META2 queue item 2 (SQUEEZE-HEDGE, prior 0.04) [sqzh §Provenance]. Report `research/reports/sqzh_2026-12-27.md`. 30 result rows.
- **Motivation:** OPTW3 O9 showed the BTC put hedge insures the wrong side (v1c's worst week coincided with BTC +31 %); CASCLONG and METALS streams lost in v1c's bad weeks. Hypothesis: v1c's bad weeks are crypto short squeezes, so a call-side or squeeze-state hedge should pay in them [sqzh §Provenance].
- **Primary hypothesis:** **H-SQZH-2 (PRIMARY)**: "Section 3a: v1c + the walk-forward-gated C2 conditional call spread [BTC 25/10-delta 35 d call spread entered on Fridays only when the six-coin sleeve is net short] beats v1c (trade-off rule)"; prior 0.03 [SQZH.yaml line 186].
- **Inference (trade-off rule):** candidate book = walk-forward version vs v1c, joint paired stationary bootstrap (block 20 days, 4,000 reps). Sharpe route: IS ΔSR > 0 at p < 0.15 and HO ΔSR > 0. Tail route: IS ΔES5 < 0 at p < 0.15, HO ΔES5 < 0, IS ΔSR ≥ -0.05, and beats the mean-matched size cut on ES5 and max DD. MEASURE = bad-week mean minus other weeks (NW t). BH q 0.10 over 12 ids; post-hoc circular-shift placebos; DSR at N 1,274 (OPTIONS ledger) or 144 (TREND_OVERLAY) [sqzh §3].
- **Data:** v1c frozen compose (IS 2021-01-01..2026-06-30; HO 2026-07-01..2026-12-18; v1c Sharpe 1.396 / 1.428, ES5 117.6 / 119.5 bp, max DD 9.00 % / 5.54 %); 29 IS / 3 HO bad weeks (≤ -1.28 %/week); BTC options via OPTW3 engine (1,802 call-side tranches 2021-01-08..2026-10-30; quote model before 2024-11); L20 funding [sqzh §1, §3].
- **Key numbers** [sqzh §2-§3]:
  - D-SQZH-1 anatomy: futures cluster supplies 70 % (IS) / 82 % (HO) of bad-week loss; IS classes FUT 22, CRASH 4, SQUEEZE 3; HO FUT 3; sleeve net side +0.86 going into bad weeks vs -0.30 other [L3806-L3807].
  - D-SQZH-3 walk-forward logistic: pooled AUC 0.52 (90 % CI 0.42-0.64), HO 0.38: "DOES-NOT" [L3809].
  - H-SQZH-2 (C2): IS ΔSR +0.010 [-0.012, +0.035] (p 0.25), ΔES5 -0.11 bp (p 0.23); HO ΔSR +0.026, ΔES5 -0.13; alt Sharpe 1.4059 vs 1.3958 IS, 1.4543 vs 1.4281 HO [L3816-L3817]: inconclusive / inconclusive. H-SQZH-2M MEASURE +1.3 bp (t 1.19, p 0.12) / -1.8 bp [L3814-L3815].
  - H-SQZH-1 (C1 always-on call spread) IS ΔSR -0.018 (p 0.93) [L3812]; H-SQZH-3 (C3 straddle) -0.002 [L3820]; H-SQZH-4 (C4 halve shorts in squeeze state) IS ΔES5 -0.72 bp [-1.40, -0.16] (p 0.013), HO ΔSR -0.099 [L3824-L3825]; H-SQZH-5 (C5 long most-negative-funding coins) gate never opened, ΔSR -0.004 [L3828]; H-SQZH-6 (C6 learned cut) ΔSR -0.070, loses to the size cut [L3832].
  - BH nominally rejects -4, -4M, -5, -6, -6M, each judged artefact/mechanical (C6 placebo: 99.4 % of random flags also pass; C4 placebo p 0.147) [sqzh §3].
- **DSR:** C1 0.0002, C2 0.007, C3 0.00001 (N 1,274); C4 0.003, C5 0.00006, C6 0.000001 (N 144); programme N 13,232.
- **§3a:** every row tier3a = false.
- **Conclusion:** "The premise was mostly wrong. v1c's bad weeks are not short squeezes in crypto. They are mostly futures-sleeve weeks ... None of the six candidate hedges earns a place"; D-SQZH-R: no hedge, no paper read, no change [sqzh §Plain-language summary; L3834].
- **Deviations:** Deribit known_ts unit bug and size-cut sign bug fixed before recording; MEASURE rule mechanically positive for cut-type overlays (disclosed); C5 empty-slot (K = 4) artefact [sqzh §5].

## FUT-TAIL (FUTTAIL): the V11 futures sleeve's worst weeks

- **Family label:** `FUTTAIL` (H-FUTTAIL-P1, P2, 1, 1s, 2, 2s, 3, 3s; D-FUTTAIL-0..5, G, R): 16 ids. Registration commit 11dea6d, 2026-12-27, "committed alone before any FUTTAIL statistic"; follows SQZH's recommendation [futtail §Provenance]. Report `research/reports/futtail_2026-12-27.md`. 26 result rows (12 untested Stage 1 rows).
- **Motivation:** v1c's tail is a futures-sleeve tail; characterise the V11 sleeve's worst weeks and test whether structural caps (correlation-cluster S1, cross-correlation share S2, class cap S3) triggered by ex-ante features cut them.
- **Primary hypothesis:** none designated as a PRIMARY id; the registration designates **L-SLV (sleeve week ≤ IS 10 % quantile) as the PRIMARY label**; confirmatory claims H-FUTTAIL-P1 (walk-forward model ranks sleeve bad weeks OOS; prior 0.04) and -P2 (ranks v1c bad weeks; prior 0.03); Stage 1 caps gated by D-FUTTAIL-G: AUC ≥ 0.55, BH q < 0.10, > 0.5 in ≥ 3/4 sub-periods, and (iv) AUC > 0.5 on the vol-standardised label L-SLVZ [FUTTAIL.yaml lines 41, 105-108].
- **Inference:** fixed-direction AUC with stationary week-block bootstrap (mean block 8 weeks, 2,000 reps), 90 % CI and one-sided p; BH q 0.10 within 16 features and over tested claim ids; walk-forward L2 logistic, annual refits, one-week embargo; trade-off rule as SQZH; DSR N would be TREND_OVERLAY 138 + 10 [futtail §3; FUTTAIL.yaml].
- **Data:** V11 (`v11u.fastv11`, 46 markets) 2005-2026H1 IS (1,120 weeks; 112 bad, ≤ -1.90 %/week) and HO (6 bad weeks); v1c bad weeks from SQZH (29 / 3); FRED (2y, 10y, VIX); event calendar FOMC 2017+, CPI/NFP 2020+ [futtail §2].
- **Key numbers** [futtail §Plain-language summary, §3]:
  - D-FUTTAIL-1: equity indices 31 % of bad-week loss on 22-24 % of risk; FX 23 % on 21 % (6 % of P&L); 4.8 of 7 classes lose in a typical bad week; loss Herfindahl 0.08 [L3836].
  - D-FUTTAIL-2: 83 REVERSAL / 29 MIXED / 0 WHIPSAW bad weeks; 68 % of loss from positions aged ≥ 60 sessions; 85 % from positions in profit [L3838].
  - D-FUTTAIL-5: exvol AUC 0.706 [0.67, 0.74] on L-SLV but 0.458 on L-SLVZ and 0.498 on L-V1C [L3842].
  - H-FUTTAIL-P1: pooled OOS AUC 0.6647 [0.6127, 0.7162], 2010-2026H1 (n 860, 86 bad) [L3844] / HO 0.6481 (6 bad, p 0.1552) [L3845]: IS supports / HO inconclusive / overall **inconclusive** ("DISTINGUISHES"; post hoc on L-SLVZ 0.454: a vol forecast).
  - H-FUTTAIL-P2: AUC 0.5085 [0.4441, 0.5835] (n 286, 29 bad) [L3846] / 0.6833 (3 bad, p 0.1773) [L3847]: inconclusive ("DOES-NOT").
  - H-FUTTAIL-1..3s: not tested (gate condition (iv) failed: ccr 0.481, xcc 0.465, kcr 0.491 on L-SLVZ); recorded inconclusive, tested = false, tier3a = false [L3843, L3848-L3859].
  - Lead (four Fisher tests outside BH): v1c P(bad | FOMC week) 20 % vs 8 % (2017+, OR 2.9, p 0.026) [futtail §3 of summary].
- **DSR:** no Stage 1 increment exists.
- **Conclusion:** "The sleeve's worst weeks are broad, late-trend reversals ... predictable ex ante, but only in the sense that the sleeve's own volatility is predictable ... no change, no paper shadow, no loop"; "The tail is the price of the trend payoff" [futtail §Plain-language summary].
- **Reproduction:** V11 IS Sharpe 0.5663, HO 0.759 (max |diff| 0.0 vs trendsr) [futtail §1; L3835].

## EXEC-V1C: maker execution for Book v1c

- **Family label:** `EXECV1C` (H-EXECV1C-1, -2, -B; D-EXECV1C-FILL, -M, -C, -P, -K, -R): 9 ids. Registration commit 4eef4d9, 2026-12-27, "committed alone before any EXECV1C statistic"; META2 queue item 1: C1a MAKER-MEASURE (prior 0.13) and C1b MAKER-V1C (prior 0.05, capped by META2 rule 10) [execv1c header]. Report `research/reports/execv1c_2026-12-27.md`.
- **Motivation:** META2's estimate that "costs are 17 % of trend gross"; whether maker entries/exits can be realised and add Sharpe inside the frozen v1c book [execv1c §Read this first].
- **Primary hypotheses (as marked in the report):** **H-EXECV1C-1 (primary, C1a)**: maker-then-taker-after-15-min entries beat taker entries per trade on the v1c coins (entry-leg gain > 0); prior 0.13. **H-EXECV1C-B (primary, C1b, §3a)**: Book v1c with walk-forward-chosen maker execution has a higher Sharpe than with taker execution; prior 0.05. Secondary H-EXECV1C-2 (adverse selection; prior 0.05).
- **Inference:** cluster-robust per-entry t (309 clusters IS); paired stationary bootstrap (4,000 reps, block 20) for book differences with 90 % CI; BH q 0.10 over the three IS p-values; MDE reported; DSR of the walk-forward book at N = 2,035 (ledger TREND 2,028 + 7) [execv1c §Stage 2].
- **Data:** in-sample fills from the 5m OHLC model F5 (1 bp trade-through) on BOS 5m cache 2022-01-01.. (ENA 2024, SUI 2023), GEO extension to 2026-11-25, flow_3s-derived 5m 2026-11-26..12-12; touch-level flow_3s HO only (2026-11-07..12-27; 842 signal-side closes, 2 v1c entries, 5 exits); 421 spec A entries IS (2022-01..2026-06), 43 HO (to 2026-12-12) on six coins [execv1c §Data coverage].
- **Key numbers** [execv1c §Read this first, §Stage 1-2]:
  - H-EXECV1C-1: +0.0030 R per entry IS (t 1.92, one-sided p 0.028; n 421) [L3793] / +0.0018 R (p 0.41, n 43) [L3794]: segment IS supports, overall **inconclusive**. Survives BH q 0.10 IS.
  - H-EXECV1C-2: missed - filled -1.1089 R (missed -0.42 R vs filled +0.69 R; t -2.4; 22 missed of 421) [L3795] / -0.5174 (3 missed) [L3796]: **contradicts** (null polarity).
  - H-EXECV1C-B: walk-forward picks SKIP_5 (2023-25), SKIP_15 (2026); v1c Sharpe 1.301 vs TAKER 1.315 IS (diff -0.013 [-0.043, +0.018], p(diff ≤ 0) 0.77) / 1.355 vs 1.396 (-0.040 [-0.115, +0.019], p 0.84) [L3801-L3802]: inconclusive.
  - Fill rates (F5, entries, 15 min) 94.8 % IS / 93.0 % HO; REPEG fills 842/842 within 60 min (median 6 s), mean cost +1.63 bp vs mid; realised saving 2.0-2.4 bp per entry; book OFFICIAL 1.411 vs TAKER 1.401 IS (+0.0094, p 0.00) [L3797-L3803].
- **DSR:** walk-forward book 0.99 at N = 2,035 (reflects v1c strength, not execution).
- **§3a:** tier3a = false on every row.
- **Conclusion:** keep maker-first (pegged) entries with a taker chase after ~15 min; never maker-or-skip; signal exits stay taker; "Execution is not where v1c's money is" (best-vs-worst realisable execution ≈ 0.008 R per trade, ≈ 1.3 % of gross); no forward read [execv1c §Read this first].
- **Backtest table (Stage 2):** v1c by execution policy IS22 2022-01-01..2026-06-30 and HO 2026-07-01..2026-12-12 (Sharpe / ES5 % / max DD %): OFFICIAL 1.411 / 1.180 / 9.0 and 1.411 / 1.195 / 5.5; TAKER 1.401 / 1.181 / 9.1 and 1.396 / 1.195 / 5.6; CHASE_15 1.397 / 1.181 / 9.2 and 1.415 / 1.194 / 5.5; SKIP_5 1.374 / 1.183 / 8.8 and 1.255 / 1.235 / 5.9 [execv1c §Stage 2].

## post_cascade (block RB): rebound longs vs continuation shorts after a liquidation flush

- **Family label:** `post_cascade` (H-RB1, H-RB2, H-RB3): 3 ids. Registered in `research/hypotheses.yaml` block RB before any test, design frozen in the diary (2026-11-15) and `data/research/post_cascade/design.json` [post_cascade header]; first git commit containing the ids: ffeccc0, 2026-11-15 (a bulk commit covering 2026-11-08..15). Report `research/reports/post_cascade_2026-11-15.md`.
- **Motivation:** whether a rebound long (RB1) or a short of the failed rebound (RB2) pays after a long-liquidation flush, and whether negative funding with rebuilding OI precedes a squeeze (RB3). Flush = 4h close with 48h return below the asset's 1-year 5th percentile, OI ≥ 5 % below its 72h high, v0 cell R9; one event per asset per 7 days [post_cascade §In plain words].
- **Primary:** none designated; three co-equal ids. Priors 0.25 each.
- **Inference:** cluster bootstrap by ISO week (5,000 draws); verdict rule: supports = mean > 0 with CI above 0 and above the matched R9 baseline; contradicts = mean or paired difference ≤ 0 with CI below 0 [post_cascade §Method details].
- **Data:** universe L (23 Bybit USDT perps), 4h bars 2020-03..2026-11-15; 649 events (614 IS, 35 HO; 42 on BTC).
- **Key numbers:** H-RB1 mean net R -0.1873 [-0.3599, -0.0009] (614 trades, 116 weeks, hit 0.3469) [L425] / -0.3392 [-0.6723, -0.1463] (22 trades) [L426]: **contradicts / contradicts**; flush long -0.35 R worse than a random R9 long. H-RB2 -0.0042 [-0.1512, +0.1469] [L428] / +0.4206 [-0.4249, +1.2145] (19 trades) [L429]: inconclusive / inconclusive. H-RB3 next-24h -0.14 [-0.32, +0.02] sigma: inconclusive / inconclusive [L431-L432]. After a flush price makes a further low a median -8.7 % below the event close, a median 54 h later [post_cascade §In plain words].
- **Conclusion:** buying the flush loses; "the low is usually still ahead" (the R-FLOW-2 pattern on a multi-day scale).

## Calendar programmes: weekend (H-W), TradFi sessions (TF), WKD, ALTWK

### H-W weekend block (calendar, 2026-11-07)
- Ids H-W1..H-W7 incl. H-W5b (8 ids), family `calendar`; first commit a69a940, 2026-11-08 (first rows 2026-11-07). Data 1h, 23 symbols.
- H-W1 weekend RV below Friday-implied: median rv_ratio 0.7734, 77.9 % below 1 (326 weekends) [L1] / 0.8178, 83.3 % (18) [L2]: supports / supports (prior 0.85). H-W2 weekend-drift fade: +0.1177 (t 0.95) contradicts IS [L3] / -0.2418 (t -1.36) supports HO [L4]. H-W3 shock continuation: contradicts IS [L5]. H-W4 CME gap fill vs reflection baseline: excess -0.0108 (t -0.76) [L7] / +0.0597 (t 1.70) [L8]. H-W5 Monday-open vol: ratio 0.7984 [0.7009, 0.9039] contradicts IS [L9]; second H-W5 row ratio 1.4345 [1.2454, 1.6489] supports IS [L11]. BTC weekend vs weekday ratio diff -0.8877 (t -17.33) [L21]. Report: not separately read; rows only.

### TradFi session block (H-TP1, H-TF1..5; + H-TP1b forward)
- Family `calendar` / `tradfi_session`; 7 ids; first commit ffeccc0 (bulk, 2026-11-15); design fixed before any result (diary 2026-11-10) [tradfi_sessions header]. Report `research/reports/tradfi_sessions_2026-11-11.md`.
- Motivation: off-hours behaviour of Bybit TradFi (stock/commodity) perps that trade 24/7 while the underlying is closed.
- Inference: Holm over the TF block (H-TP1, H-TF1..5) per segment [L243].
- Data: 9 equity perps, 93 NYSE sessions HO; IS only 16 sessions (perps listed Apr-Jun 2026); 19 weekends for commodities.
- Key numbers: H-TP1 off-hours drift reverts at cash open t 1.8761, p_raw 0.0401, Holm 0.2406 IS [L243] / t -0.8923 HO contradicts [L244]; H-TF1..TF5 HO all contradicts except H-TF2 inconclusive (+3 bp, t 0.14) [L246-L260]. Fading overnight moves > 1σ at the open: -67 bp net/trade HO (t -2.5), post hoc.
- Conclusion: "None of the six hypotheses is supported ... No automatable effect survives 7.5 bp per side" [tradfi_sessions §Summary].

### WKD: weekend × carried-over volatility (program BIAS part A)
- Family `WKD` (H-WKD-1..4): 4 ids; registered in hypotheses.yaml block WKD before the run; commit eee218a, 2026-12-06. Report `research/reports/wkd_2026-12-06.md`.
- Motivation (user 2026-12-06): after a volatile week, is the weekend good for directional positions (should R-PX-9's calendar block depend on vol)?
- Inference: stationary block bootstrap over weekends (H-WKD-3 over ISO weeks), Driscoll-Kraay for H-WKD-1; Holm over 4 ids per segment.
- Data: universe L (23 Bybit perps), 316 IS weekends / 2,039 trades; 22 HO weekends / 135 trades; spec A trend entries.
- Key numbers: H-WKD-1 slope 0.8032 (t 18.47) [L1313] / 0.8754 (t 4.53) [L1314]: supports / supports. H-WKD-2 HV - LV +0.0956 R (p 0.358) [L1315] / +0.6179 (p 0.0012) [L1316]: inconclusive / inconclusive. H-WKD-3 non-inferiority D -0.6251 R [-1.1002, -0.1758] [L1317] / -0.4212 [L1318]: contradicts / contradicts. H-WKD-4 range-bound after calm weeks: opposite sign (VR LV 0.81 vs HV 0.64) [L1319-L1320]: contradicts / contradicts.
- Conclusion: "The weekend after a volatile week does stay volatile, but it chops. Trend entries at weekend closes lose in every vol state ... The problem is the weekend itself, not low vol" [wkd §Short answer].

### ALTWK: weekend altcoin structure by age, attention and FDV overhang
- Families `ALTWK_D` (H-ALTWK-1..9), `ALTWK_S` (S1..S4), `ALTWK_CV` (CV1..CV4), `ALTWK_F` (F1..F5 forward): 22 ids. Pending blocks ALTWK / ALTWK_b / ALTWK_c first committed 67a32bc, 2026-12-19 (rows dated 2026-12-18/19). Report `research/reports/altwk_2026-12-18.md`.
- Motivation (user 2026-12-18): new tokens make outsized moves when attention arrives, scaled by room to FDV; old tokens go sideways; up-trends more explosive.
- Inference: panel regressions with Holm (p_holm in rows); strategies NW(1) t; 7 train/test schemes incl. CPCV with in-fold selection over 92 variants; DSR in CV rows.
- Data: 778 Bybit USDT alt perps (276 delisted), 102 weekends (78 IS / 24 HO).
- Key numbers: H-ALTWK-1 new-vs-old weekend skew gap -0.0030 (t -0.056) [L2062] / +0.0631 (t 0.43) [L2063]: contradicts / inconclusive. H-ALTWK-4 attention raises 3σ-up probability +0.0020 (t 1.856, Holm 0.222) [L2068] / +0.0058 (t 2.985) [L2069]: inconclusive overall. H-ALTWK-6 old-token VR < 1 t -2.18 (Holm 0.13) / -2.11 [L2072-L2073]. Strategy S1 attention-breakout long: -$44.82/weekend, Sharpe -1.8089, t -2.54 [L2046] / -$60.16, Sharpe -1.4793 [L2047]: contradicts / contradicts; S2, S4 contradict both segments; S3 lottery fade inconclusive HO [L2048-L2053]. CV1 event book HO Sharpe 4.7930 (t 2.997, DSR 0.8938; 24 weekends) but negative under every IS CV scheme [L2054-L2055]; CV2/CV4 HO Sharpe -1.7208 [L2057, L2061].
- Conclusion: "The user's structure is mostly not there, once the data is honest ... Every pre-registered strategy loses net"; fade of NEW-token attention breakouts is a lead only, forward-tested as H-ALTWK-F5 [altwk §Short answer]. Forward ids F1..F5 have no rows yet.

## Market-making programmes

Registration-timing note (applies to all MM blocks before 2026-12-20): the pending YAML first enters git in the same commit as the study's results (e.g. WKMM 1e31c3a 2026-12-12 15:18 UTC vs first WKMM result row 15:13 UTC; WMS ffd4f88 03:28 UTC vs first row 03:24 UTC). The reports state registration before any statistic (e.g. "registered at ~14:30 UTC before any statistic" [wkmm header]); git does not independently time-stamp it. From SHMM (2026-12-20) on, a separate "registration (before any statistic)" commit precedes results.

### mm_replay (H-MMR0..3) and mm_weekend (H-MMW1..6), plus H-MM1..3

- **mm_replay:** ids H-MMR0, -1, -2 (+ H-MMR3 later), family `mm_replay`; first commit containing them ffeccc0 (bulk, 2026-11-15). Report `research/reports/mm_replay_2026-11-14.md`. Live `atx mm` code replayed through real ob200 books and trade tape (`atx mm-replay`, at-match); all days after 2026-07-01 so every row is clean_holdout. H-MMR0 replay reproduces live fills: supports [L410] (12 replay fills vs 7 live, same P&L sign on 6/6 symbol-days). H-MMR1 held-out net > 0: inconclusive [L411] (BTC +0.039 USD/symbol-day, 95 % CI -0.105..+0.178; illiquid +0.002, -0.009..+0.011). H-MMR2 forecast widths beat best fixed width: inconclusive [L412] (micro-sigma widths lose: illiquid -0.099, BTC -1.50 USD/symbol-day). H-MMR3: inconclusive [L424]. Finding: quotes within ~25 bp lose to adverse selection within one second of each fill [mm_replay §In plain words].
- **mm_weekend:** H-MMW1..6, family `mm_weekend`; commit 2620985, 2026-11-21. Report `research/reports/mm_weekend_2026-11-21.md`. Day-clustered 95 % CI on held mean net USD per symbol-day across four queue/latency cells. H-MMW2 BTC-move pull supports [L489] (+0.0079 [+0.0015, +0.0167] pro-rata 150 ms); H-MMW4 short-queue joining contradicts [L491] (-1.2331 [-1.3354, -1.1394]); H-MMW1, 3, 5, 6 inconclusive [L488, L490, L492, L493].
- H-MM1..3 (family `microstructure`, commit a69a940, 2026-11-08): H-MM2 inconclusive [L183]; H-MM1, H-MM3 have no result rows.

### WMM2: WMS (selection), WMN (news), WMQ (quoting), 2026-11-27/28

- **Family labels / ids:** `wms_select` H-WMS-1..13 (13), `wmn_*` H-WMN-1..15 (15), `wmq_*` H-WMQ-1..15 (15). Pending commits WMS ffd4f88, WMN 5434f2d, WMQ cff9775 (all 2026-11-28; see the registration-timing note). Reports `research/reports/wms_2026-11-27.md`, `wmn_2026-11-27.md`, `wmq_2026-11-27.md`; synthesis `research/reports/wmm2_synthesis_2026-11-28.md`.
- **Motivation (request):** market-make a small book of illiquid alts into a calm (Thanksgiving) weekend, choosing mean-reverting names, with price/size skew, inventory management and a time-decayed news filter [wmm2 §Answer].
- **Primary hypotheses:** none designated per block. Headline claim H-WMQ-10 ("the best WMQ quoting scheme earns a positive held net and beats the live width"; prior 0.1): inconclusive [L898].
- **Data:** WMQ 21 weekends, 12 alts, 504 symbol-days (all HO); WMS 307 weekends, 572 perps incl. 188 delisted; FIT before 2026-07-01, holdout after [wmm2].
- **Key numbers:** best quoting scheme (symmetric, calibrated 0.5-1.5 sigma depth) +0.0002 USD/symbol-day [-0.015, +0.014]; live width B0 -0.0125; GLFT/Avellaneda-Stoikov with exponential intensity -0.29/symbol-day (H-WMQ-3 contradicts [L895]); fill intensity is a power law, not exponential (H-WMQ-2 contradicts [L894]); size skew -0.0008/lot. H-WMQ-8 BTC-move pull supports [L902]. WMS: selection composite holdout IC -0.03 (t -1.3); H-WMS-6 weekend breaks of structure continue: contradicts / contradicts [L848-L849]; H-WMS-11 Friday info picks trenders: supports / supports [L858-L859]; H-WMS-13 bid-ask bounce: contradicts [L862]. WMN: news explains 0.1-0.2 % of jumps (same as placebo); H-WMN-2 most information unlabelled supports / supports [L867-L868]; H-WMN-6 weekend shocks larger: contradicts / contradicts [L875-L876]; H-WMN-12 macro releases raise market variance supports / supports [L887-L888] [wmm2 §Answer].
- **Conclusion:** "No quoting scheme earns money after fees and adverse selection on held weekends ... No live pilot is supported"; use the calm-weekend gate as a hard precondition [wmm2].

### WKMM family: weekend market making on Bybit TradFi perps (WKMM, WKMMF, WKMMX, WKMMQ, WKMMR, WKMMT)

- **Family labels and ids (100):** `WKMM` H-WKMM-1..18 + 1b/3b/5b/6b (22); `WKMMF` H-WKMMF-1..20 + `WKMMF_C` -21 (21); `WKMMX` H-WKMMX-1..18 + `WKMMX_F` -19/-20 (20); `WKMMQ` H-WKMMQ-2..9, `WKMMQ_calib` -1, `WKMMQ_fwd` -10/-11 (11); `WKMMR` H-WKMMR-1..11 + `WKMMR_F` -F, `WKMMR_F0` -F0 (13); `WKMMT` H-WKMMT-1..12 + `WKMMT_F` -F (13).
- **Registration commits:** WKMM / WKMM_b 1e31c3a (2026-12-12; WKMM-1b/3b/5b/6b registered after an estimator flaw surfaced, WKMM_b.yaml), WKMM_c..e ffd7546 (2026-12-12; H-WKMM-13..18 follow-ups), WKMMF / WKMMF_C f004abf (2026-12-12), WKMMX 90ea3ba (2026-12-12), WKMMQ 37a23c9 (2026-12-13), WKMMR 05b5a39 / WKMMR_b 70d16e4 (2026-12-13; H-WKMMR-F frozen 20:07 UTC before forward data), WKMMT 4442fb1 (2026-12-16). Reports: `wkmm_2026-12-12.md`, `wkmmf_2026-12-12.md`, `wkmmx_2026-12-12.md`, `wkmmq_2026-12-12.md`, `wkmmr_2026-12-13.md`, `wkmmt_2026-12-15.md`; attribution `mmattr_2026-12-16.md`.
- **Motivation (user 2026-12-12):** "market make TradFi perps this weekend"; treat deviations from the Friday close as a driftless random walk unless a big theme hits; add drift for sensitive assets; cross-book exposure and an expected-utility portfolio layer [wkmm header]. Later blocks test grids and informed-flow filters (IMC Prosperity ideas), cross-asset fair value, queue-aware L2 replay, the user's close-anchored ladder (sell only above / buy only below the Friday close), and tick/queue replay of that ladder.
- **Primary hypotheses:** no block-level PRIMARY id. Book claims: H-WKMM-8 (B1 mid-centred quoter > 0), H-WKMMF-* grid/filter books, H-WKMMQ-2 (queue-aware D > 0), H-WKMMR-1 (R* close-anchored ladder > 0), H-WKMMT-5 (Q earns); confirmatory forward tests H-WKMMR-F (FNM|E1 on U97 bars, 8 weekends) and H-WKMMT-F (S2F 74 symbols, queue engine, 8 weekends from 2026-12-18).
- **Inference:** Holm over the block's ids within each segment; overall = IS right sign with raw p < 0.05 AND holdout Holm-supported (WKMMF onward); pooled per D7a (WKMM); weekly means with NW t; bootstrap for markouts; WKMMR rows all EXPLORATORY [wkmm §Verdicts; wkmmf §Verdicts; wkmmr §5].
- **Data:** Bybit TradFi perps (stocks, ETFs, metals, oil, Asian equities, FX) 1m klines (295 MB), Bybit trade archive (true aggressor side), historical ob200 + tick tape for 16 symbols (WKMMQ), quote-saver; U97 universe = 97 perps; IS 14 weekends, HO 23 weekends (2026-03-27..12-04); WKMMT 2,248 symbol-weekends [wkmm; wkmmt §1; mmattr header].
- **Key numbers** (IS / HO):
  - H-WKMM-2 weekend VR(60m/5m) < 0.9: 0.81 (Holm p 0.011) / 0.69 (t -15): supports / supports [L1523, L1539].
  - H-WKMM-8 B1 mid-centred quoter: -0.150 USD/symbol-weekend (t -3.1) / -0.071 (t -4.5): contradicts / contradicts [L1529, L1545]. H-WKMM-10 calibrated depth D: -0.084 / -0.033 (t -2.8): contradicts [L1531, L1547]. H-WKMM-11 portfolio layer -0.49 utility/weekend: contradicts [L1532, L1548]. H-WKMM-9 B2 (P_ref anchor) - B1 +0.095 (p 0.12) / +0.080 (Holm p 0.007): overall inconclusive [L1530, L1546]. H-WKMM-5b event drift -0.31 sigma (n 5) HO contradicts [L1552].
  - WKMMF: in-sample grid winner G* +0.038 USD/symbol-weekend (t 2.8) / +0.002 (t 0.1); true-sign VPIN, adverse TFI, Kyle-lambda and taker toxicity wrong sign in both segments; best gate (EWMA-vol) -0.014 vs D -0.033 (t -3.2) [wkmmf §Bottom line; L1579-L1641].
  - WKMMX: H-WKMMX-1 crypto-equity perps follow BTC/ETH on weekends: b_l 0.26 (t 3.8) IS / 0.21 sigma per sigma (t 5.6, Holm 1e-4) HO: supports overall [L1642-L1644]; F* fair-value quoter -0.095 (t -3.0): contradicted [wkmmx §Bottom line].
  - WKMMQ: queue model validated on 4,239 live oil MM orders (1,128 vs 1,205 fills, 93.9 % order-level agreement; H-WKMMQ-1 supports [L1720]); D under queue model -0.074 (t -2.4) HO; touch-joining TJ -5.58 USD/symbol-weekend (t -8.0); H-WKMMQ-2, -4, -6, -9 contradict both segments [L1696-L1719].
  - WKMMR (exploratory): R* (±32 sigma from P_ref) +0.0020 (t 0.1) IS / +0.0152 (t 1.9, raw p 0.038, Holm 0.42) HO; three weekends (12-04, 10-23, 08-21) carry 92 % of the HO edge; filters H-WKMMR-4 and -6 contradicted in HO [L1803, L1805]. Forward H-WKMMR-F interim: weekend 1 (Fri 12-11) +0.0086 USD/symbol-weekend on 97 books [L1822]; weekend 2 (Fri 12-18) +0.0160, running mean 0.0123, 2 of 8 weekends [L2495]; F0 weekend 1 of its own track +0.0195 [L2496]. Verdict due after 8 weekends.
  - WKMMT: tick/queue engine fills = bars (Q 1.050 vs B 1.037 lots/symbol-weekend HO); Q +0.0102 (t 0.83) vs B +0.0093 HO; totals over 37 weekends Q +29.73 USD, B +27.86; earlier +37.9 USD figure partly a 200 USD gross-cap artefact; selection-bias estimate +0.058 per symbol-weekend (t 1.5); H-WKMMT-4 TT reproduces bars supports [L1963, L1975]; H-WKMMT-12 real exit cost > assumption supports HO (+1.57 bp, t 12.7) [L1974]; H-WKMMT-2, -3, -9, -11 contradicted overall [wkmmt §5].
- **DSR:** not reported for the WKMM books (WKMMR CV not computed); MMATTR weekend-cluster bootstrap of the 37-weekend Q total: 95 % interval [-21.6, +86.7], P(total ≤ 0) = 0.14 [mmattr §Bottom line].
- **§3a:** not applicable (no book added to Book v1b/v1c).
- **Conclusion (family):** "Nothing here earns after adverse selection, even at a 0 bp maker fee. No live pilot is supported" [wkmm §Bottom line]; "Queue-aware fills do not rescue weekend TradFi market making" [wkmmq]; R* "Not tradeable, and not refuted ... the confirmatory forward test (8 weekends) has one data point" [wkmmr]; "What shrinks the result is not the fill model. It is the book construction and the selection" [wkmmt].
- **Deviations / mistakes:** flawed MAD-sigma estimator rows (H-WKMM-1/3/5/6) recorded as computed with b-versions registered after; WKMM 1m klines for SNDK, SNXX, SOXX back-adjusted on 59 weekends (fixed in WKMMT); forward candidate includes filters the holdout disfavours (kept to avoid choosing on the holdout) [wkmm §Mistakes; wkmmr §Bottom line; wkmmt §Bottom line].

### MMATTR: P&L attribution of the close-anchored weekend MM (R* F0)

- One id: H-MMATTR-F1 (forward; prior 0.15; family `MMATTR_F`): stop adding R* inventory 12 h into the weekend beats R* F0 on S2F books. Commit 06bc026, 2026-12-16 (registered after the analysis). No historical rows (everything historical EXPLORATORY because the R* holdout had been seen) [mmattr header]. Report `research/reports/mmattr_2026-12-16.md`.
- Key numbers: queue engine Q_250_1m +29.74 USD on 2,248 symbol-weekends; edge vs P_ref +272 USD, inventory drift -235, exit -7.6; 74 of 97 symbols positive; per-symbol results do not persist (Spearman IS vs HO -0.07); top-3 weekends +34.2, other 20 HO weekends -11.7; contemporaneous features R² 0.64, predetermined 0.04-0.10, none carries from IS to HO (0 of 11 pass Holm) [mmattr §Bottom line].

### SHMM and SHMM-B: drift-skewed Bollinger grid market making on low-cap perps

- **Family labels:** `SHMM` (H-SHMM-1..5, H-SHMM-S1; 6 ids) and `SHMM_B` (H-SHMMB-1, -2, -S1; 3 ids). Registration: SHMM draft ce6f2f7 / registration cb9849e (2026-12-20, "before any SHMM statistic"); SHMM-B draft 0f1b87d / registration 6ba7084 (2026-12-20, user-approved tier B) [shmm, shmm_b headers]. Reports `research/reports/shmm_2026-12-20.md`, `shmm_b_2026-12-20.md` (+ tables files); design `lit_shmm_2026-12-20.md`.
- **Motivation (user):** market-make "shitcoins" assuming GBM with drift: dynamic Bollinger-informed grid, drift sets the skew, a regime model keeps the book out of pumps and enters at resistance; "the lower they go, the more violent the liquidation moves" [shmm §The question].
- **Primary hypotheses:** none designated PRIMARY; stage-2 book claims H-SHMM-S1 (tier A grid) and H-SHMMB-S1 (tier B) are the trading tests; stage 2 was gated on H-SHMM-1 or -2 not contradicted.
- **Inference:** std rule (IS and HO tests, DSR, PBO < 0.2); D7a one-sided 5 % holdout test; DM vs random walk for the drift prior; Holm over tiers A+B; NW t on symbol-day P&L [shmm §Verdicts; shmm_b §Short answer].
- **Data:** Bybit low-cap perps incl. delisted; 228,965 IS symbol-days (tier A); 310,378 symbol-days total (tier B); 5 USD lot; new Rust bar engine `crates/at-shmm` [shmm §Short answer].
- **Key numbers** (IS / HO):
  - H-SHMM-1 drift prior: bucket rank IC -0.072 (t -5.1) / -0.062 (t -2.9); DM vs RW t -0.04 / +0.09: inconclusive / inconclusive.
  - H-SHMM-2 grid-scale VR: pass share 0.684 [0.676, 0.691] / 0.662 (LB 0.653); median VR 0.845 / 0.853: supports / supports.
  - H-SHMM-3 level-vol, cascades: inconclusive / inconclusive; H-SHMM-4 pump gate (CUSUM lead 5.0 h / 4.25 h, false alarm every 5.2 d, removes 11 % / 13 % of squeeze losses): inconclusive; H-SHMM-5 pivots: inconclusive.
  - H-SHMM-S1 tier-A grid (frozen k 2.5, g 1.5, J 2, w_mu 1): -0.0050 USD/symbol-day (t -0.78) / -0.0153 (t -1.70), DSR 0.0003, PBO 0.14; all 400 tier-A configs lose in-sample; 0.52 stops per symbol-day: inconclusive / inconclusive [shmm §Verdicts].
  - H-SHMMB-1 stop + exit cost falls 99 % (-0.0037 -> -0.00002 USD/symbol-day, p < 0.001): supports / supports, but fills fall from 2.8 to 0.10 per symbol-day. H-SHMMB-2 inventory slope: variance ratio 0.119 [0.079, 0.184] IS / 0.169 HO, net not non-inferior: inconclusive IS / supports HO. H-SHMMB-S1: +0.0055 (NW t 0.45) / -0.0091 (t -0.53), DSR 0.0004 (N 4,720), PBO 0.106, Holm (A+B) 0.66: inconclusive / inconclusive; 20 worst symbol-days -1,143 USD vs total +514 [shmm_b §Short answer].
- **Conclusion:** keep the drift prior as a cross-sectional ordering (bottom quintile decays about 5 % a month faster), do not size from its level; "No live or paper pilot is supported" [shmm]; tier B "solved the stop problem, but by not trading" [shmm_b].

### SPREADMM: maker execution and inventory management for spread trades

- **Family label:** `SPREADMM` (H-SPREADMM-1..8): 8 ids; commit 04eb171, 2026-12-08 ("appended after calibration and before any evaluation-window number") [spreadmm header]. Report `research/reports/spreadmm_2026-12-08.md`.
- **Motivation:** can maker legs, legging and Avellaneda-Stoikov spread quoting deliver the mechanism spreads (XAU/XAUT, CL/BZ; control SPCX/TSLA) at lower cost?
- **Primary:** none designated. Inference: one-sided tests, Holm across ids, NW t on hourly P&L; all periods clean-holdout era (calibration 11-07..11-30; evaluation 12-01..12-07, ~4.1 days per pair).
- **Key numbers (evaluation):** H-SPREADMM-1 (b) cheaper than (a): +0.86 bp/rt (8 maker fills, p 0.39) [L1420]; -2 (c) cheaper: +4.79 bp/rt (p 0.085, Holm 0.34) [L1421]; -3 taker-taker book net -339 bp/day (NW t -7.76): contradicts [L1428, corrected row; first row L1422 was gross of fees]; -4 -8.0 bp/day [L1429]; -5 -19.6 bp/day [L1430]; -6 maker fills adversely selected -3.91 bp (p 0.04): supports [L1425]; -7 contradicts [L1431, corrected]; -8 forward shadow 14 days +0.16 bp/day (t 0.07): inconclusive [L3737].
- **Conclusion:** "No execution style makes these spreads pay" [spreadmm §Bottom line].
- **Flag:** engine equity was gross of fees in the first EVAL rows of H-3/4/5/7; corrected rows appended (L1428-L1431), wrong rows remain (L1422-L1424, L1426-L1427) with contradictory verdicts for the same id [spreadmm §2].

## Relative-value programmes

All spreads are log ratios s = ln(P_A / P_B) [house rule; e.g. tsx header, spreadmm header]. Registration-timing note as for the MM blocks: before 2026-12-20 the pending YAML enters git in the study commit.

### SPREADS programme as a whole (PAIRS, SPREADS2, SPRFX, SPRGB, ECMDTW, SPREADS3, SPREADSB, SPREADSC)

- **Family labels and ids:** `PAIRS` H-PAIRS-1..9 (9; commit 4cb3869, 2026-12-08; report `pairs_2026-12-08.md`); `SPREADS2` H-S2-1..6 (6; e3ff887, 2026-12-08; `spreads2_2026-12-08.md`; H-S2-6 forward registered after the study, SPREADS2_b); `SPRFX` H-SPRFX-1..12 (12; 88b6946, 2026-12-09; `sprfx_2026-12-09.md`); `SPRGB` H-SG-1..5 (5; 09dff81, 2026-12-09; `sprgb_2026-12-09.md`); `ECMDTW` H-ED-1..5 (5; pending afa5660, 2026-12-09; `ecmdtw_2026-12-09.md`); `spreads3` H-SP3-1..6 (6; e02ef1c, 2026-12-09; `spreads3_2026-12-09.md`); `spreadsb` H-SB-1..11 (11; 23ce94f, 2026-12-10; `spreadsb_2026-12-10.md`); `spreadsc` H-SPC-1..8 (8; 669b7f6, 2026-12-10; `spreadsc_2026-12-10.md`). Total 62 ids. (H-S2 / H-SP3 without the hyphen-number suffix belong to other families.)
- **Motivation:** the user's instinct that hard-mechanism pairs (gold tokens vs spot gold, one coin in USDT vs USDC, dated futures vs perp, leveraged ETFs vs underlying, IBIT vs BTC, WTI vs Brent) revert and can be traded [pairs §Bottom line]; later phases test conditional fair values, VECM / FAVECM / TVECM / MS-VECM, DTW lead-lag, and a walk-forward portfolio of spread sleeves.
- **Primary hypotheses:** none designated at block level.
- **Inference:** blocked K-fold (K6) and CPCV with PBO; walk-forward; Holm within blocks; Wilcoxon across pairs; NW t; econ gate (inference, bootstrap, breaks, stability, DSR); cost levels TT (taker/taker), MT (make the thin leg, take the other; "our realistic cost"), MM, VIP, REB [spreads2 §Summary table, §Verdicts].
- **Data:** Bybit perps 5m klines and funding (PAIRS / TSX stores), 1 s recorder (2026-12-09), cash/futures daily history up to 11 years (SPREADS3), 40 new mechanism pairs (SPREADS3); spread era 2026-01-21..12-06 for SPREADSC [spreads3, spreadsb, spreadsc].
- **Key numbers:**
  - PAIRS: z-band gross hit rate 90-99.9 % on same-underlying pairs, but deviations 2-6 bp vs ~26 bp four-leg taker round trip; H-PAIRS-1, -2, -3 contradict IS and HO [L1405-L1413]; H-PAIRS-4 (Brent/WTI perps) contradicts HO [L1415]; H-PAIRS-5 cash Brent-WTI levels revert over 20 days: slope -0.33 (NW t -3.9, n 898) IS supports [L1417], HO -0.61 (18 rows) inconclusive [L1418]; LETF off-hours convergence slope -0.45 (t -7.5, exploratory) [pairs §Bottom line].
  - SPREADS2: 12 of 15 replication spreads do not pay at MT; pooled S/MT stream -103 bp/day, S/MM -64 bp/day; four exploratory post-cutoff pairs pass at MT with PBO < 0.5 (PAXG USDT/USDC K-fold Sharpe 9.2, BTC calendar 2.6, NVDL/NVDA 6.1, CONL/COIN 11.8) but rely on maker fills on thin legs; H-S2-1 C vs S +0.26 Sharpe (Wilcoxon p 0.40) inconclusive [L1432]; H-S2-2, -3, -4 contradict [L1433-L1435]; H-S2-5 HO -26 bp/day at MM, 5/5 pairs negative: contradicts [L1436] [spreads2 §Bottom line, §Verdicts].
  - SPRFX (long CL / short BZ): the $7.65-8 gap is a price level, not a premium; Bybit funding -2.7 bp/day (-7.5 %/yr Jul-Dec, t -2.5); rolled-futures roll-clean drift -4.2 bp/day IS (-10.6 %/yr, t -2.6); no distributed lags (BIC k = 0); H-SPRFX-1, -2 supports; H-SPRFX-3, -5, -6, -7, -11 contradict; -4, -12 contradict (exploratory) [L1462-L1473; sprfx §Short answers].
  - SPRGB: same-delivery-month WTI/Brent stationary 2007-2026H1 (ADF p 0.001, half-life 2.8 months); roll-adjusted spread a unit root (half-life 1,100+ days); Bybit BZUSDT/CLUSDT ADF p 0.45; H-SG-1 GARCH bands supports [L1445]; H-SG-2 contradicts [L1446]; H-SG-3 cash WTI-Brent profitable at futures-like costs: contradicts [L1447]; H-SG-4 supports IS [L1448] [sprgb §Short answers].
  - ECMDTW (report verdicts only, **no rows in hypotheses_results.jsonl**): H-ED-1 ECM vs S Sharpe at MT +4.0 (Wilcoxon p 0.042, Holm 0.12) inconclusive; H-ED-2 DTW lag 0 bars in 13/13 pairs: contradicts; H-ED-3 contradicts; H-ED-4 inconclusive (8/11, binomial p 0.11); H-ED-5 forward pending [ecmdtw §Verdicts].
  - SPREADS3: H-SP3-1 mechanism predicts stationarity: 19/22 M = 3 vs 3/11 M ≤ 2 (Fisher p 0.0014) IS, 23/26 vs 4/13 (p 0.0005) HO: supports / supports [L1480-L1481]; H-SP3-5 mechanism × tradability rank vs OOS Sharpe ρ -0.22 (p 0.91): contradicts [L1486]; H-SP3-2 long-history daily book: contradicts / contradicts [L1482-L1483]; H-SP3-6 ECM beats static z-band: supports / supports [L1487-L1488].
  - SPREADSB: "The last price is not a quote": on 73 PAXGPERP no-print bars the last close lay outside the L1 half-spread in 85 %; charging the measured 12.4 bp turns PAXG's K-fold Sharpe from 3.65 into -9.2 ("PAXG_USDC ECM is not a strategy. It is a stale-print artefact"); H-SB-1, -2 FAVECM contradict [L1489-L1490]; MS-VECM fits better (+4.6 nats/day) but does not trade better; H-SB-5 method validity supports [L1493]; H-SB-7 EWY_KODEX200 survives quoted spreads supports [L1495]; H-SB-10 kill rules contradict [L1498] [spreadsb §Bottom line].
  - SPREADSC: sleeves uncorrelated (mean |ρ| 0.12, effective bets 3.8 of 5): H-SPC-1 supports / supports [L1500-L1501]; best allocation (max diversification, 10 % vol) CAGR 10.2 %, Sharpe 0.69, MaxDD 9.5 %, Calmar 1.07 vs BLEND 60/40 + spec A CAGR 11.9 %, Sharpe 0.64, MaxDD 21.2 %: H-SPC-2 contradicts / contradicts [L1502-L1503]; spread era realistic Sharpe -1.07 (CAGR -4.7 %) vs upper bound +3.41: H-SPC-5 supports [L1507]; adding 6 spread sleeves lowers Sharpe by 1.55: H-SPC-4 contradicts [L1506]; H-SPC-8 survives trial count: inconclusive [L1512] [spreadsc §Bottom line].
- **Conclusion (programme):** "The mechanism predicts stationarity, not profit ... The tightest arbitrages produce the smallest deviations" [spreads3 §Bottom line]; "The spread sleeves add nothing at realistic fills. All of their apparent value is the fill / stale-price artefact" [spreadsc §Bottom line].
- **Flags:** ECMDTW H-ED-1..4 verdicts are in the report but have no result rows; forward ids H-PAIRS-6..9, H-S2-6, H-SG-5, H-ED-5 have no result rows.

### RELX (R2a, R2b, R3a): relationship map and strategies

- **Family labels:** `RELX-A/B/C/D/E/F/G/H/X` (H-RELX-1..39; R2a = 1..22, R2b = 23..39) and `RELX-R3a` (H-RELX-R3a-1..4, H-RELX-R3F): 44 ids. Registration: R2a draft f0d929f (2026-12-20) -> registration c2fbbe6 (2026-12-21, "before any statistic"); R2b draft bc23942 (2026-12-21); R3a draft 8b17705 (2026-12-21) -> registration 3942952 (report provenance) [relx_r2a, relx_r3a headers]. Reports `relx_r1_data_2026-12-20.md`, `relx_r2a_2026-12-21.md`, `relx_r2b_2026-12-21.md` (+ tables), `relx_r3a_2026-12-21.md` (+ tables); literature `lit_relx_2026-12-20.md`.
- **Motivation:** map relationships between crypto price, OI, funding, account long/short, taker flow and cross-asset structure (stage R2, effect sizes only), then convert the supported ones into strategies (R3).
- **Primary hypotheses:** none designated; R2 'rel' rule = Holm within the hypothesis IS AND one-sided 5 % HO test in the same direction; R3 'std' rule (walk-forward IS, Holm, DSR, PBO, HO).
- **Data:** universe U (Binance / Bybit perps, 23 majors for long/short ratio), data edge 2026-12-18 21:00 UTC; IS < 2026-07-01 ≤ HO.
- **Key numbers:**
  - H-RELX-16 account long/short crowding: 24h slope per sd -0.026 sigma IS [-0.038, -0.014] / -0.076 HO [-0.112, -0.039]; 72h -0.031 / -0.102; tau 0.05 quantile slope -0.103 / -0.194: supports / supports [L2467-L2468]; Fama-MacBeth ~0 HO (+0.008), i.e. a time-series crowding effect [relx_r2a §Plain-words].
  - H-RELX-7 Avellaneda-Lee residual s-score reversal: 4h -0.0165 (t -5.6) IS / -0.0148 (one-sided p 0.0495) HO: supports / supports (after a bug fix) [L2449-L2450].
  - IS-only supports: H-RELX-13 flush reversal (t -3.0) [L2461]; H-RELX-11 BTC lower-tail spillover [L2457]; H-RELX-8 [L2451]; H-RELX-36 within-sector reversal [L2523]; HO-only supports H-RELX-18 [L2472].
  - Contradicted IS: H-RELX-1 serial dependence negative at every bar size (rho1 -0.011 at 4h IS) [L2437]; H-RELX-10 [L2455]; H-RELX-20 weekend lag-1 ACF lower (interaction -0.021, t -8.6) [L2475]; H-RELX-22 [L2479]; R2b: H-RELX-23 flow decay [L2497], -25 cross-impact [L2501], -39 small sequence models [L2528]; "No R2b relationship supports in both segments" [relx_r2b §Plain-words].
  - R3a: R3a-1 crowding gate on TRB EW 4h book +0.0006 units/day (t 0.15, Holm 0.88), DSR 0.39, PBO 0.93, book Sharpe 0.680 vs 0.682 IS [L2481-L2482]; R3a-2 BTC/ETH LS_mkt timing walk-forward IS +8.8 bp/day (t 1.65, one-sided p 0.049, Holm 0.15), Sharpe 0.75 (2022-07..2026-06; 0.13 from 2021-11), HO +12.9 bp/day (t 0.87, Sharpe 1.34), DSR 0.51, PBO 0.31: inconclusive / inconclusive [L2483-L2484]; R3a-3 sizing inconclusive [L2487-L2488]; R3a-4 market-neutral s-score book -50 ×1e-4 risk units/day IS (t -20.5), -46 HO (t -7.5), Sharpe about -10: contradicts / contradicts [L2485-L2486]; R3F not started [relx_r3a §Plain-words].
- **Conclusion:** "Crowding is not monetisable through these four rule shapes after costs"; keep LS_mkt as a tail input, stop using the A-L s-score as a standalone 1h entry signal [relx_r3a].
- **Disclosure:** R3a rules were designed after seeing R2a effect sizes, so the R2a holdout is not a clean test of R3a [relx_r3a header].

### RGM: equities + metals up / oil down regime (user view 2026-12-17)

- **Family labels:** `RGM_S` (H-RGM-1..5), `RGM_D` (6..10), `RGM_P` (11), `RGM_BTC` (12), `RGM_WF` (13), `RGM_R` (14), `RGM_F` (F1..F3): 17 ids. Commit b4fedfd, 2026-12-17 (H-RGM-1..14 before any result; F1..F3 after) [rgm §Short answer]. Report `research/reports/rgm_2026-12-17.md`.
- **Key numbers:** regime ON on 16 % of days, median spell 3 days; H-RGM-11 persistence contradicts [L2024]; no regime-conditional edge (Holm); best unconditional: risk parity long equities + metals with trend-gated oil short Sharpe 0.48 IS, gold/oil log-ratio trend 0.42, both lost in the 118-day holdout; H-RGM-5 oil short-only contradicts IS [L2000]; H-RGM-13 walk-forward selector inconclusive / contradicts [L2021-L2022] [rgm §Short answer].
- **Conclusion:** "No strategy has a significant regime-conditional edge."

### TSX / TSX2: SpaceX (SPCX) vs Tesla (TSLA)

- `TSX` H-TSX-1..8 (commit 293ecc8, 2026-12-08; registered after exploratory description, before any confirmation-segment number), `TSX2` H-TSX2-1..5 (forward only; e721eaf, 2026-12-08). Reports `tsx_2026-12-08.md`, `tsx2_2026-12-08.md`.
- log(SPCX/TSLA) is a unit root at 5m, 1h, daily (Engle-Granger p 0.20-0.69); 5m z-score book lost in every exploratory cell (-17 to -55 bp/trade); H-TSX-1..3 inconclusive [L1399-L1401], H-TSX-4, -5 contradict [L1402-L1403], H-TSX-6 co-movement during merger talks supports [L1404]; TSX2 forward ids have no rows [tsx §Bottom line].

### XG: the Bybit gold complex (XAUTUSDT vs XAUUSDT)

- **Family labels:** `xg_level/mr/drivers/carry/print/closed/tick/dated/usdc/event` H-XG-1..27 (27 ids). Registered 23:12 UTC 2026-11-29 (diary "XG design frozen") [xg header]; commit 24a6d71, 2026-11-30. Report `research/reports/xg_2026-11-29.md`.
- **Key numbers:** H-XG-1 s1 stationary: 0/22 weeks stationary: contradicts HO and IS [L975-L976]; H-XG-2 z-score reversion maker-first: n 66 trades, gross +6.6 bp, fees 9.5, funding -0.5, net -3.4 [-5.4, -1.5] bp/trade: contradicts [L981-L982]; H-XG-3 drivers (XAUT token discount) supports [L989-L990]; H-XG-5 funding differential sign persists 0.230 bp per 4h print (t 5.6, n 912) ≈ 5.0 %/yr: supports [L991-L992]; H-XG-6 holding s1 for carry net -0.24 bp/day (t -0.3): inconclusive [L995-L996]; H-XG-11 Sunday pre-reopen trade -5.0 [-9.8, -0.1] bp: contradicts [L1011]; tick stage H-XG-13, -14 contradict [L1030-L1033] [xg §1].
- **Conclusion:** "No arbitrage between XAUTUSDT and XAUUSDT survives costs ... What is real is carry" [xg §1].

### XT: cTrader (BlackBull CFDs) vs Bybit perps

- **Family labels:** `xt_gap/leadlag/cross/weekend/quality/depth/volume/carry/fix` H-XT-1..17 (17 ids). Commits 2136a31 (2026-11-28; XT, XT_b) and 89d96ba (2026-11-29; XT_c, XT_d stage 2). Report `research/reports/xt_2026-11-28.md` (design frozen before results, diary).
- Rows exist only for H-XT-1, -2, -3, -4, -8, all clean_holdout inconclusive, dated 2026-12-27 [L3738-L3742]; the other 12 ids have no rows. Stage 1 was mainly infrastructure (Bybit L1 recorder, cTrader MCP poller 20 req/s; BTC/ETH CFDs unsubscribed so the pilot recorded nothing for them) [xt §1].

## Forecast-model programmes

### MODX: model benchmark (stages 1-4, 3b, 3c, F2)

- **Family labels:** `MODX-<n>` one family per id (H-MODX-1..9, F, S2, S3, S4, 21..31, 41..59, 61..64 (`MODX-F2`), 71..74, 81..87, 91..94): 62 ids.
- **Registration commits:** stage 1 0a5f09c (2026-12-22, "before any MODX statistic"); stage 2 4170c90 (after stage-1 results d5ea514, before any stage-2 fit); stage 3 24fd338; stage 3b b64359c (after stage-3 results 46c7d1e); stage 3c dc29175 (2026-12-23, after stage-3b results 3ea2d25); stage 4 0919430; stage-4 forward leads 2ff1b80 (POST-HOC, disclosed); MODX-F2 a7e8232 (after stage-2 results b4049b6). Reports `modx_stage1_2026-12-22.md`, `modx_stage2_2026-12-22.md`, `modx_stage3_2026-12-22.md`, `modx_stage3b_2026-12-22.md`, `modx_stage3c_2026-12-23.md`, `modx_stage4_2026-12-22.md` (+ tables); catalogue `research/programs/modx_catalogue_2026-12-22.md`.
- **Motivation:** user request (charter "research first, rigorous ML"): many model families, spec variants, assumption checks; do state-space / HMM / classifier / sequence models forecast the next-bar distribution or direction better than simple baselines, and does any filtered state improve spec A trades as a gate? Stage 4: the user's geometric view of levels and reflexive order-flow persistence [modx_stage1 §Plain-language summary; modx_stage4 §The question].
- **Primary hypotheses:** stage umbrella ids H-MODX-S2 / S3 / S4 have no result rows; stage 4 marks **H-MODX-41 ("Stage 4 primary": aligned-context × persistent flow lowers excess hold)**; stages 1-3 have per-claim ids without a single primary.
- **Inference:** purged walk-forward with yearly refits; holdout fitted once on earlier data; log score (nats/bar) vs CLIM-t and log-HAR-t; Brier skill; Holm within cells; PBO; DSR for gates (N = 232); HAC t; IS 2025-2026H1 for sequence models [modx stage reports §Method].
- **Data:** 19 series (8 crypto perps 4h and 1d; GLD, TLT, QQQ daily); stage 2 gates on 15 universe-L symbols not used in stage 1; stage 4 SRZ zone touches on 8 lake majors resolved on 1m bars; stage 3c 20 perps 2023-01..2026-12.
- **Key numbers** [stage reports §Verdicts]:
  - H-MODX-1 (stage 1) T3-HMM beats CLIM-t at 4h crypto: +0.0065 nats/bar IS (t 7.1), +0.0077 HO (p 0.013): supports [L2589-L2590].
  - H-MODX-2 some variant beats HAR-t: best T3-HMM -0.0121 IS (t -6.2), -0.0152 HO (t -2.8): contradicts at 4h [L2595-L2596].
  - H-MODX-4 MS-AR(1) sign Brier vs ZOO-logit: +0.00050 IS (Holm 0.014), +0.00081 HO (p 0.020): supports at 4h [L2607-L2608].
  - H-MODX-5 gate: best regime gate Δ +0.10 R (Holm 0.57), DSR 0.79 at N 232: inconclusive [L2613-L2614]. H-MODX-7, -8, -9 assumption checks support (EM restarts matter in 15.0 % of 608 WF fits; PBO 0.00-0.24) [L2617-L2621].
  - Stage 2: H-MODX-22 Student-t Kalman fix supports (6/6 pairs) [L2659-L2660]; H-MODX-21 HAR-standardised t-HMM beats HAR-t: 4h +0.0041/+0.0052 IS, +0.0026 HO (p 0.18); TradFi +0.0071 IS, +0.013 HO (p 0.021) [L2653-L2658]; H-MODX-24 sticky regimes cost density skill (4h -0.0044, t -5.3): contradicts [L2663-L2664]; H-MODX-25 4h direction cells (linear SVM +0.00098 IS, +0.00059 HO; XGBoost +0.00077, +0.00099): supports at 4h [L2665-L2666]; H-MODX-30 vol-state gate on new symbols Δ +0.042 R (Holm 0.12) / +0.006 R, DSR 0.07: inconclusive [L2686-L2687].
  - H-MODX-62 sign-or-skip book on the stage-2 direction cells, 6.5 bp per unit turnover: LINSVM-rz -1.9 bp/bar (HAC t -3.3, Sharpe -1.5), XGB -2.3 bp (t -4.4) IS per report; row base net mean -1.5589 bp (gross +0.3367, cost 1.8957) [L2690]: contradicts IS / inconclusive HO [L2691].
  - Stage 3: H-MODX-71 NLinear-96 Student-t head vs HAR-t +0.017 nats/bar IS (t 6.4), +0.018 HO (t 3.8): supports [L2858-L2859]; H-MODX-73 direction: inconclusive [L2862-L2863].
  - Stage 3b: vs 1-minute RV forecasters LIN-T-96 vs RVX M0 -0.0138 IS (t -4.3), -0.0132 HO: H-MODX-81 contradicts [L2866-L2867]; H-MODX-83 contradicts [L2870-L2871]; H-MODX-82 NLinear-t beats LIN-T supports [L2868-L2869]; H-MODX-85 spec A Sharpe diff -0.01 IS (p 0.54), +0.14 HO: inconclusive [L2874-L2875].
  - Stage 3c: 20-symbol spec A book IS (1,078 trades per source) Sharpe robust_bc 0.81 / RVX M0 0.79 / ACFR 0.71; max DD 173 / 166 / 166 R; HO (103 trades) 1.76 / 1.83 / 1.97: H-MODX-91..94 inconclusive [L2880-L2886].
  - Stage 4: H-MODX-41 primary contrast F-a1 -0.25 pp (z -0.43) IS / -2.89 pp (p 0.048) HO: inconclusive / inconclusive [L2622-L2623]; H-MODX-50 ordinal RPS +0.00030 (t 4.0) / +0.00050 (p 0.013): supports / supports [L2644-L2645]; H-MODX-53 latent flow state beats AR(1)-t on flow density +0.022 nats/bar (t 23.8) / +0.014 (t 9.1): supports [L2646-L2647]; H-MODX-56 fade/follow strategy: every variant loses after costs (inconclusive rows) [L2651-L2652].
- **§3a / book:** no MODX stream added to the book.
- **Conclusion (programme):** "Use log-HAR-t (range-based) as the scale forecaster" (stage 1); "the input decides, not the architecture" (3b); "robust_bc is as good as or better than the 1-minute-RV sigmas for spec A" (3c); "treat levels as places to put orders ... not as directional biases" (4).
- **Forward ids without rows:** H-MODX-F, -57, -58, -59, -61, -63, -64.

### INTX: interactions, regime-dependent dynamics and shock decay (14 ids)

- `INTX-S1` H-INTX-1..11, `INTX-S2` H-INTX-S1..S3; draft c3bcc3c, registration aac5d52 (2026-12-20, before any statistic) [intx header]. Report `intx_2026-12-20.md`. Data: system L, 15 perps, 2022-01-01..2026-12-13; DCX; GDELT news.
- Key numbers: H-INTX-1 2-regime TVAR beats seasonal VAR: 10/12 cells Holm-significant IS, +0.006 to +0.045 nats/bar IS, +0.013 to +0.111 HO: supports / supports [L2290-L2291]; H-INTX-2 STVAR vs TVAR -0.0018 (t -3.2): contradicts [L2292-L2293]; H-INTX-6 power-law shock decay: contradicts / contradicts [L2300-L2301]; H-INTX-11 weekend continuation slope 0.117 (symbol-clustered t 4.85) IS, 0.042 (t 1.1) HO: supports / supports (sign) [L2310-L2311]; H-INTX-S1 trading TVAR: 0/12 cells pass std; IS gross +3.1 to +9.8 bp/trade, net -6.5 to -13.3 bp: contradicts / contradicts [L2312-L2313]; S2, S3 not run (gate) [intx §Verdicts].

### JUMPX: overshoot and continuation of alt jumps (9 ids)

- `JUMPX-S1` H-JUMPX-1..7, `JUMPX-S2` S1/S2; draft 5102705, registration 9d92f03 (2026-12-20) [jumpx header]. Report `jumpx_2026-12-20.md`.
- User's case (weekend, BTC up, +10..12 % band, IS 2,742 events): median 12h MFE +3.7 %, P(R>0) at 12h 0.40. H-JUMPX-1..5 inconclusive in both segments [L2318-L2327]; H-JUMPX-6 calibrated continuation: contradicts IS [L2328]; H-JUMPX-7 give-back ≈ 40 %: contradicts / contradicts [L2330-L2331]; strategy ids not run (gate).

### NNX (20 ids) and NNE (17 ids): neural distributional forecasts

- NNX: `nnx_fc/of/pt/mi` H-NNX-1..20; commit 5dab578 (2026-12-04, design stage 1). Report `nnx_results_2026-12-05.md`. H-NNX-1 NNX-Q beats the desk Student-t at 1h/4h (quantile score): 1h -0.0024 (t -8.9) IS, -0.0053 [-0.0067, -0.0040] HO (Holm 1.1e-5): supports / supports [L1185-L1186]; H-NNX-2 24h -0.0042 / -0.0108 (Holm 0.004): supports / supports [L1187-L1188]; H-NNX-3 P(r>0) Brier skill: inconclusive [L1189-L1190]; H-NNX-7 sign-or-skip net of 9.5 bp: 4h -0.044 R/day (t -3.9) IS; 24h HO +0.122 R/day (Sharpe 3.4, Holm 0.072): inconclusive [L1197-L1198]; H-NNX-12 Kronos-mini zero-shot: contradicts / contradicts [L1273-L1274].
- NNE: `nne_*` H-NNE-1..17; commit 9636b24 (2026-12-05, registered before any NNE model was trained). Report `nne_gen1_results_2026-12-06.md`. Stage A purged blocked 5-fold CV (898,436 rows, 2021-05-25..2026-06-30), LORD++ at q 0.05 for holdout reads, deflated p. H-NNE-1 pruned+rewound NNX-Q rel -0.44 % (t -3.74), deflated p 0.9998: inconclusive [L1221-L1222]; H-NNE-2 ≥ 80 % sparse non-inferior: supports IS, HO -0.08 % (Holm 0.034) inconclusive [L1223, L1230]; H-NNE-5 continual training +0.27 % worse: contradicts IS [L1228]; H-NNE-14 best gen-1 model Brier skill: supports IS / inconclusive HO [L1300, L1302].

### MACROSP: FRED-MD real-time inflation forecasts and spatial econometrics (33 ids)

- Families `MACROSP_N/calib/S/PC/U/D/NB/INT`; H-MACROSP-1..18 (+ 19..28 MACROSP_b, 29..33 MACROSP_c), all "registered before any fit"; commit 05b5a39 (2026-12-13; same commit as results). Report `macrosp_2026-12-13.md`.
- Key numbers: FRED-MD diffusion index does not beat AR at any horizon (H-MACROSP-1, -2 inconclusive) [L1747-L1748]; only an equal-weight forecast combination survives Holm (1 of 336 cells); H-MACROSP-6 fan-chart calibration 84 % coverage at 80 % (core PCE 2015-2026): supports IS [L1757]; H-MACROSP-7 state unemployment spatially clustered (75 % of months vs 90 % bar): inconclusive IS / supports HO [L1723-L1724]; transformers (H-MACROSP-24, -25, -29) inconclusive [L1764-L1766]. Forecast as of 2026-12-13: CPI YoY 3.7 % Dec 2026 (80 % band 3.4-4.1) [macrosp §1].

### OFX (9 ids), H-OF1..7 (order flow)

- OFX `ofx_*` H-OFX-1..9; commit 8641aab (2026-11-29; design frozen 06:02 UTC per diary, two post-hoc extra-trial sets labelled). Report `ofx_2026-11-29.md`. 23 perps, 464 symbol-days, 66.4 M prints. H-OFX-1 type stability: inconclusive [L959-L960]; H-OFX-4 "who trades" adds to ordinal forecast: inconclusive / contradicts [L965-L966]; H-OFX-5 next-window flow state predictable: supports / supports [L967-L968]; H-OFX-7 nonlinear challengers supports / supports [L971-L972]; H-OFX-8 proportional-odds fails: supports / supports [L973-L974].
- H-OF1..5 (family `order_flow`, commit ffeccc0 bulk): HO-only rows; H-OF1 anomalies flag vol: contradicts [L238]; H-OF2 direction: contradicts [L239]; H-OF5 BTC leads alts: contradicts [L242]. H-OF6 / H-OF7 forward tests (registered 2026-11-10, runner v0.1.0): H-OF6 est 1.426 [1.2963, 1.5719] after 31 of 14 needed forward days, inconclusive (interim) [L3861]; H-OF7 est 0.0445 (t 0.4582, 678 cluster-hours, need 40) inconclusive [L3862]. LAKE-DUP re-checked these two forward tests (see LAKE-DUP).

### Vol tournament / vol models (H-VM1..6, H-VCL1..5) and ML signals (H-NN1..12)

- H-VM1..5 (`vol_model`; commit ffeccc0 bulk; report `vol_tournament_2026-11-10.md`; 46,065 symbol-days, 38 symbols; date-averaged QLIKE, NW t, MCS, Holm): H-VM1 panel HAR beats per-asset HAR: supports IS (Holm 0.003) / inconclusive HO [L228, L232]; H-VM2 HAR-Q / log-HAR beat HAR: supports / inconclusive [L229, L233]; H-VM3 range inputs beat RV: contradicts / contradicts (GK-HAR +5.4 % t 4.9 / +15.7 % t 4.8 worse at 1d) [L230, L234]; H-VM5 winner persists: supports HO [L236]. H-VCL1..5 (`vol`): H-VCL1 multi-scale HAR supports / supports [L50-L51]; H-VCL2, -3, -5 contradict both segments [L84-L94].
- H-NN1..12 (`ml_models` / `ml_interpretability`; reports `ml_signals_2026-11-12.md`, `ml_signals_round2_2026-11-12.md`, `ml_micro_2026-11-12.md`, `ml_hourly_xasset_2026-11-12.md`): H-NN1 nonlinear beats log-HAR for next-day vol: MLP -8.0 % QLIKE (t -2.92) IS, XGB -15.7 % (t -2.40) HO, pooled inconclusive (different winner per segment) [L300-L302]; H-NN3 interactions matter (TreeSHAP share 33.4 % / 34.1 %): supports [L306-L308]; H-NN4 / H-NN9 sparse autoencoder named states: contradicts [L309-L311, L315-L317]; H-NN8, H-NN11 nonlinear next-hour vol beats baseline: supports [L312-L314, L343-L345]; H-NN6 no next-minute direction: supports [L323-L325].

## Early specification workstreams WS01..WS14 (2026-11-26/27), brief

Source: `research/reports/synthesis_2026-11-27.md` ("Ten workstreams ... Every hypothesis was registered before testing; every result is in research/hypotheses_results.jsonl (835 rows)"), per-workstream reports `ws01..ws14_2026-11-27.md`; scoreboards `SCOREBOARD.md`, `SCOREBOARD_2026-11-12.md`, `SCOREBOARD_2026-11-13.md`. Pending commits (results committed together): WS01 c087ff3 (2026-11-26), WS02 d2d5805, WS04 bf1ea90, WS05 bf61842, WS07 34463bb, WS08 b4e3343, WS10 5fdf32b, WS12 c0d2aba, WS14 1a9ed17 (all 2026-11-27).

- **WS01 audit** (`audit` / `audit_refine`, H-WS01-1..11): registry-wide BH/BY over 596 result rows; "BY10 keeps 47 of 123 effect supports" [commit c087ff3 subject]; H-WS01-1..3 supports [L597-L599], -4..8 inconclusive, -10 contradicts IS [L634]; -9, -11 no rows.
- **WS02 data quality** (`data_quality`, H-WS02-1..12): gap map incl. machine-down windows (Modern Standby); 7 supports, 5 contradicts (pooled rows L795-L806).
- **WS04 vol model / distribution** (H-WS04-1..7): clock log-HAR on 5m RV with a release dummy (loghar_cr) beats live robust_bc by 35 % (1h) and 44 % (4h) QLIKE on the holdout (t -8.8 / -4.9); Student-t ν ≈ 3.5-3.8 [synthesis §2-3]; H-WS04-2, -3 supports / supports [L707-L710]; H-WS04-5 contradicts / contradicts [L713-L714].
- **WS05 jumps / dependence** (H-WS05-1..17, 11b): CPI/NFP/FOMC minutes multiply jump intensity ~76× and variance ~14-16×; joint crashes 1.6× fatter than Gaussian (t-copula ν ≈ 6); 2-3 same-side crypto positions ≈ 1.3 independent bets [synthesis §3-4]; mixed verdicts L647-L673.
- **WS07 regime specs** (H-WS07-1..10): regime gating fails as a directional edge [synthesis §1]; H-WS07-1, -5 supports / supports [L717-L718, L725-L726]; H-WS07-2, -3 contradict IS [L719, L721].
- **WS08 predictability grid** (`predict` / `xsect` / `macro`, H-WS08-1..22): 196 predictor × asset × horizon cells (1h-30d) with IVX, Stambaugh, joint block bootstrap and Romano-Wolf: 2 survive, both at 1h and both net negative after costs [synthesis §1]; H-WS08-1, -3, -12 supports / supports [L747-L748, L755-L756, L810-L811]; H-WS08-14 contradicts / contradicts [L771-L772].
- **WS10 costs / impact** (H-WS10-1..15): pegged-limit entries at the touch cost 3.1-3.8 bp all-in vs 5.5-6.2 bp taker; stop slippage ~1 bp mean, p99 10-18 bp [synthesis §5]; H-WS10-1 contradicts HO [L689]; -4, -5 contradict pooled [L693-L694].
- **WS12 ML models** (H-WS12-1..9): adding the high-low range captures most of what small deep nets learn [synthesis §2]; H-WS12-1, -3, -5, -9 supports in all segments [L674-L688, L792-L794]; H-WS12-4 contradicts [L683-L685].
- **WS14 interpretability / xs networks** (H-WS14-1..13): the xs networks' "relative strength" is a volatility-drag units effect [synthesis §1]; H-WS14-1, -4, -10, -12 contradict in all segments [L605-L607, L614-L616, L638-L640, L641-L645]; H-WS14-5, -9 supports pooled [L637, L626].
- Synthesis bottom line: "No directional edge survives proper inference ... Volatility and risk are forecastable, and our current sigma is the wrong model ... Trend is fragile, not proven" [synthesis §What we now believe]. (WS16 trend ids H-WS16-1..17 exist but are outside this section's assigned list.)

## META and META2: meta-studies of the research record (registered verdict tables only)

### META (H-META-1..9)
- Family `META`, 9 ids; registered alone in commit 884953b (2026-12-26) before any feature-wise statistic [meta header]. Report `research/reports/meta_2026-12-26.md`; codes `meta_2026-12-26_codes.csv`. Inference: L2 logistic models M0/M2/M3 with family-cluster bootstrap (2,000 draws), Wilson intervals; outcome Y_strict.

| id | claim | estimate [95 %], p | verdict | row |
|---|---|---|---|---|
| H-META-1 | survival falls with complexity C (M0) | +0.354 [+0.139, +0.562], p_neg 0.998 | **contradicts** (it rises; low 8.3 %, mid 14.8 %, high 18.9 %) | L3219 |
| H-META-2 | persistent > near-martingale targets (M2) | +0.623 [-0.027, +1.257], one-sided p 0.029 | supports (marginal) | L3220 |
| H-META-3 | C × near_martingale < 0 (M3) | +0.041 [-0.412, +0.465], p 0.58 | inconclusive | L3221 |
| H-META-4 | named payer raises survival (trading) | +0.098 [-0.741, +0.699], p 0.42 | inconclusive | L3222 |
| H-META-5 | external / practitioner sources survive less | -0.685 [-1.402, -0.113], p 0.009 | supports | L3223 |
| H-META-6 | high turnover survives less (strict) | -0.301 [-1.073, +0.429], p 0.22 (soft -0.727, p 0.006) | inconclusive | L3224 |
| H-META-7 | non-single breadth survives more | -0.291 [-0.944, +0.725], p 0.72 | inconclusive (opposite sign) | L3225 |
| H-META-8 | priors rank outcomes but are optimistic | AUC 0.746 [0.682, 0.806]; gap +0.198 [+0.170, +0.226] (n 988, 109 clusters) | supports | L3226 |
| H-META-9 | sign agreement early 2/3 vs late 1/3 | 5 / 6 agree (payer flips) | supports | L3227 |

Source: [meta §3].

### META2 (D-META2-1..12, D-META2-R)
- Family `META2`; registered alone in 13dae1b (2026-12-27) before any META2 statistic [meta2 header]. Report `research/reports/meta2_2026-12-27.md`. Forward test on S_new = 180 new ids, 16 clusters, 10 strict survivors. Only the registered forward-test/classification ids are listed here; base-rate tables (D-META2-8, -10, -11) and process lessons (-12) are covered elsewhere.

| id | claim | estimate | classification | row |
|---|---|---|---|---|
| D-META2-1 | META's frozen M2 scored on new ids | AUC 0.54 [0.29, 0.73], p(AUC ≤ 0.5) 0.32; predicted 0.097 vs rate 0.056; Brier skill -0.012 | **FAILS** | L3780 |
| D-META2-2 | persistence (H-META-2) | +0.027 [-0.050, +0.079], p 0.23 | CONSISTENT | L3781 |
| D-META2-3 | payer (H-META-4) | -0.011 [-0.081, +0.044], p 0.68 | FLAT (soft: CONSISTENT +0.058, p 0.14) | L3782 |
| D-META2-4 | external source (H-META-5) | n 3 external, 0 survivors | UNTESTABLE | L3783 |
| D-META2-5 | complexity tier | +0.025 [-0.075, +0.19], p 0.34 | CONSISTENT | L3784 |
| D-META2-6 | stage (measure vs monetise) | +0.006 [-0.092, +0.149], p 0.48 | CONSISTENT (soft: FLAT) | L3785 |
| D-META2-7 | prior calibration after divide-by-3 | mean prior 0.1465 vs rate 0.0555; gap +0.0909 [+0.033, +0.165], p 0.001; AUC 0.71 [0.58, 0.87] | STILL-OPTIMISTIC | L3786 |
| D-META2-9 | exhausted directions (rule) | external strategies 4/150 (upper bound 6.7 %) EXHAUSTED; seven LOW-YIELD (e.g. E1 clock/calendar 1/48) | EXHAUSTED: E9; LOW-YIELD: E1, E3, E4, E5, E6, E10, E13 | L3788, L3792 |
| D-META2-R | recommendation rule | charter verdict "partly"; priors STILL-OPTIMISTIC | descriptive | L3792 |

Source: [meta2 §1, §2, §4; Plain-language summary].

## LEDGER: forward-read ledger and programme-level trial count

- Family `LEDGER` (D-LEDGER-1..3, D-LEDGER-R; descriptive): registered alone in a1310bf (2026-12-27) before any sum, bound or posterior [ledger §Provenance]. Report `research/reports/ledger_2026-12-27.md`; files `research/ledger/forward_reads.yaml` (172 entries), `research/ledger/trials.yaml`.
- Key numbers: 109 live forward reads (77 fed by a running process, 32 passive); 73 of 109 (67 %) chosen after their results were seen; expected false "successes" under the global null 5.425 among 98 live edge reads (p_any independent 0.9964; book-clustered 0.9926) [L3705-L3706]; book-read likelihood ratio 3.333 for H-BOOKV1-Fc (prior 0.25 -> posterior 0.5263; at prior/3, 0.08 -> 0.23) [L3707]; programme-wide N on 2026-12-27 = 13,166 (TREND 2,028, OPTIONS 1,244, EXTERNAL 866, FORECAST 1,117, RV 2,295, MM 4,894, CALENDAR 196, TREND_OVERLAY 138, GEOMETRY 107, CARRY 76, XS 60, DECISION 3, OTHER 142); 15 inconsistencies in programmes' own Ns, largest TRENDSR N 424 double-counting WS16 and TRX (+189), which "flows into every later trend and intake N (1,119 ... 1,932)" [ledger §Plain-language summary].
- Feeds flagged: fpt_fwd failing since 2026-12-11; forward_tests runner stopped 2026-11-27 (11 November confirmations stalled); H-SPREADMM-8, XT-1..8, XG-17..19, WMN-15 without rows at LEDGER time (H-SPREADMM-8 and XT-1/2/3/4/8 rows were appended later on 2026-12-27, L3737-L3742).

## LAKE-DUP: ambiguous primary keys in the lake (audit, 2026-12-28)

- No registered ids; read-only audit. Report `research/reports/lakedup_2026-12-28.md`; follow-up LAKE-TIEBREAK implemented in commits 0b27250 / a0115d0 (deterministic per-key revision order in every PIT reader, Python = Rust) [git log].
- Key numbers: flow_3s 204,650,808 keys / 285,400,354 rows, 39,964 ambiguous same-file ties (all from 2026-12-09 onward); flow_bars 4 ambiguous cross-file; alt_series 78 ambiguous; bars, liquidations, funding, open_interest, ls_ratio ties all benign [lakedup §2].
- Impact: H-OF6 ratio 1.426 moves by ≤ 1e-4 (CI edge 3e-4) between extreme picks, H-OF7 by < 1e-6; both verdicts unchanged (inconclusive); BOOKX / BOOKV1 / TRENDSR / CB / IN1F / OPTX / FOMCW forward reads unaffected; research outputs reading flow_3s over 12-09..18 (msr, spreadmm, execv1c, voltf, intraday_geometry) non-reproducible only on affected minutes [lakedup §4].

## Data issues and inconsistencies noticed while compiling this section

1. **Pre-registration is git-provable only from ~2026-12-20.** Before that, each block's pending YAML first enters git in the same commit as its results (e.g. WKMM 1e31c3a at 15:18 UTC vs first WKMM row 15:13 UTC; WMS ffd4f88 at 03:28 UTC vs first row 03:24 UTC; MACROSP 05b5a39). Early ids (H-RB, H-TF, H-VM, H-NN, H-OF, H-MMR) first appear in the bulk commit ffeccc0 covering 2026-11-08..15. From SHMM / INTX / JUMPX / RELX / MODX (2026-12-20/22) and every 12-24..12-27 block, a separate "registration (before any statistic)" commit precedes results. The reports' own statements ("registered before any statistic") are the only evidence for the earlier blocks.
2. **Row `verdict` vs block verdict.** Several programmes store a segment-level `verdict` that differs from the block/overall verdict inside `metrics`: CASCADE (L3396 contradicts vs hypothesis_verdict inconclusive; L3402 supports vs inconclusive; L3408 inconclusive vs contradicts), FUTTAIL (L3844 supports vs verdict_overall inconclusive), SQZH (L3811, L3819 HO contradicts vs overall inconclusive), EXECV1C (segment_reading vs overall). The paper should cite the overall verdict and say so.
3. **PAPERX HO rows vs report.** Rows L2029, L2031, L2033, L2043, L2045 record HO "contradicts" (sign flip with p 0.76-0.85) and L2037 records HO "supports", while the report's "under the registered criterion" column calls all of them inconclusive.
4. **SPREADMM contradictory duplicate rows.** First EVAL rows of H-SPREADMM-3/4/5/7 (L1422-L1424, L1426-L1427) were computed gross of fees; corrected rows L1428-L1431 were appended and the wrong rows remain (H-SPREADMM-3: supports at L1422, contradicts at L1428).
5. **Holdout-guard bug.** `intake1.common.verdict_3a` and `compb.common.verdict_trade` did not require an IS pass before HO "supports"; COMPB appended correction rows L3137, L3138 (H-CB-SX1, -SX3). INTAKE1 / INTAKE2 used the unguarded function, but neither block has any HO "supports" row, so no recorded verdict there is affected.
6. **ECMDTW has report verdicts but no result rows** (H-ED-1..5; 0 rows in hypotheses_results.jsonl).
7. **DSR trial counts are inflated by a double count.** LEDGER: TRENDSR's N 424 counts WS16 and TRX twice (+189), and this "flows into every later trend and intake N (1,119 ... 1,932)". The DSR values reported for INTAKE1 (N 1,375), INTAKE2 (1,497), INTAKE3 (1,539), COMPA (1,597) and COMPB (1,932) use that chain. Programme N also differs between same-day reports: LEDGER 13,166 vs SQZH "PROGRAM N 13,232".
8. **MODX-62 magnitude.** Report: LINSVM-rz -1.9 bp per bar (HAC t -3.3); row L2690: base net mean -1.5589 bp (gross +0.3367, cost 1.8957), likely a different aggregation; the verdict (contradicts IS) agrees.
9. **Cascade proxy timing.** CASC-LONG found that the CASCADE / PAYSCAN cascade bar reads the OI snapshot from t - 8 h (OI drop 4-8 h before the move's bar); recorded CASCADE / PAYSCAN verdicts are unchanged but describe a lagged proxy.
10. **Forward ids without rows** (pending or never fed): H-IN1F-01..03, H-COMPA-F1, H-CB-F1, H-PAPERX-F1..F3, H-ALTWK-F1..F5, H-WKMMX-19/20, H-WKMMT-F, H-MMATTR-F1, H-MODX-F/57/58/59/61/63/64, H-PAIRS-6..9, H-S2-6, H-SG-5, H-ED-5, H-TSX-7/8, H-TSX2-1..5, H-XT-5..7, -9..17, H-WMN-15, H-NNX-10/11. LEDGER additionally flags stalled feeds (fpt_fwd since 2026-12-11; forward_tests runner stopped 2026-11-27).
11. **Late rows.** H-SPREADMM-8 (L3737) and H-XT-1/2/3/4/8 (L3738-L3742) were appended on 2026-12-27 after LEDGER had listed them as missing.
12. **Flawed-estimator rows kept.** H-WKMM-1/3/5/6 (MAD-sigma estimator) are recorded as computed alongside the b-versions registered after the flaw surfaced.
13. **Lake ambiguity.** LAKE-DUP: 39,964 ambiguous flow_3s ties from 2026-12-09 onward (DuckDB peer order arbitrary). H-OF6/H-OF7 verdicts unchanged (ratio moves ≤ 1e-4); EXECV1C, SPREADMM and other flow_3s-based outputs over 12-09..18 are non-reproducible on the affected minutes. Fixed going forward by LAKE-TIEBREAK (0b27250).
14. **Shared futures panel print.** COMPA: 6J has a -90 % one-day return on 2001-12-17 that the roll cleaner keeps (affects DYNT only; no verdict depends on it).
15. **Commit naming.** For SHMM, SHMM-B, RELX-R3a, INTX and JUMPX the pending YAML's first commit is the *draft* (ce6f2f7, 0f1b87d, 8b17705, c3bcc3c, 5102705); the reports cite a later registration commit (cb9849e, 6ba7084, 3942952, aac5d52, 9d92f03). Both are listed above where relevant.
16. **XT stage 1** produced no cTrader quotes for BTC/ETH (CFDs unsubscribed); only 5 of 17 XT ids have rows.
