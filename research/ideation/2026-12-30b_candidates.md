# IDEATION-13 2026-12-30b: back to the surviving cells. Trend hindsight in the v1c sleeves, TradFi and futures traits, survivor replications on Deribit and the TradFi panel, and futures relative value (charter v3)

**Status.** Candidates only. Nothing here is registered, tested or downloaded. The desk registers and launches what it picks (docs/RESEARCH_PROTOCOL.md: register first, then test). Section 7 lists 13 exact checks (D-ids) that need no prior. Four of them carry the trend-premium questions this round was asked to reopen, because those questions have an exact answer and no holdout that could ever test them (section 4).

**Provenance.**
- **Inputs read:**
  - CLAUDE.md and docs/RESEARCH_PROTOCOL.md (section 3a, the book-candidate tier);
  - research/reports/meta3_2026-12-29.md (charter v3 kind caps; PS-1, TW-1, IP-1, RB-1, SC-1, AC-1; the exhausted list), meta_2026-12-26.md (cells: vol forecast 21.8 %, relative value 15.0 %, persistent 17.6 %), meta2_2026-12-27.md (E1-E13 and their reopen conditions; the trend premium and book v1c as the only survivors);
  - docs/BOOK_V1.md (sleeves, construction, the de-biased reference);
  - research/PIPELINE.md at origin/main 9470b2b (running: IDEATION-13, DESKFIX-9; queue 0-13; the whole 'Done recently' list through SWEEP);
  - IDEATION-12 (research/ideation/2026-12-30a_candidates.md and _top20.csv), whose format and columns this file follows;
  - the reports behind every trend, vol and RV verdict cited below: trendsr, trendx, volmon, voltf, ws16, v1c-honest / v11u (D-V11U-1..6), futtail, metals, cotrisk, corr, tailx, repl, repl2b, sigaud, tfrisk, sessig, audit3, sweep, spreads3 and the SPRFX / SPRGB / PAIRS rows;
  - research/hypotheses.yaml at origin 9470b2b (2,625 ids) and research/hypotheses_results.jsonl at origin (4,550 lines). Every id proposed below was checked against the registry: none collides.
- **Live and frozen code read (comparators):**
  - trend sleeves: src/ai_trader/research/trendsr/engine.py (Cfg: lb_mult, use_gvol, use_gdd, use_buffer, exec_mode, sleeves), trendsr/data.py (roll detection: largest overnight gap in the contract-cycle window, accepted if ratio > 2 or volume ratio > 2.5; Panama adjustment), v11u/fastv11.py (reproduces V11_trendonly exactly; precompute(cfg) and keep_inst), agent/trend_sleeves.py, trend_spec.py; the stored WS16 variant trades (298 variants);
  - book: bookv1/spec.py (v_i, L_k, M, e_k; TGT 10 %, CRYPTO_CAP 0.60), bookx/book.py (vol_scale), stress.py;
  - traits and replications: tailx/model.py and data.py, repl/tailxbn.py, repl/fcapbn.py, repl2b/freadbn.py, sigaud/stats.py, tfrisk/dchecks.py (house_sigma_series), sessig/common.py, sweep/common.py and run.py;
  - desk: scripts/live_xs_v4.py (the v4 shadow band AUDIT3 audited).
- **Light pilot** under the governor (`--mb 800 --slots light --threads 1 --name ideation13`; three scripts, all rc 0). They returned counts, date ranges, schemas and hashes only. No outcome statistic of any candidate was computed. Section 2 has the numbers.
- sha256[:16] of the pinned comparators: trendsr/engine.py cdd55f225898008d, trendsr/data.py 4d2467b6b3057453, v11u/fastv11.py d732f18167dead5b, cotx_data.py 30752cf0834afadc, bookv1/spec.py 90ffa6e7fc2191cb, bookx/book.py a0395fd86eb3aa2f, stress.py ca2871231f45b374, trend_spec.py 34dee507670a80a7, agent/trend_sleeves.py 8f942fc98a493223, tailx/model.py c92de0ff0f915381, tailx/data.py 0b472b4a39cac48c, repl/tailxbn.py e1ae136d8e45a680, repl/fcapbn.py 8e2b2477940c6780, repl2b/freadbn.py 60d311a1b6cea67c, sigaud/stats.py 020423b1930c38bf, tfrisk/dchecks.py 7cbd85365af645cc, sessig/common.py 92c92bd84486fb34, sweep/common.py 408aed400578c353, sweep/run.py 6585cfb561df256f, config/strategies.yaml 0ba826c6dce8a69f, config/risk.yaml eaf6db4b90207623.
- **Seen before writing (disclosed):** every verdict in the reports above, in particular:
  - trend: TRENDSR-1 IS Sharpe 0.33 and V11 trend-only 0.57 (t 2.37); TRENDSR-2a's V0 with lookbacks x0.5 falls to 0.10; TRENDX-7 per class (metals supports IS, equity and energy contradict HO); TRENDX-3/4 (5 of 69 coins, walk-forward coin selection loses); WS16-11 (PBO 0.42, SPA p 0.60, DSR 0.988 at N 110); WS16-4/5 (no exit or stop variant beats the signal-flat exit or the 4-sigma stop); VOLTF-17/18/22/23 (CPCV median 0.70 IS, PBO 0, parameters stable, walk-forward re-selection loses to the fixed grid); V1C-HONEST (20 % coin hindsight; walk-forward picks V11 every year) and V11U (list hindsight small; de-biased v1c about 1.0);
  - traits and replications: TAILX (+0.057 / t 3.82 IS, +0.077 / t 4.51 HO; vanishes at 4h and daily), H-REP-TAILX-BN (filler bars), TRT-SIGBIAS (partial 0.34 / 0.51), TRT-TFSESS (HO inconclusive), H-REP-FCAP-BN and H-REP-FREAD-BN (both support), TRT-SWEEP-SHARE (0.875 / partial 0.806; TradFi swept 8-13 % in cash hours vs 18-20 % otherwise);
  - RV and vol: SPREADS3's 30 long-history cash spreads (mean Sharpe -0.02), the Brent-WTI rows, VOLMON (futures HAR beats EWMA, DM t 2.5, no sizing gain), H-VOLTF-4 (GK range on crypto: IS inconclusive, two HO passes), AUDIT3's v4 24h relative band arm (miss 0.297 / 0.240 against 0.20).

  No per-market trend Sharpe, neighbourhood percentile, TradFi tail count, weekend ratio, variance ratio, spread half-life, Deribit funding ratio or range-based forecast was computed.
- Files: this report and `research/ideation/2026-12-30b_candidates_top20.csv` (round 10-12 columns).

## 0. Summary

- **Raw ideas screened: 86.** 20 are specified candidates (section 6). 13 are exact checks (section 7).

| screen | meaning | raw ideas |
|---|---|---|
| KEEP | specified candidate (top 20) | 20 |
| D | exact check: a count, a replay, a percentile or arithmetic (section 7) | 13 |
| VAR | folded into a kept candidate or a D-check as an arm | 10 |
| DUP | registered id, finished programme, forward read | 15 |
| LOW | no decision would use the answer | 7 |
| EXH | on the exhausted list | 7 |
| POW | underpowered on the data on disk | 5 |
| DATA | needs a download, a recorder or paid data (section 9) | 4 |
| CLOSED | settled by published numbers or venue rules | 3 |
| CUT | below the cut (section 10) | 2 |

- **Six programmes**, ranked by programme EIV (primary + half the EIV of its best four secondaries, as in rounds 3-12). '(uncapped)' uses analyst / 3 without the v3 kind caps.

| # | programme | primary | prior | candidates | prior sum | power-weighted | programme EIV | (uncapped) |
|---|---|---|---|---|---|---|---|---|
| 1 | **TFTRAIT**: per-symbol risk traits on 317 Bybit TradFi perps (TAILX's tail rate, SIGBIAS's vol-of-vol, the US-open jump) and TRT-SWEEP-SHARE on TradFi pegs | REP-TAILX-TF | 0.200 | 5 | 0.95 | 0.53 | **0.73** | 0.78 |
| 2 | **FUTPANEL**: relative value on ~20 economically linked futures log ratios, pair half-life as a trait, range-based vol and the vol-of-vol trait on the 46 V11 markets | OSA-FUTRV-AR | 0.100 | 6 | 0.71 | 0.31 | **0.51** | 0.55 |
| 3 | **DBTFUND**: H-FCAP-2 and H-AUD-FREAD on a third venue (Deribit BTC / ETH perp funding, 2019-2026), with IP-1 later reads | REP-FCAP-DBT | 0.183 | 4 | 0.77 | 0.32 | **0.43** | 0.43 |
| 4 | **TRENDHS**: the trend premium inside v1c. Parameter hindsight in V11 and spec A, roll artefacts, the combined de-biased expectation (four D-checks), and whether per-market trend profitability is a trait | TRT-V11-MKT | 0.117 | 2 (+4 D) | 0.23 | 0.05 | **0.32** (+ D) | 0.32 |
| 5 | **CRYTRAIT**: per-coin weekend variance ratio and trendiness on the survivorship-free allperp and TRX C panels | TRT-WKND-COIN | 0.150 | 2 | 0.25 | 0.15 | **0.31** | 0.31 |
| 6 | **LATEREAD3**: the xs.v4 24h relative band on 2027 lines (registration only, before 2027-01-04) | AUD-XSV4-REL24-L | 0.030 | 1 | 0.03 | 0.02 | **0.05** | 0.16 |

TRENDHS ranks fourth by EIV but carries the round's most decision-relevant numbers in its D-checks (D-V11-PARAM, D-SPECA-PCTL, D-FUT-ROLL, D-V1C-DEBIAS3). Exact checks have no prior and no EIV, so they do not show in the table.

- **What the screen found before any test:**
  1. **The trend premium's open questions are hindsight measurements, and hindsight has no holdout.** What the desk still does not know about the trend sleeves is how much of their in-sample Sharpe comes from choices made with hindsight:
     - coins (V1C-HONEST: 20 %) and the market list (V11U: small) are measured;
     - **parameters are not**. V11's parameters came from the external authors' backtest, which overlaps our 2005-2026 in-sample window. TRENDSR-2a already showed that V0 with every lookback halved falls from 0.33 to 0.10. WS16-11's PBO for spec A's 110 variants is 0.42.

     A neighbourhood percentile, a CSCV PBO and a walk-forward re-selection are exact computations on a declared grid. A six-month holdout cannot test them, which is why V1CH and V11U were D-ids. So they are D-checks here (D-V11-PARAM, D-SPECA-PCTL), feeding one arithmetic update of the de-biased v1c expectation (D-V1C-DEBIAS3) that the Fc / FcP / Fb reads are judged against.
  2. **Most other trend robustness questions are answered.** Per class (TRENDX-7), per decade and lookback (TRENDSR-2a/2c), exits and stops (WS16-4/5), vol gates and CPCV on the crypto grid (VOLTF), breadth and coin selection (TRENDX-3/4) and convexity (H-TR-13, H-PAPERX-4) are all DUP.
     - The futures panel starts in 2000, so a pre-2005 replication has about four years after warm-up (POW).
     - A clean holdout of six months cannot test any trend claim at its natural horizon. The one trend hypothesis kept, TRT-V11-MKT, carries an IP-1 later read to 2028.
  3. **Roll handling is a book-integrity question nobody has counted.** V11 runs on yfinance front-month splices with a detected-roll rule. D-FUT-ROLL counts accepted rolls against the contract cycle and the V11 P&L earned on expected-roll days without an accepted roll. A material share would mean the FUT sleeve's in-sample return carries roll gaps (a fix is a new TRENDSR version, the user's call).
  4. **The TradFi panel is the best independent sample on disk for the survivors.**
     - 317 Bybit TradFi perps at 1h from 2026-04-01 to 12-01 (884,706 bars): three months before the cutoff and five after.
     - TAILX and SIGAUD excluded TradFi symbols, and the desk places TradFi stops.
     - So H-TAILX-1 (a META3 survivor whose Binance replication failed on filler bars) and TRT-SIGBIAS (strict, 12-29) can be replicated on a universe neither saw, with a decision attached: per-symbol TradFi stop allowances.
     - The data begin in April, so TAILX's 180-day window cannot be used. D-TAILX-W60 checks on TAILX's own crypto sample that a 60-day window still carries the trait, before registration.
  5. **Deribit funding is a third venue for H-FCAP-2 and H-AUD-FREAD.** Both already replicated on Binance, so the information value is lower and the decision value small (no live change). The series runs 2019-06 .. 2026-12-30 for BTC and ETH and keeps updating in the lake. HO power is about 0.4, so both carry later reads.
  6. **Relative value on futures is mostly closed.**
     - SPREADS3's 30 long-history cash spreads averaged -0.02, and Brent-WTI is settled (SPRFX, SPRGB, PAIRS).
     - What has not been tested is the commodity-processing and metal ratios: cracks, crush, gold / silver, platinum / palladium, copper / gold, grains, livestock, plus curve, equity-size and FX-cross ratios. The futures panel holds them back to 2000.
     - FUTPANEL tests them at the own-structural cap (0.10), with the user's methodology (model families, hierarchical clustering, assumption tables) as arms, and keeps the monetisation separate at 0.03.
  7. **Options history offers nothing new that is not exhausted.**
     - Option-implied inputs are incremental conditioners (0.02) and monetisation is exhausted.
     - The ETH maker-saving replication already exists inside H-OPTW1-7 (its E7 cells).
     - The irreplaceable files appear here only in D-OPT-HASH: a read-only sha256 manifest for the off-disk backup the user already chose.
- **Recommended first three** (section 8):
  1. **The exact-check block** (13 D-ids). The premise checks (D-TF-1H-QA, D-TAILX-W60, D-DBT-FUND-QA, D-FUTRV-LIST, D-FUT-OHLC, D-ALLPERP-PIT, D-FUT-ROLL) gate their programmes. D-V11-PARAM and D-SPECA-PCTL are registered as descriptive ids with TRENDHS and run with it.
  2. **TFTRAIT** (premise, registration, run), before the 20:30 UTC window.
  3. **TRENDHS** (registration of TRT-V11-MKT, its later read and the four D-ids, then the 96-configuration V11 grid with fastv11), before the window if a slot frees by about 12:00 UTC, otherwise from 2027-01-01 02:00 UTC. LATEREAD3 is a registration only and must be committed before 2027-01-04.
- **Expected yield, honestly.**
  - The 20 priors sum to **2.94**. Weighted by judged power, they sum to **1.37**.
  - META3 found two-segment measurement claims 2.7x optimistic. Thirteen ids here are two-segment or two-part measurements. Read it as **1-3 strict supports now**, most likely REP-SWEEP-TF and REP-VOV-TF (near-mechanical), plus later reads resolving 2027-04 .. 2028-01.
  - The decision-relevant output of the trend programme is a number, not a verdict: the parameter haircut and the updated de-biased v1c expectation.
  - No candidate is a trade, an overlay or an 'X beyond Y's history' forecast. One monetisation and one post hoc re-test are priced at 0.03.

## 1. Charter v3, and how this screen applies it

| v3 element | how this screen applies it |
|---|---|
| Kind caps (audit 0.30, replication 0.20, trait 0.15, mechanical 0.10, own structural vs alternative 0.10 or 0.20 with HO power >= 0.5 stated, event / overlay / monetisation / post hoc 0.03, 'X beyond Y's history' 0.02) | Prior = min(analyst / 3, cap). Kinds kept: replications 9 (three later reads), traits 6 (one later read), own structural vs alternative 3 (one later read), monetisation 1, post hoc re-test 1. OSA-FUTVOL-RANGE is priced at 0.167 (analyst / 3), which the 0.20 cap allows only if its premise states HO power >= 0.5 (judged 0.7); otherwise 0.10. No desk audit is kept as a hypothesis: the audit-shaped trend questions are D-checks (finding 1) |
| PS-1 premise step | Each programme's D-P step reproduces its comparator before registration:<br>- TFTRAIT: H-TAILX-1's P1 statistic rebuilt exactly with tailx.model (+0.057 / t 3.82 IS) and with the 60-day window (D-TAILX-W60); SIGAUD's bias statistic rebuilt on 3 crypto coins; tfrisk's house sigma on 3 TradFi symbol-days; TRT-SWEEP-SHARE's crypto 0.875 rebuilt from SWEEP's frame, plus the TradFi fill counts per part; D-TF-1H-QA;<br>- TRENDHS: fastv11 official equals trendsr daily_futures V11_trendonly (IS Sharpe 0.56631); a single grid configuration's runtime and RAM; D-FUT-ROLL;<br>- DBTFUND: H-REP-FCAP-BN's and H-REP-FREAD-BN's statistics rebuilt from repl / repl2b outputs; D-DBT-FUND-QA (1h vs 8h columns, units, the decile pin rule, Deribit 1h bars ending 2026-10-10);<br>- FUTPANEL: D-FUTRV-LIST (the declared spread list, each leg's contract cycle, one-leg roll days), D-FUT-OHLC, the V11 sigma series equal to fastv11's Pre.sigma;<br>- CRYTRAIT: D-ALLPERP-PIT; SIGREP's pooled weekend multiplier re-read;<br>- LATEREAD3: the AUDIT3 arm (0.297 / 0.240) re-read from its output, and the v4 weights hash |
| PS-1 proxy rule (b) | Named proxies: yfinance front-month splices for futures prices (D-FUT-ROLL bounds the roll artefact; contract-level truth is paid, data gap 5); daily UTC Sat-Sun returns for 'weekend' on crypto (a 1h arm on the 25 long-history lake coins checks the proxy: if the two per-coin ratios rank below Spearman 0.6, the 1h arm becomes primary for those coins); Deribit funding-only F1-lite features where Deribit lacks OI or bars |
| PS-1 mechanics (c) | NYSE sessions from costaud.premise.session_of (DST-aware); house sigma from tfrisk.dchecks.house_sigma_series with its burn-in; trendsr.data's roll detector, unchanged; Deribit 8h funding = the sum of the eight 1h prints (checked in D-DBT-FUND-QA) |
| PS-1 metric sanity (d) | Variance ratios with the Lo-MacKinlay heteroskedasticity-robust form and a minimum of 120 returns per half; ratios with floors (weekday variance > 0; house sigma > 0); log scores with TAILX's shrinkage so a zero count is finite; QLIKE on variances floored at the 1st percentile per market |
| TW-1 | Nothing is tuned on outcomes. The V11 grid is declared (6 lookback multipliers x 4 binary switches = 96). The 60-day TAILX window is forced by the data start and checked on the parent sample (D-TAILX-W60). The 20-day RV horizon, the z-band (2 / 0 / 4) and the 18-20 spread list are fixed before registration |
| IP-1 | Later reads are registered with their blocks where the stated HO power is below 0.5: REP-TAILX-TF-L, TRT-V11-MKT-L, REP-FREAD-DBT-L, REP-FCAP-DBT-L, OSA-FUTRV-AR-L. The premise may add more (section 10) |
| RB-1 | Each run refuses to start until its D-P output exists with every check passed |
| SC-1 | None is a trading claim except MON-FUTRV (`tier3a_eligible: true`, `tier3a: false` until it passes). Every other id: `tier3a_eligible: false` |
| AC-1 | This file was committed on a fetched base with one captured BASE, a push without force and compare-and-swap on local main |
| Exhausted list | Screened out (EXH): option-implied inputs to vol or tails; COT crowding as a vol or trend-break input; macro PCA for vol; option monetisation; vol-gated trend and vol-forecast sizing of V11; trendiness or the weekend ratio as weekly cross-sectional return predictors; OI-confirmed or order-flow-HMM gates on trend |
| Principle 1 (LLM never backtested) | No candidate scores an LLM decision |

## 2. Data inventory (what these candidates read; counts only; nothing new is downloaded)

| dataset | location | verified today (pilot) | consequence |
|---|---|---|---|
| Futures panel (V11 inputs) | data/research/cotx/raw (57 files), trendsr/raw (26), trendsr outputs | 46 V11 markets; first non-zero position in TRENDSR's V0 instrument table 2005-01 .. 2006-07 for 39, later for BRN and FESX9 2012, NIY 2009, UB 2015, RTY 2022, BTC 2023, ETH 2026; cotx daily_close 29 series, 14,232 rows, from 2000 (DX from 1971; BZ, RTY and BTC start later; the others hold 693-1,665 rows before 2005) | TRENDHS, FUTPANEL; a pre-2005 V11 replication has about 4 years after warm-up (POW) |
| Futures forward feed | data/research/trendsr/forward/raw | refreshed 2026-12-29 23:15 UTC | later reads TRT-V11-MKT-L and OSA-FUTRV-AR-L have a feed |
| COT history | data/research/cotx/panel.parquet | 48,032 report-rows, reports 1986-01-15 .. 2026-12-16 | on disk; every COT direction is DUP or EXH (section 5) |
| V11 / book streams | trendsr/daily_futures (V0..V12, 2002-07 .. 2026-12-22), v11u/streams (20 universes), bookx/streams (323 sids, 1,735,598 rows), bookv1/book_daily_v1c (2,182 days) | present | D-V11-PARAM, D-V1C-DEBIAS3, D-V1C-LKCAL |
| WS16 variant trades | data/research/ws16/trades | 298 variants x 23 coins, 611,495 rows | D-SPECA-PCTL needs no new simulation |
| WS16 / PKTAUD trend trades | pktaud/er_trades | 4,941 (IS longs 2,200 / shorts 2,397; HO 174 / 170) | context for D-V1C-DEBIAS3 |
| TRX bars | trx/bars C_1d / C_4h (191 perps, 188 ever members, 2020-03 .. 2026-12), F (11 CFDs), P | C_4h 800,072 rows | TRT-VR-COIN (point-in-time membership) |
| allperp (survivorship-free) | data/research/allperp | 1,124 perps with daily klines 2024-12-01 .. 2026-12-28 (446,546 rows), funding 2,385,886 rows, OI 4h 2,174,079 rows; closed perps included | TRT-WKND-COIN, TRT-VR-COIN daily arm |
| TradFi perps 1h | data/research/eq/klines/1h | 317 symbols, 2026-04-01 .. 12-01, 884,706 bars (columns t, o, h, l, c, v, turnover) | TFTRAIT; IS is three months |
| TradFi underlyings | eq/yahoo 1d and 1m | 65 symbols; 1d 2026-04 .. 12; 1m only 2026-11-25 .. 12-01 | perp vs underlying replications POW (section 5) |
| Lake bars | data/lake/bars | Bybit last 1h 92 symbols, 1,277,681 rows (25 start 2020-2025, 67 in 2026); 4h 308,510; 1d 51,569; mark 1h from 2026-10; index 1h 18 symbols; Deribit 1h 2 symbols to 2026-10-10; Binance 1h / 1m 1 symbol | lake TradFi subset for REP-TAILX-TF-L; 1h weekend arm |
| Lake funding / OI / L-S / liquidations | data/lake | funding 173,454 rows (92), OI 300,547, ls_ratio 258,238 (23), liquidations 640,476 (239 symbols, 11-08 ..) | context only |
| Deribit funding, DVOL, SVI | lake alt_series source=deribit / deribit_svi | perp_funding_1h and _8h BTC, ETH 2019-06-01 .. 2026-12-30 (66,814 rows each); dvol_close 2021-03 ..; 12 SVI series x 2, 5,127 daily fits 2020-01 .. 2026-12-29 | DBTFUND |
| Flow tape | lake flow_3s / flow_1m; data/archive/flow_3s | 53 / 51 dates (2026-11-07 .. 12-30); archive 50 + 50 dates | SWEEP outputs (stored) only; no new flow pass |
| SWEEP / EXECCOST / COSTAUD outputs | data/research/sweep, execcost, costaud | TradFi decision-sides 242,112 (EXECCOST) | REP-SWEEP-TF reads stored tables |
| TAILX / SIGAUD / REPL tables | data/research/tailx (P1 23 coins, BY1H 624, TX 564), sigaud, repl, repl2b | present | premise reproductions |
| xs.v4 journal | data/journal (live_xs_v4) | present to 12-30 | LATEREAD3 |
| Option history (read-only, irreplaceable) | data/research/options (BTC 83 monthly files 2020-01 .. 2026-11, 5,371,664 rows), options_eth (26 files 2024-11 .. 2026-12, 1,501,510), deribit_ticks (btc and eth: 768 day files each 2024-11-21 .. 2026-12-28 + manifest), deribit_rec (tob 244, trades 243), tardis_deribit (81 monthly files 2019-04 .. 2026-10 + manifest) | metadata only | D-OPT-HASH (read-only manifest); nothing writes there |
| Disk | C: | 29.5 GB free | the 20 GB floor arrives about 2027-01-13 (DCHK-9 / DATAOPS rates) |

## 3. Method

- **Generation.**
  1. For each surviving cell named by META / META2 / META3 (the trend premium and book v1c; vol forecasts; relative value; persistent traits; replications of strict survivors; desk audits): what question is still open, and what data on disk could answer it without a download?
  2. For each strict survivor (H-TAILX-1, H-FCAP-2, H-FIX-5, H-AS1, H-RV4, TRT-SIGBIAS, TRT-SWEEP-SHARE, H-AUD-FREAD, AUD-SIG-TFSESS): which independent universe on disk has not been used? Answers: the TradFi 1h panel, Deribit funding, the futures panel.
  3. For the trend sleeves in v1c: which part of the in-sample Sharpe is still uncorrected for hindsight (parameters), and which mechanics were never counted (rolls)?
  4. For the user's methodology (memory: many model families, assumption checks, PCA / hierarchical clustering, COT, geometry): where does it apply without breaking the exhausted list? Answers: as arms inside FUTPANEL and D-V11-PARAM (effective N by clustering); COT and geometry are DUP (section 5).
- **Screens, in order:** a decision uses the answer; novelty against the registry, PIPELINE and rounds 1-12; the exhausted list; a measurable truth on disk; power, including whether any holdout can test the claim at all; look-ahead; then prior and EIV.
- **Prior:** min(analyst / 3, v3 kind cap). **EIV** = prior x V x F + 0.02 x L (V payoff 1-5, F feasibility 0-1, L what a null teaches 0-3), as in rounds 1-12.
- **Statistics (house rules):** log returns and log ratios; Spearman and partial Spearman with unit and block bootstraps (2,000) and a Fisher companion for traits; log scores and paired Brier differences with clustered bootstraps; Clark-West and Diebold-Mariano with cluster HAC for forecasts; Holm within a programme's secondaries; Sidak at `ledger.n_trials(family)` and PROGRAM as the harsh reading; MDE = 2.49 x SE.
- **Segments.** IS / HO split at 2026-07-01 wherever data straddle the cutoff (TradFi panel, futures, allperp, Deribit). Part A / Part B (H-AS1's split at 2026-12-03) only for REP-SWEEP-TF, whose fills are all post-cutoff.
- **Where a number has an exact answer it is a D-check, not a hypothesis.** Neighbourhood percentiles, PBO on a declared grid, roll counts, combined de-biasing arithmetic, capacity shares and hashes are exact.

## 4. The surviving cells and the trend premium's open questions, laid out

**The trend premium in v1c: what is answered, and what is left** (published numbers; no data read for this table):

| question | answered by | what is left | form here |
|---|---|---|---|
| Does trend pay per futures class? | TRENDX-7: metals supports IS; equity / energy contradict HO; others inconclusive | nothing new on this data | DUP |
| Is the FUT sleeve stable across decades and lookbacks? | TRENDSR-2a/2c (V0: x0.5 lookbacks 0.10 vs 0.33; 2000-09 Sharpe 0.23) | V11's own neighbourhood (lookbacks x gates x buffer x fill timing) never run | **D-V11-PARAM** (96 configurations) |
| How much of v1c's Sharpe is hindsight? | V1C-HONEST (coins 20 %), V11U (list small; walk-forward picks V11 every year) | parameters, both sleeves | **D-V11-PARAM, D-SPECA-PCTL, D-V1C-DEBIAS3** |
| Is spec A's configuration overfit? | WS16-11: PBO 0.42, SPA p 0.60, DSR 0.988 at N 110 | zoo_ew's rank among its own neighbours; walk-forward re-selection out of sample | **D-SPECA-PCTL** (stored trades) |
| Do the FUT sleeve's returns carry roll gaps? | never counted | accepted vs expected rolls; P&L on missed-roll days | **D-FUT-ROLL** |
| Exits, stops, vol gates, CPCV on crypto rules | WS16-4/5, VOLTF-9..23, H-STOP1, GATEAUD | none at this data | DUP |
| Breadth and coin selection | TRENDX-1..4 (B-ALL 0.26 vs 0.65; selection loses) | whether trendiness is a coin trait at all | **TRT-VR-COIN** (trait) |
| Is per-market trend P&L a trait? | not tested | decade-to-decade persistence across 46 markets | **TRT-V11-MKT** (+ later read) |
| Is the trend premium decaying? | TRENDSR-2c inconclusive; LLM-contaminated literature | rolling Sharpe of official vs grid median | arm of D-V11-PARAM |
| Capacity at server scale | SCALE (crypto: 94-96 % of Sharpe at USD 1M per trade) | FUT sleeve vs ADV | **D-V11-CAP** |

**Why the hindsight questions are D-checks.**
- The clean holdout is 2026-07-01 .. 12-22: 125 trading days.
- The Sharpe difference between two V11 configurations correlated at 0.9 has an SE of about sqrt(2 x 0.1 / 0.5) = 0.63 per half-year. No later read below several years can test a 0.1-0.2 haircut.
- V1CH and V11U recorded their percentiles as descriptive D-ids for the same reason. This round does the same for parameters, and feeds the result into the arithmetic the desk already uses (V11U's odds code).

**The other cells, and where this round sits in them:**

| cell (META / META3) | rate | what this round adds | ids |
|---|---|---|---|
| replication of a strict survivor | 0.20 cap; 1 / 1 in META3, 6 of 7 REPL / REPL-2 rows | the TradFi panel and Deribit as universes no survivor has seen | REP-TAILX-TF, REP-VOV-TF, REP-SWEEP-TF, REP-FCAP-DBT, REP-FREAD-DBT, REP-SIGBIAS-FUT |
| persistent per-asset trait | 0.15 cap; 15.6 % (S_all) | TradFi open jump; crypto weekend ratio and trendiness; per-market trend P&L; pair half-life | TRT-TFGAP, TRT-WKND-COIN, TRT-VR-COIN, TRT-V11-MKT, TRT-FUTRV-HL |
| vol forecast beats a baseline (own history) | 0.10 / 0.20; 23 % (META "beats baseline") | a range input on futures, at an HO with power | OSA-FUTVOL-RANGE |
| relative value | 15.0 % (META), E10 LOW-YIELD | economically linked futures ratios not yet tested | OSA-FUTRV-AR, MON-FUTRV |
| desk audit | 0.30 cap | the v4 24h relative band (post hoc, so 0.03) | AUD-XSV4-REL24-L |

## 5. Screening results

- **D (13 raw ideas).** Section 7.
- **VAR (10):**
  - V11 official vs walk-forward re-selected configuration (D-V11-PARAM);
  - V11 official vs the neighbourhood's equal-weight ensemble (D-V11-PARAM);
  - V11 rolling 3-year Sharpe and decay slope (D-V11-PARAM);
  - the effective N for the DSR from hierarchical clustering of configuration returns (D-V11-PARAM);
  - spec A walk-forward re-selection in the stored grid (D-SPECA-PCTL);
  - session-aware sigma and the 4h unit for TradFi tails (REP-TAILX-TF);
  - TradFi sweep share by session and its own-history forecast (REP-SWEEP-TF);
  - spread model families: TAR, Kalman hedge ratio, MS-AR, PCA residual (OSA-FUTRV-AR);
  - Parkinson / Rogers-Satchell estimators (OSA-FUTVOL-RANGE);
  - the daily VR(5) and the lake 1h weekend subset (TRT-VR-COIN, TRT-WKND-COIN).
- **DUP (15):**
  1. V11 per asset class (TRENDX-7-*).
  2. V11 per decade and lookbacks x0.5 / x1.5 (TRENDSR-2a/2c).
  3. Spec A exit variants (WS16-4).
  4. Spec A stop variants and the stop-cap drift (WS16-5, H-STOP1, GATEAUD).
  5. CPCV, PBO and walk-forward re-selection on the crypto rule grid (VOLTF-17/18/23, WS16-11).
  6. Coin breadth and walk-forward coin selection (TRENDX-3/4).
  7. Trend convexity (H-TR-13, H-PAPERX-4).
  8. COT positioning: levels, changes, extremes, hedgers, heterogeneity, books, cross-positioning RV, PCA (COTX-1..9, COTRISK).
  9. Brent-WTI futures spread (PAIRS-5, SG-3/4, SPRFX).
  10. Long-history daily cash spreads (SPREADS3 H-SP3-2).
  11. IX and low-vol on point-in-time perps (XSPIT's controls).
  12. TAILX / FCAP / FREAD / FIX-5 on Binance (REPL, REPL-2b).
  13. The ETH option maker saving (H-OPTW1-7's E7 cells).
  14. Round numbers and prior-day levels (H-GEO10-17).
  15. TradFi session sigma, reopen hour and the cash-hour variance trait (SESSIG, TRT-TFSESS).
- **LOW (7):**
  1. CORR-1's HAR on cross-market futures correlation (no consumer since CORR-6 failed).
  2. Per-market roll-yield sign persistence (mechanical).
  3. Rough-vol roughness as a trait.
  4. Per-coin funding-volatility trait.
  5. BTC-ETH implied-vol spread reversion (no decision once options are closed).
  6. Per-coin trend-trade skew.
  7. MFE give-back of the signal-flat exit (WS16-4 settles the decision).
- **EXH (7):**
  1. DVOL or SVI inputs to vol or tail forecasts (incremental, 0.02).
  2. COT crowding as a vol or trend-break input (COTRISK; incremental).
  3. Macro PCA (FRED, NFCI, VIX) for crypto or futures vol (XMACRO).
  4. Option monetisation, including convex trend with options (E3; H-OPTX-4/5).
  5. Vol-gated trend and vol-forecast sizing of V11 (VOLTF, VOLMON: risk uses 0 / 21).
  6. Trendiness or the weekend ratio as weekly cross-sectional return predictors (crypto XS, 0.02).
  7. OI-confirmed or order-flow-HMM gates on trend (trend overlays / gates; incremental).
- **POW (5):**
  1. V11 on 2001-2004 (27 markets, about 4 years after warm-up).
  2. Spec A on Binance BTC 2017-2020 (one coin).
  3. H-RV4 on TradFi perp vs Yahoo 1m underlying (5 sessions).
  4. Spec A on Bybit TradFi perps April-November (8 months).
  5. Per-market daily 4-sigma tail rates on futures in HO (about one breach per market).
- **DATA (4):** an earnings-jump trait on TradFi (needs a calendar); same-delivery futures spreads (contract-level data); pre-2000 futures for an out-of-sample trend replication; a Yahoo 1m recorder for TradFi underlyings (section 9).
- **CLOSED (3):**
  1. H-FIX-5 on Deribit: Deribit perp funding is continuous and has no interval switches (venue rule).
  2. PRIOR_NET_R 0.10 vs realised spec A mean R: published (WS16-4 / 13: about 0.31-0.37 IS on 1,806-2,039 trades, about 0.10 HO on 121-131; PKTAUD).
  3. Whether the 0.60 crypto cap binds only when another cluster is quiet: BOOK_V1 section 2 already documents that it binds on 65 % of days.
- **CUT (2):** section 10.

## 6. Full specifications, top 20 (ranked by EIV)

| rank | id | programme | kind | prior | V | F | L | EIV | judged power |
|---|---|---|---|---|---|---|---|---|---|
| 1 | REP-SWEEP-TF | TFTRAIT | replication | 0.200 | 1.5 | 0.9 | 1 | 0.290 | 0.60 |
| 2 | REP-VOV-TF | TFTRAIT | replication | 0.200 | 1.5 | 0.85 | 1 | 0.275 | 0.70 |
| 3 | REP-TAILX-TF | TFTRAIT | replication | 0.200 | 1.5 | 0.8 | 1 | 0.260 | 0.45 |
| 4 | TRT-V11-MKT | TRENDHS | per-asset trait | 0.117 | 2 | 0.9 | 1.5 | 0.240 | 0.15 |
| 5 | TRT-WKND-COIN | CRYTRAIT | per-asset trait | 0.150 | 1.5 | 0.85 | 1 | 0.211 | 0.60 |
| 6 | TRT-TFGAP | TFTRAIT | per-asset trait | 0.150 | 1.5 | 0.8 | 1 | 0.200 | 0.70 |
| 7 | TRT-VR-COIN | CRYTRAIT | per-asset trait | 0.100 | 2 | 0.85 | 1.5 | 0.200 | 0.60 |
| 8 | REP-FREAD-DBT | DBTFUND | replication | 0.200 | 1 | 0.85 | 1 | 0.190 | 0.40 |
| 9 | OSA-FUTRV-AR | FUTPANEL | own structural vs alternative | 0.100 | 2 | 0.8 | 1.5 | 0.190 | 0.30 |
| 10 | TRT-FUTRV-HL | FUTPANEL | per-asset trait | 0.133 | 1.5 | 0.8 | 1 | 0.180 | 0.40 |
| 11 | REP-FCAP-DBT | DBTFUND | replication | 0.183 | 1 | 0.85 | 1 | 0.176 | 0.45 |
| 12 | REP-SIGBIAS-FUT | FUTPANEL | replication | 0.183 | 1 | 0.85 | 1 | 0.176 | 0.35 |
| 13 | REP-TAILX-TF-L | TFTRAIT | replication (later read) | 0.200 | 1.5 | 0.5 | 1 | 0.170 | 0.35 |
| 14 | REP-FREAD-DBT-L | DBTFUND | replication (later read) | 0.200 | 1 | 0.7 | 1 | 0.160 | 0.40 |
| 15 | TRT-V11-MKT-L | TRENDHS | per-asset trait (later read) | 0.117 | 2 | 0.6 | 1 | 0.160 | 0.30 |
| 16 | OSA-FUTVOL-RANGE | FUTPANEL | own structural vs alternative | 0.167 | 1 | 0.8 | 1 | 0.153 | 0.70 |
| 17 | REP-FCAP-DBT-L | DBTFUND | replication (later read) | 0.183 | 1 | 0.7 | 1 | 0.148 | 0.40 |
| 18 | OSA-FUTRV-AR-L | FUTPANEL | own structural (later read) | 0.100 | 2 | 0.6 | 1 | 0.140 | 0.35 |
| 19 | MON-FUTRV | FUTPANEL | monetisation | 0.030 | 3 | 0.75 | 1.5 | 0.098 | 0.30 |
| 20 | AUD-XSV4-REL24-L | LATEREAD3 | post hoc re-test (later read) | 0.030 | 1.5 | 0.7 | 1 | 0.052 | 0.50 |

Families are registry `family` labels mapped to research/ledger/trials.yaml by its regexes:
- TRAIT, TAILX, FCAP, DESKAUD and vol_model map to FORECAST;
- TRENDSR-T and the TRENDHS D-ids map to TREND;
- relative_value maps to RV.

The programme primary of TFTRAIT is REP-TAILX-TF, not the higher-EIV REP-SWEEP-TF. TAILX is the META3 survivor the brief names, and REP-SWEEP-TF reads a different data source (peg tables) from the 1h risk traits.

---

### 1. REP-SWEEP-TF (TFTRAIT): is getting swept a property of the TradFi symbol too?

- **Claim.** On COSTAUD's TradFi touch-peg rows, a symbol's share of fills made by the sweeping candle in Part A predicts its Part B share, beyond its Part A mean peg cost and its share of fills in US cash hours. The sweeping candle is a fill candle f that is itself an H-AS1 event against the side.
- **H0 / H1.** TRT-SWEEP-SHARE's rule unchanged. Supports iff Spearman rho >= 0.5 and the partial Spearman >= 0.3, with both Holm-adjusted decisive p < 0.10 (the decisive p is the larger of the symbol-unit and day bootstraps; bars 0.3 and 0). Contradicts iff both bootstraps' 95th percentile of rho, or of the partial, is below 0.3.
- **Comparator.** TRT-SWEEP-SHARE on 62 crypto symbols (rho 0.875, partial 0.806); SWEEP's TradFi session shares (8.1-12.8 % of fills swept in cash hours, 17.7-20.4 % otherwise); the TradFi sweep penalty (-1.29 / -1.65 bp, descriptive).
- **Data.** EXECCOST peg_flags / pegx (TradFi 242,112 decision-sides), events_peg_symbols, SWEEP's frame. Stored tables only. SWEEP's Part A take rule listed 31 TradFi symbols; the premise counts those with >= 30 fills per part.
- **Statistic.** Spearman and partial Spearman.
  - Arms: per session (cash / off-hours shares); OSA-SWEEP-OWN's own-history forecast on TradFi (trailing 3-day own share vs the Part A class share); stock vs ETF vs commodity / FX perps; the per-symbol penalty persistence (expected null, as crypto's 0.13).
- **Test.** Symbol-unit and day bootstraps (2,000); Fisher companion.
- **Segments.** Clean only. Part A < 2026-12-03 / Part B. If fewer than 20 TradFi symbols reach 30 Part A fills, the premise moves the split to the day that halves TradFi fills, declared before registration.
- **Family.** TRAIT -> FORECAST.
- **Prior.** Analyst 0.70 (a near-mechanical trait that held at 0.875 on crypto; TradFi is session-dominated) -> 0.233, capped **0.20**.
- **MDE.** n about 31: SE(rho) about 0.17. Power about 0.6 at a true rho of 0.8.
- **Cost break-even.** A per-symbol term matters if the share gap between the top and bottom terciles, times the TradFi sweep penalty, times 0.656 (D-SWEEP-RULE's touch scale), exceeds 0.3 bp per average fill.
- **Decision changed.** A per-symbol, session-aware TradFi term in the peg-slip budget (user), of the same form as the pending crypto term.
- **Null teaches.** TradFi sweeps follow the session, not the symbol: a session term alone.

### 2. REP-VOV-TF (TFTRAIT): does the house sigma miss each TradFi symbol in its own persistent way?

- **Claim.** On 317 TradFi perps at 1h, SIGAUD's frozen per-symbol bias statistic (sigaud.stats, with the house sigma from tfrisk.dchecks.house_sigma_series) persists from the first to the second half of each segment. It persists beyond turnover, the sigma level and the symbol's cash-hour variance ratio (TRT-TFSESS's quantity).
- **H0 / H1.** Partial Spearman <= 0 / partial Spearman >= 0.3 under SIGAUD's bootstrap rule in both segments. Contradicts iff ub95 < 0.1 in a segment.
- **Comparator.** TRT-SIGBIAS (partial 0.34 / 0.51; strict, 12-29; the level arm does not persist, vol-of-vol does); TRT-TFSESS (HO inconclusive); AUD-SIG-TFSESS (cash-hour variance 2.50x / 2.05x).
- **Data.** eq/klines/1h after D-TF-1H-QA (filler bars and dead symbols removed first).
- **Statistic.** Partial Spearman.
  - Arms: SESSIG's session-aware sigma as the house forecast; stocks vs ETFs; the level arm (expected null).
- **Test.** Symbol bootstrap (2,000); Fisher companion.
- **Segments.** IS: April-June, after the house sigma's burn-in, split at the midpoint. HO: 2026-07-01 .. 09-15 / 09-16 .. 12-01.
- **Family.** TRAIT -> FORECAST.
- **Prior.** Analyst 0.60 -> **0.200** (replication).
- **MDE.** n about 250-300: SE about 0.06, MDE about 0.15. Judged power 0.7 (the IS halves are short).
- **Cost break-even.** An allowance matters if it moves the top quintile's stop by at least 0.25 sigma, about 6 % of a 4-sigma stop.
- **Decision changed.** A per-symbol vol-of-vol allowance in the TradFi stop sigma, or confirmation that the pooled TradFi sigma is enough (user).
- **Null teaches.** TradFi vol-of-vol is the session ratio: no per-symbol allowance beyond TRT-TFSESS.

### 3. REP-TAILX-TF (TFTRAIT primary): do TradFi perps breach 4 sigma at persistently different rates?

- **Claim.** A TradFi perp's own trailing 60-day count of 1h bars with |log r| > 4 house sigmas forecasts its next-week count better than the pooled rate, by TAILX's shrunk-own vs pooled log score.
- **H0 / H1.** Mean log-score gain per symbol-origin <= 0 / > 0 with a symbol-clustered one-sided p < 0.05 in both segments (TAILX's rule). Contradicts iff ub95 < 0 in a segment.
- **Comparator.** H-TAILX-1 on crypto 1h (+0.057 / t 3.82 IS, +0.077 / t 4.51 HO; vanishes at 4h and daily, so the pooled 4-sigma prior stays for 4h crypto stops). H-REP-TAILX-BN did not replicate as registered because two Binance files carried flat filler bars; D-TF-1H-QA screens them first.
- **Data.** eq/klines/1h, 317 perps, 2026-04-01 .. 12-01 (884,706 bars); house sigma from tfrisk.dchecks.
- **Window.** TAILX used 180 days; the panel starts on 04-01, so the window is 60 days. D-TAILX-W60 rebuilds H-TAILX-1 exactly on P1 and reports the 60-day window's gain on P1 before registration. If that gain is under half the 180-day gain, the power statement is revised before registration (disclosed as seen).
- **Statistic.** TAILX's model, unchanged except the window.
  - Arms: SESSIG's session-aware sigma (so that cash-hour breaches are not mechanical for every symbol); the 4h unit; stocks / ETFs / commodity-FX perps; the up vs down share (expected null, as H-TAILX-4).
- **Test.** Symbol-clustered t; bootstrap companion.
- **Segments.** IS: weekly origins 2026-05-31 .. 06-28 (5 origins, about 1,250 symbol-origins). HO: 2026-07-05 .. 11-29 (22 origins, about 6,900).
- **IP-1.** Joint power about 0.45 (the IS is binding), so the later read REP-TAILX-TF-L is registered with the block.
- **Family.** TAILX -> FORECAST.
- **Prior.** Analyst 0.65 (earnings and single-name jumps make persistent differences likely; the session effect could swamp them) -> 0.217, capped **0.20**.
- **Cost break-even.** A per-symbol stop allowance becomes a rule only if the top-quintile breach rate is at least 1.5x the pooled rate. Otherwise the pooled 4-sigma prior (H-STOP1) stays for TradFi.
- **Decision changed.** Per-symbol TradFi stop allowance vs the pooled prior (user).
- **Null teaches.** TradFi 4-sigma tails are pooled: sessions, not symbols.

### 4. TRT-V11-MKT (TRENDHS primary): is per-market trend profitability a trait?

- **Claim.** The official V11 rule's per-market net Sharpe in 2005-2015 ranks the markets' 2016-2026H1 Sharpe: Spearman >= 0.3 and partial >= 0.2. The partial controls for class dummies, the market's vol-of-vol and its mean |forecast|.
- **H0 / H1.** rho <= 0 / rho >= 0.3 with lb90 > 0 and partial >= 0.2 with lb90 > 0 in IS. HO: 2026-07 .. 12 per-market Sharpe positively ranked with the IS full-period ranks (one-sided p < 0.05). Contradicts iff IS ub95 < 0.1.
- **Comparator.** TRENDX-7 (per class); TRENDX-4 (walk-forward coin selection lost on crypto); V11U (market-list hindsight small).
- **Data.** fastv11 with keep_inst on the official panel. About 42 markets have at least two years in each half.
- **Statistic.** Spearman and partial Spearman of per-market Sharpe.
  - Arms: per class (6 classes, descriptive); V0 (the authors' full book); weekly vs daily P&L.
- **Test.** Market bootstrap and class-block bootstrap; Fisher companion.
- **Segments.** IS halves 2005-2015 / 2016-2026H1. The HO (125 days) has power of about 0.15 at any plausible effect, so **IP-1: TRT-V11-MKT-L** reads the per-market Sharpe on 2026-07 .. 2027-12 forward marks.
- **Family.** TREND (label TRENDSR-T).
- **Prior.** Analyst 0.35 (market-level trend P&L differences are partly structural, e.g. rates and FX vs softs, but noisy at decade scale) -> **0.117** (trait).
- **MDE.** n about 42: SE 0.155, MDE 0.39. IS power about 0.45 at rho 0.4.
- **Cost break-even.** A per-market tilt is an overlay (0.03); this trait only licenses testing one (CUT, section 10).
- **Decision changed.** Whether per-market or per-class risk weights in the FUT sleeve may lean on history, or stay equal per instrument.
- **Null teaches.** Trend P&L per market is not a trait. The FUT sleeve's value is breadth, and market selection by past trend P&L is closed for futures, as TRENDX-4 closed it for coins.

### 5. TRT-WKND-COIN (CRYTRAIT primary): is a coin's weekend vol its own?

- **Claim.** A coin's ratio of mean squared daily log returns on UTC Saturday-Sunday to Monday-Friday persists from the first to the second half of each segment, beyond its vol level, turnover and listing age. Measured on the survivorship-free allperp panel, closed perps included.
- **H0 / H1.** Partial Spearman <= 0 / >= 0.2 with lb90 > 0.1 in both segments. Contradicts iff ub95 < 0.1 in a segment.
- **Comparator.** SIGREP: the pooled weekend multiplier is roughly calibrated (R-VOL-1); the memory rule that weekend calls depend on vol (MM when calm, directional when the week's vol carries over).
- **Data.** allperp kline_1d (1,124 perps, 2024-12-01 .. 2026-12-28); coins with at least 30 weekend days per half (D-ALLPERP-PIT counts them). Arm: Saturday-Sunday hours on the 25 long-history lake 1h coins (the proxy check in section 1).
- **Statistic.** Partial Spearman.
  - Arms: the 1h arm; listing age under 180 days; closed vs surviving perps.
- **Test.** Coin bootstrap; Fisher companion.
- **Segments.** IS 2024-12 .. 2025-09 / 2025-09 .. 2026-06; HO 2026-07 .. 09 / 10 .. 12.
- **Family.** TRAIT -> FORECAST.
- **Prior.** Analyst 0.45 (small coins' weekend liquidity differs by venue mix and holder base; but about 40 weekend days per half make each ratio noisy) -> **0.150**.
- **MDE.** n about 600: SE 0.04; per-coin reliability about 0.4, so a true persistence of 0.5 shows as about 0.2. Judged power 0.6.
- **Cost break-even.** A per-coin multiplier matters if the top quintile's ratio differs from the pooled one by at least 0.2, about 10 % of weekend sigma.
- **Decision changed.** A per-coin weekend multiplier in the desk sigma, or keeping the pooled R-VOL-1 (desk / user).
- **Null teaches.** Weekend vol is a market state, not a coin trait.

### 6. TRT-TFGAP (TFTRAIT): is the US-open jump a property of the symbol?

- **Claim.** A TradFi perp's mean |log r| in the first US cash hour, in house-sigma units and DST-aware, persists from the first to the second half of each segment. It persists beyond the symbol's cash-hour variance ratio and sigma level.
- **H0 / H1.** Partial Spearman <= 0 / >= 0.3 with lb90 > 0.1 in both segments. Contradicts iff ub95 < 0.1 in a segment.
- **Comparator.** TRT-TFSESS (cash-hour variance ratio; HO inconclusive); SESSIG's pooled reopen hour; MEC-TFOPEN-SLIP (US-open stop slip, inconclusive; later read 03-02).
- **Data.** eq/klines/1h; NYSE sessions from costaud.premise.session_of.
- **Statistic.** Partial Spearman.
  - Arms: Monday opens (after the weekend) vs other opens; commodity / FX perps (no single-name open).
- **Test.** Symbol bootstrap; Fisher companion.
- **Segments.** IS April-June halves; HO Jul-Sep / Sep-Nov.
- **Family.** TRAIT -> FORECAST.
- **Prior.** Analyst 0.45 -> **0.150**.
- **MDE.** n about 250: SE 0.06. Judged power 0.7.
- **Cost break-even.** An open-hour allowance matters if the top quintile's open jump exceeds its cash-hour average by at least 1 sigma.
- **Decision changed.** A per-symbol open-hour allowance for TradFi stops held into the US open, and entry timing around the open (user / desk).
- **Null teaches.** The open jump is the cash-hour ratio: no separate term.

### 7. TRT-VR-COIN (CRYTRAIT): is trendiness a coin trait?

- **Claim.** A coin's variance ratio VR(6) of 4h log returns (daily horizon) persists from the first to the second half of each segment, beyond vol, turnover and listing age.
- **H0 / H1.** Partial Spearman <= 0 / >= 0.2 with lb90 > 0.05 in both segments. Contradicts iff ub95 < 0.05.
- **Comparator.** TRENDX-3 / 4 (5 of 69 coins pass; walk-forward selection loses); H-RG1 (VR as a regime detector, contradicted); TSX2-4 (VR on one spread).
- **Data.** trx/bars/C_4h for TRX C point-in-time members (191 perps, 2020-03 .. 2026-12; membership as of each half's start). Daily arm: allperp kline_1d (VR(5)).
- **Statistic.** Lo-MacKinlay heteroskedasticity-robust VR per coin-half, with at least 120 returns per half; partial Spearman.
  - Arms: daily VR(5) on allperp; VR(2) at 4h; coins with an active spec A position share above the median.
- **Test.** Coin bootstrap; Fisher companion.
- **Segments.** IS halves to 2026-06; HO Jul-Sep / Oct-Dec.
- **Family.** TRAIT -> FORECAST.
- **Prior.** Analyst 0.30 (autocorrelation is weak and VR estimates are noisy) -> **0.100**.
- **MDE.** n about 150 (4h) to 600 (daily): SE 0.04-0.08; VR reliability about 0.5. Judged power 0.6.
- **Cost break-even.** A trendiness filter for the trend candidate list is an overlay (0.03); this trait only licenses testing one.
- **Decision changed.** Whether a point-in-time trendiness filter is worth testing as an honest replacement for the hindsight six coins (CUT unless supported).
- **Null teaches.** Trendiness is not a coin trait. Coin choice for trend stays liquidity-first (TRENDX).

### 8. REP-FREAD-DBT (DBTFUND): does the run-rate overstate funding on Deribit too?

- **Claim.** On Deribit BTC and ETH perps, at trailing-90-day decile extremes of the 8h funding rate, the payer's realised next-7-day funding is at most 0.8x the last-print run-rate (last 8h rate x 21).
- **H0 / H1.** Median realised / run-rate >= 0.8 / <= 0.8 with an episode-clustered bootstrap p < 0.05 in both segments (repl2b.freadbn's rule). Contradicts iff lb95 > 0.8 in a segment.
- **Comparator.** H-AUD-FREAD; H-REP-FREAD-BN (supports both segments); RISKTRT (realised 0.27-0.31 of the run-rate over 7 days on Binance).
- **Data.** lake alt_series source=deribit perp_funding_8h and _1h (2019-06-01 .. 2026-12-30, 66,814 rows each).
- **Statistic.** freadbn's statistic. Arms: the 24 h horizon; BTC vs ETH; top vs bottom decile.
- **Test.** Episode-clustered bootstrap.
- **Segments.** IS 2019-06 .. 2026-06 (about 60 episodes per coin); HO 2026-07 .. 12 (about 5). IP-1: REP-FREAD-DBT-L.
- **Family.** DESKAUD -> FORECAST.
- **Prior.** Analyst 0.60 -> **0.200**.
- **Cost break-even.** The desk label matters if the run-rate overstates by at least 20 %.
- **Decision changed.** Label the funding run-rate as a run-rate on every venue the desk prints (desk; venue-general evidence for the pending label).
- **Null teaches.** The overstatement is a property of small Bybit / Binance alts, not of funding mechanics.

### 9. OSA-FUTRV-AR (FUTPANEL primary): do economically linked futures ratios mean-revert at 20 days?

- **Claim.** On a declared list of about 20 log ratios, an expanding-window AR(1) forecast of the 20-day change beats a random walk (Clark-West, pooled across spreads). The list (fixed in D-FUTRV-LIST before registration):
  - gasoline and heating-oil cracks (RB x 42 / CL, HO x 42 / CL);
  - the soybean board crush ((ZM x 0.022 + ZL x 0.11) / ZS);
  - metal ratios: GC / SI, GC / PL, PL / PA, HG / GC;
  - ZC / ZW, GF / LE;
  - curve: ZT / ZN, ZN / ZB (trailing-beta weighted);
  - equity size: ES / NQ, ES / RTY, ES / YM;
  - FX crosses: 6E / 6S, 6A / 6N, 6E / 6B, 6A / 6C;
  - NG / CL.

  Brent-WTI is excluded (settled by SPRFX, SPRGB, PAIRS).
- **H0 / H1.** Pooled Clark-West t <= 0 / t > 1.645 with spread-cluster HAC in both segments. Contradicts iff the pooled MSPE ratio's lb95 > 1 in IS.
- **Comparator.** SPREADS3's 30 long-history cash spreads (mean Sharpe -0.02, H-SP3-2 contradicts); the Brent-WTI rows; H-COTX-7 (cross-positioning RV).
- **Data.** cotx/raw and trendsr/raw yfinance front months (2000-2026). Roll days of either leg come from trendsr.data's detector and are excluded from origins; a 20-day window crossing a roll is adjusted by the leg's detected gap (D-FUTRV-LIST counts these).
- **Statistic.** Clark-West MSPE-adjusted, pooled.
  - Methodology arms (the user's): threshold AR (band of inaction); Kalman time-varying hedge ratio; Markov-switching AR (Hamilton); PCA residuals within the clusters from hierarchical clustering (Ward, correlation distance) of the 46 markets, with VIF and condition numbers before and after.
  - An assumption table per spread (ADF + KPSS, Ljung-Box, ARCH-LM, Bai-Perron) is reported and never used to select spreads.
- **Test.** Pooled Clark-West with spread-cluster HAC; Holm across the arms.
- **Segments.** IS 2005 .. 2026-06 (about 265 non-overlapping origins per spread); HO 2026-07 .. 12 (about 6 per spread). HO power about 0.3, so **IP-1: OSA-FUTRV-AR-L**.
- **Family.** relative_value -> RV.
- **Prior.** Analyst 0.35 (processing margins and metal ratios have known slow reversion; 20 days may be too short) -> 0.117, capped **0.10** (own structural).
- **Cost break-even.** Useful only if the expected 20-day reversion is at least 0.15 sigma of the spread, enough to clear 1 tick + USD 2.50 per side on both legs (V11's cost model).
- **Decision changed.** Whether a futures RV sleeve, in an asset class uncorrelated with crypto, earns a 3a book-candidate test (MON-FUTRV).
- **Null teaches.** At 20 days these ratios are random walks at our cost resolution. RV stays closed (E10).

### 10. TRT-FUTRV-HL (FUTPANEL): is a pair's reversion speed its own?

- **Claim.** The AR(1) half-life of the log ratio of each within-class pair of the 46 V11 markets (about 180 pairs) in 2005-2015 ranks the 2016-2026H1 half-lives, beyond the pair's correlation and vol.
- **H0 / H1.** Partial Spearman <= 0 / >= 0.3 with lb90 > 0.1 in IS; HO (3-month halves) positive with p < 0.05. Contradicts iff IS ub95 < 0.1.
- **Comparator.** TRT-RV4HL (crypto 60-minute closure trait); H-SP3-1 (mechanism strength predicts stationarity).
- **Data.** Futures panel daily.
- **Test.** Pair bootstrap with market blocks (pairs share legs).
- **Family.** TRAIT -> FORECAST.
- **Prior.** Analyst 0.40 -> **0.133**.
- **MDE.** n about 180 with shared legs: SE about 0.1. IS power 0.9; HO 0.3; joint about 0.4.
- **Decision changed.** Pair selection for MON-FUTRV by past half-life, or by economics only.
- **Null teaches.** Reversion speed is not a pair trait: select by economics only.

### 11. REP-FCAP-DBT (DBTFUND primary): is FUNDR's regime forecast venue-general?

- **Claim.** FUNDR's F1-lite logistic forecast of the 72 h pin-aware own-decile funding regime (bottom and top) beats Markov persistence on the Brier score, on Deribit BTC and ETH perps at 8h origins.
- **H0 / H1.** Brier(F1-lite) >= Brier(Markov) / paired gain > 0 with a weekly-block bootstrap p < 0.05 in both segments. Contradicts iff ub95 < 0.
- **Comparator.** H-FCAP-2 (about 1 % Brier skill on 655 small perps); H-REP-FCAP-BN (2.6 % IS / 1.05 % HO on 153 Binance perps).
- **Data.** lake alt_series deribit perp funding. Deribit 1h price bars in the lake stop on 2026-10-10. Features unavailable on Deribit (OI; bars after 10-10) are dropped, and the HO uses the funding-only F1-lite, declared in D-DBT-FUND-QA.
- **Test.** Paired Brier, weekly-block bootstrap.
- **Segments.** IS 2019-06 .. 2026-06; HO 2026-07 .. 12 (about 540 origins per coin). IP-1: REP-FCAP-DBT-L.
- **Family.** FCAP -> FORECAST.
- **Prior.** Analyst 0.55 (two large coins on a venue with continuous funding; the effect shrank on Binance) -> **0.183**.
- **Decision changed.** None live: the funding guard is unchanged (META3). It is evidence on whether FUNDR-F1 could feed any future non-Bybit funding card.
- **Null teaches.** The regime forecast is a property of alt-perp funding, not general.

### 12. REP-SIGBIAS-FUT (FUTPANEL): is vol-of-vol persistence crypto-specific?

- **Claim.** SIGAUD's bias statistic, computed with the V11 engine's instrument sigma (fastv11 Pre.sigma) as the house forecast of realised 20-day variance, persists from 2005-2015 to 2016-2026H1 across futures markets, beyond vol level and class.
- **H0 / H1.** Partial Spearman <= 0 / >= 0.3 with lb90 > 0.1 in both segments. Contradicts iff ub95 < 0.1.
- **Data.** Futures panel daily; n about 44.
- **Segments.** IS halves; HO 2026H2 halves (power about 0.25).
- **Family.** TRAIT -> FORECAST.
- **Prior.** Analyst 0.55 -> **0.183**.
- **MDE.** SE 0.15. Joint power about 0.35.
- **Decision changed.** None in V11, since risk uses are exhausted (VOLMON). It decides how the TAILX / SIGBIAS traits read across asset classes, which bears on the TradFi allowances.
- **Null teaches.** Vol-of-vol persistence is a crypto property (listing age, thin books).

### 13. REP-TAILX-TF-L (TFTRAIT, IP-1 later read)

- Frozen REP-TAILX-TF statistic and rule, one part.
- Weekly origins from the first Monday after registration to 2027-06-28, on the TradFi perps the lake carries at 1h (counted in D-TF-1H-QA), or on all 317 if the user approves the klines refresh (data gap 2).
- Read on or after 2027-07-05. Prior 0.200. Power 0.35 on the lake subset, about 0.8 with the refresh.

### 14. REP-FREAD-DBT-L (DBTFUND, IP-1 later read)

- Frozen REP-FREAD-DBT statistic on Deribit decile extremes from 2027-01-04 to 06-30, read on or after 2027-07-08. Prior 0.200.

### 15. TRT-V11-MKT-L (TRENDHS, IP-1 later read)

- Per-market V11 Sharpe on the forward producer's marks, 2026-07-01 .. 2027-12-31 (trendsr/forward, refreshed daily), against the IS per-market Sharpe ranks.
- Spearman > 0 with a one-sided p < 0.05. Read on or after 2028-01-07. Prior 0.117.

### 16. OSA-FUTVOL-RANGE (FUTPANEL): does the daily range forecast futures variance better?

- **Claim.** A log-HAR on Garman-Klass daily variance forecasts next-5-day close-to-close variance (QLIKE) better than a close-to-close log-HAR and the V11 engine's vol estimate, pooled over the 46 markets.
- **H0 / H1.** QLIKE gain <= 0 / pooled gain >= 2 % with market-cluster DM p < 0.05 in both segments. Contradicts iff IS ub95 < 0.
- **Comparator.** VOLMON (futures HAR beats EWMA, DM t 2.5, with no sizing gain); H-VOLTF-4 (GK on crypto: IS inconclusive, two HO passes).
- **Data.** yfinance daily OHLC; markets failing D-FUT-OHLC (stale highs and lows, H < max(O, C)) are dropped before registration.
- **Arms.** Parkinson, Rogers-Satchell; 1- and 20-day horizons; per class.
- **Segments.** IS 2005 .. 2026-06; HO 2026-07 .. 12 (125 days x 46: MDE about 1.5 % QLIKE; judged power 0.7).
- **Family.** vol_model -> FORECAST.
- **Prior.** Analyst 0.50 -> 0.167. The 0.20 cap applies only if the premise states HO power >= 0.5; otherwise the prior is 0.10.
- **Decision changed.** Weak. V11 sizing is unchanged (VOLMON). A range input could enter the futures density used for FUT-TAIL monitoring and the TradFi daily sigma.
- **Null teaches.** On yfinance futures the range adds nothing beyond close-to-close history.

### 17. REP-FCAP-DBT-L (DBTFUND, IP-1 later read)

- Frozen REP-FCAP-DBT statistic on 2027-01-04 .. 06-30 origins, read on or after 2027-07-08. Prior 0.183.

### 18. OSA-FUTRV-AR-L (FUTPANEL, IP-1 later read)

- Frozen AR forecasts on 2027 20-day origins from trendsr/forward raw, read on or after 2028-01-10. Prior 0.100.

### 19. MON-FUTRV (FUTPANEL): would a spread book earn its place in v1c?

- **Claim.** A z-band book on the declared spreads earns money net of V11 costs and raises v1c's walk-forward Sharpe.
  - Signal: z on the expanding AR residual; entry at |z| >= 2, exit at 0, stop at 4.
  - Sizing: equal risk per spread.
  - Costs: both legs at 1 tick + USD 2.50 per side, legs rolled.
- **H1 (3a tier).** One-sided NW p < 0.15 net IS, the same sign in HO, and a walk-forward v1c + FUTRV book (declared allocator: equal risk per cluster, as spec.compose) with Sharpe >= v1c's.
- **Family.** relative_value -> RV. `tier3a_eligible: true`.
- **Prior.** Analyst 0.15 -> 0.05, capped **0.03** (monetisation).
- **Decision changed.** A futures RV book candidate (user).

### 20. AUD-XSV4-REL24-L (LATEREAD3): does the v4 24h relative band under-cover on 2027 lines?

- **Claim.** On pinned first-logged xs.v4 lines issued at 00 UTC from 2027-01-04 to 03-31, the 24h relative q10-q90 band misses more than 25 % of next-24h relative returns (nominal 20 %).
- **H0 / H1.** Miss <= 0.25 / miss >= 0.25 with day-cluster lb95 > 0.20. Contradicts iff ub95 < 0.25.
- **Comparator.** AUDIT3's VAR arm (miss 0.297 [0.235, 0.355] on 18 origins in A; 0.240 in B), seen, so the claim is post hoc.
- **Family.** DESKAUD -> FORECAST.
- **Prior.** Analyst 0.40 -> 0.133, capped **0.03** (post hoc).
- **Registration.** Must be committed before 2027-01-04. Read on or after 2027-04-07.
- **Decision changed.** A desk label or refit of the v4 24h relative band (desk).

## 7. Exact checks (no prior; registered as descriptive D-ids)

| # | id | question | method | data | decides |
|---|---|---|---|---|---|
| 1 | **D-V11-PARAM** | How much of V11's in-sample Sharpe is parameter hindsight? | declared 96-configuration neighbourhood: lb_mult {0.5, 0.75, 1, 1.25, 1.5, 2} x use_gvol x use_gdd x use_buffer x exec_mode {open, close}; sleeves fixed to trend; fastv11 with one precompute per configuration. Reports the official's IS percentile (2005-2026H1), the grid median and the equal-weight ensemble Sharpe, CSCV PBO (S = 16), the DSR at ledger TREND N and at an effective N from hierarchical clustering (ONC) of configuration returns, yearly walk-forward re-selection (expanding, from 2010) out-of-sample Sharpe, and the rolling 3-year Sharpe of the official and the grid median (HAC slope) | futures panel, fastv11 | the FUT parameter haircut in D-V1C-DEBIAS3. Registered with TRENDHS; runs after registration |
| 2 | **D-SPECA-PCTL** | How much of spec A's in-sample R is parameter hindsight? | zoo_ew's rank among its 6 neighbours (theta, stop_k, bpd x 0.8 / 1.2) and among all 298 stored variants, on the six v1c coins and on the 23; yearly walk-forward re-selection out-of-sample mean R vs zoo_ew; implied haircut in mean R and Sharpe (WS16-11's PBO 0.42 disclosed) | ws16/trades (611,495 rows) | the crypto haircut in D-V1C-DEBIAS3 |
| 3 | **D-FUT-ROLL** | Do V11's returns carry roll gaps? | per market-year: accepted rolls (trendsr.data) vs the contract cycle's expected count; expected-roll windows with no accepted roll; their |overnight gap| / ex-ante sigma; V11 P&L on those days (sum and share of total) | futures panel, trendsr.data | whether a roll fix (new TRENDSR version) is needed (user); FUTPANEL's leg handling |
| 4 | **D-V1C-DEBIAS3** | What is the de-biased v1c / v1c' expectation once parameters are included? | V1CH coin correction + V11U list correction + the haircuts from D-V11-PARAM and D-SPECA-PCTL; updated Fc / FcP / Fb odds with V11U's odds code | V1CH, V11U outputs, the two D-ids above | the expectation the forward reads and the server package are judged against (desk / user) |
| 5 | **D-TF-1H-QA** | Is the TradFi 1h panel clean? | symbol-hours; missing hours by session; flat filler runs (O = H = L = C, v = 0, >= 3 bars); zero-turnover bars; duplicate timestamps; symbol_type; which TradFi perps the lake also carries at 1h | eq/klines/1h, lake bars | TFTRAIT premise (REPL's filler-bar lesson); the later read's universe |
| 6 | **D-TAILX-W60** | Does a 60-day window still carry the TAILX trait? | H-TAILX-1 on P1 rebuilt exactly (180-day window), then with a 60-day window (parent sample; disclosed as seen) | tailx tables, lake 1h | REP-TAILX-TF's window and power statement |
| 7 | **D-DBT-FUND-QA** | Are the Deribit funding series usable as REPL's inputs? | 8h = sum of the eight 1h prints; units and sign; gaps; the trailing-90-day decile pin rule; feature availability (Deribit 1h bars end 2026-10-10) | lake alt_series deribit | DBTFUND premise |
| 8 | **D-FUTRV-LIST** | Which spreads, with which legs and rolls? | the declared list with economic identities, unit conversions, contract cycles, overlap start, days with a one-leg roll (counts only; no stationarity statistic) | futures panel | FUTPANEL premise |
| 9 | **D-FUT-OHLC** | Is yfinance OHLC usable for range estimators? | per market: H < max(O, C), L > min(O, C), H = L, repeated highs / lows, roll-day bars; markets over a pre-set threshold are dropped | futures panel | OSA-FUTVOL-RANGE's universe |
| 10 | **D-OPT-HASH** | Can the irreplaceable option history be verified after an off-disk copy? | sha256 of every file in options/ (83), options_eth/ (26), deribit_ticks/ (1,536 day files + 2 manifests), tardis_deribit/ (81 + manifest), written to a manifest outside those folders; read-only | option history | data gap 6 (the HF archive the user chose); no research use |
| 11 | **D-V1C-LKCAL** | Do the cluster normalisers hit their target? | realised next-60-day vol of L_CRYPTO c_CRYPTO, L_FUT c_FUT and the book vs 10 %; share of days outside [0.7, 1.4]; IS / HO | bookv1 inputs (spec.compose), BOOKX streams | a note only unless grossly miscalibrated (risk uses are exhausted) |
| 12 | **D-ALLPERP-PIT** | Is allperp point in time and survivorship-free? | listing date vs first kline; closed perps' last kline vs delisting; gaps and filler bars; eligible coins per half for CRYTRAIT | allperp | CRYTRAIT premise |
| 13 | **D-V11-CAP** | How large can the FUT sleeve run? | V11 positions as a share of yfinance ADV per market at USD 100m and 1bn; share of market-days above 1 % of ADV | fastv11 positions, yfinance volume | the server package's FUT capacity note (user; edge-first: capacity as information, never a filter) |

## 8. Launch order and RAM (each programme under 1.5 GB, light slots, about 2-3 at a time)

**No job may run from 2026-12-30 20:30 UTC to 2027-01-01 02:00 UTC** (the BiG360 scanner window, queue 13). At 01:20 UTC two light slots were busy (IDEATION-13 and DESKFIX-9), with 3.3 GB of RAM free.

| order | item | when | slot / memory | notes |
|---|---|---|---|---|
| 1 | **Exact-check block, premise part** (D-FUT-ROLL, D-TF-1H-QA, D-TAILX-W60, D-DBT-FUND-QA, D-FUTRV-LIST, D-FUT-OHLC, D-ALLPERP-PIT, D-OPT-HASH, D-V1C-LKCAL, D-V11-CAP) | the next free slot | light, `--mb 800 --threads 1`; about 1-1.5 h | D-OPT-HASH reads about 0.7 GB (I/O, not RAM); its manifest goes outside the option folders |
| 2 | **TFTRAIT** (D-TFTRAIT-P, then REP-TAILX-TF, REP-VOV-TF, REP-SWEEP-TF, TRT-TFGAP; the later read REP-TAILX-TF-L registered with the block) | right after item 1's TradFi checks | light, `--mb 1000`; 2-3 h | 1h panel of 317 symbols (about 0.9 M rows) plus stored peg tables |
| 3 | **TRENDHS** (D-TRENDHS-P: fastv11 official = V11_trendonly, runtime of one configuration; register TRT-V11-MKT, TRT-V11-MKT-L, D-V11-PARAM, D-SPECA-PCTL, D-V1C-DEBIAS3; then the 96-configuration grid) | start by about 12:00 UTC to end before 20:30, otherwise from 2027-01-01 02:00 UTC | light, `--mb 1200 --threads 1`; 3-5 h (grid runtime set by the premise) | D-V1C-DEBIAS3 runs last |
| 4 | **LATEREAD3** registration (AUD-XSV4-REL24-L) | any free slot today; in any case before 2027-01-04 | light, `--mb 300`; minutes | registration and the ledger entry only |
| 5 | **DBTFUND** (D-DBTFUND-P, then REP-FCAP-DBT, REP-FREAD-DBT; both later reads with the block) | any free slot before the window, or after it | light, `--mb 600`; about 1 h | two series of 66,814 rows |
| 6 | **CRYTRAIT** (D-ALLPERP-PIT done in item 1; then TRT-WKND-COIN, TRT-VR-COIN) | after the window unless a third slot is free | light, `--mb 1000`; 1-2 h | allperp daily plus TRX C 4h (0.8 M rows) |
| 7 | **FUTPANEL** (D-FUTPANEL-P, then OSA-FUTRV-AR, TRT-FUTRV-HL, REP-SIGBIAS-FUT, OSA-FUTVOL-RANGE, MON-FUTRV; OSA-FUTRV-AR-L with the block) | from 2027-01-01 02:00 UTC | light, `--mb 1000`; 3-4 h | daily panel; MS-AR fits are the slowest arm |

Items 1-3 fit before the window if two slots free by about 08:00 UTC. If only one slot is free, run items 1, 2 and 4 today, and move TRENDHS to 2027-01-01 02:00 UTC. Item 0 of the queue (SPOTCOST, after the user confirms the spot fees) keeps its place after the window.

## 9. Data gaps (the user's decision; nothing was downloaded)

| # | item | size | unblocks | urgency |
|---|---|---|---|---|
| 1 | **Disk path** (PIPELINE 12g: the Hugging Face archive waits for HF_TOKEN; 24.7 GB of flowmaintain undo copies in data/lake_backup). Free today 29.5 GB; the 20 GB floor arrives about 2027-01-13 | frees 18-40 GB | every later read in this file and in LATEREAD2 | **high** |
| 2 | **Refresh the TradFi 1h klines** (eq/klines/1h stops at 2026-12-01), then collect continuously (Bybit public REST) | about 5-10 MB a month for 317 symbols | one more HO month for TFTRAIT; REP-TAILX-TF-L on all 317 symbols instead of the lake subset | medium |
| 3 | **A TradFi earnings calendar** (a free source) | KB-MB | an earnings arm for REP-TAILX-TF and TRT-TFGAP (scheduled vs unscheduled jumps); DATA idea R78 | low-medium |
| 4 | Keep the futures forward feed running (trendsr/forward/raw, refreshed 12-29 23:15) | MB | TRT-V11-MKT-L, OSA-FUTRV-AR-L | watch (no action unless it stops) |
| 5 | **Paid: contract-level futures history** (CSI, Norgate or Databento) | paid | roll truth for D-FUT-ROLL; same-delivery spreads (R79); pre-2000 history for an out-of-sample trend replication (R80) | low (the user's call) |
| 6 | **Off-disk backup of the irreplaceable option history** (already chosen: a private Hugging Face dataset, pending HF_TOKEN) | about 0.7 GB (options 250 MB, options_eth 46 MB, deribit_ticks 309 MB, tardis_deribit 78 MB) | protects data that cannot be re-downloaded; D-OPT-HASH verifies the copy | **high** (loss is unrecoverable) |
| 7 | A daily Yahoo 1m recorder for the 65 TradFi underlyings (Yahoo keeps about 30 days) | about 20 MB a month | H-RV4 on TradFi perp vs underlying (R81; POW today with 5 sessions) | low |

## 10. Below the cut (kept for later rounds)

- **A per-market (or per-class) trend-Sharpe tilt on V11, and a point-in-time trendiness filter for the crypto trend candidate list.** Both are overlays (0.03). Neither is worth registering unless TRT-V11-MKT or TRT-VR-COIN supports.
- **A per-symbol TradFi stop-allowance rule.** It needs REP-TAILX-TF or REP-VOV-TF to support first. It would also need the TradFi exit path fixed (rule_exit_intents hard-codes crypto, PIPELINE 12f).
- More IP-1 later reads, registered with their blocks if the premise's power is below 0.5: TRT-TFGAP-L, TRT-WKND-COIN-L, REP-SIGBIAS-FUT-L.
- A V11 parameter re-selection overlay. VOLTF-23 found that re-selection loses to the fixed grid on crypto; consider it only if D-V11-PARAM's walk-forward arm beats the official by a wide margin.

## 11. Caveats

- **The trend programme's main output is descriptive.** D-V11-PARAM and D-SPECA-PCTL measure hindsight exactly but cannot be confirmed out of sample. Their value is the corrected expectation, not a verdict. The one trend hypothesis kept (TRT-V11-MKT) has almost no HO power. Its later read resolves in 2028.
- **Short in-sample segments on the TradFi panel.** The panel starts on 2026-04-01, so each TradFi IS segment is 1-3 months after burn-in. Judged powers there are rough; each premise must replace them with a pilot SE of the same estimator over at least two windows (MICROREP's lesson).
- **yfinance futures are splices.** Every futures candidate inherits the roll detector. D-FUT-ROLL bounds the artefact with counts but cannot check against contract-level truth (data gap 5).
- **Three replications reuse survivors already replicated once** (FCAP and FREAD on Binance; the sweep trait inside crypto tiers). A third universe usually shows a smaller effect (META3: expect shrinkage). V is set at 1 for the Deribit pair.
- **Survivorship.** CRYTRAIT uses allperp, which includes closed perps, and TRX C's point-in-time membership. The TradFi panel is today's listed symbols (survivorship disclosed).
- **One post hoc candidate** (AUD-XSV4-REL24-L) is priced at 0.03 and disclosed.

## 12. Raw idea index (86)

| raw | idea | screen | where |
|---|---|---|---|
| R01 | TRT-SWEEP-SHARE on TradFi pegs | KEEP | REP-SWEEP-TF |
| R02 | TRT-SIGBIAS (vol-of-vol) on TradFi 1h | KEEP | REP-VOV-TF |
| R03 | H-TAILX-1 on TradFi 1h | KEEP | REP-TAILX-TF |
| R04 | per-market V11 trend Sharpe as a trait | KEEP | TRT-V11-MKT |
| R05 | per-coin weekend variance ratio | KEEP | TRT-WKND-COIN |
| R06 | per-symbol US-open jump on TradFi | KEEP | TRT-TFGAP |
| R07 | per-coin trendiness (variance ratio) | KEEP | TRT-VR-COIN |
| R08 | H-AUD-FREAD on Deribit funding | KEEP | REP-FREAD-DBT |
| R09 | AR forecasts of economically linked futures ratios | KEEP | OSA-FUTRV-AR |
| R10 | futures pair half-life as a trait | KEEP | TRT-FUTRV-HL |
| R11 | H-FCAP-2 on Deribit funding | KEEP | REP-FCAP-DBT |
| R12 | TRT-SIGBIAS on futures with the V11 sigma | KEEP | REP-SIGBIAS-FUT |
| R13 | TradFi tail trait on 2027 data | KEEP | REP-TAILX-TF-L |
| R14 | Deribit run-rate overstatement in 2027 | KEEP | REP-FREAD-DBT-L |
| R15 | per-market trend trait on forward marks | KEEP | TRT-V11-MKT-L |
| R16 | range-based log-HAR on futures | KEEP | OSA-FUTVOL-RANGE |
| R17 | Deribit regime forecast in 2027 | KEEP | REP-FCAP-DBT-L |
| R18 | futures ratio AR forecasts in 2027 | KEEP | OSA-FUTRV-AR-L |
| R19 | z-band futures spread book in v1c | KEEP | MON-FUTRV |
| R20 | v4 24h relative band on 2027 lines | KEEP | AUD-XSV4-REL24-L |
| R21-R33 | V11 parameter neighbourhood; spec A parameter rank; roll-detection audit; combined de-biasing; TradFi panel QA; TAILX 60-day window; Deribit funding QA; futures spread list; yfinance OHLC sanity; option history hashes; cluster normaliser calibration; allperp PIT; V11 capacity | D | D-V11-PARAM, D-SPECA-PCTL, D-FUT-ROLL, D-V1C-DEBIAS3, D-TF-1H-QA, D-TAILX-W60, D-DBT-FUND-QA, D-FUTRV-LIST, D-FUT-OHLC, D-OPT-HASH, D-V1C-LKCAL, D-ALLPERP-PIT, D-V11-CAP |
| R34 | V11 official vs walk-forward re-selected configuration | VAR | D-V11-PARAM arm |
| R35 | V11 official vs neighbourhood equal-weight ensemble | VAR | D-V11-PARAM arm |
| R36 | trend premium decay (rolling 3-year Sharpe) | VAR | D-V11-PARAM arm |
| R37 | effective N by hierarchical clustering for the DSR | VAR | D-V11-PARAM arm |
| R38 | spec A walk-forward re-selection | VAR | D-SPECA-PCTL arm |
| R39 | session-aware sigma and the 4h unit for TradFi tails | VAR | REP-TAILX-TF arm |
| R40 | TradFi sweep share by session; own-history forecast | VAR | REP-SWEEP-TF arm |
| R41 | TAR / Kalman beta / MS-AR / PCA-residual spread models | VAR | OSA-FUTRV-AR arm |
| R42 | Parkinson / Rogers-Satchell estimators | VAR | OSA-FUTVOL-RANGE arm |
| R43 | daily VR(5); lake 1h weekend subset | VAR | TRT-VR-COIN, TRT-WKND-COIN arms |
| R44 | V11 per asset class | DUP | TRENDX-7-* |
| R45 | V11 per decade; lookbacks x0.5 / x1.5 | DUP | TRENDSR-2a/2c |
| R46 | spec A exit variants | DUP | WS16-4 |
| R47 | spec A stop variants; stop-cap drift | DUP | WS16-5, H-STOP1, GATEAUD |
| R48 | CPCV / PBO / re-selection on the crypto grid | DUP | VOLTF-17/18/23, WS16-11 |
| R49 | coin breadth; walk-forward coin selection | DUP | TRENDX-3/4 |
| R50 | trend convexity | DUP | H-TR-13, H-PAPERX-4 |
| R51 | COT positioning (all forms) | DUP | COTX-1..9, COTRISK |
| R52 | Brent-WTI futures spread | DUP | PAIRS-5, SG-3/4, SPRFX |
| R53 | long-history daily cash spreads | DUP | H-SP3-2 |
| R54 | IX / low-vol on point-in-time perps | DUP | XSPIT controls |
| R55 | TAILX / FCAP / FREAD / FIX-5 on Binance | DUP | REPL, REPL-2b |
| R56 | ETH option maker saving | DUP | H-OPTW1-7 (E7) |
| R57 | round numbers; prior-day levels | DUP | H-GEO10-17 |
| R58 | TradFi session sigma, reopen hour, cash-hour trait | DUP | SESSIG, TRT-TFSESS |
| R59 | HAR on cross-market futures correlation | LOW | no consumer (CORR-6 failed) |
| R60 | roll-yield sign persistence | LOW | mechanical |
| R61 | rough-vol roughness trait | LOW | no decision |
| R62 | per-coin funding-volatility trait | LOW | no decision |
| R63 | BTC-ETH implied-vol spread reversion | LOW | options closed |
| R64 | per-coin trend-trade skew | LOW | no decision |
| R65 | signal-flat exit MFE give-back | LOW | WS16-4 settles |
| R66 | DVOL / SVI inputs to vol or tails | EXH | incremental (0.02) |
| R67 | COT crowding as vol / trend-break input | EXH | COTRISK; incremental |
| R68 | macro PCA for vol | EXH | XMACRO |
| R69 | option monetisation incl. convex trend | EXH | E3; H-OPTX-4/5 |
| R70 | vol-gated trend; vol sizing of V11 | EXH | VOLTF, VOLMON (0 / 21) |
| R71 | trendiness / weekend ratio as XS predictors | EXH | crypto XS (0.02) |
| R72 | OI-confirmed / flow-HMM gates on trend | EXH | trend gates; incremental |
| R73 | V11 on 2001-2004 | POW | about 4 years after warm-up |
| R74 | spec A on Binance BTC 2017-2020 | POW | one coin |
| R75 | H-RV4 TradFi perp vs Yahoo 1m | POW | 5 sessions |
| R76 | spec A on Bybit TradFi perps 2026 | POW | 8 months |
| R77 | futures daily 4-sigma tails in HO | POW | about 1 breach per market |
| R78 | earnings-jump trait on TradFi | DATA | data gap 3 |
| R79 | same-delivery futures spreads | DATA | data gap 5 |
| R80 | pre-2000 futures trend replication | DATA | data gap 5 |
| R81 | Yahoo 1m recorder for underlyings | DATA | data gap 7 |
| R82 | H-FIX-5 on Deribit | CLOSED | continuous funding, no interval switches |
| R83 | PRIOR_NET_R vs realised spec A R | CLOSED | WS16-4 / 13, PKTAUD published |
| R84 | crypto cap binds only when another cluster is quiet | CLOSED | BOOK_V1 section 2 (binds 65 % of days) |
| R85 | per-market tilt / trendiness filter overlays | CUT | section 10 |
| R86 | TradFi per-symbol stop-allowance rule | CUT | section 10 |
