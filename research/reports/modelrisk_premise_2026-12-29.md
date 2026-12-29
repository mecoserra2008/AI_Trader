# MODELRISK premise step D-MODELRISK-P (2026-12-29)

**What this is.** Charter v3 PS-1: before registering MODELRISK (IDEATION-6 2026-12-29f section 6.1), reproduce from code every live number the programme audits. Counts and mechanics only. No outcome statistic of any registered target was computed.

- Code: `src/ai_trader/research/modelrisk/premise.py` (parts `sig`, `nn`, `reg`, `tz`). Each part ran through the governor (light slot, 900 MB, 1 thread).
- Outputs: `data/research/modelrisk/premise_{sig,nn,reg,tz}.json` (git-ignored).
- Nothing was written to config/, the lake, a desk loop, the packet, crates or the DESKCAL-pinned functions. `research.regimes.label` was imported read-only.

## Findings

| # | live number | reproduced? | what the code really does |
|---|---|---|---|
| 1 | sigma-shadow robust_bc, 1h / 4h / 1d | **yes, 27 / 27** (3 dates x BTC, ETH, SOL x 3 horizons, relative difference 0) | It equals `research.frame.market_frame(...).sigma_risk_next` at the bar before the shadow's `bar_start`. It is the same with the frame read as of the line's time and as of the test read time (2026-12-29 00:00), so there are no revisions. The spec in force is robust_bc on 2,208 / 2,208 lines of the three days |
| 2 | `tools.market_state` vol block `robust_sigma_day` | **yes, 3 / 3** (BTC on 12-05, 12-15, 12-28) | = sqrt(24) x the 1h `sigma_risk_next` (robust_bc). The same tool prints the 24h move in units of sigma_1h x sqrt(24) (market_state.py:348-359) |
| 3 | challenge card `sigma_pct` 1h / 24h | **yes for universe L, 8 / 8 cards** | It is **not robust_bc**. It is the sample sd (ddof 1) of the last 168 1h log returns (desk/challenge.py:317-323), times sqrt(24) for 24h (:892, :947). It sets the card's driver flag (within 0.5 sigma_24h of the 72h extreme, :920-922), the level filter in `conditions` (:1065) and every printed distance in sigma_24h. The one non-matching card (SPXLUSDT, TradFi) is built from REST bars that are not in the lake; TradFi is outside universe L |
| 4 | gate `risk_daily` (execution/gate.py:502-503) | code reading + journals | = robust_bc 1h x sqrt(24), but it feeds only the display field `stop_daily_sigma` and a validity check. **The gate's stop does not use it**: stop = STOP_K (1.5) x sqrt(bars per day) x sigma_per_bar (:516-528). `Gate.placement` runs only in `execution.runner`, which has **0** session_start entries in data/journal. `agent.decision.gate_candidates` calls only `gate.check`. So the ideation's "gate stop placement" comparator is dormant. The live sqrt(24) consumers are `tools.market_state` (2) and the card (3) |
| 5 | the sqrt(6) arm (risk/shadow_inputs.py:451) | code reading | It scales a 4h **EWMA(0.94)**, not robust_bc, and only research/bookv1/forward.py uses it. No desk number uses 4h robust_bc x sqrt(6) (the gate's 4h placement does, but it is dormant). The arm stays **reported only**, on 4h robust_bc x sqrt(6) |
| 6 | the packet's BTC band | **yes, 6 / 6 sessions** (3 per part) | `agent.decision.live_line` on data/journal/live_nn equals the PACKET.md line, so the packet prints **v1** (D-MR-6 confirmed) |
| 7 | v1 journal and scores | counts | 1,068 lines, 807 ids, 261 duplicate lines. The 168 duplicated ids have identical bands (two processes). The code hash changed on 102 lines, with the same networks. Scores: 2,249 rows, 1,589 unique (id, horizon). `hit_aci80` equals "lo <= r <= hi" from the line's band on 1,589 / 1,589. Eligible rows (no replay / rerun flag): 1h A 242, B 548; 24h A 242, B 525. **Part A is sparse at hours 9-20 (4-7 lines per hour)**: the 24h issue hours 12 / 16 / 20 have 4 / 6 / 7 lines in A |
| 8 | v2.1 shadow | counts | All 807 unique v2 lines carry H-DCAL-2's pin (config 2d4ba801…, pnn_1h e7c756…/56ae1e…, pnn_1d 0f22c2…/76037c…). Eligible 1h pairs with v1: A 207, B 548 |
| 9 | the packet's v0 cell (1h) | **yes, 9 / 9** (3 sessions x 3 symbols) | = `regimes.label(market_frame(sym, '1h', as_of), 1.0)` at the printed bar. Common 4h closes in universe L: 211,777 (2022-01..2026-06) and 24,978 (2026-07..12-28), warm-up included |
| 10 | trend stream (H-WS16-15 monitor) | **yes** | `trend_sleeves.stream` with the read-only peg cache equals monitor.json: spec A 8 closed / 9 open, mean -1.0002 R; spec B 7 / 3. The full-history walk runs (BTC 97, ETH 99 trades since 2021-07). `trend_sleeves.walk` source sha 1bd8710278d69fb5 |
| 11 | power pilot for MRA-SIG-2 | SE only | The two-way bootstrap SE of ln(mean ratio) on 2020-07-01..2021-06-30 (7 symbols, 25,250 origins, outside both segments) is **0.071**. The point estimate was not printed or saved. That implies an HO SE of about 0.07-0.10, so HO power is below 0.5 at a bias of 0.15. IP-1 applies (later read MRA-SIG-2-L) |

## What changes in the registration (declared before any outcome)

1. **MRA-SIG-2 targets the robust_bc 1h x sqrt(24) daily sigma that `tools.market_state` prints.** That is the ideation's object, and it is the same formula as the gate's dormant `risk_daily`. The challenge card's 24h sigma is a different estimator, so it gets its own id, **MRA-SIG-2-CARD**.
2. **The statistic is ln of the pooled mean ratio RV24 / (24 sigma^2).** That is the variance bias. The ideation's median ln ratio is not zero for an unbiased forecast: the median of a 24-term sum of fat-tailed squares sits below its mean. It is reported descriptively.
3. **Hour-of-day dependence** was an "or" inside the ideation's primary. It is now its own secondary, **MRA-SIG-2-HOD**.
4. **The sqrt(6) arm** is reported only (finding 5).
5. **Later reads added (IP-1):** MRA-SIG-2-L (2027-H1 origins), MRA-NN-3-L and MRA-NN-2-L (v1 lines 2027-01..03), plus MRA-TZ-3F (forward by construction).
6. **MRA-NN-3's three Holm sub-tests** become reported arms: bottom tercile, weekend vs weekday, Christoffersen. That leaves one test per id.

## Seen before registering (disclosed)

- IDEATION-6 sections 0, 6.1, 7, 13 and 14. The GATEAUD report (H-AUD-NU: the 4h 4-sigma rate is about 1.3x implied), DESKCAL and DCHK5.
- The head of `data/journal/sigma_shadow/score_summary.json`: forward 1h QLIKE of robust_bc vs loghar, 11-28..12-29, not a MODELRISK target.
- Three v1 scores rows (11-13), printed while reading the schema.
- monitor.json's closed-trade means: spec A 8 trades all at about -1 R. IDEATION-6 had already disclosed this, which is why MRA-TZ-3F's prior is shaded and only trades entered from 2027-01-01 count.
- Every count in the table above.
