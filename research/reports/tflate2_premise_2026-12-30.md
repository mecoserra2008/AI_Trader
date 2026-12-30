# TFLATE2 premise D-TFLATE2-P (2026-12-30)

Programme TFLATE2 (IDEATION-15, research/ideation/2026-12-30d_candidates.md, programme 5; commit cc10017), priced under charter v4. Two later reads of 2027 H1, registered before any 2027 bar exists: AUD-SIG-TFSESS-L (does the house 1h sigma still under-state TradFi cash-hour variance by more than 1.5x?) and TRT-TFPREMKT-L (does each perp's pre-market jumpiness, net of its cash-hour ratio, sigma level and open-bar jump, persist from 2026 H2 into 2027 H1?). This is the PS-1 / RB-1 step: reproductions, a duplicate check, counts, power and null simulations. No 2027 data exists, so no target statistic could be computed.

- **Code:** src/ai_trader/research/tflate2/ (later, premise), frozen at this commit. The reads pin 47 sha256 values: their own functions; the SESSIG, TFRISK, TFLATE and TFTRAIT functions they call; tflate.later.PINS; TFTRAIT's three klines tables and instruments_info.csv; a hash of the constants (universe, windows, calendar, floors, seeds). Tests: tests/test_wkcarry.py (shared with WKCARRY, offline).
- **Outputs:** data/research/tflate2/premise.json (all_pass true) and premise_a .. premise_f.json.
- **Run:** under the governor (light slot, 1 thread, `--mb 1000`, name wkcarry). The lake was read only (Lake.read_asof, through sessig.data.panel_1h). Nothing was downloaded; no config, crate, engine, desk loop or process was touched. SPYUSDT and the gold tokens are excluded.

## Duplicate check (research/hypotheses.yaml at origin)

- **AUD-TFSIG-SESS-L** (JANREP, registered 2026-12-29) is not the same read. It compares the QLIKE of a session sigma frozen at TFRISK's HO factors against the house sigma on January-February 2027 stock / ETF bars, plus a TOST that the session-corrected cash ratio lies within 0.8-1.25. It asks whether the factor forecasts better. AUD-SIG-TFSESS-L re-tests the raw finding (house sigma, no factor) over 2027-01-04 .. 06-25: is the cash-hour ratio still above 1.5? Different id, statistic, window and decision role. Both read the January-February bars; that overlap is disclosed.
- **TRT-TFSESS-L** (SESSIG) reads the per-symbol cash-ratio trait (Nov-Dec 2026 vs Jan-Feb 2027), not the pooled audit.
- **TRT-TFPREMKT** has no registered later read: TFLATE's block says so explicitly ("left to a new id"). REP-TFGAP-L reads the 09:00 ET open-bar trait and MEC-TFPREOPEN-L the pooled pre-open stop-hit ratio (post hoc); neither is the pre-market trait.
- No TFLATE2 id collides with a registered id. **Both reads are registered.**

## a. RB-1: AUD-SIG-TFSESS rebuilt exactly, and through the frozen later path

From SESSIG's cached panel with tfrisk.stats (symbol-day clusters, TFRISK's seed), the stock / ETF cash-hour ratios equal res_tfsess.json to 1e-9:

| segment | ratio | L | bars | symbol-days | lb95 (log) | se (delta) |
|---|---|---|---|---|---|---|
| IS 2026-03-09 .. 06-30 | 2.5004 | 0.916451 | 1,193 | 172 | 0.767 | 0.088 |
| HO 2026-07-01 .. 12-28 | 2.0513 | 0.718478 | 10,657 | 1,540 | 0.663 | 0.034 |

- tflate.common.session_of at the bar midpoint equals the panel's session on every 2026 bar (share 1.0). It carries the 2027 H1 NYSE closures (01-01, 01-18, 02-15, 03-26, 05-31, 06-18), which janrep's function lacks after February.
- The frozen later path (tflate2.later.cash_panel on the lake, then tfsess_rule) on 2026 HO bars of the 30-symbol universe gives L 0.718478 on 10,657 bars, equal to the cached panel. The 30 symbols are the whole HO stock / ETF set, so the parent value on the read's own universe is 2.05x. Under the registered rule (pass iff lb95 > ln 1.5, L >= ln 1.5 and p < 0.05) that 2026 value would pass.

## b. RB-1: TRT-TFPREMKT rebuilt exactly, and through the frozen later path

tflate's frozen code (run.load_inputs, data.premkt_units, run.trait with its seed) gives partial rho 0.477676 on 203 symbols (bootstrap p10 0.393), equal to res_premkt.json. The later path (tflate2.later.premkt_win per window, tflate.data.pair, _trait) on TFTRAIT's halves gives the same 203 units and the same rho and bootstrap. The pooled pre-market mean |z| was 0.785 / 0.802 in the two halves (TFLATE's published arm).

## c. Counts

- **Universe:** tflate.common.LATER_UNIVERSE, the 30 TradFi stock / ETF perps the lake carried at 1h on 2026-12-30. All 30 are still listed.
- **W1 eligibility for TRT-TFPREMKT-L** (bar opens 2026-07-01 .. 12-01, TFTRAIT's klines tables): 30 / 30 have at least 30 pre-market bars, 15 open bars and 30 cash bars, and none is dead. The median is 318 pre-market bars.
- **W2:** bar opens 2027-01-04 .. 06-25 (about 119 NYSE days), read on or after 2027-07-06 from Lake.read_asof at 01:00 UTC. The read is data-failed (both ids inconclusive, run false) if no universe symbol has a bar opening on or after 2027-06-25.

## d. Power (IP-1, from the premise pilot)

- **AUD-SIG-TFSESS-L:** the 2026 HO delta SE of L on the universe is 0.0342 over 1,540 symbol-days. Scaled to about 3,570 symbol-days in 2027 H1, it is 0.0225. Power of the pass rule is 1.00 at the parent's 2.05x, 1.00 at 1.8x and 0.995 at 1.65x.
- **TRT-TFPREMKT-L:** tftrait.common.power_trait with n 30, k 3, target 0.3 and a lower 10 % bound above 0.1. Power is 0.77 at the parent's 0.48, 0.62 at 0.41, 0.49 at 0.35 and 0.37 at 0.29. META4's base rate for cross-regime trait reads is 2 / 13.

## e. PS-1(d): the registered metrics on null simulations with the real design

AUD-SIG-TFSESS-L used the 2026 HO cash bars, sigmas and symbol-day clusters of the universe, with r = sigma x sqrt(ratio) x a t(5) shock scaled to unit variance. Each scenario ran 200 replications with 400 bootstrap draws:

| scenario | mean ratio | supports | contradicts |
|---|---|---|---|
| no session seasonality (ratio 1) | 1.004 | 0 | 0.945 |
| ratio 1 with day-level vol clustering (lognormal sd 0.5) | 0.993 | 0 | 0.795 |
| boundary (ratio 1.5) | 1.491 | 0.020 | 0 |
| parent (ratio 2.05) | 2.035 | 1.000 | 0 |

TRT-TFPREMKT-L kept the real W1 values and replaced the W2 values by a permutation of W1's p plus noise (independent by construction). Over 200 replications (400 bootstrap draws, 200 permutations) the pass rate was 0.02, under the rule's nominal 0.10.

## Charter v4 prices

| id | kind | analyst | cap | prior | family label (ledger) |
|---|---|---|---|---|---|
| AUD-SIG-TFSESS-L | desk audit, later read | 0.75 | 0.30 | **0.300** | DESKAUD (FORECAST) |
| TRT-TFPREMKT-L | trait across regimes, later read | 0.45 | 0.15 | **0.150** | TRAIT (FORECAST) |

The counter-reading (a later read of a survivor priced as a replication at 0.50) is rejected: the claim is a trait read across a regime boundary, so the 0.15 cap applies.

## Seen before registering (disclosed)

- The parents' published numbers and their exact rebuilds (above).
- The 2026 HO cash ratio on the read's universe (2.05x, the parent itself) and its SE.
- W1 eligibility counts.

Not seen: any 2027 bar, and any W1 pre-market residual of the 30-symbol universe as a ranked list.

## Registration and ledger

- **Registration.** d820d12 appended research/hypotheses_pending/TFLATE2.yaml byte for byte to research/hypotheses.yaml, together with WKCARRY.yaml. This was before any 2027 data existed.
- **Ledger.** 4ba9317 added AUD-SIG-TFSESS-L (kind forecast, DESKAUD -> FORECAST, p_success_null 0.05) and TRT-TFPREMKT-L (kind information, TRAIT -> FORECAST, 0.10) to research/ledger/forward_reads.yaml before `not_forward`, and D-TFLATE2-0 to `not_forward`. ledger.validate() on origin plus these entries clears the TFLATE2 detections and adds no new problem.
- **Read dates.** Both reads are on or after 2027-07-06 (start 2027-01-04; stated). They need the lake's TradFi 1h LAST bars through 2027-06-25 and the disk floor decided (user, data gap 1).
- **Recorded now.** D-TFLATE2-0 (descriptive). The two later reads write nothing until their read date.
