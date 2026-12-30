# STOPBN premise D-STOPBN-P (IDEATION-18 2026-12-30g programme 6, charter v4)

**Status.** Premise only, committed alone before registration. No era-end cap, bootstrap interval or adverse-excursion statistic of a Binance stream was computed: the Binance counts below come from walks with the prior's constant 4.0-sigma stop, and the MAE column was dropped unread. Code `src/ai_trader/research/stopbn/` (common, data, core, premise, run, later; frozen at this commit), tests `tests/test_stopbn.py` (9, offline, pass), outputs `data/research/stopbn/premise*.json` (61 KB). Every job ran under the governor (light slot, `--mb 1200`, 1 thread). **10 / 10 checks pass**; 24 input sha256 pins and 29 function pins sit in premise.json.

**Ids.** MEC-STOPCAP-BN (primary, mechanical, prior 0.260), its IP-1 later read MEC-STOPCAP-BN-L (needed: section 5), and this premise D-STOPBN-P (descriptive). Family DESKAUD, which the ledger maps to FORECAST.

**Stream.** WS16 spec A (`trend_zoo_ew`) on universe L, Binance USD-M:
- 1h bars from VOVREP's frozen reader (`vovrep.data.bn_bars`): the casclong/bn1h main file plus bn1h_refresh bars after its last bar, bars opening before 2026-12-28, filler runs of 3 h or more removed;
- complete 4h bars (00/04/.. UTC) through CRYEQ's read-only Lake stand-in (`cryeq.cap._Stand`), then `research.frame.market_frame` as of 2026-12-29 with the stop sigma forced to robust_bc (the spec in force at that instant; forcing it keeps Bybit's 5m HAR store out of a Binance frame);
- signals from `trend_sleeves.signals_from_frame`, masked on the first 414 closes (no entry before the zoo is warm: first warm close 2021-03-25 04:00 for the 2021 listings);
- the replay is GATEAUD's: `gateaud.cap.Stepper` with the pinned weekly H-STOP1 update (`killmon.stopcap.select` / `cap_from`, prior 4.0, bounds [2.5, 6.0]) restarted flat from the prior at each era start.

## 1. RB-1 on Bybit (exact)

| comparator | expected (GATEAUD / D-STOPCAP-ORDER) | reproduced (`killmon.stopcap` frozen code, lake as of 2026-12-29, per-symbol reads) |
|---|---|---|
| IS cap at the first Monday with >= 150 winners | 4.9411991389389005 at 2023-06-26, 154 winners | 4.9411991389389005, 2023-06-26, 154 |
| HO cap at the last Monday | 5.209386428219681 at 2026-12-28, 50 winners | 5.209386428219681, 2026-12-28, 50 |
| IS end cap (2026-06-29) | 4.59 | 4.5899 |

The vectorised cap used by the bootstrap (`stopbn.core.cap_fast`) equals the pinned `prior / update / quantile / bounds` arithmetic to 1e-12 on the replay's own winners and in the offline tests.

## 2. Binance design checks and counts

- **Universe.** 20 of the 23 universe-L perps are on bn1h. TRXUSDT, ATOMUSDT and ETCUSDT are absent. SUI starts 2023-05, ENA 2024-04, HYPE 2025-05. NEAR, XLM and SUI take refresh bars after 2026-12-19. No filler bar was removed on these 20 files.
- **bn4h agreement.** The stand-in's 4h closes equal casclong/bn4h `c` on all 237,608 matched bars (every symbol).
- **Stepper = trend_sleeves.walk.** With a constant 4.0 stop the stepper reproduces `trend_sleeves.walk` trade for trade (entries, exits, prices, exit reasons) on all 20 symbols from 2021-01-01.

| era | warm units | signal closes (abs s >= 0.30) | trades (4.0 stop) | stopped share | winners closed before the last Monday | winners' entry days | last Monday |
|---|---|---|---|---|---|---|---|
| E1 2021-2022 | 17 | 41,872 | 547 | 0.52 | 155 | 90 | 2022-12-26 |
| E2 2023-2024H1 | 18 | 34,521 | 471 | 0.61 | 114 | 79 | 2024-07-01 |
| E3 2024H2-2026H1 | 20 | 50,361 | 789 | 0.57 | 171 | 99 | 2026-06-29 |
| HO 2026-07-01 .. 12-28 | 20 | 14,191 | 146 | 0.57 | 48 | 24 | 2026-12-28 |

Winners cluster in time: 1.6-2.0 winners per entry day in the IS eras and 2.0 in HO, so the entry-day bootstrap is the right resampling unit.

## 3. PS-1(d): null simulations with the real design

Simulated winners were placed on each era's real winner entry days (300 worlds, 300 day-bootstrap draws each). A world "passes" an era when lb90 > 4.0 and "contradicts" it when ub90 < 4.0.

| MAE / sigma law (true population q90 4.0 in every law) | floor | median era-end cap (E1 / E2 / E3 / HO) | P(pass) per era | joint IS pass (false support) | any IS era contradicts |
|---|---|---|---|---|---|
| A: lognormal, log-sd 0.5 (the H-STOP1 prior's law) | 0.05 | 3.99 / 3.98 / 3.98 / 3.97 | 0.04 / 0.03 / 0.03 / 0.02 | **0.000** | 0.25 |
| A truncated at the 4.0 stop (a winner never reached its stop) | 0.05 | 3.35 / 3.38 / 3.36 / 3.45 | 0 | 0 | 1.00 |
| B: GATEAUD's Bybit IS winners rescaled to q90 4.0 (keeps the near-zero mass) | 0.05 | 5.45 / 5.42 / 5.45 / 5.26 | 1.00 / 0.99 / 1.00 / 0.82 | **0.99** | 0 |
| B | 0.25 | 4.70 / 4.70 / 4.72 / 4.61 | 0.95 / 0.89 / 0.97 / 0.64 | 0.82 | 0 |
| B | 0.5 | 4.35 / 4.32 / 4.33 / 4.29 | 0.57 / 0.43 / 0.57 / 0.26 | 0.11 | 0.003 |

**What this says before any Binance cap is seen.**
- **The stepper recovers a clean law's cap.** Under law A the era-end cap is 3.97-3.99 and a false support (all three IS eras) never occurred.
- **The contradiction leg is loose at the boundary.** At a true cap of exactly 4.0 the percentile interval's upper end falls below 4.0 in 7-11 % of worlds per era, so "some IS era contradicts" happens 25 % of the time. The ideation's rule is kept as stated; this rate is disclosed and a contradiction must be read with it.
- **Truncation alone would pull the cap down** (3.35-3.45). That is GATEAUD's original hypothesis, and Bybit showed the opposite.
- **The 0.05 floor is the bias, and it is large.** With the Bybit shape (only 2.8 % of winners below 0.05 sigma, 14 % below 0.5), a population whose true q90 is 4.0 yields an era-end cap of about 5.4. The test then "supports" with probability 0.99. A support therefore shows that the stepper drifts above 4.0 on another venue and in other eras (the drift is structural to H-STOP1 plus the floor). It does not show that true adverse excursions widened. The 6-sigma truth q90 (GATEAUD's estimand) is reported beside each era for that reason.
- **Exit-order selection** is not simulated here: D-STOPCAP-ORDER measured it on Bybit (closed-cohort input moves the IS cap by at most 0.02 sigma). The cohort selector is an arm of the run.

## 4. IP-1 power

Law B was rescaled so the pinned cap on the whole Bybit pool equals T. P(lb90 > 4.0):

| T | E1 | E2 | E3 | joint IS | HO |
|---|---|---|---|---|---|
| **4.627** (GATEAUD's 4.94 shrunk by a third toward 4.0; pre-stated) | 0.73 | 0.57 | 0.76 | **0.33** | **0.38** |
| 4.94 | 0.90 | 0.79 | 0.92 | 0.65 | 0.56 |
| 5.21 | 0.97 | 0.96 | 0.99 | 0.92 | 0.63 |

The ideation's realistic power was 0.50. At the pre-stated effect the joint IS power is 0.33. The holdout's 48 winners on 24 entry days give 0.38. Both are below 0.5, so a later read is registered.

## 5. Later read (IP-1)

**MEC-STOPCAP-BN-L**: the same statistic on 2027 H1.
- Replay flat from 2027-01-04 with the 4.0 prior; cap at Monday 2027-06-28; entry-day bootstrap, seed SEED + 901.
- Verdict: supports iff lb90 > 4.0, contradicts iff ub90 < 4.0.
- Data-failed if BTCUSDT has no bar opening on or after 2027-07-05, or there are fewer than 30 winners.
- Read on or after 2027-07-13 with `stopbn.later.read`, frozen here.
- It needs a user-approved refresh of the Binance 1m klines and bn1h through 2027-07-05. No download was made.
- p(success | null) 0.05: law A gives 0.02-0.04 per era.

## 6. Amendments and disclosures (before registration)

- **Feasibility check revised.** The check first read "at least 50 winners in every era". The Binance holdout has 48, so the check was restated as "at least 100 winners in each IS era" (155 / 114 / 171), with the holdout count reported. This is a design count, not an outcome, and the change is disclosed here.
- **Per-symbol reads.** Both streams were read one symbol at a time (D-STOPCAP-ORDER's 800 MB pattern). Every job ran inside the 1,200 MB governor reservation.
- **bn1h caveats.**
  - The panel is survivor-selected: perps listed at the relx download.
  - 3 of the 23 universe-L perps are absent.
  - Filler screening would drop any 4h bar containing a removed hour. None was removed here.
  - Refresh files supersede by extension only: bars after the main file's last bar.
- **Bootstrap.** The bootstrap resamples entry days of the winners behind the era-end cap. The cap's feedback on later stop multiples is not re-simulated (as in GATEAUD). It binds only when the cap is below 4.04.

Nothing was downloaded. Nothing was written to the lake. No config, crate, engine, gate, desk loop, live stop cap or process was touched.
