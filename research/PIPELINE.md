# Research pipeline

The user's standing instruction is that the research pipeline always has work running. The desk checks this file every cycle. When a slot is free, the desk launches the next queued item at the top. Each item is registered before any statistic (docs/RESEARCH_PROTOCOL.md) and prioritised by the META charter (research/reports/meta_2026-12-26.md):
- persistent targets first;
- name the payer and measure the payment directly;
- monetisation is its own hypothesis;
- external ideas carry a prior of 0.05 or less;
- validate per asset class;
- state the cost break-even in the registration.

Capacity: about 2–3 research agents at once, bounded by RAM (keep at least 1.2 GB free).

Last updated: 2026-12-27 14:00 UTC.

## Running

| Item | Started | What |
|---|---|---|
| FUNDR | 2026-12-27 | Funding regime as a persistent target, measured directly, monetised only as a size-cutting overlay or entry filter for the crypto trend book. Builds on FUNDX (12-19) and checks the VOLMON failure mode (cutting the winners). |
| TRENDX | 2026-12-27 | Trend breadth (a broader, survivorship-safe crypto universe; futures per asset class) and how to fill the 3 trend slots (signal strength, correlation, liquidity, against a random placebo); 1 vs 2 vs 3 slots at equal total risk. |
| ~~SVIX + MKOUT~~ | done | see below | Tick-level Deribit options work: (a) check the OPTW2 SVI-residual lead (B6) on real executions with aggressor side, 2024-11..2026-12, and register a forward read on the deribit_rec quotes; (b) passive-side markouts over the full 25 months, by regime and tenor/delta, net of the 0.03 % fee. |

## Queue (next first)

| # | Item | Why now (charter) | Prior |
|---|---|---|---|
| 1 | OPTW3: options wave 2 remainder | O4 skew risk reversals; O6 event vol; O7 expiry microstructure (pin, with GEOM-7); O8 convex trend revisited; O9 tail-hedge overlay for the trend book; O10 structured income. O11 complex structures are deferred because no greek leg survived OPTW2. | 0.06 |
| 2 | CASCADE: liquidation and crowding tail control | RELX-16 improved CVaR. Monetise it as a size-cutting overlay on Book v1c, registered as its own hypothesis. | 0.12 |
| 3 | STRANGE-1: expiry and funding-time effects in perps | Order-of-work item 3, narrowed because INTAKE2's calendar family failed: only effects with a payer (funding settlement hours, quarterly and monthly expiry hedging flows). | 0.06 |
| 4 | INTAKE3: external strategies, batch 3 | A continuous scan of public strategies. Only those claiming a measurable payer are tested; prior ≤ 0.05 each. | 0.04 |

## Forward reads running (paper; read dates are fixed at registration)

These are tracked in research/hypotheses.yaml; the forward loops are listed in scripts/ops/desk_start.sh.

- **Books:** BOOKV1-Fb and Fc (to 2027-06-26), BOOKX-F1-P/F2, TRENDSR-F1.
- **Strategies:** H-IN1F (MEF, VIX2, X6), H-COMPA-F1 (Treasury month-end), H-CB-F1 (Coinbase premium), H-CARRYX-11F (180 days).
- **Risk and options inputs:** ACFR-F1..F4, RVX, OPTX, OPTW1-F7, H-GEOM-7 (max-pain).
- **Desk rules:** H-DESK-FG1 (funding guard; weekly review, next 2027-01-02), H-GATEX-10/11 (weekend exemption), decision layer H-AI1/H-AI2 (harness v5).

## Done recently (see research/reports/)

| Date | Item | Outcome |
|---|---|---|
| 2026-12-27 | SVIX + MKOUT | The B6 SVI-residual lead fails on real executions (IS -8.5 bp/day; OPTW2 had hedged the surface for free and had a look-ahead in its selection). Passive option markouts are negative at every horizon and in every cell after the 0.03 % fee; break-even fee 0.005–0.016 %. Forward paper read H-SVIX-F1 (svix_fwd) is running. |
| 2026-12-27 | VOLMON | No use of vol forecasts for sizing, resizing, spike cuts or the v1c normaliser passes (primary contradicts: Sharpe 0.69 -> 0.46 IS). The cause: forecast vol rises during the winning trend trades, so constant-risk sizing shrinks the winners. Futures HAR forecasts better (QLIKE, DM t 2.5) but does not improve V11 sizing. Risk uses of vol forecasts now stand at 0 of 21. |
| 2026-12-26 | CARRYX r0–r3 | Every carry family fails against cash out of sample; carry removed from the book (Book v1c). |
| 2026-12-26 | META | Persistence of the target predicts survival, not complexity; research charter written. |
| 2026-12-26 | GATEX | The "gates block winners" read was an artefact; tsmom_30d weekend exemption added. |
| 2026-12-26 | Long side | No bug; the bookv1_specA candidate source was added. |
| 2026-12-25 | OPTW2 | No greek-isolated book passes; SVI-residual lead (B6); market making loses to the fee. |
| 2026-12-24 | TCAL, COMPA/B, INTAKE1/2, GEOM, OPTW1, BOOKV1 | See research/reports/*_2026-12-24*. |
