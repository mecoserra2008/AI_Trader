# PKTAUD premise step D-PKTAUD-P (2026-12-29)

**What this is.** The charter v3 premise step (PS-1) for programme PKTAUD (IDEATION-8, `research/ideation/2026-12-29h_candidates.md`, programme 3), run and committed **before** the registration commit. Counts and mechanics only. No AUD-ER-MEAS Delta, no AUD-PAPERFILL cost and no D-check outcome was computed. Everything below was seen before registering.

- Code: `src/ai_trader/research/pktaud/` (`common`, `ermeas`, `paperfill`, `packets`, `premise`), frozen at this commit for the comparators, unit lists and pilots.
- Output: `data/research/pktaud/premise.json` (git-ignored). `all_pass` is true; it gates every later run (RB-1).
- Runs: governor light slot, `--mb 900`, 1 thread. Nothing was downloaded, deleted or written outside `data/research/pktaud/`.
- Principle 1: PKTAUD audits the deterministic inputs of the packet and the engine. It never scores an LLM decision.

## (a) Comparators, reproduced from live code

| item | result |
|---|---|
| config/risk.yaml costs | taker 5.5, maker 2.0, slippage 2.0, paper_entry.slip_bps 1.3: equal to the constants |
| live_small | min_net_expected_r 0.10, risk_to_stop 1.30, max loss 2.00, tiers (rank, turnover, cap) liquid 10 / 100M / 200, mid 50 / 20M / 100, illiquid - / 3M / 50: equal |
| trend_sleeves.PRIOR_NET_R | 0.10 (trend_sleeves.py:78), equal to the live minimum 0.10 (D-PNR-1's zero margin) |
| decision.MAX_PACKET_RULES | 8; the cut is decision.py:364 (`ids[:k]`); the hard-coded asset class is decision.py:361 |
| playbook.py cell parser | line 191, `re.findall(r"\bR([1-9])\b", w)` |
| `common.r_engine` vs live `trend_sleeves.net_r` (2,000 random trades) | max abs difference 0.0 |
| `session.net_er` on the 3 journaled bracket paper intents (S20261115-0409 ETH shock, S20261116-0008 BTC trend_4h, S20261125-0009 BTC trend_4h) | equals the intent's net_er_r and the candidate row's net_er exactly (0.14219, 0.01793, 0.01309) |
| `trend_sleeves.stream` at packet S20261229-0809 | zoo_ew 8 closed, mean -1.0002 R; tsmom30 7 closed, -0.6049 R: the packet's -1.000 / -0.605 |
| `decision.packet_rules` rebuilt on 3 real sessions with the rules.yaml matched by the logged rules_hash | S20261128-0408 (55e5b75), S20261216-0010 (62f3aa4), S20261229-1209 (f5f1b6c): the PACKET.md rules section reproduced **line for line** |

Line numbers: paper.rs:527 (peg fill `open * (1 + s slip / 1e4)`), live.rs:608 (`max_loss_usd`), live.rs:909 (qty = min(risk / unit, cap / entry)), session.py:102 (`net_er`), trend_sleeves.py:304 (`net_r`).

**Premise facts that change the ideation's text.**
- 156 compact-3 sessions with candidates carry three rules hashes. **No session has yet been prepared on the current rules.yaml (3533aea, hash 47fbc79269).** The last session, S20261229-1209, ran 40 minutes before RULEFIX. So every "after RULEFIX" packet statement is a simulation on the current file, not a journaled packet.
- Candidates **do** carry an `asset_class` field (from the gate; always "crypto" in 2,402 rows). The ideation said they carry none. D-PK8-2 is still latent: no TradFi candidate exists.
- 192 of 192 sessions with a session.json have more than one candidate symbol (the ideation counted 193 of 194; 2 early directories have no session.json).

## (b) Proxy: the historical tier (AUD-ER-MEAS)

The engine's tier needs the venue's 24 h turnover rank. History has no venue rank, so AUD-ER-MEAS uses the lake's 1d turnover, ranked among the lake's Bybit symbols on the previous UTC day (spread ignored).
- Against COSTAUD's tier (rank among all collected linear perps) on the 23 universe-L coins, 2026-11-08 .. 12-28: **96.9 % agreement** (744 symbol-days; 21 disagree, mostly mid vs illiquid at the boundary).
- Caveat (registered, not fixable): before 2024 the lake holds only about 20 symbols, so early ranks lean liquid / mid. 128 trades have no tier (turnover below USD 3M or no 1d bar); they are priced as illiquid.

## (c) Mechanics and counts after exclusions

**AUD-ER-MEAS** (stream walk from the first warm 4h close; closed trades only):

| | spec A (zoo_ew) | spec B (tsmom_30d) |
|---|---|---|
| IS (entry before 2026-07-01) | 2,039 | 2,558 |
| HO | 157 | 187 |

- 4,941 trades on 23 coins, first entry 2020-04-24, last exit 2026-12-28. Week clusters: 294 IS, 23 HO.
- Exits: 2,513 signal, 2,428 stop. Stop distance: median 578 bp, 10th percentile 314 bp.
- Tier (lake proxy): liquid 1,354, mid 2,125, illiquid 1,334, none 128.
- Per-symbol taker overrides (trailing month > 5 bp, COSTAUD): **0 trades** (no universe-L coin qualifies). The override arm is inert here.

**AUD-PAPERFILL** (units = distinct (session, symbol, side) trend-sleeve candidates, non-test sessions, as_of in [11-08, 12-28 23:30)):
- 194 directories: 2 without session.json, 2 pipeline tests, 4 outside the window. Candidate rows dropped: 4 non-trend (shock), **40 not pegged** (limit-at-close entries before 11-15, a different paper model), 843 same-side duplicates across sleeves.
- **1,441 units**: November 315 on 13 days, December 1,126 on 27 days; 181 sessions; 10 symbols.
- Tier (COSTAUD's table): liquid 594, mid 443, illiquid 165, none 239. The 239 without a tier (the previous day < 50 % covered) are kept with the mid notional (USD 100) for the walk; tier only sets the walk notional.
- Timing: as_of is a median 9.3 minutes after the 4h close; the paper fill (next 1h open) is a median **50.7 minutes** after as_of (min 15.5, max 59.4). This is D-EXE-1's staleness.
- The AI book's real pegged fills: 6 (descriptive arm).

**D-check populations:** 2,402 candidate rows; 289 bracket candidate rows (trend_4h / shock, before D4) and 8 live bracket intents (D-ER-1); 15 live trades, 14 filled, tiers liquid / mid / illiquid (D-ER-2, D-ER-3).

## (d) Metric sanity (synthetic extremes)

TOST passes at a true 0 and fails at a true 0.05 R; empty input does not crash; a constant sample puts the bootstrap p at its floor 1/2001 and the analytic p at 0; one cluster is handled; a near-zero stop distance gives a finite R; the tier function returns None on NaN and below USD 3M. All pass.

## (e) Pilots (PS-1e)

- **AUD-ER-MEAS**, on 4 lake symbols outside universe L with at least 295 days (PAXG, XAUT, XAU, XAG; never in the test): week-clustered SE of mean Delta 0.030 R (spec A, 82 trades) and 0.010 R (spec B, 117 trades). These are low-vol coins with tight stops in bp, so the pilot is conservative; universe L's median stop is 578 bp.
  - Disclosed: the pilot's mean Delta was -0.05 / -0.04 R on gold. That is not the test sample.
- **AUD-PAPERFILL as the ideation states it** (simulated peg cost minus the paper's booked cost, which includes the 51-minute staleness): October 2026 1h returns at the session slots (before the c3 window) give a per-unit sd of about 70 bp and a day-clustered SE of about **8.6 bp (November) / 4.5 bp (December)** at the unit counts. MDE 21 / 11 bp against a 0.5 bp margin: **power about 0.05.** The ideation's "SE about 0.5 bp" left the staleness out.
- **The slip component alone** (simulated peg cost minus the paper's 1.3 bp, no staleness): COSTAUD's published 4h-close peg rows on the 10 unit symbols give a day-clustered SE of about 0.51 bp (November) / 0.20 bp (December) at the unit counts; MDE 1.26 / 0.50 bp.

**Consequence for the registration.** AUD-PAPERFILL is registered exactly as the ideation states it, with its power disclosed. Because that statistic is noise-dominated, the slip component is registered beside it as its own id (AUD-PAPERSLIP), so the paper fill model's bias can be read at all. Both are Holm-adjusted together. AUD-PKT-AVOID is not part of this run's scope and is not registered.
