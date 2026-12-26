# Desk policy for the paper decision sessions

Agreed with the user on 2026-12-26. It replaces the open-ended crypto-short pause of 2026-12-11. Live risk limits are unchanged and stay hard: $2 per trade, $10 per day, 3 open. Options are not live. New live entries still need the existing approvals; nothing here grants them.

## 1. Crypto shorts: funding guard instead of a blanket pause

A non-blocked short candidate is taken by default, except when the latest desk snapshot's tape row for that asset says `funding negative`. That label means the crowd is already short and paying to hold it. Those candidates are skipped with the reason `funding guard`.

Rationale:
- Since 2026-12-11, trend shorts lost on average (scorecard, deduplicated: 18 episodes, mean −0.61 R).
- The squeeze risk is highest when funding is negative. On 2026-12-26 BTC funding reached the 1st percentile.

The guard is deterministic, and every skip it causes is scored forward against the short it skipped (H-DESK-FG1).

**Review:** weekly, on Saturday, at the 12:08 UTC cycle (next review 2027-01-02). At each review:
- read the scorecard for the guard's skips versus its takes;
- keep, change or drop the guard;
- log the outcome in the diary.

## 2. Decision layer: default-take with written skip reasons

To make the decision layer measurable (H-AI1 needs at least 60 closed trades; it had 3), a non-blocked candidate is **taken by default**. A skip is allowed only with one of these written reason classes, recorded in the decision file:

- `funding guard` (section 1);
- `event risk`: a scheduled macro or crypto event inside the first 4 h of the trade;
- `crowding`: shadow crowding factor g < 0.5 on a long, or the same asset already open in the paper book;
- `data`: a stale or missing input in the packet.

Anything else is a take. The decision file also records Claude's probability that the trade ends positive, so calibration can be scored.

## 3. Work under this policy

- **Long side (done 2026-12-26, dc689e1):** there was no long suppression. The 8 session coins' trend signals were short at every 4h close since 2026-11-01. The sleeve `bookv1_specA` (spec A zoo_ew on BTC, ETH, AVAX, SOL, ENA, SUI) now proposes long or short candidates through the same gates and risk engine. ENA had 49 long closes that the old universe never saw. Desk calls:
  - keep `max_positions_per_cluster: 1`;
  - the scorecard counts one bet per symbol, side and signal family;
  - the H-WS16-15 spec A kill latch also applies to this sleeve.
- **Gates:** re-test the gate rules that blocked winning shorts before 2026-12-11 (GATEX, registered before any statistic). In progress.
