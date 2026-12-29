# PACKETV2 before / after (192 packets)

Population: 192 sessions with session.json and PACKET.md (190 real, 2 pipeline tests); packet versions {'compact-1': 7, 'compact-2': 29, 'compact-3': 156}; rules.yaml in force matched by hash for 182.

## Checks

- v1 rebuild = journaled rules block (ids, order): 182 of 182
- v2 with every switch off = v1, line for line: 192 (rules at session), 192 (current rules) of 192
- fast 4h / daily cells = decision.higher_cells: 30 of 30 random symbol-sessions

## Rules block (rules.yaml in force at each session)

| item | packets changed (real) | order only | symbols with all cell rules cut v1 -> v2 | mean rules v1 -> v2 | rules added (packets) | rules removed (packets) |
|---|---|---|---|---|---|---|
| 2 parse fix | 37 (36) | 0 | 42 -> 42 | 7.01 -> 6.94 | R-EXIT-2 12, R-BOS-4 2, R-RB-2 1, R-SYN-2 1 | R-PX-10 23, R-VBOS-3 6, R-PD-5 1 |
| 3 timeframe-aware | 95 (94) | 0 | 42 -> 34 | 7.01 -> 7.3 | R-RB-3 31, R-RB-5 27, R-BOS-3 26, R-EXIT-2 22, R-PD-5 11, R-OPX-4 7, R-BOS-4 5, R-SYN-2 4 | R-PD-5 13, R-OPX-4 12, R-RB-3 12, R-RB-5 12, R-EXIT-2 9, R-ANA-1 6, R-BOS-4 5, R-VBOS-3 4 |
| 4 round-robin + machine out | 161 (159) | 0 | 42 -> 0 | 7.01 -> 8.0 | R-STRESS-1 41, R-OPX-4 34, R-EXIT-2 32, R-STRESS-5 26, R-PD-5 25, R-RB-2 24, R-BOS-4 21, R-RB-5 14 | R-OPX-4 40, R-PD-5 20, R-EXIT-2 7, R-VBOS-3 6, R-SYN-2 6, R-TREND-1 1, R-ANA-1 1 |
| 5 asset class | 0 (0) | 0 | 42 -> 42 | 7.01 -> 7.01 | - | - |
| **v2 bundle (2-5)** | 178 (176) | 0 | 42 -> 0 | 7.01 -> 8.0 | R-RB-2 39, R-EXIT-2 39, R-RB-5 37, R-OPX-4 34, R-STRESS-1 33, R-RB-3 31, R-BOS-3 26, R-PD-5 23 | R-OPX-4 37, R-PD-5 29, R-PX-10 23, R-RB-3 12, R-RB-5 11, R-VBOS-3 8, R-ANA-1 8, R-EXIT-2 6 |

## Rules block (origin's current rules.yaml)

| item | packets changed (real) | order only | symbols with all cell rules cut v1 -> v2 | mean rules v1 -> v2 | rules added (packets) | rules removed (packets) |
|---|---|---|---|---|---|---|
| 2 parse fix | 39 (39) | 0 | 42 -> 42 | 7.07 -> 7.04 | R-SYN-2 16, R-BOS-4 2 | R-PX-10 23 |
| 3 timeframe-aware | 171 (169) | 0 | 42 -> 51 | 7.07 -> 7.59 | R-PX-8 77, R-EXIT-2 40, R-RB-5 30, R-RB-3 29, R-BOS-3 26, R-SYN-2 16, R-BOS-4 12, R-PD-5 11 | R-BOS-4 34, R-PX-8 32, R-OPX-4 22, R-PD-5 15, R-EXIT-2 14, R-RB-5 13, R-RB-3 12, R-ANA-1 8 |
| 4 round-robin + machine out | 155 (154) | 0 | 42 -> 0 | 7.07 -> 8.0 | R-STRESS-1 49, R-STRESS-5 33, R-EXIT-2 29, R-PD-5 27, R-OPX-4 27, R-BOS-4 21, R-SYN-2 16, R-TREND-1 16 | R-OPX-4 51, R-EXIT-2 7, R-PD-5 6, R-TREND-1 6, R-ANA-1 1 |
| 5 asset class | 0 (0) | 0 | 42 -> 42 | 7.07 -> 7.07 | - | - |
| **v2 bundle (2-5)** | 179 (177) | 0 | 42 -> 0 | 7.07 -> 8.0 | R-PX-8 87, R-RB-5 37, R-EXIT-2 37, R-BOS-4 34, R-RB-3 31, R-STRESS-1 30, R-BOS-3 27, R-PD-5 19 | R-OPX-4 56, R-BOS-4 28, R-PX-10 23, R-EXIT-2 20, R-PD-5 19, R-PX-8 12, R-RB-3 12, R-RB-5 11 |

## Text items

- 1 trend-cap text: the old sentence is in 156 packets, so the text changes in all of them; it was wrong (cap 3 in risk.yaml) in 14 (from S20261227-0809). v2 texts: ['up to 1 trend position in the book at a time (open or pending; risk.yaml max_positions_per_cluster)', 'up to 3 trend positions in the book at a time (filled only; a pending entry is cancelled at fill time if the family is full; risk.yaml max_positions_per_cluster); per-trade risk 0.5% / 3 = 0.167% of equity (cluster_risk_split)']
- 3 card suffix (4h / daily cell): 192 packets, 1533 candidate-symbol lines; 4h cell differs from the 1h cell on 733, daily on 1168; missing 4h 0, daily 0; 1h-R9 lines 369, of which 4h R9 273
- 5 asset class: candidate-symbol lines that are not crypto: 0
- 6 net unrealised R: 55 packets show open positions (81 rows; journal gross = printed value in 55); the printed value changes in 55 packets (81 rows); gross - net mean 0.0176 R [min 0.0146, max 0.0823]

Packets with at least one change under v2 (rules at session): 192 of 192.
