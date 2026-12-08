"""SPREADMM: an execution and inventory simulator for two-leg spread trading (research only, 2026-12-08).

Modules
-------
data        pair loading from the lake (flow_3s, point in time), instrument specs, fees, funding, L1 queue calibration
fills       the maker fill model (trade-through / queue at the touch), post-only, taker prices with the IX impact law
engine      the event-driven two-leg simulator: latency, cancels, fills, hedges, funding, P&L decomposition, markouts
strategies  execution variants on one spread signal: (a) taker-taker, (b) make one leg / take the other, (c) maker-maker
            legging with a timeout, (d) passive Avellaneda-Stoikov quoting of the spread with a break guard, (e) hedge
            batching and hedge-ratio refresh
study       calibration (11-07..11-30), registered evaluation (12-01..), econ gate, records, report tables
shadow      forward recorder (public websocket, 1 s) and the shadow quoting runner that writes bias-ledger status rows

No orders, no private endpoints, no keys. Spreads are log ratios: s = log(P_A) - beta * log(P_B).
"""
