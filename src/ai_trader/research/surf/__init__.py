"""SURF: option-implied densities as forecasts of BTC/ETH log returns (measurement only; no option trading).

Modules: pit_check (step 0: point-in-time audit of the 08:00 UTC deribit_svi surface summary), data (origins, returns,
SVI inputs), density (vanna-volga smile -> Breeden-Litzenberger density), models (log-HAR-t, GARCH-t, RND*), scoring
(log score, CRPS, PIT, Berkowitz, Kupiec / Christoffersen, DM), run (the registered tests), record (result rows).
"""
