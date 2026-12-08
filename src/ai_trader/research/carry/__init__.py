"""CARRY-F: spot-hedged funding carry with real hedge costs (H-CARRY-1..3) and its forward paper runner.

    data.py     Bybit PUBLIC market data (spot / linear 1h klines, funding history, open interest), cached; lake panel.
    sim.py      the deterministic hedged-carry simulator (costs, basis, margin drift, rebalances, liquidations, funding).
    models.py   gates and the funding forecasts (AR1 / HAR / HARX), expanding monthly refits.
    study.py    the registered tests, econ gate cards, verdicts, report numbers.
    forward.py  the forward paper runner (bias-ledger status rows).

Research only: no orders, no private endpoints, nothing in live code, risk limits or the desk contract.
"""
