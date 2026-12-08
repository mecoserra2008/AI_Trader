"""TSX: SpaceX (SPCX) vs Tesla (TSLA) statistical arbitrage study (2026-12-08). Research only: no orders.

data.py      Bybit public v5 perps (SPCXUSDT, TSLAUSDT: 1m / 5m last, mark and index klines, funding, OI) and yfinance cash
             bars (SPCX, TSLA 1m / 5m / 1d). Idempotent append under data/research/tsx/raw/.
spread.py    log spreads, rolling-OLS and Kalman hedge ratios, OU half-lives, cointegration, break statistics.
merger.py    merger-arb regime model: the deal-implied ratio, the standalone anchor and the implied p(deal) path.
study.py     exploratory description (2026-06-12 .. 2026-10-31) and the registered H-TSX tests (2026-11-01 .. 2026-12-07).
forward.py   forward scorer for the post-termination regime (2026-12-08 ->).
"""
