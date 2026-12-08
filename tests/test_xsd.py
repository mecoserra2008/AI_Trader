"""XSD book engine and TRISK overlays on synthetic data (no lake)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research import trisk_study as T
from ai_trader.research import xsd_study as X

H = X.H_MS
T0 = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * 1000)  # a Monday


def _panel(prices: dict[str, np.ndarray], fund: dict | None = None, opens: dict | None = None, highs: dict | None = None) -> X.Panel:
    rows = {}
    for s, c in prices.items():
        n = len(c)
        o = opens[s] if opens and s in opens else np.r_[c[0], c[:-1]]
        hi = highs[s] if highs and s in highs else np.maximum(o, c)
        rows[s] = pl.DataFrame({"ts": T0 + np.arange(n) * H, "open": o, "high": hi, "low": np.minimum(o, c), "close": c,
                                "turnover": np.full(n, 1e9)})
    f = fund or {s: (np.zeros(0, np.int64), np.zeros(0)) for s in prices}
    old = X.AS_MS
    X.AS_MS = T0 + len(next(iter(prices.values()))) * H
    try:
        return X._assemble("t", rows, f)
    finally:
        X.AS_MS = old


def _tiers(k: int) -> np.ndarray:
    return np.vstack([np.full(k, 2.0), np.full(k, 10.0), np.full(k, 200.0)])


def test_beta_neutral_weights_and_caps():
    k = 12
    sg = X.Signals(r=100, elig=np.ones(k, bool), lv={30: np.arange(k) + 1.0, 60: np.arange(k) + 1.0, 90: np.arange(k) + 1.0},
                   s8=np.arange(k) / k, s6=np.arange(k) / k, beta=np.linspace(0.6, 1.8, k), sigw=np.full(k, 0.15), medturn=np.full(k, 1e9))
    w, info = X.book_weights(sg, X.Cell("LV60", 1 / 3, 3.0), btc_j=0)
    assert abs(float(w @ sg.beta)) < 1e-12
    assert info["cS"] <= X.SHORT_GROSS_CAP + 1e-12
    assert (w[w < 0] >= -X.SHORT_NAME_CAP - 1e-12).all()
    # low-vol names are long, high-vol names short
    assert w[1:4].min() > 0 and w[-4:].max() < 0


def test_flat_prices_cost_only_and_no_retrade():
    n = 24 * 21
    p = _panel({"BTCUSDT": np.full(n, 100.0), "AAA": np.full(n, 10.0)})
    w = np.array([-0.5, 0.5]) if p.syms[0] == "AAA" else np.array([0.5, -0.5])
    plan = [(r, w, np.full(2, np.nan), _tiers(2)) for r in (0, 7, 14)]
    res = X.simulate(p, plan)
    assert abs(res.price.sum()) < 1e-12 and abs(res.funding.sum()) < 1e-12
    # one entry at maker + peg on gross 1, nothing re-traded at unchanged prices
    assert res.cost.sum() == pytest.approx(1.0 * (X.MAKER_BPS + X.PEG_BPS) / 1e4)
    assert res.info["trades"] == 2


def test_short_squeeze_stop_gap_fill():
    n = 24 * 14
    c = np.full(n, 10.0)
    gap_h = 24 * 2 + 5
    c[gap_h:] = 15.0
    o = np.r_[c[0], c[:-1]]
    o[gap_h] = 15.0
    p = _panel({"BTCUSDT": np.full(n, 100.0), "AAA": c}, opens={"AAA": o})
    j = p.syms.index("AAA")
    w = np.zeros(2)
    w[j] = -0.5
    d = np.full(2, 0.2)
    res = X.simulate(p, [(0, w, d, _tiers(2)), (7, w, d, _tiers(2))])
    q = -0.5 / 10.0
    # gap through the 12.0 stop: filled at the 15.0 open, never at the stop
    assert res.price.sum() == pytest.approx(q * (15.0 - 10.0))
    assert res.info["stops_short"] == 1
    stop_cost = abs(q) * 15.0 * (X.TAKER_BPS + 2.0 + 10.0) / 1e4
    entry_cost = 0.5 * (X.MAKER_BPS + X.PEG_BPS) / 1e4
    re_entry = 0.5 * (X.MAKER_BPS + X.PEG_BPS) / 1e4
    assert res.cost.sum() == pytest.approx(entry_cost + stop_cost + re_entry)


def test_funding_sign_long_pays_positive_rate():
    n = 24 * 14
    settle = T0 + 8 * H + 24 * H          # day 1 08:00 settlement = close of the 07:00 bar
    p = _panel({"BTCUSDT": np.full(n, 100.0), "AAA": np.full(n, 10.0)},
               fund={"BTCUSDT": (np.array([settle]), np.array([0.001])), "AAA": (np.zeros(0, np.int64), np.zeros(0))})
    j = p.syms.index("BTCUSDT")
    w = np.zeros(2)
    w[j] = 1.0
    res = X.simulate(p, [(0, w, np.full(2, np.nan), _tiers(2))])
    assert res.funding.sum() == pytest.approx(1.0 * 0.001)
    w[j] = -1.0
    res = X.simulate(p, [(0, w, np.full(2, np.nan), _tiers(2))])
    assert res.funding.sum() == pytest.approx(-1.0 * 0.001)


def test_live_sizing_two_usd_worst_case():
    k = 12
    sg = X.Signals(r=100, elig=np.ones(k, bool), lv={30: np.arange(k) + 1.0, 60: np.arange(k) + 1.0, 90: np.arange(k) + 1.0},
                   s8=np.arange(k) / k, s6=np.arange(k) / k, beta=np.linspace(0.6, 1.8, k), sigw=np.full(k, 0.15), medturn=np.full(k, 5e8))

    class P:
        K = k
        syms = [f"S{i}" for i in range(k)]

    plan, meta = X.plan_live(P, [sg], X.Cell("LV60", 1 / 3, 3.0))
    _, w, d, tiers = plan[0]
    assert (w != 0).sum() == 2
    for j in np.where(w != 0)[0]:
        worst = abs(w[j]) * (d[j] + (X.MAKER_BPS + X.PEG_BPS + X.TAKER_BPS + tiers[0, j] + tiers[1, j]) / 1e4)
        assert worst <= 2.0 + 1e-9
        assert d[j] <= 0.095 + 1e-12
    lo, hi = np.where(w > 0)[0][0], np.where(w < 0)[0][0]
    assert abs(w[lo] * sg.beta[lo] + w[hi] * sg.beta[hi]) < 1e-9


def test_trisk_cap_rule():
    assert T.cap_allows(0, 0.9, 3.0)                 # the first position is always allowed (variance 1)
    assert T.cap_allows(1, 0.4, 3.0)                 # 2 x 1.4 = 2.8
    assert not T.cap_allows(1, 0.6, 3.0)             # 2 x 1.6 = 3.2
    assert T.cap_allows(2, 0.0, 3.0)                 # 3 independent bets
    assert not T.cap_allows(2, 0.1, 3.0)             # 3 x 1.2


def test_trisk_vol_target_multiplier_causal():
    x = np.r_[np.full(100, 1.0), np.full(100, 4.0)] * np.tile([1, -1], 100)
    k = T.vol_multiplier(x, hl=10.0, cap=2.0)
    assert np.isnan(k[0]) or k[0] == 1.0
    assert k[150] < k[90]                              # higher recent vol -> smaller multiplier
    assert np.nanmax(k) <= 2.0 + 1e-12 and np.nanmin(k) >= 0.25 - 1e-12
    k2 = T.vol_multiplier(np.r_[x[:120], np.full(80, 100.0)], hl=10.0, cap=2.0)
    assert np.allclose(k[:121], k2[:121])              # day t uses days < t only
