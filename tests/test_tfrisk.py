"""TFRISK offline tests (no lake, no network)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.tfrisk import common as C
from ai_trader.research.tfrisk import dchecks as D


def test_robust_bc_equals_vol_models():
    from ai_trader.features.vol_models import VolModel, run

    rng = np.random.default_rng(1)
    r = rng.standard_t(3, 600) * 0.01
    a = D.robust_bc(r)
    b = run(r, np.zeros(600, bool), VolModel(bias_correct=True, use_weekend=False))["v_next"]
    assert np.allclose(a[30:], b[30:], rtol=1e-12)
    assert np.isnan(a[:30]).all()


def test_session_of_classes():
    t = [C.ms(2026, 12, 15, 15), C.ms(2026, 12, 15, 12), C.ms(2026, 12, 19, 12), C.ms(2026, 12, 25, 16), C.ms(2026, 4, 3, 15),
         C.ms(2026, 12, 24, 19), C.ms(2026, 12, 15, 3)]
    assert C.session_of(t).tolist() == ["us_cash", "extended", "weekend", "closed_weekday", "closed_weekday", "extended", "closed_weekday"]


def test_path_of():
    assert D.path_of({"symbol": "X", "gates": {"jump_symbol": "BTCUSDT", "jump": {"source": "own"}}}) == "raw_fallback"
    assert D.path_of({"symbol": "X", "gates": {"jump_symbol": "X", "jump": {"source": "proxy:BTCUSDT+own_liq"}}}) == "proxy"
    assert D.path_of({"symbol": "X", "gates": {"jump_symbol": "X", "jump": {"source": "own"}}}) == "own"
    assert D.path_of({"symbol": "X"}) == "none"


def test_pattern_floor_changes_small_flush():
    row = {"players": {"liq_4h_24h_usd": {"long_4h_usd": 0, "short_4h_usd": 0, "long_24h_usd": 3000, "short_24h_usd": 100},
                       "funding": {"status": "none"}, "oi": {"status": "none"}, "dvol": {"status": "no index"}}, "regime": None}
    assert D.pattern_of(row).startswith("long flush")
    assert "long flush" not in D.pattern_of(row, floor=5000.0)


def test_guard_refuses_outside(tmp_path):
    import pytest

    with pytest.raises(SystemExit):
        C.guard(tmp_path / "x.json")
