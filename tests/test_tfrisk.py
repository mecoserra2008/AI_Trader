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


def test_tfsess_detects_scaled_cash_variance():
    from ai_trader.research.tfrisk import stats as ST

    rng = np.random.default_rng(2)
    n = 4000
    sig = np.full(n, 0.01)
    r = rng.normal(0, 0.01 * np.sqrt(2.0), n)            # true variance ratio 2 -> L = ln 2
    cl = np.repeat(np.arange(400), 10)
    res = ST.tfsess_rule(ST.tfsess(r, sig, cl, n_boot=300), np.log(1.2), np.log(1.5), "up")
    assert res["pass"] and abs(res["L"] - np.log(2.0)) < 0.1
    r0 = rng.normal(0, 0.01, n)
    res0 = ST.tfsess_rule(ST.tfsess(r0, sig, cl, n_boot=300), np.log(1.2), np.log(1.5), "up")
    assert not res0["pass"] and res0["fail"]


def test_corr_pair_cash_subset_and_min_obs():
    from ai_trader.research.tfrisk import stats as ST

    rng = np.random.default_rng(3)
    n = 800
    ts = np.arange(n, dtype=np.int64) * C.H1
    b = rng.normal(0, 0.01, n)
    a = 0.9 * b + rng.normal(0, 0.004, n)
    cash = (np.arange(n) % 4 == 0)
    ca, cb = 100 * np.exp(np.cumsum(a)), 100 * np.exp(np.cumsum(b))
    rl, rc, k, kc = ST.corr_pair(ts, ca, cb, cash, int(ts[-1]) + C.H1, 720 * C.H1)
    assert k == 719 and rl > 0.9 and rc is not None and kc >= 60
    rl2, _, _, _ = ST.corr_pair(ts[:200], ca[:200], cb[:200], cash[:200], int(ts[199]) + C.H1, 720 * C.H1)
    assert rl2 is None


def test_mh_rate_ratio_recovers_two():
    from ai_trader.research.tfrisk import stats as ST

    rng = np.random.default_rng(4)
    n = 200_000
    strata = rng.integers(0, 20, n)
    el = rng.random(n) < 0.15
    base = 0.002 * (1 + strata / 10)
    y = rng.random(n) < base * np.where(el, 2.0, 1.0)
    mh, se = ST.mh_rr(y, el, strata)
    assert abs(np.log(mh) - np.log(2.0)) < 3 * se
    cl = rng.integers(0, 500, n)
    r = ST.d3_rule(y, el, strata, cl, n_boot=200)
    assert r["fail"] and not r["pass"]


def test_two_part_and_holm():
    from ai_trader.research.tfrisk import stats as ST

    assert ST.two_part(True, False, True, False) == ("supports", "supports", "supports")
    assert ST.two_part(True, False, False, True) == ("supports", "contradicts", "contradicts")
    assert ST.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    h = ST.holm({"a": 0.01, "b": 0.04})
    assert abs(h["a"] - 0.02) < 1e-12 and abs(h["b"] - 0.04) < 1e-12


def test_later_refuses_before_read_date():
    import pytest

    from ai_trader.research.tfrisk import later

    with pytest.raises(SystemExit):
        later.run(now_ms=C.ms(2027, 3, 1, 12))


def test_rb1_refuses_without_premise(monkeypatch, tmp_path):
    import pytest

    from ai_trader.research.tfrisk import run as R

    monkeypatch.setattr(C, "OUT", tmp_path / "data" / "research" / "tfrisk")
    with pytest.raises(SystemExit):
        R.rb1()
