"""COSTTRT unit tests (offline, synthetic): split, rank statistics, the trait rule, the bootstraps, the forecast arm, the
TW-1 window choice, the guard, and the window simulator against COSTAUD's peg_rows."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research.costaud import common as CA
from ai_trader.research.costaud import measure as M
from ai_trader.research.costtrt import common as C
from ai_trader.research.costtrt import pegwin as PW
from ai_trader.research.costtrt import stats as S


def _ms(y, m, d, h=0):
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def test_split_boundaries():
    t = [_ms(2026, 11, 30, 23), _ms(2026, 12, 1), _ms(2026, 12, 14, 23), _ms(2026, 12, 15), _ms(2026, 12, 29)]
    assert list(C.part_of(t)) == ["A", "B", "B", "B", "B"]
    assert list(C.subpart_of(t)) == ["A", "B1", "B1", "B2", "B2"]


def test_rank_rho_and_ties():
    x = np.arange(20.0)
    assert C.rank_rho(x, x**3) == pytest.approx(1.0)
    assert C.rank_rho(x, -x) == pytest.approx(-1.0)
    assert np.isnan(C.rank_rho(np.ones(20), x))
    assert np.isfinite(C.rank_rho(np.r_[np.ones(10), np.zeros(10)], x))


def test_trait_rule():
    hi = {"p_le_bar": 0.001, "p95": 0.95}
    assert C.trait_rule(0.8, hi, hi)["verdict"] == "supports"
    assert C.trait_rule(0.45, hi, hi)["verdict"] == "inconclusive"            # rho below the bar
    assert C.trait_rule(0.8, hi, {"p_le_bar": 0.15, "p95": 0.9})["verdict"] == "inconclusive"   # the day bootstrap decides
    assert C.trait_rule(0.8, hi, hi, p_adj=0.2)["verdict"] == "inconclusive"  # Holm-adjusted
    lo = {"p_le_bar": 0.9, "p95": 0.2}
    assert C.trait_rule(0.0, lo, lo)["verdict"] == "contradicts"
    assert C.trait_rule(0.0, lo, {"p_le_bar": 0.9, "p95": 0.4})["verdict"] == "inconclusive"


def test_day_bootstrap_means_one_day_is_constant():
    S_ = np.array([[2.0], [4.0]])
    N_ = np.array([[1.0], [2.0]])
    X = C.day_draws_means(S_, N_, reps=5)
    assert np.allclose(X, [[2.0, 2.0]] * 5)


def test_day_bootstrap_persistent_units_support():
    rng = np.random.default_rng(0)
    U, D = 40, 10
    trait = rng.normal(size=U) * 3
    SA = trait[:, None] + rng.normal(scale=0.3, size=(U, D))
    SB = trait[:, None] + rng.normal(scale=0.3, size=(U, D))
    N = np.ones((U, D))
    XA, XB = C.day_draws_means(SA, N, reps=200, seed=1), C.day_draws_means(SB, N, reps=200, seed=2)
    d = C.boot_summary(C.rho_draws(XA, XB))
    u = C.boot_summary(C.unit_boot(SA.mean(1), SB.mean(1), reps=500))
    assert C.trait_rule(C.rank_rho(SA.mean(1), SB.mean(1)), u, d)["verdict"] == "supports"


def test_weighted_quantile_and_day_quantile():
    v = np.sort(np.random.default_rng(2).normal(size=501))
    assert C.weighted_quantile_sorted(v, np.ones(501), 0.95) == float(np.quantile(v, 0.95, method="inverted_cdf"))
    assert np.isnan(C.weighted_quantile_sorted(v, np.zeros(501), 0.95))
    X = C.day_draws_quantile([np.array([1.0, 2.0, 3.0])], [np.array([0, 0, 0])], 1, 0.5, reps=3)
    assert np.allclose(X, 2.0)


def test_mae_arm():
    rng = np.random.default_rng(3)
    x = rng.normal(size=60) * 2
    good = C.mae_arm(x, x + rng.normal(scale=0.1, size=60), np.zeros(60), reps=500)
    assert good["pass"] and good["ratio"] < 0.2
    bad = C.mae_arm(rng.normal(size=60), rng.normal(size=60), np.zeros(60), reps=500)
    assert not bad["pass"]


def test_pegwin_choice_tw1():
    W = C.PEGWIN_W
    assert S.pegwin_choice(dict(zip(W, [4.0, 3.0, 2.0, 1.0], strict=True))) == (300, "edge_monotone_1200")
    assert S.pegwin_choice(dict(zip(W, [1.0, 2.0, 3.0, 4.0], strict=True))) == (300, "edge_monotone_100")
    assert S.pegwin_choice(dict(zip(W, [4.0, 3.0, 1.0, 2.0], strict=True))) == (600, "chosen")
    assert S.pegwin_choice(dict(zip(W, [4.0, 1.5, 2.0, 1.0], strict=True))) == (1200, "chosen")   # edge, not monotone


def test_guard_refuses_protected_paths():
    for p in (C.ROOT / "data" / "lake" / "x.parquet", C.ROOT / "config" / "x.yaml", CA.DATA / "meas" / "x.parquet"):
        with pytest.raises(PermissionError):
            C.guard(p)


def _synthetic_book(n=3000, seed=4):
    rng = np.random.default_rng(seed)
    mid = 100 * np.exp(np.cumsum(rng.normal(scale=2e-4, size=n)))
    spread = np.abs(rng.normal(3.0, 1.0, size=n))
    low = mid * (1 - np.abs(rng.normal(scale=3e-4, size=n)))
    high = mid * (1 + np.abs(rng.normal(scale=3e-4, size=n)))
    present = rng.random(n) > 0.05
    for arr in (mid, low, high, spread):
        arr[~present] = np.nan
    d = pl.DataFrame({"ms": np.arange(n, dtype=np.int64) * 3000, "mid": mid, "low": low, "high": high, "spread_bps": spread,
                      "db25": np.full(n, 5e4), "da25": np.full(n, 6e4), "span": np.full(n, 30.0), "book_cov": np.where(present, 1.0, np.nan)})
    return M.arrays(d)


def test_peg_window_equals_costaud_peg_rows_at_300():
    a = _synthetic_book()
    dec = np.arange(10, 1500, 37, dtype=np.int64)
    dec = dec[a["usable"][dec]]
    tick = np.full(len(dec), 0.01)
    q = np.full(len(dec), 100.0)
    ref = M.peg_rows(a, dec, tick, q, counts=False, fee_gap=3.5)
    got = PW.peg_window(a, dec, tick, q, 3.5, 300)
    for side in (1, -1):
        r = ref.filter(pl.col("side") == side)
        keep = np.isin(dec, r["i"].to_numpy())             # peg_rows drops decisions with coverage < 80 %
        g = got[side]
        assert np.array_equal(g["filled"][keep], r["filled"].to_numpy())
        assert np.array_equal(g["w"][keep], r["w"].to_numpy())
        assert np.allclose(g["cost"][keep], r["cost"].to_numpy(), equal_nan=True, atol=1e-12)
        assert np.all(g["cov"][~keep] < 0.8)
