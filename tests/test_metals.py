"""METALS (registered 2c6351b): offline unit tests of the pure helpers (no data files)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.metals import book as BK
from ai_trader.research.metals import common as C
from ai_trader.research.metals import payer as PY
from ai_trader.research.metals import sleeve as SL


def test_gate_uses_past_only_and_min_rows():
    idx = pd.bdate_range("2004-01-01", "2012-12-31")
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.002, 0.01, len(idx)), index=idx)
    g = C.gate(r, range(2005, 2013))
    assert g[2005] is False                       # < 504 rows of history before 2005
    assert all(g[y] for y in range(2007, 2013))   # strong positive drift
    r2 = r.copy()
    r2.loc["2012-01-01":] = -0.05                 # a crash inside 2012 cannot switch 2012 off (decided on 31 Dec 2011)
    assert C.gate(r2, range(2012, 2013))[2012] is True
    assert C.gate(-r, range(2008, 2013)) == {y: False for y in range(2008, 2013)}


def test_gate_mask_and_calendar():
    idx = pd.bdate_range("2020-01-01", "2020-01-31")
    x = pd.Series(0.0, index=idx)
    x.iloc[3:] = 0.01
    cal = C.to_calendar(x)
    assert cal.index[0] == idx[3] and (cal.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    assert cal.loc["2020-01-11"] == 0.0           # Saturday 0-filled
    m = C.gate_mask(pd.date_range("2020-12-30", "2021-01-02"), {2021: True})
    assert m.tolist() == [0.0, 0.0, 1.0, 1.0]


def test_kstar_and_bh():
    assert C.kstar((0, 1, 2, 4), (0.4, 0.3, 0.1, -0.1)) == pytest.approx(3.0)
    assert C.kstar((0, 1, 2), (0.4, 0.3, 0.2)) is None
    assert C.kstar((0, 1), (-0.1, -0.2)) == 0.0
    out = C.bh({"a": 0.01, "b": 0.04, "c": 0.5})
    assert out["a"]["reject"] and out["b"]["reject"] and not out["c"]["reject"]
    assert out["b"]["p_bh"] == pytest.approx(0.06)


def test_nw_t_lag_matches_iid_t():
    rng = np.random.default_rng(1)
    x = rng.normal(0.1, 1, 5000)
    t, p = C.nw_t_lag(x, 0)
    assert t == pytest.approx(x.mean() / (x.std() / np.sqrt(len(x))), rel=1e-9)
    assert 0 <= p <= 1


def test_shift_signal_is_a_permutation_within_span():
    rng = np.random.default_rng(2)
    sig = np.full((2000, 3), np.nan)
    sig[100:1900, 0] = np.arange(1800, dtype=float)
    sig[600:2000, 1] = rng.normal(size=1400)
    sig[:, 2] = np.nan
    out = SL.shift_signal(sig, np.random.default_rng(3))
    for k in range(3):
        assert np.array_equal(np.isfinite(out[:, k]), np.isfinite(sig[:, k]))
        assert np.allclose(np.sort(out[np.isfinite(out[:, k]), k]), np.sort(sig[np.isfinite(sig[:, k]), k]))
    assert not np.allclose(out[100:1900, 0], sig[100:1900, 0])
    rs = SL.random_sign(np.ones((130, 2)), np.random.default_rng(4), block=63)
    assert set(np.unique(rs)) <= {-1.0, 1.0} and (rs[:63, 0] == rs[0, 0]).all()


def _synthetic_V():
    from ai_trader.research.bookv1 import spec as SP

    idx = pd.date_range("2020-01-01", periods=500, freq="D")
    rng = np.random.default_rng(5)
    cols = list(SP.WS16) + [SP.TRB, SP.FUT, SP.CARRY]
    W = pd.DataFrame(rng.normal(0.0005, 0.01, (len(idx), len(cols))), index=idx, columns=cols)
    return W, W.copy()


def test_compose_book_base_equals_frozen_v1c_and_a3_equals_a4_without_cap():
    from ai_trader.research.bookv1 import spec as SP

    W, V = _synthetic_V()
    cl = SP.clusters("v1")
    frozen = SP.compose(V, cl, crypto_cap=SP.CRYPTO_CAP, notional=("CARRY",), raw=W)
    mine = BK.compose_book(V, W, cl)
    assert np.allclose(mine["v1c"], frozen["book"] - frozen["contrib_CARRY"], atol=1e-15)
    V2, W2 = V.copy(), W.copy()
    V2["METALS"] = W2["METALS"] = np.random.default_rng(6).normal(0, 0.01, len(V))
    a4 = BK.compose_book(V2, W2, {**cl, "METALS": {"METALS": 1.0}}, crypto_cap=False)["v1c"]
    a3 = BK.compose_book(V2, W2, {k: w for k, w in cl.items() if k != "CARRY"} | {"METALS": {"METALS": 1.0}}, notional=(), crypto_cap=False)["v1c"]
    assert np.allclose(a4.iloc[120:], a3.iloc[120:], atol=1e-12)   # K cancels through M once no cap binds (after warm-up)


def test_verdict_es_and_strict():
    lo = {"diff": -0.001, "p_ge0": 0.05, "p_le0": 0.95}
    hi = {"diff": 0.001, "p_ge0": 0.95, "p_le0": 0.05}
    assert BK.verdict_es(lo, lo)["verdict"] == "supports"
    assert BK.verdict_es(hi, hi)["verdict"] == "contradicts"
    assert BK.verdict_es(lo, hi)["verdict"] == "inconclusive"
    assert BK.strict({"diff": 0.1, "p_le0": 0.01}, {"diff": 0.1, "p_le0": 0.2}) == "not supported"


def test_dsr_monotone_in_trials():
    rng = np.random.default_rng(7)
    x = rng.normal(0.0005, 0.01, 3000)
    a = BK.dsr(x, [0.1, 0.3, 0.5], 10, 252)["dsr"]
    b = BK.dsr(x, [0.1, 0.3, 0.5], 1000, 252)["dsr"]
    assert 0 <= b < a <= 1


def test_clustered_ols_and_payer_verdict():
    rng = np.random.default_rng(8)
    n = 2000
    x = rng.choice([0.0, 1.0], n)
    y = 0.3 * x + rng.normal(0, 1, n)
    g = np.repeat(np.arange(n // 4), 4)
    o = PY.clustered_ols(y, x, g)
    assert o["b"] > 0 and o["p_pos"] < 0.01 and o["clusters"] == n // 4
    assert PY.verdict(o, {"b": 0.1})["verdict"] == "supports"
    assert PY.verdict(o, {"b": -0.1})["verdict"] == "inconclusive"


def test_ewma_sigma_is_lagged():
    r = pd.Series(np.r_[np.full(30, 0.01), [0.5], np.full(5, 0.01)])
    s = PY.ewma_sigma(r)
    assert np.isfinite(s.iloc[30])
    assert s.iloc[30] < 0.02 and s.iloc[31] > 0.1                     # the shock enters one step later
