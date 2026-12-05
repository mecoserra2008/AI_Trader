"""NNX program: scores, heads, timing helpers (H-NNX-1..20)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from ai_trader.ml import nnx as nx


def test_t_crps_matches_numerical_integral():
    from scipy.integrate import quad
    from scipy.stats import t as st

    nu, sc, y = 4.0, 1.3, 0.7
    num = quad(lambda x: (st.cdf(x / sc, nu) - (x >= y)) ** 2, -80, 80, points=[y], limit=500)[0]
    assert nx.t_crps(np.array([y]), nu, sc)[0] == pytest.approx(num, rel=1e-6)


def test_fair_crps_two_member_closed_form():
    ens = np.array([[0.0, 2.0]])
    y = np.array([0.5])
    # mean |x - y| = (0.5 + 1.5) / 2 = 1; fair spread term = |0 - 2| / 2 = 1 -> 1 - 0.5 * 1 ... Ferro: a - sum|xi-xj| / (2 m (m-1))
    assert nx.fair_crps(ens, y)[0] == pytest.approx(1.0 - (2 * 2.0) / (2 * 2 * 1))


def test_cdf_from_quantiles_interpolates_and_extrapolates():
    from scipy.stats import norm

    q = np.tile(norm.ppf(nx.TAUS)[None, :], (4, 1))
    F = nx.cdf_from_q_vec(q, np.array([0.0, norm.ppf(0.1), 10.0, -10.0]))
    assert F[0] == pytest.approx(0.5)
    assert F[1] == pytest.approx(0.1, abs=1e-9)
    assert F[2] == 0.99 and F[3] == 0.01


def test_raw_quantile_roundtrip():
    torch = nx._torch()
    q = np.sort(np.random.default_rng(0).normal(size=(5, 3, 7)), axis=-1)
    raw = nx.raw_from_quantiles(q)
    *_, q_from_raw = nx.classes()
    back = q_from_raw(torch.as_tensor(raw)).numpy()
    assert np.allclose(back, q, atol=1e-6)


def test_residual_head_starts_at_base_model():
    torch = nx._torch()
    _, _, ResHead, _ = nx.classes()
    q = np.sort(np.random.default_rng(1).normal(size=(8, 3, 7)), axis=-1)
    raw = torch.as_tensor(nx.raw_from_quantiles(q), dtype=torch.float32)
    m = ResHead(4)
    out = m(torch.randn(8, 4), raw).detach().numpy()
    assert np.allclose(out, q, atol=1e-5)


def test_qs_is_twice_mean_pinball_and_proper_on_median():
    y = np.array([0.0])
    q = np.zeros((1, 7))
    assert nx.qs(y, q)[0] == 0.0
    q2 = np.full((1, 7), 1.0)
    t = np.asarray(nx.TAUS)
    assert nx.qs(y, q2)[0] == pytest.approx(2 * np.mean((1 - t) * 1.0))


def test_nw_and_holm():
    rng = np.random.default_rng(3)
    r = nx.nw(rng.normal(0.5, 1, 400), 5)
    assert r["p_gt"] < 1e-6 and r["t"] > 5
    h = nx.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h == {"a": 0.03, "b": 0.08, "c": 0.5}


def test_asof_on_grid_never_uses_later_rows():
    from ai_trader.research.nnx_data import _asof_on_grid

    known = np.array([10, 20, 30])
    vals = np.array([1.0, 2.0, 3.0])
    got = _asof_on_grid(np.array([5, 10, 25, 30, 99]), known, vals)
    assert np.isnan(got[0]) and list(got[1:]) == [1.0, 2.0, 3.0, 3.0]


def test_quarters_and_segments():
    from ai_trader.research import nnx_study as ns

    qs = ns.quarter_starts()
    assert qs[0] == datetime(2022, 1, 1, tzinfo=UTC) and qs[-1] == datetime(2026, 10, 1, tzinfo=UTC) and len(qs) == 20
    t = np.array([ns.CUT - 2 * ns.HOUR, ns.CUT - ns.HOUR, ns.CUT])
    assert list(ns.seg_mask(t, 1, "llm_in_sample")) == [True, True, False]
    assert list(ns.seg_mask(t, 24, "llm_in_sample")) == [False, False, False]
    assert list(ns.seg_mask(t, 1, "clean_holdout")) == [False, False, True]


def test_kronos_runner_timestamps_match_pandas():
    """The runner's calc_time_stamps replacement equals the upstream pandas version (minute, hour, weekday, day, month)."""
    import importlib.util
    from pathlib import Path

    import pandas as pd

    p = Path(__file__).resolve().parents[1] / "scripts" / "nnx_kronos_runner.py"
    spec = importlib.util.spec_from_file_location("nnx_kronos_runner", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ts = pd.Series(pd.date_range("2024-02-27 21:30", periods=300, freq="37min"))
    ref = np.stack([ts.dt.minute, ts.dt.hour, ts.dt.weekday, ts.dt.day, ts.dt.month], -1).astype(np.float32)
    us_ = ts.astype("datetime64[us]").astype(np.int64).to_numpy()
    assert np.array_equal(mod._stamps(us_), ref)


def test_assemble32_matches_xs_assemble():
    """The float32 panel assembly reproduces xs_network_study.assemble (same features, presence, market block, targets)."""
    from datetime import timedelta

    import polars as pl

    from ai_trader.ml.hourly import HOURLY_FEATURES
    from ai_trader.research import xs_network_study as xsn
    from ai_trader.research.nnx_data import assemble32

    rng = np.random.default_rng(0)
    syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT"]
    rows = {}
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    for k, s in enumerate(syms):
        n = 900 - 20 * k
        ts = pl.datetime_range(t0 + timedelta(hours=20 * k), t0 + timedelta(hours=20 * k + n - 1), "1h", eager=True)
        d = {c: rng.normal(size=n) for c in HOURLY_FEATURES}
        d["s2"] = np.exp(rng.normal(-9, 0.3, n))
        d["lfac4"], d["lfac24"] = rng.normal(0, 0.1, n), rng.normal(0, 0.1, n)
        d["logc"] = np.log(100) + np.cumsum(rng.normal(0, 0.01, n))
        d["fund_raw"] = rng.normal(0, 1e-4, n)
        d["oi_raw"] = np.exp(rng.normal(10, 0.1, n))
        rows[s] = pl.DataFrame({"event_ts": ts, **d})
    a = xsn.assemble(rows, syms)
    b = assemble32(rows, syms)
    assert np.array_equal(a["present"], b["present"]) and np.array_equal(a["ts"], b["ts"])
    assert np.allclose(a["X"], b["X"], equal_nan=True, rtol=1e-4, atol=1e-5)
    assert np.allclose(a["M"], b["M"], equal_nan=True, rtol=1e-4, atol=1e-5)
    assert np.allclose(a["Rf_vol"], b["Rf_vol"], equal_nan=True, rtol=1e-4, atol=1e-6)
