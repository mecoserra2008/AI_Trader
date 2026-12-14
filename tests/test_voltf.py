"""VOLTF tests: point-in-time window sums, no-lookahead fits, Rust walker parity with trend_spec.walk, statistics."""

from __future__ import annotations

import json
import math
import subprocess

import numpy as np
import pytest

from ai_trader.research import voltf_data as V
from ai_trader.research import voltf_eval as E
from ai_trader.research import voltf_rules as R
from ai_trader.research import voltf_vol as VV


def test_refuse_spy():
    with pytest.raises(ValueError):
        V.refuse_spy(["BTCUSDT", "SPYUSDT"])
    assert "SPYUSDT" not in V.UNIVERSE_T and len(V.UNIVERSE_L) == 23


def test_grid_window_sums_are_point_in_time():
    c = np.exp(np.cumsum(np.r_[0.0, np.full(99, 0.01)]))
    g = {"open": c, "high": c, "low": c, "close": c}
    G = VV.Grid(0, 300_000, g)
    i = np.array([10, 50])
    back = G.back("rv", i, 6)
    fwd = G.fwd("rv", i, 6)
    assert np.allclose(back, 6 * 1e-4) and np.allclose(fwd, 6 * 1e-4)
    # the backward window of bar i ends at bar i; the forward one starts at i + 1: a jump at bar 51 only enters fwd
    c2 = c.copy()
    c2[51:] *= math.exp(0.1)
    G2 = VV.Grid(0, 300_000, {"open": c2, "high": c2, "low": c2, "close": c2})
    assert np.isclose(G2.back("rv", np.array([50]), 6)[0], 6e-4)
    assert G2.fwd("rv", np.array([50]), 6)[0] > 0.01
    assert G.time_ms(np.array([0]))[0] == 300_000


def test_ols_piecewise_uses_only_finished_labels():
    rng = np.random.default_rng(0)
    n = 400
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = 2 * X[:, 1] + rng.normal(scale=0.1, size=n)
    ms = np.arange(n) * 1000
    end = ms + 5000
    y_future = y.copy()
    y_future[300:] += 100.0                    # labels after the refit must not move its coefficients
    refits = [250_000]
    a = VV.fit_ols_piecewise(X, y, end, refits, [(X, ms)])[0][0]
    b = VV.fit_ols_piecewise(X, y_future, end, refits, [(X, ms)])[0][0]
    assert np.isnan(a[:250]).all()
    assert np.allclose(a[250:], b[250:])


def test_base_rate_no_lookahead():
    ms = np.arange(1000) * 10
    up = np.r_[np.zeros(500), np.ones(500)]
    p0 = E.base_rate(ms, ms + 10, up)
    assert np.nanmax(p0[:501]) == 0.0      # only labels that ended by the origin are used
    assert p0[-1] < 0.5


def test_holm_and_cpcv():
    assert E.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    X = np.random.default_rng(1).normal(size=(500, 6))
    r = E.cpcv(X, 3)
    assert r["n_paths"] == 9 and len(r["path_sr_ann"]) == 9 and len(r["picks"]) == 45


def test_t_mom_and_ewma():
    nu, sc = VV.t_mom(np.random.default_rng(2).standard_t(5, size=200_000))
    assert 4.1 <= nu < 8
    rv = np.full(100, 2.0)
    f = VV.ewma_h(rv)
    assert np.isnan(f[:29]).all() and np.allclose(f[29:], 2.0)


@pytest.mark.skipif(not R.BIN.exists(), reason="atx-voltf release binary not built")
def test_rust_walker_matches_trend_spec_walk(tmp_path):
    from ai_trader.research import stress as S
    from ai_trader.research import trend_spec as TS

    rng = np.random.default_rng(3)
    n4 = 700
    n1 = 4 * n4
    r1 = rng.standard_t(4, size=n1) * 0.008
    c1 = 100 * np.exp(np.cumsum(r1))
    o1 = np.r_[100.0, c1[:-1]]
    h1 = np.maximum(o1, c1) * np.exp(np.abs(rng.normal(scale=0.003, size=n1)))
    l1 = np.minimum(o1, c1) * np.exp(-np.abs(rng.normal(scale=0.003, size=n1)))
    ts1 = (np.arange(n1) * 3_600_000).astype(np.int64)
    close_ms = ts1[3::4] + 3_600_000
    close4 = c1[3::4]
    sigma = np.full(n4, 0.015)
    sig = np.tanh(np.convolve(rng.normal(size=n4 + 20), np.ones(20) / 4, "valid")[:n4])
    path = S.Path(ts1, o1, h1, l1, c1, 60.0)
    nanv = np.full(n4, np.nan)
    b = TS.Bars(close_ms, close4, sigma, path, nanv, nanv, nanv, nanv, np.zeros(n4, int), np.array([None] * n4, dtype=object), np.zeros(n4, bool))
    ref = [t for t in TS.walk(sig, b, TS.Spec("zoo_ew")) if t["why"] != "end"]
    stem = tmp_path / "SYN"
    R.write_arrays(stem, {"close": close4, "sigma": sigma, "p": np.full(n4, 0.6), "z_x": sig, "path_o": o1, "path_h": h1, "path_l": l1,
                          "path_c": c1, "fund_cum": np.zeros(1)}, {"close_ms": close_ms, "path_ts": ts1, "fund_ts": np.zeros(0, dtype=np.int64)},
                   {"path_bar_ms": 3_600_000})
    out = tmp_path / "t.csv"
    man = {"out": str(out), "theta": 0.3, "stop_k": 4.0, "theta_med": 0.5, "gap_aware": False, "modes": [0], "signals": ["x"],
           "symbols": [{"symbol": "SYN", "stem": str(stem)}]}
    (tmp_path / "m.json").write_text(json.dumps(man))
    subprocess.run([str(R.BIN), "spec", "--manifest", str(tmp_path / "m.json")], check=True, capture_output=True)
    import polars as pl

    rs = pl.read_csv(out).filter(pl.col("why") != 3)
    assert rs.height == len(ref) > 20
    assert np.array_equal(rs["entry_ms"].to_numpy(), np.array([t["entry_ms"] for t in ref]))
    assert np.array_equal(rs["exit_ms"].to_numpy(), np.array([t["exit_ms"] for t in ref]))
    assert np.array_equal(rs["side"].to_numpy(), np.array([t["side"] for t in ref]))
    assert np.allclose(rs["exit"].to_numpy(), np.array([t["exit"] for t in ref]))
    # R matches stress.r_net (no funding) for the reference trades
    tbl = pl.DataFrame({"kind": ["peg"] * len(ref), "why": [t["why"] for t in ref], "tier": ["liquid"] * len(ref),
                        "entry": [t["entry"] for t in ref], "stop": [t["stop"] for t in ref], "exit": [t["exit"] for t in ref],
                        "side": [t["side"] for t in ref]})
    assert np.allclose(rs["r"].to_numpy(), S.r_net(tbl, funding=False), atol=1e-9)
