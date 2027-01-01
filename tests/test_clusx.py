"""CLUSX offline tests (no data files): the fast budget cut, the one-block clause, calibration, the simulator, the
alt-beta estimator and the futures derangement distribution."""

from __future__ import annotations

import numpy as np

from ai_trader.research.clusx import common as C


def _corr(n, g, rho, rng, T=400):
    f = rng.standard_normal((T, g))
    lab = rng.integers(0, g, n)
    X = np.sqrt(rho) * f[:, lab] + np.sqrt(1 - rho) * rng.standard_normal((T, n))
    return np.corrcoef(X.T), lab


def test_cut_budget_equals_cut_matched():
    from ai_trader.research.clustr.common import cut_matched

    rng = np.random.default_rng(0)
    for trial in range(12):
        c, _ = _corr(30 + trial * 5, 4 + trial % 5, 0.3, rng)
        tgt = rng.uniform(10, 200)
        for m in ("average", "ward"):
            l1, k1 = cut_matched(c, tgt, m)
            l2, k2 = C.cut_budget(c, tgt, m)
            assert k1 == k2
            assert C.ari(l1, l2) == 1.0


def test_cut_budget_recovers_blocks():
    rng = np.random.default_rng(1)
    c, lab = _corr(60, 5, 0.5, rng, T=2000)
    l2, _ = C.cut_budget(c, C.within_pairs(lab))
    assert C.ari(l2, lab) > 0.9


def test_top_block():
    s = np.array([0.1, 0.9, np.nan, 0.5, 0.7, -0.2])
    lab, m = C.top_block(s, 3)   # C(3, 2) = 3
    assert m == 3
    assert set(np.flatnonzero(lab == 1)) == {1, 3, 4}
    assert C.within_pairs(lab) == 3
    lab, m = C.top_block(s, 100)
    assert m == 5 and lab[2] != 1          # NaN never enters


def test_calib_floor_and_quantile():
    z = np.random.default_rng(2).standard_normal(1000) * 2
    m = C.calib(z, 17)
    assert m["pass"] > 3.0 and m["contra"] > 3.0
    m0 = C.calib([], 17)
    assert abs(m0["pass"] - 1.74) < 0.01


def test_cal_stat_rule():
    st = {"D": 0.1, "se": 0.03, "df": 17, "verdict": "supports"}
    assert C.cal_stat(st, 2.0, 2.0)["verdict"] == "supports"
    assert C.cal_stat(st, 4.0, 2.0)["verdict"] == "inconclusive"
    assert C.cal_stat({**st, "D": -0.1}, 2.0, 2.0)["verdict"] == "contradicts"


def test_month_starts():
    o = C.month_starts(C.ms(2025, 1, 1), C.ms(2026, 7, 1))
    assert len(o) == 18 and o[0] == C.ms(2025, 1, 1) and o[-1] == C.ms(2026, 6, 1)


def _toy_panel(rng, T=3000, N=41):
    ts = C.ms(2025, 1, 1) + C.H1 * np.arange(T, dtype=np.int64)
    R = rng.standard_normal((T, N)) * 0.01
    R[:200, 5] = np.nan
    fin = np.isfinite(R)
    return {"symbols": ["BTCUSDT"] + [f"C{j}USDT" for j in range(1, N)], "sectors": np.array(["btc"] + ["x"] * (N - 1), dtype=object),
            "ts": ts, "R": R, "first": fin.argmax(0)}


def test_simulator_null_and_blocks():
    from ai_trader.research.clusx import core as K

    rng = np.random.default_rng(3)
    P = _toy_panel(rng)
    betas, sds = np.ones(41), np.full(41, 0.01)
    Q = K.simulate(P, betas, sds, rng, mode="null")
    assert np.isnan(Q["R"][:200, 5]).all() and np.allclose(Q["R"][:, 0], P["R"][:, 0])
    Q = K.simulate(P, betas, sds, rng, mode="persistent", delta=0.3, n_groups=4)
    E = Q["R"][:, 1:] - Q["R"][:, [0]]
    c = np.corrcoef(E[500:].T)
    g = Q["truth"][1:]
    iu, ju = np.triu_indices(40, 1)
    w = g[iu] == g[ju]
    assert c[iu, ju][w].mean() > c[iu, ju][~w].mean() + 0.1


def test_block_placebo_and_signal():
    from ai_trader.research.clusx import core as K

    rng = np.random.default_rng(4)
    P = _toy_panel(rng, T=3000, N=61)
    betas, sds = np.full(61, 0.5), np.full(61, 0.03)
    Q = K.simulate(P, betas, sds, rng, mode="persistent", delta=0.3, n_groups=6)
    o = int(Q["ts"][1000])
    b = K.block(Q, o, np.ones(61, bool), np.random.default_rng(0))
    S = b["sums"]
    d = lambda s: s[0] / s[1] - s[2] / s[3]  # noqa: E731
    assert d(S["sm"]) > d(S["rand"]) + 0.05
    assert abs(d(S["rand"])) < 0.05


def test_alt_betas_orders_loadings():
    from ai_trader.research.clusx import alt as A

    rng = np.random.default_rng(5)
    T, N = 720, 31
    btc = rng.standard_normal(T)
    f = rng.standard_normal(T)
    load = np.linspace(0, 1, N - 1)
    X = btc[:, None] + load[None, :] * f[:, None] + rng.standard_normal((T, N - 1))
    Wm = np.column_stack([btc, X])
    js = np.arange(1, N)
    ab = A.alt_betas(Wm, js, np.ones(N - 1), js)
    assert np.corrcoef(ab, load)[0, 1] > 0.9


def test_derangement_dist():
    from ai_trader.research.clusx import fut as FB

    J = np.zeros((8, 8))
    J[:, 0] = 1
    np.fill_diagonal(J, np.nan)
    d = FB.derangement_dist(J, n=2000)
    assert set(np.unique(d)) <= {0.0, 1.0}
    assert abs(d.mean() - 1.0) < 1e-9   # exactly one origin takes column 0 in every derangement
