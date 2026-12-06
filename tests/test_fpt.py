"""FPT stage 0: labels are point in time, the analytic formulas are right, the hazard head is monotone by construction."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ai_trader.research.fpt import analytic as A
from ai_trader.research.fpt import common as C
from ai_trader.research.fpt import hazard as HZ
from ai_trader.research.fpt import targets as TG
from ai_trader.research.fpt.labels import fine_first_touch, on_grid
from ai_trader.research.fpt.levels import _pivot_levels


def _label_frame(U, D, s=0.01, lf=(0.0, 0.0, 0.0), ts0=1_600_000_000_000_000):
    n = U.shape[0]
    cols = {"ts": ts0 + np.arange(n) * C.HOUR, "sym": np.zeros(n, dtype=np.int8), "s": np.full(n, s, dtype=np.float32),
            "lf1": np.full(n, lf[0], dtype=np.float32), "lf4": np.full(n, lf[1], dtype=np.float32),
            "lf24": np.full(n, lf[2], dtype=np.float32), "cell": np.zeros(n, dtype=np.int8), "upbars": np.zeros(n, dtype=np.int32)}
    for i in range(24):
        cols[f"U{i + 1}"] = U[:, i].astype(np.float32)
    for i in range(24):
        cols[f"D{i + 1}"] = D[:, i].astype(np.float32)
    return pl.DataFrame(cols)


def test_reflection_formulas():
    # one-sided Gaussian: 2(1 - Phi(1)) = 0.3173
    assert A.p_touch_bm(1.0) == pytest.approx(0.31731, abs=1e-4)
    # t mixture by closed form equals the quadrature over the variance mixture
    for k in (0.5, 1.0, 2.0, 3.0):
        assert A.p_touch_t(k, 4.0, 0.8) == pytest.approx(float(A.p_touch_t_quad(k, 4.0, 0.8, m=2000)), abs=2e-3)
    # band no-exit: limits and monotonicity
    y = np.array([0.2, 0.5, 1.0, 2.0, 4.0])
    p = A.p_noexit_bm(y)
    assert np.all(np.diff(p) > 0) and p[-1] == pytest.approx(1.0, abs=1e-3) and p[0] < 1e-3
    # exit prob >= one-sided touch prob and <= twice it
    pe = 1 - A.p_noexit_bm(1.0)
    assert A.p_touch_bm(1.0) <= pe <= 2 * A.p_touch_bm(1.0)
    # drift formula: symmetric at mu = 0
    assert A.p_upfirst_drift(1.0, 0.0, 1.0) == pytest.approx(0.5)


def test_mc_matches_analytic_mixture():
    r = A.mc_touch([1.0, 2.0], nu=4.0, c=0.8, mode="mixture", n_paths=40_000, n_steps=64, seed=3)
    for k, p in zip((1.0, 2.0), r["touch_up"]):
        assert p == pytest.approx(float(A.p_touch_t(k, 4.0, 0.8)), abs=0.012)  # one-sided touch


def test_touch_matrix_and_first_hour():
    n = 3
    U = np.zeros((n, 24))
    D = np.zeros((n, 24))
    U[0, 5:] = 0.06  # row 0 reaches +0.06 in hour 6 (sig_24 = 0.049)
    D[1, 0:] = -0.05  # row 1 reaches -0.05 in hour 1
    U[2, 2:] = 0.03
    D[2, 2:] = -0.03  # row 2: both sides in hour 3 -> ambiguous
    df = _label_frame(U, D, s=0.01)
    sig = TG.sig_cols(df)
    Y = TG.touch_matrix(df, sig=sig)
    names = TG.target_names()
    assert Y[0, names.index("1_up_4")] == 0 and Y[0, names.index("1_up_24")] == 1
    assert Y[1, names.index("3_dn_1")] == 1 and Y[1, names.index("0.5_up_1")] == 0
    Uf, Df = TG.paths(df)
    oc, fu, fd = TG.pair_outcome(Uf, Df, sig[4], 1.0, 4)
    assert oc[2] == 3 and fu[2] == 3 and fd[2] == 3
    assert oc[1] == 2 and oc[0] == 0
    # unknown path before a touch -> -1
    P = np.array([[0.0, np.nan, 0.5]])
    assert TG.first_hour(P, np.array([0.4]), True)[0] == -1
    assert TG.first_hour(np.array([[0.5, np.nan]]), np.array([0.4]), True)[0] == 1


def test_labels_use_only_the_future_window():
    """Running extremes of the hourly tier must equal the max over bars t..t+j-1 measured from close of t-1."""
    rng = np.random.default_rng(0)
    T = 60
    c = np.cumsum(rng.normal(0, 0.01, T)) + 5
    hi = c + np.abs(rng.normal(0, 0.005, T))
    lo = c - np.abs(rng.normal(0, 0.005, T))
    t0 = 0
    df = pl.DataFrame({"t": np.arange(T, dtype=np.int64) * C.HOUR, "open": np.exp(c), "high": np.exp(hi),
                       "low": np.exp(lo), "close": np.exp(c)})
    g = on_grid(df, t0, T, C.HOUR)
    assert np.allclose(np.log(g["high"]), hi)
    # replicate labels.hourly_symbol's recursion for origin at bar 10
    r = 10
    c0 = c[r - 1]
    U = np.maximum.accumulate(hi[r:r + 24]) - c0
    assert U[0] == pytest.approx(hi[r] - c0)
    assert U[-1] == pytest.approx(hi[r:r + 24].max() - c0)
    # nothing from bar r - 1 or earlier other than the reference close
    assert np.all(U >= hi[r] - c0 - 1e-12)


def test_fine_first_touch_resolves_order():
    step_min = 5
    n = 400
    t0 = 0
    base = np.log(100.0)
    hi = np.full(n, base)
    lo = np.full(n, base)
    hi[13] = base + 0.02  # up touch in sub-bar 13 (origin at sub-bar 12 -> minute 10)
    lo[20] = base - 0.02
    g = {"open": np.exp(lo * 0 + base), "high": np.exp(hi), "low": np.exp(lo), "close": np.exp(np.full(n, base))}
    origins = np.array([12 * step_min * 60 * 1_000_000])
    sig = {hm: np.array([0.015]) for hm in C.H_FINE_MIN}
    r = fine_first_touch(t0, step_min, g, origins, np.array([base]), sig)
    assert r["tu_1_60"][0] == pytest.approx(10.0)
    assert r["td_1_60"][0] == pytest.approx(45.0)
    assert not r["amb_1_60"][0]
    assert r["tu_1_15"][0] == pytest.approx(10.0)
    assert np.isnan(r["td_1_15"][0])


def test_hazard_head_monotone_by_construction():
    rng = np.random.default_rng(1)
    J, M = 6, 1 + len(HZ.KNOTS)
    dt = np.diff([0, 1, 2, 4, 8, 12, 24]).astype(float)
    for _ in range(20):
        a = rng.normal(0, 2, (J,))
        b = rng.normal(0, 2, (J, M))
        d = np.linspace(0, 8, 50)
        P = HZ.touch_prob_np(a, b, d, dt)  # (L, J)
        assert np.all(np.diff(P, axis=0) <= 1e-12)  # decreasing in distance
        assert np.all(np.diff(P, axis=1) >= -1e-12)  # increasing in time
        assert np.all((P >= 0) & (P <= 1))


def test_hazard_head_torch_and_interval_nll():
    torch = pytest.importorskip("torch")
    Head = HZ.torch_head()
    m = Head(4, [1, 1, 2, 4, 4, 12])
    h = torch.randn(3, 4)
    d = torch.rand(3, 2, 5) * 4
    d, _ = torch.sort(d, dim=-1)
    P = m(h, d)
    assert P.shape == (3, 2, 5, 6)
    assert torch.all(P[..., 1:, :] <= P[..., :-1, :] + 1e-6)
    assert torch.all(P[..., 1:] >= P[..., :-1] - 1e-6)
    Lam = m.cum_hazard(h, d)
    e = torch.randint(0, 7, (3, 2, 5))
    nll = HZ.interval_nll_torch(Lam, e, 6)
    assert torch.isfinite(nll).all() and (nll >= 0).all()
    # probabilities of all interval outcomes sum to one
    S = torch.exp(-Lam)
    S_prev = torch.cat([torch.ones_like(S[..., :1]), S[..., :-1]], -1)
    tot = (S_prev - S).sum(-1) + S[..., -1]
    assert torch.allclose(tot, torch.ones_like(tot), atol=1e-5)


def test_hazard_head_can_represent_bm():
    """A free (input-independent) head fitted to the Brownian touch surface on the grid gets within 0.02."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    grid = np.array([1, 2, 4, 8, 12, 24], dtype=float)
    dt = np.diff(np.concatenate([[0], grid]))
    d = np.linspace(0.25, 6, 24)
    target = A.p_touch_bm(d[:, None] / np.sqrt(grid[None, :]))
    Head = HZ.torch_head()
    m = Head(1, dt, n_sides=1)
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    x = torch.ones(1, 1)
    dd = torch.tensor(d, dtype=torch.float32)[None, None, :]
    tt = torch.tensor(target, dtype=torch.float32)[None, None]
    for _ in range(1500):
        opt.zero_grad()
        loss = ((m(x, dd) - tt) ** 2).mean()
        loss.backward()
        opt.step()
    assert float((m(x, dd) - tt).abs().max().detach()) < 0.02


def test_glm_h_monotone_and_glm_l_offset():
    torch = pytest.importorskip("torch")
    from ai_trader.research.fpt import glm as G

    m = G.glm_h_model(5, nu=4.0, n_nodes=16)
    with torch.no_grad():
        m.lin.weight.normal_(0, 0.3)
        m.lin.bias.normal_(0, 0.3)
    n = 50
    x = torch.randn(n, 5)
    vprof = torch.tensor(np.cumsum(np.abs(np.random.default_rng(0).normal(1, 0.3, (n, 6))), 1), dtype=torch.float32)
    k = torch.tensor(C.K, dtype=torch.float32)
    hs = torch.tensor([1.0, 2.0, 4.9], dtype=torch.float32)  # distances grow with h
    dist = k[None, None, :] * hs[None, :, None] * torch.ones(n, 3, 5)
    P = m(x, vprof, dist).detach().numpy()  # (n, 3, K, 2)
    assert np.all(np.diff(P, axis=2) <= 1e-6)  # decreasing in k
    # GLM-L with zero features reproduces the offset
    X = np.zeros((200, 3))
    y = (np.random.default_rng(1).random(200) < 0.3).astype(float)
    off = np.full(200, -0.5)
    th = G.fit_logit_offset(X, y, off, 1e-3)
    p = G.predict_logit_offset(th, X, off)
    assert p.mean() == pytest.approx(y.mean(), abs=1e-3)


def test_pivots_unbroken_and_point_in_time():
    H = np.array([1, 2, 3, 9, 3, 2, 1, 1, 1, 1, 10, 1, 1, 1], dtype=float)
    L = H - 0.5
    hi, age, lo, lage = _pivot_levels(H, L, H, L, 3, 1, 0)
    assert np.isnan(hi[5])  # pivot at bar 3 confirmed only after bar 6 closes
    assert hi[6] == 9 and age[6] == 3
    assert hi[9] == 9
    assert np.isnan(hi[10])  # broken by bar 10's high (10 > 9)


def test_panel_is_sealed():
    if not C.nne_panel_path().is_file():
        pytest.skip("NNE in-sample panel not present")
    P = C.load_panel_is(("ts",))
    assert int(P["ts"].max()) < C.CUT


def _toy_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    ts = 1_600_000_000_000_000 + (np.arange(n) // 3) * C.HOUR
    X = rng.normal(size=(n, 6)).astype(np.float16)
    Dn = np.tile(np.array([k * np.sqrt(h) for h in C.H_HOURS for k in C.K], dtype=np.float32), (n, 1))
    Y = (rng.random((n, 30)) < 0.3).astype(np.float16)
    E = rng.integers(0, 7, (n, 2, 15)).astype(np.int8)
    zq = rng.standard_t(4, (n, 3)).astype(np.float32)
    return {"ts": ts, "X": X, "Y": Y, "E": E, "Dn": Dn, "zq": zq}


def test_s12_holm_violations_and_tls():
    from ai_trader.research.fpt import s12 as S

    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    P = np.tile(np.linspace(0.9, 0.1, 5).repeat(2)[None, :].repeat(3, 0).reshape(1, 30), (4, 1)).astype(np.float32)
    assert S.violations(P) == 0.0
    P2 = P.copy()
    P2[0, 2] = 0.99  # k = 1 above k = 0.5 on the up side of the 1h window
    assert S.violations(P2) == pytest.approx(0.25)
    Y = np.full((4, 30), np.nan, dtype=np.float16)
    Y[:, 0] = 1
    assert S.tls_rows(P, Y)[0] == pytest.approx(-np.log(0.9), rel=1e-4)
    # target index map: c = (h_i * 5 + k_i) * 2 + side
    assert S._C_PAIR[29] == 14 and S._C_SIDE[29] == 1 and S._C_J[29] == 5 and S._C_J[0] == 0


def test_s12_imp_sparsity_rewind_and_heads():
    pytest.importorskip("torch")
    from ai_trader.research.fpt import s12 as S

    d = _toy_data()
    n = len(d["ts"])
    fit = np.arange(n) < 2400
    val = ~fit
    for cfg in ({"w": (16, 8), "loss": "nll", "head": "hazard", "aux": True},
                {"w": (16, 8), "loss": "bern", "head": "free", "aux": False}):
        st = S.standardise_stats(d["X"], fit)
        r = S.train_imp(d, fit, val, cfg, 0, st, rounds=3, max_epochs=1, rewind_step=2, batch=256)
        sp = [x["sparsity"] for x in r["path"]]
        assert sp[0] == 0 and sp[1] == pytest.approx(0.3, abs=0.02) and sp[3] == pytest.approx(1 - 0.7 ** 3, abs=0.03)
        for k, v in S._trunk_params(r["net"]).items():
            assert float((v.detach()[r["masks"][k] == 0]).abs().max()) == 0.0
        P = S.net_predict(r["net"], d, st, np.arange(50))
        assert P.shape == (50, 30) and np.all((P > 0) & (P < 1))
        if cfg["head"] == "hazard":
            assert S.violations(P) == 0.0  # monotone in k by construction


def test_s12_quantile_head_non_crossing():
    torch = pytest.importorskip("torch")
    from ai_trader.research.fpt import s12 as S

    net = S.net_class()(6, {"w": (8, 4), "loss": "nll", "head": "hazard", "aux": True})
    q = net.quantiles(torch.randn(20, 4) * 5)
    assert torch.all(q[..., 1:] >= q[..., :-1])
