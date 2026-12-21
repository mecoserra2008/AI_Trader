"""RELX-R2b pure helpers (data builder and inference engine)."""

import numpy as np

from ai_trader.research import relx_r2b_data as B


def test_daily_median_prev_is_causal():
    Q = np.arange(40 * 4, dtype=float).reshape(40, 4)
    m = B.daily_median_prev(Q, w=30, need=20)
    assert np.isnan(m[:20]).all()
    assert m[30] == np.median(Q[0:30])
    Q2 = Q.copy()
    Q2[30:] = 1e9                                   # future values never enter
    assert B.daily_median_prev(Q2, 30, 20)[30] == m[30]
    med, mad = B.daily_med_mad_prev(Q, 30, 20)
    v = Q[5:35].ravel()
    assert med[35] == np.median(v) and mad[35] == np.median(np.abs(v - np.median(v)))


def test_flow_S_zero_volume_and_missing():
    qv = np.array([10.0, 0.0, np.nan, 10.0])
    buy = np.array([10.0, 0.0, 1.0, 0.0])
    M = np.array([5.0, 5.0, 5.0, np.nan])
    s = B.flow_S(qv, buy, M)
    assert s[0] == 2.0 and s[1] == 0.0 and np.isnan(s[2]) and np.isnan(s[3])


def test_rcs_linear_tails_and_derivative():
    k = np.array([-2.0, -0.5, 0.5, 2.0])
    x = np.array([3.0, 4.0, 5.0, -5.0, -4.0, -3.0])
    b = B.rcs_basis(x, k)
    assert np.allclose(np.diff(b[:3], 2, axis=0), 0, atol=1e-9)        # linear beyond the last knot
    assert np.allclose(b[3:], 0, atol=1e-12)                            # zero below the first knot
    for x0 in (-1.0, 0.1, 1.3):
        h = 1e-5
        num = (B.rcs_basis(np.array([x0 + h]), k) - B.rcs_basis(np.array([x0 - h]), k))[0] / (2 * h)
        assert np.allclose(num, B.rcs_deriv(x0, k), atol=1e-6)


def test_kalman_recovers_constant_slope():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20000)
    y = 0.3 * x + rng.standard_normal(20000)
    x[::50] = 0.0                                   # skipped steps
    lam, ll = B.kalman_rw(y, x, 1e-7, 1.0, chunk=3000)
    assert abs(lam[-1] - 0.3) < 0.05 and np.isfinite(ll)


def test_vpin_balanced_and_one_sided():
    n = 5000
    qv = np.full(n, 10.0)
    V = np.full(n, 20.0)
    ends = np.array([n - 1])
    assert abs(B.vpin_at(qv, qv * 0.5, V, ends, nb=50)[0]) < 1e-9
    assert abs(B.vpin_at(qv, qv, V, ends, nb=50)[0] - 1.0) < 1e-9
    assert np.isnan(B.vpin_at(qv[:50], qv[:50], V[:50], np.array([49]), nb=50)[0])


def test_cp_days_matches_direct():
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((6 * 10, 3))
    ok = rng.random(60) > 0.3
    Z[5, 1] = np.nan
    ok[5] = False
    cp = B.cp_days(Z, ok, 10, chunk_days=4)
    for d in range(6):
        sl = slice(10 * d, 10 * d + 10)
        z = Z[sl][ok[sl]]
        assert np.allclose(cp[d], z.T @ z)


def test_cp_days_offset_and_blocks():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((30, 2)).astype(np.float32)
    Y = rng.standard_normal((30, 1))
    ok = np.ones(30, bool)
    ok[0] = False
    cp = B.cp_days([X, Y], ok, 10, chunk_days=2, off=1)
    assert cp.shape == (3, 3, 3)
    Z = np.column_stack([X.astype(float), Y])
    assert np.allclose(cp[0], Z[1:11].T @ Z[1:11])
    assert np.allclose(cp[2], Z[21:30].T @ Z[21:30])           # last day: 9 rows, the 10th is past the end


def test_cp_engine_matches_direct_two_way_ols():
    from ai_trader.research import relx_r2a_stats as S
    from ai_trader.research import relx_r2b_cp as C

    rng = np.random.default_rng(3)
    nsym, nday, per = 4, 30, 12
    rows = []
    for s in range(nsym):
        for d in range(nday):
            x = rng.standard_normal(per)
            e = rng.standard_normal(per) + 0.5 * rng.standard_normal()      # day-level shock
            rows.append((s, d, np.column_stack([np.ones(per), x, 0.2 * x + e])))
    cps = C.CPSet.__new__(C.CPSet)
    cps.cp = np.stack([z.T @ z for _, _, z in rows]).astype(np.float32)
    cps.sid = np.array([s for s, _, _ in rows])
    cps.day = np.array([d for _, d, _ in rows])
    cps.names = [str(i) for i in range(nsym)]
    m = np.ones(len(rows), bool)
    f = C.fit2w(cps, m, [0, 1], 2)
    Z = np.concatenate([z for _, _, z in rows])
    g = np.repeat(cps.sid, per)
    t = np.repeat(cps.day, per)
    r = S.ols_cluster(Z[:, 2], Z[:, :2], g * 1000 + t, None)          # cluster = sym-day cell
    assert np.allclose(f["b"], r["beta"], atol=1e-5)
    # SSE identity
    ud, D = C.daily_totals(cps, m, [0, 1, 2])
    sse, n = C.sse_daily(D, f["b"])
    e = Z[:, 2] - Z[:, :2] @ f["b"]
    assert np.isclose(sse.sum(), e @ e, rtol=1e-4) and n.sum() == len(e)


def test_hansen_sup_wald_runs_and_null_is_not_rejected():
    from ai_trader.research import relx_r2b_cp as C

    rng = np.random.default_rng(4)
    nd, per = 200, 20
    D = np.zeros((nd, 5, 5))
    for d in range(nd):
        x = rng.standard_normal(per)
        y = 0.1 * x + rng.standard_normal(per)
        Z = np.column_stack([np.ones(per), x, x * (x > 1), x * (x > 1.5), y])
        D[d] = Z.T @ Z
    r = C.hansen_sup_wald(D, [0, 1], [[2], [3]], 4, 199, np.random.default_rng(5))
    assert 0 < r["p"] <= 1 and r["p"] > 0.01


def test_centred_rank_and_event_cell():
    from ai_trader.research import relx_r2b_hourly as Hh
    from ai_trader.research import relx_r2b_xs as X

    cr = X.centred_rank(np.array([3.0, 1.0, 2.0]))
    assert np.allclose(cr, [1 / 3, -1 / 3, 0.0])
    rng = np.random.default_rng(6)
    y = rng.standard_normal(2000) + 0.3
    day = np.repeat(np.arange(200), 10)
    c = Hh.event_cell(y, day, 299, rng)
    assert c["p"] < 0.01 and c["p_opp"] > 0.9
    a = np.array([1.0, np.nan, 3.0, 4.0])
    s, _ = Hh.roll_sum_back(a, 2)
    assert np.isnan(s[0]) and np.isnan(s[1]) and np.isnan(s[2]) and s[3] == 7.0
    assert Hh.fwd_sum(np.array([1.0, 2.0, 3.0, 4.0]), 2)[0] == 5.0


def test_ols2w_cells_matches_ols_cluster_point_estimates():
    from ai_trader.research import relx_r2a_stats as S
    from ai_trader.research import relx_r2b_tar as T

    rng = np.random.default_rng(7)
    n = 3000
    sid = rng.integers(0, 5, n)
    day = rng.integers(0, 60, n)
    x = rng.standard_normal(n)
    y = 0.3 * x + rng.standard_normal(n)
    r = T.ols2w_cells([np.ones(n), x, y], sid, day)
    r2 = S.ols_cluster(y, np.column_stack([np.ones(n), x]), sid, day)
    assert np.allclose(r["beta"], r2["beta"])
    assert np.allclose(r["se"], r2["se"], rtol=0.05)
