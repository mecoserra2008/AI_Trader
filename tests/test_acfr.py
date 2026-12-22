import numpy as np

from ai_trader.research.acfr import stats as S


def test_dk_and_taylor_iid_null():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20000)
    A = x[1:] * x[:-1]
    B = 0.5 * (x[1:] ** 2 + x[:-1] ** 2)
    rho, se = S.dk_se(A, B, 5)
    assert abs(rho) < 4 * se
    assert abs(se - 1 / np.sqrt(len(A))) < 0.2 / np.sqrt(len(A))
    assert abs(S.taylor_se(A * A, B) - 1 / np.sqrt(len(A))) < 0.2 / np.sqrt(len(A))


def test_taylor_wider_than_bartlett_under_garch():
    rng = np.random.default_rng(1)
    n = 40000
    e = rng.standard_normal(n)
    r = np.empty(n)
    h = 1.0
    for t in range(n):
        r[t] = np.sqrt(h) * e[t]
        h = 0.05 + 0.15 * r[t] ** 2 + 0.8 * h
    A = r[1:] * r[:-1]
    B = 0.5 * (r[1:] ** 2 + r[:-1] ** 2)
    assert S.taylor_se(A * A, B) > 1.2 / np.sqrt(len(A))


def test_ar1_recovered_and_pacf():
    rng = np.random.default_rng(2)
    n = 30000
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.4 * x[t - 1] + rng.standard_normal()
    pac, se, m = S.pacf_ols(x, np.ones(n, bool), 3)
    assert abs(pac[0] - 0.4) < 0.03 and abs(pac[1]) < 0.03 and abs(pac[2]) < 0.03
    dl = S.durbin_levinson(np.array([0.4, 0.16, 0.064]))
    assert abs(dl[0] - 0.4) < 1e-9 and abs(dl[1]) < 1e-9


def test_wald_detects_difference():
    rng = np.random.default_rng(3)
    D = 2000
    Pa = rng.standard_normal(D) * 1e-4
    Pb = rng.standard_normal(D) * 1e-4
    w = S.wald_equal(np.array([0.1, 0.0]), np.column_stack([Pa, Pb]), 5)
    assert w["p"] < 1e-6
    w0 = S.wald_equal(np.array([0.0, 0.0]), np.column_stack([Pa, Pb]), 5)
    assert w0["p"] > 0.99


def test_fgn_and_H_and_d():
    rng = np.random.default_rng(4)
    H = 0.15
    x = np.cumsum(S.fgn(20000, H, rng))
    Ds = np.arange(1, 21)
    s, n = S.struct_m(x, Ds, 2.0)
    assert abs(S.slope_H(s / n, Ds) - H) < 0.03
    g = S.fgn(20000, 0.8, rng)                      # fGn with H 0.8 -> d = 0.3
    assert abs(S.local_whittle_d(g) - 0.3) < 0.08
    assert abs(S.gph_d(g) - 0.3) < 0.15


def test_gap_pairs_not_counted():
    from ai_trader.research.acfr.part1 import lag_pairs

    x = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    lab = np.array([0, 0, 0, 1, 0], np.int8)
    a, b, t = lag_pairs(x, lab, 0, 1)
    assert list(t) == [1]                            # (0,1) only: 2 is missing, 3 is another regime
