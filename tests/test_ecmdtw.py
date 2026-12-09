"""ECMDTW: VECM recovers a known alpha on simulated cointegrated legs; the forecast is point in time; DTW is causal."""
import numpy as np
import pandas as pd

from ai_trader.research.ecmdtw import core as E


def _legs(uA, uB):
    one = np.ones(len(uA))
    return E.Legs(uA, uB, np.r_[np.nan, np.diff(uA)], np.r_[np.nan, np.diff(uB)], one, one, np.exp(uA), np.exp(uB))


def _sim(n=40000, aA=-0.05, aB=0.0, seed=3):
    """u_B a random walk (the leader); u_A corrects z = u_A - u_B at speed aA (B at aB)."""
    rng = np.random.default_rng(seed)
    uA, uB = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        z = uA[t - 1] - uB[t - 1]
        uB[t] = uB[t - 1] + aB * z + rng.normal(0, 1e-3)
        uA[t] = uA[t - 1] + aA * z + rng.normal(0, 1e-3)
    return uA, uB


def test_vecm_recovers_alpha_and_leader():
    uA, uB = _sim()
    L = _legs(uA, uB)
    live = np.ones(len(uA), bool)
    m = E.fit_vecm(L, live, live, beta=1.0)
    assert abs(m.coef["A"]["alpha"] + 0.05) < 0.01
    assert abs(m.coef["B"]["alpha"]) < 0.01
    assert m.p <= 1
    h = E.hac_alpha(L, live, live, m)
    assert h["t_A"] < -10 and abs(h["t_B"]) < 4
    assert h["gg_share_A"] < 0.2  # B is the leader (A does the correcting)
    assert abs(h["half_life_h"] - np.log(2) / 0.05 * 5 / 60) < 0.5


def test_vecm_recovers_alpha_when_b_corrects():
    uA, uB = _sim(aA=0.0, aB=0.04, seed=5)
    L = _legs(uA, uB)
    live = np.ones(len(uA), bool)
    m = E.fit_vecm(L, live, live, beta=1.0)
    assert abs(m.coef["B"]["alpha"] - 0.04) < 0.01 and abs(m.coef["A"]["alpha"]) < 0.01


def test_forecast_matches_closed_form_and_is_point_in_time():
    uA, uB = _sim(n=20000)
    L = _legs(uA, uB)
    live = np.ones(len(uA), bool)
    m = E.fit_vecm(L, live, live, beta=1.0, p=0)
    z = E.zseries(L, 1.0, m.mu)
    fc = E.forecast(m, L, z, [1, 12])
    k = m.kappa
    ez12 = fc[12][0] - fc[12][1]
    c = m.coef["A"]["c"] - m.coef["B"]["c"]
    expect = ((1 + k) ** 12 - 1) * z + c * ((1 + k) ** 12 - 1) / k
    assert np.nanmax(np.abs(ez12 - expect)) < 1e-9
    # changing the future leaves earlier forecasts unchanged
    uA2 = uA.copy()
    uA2[15000:] += 0.01
    fc2 = E.forecast(m, _legs(uA2, uB), E.zseries(_legs(uA2, uB), 1.0, m.mu), [12])
    assert np.allclose(fc[12][0][:15000], fc2[12][0][:15000], equal_nan=True)


def test_dtw_band_recovers_a_shift():
    rng = np.random.default_rng(0)
    x = rng.normal(size=120)
    y = np.r_[x[4:], rng.normal(size=4)]  # y leads x by 4 bars: x[i] = y[i-4]
    dist, path = E.dtw_band(x, y, 10)
    lag = np.median([i - j for i, j in path])
    assert lag == 4  # > 0 = B (y) leads
    d0, _ = E.dtw_band(x, x, 5)
    assert d0 == 0.0


def test_dtw_features_are_causal():
    rng = np.random.default_rng(1)
    n = 72 * 12
    a = rng.normal(0, 1e-3, n)
    b = np.r_[0.0, a[:-1]] + rng.normal(0, 3e-4, n)
    live = np.ones(n, bool)
    W = E.dtw_windows(a, b, live)
    F = E.dtw_features(W, n)
    t0 = 72 * 7 + 13  # perturb everything from t0 on
    a2, b2 = a.copy(), b.copy()
    a2[t0:] = rng.normal(0, 5e-3, n - t0)
    b2[t0:] = np.r_[np.zeros(9), a2[t0:-9]] if n - t0 > 9 else b2[t0:]
    F2 = E.dtw_features(E.dtw_windows(a2, b2, live), n)
    assert np.array_equal(F["lag"][:t0], F2["lag"][:t0], equal_nan=True)
    assert np.array_equal(F["stable"][:t0], F2["stable"][:t0])
    # the first window has no closed window before it; the lag of window w applies only from bar (w+1)*72
    assert np.isnan(F["lag"][:72]).all() and F["lag"][72] == W.lag.iloc[0]
    assert not F["stable"][: 72 * E.STAB_N].any()


def test_train_lag_uses_only_windows_inside_training():
    W = pd.DataFrame({"w": range(4), "valid": [True] * 4, "dtw": 0.0, "lag": [1.0, 1.0, 9.0, 9.0], "euc": 0.0, "corr": 0.0})
    train = np.zeros(4 * 72, bool)
    train[:144] = True
    train[150] = True  # a partial window does not count
    assert E.train_lag(W, train) == 1.0
