import numpy as np
import pandas as pd

from ai_trader.research.sprgb import core as C


def _ar1(n=1500, phi=0.95, seed=1):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.standard_normal()
    return x


def test_battery_separates_ar1_from_random_walk():
    ar = C.battery(_ar1(), q=5)
    rw = C.battery(np.cumsum(np.random.default_rng(2).standard_normal(1500)), q=5)
    assert ar["verdict"] == "stationary" and ar["adf_p"] < 0.05 and ar["pp_p"] < 0.05
    assert ar["hl"]["bounded"] and 5 < ar["hl"]["hl"] < 40  # true half-life ln 0.5 / ln 0.95 = 13.5
    assert rw["adf_p"] > 0.05 and rw["kpss_p"] < 0.05 and not rw["hl"]["bounded"]
    # the change of a random walk is stationary: that alone says nothing about reverting levels
    assert C.battery(np.diff(np.cumsum(np.random.default_rng(3).standard_normal(1500))), q=5)["verdict"] == "stationary"


def test_half_life_of_ar1():
    hl = C.half_life(_ar1(4000, 0.9, 4))
    assert abs(hl["hl"] - np.log(0.5) / np.log(0.9)) < 2.5 and hl["lo"] < hl["hl"] < hl["hi"]


def test_garch_band_is_point_in_time_and_scales_with_vol():
    rng = np.random.default_rng(5)
    n = 1400
    vol = np.where(np.arange(n) < 900, 0.01, 0.04)  # a volatility regime shift at bar 900
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = 0.9 * s[t - 1] + vol[t] * rng.standard_normal()
    w, fits = C.garch_width(s, 100, 300)
    assert np.all(np.isnan(w[:300])) and len(fits) == len(range(300, n, 100))
    assert np.nanmedian(w[1000:]) > 2 * np.nanmedian(w[400:900])
    # stationary sd of an AR(1) with sd 0.01 innovations and phi 0.9 is 0.01 / sqrt(0.19) = 0.023
    assert 0.012 < np.nanmedian(w[400:900]) < 0.04
    # changing the future does not change the past band
    s2 = s.copy()
    s2[1200:] += 1.0
    w2, _ = C.garch_width(s2, 100, 300)
    assert np.allclose(w[:1200], w2[:1200], equal_nan=True)


def test_anchors_are_lagged():
    s = np.arange(50, dtype=float)
    a = C.anchors(s, 5)
    assert np.isnan(a["U"][19]) and a["U"][21] == np.mean(s[:21])
    assert a["C"][30] < s[29]


def test_front_months_and_rolls():
    d = pd.bdate_range("2019-01-01", "2019-03-31")
    fm = C.front_months(d)
    # 2019-01-15: WTI Feb (expires ~Jan 22), Brent Mar (Feb expired Nov 30, Mar expires Jan 31)
    r = fm.loc["2019-01-15"]
    assert r.cl == 2019 * 12 + 2 and r.bz == 2019 * 12 + 3
    r = fm.loc["2019-01-25"]  # after the WTI Feb expiry both fronts are March
    assert r.cl == r.bz == 2019 * 12 + 3
