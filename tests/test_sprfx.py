import numpy as np
import pandas as pd

from ai_trader.research.sprfx import core as C


def _panel(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    d = pd.DataFrame(index=idx)
    d["ds"] = rng.normal(0, 0.01, n)
    d["ds_raw"] = d.ds
    d["roll_cl"] = False
    d["roll_bz"] = False
    d["shock_up"] = (rng.random(n) < 0.05).astype(float)
    d["shock_dn"] = 0.0
    return d


def test_dyn_multipliers_ar1():
    m = C.dyn_multipliers(np.array([0.5]), np.array([1.0]), 4)
    assert np.allclose(m, [1, 0.5, 0.25, 0.125, 0.0625])


def test_lagmat_fills_excluded_lags_but_keeps_target_nan():
    df = pd.DataFrame({"y": [0.1, np.nan, 0.3, 0.4], "x": [1.0, np.nan, 3.0, 4.0]})
    y, X, names = C.lagmat(df, "y", "x", 1, 1)
    assert np.isnan(y[1])                      # the excluded day itself drops
    assert X[2, names.index("y_l1")] == 0.0    # ... but does not delete the next row
    assert X[2, names.index("x_l1")] == 0.0
    assert np.isnan(X[0, names.index("y_l1")])


def test_shock_rule_is_point_in_time():
    """Changing the future must not change today's position (purged expanding mean)."""
    d = _panel()
    p1 = C.shock_rule(d, 5, min_obs=3)
    d2 = d.copy()
    d2.iloc[300:, d2.columns.get_loc("ds")] *= -50
    p2 = C.shock_rule(d2, 5, min_obs=3)
    assert (p1.iloc[:295] == p2.iloc[:295]).all()


def test_carry_rule_sign():
    d = _panel(200)
    d["ds_raw"] = 0.0
    for i in range(10, 200, 20):
        d.iloc[i, d.columns.get_loc("roll_cl")] = True
        d.iloc[i, d.columns.get_loc("ds_raw")] = 0.02    # WTI contango gap: rolled long CL pays it
    for i in range(15, 200, 20):
        d.iloc[i, d.columns.get_loc("roll_bz")] = True
        d.iloc[i, d.columns.get_loc("ds_raw")] = 0.01    # Brent backwardation gap: short BZ pays it
    assert C.carry_rule(d).iloc[-1] == 0.0                # carry unfavourable -> flat
    d["ds_raw"] = -d.ds_raw
    assert C.carry_rule(d).iloc[-1] == 1.0


def test_book_charges_costs_and_zeroes_roll_days():
    d = _panel(10)
    d["r_cl"] = 0.01
    d["r_bz"] = 0.0
    d["roll"] = False
    d.iloc[3, d.columns.get_loc("roll")] = True
    pnl = C.book(d, pd.Series(1.0, index=d.index), 5.0)
    assert abs(pnl.iloc[0] + 5e-4) < 1e-12               # entry cost, no P&L on the decision day
    assert pnl.iloc[3] == 0.0                            # roll day earns nothing
    assert abs(pnl.iloc[4] - np.expm1(0.01)) < 1e-12
