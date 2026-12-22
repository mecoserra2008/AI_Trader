from datetime import date

import numpy as np
import pandas as pd

from ai_trader.research.cotx_data import features, fracdiff, in_shutdown, release_date


def test_release_normal_week():
    assert release_date(date(2024, 3, 5)) == (date(2024, 3, 8), False)  # Tue -> Fri


def test_release_holiday_weeks_shift_later():
    rel, sh = release_date(date(2024, 11, 26))  # Thanksgiving Thu 11-28
    assert sh and rel == date(2024, 12, 2)
    rel, sh = release_date(date(2024, 9, 3))  # Labor Day Monday 09-02 -> conservative shift
    assert sh and rel == date(2024, 9, 9)
    rel, sh = release_date(date(2025, 11, 10))  # Monday report (Veterans Day Tue 11-11)
    assert sh and rel > date(2025, 11, 14)


def test_release_twice_weekly_regime():
    assert release_date(date(2026, 12, 16))[0] == date(2026, 12, 18)


def test_shutdown_windows():
    assert in_shutdown(date(2019, 1, 8)) and in_shutdown(date(2025, 10, 14)) and not in_shutdown(date(2024, 1, 9))


def test_features_backward_only():
    n = 300
    rng = np.random.default_rng(0)
    cot = pd.DataFrame({"report": pd.date_range("2010-01-05", periods=n, freq="7D").date, "oi": 1e5,
                        "S_net": rng.normal(0, 1e4, n).cumsum(), "H_net": rng.normal(0, 1e4, n).cumsum()})
    f1 = features(cot)
    cot2 = cot.copy()
    cot2.loc[250:, "S_net"] += 1e6  # future shock must not change earlier rows
    f2 = features(cot2)
    pd.testing.assert_frame_equal(f1.iloc[:250], f2.iloc[:250])


def test_fracdiff_d0_identity_like():
    x = np.arange(50, dtype=float)
    y = fracdiff(x, d=1.0)
    assert np.allclose(y[5:], 1.0)
