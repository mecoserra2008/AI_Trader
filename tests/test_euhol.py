"""EUHOL offline tests (no data files read)."""

from __future__ import annotations

from datetime import date

import numpy as np

from ai_trader.research.euhol import common as C
from ai_trader.research.euhol import later as L
from ai_trader.research.euhol import stats as S


def test_uk_rules_reproduce_published_list():
    for y in range(2018, 2028):
        assert set(C.uk_rule_days(y)) == set(C.uk_published(y)), y


def test_uk_substitutes():
    assert date(2021, 12, 27) in C.uk_statutory(2021) and date(2021, 12, 28) in C.uk_statutory(2021)
    assert date(2022, 1, 3) in C.uk_statutory(2022)
    assert date(2020, 12, 28) in C.uk_statutory(2020)
    assert date(2022, 12, 27) in C.uk_statutory(2022) and date(2022, 12, 26) in C.uk_statutory(2022)


def test_proclaimed_changes():
    assert date(2020, 5, 4) not in C.uk_rule_days(2020) and date(2020, 5, 8) in C.uk_rule_days(2020)
    assert date(2022, 5, 30) not in C.uk_rule_days(2022)
    assert {date(2022, 6, 2), date(2022, 6, 3), date(2022, 9, 19)} <= set(C.uk_rule_days(2022))
    assert date(2023, 5, 8) in C.uk_rule_days(2023)


def test_target2_and_germany():
    assert len(C.target2_days(2025)) == 6 and len(C.de_days(2025)) == 9
    assert date(2025, 5, 29) in C.de_days(2025) and date(2025, 6, 9) in C.de_days(2025)      # Ascension, Whit Monday
    assert date(2025, 10, 3) in C.de_days(2025)
    assert C.easter(2024) == date(2024, 3, 31)


def test_union_and_categories():
    cal = C.eu_calendar(2025, 2025)
    assert C.category(cal[date(2025, 4, 21)]) == "both"               # Easter Monday
    assert C.category(cal[date(2025, 8, 25)]) == "uk_only"            # UK summer
    assert C.category(cal[date(2025, 5, 29)]) == "continental_only"   # Ascension
    assert C.category(cal[date(2025, 10, 3)]) == "continental_only"


def test_hand_list():
    h = C.hand_days(2020, 2020)
    assert date(2020, 5, 4) in h and date(2020, 5, 8) not in h
    assert all(d.weekday() < 5 for d in h)


def test_days_2027():
    assert L.days_2027() == [date(2027, 3, 29), date(2027, 5, 3), date(2027, 5, 6), date(2027, 5, 17), date(2027, 8, 30),
                             date(2027, 12, 27), date(2027, 12, 28)]


def test_u_draws_mean():
    pool = {("E1", 0): np.array([1.0, 1.0]), ("E1", 1): np.array([3.0])}
    m = S.u_draws([("E1", 0, 4), ("E1", 1, 5)], pool, 10, 1)
    assert np.allclose(m, 2.0)


def test_most_conservative():
    a = {"pass_q05": -0.1, "contra_q95": 0.1, "cell_q95": {"E1": 0.2}}
    b = {"pass_q05": -0.2, "contra_q95": 0.05, "cell_q95": {"E1": 0.3}}
    t = S.most_conservative([a, b])
    assert t["pass_q05"] == -0.2 and t["contra_q95"] == 0.1 and t["cell_q95"]["E1"] == 0.3


def test_guard_refuses_outside():
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
