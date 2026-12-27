"""V1CH (offline): vectorised statistics, point-in-time selection, walk-forward futures choice, the analog composer and the
forward-odds simulator (registered 7653dfc)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ai_trader.research.bookx import book as B
from ai_trader.research.v1ch import common as V
from ai_trader.research.v1ch import futures as FU
from ai_trader.research.v1ch import odds as OD
from ai_trader.research.v1ch import select as SE


def test_nw_t_rows_matches_bookx():
    rng = np.random.default_rng(0)
    X = rng.standard_t(4, size=(5, 300)) * 0.01 + 0.0005
    got = V.nw_t_rows(X)
    for i in range(5):
        assert math.isclose(got[i], B.nw_t(X[i]), rel_tol=1e-10)


def test_maxdd_rows_matches_spec():
    from ai_trader.research.bookv1 import spec as SP

    rng = np.random.default_rng(1)
    X = rng.normal(0, 0.01, size=(4, 200))
    X[0, :5] = -0.02                                         # drawdown from the very first day
    got = V.maxdd_rows(X)
    for i in range(4):
        assert math.isclose(got[i], -SP.max_dd(X[i]), rel_tol=1e-12)


def _med(days=800, coins=("A", "B", "C", "D", "E", "F", "G", "H")):
    idx = pd.date_range("2021-01-01", periods=days, freq="D")
    m = pd.DataFrame({c: np.full(days, (i + 1) * 30e6) for i, c in enumerate(coins)}, index=idx)
    return m


def test_liq_sets_use_only_the_day_before():
    med = _med()
    d = pd.Timestamp("2022-01-01")
    base = SE.liq_sets(med, (d,))[d]
    assert base == ["H", "G", "F", "E", "D", "C"]
    m2 = med.copy()
    m2.loc[d:, "A"] = 1e12                                   # A explodes ON and after the rebalance day: no effect
    assert SE.liq_sets(m2, (d,))[d] == base
    m3 = med.copy()
    m3.loc[d - pd.Timedelta(days=1), "A"] = 1e12             # ... but it counts the day before
    assert SE.liq_sets(m3, (d,))[d][0] == "A"


def test_floor_and_age_filters():
    med = _med()
    d = pd.Timestamp("2022-01-01")
    med.loc[:, "H"] = 10e6                                   # below the 20m floor
    assert "H" not in SE.liq_sets(med, (d,))[d]
    ref = (d - pd.Timedelta(days=1) - pd.Timestamp("1970-01-01")).days
    fb = {c: ref - 400 for c in med.columns}
    fb["G"] = ref - 100                                      # listed 100 days before: fails the 365-day age rule
    s = SE.liq_sets(med, (d,), first_bar=fb, min_age=365)[d]
    assert "G" not in s and len(s) == 6


def test_mask_periods_and_random_sets_pit():
    med = _med()
    idx = med.index
    sets = {pd.Timestamp("2021-07-01"): ["A"], pd.Timestamp("2022-01-01"): ["B", "C"]}
    A = SE.mask(idx, med.columns, sets)
    assert not A.loc[:"2021-06-30"].any().any()
    assert A.loc["2021-07-01":"2021-12-31", "A"].all() and not A.loc["2022-01-01":, "A"].any()
    assert A.loc["2022-01-01":, ["B", "C"]].all().all()
    rng = np.random.default_rng(3)
    med2 = med.copy()
    med2.loc[:, ["A", "B"]] = np.nan                         # not eligible: never drawn
    r = SE.random_sets(med2, rng, (pd.Timestamp("2022-01-01"),))
    s = r[pd.Timestamp("2022-01-01")]
    assert len(s) == 6 and not ({"A", "B"} & set(s))


def test_perf_sets_use_past_stream_only():
    med = _med()
    idx = med.index
    rng = np.random.default_rng(4)
    S = pd.DataFrame(rng.normal(0, 1, size=(len(idx), 8)), index=idx, columns=med.columns)
    d = pd.Timestamp("2022-07-01")
    base = SE.perf_sets(med, S, (d,))[d]
    S2 = S.copy()
    S2.loc[d:, "A"] = 50.0                                   # future stream changes cannot alter the pick
    assert SE.perf_sets(med, S2, (d,))[d] == base


def test_wf_choice_uses_past_years_only():
    idx = pd.bdate_range("2005-01-03", "2008-12-31")
    rng = np.random.default_rng(5)
    D = pd.DataFrame({"X": rng.normal(0.001, 0.01, len(idx)), "Y": rng.normal(0.0, 0.01, len(idx))}, index=idx)
    ch = FU.wf_choice(D, ("X", "Y"), 2006, 2008)
    assert ch[2005] == "V0" and ch[2006] == "X"
    D2 = D.copy()
    D2.loc["2006-01-01":, "Y"] += 0.05                       # Y great from 2006 on: chosen only from 2007
    ch2 = FU.wf_choice(D2, ("X", "Y"), 2006, 2008)
    assert ch2[2006] == "X" and ch2[2007] == "Y"


def test_to_calendar_and_dsr_shift():
    idx = pd.bdate_range("2020-01-06", periods=30)
    x = pd.Series(np.linspace(-0.01, 0.01, 30), index=idx)
    c = FU.to_calendar(x)
    assert (c.index.freq is None or c.index.freqstr == "D") and len(c) == (idx[-1] - idx[0]).days + 1
    assert c.loc["2020-01-11"] == 0.0 and c.loc[idx[3]] == x.iloc[3]
    rng = np.random.default_rng(6)
    y = pd.Series(rng.normal(0.0008, 0.01, 2000), index=pd.bdate_range("2005-01-04", periods=2000))
    y2 = FU.dsr_shift(y, 0.2, y.index[0], y.index[-1])
    assert math.isclose(FU.sharpe252(y) - FU.sharpe252(y2), 0.2, rel_tol=1e-9)
    assert FU.sr0(0.01, 13) > 0 and FU.sr0(0.01, 100) > FU.sr0(0.01, 13)


def test_compose_analog_is_v1c_without_carry():
    """Two active coins, an inactive third: the inactive coin never changes the book; the zero carry cluster keeps K = 3."""
    from ai_trader.research.bookv1 import spec as SP

    idx = pd.date_range("2021-01-01", periods=400, freq="D")
    rng = np.random.default_rng(7)
    Vc = pd.DataFrame(rng.normal(0, 0.005, size=(400, 3)), index=idx, columns=["A", "B", "C"])
    fut = pd.Series(rng.normal(0, 0.005, 400), index=idx)
    act = pd.DataFrame({"A": True, "B": True, "C": False}, index=idx)
    b1 = V.compose_analog(Vc, act, fut)
    Vc2 = Vc.copy()
    Vc2["C"] = 10.0
    assert np.allclose(b1.to_numpy(), V.compose_analog(Vc2, act, fut).to_numpy())
    V3 = Vc[["A", "B"]].copy()
    V3["F"] = fut
    V3["Z"] = 0.0
    ref = SP.compose(V3, {SP.CRYPTO: {"A": 1 / 6, "B": 1 / 6}, "FUT": {"F": 1.0}, "CARRY": {"Z": 1.0}}, notional=("CARRY",),
                     raw=pd.DataFrame(0.0, index=idx, columns=["Z"]))
    assert np.allclose(b1.to_numpy(), ref["book"].to_numpy())


def test_path_idx_and_rules():
    idx = OD.path_idx(100, 50, 200, block=10.0, seed=1)
    assert idx.shape == (200, 50) and idx.min() >= 0 and idx.max() < 100
    runs = np.mean(np.diff(idx, axis=1) % 100 == 1)
    assert 0.85 < runs < 0.95                                # continuation probability 1 - 1/block (+ chance hits)
    rng = np.random.default_rng(2)
    z = rng.standard_normal(2000)
    z = (z - z.mean()) / z.std(ddof=1)
    big = OD.path_idx(2000, 182, 4000, seed=3)
    r_hi = OD.rules(OD.simulate(z, 0.005, big, 3.0), 0.15)
    r_0 = OD.rules(OD.simulate(z, 0.005, big, 0.0), 0.15)
    assert r_hi["P_success"] > r_0["P_success"] and r_0["P_contradicts"] > r_hi["P_contradicts"]
    assert 0.08 < r_0["P_success"] < 0.22                    # t >= 1.04 under the null ~ 15 %
    r_none = OD.rules(OD.simulate(z, 0.005, big, 0.0), None)
    assert r_none["P_K2"] == 0.0
