"""Offline tests for block LEADS2 (src/ai_trader/research/leads2/): statistics, path construction, outcome coding, the forward
reads' refusal guards and the synthetic-data behaviour of the estimators. No lake or network access."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ai_trader.research.leads2 import age, r9f, r9t, xvd, xvs
from ai_trader.research.leads2 import common as C


def test_guard_refuses_outside_and_lake():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")


def test_stats_and_verdict_rules():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 1.0, 400)
    r = C.nw_t(x, 5)
    assert r["mean"] > 0 and r["p_gt"] < 0.01 and r["n"] == 400
    h = C.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert math.isclose(h["a"], 0.03) and math.isclose(h["b"], 0.08) and math.isclose(h["c"], 0.5)
    assert C.seg_verdict(True, 0.01, 0.99, False) == "supports"
    assert C.seg_verdict(False, 0.99, 0.01, True) == "contradicts"
    assert C.ho_verdict("inconclusive", True, 0.001, 0.999, False) == "inconclusive"   # HO cannot support without IS
    assert C.ho_verdict("supports", True, 0.001, 0.999, False) == "supports"
    assert C.overall("supports", "inconclusive") == "inconclusive"
    d = C.dm(rng.normal(0.2, 1.0, 300), 2)
    assert d["p_gt"] < 0.05 and d["t_hln"] < d["t"]


def _df(close, high, low, open_, roll=None, day_ok=None):
    n = len(close)
    roll = np.zeros(n, bool) if roll is None else np.asarray(roll)
    lcp = np.r_[np.nan, np.log(close[:-1])]
    ref = np.where(roll, np.log(open_), lcp)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "roll": roll, "r": np.log(close) - ref,
                       "hi_rel": np.log(high) - ref, "lo_rel": np.log(low) - ref}, index=pd.bdate_range("2020-01-01", periods=n))
    df["day_ok"] = np.isfinite(df["r"]) if day_ok is None else day_ok
    return df


def test_r9t_paths_roll_and_invalid_day():
    close = np.array([100.0, 101, 99, 120, 121])
    high = np.array([101.0, 103, 101, 122, 125])
    low = np.array([99.0, 100, 97, 118, 119])
    open_ = np.array([100.0, 100.5, 100, 119, 120])
    roll = np.array([False, False, False, True, False])      # day 3: new contract, gap 99 -> 119 removed
    df = _df(close, high, low, open_, roll)
    A = np.cumsum(np.nan_to_num(df["r"].to_numpy()))
    U, D, upb = r9t.paths(df, A, np.array([1]), 3)
    # j = 1 (day 2): up = log(101 / 101), dn = log(97 / 101)
    assert math.isclose(U[0, 0], 0.0, abs_tol=1e-12) and math.isclose(D[0, 0], math.log(97 / 101))
    # j = 2 (day 3, roll): base = A_2 - A_1 = log(99/101); up = base + log(122/119)
    assert math.isclose(U[0, 1], math.log(99 / 101) + math.log(122 / 119))
    assert math.isclose(D[0, 1], math.log(97 / 101))          # running minimum unchanged
    ok = df["day_ok"].to_numpy().copy()
    ok[3] = False
    df2 = df.assign(day_ok=ok)
    U2, D2, _ = r9t.paths(df2, A, np.array([1]), 3)
    assert np.isfinite(U2[0, 0]) and np.isnan(U2[0, 1]) and np.isnan(U2[0, 2])   # unknown after an invalid session


def test_r9t_daily_exit_weighting():
    R = pd.DataFrame({"date": pd.to_datetime(["2020-01-01"] * 4 + ["2020-01-02"] * 2), "k": 1.0, "h": 1,
                      "o": [2, 2, 2, 1, 1, 0], "code": "X"})
    r = r9t.daily(R, "o")
    assert r["down"] == 3 and r["up"] == 2 and r["dates"] == 2 and math.isclose(r["down_share"], 0.6)
    assert math.isclose(r["mean"], ((3 - 1) + (0 - 1)) / 2)


def test_r9f_outcomes_and_day_stat():
    n = 3
    U = np.full((n, 24), 0.0)
    D = np.full((n, 24), 0.0)
    s = np.full(n, 0.01)
    lf = np.zeros((n, 3))
    D[0, 1:] = -0.5                        # row 0: down first at hour 2
    U[1, 0:] = 0.5                         # row 1: up first at hour 1
    U[2, 2:], D[2, 2:] = 0.5, -0.5         # row 2: both first in hour 3 -> ambiguous
    cd = r9f.exits_from_paths(U, D, s, lf)
    assert (cd[0] == 2).all() and (cd[1] == 1).all() and (cd[2] == 3).all()
    r = r9f.day_stat(np.array(["2027-01-01", "2027-01-01", "2027-01-02"], dtype=object), cd)
    assert r["down"] == 6 and r["up"] == 6 and r["days"] == 1
    assert r9f.qualifying_days({"days": np.array(["a", "b", "c"], dtype=object), "codes": cd}) == ["a", "b"]


def test_forward_reads_refuse_early():
    with pytest.raises(SystemExit):
        r9f.read(today=date(2027, 2, 1))
    with pytest.raises(SystemExit):
        xvd.read(today=date(2027, 7, 1))


def test_xvd_offset_logit_recovers_hr():
    rng = np.random.default_rng(1)
    n = 40_000
    D = pd.DataFrame({"t": np.repeat(np.arange(27), n // 27 + 1)[:n] * 7 * C.DAY_MS, "sym": rng.integers(0, 800, n).astype(str),
                      "lt30": rng.normal(14.7, 1.8, n), "dlt90": rng.normal(-0.27, 1.1, n), "rk": rng.uniform(0, 1, n),
                      "x90": (rng.uniform(size=n) < 0.05).astype(int)})
    spec = {"feats": ["lt30", "dlt90", "rk"], "median": [14.4, -0.3, 0.5], "mean": [14.7, -0.27, 0.5], "sd": [1.84, 1.09, 0.29],
            "coef": [-0.6, 0.1, -0.4], "intercept": -4.0}
    eta = xvd.eta_base(spec, D)
    p = 1 / (1 + np.exp(-(eta + math.log(6.0) * D["x90"].to_numpy())))
    D["y"] = (rng.uniform(size=n) < p).astype(int)
    r = xvd.test(D, spec)
    assert 3.0 < r["hr"] < 12.0 and r["G"] == 4


def test_xvs_logit_synthetic():
    rng = np.random.default_rng(2)
    n = 30_000
    S = pd.DataFrame({"t": np.repeat(np.arange(160), n // 160 + 1)[:n], "sym": rng.integers(0, 600, n).astype(str),
                      "lt30": rng.normal(14, 2, n), "dlt90": rng.normal(0, 1, n), "rk": rng.uniform(0, 1, n),
                      "x90": (rng.uniform(size=n) < 0.04).astype(int)})
    p = 1 / (1 + np.exp(-(-5.0 + math.log(4.0) * S["x90"])))
    S["y_spot"] = (rng.uniform(size=n) < p).astype(int)
    r = xvs.logit(S, ["lt30", "dlt90", "rk"])
    assert r["hr"] > 1.5 and r["G"] == 20


def test_age_helpers():
    m = age.mondays(C.ms(2021, 2, 1), C.ms(2021, 2, 28))
    assert len(m) == 4 and ((m // C.DAY_MS + 3) % 7 == 0).all()
    bs = np.arange(100)
    x = np.random.default_rng(3).normal(0, 0.01, 100)
    ref = dict(zip(bs.tolist(), x.tolist()))
    b, n = age._beta(bs, 1.5 * x, ref)
    assert math.isclose(b, 1.5, rel_tol=1e-9) and n == 100
    assert math.isclose(float(age.qlike(2.0, 2.0)), 0.0, abs_tol=1e-12)
    ts = np.arange(0, 48) * C.H1_MS + C.ms(2021, 3, 1)
    h = pl.DataFrame({"ts": ts, "high": 1.0, "low": 1.0, "close": np.exp(np.r_[0.0, np.cumsum(np.full(47, 0.01))]), "qv": 1.0})
    d = age.per_symbol(h)
    assert len(d["days"]) == 2 and math.isclose(d["rv"][0], 23 * 1e-4, rel_tol=1e-9) and d["nh"][1] == 24
