"""FUTTAIL (offline, synthetic data; block FUTTAIL, registered 11dea6d): the FUTTAIL engine equals the V11 fast engine
without hooks, the hooks only scale targets, the group cap and its ex-ante risk ratio, point-in-time correlation months,
week-start states strictly before Monday, the AUC / BH helpers, ages, FRED as-of reads and the trade-off rule."""

from __future__ import annotations

import math
import types

import numpy as np
import pandas as pd

from ai_trader.research.futtail import common as C
from ai_trader.research.futtail import engine as EN
from ai_trader.research.trendsr import engine as E
from ai_trader.research.v11u import fastv11 as F

CFG = E.Cfg(sleeves=("trend",), min_sessions=300)


def _frames(k=6, n=1500, seed=0, start="2001-01-01"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    frames, meta = {}, {}
    common = rng.standard_t(5, n) * 0.006
    for i in range(k):
        r = rng.standard_t(5, n) * 0.008 + (common if i < 3 else 0.0) + 0.0003 * np.sin(np.arange(n) / (60 + 15 * i))
        c = 100 * np.exp(np.cumsum(r))
        o = c * np.exp(rng.normal(0, 0.002, n))
        f = pd.DataFrame({"close": c, "open": o, "adj": c, "carry": np.nan, "roll": False, "rollcost": False}, index=idx)
        nm = f"M{i}"
        frames[nm] = f
        meta[nm] = {"mult": 50.0, "ccy": "USD", "cls": "A" if i < 3 else "B", "tier": "F", "cost_side": (0.25 * 50, 2.5)}
    return frames, meta


def _pre():
    fr, meta = _frames()
    return F.precompute(fr, meta, None, None, CFG), np.array([meta[n]["cls"] for n in sorted(fr)])


def test_engine_without_hooks_equals_fastv11():
    pre, _ = _pre()
    a = EN.simulate(pre)
    b = F.run(pre, np.ones((len(pre.dates), len(pre.names)), np.int32), keep_inst=True)
    j = pd.concat([a["net"], b["net"]], axis=1, join="inner")
    assert len(j) > 300 and float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max()) == 0.0
    assert np.array_equal(a["N"], b["N"])
    assert float((a["inst"].sum(axis=1) - a["net"]).abs().max()) < 1e-12


def test_phi_hooks_only_scale_targets():
    pre, _ = _pre()
    a = EN.simulate(pre)
    one = EN.simulate(pre, phi=np.ones(len(pre.dates)))
    assert float((one["net"] - a["net"]).abs().max()) == 0.0
    half = EN.simulate(pre, phi=np.full(len(pre.dates), 0.5))
    lev = lambda r: np.nansum(np.abs(r["N"]) / r["nav"][:, None])
    assert 0.4 < lev(half) / lev(a) < 0.6                    # half the contracts per unit of NAV


def test_group_cap_and_risk_ratio():
    G = types.SimpleNamespace(mon=np.zeros(5, int), mats=[np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])],
                              cl_groups=[[np.array([0, 1]), np.array([2])]], k_groups=[np.array([0, 1, 2])], cls=np.array(["A", "A", "B"]))
    fn = C.Groups.cap_fn(G, "cluster")
    s, ph = fn(0, np.array([1.0, 1.0, 1.0]))          # aligned perfectly correlated pair -> 1/sqrt(2); singleton untouched
    assert np.allclose(s, [math.sqrt(0.5), math.sqrt(0.5), 1.0])
    assert abs(ph - math.sqrt(3 / 5)) < 1e-12            # (s u)'C(s u) = 2 + 1 vs u'Cu = 4 + 1
    s2, ph2 = fn(0, np.array([1.0, -1.0, 1.0]))       # opposite sides hedge: no cap
    assert np.allclose(s2, 1.0) and ph2 == 1.0


def test_month_corr_uses_only_earlier_months():
    pre, _ = _pre()
    mon, mats, incl = C.month_corr(pre)
    m = int(mon[-1])
    first = int(np.flatnonzero(mon == m)[0])
    pre2 = pre
    saved = pre.ret[first:].copy()
    pre2.ret[first:] = np.random.default_rng(1).normal(0, 0.05, saved.shape)
    _, mats2, _ = C.month_corr(pre2)
    pre.ret[first:] = saved
    assert np.allclose(mats[m], mats2[m])


def test_clusters_split_correlated_block():
    rng = np.random.default_rng(3)
    f = rng.normal(size=2000)
    X = np.column_stack([f + 0.3 * rng.normal(size=2000) for _ in range(3)] + [rng.normal(size=2000) for _ in range(2)])
    Cm = np.corrcoef(X, rowvar=False)
    lab = C.clusters_of(Cm, np.ones(5, bool), 0.5)
    assert lab[0] == lab[1] == lab[2] and len({lab[3], lab[4], lab[0]}) == 3


def test_week_state_is_strictly_before_monday():
    dates = pd.DatetimeIndex(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"])
    ts = C.week_state_index(dates, pd.DatetimeIndex(["2024-01-08"]))
    assert dates[ts[0]] == pd.Timestamp("2024-01-05")


def test_auc_and_bh():
    y = np.array([0, 0, 1, 1], bool)
    assert C.auc(np.array([1, 2, 3, 4.0]), y) == 1.0 and C.auc(np.array([4, 3, 2, 1.0]), y) == 0.0
    assert C.auc(np.array([1, 1, 1, 1.0]), y) == 0.5
    q = C.bh({"a": 0.01, "b": 0.04, "c": 0.5})
    assert abs(q["a"] - 0.03) < 1e-12 and abs(q["b"] - 0.06) < 1e-12 and q["c"] == 0.5


def test_age_resets_on_sign_change_and_fred_asof():
    dates = pd.bdate_range("2020-01-01", periods=6)
    N = np.array([[0.0], [1], [1], [-2], [-2], [-2]])
    inst = pd.DataFrame({"M": [0, 0, 0.01, -0.02, 0.01, 0.01]}, index=dates)
    age, inprof = C.age_profit({"N": N, "inst": inst}, dates)
    assert list(age[:, 0]) == [1, 0, 1, 0, 1, 2]           # flat since the start counts too (unused: |u| = 0)
    assert list(inprof[:, 0]) == [False, False, True, False, True, True]
    d = pd.DataFrame({"obs_date": [1, 2], "value": [10.0, 20.0],
                      "effective_ts": pd.to_datetime(["2020-01-02", "2020-01-03"]).tz_localize("UTC")})
    v = C.fred_asof(d, pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-02 12:00", "2020-01-04"]))
    assert np.isnan(v[0]) and list(v[1:]) == [10.0, 10.0, 20.0]


def test_tradeoff_rule():
    def cmp(dsr, p_le, des, p_ge, dmdd=-0.001, es=0.009, mdd=0.09):
        return {"dSR": dsr, "p_sr_le0": p_le, "p_sr_ge0": 1 - p_le, "dES5": des, "p_es_ge0": p_ge, "dMDD": dmdd, "x": {"es5": es, "mdd": mdd}}

    uni = cmp(0.0, 0.5, -0.0005, 0.3, es=0.0095, mdd=0.095)
    cut = {"beats_cut": True}
    v = C.tradeoff(cmp(0.1, 0.05, 0.0, 0.5), cmp(0.05, 0.3, 0.0, 0.5), uni, cut, prand_sr=0.05, prand_es=0.5)
    assert v["sharpe_route"] and v["verdict"] == "supports" and v["tier3a"]
    v = C.tradeoff(cmp(0.1, 0.05, 0.0, 0.5), cmp(0.05, 0.3, 0.0, 0.5), uni, cut, prand_sr=0.40, prand_es=0.5)
    assert not v["sharpe_route"] and v["verdict"] == "inconclusive"         # the random-date placebo matches it
    v = C.tradeoff(cmp(-0.02, 0.6, -0.001, 0.05), cmp(-0.01, 0.6, -0.0002, 0.4), uni, cut, prand_sr=0.9, prand_es=0.05)
    assert v["tail_route"] and v["verdict"] == "supports"
    v = C.tradeoff(cmp(-0.2, 0.99, 0.001, 0.9), cmp(-0.1, 0.9, 0.001, 0.9), uni, cut, prand_sr=0.9, prand_es=0.9)
    assert v["verdict"] == "contradicts" and not v["tier3a"]
