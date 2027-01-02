"""Offline tests for TIERSHR (and SPOTLED's power helper); synthetic data only, nothing real is read."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.bktier import common as BK
from ai_trader.research.bookx import book as B
from ai_trader.research.tiershr import common as C


def _panel(n: int = 40, seed: int = 3) -> BK.Panel:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2004-01-01", "2020-12-31", freq="D")
    X = rng.standard_normal((len(idx), n)) * 0.01
    X[:, : n // 2] += 0.0008
    cols = [f"{'AAA' if j % 3 else 'BBB'}|s{j}" for j in range(n)]
    W = pd.DataFrame(X, index=idx, columns=cols)
    wk = idx.day_of_week >= 5
    W.iloc[wk, :5] = np.nan                                       # five weekday-only streams
    return BK.Panel(W=W, drop=())


def test_nansharpe_matches_bookx():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(400) * 0.01 + 0.001
    x[::7] = np.nan
    assert abs(C.nansharpe(x)[0] - B.sharpe(x)) < 1e-12


def test_zero_fill_units_mismatch():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2020-01-01", periods=3650, freq="D")
    x = rng.standard_normal(len(idx)) * 0.01 + 0.002
    x[idx.day_of_week >= 5] = np.nan
    r = C.zerofill_sharpe(x)[0] / C.nansharpe(x)[0]
    assert abs(r - np.sqrt(5 / 7)) < 0.03


def test_ols_wols_perm():
    rng = np.random.default_rng(2)
    s = rng.standard_normal(100)
    y = 0.4 * s + rng.standard_normal(100)
    b, a = C.ols(s, y)
    assert abs(C.wols(s, y, np.ones((100, 1)))[0] - b[0]) < 1e-12
    codes = np.repeat([0, 1, 2, 3], 25)
    Pm = C.perm_within(s, codes, 50, rng)
    for f in range(4):
        m = codes == f
        assert np.allclose(np.sort(Pm[m], axis=0), np.sort(s[m])[:, None])
    assert abs(C.ols_S(s[:, None], y)[0] - b[0]) < 1e-12


def test_verdict_logic():
    assert C.verdict({"upper": 0.4, "lower": -0.1}) == "supports"
    assert C.verdict({"upper": 0.9, "lower": 0.55}) == "contradicts"
    assert C.verdict({"upper": 0.6, "lower": 0.1}) == "inconclusive"


def test_point_in_time_is_side():
    P = _panel()
    T = pd.Timestamp("2012-07-01")
    o1 = C.SlopeOrigin(P, T)
    W2 = P.W.copy()
    W2.loc[T:] = 0.5
    o2 = C.SlopeOrigin(BK.Panel(W=W2, drop=()), T)
    assert o1.E == o2.E
    assert np.allclose(o1.s, o2.s, equal_nan=True)
    assert o1.b == pd.Timestamp("2013-06-30")
    o3 = C.SlopeOrigin(P, pd.Timestamp("2018-07-01"), months=24)
    assert o3.b == C.END_U                                        # arms never read past 2019-06-30


def test_planted_world_recovers_slope():
    P = _panel()
    so = [C.SlopeOrigin(P, pd.Timestamp(f"{y}-07-01")) for y in (2011, 2012, 2013)]
    rng = np.random.default_rng(5)
    bs = []
    for _ in range(40):
        bT = []
        for o in so:
            y, _ = C.world_draw(o, C.world_rows(o), 0.5, rng)
            bT.append(C.ols(o.s[o.ok], y[o.ok])[0][0])
        bs.append(np.mean(bT))
    assert 0.0 < np.mean(bs) < 1.0


def test_lines_and_devs_shapes():
    P = _panel()
    so = [C.SlopeOrigin(P, pd.Timestamp(f"{y}-07-01")) for y in (2011, 2012, 2013)]
    rng = np.random.default_rng(6)
    st = C.slope_stat(so)
    devs = {"famclus": C.dev_famclus(so, None, 50, rng), "perm": C.dev_perm(so, None, 50, rng),
            "origin": C.dev_origin(st["b_T"], 50, rng), "time_block": C.dev_time(so, 10, rng)}
    L = C.lines_from(st["b"], devs)
    assert L["lower"] <= st["b"] <= L["upper"]
    assert abs(np.mean(devs["perm"])) < 1e-9


def test_guard():
    import pytest
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def test_spotled_power_runs():
    from ai_trader.research.spotled import premise as SP
    out = SP.power(4, 30, 0.13, 0.16, 0.5, np.random.default_rng(0), effects=(0.0,), worlds=5, reps=20)
    assert 0.0 <= out["0.00"]["raw"] <= 1.0


def test_rep_read_matches_frozen_aud_read():
    from ai_trader.research.bktier import run as BKR
    from ai_trader.research.tiershr import run as TR
    P = _panel(seed=8)
    origs = [BK.Origin(P, pd.Timestamp(f"{y}-07-01")) for y in (2012, 2013, 2014)]
    origs = [o for o in origs if o.k > 0]
    if not origs:
        return
    a = BKR.aud_read(origs, np.random.default_rng(1), 50)
    b = TR.rep_read(origs, np.random.default_rng(1), 50, q=0.95)
    assert abs(a["D"] - b["D"]) < 1e-12 and abs(a["sr_S_pooled"] - b["sr_S_pooled"]) < 1e-12
    assert abs(a["lines"]["hi"] - b["lines"]["hi"]) < 1e-12
