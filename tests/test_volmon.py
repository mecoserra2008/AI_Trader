"""VOLMON (block registered 8ccdc7b): pure sizing / book / stats functions, offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.volmon import sizing as Z

DAY = Z.DAY
H4 = 4 * 3_600_000


def _toy(n: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    cms = (np.arange(n) * H4 + 10 * DAY).astype(np.int64)
    cl = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    trades = [{"side": 1, "entry_ms": int(cms[3]), "exit_ms": int(cms[20]), "entry": float(cl[3]), "stop": float(cl[3] * 0.95), "exit": float(cl[20]), "why": "signal"},
              {"side": -1, "entry_ms": int(cms[25]), "exit_ms": int(cms[31] + 3_600_000), "entry": float(cl[25]), "stop": float(cl[25] * 1.04),
               "exit": float(cl[25] * 1.04), "why": "stop"}]
    open_tr = {"side": 1, "entry_ms": int(cms[40]), "entry": float(cl[40]), "stop": float(cl[40] * 0.96)}
    return cms, cl, trades, open_tr


def _ref_daily_book(trades, cms, cl, c_in, c_out, open_tr):
    """modx.stage3b_use.daily_book without the trend_sleeves import (same arithmetic)."""
    bday = ((cms - 1) // DAY).astype(np.int64)
    daily = {}
    items = [(t, True) for t in trades] + ([(dict(open_tr, exit_ms=int(cms[-1]), exit=float(cl[-1])), False)] if open_tr else [])
    for tr, closed in items:
        den = abs(tr["entry"] - tr["stop"]) + tr["entry"] * (c_in + c_out)
        side, e, x = tr["side"], tr["entry"], tr["exit"]
        i0 = int(np.searchsorted(cms, tr["entry_ms"]))
        i1 = int(np.searchsorted(cms, tr["exit_ms"], side="left"))
        prev = e
        daily[int(bday[i0])] = daily.get(int(bday[i0]), 0.0) - c_in * e / den
        for b in range(i0 + 1, min(i1, len(cms) - 1) + 1):
            px = x if (b == i1 and closed) else cl[b]
            daily[int(bday[b])] = daily.get(int(bday[b]), 0.0) + side * (px - prev) / den
            prev = px
        if closed:
            xd = int((tr["exit_ms"] - 1) // DAY)
            daily[xd] = daily.get(xd, 0.0) - c_out * x / den
    return daily


def test_fixed_rule_reproduces_daily_book():
    cms, cl, trades, op = _toy()
    ref = _ref_daily_book(trades, cms, cl, 3.3e-4, 7.5e-4, op)
    got = Z.trade_book(trades, op, cms, cl, 3.3e-4, 7.5e-4, 7.5e-4, Z.Rule("fixed"))["pnl"]
    assert set(ref) == set(got)
    assert max(abs(ref[k] - got[k]) for k in ref) < 1e-14


def test_const_risk_with_constant_sigma_never_resizes():
    cms, cl, trades, op = _toy()
    sig = np.full(len(cms), 0.02)
    a = Z.trade_book(trades, op, cms, cl, 3.3e-4, 7.5e-4, 7.5e-4, Z.Rule("const_risk"), sig)
    b = Z.trade_book(trades, op, cms, cl, 3.3e-4, 7.5e-4, 7.5e-4, Z.Rule("fixed"))
    assert not a["turn"]
    assert all(abs(a["pnl"][k] - b["pnl"][k]) < 1e-14 for k in b["pnl"])


def test_resize_halves_size_after_sigma_doubles_and_charges_cost():
    cms, cl, trades, _ = _toy()
    tr = [trades[0]]
    sig = np.full(len(cms), 0.02)
    i_mid = int(np.flatnonzero((cms % DAY == 0) & (np.arange(len(cms)) > 5))[0])
    sig[i_mid - 1:] = 0.04                                  # known at the first midnight close after entry + 2 bars
    out = Z.trade_book(tr, None, cms, cl, 0.0, 0.0, 1e-3, Z.Rule("const_risk"), sig)
    den = abs(tr[0]["entry"] - tr[0]["stop"])
    t = sum(out["turn"].values())
    assert t == pytest.approx(0.5 * cl[i_mid] / den, rel=1e-12)
    assert sum(out["rs_cost"].values()) == pytest.approx(t * 1e-3, rel=1e-12)
    # P&L after the resize is half the fixed one, before it identical
    fx = Z.trade_book(tr, None, cms, cl, 0.0, 0.0, 0.0, Z.Rule("fixed"))["pnl"]
    tot_fixed_after = sum(1 * (cl[b] - cl[b - 1]) / den for b in range(i_mid + 1, 21))
    tot_fixed_before = sum(1 * (cl[b] - cl[b - 1]) / den for b in range(4, i_mid + 1))
    assert sum(out["pnl"].values()) == pytest.approx(tot_fixed_before + 0.5 * tot_fixed_after - t * 1e-3, rel=1e-10)
    assert sum(fx.values()) == pytest.approx(tot_fixed_before + tot_fixed_after, rel=1e-10)


def test_caps_and_buffer():
    cms, cl, trades, _ = _toy()
    tr = [trades[0]]
    sig = np.full(len(cms), 0.02)
    sig[5:] = 0.021                                          # +5 %: inside the 20 % buffer
    assert not Z.trade_book(tr, None, cms, cl, 0, 0, 1e-3, Z.Rule("const_risk"), sig)["turn"]
    sig[5:] = 0.2                                            # 10x: capped at lo 0.5
    out = Z.trade_book(tr, None, cms, cl, 0, 0, 1e-3, Z.Rule("const_risk"), sig)
    den = abs(tr[0]["entry"] - tr[0]["stop"])
    first = min(out["turn"])
    assert out["turn"][first] / (cl[np.flatnonzero((cms % DAY == 0) & (np.arange(len(cms)) > 3))[0]] / den) == pytest.approx(0.5)
    # de-risk-only rule never increases
    sig[5:] = 0.005
    o2 = Z.trade_book(tr, None, cms, cl, 0, 0, 1e-3, Z.Rule("const_risk", 0.5, 1.0), sig)
    assert not o2["turn"]


def test_spike_rule_scales_entry():
    cms, cl, trades, _ = _toy()
    tr = [trades[0]]
    rho = np.full(len(cms), 3.0)                            # g = 1.5 / 3 = 0.5 at entry and after
    out = Z.trade_book(tr, None, cms, cl, 0, 0, 0, Z.Rule("spike", theta=1.5), np.ones(len(cms)), rho)
    fx = Z.trade_book(tr, None, cms, cl, 0, 0, 0, Z.Rule("fixed"))
    assert sum(out["pnl"].values()) == pytest.approx(0.5 * sum(fx["pnl"].values()), rel=1e-12)


def test_spike_ratio_excludes_current_and_needs_history():
    o = (np.arange(24 * 40) * 3_600_000).astype(np.int64)
    s = np.ones(len(o))
    s[-1] = 2.0
    r = Z.spike_ratio(o, s, days=30, min_days=20)
    assert np.isnan(r[: 24 * 20 - 1]).all()
    assert r[-1] == pytest.approx(2.0)
    assert r[-2] == pytest.approx(1.0)


def test_stats_and_verdict():
    rng = np.random.default_rng(1)
    a = rng.normal(0.001, 0.01, 800)
    idx = Z.sb_indices(len(a), 300, 20.0, 7)
    assert idx.shape == (300, 800) and idx.min() >= 0 and idx.max() < 800
    p = Z.paired(a + 0.002, a, Z.sharpe, idx)
    assert p["diff"] > 0 and p["p_le0"] < 0.05
    assert Z.es(np.array([-3.0, -1.0, 0.0, 1.0] * 25), 0.05) == pytest.approx(3.0)
    assert Z.max_dd_sum(np.array([1.0, -2.0, -1.0, 4.0])) == pytest.approx(3.0)
    v = Z.verdict_3a({"diff": 0.1, "p_le0": 0.1, "p_ge0": 0.9}, {"diff": 0.05, "p_le0": 0.4, "p_ge0": 0.6})
    assert v["verdict"] == "supports" and v["llm_in_sample"] == "supports" and v["clean_holdout"] == "inconclusive"
    v = Z.verdict_3a({"diff": -0.1, "p_le0": 0.95, "p_ge0": 0.05}, {"diff": -0.05, "p_le0": 0.7, "p_ge0": 0.3})
    assert v["verdict"] == "contradicts"


def test_book_override_identity():
    from ai_trader.research.volmon import book as BK

    rng = np.random.default_rng(3)
    idx = pd.date_range("2022-01-01", periods=400, freq="D")
    cols = ["WS16|spec_a|BTCUSDT", "WS16|spec_a|ETHUSDT", "TRENDSR|FUT|V11_trendonly", "CARRY|grid1_P_HAR_zero"]
    V = pd.DataFrame(rng.normal(0, 0.005, (400, 4)), index=idx, columns=cols)
    cl = {"CRYPTO": {cols[0]: 0.5, cols[1]: 0.5}, "FUT": {cols[2]: 1.0}, "CARRY": {cols[3]: 1.0}}
    from ai_trader.research.bookv1 import spec as SP

    ref = SP.compose(V, cl, crypto_cap=SP.CRYPTO_CAP, notional=("CARRY",), raw=V)
    got = BK.compose(V, cl, notional=("CARRY",), raw=V)
    assert np.allclose(ref["book"].to_numpy(), got["book"].to_numpy(), atol=1e-15)
    a = pd.Series(0.5, index=idx)
    g2 = BK.compose(V, cl, notional=("CARRY",), raw=V, l_mult={"CRYPTO": a})
    sd = SP.lagged_sd(ref["c_CRYPTO"])
    exp_L = (0.5 * SP.TGT / sd.where(sd > 0)).clip(upper=SP.LEV_CAP).fillna(0.0)
    assert np.allclose(g2["L_CRYPTO"].to_numpy(), exp_L.to_numpy())


def test_futures_har_shapes():
    from ai_trader.research.volmon import futures as FU

    rng = np.random.default_rng(5)
    n = 3000
    idx = pd.bdate_range("2000-01-03", periods=n)
    vol = np.exp(np.cumsum(rng.normal(0, 0.05, n)) * 0.1)
    dP = pd.Series(rng.standard_t(5, n) * vol, index=idx)
    X = FU.har_features(dP)
    assert list(X.columns) == ["lv5", "lv22", "lv66", "y20"]
    # target is strictly future: y20 at t uses t+1 .. t+20
    t = 100
    assert X["y20"].iloc[t] == pytest.approx(np.log(np.mean(dP.iloc[t + 1:t + 21].to_numpy() ** 2)))
    assert X["lv5"].iloc[t] == pytest.approx(np.log(np.mean(dP.iloc[t - 4:t + 1].to_numpy() ** 2)))
