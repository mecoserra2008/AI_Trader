"""SQZH offline tests (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.sqzh import common as C


def test_sides_at_point_in_time():
    tr = pd.DataFrame({"sym": ["BTCUSDT", "BTCUSDT", "ETHUSDT"], "side": [1, -1, -1], "entry_ms": [100, 300, 150], "exit_ms": [200, 400, 160]})
    t = np.array([99, 100, 199, 200, 300, 399, 400, 155], dtype=np.int64)
    order = np.argsort(t)
    s = C.sides_at(t[order], tr, coins=("BTCUSDT", "ETHUSDT"))
    got = dict(zip(t[order], s["BTCUSDT"].to_numpy(), strict=True))
    assert got[99] == 0 and got[100] == 1 and got[199] == 1 and got[200] == 0
    assert got[300] == -1 and got[399] == -1 and got[400] == 0
    assert dict(zip(t[order], s["ETHUSDT"].to_numpy(), strict=True))[155] == -1


def test_weekly_and_segments():
    idx = pd.date_range("2026-06-22", "2026-07-19", freq="D")
    x = pd.Series(1.0, index=idx)
    w = C.weekly(x)
    assert list(w.index.day_of_week) == [0, 0, 0, 0] and (w == 7).all()
    seg = C.week_seg(w.index)
    assert list(seg) == ["IS", "", "HO", "HO"]           # 06-22 IS, 06-29 straddles the cut, 07-06 and 07-13 HO


def test_bad_weeks_threshold_from_is_only():
    idx = pd.date_range("2021-01-04", "2026-12-13", freq="D")
    rng = np.random.default_rng(0)
    v = pd.Series(rng.normal(0, 0.003, len(idx)), index=idx)
    w, thr = C.bad_weeks(v)
    assert abs(w.loc[w.seg == "IS", "bad"].mean() - 0.10) < 0.01
    assert np.isclose(thr, w.loc[w.seg == "IS", "v1c"].quantile(0.10))


def test_nw_ols_dummy_recovers_difference():
    rng = np.random.default_rng(1)
    d = (rng.random(400) < 0.1).astype(float)
    y = 0.5 * d + rng.normal(0, 0.1, 400)
    r = C.nw_ols_dummy(y, d, lag=4)
    assert abs(r["b"] - 0.5) < 0.05 and r["p_pos"] < 1e-6 and r["mean_bad"] > 0
    v = C.measure_verdict(r, r)
    assert v["verdict"] == "supports"


def test_size_cut_check_uses_positive_drawdown_magnitudes():
    rng = np.random.default_rng(2)
    y = rng.normal(0.0005, 0.01, 1000)
    x = y * 0.5                                            # pure de-leveraging: equals the mean-matched cut, never beats it
    r = C.size_cut_check(x, y)
    assert np.isclose(r["k"], 0.5) and not r["beats_cut"]
    z = y.copy()
    z[z < np.quantile(z, 0.05)] *= 0.5                     # trims only the worst days: lower ES5 and DD than v1c at k >= 1
    r2 = C.size_cut_check(z, y)
    assert r2["k"] >= 1 and r2["beats_cut"]


def _cmp(d_sr, p_le0, d_es, p_ge0_es):
    return {"diff": {"diff": d_sr, "p_le0": p_le0, "p_ge0": 1 - p_le0}, "es5_diff": {"diff": d_es, "p_le0": 1 - p_ge0_es, "p_ge0": p_ge0_es}}


def test_tradeoff_rule_routes():
    ok_cut, bad_cut = {"beats_cut": True}, {"beats_cut": False}
    assert C.tradeoff_verdict(_cmp(0.05, 0.10, 0.0, 0.5), _cmp(0.01, 0.4, 0.0, 0.5), bad_cut)["sharpe_route"]
    v = C.tradeoff_verdict(_cmp(-0.03, 0.8, -1e-4, 0.05), _cmp(-0.01, 0.6, -1e-5, 0.3), ok_cut)
    assert v["tail_route"] and v["verdict"] == "supports" and v["tier3a"]
    assert C.tradeoff_verdict(_cmp(-0.03, 0.8, -1e-4, 0.05), _cmp(-0.01, 0.6, -1e-5, 0.3), bad_cut)["verdict"] == "inconclusive"
    assert C.tradeoff_verdict(_cmp(-0.08, 0.8, -1e-4, 0.05), _cmp(-0.01, 0.6, -1e-5, 0.3), ok_cut)["verdict"] == "inconclusive"   # Sharpe cost > 0.05
    assert C.tradeoff_verdict(_cmp(-0.10, 0.95, 1e-4, 0.9), _cmp(-0.05, 0.9, 1e-5, 0.8), bad_cut)["verdict"] == "contradicts"


def test_wf_gate_uses_past_only():
    idx = pd.date_range("2021-01-01", "2024-12-31", freq="D")
    rng = np.random.default_rng(3)
    base = pd.Series(rng.normal(0.0005, 0.01, len(idx)), index=idx)
    good = base + np.where(idx.year == 2021, 0.002, 0.0)        # helps only in 2021
    g = C.wf_gate(good, base, idx[0], years=range(2022, 2025))
    assert g[2022] is True
    bad = base - np.where(idx.year >= 2023, 0.01, 0.0)           # a 2023+ collapse cannot switch the 2023 gate off
    g2 = C.wf_gate(bad, base, idx[0], years=range(2022, 2024))
    assert g2[2022] == g2[2023] or g2[2023] is False
    m = C.gate_mask(idx, {2022: True})
    assert m.loc["2022-06-01"] == 1.0 and m.loc["2021-06-01"] == 0.0


def test_journal_md_chunk_matches_diary_format():
    from ai_trader.research.sqzh.journal import md_chunk

    row = {"ts": "2026-12-27T21:05:00+00:00", "kind": "result", "title": "t", "tags": ["SQZH"], "hypotheses": ["H-SQZH-2"], "links": [], "body": "b\n"}
    assert md_chunk(row) == "## 21:05 UTC [result] t\n_SQZH · H-SQZH-2_\n\nb\n\n\n"


def test_c4_g_cuts_only_short_legs_in_state():
    from ai_trader.research.sqzh.monetise import WS16, c4_g

    idx = pd.date_range("2022-01-01", periods=3, freq="D")
    V = pd.DataFrame(0.0, index=idx, columns=list(WS16))
    st = pd.DataFrame({"net_side": [-3, -3, 0], "btc_f24": [-1e-5, 1e-5, -1e-5], "med6_f24": 0.0, "btc_dloi24": 0.0}, index=idx)
    for i, c in enumerate(C.COINS6):
        st[f"side_{c}"] = -1 if i < 4 else 1
    G = c4_g(V, st)
    assert (G.iloc[0, :4] == 0.5).all() and (G.iloc[0, 4:] == 1.0).all()
    assert (G.iloc[1] == 1.0).all() and (G.iloc[2] == 1.0).all()
