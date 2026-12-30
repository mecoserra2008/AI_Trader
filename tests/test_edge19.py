"""EDGE19 pure helpers (offline)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.edge19 import common as C

DAY = C.DAY


def test_trailing_funding_window_is_known_at_t():
    ft = np.arange(1, 100) * (DAY // 3)            # 8-hourly settlements
    fr = np.full(len(ft), 0.0001)
    t = np.array([ft[-1]])
    fa, n = C.trailing_funding_ann(ft, fr, t, days=30)
    assert n[0] == 90
    assert abs(fa[0] - 90 * 0.0001 * 365 / 30) < 1e-12
    fa2, n2 = C.trailing_funding_ann(ft, fr, t - 1, days=30)   # the settlement at t is not known 1 ms earlier
    assert n2[0] == 90 and abs(fa2[0] - fa[0]) < 1e-12


def test_decisions_first_valid_row_per_month_and_threshold():
    ds = np.array(["2024-01-02", "2024-01-03", "2024-02-01", "2024-02-02"], dtype=object)
    t = np.array([40, 41, 70, 71]) * DAY
    x = np.array([0.0, 0.0, 0.01, 0.0])
    tau = np.array([20.0, 19.0, 25.0, 24.0])
    valid = np.array([True, True, False, True])
    ft = np.arange(0, 80 * 3) * (DAY // 3)
    fr = np.full(len(ft), 0.0003)                  # 32.85 %/yr
    d = C.decisions(ds, t, x, tau, valid, ft, fr)
    assert list(d["i"]) == [0, 3]                  # 2024-02-01 is invalid: the month's first valid row is 02-02
    assert list(d["state"]) == [1, 1]
    d2 = C.decisions(ds, t, x + 0.03, tau, valid, ft, fr)   # basis 0.03 * 365 / 20 = 55 %/yr > funding -> perp
    assert list(d2["state"]) == [0, 0]


def test_state_at_and_costs():
    dt = np.array([10, 20, 30])
    st = np.array([1, 1, 0])
    assert list(C.state_at(dt, st, np.array([5, 10, 15, 25, 35]))) == [0, 1, 1, 1, 0]
    ct, cc = C.switch_costs(dt, st, np.array([22, 32]), np.array([1, 0]), perp_bp=7.5, cme_bp=3.0)
    assert list(ct) == [10, 22, 30]
    assert np.allclose(cc, [10.5e-4, 6e-4, 10.5e-4])


def test_v_cell_and_verdicts():
    num = np.full(30, 0.002)
    den = np.full(30, 30.0)
    c = C.v_cell(num + np.random.default_rng(0).normal(0, 1e-4, 30), den, 1, B=500)
    assert c["pass"] and not c["contra"] and abs(c["S"] - 365 * 0.002 / 30) < 1e-3
    c0 = C.v_cell(np.zeros(30), den, 1, B=200)
    assert not c0["pass"]
    v = C.v_verdicts({"E1": {"pass": True}, "E2": {"pass": True}, "HO": {"pass": False}})
    assert v == {"llm_in_sample": "supports", "clean_holdout": "inconclusive"}
    assert C.v_verdicts({"E1": {"pass": True}, "E2": {"contra": True}, "HO": {}})["llm_in_sample"] == "contradicts"


def test_paired_sums_blocks_and_d():
    d0 = np.array([0, 0, 1, 5])
    r0 = np.array([1.0, -1.0, 2.0, 0.5])
    d1 = d0.copy()
    r1 = r0 + 0.1
    P = C.paired_day_sums(d0, r0, d1, r1)
    assert list(P["day"]) == [0, 1, 5] and list(P["n0"]) == [2, 1, 1]
    M = C.block_sums(P, C.block_ids(P["day"], 2, 0))
    assert M.shape == (2, 4)
    assert abs(C.d_stat(M) - 0.1) < 1e-12


def test_flip_test_null_and_shift():
    rng = np.random.default_rng(3)
    G = 40
    base = rng.standard_t(3, G)
    n = np.full(G, 10.0)
    M = np.stack([base * 10, n, base * 10, n], axis=1)          # identical arms: D = 0
    r = C.flip_test(M, np.random.default_rng(1), 2000)
    assert abs(r["D"]) < 1e-12 and not r["pass"] and not r["contra"]
    M2 = M.copy()
    M2[:, 2] += 0.5 * n + rng.normal(0, 0.5, G)
    r2 = C.flip_test(M2, np.random.default_rng(2), 2000)
    assert r2["pass"] and r2["p_hi"] < 0.01
    D = C.swap_draws(M2, np.ones((1, G), bool))
    assert abs(D[0] + C.d_stat(M2)) < 1e-12                       # swapping every block flips the sign


def test_s_verdicts():
    assert C.s_verdicts({"E1": {"pass": True}, "E2": {"pass": True}, "E3": {"pass": True}, "HO": {"pass": True}}) == {"llm_in_sample": "supports", "clean_holdout": "supports"}
    assert C.s_verdicts({"E1": {"pass": True}, "E2": {}, "E3": {"contra": True}, "HO": {"contra": True}}) == {"llm_in_sample": "contradicts", "clean_holdout": "contradicts"}


def test_guard_refuses_outside_outputs(tmp_path):
    import pytest

    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
