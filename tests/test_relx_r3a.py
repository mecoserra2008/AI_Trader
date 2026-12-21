"""RELX-R3a: crowding signal, gate / timing maps, TRB-convention accounting, walk-forward selection on IS only, the
neutral hedge and the maker-fill book machine (toy data, no files)."""

from __future__ import annotations

import numpy as np

from ai_trader.research import relx_r3a_core as C
from ai_trader.research import relx_r3a_ssc as X


def test_ls_z_matches_trailing_window():
    rng = np.random.default_rng(1)
    br = rng.normal(0.5, 0.05, 700)
    z = C.ls_z_series(br, w=540)
    assert np.isnan(z[:539]).all()
    w = br[600 - 539:601]
    assert abs(z[600] - (br[600] - w.mean()) / w.std()) < 1e-9


def test_ls_mkt_needs_min_majors_and_is_plain_mean():
    Z = np.full((3, 12), np.nan)
    Z[0, :9] = 1.0                       # 9 majors -> undefined
    Z[1, :10] = np.arange(10)            # 10 majors -> mean 4.5
    Z[2, :] = 2.0
    m = C.ls_mkt_from(Z, 10)
    assert np.isnan(m[0]) and m[1] == 4.5 and m[2] == 2.0


def test_gate_and_timing_maps():
    lsm = np.array([np.nan, -1.0, 0.4, 1.0, 1.75, 3.0])
    g = C.gate(lsm, 1.0)
    assert np.allclose(g, [1, 1, 1, 1, 0.5, 0.0])
    d = C.timing(lsm, 0.0, 1.0)
    assert np.allclose(d, [0, 1, 0, -1, -1, -1])


def test_book_pnl_decomposition_and_costs():
    pos = np.array([[0.0], [1.0], [1.0], [-1.0]])
    ret = np.array([[0.01], [0.02], [-0.01], [0.03]])
    fund = np.array([[0.0], [0.001], [0.0], [0.001]])
    cost = np.full((4, 1), C.TAKER + 1e-4)
    c = C.book_pnl(pos, ret, fund, cost)
    assert np.allclose(c["gross"], [0, 0.02, -0.01, -0.03])
    assert np.allclose(c["turnover"], [0, 1, 0, 2])
    assert np.allclose(c["fees"], -C.TAKER * c["turnover"])
    assert np.allclose(c["spread"], -1e-4 * c["turnover"])
    assert np.allclose(c["funding"], [0, -0.001, 0, 0.001])
    assert np.allclose(c["net"], c["gross"] + c["fees"] + c["spread"] + c["funding"])
    n15 = C.net_at(c, 1.5)
    assert np.allclose(n15, c["gross"] + c["funding"] + 1.5 * (c["fees"] + c["spread"]))


def test_wf_select_never_uses_holdout():
    day0 = int(C.ms(2021, 11, 8) // C.DAY)
    day1 = int(C.ms(2026, 12, 18) // C.DAY)
    days = np.arange(day0, day1)
    rng = np.random.default_rng(3)
    M = rng.normal(0, 1, (len(days), 2))
    ho = C.day_seg(days) == 1
    M[~ho, 0] += 0.3                     # column 0 better IS
    M[ho, 1] += 5.0                      # column 1 far better HO only
    stream, picks = C.wf_select(days, M)
    assert picks[-1]["pick"] == 0
    assert np.allclose(stream[ho], M[ho, 0])
    assert np.isnan(stream[days < C.WF_START_MS // C.DAY]).all()


def test_cvar_and_mdd():
    x = np.array([1.0, -2.0, 0.5, -1.0, 3.0] * 4)
    assert C.cvar(x, 0.05) == -2.0
    assert C.mdd(np.array([1.0, -2.0, -1.0, 4.0])) == 3.0


def test_neutral_hedge_is_dollar_and_beta_neutral():
    rng = np.random.default_rng(5)
    B = rng.normal(size=(20, 3))
    u = np.zeros(20)
    u[[2, 7]] = [1.5, -0.7]
    h = X.neutral_hedge(u, B)
    tot = u + h
    assert abs(tot.sum()) < 1e-10
    assert np.abs(B.T @ tot).max() < 1e-10


def _toy(T=40, N=12):
    close = np.full((T, N), 100.0)
    D = {"close": close, "low": close * 0.999, "high": close * 1.001, "hs": np.full((T, N), 1e-4, np.float32),
         "F": np.zeros((T, N), np.float32), "B": np.zeros((T, N, 3), np.float32), "sig": np.full((T, N), 0.01, np.float32)}
    return D


def test_maker_fill_needs_trade_through_and_flat_prices_lose_only_costs():
    D = _toy()
    S = np.zeros((40, 12))
    S[5, 0] = -2.0                       # long signal at decision 5; order rests during bar 5
    # no trade-through: low stays above the bid -> no fill
    D["low"][:, 0] = 100.0 * (1 - 0.5e-4)
    out = X.simulate(D, S, 1.5, 0.5)
    assert out["stats"]["fills"] == 0 and out["stats"]["cancels"] == 1
    # trade-through -> fill, exit when s * side >= -s_out (s = 0 at decision 6)
    D["low"][:, 0] = 99.0
    out = X.simulate(D, S, 1.5, 0.5)
    assert out["stats"]["fills"] == 1 and len(out["trades"]) == 1
    tr = out["trades"][0]
    assert tr["fill_bar"] == 5 and tr["exit_t"] == 6 and tr["why"] == "band"
    u = tr["absu"]
    assert abs(tr["cap"] - u * 1e-4) < 1e-12 and abs(tr["fees"] + u * (C.MAKER + C.TAKER)) < 1e-12
    c = out["comp"]
    assert abs(c["gross"].sum()) < 1e-12           # flat prices, hedge earns nothing
    assert c["net"].sum() < 0                      # costs (incl. hedge in/out) exceed the captured half-spread


def test_max_hold_exit():
    D = _toy(T=60)
    S = np.full((60, 12), 0.0)
    S[5:, 0] = -3.0                      # stays extreme: exits on time after 24 bars
    D["low"][:, 0] = 99.0
    out = X.simulate(D, S, 1.5, 0.5)
    tr = out["trades"][0]
    assert tr["why"] == "time" and tr["exit_t"] - tr["fill_bar"] == 24
