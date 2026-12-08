"""SPREADS2: replication identities, the z-band rule, fold construction, PBO, costs and point-in-time behaviour."""
import numpy as np
import pandas as pd

from ai_trader.research.spreads2 import core as C


def _letf_prices(k: float, idx_ret: np.ndarray, close_every: int, p0: float = 100.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index path and a daily-reset k x fund on it; closes every `close_every` bars."""
    n = len(idx_ret)
    I = 100.0 * np.cumprod(1 + idx_ret)
    is_close = np.zeros(n, bool)
    is_close[close_every - 1::close_every] = True
    P = np.empty(n)
    ref_p, ref_i = p0, 100.0
    for t in range(n):
        P[t] = ref_p * (1 + k * (I[t] / ref_i - 1))
        if is_close[t]:
            ref_p, ref_i = P[t], I[t]
    return I, P, is_close


def test_letf_identity_is_zero():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.002, 600)
    I, P3, ic = _letf_prices(3.0, r, 78)
    _, P1, _ = _letf_prices(1.0, r, 78)
    _, Pm3, _ = _letf_prices(-3.0, r, 78)
    d = C.letf_deviation(P3, P1, ic, 3.0, 1.0)
    assert np.isnan(d[:78]).all()                    # nothing before the first anchor
    assert np.nanmax(np.abs(d)) < 1e-10
    d2 = C.letf_deviation(P3, Pm3, ic, 3.0, -3.0)     # SOXL vs -SOXS
    assert np.nanmax(np.abs(d2)) < 1e-10
    P3b = P3.copy()
    P3b[200] *= 1.003                                  # a 30 bp dislocation of the 3x fund shows up as ~10 bp of index
    d3 = C.letf_deviation(P3b, P1, ic, 3.0, 1.0)
    assert 8e-4 < d3[200] < 1.2e-3


def test_find_trades_entry_exit_time_stop_and_force():
    n = 60
    e = np.zeros(n)
    e[10:20] = 3.0                                     # excursion, crosses back to 0 at bar 20
    e[30:59] = -3.0                                    # long excursion: time stop
    sig = np.ones(n)
    live = np.ones(n, bool)
    tr = C.find_trades(e, sig, live, 2.0, 5, 0, n)
    assert tr[0] == (10, 15 + 1, -1)                    # time stop at 15 -> fill at 16 (short the spread)
    assert tr[1][0] == 16 and tr[1][2] == -1            # still beyond the band after the exit: re-enter
    tr = C.find_trades(e, sig, live, 2.0, 50, 0, n)
    assert tr[0] == (10, 21, -1)                        # exit signal at the cross (bar 20), fill at 21
    assert tr[1][0] == 30 and tr[1][2] == 1
    tr = C.find_trades(e, sig, live, 2.0, 50, 0, n, force=np.array([12]))
    assert tr[0] == (10, 13, -1)                        # forced exit at the close bar 12, fill at 13
    live2 = live.copy()
    live2[11] = False                                   # entry needs prints in the signal and the fill bar
    live2[21] = False                                   # exit fill waits for the next bar where both legs print
    tr = C.find_trades(e, sig, live2, 2.0, 50, 0, n)
    assert tr[0][0] == 12 and tr[0][1] == 22


def _panel(a: np.ndarray, b: np.ndarray, fa=None, fb=None) -> C.Panel:
    n = len(a)
    idx = pd.date_range("2026-08-01", periods=n, freq="5min", tz="UTC")
    ra = np.r_[0.0, a[1:] / a[:-1] - 1]
    rb = np.r_[0.0, b[1:] / b[:-1] - 1]
    ps = C.PS("T", "A", "B", "SAME")
    day = ((idx - idx[0].normalize()) // pd.Timedelta(days=1)).to_numpy().astype(int)
    return C.Panel(ps, idx, np.log(a / b), ra, rb, np.zeros(n) if fa is None else fa, np.zeros(n) if fb is None else fb,
                   np.ones(n, bool), np.full(n, -1.0), np.zeros((n, 4)), np.array([], int), day)


def test_run_rule_pnl_and_fills():
    n = 40
    b = np.full(n, 100.0)
    a = np.full(n, 100.0)
    a[5:12] = 100.5                                     # +50 bp dislocation, back at bar 12
    p = _panel(a, b)
    sig = np.full(n, 1e-3)
    e = p.d - 0.0
    r = C.run_rule(p, e, sig, 2.0, 100, 0, n)
    assert r["n"] == 1
    # signal at 5, fill at 6 (a = 100.5), exit signal at 12, fill at 13 (a = 100): short A earns 0.5 / 100.5
    assert abs(r["gross"].sum() - 1e4 * 0.5 / 100.5) < 1e-6
    assert r["fa"].sum() == 2 and r["fb"].sum() == 2
    assert abs(C.net(r, 3.0, 3.0).sum() - (r["gross"].sum() - 12.0)) < 1e-9
    fa = np.zeros(n)
    fa[8] = 1e-4                                        # short A receives positive funding
    p2 = _panel(a, b, fa=fa)
    r2 = C.run_rule(p2, e, sig, 2.0, 100, 0, n)
    assert abs(r2["gross"].sum() - r["gross"].sum() - 1.0) < 1e-6


def test_folds_kfold_cpcv_embargo():
    n = 288 * 12
    idx = pd.date_range("2026-08-01", periods=n, freq="5min", tz="UTC")
    p = _panel(np.full(n, 100.0), np.full(n, 100.0))
    assert len(p.idx) == len(idx)
    hist = np.ones(n, bool)
    blocks = C.day_blocks(p.day, 6)
    assert len(blocks) == 6 and sum(len(b) for b in blocks) == 12
    assert len(C.cpcv_splits(6)) == 15 and len(C.kfold_splits(6)) == 6
    seen = np.zeros(n, int)
    for sp in C.kfold_splits(6):
        tr, te = C.split_masks(p, hist, blocks, sp, 50)
        seen += te
        assert not (tr & te).any()
        a, b = C.segments(te)[0]
        assert not tr[max(0, a - 50):a].any() and not tr[b:b + 50].any()
        assert tr.sum() >= n - te.sum() - 100
    assert (seen == 1).all()


def test_pbo_extremes():
    is_s = np.array([[3, 2, 1], [1, 3, 2]])
    assert C.pbo(is_s, is_s) == 0.0
    assert C.pbo(is_s, -is_s) == 1.0


def test_point_in_time_sigma_and_ewma():
    rng = np.random.default_rng(3)
    d = rng.normal(0, 1e-4, 2000)
    d2 = d.copy()
    d2[1500:] += 5e-3                                   # change only the future
    s1, s2 = C.robust_sigma(d), C.robust_sigma(d2)
    assert np.allclose(s1[:1501], s2[:1501], equal_nan=True)          # sigma at t uses data up to t-1
    p1 = _panel(np.exp(d) * 100, np.full(2000, 100.0))
    p2 = _panel(np.exp(d2) * 100, np.full(2000, 100.0))
    m1, m2 = C.fit_mean(p1, "E", np.ones(2000, bool)), C.fit_mean(p2, "E", np.ones(2000, bool))
    assert np.allclose(m1[:1501], m2[:1501], equal_nan=True)


def test_static_and_conditional_fit_on_train_only():
    n = 1000
    a = 100 * np.exp(np.r_[np.full(500, 1e-3), np.full(500, -1e-3)])
    p = _panel(a, np.full(n, 100.0))
    tr = np.r_[np.ones(500, bool), np.zeros(500, bool)]
    m = C.fit_mean(p, "S", tr)
    assert np.allclose(m, 1e-3)
    p.X = np.column_stack([np.r_[np.ones(500), -np.ones(500)], np.zeros((n, 3))])
    p.X[:, 1] = np.random.default_rng(0).normal(size=n)
    mc = C.fit_mean(p, "C", np.r_[np.ones(250, bool), np.zeros(500, bool), np.ones(250, bool)])
    assert np.allclose(mc[600:800], -1e-3, atol=1e-6)    # the regressor carries the level into the untrained block


def test_cost_levels():
    ca = {"maker": 4.0, "taker": 7.5, "maker_vip": 2.0, "maker_reb": 1.5}
    cb = {"maker": 2.0, "taker": 3.75, "maker_vip": 2.0, "maker_reb": 1.5}
    lv = C.level_costs(ca, cb, "a")
    assert lv["MT"] == (4.0, 3.75) and lv["TT"] == (7.5, 3.75) and lv["MM"] == (4.0, 2.0)
    assert C.level_costs(ca, cb, "b")["MT"] == (7.5, 2.0)
    assert C.fee_class("SPCXUSDT") == "tradfi"


def test_metrics():
    x = np.array([1.0, -2.0, 3.0, -1.0, 2.0])
    m = C.metrics(x, 4, 40)
    assert m["pnl"] == 3.0 and m["maxdd"] == 2.0 and m["pos"] and m["hold_h"] == 40 / 4 * 5 / 60
