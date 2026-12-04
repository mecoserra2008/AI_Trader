import numpy as np
import pandas as pd

from ai_trader.research import px_study as px


def test_adf_kpss_separate_rw_from_ar1():
    rng = np.random.default_rng(0)
    e = rng.standard_normal((200, 288))
    rw = np.cumsum(e, axis=1)
    ar = np.zeros_like(e)
    for t in range(1, 288):
        ar[:, t] = 0.8 * ar[:, t - 1] + e[:, t]
    assert (px.adf_t(ar) < px.ADF_CRIT).mean() > 0.9
    assert (px.adf_t(rw) < px.ADF_CRIT).mean() < 0.15
    assert (px.kpss_stat(ar) < px.KPSS_CRIT).mean() > 0.8
    assert (px.kpss_stat(rw) < px.KPSS_CRIT).mean() < 0.3
    hl = np.median(px.ar1_hl(ar))
    assert 2.0 < hl < 4.5          # -ln2 / ln 0.8 = 3.1


def test_vr_below_one_for_mean_reverting_increments():
    rng = np.random.default_rng(1)
    x = np.zeros(20000)
    for t in range(1, len(x)):
        x[t] = 0.9 * x[t - 1] + rng.standard_normal()
    vr, z = px.vr_lm(np.diff(x))
    assert vr < 1 and z < -2


def _panel(c_a, c_b, lo_a=None, hi_b=None):
    T = len(c_a)
    idx = pd.date_range("2026-01-01", periods=T, freq="5min", tz="UTC")
    c = np.column_stack([c_a, c_b]).astype(float)
    h = c * 1.0001
    lo = c * 0.9999
    if lo_a is not None:
        lo[:, 0] = lo_a
    if hi_b is not None:
        h[:, 1] = hi_b
    return px.Panel(idx, c.copy(), h, lo, c, np.zeros_like(c), ["A", "B"])


def test_simulator_maker_fill_needs_trade_through_and_charges_costs():
    T = 20
    ca = np.full(T, 100.0)
    cb = np.full(T, 100.0)
    P = _panel(ca, cb)
    z = np.zeros(T)
    z[3] = -2.5          # long spread at close 3: buy A, sell B
    z[4:6] = -1.0
    z[6] = 0.1           # target
    sd = np.full(T, 0.01)
    tr = px.simulate(P, [(0, 1.0), (1, -1.0)], z, sd, np.ones(T, bool), 0, T - 2, px.Rule())
    assert len(tr) == 1
    t = tr[0]
    assert t["kind"] == "target" and t["n_taker"] == 0
    assert abs(t["cost"] - 4 * px.MAKER) < 1e-12        # 2 legs x 2 sides maker
    assert abs(t["gross"]) < 1e-12
    # no trade-through on either leg -> no trade
    P2 = _panel(ca, cb, lo_a=ca, hi_b=cb)
    assert px.simulate(P2, [(0, 1.0), (1, -1.0)], z, sd, np.ones(T, bool), 0, T - 2, px.Rule()) == []


def test_simulator_stop_is_taker_and_gate_blocks():
    T = 20
    P = _panel(np.full(T, 100.0), np.full(T, 100.0))
    z = np.zeros(T)
    z[3] = 2.2
    z[4] = 3.0
    z[5] = 4.5           # against a short spread -> stop
    sd = np.full(T, 0.01)
    tr = px.simulate(P, [(0, 1.0), (1, -1.0)], z, sd, np.ones(T, bool), 0, T - 2, px.Rule())
    assert tr[0]["kind"] == "stop" and tr[0]["n_taker"] == 2
    gate = np.ones(T, bool)
    gate[3:6] = False
    assert px.simulate(P, [(0, 1.0), (1, -1.0)], z, sd, gate, 0, T - 2, px.Rule()) == []
