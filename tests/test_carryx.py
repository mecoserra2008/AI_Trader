"""CARRYX: point-in-time signal / funding alignment, the XS book accounting and the hedge gate (synthetic data)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.carry import models as M
from ai_trader.research.carryx import hedge as HG
from ai_trader.research.carryx import xs as X

DAY = 86_400_000
H = 3_600_000
D0 = 20_000  # a UTC day index


def _daily(n_names=12, days=120, rates=None, prices=None, turn=5e8, last_day=None):
    syms = ["BTCUSDT"] + [f"A{k:02d}USDT" for k in range(1, n_names)]
    bars, fund = {}, {}
    for k, s in enumerate(syms):
        nd = days if last_day is None or s not in last_day else last_day[s]
        ts = (D0 * DAY + np.arange(nd * 24) * H).astype(np.int64)
        px = np.full(len(ts), 100.0) if prices is None else prices(k, ts)
        bars[s] = (ts, px, np.full(len(ts), turn / 24))
        st = (D0 * DAY + np.arange(1, nd * 3) * 8 * H).astype(np.int64)
        r = (rates[k] if rates is not None else 1e-4) * np.ones(len(st))
        fund[s] = (st, r)
    return X._from_bars(syms, bars, fund, D0, D0 + days - 1, H)


def test_signal_point_in_time_and_funding_rows():
    syms = ["BTCUSDT"]
    ts = (D0 * DAY + np.arange(10 * 24) * H).astype(np.int64)
    st = np.array([(D0 + 3) * DAY, (D0 + 3) * DAY + 8 * H, (D0 + 3) * DAY + H, (D0 + 3) * DAY + H // 2], dtype=np.int64)
    order = np.argsort(st)
    st = st[order]
    r = np.array([1e-4, 2e-4, 3e-4, 4e-4])[order]
    dl = X._from_bars(syms, {"BTCUSDT": (ts, np.full(len(ts), 1.0), np.ones(len(ts)))}, {"BTCUSDT": (st, r)}, D0, D0 + 9, H)
    # settlement at 00:00 (D0+3) and 00:30 (D0+3) fall in (01:00 D0+2, 01:00 D0+3] -> row D0+2; 01:00 -> row D0+2 too; 08:00 -> row D0+3
    i = 2
    assert np.isclose(dl.F[i, 0], 1e-4 + 4e-4 + 3e-4)
    assert np.isclose(dl.F[i + 1, 0], 2e-4)
    # signal at 00:00 D0+3 sees only the 00:00 print (and earlier): fewer than 3 prints -> NaN
    S = X.signal(dl, 7)
    assert np.isnan(S[3, 0])


def test_signal_value():
    dl = _daily(n_names=1, days=20, rates=[1e-4])
    S = X.signal(dl, 7)
    assert np.isclose(S[15, 0], 1e-4 * 8760 / 8)


def test_xs_book_funding_only_and_costs():
    n = 12
    rates = [1e-4 + 1e-5 * k for k in range(n)]          # ascending funding by name
    dl = _daily(n_names=n, days=120, rates=rates)
    M30 = X.med30(dl.turn)
    Bt = X.betas(dl)
    S = X.signal(dl, 7)
    E = X.eligibility(dl, S, "L", M30)
    b = X.run_book(dl, S, E, Bt, M30, q=0.2)
    act = (b.n_long + b.n_short) > 0
    assert act.any()
    # flat prices -> no price P&L; funding = short top names receive more than long bottom names pay
    assert np.allclose(b.price, 0.0)
    assert (b.funding[act] > 0).all()
    # costs only on the first active day (constant ranks, no drift)
    first = int(np.argmax(act))
    assert b.cost[first] > 0 and np.allclose(b.cost[first + 1:], 0.0)
    assert np.isclose(b.turnover[first], 1.0)   # gross 1 built from flat
    assert np.allclose(b.net, b.price + b.funding - b.cost)


def test_xs_delisted_name_exits():
    n = 12
    rates = [1e-4 + 1e-5 * k for k in range(n)]
    last = {"A11USDT": 80}                                # the highest-funding name stops trading on day 80
    dl = _daily(n_names=n, days=120, rates=rates, last_day=last)
    M30 = X.med30(dl.turn)
    S = X.signal(dl, 7)
    E = X.eligibility(dl, S, "L", M30)
    k = dl.syms.index("A11USDT")
    assert E[60, k] and not E[85, k]


def test_hedge_gate_thresholds_and_stale():
    ts = np.arange(10, dtype=np.int64) * 8 * H + 100 * DAY
    S = M.Series("AUSDT", ts, np.zeros(10), np.full(10, 8.0), np.zeros(10))
    f = np.array([0.0, 0.5, 0.05, -0.01, -0.5, 0.2, 0.2, 0.2, 0.2, np.nan])
    c = np.full(10, 0.01)
    g = HG.gate({"AUSDT": S}, {"AUSDT": f}, {"AUSDT": c}, 30, "zero")
    assert list(g.entry["AUSDT"][:3]) == [False, True, False]      # 0.5 x 30/365 = 0.041 > 0.01; 0.05 x 30/365 = 0.004 < 0.01
    assert g.exit["AUSDT"][3] and not g.exit["AUSDT"][2] and g.exit["AUSDT"][9]
    gn = HG.gate({"AUSDT": S}, {"AUSDT": f}, {"AUSDT": c}, 30, "neg")
    assert not gn.exit["AUSDT"][3] and gn.exit["AUSDT"][4]          # -0.5 x 30/365 = -0.041 < -0.01
    st = HG.stale({"AUSDT": S}, {"AUSDT": f}, 1)                    # 1 day = 3 settlements back
    assert np.isnan(st["AUSDT"][0]) and np.isnan(st["AUSDT"][2]) and st["AUSDT"][3] == f[0] and st["AUSDT"][5] == f[2]


def test_xs_short_btc_hedge_mode():
    n = 12
    rates = [1e-4 + 1e-5 * k for k in range(n)]
    rates[0] = 5e-4                                       # BTC has the highest funding but must not be shorted
    dl = _daily(n_names=n, days=120, rates=rates)
    M30, Bt, S = X.med30(dl.turn), X.betas(dl), X.signal(dl, 7)
    E = X.eligibility(dl, S, "L", M30)
    b = X.run_book(dl, S, E, Bt, M30, q=0.2, hedge_btc=True)
    act = b.n_short > 0
    assert act.any() and (b.n_long[act] == 1).all()       # the only long is BTC
    # BTC long pays its (highest) funding, shorts receive less in total than BTC pays -> funding < 0 here
    assert (b.funding[act] < 0).all()


def test_gate_persistent_band():
    ts = (100 * DAY + np.arange(0, 70 * 3) * 8 * H).astype(np.int64)
    a = np.r_[np.full(120, 0.30), np.full(90, -0.05)]   # annualised; 40 days high then 30 days slightly negative
    S = M.Series("AUSDT", ts, a * 8 / 8760, np.full(len(ts), 8.0), a)
    c = np.full(len(ts), 0.006)
    g = HG.gate_persistent({"AUSDT": S}, {"AUSDT": c})
    en, ex = g.entry["AUSDT"], g.exit["AUSDT"]
    assert not en[:89].any() and en[95]                   # needs 30 days of history, then m30 0.30 x 30/365 > 0.006
    k = 125                                               # a few negative prints: m30 still > 0, m7 > -hurdle -> no exit
    assert not ex[k]
    assert ex[-1]                                         # after 30 negative days m30 < 0 (m7 x 30/365 = -0.004 > -0.006)


def test_basis_cash_and_carry_converges():
    from ai_trader.research.carryx import basis as BS

    d0 = (BS.FIRST_DAY - BS.EPOCH).days - 40
    ts = (np.arange(d0 * 24, (d0 + 200) * 24) * H).astype(np.int64)
    S = 100.0 + 10 * np.sin(np.arange(len(ts)) / 50.0)            # spot wanders
    exp = int((d0 + 150) * DAY + 8 * H)
    tau = (exp - ts) / DAY
    F = S * np.exp(0.10 * np.clip(tau, 0, None) / 365)            # 10 %/yr basis converging to spot at expiry
    live = ts + H <= exp
    sp = {"ts": ts, "close": S, "turn": np.full(len(ts), 1e8)}
    fut = [{"sym": "BTCUSDZ99", "exp": exp, "ts": ts[live], "close": F[live], "vol": np.full(live.sum(), 1e7), "settle": float(S[ts == exp - H][0])}]
    out = BS.simulate_coin("BTC", 0.0, 0, sp, fut)
    assert len(out["episodes"]) == 1
    e = out["episodes"][0]
    # locked return ~ F0/S0 - 1 at entry minus costs (2 x 11 bp spot + 5.5 + 2 bp future + 5 bp delivery = 34.5 bp)
    i0 = np.searchsorted(ts, e["t_in"] * DAY)
    locked = F[i0] / S[i0] - 1
    assert abs(e["ret"] - (locked - 0.00345)) < 5e-4
    assert np.isclose(np.prod(1 + out["r"]) - 1, e["ret"], atol=1e-9)
