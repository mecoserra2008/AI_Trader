import numpy as np

from ai_trader.research import lq2


def _series(prices, oi):
    p = np.asarray(prices, float)
    n = p.size
    return {"ts": np.arange(n, dtype=np.int64) * lq2.HOUR, "open": p, "high": p * 1.001, "low": p * 0.999, "close": p,
            "turnover": np.ones(n), "oi": np.asarray(oi, float), "buy": np.full(n, 0.5)}


def test_lot_is_liquidated_once_price_trades_through():
    # OI rises by 10 coins in hour 1 at ~100; then price falls 30% -> every long bucket up to 2x... is hit except 2x
    d = _series([100, 100, 100, 70, 70], [100, 110, 110, 110, 110])
    r = lq2.simulate(d, mmr=0.005, max_lev=100)
    longs = r.X[:, :, 0]
    assert longs[:2].sum() == 0
    hit = longs[3] > 0
    assert hit[lq2.GRID >= 5].all() and not hit[lq2.GRID == 2].any()
    liq_10x = 100 * (1 - 1 / 10 + 0.005)
    assert np.isclose(longs[3][lq2.GRID == 10][0], 10 * liq_10x, rtol=1e-6)
    assert r.X[:, :, 1].sum() == 0      # shorts never hit on a fall


def test_oi_fall_shrinks_pro_rata_and_max_leverage_caps():
    d = _series([100, 100, 100, 100, 140], [100, 110, 105, 105, 105])
    r = lq2.simulate(d, mmr=0.005, max_lev=25)
    shorts = r.X[4, :, 1]
    # 10 coins opened, then OI fell from 110 to 105 -> lots keep 105/110 of their size; 50x..100x act as 25x
    liq_25x = 100 * (1 + 1 / 25 - 0.005)
    assert np.isclose(shorts[lq2.GRID == 100][0], 10 * 105 / 110 * liq_25x, rtol=1e-6)
    assert np.allclose(shorts[lq2.GRID >= 25], shorts[lq2.GRID == 25][0])


def test_modeled_liquidations_are_linear_in_the_mix():
    rng = np.random.default_rng(1)
    p = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    oi = 1000 + np.cumsum(rng.normal(0, 5, 300))
    r = lq2.simulate(_series(p, oi), 0.005, 100)
    w = lq2.weights_on_grid(lq2.ASSUMED)
    m = np.einsum("hls,l->hs", r.X, w)
    assert m.shape == (300, 2) and (m >= 0).all() and m.sum() > 0


def test_grid_encoding_round_trip():
    rng = np.random.default_rng(2)
    G = lq2.round_sig(np.abs(rng.normal(0, 1, (50, 30))).cumsum(axis=0) * 100)
    G[10:20, 5] = 0
    enc = lq2.encode_grid(G)
    assert (lq2.decode_grid(enc, G.shape[1]) == G).all()


def test_nice_bin_gives_150_to_220_bins():
    for p in (95000, 3100, 140, 2.1, 0.2, 0.0061, 1.2e-5, 3.0, 650):
        b = lq2.nice_bin(p)
        assert 150 <= round(0.4 * p / b) <= 220


def test_tweedie_and_dm():
    y = np.array([0.0, 1.0, 4.0])
    assert np.allclose(lq2.tweedie_dev(y, y + 1e-12)[1:], 0, atol=1e-5)
    assert (lq2.tweedie_dev(y, np.array([1.0, 2.0, 1.0])) > 0).all()
    rng = np.random.default_rng(3)
    r = lq2.dm_test(rng.normal(0.5, 1, 300))
    assert r["p_one_sided"] < 0.01


def test_refit_cells_match_at_the_bankruptcy_price():
    # 10 coins open at ~100 in hour 1; hour 3 falls to 70: each long bucket liquidates; the recorder reports the
    # bankruptcy price E (1 - 1/L), so the modelled 10x lot must land in the same 0.25% bin as a print at 90.
    d = _series([100, 100, 100, 70, 70], [100, 110, 110, 110, 110])
    liq: list = []
    lq2.simulate(d, mmr=0.005, max_lev=100, liq_out=liq)
    assert [x[:2] for x in liq] == [(3, 0)]
    fl, fs = lq2.bankrupt_factor(100, 0.005)
    i10 = int(np.flatnonzero(lq2.GRID == 10)[0])
    assert np.isclose(100 * (1 - 1 / 10 + 0.005) * fl[i10], 90.0) and fs[i10] > 1
    ev = [(3 * lq2.HOUR + 5, 0, 90.0, 900.0)]
    cov = {int(t): 1.0 for t in d["ts"]}
    cl = lq2.build_cells("X", d, 0.005, 100, liq, ev, cov, 0, 5 * lq2.HOUR)
    assert cl is not None and cl.n_hours == 5
    sd = cl.sd
    k90 = int(np.floor(np.log(90.0) / lq2.LOGBIN))
    row = np.flatnonzero((cl.kbin == k90) & (cl.side == 0) & (sd.hour == 3 * lq2.HOUR))
    assert row.size == 1 and sd.y[row[0], 0] == 900.0 and sd.X[row[0], i10, 0] > 0
    assert np.isclose(sd.y.sum(), 900.0) and np.isclose(sd.X.sum(), sum(float(x[4].sum()) for x in liq))


def test_poisson_scale_fit_recovers_k():
    rng = np.random.default_rng(4)
    m = rng.gamma(0.3, 2.0, (4000, 1))
    c = np.ones(4000)
    y = rng.poisson(0.4 * m + 0.05).astype(float)
    k, b = lq2.fit_symbol_ab(m, y, c, "poisson")
    assert abs(k - 0.4) < 0.05 and abs(b - 0.05) < 0.02
    assert np.isclose(lq2.poisson_dev(np.array([0.0, 2.0]), np.array([1.0, 2.0])), [2.0, 0.0]).all()
