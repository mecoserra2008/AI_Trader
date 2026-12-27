"""FUNDR unit tests (offline, synthetic)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.fundr import book as B
from ai_trader.research.fundr import data as D

H = 3_600_000
DAY = 86_400_000


def _synthetic(n: int = 600, seed: int = 1):
    rng = np.random.default_rng(seed)
    cms = (np.arange(n, dtype=np.int64) + 6 * 500) * 4 * H
    lr = rng.normal(0, 0.01, n) + 0.002 * np.sin(np.arange(n) / 40)
    cl = 100 * np.exp(np.cumsum(lr))
    s = np.tanh(np.convolve(lr, np.ones(30), "full")[:n] / (0.01 * np.sqrt(30)))
    sig = np.full(n, 0.01)
    ts = np.arange(cms[0], cms[-1] + 4 * H, H, dtype=np.int64)
    c1 = np.interp(ts, cms, cl)
    path = {"ts": ts, "o": c1, "h": c1 * 1.002, "l": c1 * 0.998, "c": c1}
    return cms, cl, s, sig, path


def test_walk_gated_reproduces_deployed_walk():
    from ai_trader.agent import trend_sleeves as T

    cms, cl, s, sig, path = _synthetic()
    a = T.walk(cms, cl, s, sig, path)
    b = B.walk_gated(cms, cl, s, sig, path)
    assert len(a["trades"]) == len(b["trades"]) > 3
    for x, y in zip(a["trades"], b["trades"], strict=True):
        for k in ("side", "entry_ms", "exit_ms", "entry", "stop", "exit", "why"):
            assert x[k] == y[k]


def test_block_delays_entry_and_stays_armed():
    cms, cl, s, sig, path = _synthetic()
    b0 = B.walk_gated(cms, cl, s, sig, path)
    t0 = b0["trades"][0]
    i0 = int(np.searchsorted(cms, t0["entry_ms"]))
    blk = np.zeros(len(cms), bool)
    blk[i0] = True
    bl, bs = (blk, None) if t0["side"] > 0 else (None, blk)
    b1 = B.walk_gated(cms, cl, s, sig, path, bl, bs)
    assert b1["skipped"][0]["i"] == i0
    assert b1["trades"][0]["entry_ms"] > t0["entry_ms"]      # re-proposed at a later close


def test_trade_book_matches_volmon_without_funding_and_books_funding():
    from ai_trader.research.volmon import sizing as Z

    cms, cl, s, sig, path = _synthetic()
    w = B.walk_gated(cms, cl, s, sig, path)
    c_in, c_out = 3.3e-4, 7.5e-4
    ref = Z.trade_book(w["trades"], w["open"], cms, cl, c_in, c_out, 7.5e-4, Z.Rule("fixed"))["pnl"]
    got, rows = B.trade_book(w["trades"], w["open"], cms, cl, c_in, c_out, 7.5e-4, np.zeros(0, np.int64), np.zeros(0), funding=False)
    assert set(ref) == set(got["pnl"])
    assert max(abs(ref[k] - got["pnl"][k]) for k in ref) < 1e-12
    # funding: a constant +1 bp every 8h; longs pay, shorts receive; total equals the per-trade sum
    ev = np.arange(cms[0], cms[-1], 8 * H, dtype=np.int64) + 8 * H
    rate = np.full(len(ev), 1e-4)
    gf, rows_f = B.trade_book(w["trades"], w["open"], cms, cl, c_in, c_out, 7.5e-4, ev, rate)
    tot_f = sum(gf["fund"].values())
    assert abs(tot_f - sum(r["fund_r"] for r in rows_f)) < 1e-12
    for r, t in zip(rows_f, w["trades"], strict=False):
        nset = ((ev > t["entry_ms"]) & (ev <= t["exit_ms"])).sum()
        den = abs(t["entry"] - t["stop"]) + t["entry"] * (c_in + c_out)
        assert abs(r["fund_r"] - (-t["side"] * 1e-4 * nset * t["entry"] / den)) < 1e-12


def test_drop_and_overlay_semantics():
    cms, cl, s, sig, path = _synthetic()
    w = B.walk_gated(cms, cl, s, sig, path)
    n = len(w["trades"]) + (1 if w["open"] else 0)
    z = np.zeros(0, np.int64)
    d0, _ = B.trade_book(w["trades"], w["open"], cms, cl, 3e-4, 7e-4, 7e-4, z, np.zeros(0), m_entry=np.zeros(n))
    assert sum(abs(v) for v in d0["pnl"].values()) == 0.0
    allm = (np.ones(len(cms), bool), np.ones(len(cms), bool))
    _, rows = B.trade_book(w["trades"], w["open"], cms, cl, 3e-4, 7e-4, 7e-4, z, np.zeros(0), cut_mask=allm)
    multi = [r for r, t in zip(rows, w["trades"], strict=False) if int(np.searchsorted(cms, t["exit_ms"])) - int(np.searchsorted(cms, t["entry_ms"])) > 1]
    assert multi and all(r["cut"] for r in multi)


def test_masks_and_percentile_and_r8():
    bl, bs = B.crowd_masks(np.array([0.05, 0.5, 0.95, np.nan]), 0.10)
    assert list(bl) == [False, False, True, False] and list(bs) == [True, False, False, False]
    t = np.arange(400, dtype=np.int64) * DAY // 6
    x = np.arange(400, dtype=float)
    p = D.trailing_pct(t, x, 30)
    assert np.isnan(p[:80]).all() and np.nanmax(p) == 1.0          # increasing series: always above its past
    ev = np.array([0, 8, 16, 20, 24, 25], dtype=np.int64) * H
    r8 = D.r8_series(ev, np.full(6, 1e-4))
    assert np.allclose(r8, [1e-4, 1e-4, 1e-4, 2e-4, 2e-4, 8e-4])


def test_features_point_in_time():
    ev = np.arange(0, 30 * 24, 8, dtype=np.int64) * H
    src = {"f_ev": ev, "f_kn": ev + 2000, "f_rate": np.linspace(-1e-4, 1e-4, len(ev)), "oi_kn": np.zeros(0, np.int64), "oi": np.zeros(0),
           "ls_kn": np.zeros(0, np.int64), "ls": np.zeros(0)}
    cms = np.arange(1, 30 * 6, dtype=np.int64) * 4 * H
    ft = D.features("X", cms, src)
    last = ft["raw_last"].to_numpy()
    for i, t in enumerate(cms):
        j = np.flatnonzero(src["f_kn"] <= t)
        assert last[i] == src["f_rate"][j[-1]]                     # the settlement at t itself is not known at t


def test_regime_shuffle_and_shift():
    rng = np.random.default_rng(0)
    cms = np.arange(6 * 120, dtype=np.int64) * 4 * H
    x = rng.normal(size=len(cms))
    y = B.regime_shuffle(cms, x, np.sign(rng.normal(size=len(cms))), np.abs(rng.normal(size=len(cms))), rng)
    assert np.allclose(np.sort(y[np.isfinite(y)]), np.sort(x))
    sh = B.shift_days(cms, x, 10)
    assert np.isnan(sh[:60]).all() and sh[60] == x[0]


def test_winners_check():
    r = np.r_[np.arange(100, dtype=float)]
    f = np.zeros(100, bool)
    f[:20] = True                                                   # flags only the losers
    w = B.winners_check(r, f)
    assert w["n_top_flagged"] == 0 and w["p_depleted"] < 0.05
