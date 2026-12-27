"""CASCADE unit tests (offline, synthetic)."""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.cascade import book as K
from ai_trader.research.cascade import data as D
from ai_trader.research.fundr import book as FB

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


def test_walk_cascade_reproduces_walk_gated_and_blocks_like_it():
    cms, cl, s, sig, path = _synthetic()
    a = FB.walk_gated(cms, cl, s, sig, path)
    b = K.walk_cascade(cms, cl, s, sig, path)
    assert len(a["trades"]) == len(b["trades"]) > 3
    for x, y in zip(a["trades"], b["trades"], strict=True):
        for k in ("side", "entry_ms", "exit_ms", "entry", "stop", "exit", "why", "i_entry"):
            assert x[k] == y[k]
        assert y["stop_den"] == y["stop"] and not y["tight"]
    rng = np.random.default_rng(3)
    bl, bs = rng.random(len(cms)) < 0.1, rng.random(len(cms)) < 0.1
    a2, b2 = FB.walk_gated(cms, cl, s, sig, path, bl, bs), K.walk_cascade(cms, cl, s, sig, path, bl, bs)
    assert [t["entry_ms"] for t in a2["trades"]] == [t["entry_ms"] for t in b2["trades"]]
    assert len(a2["skipped"]) == len(b2["skipped"])


def test_tight_stop_only_on_flagged_new_entries_and_notional_unchanged():
    cms, cl, s, sig, path = _synthetic()
    a = K.walk_cascade(cms, cl, s, sig, path)
    t0 = a["trades"][0]
    i0 = t0["i_entry"]
    m = np.zeros(len(cms), bool)
    m[i0] = True
    tl, ts_ = (m, None) if t0["side"] > 0 else (None, m)
    b = K.walk_cascade(cms, cl, s, sig, path, tight_long=tl, tight_short=ts_, k_tight=2.5)
    u = b["trades"][0]
    assert u["entry_ms"] == t0["entry_ms"] and u["tight"]
    assert math.isclose(abs(math.log(u["stop"] / u["entry"])), 2.5 * sig[i0], rel_tol=1e-12)
    assert u["stop_den"] == t0["stop"]                        # sizing stop = the standard 4-sigma stop
    # trades after the first one that were not flagged keep the standard stop
    assert all((not t["tight"]) and t["stop"] == t["stop_den"] for t in b["trades"][1:])
    tr, _ = K.for_book(b)
    assert tr[0]["stop"] == t0["stop"] and tr[0]["exit"] == u["exit"]


def test_flag_masks_chase_side_and_window():
    n = 20
    ft = {"z_bar": np.zeros(n), "pct_doi_90": np.full(n, 0.5), "pct_liqL_4": np.full(n, 0.5), "pct_liqS_4": np.full(n, np.nan)}
    ft["z_bar"][5], ft["pct_doi_90"][5] = 2.5, 0.05          # an up cascade bar (short squeeze) at bar 5
    ft["z_bar"][12], ft["pct_doi_90"][12] = -3.0, 0.02       # a down cascade bar (long flush) at bar 12
    bl, bs = K.f1_masks(ft, 24, 0.10, 2.0)
    assert bl[5:11].all() and not bl[11] and not bl[4]       # 24h = 6 bars: blocks longs (chasing the squeeze) t = 5..10
    assert bs[12:18].all() and not bs[18] and not bs[:12].any()
    ft["pct_liqL_4"][15] = 0.95
    fl, fs = K.flag_masks(ft)
    assert fl[15] and not fs[19]                             # NaN never flags
    sl, ss = K.shift_masks(np.arange(n, dtype=np.int64) * DAY, (bl, bs), 3)
    assert sl[8] and not sl[5]


def test_shuffle_masks_preserves_counts():
    cms, cl, s, sig, path = _synthetic(n=6 * 120)
    rng = np.random.default_rng(0)
    bl, bs = rng.random(len(cms)) < 0.05, rng.random(len(cms)) < 0.05
    bl &= ~bs
    vol = np.full(len(cms), 0.01) + np.linspace(0, 0.01, len(cms))
    x, y = K.shuffle_masks(cms, (bl, bs), s, vol, np.random.default_rng(1))
    assert x.sum() <= bl.sum() and y.sum() <= bs.sum() and (x.sum() + y.sum()) > 0.8 * (bl.sum() + bs.sum())


def test_liq_near_desk_semantics():
    # 3 bars of 4h; OI rises in bar 1 only, at typical price 100; price then sits at 100 -> 50x long liq at 98.5 (1.5 %).
    cms = np.array([4, 8, 12], dtype=np.int64) * H
    ts = np.arange(0, 12, dtype=np.int64) * H
    c = np.full(12, 100.0)
    path = {"ts": ts, "o": c, "h": c, "l": c, "c": c}
    oi = np.array([10.0, 20.0, 20.0])
    close = np.full(3, 100.0)
    out = D.liq_near(cms, close, np.full(3, 0.01), path, oi, m_list=(2.0,))
    # 10 base x 100 USD = 1,000 USD opened; each side 500; per leverage 166.7; within 2 sigma (2 %): only 50x (1.5 %)
    assert math.isclose(out["liqL_2"][2] * 20 * 100, 1000 * 0.5 / 3, rel_tol=1e-9)
    assert math.isclose(out["liqL_all"][2] * 2000, 500, rel_tol=1e-9)
    # a dip through 98.5 removes the 50x long lot
    path2 = dict(path, l=np.where(ts == 9 * H, 98.0, c))
    out2 = D.liq_near(cms, close, np.full(3, 0.01), path2, oi, m_list=(2.0,))
    assert out2["liqL_2"][2] == 0.0 and math.isclose(out2["liqL_all"][2] * 2000, 500 * 2 / 3, rel_tol=1e-9)


def test_tqr_removed():
    base = [{"sym": "A", "side": 1, "entry_ms": i, "r": float(i)} for i in range(10)]
    var = [{"sym": "A", "side": 1, "entry_ms": i, "r": float(i)} for i in range(9)]       # the best trade (r 9) removed
    o = K.tqr_removed(base, var)
    assert o["n_top"] == 2 and math.isclose(o["TQR_removed"], 9 / 17)
