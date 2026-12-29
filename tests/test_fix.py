"""Block FIX (8f5ec88): switch detection, windows, OI timing, bootstrap and the episode arithmetic (offline, synthetic)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.fix import common as C
from ai_trader.research.fix import study as S

H = C.H1


def _grid(start: int, spacings_h: list[int]) -> np.ndarray:
    t = [start]
    for s in spacings_h:
        t.append(t[-1] + s * H)
    return np.array(t, np.int64)


def test_detect_confirmed_and_unconfirmed():
    t0 = C.ms(2025, 3, 1)
    ts = _grid(t0, [4, 4, 4, 4, 1, 1, 1, 4, 4, 4, 4, 1, 4])
    ev = C.detect(ts)
    assert len(ev) == 2
    a, b = ev
    assert (a["m_prev"], a["m_new"]) == (240, 60) and a["tau"] == int(ts[a["i"] + 1]) and a["j"] == a["i"] + 1
    assert b["tau"] is None and b["j"] is None          # one short spacing, then back to 4 h: not confirmed


def test_detect_needs_standing_interval_and_grid():
    t0 = C.ms(2025, 3, 1)
    assert C.detect(_grid(t0, [8, 4, 8, 1, 1])) == []          # no 3 equal standing spacings
    assert C.detect(_grid(t0, [8, 8, 8, 3, 3])) == []          # 180 min is not on the grid
    assert C.detect(_grid(t0, [4, 4, 4, 8, 8])) == []          # lengthening is not an onset
    ev = C.detect(_grid(t0, [8, 8, 8, 2, 2]), n_stand=3)
    assert ev and (ev[0]["m_prev"], ev[0]["m_new"]) == (480, 120)


def test_segments():
    s = C.segment(np.array([C.ms(2024, 11, 30), C.ms(2024, 12, 1), C.ms(2026, 6, 30, 23), C.ms(2026, 7, 1), C.ms(2026, 12, 18)]))
    assert s.tolist() == ["", "IS", "IS", "HO", ""]


def test_window_sum_half_open():
    ts = np.array([0, H, 2 * H, 3 * H], np.int64)
    r = np.array([1.0, 2.0, 3.0, 4.0])
    assert S.window_sum(ts, r, 0, 2 * H) == (5.0, 2)          # (0, 2h]: excludes the print at 0, includes 2h


def test_clip_log():
    y = S.clip_log(np.array([-1.0, 0.0, 0.005, 1.0, 1e6, np.nan]))
    assert np.allclose(y, [math.log(0.01), math.log(0.01), math.log(0.01), 0.0, math.log(100), math.log(0.01)])


def _bars(n: int = 24 * 40, t0: int = C.ms(2025, 1, 1)) -> S.Bars:
    ts = t0 + np.arange(n, dtype=np.int64) * H
    c = 100 * np.exp(np.cumsum(np.full(n, 0.001)))
    oi = np.full(n, np.nan)
    oi[::4] = 1000.0 * np.exp(np.arange(len(oi[::4])) * 0.01)
    h = pl.DataFrame({"ts": ts, "open": c, "high": c * 1.001, "low": c * 0.999, "close": c, "qv": np.full(n, 1e5), "oi": oi})
    return S.Bars(h)


def test_bars_close_turnover_and_oi_timing():
    b = _bars()
    t = int(b.ts[100])
    assert b.close_at(t + H) == pytest.approx(b.c[100])             # the bar starting at t closes at t + 1 h
    assert b.close_at(t + H - 1) == pytest.approx(b.c[99])
    assert b.turnover(t - 24 * H, t) == pytest.approx(24 * 1e5)
    # OI rows every 4 h, known 4 h after their ts: at x = ts_row + 4 h exactly the row is known
    x = int(b.ts[100])                                               # 100 is a multiple of 4: an OI row at ts[100]
    assert b.oi_known(x + 4 * H) == pytest.approx(b.oi[25])
    assert b.oi_known(x + 4 * H - 1) == pytest.approx(b.oi[24])
    assert b.doi(x + 4 * H, 24 * H) == pytest.approx(0.06)           # 6 new rows of +0.01 each
    assert math.isnan(b.doi(int(b.ts[-1]), 24 * H))                  # window past the last bar


def test_tier_and_tv30():
    b = _bars()
    assert b.tv30(int(b.ts[-1])) == pytest.approx(24 * 1e5)
    assert S.band(2.4e6) == 2 and S.band(6e6) == 1 and S.band(6e7) == 0 and S.band(None) == -1


def test_boot_direction_and_clusters():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(60), 3)
    y = rng.normal(1.0, 1.0, len(g))
    r = S.boot(y, g, "median", 0.0, reps=2000)
    assert r["G"] == 60 and r["p_gt"] < 0.01 and r["p_lt"] > 0.99
    r2 = S.boot(y, g, "mean", 2.0, reps=2000)
    assert r2["p_lt"] < 0.01


def test_back_switch():
    ts = _grid(C.ms(2025, 3, 1), [4, 4, 4, 1, 1, 1, 4, 4])
    ev = C.detect(ts)[0]
    bs = S.back_switch(ts, ev["j"], ev["m_new"])
    assert bs == int(ts[7])                                          # the first 4 h spacing after the 1 h run


def test_fix4_episode_signs():
    b = _bars()
    btc = _bars()
    e = int(b.ts[24 * 35])
    ts = np.array([e - H, e + H, e + 2 * H], np.int64)
    r = np.array([-0.02, -0.02, -0.02])                               # shorts pay
    bfu = (ts.copy(), np.zeros(3))
    x = S.fix4_episode({"closed": False}, (ts, r), b, btc, bfu, {}, e, -1.0, None)
    assert x is not None
    assert x["fund"] == pytest.approx(0.04)                          # the long receiver gets 2 x 2 %
    assert x["price"] == pytest.approx(24 * 0.001)                   # long, price +0.1 %/h for 24 h
    assert x["beta"] == pytest.approx(0.0, abs=1e-9) or x["beta"] >= 0   # constant returns: beta undefined -> clipped / 1.0
    assert x["net"] == pytest.approx(x["price"] + x["hedge"] + x["fund"] + x["fund_hedge"] - x["cost"])
    assert x["X"] == pytest.approx(x["net"] - x["tbill"])


def test_later_read_refuses_early_and_without_fresh_data():
    from datetime import date

    from ai_trader.research.fix import later as L

    with pytest.raises(SystemExit):
        L.read(C.ms(2028, 1, 1), today=date(2027, 7, 14))
    with pytest.raises(SystemExit):
        L.read(C.ms(2026, 12, 18, 16), today=date(2027, 8, 1))     # altwk ends 2026-12-18: refresh needed first
