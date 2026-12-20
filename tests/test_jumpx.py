"""JUMPX: event detection, windows, outcomes / first passage, trade aggregation and statistics helpers."""

from __future__ import annotations

import gzip
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research import jumpx_data as J
from ai_trader.research import jumpx_feat as F
from ai_trader.research import jumpx_stats as T

M5 = J.M5


def ms(*a) -> int:
    return int(datetime(*a, tzinfo=UTC).timestamp() * 1000)


def bars(closes, start, opens=None, highs=None, lows=None):
    n = len(closes)
    c = np.asarray(closes, float)
    o = np.asarray(opens if opens is not None else np.r_[c[0], c[:-1]], float)
    h = np.asarray(highs if highs is not None else np.maximum(o, c), float)
    lo = np.asarray(lows if lows is not None else np.minimum(o, c), float)
    return pl.DataFrame({"ts": start + np.arange(n, dtype=np.int64) * M5, "open": o, "high": h, "low": lo, "close": c,
                         "volume": np.ones(n), "turnover": np.ones(n)})


def test_windows_and_sunday_close():
    assert J.window_of(ms(2026, 12, 11, 11, 55)) == "WKDY"      # Friday before noon
    assert J.window_of(ms(2026, 12, 11, 12, 0)) == "WKND"
    assert J.window_of(ms(2026, 12, 13, 17, 55)) == "WKND"
    assert J.window_of(ms(2026, 12, 13, 18, 0)) == "OTHER"
    assert J.window_of(ms(2026, 12, 14, 0, 0)) == "WKDY"
    # Sunday 20:00 New York in December = 01:00 UTC Monday; in July (EDT) = 00:00 UTC Monday
    assert J.sunday_close_ms(ms(2026, 12, 11, 15, 0)) == ms(2026, 12, 14, 1, 0)
    assert J.sunday_close_ms(ms(2026, 7, 4, 15, 0)) == ms(2026, 7, 6, 0, 0)
    assert J.week_id(ms(2026, 12, 11, 15, 0)) == J.week_id(ms(2026, 12, 13, 17, 0))


def test_detect_first_crossing_and_skip():
    d0 = ms(2026, 3, 2)
    # day open 100; closes 105, 109 (B1 at 109 >= 8), 111 (B2), 125 (jumps over B3 and B4 -> skipped; B5 at >= 20)
    k = bars([105, 109, 111, 125, 111, 112], d0, opens=[100, 105, 109, 111, 125, 111])
    ev = J.detect("XUSDT", k)
    by = {e["band"]: e for e in ev}
    assert by["B1"]["t0"] == d0 + 2 * M5 and not by["B1"]["skipped"]
    assert by["B2"]["t0"] == d0 + 3 * M5 and not by["B2"]["skipped"]
    assert by["B3"]["skipped"] and by["B4"]["skipped"]
    assert by["B5"]["t0"] == d0 + 4 * M5 and not by["B5"]["skipped"]
    assert math.isclose(by["B2"]["ret_day"], 0.11)
    assert len([e for e in ev if e["band"] == "B2"]) == 1          # one event per band per day


def test_first_passage_and_outcomes():
    p0 = 100.0
    h = np.array([101, 104, 106, 103.0])
    lo = np.array([99, 99, 100, 90.0])
    o = np.array([100, 101, 103, 105.0])
    assert F.first_passage(o, h, lo, p0, 0.05) == (1, 2)          # +5 % log = 105.13 reached at bar 2
    assert F.first_passage(o, h, lo, p0, 0.20)[0] == 0
    s, j = F.first_passage(np.array([100.0]), np.array([110.0]), np.array([90.0]), p0, 0.05)
    assert s == 2 and j == 0
    assert F.resolve_by_open(100, 110, 99) == -1 and F.resolve_by_open(100, 101, 90) == 1
    t0 = ms(2026, 3, 6, 12, 0)
    n = 12 * 24 * 3
    c = 100 * np.exp(np.linspace(0, 0.1, n))
    k = bars(c, t0)
    r = F.outcome_row(k["ts"].to_numpy(), k["open"].to_numpy(), k["high"].to_numpy(), k["low"].to_numpy(), c, t0, J.sunday_close_ms(t0))
    assert r["p0"] == pytest.approx(c[0])
    assert r["mfe_24"] > 0 and r["mae_24"] == pytest.approx(0.0, abs=1e-12)
    assert r["r_1"] == pytest.approx(math.log(c[11] / c[0]))
    assert r["fp_3_raw"] == 1
    assert 0 <= r["gb"] <= 1
    # 24 h window cut by the end of the data -> None
    assert F.outcome_row(k["ts"].to_numpy()[:100], k["open"].to_numpy()[:100], k["high"].to_numpy()[:100], k["low"].to_numpy()[:100],
                         c[:100], t0, -1) is None


def test_hourly_sigma_uses_past_only():
    t0 = ms(2026, 3, 9)
    n = 12 * 24 * 8
    rng = np.random.default_rng(1)
    lc = np.cumsum(rng.normal(0, 0.01, n))
    cms = t0 - (n - 1 - np.arange(n)) * M5
    s1 = F.hourly_sigma(cms, lc, t0)
    lc2 = lc.copy()
    cms2 = np.r_[cms, t0 + M5]
    lc2 = np.r_[lc2, lc[-1] + 5.0]                       # a huge move after t0 must not matter
    assert F.hourly_sigma(cms2, lc2, t0) == pytest.approx(s1)


def test_aggregate_trades(tmp_path):
    d0 = ms(2026, 3, 7)
    rows = ["timestamp,symbol,side,size,price,tickDirection,trdMatchID,grossValue,homeNotional,foreignNotional"]
    for i in range(1000):
        t = d0 / 1000 + i * 60
        rows.append(f"{t},XUSDT,{'Buy' if i % 3 else 'Sell'},2,{10 + i * 0.01},PlusTick,x,0,2,0")
    p = tmp_path / "x.csv.gz"
    with gzip.open(p, "wb") as f:
        f.write(("\n".join(rows) + "\n").encode())
    t_a, t_b = d0 + 100 * 60_000, d0 + 500 * 60_000
    out = {r["t0"]: r for r in J.aggregate_trades(p, d0, [t_b, t_a], chunk=4096)}
    i = np.arange(101)
    buy = np.sum([(2 * (10 + k * 0.01)) for k in i if k % 3])
    sell = np.sum([(2 * (10 + k * 0.01)) for k in i if not k % 3])
    assert out[t_a]["buy_usd"] == pytest.approx(buy) and out[t_a]["sell_usd"] == pytest.approx(sell)
    assert out[t_b]["n_buy"] + out[t_b]["n_sell"] == 501


def test_stats_helpers():
    assert T.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    y = np.r_[np.ones(60), np.zeros(40)]
    g = np.repeat(np.arange(20), 5)
    r = T.cluster_mean(y, g, 0.5)
    assert r["mean"] == pytest.approx(0.6) and r["G"] == 20 and r["p_gt"] < 0.5
    s = T.cluster_sign(np.r_[np.full(70, 0.01), np.full(30, -0.01)], g)
    assert s["mean"] == pytest.approx(0.7) and s["median"] > 0
    wk = np.repeat(np.arange(10), 4)
    t0 = wk * 7 * 86_400_000 + np.tile(np.arange(4), 10) * 3_600_000
    folds = T.week_folds(wk, t0, k=5)
    for tr, te in folds:
        assert not set(wk[tr]) & set(wk[te])
        assert np.all((t0[tr] < t0[te].min() - 3 * 86_400_000) | (t0[tr] > t0[te].max() + 3 * 86_400_000))
    assert T.pinball(np.array([1.0]), np.array([0.0]), 0.9)[0] == pytest.approx(0.9)


def test_never_spy():
    with pytest.raises(ValueError):
        J.refuse_spy(["SPYUSDT"])


def test_smooth_qr_matches_quantile():
    rng = np.random.default_rng(3)
    n = 4000
    x = rng.normal(size=(n, 2))
    y = 1.0 + 2.0 * x[:, 0] + rng.standard_t(4, n) * (1 + 0.5 * (x[:, 1] > 0))
    b = T.smooth_qr(y, x, 0.5)
    assert b[1] == pytest.approx(2.0, abs=0.1) and b[0] == pytest.approx(1.0, abs=0.15)
    b9 = T.smooth_qr(y, x, 0.9)
    q = b9[0] + x @ b9[1:]
    assert np.mean(y <= q) == pytest.approx(0.9, abs=0.02)
