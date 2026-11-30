"""Tests for ai_trader.research.xg (agent XG, the Bybit gold complex)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pytest

from ai_trader.research import xg


def ms(s: str) -> int:
    return int(datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp() * 1000)


def test_rest_refuses_non_public_paths():
    r = xg.Rest(get_raw=lambda u: b'{"retCode":0,"result":{}}')
    for p in ("/v5/order/create", "/v5/position/list", "/v5/account/wallet-balance", "/v5/market/../order/create"):
        with pytest.raises(xg.PublicError):
            r.get(p)
    assert r.get("/v5/market/tickers", category="linear") == {}


def test_klines_paging_and_parse():
    seen = []

    def fake(url: str) -> bytes:
        from urllib.parse import parse_qs, urlparse
        q = parse_qs(urlparse(url).query)
        s, e = int(q["start"][0]), int(q["end"][0])
        seen.append((s, e))
        rows = [[str(t), "1", "2", "0.5", "1.5", "3", "4"] for t in range(e, s - 1, -60_000)]  # newest first
        return json.dumps({"retCode": 0, "result": {"list": rows}}).encode()

    r = xg.Rest(min_gap=0.0, get_raw=fake)
    t0 = ms("2026-11-01T00:00:00")
    df = xg.klines(r, "XAUUSDT", "last", t0, t0 + 2500 * 60_000, workers=1)
    assert df.height == 2501
    assert df["ts"].is_sorted() and df["ts"].n_unique() == 2501
    assert len(seen) == 3 and all(e - s <= 999 * 60_000 for s, e in seen)
    assert df["turnover"][0] == 4.0


def test_gold_calendar_new_york_time():
    # winter (EST): break 22:00-23:00 UTC; reopen Sunday 23:00 UTC
    t = [ms("2026-11-29T22:59:00"), ms("2026-11-29T23:00:00"), ms("2026-11-30T21:59:00"), ms("2026-11-30T22:00:00"),
         ms("2026-11-30T23:00:00"), ms("2026-12-04T21:59:00"), ms("2026-12-04T22:00:00"), ms("2026-12-05T12:00:00")]
    assert xg.gold_open(np.array(t)).tolist() == [False, True, True, False, True, True, False, False]
    # summer (EDT): break 21:00-22:00 UTC; Friday close 21:00 UTC; Sunday reopen 22:00 UTC
    t = [ms("2026-07-06T20:59:00"), ms("2026-07-06T21:00:00"), ms("2026-07-06T22:00:00"), ms("2026-07-10T21:00:00"),
         ms("2026-07-12T21:59:00"), ms("2026-07-12T22:00:00")]
    assert xg.gold_open(np.array(t)).tolist() == [True, False, True, False, False, True]


def test_session_day_starts_at_18_et():
    wd, hm, sday = xg.ny_parts(np.array([ms("2026-11-29T23:00:00"), ms("2026-11-30T21:59:00"), ms("2026-11-30T23:00:00")]))
    assert sday[0] == sday[1] and sday[2] == sday[1] + 1
    assert hm[0] == 18 * 60 and wd[0] == 7


def test_stale_runs():
    x = np.array([1, 1, 1, 2, 3, 3, 3, 3, 4.0])
    assert xg.stale_runs(x, 3).tolist() == [True, True, True, False, True, True, True, True, False]


def test_maker_first_needs_trade_through():
    c = np.array([100.0, 100.0, 100.0, 99.0])
    h = np.array([100.0, 100.0, 100.0, 100.0])
    l = np.array([100.0, 100.0, 100.0, 98.0])
    f = xg.maker_first(h, l, c, 0, +1, window=5)
    assert f is not None and f.t == 3 and f.px == 100.0 and f.maker
    assert xg.maker_first(h, l, c, 0, +1, window=2) is None  # touching the limit is not a fill
    assert xg.maker_first(h, l, c, 0, -1, window=5) is None


def test_trailing_mean_sd_is_point_in_time():
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    v = np.ones(200, bool)
    v[::7] = False
    m, s = xg.trailing_mean_sd(x, v, 20, 10)
    idx = np.flatnonzero(v)
    for j in (15, 50, 150):
        t = idx[j]
        past = x[idx[max(0, j - 19): j + 1]]
        assert m[t] == pytest.approx(past.mean())
        assert s[t] == pytest.approx(past.std(ddof=1))
    x2 = x.copy()
    x2[idx[60]:] += 100  # changing the future must not change the past
    m2, _ = xg.trailing_mean_sd(x2, v, 20, 10)
    assert np.allclose(m[: idx[60]], m2[: idx[60]], equal_nan=True)
    assert np.isnan(m[~v]).all()


def test_funding_window_and_sign():
    ts = np.arange(0, 10) * 3_600_000
    rates = {0: 1e-4, 4 * 3_600_000: 2e-4, 8 * 3_600_000: -1e-4}
    # long from t=0 to t=8h: open over the 4h and 8h prints (not the 0h print at entry)
    assert xg.funding_bp(ts, rates, 0, 8) == pytest.approx(-(2.0 - 1.0))


def test_spread_rule_planted_reversion_and_fees():
    n = 3000
    ts = np.arange(n, dtype=np.int64) * 60_000
    rng = np.random.default_rng(3)
    b = 3000 * np.exp(np.cumsum(rng.normal(0, 1e-5, n)))
    s = np.zeros(n)
    s[1500:1530] = -40.0  # XAUT 40 bp cheap for 30 minutes, then back
    a = b * np.exp(s / 1e4 + rng.normal(0, 2e-6, n))
    jitter = 1e-6
    A = xg.Leg("XAUTUSDT", a * (1 + 3 * jitter), a * (1 - 3 * jitter), a)
    B = xg.Leg("XAUUSDT", b * (1 + 3 * jitter), b * (1 - 3 * jitter), b)
    tr = xg.simulate_spread_rule(ts, A, B, np.ones(n, bool), window=600, min_n=300, hurdle=12.25)
    assert len(tr) == 1
    t = tr[0]
    assert t.side == 1 and 1500 <= t.t_sig < 1530 and t.reason == "revert"
    assert t.gross > 30
    assert t.fees == pytest.approx(4 * 2.0)  # all four fills maker
    assert t.net == pytest.approx(t.gross - t.fees)


def test_cluster_bootstrap_and_holm():
    x = np.array([1.0, 2, 3, 4, 5, 6])
    r = xg.cluster_boot_mean(x, np.array([0, 0, 1, 1, 2, 2]), B=500)
    assert r["mean"] == pytest.approx(3.5) and r["clusters"] == 3 and r["p_gt0"] < 0.01
    h = xg.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"]["reject"] and not h["b"]["reject"] and not h["c"]["reject"]
    assert h["a"]["p_holm"] == pytest.approx(0.03)
    bh = xg.bh({"a": 0.01, "b": 0.04, "c": 0.03})
    assert all(v["reject"] for v in bh.values())


def test_segments():
    seg = xg.segment_of(np.array([ms("2026-06-30T23:59:00"), ms("2026-07-01T00:00:00"), ms("2026-11-29T23:00:00")]))
    assert seg.tolist() == ["llm_in_sample", "clean_holdout", "forward"]


def _stage2():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import xg_stage2  # noqa: PLC0415
    return xg_stage2


def test_hy_peak_finds_a_planted_lead():
    S = _stage2()
    rng = np.random.default_rng(7)
    ta = np.cumsum(rng.integers(50, 400, size=4000)).astype(np.int64)
    pa = 3000 * np.exp(np.cumsum(rng.normal(0, 1e-4, size=len(ta))))
    tb = ta + 500                                   # B copies A's price 500 ms later
    num, sxx, syy = S.hy_parts(ta, pa, tb, pa.copy(), S.LAGS)
    assert int(S.LAGS[int(np.argmax(num))]) == 500  # positive lag = A (XAUUSDT) first


def test_vecm_information_share_favours_the_efficient_leg():
    S = _stage2()
    rng = np.random.default_rng(11)
    n = 6000
    m = np.cumsum(rng.normal(0, 1e-4, n))           # efficient price
    p1 = m + rng.normal(0, 1e-6, n)                 # leg 1 = efficient price
    p2 = np.concatenate([[0.0, 0.0], m[:-2]]) + rng.normal(0, 2e-5, n)  # leg 2 follows 2 steps late, noisier
    r = S.vecm_is(p1, p2, maxlag=4)
    assert r["is_mid"] > 0.8 and r["is_lo"] <= r["is_hi"]
