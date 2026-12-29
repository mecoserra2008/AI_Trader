"""Tests for the H-RVX-F paper shadow (offline: synthetic klines through an injected GET; no network)."""

from __future__ import annotations

import json
import math
import urllib.parse

import numpy as np
import pytest

from ai_trader.research import rvx_core as K
from ai_trader.research import rvx_forward as F

T0 = 1798761600000            # 2027-01-01 00:00 UTC


def px(t: int, venue: str) -> float:
    """Deterministic synthetic price path (venue-specific noise), positive."""
    k = t // 60_000
    return 100.0 * math.exp(0.002 * math.sin(k / 7.0) + (0.001 if venue == "bn" else 0.0015) * math.cos(k / 3.0))


def fake_get(url: str) -> bytes:
    u = urllib.parse.urlparse(url)
    q = dict(urllib.parse.parse_qsl(u.query))
    if "bybit" in u.netloc:
        s, e = int(q["start"]), int(q["end"])
        ts = list(range(s - s % F.M5, e + 1, F.M5))
        rows = [[str(t), "0", "0", "0", str(px(t + F.M5 - 60_000, "by")), "0", "0"] for t in ts if t >= s]
        return json.dumps({"retCode": 0, "result": {"list": rows[::-1]}}).encode()
    s, e = int(q["startTime"]), int(q["endTime"])
    ts = list(range(s - s % F.M1, e + 1, F.M1))
    return json.dumps([[t, "0", "0", "0", str(px(t, "bn")), "0", t + 59_999] for t in ts if t >= s]).encode()


def test_whitelist_blocks_other_paths():
    h = F.Http(get_raw=fake_get, min_gap=0)
    with pytest.raises(PermissionError):
        h.get(F.BYBIT, "/v5/order/create", {})


def test_hourly_rv_matches_manual():
    closes = {T0 - F.M5 + i * F.M5: px(T0 + i * F.M5, "by") for i in range(25)}
    rv = F.hourly_rv(closes, F.M5, T0, 2, 12)
    c = np.array([closes[T0 - F.M5 + i * F.M5] for i in range(25)])
    r = np.diff(np.log(c))
    assert math.isclose(rv[0], float((r[:12] ** 2).sum())) and math.isclose(rv[1], float((r[12:24] ** 2).sum()))
    closes.pop(T0 + 3 * F.M5)
    assert np.isnan(F.hourly_rv(closes, F.M5, T0, 2, 12)[0])           # 12 / 12 required


def test_features_equal_backtest_design_and_ignore_the_future():
    rng = np.random.default_rng(0)
    n = F.HIST_H
    rv_by, rv_bn = rng.lognormal(-9, 1, n), rng.lognormal(-9, 1, n)
    origin = T0 + 5 * K.HOUR
    X = F.features(origin, rv_by, rv_bn)
    org = origin - (n - 1 - np.arange(n)) * K.HOUR
    from ai_trader.research.voltf_vol import calendar_flags

    a, b = calendar_flags(org)
    D = K.designs(4, org, rv_by, rv_bn, np.zeros(n), np.zeros(n), np.column_stack([a, b]))
    assert np.allclose(X["M0"], D["M0"][-1]) and np.allclose(X["M2"], D["M2"][-1])
    assert X["M2"][1] == math.log(rv_bn[-1]) and X["M2"][48] == math.log(rv_bn[-48])


def test_cycle_logs_forecasts_then_realised(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    b0 = [0.0, 0.5, 0.3, 0.1] + [0.0] * 8
    (models / "m0_4h.json").write_text(json.dumps({"fits": {"BTCUSDT": {"b": b0, "s2": 0.3}}}))
    b2 = [0.0] + [1.0 / 48] * 48 + [0.0] * 23
    (models / "m2_4h.json").write_text(json.dumps({"b": b2, "s2": 0.4}))
    (models / "forward_symbols.json").write_text(json.dumps({"symbols": [{"bybit": "BTCUSDT", "binance": "BTCUSDT", "tier": 1}]}))
    monkeypatch.setattr(F, "MODELS", models)
    root = tmp_path / "fwd"
    now = T0 + 10 * 24 * K.HOUR + 6 * 60_000
    r1 = F.cycle(now, F.Http(get_raw=fake_get, min_gap=0), root)
    assert r1["forecasts"] == 1 and not r1["errors"]
    row = F.read_jsonl(root / "forecasts.jsonl")[0]
    assert row["origin"] == now // K.HOUR * K.HOUR and np.isfinite(row["F_M0"]) and np.isfinite(row["F_M2"])
    assert F.cycle(now + 60_000, F.Http(get_raw=fake_get, min_gap=0), root)["forecasts"] == 0          # idempotent
    r3 = F.cycle(now + 4 * K.HOUR, F.Http(get_raw=fake_get, min_gap=0), root)
    assert r3["forecasts"] == 1 and r3["realised"] == 1
    rl = F.read_jsonl(root / "realised.jsonl")[0]
    assert rl["origin"] == row["origin"] and rl["rv"] > 0
    out = F.read(root)
    assert out["status"] == "too few scored rows"
    cy = F.read_jsonl(root / "cycles.jsonl")                    # D-FRH-10: now_ms kept, ISO as_of added
    assert [c["now_ms"] for c in cy] == [now, now + 60_000, now + 4 * K.HOUR]
    assert [c["as_of"] for c in cy] == [F.cycle_as_of(c["now_ms"]) for c in cy] and cy[0]["as_of"].endswith("+00:00")


# ---------------------------------------------------------------- 2026-12-22 fix: no silent empty pages; holes refetched; audit


def test_bybit_empty_page_with_error_code_is_retried_then_raises(monkeypatch):
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky(url):
        calls["n"] += 1
        if calls["n"] == 1:
            return json.dumps({"retCode": 10006, "retMsg": "Too many visits", "result": {}}).encode()
        return fake_get(url)

    d = F.bybit_5m(F.Http(get_raw=flaky, min_gap=0), "BTCUSDT", T0, T0 + K.HOUR)
    assert len(d) == 12 and calls["n"] == 2
    bad = lambda url: json.dumps({"retCode": 10006, "result": {}}).encode()       # noqa: E731
    with pytest.raises(RuntimeError):
        F.bybit_5m(F.Http(get_raw=bad, min_gap=0, attempts=1), "BTCUSDT", T0, T0 + K.HOUR)
    with pytest.raises(RuntimeError):
        F.binance_1m(F.Http(get_raw=lambda u: json.dumps({"code": -1003, "msg": "banned"}).encode(), min_gap=0, attempts=1),
                     "BTCUSDT", T0, T0 + K.HOUR)


def test_update_refetches_a_hole(tmp_path):
    cache = F.Cache(tmp_path)
    full = {t: px(t + F.M5 - 60_000, "by") for t in range(T0, T0 + 2 * K.HOUR, F.M5)}
    holed = {t: v for t, v in full.items() if not (T0 + 20 * F.M5 <= t < T0 + 23 * F.M5)}
    cache.save("by", "BTCUSDT", holed, T0)
    d = F.update(F.Http(get_raw=fake_get, min_gap=0), cache, "by", "BTCUSDT", F.M5, T0, T0 + 2 * K.HOUR)
    assert all(t in d for t in full)


def test_audit_flags_incomplete_window_and_read_excludes_it(tmp_path, monkeypatch):
    from ai_trader.research import rvx_forward_audit as A

    models = tmp_path / "models"
    models.mkdir()
    b0 = [0.0, 0.5, 0.3, 0.1] + [0.0] * 8
    (models / "m0_4h.json").write_text(json.dumps({"fits": {"BTCUSDT": {"b": b0, "s2": 0.3}}}))
    (models / "m2_4h.json").write_text(json.dumps({"b": [0.0] + [1.0 / 48] * 48 + [0.0] * 23, "s2": 0.4}))
    (models / "forward_symbols.json").write_text(json.dumps({"symbols": [{"bybit": "BTCUSDT", "binance": "BTCUSDT", "tier": 1}]}))
    monkeypatch.setattr(F, "MODELS", models)
    root = tmp_path / "fwd"
    now = T0 + 10 * 24 * K.HOUR + 6 * 60_000
    origin = now // K.HOUR * K.HOUR

    def late_binance(url):                     # the last 2 Binance 1m bars before the origin are not published yet
        u = urllib.parse.urlparse(url)
        if "binance" in u.netloc:
            rows = json.loads(fake_get(url))
            return json.dumps([r for r in rows if r[0] < origin - 2 * F.M1]).encode()
        return fake_get(url)

    F.cycle(now, F.Http(get_raw=late_binance, min_gap=0), root)
    F.cycle(now + K.HOUR, F.Http(get_raw=fake_get, min_gap=0), root)                   # complete from here on
    lo, hi = origin - F.HIST_H * K.HOUR - F.M5, origin + 2 * K.HOUR
    fetch = {("by", "BTCUSDT"): {t: px(t + F.M5 - 60_000, "by") for t in range(lo, hi, F.M5)},
             ("bn", "BTCUSDT"): {t: px(t, "bn") for t in range(origin - 60 * K.HOUR, hi, F.M1)}}
    out = A.audit(root, fetch=fetch)
    fl = F.read_jsonl(root / "flags.jsonl")
    assert [(f["origin"], f["kind"]) for f in fl] == [(origin, "forecast")] and "contaminated" in fl[0]["reason"]
    assert len(out["contaminated_finite"]) == 1 and out["forecasts_checked"] == 2
    assert A.audit(root, fetch=fetch)["flags_written"] == 0                           # idempotent
