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
