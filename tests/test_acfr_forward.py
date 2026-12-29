"""Tests for the H-ACFR-F4 paper shadow (offline: synthetic klines through an injected GET; no network)."""

from __future__ import annotations

import json
import math
import urllib.parse

import numpy as np
import pytest

from ai_trader.research.acfr import data as D
from ai_trader.research.acfr import forward as F
from ai_trader.research.acfr import p3vol as PV

DAY = 86_400_000


def px(t: int) -> float:
    k = t // 300_000
    return 100.0 * math.exp(0.003 * math.sin(k / 5.0) + 0.002 * math.cos(k / 11.0) + 0.001 * math.sin(k / 97.0))


def fake_get(url: str) -> bytes:
    u = urllib.parse.urlparse(url)
    q = dict(urllib.parse.parse_qsl(u.query))
    assert "bybit" in u.netloc and u.path == "/v5/market/kline"
    s, e, iv = int(q["start"]), int(q["end"]), q["interval"]
    step = DAY if iv == "D" else F.M5
    ts = [t for t in range(s - s % step, e + 1, step) if t >= s]
    rows = [[str(t), "0", "0", "0", str(px(t + step - 60_000) * (1 + 0.01 * math.sin(t / DAY))), "0", "0"] for t in ts]
    return json.dumps({"retCode": 0, "result": {"list": rows[::-1]}}).encode()


def test_whitelist_blocks_other_paths():
    h = F.Http(get_raw=fake_get, min_gap=0)
    with pytest.raises(PermissionError):
        h.get(F.BYBIT, "/v5/order/create", {})


def test_profile_from_matches_weekly_profile():
    rng = np.random.default_rng(0)
    ts = D.T0_MS + 4 * DAY + np.arange(24 * 7 * 12, dtype=np.int64) * F.HOUR       # 12 whole weeks from a Monday
    x = rng.normal(size=len(ts)) + np.sin(np.arange(len(ts)) / 24 * 2 * np.pi)
    P, w0 = D.weekly_profile(ts, x, shape=True)
    wk, how = D.week_index(ts), D.hour_of_week(ts)
    last = wk.max()
    sel = wk < last
    s = np.bincount(how[sel], x[sel], minlength=168)
    c = np.bincount(how[sel], minlength=168).astype(float)
    assert np.allclose(F.profile_from(s, c), P[last - w0])


def test_forecast_row_equals_vectorised_p3vol_at_last_row():
    rng = np.random.default_rng(1)
    n = 800
    x = np.cumsum(rng.normal(scale=0.1, size=n)) * 0.2 + rng.normal(scale=0.3, size=n)
    origin = D.T0_MS + 300 * DAY
    P = rng.normal(scale=0.2, size=168)
    p = {"har_b": [0.1, 0.4, 0.3, 0.2], "har_c": 0.05, "H_all": 0.06, "H_g": {"0": 0.07, "1": 0.05, "2": None}, "c1": 0.01,
         "c_single": 0.02, "c_g": {"0": 0.03, "1": None, "2": 0.04}}
    lss = math.log(np.exp(P[D.hour_of_week(origin + np.arange(24, dtype=np.int64) * F.HOUR)]).sum())
    u = np.exp(x)
    Xh = np.r_[1.0, [np.log(PV.back_mean(u, w)[-1]) for w in PV.HAR_W[24]]]
    har = Xh @ np.array(p["har_b"]) + p["har_c"] + lss
    for g2, Hexp, cexp in ((0, 0.07, 0.03), (1, 0.05, 0.02), (2, 0.06, 0.04)):
        r = F.forecast_row(x, origin, P, g2, p)
        kp = PV.kernel_info(x, PV.gjr_wbar(Hexp, 24))[-1]
        assert math.isclose(r["lf_V2"], kp + cexp + lss, rel_tol=1e-12)
        assert math.isclose(r["lf_HAR"], har, rel_tol=1e-12)
    r = F.forecast_row(x, origin, P, -1, p)
    assert math.isclose(r["lf_V2"], PV.kernel_info(x, PV.gjr_wbar(0.06, 24))[-1] + 0.01 + lss, rel_tol=1e-12)


def test_forecast_ignores_the_future():
    """The forecast at row i from x[: i + 1] equals the vectorised p3vol value at row i of a longer array (future present)."""
    rng = np.random.default_rng(2)
    x = rng.normal(scale=0.3, size=900)
    p = {"har_b": [0.0, 0.5, 0.3, 0.2], "har_c": 0.0, "H_all": 0.06, "H_g": {"0": 0.07}, "c1": 0.0, "c_single": 0.0, "c_g": {"0": 0.0}}
    P = np.zeros(168)
    i = 799
    r = F.forecast_row(x[: i + 1], D.T0_MS, P, 0, p)
    kp_full = PV.kernel_info(x, PV.gjr_wbar(0.07, 24))[i]
    u = np.exp(x)
    har_full = np.r_[1.0, [np.log(PV.back_mean(u, w)[i]) for w in PV.HAR_W[24]]] @ np.array(p["har_b"])
    lss = math.log(24.0)
    assert math.isclose(r["lf_V2"], kp_full + lss, rel_tol=1e-12) and math.isclose(r["lf_HAR"], har_full + lss, rel_tol=1e-12)


def synthetic_frozen(sym: str, w_edge: int) -> dict:
    P = {str(w): [0.0] * 168 for w in range(w_edge - 5, w_edge + 1)}
    return {"fits": {sym: {"har_b": [-1.0, 0.4, 0.3, 0.2], "har_c": 0.0, "H_all": 0.06, "H_g": {"0": 0.07, "1": 0.06, "2": 0.05},
                           "c1": 0.0, "c_single": 0.0, "c_g": {"0": 0.0, "1": 0.0, "2": 0.0},
                           "season": {"w_edge": w_edge, "base_s": [0.0] * 168, "base_c": [10.0] * 168, "P": P}}}}


def test_cycle_first_seen_idempotent_and_fills_realised(tmp_path):
    sym = "BTCUSDT"
    start = F.FORWARD_START_MS
    w_edge = int(D.week_index(np.array([F.EDGE_MS - F.HOUR]))[0])
    fz = synthetic_frozen(sym, w_edge)
    http = F.Http(get_raw=fake_get, min_gap=0)
    r0 = F.cycle(now_ms=start - 2 * F.HOUR + 300_000, http=http, root=tmp_path, frozen=fz)     # before the start: no rows
    assert r0["forecasts"] == 0 and r0["profile_weeks"] >= 1
    r1 = F.cycle(now_ms=start + 300_000, http=http, root=tmp_path, frozen=fz)
    assert r1["forecasts"] == 1, r1
    r1b = F.cycle(now_ms=start + 900_000, http=http, root=tmp_path, frozen=fz)                 # same hour: nothing new
    assert r1b["forecasts"] == 0
    rows = F.read_jsonl(tmp_path / "forecasts.jsonl")
    assert len(rows) == 1 and rows[0]["origin"] == start and rows[0]["known_ms"] == start + 300_000
    assert rows[0]["F_V2"] and rows[0]["F_HAR"] and rows[0]["g2"] in (-1, 0, 1, 2)
    F.cycle(now_ms=start + 24 * F.HOUR + 300_000, http=http, root=tmp_path, frozen=fz)
    rl = F.read_jsonl(tmp_path / "realised.jsonl")
    assert any(r["origin"] == start and r["rv"] and r["rv"] > 0 for r in rl)
    weeks = [r["week"] for r in F.read_jsonl(tmp_path / "profile.jsonl")]
    assert len(weeks) == len(set(weeks))                                                    # each week added once
    cy = F.read_jsonl(tmp_path / "cycles.jsonl")                                            # D-FRH-10: now_ms kept, ISO as_of added
    assert len(cy) == 4 and all(c["as_of"] == F.cycle_as_of(c["now_ms"]) for c in cy)
