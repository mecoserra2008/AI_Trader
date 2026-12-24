"""INTAKE1 unit tests (synthetic data only)."""

from datetime import date

import numpy as np

from ai_trader.research.intake1 import ndx
from ai_trader.research.intake1.x6 import cost_frac, daily_atr, next_finite, zigzag_trades


def _path(points, step=1.0):
    out = []
    for a, b in zip(points[:-1], points[1:], strict=True):
        n = int(abs(b - a) / step)
        out += list(np.linspace(a, b, n, endpoint=False))
    out.append(points[-1])
    return np.array(out)


def test_zigzag_swing_high_then_breakout_long():
    # up to 110, down to 100 (confirms swing high 110 at k*ATR = 5), up to 120 -> long triggered at 110
    p = _path([100, 110, 100, 120])
    atr = np.full(len(p), 0.05)          # 5 % of ~100 -> threshold ~5 points
    tr, n_hi, n_lo = zigzag_trades(p, p, p, atr, 1.0)
    longs = [t for t in tr if t[1] == 1]
    assert n_hi >= 1
    assert longs and abs(longs[0][2] - 110) < 1.01
    j = longs[0][0]
    assert p[j] >= 110 - 1e-9 and p[j - 1] < 110


def test_zigzag_no_trade_before_confirmation():
    p = _path([100, 103, 101, 104])      # moves smaller than the threshold: no swing confirmed, no trade
    atr = np.full(len(p), 0.05)
    tr, n_hi, n_lo = zigzag_trades(p, p, p, atr, 1.0)
    assert tr == [] and n_hi == 0


def test_each_swing_traded_once():
    p = _path([100, 110, 100, 115, 108, 116])
    atr = np.full(len(p), 0.05)
    tr, _, _ = zigzag_trades(p, p, p, atr, 1.0)
    fills = [round(t[2], 6) for t in tr if t[1] == 1]
    assert len(fills) == len(set(fills))


def test_daily_atr_is_known_from_prior_days_only():
    ms = np.arange(0, 40 * 1440, dtype=np.int64) * 60_000
    rng = np.random.default_rng(0)
    c = 100 + np.cumsum(rng.normal(0, 0.05, len(ms)))
    A = {"O": c, "H": c + 0.02, "L": c - 0.02, "C": c}
    a1 = daily_atr(ms, A)
    c2 = c.copy()
    c2[30 * 1440:] += 50                 # change the future: ATR known on days <= 30 must not change
    A2 = {"O": c2, "H": c2 + 0.02, "L": c2 - 0.02, "C": c2}
    a2 = daily_atr(ms, A2)
    np.testing.assert_array_equal(a1[: 31 * 1440][np.isfinite(a1[: 31 * 1440])], a2[: 31 * 1440][np.isfinite(a1[: 31 * 1440])])


def test_next_finite_and_costs():
    C = np.array([1.0, np.nan, np.nan, 2.0, np.nan])
    assert next_finite(C).tolist() == [0, 3, 3, 3, -1]
    c = cost_frac(("bpsx", 5.5e-4, 0.5e-4, 2e-4), np.array([100.0]), True)
    assert abs(c[0] - 8e-4) < 1e-12


def test_ndx_membership_known_changes():
    assert "TSLA" in ndx.members(date(2020, 9, 1))
    assert "WMT" in ndx.members(date(2026, 1, 21)) and "AZN" not in ndx.members(date(2026, 1, 21))
    assert 95 <= len(ndx.members(date(2015, 6, 30))) <= 110


def test_forward_marker_idempotent_first_seen(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    import pandas as pd

    from ai_trader.research.intake1 import forward as F

    for k, v in {"FWD": tmp_path, "BARS": tmp_path / "bars", "MARKS": tmp_path / "m.jsonl", "TRADES": tmp_path / "t.jsonl",
                 "CYCLES": tmp_path / "c.jsonl", "FROZEN": tmp_path / "f.json", "PROXIES": {}}.items():
        monkeypatch.setattr(F, k, v)
    idx = pd.bdate_range("2026-12-20", "2027-01-08")
    s1 = pd.Series(0.01, index=idx)
    monkeypatch.setattr(F, "stream_mef", lambda: s1)
    monkeypatch.setattr(F, "stream_vix2", lambda: s1 * 2)
    now = datetime(2027, 1, 6, 23, 50, tzinfo=UTC)
    F.cycle(now)
    rows = F._jsonl(F.MARKS)
    mef = sorted(r["date"] for r in rows if r["stream"] == "MEF-F")
    assert mef[0] >= "2026-12-25" and mef[-1] == "2027-01-05"      # only START <= d < today
    # a revised series must not rewrite recorded days; a re-run adds nothing
    monkeypatch.setattr(F, "stream_mef", lambda: s1 * 100)
    F.cycle(now)
    rows2 = F._jsonl(F.MARKS)
    assert len(rows2) == len(rows)
    assert all(r["value"] == 0.01 for r in rows2 if r["stream"] == "MEF-F")
    x6 = [r for r in rows2 if r["stream"] == "X6F"]
    assert x6 and len({r["date"] for r in x6}) == len(x6)          # one X6F row per day, never duplicated


def test_verdict_3a_ho_supports_requires_is_pass():
    from ai_trader.research.intake1.common import verdict_3a

    ho_strong = {"n": 100, "mean": 0.01, "nw_t": 3.0, "p_one": 0.001}
    is_weak = {"n": 500, "mean": 0.001, "nw_t": 0.5, "p_one": 0.31}
    is_pass = {"n": 500, "mean": 0.01, "nw_t": 2.0, "p_one": 0.02}
    is_neg = {"n": 500, "mean": -0.01, "nw_t": -3.0, "p_one": 0.999}
    ho_neg = {"n": 100, "mean": -0.01, "nw_t": -3.0, "p_one": 0.999}
    assert verdict_3a({"IS": is_weak, "HO": ho_strong}) == ("inconclusive", "inconclusive")
    assert verdict_3a({"IS": is_neg, "HO": ho_strong}) == ("contradicts", "inconclusive")
    assert verdict_3a({"IS": is_pass, "HO": ho_strong}) == ("supports", "supports")
    assert verdict_3a({"IS": is_weak, "HO": ho_neg}) == ("inconclusive", "contradicts")      # contradicts stays independent
