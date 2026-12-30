"""FEEDQA offline tests (no lake, no network): the implied-vol word, agreement and its bootstrap, the Fear & Greed design,
the verdict logic and the guards."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.feedqa import common as C
from ai_trader.research.feedqa import data as DA
from ai_trader.research.feedqa import later as LT
from ai_trader.research.feedqa import run as R


def test_pct_and_word_match_live_rules():
    from ai_trader.live import players as P

    rng = np.random.default_rng(0)
    for _ in range(50):
        x = np.round(rng.standard_normal(int(rng.integers(1, 200))), 1)
        assert DA.pct(x, float(x[-1])) == P._pct(x, float(x[-1]))
    assert P.PATTERN_RULES["dvol_high_pct"] == C.HI and P.PATTERN_RULES["dvol_low_pct"] == C.LO
    assert DA.word(0.90) == "high" and DA.word(0.10) == "low" and DA.word(0.5) == "" and DA.word(None) == ""


def test_window_pct_respects_known_and_window():
    h = 3_600_000
    ev = np.arange(0, 200 * 24) * h
    kn = ev + h + 2000
    val = np.arange(len(ev), dtype=float)
    a = int(ev[-1])                      # the last two bars are not known yet (known = close + 2 s)
    ts, lv, p = DA.window_pct(ev, kn, val, a)
    assert ts == ev[-3] and lv == val[-3] and p == pytest.approx((90 * 24 - 0.5) / (90 * 24), abs=1e-3)
    assert DA.window_pct(ev, kn, val, -1) == (None, None, None)


def test_agreement_counts_only_word_days():
    a = ["high", "", "low", "", ""]
    b = ["high", "low", "low", "", ""]
    ag, n = DA.agreement(a, b)
    assert n == 3 and ag == pytest.approx(2 / 3)
    assert DA.agreement(["", ""], ["", ""]) == (None, 0)


def test_bootstrap_identical_and_shapes():
    rng = np.random.default_rng(1)
    w = np.array(["high", "", "low"] * 30, dtype=object)
    bt = DA.boot_agreement(w, w, 20, 200, rng)
    assert np.nanmin(bt) == 1.0
    idx = DA.block_starts(95, 20, rng, 7)
    assert idx.shape == (7, 95) and idx.min() >= 0 and idx.max() <= 94
    assert DA.kappa(w, w) == pytest.approx(1.0)


def _frames(days: int = 200):
    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    rows = []
    for i in range(days * 24):
        t = t0 + timedelta(hours=i)
        rows.append({"entity": "BTC", "series_id": "dvol_close", "event_ts": t, "value": 50 + np.sin(i / 300), "known_ts": t + timedelta(hours=1, seconds=2)})
    dv = pl.DataFrame(rows)
    srows = []
    for i in range(days):
        t = t0 + timedelta(days=i, hours=8)
        srows.append({"entity": "BTC", "series_id": "iv_atm_30", "event_ts": t, "value": 0.5 + 0.01 * np.sin((i * 24 + 7) / 300), "known_ts": t + timedelta(minutes=1)})
    return dv, pl.DataFrame(srows)


def test_daily_words_alignment_and_same_series_agreement():
    dv, sv = _frames()
    w = DA.daily_words(dv, sv, "BTC", "iv_atm_30", date(2025, 4, 15), date(2025, 7, 1))
    assert all(x["ok"] for x in w)
    ag, n = DA.agreement([x["w_dvol"] for x in w], [x["w_dvol"] for x in w])
    assert n == 0 or ag == 1.0
    assert all(x["dvol_pct"] is not None and x["svi_pct"] is not None for x in w)


def test_btc_features_and_design_lag():
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(200)]
    close = np.exp(0.01 * np.arange(200))
    f = DA.btc_features(days, close)
    d = days[150]
    assert f[d]["r30"] == pytest.approx(0.30) and f[d]["r7"] == pytest.approx(0.07) and f[d]["dd90"] == pytest.approx(0.0)
    fng = pl.DataFrame({"event_ts": [datetime(2020, 6, 1, tzinfo=UTC)], "value": [42.0]})
    r1 = DA.fng_design(fng, f, 1)
    assert r1[0]["r30"] == f[date(2020, 5, 31)]["r30"]


def test_ols_r2_and_ar1():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((500, 2))
    assert DA.ols_r2(X @ np.array([1.0, 2.0]) + 3, X) == pytest.approx(1.0)
    y = DA.ar1_sim(20000, 0.9, rng)
    assert DA.ar1_phi(y) == pytest.approx(0.9, abs=0.02)
    fit = DA.ols_fit(X[:, 0] + rng.standard_normal(500), X, lags=5)
    assert len(fit["se_hac"]) == 3 and fit["n"] == 500


def test_verdict_logic():
    def cell(p, f):
        return {"pass": p, "fail": f}

    cells = {f"{c}_{e}": cell(True, False) for c in C.COINS for e in C.DVOL_ERAS}
    assert R.dvol_verdicts(cells) == {"IS": "supports", "HO": "supports"}
    cells["ETH_E2"] = cell(False, True)
    assert R.dvol_verdicts(cells)["IS"] == "contradicts"
    cells["ETH_E2"] = cell(False, False)
    assert R.dvol_verdicts(cells) == {"IS": "inconclusive", "HO": "inconclusive"}
    good = {"days": 150, "pass": True, "fail": False}
    assert LT.verdict({"BTC": good, "ETH": good}) == "supports"
    assert LT.verdict({"BTC": good, "ETH": {**good, "days": 10}}) == "inconclusive"


def test_later_refuses_early_and_guards():
    with pytest.raises(SystemExit):
        LT.read(now=datetime(2027, 7, 5, tzinfo=UTC))
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    assert C.is_opt_path(C.ROOT / "data" / "research" / "options" / "btc_2020-01.parquet")
    assert not C.is_opt_path(C.ROOT / "data" / "research" / "optw1" / "x.parquet")
    assert C.era_of(date(2026, 7, 1), C.DVOL_ERAS) == "HO" and C.era_of(date(2021, 6, 21), C.DVOL_ERAS) is None


def test_parse_instrument_and_needs():
    from ai_trader.research.feedqa import dchecks as DC

    assert DC.parse_instrument("BTC-27DEC24-100000-C") == (date(2024, 12, 27), 100000.0, "C")
    assert DC.parse_instrument("ETH-5JAN25-3400-P") == (date(2025, 1, 5), 3400.0, "P")
    assert DC.parse_instrument("BTC-PERPETUAL") is None
    by = {"H-A1": {"id": "H-A1", "status": "blocked", "note": "waiting_for_key since 2026-12-08"},
          "H-B1": {"id": "H-B1", "status": "blocked", "note": None, "read_rule": "as H-A1"},
          "H-C1": {"id": "H-C1", "status": "read", "note": "x"},
          "H-D1": {"id": "H-D1", "status": "blocked", "note": "blocked with H-A1 (same feed)"}}
    assert DC.needs_of(by["H-A1"], by) == "LLM API key (user)"
    assert DC.needs_of(by["H-B1"], by) == "LLM API key (user)"
    assert DC.needs_of(by["H-C1"], by) == "resolved (read or void)"
    assert DC.needs_of(by["H-D1"], by) == "LLM API key (user)"
