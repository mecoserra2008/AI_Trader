"""Offline tests for TFLATE (no lake, no data files)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research.tflate import common as C
from ai_trader.research.tflate import data as D
from ai_trader.research.tflate import later as L


def test_et_hours_across_dst():
    h = C.hour_labels([C.ms(2027, 3, 12, 14), C.ms(2027, 3, 15, 13), C.ms(2026, 11, 2, 14), C.ms(2026, 10, 30, 13)])["et_hour"]
    assert h.tolist() == [9, 9, 9, 9]


def test_holidays_2027_closed_and_weekdays():
    for d in ("2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18"):
        y, m, dd = (int(x) for x in d.split("-"))
        assert 1 <= datetime(y, m, dd).isoweekday() <= 5
        assert C.session_of([C.ms(y, m, dd, 15)])[0] == "closed_weekday"
    assert C.session_of([C.ms(2027, 6, 17, 15)])[0] == "us_cash"
    assert C.session_of([C.ms(2027, 6, 19, 15)])[0] == "weekend"


def test_session_equals_janrep_on_2026_and_jan_feb_2027():
    from ai_trader.research.janrep.common import session_of as js

    hrs = np.arange(C.ms(2026, 11, 20), C.ms(2027, 2, 20), C.H1, dtype=np.int64)
    assert (C.session_of(hrs) == js(hrs)).all()


def test_early_close_and_close_bar():
    t = np.array([C.ms(2026, 11, 27, 20), C.ms(2026, 11, 30, 20)])        # 15:00 ET on the early-close day / a full day
    lab = C.hour_labels(t)
    assert lab["et_hour"].tolist() == [15, 15] and lab["early"].tolist() == [True, False]
    B = pl.DataFrame({"sym": ["A", "A"], "ev": t, "z": [5.0, 1.0], "r2": [1e-4, 1e-4], "s2": [1e-4, 1e-4], "sess": [1, 0]})
    c = D.close_half(D.add_labels(B), C.ms(2026, 11, 1), C.ms(2026, 12, 1))
    assert c["n_close"][0] == 1 and c["c"][0] == pytest.approx(1.0)


def test_premkt_half_hours():
    t = np.array([C.ms(2026, 10, 5, h) for h in range(9, 15)])            # 05:00 .. 10:00 EDT on a Monday
    B = D.add_labels(pl.DataFrame({"sym": ["A"] * 6, "ev": t, "z": [9.0, 1.0, 2.0, 3.0, 7.0, 8.0], "r2": [1.0] * 6, "s2": [1.0] * 6, "sess": [1] * 6}))
    p = D.premkt_half(B, C.ms(2026, 10, 1), C.ms(2026, 10, 10))
    assert p["n_pre"][0] == 3 and p["p"][0] == pytest.approx(2.0) and p["p6"][0] == pytest.approx(1.0)


def test_trait_rule_and_power():
    rng = np.random.default_rng(1)
    n = 150
    z = rng.normal(size=n)
    X1, X2 = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    t = C.halves_trait(z + 0.3 * rng.normal(size=n), X1, z + 0.3 * rng.normal(size=n), X2, C.TARGET, C.CONTRA_BAR, lb_bar=C.LB_BAR, reps=200, n_perm=200)
    assert C.trait_rule(t)["verdict"] == "supports"
    t0 = C.halves_trait(rng.normal(size=n), X1, rng.normal(size=n), X2, C.TARGET, C.CONTRA_BAR, lb_bar=C.LB_BAR, reps=200, n_perm=200)
    assert C.trait_rule(t0)["verdict"] != "supports"
    assert C.power_trait(0.45, 200, 0.3, 0.1, z_lb=1.2816, k=3) > C.power_trait(0.45, 30, 0.3, 0.1, z_lb=1.2816, k=3)


def test_cluster_ratio_and_preopen_rule():
    rng = np.random.default_rng(2)
    m = 3000
    pre = rng.random(m) < 0.4
    y = np.where(pre, rng.random(m) < 0.2, rng.random(m) < 0.04).astype(float)
    r = C.cluster_ratio(y, pre, ~pre, rng.integers(0, 300, m), reps=200)
    assert 3 < r["ratio"] < 8 and r["boot"]["p05"] > 1.5 and r["analytic"]["lb95"] > 1.5
    assert D.preopen_rule({"ratio": 4.0, "decisive_lb95": 2.0, "decisive_ub95": 6.0})["verdict"] == "supports"
    assert D.preopen_rule({"ratio": 1.0, "decisive_lb95": 0.7, "decisive_ub95": 1.4})["verdict"] == "contradicts"
    assert D.preopen_rule({"ratio": 2.5, "decisive_lb95": 1.6, "decisive_ub95": 4.0})["verdict"] == "inconclusive"


def test_preopen_rows_first_passage():
    # one symbol, flat prices except a 10 % drop in the bar after the 06:00 ET open of 2027-01-05 (11:00 UTC)
    ts = np.arange(C.ms(2027, 1, 5, 0), C.ms(2027, 1, 6, 0), C.H1, dtype=np.int64)
    o = np.full(len(ts), 100.0)
    lo = o.copy()
    lo[12] = 90.0
    p = pl.DataFrame({"symbol": "A", "ts": ts, "open": o, "high": o, "low": lo, "close": o, "sig": np.full(len(ts), 0.005)})
    r = D.preopen_rows(p, C.ms(2027, 1, 4), C.ms(2027, 1, 7))
    six = r.filter(pl.col("et_hour") == 6)
    assert six["pre"][0] and six["y"][0] == pytest.approx(0.5)
    assert r.filter(pl.col("et_hour") == 12)["y"][0] == 0.0
    assert r.filter(pl.col("mid"))["et_hour"].to_list() == [10, 11, 12, 13, 14]


def test_guard_and_exclusions(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    assert "SPYUSDT" in C.EXCLUDED and "PAXGUSDT" in C.EXCLUDED and "XAUTUSDT" in C.EXCLUDED
    assert not set(C.LATER_UNIVERSE) & C.EXCLUDED and len(C.LATER_UNIVERSE) == 30


def test_later_refuses_before_read_date():
    with pytest.raises(SystemExit):
        L._gate(datetime(2027, 7, 5, 23, 59, tzinfo=UTC), allow_changed=True)


def test_later_windows_are_2027_after_registration():
    assert C.W2[0] == C.ms(2027, 1, 4) and C.W2[1] <= C.LATER_READ and C.W1[1] <= C.W2[0]
    assert C.LATER_AS_OF > C.LATER_READ


def _synthetic_tables(seed: int, syms: list[str], persist: bool) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    scale = {s: rng.uniform(0.5, 2.0) for s in syms}

    def tables(lo: int, hi: int, fresh: bool) -> dict:
        ev = np.arange(lo, hi, C.H1, dtype=np.int64)
        lab = C.hour_labels(ev)
        sess = C.session_codes(ev)
        bars, daily, days = [], [], []
        for s in syms:
            k = scale[s] if persist else rng.uniform(0.5, 2.0)
            boost = np.where(lab["et_hour"] == 9, k, 1.0)
            z = rng.normal(size=len(ev)) * boost
            bars.append(pl.DataFrame({"sym": s, "ev": ev, "z": z.astype(np.float32), "r2": (z ** 2 * 1e-4).astype(np.float32), "s2": np.full(len(ev), 1e-4, np.float32),
                                      "sess": sess, "open": (lab["et_hour"] == 9) & lab["nyse"], "et_hour": lab["et_hour"], "nyse": lab["nyse"], "early": lab["early"], "mon": lab["mon"]}))
            t = np.arange(lo, hi - C.DAY + 1, C.DAY, dtype=np.int64)
            daily.append(pl.DataFrame({"sym": s, "t": t, "s1": np.full(len(t), 0.01), "full": np.ones(len(t), bool), "rv": rng.gamma(2.0, k * 1.2e-3, len(t)),
                                       "qv": rng.uniform(1e5, 1e6, len(t)), "age_d": 100.0 + (t - lo) / C.DAY, "fs": np.full(len(t), 24.0)}))
            days.append(pl.DataFrame({"day": t, "hours": np.full(len(t), 24), "removed": np.zeros(len(t), np.int64), "filler": np.zeros(len(t), np.int64), "sym": s}))
        return {"B": pl.concat(bars), "Dd": pl.concat(daily), "days": pl.concat(days)}

    return tables(*C.W1, False), tables(*C.W2, True)


def test_later_reads_plumbing_on_synthetic_tables(monkeypatch):
    syms = list(C.LATER_UNIVERSE[:20])
    W1, T = _synthetic_tables(5, syms, persist=True)
    monkeypatch.setattr(C, "N_PERM", 200)
    g = L.read_gap(W1, T)
    assert g["n_units"] == 20 and g["verdict"] in ("supports", "inconclusive")
    c = L.read_close(W1, T)
    assert c["n_units"] == 20 and "rule" in c
    v = L.read_vov(W1, T)
    assert v["n_units"] == 20 and "parent_rule" in v
    few = L._trait(D.pair(D.gap_win(W1["B"], W1["days"], *C.W1), D.gap_win(T["B"], T["days"], *C.W2), syms[:5]), "g", ("L_cash", "lsig"), 1)
    assert few["verdict"] == "inconclusive" and few["n_units"] == 5
