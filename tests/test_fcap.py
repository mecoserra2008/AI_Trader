"""Offline tests for block FCAP (src/ai_trader/research/fcap; registered 00a45f7). No market data needed."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.fcap import common as C
from ai_trader.research.fcap import data as D


def _src(n_days: int, rates_by_day: dict, d0: int, interval_h: int = 8) -> dict:
    per = 24 // interval_h
    ev = (d0 * C.DAY + C.DAY // per * np.arange(1, n_days * per + 1)).astype(np.int64)   # first print at d0 + interval
    day = (ev - 1) // C.DAY
    rate = np.full(len(ev), C.PIN8 * interval_h / 8)
    for d, r in rates_by_day.items():
        rate[day == d0 + d] = r * interval_h / 8
    bday = np.arange(d0, d0 + n_days, dtype=np.int64)
    c = np.exp(np.linspace(0, 0.2, n_days))
    return {"f_ev": ev, "f_kn": ev + 2000, "rate": rate, "b_day": bday, "b_kn": (bday + 1) * C.DAY + 2000, "o": c, "h": c * 1.01,
            "l": c * 0.99, "c": c, "turn": np.full(n_days, 1e6), "oi_kn": ev, "oi": np.full(len(ev), 1e5), "src": "lake",
            "last_day": d0 + n_days - 1}


def test_pin_gives_zero_excess_for_every_interval():
    for iv in (1, 2, 4, 8):
        s = _src(30, {}, C.day(2024, 1, 1), iv)
        d, E, k = D.daily_excess(s["f_ev"], s["f_kn"], s["rate"])
        assert np.allclose(E[1:-1], 0.0, atol=1e-15)
        assert np.all(k <= (d + 1) * C.DAY + C.DECIDE_LAG)


def test_excess_units_and_targets_align():
    d0 = C.day(2024, 1, 1)
    # day 150: every 8h print at 0.0011 -> daily excess 3 x (0.0011 - 0.0001) = 0.0030 (extreme at 0.30 %)
    s = _src(200, {150: 0.0011, 100: 0.0004}, d0)
    p, daily = D.perp_rows("X", s, d0 * C.DAY, True)
    e = daily.filter(daily["d"] == d0 + 150)["E"][0]
    assert e == pytest.approx(0.0030)
    assert daily.filter(daily["d"] == d0 + 100)["E"][0] == pytest.approx(0.0009)
    row = {r["D"]: r for r in p.iter_rows(named=True)}
    # origins D = 144 .. 150 see the extreme day in D .. D+6; D = 143 and D = 151 do not
    for k in range(144, 151):
        assert row[d0 + k]["y_30"] == 1.0
    assert row[d0 + 143]["y_30"] == 0.0
    assert row[d0 + 151]["y_30"] == 0.0 and row[d0 + 151]["ext7_30"] == 1.0      # cool-off window sees it
    # e1 at D = 151 is the extreme day's excess (known at D 00:00:02); de vs D-4
    assert row[d0 + 151]["e1"] == pytest.approx(0.0030)
    assert row[d0 + 151]["de"] == pytest.approx(0.0030)
    # pct90 at D = 151: E_{D-1} = 0.003 is above the 89 window values (one 0.0009, the rest 0) -> 1.0
    assert row[d0 + 151]["pct90"] == pytest.approx(1.0)
    # pct90 at D = 120 (E_{D-1} = 0 ties all but the 0.0009 day): (0 + 0.5 x 88) / 89
    assert row[d0 + 120]["pct90"] == pytest.approx(0.5 * 88 / 89)
    assert row[d0 + 151]["n_ext_30"] == pytest.approx(np.log(2.0))
    assert row[d0 + 150]["n_ext_30"] == pytest.approx(0.0)


def test_eligibility_needs_history():
    d0 = C.day(2024, 1, 1)
    s = _src(200, {}, d0)
    p, _ = D.perp_rows("X", s, d0 * C.DAY, True)
    assert p["D"].min() - d0 >= 90


def test_segments():
    seg = C.seg_day(np.arange(C.day(2021, 12, 30), C.day(2026, 12, 20)))
    assert (seg == "IS").sum() == 1636 and (seg == "HO").sum() == 164
    assert C.IS1_D + C.H_D - 1 < C.CUT_D and C.HO1_D + C.H_D - 1 <= C.BROAD_LAST_D


def _sim_episodes(n: int, b0: float, ba: float, v: float, seed: int):
    import polars as pl

    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        u = rng.gamma(1 / v, v) if v > 0 else 1.0
        k = 0
        while True:
            k += 1
            psi = np.exp(b0 + ba * np.log(k))
            if rng.random() < 1 - np.exp(-u * psi):
                ended = True
                break
            if k >= 60:
                ended = False
                break
        rows.append({"sym": "X", "d0": i, "seg": "IS", "k": k, "ended": ended, "pos": float(rng.random() < 0.5), "lnE": -5.5 + 0.1 * rng.normal(),
                     "lake23": 0.0, "lturn": rng.normal(), "week": i // 5})
    return pl.DataFrame(rows)


def test_frailty_hazard_recovers_shape():
    from ai_trader.research.fcap import fcap3 as F3

    Ep = _sim_episodes(3000, -1.0, 0.0, 1.0, 1)          # memoryless individual hazard + gamma frailty
    f = F3.fit(Ep, True)
    nf = F3.fit(Ep, False)
    assert abs(f["b_age"]) < 3 * f["se_cluster"] + 0.05     # frailty fit: shape ~1
    assert nf["b_age"] < f["b_age"]                        # ignoring frailty biases the shape down (the classic artefact)
    Ep2 = _sim_episodes(3000, -1.0, -0.4, 0.3, 2)
    f2 = F3.fit(Ep2, True)
    assert f2["b_age"] < -0.2 and f2["p_lt"] < 0.01


def test_bars4h_requires_full_blocks():
    import polars as pl

    from ai_trader.research.fcap import fcap2 as F2

    ts = np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.int64) * C.H1          # block 0 complete, block 1 has 3 hours
    h = pl.DataFrame({"ts": ts, "close": np.arange(7, dtype=float)})
    b = F2.bars4h(h)
    assert b.height == 1 and b["cms"][0] == 4 * C.H1 and b["close"][0] == 3.0
