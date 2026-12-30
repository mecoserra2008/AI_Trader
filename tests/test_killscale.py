"""KILLSCALE / RISKDEC offline tests (synthetic inputs only; no lake, no research outputs, nothing written outside tmp)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research.killscale import common as C
from ai_trader.research.killscale import osa as O
from ai_trader.research.killscale import riskdec as RD
from ai_trader.research.killscale import rollc, seqs

DAY = C.DAY_MS


def test_guard_refuses_outside(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def test_era_L_formula():
    rows = [{"SS": 90.0, "n": 10, "f": 10.0}, {"SS": 40.0, "n": 5, "f": 10.0}]
    assert O.era_L(rows) == pytest.approx(math.log(130.0 / (9 * 10.0 + 4 * 10.0)))


def test_quarter_table_forecast_is_as_of():
    q0 = datetime(2022, 1, 1, tzinfo=UTC)
    a = C.ms(q0)
    rng = np.random.default_rng(0)
    ent_prev = a - (np.arange(40) + 10) * DAY
    ext_prev = ent_prev + 5 * DAY
    ent_prev[0] = a - 3 * DAY                         # still open at q: must be left out of the forecast
    ext_prev[0] = a + 30 * DAY
    ent_cur = a + (np.arange(20) + 1) * DAY
    ent = np.r_[ent_prev, ent_cur]
    ext = np.r_[ext_prev, ent_cur + 2 * DAY]
    r = rng.normal(0, 1, len(ent))
    r[0] = 1e6
    rows = O.quarter_table(ent, ext, r, 365, [q0])
    assert rows[0]["ok"] and rows[0]["n_f"] == 39 and rows[0]["n"] == 20
    assert rows[0]["f"] < 10.0


def test_holdr_cell_monotone():
    h = np.arange(200, dtype=float)
    r = h * 0.01 + 0.0
    wk = np.repeat(np.arange(40), 5)
    c = O.holdr_cell(h, r, wk, [1, 2], 100)
    assert c["rho"] == pytest.approx(1.0) and c["passes"] and not c["below"]
    assert O.holdr_verdict([c, c]) == "supports"


def test_scale_deff_floor_and_cluster():
    r = np.random.default_rng(1).normal(0, 1, 100)
    g = np.arange(100)
    s, f = seqs._scale(r, g)
    assert s == pytest.approx(np.std(r, ddof=1)) and f >= 1.0
    g2 = np.repeat(np.arange(10), 10)
    r2 = np.repeat(np.random.default_rng(2).normal(0, 1, 10), 10) + 0.01 * np.random.default_rng(3).normal(0, 1, 100)
    assert seqs._scale(r2, g2)[1] > 5.0
    assert math.isnan(seqs._scale(r[:10], g[:10])[0])


def test_calib_and_pkill():
    v = np.linspace(-5, 5, 1001)
    b = seqs.calib(v, 0.10)
    assert seqs.p_kill(v, b) == pytest.approx(0.10, abs=0.002)


def test_rollc_quarters():
    q = rollc.quarters()
    assert len(q) == 17 and q[0].date().isoformat() == "2021-07-01" and q[-1].date().isoformat() == "2025-07-01"


def test_baskets_majority_direction():
    t = pl.DataFrame({"entry_ms": [0, 1, 2, 3, 4], "exit_ms": [10 * C.H1_MS] * 5, "side": [1, -1, -1, -1, -1]})
    b = RD.baskets(t, np.array([C.H1_MS]), 3)
    assert b == [[1, 2, 3]]
    t2 = pl.DataFrame({"entry_ms": [0, 1], "exit_ms": [10 * C.H1_MS] * 2, "side": [1, -1]})
    assert RD.baskets(t2, np.array([C.H1_MS]), 3) == [[0]]


def test_pos_moves_stop_and_gap():
    ts = np.arange(6) * C.H1_MS
    bar = {"ts": ts, "o": np.array([100, 100, 99, 90, 95, 95.0]), "h": np.array([101, 101, 100, 92, 96, 96.0]),
           "l": np.array([99, 98, 97, 85, 94, 94.0]), "c": np.array([100, 99, 98, 90, 95, 95.0])}
    raw, loss = RD.pos_moves(bar, 0, 1, 4, 95.0, None)
    assert raw == pytest.approx(0.15) and loss == pytest.approx(0.10)       # gapped through the stop: filled at the 90 open
    raw, loss = RD.pos_moves(bar, 0, 1, 2, 95.0, None)
    assert raw == pytest.approx(0.03) and loss == pytest.approx(0.03)
    assert RD.pos_moves(bar, 0, 1, 10, 95.0, None) is None


def test_deff_iid_near_one():
    r = np.random.default_rng(4).normal(0, 1, 5000)
    assert O.deff(r, np.arange(5000)) == pytest.approx(1.0, abs=1e-9)


def test_later_refuses_early():
    from ai_trader.research.killscale import later as LT

    assert LT.L_READ > datetime(2026, 12, 31, tzinfo=UTC)
    with pytest.raises(SystemExit):
        LT.read()


def test_stud_null_shapes():
    from ai_trader.research.killscale import premise as P

    out = P.stud_null(0.8, 3.0, 0.10, 20, np.random.default_rng(5), k=300)
    assert out["max_negS"].shape == (20,) and np.all(np.isfinite(out["min_Z"]) | np.isinf(out["min_Z"]))


def test_null_range_brackets_correct_forecast():
    rng = np.random.default_rng(6)
    q0 = datetime(2026, 7, 1, tzinfo=UTC)
    a = C.ms(q0)
    ent = np.sort(rng.integers(a - 400 * DAY, a + 90 * DAY, 900))
    ext = ent + DAY
    r = rng.normal(0, 2.0, len(ent))
    rows = O.quarter_table(ent, ext, r, 365, [q0])
    c = O.sim_cell(ent, ext, r, rows, 300, [1])
    lo, hi = c["null_range95"]
    assert lo < 0 < hi and hi - lo < 0.6
