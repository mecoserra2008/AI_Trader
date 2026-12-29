"""OLDREAD offline tests (synthetic data only; no lake reads)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.oldread import common as C
from ai_trader.research.oldread import record as RC
from ai_trader.research.oldread import vol3 as V3
from ai_trader.research.oldread import weekend as WK
from ai_trader.research.oldread import xs2 as X2


def _hourly(days: int = 120, seed: int = 4, wk_mult: float = 1.0) -> pl.DataFrame:
    from ai_trader.research.calendar import add_calendar
    from ai_trader.research.frame import add_robust_vol, enrich_bars

    rng = np.random.default_rng(seed)
    n = days * 24
    t0 = datetime(2025, 1, 6, tzinfo=UTC)
    ev = [t0 + timedelta(hours=i) for i in range(n)]
    wk = add_calendar(pl.DataFrame({"event_ts": ev}))["tradfi_weekend"].to_numpy()
    r = rng.normal(0, 0.01, n) * np.where(wk, wk_mult, 1.0)
    c = 100 * np.exp(np.cumsum(r))
    b = pl.DataFrame({"event_ts": ev, "close_ts": [x + timedelta(hours=1) for x in ev], "known_ts": [x + timedelta(hours=1) for x in ev],
                      "open": c, "high": c * 1.001, "low": c * 0.999, "close": c, "volume": np.ones(n), "turnover": np.ones(n)})
    return add_robust_vol(enrich_bars(b))


def test_wkm_rows_one_per_complete_weekend():
    f = _hourly()
    r = WK.wkm_rows(f, "X")
    assert r.height >= 14 and (r["n"] >= 47).all()
    assert (r["y"] > 0).all() and r["printed"].is_finite().all()


def test_wkm_stat_and_rule_on_synthetic_panel():
    rng = np.random.default_rng(1)
    rows = []
    for s in range(12):
        for w in range(60):
            rows.append({"symbol": f"S{s}", "weekend_id": f"2025-{w:03d}", "y": float(np.exp(rng.normal(0.4, 0.3))), "realised": 1.0, "printed": 1.0,
                         "printed_rbc": 1.0, "y_rbc": 1.0, "wk_m": 0.7})
    st = WK.wkm_stat(pl.DataFrame(rows), n_boot=300)
    r = WK.wkm_rule(st)
    assert st["B"] > math.log(1.15) and r["pass"] and not r["fail"]


def test_vol1_rule_needs_all_seven_weekends_below_one():
    w = pl.DataFrame({"symbol": ["A"] * 7 + ["B"] * 7, "weekend_id": [f"w{i}" for i in range(7)] * 2, "rv_ratio": [0.7] * 13 + [1.5], "bars": [49] * 14})
    st = WK.vol1_stat(w, [f"w{i}" for i in range(7)])
    assert st["k_below_1"] == 6 and not WK.vol1_rule(st)["pass"]
    w2 = w.with_columns(pl.lit(0.7).alias("rv_ratio"))
    assert WK.vol1_rule(WK.vol1_stat(w2, [f"w{i}" for i in range(7)]))["pass"]


def test_vol3_half_life_on_a_known_decay():
    rng = np.random.default_rng(2)
    n = 2000
    ex = np.array([6.0 * math.exp(-math.log(2) / 2 * (h - 1)) for h in range(1, 25)])
    E = rng.chisquare(1, (n, 24)) * (1 + ex)[None, :]
    df = pl.DataFrame({"symbol": ["S"] * n, "t_ms": (np.arange(n) * C.DAY // 4).astype(np.int64), "z": [5.0] * n} | {f"x{h}": E[:, h - 1] for h in range(1, 25)})
    st = V3.stat(df, n_boot=200)
    assert st["half_life"] in (2, 3, 4) and V3.rule(st)["pass"]


def test_xs_ic_panel_on_reversal_data():
    rng = np.random.default_rng(3)
    T, N = 24 * 200, 20
    grid = np.arange(T, dtype=np.int64) * C.H1
    r = rng.normal(0, 0.01, (T, N))
    r[1:] -= 0.15 * r[:-1]                    # short-term reversal
    L = np.cumsum(r, axis=0)
    p = X2.ic_panel(grid, L)
    st = X2.ic_stat(p, "mom24", n_boot=200)
    assert st["days"] > 100 and np.isfinite(st["mean"])


def test_clean_only_verdict_and_holm():
    R = {"rule": {"pass": True, "fail": False, "p": 0.001, "p_analytic": 0.002}, "part_A": {"half_life": 3}, "part_B": {"half_life": 2}}
    v = RC.v_vol3(R)
    assert v["HO"]["pass"] and v["HO"]["halves_below_6"]
    h = C.holm({"a": 0.01, "b": 0.04})
    assert h["a"] == 0.02 and h["b"] == 0.04


def test_guard_refuses_outside_paths(tmp_path):
    import pytest

    with pytest.raises(SystemExit):
        C.guard(tmp_path / "x.json")
