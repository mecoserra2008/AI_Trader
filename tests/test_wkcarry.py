"""Offline tests for WKCARRY (REP-SUNGAP-FUT, REP-SUNGAP-TF-L) and TFLATE2 (AUD-SIG-TFSESS-L, TRT-TFPREMKT-L): statistic
mechanics on synthetic data, the gates, the pins and the guards. No lake, network or data file is read."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ai_trader.research.tflate2 import later as TL
from ai_trader.research.wkcarry import common as C
from ai_trader.research.wkcarry import fut as F
from ai_trader.research.wkcarry import later as WL


def _parts(W: float, Wwd: float, markets: str = "ABCD", n_days: int = 300) -> dict:
    idx = pd.bdate_range("2010-01-04", periods=n_days)
    wk = pd.DataFrame({"week": [d.isocalendar().year * 100 + d.isocalendar().week for d in idx]}, index=idx)
    mon, oth = wk[idx.day_of_week == 0].copy(), wk[idx.day_of_week > 0].copy()
    out = {}
    for i, c in enumerate(markets):
        h = 1e-5 * (i + 1)
        sg = lambda n: np.where(np.arange(n) % 2 == 0, 1.0, -1.0)  # noqa: E731
        g = mon.copy()
        g["gap"] = math.sqrt(W * h) * sg(len(g))
        r = oth.copy()
        r["r"] = math.sqrt(C.HOURS_PER_DAY * h) * sg(len(r))
        r["gap"] = math.sqrt(Wwd * h) * sg(len(r))
        out[c] = {"weekend": g, "weekday": r, "weekday_gap": r, "holiday": g.iloc[:0]}
    return out


def test_era_stat_exact_and_rule():
    s = F.era_stat(_parts(9.0, 2.0), n_boot=100, min_weekends=10)
    assert abs(s["W"] - 9.0) < 1e-9 and abs(s["W_wd"] - 2.0) < 1e-9 and abs(s["net"] - 7.0) < 1e-9
    assert s["verdict"] == "supports" and s["pass"] and not s["fail"]


def test_era_stat_net_condition_blocks_contaminated_gap():
    s = F.era_stat(_parts(5.0, 3.0), n_boot=100, min_weekends=10)    # W > 4 but net 2 < 3: the gap is ordinary-overnight contamination
    assert not s["pass"] and s["fail"] and s["verdict"] == "contradicts"


def test_era_stat_too_few_markets():
    s = F.era_stat(_parts(9.0, 1.0, markets="AB"), n_boot=50, min_weekends=10)
    assert s["verdict"] == "inconclusive" and "fewer than" in s["why"]


def test_era_stat_null_contradicts():
    s = F.era_stat(_parts(1.0, 1.0), n_boot=50, min_weekends=10)
    assert s["fail"] and s["verdict"] == "contradicts"


def test_week_totals_counts():
    p = _parts(4.0, 1.0, markets="A", n_days=20)
    weeks = np.array(sorted(set(p["A"]["weekday"].week) | set(p["A"]["weekend"].week)))
    T = F.week_totals(p, weeks)
    assert T["ng"].sum() == len(p["A"]["weekend"]) and T["nr"].sum() == len(p["A"]["weekday"])


def test_guard_refuses_other_dirs(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def test_constants():
    assert C.PRIMARY_MARKETS == ("CL", "BRN", "NG", "GC", "SI", "HG")
    assert C.ERAS["B"][1] == C.PROXY_BREAK == "2025-07-01"
    assert C.W_BAR == 4.0 and C.NET_BAR == 3.0 and C.TF_BAR == 3.0
    assert "SPY" in C.EXCLUDED and "SPYUSDT" in C.EXCLUDED
    assert C.FAMILY["REP-SUNGAP-FUT"] == "DESKAUD" and C.FAMILY["REP-SUNGAP-TF-L"] == "DESKAUD"
    assert TL.FAMILY["AUD-SIG-TFSESS-L"] == "DESKAUD" and TL.FAMILY["TRT-TFPREMKT-L"] == "TRAIT"
    assert C.PRIOR == {"REP-SUNGAP-FUT": 0.5, "REP-SUNGAP-TF-L": 0.5} and TL.PRIOR == {"AUD-SIG-TFSESS-L": 0.3, "TRT-TFPREMKT-L": 0.15}


def test_later_gates_refuse_before_read_dates():
    early = datetime(2027, 7, 5, 23, 0, tzinfo=UTC)
    with pytest.raises(SystemExit):
        WL._gate(early, allow_changed=True)
    with pytest.raises(SystemExit):
        TL._gate(early, allow_changed=True)


def test_pins_frozen():
    assert len(WL.PINS) == 21 and len(TL.PINS) == 47
    assert WL.pins() == WL.PINS                                      # source-only pins (no data file is hashed)
    assert {k for k in TL.PINS if k.startswith("file:")} == {"file:eq/instruments_info.csv", "file:tftrait/bars_screen.parquet",
                                                             "file:tftrait/daily_screen.parquet", "file:tftrait/days_screen.parquet"}


def test_tf_verdict_rule():
    base = {"L": math.log(10), "clusters": 25, "bound_ok": True, "point_ok": True, "p": 0.001, "fail": False}
    assert WL.verdict_of(base) == "supports"
    assert WL.verdict_of(base | {"clusters": 10}) == "inconclusive"
    assert WL.verdict_of(base | {"bound_ok": False, "fail": True}) == "contradicts"
    assert WL.verdict_of(base | {"bound_ok": False}) == "inconclusive"


def test_tfsess_rule_synthetic():
    rng = np.random.default_rng(1)
    n = 6000
    sym = np.array([f"S{i % 20}" for i in range(n)])
    day = np.arange(n) // 20
    sig = np.full(n, 0.01)
    P = pl.DataFrame({"symbol": sym, "ts": np.arange(n), "r": sig * math.sqrt(2.5) * rng.standard_normal(n), "sig": sig,
                      "session": ["us_cash"] * n, "cl": [f"{s}_{d}" for s, d in zip(sym, day, strict=True)]})
    r = TL.tfsess_rule(P, n_boot=200, seed=3)
    assert r["verdict"] == "supports" and abs(r["ratio"] - 2.5) < 0.2
    P0 = P.with_columns(pl.Series("r", sig * rng.standard_normal(n)))
    assert TL.tfsess_rule(P0, n_boot=200, seed=3)["verdict"] == "contradicts"
    assert TL.tfsess_rule(P.filter(pl.col("symbol").is_in(["S1", "S2"])), n_boot=50)["verdict"] == "inconclusive"
