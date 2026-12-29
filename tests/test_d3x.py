"""D3X (offline, synthetic): liquidity terciles from the previous month, the analytic companions, the RR bootstrap, the
registered verdict logic and the output guard."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ai_trader.research.d3x import common as C
from ai_trader.research.d3x import core as K
from ai_trader.research.d3x import record as Rd
from ai_trader.research.d3x import run as Ru


def test_terciles_previous_month_bottom_is_least_liquid():
    qv = pl.DataFrame({"symbol": ["A", "B", "C", "A", "B", "C"], "month": ["2024-01"] * 3 + ["2024-02"] * 3, "qv": [1.0, 5.0, 9.0, 9.0, 5.0, 1.0]})
    t = K.terciles(qv)
    feb = {r["symbol"]: r["terc"] for r in t.filter(pl.col("month") == "2024-02").iter_rows(named=True)}
    assert feb == {"A": 0, "B": 1, "C": 2}                     # ranks from January
    assert (t["rank_month"] < t["month"]).all()


def test_delta_ratio_and_degenerate():
    r = C.delta_ratio(np.array([20.0, 30.0, 25.0]), np.array([10.0, 10.0, 10.0]))
    assert r["z"] > 0 and r["p_gt"] < 0.5 and r["p_lt"] > 0.5
    assert C.delta_ratio(np.zeros(3), np.ones(3))["z"] is None


def test_boot_rr_centres_on_rr():
    rng = np.random.default_rng(0)
    G = 200
    me, mn = np.full(G, 10.0), np.full(G, 100.0)
    ye, yn = rng.poisson(20.0, G).astype(float), rng.poisson(100.0, G).astype(float)
    d = C.boot_rr(ye, me, yn, mn, B=500)
    rr = (ye.sum() / me.sum()) / (yn.sum() / mn.sum())
    assert abs(np.median(d) - rr) < 0.1 and np.quantile(d, 0.05) > 1.0
    assert C.delta_rr(ye, me, yn, mn)["p_gt"] < 1e-6


def test_rr_stats_on_day_rows():
    rows = []
    for d in range(60):
        rows.append({"day": d * C.DAY, "el_b": True, "y": 4.0, "mu": 1.0, "n": 10})
        rows.append({"day": d * C.DAY, "el_b": False, "y": 1.0 + (d % 3 == 0), "mu": 1.0, "n": 90})
    r = Ru.rr_stats(pl.DataFrame(rows), "el_b")
    assert r["rr"] > 2.5 and r["pass"] and r["p"] < 0.05


def _seg(passing: bool):
    pr = {"pass": passing, "fail_up": False, "p_le1": 0.0005 if passing else 0.4, "analytic": {"vs1": {"p_gt": 1e-9 if passing else 0.4}},
          "cal_pass": passing, "cal_fail": False, "p_cal_ge1": 0.001 if passing else 0.5}
    return {"primary": pr, "cal_analytic": {"p_lt": 1e-6}, "rr": {"pass": passing, "fail": False, "p": 0.001 if passing else 0.6, "analytic": {"p_gt": 1e-8}},
            "liq_bottom": {"pass": passing, "fail_up": False, "p_le1": 0.002 if passing else 0.3, "analytic": {"p_gt": 1e-5}}}


def test_verdict_rules():
    D = Rd.decide({"IS": _seg(True), "HO": _seg(True)})
    assert all(D["verdicts"][h]["overall"] == "supports" for h in D["verdicts"])
    D = Rd.decide({"IS": _seg(True), "HO": _seg(False)})
    assert D["verdicts"]["H-REP-D3PX-BN"] == {"IS": "supports", "HO": "inconclusive", "overall": "inconclusive"}
    # a secondary that passes its rule but not Holm does not support
    S = _seg(True)
    S["rr"]["p"] = 0.06
    D = Rd.decide({"IS": S, "HO": _seg(True)})
    assert D["verdicts"]["H-REP-D3PX-BN-RR"]["IS"] == "inconclusive"


def test_guard_refuses_outside():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
