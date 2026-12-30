"""LATEREAD2 frozen code (offline): read-date refusals, pins, the leg table, the decision rules, anchors, pool and labels."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.lateread2 import common as C
from ai_trader.research.lateread2 import frozen as F
from ai_trader.research.lateread2 import later as L


def test_read_dates_and_priors():
    assert C.READ["MEC-RV4-LEG-L"] == datetime(2027, 2, 3, tzinfo=UTC)
    assert C.READ["MEC-TFOPEN-SLIP-L"] == datetime(2027, 3, 2, tzinfo=UTC)
    assert C.READ["SURF-POOL-L"] == datetime(2027, 7, 2, tzinfo=UTC)
    assert C.PRIOR["AUD-PEGT-L"] == C.PRIOR["MEC-TFOPEN-SLIP-L"] == C.PRIOR["SURF-POOL-L"] == 0.03   # post hoc cap
    assert C.PRIOR["MEC-RV4-LEG-L"] == C.PRIOR["TRT-BASISCTR-L"] == C.PRIOR["REP-AS1-SPOT-L"] == 0.20
    assert set(L.RUNS) == set(C.READ)


@pytest.mark.parametrize("hid", sorted(C.READ))
def test_each_read_refuses_before_its_date(hid):
    with pytest.raises(SystemExit, match="is read on or after"):
        L.RUNS[hid](C.READ[hid] - timedelta(seconds=1))


def test_pins_frozen_and_surf_params():
    got = F.pins()
    assert got == L.PINS, sorted(k for k in got if got.get(k) != L.PINS.get(k))
    assert C.SURF_PARAMS_SHA256 == C.sha_file(C.SURF_PARAMS_FILE)
    assert "lateread2.constants" in got and "lateread2.rv4_stat" in got


def _minutes(t0, n, coin="BTC"):
    ms = t0 + np.arange(n, dtype=np.int64) * C.MIN
    mid = np.full(n, 100.0)
    mid[10:] = 100.0 * np.exp(5e-4)                          # Bybit moves +5 bp at minute 10
    d = {"ms": ms, "coin": [coin] * n, "mid_by": mid, "by_ok": np.ones(n, bool)}
    for v in ("bn", "ok", "cb", "hl", "db", "bs", "up"):
        d[f"b_{v}"] = np.zeros(n)
    d["b_hl"][0] = 20.0                                       # hl rich by 20 bp at the spike minute
    return pl.DataFrame(d)


def test_leg_table_attribution():
    t0 = C.ms(datetime(2027, 1, 5, tzinfo=UTC))
    df = _minutes(t0, 200)
    E = pl.DataFrame({"venue": ["hl"], "coin": ["BTC"], "ms": [t0], "exc_bp": [20.0], "R": [1.0]})
    T = F.leg_table(df, E, t0, t0 + 200 * C.MIN)
    assert T.height == 1
    assert T["C_by_60"][0] == pytest.approx(5.0, abs=1e-9)     # Bybit's own move toward the rich venue
    assert T["closure_60"][0] == pytest.approx(20.0, abs=1e-9)
    assert T["C_by_rel_60"][0] == pytest.approx(0.0, abs=1e-9)  # consensus b stays 0: no relative leg
    assert T["n_consensus_60"][0] == 5


def test_rv4_cell_rule():
    rng = np.random.default_rng(1)
    rows = [{"coin": f"C{c}", "day": d, "C_by_rel_60": 3.0 + rng.normal(0, 0.5)} for c in range(10) for d in range(30) for _ in range(5)]
    r = F.rv4_cell(pl.DataFrame(rows), "C_by_rel_60", seed=3)
    assert r["verdict"] == "supports"
    rows = [{"coin": f"C{c}", "day": d, "C_by_rel_60": 0.5 + rng.normal(0, 0.5)} for c in range(10) for d in range(30) for _ in range(5)]
    assert F.rv4_cell(pl.DataFrame(rows), "C_by_rel_60", seed=3)["verdict"] == "contradicts"


def test_pegt_anchors_january():
    a = F.pegt_anchors(*C.JAN, posts=[])
    assert len(a["close"][0]) == 186 and len(a["m13"][0]) == 186
    assert np.all(a["m13"][1] - a["m13"][0] == 13 * C.MIN)
    assert "post" not in a


def test_pool_diff_date_mean():
    o = np.array([1, 2, 3], np.int64) * C.DAY
    fa = pl.DataFrame({"o": o, "ok": [True, True, False], "ls_MIX": [1.0, 2.0, 3.0], "ls_HAR-t": [0.0, 0.0, 0.0]})
    fb = pl.DataFrame({"o": o, "ok": [True, False, True], "ls_MIX": [3.0, 9.0, 1.0], "ls_HAR-t": [0.0, 0.0, 2.0]})
    p = F.pool_diff({"BTC": fa, "ETH": fb}, 0, 10 * C.DAY)
    assert p["v"].to_list() == [2.0, 2.0, -1.0] and p["assets"].to_list() == [2, 1, 1]


def test_surf_stat_rule():
    rng = np.random.default_rng(2)
    assert F.surf_stat(0.05 + rng.normal(0, 0.1, 180))["verdict"] == "supports"
    assert F.surf_stat(-0.05 + rng.normal(0, 0.1, 180))["verdict"] == "contradicts"
    assert F.surf_stat(np.zeros(5))["verdict"] == "inconclusive"


def test_tfopen_label_2027_closures():
    t = [C.ms(datetime(2027, 1, 18, 15, 31, tzinfo=UTC)), C.ms(datetime(2027, 1, 19, 14, 31, tzinfo=UTC)), C.ms(datetime(2027, 1, 19, 14, 31, tzinfo=UTC))]
    d = pl.DataFrame({"t_trig": t, "stype": ["stock", "ETF", "commodity"], "S": [1.0, 2.0, 3.0], "dayi": [0, 1, 1]})
    lab = F.tfopen_label(d)
    assert lab.height == 2                                    # commodity dropped
    assert lab["session"].to_list() == ["closed_weekday", "us_cash"]   # MLK day 2027-01-18 closed; 09:31 ET on 01-19 is cash
    assert lab["et_min"][1] == 9 * 60 + 31


def test_constants_windows():
    assert C.XV_EXTRACT[0] == datetime(2026, 12, 31, tzinfo=UTC)       # 24 h warm-up (premise: equal to the continuous run)
    assert C.XV_DAYS[0] == "2026-12-31" and C.XV_DAYS[-1] == "2027-02-01" and len(C.XV_DAYS) == 33
    assert C.AS1_DAYS == (datetime(2026, 12, 31, tzinfo=UTC), datetime(2027, 2, 2, tzinfo=UTC))
    assert C.PEGT_LAG_MIN == 13 and C.TF_OPEN == (570, 575)
