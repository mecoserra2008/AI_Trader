"""HOLOPT offline tests (synthetic data only; no data file is read)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from ai_trader.research.holopt import common as C
from ai_trader.research.holopt import stats as S

CAL = {"fomc": set(), "cpi": set(), "nfp": set()}


def _val(start=date(2021, 1, 4), n=600, seed=0):
    rng = np.random.default_rng(seed)
    return {start + timedelta(days=i): float(np.exp(rng.normal())) for i in range(n)}


def test_segments_and_artefact():
    assert C.seg_of(date(2020, 5, 1)) == "P2020"
    assert C.seg_of(date(2026, 6, 30)) == "E3"
    assert C.seg_of(date(2026, 12, 17)) == "HO"
    assert C.seg_of(date(2026, 12, 18)) is None          # after O6F's LAST
    assert C.ARTEFACT == date(2026, 12, 22)


def test_diffs_is_log_ratio_to_matched_mean():
    val = {date(2021, 3, 3) + timedelta(days=7 * k): 1.0 for k in range(-4, 5)}
    val[date(2021, 3, 3)] = np.e
    e = S.diffs([date(2021, 3, 3)], val, set(), CAL)
    assert len(e) == 1 and abs(e[0]["x"] - 1.0) < 1e-12 and e[0]["n_matched"] == 8


def test_diffs_excludes_holiday_matched_days():
    D = date(2021, 3, 3)
    val = {D + timedelta(days=7 * k): 1.0 for k in range(-4, 5)}
    hol = {D + timedelta(days=7)}
    e = S.diffs([D], val, hol, CAL, read_event=False)
    assert e[0]["n_matched"] == 7 and "x" not in e[0]


def test_clusters_join_christmas_and_new_year():
    cl = S.clusters([date(2021, 12, 24), date(2021, 12, 31), date(2022, 1, 17)])
    assert [len(c) for c in cl] == [2, 1]


def test_placebo_shift_keeps_weekday_and_segment():
    val = _val()
    xmap = S.ordinary_x(val, set(), CAL, date(2021, 1, 1), date(2022, 6, 1))
    days = [date(2021, 5, 31), date(2021, 9, 6)]
    vs = S.valid_shifts([days[0]], xmap)
    assert vs and all(abs(k) >= 2 for k in vs)
    w = S.placebo_worlds(days, xmap, 200, 1)
    assert w["n"] == 2 and w["pooled"].shape == (200,)


def test_rule_needs_every_cell_and_null_lines():
    thr = {"pass_q05": -0.1, "contra_q95": 0.1, "cell_q95": {s: 0.2 for s in C.IS_SEGS}}
    n = {s: 5 for s in C.IS_SEGS}
    assert S.rule(-0.2, {s: -0.2 for s in C.IS_SEGS}, n, thr)["verdict"] == "supports"
    assert S.rule(-0.05, {s: -0.05 for s in C.IS_SEGS}, n, thr)["verdict"] == "inconclusive"
    assert S.rule(0.2, {s: 0.2 for s in C.IS_SEGS}, n, thr)["verdict"] == "contradicts"
    cm = {s: -0.3 for s in C.IS_SEGS} | {"E2": 0.3}             # one era above its line blocks the pass
    assert S.rule(-0.2, cm, n, thr)["verdict"] == "inconclusive"
    assert S.rule(-0.2, {s: -0.2 for s in C.IS_SEGS}, n | {"P2020": 2}, thr)["pass"] is False
    # HOLVRP's three bn1h eras: a missing 2020 cell must not block the pass (the premise's power-0 bug)
    segs = C.IS_SEGS_ID["MEC-HOLVRP-BTC"]
    assert S.rule(-0.2, {s: -0.2 for s in segs}, {s: 5 for s in segs}, thr, segs)["pass"] is True


def test_rule_rates_size_near_alpha_on_iid_null():
    rng = np.random.default_rng(3)
    segs = ("E1", "E2")
    per = {s: rng.normal(0, 0.1, 20000) for s in segs}
    pooled = (per["E1"] + per["E2"]) / 2
    thr = S.thresholds(pooled, per)
    rng2 = np.random.default_rng(4)
    per2 = {s: rng2.normal(0, 0.1, 20000) for s in segs}
    w = {"pooled": (per2["E1"] + per2["E2"]) / 2, "per": per2, "cnt": {s: 5 for s in segs}}
    r = S.rule_rates(w, thr, segs)
    assert r["pass_rate"] <= 0.055 and abs(r["contra_rate"] - 0.05) < 0.01


def test_widen_is_conservative():
    a = {"pass_q05": -0.1, "contra_q95": 0.1, "cell_q95": {"E1": 0.2}}
    b = {"pass_q05": -0.2, "contra_q95": 0.05, "cell_q95": {"E1": 0.3}}
    w = S.widen(a, b)
    assert w == {"pass_q05": -0.2, "contra_q95": 0.1, "cell_q95": {"E1": 0.3}}


def test_guard_refuses_outside_outputs(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def test_later_refuses_before_read_date():
    from ai_trader.research.holopt import later

    with pytest.raises(SystemExit):
        later.read("2027-06-01")
    hs = later.holidays_2027()
    assert len(hs) == 9 and hs[0] == date(2027, 1, 18) and hs[-1] == date(2027, 12, 24)
