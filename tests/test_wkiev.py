"""WKIEV offline tests (synthetic data only; no data file is read)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from ai_trader.research.wkiev import common as C
from ai_trader.research.wkiev import stats as S


def test_segments_and_side():
    assert C.seg_of(date(2020, 5, 2)) == "P2020"
    assert C.seg_of(date(2026, 6, 27)) == "E3"
    assert C.seg_of(date(2026, 12, 12)) == "HO"
    assert C.seg_of(date(2026, 12, 19)) is None
    assert C.side(date(2026, 6, 30)) == "IS" and C.side(date(2026, 7, 1)) == "HO"


def test_sat_matched_offsets_and_exclusions():
    d = date(2021, 3, 13)                                   # a Saturday
    assert d.weekday() == 5
    m = C.sat_matched(d, set(), set())
    assert [x.weekday() for x in m] == [1, 2, 3] * 3 and len(m) == 9
    assert C.sat_matched(d, {d - timedelta(days=4)}, set())[3] != d - timedelta(days=4)
    near = C.near_rel({"fomc": set(), "cpi": {d - timedelta(days=3)}, "nfp": set()})
    m2 = C.sat_matched(d, set(), near)
    assert all(abs((x - (d - timedelta(days=3))).days) > 3 for x in m2)
    assert d - timedelta(days=4) not in C.sat_matched(d, set(), set(), exclude=d - timedelta(days=4))


def test_sat_matched_respects_the_cut():
    d = date(2026, 6, 27)                                   # IS Saturday; next week's Tue-Thu are HO
    assert all(x < C.CUT for x in C.sat_matched(d, set(), set()))
    assert any(x >= C.CUT for x in C.sat_matched(d, set(), set(), split=False, last=date(2026, 12, 31)))


def test_lev_is_log_ratio():
    d = date(2021, 3, 13)
    val = {d + timedelta(days=k): 1.0 for k in C.MATCH_OFFSETS}
    val[d] = np.exp(-0.5)
    e = S.lev([(d, d)], val, set(), set())
    assert len(e) == 1 and abs(e[0]["x"] + 0.5) < 1e-12 and e[0]["n_matched"] == 9
    assert "x" not in S.lev([(d, d)], val, set(), set(), read_event=False)[0]


def test_anchors_kinds():
    a = S.anchors("tue", start=date(2021, 1, 1), end=date(2021, 2, 1))
    assert all(x.weekday() == 1 and s.weekday() == 5 and (s - x).days == 4 for x, s in a)
    ex = {a[0][0]}
    assert a[0] not in S.anchors("tue", start=date(2021, 1, 1), end=date(2021, 2, 1), excl=ex)
    sun = S.anchors("sun", start=date(2021, 1, 1), end=date(2021, 2, 1))
    assert all(x.weekday() == 6 and (x - s).days == 1 for x, s in sun)


def test_mbb_shapes_and_centring():
    rng = np.random.default_rng(0)
    x = rng.standard_t(4, 100)
    idx = S.mbb_idx(100, 4, 50, rng)
    assert idx.shape == (50, 100) and idx.max() < 100
    assert S.mbb_idx(20, 4, 10, rng, n_out=37).shape == (10, 37)
    ll = S.level_lines(x, rng, tue=rng.normal(size=80), reps=2000)
    assert ll["lo"] < 0 < ll["hi"] and set(ll["families"]) == {"A", "S", "W", "B"}
    assert ll["lo"] == min(v[0] for v in ll["families"].values())


def test_slopes_and_hac_recover_a_trend():
    t = np.linspace(0, 6, 300)
    rng = np.random.default_rng(1)
    x = -0.05 * t + rng.normal(0, 0.1, 300)
    b = S.slopes(t, x[None, :])[0]
    assert abs(b + 0.05) < 0.01
    assert S.hac_t(t, x[None, :])[0] < -5


def test_perm_index_keeps_blocks_whole():
    d0 = date(2020, 1, 4)
    dates = [d0 + timedelta(days=7 * i) for i in range(52)]
    bid = S.block_ids(dates)
    pi = S.perm_index(bid, 5, np.random.default_rng(2))
    for r in pi:
        assert sorted(r) == list(range(52))
        for b in np.unique(bid):
            pos = np.flatnonzero(np.isin(r, np.flatnonzero(bid == b)))
            assert pos.max() - pos.min() + 1 == len(pos)           # each 13-week block moves whole


def test_trend_rule_needs_all_parts():
    lines = {"slope_lo": -0.02, "slope_hi": 0.02, "t_lo": -1.9, "t_hi": 1.9}
    assert S.trend_rule(-0.03, -2.5, -0.1, lines)["verdict"] == "supports"
    assert S.trend_rule(-0.03, -2.5, 0.1, lines)["verdict"] == "inconclusive"     # era condition fails
    assert S.trend_rule(-0.03, -1.0, -0.1, lines)["verdict"] == "inconclusive"    # studentized line not passed
    assert S.trend_rule(0.03, 2.5, 0.1, lines)["verdict"] == "contradicts"


def test_wknd_and_holwk_rules():
    lines = {s: {"lo": -0.05, "hi": 0.05} for s in C.IS_SEGS}
    n = {s: 50 for s in C.IS_SEGS}
    means = {s: -0.2 for s in C.IS_SEGS}
    assert S.wknd_rule(means, n, lines, -0.2, {"hi": 0.03})["verdict"] == "supports"
    means["E2"] = -0.01
    assert S.wknd_rule(means, n, lines, -0.15, {"hi": 0.03})["verdict"] == "inconclusive"
    assert S.wknd_rule({s: 0.2 for s in C.IS_SEGS}, n, lines, 0.2, {"hi": 0.03})["verdict"] == "contradicts"
    hl = {"lo": -0.1, "hi": 0.1}
    nh = {s: 5 for s in C.IS_SEGS}
    assert S.holwk_rule(0.2, nh, n, hl)["verdict"] == "supports"
    assert S.holwk_rule(-0.2, nh, n, hl)["verdict"] == "contradicts"
    assert S.holwk_rule(0.2, {**nh, "P2020": 2}, n, hl)["verdict"] == "inconclusive"


def test_two_part():
    assert S.two_part(True, False, True, False) == ("supports", "supports")
    assert S.two_part(False, False, True, False) == ("inconclusive", "inconclusive")
    assert S.two_part(True, False, False, True) == ("supports", "contradicts")


def test_guard_refuses_outside_wkiev(tmp_path):
    import pytest

    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
