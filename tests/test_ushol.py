"""USHOL offline tests (no data files read)."""

from datetime import date

import numpy as np

from ai_trader.research.ushol import common as C
from ai_trader.research.ushol import data as D
from ai_trader.research.ushol import stats as S


def test_hand_holidays_known_years():
    h = D.hand_holidays(2021, 2026)
    assert date(2021, 12, 24) in h and date(2021, 12, 31) not in h          # Christmas Saturday -> Friday; New Year Saturday: none
    assert date(2022, 6, 20) in h and date(2021, 6, 18) not in h            # Juneteenth from 2022, Sunday -> Monday
    assert date(2025, 1, 9) in h and date(2026, 4, 3) in h                  # Carter mourning; Good Friday 2026
    assert date(2026, 7, 3) in h and date(2026, 11, 26) in h
    per = {e: sum(1 for d in h if C.era_of(d) == e) for e in ("E1", "E2", "E3")}
    assert per == {"E1": 18, "E2": 16, "E3": 21}                            # the ideation's counts


def test_easter():
    assert D._easter(2024) == date(2024, 3, 31) and D._easter(2019) == date(2019, 4, 21)


def test_matched_rules():
    cal = {"fomc": set(), "cpi": {date(2024, 1, 12)}, "nfp": set()}
    hol = {date(2024, 1, 15)}
    m_lit = D.matched(date(2024, 1, 15), hol, cal, "literal")
    m_frz = D.matched(date(2024, 1, 15), hol, cal, "frozen")
    assert date(2024, 1, 8) in m_lit and date(2024, 1, 8) in m_frz
    assert all(x.weekday() == 0 for x in m_lit)
    cal2 = {"fomc": set(), "cpi": {date(2024, 1, 9)}, "nfp": set()}
    assert date(2024, 1, 8) not in D.matched(date(2024, 1, 15), hol, cal2, "literal")
    assert date(2024, 1, 8) in D.matched(date(2024, 1, 15), hol, cal2, "frozen")


def test_clusters_and_boot():
    ds = [date(2024, 11, 28), date(2024, 11, 29), date(2024, 12, 25)]
    cl = S.clusters(ds)
    assert cl[0] == cl[1] != cl[2]
    x = np.array([-1.0, -1.0, -1.0])
    lb, ub = S.boot(x, cl, 500, 1)
    assert lb == ub == -1.0


def test_diffs_and_null():
    val = {date(2024, 1, 1) + __import__("datetime").timedelta(days=i): 1.0 for i in range(120)}
    hol = {date(2024, 2, 19)}
    val[date(2024, 2, 19)] = np.exp(-0.5)
    cal = {"fomc": set(), "cpi": set(), "nfp": set()}
    e = S.diffs([date(2024, 2, 19)], val, hol, cal, "literal")
    assert abs(e[0]["x"] + 0.5) < 1e-12 and e[0]["n_matched"] == 8
    assert "x" not in S.diffs([date(2024, 2, 19)], val, hol, cal, "literal", read_event=False)[0]
    pool = {("E2", 0): np.array([0.0, 0.0]), ("E2", 4): np.array([1.0])}
    nd = S.null_draws([("E2", 0), ("E2", 4)], pool, 10, 1)
    assert np.allclose(nd, 0.5)


def test_cry_rule_pass_and_contra():
    rng = np.random.default_rng(0)
    segs = {e: (rng.normal(-0.5, 0.05, 10), np.arange(10)) for e in ("E1", "E2", "E3")}
    null = rng.normal(0, 0.05, 5000)
    r = S.cry_rule(segs, null, 1, reps=500)
    assert r["pass"] and r["verdict"] == "supports"
    segs = {e: (rng.normal(0.5, 0.05, 10), np.arange(10)) for e in ("E1", "E2", "E3")}
    assert S.cry_rule(segs, null, 1, reps=500)["verdict"] == "contradicts"
    segs = {"E1": (np.array([-1.0, -1.0]), np.arange(2)), "E2": (rng.normal(-0.5, 0.05, 10), np.arange(10))}
    assert not S.cry_rule(segs, null, 1, reps=500)["pass"]                 # a cell below 3 holidays cannot pass


def test_sigma_rule():
    u = np.full(50, 0.5)
    assert S.day_ql(u)[1] < S.day_ql(u)[0]                                  # quiet days: the 0.64 forecast wins
    qa = np.array([0.30, 0.32, 0.31, 0.29, 0.33])
    qh = qa * 0.7
    c = S.sigma_cell(qa, qh)
    assert S.sigma_rule(c, 1.96, 1.96)["verdict"] == "supports"
    assert S.sigma_rule(S.sigma_cell(qa, qa * 1.5), 1.96, 1.96)["verdict"] == "contradicts"


def test_holm_and_guard():
    h = C.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert abs(h["a"] - 0.03) < 1e-12 and abs(h["b"] - 0.08) < 1e-12 and h["c"] == 0.5
    try:
        C.guard(C.ROOT / "data" / "lake" / "x")
        raise AssertionError
    except PermissionError:
        pass
