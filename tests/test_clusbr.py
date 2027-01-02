"""Offline tests for CLUSBR's pure pieces (no data files read)."""

import numpy as np

from ai_trader.research.clusbr import common as C

H1, DAY = C.H1, C.DAY


def test_trailing_sign_point_in_time():
    ts = np.arange(0, 40 * DAY, H1, dtype=np.int64)
    close = np.exp(np.linspace(0.0, 1.0, len(ts)))
    t = np.array([35 * DAY, 10 * DAY], np.int64)
    s = C.trailing_sign(ts, close, t)
    assert s[0] == 1
    assert s[1] == C.INVALID                     # no bar 30 days back
    # a bar closing after t must not be read: drop the history before t, keep only later bars -> invalid
    late = ts >= 35 * DAY
    assert C.trailing_sign(ts[late], close[late], t[:1])[0] == C.INVALID


def test_trailing_sign_stale_last_bar_invalid():
    ts = np.arange(0, 40 * DAY, H1, dtype=np.int64)
    keep = ts < 34 * DAY                         # last bar closes a day before t
    close = np.ones(keep.sum())
    assert C.trailing_sign(ts[keep], close, np.array([35 * DAY]))[0] == C.INVALID


def test_breadth_counts_mates_and_excludes_self():
    # one origin; coins 0..4; codes: 0,1,2 in cluster 0; 3 in cluster 1; 4 outside
    T = np.array([[0, 0, 0, 1, -1]])
    SG = np.array([[1, 1, -1, 1, 1]], np.int8)
    q = np.array([0, 0, 0, -1])
    j = np.array([0, 2, 3, 0])
    tau = np.zeros(4, np.int64)
    side = np.array([1, -1, 1, 1])
    br = C.breadth(T, q, j, tau, side, SG)
    assert br["size"].tolist() == [3, 3, 1, 0]
    assert br["nval"][0] == 2 and br["nmatch"][0] == 1      # mates 1 (+) and 2 (-), long -> 1 / 2
    assert br["B"][0] == 0.5
    assert br["nmatch"][1] == 0 and br["B"][1] == 0.0       # short on coin 2: mates both up
    assert br["qual"].tolist() == [True, True, False, False]


def test_breadth_invalid_mates_drop_out():
    T = np.array([[0, 0, 0, 0]])
    SG = np.array([[1, C.INVALID, -1, -1]], np.int8)
    br = C.breadth(T, np.array([0]), np.array([0]), np.array([0]), np.array([-1]), SG)
    assert br["size"][0] == 4 and br["nval"][0] == 2 and br["nmatch"][0] == 2 and br["B"][0] == 1.0


def test_groups_and_rank():
    br = {"B": np.array([0.5, 0.2, np.nan, 1.0]), "qual": np.array([True, True, False, True])}
    f, a = C.groups(br)
    assert f.tolist() == [True, False, False, True] and a.tolist() == [False, True, False, False]
    r = C.breadth_rank(br["B"], br["qual"], np.array([0, 1, 2, 3]))
    assert np.argsort(r).tolist() == [3, 0, 2, 1]           # 1.0, then 0.5 (sym 0) and unranked 0.5 (sym 2), then 0.2


def test_diff_matches_means():
    y = np.array([1.0, 2.0, 0.0, -1.0, 3.0, 1.0])
    f = np.array([1, 1, 0, 0, 1, 0], bool)
    a = ~f
    st = C.diff(y, f, a, np.array([0, 0, 0, 1, 1, 1]))
    assert abs(st["D"] - (2.0 - 0.0)) < 1e-12 and st["nF"] == 3 and st["nA"] == 3 and st["se"] > 0


def test_placebo_keeps_sizes():
    rng = np.random.default_rng(0)
    T = np.array([[0, 0, 1, 2, -1, 0], [0, 1, 1, -1, 2, 2]])
    for fam in ("rename", "relabel_p", "relabel_m"):
        P = C.placebo(T, rng, fam)
        for q in range(2):
            a = np.sort(np.bincount(T[q][T[q] >= 0]))
            b = np.sort(np.bincount(P[q][P[q] >= 0]))
            assert a.tolist() == b.tolist()
