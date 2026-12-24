"""COMPA unit tests: signal windows, gating, labels and estimators on synthetic inputs (no data files needed)."""

import numpy as np
import pandas as pd

from ai_trader.research.compa import core as C
from ai_trader.research.compa import strategies as S


def _panel(dates, codes, cls="Bond"):
    T, K = len(dates), len(codes)
    return C.Panel(dates, list(codes), np.array([cls] * K), np.zeros((T, K)), np.ones((T, K), bool), np.ones((T, K)),
                   np.full((T, K), 0.01), np.full((T, K), 1e-4), np.zeros((T, K), bool))


def test_rank_weights_sum_and_sign():
    w = C.rank_weights(np.array([1.0, 2.0, np.nan, 3.0]))
    assert abs(np.abs(w).sum() - 2) < 1e-12 and w[3] > 0 > w[0] and w[2] == 0
    t = C.rank_weights(np.arange(6.0), "tercile")
    assert (t[:2] < 0).all() and (t[-2:] > 0).all() and t[2] == t[3] == 0


def test_tme_window_last_three_days():
    d = pd.bdate_range("2024-01-01", "2024-03-29")
    P = _panel(d, ["ZF", "ZN", "ZB"])
    Sg = S.tme_signal(P, 3, ["ZN"])
    jan_last = d.get_loc(pd.Timestamp("2024-01-31"))
    k = P.codes.index("ZN")
    # positions at closes L-3..L-1 earn days L-2..L
    assert Sg[jan_last - 3:jan_last, k].tolist() == [1.0, 1.0, 1.0]
    assert Sg[jan_last, k] == 0 and Sg[jan_last - 4, k] == 0


def test_tauc_pre_post_and_gate():
    d = pd.bdate_range("2024-01-01", "2024-02-29")
    P = _panel(d, ["ZT", "ZF", "ZN", "ZB"])
    A = pd.DataFrame({"auction_date": [pd.Timestamp("2024-01-24")], "announce": [pd.Timestamp("2024-01-19")], "fut": ["ZF"]})
    Sg = S.tauc_signal(P, A, 5, 5, gate=True)
    k, di = P.codes.index("ZF"), d.get_loc(pd.Timestamp("2024-01-24"))
    assert (Sg[di - 1:di + 4, k] == 1).all() and Sg[di + 4, k] == 0
    ai = d.get_loc(pd.Timestamp("2024-01-19"))
    assert (Sg[ai:di - 1, k] == -1).all() and (Sg[di - 6:ai, k] == 0).all()
    Sn = S.tauc_signal(P, A, 5, 5, gate=False)
    assert (Sn[di - 6:di - 1, k] == -1).all()


def test_fomc_labels_week0():
    d = pd.bdate_range("2024-01-01", "2024-04-30")
    mi = np.array([d.get_loc(pd.Timestamp("2024-01-31")), d.get_loc(pd.Timestamp("2024-03-20"))])
    lab = S.fomc_labels(d, mi)
    m0 = mi[1]                     # (the day before the FIRST meeting has no cycle: label 0)
    assert lab[mi[0] - 1] == 0
    assert lab[m0 - 1] == 1 and (lab[m0:m0 + 4] == 1).all() and (lab[m0 + 4:m0 + 9] == -1).all() and lab[m0 + 9] == 1


def test_mix_tilts():
    rng = np.random.default_rng(0)
    st = np.repeat([0, 1, 2, 3], 30)
    r = np.where(st == 0, 0.02, np.where(st == 2, -0.02, 0.0)) + rng.normal(0, 0.01, len(st))
    r[st == 3] += 0.02       # positive after rebounds -> tilt toward fast (a_Re > 0.5)
    aco, are = S._mix(r, st)
    assert 0 <= aco <= 1 and are > 0.5


def test_month_ends_incomplete_dropped():
    d = pd.bdate_range("2024-01-01", "2024-03-15")
    me = C.month_ends(d, complete_only=True)
    assert [str(d[i].date()) for i in me] == ["2024-01-31", "2024-02-29"]
