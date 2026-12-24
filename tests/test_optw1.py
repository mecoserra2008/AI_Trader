"""OPTW1 offline tests: hedge / execution models, signal demeaning, family statistics, forward logic. No network."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np

from ai_trader.research.optw1 import core as K
from ai_trader.research.optw1 import forward as F
from ai_trader.research.optw1 import run as RN


def _path(n: int, s0: float = 100.0, step: float = 0.5) -> np.ndarray:
    return s0 + step * np.sin(np.arange(n + 2) / 3.0)


def test_taker_d24_cost_and_unwind():
    S = _path(48)
    dl = np.full(48, -1.0)                       # book delta -1 -> hedge +1 at k = 0, held, unwound at S[48]
    gm = np.zeros(48)
    r = K.hedge(S, dl, gm, 0.5, 1.0, "ETH", "D24", "TAKER", None, None)
    assert math.isclose(r["cost"], K.TAKER * (S[0] + S[48]), rel_tol=1e-12)
    assert math.isclose(r["pnl"], S[48] - S[0], rel_tol=1e-12)
    assert r["pos"][47] == 1.0 and r["pos"][48] == 0.0


def test_maker_fill_and_chase():
    S = _path(24)
    dl = np.full(24, -2.0)
    gm = np.zeros(24)
    fb = np.ones(25, bool)
    fs = np.ones(25, bool)
    r = K.hedge(S, dl, gm, 0.5, 2.0, "ETH", "D24", "MCHASE", fb, fs)
    assert math.isclose(r["cost"], K.MAKER * 2.0 * (S[0] + S[24]), rel_tol=1e-12)
    # no fills: the entry order is chased at S[1], the unwind at S[25]
    r2 = K.hedge(S, dl, gm, 0.5, 2.0, "ETH", "D24", "MCHASE", np.zeros(25, bool), np.zeros(25, bool))
    assert math.isclose(r2["cost"], K.TAKER * 2.0 * (S[1] + S[25]), rel_tol=1e-12)
    assert r2["pos"][0] == 0.0 and r2["pos"][1] == 2.0
    # skip: never hedged during the day (only k = 0 is a D24 check in 24 h), nothing to unwind
    r3 = K.hedge(S, dl, gm, 0.5, 2.0, "ETH", "D24", "MSKIP", np.zeros(25, bool), np.zeros(25, bool))
    assert r3["cost"] == 0.0 and r3["pnl"] == 0.0


def test_band_rehedges_only_outside_band():
    S = _path(10, step=0.0)
    dl = np.array([-1.0, -1.05, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2])
    r = K.hedge(S, dl, np.zeros(10), 0.5, 1.0, "ETH", "BAND10", "TAKER", None, None)
    assert r["n_trades"] == 2                    # k = 0 and k = 2 (|1.2 - 1.0| > 0.10)


def test_demean_uses_only_prior_entries():
    s = np.arange(40, dtype=float)
    d = RN.demean(s, 10, 5)
    assert np.isnan(d[:5]).all()
    assert d[5] == 5 - np.median(s[0:5])
    assert d[20] == 20 - np.median(s[10:20])


def test_walk_forward_picks_best_trailing_and_freezes_ho():
    weeks = [date(2025, 1, 3) + timedelta(days=7 * i) for i in range(90)]
    a = np.where(np.arange(90) % 2 == 0, 1.0, -0.5)
    b = np.where(np.arange(90) % 2 == 0, 0.2, 0.1)
    wf = RN.walk_forward({"a": a, "b": b}, weeks, min_hist=26)
    assert wf["picks"][0][1] == "b"
    assert wf["ho_pick"] == "b"


def test_cscv_pbo_bounds():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(200, 8))
    p = RN.cscv_pbo(M)["pbo"]
    assert 0.0 <= p <= 1.0


def test_forward_signal_band_and_fill():
    hist = [0.0] * 30
    sg = F.signal(0.6, 0.6 ** 2 / 365.0, hist)
    assert abs(sg["s"]) < 1e-12 and not sg["on"]
    sg2 = F.signal(0.8, 0.6 ** 2 / 365.0, hist)
    assert sg2["on"] and sg2["s_dm"] > 0.25
    assert F.band_order(-1.0, 0.0, 10.0) == 0.0          # inside 0.10 x q = 1.0
    assert F.band_order(-1.5, 0.0, 10.0) == 1.5
    assert F.maker_filled(1.0, 100.0, 99.98, 100.5) and not F.maker_filled(1.0, 100.0, 99.995, 100.5)
    assert F.maker_filled(-1.0, 100.0, 99.0, 100.02)
