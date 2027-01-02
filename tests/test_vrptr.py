"""Offline tests for VRPTR (IDEATION-25 programme 6): state classes, placebo gates, R168 and the random-walk worlds."""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.oiexh import common as O
from ai_trader.research.vrptr import common as C


def _path(n: int, seed: int = 1, t0: int = C.ms(2023, 1, 1)):
    rng = np.random.default_rng(seed)
    lc = np.cumsum(rng.normal(0, 0.01, n)) + math.log(100.0)
    c = np.exp(lc)
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.001, n))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.004, n)))
    ts = t0 + np.arange(n, dtype=np.int64) * C.H1
    return {"ts": ts, "o": o, "h": h, "l": lo, "c": c}


def _data(path):
    end = path["ts"] + C.H1
    k = np.flatnonzero(end % C.H4 == 0)
    return {"path": path, "close_ms": end[k], "close": path["c"][k]}


def test_trailing_class_convention():
    x = np.arange(400, dtype=float)
    cls, pct = C.trailing_class(x, win=365, min_n=180)
    assert (cls[:179] == C.NA).all() and cls[179] == C.HIGH      # a new maximum is in the top tercile
    x2 = -np.arange(400, dtype=float)
    cls2, _ = C.trailing_class(x2)
    assert cls2[300] == C.LOW
    x3 = np.full(400, np.nan)
    assert (C.trailing_class(x3)[0] == C.NA).all()


def test_day_of_state_and_labels():
    d = C.dnum(__import__("datetime").date(2024, 3, 5))
    t9 = d * C.DAY + 9 * C.H1
    assert C.day_of_state(np.asarray([t9, t9 - 1, t9 + 24 * C.H1 - 1]))[0] == d
    assert C.day_of_state(np.asarray([t9 - 1]))[0] == d - 1
    grid = np.asarray([C.LOW, C.HIGH], np.int8)
    lab = C.labels_at(grid, d, np.asarray([t9 + 3 * C.H1, t9 + 27 * C.H1, t9 + 51 * C.H1, t9 - C.H1]))
    assert lab.tolist() == [C.LOW, C.HIGH, C.NA, C.NA]


def test_shift_grid_keeps_composition():
    rng = np.random.default_rng(3)
    c = rng.choice([C.LOW, C.MID, C.HIGH], 500).astype(np.int8)
    c[:20] = C.NA
    s = C.shift_grid(c, 137)
    assert (s[:20] == C.NA).all()
    assert sorted(s[20:].tolist()) == sorted(c[20:].tolist())
    assert not np.array_equal(s, c)


def test_runlength_gate_preserves_runs():
    rng = np.random.default_rng(5)
    g = np.zeros(300, bool)
    for a, b in ((5, 12), (40, 41), (100, 160), (200, 203), (290, 300)):
        g[a:b] = True
    r = C.runlength_gate(g, rng)
    assert len(r) == len(g) and r.sum() == g.sum()
    on = sorted(n for v, n in C.runs(g) if v)
    assert sorted(n for v, n in C.runs(r) if v) == on
    assert sorted(n for v, n in C.runs(r) if not v) == sorted(n for v, n in C.runs(g) if not v)
    assert r[0] == g[0]


def test_verdicts_both_eras():
    p = {"pass": True, "contra": False}
    c = {"pass": False, "contra": True}
    n = {"pass": False, "contra": False}
    assert C.verdicts({"E2": p, "E3": p, "HO": p}, C.IS) == {"llm_in_sample": "supports", "clean_holdout": "supports"}
    assert C.verdicts({"E2": c, "E3": n, "HO": n}, C.IS)["llm_in_sample"] == "inconclusive"
    assert C.verdicts({"E2": c, "E3": c, "HO": c}, C.IS) == {"llm_in_sample": "contradicts", "clean_holdout": "contradicts"}


def test_aligned_rr():
    lab = np.asarray([C.LOW, C.HIGH, C.MID, C.LOW, C.HIGH, C.NA])
    side = np.asarray([1, 1, -1, -1, -1, 1])
    assert C.aligned(lab, side).tolist() == [C.LOW, C.HIGH, C.MID, C.HIGH, C.LOW, C.NA]


def test_r_h_equals_oiexh_r72_and_rw_identity():
    p = _path(1200)
    d = _data(p)
    i = 40
    tr = {"side": 1, "entry": float(d["close"][i - 6]), "stop": float(d["close"][i - 6]) * 0.97, "entry_ms": int(d["close_ms"][i - 6]), "exit_ms": None}
    idx = np.arange(i, i + 60)
    r72 = O.r72(tr, d, idx)
    mine, _, _ = C.r_h(tr, d, idx, None, 72)
    assert np.array_equal(np.isfinite(r72), np.isfinite(mine)) and np.allclose(r72[np.isfinite(r72)], mine[np.isfinite(mine)], rtol=0, atol=0)
    r168, fix, _ = C.r_h(tr, d, idx, None, 168)
    # the random-walk world with every day's sign +1 reproduces R168 (same path, same stop distance)
    t = d["close_ms"][idx]
    P = {"sym": np.zeros(len(idx), np.int64), "t": t, "R": r168, "side": np.ones(len(idx)), "den": np.full(len(idx), abs(math.log(tr["stop"] / tr["entry"]))),
         "dist": np.log(d["close"][idx]) - math.log(tr["stop"])}
    st = {"symbols": ["X"], "data": {"X": d}}
    prep = C.rw_prep(st, P)
    Rw = C.rw_world(prep, len(idx), lambda dd: np.ones(len(dd)))
    ok = np.isfinite(Rw)
    assert ok.sum() > 10
    assert np.allclose(Rw[ok], r168[ok], atol=1e-9)
    fl = -P["dist"] / P["den"]                                          # floored at the stop (up to gaps)
    f = np.isfinite(r168) & (P["dist"] > 0)                             # states still above the stop (as every real state)
    assert np.all(r168[f] >= fl[f] - 0.05)


def test_rv_at():
    p = _path(100)
    bcl = p["ts"] + C.H1
    t_end = bcl[50]
    rv = C.rv_at(p, np.asarray([t_end, bcl[10], bcl[-1] + C.H1]), 24)
    ref = float(np.sum(np.diff(np.log(p["c"][26:51])) ** 2))
    assert abs(rv[0] - ref) < 1e-15 and np.isnan(rv[1]) and np.isnan(rv[2])


def test_asof_value_latest_event_and_staleness():
    fr = {"event_ms": np.asarray([0, C.H1, 2 * C.H1, 0 + 5]), "known_ms": np.asarray([10, C.H1 + 10, 2 * C.H1 + 10, 3 * C.H1]), "value": np.asarray([1.0, 2.0, 3.0, 9.0])}
    o = np.argsort(fr["known_ms"], kind="stable")
    fr = {k: v[o] for k, v in fr.items()}
    v = C.asof_value(fr, np.asarray([5, C.H1 + 20, 3 * C.H1 + 1, 10 * C.H1]), max_age_ms=3 * C.H1)
    assert np.isnan(v[0]) and v[1] == 2.0 and v[2] == 3.0 and np.isnan(v[3])


def test_contrast_sign():
    blk = np.repeat(np.arange(6), 10)
    lab = np.tile(np.r_[np.full(5, C.LOW), np.full(5, C.HIGH)], 6)
    y = np.where(lab == C.LOW, 1.0, 0.0) + np.random.default_rng(1).normal(0, 0.1, 60)
    D, t = C.contrast(blk, lab, y, 6)
    assert D > 0.8 and t > 5
