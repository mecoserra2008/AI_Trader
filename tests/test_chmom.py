"""Offline tests for CHMOM (IDEATION-24 programme 2): the vectorised card points / verdicts against the frozen challenge functions,
R72 and its companions, the random-walk stop-geometry world (martingale centre, real stop geometry), the paired contrast, lines and
the later read's date guard."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest

from ai_trader.desk import challenge as CH
from ai_trader.research.chmom import common as C
from ai_trader.research.chmom import later as L


def test_m_points_and_verdicts_equal_frozen():
    rng = np.random.default_rng(0)
    n = 4000
    a = C.r3(rng.uniform(-0.2, 1.0, n))
    sl = C.r3(rng.uniform(-0.6, 0.4, n))
    ss = rng.uniform(0.2, 6.0, n)
    ss[::50] = np.nan
    pts = C.m_points(a, sl, ss)
    extra = {k: rng.choice([-1, 0, 1], n).astype(np.int8) for k in ("P_funding", "P_oi", "L_driver")}
    pts.update(extra)
    vM, vV = C.verdict_codes(pts, C.M_KEYS), C.verdict_codes(pts, C.V1_KEYS)
    lab = {0: "continuation intact", 1: "at risk", 2: "reversal warning"}
    for i in range(0, n, 7):
        f = {"a": float(a[i]), "slope": float(sl[i]), "stop_sig": None if not np.isfinite(ss[i]) else float(ss[i]), "side": 1}
        p = CH.score_points(f)
        for k in C.M_KEYS:
            assert (p[k]["pts"] if k in p else -1) == pts[k][i]
        full = {k: {"pts": int(pts[k][i])} for k in C.V1_KEYS if pts[k][i] >= 0}
        assert CH.verdict_of(full, C.M_KEYS)[1] == lab[int(vM[i])]
        assert CH.verdict_of(full, C.V1_KEYS)[1] == lab[int(vV[i])]


def test_r3_matches_python_round():
    x = np.asarray([0.2995, 0.3005, -0.1495, 0.15, np.nan, 1.23456])
    out = C.r3(x)
    assert all((np.isnan(o) and np.isnan(v)) or o == round(float(v), 3) for o, v in zip(out, x, strict=True))


def _path(n: int, drift: float = 0.0, seed: int = 0, sig: float = 0.01):
    rng = np.random.default_rng(seed)
    r = drift + sig * rng.standard_normal(n)
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100.0, c[:-1]]
    h = np.maximum(o, c) * np.exp(np.abs(sig * 0.3 * rng.standard_normal(n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(sig * 0.3 * rng.standard_normal(n)))
    ts = np.arange(n, dtype=np.int64) * C.H1
    return {"ts": ts, "o": o, "h": h, "l": lo, "c": c}


def _stream(n: int = 3000, seed: int = 0):
    p = _path(n, seed=seed)
    cm = p["ts"][3::4] + C.H1                      # 4h closes at bar ends
    close = p["c"][3::4]
    return {"path": p, "close_ms": cm, "close": close}


def test_outcomes_equal_oiexh_r72_and_fixed_horizon():
    from ai_trader.research.oiexh import common as O

    d = _stream()
    tr = {"side": 1, "entry": float(d["close"][10]), "stop": float(d["close"][10]) * 0.97, "entry_ms": int(d["close_ms"][10]), "exit_ms": None}
    idx = np.arange(20, 200)
    oc = C.outcomes(tr, d, idx)
    ref = O.r72(tr, d, idx)
    fin = np.isfinite(ref)
    assert np.array_equal(fin, np.isfinite(oc["R72"])) and np.allclose(oc["R72"][fin], ref[fin])
    assert np.all(oc["R72"][fin & ~oc["stop72"]] == pytest.approx(oc["R72_fh"][fin & ~oc["stop72"]]))
    assert np.all(oc["R72"][oc["stop72"]] <= 0)


def test_rw_world_keeps_stop_geometry_and_is_centred():
    d = _stream(40000, seed=3)
    st = {"data": {"AUSDT": d}}
    trades, rows, cols = [], {}, {"t": [], "ds": [], "den": [], "R72": [], "side": []}
    k = 0
    for j in range(0, 1500, 60):
        e = float(d["close"][j + 2000])
        tr = {"symbol": "AUSDT", "side": 1 if j % 120 else -1, "entry": e, "stop": e * (0.96 if j % 120 else 1.04), "entry_ms": int(d["close_ms"][j + 2000]), "exit_ms": None}
        idx = np.arange(j + 2006, j + 2030)
        oc = C.outcomes(tr, d, idx)
        trades.append(tr)
        rows[len(trades) - 1] = np.arange(k, k + len(idx))
        k += len(idx)
        cols["t"].append(np.asarray(d["close_ms"], np.int64)[idx])
        cols["ds"].append(oc["ds"])
        cols["den"].append(np.full(len(idx), oc["den"]))
        cols["R72"].append(oc["R72"])
        cols["side"].append(np.full(len(idx), tr["side"]))
    P = {kk: np.concatenate(v) for kk, v in cols.items()}
    P["_trade_rows"] = rows
    rng = np.random.default_rng(1)
    means, stops = [], []
    for _ in range(40):
        w = C.rw_world(P, trades, st, rng)
        fin = np.isfinite(w["R72"])
        assert fin.sum() > 0
        floor = P["side"][fin] * P["ds"][fin] / P["den"][fin]
        ok = floor < 0                                       # open states: the stop lies on the losing side of P_t
        assert ok.sum() > 50
        assert np.all(w["R72"][fin][ok] >= floor[ok] - 0.5)  # floored near the real stop distance (gaps aside)
        means.append(np.nanmean(w["R72"]))
        stops.append(np.mean(w["stop72"][fin]))
    assert abs(np.mean(means)) < 0.15                      # no drift: the stopped martingale is centred
    assert 0.0 < np.mean(stops) < 1.0


def test_paired_contrast_identity_and_se():
    rng = np.random.default_rng(2)
    n, G = 3000, 12
    blk = rng.integers(0, G, n)
    y = rng.normal(size=n)
    labM = np.where(rng.random(n) < 0.2, C.ON, C.OFF).astype(np.int8)
    dl, se, t, DM, DV = C.paired(C.cb(blk, labM, y, G), C.cb(blk, labM, y, G))
    assert dl == pytest.approx(0.0) and se == pytest.approx(0.0)
    labV = np.where(rng.random(n) < 0.5, C.ON, C.OFF).astype(np.int8)
    dl, se, t, DM, DV = C.paired(C.cb(blk, labM, y, G), C.cb(blk, labV, y, G))
    ref_M = C.contrast_t(*C.cb(blk, labM, y, G))[0][0]
    assert DM == pytest.approx(ref_M) and se > 0 and math.isfinite(t)


def test_lines_rw_centre_shift():
    rng = np.random.default_rng(4)
    fams = {"a": rng.normal(0, 1, 5000), "rw": rng.normal(1.0, 1, 5000)}
    thr = C.lines(fams, "rw")
    assert thr["centre_rw"] == pytest.approx(1.0, abs=0.1)
    assert thr["hi"] >= 1.0 + 1.6 and thr["lo"] <= -1.6


def test_later_refuses_before_date():
    with pytest.raises(SystemExit):
        L.read_mec(now=datetime(2027, 9, 13, tzinfo=UTC))


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")
