"""OIEXH offline tests: the card's OI class replica against the frozen desk functions, R72, the contrast t, shifts, state rows."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.desk import challenge as CH
from ai_trader.research.oiexh import common as C

H = 3_600_000


def test_klass_equals_oi_class_on_a_grid():
    fav = np.array([np.nan, -2.0, -0.6, -0.5, -0.49, 0.0, 0.49, 0.5, 0.51, 1.7])
    dln = np.array([np.nan, -0.5, -0.02, -0.01, -0.0099, 0.0, 0.0099, 0.01, 0.023, 0.9])
    for f in fav:
        for d in dln:
            k = C.klass(np.array([f]), np.array([d]))[0]
            ref = C.klass_frozen(None if np.isnan(f) else float(f), None if np.isnan(d) else float(d))
            assert k == ref, (f, d, k, ref)


def test_contrast_t_matches_hand_computation():
    blk = np.array([0, 0, 1, 1, 2, 2, 2])
    lab = np.array([C.EXH, C.FUEL, C.EXH, C.FUEL, C.EXH, C.FUEL, C.NEU])
    y = np.array([1.0, 2.0, -1.0, 0.5, 0.0, 1.5, 9.0])
    cb = C.contrast_blocks(blk, lab, y, 3)
    D, t = C.contrast_t(*cb)
    mA, mB = 0.0, 4.0 / 3.0
    assert abs(D[0] - (mA - mB)) < 1e-12
    z = np.array([(1 - mA) / 3 - (2 - mB) / 3, (-1 - mA) / 3 - (0.5 - mB) / 3, (0 - mA) / 3 - (1.5 - mB) / 3])
    se = math.sqrt(3 / 2 * (z @ z))
    assert abs(t[0] - D[0] / se) < 1e-12
    cc = C.centred(cb)
    assert abs(C.contrast_t(*cc)[0][0]) < 1e-12
    tw = C.resample_t(cc, 50, np.random.default_rng(1), delta=-5.0)
    assert np.nanmean(tw) < 0


def _path(n: int, t0: int, px) -> dict:
    ts = t0 + H * np.arange(n, dtype=np.int64)
    c = np.asarray(px, float)
    return {"ts": ts, "o": c.copy(), "h": c * 1.001, "l": c * 0.999, "c": c}


def test_r72_stop_and_horizon():
    t0 = 0
    n = 200
    px = np.full(n, 100.0)
    px[100:] = 110.0
    p = _path(n, t0, px)
    cm = t0 + 4 * H * np.arange(1, n // 4 + 1, dtype=np.int64)
    d = {"path": p, "close_ms": cm, "close": np.interp(cm - H, p["ts"], p["c"])}
    tr = {"side": 1, "entry": 100.0, "stop": 90.0}
    den = abs(math.log(0.9))
    r = C.r72(tr, d, np.array([4]))   # t = 20 h: horizon ends at 92 h, before the jump at 100 h
    assert abs(r[0]) < 1e-12
    r = C.r72(tr, d, np.array([10]))  # t = 44 h: ends at 116 h, after the jump
    assert abs(r[0] - math.log(1.1) / den) < 1e-12
    px2 = px.copy()
    px2[60:] = 80.0                   # gap through the stop at 60 h
    p2 = _path(n, t0, px2)
    d2 = {"path": p2, "close_ms": cm, "close": np.interp(cm - H, p2["ts"], p2["c"])}
    r = C.r72(tr, d2, np.array([4]))
    assert abs(r[0] - math.log(0.8) / den) < 1e-12
    assert np.isnan(C.r72(tr, d, np.array([len(cm) - 1]))[0])


def test_card_series_equals_frozen_oi_features():
    rng = np.random.default_rng(3)
    n = 600
    t0 = 1_700_000_000_000 // H * H
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    p = _path(n, t0, px)
    oi_v = 1e6 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    oi = {"ts": p["ts"].copy(), "known": p["ts"] + C.OI_KNOWN_LAG, "oi": oi_v}
    as_of = np.array([t0 + H * k for k in (100, 250, 401, 599)], np.int64)
    se = C.card_series(as_of, oi, p)
    tz = pl.Datetime("us", "UTC")
    for i, t in enumerate(as_of):
        j = int(np.searchsorted(oi["known"], t, side="right"))
        a = max(0, j - C.OI_PRINTS)
        odf = pl.DataFrame({"event_ts": oi["ts"][a:j], "oi": oi_v[a:j], "known_ts": oi["known"][a:j]}).with_columns(
            pl.col("event_ts").cast(pl.Datetime("ms", "UTC")).cast(tz), pl.col("known_ts").cast(pl.Datetime("ms", "UTC")).cast(tz))
        m = p["ts"] + H <= t
        bdf = pl.DataFrame({"close_ts": p["ts"][m] + H, "close": p["c"][m]}).with_columns(pl.col("close_ts").cast(pl.Datetime("ms", "UTC")).cast(tz))
        s1 = CH.sigma_1h(bdf)
        s24 = s1 * math.sqrt(24)
        for side in (1, -1):
            ref = CH.oi_features(odf, bdf, datetime.fromtimestamp(int(t) / 1000, UTC), side, s24)
            fav = C.fav_of(se["dpx24"][i:i + 1], se["s24"][i:i + 1], side)[0]
            assert ref["dln_oi_24h"] == se["dln24"][i]
            assert ref["fav_sig_24h"] == fav
            assert C.klass(np.array([fav]), np.array([se["dln24"][i]]))[0] == C.klass_frozen(ref["fav_sig_24h"], ref["dln_oi_24h"])


def test_shift_and_state_idx():
    x = np.array([np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, np.nan])
    valid = np.array([False, True, True, True, True, True, True, True, False])
    q = C.shift_series(x, valid, 1)   # 6 closes
    assert np.isnan(q[0]) and np.isnan(q[-1])
    assert list(q[1:8]) == list(np.roll(x[1:8], 6))
    cm = 4 * H * np.arange(1, 30, dtype=np.int64)
    d = {"close_ms": cm}
    ix = C.state_idx({"entry_ms": int(cm[2]), "exit_ms": int(cm[20])}, d)
    assert cm[ix[0]] - cm[2] == 24 * H and cm[ix[-1]] < cm[20] and cm[ix[-1] + 1] == cm[20]
