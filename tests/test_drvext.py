"""DRVEXT offline tests: the card's driver point replica against the frozen desk driver_block, R72 against OIEXH's, the point codes,
beta-sign handling, the ON / OFF contrast, shifts and the output guard."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.desk import challenge as CH
from ai_trader.research.drvext import common as C
from ai_trader.research.oiexh import common as O

H = 3_600_000
T0 = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * 1000)


def _path(n: int, seed: int, beta: float = 1.0, base=None) -> dict:
    rng = np.random.default_rng(seed)
    r = rng.standard_t(4, n) * 0.004
    if base is not None:
        r = beta * np.diff(np.log(base["c"]), prepend=math.log(base["c"][0])) + 0.5 * r
    c = 100 * np.exp(np.cumsum(r))
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.002, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.002, n)))
    return {"ts": T0 + H * np.arange(n, dtype=np.int64), "o": o, "h": h, "l": lo, "c": c}


def _frame(p: dict, t: int) -> pl.DataFrame:
    tz = pl.Datetime("us", "UTC")
    ts = np.asarray(p["ts"], np.int64)
    m = (ts + H <= t) & (ts >= t - C.BAR_DAYS * C.DAY)
    return pl.DataFrame({"event_ts": ts[m], "close_ts": ts[m] + H, "open": p["o"][m], "high": p["h"][m], "low": p["l"][m], "close": p["c"][m]}).with_columns(
        pl.col("event_ts").cast(pl.Datetime("ms", "UTC")).cast(tz), pl.col("close_ts").cast(pl.Datetime("ms", "UTC")).cast(tz))


@pytest.mark.parametrize("beta", [0.9, -0.7])
def test_replica_equals_frozen_driver_block(beta):
    btc = _path(6000, 1)
    alt = _path(6000, 2, beta=beta, base=btc)
    ts = [T0 + H * k for k in (40, 60, 150, 900, 2000, 4100, 5990)]
    bs = C.btc_series(btc, np.asarray(ts))
    be = C.beta_at(C.joined(alt, btc), np.asarray(ts))
    for i, t in enumerate(ts):
        for side in (1, -1):
            _, prim = CH.driver_block("DOGEUSDT", side, {"BTCUSDT": _frame(btc, t), "DOGEUSDT": _frame(alt, t)}, {}, datetime.fromtimestamp(t / 1000, UTC))
            fav = C.fav_dir(np.asarray([side]), be[i:i + 1])
            lab = int(C.point(bs["gap_up"][i:i + 1], bs["gap_dn"][i:i + 1], fav)[0])
            if prim is None or "at_extreme_in_our_favour" not in prim:
                assert lab == C.NA
                continue
            assert (lab == C.ON) == prim["at_extreme_in_our_favour"]
            assert prim["fav_dir"] == ("up" if fav[0] > 0 else "down")
            assert prim["hi72"] == bs["hi72"][i] and prim["lo72"] == bs["lo72"][i] and prim["price"] == bs["c"][i]
            rb = prim.get("beta_30d_1h")
            assert (rb is None and not np.isfinite(be[i])) or rb == CH._r(be[i], 2)


def test_point_codes_and_threshold():
    gu = np.array([0.5, 0.5000001, np.nan, 3.0])
    gd = np.array([2.0, 0.1, 0.2, np.nan])
    assert C.point(gu, gd, np.array([1, 1, 1, 1])).tolist() == [C.ON, C.OFF, C.NA, C.OFF]
    assert C.point(gu, gd, np.array([-1, -1, -1, -1])).tolist() == [C.OFF, C.ON, C.ON, C.NA]


def test_fav_dir_beta_sign():
    assert C.fav_dir(np.array([1, -1, 1, -1]), np.array([0.8, 0.8, -0.2, np.nan])).tolist() == [1, -1, -1, -1]


def test_r72x_equals_oiexh_r72():
    btc = _path(900, 3)
    alt = _path(900, 4, base=btc)
    cm = T0 + H * np.arange(4, 900, 4, dtype=np.int64)
    d = {"path": alt, "close_ms": cm, "close": alt["c"][(cm - T0) // H - 1]}
    for side, stop in ((1, 0.93), (-1, 1.07)):
        tr = {"side": side, "entry": float(d["close"][5]), "stop": float(d["close"][5]) * stop, "entry_ms": int(cm[5]), "exit_ms": None}
        ix = np.arange(10, len(cm))
        r, dl = C.r72x(tr, d, ix, btc)
        ref = O.r72(tr, d, ix)
        assert np.array_equal(np.isfinite(r), np.isfinite(ref)) and np.array_equal(r[np.isfinite(r)], ref[np.isfinite(ref)])
        assert np.isfinite(dl[np.isfinite(r)]).all()


def test_on_off_contrast_and_repair():
    blk = np.array([0, 0, 1, 1, 2, 2, 2])
    lab = np.array([C.ON, C.OFF, C.ON, C.OFF, C.ON, C.OFF, C.NA])
    y = np.array([1.0, 2.0, -1.0, 0.5, 0.0, 1.5, 9.0])
    D, _ = C.contrast_t(*C.contrast_blocks(blk, lab, y, 3, C.ON, C.OFF))
    assert abs(D[0] - (0.0 - 4.0 / 3.0)) < 1e-12
    t = C.DAY * np.arange(200)
    lab2 = np.where(np.arange(200) % 3 == 0, C.ON, C.OFF)
    y2 = np.random.default_rng(0).normal(size=200)
    b2, G2 = C.era_blocks(t + C.ERAS["E2"][0], "E2")
    tb, nk = C.repair_worlds(t, lab2, y2, b2, G2, 30)
    assert nk > 0 and np.isfinite(tb).all()


def test_placebo_shift_keeps_missing():
    bs = {"gap_up": np.array([np.nan, 1.0, 2.0, 3.0, np.nan]), "gap_dn": np.array([np.nan, 0.1, 0.2, 0.3, np.nan])}
    bs["valid"] = np.isfinite(bs["gap_up"])
    gu, gd = C.placebo_gaps(bs, 1)
    assert np.isnan(gu[0]) and np.isnan(gu[-1]) and sorted(gu[1:4].tolist()) == [1.0, 2.0, 3.0]


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
