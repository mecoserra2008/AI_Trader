"""Offline tests for FLOWPTS (IDEATION-24 CHREST part 1): the card's flow points via the frozen functions, the bank's day-shift
mapping, the read-time lines and the forward read's date guard."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.flowpts import common as C
from ai_trader.research.flowpts import later as L


def _m1(t: datetime, n: int, buy: float, sell: float, px0: float = 100.0, drift: float = 0.0) -> pl.DataFrame:
    ts = [t - timedelta(minutes=n - i) for i in range(n)]
    px = [px0 * (1 + drift * i / n) for i in range(n)]
    return pl.DataFrame({"event_ts": ts, "close": px, "b": [buy] * n, "s": [sell] * n, "big": [1000.0] * n}).with_columns(
        pl.col("event_ts").cast(pl.Datetime("us", "UTC")))


def test_points_imbalance_against_side():
    t = datetime(2026, 12, 1, 12, tzinfo=UTC)
    m = _m1(t, 72 * 60 - 1, buy=40.0, sell=60.0)          # sellers dominate: imbalance -0.2
    r_long = C.points_at(m, None, t, +1)
    r_short = C.points_at(m, None, t, -1)
    assert r_long["scored"] and r_long["pts"]["F_imb"] == 1
    assert r_short["pts"]["F_imb"] == 0
    assert r_long["pts"]["F_liq"] == 0                    # no liquidations recorded -> 0 / 0 -> not a squeeze


def test_points_not_scored_below_coverage():
    t = datetime(2026, 12, 1, 12, tzinfo=UTC)
    m = _m1(t, 300, buy=40.0, sell=60.0)                  # 5 h of minutes: 24 h coverage < 0.5
    r = C.points_at(m, None, t, +1)
    assert not r["scored"] and "F_imb" not in r["pts"] and "F_cvd" not in r["pts"]


def test_liq_squeeze_and_floor():
    t = datetime(2026, 12, 1, 12, tzinfo=UTC)
    m = _m1(t, 72 * 60 - 1, buy=50.0, sell=50.0)
    liq = pl.DataFrame({"event_ts": [t - timedelta(hours=1)] * 2, "side": ["long", "short"], "price": [1.0, 1.0], "size": [3000.0, 100.0],
                        "known_ts": [t - timedelta(hours=1)] * 2}).with_columns(pl.col("event_ts").cast(pl.Datetime("us", "UTC")),
                                                                                  pl.col("known_ts").cast(pl.Datetime("us", "UTC")))
    r = C.points_at(m, liq, t, +1)
    assert r["pts"]["F_liq"] == 1                         # own 3,000 > 2 x 100
    r2 = C.points_at(m, liq, t, +1, liq_floor=C.LIQ_FLOOR_USD)
    assert r2["pts"]["F_liq"] == 0                        # below the USD 5,000 floor


def test_window_cuts_closed_candles():
    t = datetime(2026, 12, 1, 12, tzinfo=UTC)
    m = _m1(t + timedelta(minutes=5), 80 * 60, buy=1.0, sell=1.0)
    w, q = C.window(m, None, t)
    assert w["event_ts"].max() <= t - timedelta(minutes=1)
    assert w["event_ts"].min() > t - timedelta(hours=72)
    assert q is None


def test_bank_index_circular_same_slot():
    nd = int((C.BANK_TO - C.BANK_FROM) // C.DAY)
    t = np.asarray([C.BANK_FROM, C.BANK_FROM + 5 * C.H4, C.BANK_FROM + nd * C.DAY + 2 * C.H4])
    ix0 = C.bank_index(t, 0)
    assert list(ix0) == [0, 5, 2]
    ix1 = C.bank_index(t, 1)
    assert list(ix1) == [6, 11, 8]
    assert C.bank_index(np.asarray([C.BANK_FROM]), nd)[0] == 0


def test_placebo_labels_side_and_missing_symbol():
    n = len(C.bank_grid())
    bank = {"AUSDT": {"1": {"F": [C.ON] * n}, "-1": {"F": [C.OFF] * n}}}
    t = np.asarray([C.BANK_FROM, C.BANK_FROM + C.H4, C.BANK_FROM])
    lab = C.placebo_labels(bank, ["AUSDT", "BUSDT"], np.asarray([0, 0, 1]), np.asarray([1, -1, 1]), t, 3)
    assert list(lab) == [C.ON, C.OFF, C.NA]


def test_lines_floor_and_widest():
    rng = np.random.default_rng(0)
    narrow = rng.normal(0, 0.5, 2000)
    thr = C.lines({"a": narrow}, G=6)
    assert thr["lo"] == pytest.approx(-C.t_floor(6)) and thr["hi"] == pytest.approx(C.t_floor(6))
    wide = rng.normal(0, 3.0, 2000)
    thr2 = C.lines({"a": narrow, "b": wide}, G=6)
    assert thr2["lo"] < -C.t_floor(6) and thr2["hi"] > C.t_floor(6)


def test_repair_t_admissible_only():
    t = np.arange(0, 400 * C.DAY, C.H4, dtype=np.int64)
    rng = np.random.default_rng(1)
    lab = np.where(rng.random(len(t)) < 0.3, C.ON, C.OFF).astype(np.int8)
    y = rng.normal(size=len(t))
    blk = (t // (30 * C.DAY)).astype(np.int64)
    out = C.repair_t(t, lab, y, blk, int(blk.max() + 1), 30)
    assert len(out) > 10 and np.all(np.isfinite(out))


def test_read_refuses_before_date():
    with pytest.raises(SystemExit):
        L.read_mec(now=datetime(2027, 9, 13, tzinfo=UTC))


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
