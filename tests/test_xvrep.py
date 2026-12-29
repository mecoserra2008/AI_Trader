"""XVREP (offline, synthetic): TP-unit geometry, crossing types, the Delta estimator's guards, the week sign test, the later
read's date guard and the output guard."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.xvrep import common as C
from ai_trader.research.xvrep import fread_tf, later, tpwick


def _bars(n: int = 260, spike_at: int | None = None, mark_spike: bool = False, seed: int = 1):
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 10, 1, tzinfo=UTC)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    hi, lo = c * 1.001, c * 0.999
    mhi, mlo = hi.copy(), lo.copy()
    if spike_at is not None:
        hi[spike_at] = c[spike_at] * 1.2
        if mark_spike:
            mhi[spike_at] = c[spike_at] * 1.2
    ts = [t0 + timedelta(hours=i) for i in range(n)]
    last = pl.DataFrame({"event_ts": ts, "close": c, "high": hi, "low": lo}).with_columns(pl.col("event_ts").cast(pl.Datetime("ms", "UTC")))
    mark = pl.DataFrame({"event_ts": ts, "close": c, "high": mhi, "low": mlo}).with_columns(pl.col("event_ts").cast(pl.Datetime("ms", "UTC")))
    return last, mark


def test_long_tp_last_only_and_both():
    last, mark = _bars(spike_at=200)
    u = tpwick.units("X", last, mark, levels=((2.0, 1.5),))
    lg = u.filter((pl.col("side") == "long") & (pl.col("fl") > 0) & (pl.col("t_cross") == int(last["event_ts"][200].timestamp() * 1000)))
    assert lg.height > 0 and (lg["fm"] != lg["fl"]).all()          # last reached the TP, mark did not in that hour
    assert not lg["below"].any()                                      # a long TP sits above the entry
    last2, mark2 = _bars(spike_at=200, mark_spike=True)
    u2 = tpwick.units("X", last2, mark2, levels=((2.0, 1.5),))
    lg2 = u2.filter((pl.col("side") == "long") & (pl.col("t_cross") == int(last2["event_ts"][200].timestamp() * 1000)))
    assert lg2.height > 0 and (lg2["fm"] == lg2["fl"]).all()


def test_stop_side_puts_level_below_for_long():
    last, mark = _bars()
    u = tpwick.units("X", last, mark, levels=((1.0, 1.5),), stop_side=True)
    if u.height:
        x = u.filter(pl.col("side") == "long")
        assert x["below"].all()


def test_part_split():
    p = tpwick.part_of(np.array([C.ms(2026, 10, 7), C.ms(2026, 10, 8), C.ms(2026, 11, 30, 23), C.ms(2026, 12, 1)]))
    assert list(p) == ["", "A", "A", "B"]


def test_study_part_guards_small_samples():
    df = pl.DataFrame({"ctype": ["last_only"] * 5 + ["both"] * 5, "back1": [True] * 10, "t_cross": [0] * 10, "back4": [True] * 10,
                       "back0": [True] * 10, "symbol": ["X"] * 10, "dist": [3.0] * 10})
    assert tpwick.study_part(df)["plus1h"] is None


def test_study_part_detects_delta():
    n = 400
    days = np.repeat(np.arange(40), 10) * C.DAY
    lo = pl.DataFrame({"ctype": "last_only", "back1": np.arange(n) % 10 < 8, "t_cross": days, "back4": True, "back0": True, "symbol": "X", "dist": 3.0})
    bo = pl.DataFrame({"ctype": "both", "back1": np.arange(n) % 10 < 4, "t_cross": days, "back4": True, "back0": True, "symbol": "X", "dist": 3.0})
    r = tpwick.study_part(pl.concat([lo, bo]))["plus1h"]
    assert abs(r["delta"] - 0.4) < 1e-12 and r["p_reg"] < 0.05


def test_week_sign():
    y = np.array([-2.0] * 6 + [0.0] * 2)
    g = np.array([1, 1, 2, 2, 3, 3, 4, 4])
    r = fread_tf.week_sign(y, g)
    assert r["weeks"] == 4 and r["below"] == 3
    assert fread_tf.week_sign(np.array([]), np.array([]))["p"] is None


def test_later_read_refuses_early():
    with pytest.raises(SystemExit):
        later.read(datetime(2027, 7, 14, tzinfo=UTC))


def test_guard_refuses_outside():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "config" / "x.json")
