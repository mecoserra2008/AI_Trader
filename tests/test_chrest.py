"""Offline tests for CHREST part 2 (IDEATION-24 programme 4): the card's zone rule, the zone replica's point-in-time walk on synthetic bars,
the per-state side mapping, the placebo shift of the zone series, the Bar stand-in and the later read's date guard."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.desk import challenge as CH
from ai_trader.research.chrest import common as C
from ai_trader.research.chrest import later as L


def _bars(n: int = 24 * 60, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * 1000)
    r = rng.standard_t(4, n) * 0.006
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100.0, c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.002, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.002, n)))
    v = rng.uniform(50, 150, n)
    return pl.DataFrame({"ts": t0 + np.arange(n, dtype=np.int64) * C.H1_MS, "o": o, "h": h, "l": lo, "c": c, "v": v, "turnover": v * c})


def test_card_rule_matches_build_card():
    z = [{"d_sigma": 2.0, "confluence": 2}, {"d_sigma": 0.5, "confluence": 1}]
    assert C.card_rule(z) == 1
    assert C.card_rule([{"d_sigma": 2.01, "confluence": 3}, {"d_sigma": 0.3, "confluence": 1}]) == 0
    assert C.card_rule([]) == 0
    assert CH.ZONE_SIG1H == 2.0 and CH.ZONE_CONF == 2


def test_zone_walk_point_in_time_and_codes():
    b1 = _bars()
    ts = b1["ts"].to_numpy()
    emit = ts[24 * 40::4][:40] + C.H1_MS                      # closes of bars, after 40 days
    sig_cm = ts + C.H1_MS
    sig = np.full(len(ts), 0.006)
    z = C.zone_walk(b1, emit, sig_cm, sig)
    assert set(np.unique(z["z_up"])) <= {0, 1} and set(np.unique(z["z_dn"])) <= {0, 1}
    # future bars changed: the flags at earlier closes are unchanged
    cut = int(emit[20])
    b2 = b1.with_columns(pl.when(pl.col("ts") >= cut).then(pl.col("c") * 1.5).otherwise(pl.col("c")).alias("c"),
                         pl.when(pl.col("ts") >= cut).then(pl.col("h") * 1.5).otherwise(pl.col("h")).alias("h"))
    z2 = C.zone_walk(b2, emit, sig_cm, sig)
    assert np.array_equal(z["z_up"][:21], z2["z_up"][:21]) and np.array_equal(z["z_dn"][:21], z2["z_dn"][:21])
    # fewer than 720 bars before the close: not scored
    z3 = C.zone_walk(b1, np.asarray([ts[100] + C.H1_MS]), sig_cm, sig)
    assert z3["z_up"][0] == C.NA


def test_zone_walk_rule_from_features():
    """Every flagged side has a first hit zone inside 2 sigma with confluence >= 2; unflagged sides have no hit."""
    b1 = _bars(seed=3)
    ts = b1["ts"].to_numpy()
    emit = ts[24 * 35::6][:60] + C.H1_MS
    z = C.zone_walk(b1, emit, ts + C.H1_MS, np.full(len(ts), 0.006))
    for sd in ("up", "dn"):
        on = z[f"z_{sd}"] == 1
        assert np.all(np.round(z[f"d_hit_{sd}"][on], 2) <= CH.ZONE_SIG1H)
        assert np.all(z[f"c_hit_{sd}"][on] >= CH.ZONE_CONF)
        assert np.all(z[f"n_hit_{sd}"][~on] == 0)


def test_state_zone_side_mapping():
    g = {"z_up": np.array([1, 0, -1, 1], np.int8), "z_dn": np.array([0, 1, 1, -1], np.int8)}
    out = C.state_zone(g, np.array([0, 1, 2, 3]), np.array([1, 1, -1, -1]))
    assert out.tolist() == [1, 0, 1, -1]


def test_placebo_shift_keeps_geometry():
    from ai_trader.research.chmom import common as CM

    x = np.r_[np.full(5, -1), np.arange(60) % 2, np.full(5, -1)].astype(np.int8)
    s = np.nan_to_num(CM.shift_series(np.where(x >= 0, x, np.nan), x >= 0, 3), nan=-1).astype(np.int8)
    assert np.array_equal(s[:5], x[:5]) and np.array_equal(s[-5:], x[-5:])
    assert s[5:65].sum() == x[5:65].sum()


def test_bar_stand_read_asof():
    b1 = _bars(200)
    st = C.BarStand(b1)
    t0 = datetime(2024, 1, 2, tzinfo=UTC)
    t1 = datetime(2024, 1, 3, tzinfo=UTC)
    df = st.read_asof("bars", t1, symbols=["X"], start=t0, end=t1, filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                      columns=["event_ts", "open", "high", "low", "close", "volume"])
    assert df.height == 24 and df.columns == ["event_ts", "open", "high", "low", "close", "volume"]
    with pytest.raises(ValueError):
        st.read_asof("funding", t1)


def test_later_refuses_early():
    with pytest.raises(SystemExit):
        L.read_mec(now=datetime(2027, 3, 1, tzinfo=UTC))


def test_guard_refuses_other_paths(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
