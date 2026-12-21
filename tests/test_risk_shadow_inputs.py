"""risk_inputs.v1 shadow: bounded multipliers that never add size or flip a side, k x sigma stop math, point in time."""

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.risk import shadow_inputs as S
from ai_trader.risk import shadow_nnxq as N

from .conftest import T0, make_bars

GRID = np.r_[np.linspace(-10, 10, 201), np.nan, np.inf, -np.inf]


# ------------------------------------------------------------------ multipliers


@pytest.mark.parametrize("side", ["long", "short", 1, -1, "buy", "sell"])
def test_crowding_bounded_and_longs_only(side):
    for x in GRID:
        g = S.crowding_mult(None if np.isnan(x) else float(x), side)
        assert 0.0 <= g <= 1.0
        if S.norm_side(side) < 0:
            assert g == 1.0


def test_crowding_registered_formula():
    assert S.crowding_mult(1.0, "long") == 1.0
    assert S.crowding_mult(0.0, "long") == 1.0
    assert S.crowding_mult(1.75, "long") == pytest.approx(0.5)
    assert S.crowding_mult(2.5, "long") == 0.0
    assert S.crowding_mult(5.0, "long") == 0.0
    assert S.crowding_mult(float("nan"), "long") == 1.0
    assert S.crowding_mult(None, "long") == 1.0


def test_scale_multipliers_bounded():
    for x in GRID:
        for m in (S.nnx_mult(float(x)), S.f4_mult(float(x))):
            assert m is None or 0.5 <= m <= 1.0
    assert S.nnx_mult(1.0) == 1.0 and S.nnx_mult(0.7) == 1.0 and S.nnx_mult(1.25) == pytest.approx(0.8) and S.nnx_mult(3.0) == 0.5
    assert S.f4_mult(1 / 3) == 1.0 and S.f4_mult(0.1) == 1.0 and S.f4_mult(0.5) == pytest.approx(0.75) and S.f4_mult(0.9) == 0.5
    assert S.scale_mult() == 1.0 and S.scale_mult(None, None) == 1.0
    assert S.scale_mult(0.9, 0.7) == pytest.approx(0.7)
    assert S.scale_mult(0.2) == 0.5
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, b = rng.uniform(-1, 3, 2)
        assert 0.5 <= S.scale_mult(a, b) <= 1.0


def test_norm_side_never_flips():
    assert S.norm_side("long") == 1 and S.norm_side("SHORT") == -1 and S.norm_side(-1) == -1
    with pytest.raises(ValueError):
        S.norm_side("flat")


# ------------------------------------------------------------------ stop math


def test_k_sigma_stop_math():
    assert S.k_sigma_stop(1.55, 0.02) == pytest.approx(0.031)
    assert S.k_sigma_stop(1.55, None) is None and S.k_sigma_stop(1.55, 0.0) is None and S.k_sigma_stop(1.55, float("nan")) is None
    d = S.k_sigma_stop(S.K_M0, 0.0125)
    lo, hi = S.stop_price(100.0, d, "long"), S.stop_price(100.0, d, "short")
    assert lo == pytest.approx(100 * math.exp(-d)) and hi == pytest.approx(100 * math.exp(d)) and lo < 100 < hi
    assert S.stop_log_dist(100.0, lo, "long") == pytest.approx(d)
    assert S.stop_log_dist(100.0, hi, "short") == pytest.approx(d)
    assert S.stop_log_dist(100.0, hi, "long") is None          # stop on the wrong side
    assert S.pct_of(d, "long") == pytest.approx(100 * (1 - math.exp(-d)))
    assert S.pct_of(d, "short") == pytest.approx(100 * (math.exp(d) - 1))


def test_ls_z_and_mkt():
    rng = np.random.default_rng(0)
    br = 0.5 + 0.05 * rng.standard_normal(600)
    w = br[-S.LS_WIN:]
    assert S.ls_z_last(br) == pytest.approx((br[-1] - w.mean()) / w.std())
    assert np.isnan(S.ls_z_last(br[: S.LS_WIN]))               # R3a: <= LS_WIN observations contribute nothing
    assert np.isnan(S.ls_mkt_from([1.0] * 9))
    assert S.ls_mkt_from([1.0] * 9 + [2.0, float("nan")]) == pytest.approx(1.1)


def test_f4_chain():
    rng = np.random.default_rng(2)
    r, g = rng.standard_normal(500), np.abs(rng.standard_normal(500))
    e = S.f4_edges(r, g)
    s = S.f4_state(r, g, e)
    assert s.min() >= 0 and s.max() <= 14
    assert np.bincount(s // 3, minlength=5).min() > 80 and np.bincount(s % 3, minlength=3).min() > 150
    C = np.zeros((15, 15))
    np.add.at(C, (s[:-1], s[1:]), 1)
    P = S.f4_probs(C, C.sum(0), 30.0)
    assert np.allclose(P.sum(1), 1.0)
    assert all(0 <= S.f4_p_high(P, i) <= 1 for i in range(15))
    assert S.f4_edges(r[:10], g[:10]) is None


def test_nnx_rho_is_one_for_the_desk_t():
    from scipy.stats import t as st

    nu, sc, lf = 3.5, 0.72, np.array([0.0, 0.2])
    q = np.zeros((2, 7))
    q[:, 0] = st.ppf(0.05, nu) * sc * np.exp(lf / 2)
    q[:, 6] = st.ppf(0.95, nu) * sc * np.exp(lf / 2)
    assert np.allclose(N.rho_from(q, nu, sc, lf), 1.0)
    assert np.allclose(N.rho_from(2 * q, nu, sc, lf), 2.0)
    assert N.origin_of(datetime(2026, 12, 21, 16, 8, 53, tzinfo=UTC)) == datetime(2026, 12, 21, 16, tzinfo=UTC)


# ------------------------------------------------------------------ point in time (temporary lake)


def _ls_rows(symbols, n, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in symbols:
        br = 0.5 + 0.05 * rng.standard_normal(n)
        for i in range(n):
            ev = T0 + timedelta(hours=4 * i)
            rows.append({"venue": "bybit", "period": "4h", "symbol": s, "event_ts": ev, "buy_ratio": float(br[i]),
                         "sell_ratio": float(1 - br[i]), "known_ts": ev + timedelta(hours=4, seconds=2)})
    return pl.DataFrame(rows).with_columns(pl.col(["event_ts", "known_ts"]).dt.cast_time_unit("ms"))


def test_point_in_time_bars_ls_and_rvx(lake):
    syms = S.majors()[:12]
    as_of = T0 + timedelta(days=100, hours=1)
    b = pl.concat([make_bars(1200, symbol="BTCUSDT", freq_h=4, seed=1)])
    lake.write("bars", b)
    ls = _ls_rows(syms, 1200)
    lake.write("ls_ratio", ls)
    ctx = S.Context(lake=lake, with_nnx=False)
    bars = ctx.bars4h("BTCUSDT", as_of)
    assert bars.height and bars["known_ts"].max() <= as_of and bars["close_ts"].max() <= as_of
    # LS_mkt equals the manual computation on rows known by as_of only (future rows exist in the lake)
    got = ctx.ls_mkt(as_of)
    zs = []
    for s in syms:
        d = ls.filter((pl.col("symbol") == s) & (pl.col("known_ts") <= as_of)
                      & (pl.col("event_ts") >= as_of - timedelta(days=S.LS_READ_DAYS))).sort("known_ts")
        zs.append(S.ls_z_last(d["buy_ratio"].to_numpy()))
    assert got["ls_mkt"] == pytest.approx(S.ls_mkt_from(zs))
    newest = datetime.fromisoformat(got["newest_known"])
    assert newest <= as_of
    # RVX forward rows known after as_of are ignored
    a = int(as_of.timestamp() * 1000)
    o = a // 3_600_000 * 3_600_000
    ctx._rvx_rows = [{"sym": "BTCUSDT", "origin": o, "known_ms": a + 1, "F_M0": 4e-4, "F_M2": 4e-4},
                     {"sym": "BTCUSDT", "origin": o - 3_600_000, "known_ms": a - 10, "F_M0": 1e-4, "F_M2": 2.5e-5}]
    rv = ctx.rvx_sigma("BTCUSDT", as_of)
    assert rv["m0"] == pytest.approx(0.01) and rv["m2"] == pytest.approx(0.005) and rv["source"] == "rvx_forward"
    # a NaN forecast at the newest known origin falls back to the previous finite one (per model); stale rows are ignored
    ctx._rvx_rows += [{"sym": "BTCUSDT", "origin": o, "known_ms": a - 5, "F_M0": float("nan"), "F_M2": 1e-4},
                      {"sym": "BTCUSDT", "origin": o - 5 * 3_600_000, "known_ms": a - 10, "F_M0": 9e-4, "F_M2": 9e-4}]
    rv = ctx.rvx_sigma("BTCUSDT", as_of)
    assert rv["m0"] == pytest.approx(0.01) and rv["m2"] == pytest.approx(0.01)


def test_compute_never_increases_size_or_flips_side(lake):
    as_of = T0 + timedelta(days=100, hours=1)
    lake.write("bars", make_bars(1200, symbol="BTCUSDT", freq_h=4, seed=1))
    lake.write("ls_ratio", _ls_rows(S.majors()[:12], 1200))
    ctx = S.Context(lake=lake, with_nnx=False)
    ctx._rvx_rows = []
    ctx._m0 = {"fits": {}}
    for side in ("long", "short"):
        entry = float(ctx.bars4h("BTCUSDT", as_of)["close"][-1])
        stop = entry * (0.95 if side == "long" else 1.05)
        out = S.compute(as_of, "BTCUSDT", side, entry, stop, ctx=ctx)
        assert out["side"] == side
        assert 0.0 <= out["crowding_mult"] <= 1.0 and 0.5 <= out["scale_mult"] <= 1.0 and 0.0 <= out["size_mult"] <= 1.0
        assert out["size_mult"] == pytest.approx(out["crowding_mult"] * out["scale_mult"])
        if side == "short":
            assert out["crowding_mult"] == 1.0
        assert out["stop_k_sigma"]["primary"] == "4h_ewma"     # no M0 forecast in this lake
        d = out["stop_k_sigma"]["4h_ewma"]
        assert d == pytest.approx(S.K_EWMA_4H * out["sigma_ewma_4h"], rel=1e-4)
        assert out["stop_k_sigma"]["24h_ewma"] == pytest.approx(S.K_EWMA_24H * math.sqrt(6) * out["sigma_ewma_4h"], rel=1e-4)
        sp = out["shadow_stop_price"]
        assert (sp < entry) if side == "long" else (sp > entry)
        assert out["last_4h_bar"] is not None and datetime.fromisoformat(out["last_4h_bar"]) + timedelta(hours=4) <= as_of
    with pytest.raises(ValueError):
        S.compute(as_of, "SPYUSDT", "long", 1.0, None, ctx=ctx)
