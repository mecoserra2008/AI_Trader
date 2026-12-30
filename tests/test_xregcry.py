"""XREGCRY offline tests (synthetic data only; no lake, no data/research reads)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.xregcry import common as C
from ai_trader.research.xregcry import data as D


def test_calendar_matches_seasonality_and_crysess():
    from ai_trader.features.seasonality import NYSE_HOLIDAYS
    from ai_trader.research.crysess import common as CC

    seas = {d.isoformat() for d in NYSE_HOLIDAYS if "2020-01-01" <= d.isoformat() <= "2027-12-31"}
    assert C.HOLIDAYS == seas
    hh = np.arange(C.ms(2025, 1, 1), C.ms(2025, 3, 1), C.H1, dtype=np.int64)
    a, b = C.labels(hh), CC.labels(hh)
    assert all(np.array_equal(a[k], b[k]) for k in b)


def test_dst_holidays_and_early_closes_2021_2023():
    def is_open(t):
        return bool(C.labels([t])["open"][0])

    assert is_open(C.ms(2021, 3, 12, 14)) and is_open(C.ms(2021, 3, 15, 13)) and not is_open(C.ms(2021, 3, 15, 14))
    assert is_open(C.ms(2022, 11, 7, 14)) and not is_open(C.ms(2022, 11, 7, 13))
    assert not is_open(C.ms(2021, 12, 24, 14)) and not is_open(C.ms(2022, 6, 20, 13)) and not is_open(C.ms(2023, 1, 2, 14))
    e = C.labels(np.arange(C.ms(2023, 7, 3, 13), C.ms(2023, 7, 3, 21), C.H1, dtype=np.int64))
    assert e["et_hour"][e["cash"]].tolist() == [10, 11, 12]
    full = C.labels(np.arange(C.ms(2022, 3, 2, 5), C.ms(2022, 3, 3, 5), C.H1, dtype=np.int64))   # a normal Wednesday (EST)
    assert full["et_hour"][full["cash"]].tolist() == [10, 11, 12, 13, 14, 15]


def test_coin_tables_share_hand_day():
    from ai_trader.research.crysess.data import share_half

    d0 = C.ms(2021, 3, 15)
    ev = np.arange(d0, d0 + 2 * C.DAY, C.H1, dtype=np.int64)
    L = C.labels(ev)
    ret = np.where(L["cash"], 0.02, 0.01)
    dd, hh = D.coin_tables("A", {"ev": ev, "ret": ret, "z": ret / 0.01, "valid": np.ones(len(ev), bool)}, {"W": (d0, d0 + 2 * C.DAY)})
    sh = share_half(dd, d0 - C.DAY, d0 + 3 * C.DAY)
    assert sh.height == 1
    assert abs(float(sh["u"][0]) - 6 * 4e-4 / (6 * 4e-4 + 18 * 1e-4)) < 1e-12
    assert int(hh["n_all"][0]) == len(ev)


def test_flat_profile_share_is_quarter_on_average():
    rng = np.random.default_rng(0)
    r = rng.standard_t(4, size=(4000, 24))
    u = (r[:, 10:16] ** 2).sum(1) / (r ** 2).sum(1)
    assert abs(u.mean() - 0.25) < 0.01


def _panel(T=6000, N=30, mode="const", seed=1):
    rng = np.random.default_rng(seed)
    rb = rng.standard_normal(T) * 0.01
    R = np.empty((T, N + 1))
    R[:, 0] = rb
    for j in range(1, N + 1):
        beta = rng.uniform(0.3, 1.7) if mode == "const" else 1.0
        R[:, j] = beta * rb + 0.012 * rng.standard_normal(T)
    R[0, :] = np.nan
    ts = C.ms(2022, 1, 3) - 3000 * C.H1 + np.arange(T, dtype=np.int64) * C.H1
    return {"symbols": ["BTCUSDT"] + [f"C{j}USDT" for j in range(N)], "ts": ts, "R": R, "first": np.ones(N + 1, int)}


def test_osa_rows_windows():
    P = _panel()
    st = np.abs(P["R"][:, 0]) > 0.015
    o = C.ms(2022, 1, 3)
    r = D.osa_rows(P, st, o, o + 1, with_target=True)
    i = int(np.searchsorted(P["ts"], o))
    x, y = P["R"][i - 719:i, 1], P["R"][i - 719:i, 0]
    assert abs(r.filter(pl.col("sym") == "C0USDT")["L"][0] - np.corrcoef(x, y)[0, 1]) < 1e-12
    x2, y2 = P["R"][i - 2160:i, 1], P["R"][i - 2160:i, 0]
    assert abs(r.filter(pl.col("sym") == "C0USDT")["L2160"][0] - np.corrcoef(x2, y2)[0, 1]) < 1e-12
    s = st[i:i + 720]
    xs, ys = P["R"][i:i + 720, 1][s], P["R"][i:i + 720, 0][s]
    assert abs(r.filter(pl.col("sym") == "C0USDT")["Y"][0] - np.corrcoef(xs, ys)[0, 1]) < 1e-12
    r0 = D.osa_rows(P, st, o, o + 1, with_target=False)
    assert r0["Y"].is_nan().all()


def test_osa_segment_rule_directions():
    from ai_trader.research.xregcry.run import osa_segment

    P = _panel(T=9000, N=40, mode="const", seed=3)
    st = np.abs(P["R"][:, 0]) > 0.012
    rows = D.osa_rows(P, st, C.ms(2022, 1, 3), C.ms(2022, 4, 1), with_target=True)
    r = osa_segment(rows, 5)
    assert r["origins"] >= 5
    assert r["test"]["mean"] > 0                      # constant betas: the longer window ranks better


def test_share_rule_planted_and_null():
    rng = np.random.default_rng(4)
    n = 300
    tr = rng.standard_normal(n)
    X1, X2 = rng.standard_normal((n, 5)), rng.standard_normal((n, 5))
    on = C.share_test(tr + 0.8 * rng.standard_normal(n), X1, tr + 0.8 * rng.standard_normal(n), X2, reps=200, n_perm=100)
    off = C.share_test(rng.standard_normal(n), X1, rng.standard_normal(n), X2, reps=200, n_perm=100)
    assert on["pass"] and not off["pass"]


def test_two_part_and_holm():
    assert C.two_part(True, False, True, False) == ("supports", "supports", "supports")
    assert C.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert C.two_part(False, True, False, False)[2] == "contradicts"
    h = C.holm({"a": 0.01, "b": 0.04})
    assert h["a"] == 0.02 and h["b"] == 0.04


def test_breakeven_share():
    from ai_trader.research.xregcry.run import breakeven_share

    u = np.linspace(0.25, 0.35, 50)
    j = pl.DataFrame({"u": u, "u_2": u})
    b = breakeven_share(j)
    assert b["scale_top"] > 1 > b["scale_bottom"]
    assert math.isclose(b["stop_move_top_sigma"], 4 * abs(b["scale_top"] - 1))


def test_guard_refuses_outside(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")


def test_later_refuses_before_read_date():
    from ai_trader.research.xregcry import later as LT

    if LT._now_ms() < LT.L_READ:
        with pytest.raises(SystemExit):
            LT.corr_l()


def test_power_helpers():
    assert 0.0 < C.power_trait(0.3, 150, 5) < 1.0
    assert C.power_mean(0.01, 0.006) > C.power_mean(0.005, 0.006)
