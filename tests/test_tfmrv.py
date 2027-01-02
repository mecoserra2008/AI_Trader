"""Offline tests for TFMRV (synthetic data only; no by1h, no lake)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research.tfmrv import common as C
from ai_trader.research.tfmrv import data as D
from ai_trader.research.tfmrv import models as M
from ai_trader.research.tfmrv import stats as S


def _panel(n_coins=6, n_days=420, seed=0, b=(0.4, 0.3, 0.2), a=-2.0):
    rng = np.random.default_rng(seed)
    rows = []
    d0 = C.ms(datetime(2024, 12, 1, tzinfo=UTC))
    for i in range(n_coins):
        start = i * 20
        lrv = [a / (1 - sum(b))] * 30
        for _ in range(n_days - start):
            w = np.log(np.mean(np.exp(lrv[-5:])))
            m = np.log(np.mean(np.exp(lrv[-22:])))
            lrv.append(a + b[0] * lrv[-1] + b[1] * w + b[2] * m + 0.5 * rng.standard_normal())
        lrv = np.asarray(lrv[30:])
        days = d0 + (start + np.arange(len(lrv))) * C.DAY
        rv = np.exp(lrv)
        rows.append(pl.DataFrame({"symbol": f"C{i}USDT", "day": days, "rv": rv, "lr": 0.5 * lrv, "lqv": 10 + 0.1 * rng.standard_normal(len(lrv)),
                                  "sigma_1h": np.sqrt(rv / 24), "har_var": rv, "rv24": rv, "age": (start + np.arange(len(lrv))).astype(float) + 10}))
    return pl.concat(rows)


def test_month_starts():
    ms = C.month_starts(datetime(2025, 11, 15, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC))
    assert [m.strftime("%Y-%m") for m in ms] == ["2025-12", "2026-01"]


def test_guard_refuses_outside_paths():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")


def test_dense_windows_and_har_inputs():
    p = _panel(n_coins=2, n_days=100)
    p = p.with_columns(pl.when((pl.col("symbol") == "C0USDT") & (pl.col("day") == p["day"].min() + 50 * C.DAY)).then(None)
                       .otherwise(pl.col("rv")).alias("rv"))
    Dn = D.Dense(p)
    a, _ = Dn.start["C0USDT"]
    # the gap at day 50 breaks every window that contains it (ends 50 .. 79)
    assert not Dn.win_ok[a + 50:a + 80].any()
    assert Dn.win_ok[a + 29] and Dn.win_ok[a + 80]
    X = Dn.har_x()
    assert np.isnan(X[a + 20]).all()                  # fewer than 22 days
    rv = Dn.rv[a + 8:a + 30]
    assert X[a + 29, 2] == pytest.approx(np.log(rv.mean()))
    assert X[a + 29, 1] == pytest.approx(np.log(Dn.rv[a + 25:a + 30].mean()))
    # windows never cross coins
    b0, _ = Dn.start["C1USDT"]
    assert not Dn.win_ok[b0:b0 + 29].any()


def test_panel_har_recovers_pooled_slopes_and_is_point_in_time():
    p = _panel(n_coins=8, n_days=600)
    Dn = D.Dense(p)
    F = M.mondays(C.ms(C.FILE_START), int(Dn.day.max()) + C.DAY)
    ph = M.PanelHAR(Dn, F)
    fit = ph.fits()
    k = len(F) - 1
    assert np.allclose(fit["b"][k, 1:], [0.4, 0.3, 0.2], atol=0.08)
    # a fit time before any coin has 180 days gives no fit
    assert np.isnan(fit["b"][0]).all()
    # adding a huge outcome after fit time F[k0] does not change the fit at F[k0]
    k0 = k - 10
    p2 = p.with_columns(pl.when(pl.col("day") >= F[k0]).then(pl.col("rv") * 50).otherwise(pl.col("rv")).alias("rv"))
    fit2 = M.PanelHAR(D.Dense(p2), F).fits()
    assert np.allclose(fit["b"][k0], fit2["b"][k0])


def test_signflip_null_is_centred_and_compare_detects_a_clear_gain():
    rng = np.random.default_rng(1)
    n_days, n_coin = 200, 20
    t = np.repeat(np.arange(n_days) * C.DAY, n_coin)
    coin = np.tile(np.arange(n_coin), n_days)
    rv = np.exp(rng.standard_normal(len(t)))
    f_good = rv * np.exp(0.3 * rng.standard_normal(len(t)))
    f_bad = rv * np.exp(1.0 * rng.standard_normal(len(t)))
    r = S.compare(t, coin, rv, f_bad, f_good, B=300)
    assert r["verdict"] == "supports" and r["rel"] < 0
    nul = S.signflip(t, coin, S.ql(rv, f_bad) - S.ql(rv, f_good), 300)
    assert abs(np.median(nul)) < 0.5
    r2 = S.compare(t, coin, rv, f_good, f_bad, B=300)
    assert r2["verdict"] == "contradicts"


def test_transformer_size_and_forecast_shape(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setitem(C.TF, "epochs", 1)
    monkeypatch.setitem(C.TF, "max_train", 300)
    p = _panel(n_coins=3, n_days=200)
    Dn = D.Dense(p)
    e = Dn.target_rows()
    model, info = M.train_tfm(Dn, e, 7)
    assert info["params"] < 10_000 and info["n_train"] == 300
    f, mu, sd = M.predict_tfm(model, Dn, e[:50])
    assert f.shape == (50,) and np.isfinite(f).all() and (f > 0).all() and (sd > 0).all()
    model2, _ = M.train_tfm(Dn, e, 7)
    assert np.allclose(M.predict_tfm(model2, Dn, e[:50])[0], f)          # fixed seed -> identical forecasts
