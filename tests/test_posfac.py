"""POSFAC (block POS) offline tests on synthetic data: inference helpers (NW / DM, Holm / BH, verdict rules, Driscoll-Kraay),
point-in-time feature helpers (trailing z excludes the current row, as-of lookups respect known_ts and staleness, the
T-bill release lag), the factor (standardised average, training-only PC1), the Binance taker imbalance window, the horizon
shift and the nested walk-forward comparison."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research.posfac import common as C


def test_nw_matches_fundr_and_dm_sign():
    from ai_trader.research.fundr import persist as FP

    rng = np.random.default_rng(0)
    x = rng.normal(0.1, 1, 2000)
    t_fundr = FP.nw_t(x, 6)
    r = C.dm(x, 6)
    assert abs(r["t"] - t_fundr) < 1e-12 and r["t"] > 2 and r["p_one"] < 0.05 and abs(r["p_one"] + r["p_neg"] - 1) < 1e-12
    assert C.dm(-x, 6)["t"] < -2
    assert C.dm(x[:5], 6)["t"] is None


def test_holm_bh_and_verdicts():
    p = {"a": 0.01, "b": 0.02, "c": 0.04, "d": None}
    h = C.holm(p)
    assert h["a"] == pytest.approx(0.03) and h["b"] == pytest.approx(0.04) and h["c"] == pytest.approx(0.04) and h["d"] is None
    q = C.bh(p)
    assert q["c"] == pytest.approx(0.04) and q["a"] == pytest.approx(0.03)
    assert C.seg_verdict(0.1, 0.01, 0.99) == "supports"
    assert C.seg_verdict(0.1, 0.01, 0.99, p_adj=0.07) == "inconclusive"
    assert C.seg_verdict(-0.1, 0.99, 0.01) == "contradicts"
    assert C.seg_verdict(None, None, None) == "inconclusive"
    assert C.overall("supports", "supports") == "supports" and C.overall("supports", "inconclusive") == "inconclusive"
    assert C.overall("contradicts", "supports") == "contradicts"


def test_ols_dk_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(1)
    T, M = 400, 2
    tid = np.repeat(np.arange(T), M)
    X = np.column_stack([np.ones(T * M), rng.normal(size=T * M)])
    y = 0.3 * X[:, 1] + rng.normal(size=T)[tid] + rng.normal(size=T * M)
    r = C.ols_dk(y, X, tid, 3)
    o = sm.OLS(y, X).fit(cov_type="hac-groupsum", cov_kwds={"time": tid, "maxlags": 3})
    assert np.allclose(r["b"], o.params, atol=1e-10)
    assert np.allclose(np.sqrt(np.diag(r["V"])), o.bse, rtol=0.02)


def test_trailing_z_excludes_current_and_needs_history():
    t = np.arange(400, dtype=np.int64) * 8 * C.H
    x = np.r_[np.zeros(300) + np.arange(300) % 2, [100.0], np.zeros(99)]
    z = C.trailing_z(t, x, days=365, min_n=270)
    assert np.all(np.isnan(z[:270]))
    assert z[300] == C.Z_CLIP                      # an outlier is not part of its own window, clipped at +4
    assert np.isfinite(z[301])


def test_asof_value_respects_known_and_stale():
    ev = np.array([0, 10, 20], dtype=np.int64) * C.H
    kn = ev + 2 * C.H
    v = np.array([1.0, 2.0, 3.0])
    t = np.array([1, 2, 11, 12, 40], dtype=np.int64) * C.H
    o = C.asof_value(kn, ev, v, t, stale_ms=15 * C.H)
    assert np.isnan(o[0]) and o[1] == 1.0 and o[2] == 1.0 and o[3] == 2.0 and np.isnan(o[4])


def test_tbill_release_lag():
    from ai_trader.research.posfac.data import tbill_month_rule

    m = {(2023, 1): 0.045, (2023, 2): 0.046, (2023, 3): 0.047}
    assert tbill_month_rule(date(2023, 3, 4), m) == 0.045        # February's value not yet released
    assert tbill_month_rule(date(2023, 3, 5), m) == 0.046
    assert tbill_month_rule(date(2023, 6, 10), m) == 0.047       # latest available month
    assert np.isnan(tbill_month_rule(date(2019, 1, 10), m))


def test_avg_factor_and_pc1():
    Z = np.array([[1.0, 1.0, 1.0, np.nan, np.nan], [1.0, np.nan, np.nan, np.nan, 2.0], [0.0, 1.0, 2.0, 3.0, 4.0]])
    f = C.avg_factor(Z)
    assert f[0] == 1.0 and np.isnan(f[1]) and f[2] == 2.0
    rng = np.random.default_rng(2)
    g = rng.normal(size=3000)
    W = np.column_stack([-g + 0.3 * rng.normal(size=3000)] + [g + 0.3 * rng.normal(size=3000) for _ in range(4)])
    w = C.pc1(W)
    assert w[0] >= 0 and np.all(w[1:] < 0)        # the sign rule fixes the first loading positive
    assert abs(abs(w).sum() - 2.0) < 0.3


def test_taker_imbalance_window(tmp_path, monkeypatch):
    from ai_trader.research.posfac import data as D

    ts = np.arange(48, dtype=np.int64) * C.H
    pl.DataFrame({"ts": ts, "qv": np.full(48, 10.0), "bq": np.r_[np.full(24, 6.0), np.full(24, 4.0)]}).write_parquet(tmp_path / "XUSDT.parquet")
    monkeypatch.setattr(D, "BN1H", tmp_path)
    t = np.array([24, 48, 10], dtype=np.int64) * C.H
    ti = D.taker_imbalance("XUSDT", t)
    assert ti[0] == pytest.approx(0.1)            # bars opened 0..23 close at 1..24 h: all 6 / 10
    assert ti[1] == pytest.approx(-0.1)
    assert np.isnan(ti[2])                        # fewer than 20 bars
    assert np.all(np.isnan(D.taker_imbalance("NOPE", t)))


def test_panel_h_shift_and_gap():
    from ai_trader.research.posfac.forecast import panel_h

    t = np.r_[np.arange(30), np.arange(31, 40)].astype(np.int64) * 4 * C.H
    P = pl.DataFrame({"sym": "A", "t": t, "pct": np.linspace(0, 1, len(t)), "pct_fut24": np.zeros(len(t))})
    Q = panel_h(P, 3)
    f = Q["fut"].to_numpy()
    assert f[0] == pytest.approx(P["pct"][3]) and np.isnan(f[28]) and np.isnan(f[-1])


def _synth(seed=3):
    rng = np.random.default_rng(seed)
    t0 = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000)
    n = 1700 * 3
    t = t0 + np.arange(n, dtype=np.int64) * 8 * C.H
    rows = []
    for s in ("BTCUSDT", "ETHUSDT"):
        x = rng.normal(size=n)
        pct = rng.uniform(size=n)
        latent = 1.5 * x + 2 * (pct - 0.5) + rng.normal(size=n)
        fut = 1 / (1 + np.exp(-latent))
        rows.append(pl.DataFrame({"sym": s, "t": t, "pct": pct, "pct_prev24": pct, "dloi24": np.zeros(n), "ls_z": np.zeros(n),
                                  "r24z": rng.normal(size=n), "s": np.zeros(n), "fut": fut, "x": x, "noise": rng.normal(size=n)}))
    return pl.concat(rows).sort("t", "sym")


def test_nested_detects_signal_and_not_noise():
    from ai_trader.research.posfac import forecast as F

    Y = _synth()
    good = F.evaluate(F.nested(Y, 9, "x"), 9, "_test_good")
    bad = F.evaluate(F.nested(Y, 9, "noise"), 9, "_test_bad")
    assert good["llm_in_sample"]["dm"]["t"] > 3 and good["llm_in_sample"]["cw"]["t"] > 3
    assert abs(bad["llm_in_sample"]["dm"]["t"]) < 3
    assert good["llm_in_sample"]["n_origins"] > 1000 and "clean_holdout" in good


def test_guard_refuses_lake_and_options():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "options" / "x.parquet")
