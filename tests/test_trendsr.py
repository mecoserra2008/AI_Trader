"""TRENDSR engine tests: parity of the numpy port with the published polars code, causality, P&L timing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.trendsr import engine as E


def _their_normalise(f: pl.Series, phi=10.0, window=256, cap=20.0) -> pl.Series:
    # verbatim copy of Live/2_Engine/trading_book.py:205-225 (Lucas-Joly-GH/trends-research e91a7f3)
    x = f.to_numpy().astype(np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return pl.Series(np.full(x.size, np.nan)).fill_nan(None)
    filled = x.copy()
    first = int(np.argmax(fin))
    filled[first:] = np.where(fin[first:], filled[first:], 0.0)
    present = np.isfinite(filled)
    num = pl.Series(np.where(present, np.abs(filled), 0.0)).rolling_sum(window, min_samples=1).to_numpy()
    den = pl.Series(present.astype(np.float64)).rolling_sum(window, min_samples=1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_abs = np.where(den >= window, num / np.maximum(den, 1.0), np.nan)
        out = filled * (phi / mean_abs)
        if cap is not None:
            out = np.clip(out, -cap, cap)
    return pl.Series(np.where(np.isfinite(out), out, np.nan)).fill_nan(None)


def _frames(n_inst=5, T=1600, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=T)
    out = {}
    for k in range(n_inst):
        r = rng.standard_t(5, T) * 0.01 + 0.0002 * np.sin(np.arange(T) / 80 + k)
        c = 100 * np.exp(np.cumsum(r))
        o = c * np.exp(rng.normal(0, 0.002, T))
        o[1:] = np.where(rng.random(T - 1) < 0.5, o[1:], c[:-1])
        f = pd.DataFrame({"close": c, "open": o, "adj": c, "carry": np.where(np.arange(T) > 300, 0.02 * np.sin(k + np.arange(T) / 200), np.nan),
                          "roll": False}, index=idx)
        out[f"I{k}"] = f
    meta = {n: {"mult": 10.0, "cost_side": (1.0, 2.5), "ccy": "USD"} for n in out}
    return out, meta


def test_normalise_parity():
    rng = np.random.default_rng(0)
    x = rng.normal(size=900)
    x[:40] = np.nan
    x[500:505] = np.nan
    a = E.normalise_signal(x)
    b = _their_normalise(pl.Series(x)).to_numpy().astype(float)
    assert np.allclose(np.nan_to_num(a, nan=-999), np.nan_to_num(b, nan=-999))


def test_ewm_noadjust_matches_polars():
    rng = np.random.default_rng(3)
    x = 100 + np.cumsum(rng.normal(size=500))
    a = E.ewm_mean_noadjust(x, 2 / 17)
    b = pl.Series(x).ewm_mean(alpha=2 / 17, adjust=False).to_numpy()
    assert np.allclose(a, b)


def test_causality_truncation():
    fr, meta = _frames()
    cfg = E.Cfg(min_sessions=600)
    full = E.build_panel(fr, meta, cfg)
    cut = fr[next(iter(fr))].index[1200]
    fr2 = {k: v[v.index <= cut] for k, v in fr.items()}
    part = E.build_panel(fr2, meta, cfg)
    n = len(part.dates)
    a, b = full.SIGNAL[:n], part.SIGNAL
    assert np.allclose(np.nan_to_num(a, nan=9e9), np.nan_to_num(b, nan=9e9))
    s1 = E.simulate(full, cfg)
    s2 = E.simulate(part, cfg)
    assert np.allclose(s1["N"][:n - 1], s2["N"][:n - 1])
    assert np.allclose(s1["net"][:n], s2["net"][:n])


def test_pnl_timing_next_open():
    # one instrument, forced constant signal: the first fill earns only the open->close of the next bar
    fr, meta = _frames(n_inst=3, T=1500)
    cfg = E.Cfg(min_sessions=700, use_gvol=False, use_gdd=False, use_buffer=False, integer=False)
    P = E.build_panel(fr, meta, cfg)
    s = E.simulate(P, cfg)
    t0 = s["t0"] - 1               # first session with a position decided
    k = int(np.flatnonzero(s["N"][t0] != 0)[0])
    C, O = P.contc[:, k], P.conto[:, k]
    exp = s["N"][t0, k] * (C[t0 + 1] - O[t0 + 1]) * P.mult[k]
    assert np.isclose(s["inst_pnl"][t0 + 1, k] + 0.0, exp - s["N"][t0, k] * 0 - (abs(s["N"][t0, k]) * P.cost_side[t0, k]), rtol=1e-9)
