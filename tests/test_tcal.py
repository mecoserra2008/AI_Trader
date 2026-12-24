"""TCAL offline tests: streaming minute-snapshot aggregation of a synthetic Tardis quotes file, guards, IV inversion."""

from __future__ import annotations

import gzip

import numpy as np
import pytest

from ai_trader.research.tcal import analyse as A
from ai_trader.research.tcal import download as T

H = 3_600_000_000
M = 60_000_000


def _write(path, rows):
    with gzip.open(path, "wt") as f:
        f.write("exchange,symbol,timestamp,local_timestamp,ask_amount,ask_price,bid_price,bid_amount\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")


def test_quotes_minute_snapshots(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CHUNK", 200)                 # force many chunks
    h0 = 500_000 * H
    rows = [("deribit", "BTC-1JAN30-1000-C", h0 + 10 * 1_000_000, 0, 1, 0.012, 0.010, 1)]           # spread 0.002 from minute 0
    rows += [("deribit", "BTC-1JAN30-1000-C", h0 + 30 * M, 0, 1, 0.014, 0.010, 1)]                    # spread 0.004 from minute 30
    rows += [("deribit", "ETH-1JAN30-100-P", h0 + 59 * M, 0, 2, 0.5, "", "")]                          # one-sided
    rows += [("deribit", "BTC-1JAN30-1000-C", h0 + H + 5 * M, 0, 1, 0.013, 0.012, 1)]                 # next hour
    p = tmp_path / "q.csv.gz"
    _write(p, rows)
    a = T.stream_day(p, "quotes")
    r = a.filter((a["hour"] == 500_000) & (a["symbol"] == "BTC-1JAN30-1000-C")).row(0, named=True)
    assert r["n_two_min"] == 60 and r["n"] == 2
    assert abs(r["spr_med"] - 0.003) < 1e-12 and abs(r["spr_mean"] - 0.003) < 1e-12
    assert r["bid_end"] == 0.010 and r["ask_end"] == 0.014 and r["bid_start"] is None
    r2 = a.filter((a["hour"] == 500_001) & (a["symbol"] == "BTC-1JAN30-1000-C")).row(0, named=True)
    assert r2["ask_start"] == 0.014 and r2["bid_start"] == 0.010                                      # carried prevailing book
    assert abs(r2["spr_med"] - 0.001) < 1e-12 and r2["n_two_min"] == 60                              # minutes 0-4 carry 0.004
    e = a.filter(a["symbol"] == "ETH-1JAN30-100-P").row(0, named=True)
    assert e["n_two_min"] == 0 and e["spr_med"] is None


def test_guard_refuses_protected_paths():
    with pytest.raises(RuntimeError):
        T._guard(T.ROOT / "data" / "research" / "options" / "x.parquet")
    with pytest.raises(RuntimeError):
        T._guard(T.ROOT / "data" / "lake" / "x")
    T._guard(T.OUT / "quotes" / "x.parquet")


def test_iv_inversion_roundtrip():
    F = np.array([50_000.0, 3_000.0])
    K = np.array([52_000.0, 2_800.0])
    s = np.array([0.6, 0.8])
    Tm = np.array([7 / 365, 30 / 365])
    call = np.array([True, False])
    px = A.b76_vec(F, K, s, Tm, call)
    assert np.allclose(A.iv_vec(px, F, K, Tm, call), s, atol=1e-6)
