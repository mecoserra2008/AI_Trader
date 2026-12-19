"""DCX tests: grid, CV schemes (purging, CPCV paths, PBO), metrics, XS helpers, paper-book rules, Rust engine end to end."""

from __future__ import annotations

import json
import math
import subprocess

import numpy as np
import polars as pl
import pytest

from ai_trader.research import dcx_eval as E
from ai_trader.research import dcx_paper as P
from ai_trader.research import dcx_study as S
from ai_trader.research import dcx_xs as X


def test_grid_sizes_match_registration():
    engines, books = S.grid()
    assert len(engines) == 27 + 3
    fam = [S.family(b) for b in books]
    assert fam.count("II") == 108 and fam.count("I") == 27 and fam.count("GPS") == 9 and fam.count("TP") == 1
    assert sum(e["detect"] for e in engines) == 1
    assert sum(e["legs"] for e in engines) == 6 and sum(e["null"] for e in engines) == 3
    assert sum(b.get("emit", False) for b in books) == 5
    assert [b["id"] for b in books] == list(range(len(books)))


def test_cell_window_constants():
    assert E.CUT_D - E.START_D == 546            # 2025-01-01 .. 2026-06-30
    assert E.END_D - E.CUT_D + 1 == 171          # 2026-07-01 .. 2026-12-18


def test_purged_schemes_never_train_on_test_or_embargo():
    T, e = 546, 3
    for name, sp in E.schemes(T, e).items():
        for tr, te in sp:
            assert len(np.intersect1d(tr, te)) == 0, name
            if name.startswith("K"):
                lo, hi = te.min(), te.max()
                assert not np.any((tr >= lo - e) & (tr <= hi + e)), name
            else:
                assert tr.max() < te.min(), name   # walk-forward trains strictly before the test block


def test_cpcv_paths_cover_every_day_once():
    rng = np.random.default_rng(0)
    M = rng.normal(0, 1, (200, 4))
    cp = E.cpcv(M, np.ones(4), e=1)
    assert len(cp["paths"]) == 9 and len(cp["picks"]) == 45
    for p in cp["paths"]:
        assert len(p) == 200 and p.min() >= 0 and p.max() < 4


def test_pbo_detects_overfit_noise_and_not_a_dominant_variant():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 1, (480, 20))
    assert 0.2 < E.pbo(noise) < 0.8
    good = noise.copy()
    good[:, 3] += 0.5
    assert E.pbo(good) < 0.05


def test_metrics_and_trade_mean():
    T = 400
    rng = np.random.default_rng(2)
    R = rng.normal(0.05, 1, T)
    st = np.zeros((T, E.NS))
    st[:, E.COL["n"]] = 1
    st[:, E.COL["sR"]] = R
    st[:, E.COL["sR2"]] = R ** 2
    st[:, E.COL["sR3"]] = R ** 3
    st[:, E.COL["sR4"]] = R ** 4
    st[:, E.COL["nwin"]] = R > 0
    st[:, E.COL["sRwin"]] = np.where(R > 0, R, 0)
    st[:, E.COL["sRloss"]] = np.where(R <= 0, R, 0)
    st[:, E.COL["sR2x"]] = R - 0.1
    m = E.metrics(R, st, 0.01, "1h")
    assert m["trades"] == T and abs(m["R_per_trade"] - R.mean()) < 1e-12
    assert abs(m["sharpe"] - R.mean() / R.std(ddof=1) * math.sqrt(365)) < 1e-9
    assert m["sharpe_2x"] < m["sharpe"] and m["maxdd"] <= 0
    mm, se, n = E.mean_per_trade(st)
    assert n == T and abs(mm - R.mean()) < 1e-12 and se > 0


def test_nw_t_matches_iid_for_white_noise():
    x = np.random.default_rng(3).normal(0.1, 1, 5000)
    t_iid = x.mean() / (x.std() / math.sqrt(len(x)))
    assert abs(E.nw_t(x, 5) - t_iid) / abs(t_iid) < 0.1


def test_xs_ema_matches_recursion():
    x = np.random.default_rng(4).normal(100, 1, 300)
    a = 2 / 21
    ref = [x[0]]
    for v in x[1:]:
        ref.append(a * v + (1 - a) * ref[-1])
    assert np.allclose(X.ema(x, 20), ref)


def _klines(n: int, drift: float, start: int) -> np.ndarray:
    rng = np.random.default_rng(5)
    c = 10 * np.exp(np.cumsum(drift + 0.002 * rng.normal(size=n)))
    ts = start + np.arange(n) * P.M15
    return np.column_stack([ts, c, c * 1.001, c * 0.999, c, np.full(n, 1e5)])


def test_paper_features_closed_bars_and_filters():
    now = 1_797_670_000_000 // P.M15 * P.M15
    k = _klines(1000, 0.0008, now - 1000 * P.M15)
    k = np.vstack([k, [now, 1, 1, 1, 1, 1]])      # an unfinished bar must be ignored
    f = P.features(k, now)
    assert f is not None and f["bar_ts"] == now - P.M15
    assert f["ok_ema20"] and f["ok_ema50h"] and f["r24h"] > 0
    assert f["sigma4h"] == pytest.approx(f["sigma15"] * 4)
    down = P.features(_klines(1000, -0.0008, now - 1000 * P.M15), now)
    assert not down["ok_ema50h"]


def test_paper_cost_model():
    assert P.half_spread(1e7) == pytest.approx(0.5 * math.exp(6.21 - 0.309 * math.log(1e7)) * 1e-4)
    c = P.side_cost(5e6, 0.04)
    assert c == pytest.approx(5.5e-4 + P.half_spread(5e6) + 0.04 * math.sqrt(300 / 5e6) + 2e-4)   # ~12.7 bp


@pytest.mark.skipif(not S.BIN.exists(), reason="atx-dcx not built")
def test_rust_engine_end_to_end_random_walk(tmp_path):
    rng = np.random.default_rng(6)
    n = 60_000
    t0 = S.START_MS - 30 * 86_400_000
    x = np.log(100) + np.cumsum(0.003 * rng.normal(size=n))
    o = np.r_[x[0], x[:-1]]
    d = pl.DataFrame({"ts": t0 + np.arange(n, dtype=np.int64) * 900_000, "open": np.exp(o), "high": np.exp(np.maximum(o, x) + 0.0005),
                      "low": np.exp(np.minimum(o, x) - 0.0005), "close": np.exp(x), "volume": np.ones(n), "turnover": np.full(n, 5e7)})
    p = tmp_path / "RWUSDT.parquet"
    d.write_parquet(p)
    np.ones((1, S.N_DAYS), dtype=np.uint8).tofile(tmp_path / "t.tiers")
    engines, _ = S.grid()
    e0 = [e for e in engines if e["detect"]] + [e for e in engines if e["null"] and e["kl"] == 1.5]
    man = {"tf": "15m", "src": "15m", "start_ms": S.START_MS, "cutoff_ms": S.CUTOFF_MS, "day0_ms": S.DAY0_MS, "n_days": int(S.N_DAYS),
           "n_weeks": int(S.N_WEEKS), "threads": 1, "tiers": str(tmp_path / "t.tiers"),
           "symbols": [{"sym": "RWUSDT", "path": str(p), "funding": str(tmp_path / "none.parquet"), "tick": 1e-6}],
           "engines": e0, "out": str(tmp_path / "out")}
    (tmp_path / "m.json").write_text(json.dumps(man))
    subprocess.run([str(S.BIN), "run", "--manifest", str(tmp_path / "m.json")], check=True)
    h = json.loads((tmp_path / "out.json").read_text())
    assert not h["errors"]
    legs = np.fromfile(tmp_path / "out.legs.bin").reshape(h["n_leg_engines"], 6, 3, 2, h["n_weeks"], 16)
    for li in range(h["n_leg_engines"]):
        s = legs[li, 0].sum(axis=(0, 1, 2))
        assert s[0] > 500
        assert abs(s[1] / s[0] - 1.0) < 0.12            # random walk: nu / delta_eff ~ 1 for the real and the null path
    tr = np.fromfile(tmp_path / "out.trades.bin").reshape(-1, len(h["trade_cols"]))
    c = {k: i for i, k in enumerate(h["trade_cols"])}
    assert np.all(tr[:, c["entry_ts"]] > tr[:, c["sig_ts"]])
    assert np.allclose(tr[:, c["A"]] - tr[:, c["eps_e"]] - tr[:, c["eps_x"]], tr[:, c["gross"]])
