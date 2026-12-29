"""Offline tests for DESKAUD-2 (src/ai_trader/research/deskaud2): live-code ports, statistics and metric sanity."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.deskaud2 import common as C
from ai_trader.research.deskaud2 import decay as D
from ai_trader.research.deskaud2 import fld as F
from ai_trader.research.deskaud2 import sect as S
from ai_trader.research.deskaud2 import tier as T


def test_tier_for_matches_rust_cases():
    # crates/at-risk/src/live.rs tiers_from_rank_and_turnover
    cases = [((1, 5e9, 0.1), 0), ((10, 5e8, 1.0), 0), ((11, 5e8, 1.0), 1), ((3, 5e9, 8.0), 1), ((5, 1e6, 0.5), -1),
             ((200, 4e6, 20.0), 2), ((200, 1e5, 1.0), -1), ((200, 4e6, 80.0), -1)]
    for a, e in cases:
        assert int(C.tier_for(*a)) == e
    assert int(C.tier_for(30, 5e7, float("nan"))) == -1          # NaN spread fails every tier, as in Rust
    assert list(C.tier_rt([5, 30, 200, 200], [5e9, 5e7, 4e6, 1e5])) == [0, 1, 2, -1]


def test_clusters_of_and_effective_map(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("sectors:\n  BTCUSDT: meme\n  DOGEUSDT: meme\n  XUSDT: other\noverrides:\n  BTCUSDT: btc\n", encoding="utf-8")
    m = C.effective_sectors(p)
    assert m["BTCUSDT"] == "btc" and m["DOGEUSDT"] == "meme"     # overrides > sectors (atx live.rs:976-990)
    assert C.base_sectors(p)["BTCUSDT"] == "meme"
    assert C.clusters_of("BTCUSDT", "btc", None) == ["sector:btc", "btc_beta"]
    assert C.clusters_of("XUSDT", "other", 0.2) == []
    assert C.clusters_of("DOGEUSDT", "meme", 0.71) == ["sector:meme", "btc_beta"]
    assert C.clusters_of("DOGEUSDT", "meme", 0.70) == ["sector:meme"]
    assert C.clusters_of("DOGEUSDT", "meme", None) == ["sector:meme", "btc_beta"]  # unknown fails closed


def test_pair_corr_matches_numpy_and_handles_nan():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 4))
    X[:, 1] += 0.5 * X[:, 0]
    r, n = S.pair_corr(X, 300)
    assert np.allclose(r, np.corrcoef(X.T), atol=1e-12)
    X[:250, 3] = np.nan
    r, n = S.pair_corr(X, 300)
    assert np.isnan(r[0, 3]) and n[0, 3] == 250
    r, n = S.pair_corr(X, 200)
    assert abs(r[0, 3] - np.corrcoef(X[250:, 0], X[250:, 3])[0, 1]) < 1e-12


def test_ratio_diff_and_rule():
    aW, nW = [0.3 * 10] * 50, [10] * 50
    aC, nC = [0.1 * 40] * 50, [40] * 50
    st = S.ratio_diff(aW, nW, aC, nC)
    assert abs(st["delta"] - 0.2) < 1e-12 and st["se"] < 1e-9
    rng = np.random.default_rng(3)
    aW = list(np.array(nW) * (0.2 + 0.02 * rng.standard_normal(50)))
    st = S.ratio_diff(aW, nW, aC, nC)
    r = S.rule(st)
    assert r["verdict"] == "supports" and r["p"] < 1e-6
    st2 = S.ratio_diff(list(np.array(nW) * (0.1 + 0.001 * rng.standard_normal(50))), nW, aC, nC)
    assert S.rule(st2)["verdict"] == "contradicts"
    assert math.isnan(S.ratio_diff([], [], [], [])["delta"])


def test_permutation_null_is_uniformish():
    rng = np.random.default_rng(5)
    bl = []
    for o in range(20):
        n = 12
        labs = np.array(list("aabbccddeeff"))
        iu, ju = np.triu_indices(n, 1)
        r = rng.normal(0.1, 0.05, len(iu))
        bl.append({"labs": labs, "iu": iu, "ju": ju, "r": r, "within": labs[iu] == labs[ju]})
    agg = S.aggregate([dict(b, co=np.zeros(len(b["r"])), den=np.ones(len(b["r"]))) for b in bl])
    p = S.permutation(bl, agg["delta"], B=400)["p"]
    assert 0.02 < p < 0.98


def test_cluster2_and_holm_sidak():
    y = np.r_[np.ones(30), np.zeros(70)]
    st = C.cluster2_mean(y, np.arange(100) % 10, np.arange(100) // 10)
    assert abs(st["mean"] - 0.3) < 1e-12 and st["se"] > 0 and st["df"] == 9
    h = C.holm({"a": 0.01, "b": 0.04, "c": None})
    assert h["a"] == 0.02 and h["b"] == 0.04 and h["c"] is None
    assert abs(C.sidak(0.001, 10) - (1 - 0.999 ** 10)) < 1e-12
    assert C.sidak(1e-12, 10_000) == pytest.approx(1e-8, rel=1e-3)


def test_decay_test_and_bootstrap():
    rng = np.random.default_rng(7)
    g = np.repeat(np.arange(60), 20)
    y = rng.normal(math.log(0.5), 0.3, len(g))
    t = D.test(y, g, B=300)
    assert t["verdict"] == "supports" and t["p_companion"] < 1e-6
    y2 = rng.normal(0.0, 0.02, len(g))
    t2 = D.test(y2, g, B=300)
    assert t2["verdict"] == "contradicts"
    y3 = np.r_[np.full(10, -np.inf), y2[10:]]
    assert np.isfinite(D.test(y3, g, B=100)["median"])
    assert D.test(y[:10], g[:10])["verdict"] == "inconclusive"


def test_decay_values_drop_nonpositive_expected():
    df = pl.DataFrame({"t": [0, C.DAY, 2 * C.DAY], "last": [0.001, -0.001, 0.001], "decay24": [0.002, 0.001, -0.001],
                       "real24": [0.001, -0.0005, 0.001]})
    y, g, dropped = D.values(df)
    assert dropped == 2 and len(y) == 1 and abs(y[0] - math.log(0.5)) < 1e-12


def test_fld_truth_and_stats():
    ts = np.arange(0, 30 * C.H1, C.H1, dtype=np.int64)
    bars = pl.DataFrame({"ts": ts, "high": np.full(30, 101.5), "low": np.full(30, 98.9), "close": np.full(30, 100.0)})
    y = F.truth(bars, 0, 100.0)
    assert y["1h"]["+1%"] == 1 and y["1h"]["+2%"] == 0 and y["1h"]["-1%"] == 1 and y["24h"]["-2%"] == 0
    assert F.truth(bars, 10 * C.H1, 100.0)["24h"] is None             # window runs past the data
    rows = []
    for k, T0 in enumerate(range(0, 400 * 4 * C.H1, 4 * C.H1)):
        for h in F.HORIZONS:
            for lv in F.LEVELS:
                rows.append({"T": T0, "h": h, "level": lv, "p": 0.3, "y": int((k + len(lv)) % 10 < 3), "sigma_1h": 0.005, "close": 1.0, "tag": ""})
    st = F.horizon_stats(pl.DataFrame(rows))
    assert all(abs(v["bias"]) < 0.02 for v in st.values())
    assert F.segment_verdicts(st, st)["overall"] in ("contradicts", "inconclusive")


def test_tier_population_and_flip():
    df = pl.DataFrame({"symbol": ["A", "A", "B", "C"], "t": [0, C.DAY, 0, 0], "rank": [30.0, 30.0, 200.0, 5.0],
                       "turnover": [5e7, 5e7, 4e6, 5e9], "spread_now": [9.0, 11.0, 29.0, 1.0], "spread_med": [11.0, 11.0, 31.0, 1.0],
                       "n_med": [15, 15, 15, 15]})
    c = T.population(T.classify(df))
    assert c.height == 3                                               # C is a liquid candidate
    flips = (c["tier_now"] != c["tier_med"]).to_list()
    assert flips == [True, False, True]


def test_guard_refuses_protected_paths():
    for p in (C.ROOT / "data" / "lake" / "x", C.ROOT / "config" / "x.yaml", C.ROOT / "src" / "ai_trader" / "desk" / "x.py"):
        with pytest.raises(PermissionError):
            C.guard(p)
