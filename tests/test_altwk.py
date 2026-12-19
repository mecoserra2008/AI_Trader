"""ALTWK: windows, trailing-only KPIs, window outcomes, costs, funding sums, pick rules and the backtest bookkeeping (synthetic data)."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research import altwk_core as C
from ai_trader.research import altwk_data as D
from ai_trader.research import altwk_study as S


def _klines(n: int = 2000, seed: int = 0, t0: int = int(datetime(2025, 1, 1, tzinfo=UTC).timestamp() * 1000)) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    lc = np.cumsum(rng.standard_t(4, n) * 0.004) + math.log(2.0)
    c = np.exp(lc)
    o = np.r_[c[0], c[:-1]]
    return pl.DataFrame({"ts": t0 + np.arange(n, dtype=np.int64) * C.M15, "open": o, "high": np.maximum(o, c) * 1.001,
                         "low": np.minimum(o, c) * 0.999, "close": c, "volume": np.full(n, 10.0), "turnover": rng.uniform(5e3, 2e4, n)})


def test_spy_guard_and_crypto_filter():
    with pytest.raises(ValueError):
        D.refuse_spy(["BTCUSDT", "SPYUSDT"])
    base = {"contractType": "LinearPerpetual", "quoteCoin": "USDT", "symbolType": ""}
    assert D.is_crypto({**base, "symbol": "PEPEUSDT"})
    assert D.is_crypto({**base, "symbol": "NEWUSDT", "symbolType": "innovation"})
    assert not D.is_crypto({**base, "symbol": "NVDAUSDT", "symbolType": "stock"})
    assert not D.is_crypto({**base, "symbol": "SPYUSDT"})
    assert not D.is_crypto({**base, "symbol": "XAUTUSDT"})


def test_base_and_mult():
    assert D.base_and_mult("1000PEPE") == ("PEPE", 1000.0)
    assert D.base_and_mult("1000000MOG") == ("MOG", 1_000_000.0)
    assert D.base_and_mult("1INCH") == ("1INCH", 1.0)
    assert D.base_and_mult("4") == ("4", 1.0)


def test_weekend_windows_dst():
    w = C.windows(date(2025, 7, 1), date(2025, 7, 7), "W")[0]           # EDT: Fri 20:00 ET = Sat 00:00 UTC
    assert w.wid == "2025-07-04" and datetime.fromtimestamp(w.s_ms / 1000, UTC).hour == 0
    assert w.e_ms - w.s_ms == 48 * C.H1
    w = C.windows(date(2025, 12, 1), date(2025, 12, 7), "W")[0]         # EST: Sat 01:00 UTC
    assert datetime.fromtimestamp(w.s_ms / 1000, UTC).hour == 1
    v = C.windows(date(2025, 12, 1), date(2025, 12, 7), "V")[0]
    assert datetime.fromtimestamp(v.s_ms / 1000, UTC).weekday() == 2   # Tue 20:00 ET = Wed 01:00 UTC
    assert C.windows(date(2026, 7, 1), date(2026, 7, 10))[0].segment == "clean_holdout"
    assert C.windows(date(2026, 6, 20), date(2026, 6, 27))[0].segment == "llm_in_sample"


def test_features_are_trailing_only():
    k = _klines()
    f1 = C.features(C.regrid(k), int(k["ts"][0]) - 30 * C.DAY)
    k2 = k.with_columns(pl.when(pl.col("ts") > int(k["ts"][1500])).then(pl.col("close") * 3).otherwise(pl.col("close")).alias("close"),
                        pl.when(pl.col("ts") > int(k["ts"][1500])).then(pl.col("turnover") * 50).otherwise(pl.col("turnover")).alias("turnover"))
    f2 = C.features(C.regrid(k2), int(k["ts"][0]) - 30 * C.DAY)
    cols = ["turn24", "surge", "sigma15", "trend", "brk", "dd7", "r24", "max1h24", "amihud"]
    a, b = f1[:1501].select(cols).to_numpy(), f2[:1501].select(cols).to_numpy()
    assert np.allclose(np.nan_to_num(a.astype(float)), np.nan_to_num(b.astype(float)))
    assert f1["close_ms"][0] == k["ts"][0] + C.M15
    assert f1["sigma15"][100] is None and f1["sigma15"][800] is not None   # >= 192 bars


def test_surge_definition():
    k = _klines(1000).with_columns(turnover=pl.lit(1000.0))
    tv = k["turnover"].to_numpy().copy()
    tv[-16:] = 3000.0
    f = C.features(C.regrid(k.with_columns(turnover=pl.Series(tv))), int(k["ts"][0]))
    assert abs(f["surge"][-1] - math.log(3.0)) < 1e-9
    assert abs(f["turn24"][-1] - (80 * 1000 + 16 * 3000)) < 1e-6


def test_regrid_fills_gaps():
    k = _klines(50)
    g = C.regrid(k.filter(~pl.col("ts").is_in(k["ts"][10:13].to_list())))
    assert g.height == 50 and g["turnover"][11] == 0.0 and g["close"][11] == k["close"][9]


def test_window_outcome_realised_skew_and_vr():
    k = _klines(1500)
    f = C.features(C.regrid(k), int(k["ts"][0]))
    s = int(f["close_ms"][900])
    w = C.Window("x", "W", s, s + 48 * C.H1)
    o = C.window_outcome(f, w)
    c = f["close"].to_numpy()[900:900 + 193]
    r = np.diff(np.log(c))
    assert o["n_bars"] == 192
    assert abs(o["rsk"] - math.sqrt(192) * np.sum(r ** 3) / np.sum(r ** 2) ** 1.5) < 1e-9
    assert abs(o["rW"] - math.log(c[-1] / c[0])) < 1e-12
    assert o["mfe"] >= 0 >= o["mae"]
    # a pure up-jump makes skew positive
    lc = np.zeros(1500)
    lc[1000:] = 0.3
    kj = k.with_columns(close=pl.Series(np.exp(lc + np.random.default_rng(1).normal(0, 1e-3, 1500))))
    kj = kj.with_columns(high=pl.col("close") * 1.0001, low=pl.col("close") * 0.9999)
    fj = C.features(C.regrid(kj), int(k["ts"][0]))
    oj = C.window_outcome(fj, w)
    assert oj["rsk"] > 3 and oj["expl_up"] == 1.0


def test_cost_model_fit_and_monotone():
    tick = [{"symbol": f"S{i}USDT", "bid1Price": "1", "ask1Price": str(1 + 10 ** (-3 - i / 10)), "turnover24h": str(10 ** (5 + i / 10))} for i in range(30)]
    cm = C.fit_cost_model(tick, {t["symbol"] for t in tick})
    assert cm.b < 0
    hs = cm.half_spread(np.array([1e5, 1e7]))
    assert hs[0] > hs[1] > 0
    c1 = cm.per_side(np.array([1e6]), np.array([0.05]))[0]
    c2 = C.CostModel(cm.a, cm.b, 2.0).per_side(np.array([1e6]), np.array([0.05]))[0]
    assert abs(c2 - 2 * c1) < 1e-12 and c1 > C.TAKER + C.SLIP


def test_funding_window_sum():
    fts, fcs = S._cum_funding(pl.DataFrame({"ts": [100, 200, 300], "rate": [0.001, -0.002, 0.004]}))
    out = S._fsum(fts, fcs, np.array([0, 100, 150, 300]), np.array([100, 300, 250, 400]))
    assert np.allclose(out, [0.001, 0.002, -0.002, 0.0])


def test_rank_gauss_and_holm():
    z = C.rank_gauss(np.array([3.0, np.nan, 1.0, 2.0]))
    assert np.isnan(z[1]) and z[0] > z[3] > z[2] and abs(z[3]) < 1e-12
    h = S.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(h["a"] - 0.03) < 1e-12 and abs(h["c"] - 0.06) < 1e-12 and abs(h["b"] - 0.06) < 1e-12


def test_ols2_two_way_runs():
    rng = np.random.default_rng(0)
    n = 600
    g1, g2 = rng.integers(0, 30, n), rng.integers(0, 40, n)
    x = rng.normal(size=n)
    y = 0.5 * x + rng.normal(size=n) + rng.normal(size=30)[g1]
    r = S.ols2(y, np.column_stack([np.ones(n), x]), g1, g2, ["const", "x"])
    assert r["n_g1"] == 30 and r["n_g2"] == 40 and r["t"]["x"] > 5


def _snap(rows):
    base = {"age_d": 400.0, "turn24": 5e6, "nz96": 1.0, "sigma15": 0.004, "sigma_d": 0.04, "trend": 1.0, "brk": 1, "surge": 2.0, "max1h24": 0.05}
    return pl.DataFrame([{**base, **r} for r in rows])


def test_pick_rules():
    sn = _snap([{"symbol": "A", "surge": 1.5}, {"symbol": "B", "surge": 0.5}, {"symbol": "C", "surge": 2.0, "age_d": 30.0},
                {"symbol": "D", "surge": 3.0, "brk": 0}, {"symbol": "E", "surge": 3.0, "turn24": 5e5}, {"symbol": "F", "surge": 2.5, "trend": -0.1}])
    assert C.s1_candidates(sn)["symbol"].to_list() == ["C", "A"]
    assert C.s1_candidates(sn, new_only=True)["symbol"].to_list() == ["C"]
    sn3 = _snap([{"symbol": s, "max1h24": m} for s, m in zip("ABCDEFG", [0.1, 0.5, 0.2, 0.3, 0.05, 0.4, 0.01])])
    assert C.s3_picks(sn3)["symbol"].to_list() == ["B", "F", "D", "C", "A"]
    L, Sh = C.s4_picks(_snap([{"symbol": s, "surge": v, "trend": v} for s, v in zip("ABCDEFGH", range(8))]))
    assert L == ["H", "G", "F"] and Sh == ["C", "B", "A"]


def test_simulate_bookkeeping():
    rows = []
    for b in range(0, 192):
        for s, surge in (("A", 2.0), ("B", 0.1), ("C", 0.2), ("D", 0.3), ("E", 0.4), ("F", 0.5), ("G", 0.6)):
            rows.append({"symbol": s, "wid": "2025-01-03", "kind": "W", "bar": b, "close_ms": b * C.M15, "fill_ms": (b + 1) * C.M15,
                         "exit4_ms": min(b + 17, 192) * C.M15, "e_ms": 192 * C.M15, "g4": 0.01, "gE": 0.02, "f4": 0.0, "fE": 0.0001,
                         "age_d": 50.0, "turn24": 2e6, "surge": surge, "nz96": 1.0, "sigma15": 0.004, "sigma_d": 0.04, "trend": 1.0 if s == "A" else -1.0,
                         "brk": 1, "max1h24": 0.1 + 0.01 * ord(s)})
    t = S.simulate(pl.DataFrame(rows), C.CostModel(0.0, 0.0))
    s1 = t.filter(pl.col("book") == "S1")
    # one position in A at a time, 4h hold: entries every 17 bars while the fill is before the window end
    assert s1.height == len(range(0, 191, 17)) and set(s1["symbol"]) == {"A"}
    s3 = t.filter(pl.col("book") == "S3")
    assert s3.height == 5 and (s3["side"] == -1).all() and abs(s3["gross"][0] + 0.02) < 1e-9
    s4 = t.filter(pl.col("book") == "S4")
    # same legs every block -> only the first entry and the last exit pay
    per_leg = s4.group_by(["symbol", "side"]).agg(pl.col("cost").sum())
    one = C.CostModel(0.0, 0.0).per_side(np.array([2e6]), np.array([0.04]))[0]
    assert np.allclose(per_leg["cost"].to_numpy(), 2 * one)
    assert s4.height == 12 * 6


def test_book_stats_and_nw():
    x = np.array([1.0, -0.5, 2.0, 0.5, -1.0, 1.5, 0.2, 0.3])
    st = S.book_stats(x)
    assert abs(st["mean_usd"] - x.mean()) < 1e-12 and st["maxdd_usd"] <= 0
    assert abs(S.nw_t(x, 0) - x.mean() / math.sqrt(x.var() / len(x))) < 1e-9


def test_current_or_next_weekend():
    now = int(datetime(2026, 12, 18, 21, 0, tzinfo=UTC).timestamp() * 1000)
    w = C.current_or_next_weekend(now)
    assert w.wid == "2026-12-18" and w.s_ms == int(datetime(2026, 12, 19, 1, 0, tzinfo=UTC).timestamp() * 1000)


def test_hyp_tests_end_to_end_synthetic():
    rng = np.random.default_rng(3)
    rows = []
    for kind in ("W", "V"):
        for wk in range(20):
            for tok in range(30):
                age = [30.0, 200.0, 800.0][tok % 3]
                rows.append({"kind": kind, "wid": f"w{wk}", "symbol": f"T{tok}", "segment": "llm_in_sample", "age_d": age,
                             "rsk": rng.normal(0.5 if (age < 90 and kind == "W") else 0.0, 1.0), "expl_up": float(rng.random() < 0.1),
                             "expl_dn": float(rng.random() < 0.1), "vr": rng.normal(1.0, 0.3), "turn24": 1e6, "mcap": rng.uniform(1e7, 1e9),
                             "ovh": rng.uniform(0, 2), "surge": rng.normal(), "trend": rng.normal()})
    tw = pl.DataFrame(rows).with_columns(
        grp=pl.when(pl.col("age_d") < C.NEW_D).then(pl.lit("NEW")).when(pl.col("age_d") < C.OLD_D).then(pl.lit("MID")).otherwise(pl.lit("OLD")),
        att=(pl.col("turn24") / pl.col("mcap")).log())
    out = []
    for _, g in tw.group_by(["kind", "wid"], maintain_order=True):
        tr = g["trend"].to_numpy()
        q1, q2 = np.quantile(tr, [1 / 3, 2 / 3])
        out.append(g.with_columns(z_att=pl.Series(C.rank_gauss(g["att"].to_numpy())), z_ovh=pl.Series(C.rank_gauss(g["ovh"].to_numpy())),
                                  terc=pl.Series(np.where(tr >= q2, "UP", np.where(tr <= q1, "DOWN", "FLAT")))))
    res = S.hyp_tests(pl.concat(out), "llm_in_sample")
    assert set(res) == {f"H-ALTWK-{i}" for i in range(1, 10)}
    assert res["H-ALTWK-1"]["t"] > 2 and res["H-ALTWK-9"]["coef"] > 0
    assert all(0 <= v["p_one"] <= 1 for v in res.values())


def test_cv_splits_and_selection():
    from ai_trader.research import altwk_cv as V

    sp = V.kfold_splits(78, 5)
    assert len(sp) == 5 and sum(len(te) for _, te in sp) == 78
    for tr, te in sp:                       # embargo: no train weekend adjacent to a test weekend
        assert not set(tr) & set(te)
        assert all(abs(a - b) > 1 for a in tr for b in (te.min(), te.max()))
    cp, G = V.cpcv(78, 10, 2)
    assert len(cp) == 45 and len(G) == 10 and all(sum(g in c for _, _, c in cp) == 9 for g in range(10))
    wa, wr = V.wf_splits(78, 26, 4, True), V.wf_splits(78, 26, 4, False)
    assert wa[0][0].tolist() == list(range(26)) and wa[0][1].tolist() == [26, 27, 28, 29]
    assert wr[3][0].tolist() == list(range(12, 38)) and wa[3][0].tolist() == list(range(38))
    assert wa[-1][1].max() == 77
    M = np.array([[1.0, 0.0, 2.0], [1.2, 0.1, -3.0], [0.9, -0.1, 2.5], [1.1, 0.05, -2.0]])
    assert V._select(M, np.arange(4), np.array([3.0, 1.0, 2.0])) == 0
    assert len(V.variants()) == 92 and len({v["id"] for v in V.variants()}) == 92


def test_cv_pbo_and_metrics():
    from ai_trader.research import altwk_cv as V

    rng = np.random.default_rng(0)
    noise = rng.normal(size=(64, 6))
    assert 0.0 <= V.pbo(noise, 8)["pbo"] <= 1.0
    good = noise.copy()
    good[:, 0] += 1.5
    assert V.pbo(good, 8)["pbo"] < 0.1
    wk = rng.normal(10, 50, 52)
    m = V.metrics(wk, wk - 5, None, 1500.0, 10, 0.01)
    assert abs(m["sharpe"] - wk.mean() / wk.std(ddof=1) * math.sqrt(52)) < 1e-9 and m["maxdd_usd"] <= 0 and m["dd_dur_wk"] >= 0
    assert m["sharpe_2x"] < m["sharpe"]
