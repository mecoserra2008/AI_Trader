"""REPL-2b offline tests (synthetic data only): filler masks on Binance minutes / hours / funding, the blocked RSF panel,
the quantile bootstrap, LQ4F-X matching, MEC-WICK units and the Delta statistic, the PEGF extractor / read guards and
turnover, BASIS-F's rule, and the shared verdict helpers."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research.repl2b import basisf, lq4fx, pegf, rsfbn, wick
from ai_trader.research.repl2b import common as C


def _info(run_minutes, dead_from=None):
    return {"rows": 10, "run_minutes": np.asarray(run_minutes, np.int64), "dead_from": dead_from}


def test_drop_masks_minutes_hours():
    m0 = C.ms(2025, 1, 1) // C.MIN
    info = _info(np.arange(m0 + 30, m0 + 70), dead_from=m0 + 600)
    mins = np.array([m0, m0 + 30, m0 + 69, m0 + 70, m0 + 599, m0 + 600, m0 + 700])
    assert C.drop_mask_minutes(mins, info).tolist() == [False, True, True, False, False, True, True]
    hours = np.array([C.ms(2025, 1, 1, h) for h in range(12)])
    bad = C.drop_mask_hours(hours, info)
    # hour 0 holds filler minutes 30..59, hour 1 holds 60..69; the dead tail starts at minute 600 (hour 10)
    assert bad.tolist() == [True, True, False, False, False, False, False, False, False, False, True, True]


def test_two_seg_and_helpers():
    assert C.two_seg(True, False, True, False) == ("supports", "supports", "supports")
    assert C.two_seg(True, False, False, False) == ("supports", "inconclusive", "inconclusive")
    assert C.two_seg(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert C.two_seg(False, True, False, False)[2] == "contradicts"
    assert C.two_seg(True, False, False, True)[2] == "contradicts"
    h = C.holm({"a": 0.01, "b": 0.04, "c": None})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.04) and h["c"] is None
    assert C.binom_sf(24, 24) == pytest.approx(0.5 ** 24)
    assert C.fisher_z_p(0.9, 40, 0.3) < 1e-6 and C.fisher_z_p(0.2, 40, 0.3) > 0.5


def test_freadbn_segments():
    from ai_trader.research.repl2b import freadbn as FB

    t = np.array([C.ms(2026, 6, 24), C.ms(2026, 6, 25), C.ms(2026, 7, 1), C.ms(2026, 11, 23), C.ms(2026, 11, 24)])
    assert FB.segment_of(t).tolist() == ["IS", "", "HO", "HO", ""]
    s = FB.week_sign_p(np.array([-2.0, -2.0, 0.0, -2.0]), np.array([1, 1, 2, 3]), np.log(0.8))
    assert s["weeks"] == 3 and s["weeks_below"] == 2


def test_rs4_blocked_equals_full():
    from ai_trader.research.readaud import rsf as R

    rng = np.random.default_rng(3)
    L = np.cumsum(rng.normal(0, 0.01, (12, 900)), axis=1)
    L[rng.random(L.shape) < 0.02] = np.nan
    full = R.rs_sigma_panel(L, horizons=(4,))[4]
    blk = rsfbn.rs4_blocked(L, block=200, warm=240)
    assert (np.isfinite(full) == np.isfinite(blk)).all()
    f = np.isfinite(full)
    assert np.max(np.abs(full[f] - blk[f])) < 1e-9


def test_quantile_boot_centres_on_point():
    rng = np.random.default_rng(5)
    x = np.abs(rng.standard_t(5, 200_000))
    day = np.repeat(np.arange(400), 500)
    q = 0.0124
    pt = np.quantile(x, 1 - q)
    d = rsfbn.quantile_boot(x, day, q, B=200)
    assert abs(np.median(d) - pt) < 0.02 and np.quantile(d, 0.05) < pt < np.quantile(d, 0.95) + 0.002


def test_lq4fx_match_and_half_stats():
    h = [C.ms(2026, 12, 10, i) for i in range(6)]
    df = pl.DataFrame({"symbol": ["X"] * 6, "h": h, "side": ["long"] * 6, "event": [True, True, False, False, False, False],
                       "exc": [0.010, 0.020, 0.0101, 0.0199, 0.05, 0.002]})
    lq = pl.DataFrame({"symbol": ["X", "X"], "event_ts": pl.Series([h[0] + 60_000, h[1] + 60_000]).cast(pl.Datetime("ms", "UTC")),
                       "side": ["long", "long"], "price": [10.0, 10.0], "size": [500.0, 100.0]})
    m = lq4fx.match(df, lq)
    assert m.height == 2
    assert m.sort("h")["d"].to_list() == pytest.approx([np.log1p(5.0), np.log1p(1.0)])
    r = lq4fx.half_stats(np.r_[np.full(40, 0.5), np.full(20, 0.1)], np.repeat(np.arange(30), 2), B=200)
    assert r["mean"] > 0 and r["p_reg"] < 0.05 and r["p_analytic"] < 0.05


def _bars(n, seed, wick_at=None):
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 10, 1, tzinfo=UTC)
    ts = pl.datetime_range(t0, t0 + (n - 1) * (pl.duration(hours=1)), "1h", eager=True) if False else \
        pl.Series([datetime.fromtimestamp((C.ms(2026, 10, 1) + i * C.H1) / 1000, UTC) for i in range(n)])
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    hi, lo = c * 1.001, c * 0.999
    last = pl.DataFrame({"event_ts": ts, "close": c, "high": hi.copy(), "low": lo.copy()})
    mark = pl.DataFrame({"event_ts": ts, "close": c, "high": hi.copy(), "low": lo.copy()})
    if wick_at is not None:
        lw = last["low"].to_numpy().copy()
        lw[wick_at] = c[wick_at] * 0.9                     # a last-only wick (mark untouched)
        last = last.with_columns(pl.Series("low", lw))
    return last, mark


def test_wick_units_match_mark_units_and_classify():
    from ai_trader.research.readaud import mark as M

    last, mark = _bars(400, 1, wick_at=300)
    u = pl.DataFrame(wick.units_ext("X", last, mark))
    u0 = pl.DataFrame(M.units("X", last, mark)).select("t", "k", "side", "fl", "fm")
    j = u.join(u0, on=["t", "k", "side"], suffix="_0")
    assert j.height == u.height and (j["fl"] == j["fl_0"]).all() and (j["fm"] == j["fm_0"]).all()
    lo = u.filter((pl.col("side") == "long") & (pl.col("fl") > 0) & ((pl.col("fm") == 0) | (pl.col("fm") > pl.col("fl"))))
    assert lo.height > 0
    # the wick bar's close is back above every long stop it crossed
    assert (lo.filter(pl.col("t_cross") == C.ms(2026, 10, 1) + 300 * C.H1)["c0"] > lo.filter(pl.col("t_cross") == C.ms(2026, 10, 1) + 300 * C.H1)["stop"]).all()


def test_wick_delta_stats():
    rng = np.random.default_rng(2)
    days = np.repeat(np.arange(40), 50) * C.DAY
    lo = pl.DataFrame({"t_cross": days, "safe1": rng.random(len(days)) < 0.7})
    bo = pl.DataFrame({"t_cross": days, "safe1": rng.random(len(days)) < 0.4})
    r = wick.delta_stats(lo, bo, "safe1", B=300)
    assert 0.2 < r["delta"] < 0.4 and r["p_reg"] < 0.05 and r["p_analytic"] < 0.05
    bo2 = pl.DataFrame({"t_cross": days, "safe1": rng.random(len(days)) < 0.68})
    r2 = wick.delta_stats(lo, bo2, "safe1", B=300)
    assert r2["p_opp"] < 0.05


def test_pegf_guards_and_turnover(tmp_path):
    assert "noop" in pegf.extract(datetime(2026, 12, 31, 12, tzinfo=UTC))
    with pytest.raises(SystemExit):
        pegf.read({}, today=date(2027, 1, 20), c3=tmp_path)
    with pytest.raises(SystemExit):
        pegf.check_frozen({"src/ai_trader/research/repl2b/pegf.py": "0" * 64})
    pegf.check_frozen({"src/ai_trader/research/repl2b/pegf.py": pegf.file_hash("src/ai_trader/research/repl2b/pegf.py")})
    for d, syms in (("2027-01-01", 160), ("2027-01-02", 20)):
        pl.DataFrame({"symbol": [f"S{i}" for i in range(syms)], "ms": [0] * syms}).write_parquet(tmp_path / f"{d}.parquet")
    assert pegf.collected_days(tmp_path) == [date(2027, 1, 1)]
    with pytest.raises(SystemExit):
        pegf.read({}, today=date(2027, 1, 22), c3=tmp_path)            # fewer than 20 collected days
    f = tmp_path / "t" / "2026-12-31.parquet"
    f.parent.mkdir()
    pl.DataFrame({"symbol": ["A"] * 20000 + ["B"] * 100, "bn": [1.0] * 20100, "sn": [1.0] * 20100,
                  "book_cov": [1.0] * 20100}).write_parquet(f)
    t = pegf.turnover([f])
    a = t.filter(pl.col("symbol") == "A").row(0, named=True)
    assert a["rank"] == 1 and a["turnover"] == pytest.approx(2.0 * 20000 * 28_800 / 20000)
    assert t.filter(pl.col("symbol") == "B")["turnover_ok"][0] is None


def test_basisf_rule_and_guard():
    with pytest.raises(SystemExit):
        basisf.read(today=date(2027, 1, 31))
    rng = np.random.default_rng(1)
    syms = [f"T{i}USDT" for i in range(30)]
    rate = np.linspace(0.0, 0.5, 30)
    dec = {s: list(np.where(rng.random(200) < r, 40.0, 0.0)) for s, r in zip(syms, rate, strict=True)}
    jan = {s: list(np.where(rng.random(200) < r, -40.0, 1.0)) for s, r in zip(syms, rate, strict=True)}
    cls = {s: "crypto" for s in syms}
    r = basisf.stats_of(dec, jan, cls)
    assert r["rho"] > 0.8 and r["verdict"] in ("supports", "contradicts")
    assert r["top5_share_of_jan_flags"] < 0.5 and r["verdict"] == "contradicts"      # flags spread over many tokens
    rate2 = np.r_[np.full(25, 0.0), np.full(5, 0.6)]
    dec2 = {s: list(np.where(rng.random(200) < r_, 40.0, 0.0)) for s, r_ in zip(syms, rate2 + np.linspace(0, 0.01, 30), strict=True)}
    jan2 = {s: list(np.where(rng.random(200) < r_, 40.0, 0.0)) for s, r_ in zip(syms, rate2 + np.linspace(0, 0.01, 30), strict=True)}
    r2 = basisf.stats_of(dec2, jan2, cls)
    assert r2["top5_share_of_jan_flags"] >= 0.5


def test_record_decide_holm_gate():
    from ai_trader.research.repl2b import record as REC

    fr_seg = {"median": -1.0, "p_reg": 0.0005, "p_opp": 1.0, "week_sign": {"p": 1e-6}}
    R = {"fread": {"7D_LAST": {"IS": fr_seg, "HO": fr_seg}, "24H_LAST": {"IS": fr_seg, "HO": {**fr_seg, "median": -0.1, "p_reg": 0.4, "p_opp": 0.3}}},
         "rsf": {s: {"ratio": 2.0, "p_reg": 0.0005, "ub95": 2.2, "q_inside_band": True, "q_outside_band": False, "p_analytic": 1e-9} for s in ("IS", "HO")},
         "lq4f": {"A": {"mean": 0.5, "p_reg": 0.001, "p_opp": 1.0, "p_analytic": 0.001}, "B": {"mean": -0.4, "p_reg": 0.99, "p_opp": 0.01, "p_analytic": 0.9}},
         "wick": {"crypto": {p: {"plus1h": {"p_reg": 0.0005, "p_opp": 1.0, "p_analytic": 1e-5}} for p in ("A", "B")}}}
    D = REC.decide(R)
    v = D["verdicts"]
    assert v["H-REP-FREAD-BN"] == {"IS": "supports", "HO": "supports", "overall": "supports"}
    assert v["H-REP-FREAD-BN-24H"]["overall"] == "inconclusive"         # HO median above ln 0.8: no pass
    assert v["H-REP-RSF-BN"]["overall"] == "supports"
    assert v["H-REP-LQ4F-X"]["overall"] == "contradicts"                # Part B fails
    assert v["H-MEC-WICK"]["overall"] == "supports"
    assert D["holm"]["H-REP-FREAD-BN"] == pytest.approx(0.0005 * 5)    # five ids, three tied at the smallest p
