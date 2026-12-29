"""REPL-2 (Binance-kline pass) offline tests: filler rule, the live-gate mirror and window, the registered estimators,
verdict logic and the later-read guard. Synthetic data only."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from ai_trader.live import gates as G
from ai_trader.research.repl2 import common as C
from ai_trader.research.repl2 import d3bn, jmp2, later, record

T0 = C.ms(2025, 1, 1)


def _minutes(days: int, seed: int = 1, start: int = T0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 1440
    r = rng.standard_t(4, n) * 4e-4
    r[rng.random(n) < 0.0008] *= 25
    c = 100 * np.exp(np.cumsum(r))
    valid = rng.random(n) > 0.002
    return pl.DataFrame({"minute": np.arange(n, dtype=np.int64) + start // C.MIN, "close": c, "valid": valid})


# ---------------------------------------------------------------------------------------------------------------- filler


def test_filler_rule_runs_gaps_and_tail():
    ts = np.arange(120, dtype=np.int64) * C.MIN
    c = np.r_[np.linspace(1, 2, 30), np.full(40, 2.0), np.linspace(2, 3, 20), np.full(29, 3.0), [3.1]]
    vol = np.r_[np.ones(30), np.zeros(40), np.ones(20), np.zeros(29), [1.0]]
    m, cnt = C.filler_mask(ts, c, c, c, c, vol, (vol > 0).astype(int), qv=vol, n=30)
    assert m[30:70].all() and not m[:30].any() and not m[70:].any()      # the 29-row run is kept
    assert cnt["runs"] == 1 and cnt["filler_rows"] == 40
    ts2 = ts.copy()
    ts2[50:] += C.MIN                                                     # a gap splits the 40-run into 20 + 20
    m2, _ = C.filler_mask(ts2, c, c, c, c, vol, (vol > 0).astype(int), n=30)
    assert not m2.any()
    vol3 = vol.copy()
    vol3[-1] = 0.0
    c3 = c.copy()
    c3[-1] = 3.0
    m3, cnt3 = C.filler_mask(ts, c3, c3, c3, c3, vol3, (vol3 > 0).astype(int), qv=vol3, n=30)
    assert cnt3["dead_tail_rows"] == 30 and m3[90:].all()                 # rows after the last traded bar


def test_filler_needs_unchanged_price_and_zero_trades():
    ts = np.arange(40, dtype=np.int64) * C.MIN
    c = np.full(40, 5.0)
    c[20] = 5.1                                                           # a price change breaks flatness
    vol = np.zeros(40)
    m, _ = C.filler_mask(ts, c, c, c, c, vol, np.zeros(40, int), n=15)
    assert m.sum() == 0 or m.sum() < 40
    m2, _ = C.filler_mask(ts, np.full(40, 5.0), np.full(40, 5.0), np.full(40, 5.0), np.full(40, 5.0), vol, np.ones(40, int), n=15)
    assert not m2.any()                                                   # n_trades > 0: not filler


# ---------------------------------------------------------------------------------------------------------- gate mirror


def test_self_series_mirror_equals_live():
    m = _minutes(12)
    bt, r5, _, _ = d3bn.grid5(m)
    a, b = G.self_series(bt, r5, "X"), d3bn.self_series_x(bt, r5, "X")
    for k in ("y", "mu", "self_abs", "e1", "e2", "vbar"):
        assert np.array_equal(np.isfinite(a[k]), np.isfinite(b[k]))
        f = np.isfinite(a[k])
        assert np.max(np.abs(a[k][f] - b[k][f])) == 0.0


def test_build_expanding_equals_replay_without_liquidations():
    m = _minutes(9, seed=3)
    rel = np.array([T0 + 6 * C.DAY + 13 * C.H1 + 30 * C.MIN], dtype=np.int64)
    m1 = m.select(pl.lit("XUSDT").alias("symbol"), "minute", "close", pl.when(pl.col("valid")).then(20).otherwise(0).cast(pl.UInt32).alias("n3"))
    liq = pl.DataFrame(schema={"venue": pl.Utf8, "symbol": pl.Utf8, "event_ts": pl.Datetime("ms", "UTC"), "side": pl.Utf8, "price": pl.Float64, "size": pl.Float64})
    rp = G.replay(m1, liq, rel, ["XUSDT"])
    e = d3bn.build(m, rel, T0, T0 + 9 * C.DAY, "XUSDT", window_days=None)
    j = e.with_columns((pl.col("bin_ms") // C.MIN).alias("minute")).join(rp.select("minute", "ratio"), on="minute", suffix="_rp").filter(pl.col("ok"))
    assert j.height > 1000
    assert float((j["ratio"] - j["ratio_rp"]).abs().max()) < 1e-12
    assert e.filter(pl.col("rel") > 1).height == 6                       # release bin + 5 bins after


def test_window_build_equals_manual_live_slice():
    m = _minutes(100, seed=5)
    rel = np.zeros(0, dtype=np.int64)
    D = T0 + 95 * C.DAY
    w = d3bn.build(m, rel, D, D + C.DAY, "X", window_days=90)
    sl = m.filter((pl.col("minute") >= (D - 90 * C.DAY) // C.MIN) & (pl.col("minute") < (D + C.DAY) // C.MIN))
    bt, r5 = G.five_minute(sl["minute"].to_numpy(), sl["close"].to_numpy(), np.where(sl["valid"].to_numpy(), 20, 0), int(sl["minute"][-1]))
    ss = G.self_series(bt, r5, "X")
    j = bt >= D
    ref = ss["self_abs"][j] / ss["mu"][j] + 1.0
    got = w["ratio"].to_numpy()
    f = np.isfinite(ref)
    assert len(got) == j.sum() and np.max(np.abs(got[f] - ref[f])) < 1e-12
    assert np.max(np.abs(w["mu"].to_numpy()[f] - ss["mu"][j][f])) < 1e-15


def test_full_series_jumps_equal_window_jumps_on_last_day():
    from ai_trader.research.ws05_tails import Series, lm_detect

    m = _minutes(100, seed=7)
    bt, r5, _, _ = d3bn.grid5(m)
    full = lm_detect(Series("X_flow5m", bt, r5.copy(), 288))
    D = T0 + 97 * C.DAY
    i0, i1 = np.searchsorted(bt, D - 90 * C.DAY), np.searchsorted(bt, D + C.DAY)
    r = r5[i0:i1].copy()
    r[0] = np.nan
    win = lm_detect(Series("X_flow5m", bt[i0:i1], r, 288))
    j = bt[i0:i1] >= D
    assert np.array_equal(full.jump[i0:i1][j], win.jump[j])
    assert np.array_equal(np.isfinite(full.z[i0:i1][j]), np.isfinite(win.z[j]))


# ------------------------------------------------------------------------------------------------------------ estimators


def _agg(days: int, ratio_el: float, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        for el in (True, False):
            mu = 0.5 if el else 5.0
            lam = mu * (4.0 if el else 1.0)
            y = rng.poisson(mu * (ratio_el if el else 1.0))
            rows.append({"symbol": "A", "day": T0 + d * C.DAY, "elevated": el, "rel_on": False, "n": 100, "y": float(y), "mu": mu, "lam": lam})
    return pl.DataFrame(rows)


def test_seg_stats_pass_fail_and_empty():
    hi = T0 + 400 * C.DAY
    s = d3bn.seg_stats(_agg(400, 3.0), T0, hi)
    assert s["pass"] and not s["fail_up"] and s["lb95"] > 1 and s["cal_pass"]   # 3 / 4 = 0.75 calibration
    f = d3bn.seg_stats(_agg(400, 1.0, seed=2), T0, hi)
    assert not f["pass"] and f["fail_up"]
    e = d3bn.seg_stats(_agg(5, 2.0).head(0), T0, hi)
    assert e["ratio_el"] is None and e["pass"] is False and e["cal"] is None


def test_seg_stats_equals_gateaud_part_stats():
    from ai_trader.research.gateaud import d3 as GD

    rng = np.random.default_rng(11)
    n = 30 * 288
    p = pl.DataFrame({"symbol": ["A"] * n, "bin_ms": T0 + np.arange(n) * C.B5, "mu": rng.uniform(0.002, 0.01, n), "ok": rng.random(n) > 0.1})
    el = rng.random(n) < 0.2
    p = p.with_columns(pl.Series("elevated", el), pl.Series("ratio", np.where(el, 3.0, 1.0)), pl.Series("self_rel", np.where(el, 2.0, 0.0)),
                       pl.Series("y", (rng.random(n) < np.where(el, 0.02, 0.006)).astype(float)), (pl.col("bin_ms") // C.DAY).alias("day"))
    p = p.with_columns((pl.col("mu") * pl.col("ratio")).alias("lam"))
    a = GD.part_stats(p, T0, T0 + 30 * C.DAY)
    agg = (p.filter(pl.col("ok")).with_columns(pl.lit(False).alias("rel_on"), (pl.col("day") * C.DAY).alias("day"))
           .group_by("symbol", "day", "elevated", "rel_on").agg(pl.len().alias("n"), pl.col("y").sum(), pl.col("mu").sum(), pl.col("lam").sum()))
    b = d3bn.seg_stats(agg, T0, T0 + 30 * C.DAY)
    for k in ("ratio_el", "lb95", "ub95", "p_le1"):
        assert abs(a[k] - b[k]) < 1e-12
    assert abs(a["calibration_el"] - b["cal"]) < 1e-12


def _jtab(n_coins: int, persist: bool, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_coins):
        base = rng.uniform(0.8, 3.5)
        for d in range(0, 730):
            day = C.ms(2024, 1, 1) + d * C.DAY
            lam_b = 1.0
            k = base if persist else rng.uniform(0.8, 3.5)
            rows.append({"symbol": f"C{i:03d}", "day": day, "n_valid": 280, "n_common": 280, "J_c": int(rng.poisson(lam_b * (k if persist else rng.uniform(0.8, 3.5)))),
                         "J_b": int(rng.poisson(lam_b))})
    tab = pl.DataFrame(rows)
    btc = pl.DataFrame({"day": [C.ms(2024, 1, 1) + d * C.DAY for d in range(730)], "n_valid_btc": [288] * 730})
    return tab, btc


def test_jmp2_persistent_trait_passes_and_noise_does_not():
    P, T = (C.ms(2024, 1, 1), C.ms(2025, 1, 1)), (C.ms(2025, 1, 1), C.ms(2025, 12, 31))
    tab, btc = _jtab(45, True)
    s = jmp2.seg_stats(tab, btc, P, T, n_boot=300)
    assert s["eligible"] == 45 and s["rho"] > 0.8 and s["pass"] and s["R_top"] > 2.0
    tab2, btc2 = _jtab(45, False, seed=4)
    s2 = jmp2.seg_stats(tab2, btc2, P, T, n_boot=300)
    assert not s2["pass"] and s2["fail"]


def test_jmp2_eligibility_cover():
    tab, btc = _jtab(8, True)
    tab = tab.with_columns(pl.when(pl.col("symbol") == "C000").then(100).otherwise(pl.col("n_valid")).alias("n_valid"))
    e = jmp2.eligibility(tab, btc, (C.ms(2024, 1, 1), C.ms(2025, 1, 1)), (C.ms(2025, 1, 1), C.ms(2025, 12, 31)))
    assert not e.filter(pl.col("symbol") == "C000")["eligible"][0] and e["eligible"].sum() == 7


# ------------------------------------------------------------------------------------------------------- verdicts, guard


def test_verdict_logic():
    assert record.seg_verdicts(True, False, True, False) == ("supports", "supports", "supports")
    assert record.seg_verdicts(True, False, False, False) == ("supports", "inconclusive", "inconclusive")
    assert record.seg_verdicts(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert record.seg_verdicts(False, True, False, False)[2] == "contradicts"
    assert record.seg_verdicts(True, False, False, True) == ("supports", "contradicts", "contradicts")


def test_later_refuses_before_date():
    with pytest.raises(SystemExit):
        later.refuse_before("jmp", date(2027, 7, 14))
    later.refuse_before("jmp", date(2027, 7, 15))


def test_guard_refuses_outside_out():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "config" / "x.json")


def test_diary_md_format():
    row = {"ts": "2026-12-29T09:05:00+00:00", "kind": "test", "title": "T", "tags": ["REPL2"], "hypotheses": ["H-X"], "links": [], "body": "b\n"}
    assert C.diary_md(row) == "## 09:05 UTC [test] T\n_REPL2 · H-X_\n\nb\n\n\n"
