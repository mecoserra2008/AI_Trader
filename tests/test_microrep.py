"""MICROREP offline tests (synthetic data only; no lake, journal or network)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ai_trader.research.microrep import common as C


def _reference_as1(lm: np.ndarray, of: np.ndarray, ms0: int, sym: str = "X") -> pl.DataFrame:
    """untested2.flow3s.as1's per-candle logic on one full grid (the frozen algorithm, without the I/O)."""
    mu, sd = C.roll_stats(of, C.W_OFI, C.WMIN_OFI)
    with np.errstate(all="ignore"):
        z = (of - mu) / sd
    ev = np.flatnonzero(np.isfinite(z) & (np.abs(z) >= 2) & (sd > 0) & np.isfinite(lm) & (of != 0))
    rec = {"ms": ms0 + C.S3 * ev, "sign": np.sign(of[ev])}
    for h, k in C.AS_H.items():
        j = ev + k
        okj = j < len(lm)
        m = np.full(len(ev), np.nan)
        m[okj] = rec["sign"][okj] * 1e4 * (lm[j[okj]] - lm[ev[okj]])
        rec[f"m{h}"] = m
    e = pl.DataFrame(rec).with_columns((pl.col("ms") // C.H1).alias("hour"), pl.lit(sym).alias("symbol"))
    return e.group_by(["symbol", "hour"]).agg([pl.col(f"m{h}").mean() for h in C.AS_H] + [pl.len().alias("n")]).sort("hour")


def _synthetic(ndays: int, n: int, seed: int = 1):
    rng = np.random.default_rng(seed)
    N = ndays * n
    of = rng.standard_t(3, N) * 100
    of[rng.random(N) < 0.05] = np.nan
    lm = np.log(100) + np.cumsum(rng.normal(0, 1e-4, N))
    lm[rng.random(N) < 0.03] = np.nan
    lm[n + 500: n + 900] = np.nan                       # a gap across part of day 2
    of[2 * n - 50: 2 * n + 80] = np.nan                 # a gap across the day boundary
    return lm, of


@pytest.mark.parametrize("missing_day", [None, 1])
def test_as1_stream_equals_full_grid(missing_day):
    n, ndays = 3000, 4
    lm, of = _synthetic(ndays, n)
    if missing_day is not None:
        lm[missing_day * n:(missing_day + 1) * n] = np.nan
        of[missing_day * n:(missing_day + 1) * n] = np.nan
    ref = _reference_as1(lm, of, 0)
    st = C.AS1Stream()
    for d in range(ndays):
        if d == missing_day:
            st.step("X", d * n * C.S3, None, None, n=n)
        else:
            st.step("X", d * n * C.S3, lm[d * n:(d + 1) * n], of[d * n:(d + 1) * n], n=n)
    st.flush("X", ndays * n * C.S3)
    T = st.table()
    assert T["hour"].to_list() == ref["hour"].to_list()
    assert T["n"].to_list() == ref["n"].to_list()
    for h in C.AS_H:
        mine = np.where(T[f"nan{h}"].to_numpy(), np.nan, T[f"s{h}"].to_numpy() / np.maximum(T[f"nv{h}"].to_numpy(), 1))
        np.testing.assert_allclose(mine, ref[f"m{h}"].to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True)


def test_as1_inputs_mask():
    lm, of = C.as1_inputs(np.array([100.0, 0.0, np.nan, 101.0]), np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 1.0, 1.0, 0.4]))
    assert np.isfinite(lm[0]) and np.isnan(lm[1]) and np.isnan(lm[2]) and np.isnan(lm[3])
    assert np.isnan(of[3]) and of[0] == 1.0


def test_parent_stat_nan_propagates():
    H = pl.DataFrame({"symbol": ["A", "B", "A"], "hour": [0, 0, 1], "n": [2, 3, 1]}
                     | {f"nv{h}": [2.0, 3.0, 1.0] for h in C.AS_H} | {f"s{h}": [2.0, 3.0, 5.0] for h in C.AS_H}
                     | {f"ss{h}": [2.0, 3.0, 25.0] for h in C.AS_H} | {f"nan{h}": [False, h == 30, False] for h in C.AS_H})
    P = C.parent_stat(H, part_b_ms=10**15)
    assert P["A"]["h30"]["n"] == 1                       # hour 0 dropped: symbol B's hour carries a NaN markout
    assert P["A"]["h60"]["n"] == 2
    assert P["A"]["n_events"] == 6


def test_day_grid_off_grid():
    arr, off = C.day_grid(0, np.array([0, 3000, 4500, 9000]), {"x": np.array([1.0, 2.0, 3.0, 4.0])}, n=5)
    assert off == 1 and arr["x"][0] == 1 and arr["x"][1] == 2 and arr["x"][3] == 4 and np.isnan(arr["x"][2])


def test_trailing_med_mad_matches_naive():
    rng = np.random.default_rng(3)
    b = rng.normal(0, 2, 300)
    b[rng.random(300) < 0.3] = np.nan
    med, mad = C.trailing_med_mad(b, 60, 30)
    for t in (59, 60, 75, 150, 299):
        w = b[max(t - 60, 0):t]
        w = w[np.isfinite(w)]
        if t < 60 or len(w) < 30:
            assert np.isnan(med[t])
        else:
            assert med[t] == pytest.approx(np.median(w))
            assert mad[t] == pytest.approx(np.median(np.abs(w - np.median(w))))


def test_xv_events_rules():
    rng = np.random.default_rng(5)
    b = rng.normal(0, 0.5, 400)
    b[100] += 20.0                                       # spike
    b[130] += 20.0                                       # inside the 60-min separation: ignored
    b[300] += 2.0                                        # under the 5 bp floor: ignored
    ev = C.xv_events(np.arange(400) * C.MIN, b)
    assert [e["ms"] // C.MIN for e in ev] == [100]
    assert 0.8 < ev[0]["Rc"] <= 1.0 and ev[0]["Rc"] == min(max(ev[0]["R"], 0.0), 1.0)
    b2 = b.copy()
    b2[160] = np.nan
    assert C.xv_events(np.arange(400) * C.MIN, b2) == []  # stale closure minute


def test_rv4_events_basic():
    b = np.zeros(500)
    b[::2] = 1e-4
    b[300] = 0.01
    ev = C.rv4_events(np.arange(500), b, 100, 50, 20, 20)
    assert len(ev) == 1 and ev[0]["ms"] == 300 and ev[0]["R"] > 0.9


def test_cr1_ratio_and_boot():
    s, n = np.array([1.0, 2.0, 3.0, 6.0]), np.array([1.0, 1.0, 2.0, 2.0])
    c = C.cr1_ratio(s, n)
    m = 12 / 6
    e = s - m * n
    assert c["mean"] == pytest.approx(m)
    assert c["se"] == pytest.approx(np.sqrt(e @ e / 36 * 4 / 3))
    d1 = C.cluster_boot_means(s, n, reps=100, seed=7)
    d2 = C.cluster_boot_means(s, n, reps=100, seed=7)
    np.testing.assert_array_equal(d1, d2)


def test_seg_test_rules():
    rng = np.random.default_rng(11)
    s = rng.normal(1.0, 0.2, 200)
    n = np.ones(200)
    r = C.seg_test(s, n, 0.0, 0.2)
    assert r["pass"] and not r["contra"] and r["p_gt"] == pytest.approx(1 / 2001)
    r2 = C.seg_test(rng.normal(0.05, 0.2, 200), n, 0.0, 0.2)
    assert r2["contra"] and not r2["pass"]
    r3 = C.seg_test(np.array([]), np.array([]), 0.0, 0.0)
    assert not r3["pass"] and not r3["contra"]


def test_overall_rule():
    assert C.overall({"A": {"pass": True}, "B": {"pass": True}})[0] == "supports"
    assert C.overall({"A": {"pass": True}, "B": {"contra": True}})[0] == "contradicts"
    assert C.overall({"A": {"pass": True}, "B": {}})[0] == "inconclusive"


def test_spearman_trait():
    a = np.arange(30.0)
    r = C.spearman_trait(a, a + np.random.default_rng(1).normal(0, 1, 30), 0.3, reps=200)
    assert r["pass"] and r["rho"] > 0.9 and not r["contra"]
    r0 = C.spearman_trait(a, np.random.default_rng(2).permutation(a), 0.3, reps=200, groups=["x", "y"] * 15)
    assert not r0["pass"] and "within_group_partial" in r0
    assert C.spearman_trait(a[:4], a[:4], 0.3)["rho"] is None


def test_guard_refuses_outside(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")


def test_power_one_sided():
    assert C.power_one_sided(0.0, 1.0) == pytest.approx(0.05)
    assert C.power_one_sided(2.49, 1.0) == pytest.approx(0.8, abs=0.01)
