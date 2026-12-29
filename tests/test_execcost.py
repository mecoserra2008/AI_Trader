"""EXECCOST offline tests: the multi-horizon AS1 port, event windows, the peg port with a delay, the estimators, the
1-minute stream and the flow_1m rollup. Synthetic data only."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ai_trader.research.execcost import common as C
from ai_trader.research.execcost import premise as P

N = 28_800


def _grid_days(rng, n_days=3, gap_day=None):
    days = []
    lm = np.cumsum(rng.normal(0, 1e-4, N * n_days)) + np.log(100.0)
    of = rng.normal(0, 1, N * n_days)
    of[rng.random(N * n_days) < 0.02] *= 6
    for d in range(n_days):
        a, b = lm[d * N:(d + 1) * N].copy(), of[d * N:(d + 1) * N].copy()
        miss = rng.random(N) < 0.01
        a[miss], b[miss] = np.nan, np.nan
        days.append(None if d == gap_day else (a, b))
    return days


def _run(stream, days, sym="X"):
    for d, x in enumerate(days):
        if x is None:
            stream.step(sym, C.DAY0_MS + d * C.DAY, None, None)
        else:
            stream.step(sym, C.DAY0_MS + d * C.DAY, x[0], x[1])
    stream.flush(sym, C.DAY0_MS + len(days) * C.DAY)
    return stream


@pytest.mark.parametrize("gap", [None, 1])
def test_exstream_equals_as1stream(gap):
    from ai_trader.research.microrep.common import AS1Stream

    rng = np.random.default_rng(3)
    days = _grid_days(rng, 3, gap)
    a = AS1Stream()
    for d, x in enumerate(days):
        if x is None:
            a.step("X", C.DAY0_MS + d * C.DAY, None, None)
        else:
            a.step("X", C.DAY0_MS + d * C.DAY, x[0], x[1])
    a.flush("X", C.DAY0_MS + 3 * C.DAY)
    A = a.table()
    E = _run(C.EXStream(C.AS_H, None, C.H_MAX_RB), days).table()
    assert A.height == E.height
    assert (A["n"] == E["n"]).all()
    for h in C.AS_H:
        assert (A[f"nv{h}"] == E[f"nv{h}"]).all()
        assert np.allclose(A[f"s{h}"].to_numpy(), E[f"s{h}"].to_numpy(), atol=1e-9)
        assert (A[f"nan{h}"] == E[f"nan{h}"]).all()


def test_run_configuration_scores_same_candles_and_common_sample():
    rng = np.random.default_rng(4)
    days = _grid_days(rng, 3)
    E1 = _run(C.EXStream(C.AS_H, None, C.H_MAX_RB), days).table()
    st = _run(C.EXStream(C.AS_H, C.DECAY_H, C.H_MAX_RUN, keep={"X"}), days)
    E2 = st.table()
    assert (E1["n"] == E2["n"]).all()
    for h in C.AS_H:
        assert np.allclose(E1[f"s{h}"].to_numpy(), E2[f"s{h}"].to_numpy(), atol=1e-9)
    assert (E2["nc"] <= E2["nv1800"]).all() if "nv1800" in E2.columns else (E2["nc"] <= E2["n"]).all()
    # direct check of the common sample on the concatenated grid
    lm = np.concatenate([d[0] for d in days])
    of = np.concatenate([d[1] for d in days])
    ok, sg = C.events(lm, of)
    ev = np.flatnonzero(ok)
    M = []
    for k in C.DECAY_H.values():
        j = ev + k
        m = np.full(len(ev), np.nan)
        okj = j < len(lm)
        m[okj] = sg[ev][okj] * 1e4 * (lm[j[okj]] - lm[ev[okj]])
        M.append(m)
    M = np.array(M)
    v = np.isfinite(M).all(axis=0)
    assert int(E2["nc"].sum()) == int(v.sum())
    assert np.isclose(E2["sc1800"].sum(), M[-1][v].sum())
    g, s = st.events_of("X")
    assert np.array_equal(g, ev) and np.array_equal(s, sg[ev].astype(np.int8))


def test_annotate_windows():
    ev_g = np.array([100, 205, 300])
    ev_s = np.array([-1, 1, -1], np.int8)
    i = np.array([100, 100, 200, 200])
    side = np.array([1, -1, 1, -1])
    f = np.array([110, -1, 205, 215])
    A = P.C.annotate(ev_g, ev_s, i, side, f)
    assert A["dec_adv"].tolist() == [True, False, False, False]
    assert A["dec_sup"].tolist() == [False, True, False, False]
    assert A["fill_adv"].tolist() == [True, False, False, True]      # buy f=110: sell event at 100 within [100, 110]; sell f=215: buy event 205
    assert A["fill_sup"].tolist() == [False, False, True, False]
    assert A["fill_adv_strict"].tolist() == [True, False, False, True]
    A2 = C.annotate(np.array([110]), np.array([-1], np.int8), np.array([0]), np.array([1]), np.array([110]))
    assert A2["fill_adv"][0] and not A2["fill_adv_strict"][0]


def _peg_arrays(rng, n=4000):
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 3e-4, n)))
    sp = np.abs(rng.normal(2.0, 0.5, n))
    low = mid * np.exp(-np.abs(rng.normal(0, 3e-4, n)))
    high = mid * np.exp(np.abs(rng.normal(0, 3e-4, n)))
    present = rng.random(n) > 0.02
    for x in (mid, low, high, sp):
        x[~present] = np.nan
    a = {"mid": mid, "low": low, "high": high, "spread_bps": sp, "db25": np.full(n, 5e4), "da25": np.full(n, 5e4), "span": np.full(n, 20.0),
         "book_cov": np.where(present, 1.0, np.nan), "ms": C.DAY0_MS + C.S3 * np.arange(n), "present": present}
    a["usable"] = np.isfinite(mid) & (np.nan_to_num(a["book_cov"]) >= 0.5) & np.isfinite(sp) & (sp >= 0)
    return a


def test_peg_sim_equals_peg_rows_and_delay():
    from ai_trader.research.costaud.measure import peg_rows

    rng = np.random.default_rng(5)
    a = _peg_arrays(rng)
    dec = np.arange(10, 3500, 50)
    dec = dec[a["usable"][dec]]
    tick = np.full(len(dec), 0.01)
    q = np.full(len(dec), 100.0)
    R = peg_rows(a, dec, tick, q, False, 3.5)
    S = C.peg_sim(a, dec, tick, q, 3.5, marks={300: 100})
    assert np.array_equal(S["i"], R["i"].to_numpy()) and np.array_equal(S["filled"], R["filled"].to_numpy())
    assert np.array_equal(S["w"], R["w"].to_numpy())
    for k in ("slip_fill", "chase", "cost"):
        assert P._same(S[k], R[k].to_numpy())
    assert P._same(S["mark300"], R["mark5"].to_numpy())
    D = C.peg_sim(a, dec, tick, q, 3.5, skip=10)
    assert np.array_equal(D["i"], S["i"])
    assert (D["w"][D["filled"]] >= 10).all()
    # fills at w >= 10 in the base run are unchanged by the delay (same first hit)
    late = S["filled"] & (S["w"] >= 10)
    assert np.array_equal(D["w"][late], S["w"][late]) and P._same(D["cost"][late], S["cost"][late])
    W = C.peg_sim(a, dec, tick, q, 3.5, skip=10, W=310)
    assert np.array_equal(W["i"], S["i"])


def test_within_parts_equals_fe_ols():
    rng = np.random.default_rng(6)
    g = np.repeat(np.arange(40), 25)
    adv = rng.random(len(g)) < 0.2
    y = rng.normal(0, 1, len(g)) + g * 0.1 - 0.5 * adv
    s, h, na, no = C.within_parts(y, adv, g)
    D = s.sum() / h.sum()
    # OLS with cluster dummies
    X = np.column_stack([adv.astype(float)] + [(g == k).astype(float) for k in range(40)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.isclose(D, b[0])


def test_test_lower_upper_rules():
    rng = np.random.default_rng(7)
    s = rng.normal(-0.6, 0.2, 200)
    r = C.test_lower(s, np.ones(200), C.H0_PEG, C.MAT_PEG)
    assert r["pass"] and not r["contra"] and r["p_ge_h0"] < 0.05
    s0 = rng.normal(0.0, 0.2, 200)
    r0 = C.test_lower(s0, np.ones(200), C.H0_PEG, C.MAT_PEG)
    assert (not r0["pass"]) and r0["contra"]
    u = C.test_upper(rng.normal(0.8, 0.3, 200), np.ones(200), 0.0, C.MAT_DELAY)
    assert u["pass"] and not u["contra"]


def test_decay_rule():
    rng = np.random.default_rng(8)
    hs = list(C.DECAY_H)
    prof = np.array([0.3, 0.45, 0.5, 0.48, 0.35, 0.2, 0.05])
    S = prof + rng.normal(0, 0.05, (300, 7))
    r = C.decay_test(S, np.ones(300), hs, reps=400)
    assert r["pass"] and r["peak_h"] <= 120 and r["R"] < 0.5
    perm = np.array([0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.62])
    r2 = C.decay_test(perm + rng.normal(0, 0.05, (300, 7)), np.ones(300), hs, reps=400)
    assert (not r2["pass"]) and r2["contra"]


def test_onem_rule_and_spearman():
    rng = np.random.default_rng(9)
    x = rng.normal(0, 1, 400)
    day = np.repeat(np.arange(40), 10)
    o = C.onem_test(day, x, x + rng.normal(0, 3, 400), np.ones(400), np.ones(400), np.ones(400), np.ones(400), reps=300)
    assert (not o["pass"]) and o["rho"] < 0.6
    assert np.isnan(C.spearman([1, 2, 3], [1, 2, 3]))


def test_stream1m_and_rollup():
    rng = np.random.default_rng(10)
    a3 = {"mid": 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, N))), "ofi": rng.normal(0, 1, N), "cov": np.ones(N)}
    a3["mid"][:20] = np.nan
    r = P.rollup(a3)
    assert np.isclose(r["mid"][5], a3["mid"][5 * 20 + 19]) and np.isclose(r["ofi"][5], a3["ofi"][100:120].sum())
    assert np.isnan(r["mid"][0]) and np.isclose(r["cov"][0], 1.0)
    st = P.Stream1m(marks=True)
    d0 = C.START
    st.step("X", d0, r)
    st.flush_all(C.START + __import__("datetime").timedelta(days=1))
    T = st.counts_table()
    lm, of = C.as1_inputs(r["mid"], r["ofi"], r["cov"])
    ok, sg = C.events(lm, of, C.W1M, C.WMIN1M)
    assert int(T["n"].sum()) == int(ok.sum())
    ev = np.flatnonzero(ok)
    m = sg[ev] * 1e4 * (np.r_[lm, np.nan][ev + 1] - lm[ev])
    assert np.isclose(T["s1"].sum(), np.nansum(m))


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "microrep" / "x.json")


def test_later_refuses_early_and_pins_match():
    from datetime import date

    from ai_trader.research.execcost import later as L

    with pytest.raises(SystemExit):
        L._check(date(2027, 1, 15))
    got = L.pins()
    assert all(got[k] == v for k, v in L.PINS.items())
