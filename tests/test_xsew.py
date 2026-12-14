"""XSEW tests: filters, trend states, point-in-time features, and parity of the Rust replay (crates/at-xsew) with the Python
reference replay (xsew_book.replay_py)."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from ai_trader.research import xsew_book as XB
from ai_trader.research import xsew_data as XD
from ai_trader.research import xsew_features as XF

DAY, H = XD.DAY_MS, XD.H_MS


def synth_panel(K: int = 12, days: int = 150, seed: int = 7) -> XD.Panel:
    rng = np.random.default_rng(seed)
    n = days * 24
    syms = ["BTCUSDT"] + [f"A{j:02d}USDT" for j in range(K - 1)]
    drift = rng.normal(0, 2e-4, K)
    r = rng.standard_t(5, size=(n, K)) * 0.004 + drift
    C = 100 * np.exp(np.cumsum(r, axis=0))
    O = np.vstack([C[:1], C[:-1]])
    Hh = np.maximum(O, C) * (1 + np.abs(rng.normal(0, 0.001, (n, K))))
    Ll = np.minimum(O, C) * (1 - np.abs(rng.normal(0, 0.001, (n, K))))
    TO = np.full((n, K), 3e6) * (1 + np.arange(K))[None, :]
    C[:300, 5] = np.nan  # a late listing
    O[:300, 5] = Hh[:300, 5] = Ll[:300, 5] = TO[:300, 5] = np.nan
    t0 = 1_700_000_000_000 // DAY * DAY
    fms = t0 + np.arange(0, n, 8) * H
    fund = {s: (fms.astype(np.int64), rng.normal(1e-4, 5e-5, len(fms))) for s in syms}
    return XD.Panel("lake", syms, t0, H, O, Hh, Ll, C, TO, fund)


def test_ewma_matches_loop():
    x = np.r_[np.nan, np.nan, np.linspace(1, 3, 50) + np.sin(np.arange(50))]
    y = XF.ewma(x, 5.0)
    a = 1 - 0.5 ** (1 / 5)
    e = np.nan
    ref = []
    for v in x:
        if np.isfinite(v):
            e = v if not np.isfinite(e) else e + a * (v - e)
        ref.append(e)
    assert np.allclose(y, np.array(ref), equal_nan=True)


def test_donchian_and_recent_events():
    c = np.r_[np.full(25, 10.0), 12.0, 11.0, 11.0, 7.0, 8.0]
    h, lo = c + 0.1, c - 0.1
    st = XF.donchian_state(c, h, lo, 20)
    assert st[24] == 0 and st[25] == 1 and st[27] == 1 and st[28] == -1 and st[29] == -1
    ev = np.array([0, 1, 0, 0, 0, 0, 0, 0, -1, 0])
    s = XF.recent_event_state(ev, 3)
    assert list(s) == [0, 1, 1, 1, 0, 0, 0, 0, -1, -1]


def test_states_and_aggregations_on_trends():
    p = synth_panel()
    n = p.n
    t = np.arange(n)
    p.C[:, 1] = 100 * np.exp(0.0004 * t)          # steady uptrend
    p.C[:, 2] = 100 * np.exp(-0.0004 * t)         # steady downtrend
    for j in (1, 2):
        p.O[:, j] = np.r_[p.C[0, j], p.C[:-1, j]]
        p.H[:, j] = np.maximum(p.O[:, j], p.C[:, j]) * 1.0005
        p.L[:, j] = np.minimum(p.O[:, j], p.C[:, j]) * 0.9995
    d = XF.build_grid(XF.Grid("t_1d", "lake", 24, 1), p, None)
    f = d["f64"]
    last = -1
    for a in ("H1", "H2e", "H2h", "H4"):
        assert f[f"score_{a}"][last, 1] > 0 and f[f"score_{a}"][last, 2] < 0, a
    assert f["score_H2e"][last, 1] == 1.0 and f["score_H4"][last, 2] == -1.0 and f["score_H1"][last, 1] == 3.0
    assert f["score_H3e"][last, 1] > 0 and f["score_H0"][last, 2] < 0


def test_point_in_time_features():
    p = synth_panel(seed=3)
    g = XF.Grid("t_1d", "lake", 24, 1)
    a = XF.build_grid(g, p, None)
    rows = XF.signal_rows(p, 24, 1)
    cut = int(rows[len(rows) // 2])
    q = synth_panel(seed=3)
    rng = np.random.default_rng(99)
    q.C[cut + 1:] *= np.exp(rng.normal(0, 0.05, q.C[cut + 1:].shape))
    q.H[cut + 1:] = np.maximum(q.H[cut + 1:], q.C[cut + 1:]) * 1.01
    q.L[cut + 1:] = np.minimum(q.L[cut + 1:], q.C[cut + 1:]) * 0.99
    b = XF.build_grid(g, q, None)
    k = int(np.searchsorted(rows, cut, side="right"))   # signal rows <= cut
    for key in [f"score_{x}" for x in XF.AGGS] + ["tie", "sig", "elig_pit", "beta", "medto"] + [f"brk_{x}" for x in XF.BRKS]:
        x, y = a["f64"][key][:k], b["f64"][key][:k]
        assert np.allclose(x, y, equal_nan=True), key
    # the interval return of the last signal at or before the cut uses the future (by design: it is the label)
    assert not np.allclose(a["f64"]["ret"][k:], b["f64"]["ret"][k:])


def _exe():
    for name in ("atx-xsew.exe", "atx-xsew"):
        p = XD.ROOT / "target" / "release" / name
        if p.exists():
            return p
    return None


@pytest.mark.skipif(_exe() is None, reason="atx-xsew release binary not built")
def test_rust_python_parity(tmp_path):
    from ai_trader.research.voltf_rules import write_arrays

    p = synth_panel(seed=11)
    d = XF.build_grid(XF.Grid("t_1d", "lake", 24, 1), p, None)
    d4 = XF.build_grid(XF.Grid("t_4h", "lake", 4, 1), p, None)
    cfgs = [XB._c("pit", "H2e", "S", None, 3, "EW", "DN"), XB._c("pit", "H3h", "S", "B1_20", 3, "IV", "BN"),
            XB._c("pit", "H1", "X", None, 5, "EW", "BN"), XB._c("pit", "XSMOM7", "S", "B4_1", 5, "IV", "DN"),
            XB._c("pit", "H2e", "EW", None, 1, "EW", "DN"), XB._c("pit", "H4", "S", "B5_TTM", 5, "EW", "DN", "maker")]
    for dd, nm in ((d, "g1"), (d4, "g4")):
        stem = tmp_path / nm
        write_arrays(stem, {k: np.ascontiguousarray(v, float).ravel() for k, v in dd["f64"].items()},
                     {k: np.ascontiguousarray(v, np.int64).ravel() for k, v in dd["i64"].items()}, dd["meta"])
        day = dd["i64"]["day"]
        man = {"arrays": str(stem), "out": str(tmp_path / f"{nm}_out"), "day0": int(day.min()), "n_days": int(day.max() - day.min() + 1),
               "min_names": XB.MIN_NAMES, "threads": 2,
               "configs": [{"univ": c["univ"], "ranker": c["ranker"], "mode": c["mode"], "brk": c["brk"], "nondir": c["brk"] in XF.NONDIR,
                            "q": c["q"], "iv": c["wt"] == "IV", "bn": c["neut"] == "BN", "maker": c["cost"] == "maker"} for c in cfgs]}
        mp = tmp_path / f"{nm}_manifest.json"
        mp.write_text(json.dumps(man))
        subprocess.run([str(_exe()), "replay", "--manifest", str(mp)], check=True)
        out = np.fromfile(tmp_path / f"{nm}_out.bin", dtype="<f4").reshape(len(cfgs), man["n_days"], 12)
        for i, c in enumerate(cfgs):
            _, ref = XB.replay_py(dd, c)
            assert np.abs(ref).sum() > 0, c
            assert np.allclose(out[i], ref, atol=2e-6, rtol=1e-4), (nm, c)


def test_roll_mean_nan_prefix_and_squeeze_fires():
    x = np.r_[np.full(5, np.nan), np.arange(1.0, 31.0)]
    m = XF._roll_mean(x, 3)
    assert np.isnan(m[6]) and m[7] == 2.0 and m[-1] == 29.0
    rng = np.random.default_rng(1)
    c = np.r_[np.full(10, np.nan), 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 2000)))]
    h, lo = c * 1.005, c * 0.995
    _, atr = XF.wilder_atr(h, lo, c)
    for kind in ("TTM", "QW"):
        st = XF.squeeze_state(c, atr, kind)
        assert (st != 0).mean() > 0.01, kind
