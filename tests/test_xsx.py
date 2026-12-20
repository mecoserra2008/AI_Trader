"""XSX helpers: XS-RSI on relative prices, the date-wise permutation null (preserves the cross-section), the Rust engine vs
the Python reference, the spec table, DerSimonian-Laird, the deviation-coded robust-region regression, CSCV PBO."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ai_trader.research import xsx_eval as E
from ai_trader.research import xsx_features as F
from ai_trader.research import xsx_ic as I
from ai_trader.research import xsx_ref as R

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target" / "release" / "atx-xsx.exe"


# ------------------------------------------------------------------ XS-RSI


def test_xs_rsi_is_relative_and_ignores_the_common_move():
    n_h = 400
    t = np.arange(n_h)
    common = 0.002 * t                                       # strong common uptrend
    X = np.c_[common + 0.001 * t, common, common, common - 0.0005 * t]   # A outperforms, D underperforms, B / C flat relative
    ref = np.array([0, 0, 0, 0])                             # all one cluster
    mkt = np.arange(4)
    rsi, rr = F.xs_rsi(X, n_h - 1, 24, ref, mkt, np.arange(4))
    # cluster EW increment per bar = common + (0.001 - 0.0005) / 4 per hour; A is always above it, D always below
    assert rsi[0] == pytest.approx(100.0) and rsi[3] == pytest.approx(0.0)
    assert rsi[1] == pytest.approx(0.0) and rsi[2] == pytest.approx(0.0)     # flat names lag the (rising) index
    assert rr[0] == pytest.approx(14 * 24 * (0.001 - 0.000125))
    # identical paths: every relative increment is 0 -> RSI 50, whatever the common trend
    Y = np.c_[common, common, common]
    r2, rr2 = F.xs_rsi(Y, n_h - 1, 24, np.zeros(3, int), np.arange(3), np.arange(3))
    assert np.allclose(r2, 50.0) and np.allclose(rr2, 0.0)


def test_xs_rsi_cutler_formula_and_market_reference():
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.standard_normal((300, 5)) * 0.01, axis=0)
    ref = np.array([-1, -1, -1, -1, -1])                    # no cluster -> market basket of names 0..4
    rsi, rr = F.xs_rsi(X, 299, 10, ref, np.arange(5), np.array([2]))
    pts = 299 - 10 * np.arange(14, -1, -1)
    inc = np.diff(X[pts], axis=0)
    rel = inc[:, 2] - inc.mean(1)
    up, dn = np.maximum(rel, 0).sum(), np.maximum(-rel, 0).sum()
    assert rsi[0] == pytest.approx(100 * up / (up + dn))
    assert rr[0] == pytest.approx(rel.sum())
    X[290:, 2] = np.nan                                      # too many missing bars -> NaN
    assert np.isnan(F.xs_rsi(X, 299, 1, ref, np.arange(5), np.array([2]))[0][0])


# ------------------------------------------------------------------ permutation null


def test_permutation_preserves_the_cross_section_and_is_shared_across_specs():
    sig = np.array([0.3, np.nan, -0.1, 0.7, 0.2, -0.4, np.nan, 0.05, 0.9, -0.8, 0.1, 0.4])
    slots = np.array([5, 9, 11, 12, 20, 21, 30, 31, 40, 41, 50, 51])
    seen = set()
    for p in range(1, 30):
        sc0, el0 = R.scores_bar(sig, slots, None, 0, 7, 3)
        sc1, el1 = R.scores_bar(sig, slots, None, p, 7, 3)
        assert np.array_equal(el0, el1)                                    # same eligible names
        assert np.allclose(np.sort(sc0[el0]), np.sort(sc1[el1]))           # same cross-section of scores
        E_ = np.flatnonzero(el0)
        vals = R.permute_within(sig[E_], [R.perm_key(7, p, 3, int(slots[j])) for j in E_])
        assert np.allclose(np.sort(vals), np.sort(sig[E_]))
        seen.add(tuple(np.round(vals, 6)))
    assert len(seen) > 20                                                   # different draws differ
    # the same key stream serves every spec: a sub-universe gets the order induced by the same keys
    k = [R.perm_key(7, 4, 3, int(s)) for s in slots[[0, 2, 3]]]
    v = R.permute_within(sig[[0, 2, 3]], k)
    assert set(np.round(v, 6)) == set(np.round(sig[[0, 2, 3]], 6))


def test_keys_are_deterministic_and_identity_at_perm_zero():
    assert R.perm_key(1, 2, 3, 4) == R.perm_key(1, 2, 3, 4)
    assert R.perm_key(1, 2, 3, 4) != R.perm_key(1, 3, 3, 4)
    sig = np.linspace(-1, 1, 12)
    slots = np.arange(12)
    sc, _el = R.scores_bar(sig, slots, None, 0, 1, 0)
    assert np.allclose(sc, np.linspace(0, 1, 12) - 0.5)


# ------------------------------------------------------------------ engine vs reference


def toy_features(seed: int = 0, b: int = 60, k: int = 32, n: int = 40) -> dict:
    rng = np.random.default_rng(seed)
    sel = np.full((b, k), -1, dtype=np.int32)
    for i in range(b):
        sel[i, :30] = np.sort(rng.choice(n, 30, replace=False))
    SIG = rng.standard_normal((3, b, k))
    SIG[:, sel < 0] = np.nan
    SIG[0, 5, :4] = np.nan
    SG = np.abs(rng.standard_normal((b, k))) * 0.01 + 0.005
    BE = rng.uniform(0.5, 1.5, (b, k))
    SEC = rng.integers(0, 5, (b, k)).astype(np.int32)
    CLU = rng.integers(0, 12, (b, k)).astype(np.int32)
    day = (np.arange(b) // 6).astype(np.int32)
    is1d = (np.arange(b) % 6 == 0).astype(np.uint8)
    is7d = (np.arange(b) % 42 == 0).astype(np.uint8)
    nd = int(day[-1]) + 1
    return {"SIG": SIG, "sel": sel, "SG": SG, "BE": BE, "SEC": SEC, "CLU": CLU, "Rb": rng.standard_normal((b, n)) * 0.01,
            "Fb": rng.standard_normal((b, n)) * 1e-4, "Cb": rng.uniform(5e-4, 1e-3, (b, n)), "day_b": day, "is1d": is1d, "is7d": is7d,
            "btc": 3, "seg": (np.arange(nd) >= nd // 2).astype(np.uint8)}


@pytest.mark.skipif(not BIN.exists(), reason="atx-xsx not built")
def test_rust_engine_matches_python_reference(tmp_path: Path):
    z = toy_features()
    specs = np.array([(0, 0, 0, bk, wt, rb, ne, sg, sd) for sd in range(3) for bk in range(3) for wt in range(2) for rb in range(3)
                      for ne in range(3) for sg in range(2)], dtype=np.int32)
    files = {}
    for name, arr, dt in (("sig", z["SIG"], np.float64), ("sigma", z["SG"], np.float64), ("beta", z["BE"], np.float64),
                          ("sector", z["SEC"], np.int32), ("cluster", z["CLU"], np.int32), ("slots", z["sel"], np.int32),
                          ("ret", z["Rb"], np.float64), ("fund", z["Fb"], np.float64), ("cost", z["Cb"], np.float64),
                          ("day", z["day_b"], np.int32), ("is1d", z["is1d"], np.uint8), ("is7d", z["is7d"], np.uint8),
                          ("seg", z["seg"], np.uint8), ("specs", specs, np.int32)):
        p = tmp_path / f"{name}.bin"
        np.ascontiguousarray(arr.astype(dt)).tofile(p)
        files[name] = str(p)
    b, k = z["sel"].shape
    man = {"B": b, "K": k, "S": 3, "N": z["Rb"].shape[1], "D": len(z["seg"]), "n_spec": len(specs), "btc": 3, "min_names": 10,
           "files": files, "out": str(tmp_path)}
    (tmp_path / "m.json").write_text(json.dumps(man), encoding="utf-8")
    subprocess.run([str(BIN), "run", "--manifest", str(tmp_path / "m.json"), "--perms", "2", "--seed", "11"], check=True, capture_output=True)
    ns, nd = len(specs), len(z["seg"])
    act = np.fromfile(tmp_path / "actual.bin", dtype=np.float32).reshape(ns, nd, 3)
    st = np.fromfile(tmp_path / "stats_0_3.bin", dtype=np.float32).reshape(3, ns, 2, 4)
    for i in range(0, ns, 7):
        g, f, c = R.simulate(z, specs[i], 0, 11)
        assert np.allclose(np.c_[g, f, c], act[i], atol=1e-6)
        g2, f2, c2 = R.simulate(z, specs[i], 2, 11)
        lit = E.sharpe((g2 + f2 - c2)[z["seg"] == 0])
        mat = E.sharpe((g2 + f2 - c)[z["seg"] == 0])
        assert st[2, i, 0, 2] == pytest.approx(lit, abs=1e-3)
        assert st[2, i, 0, 0] == pytest.approx(mat, abs=1e-3)


# ------------------------------------------------------------------ spec table / stats


def test_spec_table_is_the_full_factorial():
    s = F.spec_table()
    assert len(s) == 5184 and len({tuple(r[:8]) for r in s}) == 5184
    one_bar = s[s[:, 2] == 1]
    skip_idx = one_bar[:, 8] % 3
    assert np.all(skip_idx[one_bar[:, 5] == 0] == 1) and np.all(skip_idx[one_bar[:, 5] > 0] == 2)
    assert np.all(s[s[:, 2] == 0, 8] % 3 == 0)


def test_dersimonian_laird_homogeneous_vs_heterogeneous():
    r = I.dersimonian_laird(np.array([0.05, 0.05, 0.05, 0.05]), np.array([0.01, 0.02, 0.01, 0.02]))
    assert r["I2"] == 0 and r["pooled"] == pytest.approx(0.05) and r["p"] < 1e-6
    h = I.dersimonian_laird(np.array([0.2, -0.2, 0.25, -0.25]), np.array([0.01] * 4))
    assert h["I2"] > 0.9 and abs(h["pooled"]) < 0.05 and h["p"] > 0.5


def test_deviation_coding_recovers_level_effects():
    specs = F.spec_table()
    rng = np.random.default_rng(1)
    eff = {d: rng.standard_normal(len(labs)) for d, (_, labs) in enumerate(E.DIMS)}
    eff = {d: v - v.mean() for d, v in eff.items()}
    y = 0.3 + sum(eff[d][specs[:, d]] for d in eff)
    X, levels, main_cols = E.design(specs)
    b = np.linalg.pinv(X) @ y
    e = E.level_effects(b, main_cols)
    want = np.concatenate([eff[d] for d in range(8)])
    assert np.allclose(e, want, atol=1e-10) and b[0] == pytest.approx(0.3)
    assert len(levels) == 25


def test_pbo_blocks_noise_vs_dominant():
    rng = np.random.default_rng(2)
    R0 = rng.standard_normal((480, 40)) * 0.01
    p_noise = E.pbo_blocks(R0, S=8)["pbo"]
    R1 = R0.copy()
    R1[:, 0] += 0.01
    p_dom = E.pbo_blocks(R1, S=8)["pbo"]
    assert 0.2 < p_noise < 0.8 and p_dom < 0.05
