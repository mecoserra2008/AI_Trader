"""SHMM-B: tier-B grid enumeration, objective / bootstrap helpers, and the tier-B engine options of atx-shmm-b (re-centre on
band exit / hourly, sigma_1d stop geometry, cap exit, inventory slope, band horizon) on synthetic 5m bars. The engine tests
run the release binary on a temporary manifest and are skipped when it is not built."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import polars as pl
import pytest

from ai_trader.research import shmm_b as B
from ai_trader.research import shmm_engine as E
from ai_trader.research import shmm_s1 as S1

BAR = 300_000
DAY = 86_400_000


def test_grid_size_labels_and_tier_a_geometry():
    cfgs = B.grid_configs()
    assert len(cfgs) == 4 * 3 * 3 * 3 * 2 * 5 * 4 == 4320
    assert len({B.label(c) for c in cfgs}) == 4320
    assert all(c["J"] == 2 and c["w_mu"] == 1.0 for c in cfgs)
    assert (2.5, 1.5) in B.GEOMS
    assert B.N_TIER_A + len(cfgs) == 4720
    ref = cfgs[1234]
    j = B.same_but(cfgs, ref, omega=0.5)
    assert cfgs[j]["omega"] == 0.5 and all(cfgs[j][k] == ref[k] for k in B.KEYS if k != "omega")
    lo, hi = B.batch_range(B.N_BATCH - 1)
    assert hi == 4320 and B.batch_range(0) == (0, 1080)


def test_o3_fast_matches_o3_vec():
    rng = np.random.default_rng(5)
    net = rng.normal(-0.5, 20.0, (50, 120))
    n = rng.integers(200, 400, 120).astype(float)
    assert np.allclose(B.o3_fast(net, n), S1.o3_vec(net, n))


def test_stationary_bootstrap_blocks():
    rng = np.random.default_rng(6)
    ix = np.concatenate([B.stationary_idx(400, rng) for _ in range(50)])
    assert ix.min() >= 0 and ix.max() < 400
    # mean run length of consecutive indices ~ the mean block (7) (wrap-around counts as consecutive)
    d = np.diff(ix.reshape(50, 400), axis=1)
    cont = (d == 1) | (d == -399)
    starts = (~cont).sum() + 50
    assert 5.5 < 50 * 400 / starts < 8.5


# ------------------------------------------------------------------ engine (atx-shmm-b) on synthetic bars


def _warm(n: int) -> np.ndarray:
    return np.array([1.0 + (0.001 if i % 2 == 0 else -0.001) if i < 288 else 1.0 for i in range(n)])


def _run(tmp_path, c, h, l, o=None, cfgs=(), name="t", bin_=None, tiers=None):
    bin_ = bin_ or E.BIN_B
    n = len(c)
    ts = np.arange(n, dtype=np.int64) * BAR
    o = c if o is None else o
    k5 = tmp_path / f"{name}.parquet"
    pl.DataFrame({"ts": ts, "open": o, "high": h, "low": l, "close": c, "turnover": np.full(n, 1e6), "volume": np.ones(n)}).write_parquet(k5)
    n_days = n // 288 + 2
    codes = tiers if tiers is not None else [5, 5] + [0] * (n_days - 2)   # default: days 0-1 active (series < 600 bars are skipped)
    tiers = tmp_path / "tiers.bin"
    tiers.write_bytes(bytes(codes[:n_days]))
    m = {"global": {"day0_ms": 0, "start_day": 0, "end_day": 10}, "n_days": n_days, "threads": 1, "tiers": str(tiers),
         "symbols": [{"sym": "SYN", "k5": str(k5), "funding": str(tmp_path / "none.parquet"), "tier_row": 0, "tick": 0.0001, "mu": [], "vr": [],
                      "gate": None, "gate_t0": 0, "windows": []}],
         "n_events": 0, "configs": [dict(cf, id=i, emit=True) for i, cf in enumerate(cfgs)], "out": str(tmp_path / name)}
    mp = tmp_path / f"{name}.manifest.json"
    mp.write_text(json.dumps(m), encoding="utf-8")
    subprocess.run([str(bin_), "run", "--manifest", str(mp)], check=True, capture_output=True)
    hdr = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
    daily = np.fromfile(tmp_path / f"{name}.daily.bin", dtype="<f8").reshape(hdr["n_cfg"], hdr["n_days"], hdr["nc"])
    return hdr, daily


def _tot(daily, ci, col):
    return float(daily[ci, :, E.COLS.index(col)].sum())


def _base(**kw):
    c = E.cfg(0, mode="grid", k=1.0, g=1.0, J=1, w_mu=0.0, q_long=1.0, q_short=1.0, omega=0.25, k_stop=50.0, drift_centre=False)
    c.update(kw)
    return c


def _sigma(c: np.ndarray) -> float:
    r = np.diff(np.log(c[:288]))
    s = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
    return max(max(s(r[-287:]), s(r[-48:])) * np.sqrt(12), 0.002)


needs_bin = pytest.mark.skipif(not E.BIN_B.exists(), reason="atx-shmm-b not built")


@needs_bin
def test_band_exit_and_hourly_recentre(tmp_path):
    n = 288 * 2 + 40
    c = _warm(n)
    i0 = 288 + 10
    c[i0:] = 1.10
    h, l = c.copy(), c.copy()
    h[i0 + 1:] = 1.10 * 1.03
    l[i0 + 1:] = 1.10 * 0.97
    _, d = _run(tmp_path, c, h, l, cfgs=[_base(), _base(rc="band"), _base(rc="1h")])
    assert _tot(d, 0, "fills") == 1.0                     # day-fixed grid: one short at the step, then stuck at its cap
    assert _tot(d, 1, "fills") > 20.0
    assert 5.0 < _tot(d, 2, "fills") < _tot(d, 1, "fills")


@needs_bin
def test_sigma_1d_stop_wider_than_tier_a_stop(tmp_path):
    n = 288 * 2 + 40
    c = _warm(n)
    sig = _sigma(c)
    i0 = 288 + 3
    h = c.copy()
    h[i0] = 1.015
    c[i0 + 1:] = np.exp(4.0 * sig)
    h[i0 + 1:] = c[i0 + 1:]
    o = c.copy()
    o[i0] = 1.0
    _, d = _run(tmp_path, c, h, c.copy(), o=o, cfgs=[_base(k_stop=2.0, q_long=0.0), _base(stop="sigma1d", m_stop=1.0, q_long=0.0)])
    assert _tot(d, 0, "stops") == 1.0 and _tot(d, 1, "stops") == 0.0
    assert _tot(d, 0, "fills") == 1.0 and _tot(d, 1, "fills") == 1.0


@needs_bin
def test_cap_exit_closes_and_keeps_quoting(tmp_path):
    n = 288 * 2 + 40
    c = _warm(n)
    i0 = 288 + 3
    h = c.copy()
    c[i0:] = 1.03
    h[i0:] = 1.03
    h[i0 + 4:] = 1.035
    h[i0] = 1.015
    c[i0] = 1.0
    o = c.copy()
    o[i0 + 1] = 1.02
    _, d = _run(tmp_path, c, h, c.copy(), o=o, cfgs=[_base(stop="capexit", q_long=0.0), _base(q_long=0.0)])
    assert _tot(d, 0, "stops") >= 1.0 and _tot(d, 0, "fills") >= 2.0
    assert _tot(d, 1, "stops") == 0.0 and _tot(d, 1, "fills") == 1.0
    a = d[0][d[0, :, 0] > 0]
    ix = E.COLS.index
    assert np.allclose(a[:, ix("net")], a[:, ix("spread")] + a[:, ix("markout")] + a[:, ix("inventory")] - a[:, ix("fees")] + a[:, ix("funding")]
                       - a[:, ix("exitcost")], atol=1e-9)


@needs_bin
def test_inventory_slope_raises_bid_when_short(tmp_path):
    n = 288 * 2 + 40
    c = _warm(n)
    sig = _sigma(c)
    i0 = 288 + 3
    h, l = c.copy(), c.copy()
    h[i0] = 1.015
    l[i0 + 3] = np.exp(-0.7 * sig)
    _, d = _run(tmp_path, c, h, l, cfgs=[_base(omega=0.0), _base(omega=0.5)])
    assert _tot(d, 0, "fills") == 1.0 and _tot(d, 1, "fills") == 2.0


@needs_bin
def test_band_horizon_scales_depth(tmp_path):
    n = 288 * 2 + 40
    c = _warm(n)
    sig = _sigma(c)
    h = c.copy()
    h[288 + 5] = np.exp(1.5 * sig)
    _, d = _run(tmp_path, c, h, c.copy(), cfgs=[_base(), _base(tau_h=4.0)])
    assert _tot(d, 0, "fills") == 1.0 and _tot(d, 1, "fills") == 0.0


@needs_bin
@pytest.mark.skipif(not E.BIN.exists(), reason="tier-A atx-shmm not built")
def test_tier_b_build_reproduces_tier_a_on_a_random_walk(tmp_path):
    rng = np.random.default_rng(7)
    n = 288 * 6
    lc = np.cumsum(rng.standard_t(4, n) * 0.004)
    c = np.exp(lc)
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.003, n)))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.003, n)))
    cfgs = [B.tier_a_chosen(0), B.tier_a_chosen(1, w_mu=0.0, k=1.0, g=0.5, J=3), E.cfg(2, mode="peg", k=1.5, J=1, q_long=1.0, q_short=1.0, omega=0.0,
                                                                                        drift_centre=False)]
    _, dA = _run(tmp_path, c, h, l, o=o, cfgs=cfgs, name="a", bin_=E.BIN, tiers=[5, 5, 5, 4, 6, 5, 5, 0])
    _, dB = _run(tmp_path, c, h, l, o=o, cfgs=cfgs, name="b", bin_=E.BIN_B, tiers=[5, 5, 5, 4, 6, 5, 5, 0])
    assert _tot(dB, 0, "fills") > 0 and _tot(dB, 1, "stops") >= 0
    for j, col in enumerate(E.COLS[:14]):
        if col == "markout":
            assert np.allclose(dA[:, :, j], dB[:, :, j] + dB[:, :, E.COLS.index("spread")], atol=1e-9)
        else:
            assert np.allclose(dA[:, :, j], dB[:, :, j], atol=1e-9, equal_nan=True), col
