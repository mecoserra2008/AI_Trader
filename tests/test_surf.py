"""SURF offline tests: density construction, rescaled forecasts, scoring rules and tests, segments (no lake, no network)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest
from scipy import stats as sst

from ai_trader.research.surf import data as sd
from ai_trader.research.surf import density as dn
from ai_trader.research.surf import models as md
from ai_trader.research.surf import scoring as sc


def test_flat_smile_is_lognormal():
    fv, d = dn.rnd_v(0.6, 0.0, 0.0)
    s = d["s"]
    ref = sst.norm.pdf(dn.V, -s / 2, 1)
    assert np.abs(fv - ref).max() < 1e-4
    assert d["neg_mass"] == 0.0


@pytest.mark.parametrize("atm,rr,bf", [(0.6, -0.05, 0.02), (0.5, 0.08, 0.03), (0.9, -0.15, 0.06), (0.35, -0.02, 0.005)])
def test_vv_pivots_and_martingale(atm, rr, bf):
    up, sp = dn.pivots(atm, rr, bf)
    assert np.allclose(dn.smile(up, atm, rr, bf), sp, atol=1e-10)
    fv, d = dn.rnd_v(atm, rr, bf)
    assert abs(fv.sum() * dn.DV - 1) < 1e-9
    # E_Q[S_T / F] = E_Q[e^u] = 1 (BL density of a martingale), up to grid / tail error
    s = d["s"]
    assert abs((np.exp(s * dn.V) * fv).sum() * dn.DV - 1) < 2e-3
    # skew sign follows the risk reversal
    m = (dn.V * fv).sum() * dn.DV
    sk = ((dn.V - m) ** 3 * fv).sum() * dn.DV
    assert np.sign(sk) == np.sign(rr)


def test_rnd_rescaled_density_integrates_and_scales():
    F, diag = dn.rnd_batch(np.array([0.6, 0.8]), np.array([-0.04, 0.03]), np.array([0.02, 0.025]))
    r = md.Rnd(7, F, diag, np.array([0.05, 0.0]))
    r.kappa = 0.6
    grid = np.linspace(-1.5, 1.5, 30001)
    for i in range(2):
        sub = md.Rnd.__new__(md.Rnd)
        sub.h, sub.kappa, sub.F, sub.C = 7, 0.6, F[[i] * len(grid)], r.C[[i] * len(grid)]
        sub.diag = {k: np.repeat(v[i], len(grid)) for k, v in diag.items()}
        sub.basis = np.repeat(r.basis[i], len(grid))
        dens = np.exp(sub.logpdf(grid))
        assert abs(np.nansum(dens) * (grid[1] - grid[0]) - 1) < 1e-3
    sdv = r.sd()
    # sd of the rescaled density = sqrt(kappa) x the RN sd
    r.kappa = 1.0
    assert np.allclose(sdv / r.sd(), math.sqrt(0.6))


def test_scoring_primitives():
    rng = np.random.default_rng(0)
    u = rng.uniform(size=2000)
    assert sc.berkowitz(u)["p"] > 0.001
    assert sc.berkowitz(np.clip(u * 0.5 + 0.25, 0, 1))["p"] < 1e-6       # too narrow PIT -> overdispersed model
    k = sc.kupiec(rng.uniform(size=1000) < 0.05, 0.05)
    assert k["p_pof"] > 0.001
    # CRPS on a grid vs the closed form for N(0, 1)
    y = np.array([-1.0, 0.3, 2.0])
    G = np.linspace(-14, 14, 4001)[None, :].repeat(3, axis=0)
    crps = sc.crps_grid(sst.norm.cdf(G), G, y)
    exact = y * (2 * sst.norm.cdf(y) - 1) + 2 * sst.norm.pdf(y) - 1 / math.sqrt(math.pi)
    assert np.allclose(crps, exact, atol=1e-4)
    # tick loss is minimised at the true quantile
    x = rng.standard_normal(20000)
    qs = np.linspace(-2.5, -0.8, 69)
    best = qs[np.argmin([sc.tick_loss(x, np.full_like(x, q), 0.05).mean() for q in qs])]
    assert abs(best - sst.norm.ppf(0.05)) < 0.06


def test_unit_t_and_fit_ct():
    rng = np.random.default_rng(1)
    nu = 5.0
    z = sst.t.rvs(nu, size=20000, random_state=rng) * math.sqrt((nu - 2) / nu)
    assert abs(z.std() - 1) < 0.05
    sdv = rng.uniform(0.02, 0.1, size=20000)
    c, nuh = md.fit_ct(sdv, z * sdv * math.sqrt(0.7))
    assert abs(c - 0.7) < 0.05 and 4.0 < nuh < 6.5
    lp = sc.t_unit_logpdf(np.linspace(-30, 30, 60001), 4.0)
    assert abs(np.exp(lp).sum() * 0.001 - 1) < 1e-3


def test_dm_holm_bh_verdicts():
    rng = np.random.default_rng(2)
    d = rng.standard_normal(1000) + 0.2
    t = sc.dm_one_sided(d, 7)
    assert t["mean"] > 0 and t["p_gt"] < 0.01 and t["lag"] >= 7
    h = sc.holm({"a": 0.01, "b": 0.02, "c": 0.5})
    assert h["a"] == pytest.approx(0.03) and h["b"] == pytest.approx(0.04) and h["c"] == pytest.approx(0.5)
    b = sc.bh({"a": 0.01, "b": 0.02, "c": 0.5})
    assert b["a"] == pytest.approx(0.03) and b["b"] == pytest.approx(0.03)
    assert sc.verdict_segment(0.1, 0.01, 0.99) == "supports"
    assert sc.verdict_segment(-0.1, 0.99, 0.01) == "contradicts"
    assert sc.block_verdict("supports", 0.1, 0.2, 0.8) == "inconclusive"
    assert sc.block_verdict("supports", 0.1, 0.01, 0.99) == "supports"
    assert sc.block_verdict("inconclusive", -0.1, 0.99, 0.01) == "contradicts"


def test_segments_purge_and_fit():
    def ms(*a):
        return int(datetime(*a, 8, tzinfo=UTC).timestamp() * 1000)

    o = np.array([ms(2023, 12, 24), ms(2023, 12, 25), ms(2026, 6, 23), ms(2026, 6, 24), ms(2026, 6, 30), ms(2026, 7, 1)])
    assert list(sd.segment(o, 7)) == ["fit", "is", "is", "", "", "ho"]
    assert list(sd.segment(o, 1)) == ["fit", "fit", "is", "is", "", "ho"]


def test_touch_reflection_and_quantile_grid():
    cdf = lambda x: sst.norm.cdf(x / 0.1)  # noqa: E731
    up, dn_ = md.touch_prob(cdf, np.array([0.1, 0.2]))
    assert np.allclose(up, 2 * (1 - sst.norm.cdf([1, 2]))) and np.allclose(up, dn_)
    G = md.rgrid(np.array([0.1]))
    q = md.quantile_grid(sst.norm.cdf(G / 0.1), G, 0.05)
    assert abs(q[0] - 0.1 * sst.norm.ppf(0.05)) < 1e-3


def test_pit_tick_paging_rule(monkeypatch, tmp_path):
    """The fetcher replica keeps paging past 3,000 when page boundaries repeat prints (dedup), like the real fetch."""
    import polars as pl

    from ai_trader.research.surf import pit_check as pc

    T = int(datetime(2025, 1, 2, 8, tzinfo=UTC).timestamp() * 1000)
    n = 5000
    ts = T - 1 - (np.arange(n) // 2) * 1000          # two prints per ms stamp -> boundary duplicates on each page
    df = pl.DataFrame({"ts": ts, "trade_id": np.arange(n), "instrument": ["BTC-3JAN25-100000-C"] * n, "price": [0.01] * n,
                       "mark": [0.01] * n, "iv": [50.0] * n, "index": [95000.0] * n, "side": [1] * n, "amount": [1.0] * n})
    (tmp_path / "btc").mkdir()
    df.write_parquet(tmp_path / "btc" / "2025-01-02.parquet")
    monkeypatch.setattr(pc, "TICKS", tmp_path)
    out = pc.tick_sample("BTC", datetime(2025, 1, 2).date(), T)
    assert 3000 <= len(out) < 4000 and (out["timestamp"] < T).all()
