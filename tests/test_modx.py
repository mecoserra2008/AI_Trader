"""Tests for the MODX harness and stage-1 models (synthetic data only)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from ai_trader.research.modx import harness as H
from ai_trader.research.modx import models as Mo


def _ms(y, m=1, d=1):
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000)


def test_walk_forward_purge_and_holdout():
    day = 86_400_000
    lab = np.arange(_ms(2024), _ms(2026, 12, 1), day)            # label time per origin row
    folds = H.walk_forward(lab, [datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)], horizon=1, embargo=2, min_train=100)
    names = [f.name for f in folds]
    assert names == ["wf0", "wf1", "holdout"]
    for f in folds:
        assert f.train.max() < f.test.min() - 1 - 2 + 1          # purge horizon + embargo
        assert (lab[f.train] < lab[f.test].min()).all()
        if f.segment == "llm_in_sample":
            assert (lab[f.test] < H.CUTOFF_MS).all()
        else:
            assert (lab[f.test] >= H.CUTOFF_MS).all() and (lab[f.train] < H.CUTOFF_MS).all()


def test_cpcv_excludes_holdout_and_purges():
    lab = np.arange(1000) * 1000 + H.CUTOFF_MS - 800_000         # last 200 rows are holdout
    folds = H.cpcv_paths(1000, 6, 2, horizon=3, embargo=5, label_ms=lab)
    assert len(folds) == 15
    for f in folds:
        assert (lab[f.test] < H.CUTOFF_MS).all() and (lab[f.train] < H.CUTOFF_MS).all()
        assert len(np.intersect1d(f.train, f.test)) == 0


def test_mixture_logpdf_cdf_match_scipy():
    from scipy import stats

    y = np.array([-1.0, 0.0, 2.5])
    g = H.gaussian(np.zeros(3), np.ones(3))
    assert np.allclose(g.logpdf(y), stats.norm.logpdf(y))
    t = H.student(np.zeros(3), np.ones(3), 5.0)
    assert np.allclose(t.cdf(y), stats.t.cdf(y, 5))
    mix = H.Mixture(np.array([[0.3, 0.7]] * 3), np.array([[0.0, 1.0]] * 3), np.array([[1.0, 2.0]] * 3), np.array([[np.inf, 4.0]] * 3))
    ref = np.log(0.3 * stats.norm.pdf(y) + 0.7 * stats.t.pdf((y - 1) / 2, 4) / 2)
    assert np.allclose(mix.logpdf(y), ref)
    assert np.allclose(mix.p_up(), 1 - (0.3 * stats.norm.cdf(0) + 0.7 * stats.t.cdf(-0.5, 4)))


def test_scores_and_tests():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=5000)
    y = (rng.uniform(size=5000) < p).astype(float)
    r = H.reliability(p, y)
    assert r["ece"] < 0.03 and abs(r["brier"] - (r["rel"] - r["res"] + r["unc"])) < 0.01
    u = rng.uniform(size=3000)
    ph = H.pit_hist(u)
    assert ph["ks_p"] > 0.01 and ph["berkowitz_p"] > 0.01
    d = rng.normal(0.1, 1, 2000)
    dm = H.diebold_mariano(d)
    assert dm["p_gt0"] < 0.01
    hp = H.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert hp["a"] == pytest.approx(0.03) and hp["b"] == pytest.approx(0.08) and hp["c"] == pytest.approx(0.5)


def test_pbo_detects_noise_vs_signal():
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(400, 20))
    assert H.pbo_cscv(noise, 10)["pbo"] > 0.2
    sig = noise.copy()
    sig[:, 3] += 0.8
    assert H.pbo_cscv(sig, 10)["pbo"] < 0.05


def test_dsr_and_bootstrap():
    rng = np.random.default_rng(2)
    x = rng.normal(0.2, 1, 500)
    d = H.dsr(x, 10, 0.001)
    assert 0.9 < d["dsr"] <= 1.0
    b = H.block_bootstrap_mean(x, np.arange(500) // 3, n_boot=500)
    assert b["p_le0"] < 0.01


def test_assumption_checks():
    rng = np.random.default_rng(3)
    rw = np.cumsum(rng.normal(size=800))
    assert not H.adf_kpss(rw)["stationary"]
    assert H.adf_kpss(rng.normal(size=800))["stationary"]
    c = H.series_checks(rng.standard_t(3, size=3000))
    assert c["jb_p"] < 0.01 and 1.5 < c["hill_alpha"] < 5
    assert H.min_frac_d(rw) > 0


def _sim_hmm(T=3000, seed=0):
    rng = np.random.default_rng(seed)
    A = np.array([[0.98, 0.02], [0.05, 0.95]])
    s = np.zeros(T, int)
    for t in range(1, T):
        s[t] = rng.choice(2, p=A[s[t - 1]])
    sd = np.array([0.5, 2.0])
    return rng.standard_t(5, size=T) * sd[s] * np.sqrt(3 / 5), s


def test_hmm_recovers_states_and_filters_causally():
    o, s = _sim_hmm()
    m = Mo.HMM(K=2, dist="t", n_starts=3, seed=1).fit(o[:2000])
    assert m.sd[0] < m.sd[1] and abs(m.sd[1] / m.sd[0] - 4) < 1.5
    filt = m.filtered(o)
    acc = np.mean((filt[:, 1] > 0.5) == (s == 1))
    assert acc > 0.85
    # causality: changing the future does not change past filtered probabilities
    o2 = o.copy()
    o2[2500:] *= 10
    assert np.allclose(m.filtered(o2)[:2500], filt[:2500])
    mix, ex = m.predict(o)
    assert np.isfinite(mix.logpdf(o)).all() and "filt" in ex
    g = Mo.HMM(K=2, dist="g", n_starts=3, seed=1).fit(o[:2000])
    assert m.info["llf"] > g.info["llf"]                       # t emissions fit t data better


def test_kim_filter_and_fit():
    rng = np.random.default_rng(4)
    T = 1500
    s = (np.sin(np.arange(T) / 80) > 0.3).astype(int)
    mu = np.cumsum(rng.normal(0, 0.02, T))
    y = mu + rng.normal(size=T) * np.where(s == 1, 2.0, 0.6)
    m = Mo.KimSwitchingLL(n_starts=2, maxiter=15, seed=0).fit(y[:1000])
    assert m.info["R"][0] < m.info["R"][1]
    mix, ex = m.predict(y)
    assert mix.w.shape == (T, 4) and np.allclose(mix.w.sum(1), 1)
    y2 = y.copy()
    y2[1200:] += 50
    mix2, _ = m.predict(y2)
    assert np.allclose(mix2.m[:1199], mix.m[:1199])


def test_kalman_models_shapes_and_causality():
    rng = np.random.default_rng(5)
    T = 600
    o = rng.normal(size=T) + 0.1
    X = np.c_[np.ones(T), np.r_[np.nan, o[:-1]]]
    for m in [Mo.LocalLevel("mle"), Mo.LocalLevel("fixed"), Mo.TVBeta("fixed"), Mo.TVBeta("mle")]:
        m.fit(o[:400], X[:400])
        mix, ex = m.predict(o, X)
        assert mix.m.shape == (T, 1) and np.isfinite(mix.m[:-1]).all()
        o2 = o.copy()
        o2[500:] = 99
        mix2, _ = m.predict(o2, np.c_[np.ones(T), np.r_[np.nan, o2[:-1]]])
        assert np.allclose(mix2.m[:499], mix.m[:499])
    p = np.cumsum(rng.normal(0.01, 1, T))
    m = Mo.LocalLinearTrend("fixed").fit(p[:400])
    mix, ex = m.predict(p)
    assert np.isfinite(ex["drift"][:-1]).all()


def test_stage2_scale_models_causal_and_sane():
    from ai_trader.research.modx import models2 as M2

    rng = np.random.default_rng(7)
    T = 1500
    r = rng.standard_t(5, T) * 0.01
    for m in (M2.GARCHt(), M2.MSGARCHt(n_starts=2, maxiter=10)):
        m.fit(r[:1000])
        mix, _ = m.predict(r)
        r2 = r.copy()
        r2[1200:] *= 10
        mix2, _ = m.predict(r2)
        assert np.allclose(mix.s[:1199], mix2.s[:1199]) and np.isfinite(mix.logpdf(r)).all()
    kt = M2.KalmanT(Mo.LocalLevel("fixed")).fit(rng.standard_t(4, 800))
    assert 3.0 <= kt.nu < 30


def test_sticky_prior_lengthens_durations():
    o, _ = _sim_hmm(T=2000, seed=3)
    a = Mo.HMM(2, "g", n_starts=2, seed=1).fit(o)
    b = Mo.HMM(2, "g", n_starts=2, seed=1, kappa_frac=0.2).fit(o)
    assert min(b.info["durations"]) >= min(a.info["durations"])


def test_calibrator_choice_and_cells():
    from ai_trader.research.modx import stage2_clf as C

    rng = np.random.default_rng(8)
    p = rng.uniform(0.3, 0.7, 2000)
    y = (rng.uniform(size=2000) < 0.5 + 0.5 * (p - 0.5)).astype(float)
    name, fn, sc = C.choose_calibrator(p, y)
    assert name in sc and np.all((fn(p) > 0) & (fn(p) < 1))
    assert len(C.cells()) == 43 and C.family("QDA-rg") == "nonlinear" and C.family("LOGIT-L2-rg-nostack") == "linear"
