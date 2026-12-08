"""ECON gate: proof that the battery catches the classic spurious cases and passes a genuine one."""

from datetime import date, timedelta

import numpy as np
import pytest

from ai_trader.research import econ_gate as G


def _dates(n: int, start: date = date(2020, 1, 1)) -> list[date]:
    return [start + timedelta(days=i) for i in range(n)]


# ---------------------------------------------------------------- 1. spurious regression: two independent random walks

def test_independent_random_walks_flagged_spurious():
    n_naive, n_fail, n_spur = 0, 0, 0
    seeds = range(10)
    for s in seeds:
        rng = np.random.default_rng(100 + s)
        n = 600
        y = np.cumsum(rng.standard_normal(n))
        x = np.cumsum(rng.standard_normal(n))
        spec = G.GateSpec(name="rw_vs_rw", n_boot=49, n_placebo=49, mechanism="none: simulated")
        card = G.predictive_gate(y, x, spec, feature_names=["rw_x"], dates=_dates(n), run_breaks=False)
        n_naive += card["inference"]["p_naive"] < 0.05  # the trap: the naive regression looks "significant"
        n_fail += card["verdict"] == "fail"
        n_spur += any(f.startswith("spurious_regression") for f in card["stationarity"]["balance"]["flags"])
    assert n_naive >= 5  # Granger-Newbold: most independent random-walk pairs "reject" at 5%
    assert n_fail == len(seeds)  # the gate fails every one of them
    assert n_spur >= 8  # and names the reason (two I(1) series without cointegration)


def test_unbalanced_regression_flagged():
    rng = np.random.default_rng(11)
    n = 800
    y = rng.standard_normal(n)  # I(0) target (returns)
    x = np.cumsum(rng.standard_normal(n))  # I(1) regressor (a price level)
    card = G.predictive_gate(y, x, G.GateSpec(name="unbalanced", n_boot=49, n_placebo=49), feature_names=["level"], run_breaks=False)
    assert "unbalanced:level" in card["stationarity"]["balance"]["flags"]
    assert card["verdict"] == "fail"


# ---------------------------------------------------------------- 2. overlapping-horizon t-stat inflation

def _overlap_case(seed: int, n: int = 1500, h: int = 20):
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(n + 2 * h)
    rows = np.arange(h, n + h)
    c = np.concatenate([[0.0], np.cumsum(r)])
    x = c[rows + 1] - c[rows + 1 - h]  # past h-period return, known at row t
    y = G.forward_sum(r, rows, h)  # next h-period return: overlaps with its neighbours
    return y, x, r, rows


def test_overlap_inflation_is_deflated():
    h = 20
    rej_naive, rej_gate = 0, 0
    ratios = []
    n_sim = 120
    for s in range(n_sim):
        y, x, _, _ = _overlap_case(s, h=h)
        D = np.column_stack([np.ones(len(y)), x])
        inf = G.inference(y, D, 1, horizon=h, step=1)
        rej_naive += inf["p_naive"] < 0.05
        rej_gate += inf["p_inference"] < 0.05
        ratios.append(abs(inf["t_naive"]) / max(abs(inf["t_hh"]), 1e-9))
    # with h = 20 overlapping labels the naive t rejects a true null far too often (~50-60%) ...
    assert rej_naive / n_sim > 0.3
    # ... the gate's HAC / Hansen-Hodrick inference is close to the nominal 5%
    assert rej_gate / n_sim < 0.15
    assert np.median(ratios) > 2.0  # the deflation is of order sqrt(2h/3)


def test_overlap_card_fails_null_and_reports_deflation():
    y, x, r, rows = _overlap_case(3)
    spec = G.GateSpec(name="overlap_null", horizon=20, step=1, n_boot=199, n_placebo=199, expected_sign=1)
    card = G.predictive_gate(y, x, spec, feature_names=["past_ret"], dates=_dates(len(y)), ret=r, rows=rows)
    inf = card["inference"]
    assert inf["overlap_L"] == 19 and inf["hh_lag"] == 19 and inf["nw_lag"] >= 38
    assert abs(inf["t_naive"]) > abs(inf["t_hh"])
    assert card["verdict"] == "fail"
    assert "p" in card["placebo"]["sign_randomised"]


# ---------------------------------------------------------------- 3. a genuine AR(1)-predictable series passes

def test_ar1_predictable_passes():
    rng = np.random.default_rng(5)
    n, phi = 1600, 0.3
    e = rng.standard_t(5, n) / np.sqrt(5 / 3)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = phi * r[t - 1] + e[t]
    rows = np.arange(0, n - 1)
    x = r[rows]
    y = G.forward_sum(r, rows, 1)
    spec = G.GateSpec(name="ar1", horizon=1, step=1, expected_sign=1, n_boot=199, n_placebo=199,
                      mechanism="simulated: slow information diffusion")
    card = G.predictive_gate(y, x, spec, feature_names=["r_t"], dates=_dates(len(y)), ret=r, rows=rows)
    ch = card["checks"]
    # house rule: ADF and KPSS must both agree; a true I(0) can still draw a KPSS rejection ~5% of the time (warn, not fail)
    assert ch["stationarity"] in ("pass", "warn")
    assert not [f for f in card["stationarity"]["balance"]["flags"] if f.startswith(("unbalanced", "spurious"))]
    assert ch["inference"] == "pass" and ch["bootstrap"] == "pass" and ch["placebo"] == "pass"
    assert ch["stability"] == "pass"
    assert card["verdict"] in ("pass", "pass_with_warnings")
    assert card["stability"]["ic_half_life"] is not None and card["stability"]["ic_half_life"] <= 3
    fam = G.finalize_family({"ar1": card})
    assert fam["ar1"]["multiple_testing"]["p_holm"] < 0.05
    assert fam["ar1"]["checks"]["multiple_testing"] == "pass"


# ---------------------------------------------------------------- components

def test_bai_perron_finds_planted_break():
    rng = np.random.default_rng(1)
    n = 300
    y = rng.standard_normal(n) + np.where(np.arange(n) >= 180, 1.0, 0.0)
    bp = G.bai_perron(y, np.ones((n, 1)), max_breaks=3)
    assert bp["m"][1]["significant"]
    assert abs(bp["m"][1]["breaks"][0] - 180) <= 6
    assert bp["bic_m"] >= 1


def test_bai_perron_no_break_on_noise():
    rng = np.random.default_rng(2)
    y = rng.standard_normal(300)
    bp = G.bai_perron(y, np.ones((300, 1)))
    assert not bp["UDmax_significant"]


def test_cusum_detects_mean_shift():
    rng = np.random.default_rng(3)
    n = 400
    y = rng.standard_normal(n) + np.where(np.arange(n) >= 200, 1.2, 0.0)
    c = G.cusum_tests(y, np.ones((n, 1)))
    assert c["cusum_break"]


def test_holm_and_romano_wolf():
    adj = G.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    rng = np.random.default_rng(4)
    tb = rng.standard_normal((2000, 3))
    p = G.romano_wolf(np.array([4.0, 0.2, 2.5]), tb)
    assert p[0] < 0.01 and p[1] > 0.3 and p[2] < 0.05
    assert p[2] >= p[0]


def test_stationary_bootstrap_indices():
    rng = np.random.default_rng(0)
    ix = G.stationary_bootstrap_idx(500, 10, rng)
    assert ix.min() >= 0 and ix.max() < 500
    runs = np.mean(np.diff(ix) % 500 == 1)
    assert 0.8 < runs < 0.97  # mean block ~10 -> ~90% continuations


def test_pbo_noise_and_dsr():
    rng = np.random.default_rng(9)
    M = rng.standard_normal((800, 20)) * 0.01
    p = G.pbo_cscv(M, blocks=10)
    assert 0.2 < p["pbo"] < 0.9
    d = G.deflated_sharpe(M[:, 0] + 0.002, n_trials=1000, var_sr=0.0025)
    assert d["dsr"] < d["psr0"]


def test_strategy_gate_runs_with_placebos():
    rng = np.random.default_rng(12)
    T, K = 900, 5
    R = rng.standard_normal((T, K)) * 0.02
    trend = np.cumsum(rng.standard_normal(T)) * 0.001
    R += np.diff(np.r_[0, trend])[:, None] * 5
    P = np.sign(np.r_[np.zeros((1, K)), np.cumsum(R, axis=0)[:-1]] - np.r_[np.zeros((20, K)), np.cumsum(R, axis=0)[:-20]][:T])
    pnl = np.nanmean(P * R, axis=1)
    card = G.strategy_gate(pnl, G.GateSpec(name="toy_trend", n_boot=99, n_placebo=99, n_trials=10), dates=_dates(T),
                           positions=P, returns=R, variants=np.column_stack([pnl, rng.standard_normal((T, 3)) * 0.01]))
    assert card["kind"] == "strategy"
    assert "p_shift" in card["placebo"] and "pbo" in card["multiple_testing"]
    assert card["verdict"] in ("pass", "pass_with_warnings", "fail")


# ---------------------------------------------------------------- panels: clustering by time (Driscoll-Kraay)

def test_panel_common_shocks_deflated_by_driscoll_kraay():
    K, T, n_sim = 15, 300, 80
    rej_naive = rej_dk = 0
    t_ids = np.repeat(np.arange(T), K)
    for s in range(n_sim):
        rng = np.random.default_rng(1000 + s)
        f, g = rng.standard_normal(T), rng.standard_normal(T)
        x = np.repeat(f, K) + 0.2 * rng.standard_normal(T * K)  # a market-wide feature
        y = np.repeat(g, K) + 0.5 * rng.standard_normal(T * K)  # a market-wide target, independent of the feature
        D = np.column_stack([np.ones(T * K), x])
        inf = G.inference(y, D, 1, 1, 1, 0, t_ids)
        rej_naive += inf["p_naive"] < 0.05
        rej_dk += inf["p_inference"] < 0.05
    assert rej_naive / n_sim > 0.4  # pooled OLS counts 15 copies of one shock as 15 observations
    assert rej_dk / n_sim < 0.15


def test_panel_gate_passes_genuine_effect():
    K, T = 8, 400
    rng = np.random.default_rng(21)
    t_ids = np.tile(np.arange(T), K)
    g_ids = np.repeat(np.arange(K), T)
    x = rng.standard_normal(T * K)
    c = rng.standard_normal(T * K)
    y = 0.3 * x + 0.5 * c + rng.standard_normal(T * K) + np.tile(rng.standard_normal(T), K)
    ds = _dates(T)
    card = G.predictive_gate(y, x, G.GateSpec(name="panel", expected_sign=1, target_kind="vol", n_boot=99, n_placebo=99),
                             feature_names=["x"], controls=c, control_names=["c"], dates=[ds[t] for t in t_ids],
                             time_ids=t_ids, group_ids=g_ids)
    assert card["panel"] and card["inference"]["panel"]
    assert card["checks"]["inference"] == "pass" and card["checks"]["placebo"] == "pass" and card["checks"]["bootstrap"] == "pass"
    assert card["stationarity"]["target"]["order"] in (0, "ambiguous")  # the shared component can trip KPSS in every group at once
    assert not [f for f in card["stationarity"]["balance"]["flags"] if f.startswith(("unbalanced", "spurious"))]
