"""GATEAUD (offline, synthetic data only): inference helpers, the D3 part statistic, the stop-cap replay stepper, first
passage, the trait statistic, the verdict rule and the later-read guards."""

from __future__ import annotations

import math
import numpy as np
import polars as pl
import pytest

from ai_trader.research.gateaud import cap, common as C, corr, d3, jmp, later, ptp, run


def test_t_tail_limits():
    from scipy import stats

    assert C.t_tail(4.0, 1e6) == pytest.approx(2 * stats.norm.sf(4.0), rel=1e-3)
    assert C.t_tail(4.0, 3.53) == pytest.approx(0.005507, rel=1e-3)
    assert C.t_tail(4.0, 2.8) > C.t_tail(4.0, 3.53)


def test_cluster_boot_ratio_constant():
    num = np.array([2.0, 4.0, 6.0, 8.0])
    den = num / 2.0
    d = C.cluster_boot_ratio(num, den, np.array([1, 1, 2, 3]), n_boot=50)
    assert np.allclose(d, 2.0)


def test_ratio_nw_share():
    r = C.ratio_nw(np.array([1, 2, 3, 4.0]), np.array([10, 10, 10, 10.0]), 2)
    assert r["share"] == pytest.approx(0.25)
    assert r["se"] >= 0


def test_mondays():
    m = C.mondays(C.ms(2026, 12, 1), C.ms(2026, 12, 29))
    assert [C.iso(int(x))[:10] for x in m] == ["2026-12-07", "2026-12-14", "2026-12-21", "2026-12-28"]


def _d3_panel(ratio_el: float, n_days: int = 10, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        for b in range(200):
            el = b < 50
            mu = 0.01
            y = float(rng.random() < mu * (ratio_el if el else 1.0))
            rows.append({"symbol": "X", "bin_ms": C.D3_A[0] + d * C.DAY + b * 300_000, "mu": mu, "y": y, "ratio": 3.0 if el else 1.0,
                         "elevated": el, "ok": True, "day": (C.D3_A[0] + d * C.DAY) // C.DAY, "lam": mu * (3.0 if el else 1.0), "self_rel": 1.0})
    return pl.DataFrame(rows)


def test_d3_part_stats_and_verdict():
    p = _d3_panel(6.0)
    s = d3.part_stats(p, C.D3_A[0], C.D3_A[0] + 10 * C.DAY, n_boot=300)
    assert s["ratio_el"] > 2 and s["pass"] and s["lb95"] > 1
    assert d3.verdict({"pass": True}, {"pass": True}) == "supports"
    assert d3.verdict({"pass": True, "fail_up": False}, {"pass": False, "fail_up": True}) == "inconclusive"
    assert d3.verdict({"fail_up": True}, {"fail_up": True}) == "contradicts"
    e = d3.part_stats(p.head(0), C.D3_A[0], C.D3_A[1])
    assert e["ratio_el"] is None and e["pass"] is False


def _stream(n4: int = 300, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    t0 = C.ms(2022, 1, 3)
    c1 = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n4 * 4)))
    ts = t0 + np.arange(n4 * 4) * C.H1
    o = np.r_[c1[0], c1[:-1]]
    h = np.maximum(o, c1) * (1 + np.abs(rng.normal(0, 0.003, len(c1))))
    lo = np.minimum(o, c1) * (1 - np.abs(rng.normal(0, 0.003, len(c1))))
    close_ms = t0 + (np.arange(n4) + 1) * 4 * C.H1
    close = c1[3::4]
    s = np.sin(np.arange(n4) / 9.0)
    return {"symbols": ["X"], "data": {"X": {"close_ms": close_ms, "close": close, "sigma": np.full(n4, 0.02), "s": s,
                                              "path": {"ts": ts, "o": o, "h": h, "l": lo, "c": c1}}}}


def test_stepper_equals_walk():
    from ai_trader.agent.trend_sleeves import walk

    st = _stream()
    d = st["data"]["X"]
    for k in (1.0, 2.5, 4.0):
        ref = walk(d["close_ms"], d["close"], d["s"], d["sigma"], d["path"], stop_k_=k)["trades"]
        sp = cap.Stepper("X", d, int(d["close_ms"][0]))
        sp.advance(int(d["close_ms"][-1]) + 1, lambda _t, kk=k: kk)
        assert [(r["entry_ms"], r["exit_ms"], r["why"]) for r in ref] == [(m["entry_ms"], m["exit_ms"], m["why"]) for m in sp.trades]
        assert all(m["mae_sigma"] >= 0 for m in sp.trades)
        assert all(m["mae_sigma"] < k + 1e-9 for m in sp.trades if m["why"] == "signal")


def test_cap_statistic_first_monday():
    path = [{"monday_ms": C.ms(2022, 1, 10), "n_winners": 100, "cap": 3.9}, {"monday_ms": C.ms(2022, 1, 17), "n_winners": 160, "cap": 3.2},
            {"monday_ms": C.ms(2022, 1, 24), "n_winners": 200, "cap": 3.0}]
    tr = pl.DataFrame({"entry_ms": [C.ms(2022, 1, 5)] * 12, "exit_ms": [C.ms(2022, 1, 6)] * 12, "net_r": [1.0] * 12, "mae_sigma": np.linspace(0.1, 3.0, 12)})
    truth = pl.DataFrame({"entry_ms": [C.ms(2022, 1, 5)] * 12, "net_r6": [1.0] * 12, "mae6_sigma": np.linspace(0.5, 5.0, 12)})
    s = cap.statistic(path, tr, truth, n_target=150)
    assert s["cap"] == 3.2 and s["reached_target"] and s["gap"] == pytest.approx(np.quantile(np.linspace(0.5, 5.0, 12), 0.9) - 3.2)


def test_ptp_first_passage(monkeypatch):
    # a path that rises 3 % in the first hour after the origin then falls: long target at +m d hit first
    o = C.ms(2022, 3, 1)
    ts = np.arange(o - 2 * C.DAY, o + 60 * C.DAY, C.H1)
    cl = np.full(len(ts), 100.0)
    hi, lo = cl.copy(), cl.copy()
    i = int(np.searchsorted(ts, o))
    hi[i] = 103.0
    lo[i + 5] = 90.0
    bars = pl.DataFrame({"ts": ts, "high": hi, "low": lo, "close": cl})
    monkeypatch.setattr(ptp, "bars5", lambda sym, as_of=None, freq="1h": bars)
    ev = np.arange(o - 8 * 4 * C.H1, o + 8 * 4 * C.H1, 4 * C.H1)
    monkeypatch.setattr(ptp, "zs", lambda sym, freq: {"ev": ev, "sig": np.full(len(ev), 0.01)})
    df = ptp.outcomes("X", o, o + 1)
    long_ = df.filter((pl.col("side") == 1) & (pl.col("k") == 1.5) & (pl.col("m") == 1.5))
    short = df.filter((pl.col("side") == -1) & (pl.col("k") == 1.5) & (pl.col("m") == 1.5))
    assert long_["y"][0] == 1.0 and short["y"][0] == 0.0
    assert set(df["p"].unique().round(6).to_list()) == {round(1 / 2.5, 6), round(1 / 3, 6), 0.25}


def test_ptp_tie_is_stop(monkeypatch):
    o = C.ms(2022, 3, 1)
    ts = np.arange(o - 2 * C.DAY, o + 60 * C.DAY, C.H1)
    cl = np.full(len(ts), 100.0)
    hi, lo = cl.copy(), cl.copy()
    i = int(np.searchsorted(ts, o))
    hi[i], lo[i] = 160.0, 60.0
    monkeypatch.setattr(ptp, "bars5", lambda sym, as_of=None, freq="1h": pl.DataFrame({"ts": ts, "high": hi, "low": lo, "close": cl}))
    ev = np.arange(o - 8 * 4 * C.H1, o + 8 * 4 * C.H1, 4 * C.H1)
    monkeypatch.setattr(ptp, "zs", lambda sym, freq: {"ev": ev, "sig": np.full(len(ev), 0.01)})
    df = ptp.outcomes("X", o, o + 1)
    assert (df["res"] == "tie").all() and (df["y"] == 0.0).all()


def test_pearson_cols_matches_numpy():
    rng = np.random.default_rng(3)
    y = rng.normal(size=500)
    X = np.c_[y + rng.normal(size=500), rng.normal(size=500)]
    X[::7, 0] = np.nan
    r, n = corr._pearson_cols(X, y, 30)
    ok = np.isfinite(X[:, 0])
    assert r[0] == pytest.approx(np.corrcoef(X[ok, 0], y[ok])[0, 1])
    assert n[0] == ok.sum()


def test_stress_flags_point_in_time():
    R = np.zeros((3000, 1))
    R[:, 0] = np.random.default_rng(0).normal(0, 0.01, 3000)
    P = {"R": R}
    f1 = corr.stress_flags(P)
    R2 = R.copy()
    R2[2500:, 0] *= 50          # a future shock must not change earlier flags
    f2 = corr.stress_flags({"R": R2})
    assert (f1[:2500] == f2[:2500]).all()


def test_trait_stat_persistent():
    rng = np.random.default_rng(5)
    rows = []
    for i in range(40):
        lam = float(np.exp(rng.normal(0, 0.7)))
        for part in ("A", "B"):
            rows.append({"symbol": f"C{i}", "part": part, "bins": 5000, "jumps": int(rng.poisson(60 * lam)), "btc_jumps": 60, "part_bins": 5000})
    s = jmp.trait_stat(pl.DataFrame(rows), n_boot=200)
    assert s["spearman"] > 0.6 and s["coins"] >= 30


def _R(cap_p=0.01, corr_s=0.4) -> dict:
    seg_cap = {"stat": {"cap": 3.0, "gap": 1.0}, "boot": {"p": cap_p, "p_opp": 0.9}, "pass_point": True}
    seg_corr = {"p": 0.001, "pass": corr_s >= 0.3, "fail": False}
    k4 = {"p": 0.5, "direction": "over", "inside_band": False}
    seg_nu = {"k4": k4}
    seg_ptp = {"p": 0.6, "direction": "under", "inside_band": True}
    return {"d3": {"verdict": "inconclusive", "A": {"p_le1": 0.2}, "B": {"p_le1": 0.01}},
            "cap": {"IS": seg_cap, "HO": seg_cap}, "corr": {"IS": seg_corr, "HO": seg_corr},
            "nu": {"4h": {"IS": seg_nu, "HO": seg_nu}, "1d": {"IS": seg_nu, "HO": seg_nu}},
            "jmp": {"stat": {"p": 1.0, "spearman": 0.2, "top_tercile_B_ratio_to_btc": 1.0, "fail": False}},
            "ptp": {"IS": seg_ptp, "HO": seg_ptp}}


def test_verdict_rule():
    V = run.verdicts(_R())
    assert V["H-AUD-CAP"]["overall"] == "supports"
    assert V["H-AUD-CORR"]["overall"] == "supports"
    assert V["H-AUD-PTP"]["llm_in_sample"] == "contradicts" and V["H-AUD-PTP"]["overall"] == "contradicts"
    assert V["H-TRT-JMP"]["clean_holdout"] == "inconclusive"
    assert V["H-AUD-NU"]["overall"] == "inconclusive"
    assert V["H-AUD-D3"]["p"] == 0.2
    # Holm: a raw 0.02 among five secondaries is not enough
    V2 = run.verdicts(_R(cap_p=0.02))
    assert V2["H-AUD-CAP"]["p_holm"]["IS"] > 0.02


def test_later_guards():
    from datetime import timedelta

    for name, d in later.READ_DATES.items():
        with pytest.raises(later.TooEarly):
            later.guard(name, d - timedelta(days=1))
        later.guard(name, d)


def test_read_dates_match_registry_text():
    import yaml

    from ai_trader.core.config import load

    txt = (load().root / "research" / "hypotheses_pending" / "GATEAUD.yaml").read_text(encoding="utf-8")
    reg = yaml.safe_load("hypotheses:" + chr(10) + txt)["hypotheses"]
    for name, hid in later.IDS.items():
        assert str(later.READ_DATES[name]) in reg[hid]["test"]


def test_norm_sf():
    assert C.norm_sf(0.0) == pytest.approx(0.5)
    assert C.norm_sf(1.6448536) == pytest.approx(0.05, abs=1e-6)
    assert math.isfinite(C.nw_se_mean(np.arange(10.0), 3))
