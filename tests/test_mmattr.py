"""MMATTR: P&L attribution of the weekend close-anchored MM (pure helpers + artefact consistency when present)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from ai_trader.research import mmattr_data as md
from ai_trader.research import mmattr_eval as me


def _spec(p_ref=100.0, lot=0.1, k=1.0):
    return {"p_ref": p_ref, "lot_qty": lot, "start_ms": 0, "end_ms": 45 * 3_600_000, "sigma": 0.0003, "taker_fee": 0.000275,
            "_meta": {"p_scale": k}}


def _fills(rows):
    return pd.DataFrame(rows, columns=["variant", "ts", "side", "price", "qty", "kind", "mid0", "clamped"])


def test_decompose_identity_and_signs():
    # sold 1 lot at 101 (above P_ref 100), bought 1 lot at 99; flat at T_e -> edge = 2 lots-points, drift 0
    f = _fills([[md.ENGINE, 1, -1, 101.0, 0.1, "through", 100.9, 0], [md.ENGINE, 2, 1, 99.0, 0.1, "queue", 99.1, 0],
                ["TT_250_1m", 1, -1, 101.0, 0.1, "through", 100.9, 0]])
    net = 0.2
    d = md.decompose(_spec(), f, net, m_te=100.5)
    assert d["edge_ref"] == pytest.approx(0.2)
    assert d["drift"] == 0.0
    assert d["exit"] == pytest.approx(0.0)
    assert d["buys_lots"] == pytest.approx(1.0) and d["sells_lots"] == pytest.approx(1.0)
    # one-way short at 101, T_e mid 102 (ran): drift negative; exit row's mid overrides m_te; price scale divides USD
    f2 = _fills([[md.ENGINE, 1, -1, 101.0, 0.1, "through", 100.9, 0], [md.ENGINE, 9, 1, 102.05, 0.1, "exit", 102.0, 0]])
    net2 = 0.1 * (101.0 - 102.05) - 0.1 * 102.05 * 0.000275
    d2 = md.decompose(_spec(k=2.0), f2, net2 / 2.0, m_te=np.nan)
    assert d2["m_te"] == 102.0
    assert d2["edge_ref"] == pytest.approx(0.1 * 1.0 / 2.0)
    assert d2["drift"] == pytest.approx(-0.1 * 2.0 / 2.0)
    assert d2["edge_ref"] + d2["drift"] + d2["exit"] == pytest.approx(net2 / 2.0)
    assert d2["exit"] < 0


def test_classify():
    assert md.classify(0, 0, 0, 0) == "no_fill"
    assert md.classify(1, 1, 2, 0) == "two_way"
    assert md.classify(0, 1, 1.0, -0.5) == "one_way_reverted"
    assert md.classify(1, 0, 1.0, -1.5) == "one_way_ran"


def test_gini():
    assert md.gini_signed([1, 1, 1, 1]) == pytest.approx(0.0)
    assert md.gini_signed([0, 0, 0, 4]) == pytest.approx(0.75)
    g = md.gini_signed([-3, -1, 2, 5, 10])
    assert 0 <= g <= 1
    assert md.gini_pos([1, 1, 1]) == pytest.approx(0.0)
    assert np.isnan(md.gini_pos([-1, 2]))
    x = np.random.default_rng(0).normal(size=40)
    s = np.sum(np.abs(x[:, None] - x[None, :]))
    assert md.gini_signed(x) == pytest.approx(s / (2 * len(x) * np.abs(x).sum()))


def test_vr2_and_hurst():
    rng = np.random.default_rng(1)
    r = rng.normal(size=20_000)
    assert md.vr2(r) == pytest.approx(1.0, abs=0.03)
    assert md.hurst_aggvar(r) == pytest.approx(0.5, abs=0.05)
    e = rng.normal(size=20_001)
    mr = np.diff(e)                       # MA(1) with theta = -1: strongly mean reverting
    assert md.vr2(mr) < 0.6
    assert md.hurst_aggvar(mr) < 0.3


def test_path_stats_reversion():
    p_ref, lv = 100.0, 0.01
    t = np.arange(md.WQ_MIN)
    d = np.where(t < 600, 0.02 * t / 600, 0.02 * (1 - (t - 600) / (md.WQ_MIN - 601)))   # out to +2 L, back to 0
    c = p_ref * np.exp(d)
    st = md.path_stats(c, c * np.exp(0.0001), c * np.exp(-0.0001), p_ref, lv)
    assert st["reach"] == pytest.approx(2.01, abs=0.02)
    assert st["two_way"] == 0.0
    assert st["rev_share"] == pytest.approx(1.0, abs=0.01)
    assert st["dmax_lv"] > 0 and st["end_lv"] < 0.05
    c2 = p_ref * np.exp(np.r_[np.linspace(0, 0.015, 1000), np.linspace(0.015, -0.015, md.WQ_MIN - 1000)])
    assert md.path_stats(c2, c2, c2, p_ref, lv)["two_way"] == 1.0


def test_beta():
    rng = np.random.default_rng(2)
    x = rng.normal(size=500)
    assert md.beta(2 * x + 0.01 * rng.normal(size=500), x) == pytest.approx(2.0, abs=0.01)
    assert np.isnan(md.beta(x[:10], x[:10]))


def test_concentration_and_bootstrap():
    c = me.concentration(pd.Series([5.0, 3.0, 2.0, -1.0, -1.0]))
    assert c["total"] == pytest.approx(8.0)
    assert c["top1_share"] == pytest.approx(5 / 8)
    assert c["n_to_total"] == 2
    b = me.cluster_bootstrap(np.ones(10), n_boot=200)
    assert b["lo95"] == pytest.approx(10.0) and b["hi95"] == pytest.approx(10.0) and b["p_le0"] == 0.0
    b2 = me.cluster_bootstrap(np.r_[np.full(9, -1.0), 30.0], n_boot=2000)
    assert 0.0 < b2["p_le0"] < 1.0


def test_tercile_spread_sign():
    rows = []
    for w in range(5):
        for i in range(12):
            rows.append({"fri": date(2026, 7, 3 + w), "x": i, "y_lv": 0.1 * i})
    d = pd.DataFrame(rows)
    assert (me._tercile_spread(d, "x", 1.0) > 0).all()
    assert (me._tercile_spread(d, "x", -1.0) < 0).all()


def test_cutoff_counterfactual_reproduces_f0():
    fri = date(2026, 8, 21)
    sw = pd.DataFrame([{"fri": fri, "symbol": "AUSDT", "segment": "clean_holdout", "net": 0.3 - 0.01, "cost_lot_te": 0.01},
                       {"fri": fri, "symbol": "BUSDT", "segment": "clean_holdout", "net": 0.0, "cost_lot_te": 0.02}])
    fl = pd.DataFrame([{"fri": fri, "symbol": "AUSDT", "h_in": 2.0, "usd_te": 0.5, "signed_lots": -1.0},
                       {"fri": fri, "symbol": "AUSDT", "h_in": 20.0, "usd_te": -0.2, "signed_lots": 1.0},
                       {"fri": fri, "symbol": "AUSDT", "h_in": 30.0, "usd_te": 0.0, "signed_lots": -1.0}])
    cut = me.cutoff_counterfactual(sw, fl).set_index("cutoff_h")
    assert cut.loc[45.5, "total_c"] == pytest.approx(0.29)
    assert cut.loc[45.5, "diff_per_sw"] == pytest.approx(0.0)
    assert cut.loc[6, "total_c"] == pytest.approx(0.5 - 0.01)


@pytest.mark.skipif(not (md.OUT / "sw.parquet").is_file(), reason="MMATTR artefacts not built")
def test_artefacts_consistent():
    sw, fl = md.load()
    h = sw[sw.segment != "forward"]
    assert len(h) == 2248 and h.symbol.nunique() == 97 and h.fri.nunique() == 37
    assert (h.net - h.edge_ref - h.drift - h.exit).abs().max() < 1e-9
    assert (h.edge_ref >= -1e-9).all()                            # never sells below / buys above P_ref
    assert not h.symbol.str.contains("SPY").any()
    rows = pd.read_parquet(md.WT / "rows_T.parquet")
    q = rows[rows.variant == md.ENGINE]
    assert h.net.sum() == pytest.approx(q.net.sum(), abs=1e-6)
    g = fl[fl.segment != "forward"].groupby(["fri", "symbol"]).usd_te.sum()
    m = h.set_index(["fri", "symbol"]).reindex(g.index)
    assert np.allclose(g.values, (m.edge_ref + m.drift).values, atol=1e-6)
