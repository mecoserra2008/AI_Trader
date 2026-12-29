"""RISKTRT offline tests (synthetic data only): the decay prediction against the live decay_cost, NAE, episodes, the per-coin
phi fit and shrinkage, the ratio bootstrap, the guard's hourly builder, the disagreement per-coin table and the verdict
helpers."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ai_trader.research.risktrt import common as C
from ai_trader.research.risktrt import fguard, fphi, markgap


def test_decay24_equals_live_decay_cost():
    from ai_trader.desk import xs as X

    rng = np.random.default_rng(0)
    last = rng.normal(0, 1e-3, 50)
    mu = rng.normal(0, 2e-4, 50)
    iv = rng.choice([1.0, 2.0, 4.0, 8.0], 50)
    for phi in (0.0, 0.5, 0.85, 0.99):
        v = fphi.decay24(last, mu, iv, phi)
        live = np.array([X.decay_cost(a, b, c, 24.0, phi) for a, b, c in zip(last, mu, iv, strict=True)])
        assert np.allclose(v, live, rtol=1e-12, atol=1e-18)
    per = fphi.decay24(last, mu, iv, np.full(50, 0.3))
    assert np.allclose(per, fphi.decay24(last, mu, iv, 0.3))


def test_nae_zero_at_truth_and_episodes():
    last, mu, iv = np.array([1e-3, -2e-3]), np.array([1e-4, 0.0]), np.array([8.0, 4.0])
    real = fphi.decay24(last, mu, iv, 0.6)
    df = pl.DataFrame({"last": last, "mean_90": mu, "interval_h": iv, "real24": real})
    assert np.allclose(fphi.nae(df, 0.6), 0.0)
    assert (fphi.nae(df, 0.9) > 0).all()
    d = C.DAY
    t = np.array([0, d, 2 * d, 5 * d, 6 * d, 7 * d, 8 * d])
    top = np.array([True, True, True, True, False, False, True])
    assert fphi.episodes(t, top) == 4        # [0,1,2] top, [5] top, [6,7] bottom, [8] top


def test_fit_recovers_phi_and_shrinks():
    rng = np.random.default_rng(1)
    rows = []
    for sym, phi in (("A", 0.3), ("B", 0.95)):
        n = 120
        t = np.arange(n) * 3 * C.DAY                              # every origin its own episode
        last = rng.choice([-1, 1], n) * rng.uniform(5e-4, 2e-3, n)
        mu = rng.normal(1e-4, 5e-5, n)
        iv = np.full(n, 8.0)
        real = fphi.decay24(last, mu, iv, phi) + rng.normal(0, 2e-5, n)
        rows.append(pl.DataFrame({"symbol": sym, "t": t, "top": last > 0, "last": last, "mean_90": mu, "interval_h": iv, "real24": real}))
    est = pl.concat(rows)
    f = fphi.fit(est).sort("symbol")
    a, b = f.row(0, named=True), f.row(1, named=True)
    assert abs(a["phi_hat"] - 0.3) <= 0.05 and abs(b["phi_hat"] - 0.95) <= 0.03
    assert a["w"] == pytest.approx(a["n_ep"] / (a["n_ep"] + fphi.KAPPA))
    assert a["phi_coin"] == pytest.approx(a["w"] * a["phi_hat"] + (1 - a["w"]) * 0.85)
    few = est.filter(pl.col("t") < 10 * 3 * C.DAY)
    assert fphi.fit(few).height == 0                                # < 20 episodes: not eligible


def test_ratio_boot_identity():
    rng = np.random.default_rng(2)
    e = rng.exponential(1.0, 600)
    coin = np.repeat(np.arange(30), 20)
    d = fphi.ratio_boot(e, e, coin, B=50)
    assert np.allclose(d, 1.0)
    d2 = fphi.ratio_boot(0.5 * e, e, coin, B=50)
    assert np.allclose(d2, 0.5)


def test_fguard_hours_of():
    H = C.H1
    t0 = C.ms(2025, 1, 1)
    ts = t0 + np.arange(0, 400) * 8 * H                             # 8 h settlements
    r = np.where((np.arange(400) // 20) % 2 == 0, -1e-4, 2e-4)      # 20 negative prints, 20 positive, ...
    neg, nxt = fguard.hours_of(ts, r, t0, t0 + 1000 * H)
    assert len(neg) > 0
    # tau = hour + 10 min; at tau = t0 + 10 min the print at t0 (known at t0 + 2 s) is the last; it is negative
    assert neg[0]
    # the next 72 h after tau = t0 + 10 min holds the 9 prints at t0 + 8 h .. t0 + 72 h, all negative
    assert nxt[0]
    # a tau exactly 1 s after a settlement sees the previous print (known lag 2 s)
    i = np.searchsorted(ts + fguard.KNOWN_LAG, t0 + 8 * H + 1_000, "right") - 1
    assert ts[i] == t0


def test_markgap_per_coin():
    rows = []
    for sym, cls, sa, sb in (("A", "crypto", 0.05, 0.06), ("B", "crypto", 0.20, 0.25)):
        for part_t, share in ((C.ms(2026, 11, 1), sa), (C.ms(2026, 12, 10), sb)):
            n = 200
            rows.append(pl.DataFrame({"symbol": sym, "cls": cls, "t": np.full(n, part_t), "dis": np.arange(n) < share * n}))
    j = markgap.per_coin(pl.concat(rows)).sort("symbol")
    assert j["share"].to_list() == pytest.approx([0.05, 0.20]) and j["share_B"].to_list() == pytest.approx([0.06, 0.25])
    assert j["n"].to_list() == [200, 200]


def test_record_decide():
    from ai_trader.research.risktrt import record as REC

    fp = {"IS": {"pass": True, "fail": False, "p_lt1": 0.001, "analytic": {"p": 0.01}}, "HO": {"pass": True, "fail": False, "p_lt1": 0.0005, "analytic": {"p": 0.001}}}
    fg = {"IS": {"pass": False, "fail": True, "p_le03": 0.9, "p_analytic": 0.8}, "HO": {"pass": True, "fail": False, "p_le03": 0.0001, "p_analytic": 1e-9}}
    mg = {"crypto": {"pass": True, "fail": False, "p_le03": 0.0001, "p_analytic": 1e-6}}
    D = REC.decide(fp, mg, fg)
    assert D["verdicts"]["H-TRT-FPHI"] == {"IS": "supports", "HO": "supports", "overall": "supports"}
    assert D["verdicts"]["H-TRT-FGUARD"]["overall"] == "contradicts"
    assert D["verdicts"]["H-TRT-MARKGAP"]["overall"] == "supports"
    assert D["decisive"]["H-TRT-FGUARD"] == 0.9
