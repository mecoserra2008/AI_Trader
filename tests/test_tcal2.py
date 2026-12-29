"""Offline tests for D-TCAL-2 (src/ai_trader/research/tcal2). Synthetic data only; no Tardis, tick or recorder file is opened."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ai_trader.research.optw2 import cost as CO
from ai_trader.research.tcal2 import common as C
from ai_trader.research.tcal2 import fit, repro, shadow, validate

ROOT = Path(__file__).resolve().parents[1]
B1 = [-2.0, 4.0, -0.55, 0.2, 0.01, -0.02, -0.04, -0.05, -0.02]
B2 = [-2.5, 4.3, -0.6, 0.15, 0.0, -0.01, -0.03, -0.04, -0.01]


def _panel(n_days: int = 15, rows: int = 120, seed: int = 0, beta=B2) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_days):
        d = date(2021 + i // 12, i % 12 + 1, 1)
        F = rng.uniform(20_000, 60_000, rows)
        K = F * np.exp(rng.uniform(-0.6, 0.6, rows))
        dte, iv = rng.uniform(0.3, 150, rows), rng.uniform(0.2, 1.5, rows)
        hod = rng.choice([0, 4, 8, 12, 16, 20], rows)
        X = CO.design(np.log(K / F), dte, iv, hod)
        y2 = X @ np.asarray(beta) + rng.normal(0, 0.01, rows)
        out.append(pl.DataFrame({"day": [d] * rows, "mny": np.log(K / F), "dte": dte, "iv": iv, "hod": hod, "y2": y2, "strike": K, "S": F}))
    return pl.concat(out)


def test_quote_filter_matches_optw2_panel(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    n = 400
    bid = rng.uniform(-0.001, 0.05, n)
    ask = bid + rng.uniform(-0.002, 0.03, n)
    df = pl.DataFrame({"coin": ["BTC"] * n, "day": [date(2025, 1, 1)] * n, "symbol": [f"S{i}" for i in range(n)], "hour": np.arange(n),
                       "strike": rng.uniform(1e4, 9e4, n), "S": rng.uniform(4e4, 5e4, n), "F": np.where(rng.random(n) < 0.05, np.nan, 45_000.0),
                       "dte": rng.uniform(0.0, 50, n), "iv": rng.uniform(0.0, 3.5, n), "hod": rng.choice([0, 8], n),
                       "mid": (bid + ask) / 2 * 45_000, "half_q": (ask - bid) / 2 * 45_000, "absdelta": rng.uniform(0, 1, n),
                       "bid_start": bid, "ask_start": ask, "bid_amt_start": rng.choice([0.0, 1.0], n, p=[0.1, 0.9]),
                       "ask_amt_start": rng.choice([0.0, 1.0], n, p=[0.1, 0.9])})
    p = tmp_path / "panel.parquet"
    df.write_parquet(p)
    monkeypatch.setattr(CO, "PANEL", p)
    monkeypatch.setattr(fit, "PANEL", p)
    a, b = fit.base_panel("BTC"), CO.panel("BTC")
    assert a.height == b.height > 0
    assert np.allclose(np.sort(a["y"].to_numpy()), np.sort(b["y"].to_numpy()))


def test_rolling_rule_expanding_and_trailing():
    p = _panel(15)
    days = sorted(p["day"].unique().to_list())
    exp = fit.rolling(p, "y2", None)
    tr = fit.rolling(p, "y2", 12)
    # before the 12th panel day: the first-12-day fit
    assert exp["2020-01"]["fit_through"] == str(days[11]) and exp["2020-01"]["n_days"] == 12
    # month after day 13 (2022-01-01 is day 13): expanding uses all 13 prior days, trailing the latest 12
    assert exp["2022-02"]["n_days"] == 13 and exp["2022-02"]["fit_through"] == str(days[12])
    assert tr["2022-02"]["n_days"] == 12 and tr["2022-02"]["fit_from"] == str(days[1])
    # months after the last panel day carry the full-panel fit
    assert exp["2027-12"]["fit_through"] == str(days[-1]) and exp["2027-12"]["n_days"] == 15
    assert np.allclose(exp["2027-12"]["beta"], B2, atol=0.02)


def test_nearest_panel_hour_matches_half_vec():
    for h in range(24):
        ref = min((0, 4, 8, 12, 16, 20), key=lambda x: min(abs(x - h), 24 - abs(x - h)))
        assert validate.nearest_panel_hour(h) == ref


def _tob(n_snap=60, one_sided=0, spread=0.001, mid=0.03, inst="BTC-1JAN27-50000-C"):
    h0 = datetime(2026, 12, 26, 8, tzinfo=UTC)
    rows = []
    for i in range(n_snap):
        s = spread * (1 + 0.01 * i)
        bid, ask = (mid - s / 2, mid + s / 2) if i >= one_sided else (None, mid + s / 2)
        rows.append({"snap_ts": h0 + timedelta(minutes=i), "instrument": inst, "expiry_ts": datetime(2027, 1, 1, 8, tzinfo=UTC), "strike": 50_000.0,
                     "bid_price": bid, "bid_amount": 1.0, "ask_price": ask, "ask_amount": 1.0, "mark_iv": 55.0, "underlying_price": 50_000.0,
                     "index_price": 49_900.0})
    return pl.DataFrame(rows), h0


def test_instrument_hours_median_and_filters():
    tob, h0 = _tob(one_sided=10)
    g = validate.instrument_hours(tob, h0)
    assert g["n_two"][0] == 50
    rel = [(0.001 * (1 + 0.01 * i)) / (2 * 0.03) for i in range(10, 60)]
    assert g["real"][0] == pytest.approx(np.median(rel), rel=1e-9)
    assert g["bid_price"][0] == pytest.approx(0.03 - 0.001 * 1.10 / 2)      # first two-sided snapshot
    p = validate.prepare(g, 8)
    assert p.height == 1 and p["hod"][0] == 8 and p["dte"][0] == pytest.approx(6.0, abs=1 / 24 * 0.2)
    tob2, _ = _tob(one_sided=35)                                            # 25 two-sided < 30 -> dropped
    assert validate.prepare(validate.instrument_hours(tob2, h0), 8).height == 0


def test_shares_and_floor():
    tob, h0 = _tob()
    g = validate.prepare(validate.instrument_hours(tob, h0), 8)
    b = {m: B1 if m not in ("v2t", "tcal_v1") else [-1.7, 4.3, -0.6, 0.5] for m in validate.MODELS}
    sh = validate.shares(g, b)
    x = CO.design(np.log(g["strike"].to_numpy() / g["underlying_price"].to_numpy()), g["dte"].to_numpy(), g["iv"].to_numpy(), np.array([8]))
    assert sh["v2"][0] == pytest.approx(max(np.exp(x @ np.array(B1))[0], 0.5 * 0.0005 / 0.03))
    assert C.tick_floor_rel(0.004) == pytest.approx(0.5 * 0.0001 / 0.004)


def test_in_cell_and_buckets():
    assert list(C.in_cell([5.0, 9.0, 4.9, 7.0], [0.4, 0.6, 0.5, 0.61])) == [True, True, False, False]
    assert C.bucket([2.0, 2.5, 50.0], C.TEN_B, lo_closed=False) == ["t<=2d", "t3-10d", "t>45d"]
    assert C.bucket([0.40, 0.05, 0.7], C.DEL_B, lo_closed=True) == ["d40-60", "d<10", "itm>61"]


def test_repro_tolerance():
    assert repro.check({"BTC": 0.6214, "ETH": 0.4483})["ok"]
    assert not repro.check({"BTC": 0.645, "ETH": 0.45})["ok"]


def _doc():
    return {"tool_version": "tcal_v2.0", "models": {"BTC": {"2026-12": {"beta": B2}, "2027-01": {"beta": B2}}},
            "alternate_v2r_trailing12": {"BTC": {"2026-12": {"beta": B1}}}}


def test_shadow_v1_equals_svix_forward_half_vec(monkeypatch):
    from ai_trader.research.svix import forward as FW

    monkeypatch.setitem(CO._CACHE, "m", {"BTC": {"2026-11": {"beta": B1}, "2026-12": {"beta": B1}}})
    mid, K, F = np.array([1500.0, 300.0]), np.array([95_000.0, 120_000.0]), np.array([96_000.0, 96_500.0])
    dte, iv = np.array([6.5, 0.1]), np.array([0.5, 0.8])
    for d in (date(2026, 12, 30), date(2027, 3, 5)):      # fitted month, and the fallback to the latest month
        ref = FW.half_vec("BTC", d, mid, 95_000.0, K, F, dte, iv)
        got = shadow.half_vec_v1("BTC", d, mid, 95_000.0, K, F, dte, iv, 8)
        assert np.allclose(ref, got, rtol=1e-12)
    out = shadow.pair("BTC", date(2027, 3, 5), mid, 95_000.0, K, F, dte, iv, 8, doc=_doc())
    b2 =shadow.beta_v2("BTC", date(2027, 3, 5), doc=_doc())
    assert np.allclose(b2, B2)                              # latest month fallback (2027-01)
    assert np.allclose(shadow.beta_v2("BTC", date(2026, 12, 1), "v2r", doc=_doc()), B1)
    assert np.all(out["ratio"] > 0)


def test_shadow_v2_formula_matches_optw2_half_vec(monkeypatch):
    monkeypatch.setitem(CO._CACHE, "m", {"BTC": {"2026-12": {"beta": B2}}})
    mid, K, F = np.array([1500.0, 3.0]), np.array([95_000.0, 160_000.0]), np.array([96_000.0, 96_500.0])
    dte, iv = np.array([6.5, 30.0]), np.array([0.5, 0.8])
    ref = CO.half_vec("BTC", date(2026, 12, 1), mid, 95_000.0, K, F, dte, iv, 9)
    got = shadow.half_vec_v2("BTC", date(2026, 12, 15), mid, 95_000.0, K, F, dte, iv, 9, doc=_doc())
    assert np.allclose(ref, got, rtol=1e-12)


def test_frozen_paths_do_not_import_tcal2():
    """svix_fwd, the OPTW2 cost model and the OPTMS forward read must not use the v2 model (H-SVIX-F1 keeps v1)."""
    for rel in ("src/ai_trader/research/svix/forward.py", "src/ai_trader/research/optw2/cost.py", "src/ai_trader/research/optms/f6.py"):
        assert "tcal2" not in (ROOT / rel).read_text(encoding="utf-8")
