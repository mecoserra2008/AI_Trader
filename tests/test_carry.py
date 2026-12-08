"""CARRY-F: simulator accounting, funding timing, liquidation, point-in-time signals and forecasts (synthetic panels)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ai_trader.research.carry import models as M
from ai_trader.research.carry import sim as SIM
from ai_trader.research.carry.data import DAY_MS, H_MS, assemble

T0 = 1_700_006_400_000 // DAY_MS * DAY_MS  # a UTC midnight


def _panel(days: int = 80, price=None, rate: float = 1e-4, turn: float = 5e8, ivl_h: int = 8, high_bump=None):
    T = days * 24
    ts = T0 + np.arange(T) * H_MS
    p = np.full(T, 100.0) if price is None else np.asarray(price, float)
    hi = p * 1.001 if high_bump is None else np.asarray(high_bump, float)
    perp = pl.DataFrame({"ts": ts, "high": hi, "close": p, "turnover": np.full(T, turn / 24)})
    spot = pl.DataFrame({"ts": ts, "high": p * 0.999, "close": p * 0.999, "turnover": np.full(T, turn / 24)})
    st = np.arange(T0 + ivl_h * H_MS, T0 + T * H_MS, ivl_h * H_MS)
    fund = pl.DataFrame({"ts": st, "rate": np.full(len(st), rate)})
    return assemble({"AAAUSDT": perp}, {"AAAUSDT": spot}, {"AAAUSDT": fund}, None, int(T0 + T * H_MS), t0=T0 - 60 * DAY_MS)


def _always_on(ser, start_ms):
    return M.Gate(entry={s: S.ts >= start_ms for s, S in ser.items()}, exit={s: np.zeros(len(S.ts), bool) for s, S in ser.items()},
                  score={s: S.a for s, S in ser.items()})


def test_accounting_identity_and_funding():
    P = _panel()
    ser = M.series(P)
    start = T0 + 40 * DAY_MS
    r = SIM.simulate(P, ser, _always_on(ser, start), SIM.Config(slots=1))
    comp = r.funding + r.price - r.costs - r.rebal - r.liq
    assert np.allclose(r.net, comp, atol=1e-12)
    assert r.info["entries"] == 1
    # constant prices: price P&L is zero; funding accrues at 3 settlements a day on notional ~ 1 / 1.5
    assert abs(r.price.sum()) < 1e-12
    held_days = (r.n_held > 0).sum()
    assert r.funding.sum() == pytest.approx(3 * held_days * 1e-4 * (1 / 1.5) * (100 / 99.9), rel=0.05)


def test_entry_does_not_earn_the_decision_settlement():
    P = _panel(days=62)
    ser = M.series(P)
    S = ser["AAAUSDT"]
    start = T0 + 60 * DAY_MS  # decision at the 00:00 settlement, execution at 01:00
    g = _always_on(ser, start)
    g.entry["AAAUSDT"] = S.ts == start
    r = SIM.simulate(P, ser, g, SIM.Config(slots=1))
    # settlements after entry on the 2 remaining days: 08:00, 16:00, 00:00, 08:00, 16:00 -> 5 (not the 00:00 at entry)
    q = (1 / 1.5) / 99.9
    assert r.funding.sum() == pytest.approx(5 * q * 100 * 1e-4, rel=1e-9)


def test_liquidation_on_spike():
    days = 80
    T = days * 24
    p = np.full(T, 100.0)
    hi = p * 1.001
    k = 70 * 24 + 5
    hi[k] = 160.0  # +60 % intrabar spike: isolated L = 2 margin (50 %) is wiped
    P = _panel(days, price=p, high_bump=hi)
    ser = M.series(P)
    r = SIM.simulate(P, ser, _always_on(ser, T0 + 41 * DAY_MS), SIM.Config(slots=1))
    assert r.info["liquidations"] >= 1
    assert np.allclose(r.net, r.funding + r.price - r.costs - r.rebal - r.liq, atol=1e-12)


def test_rebalance_on_drift():
    days = 80
    T = days * 24
    p = np.full(T, 100.0)
    p[70 * 24:] = 140.0  # +40 %: perp leverage 0.5 / (0.5 - 0.4 x ...) leaves [1, 4] -> resize
    P = _panel(days, price=p, high_bump=p * 1.0001)
    ser = M.series(P)
    r = SIM.simulate(P, ser, _always_on(ser, T0 + 41 * DAY_MS), SIM.Config(slots=1))
    assert r.info["rebalances"] >= 1 and r.info["liquidations"] == 0
    assert np.allclose(r.net, r.funding + r.price - r.costs - r.rebal - r.liq, atol=1e-12)


def test_interval_annualisation_and_weekly_gate():
    P = _panel(days=20, ivl_h=4)
    ser = M.series(P)
    S = ser["AAAUSDT"]
    assert np.allclose(S.ivl[1:], 4.0)
    assert np.allclose(S.a[1:], 1e-4 * 8760 / 4)
    g = M.weekly_c1_gate(ser)
    mon = S.ts[g.entry["AAAUSDT"]]
    assert len(mon) > 0 and all((t // DAY_MS + 3) % 7 == 0 and t % DAY_MS == 0 for t in mon)


def test_basis_uses_the_bar_closing_at_settlement():
    days = 70
    T = days * 24
    p = np.full(T, 100.0)
    k = 65 * 24 + 8  # the bar OPENING at the 08:00 settlement of day 65 (closes at 09:00) must not be seen
    p[k] = 130.0
    P = _panel(days, price=p, high_bump=p * 1.0001)
    ser = M.series(P)
    S = ser["AAAUSDT"]
    i = int(np.where(S.ts == T0 + 65 * DAY_MS + 8 * H_MS)[0][0])
    assert S.feats["basis"][i] == pytest.approx(np.log(100 / 99.9))


def test_forecast_uses_only_settled_targets():
    rng = np.random.default_rng(0)
    P = _panel(days=400)
    ser = M.series(P)
    S = ser["AAAUSDT"]
    S.rate = 1e-4 + 1e-5 * rng.standard_normal(len(S.ts))
    S.a = S.rate * 8760 / S.ivl
    S.feats["a"] = S.a
    fc, fits = M.fit_forecasts(ser, "AR1")
    for f in fits:
        assert f["n"] == int((S.ts[1:] < f["refit"]).sum())
    # changing a target after a refit must not change earlier forecasts
    j = len(S.ts) - 5
    S.a = S.a.copy()
    S.a[j] += 1.0
    S.feats["a"] = S.a
    fc2, _ = M.fit_forecasts(ser, "AR1")
    last_refit = fits[-1]["refit"]
    early = S.ts < min(last_refit, S.ts[j - 1])
    assert np.allclose(fc["AAAUSDT"][early], fc2["AAAUSDT"][early], equal_nan=True)
    assert np.isfinite(fc["AAAUSDT"][early]).sum() > 100


def test_spyusdt_refused():
    from ai_trader.research.carry.data import _get

    with pytest.raises(ValueError):
        _get("/v5/market/kline", {"category": "linear", "symbol": "SPYUSDT"})


def test_forward_runner_offline(tmp_path, monkeypatch):
    """The forward runner on synthetic public caches: status rows in the bias ledger's tests[] format."""
    from datetime import UTC, datetime, timedelta

    from ai_trader.research import biases as BI
    from ai_trader.research.carry import data as D
    from ai_trader.research.carry import forward as F

    monkeypatch.setattr(D, "OUT", tmp_path)
    ff = int(F.FORWARD_FROM.timestamp() * 1000)
    b0 = ff - 40 * DAY_MS
    ts = np.arange(b0, ff + 5 * DAY_MS, H_MS)
    rng = np.random.default_rng(1)
    p = 100 * np.exp(np.cumsum(0.002 * rng.standard_normal(len(ts))))
    for kind, mult in (("perp_1h", 1.0005), ("spot_1h", 1.0)):
        pl.DataFrame({"ts": ts, "open": p * mult, "high": p * mult * 1.002, "low": p * mult * 0.998, "close": p * mult,
                      "volume": np.full(len(ts), 1e5), "turnover": np.full(len(ts), 5e8 / 24)}).write_parquet(F.raw(kind, "AAAUSDT"))
    st = np.arange(ff - 200 * DAY_MS, ff + 5 * DAY_MS, 8 * H_MS)
    rate = np.where(st >= ff - DAY_MS, 3e-4, 1e-4 + 5e-5 * rng.standard_normal(len(st)))  # funding jumps into its top tercile
    pl.DataFrame({"ts": st, "rate": rate}).write_parquet(F.raw("funding", "AAAUSDT"))
    model = {"h1_cell": "T24_med", "h1_def": ["tercile", 24, "median"], "h2_model": "AR1",
             "coefs": {"AR1": {"names": ["a"], "coef": [0.02, 0.8]}}, "config": {"slots": 8, "lev": 2.0, "perp_maker": False, "ref_capital": 1e4},
             "universe": ["AAAUSDT"]}
    as_of = F.FORWARD_FROM + timedelta(days=3, hours=2)
    st1 = F.run(as_of, fetch_data=False, quotes=False, model=model)
    t1 = {t["hypothesis"]: t for t in st1["tests"]}
    assert set(t1) == {"H-CARRY-1", "H-CARRY-2"}
    assert t1["H-CARRY-1"]["n"] == 3 and BI.criterion_sign(t1["H-CARRY-1"]["criterion"]) == 1.0
    assert BI.criterion_sign(t1["H-CARRY-2"]["criterion"]) == -1.0
    s = pl.read_parquet(tmp_path / "forward" / "settlements.parquet")
    assert s["held"].any() and s["funding"].sum() > 0
    # idempotent: a second run at the same as_of reproduces the stream
    st2 = F.run(as_of, fetch_data=False, quotes=False, model=model)
    assert st2["tests"][0]["est"] == st1["tests"][0]["est"]
    hist = BI.status_at(tmp_path / "forward" / "status_history.jsonl", as_of.astimezone(UTC))
    assert hist is not None and hist["tests"][0]["hypothesis"] == "H-CARRY-1"
    assert BI.status_at(tmp_path / "forward" / "status_history.jsonl", datetime(2026, 12, 1, tzinfo=UTC)) is None
