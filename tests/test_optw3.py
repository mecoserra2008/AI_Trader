"""Offline tests for OPTW3 (block OPTW3): instrument names, weekly bucketing, the print-fill lookup, pin statistics, max pain,
book rules and ratios, tranche series aggregation, the diary copy format."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optw3 import analyse as A
from ai_trader.research.optw3 import common as CM
from ai_trader.research.optw3 import expiry as EX
from ai_trader.research.optw3 import sim as SM


def test_instrument_name_matches_deribit():
    assert CM.instrument("BTC", date(2025, 3, 9), 91000.0, "P") == "BTC-9MAR25-91000-P"
    assert CM.instrument("ETH", date(2024, 12, 27), 3200.0, "C") == "ETH-27DEC24-3200-C"


def test_day_of_and_weekly_bucket_friday_windows():
    t = CM.ms_of(date(2025, 3, 7), 7)                      # Friday 07:00 belongs to Thursday's 08:00 window
    assert CM.day_of(t) == date(2025, 3, 6)
    assert CM.day_of(t, 0) == date(2025, 3, 7)
    daily = {date(2025, 3, 7) + timedelta(days=i): 1.0 for i in range(14)}
    x, w = CM.to_weekly(daily, date(2025, 3, 7), date(2025, 3, 20))
    assert w == [date(2025, 3, 7), date(2025, 3, 14)]
    assert list(x) == [7.0, 7.0]


def test_ticks_first_own_side_print(tmp_path):
    d = date(2025, 1, 10)
    t0 = CM.ms_of(d, 8)
    df = pl.DataFrame({"ts": [t0 + 1_000, t0 + 60_000, t0 + 120_000, t0 + 4_000_000], "instrument": ["X", "X", "X", "X"],
                       "side": [1, -1, 1, 1], "price": [0.010, 0.011, 0.012, 0.013], "mark": [0.0105] * 4, "index": [100.0] * 4,
                       "block": [False, False, True, False], "combo": [False] * 4}).with_columns(pl.col("side").cast(pl.Int8))
    df.write_parquet(tmp_path / f"{d:%Y-%m-%d}.parquet")
    tk = CM.Ticks("BTC")
    tk.dir = tmp_path
    p = tk.first("X", 1, t0 + 5_000, t0 + 3_600_000)       # the 1 s print is before the window; the 120 s print is a block
    assert p is None
    p = tk.first("X", -1, t0 + 5_000, t0 + 3_600_000)
    assert p is not None and abs(p["price"] - 0.011) < 1e-12
    p = tk.first("X", 1, t0 + 5_000, t0 + 5_000_000)
    assert p is not None and p["ts"] == t0 + 4_000_000
    assert tk.index_at(t0 + 70_000) == 100.0


def test_xstat_and_max_pain():
    assert math.isclose(EX.xstat(100.0, 100.0, 100.0, 0.01), 0.0)
    assert EX.xstat(105.0, 100.0, 100.0, 0.01) < 0                # moved onto the strike: negative
    ks = np.array([90.0, 100.0, 110.0])
    assert EX.max_pain(ks, np.array([0.0, 10.0, 0.0]), np.array([0.0, 10.0, 0.0])) == 100.0
    assert EX.max_pain(ks, np.array([5.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])) == 90.0


def test_book_rule_and_ratio():
    sup = A.book_rule({"diff": 0.2, "p_le0": 0.01, "p_ge0": 0.99}, {"diff": 0.1, "p_le0": 0.01, "p_ge0": 0.99})
    assert sup["verdict"] == "supports" and sup["tier_3a"]
    t3 = A.book_rule({"diff": 0.2, "p_le0": 0.10, "p_ge0": 0.9}, {"diff": 0.1, "p_le0": 0.4, "p_ge0": 0.6})
    assert t3["verdict"] == "inconclusive" and t3["tier_3a"]
    con = A.book_rule({"delta": -0.2, "p_le0": 0.99, "p_ge0": 0.01}, {"delta": -0.1, "p_le0": 0.9, "p_ge0": 0.1})
    assert con["verdict"] == "contradicts"
    x = np.r_[np.full(95, 0.001), np.full(5, -0.01)]
    assert math.isclose(A.ratio(x), x.mean() / 0.01, rel_tol=1e-9)
    assert A.ratio(2 * x) == A.ratio(x)                          # scale-free: a size cut leaves it unchanged


def test_series_adds_mode_cost_on_entry_day():
    tr = pl.DataFrame({"sid": [0], "d_in": [date(2025, 1, 10)], "cost_hier": [3.0], "cost_model": [5.0]})
    dl = pl.DataFrame({"sid": [0, 0], "dord": [date(2025, 1, 10).toordinal(), date(2025, 1, 11).toordinal()], "v": [10.0, -4.0]})
    s = SM.series(tr, dl, [0], "hier")
    assert s == {date(2025, 1, 10): 7.0, date(2025, 1, 11): -4.0}
    s2 = SM.series(tr, dl, [0], "model", {0: 2.0})
    assert s2 == {date(2025, 1, 10): 10.0, date(2025, 1, 11): -8.0}


def test_journal_md_matches_diary_format():
    from ai_trader.research.optw3 import journal as J

    row = {"ts": "2026-12-27T14:29:00+00:00", "kind": "result", "title": "T", "tags": ["a", "b"], "hypotheses": ["H-X"], "links": [], "body": "body\n"}
    assert J.md_of(row) == "## 14:29 UTC [result] T\n_a, b · H-X_\n\nbody\n\n\n"


def _fake_ctx3(tmp_path, monkeypatch):
    """Ctx3 on synthetic files: one OPTW2 snapshot (d0, 7) with expiry e1 and an SVIX extension holding (d0, 7) [overlap: the
    OPTW2 snapshot must stay untouched] and a three-expiry snapshot (d1, 7)."""
    from ai_trader.research.optw2 import surface as SF

    d0, d1 = date(2026, 12, 4), date(2026, 12, 5)
    e1, e2, e3 = date(2026, 12, 6), date(2026, 12, 11), date(2026, 12, 25)

    class _Lean:
        def __init__(self, coin):
            self.ms = self.op = self.f_ms = self.f_rate = np.zeros(1)

    def row(d, e, rmse):
        return {"day": d, "hh": 7, "expiry": e, "tau": 0.01, "basis": 0.0, "rmse": rmse, "n_strikes": 9}

    monkeypatch.setattr(CM, "LeanCoin", _Lean)
    monkeypatch.setattr(CM, "OUT", tmp_path / "optw3")
    monkeypatch.setattr(SF, "OUT", tmp_path / "optw2")
    monkeypatch.setattr(SF, "load_smiles", lambda coin: pl.DataFrame([row(d0, e1, 0.1)]))
    (tmp_path / "optw3" / "cache").mkdir(parents=True)
    pl.DataFrame({"day": [d0], "expiry": [e1], "strike": [[100.0, 110.0]]}).write_parquet(tmp_path / "optw3" / "cache" / "BTC_strikes.parquet")
    sv = tmp_path / "svix"
    sv.mkdir()
    pl.DataFrame([row(d0, e2, 0.9), row(d1, e1, 0.2), row(d1, e2, 0.3), row(d1, e3, 0.4)]).write_parquet(sv / "ext_BTC_smiles.parquet")
    pl.DataFrame({"day": [d1] * 3, "expiry": [e1, e2, e3], "strike": [100.0] * 3, "cp": ["C"] * 3, "iv_mark": [0.5] * 3,
                  "hh": [7] * 3}).write_parquet(sv / "ext_BTC_rows.parquet")
    pl.DataFrame({"day": [d1], "deliv": [100.0]}).write_parquet(sv / "deliv_BTC.parquet")
    return CM.Ctx3("BTC"), (d0, d1, e1, e2, e3)


def test_ctx3_keeps_every_expiry_of_ext_snapshots(tmp_path, monkeypatch):
    """OPTW3-FIX (bug found by O6FOMC): Ctx3 kept only the first expiry of each SVIX extension snapshot."""
    ctx, (d0, d1, e1, e2, e3) = _fake_ctx3(tmp_path, monkeypatch)
    assert set(ctx.surf[(d1, 7)]) == {e1, e2, e3}                # every expiry of the ext snapshot
    assert ctx._keys_by_day[d1] == [(d1, 7)]                    # snapshot key listed once
    assert set(ctx.surf[(d0, 7)]) == {e1} and ctx.surf[(d0, 7)][e1]["rmse"] == 0.1   # OPTW2 snapshot untouched
    assert set(ctx.surface_for(date(2026, 12, 5), 8)) == {e1, e2, e3}
    assert set(ctx.latest_surface(CM.ms_of(d1, 9))[0]) == {e1, e2, e3}
