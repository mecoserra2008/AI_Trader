"""SIGHAR offline tests (synthetic data only)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.sighar import common as C
from ai_trader.research.sighar import data as D
from ai_trader.research.sighar import stats as S


def _frame(n_hours: int, seed: int = 0, start=datetime(2024, 1, 1, tzinfo=UTC)) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(n_hours) * 0.01 * np.exp(0.3 * np.sin(np.arange(n_hours) / 500))
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100.0, c[:-1]]
    ev = [start + timedelta(hours=i) for i in range(n_hours)]
    return pl.DataFrame({"event_ts": ev, "close_ts": [e + timedelta(hours=1) for e in ev], "open": o, "high": np.maximum(o, c) * 1.001,
                         "low": np.minimum(o, c) * 0.999, "close": c}).with_columns(
        pl.col("event_ts").dt.cast_time_unit("ms").dt.replace_time_zone("UTC"), pl.col("close_ts").dt.cast_time_unit("ms").dt.replace_time_zone("UTC"))


def test_print_rule_matches_market_state():
    """har_var = the 180-day fit where it exists, else the 60-day fit (short_fit), as tools.market_state._vol_block."""
    from ai_trader.features.realized import daily_measures
    from ai_trader.features.vol_models import har_forecast

    f = _frame(24 * 260, 3)
    h = D.har_print(f)
    dm = daily_measures(f.select("event_ts", "open", "high", "low", "close"), "1h")
    f180, f60 = har_forecast(dm["rv"].to_numpy()), har_forecast(dm["rv"].to_numpy(), min_days=60)
    hv = h["har_var"].fill_null(np.nan).to_numpy()
    assert np.allclose(hv[np.isfinite(f180)], f180[np.isfinite(f180)], rtol=1e-12)
    sf = ~np.isfinite(f180) & np.isfinite(f60)
    assert sf.sum() > 50 and np.allclose(hv[sf], f60[sf], rtol=1e-12)
    assert h["short_fit"].to_numpy()[sf].all() and not h["short_fit"].to_numpy()[np.isfinite(f180)].any()
    # origin = complete day + 1 day
    assert h["ts"][0] == C.ms(datetime.combine(dm["date"][0], datetime.min.time(), UTC)) + C.DAY


def test_vol_block_equivalence_on_synthetic():
    from ai_trader.features.realized import daily_measures
    from ai_trader.research import frame as FR
    from ai_trader.tools.market_state import _vol_block

    f = FR.add_robust_vol(FR.enrich_bars(_frame(24 * 230, 4)))
    h = D.har_print(f)
    for k in (80, 150, 200):
        t = datetime.fromtimestamp(int(h["ts"][k]) / 1000, UTC)
        ft = f.filter(pl.col("close_ts") <= t)
        daily = daily_measures(ft.select("event_ts", "open", "high", "low", "close"), "1h").filter(pl.col("known_ts") <= t)
        flags: list[str] = []
        v = _vol_block(ft, daily, flags)
        assert v["har_sigma_day"] == pytest.approx(np.sqrt(h["har_var"][k]), abs=1e-6)
        assert ("har_short_fit" in flags) == bool(h["short_fit"][k])


def test_sup_rule_signs_and_margin():
    rng = np.random.default_rng(5)
    qa = 0.5 + 0.1 * rng.standard_normal(400) ** 2
    r = S.sup_rule(0.90 * qa, qa)           # H 10 % better
    assert r["pass"] and not r["contra"] and r["rel"] == pytest.approx(-0.10)
    r = S.sup_rule(0.995 * qa, qa)          # 0.5 % better: below the 1 % margin, H not worse
    assert not r["pass"] and not r["contra"]
    r = S.sup_rule(1.05 * qa + 0.01 * rng.standard_normal(400), qa)
    assert r["contra"] and not r["pass"]


def test_seg_eval_drops_bad_rows_and_counts():
    ts = np.repeat(np.arange(40) * C.DAY, 3)
    rv = np.full(len(ts), 1e-3)
    rv[0] = 0.0
    fh = np.full(len(ts), 1e-3)
    fh[1] = np.nan
    fa = np.full(len(ts), 2e-3)
    r = S.seg_eval(ts, rv, fh, fa)
    assert r["n"] == len(ts) - 2 and r["n_dropped_rv0"] == 1 and r["pass"]


def test_guard_refuses_lake_and_elsewhere(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")


def test_seg_of_ms_and_age_factor():
    t = np.array([C.ms(datetime(2025, 3, 1, tzinfo=UTC)), C.ms(datetime(2026, 8, 1, tzinfo=UTC)), C.ms(datetime(2023, 1, 1, tzinfo=UTC))])
    assert list(C.seg_of_ms(t, C.SEGS_BY)) == ["IS", "HO", ""]
    from ai_trader.research.sighar.run import fc

    df = pl.DataFrame({"sigma_1h": [0.01, 0.01], "age_days": [100.0, 400.0], "har_var": [1e-3, None], "har180": [None, None], "har60": [None, None], "har_gk": [None, None]},
                      schema={"sigma_1h": pl.Float64, "age_days": pl.Float64, "har_var": pl.Float64, "har180": pl.Float64, "har60": pl.Float64, "har_gk": pl.Float64})
    F = fc(df)
    assert F["house_age"] == pytest.approx([1.50 * 24e-4, 1.33 * 24e-4])
    assert F["house_c"] == pytest.approx([1.33 * 24e-4] * 2)


def test_holm():
    from ai_trader.research.sighar.run import holm

    h = holm({"a": 0.01, "b": 0.04})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.04)


def test_later_refuses_before_read_date():
    from ai_trader.research.sighar import later

    if datetime.now(UTC) < C.LATER_READ:
        with pytest.raises(SystemExit):
            later.read_l()
