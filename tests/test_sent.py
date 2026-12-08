"""SENT: point-in-time feature helpers and the event-tuple interface (no STOCK SCANNER data needed)."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.sent import gdelt as S
from ai_trader.research.sent.tuples import EventTuple, directed_features, from_cameo


def test_trailing_z_uses_only_the_past():
    idx = pd.date_range("2025-01-01", periods=200, freq="D")
    s = pd.Series(np.random.default_rng(0).standard_normal(200), index=idx)
    z = S.trailing_z(s)
    s2 = s.copy()
    s2.iloc[150:] += 100.0  # a future shock must not change earlier values
    z2 = S.trailing_z(s2)
    assert np.allclose(z.iloc[:150].dropna(), z2.iloc[:150].dropna())
    assert z.iloc[: S.BASE_MIN].isna().all()  # needs 30 past observations
    # day 150 is scored against days 60..149 only
    m, sd = s.iloc[60:150].mean(), s.iloc[60:150].std()
    assert z.iloc[150] == pytest.approx((s.iloc[150] - m) / sd)


def test_trailing_z_skips_missing_days():
    idx = pd.date_range("2025-01-01", periods=120, freq="D")
    s = pd.Series(np.arange(120, dtype=float), index=idx)
    s.iloc[50:60] = np.nan
    z = S.trailing_z(s)
    assert z.iloc[50:60].isna().all() and np.isfinite(z.iloc[100])


def test_tuples_role_split_and_pit_guard():
    t0 = datetime(2026, 10, 1, tzinfo=UTC)
    a = from_cameo(t0, "USA", "NVDA", "16", -5.0, n_articles=5)  # sanctions-like conflict, NVDA as target
    b = from_cameo(t0, "NVDA", "TSM", "06", 6.0, n_articles=1)  # material cooperation, NVDA as actor
    f = directed_features([a, b], "nvda", as_of=t0)
    assert f["target_conflict"] == pytest.approx(0.5) and f["target_coop"] == 0
    assert f["actor_coop"] == pytest.approx(0.6 * 0.5)  # certainty 0.5 with < 3 articles
    late = EventTuple(knowledge_ts=datetime(2026, 10, 2, tzinfo=UTC), source="x", actor="NVDA", action="01", target="",
                      polarity=0.1, magnitude=0.1)
    with pytest.raises(ValueError):
        directed_features([late], "NVDA", as_of=t0)


def test_never_writes_into_scanner():
    with pytest.raises(PermissionError):
        S._assert_read_only(S.SCANNER / "features" / "x.parquet")
