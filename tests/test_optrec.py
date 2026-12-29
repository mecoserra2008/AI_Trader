"""OPTREC offline tests (no recorder, lake or network access)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from ai_trader.research.optrec import common as C
from ai_trader.research.optrec import dchecks as D


def _snap(t: datetime, cur: str, E: datetime | None, ok: bool = True) -> dict:
    ex = {E.isoformat(): True} if E is not None else {}
    return {"as_of": t, "path": "x", "cur": {cur: {"ok": ok, "expiries": ex}}}


def test_guard_refuses_outside_out():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    assert C.guard(C.OUT / "x.json").name == "x.json"


def test_d_opt_2_coverage_window_edges():
    E = datetime(2026, 12, 27, 8, tzinfo=UTC)
    inside = [_snap(E - timedelta(hours=23), "BTC", E)]
    assert D.coverage(inside, "BTC", E)["covered"]
    outside = [_snap(E - timedelta(hours=22, minutes=59), "BTC", E), _snap(E - timedelta(hours=25, minutes=1), "BTC", E)]
    c = D.coverage(outside, "BTC", E)
    assert not c["covered"] and c["window_snaps"] == 0 and c["prev_snap"] and c["next_snap"]
    not_listed = [_snap(E - timedelta(hours=24), "BTC", None)]
    c = D.coverage(not_listed, "BTC", E)
    assert not c["covered"] and c["window_snaps"] == 1 and c["window_ok"] == 1 and c["window_listed"] == 0
    bad_block = [_snap(E - timedelta(hours=24), "BTC", E, ok=False)]
    assert D.coverage(bad_block, "BTC", E)["window_ok"] == 0


def test_d_opt_2_projection():
    n = (D.PROJ_LAST - D.PROJ_FIRST).days + 1
    assert n == 176
    assert D.projection(4, 0.5) == pytest.approx(4 + 88)
    assert D.projection(4, None) is None
