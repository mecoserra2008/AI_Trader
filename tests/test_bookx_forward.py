"""BOOKX forward marker: point-in-time cumulative marks, idempotency, revisions booked when first known, weights."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.bookx import forward as F


@pytest.fixture
def tmp_marks(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "MARKS", tmp_path / "marks.jsonl")
    monkeypatch.setattr(F, "FWD", tmp_path)
    return tmp_path


def _s(vals: dict) -> pd.Series:
    return pd.Series(list(vals.values()), index=pd.to_datetime(list(vals.keys())))


def test_marks_idempotent_and_pit(tmp_marks):
    fams = {"A": "XTA-CRYPTO", "B": "TRENDSR-FUT"}
    now1 = datetime(2026, 12, 25, 23, 40, tzinfo=UTC)                     # crypto complete through 12-24, TradFi 12-25
    lat = {"A": _s({"2026-12-22": 9.0, "2026-12-23": 0.01, "2026-12-24": 0.02}),
           "B": _s({"2026-12-23": 0.001, "2026-12-24": 0.002, "2026-12-25": -0.001})}
    r1 = F.record_marks(lat, ["A", "B"], now1, fams)
    assert {r["sid"]: r["day"] for r in r1} == {"A": "2026-12-24", "B": "2026-12-25"}
    assert F.record_marks(lat, ["A", "B"], now1, fams) == []               # idempotent
    # next day: A's 12-24 is revised (trade MTM re-attributed at exit) and 12-25 arrives
    lat2 = {"A": _s({"2026-12-23": 0.01, "2026-12-24": 0.05, "2026-12-25": -0.01}), "B": lat["B"]}
    now2 = datetime(2026, 12, 26, 23, 40, tzinfo=UTC)
    F.record_marks(lat2, ["A", "B"], now2, fams)
    pit = F.pit_returns()
    # the backtest day 12-22 never enters; first mark lumps 12-23..12-24; the revision (+0.03) is booked on 12-25
    assert pit.loc["2026-12-24", "A"] == pytest.approx(0.03)
    assert pit.loc["2026-12-25", "A"] == pytest.approx(0.03 - 0.01)
    assert pit["A"].sum() == pytest.approx(0.01 + 0.05 - 0.01)             # nothing lost, nothing back-dated
    assert pit.loc["2026-12-25", "B"] == pytest.approx(0.002)


def test_complete_day_rules():
    late = datetime(2027, 1, 5, 23, 35, tzinfo=UTC)
    early = datetime(2027, 1, 5, 10, 0, tzinfo=UTC)
    assert F.complete_day("TRENDSR-FUT", late) == pd.Timestamp("2027-01-05")
    assert F.complete_day("TRENDSR-FUT", early) == pd.Timestamp("2027-01-04")
    assert F.complete_day("XTA-CRYPTO", late) == pd.Timestamp("2027-01-04")


def test_f1_weights_renormalised(monkeypatch):
    fz = {"weights": {"a1": 0.1, "a2": 0.1, "b1": 0.2, "c1": 0.6}}
    fam = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}
    monkeypatch.setattr(F, "frozen", lambda: fz)
    monkeypatch.setattr(F, "family_of", lambda s: fam[s])
    w = F.f1_weights(["a1", "a2", "b1"])                                   # C not producible
    assert w == pytest.approx({"a1": 0.25, "a2": 0.25, "b1": 0.5})
    assert np.isclose(sum(w.values()), 1.0)


def test_reconcile_refuses_after_forward_data(tmp_marks):
    F.MARKS.write_text('{"sid": "x", "day": "2026-12-23", "cum": 0.0}\n', encoding="utf-8")
    with pytest.raises(RuntimeError):
        F.reconcile()
