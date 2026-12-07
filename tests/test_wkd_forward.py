"""BIAS stage 2: the WKD forward stream (research.wkd_forward) feeding H-WKD-3 forward."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research import wkd_forward as WF


def _trades(n_weeks: int = 4, we_r: float = -0.5, wd_r: float = 0.3, start: datetime = datetime(2026, 12, 7, tzinfo=UTC)) -> pl.DataFrame:
    rows = []
    for w in range(n_weeks):
        mon = start + timedelta(weeks=w)
        fri = (mon + timedelta(days=4)).date()
        for k in range(3):
            rows.append({"symbol": "BTCUSDT", "side": -1, "entry_ts": mon + timedelta(days=1, hours=4 * k), "exit_ts": mon + timedelta(days=2, hours=k),
                         "why": "signal", "r": wd_r + 0.05 * k, "in_w": False, "state": "MID", "friday": None})
            rows.append({"symbol": "ETHUSDT", "side": 1, "entry_ts": mon + timedelta(days=5, hours=4 * k), "exit_ts": mon + timedelta(days=6, hours=k),
                         "why": "signal", "r": we_r + 0.05 * k + 0.01 * w, "in_w": True, "state": "MID", "friday": fri})
    return pl.DataFrame(rows)


def test_forward_only_keeps_closed_trades_entered_after_the_start():
    t = _trades(2)
    early = t.head(1).with_columns(pl.lit(datetime(2026, 12, 1, tzinfo=UTC)).alias("entry_ts"))
    openp = t.head(1).with_columns(pl.lit("end").alias("why"))
    late = t.head(1).with_columns(pl.lit(datetime(2027, 1, 1, tzinfo=UTC)).alias("exit_ts"))
    f = WF.forward_only(pl.concat([t, early, openp, late]), datetime(2026, 12, 25, tzinfo=UTC))
    assert f.height == t.height


def test_statistic_matched_difference_and_oriented_t():
    st = WF.statistic(_trades(4))
    we = np.mean([-0.5 + 0.05 * k + 0.01 * w for w in range(4) for k in range(3)])
    assert st["D"] == pytest.approx(we - np.mean([0.3 + 0.05 * k for k in range(3)]))
    assert len(st["weekends"]) == 4 and st["t"] is not None and st["t"] < 0     # D far below -0.10: against non-inferiority
    assert WF.statistic(_trades(4, we_r=0.3))["t"] > 0
    assert WF.statistic(_trades(4).filter(~pl.col("in_w")))["D"] is None


def test_run_writes_status_history_in_ledger_format(tmp_path):
    t = _trades(3)
    doc = WF.run(datetime(2026, 12, 31, tzinfo=UTC), symbols=["BTCUSDT", "ETHUSDT", "SPYUSDT"],
                 trades_fn=lambda s, a: t.filter(pl.col("symbol") == s), out=tmp_path, log=lambda *_: None)
    test = doc["tests"][0]
    assert test["hypothesis"] == "H-WKD-3" and test["n"] == 3 and test["need"] == WF.NEED_WEEKENDS
    from ai_trader.research.biases import criterion_sign, status_at

    assert criterion_sign(test["criterion"]) == 1.0
    assert status_at(tmp_path / "status_history.jsonl", datetime(2026, 12, 31, 1, tzinfo=UTC))["tests"][0]["t"] == test["t"]
