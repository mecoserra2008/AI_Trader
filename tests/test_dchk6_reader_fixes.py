"""DCHK-6 reader / label fixes (offline): D-EXE-5 fill dedupe, D-MR-2 NN score dedupe, D-EXE-8 RULE label,
D-FRH-10 additive ISO as_of on the rvx / acfr cycle lines."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from ai_trader.agent import live_scorecard as ls
from ai_trader.agent import scorecard as sc
from ai_trader.live import score
from ai_trader.livedash.store import Store
from ai_trader.research import rvx_forward as RF
from ai_trader.research.acfr import forward as AF

V = {"model_id": "claude-opus-5-5", "prompt_version": "v0.1", "exec_version": "live-pegged-v1", "live_profile_hash": "abc"}
T0 = 1_794_700_800_000  # 2026-11-15 00:00 UTC


def _w(root: Path, kind: str, rows: list[dict]) -> None:
    d = root / "2026-11-15"
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{kind}.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"type": kind, **r}) + "\n")


def _journal(root: Path, dup: int) -> None:
    _w(root, "order", [{"action": "entry_done", "trade_id": "t1", "symbol": "BTCUSDT", "side": "long", "tier": "liquid", "qty": 0.003,
                        "filled_qty": 0.003, "reason": "filled", "submitted_ms": T0, "time_to_first_fill_ms": 4_000, "window_ms": 900_000,
                        "paper_slip_bps": 1.3, "slip_bps_vs_mid": 1.0, "versions": V}])
    entry = [{"leg": "entry", "trade_id": "t1", "exec_id": "e-1", "exec_qty": 0.002, "exec_ms": T0 + 4_000, "slip_bps_vs_mid": 1.0, "versions": V},
             {"leg": "entry", "trade_id": "t1", "exec_id": "e-2", "exec_qty": 0.001, "exec_ms": T0 + 5_000, "slip_bps_vs_mid": 4.0, "versions": V}]
    exit_ = {"leg": "exit", "trade_id": "t1", "exec_id": "x-1", "exec_qty": 0.003, "exit_kind": "StopLoss", "slip_bps_vs_stop": 2.0, "versions": V}
    _w(root, "fill", entry + [exit_] * (1 + dup))
    for _ in range(1 + dup):   # 'closed' re-journalled as well (the watchdog crash loop)
        _w(root, "position_update", [{"action": "closed", "trade_id": "t1", "realised_usd": -1.5, "r_net": -1.0, "closed_ms": T0 + 3_600_000, "versions": V}])


# ---------------------------------------------------------------- D-EXE-5

def test_unique_fills_keeps_first_per_exec_id_and_rows_without_one() -> None:
    rows = [{"exec_id": "a", "v": 1}, {"exec_id": "a", "v": 2}, {"exec_id": "b", "v": 3}, {"v": 4}, {"v": 4}, {"exec_id": "", "v": 5}]
    assert [r["v"] for r in ls.unique_fills(rows)] == [1, 3, 4, 4, 5]


def test_duplicate_exit_fills_leave_the_cards_identical(tmp_path: Path) -> None:
    _journal(tmp_path / "clean", dup=0)
    _journal(tmp_path / "dup", dup=5)
    a, b = ls.scorecard(tmp_path / "clean"), ls.scorecard(tmp_path / "dup")
    assert [vars(x) for x in a] == [vars(x) for x in b]
    c = a[0]
    assert c.stop_exits_liquid == 1 and c.stop_slip_mean_bps == 2.0 and c.closed == 1 and c.mean_r == -1.0
    assert abs(c.slip_mean_bps - 2.0) < 1e-12          # VWAP of the two distinct entry executions


def test_a_repeated_exec_id_counts_once_in_the_vwap(tmp_path: Path) -> None:
    _journal(tmp_path, dup=0)
    # the same execution journalled again (same exec_id), even with a different logged slip, is not a second fill
    _w(tmp_path, "fill", [{"leg": "entry", "trade_id": "t1", "exec_id": "e-2", "exec_qty": 0.001, "exec_ms": T0 + 5_000, "slip_bps_vs_mid": 40.0, "versions": V}])
    t = ls.trades(tmp_path)[0]
    assert abs(t.entry_slip_bps - 2.0) < 1e-12


# ---------------------------------------------------------------- D-MR-2

def _scores() -> list[dict]:
    a = {"id": "nn-20261210T01", "horizon": "1h", "abs_r_pct": 2.0, "sigma_pct": 1.0, "r_pct": 2.0, "window_start": "2026-12-10T01:00:00+00:00",
         "scored_at": "2026-12-10T02:03:00+00:00"}
    b = {"id": "nn-20261210T01", "horizon": "24h", "abs_r_pct": 0.5, "sigma_pct": 1.0, "r_pct": -0.5, "window_start": "2026-12-10T01:00:00+00:00",
         "scored_at": "2026-12-11T01:03:00+00:00"}
    c = {"id": "nn-20261210T02", "horizon": "1h", "abs_r_pct": 0.1, "sigma_pct": 1.0, "r_pct": 0.1, "window_start": "2026-12-10T02:00:00+00:00",
         "scored_at": "2026-12-10T03:03:00+00:00"}
    return [a, {**a, "scored_at": "2026-12-10T02:33:00+00:00"}, {**a, "scored_at": "2026-12-10T03:03:00+00:00"}, b, c]


def test_first_scores_one_row_per_id_and_horizon_first_wins() -> None:
    s = _scores()
    u = score.first_scores(s)
    assert [(x["id"], x["horizon"]) for x in u] == [("nn-20261210T01", "1h"), ("nn-20261210T01", "24h"), ("nn-20261210T02", "1h")]
    assert u[0]["scored_at"] == "2026-12-10T02:03:00+00:00"
    assert score.first_scores(u) == u and score.first_scores([]) == []


def test_p_abs_above_sigma_ignores_repeated_scores() -> None:
    s = _scores()
    assert score.p_abs_above_sigma(s) == 1 / 3          # naive rows would give 3 / 5
    assert score.p_abs_above_sigma([]) is None


def test_livedash_store_scores_are_deduped(tmp_path: Path) -> None:
    for v in ("live_nn", "live_nn_v2"):
        d = tmp_path / "data" / "journal" / v
        d.mkdir(parents=True)
        (d / "scores.jsonl").write_text("".join(json.dumps(x) + "\n" for x in _scores()), encoding="utf-8")
    st = Store(tmp_path)
    assert len(st.scores("v1")) == 3 and len(st.scores("v2")) == 3
    assert (tmp_path / "data" / "journal" / "live_nn" / "scores.jsonl").read_text(encoding="utf-8").count("\n") == 5   # journal untouched


# ---------------------------------------------------------------- D-EXE-8

def test_rule_book_is_labelled_as_the_feasible_set_given_the_ai_book() -> None:
    row = {"session": "S1", "day": "2026-12-28", "id": "zoo-BTCU", "symbol": "BTCUSDT", "sleeve": "trend_zoo_ew", "side": "short", "rr": None,
           "blocked": False, "ai": False, "test": False, "phase4": True, "decided": True, "p_quant": None, "p_final": None, "R": -1.0,
           "status": "stop", "closed": None}
    books = [r["book"] for r in sc.summary(pl.DataFrame([row]))]
    assert sc.RULE_BOOK == "RULE (feasible set given the AI book)" and sc.RULE_BOOK in books
    assert "RULE (sleeves, no Claude)" not in books
    assert "FEASIBLE SET GIVEN THE AI" in (sc.__doc__ or "")


# ---------------------------------------------------------------- D-FRH-10

def test_cycle_as_of_is_iso_utc_of_now_ms() -> None:
    now_ms = 1798761600000 + 6 * 60_000 + 1_234          # 2027-01-01 00:06:01.234 UTC
    for mod in (RF, AF):
        s = mod.cycle_as_of(now_ms)
        assert s == "2027-01-01T00:06:01+00:00"
        assert datetime.fromisoformat(s) == datetime.fromtimestamp(now_ms // 1000, UTC)


def test_acfr_status_reads_old_and_new_cycle_lines(tmp_path: Path) -> None:
    old = {"origin": 1798761600000, "forecasts": 0, "realised": 0, "profile_weeks": 0, "errors": {}, "calls": 0, "now_ms": 1798761900000}
    new = {**old, "origin": old["origin"] + 3_600_000, "now_ms": old["now_ms"] + 3_600_000}
    new["as_of"] = AF.cycle_as_of(new["now_ms"])
    AF.append_jsonl(tmp_path / "cycles.jsonl", [old])
    assert AF.status(tmp_path)["last_cycle_utc"] == "2027-01-01T00:05+00:00"          # a line without as_of still reads
    AF.append_jsonl(tmp_path / "cycles.jsonl", [new])
    st = AF.status(tmp_path)
    assert st["cycles"] == 2 and st["last_cycle_utc"] == "2027-01-01T01:05+00:00" and st["last_cycle"]["origin"] == new["origin"]
