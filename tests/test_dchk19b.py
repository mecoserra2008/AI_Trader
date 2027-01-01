"""Offline tests for DCHK19 part 2 (D-KNOWNTS-RERUN): the write-time wrapper, the late-key reduction, guards, and the
static check that ECMDTW's path (H-ED-1..4) never reads the lake."""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from ai_trader.research.dchk19b import common as C
from ai_trader.research.dchk19b import latekeys as LK
from ai_trader.research.dchk19b import wrap as W

ROOT = Path(__file__).resolve().parents[1]


def ms(*a) -> int:
    return int(datetime(*a, tzinfo=UTC).timestamp() * 1000)


def alt_rows() -> pl.DataFrame:
    ev = [datetime(2026, 12, 1, h, tzinfo=UTC) for h in (0, 1, 2)]
    kn = [datetime(2026, 12, 1, h + 1, tzinfo=UTC) for h in (0, 1, 2)]
    return pl.DataFrame({"source": ["deribit"] * 3, "series_id": ["dvol_close"] * 3, "entity": ["BTC"] * 3, "event_ts": ev,
                         "value": [50.0, 51.0, 52.0], "known_ts": kn}).with_columns(
        pl.col("event_ts").cast(pl.Datetime("ms", "UTC")), pl.col("known_ts").cast(pl.Datetime("ms", "UTC")))


def late_tab() -> pl.DataFrame:
    # hour 1 written 5 h late; hour 2 written 30 h late
    return pl.DataFrame({"source": ["deribit", "deribit"], "series_id": ["dvol_close", "dvol_close"], "entity": ["BTC", "BTC"],
                         "e": [ms(2026, 12, 1, 1), ms(2026, 12, 1, 2)], "k": [ms(2026, 12, 1, 2), ms(2026, 12, 1, 3)],
                         "w": [ms(2026, 12, 1, 7), ms(2026, 12, 2, 9)]})


def test_view_b_is_identity():
    df = alt_rows()
    assert W.adjust(df, "alt_series", datetime(2026, 12, 3, tzinfo=UTC), "B", late_tab()).equals(df)


def test_view_w_moves_known_ts_and_drops_rows_written_after_as_of():
    df = alt_rows()
    out = W.adjust(df, "alt_series", datetime(2026, 12, 1, 12, tzinfo=UTC), "W", late_tab())
    assert out.height == 2                                  # hour 2 written 12-02 09:00 > as_of
    kt = dict(zip(out["value"].to_list(), out["known_ts"].to_list(), strict=True))
    assert kt[50.0] == datetime(2026, 12, 1, 1, tzinfo=UTC)  # on time: unchanged
    assert kt[51.0] == datetime(2026, 12, 1, 7, tzinfo=UTC)  # late: known at its write time
    assert out.columns == df.columns and out.schema == df.schema
    out2 = W.adjust(df, "alt_series", datetime(2026, 12, 3, tzinfo=UTC), "W", late_tab())
    assert out2.height == 3


def test_view_d_drops_every_late_row():
    out = W.adjust(alt_rows(), "alt_series", datetime(2026, 12, 3, tzinfo=UTC), "D", late_tab())
    assert out["value"].to_list() == [50.0]


def test_as_run_cut_applies_in_every_view():
    df = alt_rows()
    cut = ms(2026, 12, 1, 2, 30)
    cnt: dict = {"rows_in": 0, "removed_by_cut": 0, "late_rows_seen": 0, "rows_out": 0}
    out = W.adjust(df, "alt_series", datetime(2026, 12, 3, tzinfo=UTC), "B", late_tab(), cut, cnt)
    # hour 0 (known 01:00) kept; hour 1 known 02:00 but written 07:00 > cut -> removed; hour 2 known 03:00 > cut -> removed
    assert out["value"].to_list() == [50.0]
    assert cnt["removed_by_cut"] == 2 and cnt["rows_out"] == 1


def test_other_tables_pass_through_and_full_key_required():
    df = alt_rows()
    assert W.adjust(df, "funding", datetime(2026, 12, 3, tzinfo=UTC), "D", late_tab()).equals(df)
    with pytest.raises(KeyError):
        W.adjust(df.drop("entity"), "alt_series", datetime(2026, 12, 3, tzinfo=UTC), "D", late_tab())
    with pytest.raises(ValueError):
        W.adjust(df, "alt_series", datetime(2026, 12, 3, tzinfo=UTC), "X", late_tab())


def test_bars_key():
    ev = [datetime(2026, 12, 1, h, tzinfo=UTC) for h in (0, 1)]
    b = pl.DataFrame({"venue": ["bybit"] * 2, "price_type": ["last"] * 2, "freq": ["1h"] * 2, "symbol": ["BTCUSDT", "ETHUSDT"],
                      "event_ts": ev, "close": [1.0, 2.0], "known_ts": [datetime(2026, 12, 1, h + 1, tzinfo=UTC) for h in (0, 1)]})
    late = pl.DataFrame({"venue": ["bybit"], "price_type": ["last"], "freq": ["1h"], "symbol": ["ETHUSDT"], "e": [ms(2026, 12, 1, 1)],
                         "k": [ms(2026, 12, 1, 2)], "w": [ms(2026, 12, 1, 9)]})
    assert W.adjust(b, "bars", datetime(2026, 12, 2, tzinfo=UTC), "D", late)["symbol"].to_list() == ["BTCUSDT"]


def test_reduce_keeps_late_keys_only():
    tab = {"alt:svi": pl.DataFrame({"series_id": ["iv_atm_30", "iv_atm_30"], "entity": ["BTC", "BTC"], "e": [1, 2], "k": [1, 2],
                                    "w": [5, 2], "lag_min": [0.1, 0.0], "late": [True, False], "no_write": [False, False]}),
           "bars:bybit_last_1h": pl.DataFrame({"symbol": ["BTCUSDT"], "e": [1], "k": [1], "w": [9], "lag_min": [0.1], "late": [True],
                                               "no_write": [False]})}
    a, b = LK.reduce(tab)
    assert a.height == 1 and a["source"][0] == "deribit_svi"
    assert b.height == 1 and (b["venue"][0], b["price_type"][0], b["freq"][0]) == ("bybit", "last", "1h")


def test_guard_refuses_outside_and_lake():
    with pytest.raises(PermissionError):
        C.guard(ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(ROOT / "data" / "research" / "feedqa" / "x.json")


def _ai_imports(mod: str) -> set[str]:
    p = ROOT / "src" / Path(*mod.split("."))
    f = p.with_suffix(".py") if p.with_suffix(".py").is_file() else p / "__init__.py"
    if not f.is_file():
        return set()
    out = set()
    for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("ai_trader"):
            out.add(n.module)
            out |= {f"{n.module}.{a.name}" for a in n.names}
        elif isinstance(n, ast.Import):
            out |= {a.name for a in n.names if a.name.startswith("ai_trader")}
    return out


def test_ecmdtw_path_never_reads_the_lake():
    """H-ED-1..4: the ECMDTW code path (study / summary and their ai_trader imports) reads raw caches, never storage."""
    todo = ["ai_trader.research.ecmdtw.study", "ai_trader.research.ecmdtw.summary", "ai_trader.research.ecmdtw.core"]
    seen: set[str] = set()
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        todo += [x for x in _ai_imports(m) if x not in seen]
    assert not any(m.startswith("ai_trader.storage") for m in seen), sorted(m for m in seen if "storage" in m)
    for m in seen:
        p = ROOT / "src" / Path(*m.split("."))
        f = p.with_suffix(".py") if p.with_suffix(".py").is_file() else p / "__init__.py"
        if f.is_file():
            assert "read_asof(" not in f.read_text(encoding="utf-8"), m
