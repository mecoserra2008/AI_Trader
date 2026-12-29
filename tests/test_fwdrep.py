"""Offline tests for FWDREP (block FWDREP): the reads refuse before their date / without the pins / without a passed
reproduction, the write guard, the extractor's no-op windows, verdict rules, and determinism of every statistic on fixtures.
No lake reads."""

import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.fwdrep import common as C
from ai_trader.research.fwdrep import cost as K
from ai_trader.research.fwdrep import extract as X
from ai_trader.research.fwdrep import wick as WK


# ------------------------------------------------------------------ guards
def test_write_guard_refuses_lake_and_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "repl2b" / "x.json")
    assert C.guard(C.OUT / "t" / "x.json").parent.exists()


def test_wick_read_refuses_before_date(monkeypatch):
    monkeypatch.setattr(WK, "build_window", lambda *a, **k: pytest.fail("data read before the date guard"))
    with pytest.raises(SystemExit, match="refuses"):
        WK.read(today=date(2027, 3, 4))


def test_cost_read_refuses_before_date(monkeypatch):
    monkeypatch.setattr(K, "tf_rows", lambda *a, **k: pytest.fail("data read before the date guard"))
    with pytest.raises(SystemExit, match="refuses"):
        K.read(today=date(2027, 2, 2))


def test_pins_guard_refuses_changed_file(tmp_path):
    p = tmp_path / "pins.json"
    good = C.current_pins()
    bad = {"files": {**good["files"], C.FROZEN_FILES[0]: "0" * 64}, "frozen_json": good["frozen_json"]}
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since the registration"):
        C.check_pins(C.HID_WICK, p)
    p.write_text(json.dumps(good), encoding="utf-8")
    C.check_pins(C.HID_WICK, p)          # unchanged files pass
    with pytest.raises(SystemExit, match="missing"):
        C.check_pins(C.HID_WICK, tmp_path / "none.json")


def test_repro_guard_refuses_without_pass(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "OUT", tmp_path)
    with pytest.raises(SystemExit, match="reproduction"):
        C.check_repro(C.HID_TFPEG, "tfpeg")
    (tmp_path / "repro.json").write_text(json.dumps({"tfpeg": {"pass": False}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="reproduction"):
        C.check_repro(C.HID_TFPEG, "tfpeg")
    (tmp_path / "repro.json").write_text(json.dumps({"tfpeg": {"pass": True}}), encoding="utf-8")
    C.check_repro(C.HID_TFPEG, "tfpeg")


def test_read_order_date_before_pins(monkeypatch):
    """After the date, a pin mismatch still refuses before any data is read."""
    monkeypatch.setattr(C, "check_pins", lambda hid, *a: C.refuse(hid, "pins (test)"))
    monkeypatch.setattr(WK, "build_window", lambda *a, **k: pytest.fail("data read before the pins guard"))
    monkeypatch.setattr(K, "tf_rows", lambda *a, **k: pytest.fail("data read before the pins guard"))
    with pytest.raises(SystemExit, match="pins"):
        WK.read(today=date(2027, 3, 5))
    with pytest.raises(SystemExit, match="pins"):
        K.read(today=date(2027, 2, 3))


# ------------------------------------------------------------------ extractor windows
def test_extract_noop_windows(tmp_path):
    assert "noop" in X.extract(now=datetime(2026, 12, 31, 23, 0, tzinfo=UTC))
    assert "noop" in X.extract(now=datetime(2027, 1, 1, 1, 59, tzinfo=UTC))
    assert "noop" in X.extract(now=datetime(2027, 2, 16, 12, 0, tzinfo=UTC))
    assert X.due_days(datetime(2027, 1, 2, 1, 59, tzinfo=UTC)) == []
    assert X.due_days(datetime(2027, 1, 2, 2, 0, tzinfo=UTC)) == [date(2027, 1, 1)]
    assert len(X.due_days(datetime(2027, 2, 10, tzinfo=UTC))) == 31


def test_extract_missing_partition_and_skip(tmp_path):
    class FakeLake:
        root = tmp_path / "lake"

    out = C.OUT / "test_tmp"
    r = X.build_day(FakeLake(), date(2027, 1, 3), "spot", C.SPOT_PAIRS, out, datetime(2027, 1, 4, 3, tzinfo=UTC))
    assert r.get("missing") is True
    out.mkdir(parents=True, exist_ok=True)
    (out / "2027-01-03.parquet").write_bytes(b"x")
    r = X.build_day(FakeLake(), date(2027, 1, 3), "spot", C.SPOT_PAIRS, out, datetime(2027, 1, 4, 3, tzinfo=UTC))
    assert r.get("skipped") is True
    (out / "2027-01-03.parquet").unlink()


def test_frozen_lists():
    assert len(C.TF_SYMBOLS) == 35 and not set(C.TF_EXCLUDE) & set(C.TF_SYMBOLS)
    assert len(C.SPOT_PAIRS) == 20
    assert C.WICK_LAST_BAR == datetime(2027, 2, 28, 23, tzinfo=UTC) + timedelta(hours=76)


# ------------------------------------------------------------------ fixtures and determinism
def _units(seed: int, t0: datetime, days: int, syms=("AAAUSDT", "BBBUSDT", "CCCUSDT")) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        for h in range(0, 24, 2):
            t = C.ms(t0 + timedelta(days=d, hours=h))
            for s in syms:
                for k in (1.5, 2.5, 4.0):
                    lo = rng.random() < 0.15
                    rows.append({"symbol": s, "t": t, "k": k, "side": "long", "t_cross": t + 3_600_000,
                                 "ctype": "last_only" if lo else "both", "safe1": bool(rng.random() < (0.8 if lo else 0.5)),
                                 "safe4": bool(rng.random() < 0.55), "dis": bool(rng.random() < (0.05 + 0.05 * syms.index(s)))})
    return pl.DataFrame(rows)


def test_wick_part_deterministic_and_short():
    u = _units(1, datetime(2027, 1, 1, tzinfo=UTC), 20)
    a = WK.wick_part(u)
    b = WK.wick_part(u)
    assert a == b and not a["data_short"] and a["delta"] > 0.1
    s = WK.wick_part(_units(1, datetime(2027, 1, 1, tzinfo=UTC), 3))
    assert s["data_short"]                                           # fewer than 15 crossing days


def test_wick_verdict_rules():
    ok = {"p_reg": 0.001, "p_opp": 1.0}
    assert WK.wick_verdict({"jan": ok, "feb": ok}, 0.002) == "supports"
    assert WK.wick_verdict({"jan": ok, "feb": {"p_reg": 0.2, "p_opp": 0.8}}, 0.4) == "inconclusive"
    assert WK.wick_verdict({"jan": ok, "feb": {"p_reg": 1.0, "p_opp": 0.01}}, 1.0) == "contradicts"
    assert WK.wick_verdict({"jan": ok, "feb": {"data_short": True}}, None) == "inconclusive"


def test_markgap_part_deterministic():
    syms = [f"S{i:02d}USDT" for i in range(40)]
    rng = np.random.default_rng(3)
    ref = {s: {"share": 0.02 + 0.003 * i, "n": 500} for i, s in enumerate(syms)}
    rows = []
    for i, s in enumerate(syms):
        p = 0.02 + 0.003 * i + rng.normal(0, 0.01)
        for j in range(150):
            rows.append({"symbol": s, "t": C.ms(C.JAN1) + j * 3_600_000, "dis": bool(rng.random() < max(p, 0.0))})
    u = pl.DataFrame(rows)
    a = WK.markgap_part(u, ref)
    b = WK.markgap_part(u.sample(fraction=1.0, shuffle=True, seed=5), ref)
    assert a == b and a["coins"] == 40 and a["rho"] > 0.5
    assert WK.markgap_part(u.filter(pl.col("symbol").is_in(syms[:10])), ref)["data_short"]


def test_halves_boundaries():
    s0, sp, s1 = C.ms(C.JAN1), C.ms(C.COST_SPLIT), C.ms(C.FEB1)
    h = K.halves([s0 - 1, s0, sp - 1, sp, s1 - 1, s1], sp, s0, s1)
    assert list(h) == ["", "A", "A", "B", "B", ""]


def _peg_fixture(seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    groups = {s: (1.0 if i < 10 else (6.0 if i >= 25 else 2.5)) for i, s in enumerate(C.TF_SYMBOLS)}
    for d in range(31):
        for s, mu in groups.items():
            for q in range(8):
                t = C.ms(C.JAN1 + timedelta(days=d, minutes=15 * q))
                for side in (1, -1):
                    rows.append({"symbol": s, "i": d * 96 + q, "t": t, "side": side, "filled": bool(rng.random() < 0.8), "w": 3,
                                 "cost": float(mu + rng.normal(0, 1.0))})
    return pl.DataFrame(rows)


def test_tf_stats_deterministic_and_verdict():
    P = _peg_fixture(11)
    groups = {"cheap": list(C.TF_SYMBOLS[:10]), "dear": list(C.TF_SYMBOLS[25:])}
    a = K.tf_stats(P, groups, C.ms(C.COST_SPLIT), C.ms(C.JAN1), C.ms(C.FEB1))
    b = K.tf_stats(P.reverse(), groups, C.ms(C.COST_SPLIT), C.ms(C.JAN1), C.ms(C.FEB1))
    assert a["p_decisive"] == pytest.approx(b["p_decisive"], rel=1e-12)
    assert not a["data_short"] and a["halves"]["A"]["pass"] and a["halves"]["B"]["pass"]
    assert K.tf_verdict(a, a["p_decisive"]) == "supports"
    short = K.tf_stats(P.filter(pl.col("t") < C.ms(C.JAN1 + timedelta(days=3))), groups, C.ms(C.COST_SPLIT), C.ms(C.JAN1), C.ms(C.FEB1))
    assert short["data_short"] and K.tf_verdict(short, None) == "inconclusive"


def test_spot_trait_deterministic():
    rng = np.random.default_rng(2)
    base = {s: 0.05 * (i + 1) for i, s in enumerate(C.SPOT_PAIRS)}

    def table(day0: int, days: int, noise: float) -> pl.DataFrame:
        rows = []
        for d in range(days):
            for s, m in base.items():
                rows.append({"symbol": s, "day": day0 + d, "s": float(96 * (m + rng.normal(0, noise))), "n": 96})
        return pl.DataFrame(rows)

    ref = table(20_000, 28, 0.01)
    new = table(20_100, 15, 0.01)
    a = K.trait(ref, new, K.SPOT_BAR)
    b = K.trait(ref, new.reverse(), K.SPOT_BAR)
    assert a["rho"] == b["rho"] and a["unit_boot"] == b["unit_boot"] and a["day_boot"] == b["day_boot"]
    assert a["pass"] and a["rho"] > 0.9
    r = {"halves": {"A": a, "B": a}, "data_short": False, "p_decisive": a["p_decisive"]}
    assert K.spot_verdict(r, a["p_decisive"]) == "supports"
    assert K.trait(ref, new.filter(pl.col("symbol").is_in(list(C.SPOT_PAIRS[:5]))), K.SPOT_BAR)["data_short"]


def test_holm_and_fisher():
    h = C.holm({"a": 0.01, "b": 0.04})
    assert h == {"a": 0.02, "b": 0.04}
    assert C.fisher_p_gt(0.9, 20, 0.5) < 0.01 < C.fisher_p_gt(0.55, 20, 0.5)
