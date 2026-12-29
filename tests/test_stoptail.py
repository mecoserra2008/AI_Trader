"""STOPTAIL unit tests (offline, synthetic data only; no network, no lake)."""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research import mstape as MS
from ai_trader.research.stoptail import common as C
from ai_trader.research.stoptail import extract as X
from ai_trader.research.stoptail import read as R


@pytest.fixture
def out(tmp_path, monkeypatch):
    o = tmp_path / "stoptail"
    raw = tmp_path / "raw"
    for name, sub in (("C3", "c3"), ("TURN", "turnover"), ("EVENTS", "events"), ("TAPE", "tape"), ("PARTS", "tape_parts"),
                      ("TAIL", "tail"), ("STATUS", "status")):
        monkeypatch.setattr(C, name, o / sub)
    monkeypatch.setattr(C, "OUT", o)
    monkeypatch.setattr(C, "LOG", o / "log.jsonl")
    monkeypatch.setattr(C, "RAW_TMP", raw)
    monkeypatch.setattr(MS, "TMP", raw)
    return o


def test_age_groups_and_guard(out):
    g = C.age_group(np.array([0.0, 729.999, 730.0, 2000.0, np.nan]))
    assert list(g) == ["recent", "recent", "established", "established", "unknown"]
    lm = C.ms_of(datetime(2025, 1, 1, tzinfo=UTC))
    assert C.age_days([lm + 730 * C.DAY], [lm])[0] == pytest.approx(730.0)
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "config" / "x.yaml")
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "research" / "x.md")
    assert C.guard(out / "status" / "a.json").parent.exists()


def _sample(n_days=30, recent_tail=80.0, est_tail=20.0, n_rec=60, n_est=200, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        for g, n, tail, syms in (("recent", n_rec, recent_tail, ["RA", "RB", "RC", "RD"]), ("established", n_est, est_tail, ["EA", "EB", "EC"])):
            s = np.abs(rng.standard_t(3, n)) * 2.0
            k = max(1, n // 50)
            s[:k] = tail * (1 + 0.1 * rng.random(k))              # about 2 % of events in the tail
            for i, v in enumerate(s):
                rows.append((v, d, syms[i % len(syms)], g, d * C.DAY + i * 1000, "lake_instruments"))
    return pl.DataFrame(rows, schema=["S", "dayi", "symbol", "group", "t_trig", "launch_src"], orient="row")


def test_analyse_supports_both():
    r = R.analyse(_sample(), reps=300)
    a, e = r["AUD-STL-AGE"], r["AUD-STL-EST35"]
    assert a["run"] and a["D"] > 40 and a["p_gt"] < 0.01 and a["verdict"] == "supports"
    assert e["run"] and e["p99"] < 35 and e["p_lt"] < 0.01 and e["verdict"] == "supports"
    assert set(r["holm"]) == {"AUD-STL-AGE", "AUD-STL-EST35"}
    assert r["holm"]["AUD-STL-AGE"] >= a["p_gt"]


def test_analyse_contradicts_and_gate():
    r = R.analyse(_sample(recent_tail=20.0, est_tail=60.0), reps=300)
    assert r["AUD-STL-AGE"]["verdict"] == "contradicts"           # D credibly below the 10 bp margin
    assert r["AUD-STL-EST35"]["verdict"] == "contradicts"         # established p99 credibly above 35
    small = _sample(n_days=8)                                     # fewer than 10 days: the primary does not run
    r2 = R.analyse(small, reps=200)
    assert not r2["AUD-STL-AGE"]["run"] and r2["AUD-STL-AGE"]["verdict"] == "inconclusive"
    assert r2["holm"]["AUD-STL-AGE"] is None
    assert r2["holm"]["AUD-STL-EST35"] == pytest.approx(r2["AUD-STL-EST35"]["p_lt"])   # Holm over the one id that ran


def test_joint_draws_same_days_and_floor():
    days = np.repeat(np.arange(5), 10)
    grp = np.tile(np.array(["a"] * 5 + ["b"] * 5), 5)
    x = np.arange(50, dtype=float)
    d1 = R.joint_draws(days, grp, x, reps=50, seed=7)
    d2 = R.joint_draws(days, grp, x, reps=50, seed=7)
    assert np.array_equal(d1["a"], d2["a"]) and np.array_equal(d1["b"], d2["b"])
    assert R.p_boot_gt(np.full(100, 50.0), 10.0) == pytest.approx(1 / 101)
    assert R.p_boot_lt(np.full(100, 50.0), 10.0) == pytest.approx(1.0)
    assert R.verdict(0.01, 0.9) == "supports" and R.verdict(0.2, 0.01) == "contradicts" and R.verdict(None, None) == "inconclusive"


def _status(day: str, cov: float = 1.0, events: int = 5, missing: list | None = None):
    di = C.di_of(datetime.fromisoformat(day).replace(tzinfo=UTC))
    C.save(f"status/c3_{day}.json", {"coverage": cov})
    if not (C.STATUS / f"c3_{C.day_str(di - 1)}.json").exists():
        C.save(f"status/c3_{C.day_str(di - 1)}.json", {"coverage": 1.0})
    C.save(f"status/events_{day}.json", {"events": events})
    E = pl.DataFrame({"symbol": ["AAA"] * events, "day_idx": [di] * events})
    C.guard(C.EVENTS / f"{day}.parquet")
    E.write_parquet(C.EVENTS / f"{day}.parquet")
    C.save(f"status/tape_{day}.json", {"missing_dumps": missing or []})
    C.save(f"status/tape_{C.day_str(di + 1)}.json", {"missing_dumps": []})


def test_sample_days_rules(out):
    _status("2027-01-01")
    _status("2027-01-02", cov=0.3)                                # collector down most of the day
    _status("2027-01-03", missing=["AAA"])                        # every event lacks its dump
    _status("2027-01-04")
    s = X.sample_days(datetime(2027, 2, 1, tzinfo=UTC))
    assert s["days"][:2] == ["2027-01-01", "2027-01-04"]
    assert [k["reasons"] for k in s["skipped"]] == [["coverage"], ["missing_tape"]]
    assert not s["complete"] and not s["backstop"]
    # tape of 01-05 is written by _status('2027-01-04'), but events of 01-05 are not: 01-05 is pending and stops the walk
    assert s["pending"] == ["2027-01-05"]
    b = X.sample_days(C.READ_BACKSTOP)
    assert b["backstop"] and b["n"] == 2 and not b["pending"]


def test_read_refuses_before_condition(out, monkeypatch):
    monkeypatch.setattr(R, "existing_rows", lambda: [])
    g = R.check(datetime(2027, 2, 1, tzinfo=UTC))
    assert not g["ok"] and any("repro" in w for w in g["why"]) and any("sample not complete" in w for w in g["why"])
    with pytest.raises(SystemExit):
        R.run(record=False, now=datetime(2027, 2, 1, tzinfo=UTC))
    C.save("repro.json", {"all_pass": True})
    g = R.check(C.READ_BACKSTOP)                                  # backstop with no qualifying day: void, not refused
    assert g["ok"] and g["void"]
    monkeypatch.setattr(R, "existing_rows", lambda: ["AUD-STL-AGE"])
    assert not R.check(C.READ_BACKSTOP)["ok"]


def _dump(path, rows):
    with gzip.open(path, "wt") as f:
        f.write("timestamp,symbol,side,size,price,tickDirection,trdMatchID,grossValue,homeNotional,foreignNotional,RPI\n")
        for t, side, sz, px in rows:
            f.write(f"{t:.4f},AAAUSDT,{side},{sz},{px},ZeroPlusTick,x,0,{sz},{sz * px},0\n")


def test_tape_day_streams_verifies_and_deletes(out, monkeypatch):
    pi = C.di_of(datetime(2027, 1, 5, tzinfo=UTC))
    ms_j = pi * C.DAY + 3_600_000                                   # 01:00 UTC
    lv = 100.0
    E = pl.DataFrame({"symbol": ["AAAUSDT"], "i": [1], "side": pl.Series([1], dtype=pl.Int8), "k": pl.Series([1.0], dtype=pl.Float32),
                      "level": [lv], "j": [2], "tier": pl.Series([1], dtype=pl.Int8), "q": [100.0], "ms_j": [ms_j],
                      "day_idx": [pi], "day_lo": [pi], "trig_day": [pi]})
    C.guard(C.EVENTS / f"{C.day_str(pi)}.parquet")
    E.write_parquet(C.EVENTS / f"{C.day_str(pi)}.parquet")
    t0 = ms_j / 1000
    prints = [(t0 - 1, "Buy", 1.0, 100.5), (t0 + 0.5, "Sell", 0.5, 99.9), (t0 + 0.6, "Sell", 1.0, 99.8),
              ((pi + 1) * 86400 - 5, "Buy", 1.0, 101.0)]                # last print sits in the 19 s tail
    calls = []

    def fake(sym, day):
        calls.append((sym, day))
        C.RAW_TMP.mkdir(parents=True, exist_ok=True)
        p = C.RAW_TMP / f"{sym}_{day}.csv.gz"
        _dump(p, prints)
        return p

    monkeypatch.setattr(MS, "_download", fake)
    r = X.tape_day(pi, datetime(2027, 1, 7, tzinfo=UTC), workers=1)
    T = pl.read_parquet(C.TAPE / f"{C.day_str(pi)}.parquet")
    assert r["events"] == 1 and T.height == 1 and bool(T["found"][0])
    assert T["trig_px"][0] == pytest.approx(99.9)
    assert T["px_q"][0] == pytest.approx((99.9 * 0.5 + 99.8 * 1.0) / 1.5)   # whole prints until USD 100 is reached
    assert not list(C.RAW_TMP.glob("*.csv.gz"))                     # raw deleted after the rows were read back
    tail = pl.read_parquet(C.TAIL / C.day_str(pi) / "AAAUSDT.parquet")
    assert tail.height == 1
    assert not (C.PARTS / C.day_str(pi)).exists()
    assert calls == [("AAAUSDT", C.day_str(pi))]


def test_tape_defer_then_missing(out, monkeypatch):
    pi = C.di_of(datetime(2027, 1, 6, tzinfo=UTC))
    E = pl.DataFrame({"symbol": ["BBBUSDT"], "i": [1], "side": pl.Series([-1], dtype=pl.Int8), "k": pl.Series([2.0], dtype=pl.Float32),
                      "level": [10.0], "j": [2], "tier": pl.Series([1], dtype=pl.Int8), "q": [100.0], "ms_j": [pi * C.DAY + 7_200_000],
                      "day_idx": [pi], "day_lo": [pi], "trig_day": [pi]})
    C.guard(C.EVENTS / f"{C.day_str(pi)}.parquet")
    E.write_parquet(C.EVENTS / f"{C.day_str(pi)}.parquet")
    monkeypatch.setattr(MS, "_download", lambda sym, day: None)
    with pytest.raises(X.Defer):
        X.tape_day(pi, datetime(2027, 1, 7, 6, tzinfo=UTC), workers=1)
    r = X.tape_day(pi, datetime(2027, 1, 9, 6, tzinfo=UTC), workers=1)
    assert r["missing_dumps"] == ["BBBUSDT"] and r["missing_events"] == 1
    T = pl.read_parquet(C.TAPE / f"{C.day_str(pi)}.parquet")
    assert T.height == 1 and not bool(T["found"][0])
    st = json.loads((C.STATUS / f"tape_{C.day_str(pi)}.json").read_text(encoding="utf-8"))
    assert st["missing_dumps"] == ["BBBUSDT"]


def test_registered_constants():
    assert (C.AGE_N_DAYS, C.MARGIN_BP, C.EST_BUDGET_BP, C.N_QUAL, C.MIN_QUAL_BACKSTOP) == (730, 10.0, 35.0, 30, 20)
    assert C.START_DAY == datetime(2027, 1, 1, tzinfo=UTC) and C.LAST_DAY == datetime(2027, 2, 28, tzinfo=UTC)
    assert C.READ_BACKSTOP == datetime(2027, 3, 4, tzinfo=UTC) and C.COV_MIN == 0.5
    assert "SPYUSDT" in C.REFUSED and len(C.MARKK17) == 17
    assert X.TAIL_S == 19_000 and MS.MIN_FREE == 20e9
