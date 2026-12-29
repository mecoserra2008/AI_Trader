"""Block DESKCAL (H-DCAL-1..4, H-PROC-1..4): guard refusal and determinism on synthetic fixtures (offline; no lake read,
no write outside a temporary directory)."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest
from scipy import stats

from ai_trader.research.deskcal import common as C
from ai_trader.research.deskcal import dcal1, dcal2, dcal3, dcal4, proc


@pytest.fixture(autouse=True)
def _sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OUT", tmp_path / "out")
    monkeypatch.setattr(C, "ledger_n", lambda label: {"label": label})


# ------------------------------------------------------------------ common
def test_count_gate_refuses_then_passes_and_backstop():
    with pytest.raises(SystemExit, match="refuses"):
        C.count_gate("H-PROC-3", {"ids": 19}, date(2027, 6, 1))
    assert C.count_gate("H-PROC-3", {"ids": 25}, date(2027, 6, 1)) == {"ids": 20}
    assert C.count_gate("H-PROC-3", {"ids": 12}, date(2027, 12, 31)) == {"ids": 12}
    with pytest.raises(SystemExit, match="closes unread"):
        C.count_gate("H-PROC-3", {"ids": 9}, date(2028, 1, 5))


def test_guard_refuses_outside_out(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "elsewhere.json")
    assert C.guard(C.OUT / "x.json").name == "x.json"


def test_stats_helpers():
    p = [0.1] * 30
    pmf = C.poisson_binomial_pmf(p)
    assert np.allclose(pmf, stats.binom.pmf(np.arange(31), 30, 0.1))
    assert C.interval_score(-1, 1, 0.5, 0.2) == pytest.approx(2.0)
    assert C.interval_score(-1, 1, 2.0, 0.2) == pytest.approx(2.0 + 10 * 1.0)
    s = np.arange(1, 101) / 100
    assert C.conformal_quantile(s, 0.9) == pytest.approx(0.91)   # rank ceil(101 x 0.9) = 91
    assert math.isinf(C.conformal_quantile([0.1, 0.2], 0.9))
    assert C.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}


# ------------------------------------------------------------------ DCAL-1
def _session(root, name, as_of, rows, pipeline=False):
    d = root / name
    d.mkdir(parents=True)
    (d / "session.json").write_text(json.dumps({"session_id": name, "as_of": as_of, "pipeline_test": pipeline}), encoding="utf-8")
    (d / "candidates.json").write_text(json.dumps(rows), encoding="utf-8")


def _cand(sym, t0, kind):
    base = {"symbol": sym, "side": "long", "sleeve": "trend_tsmom30", "signal_close": t0, "entry": 100.0, "stop": 95.0, "net_er": 0.2,
            "gate": {"decision": "allow", "blocked_by": [], "reasons": [], "warnings": []}, "blocked": ""}
    if kind == "blocked":
        base["gate"] = {"decision": "block", "blocked_by": ["R-PX-9"], "reasons": ["block R-PX-9"], "warnings": []}
        base["blocked"] = "gate: block R-PX-9"
    elif kind == "new_rule":
        base["gate"] = {"decision": "block", "blocked_by": ["R-NEW-999"], "reasons": ["block R-NEW-999"], "warnings": []}
        base["blocked"] = "gate: block R-NEW-999"
    elif kind == "ev":
        base["blocked"] = "net E[R] -0.05 below the paper gate"
    return base


def _sessions(root, n_days=50):
    t = datetime(2027, 1, 1, tzinfo=UTC)
    _session(root, "S20261230-0009", "2026-12-30T00:09:00Z", [_cand("BTCUSDT", "2026-12-30T00:00:00Z", "taken")])   # before start
    for i in range(n_days):
        day = t + timedelta(days=i)
        kind = "blocked" if day.weekday() >= 5 or i % 3 == 0 else "taken"
        rows = [_cand(s, day.isoformat(), kind) for s in ("BTCUSDT", "ETHUSDT")] + [_cand("SOLUSDT", day.isoformat(), "new_rule"),
                                                                                  _cand("XRPUSDT", day.isoformat(), "ev")]
        _session(root, f"S{day:%Y%m%d}-0009", (day + timedelta(minutes=9)).isoformat(), rows)
        _session(root, f"S{day:%Y%m%d}-0409", (day + timedelta(hours=4)).isoformat(), rows)   # duplicates: first session wins
    _session(root, "S20270301-2359", "2027-03-01T23:59:00Z", [_cand("BTCUSDT", "2027-02-28T00:00:00Z", "taken")], pipeline=True)


def _bars():
    rng = np.random.default_rng(7)
    t0 = datetime(2026, 12, 1, tzinfo=UTC)
    n = 24 * 150
    ts = np.array([int((t0 + timedelta(hours=i)).timestamp() * 1000) for i in range(n)], dtype=np.int64)
    cache = {}

    def read(sym, start):
        if sym not in cache:
            cl = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
            cache[sym] = (ts, cl * 1.002, cl * 0.998, cl)
        return cache[sym]

    return read


def test_dcal1_categories_status_and_refusal(tmp_path):
    _sessions(tmp_path, 10)
    cs = dcal1.candidates(tmp_path)
    cats = {c["cat"] for c in cs}
    assert cats == {"taken", "blocked", "desc_new_rule", "other"}
    assert all(c["t0"] >= C.DCAL_FROM for c in cs)
    assert len({(c["symbol"], c["t0"]) for c in cs}) == len(cs)            # unique, first session wins
    st = dcal1.status(tmp_path, today=date(2027, 1, 20))
    assert st["blocked_days_complete"] + st["taken_days_complete"] == 10
    with pytest.raises(SystemExit, match="refuses"):
        dcal1.read(today=date(2027, 1, 20), sessions_dir=tmp_path, bars=_bars())


def test_dcal1_read_is_deterministic(tmp_path):
    _sessions(tmp_path, 75)
    kw = {"today": date(2027, 4, 1), "sessions_dir": tmp_path, "as_of": datetime(2027, 4, 1, tzinfo=UTC)}
    a = dcal1.read(bars=_bars(), **kw)
    b = dcal1.read(bars=_bars(), **kw)
    assert a["verdict"] in ("supports", "contradicts", "inconclusive")
    assert a["welch_days"] == b["welch_days"] and a["window_end_day"] == b["window_end_day"]
    assert a["blocked_days"] >= 24 and a["taken_days"] >= 24
    assert a["descriptive_rows"]["desc_new_rule"] > 0


# ------------------------------------------------------------------ DCAL-2
def _nn_line(S, *, cfg=dcal2.PIN["config_hash"], flags=(), lo=-1.0, hi=1.0):
    band = {str(L): {"lo_pct": lo * (1.2 if L == 90 else 1.0), "hi_pct": hi * (1.2 if L == 90 else 1.0)} for L in (80, 90, 95)}
    return {"id": f"v21-{S:%Y%m%dT%H}", "schema": dcal2.PIN["schema"], "config_hash": cfg, "forecast_hour": S.isoformat(),
            "logged_at": S.isoformat(), "flags": list(flags),
            "models": {"pnn_1h": {"pt_sha256": dcal2.PIN["pnn_1h_pt"], "frozen_json_sha256": dcal2.PIN["pnn_1h_frozen"]},
                       "pnn_1d": {"pt_sha256": dcal2.PIN["pnn_1d_pt"], "frozen_json_sha256": dcal2.PIN["pnn_1d_frozen"]}},
            "net": {"1h": {"band": band}, "24h": {"band": band}}}


def _nn_journal(root, start, hours, seed=3):
    rng = np.random.default_rng(seed)
    lines, scores = [], []
    for i in range(hours):
        S = start + timedelta(hours=i)
        flags = ("replay",) if i == 5 else ()
        cfg = "deadbeefdeadbeef" if i == 6 else dcal2.PIN["config_hash"]
        lines.append(_nn_line(S, cfg=cfg, flags=flags))
        for h in ("1h", "24h"):
            scores.append({"id": f"v21-{S:%Y%m%dT%H}", "horizon": h, "r_pct": float(rng.normal(0, 0.6)),
                           "scored_at": (S + timedelta(hours=25)).isoformat()})
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{start:%Y-%m-%d}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    (root / "scores.jsonl").write_text("".join(json.dumps(x) + "\n" for x in scores), encoding="utf-8")


def test_dcal2_calibration_eligibility_and_loss(tmp_path):
    j = tmp_path / "nn"
    _nn_journal(j, datetime(2026, 12, 1, tzinfo=UTC), 200)
    P = dcal2.pairs(j)
    assert len(P["1h"]) == 198                                        # one replay line and one foreign config dropped
    cal = dcal2.calibrate(j, cutoff=datetime(2026, 12, 31, tzinfo=UTC))
    s = dcal2.scale_scores(P["1h"], 80)
    assert cal["cal"]["1h"]["80"]["c"] == pytest.approx(C.conformal_quantile(s, 0.8))
    assert cal == dcal2.calibrate(j, cutoff=datetime(2026, 12, 31, tzinfo=UTC))
    x = {"r": 0.5, "bands": {80: (-1.0, 1.0), 90: (-1.2, 1.2)}}
    ch = {"80": {"c": 0.5}, "90": {"c": 0.5}}
    raw = (C.interval_score(-1, 1, 0.5, 0.2) + C.interval_score(-1.2, 1.2, 0.5, 0.1)) / 2
    con = (C.interval_score(-0.5, 0.5, 0.5, 0.2) + C.interval_score(-0.6, 0.6, 0.5, 0.1)) / 2
    assert dcal2.loss_diff(x, ch) == pytest.approx(raw - con)


def test_dcal2_read_refuses_before_count_and_on_calibration_mismatch(tmp_path):
    j = tmp_path / "nn"
    _nn_journal(j, datetime(2027, 1, 1, tzinfo=UTC), 100)
    with pytest.raises(SystemExit, match="required units"):
        dcal2.read(today=date(2027, 1, 10), jdir=j)
    j2 = tmp_path / "nn2"
    _nn_journal(j2, datetime(2027, 1, 1, tzinfo=UTC), 24 * 62)
    with pytest.raises(SystemExit, match="does not reproduce"):
        dcal2.read(today=date(2027, 3, 10), jdir=j2)                # synthetic logs cannot reproduce the frozen calibration
    F = dcal2.forward(dcal2.pairs(j2))
    assert all(x["forecast_hour"].hour == 0 for x in F["24h"])
    a, b = dcal2.decide(F, {"1h": 1440, "24h": 60}, dcal2.CAL), dcal2.decide(F, {"1h": 1440, "24h": 60}, dcal2.CAL)
    assert a == b and a["verdict"] in ("supports", "contradicts", "inconclusive")


# ------------------------------------------------------------------ DCAL-3
def test_dcal3_forecast_rows_and_contrast():
    t = datetime(2027, 1, 1, tzinfo=UTC)
    lines = [{"symbol": "BTCUSDT", "version": dcal3.VERSION, "spec_in_force": "robust_bc", "run_ts": "2027-01-01T00:03:00+00:00",
              "h": {"1h": {"bar_start": t.isoformat(), "late": False, "robust_bc": 0.01}}},
             {"symbol": "BTCUSDT", "version": dcal3.VERSION, "spec_in_force": "robust_bc", "run_ts": "2027-01-01T00:05:00+00:00",
              "h": {"1h": {"bar_start": t.isoformat(), "late": False, "robust_bc": 0.02}}},
             {"symbol": "BTCUSDT", "version": "risk.sigma.v2", "run_ts": "2027-01-01T00:01:00+00:00",
              "h": {"1h": {"bar_start": t.isoformat(), "late": False, "robust_bc": 0.03}}},
             {"symbol": "BTCUSDT", "version": dcal3.VERSION, "run_ts": "2026-12-31T23:03:00+00:00",
              "h": {"1h": {"bar_start": "2026-12-31T23:00:00+00:00", "late": False, "robust_bc": 0.03}}}]
    rows = dcal3.forecast_rows(lines)
    assert len(rows) == 1 and rows[0]["sigma"] == 0.01
    rng = np.random.default_rng(1)
    xs = []
    for i in range(24 * 30):
        bs = t + timedelta(hours=i)
        for s, st in (("A", "low"), ("B", "normal"), ("C", "high")):
            shift = {"low": 0.3, "normal": 0.0, "high": -0.3}[st]
            xs.append({"symbol": s, "h": "1h", "bar_start": bs, "state": st, "y": shift + rng.normal(0, 0.5)})
            if i % 4 == 0:
                xs.append({"symbol": s, "h": "4h", "bar_start": bs, "state": st, "y": shift + rng.normal(0, 0.5)})
    d1, d2 = dcal3.decide(xs), dcal3.decide(xs)
    assert d1 == d2
    assert d1["verdict"] == "supports" and d1["per_horizon"]["1h"]["contrast"] > 0


def test_dcal3_and_dcal4_refuse_before_read_date():
    with pytest.raises(SystemExit, match="read date"):
        dcal3.read(today=date(2027, 3, 2))
    with pytest.raises(SystemExit, match="read date"):
        dcal4.read(today=date(2027, 7, 1))


# ------------------------------------------------------------------ DCAL-4
def test_dcal4_row_at_and_brier_test(tmp_path):
    p = tmp_path / "history.jsonl"
    rows = [{"as_of": "2026-12-31T23:05:00+00:00", "version": "biases.v1", "t": {"R-A-1": [1.0, 0.8, 1.0]}},
            {"as_of": "2027-01-01T00:05:00+00:00", "version": "biases.v1", "t": {"R-A-1": [1.0, 0.9, 1.0]}},
            {"as_of": "2026-12-31T23:30:00+00:00", "version": "biases.v0", "t": {}}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows) + "{torn\n", encoding="utf-8")
    hr = dcal4.history_rows(p)
    assert dcal4.row_at(hr, datetime(2027, 1, 1, tzinfo=UTC))["as_of"].startswith("2026-12-31T23:05")
    st = dcal4.status(p, today=date(2027, 2, 15))
    assert st["origins_passed"] == 2 and st["windows_closed"] == 1
    recs = [{"rule": f"R-{i % 7}", "p": 0.9 if i % 2 else 0.2, "p0": 0.6, "y": int(i % 2)} for i in range(40)]
    a, b = dcal4.brier_test(recs), dcal4.brier_test(recs)
    assert a == b and a["mean_d"] > 0 and a["p_gt"] < 0.05


# ------------------------------------------------------------------ PROC
def _row(hid, ts, seg, verdict, **m):
    return {"ts": ts, "id": hid, "segment": seg, "verdict": verdict, "metrics": m, "data": "", "note": ""}


def test_proc_population_uses_first_row_timestamp(tmp_path):
    rows = [_row("H-OLD-1", "2026-12-29T11:59:59+00:00", "llm_in_sample", "supports"),
            _row("H-OLD-1", "2027-01-05T00:00:00+00:00", "clean_holdout", "supports"),
            _row("H-NEW-1", "2026-12-29T12:00:00+00:00", "llm_in_sample", "supports", t=3.0, n=100, mean=0.2),
            _row("H-NEW-1", "2027-01-05T00:00:00+00:00", "clean_holdout", "inconclusive", t=0.5, n=100, mean=0.05),
            {"ts": "not a time", "id": "H-BAD-1", "segment": "clean_holdout", "verdict": "supports"}]
    (tmp_path / "research").mkdir()
    (tmp_path / "research" / "hypotheses_results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    pop = proc.population(proc.load_rows(tmp_path))
    assert set(pop) == {"H-NEW-1"}
    r3 = proc.proc3_records(pop)
    assert len(r3) == 1 and r3[0]["key"] == "mean" and r3[0]["ratio"] == pytest.approx(0.25)
    for hid in proc.IDS:
        with pytest.raises(SystemExit, match="refuses"):
            proc.read(hid, today=date(2027, 3, 1), root=tmp_path)


def test_parse_mde_rule():
    assert proc.parse_mde("MDE ~0.16 sd IS / ~0.52 sd HO") == (0.16, 0.52)
    assert proc.parse_mde("d >= 0.20-0.32 sigma IS, 0.3-0.45 sigma HO") == (0.32, 0.45)
    assert proc.parse_mde("IS: 0.1; HO: 0.4") == (0.1, 0.4)
    assert proc.parse_mde("n 80: MDE 0.198 sigma") == (None, None)
    assert proc.parse_mde(None) == (None, None)


def test_proc_decisions_deterministic():
    t = datetime(2027, 1, 1, tzinfo=UTC)
    recs = [{"id": f"H-X-{i}", "post_hoc": i % 2 == 0, "p0": 0.05, "t": t + timedelta(days=i), "success": i % 6 == 1} for i in range(120)]
    xs = proc.proc1_sample(recs, 40)
    assert sum(r["post_hoc"] for r in xs) == 40 and proc.proc1_decide(xs) == proc.proc1_decide(xs)
    xs2 = [{"id": f"H-Y-{i}", "prior": 0.1, "y": int(i == 3), "t": t} for i in range(300)]
    d = proc.proc2_decide(xs2)
    assert d["S"] == 1 and d["p_lower"] == pytest.approx(stats.binom.cdf(1, 300, 0.05))
    assert d["verdict"] == "supports"
    r3 = [{"ratio": v, "key": "mean"} for v in np.linspace(-0.5, 0.6, 20)]
    assert proc.proc3_decide(r3) == proc.proc3_decide(r3)
    r4 = [{"ratio": 3.0, "low_power": True, "inconclusive": i != 0, "t": t} for i in range(40)]
    d4 = proc.proc4_decide(r4, r4)
    assert d4["inconclusive"] == 39 and d4["verdict"] == "supports"


def test_frozen_files_and_pins_present():
    assert len(dcal1.FROZEN_RULES) == 237 and "R-PX-9" in dcal1.FROZEN_RULES
    assert dcal1.FROZEN_SLEEVES == {"bookv1_specA", "shock_regime", "trend_4h", "trend_tsmom30", "trend_zoo_ew"}
    assert len(proc.FROZEN1["labels"]) == 208
    assert set(dcal2.CAL) == {"1h", "24h"} and all(0 < dcal2.CAL[h][L]["c"] < 2 for h in dcal2.CAL for L in ("80", "90"))
    assert len(dcal3.PINS) == 4 and len(dcal4.PINS) == 14 and all(len(v) == 64 for v in proc.PINS.values())
