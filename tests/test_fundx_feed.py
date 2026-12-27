"""FUNDX-FEED tests (offline, synthetic): --out extraction, snapshot rules (once, D + 1, staleness, disk, vintage proof),
the daily auto check, and the forward scorer pieces (signals, returns, verdict rules, pre-window guard)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pytest

from ai_trader.research import fundx_data as fd
from ai_trader.research import fundx_feed as ff

NOW = datetime(2027, 1, 1, 1, 30, tzinfo=UTC)
DISK_OK = {"ok": True, "free_gb": 60.0, "reason": None}


# ------------------------------------------------------------------ fundx_data --out


def test_copy_writes_atomically_into_out_dir(tmp_path):
    c = duckdb.connect()
    n = fd.copy(c, "SELECT range AS x FROM range(5)", "t", tmp_path / "snap")
    c.close()
    assert n == 5
    assert pl.read_parquet(tmp_path / "snap" / "t.parquet")["x"].to_list() == [0, 1, 2, 3, 4]
    assert [p.name for p in (tmp_path / "snap").iterdir()] == ["t.parquet"]          # no temp file left


def test_out_dir_never_the_scanner():
    with pytest.raises(PermissionError):
        fd.extract(fd.SCANNER / "anything")
    with pytest.raises(PermissionError):
        fd.extract_macro(fd.SCANNER / "anything")


def test_out_arg():
    assert fd._out_arg(["extract"]) is None
    assert fd._out_arg(["extract", "--out", "x/y"]) == Path("x/y").resolve()


# ------------------------------------------------------------------ dates / staleness


def test_dates():
    assert ff.is_month_end(date(2026, 12, 31)) and not ff.is_month_end(date(2026, 12, 30))
    assert ff.prev_month_end(date(2027, 1, 1)) == date(2026, 12, 31)
    assert ff.next_month_end(date(2027, 1, 31)) == date(2027, 2, 28)
    assert ff.last_weekday(date(2027, 1, 31)) == date(2027, 1, 29)                    # Sunday -> Friday
    assert len(ff.window_month_ends(ff.WIN_START, ff.WIN_END)) == 9
    assert len(ff.window_month_ends(ff.WIN_START, ff.F5_END)) == 12


def test_assess_marks_stale_never_fills():
    D = date(2026, 12, 31)
    a = ff.assess({"daily": "2026-12-11", "fund": "2026-12-17", "dcf": "2026-11-16", "activist": "2026-12-16",
                   "port_daily": "2026-12-31", "macro_obs": "2026-12-18", "cb_cycle": "2026-12-20", "cb_rates": "2026-12-20"},
                  D, french_max_month=date(2026, 10, 31))
    t = a["tables"]
    assert t["daily"]["stale"]                                  # prices must reach 12-31
    assert not t["fund"]["stale"]                               # 14 days <= 21
    assert t["dcf"]["stale"] and t["dcf"]["age_days"] == 45     # F2: no as_of within 21 days
    assert not t["port_daily"]["stale"]
    assert a["by_hypothesis"]["F2"]["stale_inputs"] == ["daily", "dcf"]
    assert a["by_hypothesis"]["F3"]["stale"]                    # debt etc. missing -> stale, not assumed fresh
    assert a["french"]["lag_months"] == 2 and not a["french"]["stale"] and a["stale"]
    a2 = ff.assess({"daily": "2026-12-31"}, D, french_max_month=date(2026, 8, 31))
    assert a2["french"]["stale"] and "french_monthly" in a2["by_hypothesis"]["F5"]["stale_inputs"]


def test_disk_check():
    assert ff.disk_check(Path("."), free_gb=50.0, fwd_gb=1.0)["ok"]
    assert not ff.disk_check(Path("."), free_gb=20.1, fwd_gb=1.0)["ok"]            # < 20 GB left after the write
    assert not ff.disk_check(Path("."), free_gb=80.0, fwd_gb=4.9)["ok"]            # FUNDX forward over its budget


# ------------------------------------------------------------------ snapshot


def _fake_scanner(tmp: Path) -> Path:
    s = tmp / "scanner"
    for t in ("scores/forecast_valuation", "normalized/prices_daily/region=US"):
        (s / t).mkdir(parents=True)
        pl.DataFrame({"x": [1]}).write_parquet(s / t / "part-0.parquet")
    return s


def _fake_extract(out: Path) -> dict[str, int]:
    days = [date(2026, 12, 1) + timedelta(days=i) for i in range(31)]
    pl.DataFrame({"security_id": ["A"] * 31, "date": days, "close": [10.0] * 31, "adj_close": [10.0] * 31}).write_parquet(out / "daily.parquet")
    pl.DataFrame({"as_of_date": [date(2026, 11, 16)], "computed_at": [datetime(2026, 11, 17)], "security_id": ["A"],
                  "scenario": ["base"], "upside_pct": [0.1]}).write_parquet(out / "dcf.parquet")
    pl.DataFrame({"knowledge_date": [date(2026, 12, 17), date(2027, 2, 1)], "issuer_id": ["I", "I"]}).write_parquet(out / "fund.parquet")
    pl.DataFrame({"yyyymm": [202610]}).write_parquet(out / "french_monthly.parquet")
    return {"daily": 31, "dcf": 1, "fund": 2}


def test_snapshot_once_with_manifest_and_staleness(tmp_path):
    root, scanner = tmp_path / "fwd", _fake_scanner(tmp_path)
    D = date(2026, 12, 31)
    man = ff.snapshot(D, today=date(2027, 1, 1), root=root, scanner=scanner, extract_fn=_fake_extract, disk=DISK_OK, now=NOW)
    snap = root / "snap_2026-12-31"
    assert (snap / "manifest.json").exists() and not list(root.glob(".snap_*.partial"))
    assert man["month_end"] == "2026-12-31" and man["late_days"] == 0
    assert man["outputs"]["daily"]["asof"] == "2026-12-31" and not man["staleness"]["tables"]["daily"]["stale"]
    assert man["outputs"]["fund"]["future_rows"] == 1 and man["outputs"]["fund"]["asof"] == "2026-12-17"
    assert man["staleness"]["tables"]["dcf"]["stale"] and man["stale"]
    assert man["dcf_vintage"]["max_as_of"] == "2026-11-16"
    src = man["sources"]["scores/forecast_valuation"]["files"][0]
    assert src["path"] == "scores/forecast_valuation/part-0.parquet" and len(src["sha256"]) == 64 and src["mtime"]
    assert ff.load_manifest(snap)["_manifest_sha256"]
    with pytest.raises(FileExistsError):                                            # never overwritten
        ff.snapshot(D, today=date(2027, 1, 2), root=root, scanner=scanner, extract_fn=_fake_extract, disk=DISK_OK, now=NOW)
    (snap / "dcf.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256"):
        ff.load_manifest(snap)


def test_snapshot_refusals(tmp_path):
    root, scanner = tmp_path / "fwd", _fake_scanner(tmp_path)
    kw = {"root": root, "scanner": scanner, "extract_fn": _fake_extract, "now": NOW}
    with pytest.raises(ValueError, match="month-end"):
        ff.snapshot(date(2026, 12, 30), today=date(2027, 1, 1), disk=DISK_OK, **kw)
    with pytest.raises(ValueError, match="too early"):
        ff.snapshot(date(2026, 12, 31), today=date(2026, 12, 31), disk=DISK_OK, **kw)
    with pytest.raises(ValueError, match="late"):
        ff.snapshot(date(2026, 12, 31), today=date(2027, 1, 20), disk=DISK_OK, **kw)
    with pytest.raises(OSError, match="disk"):
        ff.snapshot(date(2026, 12, 31), today=date(2027, 1, 1), disk={"ok": False, "reason": "x"}, **kw)
    assert not list(root.glob("snap_*"))


def test_snapshot_retries_when_scanner_rewrites_mid_copy(tmp_path):
    root, scanner = tmp_path / "fwd", _fake_scanner(tmp_path)
    f = scanner / "scores/forecast_valuation/part-0.parquet"
    calls = {"n": 0}

    def rewriting(out: Path) -> dict[str, int]:
        calls["n"] += 1
        if calls["n"] == 1:
            pl.DataFrame({"x": [1, 2, 3]}).write_parquet(f)        # in-place rewrite during the first copy
        return _fake_extract(out)
    man = ff.snapshot(date(2026, 12, 31), today=date(2027, 1, 1), root=root, scanner=scanner, extract_fn=rewriting, disk=DISK_OK, now=NOW)
    assert calls["n"] == 2 and man["retried_after_source_change"]

    def always(out: Path) -> dict[str, int]:
        pl.DataFrame({"x": list(range(calls["n"] + 5))}).write_parquet(f)
        calls["n"] += 1
        return _fake_extract(out)
    with pytest.raises(RuntimeError, match="changed"):
        ff.snapshot(date(2027, 1, 31), today=date(2027, 2, 1), root=root, scanner=scanner, extract_fn=always, disk=DISK_OK, now=NOW)
    assert not (root / "snap_2027-01-31").exists()


# ------------------------------------------------------------------ daily auto check


def test_auto_runs_only_after_a_month_end(tmp_path):
    root = tmp_path / "fwd"
    seen = []

    def snap_fn(D, today, root, allow_late_days):
        ff.snap_dir(D, root).mkdir(parents=True)
        seen.append((D, today))
        return {"stale": False, "staleness": {"stale_tables": []}}
    sig_calls = []

    def sig_fn(D, root):
        sig_calls.append(D)
        raise ValueError("snapshot prices do not reach the last trading day")
    o = ff.auto(date(2027, 1, 1), root=root, snap_fn=snap_fn, signals_fn=sig_fn, run_score=False)
    assert o["snapshot"] == "written" and seen == [(date(2026, 12, 31), date(2027, 1, 1))] and "error" in o["signals"]
    o = ff.auto(date(2027, 1, 2), root=root, snap_fn=snap_fn, signals_fn=sig_fn, run_score=False)
    assert o["snapshot"] == "exists" and len(seen) == 1 and sig_calls == [date(2026, 12, 31)]   # failure recorded once
    o = ff.auto(date(2027, 2, 15), root=root, snap_fn=snap_fn, signals_fn=sig_fn, run_score=False)
    assert o["snapshot"].startswith("missed") and len(seen) == 1
    o = ff.auto(date(2026, 12, 1), root=root, snap_fn=snap_fn, signals_fn=sig_fn, run_score=False)
    assert o["snapshot"] == "written" and "signals" not in o                         # pre-window month: no signals


# ------------------------------------------------------------------ scorer pieces


def test_f1_composite_missing_is_zero():
    df = pl.DataFrame({"S3_fcfy": [1.0, 2.0, 3.0, None], "S4_gpa": [3.0, 2.0, 1.0, 4.0], "S6_gmstab": [None, None, None, None]})
    c = ff.f1_composite(df)
    assert c.shape == (4,) and np.isfinite(c).all()
    assert c[3] == pytest.approx(ff.rank_gauss_col(np.array([3.0, 2.0, 1.0, 4.0]))[3] / 3)


def test_dirs_restores_module_globals(tmp_path):
    from ai_trader.research import fundx_panel as fp
    raw0, out0 = fp.RAW, fp.OUT
    with ff._dirs(tmp_path / "r", tmp_path / "o"):
        assert fp.RAW == tmp_path / "r" and fd.OUT == tmp_path / "o"
    assert fp.RAW == raw0 and fp.OUT == out0 and fd.RAW == raw0


def _synthetic_daily(n_sec: int = 320, end: date = date(2027, 2, 3)) -> tuple[pl.DataFrame, list[str]]:
    days, d = [], date(2026, 12, 1)
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    ids = [f"S{i:03d}" for i in range(n_sec)]
    rows = []
    for j, s in enumerate(ids):
        for k, dd in enumerate(days):
            px = 10.0 * np.exp(0.001 * (j % 7) * k)
            rows.append((s, dd, px, px))
    return pl.DataFrame(rows, schema=["security_id", "date", "close", "adj_close"], orient="row"), ids


def test_h21_returns_registered_window():
    daily, ids = _synthetic_daily()
    W = ff.daily_window(daily, ids)
    r = ff.h21_returns(W, ids[:8], date(2026, 12, 31))
    # k0 = 2027-01-01 (first trading day after D), k1 = 2027-02-01 (first after the last January day); 21 sessions apart
    assert r is not None and r[1] == pytest.approx(0.001 * 1 * 21) and r[0] == pytest.approx(0.0)
    W2 = ff.daily_window(daily.filter(pl.col("date") <= date(2027, 1, 29)), ids)
    assert ff.h21_returns(W2, ids[:8], date(2026, 12, 31)) is None                   # next month not finished
    assert np.isnan(ff.h21_returns(W, ["UNKNOWN"], date(2026, 12, 31))[0])


def test_daily_window_masks_bad_prints():
    daily, ids = _synthetic_daily(end=date(2026, 12, 31))
    bad_day = date(2026, 12, 15)
    daily = daily.with_columns(pl.when((pl.col("security_id") == "S000") & (pl.col("date") == bad_day)).then(pl.col("adj_close") * 10)
                               .otherwise(pl.col("adj_close")).alias("adj_close"))
    W = ff.daily_window(daily, ids)
    i = int(np.searchsorted(W["days"], np.datetime64(bad_day, "D")))
    assert W["la"][i, 0] == pytest.approx(np.log(10.0))                              # masked, forward-filled


def test_ic_rows_and_sector_adjustment():
    n = 60
    rng = np.random.default_rng(1)
    ar = rng.normal(size=n)
    sector = ["A"] * 30 + ["B"] * 30
    r21 = ar + np.where(np.array(sector) == "A", 0.5, -0.5)                         # sector means are removed
    sig = pl.DataFrame({"security_id": [f"x{i}" for i in range(n)], "sector_id": sector, "bybit": [None] * 50 + ["Y"] * 10,
                        "F1_qcomp": ar, "F2_dcf": -ar, "F3_gbr": rng.normal(size=n)})
    rows = {(r["hid"], r["subset"]): r for r in ff.ic_rows(sig, r21, date(2026, 12, 31))}
    assert rows[("H-FUNDX-F1", "U_US")]["ic"] > 0.95 and rows[("H-FUNDX-F2", "U_US")]["ic"] < -0.95
    assert rows[("H-FUNDX-F1", "U_BY")]["n"] == 10


def test_verdict_rules():
    assert ff.verdict_ic([0.05] * 8)["status"] == "running"                          # no statistic before 9 months
    assert ff.verdict_ic([0.05] * 8, interim=True)["status"].startswith("interim")
    sup = ff.verdict_ic([0.05, 0.04, 0.06, 0.05, 0.03, 0.07, 0.05, 0.04, 0.06])
    assert sup["verdict"] == "supports"
    assert ff.verdict_ic([-0.01, 0.02, -0.03, 0.0, -0.02, 0.01, -0.01, 0.0, -0.01])["verdict"] == "contradicts"
    assert ff.verdict_ic([0.10, -0.08, 0.06, -0.05, 0.07, -0.06, 0.05, -0.04, 0.02])["verdict"] == "inconclusive"
    months = [date(2027, 1 + i % 9, 1) for i in range(120)]
    car = np.full(120, -0.06) + np.random.default_rng(0).normal(0, 0.01, 120)
    assert ff.verdict_f4(car, months)["status"] == "running"
    assert ff.verdict_f4(car, months, complete=True)["verdict"] == "supports"
    assert ff.verdict_f4(car[:50], months[:50], complete=True)["verdict"] == "inconclusive"   # < 100 events
    assert ff.verdict_f4(-car, months, complete=True)["verdict"] == "contradicts"
    assert ff.verdict_f5([0.01] * 11)["status"] == "running"
    assert ff.verdict_f5([-0.01, 0.0] * 6)["verdict"] == "contradicts"


def test_sector_cum():
    daily, ids = _synthetic_daily(end=date(2026, 12, 10))
    W = ff.daily_window(daily, ids)
    cum, _ = ff.sector_cum(W, np.array(["A"] * len(ids)), np.ones(len(ids), bool))
    assert cum.shape == (len(W["days"]), 1) and cum[0, 0] == 0.0 and cum[-1, 0] > 0


def test_score_never_scores_pre_window_months(tmp_path):
    root, scanner = tmp_path / "fwd", _fake_scanner(tmp_path)

    def ext(out: Path) -> dict[str, int]:
        r = _fake_extract(out)
        pl.DataFrame({"security_id": ["A"], "sector_id": ["X"], "security_type": ["common"]}).write_parquet(out / "secs.parquet")
        return r
    ff.snapshot(date(2026, 11, 30), today=date(2026, 12, 27), root=root, scanner=scanner, extract_fn=ext, disk=DISK_OK,
                allow_late_days=30, now=NOW)
    sig = root / "signals"
    sig.mkdir(parents=True)
    pl.DataFrame({"security_id": ["A"], "D": [date(2026, 11, 30)], "F1_qcomp": [0.0]}).write_parquet(sig / "signals_2026-11-30.parquet")
    res = ff.score(root)
    assert res["months_frozen"] == [] and res["F1_F3"]["H-FUNDX-F1:U_US"]["status"] == "running"
    assert res["F3_ridge_baseline"]["U_US"]["status"] == "running" and "F3_minus_ridge_ic_mean" not in res
    assert not (root / "scores" / "ic_monthly.parquet").exists()
    assert json.loads((root / "scores" / "summary.json").read_text(encoding="utf-8"))["latest_snapshot"] == "snap_2026-11-30"


# ------------------------------------------------------------------ F3 ridge baseline (frozen 2026-12-27)


def _synthetic_f3_panel(path: Path) -> pl.DataFrame:
    from ai_trader.research import fundx_signals as fs
    rng = np.random.default_rng(3)
    months = [ff.month_end_of(2012 + (i + 3) // 12, (i + 3) % 12 + 1) for i in range(-2, 40)] +              [date(2026, 5, 29), date(2026, 6, 30), date(2026, 7, 31)]           # before 2012-06, in-sample, holdout
    rows = []
    for D in months:
        for j in range(60):
            r = {"D": D, "security_id": f"s{j}", "ar_r21": None if j % 17 == 0 else float(rng.normal(0, 0.1))}
            r.update({s: (None if (j + k) % 11 == 0 else float(rng.normal())) for k, s in enumerate(fs.F1)})
            rows.append(r)
    df = pl.DataFrame(rows, schema_overrides={"ar_r21": pl.Float64, **{s: pl.Float64 for s in fs.F1}}).sample(fraction=1.0, shuffle=True, seed=1)
    df.write_parquet(path)
    return df


def test_f3_ridge_freeze_rows_determinism_and_verified_load(tmp_path):
    import pickle

    from sklearn.ensemble import HistGradientBoostingRegressor

    from ai_trader.research import fundx_signals as fs
    panel = tmp_path / "panel_ar.parquet"
    df = _synthetic_f3_panel(panel)
    T = fs.f3_training_set(panel)
    want = df.filter((pl.col("D") >= date(2012, 6, 1)) & (pl.col("D") < fs.CUT_D) & pl.col("ar_r21").is_not_null())
    assert len(T["y"]) == want.height and T["D_last"] == "2026-05-29" and T["D_first"] >= "2012-06-01"
    assert T["y"].min() >= T["clip"][0] and T["y"].max() <= T["clip"][1]                        # 1/99 clip
    assert fs.f3_training_set(panel)["rows_sha256"] == T["rows_sha256"]
    # a GBR fit exactly as freeze_gbr on this pool passes the row check; any other model is refused
    gbr = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=200, random_state=7)
    (tmp_path / "gbr.pkl").write_bytes(pickle.dumps({"model": gbr.fit(T["X"][T["sub"]], T["y"][T["sub"]])}))
    bad = HistGradientBoostingRegressor(max_depth=2, max_iter=20, random_state=7).fit(T["X"], T["y"])
    (tmp_path / "bad.pkl").write_bytes(pickle.dumps({"model": bad}))
    with pytest.raises(ValueError, match="not proven"):
        fs.freeze_ridge(panel, tmp_path / "m_bad", panel_sha256=None, gbr_path=tmp_path / "bad.pkl")
    with pytest.raises(ValueError, match="pinned"):
        fs.freeze_ridge(panel, tmp_path / "m_bad", panel_sha256="0" * 64, gbr_path=tmp_path / "gbr.pkl")
    out = tmp_path / "m"
    man = fs.freeze_ridge(panel, out, panel_sha256=None, gbr_path=tmp_path / "gbr.pkl")
    assert man["gbr_check"]["max_abs_pred_diff"] == 0.0 and man["training"]["n_rows"] == want.height
    assert man["params"]["alpha"] == 10.0 and man["features"] == fs.F1 and not man["forward_outcomes_read"]
    pkl, js = out / "ridge_a10_F3.pkl", out / "ridge_a10_F3.json"
    blob = pkl.read_bytes()
    assert fs.freeze_ridge(panel, out, panel_sha256=None, gbr_path=tmp_path / "gbr.pkl")["existing"]      # never refit in place
    assert pkl.read_bytes() == blob
    out2 = tmp_path / "m2"                                                                       # deterministic refit
    assert fs.freeze_ridge(panel, out2, panel_sha256=None, check_gbr=False)["sha256"] == man["sha256"]
    r = ff.load_f3_ridge(pkl, js, pinned=man["sha256"])
    cs = df.filter(pl.col("D") == date(2026, 7, 31))
    X = np.column_stack([ff.rank_gauss_col(cs[s].to_numpy()) for s in fs.F1])
    assert np.allclose(ff.f3_predict(cs, r), X @ np.array(man["coef"]) + man["intercept"])
    sig = ff.finish_signals(cs.with_columns(pl.lit("X").alias("sector_id"), pl.lit("T").alias("ticker"), pl.lit(1e9).alias("mcap"),
                                            pl.lit(1e8).alias("dv21"), pl.lit(None, pl.Float64).alias("S11_dcf")), None, {}, r)
    assert "F3_ridge" in sig.columns and "ar_r21" not in sig.columns
    # refusals: pinned hash differs, file tampered, manifest coefficients differ
    with pytest.raises(ValueError, match="sha256"):
        ff.load_f3_ridge(pkl, js, pinned="0" * 64)
    m2 = json.loads(js.read_text(encoding="utf-8"))
    m2["coef"][0] += 1e-9
    (tmp_path / "m2.json").write_text(json.dumps(m2), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        ff.load_f3_ridge(pkl, tmp_path / "m2.json", pinned=man["sha256"])
    pkl.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    with pytest.raises(ValueError, match="sha256"):
        ff.load_f3_ridge(pkl, js, pinned=man["sha256"])


def test_ic_rows_report_the_ridge_baseline():
    rng = np.random.default_rng(2)
    n = 60
    ar = rng.normal(size=n)
    sig = pl.DataFrame({"security_id": [f"x{i}" for i in range(n)], "sector_id": ["A"] * n, "bybit": [None] * n,
                        "F1_qcomp": ar, "F3_gbr": ar, "F3_ridge": -ar})
    rows = {(r["hid"], r["subset"]): r for r in ff.ic_rows(sig, ar, date(2026, 12, 31))}
    assert rows[(ff.F3_RIDGE_HID, "U_US")]["ic"] < -0.99 and rows[("H-FUNDX-F3", "U_US")]["ic"] > 0.99


@pytest.mark.skipif(not ff.MODEL_F3_RIDGE.exists(), reason="frozen artefact not on this machine (data/ is git-ignored)")
def test_real_f3_ridge_artefact_matches_the_pinned_hash():
    r = ff.load_f3_ridge()
    man = json.loads(ff.MODEL_F3_RIDGE_META.read_text(encoding="utf-8"))
    assert r["sha256"] == ff.F3_RIDGE_SHA256 == man["sha256"]
    assert man["training"]["D_last"] <= "2026-05-29" and man["training"]["n_rows"] == 303217
    assert man["gbr_check"]["max_abs_pred_diff"] == 0.0 and man["forward_outcomes_read"] is False
