"""D-JANREP-P (charter v3 PS-1, before the JANREP registration): each parent's published statistic rebuilt exactly with the
frozen JANREP code on the parent's own data, the extractor checked against MICROREP's minutes, synthetic metric checks, pins,
and power from the parents' own SEs. No 2027 data exists; no later-read statistic is computed.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name ideation11chk --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.janrep.premise [tfsig er basis rv4hl misc]
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import frozen as F

TOL = 1e-9


def _parts() -> dict:
    return C.load("premise_parts.json") if (C.OUT / "premise_parts.json").exists() else {}


def _put(name: str, obj: dict) -> dict:
    p = _parts()
    p[name] = obj
    C.save("premise_parts.json", p)
    return obj


def p_tfsig() -> dict:
    """TFRISK AUD-SIG-TFSESS HO session log ratios rebuilt with frozen.panel_symbol + janrep.session_of (2027 closures added),
    on TFRISK's data cut (event_ts < 2026-12-29, known at 01:00 UTC)."""
    from ai_trader.research.tfrisk import stats as ST

    fac = C.factors()
    lo, hi, rd = C.ms(datetime(2026, 7, 1, tzinfo=UTC)), C.ms(datetime(2026, 12, 29, tzinfo=UTC)), C.ms(datetime(2026, 12, 29, 1, tzinfo=UTC))
    out, ok = {}, True
    for arm, syms in (("stock_etf", fac["stock_etf_symbols"]), ("commodity", fac["commodity_symbols"])):
        p = F.tfsig_panel(syms, lo, hi, rd)
        ses = p["session"].to_numpy().astype(str)
        r, s = p["r"].to_numpy(), p["sig"].to_numpy()
        for name in ("us_cash", "extended", "closed_weekday", "weekend"):
            m = ses == name
            L = ST.log_ratio(r[m] ** 2, s[m] ** 2)
            pub = fac[arm][name]["L"]
            good = abs(L - pub) < TOL and int(m.sum()) == fac[arm][name]["n_bars"]
            ok &= good
            out[f"{arm}:{name}"] = {"L": L, "published": pub, "n": int(m.sum()), "n_published": fac[arm][name]["n_bars"], "ok": good}
        # pilot SE of the later read's estimator (cross-fitted: TFRISK's IS ratios on HO bars; only SE / clusters kept)
        if arm == "stock_etf":
            is_f = {"us_cash": 2.5004016693884195, "extended": 0.816200811335703, "closed_weekday": 0.8197221650117011, "weekend": 0.3454145043771644}
            f = np.array([is_f[x] for x in ses])
            q = F.cluster_mean_test(F.qlike_diff(r, s, f), p["cl"].to_numpy())
            out["pilot_se"] = {"se_an": q["se_an"], "clusters": q["clusters"], "n": q["n"], "boot_sd": (q["ub95"] - q["lb95"]) / (2 * 1.6449),
                               "se_jan_feb_projected": q["se_an"] * math.sqrt(q["clusters"] / 1200.0)}
    se = out["pilot_se"]["se_jan_feb_projected"]
    out["power_at_0.10"] = float(0.5 * math.erfc(-((0.10 - 1.6449 * se) / se) / math.sqrt(2))) if se > 0 else None
    out["ok"] = bool(ok)
    return _put("tfsig", out)


def p_er() -> dict:
    """AUD-ER-FUND's F_R rebuilt by frozen.er_priced on PKTAUD's trades (published IS 0.0504281 / HO 0.0185265), and one symbol
    re-walked by frozen.symbol_trades at PKTAUD's read time against er_trades."""
    from ai_trader.research.pktaud import common as PK
    from ai_trader.research.v1ccost import common as V

    d = pl.read_parquet(PK.OUT / "er_trades.parquet")
    pr = F.er_priced(d, V.AS_OF)
    res = json.loads((V.OUT / "res_er.json").read_text(encoding="utf-8"))
    out = {}
    for g in ("IS", "HO"):
        m = float(pr.filter(pl.col("seg") == g)["F_R"].mean())
        out[g] = {"mean": m, "published": res["segments"][g]["mean"], "ok": abs(m - res["segments"][g]["mean"]) < 1e-12}
    sym = "LINKUSDT"
    tr, opened = F.symbol_trades(sym, PK.AS_OF)
    mine = pl.DataFrame(tr).sort(["spec", "entry_ms"])
    ref = d.filter(pl.col("symbol") == sym).select(mine.columns).sort(["spec", "entry_ms"])
    same = mine.height == ref.height and all(
        np.allclose(mine[c].to_numpy().astype(float), ref[c].to_numpy().astype(float), rtol=0, atol=1e-12) if mine[c].dtype.is_numeric() else mine[c].to_list() == ref[c].to_list()
        for c in mine.columns)
    out["rewalk"] = {"symbol": sym, "n": mine.height, "n_ref": ref.height, "identical": bool(same), "open_at_read": len(opened)}
    out["power"] = {"ho_boot_sd": res["segments"]["HO"]["boot_sd"], "trades_HO": res["segments"]["HO"]["n"],
                    "note": "2027-H1 assumed like 2026-H2 (about 340 trades, 26 weeks)",
                    "power_at_0.03": float(0.5 * math.erfc(-((0.03 - 0.02) / res["segments"]["HO"]["boot_sd"] - 1.6449) / math.sqrt(2)))}
    out["ok"] = bool(out["IS"]["ok"] and out["HO"]["ok"] and same)
    return _put("er", out)


def p_basis() -> dict:
    from ai_trader.research.microrep import common as M
    from ai_trader.research.microrep.premise import xs_files

    files = xs_files(M.BS_A[0], M.BS_B[1])
    A = [f for f in files if f[0] < M.BS_A[1]]
    B = [f for f in files if f[0] >= M.BS_B[0]]
    r = F.basis_trait(A, B, seed=M.SEED)
    pub = json.loads((M.OUT / "res_basis.json").read_text(encoding="utf-8"))
    ok = abs(r["test"]["rho"] - pub["test"]["rho"]) < TOL and r["test"]["n"] == pub["n_tokens"] and abs(r["test"]["p_perm"] - pub["test"]["p_perm"]) < TOL
    fisher_se = 1 / math.sqrt(max(r["test"]["n"] - 5, 1))
    pw = {rho: float(0.5 * math.erfc(-((math.atanh(rho) - math.atanh(0.3)) / fisher_se - 1.6449) / math.sqrt(2))) for rho in (0.6, 0.7, 0.9)}
    return _put("basis", {"rho": r["test"]["rho"], "published": pub["test"]["rho"], "n": r["test"]["n"], "snapshots": r["snapshots"],
                          "ok": bool(ok), "power_lb90_gt_0.3_at_rho": pw})


def p_rv4hl() -> dict:
    from ai_trader.research.microrep import common as M

    base = C.rv4hl_base()
    E = pl.read_parquet(M.OUT / "xv_events.parquet")
    ok_sha = C.sha_file(M.OUT / "xv_events.parquet") == base["xv_events_sha256"]
    # (ii) TRT-RV4HL A vs B with MICROREP's function
    g = E.group_by(["venue", "coin", "part"]).agg(pl.col("Rc").mean().alias("c"), pl.len().alias("n"))
    w = g.pivot(on="part", index=["venue", "coin"], values=["c", "n"]).filter((pl.col("n_A") >= 10) & (pl.col("n_B") >= 10)).sort(["venue", "coin"])
    tr = M.spearman_trait(w["c_A"].to_numpy(), w["c_B"].to_numpy(), M.RHO_MIN_RV4HL, groups=w["venue"].to_list())
    pub = json.loads((M.OUT / "res_xv.json").read_text(encoding="utf-8"))["TRT-RV4HL"]["test"]
    ok_rho = abs(tr["rho"] - pub["rho"]) < TOL and tr["n"] == pub["n"]
    # (iii) the parameterised extractor on one day equals MICROREP's minutes of that day
    d0, d1 = C.ms(datetime(2026, 12, 20, tzinfo=UTC)), C.ms(datetime(2026, 12, 21, tzinfo=UTC))
    mine = F.xv_extract_window(d0, d1, ["2026-12-20", "2026-12-21"])
    ref = pl.read_parquet(M.OUT / "xv_minutes.parquet").filter((pl.col("ms") >= d0) & (pl.col("ms") < d1)).sort(["coin", "ms"])
    same_rows = mine.height == ref.height
    cols_bad = []
    if same_rows:
        for c in ref.columns:
            a, b = mine[c], ref[c]
            if a.dtype.is_numeric():
                x, y = a.cast(pl.Float64).to_numpy(), b.cast(pl.Float64).to_numpy()
                if not np.array_equal(np.isnan(x), np.isnan(y)) or not np.allclose(np.nan_to_num(x), np.nan_to_num(y), rtol=0, atol=0):
                    cols_bad.append(c)
            elif a.to_list() != b.to_list():
                cols_bad.append(c)
    # (iv) window_events on MICROREP's minutes over its own window equals xv_events for two pairs
    t0, t1 = C.ms(M.XV_START), C.ms(M.XV_END)
    XM = pl.read_parquet(M.OUT / "xv_minutes.parquet")
    ev_ok = {}
    for v, coin in (("hl", "BTC"), ("up", "KAVA"), ("bn", "SOPH")):
        t, b = F.coin_series_window(XM, coin, v, t0, t1)
        mine_e = pl.DataFrame(M.xv_events(t, b)).select("ms", "Rc") if np.isfinite(b).any() else pl.DataFrame()
        ref_e = E.filter((pl.col("venue") == v) & (pl.col("coin") == coin)).select("ms", "Rc").sort("ms")
        ev_ok[f"{v}|{coin}"] = bool(mine_e.height == ref_e.height and np.array_equal(mine_e["ms"].to_numpy(), ref_e["ms"].to_numpy())
                                    and np.allclose(mine_e["Rc"].to_numpy(), ref_e["Rc"].to_numpy(), rtol=0, atol=1e-12))
    n_base10 = sum(1 for p in base["pairs"] if p["n"] >= 10)
    fisher_se = 1 / math.sqrt(max(n_base10 - 3, 1))
    pw = {rho: float(0.5 * math.erfc(-((math.atanh(rho) - math.atanh(0.3)) / fisher_se - 1.6449) / math.sqrt(2))) for rho in (0.6, 0.7, 0.8)}
    ok = bool(ok_sha and ok_rho and same_rows and not cols_bad and all(ev_ok.values()))
    return _put("rv4hl", {"xv_events_sha_ok": ok_sha, "rho": tr["rho"], "published": pub["rho"], "n": tr["n"], "extract_rows": [mine.height, ref.height],
                          "extract_cols_differ": cols_bad, "events_equal": ev_ok, "base_pairs_ge10": n_base10, "power_lb90_gt_0.3_at_rho": pw, "ok": ok})


def p_misc() -> dict:
    # synthetic metric checks (PS-1 d)
    r = np.array([0.0, 0.01, -0.02, 0.003])
    s = np.array([0.01, 0.01, 0.01, 0.01])
    f = np.array([2.0, 0.5, 1.0, 0.25])
    direct = (np.log(s ** 2) + r ** 2 / s ** 2) - (np.log(f * s ** 2) + r ** 2 / (f * s ** 2))
    q_ok = bool(np.allclose(F.qlike_diff(r, s, f), direct, atol=1e-12) and F.qlike_diff(np.array([0.0]), np.array([0.01]), np.array([2.0]))[0] == -math.log(2.0))
    one = bool(np.allclose(F.qlike_diff(r, s, np.ones(4)), 0.0))
    rng = np.random.default_rng(1)
    rr = rng.standard_normal(20_000) * 0.01
    cl = np.repeat(np.arange(2000), 10)
    cal = F.calibration(rr, np.full(20_000, 0.01), cl)
    empty = F.cluster_mean_test(np.array([]), np.array([]))
    sess = C.session_of(np.array([C.ms(datetime(2027, 1, 18, 15, tzinfo=UTC)), C.ms(datetime(2027, 2, 15, 15, tzinfo=UTC)),
                                  C.ms(datetime(2027, 1, 19, 15, tzinfo=UTC)), C.ms(datetime(2027, 1, 1, 15, tzinfo=UTC))]))
    sess_ok = list(sess) == ["closed_weekday", "closed_weekday", "us_cash", "closed_weekday"]
    from ai_trader.research.tfrisk.common import session_of as tf_sess

    t26 = np.arange(C.ms(datetime(2026, 3, 1, tzinfo=UTC)), C.ms(datetime(2026, 12, 29, tzinfo=UTC)), 7 * C.H1 + 13 * C.MIN)
    same26 = bool((C.session_of(t26) == tf_sess(t26)).all())
    pins = F.pins()
    live = F.house_sigma_live_report()
    out = {"qlike_formula": q_ok, "qlike_f1_zero": one, "calibration_synthetic_L": cal["L"], "calibration_tost_p": cal["p_tost"],
           "calibration_ok": bool(abs(cal["L"]) < 0.05 and cal["p_tost"] < 0.05), "empty_sample": empty, "session_2027": list(sess),
           "session_2027_ok": sess_ok, "session_equal_tfrisk_2026": same26, "pins": pins, "house_sigma_live": live,
           "factors_sha256": C.sha_file(C.FACTORS_FILE), "rv4hl_base_sha256": C.sha_file(C.RV4HL_BASE_FILE)}
    out["ok"] = bool(q_ok and one and out["calibration_ok"] and empty["n"] == 0 and sess_ok and same26 and live["spec_in_force"] == "robust_bc")
    return _put("misc", out)


def summary() -> dict:
    p = _parts()
    feeds = json.loads((C.I.OUT / "D-JAN-FEEDS.json").read_text(encoding="utf-8"))
    checks = {k: bool(p.get(k, {}).get("ok")) for k in ("tfsig", "er", "basis", "rv4hl", "misc")}
    checks["jan_feeds_live"] = all((v.get("hours_since") or 99) <= 24 for k, v in feeds["feeds"].items() if k in ("xs_archive", "xvenue_journal", "bars_tradfi_1h", "funding"))
    out = {"checks": checks, "all_pass": all(checks.values()), "disk_floor_date": feeds["disk"]["floor_date"], "as_of": datetime.now(UTC).isoformat()}
    C.save("premise.json", out)
    return out


STEPS = {"tfsig": p_tfsig, "er": p_er, "basis": p_basis, "rv4hl": p_rv4hl, "misc": p_misc}

if __name__ == "__main__":
    for s in (sys.argv[1:] or list(STEPS)):
        r = STEPS[s]()
        C.log(s, "ok" if r.get("ok") else "FAIL", json.dumps(C.I.jsonable({k: v for k, v in r.items() if k not in ("pins",)}))[:900])
    C.log(json.dumps(summary()))
