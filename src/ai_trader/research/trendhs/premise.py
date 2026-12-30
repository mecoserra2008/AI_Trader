"""D-TRENDHS-P: TRENDHS premise step (charter v3 PS-1 / RB-1), run and committed before the registration. Reproductions,
counts, mechanics, synthetic metric checks and pilot powers only: no per-market Sharpe and no statistic on the target.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name trendhs --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.trendhs.premise

Checks (premise.json, all_pass):
  a. RB-1: fastv11 official (keep_inst) = trendsr daily_futures V11_trendonly exactly; V11's published perf (results.json:
     IS Sharpe 0.56631, HAC t 2.3665, HO Sharpe 0.75927 on 125 sessions) re-derived; per-market contributions sum to the book;
     equal to IDEATION-13's cached v11_official.npz (D-V11-PARAM's official run).
  b. V0 arm: TRENDSR's stored V0 per-instrument net P&L / NAV sums to daily_futures V0.
  c. Counts: markets, groups, active sessions per half / decade / HO, eligible units (>= MIN_UNITS).
  d. Roll caveat: D-FUT-ROLL's missed roll windows per market and half (read from IDEATION-13's output).
  e. Forward feed: the forward producer stores book-level marks only; the per-market rebuild from forward/raw reproduces
     marks_latest.parquet's book net, and its IS per-market contributions equal the frozen cache's.
  f. Metric sanity on synthetic extremes.
  g. Pilot power (synthetic per-market Sharpes at the real unit count and session counts).
  h. Runtime and peak RSS of one official run (< 1,200 MB).
  i. later.PINS equal to the pins computed now (frozen code).
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import common as C
from . import panel as P


def _rss_mb() -> float:
    try:
        import psutil

        p = psutil.Process()
        mi = p.memory_info()
        return float(getattr(mi, "peak_wset", mi.rss)) / 1e6
    except Exception:  # noqa: BLE001
        return float("nan")


def check_a(Pf: dict) -> dict:
    from ai_trader.research.trendsr import run as R

    base = C.ROOT / "data" / "research" / "trendsr"
    ref = pd.read_parquet(base / "daily_futures.parquet")["V11_trendonly"].dropna()
    net = Pf["net"]
    j = pd.concat([net, ref], axis=1, join="inner")
    recon = {"n": int(len(j)), "n_ref": int(len(ref)), "n_mine": int(len(net)), "max_abs_diff": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())}
    pub = json.loads((base / "results.json").read_text(encoding="utf-8"))["perf"]["V11_trendonly"]
    cut = pd.Timestamp("2026-07-01")
    mine = {"IS": R.perf(net[net.index < cut]), "HO": R.perf(net[net.index >= cut])}
    keys = ("n", "sharpe", "hac_t", "ann_ret", "ann_vol", "max_dd")
    perf_diff = {s: {k: abs(float(mine[s][k]) - float(pub[s][k])) for k in keys} for s in ("IS", "HO")}
    inst_sum = pd.Series(Pf["inst"].sum(axis=1), index=Pf["dates"]).reindex(net.index)
    sum_diff = float((inst_sum - net).abs().max())
    npz = C.ROOT / "data" / "research" / "ideation13" / "v11_official.npz"
    npz_diff = None
    if npz.exists():
        f = np.load(npz, allow_pickle=False)
        names = [str(x) for x in f["names"]]
        nav = pd.Series(f["nav"]).shift(1).to_numpy()
        frac = f["inst_usd"] / nav[:, None]
        t0 = int(f["t0"])
        k = [names.index(n) for n in Pf["names"]]
        a = frac[t0:, k]
        b = Pf["inst"][t0:]
        npz_diff = float(np.nanmax(np.abs(a - b)))
    ok = (recon["max_abs_diff"] < 1e-12 and recon["n"] == recon["n_ref"] == recon["n_mine"] and all(v < 1e-9 for s in perf_diff.values() for v in s.values())
          and sum_diff < 1e-12 and (npz_diff is None or npz_diff < 1e-12))
    return {"recon": recon, "published": {s: {k: pub[s][k] for k in keys} for s in ("IS", "HO")}, "mine": {s: {k: mine[s][k] for k in keys} for s in ("IS", "HO")},
            "perf_abs_diff": perf_diff, "inst_sum_minus_net_max": sum_diff, "ideation13_npz_max_abs_diff": npz_diff, "pass": bool(ok)}


def check_b() -> dict:
    base = C.ROOT / "data" / "research" / "trendsr"
    d, names, frac, N = P.v0_inst()
    ref = pd.read_parquet(base / "daily_futures.parquet")["V0"].dropna()
    s = pd.Series(np.nansum(frac, axis=1), index=d)
    j = pd.concat([s, ref], axis=1, join="inner")
    diff = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
    return {"n_common": int(len(j)), "n_ref": int(len(ref)), "max_abs_diff": diff, "markets": len(names), "pass": bool(diff < 1e-10 and len(j) == len(ref))}


def check_c(Pf: dict, tabs: dict) -> dict:
    groups = {n: C.GROUP.get(c, c) for n, c in zip(Pf["names"], Pf["cls"], strict=True)}
    units = C.eligible(tabs, outcome=False)
    per = {n: {w: {k: tabs[w][n].get(k) for k in ("n", "active", "first", "last")} for w in tabs} | {"class": c, "group": groups[n]}
           for n, c in zip(Pf["names"], Pf["cls"], strict=True)}
    ho_units = [n for n in units if tabs["HO"][n]["active"] >= C.MIN_ACTIVE_HO]
    by_group = {g: sorted(n for n in units if groups[n] == g) for g in sorted(set(groups.values()))}
    n_ho_sessions = int(((Pf["dates"] >= pd.Timestamp(C.HO[0])) & (Pf["dates"] <= pd.Timestamp(C.HO[1]))).sum())
    excluded = {n: {"H1_active": tabs["H1"][n]["active"], "H2_active": tabs["H2"][n]["active"]} for n in Pf["names"] if n not in units}
    k_controls = len(set(groups[n] for n in units)) - 1 + 2
    return {"n_markets": len(Pf["names"]), "classes": dict(pd.Series(Pf["cls"]).value_counts()), "groups_all": dict(pd.Series(list(groups.values())).value_counts()),
            "units": units, "n_units": len(units), "units_by_group": by_group, "k_controls": k_controls, "excluded": excluded,
            "ho_units": ho_units, "n_ho_units": len(ho_units), "n_ho_sessions": n_ho_sessions, "per_market": per, "groups": groups,
            "pass": bool(len(units) >= C.MIN_UNITS and len(ho_units) >= C.MIN_UNITS)}


def check_d(names: list) -> dict:
    p = C.ROOT / "data" / "research" / "ideation13" / "D-FUT-ROLL.json"
    if not p.exists():
        return {"pass": False, "why": "D-FUT-ROLL.json missing"}
    d = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for n, m in d["markets"].items():
        ml = [x["cand"] for x in m.get("missed_list", [])]
        out[n] = {"windows": m.get("windows"), "missed": m.get("missed"), "missed_H1": sum(C.H1[0] <= x <= C.H1[1] for x in ml),
                  "missed_H2": sum(C.H2[0] <= x <= C.H2[1] for x in ml), "missed_HO": sum(x >= C.HO[0] for x in ml)}
    return {"per_market": out, "markets_over_20pct": d.get("markets_over_20pct"), "roll_exclude_arm": list(C.ROLL_EXCLUDE),
            "tier_S_markets_not_counted": sorted(set(names) - set(out)), "pass": True}


def check_e(Pf: dict) -> dict:
    from ai_trader.research.trendsr import forward as FW

    Pw = P.official("forward")
    ml = pd.read_parquet(FW.FWD / "marks_latest.parquet")["net"]
    net = Pw["net"]
    j = pd.concat([net, ml], axis=1, join="inner").dropna()
    d_latest = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
    first = [json.loads(x) for x in FW.FIRST.read_text(encoding="utf-8").splitlines() if x.strip()]
    fs = pd.Series({pd.Timestamp(r["date"]): r["net"] for r in first})
    jf = pd.concat([net, fs], axis=1, join="inner")
    d_first = float((jf.iloc[:, 0] - jf.iloc[:, 1]).abs().max()) if len(jf) else None
    inst_sum = pd.Series(Pw["inst"].sum(axis=1), index=Pw["dates"]).reindex(net.index)
    # IS per-market contributions: forward rebuild vs frozen cache (same names, IS dates)
    df = pd.DataFrame(Pf["inst"], index=Pf["dates"], columns=Pf["names"]).loc[C.IS0:C.IS1]
    dw = pd.DataFrame(Pw["inst"], index=Pw["dates"], columns=Pw["names"]).reindex(index=df.index, columns=df.columns)
    d_is = float(np.nanmax(np.abs(df.to_numpy() - dw.to_numpy())))
    ho_f = pd.DataFrame(Pf["inst"], index=Pf["dates"], columns=Pf["names"]).loc[C.HO[0]:]
    ho_w = pd.DataFrame(Pw["inst"], index=Pw["dates"], columns=Pw["names"]).reindex(index=ho_f.index, columns=ho_f.columns)
    d_ho = float(np.nanmax(np.abs(ho_f.to_numpy() - ho_w.to_numpy())))
    last = {n: Pw["frames_last"][n] for n in Pw["names"]}
    res = {"marks_firstseen_rows": len(first), "marks_book_level_only": True, "forward_last_bar": max(last.values()), "forward_first_last_bar": min(last.values()),
           "forward_last_by_market": last, "book_vs_marks_latest_max_abs_diff": d_latest, "n_common_latest": int(len(j)),
           "book_vs_marks_firstseen_max_abs_diff": d_first, "inst_sum_minus_net_max": float((inst_sum - net).abs().max()),
           "IS_inst_forward_vs_frozen_max_abs_diff": d_is, "HO_inst_forward_vs_frozen_max_abs_diff_seen_count_only": d_ho,
           "frozen_last_bar": max(Pf["frames_last"].values()), "manifest_forward": P.raw_manifest("forward")}
    res["pass"] = bool(d_latest < 1e-9 and d_is < 1e-12 and res["inst_sum_minus_net_max"] < 1e-12)
    del Pw
    return res


def check_f() -> dict:
    rng = np.random.default_rng(1)
    n = 40
    g = np.array(["A"] * 10 + ["B"] * 10 + ["C"] * 10 + ["D"] * 9 + ["E"])          # one singleton group (collinear dummy)
    s1 = rng.normal(0.3, 0.3, n)
    X1 = np.column_stack([C.dummies(g), rng.normal(size=n), rng.normal(size=n)])
    X2 = np.column_stack([C.dummies(g), rng.normal(size=n), rng.normal(size=n)])
    same = C.halves_test(s1, s1.copy(), X1, X1.copy(), g, reps=200, n_perm=500)
    noise = C.halves_test(s1, rng.normal(0.3, 0.3, n), X1, X2, g, reps=200, n_perm=500)
    few = C.halves_test(s1[:8], s1[:8], X1[:8], X1[:8], g[:8], reps=50, n_perm=50)
    flat = C.sharpe(np.zeros(600))
    short = C.vov(np.ones(100))
    rt = C.rank_test(s1, s1 + rng.normal(0, 0.01, n), reps=200, n_perm=500)
    rt_few = C.rank_test(s1[:10], s1[:10])
    zero_mkt = C.table(pd.bdate_range("2010-01-01", periods=50), ["X"], np.zeros((50, 1)), np.zeros((50, 1)), np.ones((50, 1), bool),
                       rng.normal(0, 0.01, (50, 1)), np.ones((50, 1)), np.ones((50, 1), bool), "2010-01-01", "2011-01-01")
    checks = {"identical_halves_rho_1": abs(same["rho"] - 1) < 1e-12 and abs(same["partial"] - 1) < 1e-9,
              "identical_rule_supports": C.is_rule(same)["verdict"] == "supports",
              "noise_finite": np.isfinite(noise["rho"]) and np.isfinite(noise["partial"]),
              "class_boot_finite_with_singleton_group": noise["boot_class_partial"]["n_draws"] > 100,
              "below_10_units_nan": few["rho"] is None and C.is_rule(few)["verdict"] == "inconclusive",
              "flat_series_sharpe_nan": not np.isfinite(flat), "constant_returns_vov_nan": not np.isfinite(short),
              "rank_test_near_identical_supports": rt["verdict"] == "supports", "rank_test_below_min_units_inconclusive": rt_few["verdict"] == "inconclusive",
              "never_held_market_empty": zero_mkt["X"]["n"] == 0 and zero_mkt["X"]["sharpe"] is None}
    return {"checks": checks, "noise_rho": noise["rho"], "noise_partial": noise["partial"], "pass": bool(all(checks.values()))}


def check_g(tabs: dict, units: list) -> dict:
    n1 = [tabs["H1"][n]["active"] for n in units]
    n2 = [tabs["H2"][n]["active"] for n in units]
    ho = [max(tabs["HO"][n]["active"], 1) for n in units]
    later = [380] * len(units)
    out = {"assumption": "true per-market annual Sharpe cross-sectional sd tau, share phi persistent; Sharpe sampling SE sqrt((1 + S^2/2) / years); "
                         "partial ignored (IS power is an upper bound); Fisher bounds for the bootstraps", "grid": []}
    for tau in (0.15, 0.25, 0.35):
        for phi in (1.0, 0.5):
            a = C.power_sim(n1, n2, ho, tau, phi, reps=400)
            b = C.power_sim(n1, n2, later, tau, phi, reps=400)
            out["grid"].append({"tau": tau, "phi": phi, "IS": a["power_IS_upper"], "HO": a["power_new_window"], "later": b["power_new_window"]})
    out["pass"] = True
    return out


def run() -> dict:
    t0 = time.time()
    C.log("official (frozen cache)")
    Pf = P.official("frozen")
    t_run = time.time() - t0
    rss_after_run = _rss_mb()
    win = {"H1": C.H1, "H2": C.H2, "IS": (C.IS0, C.IS1), "HO": C.HO, "D2005_2009": ("2005-01-04", "2009-12-31"),
           "D2010_2019": ("2010-01-01", "2019-12-31"), "D2020_2026H1": ("2020-01-01", C.IS1)}
    tabs = P.tables(Pf, win, outcome=False)
    res = {"ts": C.iso_now(), "version": C.VERSION}
    res["a"] = check_a(Pf)
    C.log("a", res["a"]["pass"], res["a"]["recon"])
    res["b"] = check_b()
    C.log("b", res["b"])
    res["c"] = check_c(Pf, tabs)
    C.log("c", res["c"]["n_units"], res["c"]["n_ho_units"])
    res["d"] = check_d(Pf["names"])
    res["controls_seen"] = {n: {h: {k: tabs[h][n].get(k) for k in ("vov", "mean_abs_fc")} for h in ("H1", "H2", "HO")} for n in Pf["names"]}
    res["e"] = check_e(Pf)
    C.log("e", {k: v for k, v in res["e"].items() if k not in ("forward_last_by_market", "manifest_forward")})
    res["f"] = check_f()
    C.log("f", res["f"]["checks"])
    res["g"] = check_g(tabs, res["c"]["units"])
    C.log("g", res["g"]["grid"])
    rss = _rss_mb()
    res["h"] = {"official_run_s": round(t_run, 1), "peak_rss_mb_after_run": rss_after_run, "peak_rss_mb": rss, "total_s": round(time.time() - t0, 1),
                "pass": bool(not np.isfinite(rss) or rss < 1200)}
    from . import later as L

    pins = L.pins()
    res["i"] = {"pins": pins, "embedded_equal": pins == L.PINS, "changed": sorted(k for k in set(pins) | set(L.PINS) if pins.get(k) != L.PINS.get(k)),
                "manifest_frozen": P.raw_manifest("frozen")}
    res["i"]["pass"] = bool(res["i"]["embedded_equal"])
    res["checks"] = {k: bool(res[k]["pass"]) for k in "abcdefghi"}
    res["all_pass"] = bool(all(res["checks"].values()))
    C.save("premise.json", res)
    C.log("checks", res["checks"], "all_pass", res["all_pass"])
    return res


if __name__ == "__main__":
    run()
