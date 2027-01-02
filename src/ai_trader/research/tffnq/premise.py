"""D-TFFNQ-P: the TFFNQ premise (run before registration; no slope of beta changes on positioning changes on the real pairing is
computed here).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 \
        --name tffnq -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tffnq.premise [a b c e | all]

(a) Coverage and point in time: the CME Bitcoin TFF weekly grid (identical to TFFBTC's frozen reader), the Nasdaq mini and
    E-mini S&P TFF rows on disk (arms), the daily BTC_F / NQ_F / ES_F panel with BTCNQ2's roll QA, the rolling-beta coverage,
    the 13-week change pairs per period, gap distribution, level ranges of the positioning shares.
(b) RB-1: D-TFF-BTC's stored row counts from TFFBTC's frozen reader; OSA-COTR-BTC's IS fit and MEC-TFFBTC-BASIS's pooled cell
    from TFFBTC's frozen run code against res_cotr.json / res_basis.json; BTCNQ2's stored daily QA counts; parent code pins.
(c) PS-1(d): the real y against surrogate x and surrogate y against the real x (AAFT phase-randomised surrogates of either or
    both weekly series, and circular shifts of x); bare HAC t rule sizes, the registered lines (the most conservative null
    quantile over families, never looser than +-1.645), sizes after, power at planted rho; HO worlds; the later read's lines.
(e) family and trial counts on origin's ledger files; code pins and input hashes; all checks -> premise.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np
import pandas as pd

from . import common as C
from . import data as D
from . import stats as S


# ============================================================================ (a) coverage
def part_a() -> dict:
    from ai_trader.research.tffbtc import data as TD

    raw = D.tff_raw()
    wk_all = D.tff_weekly(include_shutdown=True)
    used = D.tff_weekly()
    tb = TD.tff_weekly()
    same_grid = (list(tb.report) == list(used.report)) and (list(tb.release) == list(used.release))
    w_diff = float(np.max(np.abs(tb.W.to_numpy(float) - used.W.to_numpy(float)))) if same_grid else None
    nq, es = D.tff_raw(C.CODE_NQ), D.tff_raw(C.CODE_ES)
    nqw, esw = D.tff_weekly(C.CODE_NQ), D.tff_weekly(C.CODE_ES)
    Dn = D.daily(C.NQF)
    De = D.daily(C.ESF)
    beta = D.rolling_beta(Dn)
    p = D.panel(D=Dn, t=used)
    sg = D.segments(p)
    p_nq = D.panel(xcol="A", code=C.CODE_NQ, D=Dn)
    p_es = D.panel(fut=C.ESF, D=De, t=used)
    p_sd = D.panel(include_shutdown=True, anchor="report_plus3", D=Dn)
    ds = Dn["ds"]
    fin = np.isfinite(beta)
    steps = D.step_reports(used)
    I = sg["IS"]
    sp = D.spans_step(I, steps)
    xc = I.x.to_numpy(float) - I.x.mean()
    ss = float(np.sum(xc * xc))
    top = np.sort(xc * xc)[::-1]
    conc = {"steps": [str(s) for s in steps], "is_changes_spanning_steps": int(sp.sum()),
            "share_x_ss_spanning_steps": float(np.sum((xc * xc)[sp]) / ss),
            "share_x_ss_top5pct": float(np.sum(top[: max(1, len(top) // 20)]) / ss),
            "largest_one_report_dA_nonstep": float(np.sort(np.abs(used.sort_values("report").A.diff().dropna().to_numpy()))[-len(steps) - 1])}
    res = {
        "tff_btc": {"raw_rows": len(raw), "first": str(raw.report.min()), "last": str(raw.report.max()),
                    "weekly_kept": len(wk_all), "shutdown": int(wk_all.shutdown.sum()), "used": len(used),
                    "used_by_period": {k: int(v) for k, v in Counter(C.period_of(str(r)) for r in used.release).items()},
                    "same_grid_as_tffbtc_reader": bool(same_grid), "W_max_abs_diff_vs_tffbtc": w_diff,
                    "release_after_report_min_days": int(min((r - q).days for q, r in zip(used.report, used.release, strict=True))),
                    "A_range": [float(used.A.min()), float(used.A.median()), float(used.A.max())],
                    "A_median_by_year": {str(k): float(v) for k, v in used.groupby([r.year for r in used.report]).A.median().items()},
                    "nulls_A": int(used.A.isna().sum())},
        "tff_nq_209742": {"raw_rows": len(nq), "first": str(nq.report.min()), "last": str(nq.report.max()),
                          "names": sorted(nq.market_and_exchange_names.unique().tolist()), "used_weekly": len(nqw)},
        "tff_es_13874A": {"raw_rows": len(es), "first": str(es.report.min()), "last": str(es.report.max()),
                          "names": sorted(es.market_and_exchange_names.unique().tolist()), "used_weekly": len(esw)},
        "daily": {"qa_nq": Dn["qa"], "qa_es": De["qa"], "first": str(ds[0]), "last": str(ds[-1]),
                  "beta_first_finite": str(ds[fin][0]), "beta_finite_rows": int(fin.sum()),
                  "beta_level_median_by_period": {k: float(np.nanmedian(beta[(ds >= a) & (ds < b)])) for k, (a, b) in C.PERIODS.items()}},
        "pairs": {"by_period": {k: int(v) for k, v in p.groupby("seg").size().items()}, "IS": len(sg["IS"]), "HO": len(sg["HO"]),
                  "first_known": str(p.known.min()), "last_known": str(p.known.max()),
                  "gap_days": {str(k): int(v) for k, v in Counter(p.gap).items()},
                  "known_after_report": bool((p.known > p.report).all()),
                  "x_sd_by_period": {k: float(v) for k, v in p.groupby("seg").x.std().items()},
                  "ho_pairs_with_prev_in_is": int((sg["HO"].prev.astype(str) < C.CUT).sum()) if len(sg["HO"]) else 0},
        "x_concentration": conc,
        "arm_pairs": {"nq_am_long": {k: int(v) for k, v in p_nq.groupby("seg").size().items()},
                      "es_beta": {k: int(v) for k, v in p_es.groupby("seg").size().items()},
                      "shutdown_in": {k: int(v) for k, v in p_sd.groupby("seg").size().items()}},
    }
    C.save("premise_a.json", res)
    return res


# ============================================================================ (b) RB-1
def part_b() -> dict:
    from ai_trader.research.btcnq2 import data as BD
    from ai_trader.research.tffbtc import common as TC
    from ai_trader.research.tffbtc import data as TD
    from ai_trader.research.tffbtc import run as TR
    from ai_trader.research.tffbtc import stats as TS

    sa = json.loads((TC.OUT / "premise_a.json").read_text(encoding="utf-8"))
    raw = TD.tff_raw()
    wk = TD.tff_weekly(include_shutdown=True)
    used = TD.tff_weekly()
    lag = Counter(int((r - p).days) for p, r in zip(wk.report, wk.release, strict=True))
    got = {"raw_rows": len(raw), "rows_per_year": {str(k): int(v) for k, v in Counter(r.year for r in raw.report).items()},
           "weekly_kept_all": len(wk), "shutdown_reports": int(wk.shutdown.sum()),
           "release_minus_report_days": {str(k): int(v) for k, v in sorted(lag.items())}, "holiday_shifted": int(wk.shifted.sum()),
           "used_weekly_by_period": {k: int(v) for k, v in Counter(TC.period_of(str(r)) for r in used.report).items()},
           "duplicate_report_dates": int(raw.report.duplicated().sum())}
    counts = {k: {"got": v, "stored": sa.get(k), "equal": v == sa.get(k)} for k, v in got.items()}
    # OSA-COTR-BTC IS fit (frozen tffbtc.data.cotr_panel + stats.cotr_fit) vs res_cotr.json
    rc = json.loads((TC.OUT / "res_cotr.json").read_text(encoding="utf-8"))["asset_mgr"]
    daily = TD.btc_daily()
    P = TD.cotr_panel(used, daily, crowd="W")
    I = P[P.seg == "IS"].reset_index(drop=True)
    fi = TS.cotr_fit(TS.cotr_vars(I))
    cotr = {"got": {k: fi[k] for k in ("n", "beta_c", "t")}, "stored": {k: rc["IS"][k] for k in ("n", "beta_c", "t")}}
    cotr["exact"] = bool(fi["n"] == rc["IS"]["n"] and abs(fi["beta_c"] - rc["IS"]["beta_c"]) < 1e-12 and abs(fi["t"] - rc["IS"]["t"]) < 1e-9)
    # MEC-TFFBTC-BASIS pooled and HO cells (frozen run.basis_cells on the frozen panel) vs res_basis.json
    rb = json.loads((TC.OUT / "res_basis.json").read_text(encoding="utf-8"))
    tpr = json.loads((TC.OUT / "premise.json").read_text(encoding="utf-8"))
    bd = TD.basis_daily()
    pp = TD.weekly_pairs(used, bd)
    cells = TR.basis_cells(pp, tpr["lines_basis"])
    keys = ("n", "b", "lb90", "ub90", "t")
    basis = {s: {"got": {k: cells[s].get(k) for k in keys}, "stored": {k: rb["cells"][s].get(k) for k in keys}} for s in ("pooled", "HO")}
    basis["exact"] = bool(all(abs((basis[s]["got"][k] or 0) - (basis[s]["stored"][k] or 0)) < 1e-9 for s in ("pooled", "HO") for k in keys))
    # BTCNQ2 daily QA counts vs its stored premise_a.json
    bq = json.loads((C.ROOT / "data" / "research" / "btcnq2" / "premise_a.json").read_text(encoding="utf-8"))["qa"]
    gq = BD.daily("BTC_F", "NQ_F")["qa"]
    nq2 = {"got": gq, "stored": bq, "exact": gq == bq}
    pp_now = C.parent_pins_now()
    res = {"dtffbtc_counts": counts, "dtffbtc_counts_exact": all(v["equal"] for v in counts.values()),
           "cotr_is_fit": cotr, "basis_cells": basis, "btcnq2_qa": nq2,
           "parent_pins": {"now": pp_now, "stored": C.PARENT_PINS, "equal": pp_now == C.PARENT_PINS},
           "tffbtc_premise_pins_equal": tpr["pins"] == C.PARENT_PINS["tffbtc"]}
    C.save("premise_b.json", res)
    return res


# ============================================================================ (c) PS-1(d)
def primary_worlds(p: pd.DataFrame, keep: np.ndarray, n_worlds: int = C.N_WORLDS, seed: int = C.SEED) -> dict:
    sg = D.segments(p)
    I, H = sg["IS"], sg["HO"]

    def _cells_all(x, y, seg, lines=None):
        return S.is_cells(x, y, seg, lines, keep=keep)

    y, x, seg = I.y.to_numpy(float), I.x.to_numpy(float), I.seg.to_numpy()
    yh, xh = H.y.to_numpy(float), H.x.to_numpy(float)
    rng = np.random.default_rng(seed)
    W = {"aaft_x": [], "aaft_y": [], "aaft_both": [], "shift_x": []}
    for _ in range(n_worlds):
        W["aaft_x"].append(_cells_all(S.aaft(x, rng), y, seg))
        W["aaft_y"].append(_cells_all(x, S.aaft(y, rng), seg))
        W["aaft_both"].append(_cells_all(S.aaft(x, rng), S.aaft(y, rng), seg))
    for k in S.shift_offsets(len(x), n_worlds, rng, C.SHIFT_MIN):
        W["shift_x"].append(_cells_all(np.roll(x, int(k)), y, seg))
    HW = {"block_x": [], "aaft_x": [], "aaft_both": []}
    if len(H) >= 10:
        for j in rng.integers(0, len(I) - len(H), size=n_worlds):
            HW["block_x"].append(S.hac_cell(x[j: j + len(H)], yh))
        for _ in range(n_worlds):
            HW["aaft_x"].append(S.hac_cell(S.aaft(xh, rng), yh))
            HW["aaft_both"].append(S.hac_cell(S.aaft(xh, rng), S.aaft(yh, rng)))
    cells_keys = ["pooled", *C.PERIODS]
    size_bare = {}
    for f, ws in W.items():
        size_bare[f] = {"worlds": len(ws),
                        **{f"{k}_pass": float(np.mean([w[k].get("pass_bare", False) for w in ws])) for k in cells_keys},
                        **{f"{k}_contra": float(np.mean([w[k].get("contra_bare", False) for w in ws])) for k in cells_keys},
                        "joint_is_rule": float(np.mean([S.is_verdict(w, "pass_bare", "contra_bare") == "supports" for w in ws])),
                        "is_contradicts": float(np.mean([S.is_verdict(w, "pass_bare", "contra_bare") == "contradicts" for w in ws])),
                        "q95_pooled_t": S.q([w["pooled"].get("t") for w in ws], 0.95),
                        "q05_pooled_t": S.q([w["pooled"].get("t") for w in ws], 0.05)}
    for f, ws in HW.items():
        if ws:
            size_bare[f"HO_{f}"] = {"worlds": len(ws), "pass": float(np.mean([w["pass_bare"] for w in ws])),
                                    "contra": float(np.mean([w["contra_bare"] for w in ws])),
                                    "q95_t": S.q([w.get("t") for w in ws], 0.95), "q05_t": S.q([w.get("t") for w in ws], 0.05)}
    lines = {}
    for k in cells_keys:
        lines[k] = {"pass": max(1.645, *[S.q([w[k].get("t") for w in ws], 0.95) for ws in W.values()]),
                    "contra": min(-1.645, *[S.q([w[k].get("t") for w in ws], 0.05) for ws in W.values()])}
    if HW["block_x"]:
        lines["HO"] = {"pass": max(1.645, *[S.q([w.get("t") for w in ws], 0.95) for ws in HW.values()]),
                       "contra": min(-1.645, *[S.q([w.get("t") for w in ws], 0.05) for ws in HW.values()])}

    def apply(w, L):
        return {kk: (vv | {"pass": bool(vv["b"] > 0 and vv["t"] > L[kk]["pass"]), "contra": bool(vv["b"] < 0 and vv["t"] < L[kk]["contra"])}
                     if (vv.get("b") is not None and kk in L) else vv) for kk, vv in w.items()}

    after = {}
    for f, ws in W.items():
        rs = [apply(w, lines) for w in ws]
        after[f] = {"joint_is_supports": float(np.mean([S.is_verdict(r) == "supports" for r in rs])),
                    "is_contradicts": float(np.mean([S.is_verdict(r) == "contradicts" for r in rs]))}
    for f, ws in HW.items():
        if ws:
            after[f"HO_{f}"] = {"pass": float(np.mean([w["b"] > 0 and w["t"] > lines["HO"]["pass"] for w in ws])),
                                "contra": float(np.mean([w["b"] < 0 and w["t"] < lines["HO"]["contra"] for w in ws]))}
    # a single-family line (the ideation's 'surrogate q95' read literally on one family) checked on the other families
    cross = {}
    for f, ws in W.items():
        lf = S.q([w["pooled"].get("t") for w in ws], 0.95)
        cross[f] = {g: float(np.mean([w2["pooled"].get("t", -9) > lf for w2 in ws2])) for g, ws2 in W.items()}
    # power: planted rho on the real x with surrogate noise for y (AAFT of y, or circular shifts of y)
    xs = S.std(x)
    power = {}
    for rho in C.RHOS:
        hi, hh = [], []
        for w in range(n_worlds // 2):
            u = S.std(S.aaft(y, rng)) if w % 2 == 0 else S.std(np.roll(y, int(rng.integers(C.SHIFT_MIN, len(y) - C.SHIFT_MIN))))
            yy = rho * xs + np.sqrt(1 - rho * rho) * u
            hi.append(S.is_verdict(S.is_cells(x, yy, seg, lines, keep=keep)) == "supports")
            if len(H) >= 10:
                yyh = rho * S.std(xh) + np.sqrt(1 - rho * rho) * S.std(S.aaft(yh, rng))
                hh.append(bool(S.hac_cell(xh, yyh, lines["HO"]).get("pass")))
        power[str(rho)] = {"IS_joint": float(np.mean(hi)), "HO_pass": float(np.mean(hh)) if hh else None}
    n_by = {"pooled": len(I), **{k: int((seg == k).sum()) for k in C.PERIODS}, "HO": len(H)}
    return {"n": n_by, "size_bare": size_bare, "lines": lines, "size_registered": after, "cross_family_pooled_size": cross,
            "power": power, "lags": {"pooled": C.nw_lag(len(I)), **{k: C.nw_lag(int((seg == k).sum())) for k in C.PERIODS}, "HO": C.nw_lag(len(H))}}


def _two_blocks(n: int, m: int, rng) -> tuple[int, int]:
    while True:
        a, b = (int(v) for v in rng.integers(0, n - m, size=2))
        if abs(a - b) >= m:
            return a, b


def later_lines(p: pd.DataFrame, n_l: int = C.N_LATER, n_worlds: int = C.N_WORLDS, seed: int = C.SEED + 3) -> dict:
    """MEC-TFF-AMTIE-L: y from one IS block, x from a disjoint IS block (real noise, independent by construction); HAC t quantiles
    -> lines never looser than +-1.645; power at planted rho."""
    I = D.segments(p)["IS"]
    y, x = I.y.to_numpy(float), I.x.to_numpy(float)
    rng = np.random.default_rng(seed)
    ws = []
    for _ in range(n_worlds):
        a, b = _two_blocks(len(I), n_l, rng)
        ws.append(S.hac_cell(x[b: b + n_l], y[a: a + n_l]))
    lines = {"pass": max(1.645, S.q([w["t"] for w in ws], 0.95)), "contra": min(-1.645, S.q([w["t"] for w in ws], 0.05))}
    size = {"bare_pass": float(np.mean([w["pass_bare"] for w in ws])), "bare_contra": float(np.mean([w["contra_bare"] for w in ws])),
            "after_pass": float(np.mean([w["b"] > 0 and w["t"] > lines["pass"] for w in ws])),
            "after_contra": float(np.mean([w["b"] < 0 and w["t"] < lines["contra"] for w in ws]))}
    power = {}
    for rho in C.RHOS:
        h = []
        for _ in range(n_worlds // 2):
            a, b = _two_blocks(len(I), n_l, rng)
            xx = x[b: b + n_l]
            yy = rho * S.std(xx) + np.sqrt(1 - rho * rho) * S.std(y[a: a + n_l])
            h.append(bool(S.hac_cell(xx, yy, lines).get("pass")))
        power[str(rho)] = float(np.mean(h))
    return {"n": n_l, "lag": C.nw_lag(n_l), "lines": lines, "size": size, "power": power}


def part_c() -> dict:
    t = D.tff_weekly()
    p = D.panel(t=t)
    keep = ~D.spans_step(D.segments(p)["IS"], D.step_reports(t))
    res = {"primary": primary_worlds(p, keep), "later": later_lines(p)}
    C.save("premise_c.json", res)
    return res


# ============================================================================ (e) family, pins, checks
def part_e() -> dict:
    from ai_trader.research import ledger as LG

    root = C.ledger_root()
    fam = LG.family_of(C.FAMILY, root=root)
    return {"family_label": C.FAMILY, "ledger_family": fam, "n_trials": {"FORECAST": LG.n_trials("FORECAST", root=root),
                                                                          "PROGRAM": LG.n_trials("PROGRAM", root=root)}}


def checks(a, b, c, e) -> dict:
    pc = c["primary"]
    return {
        "tff_btc_rows_455": a["tff_btc"]["raw_rows"] == 455,
        "tff_grid_equals_tffbtc_reader": a["tff_btc"]["same_grid_as_tffbtc_reader"] and a["tff_btc"]["W_max_abs_diff_vs_tffbtc"] == 0.0,
        "tff_release_after_report": a["tff_btc"]["release_after_report_min_days"] >= 2,
        "tff_no_null_shares": a["tff_btc"]["nulls_A"] == 0,
        "known_after_report": a["pairs"]["known_after_report"],
        "rb1_dtffbtc_counts_exact": b["dtffbtc_counts_exact"],
        "rb1_cotr_is_fit_exact": b["cotr_is_fit"]["exact"],
        "rb1_basis_cells_exact": b["basis_cells"]["exact"],
        "rb1_btcnq2_qa_exact": b["btcnq2_qa"]["exact"],
        "parent_pins_unchanged": b["parent_pins"]["equal"] and b["tffbtc_premise_pins_equal"],
        "pairs_min": pc["n"]["pooled"] >= C.MIN_N["pooled"] and all(pc["n"][k] >= C.MIN_N["period"] for k in C.PERIODS),
        "sizes_after_lines": all(v.get("joint_is_supports", 0) <= C.SIZE_TOL and v.get("is_contradicts", 0) <= C.SIZE_TOL
                                 and v.get("pass", 0) <= C.SIZE_TOL and v.get("contra", 0) <= C.SIZE_TOL for v in pc["size_registered"].values()),
        "later_sizes_after_lines": max(c["later"]["size"]["after_pass"], c["later"]["size"]["after_contra"]) <= C.SIZE_TOL,
        "family_maps_forecast": e["ledger_family"] == "FORECAST",
    }


def main(argv: list[str]) -> int:
    parts = argv or ["all"]
    if "all" in parts:
        parts = ["a", "b", "c", "e"]
    fn = {"a": part_a, "b": part_b, "c": part_c}
    for k in parts:
        if k in fn:
            C.log("premise", k)
            fn[k]()
    if "e" in parts:
        a, b, c = (C.load(f"premise_{k}.json") for k in "abc")
        e = part_e()
        ck = checks(a, b, c, e)
        size_mb = sum(f.stat().st_size for f in C.OUT.rglob("*") if f.is_file()) / 1e6
        ck["outputs_under_20mb"] = size_mb < 20
        pr = {"checks": ck, "all_pass": all(ck.values()), "pins": C.pins(), "parent_pins": C.PARENT_PINS, "inputs": C.input_hashes(),
              "family": e, "lines": c["primary"]["lines"], "lines_later": c["later"]["lines"], "power": c["primary"]["power"],
              "power_later": c["later"]["power"], "outputs_mb": size_mb}
        C.save("premise.json", pr)
        C.log("checks", ck, "all_pass", pr["all_pass"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
