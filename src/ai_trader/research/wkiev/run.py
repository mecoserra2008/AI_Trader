"""WKIEV run (after registration): MEC-IEV-WKND, MEC-IEV-WKTREND and MEC-IEV-HOLWK as registered; arms carry no verdict weight.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.wkiev.run   -> data/research/wkiev/res.json

Refuses unless premise.json all_pass (common.gate). Lines are computed here on the real Saturday rows by the registered
procedure (stats.level_lines / pooled_lines / trend_lines / holwk_lines; the more conservative over the families), seeds fixed.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from . import common as C
from . import stats as S


def _loo(x: np.ndarray):
    return (float(min((x.sum() - v) / (len(x) - 1) for v in x)), float(max((x.sum() - v) / (len(x) - 1) for v in x))) if len(x) > 1 else None


def _p_low_fams(draws: dict, est: float, keys) -> float:
    return max(S.p_low(draws[k], est) for k in keys if k in draws)


def level_block(ev: list[dict], tue_ev: list[dict] | None, rng, segs=C.IS_SEGS, with_ho: bool = True) -> dict:
    allsegs = tuple(segs) + (("HO",) if with_ho else ())
    cm = S.cells(ev, allsegs)
    tm = S.cells(tue_ev, allsegs) if tue_ev is not None else None
    n = {s: len(cm[s]["dates"]) for s in allsegs}
    lines, means, p = {}, {}, {}
    for s in allsegs:
        if n[s] < C.MIN_CELL:
            continue
        x = cm[s]["x"]
        lines[s] = S.level_lines(x, rng, tue=(tm[s]["x"] if tm is not None and tm[s]["x"] is not None else None))
        means[s] = float(x.mean())
        p[s] = _p_low_fams(lines[s]["_draws"], means[s], ("A", "W", "B"))
    ok = [s for s in segs if s in lines]
    pooled = S.pooled_lines({s: lines[s] for s in ok}, {s: n[s] for s in ok}) if ok else None
    N = sum(n[s] for s in ok)
    pm = float(sum(n[s] * means[s] for s in ok) / N) if N else None
    return {"cm": cm, "n": n, "lines": lines, "means": means, "p_low": p, "pooled": pooled, "pooled_mean": pm,
            "loo": {s: _loo(cm[s]["x"]) for s in lines}}


def slim_level(b: dict) -> dict:
    return {"n": b["n"], "means": b["means"], "p_low": b["p_low"], "pooled_mean": b["pooled_mean"], "pooled": b["pooled"],
            "lines": S.strip(b["lines"]), "loo": b["loo"],
            "per_day": {s: [(str(d), round(float(x), 5)) for d, x in zip(b["cm"][s]["dates"], b["cm"][s]["x"], strict=True)]
                        for s in b["lines"]}}


def trend_block(b: dict, rng, segs=C.IS_SEGS) -> dict:
    cm = b["cm"]
    t = np.concatenate([cm[s]["t"] for s in segs])
    x = np.concatenate([cm[s]["x"] for s in segs])
    dates = [d for s in segs for d in cm[s]["dates"]]
    tl = S.trend_lines(t, x, dates, {s: cm[s] for s in segs}, rng, segs=segs)
    bb = float(S.slopes(t, x[None, :])[0])
    tt = float(S.hac_t(t, x[None, :])[0])
    ed = float(cm["E3"]["x"].mean() - cm["E1"]["x"].mean())
    rule = S.trend_rule(bb, tt, ed, tl)
    d = tl["_draws"]
    p = max(S.p_low(d["bP"], bb), S.p_low(d["bW"], bb), S.p_low(d["tP"], tt), S.p_low(d["tW"], tt))
    ph = max(S.p_high(d["bP"], bb), S.p_high(d["bW"], bb), S.p_high(d["tP"], tt), S.p_high(d["tW"], tt))
    return {"n": len(x), "slope_per_year": bb, "hac_t": tt, "era_diff_E3_minus_E1": ed, "lines": S.strip(tl), "rule": rule,
            "p_low": p, "p_high": ph, "cell_means": {s: float(cm[s]["x"].mean()) for s in segs}}


def ho_diff(b: dict, rng) -> dict:
    """HO mean - E1 mean with families A, S, W on the difference (registered HO rule of MEC-IEV-WKTREND)."""
    h, e = b["lines"]["HO"], b["lines"]["E1"]
    dA = h["_draws"]["A"] - e["_draws"]["A"]
    dW = h["_draws"]["W"] - e["_draws"]["W"]
    se = float(np.sqrt(h["se_block"] ** 2 + e["se_block"] ** 2))
    fam = {"A": (float(np.quantile(dA, 0.05)), float(np.quantile(dA, 0.95))), "W": (float(np.quantile(dW, 0.05)), float(np.quantile(dW, 0.95))),
           "S": (-h["t_q95"] * se, h["t_q95"] * se)}
    lo, hi = min(v[0] for v in fam.values()), max(v[1] for v in fam.values())
    diff = b["means"]["HO"] - b["means"]["E1"]
    return {"diff": diff, "families": fam, "lo": lo, "hi": hi, "pass": bool(diff < 0 and diff < lo), "fail": bool(diff > hi)}


def holwk_block(sat: dict, w1: dict, hol: set, cal: dict, rng) -> dict:
    from ai_trader.research.holopt import stats as HS

    hd = sorted(hol)
    xmap = HS.ordinary_x(w1, hol, cal, date(2020, 1, 1), C.LAST)
    out: dict = {}
    for part, segs in (("IS", C.IS_SEGS), ("HO", ("HO",))):
        ev = HS.diffs([d for d in hd if C.seg_of(d) in segs], w1, hol, cal)
        hdays = {s: [e["date"] for e in ev if e["seg"] == s] for s in segs}
        hx = {s: np.array([e["x"] for e in ev if e["seg"] == s]) for s in segs}
        nh = {s: len(hdays[s]) for s in segs}
        ns = {s: sat["n"][s] for s in segs}
        pw = HS.placebo_worlds([d for s in segs for d in hdays[s]], xmap, C.N_BOOT, (C.SEED, 17, 0 if part == "IS" else 1))
        per = pw["per"] if part == "IS" else {"HO": pw["pooled"]}
        hol_pl = {s: per[s] - per[s].mean() for s in segs}
        hol_A = {s: S.cluster_boot(hdays[s], hx[s], C.N_BOOT, rng) for s in segs}
        sat_A = {s: sat["lines"][s]["_draws"]["A"] for s in segs}
        sat_W = {s: sat["lines"][s]["_draws"]["W"] for s in segs}
        ncl = len(HS.clusters([d for s in segs for d in hdays[s]]))
        hl = S.holwk_lines(hol_A, hol_pl, sat_A, sat_W, nh, ncl)
        W = sum(nh.values())
        cell = {s: float(hx[s].mean() - sat["means"][s]) for s in segs}
        delta = float(sum(nh[s] / W * cell[s] for s in segs))
        r = {"n_hol": nh, "n_sat": ns, "hol_means": {s: float(hx[s].mean()) for s in segs}, "sat_means": {s: sat["means"][s] for s in segs},
             "delta_cells": cell, "delta": delta, "lines": S.strip(hl), "clusters": ncl,
             "p_high": max(S.p_high(hl["_draws"][k], delta) for k in ("A", "PL", "W")),
             "p_low": max(S.p_low(hl["_draws"][k], delta) for k in ("A", "PL", "W")),
             "per_holiday": [(str(e["date"]), e["seg"], round(e["x"], 5)) for e in ev]}
        if part == "IS":
            r["rule"] = S.holwk_rule(delta, nh, ns, hl)
        else:
            r["rule"] = {"pass": bool(nh["HO"] >= C.MIN_CELL and delta > 0 and delta > hl["hi"]), "fail": bool(delta < hl["lo"])}
        out[part] = r
    return out


def main() -> dict:
    pr = C.gate()
    hol = set(C.holidays())
    cal = C.calendar()
    near = C.near_rel(cal)
    rel = C.rel_days(cal)
    w1 = C.rows(C.ROWS_BTC, "w1")
    rng = np.random.default_rng(C.SEED + 1)
    res: dict = {"version": C.VERSION, "premise_all_pass": pr["all_pass"]}
    sat_ev = S.lev(S.anchors("sat"), w1, hol, near)
    tue_ev = S.lev(S.anchors("tue", hol=hol, excl=rel), w1, hol, near)
    sat = level_block(sat_ev, tue_ev, rng)
    # ---------------------------------------------------------------- MEC-IEV-WKND
    wr = S.wknd_rule(sat["means"], sat["n"], sat["lines"], sat["pooled_mean"], sat["pooled"])
    ho = sat["lines"]["HO"]
    hm = sat["means"]["HO"]
    ho_r = {"pass": bool(hm < 0 and hm < ho["lo"]), "fail": bool(hm > ho["hi"])}
    va, vb = S.two_part(wr["pass"], wr["contra"], ho_r["pass"], ho_r["fail"])
    p_wknd = max(sat["p_low"][s] for s in C.IS_SEGS)
    res["MEC-IEV-WKND"] = {"level": slim_level(sat), "rule": wr, "ho_rule": ho_r, "verdict": {"llm_in_sample": va, "clean_holdout": vb},
                           "decisive_p_IS": p_wknd}
    C.log("WKND", va, vb, sat["means"])
    # ---------------------------------------------------------------- MEC-IEV-WKTREND
    tr = trend_block(sat, rng)
    hd = ho_diff(sat, rng)
    va, vb = S.two_part(tr["rule"]["pass"], tr["rule"]["contra"], hd["pass"], hd["fail"])
    res["MEC-IEV-WKTREND"] = {"trend": tr, "ho_diff": hd, "verdict": {"llm_in_sample": va, "clean_holdout": vb}, "decisive_p_IS": tr["p_low"]}
    C.log("WKTREND", va, vb, tr["slope_per_year"], tr["hac_t"], tr["era_diff_E3_minus_E1"])
    # ---------------------------------------------------------------- MEC-IEV-HOLWK
    hw = holwk_block(sat, w1, hol, cal, rng)
    va, vb = S.two_part(hw["IS"]["rule"]["pass"], hw["IS"]["rule"]["contra"], hw["HO"]["rule"]["pass"], hw["HO"]["rule"]["fail"])
    res["MEC-IEV-HOLWK"] = {**hw, "verdict": {"llm_in_sample": va, "clean_holdout": vb}, "decisive_p_IS": hw["IS"]["p_high"]}
    C.log("HOLWK", va, vb, hw["IS"]["delta"], hw["HO"]["delta"])
    res["holm_IS"] = C.holm({h: res[h]["decisive_p_IS"] for h in ("MEC-IEV-WKTREND", "MEC-IEV-WKND", "MEC-IEV-HOLWK")})
    # ---------------------------------------------------------------- arms (no verdict weight)
    A: dict = {}
    for kind in ("sun", "fri"):
        b = level_block(S.lev(S.anchors(kind), w1, hol, near), None, np.random.default_rng(C.SEED + {"sun": 11, "fri": 12}[kind]))
        A[kind] = {"level": {k: v for k, v in slim_level(b).items() if k != "per_day"}, "trend": trend_block(b, np.random.default_rng(C.SEED + 13))}
    tab = C.row_table(C.ROWS_BTC)
    cut = C.load("premise_a.json")["rmse_cut_IS_q90"]
    filt = {d: v for d, v in w1.items() if tab[d]["rmse"] is not None and tab[d]["rmse"] <= cut and (tab[d]["n_strikes"] or 0) >= 5}
    b = level_block(S.lev(S.anchors("sat"), filt, hol, near), None, np.random.default_rng(C.SEED + 14))
    A["rmse_filtered"] = {"level": {k: v for k, v in slim_level(b).items() if k != "per_day"}, "trend": trend_block(b, np.random.default_rng(C.SEED + 15))}
    b = level_block(sat_ev, None, np.random.default_rng(C.SEED + 16), segs=("E1", "E2", "E3"))
    A["trend_without_2020"] = trend_block(b, np.random.default_rng(C.SEED + 17), segs=("E1", "E2", "E3"))
    rv = C.rv08("BTCUSDT")
    ratio = {d: rv[d] / w1[d] for d in w1 if d in rv}
    bg = level_block(S.lev(S.anchors("sat"), ratio, hol, near), None, np.random.default_rng(C.SEED + 18), segs=("E1", "E2", "E3"))
    A["gap_rv08_over_w1"] = {k: v for k, v in slim_level(bg).items() if k != "per_day"}
    br = level_block(S.lev(S.anchors("sat"), rv, hol, near), None, np.random.default_rng(C.SEED + 19), segs=("E1", "E2", "E3"))
    A["realised_rv08_lr"] = {k: v for k, v in slim_level(br).items() if k != "per_day"}
    eth = C.rows(C.ROWS_ETH, "w1")
    be = level_block(S.lev(S.anchors("sat", start=date(2024, 11, 21)), eth, hol, near), None, np.random.default_rng(C.SEED + 20), segs=("E3",))
    A["ETH_sat"] = {k: v for k, v in slim_level(be).items() if k != "per_day"}
    res["arms"] = A
    C.save("res.json", res)
    return res


if __name__ == "__main__":
    main()
