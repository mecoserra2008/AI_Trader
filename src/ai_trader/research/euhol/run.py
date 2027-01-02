"""EUHOL run (after registration): MEC-EUHOL-CRY and MEC-IEV-EUHOL as registered; arms carry no verdict weight.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.euhol.run   -> data/research/euhol/res.json

Refuses unless premise.json all_pass (common.gate). The registered lines are the premise's (premise_c.json); the run recomputes
them with the same seeds and records whether they are identical (if not, the premise's lines decide).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from . import common as C
from . import premise as P
from . import stats as S

_X: dict = {}


def _xmap(name: str, val: dict, hol: set, cal: dict, start: date, end: date) -> dict:
    if name not in _X:
        _X[name] = S.ordinary_x(val, hol, cal, start, end)
    return _X[name]


def _span(hid: str) -> tuple[date, date]:
    return (date(2021, 1, 1), date(2026, 12, 22)) if hid != "MEC-IEV-EUHOL" else (date(2020, 1, 1), C.LAST_W1 + timedelta(days=1))


def reading(name: str, val: dict, days: list, hol: set, cal: dict, segs, seed: int, span, thr_reg: dict | None = None) -> dict:
    """Pooled and per-cell means of x over `days` in `segs`, p against each family's line stream (same seeds as the premise's
    design), the most conservative lines; with thr_reg the registered rule is applied."""
    xmap = _xmap(name, val, hol, cal, *span)
    ev = S.diffs([d for d in sorted(days) if C.seg_of(d) in segs], val, hol, cal)
    if not ev:
        return {"n": 0}
    dd = [e["date"] for e in ev]
    keys = [(e["seg"], e["wd"], e["month"]) for e in ev]
    cnt = {s: sum(1 for k in keys if k[0] == s) for s in segs}
    x = np.array([e["x"] for e in ev])
    m = float(x.mean())
    cm = {s: float(np.mean([e["x"] for e in ev if e["seg"] == s])) for s in segs if cnt[s]}
    fam = {}
    for j, f in enumerate(("D", "U", "P")):
        w = S.worlds(f, dd, keys, segs, xmap, C.N_PLACEBO if f == "P" else C.N_NULL, (seed, 10 + j))
        fam[f] = {"p_low": S.p_low(w["pooled"], m), "p_high": S.p_high(w["pooled"], m), "thr": S.most_conservative([S.HS.thresholds(w["pooled"], w["per"])])}
    thr = S.most_conservative([fam[f]["thr"] for f in fam])
    r = {"n": len(ev), "cnt": cnt, "mean": m, "cell_means": cm, "thr_recomputed": thr,
         "p_low": {f: fam[f]["p_low"] for f in fam}, "p_high": {f: fam[f]["p_high"] for f in fam},
         "p_low_max": max(fam[f]["p_low"] for f in fam), "p_high_max": max(fam[f]["p_high"] for f in fam),
         "per_day": [(str(e["date"]), e["seg"], round(e["x"], 5), e["n_matched"]) for e in ev],
         "loo_range": (float(min((x.sum() - v) / (len(x) - 1) for v in x)), float(max((x.sum() - v) / (len(x) - 1) for v in x))) if len(x) > 1 else None}
    if thr_reg is not None:
        r["rule"] = S.rule(m, cm, cnt, thr_reg, segs)
    return r


def slim(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("thr_recomputed",)}


def main() -> dict:
    pr = C.gate()
    pc = C.load("premise_c.json")
    pa = C.load("premise_a.json")
    eu, nyse, hol, cal = P.sets()
    V = P.values()
    res: dict = {"version": C.VERSION, "premise_all_pass": pr["all_pass"], "n_eu_days": len(eu)}
    ps = {}
    for i, (hid, val) in enumerate(V.items()):
        seed = C.SEED + 100 * i
        iss = C.IS_SEGS_ID[hid]
        thr = pc[hid]["IS"]["thr"]
        r = {"IS": reading(hid, val, list(eu), hol, cal, iss, seed, _span(hid), thr_reg=thr)}
        r["thr_equals_premise"] = bool(r["IS"]["thr_recomputed"] == thr)
        ho = S.diffs([d for d in sorted(eu) if C.seg_of(d) == "HO"], val, hol, cal)
        r["HO"] = {"n": len(ho), "per_day": [(str(e["date"]), round(e["x"], 5), e["n_matched"]) for e in ho],
                   "mean": float(np.mean([e["x"] for e in ho])) if ho else None,
                   "rule": {"pass": False, "fail": False, "why": f"{len(ho)} HO day(s) < {C.MIN_CELL}: inconclusive by construction"}}
        rr = r["IS"]["rule"]
        va = "supports" if rr["pass"] else "contradicts" if rr["contra"] else "inconclusive"
        vb = "inconclusive"                       # HO 1 day: neither line can fire (registered)
        r["verdict"] = {"llm_in_sample": va, "clean_holdout": vb}
        ps[hid] = r["IS"]["p_low_max"]
        r["decisive_p_IS"] = ps[hid]
        res[hid] = r
        C.log(hid, va, vb, r["IS"]["mean"], r["IS"]["cell_means"], r["HO"]["mean"])
    res["holm_IS"] = C.holm(ps)

    # ---------------------------------------------------------------- arms (no verdict weight)
    reg = pa["registered"]
    cat = {date.fromisoformat(k): v["category"] for k, v in reg.items()}
    after = {date.fromisoformat(k): v["after_nyse_holiday"] for k, v in reg.items()}
    hand = set(C.hand_days(2018, 2026))
    A: dict = {}
    for i, (hid, val) in enumerate(V.items()):
        iss = C.IS_SEGS_ID[hid]
        sp = _span(hid)
        base = C.SEED + 1000 + 100 * i
        a = {}
        for j, c in enumerate(("both", "uk_only", "continental_only")):
            a[f"category_{c}"] = slim(reading(hid, val, [d for d in eu if cat[d] == c], hol, cal, iss, base + j, sp))
        a["ideation_hand_days_only"] = slim(reading(hid, val, [d for d in eu if d in hand], hol, cal, iss, base + 10, sp))
        a["not_after_a_nyse_holiday"] = slim(reading(hid, val, [d for d in eu if not after[d]], hol, cal, iss, base + 11, sp))
        a["after_a_nyse_holiday"] = slim(reading(hid, val, [d for d in eu if after[d]], hol, cal, iss, base + 12, sp))
        a["no_december"] = slim(reading(hid, val, [d for d in eu if d.month != 12], hol, cal, iss, base + 13, sp))
        A[hid] = a
    # CRY-only arms: London hours, ETH, the alt basket, volume
    ac = A["MEC-EUHOL-CRY"]
    iss = C.IS_SEGS_ID["MEC-EUHOL-CRY"]
    sp = _span("MEC-EUHOL-CRY")
    ac["london_07_16_utc"] = slim(reading("lon", C.rv_hours("BTCUSDT", 7, 16), list(eu), hol, cal, iss, C.SEED + 2000, sp))
    ac["ETH_rv24"] = slim(reading("eth", C.rv24("ETHUSDT"), list(eu), hol, cal, iss, C.SEED + 2010, sp))
    import polars as pl

    from ai_trader.research.ushol import data as UD

    p = UD.sigma_panel(with_rv=True)
    q = p.filter((pl.col("k") > 84) & (pl.col("rv24") > 0)).with_columns(pl.col("rv24").log().alias("lrv"))
    g = q.group_by("date").agg(pl.col("lrv").mean().alias("m"), pl.len().alias("n"))
    basket = {d: float(np.exp(m)) for d, m, n in zip(g["date"].to_list(), g["m"].to_list(), g["n"].to_list(), strict=True) if n >= 10}
    ac["basket_geo_mean_rv24"] = slim(reading("basket", basket, list(eu), hol, cal, iss, C.SEED + 2020, (date(2021, 5, 1), sp[1])))
    from ai_trader.research.holmm import data as MD

    ser = MD.series("BTCUSDT")
    ac["quote_volume_qv24"] = slim(reading("qv", ser["qv"], list(eu), hol, cal, iss, C.SEED + 2030, sp))
    ac["rv24_over_qv24"] = slim(reading("ratio", ser["ratio"], list(eu), hol, cal, iss, C.SEED + 2040, sp))
    # IEV-only arm: g = ln(RV_08 / w1) (the holiday gap, as MEC-HOLVRP-BTC)
    from ai_trader.research.holopt import common as HC

    rv08 = HC.rv08("BTCUSDT")
    w1 = V["MEC-IEV-EUHOL"]
    A["MEC-IEV-EUHOL"]["g_rv08_over_w1"] = slim(reading("g", {d: rv08[d] / w1[d] for d in w1 if d in rv08}, list(eu), hol, cal, ("E1", "E2", "E3"),
                                                        C.SEED + 2050, (date(2021, 1, 1), C.LAST_W1 + timedelta(days=1))))
    # USHOL's own reading with European days removed from its matched sets (the D-EUHOL-P bias question; seen parent)
    from ai_trader.research.ushol import common as UC
    from ai_trader.research.ushol import run as UR

    rvb = V["MEC-EUHOL-CRY"]
    by = {s: [d for d in nyse if UC.era_of(d) == s] for s in UC.IS_ERAS}
    segs_excl, _ = UR._segs(rvb, by, nyse | set(eu), cal, C.RULE)
    segs_orig, _ = UR._segs(rvb, by, nyse, cal, C.RULE)
    allx_e = np.concatenate([segs_excl[s][0] for s in UC.IS_ERAS])
    allx_o = np.concatenate([segs_orig[s][0] for s in UC.IS_ERAS])
    res["ushol_lr_without_european_matched_days"] = {"pooled_orig": float(allx_o.mean()), "pooled_excl": float(allx_e.mean()),
                                                     "n_orig": len(allx_o), "n_excl": len(allx_e),
                                                     "eras_orig": {s: float(segs_orig[s][0].mean()) for s in UC.IS_ERAS},
                                                     "eras_excl": {s: float(segs_excl[s][0].mean()) for s in UC.IS_ERAS}}
    res["arms"] = A
    C.save("res.json", res)
    C.log("done", {h: res[h]["verdict"] for h in V})
    return res


if __name__ == "__main__":
    main()
