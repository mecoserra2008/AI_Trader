"""HOLOPT run (after registration): MEC-IEV-USHOL and MEC-HOLVRP-BTC as registered; arms carry no verdict weight.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.holopt.run   -> data/research/holopt/res.json

Refuses unless premise.json all_pass (common.gate). The registered lines are the premise's (premise_c.json); the run recomputes
them with the same seeds and records whether they are identical.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from . import common as C
from . import premise as P
from . import stats as S

_XMAP: dict = {}


def _null(keys, pool, segs, cnt, seed):
    nd = S.null_draws(keys, pool, C.N_NULL, (seed, 1))
    per = {s: S.null_draws([k for k in keys if k[0] == s], pool, C.N_NULL, (seed, 3, i)) for i, s in enumerate(segs) if cnt[s]}
    return nd, per


def reading(name: str, val: dict, days: list, hol: set, cal: dict, is_segs, seed, start: date = date(2020, 1, 1),
            with_ho: bool = True, verdict_rule: bool = True) -> dict:
    if name not in _XMAP:
        _XMAP[name] = S.ordinary_x(val, hol, cal, start, C.LAST)
    xmap = _XMAP[name]
    pool = S.null_pool(xmap)
    out: dict = {"ordinary_days": len(xmap)}
    parts = [("IS", tuple(is_segs))] + ([("HO", ("HO",))] if with_ho else [])
    for part, segs in parts:
        ev = S.diffs([d for d in days if C.seg_of(d) in segs], val, hol, cal)
        if not ev:
            out[part] = {"n": 0}
            continue
        keys = [(e["seg"], e["wd"], e["month"]) for e in ev]
        cnt = {s: sum(1 for e in ev if e["seg"] == s) for s in segs}
        nd, per = _null(keys, pool, segs, cnt, seed)
        pw = S.placebo_worlds([e["date"] for e in ev], xmap, C.N_PLACEBO, (seed, 4))
        x = np.array([e["x"] for e in ev])
        m = float(x.mean())
        cm = {s: float(np.mean([e["x"] for e in ev if e["seg"] == s])) for s in segs if cnt[s]}
        r = {"n": len(ev), "cnt": cnt, "mean": m, "cell_means": cm,
             "per_day": [(str(e["date"]), e["seg"], round(e["x"], 5), e["n_matched"]) for e in ev],
             "p_low_iid": S.p_low(nd, m), "p_low_placebo": S.p_low(pw["pooled"], m),
             "p_high_iid": float((1 + np.sum(nd >= m)) / (len(nd) + 1)), "p_high_placebo": float((1 + np.sum(pw["pooled"] >= m)) / (len(pw["pooled"]) + 1)),
             "iid_q05_q95": (float(np.quantile(nd, 0.05)), float(np.quantile(nd, 0.95))),
             "placebo_q05_q95": (float(np.quantile(pw["pooled"], 0.05)), float(np.quantile(pw["pooled"], 0.95))) if pw["n"] else None,
             "loo_range": (float(min((x.sum() - v) / (len(x) - 1) for v in x)), float(max((x.sum() - v) / (len(x) - 1) for v in x))) if len(x) > 1 else None}
        if verdict_rule:
            ti, tp = S.thresholds(nd, per), S.thresholds(pw["pooled"], pw["per"])
            if part == "IS":
                liberal = any(v > C.SIZE_TOL for v in S.rule_rates(pw, ti, segs).values() if isinstance(v, float))
                thr = S.widen(ti, tp) if liberal else ti
                r["thr"] = thr
                r["liberal_iid"] = bool(liberal)
                r["rule"] = S.rule(m, cm, cnt, thr, segs)
            else:
                q05, q95 = min(ti["pass_q05"], tp["pass_q05"]), max(ti["contra_q95"], tp["contra_q95"])
                r["thr"] = {"q05": q05, "q95": q95}
                r["rule"] = S.ho_rule(m, len(ev), q05, q95)
        out[part] = r
    return out


def main() -> dict:
    pr = C.gate()
    pc = C.load("premise_c.json")
    hol_l = C.holidays()
    hol = set(hol_l)
    cal = C.calendar()
    V = P.values()
    res: dict = {"version": C.VERSION, "premise_all_pass": pr["all_pass"]}
    names = {}
    from ai_trader.research.ushol import data as UD

    names = UD.hand_holidays(2015, 2026)
    ps = {}
    for i, (hid, val) in enumerate(V.items()):
        seed = C.SEED + 100 * i
        r = reading(hid, val, hol_l, hol, cal, C.IS_SEGS_ID[hid], seed)
        r["thr_equals_premise"] = bool(r["IS"]["thr"] == pc[hid]["IS"]["thr"] and r["HO"]["thr"]["q05"] == pc[hid]["HO"]["thr"]["q05"]
                                       and r["HO"]["thr"]["q95"] == pc[hid]["HO"]["thr"]["q95"])
        if not r["thr_equals_premise"]:                  # the registered lines are the premise's
            t = pc[hid]["IS"]["thr"]
            r["IS"]["rule"] = S.rule(r["IS"]["mean"], r["IS"]["cell_means"], r["IS"]["cnt"], t, C.IS_SEGS_ID[hid])
            r["HO"]["rule"] = S.ho_rule(r["HO"]["mean"], r["HO"]["n"], pc[hid]["HO"]["thr"]["q05"], pc[hid]["HO"]["thr"]["q95"])
        va, vb = S.two_part(r["IS"]["rule"]["pass"], r["IS"]["rule"]["contra"], r["HO"]["rule"]["pass"], r["HO"]["rule"]["fail"])
        r["verdict"] = {"llm_in_sample": va, "clean_holdout": vb}
        ps[hid] = max(r["IS"]["p_low_iid"], r["IS"]["p_low_placebo"])
        r["decisive_p_IS"] = ps[hid]
        res[hid] = r
        C.log(hid, va, vb, r["IS"]["mean"], r["HO"]["mean"])
    res["holm_IS"] = C.holm(ps)
    # ---------------------------------------------------------------- arms (no verdict weight)
    w1 = V["MEC-IEV-USHOL"]
    A: dict = {}
    is_days = [d for d in hol_l if C.seg_of(d) in C.IS_SEGS]

    def sub(nm, f, seed):
        A[nm] = reading("MEC-IEV-USHOL", w1, [d for d in hol_l if f(d)], hol, cal, C.IS_SEGS, seed, verdict_rule=False)

    A["ETH_w1_E3"] = reading("ETH", C.rows(C.ROWS_ETH, "w1"), hol_l, hol, cal, ("E3",), C.SEED + 500, start=date(2024, 11, 21))
    A["w2_D+2"] = reading("w2", P.w2_rows(), hol_l, hol, cal, ("E2", "E3"), C.SEED + 510, verdict_rule=False)
    tab = C.row_table(C.ROWS_BTC)
    cut = C.load("premise_a.json")["rmse_cut_IS_q90"]
    filt = {d: v for d, v in w1.items() if tab[d]["rmse"] is not None and tab[d]["rmse"] <= cut and (tab[d]["n_strikes"] or 0) >= 5}
    A["rmse_filtered"] = reading("rmse", filt, hol_l, hol, cal, C.IS_SEGS, C.SEED + 520, verdict_rule=False)
    sub("monday_only", lambda d: d.weekday() == 0, C.SEED + 530)
    sub("year_end_only", lambda d: names.get(d) in ("thanksgiving", "christmas", "new_year"), C.SEED + 540)
    sub("no_year_end", lambda d: names.get(d) not in ("thanksgiving", "christmas", "new_year"), C.SEED + 550)
    sub("good_friday", lambda d: names.get(d) == "good_friday", C.SEED + 560)
    before = []
    for d in hol_l:
        b = d - timedelta(days=1)
        while b.weekday() >= 5:
            b -= timedelta(days=1)
        if b not in hol:
            before.append(b)
    A["day_before_w1"] = reading("MEC-IEV-USHOL", w1, before, hol, cal, C.IS_SEGS, C.SEED + 570, verdict_rule=False)
    rv1 = C.rows(C.ROWS_BTC, "rv1")
    A["o6f_rv1_over_w1_with_2020"] = reading("rv1w1", {d: rv1[d] / w1[d] for d in w1 if d in rv1}, hol_l, hol, cal, C.IS_SEGS, C.SEED + 580, verdict_rule=False)
    rv = C.rv08("BTCUSDT")
    A["realised_rv08_lr"] = reading("rv08", rv, hol_l, hol, cal, ("E1", "E2", "E3"), C.SEED + 590, start=date(2021, 1, 1), verdict_rule=False)
    res["arms"] = A
    res["n_is_days"] = len(is_days)
    C.save("res.json", res)
    return res


if __name__ == "__main__":
    main()
