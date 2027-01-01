"""HOLMM statistics (frozen at the premise commit): HOLOPT's frozen design functions (holopt.stats at f07d8f4) on HOLMM's
series, with the registered lines ALWAYS the more conservative of the two null families (HOLOPT's lesson: the weekday x month
pseudo-holiday null alone was liberal on real-design placebo worlds).

events      holiday rows {date, seg, wd, month, n_matched[, x]} (holopt.stats.diffs: USHOL's 'frozen' matched rule, >= 2).
ordinary    x of every ordinary weekday (not a NYSE holiday, not an FOMC / CPI / NFP day, inside HOLOPT's segments 2021-01-01
            .. 2026-12-17) (holopt.stats.ordinary_x).
lines       per part (IS / HO): the design null (holopt.stats.null_draws: one ordinary day per holiday from its (segment,
            weekday, month) key, widened to months m-1 .. m+1 below 4 days; 20,000 sets) and the cluster-shift placebo worlds
            (holopt.stats.placebo_worlds: every holiday cluster within 10 days shifted by one random +-2 .. +-6 weeks; 4,000
            worlds); IS lines = holopt.stats.widen(design, placebo) (pass q05 = min, contradiction q95 = max, cell q95 = max);
            HO lines = min / max of the two pooled q05 / q95.
rule        IS: holopt.stats.rule (every IS era >= 3 holidays, pooled mean < 0 and < the pass line, no era mean above its cell
            line; contradicts iff pooled mean > the contradiction line). HO: holopt.stats.ho_rule. Two-part verdict:
            holopt.stats.two_part.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from ai_trader.research.holopt import common as HC
from ai_trader.research.holopt import stats as HS

from . import common as C

START = date(2021, 1, 1)


def events(days, val: dict, hol: set, cal: dict, read_event: bool = True) -> list[dict]:
    return HS.diffs(days, val, hol, cal, read_event=read_event)


def ordinary(val: dict, hol: set, cal: dict) -> dict:
    return HS.ordinary_x(val, hol, cal, START, HC.SEGS["HO"][1])


def lines(keys: list[tuple], days: list[date], cnt: dict, xmap: dict, segs: tuple, seed) -> dict:
    """Design-null and placebo thresholds for one part, their sizes on each other, and the conservative lines."""
    pool = HS.null_pool(xmap)
    nd = HS.null_draws(keys, pool, C.N_NULL, (seed, 1))
    nd2 = HS.null_draws(keys, pool, C.N_NULL, (seed, 2))
    per = {s: HS.null_draws([k for k in keys if k[0] == s], pool, C.N_NULL, (seed, 3, i)) for i, s in enumerate(segs) if cnt.get(s)}
    per2 = {s: HS.null_draws([k for k in keys if k[0] == s], pool, C.N_NULL, (seed, 5, i)) for i, s in enumerate(segs) if cnt.get(s)}
    ti = HS.thresholds(nd, per)
    pw = HS.placebo_worlds(days, xmap, C.N_PLACEBO, (seed, 4))
    tp = HS.thresholds(pw["pooled"], pw["per"]) if pw["n"] else ti
    for s in ti["cell_q95"]:
        tp["cell_q95"].setdefault(s, ti["cell_q95"][s])
    iid_w = {"pooled": nd2, "per": per2, "cnt": cnt}
    thr = HS.widen(ti, tp)
    out = {"thr_iid": ti, "thr_placebo": tp, "thr": thr, "sd_iid": float(np.std(nd)), "sd_placebo": float(np.std(pw["pooled"])) if pw["n"] else None,
           "placebo_meta": {k: pw[k] for k in ("n", "cnt", "clusters", "clusters_used", "dropped_days")},
           "key_sizes_min": int(min(len(HS.key_values(k, pool)) for k in keys)) if keys else 0, "_nd": nd, "_pw": pw, "_iid_w": iid_w}
    if len(segs) > 1 or segs != ("HO",):
        out["size_iid_rule_on_placebo"] = HS.rule_rates(pw, ti, segs) if pw["n"] else None
        out["size_iid_rule_on_iid"] = HS.rule_rates(iid_w, ti, segs)
        out["size_final_on_placebo"] = HS.rule_rates(pw, thr, segs) if pw["n"] else None
        out["size_final_on_iid"] = HS.rule_rates(iid_w, thr, segs)
    return out


def ho_lines(L: dict) -> tuple[float, float]:
    return min(L["thr_iid"]["pass_q05"], L["thr_placebo"]["pass_q05"]), max(L["thr_iid"]["contra_q95"], L["thr_placebo"]["contra_q95"])


def power(L: dict, segs: tuple, effs=C.EFF) -> dict:
    pw, iw = L["_pw"], L["_iid_w"]
    out = {}
    for e in effs:
        pe = {"pooled": pw["pooled"] + e, "per": {s: v + e for s, v in pw["per"].items()}, "cnt": pw["cnt"]}
        ie = {"pooled": iw["pooled"] + e, "per": {s: v + e for s, v in iw["per"].items()}, "cnt": iw["cnt"]}
        out[str(e)] = {"placebo": HS.rule_rates(pe, L["thr"], segs)["pass_rate"], "iid": HS.rule_rates(ie, L["thr"], segs)["pass_rate"]}
    return out


def ho_power(L: dict, q05: float, effs=C.EFF) -> dict:
    p = L["_pw"]["pooled"]
    return {str(e): float(np.mean((p + e < 0) & (p + e < q05))) for e in effs}


def public(L: dict) -> dict:
    return {k: v for k, v in L.items() if not k.startswith("_")}


def read(ev: list[dict], xmap: dict, is_segs: tuple, seed, verdict_rule: bool = True, with_ho: bool = True) -> dict:
    """The registered reading on holiday events ev (with x) against ordinary x's (xmap)."""
    out: dict = {"ordinary_days": len(xmap)}
    parts = [("IS", tuple(is_segs))] + ([("HO", ("HO",))] if with_ho else [])
    for part, segs in parts:
        e2 = [e for e in ev if e["seg"] in segs]
        if not e2:
            out[part] = {"n": 0}
            continue
        keys = [(e["seg"], e["wd"], e["month"]) for e in e2]
        cnt = {s: sum(1 for e in e2 if e["seg"] == s) for s in segs}
        L = lines(keys, [e["date"] for e in e2], cnt, xmap, segs, seed if part == "IS" else seed + 9)
        x = np.array([e["x"] for e in e2])
        m = float(x.mean())
        cm = {s: float(np.mean([e["x"] for e in e2 if e["seg"] == s])) for s in segs if cnt[s]}
        nd, pw = L["_nd"], L["_pw"]
        r = {"n": len(e2), "cnt": cnt, "mean": m, "cell_means": cm,
             "per_day": [(str(e["date"]), e["seg"], round(e["x"], 5), e["n_matched"]) for e in e2],
             "p_low_iid": HS.p_low(nd, m), "p_low_placebo": HS.p_low(pw["pooled"], m) if pw["n"] else None,
             "p_high_iid": float((1 + np.sum(nd >= m)) / (len(nd) + 1)),
             "p_high_placebo": float((1 + np.sum(pw["pooled"] >= m)) / (len(pw["pooled"]) + 1)) if pw["n"] else None,
             "loo_range": (float(min((x.sum() - v) / (len(x) - 1) for v in x)), float(max((x.sum() - v) / (len(x) - 1) for v in x))) if len(x) > 1 else None,
             "lines": public(L)}
        if verdict_rule:
            if part == "IS":
                r["thr"] = L["thr"]
                r["rule"] = HS.rule(m, cm, cnt, L["thr"], segs)
            else:
                q05, q95 = ho_lines(L)
                r["thr"] = {"q05": q05, "q95": q95}
                r["rule"] = HS.ho_rule(m, len(e2), q05, q95)
        out[part] = r
    return out
