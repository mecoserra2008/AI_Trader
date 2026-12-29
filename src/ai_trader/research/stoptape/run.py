"""STOPTAPE registered statistics (block STOPTAPE in research/hypotheses.yaml). Light.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name stoptape_run --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.stoptape.run

RB-1: refuses to start unless data/research/stoptape/premise.json exists with all_pass true. Writes res_*.json.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.stoptape import common as C
from ai_trader.research.stoptape import data as D

N = C.N_BOOT


def _nz(x) -> float:
    """None -> 1.0 (a missing analytic p counts as no evidence); 0.0 stays 0.0."""
    return 1.0 if x is None else float(x)


# ============================================================================ quantile vs a threshold, per part
def q_test(x: np.ndarray, days: np.ndarray, thr: float, q: float = C.P99, seed: int = C.SEED) -> dict:
    """Point quantile, 5-95 % day-bootstrap band (one-sided 95 % bounds), bootstrap p of q > thr and q < thr, Woodruff
    analytic bounds and analytic p."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, days = x[ok], np.asarray(days)[ok]
    if len(x) < 20:
        return {"n": int(len(x)), "point": None}
    dr = C.boot(days, lambda i: float(np.quantile(x[i], q)), N, seed)
    w = C.woodruff(x, days, q)
    a = C.analytic_q_p(x, days, thr, q)
    return {"n": int(len(x)), "days": int(len(np.unique(days))), "q": q, "thr": thr, "point": float(np.quantile(x, q)),
            "lo5": float(np.quantile(dr, 0.05)), "hi95": float(np.quantile(dr, 0.95)), "boot_sd": float(np.std(dr, ddof=1)),
            "p_gt": C.p_gt_boot(dr, thr), "p_lt": C.p_lt_boot(dr, thr), "woodruff": w, "p_gt_analytic": a["p_gt"],
            "p_lt_analytic": a["p_lt"], "F_thr": a["F_b"]}


def describe(x: np.ndarray, days: np.ndarray | None = None) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)), "p90": float(np.quantile(x, 0.9)),
            "p99": float(np.quantile(x, 0.99)), "p995": float(np.quantile(x, 0.995)), "p999": float(np.quantile(x, 0.999)),
            "share_gt25": float((x > 25).mean()), "share_gt35": float((x > 35).mean()), "share_gt45": float((x > 45).mean()),
            "share_gt60": float((x > 60).mean())}


def drop_worst_day(g: pl.DataFrame, col: str) -> dict:
    """Without the single worst day (the day with the most events above the part's p99)."""
    x = g[col].to_numpy()
    p99 = float(np.quantile(x, C.P99))
    worst = g.filter(pl.col(col) > p99).group_by("dayi").len().sort(["len", "dayi"], descending=[True, False])
    if worst.height == 0:
        return {"worst_day": None}
    d = int(worst["dayi"][0])
    h = g.filter(pl.col("dayi") != d)
    return {"worst_day": C.iso(d * C.DAY), "events_above_p99_that_day": int(worst["len"][0]),
            "p99_without": float(np.quantile(h[col].to_numpy(), C.P99)), "n_without": h.height}


# ============================================================================ AUD-STOPB-MID / -IL
def tier_budget(cr: pl.DataFrame, MB: pl.DataFrame, tier: int, thr_test: float, seed_off: int) -> dict:
    g = cr.filter(pl.col("tier") == tier)
    out = {"parts": {}, "mark": {}, "by_k": {}}
    for j, p in enumerate(C.PARTS):
        h = g.filter(pl.col("part") == p)
        x, dd = h["S"].to_numpy(), h["dayi"].to_numpy()
        e = q_test(x, dd, thr_test, seed=C.SEED + seed_off + j)
        e["desc"] = describe(x)
        e["drop_worst_day"] = drop_worst_day(h, "S")
        e["share_px_q_nan"] = float((~h["px_q"].is_finite()).mean())
        e["components_p99"] = {"slip_q": C.q_of(h["slip_q"].to_numpy(), C.P99), "beyond_300": C.q_of(h["beyond_300"].to_numpy(), C.P99)}
        out["parts"][p] = e
        for k in (1.0, 2.0, 4.0):
            hk = h.filter(pl.col("k") == k)
            out["by_k"][f"{p}_k{int(k)}"] = describe(hk["S"].to_numpy())
        # mark bracket (events whose 1m mark crosses in the trigger or the next minute)
        m = MB.filter((pl.col("tier") == tier) & (pl.col("part") == p))
        mc = m.filter(pl.col("mark_m") >= 0)
        lo = q_test(mc["S"].to_numpy(), mc["dayi"].to_numpy(), thr_test, seed=C.SEED + 100 + seed_off + j)
        up = q_test(mc["S_up"].to_numpy(), mc["dayi"].to_numpy(), thr_test, seed=C.SEED + 200 + seed_off + j)
        out["mark"][p] = {"events_on_markk": m.height, "cross": mc.height, "coins": int(mc["symbol"].n_unique()) if mc.height else 0,
                          "lower": lo, "upper": up, "ub3_missing": int((~mc["ub3"].is_finite()).sum()) if mc.height else 0,
                          "lower_desc": describe(mc["S"].to_numpy()), "upper_desc": describe(mc["S_up"].to_numpy())}
    # pooled 36-day sensitivity (reported only)
    out["pooled_36d"] = q_test(g["S"].to_numpy(), g["dayi"].to_numpy(), thr_test, seed=C.SEED + 300 + seed_off)
    out["pooled_desc"] = describe(g["S"].to_numpy())
    hi = {p: out["parts"][p].get("hi95") for p in C.PARTS}
    mhi = {p: out["mark"][p]["upper"].get("hi95") for p in C.PARTS}
    out["rule"] = C.apply_rule(hi, mhi)
    hia = {p: (out["parts"][p].get("woodruff") or {}).get("hi") for p in C.PARTS}
    mhia = {p: (out["mark"][p]["upper"].get("woodruff") or {}).get("hi") for p in C.PARTS}
    out["rule_analytic"] = C.apply_rule(hia, mhia)
    out["rule_pooled_36d_sensitivity"] = C.apply_rule({"pooled": out["pooled_36d"].get("hi95")}, mhi)
    return out


def mid(cr, MB) -> dict:
    r = tier_budget(cr, MB, C.MID, C.BUDGET[C.MID], 0)
    for p in C.PARTS:
        e = r["parts"][p]
        e["verdict"] = C.part_verdict(e.get("p_gt"), e.get("p_lt"))
        e["verdict_analytic"] = C.part_verdict(e.get("p_gt_analytic"), e.get("p_lt_analytic"))
    r["decisive_p"] = max(r["parts"][p]["p_gt"] for p in C.PARTS)
    r["decisive_p_analytic"] = max(r["parts"][p]["p_gt_analytic"] for p in C.PARTS)
    r["verdict"] = C.overall(*(r["parts"][p]["verdict"] for p in C.PARTS))
    return r


def illiquid(cr, MB) -> dict:
    r = tier_budget(cr, MB, C.ILL, 45.0, 10)
    for p in C.PARTS:
        e = r["parts"][p]
        e["pass"] = bool(e.get("p_lt") is not None and e["p_lt"] < 0.05)
        e["fail"] = bool(e.get("p_gt") is not None and e["p_gt"] < 0.05)
    r["decisive_p"] = max(r["parts"][p]["p_lt"] for p in C.PARTS)
    r["decisive_p_analytic"] = max(r["parts"][p]["p_lt_analytic"] for p in C.PARTS)
    r["pass"] = all(r["parts"][p]["pass"] for p in C.PARTS)
    r["fail"] = any(r["parts"][p]["fail"] for p in C.PARTS)
    r["implied_budget_note"] = "rule (grid 25/35/45/60, both parts, mark step-up) applied to the illiquid tier: descriptive"
    return r


# ============================================================================ AUD-STOPB-TRADFI
def tradfi(tf: pl.DataFrame) -> dict:
    from ai_trader.research.costaud.premise import session_of

    tf = tf.with_columns(pl.Series("session", session_of(tf["t_trig"].to_numpy())))
    off = tf.filter(pl.col("session") != "us_cash")
    per = {}
    for j, t in enumerate((C.MID, C.ILL)):
        b = C.BUDGET[t]
        e = {}
        for jj, p in enumerate(C.PARTS):
            h = off.filter((pl.col("tier") == t) & (pl.col("part") == p))
            e[p] = q_test(h["S"].to_numpy(), h["dayi"].to_numpy(), b, seed=C.SEED + 400 + 10 * j + jj)
            e[p]["symbols"] = int(h["symbol"].n_unique())
        per[C.TIER_NAME[t]] = e
    dec = {k: (max(v[p]["p_gt"] for p in C.PARTS) if all(v[p].get("p_gt") is not None for p in C.PARTS) else None) for k, v in per.items()}
    deca = {k: (max(v[p]["p_gt_analytic"] for p in C.PARTS) if all(v[p].get("p_gt_analytic") is not None for p in C.PARTS) else None)
            for k, v in per.items()}
    adj, adja = C.holm(dec), C.holm(deca)
    tv = {}
    for k, v in per.items():
        contra = any(v[p].get("p_lt") is not None and v[p]["p_lt"] < 0.05 for p in C.PARTS)
        tv[k] = "supports" if (adj.get(k) is not None and adj[k] < 0.05) else ("contradicts" if contra else "inconclusive")
    ps = [x for x in adj.values() if x is not None]
    psa = [x for x in adja.values() if x is not None]
    desc = {s: {C.TIER_NAME[t]: describe(tf.filter((pl.col("session") == s) & (pl.col("tier") == t))["S"].to_numpy()) for t in (C.MID, C.ILL)}
            for s in ("us_cash", "extended", "closed_weekday", "weekend")}
    by_type = {st: describe(off.filter(pl.col("stype") == st)["S"].to_numpy()) for st in off["stype"].unique().to_list()}
    per_sym = (off.group_by("symbol", "tier").agg(pl.len().alias("n"), pl.col("S").quantile(0.99).alias("p99"))
               .filter(pl.col("n") >= 300).sort("p99", descending=True))
    return {"tiers": per, "decisive_raw": dec, "decisive_holm_within": adj, "decisive_holm_within_analytic": adja, "tier_verdicts": tv,
            "pass": any(x == "supports" for x in tv.values()), "fail": bool(tv) and all(x == "contradicts" for x in tv.values()),
            "decisive_p": min(ps) if ps else None, "decisive_p_analytic": min(psa) if psa else None,
            "by_session": desc, "off_hours_by_stype": by_type, "per_symbol_off_hours": per_sym.to_dicts(),
            "off_hours_vs_60_any_tier": {p: q_test(off.filter(pl.col("part") == p)["S"].to_numpy(), off.filter(pl.col("part") == p)["dayi"].to_numpy(),
                                                   60.0, seed=C.SEED + 450 + i) for i, p in enumerate(C.PARTS)}}


# ============================================================================ MEC-3SCAL
def scal(cr: pl.DataFrame) -> dict:
    P = D.paired_3s(cr.select("symbol", "i", "side", "k", "j", "tier", "part", "dayi", "S"))
    P = P.filter(pl.col("slip3").is_not_null() & pl.col("slip3").is_not_nan())
    out = {"cells": {}}
    for jt, t in enumerate((C.MID, C.ILL)):
        for jp, p in enumerate(C.PARTS):
            g = P.filter((pl.col("tier") == t) & (pl.col("part") == p))
            a, b, dd = g["slip3"].to_numpy(), g["S"].to_numpy(), g["dayi"].to_numpy()
            ratio = float(np.quantile(a, C.P99) / np.quantile(b, C.P99))
            dr = C.boot(dd, lambda i: float(np.quantile(a[i], C.P99) / np.quantile(b[i], C.P99)), N, C.SEED + 500 + 10 * jt + jp)
            p_lo = C.p_gt_boot(dr, 2.0)          # H1 ratio > 2
            p_hi = C.p_lt_boot(dr, 4.0)          # H1 ratio < 4
            wa, wb = C.woodruff(a, dd), C.woodruff(b, dd)
            se_log = float(np.sqrt((wa["se_q"] / wa["point"]) ** 2 + (wb["se_q"] / wb["point"]) ** 2))
            lr = float(np.log(ratio))
            pa_lo = C.z_p(lr, se_log, float(np.log(2.0)), True)
            pa_hi = C.z_p(lr, se_log, float(np.log(4.0)), False)
            lo5, hi95 = float(np.quantile(dr, 0.05)), float(np.quantile(dr, 0.95))
            out["cells"][f"{C.TIER_NAME[t]}_{p}"] = {
                "n": int(len(a)), "p99_3s": float(np.quantile(a, C.P99)), "p99_tape": float(np.quantile(b, C.P99)), "ratio": ratio,
                "lo5": lo5, "hi95": hi95, "p_gt2": p_lo, "p_lt4": p_hi, "p_cell": max(p_lo, p_hi), "p_gt2_analytic": pa_lo,
                "p_lt4_analytic": pa_hi, "p_cell_analytic": max(_nz(pa_lo), _nz(pa_hi)), "pass": max(p_lo, p_hi) < 0.05,
                "fail": bool(hi95 < 2.0 or lo5 > 4.0)}
    cells = out["cells"]
    out["decisive_p"] = max(c["p_cell"] for c in cells.values())
    out["decisive_p_analytic"] = max(c["p_cell_analytic"] for c in cells.values())
    out["pass"] = all(c["pass"] for c in cells.values())
    out["fail"] = any(c["fail"] for c in cells.values())
    out["by_k"] = {f"{C.TIER_NAME[t]}_k{int(k)}": float(np.quantile(g["slip3"].to_numpy(), C.P99) / np.quantile(g["S"].to_numpy(), C.P99))
                   for t in (C.MID, C.ILL) for k in (1.0, 2.0, 4.0) for g in [P.filter((pl.col("tier") == t) & (pl.col("k") == k))] if g.height}
    out["pooled"] = {C.TIER_NAME[t]: float(np.quantile(g["slip3"].to_numpy(), C.P99) / np.quantile(g["S"].to_numpy(), C.P99))
                     for t in (C.MID, C.ILL) for g in [P.filter(pl.col("tier") == t)]}
    return out


# ============================================================================ MEC-STOPK / MEC-STOPLAT (differences of quantiles)
def diff_test(x1, d1, x2, d2, thr: float, upper: bool, seed: int) -> dict:
    """D = p99(x1) - p99(x2) with a joint day-block bootstrap (the same days drawn for both); H1 D > thr (upper) or D < thr."""
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    d1, d2 = np.asarray(d1), np.asarray(d2)
    days = np.unique(np.r_[d1, d2])
    pos = {d: i for i, d in enumerate(days)}
    g1 = np.array([pos[d] for d in d1])
    g2 = np.array([pos[d] for d in d2])
    o1, o2 = np.argsort(g1, kind="stable"), np.argsort(g2, kind="stable")
    b1 = np.r_[0, np.cumsum(np.bincount(g1, minlength=len(days)))]
    b2 = np.r_[0, np.cumsum(np.bincount(g2, minlength=len(days)))]
    rng = np.random.default_rng(seed)
    dr = np.empty(N)
    for r in range(N):
        pick = rng.integers(len(days), size=len(days))
        i1 = np.concatenate([o1[b1[k]:b1[k + 1]] for k in pick])
        i2 = np.concatenate([o2[b2[k]:b2[k + 1]] for k in pick])
        dr[r] = (np.quantile(x1[i1], C.P99) if len(i1) else np.nan) - (np.quantile(x2[i2], C.P99) if len(i2) else np.nan)
    dr = dr[np.isfinite(dr)]
    est = float(np.quantile(x1, C.P99) - np.quantile(x2, C.P99))
    w1, w2 = C.woodruff(x1, d1), C.woodruff(x2, d2)
    se = float(np.sqrt(w1["se_q"] ** 2 + w2["se_q"] ** 2))
    p_dir = C.p_gt_boot(dr, thr) if upper else C.p_lt_boot(dr, thr)
    p_opp = C.p_lt_boot(dr, thr) if upper else C.p_gt_boot(dr, thr)
    return {"est": est, "p99_1": w1["point"], "p99_2": w2["point"], "n1": int(len(x1)), "n2": int(len(x2)), "days": int(len(days)),
            "lo5": float(np.quantile(dr, 0.05)), "hi95": float(np.quantile(dr, 0.95)), "p_dir": p_dir, "p_opp": p_opp,
            "se_analytic": se, "p_dir_analytic": C.z_p(est, se, thr, upper), "p_opp_analytic": C.z_p(est, se, thr, not upper)}


def stopk(cr: pl.DataFrame) -> dict:
    per = {}
    for jt, t in enumerate((C.MID, C.ILL)):
        e = {}
        for jp, p in enumerate(C.PARTS):
            g = cr.filter((pl.col("tier") == t) & (pl.col("part") == p))
            a, b = g.filter(pl.col("k") == 4.0), g.filter(pl.col("k") == 1.0)
            e[p] = diff_test(a["S"].to_numpy(), a["dayi"].to_numpy(), b["S"].to_numpy(), b["dayi"].to_numpy(), 5.0, True, C.SEED + 600 + 10 * jt + jp)
            k2 = g.filter(pl.col("k") == 2.0)
            e[p]["p99_k2"] = C.q_of(k2["S"].to_numpy(), C.P99)
        per[C.TIER_NAME[t]] = e
    dec = {k: max(v[p]["p_dir"] for p in C.PARTS) for k, v in per.items()}
    deca = {k: max(_nz(v[p]["p_dir_analytic"]) for p in C.PARTS) for k, v in per.items()}
    adj, adja = C.holm(dec), C.holm(deca)
    tv = {}
    for k, v in per.items():
        contra = any(v[p]["p_opp"] < 0.05 for p in C.PARTS)
        tv[k] = "supports" if adj[k] < 0.05 else ("contradicts" if contra else "inconclusive")
    return {"tiers": per, "decisive_raw": dec, "decisive_holm_within": adj, "decisive_holm_within_analytic": adja, "tier_verdicts": tv,
            "pass": any(x == "supports" for x in tv.values()), "fail": all(x == "contradicts" for x in tv.values()),
            "decisive_p": min(adj.values()), "decisive_p_analytic": min(adja.values())}


def stoplat(cr: pl.DataFrame) -> dict:
    per = {}
    for jt, t in enumerate((C.MID, C.ILL)):
        e = {}
        for jp, p in enumerate(C.PARTS):
            g = cr.filter((pl.col("tier") == t) & (pl.col("part") == p))
            dd = g["dayi"].to_numpy()
            e[p] = diff_test(g["beyond_1000"].to_numpy(), dd, g["beyond_0"].to_numpy(), dd, 10.0, False, C.SEED + 700 + 10 * jt + jp)
            e[p]["p99_by_latency"] = {f"{L}ms": C.q_of(g[f"beyond_{L}"].to_numpy(), C.P99) for L in (0, 100, 300, 1000, 3000)}
        per[C.TIER_NAME[t]] = e
    m = per["mid"]
    return {"tiers": per, "pass": all(m[p]["p_dir"] < 0.05 for p in C.PARTS), "fail": any(m[p]["p_opp"] < 0.05 for p in C.PARTS),
            "decisive_p": max(m[p]["p_dir"] for p in C.PARTS), "decisive_p_analytic": max(_nz(m[p]["p_dir_analytic"]) for p in C.PARTS),
            "illiquid_reported_not_scored": {p: {"pass": per["illiquid"][p]["p_dir"] < 0.05} for p in C.PARTS}}


# ============================================================================ post hoc descriptives (NOT registered; no verdict)
def posthoc(cr: pl.DataFrame, MB: pl.DataFrame) -> dict:
    """Written after the registered results were seen; descriptive only, labelled post hoc in the report."""
    out = {"note": "post hoc, descriptive; not part of any verdict"}
    for t in (C.MID, C.ILL):
        for p in C.PARTS:
            g = cr.filter((pl.col("tier") == t) & (pl.col("part") == p))
            key = f"{C.TIER_NAME[t]}_{p}"
            # one event per (symbol, trigger second): the worst S of the second
            u = g.with_columns((pl.col("t_trig") // 1000).alias("sec")).group_by("symbol", "sec").agg(pl.col("S").max(), pl.col("dayi").first())
            dd = g.group_by("dayi").agg(pl.len().alias("n"), (pl.col("S") > 60).sum().alias("gt60")).sort("gt60", descending=True)
            tail = g.filter(pl.col("S") > float(np.quantile(g["S"].to_numpy(), C.P99)))
            m = MB.filter((pl.col("tier") == t) & (pl.col("part") == p))
            out[key] = {
                "dedup_symbol_second": {"n": u.height, "p99": C.q_of(u["S"].to_numpy(), C.P99), "p95": C.q_of(u["S"].to_numpy(), 0.95)},
                "top3_days_share_of_gt60": float(dd["gt60"].head(3).sum() / max(int(dd["gt60"].sum()), 1)),
                "top_days_gt60": [{"day": C.iso(int(r["dayi"]) * C.DAY), "n": int(r["n"]), "gt60": int(r["gt60"])} for r in dd.head(5).iter_rows(named=True)],
                "tail_symbols_top": tail.group_by("symbol").len().sort("len", descending=True).head(8).to_dicts(),
                "tail_symbols_n": int(tail["symbol"].n_unique()),
                "markk_coins_all_events_p99": C.q_of(m["S"].to_numpy(), C.P99),
                "markk_coins_cross_p99": C.q_of(m.filter(pl.col("mark_m") >= 0)["S"].to_numpy(), C.P99),
                "markk_coins_no_cross_p99": C.q_of(m.filter(pl.col("mark_m") < 0)["S"].to_numpy(), C.P99),
                "markk_coins_no_cross_n": int((m["mark_m"] < 0).sum()),
                "non_markk_coins_p99": C.q_of(g.join(m.select("symbol", "i", "side", "k", "j"), on=["symbol", "i", "side", "k", "j"], how="anti")["S"].to_numpy(), C.P99),
                "by_k_dedup": {f"k{int(k)}": C.q_of(g.filter(pl.col("k") == k).with_columns((pl.col("t_trig") // 1000).alias("sec"))
                                                     .group_by("symbol", "sec").agg(pl.col("S").max())["S"].to_numpy(), C.P99) for k in (1.0, 2.0, 4.0)},
            }
    return out


def run(only: list[str] | None = None) -> dict:
    pr = C.load("premise.json") if C.exists("premise.json") else {}
    if not pr.get("all_pass"):
        raise RuntimeError("RB-1: D-STOPTAPE-P has not passed (data/research/stoptape/premise.json)")
    todo = only or ["mid_il", "tradfi", "scal", "stopk", "stoplat"]
    if "mark" in todo:                       # its own process (memory): reads events_slim.parquet, writes mark_events.parquet
        MB = D.mark_bracket(pl.read_parquet(C.OUT / "events_slim.parquet"))
        MB.select("symbol", "i", "side", "k", "j", "tier", "part", "dayi", "S", "mark_m", "ub3", "S_up").write_parquet(
            C.guard(C.OUT / "mark_events.parquet"), compression="zstd")
        C.log("mark bracket", MB.height, int((MB["mark_m"] >= 0).sum()))
        return {"done": ["mark"]}
    cr, tf, cnt = D.sample()
    if cnt != pr["counts"]["exclusions"]:
        raise RuntimeError(f"event counts differ from the premise: {cnt}")
    C.log("sample", cnt["final_crypto"], cnt["final_tradfi"])
    if "events" in todo:                     # the slim crypto event file the mark step reads
        cr.select("symbol", "i", "side", "k", "j", "tier", "part", "dayi", "ms_j", "t_trig", "level", "q", "S").write_parquet(
            C.guard(C.OUT / "events_slim.parquet"), compression="zstd")
        return {"done": ["events"]}
    if "mid_il" in todo:
        MB = pl.read_parquet(C.OUT / "mark_events.parquet")
        C.save("res_mid.json", mid(cr, MB))
        C.save("res_il.json", illiquid(cr, MB))
        del MB
    if "posthoc" in todo:
        C.save("res_posthoc.json", posthoc(cr, pl.read_parquet(C.OUT / "mark_events.parquet")))
    if "tradfi" in todo:
        C.save("res_tradfi.json", tradfi(tf))
    if "scal" in todo:
        C.save("res_scal.json", scal(cr))
    if "stopk" in todo:
        C.save("res_stopk.json", stopk(cr))
    if "stoplat" in todo:
        C.save("res_stoplat.json", stoplat(cr))
    return {"done": todo}


if __name__ == "__main__":
    r = run(sys.argv[1:] or None)
    print(json.dumps(r))
