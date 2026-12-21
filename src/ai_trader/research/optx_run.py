"""OPTX statistics and verdicts (registered block OPTX + 2026-12-21 operational clarifications, commit 3c12936).

Weekly P&L = Friday 08:00 -> Friday 08:00, % of the USD 250k cell capital, labelled / segmented by the starting Friday.
std per cell: IS mean > 0 with Holm p < 0.05 (within the hypothesis), HO mean > 0 with t >= 1, DSR >= 0.95 (N = 32), PBO <
0.5 (CPCV over the 14 OPTX books), beats its baseline (point Sharpe, IS and HO), all also at 1.5x costs.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.optx_run run      -> data/research/optx/results.json
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.optx_run sens     -> capital / EW-gate sensitivity (rebuilds ctx)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.optx_run record
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research import optx_core as C
from ai_trader.research import optx_data as D
from ai_trader.research.econ_gate import deflated_sharpe, holm
from ai_trader.research.evaluate import newey_west_t
from ai_trader.research.hffx_eval import cpcv_pbo, walk_forward
from ai_trader.research.trb_core import stat_boot_idx

SEGS = ("llm_in_sample", "clean_holdout")
CAP = 250_000.0
N_DSR = 32
REPS = 2000
BLOCK = 4.0
SEED = 20261221
TFS = ("4h", "1d")
W = D.fridays()
WIDX = {w: i for i, w in enumerate(W)}
SEG = np.array([D.segment(w) for w in W])
YEARS = np.array([w.year for w in W])
CANDIDATES = [f"S1_{c}" for c in D.COINS] + [f"S2_{c}" for c in D.COINS] + [f"S3_{c}" for c in D.COINS] + \
    [f"T4_{c}_{tf}" for c in D.COINS for tf in TFS] + [f"C5_{c}_{tf}" for c in D.COINS for tf in TFS]
HYP = {"H-OPTX-1": [f"S1_{c}" for c in D.COINS], "H-OPTX-2": [f"S2_{c}" for c in D.COINS], "H-OPTX-3": [f"S3_{c}" for c in D.COINS],
       "H-OPTX-4": [f"T4_{c}_{tf}" for c in D.COINS for tf in TFS], "H-OPTX-5": [f"C5_{c}_{tf}" for c in D.COINS for tf in TFS]}


def _f(o):
    if isinstance(o, dict):
        return {str(k): _f(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_f(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, date):
        return str(o)
    return o


# ====================================================================== series
def load() -> dict:
    o = D.OUT
    return {"st": pl.read_parquet(o / "short_trades.parquet"), "sm": pl.read_parquet(o / "short_marks.parquet"),
            "te": pl.read_parquet(o / "trend_equity.parquet"), "pb": pl.read_parquet(o / "perp_bars.parquet"),
            "g": pl.read_parquet(o / "gates.parquet"), "tg": pl.read_parquet(o / "trend_gaps.parquet")}


def day_index() -> list[date]:
    return [W[0] + timedelta(days=k) for k in range((W[-1] - W[0]).days + 8)]


DAYS = day_index()
DIDX = {d: i for i, d in enumerate(DAYS)}


def short_series(d: dict, coin: str, kind: str, cost: str, mask: dict[date, bool] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weekly (len W, NaN = no data) and daily (len DAYS) P&L of a short-vol book; mask[E] False -> stand aside (0)."""
    t = d["st"].filter((pl.col("coin") == coin) & (pl.col("kind") == kind) & (pl.col("status") == "ok") & (pl.col("cost") == cost))
    wk = np.full(len(W), np.nan)
    on = {}
    for E, x in t.select("entry", "net_pct").iter_rows():
        ok = True if mask is None else bool(mask.get(E, False))
        wk[WIDX[E]] = x if ok else 0.0
        on[E] = ok
    if mask is not None:
        for E in W:
            if np.isnan(wk[WIDX[E]]) and mask.get(E) is False:
                wk[WIDX[E]] = 0.0
    dy = np.zeros(len(DAYS))
    m = d["sm"].filter((pl.col("coin") == coin) & (pl.col("kind") == kind) & (pl.col("cost") == cost)).sort("entry", "day")
    m = m.with_columns((pl.col("pct") - pl.col("pct").shift(1, fill_value=0.0).over("entry")).alias("inc"))
    for E, day, inc in m.select("entry", "day", "inc").iter_rows():
        if on.get(E, False) and day in DIDX:
            dy[DIDX[day]] += inc
    return wk, dy


def trend_series(d: dict, book: str, cost: str) -> tuple[np.ndarray, np.ndarray]:
    e = d["te"].filter((pl.col("book") == book) & (pl.col("cost") == cost)).sort("ms")
    eq = {D.day_of(int(t)): v for t, v in e.select("ms", "eq").iter_rows()}
    wk = np.full(len(W), np.nan)
    for i, E in enumerate(W):
        a, b = eq.get(E), eq.get(E + timedelta(days=7))
        if a is not None and b is not None:
            wk[i] = b - a
    dy = np.zeros(len(DAYS))
    prev = None
    for day in DAYS:
        v = eq.get(day)
        if v is not None and prev is not None:
            dy[DIDX[day]] = v - prev
        if v is not None:
            prev = v
    return wk, dy


def perp_series(d: dict, book: str, cost: str) -> tuple[np.ndarray, np.ndarray]:
    p = d["pb"].filter((pl.col("book") == book) & (pl.col("cost") == cost)).sort("ms")
    ms = p["ms"].to_numpy()
    v = p["pnl"].to_numpy()
    wk = np.full(len(W), np.nan)
    first = ms.min() if len(ms) else 0
    for i, E in enumerate(W):
        t0 = D.ms_of(E)
        if t0 < first:
            continue
        sel = (ms >= t0) & (ms < t0 + 7 * D.DAY_MS)
        wk[i] = v[sel].sum()
    dy = np.zeros(len(DAYS))
    day = np.array([D.day_of(int(t - 8 * D.H_MS)) + timedelta(days=1) for t in ms])     # (08:00 d-1, 08:00 d] -> d
    for dd, x in zip(day, v, strict=True):
        if dd in DIDX:
            dy[DIDX[dd]] += x
    return wk, dy


def gates(d: dict, coin: str) -> dict:
    g = d["g"].filter(pl.col("coin") == coin)
    out = {"s2": {}, **{f"z_{tf}": {} for tf in TFS}, **{f"ew_{tf}": {} for tf in TFS}}
    for r in g.iter_rows(named=True):
        cell_ok = r["cell"] not in ("R7", "R8")
        rv_ok = True if r["rv_ok"] is None else bool(r["rv_ok"])
        out["s2"][r["entry"]] = cell_ok and rv_ok
        for tf in TFS:
            z, ew = r[f"z_{tf}"], r[f"ew_{tf}"]
            out[f"z_{tf}"][r["entry"]] = bool(z is not None and np.isfinite(z) and abs(z) < 0.5)
            out[f"ew_{tf}"][r["entry"]] = bool(ew is not None and np.isfinite(ew) and abs(ew) < 0.5)
    return out


def all_series(d: dict, cost: str) -> dict:
    S = {}
    for coin in D.COINS:
        g = gates(d, coin)
        S[f"S1_{coin}"] = short_series(d, coin, "straddle", cost)
        S[f"S2_{coin}"] = short_series(d, coin, "straddle", cost, g["s2"])
        S[f"S3_{coin}"] = short_series(d, coin, "strangle", cost)
        tcost = "base" if cost == "maker" else cost          # the maker sensitivity only changes the perp hedge of short books
        for tf in TFS:
            t4 = trend_series(d, f"T4_{coin}_{tf}", tcost)
            g4 = trend_series(d, f"G4_{coin}_{tf}", tcost)
            S[f"T4_{coin}_{tf}"] = t4
            S[f"G4_{coin}_{tf}"] = g4
            s1m = short_series(d, coin, "straddle", cost, g[f"z_{tf}"])
            S[f"S1z_{coin}_{tf}"] = s1m
            live = np.isfinite(g4[0])
            S[f"C5_{coin}_{tf}"] = (np.where(live, np.nan_to_num(s1m[0]) + g4[0], np.nan), s1m[1] + g4[1])
            p_cost = "x15" if cost == "x15" else "base"
            S[f"P4raw_{coin}_{tf}"] = perp_series(d, f"P4_{coin}_{tf}", p_cost)
    return S


def vol_match(S: dict, Sbase: dict | None = None) -> None:
    """Perp book scaled so its IS weekly sd equals the options book's IS weekly sd (one scalar per cell; the base-cost
    scalar is reused at 1.5x so the cost change is not rescaled away)."""
    for k in [x for x in S if x.startswith("P4raw_")]:
        cell = k.replace("P4raw_", "")
        src = Sbase if Sbase is not None else S
        a, b = src[f"T4_{cell}"][0], src[f"P4raw_{cell}"][0]
        m = (SEG == "llm_in_sample") & np.isfinite(a) & np.isfinite(b)
        sc = float(np.std(a[m], ddof=1) / np.std(b[m], ddof=1))
        S[f"P4_{cell}"] = (S[k][0] * sc, S[k][1] * sc)
        S[f"_scale_{cell}"] = sc


# ====================================================================== statistics
def seg_stats(wk: np.ndarray, dy: np.ndarray, seg: str) -> dict:
    m = (SEG == seg) & np.isfinite(wk)
    x = wk[m]
    if len(x) < 3:
        return {"n": int(len(x))}
    mu, t, n = newey_west_t(x)
    dm = np.array([(d < D.CUT) == (seg == "llm_in_sample") for d in DAYS])
    eqd = np.cumsum(dy[dm])
    mdd, _, rec = C.max_drawdown(eqd)
    return {"n": n, "mean": mu, "t": t, "p": C.p_one(t), "p_neg": C.p_one(-t) if np.isfinite(t) else float("nan"),
            "sharpe": C.sharpe_w(x), "sd": float(np.std(x, ddof=1)), "cvar95": C.cvar(x, 0.95), "cvar99": C.cvar(x, 0.99),
            "worst": float(x.min()), "worst_week": str(np.array(W)[m][int(np.argmin(x))]), "best": float(x.max()),
            "hit": float((x > 0).mean()), "sum": float(x.sum()), "mdd": mdd, "recover_days": rec, "skew": float(((x - x.mean()) ** 3).mean() / x.std() ** 3)}


def per_year(wk: np.ndarray) -> dict:
    out = {}
    for y in range(2020, 2027):
        m = (YEARS == y) & np.isfinite(wk)
        x = wk[m]
        out[y] = {"n": int(len(x)), "mean": float(x.mean()) if len(x) else None, "sharpe": C.sharpe_w(x) if len(x) > 2 else None,
                  "worst": float(x.min()) if len(x) else None, "sum": float(x.sum()) if len(x) else None}
    return out


def boot_diff(a: np.ndarray, b: np.ndarray, seg: str, fn, reps: int = REPS, seed: int = SEED) -> dict:
    """Paired stationary bootstrap of fn(a) - fn(b) on the segment's common weeks; p = share of reps with diff <= 0."""
    m = (SEG == seg) & np.isfinite(a) & np.isfinite(b)
    x, y = a[m], b[m]
    if len(x) < 10:
        return {"n": int(len(x))}
    pt = fn(x) - fn(y)
    rng = np.random.default_rng(seed)
    ds = np.empty(reps)
    for r in range(reps):
        i = stat_boot_idx(len(x), BLOCK, rng)
        ds[r] = fn(x[i]) - fn(y[i])
    ds = ds[np.isfinite(ds)]
    return {"n": int(len(x)), "diff": float(pt), "p_le0": float((ds <= 0).mean()), "p_ge0": float((ds >= 0).mean()),
            "ci": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))], "reps": int(len(ds)), "_draws": ds}


def mdd_w(x: np.ndarray) -> float:
    return abs(C.max_drawdown(np.cumsum(x))[0])


def sr_w(x: np.ndarray) -> float:
    return C.sharpe_w(x)


def cv95(x: np.ndarray) -> float:
    return C.cvar(x, 0.95)


def family(S: dict) -> dict:
    """DSR inputs, PBO and walk-forward over the 14 candidate books (IS weekly, common weeks)."""
    M = np.column_stack([S[k][0] for k in CANDIDATES])
    m = (SEG == "llm_in_sample") & np.all(np.isfinite(M), axis=1)
    Mi = M[m]
    srs = np.array([np.mean(Mi[:, j]) / np.std(Mi[:, j], ddof=1) for j in range(Mi.shape[1]) if np.std(Mi[:, j], ddof=1) > 0])
    pb = cpcv_pbo(Mi, groups=10, k=2, embargo=1)
    sel, picks = walk_forward(Mi, k=5, embargo=1)
    oos = np.array([Mi[i, sel[i]] for i in range(len(sel)) if sel[i] >= 0])
    return {"var_sr": float(np.var(srs, ddof=1)), "pbo": pb["pbo"], "pbo_splits": pb["splits"], "common_is_weeks": int(m.sum()),
            "first_common_week": str(np.array(W)[m][0]) if m.any() else None, "wf_oos_sharpe": C.sharpe_w(oos), "wf_oos_weeks": int(len(oos)),
            "wf_picks": [CANDIDATES[j] for j in picks]}


def cell_stats(S: dict, fam: dict) -> dict:
    out = {}
    for k in [*CANDIDATES, *[f"P4_{c}_{tf}" for c in D.COINS for tf in TFS], *[f"G4_{c}_{tf}" for c in D.COINS for tf in TFS],
              *[f"S1z_{c}_{tf}" for c in D.COINS for tf in TFS]]:
        wk, dy = S[k]
        r = {seg: seg_stats(wk, dy, seg) for seg in SEGS}
        r["per_year"] = per_year(wk)
        m = (SEG == "llm_in_sample") & np.isfinite(wk)
        if m.sum() >= 20:
            r["dsr"] = deflated_sharpe(wk[m], N_DSR, fam["var_sr"], periods=52)
        out[k] = r
    return out


def baselines(cell: str) -> list[str]:
    if cell.startswith("S1_"):
        return []
    if cell.startswith(("S2_", "S3_")):
        return ["S1_" + cell.split("_")[1]]
    if cell.startswith("T4_"):
        return ["P4_" + cell[3:]]
    if cell.startswith("C5_"):
        c, tf = cell.split("_")[1:]
        return [f"S1_{c}", f"T4_{c}_{tf}"]
    return []


def std_checks(cell: str, st: dict, holm_is: dict, fam: dict, hyp: str) -> dict:
    s = st[cell]
    i, h = s["llm_in_sample"], s["clean_holdout"]
    c = {"is_mean_pos_holm": bool(i.get("mean", -1) > 0 and holm_is.get(cell, 1) < 0.05),
         "dsr": bool(s.get("dsr", {}).get("dsr", 0) >= 0.95), "pbo": bool(np.isfinite(fam["pbo"]) and fam["pbo"] < 0.5),
         "ho_mean_pos_t1": bool(h.get("mean", -1) > 0 and h.get("t", 0) >= 1)}
    b_is, b_ho = True, True
    for b in baselines(cell):
        b_is &= bool((i.get("sharpe") or -9) > (st[b]["llm_in_sample"].get("sharpe") or -9))
        b_ho &= bool((h.get("sharpe") or -9) > (st[b]["clean_holdout"].get("sharpe") or -9))
    if not baselines(cell):
        b_is, b_ho = bool((i.get("sharpe") or -9) > 0), bool((h.get("sharpe") or -9) > 0)
    c["beats_is"], c["beats_ho"] = b_is, b_ho
    if hyp == "H-OPTX-1":
        c["ho_p05"] = bool(h.get("p", 1) < 0.05)
    c["is_part"] = c["is_mean_pos_holm"] and c["dsr"] and c["pbo"] and c["beats_is"]
    c["ho_part"] = c["ho_mean_pos_t1"] and c["beats_ho"] and c.get("ho_p05", True)
    return c


def run_variant(cost: str, Sbase: dict | None = None) -> dict:
    d = load()
    S = all_series(d, cost)
    vol_match(S, Sbase)
    fam = family(S)
    st = cell_stats(S, fam)
    res = {"family": fam, "cells": st, "scales": {k: v for k, v in S.items() if k.startswith("_scale_")}}
    res["holm_is"] = {h: holm({c: st[c]["llm_in_sample"].get("p", np.nan) for c in cs}) for h, cs in HYP.items()}
    res["holm_is_neg"] = {h: holm({c: st[c]["llm_in_sample"].get("p_neg", np.nan) for c in cs}) for h, cs in HYP.items()}
    res["checks"] = {h: {c: std_checks(c, st, res["holm_is"][h], fam, h) for c in cs} for h, cs in HYP.items()}
    return {"res": res, "S": S}


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != "_draws"}
    return o


def comparisons(S: dict) -> dict:
    out = {}
    for c in D.COINS:
        for k, base in ((f"S2_{c}", f"S1_{c}"), (f"S3_{c}", f"S1_{c}")):
            out[f"{k}_vs_{base}"] = {seg: {"sharpe": strip(boot_diff(S[k][0], S[base][0], seg, sr_w)),
                                           "cvar95": strip(boot_diff(S[k][0], S[base][0], seg, cv95)),
                                           "worst": strip(boot_diff(S[k][0], S[base][0], seg, np.min))} for seg in SEGS}
        for tf in TFS:
            t4, p4, c5 = f"T4_{c}_{tf}", f"P4_{c}_{tf}", f"C5_{c}_{tf}"
            r = {}
            for seg in SEGS:
                sr = boot_diff(S[t4][0], S[p4][0], seg, sr_w)
                md = boot_diff(S[p4][0], S[t4][0], seg, mdd_w)          # > 0 when the options MDD is smaller
                ni = float((sr["_draws"] <= -0.1).mean()) if "_draws" in sr else float("nan")
                r[seg] = {"sharpe": strip(sr), "mdd_perp_minus_opt": strip(md), "p_sharpe_inferior_0.1": ni,
                          "claim": bool(md.get("diff", -1) > 0 and md.get("p_le0", 1) < 0.05 and ni < 0.05)}
            out[f"{t4}_vs_{p4}"] = r
            out[f"{c5}_vs_components"] = {seg: {f"vs_S1": strip(boot_diff(S[c5][0], S[f"S1_{c}"][0], seg, sr_w)),
                                                f"vs_T4": strip(boot_diff(S[c5][0], S[t4][0], seg, sr_w))} for seg in SEGS}
    return out


# ====================================================================== verdicts
def verdict_std(h: str, chk: dict, chk15: dict, st: dict, holm_neg: dict) -> tuple[str, str, dict]:
    cells = HYP[h]
    passes_is = {c: chk[c]["is_part"] and chk15[c]["is_part"] for c in cells}
    passes_ho = {c: chk[c]["ho_part"] and chk15[c]["ho_part"] for c in cells}

    def group_ok(p):
        if h in ("H-OPTX-1", "H-OPTX-2", "H-OPTX-3"):
            return all(p[c] for c in cells)
        return any(all(p[f"{x[:2]}_{coin}_{tf}"] for coin in D.COINS) for tf in TFS for x in [cells[0]])

    is_sup = group_ok(passes_is)
    both = {c: passes_is[c] and passes_ho[c] for c in cells}
    ho_sup = is_sup and group_ok(both)
    neg_is = all((st[c]["llm_in_sample"].get("mean") or 0) <= 0 for c in cells) and any(holm_neg[c] < 0.05 for c in cells)
    ho_t = {c: st[c]["clean_holdout"].get("t") for c in cells}
    neg_ho = all((st[c]["clean_holdout"].get("mean") or 0) <= 0 for c in cells) and any((C.p_one(-t) if t is not None and np.isfinite(t) else 1) < 0.05 for t in ho_t.values())
    v_is = "supports" if is_sup else ("contradicts" if neg_is else "inconclusive")
    v_ho = "supports" if ho_sup else ("contradicts" if neg_ho else "inconclusive")
    return v_is, v_ho, {"passes_is": passes_is, "passes_ho": passes_ho}


def verdict_h2(cmp_: dict, st: dict) -> tuple[str, str, dict]:
    per = {}
    for c in D.COINS:
        r = cmp_[f"S2_{c}_vs_S1_{c}"]
        i, h = r["llm_in_sample"], r["clean_holdout"]
        per[c] = {"is_ok": bool(i["sharpe"].get("diff", -1) > 0 and i["sharpe"].get("p_le0", 1) < 0.05 and i["cvar95"].get("diff", -1) >= 0),
                  "is_worse": bool(i["sharpe"].get("diff", 1) < 0 and i["sharpe"].get("p_ge0", 1) < 0.05),
                  "ho_ok": bool(h["sharpe"].get("diff", -1) > 0 and h["sharpe"].get("p_le0", 1) < 0.05),
                  "ho_sign": bool(h["sharpe"].get("diff", -1) > 0),
                  "ho_worse": bool(h["sharpe"].get("diff", 1) < 0 and h["sharpe"].get("p_ge0", 1) < 0.05)}
    is_sup = all(per[c]["is_ok"] for c in D.COINS)
    v_is = "supports" if is_sup else ("contradicts" if all(cmp_[f"S2_{c}_vs_S1_{c}"]["llm_in_sample"]["sharpe"].get("diff", 1) <= 0 for c in D.COINS)
                                      and any(per[c]["is_worse"] for c in D.COINS) else "inconclusive")
    v_ho = "supports" if is_sup and all(per[c]["ho_ok"] for c in D.COINS) else (
        "contradicts" if all(cmp_[f"S2_{c}_vs_S1_{c}"]["clean_holdout"]["sharpe"].get("diff", 1) <= 0 for c in D.COINS) and any(per[c]["ho_worse"] for c in D.COINS)
        else "inconclusive")
    return v_is, v_ho, per


def verdict_h5(std_is: str, std_ho: str, chk_pass: dict, cmp_: dict) -> tuple[str, str, dict]:
    per = {}
    for c in D.COINS:
        for tf in TFS:
            r = cmp_[f"C5_{c}_{tf}_vs_components"]
            ok_is = all(r["llm_in_sample"][k].get("diff", -1) > 0 and r["llm_in_sample"][k].get("p_le0", 1) < 0.05 for k in ("vs_S1", "vs_T4"))
            ok_ho = all(r["clean_holdout"][k].get("diff", -1) > 0 and r["clean_holdout"][k].get("p_le0", 1) < 0.05 for k in ("vs_S1", "vs_T4"))
            per[f"C5_{c}_{tf}"] = {"diff_is_ok": bool(ok_is), "diff_ho_ok": bool(ok_ho),
                                   "std_is": chk_pass["passes_is"][f"C5_{c}_{tf}"], "std_ho": chk_pass["passes_ho"][f"C5_{c}_{tf}"]}
    is_sup = any(all(per[f"C5_{c}_{tf}"]["diff_is_ok"] and per[f"C5_{c}_{tf}"]["std_is"] for c in D.COINS) for tf in TFS)
    ho_sup = is_sup and any(all(per[f"C5_{c}_{tf}"]["diff_is_ok"] and per[f"C5_{c}_{tf}"]["std_is"] and per[f"C5_{c}_{tf}"]["diff_ho_ok"]
                                and per[f"C5_{c}_{tf}"]["std_ho"] for c in D.COINS) for tf in TFS)
    v_is = "supports" if is_sup else ("contradicts" if std_is == "contradicts" else "inconclusive")
    v_ho = "supports" if ho_sup else ("contradicts" if std_ho == "contradicts" else "inconclusive")
    return v_is, v_ho, per


def reporting(d: dict) -> dict:
    """Margin, gap stress, capacity, price sources and capital sensitivity (information, never a filter)."""
    st = d["st"].filter((pl.col("status") == "ok") & (pl.col("cost") == "base"))
    out = {}
    for coin in D.COINS:
        for kind, b in (("straddle", "S1"), ("strangle", "S3")):
            t = st.filter((pl.col("coin") == coin) & (pl.col("kind") == kind))
            r = {"n": t.height, "im_peak_pct": float(t["im_peak"].max() / CAP * 100), "im_mean_pct": float(t["im_mean"].mean() / CAP * 100),
                 "im_peak_week": str(t.sort("im_peak")["entry"][-1]),
                 "src": t.group_by("src").len().to_dicts(), "mean_q": float(t["q"].mean()),
                 "mean_premium_pct": float((t["prem_usd"] / CAP * 100).mean()), "mean_fee_pct": float((t["fee_usd"] / CAP * 100).mean()),
                 "mean_halfspread_pct": float((t["half_usd"] * t["q"] / CAP * 100).mean()),
                 "mean_hedge_cost_pct": float((t["hedge_cost"] / CAP * 100).mean()), "mean_funding_paid_pct": float((t["funding"] / CAP * 100).mean()),
                 "mean_deliv_pct": float((t["deliv_usd"] / CAP * 100).mean())}
            for g in [c for c in t.columns if c.startswith("gap")]:
                r[g] = {"mean": float(t[g].mean()), "worst": float(t[g].min()), "last": float(t.sort("entry")[g][-1])}
            for cap in (100_000, 1_000_000):
                x = (t["net_pct"] * t[f"q_{cap}"] / t["q"] * (CAP / cap)).to_numpy()
                seg = t["segment"].to_numpy()
                r[f"cap_{cap}"] = {s: {"mean": float(x[seg == s].mean()), "sharpe": C.sharpe_w(x[seg == s]),
                                       "zero_size_weeks": int((t[f"q_{cap}"].to_numpy()[seg == s] == 0).sum())} for s in SEGS}
            if coin == "BTC" and "vol_C" in t.columns:
                v = np.minimum(t["vol_C"].to_numpy(), t["vol_P"].to_numpy())
                capu = v * t["S0"].to_numpy()
                r["capacity_usd_median"] = float(np.nanmedian(capu))
                r["capacity_usd_p25"] = float(np.nanpercentile(capu, 25))
                r["capacity_by_year"] = {int(y): float(np.nanmedian(capu[t["year"].to_numpy() == y])) for y in range(2020, 2027)}
                r["capacity_note"] = "linear impact cost(q) = half x (1 + q / V): per-leg option execution cost doubles at q = V (entry-day traded amount)"
            out[f"{b}_{coin}"] = r
    tg = d["tg"].filter(pl.col("cost") == "base")
    for bk in tg["book"].unique().to_list():
        t = tg.filter(pl.col("book") == bk)
        out[f"gap_{bk}"] = {g: {"mean": float(t[g].mean()), "worst": float(t[g].min())} for g in t.columns if g.startswith("gap")}
    return out


def run() -> dict:
    base = run_variant("base")
    x15 = run_variant("x15", base["S"])
    mk = run_variant("maker")
    rb, r15 = base["res"], x15["res"]
    cmp_ = comparisons(base["S"])
    cmp15 = comparisons(x15["S"])
    ver = {}
    for h in HYP:
        v_is, v_ho, det = verdict_std(h, rb["checks"][h], r15["checks"][h], rb["cells"], rb["holm_is_neg"][h])
        ver[h] = {"std_is": v_is, "std_ho": v_ho, **det}
    v2 = verdict_h2(cmp_, rb["cells"])
    ver["H-OPTX-2"].update({"verdict_is": v2[0], "verdict_ho": v2[1], "per_coin": v2[2]})
    for h in ("H-OPTX-1", "H-OPTX-3", "H-OPTX-4"):
        ver[h].update({"verdict_is": ver[h]["std_is"], "verdict_ho": ver[h]["std_ho"]})
    v5 = verdict_h5(ver["H-OPTX-5"]["std_is"], ver["H-OPTX-5"]["std_ho"], ver["H-OPTX-5"], cmp_)
    ver["H-OPTX-5"].update({"verdict_is": v5[0], "verdict_ho": v5[1], "per_cell": v5[2]})
    ver["H-OPTX-4"]["convex_claim"] = {k: {s: v[s]["claim"] for s in SEGS} for k, v in cmp_.items() if k.startswith("T4_")}
    d = load()
    res = {"base": rb, "x15": r15, "maker": {"cells": {k: {s: mk["res"]["cells"][k][s] for s in SEGS} for k in CANDIDATES}},
           "comparisons": cmp_, "comparisons_x15": cmp15, "verdicts": ver, "reporting": reporting(d),
           "weeks": {"first": str(W[0]), "last": str(W[-1]), "is": int((SEG == "llm_in_sample").sum()), "ho": int((SEG == "clean_holdout").sum())}}
    (D.OUT / "results.json").write_text(json.dumps(_f(res), indent=1))
    wk = pl.DataFrame({"week": W, "segment": SEG, **{k: v[0] for k, v in base["S"].items() if not k.startswith(("_", "P4raw"))}})
    wk.write_parquet(D.OUT / "weekly.parquet")
    return res


# ====================================================================== sensitivity (rebuilds per-coin context)
def sens() -> dict:
    from ai_trader.research import optx_build as B

    L = D.lake()
    beta = B.half_beta()
    out = {}
    d = load()
    for coin in D.COINS:
        ctx = B.Ctx(coin, L, beta)
        for tf in TFS:
            for cap in (100_000.0, 1_000_000.0):
                b = B.trend_book(ctx, tf, 1.0, False, cap)
                eq = {D.day_of(int(t)): v for t, v in b["eq"]}
                wk = np.array([eq[E + timedelta(days=7)] - eq[E] if (E in eq and E + timedelta(days=7) in eq) else np.nan for E in W])
                out[f"T4_{coin}_{tf}_cap{int(cap)}"] = {s: {"mean": float(np.nanmean(wk[SEG == s])), "sharpe": C.sharpe_w(wk[SEG == s])} for s in SEGS}
            b = B.trend_book(ctx, tf, 1.0, "ew")
            eq = {D.day_of(int(t)): v for t, v in b["eq"]}
            g4 = np.array([eq[E + timedelta(days=7)] - eq[E] if (E in eq and E + timedelta(days=7) in eq) else np.nan for E in W])
            s1m, _ = short_series(d, coin, "straddle", "base", gates(d, coin)[f"ew_{tf}"])
            c5 = np.where(np.isfinite(g4), np.nan_to_num(s1m) + g4, np.nan)
            out[f"C5ew_{coin}_{tf}"] = {s: {"mean": float(np.nanmean(c5[SEG == s])), "sharpe": C.sharpe_w(c5[SEG == s]),
                                            "t": newey_west_t(c5[(SEG == s) & np.isfinite(c5)])[1], "n_option_trades": len(b["trades"])} for s in SEGS}
        del ctx
    (D.OUT / "sens.json").write_text(json.dumps(_f(out), indent=1))
    return out


# ====================================================================== record
def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    r = json.loads((D.OUT / "results.json").read_text())
    rb, r15, ver = r["base"], r["x15"], r["verdicts"]
    data = "data/research/optx (short_trades, short_marks, trend_equity, perp_bars, gates, weekly, results.json); research/reports/optx_2026-12-21.md"
    for h, cells in HYP.items():
        for seg, key in (("llm_in_sample", "verdict_is"), ("clean_holdout", "verdict_ho")):
            m = {"cells": {c: {**{k: rb["cells"][c][seg].get(k) for k in ("n", "mean", "t", "p", "sharpe", "cvar95", "cvar99", "worst", "mdd")},
                               "holm_is": rb["holm_is"][h].get(c), "dsr": (rb["cells"][c].get("dsr") or {}).get("dsr"),
                               "mean_x15": r15["cells"][c][seg].get("mean"), "t_x15": r15["cells"][c][seg].get("t"),
                               "checks": rb["checks"][h][c], "checks_x15": r15["checks"][h][c]} for c in cells},
                 "pbo": rb["family"]["pbo"], "dsr_N": N_DSR, "std_verdict": ver[h]["std_is" if seg == "llm_in_sample" else "std_ho"],
                 "units": "weekly net P&L, % of USD 250k cell capital"}
            if h == "H-OPTX-2":
                m["per_coin"] = ver[h]["per_coin"]
                m["comparison"] = {c: r["comparisons"][f"S2_{c}_vs_S1_{c}"][seg] for c in D.COINS}
            if h == "H-OPTX-3":
                m["comparison"] = {c: r["comparisons"][f"S3_{c}_vs_S1_{c}"][seg] for c in D.COINS}
            if h == "H-OPTX-4":
                m["convex_claim"] = {k: v[seg] for k, v in ver[h]["convex_claim"].items()}
                m["vs_perp"] = {k: r["comparisons"][k][seg] for k in r["comparisons"] if k.startswith("T4_")}
            if h == "H-OPTX-5":
                m["per_cell"] = ver[h]["per_cell"]
            rec(h, seg, ver[h][key], m, note="registered 3c12936; std + hypothesis rule per the 2026-12-21 operational clarifications", data=data)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "run"
    if cmd == "run":
        r = run()
        print(json.dumps(_f({h: {k: v[k] for k in ("verdict_is", "verdict_ho")} for h, v in r["verdicts"].items()})))
    elif cmd == "sens":
        print(json.dumps(_f(sens()))[:3000])
    elif cmd == "record":
        record()
    return 0


if __name__ == "__main__":
    sys.exit(main())
