"""VOLX statistics: H-VOLX-1 (forecast-implied spread vs realised VRP), H-VOLX-2 (two-sided delta-hedged straddles, std
rule on the IS-selected variant), H-VOLX-3 (short-branch tail risk and the live-limit check); the daily P&L stream of the
selected variant. Research / paper only: options are not authorised live.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.volx_run run       (writes data/research/volx/results.json,
                                                                                  stream.parquet)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.volx_run record    (records the registered verdicts)
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research import volx_core as C
from ai_trader.research import volx_data as D
from ai_trader.research.econ_gate import deflated_sharpe, holm
from ai_trader.research.evaluate import newey_west_t
from ai_trader.research.hffx_eval import cpcv_pbo, walk_forward

CS = (0.02, 0.04, 0.06)
HEDGES = ("4h", "24h")
SEGS = ("llm_in_sample", "clean_holdout")
N_NOMINAL = 24
MIN_IS_TRADES = 20
MIN_SIZE = {"BTC": 0.1, "ETH": 1.0}
SEED = 20261220


def p_one(t: float) -> float:
    from statistics import NormalDist

    return float(1 - NormalDist().cdf(t)) if np.isfinite(t) else float("nan")


def nw_lag(n: int) -> int:
    return int(math.floor(4 * (n / 100) ** (2 / 9)))


def ols_nw(y: np.ndarray, X: np.ndarray) -> dict:
    """OLS with Newey-West (Bartlett, automatic lag) standard errors."""
    n, k = X.shape
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    lag = nw_lag(n)
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for j in range(1, lag + 1):
        G = Xe[j:].T @ Xe[:-j]
        S += (1 - j / (lag + 1)) * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X)
    V = XtXi @ S @ XtXi
    se = np.sqrt(np.maximum(np.diag(V), 0))
    return {"beta": b, "se": se, "t": b / np.where(se > 0, se, np.nan), "n": n, "lag": lag, "r2": float(1 - e.var() / y.var())}


def load() -> pl.DataFrame:
    return pl.read_parquet(D.OUT / "trades.parquet")


# ====================================================================== H-VOLX-1
def h1_cell(q: pl.DataFrame) -> dict:
    """q: one row per entry (one hedge), sorted by entry."""
    q = q.sort("entry").with_columns((pl.col("iv") - pl.col("rvreal")).alias("vrp"), (pl.col("iv") - pl.col("rvhat")).alias("spread"))
    out = {}
    for seg in SEGS:
        s = q.filter(pl.col("segment") == seg)
        if s.height < 10:
            out[seg] = {"n": s.height}
            continue
        y = s["vrp"].to_numpy()
        r = ols_nw(y, np.column_stack([np.ones(s.height), s["spread"].to_numpy()]))
        rb = ols_nw(y, np.column_stack([np.ones(s.height), s["iv"].to_numpy()]))
        out[seg] = {"n": s.height, "a": float(r["beta"][0]), "b": float(r["beta"][1]), "b_t": float(r["t"][1]), "b_p": p_one(float(r["t"][1])),
                    "r2_A": r["r2"], "r2_B_iv": rb["r2"], "b_iv": float(rb["beta"][1]), "lag": r["lag"],
                    "mean_vrp": float(y.mean()), "mean_spread": float(s["spread"].mean()), "mean_iv": float(s["iv"].mean()),
                    "mean_rvhat": float(s["rvhat"].mean()), "mean_rvreal": float(s["rvreal"].mean()),
                    "share_rvhat_gt_iv": float((s["rvhat"] > s["iv"]).mean())}
    # expanding monthly OOS: train on trades already expired at the month start, predict that month's entries
    ent = q["entry"].to_list()
    exp_ = q["expiry"].to_list()
    y = q["vrp"].to_numpy()
    XA = np.column_stack([np.ones(q.height), q["spread"].to_numpy()])
    XB = np.column_stack([np.ones(q.height), q["iv"].to_numpy()])
    first = ent[0] + timedelta(days=365)
    m = date(first.year, first.month, 1)
    if m < first:
        m = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    eA = np.full(q.height, np.nan)
    eB = np.full(q.height, np.nan)
    ent_a = np.array(ent, dtype="datetime64[D]")
    exp_a = np.array(exp_, dtype="datetime64[D]")
    last = ent[-1]
    while m <= last:
        m1 = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
        tr = exp_a <= np.datetime64(m)
        te = (ent_a >= np.datetime64(m)) & (ent_a < np.datetime64(m1))
        if tr.sum() >= 20 and te.any():
            bA, *_ = np.linalg.lstsq(XA[tr], y[tr], rcond=None)
            bB, *_ = np.linalg.lstsq(XB[tr], y[tr], rcond=None)
            eA[te] = y[te] - XA[te] @ bA
            eB[te] = y[te] - XB[te] @ bB
        m = m1
    seg_a = q["segment"].to_numpy()
    for seg in SEGS:
        k = (seg_a == seg) & np.isfinite(eA)
        if k.sum() < 10:
            out.setdefault(seg, {})["oos_n"] = int(k.sum())
            continue
        d = eB[k] ** 2 - eA[k] ** 2
        mu, t, n = newey_west_t(d)
        out[seg].update({"oos_n": int(k.sum()), "oos_gain": float(1 - (eA[k] ** 2).sum() / (eB[k] ** 2).sum()),
                         "dm_t": t, "dm_p": p_one(t)})
    return out


def h1(t: pl.DataFrame) -> dict:
    cells = {}
    for coin, tenor in D.CELLS:
        q = t.filter((pl.col("coin") == coin) & (pl.col("tenor") == tenor) & (pl.col("src_set") == "main") & (pl.col("hedge") == "4h"))
        cells[f"{coin}_{tenor}"] = h1_cell(q)
    q = t.filter((pl.col("coin") == "BTC") & (pl.col("tenor") == "7d") & (pl.col("src_set") == "svi_sens") & (pl.col("hedge") == "4h"))
    sens = h1_cell(q) if q.height else {}
    res = {"cells": cells, "btc7d_svi_sensitivity": sens}
    for seg in SEGS:
        p = {c: max(v[seg].get("b_p", np.nan), v[seg].get("dm_p", np.nan)) for c, v in cells.items() if "b" in v.get(seg, {})}
        res[f"holm_{seg}"] = holm(p)
    hi = res["holm_llm_in_sample"]
    passing = [c for c, v in cells.items() if "b" in v["llm_in_sample"] and v["llm_in_sample"]["b"] > 0
               and v["llm_in_sample"].get("oos_gain", -1) > 0 and hi.get(c, 1) < 0.05]
    neg = [c for c, v in cells.items() if "b" in v["llm_in_sample"] and v["llm_in_sample"]["b"] <= 0]
    n_cells = len(cells)
    is_v = "supports" if len(passing) * 2 >= n_cells + 1 else ("contradicts" if len(neg) * 2 >= n_cells + 1 else "inconclusive")
    # holdout (D7a): IS must support; passing cells keep b > 0 and gain > 0 and the one-sided cell test passes at 5 %
    ho = {c: cells[c]["clean_holdout"] for c in cells}
    signs = all(ho[c].get("b", -1) > 0 and ho[c].get("oos_gain", -1) > 0 for c in passing) if passing else False
    test = all(max(ho[c].get("b_p", 1), ho[c].get("dm_p", 1)) < 0.05 for c in passing) if passing else False
    neg_ho = [c for c in cells if ho[c].get("b", 1) <= 0]
    if is_v == "supports" and signs and test:
        ho_v = "supports"
    elif len(neg_ho) * 2 >= n_cells + 1:
        ho_v = "contradicts"
    else:
        ho_v = "inconclusive"
    res.update({"passing_is": passing, "neg_is": neg, "verdict_is": is_v, "verdict_ho": ho_v, "ho_signs_agree": signs,
                "ho_signs_only_reading": ("supports" if is_v == "supports" and signs else ho_v), "neg_ho": neg_ho})
    return res


# ====================================================================== H-VOLX-2
def apply_signal(q: pl.DataFrame, c: float) -> pl.DataFrame:
    s = q.with_columns(pl.when(pl.col("rvhat") > pl.col("iv") + c).then(1).when(pl.col("rvhat") < pl.col("iv") - c).then(-1)
                       .otherwise(0).alias("side"))
    s = s.filter(pl.col("side") != 0)
    return s.with_columns(pl.when(pl.col("side") == 1).then(pl.col("long_pct")).otherwise(pl.col("short_pct")).alias("net_pct"))


def week_of(d: date) -> date:
    return d - timedelta(days=d.weekday())


def variants(t: pl.DataFrame) -> list[dict]:
    out = []
    for coin, tenor in D.CELLS:
        for hedge in HEDGES:
            q = t.filter((pl.col("coin") == coin) & (pl.col("tenor") == tenor) & (pl.col("src_set") == "main") & (pl.col("hedge") == hedge))
            for c in CS:
                out.append({"name": f"{coin}_{tenor}_{hedge}_c{int(c * 100)}", "coin": coin, "tenor": tenor, "hedge": hedge, "c": c,
                            "base": q, "trades": apply_signal(q, c)})
    return out


def weekly_matrix(vs: list[dict], seg: str) -> tuple[list[date], np.ndarray]:
    """Weekly P&L (sum of net % of the trades entered in the week, 0 if none) on the common calendar of the segment."""
    lo = min(v["base"].filter(pl.col("segment") == seg)["entry"].min() for v in vs)
    hi = max(v["base"].filter(pl.col("segment") == seg)["entry"].max() for v in vs)
    weeks = []
    w = week_of(lo)
    while w <= hi:
        weeks.append(w)
        w += timedelta(days=7)
    widx = {w: i for i, w in enumerate(weeks)}
    M = np.zeros((len(weeks), len(vs)))
    for j, v in enumerate(vs):
        s = v["trades"].filter(pl.col("segment") == seg)
        for e, x in s.select("entry", "net_pct").iter_rows():
            M[widx[week_of(e)], j] += x
    return weeks, M


def sharpe_w(x: np.ndarray) -> float:
    sd = np.std(x, ddof=1)
    return float(np.mean(x) / sd * math.sqrt(52)) if len(x) > 2 and sd > 0 else float("nan")


def branch_stats(s: pl.DataFrame) -> dict:
    out = {}
    for name, side in (("long", 1), ("short", -1)):
        b = s.filter(pl.col("side") == side)["net_pct"].to_numpy()
        mu, tt, n = newey_west_t(b) if len(b) else (float("nan"), float("nan"), 0)
        out[name] = {"n": int(len(b)), "mean_pct": float(mu) if len(b) else float("nan"), "t": tt, "hit": float((b > 0).mean()) if len(b) else float("nan")}
    return out


def h2(t: pl.DataFrame) -> tuple[dict, list[dict]]:
    vs = variants(t)
    res = {"variants": {}}
    mats = {}
    for seg in SEGS:
        weeks, M = weekly_matrix(vs, seg)
        mats[seg] = (weeks, M)
        for j, v in enumerate(vs):
            s = v["trades"].filter(pl.col("segment") == seg)
            x = s["net_pct"].to_numpy()
            mu_t, t_t, n_t = newey_west_t(x) if len(x) else (float("nan"), float("nan"), 0)
            mu_w, t_w, n_w = newey_west_t(M[:, j])
            al = v["base"].filter(pl.col("segment") == seg)
            res["variants"].setdefault(v["name"], {})[seg] = {
                "n_trades": int(len(x)), "n_long": int((s["side"] == 1).sum()), "n_short": int((s["side"] == -1).sum()),
                "mean_trade_pct": float(mu_t), "t_trade": t_t, "mean_week_pct": float(mu_w), "t_week": t_w, "p_week": p_one(t_w),
                "sharpe_week": sharpe_w(M[:, j]), "n_weeks": int(len(M)), "branches": branch_stats(s),
                "worst_trade_pct": float(x.min()) if len(x) else float("nan"), "hit": float((x > 0).mean()) if len(x) else float("nan"),
                "always_long_pct": float(al["long_pct"].mean()) if al.height else float("nan"),
                "always_short_pct": float(al["short_pct"].mean()) if al.height else float("nan"),
                "always_short_t": newey_west_t(al["short_pct"].to_numpy())[1] if al.height >= 10 else float("nan")}
    names = [v["name"] for v in vs]
    V = res["variants"]
    res["holm_is"] = holm({n: V[n]["llm_in_sample"]["p_week"] for n in names})
    elig = [n for n in names if V[n]["llm_in_sample"]["n_trades"] >= MIN_IS_TRADES and np.isfinite(V[n]["llm_in_sample"]["sharpe_week"])]
    sel = max(elig, key=lambda n: V[n]["llm_in_sample"]["sharpe_week"])
    j = names.index(sel)
    weeks_is, M_is = mats["llm_in_sample"]
    sr_per = np.array([np.mean(M_is[:, k]) / np.std(M_is[:, k], ddof=1) for k in range(M_is.shape[1]) if np.std(M_is[:, k], ddof=1) > 0])
    ds = deflated_sharpe(M_is[:, j], N_NOMINAL, float(np.var(sr_per, ddof=1)), periods=52)
    pb = cpcv_pbo(M_is, groups=10, k=2, embargo=1)
    wf_sel, wf_picks = walk_forward(M_is, k=5, embargo=1)
    oos = np.array([M_is[i, wf_sel[i]] for i in range(len(wf_sel)) if wf_sel[i] >= 0])
    ho = V[sel]["clean_holdout"]
    is_ = V[sel]["llm_in_sample"]
    c_holm = res["holm_is"][sel] < 0.05 and is_["mean_week_pct"] > 0
    c_dsr = ds.get("dsr", 0) >= 0.95
    c_pbo = pb["pbo"] < 0.5
    c_ho = ho["mean_week_pct"] > 0 and ho["t_week"] >= 1 if np.isfinite(ho["t_week"]) else False
    all_neg_is = all(V[n]["llm_in_sample"]["mean_trade_pct"] <= 0 for n in names if V[n]["llm_in_sample"]["n_trades"] > 0)
    all_neg_ho = all(V[n]["clean_holdout"]["mean_trade_pct"] <= 0 for n in names if V[n]["clean_holdout"]["n_trades"] > 0)
    is_v = "supports" if (c_holm and c_dsr and c_pbo) else ("contradicts" if all_neg_is else "inconclusive")
    ho_v = "supports" if (is_v == "supports" and c_ho) else ("contradicts" if all_neg_ho else "inconclusive")
    res["selection"] = {"selected": sel, "eligible": len(elig), "dsr": ds, "pbo": pb, "wf_oos_sharpe": sharpe_w(oos), "wf_oos_weeks": int(len(oos)),
                        "wf_picks": [names[k] for k in wf_picks], "checks": {"holm_is": bool(c_holm), "dsr": bool(c_dsr), "pbo": bool(c_pbo), "ho_t_ge_1": bool(c_ho)},
                        "all_variants_is_mean_le_0": bool(all_neg_is), "all_variants_ho_mean_le_0": bool(all_neg_ho),
                        "n_variants_is_mean_gt_0": int(sum(V[n]["llm_in_sample"]["mean_trade_pct"] > 0 for n in names)),
                        "n_variants_ho_mean_gt_0": int(sum(V[n]["clean_holdout"]["mean_trade_pct"] > 0 for n in names)),
                        "best_is_by_mean_trade": max(names, key=lambda n: V[n]["llm_in_sample"]["mean_trade_pct"] if V[n]["llm_in_sample"]["n_trades"] >= MIN_IS_TRADES else -1e9)}
    res["verdict_is"], res["verdict_ho"] = is_v, ho_v
    # pooled long vs short branches across variants (descriptive)
    pooled = {}
    for seg in SEGS:
        for side, nm in ((1, "long"), (-1, "short")):
            xs = np.concatenate([v["trades"].filter((pl.col("segment") == seg) & (pl.col("side") == side))["net_pct"].to_numpy() for v in vs])
            pooled[f"{nm}_{seg}"] = {"n": int(len(xs)), "mean_pct": float(xs.mean()) if len(xs) else float("nan")}
    res["pooled_branches"] = pooled
    # BTC 7d at SVI vs prints (sensitivity for the ETH pricing): mean entry premium and always-short difference
    sv = t.filter((pl.col("coin") == "BTC") & (pl.col("tenor") == "7d") & (pl.col("hedge") == "4h"))
    a = sv.filter(pl.col("src_set") == "main").select("entry", pl.col("mid").alias("mid_p"), pl.col("iv").alias("iv_p"), pl.col("short_pct").alias("sp_p"), "S0")
    b = sv.filter(pl.col("src_set") == "svi_sens").select("entry", pl.col("mid").alias("mid_s"), pl.col("iv").alias("iv_s"), pl.col("short_pct").alias("sp_s"))
    j2 = a.join(b, on="entry")
    if j2.height:
        res["svi_vs_prints_btc7d"] = {"n": j2.height, "iv_svi_minus_print_volpts": float(((j2["iv_s"] - j2["iv_p"]) * 100).mean()),
                                      "premium_svi_minus_print_pct": float(((j2["mid_s"] - j2["mid_p"]) / j2["S0"] * 100).mean()),
                                      "always_short_svi_minus_print_pct": float((j2["sp_s"] - j2["sp_p"]).mean())}
    return res, vs


# ====================================================================== H-VOLX-3
def boot_ci(x: np.ndarray, f, reps: int = 2000, seed: int = SEED) -> list[float]:
    x = np.asarray(x, float)
    if len(x) < 10:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    st = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(reps)]
    return [float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]


def h3(vs: list[dict], marks: pl.DataFrame) -> dict:
    out = {}
    for v in vs:
        s = v["trades"].filter(pl.col("side") == -1)
        if s.height == 0:
            out[v["name"]] = {"n": 0}
            continue
        x = s["net_pct"].to_numpy()
        usd = (s["net_pct"] / 100 * s["S0"] * MIN_SIZE[v["coin"]]).to_numpy()
        wk = s.with_columns(pl.col("entry").map_elements(week_of, return_dtype=pl.Date).alias("w")).group_by("w").agg(
            pl.col("net_pct").sum().alias("p"), (pl.col("net_pct") / 100 * pl.col("S0") * MIN_SIZE[v["coin"]]).sum().alias("u"))
        # worst UTC-day loss at the minimum size: daily mark increments of the short trades (1d: one point per trade)
        mk = marks.filter((pl.col("coin") == v["coin"]) & (pl.col("tenor") == v["tenor"]) & (pl.col("hedge") == v["hedge"])
                          & (pl.col("src_set") == "main")).join(s.select("entry", "S0"), on="entry", how="inner").sort("entry", "day")
        mk = mk.with_columns((pl.col("short_pct") - pl.col("short_pct").shift(1, fill_value=0.0).over("entry")).alias("inc"))
        day = mk.group_by("day").agg((pl.col("inc") / 100 * pl.col("S0") * MIN_SIZE[v["coin"]]).sum().alias("u"))
        out[v["name"]] = {
            "n": int(len(x)), "n_is": int((s["segment"] == "llm_in_sample").sum()), "n_ho": int((s["segment"] == "clean_holdout").sum()),
            "mean_pct": float(x.mean()), "cvar95_pct": C.cvar(x, 0.95), "cvar95_ci": boot_ci(x, lambda z: C.cvar(z, 0.95)),
            "cvar99_pct": C.cvar(x, 0.99), "cvar99_ci": boot_ci(x, lambda z: C.cvar(z, 0.99)),
            "worst_trade_pct": float(x.min()), "worst_trade_entry": str(s["entry"][int(np.argmin(x))]),
            "worst_week_pct": float(wk["p"].min()), "worst_week_ci": boot_ci(wk["p"].to_numpy(), np.min),
            "cvar95_usd_min": C.cvar(usd, 0.95), "cvar99_usd_min": C.cvar(usd, 0.99), "worst_trade_usd_min": float(usd.min()),
            "worst_week_usd_min": float(wk["u"].min()), "worst_day_usd_min": float(day["u"].min()) if day.height else float("nan"),
            "share_trades_loss_gt_2usd": float((usd < -2).mean()),
            "fits_2usd_trade": bool(usd.min() >= -2), "fits_10usd_day": bool(day.height and day["u"].min() >= -10),
            "fits_limits": bool(usd.min() >= -2 and day.height and day["u"].min() >= -10)}   # registered: both limits
    return out


# ====================================================================== stream
def stream(sel: dict, marks: pl.DataFrame) -> pl.DataFrame:
    """Daily P&L (fraction of notional) of the selected variant: increments of the daily marks, summed per day."""
    s = sel["trades"].select("entry", "side")
    mk = marks.filter((pl.col("coin") == sel["coin"]) & (pl.col("tenor") == sel["tenor"]) & (pl.col("hedge") == sel["hedge"])
                      & (pl.col("src_set") == "main")).join(s, on="entry", how="inner").sort("entry", "day")
    mk = mk.with_columns(pl.when(pl.col("side") == 1).then(pl.col("long_pct")).otherwise(pl.col("short_pct")).alias("v"))
    mk = mk.with_columns((pl.col("v") - pl.col("v").shift(1, fill_value=0.0).over("entry")).alias("inc"))
    d = mk.group_by("day").agg((pl.col("inc") / 100).sum().alias("ret"), pl.len().alias("n_open"))
    base = sel["base"]
    lo, hi = base["entry"].min() + timedelta(days=1), base["expiry"].max()
    cal = pl.DataFrame({"day": pl.date_range(lo, hi, "1d", eager=True)})
    out = cal.join(d, on="day", how="left").with_columns(pl.col("ret").fill_null(0.0), pl.col("n_open").fill_null(0))
    return out.with_columns(pl.lit(sel["name"]).alias("variant"),
                            pl.when(pl.col("day") < D.CUT).then(pl.lit("llm_in_sample")).otherwise(pl.lit("clean_holdout")).alias("segment"))


def run() -> dict:
    t = load()
    marks = pl.read_parquet(D.OUT / "marks.parquet")
    r1 = h1(t)
    r2, vs = h2(t)
    r3 = h3(vs, marks)
    sel = next(v for v in vs if v["name"] == r2["selection"]["selected"])
    st = stream(sel, marks)
    st.write_parquet(D.OUT / "stream.parquet")
    sstats = {seg: {"days": int(g.height), "sharpe_daily_ann": float(g["ret"].mean() / g["ret"].std() * math.sqrt(365)) if g["ret"].std() else float("nan"),
                    "mean_daily": float(g["ret"].mean()), "sum": float(g["ret"].sum())} for seg in SEGS for g in [st.filter(pl.col("segment") == seg)]}
    # coverage
    cov = {f"{c}_{tn}": {seg: int(t.filter((pl.col("coin") == c) & (pl.col("tenor") == tn) & (pl.col("src_set") == "main") & (pl.col("hedge") == "4h")
                                           & (pl.col("segment") == seg)).height) for seg in SEGS} for c, tn in D.CELLS}
    srcs = t.filter((pl.col("src_set") == "main") & (pl.col("hedge") == "4h")).group_by("coin", "tenor", "price_src").len().sort("coin", "tenor").to_dicts()
    last_price = float(t.filter((pl.col("coin") == "BTC") & (pl.col("tenor") == "7d") & (pl.col("src_set") == "main")).sort("entry")["S0"][-1])
    last_iv = float(t.filter((pl.col("coin") == "BTC") & (pl.col("tenor") == "7d") & (pl.col("src_set") == "main")).sort("entry")["iv"][-1])
    gap = {f"gap{int(g * 100)}_ivx{m}": C.gap_loss_pct(last_price, last_iv, 7, g, m) for g in (-0.15, -0.30) for m in (1.5, 2.0)}
    res = {"h1": r1, "h2": r2, "h3": r3, "stream": {"path": str(D.OUT / "stream.parquet"), "variant": sel["name"], **sstats},
           "coverage": cov, "price_sources": srcs, "gap_stress": {"S0": last_price, "iv7": last_iv, **gap},
           "entry_range": {f"{c}_{tn}": [str(t.filter((pl.col("coin") == c) & (pl.col("tenor") == tn))["entry"].min()),
                                         str(t.filter((pl.col("coin") == c) & (pl.col("tenor") == tn))["entry"].max())] for c, tn in D.CELLS}}
    (D.OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    return res


# ====================================================================== record
def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    r = json.loads((D.OUT / "results.json").read_text())
    h1r, h2r, h3r = r["h1"], r["h2"], r["h3"]
    data = "data/research/volx (trades.parquet, marks.parquet, results.json, stream.parquet); research/reports/volx_2026-12-20.md"
    for seg, key in (("llm_in_sample", "verdict_is"), ("clean_holdout", "verdict_ho")):
        cells = {c: {k: v[seg].get(k) for k in ("n", "b", "b_t", "b_p", "oos_n", "oos_gain", "dm_t", "dm_p", "mean_vrp", "mean_spread")} for c, v in h1r["cells"].items()}
        rec("H-VOLX-1", seg, h1r[key], {"cells": cells, "holm": h1r[f"holm_{seg}"], "passing_is": h1r["passing_is"],
                                        "ho_signs_only_reading": h1r["ho_signs_only_reading"] if seg == "clean_holdout" else None,
                                        "eth_1d": "not available (registered)"}, note="VRP = IV_ATM - RV_realised (vol units); A = [1, IV - RV_hat], B = [1, IV]; expanding monthly OOS", data=data)
    sel = h2r["selection"]["selected"]
    for seg, key in (("llm_in_sample", "verdict_is"), ("clean_holdout", "verdict_ho")):
        v = h2r["variants"][sel][seg]
        rec("H-VOLX-2", seg, h2r[key], {"selected": sel, "n_trades": v["n_trades"], "mean_trade_pct": v["mean_trade_pct"], "t_trade": v["t_trade"],
                                        "mean_week_pct": v["mean_week_pct"], "t_week": v["t_week"], "sharpe_week": v["sharpe_week"],
                                        "holm_is": h2r["holm_is"][sel], "dsr": h2r["selection"]["dsr"].get("dsr"), "dsr_N": N_NOMINAL,
                                        "pbo": h2r["selection"]["pbo"]["pbo"], "wf_oos_sharpe": h2r["selection"]["wf_oos_sharpe"],
                                        "branches": v["branches"], "checks": h2r["selection"]["checks"],
                                        "n_variants_mean_gt_0": h2r["selection"]["n_variants_is_mean_gt_0" if seg == "llm_in_sample" else "n_variants_ho_mean_gt_0"],
                                        "pooled_branches": {k: x for k, x in h2r["pooled_branches"].items() if k.endswith(seg)}},
            note="std rule on the IS-selected variant (highest IS weekly Sharpe, >= 20 IS trades); 18 variants available of 24 nominal", data=data)
    worst = min((x for x in h3r.values() if x.get("n")), key=lambda x: x["worst_trade_usd_min"])
    rec("H-VOLX-3", "llm_in_sample", "inconclusive",
        {"reported_only": True, "fits_any_variant_2usd_trade": any(x.get("fits_2usd_trade") for x in h3r.values()),
         "fits_any_variant_10usd_day": any(x.get("fits_10usd_day") for x in h3r.values()),
         "fits_any_variant_both_limits": any(x.get("fits_limits") for x in h3r.values()),
         "worst_trade_usd_min_size": worst["worst_trade_usd_min"], "per_variant": {k: {kk: x.get(kk) for kk in ("n", "cvar95_pct", "cvar99_pct", "worst_trade_pct", "worst_week_pct",
                                                                                                                 "cvar99_usd_min", "worst_trade_usd_min", "worst_day_usd_min")} for k, x in h3r.items()}},
        note="descriptive (registered: reported only, not counted); all segments pooled; verdict field = inconclusive by convention", data=data)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "run"
    if cmd == "run":
        r = run()
        print(json.dumps({"h1": {k: r["h1"][k] for k in ("verdict_is", "verdict_ho", "passing_is")}, "h2": {k: r["h2"][k] for k in ("verdict_is", "verdict_ho")},
                          "sel": r["h2"]["selection"]["selected"]}, default=float))
    elif cmd == "record":
        record()
    return 0


if __name__ == "__main__":
    sys.exit(main())
