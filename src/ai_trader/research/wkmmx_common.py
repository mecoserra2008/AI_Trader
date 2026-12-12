"""WKMMX shared context and statistics (block WKMMX, registered 2026-12-12 18:57 UTC)."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
from scipy import stats

from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmf_flow as wf
from ai_trader.research import wkmmx_data as xd

OUT = xd.OUT
SEGS = ("llm_in_sample", "clean_holdout")
CLASS_OF = {"us_stock": "us_stock", "etf": "etf", "asia_equity": "asia_equity", "oil": "oil", "metal": "metal",
            "metal_token": "metal", "fx": "fx"}
CLASSES = ("us_stock", "etf", "asia_equity", "oil", "metal", "fx")


def ctx() -> dict:
    panel = wf.load_panel()
    syms = wr.mm_universe(panel)
    cal = json.loads((ws.OUT / "calib.json").read_text(encoding="utf-8"))
    sel = json.loads((ws.OUT / "selection.json").read_text(encoding="utf-8"))
    p = ws.eligible(panel)
    rep = pd.read_parquet(ws.OUT / "replay.parquet", columns=["fri", "strat"])
    rep_frs = set(pd.to_datetime(rep[rep.strat == "D"].fri).dt.date)
    frs = sorted(f for f in p.fri.unique() if f in rep_frs)
    return {"panel": panel, "elig": p, "syms": syms, "cal": cal, "k": float(sel["k_star"]), "li": wr.lot_info(),
            "frs": frs, "ins": [f for f in frs if f < ws.CUTOFF],
            "sig": p.set_index(["symbol", "fri"]).sig_w.to_dict()}


def book(c: dict, fri: date):
    return wr.build_book(fri, c["syms"], c["panel"], c["li"])


def d_k(c: dict, aclass: list[str]):
    st = wr.strat_set(c["cal"], c["k"], aclass)["D"]
    return st.k_bid, st.k_ask


# ---------------------------------------------------------------- weekend closes for any symbol

def closes(fri: date, syms) -> dict[str, np.ndarray]:
    """W_q minute closes: from the 97-book grid when present, else from k1m (wkmmx download or WKMM k1m)."""
    gr = ws.load_grid(fri)
    col = {s: j for j, s in enumerate(gr["syms"])} if gr is not None else {}
    out = {}
    for s in syms:
        if s in col:
            out[s] = gr["C"][:, col[s]].astype(float)
        else:
            v = xd.wq_close(s, fri)
            if v is not None:
                out[s] = v
    if gr is not None:
        T = gr["C"].shape[0]
        out = {s: v for s, v in out.items() if len(v) == T}
    return out


# ---------------------------------------------------------------- inference

def cl_ols(y, X, groups, add_const: bool = True) -> dict:
    """OLS with weekend-clustered SEs from per-cluster scores (memory-light; small-sample factor as statsmodels:
    G/(G-1) * (N-1)/(N-K)). Returns coef / se / t for every column (constant first)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    g = np.asarray(groups)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, g = y[ok], X[ok], g[ok]
    if add_const:
        X = np.column_stack([np.ones(len(y)), X])
    n, k = X.shape
    codes, uniq = pd.factorize(g)
    G = len(uniq)
    if n < 30 or G < 3:
        return {"coef": [np.nan] * k, "se": [np.nan] * k, "t": [np.nan] * k, "n": int(n), "g": int(G)}
    XtX = X.T @ X
    b = np.linalg.solve(XtX, X.T @ y)
    e = y - X @ b
    S = np.zeros((G, k))
    np.add.at(S, codes, X * e[:, None])
    inv = np.linalg.inv(XtX)
    V = inv @ (S.T @ S) @ inv * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(V))
    r2 = 1 - float(e @ e) / float(((y - y.mean()) ** 2).sum())
    return {"coef": b.tolist(), "se": se.tolist(), "t": (b / se).tolist(), "n": int(n), "g": int(G), "r2": r2}


def p_one(t: float, g: int, positive: bool) -> float:
    if t is None or not np.isfinite(t) or g < 2:
        return np.nan
    return float(stats.t.sf(t, g - 1)) if positive else float(stats.t.cdf(t, g - 1))


def nw(x) -> dict:
    m = ws.nw_mean(np.asarray(x, float))
    return {**m, "p_up": ws.p_upper(m["t"], m["n"])}


def boot_mk(fa: pd.DataFrame, fb: pd.DataFrame, n: int = 2000, seed: int = 11) -> dict:
    """Fill-weighted mk15 of a minus b; weekend-clustered bootstrap; one-sided p = share of draws <= 0 (as WKMMF)."""
    ga = fa.groupby("fri").mk15.agg(["sum", "count"])
    gb = fb.groupby("fri").mk15.agg(["sum", "count"])
    w = sorted(set(ga.index) | set(gb.index))
    if not w:
        return {"diff": np.nan, "p_one": np.nan}
    A = ga.reindex(w).fillna(0).values
    B = gb.reindex(w).fillna(0).values

    def stat(ix):
        a, b = A[ix].sum(0), B[ix].sum(0)
        return a[0] / max(a[1], 1) - b[0] / max(b[1], 1)
    d0 = stat(np.arange(len(w)))
    rng = np.random.default_rng(seed)
    bs = np.array([stat(rng.integers(0, len(w), len(w))) for _ in range(n)])
    return {"diff": float(d0), "p_one": float(np.mean(bs <= 0)), "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
            "mk_a": float(A[:, 0].sum() / max(A[:, 1].sum(), 1)), "mk_b": float(B[:, 0].sum() / max(B[:, 1].sum(), 1)),
            "n_a": int(A[:, 1].sum()), "n_b": int(B[:, 1].sum()), "n_w": len(w)}


def weekly(df: pd.DataFrame, strat: str, mask=None) -> pd.Series:
    r = df[df.strat == strat]
    if mask is not None:
        r = r[mask(r)]
    return r.groupby("fri").net.mean().sort_index()


def summarize(r: pd.DataFrame) -> dict:
    if not len(r):
        return {}
    w = r.groupby("fri").agg(net=("net", "sum"), dd=("w_dd", "first"))
    wk = r.groupby("fri").net.mean()
    m = ws.nw_mean(wk.values)
    f = r.fills.sum()
    out = {"net_symwk": float(r.net.mean()), "nw_mean_wk": m["mean"], "nw_t": m["t"], "n_weekends": len(w),
           "book_usd_wk": float(w.net.mean()), "worst_wk": float(w.net.min()), "pct_wk_pos": float((w.net > 0).mean()),
           "fills_symwk": float(r.fills.mean()), "n_symwk": len(r)}
    for h in (1, 5, 15, 60):
        out[f"mk{h}"] = float(r[f"mk{h}"].sum() / f) if f else np.nan
    out["net_bp_fill"] = float((r.net / r.lot_usd).sum() * 1e4 / f) if f else np.nan
    return out


def verdict(sign_ok: bool, p_adj: float, n_w: int, min_w: int = 8) -> str:
    if n_w < min_w or p_adj is None or not np.isfinite(p_adj):
        return "inconclusive"
    if not sign_ok:
        return "contradicts"
    return "supports" if p_adj < 0.05 else "inconclusive"


def js(o):
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, date):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
