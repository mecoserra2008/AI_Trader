"""REP-XS2-BN: R-XS-2's 'relative momentum ranks backwards' (H-XS1's mom24 baseline at 4h) on Binance perps.

Source (xs_network_study.evaluate, ml.xs_net): rows are decision hours t (hour opens); back_ret(logc, 24) = log C_{t-1} -
log C_{t-25}; fwd_ret(logc, 4) = log C_{t+3} - log C_{t-1}; both made relative by subtracting the mean over present tokens
(xs.relative, >= 5 tokens); 4h origins at hours with hour % 4 == 0 (origin_mask); per origin the Spearman IC of mom24 =
+relative back 24h against the realised relative 4h return (xs.spearman_rows); per-day mean IC; Newey-West t over days
(evaluate.newey_west_t via xs_network_study.nw).

Binance analogue: the same functions on an hourly grid of RULELIVE's cached closes (sanity + burn-in applied per symbol).
A token is present at row t when its closes at t-1 and t-25 are on the grid (the source also required its feature vector to be
complete; that set is not rebuilt here). The realised target is the relative fwd 4h return over tokens with a finite target.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.oldread import common as C

HOUR = C.H1


def source_ic(seg: str) -> dict:
    """mom24 / mom7d / rev1 4h IC from XS-v3's stored panel and its walk-forward test rows (reproduction)."""
    from ai_trader.ml import xs_net as xs
    from ai_trader.research import xs_network_study as X

    d = np.load(X.panel_path(), allow_pickle=False)
    P = {k: d[k] for k in ("ts", "present", "base_rel", "rel_raw")}
    parts = []
    for s in X.SEGS:
        for q, _ in X.quarters({"ts": P["ts"], "valid": d["valid"]}, s):
            f = X.wf_dir() / f"{X.qtag(q)}.npz"
            if f.is_file():
                parts.append(np.load(f)["idx_test"])
    idx_all = np.concatenate(parts)
    sg = np.where(P["ts"][idx_all] < X.cut_us(), "llm_in_sample", "clean_holdout")
    idx = idx_all[sg == seg]
    day = P["ts"][idx] // X.DAY_US
    hr = (P["ts"][idx] // X.HOUR_US) % 24
    rr = np.flatnonzero(hr % 4 == 0)
    real = P["rel_raw"][idx][rr][..., 0].astype(float)
    msk = P["present"][idx][rr] & np.isfinite(real)
    base = P["base_rel"][idx][rr].astype(float)
    out = {}
    for b, (col, sgn) in X.BASELINES.items():
        ic = xs.spearman_rows(sgn * base[..., col], real, msk)
        out[b] = X.nw(X.per_day(ic, day[rr]))
    out["origins"] = int(np.isfinite(xs.spearman_rows(base[..., 1], real, msk)).sum())
    return out


def bn_grid() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(ts ms of hour opens, log close matrix T x N, symbols) from RULELIVE's cache after sanity + burn-in."""
    from ai_trader.research.rulelive import frames as RF

    syms = C.bn_symbols()
    cols = {}
    t0, t1 = None, None
    for s in syms:
        b = RF.bn_1h_raw(s)
        if b.height < 24 * 30:
            continue
        ts = b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        cols[s] = (ts, np.log(b["close"].to_numpy()))
        t0 = ts[0] if t0 is None else min(t0, ts[0])
        t1 = ts[-1] if t1 is None else max(t1, ts[-1])
    grid = np.arange(t0, t1 + HOUR, HOUR, dtype=np.int64)
    names = sorted(cols)
    L = np.full((len(grid), len(names)), np.nan)
    for j, s in enumerate(names):
        ts, lc = cols[s]
        L[(ts - t0) // HOUR, j] = lc
    return grid, L, names


def ic_panel(grid: np.ndarray, L: np.ndarray) -> pl.DataFrame:
    """Per 4h origin: ts, day, IC of mom24 / mom7d / rev1, n tokens."""
    from ai_trader.ml import xs_net as xs

    back = {h: xs.back_ret(L, h) for h in (1, 24, 168)}
    fwd4 = xs.fwd_ret(L, 4)
    pres = np.isfinite(back[24])
    rows = np.flatnonzero(((grid // HOUR) % 24) % 4 == 0)
    real = xs.relative(fwd4[rows], pres[rows] & np.isfinite(fwd4[rows]))
    msk = np.isfinite(real)
    out = {"ts": grid[rows], "day": grid[rows] // C.DAY, "n": msk.sum(1)}
    for name, h, sgn in (("mom24", 24, 1.0), ("mom7d", 168, 1.0), ("rev1", 1, -1.0)):
        base = xs.relative(back[h][rows], pres[rows] & np.isfinite(back[h][rows]))
        out[name] = xs.spearman_rows(sgn * base, real, msk)
    return pl.DataFrame(out)


def ic_stat(p: pl.DataFrame, col: str = "mom24", n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    from ai_trader.research.evaluate import newey_west_t

    d = p.filter(pl.col(col).is_finite()).group_by("day").agg(pl.col(col).mean()).sort("day")
    x = d[col].to_numpy()
    if len(x) < 30:
        return {"days": len(x), "empty": True}
    m, t, n = newey_west_t(x)
    p_an = 1 - C.norm_sf(t)                      # H1: mean IC < 0
    rng = np.random.default_rng(seed)
    nd = len(x)
    k = int(np.ceil(nd / 5))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        st = rng.integers(0, nd, size=k)
        ii = (st[:, None] + np.arange(5)[None, :]).ravel()[:nd] % nd
        draws[b] = x[ii].mean()
    return {"mean": float(m), "t": float(t), "days": int(n), "origins": int(p[col].is_finite().sum()), "p_analytic": float(p_an),
            "p_boot": C.p_le_boot(draws, 0.0), "p_boot_pos": C.p_ge_boot(draws, 0.0), "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
            "median_tokens": float(p.filter(pl.col(col).is_finite())["n"].median())}


def rule(st: dict, alpha: float = 0.05) -> dict:
    if not st or st.get("empty"):
        return {"pass": False, "fail": False, "p": None}
    p_pos = C.norm_sf(st["t"])
    return {"pass": bool(st["mean"] < 0 and st["p_analytic"] < alpha), "fail": bool(st["mean"] > 0 and p_pos < alpha), "p": st["p_analytic"],
            "p_analytic": st["p_analytic"], "p_boot": st["p_boot"], "p_opp": p_pos}
