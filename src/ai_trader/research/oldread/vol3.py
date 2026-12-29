"""OLD-VOL3-HL: R-VOL-3's post-jump half-life on post-evidence bars (source H-S4: studies.post_jump_vol / jump_half_life).

Events: research.evaluate.shock_events(frame, z, 24) on market_frame 1h (z = ret / sigma_prev, |z| >= 4, declustered over 24
bars on the symbol's full history), with event_ts in the window and 24 later bars on file. x_h = r_{t+h}^2 / sigma_prev_t^2,
h = 1..24 (H-S4's definition). e(h) = mean_x_h - 1. Half-life (H-S4) = the first h with e(h) <= e(1) / 2.
Test: event bootstrap clustered by event UTC day (2000 draws) of the half-life; p = (1 + #HL_b >= 6) / 2001.
Analytic companion: R5 = e(5) / e(1) (HL < 6 <=> e(h) <= e(1) / 2 for some h <= 5; for a monotone decay <=> R5 <= 0.5);
delta-method SE with event-day clusters; p = Phi((R5 - 0.5) / se).
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import polars as pl

from ai_trader.research.oldread import common as C

HZ = 24
HL_BAR = 6


def events(f: pl.DataFrame, sym: str, z: float, lo_ms: int, hi_ms: int) -> pl.DataFrame:
    from ai_trader.research import evaluate as ev_mod

    if f.height < 500:
        return pl.DataFrame()
    r = f["ret"].to_numpy()
    sp = f["sigma_prev"].to_numpy()
    ts = f["event_ts"].dt.epoch("ms").to_numpy()
    ev = ev_mod.shock_events(f, z, HZ)
    rows = []
    for i in ev["i"].to_list():
        if not (lo_ms <= ts[i] < hi_ms) or i + HZ >= len(r) or not (np.isfinite(sp[i]) and sp[i] > 0):
            continue
        if ts[i + HZ] - ts[i] != HZ * C.H1:
            continue
        post = r[i + 1: i + 1 + HZ]
        rows.append({"symbol": sym, "t_ms": int(ts[i]), "z": float(r[i] / sp[i]), **{f"x{h + 1}": float(post[h] ** 2 / sp[i] ** 2) for h in range(HZ)}})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def half_life(E: np.ndarray) -> int | None:
    e = E.mean(axis=0) - 1.0
    return next((h + 1 for h in range(len(e)) if e[h] <= e[0] / 2), None)


def stat(df: pl.DataFrame, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    if df.height < 10:
        return {"n_events": df.height, "empty": True}
    E = df.select([f"x{h}" for h in range(1, HZ + 1)]).to_numpy()
    e = E.mean(axis=0) - 1.0
    hl = half_life(E)
    day = (df["t_ms"].to_numpy() // C.DAY)
    _, g = np.unique(day, return_inverse=True)
    G = int(g.max()) + 1
    rng = np.random.default_rng(seed)
    hls = np.empty(n_boot)
    Sg = np.zeros((G, HZ))
    np.add.at(Sg, g, E)
    Ng = np.bincount(g, minlength=G).astype(float)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        m = (w @ Sg) / (w @ Ng) - 1.0
        hh = next((h + 1 for h in range(HZ) if m[h] <= m[0] / 2), HZ + 1)
        hls[b] = hh
    p = C.p_le_boot(hls, HL_BAR)                       # H1: HL < 6 ; draws >= 6 count against
    p_opp = C.p_ge_boot(hls, HL_BAR - 1)               # H1': HL >= 6 ; draws <= 5 count against
    # analytic companion on R5 = e(5) / e(1)
    m1, m5 = E[:, 0].mean(), E[:, 4].mean()
    R5 = (m5 - 1) / (m1 - 1) if m1 != 1 else float("nan")
    n = len(E)
    a, b_ = m1 - 1, m5 - 1
    infl = (E[:, 4] - m5) / a - b_ * (E[:, 0] - m1) / a ** 2            # influence of R5 per event
    sg_ = np.bincount(g, weights=infl, minlength=G)
    se = math.sqrt(G / (G - 1) * float(sg_ @ sg_)) / n if G > 1 else float("nan")
    z = (R5 - 0.5) / se if se > 0 else float("nan")
    # exponential fit (descriptive): log e(h) on h for h = 1..12 with e(h) > 0
    hh = np.arange(1, 13)
    ok = e[:12] > 0
    lam = -np.polyfit(hh[ok], np.log(e[:12][ok]), 1)[0] if ok.sum() >= 3 else float("nan")
    return {"n_events": n, "event_days": G, "symbols": int(df["symbol"].n_unique()), "half_life": hl, "e": e.tolist(),
            "hl_boot_q": [float(np.quantile(hls, q)) for q in (0.05, 0.5, 0.95)], "p": p, "p_opp": p_opp,
            "R5": R5, "R5_se": se, "p_analytic": (1 - C.norm_sf(z)) if np.isfinite(z) else None, "hl_exp_fit": math.log(2) / lam if lam and lam > 0 else None,
            "median_abs_z": float(np.median(np.abs(df["z"].to_numpy())))}


def rule(st: dict, alpha: float = 0.05) -> dict:
    if not st or st.get("empty"):
        return {"pass": False, "fail": False, "p": None}
    return {"pass": bool(st["half_life"] is not None and st["half_life"] < HL_BAR and st["p"] < alpha),
            "fail": bool(st["p_opp"] < alpha), "p": st["p"], "p_analytic": st["p_analytic"]}


_ = datetime
