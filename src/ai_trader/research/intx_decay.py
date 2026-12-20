"""INTX H-INTX-6: decay of the price response to shocks and news: power law vs exponential vs no response, by tier.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_decay run    -> data/research/intx/decay.json

Price shocks: DCX k5 -> 1h bars (close-to-close log returns), sigma^2_{t|t-1} = EWMA hl 168 h of r^2 (rows <= t-1),
shock iff |r_t| > 2.5 sigma and the perp is in DCX tier 1-3 on that UTC day, 24 h refractory per symbol, 2025-01-01 ..
2026-12-18. Path y_tau = sign(r_t) sum_{s=1..tau} r_{t+s} / sigma_t, tau = 1..72 (all 72 returns present).
News: GDELT abnormal bitcoin tone (daily, known at kt_news), |tone| above its trailing-365-day 90th percentile, BTC and
ETH responses signed by sign(tone), 2022-01 .. 2026-11-12 (L panel 1h returns).
Models of the mean incremental response: power law c tau^-alpha, exponential c exp(-(tau-1)/theta), none; least
squares on the mean cumulative path (profile over alpha / theta, c linear). OOS loss per event mean_tau (y - C)^2.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research import intx_common as C
from ai_trader.research.intx_data import CUT_MS, DCX, ROOT, ewma_lag, load_panel, refuse_spy

TAU = np.arange(1, 73, dtype=float)
ALPHAS = np.round(np.arange(0.01, 3.001, 0.01), 3)
THETAS = np.exp(np.linspace(np.log(0.25), np.log(500.0), 300))
START = datetime(2025, 1, 1, tzinfo=UTC)
START_MS = int(START.timestamp() * 1000)
H = 3_600_000
DAY = 86_400_000
EMB = 3 * DAY


# ------------------------------------------------------------------ models (pure, tested)


def S_pow(alpha: float) -> np.ndarray:
    return np.cumsum(TAU ** (-alpha))


def S_exp(theta: float) -> np.ndarray:
    return np.cumsum(np.exp(-(TAU - 1) / theta))


def fit_path(ybar: np.ndarray, kind: str) -> dict:
    """Least squares of the mean cumulative path on c * S(par): profile the shape, c linear."""
    if kind == "none":
        return {"kind": "none", "C": np.zeros_like(TAU)}
    grid = ALPHAS if kind == "pow" else THETAS
    best = None
    for g in grid:
        S = S_pow(g) if kind == "pow" else S_exp(g)
        c = float(ybar @ S / (S @ S))
        sse = float(((ybar - c * S) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, g, c, S)
    sse, g, c, S = best
    return {"kind": kind, "par": float(g), "c": c, "C": c * S, "sse": sse}


def half_life(Cpath: np.ndarray) -> float:
    """tau at which the cumulative response first reaches 50 % of its 72 h value (linear interpolation)."""
    target = 0.5 * Cpath[-1]
    if Cpath[-1] == 0:
        return float("nan")
    x = Cpath / Cpath[-1]
    k = int(np.argmax(x >= 0.5))
    if k == 0:
        return float(TAU[0] * 0.5 / max(x[0], 1e-12)) if x[0] > 0 else float("nan")
    x0, x1 = x[k - 1], x[k]
    return float(TAU[k - 1] + (0.5 - x0) / (x1 - x0)) if x1 != x0 else float(TAU[k])


def event_loss(Y: np.ndarray, Cpath: np.ndarray) -> np.ndarray:
    return ((Y - Cpath[None, :]) ** 2).mean(1)


def jonckheere(groups: list[np.ndarray]) -> dict:
    """One-sided Jonckheere-Terpstra test for an increasing trend across ordered groups (normal approximation)."""
    J = 0.0
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            a, b = groups[i][:, None], groups[j][None, :]
            J += float((a < b).sum() + 0.5 * (a == b).sum())
    n = np.array([len(g) for g in groups])
    N = n.sum()
    mu = (N ** 2 - (n ** 2).sum()) / 4
    var = (N ** 2 * (2 * N + 3) - (n ** 2 * (2 * n + 3)).sum()) / 72
    z = (J - mu) / np.sqrt(var) if var > 0 else float("nan")
    return {"J": J, "z": float(z), "p_inc": float(stats.norm.sf(z)), "n": n.tolist()}


# ------------------------------------------------------------------ events


def tiers():
    z = np.load(DCX / "tiers.npz")
    return z["codes"], [str(s) for s in z["symbols"]], int(z["day0_ms"])


def bars_1h(sym: str) -> tuple[np.ndarray, np.ndarray] | None:
    p = DCX / "raw" / "k5" / f"{sym}.parquet"
    if not p.exists():
        return None
    k = pl.read_parquet(p, columns=["ts", "close"]).sort("ts")
    if k.height < 1000:
        return None
    t0 = (int(k["ts"][0]) // H) * H
    t1 = (int(k["ts"][-1]) // H + 1) * H
    n5 = (t1 - t0) // 300_000
    cl = np.full(n5, np.nan)
    pos = (k["ts"].to_numpy() - t0) // 300_000
    cl[pos] = k["close"].to_numpy()
    nh = n5 // 12
    close = cl[: nh * 12].reshape(nh, 12)[:, -1]
    ts = t0 + (np.arange(nh) + 1) * H
    return ts, np.r_[np.nan, np.diff(np.log(close))]


def shock_events(sym: str, codes_row: np.ndarray, d0: int) -> list[tuple]:
    b = bars_1h(sym)
    if b is None:
        return []
    ts, r = b
    v = ewma_lag(np.where(np.isfinite(r), r * r, np.nan), 168.0)
    sig = np.sqrt(v)
    day = (ts - H - d0) // DAY
    okd = (day >= 0) & (day < len(codes_row))
    tier = np.zeros(len(ts), int)
    tier[okd] = codes_row[day[okd]]
    cand = np.flatnonzero((np.abs(r) > 2.5 * sig) & np.isin(tier, (1, 2, 3)) & (ts >= START_MS) & np.isfinite(sig))
    out, last = [], -np.inf
    for i in cand:
        if ts[i] < last + 24 * H or i + 72 >= len(r):
            continue
        fw = r[i + 1:i + 73]
        if not np.isfinite(fw).all():
            continue
        last = ts[i]
        y = np.sign(r[i]) * np.cumsum(fw) / sig[i]
        out.append((sym, int(ts[i]), int(tier[i]), y))
    return out


def news_events() -> list[tuple]:
    d = pl.read_parquet(ROOT / "data" / "research" / "news" / "features" / "daily.parquet").select(
        pl.col("kt_news").dt.epoch("ms").alias("kt"), "tone_btc").drop_nulls().sort("kt")
    kt, tone = d["kt"].to_numpy(), d["tone_btc"].to_numpy()
    a = np.abs(tone)
    ev = []
    for i in range(len(kt)):
        w = a[(kt < kt[i]) & (kt >= kt[i] - 365 * DAY)]
        if len(w) >= 180 and a[i] > np.quantile(w, 0.9) and kt[i] >= int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000):
            ev.append((int(kt[i]), float(np.sign(tone[i]))))
    p = load_panel("1h")
    out = []
    for sym in ("BTCUSDT", "ETHUSDT"):
        g = p.filter(pl.col("symbol") == sym).sort("ts")
        ts = g["ts"].to_numpy()
        r = g["r"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        sig = np.sqrt(ewma_lag(np.where(np.isfinite(r), r * r, np.nan), 168.0))
        for t, sg in ev:
            i = int(np.searchsorted(ts, t))
            if i >= len(ts) or ts[i] != t or i + 72 >= len(r) or not np.isfinite(sig[i]) or sg == 0:
                continue
            fw = r[i + 1:i + 73]
            if not np.isfinite(fw).all():
                continue
            out.append((sym, t, 0, sg * np.cumsum(fw) / sig[i]))
    return out


# ------------------------------------------------------------------ evaluation


def month_idx(ts: np.ndarray) -> np.ndarray:
    d = ts.astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    return d


def compare(Y: np.ndarray, ts: np.ndarray, train: np.ndarray, test: np.ndarray) -> dict:
    ybar = Y[train].mean(0)
    fits = {k: fit_path(ybar, k) for k in ("pow", "exp", "none")}
    loss = {k: event_loss(Y[test], f["C"]) for k, f in fits.items()}
    day = ts[test] // DAY
    out = {"fits": {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in f.items() if kk != "C"}
                    for k, f in fits.items()}, "n_train": int(train.sum()), "n_test": int(test.sum())}
    for b in ("exp", "none"):
        dd = loss[b] - loss["pow"]                                         # > 0: power law better
        u, inv = np.unique(day, return_inverse=True)
        agg = np.bincount(inv, weights=dd) / np.bincount(inv)
        out[f"pow_vs_{b}"] = C.dm(agg)
    out["paths"] = {k: f["C"].tolist() for k, f in fits.items()}
    out["ybar_test"] = Y[test].mean(0).tolist()
    return out


def class_eval(Y: np.ndarray, ts: np.ndarray) -> dict:
    is_ev = ts + 72 * H < CUT_MS
    ho_ev = ts >= CUT_MS
    mi = month_idx(ts)
    res = {}
    # IS: 2-fold by alternating months, purged 3 days around month boundaries
    folds = []
    month_start = mi.astype("datetime64[M]").astype("datetime64[ms]").astype(np.int64)
    month_end = (mi + 1).astype("datetime64[M]").astype("datetime64[ms]").astype(np.int64)
    near = (ts - month_start < EMB) | (month_end - ts < EMB)
    losses = {"exp": [], "none": []}
    days = []
    for par in (0, 1):
        te = is_ev & (mi % 2 == par) & ~near
        tr = is_ev & (mi % 2 != par)
        if te.sum() < 10 or tr.sum() < 10:
            continue
        r = compare(Y, ts, tr, te)
        folds.append({k: v for k, v in r.items() if k not in ("paths", "ybar_test")})
        ybar = Y[tr].mean(0)
        f = {k: fit_path(ybar, k) for k in ("pow", "exp", "none")}
        lp = event_loss(Y[te], f["pow"]["C"])
        for b in ("exp", "none"):
            losses[b].append(event_loss(Y[te], f[b]["C"]) - lp)
        days.append(ts[te] // DAY)
    if days:
        day = np.concatenate(days)
        u, inv = np.unique(day, return_inverse=True)
        res["is"] = {}
        for b in ("exp", "none"):
            dd = np.concatenate(losses[b])
            agg = np.bincount(inv, weights=dd) / np.bincount(inv)
            res["is"][f"pow_vs_{b}"] = C.dm(agg)
        a, b_ = res["is"]["pow_vs_exp"], res["is"]["pow_vs_none"]
        res["is"]["cell"] = {"mean": min(a["mean"], b_["mean"]), "p_gt": max(a["p_gt"], b_["p_gt"]),
                             "p_lt": min(a["p_lt"], b_["p_lt"]), "n": a["n"]}
        res["is_folds"] = folds
    full = compare(Y, ts, is_ev, ho_ev) if ho_ev.sum() >= 10 else None
    if full:
        a, b_ = full["pow_vs_exp"], full["pow_vs_none"]
        full["cell"] = {"mean": min(a["mean"], b_["mean"]), "p_gt": max(a["p_gt"], b_["p_gt"]),
                        "p_lt": min(a["p_lt"], b_["p_lt"]), "n": a["n"]}
        res["ho"] = full
    # all-IS fit descriptives
    if is_ev.sum() >= 10:
        ybar = Y[is_ev].mean(0)
        f = {k: fit_path(ybar, k) for k in ("pow", "exp")}
        res["is_fit"] = {k: {"par": f[k]["par"], "c": f[k]["c"], "half_life": half_life(f[k]["C"]),
                             "C72": float(f[k]["C"][-1])} for k in f}
        res["is_fit"]["ybar"] = ybar.tolist()
        res["n_is"], res["n_ho"] = int(is_ev.sum()), int(ho_ev.sum())
    return res


def run() -> dict:
    codes, names, d0 = tiers()
    ev = []
    for i, s in enumerate(names):
        if "SPY" in s.upper():
            continue
        if not np.isin(codes[i], (1, 2, 3)).any():
            continue
        ev += shock_events(s, codes[i], d0)
    refuse_spy([e[0] for e in ev])
    print("price events", len(ev), flush=True)
    nev = news_events()
    print("news events", len(nev), flush=True)
    out: dict = {"classes": {}}
    for cl, rows in (("T1", [e for e in ev if e[2] == 1]), ("T2", [e for e in ev if e[2] == 2]),
                     ("T3", [e for e in ev if e[2] == 3]), ("news", nev)):
        if not rows:
            continue
        Y = np.array([e[3] for e in rows])
        ts = np.array([e[1] for e in rows])
        out["classes"][cl] = class_eval(Y, ts)
        out["classes"][cl]["n_events"] = len(rows)
        out["classes"][cl]["n_symbols"] = len({e[0] for e in rows})
        print(cl, len(rows), flush=True)
    # half-life by unit (symbol x tier) on IS events, power-law fit per unit
    units = {}
    for sym, t, tier, y in ev:
        if t + 72 * H < CUT_MS:
            units.setdefault((sym, tier), []).append(y)
    hl = {1: [], 2: [], 3: []}
    hl_rows = []
    for (sym, tier), ys in units.items():
        if len(ys) >= 30:
            f = fit_path(np.mean(ys, 0), "pow")
            h = half_life(f["C"])
            hl_rows.append({"sym": sym, "tier": tier, "n": len(ys), "alpha": f["par"], "c": f["c"], "half_life": h})
            if np.isfinite(h):
                hl[tier].append(h)
    out["half_life_units"] = hl_rows
    out["jt"] = jonckheere([np.array(hl[k]) for k in (1, 2, 3)]) if all(len(hl[k]) for k in (1, 2, 3)) else None
    # holdout replication of the ordering (units with >= 10 holdout events)
    unh = {}
    for sym, t, tier, y in ev:
        if t >= CUT_MS:
            unh.setdefault((sym, tier), []).append(y)
    hh = {1: [], 2: [], 3: []}
    for (sym, tier), ys in unh.items():
        if len(ys) >= 10:
            h = half_life(fit_path(np.mean(ys, 0), "pow")["C"])
            if np.isfinite(h):
                hh[tier].append(h)
    out["jt_holdout"] = jonckheere([np.array(hh[k]) for k in (1, 2, 3)]) if all(len(hh[k]) for k in (1, 2, 3)) else None
    out.update(verdict(out))
    C.save_json("decay.json", out)
    return out


def verdict(out: dict) -> dict:
    cl = [c for c in ("T1", "T2", "T3", "news") if c in out["classes"]]
    p = C.holm([out["classes"][c]["is"]["cell"]["p_gt"] if "is" in out["classes"][c] else np.nan for c in cl])
    win = [c for c, x in zip(cl, p) if x == x and x < 0.05]
    p_none = C.holm([out["classes"][c]["is"]["pow_vs_none"]["p_gt"] if "is" in out["classes"][c] else np.nan for c in cl])
    none_beaten = [c for c, x in zip(cl, p_none) if x == x and x < 0.05]
    ho_keep = [c for c in cl if "ho" in out["classes"][c] and out["classes"][c]["ho"]["cell"]["mean"] > 0]
    jt_ok = bool(out.get("jt") and out["jt"]["p_inc"] < 0.05)
    half = len(cl) / 2
    is_ok = len(win) >= half and jt_ok
    if is_ok:
        v_is = "supports"
    elif len(none_beaten) < half:
        v_is = "contradicts"
    else:
        v_is = "inconclusive"
    p_none_ho = C.holm([out["classes"][c]["ho"]["pow_vs_none"]["p_gt"] if "ho" in out["classes"][c] else np.nan for c in cl])
    none_beaten_ho = [c for c, x in zip(cl, p_none_ho) if x == x and x < 0.05]
    if is_ok and len(ho_keep) >= half:
        v_ho = "supports"
    elif v_is == "contradicts" and len(none_beaten_ho) < half:
        v_ho = "contradicts"
    else:
        v_ho = "inconclusive"
    return {"none_beaten_ho": none_beaten_ho, "holm_ho_vs_none": dict(zip(cl, p_none_ho)),"holm_is_cell": dict(zip(cl, p)), "holm_is_vs_none": dict(zip(cl, p_none)), "is_win": win,
            "none_beaten": none_beaten, "ho_keep": ho_keep, "jt_ok": jt_ok,
            "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.parse_args(argv)
    print(run()["verdict"])


if __name__ == "__main__":
    main()
