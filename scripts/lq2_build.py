"""LQ2 builder: liquidation heatmap v2 for every liquid Bybit USDT crypto perp (public REST only, research; no orders).

    # refresh the site (uses the frozen calibration in data/research/lq2/calib.json if present)
    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 2500 --slots heavy --name LQ2 -- \
        .venv/Scripts/python.exe scripts/lq2_build.py
    # calibration + registered tests H-LQ2-1..5 (one-off; writes calib.json and results.json), then the site
    ... scripts/lq2_build.py --calibrate

Outputs (data/research/lq2/): cache/<SYM>.npz (hourly klines, OI, account ratio), universe.json, calib.json,
results.json, site/index.html, site/index.json, site/data/<SYM>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_trader.research import lq2  # noqa: E402

OUT = ROOT / "data" / "research" / "lq2"
CACHE = OUT / "cache"
SITE = OUT / "site"
PAGE_SRC = ROOT / "src" / "ai_trader" / "research" / "lq2_site" / "index.html"
LAKE = ROOT / "data" / "lake"
H = lq2.HOUR
HIST_START = int(datetime(2026, 5, 1, tzinfo=UTC).timestamp() * 1000)
FIT_START = int(datetime(2026, 11, 8, tzinfo=UTC).timestamp() * 1000)
SPLIT = int(datetime(2026, 11, 20, tzinfo=UTC).timestamp() * 1000)
CUTOFF = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
WARM_DAYS, SHOW_DAYS, BAND = 15, 30, 0.20
REFRESH_WARM_DAYS = 45
GAMMAS = (0.0, 0.5, 1.0, 2.0)
MIN_EVENTS, MIN_LIQ_HOURS, COV_MIN = 150, 25, 0.9


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- recorded liquidations and coverage

def recorded(start_ms: int) -> tuple[dict, dict, dict]:
    """Hourly recorded notional per (sym, hour, side), event counts, raw events (for dots) and coverage per (sym, hour)."""
    con = duckdb.connect()
    con.sql("SET threads TO 2")
    con.sql("SET memory_limit = '450MB'")
    liq = f"read_parquet('{(LAKE / 'liquidations').as_posix()}/**/*.parquet', hive_partitioning=true, union_by_name=true)"
    rows = con.sql(f"SELECT symbol, epoch_ms(event_ts) AS ms, side, price, size FROM {liq} WHERE epoch_ms(event_ts) >= {start_ms}").fetchall()
    ev: dict[str, list] = {}
    for s, ms, side, p, q in rows:
        ev.setdefault(s, []).append((int(ms), 0 if side == "long" else 1, float(p), float(p) * float(q)))
    dirs = sorted((LAKE / "flow_3s" / "venue=bybit" / "category=linear").glob("date=*"))
    d0 = datetime.fromtimestamp(start_ms / 1000, UTC).strftime("%Y-%m-%d")
    files = [f.as_posix() for d in dirs if d.name[5:] >= d0 for f in d.glob("*.parquet")]
    cov: dict[str, dict[int, float]] = {}
    if files:
        flist = "[" + ",".join("'" + f + "'" for f in files) + "]"
        q = (f"SELECT symbol, (epoch_ms(event_ts) // {H}) * {H} AS h, count(*) AS n "
             f"FROM read_parquet({flist}, union_by_name=true) GROUP BY 1, 2")
        for s, h, n in con.sql(q).fetchall():
            cov.setdefault(s, {})[int(h)] = min(1.0, n / 1200.0)
    return ev, cov, {s: len(v) for s, v in ev.items()}


def hourly_y(events: list, hours: np.ndarray) -> np.ndarray:
    y = np.zeros((hours.size, 2))
    if not events:
        return y
    pos = {int(h): i for i, h in enumerate(hours)}
    for ms, side, _p, usd in events:
        i = pos.get(ms // H * H)
        if i is not None:
            y[i, side] += usd
    return y


# ---------------------------------------------------------------- per-symbol state hooks

def loghist(state: tuple, w: np.ndarray, price: float) -> tuple[np.ndarray, np.ndarray]:
    k0, k1 = math.floor(math.log(price * (1 - BAND)) / lq2.LOGBIN), math.ceil(math.log(price * (1 + BAND)) / lq2.LOGBIN)
    edges = np.exp(np.arange(k0, k1 + 1) * lq2.LOGBIN)
    return lq2.hist_state(state, w, edges), np.sqrt(edges[:-1] * edges[1:])


def run_symbol(sym: str, d: dict, meta: dict, disp: dict, research: dict | None, ev: list, cov: dict) -> dict:
    """One γ=disp['gamma'] simulation with hooks for the display grid and, in research mode, H-LQ2-4 / H-LQ2-5 rows."""
    ts, n = d["ts"], d["ts"].size
    last = float(d["close"][-1])
    binw = lq2.nice_bin(last, BAND)
    lo_e = math.floor(last * (1 - BAND) / binw) * binw
    nb = int(math.ceil((last * (1 + BAND) - lo_e) / binw))
    edges = lo_e + binw * np.arange(nb + 1)
    show0 = max(0, n - SHOW_DAYS * 24)
    wd, kd = disp["w"], disp["k"]
    gl = np.zeros((n - show0, nb))
    gs = np.zeros((n - show0, nb))
    res: dict = {"b_rows": [], "c_rows": []}
    hooks = set(range(show0 + 1, n))
    b_from = c_from = n
    if research is not None:
        b_from = int(np.searchsorted(ts, FIT_START))
        hooks |= set(range(b_from, n))
        c_from = int(np.searchsorted(ts, ts[0] + WARM_DAYS * lq2.DAY))
        hooks |= {i for i in range(max(c_from, 169), n - 24) if (ts[i] // H) % 8 == 0}
    lr = np.diff(np.log(d["close"]), prepend=np.nan)
    hi_f = np.full(n, np.nan)
    lo_f = np.full(n, np.nan)
    if research is not None and n > 24:
        from numpy.lib.stride_tricks import sliding_window_view
        hi_f[: n - 23] = sliding_window_view(d["high"], 24).max(axis=1)
        lo_f[: n - 23] = sliding_window_view(d["low"], 24).min(axis=1)
    wa, wf = lq2.ASSUMED, (research or {}).get("w_fit", lq2.ASSUMED)

    def hook(i, L, S):
        if i > show0 and i <= n:
            r = i - 1 - show0
            gl[r] = lq2.hist_state(L, wd, edges, kd)
            gs[r] = lq2.hist_state(S, wd, edges, kd)
        if research is None or i >= n:
            return
        if i >= b_from:                                               # H-LQ2-4: state at the start of hour i
            o = float(d["open"][i])
            row = [i, o, float(d["low"][i]), float(d["high"][i])]
            for w in (wa, wf):
                hl, cen = loghist(L, w, o)
                hs, _ = loghist(S, w, o)
                below = cen < o
                trav_l = below & (cen >= d["low"][i])
                trav_s = (~below) & (cen <= d["high"][i])
                row += [float(hl[trav_l].max()) if trav_l.any() else 0.0, float(hs[trav_s].max()) if trav_s.any() else 0.0,
                        np.concatenate([hl[below], hs[~below]])]
            res["b_rows"].append(row)
        if i >= c_from and i >= 169 and i < n - 24 and (ts[i] // H) % 8 == 0:   # H-LQ2-5 origin
            p0 = float(d["close"][i - 1])
            sig = float(np.nanstd(lr[i - 168:i], ddof=1))
            if not np.isfinite(sig) or sig <= 0:
                return
            hl, cen = loghist(L, wa, p0)
            hs, _ = loghist(S, wa, p0)
            below = cen < p0
            vals = np.where(below, hl, hs)
            pos = vals[vals > 0]
            if pos.size < 5:
                return
            thr = float(np.quantile(pos, 0.95))
            dist = np.abs(np.log(cen / p0))
            sel = (dist >= 0.0025) & (dist <= 0.10)
            touched = np.where(below, lo_f[i] <= cen, hi_f[i] >= cen)
            z = dist / (sig * math.sqrt(24))
            res["c_rows"].append((int(ts[i]), z[sel].astype(np.float32), (vals[sel] >= thr) & (vals[sel] > 0), touched[sel]))

    lq2.simulate(d, meta["mmr"], meta["max_lev"], disp["gamma"], hook=hook, hook_at=np.array(sorted(hooks), dtype=np.int64))
    res.update({"edges": edges, "binw": binw, "nb": nb, "last": last, "show0": show0, "gl": gl, "gs": gs})
    return res


# ---------------------------------------------------------------- site files

def fmt_price(p: float, binw: float) -> float:
    dec = max(0, -math.floor(math.log10(binw)) + 1)
    return round(p, dec)


def write_symbol(sym: str, d: dict, r: dict, meta: dict, disp: dict, ev: list, cov: dict, fitq: dict) -> dict:
    ts, show0, edges, binw, nb, last = d["ts"], r["show0"], r["edges"], r["binw"], r["nb"], r["last"]
    hours = ts[show0:]
    GL, GS = r["gl"] / 1000.0, r["gs"] / 1000.0
    encL, encS = lq2.encode_grid(lq2.round_sig(GL)), lq2.encode_grid(lq2.round_sig(GS))
    nowL, nowS = np.round(GL[-1]).astype(int), np.round(GS[-1]).astype(int)
    centers = (edges[:-1] + edges[1:]) / 2
    below = centers < last
    cumL = np.where(below, np.cumsum(nowL[::-1])[::-1], 0)
    cumS = np.where(~below, np.cumsum(nowS), 0)
    dots: dict = {}
    t0 = int(hours[0])
    for ms, side, p, usd in ev:
        hh = (ms - t0) // H
        if 0 <= hh < hours.size and edges[0] <= p < edges[-1]:
            k = (int(hh), int((p - edges[0]) // binw), side)
            dots[k] = dots.get(k, 0.0) + usd / 1000
    obs = [[h, b, "L" if s == 0 else "S", round(u, 1)] for (h, b, s), u in sorted(dots.items())]
    covs = "".join(str(min(9, int(round(9 * cov.get(int(h), 0.0))))) for h in hours)
    prof = np.where(below, nowL, nowS).astype(float)
    mx = float(prof.max()) if prof.size else 0.0
    thr = 0.25 * mx
    cl = (lq2.clusters_from_profile(nowL.astype(float), centers, last, "long", thr, edges)
          + lq2.clusters_from_profile(nowS.astype(float), centers, last, "short", thr, edges))
    above = sorted([c for c in cl if c["side"] == "short"], key=lambda c: c["dist"])
    belowc = sorted([c for c in cl if c["side"] == "long"], key=lambda c: -c["dist"])
    big_a = max(above, key=lambda c: c["usd"], default=None)
    big_b = max(belowc, key=lambda c: c["usd"], default=None)

    def cj(c):
        return None if c is None else {"price": fmt_price(c["peak_price"], binw), "dist": round(c["dist"], 4), "usd_k": round(c["usd"])}

    doc = {
        "symbol": sym, "as_of": int(ts[-1] + H), "t0": t0, "nh": int(hours.size), "lo": fmt_price(float(edges[0]), binw / 100),
        "bin": binw, "nb": nb, "last": last, "mmr": meta["mmr"], "max_lev": meta["max_lev"],
        "fit": fitq, "mix": [round(float(x), 4) for x in disp["w"]], "grid": lq2.GRID.astype(int).tolist(), "scale": disp["k"],
        "gamma": disp["gamma"], "long": encL, "short": encS, "nowL": nowL.tolist(), "nowS": nowS.tolist(),
        "cumL": cumL.tolist(), "cumS": cumS.tolist(),
        "close": [fmt_price(x, binw / 100) for x in d["close"][show0:]], "high": [fmt_price(x, binw / 100) for x in d["high"][show0:]],
        "low": [fmt_price(x, binw / 100) for x in d["low"][show0:]], "obs": obs, "n_obs": len(ev), "cov": covs,
        "hist_days": round(ts.size / 24, 1),
    }
    p = SITE / "data" / f"{sym}.json"
    p.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    return {"s": sym, "last": last, "bin": binw, "turnover": round(meta["turnover24h"]), "turnover7d": round(meta.get("turnover7d_avg", 0.0)), "fit": fitq.get("status"),
            "rho": fitq.get("rho_test"), "n_obs": len(ev), "near_above": cj(above[0] if above else None),
            "near_below": cj(belowc[0] if belowc else None), "big_above": cj(big_a), "big_below": cj(big_b),
            "sum5_long_k": int(nowL[below & (centers >= last * 0.95)].sum()), "sum5_short_k": int(nowS[(~below) & (centers <= last * 1.05)].sum()),
            "bytes": p.stat().st_size}


# ---------------------------------------------------------------- calibration and tests

def build_symdata(sym: str, d: dict, meta: dict, gamma: float, ev: list, cov: dict, t_from: int) -> lq2.SymData | None:
    sim = lq2.simulate(d, meta["mmr"], meta["max_lev"], gamma)
    i0 = int(np.searchsorted(d["ts"], t_from))
    hours = d["ts"][i0:]
    y = hourly_y(ev, hours)
    c = np.array([cov.get(int(h), 0.0) for h in hours])
    e = np.stack([np.log(d["open"][i0:] / d["low"][i0:]), np.log(d["high"][i0:] / d["open"][i0:])], axis=1)
    return lq2.SymData(sym=sym, y=y, X=sim.X[i0:], c=c, e=e, hour=hours, norm=1.0)


def subset(sd: lq2.SymData, mask: np.ndarray, norm: float) -> lq2.SymData:
    return lq2.SymData(sym=sd.sym, y=sd.y[mask] / norm, X=sd.X[mask] / norm, c=sd.c[mask], e=sd.e[mask], hour=sd.hour[mask], norm=norm)


def base_sims(syms: list[str], hist: dict, uni: dict, ev: dict, cov: dict) -> dict:
    return {g: {s: build_symdata(s, hist[s], uni[s], g, ev.get(s, []), cov.get(s, {}), FIT_START) for s in syms} for g in GAMMAS}


def calibrate(syms: list[str], base: dict, cov_min: float = COV_MIN) -> dict:
    from scipy.stats import spearmanr
    out: dict = {"gammas": {}, "cov_min": cov_min}
    fit_sets, test_sets = {}, {}
    for g in GAMMAS:
        F, T = [], []
        for s in syms:
            sd = base[g][s]
            fm = (sd.hour < SPLIT) & (sd.c >= cov_min)
            tm = (sd.hour >= SPLIT) & (sd.c >= cov_min)
            norm = float(sd.y[fm].mean()) if fm.any() and sd.y[fm].mean() > 0 else 1.0
            F.append(subset(sd, fm, norm))
            T.append(subset(sd, tm, norm))
        fit_sets[g], test_sets[g] = F, T
    # assumed mix (gamma 0): per-symbol k, b
    F0, T0 = fit_sets[0.0], test_sets[0.0]
    ab_assumed = {sd.sym: lq2.fit_symbol_ab(np.einsum("hls,l->hs", sd.X, lq2.ASSUMED), sd.y, sd.c) for sd in F0}
    # move-only: mu = c (a e + b)
    ab_move = {sd.sym: lq2.fit_symbol_ab(sd.e, sd.y, sd.c) for sd in F0}
    fits = {}
    for g in GAMMAS:
        best = None
        for w0 in (lq2.ASSUMED + 1e-3, np.full(lq2.GRID.size, 1 / lq2.GRID.size)):
            w, params, loss = lq2.fit_pooled(fit_sets[g], lq2.weights_on_grid(w0))
            if best is None or loss < best[2]:
                best = (w, params, loss)
        fits[g] = best
        out["gammas"][str(g)] = {"w": best[0].round(4).tolist(), "fit_loss": best[2]}
        log("gamma", g, "w", np.round(best[0], 3).tolist(), "FIT loss", round(best[2], 2))
    loss_assumed_fit = sum(lq2.tweedie_dev(sd.y, lq2.predict(sd, lq2.ASSUMED, *ab_assumed[sd.sym])).sum() for sd in F0)
    out["fit_loss_assumed"] = float(loss_assumed_fit)
    g_sel = min(GAMMAS, key=lambda g: fits[g][2])
    out["gamma_selected"] = g_sel

    def per_hour(T, pred):
        """Sum of deviances per TEST hour over symbols and sides, plus pooled (mu, y, day) arrays."""
        acc: dict[int, float] = {}
        mus, ys, days, syms_ = [], [], [], []
        for sd in T:
            mu = pred(sd)
            dv = lq2.tweedie_dev(sd.y, mu).sum(axis=1)
            for h, v in zip(sd.hour, dv, strict=True):
                acc[int(h)] = acc.get(int(h), 0.0) + float(v)
            mus.append(mu.ravel())
            ys.append(sd.y.ravel())
            days.append(np.repeat(sd.hour // lq2.DAY, 2))
            syms_ += [sd.sym] * (2 * sd.hour.size)
        return acc, np.concatenate(mus), np.concatenate(ys), np.concatenate(days), np.array(syms_)

    w0, p0, _ = fits[0.0]
    pa = per_hour(T0, lambda sd: lq2.predict(sd, lq2.ASSUMED, *ab_assumed[sd.sym]))
    pf = per_hour(T0, lambda sd: lq2.predict(sd, w0, *p0[sd.sym]))
    pm = per_hour(T0, lambda sd: sd.c[:, None] * (ab_move[sd.sym][0] * sd.e + ab_move[sd.sym][1]))
    hrs = sorted(pa[0])

    def dm(a, b):
        return lq2.dm_test(np.array([a[0][h] - b[0][h] for h in hrs]))

    def boot_rho(a, b, B=2000, seed=20261129):
        rng = np.random.default_rng(seed)
        ud = np.unique(a[3])
        idx = [np.flatnonzero(a[3] == u) for u in ud]
        diffs = np.empty(B)
        for i in range(B):
            pick = np.concatenate([idx[j] for j in rng.integers(0, ud.size, ud.size)])
            diffs[i] = spearmanr(b[1][pick], b[2][pick])[0] - spearmanr(a[1][pick], a[2][pick])[0]
        return [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]

    rho = {k: float(spearmanr(v[1], v[2])[0]) for k, v in (("assumed", pa), ("fitted", pf), ("move_only", pm))}
    dev = {k: float(sum(v[0].values()) / max(len(v[1]), 1)) for k, v in (("assumed", pa), ("fitted", pf), ("move_only", pm))}
    h1 = dm(pa, pf)
    h1["rho_diff_ci95"] = boot_rho(pa, pf)
    h2 = dm(pm, pf)
    out["test"] = {"n_hours": len(hrs), "n_obs": int(pa[1].size), "rho": rho, "mean_dev": dev, "H1_dm": h1, "H2_dm": h2,
                   "fit_loss": {"assumed": float(loss_assumed_fit), "fitted": fits[0.0][2]}}
    if g_sel > 0:
        wg, pg, _ = fits[g_sel]
        pg_ = per_hour(test_sets[g_sel], lambda sd: lq2.predict(sd, wg, *pg[sd.sym]))
        out["test"]["H3_dm"] = dm(pf, pg_)
        out["test"]["rho"]["gamma_sel"] = float(spearmanr(pg_[1], pg_[2])[0])
    # per-symbol quality on TEST
    per = {}
    for sd in T0:
        m = sd.hour.size
        if m < 5:
            per[sd.sym] = {"test_hours": int(m)}
            continue
        ya = lq2.predict(sd, lq2.ASSUMED, *ab_assumed[sd.sym])
        yf = lq2.predict(sd, w0, *p0[sd.sym])
        da, df = lq2.tweedie_dev(sd.y, ya).sum(), lq2.tweedie_dev(sd.y, yf).sum()
        ra = spearmanr(ya.ravel(), sd.y.ravel())[0] if sd.y.any() else float("nan")
        rf = spearmanr(yf.ravel(), sd.y.ravel())[0] if sd.y.any() else float("nan")
        per[sd.sym] = {"test_hours": int(m), "dev_ratio_fit_vs_assumed": float(df / da) if da > 0 else None,
                       "rho_assumed": None if not np.isfinite(ra) else round(float(ra), 3),
                       "rho_fitted": None if not np.isfinite(rf) else round(float(rf), 3),
                       "k_fit": p0[sd.sym][0], "b_fit": p0[sd.sym][1], "norm_usd": sd.norm}
    out["per_symbol"] = per
    out["w_fit"] = w0.tolist()
    out["params_fit"] = {s: list(v) for s, v in p0.items()}
    out["ab_assumed"] = {s: list(v) for s, v in ab_assumed.items()}
    return out


def test_b(rows_by_sym: dict, hist: dict, ev: dict, cov: dict, which: int, period: tuple[int, int]) -> dict:
    """H-LQ2-4: event hours (trade through a bin >= T_s) vs placebo hours (no bin >= T_s), nearest ln excursion."""
    diffs, days, ratios_e, ratios_p = [], [], [], []
    off = 4 + 3 * which
    for s, rows in rows_by_sym.items():
        d = hist[s]
        allpos = np.concatenate([r[off + 2][r[off + 2] > 0] for r in rows]) if rows else np.zeros(0)
        if allpos.size < 50:
            continue
        T = float(np.quantile(allpos, 0.95))
        y = hourly_y(ev.get(s, []), d["ts"])
        cs = cov.get(s, {})
        for side in (0, 1):
            ev_rows, pl_rows = [], []
            for r in rows:
                i, o, lo, hi = r[0], r[1], r[2], r[3]
                t = int(d["ts"][i])
                if not (period[0] <= t < period[1]):
                    continue
                c = cs.get(t, 0.0)
                if c < COV_MIN:
                    continue
                e = math.log(o / lo) if side == 0 else math.log(hi / o)
                if e < 0.001:
                    continue
                out_ = math.log1p(y[i, side] / 1000 / c)
                (ev_rows if r[off + side] >= T else pl_rows).append((math.log(e), out_, t, y[i, side] / c))
            if not ev_rows or not pl_rows:
                continue
            pe = np.array([p[0] for p in pl_rows])
            for le, oe, t, usd in ev_rows:
                j = int(np.argmin(np.abs(pe - le)))
                if abs(pe[j] - le) > 0.25:
                    continue
                diffs.append(oe - pl_rows[j][1])
                days.append(t // lq2.DAY)
                ratios_e.append(usd)
                ratios_p.append(pl_rows[j][3])
    diffs, days = np.array(diffs), np.array(days)
    if diffs.size < 30:
        return {"n": int(diffs.size), "verdict_input": "too few"}
    bt = lq2.block_boot_mean(diffs, days, B=4000)
    bt["usd_ratio_event_over_placebo"] = float(np.sum(ratios_e) / max(np.sum(ratios_p), 1e-9))
    bt["median_diff"] = float(np.median(diffs))
    bt["share_positive"] = float((diffs > 0).mean())
    return bt


def test_c(rows_by_sym: dict) -> dict:
    """H-LQ2-5: z-matched touch-rate difference, cluster vs non-cluster levels, per segment, day-block bootstrap."""
    from scipy.stats import norm
    out = {}
    zb_edges = np.arange(0, 3.0001, 0.25)
    nz = zb_edges.size - 1
    for seg, cond in (("llm_in_sample", lambda t: t < CUTOFF), ("clean_holdout", lambda t: t >= CUTOFF)):
        agg: dict[int, np.ndarray] = {}                                # day -> [nz, 2 (cluster), 3 (n, touched, rp)]
        for rows in rows_by_sym.values():
            for t, z, isc, tch in rows:
                if not cond(t):
                    continue
                k = np.digitize(z, zb_edges) - 1
                ok = (k >= 0) & (k < nz) & (z > 0)
                if not ok.any():
                    continue
                a = agg.setdefault(t // lq2.DAY, np.zeros((nz, 2, 3)))
                kk, cc = k[ok], isc[ok].astype(int)
                np.add.at(a, (kk, cc, 0), 1)
                np.add.at(a, (kk, cc, 1), tch[ok].astype(float))
                np.add.at(a, (kk, cc, 2), 2 * (1 - norm.cdf(z[ok])))
        if not agg:
            out[seg] = {"n_days": 0}
            continue
        days = sorted(agg)
        A = np.stack([agg[d] for d in days])

        def stat(S):
            n_c, t_c, n_n, t_n = S[:, 1, 0], S[:, 1, 1], S[:, 0, 0], S[:, 0, 1]
            ok = (n_c > 0) & (n_n > 0)
            w = n_c[ok] / n_c[ok].sum()
            return float((w * (t_c[ok] / n_c[ok] - t_n[ok] / n_n[ok])).sum())

        tot = A.sum(axis=0)
        D = stat(tot)
        rng = np.random.default_rng(20261129)
        bs = np.array([stat(A[rng.integers(0, len(days), len(days))].sum(axis=0)) for _ in range(2000)])
        out[seg] = {"D": D, "p_one_sided": float((bs <= 0).mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                    "n_days": len(days), "n_cluster_levels": int(tot[:, 1, 0].sum()), "n_other_levels": int(tot[:, 0, 0].sum()),
                    "touch_rate_cluster": float(tot[:, 1, 1].sum() / max(tot[:, 1, 0].sum(), 1)),
                    "touch_rate_other": float(tot[:, 0, 1].sum() / max(tot[:, 0, 0].sum(), 1)),
                    "reflection_pred_cluster": float(tot[:, 1, 2].sum() / max(tot[:, 1, 0].sum(), 1)),
                    "reflection_pred_other": float(tot[:, 0, 2].sum() / max(tot[:, 0, 0].sum(), 1))}
    return out


def _validation_summary(results: dict | None) -> dict | None:
    if not results:
        return None
    b, c = results.get("H-LQ2-4", {}), results.get("H-LQ2-5", {})
    return {"b": {k: b.get(k) for k in ("n", "mean", "p_one_sided", "usd_ratio_event_over_placebo", "share_positive")},
            "c": {seg: {k: v.get(k) for k in ("D", "p_one_sided", "ci95", "touch_rate_cluster", "touch_rate_other", "n_days")}
                  for seg, v in c.items()}}


def verdicts(calib: dict | None, results: dict | None) -> dict:
    """Registered success rules of H-LQ2-1..5 applied to the stored numbers."""
    out: dict = {}
    if calib:
        t = calib["test"]

        def dmv(d, extra=True):
            if not np.isfinite(d.get("p_one_sided", np.nan)):
                return "inconclusive"
            if d["p_one_sided"] < 0.05 and extra:
                return "supports"
            return "contradicts" if d["p_opposite"] < 0.05 else "inconclusive"

        out["H-LQ2-1"] = dmv(t["H1_dm"], t["rho"]["fitted"] > t["rho"]["assumed"])
        out["H-LQ2-2"] = dmv(t["H2_dm"])
        out["H-LQ2-3"] = dmv(t["H3_dm"]) if calib.get("gamma_selected", 0) > 0 and "H3_dm" in t else "inconclusive"
    if results:
        b = results.get("H-LQ2-4", {})
        if b.get("n", 0) < 30 or "p_one_sided" not in b:
            out["H-LQ2-4"] = "inconclusive"
        else:
            out["H-LQ2-4"] = "supports" if b["p_one_sided"] < 0.05 else "contradicts" if b["upper95_2s"] < 0 else "inconclusive"
        c = results.get("H-LQ2-5", {})
        ch, li = c.get("clean_holdout", {}), c.get("llm_in_sample", {})
        if "D" not in ch:
            out["H-LQ2-5"] = "inconclusive"
        elif ch["D"] > 0 and ch["p_one_sided"] < 0.05 and li.get("D", -1) > 0:
            out["H-LQ2-5"] = "supports"
        else:
            out["H-LQ2-5"] = "contradicts" if ch["ci95"][1] < 0 else "inconclusive"
    return out


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true", help="fit the mix and run the registered tests H-LQ2-1..5")
    ap.add_argument("--symbols", default="", help="comma list to restrict (debug)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-turnover", type=float, default=20e6, help="display universe turnover floor in USD (tests: 20e6)")
    ap.add_argument("--universe", choices=("24h", "7d"), default="7d",
                    help="liquidity rule: '24h' = registered test universe (24h turnover >= $20M); '7d' = display universe "
                         "(max of 24h and 7-day mean daily turnover >= $20M). --calibrate always uses '24h'.")
    a = ap.parse_args()
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    now = int(time.time() * 1000)
    end = now // H * H
    log("universe")
    rule = "24h" if a.calibrate else a.universe
    uni_l = lq2.universe(min_turnover=20e6 if a.calibrate else a.min_turnover, rule=rule)
    if a.symbols:
        keep = set(a.symbols.split(","))
        uni_l = [u for u in uni_l if u["symbol"] in keep]
    uni = {u["symbol"]: u for u in uni_l}
    (OUT / "universe.json").write_text(json.dumps({"as_of": end, "rule": rule, "n": len(uni_l), "symbols": uni_l}, indent=1), encoding="utf-8")
    log("universe size", len(uni_l))
    start = HIST_START if a.calibrate else end - (SHOW_DAYS + REFRESH_WARM_DAYS) * lq2.DAY
    hist: dict = {}

    def fetch(s):
        try:
            return s, lq2.load_cached(s, CACHE, start, end)
        except Exception as e:                                          # keep going; the symbol is reported missing
            log("fetch failed", s, repr(e)[:200])
            return s, {}

    with ThreadPoolExecutor(a.workers) as ex:
        for s, d in ex.map(fetch, list(uni)):
            if d and d["ts"].size >= 72 and np.isfinite(d["oi"]).sum() >= 48:
                hist[s] = d
    log("history ok for", len(hist), "of", len(uni))
    ev, cov, nev = recorded(FIT_START if a.calibrate else end - SHOW_DAYS * lq2.DAY)
    log("recorded events", sum(nev.values()), "symbols", len(nev), "coverage symbols", len(cov))
    calib_p = OUT / "calib.json"
    calib = json.loads(calib_p.read_text(encoding="utf-8")) if calib_p.is_file() else None
    results: dict = {}
    if a.calibrate:
        cands = []
        for s in hist:
            e = [x for x in ev.get(s, []) if FIT_START <= x[0] < SPLIT]
            hrs = {x[0] // H * H for x in e if cov.get(s, {}).get(x[0] // H * H, 0) >= COV_MIN}
            if s in cov and len(e) >= MIN_EVENTS and len(hrs) >= MIN_LIQ_HOURS:
                cands.append(s)
        log("calibration symbols", len(cands))
        base = base_sims(cands, hist, uni, ev, cov)
        log("base simulations done")
        calib = calibrate(cands, base)
        sens = calibrate(cands, base, cov_min=0.5)
        calib["sensitivity_cov05"] = {"test": sens["test"], "w_fit": sens["w_fit"], "gamma_selected": sens["gamma_selected"]}
        calib["calibrated"] = cands
        calib["as_of"] = end
        h1 = calib["test"]["H1_dm"]
        calib["h1_supports"] = bool(h1["p_one_sided"] < 0.05 and calib["test"]["rho"]["fitted"] > calib["test"]["rho"]["assumed"])
        calib_p.write_text(json.dumps(calib, indent=1, default=float), encoding="utf-8")
        log("H1", json.dumps(calib["test"], default=float)[:900])
    use_fit = bool(calib and calib.get("h1_supports"))
    w_fit = np.array(calib["w_fit"]) if calib else lq2.ASSUMED
    calibrated = set(calib.get("calibrated", [])) if calib else set()
    research = {"w_fit": w_fit} if a.calibrate else None
    index_rows, b_rows, c_rows, b_rows_fit = [], {}, {}, {}
    for s in sorted(hist, key=lambda s: -uni[s]["turnover24h"]):
        d = hist[s]
        if s in calibrated and use_fit:
            k = float(calib["params_fit"][s][0])
            disp = {"w": w_fit, "k": k, "gamma": 0.0}
            pq = calib["per_symbol"].get(s, {})
            fitq = {"status": "calibrated", "rho_test": pq.get("rho_fitted"), "rho_assumed": pq.get("rho_assumed"),
                    "dev_ratio": pq.get("dev_ratio_fit_vs_assumed"), "k": round(k, 4)}
        else:
            disp = {"w": lq2.ASSUMED, "k": 1.0, "gamma": 0.0}
            pq = (calib or {}).get("per_symbol", {}).get(s, {})
            fitq = {"status": "assumed", "reason": ("calibration did not beat the assumed mix" if s in calibrated else
                                                    "uncalibrated: too few recorded liquidations" if (calib and s in cov) else "not calibrated yet" if not calib else
                                                    "uncalibrated: not in the collector set"),
                    "rho_test": pq.get("rho_assumed")}
        r = run_symbol(s, d, uni[s], disp, research, ev.get(s, []), cov.get(s, {}))
        if research is not None:
            b_rows[s] = r["b_rows"]
            if s in cov:
                b_rows_fit[s] = r["b_rows"]
            c_rows[s] = r["c_rows"]
        evs = [x for x in ev.get(s, []) if x[0] >= int(d["ts"][r["show0"]])]
        index_rows.append(write_symbol(s, d, r, uni[s], disp, evs, cov.get(s, {}), fitq))
    if a.calibrate:
        log("tests b / c")
        in_cov = {s: v for s, v in b_rows.items() if s in cov}
        results["H-LQ2-4"] = test_b(in_cov, hist, ev, cov, which=0, period=(FIT_START, end))
        results["H-LQ2-4_secondary_fitted_TEST"] = test_b(in_cov, hist, ev, cov, which=1, period=(SPLIT, end))
        results["H-LQ2-5"] = test_c(c_rows)
        results["calib_test"] = calib["test"]
        results["sensitivity_cov05"] = calib["sensitivity_cov05"]
        (OUT / "results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
        log("H4", json.dumps(results["H-LQ2-4"], default=float))
        log("H5", json.dumps(results["H-LQ2-5"], default=float))
    idx = {"as_of": end, "built": now, "n": len(index_rows), "universe_n": len(uni), "universe_rule": rule,
           "min_turnover": 20e6 if a.calibrate else a.min_turnover, "assumed_mix": lq2.ASSUMED.tolist(),
           "grid": lq2.GRID.astype(int).tolist(), "fitted_mix": (w_fit.round(4).tolist() if calib else None), "use_fitted": use_fit,
           "calib": ({"h1_supports": calib.get("h1_supports"), "rho": calib["test"]["rho"], "dm_p": calib["test"]["H1_dm"]["p_one_sided"],
                      "n_calibrated": len(calibrated), "split": SPLIT, "fit_start": FIT_START} if calib else None),
           "verdicts": verdicts(calib, results or (json.loads((OUT / "results.json").read_text(encoding="utf-8")) if (OUT / "results.json").is_file() else None)),
           "validation": _validation_summary(results or (json.loads((OUT / "results.json").read_text(encoding="utf-8")) if (OUT / "results.json").is_file() else None)),
           "symbols": index_rows}
    (SITE / "index.json").write_text(json.dumps(idx, separators=(",", ":"), default=float), encoding="utf-8")
    if PAGE_SRC.is_file():
        shutil.copyfile(PAGE_SRC, SITE / "index.html")
    sizes = [r["bytes"] for r in index_rows]
    log("site symbols", len(index_rows), "max KB", round(max(sizes) / 1024, 1) if sizes else 0, "total KB", round(sum(sizes) / 1024),
        "runtime s", round(time.time() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
