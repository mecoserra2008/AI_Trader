"""LQ2 builder: liquidation heatmap v2 for every liquid Bybit USDT crypto perp (public REST only, research; no orders).

    # refresh the site (uses the frozen refit in data/research/lq2/lq3_results.json, else calib.json, if present)
    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1100 --slots heavy --name LQ2 -- \
        .venv/Scripts/python.exe scripts/lq2_build.py [--site-dir DIR]
    # a plain refresh with a frozen refit also writes the descriptive calibration since the freeze (index.json 'oos', per
    # symbol 'oos'; not a registered test) and applies LIQGATE's print rule to the coverage strip. Note that desk/challenge.py
    # reads the newest data/research/lq2/site*/index.json as its LQ3 map.
    # calibration + registered tests H-LQ2-1..5 (one-off; writes calib.json and results.json), then the site
    ... scripts/lq2_build.py --calibrate
    # LQ3: level-matched Poisson refit of the mix + per-symbol k (H-LQ2-6) and the re-tests H-LQ2-1b..5b, then the site
    ... scripts/lq2_build.py --refit --retest --split 2026-11-29 [--site-dir DIR]

Outputs (data/research/lq2/): cache/<SYM>.npz (hourly klines, OI, account ratio), universe.json, calib.json,
results.json, lq3_results.json, site/index.html, site/index.json, site/data/<SYM>.json.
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

def recorded(start_ms: int, end_ms: int | None = None, as_of_ms: int | None = None,
             print_rule: bool = False) -> tuple[dict, dict, dict]:
    """Hourly recorded notional per (sym, hour, side), event counts, raw events (for dots) and coverage per (sym, hour).
    Point in time: liquidations through Lake.read_asof (known_ts <= as_of, latest revision per key, event_ts in
    [start, end)); coverage = distinct 3 s candles per symbol-hour of flow_3s with known_ts <= as_of, / 1200 (an aggregate
    query on the same files: a row-level read_asof of flow_3s would not fit the memory budget).
    Dedupe: repeated ingestions of a print (about 23 % of raw rows, reconnect replays) share the whole primary key
    (venue, symbol, event_ts, side, price, size) and differ only in known_ts, so read_asof returns each print once
    (checked 2026-12-29: 638,830 raw rows since 11-08 -> 491,156 rows, equal to the distinct keys).
    print_rule (LIQGATE's coverage rule, research/reports/liqgate_2026-12-29.md, applied per hour): an hour with no print on
    any symbol is unknown (coverage 0), even if flow_3s was recording. Used by plain refreshes only; --calibrate / --refit /
    --retest keep the registered flow_3s-only definition so the frozen fit and the registered tests reproduce."""
    from ai_trader.storage.lake import Lake
    as_of_ms = int(as_of_ms or time.time() * 1000)
    as_of = datetime.fromtimestamp(as_of_ms / 1000, UTC)
    lake = Lake()
    lake.con.execute("SET threads TO 2")
    lake.con.execute("SET memory_limit = '350MB'")
    df = lake.read_asof("liquidations", as_of, start=datetime.fromtimestamp(start_ms / 1000, UTC),
                        end=datetime.fromtimestamp(end_ms / 1000, UTC) if end_ms else None,
                        columns=["symbol", "event_ts", "side", "price", "size"])
    ev: dict[str, list] = {}
    if df.height:
        ms_col = df["event_ts"].dt.epoch("ms").to_list()
        for s, ms, side, p, q in zip(df["symbol"].to_list(), ms_col, df["side"].to_list(), df["price"].to_list(),
                                     df["size"].to_list(), strict=True):
            if s in lq2.EXCLUDE:
                continue
            ev.setdefault(s, []).append((int(ms), 0 if side == "long" else 1, float(p), float(p) * float(q)))
    dirs = sorted((LAKE / "flow_3s" / "venue=bybit" / "category=linear").glob("date=*"))
    d0 = datetime.fromtimestamp(start_ms / 1000, UTC).strftime("%Y-%m-%d")
    cov: dict[str, dict[int, float]] = {}
    con = lake.con
    hi_ms = end_ms or as_of_ms
    for dd in dirs:                                                   # one day at a time keeps DuckDB's memory small
        if dd.name[5:] < d0:
            continue
        files = [f.as_posix() for f in dd.glob("*.parquet")]
        if not files:
            continue
        flist = "[" + ",".join("'" + f + "'" for f in files) + "]"
        q = (f"SELECT symbol, (epoch_ms(event_ts) // {H}) * {H} AS h, count(DISTINCT event_ts) AS n "
             f"FROM read_parquet({flist}, union_by_name=true) WHERE epoch_ms(known_ts) <= {as_of_ms} "
             f"AND epoch_ms(event_ts) >= {start_ms} AND epoch_ms(event_ts) < {hi_ms} GROUP BY 1, 2")
        for s, h, n in con.sql(q).fetchall():
            cov.setdefault(s, {})[int(h)] = min(1.0, n / 1200.0)
    con.close()
    if print_rule:
        ph = {ms // H * H for rows in ev.values() for ms, *_ in rows}
        for s in cov:
            cov[s] = {h: (c if h in ph else 0.0) for h, c in cov[s].items()}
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


def run_symbol(sym: str, d: dict, meta: dict, disp: dict, research: dict | None, ev: list, cov: dict,
               c_start: int = 0) -> dict:
    """One γ=disp['gamma'] simulation with hooks for the display grid and, in research mode, H-LQ2-4 / H-LQ2-5 rows
    (H-LQ2-5 origins only from c_start on)."""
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
        c_from = int(np.searchsorted(ts, max(ts[0] + WARM_DAYS * lq2.DAY, c_start)))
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

    sim = lq2.simulate(d, meta["mmr"], meta["max_lev"], disp["gamma"], hook=hook, hook_at=np.array(sorted(hooks), dtype=np.int64))
    # the map's own liquidations per hour and side (USD at the trigger price): lots whose level price traded through, times
    # the display mix and scale k, i.e. the sum of the displayed levels crossed in that hour
    m_hour = disp["k"] * np.einsum("hls,l->hs", sim.X, np.asarray(disp["w"], float))
    res.update({"edges": edges, "binw": binw, "nb": nb, "last": last, "show0": show0, "gl": gl, "gs": gs, "m_hour": m_hour})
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


# ---------------------------------------------------------------- LQ3: level-matched refit (H-LQ2-6) and re-tests

REFIT_1208 = [0.0184, 0.284, 0.2907, 0.1571, 0.0993, 0.0642, 0.0503, 0.036]     # refit on the live page since 2026-12-08
LQ2_TWEEDIE_FIT = [0.6396, 0.164, 0.0784, 0.046, 0.0255, 0.0356, 0.0051, 0.0059]  # H-LQ2-1 fitted mix (2026-11-29)
REFIT_SEED, REFIT_BOOT = 20261209, 200


def _calibrated(ev: list, cov: dict, t0: int, t1: int) -> tuple[bool, int, int]:
    e = [x for x in ev if t0 <= x[0] < t1]
    hrs = {x[0] // H * H for x in e if cov.get(x[0] // H * H, 0.0) >= COV_MIN}
    return len(e) >= MIN_EVENTS and len(hrs) >= MIN_LIQ_HOURS, len(e), len(hrs)


def _norm(cl: lq2.Cells, mask: np.ndarray) -> float:
    hrs = np.unique(cl.sd.hour[mask]).size
    v = float(cl.sd.y[mask].sum()) / max(hrs, 1)
    return v if v > 0 else 1.0


def _best_pooled(data: list[lq2.SymData], starts: list, iters: int = 400) -> tuple[np.ndarray, dict, float]:
    best = None
    for w0 in starts:
        r = lq2.fit_pooled(data, lq2.weights_on_grid(np.asarray(w0, float) + 1e-3), iters=iters, loss="poisson")
        if best is None or r[2] < best[2]:
            best = r
    return best


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    from scipy.stats import spearmanr
    if a.size < 10 or not (b > 0).any() or np.all(a == a[0]):
        return None
    r = spearmanr(a, b)[0]
    return float(r) if np.isfinite(r) else None


def refit(hist: dict, uni: dict, ev: dict, cov: dict, end: int, split: int) -> dict:
    """Level-matched Poisson refit of the leverage mix: full sample (display: mix, k_s, symbol bootstrap) and the FIT2 / TEST2
    split test H-LQ2-6 (refit vs assumed mix). Display universe symbols in the collector set."""
    t_run = time.time()
    cells: dict[str, lq2.Cells] = {}
    for s in sorted(hist):
        if s not in cov:
            continue
        liq: list = []
        lq2.simulate(hist[s], uni[s]["mmr"], uni[s]["max_lev"], 0.0, liq_out=liq)
        cl = lq2.build_cells(s, hist[s], uni[s]["mmr"], uni[s]["max_lev"], liq, ev.get(s, []), cov[s], FIT_START, end, COV_MIN)
        if cl is not None:
            cells[s] = cl
    log("refit cells", sum(c.sd.y.size for c in cells.values()), "symbols", len(cells))
    out: dict = {"shift": "bankruptcy", "cov_min": COV_MIN, "fit_start": FIT_START, "split": split, "full_sample_end": end,
                 "seed": REFIT_SEED}
    # ---- full sample (display)
    full_syms = [s for s in cells if _calibrated(ev.get(s, []), cov[s], FIT_START, end)[0]]
    full = [lq2.cells_subset(cells[s], np.ones(cells[s].sd.y.shape[0], bool), _norm(cells[s], np.ones(cells[s].sd.y.shape[0], bool)))
            for s in full_syms]
    w_full, p_full, loss_full = _best_pooled(full, [lq2.ASSUMED, np.full(lq2.GRID.size, 1 / lq2.GRID.size), REFIT_1208])
    ks = {s: p_full[s][0] for s in full_syms}
    kv = np.array(list(ks.values()))
    out.update({"mix": w_full.round(4).tolist(), "k": {s: round(v, 4) for s, v in ks.items()},
                "b": {s: round(p_full[s][1], 6) for s in full_syms}, "calibrated": full_syms, "loss_full": loss_full,
                "k_median": round(float(np.median(kv)), 4), "k_min": round(float(kv.min()), 4), "k_max": round(float(kv.max()), 4),
                "n_cells_full": int(sum(sd.y.size for sd in full)),
                "n_hours_full": len({int(h) for sd in full for h in np.unique(sd.hour)})})
    log("full refit mix", np.round(w_full, 3).tolist(), "k median", out["k_median"], "symbols", len(full_syms))
    # likelihood of other mixes on the full sample (k_s, b_s refitted per symbol for each)
    comp, k_ass = {}, {}
    for name, w in (("refit_new", w_full), ("refit_2026_12_08", np.array(REFIT_1208)), ("assumed", lq2.ASSUMED),
                    ("lq2_tweedie_fit", np.array(LQ2_TWEEDIE_FIT))):
        w = lq2.weights_on_grid(w)
        tot = 0.0
        for sd in full:
            k, b = lq2.fit_symbol_ab(np.einsum("hls,l->hs", sd.X, w), sd.y, sd.c, "poisson")
            tot += float(lq2.poisson_dev(sd.y, lq2.predict(sd, w, k, b)).sum())
            if name == "assumed":
                k_ass[sd.sym] = round(k, 4)
        comp[name] = tot
    out["k_assumed"] = k_ass
    out["full_deviance"] = comp
    out["mix_l1_shift_vs_1208"] = float(np.abs(w_full - np.array(REFIT_1208)).sum())
    log("full-sample deviance", {k: round(v, 1) for k, v in comp.items()})
    # symbol bootstrap of the mix
    rng = np.random.default_rng(REFIT_SEED)
    ab_full = [p_full[sd.sym] for sd in full]
    ws = []
    for _b in range(REFIT_BOOT):
        pick = rng.integers(0, len(full), len(full))
        w_b, _, _ = lq2.fit_pooled([full[j] for j in pick], w_full, iters=200, loss="poisson", ab_init=[ab_full[j] for j in pick])
        ws.append(w_b)
    ws = np.array(ws)
    out["boot_lo"] = np.quantile(ws, 0.05, axis=0).round(3).tolist()
    out["boot_hi"] = np.quantile(ws, 0.95, axis=0).round(3).tolist()
    log("bootstrap done", round(time.time() - t_run), "s")
    # ---- H-LQ2-6: FIT2 / TEST2 split
    fit_syms = [s for s in cells if _calibrated(ev.get(s, []), cov[s], FIT_START, split)[0]]
    F, T = [], []
    for s in fit_syms:
        cl = cells[s]
        fm, tm = cl.sd.hour < split, cl.sd.hour >= split
        nm = _norm(cl, fm)
        F.append(lq2.cells_subset(cl, fm, nm))
        T.append(lq2.cells_subset(cl, tm, nm))
    w_split, p_split, _ = _best_pooled(F, [lq2.ASSUMED, np.full(lq2.GRID.size, 1 / lq2.GRID.size)])
    ab_ass = {sd.sym: lq2.fit_symbol_ab(np.einsum("hls,l->hs", sd.X, lq2.ASSUMED), sd.y, sd.c, "poisson") for sd in F}
    acc_a: dict[int, float] = {}
    acc_f: dict[int, float] = {}
    per: dict = {}
    pa_all, pf_all = {}, {}
    for sd in T:
        if sd.y.size == 0:
            per[sd.sym] = {"test_cells": 0}
            continue
        ya = lq2.predict(sd, lq2.ASSUMED, *ab_ass[sd.sym])[:, 0]
        yf = lq2.predict(sd, w_split, *p_split[sd.sym])[:, 0]
        da, df = lq2.poisson_dev(sd.y[:, 0], ya), lq2.poisson_dev(sd.y[:, 0], yf)
        for h, x, z in zip(sd.hour.tolist(), da.tolist(), df.tolist(), strict=True):
            acc_a[h] = acc_a.get(h, 0.0) + x
            acc_f[h] = acc_f.get(h, 0.0) + z
        pa_all[sd.sym], pf_all[sd.sym] = ya, yf
        ra, rf = _spearman(ya, sd.y[:, 0]), _spearman(yf, sd.y[:, 0])
        per[sd.sym] = {"test_cells": int(sd.y.size), "test_hours": int(np.unique(sd.hour).size), "rho_assumed": ra, "rho_fitted": rf,
                       "dev_assumed": float(da.sum()), "dev_fitted": float(df.sum()), "k_fit2": p_split[sd.sym][0]}
    hrs = sorted(acc_a)
    dm = lq2.dm_test(np.array([acc_a[h] - acc_f[h] for h in hrs]))
    valid = [s for s, v in per.items() if v.get("rho_assumed") is not None and v.get("rho_fitted") is not None]
    rho_a = float(np.mean([per[s]["rho_assumed"] for s in valid])) if valid else None
    rho_f = float(np.mean([per[s]["rho_fitted"] for s in valid])) if valid else None
    # day-block bootstrap of the mean per-symbol Spearman difference
    tb = {sd.sym: sd for sd in T if sd.sym in valid}
    days = np.unique(np.concatenate([tb[s].hour // lq2.DAY for s in valid])) if valid else np.zeros(0)
    idx = {s: {int(d): np.flatnonzero(tb[s].hour // lq2.DAY == d) for d in days} for s in valid}
    rng = np.random.default_rng(REFIT_SEED)
    diffs = []
    for _b in range(2000 if valid else 0):
        pick = rng.integers(0, days.size, days.size)
        dd = []
        for s in valid:
            ii = np.concatenate([idx[s][int(days[j])] for j in pick])
            ra = _spearman(pa_all[s][ii], tb[s].y[ii, 0])
            rf = _spearman(pf_all[s][ii], tb[s].y[ii, 0])
            if ra is not None and rf is not None:
                dd.append(rf - ra)
        if dd:
            diffs.append(float(np.mean(dd)))
    diffs = np.array(diffs)
    out["split_test"] = {
        "symbols": fit_syms, "split_mix": w_split.round(4).tolist(), "test_hours": len(hrs),
        "test_dev_assumed": float(sum(acc_a.values())), "test_dev_fitted": float(sum(acc_f.values())), "dm": dm,
        "rho_mean": {"assumed": rho_a, "fitted": rho_f}, "rho_n_symbols": len(valid),
        "rho_better": int(sum(1 for s in valid if per[s]["rho_fitted"] > per[s]["rho_assumed"])),
        "rho_diff_ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))] if diffs.size else None,
        "per_symbol": per}
    log("H-LQ2-6", json.dumps({k: v for k, v in out["split_test"].items() if k != "per_symbol"}, default=float)[:900])
    out["runtime_s"] = round(time.time() - t_run)
    return out


def verdict_h6(st: dict) -> str:
    dm = st["dm"]
    if not np.isfinite(dm.get("p_one_sided", np.nan)):
        return "inconclusive"
    r = st["rho_mean"]
    if dm["p_one_sided"] < 0.05 and r["fitted"] is not None and r["assumed"] is not None and r["fitted"] > r["assumed"]:
        return "supports"
    return "contradicts" if dm["p_opposite"] < 0.05 else "inconclusive"


def verdicts_lq3(rt: dict) -> dict:
    """Registered rules of H-LQ2-1b..5b and H-LQ2-6 applied to the LQ3 results."""
    out = {}
    if "calib" in rt:
        v = verdicts(rt["calib"], None)
        out.update({"H-LQ2-1b": v["H-LQ2-1"], "H-LQ2-2b": v["H-LQ2-2"], "H-LQ2-3b": v["H-LQ2-3"]})
    if "H-LQ2-4b" in rt:
        out["H-LQ2-4b"] = verdicts(None, {"H-LQ2-4": rt["H-LQ2-4b"], "H-LQ2-5": {}})["H-LQ2-4"]
    ch = (rt.get("H-LQ2-5b") or {}).get("clean_holdout", {})
    if "D" in ch:
        out["H-LQ2-5b"] = ("supports" if ch["D"] > 0 and ch["p_one_sided"] < 0.05 else "contradicts" if ch["ci95"][1] < 0
                           else "inconclusive")
    elif "H-LQ2-5b" in rt:
        out["H-LQ2-5b"] = "inconclusive"
    if "refit" in rt and "split_test" in rt["refit"]:
        out["H-LQ2-6"] = verdict_h6(rt["refit"]["split_test"])
    return out


# ---------------------------------------------------------------- calibration since the freeze (descriptive, not registered)

# The D3 gate's 23-coin pool (src/ai_trader/live/gates.py:85 POOL at 2026-12-29), copied so this research builder does not
# import the live gate. LIQGATE (research/reports/liqgate_2026-12-29.md) measured the next-hour jump hazard after a coin's
# own liquidation cluster separately for pool and non-pool coins; the page flags which applies.
JUMP_POOL = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT",
             "DOTUSDT", "BNBUSDT", "TRXUSDT", "NEARUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT",
             "SUIUSDT", "ENAUSDT", "HYPEUSDT")
OOS_MIN_CELLS = 20
OOS_SEED, OOS_BOOT = 20261229, 2000


def oos_cells(d: dict, m_hour: np.ndarray, ev: list, cov: dict, windows: dict[str, tuple[int, int]]) -> dict:
    """Per window: the covered hour-sides in which price traded through at least one modelled level (map liquidations > 0),
    with recorded USD y and map USD m (times the hour's coverage, as in the fit), plus recorded USD in covered hour-sides
    with no modelled level. Covered = coverage >= COV_MIN under the print rule (unknown hours are dropped, never zero)."""
    ts = d["ts"]
    y = hourly_y(ev, ts)
    c = np.array([cov.get(int(h), 0.0) for h in ts])
    ok = c >= COV_MIN
    out = {}
    for name, (t0, t1) in windows.items():
        w = ok & (ts >= t0) & (ts < t1)
        mh, yy = (c[:, None] * m_hour)[w], y[w]
        day = np.repeat((ts[w] // lq2.DAY)[:, None], 2, axis=1)
        e = mh > 0
        out[name] = {"y": yy[e], "m": mh[e], "day": day[e], "y_out": float(yy[~e].sum()), "y_all": float(yy.sum()),
                     "hours": int(w.sum())}
    return out


def _ratio_boot(y: np.ndarray, m: np.ndarray, day: np.ndarray) -> list[float] | None:
    """5-95 % day-block bootstrap interval of sum y / sum m."""
    ud = np.unique(day)
    if ud.size < 3:
        return None
    sy = np.array([y[day == u].sum() for u in ud])
    sm = np.array([m[day == u].sum() for u in ud])
    rng = np.random.default_rng(OOS_SEED)
    bs = []
    for _ in range(OOS_BOOT):
        p = rng.integers(0, ud.size, ud.size)
        if sm[p].sum() > 0:
            bs.append(sy[p].sum() / sm[p].sum())
    return [round(float(np.quantile(bs, 0.05)), 3), round(float(np.quantile(bs, 0.95)), 3)] if bs else None


def oos_summary(cells: dict[str, dict], status: dict[str, str], windows: dict[str, tuple[int, int]]) -> tuple[dict, dict]:
    """Per symbol and pooled: ratio recorded / map (sum over hour-sides that traded into a modelled level), Spearman of map vs
    recorded over those hour-sides, and the share of recorded USD that fell in covered hour-sides with no modelled level.
    Pooled numbers over 'calibrated' symbols (own k, fitted in the fit window) and over 'pooled' ones (median k) apart."""
    per: dict[str, dict] = {}
    pooled: dict = {"windows": {k: [int(a), int(b)] for k, (a, b) in windows.items()}, "min_cells": OOS_MIN_CELLS}
    for name in windows:
        for s, cs in cells.items():
            x = cs[name]
            n = int(x["y"].size)
            r = {"n": n, "hours": x["hours"], "y_usd": round(float(x["y"].sum())), "m_usd": round(float(x["m"].sum()))}
            if n >= OOS_MIN_CELLS and x["m"].sum() > 0:
                r["ratio"] = round(float(x["y"].sum() / x["m"].sum()), 3)
                r["rho"] = _r3(_spearman(x["m"], x["y"]))
            r["outside"] = round(x["y_out"] / x["y_all"], 3) if x["y_all"] > 0 else None
            per.setdefault(s, {})[name] = r
        for grp in ("calibrated", "pooled"):
            ss = [s for s in cells if status.get(s) == grp and per[s][name].get("ratio") is not None]
            if not ss:
                pooled[f"{name}_{grp}"] = {"n_symbols": 0}
                continue
            y = np.concatenate([cells[s][name]["y"] for s in ss])
            m = np.concatenate([cells[s][name]["m"] for s in ss])
            day = np.concatenate([cells[s][name]["day"] for s in ss])
            yo = sum(cells[s][name]["y_out"] for s in ss)
            ya = sum(cells[s][name]["y_all"] for s in ss)
            rhos = [per[s][name]["rho"] for s in ss if per[s][name].get("rho") is not None]
            rats = [per[s][name]["ratio"] for s in ss]
            pooled[f"{name}_{grp}"] = {
                "n_symbols": len(ss), "n_cells": int(y.size), "days": int(np.unique(day).size),
                "ratio": round(float(y.sum() / m.sum()), 3), "ratio_ci90": _ratio_boot(y, m, day),
                "median_symbol_ratio": round(float(np.median(rats)), 3),
                "mean_rho": round(float(np.mean(rhos)), 3) if rhos else None, "n_rho": len(rhos),
                "rho_positive": int(sum(1 for v in rhos if v > 0)),
                "outside": round(yo / ya, 3) if ya > 0 else None, "y_usd": round(float(y.sum())), "m_usd": round(float(m.sum()))}
    # daily pooled series since the freeze (calibrated symbols), for the page's small chart
    ss = [s for s in cells if status.get(s) == "calibrated"]
    if ss and "since_freeze" in windows:
        y = np.concatenate([cells[s]["since_freeze"]["y"] for s in ss])
        m = np.concatenate([cells[s]["since_freeze"]["m"] for s in ss])
        day = np.concatenate([cells[s]["since_freeze"]["day"] for s in ss])
        pooled["daily"] = [[int(u * lq2.DAY), round(float(y[day == u].sum())), round(float(m[day == u].sum())),
                            int((day == u).sum())] for u in np.unique(day)]
    return per, pooled


# ---------------------------------------------------------------- main

def _ms(day: str) -> int:
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC).timestamp() * 1000)


def _retest_summary(rt: dict) -> dict:
    """Compact numbers of the LQ3 re-tests for index.json (the page's method note)."""
    out: dict = {"verdicts": rt.get("verdicts", {}), "split": rt.get("split"), "as_of": rt.get("as_of")}
    cal = rt.get("calib")
    if cal:
        t = cal["test"]
        out["h1b"] = {"dm_p": t["H1_dm"]["p_one_sided"], "rho": t["rho"], "n_hours": t["n_hours"], "n_symbols": len(cal.get("calibrated", []))}
        out["h2b"] = {"dm_p": t["H2_dm"]["p_one_sided"], "p_opposite": t["H2_dm"]["p_opposite"]}
        out["h3b"] = {"gamma": cal.get("gamma_selected"), "dm_p": (t.get("H3_dm") or {}).get("p_one_sided")}
    b = rt.get("H-LQ2-4b") or {}
    if b:
        out["h4b"] = {k: b.get(k) for k in ("n", "days", "mean", "p_one_sided", "usd_ratio_event_over_placebo", "share_positive")}
    c = (rt.get("H-LQ2-5b") or {}).get("clean_holdout") or {}
    if c:
        out["h5b"] = {k: c.get(k) for k in ("D", "p_one_sided", "ci95", "touch_rate_cluster", "touch_rate_other", "n_days")}
    return out


def main() -> int:
    global SITE, SPLIT
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true", help="fit the mix and run the registered tests H-LQ2-1..5")
    ap.add_argument("--refit", action="store_true",
                    help="LQ3: level-matched Poisson refit of the leverage mix on every covered recorded hour (display mix and "
                         "per-symbol k, symbol bootstrap) plus the split test H-LQ2-6; saved to lq3_results.json")
    ap.add_argument("--retest", action="store_true", help="LQ3: re-run H-LQ2-1..5 on the --split as H-LQ2-1b..5b (with --refit)")
    ap.add_argument("--split", default="2026-11-29", help="FIT2 / TEST2 split date (UTC) for --refit / --retest")
    ap.add_argument("--hist-start", default="", help="history start (UTC date); default 2026-05-01 with --calibrate, "
                                                       "2026-09-01 with --refit / --retest, else the last 75 days")
    ap.add_argument("--site-dir", default="", help="write the site here instead of data/research/lq2/site")
    ap.add_argument("--symbols", default="", help="comma list to restrict (debug)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-turnover", type=float, default=20e6, help="display universe turnover floor in USD (tests: 20e6)")
    ap.add_argument("--universe", choices=("24h", "7d"), default="7d",
                    help="liquidity rule: '24h' = registered test universe (24h turnover >= $20M); '7d' = display universe "
                         "(max of 24h and 7-day mean daily turnover >= $20M). --calibrate always uses '24h'.")
    a = ap.parse_args()
    if a.retest and not a.refit:
        ap.error("--retest needs --refit")
    t_start = time.time()
    if a.site_dir:
        SITE = Path(a.site_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    now = int(time.time() * 1000)
    end = now // H * H
    split = _ms(a.split)
    lq3_mode = a.refit or a.retest
    if lq3_mode:
        SPLIT = split                                                  # calibrate() reads the module split
    log("universe")
    rule = "24h" if a.calibrate else a.universe
    uni_l = lq2.universe(min_turnover=20e6 if a.calibrate else a.min_turnover, rule=rule)
    uni_l = [u for u in uni_l if u["symbol"] not in lq2.EXCLUDE]       # never SPYUSDT, not even as data
    if a.symbols:
        keep = set(a.symbols.split(","))
        uni_l = [u for u in uni_l if u["symbol"] in keep]
    uni = {u["symbol"]: u for u in uni_l}
    (OUT / "universe.json").write_text(json.dumps({"as_of": end, "rule": rule, "n": len(uni_l), "symbols": uni_l}, indent=1), encoding="utf-8")
    log("universe size", len(uni_l))
    if a.hist_start:
        start = _ms(a.hist_start)
    elif a.calibrate:
        start = HIST_START
    elif lq3_mode or (OUT / "lq3_results.json").is_file():
        start = _ms("2026-09-01")                                      # the frozen refit's history start (same lot warm-up)
    else:
        start = end - (SHOW_DAYS + REFRESH_WARM_DAYS) * lq2.DAY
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
    plain = not (a.calibrate or lq3_mode)
    # plain refreshes read from FIT_START too (the calibration-since-freeze reference window and the 'pooled' reasons need
    # it) and apply LIQGATE's print rule to coverage; the registered modes keep their definition
    ev, cov, nev = recorded(FIT_START, end, now, print_rule=plain)
    log("recorded events", sum(nev.values()), "symbols", len(nev), "coverage symbols", len(cov))
    calib_p = OUT / "calib.json"
    calib = json.loads(calib_p.read_text(encoding="utf-8")) if calib_p.is_file() else None
    lq3_p = OUT / "lq3_results.json"
    lq3: dict | None = None
    if a.refit:
        lq3 = {"as_of": end, "built": now, "split": split, "fit_start": FIT_START, "universe_rule": rule,
               "refit": refit(hist, uni, ev, cov, end, split)}
    elif lq3_p.is_file() and not a.calibrate:
        lq3 = json.loads(lq3_p.read_text(encoding="utf-8"))            # frozen refit for plain refreshes
    sub24: list[str] = []
    if a.retest:
        sub24 = [s for s in hist if uni[s]["turnover24h"] >= 20e6]
        cands = [s for s in sub24 if s in cov and _calibrated(ev.get(s, []), cov[s], FIT_START, split)[0]]
        log("re-test universe (24h)", len(sub24), "calibration symbols", len(cands))
        base = base_sims(cands, hist, uni, ev, cov)
        cal = calibrate(cands, base)
        sens = calibrate(cands, base, cov_min=0.5)
        cal["sensitivity_cov05"] = {"test": sens["test"], "w_fit": sens["w_fit"], "gamma_selected": sens["gamma_selected"]}
        cal["calibrated"] = cands
        lq3["calib"] = cal
        lq3["universe24"] = sub24
        log("H1b", json.dumps(cal["test"], default=float)[:900])
    refit_on = bool(lq3 and "refit" in lq3 and verdict_h6(lq3["refit"]["split_test"]) != "contradicts")
    use_fit = bool(calib and calib.get("h1_supports"))
    w_fit = np.array(calib["w_fit"]) if calib else lq2.ASSUMED
    calibrated = set(calib.get("calibrated", [])) if calib else set()
    if a.retest:
        research = {"w_fit": np.array(lq3["refit"]["split_test"]["split_mix"])}
    elif a.calibrate:
        research = {"w_fit": w_fit}
    else:
        research = None
    index_rows, b_rows, c_rows = [], {}, {}
    oos_c: dict = {}
    oos_status: dict = {}
    oos_windows = ({"fit": (FIT_START, int(lq3["refit"]["full_sample_end"])), "since_freeze": (int(lq3["refit"]["full_sample_end"]), end)}
                   if (plain and lq3 and "refit" in lq3) else {})
    for s in sorted(hist, key=lambda s: -uni[s]["turnover24h"]):
        d = hist[s]
        if lq3 and "refit" in lq3:
            R = lq3["refit"]
            if refit_on:
                w_disp, kk = np.array(R["mix"]), R["k"]
            else:                                                      # H-LQ2-6 contradicts: assumed mix, assumed-mix k
                w_disp, kk = lq2.ASSUMED, R.get("k_assumed", {})
            k_med = float(np.median(list(kk.values()))) if kk else 1.0
            pq = R["split_test"]["per_symbol"].get(s, {})
            if s in kk:
                k = float(kk[s])
                fitq = {"status": "calibrated" if refit_on else "assumed", "k": round(k, 4), "rho_test": _r3(pq.get("rho_fitted")),
                        "rho_assumed": _r3(pq.get("rho_assumed")),
                        **({} if refit_on else {"reason": "the refit lost to the assumed mix out of sample (H-LQ2-6)"})}
            else:
                k = k_med
                f_end = int(R["full_sample_end"])                      # k is frozen: count what the fit could have seen
                _ok, n_e, n_h = _calibrated(ev.get(s, []), cov.get(s, {}), FIT_START, f_end)
                f_day = datetime.fromtimestamp(f_end / 1000, UTC).strftime("%Y-%m-%d %H:%M UTC")
                reason = ("not in the recorder's symbol set; uses the median scale" if s not in cov else
                          f"not in the display universe when the fit was frozen ({f_day}; {n_e} events and {n_h} covered hours "
                          f"with one by then); uses the median scale, k is not refit after the freeze" if _ok else
                          f"too few recorded liquidations for its own scale when the fit was frozen ({f_day}: {n_e} events, {n_h} "
                          f"covered hours with one; needs {MIN_EVENTS} and {MIN_LIQ_HOURS}); uses the median scale")
                fitq = {"status": "pooled" if refit_on else "assumed", "k": round(k, 4), "reason": reason}
            disp = {"w": w_disp, "k": k, "gamma": 0.0}
        elif s in calibrated and use_fit:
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
        res_s = research if (research is not None and (not a.retest or s in sub24)) else None
        r = run_symbol(s, d, uni[s], disp, res_s, ev.get(s, []), cov.get(s, {}), c_start=split if a.retest else 0)
        if res_s is not None:
            if s in cov:
                b_rows[s] = r["b_rows"]
            c_rows[s] = r["c_rows"]
        if oos_windows and s in cov:
            oos_c[s] = oos_cells(d, r["m_hour"], ev.get(s, []), cov[s], oos_windows)
            oos_status[s] = fitq.get("status")
        evs = [x for x in ev.get(s, []) if x[0] >= int(d["ts"][r["show0"]])]
        index_rows.append(write_symbol(s, d, r, uni[s], disp, evs, cov.get(s, {}), fitq))
    results: dict = {}
    if a.calibrate:
        log("tests b / c")
        results["H-LQ2-4"] = test_b(b_rows, hist, ev, cov, which=0, period=(FIT_START, end))
        results["H-LQ2-4_secondary_fitted_TEST"] = test_b(b_rows, hist, ev, cov, which=1, period=(SPLIT, end))
        results["H-LQ2-5"] = test_c(c_rows)
        results["calib_test"] = calib["test"]
        results["sensitivity_cov05"] = calib["sensitivity_cov05"]
        (OUT / "results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
        log("H4", json.dumps(results["H-LQ2-4"], default=float))
        log("H5", json.dumps(results["H-LQ2-5"], default=float))
    if a.retest:
        log("re-tests 4b / 5b")
        lq3["H-LQ2-4b"] = test_b(b_rows, hist, ev, cov, which=0, period=(split, end))
        lq3["H-LQ2-4b_secondary_refit"] = test_b(b_rows, hist, ev, cov, which=1, period=(split, end))
        lq3["H-LQ2-5b"] = test_c(c_rows)
        log("H4b", json.dumps(lq3["H-LQ2-4b"], default=float))
        log("H5b", json.dumps(lq3["H-LQ2-5b"], default=float))
    if a.refit:
        lq3["verdicts"] = verdicts_lq3(lq3)
        lq3["coverage_by_day"] = coverage_by_day(ev, cov, FIT_START, end)
        lq3_p.write_text(json.dumps(lq3, indent=1, default=float), encoding="utf-8")
        log("LQ3 verdicts", lq3["verdicts"])
    old_results = results or (json.loads((OUT / "results.json").read_text(encoding="utf-8")) if (OUT / "results.json").is_file() else None)
    idx = {"as_of": end, "built": now, "n": len(index_rows), "universe_n": len(uni), "universe_rule": rule,
           "min_turnover": 20e6 if a.calibrate else a.min_turnover, "assumed_mix": lq2.ASSUMED.tolist(),
           "grid": lq2.GRID.astype(int).tolist(), "fitted_mix": (w_fit.round(4).tolist() if calib else None), "use_fitted": use_fit,
           "calib": ({"h1_supports": calib.get("h1_supports"), "rho": calib["test"]["rho"], "dm_p": calib["test"]["H1_dm"]["p_one_sided"],
                      "n_calibrated": len(calibrated), "split": SPLIT, "fit_start": FIT_START} if calib else None),
           "verdicts": verdicts(calib, old_results),
           "validation": _validation_summary(old_results),
           "symbols": index_rows}
    if lq3 and "refit" in lq3:
        R, st = lq3["refit"], lq3["refit"]["split_test"]
        v3 = lq3.get("verdicts") or verdicts_lq3(lq3)
        n_cal = sum(1 for r_ in index_rows if r_["fit"] == "calibrated")
        idx.update({"fitted_mix": R["mix"] if refit_on else None, "use_fitted": refit_on, "old_fitted_mix": LQ2_TWEEDIE_FIT,
                    "prev_refit_mix": REFIT_1208})
        idx["calib"] = {
            "h1_supports": v3.get("H-LQ2-1b") == "supports" if "H-LQ2-1b" in v3 else None,
            "rho": {"assumed": _r3(st["rho_mean"]["assumed"]), "fitted": _r3(st["rho_mean"]["fitted"])},
            "dm_p": st["dm"]["p_one_sided"], "n_calibrated": n_cal, "split": lq3["split"], "fit_start": FIT_START,
            "refit": {"full_sample_end": R["full_sample_end"], "split_mix": st["split_mix"], "boot_lo": R["boot_lo"], "boot_hi": R["boot_hi"],
                      "test_dev_assumed": round(st["test_dev_assumed"]), "test_dev_fitted": round(st["test_dev_fitted"]),
                      "rho_better": st["rho_better"], "n_sym": st["rho_n_symbols"], "k_median": R["k_median"], "k_min": R["k_min"],
                      "k_max": R["k_max"], "shift": R["shift"], "test_hours": st["test_hours"], "n_fit_symbols": len(R["calibrated"]),
                      "n_hours_full": R.get("n_hours_full"), "full_deviance": {k_: round(v_) for k_, v_ in R["full_deviance"].items()},
                      "mix_l1_shift_vs_prev": round(R["mix_l1_shift_vs_1208"], 3)}}
        idx["verdicts"] = {**idx["verdicts"], **v3}
        idx["retest"] = _retest_summary(lq3)
        if idx.get("validation") is not None and "h4b" in idx["retest"]:
            idx["validation"]["b2"] = idx["retest"]["h4b"]
            idx["validation"]["c2"] = idx["retest"].get("h5b")
    for r_ in index_rows:
        r_["pool"] = r_["s"] in JUMP_POOL
    idx["jump_pool"] = list(JUMP_POOL)
    if oos_windows:
        per, pooled = oos_summary(oos_c, oos_status, oos_windows)
        t0, t1 = oos_windows["since_freeze"]
        btc = cov.get("BTCUSDT", {})
        pooled["btc_hours_covered"] = int(sum(1 for h, c in btc.items() if t0 <= h < t1 and c >= COV_MIN))
        pooled["hours_total"] = int((t1 - t0) // H)
        pooled["print_rule"] = True
        for r_ in index_rows:
            r_["oos"] = per.get(r_["s"])
        idx["oos"] = pooled
        log("calibration since freeze", json.dumps({k: v for k, v in pooled.items() if k != "daily"}, default=float)[:1500])
    (SITE / "index.json").write_text(json.dumps(idx, separators=(",", ":"), default=float), encoding="utf-8")
    if PAGE_SRC.is_file():
        shutil.copyfile(PAGE_SRC, SITE / "index.html")
    sizes = [r["bytes"] for r in index_rows]
    big = [r["s"] for r in index_rows if r["bytes"] > 200 * 1024]
    log("site symbols", len(index_rows), "max KB", round(max(sizes) / 1024, 1) if sizes else 0, "total KB", round(sum(sizes) / 1024),
        "over 200 KB", big, "runtime s", round(time.time() - t_start))
    return 0


def _r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def coverage_by_day(ev: dict, cov: dict, t0: int, t1: int) -> list[dict]:
    """Per UTC day: recorded events, symbols with events, symbols recording, mean coverage over the recording symbols and
    BTCUSDT hours with coverage >= COV_MIN (the recorder's uptime; gaps are no data, not no liquidations)."""
    days: dict[int, dict] = {}
    for s, rows in ev.items():
        for ms, *_ in rows:
            if t0 <= ms < t1:
                dd = days.setdefault(ms // lq2.DAY, {"events": 0, "sym_ev": set()})
                dd["events"] += 1
                dd["sym_ev"].add(s)
    cv: dict[int, dict] = {}
    for s, hh in cov.items():
        for h, c in hh.items():
            if t0 <= h < t1:
                x = cv.setdefault(h // lq2.DAY, {"syms": set(), "sum": 0.0, "n": 0, "btc": 0})
                x["syms"].add(s)
                x["sum"] += c
                x["n"] += 1
                if s == "BTCUSDT" and c >= COV_MIN:
                    x["btc"] += 1
    out = []
    for d_ in sorted(set(days) | set(cv)):
        e, c = days.get(d_, {"events": 0, "sym_ev": set()}), cv.get(d_, {"syms": set(), "sum": 0.0, "n": 0, "btc": 0})
        nsym = len(c["syms"])
        out.append({"day": datetime.fromtimestamp(d_ * 86400, UTC).strftime("%Y-%m-%d"), "events": e["events"],
                    "symbols_with_events": len(e["sym_ev"]), "symbols_recording": nsym,
                    "mean_cov": round(c["sum"] / (nsym * 24), 3) if nsym else 0.0, "btc_hours_cov09": c["btc"]})
    return out


if __name__ == "__main__":
    sys.exit(main())
