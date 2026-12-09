"""PAIRMETRICS study: tear-sheets per pair x method x cost level x fill scenario, CPCV path distribution, walk-forward,
a past-only inverse-vol book, cost / fill / capacity robustness, deflated Sharpe, charts.

    python -m ai_trader.research.pairmetrics.study run   -> data/research/pairmetrics/{metrics.json, tables.md, charts/}

Capital convention (identical everywhere): account equity E0 = $1,000 per pair book; leg-A notional N_A = L E / (1 + |h|)
with gross leverage L in {1, 3} and |h| the pair's median hedge ratio (so L = 1 is "per $1 of gross notional"); the
fraction is re-applied daily (fixed-fraction compounding). Daily P&L in bp of N_A -> r = bp / 1e4 * L / (1 + |h|), then log
space g = log(1 + r) and dollars with exp(). Funding is charged on both legs at the actual settled rates. Trade-level $
and the P&L decomposition are at the initial notional (no compounding).
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from ai_trader.research.pairmetrics import engine as G
from ai_trader.research.pairmetrics import metrics as M
from ai_trader.research.spreads2 import core as C
from ai_trader.research.spreadmm.fills import impact_bp

OUT = C.ROOT / "data" / "research" / "pairmetrics"
NSIM = 100
LEVS = (1, 3)
E0 = 1000.0
F_GRID = np.round(np.linspace(0, 1, 51), 3)
C_GRID = np.arange(0, 20.5, 0.5)
Q_GRID = (16.0, None, 10_000.0, 100_000.0)  # None = N_A at E0 = $1,000, L = 1
SEG = "exploratory_post_cutoff"


# ----------------------------------------------------------------------------------------------- helpers
def _cat(evs: list[dict]) -> dict:
    out = {"days": np.concatenate([e["days"] for e in evs]), "test_bars": sum(e["test_bars"] for e in evs)}
    for k in ("net", "tnet", "thold", "fa", "fb"):
        out[k] = np.concatenate([e[k] for e in evs], axis=1)
    out["comps"] = {c: np.concatenate([e["comps"][c] for e in evs], axis=1) for c in G.COMPS}
    out["ha"] = np.concatenate([e["ha"] for e in evs])
    return out


def _cal(p: C.Panel, days: np.ndarray):
    dt = p.idx[0].normalize() + pd.to_timedelta(days, unit="D")
    iso = dt.isocalendar()
    return dt, (iso.year * 100 + iso.week).to_numpy(), (dt.year * 12 + dt.month).to_numpy()


def _kfac(L: float, hbar: float) -> float:
    return L / (1.0 + hbar)


def _med(rows: list[dict]) -> dict:
    out = {}
    for k in rows[0]:
        v = np.array([np.nan if r[k] is None else r[k] for r in rows], float)
        out[k] = float(np.nanmedian(v)) if np.isfinite(v).any() else None
    return out


def sheet(cat: dict, s: int, k: float, wk, mo) -> dict:
    r = cat["net"][s] / 1e4 * k
    tn = cat["tnet"][s]
    ok = np.isfinite(tn)
    yrs = len(r) / 365
    tr = {"net_bp": tn[ok], "net_usd": tn[ok] / 1e4 * E0 * k, "hold_h": cat["thold"][s][ok] * 5 / 60,
          "exposure": float(np.nansum(cat["thold"][s]) / cat["test_bars"]),
          "turnover": float((cat["fa"][s] + cat["fb"][s]).sum() * k / yrs) if yrs else 0.0,
          "comps_usd": {c: cat["comps"][c][s].sum() / 1e4 * E0 * k for c in G.COMPS}}
    return M.tearsheet(r, E0, wk, mo, tr)


def sheets(cat: dict, k: float, wk, mo) -> dict:
    n = cat["net"].shape[0]
    rows = [sheet(cat, s, k, wk, mo) for s in range(n)]
    out = _med(rows)
    if n > 1:
        sr = np.array([r["sharpe"] for r in rows])
        out["sharpe_p5"], out["sharpe_p95"] = float(np.percentile(sr, 5)), float(np.percentile(sr, 95))
        cg = np.array([r["cagr"] for r in rows])
        out["cagr_p5"], out["cagr_p95"] = float(np.percentile(cg, 5)), float(np.percentile(cg, 95))
    return out


def rolling_sharpe(r: pd.Series, w: int = 30) -> pd.Series:
    m, s = r.rolling(w).mean(), r.rolling(w).std()
    return (m / s * math.sqrt(365)).where(s > 0)


def cpcv_paths(K: int) -> list[list[tuple[int, int]]]:
    """López de Prado path assembly: path j takes, for each block k, the j-th CPCV split (in order) that tests k."""
    cnt, assign = defaultdict(int), {}
    for s, sp in enumerate(C.cpcv_splits(K)):
        for k in sp:
            assign[(cnt[k], k)] = s
            cnt[k] += 1
    return [[(k, assign[(j, k)]) for k in range(K)] for j in range(cnt[0])]


# ----------------------------------------------------------------------------------------------- capacity inputs
def leg_liquidity(sym: str) -> dict:
    k = C.klines(sym)
    k = k[k.index >= k.index.max() - pd.Timedelta(days=30)]
    to = k.turnover.to_numpy(float)
    lr = np.diff(np.log(k.close.to_numpy(float)))
    snaps = []
    for d in C.RAW_DIRS:
        f = d / "book_snapshots.jsonl"
        if f.is_file():
            for line in f.read_text(encoding="utf-8").splitlines():
                if f'"{sym}"' in line:
                    r = json.loads(line)
                    if r.get("symbol") == sym:
                        snaps.append(r)
    d25 = [r["depth_usd_25bp"] / 2 for r in snaps if r.get("depth_usd_25bp")]
    l1 = [min(r["bids"][0][0] * r["bids"][0][1], r["asks"][0][0] * r["asks"][0][1]) for r in snaps if r.get("bids") and r.get("asks")]
    return {"v1m_usd": float(np.median(to[to > 0]) / 5) if (to > 0).any() else 0.0,
            "sigma1m_bp": float(np.std(lr) * 1e4 / math.sqrt(5)) if len(lr) > 10 else 0.0,
            "depth25_side_usd": float(np.median(d25)) if d25 else 0.0, "l1_usd": float(np.median(l1)) if l1 else 0.0,
            "n_snapshots": len(snaps)}


# ----------------------------------------------------------------------------------------------- per pair
def run_pair(pid: str) -> tuple[dict, dict]:
    t0 = time.time()
    ctx = G.setup(pid)
    p = ctx.p
    store, trades = defaultdict(dict), {}
    for si, (scheme, i, sp, tr, te) in enumerate(G.splits(ctx)):
        T = G.split_trades(ctx, scheme, i, tr, te)
        trades[(scheme, i)] = (T, te)
        for m in ctx.methods:
            for lv in G.LEVELS:
                for sc in G.SCEN:
                    if lv == "TT" and sc != "i":
                        continue
                    ev = G.evaluate(ctx, T[(m, lv)], te, lv, sc, nsim=1 if sc == "i" else NSIM, seed=1000 * si + 7)
                    if scheme == "kfold" and sc == "i":  # reproduction of the studies' OOS daily
                        ref = np.array(ctx.cache["kfold"][i]["models"][m][lv]["daily"])
                        assert np.abs(ev["net"][0] - ref).max() < 1e-6, (pid, m, lv, i)
                    if scheme == "cpcv":
                        ev = {"days": ev["days"], "net": ev["net"]}
                    store[(scheme, i)][(m, lv, sc)] = ev
    res, series = {"segment": SEG, "start": str(p.idx[0]), "end": str(p.idx[-1]), "K": ctx.K, "thin": p.thin,
                   "costs_bp_per_fill": {lv: ctx.cache["costs"]["levels"][lv] for lv in G.LEVELS},
                   "as_ii_bp": G.as_ii(ctx), "f_base": G.F_BASE, "holdout": "n/a: post-cutoff pair, the whole history is exploratory",
                   "methods": {}}, {}
    paths = cpcv_paths(ctx.K)
    for m in ctx.methods:
        cats = {(lv, sc): _cat([store[("kfold", i)][(m, lv, sc)] for i in range(ctx.K)])
                for lv in G.LEVELS for sc in G.SCEN if not (lv == "TT" and sc != "i")}
        hbar = float(np.median(cats[("MT", "i")]["ha"])) if len(cats[("MT", "i")]["ha"]) else 1.0
        dt, wk, mo = _cal(p, cats[("MT", "i")]["days"])
        R = {"hbar": hbar, "kfold": {}, "cpcv": {}, "wf": {}, "pbo": {}}
        for (lv, sc), cat in cats.items():
            R["kfold"].setdefault(lv, {})[sc] = {f"L{L}": sheets(cat, _kfac(L, hbar), wk, mo) for L in LEVS}
        # CPCV paths and PBO
        for lv in G.LEVELS:
            cv = ctx.cache["cpcv"]
            R["pbo"][lv] = C.pbo(np.array([c["models"][m][lv]["is_sr"] for c in cv]), np.array([c["models"][m][lv]["oos_sr"] for c in cv]))
            for sc in G.SCEN:
                if lv == "TT" and sc != "i":
                    continue
                out = {}
                for L in LEVS:
                    k = _kfac(L, hbar)
                    vals = []
                    for path in paths:
                        parts = []
                        for b, s in path:
                            ev = store[("cpcv", s)][(m, lv, sc)]
                            parts.append(ev["net"][:, np.isin(ev["days"], ctx.blocks[b])])
                        X = np.concatenate(parts, axis=1)
                        vals += [M.light(X[j] / 1e4 * k) for j in range(X.shape[0])]
                    out[f"L{L}"] = {q: {"median": float(np.nanmedian([v[q] for v in vals])),
                                        "p5": float(np.nanpercentile([v[q] for v in vals], 5)),
                                        "p95": float(np.nanpercentile([v[q] for v in vals], 95))} for q in ("sharpe", "cagr", "maxdd", "calmar")}
                    out[f"L{L}"]["n_paths"] = len(paths)
                R["cpcv"].setdefault(lv, {})[sc] = out
                wfc = _cat([store[("wf", j)][(m, lv, sc)] for j in range(ctx.K - 1)])
                R["wf"].setdefault(lv, {})[sc] = {f"L{L}": _med([M.light(x / 1e4 * _kfac(L, hbar)) for x in wfc["net"]]) for L in LEVS}
        # cost curve (scenario i trades of the MT-chosen cells, uniform all-in bp per fill on both legs)
        ci = cats[("MT", "i")]
        gross = (ci["comps"]["capture"] + ci["comps"]["funding"])[0]
        fills = (ci["fa"] + ci["fb"])[0]
        k1 = _kfac(1, hbar)
        R["cost_curve"] = {"c_bp": C_GRID.tolist(),
                           "sharpe": [M.sharpe((gross - c * fills) / 1e4 * k1) for c in C_GRID],
                           "cagr": [M.cagr((gross - c * fills) / 1e4 * k1) for c in C_GRID],
                           "breakeven_bp_per_fill": float(gross.sum() / fills.sum()) if fills.sum() else None,
                           "mt_avg_bp_per_fill": float(-(ci["comps"]["fee"] + ci["comps"]["slip"] + ci["comps"]["adverse"])[0].sum() / fills.sum()) if fills.sum() else None}
        # fill-rate sweep (expectation; linear in f for ii_taker)
        fs = {}
        for sc in ("ii_taker", "ii_miss"):
            mean_bp = []
            for f in F_GRID:
                tot = sum(G.evaluate(ctx, trades[("kfold", i)][0][(m, "MT")], trades[("kfold", i)][1], "MT", sc, f=f, expect=True)["net"].sum()
                          for i in range(ctx.K))
                mean_bp.append(tot / len(gross))
            mb = np.array(mean_bp)
            be = None
            if mb[-1] > 0 >= mb[0]:
                j = int(np.flatnonzero(mb > 0)[0])
                be = float(np.interp(0, mb[j - 1:j + 1], F_GRID[j - 1:j + 1]))
            elif mb[0] > 0:
                be = 0.0
            fs[sc] = {"f": F_GRID.tolist(), "mean_bp_day": mb.tolist(), "breakeven_f": be}
        R["fill_sweep"] = fs
        # rolling 30-day Sharpe on the K-fold concatenation (i, and the median-equity ii_taker path)
        rs = {}
        for sc in G.SCEN:
            X = cats[("MT", sc)]["net"]
            j = int(np.argsort(X.sum(1))[X.shape[0] // 2])
            r = pd.Series(X[j] / 1e4 * k1, index=dt)
            rr = rolling_sharpe(r).dropna()
            rs[sc] = {"median": float(rr.median()) if len(rr) else None, "min": float(rr.min()) if len(rr) else None,
                      "max": float(rr.max()) if len(rr) else None, "share_pos": float((rr > 0).mean()) if len(rr) else None}
            series[(m, sc)] = r
            series[(m, sc, "sims")] = pd.DataFrame((X / 1e4).T, index=dt)  # per-$ of leg-A, scale later
        R["rolling30"] = rs
        R["trial_daily_i"] = cats[("MT", "i")]["net"][0]
        R["fills_deep_i"] = (ci["fb"] if p.thin == "a" else ci["fa"])[0]
        R["net_i"] = ci["net"][0]
        res["methods"][m] = R
    res["secs"] = round(time.time() - t0, 1)
    print(pid, "secs", res["secs"], flush=True)
    return res, series


def capacity(pid: str, R: dict, hbar: float) -> dict:
    ps = C.BY_ID[pid]
    la, lb = leg_liquidity(ps.a), leg_liquidity(ps.b)
    out = {"legs": {ps.a: la, ps.b: lb}, "rows": []}
    tl = R["thin"]
    deep = lb if tl == "a" else la
    thin_l = la if tl == "a" else lb
    for q in Q_GRID:
        qa = q if q is not None else E0 * _kfac(1, hbar)
        qd, qt = (qa * hbar, qa) if tl == "a" else (qa, qa * hbar)
        row = {"leg_a_usd": qa, "deep_leg_usd": qd, "thin_leg_usd": qt}
        for m, MR in R["methods"].items():
            imp = impact_bp(qd, deep["sigma1m_bp"], deep["v1m_usd"], deep["depth25_side_usd"])
            net = MR["net_i"] - imp * MR["fills_deep_i"]
            k1 = _kfac(1, MR["hbar"])
            row[m] = {"taker_impact_deep_bp": imp, "sharpe_mt_i": M.sharpe(net / 1e4 * k1), "cagr_mt_i": M.cagr(net / 1e4 * k1),
                      "usd_per_day": float(np.mean(net) / 1e4 * qa)}
        row["thin_queue_share"] = qt / thin_l["l1_usd"] if thin_l["l1_usd"] else None
        row["thin_taker_impact_bp"] = impact_bp(qt, thin_l["sigma1m_bp"], thin_l["v1m_usd"], thin_l["depth25_side_usd"])
        out["rows"].append(row)
    return out


# ----------------------------------------------------------------------------------------------- book
def book(series: dict, picks: dict, hb: dict, L: float, sc: str) -> dict:
    """Past-only inverse-vol (30 d, min 10 d, shifted one day) combination of the picked pair sleeves, each at L."""
    sims = {pid: series[pid][(m, sc, "sims")] * _kfac(L, hb[pid]) for pid, m in picks.items()}
    n = max(df.shape[1] for df in sims.values())
    idx = sorted(set().union(*[set(df.index) for df in sims.values()]))
    rows, wsum = [], []
    paths = []
    for s in range(n):
        R = pd.DataFrame({pid: df.iloc[:, min(s, df.shape[1] - 1)] for pid, df in sims.items()}).reindex(idx)
        vol = R.rolling(30, min_periods=10).std().shift(1)
        inv = 1 / vol.where(vol > 0)
        w = inv.div(inv.sum(axis=1), axis=0)
        br = (w * R).sum(axis=1, min_count=1)
        first = br.first_valid_index()
        br = br.loc[first:].fillna(0.0)
        paths.append(br)
        wsum.append(w.loc[first:].mean())
        dt = br.index
        iso = dt.isocalendar()
        rows.append(M.tearsheet(br.to_numpy(), E0, (iso.year * 100 + iso.week).to_numpy(), (dt.year * 12 + dt.month).to_numpy()))
        if s == 0:
            Rb = R.loc[first:]
            sig = Rb.std()
            wbar = w.loc[first:].mean()
            dr = float((wbar * sig).sum() / br.std()) if br.std() > 0 else None
    out = _med(rows)
    out["div_ratio"] = dr
    out["weights_mean"] = {k: float(v) for k, v in pd.concat(wsum, axis=1).mean(axis=1).items()}
    fe = np.array([p_.sum() for p_ in paths])
    out["_path"] = paths[int(np.argsort(fe)[len(fe) // 2])]
    return out


# ----------------------------------------------------------------------------------------------- trials / DSR
def trial_sharpes() -> np.ndarray:
    """Per-period Sharpe of every K-fold OOS MT stream already run: SPREADS2 (S, C, E) and ECMDTW (S, ECM, ECMDTW, ECMG)."""
    out = []
    for study, models in (("spreads2", ("S", "C", "E")), ("ecmdtw", ("S", "ECM", "ECMDTW", "ECMG"))):
        for f in sorted((C.ROOT / "data" / "research" / study / "pairs").glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            for m in models:
                try:
                    x = np.concatenate([np.array(k["models"][m]["MT"]["daily"], float) for k in d["kfold"]])
                except KeyError:
                    continue
                if len(x) > 20 and x.std() > 0:
                    out.append(x.mean() / x.std(ddof=1))
    return np.array(out)


def pair_var(pid: str) -> float:
    """Variance of the per-period Sharpe over the 36 ECMDTW trials on this pair (4 methods x 9 cells, K-fold OOS, MT): the
    milder, within-pair V[SR] (the cross-pair one is dominated by the USDC / gold losers)."""
    d = json.loads((C.ROOT / "data" / "research" / "ecmdtw" / "pairs" / f"{pid}.json").read_text(encoding="utf-8"))
    out = []
    for m in ("S", "ECM", "ECMDTW", "ECMG"):
        for c in range(9):
            x = np.concatenate([np.array(k["models"][m]["MT"]["cells_daily"][c], float) for k in d["kfold"]])
            if len(x) > 20 and x.std() > 0:
                out.append(x.mean() / x.std(ddof=1))
    return float(np.var(out, ddof=1))


# ----------------------------------------------------------------------------------------------- charts
COL = {"ECM": "#2a78d6", "S": "#eb6834", "book": "#1baf7a"}


def charts(name: str, lines: dict, cost: dict | None) -> list[str]:
    """lines: {label: (color, linestyle, daily r Series at L = 1)}; cost: {method: (c, sharpe)}."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = OUT / "charts"
    d.mkdir(parents=True, exist_ok=True)
    files = []

    def fig(kind, draw, ylabel):
        f, ax = plt.subplots(figsize=(5.6, 2.9), dpi=90)
        draw(ax)
        ax.set_title(f"{name}: {kind}", fontsize=9, loc="left")
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
        f.autofmt_xdate() if kind != "cost curve" else None
        f.tight_layout()
        fn = d / f"{name}_{kind.replace(' ', '_')}.png"
        f.savefig(fn)
        plt.close(f)
        files.append(str(fn.relative_to(C.ROOT)).replace("\\", "/"))

    def eq(ax):
        for lab, (c, ls, r) in lines.items():
            ax.plot(r.index, E0 * np.exp(np.log1p(r).cumsum()), color=c, ls=ls, lw=1.6, label=lab)

    def dd(ax):
        for lab, (c, ls, r) in lines.items():
            e = np.exp(np.log1p(r).cumsum())
            ax.plot(r.index, -100 * (1 - e / e.cummax()), color=c, ls=ls, lw=1.4, label=lab)

    def rs(ax):
        for lab, (c, ls, r) in lines.items():
            ax.plot(r.index, rolling_sharpe(r), color=c, ls=ls, lw=1.4, label=lab)
        ax.axhline(0, color="#888", lw=0.8)

    fig("equity", eq, "equity $ (E0 1,000, L 1)")
    fig("drawdown", dd, "drawdown %")
    fig("rolling Sharpe", rs, "30-day Sharpe")
    if cost:
        def cc(ax):
            for lab, (c, x, y) in cost.items():
                ax.plot(x, y, color=c, lw=1.6, label=lab)
            ax.axhline(0, color="#888", lw=0.8)
            ax.set_xlabel("all-in bp per fill (both legs)", fontsize=8)
        fig("cost curve", cc, "Sharpe (K-fold OOS)")
    return files


# ----------------------------------------------------------------------------------------------- main
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if not str(k).startswith("_") and k not in ("trial_daily_i", "fills_deep_i", "net_i")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def run() -> dict:
    from ai_trader.research.econ_gate import deflated_sharpe

    OUT.mkdir(parents=True, exist_ok=True)
    res, series = {}, {}
    for pid in G.BOOKS:
        res[pid], series[pid] = run_pair(pid)
    # pass rule (declared): K-fold MT (i) Sharpe > 0, CPCV median path Sharpe > 0, PBO < 0.5; primary method first
    picks = {}
    for pid, mets in G.BOOKS.items():
        for m in mets:
            R = res[pid]["methods"][m]
            if (R["kfold"]["MT"]["i"]["L1"]["sharpe"] > 0 and R["cpcv"]["MT"]["i"]["L1"]["sharpe"]["median"] > 0
                    and R["pbo"]["MT"] < 0.5):
                picks[pid] = m
                break
    hb = {pid: res[pid]["methods"][m]["hbar"] for pid, m in picks.items()}
    bk = {"picks": picks, "rule": "K-fold MT(i) Sharpe > 0 and CPCV median > 0 and PBO < 0.5; primary method first",
          "weights": "inverse 30-day vol, min 10 days, shifted one day (past-only), over the sleeves live that day"}
    for sc in G.SCEN:
        for L in LEVS:
            bk.setdefault(sc, {})[f"L{L}"] = book(series, picks, hb, L, sc)
    # correlations (scenario i, MT, L 1, daily equity returns) incl. spec A
    cols = {f"{pid}:{m}": series[pid][(m, "i")] for pid in G.BOOKS for m in G.BOOKS[pid][:1]}
    cols["BOOK"] = bk["i"]["L1"]["_path"]
    try:
        from ai_trader.research import port_study as PS
        wide = PS.load_streams()[0].to_pandas().set_index("date")
        sa = wide[PS.SPEC_A].dropna()
        sa.index = pd.DatetimeIndex(sa.index).tz_localize("UTC")
        cols["SPEC_A"] = sa
    except Exception as e:  # noqa: BLE001
        bk["spec_a_error"] = repr(e)
    D = pd.DataFrame(cols)
    corr = D.corr(min_periods=20)
    bk["corr"] = {a: {b: (None if not np.isfinite(corr.loc[a, b]) else round(float(corr.loc[a, b]), 3)) for b in corr} for a in corr}
    bk["corr_overlap_days"] = {a: int(D[[a, "SPEC_A"]].dropna().shape[0]) if "SPEC_A" in D else 0 for a in D}
    # DSR
    tsr = trial_sharpes()
    n_cfg = len(tsr) + sum(len(v) for v in G.BOOKS.values()) * 3
    n_cell = len(tsr) * 9 + sum(len(v) for v in G.BOOKS.values()) * 3
    var = float(np.var(tsr, ddof=1))
    dsr = {"n_trials_config": n_cfg, "n_trials_cell": n_cell, "var_sr_daily": var, "pairs": {}}
    for pid in G.BOOKS:
        for m in G.BOOKS[pid]:
            x_i = res[pid]["methods"][m]["trial_daily_i"]
            x_ii = series[pid][(m, "ii_taker")].to_numpy()
            vp = pair_var(pid)
            dsr["pairs"][f"{pid}:{m}"] = {
                "var_sr_pair": vp, "i_pairvar": deflated_sharpe(x_i, n_cfg, vp)["dsr"], "ii_pairvar": deflated_sharpe(x_ii, n_cfg, vp)["dsr"],
                "i_config": deflated_sharpe(x_i, n_cfg, var)["dsr"], "i_cell": deflated_sharpe(x_i, n_cell, var)["dsr"],
                "ii_taker_config": deflated_sharpe(x_ii, n_cfg, var)["dsr"], "psr0_i": deflated_sharpe(x_i, 1, var)["psr0"]}
    bpath = bk["i"]["L1"]["_path"]
    dsr["book_i_config"] = deflated_sharpe(bpath.to_numpy(), n_cfg, var)["dsr"]
    dsr["book_ii_config"] = deflated_sharpe(bk["ii_taker"]["L1"]["_path"].to_numpy(), n_cfg, var)["dsr"]
    # capacity + charts
    files = {}
    for pid in G.BOOKS:
        R = res[pid]
        R["capacity"] = capacity(pid, R, R["methods"][G.BOOKS[pid][0]]["hbar"])
        lines, cost = {}, {}
        for m in G.BOOKS[pid]:
            k1 = 1.0  # series are already at L 1
            lines[f"{m} (i)"] = (COL[m], "-", series[pid][(m, "i")] * k1)
            lines[f"{m} (ii taker)"] = (COL[m], "--", series[pid][(m, "ii_taker")])
            cc = R["methods"][m]["cost_curve"]
            cost[m] = (COL[m], cc["c_bp"], cc["sharpe"])
        files[pid] = charts(pid, lines, cost)
    rb = {"i": bk["i"]["L1"]["_path"], "ii_taker": bk["ii_taker"]["L1"]["_path"], "ii_miss": bk["ii_miss"]["L1"]["_path"]}
    files["BOOK"] = charts("BOOK", {"book (i)": (COL["book"], "-", rb["i"]), "book (ii taker)": (COL["book"], "--", rb["ii_taker"]),
                                    "book (ii miss)": ("#888888", ":", rb["ii_miss"])}, None)
    rr = rolling_sharpe(rb["i"]).dropna()
    bk["rolling30_i"] = {"median": float(rr.median()), "min": float(rr.min()), "share_pos": float((rr > 0).mean())} if len(rr) else None
    out = {"as_of": "2026-12-09", "program": "PAIRMETRICS", "label": "descriptive; every pair is post-cutoff (exploratory)",
           "convention": {"E0_usd": E0, "leverage": list(LEVS), "leg_A_notional": "L * E / (1 + |h|), |h| = median hedge ratio",
                          "returns": "bp of leg-A notional -> simple equity return -> log space, $ via exp()",
                          "funding": "both legs, actual settled rates", "annualisation": 365, "rf": M.RF,
                          "nsim_ii": NSIM, "f_base": G.F_BASE, "as_ii_bp": G.AS_II, "as_i_bp": G.AS_I},
           "pairs": res, "book": bk, "dsr": dsr, "charts": files}
    (OUT / "metrics.json").write_text(json.dumps(_clean(out), indent=1), encoding="utf-8")
    (OUT / "tables.md").write_text(tables(out), encoding="utf-8")
    return out


# ----------------------------------------------------------------------------------------------- tables
def _f(x, k=2, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{100 * x:.{k - 1 if k > 1 else 0}f}%" if pct else f"{x:.{k}f}"


def tables(o: dict) -> str:
    L = ["### Summary at MT, L = 1 (K-fold OOS concatenation; ii = median of 100 fill simulations)", "",
         "| pair | method | fills | CAGR | vol | Sharpe | Sortino | MaxDD | Calmar | hit (trades) | trades/day | CPCV Sharpe med [p5, p95] | WF Sharpe |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for pid, R in o["pairs"].items():
        for m, X in R["methods"].items():
            for sc in G.SCEN:
                t = X["kfold"]["MT"][sc]["L1"]
                cp = X["cpcv"]["MT"][sc]["L1"]["sharpe"]
                wf = X["wf"]["MT"][sc]["L1"]["sharpe"]
                L.append(f"| {pid} | {m} | {sc} | {_f(t['cagr'], 1, True)} | {_f(t['ann_vol'], 1, True)} | {_f(t['sharpe'], 1)} | "
                         f"{_f(t['sortino'], 1)} | {_f(t['maxdd'], 2, True)} | {_f(t['calmar'], 1)} | {_f(t.get('hit_trades'), 2)} | "
                         f"{_f(t.get('trades_per_day'), 2)} | {_f(cp['median'], 1)} [{_f(cp['p5'], 1)}, {_f(cp['p95'], 1)}] | {_f(wf, 1)} |")
    L += ["", "### Full tear-sheet, K-fold OOS, L = 1 ($1,000 equity = $1 of gross notional per $1 of equity)", "",
          "| pair | method | level | fills | CAGR | ann. arith | ann. log | vol | Sharpe | Sharpe rf 3.7% | Sortino | MaxDD % | MaxDD $ | DD days | TTR days | Calmar | Ulcer | skew | ex.kurt | VaR95 | CVaR95 | VaR99 | CVaR99 | worst day | worst week | worst month | hit days | hit trades | avg win $ | avg loss $ | PF | exp bp | exp $ | trades | /day | hold h | exposure | turnover x/yr | capture $ | delay $ | funding $ | fees $ | slip $ | adverse $ |",
          "|" + "---|" * 46]
    for pid, R in o["pairs"].items():
        for m, X in R["methods"].items():
            for lv in G.LEVELS:
                for sc, t in X["kfold"][lv].items():
                    t = t["L1"]
                    L.append("| " + " | ".join([pid, m, lv, sc, _f(t["cagr"], 1, True), _f(t["ann_ret_arith"], 1, True), _f(t["ann_ret_log"], 1, True),
                             _f(t["ann_vol"], 1, True), _f(t["sharpe"], 1), _f(t["sharpe_rf"], 1), _f(t["sortino"], 1), _f(t["maxdd"], 2, True),
                             _f(t["maxdd_usd"], 0), _f(t["dd_days_max"], 0), _f(t["ttr_days"], 0), _f(t["calmar"], 1), _f(t["ulcer"], 2),
                             _f(t["skew"], 1), _f(t["exkurt"], 1), _f(t["var95"], 2, True), _f(t["cvar95"], 2, True), _f(t["var99"], 2, True),
                             _f(t["cvar99"], 2, True), _f(t["worst_day"], 2, True), _f(t["worst_week"], 2, True), _f(t["worst_month"], 2, True),
                             _f(t["hit_days_active"], 2), _f(t.get("hit_trades"), 2), _f(t.get("avg_win_usd"), 2), _f(t.get("avg_loss_usd"), 2),
                             _f(t.get("profit_factor"), 2), _f(t.get("exp_trade_bp"), 1), _f(t.get("exp_trade_usd"), 3), _f(t.get("n_trades"), 0),
                             _f(t.get("trades_per_day"), 2), _f(t.get("avg_hold_h"), 1), _f(t.get("exposure"), 2, True), _f(t.get("turnover_x_per_year"), 0)]
                             + [_f(t.get(f"pnl_{c}_usd"), 1) for c in G.COMPS]) + " |")
    L += ["", "### L = 3: CAGR / MaxDD / Calmar at MT (K-fold OOS)", "", "| pair | method | fills | CAGR | MaxDD | Calmar | CPCV CAGR med [p5, p95] | CPCV MaxDD med [p5, p95] |", "|---|---|---|---|---|---|---|---|"]
    for pid, R in o["pairs"].items():
        for m, X in R["methods"].items():
            for sc in G.SCEN:
                t = X["kfold"]["MT"][sc]["L3"]
                c = X["cpcv"]["MT"][sc]["L3"]
                L.append(f"| {pid} | {m} | {sc} | {_f(t['cagr'], 1, True)} | {_f(t['maxdd'], 2, True)} | {_f(t['calmar'], 1)} | "
                         f"{_f(c['cagr']['median'], 1, True)} [{_f(c['cagr']['p5'], 1, True)}, {_f(c['cagr']['p95'], 1, True)}] | "
                         f"{_f(c['maxdd']['median'], 2, True)} [{_f(c['maxdd']['p5'], 2, True)}, {_f(c['maxdd']['p95'], 2, True)}] |")
    L += ["", "### CPCV path distribution at MT, L = 1 (5 paths; ii: 5 paths x 100 simulations)", "",
          "| pair | method | fills | Sharpe med [p5, p95] | CAGR med [p5, p95] | MaxDD med [p5, p95] | Calmar med [p5, p95] | PBO (MT) |", "|---|---|---|---|---|---|---|---|"]
    for pid, R in o["pairs"].items():
        for m, X in R["methods"].items():
            for sc in G.SCEN:
                c = X["cpcv"]["MT"][sc]["L1"]
                cell = lambda q, pct: f"{_f(c[q]['median'], 1 if not pct else 2, pct)} [{_f(c[q]['p5'], 1 if not pct else 2, pct)}, {_f(c[q]['p95'], 1 if not pct else 2, pct)}]"  # noqa: E731
                L.append(f"| {pid} | {m} | {sc} | {cell('sharpe', False)} | {cell('cagr', True)} | {cell('maxdd', True)} | {cell('calmar', False)} | {_f(X['pbo']['MT'], 2)} |")
    L += ["", "### Cost and fill break-evens, rolling 30-day Sharpe, deflated Sharpe", "",
          "DSR: config = all trials across SPREADS2 + ECMDTW + this (cross-pair V[SR]); pairvar = same N, within-pair V[SR].", "",
          "| pair | method | hedge abs | break-even bp/fill | MT avg bp/fill | break-even f (ii taker) | break-even f (ii miss) | mean bp/day at f 6% (taker / miss) | rolling-30 Sharpe med / min / %>0 (i) | (ii taker) | DSR i (config / cell / pairvar) | DSR ii (config / pairvar) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for pid, R in o["pairs"].items():
        for m, X in R["methods"].items():
            cc, fs, r3 = X["cost_curve"], X["fill_sweep"], X["rolling30"]
            j6 = int(np.argmin(np.abs(np.array(fs["ii_taker"]["f"]) - 0.06)))
            d = o["dsr"]["pairs"][f"{pid}:{m}"]
            L.append(f"| {pid} | {m} | {_f(X['hbar'], 2)} | {_f(cc['breakeven_bp_per_fill'], 1)} | {_f(cc['mt_avg_bp_per_fill'], 1)} | "
                     f"{_f(fs['ii_taker']['breakeven_f'], 2)} | {_f(fs['ii_miss']['breakeven_f'], 2)} | "
                     f"{_f(fs['ii_taker']['mean_bp_day'][j6], 1)} / {_f(fs['ii_miss']['mean_bp_day'][j6], 1)} | "
                     f"{_f(r3['i']['median'], 1)} / {_f(r3['i']['min'], 1)} / {_f(r3['i']['share_pos'], 2)} | "
                     f"{_f(r3['ii_taker']['median'], 1)} / {_f(r3['ii_taker']['min'], 1)} / {_f(r3['ii_taker']['share_pos'], 2)} | "
                     f"{_f(d['i_config'], 2)} / {_f(d['i_cell'], 2)} / {_f(d['i_pairvar'], 2)} | {_f(d['ii_taker_config'], 2)} / {_f(d['ii_pairvar'], 2)} |")
    L += ["", "### Capacity (scenario i, MT; IX impact law on the taker (deep) leg; thin-leg queue share = maker notional / median L1)", "",
          "| pair | leg-A $ | deep $ | thin $ | method | deep taker impact bp | Sharpe | CAGR (L 1) | $/day | thin queue share | thin taker impact bp |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for pid, R in o["pairs"].items():
        for row in R["capacity"]["rows"]:
            for m in R["methods"]:
                x = row[m]
                L.append(f"| {pid} | {row['leg_a_usd']:.0f} | {row['deep_leg_usd']:.0f} | {row['thin_leg_usd']:.0f} | {m} | {_f(x['taker_impact_deep_bp'], 1)} | "
                         f"{_f(x['sharpe_mt_i'], 1)} | {_f(x['cagr_mt_i'], 1, True)} | {_f(x['usd_per_day'], 2)} | {_f(row['thin_queue_share'], 2)} | {_f(row['thin_taker_impact_bp'], 1)} |")
    b = o["book"]
    L += ["", f"### Book (picks: {b['picks']}; {b['weights']})", "",
          "| fills | L | CAGR | vol | Sharpe | Sortino | MaxDD | Calmar | Ulcer | VaR99 | worst week | div. ratio |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sc in G.SCEN:
        for Lv in LEVS:
            t = b[sc][f"L{Lv}"]
            L.append(f"| {sc} | {Lv} | {_f(t['cagr'], 1, True)} | {_f(t['ann_vol'], 1, True)} | {_f(t['sharpe'], 1)} | {_f(t['sortino'], 1)} | "
                     f"{_f(t['maxdd'], 2, True)} | {_f(t['calmar'], 1)} | {_f(t['ulcer'], 2)} | {_f(t['var99'], 2, True)} | {_f(t['worst_week'], 2, True)} | {_f(t['div_ratio'], 2)} |")
    L += ["", "Correlation of daily P&L (scenario i, MT):", "", "| | " + " | ".join(b["corr"]) + " |", "|---|" + "---|" * len(b["corr"])]
    for a, row in b["corr"].items():
        L.append(f"| {a} | " + " | ".join(_f(v, 2) for v in row.values()) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run()
