"""TRX stage 2: H-TRX-S2 (which simple rules survive, always) and H-TRX-S1 (regime-gated EW book, only if its gate opens), with
the VOLTF-gated EW baseline (block TRX, registered 2bddfde).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trx_stage2 voltf C      -> data/research/trx/voltf/C.parquet (p per 4h bar)
    ... books C 4h [--gate]   -> data/research/trx/books/C_4h.parquet (daily class-book series of every config) + trades
    ... s2                    -> eval/s2.json
    ... s1                    -> eval/s1.json (only when the gate opened)

VOLTF-gated baseline (registration): the VOLTF G50 entry gate, p in VOLTF's P1 form = per-symbol log-HAR of 24 h RV (sum of squared
4h-bar log returns) on its 1 d / 7 d / 30 d means, quarterly expanding refits (>= 180 daily origins), Student-t residuals,
p = P(RV next 24 h > RV last 24 h); an EW-book trade is entered only if p > 0.5 at its decision bar (no p = no trade), then held.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research import trx_data as D
from ai_trader.research import trx_features as F
from ai_trader.research import trx_rules as RU
from ai_trader.research.shmm_stats import holm, nw_mean

# trx_stage1 / trx_models (statsmodels, sklearn: ~150 MB of committed memory) are imported lazily: the book builders run
# under a 450 MB governor cap
VOLTF = D.OUT / "voltf"
BOOKS = D.OUT / "books"
SEGS = ("llm_in_sample", "clean_holdout")
MAIN_CELLS = (("C", "4h"), ("C", "1d"), ("F", "4h"), ("F", "1d"))
CELLS = (*MAIN_CELLS, ("P", "4h"), ("P", "1d"))
SEED = 20261220
N_S2, N_S1 = 78, 12
GATES = ("g50", "g60", "gprop")


# ------------------------------------------------------------------ VOLTF P1 gate


def har_p(cts: np.ndarray, close: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """p = P(RV next 24 h > RV last 24 h) at every 4h bar close (NaN until the first fit)."""
    lr = np.r_[np.nan, np.diff(np.log(close))]
    r2 = np.nan_to_num(lr) ** 2
    c = np.r_[0.0, np.cumsum(r2)]

    def rsum(n: int) -> np.ndarray:
        o = np.full(len(r2), np.nan)
        o[n - 1:] = c[n:] - c[:-n]
        return o

    rv24 = rsum(6)
    rv7 = rsum(42) / 42 * 6
    rv30 = rsum(180) / 180 * 6
    lg = lambda x: np.log(np.maximum(x, 1e-12))
    X = np.c_[np.ones(len(cts)), lg(rv24), lg(rv7), lg(rv30)]
    tgt = np.r_[lg(rv24)[6:], np.full(6, np.nan)]
    t_end = np.r_[cts[6:], np.full(6, np.iinfo(np.int64).max)]
    ok = np.isfinite(X).all(axis=1) & np.isfinite(tgt) & origin
    p = np.full(len(cts), np.nan)
    if ok.sum() < 180:
        return p
    from ai_trader.research.trx_models import quarter_starts

    for qs in quarter_starts(int(cts[0]), int(cts[-1]) + 1):
        fit = ok & (t_end < qs)
        if fit.sum() < 180:
            continue
        qe = qs + 92 * D.DAY
        m = (cts >= qs) & (cts < qe) & np.isfinite(X).all(axis=1)
        if not m.any():
            continue
        b = np.linalg.lstsq(X[fit], tgt[fit], rcond=None)[0]
        res = tgt[fit] - X[fit] @ b
        df_, loc, sc = stats.t.fit(res)
        mu = X[m] @ b
        p[m] = stats.t.sf((lg(rv24)[m] - mu - loc) / sc, df_)
    return p


def voltf(cls: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    VOLTF.mkdir(parents=True, exist_ok=True)
    w = None
    for sym, b in D.sym_frames(D.BARS / f"{cls}_4h.parquet", ["sym", "cts", "close"]):
        b = b.sort("cts")
        cts = b["cts"].to_numpy()
        om = F.origin_mask(cls, "4h", cts)
        t = pa.table({"sym": pa.array([sym] * len(cts), pa.string()), "cts": pa.array(cts, pa.int64()),
                      "p": pa.array(har_p(cts, b["close"].to_numpy(), om), pa.float64())})
        if w is None:
            w = pq.ParquetWriter(VOLTF / f"{cls}.parquet", t.schema)
        w.write_table(t)
    w.close()


# ------------------------------------------------------------------ books


def day_of(cls: str, ts: np.ndarray) -> np.ndarray:
    if cls == "F":
        d, _ = D.ny_key(ts + D.HOUR, 24)
        return d
    return ts // D.DAY


def asof(src_cts: np.ndarray, src_v: np.ndarray, q: np.ndarray) -> np.ndarray:
    """value of the latest src row with src_cts <= q (NaN before the first)."""
    i = np.searchsorted(src_cts, q, side="right") - 1
    out = np.full(len(q), np.nan)
    ok = i >= 0
    out[ok] = src_v[i[ok]]
    return out


def mask_runs(lev: np.ndarray, p_dec: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Zero every constant-sign run of lev whose decision-bar p (p_dec[j] = p at the close before bar j) is not > thr."""
    out = lev.copy()
    sg = np.sign(lev)
    n, i = len(lev), 0
    while i < n:
        if sg[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and sg[j + 1] == sg[i]:
            j += 1
        if not (p_dec[i] > thr):
            out[i:j + 1] = 0.0
        i = j + 1
    return out


def pnl_from_lev(a: dict, lev: np.ndarray) -> dict:
    dl = np.abs(np.diff(np.r_[0.0, lev]))
    gross = lev * a["ret"]
    return {"lev": lev, "gross": gross, "tc": a["cost"] * dl, "tc0": a["cost_c0"] * dl, "fund": lev * a["fund"], "swap": np.abs(lev) * a["swap"]}


def books(cls: str, tf: str, gate: bool = False) -> None:
    """Daily class-book series (sum over the day of the per-timestamp mean over active symbols) for every config, plus the
    VOLTF-gated EW and (gate=True) the three P(GOOD)-gated EW books; trades of the extra books."""
    import pyarrow.parquet as pq

    vts = {}
    if (VOLTF / f"{cls}.parquet").exists():
        vt = pq.read_table(VOLTF / f"{cls}.parquet")
        sy = vt.column("sym").to_numpy(zero_copy_only=False)
        ct, pv = vt.column("cts").to_numpy(), vt.column("p").to_numpy(zero_copy_only=False)
        o = np.argsort(sy, kind="stable")
        us, st = np.unique(sy[o], return_index=True)
        en = np.r_[st[1:], len(o)]
        vts = {u: (ct[o[a:b]], pv[o[a:b]]) for u, a, b in zip(us, st, en, strict=True)}
        del vt, sy
    fc = {}
    if gate:
        from ai_trader.research import trx_stage1 as S1

        model, _ = S1.best_model()
        w = pl.read_parquet(S1.WF / f"{cls}_{tf}.parquet").filter(pl.col(f"p_{model}").is_finite())
        fc = {s: (g.sort("cts")["cts"].to_numpy(), g.sort("cts")[f"p_{model}"].to_numpy()) for (s,), g in w.group_by("sym")}
    cfgs = [*RU.CONFIGS, "voltf"] + (list(GATES) if gate else [])
    grid = np.unique(pq.read_table(D.BARS / f"{cls}_{tf}.parquet", columns=["cts"]).column("cts").to_numpy())
    dgrid = np.zeros(len(grid), dtype=np.int64)
    acc = {c: {k: np.zeros(len(grid)) for k in ("v", "v15", "v0", "n")} for c in cfgs}

    def add(c: str, m: np.ndarray, v: np.ndarray, v15: np.ndarray, v0: np.ndarray) -> None:
        idx = np.searchsorted(grid, cts[m])
        dgrid[idx] = day[m]
        np.add.at(acc[c]["v"], idx, v[m])
        np.add.at(acc[c]["v15"], idx, v15[m])
        np.add.at(acc[c]["v0"], idx, v0[m])
        np.add.at(acc[c]["n"], idx, 1.0)
    trs = []
    pcols = ["sym", "ts", "cts", "active"] + [f"{c}_{k}" for c in RU.CONFIGS for k in ("base", "x15")] + (
        [f"{c}_c0" for c in RU.CONFIGS] if cls == "F" else []) + ["ew_lev", "ew_sig"]
    bars = D.sym_frames(D.BARS / f"{cls}_{tf}.parquet")
    bsym, b = next(bars)
    for sym, p in D.sym_frames(RU.PNL / f"{cls}_{tf}.parquet", pcols):
        while bsym != sym:
            bsym, b = next(bars)
        p, b = p.sort("ts"), b.sort("ts")
        ts, cts = p["ts"].to_numpy(), p["cts"].to_numpy()
        act = p["active"].to_numpy() & (ts >= D.START_MS)
        day = day_of(cls, ts)
        for c in RU.CONFIGS:
            add(c, act, p[f"{c}_base"].to_numpy().astype(float), p[f"{c}_x15"].to_numpy().astype(float),
                (p[f"{c}_c0"] if cls == "F" else p[f"{c}_base"]).to_numpy().astype(float))
        a = RU.sym_arrays(b)
        cts_prev = np.r_[-1, cts[:-1]]
        extra = {}
        if sym in vts:
            pv = asof(vts[sym][0], vts[sym][1], cts_prev)
            extra["voltf"] = mask_runs(p["ew_lev"].to_numpy().astype(float), pv)
        else:
            extra["voltf"] = np.zeros(len(ts))
        win = np.ones(len(ts), bool)
        if gate:
            if sym in fc:
                pg = asof(fc[sym][0], fc[sym][1], cts_prev)
            else:
                pg = np.full(len(ts), np.nan)
            ew = np.nan_to_num(p["ew_sig"].to_numpy().astype(float), nan=np.nan)
            ew_dec = ew                                                   # run_book shifts s[j-1] -> bar j itself
            pg_dec = np.r_[pg[1:], np.nan]                                # gate known at the close of j for bar j+1
            for gname, fn in (("g50", lambda q: (q > 0.5).astype(float)), ("g60", lambda q: (q > 0.6).astype(float)),
                              ("gprop", lambda q: np.clip(q, 0, 1))):
                gv = np.where(np.isfinite(pg_dec), fn(np.nan_to_num(pg_dec)), 0.0)
                r = RU.run_book(a, np.where(np.isfinite(ew_dec), ew_dec * gv, np.nan))
                extra[gname] = r["lev"]
            win = np.isfinite(pg)                                         # S1 window: bars with a forecast
        for c, lev in extra.items():
            r = pnl_from_lev(a, lev)
            v = r["gross"] - r["tc"] - r["fund"] - r["swap"]
            v15 = r["gross"] - 1.5 * r["tc"] - r["fund"] - 1.5 * r["swap"]
            v0 = r["gross"] - r["tc0"] - r["fund"] - r["swap"]
            m = act & (win if c in GATES else True)
            add(c, m, v, v15, v0)
            carry = r["gross"] - r["fund"] - r["swap"]
            carry15 = r["gross"] - r["fund"] - 1.5 * r["swap"]
            tb, t15, t0 = (RU.trades(ts, lev, carry, a["cost"]), RU.trades(ts, lev, carry15, 1.5 * a["cost"]),
                           RU.trades(ts, lev, carry, a["cost_c0"]))
            for (e, x, nb), (_, x15, _), (_, x0, _) in zip(tb, t15, t0, strict=True):
                trs.append((sym, c, e, x / RU.R_SIGMA, x15 / RU.R_SIGMA, x0 / RU.R_SIGMA, nb))
    rows = []
    for c, d in acc.items():
        has = d["n"] > 0
        if not has.any():
            continue
        for k in ("v", "v15", "v0"):
            mean_t = d[k][has] / d["n"][has]
            ud, invd = np.unique(dgrid[has], return_inverse=True)
            rows.append(pl.DataFrame({"cfg": c, "var": k, "day": ud, "r": np.bincount(invd, weights=mean_t)}))
    BOOKS.mkdir(parents=True, exist_ok=True)
    pl.concat(rows).write_parquet(BOOKS / f"{cls}_{tf}{'_gate' if gate else ''}.parquet")
    pl.DataFrame(trs, schema={"sym": pl.Utf8, "cfg": pl.Utf8, "entry": pl.Int64, "R": pl.Float64, "R15": pl.Float64, "Rc0": pl.Float64,
                              "bars": pl.Int64}, orient="row").write_parquet(BOOKS / f"{cls}_{tf}{'_gate' if gate else ''}_trades.parquet")


# ------------------------------------------------------------------ statistics


def day_seg(cls: str, day: np.ndarray) -> np.ndarray:
    if cls == "F":
        cut, _ = D.ny_key(np.array([D.CUTOFF_MS + D.HOUR]), 24)
        return (day >= cut[0]).astype(np.int8)
    return (day * D.DAY >= D.CUTOFF_MS).astype(np.int8)


def dense(series: dict[str, pl.DataFrame], days: np.ndarray) -> np.ndarray:
    M_ = np.zeros((len(days), len(series)))
    for j, d in enumerate(series.values()):
        idx = np.searchsorted(days, d["day"].to_numpy())
        M_[idx, j] = d["r"].to_numpy()
    return M_


def sharpe(x: np.ndarray) -> float:
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return float(x.mean() / sd) if sd > 0 else 0.0


def dsr(r: np.ndarray, sr_trials: np.ndarray, N: int) -> dict:
    """Deflated Sharpe (Bailey & Lopez de Prado 2014) with N trials and the cross-config variance of per-period Sharpe."""
    T = len(r)
    sr = sharpe(r)
    sk, ku = float(stats.skew(r)), float(stats.kurtosis(r, fisher=False))
    v = float(np.var(sr_trials, ddof=1)) if len(sr_trials) > 1 else 0.0
    e = 0.5772156649
    sr0 = math.sqrt(v) * ((1 - e) * stats.norm.ppf(1 - 1 / N) + e * stats.norm.ppf(1 - 1 / (N * math.e)))
    den = math.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr ** 2, 1e-12))
    return {"sr_daily": sr, "sr0": sr0, "N": N, "T": T, "dsr": float(stats.norm.cdf((sr - sr0) * math.sqrt(max(T - 1, 1)) / den))}


def pbo_cpcv(Mx: np.ndarray, groups: int = 10, k: int = 2, embargo: int = 0) -> dict:
    T, N = Mx.shape
    gs = np.array_split(np.arange(T), groups)
    lam = []
    for test in itertools.combinations(range(groups), k):
        te = np.concatenate([gs[i] for i in test])
        ban = np.zeros(T, bool)
        for i in test:
            lo, hi = gs[i][0], gs[i][-1]
            ban[max(0, lo - embargo):min(T, hi + embargo + 1)] = True
        tr = np.flatnonzero(~ban)
        s_tr = np.array([sharpe(Mx[tr, j]) for j in range(N)])
        s_te = np.array([sharpe(Mx[te, j]) for j in range(N)])
        best = int(np.argmax(s_tr))
        rk = stats.rankdata(s_te)[best] / (N + 1)
        lam.append(math.log(rk / (1 - rk)))
    lam = np.array(lam)
    return {"pbo": float((lam <= 0).mean()), "splits": len(lam), "lambda_median": float(np.median(lam))}


def boot_sr_diff(a: np.ndarray, b: np.ndarray, block: int, reps: int = 2000) -> dict:
    rng = np.random.default_rng(SEED)
    n = len(a)
    obs = sharpe(a) - sharpe(b)
    ds = np.empty(reps)
    for i in range(reps):
        st = rng.integers(0, n, n // block + 1)
        idx = (st[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        ds[i] = sharpe(a[idx]) - sharpe(b[idx])
    return {"diff_daily": obs, "p_gt": float(np.mean(ds <= 0)), "ci90": [float(np.quantile(ds, 0.05)), float(np.quantile(ds, 0.95))]}


def trade_test(t: pl.DataFrame, cls: str, col: str, lag: int) -> dict:
    if t.height == 0:
        return {"n": 0}
    day = day_of(cls, t["entry"].to_numpy())
    d = pl.DataFrame({"d": day, "R": t[col].to_numpy()}).group_by("d").agg(pl.col("R").mean()).sort("d")
    r = nw_mean(d["R"].to_numpy(), lag)
    return {"n": t.height, "mean_R": float(t[col].mean()), "hit": float((t[col] > 0).mean()), "days": d.height, "t_day": r["t"],
            "p_gt_day": r["p_gt"], "mean_day": r["mean"]}


def cell_stats(cls: str, tf: str, cfgs: list[str], gate: bool = False) -> dict:
    suf = "_gate" if gate else ""
    bk = pl.read_parquet(BOOKS / f"{cls}_{tf}{suf}.parquet")
    tr_rules = pl.read_parquet(RU.PNL / f"{cls}_{tf}_trades.parquet")
    tr_x = pl.read_parquet(BOOKS / f"{cls}_{tf}{suf}_trades.parquet")
    lag = 20 if tf == "1d" else 5
    block = 20 if tf == "1d" else 5
    ann = math.sqrt(260 if cls == "F" else 365)
    out = {}
    for var in ("v", "v15", "v0"):
        ser = {c: bk.filter((pl.col("cfg") == c) & (pl.col("var") == var)).sort("day") for c in cfgs}
        ser = {c: s for c, s in ser.items() if s.height}
        if not ser:
            continue
        days = np.unique(np.concatenate([s["day"].to_numpy() for s in ser.values()]))
        Mx = dense(ser, days)
        seg = day_seg(cls, days)
        res = {}
        for j, c in enumerate(ser):
            col = {"v": "R", "v15": "R15", "v0": "Rc0"}[var]
            tt = tr_x if c in ("voltf", *GATES) else tr_rules
            t = tt.filter((pl.col("cfg") == c) & (pl.col("entry") >= D.START_MS))
            tseg = D.segment(t["entry"].to_numpy())
            rc = {}
            for si, s in enumerate(SEGS):
                x = Mx[seg == si, j]
                rc[s] = {"days": len(x), "sharpe_ann": sharpe(x) * ann if len(x) > 5 else None, "mean_day": float(x.mean()) if len(x) else None,
                         **trade_test(t.filter(pl.Series(tseg == si)), cls, col, lag)}
            res[c] = rc
        out[var] = {"cfgs": list(ser), "days": days.tolist(), "M": Mx, "seg": seg, "res": res, "block": block, "ann": ann}
    return out


def std_eval(cells: dict, cfgs_test: list[str], N: int, baselines: tuple[str, str] = ("ew", "voltf")) -> dict:
    """Apply the registered "std" rule per config and cell (base costs); 1.5x / C0 results reported alongside."""
    trials = []
    for c in cells.values():
        if "v" not in c:
            continue
        isd = c["v"]["seg"] == 0
        for j, _ in enumerate(c["v"]["cfgs"]):
            trials.append(sharpe(c["v"]["M"][isd, j]))
    trials = np.array(trials)
    out = {}
    for key, c in cells.items():
        if "v" not in c:
            continue
        v = c["v"]
        cf = [x for x in cfgs_test if x in v["cfgs"]]
        ps = [v["res"][x][SEGS[0]].get("p_gt_day", np.nan) for x in cf]
        hp = holm(ps)
        isd = v["seg"] == 0
        Mis = v["M"][isd]
        pbo = pbo_cpcv(Mis, embargo=v["block"]) if Mis.shape[0] >= 40 else {"pbo": None}
        cellr = {"pbo": pbo, "rows": {}}
        for x, h in zip(cf, hp, strict=True):
            j = v["cfgs"].index(x)
            r_is = v["res"][x][SEGS[0]]
            r_ho = v["res"][x][SEGS[1]]
            d = dsr(Mis[:, j], trials, N) if Mis.shape[0] > 30 else {"dsr": None}
            beats = {}
            for bname in baselines:
                if bname == x or bname not in v["cfgs"]:
                    continue
                jb = v["cfgs"].index(bname)
                beats[bname] = boot_sr_diff(Mis[:, j], Mis[:, jb], v["block"]) if Mis.shape[0] > 30 else {"p_gt": None}
            ok_is = (r_is.get("mean_day") or -1) > 0 and (r_is.get("mean_R") or -1) > 0 and np.isfinite(h) and h < 0.05
            ok_ho = (r_ho.get("n", 0) > 0 and np.sign(r_ho.get("mean_R") or 0) == 1 and (r_ho.get("t_day") or 0) >= 1)
            ok_dsr = (d.get("dsr") or 0) >= 0.95
            ok_pbo = pbo.get("pbo") is not None and pbo["pbo"] < 0.5
            ok_beat = all((b.get("p_gt") is not None and b["p_gt"] < 0.05) for b in beats.values()) and len(beats) == len(
                [b for b in baselines if b != x and b in v["cfgs"]])
            cellr["rows"][x] = {"is": r_is, "ho": r_ho, "holm_p": h, "dsr": d, "beats": beats,
                                "x15": {s: c["v15"]["res"][x][s] for s in SEGS} if "v15" in c else None,
                                "c0": {s: c["v0"]["res"][x][s] for s in SEGS} if "v0" in c and key.startswith("F") else None,
                                "pass": {"is": ok_is, "ho": ok_ho, "dsr": ok_dsr, "pbo": ok_pbo, "beats": ok_beat},
                                "std": bool(ok_is and ok_ho and ok_dsr and ok_pbo and ok_beat)}
        out[key] = cellr
    return out


def s2() -> dict:
    from ai_trader.research import trx_stage1 as S1

    cells = {f"{c}_{t}": cell_stats(c, t, [*RU.CONFIGS, "voltf"]) for c, t in CELLS if (BOOKS / f"{c}_{t}.parquet").exists()}
    res = std_eval(cells, list(RU.RULES) + ["ew"], N_S2)
    by_rule = {}
    for r in RU.RULES:
        cls_pass = {cl for k, c in res.items() for x, row in c["rows"].items() if x == r and row["std"] and k[0] in ("C", "F")
                    for cl in [k.split("_")[0]]}
        by_rule[r] = sorted(cls_pass)
    fam = any(len(v) >= 2 for v in by_rule.values())
    ref = {k: {"ew": c["rows"].get("ew", {}).get("is"), "ew_ho": c["rows"].get("ew", {}).get("ho"),
               "voltf": cells[k]["v"]["res"].get("voltf")} for k, c in res.items()}
    out = {"cells": res, "classes_passing_by_rule": by_rule, "reference": ref,
           "verdict": {SEGS[0]: "supports" if fam else "inconclusive", SEGS[1]: "supports" if fam else "inconclusive"}}
    S1.save("s2", out)
    return out


def s1() -> dict:
    from ai_trader.research import trx_stage1 as S1

    cells = {}
    for c, t in CELLS:
        if (BOOKS / f"{c}_{t}_gate.parquet").exists():
            cells[f"{c}_{t}"] = cell_stats(c, t, [*GATES, "ew", "voltf"], gate=True)
    res = std_eval(cells, list(GATES), N_S1)
    keys = [f"{c}_{t}" for c, t in MAIN_CELLS if f"{c}_{t}" in res]
    # Holm over 3 variants x 4 cells (registered); recompute across cells
    flat = [(k, g) for k in keys for g in GATES if g in res[k]["rows"]]
    hp = holm([res[k]["rows"][g]["is"].get("p_gt_day", np.nan) for k, g in flat])
    for (k, g), h in zip(flat, hp, strict=True):
        row = res[k]["rows"][g]
        row["holm_p"] = h
        row["pass"]["is"] = bool((row["is"].get("mean_R") or -1) > 0 and h < 0.05)
        row["std"] = all(row["pass"].values())
    n_std = sum(1 for k, g in flat if res[k]["rows"][g]["std"])
    out = {"cells": res, "n_std": n_std, "verdict": {SEGS[0]: "supports" if n_std >= 1 else "inconclusive",
                                                    SEGS[1]: "supports" if n_std >= 1 else "inconclusive"}}
    S1.save("s1", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["voltf", "books", "s2", "s1"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args()
    if a.cmd == "voltf":
        voltf(a.args[0])
    elif a.cmd == "books":
        books(a.args[0], a.args[1], a.gate)
    elif a.cmd == "s2":
        r = s2()
        print(json.dumps({"by_rule": r["classes_passing_by_rule"], "verdict": r["verdict"]}))
    else:
        r = s1()
        print(json.dumps({"n_std": r["n_std"], "verdict": r["verdict"]}))


if __name__ == "__main__":
    main()
