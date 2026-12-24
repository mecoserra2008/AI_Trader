"""OPTW1 statistics: every registered variant, the hypothesis verdicts, walk-forward, PBO, DSR, tails (block OPTW1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw1.run   -> data/research/optw1/results.json

Units: weekly net P&L in % of the USD 250k book; weeks Friday 08:00 -> Friday 08:00 by entry date; flat weeks = 0.
NW HAC t (lag 4) on weekly P&L; one-sided p; DSR (N = 349, SR variance from the cross-section of OPTW1 IS weekly Sharpes);
CSCV PBO (10 blocks) per family on common IS weeks; purged walk-forward (monthly expanding, >= 26 weeks history, 7-day
purge, holdout frozen at the last IS pick); BH q per family. Research / paper only.
"""

from __future__ import annotations

import itertools
import json
import math
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optw1.build import CAP, CUT, OUT
from ai_trader.research.vols_study import deflated_sharpe, holm, nw_mean, p_one

N_DSR = 349
LAG = 4
REPS = 2000
SEED = 20261224
CELLS = ("B1", "B7", "B7s", "E7", "E7s")
FC = {"M2": "F_M2", "V2": "F_V2", "HAR": "F_M0"}
DM_N = {"B1": (182, 91)}
HEAD_O1 = ("M2", "dm", 0.25, "short")


# ====================================================================== helpers
def fridays(a: date, b: date) -> list[date]:
    out, d = [], a
    while d <= b:
        out.append(d)
        d += timedelta(days=7)
    return out


def seg_of(w: date) -> str:
    return "IS" if w < CUT else "HO"


def stats(x: np.ndarray, weeks: list[date]) -> dict:
    out = {}
    for s in ("IS", "HO"):
        m = np.array([seg_of(w) == s for w in weeks])
        v = np.asarray(x, float)[m]
        v = v[np.isfinite(v)]
        if len(v) < 5:
            out[s] = {"n": int(len(v)), "mean": float(np.mean(v)) if len(v) else float("nan"), "t": float("nan"), "p": float("nan"),
                      "sharpe": float("nan")}
            continue
        r = nw_mean(v, LAG)
        sd = np.std(v, ddof=1)
        out[s] = {"n": int(len(v)), "mean": r["mean"], "t": r["t"], "p": p_one(r["t"]), "p_neg": p_one(r["t"], "lt"),
                  "sharpe": float(v.mean() / sd * math.sqrt(52)) if sd > 0 else float("nan"), "sr_w": float(v.mean() / sd) if sd > 0 else float("nan")}
    return out


def tails(x: np.ndarray, weeks: list[date]) -> dict:
    v = np.asarray(x, float)
    ok = np.isfinite(v)
    v, w = v[ok], [wk for wk, o in zip(weeks, ok, strict=True) if o]
    if len(v) == 0:
        return {}
    srt = np.sort(v)
    eq = np.cumsum(v)
    dd = eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]
    return {"cvar95": float(srt[: max(1, int(math.ceil(0.05 * len(v))))].mean()), "cvar99": float(srt[: max(1, int(math.ceil(0.01 * len(v))))].mean()),
            "worst": float(v.min()), "worst_week": str(w[int(np.argmin(v))]), "mdd": float(dd.min()), "total": float(v.sum())}


def per_year(x: np.ndarray, weeks: list[date]) -> dict:
    out = {}
    for y in sorted({w.year for w in weeks}):
        v = np.array([a for a, w in zip(x, weeks, strict=True) if w.year == y and np.isfinite(a)])
        if len(v):
            out[y] = round(float(v.mean()), 4)
    return out


def weekly(df: pl.DataFrame, col: str, mask: np.ndarray, weeks: list[date], scale: float = 100.0 / CAP) -> np.ndarray:
    """Sum of col over entries with mask, per week in `weeks` (0 when nothing traded that week; NaN if the trade value is
    missing)."""
    idx = {w: i for i, w in enumerate(weeks)}
    out = np.zeros(len(weeks))
    wk = df["week"].to_list()
    val = df[col].to_numpy().astype(float)
    for w, v, m in zip(wk, val, mask, strict=True):
        if m and w in idx:
            out[idx[w]] += v * scale if np.isfinite(v) else 0.0
    return out


def boot_idx(n: int, rng: np.random.Generator, block: float = 4.0) -> np.ndarray:
    """Stationary bootstrap indices (mean block length `block`)."""
    out = np.empty(n, dtype=int)
    i = rng.integers(n)
    for k in range(n):
        if k > 0 and rng.random() < 1.0 / block:
            i = rng.integers(n)
        out[k] = i
        i = (i + 1) % n
    return out


def sr(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    sd = np.std(x, ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / sd * math.sqrt(52)) if sd > 0 else float("nan")


def boot_sr_diff(a: np.ndarray, b: np.ndarray, reps: int = REPS, seed: int = SEED) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 20:
        return {"diff": float("nan"), "p_le0": float("nan")}
    rng = np.random.default_rng(seed)
    d0 = sr(a) - sr(b)
    ds = []
    for _ in range(reps):
        ix = boot_idx(len(a), rng)
        ds.append(sr(a[ix]) - sr(b[ix]))
    ds = np.array(ds)
    ds = ds[np.isfinite(ds)]
    return {"diff": d0, "p_le0": float(np.mean(ds <= 0)), "ci90": [float(np.percentile(ds, 5)), float(np.percentile(ds, 95))], "n": int(len(a))}


def bh(p: dict[str, float]) -> dict[str, float]:
    items = sorted((v, k) for k, v in p.items() if np.isfinite(v))
    m = len(items)
    out, run = {}, 1.0
    for i in range(m - 1, -1, -1):
        v, k = items[i]
        run = min(run, v * m / (i + 1))
        out[k] = run
    for k in p:
        out.setdefault(k, float("nan"))
    return out


def cscv_pbo(M: np.ndarray, blocks: int = 10) -> dict:
    T, N = M.shape
    if N < 2 or T < blocks * 4:
        return {"pbo": float("nan"), "splits": 0, "T": int(T), "N": int(N)}
    G = np.array_split(np.arange(T), blocks)
    lg = []

    def srs(X):
        sd = X.std(axis=0, ddof=1)
        return np.where(sd > 0, X.mean(axis=0) / np.where(sd > 0, sd, 1), -1e9)

    for c in itertools.combinations(range(blocks), blocks // 2):
        tr = np.concatenate([G[g] for g in c])
        te = np.concatenate([G[g] for g in range(blocks) if g not in c])
        j = int(np.argmax(srs(M[tr])))
        s = srs(M[te])
        rank = (np.sum(s < s[j]) + 0.5 * (np.sum(s == s[j]) - 1) + 1) / (N + 1)
        lg.append(math.log(rank / (1 - rank)))
    lg = np.array(lg)
    return {"pbo": float((lg <= 0).mean()), "splits": int(len(lg)), "T": int(T), "N": int(N)}


def walk_forward(streams: dict[str, np.ndarray], weeks: list[date], min_hist: int = 26) -> dict:
    """Monthly expanding selection on IS weeks (training weeks < refit date - 7 d), best trailing Sharpe among variants with
    >= min_hist finite weeks; HO frozen at the last IS pick. Returns the OOS stream (NaN before the first pick)."""
    names = list(streams)
    M = np.column_stack([streams[k] for k in names])
    W = np.array(weeks)
    out = np.full(len(weeks), np.nan)
    picks = []
    months = sorted({date(w.year, w.month, 1) for w in weeks if w < CUT})
    last = None
    for m in months:
        tr = W < (m - timedelta(days=7))
        if tr.sum() < min_hist:
            continue
        best, bj = -1e9, None
        for j in range(M.shape[1]):
            v = M[tr, j]
            v = v[np.isfinite(v)]
            if len(v) < min_hist:
                continue
            sd = v.std(ddof=1)
            s = v.mean() / sd if sd > 0 else -1e9
            if s > best:
                best, bj = s, j
        if bj is None:
            continue
        last = bj
        picks.append((str(m), names[bj]))
        sel = np.array([(w >= m) and (w < (date(m.year + (m.month // 12), m.month % 12 + 1, 1))) for w in weeks])
        out[sel] = np.nan_to_num(M[sel, bj], nan=0.0)
    if last is not None:
        ho = W >= CUT
        out[ho] = np.nan_to_num(M[ho, last], nan=0.0)
    return {"stream": out, "picks": picks, "ho_pick": names[last] if last is not None else None,
            "n_switches": int(sum(1 for i in range(1, len(picks)) if picks[i][1] != picks[i - 1][1]))}


def tier3a(st: dict) -> dict:
    is_, ho = st["IS"], st["HO"]
    sup = bool(np.isfinite(is_.get("p", np.nan)) and is_["mean"] > 0 and is_["p"] < 0.15 and np.isfinite(ho.get("mean", np.nan)) and ho["mean"] > 0)
    con = bool(np.isfinite(is_.get("p_neg", np.nan)) and is_["mean"] < 0 and is_["p_neg"] < 0.05 and np.isfinite(ho.get("mean", np.nan)) and ho["mean"] <= 0)
    return {"supports_3a": sup, "contradicts": con, "verdict": "supports (3a tier)" if sup else ("contradicts" if con else "inconclusive")}


# ====================================================================== O1 / O2
def demean(s: np.ndarray, n: int, need: int) -> np.ndarray:
    out = np.full(len(s), np.nan)
    for i in range(len(s)):
        h = s[max(0, i - n): i]
        h = h[np.isfinite(h)]
        if len(h) >= need and np.isfinite(s[i]):
            out[i] = s[i] - np.median(h)
    return out


def o1_signals(o12: pl.DataFrame) -> dict[str, pl.DataFrame]:
    out = {}
    for cell in CELLS:
        d = o12.filter(pl.col("cell") == cell).sort("entry")
        n, need = DM_N.get(cell, (52, 26))
        add = {}
        for fk, col in FC.items():
            s = (d["lniv2tau"] - d[col].log()).to_numpy().astype(float)
            add[f"s_raw_{fk}"] = s
            add[f"s_dm_{fk}"] = demean(s, n, need)
        out[cell] = d.with_columns([pl.Series(k, v) for k, v in add.items()])
    return out


def cell_weeks(d: pl.DataFrame) -> list[date]:
    return fridays(d["week"].min(), d["week"].max())


def o1_variant(d: pl.DataFrame, weeks: list[date], fk: str, sig: str, c: float, side: str, tag: str = "b") -> tuple[np.ndarray, dict]:
    s = d[f"s_{sig}_{fk}"].to_numpy().astype(float)
    ok = np.isfinite(s)
    short = ok & (s > c)
    long_ = ok & (s < -c) if side in ("two", "long") else np.zeros(len(s), bool)
    if side == "long":
        short = np.zeros(len(s), bool)
    x = weekly(d, f"short_D24_TAKER_{tag}", short, weeks) + weekly(d, f"long_D24_TAKER_{tag}", long_, weeks)
    first = d["week"].to_numpy()[ok]
    if len(first) == 0:
        return np.full(len(weeks), np.nan), {"on_short": 0.0, "on_long": 0.0}
    x = np.where(np.array(weeks) < first.min(), np.nan, x)
    return x, {"on_short": float(short[ok].mean()), "on_long": float(long_[ok].mean()), "n_short": int(short.sum()), "n_long": int(long_.sum()),
               "n_eligible": int(ok.sum()), "start": str(first.min())}


def run_o1(sig: dict[str, pl.DataFrame]) -> dict:
    res = {"variants": {}, "streams": {}, "always": {}, "info": {}}
    for cell, d in sig.items():
        weeks = cell_weeks(d)
        res["info"][cell] = {"entries": d.height, "weeks": len(weeks), "first": str(weeks[0]), "last": str(weeks[-1]),
                             "src_counts": {r[0]: int(r[1]) for r in d["src"].value_counts().iter_rows()}}
        # signal-bias diagnostics (information)
        for fk in FC:
            s = d[f"s_raw_{fk}"].to_numpy().astype(float)
            s = s[np.isfinite(s)]
            res["info"][cell][f"s_raw_{fk}_mean"] = float(s.mean()) if len(s) else float("nan")
            res["info"][cell][f"s_raw_{fk}_share_pos"] = float((s > 0).mean()) if len(s) else float("nan")
        for side in ("short", "long"):
            for tag in ("b", "x"):
                x = weekly(d, f"{side}_D24_TAKER_{tag}", np.ones(d.height, bool), weeks)
                res["always"][f"{cell}_{side}_{tag}"] = {"stats": stats(x, weeks), "tails": tails(x, weeks), "per_year": per_year(x, weeks)}
                if tag == "b":
                    res["streams"][f"ALWAYS_{cell}_{side}"] = (x, weeks)
        for fk in FC:
            for sg in ("raw", "dm"):
                for c in (0.0, 0.25, 0.5):
                    for side in ("short", "two"):
                        name = f"O1_{cell}_{fk}_{sg}_c{c}_{side}"
                        x, info = o1_variant(d, weeks, fk, sg, c, side)
                        x15, _ = o1_variant(d, weeks, fk, sg, c, side, "x")
                        res["variants"][name] = {"stats": stats(x, weeks), "stats_x15": stats(x15, weeks), **info}
                        res["streams"][name] = (x, weeks)
        # long-only headline branch (H-OPTW1-4)
        x, info = o1_variant(d, weeks, "M2", "dm", 0.25, "long")
        res["streams"][f"O1L_{cell}"] = (x, weeks)
        res["variants"][f"O1L_{cell}"] = {"stats": stats(x, weeks), "stats_x15": stats(o1_variant(d, weeks, "M2", "dm", 0.25, "long", "x")[0], weeks), **info}
    return res


def placebo(d: pl.DataFrame, weeks: list[date], mask_on: np.ndarray, reps: int = REPS, seed: int = SEED) -> dict:
    """Random gates on the cell's IS eligible entries with the headline's IS on-share; p = share of placebo IS Sharpes >=
    the headline's IS Sharpe."""
    seg = np.array([w < CUT for w in d["week"].to_list()])
    elig = np.isfinite(d["s_dm_M2"].to_numpy().astype(float)) & seg
    on = mask_on & elig
    share = on.sum() / max(elig.sum(), 1)
    wis = [w for w in weeks if w < CUT]
    x0 = weekly(d, "short_D24_TAKER_b", on, wis)
    first = d["week"].to_numpy()[elig].min()
    keep = np.array(wis) >= first
    s0 = sr(x0[keep])
    rng = np.random.default_rng(seed)
    sims = []
    idx = np.flatnonzero(elig)
    for _ in range(reps):
        m = np.zeros(d.height, bool)
        m[idx[rng.random(len(idx)) < share]] = True
        sims.append(sr(weekly(d, "short_D24_TAKER_b", m, wis)[keep]))
    sims = np.array(sims)
    sims = sims[np.isfinite(sims)]
    return {"headline_is_sharpe": s0, "on_share": float(share), "placebo_mean": float(sims.mean()), "placebo_p95": float(np.percentile(sims, 95)),
            "p": float(np.mean(sims >= s0))}


def h3_info(d: pl.DataFrame, fk: str) -> dict:
    """Realised VRP regression on s (NW slope) and the expanding monthly OOS R2 of [1, s] vs [1, ln IV^2 tau], DM t."""
    from ai_trader.research.vols_study import nw_var

    s = d[f"s_raw_{fk}"].to_numpy().astype(float)
    a = d["lniv2tau"].to_numpy().astype(float)
    y = a - np.log(d["RV_real"].to_numpy().astype(float))
    ent = d["entry"].to_list()
    out = {}
    for segn in ("IS", "HO"):
        m = np.isfinite(s) & np.isfinite(y) & np.array([(e < CUT) == (segn == "IS") for e in ent])
        if m.sum() < 20:
            continue
        X = np.column_stack([np.ones(m.sum()), s[m]])
        b = np.linalg.lstsq(X, y[m], rcond=None)[0]
        e = y[m] - X @ b
        Xi = np.linalg.inv(X.T @ X)
        Sv = nw_var(X * e[:, None], 5)
        V = Xi @ Sv @ Xi
        out[segn] = {"n": int(m.sum()), "slope": float(b[1]), "t": float(b[1] / math.sqrt(V[1, 1])), "mean_vrp": float(y[m].mean())}
    # OOS: expanding monthly refits
    months = sorted({date(e.year, e.month, 1) for e in ent})
    ea, eb, segs = [], [], []
    for mth in months:
        tr = np.array([e < mth - timedelta(days=7) for e in ent]) & np.isfinite(s) & np.isfinite(y)
        te = np.array([date(e.year, e.month, 1) == mth for e in ent]) & np.isfinite(s) & np.isfinite(y)
        if tr.sum() < 40 or te.sum() == 0:
            continue
        XA = np.column_stack([np.ones(tr.sum()), s[tr]])
        XB = np.column_stack([np.ones(tr.sum()), a[tr]])
        ba = np.linalg.lstsq(XA, y[tr], rcond=None)[0]
        bb = np.linalg.lstsq(XB, y[tr], rcond=None)[0]
        ea += list((y[te] - np.column_stack([np.ones(te.sum()), s[te]]) @ ba) ** 2)
        eb += list((y[te] - np.column_stack([np.ones(te.sum()), a[te]]) @ bb) ** 2)
        segs += ["IS" if mth < CUT else "HO"] * int(te.sum())
    ea, eb, segs = np.array(ea), np.array(eb), np.array(segs)
    for segn in ("IS", "HO"):
        m = segs == segn
        if m.sum() < 10:
            continue
        dd = eb[m] - ea[m]
        r = nw_mean(dd, 5)
        out[f"oos_{segn}"] = {"n": int(m.sum()), "mse_s": float(ea[m].mean()), "mse_iv": float(eb[m].mean()),
                              "r2_gain": float(1 - ea[m].mean() / eb[m].mean()), "dm_t": r["t"]}
    return out


def run_o2(o12: pl.DataFrame, sig: dict[str, pl.DataFrame]) -> dict:
    res = {"variants": {}, "streams": {}, "maker_stats": {}}
    from ai_trader.research.optw1.core import EXECS, SCHEMES

    for cell in ("B7", "E7", "B1"):
        d = sig[cell]
        weeks = cell_weeks(d)
        s = d["s_dm_M2"].to_numpy().astype(float)
        gate = np.isfinite(s) & (s > 0.25)
        gstart = d["week"].to_numpy()[np.isfinite(s)].min()
        for book, mask in (("AO", np.ones(d.height, bool)), ("G", gate)):
            for sc in SCHEMES:
                for ex in EXECS:
                    col = f"short_{sc}_{ex}_b"
                    name = f"O2_{book}_{cell}_{sc}_{ex}"
                    x = weekly(d, col, mask, weeks)
                    if book == "G":
                        x = np.where(np.array(weeks) < gstart, np.nan, x)
                    rec = {"stats": stats(x, weeks)}
                    if sc == "D24" and ex == "MCHASE":
                        x15 = weekly(d, "short_D24_MCHASE_x", mask, weeks)
                        if book == "G":
                            x15 = np.where(np.array(weeks) < gstart, np.nan, x15)
                        rec["stats_x15"] = stats(x15, weeks)
                        rec["tails"] = tails(x, weeks)
                        rec["per_year"] = per_year(x, weeks)
                    res["variants"][name] = rec
                    res["streams"][name] = (x, weeks)
                    if book == "AO" and ex != "TAKER":
                        nm = d[f"nmk_{sc}_{ex}"].to_numpy().astype(float)
                        nc = d[f"nch_{sc}_{ex}"].to_numpy().astype(float)
                        res["maker_stats"][f"{cell}_{sc}_{ex}"] = {"maker_fills_per_trade": float(np.nanmean(nm)), "chases_per_trade": float(np.nanmean(nc)),
                                                                   "maker_share": float(np.nansum(nm) / max(np.nansum(nm) + np.nansum(nc), 1))}
    return res


# ====================================================================== O3 / O5
def run_o35(o35: pl.DataFrame, sg: pl.DataFrame) -> dict:
    res = {"variants": {}, "streams": {}, "robust": {}}
    sgd = {r["entry"]: r for r in sg.iter_rows(named=True)}

    def stream(d: pl.DataFrame, zcol: str, z0: float, direction: str, pos_col: str, neg_col: str, tag: str = "b") -> tuple[np.ndarray, list[date], dict]:
        # pos_col = the trade taken when z > z0 under mean reversion
        weeks_all = d["week"].to_list()
        z = np.array([sgd.get(w, {}).get(zcol, float("nan")) for w in weeks_all], float)
        hi = np.isfinite(z) & (z > z0)
        lo = np.isfinite(z) & (z < -z0)
        a_col, b_col = (pos_col, neg_col) if direction == "MR" else (neg_col, pos_col)
        ok_rows = np.isfinite(z)
        if not ok_rows.any():
            return np.array([]), [], {}
        weeks = fridays(min(np.array(weeks_all)[ok_rows]), max(weeks_all))
        x = weekly(d, f"{a_col}_{tag}", hi, weeks) + weekly(d, f"{b_col}_{tag}", lo, weeks)
        return x, weeks, {"on": float((hi | lo)[ok_rows].mean()), "n_hi": int(hi.sum()), "n_lo": int(lo.sum())}

    def add(name: str, d, zcol, z0, direction, pc, nc, extra_tags=("x",)):
        x, weeks, info = stream(d, zcol, z0, direction, pc, nc)
        if len(weeks) == 0:
            return
        rec = {"stats": stats(x, weeks), **info}
        if "x" in extra_tags:
            x15, w15, _ = stream(d, zcol, z0, direction, pc, nc, "x")
            rec["stats_x15"] = stats(x15, w15)
        rec["tails"] = tails(x, weeks)
        rec["per_year"] = per_year(x, weeks)
        res["variants"][name] = rec
        res["streams"][name] = (x, weeks)

    for coin in ("BTC", "ETH"):
        d = o35.filter(pl.col("coin") == coin).sort("entry")
        for direction in ("MR", "MOM"):
            for z0 in (1.0, 1.5):
                add(f"O3a_{coin}_{direction}_z{z0}", d, f"z_cal_svi_{coin}", z0, direction, "CAL_SF", "CAL_LF")
                add(f"O3b_{coin}_{direction}_z{z0}", d, f"z_cal_dvol_{coin}", z0, direction, "CAL_SF", "CAL_LF")
                add(f"O3c_{coin}_{direction}_z{z0}", d, f"z_lvl_dvol_{coin}", z0, direction, "S30_S", "S30_L")
        if coin == "BTC":
            dp = d.filter(pl.col("CAL_SF_prints_b").is_not_null()) if "CAL_SF_prints_b" in d.columns else None
            if dp is not None and dp.height:
                x, weeks, info = stream(dp, "z_cal_svi_BTC", 1.0, "MR", "CAL_SF_prints", "CAL_LF_prints")
                xs, ws, _ = stream(dp, "z_cal_svi_BTC", 1.0, "MR", "CAL_SF", "CAL_LF")
                res["robust"]["O3a_BTC_MR_z1.0_front_prints"] = {"stats": stats(x, weeks), "same_weeks_svi": stats(xs, ws), **info}
    d = o35.filter(pl.col("coin") == "XA").sort("entry")
    for sgn in ("svi", "dvol"):
        for struct in ("S30", "S7"):
            for direction in ("MR", "MOM"):
                for z0 in (1.0, 1.5):
                    add(f"O5_{sgn}_{struct}_{direction}_z{z0}", d, f"z_xa_{sgn}", z0, direction, f"X_{struct}_SE", f"X_{struct}_LE")
    dp = d.filter(pl.col("X_S7p_SE_b").is_not_null()) if "X_S7p_SE_b" in d.columns else None
    if dp is not None and dp.height:
        x, weeks, info = stream(dp, "z_xa_svi", 1.0, "MR", "X_S7p_SE", "X_S7p_LE")
        xs, ws, _ = stream(dp, "z_xa_svi", 1.0, "MR", "X_S7_SE", "X_S7_LE")
        res["robust"]["O5_svi_S7_MR_z1.0_btc_prints"] = {"stats": stats(x, weeks), "same_weeks_svi": stats(xs, ws), **info}
    return res


# ====================================================================== family-level
def family_block(streams: dict[str, tuple[np.ndarray, list[date]]], names: list[str]) -> dict:
    allw = sorted({w for k in names for w in streams[k][1]})
    al = {}
    for k in names:
        x, w = streams[k]
        idx = {ww: i for i, ww in enumerate(w)}
        al[k] = np.array([x[idx[ww]] if ww in idx else np.nan for ww in allw])
    wf = walk_forward(al, allw)
    M = np.column_stack([al[k] for k in names])
    isw = np.array([w < CUT for w in allw])
    common = isw & np.all(np.isfinite(M), axis=1)
    pbo = cscv_pbo(M[common])
    wst = stats(wf["stream"], allw)
    return {"wf": {"stats": wst, "picks": wf["picks"][-6:], "n_picks": len(wf["picks"]), "ho_pick": wf["ho_pick"], "n_switches": wf["n_switches"],
                   "first_oos_week": str(allw[int(np.flatnonzero(np.isfinite(wf["stream"]))[0])]) if np.isfinite(wf["stream"]).any() else None,
                   "verdict": tier3a(wst)}, "pbo": pbo, "wf_stream": (wf["stream"], allw)}


def main() -> int:
    o12 = pl.read_parquet(OUT / "o12.parquet")
    o35 = pl.read_parquet(OUT / "o35.parquet")
    sg = pl.read_parquet(OUT / "sig_o35.parquet")
    sig = o1_signals(o12)
    R: dict = {"units": "weekly net P&L, % of USD 250k book", "N_dsr": N_DSR}
    o1 = run_o1(sig)
    o2 = run_o2(o12, sig)
    o35r = run_o35(o35, sg)
    fams = {"O1": [k for k in o1["variants"] if k.startswith("O1_")], "O2": list(o2["variants"]),
            "O3": [k for k in o35r["variants"] if k.startswith("O3")], "O5": [k for k in o35r["variants"] if k.startswith("O5")]}
    allv = {**o1["variants"], **o2["variants"], **o35r["variants"]}
    alls = {**o1["streams"], **o2["streams"], **o35r["streams"]}
    n_var = sum(len(v) for v in fams.values())
    srs = np.array([allv[k]["stats"]["IS"].get("sr_w", np.nan) for f in fams.values() for k in f])
    var_sr = float(np.nanvar(srs, ddof=1))
    R["n_variants"] = n_var
    R["var_sr_weekly"] = var_sr
    for f, names in fams.items():
        q = bh({k: allv[k]["stats"]["IS"].get("p", np.nan) for k in names})
        for k in names:
            x, w = alls[k]
            m = np.array([ww < CUT for ww in w]) & np.isfinite(x)
            allv[k]["dsr"] = deflated_sharpe(x[m], N_DSR, var_sr, 52).get("dsr", float("nan"))
            allv[k]["bh_q"] = q[k]
            allv[k]["tier"] = tier3a(allv[k]["stats"])
    # ---------------- hypotheses
    H: dict = {}
    # H1: O1 headline per cell
    h1 = {}
    for cell in CELLS:
        k = f"O1_{cell}_M2_dm_c0.25_short"
        h1[cell] = {"name": k, **{kk: allv[k][kk] for kk in ("stats", "stats_x15", "dsr", "bh_q", "tier", "on_short", "n_short", "start")}}
    hol = holm({c: h1[c]["stats"]["IS"]["p"] for c in CELLS})
    for c in CELLS:
        h1[c]["holm_is"] = hol[c]
    H["H-OPTW1-1"] = {"cells": h1, "verdict_any_3a": any(h1[c]["tier"]["supports_3a"] for c in CELLS),
                      "contradicts_cells": [c for c in CELLS if h1[c]["tier"]["contradicts"]]}
    # H2: gate vs always-on and placebo
    h2 = {}
    for cell in CELLS:
        d = sig[cell]
        weeks = cell_weeks(d)
        xg, _ = o1["streams"][f"O1_{cell}_M2_dm_c0.25_short"]
        xa, _ = o1["streams"][f"ALWAYS_{cell}_short"]
        isw = np.array([w < CUT for w in weeks])
        hof = ~isw
        okg = np.isfinite(xg)
        bs = boot_sr_diff(xg[isw & okg], xa[isw & okg])
        s = d["s_dm_M2"].to_numpy().astype(float)
        pl_ = placebo(d, weeks, np.isfinite(s) & (s > 0.25))
        ho_diff = float(np.nanmean(xg[hof & okg]) - np.nanmean(xa[hof & okg])) if (hof & okg).any() else float("nan")
        ho_sr_diff = sr(xg[hof & okg]) - sr(xa[hof & okg]) if (hof & okg).sum() > 5 else float("nan")
        sup = bool(bs["p_le0"] < 0.15 and pl_["p"] < 0.15 and np.isfinite(ho_sr_diff) and ho_sr_diff > 0)
        con = bool(pl_["p"] > 0.85 and bs["p_le0"] > 0.95)
        h2[cell] = {"boot": bs, "placebo": pl_, "ho_mean_diff": ho_diff, "ho_sharpe_diff": ho_sr_diff,
                    "verdict": "supports (3a tier)" if sup else ("contradicts" if con else "inconclusive")}
    H["H-OPTW1-2"] = {"cells": h2}
    # H3: forecaster comparison
    h3 = {"info": {}, "trade": {}}
    for cell in CELLS:
        d = sig[cell]
        weeks = cell_weeks(d)
        h3["info"][cell] = {fk: h3_info(d, fk) for fk in FC}
        common = np.isfinite(d["s_dm_M2"].to_numpy().astype(float)) & np.isfinite(d["s_dm_V2"].to_numpy().astype(float)) & np.isfinite(d["s_dm_HAR"].to_numpy().astype(float))
        st0 = d["week"].to_numpy()[common].min()
        dd = d.filter(pl.Series(common))
        cw = [w for w in weeks if w >= st0]
        xs = {}
        for fk in FC:
            s = dd[f"s_dm_{fk}"].to_numpy().astype(float)
            xs[fk] = weekly(dd, "short_D24_TAKER_b", s > 0.25, cw)
        rec = {"common_start": str(st0)}
        for fk in ("M2", "V2"):
            diff = xs[fk] - xs["HAR"]
            rec[f"{fk}_minus_HAR"] = stats(diff, cw)
        h3["trade"][cell] = rec
    for fk in ("M2", "V2"):
        n_pos = sum(1 for c in CELLS if h3["trade"][c][f"{fk}_minus_HAR"]["IS"]["mean"] > 0 and h3["trade"][c][f"{fk}_minus_HAR"]["IS"]["p"] < 0.15)
        n_neg = sum(1 for c in CELLS if h3["trade"][c][f"{fk}_minus_HAR"]["IS"]["mean"] < 0 and h3["trade"][c][f"{fk}_minus_HAR"]["IS"]["p_neg"] < 0.05)
        ho_pool = float(np.nanmean([h3["trade"][c][f"{fk}_minus_HAR"]["HO"]["mean"] for c in CELLS]))
        h3[f"verdict_{fk}"] = ("supports (3a tier)" if (n_pos >= 3 and ho_pool > 0) else ("contradicts" if n_neg >= 3 else "inconclusive"))
        h3[f"counts_{fk}"] = {"n_pos_p15": n_pos, "n_neg_p05": n_neg, "ho_pooled_mean_diff": ho_pool}
    H["H-OPTW1-3"] = h3
    # H4 long branch
    H["H-OPTW1-4"] = {"cells": {c: {**allv[f"O1L_{c}"], "tier": tier3a(allv[f"O1L_{c}"]["stats"])} for c in CELLS}}
    # H5 / H8 / H13 walk-forward + PBO
    fb = {f: family_block(alls, names) for f, names in fams.items()}
    for f in fb:
        x, w = fb[f]["wf_stream"]
        m = np.array([ww < CUT for ww in w]) & np.isfinite(x)
        fb[f]["wf"]["dsr"] = deflated_sharpe(x[m], N_DSR, var_sr, 52).get("dsr", float("nan"))
        fb[f]["wf"]["tails"] = tails(x, w)
        fb[f]["wf"]["per_year"] = per_year(np.nan_to_num(x, nan=0.0), w)
    H["H-OPTW1-5"] = {k: v for k, v in fb["O1"].items() if k != "wf_stream"}
    # H6 maker-hedged always-on, H7 maker minus taker
    h6, h7 = {}, {}
    for cell in ("B7", "E7", "B1"):
        k = f"O2_AO_{cell}_D24_MCHASE"
        v = allv[k]
        h6[cell] = {"name": k, "stats": v["stats"], "stats_x15": v["stats_x15"], "dsr": v["dsr"], "bh_q": v["bh_q"], "tier": v["tier"],
                    "tails": v["tails"], "per_year": v["per_year"], "taker": allv[f"O2_AO_{cell}_D24_TAKER"]["stats"]}
        xm, w = alls[k]
        xt, _ = alls[f"O2_AO_{cell}_D24_TAKER"]
        h7[cell] = stats(xm - xt, w)
    H["H-OPTW1-6"] = {"cells": h6, "holm_is": holm({c: h6[c]["stats"]["IS"]["p"] for c in h6})}
    npos = sum(1 for c in h7 if h7[c]["IS"]["mean"] > 0 and h7[c]["IS"]["p"] < 0.15)
    nneg = sum(1 for c in h7 if h7[c]["IS"]["mean"] < 0 and h7[c]["IS"]["p_neg"] < 0.05)
    hop = float(np.nanmean([h7[c]["HO"]["mean"] for c in h7]))
    H["H-OPTW1-7"] = {"cells": h7, "n_pos_p15": npos, "n_neg_p05": nneg, "ho_pooled": hop,
                      "verdict": "supports (3a tier)" if (npos >= 2 and hop > 0) else ("contradicts" if nneg >= 2 else "inconclusive")}
    H["H-OPTW1-8"] = {k: v for k, v in fb["O2"].items() if k != "wf_stream"}
    for hid, pref in (("H-OPTW1-9", "O3a"), ("H-OPTW1-10", "O3b"), ("H-OPTW1-11", "O3c")):
        H[hid] = {"cells": {coin: {"name": f"{pref}_{coin}_MR_z1.0", **{kk: allv[f"{pref}_{coin}_MR_z1.0"].get(kk) for kk in ("stats", "stats_x15", "dsr", "bh_q", "tier", "on", "tails", "per_year")}}
                            for coin in ("BTC", "ETH")}}
    H["H-OPTW1-12"] = {"headline": {"name": "O5_svi_S30_MR_z1.0", **{kk: allv["O5_svi_S30_MR_z1.0"].get(kk) for kk in ("stats", "stats_x15", "dsr", "bh_q", "tier", "on", "tails", "per_year")}},
                       "wf": {k: v for k, v in fb["O5"].items() if k != "wf_stream"}}
    H["H-OPTW1-13"] = {"O3": {k: v for k, v in fb["O3"].items() if k != "wf_stream"}, "O5": {k: v for k, v in fb["O5"].items() if k != "wf_stream"}}
    # grid candidates under the non-headline rule
    cands = []
    for f, names in fams.items():
        for k in names:
            v = allv[k]
            st = v["stats"]
            if st["IS"].get("p", 1) < 0.15 and st["IS"]["mean"] > 0 and st["HO"].get("mean", -1) > 0:
                cands.append({"name": k, "family": f, "is_mean": st["IS"]["mean"], "is_t": st["IS"]["t"], "is_p": st["IS"]["p"], "ho_mean": st["HO"]["mean"],
                              "ho_t": st["HO"]["t"], "bh_q": v["bh_q"], "dsr": v["dsr"], "passes_bh10": bool(v["bh_q"] < 0.10)})
    R["grid_candidates"] = sorted(cands, key=lambda r: r["is_p"])
    R["hypotheses"] = H
    R["variants"] = allv
    R["always"] = o1["always"]
    R["o1_info"] = o1["info"]
    R["o2_maker"] = o2["maker_stats"]
    R["o35_robust"] = o35r["robust"]
    R["pbo"] = {f: fb[f]["pbo"] for f in fb}
    # headline tails for O1 (from per-entry columns)
    tl = {}
    for cell in CELLS:
        d = sig[cell]
        s = d["s_dm_M2"].to_numpy().astype(float)
        m = np.isfinite(s) & (s > 0.25)
        dd = d.filter(pl.Series(m))
        if dd.height:
            g = {c: dd[c].to_numpy().astype(float) / CAP * 100 for c in dd.columns if c.startswith("gap")}
            tl[cell] = {k: {"mean": float(np.nanmean(v)), "worst": float(np.nanmin(v))} for k, v in g.items()}
            tl[cell]["im_entry_pct_mean"] = float(np.nanmean(dd["im_entry"].to_numpy()) / CAP * 100)
            tl[cell]["im_entry_pct_max"] = float(np.nanmax(dd["im_entry"].to_numpy()) / CAP * 100)
        # cost decomposition of the always-on short (% of capital per trade)
        dec = {c[4:]: float(np.nanmean(d[c].to_numpy()) / CAP * 100) for c in d.columns if c.startswith("dec_")}
        tl[cell]["always_short_decomposition_pct_per_trade"] = dec
    R["o1_tails"] = tl
    t35 = {}
    for nm, pre in (("O3a_cal", "calsf_gap"), ("O3c_s30", "s30s_gap"), ("O5_xa", "xa_gap")):
        cols = [c for c in o35.columns if c.startswith(pre)]
        t35[nm] = {c: {"mean": float(np.nanmean(o35[c].to_numpy().astype(float)) / CAP * 100), "worst": float(np.nanmin(o35[c].to_numpy().astype(float)) / CAP * 100)} for c in cols}
    R["o35_gap"] = t35
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else (int(o) if isinstance(o, np.integer) else str(o))))
    # streams for mixing / the report
    rows = []
    for k in [f"O1_{c}_M2_dm_c0.25_short" for c in CELLS] + [f"O2_AO_{c}_D24_MCHASE" for c in ("B7", "E7", "B1")] + \
            [f"O3{x}_{c}_MR_z1.0" for x in "abc" for c in ("BTC", "ETH")] + ["O5_svi_S30_MR_z1.0"]:
        x, w = alls[k]
        rows += [{"stream": k, "week": ww, "pct": float(v)} for ww, v in zip(w, x, strict=True)]
    for f in fb:
        x, w = fb[f]["wf_stream"]
        rows += [{"stream": f"WF_{f}", "week": ww, "pct": float(v)} for ww, v in zip(w, x, strict=True)]
    pl.DataFrame(rows).write_parquet(OUT / "streams.parquet")
    print(json.dumps({"n_variants": n_var, "var_sr": var_sr, "pbo": R["pbo"], "n_cands": len(cands)}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
