"""RELX-R2a serial dependence on single names: H-RELX-1 (horizon signature), H-RELX-2 (BTC -> alt minutes), H-RELX-19
(vol-of-vol threshold AR), H-RELX-20 (weekend vs weekday ACF). Registered c2fbbe6 (clarifications in hypotheses.yaml).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2a_acf h1 | h2 | h19 | h20
Outputs data/research/relx_r2a/res/H-RELX-<n>.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2a_stats as S

RES = R.OUT / "res"
T0 = R.START_MS
TFS = ("1m", "5m", "15m", "1h", "4h", "1d")
CLAIM = {"1m": -1, "5m": -1, "15m": 0, "1h": 0, "4h": 1, "1d": 1}
BOOT_B = {"1m": 199, "5m": 199, "15m": 199, "1h": 499, "4h": 499, "1d": 499}
FIT_END = 1751328000000          # 2025-07-01: forecast fit / IS-evaluation split
SEGS = ("IS", "HO")


def save(hid: str, obj: dict) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{hid}.json").write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def panel(tf: str, cols=("sym", "ts", "r", "sig", "tier", "member")) -> dict:
    """Member rows of one bar size as numpy arrays sorted by (sym, ts) with a symbol code, the time index and lag-1
    validity (previous row = previous bar of the same symbol)."""
    d = R.load(tf, list(cols)).sort("sym", "ts")
    step = R.TF_MS[tf]
    syms = d["sym"].unique(maintain_order=True).to_list()
    code = d["sym"].cast(pl.Categorical).to_physical().to_numpy()
    _, code = np.unique(d["sym"].to_numpy(), return_inverse=True)
    ts = d["ts"].to_numpy().astype(np.int64)
    out = {"sym": code.astype(np.int32), "names": np.array(sorted(set(syms))), "ts": ts, "tidx": ((ts - T0) // step).astype(np.int64),
           "step": step}
    for c in cols:
        if c not in ("sym", "ts"):
            out[c] = d[c].to_numpy()
    prev_ok = np.r_[False, (code[1:] == code[:-1]) & (np.diff(ts) == step)]
    out["prev_ok"] = prev_ok
    out["seg"] = R.segment(ts)
    return out


def lagged(a: np.ndarray, ok: np.ndarray, k: int = 1) -> np.ndarray:
    """a shifted by k rows where all k previous rows are consecutive bars of the same symbol (else NaN)."""
    out = np.full(len(a), np.nan)
    good = ok.copy()
    for j in range(1, k):
        good[j:] &= ok[:-j]
        good[:j] = False
    out[k:] = np.where(good[k:], a[:-k], np.nan)
    return out


# ------------------------------------------------------------------ H-RELX-1


def _grid(ts: np.ndarray, x: np.ndarray, step: int) -> np.ndarray:
    i = (ts - ts[0]) // step
    g = np.full(int(i[-1]) + 1, np.nan)
    g[i] = x
    return g


def acf_sweep(groups, step: int, B: int, rng, lags: int = 10) -> dict:
    """groups: iterable of (sym, tier_label, ts, r). Per symbol robust ACF / PACF / VR and the lag-1 wild-bootstrap
    replicates; returns per-symbol rows and the pooled RE estimate with bootstrap p."""
    rows, boot, se_l = [], [], []
    for sym, tl, ts, r in groups:
        ok = np.isfinite(r)
        if ok.sum() < 500:
            continue
        g = _grid(ts[ok], r[ok], step)
        rho, t, n = S.lns_acf(g, lags)
        if not np.isfinite(rho[0]) or not np.isfinite(t[0]) or t[0] == 0:
            continue
        pac = S.pacf_dl(rho)
        vr = {q: S.vr_lomac(r[ok], q) for q in (2, 4, 8, 16)}
        rows.append({"sym": sym, "tier": tl, "n": int(n[0]), "rho": rho.tolist(), "t": t.tolist(), "pacf": pac.tolist(),
                     "vr": {q: v[0] for q, v in vr.items()}, "vr_z": {q: v[1] for q, v in vr.items()}})
        se_l.append(abs(rho[0] / t[0]))
        if B:
            x = g - np.nanmean(g)
            a = x[1:] * x[:-1]
            a = a[np.isfinite(a)]
            den = np.nansum(x * x)
            acc = np.zeros(B)
            for c0 in range(0, len(a), 40_000):
                ac = a[c0:c0 + 40_000]
                eta = rng.integers(0, 2, size=(B, len(ac)), dtype=np.int8).astype(np.float32) * 2 - 1
                acc += eta @ ac.astype(np.float32)
            boot.append(acc / den)
    if not rows:
        return {"rows": [], "meta": S.re_meta(np.array([]), np.array([]))}
    est = np.array([r_["rho"][0] for r_ in rows])
    se = np.array(se_l)
    meta = S.re_meta(est, se)
    out = {"rows": rows, "meta": meta}
    if B:
        zb = S.re_z_batch(np.column_stack(boot), se)
        out["zboot"] = zb
    return out


def boot_p(z: float, zb: np.ndarray, sign: int) -> float:
    if sign == 0:
        return float((1 + (np.abs(zb) >= abs(z)).sum()) / (len(zb) + 1))
    return float((1 + (sign * zb >= sign * z).sum()) / (len(zb) + 1))


def tier_label(sym: str, tiers: np.ndarray, ts: np.ndarray) -> str:
    post = ts >= R.PIT_MS
    if not post.any():
        return "M"
    t = tiers[post]
    t = t[(t >= 1) & (t <= 3)]
    if len(t) == 0:
        return "M"
    return f"T{int(np.bincount(t).argmax())}"


def h1(boot: bool = True) -> dict:
    rng = np.random.default_rng(20261221)
    out = {"id": "H-RELX-1", "cells": [], "signature": {}, "tiers": {}, "mid_ho": {}}
    for tf in TFS:
        step = R.TF_MS[tf]
        cols = ["sym", "ts", "r", "tier", "member"]
        cell = {"cell": tf, "sign": CLAIM[tf], "claim": CLAIM[tf] != 0}
        for sg in (0, 1):
            seg = "IS" if sg == 0 else "HO"

            def groups(sg=sg, tf=tf, cols=cols):
                for s, g in R.iter_syms(tf, cols):
                    g = g.filter(pl.col("member") & ((pl.col("ts") >= R.CUTOFF_MS) if sg else (pl.col("ts") < R.CUTOFF_MS)))
                    if g.height < 500:
                        continue
                    ts = g["ts"].to_numpy().astype(np.int64)
                    yield (s, tier_label(s, g["tier"].to_numpy(), ts), ts, g["r"].to_numpy().astype(float))
            groups = groups()
            B = BOOT_B[tf] if boot else 0
            res = acf_sweep(groups, step, B, rng)
            m = res["meta"]
            p_an = S.p_one(m["z"], CLAIM[tf]) if CLAIM[tf] else S.p_two(m["z"])
            pb = boot_p(m["z"], res["zboot"], CLAIM[tf]) if "zboot" in res else np.nan
            rows = res["rows"]
            cell[seg] = {"est": m["mu"], "se": m["se"], "lo": m["mu"] - 1.96 * m["se"], "hi": m["mu"] + 1.96 * m["se"],
                         "z": m["z"], "p_analytic": p_an, "p": pb if np.isfinite(pb) else p_an, "k": m["k"], "tau2": m["tau2"],
                         "i2": m["i2"], "B": B, "n_returns": int(sum(r_["n"] for r_ in rows)),
                         "p_opp": (boot_p(m["z"], res["zboot"], -CLAIM[tf]) if "zboot" in res and CLAIM[tf] else
                                   (S.p_one(m["z"], -CLAIM[tf]) if CLAIM[tf] else np.nan))}
            # signature table (pooled lags 1..10 RE of rho; mean PACF; median VR; shares)
            if rows:
                sig = {}
                rho = np.array([r_["rho"] for r_ in rows])
                tt = np.array([r_["t"] for r_ in rows])
                se_all = np.abs(rho / np.where(tt == 0, np.nan, tt))
                sig["rho_re"] = [S.re_meta(rho[:, k], se_all[:, k])["mu"] for k in range(10)]
                sig["t_re"] = [S.re_meta(rho[:, k], se_all[:, k])["z"] for k in range(10)]
                sig["pacf_mean"] = np.nanmean(np.array([r_["pacf"] for r_ in rows]), 0).tolist()
                for q in (2, 4, 8, 16):
                    sig[f"vr{q}_median"] = float(np.nanmedian([r_["vr"][q] for r_ in rows]))
                    sig[f"vr{q}_share_z_lt_m196"] = float(np.nanmean([r_["vr_z"][q] < -1.96 for r_ in rows]))
                    sig[f"vr{q}_share_z_gt_196"] = float(np.nanmean([r_["vr_z"][q] > 1.96 for r_ in rows]))
                sig["share_t1_lt_m196"] = float(np.mean(tt[:, 0] < -1.96))
                sig["share_t1_gt_196"] = float(np.mean(tt[:, 0] > 1.96))
                sig["n_sym"] = len(rows)
                out["signature"][f"{tf}_{seg}"] = sig
                tiers = {}
                for tl in ("M", "T1", "T2", "T3"):
                    sel = [i for i, r_ in enumerate(rows) if r_["tier"] == tl]
                    if sel:
                        mm = S.re_meta(rho[sel, 0], se_all[sel, 0])
                        tiers[tl] = {"rho1": mm["mu"], "z": mm["z"], "k": mm["k"]}
                out["tiers"][f"{tf}_{seg}"] = tiers
        out["cells"].append(cell)
        print(tf, json.dumps({k: cell.get(k) for k in ("IS", "HO")}, default=float)[:400], flush=True)
    # HO mid vs close from flow_1m (reported only)
    f = pl.read_parquet(R.OUT / "flow_1m.parquet").filter(pl.col("member")).sort("sym", "ts")
    for agg in (1, 5, 15):
        for col in ("close", "mid"):
            groups = []
            for (s,), g in f.group_by("sym", maintain_order=True):
                ts = g["ts"].to_numpy().astype(np.int64)
                px = g[col].to_numpy().astype(float)
                if agg > 1:
                    b = ts // (agg * 60_000)
                    last = np.r_[b[1:] != b[:-1], True]
                    cnt = np.bincount(np.unique(b, return_inverse=True)[1])
                    tsb, pxb = b[last] * agg * 60_000, px[last]
                    full = cnt == agg
                    tsb, pxb = tsb[full], pxb[full]
                else:
                    tsb, pxb = ts, px
                r = R.log_ret(tsb, np.nan_to_num(pxb, nan=-1.0), agg * 60_000)
                groups.append((s, "T1" if s in ("BTCUSDT", "ETHUSDT") else "Tx", tsb, r))
            res = acf_sweep(groups, agg * 60_000, 0, rng)
            t1 = [r_ for r_ in res["rows"] if r_["tier"] == "T1"]
            out["mid_ho"][f"{agg}m_{col}"] = {"rho1_re": res["meta"]["mu"], "z": res["meta"]["z"], "k": res["meta"]["k"],
                                              "rho1_T1": [r_["rho"][0] for r_ in t1]}
    save("H-RELX-1", out)
    return out


# ------------------------------------------------------------------ H-RELX-2


def _sym_xy(g: pl.DataFrame, step: int, lead: dict) -> dict | None:
    """One symbol's H-RELX-2 rows: y = z_t+1, X = [1, z_leader,t, z_own,t]."""
    g = g.sort("ts")
    ts = g["ts"].to_numpy().astype(np.int64)
    r = g["r"].to_numpy().astype(float)
    sig = g["sig"].to_numpy().astype(float)
    mem = g["member"].to_numpy()
    prev = np.r_[False, np.diff(ts) == step]
    z = r / np.where(prev, np.r_[np.nan, sig[:-1]], np.nan)
    nxt = np.r_[np.diff(ts) == step, False]
    y = np.where(nxt, np.r_[z[1:], np.nan], np.nan)
    tidx = (ts - T0) // step
    lz = lead["z"][np.clip(tidx, 0, len(lead["z"]) - 1)]
    X = np.column_stack([np.ones(len(z)), lz, z])
    ok = mem & np.isfinite(y) & np.isfinite(X).all(1)
    if ok.sum() < 100:
        return None
    return {"X": X[ok], "y": y[ok], "tidx": tidx[ok], "ts": ts[ok], "seg": R.segment(ts[ok]), "tier": g["tier"].to_numpy()[ok]}


def _leader_z(tf: str, sym: str) -> dict:
    step = R.TF_MS[tf]
    for s, g in R.iter_syms(tf, ["sym", "ts", "r", "sig"]):
        if s == sym:
            g = g.sort("ts")
            ts = g["ts"].to_numpy().astype(np.int64)
            r, sig = g["r"].to_numpy().astype(float), g["sig"].to_numpy().astype(float)
            prev = np.r_[False, np.diff(ts) == step]
            z = r / np.where(prev, np.r_[np.nan, sig[:-1]], np.nan)
            T = int((R.AS_OF_MS - T0) // step) + 2
            out = np.full(T, np.nan)
            out[(ts - T0) // step] = z
            return {"z": out}
    raise KeyError(sym)


def h2() -> dict:
    out = {"id": "H-RELX-2", "cells": [], "tables": {}}
    for tf in ("5m", "15m"):
        step = R.TF_MS[tf]
        T = int((R.AS_OF_MS - T0) // step) + 2
        res_tf = {}
        for leader in ("BTCUSDT", "ETHUSDT"):
            lead = _leader_z(tf, leader)
            excl = {"BTCUSDT"} if leader == "BTCUSDT" else {"BTCUSDT", "ETHUSDT"}
            cols = ["sym", "ts", "r", "sig", "tier", "member"]
            masks = {"IS": lambda d: d["seg"] == 0, "HO": lambda d: d["seg"] == 1}
            ols = {k: S.PanelOLS2W(3, T) for k in masks}
            fit = {k: [np.zeros((3, 3)), np.zeros(3), np.zeros((2, 2)), np.zeros(2)] for k in masks}
            fitmask = {"IS": lambda d: d["ts"] < FIT_END, "HO": lambda d: d["seg"] == 0}
            evmask = {"IS": lambda d: (d["ts"] >= FIT_END) & (d["seg"] == 0), "HO": lambda d: d["seg"] == 1}
            slopes = {"IS": {}, "HO": {}}
            for s, g in R.iter_syms(tf, cols):
                if s in excl:
                    continue
                d = _sym_xy(g, step, lead)
                if d is None:
                    continue
                for k, f in masks.items():
                    m = f(d)
                    ols[k].add(d["X"][m], d["y"][m])
                    ms = m & (d["ts"] >= R.PIT_MS)
                    if ms.sum() >= 2000:
                        t = d["tier"][ms]
                        t = t[(t >= 1) & (t <= 3)]
                        if len(t):
                            b = np.linalg.lstsq(d["X"][ms], d["y"][ms], rcond=None)[0]
                            slopes[k][s] = (int(np.bincount(t).argmax()), float(b[1]))
                for k, f in fitmask.items():
                    m = f(d)
                    Xm, ym = d["X"][m], d["y"][m]
                    fit[k][0] += Xm.T @ Xm
                    fit[k][1] += Xm.T @ ym
                    fit[k][2] += Xm[:, [0, 2]].T @ Xm[:, [0, 2]]
                    fit[k][3] += Xm[:, [0, 2]].T @ ym
            for k in masks:
                ols[k].solve()
            bf = {k: (np.linalg.solve(v[0], v[1]), np.linalg.solve(v[2], v[3])) for k, v in fit.items()}
            dsum = {k: np.zeros(T) for k in masks}
            dcnt = {k: np.zeros(T) for k in masks}
            for s, g in R.iter_syms(tf, cols):
                if s in excl:
                    continue
                d = _sym_xy(g, step, lead)
                if d is None:
                    continue
                for k, f in masks.items():
                    m = f(d)
                    ols[k].add2(d["X"][m], d["y"][m], d["tidx"][m])
                for k, f in evmask.items():
                    m = f(d)
                    if not m.any():
                        continue
                    b1, b0 = bf[k]
                    e1 = (d["y"][m] - d["X"][m] @ b1) ** 2
                    e0 = (d["y"][m] - d["X"][m][:, [0, 2]] @ b0) ** 2
                    np.add.at(dsum[k], d["tidx"][m], e0 - e1)
                    np.add.at(dcnt[k], d["tidx"][m], 1)
            for k in masks:
                rr = ols[k].result()
                grp = [np.array([v[1] for v in slopes[k].values() if v[0] == j]) for j in (1, 2, 3)]
                grp_ne = [x for x in grp if len(x)]
                jz, jp = S.jonckheere(grp_ne) if len(grp_ne) >= 2 else (np.nan, np.nan)
                res_tf[(leader, k)] = {"b": float(rr["beta"][1]), "se": float(rr["se"][1]), "t": float(rr["t"][1]), "n": rr["n"],
                                       "units": rr["units"], "c_own": float(rr["beta"][2]),
                                       "tier_mean_slope": {f"T{j}": (float(np.mean(x)) if len(x) else None) for j, x in zip((1, 2, 3), grp)},
                                       "tier_n": {f"T{j}": len(x) for j, x in zip((1, 2, 3), grp)}, "jt_z": jz, "jt_p": jp}
            res_tf[(leader, "dm")] = {k: S.dm_hln(dsum[k][dcnt[k] > 0] / dcnt[k][dcnt[k] > 0], 1) for k in masks}
        for kind in ("slope", "jt"):
            cell = {"cell": f"{tf}_{kind}", "sign": 1, "claim": True}
            for seg in SEGS:
                r_ = res_tf[("BTCUSDT", seg)]
                if kind == "slope":
                    cell[seg] = {"est": r_["b"], "se": r_["se"], "lo": r_["b"] - 1.96 * r_["se"], "hi": r_["b"] + 1.96 * r_["se"],
                                 "z": r_["t"], "p": S.p_one(r_["t"], 1), "p_opp": S.p_one(r_["t"], -1), "n": r_["n"]}
                else:
                    cell[seg] = {"est": r_["jt_z"], "z": r_["jt_z"], "p": r_["jt_p"], "p_opp": S.p_one(r_["jt_z"], -1),
                                 "tier_mean_slope": r_["tier_mean_slope"], "tier_n": r_["tier_n"]}
            out["cells"].append(cell)
        out["tables"][tf] = {f"{k[0]}_{k[1]}": v for k, v in res_tf.items()}
        print(tf, json.dumps(out["tables"][tf], default=float)[:800], flush=True)
    out["cells"].append({"cell": "1m", "claim": False, "not_run": "data: no alt 1m klines before 2026-11-07 in the existing stores"})
    # HO 1m from flow_1m (reported only): z by each symbol's HO sd
    f = pl.read_parquet(R.OUT / "flow_1m.parquet").filter(pl.col("member")).sort("sym", "ts")
    btc = f.filter(pl.col("sym") == "BTCUSDT")
    bt = btc["ts"].to_numpy().astype(np.int64)
    br = btc["r"].to_numpy().astype(float)
    Tm = int((R.AS_OF_MS - R.FLOW_LO) // 60_000) + 2
    bz = np.full(Tm, np.nan)
    bz[(bt - R.FLOW_LO) // 60_000] = br / np.nanstd(br)
    ys, xs, ow, ss, tt = [], [], [], [], []
    for i, ((s,), g) in enumerate(f.group_by("sym", maintain_order=True)):
        if s == "BTCUSDT":
            continue
        ts = g["ts"].to_numpy().astype(np.int64)
        r = g["r"].to_numpy().astype(float)
        sd = np.nanstd(r)
        nxt = np.r_[np.where(np.diff(ts) == 60_000, r[1:], np.nan), np.nan]
        ti = (ts - R.FLOW_LO) // 60_000
        ys.append(nxt / sd)
        xs.append(bz[ti])
        ow.append(r / sd)
        ss.append(np.full(len(ts), i))
        tt.append(ti)
    y = np.concatenate(ys)
    X = np.column_stack([np.ones(len(y)), np.concatenate(xs), np.concatenate(ow)])
    rr = S.ols_cluster(y, X, np.concatenate(ss), np.concatenate(tt))
    out["tables"]["1m_HO_flow"] = {"b": float(rr["beta"][1]), "t": float(rr["t"][1]), "n": rr["n"]}
    save("H-RELX-2", out)
    return out


# ------------------------------------------------------------------ H-RELX-19 / H-RELX-20 (1h)


def har_resid(x: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Residual of x_t on (x_t-1, mean x_t-24..t-1, mean x_t-168..t-1), coefficients refit monthly on an expanding window of
    rows before the month (>= 720 rows), on a regular 1h grid x (NaN allowed)."""
    n = len(x)
    xs = np.nan_to_num(x, nan=np.nanmean(x))
    cs = np.r_[0.0, np.cumsum(xs)]
    m24 = np.full(n, np.nan)
    m168 = np.full(n, np.nan)
    i = np.arange(n)
    m24[24:] = (cs[24:n] - cs[0:n - 24]) / 24
    m168[168:] = (cs[168:n] - cs[0:n - 168]) / 168
    l1 = np.r_[np.nan, x[:-1]]
    X = np.column_stack([np.ones(n), l1, m24, m168])
    ok = np.isfinite(X).all(1) & np.isfinite(x)
    month = (ts // (30 * R.DAY))
    res = np.full(n, np.nan)
    for mo in np.unique(month):
        cur = month == mo
        fit = ok & (month < mo)
        if fit.sum() < 720:
            continue
        b = np.linalg.lstsq(X[fit], x[fit], rcond=None)[0]
        sel = cur & ok
        res[sel] = x[sel] - X[sel] @ b
    del i
    return res


def h19_h20() -> tuple[dict, dict]:
    d = R.load("1h", ["sym", "ts", "r", "sig", "member", "tier"], member_only=False).sort("sym", "ts")
    rows = []
    for (s,), g in d.group_by("sym", maintain_order=True):
        ts = g["ts"].to_numpy().astype(np.int64)
        i = (ts - ts[0]) // R.HOUR
        n = int(i[-1]) + 1

        def grid(a, fill=np.nan, dtype=float):
            o = np.full(n, fill, dtype=dtype)
            o[i] = a
            return o

        r = grid(g["r"].to_numpy().astype(float))
        sig = grid(g["sig"].to_numpy().astype(float))
        mem = grid(g["member"].to_numpy(), False, bool)
        tsg = ts[0] + np.arange(n) * R.HOUR
        z = r / np.r_[np.nan, sig[:-1]]
        med = np.nanmedian(r * r) if np.isfinite(r).sum() else np.nan
        x = np.log(r * r + 1e-4 * med) if np.isfinite(med) else np.full(n, np.nan)
        e = har_resid(x, tsg)
        ae = np.abs(e)
        cs = np.r_[0.0, np.cumsum(np.nan_to_num(ae))]
        cn = np.r_[0, np.cumsum(np.isfinite(ae))]
        vv = np.full(n, np.nan)
        cnt = cn[24:] - cn[:-24]
        vv[23:] = np.where(cnt >= 20, (cs[24:] - cs[:-24]) / np.maximum(cnt, 1), np.nan)
        rk = R.trailing_rank(vv, 90 * 24, 200)
        zl1 = np.r_[np.nan, z[:-1]]
        zl2 = np.r_[np.nan, np.nan, z[:-2]]
        rkl = np.r_[np.nan, rk[:-1]]                 # regime known at t-1 (vv over bars <= t-1)
        keep = mem & np.isfinite(z)
        rows.append(pl.DataFrame({"sym": s, "ts": tsg[keep], "z": z[keep], "zl1": zl1[keep], "zl2": zl2[keep], "rk": rkl[keep]}))
    P = pl.concat(rows)
    del d, rows
    ts = P["ts"].to_numpy()
    seg = R.segment(ts)
    tidx = (ts - T0) // R.HOUR
    _, sc = np.unique(P["sym"].to_numpy(), return_inverse=True)
    z, zl1, zl2, rk = (P[c].to_numpy() for c in ("z", "zl1", "zl2", "rk"))
    # ---- H-RELX-19: TAR on vol-of-vol terciles (regime of vv known at t-1, slope on z_t-1 -> z_t)
    lo, hi = rk <= 1 / 3, rk > 2 / 3
    mid = (~lo) & (~hi) & np.isfinite(rk)
    X = np.column_stack([lo, mid, hi, lo * zl1, mid * zl1, hi * zl1]).astype(float)
    X[~np.isfinite(rk)] = np.nan
    o19 = {"id": "H-RELX-19", "cells": [{"cell": "b_low>0", "sign": 1, "claim": True}, {"cell": "b_high<0", "sign": -1, "claim": True}],
           "tables": {}}
    for sg, segn in enumerate(SEGS):
        m = seg == sg
        rr = S.ols_cluster(z[m], X[m], sc[m], tidx[m])
        for ci, (j, sign) in enumerate(((3, 1), (5, -1))):
            b, se = float(rr["beta"][j]), float(rr["se"][j])
            o19["cells"][ci][segn] = {"est": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "z": b / se,
                                      "p": S.p_one(b / se, sign), "p_opp": S.p_one(b / se, -sign), "n": rr["n"]}
        o19["tables"][f"{segn}_b_mid"] = float(rr["beta"][4])
        # linear AR comparison: pooled sup-Wald over threshold grid (reported, homoskedastic F, no bootstrap -> see report)
        Xl = np.column_stack([np.ones(m.sum()), zl1[m]])
        okm = np.isfinite(z[m]) & np.isfinite(zl1[m]) & np.isfinite(rk[m])
        ssr0 = np.sum((z[m][okm] - Xl[okm] @ np.linalg.lstsq(Xl[okm], z[m][okm], rcond=None)[0]) ** 2)
        sup = 0.0
        for g_ in np.linspace(0.15, 0.85, 15):
            ind = (rk[m][okm] <= g_).astype(float)
            Xt = np.column_stack([Xl[okm], Xl[okm] * ind[:, None]])
            ssr1 = np.sum((z[m][okm] - Xt @ np.linalg.lstsq(Xt, z[m][okm], rcond=None)[0]) ** 2)
            sup = max(sup, okm.sum() * (ssr0 - ssr1) / ssr1)
        o19["tables"][f"{segn}_supLR_linear_vs_2regime"] = float(sup)
    # DM vs linear AR (fit < 2025-07-01 / eval; HO fit all IS)
    dm = {}
    for segn, fm, em in (("IS", (ts < FIT_END), (ts >= FIT_END) & (seg == 0)), ("HO", seg == 0, seg == 1)):
        ok = np.isfinite(z) & np.isfinite(X).all(1) & np.isfinite(zl1)
        Xa = np.column_stack([np.ones(len(z)), zl1])
        bt = np.linalg.lstsq(X[fm & ok], z[fm & ok], rcond=None)[0]
        bl = np.linalg.lstsq(Xa[fm & ok], z[fm & ok], rcond=None)[0]
        ev = em & ok
        dd = (z[ev] - Xa[ev] @ bl) ** 2 - (z[ev] - X[ev] @ bt) ** 2
        uq, inv = np.unique(tidx[ev], return_inverse=True)
        dm[segn] = S.dm_hln(np.bincount(inv, dd) / np.bincount(inv), 1)
    o19["tables"]["dm_vs_linear_ar"] = dm
    save("H-RELX-19", o19)
    # ---- H-RELX-20: weekend interaction (both bars of the lag pair inside Fri 20:00 - Sun 22:00 UTC)
    names = np.unique(P["sym"].to_numpy())
    btc = names[sc] == "BTCUSDT"

    def wk(t_open):
        dow = ((t_open // R.DAY) + 3) % 7                    # 0 = Monday (1970-01-01 was a Thursday)
        hod = (t_open % R.DAY) // R.HOUR
        return ((dow == 4) & (hod >= 20)) | (dow == 5) | ((dow == 6) & (hod < 21))   # bar [t, t+1h) closes <= Sun 22:00
    w0 = wk(ts)
    o20 = {"id": "H-RELX-20", "cells": [], "tables": {}}
    for k, zl in ((1, zl1), (2, zl2)):
        wk_pair = w0 & wk(ts - k * R.HOUR)
        wd_pair = (~w0) & (~wk(ts - k * R.HOUR))
        for j in range(1, k):
            wk_pair &= wk(ts - j * R.HOUR)
            wd_pair &= ~wk(ts - j * R.HOUR)
        use = wk_pair | wd_pair
        W = wk_pair.astype(float)
        X20 = np.column_stack([np.ones(len(z)), zl, W, zl * W])
        cell = {"cell": f"lag{k}", "sign": 1, "claim": k == 1}
        for sg, segn in enumerate(SEGS):
            m = use & (seg == sg) & ((~btc) if sg == 0 else True)
            rr = S.ols_cluster(z[m], X20[m], sc[m])
            b, se = float(rr["beta"][3]), float(rr["se"][3])
            meta_e, meta_s = [], []
            for si in np.unique(sc[m]):
                ms = m & (sc == si)
                if ms.sum() < 2000 or wk_pair[ms].sum() < 200:
                    continue
                q = S.ols_cluster(z[ms], X20[ms], tidx[ms] // 24)
                meta_e.append(q["beta"][3])
                meta_s.append(q["se"][3])
            mm = S.re_meta(np.array(meta_e), np.array(meta_s))
            cell[segn] = {"est": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "z": b / se, "p": S.p_one(b / se, 1),
                          "p_opp": S.p_one(b / se, -1), "n": rr["n"], "acf_weekday": float(rr["beta"][1]),
                          "acf_weekend": float(rr["beta"][1] + rr["beta"][3]), "meta_mu": mm["mu"], "meta_z": mm["z"], "meta_k": mm["k"]}
        o20["cells"].append(cell)
    save("H-RELX-20", o20)
    return o19, o20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["h1", "h2", "h19"])
    ap.add_argument("--noboot", action="store_true")
    a = ap.parse_args()
    if a.cmd == "h1":
        h1(not a.noboot)
    elif a.cmd == "h2":
        h2()
    else:
        h19_h20()


if __name__ == "__main__":
    main()
