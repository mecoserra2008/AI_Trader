"""RELX-R2b H-RELX-32: flow-switched threshold AR(1) at 15m / 1h / 4h (q = bar flow x sign(r)), Hansen sup-Wald with a
day multiplier bootstrap, 2-fold DM vs linear AR(1) and vs the RV-threshold TVAR. Registered 8d6bdf2.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2b_tar
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2a_stats as S
from ai_trader.research import relx_r2b_cp as C
from ai_trader.research import relx_r2b_data as B
from ai_trader.research.relx_r2b_events import STEP, at_close, flow_on_bars
from ai_trader.research.relx_r2b_hourly import h1_iter
from ai_trader.research.relx_r2b_lin import SEGN, rng0, save

QS = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
NG = len(QS)


def per_symbol_rows(sym: str, ts: np.ndarray, r: np.ndarray, sig: np.ndarray, cum: np.ndarray, mem: np.ndarray, step: int) -> dict | None:
    """Regular grid arrays -> rows with z_t, y = z_t+1, q, qrv (member at t)."""
    n = len(ts)
    if n < 100:
        return None
    z = r / np.r_[np.nan, sig[:-1]]
    y = np.r_[r[1:], np.nan] / sig
    q = cum * np.sign(r)
    per = max(1, B.DAY // step)
    d0 = ts[0] // B.DAY
    di = ts // B.DAY - d0
    nd = int(di[-1]) + 1
    Q = np.full((nd, per), np.nan)
    pos = ((ts % B.DAY) // step) if step < B.DAY else np.zeros(n, int)
    Q[di, pos] = sig
    med = B.daily_median_prev(Q, 30, 20 if step < B.DAY else 20)
    qrv = np.log(sig / med[di])
    ok = mem & np.isfinite(z) & np.isfinite(y) & np.isfinite(q) & np.isfinite(qrv)
    if ok.sum() == 0:
        return None
    f4 = lambda a: a[ok].astype(np.float32)
    return {"ts": ts[ok], "z": f4(z), "y": f4(y), "q": f4(q), "qrv": f4(qrv)}


def rows_tf(tf: str) -> dict:
    parts = []
    names = []
    if tf == "15m":
        step = B.M15
        import pyarrow.parquet as pq

        syms = sorted(set(pq.read_table(B.OUT / "m15.parquet", columns=["sym"])["sym"].to_pylist()))
        for s in syms:
            g = pl.from_arrow(pq.read_table(B.OUT / "m15.parquet", columns=["sym", "ts", "cumS", "r", "sig", "member"],
                                            filters=[("sym", "=", s)], use_threads=False, pre_buffer=False)).sort("ts")
            ts0 = g["ts"].to_numpy()
            i = (ts0 - ts0[0]) // step
            n = int(i[-1]) + 1
            ts = ts0[0] + np.arange(n) * step

            def grid(c, fill=np.nan, dt=float):
                o = np.full(n, fill, dtype=dt)
                o[i] = g[c].to_numpy()
                return o

            rw = per_symbol_rows(s, ts, grid("r"), grid("sig"), grid("cumS"), grid("member", False, bool), step)
            if rw:
                parts.append(rw)
                names.append(s)
    elif tf == "1h":
        for s, g in h1_iter(["sym", "ts", "r", "sig", "cumS", "member"]):
            rw = per_symbol_rows(s, g["ts"].to_numpy(), g["r"].to_numpy().astype(float), g["sig"].to_numpy().astype(float),
                                 g["cumS"].to_numpy().astype(float), g["member"].to_numpy(), B.HOUR)
            if rw:
                parts.append(rw)
                names.append(s)
    else:
        fl = flow_on_bars("4h")
        step = STEP["4h"]
        for s, g in R.iter_syms("4h", ["sym", "ts", "r", "sig", "member"]):
            if s not in fl:
                continue
            g = g.sort("ts")
            ts0 = g["ts"].to_numpy()
            i = (ts0 - ts0[0]) // step
            n = int(i[-1]) + 1
            ts = ts0[0] + np.arange(n) * step

            def grid(c, fill=np.nan, dt=float):
                o = np.full(n, fill, dtype=dt)
                o[i] = g[c].to_numpy()
                return o

            rw = per_symbol_rows(s, ts, grid("r"), grid("sig"), at_close(fl[s], ts, step, 0), grid("member", False, bool), step)
            if rw:
                parts.append(rw)
                names.append(s)
    out = {"sid": np.concatenate([np.full(len(p["ts"]), i, np.int32) for i, p in enumerate(parts)])}
    for k in ("ts", "z", "y", "q", "qrv"):
        out[k] = np.concatenate([p[k] for p in parts])
        for p in parts:
            p[k] = None
    out["names"] = names
    return out


def daily_cp(A: dict, gq: np.ndarray, gr: np.ndarray, chunk: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
    """Per-day cross-products of [1, z, (D_k, z D_k) flow grid, (D_j, z D_j) RV grid, y]."""
    day = (A["ts"] // B.DAY).astype(np.int64)
    ud, inv = np.unique(day, return_inverse=True)
    k = 2 + 2 * NG + 2 * NG + 1
    D = np.zeros((len(ud), k, k))
    n = len(day)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        z, q, qr, y = (A[c][a:b].astype(float) for c in ("z", "q", "qrv", "y"))
        cols = [np.ones(b - a), z]
        for g in gq:
            dd = (q > g).astype(float)
            cols += [dd, z * dd]
        for g in gr:
            dd = (qr > g).astype(float)
            cols += [dd, z * dd]
        cols.append(y)
        Z = np.column_stack(cols)
        iv = inv[a:b]
        for i in range(k):
            for j in range(i, k):
                v = np.bincount(iv, Z[:, i] * Z[:, j], minlength=len(ud))
                D[:, i, j] += v
                if j != i:
                    D[:, j, i] += v
    return ud, D


def ols2w_cells(cols: list[np.ndarray], sid: np.ndarray, day: np.ndarray) -> dict:
    """Pooled OLS of the last column on the others with CGM two-way (symbol, day) SEs from per (symbol, day) cross-products
    (exact, low memory)."""
    key = sid.astype(np.int64) * (1 << 22) + day.astype(np.int64)
    uk, inv = np.unique(key, return_inverse=True)
    k = len(cols)
    Cc = np.zeros((len(uk), k, k))
    for i in range(k):
        for j in range(i, k):
            v = np.bincount(inv, cols[i] * cols[j], minlength=len(uk))
            Cc[:, i, j] = v
            Cc[:, j, i] = v
    nx = k - 1
    T = Cc.sum(0)
    A = np.linalg.inv(T[:nx, :nx])
    b = A @ T[:nx, nx]
    sc = Cc[:, :nx, nx] - np.einsum("rkl,l->rk", Cc[:, :nx, :nx], b)

    def meat(g):
        _, gi = np.unique(g, return_inverse=True)
        G = np.zeros((gi.max() + 1, nx))
        np.add.at(G, gi, sc)
        return G.T @ G

    V = A @ (meat(uk >> 22) + meat(uk & ((1 << 22) - 1)) - sc.T @ sc) @ A
    if (np.diag(V) <= 0).any():
        V = A @ meat(uk & ((1 << 22) - 1)) @ A
    return {"beta": b, "V": V, "se": np.sqrt(np.maximum(np.diag(V), 1e-300)), "n": int(T[0, 0])}


def best_threshold(T: np.ndarray, first: int, yi: int) -> int:
    sse = []
    for k in range(NG):
        cols = [0, 1, first + 2 * k, first + 2 * k + 1]
        b = np.linalg.solve(T[np.ix_(cols, cols)], T[cols, yi])
        sse.append(T[yi, yi] - 2 * b @ T[cols, yi] + b @ T[np.ix_(cols, cols)] @ b)
    return int(np.argmin(sse))


def run(tfs=("15m", "1h", "4h")) -> dict:
    part = B.OUT / "res" / "h32_parts.json"
    out = json.loads(part.read_text(encoding="utf-8")) if part.exists() else {"id": "H-RELX-32", "cells": [], "tables": {}}
    yi = 2 + 4 * NG
    for tf in tfs:
        out["cells"] = [c for c in out["cells"] if c["cell"] != f"tar_{tf}"]
        A = rows_tf(tf)
        seg = (A["ts"] >= B.CUT).astype(int)
        isr = seg == 0
        gq = np.quantile(A["q"][isr], QS)
        gr = np.quantile(A["qrv"][isr], QS)
        ud, D = daily_cp(A, gq, gr)
        dseg = (ud * B.DAY >= B.CUT).astype(int)
        tab = {"gamma_grid": gq.tolist(), "rv_grid": gr.tolist(), "rows_IS": int(isr.sum()), "rows_HO": int((~isr).sum()),
               "syms": len(A["names"])}
        T_is = D[dseg == 0].sum(0)
        kq = best_threshold(T_is, 2, yi)
        kr = best_threshold(T_is, 2 + 2 * NG, yi)
        tab["gamma_hat"] = float(gq[kq])
        tab["gamma_hat_q"] = QS[kq]
        tab["rv_gamma_hat"] = float(gr[kr])
        _, sid_all = A["sid"], A["sid"]
        cell = {"cell": f"tar_{tf}", "sign": 1, "claim": True, "rule": "intersection b2 > 0, b1 < 0, Hansen"}
        for sg in (0, 1):
            m = seg == sg
            dd = (A["q"][m] > gq[kq]).astype(float)
            zz = A["z"][m].astype(float)
            day = A["ts"][m] // B.DAY
            yy = A["y"][m].astype(float)
            one = np.ones(m.sum())
            rr = ols2w_cells([one, zz, dd, zz * dd, yy], A["sid"][m], day)
            V = rr["V"]
            b1, b2 = rr["beta"][1], rr["beta"][1] + rr["beta"][3]
            se1 = np.sqrt(V[1, 1])
            se2 = np.sqrt(V[1, 1] + V[3, 3] + 2 * V[1, 3])
            lin = ols2w_cells([one, zz, yy], A["sid"][m], day)
            del zz, yy, one
            hs = C.hansen_sup_wald(D[dseg == sg], [0, 1], [[2 + 2 * k, 3 + 2 * k] for k in range(NG)], yi, 999, rng0(320 + sg + 2 * len(tf)))
            p_b2, p_b1 = S.p_one(b2 / se2, 1), S.p_one(b1 / se1, -1)
            p_b2o, p_b1o = S.p_one(b2 / se2, -1), S.p_one(b1 / se1, 1)
            cell[SEGN[sg]] = {"est": float(b2), "b1": float(b1), "b2": float(b2), "se_b1": float(se1), "se_b2": float(se2),
                              "lo": float(b2 - 1.96 * se2), "hi": float(b2 + 1.96 * se2), "z": float(b2 / se2),
                              "p_b2": p_b2, "p_b1": p_b1, "hansen": hs, "share_confirmed": float(dd.mean()),
                              "ar1_linear": float(lin["beta"][1]), "ar1_linear_se": float(lin["se"][1]), "n": int(m.sum()),
                              "p": float(max(p_b2, p_b1, hs["p"])),
                              # contradiction: the opposite pattern (b2 < 0 and b1 > 0), both significant
                              "p_opp": float(max(p_b2o, p_b1o))}
        # DM 2-fold vs linear AR(1) and vs the RV TVAR
        dm = {}
        fit_end_day = 1751328000000 // B.DAY          # epoch-day index (ud = ts // DAY)
        cut_day = B.CUT // B.DAY
        for fold, (fit, ev) in {"IS": (ud < fit_end_day - 1, (ud >= fit_end_day) & (ud < cut_day)),
                                "HO": (ud < cut_day - 1, ud >= cut_day)}.items():
            Tf = D[fit].sum(0)
            k1 = best_threshold(Tf, 2, yi)
            k2 = best_threshold(Tf, 2 + 2 * NG, yi)
            losses = {}
            for nm, cols in (("ar1", [0, 1]), ("tar_flow", [0, 1, 2 + 2 * k1, 3 + 2 * k1]),
                             ("tvar_rv", [0, 1, 2 + 2 * NG + 2 * k2, 3 + 2 * NG + 2 * k2])):
                b = np.linalg.solve(Tf[np.ix_(cols, cols)], Tf[cols, yi])
                Dm = D[ev][:, cols + [yi]][:, :, cols + [yi]]
                sse, n = C.sse_daily(Dm, b)
                losses[nm] = sse / np.maximum(n, 1)
            dm[fold] = {"vs_ar1": C.dm_daily(losses["ar1"], losses["tar_flow"]), "vs_tvar_rv": C.dm_daily(losses["tvar_rv"], losses["tar_flow"]),
                        "mse": {k: float(v.mean()) for k, v in losses.items()}}
        tab["dm"] = dm
        out["tables"][tf] = tab
        out["cells"].append(cell)
        print(tf, json.dumps(cell, default=float)[:600], flush=True)
        del A, D
        part.write_text(json.dumps(out, default=float), encoding="utf-8")
    order = {"tar_15m": 0, "tar_1h": 1, "tar_4h": 2}
    out["cells"].sort(key=lambda c: order[c["cell"]])
    save("H-RELX-32", out)
    return out


if __name__ == "__main__":
    import sys

    run(tuple(sys.argv[1:]) or ("15m", "1h", "4h"))
