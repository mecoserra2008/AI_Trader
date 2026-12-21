"""RELX-R2b H-RELX-30: common flow factor (PC1 of 5m S across the PIT T1-T2 names) - variance share and whether its score
predicts the next 5 / 15 min market-PC return better than BTC's own flow. Registered 8d6bdf2.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2b_pca
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2a_stats as S
from ai_trader.research import relx_r2b_cp as C
from ai_trader.research import relx_r2b_data as B
from ai_trader.research.relx_r2b_lin import SEGN, save

T0 = 1733011200000                 # 2024-12-01 (m5 panel start)
M5 = B.M5


def month_starts() -> list[int]:
    out = []
    y, m = 2025, 1
    while True:
        t = int(datetime(y, m, 1, tzinfo=UTC).timestamp() * 1000)
        if t >= B.AS_OF:
            break
        out.append(t)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def pc1(X: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Correlation-matrix PC1 of the columns of X (NaN = missing -> 0 after standardising). Returns (loadings with sum > 0,
    share, means, sds)."""
    mu = np.nanmean(X, 0)
    sd = np.nanstd(X, 0)
    Zs = np.nan_to_num((X - mu) / np.where(sd > 0, sd, 1.0))
    Cm = np.corrcoef(Zs, rowvar=False)
    w, v = np.linalg.eigh(Cm)
    l1 = v[:, -1]
    if l1.sum() < 0:
        l1 = -l1
    return l1, float(w[-1] / w.sum()), mu, sd


def run() -> dict:
    d = pl.read_parquet(B.OUT / "m5.parquet")
    syms = sorted(d["sym"].unique().to_list())
    nT = (B.AS_OF - T0) // M5
    Sw = np.full((nT, len(syms)), np.nan)
    Rw = np.full((nT, len(syms)), np.nan)
    for j, s in enumerate(syms):
        g = d.filter(pl.col("sym") == s)
        i = (g["ts"].to_numpy() - T0) // M5
        ok = (i >= 0) & (i < nT)
        Sw[i[ok], j] = g["S5"].to_numpy()[ok]
        Rw[i[ok], j] = g["r5"].to_numpy()[ok]
    del d
    names, codes, d0 = R.tier_codes()
    btc = syms.index("BTCUSDT")
    win = 30 * 288
    rows = {"ts": [], "f": [], "sb": [], "y5": [], "y15": []}
    shares = []
    for ms in month_starts():
        a = (ms - T0) // M5
        if a - win < 0:
            continue
        day_before = (ms - B.DAY - d0) // B.DAY
        cand = [j for j, s in enumerate(syms) if s in names and codes[names.index(s)][day_before] in (1, 2)]
        W = slice(a - win, a)
        use = [j for j in cand if np.isfinite(Sw[W, j]).mean() >= 0.9 and np.isfinite(Rw[W, j]).mean() >= 0.9]
        if len(use) < 4 or btc not in use:
            continue
        l, share, mu, sd = pc1(Sw[W][:, use])
        sigr = np.nanstd(Rw[W][:, use], 0)
        w, _, _, _ = pc1(Rw[W][:, use] / sigr)
        w = w / np.abs(w).sum()
        mend = month_starts()[month_starts().index(ms) + 1] if ms != month_starts()[-1] else B.AS_OF
        b = min(nT, (mend - T0) // M5)
        span = slice(a - win, b)
        mret = np.nansum(Rw[span][:, use] * w[None, :], 1)                 # 5m market return (missing legs = 0)
        allnan = ~np.isfinite(Rw[span][:, use]).any(1)
        mret[allnan] = np.nan
        sg = R.ewma_sig(mret)                                             # causal, warm-up inside the window
        f = np.nan_to_num((Sw[span][:, use] - mu) / np.where(sd > 0, sd, 1.0)) @ l
        f[~np.isfinite(Sw[span][:, use]).any(1)] = np.nan
        sb = Sw[span][:, btc]
        n = b - (a - win)
        y5 = np.r_[mret[1:], np.nan] / sg
        r3 = np.r_[mret[1:], np.nan, np.nan][:n] + np.r_[mret[2:], np.nan, np.nan][:n] + np.r_[mret[3:], np.nan, np.nan, np.nan][:n]
        y15 = r3 / (sg * math.sqrt(3))
        sl = slice(win, n)                                                # evaluation = the month itself
        tsm = T0 + (np.arange(a - win, b)[sl] + 1) * M5                   # bar close = forecast origin
        rows["ts"].append(tsm)
        rows["f"].append(f[sl])
        rows["sb"].append(sb[sl])
        rows["y5"].append(y5[sl])
        rows["y15"].append(y15[sl])
        shares.append({"month": datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m"), "share": share, "n_names": len(use),
                       "seg": int(ms >= B.CUT), "null_1_over_n": 1 / len(use), "loadings": dict(zip([syms[j] for j in use], l.round(3).tolist()))})
    A = {k: np.concatenate(v) for k, v in rows.items()}
    out = {"id": "H-RELX-30", "cells": [], "tables": {"monthly": shares}}
    cell = {"cell": "pc1_share_gt_0.20", "sign": 1, "claim": True}
    for sg in (0, 1):
        x = np.array([s_["share"] for s_ in shares if s_["seg"] == sg])
        if len(x) >= 3:
            r = S.ols_nw(x - 0.20, np.ones((len(x), 1)), 1)
            cell[SEGN[sg]] = {"est": float(x.mean()), "z": float(r["t"][0]), "p": S.p_one(float(r["t"][0]), 1),
                              "p_opp": S.p_one(float(r["t"][0]), -1), "months": len(x), "lo": float(x.mean() - 1.96 * r["se"][0]),
                              "hi": float(x.mean() + 1.96 * r["se"][0])}
    out["cells"].append(cell)
    day = (A["ts"] - 1) // B.DAY
    for h in (5, 15):
        y = A[f"y{h}"]
        ok = np.isfinite(y) & np.isfinite(A["f"]) & np.isfinite(A["sb"])
        cell = {"cell": f"dm_flowpc_vs_btc_{h}m", "sign": 1, "claim": True}
        tab = {}
        for seg, (fit, ev) in {"IS": (A["ts"] < C.FIT_END_DAY * B.DAY + B.G0 - B.DAY, (A["ts"] >= C.FIT_END_DAY * B.DAY + B.G0) & (A["ts"] < B.CUT)),
                               "HO": (A["ts"] < B.CUT - B.DAY, A["ts"] >= B.CUT)}.items():
            fit, ev = fit & ok, ev & ok
            losses, coefs = {}, {}
            for nm, x in (("flowpc", A["f"]), ("btc", A["sb"])):
                X = np.column_stack([np.ones(fit.sum()), x[fit]])
                b, *_ = np.linalg.lstsq(X, y[fit], rcond=None)
                e = (y[ev] - (b[0] + b[1] * x[ev])) ** 2
                ud, inv = np.unique(day[ev], return_inverse=True)
                losses[nm] = np.bincount(inv, e) / np.bincount(inv)
                coefs[nm] = b.tolist()
            dm = C.dm_daily(losses["btc"], losses["flowpc"])
            sst = float(np.mean(y[ev] ** 2))
            tab[seg] = {"coef": coefs, "oos_r2_flowpc": 1 - float(np.mean(losses["flowpc"])) / sst, "oos_r2_btc": 1 - float(np.mean(losses["btc"])) / sst,
                        "dm": dm, "rows_fit": int(fit.sum()), "rows_eval": int(ev.sum())}
            cell[seg] = {"est": dm["mean"], "z": dm["t"], "p": dm["p"], "p_opp": 1 - dm["p"] if np.isfinite(dm["p"]) else np.nan, "days": dm["n"],
                         "oos_r2_flowpc": tab[seg]["oos_r2_flowpc"], "oos_r2_btc": tab[seg]["oos_r2_btc"]}
        out["tables"][f"dm_{h}m"] = tab
        out["cells"].append(cell)
    save("H-RELX-30", out)
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps([{k: v for k, v in c.items() if k in ("cell", "IS", "HO")} for c in r["cells"]], default=float)[:3000])
