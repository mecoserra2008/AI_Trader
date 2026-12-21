"""RVX H-RVX-3: the 4h vol forecast as the risk-engine sigma of the TRB EW 4h trend book (block RVX, registered 10e631d).

    ARROW_DEFAULT_MEMORY_POOL=system PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.rvx_risk run
        -> data/research/rvx/res/h3.json

Book = the TRB EW 4h construction (trb_run.books: EW weights over active pairs per bar, carry = lev ret - lev funding, cost
on |d(w lev)|) on TRX C 4h bars and the TRX EW signal (trx_rules.run_book, band 0.2). Only sigma_hat changes: TRX native
(reference), M0 (incumbent) or the H-RVX-1 winner (IS 4h QLIKE), sigma_hat of bar j = sqrt(F_4h) at origin = open of bar j.
Pair-bars without both model forecasts are inactive in every book. Coverage: k x sigma_hat stops on the MAE of held bars,
k = 0.9 quantile of MAE / sigma_hat on the fit rows (R2a H-RELX-12 2-fold scheme).
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import polars as pl

from ai_trader.research import rvx_core as K
from ai_trader.research import trb_core as TK
from ai_trader.research import trx_data as D
from ai_trader.research import trx_rules as RU
from ai_trader.research.rvx_run import OUT, RES, save_json

FIT_END = 1751328000000               # 2025-07-01
CUT = D.CUTOFF_MS
ANN = math.sqrt(2190)
BOOKS = ("trx", "M0", "W")


def winner() -> dict:
    ev = json.loads((RES / "eval.json").read_text(encoding="utf-8"))
    r = ev["horizons"]["4"]["IS"]
    dm_, rw = r["qlike_daymean"], r["qlike_mean"]
    w = "M2" if dm_["M2"] < dm_["M0"] else "M0"
    return {"winner": w, "is_qlike_daymean": {k: dm_[k] for k in ("M0", "M2")}, "is_qlike_rowmean": {k: rw[k] for k in ("M0", "M2")},
            "row_mean_agrees": ("M2" if rw["M2"] < rw["M0"] else "M0") == w}


def sigma_maps(wname: str) -> dict[str, dict[int, float]]:
    """{sym: (origins, sigma_M0, sigma_W)} from pred_4 (common rows)."""
    P = pl.read_parquet(OUT / "pred_4.parquet", columns=["sym", "origin", "m_M0", "s2_M0", f"m_{wname}", f"s2_{wname}"])
    out = {}
    for (s,), g in P.group_by("sym"):
        g = g.sort("origin")
        s0 = np.sqrt(K.forecast_level(g["m_M0"].to_numpy().astype(float), g["s2_M0"].to_numpy().astype(float)))
        sw = np.sqrt(K.forecast_level(g[f"m_{wname}"].to_numpy().astype(float), g[f"s2_{wname}"].to_numpy().astype(float)))
        out[s] = (g["origin"].to_numpy().astype(np.int64), s0, sw)
    return out


def at_origin(org: np.ndarray, val: np.ndarray, ts: np.ndarray) -> np.ndarray:
    j = np.searchsorted(org, ts)
    ok = (j < len(org)) & (org[np.minimum(j, len(org) - 1)] == ts)
    return np.where(ok, val[np.minimum(j, len(org) - 1)], np.nan)


def build(wname: str) -> dict:
    """Per-pair arrays on the union 4h grid for every book; plus an unrestricted TRX-native EW book for reconciliation."""
    import pyarrow.parquet as pq

    sig = sigma_maps(wname)
    grid = np.unique(pq.read_table(D.BARS / "C_4h.parquet", columns=["ts"]).column("ts").to_numpy())
    grid = grid[grid >= D.START_MS]
    T = len(grid)
    cols = {k: [] for k in ("ret", "fund", "cost", "A_all", "lev_all", "A", "mae", "sign") + tuple(f"lev_{b}" for b in BOOKS)
            + ("sig_M0", "sig_W")}
    syms = []
    for sym, b in D.sym_frames(D.BARS / "C_4h.parquet"):
        D.refuse_spy([sym])
        b = b.sort("ts")
        if b.height < RU.WARM + 20:
            continue
        a = RU.sym_arrays(b)
        s = RU.signals(a["o"], a["h"], a["lo"], a["c"])["ew"]             # float64 TRX EW signal (the stored ew_sig is float32)
        ts = a["ts"]
        keep = ts >= D.START_MS
        idx = np.searchsorted(grid, ts[keep])
        r_trx = RU.run_book(a, s)
        row = {"ret": a["ret"], "fund": np.nan_to_num(a["fund"]), "cost": np.nan_to_num(a["cost"]), "A_all": r_trx["active"],
               "lev_all": np.where(r_trx["active"], r_trx["lev"], 0.0)}
        if sym in sig:
            org, s0, sw = sig[sym]
            so0, sow = at_origin(org, s0, ts), at_origin(org, sw, ts)          # sigma for bar j (origin = its open)
            fc = np.isfinite(so0) & np.isfinite(sow)
            levs = {"trx": r_trx["lev"]}
            for nm, so in (("M0", so0), ("W", sow)):
                aa = dict(a)
                aa["sig"] = np.r_[so[1:], np.nan]                             # run_book reads sig[j - 1] for bar j
                levs[nm] = RU.run_book(aa, s)["lev"]
            A = r_trx["active"] & fc
            o, h, lo = a["o"], a["h"], a["lo"]
            sg = np.sign(levs["M0"])
            with np.errstate(divide="ignore", invalid="ignore"):
                mae = np.where(sg > 0, np.log(o / lo), np.where(sg < 0, np.log(h / o), np.nan))
            row.update({"A": A, "mae": mae, "sign": sg, "sig_M0": so0, "sig_W": sow})
            for nm in BOOKS:
                row[f"lev_{nm}"] = np.where(A, levs[nm], 0.0)
        else:
            z = np.zeros(len(ts))
            row.update({"A": np.zeros(len(ts), bool), "mae": np.full(len(ts), np.nan), "sign": z, "sig_M0": np.full(len(ts), np.nan),
                        "sig_W": np.full(len(ts), np.nan)})
            for nm in BOOKS:
                row[f"lev_{nm}"] = z
        for k, v in row.items():
            full = np.zeros(T, dtype=bool) if v.dtype == bool else np.full(T, np.nan if k in ("mae", "sig_M0", "sig_W") else 0.0)
            full[idx] = v[keep]
            cols[k].append(full)
        syms.append(sym)
    out = {k: np.column_stack(v) for k, v in cols.items()}
    out["ts"], out["syms"] = grid, np.array(syms)
    return out


def ew_book(lev: np.ndarray, A: np.ndarray, ret: np.ndarray, fund: np.ndarray, cost: np.ndarray, carry: np.ndarray | None = None,
            extra_cost: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """TRB EW construction: weight 1 / n_active per bar; P&L = sum w carry - sum cost |d(w lev)| (- extra costs)."""
    n = A.sum(1, keepdims=True)
    W = np.where(A, 1.0 / np.maximum(n, 1), 0.0)
    if carry is None:
        carry = np.where(A, lev * ret - lev * fund, 0.0)
    pos = W * lev
    dpos = np.abs(np.diff(np.vstack([np.zeros((1, lev.shape[1])), pos]), axis=0))
    pnl = (W * carry).sum(1) - (cost * dpos).sum(1)
    if extra_cost is not None:
        pnl -= (W * extra_cost).sum(1)
    return pnl, n[:, 0]


def coverage_cells(P: dict) -> dict:
    A, mae, sg = P["A"], P["mae"], P["sign"]
    ts = np.broadcast_to(P["ts"][:, None], A.shape)
    bar = np.broadcast_to(np.arange(A.shape[0])[:, None], A.shape)
    pair = np.broadcast_to(np.arange(A.shape[1])[None, :], A.shape)
    held = A & (sg != 0) & np.isfinite(mae) & np.isfinite(P["sig_M0"]) & np.isfinite(P["sig_W"]) & (P["sig_M0"] > 0) & (P["sig_W"] > 0)
    out, kk = {}, {}
    for cell, fit_m, ev_m in (("IS", held & (ts < FIT_END), held & (ts >= FIT_END) & (ts < CUT)),
                              ("HO", held & (ts < CUT), held & (ts >= CUT))):
        r = {"fit_rows": int(fit_m.sum()), "eval_rows": int(ev_m.sum())}
        miss = {}
        for nm in ("M0", "W"):
            s_ = P[f"sig_{nm}"]
            k = float(np.quantile(mae[fit_m] / s_[fit_m], 0.9))
            kk[(cell, nm)] = k
            ms = (mae[ev_m] > k * s_[ev_m]).astype(float)
            miss[nm] = ms
            r[nm] = {"k": k, "kupiec": K.kupiec(ms), "christoffersen": K.christoffersen(ms, pair[ev_m], bar[ev_m]),
                     "mean_stop": float(np.mean(k * s_[ev_m]))}
        r["coverage_error_test"] = K.coverage_error_test(miss["M0"], miss["W"], ts[ev_m] // D.DAY)
        out[cell] = r
    return out, kk


def run() -> dict:
    w = winner()
    wname = w["winner"] if w["winner"] != "M0" else "M2"         # if M0 wins, M2 vs M0 is reported (H-RVX-3 inconclusive)
    P = build(wname)
    ts, seg = P["ts"], D.segment(P["ts"])
    res = {"winner": w, "challenger_used": wname, "pairs": int(P["A"].any(0).sum())}
    # reconciliation: unrestricted TRX-native EW book vs TRB books_4h 'ew'
    mine, _ = ew_book(P["lev_all"], P["A_all"], P["ret"], P["fund"], P["cost"])
    trb = np.load(D.ROOT / "data" / "research" / "trb" / "books_4h.npz")
    j = np.searchsorted(trb["ts"], ts)
    okj = (j < len(trb["ts"])) & (trb["ts"][np.minimum(j, len(trb["ts"]) - 1)] == ts)
    res["reconcile_vs_trb_ew"] = {"bars": int(okj.sum()), "max_abs_diff": float(np.max(np.abs(mine[okj] - trb["ew"][j[okj]]))),
                                  "corr": float(np.corrcoef(mine[okj], trb["ew"][j[okj]])[0, 1])}
    books, nact = {}, None
    for nm in BOOKS:
        books[nm], nact = ew_book(P[f"lev_{nm}"], P["A"], P["ret"], P["fund"], P["cost"])
    live = nact > 0
    cov, kk = coverage_cells(P)
    res["coverage"] = cov
    # stop-overlay variant (descriptive): k from the 2-fold cell of each bar's segment (IS bars: IS cell k, HO bars: HO cell k)
    over = {}
    for nm in ("M0", "W"):
        s_ = P[f"sig_{nm}"]
        kbar = np.where(ts[:, None] >= CUT, kk[("HO", nm)], kk[("IS", nm)])
        lev = P[f"lev_{nm}"]
        stop = kbar * s_
        hit = P["A"] & (lev != 0) & np.isfinite(P["mae"]) & (P["mae"] > stop)
        carry = np.where(P["A"], lev * P["ret"] - lev * P["fund"], 0.0)
        carry = np.where(hit, -np.abs(lev) * stop - lev * P["fund"], carry)
        extra = np.where(hit, 2 * P["cost"] * np.abs(lev), 0.0)
        over[nm], _ = ew_book(lev, P["A"], P["ret"], P["fund"], P["cost"], carry=carry, extra_cost=extra)
        res.setdefault("overlay_hit_rate", {})[nm] = {sg_: float(hit[(seg == i)[:, None] & P["A"] & (lev != 0)].mean())
                                                     for i, sg_ in ((0, "IS"), (1, "HO"))}
    for i, sg_ in ((0, "IS"), (1, "HO")):
        m = live & (seg == i)
        r = {"bars": int(m.sum()), "mean_active": float(nact[m].mean()),
             "sharpe_ann": {nm: TK.sharpe(books[nm][m]) * ANN for nm in BOOKS},
             "W_vs_M0": K.sharpe_noninf(books["W"][m], books["M0"][m], ANN, seed=20261220 + i),
             "trx_vs_M0": K.sharpe_noninf(books["trx"][m], books["M0"][m], ANN, reps=500, seed=20261222 + i),
             "overlay": {"sharpe_ann": {nm: TK.sharpe(over[nm][m]) * ANN for nm in ("M0", "W")},
                         "W_vs_M0": K.sharpe_noninf(over["W"][m], over["M0"][m], ANN, reps=500, seed=20261224 + i)},
             "mean_ret_bar": {nm: float(np.mean(books[nm][m])) for nm in BOOKS},
             "ann_vol": {nm: float(np.std(books[nm][m], ddof=1) * ANN) for nm in BOOKS}}
        res.setdefault("sharpe", {})[sg_] = r
    # verdict (registered rule) per segment
    for sg_ in ("IS", "HO"):
        c = cov[sg_]["coverage_error_test"]
        ni = res["sharpe"][sg_]["W_vs_M0"]["noninferior"]
        if w["winner"] == "M0":
            v = "inconclusive"
        elif c["p"] < 0.05 and ni:
            v = "supports"
        elif c["p_opp"] < 0.05:
            v = "contradicts"
        else:
            v = "inconclusive"
        res.setdefault("verdict", {})[sg_] = v
    res["verdict"]["overall"] = res["verdict"]["HO"]
    np.savez_compressed(OUT / "h3_books.npz", ts=ts, live=live, **{f"book_{k}": v for k, v in books.items()},
                        **{f"overlay_{k}": v for k, v in over.items()})
    save_json(RES / "h3.json", res)
    print(json.dumps({"verdict": res["verdict"], "reconcile": res["reconcile_vs_trb_ew"]}))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.parse_args()
    run()


if __name__ == "__main__":
    main()
