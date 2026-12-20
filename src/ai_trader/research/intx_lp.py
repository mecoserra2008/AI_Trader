"""INTX H-INTX-3: regime-dependent local projections of cumulative returns on OI shocks (system L) and signed-flow
shocks (system M, clean_holdout only).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_lp run     -> data/research/intx/lp.json

y_{t,h} = sum_{s=1..h} z_{t+s} on [1, shock_t, D_t, shock_t x D_t, z_t, z_{t-1}, log RV_t], pooled over symbols (T23
rows only on days the perp is in tier 2/3), Driscoll-Kraay SEs with NW lag h + 4 (bars). Wald (1 df) on shock x D.
Regimes: funding (pct > 0.8 = 1 vs < 0.2 = 0, middle dropped); OI (d log OI over the 24 h ending at the previous known
OI value > 0 = 1 vs <= 0 = 0). L shock = d log OI z-scored by its trailing 90-day mean / sd (1h: rows where a new 4h OI
value became known; 4h: every bar). M shock = (buy - sell) / (buy + sell) taker notional per bar, expanding z (>= 1 day).
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research import intx_common as C
from ai_trader.research.intx_data import L_UNIV, T1, load_panel

HS = (1, 4, 24)
REGIMES = ("funding", "oi")
M_TFS = {"5m": 5, "15m": 15, "1h": 60}
M_START = datetime(2026, 11, 8, 0, 0, tzinfo=UTC)
M_END = datetime(2026, 12, 13, 21, 0, tzinfo=UTC)          # regimes come from the L panel (ends 12-13 21:00)
AS_OF = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)


def fwd_cum(z: np.ndarray, h: int) -> np.ndarray:
    """sum_{s=1..h} z_{t+s} (NaN if any missing)."""
    T = len(z)
    out = np.full(T, np.nan)
    cs = np.r_[0.0, np.cumsum(np.where(np.isfinite(z), z, 0.0))]
    cn = np.r_[0, np.cumsum(np.isfinite(z))]
    t = np.arange(T - h)
    ok = (cn[t + h + 1] - cn[t + 1]) == h
    out[t[ok]] = (cs[t + h + 1] - cs[t + 1])[ok]
    return out


def trailing_z(x: np.ndarray, w: int, min_n: int) -> np.ndarray:
    s = pl.Series(x).fill_nan(None)
    m = s.rolling_mean(w, min_samples=min_n).shift(1)
    sd = s.rolling_std(w, min_samples=min_n).shift(1)
    return ((s - m) / sd).fill_null(np.nan).to_numpy()


def lp_cell(rows: dict[str, np.ndarray], h: int) -> dict:
    y, sh, D = rows["y"], rows["shock"], rows["D"]
    X = np.column_stack([np.ones(len(y)), sh, D, sh * D, rows["z0"], rows["z1"], rows["lrv"]])
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    if ok.sum() < 200:
        return {}
    r = C.ols_dk(y[ok], X[ok], rows["ts"][ok], lag=h + 4)
    b, se = r["b"][3], r["se"][3]
    t = b / se
    return {"b_int": float(b), "se": float(se), "t": float(t), "p2": float(2 * stats.norm.sf(abs(t))), "n": r["n"],
            "n_t": r["n_t"], "b_shock": float(r["b"][1]), "b_D": float(r["b"][2]), "share_D1": float(D[ok].mean())}


def l_rows(tf: str, regime: str, h: int) -> dict[str, np.ndarray]:
    df = load_panel(tf)
    parts = {k: [] for k in ("y", "shock", "D", "z0", "z1", "lrv", "ts")}
    for s in L_UNIV:
        g = df.filter(pl.col("symbol") == s).sort("ts")
        num = lambda c: g[c].cast(pl.Float64).fill_null(np.nan).to_numpy()   # noqa: E731
        z, lrv, oi, fpct = num("z"), num("logrv"), num("oi"), num("fund_pct")
        member = np.ones(len(z), bool) if s in T1 else g["in_t23"].to_numpy().astype(bool)
        if tf == "1h":
            sel = g["new_oi"].to_numpy().astype(bool)
        else:
            sel = np.ones(len(z), bool)
        lo = np.log(np.where(oi > 0, oi, np.nan))
        # series of known OI values on the selected rows (1h: each new value once; 4h: one per bar)
        idx = np.flatnonzero(sel)
        lk = lo[idx]
        d1 = np.r_[np.nan, np.diff(lk)]
        sh = trailing_z(d1, 540, 120)                                      # 90 days of 4h values
        prev24 = np.r_[np.full(7, np.nan), lk[6:-1] - lk[:-7]] if len(lk) > 7 else np.full(len(lk), np.nan)
        if regime == "funding":
            f = fpct[idx]
            D = np.where(f > 0.8, 1.0, np.where(f < 0.2, 0.0, np.nan))
        else:
            D = np.where(np.isfinite(prev24), (prev24 > 0).astype(float), np.nan)
        y = fwd_cum(z, h)[idx]
        z1 = np.r_[np.nan, z[:-1]][idx]
        keep = member[idx]
        for k, v in (("y", y), ("shock", sh), ("D", D), ("z0", z[idx]), ("z1", z1), ("lrv", lrv[idx]),
                     ("ts", g["ts"].to_numpy()[idx].astype(float))):
            parts[k].append(v[keep])
    return {k: np.concatenate(v) for k, v in parts.items()}


def run_l() -> list[dict]:
    cells = []
    for tf in ("1h", "4h"):
        for regime in REGIMES:
            for h in HS:
                rows = l_rows(tf, regime, h)
                c = {"tf": tf, "regime": regime, "h": h}
                for seg, m in C.seg_mask(rows["ts"]).items():
                    sub = {k: v[m] for k, v in rows.items()}
                    c["is" if seg == "llm_in_sample" else "ho"] = lp_cell(sub, h)
                cells.append(c)
                print(tf, regime, h, {k: (c[k].get("t"), c[k].get("n")) for k in ("is", "ho") if c.get(k)}, flush=True)
    return cells


# ------------------------------------------------------------------ system M


def m_rows(flows: dict[str, pl.DataFrame], tf: str, regime: str, h: int, p1h: pl.DataFrame) -> dict[str, np.ndarray]:
    mins = M_TFS[tf]
    bar = mins * 60_000
    parts = {k: [] for k in ("y", "shock", "D", "z0", "z1", "lrv", "ts")}
    for s in L_UNIV:
        f = flows.get(s)
        if f is None or f.height == 0:
            continue
        b = f.with_columns(((pl.col("ms") // bar) * bar + bar).alias("tsb")).group_by("tsb").agg(
            pl.col("close").last(), (pl.col("r1") ** 2).sum().alias("rv"), pl.col("buy_notional").sum().alias("bn"),
            pl.col("sell_notional").sum().alias("sn"), pl.len().alias("nm")).sort("tsb")
        t0 = int(M_START.timestamp() * 1000) + bar
        grid = np.arange(t0, int(M_END.timestamp() * 1000) + 1, bar)
        pos = (b["tsb"].to_numpy() - t0) // bar
        ok = (pos >= 0) & (pos < len(grid)) & (b["nm"].to_numpy() >= 0.8 * mins)
        def col(c):
            a = np.full(len(grid), np.nan)
            a[pos[ok]] = b[c].cast(pl.Float64).to_numpy()[ok]
            return a
        close, rv, bn, sn = col("close"), col("rv"), col("bn"), col("sn")
        r = np.r_[np.nan, np.diff(np.log(close))]
        from ai_trader.research.intx_data import ewma_lag
        sig = np.sqrt(ewma_lag(rv, 24.0))
        z = r / sig
        imb = (bn - sn) / (bn + sn)
        ex = imb.copy()
        okx = np.isfinite(ex)
        cs, cn = np.cumsum(np.where(okx, ex, 0)), np.cumsum(okx)
        cs2 = np.cumsum(np.where(okx, ex * ex, 0))
        mu = np.r_[np.nan, (cs / np.maximum(cn, 1))[:-1]]
        var = np.r_[np.nan, (cs2 / np.maximum(cn, 1))[:-1]] - mu ** 2
        nmin = int(1440 / mins)
        sh = np.where(np.r_[0, cn[:-1]] >= nmin, (imb - mu) / np.sqrt(np.maximum(var, 1e-12)), np.nan)
        # regime from the L 1h panel, as of the bar close
        g = p1h.filter(pl.col("symbol") == s).sort("ts")
        pts = g["ts"].to_numpy()
        j = np.searchsorted(pts, grid, side="right") - 1
        jj = np.maximum(j, 0)
        if regime == "funding":
            fp = g["fund_pct"].cast(pl.Float64).fill_null(np.nan).to_numpy()[jj]
            D = np.where(j < 0, np.nan, np.where(fp > 0.8, 1.0, np.where(fp < 0.2, 0.0, np.nan)))
        else:
            oi = g["oi"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            new = g["new_oi"].to_numpy().astype(bool)
            lo = np.log(oi)
            # previous-known 24 h OI change at each 1h row
            idx = np.flatnonzero(new)
            lk = lo[idx]
            prev24 = np.r_[np.full(7, np.nan), lk[6:-1] - lk[:-7]] if len(lk) > 7 else np.full(len(lk), np.nan)
            ser = np.full(len(pts), np.nan)
            ser[idx] = prev24
            ser = pl.Series(ser).fill_nan(None).forward_fill().fill_null(np.nan).to_numpy()
            v = ser[jj]
            D = np.where((j < 0) | ~np.isfinite(v), np.nan, (v > 0).astype(float))
        member = np.ones(len(grid), bool)
        if s not in T1:
            m23 = g["in_t23"].to_numpy().astype(bool)[jj]
            member = m23 & (j >= 0)
        y = fwd_cum(z, h)
        z1 = np.r_[np.nan, z[:-1]]
        lrv = np.log(np.where(rv > 0, rv, np.nan))
        for k, v in (("y", y), ("shock", sh), ("D", D), ("z0", z), ("z1", z1), ("lrv", lrv), ("ts", grid.astype(float))):
            parts[k].append(v[member])
    return {k: np.concatenate(v) for k, v in parts.items()}


def run_m() -> list[dict]:
    from ai_trader.storage.lake import Lake
    lake = Lake()
    p1h = load_panel("1h").filter(pl.col("ts") >= int(M_START.timestamp() * 1000) - 40 * 86_400_000)
    flows = {}
    for s in L_UNIV:
        f = lake.read_asof("flow_1m", AS_OF, symbols=[s], start=M_START, end=M_END, filters={"category": "linear"},
                           columns=["symbol", "event_ts", "close", "buy_notional", "sell_notional"])
        f = f.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).unique("ms").sort("ms")
        flows[s] = f.with_columns(pl.col("close").cast(pl.Float64).log().diff().alias("r1")).select(
            "ms", "close", "r1", "buy_notional", "sell_notional")
    cells = []
    for tf in M_TFS:
        for regime in REGIMES:
            for h in HS:
                rows = m_rows(flows, tf, regime, h, p1h)
                c = {"tf": tf, "regime": regime, "h": h, "ho": lp_cell(rows, h)}
                cells.append(c)
                print("M", tf, regime, h, c["ho"].get("t"), c["ho"].get("n"), flush=True)
    return cells


def verdict(cells: list[dict]) -> dict:
    p_is = C.holm([c["is"]["p2"] if c.get("is") else np.nan for c in cells])
    sig = [i for i, p in enumerate(p_is) if p == p and p < 0.05]
    keep = [i for i in sig if cells[i].get("ho") and np.sign(cells[i]["ho"]["b_int"]) == np.sign(cells[i]["is"]["b_int"])]
    k = len(cells)
    v_is = "supports" if len(sig) >= k / 3 else ("contradicts" if len(sig) == 0 else "inconclusive")
    if v_is == "supports" and len(keep) >= len(sig) / 2:
        v_ho = "supports"
    elif v_is == "contradicts":
        v_ho = "inconclusive"
    else:
        v_ho = "inconclusive"
    p_ho = C.holm([c["ho"]["p2"] if c.get("ho") else np.nan for c in cells])
    for c, a, b in zip(cells, p_is, p_ho):
        c["holm_is"], c["holm_ho"] = a, b
    return {"n_cells": k, "n_sig_is": len(sig), "n_sig_keep_sign_ho": len(keep),
            "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.parse_args(argv)
    lc = run_l()
    res = {"L": {"cells": lc, **verdict(lc)}}
    mc = run_m()
    pm = C.holm([c["ho"]["p2"] if c.get("ho") else np.nan for c in mc])
    for c, p in zip(mc, pm):
        c["holm_ho"] = p
    res["M"] = {"cells": mc, "n_sig_ho": int(sum(1 for p in pm if p == p and p < 0.05))}
    C.save_json("lp.json", res)
    print(res["L"]["verdict"], res["M"]["n_sig_ho"])


if __name__ == "__main__":
    main()
