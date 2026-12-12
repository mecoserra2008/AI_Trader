"""WKMMX (3): taker orders rebuilt from the fill-level Bybit archive; order-level flow features and a VPIN design grid
(H-WKMMX-9..12; definitions frozen in WKMMX.yaml).

    uv run python -m ai_trader.research.wkmmx_orders build -> data/research/wkmmx/orders/<fri>.parquet (W_q minute features)
                                                             data/research/wkmmx/orders_symwk.parquet (descriptives)
                                                             data/research/wkmmx/orders_fills.parquet (D fills + features)

One taker order = consecutive archive rows with identical timestamp (0.1 ms resolution) and taker side: a market order
that walks several makers' resting orders prints one row per maker. Every feature at minute t uses orders before the end
of minute t (decision minute; quotes for t+1). USD-weighted VPIN is the same at fill and order level (each fill carries its
order's side); order reconstruction changes counts, sizes and ACFs.
"""

from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmf_flow as wf
from ai_trader.research import wkmmf_ticks as wt
from ai_trader.research import wkmmx_common as xc

OUT = xc.OUT
ORD = OUT / "orders"
VB_MIN = (1, 5)
VPIN_N = (10, 50)
ACF_LAGS = (1, 2, 5, 10, 20, 50)
NS_MIN = 60_000_000_000
SAMPLE = 50_000


def rebuild(tk: pd.DataFrame) -> pd.DataFrame:
    """Archive fills (ts_us, side, usd, qty, price) sorted by time -> one row per taker order."""
    ts = tk.ts_us.values
    sd = tk.side.values
    new = np.r_[True, (ts[1:] != ts[:-1]) | (sd[1:] != sd[:-1])]
    oid = np.cumsum(new) - 1
    g = pd.DataFrame({"oid": oid, "usd": tk.usd.values, "qty": tk.qty.values, "px": tk.price.values})
    agg = g.groupby("oid").agg(usd=("usd", "sum"), qty=("qty", "sum"), n_fills=("usd", "size"), px_first=("px", "first"),
                               px_last=("px", "last"))
    agg["ts_us"] = ts[new]
    agg["side"] = sd[new]
    return agg.reset_index(drop=True)


def acf(x: np.ndarray, lags=ACF_LAGS) -> dict[str, float]:
    x = np.asarray(x, float)
    if len(x) < 500:
        return {f"lag{k}": np.nan for k in lags}
    x = x - x.mean()
    v = float(np.dot(x, x))
    return {f"lag{k}": (float(np.dot(x[k:], x[:-k]) / v) if v > 0 else np.nan) for k in lags}


def _roll(x: np.ndarray, w: int) -> np.ndarray:
    return wf._roll(x, w)


def minute_features(od: pd.DataFrame, fri: date, vb5: float, thr_large: float) -> dict[str, np.ndarray]:
    t0, t1 = wt.window(fri)
    M = int((t1 - t0) / pd.Timedelta(minutes=1))
    tm = np.clip(((od.ts_us.values * 1000 - t0.value) // NS_MIN).astype(int), 0, M - 1)
    buy = od.side.values > 0
    usd = od.usd.values
    nb = np.bincount(tm, weights=buy.astype(float), minlength=M)
    ns = np.bincount(tm, weights=(~buy).astype(float), minlength=M)
    V = np.bincount(tm, weights=usd, minlength=M)
    f = {}
    sn, sv = _roll(nb - ns, 15), _roll(nb + ns, 15)
    f["oc_imb15"] = np.where(sv > 0, sn / np.where(sv > 0, sv, 1), np.nan)
    if np.isfinite(thr_large):
        lg = usd >= thr_large
        bl = np.bincount(tm, weights=np.where(lg & buy, usd, 0.0), minlength=M)
        sl = np.bincount(tm, weights=np.where(lg & ~buy, usd, 0.0), minlength=M)
        vv = _roll(V, 15)
        f["lg_imb15"] = np.where(vv > 0, _roll(bl - sl, 15) / np.where(vv > 0, vv, 1), np.nan)
        f["lg_share15"] = np.where(vv > 0, _roll(bl + sl, 15) / np.where(vv > 0, vv, 1), np.nan)
    else:
        f["lg_imb15"] = np.full(M, np.nan)
        f["lg_share15"] = np.full(M, np.nan)
    f["n_orders"] = nb + ns
    buy_usd = np.where(buy, usd, 0.0)
    for vbm in VB_MIN:
        vb = vb5 * vbm / wf.BUCKET_MIN
        for n in VPIN_N:
            d, v = wf.vpin_buckets(tm, usd, buy_usd, vb, n)
            f[f"vp{vbm}_{n}"] = wf.at_minutes(d, v, M)
    return f


def build(c: dict) -> None:
    ORD.mkdir(parents=True, exist_ok=True)
    panel = c["panel"]
    per_fri: dict[date, list[pd.DataFrame]] = {}
    symwk = []
    for sym in wt.SUBSET:
        files = sorted((wt.TICKS / sym).glob("*.parquet"))
        size_hist: list[np.ndarray] = []
        vp_hist: dict[str, list[np.ndarray]] = {}
        for f in files:
            fri = date.fromisoformat(f.stem)
            if fri not in c["frs"]:
                continue
            tk = pd.read_parquet(f, columns=["ts_us", "side", "qty", "price", "usd"])
            if len(tk) < 50:
                continue
            od = rebuild(tk)
            tt = ws.weekend_times(fri, "us_stock")
            lo, hi = tt["ws"].value // 1000, tt["te"].value // 1000
            wq_f = tk[(tk.ts_us >= lo) & (tk.ts_us < hi)]
            wq_o = od[(od.ts_us >= lo) & (od.ts_us < hi)]
            prev = size_hist[-4:]
            thr = float(np.quantile(np.concatenate(prev), 0.9)) if prev else np.nan
            vb5 = wf.bucket_usd(panel, sym, fri)
            mf = minute_features(od, fri, vb5, thr)
            sl = wf.wq_slice(fri)
            d = {k: v[sl] for k, v in mf.items()}
            for k in [k for k in d if k.startswith("vp")]:
                pct = np.full(len(d[k]), np.nan)
                hv = vp_hist.get(k, [])
                if hv:
                    ref = np.sort(np.concatenate(hv))
                    ok = np.isfinite(d[k])
                    pct[ok] = np.searchsorted(ref, d[k][ok], side="right") / len(ref)
                cur = d[k][np.isfinite(d[k])]
                if len(cur):
                    vp_hist.setdefault(k, []).append(cur)
                d[k + "_pct"] = pct
            df = pd.DataFrame({k: v.astype("float32") for k, v in d.items()})
            df.insert(0, "t", np.arange(len(df), dtype="int16"))
            df.insert(0, "symbol", sym)
            per_fri.setdefault(fri, []).append(df)
            if len(wq_o):
                s = wq_o.usd.values
                rng = np.random.default_rng(len(s))
                size_hist.append(s if len(s) <= SAMPLE else rng.choice(s, SAMPLE, replace=False))
                af = acf(wq_f.side.values)
                ao = acf(wq_o.side.values)
                al = acf(np.log(np.maximum(s, 1e-6)), (1,))
                symwk.append({"symbol": sym, "fri": fri, "segment": ws.segment(fri), "n_fills": len(wq_f),
                              "n_orders": len(wq_o), "fills_per_order": float(len(wq_f) / len(wq_o)),
                              "single_fill_share": float((wq_o.n_fills == 1).mean()),
                              "order_usd_med": float(np.median(s)), "order_usd_p90": float(np.quantile(s, 0.9)),
                              "order_usd_p99": float(np.quantile(s, 0.99)),
                              "usd_share_10k": float(s[s >= 10_000].sum() / max(s.sum(), 1e-9)),
                              "usd_share_large": float(s[s >= thr].sum() / max(s.sum(), 1e-9)) if np.isfinite(thr) else np.nan,
                              "thr_large": thr, "modal_size_share": float(pd.Series(np.round(wq_o.qty.values, 8)).value_counts(normalize=True).iloc[0]),
                              "acf_logsize1": al["lag1"],
                              **{f"fill_{k}": v for k, v in af.items()}, **{f"order_{k}": v for k, v in ao.items()}})
            print(sym, fri, len(tk), len(od), flush=True)
    for fri, parts in per_fri.items():
        pd.concat(parts, ignore_index=True).to_parquet(ORD / f"{fri.isoformat()}.parquet", index=False)
    sw = pd.DataFrame(symwk)
    sw["aclass"] = sw.symbol.map(ws.universe().set_index("symbol").aclass)
    sw.to_parquet(OUT / "orders_symwk.parquet", index=False)
    attach()


FEATS = ("oc_imb15", "lg_imb15", "lg_share15", *(f"vp{a}_{n}_pct" for a in VB_MIN for n in VPIN_N))


def attach() -> pd.DataFrame:
    """WKMMF's book-D fills on the tick subset with the order features at the decision minute (m - 1)."""
    fD = pd.read_parquet(wf.OUT / "fills_D.parquet")
    fD["fri"] = pd.to_datetime(fD.fri).dt.date
    fD = fD[fD.tick.astype(bool)].copy()
    out = []
    for fri, g in fD.groupby("fri"):
        p = ORD / f"{fri.isoformat()}.parquet"
        if not p.is_file():
            continue
        o = pd.read_parquet(p)
        g = g.assign(t=(g.m - 1).astype(int)).merge(o, on=["symbol", "t"], how="left")
        out.append(g)
    f = pd.concat(out, ignore_index=True)
    f["adv_oc_imb15"] = -f.side * f.oc_imb15
    f["adv_lg_imb15"] = -f.side * f.lg_imb15
    keep = ["fri", "segment", "symbol", "aclass", "side", "m", "mk1", "mk5", "mk15", "mk60", "H", "vpin50_pct", "adv_tfi15",
            "bvc_vpin50_pct", *FEATS, "adv_oc_imb15", "adv_lg_imb15"]
    f = f[keep]
    f.to_parquet(OUT / "orders_fills.parquet", index=False)
    return f


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "attach"])
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(xc.ctx())
    else:
        attach()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())