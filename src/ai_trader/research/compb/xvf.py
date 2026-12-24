"""COMPB XVF: Bybit vs Binance USD-M perp-perp funding spread (delta neutral, no spot). H-CB-XV1..XV4.

    python -m ai_trader.research.compb.xvf prep U1|U2   -> data/research/compb/xvf_<U>/<sym>.npz (hourly aligned inputs)
    python -m ai_trader.research.compb.xvf run          -> data/research/compb/res/xvf.json, xvf_daily.parquet
"""

from __future__ import annotations

import glob
import json
import sys

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.compb import common as C

HMS = 3_600_000
U1_START, U2_START = pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2024-12-08", tz="UTC")
DATA_END = pd.Timestamp("2026-12-19", tz="UTC")
THETAS = (1e-4, 2e-4, 4e-4, 8e-4)
KS = (1, 3, 9)
FEE_B, FEE_N = 5.5e-4, 5.0e-4
MAKER = 2.0e-4 + 1.3e-4
TIER_HS = ((100e6, 1.5e-4), (20e6, 5e-4), (3e6, 15e-4))


def _lake_glob(kind: str, sub: str = "") -> list[str]:
    return glob.glob(str(C.ROOT / "data" / "lake" / kind / "venue=bybit" / sub / "**" / "*.parquet"), recursive=True)


def binance_hourly(sym: str, start_ms: int) -> pd.Series:
    from ai_trader.research.relx_data import KL

    fs = [f for f in sorted((KL / sym).glob("*.parquet")) if int(f.stem) >= pd.Timestamp(start_ms, unit="ms").year]
    if not fs:
        return pd.Series(dtype=float)
    d = pl.concat([pl.read_parquet(f, columns=["ts", "px_exp", "close"]) for f in fs])
    d = d.filter(((pl.col("ts") + 60_000) % HMS) == 0)
    px = d["close"].cast(pl.Float64).to_numpy() * 10.0 ** (-d["px_exp"].cast(pl.Float64).to_numpy())
    return pd.Series(px, index=d["ts"].to_numpy() + 60_000).sort_index()


def binance_funding(sym: str) -> pd.DataFrame:
    from ai_trader.research.relx_data import FUND

    p = FUND / f"{sym}.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["ts", "rate", "ih"])
    f = pl.read_parquet(p).sort("ts")
    return pd.DataFrame({"ts": f["ts"].to_numpy(), "rate": f["rate"].to_numpy(), "ih": f["interval_h"].to_numpy().astype(float)})


def infer_ih(ts: np.ndarray) -> np.ndarray:
    d = np.diff(ts, prepend=np.nan) / HMS
    return pd.Series(d).rolling(10, min_periods=1).median().bfill().fillna(8.0).to_numpy()


def prep(U: str) -> None:
    out = C.OUT / f"xvf_{U}"
    out.mkdir(parents=True, exist_ok=True)
    if U == "U1":
        bars = pl.concat([pl.read_parquet(f, columns=["symbol", "close_ts", "close", "turnover"]) for f in _lake_glob("bars", "price_type=last/freq=1h")])
        fund = pl.concat([pl.read_parquet(f, columns=["symbol", "event_ts", "rate"]) for f in _lake_glob("funding")])
        syms = sorted(set(bars["symbol"].unique().to_list()) & set(fund["symbol"].unique().to_list()) - {"PAXGUSDT", "XAUTUSDT"})
        start = int(U1_START.timestamp() * 1000)
        for s in syms:
            b = bars.filter(pl.col("symbol") == s).sort("close_ts")
            pb = pd.Series(b["close"].to_numpy(), index=(b["close_ts"].dt.epoch("ms")).to_numpy())
            tv = pd.Series(b["turnover"].to_numpy(), index=pb.index)
            f = fund.filter(pl.col("symbol") == s).sort("event_ts").unique("event_ts", keep="last").sort("event_ts")
            fb = pd.DataFrame({"ts": f["event_ts"].dt.epoch("ms").to_numpy(), "rate": f["rate"].to_numpy()})
            _save(out, s, s, pb, tv, fb, start)
    else:
        u = json.loads((C.ROOT / "data" / "research" / "relx" / "universe.json").read_text())["symbols"]
        start = int(U2_START.timestamp() * 1000)
        for e in u:
            s, bn = e["bybit"], e["binance"]
            p = C.ROOT / "data" / "research" / "dcx" / "raw" / "k5" / f"{s}.parquet"
            fpath = C.ROOT / "data" / "research" / "altwk" / "raw" / "funding" / f"{s}.parquet"
            if not p.exists() or not fpath.exists():
                continue
            k = pl.read_parquet(p, columns=["ts", "close", "turnover"]).sort("ts")
            hr = k.filter(((pl.col("ts") + 300_000) % HMS) == 0)
            pb = pd.Series(hr["close"].to_numpy(), index=hr["ts"].to_numpy() + 300_000)
            tvd = k.with_columns((pl.col("ts") // 86_400_000).alias("d")).group_by("d").agg(pl.col("turnover").sum()).sort("d")
            tv = pd.Series(tvd["turnover"].to_numpy(), index=tvd["d"].to_numpy() * 86_400_000 + 86_400_000)
            f = pl.read_parquet(fpath).sort("ts").unique("ts", keep="last").sort("ts")
            fb = pd.DataFrame({"ts": f["ts"].to_numpy(), "rate": f["rate"].to_numpy()})
            _save(out, s, bn, pb, tv, fb, start, daily_tv=True)
    print(U, "done", flush=True)


def _save(out, s, bn, pb, tv, fb, start, daily_tv=False) -> None:
    pn = binance_hourly(bn, start)
    fn = binance_funding(bn)
    if len(pn) < 500 or len(fb) < 30 or len(fn) < 30:
        return
    end = int(DATA_END.timestamp() * 1000)
    lo = max(start, int(pn.index.min()), int(pb.index.min()))
    hi = min(end, int(pn.index.max()), int(pb.index.max()))
    if hi - lo < 30 * 86_400_000:
        return
    H = np.arange((lo // HMS) * HMS, hi + 1, HMS, dtype=np.int64)
    pbh = pb[~pb.index.duplicated()].reindex(H).to_numpy()
    pnh = pn[~pn.index.duplicated()].reindex(H).to_numpy()
    if daily_tv:
        tvh = tv.reindex(H, method="ffill").to_numpy()          # last complete day's turnover
    else:
        tvd = tv.groupby((tv.index // 86_400_000)).sum()
        tvd.index = tvd.index * 86_400_000 + 86_400_000
        tvh = tvd.reindex(H, method="ffill").to_numpy()
    np.savez_compressed(out / f"{s}.npz", H=H, pb=pbh, pn=pnh, tv=tvh, fb_ts=fb["ts"].to_numpy().astype(np.int64),
                        fb_rate=fb["rate"].to_numpy().astype(float), fn_ts=fn["ts"].to_numpy().astype(np.int64),
                        fn_rate=fn["rate"].to_numpy().astype(float), fn_ih=fn["ih"].to_numpy().astype(float))


# ====================================================================== simulation
def sym_inputs(z) -> dict:
    H = z["H"]
    fb_ts, fb_rate, fn_ts, fn_rate, fn_ih = z["fb_ts"], z["fb_rate"], z["fn_ts"], z["fn_rate"], z["fn_ih"]
    fb_ih = infer_ih(fb_ts)
    r8b, r8n = fb_rate * 8 / fb_ih, fn_rate * 8 / np.where(fn_ih > 0, fn_ih, 8)
    # event series of the spread (either venue settles)
    ev = np.unique(np.r_[fb_ts, fn_ts])
    ib = np.searchsorted(fb_ts, ev, "right") - 1
    inn = np.searchsorted(fn_ts, ev, "right") - 1
    ok = (ib >= 0) & (inn >= 0)
    ev, ib, inn = ev[ok], ib[ok], inn[ok]
    s_raw = r8b[ib] - r8n[inn]
    # at each hour: index of the last event <= h; staleness check
    je = np.searchsorted(ev, H, "right") - 1
    jb = np.searchsorted(fb_ts, H, "right") - 1
    jn = np.searchsorted(fn_ts, H, "right") - 1
    fresh = (jb >= 0) & (jn >= 0)
    fresh &= np.where(jb >= 0, H - fb_ts[np.maximum(jb, 0)] <= 2 * fb_ih[np.maximum(jb, 0)] * HMS, False)
    fresh &= np.where(jn >= 0, H - fn_ts[np.maximum(jn, 0)] <= 2 * np.maximum(fn_ih[np.maximum(jn, 0)], 1) * HMS, False)
    pb, pn = z["pb"], z["pn"]
    elig = fresh & np.isfinite(pb) & np.isfinite(pn) & (je >= 0)
    # per-hour price returns and funding settled in (h, h+1]
    rb = np.r_[pb[1:] / pb[:-1] - 1, np.nan]
    rn = np.r_[pn[1:] / pn[:-1] - 1, np.nan]
    cb = np.r_[0.0, np.cumsum(fb_rate)]
    cn = np.r_[0.0, np.cumsum(fn_rate)]
    a_b = np.searchsorted(fb_ts, H, "right")
    b_b = np.searchsorted(fb_ts, H + HMS, "right")
    a_n = np.searchsorted(fn_ts, H, "right")
    b_n = np.searchsorted(fn_ts, H + HMS, "right")
    fd = (cb[b_b] - cb[a_b]) - (cn[b_n] - cn[a_n])
    gross = (rn - rb) + fd                       # per unit q
    nxt = np.r_[elig[1:], False]
    return {"H": H, "ev": ev, "s_raw": s_raw, "je": je, "elig": elig & nxt & np.isfinite(gross), "px": rn - rb, "fd": fd,
            "gross": np.nan_to_num(gross), "tv": z["tv"]}


def ema_events(s_raw: np.ndarray, k: int) -> np.ndarray:
    if k == 1:
        return s_raw
    return pd.Series(s_raw).ewm(span=k, adjust=False).mean().to_numpy()


def simulate(si: dict, theta: float, k: int, cost: float) -> dict:
    s_ev = ema_events(si["s_raw"], k)
    je, elig = si["je"], si["elig"]
    s = np.where(je >= 0, s_ev[np.maximum(je, 0)], np.nan)
    n = len(s)
    q = np.zeros(n)
    c = np.zeros(n)
    trades = []
    pos, t0 = 0, 0
    for i in range(n):
        if pos != 0 and ((not elig[i]) or pos * s[i] < theta / 2):
            c[i] += cost
            trades.append((t0, i, pos))
            pos = 0
        if pos == 0 and elig[i] and abs(s[i]) >= theta:
            pos = 1 if s[i] > 0 else -1
            c[i] += cost
            t0 = i
        q[i] = pos
    if pos != 0:
        c[n - 1] += cost
        trades.append((t0, n - 1, pos))
    pnl = q * si["gross"] - c
    return {"q": q, "pnl": pnl, "cost": c, "trades": trades, "fund": q * si["fd"], "px": q * np.nan_to_num(si["px"])}


def half_spread(tv: np.ndarray, U: str) -> np.ndarray:
    if U == "U1":
        return np.full(len(tv), 1.0e-4)
    hs = np.full(len(tv), np.nan)
    for thr, h in reversed(TIER_HS):
        hs = np.where(tv >= thr, h, hs)
    return hs


def run_universe(U: str, maker: bool = False, cells=None) -> dict:
    files = sorted((C.OUT / f"xvf_{U}").glob("*.npz"))
    cells = cells or [(t, k) for t in THETAS for k in KS]
    per = {cell: {} for cell in cells}
    elig_days = {}
    comp = {cell: {"fund": {}, "px": {}, "cost": {}} for cell in cells}
    trades_all = {cell: [] for cell in cells}
    for f in files:
        z = np.load(f)
        si = sym_inputs(z)
        hs = half_spread(si["tv"], U)
        okc = np.isfinite(hs) if U == "U2" else np.ones(len(hs), bool)
        si["elig"] = si["elig"] & okc
        hsv = np.nan_to_num(hs, nan=0.0)
        day = pd.to_datetime(si["H"] + HMS - 1, unit="ms").normalize()
        sym = f.stem
        ed = pd.Series(si["elig"].astype(float), index=day).groupby(level=0).max()
        elig_days[sym] = ed
        for cell in cells:
            th, k = cell
            per_leg = (MAKER + hsv) * 2 if maker else (FEE_B + FEE_N + 2 * hsv)
            # cost per trade side (entry or exit) = both legs; use the hour's half-spread
            sim = simulate(si, th, k, cost=0.0)
            cvec = np.zeros(len(si["H"]))
            for (a, b, _q) in sim["trades"]:
                cvec[a] += per_leg[a]
                cvec[b] += per_leg[b]
            pnl = sim["q"] * si["gross"] - cvec
            per[cell][sym] = pd.Series(pnl, index=day).groupby(level=0).sum()
            comp[cell]["fund"][sym] = pd.Series(sim["fund"], index=day).groupby(level=0).sum()
            comp[cell]["px"][sym] = pd.Series(sim["px"], index=day).groupby(level=0).sum()
            comp[cell]["cost"][sym] = pd.Series(-cvec, index=day).groupby(level=0).sum()
            if cell == (4e-4, 3):
                for (a, b, qq) in sim["trades"]:
                    g = np.zeros(len(si["H"]))
                    g[a:b] = qq * si["gross"][a:b]
                    gd = pd.Series(g, index=day).groupby(level=0).sum()
                    gd = gd[gd != 0]
                    trades_all[cell].append({"sym": sym, "q": int(qq), "start": int(si["H"][a]), "end": int(si["H"][b]),
                                             "gross_by_day": gd, "cost_days": (day[a], day[b]), "cost": (per_leg[a], per_leg[b]),
                                             "hours": int(b - a)})
    E = pd.DataFrame(elig_days).fillna(0.0)
    N = E.sum(axis=1)
    out = {}
    for cell in cells:
        P = pd.DataFrame(per[cell]).reindex(E.index).fillna(0.0)
        book = (P * E).sum(axis=1) / N.replace(0, np.nan)
        book = book.dropna()
        book.index = book.index.tz_localize(None) if book.index.tz is not None else book.index
        dec = {kk: ((pd.DataFrame(v).reindex(E.index).fillna(0.0) * E).sum(axis=1) / N.replace(0, np.nan)).dropna() for kk, v in comp[cell].items()}
        out[cell] = {"book": book, "dec": dec, "N": N}
    return {"cells": out, "trades": trades_all.get((4e-4, 3), []), "N": N, "n_symbols": len(files)}


def dir_null(tr: list, N: pd.Series, D_is: pd.DatetimeIndex, reps: int = 500, seed: int = 20261224) -> dict:
    """Same entry / exit times, q randomised per trade; IS daily-book mean."""
    Nn = N.copy()
    Nn.index = Nn.index.tz_localize(None) if Nn.index.tz is not None else Nn.index
    G, Cc = [], []
    for t in tr:
        gd = t["gross_by_day"].copy()
        gd.index = gd.index.tz_localize(None) if gd.index.tz is not None else gd.index
        gd = gd[gd.index < C.CUT]
        g = float((gd / Nn.reindex(gd.index)).sum())
        cc = 0.0
        for dd, cv in zip(t["cost_days"], t["cost"], strict=True):
            dd = dd.tz_localize(None) if dd.tz is not None else dd
            if dd < C.CUT:
                cc += cv / float(Nn.get(dd, np.nan))
        G.append(g)
        Cc.append(cc)
    G, Cc = np.nan_to_num(np.array(G)), np.nan_to_num(np.array(Cc))
    D = len(D_is)
    obs = float((G - Cc).sum() / D)
    rng = np.random.default_rng(seed)
    null = np.array([float(((rng.choice([-1.0, 1.0], len(G)) * G) - Cc).sum() / D) for _ in range(reps)])
    return {"obs_mean": obs, "null_mean": float(null.mean()), "null_p95": float(np.quantile(null, 0.95)), "p": float((null >= obs).mean()),
            "n_trades_IS": int(sum(1 for t in tr if pd.Timestamp(t["start"], unit="ms") < C.CUT))}


def analyse() -> dict:
    res = {}
    streams = {}
    for U in ("U1", "U2"):
        r = run_universe(U)
        cells = r["cells"]
        prim = cells[(4e-4, 3)]
        b = prim["book"]
        st = C.by_seg(b, 365)
        v = C.verdict_3a(st)
        dec = {kk: C.by_seg(vv, 365) for kk, vv in prim["dec"].items()}
        nb = C.neighbourhood({f"th{int(t * 1e4)}_k{k}": cells[(t, k)]["book"] for (t, k) in cells}, 365)
        rm = run_universe(U, maker=True, cells=[(4e-4, 3)])
        tr = r["trades"]
        hold = [t["hours"] for t in tr]
        info = {"n_symbols": r["n_symbols"], "n_trades": len(tr), "median_hold_h": float(np.median(hold)) if hold else None,
                "mean_eligible_symbols": float(r["N"].mean())}
        hid = "H-CB-XV1" if U == "U1" else "H-CB-XV2"
        res[hid] = {"verdict": list(v), "stats": st, "tier3a": C.tier3a(st), "decomposition": dec,
                    "maker": C.by_seg(rm["cells"][(4e-4, 3)]["book"], 365), "info": info,
                    "dsr": C.dsr(b[b.index < C.CUT], C.N_DSR, 365)}
        res[f"neigh_{U}"] = nb
        streams[U] = b
        if U == "U1":
            res["H-CB-XV4"] = dir_null(tr, r["N"], b.index[b.index < C.CUT])
            d = res["H-CB-XV4"]
            d["verdict"] = ["supports" if d["p"] < 0.05 else ("contradicts" if d["obs_mean"] < d["null_mean"] else "inconclusive"), "inconclusive"]
        print(U, json.dumps(C.js({"v": v, "IS": st["IS"], "HO": st["HO"]}))[:600], flush=True)
    n1 = res["neigh_U1"]
    res["H-CB-XV3"] = {"verdict": ["supports" if n1["pass"] else ("contradicts" if n1["share_pos"] <= 0.25 else "inconclusive"), "inconclusive"],
                       "U1": n1, "U2": res["neigh_U2"]}
    pd.DataFrame(streams).to_parquet(C.OUT / "xvf_daily.parquet")
    C.save("xvf", res)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(sys.argv[2])
    else:
        r = analyse()
        print(json.dumps(C.js({k: v.get("verdict") for k, v in r.items() if isinstance(v, dict) and "verdict" in v})))
