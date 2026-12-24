"""COMPB LIST: short new Bybit perps from day 2 (crowd-vs-rule). H-CB-LS1..LS4.

    python -m ai_trader.research.compb.listing   -> data/research/compb/res/list.json, list_daily.parquet
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.compb import common as C

DAY = 86_400_000
FIVE = 300_000
LAUNCH_MIN = int(pd.Timestamp("2024-12-08", tz="UTC").timestamp() * 1000)
TAKER = 5.5e-4
TIERS = ((100e6, 1.5e-4), (20e6, 5e-4), (3e6, 15e-4))
K5 = C.ROOT / "data" / "research" / "dcx" / "raw" / "k5"
FUND = C.ROOT / "data" / "research" / "altwk" / "raw" / "funding"
DS, HS = (1, 3, 7), (7, 14, 30, 60)


def hs_of(tv: float) -> float:
    for thr, h in TIERS:
        if tv >= thr:
            return h
    return 25e-4


def load_sym(s: str):
    k = pl.read_parquet(K5 / f"{s}.parquet", columns=["ts", "open", "close", "turnover"]).sort("ts")
    f = pl.read_parquet(FUND / f"{s}.parquet").sort("ts") if (FUND / f"{s}.parquet").exists() else pl.DataFrame({"ts": [], "rate": []})
    return (k["ts"].to_numpy(), k["open"].to_numpy(), k["close"].to_numpy(), k["turnover"].to_numpy(),
            f["ts"].to_numpy().astype(np.int64), f["rate"].to_numpy().astype(float))


def event_path(ts, op, cl, tv, fts, frt, entry_ms: int, H: int, side: int = -1):
    """Entry at the open of the first bar >= entry_ms; exit at the close of the bar ending at entry + H days (or the last
    bar). Returns daily increments (UTC day of each 00:00 close and of the exit), episode net return, flags."""
    a = int(np.searchsorted(ts, entry_ms, "left"))
    if a >= len(ts):
        return None
    e_ms, pe = int(ts[a]), float(op[a])
    target = e_ms + H * DAY
    b = int(np.searchsorted(ts, target - FIVE, "right")) - 1     # bar ending at / before target
    trunc = b >= len(ts) - 1 and ts[-1] + FIVE < target
    b = min(max(b, a), len(ts) - 1)
    x_ms, px = int(ts[b] + FIVE), float(cl[b])
    tv24 = float(tv[max(0, a - 288):a].sum()) if a > 0 else 0.0
    h = hs_of(tv24) if a >= 288 else 25e-4
    cost = TAKER + h
    # daily marks: closes of bars ending at 00:00 within (e, x)
    ends = ts[a:b + 1] + FIVE
    mk = np.nonzero(ends % DAY == 0)[0]
    mk = mk[(ends[mk] > e_ms) & (ends[mk] < x_ms)]
    mts = np.r_[ends[mk], x_ms]
    mpx = np.r_[cl[a + mk], px]
    prev = np.r_[pe, mpx[:-1]]
    inc = side * (mpx - prev) / pe                # static position: MTM per unit of entry notional (as registered)
    # funding: short receives sum of rates settled in (e, x]
    i0, i1 = np.searchsorted(fts, e_ms, "right"), np.searchsorted(fts, x_ms, "right")
    fr = frt[i0:i1]
    fday = (fts[i0:i1] - 1) // DAY
    days = (mts - 1) // DAY
    inc[0] -= cost
    inc[-1] -= cost
    out = pd.Series(inc, index=days).groupby(level=0).sum()
    if len(fr):
        fs = pd.Series(-side * fr, index=fday).groupby(level=0).sum()
        out = out.add(fs, fill_value=0.0)
    ep = side * (px / pe - 1) - 2 * cost + float((-side * fr).sum())
    return {"daily": out, "ret": ep, "entry_ms": e_ms, "exit_ms": x_ms, "trunc": bool(trunc), "hs": h, "gross": side * (px / pe - 1),
            "funding": float((-side * fr).sum())}


def run() -> dict:
    uni = json.loads((C.ROOT / "data" / "research" / "altwk" / "universe.json").read_text())["symbols"]
    syms = [s for s, v in uni.items() if v["launch_ms"] >= LAUNCH_MIN and (K5 / f"{s}.parquet").exists()]
    btc = load_sym("BTCUSDT")
    cells = {(D, H, hd): [] for D in DS for H in HS for hd in ("none", "btc")}
    ev_rows = []
    for s in syms:
        ts, op, cl, tv, fts, frt = load_sym(s)
        if len(ts) < 288 * 2:
            continue
        t0 = int(ts[0])
        if t0 < LAUNCH_MIN:
            continue
        for D in DS:
            for H in HS:
                e = event_path(ts, op, cl, tv, fts, frt, t0 + D * DAY, H)
                if e is None:
                    continue
                cells[(D, H, "none")].append(e)
                hb = event_path(*btc, e["entry_ms"], H, side=+1)
                if hb is not None:
                    e2 = dict(e)
                    e2["daily"] = e["daily"].add(hb["daily"], fill_value=0.0)
                    e2["ret"] = e["ret"] + hb["ret"]
                    cells[(D, H, "btc")].append(e2)
                if D == 1 and H == 30:
                    ev_rows.append({"symbol": s, "entry_ms": e["entry_ms"], "ret": e["ret"], "gross": e["gross"], "funding": e["funding"],
                                    "trunc": e["trunc"], "hs": e["hs"], "launch": t0})
    def daily_book(evs):
        if not evs:
            return pd.Series(dtype=float)
        df = pd.concat([e["daily"] for e in evs], axis=1)
        b = df.mean(axis=1)                         # mean over open events (NaN = not open)
        idx = pd.RangeIndex(int(df.index.min()), int(df.index.max()) + 1)
        b = b.reindex(idx).fillna(0.0)
        b.index = pd.to_datetime(b.index * DAY, unit="ms")
        return b
    books = {k: daily_book(v) for k, v in cells.items()}
    prim = books[(1, 30, "none")]
    st = C.by_seg(prim, 365)
    ev = pd.DataFrame(ev_rows)
    ev["entry"] = pd.to_datetime(ev["entry_ms"], unit="ms")
    m = ev["entry"] < C.CUT
    evs = {"IS": C.boot_p_one(ev.loc[m, "ret"].to_numpy(), ev.loc[m, "entry"].to_numpy()),
           "HO": C.boot_p_one(ev.loc[~m, "ret"].to_numpy(), ev.loc[~m, "entry"].to_numpy())}
    res = {"n_listings": int(len(ev)), "n_symbols_scanned": len(syms)}
    res["H-CB-LS1"] = {"verdict": list(C.verdict_3a(st)), "stats": st, "events": evs, "tier3a": C.tier3a(st),
                       "decomp_IS": {"gross": float(ev.loc[m, "gross"].mean()), "funding": float(ev.loc[m, "funding"].mean()),
                                     "net": float(ev.loc[m, "ret"].mean()), "median_net": float(ev.loc[m, "ret"].median())},
                       "decomp_HO": {"gross": float(ev.loc[~m, "gross"].mean()), "funding": float(ev.loc[~m, "funding"].mean()),
                                     "net": float(ev.loc[~m, "ret"].mean())},
                       "truncated": int(ev["trunc"].sum()), "worst_event": float(ev["ret"].min()), "dsr": C.dsr(prim[prim.index < C.CUT], C.N_DSR, 365)}
    nb = C.neighbourhood({f"D{D}_H{H}_{hd}": b for (D, H, hd), b in books.items()}, 365)
    res["H-CB-LS2"] = {"verdict": ["supports" if nb["pass"] else ("contradicts" if nb["share_pos"] <= 0.25 else "inconclusive"), "inconclusive"],
                       "neigh": nb}
    # LS3 matched aged-alt shorts (daily-close granularity)
    aged_daily, aged_f, launch = {}, {}, {}
    for s, v in uni.items():
        if not (K5 / f"{s}.parquet").exists():
            continue
        k = pl.read_parquet(K5 / f"{s}.parquet", columns=["ts", "close", "turnover"]).sort("ts")
        k = k.with_columns((pl.col("ts") // DAY).alias("d"))
        d = k.group_by("d").agg(pl.col("close").last(), pl.col("turnover").sum(), pl.col("ts").max().alias("mx")).sort("d")
        aged_daily[s] = (d["d"].to_numpy(), d["close"].to_numpy(), d["turnover"].to_numpy())
        if (FUND / f"{s}.parquet").exists():
            f = pl.read_parquet(FUND / f"{s}.parquet").sort("ts")
            aged_f[s] = (f["ts"].to_numpy().astype(np.int64), f["rate"].to_numpy().astype(float))
        launch[s] = v["launch_ms"]
    rng = np.random.default_rng(20261224)
    diffs_is, diffs_ho = [], []
    def aged_ret(s, eday, H):
        dd, c, t = aged_daily[s]
        i = int(np.searchsorted(dd, eday, "left"))
        j = int(np.searchsorted(dd, eday + H, "left"))
        if i <= 0 or i >= len(dd) or dd[i] != eday:
            return None
        j = min(j, len(dd) - 1)
        pe, px = c[i - 1], c[j]                          # close of day eday-1 = 00:00 eday
        h = hs_of(float(t[i - 1]))
        fts, frt = aged_f.get(s, (np.zeros(0, np.int64), np.zeros(0)))
        a, b = np.searchsorted(fts, eday * DAY, "right"), np.searchsorted(fts, dd[j] * DAY, "right")
        return -(px / pe - 1) - 2 * (TAKER + h) + float(frt[a:b].sum())
    draws = 200
    mean_matched = np.zeros(draws)
    lst = []
    for _, r in ev.iterrows():
        eday = int(r["entry_ms"] // DAY) + 1               # next 00:00 after the listing entry
        cand = [s for s in aged_daily if launch.get(s, 1e18) <= r["entry_ms"] - 180 * DAY and s != r["symbol"]]
        lst.append((r, eday, cand))
    per_draw_is, per_draw_ho = [], []
    for k in range(draws):
        dis, dho = [], []
        for r, eday, cand in lst:
            if not cand:
                continue
            for _try in range(5):
                s = cand[rng.integers(len(cand))]
                v = aged_ret(s, eday, 30)
                if v is not None:
                    break
            if v is None:
                continue
            (dis if r["entry"] < C.CUT else dho).append(r["ret"] - v)
        per_draw_is.append(np.mean(dis) if dis else np.nan)
        per_draw_ho.append(np.mean(dho) if dho else np.nan)
    pis, pho = np.array(per_draw_is), np.array(per_draw_ho)
    # one representative draw for a clustered t (draw 0 recomputed) + the across-draw distribution
    res["H-CB-LS3"] = {"mean_diff_IS": float(np.nanmean(pis)), "q05_IS": float(np.nanquantile(pis, 0.05)), "share_draws_pos_IS": float(np.nanmean(pis > 0)),
                       "mean_diff_HO": float(np.nanmean(pho)), "share_draws_pos_HO": float(np.nanmean(pho > 0))}
    # p: event-level t of (listing - matched) averaged over draws using the IS events' dispersion
    dif = []
    rng2 = np.random.default_rng(1)
    for r, eday, cand in lst:
        if r["entry"] >= C.CUT or not cand:
            continue
        vs = [aged_ret(cand[rng2.integers(len(cand))], eday, 30) for _ in range(20)]
        vs = [v for v in vs if v is not None]
        if vs:
            dif.append((r["entry"], r["ret"] - float(np.mean(vs))))
    dd_ = pd.DataFrame(dif, columns=["entry", "d"])
    ls3 = C.boot_p_one(dd_["d"].to_numpy(), dd_["entry"].to_numpy())
    res["H-CB-LS3"]["event_t_IS"] = ls3
    res["H-CB-LS3"]["verdict"] = ["supports" if (ls3.get("mean", -1) > 0 and ls3.get("p_one", 1) < 0.15) else
                                  ("contradicts" if (ls3.get("mean", 1) < 0 and ls3.get("p_neg", 1) < 0.05) else "inconclusive"), "inconclusive"]
    # LS4 descriptive: day-2 -> day-30 long return
    ev["long_ret"] = -ev["gross"]
    ev["q"] = ev["entry"].dt.to_period("Q").astype(str)
    res["H-CB-LS4"] = {"verdict": ["descriptive", "descriptive"],
                       "share_positive_long_IS": float((ev.loc[m, "long_ret"] > 0).mean()), "median_long_IS": float(ev.loc[m, "long_ret"].median()),
                       "share_positive_long_HO": float((ev.loc[~m, "long_ret"] > 0).mean()), "median_long_HO": float(ev.loc[~m, "long_ret"].median()),
                       "by_quarter": {q: {"n": int(len(g)), "share_pos": float((g["long_ret"] > 0).mean()), "median": float(g["long_ret"].median()),
                                          "mean": float(g["long_ret"].mean())} for q, g in ev.groupby("q")}}
    pd.DataFrame({f"D{D}_H{H}_{hd}": b for (D, H, hd), b in books.items()}).to_parquet(C.OUT / "list_daily.parquet")
    ev.drop(columns=["entry"]).to_parquet(C.OUT / "list_events.parquet")
    C.save("list", res)
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.js({k: v.get("verdict") for k, v in r.items() if isinstance(v, dict) and "verdict" in v})))
