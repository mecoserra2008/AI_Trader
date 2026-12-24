"""COMPB KIMP (kimchi premium) and CBP (Coinbase premium) daily rules on the Bybit perp. H-CB-KP1..KP4, H-CB-CB1..CB4.

    python -m ai_trader.research.compb.prem   -> data/research/compb/res/prem.json, prem_daily.parquet

Execution (registered): signal known at 24:00 UTC of day t; trade from the 01:00 UTC 1h close of day t+1 for H days on
the Bybit perp (lake), taker 5.5 + 2.0 bp per side, Bybit funding over the hold. Disclosed deviation: before the Bybit
perp history starts (2020-03 for BTC, ETH similar) the Binance spot daily close at 00:00 UTC is the trade price and no
funding is charged; perp-era-only statistics are reported alongside.
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.compb import common as C

COST = 2 * (5.5e-4 + 2.0e-4)


def _daily(name: str) -> pd.Series:
    d = pd.read_parquet(C.EXT / f"{name}.parquet")
    s = pd.Series(d["close"].astype(float).to_numpy(), index=pd.to_datetime(d["day"]).dt.tz_localize(None).dt.normalize())
    return s[~s.index.duplicated(keep="last")].sort_index()


def perp_path(sym: str) -> tuple[pd.Series, pd.Series]:
    """Price at 01:00 UTC of day d (index d) and Bybit funding settled in (01:00 d-1, 01:00 d] booked on d."""
    root = C.ROOT / "data" / "lake"
    fs = glob.glob(str(root / "bars" / "venue=bybit" / "price_type=last" / "freq=1h" / "**" / "*.parquet"), recursive=True)
    b = pl.concat([pl.read_parquet(f, columns=["symbol", "close_ts", "close"]).filter(pl.col("symbol") == sym) for f in fs]).sort("close_ts")
    b = b.filter(pl.col("close_ts").dt.hour() == 1).unique("close_ts").sort("close_ts")
    px = pd.Series(b["close"].to_numpy(), index=pd.to_datetime(b["close_ts"].dt.replace_time_zone(None).to_list()).normalize())
    ff = glob.glob(str(root / "funding" / "venue=bybit" / "**" / "*.parquet"), recursive=True)
    f = pl.concat([pl.read_parquet(x, columns=["symbol", "event_ts", "rate"]).filter(pl.col("symbol") == sym) for x in ff]).unique("event_ts").sort("event_ts")
    t = pd.to_datetime(f["event_ts"].dt.replace_time_zone(None).to_list())
    day = (t - pd.Timedelta(hours=1, milliseconds=1)).normalize() + pd.Timedelta(days=1)    # (01:00 d-1, 01:00 d] -> d
    fund = pd.Series(f["rate"].to_numpy(), index=day).groupby(level=0).sum()
    return px, fund


def trade_price(asset: str) -> tuple[pd.Series, pd.Series, pd.Timestamp]:
    """Daily trade price P_d (01:00 perp; before the perp, the Binance spot close of d-1 = 00:00 d) and funding on d."""
    px, fund = perp_path(f"{asset}USDT")
    spot = _daily(f"binance_spot_{asset}USDT")
    sp = spot.copy()
    sp.index = sp.index + pd.Timedelta(days=1)
    p0 = px.index.min()
    P = pd.concat([sp[sp.index < p0], px]).sort_index()
    P = P[~P.index.duplicated(keep="last")]
    full = pd.date_range(P.index.min(), P.index.max(), freq="D")
    return P.reindex(full).ffill(limit=2), fund.reindex(full).fillna(0.0), p0


def take(signals: list[tuple[pd.Timestamp, int]], H: int) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """One position at a time: signal day t -> entry day t+1, exit day t+1+H; signals inside a position are ignored."""
    out, busy = [], pd.Timestamp("1900-01-01")
    for t, s in sorted(signals):
        e = t + pd.Timedelta(days=1)
        if e < busy:
            continue
        x = e + pd.Timedelta(days=H)
        out.append((e, x, s))
        busy = x
    return out


def book(trades, P: pd.Series, F: pd.Series, gross: bool = False) -> tuple[pd.Series, pd.DataFrame]:
    r = P.pct_change()
    d = pd.Series(0.0, index=P.index)
    ev = []
    for e, x, s in trades:
        if e not in P.index or x > P.index[-1] or not np.isfinite(P.get(e, np.nan)):
            continue
        days = P.index[(P.index > e) & (P.index <= x)]
        if len(days) == 0:
            continue
        inc = s * r.loc[days]
        if not gross:
            inc = inc - s * F.loc[days]
            inc.iloc[0] -= COST / 2
            inc.iloc[-1] -= COST / 2
        d.loc[days] += inc.fillna(0.0).to_numpy()
        ep = s * (P.loc[x] / P.loc[e] - 1) - (0 if gross else COST + s * F.loc[days].sum())
        ev.append({"entry": e, "exit": x, "side": s, "ret": float(ep)})
    return d, pd.DataFrame(ev)


def ev_stats(ev: pd.DataFrame) -> dict:
    if len(ev) == 0:
        return {"IS": {"n": 0}, "HO": {"n": 0}}
    m = ev["entry"] < C.CUT
    return {"IS": C.boot_p_one(ev.loc[m, "ret"].to_numpy(), ev.loc[m, "entry"].to_numpy()),
            "HO": C.boot_p_one(ev.loc[~m, "ret"].to_numpy(), ev.loc[~m, "entry"].to_numpy())}


def random_null(ev: pd.DataFrame, P: pd.Series, F: pd.Series, H_of, valid: pd.DatetimeIndex, reps: int = 2000, seed: int = 20261224) -> dict:
    """Random signal days, same count per year, same H and sides (IS events only)."""
    e = ev[ev["entry"] < C.CUT]
    if len(e) < 5:
        return {"n": int(len(e))}
    obs = float(e["ret"].mean())
    rng = np.random.default_rng(seed)
    v = valid[valid < C.CUT - pd.Timedelta(days=31)]
    byyear = {y: v[v.year == y] for y in set(v.year)}
    yrs = e["entry"].dt.year.to_numpy()
    sides = e["side"].to_numpy()
    Hs = np.array([H_of(i) for i in range(len(e))])
    Pv = P.to_numpy()
    idx = {d: i for i, d in enumerate(P.index)}
    cF = np.r_[0.0, np.cumsum(F.to_numpy())]
    null = np.empty(reps)
    for k in range(reps):
        rs = []
        for y, s, h in zip(yrs, sides, Hs, strict=True):
            pool = byyear.get(y, v)
            if len(pool) == 0:
                pool = v
            t = pool[rng.integers(len(pool))]
            i = idx.get(t + pd.Timedelta(days=1))
            if i is None or i + h >= len(Pv):
                continue
            rs.append(s * (Pv[i + h] / Pv[i] - 1) - COST - s * (cF[i + h + 1] - cF[i + 1]))
        null[k] = np.nanmean(rs) if rs else np.nan
    return {"obs": obs, "null_mean": float(np.nanmean(null)), "null_p95": float(np.nanquantile(null, 0.95)),
            "p": float(np.nanmean(null >= obs)), "n": int(len(e))}


def streak_flip(x: pd.Series, m: int, up: bool) -> pd.Series:
    """First day x > 0 (up) / x < 0 (down) after >= m consecutive days on the other side (<= 0 / >= 0)."""
    other = (x <= 0) if up else (x >= 0)
    run = other.groupby((~other).cumsum()).cumsum()
    prev = run.shift(1).fillna(0)
    now = (x > 0) if up else (x < 0)
    return now & (prev >= m)


# ====================================================================== KIMP
def kimp_premium(asset: str) -> pd.Series:
    up = _daily(f"upbit_KRW-{asset}")
    krw = _daily("yf_KRW_X")
    bn = _daily(f"binance_spot_{asset}USDT")
    idx = up.index.intersection(bn.index)
    k1 = krw.reindex(pd.date_range(krw.index.min(), idx.max(), freq="D")).ffill().shift(1)
    return (np.log(up.loc[idx]) - np.log(k1.reindex(idx)) - np.log(bn.loc[idx])).dropna()


def kimp_rules(p: pd.Series, rule: str, a, H: int) -> list:
    if rule == "KF":
        f = streak_flip(p, a, up=True)
        return [(t, 1) for t in f.index[f]]
    mu = p.rolling(365, min_periods=180).mean()
    sd = p.rolling(365, min_periods=180).std()
    z = (p - mu) / sd
    return [(t, -1) for t in z.index[z > a]] + [(t, 1) for t in z.index[z < -a]]


# ====================================================================== CBP
def cbp_inputs() -> tuple[pd.Series, pd.Series]:
    cb, bn = _daily("coinbase_BTC-USD"), _daily("binance_spot_BTCUSDT")
    idx = cb.index.intersection(bn.index)
    c = (cb.loc[idx] - bn.loc[idx]) / bn.loc[idx]
    sma = bn.rolling(200, min_periods=200).mean()
    below = (bn < sma).reindex(idx).fillna(False)
    return c, below


def cbp_signals(c: pd.Series, below: pd.Series, zt: float, streak: int) -> dict[str, list]:
    z = (c - c.rolling(365, min_periods=180).mean()) / c.rolling(365, min_periods=180).std()
    r1 = [(t, 1) for t in z.index[z > zt]]
    f2 = streak_flip(c, streak, up=True)
    r2 = [(t, 1) for t in f2.index[f2]]
    r3 = [(t, -1) for t in z.index[(z < -zt) & below]]
    f4 = streak_flip(c, streak, up=False)
    r4 = [(t, -1) for t in f4.index[f4]]
    return {"R1": r1, "R2": r2, "R3": r3, "R4": r4}


def run() -> dict:
    res = {"KIMP": {}, "CBP": {}}
    streams = {}
    for asset in ("BTC", "ETH"):
        P, F, p0 = trade_price(asset)
        p = kimp_premium(asset)
        valid = p.index
        out = {"perp_start": str(p0.date()), "premium_first": str(p.index.min().date())}
        for rule, grid, prim in (("KF", [(m, H) for m in (1, 7, 14) for H in (3, 7, 14, 30)], (1, 7)),
                                 ("KZ", [(a, H) for a in (1.5, 2.0, 2.5) for H in (3, 7, 14, 30)], (2.0, 7))):
            cells = {}
            for a, H in grid:
                tr = take(kimp_rules(p, rule, a, H), H)
                d, ev = book(tr, P, F)
                cells[f"{a}_{H}"] = d
                if (a, H) == prim:
                    st = ev_stats(ev)
                    perp = ev[ev["entry"] >= p0] if len(ev) else ev
                    out[rule] = {"events": st, "verdict": list(C.verdict_trade(st["IS"], st["HO"])), "daily": C.by_seg(d, 365),
                                 "n_events": int(len(ev)), "perp_era": ev_stats(perp),
                                 "long_share": float((ev["side"] > 0).mean()) if len(ev) else None,
                                 "null": random_null(ev, P, F, lambda i, H=H: H, valid) if len(ev) else {},
                                 "dsr": C.dsr(d[d.index < C.CUT], C.N_DSR, 365)}
                    out[rule]["tier3a"] = bool(out[rule]["verdict"][0] == "supports" and st["HO"].get("mean", -1) > 0)
                    if asset == "BTC":
                        streams[f"KIMP_{rule}"] = d
            out[f"{rule}_neigh"] = C.neighbourhood(cells, 365)
        res["KIMP"][asset] = out
        print(asset, "KIMP", {r: out[r]["verdict"] for r in ("KF", "KZ")}, flush=True)
    # ---- CBP (BTC)
    P, F, p0 = trade_price("BTC")
    c, below = cbp_inputs()
    valid = c.index
    levels = {"loose": (1.5, 7), "base": (2.0, 14), "strict": (2.5, 21)}
    cells, prim = {}, None
    for lv, (zt, sk) in levels.items():
        sig = cbp_signals(c, below, zt, sk)
        for H in (7, 14, 30):
            subs, evs = [], []
            for rname, s in sig.items():
                tr = take(s, H)
                d, ev = book(tr, P, F)
                subs.append(d)
                if len(ev):
                    ev["rule"] = rname
                    evs.append(ev)
            comb = sum(subs) / 4
            cells[f"{lv}_{H}"] = comb
            if lv == "base" and H == 30:
                prim = (sig, comb, pd.concat(evs, ignore_index=True))
    sig, comb, ev = prim
    st = C.by_seg(comb, 365)
    res["CBP"]["H-CB-CB1"] = {"verdict": list(C.verdict_3a(st)), "stats": st, "tier3a": C.tier3a(st), "events": ev_stats(ev),
                              "n_events": {r: int((ev["rule"] == r).sum()) for r in ("R1", "R2", "R3", "R4")},
                              "dsr": C.dsr(comb[comb.index < C.CUT], C.N_DSR, 365)}
    streams["CBP"] = comb
    # CB2: per rule conditional (gross, H 30) minus signed unconditional 30-day mean
    r30 = (P.shift(-30) / P - 1)
    unc_is = float(r30[r30.index < C.CUT].mean())
    unc_ho = float(r30[r30.index >= C.CUT].mean())
    cb2 = {}
    npass = nwrong = 0
    for rname, s in sig.items():
        tr = take(s, 30)
        _, evg = book(tr, P, F, gross=True)
        if len(evg) == 0:
            cb2[rname] = {"n": 0}
            continue
        m = evg["entry"] < C.CUT
        x_is = evg.loc[m, "ret"].to_numpy() - evg.loc[m, "side"].to_numpy() * unc_is
        x_ho = evg.loc[~m, "ret"].to_numpy() - evg.loc[~m, "side"].to_numpy() * unc_ho
        a = C.boot_p_one(x_is, evg.loc[m, "entry"].to_numpy())
        b = C.boot_p_one(x_ho, evg.loc[~m, "entry"].to_numpy())
        cb2[rname] = {"IS": a, "HO": b, "median_signed_gross_IS": float(np.median(evg.loc[m, "ret"])) if m.any() else None,
                      "hit_IS": float((evg.loc[m, "ret"] > 0).mean()) if m.any() else None}
        if a.get("n", 0) >= 5 and a.get("mean", -1) > 0 and a.get("p_one", 1) < 0.15:
            npass += 1
        if a.get("mean", 0) < 0:
            nwrong += 1
    res["CBP"]["H-CB-CB2"] = {"verdict": ["supports" if npass >= 2 else ("contradicts" if nwrong >= 3 else "inconclusive"), "inconclusive"],
                              "per_rule": cb2, "uncond_30d_IS": unc_is, "uncond_30d_HO": unc_ho, "rules_passing": npass}
    nb = C.neighbourhood(cells, 365)
    res["CBP"]["H-CB-CB3"] = {"verdict": ["supports" if nb["pass"] else ("contradicts" if nb["share_pos"] <= 0.25 else "inconclusive"), "inconclusive"],
                              "neigh": nb}
    Hmap = lambda i: 30   # noqa: E731
    nl = random_null(ev, P, F, Hmap, valid)
    res["CBP"]["H-CB-CB4"] = {"verdict": ["supports" if nl.get("p", 1) < 0.15 else "inconclusive", "inconclusive"], "null": nl}
    # KIMP verdict assembly (BTC registered; ETH information)
    kb = res["KIMP"]["BTC"]
    res["H-CB-KP1"] = {"verdict": kb["KF"]["verdict"], "BTC": kb["KF"], "ETH_info": res["KIMP"]["ETH"]["KF"]}
    res["H-CB-KP2"] = {"verdict": kb["KZ"]["verdict"], "BTC": kb["KZ"], "ETH_info": res["KIMP"]["ETH"]["KZ"]}
    nf, nz = kb["KF_neigh"], kb["KZ_neigh"]
    res["H-CB-KP3"] = {"verdict": ["supports" if (nf["pass"] or nz["pass"]) else ("contradicts" if nf["share_pos"] <= 0.25 and nz["share_pos"] <= 0.25 else "inconclusive"),
                                   "inconclusive"], "KF": nf, "KZ": nz}
    ok = [r for r in ("KF", "KZ") if kb[r]["null"].get("p", 1) < 0.15 and kb[r]["verdict"][0] == "supports"]
    res["H-CB-KP4"] = {"verdict": ["supports" if ok else "inconclusive", "inconclusive"], "KF": kb["KF"]["null"], "KZ": kb["KZ"]["null"]}
    for k in ("H-CB-CB1", "H-CB-CB2", "H-CB-CB3", "H-CB-CB4"):
        res[k] = res["CBP"][k]
    pd.DataFrame(streams).to_parquet(C.OUT / "prem_daily.parquet")
    C.save("prem", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    print(json.dumps(C.js({k: v.get("verdict") for k, v in r.items() if isinstance(v, dict) and "verdict" in v})))
