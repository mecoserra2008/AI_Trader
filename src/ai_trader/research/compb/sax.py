"""COMPB SAX: execution enhancers (E1 maker exits, E2 funding-timed entries / exits) and a 12-gate entry family on the
spec A sleeve (six Book v1b coins). H-CB-SX1..SX6.

    python -m ai_trader.research.compb.sax trades    -> data/research/compb/sax_trades.parquet (+ reconciliation)
    python -m ai_trader.research.compb.sax analyse   -> data/research/compb/res/sax.json
"""

from __future__ import annotations

import gc
import math
import sys

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.compb import common as C

COINS = ("BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT")
H8 = 8 * 3_600_000
MIN = 60_000
TAKER, SLIP, MAKER = 5.5e-4, 2.0e-4, 2.0e-4


def minute_path(sym: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from ai_trader.research.relx_data import KL

    fs = sorted((KL / sym).glob("*.parquet"))
    d = pl.concat([pl.read_parquet(f, columns=["ts", "px_exp", "high", "low", "close"]) for f in fs]).sort("ts")
    sc = 10.0 ** (-d["px_exp"].cast(pl.Float64).to_numpy())
    out = (d["ts"].to_numpy(), d["high"].to_numpy() * sc, d["low"].to_numpy() * sc, d["close"].to_numpy() * sc)
    del d
    return out


def oi_series(sym: str) -> tuple[np.ndarray, np.ndarray]:
    from ai_trader.research.relx_data import MET

    m = pl.read_parquet(MET / f"{sym}.parquet", columns=["ts", "sum_open_interest"]).drop_nulls().filter(pl.col("sum_open_interest") > 0).sort("ts")
    return m["ts"].to_numpy() + 5 * MIN, m["sum_open_interest"].to_numpy().astype(float)     # known at ts + 5 min


def build_trades(coins=COINS) -> None:
    from ai_trader.research import compare_build as CB
    from ai_trader.research import port_study as P
    from ai_trader.research import stress as S
    from ai_trader.research import trend_spec as TS

    CB._cap_duckdb()
    rows, recon = [], {}
    for sym in coins:
        ctx = S.load_ctx(sym, CB.AS_OF, need_rb=False)
        zs = TS.zoo_signals(ctx.f4)
        sig = TS.ensembles(zs, ctx.f4, None)["zoo_ew"]
        bars = TS.make_bars(ctx.f4, ctx.f1, ctx.path, None)
        tr = S._norm(S.annotate(TS.walk(sig, bars, TS.Spec("zoo_ew")), ctx, "spec_a", "base"))
        rn = S.r_net(tr)
        f1 = ctx.f1.filter((pl.col("close_ts").dt.hour() == 0) & (pl.col("close_ts").dt.minute() == 0))
        mid_ms, mid_px = S._ms(f1["close_ts"]), f1["close"].to_numpy().astype(float)
        dn, vn = P.mtm(tr, rn, mid_ms, mid_px)
        dly = pd.Series(vn).groupby(dn).sum()
        cached = pd.read_parquet(CB.CACHE / "specs" / f"{sym}.parquet")
        cached = cached[cached["spec"] == "spec_a"].set_index("day")["r"]
        j = pd.concat({"a": dly, "b": cached}, axis=1).fillna(0.0)
        recon[sym] = {"corr": float(j["a"].corr(j["b"])), "n_trades": int(tr.height)}
        # funding settlements (ms, rate)
        fi = ctx.funding
        f_ts = fi[0] if fi is not None else np.zeros(0, dtype=np.int64)
        f_rate = np.diff(fi[1]) if fi is not None else np.zeros(0)
        # 1h context for gates
        h = ctx.f1.select(pl.col("close_ts"), pl.col("close")).with_columns(pl.col("close").cast(pl.Float64))
        h_ms, h_c = S._ms(h["close_ts"]), h["close"].to_numpy()
        lr = np.diff(np.log(h_c), prepend=np.nan)
        r24 = np.log(h_c) - np.log(np.r_[np.full(24, np.nan), h_c[:-24]])
        s24 = pd.Series(r24).rolling(24 * 30, min_periods=24 * 10).std().shift(1).to_numpy()
        rv7 = pd.Series(lr).rolling(24 * 7, min_periods=24 * 3).std()
        rv_p80 = rv7.rolling(24 * 365, min_periods=24 * 90).quantile(0.8).shift(1).to_numpy()
        rv7 = rv7.to_numpy()
        o_ts, o_v = oi_series(sym)
        m_ts, m_hi, m_lo, m_c = minute_path(sym)
        e_ms, x_ms = S._ms(tr["entry_ts"]), S._ms(tr["exit_ts"])
        side = tr["side"].to_numpy().astype(float)
        entry, exitp, stop = (tr[k].to_numpy().astype(float) for k in ("entry", "exit", "stop"))
        kind = tr["kind"].to_numpy()
        den = np.abs(entry - stop) + entry * S.base_budget(kind)
        why = tr["why"].to_numpy()
        fund = np.nan_to_num(tr["funding"].to_numpy().astype(float))
        for i in range(tr.height):
            r = {"symbol": sym, "entry_ms": int(e_ms[i]), "exit_ms": int(x_ms[i]), "side": int(side[i]), "entry": entry[i], "exit": exitp[i],
                 "stop": stop[i], "den": den[i], "why": str(why[i]), "kind": str(kind[i]), "funding": fund[i], "r_net": float(rn[i])}
            # ---- E1: maker exit for non-stop exits
            for T in (5, 15, 60):
                g = 0.0
                filled = None
                if why[i] != "stop":
                    x0 = exitp[i]
                    a = int(np.searchsorted(m_ts, x_ms[i], "left"))        # minute bars opening at / after the decision
                    b = min(a + T, len(m_ts))
                    if b > a and m_ts[a] - x_ms[i] < 5 * MIN:
                        if side[i] > 0:   # selling to exit
                            hit = np.nonzero(m_hi[a:b] >= x0 * (1 + 1e-4))[0]
                        else:
                            hit = np.nonzero(m_lo[a:b] <= x0 * (1 - 1e-4))[0]
                        filled = bool(len(hit))
                        base_cost = (TAKER + SLIP) * x0
                        if filled:
                            new_x, new_cost = x0, MAKER * x0
                        else:
                            new_x = m_c[b - 1]
                            new_cost = (TAKER + SLIP) * new_x
                        g = (side[i] * (new_x - x0) - new_cost + base_cost) / den[i]
                r[f"e1_{T}"] = g
                r[f"e1_{T}_filled"] = filled
            # ---- E2: funding-timed (settlement-aligned closes)
            g2, nfx = 0.0, 0
            for kind_, t_ms in (("entry", e_ms[i]), ("exit", x_ms[i])):
                if kind_ == "exit" and why[i] == "stop":
                    continue
                k = int(np.searchsorted(f_ts, t_ms, "left"))
                if k >= len(f_ts) or f_ts[k] != t_ms:
                    continue
                rate = f_rate[k]
                a1 = int(np.searchsorted(m_ts, t_ms - MIN, "left"))       # the minute bar [T-1m, T): its close = P_T-1m
                if a1 >= len(m_ts) or m_ts[a1] != t_ms - MIN:
                    continue
                p_m1 = m_c[a1]
                p_t = entry[i] if kind_ == "entry" else exitp[i]
                if kind_ == "entry" and side[i] * rate < 0:
                    g2 += (-side[i] * rate * entry[i] + side[i] * (p_t - p_m1)) / den[i]
                    nfx += 1
                if kind_ == "exit" and side[i] * rate > 0:
                    g2 += (side[i] * rate * entry[i] + side[i] * (p_m1 - p_t)) / den[i]
                    nfx += 1
            r["e2"] = g2
            r["e2_n"] = nfx
            # ---- gate inputs at entry (information before e_ms)
            j = int(np.searchsorted(h_ms, e_ms[i], "right")) - 1
            r["r24"] = float(r24[j]) if j >= 0 else np.nan
            r["s24"] = float(s24[j]) if j >= 0 else np.nan
            r["rv7"] = float(rv7[j]) if j >= 0 else np.nan
            r["rv_p80"] = float(rv_p80[j]) if j >= 0 else np.nan
            k = int(np.searchsorted(f_ts, e_ms[i], "right")) - 1
            r["last_rate"] = float(f_rate[k]) if k >= 0 else np.nan
            q = int(np.searchsorted(o_ts, e_ms[i], "right")) - 1
            q0 = int(np.searchsorted(o_ts, e_ms[i] - 24 * 3_600_000, "right")) - 1
            r["dloi24"] = float(np.log(o_v[q] / o_v[q0])) if (q >= 0 and q0 >= 0 and e_ms[i] - o_ts[q] < 3_600_000) else np.nan
            rows.append(r)
        print(sym, recon[sym], flush=True)
        del ctx, m_ts, m_hi, m_lo, m_c
        gc.collect()
    df = pd.DataFrame(rows)
    (C.OUT / "sax_parts").mkdir(parents=True, exist_ok=True)
    tag = "_".join(coins)
    df.to_parquet(C.OUT / "sax_parts" / f"{tag}.parquet")
    C.save(f"sax_recon_{tag}", recon)


def merge() -> None:
    import json

    df = pd.concat([pd.read_parquet(C.OUT / "sax_parts" / f"{s}.parquet") for s in COINS], ignore_index=True)
    df.to_parquet(C.OUT / "sax_trades.parquet")
    rec = {}
    for s in COINS:
        rec.update(json.loads((C.RES / f"sax_recon_{s}.json").read_text()))
    C.save("sax_recon", rec)


# ====================================================================== analysis
def flags(df: pd.DataFrame) -> pd.DataFrame:
    et = pd.to_datetime(df["entry_ms"], unit="ms", utc=True)
    dow, hr = et.dt.dayofweek, et.dt.hour
    s = df["side"]
    f = pd.DataFrame(index=df.index)
    f["G01_weekend"] = dow >= 5
    f["G02_cme_closed"] = ((dow == 4) & (hr >= 21)) | (dow == 5) | ((dow == 6) & (hr < 23))
    f["G03_asia"] = hr.isin([0, 4])
    f["G04_us"] = hr.isin([16, 20])
    f["G05_settle_close"] = hr.isin([0, 8, 16])
    f["G06_crowded_funding"] = (s * df["last_rate"]) > 1e-4
    f["G07_oi_closures"] = df["dloi24"] < 0
    f["G08_oi_chase"] = (s * df["r24"] > 0) & (df["dloi24"] > 0.05)
    last2 = (et + pd.Timedelta(days=2)).dt.month != et.dt.month
    f["G09_month_turn"] = last2 | (et.dt.day == 1)
    f["G10_expiry_fri"] = (dow == 4) & (hr < 12)
    f["G11_chase"] = (s * df["r24"]) > 2.5 * df["s24"]
    f["G12_high_vol"] = df["rv7"] > df["rv_p80"]
    # G07 as registered: long with r24 > 0 & dOI < 0, or short with r24 < 0 & dOI < 0
    f["G07_oi_closures"] = (df["dloi24"] < 0) & (s * df["r24"] > 0)
    return f


def seg_mask(df):
    return pd.to_datetime(df["entry_ms"], unit="ms") < C.CUT


def gate_family(df: pd.DataFrame) -> dict:
    F = flags(df)
    isn = seg_mask(df).to_numpy()
    r = df["r_net"].to_numpy()
    ts = pd.to_datetime(df["entry_ms"], unit="ms").to_numpy()
    wk = pd.to_datetime(ts).to_period("W").astype(str).to_numpy()
    out = {}
    rng = np.random.default_rng(20261224)
    reps = 2000
    for seg, m in (("IS", isn), ("HO", ~isn)):
        rr, ww = r[m], wk[m]
        u, inv = np.unique(ww, return_inverse=True)
        boots = [rng.integers(0, len(u), len(u)) for _ in range(reps)]
        res = {}
        tstar = np.zeros((reps, F.shape[1]))
        for gi, g in enumerate(F.columns):
            fl = F[g].fillna(False).to_numpy()[m]
            n1, n0 = int(fl.sum()), int((~fl).sum())
            if n1 < 5 or n0 < 5:
                res[g] = {"n_flag": n1, "n_unflag": n0}
                continue
            d_obs = rr[fl].mean() - rr[~fl].mean()
            s1 = np.bincount(inv, weights=rr * fl, minlength=len(u))
            c1 = np.bincount(inv, weights=fl.astype(float), minlength=len(u))
            s0 = np.bincount(inv, weights=rr * (~fl), minlength=len(u))
            c0 = np.bincount(inv, weights=(~fl).astype(float), minlength=len(u))
            bd = np.array([s1[ix].sum() / max(c1[ix].sum(), 1) - s0[ix].sum() / max(c0[ix].sum(), 1) for ix in boots])
            se = bd.std(ddof=1)
            t = d_obs / se if se > 0 else np.nan
            tstar[:, gi] = (bd - d_obs) / se if se > 0 else 0.0
            import scipy.stats as st

            res[g] = {"n_flag": n1, "n_unflag": n0, "mean_flag": float(rr[fl].mean()), "mean_unflag": float(rr[~fl].mean()),
                      "delta": float(d_obs), "se": float(se), "t": float(t), "p_two": float(2 * (1 - st.norm.cdf(abs(t)))),
                      "p_one_pos": float(1 - st.norm.cdf(t)), "p_one_neg": float(st.norm.cdf(t))}
        if seg == "IS":
            gs = [g for g in F.columns if "t" in res.get(g, {})]
            ps = np.array([res[g]["p_two"] for g in gs])
            o = np.argsort(ps)
            m_ = len(ps)
            bh = np.zeros(m_, bool)
            thr = 0.10 * (np.arange(1, m_ + 1) / m_)
            passed = np.nonzero(ps[o] <= thr)[0]
            if len(passed):
                bh[o[: passed.max() + 1]] = True
            q = np.minimum.accumulate((ps[o] * m_ / np.arange(1, m_ + 1))[::-1])[::-1]
            qv = np.empty(m_)
            qv[o] = np.minimum(q, 1)
            # Romano-Wolf step-down on |t|
            idx = [list(F.columns).index(g) for g in gs]
            absT = np.array([abs(res[g]["t"]) for g in gs])
            order = np.argsort(-absT)
            rw = np.ones(m_)
            prev = 0.0
            active = list(order)
            for k in order:
                mx = np.abs(tstar[:, [idx[a] for a in active]]).max(axis=1)
                p = float((mx >= absT[k]).mean())
                prev = max(prev, p)
                rw[k] = prev
                active.remove(k)
            for gk, g in enumerate(gs):
                d = res[g]
                d["bh_pass"] = bool(bh[gk])
                d["bh_q"] = float(qv[gk])
                d["rw_p"] = float(rw[gk])
                d["discovery"] = bool(bh[gk] and d["n_flag"] >= 30 and abs(d["delta"]) >= 0.10)
        out[seg] = res
    disc = [g for g, d in out["IS"].items() if d.get("discovery")]
    anybh = any(d.get("bh_pass") for d in out["IS"].values())
    out["H-CB-SX4"] = {"verdict": ["supports" if disc else ("contradicts" if not anybh else "inconclusive"), "inconclusive"],
                       "discoveries": disc, "min_bh_q": min((d.get("bh_q", 1) for d in out["IS"].values()), default=1.0)}
    sx5 = {}
    for g in disc:
        di, dh = out["IS"][g], out["HO"].get(g, {})
        same = "delta" in dh and np.sign(dh["delta"]) == np.sign(di["delta"])
        p = dh.get("p_one_pos") if di["delta"] > 0 else dh.get("p_one_neg")
        sx5[g] = {"HO": dh, "same_sign": bool(same), "verdict": "supports" if (same and p is not None and p < 0.05) else "inconclusive"}
    out["H-CB-SX5"] = {"verdict": ["inconclusive", "supports" if sx5 and all(v["verdict"] == "supports" for v in sx5.values()) else "inconclusive"],
                       "per": sx5}
    out["flag_shares_IS"] = {g: float(F.loc[seg_mask(df), g].fillna(False).mean()) for g in F.columns}
    return out


def daily_diff(df: pd.DataFrame, col: str) -> dict[str, pd.Series]:
    """Per coin: the per-trade R gain booked on the exit day (calendar index)."""
    out = {}
    for sym, g in df.groupby("symbol"):
        d = pd.to_datetime(g["exit_ms"], unit="ms").dt.normalize()
        out[sym] = pd.Series(g[col].to_numpy(), index=d).groupby(level=0).sum()
    return out


def book_with(df: pd.DataFrame, gains: dict[str, pd.Series] | None = None, drop_mask: pd.Series | None = None) -> pd.DataFrame:
    """Recompose Book v1b with WS16 coin streams + daily gains (enhancers) or minus dropped trades' daily MTM (gates;
    approximated by removing the dropped trades' net R on their exit day)."""
    bi = C.book_inputs()
    W = bi["W"].copy()
    add = {}
    if gains is not None:
        add = gains
    if drop_mask is not None:
        dd = df[drop_mask].copy()
        dd["neg"] = -dd["r_net"]
        add = daily_diff(dd, "neg")
    for sym, s in add.items():
        col = f"WS16|spec_a|{sym}"
        s = s.reindex(W.index).fillna(0.0)
        W[col] = W[col] + s.where(W[col].notna(), 0.0)
    return C.compose_v1b(W=W)


def analyse() -> dict:
    df = pd.read_parquet(C.OUT / "sax_trades.parquet")
    isn = seg_mask(df)
    ts = pd.to_datetime(df["entry_ms"], unit="ms").to_numpy()
    res = {"n_trades": {"IS": int(isn.sum()), "HO": int((~isn).sum())}, "recon": __import__("json").loads((C.RES / "sax_recon.json").read_text())}
    base_R = {"IS": C.boot_p_one(df.loc[isn, "r_net"], ts[isn]), "HO": C.boot_p_one(df.loc[~isn, "r_net"], ts[~isn])}
    res["base_R"] = base_R
    base = C.compose_v1b()
    # E1
    e1 = {}
    for T in (5, 15, 60):
        c = f"e1_{T}"
        nonstop = df["why"] != "stop"
        fr = df.loc[nonstop, f"{c}_filled"].dropna()
        e1[T] = {"IS": C.boot_p_one(df.loc[isn, c], ts[isn]), "HO": C.boot_p_one(df.loc[~isn, c], ts[~isn]),
                 "fill_rate": float(fr.astype(float).mean()) if len(fr) else None, "n_nonstop": int(nonstop.sum()),
                 "mean_gain_filled": float(df.loc[df[f"{c}_filled"] == True, c].mean()),          # noqa: E712
                 "mean_gain_missed": float(df.loc[df[f"{c}_filled"] == False, c].mean())}         # noqa: E712
    v = C.verdict_trade(e1[15]["IS"], e1[15]["HO"])
    robust = all(e1[T]["IS"].get("mean", -1) > 0 for T in (5, 15, 60))
    res["H-CB-SX1"] = {"verdict": list(v), "cells": e1, "robust_all_T_positive": robust,
                       "tier3a": bool(v[0] == "supports" and e1[15]["HO"].get("mean", -1) > 0)}
    # E2
    e2 = {"IS": C.boot_p_one(df.loc[isn, "e2"], ts[isn]), "HO": C.boot_p_one(df.loc[~isn, "e2"], ts[~isn]),
          "share_affected": float((df["e2_n"] > 0).mean()), "mean_gain_affected_R": float(df.loc[df["e2_n"] > 0, "e2"].mean())}
    res["H-CB-SX2"] = {"verdict": list(C.verdict_trade(e2["IS"], e2["HO"])), "stats": e2}
    # E3 book
    df["e3"] = df["e1_15"] + df["e2"]
    bk3 = book_with(df, gains=daily_diff(df, "e3"))
    pg3 = C.paired_gain(bk3["book"], base["book"])
    bk1 = book_with(df, gains=daily_diff(df, "e1_15"))
    bk2 = book_with(df, gains=daily_diff(df, "e2"))
    res["H-CB-SX3"] = {"verdict": C.guard([("supports" if pg3["IS"]["gain"] > 0 and pg3["IS"]["p_gain_le0"] < 0.15 else
                                    ("contradicts" if pg3["IS"]["gain"] < 0 and pg3["IS"]["p_gain_le0"] > 0.95 else "inconclusive")),
                                   ("supports" if pg3["HO"].get("gain", -1) > 0 and pg3["HO"].get("p_gain_le0", 1) < 0.05 else "inconclusive")]),
                       "E3": pg3, "E1_only": C.paired_gain(bk1["book"], base["book"]), "E2_only": C.paired_gain(bk2["book"], base["book"]),
                       "e3_trade": {"IS": C.boot_p_one(df.loc[isn, "e3"], ts[isn]), "HO": C.boot_p_one(df.loc[~isn, "e3"], ts[~isn])}}
    if res["H-CB-SX3"]["E2_only"]["IS"].get("gain", 0) < 0.01:
        res["H-CB-SX2"]["immaterial"] = True
    # gates
    gf = gate_family(df)
    res["gates"] = {"IS": gf["IS"], "HO": gf["HO"], "flag_shares_IS": gf["flag_shares_IS"]}
    res["H-CB-SX4"] = gf["H-CB-SX4"]
    res["H-CB-SX5"] = gf["H-CB-SX5"]
    disc = gf["H-CB-SX4"]["discoveries"]
    if disc:
        F = flags(df)
        drop = pd.Series(False, index=df.index)
        for g in disc:
            fl = F[g].fillna(False)
            drop |= fl if gf["IS"][g]["delta"] < 0 else ~fl
        bkg = book_with(df, drop_mask=drop)
        pgg = C.paired_gain(bkg["book"], base["book"])
        res["H-CB-SX6"] = {"verdict": C.guard([("supports" if pgg["IS"]["gain"] > 0 and pgg["IS"]["p_gain_le0"] < 0.15 else "inconclusive"),
                                       ("supports" if pgg["HO"].get("gain", -1) > 0 and pgg["HO"].get("p_gain_le0", 1) < 0.05 else "inconclusive")]),
                           "gain": pgg, "dropped_share": float(drop.mean())}
    else:
        res["H-CB-SX6"] = {"verdict": ["inconclusive", "inconclusive"], "note": "no discovery"}
    pd.DataFrame({"book": base["book"], "book_e3": bk3["book"]}).to_parquet(C.OUT / "sax_books.parquet")
    C.save("sax", res)
    return res


if __name__ == "__main__":
    import json

    if sys.argv[1] == "trades":
        build_trades(tuple(sys.argv[2:]) or COINS)
    elif sys.argv[1] == "merge":
        merge()
    else:
        r = analyse()
        print(json.dumps(C.js({k: v.get("verdict") for k, v in r.items() if isinstance(v, dict) and "verdict" in v})))
