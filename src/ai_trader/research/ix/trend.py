"""IX study 2: intraday trend at 1m-4h (H-IX-10..16).

    uv run python -m ai_trader.research.ix.trend grid      # 240-trial accumulators -> data/research/ix/trend_acc.npz
    uv run python -m ai_trader.research.ix.trend test      # H-IX-10..13 from the accumulators (+ detail rerun of the pick)
    uv run python -m ai_trader.research.ix.trend flow      # H-IX-14 (lake flow, 11-07 .. END)
    uv run python -m ai_trader.research.ix.trend ridge     # H-IX-15 / 16

Everything as registered: decisions every 5 minutes on completed 1m bars; taker entry at the next bar's open; maker
entry at C_t only on a >= 1 bp trade-through within 3 bars; filters F0 / F1 / F2; slices LIQ (top 40 by 30d median
turnover among eligible symbols of the day) / THIN.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ai_trader.research.ix import common as C

SIGS = ["TS5", "TS15", "TS60", "BRK15", "BRK60"]
HS = [5, 15, 60, 240]
FILT = ["F0", "F1", "F2"]
SLC = ["LIQ", "THIN"]
EXE = ["taker", "maker"]
T0 = pd.Timestamp("2026-06-01", tz="UTC")
NSLOT = int((C.END - T0) / pd.Timedelta(minutes=5))


def trial_names() -> list[str]:
    return [f"{s}|H{h}|{f}|{sl}|{e}" for s in SIGS for h in HS for f in FILT for sl in SLC for e in EXE]


def _elig_tables():
    P = pd.read_parquet(C.OUT / "panel_daily.parquet", columns=["date", "sym", "medturn", "S", "dec"])
    P = P[P.date >= T0 - pd.Timedelta(days=1)]
    P["rk"] = P.groupby("date")["medturn"].rank(ascending=False)
    P["liq"] = P.rk <= 40
    return P


def signals(d: pd.DataFrame) -> dict:
    """Per-minute arrays for one symbol: signals, filters, forward prices. Index aligned to d (1m grid)."""
    o, h, l, c, tu = (d[k].to_numpy("float64") for k in ("open", "high", "low", "close", "turnover"))
    lc = np.log(c)
    n = len(c)
    out = {"o": o, "h": h, "l": l, "c": c, "n": n}

    def lagdiff(L):
        x = np.full(n, np.nan)
        x[L:] = lc[L:] - lc[:-L]
        return x
    sig = {}
    for L in (5, 15, 60):
        sig[f"TS{L}"] = np.sign(lagdiff(L))
    hs, ls = pd.Series(h), pd.Series(l)
    for N in (15, 60):
        mx = hs.rolling(N).max().shift(1).to_numpy()
        mn = ls.rolling(N).min().shift(1).to_numpy()
        s = np.where(c > mx, 1.0, np.where(c < mn, -1.0, 0.0))
        s[np.isnan(mx)] = 0
        sig[f"BRK{N}"] = s
    out["sig"] = sig
    r240, r1440 = np.sign(lagdiff(240)), np.sign(lagdiff(1440))
    out["htf"] = np.where((r240 == r1440) & (r240 != 0), r240, 0.0)
    ct = np.cumsum(tu)
    t15 = np.full(n, np.nan)
    t15[15:] = ct[15:] - ct[:-15]
    t1440 = np.full(n, np.nan)
    t1440[1440:] = ct[1440:] - ct[:-1440]
    out["intens"] = t15 / (t1440 / 96.0)
    t60 = np.full(n, np.nan)
    t60[60:] = ct[60:] - ct[:-60]
    out["live"] = t60 > 0
    return out


def grid() -> None:
    P = _elig_tables()
    names = trial_names()
    K = len(names)
    sg = np.zeros((K, NSLOT), dtype=np.float32)    # sum gross bp
    sc = np.zeros((K, NSLOT), dtype=np.float32)    # sum cost bp
    nn = np.zeros((K, NSLOT), dtype=np.int32)
    idx = {nm: i for i, nm in enumerate(names)}
    for si, sym in enumerate(C.syms()):
        d = C.k1m(sym)
        if d.empty or d.index[-1] < T0:
            continue
        el = P[P.sym == sym].set_index("date")
        if el.empty:
            continue
        A = signals(d)
        ts = d.index
        # decision minute t = last completed bar before a 5-minute boundary
        dec = np.where(((ts.minute + 1) % 5 == 0))[0]
        dec = dec[(dec >= 1440) & (dec + 1 + 240 + 3 < A["n"])]
        tdec = ts[dec] + pd.Timedelta(minutes=1)
        day = tdec.floor("D")
        e = el.reindex(day)
        ok = e["S"].notna().to_numpy() & A["live"][dec]
        liq = e["liq"].fillna(False).to_numpy(bool)
        dec, tdec, liq = dec[ok], tdec[ok], liq[ok]
        slot = ((tdec - T0) / pd.Timedelta(minutes=5)).astype(int).to_numpy()
        good = (slot >= 0) & (slot < NSLOT)
        dec, slot, liq = dec[good], slot[good], liq[good]
        if len(dec) == 0:
            continue
        o, l, h, c = A["o"], A["l"], A["h"], A["c"]
        rt = C.taker_rt(sym)
        mk_cost = C.MAKER + C.TAKER + C.half_spread().get(sym, 5.0) + C.SLIP_FLOOR
        # maker fill bar (first of the next 3 bars that trades through C_t by >= 1 bp), per side
        ct = c[dec]
        fb_buy = np.full(len(dec), -1)
        fb_sell = np.full(len(dec), -1)
        for k in (3, 2, 1):
            fb_buy = np.where(l[dec + k] <= ct * (1 - 1e-4), dec + k, fb_buy)
            fb_sell = np.where(h[dec + k] >= ct * (1 + 1e-4), dec + k, fb_sell)
        htf = A["htf"][dec]
        inten = A["intens"][dec]
        for sname in SIGS:
            s = A["sig"][sname][dec]
            s = np.nan_to_num(s)
            fmask = {"F0": s != 0, "F1": (s != 0) & (htf == s), "F2": (s != 0) & (htf == s) & (inten >= 1.5)}
            for H in HS:
                g_t = s * 1e4 * np.log(o[dec + 1 + H] / o[dec + 1])
                fb = np.where(s > 0, fb_buy, fb_sell)
                filled = fb >= 0
                fbx = np.where(filled, fb, dec)
                g_m = s * 1e4 * np.log(o[np.minimum(fbx + H, A["n"] - 1)] / ct)
                for f, m in fmask.items():
                    for sl, smask in (("LIQ", liq), ("THIN", ~liq)):
                        mm = m & smask
                        if not mm.any():
                            continue
                        i = idx[f"{sname}|H{H}|{f}|{sl}|taker"]
                        sm = slot[mm]
                        sg[i] += np.bincount(sm, weights=g_t[mm], minlength=NSLOT).astype(np.float32)
                        cnt = np.bincount(sm, minlength=NSLOT)
                        sc[i] += (cnt * rt).astype(np.float32)
                        nn[i] += cnt.astype(np.int32)
                        mk = mm & filled
                        i = idx[f"{sname}|H{H}|{f}|{sl}|maker"]
                        sm = slot[mk]
                        sg[i] += np.bincount(sm, weights=g_m[mk], minlength=NSLOT).astype(np.float32)
                        cnt = np.bincount(sm, minlength=NSLOT)
                        sc[i] += (cnt * mk_cost).astype(np.float32)
                        nn[i] += cnt.astype(np.int32)
        print(si, sym, len(dec), flush=True)
    np.savez_compressed(C.OUT / "trend_acc.npz", sg=sg, sc=sc, nn=nn, names=np.array(names))


def _series(sg, sc, nn, i, net=True) -> pd.Series:
    m = nn[i] > 0
    v = (sg[i][m] - (sc[i][m] if net else 0)) / nn[i][m]
    t = T0 + pd.to_timedelta(np.where(m)[0] * 5, unit="min")
    return pd.Series(v, index=t)


def _per_trade(sg, sc, nn, i, blk_mask) -> tuple[float, float, int]:
    n = nn[i][blk_mask].sum()
    if n == 0:
        return np.nan, np.nan, 0
    return float(sg[i][blk_mask].sum() / n), float(sc[i][blk_mask].sum() / n), int(n)


def test() -> dict:
    z = np.load(C.OUT / "trend_acc.npz")
    sg, sc, nn, names = z["sg"].astype("float64"), z["sc"].astype("float64"), z["nn"], list(z["names"])
    slot_t = T0 + pd.to_timedelta(np.arange(NSLOT) * 5, unit="min")
    b = C.block(slot_t)
    rows = []
    for i, nm in enumerate(names):
        H = int(nm.split("|")[1][1:])
        lag = H // 5 + 12
        r = {"trial": nm}
        for k in ("ins", "disc", "val"):
            g, cst, n = _per_trade(sg, sc, nn, i, b == k)
            s = _series(sg, sc, nn, i)
            sb = s[C.block(s.index) == k]
            t = C.nw(sb.values, lag)
            r.update({f"{k}_gross": g, f"{k}_cost": cst, f"{k}_net": g - cst if n else np.nan, f"{k}_n": n,
                      f"{k}_t": t["t"], f"{k}_sr": float(sb.mean() / sb.std()) if len(sb) > 5 else np.nan})
        rows.append(r)
        C.log_trial("trend", nm, {k: r[k] for k in r if k != "trial"})
    T = pd.DataFrame(rows)
    C.save_out("trend_trials", T)
    res = {}
    # H-IX-10: pick on discovery (>= 2000 discovery trades)
    cand = T[T.disc_n >= 2000].sort_values("disc_net", ascending=False)
    pick = cand.iloc[0].trial
    i = names.index(pick)
    H = int(pick.split("|")[1][1:])
    s = _series(sg, sc, nn, i)
    bb = C.block(s.index)
    sr_val = float(s[bb == "val"].mean() / s[bb == "val"].std())
    srs = T.disc_sr.dropna()
    res["H-IX-10"] = {"pick": pick, "dir": "gt", "ins": C.nw(s[bb == "ins"].values, H // 5 + 12),
                      "disc": C.nw(s[bb == "disc"].values, H // 5 + 12), "val": C.nw(s[bb == "val"].values, H // 5 + 12),
                      "val_per_trade": T.loc[i, ["val_gross", "val_cost", "val_net", "val_n"]].to_dict(),
                      "disc_per_trade": T.loc[i, ["disc_gross", "disc_cost", "disc_net", "disc_n"]].to_dict(),
                      "dsr_disc": C.deflated_sharpe(float(T.loc[i, "disc_sr"]), int((bb == "disc").sum()), len(names),
                                                    sr_var=float(srs.var())),
                      "sr_val_per_slot": sr_val, "n_positive_disc_net": int((T.disc_net > 0).sum()),
                      "n_positive_val_net": int((T.val_net > 0).sum()), "top5_disc": cand.head(5)[["trial", "disc_net", "val_net"]].to_dict("records")}
    # H-IX-11 fixed: TS5 H5 F0 all symbols taker -> combine LIQ + THIN
    def comb(prefix, net=True):
        ii = [names.index(f"{prefix}|LIQ|taker"), names.index(f"{prefix}|THIN|taker")]
        g = sg[ii].sum(0)
        c_ = sc[ii].sum(0)
        n_ = nn[ii].sum(0)
        m = n_ > 0
        v = (g[m] - (c_[m] if net else 0)) / n_[m]
        return pd.Series(v, index=slot_t[m]), g, c_, n_
    for hid, prefix, lag in (("H-IX-11", "TS5|H5|F0", 12), ("H-IX-13", "TS60|H240|F1", 60)):
        s, g, c_, n_ = comb(prefix)
        bb = C.block(s.index)
        res[hid] = {"dir": "gt", "spec": prefix, **{k: C.nw(s[bb == k].values, lag) for k in ("ins", "disc", "val")},
                    "clean": C.nw(s[bb != "ins"].values, lag)}
        for k in ("ins", "disc", "val"):
            m = b == k
            res[hid][k]["gross_per_trade"] = float(g[m].sum() / max(n_[m].sum(), 1))
            res[hid][k]["cost_per_trade"] = float(c_[m].sum() / max(n_[m].sum(), 1))
            res[hid][k]["trades"] = int(n_[m].sum())
    # H-IX-12: F1 - F0 gross, averaged over the 20 combos, all symbols, taker
    diffs = []
    for sname in SIGS:
        for H in HS:
            s1, *_ = comb(f"{sname}|H{H}|F1", net=False)
            s0, *_ = comb(f"{sname}|H{H}|F0", net=False)
            dd = (s1 - s0.reindex(s1.index)).dropna()
            diffs.append(dd.rename(f"{sname}|{H}"))
    D = pd.concat(diffs, axis=1).mean(axis=1)
    bb = C.block(D.index)
    res["H-IX-12"] = {"dir": "gt", **{k: C.nw(D[bb == k].values, 60) for k in ("ins", "disc", "val")},
                      "clean": C.nw(D[bb != "ins"].values, 60)}
    C.save_out("trend_tests", res)
    # heatmap file: net per trade by H x signal (all symbols, taker, F0/F1), per block
    hm = []
    for sname in SIGS:
        for H in HS:
            for f in FILT:
                for e in EXE:
                    for k in ("ins", "disc", "val"):
                        ii = [names.index(f"{sname}|H{H}|{f}|{sl}|{e}") for sl in SLC]
                        m = b == k
                        n_ = nn[ii][:, m].sum()
                        if n_:
                            hm.append({"signal": sname, "H": H, "filter": f, "exec": e, "blk": k,
                                       "gross_bp": sg[ii][:, m].sum() / n_, "cost_bp": sc[ii][:, m].sum() / n_,
                                       "net_bp": (sg[ii][:, m].sum() - sc[ii][:, m].sum()) / n_, "trades": int(n_)})
    C.save_out("trend_heatmap", pd.DataFrame(hm))
    return res


def detail(pick: str) -> dict:
    """Long / short split and BTC-beta-adjusted net bp of one taker/maker trial (validation and discovery)."""
    sname, Hs, f, sl, e = pick.split("|")
    H = int(Hs[1:])
    P = _elig_tables()
    btc = C.k1m("BTCUSDT")
    bo = btc["open"]
    out = []
    for sym in C.syms():
        d = C.k1m(sym)
        el = P[P.sym == sym].set_index("date")
        if d.empty or el.empty:
            continue
        A = signals(d)
        ts = d.index
        dec = np.where(((ts.minute + 1) % 5 == 0))[0]
        dec = dec[(dec >= 1440) & (dec + 1 + H + 3 < A["n"])]
        tdec = ts[dec] + pd.Timedelta(minutes=1)
        ee = el.reindex(tdec.floor("D"))
        ok = ee["S"].notna().to_numpy() & A["live"][dec] & (tdec >= T0)
        liq = ee["liq"].fillna(False).to_numpy(bool)
        ok &= liq if sl == "LIQ" else ~liq
        s = np.nan_to_num(A["sig"][sname][dec])
        m = s != 0
        if f in ("F1", "F2"):
            m &= A["htf"][dec] == s
        if f == "F2":
            m &= A["intens"][dec] >= 1.5
        m &= ok
        if e != "taker":
            continue
        dd, ss = dec[m], s[m]
        g = ss * 1e4 * np.log(A["o"][dd + 1 + H] / A["o"][dd + 1])
        t_in = ts[dd + 1]
        b_r = 1e4 * np.log(bo.reindex(t_in + pd.Timedelta(minutes=H)).to_numpy() / bo.reindex(t_in).to_numpy())
        out.append(pd.DataFrame({"t": t_in, "sym": sym, "side": ss, "gross": g, "btc": ss * b_r, "cost": C.taker_rt(sym)}))
    X = pd.concat(out, ignore_index=True)
    X["blk"] = C.block(X.t)
    X["net"] = X.gross - X.cost
    res = {}
    for k in ("disc", "val"):
        q = X[X.blk == k].dropna()
        if q.empty:
            continue
        beta = float(np.polyfit(q.btc, q.gross, 1)[0]) if len(q) > 100 else np.nan
        res[k] = {"long_net": float(q.net[q.side > 0].mean()), "short_net": float(q.net[q.side < 0].mean()),
                  "n_long": int((q.side > 0).sum()), "n_short": int((q.side < 0).sum()), "beta_btc": beta,
                  "net_beta_adj": float((q.gross - beta * q.btc - q.cost).mean())}
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "grid":
        grid()
    elif cmd == "test":
        r = test()
        r["H-IX-10"]["detail"] = detail(r["H-IX-10"]["pick"]) if r["H-IX-10"]["pick"].endswith("taker") else {}
        C.save_out("trend_tests", r)
        print(json.dumps(r, indent=1, default=float)[:6000])
