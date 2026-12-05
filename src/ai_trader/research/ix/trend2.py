"""IX study 2, part 2: order-flow confirmation (H-IX-14) and the ridge model (H-IX-15 / 16).

    uv run python -m ai_trader.research.ix.trend2 flow
    uv run python -m ai_trader.research.ix.trend2 ridge
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ai_trader.research.ix import common as C
from ai_trader.research.ix import flow as FL
from ai_trader.research.ix.trend import T0, _elig_tables, signals


def flow_test() -> dict:
    """TSMOM_15 / H 60 / F1 / taker trades on flow symbols, 11-07 .. END: gross with flow agreement minus gross of all."""
    P = _elig_tables()
    rows = []
    for sym in C.syms():
        F = FL.load(sym)
        if F.empty:
            continue
        d = C.k1m(sym)
        el = P[P.sym == sym].set_index("date")
        if d.empty or el.empty:
            continue
        A = signals(d)
        ts = d.index
        dec = np.where(((ts.minute + 1) % 5 == 0))[0]
        dec = dec[(dec >= 1440) & (dec + 1 + 60 < A["n"])]
        tdec = ts[dec] + pd.Timedelta(minutes=1)
        sel = tdec >= C.FLOW0
        dec, tdec = dec[sel], tdec[sel]
        ee = el.reindex(tdec.floor("D"))
        ok = ee["S"].notna().to_numpy() & A["live"][dec]
        s = np.nan_to_num(A["sig"]["TS15"][dec])
        m = ok & (s != 0) & (A["htf"][dec] == s)
        dec, tdec, s = dec[m], tdec[m], s[m]
        if len(dec) == 0:
            continue
        g = s * 1e4 * np.log(A["o"][dec + 1 + 60] / A["o"][dec + 1])
        # flow over the 15 completed minutes before the decision; a minute is usable only if known by the decision
        F = F.reindex(pd.date_range(F.index.min(), F.index.max(), freq="1min"))
        imb = (F.buy_notional - F.sell_notional).fillna(0).rolling(15, min_periods=10).sum()
        ofi = F.ofi.fillna(0).rolling(15, min_periods=10).sum()
        obi = F.obi_10.rolling(15, min_periods=10).mean()
        cnt = F.buy_notional.notna().rolling(15).sum()
        last_min = tdec - pd.Timedelta(minutes=1)
        known = F.known_ts.reindex(last_min)
        kn_ok = (pd.to_datetime(known, utc=True) <= tdec + pd.Timedelta(seconds=30)).to_numpy()  # 1m rows finalise ~seconds after the minute
        im, of, ob, cn = (x.reindex(last_min).to_numpy() for x in (imb, ofi, obi, cnt))
        rows.append(pd.DataFrame({"t": tdec, "sym": sym, "s": s, "gross": g, "imb": np.sign(im) == s,
                                  "ofi": np.sign(of) == s, "obi": np.sign(ob) == s, "have": (cn >= 10) & kn_ok,
                                  "intens": A["intens"][dec] >= 1.5, "cost": C.taker_rt(sym)}))
    X = pd.concat(rows, ignore_index=True)
    X = X[X.have]
    res = {}
    for name, cond in (("imb_and_ofi", X.imb & X.ofi), ("obi", X.obi), ("imb_ofi_F2", X.imb & X.ofi & X.intens)):
        a = X.groupby("t").gross.mean()
        b = X[cond].groupby("t").gross.mean()
        dd = (b - a.reindex(b.index)).dropna()
        bb = C.block(dd.index)
        res[name] = {"all": C.nw(dd.values, 24), "disc": C.nw(dd.values[bb != "val"], 24), "val": C.nw(dd.values[bb == "val"], 24),
                     "gross_all": float(X.gross.mean()), "gross_cond": float(X.gross[cond].mean()),
                     "net_cond": float((X.gross - X.cost)[cond].mean()), "n_all": int(len(X)), "n_cond": int(cond.sum())}
    res["n_symbols"] = int(X.sym.nunique())
    C.save_out("trend_flow", res)
    return res


# ----------------------------------------------------------------------------------------------------------- ridge
FEAT = ["z5", "z15", "z60", "z240", "z1440", "f1s", "lint", "lvol", "z15xlint"]


def _features(sym: str) -> pd.DataFrame:
    d = C.k1m(sym)
    if d.empty:
        return pd.DataFrame()
    c = d["close"].to_numpy("float64")
    o = d["open"].to_numpy("float64")
    lc = np.log(c)
    r1 = np.diff(lc, prepend=lc[0])
    sig = np.sqrt(pd.Series(r1 ** 2).ewm(halflife=60, adjust=False).mean().to_numpy())
    sig = np.where(sig > 0, sig, np.nan)
    A = signals(d)
    n = len(c)
    ts = d.index
    dec = np.where(ts.minute % 15 == 14)[0]
    dec = dec[(dec >= 7 * 1440) & (dec + 61 < n)]
    out = {"t": ts[dec] + pd.Timedelta(minutes=1)}
    for L in (5, 15, 60, 240, 1440):
        out[f"z{L}"] = (lc[dec] - lc[dec - L]) / (sig[dec] * np.sqrt(L))
    s60 = np.sign(lc[dec] - lc[dec - 60])
    out["f1s"] = np.where(A["htf"][dec] == s60, s60, 0.0)
    out["lint"] = np.log(np.clip(A["intens"][dec], 1e-3, None))
    med7 = pd.Series(sig).rolling(7 * 1440, min_periods=1440).median().to_numpy()
    out["lvol"] = np.log(sig[dec] / med7[dec])
    out["z15xlint"] = out["z15"] * out["lint"]
    out["y"] = (lc[dec + 60] - lc[dec]) / (sig[dec] * np.sqrt(60))
    out["sig60_bp"] = sig[dec] * np.sqrt(60) * 1e4
    out["entry"] = o[dec + 1]
    out["exit"] = o[dec + 61]
    out["live"] = A["live"][dec]
    X = pd.DataFrame(out)
    X["sym"] = sym
    for k in FEAT + ["y", "sig60_bp", "entry", "exit"]:
        X[k] = X[k].astype("float32")
    return X


def ridge() -> dict:
    from sklearn.linear_model import Ridge
    P = _elig_tables()
    parts = []
    for sym in C.syms():
        X = _features(sym)
        if X.empty:
            continue
        el = P[P.sym == sym].set_index("date")
        e = el.reindex(X.t.dt.floor("D"))
        X = X[e["S"].notna().to_numpy() & X.live.to_numpy()]
        X = X.replace([np.inf, -np.inf], np.nan).dropna(subset=FEAT + ["y"]).drop(columns=["live"])
        parts.append(X)
    X = pd.concat(parts, ignore_index=True)
    del parts
    X["sym"] = X["sym"].astype("category")
    X["blk"] = pd.Categorical(C.block(X.t))
    FM = X[FEAT].to_numpy("float32")
    YY = np.clip(X.y.to_numpy("float32"), -10, 10)    # winsorised target for fitting only (labelled deviation)
    DAYS = X.t.values.astype("datetime64[D]")

    def fit(mask: np.ndarray):
        idx = np.where(mask)[0]
        days = DAYS[idx]
        ud = np.unique(days)
        folds = np.array_split(ud, 5)
        best, ba = np.inf, 1.0
        for a in (1.0, 10.0, 100.0, 1000.0, 1e4, 1e5):
            err = 0.0
            for k in range(1, 5):                       # expanding purged time-series CV, 1-day embargo
                te = idx[np.isin(days, folds[k])]
                trm = idx[days < folds[k][0] - np.timedelta64(1, "D")]
                if len(trm) < 1000 or len(te) == 0:
                    continue
                m = Ridge(alpha=a).fit(FM[trm], YY[trm])
                err += float(((m.predict(FM[te]) - YY[te]) ** 2).sum())
            if err < best:
                best, ba = err, a
        return Ridge(alpha=ba).fit(FM[idx], YY[idx]), ba

    def evaluate(m, ev: pd.DataFrame) -> dict:
        ev = ev.copy()
        ev["pred"] = m.predict(ev[FEAT].to_numpy("float32"))
        ev["sym"] = ev.sym.astype(str)
        ic = ev.groupby("t").apply(lambda g: g.pred.rank().corr(g.y.rank()) if len(g) >= 20 else np.nan).dropna()
        # trade rule: |pred| x sigma_60 > cost, one open position per symbol (60 min = 4 decisions)
        ev["cost"] = ev.sym.map(C.taker_rt)
        ev = ev.sort_values(["sym", "t"])
        trades = []
        for sym, g in ev.groupby("sym"):
            busy = pd.Timestamp(0, tz="UTC")
            for r in g.itertuples():
                if r.t < busy:
                    continue
                if abs(r.pred) * r.sig60_bp > r.cost:
                    s = np.sign(r.pred)
                    trades.append((r.t, sym, s, s * 1e4 * np.log(r.exit / r.entry) - r.cost))
                    busy = r.t + pd.Timedelta(minutes=60)
        T = pd.DataFrame(trades, columns=["t", "sym", "s", "net"])
        per_t = T.groupby("t").net.mean() if len(T) else pd.Series(dtype=float)
        return {"ic": C.nw(ic.values, 8), "trade": C.nw(per_t.values, 8), "n_trades": len(T),
                "net_per_trade": float(T.net.mean()) if len(T) else np.nan,
                "long_net": float(T.net[T.s > 0].mean()) if len(T) else np.nan,
                "short_net": float(T.net[T.s < 0].mean()) if len(T) else np.nan, "n_long": int((T.s > 0).sum()) if len(T) else 0}
    res = {}
    m, a = fit((X.t < C.VAL).to_numpy())
    res["val"] = evaluate(m, X[X.blk == "val"])
    res["val"]["alpha"] = a
    res["val"]["coef"] = dict(zip(FEAT, np.round(m.coef_, 5).tolist()))
    mi, ai = fit((X.t < pd.Timestamp("2026-06-21", tz="UTC")).to_numpy())
    res["ins"] = evaluate(mi, X[(X.t >= pd.Timestamp("2026-06-21", tz="UTC")) & (X.t < C.CUT)])
    res["ins"]["alpha"] = ai
    res["n_rows"] = len(X)
    C.save_out("trend_ridge", res)
    C.log_trial("trend", "ridge60", {"val_ic": res["val"]["ic"]["mean"], "val_net": res["val"]["net_per_trade"]})
    return res


if __name__ == "__main__":
    r = {"flow": flow_test, "ridge": ridge}[sys.argv[1]]()
    print(json.dumps(r, indent=1, default=float)[:5000])
