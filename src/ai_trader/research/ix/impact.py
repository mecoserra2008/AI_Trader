"""IX study 4: liquidity forecast and price impact from the lake's order flow (H-IX-20..22) + the slippage function.

    uv run python -m ai_trader.research.ix.impact test

Per symbol-minute (flow1m extract): r = 1e4 log(mid_t / mid_{t-1}); sigma-hat = sqrt EWMA(hl 60) of r^2 up to t-1;
V-hat = EWMA (hl 30) of 1m turnover up to t-1; Q = buy - sell notional in minute t; D25 = bid + ask USD depth within 25 bp
(time-weighted), side depth of minute t-1 (ask for Q > 0). Minutes with book_cov < 0.8 or book_span_bps < 25 dropped.
Discovery 11-07 .. 11-13 (fit), validation 11-14 .. END (test).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ai_trader.research.ix import common as C
from ai_trader.research.ix import flow as FL

DGRID = np.round(np.arange(0.05, 1.501, 0.01), 2)


def frame(sym: str) -> pd.DataFrame:
    F = FL.load(sym)
    if len(F) < 2000:
        return pd.DataFrame()
    F = F.reindex(pd.date_range(F.index.min(), F.index.max(), freq="1min"))
    ok = (F.book_cov >= 0.8) & (F.book_span_bps >= 25) & F.mid.notna()
    mid = F.mid.where(ok)
    r = 1e4 * np.log(mid / mid.shift(1))
    sig = np.sqrt((r ** 2).ewm(halflife=60, min_periods=30, ignore_na=True).mean().shift(1))
    tu = (F.buy_notional.fillna(0) + F.sell_notional.fillna(0))
    vh = tu.ewm(halflife=30, min_periods=30).mean().shift(1)
    d25 = (F.depth_bid_25 + F.depth_ask_25).where(ok)
    ld = np.log(d25)
    t15 = tu.rolling(15, min_periods=10).sum()
    t1440 = tu.rolling(1440, min_periods=240).mean() * 15
    X = pd.DataFrame({
        "r": r, "sig": sig, "Q": F.buy_notional - F.sell_notional, "vh": vh,
        "dside": np.where(F.buy_notional - F.sell_notional > 0, F.depth_ask_25.shift(1), F.depth_bid_25.shift(1)),
        "ld": ld, "ld_next": ld.shift(-1), "ld_next5": ld.shift(-5), "ld_mean60": ld.rolling(60, min_periods=20).mean(),
        "lvh": np.log(vh), "absrz": r.abs() / sig, "spread": F.spread_bps.where(ok), "lint": np.log(t15 / t1440),
        "ok": ok & ok.shift(1, fill_value=False)})
    X = X[X.ok].drop(columns="ok").replace([np.inf, -np.inf], np.nan).astype("float32")
    X["sym"] = sym
    return X


def _day_sums(y, x, day) -> pd.DataFrame:
    """Per day and delta on DGRID: sum y f, sum f^2, sum y^2 with f = sign(x) |x|^delta."""
    ax = np.abs(x)
    sx = np.sign(x)
    rows = []
    for dd in np.unique(day):
        m = day == dd
        yy, aa, ss = y[m], ax[m], sx[m]
        syf, sff = [], []
        for ch in np.array_split(DGRID, 8):
            f = ss[None, :] * aa[None, :] ** ch[:, None]
            syf.append(f @ yy)
            sff.append((f * f).sum(1))
        rows.append(pd.DataFrame({"day": dd, "delta": DGRID, "syf": np.concatenate(syf), "sff": np.concatenate(sff),
                                  "syy": float(yy @ yy)}))
    return pd.concat(rows)


def _best_delta(S: pd.DataFrame) -> tuple[float, float]:
    g = S.groupby("delta")[["syf", "sff", "syy"]].sum()
    sse = g.syy - g.syf ** 2 / g.sff
    d = float(sse.idxmin())
    return d, float(g.loc[d, "syf"] / g.loc[d, "sff"])


def test() -> dict:
    parts = [frame(s) for s in sorted(p.stem for p in FL.FDIR.glob("*.parquet"))]
    X = pd.concat([p for p in parts if len(p)], ignore_index=False)
    del parts
    X["sym"] = X["sym"].astype("category")
    X.index.name = "t"
    X = X.reset_index()
    X["blk"] = np.where(X.t < C.VAL, "disc", "val")
    res: dict = {"n_symbols": int(X.sym.nunique()), "rows": {b: int((X.blk == b).sum()) for b in ("disc", "val")}}
    # ---------------- H-IX-20 liquidity forecast
    feats = ["ld", "ld_mean60", "lvh", "absrz", "spread", "lint"]
    isval = (X.blk == "val").to_numpy()
    tt = X.t.to_numpy()
    for tgt, name in (("ld_next", "1m"), ("ld_next5", "5m")):
        M = np.column_stack([X[f].to_numpy("float64") for f in feats])
        y = X[tgt].to_numpy("float64")
        ok = np.isfinite(M).all(1) & np.isfinite(y)
        tr, te = ok & ~isval, ok & isval
        A = np.column_stack([np.ones(tr.sum()), M[tr]])
        b = np.linalg.lstsq(A, y[tr], rcond=None)[0]
        del A
        pred = b[0] + M[te] @ b[1:]
        e_m = (pred - y[te]) ** 2
        e_p = (M[te, 0] - y[te]) ** 2
        dm = pd.Series(e_m - e_p).groupby(tt[te]).mean()
        res[f"H-IX-20_{name}"] = {"dm": C.nw(dm.values, 60), "mse_model": float(e_m.mean()), "mse_persist": float(e_p.mean()),
                                  "coef": dict(zip(["const"] + feats, np.round(b, 4).tolist()))}
        del M, y, pred
    # ---------------- H-IX-21 concavity (NLS by profile over delta; day-block bootstrap)
    X = X[["t", "sym", "blk", "r", "sig", "Q", "vh", "dside", "spread"]]
    Z = X[(X.sig > 0) & (X.vh >= 10) & X.r.notna() & X.Q.notna()]
    del X
    out21 = {}
    for b_ in ("disc", "val"):
        q = Z[Z.blk == b_]
        y = (q.r.astype("float64") / q.sig.astype("float64")).to_numpy()
        x = (q.Q.astype("float64") / q.vh.astype("float64")).to_numpy()
        S = _day_sums(y, x, q.t.values.astype("datetime64[D]"))
        d, lam = _best_delta(S)
        days = S.day.unique()
        rng = np.random.default_rng(20261205)
        boots = []
        for _ in range(1000):
            pick = rng.choice(days, len(days), replace=True)
            cnt = pd.Series(pick).value_counts()
            w = S.day.map(cnt).fillna(0).to_numpy()
            Sw = S.assign(syf=S.syf * w, sff=S.sff * w, syy=S.syy * w)
            boots.append(_best_delta(Sw)[0])
        boots = np.array(boots)
        out21[b_] = {"delta": d, "lambda": lam, "boot_lo": float(np.quantile(boots, 0.05)), "boot_hi": float(np.quantile(boots, 0.95)),
                     "p_delta_ge_1": float((boots >= 1).mean()), "n": len(q), "days": len(days)}
    res["H-IX-21"] = out21
    # ---------------- H-IX-22 depth vs volume sqrt law
    C.save_out("impact_tests", res)
    Z2 = Z[Z.dside > 0]
    del Z
    import gc
    gc.collect()
    Q = Z2.Q.to_numpy("float64")
    fD = np.sign(Q) * np.sqrt(np.abs(Q) / Z2.dside.to_numpy("float64"))
    fV = np.sign(Q) * np.sqrt(np.abs(Q) / Z2.vh.to_numpy("float64"))
    y = Z2.r.to_numpy("float64") / Z2.sig.to_numpy("float64")
    del Q
    tr = (Z2.blk == "disc").to_numpy()
    aD = float((y[tr] * fD[tr]).sum() / (fD[tr] ** 2).sum())
    aV = float((y[tr] * fV[tr]).sum() / (fV[tr] ** 2).sum())
    te = ~tr
    eD = (y[te] - aD * fD[te]) ** 2
    eV = (y[te] - aV * fV[te]) ** 2
    dm = pd.Series(eD - eV).groupby(Z2.t.values[te]).mean()
    yv = y[te]
    sst = ((yv - yv.mean()) ** 2).sum()
    res["H-IX-22"] = {"aD": aD, "aV": aV, "dm": C.nw(dm.values, 60), "r2_D_val": float(1 - eD.sum() / sst),
                      "r2_V_val": float(1 - eV.sum() / sst)}
    del fD, fV, y, eD, eV, yv
    C.save_out("impact_tests", res)
    # ---------------- slippage table (deliverable): per symbol medians on validation, cost of a marketable order
    V = Z2.loc[Z2.blk == "val", ["sym", "spread", "sig", "vh", "dside"]]
    del Z2
    V["sym"] = V.sym.astype(str)
    T = V.groupby("sym").agg(spread=("spread", "median"), sig=("sig", "median"), vh=("vh", "median"),
                             d25=("dside", "median"), d25_p10=("dside", lambda v: v.quantile(0.1)),
                             vh_p10=("vh", lambda v: v.quantile(0.1)))
    for q_ in (50, 100, 200, 400, 1000):
        imp_v = aV * T.sig * np.sqrt(q_ / T.vh)              # H-IX-22: the volume law won out of sample
        imp_v10 = aV * T.sig * np.sqrt(q_ / T.vh_p10)
        walk = 12.5 * q_ / T.d25
        T[f"slip_{q_}"] = T.spread / 2 + np.maximum(imp_v, walk)
        T[f"slip_{q_}_thin"] = T.spread / 2 + np.maximum(imp_v10, 12.5 * q_ / T.d25_p10)
    C.save_out("impact_symbols", T.reset_index())
    res["slip_function"] = ("slip_bps(Q, sym) = spread_bps/2 + max(aV * sigma1m_bps * sqrt(Q / Vhat_1m), 12.5 * Q / D25_side); "
                            "aV fitted on discovery (H-IX-22: the volume law beat the depth law); for stops use the 10th percentiles of Vhat and side depth (thin-book state)")
    C.save_out("impact_tests", res)
    return res


if __name__ == "__main__":
    r = test()
    print(json.dumps(r, indent=1, default=float)[:5000])
