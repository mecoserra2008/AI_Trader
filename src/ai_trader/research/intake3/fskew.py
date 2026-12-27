"""INTAKE3 FSKEW (H-IN3-07 / -08 / -09): the commodity skewness premium (Fernandez-Perez, Frijns, Fuertes, Miffre 2018) on the
futures panel, the same sort on financial futures, and the COT payer check.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name in3_fskew -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.intake3.fskew
      -> data/research/intake3/fskew.json, fskew_streams.parquet
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from scipy.stats import skew, spearmanr

from ai_trader.research.intake3 import common as C

COMM = ["CL", "BRN", "RB", "HO", "NG", "GC", "SI", "HG", "PL", "PA", "ZC", "ZS", "ZL", "ZM", "ZW", "CC", "KC", "SB", "CT", "LE", "HE", "GF"]
FIN = ["6A", "6B", "6C", "6E", "6J", "6M", "6N", "6S", "DX", "ZT", "ZF", "ZN", "ZB", "UB", "ES", "NQ", "EMD", "RTY", "NIY",
       "FESX9", "FDAX9", "LFT9", "HSI", "YAP4", "SXF"]
CLASS = {**dict.fromkeys(["CL", "BRN", "RB", "HO", "NG"], "OilGas"), **dict.fromkeys(["GC", "SI", "HG", "PL", "PA"], "Metals")}
COT_TK = {"CL": "CL=F", "BRN": "BZ=F", "NG": "NG=F", "GC": "GC=F", "SI": "SI=F", "HG": "HG=F", "PL": "PL=F", "ZC": "ZC=F", "ZS": "ZS=F",
          "ZW": "ZW=F", "KC": "KC=F", "SB": "SB=F", "LE": "LE=F"}
IS0, IS_END, HO0, HO_END = "2005-01-01", "2026-06-30", "2026-07-01", "2026-12-22"
SUB = {"2001-2004": ("2001-01-01", "2004-12-31"), "2005-2009": ("2005-01-01", "2009-12-31"), "2010-2014": ("2010-01-01", "2014-12-31"),
       "2015-2019": ("2015-01-01", "2019-12-31"), "2020-2026H1": ("2020-01-01", "2026-06-30")}


def panel(codes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(daily log returns, per-side cost per unit notional) for the codes, roll-cleaned (roll_frame 'cal')."""
    from ai_trader.research.trendsr import data as D

    R, K = {}, {}
    for code in codes:
        f = D.roll_frame(code, mode="cal")
        if f is None or len(f) < 300:
            continue
        tk, cls, tier, ccy, mult, tick, months, anchor = D.UNIVERSE[code]
        R[code] = np.log1p(f["r_cc"].astype(float))
        px = f["close"].astype(float)
        K[code] = (tick * mult + D.COMMISSION_SIDE) / (px * mult)
    return pd.DataFrame(R).sort_index(), pd.DataFrame(K).sort_index()


def month_ends(idx: pd.DatetimeIndex) -> list[pd.Timestamp]:
    s = pd.Series(idx, index=idx)
    return list(s.groupby([idx.year, idx.month]).max())


def signals(R: pd.DataFrame) -> dict[pd.Timestamp, pd.DataFrame]:
    """At each month end: eligible markets with SKEW (252 rows, >= 200 finite) and sigma60."""
    out = {}
    for t in month_ends(R.index):
        w = R.loc[:t].tail(252)
        n = w.notna().sum()
        el = n[n >= 200].index
        if len(el) == 0:
            continue
        sk = pd.Series({c: float(skew(w[c].dropna().to_numpy(), bias=False)) for c in el})
        s60 = w[el].tail(60).std()
        out[t] = pd.DataFrame({"skew": sk, "sig60": s60}).dropna()
    return out


def weights(sig: pd.DataFrame, rank: pd.Series | None = None, min_el: int = 12) -> pd.Series | None:
    if len(sig) < min_el:
        return None
    r = rank if rank is not None else sig["skew"]
    n_leg = len(sig) // 3
    if n_leg < 3:
        return None
    o = r.sort_values(kind="stable")
    lo, hi = o.index[:n_leg], o.index[-n_leg:]
    iv = 1.0 / sig["sig60"].replace(0, np.nan)
    w = pd.Series(0.0, index=sig.index)
    w[lo] = iv[lo] / iv[lo].sum()
    w[hi] = -iv[hi] / iv[hi].sum()
    return w


def book(R: pd.DataFrame, K: pd.DataFrame, sigs: dict, rng: np.random.Generator | None = None, drop: set | None = None) -> pd.DataFrame:
    """Daily gross / cost / net (log) of the monthly-rebalanced book; rng -> random ranks (placebo); drop -> excluded codes."""
    ts = sorted(sigs)
    gross = pd.Series(0.0, index=R.index)
    cost = pd.Series(0.0, index=R.index)
    held = pd.Series(0.0, index=R.index)
    w_old = pd.Series(dtype=float)
    Rf = R.fillna(0.0)
    Kf = K.reindex(R.index).ffill()
    for i, t in enumerate(ts):
        sig = sigs[t]
        if drop:
            sig = sig.drop(index=[c for c in sig.index if c in drop])
        rank = pd.Series(rng.permutation(len(sig)), index=sig.index, dtype=float) if rng is not None else None
        w = weights(sig, rank)
        nxt = ts[i + 1] if i + 1 < len(ts) else R.index[-1] + pd.Timedelta(days=1)
        days = R.index[(R.index > t) & (R.index <= nxt)]
        if w is None:
            w = pd.Series(dtype=float)
        if len(days) == 0:
            continue
        allc = w.index.union(w_old.index)
        dw = (w.reindex(allc).fillna(0.0) - w_old.reindex(allc).fillna(0.0)).abs()
        if len(allc):
            kc = Kf.reindex(columns=allc).loc[:days[0]].iloc[-1].fillna(0.0)
            cost.loc[days[0]] = float((dw * kc).sum())
        if len(w):
            pr = Rf.loc[days, w.index]
            gross.loc[days] = np.log1p((np.expm1(pr) * w.to_numpy()).sum(axis=1)).to_numpy()
            held.loc[days] = 1.0
        w_old = w
    df = pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "held": held})
    first = df.index[df.held > 0][0] if (df.held > 0).any() else df.index[0]
    return df.loc[first:]


def seg(x: pd.Series, lo, hi) -> dict:
    v = x.loc[lo:hi].to_numpy(float)
    r = C.nw_mean(v, 10)
    sd = v.std(ddof=1) if len(v) > 2 else np.nan
    r.update(sharpe=float(v.mean() / sd * math.sqrt(252)) if sd and sd > 0 else np.nan, ann=float(v.mean() * 252))
    return r


def payer(R: pd.DataFrame, sigs: dict) -> dict:
    cot = pd.read_parquet(C.ROOT / "data" / "research" / "cotx" / "panel.parquet", columns=["release", "ticker", "S_noi", "H_noi"])
    out = []
    for t, sig in sigs.items():
        if t < pd.Timestamp("2006-07-01"):
            continue
        rows = []
        for code, tk in COT_TK.items():
            if code not in sig.index:
                continue
            c = cot[(cot.ticker == tk) & (cot.release <= t)]
            if not len(c):
                continue
            last = c.sort_values("release").iloc[-1]
            rows.append((sig.loc[code, "skew"], last.S_noi, last.H_noi))
        if len(rows) >= 8:
            a = np.array(rows, float)
            out.append({"t": t, "rho_S": float(spearmanr(a[:, 0], a[:, 1]).statistic), "rho_H": float(spearmanr(a[:, 0], a[:, 2]).statistic), "n": len(rows)})
    df = pd.DataFrame(out).set_index("t")
    res = {}
    for nm, (lo, hi) in (("IS", ("2006-07-01", IS_END)), ("HO", (HO0, HO_END))):
        d = df.loc[lo:hi]
        res[nm] = {"rho_S": C.nw_mean(d.rho_S.to_numpy(), 3), "rho_H": C.nw_mean(d.rho_H.to_numpy(), 3), "months": int(len(d)),
                   "n_markets_mean": float(d.n.mean()) if len(d) else None}
    return res


def run() -> dict:
    res = {}
    streams = {}
    rng = np.random.default_rng(C.SEED)
    for name, codes in (("FSKEW", COMM), ("FSKEW-FIN", FIN)):
        R, K = panel(codes)
        sigs = signals(R)
        b = book(R, K, sigs)
        streams[name] = b.net
        streams[name + "|gross"] = b.gross
        r = {"codes": list(R.columns), "n_months": len(sigs), "first": str(b.index[0].date()),
             "IS": {"net": seg(b.net, IS0, IS_END), "gross": seg(b.gross, IS0, IS_END), "cost_ann": float(b.cost.loc[IS0:IS_END].mean() * 252)},
             "HO": {"net": seg(b.net, HO0, HO_END), "gross": seg(b.gross, HO0, HO_END)},
             "sub": {k: seg(b.net, lo, hi) for k, (lo, hi) in SUB.items()}}
        g, c = b.gross.loc[IS0:IS_END].mean(), b.cost.loc[IS0:IS_END].mean()
        r["kstar"] = float(g / c) if c > 0 and g > 0 else 0.0
        r["mean_eligible"] = float(np.mean([len(s) for s in sigs.values()]))
        if name == "FSKEW":
            pl_ = []
            for _ in range(500):
                bp = book(R, K, sigs, rng=rng)
                pl_.append(seg(bp.net, IS0, IS_END)["sharpe"])
            pl_ = np.array(pl_)
            r["placebo"] = {"obs": r["IS"]["net"]["sharpe"], "mean": float(np.nanmean(pl_)), "p95": float(np.nanpercentile(pl_, 95)),
                            "rank_p": float((pl_ >= r["IS"]["net"]["sharpe"]).mean())}
            r["loco"] = {}
            for cls in ("OilGas", "Metals", "Ags"):
                drop = {k for k in COMM if CLASS.get(k, "Ags") == cls}
                bl = book(R, K, sigs, drop=drop)
                r["loco"][cls] = {"IS": seg(bl.net, IS0, IS_END), "HO": seg(bl.net, HO0, HO_END)}
            r["payer"] = payer(R, sigs)
        res[name] = r
    pd.DataFrame(streams).to_parquet(C.out("fskew_streams.parquet"))
    C.out("fskew.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print("done", list(r), flush=True)
