"""WKMMX (1): cross-asset fair value on weekend TradFi perps (H-WKMMX-1..6; definitions frozen in WKMMX.yaml).

    uv run python -m ai_trader.research.wkmmx_fv build    -> data/research/wkmmx/fv_pred.parquet, fv_desc.parquet, fv_xcorr.parquet
    uv run python -m ai_trader.research.wkmmx_fv granger  -> fv_granger.parquet (Granger, ECM speeds, GG shares)
    uv run python -m ai_trader.research.wkmmx_fv books    -> fv_ins.parquet, fv_sel.json, fv_rep.parquet, fv_fills.parquet
    uv run python -m ai_trader.research.wkmmx_fv hy       -> fv_hy.parquet (Hayashi-Yoshida lead-lag on tick pairs)

Point-in-time: beta from the previous <= 4 weekends; o_t, l_t use minutes t-59..t; quotes for t+1 use features at t.
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import date

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmf_ticks as wt
from ai_trader.research import wkmmx_common as xc
from ai_trader.research import wkmmx_sim as xs

OUT = xc.OUT
ROLL = 60
H_AHEAD = (1, 5, 15)
CLIP = 4.0
BETA_STEP = 15
LINKS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "crypto": [("COINUSDT", ("BTCUSDT",)), ("MSTRUSDT", ("BTCUSDT",)), ("IBITUSDT", ("BTCUSDT",)), ("HOODUSDT", ("BTCUSDT",)),
               ("MARAUSDT", ("BTCUSDT",)), ("BMNRUSDT", ("ETHUSDT",)), ("CONLUSDT", ("COINUSDT",))],
    "etf": [("SOXLUSDT", ("SOXXUSDT",)), ("SOXSUSDT", ("SOXXUSDT",)),
            ("SOXXUSDT", ("NVDAUSDT", "AVGOUSDT", "MUUSDT", "TSMUSDT")), ("NVDLUSDT", ("NVDAUSDT",)), ("MUUUSDT", ("MUUSDT",)),
            ("MSFUUSDT", ("MSFTUSDT",)),
            ("QQQUSDT", ("AAPLUSDT", "MSFTUSDT", "NVDAUSDT", "AMZNUSDT", "METAUSDT", "GOOGLUSDT", "AVGOUSDT", "TSLAUSDT")),
            ("TQQQUSDT", ("QQQUSDT",)), ("SQQQUSDT", ("QQQUSDT",)), ("EWYUSDT", ("SKHYNIXUSDT", "SAMSUNGUSDT"))],
    "metals_oil": [("XAUUSDT", ("XAUTUSDT", "PAXGUSDT")), ("XAUTUSDT", ("XAUUSDT",)), ("PAXGUSDT", ("XAUUSDT",)),
                   ("XAGUSDT", ("XAUUSDT",)), ("CLUSDT", ("BZUSDT",)), ("BZUSDT", ("CLUSDT",))],
}
GROUP_OF = {a: g for g, ls in LINKS.items() for a, _ in ls}
LEADERS_OF = {a: L for ls in LINKS.values() for a, L in ls}
ALL_SYMS = sorted({a for ls in LINKS.values() for a, _ in ls} | {x for ls in LINKS.values() for _, L in ls for x in L})
HY_PAIRS = (("XAUUSDT", "XAUTUSDT"), ("XAUUSDT", "PAXGUSDT"), ("CLUSDT", "BZUSDT"), ("QQQUSDT", "TQQQUSDT"),
            ("EWYUSDT", "SKHYNIXUSDT"), ("EWYUSDT", "SAMSUNGUSDT"), ("COINUSDT", "MSTRUSDT"), ("COINUSDT", "HOODUSDT"),
            ("QQQUSDT", "NVDAUSDT"))
HY_LAGS_S = (-120, -60, -30, -15, -10, -5, -2, -1, 0, 1, 2, 5, 10, 15, 30, 60, 120)
VARIANTS = ("DF", "DS", "DL")


def label(a: str, L: tuple[str, ...]) -> str:
    return f"{a.replace('USDT', '')}<-{'+'.join(x.replace('USDT', '') for x in L)}"


# ---------------------------------------------------------------- features

def trailing_mean(x: np.ndarray, w: int = ROLL) -> np.ndarray:
    """Mean of x[t-w+1..t] (NaN for t < w-1)."""
    c = np.r_[0.0, np.cumsum(x)]
    out = np.full(len(x), np.nan)
    if len(x) >= w:
        out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def beta_for(fri: date, a: str, L: tuple[str, ...], hist: dict, frs: list[date]) -> np.ndarray | None:
    """OLS of the target 15 min W_q log returns on the leaders' over the previous <= 4 weekends with all legs."""
    prev = [f for f in frs if f < fri and all(s in hist.get(f, {}) for s in (a, *L))][-4:]
    if len(prev) < 2:
        return None
    ys, xs_ = [], []
    for f in prev:
        h = hist[f]
        ys.append(np.diff(np.log(h[a][::BETA_STEP])))
        xs_.append(np.column_stack([np.diff(np.log(h[s][::BETA_STEP])) for s in L]))
    y = np.concatenate(ys)
    X = np.vstack(xs_)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if ok.sum() < 30:
        return None
    Xc = np.column_stack([np.ones(ok.sum()), X[ok]])
    b, *_ = np.linalg.lstsq(Xc, y[ok], rcond=None)
    return b[1:]


def link_features(a_close: np.ndarray, l_closes: list[np.ndarray], beta: np.ndarray) -> dict[str, np.ndarray]:
    xa = np.log(a_close)
    xl = np.sum([b * np.log(c) for b, c in zip(beta, l_closes, strict=True)], axis=0)
    o = xa - trailing_mean(xa)
    lt = xl - trailing_mean(xl)
    return {"xa": xa, "xl": xl, "o": o, "l": lt, "e": o - lt}


def load_hist(c: dict) -> dict:
    return {fri: xc.closes(fri, ALL_SYMS) for fri in c["frs"]}


def build(c: dict) -> None:
    """Predictive rows (every W_q minute t >= 59 with t + 15 inside W_q) and descriptive lead-lag statistics."""
    from statsmodels.tsa.stattools import adfuller, kpss
    hist = load_hist(c)
    rows, desc, xcr = [], [], []
    for fri in c["frs"]:
        h = hist[fri]
        seg = ws.segment(fri)
        for grp, ls in LINKS.items():
            for a, L in ls:
                if a not in h or not all(s in h for s in L):
                    continue
                sig = c["sig"].get((a, fri), np.nan)
                if not np.isfinite(sig) or sig <= 0:
                    continue
                beta = beta_for(fri, a, L, hist, c["frs"])
                if beta is None:
                    continue
                f = link_features(h[a], [h[s] for s in L], beta)
                T = len(f["xa"])
                t = np.arange(ROLL - 1, T - max(H_AHEAD))
                d = {"fri": fri, "segment": seg, "group": grp, "link": label(a, L), "target": a, "t": t.astype("int16"),
                     "l": (f["l"][t] / sig).astype("float32"), "o": (f["o"][t] / sig).astype("float32")}
                for hh in H_AHEAD:
                    d[f"y{hh}"] = ((f["xa"][t + hh] - f["xa"][t]) / sig).astype("float32")
                d["yl15"] = ((f["xl"][t + 15] - f["xl"][t]) / sig).astype("float32")
                rows.append(pd.DataFrame(d))
                ra = np.diff(f["xa"])
                rl = np.diff(f["xl"])
                for k in range(-10, 11):
                    if k >= 0:
                        x1, x2 = ra[k:], rl[:len(rl) - k]
                    else:
                        x1, x2 = ra[:k], rl[-k:]
                    xcr.append({"fri": fri, "segment": seg, "group": grp, "link": label(a, L), "k": k,
                                "sxy": float(np.dot(x1, x2)), "sxx": float(np.dot(x1, x1)), "syy": float(np.dot(x2, x2)),
                                "n": len(x1)})
                s5 = (f["xa"] - f["xl"])[::5]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        adf_p = float(adfuller(s5, regression="c", autolag="AIC")[1])
                    except Exception:  # noqa: BLE001
                        adf_p = np.nan
                    try:
                        kpss_p = float(kpss(s5, regression="c", nlags="auto")[1])
                    except Exception:  # noqa: BLE001
                        kpss_p = np.nan
                desc.append({"fri": fri, "segment": seg, "group": grp, "link": label(a, L), "target": a,
                             "beta": json.dumps([round(float(x), 4) for x in beta]), "beta_sum": float(np.sum(beta)),
                             "active_a": float(np.mean(ra != 0)), "active_l": float(np.mean(rl != 0)), "sig_a": sig,
                             "adf_p": adf_p, "kpss_p": kpss_p,
                             "spread_range_sig": float((np.nanmax(f["e"]) - np.nanmin(f["e"])) / sig)})
        print(fri, flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(OUT / "fv_pred.parquet", index=False)
    u = ws.universe().set_index("symbol")
    dd = pd.DataFrame(desc)
    dd["aclass"] = dd.target.map(u.aclass)
    dd.to_parquet(OUT / "fv_desc.parquet", index=False)
    pd.DataFrame(xcr).to_parquet(OUT / "fv_xcorr.parquet", index=False)


def granger_ecm(c: dict) -> pd.DataFrame:
    """Per link and segment: Granger (5 lags, weekend-clustered) both ways and ECM adjustment speeds / GG shares.
    1 m returns in sigma_A units; e_{t-1} is the trailing-mean ECM deviation (point-in-time)."""
    hist = load_hist(c)
    acc: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for fri in c["frs"]:
        h = hist[fri]
        for ls in LINKS.values():
            for a, L in ls:
                if a not in h or not all(s in h for s in L):
                    continue
                sig = c["sig"].get((a, fri), np.nan)
                beta = beta_for(fri, a, L, hist, c["frs"]) if np.isfinite(sig) and sig > 0 else None
                if beta is None:
                    continue
                f = link_features(h[a], [h[s] for s in L], beta)
                ra = np.r_[np.nan, np.diff(f["xa"])] / sig
                rl = np.r_[np.nan, np.diff(f["xl"])] / sig
                d = {"fri": str(fri), "ra": ra, "rl": rl, "e1": np.r_[np.nan, f["e"][:-1]] / sig}
                for k in range(1, 6):
                    d[f"ra{k}"] = np.r_[np.full(k, np.nan), ra[:-k]]
                    d[f"rl{k}"] = np.r_[np.full(k, np.nan), rl[:-k]]
                acc.setdefault((label(a, L), ws.segment(fri)), []).append(pd.DataFrame(d).iloc[ROLL + 5:])
    out = []
    lags_a = [f"ra{k}" for k in range(1, 6)]
    lags_l = [f"rl{k}" for k in range(1, 6)]
    for (lk, seg), parts in acc.items():
        df = pd.concat(parts, ignore_index=True).dropna()
        if df.fri.nunique() < 3:
            continue
        res = {"link": lk, "segment": seg, "weekends": int(df.fri.nunique()), "n": len(df)}
        for dep, other, own in (("ra", lags_l, lags_a), ("rl", lags_a, lags_l)):
            r = xc.cl_ols(df[dep].values, df[own + other].values, df.fri.values)
            k0 = 1 + len(own)
            b = np.array(r["coef"][k0:])
            se = np.array(r["se"][k0:])
            res[f"granger_{dep}_sum"] = float(b.sum())
            res[f"granger_{dep}_lag1"] = float(b[0])
            res[f"granger_{dep}_lag1_t"] = float(b[0] / se[0]) if np.isfinite(se[0]) and se[0] > 0 else np.nan
        ra = xc.cl_ols(df.ra.values, df[["e1", *lags_a, *lags_l]].values, df.fri.values)
        rl = xc.cl_ols(df.rl.values, df[["e1", *lags_a, *lags_l]].values, df.fri.values)
        aa, al = ra["coef"][1], rl["coef"][1]
        res.update({"alpha_A": aa, "alpha_A_t": ra["t"][1], "alpha_L": al, "alpha_L_t": rl["t"][1],
                    "gg_share_A": float(al / (al - aa)) if np.isfinite(al - aa) and (al - aa) != 0 else np.nan})
        out.append(res)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- books (b)

def shifts_for(fri: date, sub, hist_fri: dict, hist: dict, c: dict) -> dict[str, np.ndarray]:
    T, N = sub.C.shape
    E = np.full((T, N), np.nan)
    Lm = np.full((T, N), np.nan)
    for j, a in enumerate(sub.syms):
        L = LEADERS_OF[a]
        beta = beta_for(fri, a, L, hist, c["frs"])
        if beta is None or not all(s in hist_fri for s in L):
            continue
        f = link_features(sub.C[:, j], [hist_fri[s] for s in L], beta)
        E[:, j] = f["e"]
        Lm[:, j] = f["l"]
    cap = CLIP * sub.sig
    return {"DF": np.clip(-E, -cap, cap), "DS": np.clip(-0.5 * E, -cap, cap), "DL": np.clip(Lm, -cap, cap)}


def run_books(c: dict, frs: list[date], variants=VARIANTS, keep_fills: bool = True):
    hist = load_hist(c)
    rows, fl = [], []
    for fri in frs:
        bk = xc.book(c, fri)
        if bk is None:
            continue
        h = hist[fri]
        targets = [s for s in bk.syms if s in LEADERS_OF and all(x in h for x in LEADERS_OF[s])
                   and beta_for(fri, s, LEADERS_OF[s], hist, c["frs"]) is not None]
        sub = xs.sub_book(bk, targets)
        if sub is None:
            continue
        kb, ka = xc.d_k(c, sub.aclass)
        sh = shifts_for(fri, sub, h, hist, c)
        for name in ("D", *variants):
            r = xs.simulate_center(sub, kb, ka, None if name == "D" else sh[name])
            rr = xs.rows(sub, r, fri, name)
            for o in rr:
                o["group"] = GROUP_OF[o["symbol"]]
            rows += rr
            if keep_fills:
                ff = xs.fills(sub, r, fri, name)
                if len(ff):
                    ff["group"] = ff.symbol.map(GROUP_OF)
                    fl.append(ff)
        print(fri, len(targets), flush=True)
    return pd.DataFrame(rows), (pd.concat(fl, ignore_index=True) if fl else pd.DataFrame())


def books(c: dict) -> dict:
    ins, _ = run_books(c, c["ins"], keep_fills=False)
    ins.to_parquet(OUT / "fv_ins.parquet", index=False)
    sc = ins.groupby("strat").net.mean()
    chosen = max(VARIANTS, key=lambda v: sc.get(v, -np.inf))
    sel = {"scores": {k: float(v) for k, v in sc.items()}, "chosen": chosen, "trials": len(VARIANTS)}
    (OUT / "fv_sel.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    rep, fl = run_books(c, c["frs"])
    rep.to_parquet(OUT / "fv_rep.parquet", index=False)
    fl.to_parquet(OUT / "fv_fills.parquet", index=False)
    return sel


# ---------------------------------------------------------------- Hayashi-Yoshida (descriptive)

def _ticks_last(sym: str, fri: date) -> tuple[np.ndarray, np.ndarray] | None:
    f = wt.TICKS / sym / f"{fri.isoformat()}.parquet"
    if not f.is_file():
        return None
    tk = pd.read_parquet(f, columns=["ts_us", "price"])
    tt = ws.weekend_times(fri, "us_stock")
    lo, hi = tt["ws"].value // 1000, tt["te"].value // 1000
    tk = tk[(tk.ts_us >= lo) & (tk.ts_us < hi)]
    if len(tk) < 100:
        return None
    g = tk.groupby("ts_us").price.last()
    x = np.log(g.values)
    ch = np.r_[True, np.diff(x) != 0]          # price changes only (HY is invariant to zero returns)
    return g.index.values[ch].astype(np.int64), x[ch]


def hy_corr(ta: np.ndarray, xa: np.ndarray, tb: np.ndarray, xb: np.ndarray) -> float:
    """Hayashi-Yoshida correlation of two asynchronously observed log-price paths (sorted times, same units).
    cov = sum_i sum_j r_i r_j 1{(ta[i-1], ta[i]] overlaps (tb[j-1], tb[j]]}."""
    ra = np.diff(xa)
    rb = np.diff(xb)
    if len(ra) < 10 or len(rb) < 10:
        return np.nan
    a0, a1 = ta[:-1], ta[1:]
    cb = np.r_[0.0, np.cumsum(rb)]                 # cb[j] = xb[j] - xb[0]
    jlo = np.searchsorted(tb, a0, side="right")    # first j with tb[j] > a0
    jhi = np.searchsorted(tb, a1, side="left")     # last j with tb[j-1] < a1
    jlo = np.clip(jlo, 1, len(tb) - 1)
    jhi = np.clip(jhi, 0, len(tb) - 1)
    s = np.where(jhi >= jlo, cb[jhi] - cb[jlo - 1], 0.0)
    cov = float(np.dot(ra, s))
    return cov / np.sqrt(float(np.dot(ra, ra)) * float(np.dot(rb, rb)))


def hy(c: dict, per_pair: int = 12) -> pd.DataFrame:
    out = []
    for a, b in HY_PAIRS:
        frs = [f for f in c["frs"] if (wt.TICKS / a / f"{f}.parquet").is_file() and (wt.TICKS / b / f"{f}.parquet").is_file()]
        if len(frs) > per_pair:
            frs = [frs[i] for i in np.unique(np.linspace(0, len(frs) - 1, per_pair).round().astype(int))]
        for fri in frs:
            A = _ticks_last(a, fri)
            B = _ticks_last(b, fri)
            if A is None or B is None:
                continue
            for lag in HY_LAGS_S:
                # lag > 0 shifts the B clock later: corr(A now, B lag seconds earlier); a peak at lag > 0 means B leads A
                out.append({"pair": f"{a.replace('USDT', '')}~{b.replace('USDT', '')}", "fri": fri, "segment": ws.segment(fri),
                            "lag_s": lag, "hy": hy_corr(A[0], A[1], B[0] + lag * 1_000_000, B[1]),
                            "n_a": len(A[0]), "n_b": len(B[0])})
            print(a, b, fri, flush=True)
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "granger", "books", "hy"])
    a = ap.parse_args(argv)
    c = xc.ctx()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "build":
        build(c)
    elif a.cmd == "granger":
        granger_ecm(c).to_parquet(OUT / "fv_granger.parquet", index=False)
    elif a.cmd == "books":
        print(json.dumps(books(c), indent=1))
    else:
        hy(c).to_parquet(OUT / "fv_hy.parquet", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())