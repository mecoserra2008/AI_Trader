"""XSX IC tests: H-XSX-3 (within-group IC, DerSimonian-Laird across sectors / clusters), H-XSX-4 (group vs within-group
momentum, Fama-MacBeth), H-XSX-5 (XS-RSI on relative prices within clusters and on fixed pairs).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsx_ic run [--tag _t4]   -> data/research/xsx/ic<tag>.json

Daily decisions at 00:00 UTC (the 1d bars of the XSX grid). Forward log returns from the 1h closes (delisted perps keep
their last price). Segment by decision day; an IS observation whose label window crosses 2026-07-01 is dropped (purge).
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy import stats

from ai_trader.research import shmm_stats as St
from ai_trader.research import xsx_data as D
from ai_trader.research import xsx_features as F

DEF_VS30, DEF_RES14, DEF_RSI14, DEF_RAW30 = (1, 4, 0), (2, 3, 0), (3, 3, 0), (0, 4, 0)
PAIRS = (("BTCUSDT", "ETHUSDT"), ("ETHUSDT", "SOLUSDT"), ("SOLUSDT", "AVAXUSDT"))


# ------------------------------------------------------------------ helpers


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return np.nan
    ra, rb = stats.rankdata(a), stats.rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def centred_rank(x: np.ndarray) -> np.ndarray:
    n = len(x)
    if n < 2:
        return np.zeros(n)
    return (stats.rankdata(x, method="ordinal") - 1) / (n - 1) - 0.5


def dersimonian_laird(y: np.ndarray, se: np.ndarray) -> dict:
    ok = np.isfinite(y) & np.isfinite(se) & (se > 0)
    y, v = y[ok], se[ok] ** 2
    k = len(y)
    if k < 2:
        return {"k": int(k), "pooled": float(y[0]) if k else np.nan, "se": np.nan, "p": np.nan, "Q": np.nan, "I2": np.nan, "tau2": np.nan}
    w = 1 / v
    yw = (w * y).sum() / w.sum()
    Q = float((w * (y - yw) ** 2).sum())
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
    ws = 1 / (v + tau2)
    pooled = float((ws * y).sum() / ws.sum())
    se_p = float(math.sqrt(1 / ws.sum()))
    z = pooled / se_p
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return {"k": int(k), "pooled": pooled, "se": se_p, "z": float(z), "p": float(2 * stats.norm.sf(abs(z))),
            "p_gt": float(stats.norm.sf(z)), "p_lt": float(stats.norm.cdf(z)), "Q": Q, "I2": float(I2), "tau2": float(tau2)}


def ols(y: np.ndarray, X: np.ndarray) -> np.ndarray | None:
    if len(y) <= X.shape[1] or np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fm_summary(slopes: list[np.ndarray], dates: list[int], seg: np.ndarray, lag: int, names: list[str]) -> dict:
    """Fama-MacBeth means with NW(lag) SEs per segment; slopes aligned with decision-day indices `dates`."""
    out = {}
    S = np.array(slopes) if slopes else np.zeros((0, len(names)))
    dd = np.array(dates, dtype=int)
    for sname, sv in (("llm_in_sample", 0), ("clean_holdout", 1)):
        m = seg[dd] == sv if len(dd) else np.zeros(0, bool)
        out[sname] = {nm: {**St.nw_mean(S[m, i], lag), "p2": two_sided(St.nw_mean(S[m, i], lag))} for i, nm in enumerate(names)}
        out[sname]["n_dates"] = int(m.sum())
    return out


def two_sided(r: dict) -> float:
    if not np.isfinite(r.get("t", np.nan)):
        return np.nan
    return float(2 * stats.t.sf(abs(r["t"]), max(r["n"] - 1, 1)))


def driscoll_kraay(y: np.ndarray, X: np.ndarray, t: np.ndarray, lag: int) -> dict:
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    ut = np.unique(t)
    S = np.zeros((len(ut), X.shape[1]))
    pos = np.searchsorted(ut, t)
    np.add.at(S, pos, X * e[:, None])
    T = len(ut)
    Om = S.T @ S
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        G = S[k:].T @ S[:-k]
        Om += w * (G + G.T)
    XtX = np.linalg.inv(X.T @ X)
    V = XtX @ Om @ XtX
    se = np.sqrt(np.diag(V))
    tt = beta / se
    return {"beta": beta.tolist(), "se": se.tolist(), "t": tt.tolist(), "p2": [float(2 * stats.t.sf(abs(x), max(T - 1, 1))) for x in tt],
            "p_gt": [float(stats.t.sf(x, max(T - 1, 1))) for x in tt], "p_lt": [float(stats.t.cdf(x, max(T - 1, 1))) for x in tt], "T": int(T), "n": len(y)}


# ------------------------------------------------------------------ data


class Ctx:
    def __init__(self, tag: str = "") -> None:
        z = np.load(D.OUT / f"features{tag}.npz")
        self.z = {k: z[k] for k in z.files}
        P = D.load_panel()
        self.syms = [str(s) for s in P["syms"]]
        self.Xf = F.ffill_all(P["X"])
        self.X = P["X"]
        self.sectors = list(P["sector"])
        defs = [tuple(int(v) for v in d) for d in self.z["defs"]]
        self.di = {d: i for i, d in enumerate(defs)}
        self.bars = np.flatnonzero(self.z["is1d"])
        self.t_b = self.z["t_b"]
        self.seg = self.z["seg"]
        self.n_days = len(self.seg)
        fits = json.loads((D.OUT / "clusters.json").read_text(encoding="utf-8"))["fits"]
        self.fits = fits
        self.CL, anchors = F.cluster_labels(fits, len(self.syms))
        self.anchors = anchors

    def sig(self, d: tuple[int, int, int], b: int) -> np.ndarray:
        return self.z["SIG"][self.di[d], b]

    def fwd(self, b: int, toks: np.ndarray, h_days: int) -> np.ndarray:
        j = int(F.hour_of(int(self.t_b[b])))
        j2 = j + 24 * h_days
        if j2 >= self.X.shape[0]:
            return np.full(len(toks), np.nan)
        return self.Xf[j2, toks] - self.Xf[j, toks]

    def usable(self, b: int, h_days: int) -> bool:
        """Label window inside the data and not crossing the cutoff for IS decisions (purge)."""
        t = int(self.t_b[b])
        end = t + h_days * D.DAY_MS
        if end > D.AS_OF:
            return False
        return not (t < D.CUT < end)

    def day(self, b: int) -> int:
        return int(self.z["day_b"][b])

    def month_key(self, b: int) -> int:
        t = int(self.t_b[b]) // 1000
        import datetime as dt

        x = dt.datetime.fromtimestamp(t, dt.UTC)
        return x.year * 100 + x.month

    def cluster_name(self, lab: int, b: int) -> str | None:
        if lab >= 10 ** 7:
            return None
        mi, k = divmod(int(lab), 1000)
        return self.anchors[mi][k]


# ------------------------------------------------------------------ H-XSX-3


def h3(c: Ctx) -> dict:
    rankings = {"vs30": DEF_VS30, "resid14": DEF_RES14, "xsrsi14": DEF_RSI14}
    cells = {}
    for rn, d in rankings.items():
        for h in (1, 7):
            for grouping in ("sector", "cluster"):
                daily: dict[tuple[str, int], list[float]] = {}
                for b in c.bars:
                    if not c.usable(b, h):
                        continue
                    sel = c.z["sel"][b]
                    ok = sel >= 0
                    s = c.sig(d, b)
                    toks = sel[ok]
                    sv = s[ok]
                    y = c.fwd(b, toks, h)
                    good = np.isfinite(sv) & np.isfinite(y)
                    toks, sv, y = toks[good], sv[good], y[good]
                    if grouping == "sector":
                        g = np.array([c.sectors[t] for t in toks], dtype=object)
                    else:
                        labs = c.z["CLU"][b][ok][good]
                        g = np.array([c.cluster_name(int(lb), b) for lb in labs], dtype=object)
                    seg = int(c.seg[c.day(b)])
                    for name in {x for x in g if x is not None}:
                        m = g == name
                        if m.sum() < 4:
                            continue
                        ic = spearman(sv[m], y[m])
                        if np.isfinite(ic):
                            daily.setdefault((name, seg), []).append((c.month_key(b), ic))
                res = {}
                for sname, sv_ in (("llm_in_sample", 0), ("clean_holdout", 1)):
                    eff, se, names, nmon = [], [], [], []
                    for (name, sg), rows in daily.items():
                        if sg != sv_:
                            continue
                        mk = {}
                        for m_, ic in rows:
                            mk.setdefault(m_, []).append(ic)
                        mons = np.array([np.mean(v) for _, v in sorted(mk.items())])
                        if len(mons) < 3:
                            continue
                        r = St.nw_mean(mons, 1)
                        eff.append(r["mean"])
                        se.append(r["se"])
                        names.append(name)
                        nmon.append(len(mons))
                    dl = dersimonian_laird(np.array(eff), np.array(se))
                    dl["groups"] = {n_: {"ic": e_, "se": s_, "months": m_} for n_, e_, s_, m_ in zip(names, eff, se, nmon, strict=True)}
                    res[sname] = dl
                cells[f"{rn}|{h}d|{grouping}"] = res
    keys = list(cells)
    p_is = [cells[k]["llm_in_sample"]["p"] for k in keys]
    adj = St.holm([p if np.isfinite(p) else 1.0 for p in p_is])
    n_pass, n_contra = 0, 0
    for k, a in zip(keys, adj, strict=True):
        ci, ch = cells[k]["llm_in_sample"], cells[k]["clean_holdout"]
        ci["p_holm"] = a
        is_ok = a < 0.05 and np.isfinite(ci["I2"]) and ci["I2"] < 0.5
        sgn = np.sign(ci["pooled"]) if np.isfinite(ci["pooled"]) else 0
        p_ho = ch.get("p_gt") if sgn > 0 else ch.get("p_lt")
        ho_ok = bool(is_ok and np.isfinite(ch.get("pooled", np.nan)) and np.sign(ch["pooled"]) == sgn and p_ho is not None and p_ho < 0.05)
        cells[k]["pass_is"], cells[k]["pass_full"] = bool(is_ok), ho_ok
        n_pass += ho_ok
        n_contra += bool((np.isfinite(ci["I2"]) and ci["I2"] >= 0.75) or (np.isfinite(ci["p"]) and ci["p"] > 0.5))
    verdict = "supports" if n_pass >= 6 else ("contradicts" if n_contra >= 6 else "inconclusive")
    return {"cells": cells, "n_pass_full": int(n_pass), "n_pass_is": int(sum(cells[k]["pass_is"] for k in keys)), "n_contra": int(n_contra), "verdict": verdict}


# ------------------------------------------------------------------ H-XSX-4


def h4(c: Ctx) -> dict:
    out = {}
    for grouping in ("sector", "cluster"):
        slopes, dates = [], []
        for b in c.bars:
            if not c.usable(b, 7):
                continue
            sel = c.z["sel"][b]
            ok = sel >= 0
            toks = sel[ok]
            s = c.sig(DEF_RAW30, b)[ok]
            y = c.fwd(b, toks, 7)
            good = np.isfinite(s) & np.isfinite(y)
            toks, s, y = toks[good], s[good], y[good]
            if len(toks) < 10:
                continue
            if grouping == "sector":
                g = np.array([c.sectors[t] for t in toks], dtype=object)
            else:
                g = c.z["CLU"][b][ok][good].astype(object)
            gm = np.array([s[g == x].mean() for x in g])
            within = s - gm
            zs = []
            for v in (gm, within):
                sd = v.std()
                zs.append((v - v.mean()) / sd if sd > 0 else None)
            if zs[0] is None or zs[1] is None:
                continue
            beta = ols(y, np.c_[np.ones(len(y)), zs[0], zs[1]])
            if beta is None:
                continue
            slopes.append(beta[1:])
            dates.append(c.day(b))
        out[grouping] = fm_summary(slopes, dates, c.seg, 7, ["group", "within"])
    tests = [(g, comp) for g in ("sector", "cluster") for comp in ("group", "within")]
    p = [out[g]["llm_in_sample"][comp]["p2"] for g, comp in tests]
    adj = St.holm([x if np.isfinite(x) else 1.0 for x in p])
    for (g, comp), a in zip(tests, adj, strict=True):
        out[g]["llm_in_sample"][comp]["p_holm"] = a
    sup, contra = False, True
    for g in ("sector", "cluster"):
        ri, rh = out[g]["llm_in_sample"], out[g]["clean_holdout"]
        is_ok = all(ri[c_]["mean"] > 0 and ri[c_]["p_holm"] < 0.05 for c_ in ("group", "within"))
        ho_ok = all(rh[c_]["mean"] > 0 and rh[c_]["p_gt"] < 0.05 for c_ in ("group", "within"))
        out[g]["pass_is"], out[g]["pass_full"] = bool(is_ok), bool(is_ok and ho_ok)
        sup |= is_ok and ho_ok
        contra &= all(ri[c_]["mean"] < 0 or ri[c_]["p2"] > 0.5 for c_ in ("group", "within"))
    out["verdict"] = "supports" if sup else ("contradicts" if contra else "inconclusive")
    return out


# ------------------------------------------------------------------ H-XSX-5


def h5_clusters(c: Ctx, h: int) -> dict:
    sl_a, sl_b, da, db = [], [], [], []
    n_names = []
    for b in c.bars:
        if not c.usable(b, h):
            continue
        sel = c.z["sel"][b]
        ok = sel >= 0
        toks = sel[ok]
        rsi = c.sig(DEF_RSI14, b)[ok]
        rr = c.z["RR"][b][ok]
        labs = c.z["CLU"][b][ok]
        good = np.isfinite(rsi) & np.isfinite(rr) & (labs < 10 ** 7)
        toks, rsi, rr, labs = toks[good], rsi[good], rr[good], labs[good]
        u, cnt = np.unique(labs, return_counts=True)
        keep = np.isin(labs, u[cnt >= 3])
        toks, rsi, rr, labs = toks[keep], rsi[keep], rr[keep], labs[keep]
        if len(toks) < 5:
            continue
        mi = int(c.z["month_of_b"][b])
        fwd_all = c.fwd(b, np.arange(len(c.syms)), h)
        y = np.empty(len(toks))
        r_rank = np.empty(len(toks))
        q_rank = np.empty(len(toks))
        for lb in np.unique(labs):
            m = labs == lb
            mem = np.flatnonzero(c.CL[mi] == lb)
            fm = fwd_all[mem]
            idx = np.nanmean(fm) if np.isfinite(fm).any() else np.nan
            y[m] = fwd_all[toks[m]] - idx
            r_rank[m] = centred_rank(rsi[m])
            q_rank[m] = centred_rank(rr[m])
        hi, lo = np.quantile(rsi, 0.9), np.quantile(rsi, 0.1)
        e = np.where(rsi >= hi, 1.0, np.where(rsi <= lo, -1.0, 0.0))
        fin = np.isfinite(y)
        if fin.sum() < 5:
            continue
        n_names.append(int(fin.sum()))
        X1 = np.c_[np.ones(fin.sum()), r_rank[fin], q_rank[fin]]
        bA = ols(y[fin], X1)
        if bA is not None:
            sl_a.append(bA[1:])
            da.append(c.day(b))
        X2 = np.c_[np.ones(fin.sum()), e[fin], q_rank[fin]]
        bB = ols(y[fin], X2)
        if bB is not None:
            sl_b.append(bB[1:])
            db.append(c.day(b))
    return {"rank": fm_summary(sl_a, da, c.seg, h, ["xsrsi_rank", "rr_rank"]), "extremes": fm_summary(sl_b, db, c.seg, h, ["extremes", "rr_rank"]),
            "median_names": float(np.median(n_names)) if n_names else 0.0}


def pair_rows(c: Ctx, h: int) -> dict:
    rows = {"y": [], "rsi": [], "rr": [], "e": [], "t": [], "seg": []}
    for a, bb in PAIRS:
        ia, ib = c.syms.index(a), c.syms.index(bb)
        for b in c.bars:
            if not c.usable(b, h):
                continue
            j = int(F.hour_of(int(c.t_b[b])))
            pts = j - 24 * np.arange(14, -1, -1)
            lr = c.X[pts, ia] - c.X[pts, ib]
            inc = np.diff(lr)
            if not np.isfinite(inc).all():
                continue
            up, dn = np.maximum(inc, 0).sum(), np.maximum(-inc, 0).sum()
            rsi = 100 * up / (up + dn) if up + dn > 0 else 50.0
            y = (c.Xf[j + 24 * h, ia] - c.Xf[j + 24 * h, ib]) - (c.Xf[j, ia] - c.Xf[j, ib])
            if not np.isfinite(y):
                continue
            rows["y"].append(y)
            rows["rsi"].append((rsi - 50) / 100)
            rows["rr"].append(lr[-1] - lr[0])
            rows["e"].append(1.0 if rsi >= 70 else (-1.0 if rsi <= 30 else 0.0))
            rows["t"].append(c.day(b))
            rows["seg"].append(int(c.seg[c.day(b)]))
    return {k: np.array(v) for k, v in rows.items()}


def h5_pairs(c: Ctx, h: int) -> dict:
    r = pair_rows(c, h)
    out = {}
    for sname, sv in (("llm_in_sample", 0), ("clean_holdout", 1)):
        m = r["seg"] == sv
        res = {"n": int(m.sum())}
        if m.sum() > 20:
            XA = np.c_[np.ones(m.sum()), r["rsi"][m], r["rr"][m]]
            XB = np.c_[np.ones(m.sum()), r["e"][m], r["rr"][m]]
            res["rank"] = driscoll_kraay(r["y"][m], XA, r["t"][m], h)
            res["extremes"] = driscoll_kraay(r["y"][m], XB, r["t"][m], h)
            res["share_extreme"] = float((r["e"][m] != 0).mean())
        out[sname] = res
    return out


def h5(c: Ctx) -> dict:
    out = {"clusters": {}, "pairs": {}}
    tests = []
    for h in (1, 3):
        cl = h5_clusters(c, h)
        pr = h5_pairs(c, h)
        out["clusters"][f"{h}d"] = cl
        out["pairs"][f"{h}d"] = pr
        for term in ("rank", "extremes"):
            nm = "xsrsi_rank" if term == "rank" else "extremes"
            ci, ch = cl[term]["llm_in_sample"][nm], cl[term]["clean_holdout"][nm]
            tests.append({"grouping": "clusters", "h": h, "term": term, "est_is": ci["mean"], "t_is": ci["t"], "p_is": ci["p2"],
                          "est_ho": ch["mean"], "t_ho": ch["t"], "p_gt_ho": ch["p_gt"], "p_lt_ho": ch["p_lt"], "n_is": ci["n"], "n_ho": ch["n"]})
            pi, ph = pr["llm_in_sample"].get(term), pr["clean_holdout"].get(term)
            tests.append({"grouping": "pairs", "h": h, "term": term, "est_is": pi["beta"][1] if pi else np.nan, "t_is": pi["t"][1] if pi else np.nan,
                          "p_is": pi["p2"][1] if pi else np.nan, "est_ho": ph["beta"][1] if ph else np.nan, "t_ho": ph["t"][1] if ph else np.nan,
                          "p_gt_ho": ph["p_gt"][1] if ph else np.nan, "p_lt_ho": ph["p_lt"][1] if ph else np.nan,
                          "n_is": pi["n"] if pi else 0, "n_ho": ph["n"] if ph else 0})
    adj = St.holm([t["p_is"] if np.isfinite(t["p_is"]) else 1.0 for t in tests])
    sup = False
    for t, a in zip(tests, adj, strict=True):
        t["p_holm"] = a
        sgn = np.sign(t["est_is"]) if np.isfinite(t["est_is"]) else 0
        p_ho = t["p_gt_ho"] if sgn > 0 else t["p_lt_ho"]
        t["pass_is"] = bool(a < 0.05)
        t["pass_full"] = bool(a < 0.05 and np.isfinite(t["est_ho"]) and np.sign(t["est_ho"]) == sgn and np.isfinite(p_ho) and p_ho < 0.05)
        sup |= t["pass_full"]
    contra = all(np.isfinite(t["p_is"]) and t["p_is"] > 0.5 for t in tests)
    out["tests"] = tests
    out["verdict"] = "supports" if sup else ("contradicts" if contra else "inconclusive")
    return out


def run(tag: str = "") -> dict:
    c = Ctx(tag)
    res = {"tag": tag, "h3": h3(c), "h4": h4(c), "h5": h5(c)}
    (D.OUT / f"ic{tag}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"h3": res["h3"]["verdict"], "h3_pass": res["h3"]["n_pass_full"], "h4": res["h4"]["verdict"], "h5": res["h5"]["verdict"]}))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    run(a.tag)


if __name__ == "__main__":
    main()
