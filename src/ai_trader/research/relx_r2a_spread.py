"""RELX-R2a log-ratio spreads: H-RELX-3 (cointegration persistence), H-RELX-4 (OU half-life), H-RELX-18 (funding
differential ECM), H-RELX-5 (common spread-MR state), H-RELX-22 (spread ACF vs own ACF). Registered c2fbbe6.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2a_spread pairs     -> H-RELX-3, 4, 18
    ... acf                                                                             -> H-RELX-5, 22
"""

from __future__ import annotations

import argparse
import math
import warnings

import numpy as np
from scipy import stats

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2a_stats as S
from ai_trader.research.relx_r2a_acf import save

H = R.HOUR
T0 = R.START_MS
W = 30 * 24                      # bars per window
KPSS10 = 0.347                   # KPSS level 10 % critical value
HL_CAP = 7200.0


def wide_1h(with_funding: bool = False) -> dict:
    """1h wide matrices on the grid [2020-12-01, AS_OF): log close, r, turnover, member (+ last settled funding)."""
    g0 = T0 - 31 * R.DAY
    T = int((R.AS_OF_MS - g0) // H)
    names, lp, rr, tv, mem, fu = [], [], [], [], [], []
    for s, g in R.iter_syms("1h", ["sym", "ts", "close", "turnover", "member", "r"]):
        ts = g["ts"].to_numpy().astype(np.int64)
        keep = (ts >= g0) & (ts < g0 + T * H)
        if keep.sum() < 500:
            continue
        i = (ts[keep] - g0) // H
        a = np.full(T, np.nan, dtype=np.float64)
        a[i] = np.log(g["close"].to_numpy()[keep])
        b = np.full(T, np.nan, dtype=np.float32)
        b[i] = g["r"].to_numpy()[keep]
        c = np.zeros(T, dtype=np.float32)
        c[i] = np.nan_to_num(g["turnover"].to_numpy()[keep].astype(np.float32))
        m = np.zeros(T, dtype=bool)
        m[i] = g["member"].to_numpy()[keep]
        names.append(s)
        lp.append(a)
        rr.append(b)
        tv.append(c)
        mem.append(m)
        if with_funding:
            kn, v = R.funding_series(s)
            cts = g0 + (np.arange(T) + 1) * H
            fu.append(R.asof(kn, v, cts).astype(np.float32) if len(kn) else np.full(T, np.nan, np.float32))
    out = {"names": np.array(names), "g0": g0, "T": T, "lp": np.column_stack(lp), "r": np.column_stack(rr),
           "tv": np.column_stack(tv), "mem": np.column_stack(mem)}
    if with_funding:
        out["fund"] = np.column_stack(fu)
    return out


def ar1_hl(s: np.ndarray) -> tuple[float, float]:
    """(b, HL) from Delta s_t = a + b s_t-1 + e; HL = -ln2 / ln(1 + b) (cap when b >= 0 or b <= -1)."""
    x, d = s[:-1], np.diff(s)
    ok = np.isfinite(x) & np.isfinite(d)
    if ok.sum() < 50:
        return np.nan, np.nan
    X = np.column_stack([np.ones(ok.sum()), x[ok]])
    b = np.linalg.lstsq(X, d[ok], rcond=None)[0][1]
    hl = -math.log(2) / math.log(1 + b) if -1 < b < 0 else HL_CAP
    return float(b), float(min(hl, HL_CAP))


def classify(y: np.ndarray, x: np.ndarray) -> dict | None:
    from statsmodels.tsa.stattools import coint, kpss

    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 0.9 * W:
        return None
    X = np.column_stack([np.ones(ok.sum()), x[ok]])
    a, b = np.linalg.lstsq(X, y[ok], rcond=None)[0]
    res = y[ok] - a - b * x[ok]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        egp = float(coint(y[ok], x[ok], trend="c", autolag="aic")[1])
        ks = float(kpss(res, regression="c", nlags="auto")[0])
    s_full = y - a - b * x
    bb, hl = ar1_hl(s_full)
    return {"alpha": float(a), "beta": float(b), "sigma": float(np.std(res)), "eg_p": egp, "kpss": ks,
            "i0": bool(egp < 0.05 and ks < KPSS10), "ar_b": bb, "hl": hl}


def windows(Wd: dict) -> list[int]:
    """window start indices on the wide grid (30-day blocks from 2021-01-01)."""
    i0 = (T0 - Wd["g0"]) // H
    return list(range(int(i0), Wd["T"] - W + 1, W))


def top30(Wd: dict, st: int) -> list[int]:
    mem = Wd["mem"][st]
    turn = Wd["tv"][max(0, st - W):st].sum(0)
    cand = np.flatnonzero(mem & (turn > 0))
    return sorted(cand[np.argsort(-turn[cand])][:30].tolist())


def pairs_run(only18: bool = False) -> dict:
    import pickle

    Wd = wide_1h(with_funding=True)
    lp = Wd["lp"]
    starts = windows(Wd)
    sets = [top30(Wd, st) for st in starts]
    cls: dict[tuple, dict] = {}
    cache = R.OUT / "pairs_cls.pkl"
    if cache.exists():
        cls = pickle.loads(cache.read_bytes())
    for k, st in enumerate(starts):
        if cache.exists():
            break
        need = set()
        for kk in (k, k - 1):
            if kk >= 0:
                s_ = sets[kk]
                need |= {(s_[a], s_[b]) for a in range(len(s_)) for b in range(a + 1, len(s_))}
        for (a, b) in need:
            c = classify(lp[st:st + W, a], lp[st:st + W, b])
            if c is not None:
                cls[(k, a, b)] = c
        print("window", k, len(sets[k]), len(need), flush=True)
    if not cache.exists():
        cache.write_bytes(pickle.dumps(cls))
    seg_of = [int(Wd["g0"] + st * H >= R.CUTOFF_MS) for st in starts]
    if only18:
        return {"18": h18(Wd, starts, sets, cls, seg_of)}
    # ---------------- H-RELX-3 transitions
    trans = []
    for k in range(len(starts) - 1):
        s_ = sets[k]
        for a in range(len(s_)):
            for b in range(a + 1, len(s_)):
                p0, p1 = cls.get((k, s_[a], s_[b])), cls.get((k + 1, s_[a], s_[b]))
                if p0 is None or p1 is None:
                    continue
                trans.append((k + 1, seg_of[k + 1], p0["i0"], p1["i0"]))
    tr = np.array(trans, dtype=np.int64) if trans else np.zeros((0, 4), np.int64)
    rng = np.random.default_rng(20261221)
    o3 = {"id": "H-RELX-3", "cells": [], "tables": {"transition": {}}}

    def eff(rows):
        i0k, i0k1 = rows[:, 2] == 1, rows[:, 3] == 1
        if i0k.sum() == 0:
            return np.nan, np.nan, np.nan
        cond = i0k1[i0k].mean()
        unc = i0k1.mean()
        return cond - unc, cond, unc

    for sg, segn in enumerate(("IS", "HO")):
        rows = tr[tr[:, 1] == sg]
        e, cond, unc = eff(rows)
        wins = np.unique(rows[:, 0])
        bs = []
        for _ in range(999):
            pick = rng.choice(wins, len(wins), replace=True)
            rb = np.concatenate([rows[rows[:, 0] == w] for w in pick])
            bs.append(eff(rb)[0])
        bs = np.array(bs)
        null = 0.15 if sg == 0 else 0.0
        p = float((1 + np.sum(bs - e + null >= e)) / (len(bs) + 1)) if np.isfinite(e) else np.nan   # shift-to-null bootstrap
        p_opp = float((1 + np.sum(bs - e <= e)) / (len(bs) + 1)) if np.isfinite(e) else np.nan       # H1: effect < 0
        i0k, i0k1 = rows[:, 2] == 1, rows[:, 3] == 1
        tab = [[int((i0k & i0k1).sum()), int((i0k & ~i0k1).sum())], [int((~i0k & i0k1).sum()), int((~i0k & ~i0k1).sum())]]
        chi = stats.chi2_contingency(tab)[:2] if min(map(min, tab)) >= 0 and (i0k.any() and (~i0k).any()) else (np.nan, np.nan)
        o3["tables"]["transition"][segn] = {"I0->I0": tab[0][0], "I0->not": tab[0][1], "not->I0": tab[1][0], "not->not": tab[1][1],
                                           "P(I0_k+1|I0_k)": cond, "P(I0_k+1)": unc, "chi2": float(chi[0]), "chi2_p": float(chi[1]),
                                           "windows": int(len(wins)), "pairs": int(len(rows))}
        o3.setdefault("cell", {})[segn] = {"est": e, "lo": float(np.nanpercentile(bs, 2.5)), "hi": float(np.nanpercentile(bs, 97.5)),
                                           "p": p, "p_opp": p_opp, "null": null, "n": int(len(rows))}
    o3["cells"].append({"cell": "persistence", "sign": 1, "claim": True, **o3.pop("cell")})
    # correlated random-walk null (window covariance of returns)
    sim_i0, sim_tr = [], []
    keys = [k_ for k_ in cls if k_[0] + 1 < len(starts)]
    for j in rng.choice(len(keys), size=min(2000, len(keys)), replace=False):
        k, a, b = keys[j]
        st = starts[k]
        ra, rb = np.diff(lp[st:st + W, a]), np.diff(lp[st:st + W, b])
        ok = np.isfinite(ra) & np.isfinite(rb)
        if ok.sum() < 300:
            continue
        cov = np.cov(np.vstack([ra[ok], rb[ok]]))
        flags = []
        for _rep in range(2):
            e_ = rng.multivariate_normal([0, 0], cov, size=W)
            pa, pb = np.cumsum(e_[:, 0]), np.cumsum(e_[:, 1])
            c = classify(pa, pb)
            flags.append(bool(c and c["i0"]))
        sim_i0.extend(flags)
        sim_tr.append(flags)
    st_ = np.array(sim_tr)
    o3["tables"]["crw_null"] = {"share_i0": float(np.mean(sim_i0)), "n": len(sim_i0),
                                "persistence_diff": float(st_[st_[:, 0], 1].mean() - st_[:, 1].mean()) if st_[:, 0].any() else None}
    o3["tables"]["share_i0_by_window"] = {int(k): float(np.mean([v["i0"] for kk, v in cls.items() if kk[0] == k])) for k in range(len(starts))
                                          if any(kk[0] == k for kk in cls)}
    save("H-RELX-3", o3)
    # ---------------- H-RELX-4 half-life and excursions (out-of-sample spread in k+1 with beta_k)
    hl_rows, exc_rows = [], []
    for k in range(len(starts) - 1):
        s_ = sets[k]
        i0p = [(s_[a], s_[b]) for a in range(len(s_)) for b in range(a + 1, len(s_)) if cls.get((k, s_[a], s_[b]), {}).get("i0")]
        if not i0p:
            continue
        hls = np.array([cls[(k, a, b)]["hl"] for a, b in i0p])
        Hk = 2 * float(np.median(hls))
        st1 = starts[k + 1]
        for (a, b), hl in zip(i0p, hls):
            c = cls[(k, a, b)]
            sp = lp[st1:, a] - c["alpha"] - c["beta"] * lp[st1:, b]
            _, hl1 = ar1_hl(sp[:W])
            if np.isfinite(hl1):
                hl_rows.append((k + 1, seg_of[k + 1], a * 1000 + b, hl, hl1))
            sig = c["sigma"]
            i = 0
            ab = np.abs(sp)
            while i < W:
                if np.isfinite(ab[i]) and ab[i] >= 2 * sig:
                    sgn = np.sign(sp[i])
                    hz = int(math.ceil(Hk))
                    seg_ = sp[i:i + hz + 1]
                    if len(seg_) < hz + 1 or not np.isfinite(seg_).all():
                        break
                    crossed = np.flatnonzero(np.sign(seg_) != sgn)
                    closed = len(crossed) > 0
                    own = sp[i:i + int(math.ceil(2 * hl)) + 1]
                    own_closed = bool((np.sign(own[np.isfinite(own)]) != sgn).any())
                    exc_rows.append((k + 1, seg_of[k + 1], a * 1000 + b, hl, int(closed), int(own_closed), Hk))
                    j = i + (int(crossed[0]) if closed else hz) + 1
                    while j < W and np.isfinite(ab[j]) and ab[j] >= 2 * sig:
                        j += 1
                    i = j
                else:
                    i += 1
    o4 = {"id": "H-RELX-4", "cells": [{"cell": "spearman", "sign": 1, "claim": True}, {"cell": "probit_1/HL", "sign": 1, "claim": True}],
          "tables": {}}
    HR = np.array(hl_rows) if hl_rows else np.zeros((0, 5))
    EX = np.array(exc_rows) if exc_rows else np.zeros((0, 7))
    import statsmodels.api as sm

    for sg, segn in enumerate(("IS", "HO")):
        h = HR[HR[:, 1] == sg]
        rho = stats.spearmanr(h[:, 3], h[:, 4]).statistic if len(h) > 10 else np.nan
        pid = h[:, 2]
        up = np.unique(pid)
        bs = []
        for _ in range(999):
            pick = rng.choice(up, len(up), replace=True)
            idx = np.concatenate([np.flatnonzero(pid == u) for u in pick])
            bs.append(stats.spearmanr(h[idx, 3], h[idx, 4]).statistic)
        bs = np.array(bs)
        se = float(np.nanstd(bs))
        o4["cells"][0][segn] = {"est": float(rho), "se": se, "lo": float(np.nanpercentile(bs, 2.5)), "hi": float(np.nanpercentile(bs, 97.5)),
                                "z": float(rho / se) if se > 0 else np.nan, "p": S.p_one(rho / se, 1) if se > 0 else np.nan,
                                "p_opp": S.p_one(rho / se, -1) if se > 0 else np.nan, "n": int(len(h)), "pairs": int(len(up))}
        e = EX[EX[:, 1] == sg]
        if len(e) > 30:
            X = sm.add_constant(1.0 / e[:, 3])
            pr = sm.Probit(e[:, 4], X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": e[:, 2].astype(np.int64)})
            b, se_ = float(pr.params[1]), float(pr.bse[1])
            # placebo: HL of a random other I(0) pair of the same window
            perm = e[:, 3].copy()
            for w in np.unique(e[:, 0]):
                ii = np.flatnonzero(e[:, 0] == w)
                perm[ii] = rng.permutation(perm[ii])
            prp = sm.Probit(e[:, 4], sm.add_constant(1.0 / perm)).fit(disp=0, cov_type="cluster", cov_kwds={"groups": e[:, 2].astype(np.int64)})
            o4["cells"][1][segn] = {"est": b, "se": se_, "lo": b - 1.96 * se_, "hi": b + 1.96 * se_, "z": b / se_, "p": S.p_one(b / se_, 1),
                                    "p_opp": S.p_one(b / se_, -1), "n": int(len(e)), "share_closed_common_H": float(e[:, 4].mean()),
                                    "share_closed_own_2HL": float(e[:, 5].mean()), "placebo_b": float(prp.params[1]),
                                    "placebo_z": float(prp.params[1] / prp.bse[1]), "median_Hk": float(np.median(e[:, 6]))}
        else:
            o4["cells"][1][segn] = {"est": np.nan, "p": np.nan, "p_opp": np.nan, "n": int(len(e))}
    save("H-RELX-4", o4)
    o18 = h18(Wd, starts, sets, cls, seg_of)
    return {"3": o3, "4": o4, "18": o18}


def h18(Wd: dict, starts: list[int], sets: list[list[int]], cls: dict, seg_of: list[int]) -> dict:
    """Funding-differential ECM on excursion bars (all top-30 pairs, out-of-sample spread in k+1). Pair-clustered OLS from
    per-pair sufficient statistics (memory); Hansen sup-LR on a 10 % row sample (descriptive)."""
    lp, fund = Wd["lp"], Wd["fund"]
    rng = np.random.default_rng(20261221)
    acc = {0: {}, 1: {}}
    samp = {0: [], 1: []}
    cnt = {0: np.zeros(3), 1: np.zeros(3)}
    for k in range(len(starts) - 1):
        s_ = sets[k]
        st1 = starts[k + 1]
        sg = seg_of[k + 1]
        for a in range(len(s_)):
            for b in range(a + 1, len(s_)):
                c = cls.get((k, s_[a], s_[b]))
                if c is None:
                    continue
                A, B = s_[a], s_[b]
                lo_ = max(0, st1 - 90 * 24)
                sp = lp[st1:st1 + W, A] - c["alpha"] - c["beta"] * lp[st1:st1 + W, B]
                fd_full = fund[lo_:st1 + W, A].astype(float) - c["beta"] * fund[lo_:st1 + W, B].astype(float)
                rk = R.trailing_rank(fd_full, 90 * 24, 100)[st1 - lo_:]
                fd = fd_full[st1 - lo_:]
                s0, ds = sp[:-1], np.diff(sp)
                fd0, rk0 = fd[:-1], rk[:-1]
                exc = np.isfinite(s0) & np.isfinite(ds) & (np.abs(s0) >= 2 * c["sigma"]) & np.isfinite(rk0)
                if exc.sum() == 0:
                    continue
                ext = (rk0 <= 0.10) | (rk0 >= 0.90)
                al = (ext & (np.sign(fd0) == np.sign(s0)))[exc]
                op = (ext & (np.sign(fd0) != np.sign(s0)))[exc]
                ne = (~ext)[exc]
                y = ds[exc]
                X = np.column_stack([np.ones(len(y)), s0[exc] * al, s0[exc] * ne, s0[exc] * op])
                key = A * 1000 + B
                d = acc[sg].setdefault(key, [np.zeros((4, 4)), np.zeros(4), 0.0])
                d[0] += X.T @ X
                d[1] += X.T @ y
                d[2] += float(y @ y)
                cnt[sg] += [al.sum(), ne.sum(), op.sum()]
                keep = rng.random(len(y)) < 0.10
                if keep.any():
                    samp[sg].append(np.column_stack([y[keep], s0[exc][keep], (fd0 * np.sign(s0))[exc][keep]]).astype(np.float32))
    o18 = {"id": "H-RELX-18", "cells": [{"cell": "lambda_aligned-lambda_neutral", "sign": -1, "claim": True}], "tables": {}}
    for sg, segn in enumerate(("IS", "HO")):
        if not acc[sg]:
            o18["cells"][0][segn] = {"est": np.nan, "p": np.nan, "p_opp": np.nan, "n": 0}
            continue
        XX = sum(v[0] for v in acc[sg].values())
        Xy = sum(v[1] for v in acc[sg].values())
        bread = np.linalg.pinv(XX)
        beta = bread @ Xy
        meat = np.zeros((4, 4))
        for v in acc[sg].values():
            g = v[1] - v[0] @ beta
            meat += np.outer(g, g)
        G = len(acc[sg])
        n = int(XX[0, 0])
        V = bread @ meat @ bread * (G / (G - 1)) * ((n - 1) / (n - 4))
        Lc = np.array([0, 1, -1, 0])
        est = float(Lc @ beta)
        se = float(math.sqrt(Lc @ V @ Lc))
        M = np.vstack(samp[sg]).astype(float)
        y, q = M[:, 0], M[:, 2]
        okq = np.isfinite(q)
        X0 = np.column_stack([np.ones(okq.sum()), M[okq, 1]])
        ssr0 = np.sum((y[okq] - X0 @ np.linalg.lstsq(X0, y[okq], rcond=None)[0]) ** 2)
        sup, gbest = 0.0, np.nan
        for g_ in np.quantile(q[okq], np.linspace(0.15, 0.85, 15)):
            ind = (q[okq] > g_).astype(float)
            X1 = np.column_stack([X0, X0[:, 1] * ind])
            ssr1 = np.sum((y[okq] - X1 @ np.linalg.lstsq(X1, y[okq], rcond=None)[0]) ** 2)
            lr = okq.sum() * (ssr0 - ssr1) / ssr1
            if lr > sup:
                sup, gbest = lr, float(g_)
        o18["cells"][0][segn] = {"est": est, "se": se, "lo": est - 1.96 * se, "hi": est + 1.96 * se, "z": est / se,
                                 "p": S.p_one(est / se, -1), "p_opp": S.p_one(est / se, 1), "n": n, "pairs": G,
                                 "lambda_aligned": float(beta[1]), "lambda_neutral": float(beta[2]), "lambda_opposing": float(beta[3]),
                                 "n_aligned": int(cnt[sg][0]), "n_neutral": int(cnt[sg][1]), "n_opposing": int(cnt[sg][2]),
                                 "hansen_supLR_10pct_sample": float(sup), "hansen_gamma": gbest}
    save("H-RELX-18", o18)
    return o18


# ------------------------------------------------------------------ H-RELX-5 / H-RELX-22 (daily ACF panels, 1h)


def acf1(x: np.ndarray) -> float:
    a, b = x[1:], x[:-1]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 120:
        return np.nan
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = math.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 0 else np.nan


def acf_run() -> dict:
    Wd = wide_1h(with_funding=True)
    names, r, mem, fund, g0 = Wd["names"], Wd["r"].astype(float), Wd["mem"], Wd["fund"], Wd["g0"]
    bi = int(np.flatnonzero(names == "BTCUSDT")[0])
    T, N = r.shape
    d0 = int(math.ceil((T0 - g0) / R.DAY))
    days = list(range(d0 + 7, int(T // 24) - 7 + 1))
    mrk = np.where(mem, r, np.nan)
    mret = np.nanmean(mrk, 1)
    Dn = len(days)
    A_sp = np.full((Dn, N), np.nan)
    A_own = np.full((Dn, N), np.nan)
    A_next = np.full((Dn, N), np.nan)
    A_mkt = np.full(Dn, np.nan)
    ctrl = np.full((Dn, 3), np.nan)
    for j, d in enumerate(days):
        t = d * 24
        w = slice(t - 168, t)
        wn = slice(t, t + 168)
        A_mkt[j] = acf1(mret[w])
        rb = r[w, bi]
        ctrl[j, 0] = np.nansum(rb ** 2)
        alts = np.flatnonzero(mem[t] & (np.arange(N) != bi))
        if len(alts) == 0:
            continue
        sp = r[w][:, alts] - rb[:, None]
        spn = r[wn][:, alts] - r[wn, bi][:, None]
        for c_, ai in enumerate(alts):
            A_sp[j, ai] = acf1(sp[:, c_])
            A_own[j, ai] = acf1(r[w, ai])
            A_next[j, ai] = acf1(spn[:, c_])
        cum = np.nansum(r[w][:, alts], 0)
        ctrl[j, 1] = np.nanstd(cum)
        ctrl[j, 2] = np.nanmean(fund[t - 1, alts])
    ts_day = g0 + np.array(days) * R.DAY
    seg = R.segment(ts_day)
    # ---------------- H-RELX-5
    rng = np.random.default_rng(20261221)

    def pca_share(M):
        cols = np.isfinite(M).sum(0) >= 60
        X = M[:, cols]
        rm = np.nanmean(X, 1, keepdims=True)
        X = np.where(np.isfinite(X), X, rm)
        X = X[np.isfinite(X).all(1)]
        if X.shape[0] < 30 or X.shape[1] < 3:
            return np.nan, None, cols
        Z = (X - X.mean(0)) / X.std(0)
        ev, evec = np.linalg.eigh(np.cov(Z.T))
        return float(ev[-1] / ev.sum()), evec[:, -1], cols

    o5 = {"id": "H-RELX-5", "cells": [{"cell": "pc1_share>40%", "sign": 1, "claim": True}, {"cell": "predictive_slope", "sign": 1, "claim": True}],
          "tables": {}}
    for sg, segn in enumerate(("IS", "HO")):
        M = A_sp[seg == sg]
        share, _, cols = pca_share(M)
        null = []
        for _ in range(199):
            Mm = M.copy()
            for c_ in range(M.shape[1]):
                Mm[:, c_] = np.roll(M[:, c_], rng.integers(0, M.shape[0]))
            null.append(pca_share(Mm)[0])
        null = np.array(null)
        p_null = float((1 + np.sum(null >= share)) / (len(null) + 1))
        o5["cells"][0][segn] = {"est": share, "null95": float(np.nanpercentile(null, 95)), "null_mean": float(np.nanmean(null)),
                                "p": p_null if share > 0.40 else 1.0, "p_null": p_null, "p_opp": 1.0, "n_days": int(M.shape[0]),
                                "n_pairs": int(cols.sum())}
    # PIT PC1 score: expanding PCA refit at each 30-day block start
    score = np.full(Dn, np.nan)
    for j0 in range(60, Dn, 30):
        share, vec, cols = pca_share(A_sp[:j0])
        if vec is None:
            continue
        X = A_sp[:j0][:, cols]
        mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
        if np.mean(vec) < 0:
            vec = -vec
        blk = A_sp[j0:j0 + 30][:, cols]
        rm = np.nanmean(blk, 1, keepdims=True)
        Zb = (np.where(np.isfinite(blk), blk, rm) - mu) / sd
        score[j0:j0 + 30] = np.nansum(np.nan_to_num(Zb) * vec, 1)
    y = np.nanmean(A_next, 1)
    cur = np.nanmean(A_sp, 1)
    Xp = np.column_stack([np.ones(Dn), score, cur, np.log(ctrl[:, 0]), ctrl[:, 1], ctrl[:, 2]])
    for sg, segn in enumerate(("IS", "HO")):
        m = seg == sg
        rr = S.ols_nw(y[m], Xp[m], 7)
        b, se = float(rr["beta"][1]), float(rr["se"][1])
        o5["cells"][1][segn] = {"est": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "z": b / se, "p": S.p_one(b / se, 1),
                                "p_opp": S.p_one(b / se, -1), "n": rr["n"], "r2": rr["r2"], "b_cur": float(rr["beta"][2])}
    save("H-RELX-5", o5)
    # ---------------- H-RELX-22
    o22 = {"id": "H-RELX-22", "cells": [{"cell": "b_own<0", "sign": -1, "claim": True}], "tables": {}}
    jj, ii = np.nonzero(np.isfinite(A_sp) & np.isfinite(A_own))
    ysp = A_sp[jj, ii]
    X22 = np.column_stack([np.ones(len(jj)), A_own[jj, ii], A_mkt[jj]])
    for sg, segn in enumerate(("IS", "HO")):
        m = seg[jj] == sg
        rr = S.ols_cluster(ysp[m], X22[m], ii[m], jj[m] // 7)
        b, se = float(rr["beta"][1]), float(rr["se"][1])
        o22["cells"][0][segn] = {"est": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "z": b / se, "p": S.p_one(b / se, -1),
                                 "p_opp": S.p_one(b / se, 1), "n": rr["n"], "c_mkt": float(rr["beta"][2]),
                                 "mean_acf_spread": float(np.mean(ysp[m])), "mean_acf_own": float(np.mean(X22[m, 1]))}
    save("H-RELX-22", o22)
    return {"5": o5, "22": o22}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pairs", "h18", "acf"])
    a = ap.parse_args()
    if a.cmd in ("pairs", "h18"):
        pairs_run(only18=a.cmd == "h18")
    else:
        acf_run()


if __name__ == "__main__":
    main()
