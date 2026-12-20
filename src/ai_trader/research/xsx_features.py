"""XSX features: decision grid, PIT clusters, the 72 ranking signals, sigma / beta, bar returns / funding / costs, engine inputs.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsx_features build   -> data/research/xsx/engine/*.bin + manifest.json
                                                                                     data/research/xsx/clusters.json, daily.npz

Everything follows the XSX operational clarifications (research/hypotheses.yaml, commit cf5366e):
  decision times t_b = 2025-03-01 00:00 UTC + 4h b (b < 3,942, last bar ends 2026-12-18 00:00); at t only 1h closes with
  close time <= t are read. Book slots = the day's DCX tier 1-3 names. Signal defs = ranking {raw, vs, resid, rsi} x L {1, 3,
  7, 14, 30, 60} d x skip {0, 4, 24} h (a spec with "skip 1 bar" uses 4 h when it rebalances every 4 h, else 24 h).
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime

import numpy as np

from ai_trader.research import xsx_data as D

ENG = D.OUT / "engine"
BAR_MS = 4 * D.H_MS
B = (D.EVAL1 - D.EVAL0) // BAR_MS
K = 32                                   # slot capacity (the tier set has 30 names per day)
RANKS = ("raw", "vs", "resid", "rsi")
LOOKS = (1, 3, 7, 14, 30, 60)
SKIPS = (0, 4, 24)
BOOKS = ("LSQ", "LO", "RW")
WTS = ("EW", "IV")
REBS = ("4h", "1d", "7d")
NEUTS = ("none", "sector", "cluster")
SIGNS = ("mom", "rev")
TAKER = 5.5e-4
WIN_H = 720                              # 30 d of 1h returns for sigma / beta
MIN_H = 168
CL_DAYS, CL_COVER, CL_CUT = 90, 0.8, 0.4


def sig_index(rank: int, look: int, skip: int) -> int:
    return (rank * len(LOOKS) + look) * len(SKIPS) + skip


def spec_table() -> np.ndarray:
    """All 5,184 specs (full factorial, fixed order): columns rank, look, skip(0/1), book, wt, reb, neut, sign, sigdef."""
    rows = []
    for r in range(4):
        for lk in range(6):
            for sk in range(2):
                for bk in range(3):
                    for wt in range(2):
                        for rb in range(3):
                            for ne in range(3):
                                for sg in range(2):
                                    skip_h = 0 if sk == 0 else (1 if rb == 0 else 2)
                                    rows.append((r, lk, sk, bk, wt, rb, ne, sg, sig_index(r, lk, skip_h)))
    return np.array(rows, dtype=np.int32)


def hour_of(t_ms: np.ndarray | int) -> np.ndarray | int:
    """Index of the 1h row whose close time is t."""
    return (np.asarray(t_ms) - D.T0) // D.H_MS - 1


def ffill_all(X: np.ndarray) -> np.ndarray:
    """Forward fill every column through its end (delisted perps keep their last price)."""
    n = X.shape[0]
    idx = np.where(np.isfinite(X), np.arange(n)[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(X, idx, axis=0)


# ------------------------------------------------------------------ sigma / beta


def sigma_beta(X: np.ndarray, btc: int, hours: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """sigma (RMS of 1h log returns) and OLS beta on BTC over the WIN_H hours ending at each hour in `hours`; NaN if < MIN_H
    paired returns. Returns arrays (len(hours), len(cols))."""
    rb = np.diff(X[:, btc], prepend=np.nan)
    S = np.full((len(hours), len(cols)), np.nan)
    Bt = np.full_like(S, np.nan)
    lo = np.maximum(hours - WIN_H, -1)
    for c_i, c in enumerate(cols):
        r = np.diff(X[:, c], prepend=np.nan)
        ok = np.isfinite(r) & np.isfinite(rb)
        rr, bb = np.where(ok, r, 0.0), np.where(ok, rb, 0.0)
        cs = [np.concatenate([[0.0], np.cumsum(v)]) for v in (ok.astype(float), rr, rr * rr, bb, rr * bb, bb * bb)]
        w = [v[hours + 1] - v[lo + 1] for v in cs]
        n, s1, s2, sb, sxb, sbb = w
        with np.errstate(all="ignore"):
            sig = np.sqrt(s2 / n)
            vb = sbb - sb * sb / n
            beta = (sxb - s1 * sb / n) / vb
        good = n >= MIN_H
        S[:, c_i] = np.where(good, sig, np.nan)
        Bt[:, c_i] = np.where(good & (vb > 0), beta, np.nan)
    return S, Bt


# ------------------------------------------------------------------ clusters


def fit_clusters(X: np.ndarray, codes: np.ndarray, score: np.ndarray, syms: list[str], btc: int, t_ms: int) -> dict:
    """One monthly fit at t_ms (00:00 UTC of the 1st): average linkage on 1 - rho of BTC-residual 4h log returns."""
    import pandas as pd
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    day = (t_ms - D.T0) // D.DAY_MS
    j = hour_of(t_ms)
    pts = j - 4 * np.arange(CL_DAYS * 6, -1, -1)
    R4 = np.diff(X[pts], axis=0)                                # (540, N): 4h log returns ending <= t
    cand = np.flatnonzero((codes[:, day] >= 1) & (codes[:, day] <= 4))
    cand = cand[cand != btc]
    cover = np.isfinite(R4[:, cand]).mean(0)
    uni = cand[cover >= CL_COVER]
    rb = R4[:, btc]
    E = np.full((R4.shape[0], len(uni)), np.nan)
    for k, c in enumerate(uni):
        r = R4[:, c]
        ok = np.isfinite(r) & np.isfinite(rb)
        if ok.sum() < 30:
            continue
        x, y = rb[ok], r[ok]
        beta = np.cov(x, y, ddof=0)[0, 1] / np.var(x)
        E[:, k] = r - beta * rb
    rho = pd.DataFrame(E).corr(min_periods=int(CL_COVER * R4.shape[0] * 0.8)).to_numpy()
    dist = 1.0 - rho
    dist[~np.isfinite(dist)] = 2.0
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)
    lab = fcluster(linkage(squareform(dist, checks=False), "average"), t=CL_CUT, criterion="distance") if len(uni) > 1 else np.ones(len(uni), int)
    clusters = []
    for c in np.unique(lab):
        mem = uni[lab == c]
        if len(mem) < 2:
            continue
        sc = np.nan_to_num(score[mem, day], nan=-1.0)
        anchor = syms[int(mem[int(np.argmax(sc))])]
        clusters.append({"anchor": anchor, "members": [int(m) for m in mem]})
    return {"t_ms": int(t_ms), "n_universe": len(uni), "clusters": clusters}


def month_starts() -> list[int]:
    out, y, m = [], 2025, 3
    while True:
        t = int(datetime(y, m, 1, tzinfo=UTC).timestamp() * 1000)
        if t >= D.EVAL1:
            return out
        out.append(t)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def cluster_labels(fits: list[dict], n_sym: int) -> tuple[np.ndarray, list[list[str]]]:
    """(months, N) int labels: clusters -> month * 1000 + k; singletons / outside the fit -> 10**7 + symbol index."""
    L = np.tile(10 ** 7 + np.arange(n_sym), (len(fits), 1))
    for mi, f in enumerate(fits):
        for k, c in enumerate(f["clusters"]):
            L[mi, c["members"]] = mi * 1000 + k
    return L, [[c["anchor"] for c in f["clusters"]] for f in fits]


# ------------------------------------------------------------------ signals


def xs_rsi(X: np.ndarray, end_h: int, b_h: int, ref_lab: np.ndarray, mkt: np.ndarray, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cutler RSI of 14 non-overlapping b_h-hour bars ending at hour end_h on ln(P_i / P_ref) increments, and the summed
    relative log return over the same window. ref_lab[i] >= 0: cluster label (EW over the label's members with data);
    -1: the market basket `mkt` (indices). Returns (rsi, rel_ret) for `slots`."""
    pts = end_h - b_h * np.arange(14, -1, -1)
    if pts[0] < 0:
        return np.full(len(slots), np.nan), np.full(len(slots), np.nan)
    inc = np.diff(X[pts], axis=0)                               # (14, N)
    fin = np.isfinite(inc)
    inc0 = np.where(fin, inc, 0.0)
    m_mkt = inc0[:, mkt].sum(1) / np.maximum(fin[:, mkt].sum(1), 1)
    m_mkt[fin[:, mkt].sum(1) == 0] = np.nan
    rel = np.full((14, len(slots)), np.nan)
    lab_s = ref_lab[slots]
    cl = lab_s >= 0
    if cl.any():
        labs = np.unique(lab_s[cl])
        member = ref_lab[None, :] == labs[:, None]               # (G, N)
        sums = inc0 @ member.T.astype(float)                    # (14, G)
        cnts = fin.astype(float) @ member.T.astype(float)
        with np.errstate(all="ignore"):
            gm = np.where(cnts > 0, sums / cnts, np.nan)
        pos = np.searchsorted(labs, lab_s[cl])
        rel[:, cl] = inc[:, slots[cl]] - gm[:, pos]
    rel[:, ~cl] = inc[:, slots[~cl]] - m_mkt[:, None]
    ok = np.isfinite(rel)
    up = np.where(ok, np.maximum(rel, 0), 0).sum(0)
    dn = np.where(ok, np.maximum(-rel, 0), 0).sum(0)
    tot = up + dn
    with np.errstate(all="ignore"):
        rsi = np.where(tot > 0, 100.0 * up / tot, 50.0)
    good = ok.sum(0) >= 10
    rr = np.where(ok, rel, 0).sum(0)
    return np.where(good, rsi, np.nan), np.where(good, rr, np.nan)


def signals_at(X: np.ndarray, t_ms: int, slots: np.ndarray, sig: np.ndarray, beta: np.ndarray, btc: int, ref_lab: np.ndarray,
               mkt: np.ndarray, defs: list[tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Signals for `slots` at decision time t for the given (rank, look, skip) index triples. Returns (len(defs), len(slots))
    and the matching relative returns of the rsi defs (NaN for other rankings)."""
    j = int(hour_of(t_ms))
    out = np.full((len(defs), len(slots)), np.nan)
    rr_out = np.full_like(out, np.nan)
    for d_i, (r, lk, sk) in enumerate(defs):
        L, s = LOOKS[lk] * 24, SKIPS[sk]
        e, st = j - s, j - s - L
        if st < 0:
            continue
        if r == 3:
            b_h = max(1, round(L / 14))
            out[d_i], rr_out[d_i] = xs_rsi(X, e, b_h, ref_lab, mkt, slots)
            continue
        raw = X[e, slots] - X[st, slots]
        if r == 0:
            out[d_i] = raw
        elif r == 1:
            out[d_i] = raw / (sig * math.sqrt(L))
        else:
            rbtc = X[e, btc] - X[st, btc]
            out[d_i] = raw - beta * rbtc
            out[d_i][slots == btc] = 0.0 if np.isfinite(raw[slots == btc]).all() else np.nan
    bad = ~(np.isfinite(sig) & np.isfinite(beta))
    out[:, bad] = np.nan
    return out, rr_out


def all_defs() -> list[tuple[int, int, int]]:
    return [(r, lk, sk) for r in range(4) for lk in range(6) for sk in range(3)]


# ------------------------------------------------------------------ build


def build(tiers_hi: int = 3, daily_only: bool = False, tag: str = "") -> dict:
    P = D.load_panel()
    X, TO, FU, codes, score = P["X"], P["TO"], P["FU"], P["codes"], P["score"]
    syms = [str(s) for s in P["syms"]]
    N = len(syms)
    btc = syms.index("BTCUSDT")
    sector_names = sorted(set(P["sector"]))
    sec_id = np.array([sector_names.index(s) for s in P["sector"]], dtype=np.int32)
    t_b = D.EVAL0 + BAR_MS * np.arange(B + 1, dtype=np.int64)       # B decision times + the last bar's end
    h_b = hour_of(t_b)
    day_b = ((t_b[:B] - D.EVAL0) // D.DAY_MS).astype(np.int32)
    day_abs = (t_b[:B] - D.T0) // D.DAY_MS
    is1d = ((t_b[:B] % D.DAY_MS) == 0).astype(np.uint8)
    dow = ((t_b[:B] // D.DAY_MS) + 3) % 7                         # 0 = Monday (1970-01-01 was a Thursday)
    is7d = (is1d.astype(bool) & (dow == 0)).astype(np.uint8)
    months = month_starts()
    fits_path = D.OUT / "clusters.json"
    if fits_path.exists():
        fits = json.loads(fits_path.read_text(encoding="utf-8"))["fits"]
    else:
        fits = [fit_clusters(X, codes, score, syms, btc, m) for m in months]
        fits_path.write_text(json.dumps({"fits": fits, "syms": syms}, indent=0), encoding="utf-8")
    CL, anchors = cluster_labels(fits, N)
    month_of_b = np.searchsorted(np.array(months), t_b[:B], side="right") - 1
    # slots
    sel = np.zeros((B, K if tiers_hi == 3 else 128), dtype=np.int32) - 1
    for b in range(B):
        a = np.flatnonzero((codes[:, day_abs[b]] >= 1) & (codes[:, day_abs[b]] <= tiers_hi))
        if len(a) > sel.shape[1]:
            raise ValueError(f"slot capacity exceeded at bar {b}: {len(a)}")
        sel[b, : len(a)] = a
    Kc = sel.shape[1]
    cols = np.unique(sel[sel >= 0])
    col_pos = np.full(N, -1)
    col_pos[cols] = np.arange(len(cols))
    S_all, B_all = sigma_beta(X, btc, h_b[:B], cols)
    defs = all_defs()
    want = [i for i, d in enumerate(defs) if (not daily_only) or d in ((1, 4, 0), (2, 3, 0), (3, 3, 0), (0, 4, 0))]
    bars = np.arange(B) if not daily_only else np.flatnonzero(is1d)
    SIG = np.full((len(want), B, Kc), np.nan)
    refs = []
    for mi in range(len(months)):
        lab = CL[mi]
        uniq, cnt = np.unique(lab, return_counts=True)
        big = set(uniq[cnt >= 2].tolist())
        refs.append(np.where(np.isin(lab, list(big)), lab, -1))
    RR = np.full((B, Kc), np.nan)                                # relative 14 d return paired with the canonical XS-RSI
    SG = np.full((B, Kc), np.nan)
    BE = np.full((B, Kc), np.nan)
    SEC = np.full((B, Kc), -1, dtype=np.int32)
    CLU = np.full((B, Kc), -1, dtype=np.int32)
    for b in bars:
        sl = sel[b][sel[b] >= 0]
        n = len(sl)
        sg, be = S_all[b, col_pos[sl]], B_all[b, col_pos[sl]]
        lab = CL[month_of_b[b]]
        ref = refs[month_of_b[b]]
        mkt = np.flatnonzero((codes[:, day_abs[b]] >= 1) & (codes[:, day_abs[b]] <= 3))
        sv, rr = signals_at(X, int(t_b[b]), sl, sg, be, btc, ref, mkt, [defs[i] for i in want])
        SIG[:, b, :n] = sv
        k_can = [defs[i] for i in want].index((3, 3, 0))
        RR[b, :n] = rr[k_can]
        SG[b, :n], BE[b, :n] = sg, be
        SEC[b, :n] = sec_id[sl]
        CLU[b, :n] = lab[sl]
    Xf = ffill_all(X)
    with np.errstate(all="ignore"):
        Rb = np.exp(Xf[h_b[1:]] - Xf[h_b[:-1]]) - 1.0
    Rb = np.nan_to_num(Rb, nan=0.0)
    cf = np.concatenate([np.zeros((1, N)), np.cumsum(FU.astype(np.float64), axis=0)])
    Fb = cf[h_b[1:] + 1] - cf[h_b[:-1] + 1]
    ct = np.concatenate([np.zeros((1, N)), np.cumsum(TO.astype(np.float64), axis=0)])
    t24 = np.maximum(ct[h_b[:-1] + 1] - ct[np.maximum(h_b[:-1] + 1 - 24, 0)], 1.0)
    Cb = TAKER + 0.5 * np.exp(6.21 - 0.309 * np.log(t24)) * 1e-4
    n_days = int(day_b[-1]) + 1
    day_ms = D.EVAL0 + D.DAY_MS * np.arange(n_days)
    seg = (day_ms >= D.CUT).astype(np.uint8)
    out = D.OUT / f"features{tag}.npz"
    np.savez(out, SIG=SIG, defs=np.array([defs[i] for i in want]), RR=RR, SG=SG, BE=BE, SEC=SEC, CLU=CLU, sel=sel, t_b=t_b, day_b=day_b, is1d=is1d,
             is7d=is7d, seg=seg, Rb=Rb, Fb=Fb, Cb=Cb, month_of_b=month_of_b, btc=btc, syms=np.array(syms),
             sector_names=np.array(sector_names), anchors=np.array(json.dumps(anchors)))
    summ = {"B": int(B), "K": int(Kc), "N": N, "days": n_days, "is_days": int((seg == 0).sum()), "ho_days": int((seg == 1).sum()),
            "months": len(months), "clusters_per_month": [len(f["clusters"]) for f in fits],
            "clustered_names_per_month": [sum(len(c["members"]) for c in f["clusters"]) for f in fits],
            "fit_universe": [f["n_universe"] for f in fits],
            "finite_share_by_def": {f"{RANKS[d[0]]}_{LOOKS[d[1]]}d_s{SKIPS[d[2]]}": float(np.isfinite(SIG[i][sel >= 0]).mean()) for i, d in enumerate([defs[w] for w in want])}}
    (D.OUT / f"features{tag}_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "finite_share_by_def"}))
    return summ


def write_engine(tag: str = "") -> None:
    """Raw little-endian arrays + manifest for crates/at-xsx (atx-xsx)."""
    z = np.load(D.OUT / f"features{tag}.npz")
    ENG.mkdir(parents=True, exist_ok=True)
    specs = spec_table()
    files = {}
    for name, arr, dt in (("sig", z["SIG"], np.float64), ("sigma", z["SG"], np.float64), ("beta", z["BE"], np.float64),
                          ("sector", z["SEC"], np.int32), ("cluster", z["CLU"], np.int32), ("slots", z["sel"], np.int32),
                          ("ret", z["Rb"], np.float64), ("fund", z["Fb"], np.float64), ("cost", z["Cb"], np.float64),
                          ("day", z["day_b"], np.int32), ("is1d", z["is1d"], np.uint8), ("is7d", z["is7d"], np.uint8),
                          ("seg", z["seg"], np.uint8), ("specs", specs, np.int32)):
        p = ENG / f"{name}.bin"
        np.ascontiguousarray(arr.astype(dt)).tofile(p)
        files[name] = str(p)
    man = {"B": int(z["SIG"].shape[1]), "K": int(z["SIG"].shape[2]), "S": int(z["SIG"].shape[0]), "N": int(z["Rb"].shape[1]),
           "D": len(z["seg"]), "n_spec": len(specs), "btc": int(z["btc"]), "min_names": 10, "files": files, "out": str(ENG)}
    (ENG / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k != "files"}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "engine", "build_t4"])
    a = ap.parse_args()
    if a.cmd == "build":
        build()
        write_engine()
    elif a.cmd == "engine":
        write_engine()
    else:
        build(tiers_hi=4, daily_only=True, tag="_t4")


if __name__ == "__main__":
    main()
