"""ECMDTW study: S (SPREADS2 static-mean z-band, recomputed) vs ECM vs ECM+DTW-lag vs ECM+DTW-stability gate, per pair,
over SPREADS2's blocked K-fold + CPCV, an expanding walk-forward and (long pairs) the clean_holdout.

    python -m ai_trader.research.ecmdtw.study run [PID ...]  -> data/research/ecmdtw/pairs/<pid>.json
    python -m ai_trader.research.ecmdtw.study legs           -> data/research/ecmdtw/legs_dtw.json (cross-leg DTW matrix)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.ecmdtw import core as E
from ai_trader.research.spreads2 import core as C

METHODS = ("S", "ECM", "ECMDTW", "ECMG")
H1 = 12  # 1 h reliability horizon


def _unit_cums(p: C.Panel) -> tuple[np.ndarray, np.ndarray]:
    return np.cumsum(np.nan_to_num(p.ra - p.fa)), np.cumsum(np.nan_to_num(p.rb - p.fb))


def _trades_gross(p: C.Panel, tr, CA, CB) -> tuple[np.ndarray, np.ndarray]:
    """Per trade: gross bp (position held on bars I+2..J+1, as run_rule) and |hedge|."""
    if not tr:
        return np.zeros(0), np.zeros(0)
    I = np.array([t[0] for t in tr])
    J = np.array([t[1] for t in tr]) - 1
    S = np.array([t[2] for t in tr], float)
    h = p.hedge[I + 1]
    h = np.where(np.isfinite(h), h, -1.0)
    return 1e4 * S * ((CA[J + 1] - CA[I + 1]) + h * (CB[J + 1] - CB[I + 1])), np.abs(h)


def _runs(p, es: dict, sigs: dict, cells, mask, CA, CB):
    """es / sigs keyed by the cell's time stop; returns per cell the summed run_rule dict + per-trade gross / |h|."""
    segs = C.segments(mask)
    out = []
    for z, T in cells:
        e, sig = es[T], sigs[T]
        acc, g, hh = None, [], []
        force = p.force if p.ps.kind == "letf" else None
        for lo, hi in segs:
            r = C.run_rule(p, e, sig, z, T, lo, hi)
            tg, th = _trades_gross(p, C.find_trades(e, sig, p.live, z, T, lo, hi, force), CA, CB)
            g.append(tg)
            hh.append(th)
            if acc is None:
                acc = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
            else:
                for k in ("gross", "fa", "fb"):
                    acc[k] += r[k]
                acc["n"] += r["n"]
                acc["hold"] += r["hold"]
        acc["tg"], acc["th"] = np.concatenate(g) if g else np.zeros(0), np.concatenate(hh) if hh else np.zeros(0)
        out.append(acc)
    return out


def _method_inputs(p, L, W, F, sig, train, stops):
    """Everything fitted on the training mask: per method (panel, e by stop, sig by stop, cells), plus fit info."""
    ps = p.ps
    hz = sorted(set(stops) | {H1})
    beta = E.johansen_beta(L.uA, L.uB, train) if ps.control else 1.0
    pp = E.with_hedge(p, beta) if ps.control else p
    d = p.d if ps.kind == "letf" else None
    m = E.fit_vecm(L, p.live, train, beta, d)
    z = E.zseries(L, beta, m.mu, d)
    fc = E.forecast(m, L, z, hz)
    edges = {h: E.edge_bp(*fc[h], L, pp.hedge) for h in stops}
    lagL = E.train_lag(W, train)
    k = int(round(abs(lagL)))
    extra = {("A", "B"): k} if lagL > 0 else ({("B", "A"): k} if lagL < 0 else {})
    if k > m.p:
        m2 = E.fit_vecm(L, p.live, train, beta, d, p=m.p, extra=extra)
        fc2 = E.forecast(m2, L, E.zseries(L, beta, m2.mu, d), stops)
        edges2 = {h: E.edge_bp(*fc2[h], L, pp.hedge) for h in stops}
    else:
        m2, edges2 = m, edges
    ca, cb = p.costs["levels"]["MT"]
    rt = 2 * (ca + np.abs(np.where(np.isfinite(pp.hedge), pp.hedge, -1.0)) * cb)
    gate_sig = np.where(F["stable"], rt, np.inf)
    mS = C.fit_mean(p, "S", train)
    eS = p.d - mS
    ecm_cells = [(mg, T) for mg in E.MARGINS for T in stops]
    s_cells = [(zz, T) for zz in C.Z for T in stops]
    inp = {
        "S": (p, {T: eS for T in stops}, {T: sig for T in stops}, s_cells),
        "ECM": (pp, {T: -edges[T] for T in stops}, {T: rt for T in stops}, ecm_cells),
        "ECMDTW": (pp, {T: -edges2[T] for T in stops}, {T: rt for T in stops}, ecm_cells),
        "ECMG": (pp, {T: -edges[T] for T in stops}, {T: gate_sig for T in stops}, ecm_cells),
    }
    ez1 = fc[H1][0] - beta * fc[H1][1]
    info = {"beta": beta, "mu": m.mu, "p": m.p, "alpha_A": m.coef["A"]["alpha"], "alpha_B": m.coef["B"]["alpha"],
            "kappa": m.kappa, "n_fit": m.n, "dtw_lag": lagL, "dtw_extra": k if k > m.p else 0,
            "dtw_alpha_A": m2.coef["A"]["alpha"], "dtw_alpha_B": m2.coef["B"]["alpha"]}
    return inp, info, z, ez1


def _reliability(p, z, ez1, test) -> float:
    n = len(z)
    t = np.flatnonzero(test[: n - H1] & p.live[: n - H1] & p.live[H1:])
    real = z[t + H1] - z[t]
    if p.ps.kind == "letf" and len(p.force):
        nxt = np.searchsorted(p.force, t, side="right")
        f = np.where(nxt < len(p.force), p.force[np.minimum(nxt, len(p.force) - 1)], n)
        t, real = t[f > t + H1], real[f > t + H1]
    x = ez1[t]
    ok = np.isfinite(x) & np.isfinite(real)
    if ok.sum() < 50 or np.std(x[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(x[ok], real[ok])[0, 1])


def _evaluate(p, L, W, F, sig, stops, train, test, keep_daily=False):
    CA, CB = _unit_cums(p)
    inp, info, z, ez1 = _method_inputs(p, L, W, F, sig, train, stops)
    dtr, dte = np.unique(p.day[train]), np.unique(p.day[test])
    res = {}
    for meth in METHODS:
        pan, es, sigs, cells = inp[meth]
        rtr, rte = _runs(pan, es, sigs, cells, train, CA, CB), _runs(pan, es, sigs, cells, test, CA, CB)
        res[meth] = {}
        for lv, (ca, cb) in p.costs["levels"].items():
            is_sr = np.array([C.sharpe(C.net(r, ca, cb)[dtr]) for r in rtr])
            oos = [C.net(r, ca, cb)[dte] for r in rte]
            oos_sr = np.array([C.sharpe(x) for x in oos])
            b = int(np.argmax(is_sr))
            rb = rte[b]
            tn = rb["tg"] - 2 * (ca + rb["th"] * cb)
            row = {"cell": b, "is_sr": is_sr.tolist(), "oos_sr": oos_sr.tolist(),
                   "oos": C.metrics(oos[b], rb["n"], rb["hold"]), "hit": float(np.mean(tn > 0)) if len(tn) else None,
                   "n_trades": int(len(tn))}
            if keep_daily:
                row["daily"] = oos[b].tolist()
                if lv == "MT":
                    row["cells_daily"] = [x.tolist() for x in oos]
            res[meth][lv] = row
        res[meth]["cells_n"] = [int(r["n"]) for r in rte]
    res_info = dict(info, reliability_1h=_reliability(p, z, ez1, test),
                    gated_share=float(np.mean(~F["stable"][test])) if test.any() else None)
    return {"days": [str((p.idx[0].normalize() + pd.Timedelta(days=int(d))).date()) for d in dte], "models": res,
            "fit": res_info}


def run_pair(pid: str) -> dict:
    t0 = time.time()
    ps = C.BY_ID[pid]
    p = C.build(ps, end="2026-12-08")
    sig = C.robust_sigma(p.d)
    L = E.legs(p)
    W = E.dtw_windows(L.duA, L.duB, p.live)
    F = E.dtw_features(W, len(p.idx))
    stops = C.FAMILY[ps.family]["stops"]
    emb = max(stops) + 2
    hist = (p.idx < C.CUT) if ps.long else np.ones(len(p.idx), bool)
    hist &= np.isfinite(p.d)
    nd = len(np.unique(p.day[hist]))
    K = 6 if nd >= 60 else 4
    blocks = C.day_blocks(p.day[hist], K)
    K = len(blocks)
    seg = "llm_in_sample" if ps.long else "exploratory_post_cutoff"
    wv = W[W.valid]
    out = {"pid": pid, "family": ps.family, "control": ps.control, "long": ps.long, "segment": seg, "thin": p.thin,
           "K": K, "emb_bars": emb, "costs": p.costs, "hist_days": nd, "start": str(p.idx[0]), "end": str(p.idx[-1]),
           "dtw": {"windows": int(len(W)), "valid": int(len(wv)), "dtw_mean": float(wv.dtw.mean()) if len(wv) else None,
                   "euc_mean": float(wv.euc.mean()) if len(wv) else None, "corr_mean": float(wv["corr"].mean()) if len(wv) else None,
                   "lag_median": float(wv.lag.median()) if len(wv) else None,
                   "lag_mad": float((wv.lag - wv.lag.median()).abs().median()) if len(wv) else None,
                   "lag_counts": wv.lag.round().value_counts().head(8).to_dict() if len(wv) else {},
                   "stable_share": float(F["stable"][hist].mean())},
           "kfold": [], "cpcv": [], "wf": []}
    for scheme, splits in (("kfold", C.kfold_splits(K)), ("cpcv", C.cpcv_splits(K))):
        for sp in splits:
            train, test = C.split_masks(p, hist, blocks, sp, emb)
            ev = _evaluate(p, L, W, F, sig, stops, train, test, keep_daily=(scheme == "kfold"))
            ev["test_blocks"] = list(sp)
            out[scheme].append(ev)
    for k in range(1, K):
        test = np.isin(p.day, blocks[k]) & hist
        start = int(np.flatnonzero(test)[0])
        train = hist.copy()
        train[max(0, start - emb):] = False
        ev = _evaluate(p, L, W, F, sig, stops, train, test, keep_daily=True)
        ev["test_blocks"] = [k]
        out["wf"].append(ev)
    if ps.long:
        train = hist.copy()
        cut_i = int(np.searchsorted(p.idx, C.CUT))
        train[max(0, cut_i - emb):] = False
        test = (p.idx >= C.CUT) & np.isfinite(p.d)
        out["holdout"] = _evaluate(p, L, W, F, sig, stops, train, test, keep_daily=True)
    # price discovery: full fold-history fit with HAC SEs (+ clean_holdout refit for long pairs)
    beta = E.johansen_beta(L.uA, L.uB, hist) if ps.control else 1.0
    d = p.d if ps.kind == "letf" else None
    m = E.fit_vecm(L, p.live, hist, beta, d)
    out["alpha"] = {"hist": dict(E.hac_alpha(L, p.live, hist, m, d), p=m.p, beta=beta, bic=m.bic)}
    if ps.long:
        ho = (p.idx >= C.CUT) & np.isfinite(p.d)
        mh = E.fit_vecm(L, p.live, ho, beta, d, p=m.p)
        out["alpha"]["holdout"] = dict(E.hac_alpha(L, p.live, ho, mh, d), p=mh.p)
    # price-space illustration at the last bar: expected leg prices over the shortest stop (limit anchors)
    fc = E.forecast(m, L, E.zseries(L, beta, m.mu, d), [stops[0]])
    ta, tb = E.price_targets(*fc[stops[0]], L)
    out["last_targets"] = {"h_bars": stops[0], "pA": float(L.pA[-1]), "pB": float(L.pB[-1]), "tA": float(ta[-1]),
                           "tB": float(tb[-1]), "z_bp": float(E.zseries(L, beta, m.mu, d)[-1] * 1e4)}
    out["secs"] = round(time.time() - t0, 1)
    dd = E.OUT / "pairs"
    dd.mkdir(parents=True, exist_ok=True)
    (dd / f"{pid}.json").write_text(json.dumps(out, default=float), encoding="utf-8")
    print(pid, "K", K, "days", nd, "secs", out["secs"], flush=True)
    return out


def legs_matrix(days: int = 14) -> dict:
    """DTW / Euclidean / correlation distance between every pair of leg symbols over the last `days` (6 h windows,
    z-normalised log returns, mean over windows where both legs printed). Counts triangle-inequality violations."""
    syms = sorted({s for pid in E.PAIRS for s in (C.BY_ID[pid].a, C.BY_ID[pid].b)})
    end = pd.Timestamp("2026-12-08", tz="UTC")
    idx = pd.date_range(end - pd.Timedelta(days=days), end - C.BAR, freq=C.BAR, tz="UTC")
    R, Lv = {}, {}
    for s in syms:
        k = C.klines(s).close.reindex(idx)
        Lv[s] = k.notna().to_numpy()
        lp = np.log(k.ffill().to_numpy(float))
        R[s] = np.r_[np.nan, np.diff(lp)]
    n = len(syms)
    Dd, De, Dc = (np.full((n, n), np.nan) for _ in range(3))
    for i in range(n):
        Dd[i, i] = De[i, i] = Dc[i, i] = 0.0
        for j in range(i + 1, n):
            Wd = E.dtw_windows(R[syms[i]], R[syms[j]], Lv[syms[i]] & Lv[syms[j]])
            v = Wd[Wd.valid]
            if len(v) >= 4:
                Dd[i, j] = Dd[j, i] = v.dtw.mean()
                De[i, j] = De[j, i] = v.euc.mean()
                Dc[i, j] = Dc[j, i] = 1 - v["corr"].mean()
    viol, tot = 0, 0
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if len({i, j, k}) == 3 and np.isfinite([Dd[i, j], Dd[j, k], Dd[i, k]]).all():
                    tot += 1
                    viol += Dd[i, k] > Dd[i, j] + Dd[j, k] + 1e-12
    out = {"syms": syms, "days": days, "dtw": np.round(Dd, 4).tolist(), "euc": np.round(De, 4).tolist(),
           "corr_dist": np.round(Dc, 4).tolist(), "triangle_violations": int(viol), "triangles": int(tot)}
    E.OUT.mkdir(parents=True, exist_ok=True)
    (E.OUT / "legs_dtw.json").write_text(json.dumps(out, default=float), encoding="utf-8")
    print("legs", n, "violations", viol, "of", tot, flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        for pid in (a[1:] or list(E.PAIRS)):
            run_pair(pid)
    elif a[:1] == ["legs"]:
        legs_matrix()
