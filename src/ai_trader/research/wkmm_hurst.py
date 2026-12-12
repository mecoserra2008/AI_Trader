"""WKMM_d: Hurst-exponent filters for weekend TradFi-perp quoting (H-WKMM-15..17).

    uv run python -m ai_trader.research.wkmm_hurst run   -> data/research/wkmm/hurst.json, hurst_fills.parquet
    uv run python -m ai_trader.research.wkmm_hurst record

Frozen in research/hypotheses_pending/WKMM_d.yaml: DFA-1 on trailing W 1 m grid-close log returns ending at the decision
minute, recomputed every 15 min and held; gate = H_local >= in-sample quantile; reduce-only while on; R/S as a check.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws

OUT = ws.OUT
WINDOWS = (120, 240, 480)
QUANTS = (0.50, 0.67, 0.80, 0.90)
STEP = 15
SCALES = {120: (4, 8, 16, 32), 240: (4, 8, 16, 32, 64), 480: (4, 8, 16, 32, 64)}
SCALES_FULL = (4, 8, 16, 32, 64, 128, 256)


def dfa_h(r: np.ndarray, scales) -> np.ndarray:
    """DFA-1 Hurst exponent over the last axis of r (returns). Uses the most recent floor(W/n)*n points per scale.
    NaN where any F(n) = 0 or input has NaN."""
    r = np.asarray(r, float)
    y = np.cumsum(r - r.mean(axis=-1, keepdims=True), axis=-1)
    W = r.shape[-1]
    logF = []
    for n in scales:
        m = W // n
        seg = y[..., W - m * n:].reshape(*y.shape[:-1], m, n)
        t = np.arange(n, dtype=float)
        X = np.column_stack([np.ones(n), t])
        P = X @ np.linalg.pinv(X)                      # hat matrix of a linear fit
        res = seg - seg @ P.T
        F = np.sqrt(np.mean(res**2, axis=(-1, -2)))
        with np.errstate(divide="ignore"):
            logF.append(np.where(F > 0, np.log(F), np.nan))
    logF = np.stack(logF, axis=-1)
    ln = np.log(np.asarray(scales, float))
    lc = ln - ln.mean()
    h = np.sum((logF - logF.mean(axis=-1, keepdims=True)) * lc, axis=-1) / np.sum(lc**2)
    return np.where(np.isfinite(logF).all(axis=-1), h, np.nan)


def rs_h(r: np.ndarray, scales) -> np.ndarray:
    """Classical rescaled-range Hurst over the last axis (no Anis-Lloyd correction)."""
    r = np.asarray(r, float)
    W = r.shape[-1]
    lrs = []
    for n in scales:
        m = W // n
        seg = r[..., W - m * n:].reshape(*r.shape[:-1], m, n)
        dev = np.cumsum(seg - seg.mean(axis=-1, keepdims=True), axis=-1)
        R = dev.max(axis=-1) - dev.min(axis=-1)
        S = seg.std(axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(S > 0, R / S, np.nan)
            v = np.nanmean(q, axis=-1)
            lrs.append(np.where(v > 0, np.log(v), np.nan))
    lrs = np.stack(lrs, axis=-1)
    ln = np.log(np.asarray(scales, float))
    lc = ln - ln.mean()
    h = np.sum((lrs - lrs.mean(axis=-1, keepdims=True)) * lc, axis=-1) / np.sum(lc**2)
    return np.where(np.isfinite(lrs).all(axis=-1), h, np.nan)


def h_local(C: np.ndarray, W: int, kind: str = "dfa") -> np.ndarray:
    """[T, N] H_local held between 15-minute updates; the value at minute t uses returns ending at the close of t."""
    T, N = C.shape
    r = np.diff(np.log(C), axis=0)                    # r[i-1] = return ending at close of minute i
    out = np.full((T, N), np.nan)
    ev = [t for t in range(T) if t % STEP == 0 and t >= W]
    if not ev:
        return out
    win = np.stack([r[t - W:t].T for t in ev])        # [E, N, W] returns ending at close of minute t
    f = dfa_h if kind == "dfa" else rs_h
    h = f(win, SCALES[W])                             # [E, N]
    for k, t in enumerate(ev):
        end = ev[k + 1] if k + 1 < len(ev) else T
        out[t:end] = h[k]
    return out


def mc_noise(draws: int = 2000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for W in WINDOWS:
        x = rng.standard_normal((draws, W))
        hd, hr = dfa_h(x, SCALES[W]), rs_h(x, SCALES[W])
        out[W] = {"dfa_mean": float(hd.mean()), "dfa_sd": float(hd.std()), "dfa_p05": float(np.percentile(hd, 5)),
                  "dfa_p95": float(np.percentile(hd, 95)), "rs_mean": float(hr.mean()), "rs_sd": float(hr.std())}
    return out


def _load():
    panel = pd.read_parquet(OUT / "panel.parquet")
    panel["fri"] = pd.to_datetime(panel.fri).dt.date
    panel = ws.with_sd_sigma(panel)
    syms = wr.mm_universe(panel)
    cal = json.loads((OUT / "calib.json").read_text(encoding="utf-8"))
    sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    return panel, syms, cal, sel, wr.lot_info()


def _dstrat(cal: dict, k: float, bk) -> wr.Strat:
    return wr.strat_set(cal, k, bk.aclass)["D"]


def _rows(fri, bk, name, r, extra=None):
    out = []
    for j, s in enumerate(bk.syms):
        out.append({"fri": fri, "segment": ws.segment(fri), "strat": name, "symbol": s, "net": float(r["net"][j]),
                    "fills": float(r["fills"][j]), "mk15": float(r["mk"][15][j]), "lot_usd": float(bk.lot[j] * bk.C[-1, j]),
                    **(extra or {})})
    return out


def run() -> dict:
    panel, syms, cal, sel, li = _load()
    k = float(sel["k_star"])
    p = ws.eligible(panel)
    frs = sorted(p.fri.unique())
    ins = [f for f in frs if f < ws.CUTOFF]
    res: dict = {"noise_iid": mc_noise()}
    # ---- pass 1 (llm_in_sample): pooled H_local distribution per W, then the 12-candidate selection
    books, hcache = {}, {}
    for fri in frs:
        bk = wr.build_book(fri, syms, panel, li)
        if bk is None:
            continue
        books[fri] = bk
        hcache[fri] = {W: h_local(bk.C, W) for W in WINDOWS}
    pooled = {W: np.concatenate([hcache[f][W][::STEP].ravel() for f in ins if f in hcache]) for W in WINDOWS}
    pooled = {W: v[np.isfinite(v)] for W, v in pooled.items()}
    thr = {W: {q: float(np.quantile(pooled[W], q)) for q in QUANTS} for W in WINDOWS}
    res["insample_H_dist"] = {W: {"mean": float(v.mean()), "sd": float(v.std()), "p10": float(np.percentile(v, 10)),
                                  "p50": float(np.median(v)), "p90": float(np.percentile(v, 90)), "n": int(len(v))}
                              for W, v in pooled.items()}
    res["thresholds"] = thr
    rows = []
    for fri in ins:
        if fri not in books:
            continue
        bk = books[fri]
        D = _dstrat(cal, k, bk)
        rows += _rows(fri, bk, "D", wr.simulate(bk, D))
        for W in WINDOWS:
            for q in QUANTS:
                g = hcache[fri][W] >= thr[W][q]
                st = wr.Strat("DH", D.center, D.k_bid, D.k_ask, gate=np.nan_to_num(g, nan=0).astype(bool))
                rows += _rows(fri, bk, f"DH_{W}_{q}", wr.simulate(bk, st), {"W": W, "q": q})
    cand = pd.DataFrame(rows)
    scores = cand.groupby("strat").net.mean().sort_values(ascending=False)
    res["selection_scores"] = scores.to_dict()
    best = scores.drop("D").idxmax()
    W_s, q_s = int(best.split("_")[1]), float(best.split("_")[2])
    res["chosen"] = {"W": W_s, "q": q_s, "theta": thr[W_s][q_s], "n_candidates": len(QUANTS) * len(WINDOWS)}
    res["insample_H_quintiles"] = [float(x) for x in np.quantile(pooled[W_s], [0.2, 0.4, 0.6, 0.8])]
    # ---- pass 2: all weekends, D / DH (reduce) / DH pause, fill-level log with H at the decision minute
    rows, flog = [], []
    for fri, bk in books.items():
        D = _dstrat(cal, k, bk)
        hD = hcache[fri][W_s]
        hR = h_local(bk.C, W_s, "rs")
        g = np.nan_to_num(hD >= thr[W_s][q_s], nan=0).astype(bool)
        for name, st in (("D", D), ("DH", wr.Strat("DH", D.center, D.k_bid, D.k_ask, gate=g)),
                         ("DHpause", wr.Strat("DHp", D.center, D.k_bid, D.k_ask, gate=g, gate_mode="pause"))):
            r = wr.simulate(bk, st)
            rows += _rows(fri, bk, name, r)
            for (m, j, side, mk15) in r["fill_log"]:
                flog.append({"fri": fri, "segment": ws.segment(fri), "strat": name, "symbol": bk.syms[j],
                             "aclass": bk.aclass[j], "side": side, "mk15": mk15, "H": hD[m - 1, j], "H_rs": hR[m - 1, j]})
        rows += _rows(fri, bk, "gate_on_share", {"net": np.nanmean(g, axis=0), "fills": np.zeros(len(bk.syms)),
                                                  "mk": {15: np.zeros(len(bk.syms))}})
    rep = pd.DataFrame(rows)
    fl = pd.DataFrame(flog)
    rep.to_parquet(OUT / "hurst_replay.parquet", index=False)
    fl.to_parquet(OUT / "hurst_fills.parquet", index=False)
    # ---- per-symbol in-sample weekend H (H-WKMM-17)
    hs = {}
    for fri in ins:
        if fri not in books:
            continue
        bk = books[fri]
        r = np.diff(np.log(bk.C), axis=0).T
        h = dfa_h(r, SCALES_FULL)
        for j, s in enumerate(bk.syms):
            if np.isfinite(h[j]):
                hs.setdefault(s, []).append(float(h[j]))
    sym_h = {s: float(np.mean(v)) for s, v in hs.items() if len(v) >= 3}
    res["symbol_H_insample"] = dict(sorted(sym_h.items(), key=lambda kv: kv[1]))
    (OUT / "hurst.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def evaluate() -> dict:
    res = json.loads((OUT / "hurst.json").read_text(encoding="utf-8"))
    rep = pd.read_parquet(OUT / "hurst_replay.parquet")
    fl = pd.read_parquet(OUT / "hurst_fills.parquet")
    rep["fri"] = pd.to_datetime(rep.fri).dt.date
    fl["fri"] = pd.to_datetime(fl.fri).dt.date
    out: dict = {"seg": {}}
    rng = np.random.default_rng(3)
    hq = res["insample_H_quintiles"]          # pooled in-sample H_local quintiles (all decision points), as registered
    pooled_edges = [-np.inf, *hq, np.inf]
    for seg in ("llm_in_sample", "clean_holdout", "pooled"):
        q = rep if seg == "pooled" else rep[rep.segment == seg]
        f = fl if seg == "pooled" else fl[fl.segment == seg]
        hs: dict = {}
        summ = {}
        for s in ("D", "DH", "DHpause"):
            r = q[q.strat == s]
            w = r.groupby("fri").net.mean()
            nf = r.fills.sum()
            summ[s] = {**ws.nw_mean(w.values), "fills_per_symwk": float(r.fills.mean()),
                       "mk15_per_fill": float(r.mk15.sum() / nf) if nf else np.nan,
                       "net_bp_per_fill": float((r.net / r.lot_usd).sum() * 1e4 / nf) if nf else np.nan}
        summ["gate_on_share"] = float(q[q.strat == "gate_on_share"].net.mean())
        hs["summary"] = summ
        # H15
        d = (q[q.strat == "DH"].groupby("fri").net.mean() - q[q.strat == "D"].groupby("fri").net.mean()).dropna()
        m = ws.nw_mean(d.values)
        p_net = ws.p_upper(m["t"], m["n"])
        fd, fh = f[f.strat == "D"], f[f.strat == "DH"]
        wks = sorted(set(fd.fri) | set(fh.fri))
        sh = fh.groupby("fri").mk15.agg(["sum", "count"]).reindex(wks, fill_value=0)
        sd_ = fd.groupby("fri").mk15.agg(["sum", "count"]).reindex(wks, fill_value=0)
        md = sh["sum"].sum() / max(sh["count"].sum(), 1) - sd_["sum"].sum() / max(sd_["count"].sum(), 1)
        wmat = rng.multinomial(len(wks), np.ones(len(wks)) / len(wks), size=2000)   # weekend bootstrap weights
        with np.errstate(invalid="ignore", divide="ignore"):
            boots = (wmat @ sh["sum"].values) / (wmat @ sh["count"].values) - (wmat @ sd_["sum"].values) / (wmat @ sd_["count"].values)
        boots = boots[np.isfinite(boots)]
        p_mk = float(np.mean(boots <= 0))
        n = m["n"]
        if n < 8:
            v = "inconclusive"
        elif m["mean"] < 0:
            v = "contradicts"
        elif p_net < 0.05 and md > 0 and p_mk < 0.05:
            v = "supports"
        else:
            v = "inconclusive"
        hs["H-WKMM-15"] = {**m, "p_net": p_net, "mk15_diff_bp": float(md), "p_mk": p_mk, "p_one": max(p_net, p_mk),
                           "verdict": v}
        # H16 fill-level slope
        ff = fd.dropna(subset=["H"])
        r16 = ws.cluster_ols(ff.mk15.values, ff.H.values, ff.fri.astype(str).values)
        ffr = fd.dropna(subset=["H_rs"])
        r16rs = ws.cluster_ols(ffr.mk15.values, ffr.H_rs.values, ffr.fri.astype(str).values)
        p16 = ws.p_lower(r16["t"], r16["g"])
        v = "inconclusive" if r16["g"] < 8 else ("contradicts" if r16["slope"] > 0 else ("supports" if p16 < 0.05 else "inconclusive"))
        ff = ff.assign(bucket=pd.cut(ff.H, pooled_edges, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"]))
        bt = []
        for b, g in ff.groupby("bucket", observed=True):
            wk = g.groupby("fri").mk15.agg(["sum", "count"])
            mean = g.mk15.mean()
            # weekend-clustered SE of a ratio mean (linearisation)
            e = wk["sum"] - mean * wk["count"]
            se = float(np.sqrt(np.sum(e**2)) / wk["count"].sum()) if len(wk) > 1 else np.nan
            bt.append({"bucket": str(b), "H_range": f"{g.H.min():.3f}..{g.H.max():.3f}", "n_fills": int(len(g)),
                       "mk15_bp": float(mean), "se": se, "weekends": int(len(wk))})
        hs["H-WKMM-16"] = {**r16, "p_one": p16, "verdict": v, "rs_check": r16rs, "buckets": bt,
                           "undefined_H_fills": int(fd.H.isna().sum()), "fills": int(len(fd))}
        out["seg"][seg] = hs
    # H17 (holdout only)
    symh = res["symbol_H_insample"]
    ranked = sorted(symh, key=symh.get)
    t3 = len(ranked) // 3
    low, high = set(ranked[:t3]), set(ranked[-t3:])
    q = rep[(rep.segment == "clean_holdout") & (rep.strat == "D")]
    d = (q[q.symbol.isin(low)].groupby("fri").net.mean() - q[q.symbol.isin(high)].groupby("fri").net.mean()).dropna()
    m = ws.nw_mean(d.values)
    p17 = ws.p_upper(m["t"], m["n"])
    persym = q.groupby("symbol").net.mean()
    common = [s for s in ranked if s in persym.index]
    from scipy.stats import spearmanr
    rho = spearmanr([symh[s] for s in common], [persym[s] for s in common]) if len(common) > 5 else None
    v = "inconclusive" if m["n"] < 8 else ("contradicts" if m["mean"] < 0 else ("supports" if p17 < 0.05 else "inconclusive"))
    out["H-WKMM-17"] = {**m, "p_one": p17, "verdict": v, "n_ranked": len(ranked), "low": sorted(low), "high": sorted(high),
                        "spearman_rho_H_vs_net": float(rho.statistic) if rho is not None else None,
                        "spearman_p": float(rho.pvalue) if rho is not None else None, "n_common": len(common),
                        "low_mean_net": float(q[q.symbol.isin(low)].net.mean()), "high_mean_net": float(q[q.symbol.isin(high)].net.mean())}
    out["chosen"] = res["chosen"]
    out["noise_iid"] = res["noise_iid"]
    out["insample_H_dist"] = res["insample_H_dist"]
    out["selection_scores"] = res["selection_scores"]
    (OUT / "hurst_eval.json").write_text(json.dumps(out, indent=1, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o)), encoding="utf-8")
    return out


def record_all() -> dict:
    """Holm over the 19-id family (16 recorded WKMM/WKMM_b ids + 15..17) within each segment; record 15..17."""
    from ai_trader.research.hypotheses import record, results
    from ai_trader.research.wkmm_report import _clean
    ev = json.loads((OUT / "hurst_eval.json").read_text(encoding="utf-8"))
    prior = [r for r in results() if r["id"].startswith("H-WKMM-") and r["id"] not in ("H-WKMM-13", "H-WKMM-14")]
    fin = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        ps = {r["id"]: (r["metrics"].get("p_one") if isinstance(r["metrics"].get("p_one"), (int, float)) else np.nan)
              for r in prior if r["segment"] == seg}
        new = {"H-WKMM-15": ev["seg"][seg]["H-WKMM-15"], "H-WKMM-16": ev["seg"][seg]["H-WKMM-16"]}
        if seg == "clean_holdout":
            new["H-WKMM-17"] = ev["H-WKMM-17"]
        for h, d in new.items():
            ps[h] = d["p_one"] if d["p_one"] is not None and np.isfinite(d["p_one"]) else np.nan
        hp = ws.holm(ps)
        fin[seg] = {}
        for h, d in new.items():
            v = d["verdict"]
            if v == "supports" and not hp.get(h, np.nan) < 0.05:
                v = "inconclusive"
            fin[seg][h] = {"verdict": v, "raw_verdict": d["verdict"], "p_one": d["p_one"], "p_holm": hp.get(h)}
    fin["pooled"] = {}
    for h in ("H-WKMM-15", "H-WKMM-16"):
        a, b = fin["llm_in_sample"][h]["verdict"], fin["clean_holdout"][h]["verdict"]
        fin["pooled"][h] = {"verdict": "supports" if a == b == "supports" else ("contradicts" if b == "contradicts" or (a == "contradicts" and b != "supports") else "inconclusive"),
                            "llm_in_sample": a, "clean_holdout": b}
    note = "WKMM_d 2026-12-12; Holm over 19 ids per segment; research/reports/wkmm_2026-12-12.md section 'Hurst follow-up'"
    for seg in ("llm_in_sample", "clean_holdout", "pooled"):
        for h, f in fin[seg].items():
            src = ev["H-WKMM-17"] if h == "H-WKMM-17" else ev["seg"][seg][h]
            met = _clean({k: v for k, v in src.items() if not isinstance(v, (dict, list))})
            met.update(_clean(f))
            met["chosen"] = ev["chosen"]
            record(h, seg, f["verdict"], met, note=note, data="data/research/wkmm/hurst_eval.json")
    (OUT / "hurst_verdicts.json").write_text(json.dumps(_clean(fin), indent=1), encoding="utf-8")
    return fin


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval", "record"])
    a = ap.parse_args(argv)
    if a.cmd == "run":
        r = run()
        print(json.dumps({k: r[k] for k in ("noise_iid", "insample_H_dist", "thresholds", "selection_scores", "chosen")}, indent=1, default=str))
    elif a.cmd == "eval":
        print(json.dumps(evaluate(), indent=1, default=str))
    else:
        print(json.dumps(record_all(), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
