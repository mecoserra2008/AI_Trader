"""ALTWK_b: 92-variant grid validated with purged + embargoed k-fold, CPCV, anchored / rolling walk-forward and the final
knowledge-cutoff holdout (H-ALTWK-CV1..CV4, research/hypotheses_pending/ALTWK_b.yaml).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.altwk_cv grid     -> data/research/altwk/cv/{weekly,trades}.parquet
    ... cv        schemes + metrics + figures -> data/research/altwk/cv/cv.json, research/figures/altwk/*.png
    ... record    verdicts H-ALTWK-CV1..CV4 (once)

Every parameter (variant) is selected inside the training weekends only (highest annualised Sharpe of weekend net P&L at
1x cost, ties by lower turnover). The weekend is the unit: each trade opens and closes inside one Fri 20:00 -> Sun 20:00 ET
window, so purging is automatic; an embargo of one weekend on each side of a test block is applied anyway.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from datetime import date

import numpy as np
import polars as pl

from ai_trader.research import altwk_core as C
from ai_trader.research import altwk_data as D
from ai_trader.research import altwk_study as S

OUT = D.OUT / "cv"
FIG = D.ROOT / "research" / "figures" / "altwk"
LOG2, LOG3, LOG5 = math.log(2.0), math.log(3.0), math.log(5.0)


# ====================================================================== grid


def variants() -> list[dict]:
    v = []
    for side, thr, brk, new, hold in itertools.product((1, -1), (LOG2, LOG3, LOG5), (True, False), (False, True), (8, 16, 32)):
        v.append({"fam": "A", "side": side, "thr": thr, "brk": brk, "new": new, "hold": hold,
                  "id": f"A_{'L' if side > 0 else 'S'}_s{round(math.exp(thr))}_{'brk' if brk else 'any'}_{'new' if new else 'all'}_h{hold}"})
    for side, k, var in itertools.product((-1, 1), (3, 5, 10), ("max1h24", "r24")):
        v.append({"fam": "B", "side": side, "k": k, "var": var, "id": f"B_{'L' if side > 0 else 'S'}_k{k}_{var}"})
    for k, sc in itertools.product((3, 5), ("surge+trend", "trend", "surge", "-trend")):
        v.append({"fam": "C", "k": k, "score": sc, "id": f"C_k{k}_{sc}"})
    return v


CAPITAL = {"A": 5 * C.Q_USD}


def capital(v: dict) -> float:
    return {"A": C.MAX_POS * C.Q_USD, "B": v.get("k", 5) * C.Q_USD, "C": 2 * v.get("k", 3) * C.Q_USD}[v["fam"]]


def _hold_cols(h: int) -> tuple[str, str, str]:
    return {8: ("g8", "f8", "x8_ms"), 16: ("g4", "f4", "exit4_ms"), 32: ("g32", "f32", "x32_ms")}[h]


def sim_A(W: dict, v: dict) -> list[dict]:
    g_, f_, x_ = _hold_cols(v["hold"])
    out = []
    for wid, d in W.items():
        m = (d["surge"] >= v["thr"]) & (d["trend"] > 0) & (d["fill_ms"] < d["e_ms"])
        if v["brk"]:
            m &= d["brk"] == 1
        if v["new"]:
            m &= d["age_d"] < C.NEW_D
        idx = np.nonzero(m)[0]
        open_: dict[int, int] = {}
        for i in idx:
            cm_ = d["close_ms"][i]
            open_ = {s: x for s, x in open_.items() if x > cm_}
            s = d["sym"][i]
            if s in open_ or len(open_) >= C.MAX_POS:
                continue
            open_[s] = d[x_][i]
            out.append({"wid": wid, "sym": int(s), "side": v["side"], "gross": v["side"] * float(d[g_][i]), "cs": float(d["cost_side"][i]),
                        "nside": 2, "fund": v["side"] * float(d[f_][i]), "hold_h": (d[x_][i] - d["fill_ms"][i]) / C.H1})
    return out


def sim_B(W: dict, v: dict) -> list[dict]:
    out = []
    for wid, d in W.items():
        m = (d["bar"] == 0) & np.isfinite(d[v["var"]])
        idx = np.nonzero(m)[0]
        if len(idx) < v["k"]:
            continue
        top = idx[np.argsort(-d[v["var"]][idx], kind="stable")[: v["k"]]]
        for i in top:
            out.append({"wid": wid, "sym": int(d["sym"][i]), "side": v["side"], "gross": v["side"] * float(d["gE"][i]), "cs": float(d["cost_side"][i]),
                        "nside": 2, "fund": v["side"] * float(d["fE"][i]), "hold_h": (d["e_ms"][i] - d["fill_ms"][i]) / C.H1})
    return out


def sim_C(W: dict, v: dict) -> list[dict]:
    out, k = [], v["k"]
    for wid, d in W.items():
        legs_by_block = []
        for b in range(0, 192, 16):
            idx = np.nonzero((d["bar"] == b) & np.isfinite(d["surge"]) & np.isfinite(d["trend"]))[0]
            if len(idx) < 2 * k:
                legs_by_block.append({})
                continue
            rs, rt = C.rank_gauss(d["surge"][idx].astype(float)), C.rank_gauss(d["trend"][idx].astype(float))
            sc = {"surge+trend": rs + rt, "trend": rt, "surge": rs, "-trend": -rt}[v["score"]]
            o = idx[np.argsort(-sc, kind="stable")]
            legs = {(int(d["sym"][i]), 1): i for i in o[:k]}
            legs.update({(int(d["sym"][i]), -1): i for i in o[-k:]})
            legs_by_block.append(legs)
        prev: set = set()
        for j, legs in enumerate(legs_by_block):
            nxt = legs_by_block[j + 1] if j + 1 < len(legs_by_block) else {}
            for key, i in legs.items():
                n = (key not in prev) + (key not in nxt)
                out.append({"wid": wid, "sym": key[0], "side": key[1], "gross": key[1] * float(d["g4"][i]), "cs": float(d["cost_side"][i]),
                            "nside": int(n), "fund": key[1] * float(d["f4"][i]), "hold_h": (d["exit4_ms"][i] - d["fill_ms"][i]) / C.H1})
            prev = set(legs)
    return out


def grid() -> dict:
    sig = S.load_signals(grid=True)
    cm = S._cost_model(1.0)
    syms = sig["symbol"].unique().sort().to_list()
    code = {s: i for i, s in enumerate(syms)}
    sig = sig.with_columns(sym=pl.col("symbol").replace_strict(code, return_dtype=pl.Int32),
                           cost_side=pl.Series(cm.per_side(sig["turn24"].to_numpy().astype(float), sig["sigma_d"].to_numpy().astype(float))))
    cols = ["bar", "close_ms", "fill_ms", "e_ms", "exit4_ms", "x8_ms", "x32_ms", "g4", "g8", "g32", "gE", "f4", "f8", "f32", "fE", "age_d",
            "surge", "trend", "brk", "max1h24", "r24", "sym", "cost_side"]
    W = {}
    for (wid,), g in sig.sort(["wid", "bar", "surge"], descending=[False, False, True]).group_by(["wid"], maintain_order=True):
        W[wid] = {c: g[c].to_numpy() for c in cols}
    del sig
    wids = [w.wid for w in C.windows(S.FIRST_W, S.LAST_W, "W")]
    weekly, trades = {}, []
    for v in variants():
        tr = {"A": sim_A, "B": sim_B, "C": sim_C}[v["fam"]](W, v)
        t = pl.DataFrame(tr, schema={"wid": pl.Utf8, "sym": pl.Int32, "side": pl.Int8, "gross": pl.Float64, "cs": pl.Float64, "nside": pl.Int8,
                                     "fund": pl.Float64, "hold_h": pl.Float64})
        t = t.with_columns(var=pl.lit(v["id"]))
        trades.append(t)
        for mult in (1, 2):
            net = C.Q_USD * (t["gross"] - mult * t["cs"] * t["nside"].cast(pl.Float64) - t["fund"])
            per = dict(t.with_columns(net=net).group_by("wid").agg(pl.col("net").sum()).iter_rows())
            weekly[f"{v['id']}|x{mult}"] = [float(per.get(w, 0.0)) for w in wids]
    OUT.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"wid": wids, **weekly}).write_parquet(OUT / "weekly.parquet")
    pl.concat(trades).write_parquet(OUT / "trades.parquet")
    return {"variants": len(variants()), "weekends": len(wids)}


# ====================================================================== metrics


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return float(x.mean() / sd * math.sqrt(52)) if sd > 0 else (0.0 if x.mean() == 0 else float("nan"))


def metrics(wk: np.ndarray, wk2: np.ndarray, tr: pl.DataFrame | None, cap: float, n_trials: int, var_sr: float) -> dict:
    from scipy.stats import kurtosis, skew

    from ai_trader.research.econ_gate import deflated_sharpe

    wk = np.asarray(wk, float)
    T = len(wk)
    if T < 3:
        return {"n_weekends": T}
    sr = sharpe(wk)
    srw = sr / math.sqrt(52)
    se = math.sqrt((1 + 0.5 * srw ** 2) / T) * math.sqrt(52)
    down = wk[wk < 0]
    sortino = float(wk.mean() / math.sqrt(np.mean(np.minimum(wk, 0) ** 2)) * math.sqrt(52)) if len(down) else float("nan")
    cum = np.cumsum(wk)
    peak = np.maximum.accumulate(np.r_[0.0, cum])[1:]
    dd = cum - peak
    dur, cur = 0, 0
    for x in dd:
        cur = cur + 1 if x < 0 else 0
        dur = max(dur, cur)
    ann_ret = 52 * wk.mean() / cap
    ann_vol = math.sqrt(52) * wk.std(ddof=1) / cap
    eq_end = 1 + cum[-1] / cap
    cagr = float(eq_end ** (52 / T) - 1) if eq_end > 0 else -1.0
    mdd = float(dd.min())
    out = {"n_weekends": T, "sharpe": sr, "sharpe_se": se, "t_nw1": S.nw_t(wk, 1), "p_one": S.one_sided(S.nw_t(wk, 1)),
           "dsr": deflated_sharpe(wk, n_trials, var_sr, periods=52).get("dsr"), "sortino": sortino, "maxdd_usd": mdd,
           "maxdd_pct_cap": mdd / cap, "dd_dur_wk": int(dur), "calmar": float(ann_ret / (abs(mdd) / cap)) if mdd < 0 else float("nan"),
           "ann_ret": float(ann_ret), "ann_vol": float(ann_vol), "cagr": cagr, "mean_usd": float(wk.mean()), "total_usd": float(cum[-1]),
           "sharpe_2x": sharpe(wk2), "mean_usd_2x": float(np.mean(wk2))}
    if tr is not None and tr.height:
        pnl = C.Q_USD * (tr["gross"] - tr["cs"] * tr["nside"].cast(pl.Float64) - tr["fund"]).to_numpy()
        gross = C.Q_USD * tr["gross"].to_numpy()
        cost = C.Q_USD * (tr["cs"] * tr["nside"].cast(pl.Float64)).to_numpy()
        win, loss = pnl[pnl > 0], pnl[pnl <= 0]
        out.update({"trades": int(tr.height), "trades_per_wk": tr.height / T, "hit": float((pnl > 0).mean()),
                    "avg_win": float(win.mean()) if len(win) else 0.0, "avg_loss": float(loss.mean()) if len(loss) else 0.0,
                    "payoff": float(win.mean() / -loss.mean()) if len(win) and len(loss) and loss.mean() < 0 else float("nan"),
                    "trade_skew": float(skew(pnl)) if len(pnl) > 2 else float("nan"), "trade_kurt": float(kurtosis(pnl, fisher=False)) if len(pnl) > 3 else float("nan"),
                    "hold_h": float(tr["hold_h"].mean()), "notional_per_wk": float((tr["nside"].cast(pl.Float64).sum()) * C.Q_USD / T),
                    "exposure": float(tr["hold_h"].sum() * C.Q_USD / (cap * 48.0 * T)),
                    "cost_share_gross": float(cost.sum() / max(abs(gross.sum()), 1e-9)), "gross_usd_per_wk": float(gross.sum() / T),
                    "fund_usd_per_wk": float(-C.Q_USD * tr["fund"].sum() / T)})
    return out


# ====================================================================== schemes


def _select(M: np.ndarray, rows: np.ndarray, turnover: np.ndarray) -> int:
    sub = M[rows]
    sd = sub.std(axis=0, ddof=1)
    sr = np.where(sd > 0, sub.mean(axis=0) / np.where(sd > 0, sd, 1), -np.inf)
    best = np.flatnonzero(sr == sr.max())
    return int(best[np.argmin(turnover[best])])


def _embargo(test: np.ndarray, n: int, e: int = 1) -> np.ndarray:
    bad = np.zeros(n, dtype=bool)
    for t in test:
        bad[max(t - e, 0): t + e + 1] = True
    return np.flatnonzero(~bad)


def kfold_splits(n: int, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(_embargo(te, n), te) for te in np.array_split(np.arange(n), k)]


def cpcv(n: int, groups: int = 10, k_test: int = 2) -> tuple[list[tuple[np.ndarray, np.ndarray, tuple]], list[np.ndarray]]:
    G = np.array_split(np.arange(n), groups)
    splits = []
    for c in itertools.combinations(range(groups), k_test):
        te = np.concatenate([G[g] for g in c])
        splits.append((_embargo(te, n), te, c))
    return splits, G


def wf_splits(n: int, train: int, test: int, anchored: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    out, t = [], train
    while t < n:
        te = np.arange(t, min(t + test, n))
        tr = np.arange(0, t) if anchored else np.arange(t - train, t)
        out.append((tr, te))
        t += test
    return out


def pbo(M: np.ndarray, blocks: int = 16) -> dict:
    """CSCV PBO (Bailey et al. 2017) on a (T, K) matrix; blocks of contiguous weekends."""
    T, K = M.shape
    edges = np.linspace(0, T, blocks + 1).astype(int)
    parts = [np.arange(edges[i], edges[i + 1]) for i in range(blocks)]
    logits = []
    for c in itertools.combinations(range(blocks), blocks // 2):
        ins = np.concatenate([parts[i] for i in c])
        oos = np.setdiff1d(np.arange(T), ins)
        a = M[ins].mean(0) / np.maximum(M[ins].std(0, ddof=1), 1e-12)
        b = M[oos].mean(0) / np.maximum(M[oos].std(0, ddof=1), 1e-12)
        best = int(np.argmax(a))
        w = (np.sum(b < b[best]) + 0.5 * (np.sum(b == b[best]) - 1) + 1) / (K + 1)
        logits.append(math.log(w / (1 - w)))
    lg = np.array(logits)
    return {"pbo": float((lg <= 0).mean()), "median_logit": float(np.median(lg)), "n_splits": int(len(lg)), "K": int(K), "T": int(T), "blocks": blocks}


def run_cv() -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    W = pl.read_parquet(OUT / "weekly.parquet")
    T = pl.read_parquet(OUT / "trades.parquet")
    wids = W["wid"].to_list()
    vs = variants()
    vid = [v["id"] for v in vs]
    M1 = np.column_stack([W[f"{i}|x1"].to_numpy() for i in vid])
    M2 = np.column_stack([W[f"{i}|x2"].to_numpy() for i in vid])
    seg = np.array([C.windows(date.fromisoformat(w), date.fromisoformat(w))[0].segment for w in wids])
    IS, HO = np.flatnonzero(seg == "llm_in_sample"), np.flatnonzero(seg == "clean_holdout")
    n = len(IS)
    turn = np.array([T.filter(pl.col("var") == i).height for i in vid], dtype=float)
    srs_is = np.array([sharpe(M1[IS, j]) for j in range(len(vid))]) / math.sqrt(52)
    var_sr = float(np.nanvar(srs_is[np.isfinite(srs_is)], ddof=1))
    tr_by = {i: g for (i,), g in T.group_by(["var"])}
    fams = {"A": [j for j, v in enumerate(vs) if v["fam"] == "A"], "B": [j for j, v in enumerate(vs) if v["fam"] == "B"],
            "C": [j for j, v in enumerate(vs) if v["fam"] == "C"], "ALL": list(range(len(vs)))}
    schemes = {"K5": kfold_splits(n, 5), "K10": kfold_splits(n, 10), "WF-A26/4": wf_splits(n, 26, 4, True), "WF-A52/8": wf_splits(n, 52, 8, True),
               "WF-R26/4": wf_splits(n, 26, 4, False), "WF-R52/8": wf_splits(n, 52, 8, False)}
    cp_splits, G = cpcv(n)
    res: dict = {"n_is": int(n), "n_ho": int(len(HO)), "variants": len(vid), "var_sr_is": var_sr, "families": {}}
    FIG.mkdir(parents=True, exist_ok=True)

    def assemble(sub: np.ndarray, fam_cols: list[int], splits) -> tuple[np.ndarray, np.ndarray, list[int], list[np.ndarray], list[str]]:
        o1, o2, chosen, rows = [], [], [], []
        for tr_i, te_i in splits:
            j = fam_cols[_select(M1[IS][:, fam_cols], tr_i, turn[fam_cols])]
            o1.append(M1[IS[te_i], j])
            o2.append(M2[IS[te_i], j])
            chosen.append(j)
            rows.append(te_i)
        return np.concatenate(o1), np.concatenate(o2), chosen, rows, []

    def trades_of(chosen: list[int], rows: list[np.ndarray], base_idx: np.ndarray) -> pl.DataFrame:
        parts = []
        for j, te in zip(chosen, rows):
            ws = [wids[base_idx[t]] for t in te]
            parts.append(tr_by.get(vid[j], T.head(0)).filter(pl.col("wid").is_in(ws)))
        return pl.concat(parts) if parts else T.head(0)

    for fam, cols in fams.items():
        fr: dict = {"schemes": {}}
        curves = {}
        for name, sp in schemes.items():
            o1, o2, ch, rows, _ = assemble(None, cols, sp)
            tr = trades_of(ch, rows, IS)
            cap_s = float(np.average([capital(vs[j]) for j in ch], weights=[len(r) for r in rows]))   # capital of the books actually run
            m = metrics(o1, o2, tr, cap_s, len(vid), var_sr)
            m["chosen"] = dict(zip(*np.unique([vid[j] for j in ch], return_counts=True))) if ch else {}
            m["chosen"] = {k: int(v) for k, v in m["chosen"].items()}
            m["fold_sharpes"] = [sharpe(M1[IS[te], j]) for j, te in zip(ch, rows)]
            fr["schemes"][name] = m
            curves[name] = o1
        # CPCV: 9 paths; path p uses, for each group g, the p-th split that tests g
        occ = {g: [s for s, (_, _, c) in enumerate(cp_splits) if g in c] for g in range(len(G))}
        sel = [cols[_select(M1[IS][:, cols], tr_i, turn[cols])] for tr_i, _, _ in cp_splits]
        paths, paths2 = [], []
        for p in range(len(occ[0])):
            seq1, seq2 = [], []
            for g in range(len(G)):
                j = sel[occ[g][p]]
                seq1.append(M1[IS[G[g]], j])
                seq2.append(M2[IS[G[g]], j])
            paths.append(np.concatenate(seq1))
            paths2.append(np.concatenate(seq2))
        psr = np.array([sharpe(x) for x in paths])
        psr2 = np.array([sharpe(x) for x in paths2])
        med = int(np.argsort(psr)[len(psr) // 2])
        cap_cp = float(np.mean([capital(vs[j]) for j in sel]))
        cpm = metrics(paths[med], paths2[med], None, cap_cp, len(vid), var_sr)
        cpm.update({"path_sharpe_median": float(np.median(psr)), "path_sharpe_p05": float(np.percentile(psr, 5)),
                    "path_sharpe_p95": float(np.percentile(psr, 95)), "path_sharpe_2x_median": float(np.median(psr2)),
                    "n_paths": len(paths), "n_splits": len(cp_splits),
                    "chosen": {k: int(v) for k, v in zip(*np.unique([vid[j] for j in sel], return_counts=True))}})
        fr["schemes"]["CPCV"] = cpm
        curves["CPCV(median path)"] = paths[med]
        fr["pbo"] = pbo(M1[IS][:, cols], 16) if len(cols) > 1 else {}
        # FINAL: select on all in-sample weekends, read the holdout once
        jf = cols[_select(M1[IS][:, cols], np.arange(n), turn[cols])]
        trf = tr_by.get(vid[jf], T.head(0))
        cap_f = capital(vs[jf])
        fin = metrics(M1[HO, jf], M2[HO, jf], trf.filter(pl.col("wid").is_in([wids[i] for i in HO])), cap_f, len(vid), var_sr)
        fin["variant"] = vid[jf]
        fin_is = metrics(M1[IS, jf], M2[IS, jf], trf.filter(pl.col("wid").is_in([wids[i] for i in IS])), cap_f, len(vid), var_sr)
        fr["final"] = {"variant": vid[jf], "in_sample_fit": fin_is, "holdout": fin}
        res["families"][fam] = fr
        # figure: OOS equity + drawdown per scheme, and the FINAL variant across both segments
        fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=False, gridspec_kw={"height_ratios": [2, 1]})
        for name, x in curves.items():
            c = np.cumsum(x)
            ax[0].plot(c, lw=1, label=f"{name} (SR {sharpe(x):.2f})")
            ax[1].plot(c - np.maximum.accumulate(np.r_[0, c])[1:], lw=0.8)
        full = np.cumsum(M1[:, jf])
        ax[0].plot(full, "k--", lw=1.2, label=f"FINAL {vid[jf]} IS+HO")
        ax[0].axvline(len(IS) - 0.5, color="grey", lw=0.8)
        ax[0].set_title(f"ALTWK family {fam}: OOS weekend net P&L (USD, 1x cost); dashed = FINAL variant IS+HO", fontsize=9)
        ax[0].legend(fontsize=6, ncol=2)
        ax[1].set_ylabel("drawdown USD")
        ax[1].set_xlabel("weekend # (OOS order)")
        fig.tight_layout()
        fig.savefig(FIG / f"cv_{fam}.png", dpi=110)
        plt.close(fig)
    # fixed registered books S1..S4 for reference (same metrics, per segment; per-fold K5 Sharpe spread)
    tb = pl.read_parquet(D.OUT / "trades_backtest.parquet")
    fixed = {}
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={"height_ratios": [2, 1]})
    for b in ("S1", "S2", "S3", "S4"):
        t = tb.filter(pl.col("book") == b).with_columns(cs=pl.col("cost") / 2, nside=pl.lit(2, dtype=pl.Int8),
                                                        hold_h=pl.lit(None, dtype=pl.Float64))
        if b == "S4":
            t = t.with_columns(cs=pl.col("cost"), nside=pl.lit(1, dtype=pl.Int8))
        hold = {"S1": 4.0, "S2": 4.0, "S3": 48.0, "S4": 4.0}[b]
        t = t.with_columns(hold_h=pl.lit(hold))
        per = dict(t.group_by("wid").agg(pl.col("net_usd").sum()).iter_rows())
        per2 = dict(t.with_columns(n2=pl.col("net_usd") - pl.col("cost_usd")).group_by("wid").agg(pl.col("n2").sum()).iter_rows())
        x1 = np.array([per.get(w, 0.0) for w in wids])
        x2 = np.array([per2.get(w, 0.0) for w in wids])
        cap = {"S1": 5, "S2": 5, "S3": 5, "S4": 6}[b] * C.Q_USD
        fixed[b] = {}
        for sg, idx in (("llm_in_sample", IS), ("clean_holdout", HO)):
            ws = {wids[i] for i in idx}
            fixed[b][sg] = metrics(x1[idx], x2[idx], t.filter(pl.col("wid").is_in(list(ws))), cap, 4, var_sr)
        fixed[b]["K5_fold_sharpes"] = [sharpe(x1[IS][te]) for _, te in kfold_splits(n, 5)]
        c = np.cumsum(x1)
        ax[0].plot(c, lw=1, label=f"{b}")
        ax[1].plot(c - np.maximum.accumulate(np.r_[0, c])[1:], lw=0.8)
    ax[0].axvline(len(IS) - 0.5, color="grey", lw=0.8)
    ax[0].set_title("ALTWK fixed books S1..S4: weekend net P&L (USD, 1x cost); line = knowledge cutoff 2026-07-01")
    ax[0].legend(fontsize=7)
    ax[1].set_ylabel("drawdown USD")
    fig.tight_layout()
    fig.savefig(FIG / "fixed_books.png", dpi=110)
    plt.close(fig)
    res["fixed"] = fixed
    (OUT / "cv.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    r = json.loads((OUT / "cv.json").read_text(encoding="utf-8"))
    note = "ALTWK_b (research/reports/altwk_2026-12-18.md); 92-variant grid, selection inside training weekends; holdout read once"
    for fam, hid in (("A", "H-ALTWK-CV1"), ("B", "H-ALTWK-CV2"), ("C", "H-ALTWK-CV3"), ("ALL", "H-ALTWK-CV4")):
        f = r["families"][fam]
        k5, cp = f["schemes"]["K5"], f["schemes"]["CPCV"]
        ok_in = (k5["t_nw1"] > 1.645) and (cp["path_sharpe_median"] > 0) and (f["pbo"].get("pbo", 1.0) < 0.5)
        v_in = "supports" if ok_in else ("contradicts" if k5["mean_usd"] < 0 else "inconclusive")
        ho = f["final"]["holdout"]
        v_ho = "contradicts" if ho["mean_usd"] < 0 else ("supports" if ho["p_one"] < 0.05 else "inconclusive")
        sch = {k: {x: v.get(x) for x in ("sharpe", "t_nw1", "mean_usd", "sharpe_2x", "path_sharpe_median", "path_sharpe_p05", "path_sharpe_p95")}
               for k, v in f["schemes"].items()}
        rec(hid, "llm_in_sample", v_in, {"schemes": sch, "pbo": f["pbo"], "final_variant": f["final"]["variant"]}, note=note,
            data="data/research/altwk/cv/cv.json")
        rec(hid, "clean_holdout", v_ho, {"final": ho}, note=note, data="data/research/altwk/cv/cv.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid", "cv", "record"])
    a = ap.parse_args()
    r = {"grid": grid, "cv": run_cv, "record": record}[a.cmd]()
    if r is not None:
        print(json.dumps({k: v for k, v in r.items() if k not in ("families", "fixed")}, default=float))


if __name__ == "__main__":
    main()
