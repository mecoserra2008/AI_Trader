"""H-FCAP-2: reduced FUNDR-F1 (F1-lite) vs Markov persistence for the 72h pin-aware own-decile funding regime, on broad-panel
perps outside FUNDR's L20. Block FCAP (00a45f7).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name fcap_f2 -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.fcap.fcap2
"""

from __future__ import annotations

import gc
import math
import warnings

import numpy as np
import polars as pl

from ai_trader.research.fcap import common as C
from ai_trader.research.fcap import data as D
from ai_trader.research.fundr.data import L20, latest_known, r8_series, trailing_pct, window_mean

H4 = 4 * C.H1
HZ = 18                      # 72 h in 4h closes
FEATS = ["pct", "in_side", "dpct24", "dloi24", "dloi24_na", "r24z", "tsign"]


def bars4h(h: pl.DataFrame) -> pl.DataFrame:
    """4h blocks from by1h hourly bars: close = last hourly close, all 4 hours present; close time = block end."""
    return (h.with_columns((pl.col("ts") // H4).alias("blk"))
            .group_by("blk").agg(pl.col("close").last(), pl.len().alias("nh"), pl.col("ts").max().alias("last"))
            .filter((pl.col("nh") == 4) & (pl.col("last") == pl.col("blk") * H4 + 3 * C.H1))
            .with_columns(((pl.col("blk") + 1) * H4).alias("cms")).sort("cms"))


def perp_features(sym: str) -> pl.DataFrame:
    pf, pb = D.ALTF / f"{sym}.parquet", D.BY1H / f"{sym}.parquet"
    if not (pf.exists() and pb.exists()):
        return pl.DataFrame()
    f = pl.read_parquet(pf).sort("ts").unique("ts", keep="last").sort("ts")
    h = pl.read_parquet(pb, columns=["ts", "close", "oi"]).sort("ts").unique("ts", keep="last").sort("ts")
    b = bars4h(h)
    if b.height < 400 or f.height < 135:
        return pl.DataFrame()
    cms = b["cms"].to_numpy().astype(np.int64)
    cl = b["close"].to_numpy().astype(float)
    ev = f["ts"].to_numpy().astype(np.int64)
    rate = f["rate"].to_numpy().astype(float)
    r8 = r8_series(ev, rate)
    f24 = window_mean(ev, ev, r8, cms, 24)
    # pin rule: every settlement in (t - 24 h, t] printed exactly the pin (rate x 8 / interval == 0.0001 to 1e-12)
    lo = np.searchsorted(ev, cms - 24 * C.H1, side="right")
    hi = np.searchsorted(ev, cms, side="right")
    offpin = np.r_[0, np.cumsum(np.abs(r8 - C.PIN8) > 1e-12)]
    pinned = (hi > lo) & ((offpin[hi] - offpin[lo]) == 0)
    j = latest_known(ev, cms)
    stale = (j < 0) | (cms - ev[np.maximum(j, 0)] > 2 * C.DAY)
    f24[stale] = np.nan
    pct = trailing_pct(cms, f24, 90)
    # OI known at ts + 4 h (LIFE / CASCADE convention)
    oi = h.drop_nulls("oi")
    okn, ov = oi["ts"].to_numpy().astype(np.int64) + 4 * C.H1, oi["oi"].to_numpy().astype(float)
    if len(ov):
        a, bb = latest_known(okn, cms), latest_known(okn, cms - 24 * C.H1)
        with np.errstate(all="ignore"):
            dloi = np.log(np.where(a >= 0, ov[np.maximum(a, 0)], np.nan)) - np.log(np.where(bb >= 0, ov[np.maximum(bb, 0)], np.nan))
        dloi[(a < 0) | (bb < 0) | ~np.isfinite(dloi)] = np.nan
    else:
        dloi = np.full(len(cms), np.nan)
    # returns on the 4h grid (by close time; gaps leave NaN)
    idx = {int(t): i for i, t in enumerate(cms)}

    def back(k: int) -> np.ndarray:
        jj = np.array([idx.get(int(t - k * H4), -1) for t in cms])
        return np.where(jj >= 0, cl[np.maximum(jj, 0)], np.nan)

    lr1 = np.log(cl / back(1))
    vol = pl.Series(lr1).rolling_std(180, min_samples=90).to_numpy()
    with np.errstate(all="ignore"):
        r24z = np.clip(np.log(cl / back(6)) / (vol * math.sqrt(6)), -5, 5)
        ts = np.sign(np.log(cl / back(180)))
    pct_prev = np.array([pct[idx[int(t - 6 * H4)]] if int(t - 6 * H4) in idx else np.nan for t in cms])
    fut = np.array([idx.get(int(t + HZ * H4), -1) for t in cms])
    pct_fut = np.where(fut >= 0, pct[np.maximum(fut, 0)], np.nan)
    pin_fut = np.where(fut >= 0, pinned[np.maximum(fut, 0)], False)
    df = pl.DataFrame({"sym": sym, "t": cms, "pct": pct, "pinned": pinned, "dpct24": pct - pct_prev, "dloi24": dloi, "r24z": r24z,
                       "tsign": np.nan_to_num(ts), "pct_fut": pct_fut, "pin_fut": pin_fut})
    return df.filter((pl.col("t") % (8 * C.H1) == 0) & pl.col("pct").is_not_nan() & pl.col("pct_fut").is_not_nan())


def build() -> pl.DataFrame:
    from ai_trader.research.life.data import tradfi_symbols

    tf = tradfi_symbols()
    rows = []
    for pf in sorted(D.ALTF.glob("*.parquet")):
        s = pf.stem
        if s in L20 or s in tf:
            continue
        r = perp_features(s)
        if r.height:
            rows.append(r)
        gc.collect()
    P = pl.concat(rows).sort("t", "sym")
    P.write_parquet(C.out("f2_panel.parquet"))
    return P


def design(P: pl.DataFrame, side: str, pin_rule: bool = True) -> tuple[np.ndarray, np.ndarray]:
    p = P["pct"].to_numpy()
    pin = P["pinned"].to_numpy() if pin_rule else np.zeros(len(p), bool)
    pf = P["pct_fut"].to_numpy()
    pinf = P["pin_fut"].to_numpy() if pin_rule else np.zeros(len(p), bool)
    if side == "bottom":
        ind, y = (p <= 0.10) & ~pin, (pf <= 0.10) & ~pinf
    else:
        ind, y = (p >= 0.90) & ~pin, (pf >= 0.90) & ~pinf
    oi = P["dloi24"].to_numpy()
    X = np.column_stack([p, ind.astype(float), np.nan_to_num(P["dpct24"].to_numpy()), np.nan_to_num(oi), np.isnan(oi).astype(float),
                         np.nan_to_num(P["r24z"].to_numpy()), P["tsign"].to_numpy()])
    return X, y.astype(float)


def walk(P: pl.DataFrame, pin_rule: bool = True) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    t = P["t"].to_numpy()
    seg = np.where((t >= C.F2_IS[0]) & (t <= C.F2_IS[1]), "IS", np.where((t >= C.F2_HO[0]) & (t <= C.F2_HO[1]), "HO", ""))
    R = C.F2_REFITS + [C.F2_HO[1] + 1]
    br_m, br_k = np.zeros(len(t)), np.zeros(len(t))
    scored = np.zeros(len(t), bool)
    res = {"sides": {}}
    for side in ("bottom", "top"):
        X, y = design(P, side, pin_rule)
        cur = X[:, 1] > 0.5
        pm, pk = np.full(len(t), np.nan), np.full(len(t), np.nan)
        coefs = []
        for r0, r1 in zip(R[:-1], R[1:]):
            tr = t + C.F2_H <= r0
            te = (t >= r0) & (t < r1) & (seg != "")
            if te.sum() == 0:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lr = LogisticRegression(C=1.0, max_iter=3000).fit((X[tr] - mu) / sd, y[tr])
            pm[te] = lr.predict_proba((X[te] - mu) / sd)[:, 1]
            p1 = y[tr & cur].mean() if (tr & cur).any() else y[tr].mean()
            p0 = y[tr & ~cur].mean()
            pk[te] = np.where(cur[te], p1, p0)
            coefs.append({"R": int(r0), "n_train": int(tr.sum()), "coef": [float(c) for c in lr.coef_[0]], "markov": [float(p0), float(p1)]})
        ok = np.isfinite(pm)
        br_m[ok] += (pm[ok] - y[ok]) ** 2
        br_k[ok] += (pk[ok] - y[ok]) ** 2
        scored |= ok
        o = {"coefs": coefs, "features": FEATS}
        for nm, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            m = ok & (seg == lab)
            o[nm] = {"n": int(m.sum()), "base_rate": float(y[m].mean()), "brier_model": float(np.mean((pm[m] - y[m]) ** 2)),
                     "brier_markov": float(np.mean((pk[m] - y[m]) ** 2)), "auc_model": float(roc_auc_score(y[m], pm[m])),
                     "auc_markov": float(roc_auc_score(y[m], pk[m])), "share_in_side_now": float(cur[m].mean())}
            o[nm]["skill"] = 1 - o[nm]["brier_model"] / o[nm]["brier_markov"]
        res["sides"][side] = o
    for nm, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        m = scored & (seg == lab)
        g = pl.DataFrame({"t": t[m], "d": (br_k - br_m)[m]}).group_by("t").agg(pl.col("d").mean()).sort("t")
        res[nm] = {"dm": C.dm(g["d"].to_numpy(), 9), "origins": int(g.height), "perp_origins": int(m.sum()),
                   "perps": int(P.filter(pl.Series(m))["sym"].n_unique()), "brier_model": float(br_m[m].mean()), "brier_markov": float(br_k[m].mean())}
    return res


def run() -> dict:
    P = build() if not C.out("f2_panel.parquet").exists() else pl.read_parquet(C.out("f2_panel.parquet"))
    res = {"primary": walk(P, True), "no_pin_rule": walk(P, False),
           "pinned_share": float(P["pinned"].mean()), "perps": int(P["sym"].n_unique()), "rows": P.height}
    C.save("fcap2.json", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    print(json.dumps(C.jsonable({k: {s: {kk: r[k][s]["dm"][kk] for kk in ("mean_d", "t_hln", "p_gt", "n")} | {"bm": r[k][s]["brier_model"], "bk": r[k][s]["brier_markov"], "perps": r[k][s]["perps"]}
                                     for s in ("llm_in_sample", "clean_holdout")} for k in ("primary", "no_pin_rule")} | {"pinned_share": r["pinned_share"]}), indent=1))
