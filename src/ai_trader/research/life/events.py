"""H-LIFE-8 (day-30 trajectory -> 6-month delisting) and H-LIFE-6 (post-notice liquidity collapse) (registered ee63330).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 \
        --name life_ev -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.life.events
        -> data/research/life/events.json
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
from sklearn.linear_model import LogisticRegression

from ai_trader.research.life import common as C

BY1H = C.ROOT / "data" / "research" / "casclong" / "by1h"
L8_BASE = ["level"]
L8_FULL = ["level", "traj", "ddv1", "fund30", "fund_miss", "spot"]


def _fit_predict(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str]) -> np.ndarray:
    X = tr[feats].to_numpy(float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isfinite(X), X, med)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    m = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000).fit((X - mu) / sd, tr["y"].to_numpy(int))
    Xt = te[feats].to_numpy(float)
    Xt = np.where(np.isfinite(Xt), Xt, med)
    return m.predict_proba((Xt - mu) / sd)[:, 1]


def life8() -> dict:
    L = pd.read_parquet(C.out("listings.parquet"))
    n_all = len(L)
    L = L[~L["prior_notice"]].copy()
    L["q"] = pd.to_datetime(L["t30"], unit="ms").dt.to_period("Q")
    preds = []
    skipped = []
    for q in sorted(L["q"].unique()):
        q0 = int(q.start_time.tz_localize("UTC").value // 1_000_000)
        te = L[L["q"] == q]
        tr = L[L["t30"] + 182 * C.DAY < q0]
        if tr["y"].sum() < 10:
            skipped.append(str(q))
            continue
        preds.append(te.assign(p_base=_fit_predict(tr, te, L8_BASE), p_full=_fit_predict(tr, te, L8_FULL), train_events=int(tr["y"].sum())))
    P = pd.concat(preds, ignore_index=True)
    P["d"] = C.logloss(P["y"], P["p_base"]) - C.logloss(P["y"], P["p_full"])
    P.to_parquet(C.out("life8_rows.parquet"), index=False)
    out = {"listings_all": n_all, "listings_no_prior_notice": int(len(L)), "skipped_quarters": skipped, "scored": int(len(P))}
    for seg, k in (("llm_in_sample", P["t30"] <= C.ms(2025, 12, 31) + C.DAY - 1),
                   ("clean_holdout", (P["t30"] >= C.ms(2026, 1, 1)) & (P["t30"] <= C.ms(2026, 5, 27) + C.DAY - 1))):
        S = P[k]
        cm = C.cluster_mean(S["d"].to_numpy(), S["q"].astype(str).to_numpy())
        out[seg] = {"n": int(len(S)), "events": int(S["y"].sum()), "base_rate": float(S["y"].mean()) if len(S) else None,
                    "test": cm, "delong": C.delong(S["y"].to_numpy(), S["p_full"].to_numpy(), S["p_base"].to_numpy()) if len(S) else None,
                    "rel_full": C.reliability(S["y"].to_numpy(), S["p_full"].to_numpy(), bins=5) if S["y"].sum() > 0 else None,
                    "rel_base": C.reliability(S["y"].to_numpy(), S["p_base"].to_numpy(), bins=5) if S["y"].sum() > 0 else None,
                    "by_src": S.groupby("src")["y"].agg(["count", "sum"]).to_dict("index")}
    return out


def life6() -> dict:
    N = pd.read_parquet(C.out("notices.parquet"))
    N = N[N["kind"] == "perp"]
    have = {p.stem for p in BY1H.glob("*.parquet")}
    rows, excl = [], {"not_in_by1h": 0, "keeps_trading": 0, "short_post": 0, "no_pre": 0}
    for _, r in N.iterrows():
        s, kt = r["sym"], int(r["kt"])
        if s not in have:
            excl["not_in_by1h"] += 1
            continue
        h = pl.read_parquet(BY1H / f"{s}.parquet", columns=["ts", "high", "low", "qv"]).sort("ts")
        ts = h["ts"].to_numpy()
        after = ts[ts >= kt]
        last = int(after[-1]) if len(after) else None
        # last bar of the trading run that follows the notice (bars resuming after a gap > 3 d are a relisting)
        if last is not None:
            gaps = np.where(np.diff(after) > 3 * C.DAY)[0]
            if len(gaps):
                last = int(after[gaps[0]])
        if last is None or last > kt + 30 * C.DAY or last <= kt + 3 * C.DAY:
            excl["keeps_trading" if (last is not None and last > kt + 30 * C.DAY) else "short_post"] += 1
            continue
        pre = (ts >= kt - 30 * C.DAY) & (ts < kt)
        post = (ts >= kt + 3 * C.DAY) & (ts <= last)
        if post.sum() < 12:
            excl["short_post"] += 1
            continue
        if pre.sum() < 24:
            excl["no_pre"] += 1
            continue
        qv = h["qv"].to_numpy().astype(float)
        rg = np.log(np.maximum(h["high"].to_numpy(), 1e-300) / np.maximum(h["low"].to_numpy(), 1e-300))
        mq_pre, mq_post = np.median(qv[pre]), np.median(qv[post])
        mr_pre, mr_post = np.median(rg[pre]), np.median(rg[post])
        if mq_pre <= 0 or mr_pre <= 0:
            excl["no_pre"] += 1
            continue
        rows.append({"sym": s, "kt": kt, "day": kt // C.DAY, "last": last, "post_hours": int(post.sum()),
                     "turn_ratio": mq_post / mq_pre, "range_ratio": (mr_post / mr_pre) if mr_post > 0 else np.nan})
    E = pd.DataFrame(rows)
    E["lt"] = np.log(np.maximum(E["turn_ratio"], 1e-12))
    E["lr"] = np.log(E["range_ratio"])
    E.to_parquet(C.out("life6_rows.parquet"), index=False)
    out = {"events": int(len(E)), "excluded": excl}
    for seg, k in (("llm_in_sample", (E["kt"] >= C.BY1H_START) & (E["kt"] < C.CUT)), ("clean_holdout", (E["kt"] >= C.CUT) & (E["kt"] <= C.SCRAPE_END))):
        S = E[k]
        B = S.groupby("day").agg(lt=("lt", "mean"), lr=("lr", "mean"))
        res = {"events": int(len(S)), "batches": int(len(B))}
        if len(B) >= 5:
            x = B["lt"].to_numpy() - np.log(0.30)
            w = stats.wilcoxon(x, alternative="less")
            w2 = stats.wilcoxon(x, alternative="greater")
            xr = B["lr"].dropna().to_numpy() - np.log(2.0)
            wr = stats.wilcoxon(xr, alternative="greater")
            res.update({"median_turn_ratio": float(S["turn_ratio"].median()), "median_batch_lt": float(B["lt"].median()),
                        "p_reg": float(w.pvalue), "p_opp": float(w2.pvalue),
                        "share_events_below_0.30": float((S["turn_ratio"] < 0.30).mean()),
                        "quartiles_turn_ratio": [float(v) for v in S["turn_ratio"].quantile([0.25, 0.5, 0.75])],
                        "median_range_ratio": float(S["range_ratio"].median()), "range_p_gt2": float(wr.pvalue),
                        "quartiles_range_ratio": [float(v) for v in S["range_ratio"].quantile([0.25, 0.5, 0.75])],
                        "median_post_hours": float(S["post_hours"].median())})
        out[seg] = res
    return out


def run() -> dict:
    res = {"life8": life8(), "life6": life6()}
    C.save("events.json", res)
    return res


if __name__ == "__main__":
    r = run()
    for k in ("life8", "life6"):
        print(k, json.dumps(C.jsonable({kk: (vv if not isinstance(vv, dict) else {a: b for a, b in vv.items() if a not in ("rel_full", "rel_base")})
                                        for kk, vv in r[k].items()}), indent=0, default=str)[:3000])
