"""H-L2-XVS (block LEADS2): an OKX / KuCoin delisting notice in the past 90 days raises the 8-week hazard of a Bybit SPOT
delisting notice for the same asset (a target LIFE did not test), on LIFE's coin-origin panel and notices.

Registered: research/hypotheses_pending/LEADS2.yaml. Reuses data/research/life/panel.parquet and notices.parquet (LIFE's
registered outputs; reproduced first in D-LEADS2-0 c). Writes data/research/leads2/xvs.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name leads2_xvs -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.leads2.xvs
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ai_trader.research.leads2 import common as C

LIFE = C.ROOT / "data" / "research" / "life"
WMN = C.ROOT / "data" / "research" / "wmn" / "events.parquet"
DAY = C.DAY_MS
H56 = 56 * DAY
SEGS = {"llm_in_sample": (C.ms(2023, 3, 6), C.ms(2026, 5, 4)), "clean_holdout": (C.ms(2026, 7, 6), C.ms(2026, 9, 28))}


def perp_notice_times() -> dict[str, np.ndarray]:
    """All Bybit delist_perp notice times per symbol (incl. titles LIFE's qualifying filter drops)."""
    e = pd.read_parquet(WMN)
    e = e[(e["category"] == "delist_perp") & (e["source"] == "bybit_ann")]
    out: dict[str, list] = {}
    for _, r in e.iterrows():
        for s in r["symbols"]:
            out.setdefault(s, []).append(int(r["known_ts"]))
    return {k: np.sort(np.array(v, np.int64)) for k, v in out.items()}


def spot_targets(N: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict]:
    sp = N[N["kind"] == "spot"]
    pk = perp_notice_times()
    keep, joint = [], 0
    for s, kt in zip(sp["sym"], sp["kt"], strict=True):
        p = pk.get(s, np.array([], np.int64))
        if np.any(np.abs(p - int(kt)) <= DAY):
            joint += 1
            continue
        keep.append((s, int(kt)))
    out: dict[str, list] = {}
    for s, kt in keep:
        out.setdefault(s, []).append(kt)
    return {k: np.sort(np.array(v, np.int64)) for k, v in out.items()}, {"spot_notices": int(len(sp)), "joint_dropped": joint,
                                                                          "kept": len(keep)}


def build() -> tuple[pd.DataFrame, dict]:
    P = pd.read_parquet(LIFE / "panel.parquet")
    N = pd.read_parquet(LIFE / "notices.parquet")
    tgt, info = spot_targets(N)
    lsp = N[N["kind"] == "lspot"].groupby("sym")["kt"].min().to_dict()
    xk = {s: np.sort(g["kt"].to_numpy()) for s, g in N[N["kind"] == "x"].groupby("sym")}
    perp_q = {s: np.sort(g["kt"].to_numpy()) for s, g in N[N["kind"] == "perp"].groupby("sym")}
    y = np.zeros(len(P), int)
    prior = np.zeros(len(P), bool)
    known = np.zeros(len(P), int)
    perp_next = np.zeros(len(P), int)
    n_assert = 0
    for i, (s, t) in enumerate(zip(P["sym"].to_numpy(), P["t"].to_numpy(), strict=True)):
        k = tgt.get(s)
        if k is not None:
            y[i] = int(np.any((k > t) & (k <= t + H56)))
            prior[i] = bool(np.any((k > t - 120 * DAY) & (k <= t)))
        L = lsp.get(s)
        known[i] = int(L is not None and L <= t)
        q = perp_q.get(s)
        perp_next[i] = int(q is not None and np.any((q > t) & (q <= t + H56)))
        xs = xk.get(s)
        if P["x90"].iat[i] == 1:            # exposure notices must be known by t
            assert xs is not None and np.any((xs <= t) & (xs > t - 90 * DAY))
            n_assert += 1
    D = P.assign(y_spot=y, spot_prior=prior, spot_known=known, perp_next=perp_next)
    D = D[~D["spot_prior"]].reset_index(drop=True)
    info.update({"panel_rows": int(len(P)), "rows_after_prior_spot_exclusion": int(len(D)), "exposure_assertions": n_assert})
    return D, info


def logit(S: pd.DataFrame, feats: list[str]) -> dict:
    import statsmodels.api as sm
    from scipy import stats

    S = S.copy()
    S["dlt90"] = S["dlt90"].fillna(S["dlt90"].median())
    ts = np.sort(S["t"].unique())
    blk = S["t"].map({t: i // 8 for i, t in enumerate(ts)}).to_numpy()
    X = sm.add_constant(S[feats + ["x90"]].to_numpy(float), has_constant="add")
    y = S["y_spot"].to_numpy(int)
    G = int(len(np.unique(blk)))
    ex = S[S["x90"] == 1]
    info = {"rows": int(len(S)), "origins": int(len(ts)), "event_rows": int(y.sum()),
            "events": int(S[S["y_spot"] == 1].groupby("sym")["t"].min().shape[0]),
            "exposed_rows": int(len(ex)), "exposed_event_rows": int(ex["y_spot"].sum()), "exposed_syms": int(ex["sym"].nunique()),
            "exposed_event_syms": int(ex[ex["y_spot"] == 1]["sym"].nunique()), "G": G,
            "rate_exposed": float(ex["y_spot"].mean()) if len(ex) else None, "rate_unexposed": float(S[S["x90"] == 0]["y_spot"].mean())}
    if y.sum() == 0 or len(ex) == 0:
        info.update({"beta": None, "p_gt": None, "p_lt": None, "hr": None, "note": "no events or no exposed rows"})
        return info
    try:
        m = sm.Logit(y, X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": blk}, maxiter=200)
        j = X.shape[1] - 1
        b, se = float(m.params[j]), float(m.bse[j])
        t = b / se
        info.update({"beta": b, "se": se, "t": t, "hr": float(np.exp(b)), "p_gt": float(stats.t.sf(t, max(G - 1, 1))),
                     "p_lt": float(stats.t.cdf(t, max(G - 1, 1))), "coef_all": [float(v) for v in m.params]})
    except Exception as e:  # noqa: BLE001
        info.update({"error": str(e), "beta": None, "p_gt": None, "p_lt": None, "hr": None})
    return info


def run() -> dict:
    D, info = build()
    base = ["lt30", "dlt90", "rk"]
    res = {"data": info}
    for seg, (lo, hi) in SEGS.items():
        S = D[(D["t"] >= lo) & (D["t"] <= hi)]
        r = {"main": logit(S, base)}
        r["S1_spot_listing_known"] = logit(S[S["spot_known"] == 1], base)
        S2 = S.assign(lage=S["lage"].fillna(S["lage"].median()))
        r["S2_age_and_known_controls"] = logit(S2, base + ["lage", "age_cens", "spot_known"])
        r["S3_no_perp_notice_in_window"] = logit(S[S["perp_next"] == 0], base)
        res[seg] = r
    C.save("xvs.json", res)
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable(r["data"])))
    for seg in SEGS:
        for k, v in r[seg].items():
            print(seg, k, json.dumps(C.jsonable({kk: vv for kk, vv in v.items() if kk != "coef_all"}), default=str))
