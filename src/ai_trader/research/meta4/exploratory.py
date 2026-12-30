"""META4 exploratory (POST HOC, written after the registered results were seen; no verdict depends on it).

    .venv/Scripts/python.exe -m ai_trader.research.meta4.exploratory

(1) programme-cluster bootstrap intervals of each kind's strict rate; (2) the ideation analysts' raw priors (CSV column
analyst_prior, before the divide-by-3) against the survivals; (3) what the proposed caps would do to priors under
min(analyst / d, cap) for d = 3, 2, 1.5; (4) kind x layout rates; (5) the hand check of the diary mistakes."""

from __future__ import annotations

import numpy as np

from . import analysis as A
from .common import REV, cluster_boot, dump, load, pb_tails, wilson
from .frame import ideation_table, outcomes, units

# Hand classification of the 66 diary mistake entries (index order of results.json D-META4-10 entries), by title and
# body, written after reading them. Types: data (an ideation or data premise was wrong), design (a registered metric or
# rule was flawed), code (crash / check / record-code bug), process (git, scratch files, tooling, ledger edits),
# governor (memory cap or a job outside the governor), power (a power or MDE figure was wrong), scope (overlap).
HAND_TYPES = {
    "data": [0, 5, 20, 22, 26, 27, 41, 44, 50, 52, 54, 56, 57, 59, 61, 62, 65],
    "design": [4, 14, 21, 23, 45, 48, 51, 58, 60, 64],
    "code": [1, 2, 3, 6, 9, 10, 11, 12, 18, 19, 28, 29, 33, 39, 46, 55, 63],
    "process": [7, 8, 13, 15, 16, 17, 31, 32, 34, 37, 40, 42],
    "governor": [30, 36, 43],
    "power": [24, 25, 35, 38, 47, 53],
    "scope": [49],
}
GIT_MENTION = [6, 7, 31, 32, 37, 40, 50, 54]  # entries that involve git / commit helpers / shared scratch at all
# Entries that say a RECORDED verdict is an artefact or mostly something else (the verdict stands as recorded; no row
# was re-recorded): id, recorded, what the entry says.
TOUCHED = [
    (4, "H-AUD-CORR", "supports", "the conditional correlation is inflated by selecting high-|r_btc| hours (Forbes-Rigobon)"),
    (5, "H-REP-TAILX-BN", "inconclusive", "dead-tail filler bars in two Binance files drive the null"),
    (23, "H-REP-WS05-10-NP-BTC", "contradicts", "the pseudo-count does not carry over to small 5m cells: the contradiction is an artefact"),
    (45, "OSA-ERFUND-FC", "supports", "the MAE loss rewards median forecasts: the support is mostly the median effect"),
    (48, "REP-RV4-LEG-3S", "contradicts", "the registered leg started after most of the spike had closed: it measured the tail"),
    (51, "MEC-AS1-CLUSTER", "supports", "the supportive-side arm came out the wrong way: mostly extreme-candle activity"),
]
NEAR_MISS = [(18, "REP-PX10-BN analytic p underflow, recomputed before recording"),
             (19, "REP-XS2-BN analytic p underflow, recomputed before recording"),
             (28, "MEC-COL-STALL-LV part rule mis-gated in record code, fixed before recording")]


def main() -> dict:
    df = outcomes(units(REV), REV)
    P = A.population(df)
    y = P["strict"].astype(bool).to_numpy()
    cl = P["programme"].to_numpy()
    out: dict = {}
    kinds = {}
    for kind in sorted(P["kind"].unique()):
        m = (P["kind"] == kind).to_numpy()

        def stat(ii, m=m):
            mm = m[ii]
            return y[ii][mm].mean() if mm.sum() else np.nan

        dr = cluster_boot(cl, stat)
        dr = dr[np.isfinite(dr)]
        kinds[kind] = {"n": int(m.sum()), "k": int(y[m].sum()), "rate": float(y[m].mean()),
                       "boot90": [float(np.quantile(dr, 0.05)), float(np.quantile(dr, 0.95))] if len(dr) else None,
                       "programmes": int(P.loc[m, "programme"].nunique())}
    out["kind_rate_cluster_boot"] = kinds
    cand = ideation_table(REV)
    P = P.copy()
    P["analyst"] = [float(cand[c]["analyst_prior"]) if isinstance(c, str) and cand.get(c, {}).get("analyst_prior") not in (None, "")
                    else np.nan for c in P["cid"]]
    a = P[P["analyst"].notna()]
    ya = a["strict"].astype(bool).to_numpy()
    s = int(ya.sum())
    res_a = {"n": len(a), "s": s, "sum_analyst": float(a["analyst"].sum()), "mean_analyst": float(a["analyst"].mean()),
             "sum_prior": float(a["prior"].sum()), "rate": wilson(s, len(a)),
             "analyst_tails": pb_tails(s, np.clip(a["analyst"].to_numpy(float), 0, 1)),
             "by_kind": {k: {"n": len(g), "mean_analyst": float(g["analyst"].mean()), "mean_prior": float(g["prior"].mean()),
                             "rate": float(g["strict"].astype(bool).mean())} for k, g in a.groupby("kind")}}
    R = load("results.json")["D-META4-R"]["caps"]
    newcap = {k: (v["proposed"] if v["adopt"] else v["old"]) for k, v in R.items()}
    sims = {}
    for d in (3.0, 2.0, 1.5):
        old = np.minimum(a["analyst"] / d, a["cap"])
        new = np.minimum(a["analyst"] / d, [max(newcap.get(k, c), c) if k != "own_structural" else c
                                            for k, c in zip(a["kind"], a["cap"])])
        sims[f"d={d}"] = {"sum_old_caps": float(old.sum()), "sum_proposed_caps": float(new.sum()), "s": s,
                          "ratio_old": s / float(old.sum()), "ratio_new": s / float(new.sum())}
    res_a["divisor_sims"] = sims
    out["analyst_priors"] = res_a
    out["kind_x_layout"] = {f"{k}|{lay}": {"n": len(g), "k": int(g["strict"].astype(bool).sum())}
                            for (k, lay), g in P.groupby(["kind", "layout"])}
    tot = sum(len(v) for v in HAND_TYPES.values())
    out["mistakes_hand"] = {"types": {k: len(v) for k, v in HAND_TYPES.items()}, "total": tot,
                            "git_mention": len(GIT_MENTION),
                            "touched": [{"entry": i, "id": h, "recorded": v, "what": w} for i, h, v, w in TOUCHED],
                            "near_miss": [{"entry": i, "what": w} for i, w in NEAR_MISS]}
    dump("exploratory.json", out)
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(main(), indent=1, default=str)[:6000])
