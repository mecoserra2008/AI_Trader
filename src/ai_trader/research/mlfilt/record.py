"""MLFILT bookkeeping (added after the run; not frozen): multiplicity, the result rows via hypotheses.record (the descriptive premise row
and OVL-MLFILT-BY's two segment rows, failures included) and the captured appends.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.mlfilt.record
"""

from __future__ import annotations

from . import common as C

PREMISE, REGISTERED, LEDGER = "dcc027b", "841861f", "a4403c5"


def posthoc() -> dict:
    """LABELLED POST HOC / BUG FIX (chosen after the run; no verdict weight): (1) the frozen in-fold permutation-importance arm
    returned NaN because the last test month (2026-12, 81 closed trades) has no winner, so its AUC is undefined; recomputed here
    with the fold mean over defined AUCs (same seeds / rng as run.py's call order is not reproduced: a fresh rng); (2) the
    side-only baseline: keep every short (D = mean net R of shorts - mean net R of all), against the registered lines;
    (3) the filter's D without the last two HO months (closed trades there are mostly quick stop-outs: winners still open)."""
    import numpy as np

    from . import premise as P
    from . import run as RN

    ds = P.setup()
    rng = np.random.default_rng(C.SEED + 3000)
    X, e, ex, closed, orgs, R = ds["X"], ds["e"], ds["ex"], ds["dz"]["closed"], ds["orgs"], ds["R"]
    y = (R > 0).astype(float)
    drops = {f: [] for f in C.FEATS}
    base_auc = []
    for k, o in enumerate(orgs):
        o1 = orgs[k + 1] if k + 1 < len(orgs) else C.INF
        te = closed & (e >= o) & (e < o1)
        tr = C.train_mask(e, ex, closed, o)
        a, b = C.standardise(X[tr], X[te])
        p, _, m = C.fit_predict("logit", a, y[tr], b)
        base = RN._auc(p, y[te])
        base_auc.append(base)
        for j, f in enumerate(C.FEATS):
            bb = b.copy()
            bb[:, j] = bb[rng.permutation(len(bb)), j]
            drops[f].append(base - RN._auc(m.predict_proba(bb)[:, 1], y[te]))
    imp = {f: {"mean_auc_drop": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)), "folds_defined": int(np.isfinite(v).sum())} for f, v in drops.items()}
    pr = C.load("premise.json")
    w = C.walk(X, R, e, ex, closed, orgs)
    side = {}
    for sg in C.SEG_LIST:
        mm = P.metric_masks(ds, w["tested"], sg)
        for met in ("net", "hed"):
            ix = np.flatnonzero(mm[met])
            yv = (ds["F"]["hR"] if met == "hed" else R)[ix]
            st = C.dstat(yv, X[ix, 4] < 0, np.ones(len(ix), bool), ds["dz"]["blk"][ix])
            st["lines_registered"] = pr["registered"]["lines"][f"{sg}_{met}"]
            side[f"{sg}_{met}"] = st
    m = P.metric_masks(ds, w["tested"], "HO")["net"] & (e < C.ms(2026, 11, 1))
    ix = np.flatnonzero(m)
    ho_trim = C.dstat(R[ix], w["kept"][ix], np.ones(len(ix), bool), ds["dz"]["blk"][ix])
    out = {"perm_importance_fixed": imp, "fold_auc": base_auc, "side_only_baseline": side, "HO_without_nov_dec": ho_trim}
    C.save("posthoc.json", out)
    C.log("[posthoc]", out)
    return out


def record() -> list[dict]:
    from ai_trader.research.cryeq import common as CQ

    r = C.load("res.json")
    pr = C.load("premise.json")
    hid = "OVL-MLFILT-BY"
    o = r[hid]
    lc = {"FORECAST": C.n_trials("FORECAST"), "PROGRAM": C.n_trials("PROGRAM"), "family_ml_models": C.ledger_family("ml_models")}
    p, pc = o["decisive_p"], o["p_contra"]
    hm, hc = CQ.holm({hid: p}), CQ.holm({hid: pc})
    sd = {"FORECAST": CQ.sidak(p, lc["FORECAST"]), "PROGRAM": CQ.sidak(p, lc["PROGRAM"]),
          "contra_FORECAST": CQ.sidak(pc, lc["FORECAST"]), "contra_PROGRAM": CQ.sidak(pc, lc["PROGRAM"])}
    rows = [C.record("D-MLFILT-P", "pooled", "inconclusive",
                     {"result": "descriptive", "descriptive": True, "checks": pr["checks"], "all_pass": pr["all_pass"],
                      "registered_lines": pr["registered"]["lines"], "power": pr["power"], "vif": pr["vif"], "premise_commit": PREMISE,
                      "registered_commit": REGISTERED, "ledger_commit": LEDGER, "tier3a_eligible": False},
                     note="D-MLFILT-P 11 / 11 checks; RB-1 exact (D-BYSTREAM-P, SPECLIQ terciles / young, spec A entry rule and sigma, H-WS12-6 fold counts); five rule fixes before registration (stop distance dropped; censored age proxy; permuted-pipeline raw-D rule and bare t replaced by widest studentized lines; stricter HO).",
                     data="data/research/mlfilt/premise.json")]
    arms = {k: v for k, v in o["arms"].items() if k != "origins"}
    ma = r["model_arms"]
    arm_sum = {m: {"ensemble": {k: {kk: v.get(kk) for kk in ("D", "t", "hi", "lo", "mean_kept", "mean_all", "short_share_kept", "short_share_all")}
                                for k, v in ma[m]["ensemble_majority_vote"].items()},
                   "seed_spread": ma[m]["seed_spread"], "calibration": {sg: {kk: v[kk] for kk in ("brier", "brier_base_rate", "auc")} for sg, v in ma[m]["calibration"].items()}}
               for m in ma}
    for sg in C.SEG_LIST:
        c = o["cells"][sg]
        m = dict(c)
        m.update({"decisive_p": p, "p_contra_IS": pc, "holm": hm[hid], "holm_contra": hc[hid], "sidak": sd, "n_trials": lc,
                  "arms": {k: (v.get(sg) if isinstance(v, dict) and sg in v else v) for k, v in arms.items() if k in ("hedged_R", "liquid_tercile", "calibration")},
                  "side_split": {k: v for k, v in o["arms"]["side_split"].items() if k.startswith(sg)}, "model_arms": arm_sum,
                  "training_cost": r["training_cost"], "ho_sign_agrees": bool(o["cells"]["HO"]["D"] > 0) == bool(o["cells"]["IS"]["D"] > 0),
                  "prior": C.PRIOR[hid], "family": C.FAMILY[hid], "tier3a": False, "monte_carlo_floor": 1 / 1001, "premise_commit": PREMISE,
                  "registered_commit": REGISTERED, "ledger_commit": LEDGER, "one_regime": True, "capacity_bound_universe": True})
        note = (f"{sg}: logistic walk-forward filter, kept - all net R = {c['mean_kept']:+.4f} - {c['mean_all']:+.4f} = {c['D']:+.4f} R "
                f"(kept {c['nK']} of {c['nA']}), CR1 se {c['se']:.4f}, t {c['t']:+.2f} vs {c['hi']:.3f} / {c['lo']:.3f}; p_hi {c['p_hi']:.3f}, p_lo {c['p_lo']:.3f}; "
                f"shorts {c['short_share_kept']:.2f} kept vs {c['short_share_all']:.2f} all")
        rows.append(C.record(hid, C.SEG_NAME[sg], o["verdicts"][C.SEG_NAME[sg]], m, note=note, data="data/research/mlfilt/res.json"))
    C.save("multiplicity.json", {"decisive_p": p, "p_contra": pc, "holm": hm, "holm_contra": hc, "sidak": sd, "n_trials": lc})
    C.log({"holm": hm, "holm_contra": hc, "sidak": sd, "n_trials": lc})
    return rows


if __name__ == "__main__":
    import sys

    for part in sys.argv[1:] or ["posthoc", "record"]:
        {"posthoc": posthoc, "record": record}[part]()
