"""META4 statistics, one function per registered id (block META4, registered 40518fb). Imports the frozen premise
modules (common, codes, frame) unchanged."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import codes as K
from .common import (
    B_MC,
    REV,
    SEED,
    T_END,
    T_META3,
    auc,
    binom_tails,
    cluster_boot,
    git_show,
    holm,
    pb_tails,
    rows_at,
    wilson,
)

SMALL = ("monetisation", "incremental", "post_hoc", "event", "other")
TESTED_KINDS_MIN_N = 10


def population(df: pd.DataFrame) -> pd.DataFrame:
    """P: charter-v3 hypothesis ids, run, with a two-segment or clean-holdout-only layout (block META4)."""
    return df[(~df["descriptive"]) & df["v3"] & (~df["excluded"]) & df["layout"].isin(["two", "ho_only"])].copy()


def _y(d: pd.DataFrame) -> np.ndarray:
    return d["strict"].astype(bool).to_numpy()


def _ratio_boot(d: pd.DataFrame) -> list[float]:
    y, p, cl = _y(d), d["prior"].to_numpy(float), d["programme"].to_numpy()

    def stat(ii):
        return y[ii].sum() / p[ii].sum()

    draws = cluster_boot(cl, stat)
    return [float(np.nanquantile(draws, 0.05)), float(np.nanquantile(draws, 0.95))]


def _calib(d: pd.DataFrame) -> dict:
    s, n = int(_y(d).sum()), len(d)
    ps = d["prior"].to_numpy(float)
    lo, hi = pb_tails(s, ps)
    r = wilson(s, n)
    return {"n": n, "s": s, "sum_prior": float(ps.sum()), "mean_prior": float(ps.mean()) if n else None,
            "ratio": s / ps.sum() if ps.sum() else None, "rate": r[0], "rate_lo": r[1], "rate_hi": r[2],
            "p_le": lo, "p_ge": hi}


# ---------------------------------------------------------------- H-META4-1
def calibration_overall(P: pd.DataFrame) -> dict:
    c = _calib(P)
    c["ratio_boot90"] = _ratio_boot(P)
    if c["p_ge"] < 0.05:
        verdict = "supports"
    elif c["p_le"] < 0.05:
        verdict = "contradicts"
    else:
        verdict = "inconclusive"
    ratio = c["ratio"]
    if 0.67 <= ratio <= 1.5:
        cls = "CALIBRATED"
    elif ratio > 1.5 and c["p_ge"] < 0.05:
        cls = "PESSIMISTIC"
    elif ratio < 0.67 and c["p_le"] < 0.05:
        cls = "OPTIMISTIC"
    else:
        cls = "UNDETERMINED"
    subsets = {}
    for name, d in (("two_segments", P[P["layout"] == "two"]), ("ho_only", P[P["layout"] == "ho_only"]),
                    ("ideation_primaries", P[P["ideation_primary"]])):
        x = _calib(d)
        x["ratio_boot90"] = _ratio_boot(d) if len(d) and d["programme"].nunique() > 1 else None
        subsets[name] = x
    bins = [(0, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 1.01)]
    rel = []
    for a, b in bins:
        g = P[(P["prior"] >= a) & (P["prior"] < b)]
        rel.append({"bin": f"[{a:.2f}, {b:.2f})", "n": len(g), "mean_prior": float(g["prior"].mean()) if len(g) else None,
                    "strict": int(_y(g).sum()) if len(g) else 0,
                    "rate": wilson(int(_y(g).sum()), len(g)) if len(g) else None})
    return {**c, "verdict": verdict, "classification": cls, "subsets": subsets, "reliability": rel,
            "survivors": sorted(P.loc[P["strict"] == True, "id"])}


# ---------------------------------------------------------------- H-META4-2
def _groups(P: pd.DataFrame) -> np.ndarray:
    return np.array([k if k not in SMALL else "small_kinds" for k in P["kind"]])


def calibration_by_kind(P: pd.DataFrame, B: int = B_MC, seed: int = SEED) -> dict:
    g = _groups(P)
    y, p = _y(P), P["prior"].to_numpy(float)
    labels = sorted(set(g))
    s = int(y.sum())
    per = {}
    for k in labels:
        m = g == k
        lo, hi = pb_tails(int(y[m].sum()), p[m])
        per[k] = {"n": int(m.sum()), "s": int(y[m].sum()), "sum_prior": float(p[m].sum()),
                  "ratio": float(y[m].sum() / p[m].sum()), "p_le": lo, "p_ge": hi, "p_two": min(1.0, 2 * min(lo, hi)),
                  "ids_strict": sorted(P.loc[m & y, "id"])}
    if s == 0:
        return {"per_group": per, "verdict": "inconclusive", "reason": "s = 0"}
    masks = [g == k for k in labels]

    def D(yv: np.ndarray) -> float:
        c = yv.sum() / p.sum()
        q = np.minimum(c * p, 0.999)
        out = 0.0
        for m in masks:
            e, v = q[m].sum(), (q[m] * (1 - q[m])).sum()
            out += (yv[m].sum() - e) ** 2 / v if v > 0 else 0.0
        return float(out)

    d_obs = D(y.astype(float))
    c = s / p.sum()
    q = np.minimum(c * p, 0.999)
    rng = np.random.default_rng(seed)
    exceed, done, chunk = 0, 0, 5000
    while done < B:
        m_ = min(chunk, B - done)
        Y = (rng.random((m_, len(q))) < q).astype(float)
        cs = Y.sum(1) / p.sum()
        Q = np.minimum(cs[:, None] * p[None, :], 0.999)
        stat = np.zeros(m_)
        for m in masks:
            e, v = Q[:, m].sum(1), (Q[:, m] * (1 - Q[:, m])).sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                stat += np.where(v > 0, (Y[:, m].sum(1) - e) ** 2 / v, 0.0)
        exceed += int((stat >= d_obs - 1e-12).sum())
        done += m_
    pmc = (exceed + 1) / (B + 1)
    within = all(0.5 <= per[k]["s"] / (c * per[k]["sum_prior"]) <= 2.0
                 for k in labels if c * per[k]["sum_prior"] >= 2)
    verdict = "supports" if pmc < 0.05 else ("contradicts" if pmc >= 0.5 and within else "inconclusive")
    for k in labels:
        per[k]["ratio_to_common"] = per[k]["s"] / (c * per[k]["sum_prior"])
    return {"per_group": per, "common_scale": c, "D": d_obs, "p_mc": pmc, "B": B, "all_within_0.5_2": within,
            "verdict": verdict}


# ---------------------------------------------------------------- H-META4-3 (+ D-META4-R cap rule)
def proposed_cap(kind: str, k4: int, n4: int) -> dict:
    cap = K.CAP[kind]
    k3, n3 = K.META3_KIND.get(kind, (0, 0))
    both = (k3 + k4 + K.BETA_M * cap) / (n3 + n4 + K.BETA_M)
    alone = (k4 + K.BETA_M * cap) / (n4 + K.BETA_M)
    return {"old_cap": cap, "meta3": [k3, n3], "meta4": [k4, n4], "proposed": min(K.CAP_MAX, both),
            "proposed_meta4_only": min(K.CAP_MAX, alone)}


def caps(P: pd.DataFrame) -> dict:
    out, p_hi, p_lo = {}, {}, {}
    for kind, g in P.groupby("kind"):
        y = _y(g)
        k, n = int(y.sum()), len(g)
        cps = g["cap"].to_numpy(float)
        lo, hi = pb_tails(k, cps)
        rec = {"n": n, "k": k, "rate": wilson(k, n), "mean_cap": float(cps.mean()), "p_ge_cap": hi, "p_le_cap": lo,
               "tested": n >= TESTED_KINDS_MIN_N, **proposed_cap(kind, k, n)}
        out[kind] = rec
        if rec["tested"]:
            p_hi[kind], p_lo[kind] = hi, lo
    h_hi, h_lo = holm(p_hi), holm(p_lo)
    for kind in out:
        out[kind]["holm_too_low"] = h_hi.get(kind)
        out[kind]["holm_too_high"] = h_lo.get(kind)
        out[kind]["cap_too_low"] = bool(h_hi.get(kind) is not None and h_hi[kind] < 0.05)
        out[kind]["cap_too_high"] = bool(h_lo.get(kind) is not None and h_lo[kind] < 0.05)
    if any(v["cap_too_low"] for v in out.values()):
        verdict = "supports"
    elif p_hi and all(v >= 0.05 for v in p_hi.values()):
        verdict = "contradicts"
    else:
        verdict = "inconclusive"
    return {"per_kind": out, "tested": sorted(p_hi), "verdict": verdict}


# ---------------------------------------------------------------- D-META4-4
def incremental(P: pd.DataFrame) -> dict:
    g = P[P["kind"] == "incremental"]
    k, n = int(_y(g).sum()), len(g)
    pge = binom_tails(k, n, 0.02)[1] if n else None
    cls = "UNTESTED" if n == 0 else ("HELD" if pge >= 0.05 else "BROKEN")
    viol = P[P["prior"] > P["cap"] + 1e-9]
    return {"n": n, "k": k, "p_ge_002": pge, "classification": cls,
            "ids": g[["id", "programme", "prior", "deciding", "strict", "is_v", "ho_v"]].to_dict("records"),
            "prior_above_cap": viol[["id", "kind", "prior", "cap"]].to_dict("records")}


# ---------------------------------------------------------------- H-META4-5
def _auc_test(score: np.ndarray, y: np.ndarray, cl: np.ndarray) -> dict:
    a = auc(score, y)
    draws = cluster_boot(cl, lambda ii: auc(score[ii], y[ii]))
    draws = draws[np.isfinite(draws)]
    p_dir = float(np.mean(draws <= 0.5)) if len(draws) else float("nan")
    p_opp = float(np.mean(draws >= 0.5)) if len(draws) else float("nan")
    verdict = "supports" if a > 0.5 and p_dir < 0.05 else ("contradicts" if a < 0.5 and p_opp < 0.05 else "inconclusive")
    return {"auc": a, "p_dir": p_dir, "p_opp": p_opp, "boot90": [float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))]
            if len(draws) else None, "n": len(y), "positives": int(np.sum(y)), "clusters": len(np.unique(cl)),
            "verdict": verdict}


def _perm_chi2(groups: np.ndarray, y: np.ndarray, B: int = B_MC, seed: int = SEED) -> float:
    labs = np.unique(groups)

    def chi(yv):
        tot = yv.mean()
        if tot in (0, 1):
            return 0.0
        out = 0.0
        for g in labs:
            m = groups == g
            e1 = m.sum() * tot
            e0 = m.sum() * (1 - tot)
            o1 = yv[m].sum()
            out += (o1 - e1) ** 2 / e1 + ((m.sum() - o1) - e0) ** 2 / e0
        return out

    obs = chi(y.astype(float))
    rng = np.random.default_rng(seed)
    yy = y.astype(float).copy()
    exceed = 0
    for _ in range(B // 10):  # 10,000 permutations (the chi-square loop is slow in pure numpy)
        rng.shuffle(yy)
        exceed += chi(yy) >= obs - 1e-12
    return (exceed + 1) / (B // 10 + 1)


def kind_rank(P: pd.DataFrame) -> dict:
    y = _y(P)
    cl = P["programme"].to_numpy()
    score = P["kind"].map(K.CAP_RANK).to_numpy(float)
    main = _auc_test(score, y, cl)
    prior = _auc_test(P["prior"].to_numpy(float), y, cl)
    table = {}
    for kind, g in P.groupby("kind"):
        yy = _y(g)
        two = g[g["layout"] == "two"]
        isp = two[two["is_v"] == "supports"]
        table[kind] = {"n": len(g), "strict": int(yy.sum()), "rate": wilson(int(yy.sum()), len(g)),
                       "deciding": g["deciding"].value_counts().to_dict(), "programmes": int(g["programme"].nunique()),
                       "two": len(two), "is_pass": len(isp), "is_pass_ho_supports": int((isp["ho_v"] == "supports").sum()),
                       "meta3": K.META3_KIND.get(kind), "survivors": sorted(g.loc[g["strict"] == True, "id"])}
    perm = _perm_chi2(P["kind"].to_numpy(), y)
    return {**main, "prior_auc": prior, "table": table, "perm_chi2_p": perm, "permutations": B_MC // 10}


# ---------------------------------------------------------------- H-META4-6
def _diff_test(P: pd.DataFrame, col: str, a: str, b: str) -> dict:
    d = P[P[col].isin([a, b])]
    y, lev, cl = _y(d), d[col].to_numpy(), d["programme"].to_numpy()
    na, nb = int((lev == a).sum()), int((lev == b).sum())
    ca, cb = d.loc[lev == a, "programme"].nunique(), d.loc[lev == b, "programme"].nunique()

    def stat(ii):
        la, yy = lev[ii], y[ii]
        if (la == a).sum() == 0 or (la == b).sum() == 0:
            return np.nan
        return yy[la == a].mean() - yy[la == b].mean()

    diff = stat(np.arange(len(d)))
    draws = cluster_boot(cl, stat)
    draws = draws[np.isfinite(draws)]
    p_dir, p_opp = float(np.mean(draws <= 0)), float(np.mean(draws >= 0))
    if min(na, nb) < 10 or min(ca, cb) < 3:
        cls = "UNTESTABLE"
    elif diff > 0:
        cls = "HOLDS" if p_dir < 0.05 else "CONSISTENT"
    else:
        cls = "REVERSED" if p_opp < 0.05 else "FLAT"
    return {"n_a": na, "n_b": nb, "k_a": int(y[lev == a].sum()), "k_b": int(y[lev == b].sum()), "clusters_a": ca,
            "clusters_b": cb, "rate_a": wilson(int(y[lev == a].sum()), na), "rate_b": wilson(int(y[lev == b].sum()), nb),
            "diff": diff, "p_dir": p_dir, "p_opp": p_opp, "boot95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
            "classification": cls}


def persistence(P: pd.DataFrame) -> dict:
    main = _diff_test(P, "persistence", "persistent", "near_martingale")
    eff = _diff_test(P[P["claim_type"] == "effect"], "persistence", "persistent", "near_martingale")
    levels = {lv: {"n": len(g), "strict": int(_y(g).sum()), "rate": wilson(int(_y(g).sum()), len(g))}
              for lv, g in P.groupby(P["persistence"].fillna("none"))}
    verdict = {"HOLDS": "supports", "REVERSED": "contradicts"}.get(main["classification"], "inconclusive")
    return {**main, "effect_only": eff, "levels": levels, "meta": K.META_PERSIST, "verdict": verdict}


# ---------------------------------------------------------------- D-META4-6
def base_rates(P: pd.DataFrame, micro: pd.DataFrame) -> dict:
    from scipy.stats import fisher_exact

    s, n = int(_y(P).sum()), len(P)
    comp = {}
    for name, (k0, n0) in K.BASE_RATES.items():
        comp[name] = {"k": k0, "n": n0, "rate": k0 / n0,
                      "fisher_p_two": float(fisher_exact([[s, n - s], [k0, n0 - k0]])[1])}
    by_layout = {lay: {"n": len(g), "strict": int(_y(g).sum()), "rate": wilson(int(_y(g).sum()), len(g))}
                 for lay, g in P.groupby("layout")}
    kinds = {}
    for kind, g in P.groupby("kind"):
        k4, n4 = int(_y(g).sum()), len(g)
        k3, n3 = K.META3_KIND.get(kind, (0, 0))
        kinds[kind] = {"meta4": [k4, n4], "meta3": [k3, n3],
                       "fisher_p_two": float(fisher_exact([[k4, n4 - k4], [k3, n3 - k3]])[1]) if n3 else None}
    two = P[P["layout"] == "two"]
    isp = two[two["is_v"] == "supports"]
    rep = {"is_pass": len(isp), "ho_supports": int((isp["ho_v"] == "supports").sum()),
           "ho_contradicts": int((isp["ho_v"] == "contradicts").sum()),
           "rate": wilson(int((isp["ho_v"] == "supports").sum()), len(isp)), "meta3": [6, 25],
           "is_only_ids": sorted(isp.loc[isp["ho_v"] != "supports", "id"])}
    mic = {"n": len(micro), "strict": int(micro["strict"].fillna(False).astype(bool).sum()),
           "ids": micro[["id", "deciding"]].to_dict("records")}
    return {"meta4": {"s": s, "n": n, "rate": wilson(s, n)}, "compare": comp, "by_layout": by_layout, "by_kind": kinds,
            "replication_given_is": rep, "micro_pre_v3": mic}


# ---------------------------------------------------------------- D-META4-7
def power_ratio(P: pd.DataFrame) -> dict:
    from scipy.stats import binomtest, wilcoxon

    pr = P[P["ideation_primary"]]
    pairs = pr[pr["judged_power"].notna() & pr["premise_power"].notna()].copy()
    pairs["r"] = pairs["premise_power"] / pairs["judged_power"]
    lr = np.log(pairs["r"].to_numpy(float))
    nz = lr[lr != 0]
    w = wilcoxon(nz) if len(nz) >= 5 else None
    below = int((lr < 0).sum())
    sign = binomtest(below, int((lr != 0).sum()), 0.5) if (lr != 0).sum() else None

    def summ(x: np.ndarray) -> dict:
        return {"n": len(x), "median_r": float(np.exp(np.median(x))) if len(x) else None,
                "geo_mean_r": float(np.exp(x.mean())) if len(x) else None,
                "share_r_lt_1": float(np.mean(x < 0)) if len(x) else None,
                "share_r_lt_0.5": float(np.mean(x < np.log(0.5))) if len(x) else None,
                "share_r_gt_2": float(np.mean(x > np.log(2))) if len(x) else None,
                "median_abs_log_r": float(np.median(np.abs(x))) if len(x) else None}

    early = np.log(pairs.loc[pairs["round"] <= 9, "r"].to_numpy(float))
    late = np.log(pairs.loc[pairs["round"] >= 10, "r"].to_numpy(float))
    by_kind = {k: summ(np.log(g["r"].to_numpy(float))) for k, g in pairs.groupby("kind")}
    missing = sorted(set(pr["id"]) - set(pairs["id"]))
    yv = pairs["decisive"].astype(bool).to_numpy()
    prem_auc = auc(pairs["premise_power"].to_numpy(float), yv)
    jp_auc = auc(pairs["judged_power"].to_numpy(float), yv)
    return {**summ(lr), "wilcoxon_p_two": float(w.pvalue) if w is not None else None,
            "sign_test_p_two": float(sign.pvalue) if sign is not None else None, "below_1": below,
            "early_rounds_5_9": summ(early), "late_rounds_10_14": summ(late), "by_kind": by_kind,
            "primaries_without_pair": missing,
            "primaries_auc_decisive": {"premise_power": prem_auc, "judged_power": jp_auc, "n": len(pairs),
                                       "decisive": int(yv.sum())},
            "table": pairs[["id", "programme", "round", "kind", "judged_power", "premise_power", "r", "deciding"]].to_dict("records")}


# ---------------------------------------------------------------- H-META4-8
def power_predicts(P: pd.DataFrame) -> dict:
    d = P[P["judged_power"].notna() & P["decisive"].notna()]
    y = d["decisive"].astype(bool).to_numpy()
    jp = d["judged_power"].to_numpy(float)
    main = _auc_test(jp, y, d["programme"].to_numpy())
    strict_auc = auc(jp, _y(d))
    pw = d["prior"].to_numpy(float) * jp
    s = int(_y(d).sum())
    lo, hi = pb_tails(s, pw)
    lo0, hi0 = pb_tails(s, d["prior"].to_numpy(float))
    return {**main, "mean_judged_power": float(jp.mean()), "decisive_share": float(y.mean()),
            "power_weighted_expected": float(pw.sum()), "sum_prior": float(d["prior"].sum()), "s": s,
            "pw_p_le": lo, "pw_p_ge": hi, "prior_p_le": lo0, "prior_p_ge": hi0, "auc_strict": strict_auc,
            "by_power_bin": {b: {"n": len(g), "decisive": int(g["decisive"].astype(bool).sum()),
                                 "strict": int(g["strict"].astype(bool).sum())}
                             for b, g in d.groupby(pd.cut(d["judged_power"], [0, 0.5, 0.7, 0.85, 1.0], include_lowest=True),
                                                   observed=False)}}


# ---------------------------------------------------------------- H-META4-9
def premise_change(P: pd.DataFrame) -> dict:
    from scipy.stats import fisher_exact

    d = P[P["premise_changed"].notna()].copy()
    ch = d["premise_changed"].astype(int).to_numpy()
    y = _y(d)
    cl = d["programme"].to_numpy()
    k1, n1, k0, n0 = int(y[ch == 1].sum()), int((ch == 1).sum()), int(y[ch == 0].sum()), int((ch == 0).sum())
    fp = float(fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])[1])

    def stat(ii):
        c, yy = ch[ii], y[ii]
        if (c == 1).sum() == 0 or (c == 0).sum() == 0:
            return np.nan
        return yy[c == 1].mean() - yy[c == 0].mean()

    diff = stat(np.arange(len(d)))
    draws = cluster_boot(cl, stat)
    draws = draws[np.isfinite(draws)]
    ci = [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]
    if fp < 0.05 and (ci[0] > 0 or ci[1] < 0):
        verdict = "supports"
    elif ci[0] >= -0.10 and ci[1] <= 0.10:
        verdict = "contradicts"
    else:
        verdict = "inconclusive"
    progs = d.groupby("programme")["premise_changed"].first()
    dec = d["decisive"].astype(bool).to_numpy()
    return {"programmes_changed": int((progs == 1).sum()), "programmes_unchanged": int((progs == 0).sum()),
            "programmes_no_premise": sorted(set(P["programme"]) - set(progs.index)),
            "changed": {"n": n1, "strict": k1, "rate": wilson(k1, n1), "decisive": int(dec[ch == 1].sum())},
            "unchanged": {"n": n0, "strict": k0, "rate": wilson(k0, n0), "decisive": int(dec[ch == 0].sum())},
            "diff": diff, "fisher_p_two": fp, "boot95": ci, "verdict": verdict,
            "by_kind": {k: {"changed": [int(_y(g[g["premise_changed"] == 1]).sum()), int((g["premise_changed"] == 1).sum())],
                            "unchanged": [int(_y(g[g["premise_changed"] == 0]).sum()), int((g["premise_changed"] == 0).sum())]}
                        for k, g in d.groupby("kind")}}


# ---------------------------------------------------------------- D-META4-10
def process(all_ids: list[str], rev: str = REV) -> dict:
    diary = [json.loads(x) for x in git_show("research/diary/index.jsonl", rev).splitlines() if x.strip()]
    mist = [d for d in diary if T_META3 <= d["ts"] <= T_END and d.get("kind") == "mistake"]
    multi, primary, touched, per_tag, entries = {}, {}, [], {}, []
    for d in mist:
        text = f"{d.get('title', '')} {d.get('body', '')}"
        types = [name for name, rx in K.MISTAKE_TYPES if rx.search(text)]
        for t in types:
            multi[t] = multi.get(t, 0) + 1
        pt = types[0] if types else "other"
        primary[pt] = primary.get(pt, 0) + 1
        touch = bool(K.RX_TOUCH.search(text)) and not K.RX_NOTOUCH.search(text)
        if touch:
            touched.append({"ts": d["ts"], "title": d["title"]})
        tags = [t for t in d.get("tags", []) if t != "mistake"]
        tag = tags[0] if tags else "untagged"
        per_tag[tag] = per_tag.get(tag, 0) + 1
        entries.append({"ts": d["ts"], "tag": tag, "types": types, "primary": pt, "touched": touch, "title": d["title"]})
    rows = rows_at(rev)
    seg_count: dict[tuple[str, str], int] = {}
    ids = set(all_ids)
    for r in rows:
        if r["id"] in ids:
            seg_count[(r["id"], r["segment"])] = seg_count.get((r["id"], r["segment"]), 0) + 1
    corr = sorted({h for (h, s), c in seg_count.items() if c > 1})
    return {"n_mistakes": len(mist), "types_multi": multi, "types_primary": primary, "touched_verdict": touched,
            "per_tag": dict(sorted(per_tag.items(), key=lambda kv: -kv[1])), "corrections_multi_row": corr,
            "entries": entries}


# ---------------------------------------------------------------- D-META4-11
def desk_impact(df: pd.DataFrame, reg: dict) -> list[dict]:
    out = []
    d = df[df["deciding"].isin(["supports", "contradicts"])]
    for _, r in d.iterrows():
        dec = reg.get(r["id"], {}).get("decision")
        if not dec:
            continue
        tier = next((name for name, rx in K.DESK_TIERS if rx.search(str(dec))), "D other")
        out.append({"id": r["id"], "programme": r["programme"], "kind": r["kind"], "deciding": r["deciding"],
                    "strict": bool(r["strict"]) if r["strict"] is not None and r["strict"] == r["strict"] else False,
                    "prior": r["prior"], "tier": tier, "decision": str(dec)[:400]})
    out.sort(key=lambda x: (x["tier"], not x["strict"], -(x["prior"] or 0)))
    return out


def tier_counts(items: list[dict]) -> dict:
    c: dict[str, int] = {}
    for x in items:
        c[x["tier"]] = c.get(x["tier"], 0) + 1
    return c

