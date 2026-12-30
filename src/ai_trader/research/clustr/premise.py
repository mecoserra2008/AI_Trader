"""D-CLUS-P: the CLUSTR premise (charter v4 PS-1, PS-1(d), RB-1, IP-1), committed alone before registration.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.clustr.premise <a|b|c|f|e|assemble|all>

a  crypto counts (no outcome): bn1h units per era (>= 2,000 bars; labelled), month-start origins per era, eligible coins,
   label / cluster within-pair counts and their overlap, cluster sizes, adjusted Rand of the clusters vs the labels and month
   to month (common coins), the silhouette-best k per month (4-20) and its month-to-month changes. Clusters use trailing data
   only; no outcome-window correlation is computed.
b  RB-1: REDATA's REP-SECT-BN Delta per era rebuilt with the frozen redata / deskaud2 code against data/research/redata/res_sect.json.
c  PS-1(d) crypto: OSA-CLUS-SECT's full statistic on simulated panels (REDATA's simulator: the real BTC returns, presence mask,
   betas and residual sds; Student-t(4); a common alt factor): (i) one-factor null (no block factor): random labels and random
   clusters, D about 0, pass / contradict rates; (ii) planted blocks = the labels (Delta 0.054): the clusters recover the
   blocks (adjusted Rand), D <= 0; (iii) planted blocks that drift from the labels (half of the coins moved; delta 0.08 and a
   weaker 0.3 / 0.06 setting): power; NW coverage (simulated sd of D vs the mean SE).
f  futures (no outcome): files, first dates, the 25-file set and classes, quarters per era, yearly clusters (members, sizes,
   adjusted Rand vs classes and year to year, gap-statistic k, PCA share); PS-1(d) on simulated vol-standardised panels with
   the real presence mask: no-group null, planted classes, drifting blocks (power).
cal  the registered multipliers: the larger of the null and an equal-skill world's calibration; power with them.
e  code checks: the offline tests and the code pins (sha256) of the modules the run imports.
assemble  premise.json with every check (all_pass gates run.py, RB-1).
"""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np

from ai_trader.research.clustr import common as C


def _panel():
    from ai_trader.research.redata import sect as S

    return S.load_panel()


def K_origins(e):
    from ai_trader.research.clustr import crypto as K

    return K.month_origins(e)


def calib(zs: dict, dfs: dict) -> dict:
    """Calibrated multipliers per era from the null worlds' z = D / SE: pass = max(t_0.95(df), q95(z)), contradict =
    max(t_0.95(df), q95(-z)), rounded up to 0.01 (the false-pass / false-contradiction rate <= 5 % in the null worlds)."""
    out = {}
    for e, z in zs.items():
        z = np.asarray(z, float)
        q = C.t_q(max(int(dfs[e]), 1))
        if len(z) < 20:
            out[e] = {"pass": round(q, 2), "contra": round(q, 2), "nominal": q, "n_null": int(len(z))}
            continue
        mp = max(q, float(np.quantile(z, 0.95)))
        mc = max(q, float(np.quantile(-z, 0.95)))
        out[e] = {"pass": math.ceil(mp * 100) / 100, "contra": math.ceil(mc * 100) / 100, "nominal": q, "n_null": int(len(z)),
                  "null_q95_z": float(np.quantile(z, 0.95)), "null_q05_z": float(np.quantile(z, 0.05))}
    return out


def power_cal(sc: dict, mult: dict, eras, is_keys) -> dict:
    """Pass rates with the calibrated pass multipliers (z > m_pass; z = D / SE)."""
    out = {}
    pz = {}
    for e in eras:
        z = np.asarray(sc[e].get("z", []), float)
        pz[e] = z > mult[e]["pass"]
        out[e] = float(pz[e].mean()) if len(z) else 0.0
    n = min(len(pz[e]) for e in is_keys)
    out["joint_IS"] = float(np.mean(np.all([pz[e][:n] for e in is_keys], axis=0))) if n else 0.0
    out["nominal"] = {e: sc[e]["pass_rate"] for e in eras}
    return out


# ============================================================================ a: crypto counts
def step_a() -> dict:
    from sklearn.metrics import silhouette_score

    from ai_trader.research.clustr import crypto as K
    from ai_trader.research.redata import sect as S

    P = _panel()
    lab = S.effective_labels()
    units = S.unit_counts(S.bn_symbols(), lab, screen=True)
    eras = {}
    for e in C.CLUS_ERAS:
        bl = K.era_blocks(P, e, counts_only=True)
        rows, prev = [], None
        for b in bl:
            pa = dict(zip(b["syms"], b["parts"]["sm"]))
            sz12 = sorted(np.unique(b["parts"]["avg12"], return_counts=True)[1].tolist(), reverse=True)
            r = {"origin": C.iso(b["origin"]), "n": b["n"], "pairs": b["pairs"], "within_lab": b["pairs_within"]["lab"],
                 "within_sm": b["pairs_within"]["sm"], "within_avg12": b["pairs_within"]["avg12"], "within_ward12": b["pairs_within"]["ward12"],
                 "within_ward_sm": b["pairs_within"]["ward_sm"], "overlap": b["overlap_lab_sm"], "sizes": b["sizes"], "sizes_avg12": sz12, "k": b["k"],
                 "ari_lab": C.ari(b["parts"]["sm"], b["parts"]["lab"]), "ari_avg12_lab": C.ari(b["parts"]["avg12"], b["parts"]["lab"]),
                 "ari_ward_sm_lab": C.ari(b["parts"]["ward_sm"], b["parts"]["lab"]),
                 "within_union": b["pairs_within"]["union"], "n_labels": len(set(b["parts"]["lab"]))}
            if prev is not None:
                com = sorted(set(pa) & set(prev))
                r["ari_prev_month"] = C.ari([pa[s] for s in com], [prev[s] for s in com]) if len(com) >= 5 else None
                r["common_prev"] = len(com)
            prev = pa
            rows.append(r)
        # silhouette-best k (trailing distance only)
        ks = []
        for o in K.month_origins(e):
            kb = _best_k(P, int(o), silhouette_score)
            if kb is not None:
                ks.append(kb)
        n_or = len(bl)
        eras[e] = {"origins": n_or, "rows": rows, "best_k": ks,
                   "best_k_changes": int(sum(1 for a, b in zip(ks, ks[1:]) if a != b)),
                   "mean_n": float(np.mean([r["n"] for r in rows])) if rows else None,
                   "pairs_within_lab": int(sum(r["within_lab"] for r in rows)), "pairs_within_avg12": int(sum(r["within_avg12"] for r in rows)),
                   "pairs_within_sm": int(sum(r["within_sm"] for r in rows)), "pairs_within_ward12": int(sum(r["within_ward12"] for r in rows)),
                   "pairs_within_ward_sm": int(sum(r["within_ward_sm"] for r in rows)),
                   "budget_ratio_avg12": float(sum(r["within_avg12"] for r in rows) / max(1, sum(r["within_lab"] for r in rows))),
                   "budget_ratio_sm": float(sum(r["within_sm"] for r in rows) / max(1, sum(r["within_lab"] for r in rows))),
                   "median_k_sm": float(np.median([r["k"]["sm"] for r in rows])) if rows else None,
                   "median_singletons_avg12": float(np.median([sum(1 for x in r["sizes_avg12"] if x == 1) for r in rows])) if rows else None,
                   "median_largest_avg12": float(np.median([r["sizes_avg12"][0] for r in rows])) if rows else None,
                   "pairs_overlap": int(sum(r["overlap"] for r in rows)), "pairs_total": int(sum(r["pairs"] for r in rows)),
                   "median_ari_lab": float(np.median([r["ari_lab"] for r in rows])) if rows else None,
                   "median_ari_prev": float(np.median([r["ari_prev_month"] for r in rows if r.get("ari_prev_month") is not None])) if len(rows) > 1 else None,
                   "median_largest_cluster": float(np.median([r["sizes"][0] for r in rows])) if rows else None,
                   "median_singletons": float(np.median([sum(1 for s in r["sizes"] if s == 1) for r in rows])) if rows else None}
        C.log(f"a {e}: origins {n_or} mean n {eras[e]['mean_n']} within lab {eras[e]['pairs_within_lab']} avg12 {eras[e]['pairs_within_avg12']} sm {eras[e]['pairs_within_sm']} k_sm {eras[e]['median_k_sm']} "
              f"overlap {eras[e]['pairs_overlap']} ARI lab {eras[e]['median_ari_lab']} ARI prev {eras[e]['median_ari_prev']}")
    checks = {"a_units_E2_ge_40": units["2023-24H1"]["labelled"] >= 40, "a_units_E3_ge_60": units["2024H2-26H1"]["labelled"] >= 60,
              "a_origins_E2_ge_15": eras["E2"]["origins"] >= 15, "a_origins_E3_ge_20": eras["E3"]["origins"] >= 20,
              "a_mean_n_ge_k": all((eras[e]["mean_n"] or 0) > 2 * C.K_CLUS for e in C.CLUS_IS),
              "a_cluster_within_pairs_ge_500": all(eras[e]["pairs_within_sm"] >= 500 for e in C.CLUS_IS),
              "a_budget_matched_within_0.8_1.25": all(0.8 <= eras[e]["budget_ratio_sm"] <= 1.25 for e in C.CLUS_ERAS if eras[e]["origins"])}
    out = {"units": units, "eras": eras, "checks": checks, "n_symbols_panel": len(P["symbols"]) - 1}
    C.save("premise_a.json", out)
    return out


def _best_k(P, o, silhouette_score) -> int | None:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    from ai_trader.research.clustr import crypto as K

    b = K.origin_block(P, o, counts_only=True, variants=("avg12",))
    if b is None or "parts" not in b:
        return None
    from ai_trader.research.deskaud2 import common as DC
    from ai_trader.research.deskaud2 import sect as DS

    i = int(np.searchsorted(P["ts"], o))
    W = P["R"][i - DC.CORR_W + 1:i]
    js = np.array([P["symbols"].index(s) for s in b["syms"]])
    _, bb, _, _ = DS._corr_beta(W[:, 1:], W[:, 0], DC.CORR_MIN_OBS)
    rt = K._trail_corr(W, js, bb)
    c = np.where(np.isfinite(rt), rt, 0.0)
    d = np.clip(1 - (c + c.T) / 2, 0, 2)
    np.fill_diagonal(d, 0)
    Z = linkage(squareform(d, checks=False), "average")
    best, bk = -2, None
    for k in range(4, min(21, len(js) - 1)):
        lab = fcluster(Z, k, "maxclust")
        if len(set(lab)) < 2:
            continue
        s = silhouette_score(d, lab, metric="precomputed")
        if s > best:
            best, bk = s, k
    return bk


# ============================================================================ b: RB-1
def step_b() -> dict:
    from ai_trader.research.redata import sect as S

    P = _panel()
    ref = __import__("json").loads((C.ROOT / "data" / "research" / "redata" / "res_sect.json").read_text(encoding="utf-8"))["segments"]
    out, ok = {}, True
    for e in ("E1", "E2", "E3", "HO"):
        st = S.era_stat(S.era_blocks(P, e))
        r = ref[e]
        same = abs(st["delta"] - r["delta"]) < 1e-9 and st["origins"] == r["origins"] and st["pairs_within"] == r["pairs_within"] and st["pairs_cross"] == r["pairs_cross"]
        ok &= same
        out[e] = {"delta": st["delta"], "ref": r["delta"], "diff": st["delta"] - r["delta"], "origins": st["origins"], "pairs_within": st["pairs_within"],
                  "pairs_cross": st["pairs_cross"], "exact": same}
        C.log(f"b RB-1 {e}: {st['delta']:.6f} vs {r['delta']:.6f} exact {same}")
    res = {"rep_sect_bn": out, "checks": {"b_rb1_rep_sect_bn_exact": bool(ok)}}
    C.save("premise_b.json", res)
    return res


# ============================================================================ c: PS-1(d) crypto
def _sim_scen(P, betas, sds, n, seed, delta, drift_frac=None) -> dict:
    from ai_trader.research.clustr import crypto as K

    rng = np.random.default_rng(seed)
    acc = {e: {"D": [], "se": [], "dl": [], "dc": [], "dr": [], "pass": 0, "contra": 0, "ari": [], "D12": [], "pass12": 0, "contra12": 0}
           for e in C.CLUS_ERAS}
    joint = 0
    for _ in range(n):
        groups = K.drifted_groups(P, rng, drift_frac) if drift_frac else None
        Q = K.simulate(P, betas, sds, rng, delta=delta, groups=groups)
        vs = {}
        for e in C.CLUS_ERAS:
            bl = K.era_blocks(Q, e, variants=("sm", "avg12", "random"), rng=rng)
            st = K.era_stat(bl, "sm")
            s12 = K.era_stat(bl, "avg12")
            a = acc[e]
            vs[e] = st["verdict"]
            if st.get("D") is not None:
                a["D"].append(st["D"]), a["se"].append(st.get("se")), a["dl"].append(st.get("delta_B")), a["dc"].append(st.get("delta_A"))
                rr = K.era_stat(bl, "random")
                a["dr"].append(rr.get("delta_A"))
            a["pass"] += st["verdict"] == "supports"
            a["contra"] += st["verdict"] == "contradicts"
            a["pass12"] += s12["verdict"] == "supports"
            a["contra12"] += s12["verdict"] == "contradicts"
            if s12.get("D") is not None:
                a["D12"].append(s12["D"])
            truth = groups if groups is not None else P["sectors"]
            sym_ix = {s: j for j, s in enumerate(P["symbols"])}
            for b in bl[::6]:
                a["ari"].append(C.ari(b["parts"]["sm"], [truth[sym_ix[s]] for s in b["syms"]]))
        joint += all(vs[e] == "supports" for e in C.CLUS_IS)
    out = {}
    for e, a in acc.items():
        D = np.array([x for x in a["D"] if x is not None], float)
        se = np.array([x for x in a["se"] if x is not None], float)
        out[e] = {"n": n, "mean_D": float(D.mean()) if len(D) else None, "sd_D": float(D.std(ddof=1)) if len(D) > 1 else None,
                  "mean_se": float(np.nanmean(se)) if len(se) else None, "mean_delta_lab": float(np.nanmean(a["dl"])) if a["dl"] else None,
                  "mean_delta_clus": float(np.nanmean(a["dc"])) if a["dc"] else None, "mean_delta_random": float(np.nanmean(a["dr"])) if a["dr"] else None,
                  "pass_rate": a["pass"] / n, "contra_rate": a["contra"] / n, "median_ari_truth": float(np.median(a["ari"])) if a["ari"] else None,
                  "z": [float(d / s) for d, s in zip(a["D"], a["se"]) if s], "avg12": {"mean_D": float(np.mean(a["D12"])) if a["D12"] else None,
                  "pass_rate": a["pass12"] / n, "contra_rate": a["contra12"] / n}}
        if out[e]["sd_D"] and out[e]["mean_se"]:
            out[e]["se_ratio_sd_over_se"] = out[e]["sd_D"] / out[e]["mean_se"]
    out["joint_is_pass"] = joint / n
    return out


def step_c(n: int = C.N_SIM) -> dict:
    from ai_trader.research.redata import sect as S

    P = _panel()
    betas, sds = S.coin_params(P)
    res = {}
    for name, seed, delta, frac in (("null", 1, 0.0, None), ("planted_labels_0.054", 2, 0.054, None),
                                    ("drift_0.5_delta_0.08", 3, 0.08, 0.5), ("drift_0.3_delta_0.06", 4, 0.06, 0.3)):
        res[name] = _sim_scen(P, betas, sds, C.N_NULL if name == "null" else n, C.SEED + seed, delta, frac)
        C.log(f"c {name}: " + "; ".join(f"{e} D {res[name][e]['mean_D']} pass {res[name][e]['pass_rate']:.2f} contra {res[name][e]['contra_rate']:.2f} "
                                        f"sd/se {res[name][e].get('se_ratio_sd_over_se')} ari {res[name][e]['median_ari_truth']}" for e in C.CLUS_ERAS)
              + f"; joint {res[name]['joint_is_pass']}")
    nu = res["null"]
    mult = calib({e: nu[e]["z"] for e in C.CLUS_ERAS}, {e: len(K_origins(e)) - 1 for e in C.CLUS_ERAS})
    checks = {"c_null_pass_le_0.10": all(nu[e]["pass_rate"] <= 0.10 for e in C.CLUS_ERAS),
              "c_null_contra_le_0.10": all(nu[e]["contra_rate"] <= 0.10 for e in C.CLUS_ERAS),
              "c_null_random_partition_about_0": all(abs(nu[e]["mean_delta_random"] or 0) < 0.01 for e in C.CLUS_ERAS),
              "c_planted_recovered_ari_ge_0.3": all((res["planted_labels_0.054"][e]["median_ari_truth"] or 0) >= 0.3 for e in C.CLUS_IS),
              "c_planted_pass_le_0.10": all(res["planted_labels_0.054"][e]["pass_rate"] <= 0.10 for e in C.CLUS_ERAS)}
    res["checks"] = checks
    res["mult"] = mult
    res["power"] = {k: power_cal(res[k], mult, C.CLUS_ERAS, C.CLUS_IS) for k in res if k.startswith("drift")}
    for k in list(res):
        if isinstance(res[k], dict):
            for e in C.CLUS_ERAS:
                if e in res[k] and "z" in res[k][e]:
                    res[k][e]["z"] = [round(z, 4) for z in res[k][e]["z"]]
    C.save("premise_c.json", res)
    return res


# ============================================================================ f: futures counts + PS-1(d)
def step_f(n: int = 400) -> dict:
    from ai_trader.research import cotx_data as D
    from ai_trader.research.clustr import fut as F

    files = {}
    for tk in D.UNIVERSE:
        d = D.px(tk)
        files[tk] = None if d is None else {"first": str(d.index.min().date()), "last": str(d.index.max().date()), "rows": len(d)}
    Z = F.load_z()
    rows = F.run_blocks(Z, counts_only=True, arms=True)
    years = [r["year_info"] for r in rows if "year_info" in r]
    qs = [r for r in rows if "era" in r]
    qn = {e: sum(1 for r in qs if r["era"] == e) for e in C.FUT_ERAS}
    yy = []
    for a, b in zip(years, years[1:]):
        ma = {t: g for g, ts in a["members"].items() for t in ts}
        mb = {t: g for g, ts in b["members"].items() for t in ts}
        yy.append(C.ari([ma[t] for t in F.TICKERS], [mb[t] for t in F.TICKERS]))
    sims = {}
    for name, seed, rho, drift in (("null", 11, 0.0, False), ("planted_classes_0.3", 12, 0.3, False), ("drift_0.3_rho_0.3", 13, 0.3, True),
                                   ("drift_0.3_rho_0.15", 14, 0.15, True)):
        rng = np.random.default_rng(C.SEED + seed)
        acc = {e: {"D": [], "se": [], "pass": 0, "contra": 0, "D6": [], "pass6": 0, "contra6": 0} for e in C.FUT_ERAS}
        joint = 0
        for _ in range(n):
            gb = F.drift_groups(rng) if drift else None
            S = F.simulate(Z, rng, rho, gb)
            rr = F.run_blocks(S, arms=False, seed=int(rng.integers(1 << 30)))
            vs = {}
            for e in C.FUT_ERAS:
                st = F.era_stat(rr, e)
                s6 = F.era_stat(rr, e, "avg6")
                vs[e] = st["verdict"]
                if st.get("D") is not None and st.get("se"):
                    acc[e]["D"].append(st["D"]), acc[e]["se"].append(st["se"])
                if s6.get("D") is not None:
                    acc[e]["D6"].append(s6["D"])
                acc[e]["pass"] += st["verdict"] == "supports"
                acc[e]["contra"] += st["verdict"] == "contradicts"
                acc[e]["pass6"] += s6["verdict"] == "supports"
                acc[e]["contra6"] += s6["verdict"] == "contradicts"
            joint += all(vs[e] == "supports" for e in C.FUT_IS)
        sims[name] = {e: {"mean_D": float(np.mean(a["D"])) if a["D"] else None, "sd_D": float(np.std(a["D"], ddof=1)) if len(a["D"]) > 1 else None,
                          "mean_se": float(np.mean(a["se"])) if a["se"] else None, "pass_rate": a["pass"] / n, "contra_rate": a["contra"] / n,
                          "z": [float(d / s_) for d, s_ in zip(a["D"], a["se"])],
                          "avg6": {"mean_D": float(np.mean(a["D6"])) if a["D6"] else None, "pass_rate": a["pass6"] / n, "contra_rate": a["contra6"] / n}}
                      for e, a in acc.items()}
        sims[name]["joint_is_pass"] = joint / n
        C.log(f"f {name}: " + "; ".join(f"{e} D {sims[name][e]['mean_D']} sd {sims[name][e]['sd_D']} se {sims[name][e]['mean_se']} pass {sims[name][e]['pass_rate']:.3f} "
                                        f"contra {sims[name][e]['contra_rate']:.3f} | avg6 {sims[name][e]['avg6']}" for e in C.FUT_ERAS) + f"; joint {sims[name]['joint_is_pass']}")
    nu = sims["null"]
    mult = calib({e: nu[e]["z"] for e in C.FUT_ERAS}, {e: qn[e] - 1 for e in C.FUT_ERAS})
    checks = {"f_25_files_before_2005": sum(1 for t in F.TICKERS if files[t] and files[t]["first"] < "2005-01-01") == 25,
              "f_quarters_F1_40": qn["F1"] == 40, "f_quarters_F2_42": qn["F2"] == 42,
              "f_null_pass_le_0.10": all(nu[e]["pass_rate"] <= 0.10 for e in C.FUT_IS),
              "f_null_contra_le_0.10": all(nu[e]["contra_rate"] <= 0.10 for e in C.FUT_IS),
              "f_planted_pass_le_0.10": all(sims["planted_classes_0.3"][e]["pass_rate"] <= 0.10 for e in C.FUT_IS),
              "f_budget_matched_within_0.8_1.25": 0.8 <= np.mean([y["within_pairs"]["sm"] for y in years]) / 46 <= 1.25}
    power = {k: power_cal(sims[k], mult, C.FUT_ERAS, C.FUT_IS) for k in sims if k.startswith("drift")}
    for k in sims:
        for e in C.FUT_ERAS:
            sims[k][e]["z"] = [round(z, 4) for z in sims[k][e]["z"]]
    out = {"files": files, "tickers": list(F.TICKERS), "classes": C.FUT_CLASS, "quarters": qn, "years": years,
           "year_to_year_ari": yy, "median_year_to_year_ari": float(np.median(yy)), "median_ari_class": float(np.median([y["ari_class"] for y in years])),
           "median_ari_class_avg6": float(np.median([y["ari_class_avg6"] for y in years])),
           "mean_within_pairs": {k: float(np.mean([y["within_pairs"][k] for y in years])) for k in years[0]["within_pairs"]},
           "k_sm": [y.get("k_sm") for y in years], "k_gap": [y.get("k_gap") for y in years], "pca_share": {y["year"]: y.get("pca_share_pc1_3") for y in years},
           "calendar_rows": int(len(Z)), "sims": sims, "checks": checks, "mult": mult, "power": power}
    C.log(f"f: quarters {qn}; median ARI class {out['median_ari_class']}; year-to-year {out['median_year_to_year_ari']}; k_gap {out['k_gap']}")
    C.save("premise_f.json", out)
    return out


# ============================================================================ cal: multipliers over the null and an equal-skill world
EQUAL_SKILL = {"OSA-CLUS-SECT": ("c", "drift_0.3_delta_0.06"), "OSA-FUTCLUS-CAP": ("f", "planted_classes_0.3")}


def step_cal() -> dict:
    """PS-1(d) amendment: the multipliers are the larger of the null calibration and the calibration on an equal-skill world
    (crypto: blocks drifted from 30 % of the labels at delta 0.06, mean D about 0 with NW SEs 1.7x too small; futures: planted
    classes recovered by the clusters, D about 0), as SIGHAR took the largest tail over designs. Power is recomputed with them."""
    out = {}
    for hid, (k, eq) in EQUAL_SKILL.items():
        d = C.load(f"premise_{k}.json")
        sims = d if k == "c" else d["sims"]
        eras = C.CLUS_ERAS if k == "c" else C.FUT_ERAS
        is_keys = C.CLUS_IS if k == "c" else C.FUT_IS
        dfs = {e: (len(K_origins(e)) - 1 if k == "c" else d["quarters"][e] - 1) for e in eras}
        m0 = calib({e: sims["null"][e]["z"] for e in eras}, dfs)
        m1 = calib({e: sims[eq][e]["z"] for e in eras}, dfs)
        mult = {e: {"pass": max(m0[e]["pass"], m1[e]["pass"]), "contra": max(m0[e]["contra"], m1[e]["contra"]), "null": m0[e], "equal_skill": m1[e]}
                for e in eras}
        d["mult"] = mult
        d["power"] = {s: power_cal(sims[s], mult, eras, is_keys) for s in sims if s.startswith("drift")}
        cal_rates = {}
        for s in ("null", eq):
            cal_rates[s] = {e: {"pass": float(np.mean(np.asarray(sims[s][e]["z"]) > mult[e]["pass"])) if sims[s][e]["z"] else None,
                                "contra": float(np.mean(np.asarray(sims[s][e]["z"]) < -mult[e]["contra"])) if sims[s][e]["z"] else None} for e in eras}
        d["calibrated_rates"] = cal_rates
        ok = all((cal_rates[s][e]["pass"] or 0) <= 0.05 and (cal_rates[s][e]["contra"] or 0) <= 0.05 for s in cal_rates for e in eras)
        d["checks"][f"{k}_calibrated_false_rates_le_0.05"] = bool(ok)
        C.save(f"premise_{k}.json", d)
        out[hid] = {"mult": {e: (mult[e]["pass"], mult[e]["contra"]) for e in eras}, "power": d["power"], "rates": cal_rates}
        C.log(f"cal {hid}: mult {out[hid]['mult']}; power {d['power']}")
    return out


# ============================================================================ e: code checks
def step_e() -> dict:
    import ai_trader.research.clustr.common as CM
    import ai_trader.research.clustr.crypto as K
    import ai_trader.research.clustr.fut as F
    from ai_trader.research import cotx_data as D
    from ai_trader.research.deskaud2 import sect as DS
    from ai_trader.research.redata import sect as S

    t = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_clustr.py"], cwd=C.ROOT, capture_output=True, text=True)
    pins = {f"{fn.__module__}.{fn.__name__}": C.src_sha(fn) for fn in
            (S.load_panel, S.simulate, S.coin_params, DS.pair_corr, DS._corr_beta, D.clean_returns, D.px, CM.diff_stat, CM.cut_tree, CM.pooled_delta,
             CM.nw_lrv, CM.cut_matched, CM.within_pairs, K.origin_block, K.month_origins, K.era_stat, F.load_z, F.run_blocks, F.year_parts, F.era_stat, F.gap_k)}
    out = {"tests_rc": t.returncode, "tests_tail": t.stdout.strip().splitlines()[-1:] if t.stdout else [], "pins": pins, "n_pins": len(pins),
           "checks": {"e_tests_pass": t.returncode == 0}}
    C.save("premise_e.json", out)
    return out


SUPERSEDED = ("c_null_pass_le_0.10", "c_null_contra_le_0.10", "f_null_pass_le_0.10", "f_null_contra_le_0.10")


def assemble() -> dict:
    parts = {k: C.load(f"premise_{k}.json") for k in "abcfe"}
    checks = {}
    for v in parts.values():
        checks.update(v["checks"])
    # the nominal-t null-rate checks are superseded by the calibrated multipliers (step cal; the registered rule): reported, not gating
    sup = {k: checks.pop(k) for k in list(checks) if k in SUPERSEDED}
    pr = {"checks": checks, "n_checks": len(checks), "all_pass": all(checks.values()), "superseded_nominal_checks": sup,
          "power": {"OSA-CLUS-SECT": parts["c"]["power"], "OSA-FUTCLUS-CAP": parts["f"]["power"]},
          "mult": {"OSA-CLUS-SECT": parts["c"]["mult"], "OSA-FUTCLUS-CAP": parts["f"]["mult"]}}
    C.save("premise.json", pr)
    C.log(f"assemble: {sum(checks.values())} / {len(checks)} pass; failing {[k for k, v in checks.items() if not v]}")
    return pr


if __name__ == "__main__":
    steps = sys.argv[1:] or ["all"]
    fn = {"a": step_a, "b": step_b, "c": step_c, "f": step_f, "cal": step_cal, "e": step_e, "assemble": assemble}
    for s in (["a", "b", "c", "f", "cal", "e", "assemble"] if steps == ["all"] else steps):
        fn[s]()
