"""CLUSX runs (block rules as registered; refuse without the premise's all_pass, RB-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.clusx.run <unmap|alt|fut|venue|all>

unmap  MEC-CLUS-UNMAP: D = Delta_clus - Delta_random on by1h unlabelled Bybit-only coins (IS 2025-01 .. 2026-06 origins;
       HO 2026-07 .. 11), NW lag 2, the premise's calibrated multipliers. Arms (nominal): Ward, 1.5 x budget, the share budget
       (each arm's own Delta against the primary's random comparator: a random partition's Delta is about 0 for any sizes,
       premise step c), the young subset (< 180 days listed, both coins), the labelled Bybit-only control (clusters vs random,
       labels vs random), weekly (Monday) re-clustering (NW lag 5).
alt    OSA-ALTBETA-CLAUSE: D = Delta_altbeta - Delta_labels on CLUSTR's bn1h design per era (E2, E3 IS; E1 reported; HO),
       NW lag 2, multipliers max(CLUSTR's, the premise null's). Arms: tercile, union, alt vs clusters, volume-weighted index.
fut    MEC-FUTCLUS-BTC: X = origins 2019 .. 2026 where BTC=F shares the ES / NQ cluster; chance = the size-based Poisson-
       binomial of the run's partitions (premise amendment); supports iff X >= 6 and P(X* >= X) < 0.05; contradicts iff
       X <= 2. Arms: Ward; the next-year correlation of BTC=F with the ES / NQ cluster vs the rest; the 2027 origin (2026
       window, partial) as the holdout; the donor-year chance (degenerate, reported).
venue  D-CLUS-VENUE: monthly adjusted Rand of by1h vs bn1h clusters on the coins with both files (descriptive).
"""

from __future__ import annotations

import sys

import numpy as np

from ai_trader.research.clusx import common as C


def _d(s):
    return s[0] / s[1] - s[2] / s[3] if s[1] > 0 and s[3] > 0 else float("nan")


def unmap() -> dict:
    from ai_trader.research.clusx import core as K
    from ai_trader.research.clusx import premise as PR

    pr = C.gate()
    P = K.load_by()
    lst = K.listing_days(P)
    org = PR.unmap_origins()
    tags = P["tags"]
    out = {"segments": {}, "arms": {}, "per_origin": {}, "control": {}}
    for s, os_ in org.items():
        bl = []
        for o in os_:
            young = np.array([False] + [(lst.get(x) is not None and o - lst[x] < C.YOUNG_D * C.DAY) for x in P["symbols"][1:]])
            b = K.block(P, o, tags == "unlab", np.random.default_rng(C.SEED + int(o // C.H1)), variants=("sm", "ward", "b15", "share"), young=young)
            if b is not None and "sums" in b:
                bl.append(b)
        m = pr["mult"]["MEC-CLUS-UNMAP"][s]
        st = C.cal_stat(K.seg_stat(bl), m["pass"], m["contra"])
        out["segments"][s] = st
        out["arms"][s] = {a: K.seg_stat(bl, a, "rand") for a in ("ward", "b15", "share")} | {"young": K.seg_stat(bl, "sm_young", "rand_young")}
        out["per_origin"][s] = [{"origin": C.iso(b["origin"]), "n": b["n"], "k": b["k"], "sizes": b["sizes"], "pairs_within": b["pairs_within"],
                                 "pairs_scored": b["pairs_scored"], "pairs_young": b.get("pairs_young"), "D_sm": _d(b["sums"]["sm"]) - _d(b["sums"]["rand"]),
                                 "delta_sm": _d(b["sums"]["sm"]), "delta_rand": _d(b["sums"]["rand"])} for b in bl]
        cl = K.seg_blocks(P, os_, tags == "lab", C.SEED + 7, variants=("sm", "lab"))
        out["control"][s] = {"clus_vs_random": K.seg_stat(cl, "sm", "rand"), "labels_vs_random": K.seg_stat(cl, "lab", "rand"),
                             "clus_vs_labels": K.seg_stat(cl, "sm", "lab"), "mean_n": float(np.mean([b["n"] for b in cl])) if cl else None}
        C.log(f"unmap {s}: D {st.get('D')} [{st.get('lb_cal')}, {st.get('ub_cal')}] {st['verdict']} (nominal {st.get('verdict_nominal')}); "
              f"arms {[(a, round(v.get('D') or 0, 4), v['verdict']) for a, v in out['arms'][s].items()]}; control {[(k, round(v.get('D') or 0, 4)) for k, v in out['control'][s].items() if isinstance(v, dict)]}")
    # weekly re-clustering arm (IS only; Mondays; NW lag 5)
    from ai_trader.research.deskaud2 import common as DC

    lo, hi = C.UNMAP_ERAS["IS"]
    mons = [int(o) for o in DC.mondays(max(lo, C.BY_T0 + C.W * C.H1), hi) if o + C.W * C.H1 <= hi]
    wb = K.seg_blocks(P, mons, tags == "unlab", C.SEED + 11, variants=("sm",))
    out["arms"]["IS"]["weekly"] = K.seg_stat(wb, "sm", "rand", lag=5)
    C.log(f"unmap weekly: {out['arms']['IS']['weekly'].get('D')} {out['arms']['IS']['weekly']['verdict']} ({len(wb)} Mondays)")
    out["llm_in_sample"] = {"verdict": out["segments"]["IS"]["verdict"], "decisive_p": out["segments"]["IS"].get("p_cal", 1.0)}
    out["clean_holdout"] = {"verdict": out["segments"]["HO"]["verdict"], "decisive_p": out["segments"]["HO"].get("p_cal", 1.0)}
    C.save("res_unmap.json", out)
    return out


def alt() -> dict:
    from ai_trader.research.clusx import alt as A
    from ai_trader.research.redata import sect as S

    pr = C.gate()
    P = S.load_panel()
    qv = A.load_qv(P)
    out = {"segments": {}, "arms": {}, "deltas": {}, "per_origin": {}}
    for e in ("E1",) + C.ALT_ERAS:
        bl = A.era_blocks(P, e, qv)
        if e in pr["mult"]["OSA-ALTBETA-CLAUSE"]:
            m = pr["mult"]["OSA-ALTBETA-CLAUSE"][e]
            st = C.cal_stat(A.era_stat(bl), m["pass"], m["contra"])
        else:
            st = A.era_stat(bl)
        out["segments"][e] = st
        out["arms"][e] = {"tercile": A.era_stat(bl, "tercile", "lab"), "union": A.era_stat(bl, "union", "lab"), "alt_vs_clusters": A.era_stat(bl, "alt", "sm"),
                          "altvw": A.era_stat(bl, "altvw", "lab"), "clusters_vs_labels": A.era_stat(bl, "sm", "lab")}
        out["per_origin"][e] = [{"origin": C.iso(b["origin"]), "n": b["n"], "m_alt": b["m_alt"], "target": b["target"], "alt_block": b["alt_block"],
                                 "D": _d(b["sums"]["alt"]) - _d(b["sums"]["lab"]), "overlap_alt_lab": b["overlap_alt_lab"], "overlap_alt_sm": b["overlap_alt_sm"]} for b in bl if "sums" in b]
        C.log(f"alt {e}: D {st.get('D')} [{st.get('lb_cal')}, {st.get('ub_cal')}] {st['verdict']}; arms {[(a, round(v.get('D') or 0, 4), v['verdict']) for a, v in out['arms'][e].items()]}")
    vs = {e: out["segments"][e]["verdict"] for e in C.ALT_IS}
    li = "contradicts" if "contradicts" in vs.values() else ("supports" if all(v == "supports" for v in vs.values()) else "inconclusive")
    out["llm_in_sample"] = {"verdict": li, "era_verdicts": vs, "decisive_p": max(out["segments"][e].get("p_cal", 1.0) for e in C.ALT_IS),
                            "E1_reported": out["segments"]["E1"]["verdict"]}
    out["clean_holdout"] = {"verdict": out["segments"]["HO"]["verdict"], "decisive_p": out["segments"]["HO"].get("p_cal", 1.0)}
    C.save("res_alt.json", out)
    return out


def fut() -> dict:
    from ai_trader.research.clusx import fut as FB

    pr = C.gate()
    Z, tk = FB.load_z26()
    rows, q = [], []
    for y in C.FUT_ORIGINS:
        r = FB.year_row(Z, tk, y)
        X, _ = FB.window(Z, y)
        lab, _ = FB.part(X, tk)
        r["size_chance"] = FB.size_chance(lab, tk)
        r["next_year"] = FB.next_year_corr(Z, tk, y, lab)
        r["ward"] = FB.year_row(Z, tk, y, "ward")["joined"]
        q.append(r["size_chance"])
        rows.append(r)
    X = int(sum(r["joined"] for r in rows))
    p = FB.pb_tail(q, X)
    v = "supports" if (X >= 6 and p < 0.05) else ("contradicts" if X <= 2 else "inconclusive")
    Xw = int(sum(r["ward"] for r in rows))
    ho = FB.year_row(Z, tk, C.FUT_PARTIAL)
    ny = [qq for r in rows for qq in r["next_year"]["quarters"] if qq["eq"] is not None and qq["rest"] is not None]
    out = {"rows": rows, "X": X, "n_origins": len(rows), "p_size_chance": p, "size_chance": q, "verdict": v, "X_ward": Xw, "holdout_2027_origin": ho,
           "next_year_mean_eq_minus_rest": float(np.mean([qq["eq"] - qq["rest"] for qq in ny])) if ny else None, "next_year_quarters": len(ny),
           "donor_p0": pr["fut"]["p0"],
           "llm_in_sample": {"verdict": v, "decisive_p": p if X >= 6 else 1.0},
           "clean_holdout": {"verdict": "inconclusive", "decisive_p": 1.0, "joined": ho["joined"], "note": "one origin (2026 window, half after the cutoff): no test possible"}}
    C.log(f"fut: X {X}/8 p {p:.4g} -> {v}; ward X {Xw}; joined per year {[(r['year'], r['joined'], r['btc_cluster'][:4]) for r in rows]}; 2027 origin {ho['joined']}")
    C.save("res_fut.json", out)
    return out


def venue() -> dict:
    from ai_trader.research.clusx import core as K
    from ai_trader.research.clusx import premise as PR
    from ai_trader.research.stresscorr.data import build_panel

    C.gate()
    P = K.load_by()
    tags = P["tags"]
    both = [s for j, s in enumerate(P["symbols"]) if j > 0 and tags[j] == "bn"]
    B = build_panel("bn", both, C.BY_T0, C.BY_END)
    assert np.array_equal(B["ts"], P["ts"])
    pj = {s: j for j, s in enumerate(P["symbols"])}
    bj = {s: j for j, s in enumerate(B["symbols"])}
    rows = {}
    for seg, os_ in PR.unmap_origins().items():
        rows[seg] = []
        for o in os_:
            i = int(np.searchsorted(P["ts"], o))
            cy, by_ = K.eligible(P, i, tags == "bn")
            cb, bb = K.eligible(B, i, np.ones(len(B["symbols"]), bool))
            sy = {P["symbols"][c]: bt for c, bt in zip(cy, by_)}
            sb = {B["symbols"][c]: bt for c, bt in zip(cb, bb)}
            com = sorted(set(sy) & set(sb))
            if len(com) < 10:
                continue
            Wy = P["R"][i - C.W + 1:i]
            Wb = B["R"][i - C.W + 1:i]
            ry = K.resid_corr(Wy[:, [pj[s] for s in com]], Wy[:, 0], np.array([sy[s] for s in com]))
            rb = K.resid_corr(Wb[:, [bj[s] for s in com]], Wb[:, 0], np.array([sb[s] for s in com]))
            tgt = C.BUDGET_PER_COIN * len(com)
            ly, _ = C.cut_budget(ry, tgt)
            lb, _ = C.cut_budget(rb, tgt)
            ly2, _ = C.cut_budget(ry, C.BUDGET_SHARE * len(com) * (len(com) - 1) / 2)
            lb2, _ = C.cut_budget(rb, C.BUDGET_SHARE * len(com) * (len(com) - 1) / 2)
            iu, ju = np.triu_indices(len(com), 1)
            wy, wb = ly[iu] == ly[ju], lb[iu] == lb[ju]
            rows[seg].append({"origin": C.iso(o), "n": len(com), "ari": C.ari(ly, lb), "ari_share": C.ari(ly2, lb2),
                              "ari_random": C.ari(np.random.default_rng(o // C.H1).permutation(ly), lb),
                              "pair_agreement_jaccard": float((wy & wb).sum() / max((wy | wb).sum(), 1)),
                              "trailing_corr_rho": float(np.corrcoef(np.nan_to_num(ry[iu, ju]), np.nan_to_num(rb[iu, ju]))[0, 1])})
        C.log(f"venue {seg}: median ARI {np.median([r['ari'] for r in rows[seg]]):.3f} share {np.median([r['ari_share'] for r in rows[seg]]):.3f} "
              f"random {np.median([r['ari_random'] for r in rows[seg]]):.3f} jaccard {np.median([r['pair_agreement_jaccard'] for r in rows[seg]]):.3f}")
    out = {"rows": rows, "summary": {seg: {k: float(np.median([r[k] for r in v])) for k in ("n", "ari", "ari_share", "ari_random", "pair_agreement_jaccard", "trailing_corr_rho")}
                                     for seg, v in rows.items() if v}}
    C.save("res_venue.json", out)
    return out


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    for k in (["unmap", "alt", "fut", "venue"] if a == ["all"] else a):
        {"unmap": unmap, "alt": alt, "fut": fut, "venue": venue}[k]()
