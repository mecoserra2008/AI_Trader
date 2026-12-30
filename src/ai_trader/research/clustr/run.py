"""CLUSTR runs (block rules as registered; refuse without the premise's all_pass, RB-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.clustr.run <crypto|fut|all>

crypto  OSA-CLUS-SECT per era (E2, E3 llm_in_sample; E1 reported; HO clean_holdout): D = Delta_clus - Delta_lab with the
        budget-matched average-linkage cut, NW lag 2, the premise's calibrated multipliers; arms (reported, nominal t bounds):
        the ideation's fixed k = 12, Ward budget-matched, Ward k = 12, average k 8 / 16, 2,160 h window, union, random.
fut     OSA-FUTCLUS-CAP per era (F1, F2 llm_in_sample; HO clean_holdout): D = Delta_clus - Delta_class with the budget-matched
        cut, NW lag 4, calibrated multipliers; arms: fixed k = 6, Ward budget-matched, Ward k = 6, gap-statistic k, random;
        PCA share of PC1-PC3 per year (descriptive).
"""

from __future__ import annotations

import sys

import numpy as np

from ai_trader.research.clustr import common as C


def _mult(pr: dict, hid: str, era: str) -> tuple[float, float]:
    m = pr["mult"][hid][era]
    return float(m["pass"]), float(m["contra"])


def _stat_cal(stat_fn, mp: float, mc: float) -> dict:
    """The registered rule with separate pass / contradict multipliers: supports iff D - mp SE > 0; contradicts iff
    D + mc SE < 0."""
    st = stat_fn(None)
    if st.get("D") is None or not st.get("se"):
        return {**st, "verdict": "inconclusive"}
    D, se = st["D"], st["se"]
    v = "supports" if D - mp * se > 0 else ("contradicts" if D + mc * se < 0 else "inconclusive")
    return {**st, "verdict": v, "mult_pass": mp, "mult_contra": mc, "lb_cal": D - mp * se, "ub_cal": D + mc * se,
            "p_cal": C.t_sf(D / se, st["df"]) if D > 0 else 1.0, "verdict_nominal": st["verdict"]}


def crypto() -> dict:
    from ai_trader.research.clustr import crypto as K
    from ai_trader.research.redata import sect as S

    pr = C.gate()
    P = S.load_panel()
    out = {"segments": {}, "arms": {}, "deltas": {}, "per_origin": {}}
    arms = ("avg12", "ward_sm", "ward12", "avg8", "avg16", "w2160", "union", "random")
    for e in C.CLUS_ERAS:
        bl = K.era_blocks(P, e)
        mp, mc = _mult(pr, "OSA-CLUS-SECT", e)
        st = _stat_cal(lambda m, bl=bl: K.era_stat(bl, "sm"), mp, mc)
        out["segments"][e] = st
        out["arms"][e] = {a: K.era_stat(bl, a) for a in arms}
        sb = [b for b in bl if "sums" in b]
        out["deltas"][e] = {k: C.single_stat(np.array([b["sums"][k] for b in sb if k in b["sums"]]), C.CLUS_LAG)
                            for k in ("lab", "sm", "avg12", "ward_sm", "union", "random")}
        out["per_origin"][e] = [{"origin": C.iso(b["origin"]), "n": b["n"], "k": b["k"], "pairs_within": b["pairs_within"], "pairs_scored": b.get("pairs_scored"),
                                 "D_sm": _d(b, "sm") - _d(b, "lab") if "sums" in b else None} for b in bl]
        C.log(f"crypto {e}: D {st.get('D')} [{st.get('lb_cal')}, {st.get('ub_cal')}] {st['verdict']} (nominal {st.get('verdict_nominal')}); "
              f"Delta lab {st.get('delta_B')} clus {st.get('delta_A')}; avg12 D {out['arms'][e]['avg12'].get('D')}")
    vs = {e: out["segments"][e]["verdict"] for e in C.CLUS_ERAS}
    li = C.era_verdicts(vs, C.CLUS_IS)
    p_is = max(out["segments"][e].get("p_cal", 1.0) for e in C.CLUS_IS)
    out["llm_in_sample"] = {"verdict": li, "era_verdicts": {e: vs[e] for e in C.CLUS_IS}, "decisive_p": p_is, "E1_reported": vs["E1"]}
    out["clean_holdout"] = {"verdict": vs["HO"], "decisive_p": out["segments"]["HO"].get("p_cal", 1.0)}
    C.save("res_crypto.json", out)
    return out


def _d(b, k):
    aW, nW, aC, nC = b["sums"][k]
    return aW / nW - aC / nC if nW > 0 and nC > 0 else float("nan")


def fut() -> dict:
    from ai_trader.research.clustr import fut as F

    pr = C.gate()
    Z = F.load_z()
    rows = F.run_blocks(Z, arms=True)
    qs = [r for r in rows if "era" in r]
    years = [r["year_info"] for r in rows if "year_info" in r]
    out = {"segments": {}, "arms": {}, "deltas": {}, "years": years, "quarters": [{k: v for k, v in r.items()} for r in qs]}
    for e in C.FUT_ERAS:
        mp, mc = _mult(pr, "OSA-FUTCLUS-CAP", e)
        st = _stat_cal(lambda m, e=e: F.era_stat(rows, e, "sm"), mp, mc)
        out["segments"][e] = st
        out["arms"][e] = {a: F.era_stat(rows, e, a) for a in ("avg6", "ward_sm", "ward6", "avg_gap", "random")}
        q = [r for r in qs if r["era"] == e and "sums" in r]
        out["deltas"][e] = {k: C.single_stat(np.array([r["sums"][k] for r in q]), C.FUT_LAG) for k in ("class", "sm", "avg6", "random")} if q else {}
        C.log(f"fut {e}: D {st.get('D')} [{st.get('lb_cal')}, {st.get('ub_cal')}] {st['verdict']} (nominal {st.get('verdict_nominal')}); "
              f"Delta class {st.get('delta_B')} clus {st.get('delta_A')}; avg6 D {out['arms'][e]['avg6'].get('D')}")
    vs = {e: out["segments"][e]["verdict"] for e in C.FUT_ERAS}
    li = C.era_verdicts(vs, C.FUT_IS)
    p_is = max(out["segments"][e].get("p_cal", 1.0) for e in C.FUT_IS)
    out["llm_in_sample"] = {"verdict": li, "era_verdicts": {e: vs[e] for e in C.FUT_IS}, "decisive_p": p_is}
    out["clean_holdout"] = {"verdict": vs["HO"], "decisive_p": out["segments"]["HO"].get("p_cal", 1.0)}
    C.save("res_fut.json", out)
    return out


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    if a[0] in ("crypto", "all"):
        crypto()
    if a[0] in ("fut", "all"):
        fut()
