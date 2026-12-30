"""D2SCOPE statistics and placebo machinery (frozen at the premise commit; unit-tested).

Pairs, matching, winsorising and the ratio of sums are RELGAP's (relgap.data.pairs_matrix / anchors_for / trailing_median,
frozen at d2b4aa8): a (unit, release) pair counts when the release bar is valid, D2GATE's 8 baseline dates (previous
same-weekday days without any calendar event) are on the grid with >= 4 valid values, the earliest baseline is >= the unit's
first bar + 30 days (Binance; no warm-up for the Deribit design) and the trailing median is finite; every value of the pair
is capped at 50 x the unit's median r^2 of that bar over the 56 grid days before the release (event dates of the tested kind
left out). RR = sum_e N_e / sum_e D_e.

REP-D2FOMC-BN1H decision (registered): pooled llm_in_sample RR over E1 + E2 + E3 (units by the release's era) against 2,000
same-month placebo draws with the boundary multiplier 1.2 injected (relgap.stats.calib_rule: p = (1 + #{ref >= RR}) / 2,001,
p_low = (1 + #{ref <= RR}) / 2,001); passes iff RR >= 1.5, p < 0.05 and the era point RR > 1.0 in each of E1, E2, E3;
contradicts iff p_low < 0.05 or two IS eras have a point RR < 1.0. Companions: release-cluster percentile bootstrap (B
10,000; lb95 / ub95 = 5 / 95 %) and a Poisson QMLE (log link, offset ln baseline mean, release-clustered CR1 SE) whose
exp(b) equals RR (same estimating equation), with its one-sided p of H0 ln RR <= ln 1.2.

The placebo replaces every release by a random Tuesday .. Friday of the same calendar month that holds no calendar event
(relgap.placebo.pool / anchors); its own 8 baseline dates by D2GATE's matching; the injected multiplier c scales the placebo
release values before the cap. The era of a placebo is its release's (era boundaries are month starts).
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.relgap import data as RDA
from ai_trader.research.relgap import placebo as RPL
from ai_trader.research.relgap import stats as RST

from . import common as C


def qmle(N: np.ndarray, D: np.ndarray, h0: float = C.RR_H0) -> dict:
    """Poisson QMLE with offset: exp(b) = sum N / sum D; CR1 release-clustered SE of b; one-sided p of b <= ln h0."""
    N, D = np.asarray(N, float), np.asarray(D, float)
    k = D > 0
    N, D = N[k], D[k]
    G = len(N)
    if G < 2 or D.sum() <= 0 or N.sum() <= 0:
        return {"rr": None, "se_log": None, "p": None, "clusters": int(G)}
    rr = N.sum() / D.sum()
    s = N - rr * D
    H = rr * D.sum()
    se = math.sqrt(G / (G - 1) * np.sum(s ** 2)) / H
    z = (math.log(rr) - math.log(h0)) / se if se > 0 else float("nan")
    return {"rr": float(rr), "se_log": float(se), "z": float(z), "p": float(C.norm_sf(z)) if np.isfinite(z) else None, "clusters": int(G)}


def era_labels(anchors: list) -> list[str | None]:
    return [C.era_of(a[0]) for a in anchors]


def totals(Xd, pos, anchors, uo, first_ms, med, cap_k=C.CAP_K, mult: float = 1.0) -> dict:
    pm = RDA.pairs_matrix(Xd, pos, anchors, uo, first_ms, med, cap_k, mult=mult)
    pm["era"] = era_labels(anchors)
    return pm


def rr_by(pm: dict, eras: tuple[str, ...], min_rel: int = 1) -> float | None:
    sel = np.array([e in eras for e in pm["era"]], bool) & (pm["D"] > 0)
    if sel.sum() < min_rel:
        return None
    d = pm["D"][sel].sum()
    return float(pm["N"][sel].sum() / d) if d > 0 else None


def era_rrs(pm: dict, eras=C.IS_ERAS, min_rel: int = C.MIN_REL_IS) -> dict:
    return {e: rr_by(pm, (e,), min_rel) for e in eras}


def era_clause(er: dict) -> tuple[bool, int]:
    """(every IS era has a point RR > 1.0, number of IS eras with a point RR < 1.0). A missing era RR fails the first."""
    ok = all(v is not None and v > C.ERA_DIR for v in er.values())
    below = sum(1 for v in er.values() if v is not None and v < C.ERA_DIR)
    return ok, below


def era_p_low(er: dict, era_refs: dict | None) -> dict:
    """Per IS era: p_low = (1 + #{era placebo RR at the 1.2 boundary <= era RR}) / (n + 1) (None without a reference)."""
    out = {}
    for e, v in er.items():
        r = None if era_refs is None else era_refs.get(e)
        if v is None or r is None:
            out[e] = None
            continue
        r = np.asarray(r, float)
        r = r[np.isfinite(r)]
        out[e] = float((1 + np.sum(r <= v)) / (len(r) + 1)) if len(r) else None
    return out


def decide_primary(rr: float | None, er: dict, ref: np.ndarray, era_refs: dict | None = None) -> dict:
    """Pass: RR >= 1.5, calibrated p < 0.05 and every IS era's point RR > 1.0. Contradicts: calibrated p_low < 0.05, or two
    IS eras each with an era-level calibrated p_low < 0.05 against their own placebo reference at the 1.2 boundary
    (amended before registration: the ideation's 'two eras below 1.0' contradicted 12 % of placebo draws carrying RR 1.5)."""
    cr = RST.calib_rule(rr, ref, rr is not None and rr >= C.RR_H1)
    ok_era, below = era_clause(er)
    pl_e = era_p_low(er, era_refs)
    n_sig_low = sum(1 for v in pl_e.values() if v is not None and v < C.P_ALPHA)
    p = bool(cr["pass"] and ok_era)
    f = bool(cr["fail"] or n_sig_low >= 2)
    return cr | {"era_rr": er, "era_clause_ok": ok_era, "eras_below_1": below, "era_p_low_cal": pl_e, "eras_sig_low": n_sig_low,
                 "contradicts_by_ideation_era_clause": bool(below >= 2), "pass": p, "fail": f,
                 "verdict": "supports" if p else ("contradicts" if f else "inconclusive")}


def decide_simple(rr: float | None, ref: np.ndarray, h1: float = C.RR_H1) -> dict:
    return RST.calib_rule(rr, ref, rr is not None and rr >= h1)


def placebo_anchors(an: list, pool: dict, evd: set[int], rng) -> list:
    """Same-month placebo for every release (relgap.placebo.anchors); the placebo keeps its release's month (and era)."""
    return RPL.anchors(an, pool, evd, rng)


def placebo_stats(Xd, pos, an, pool, evd, effects: tuple, n_rep: int, seed: int, uo_fn, first_ms, med,
                  eras: tuple[str, ...] | None = C.IS_ERAS, min_rel_era: int = C.MIN_REL_IS, min_rel: int = C.MIN_REL_IS) -> dict:
    """Per draw and effect c: pooled RR over `eras` (all anchors when eras is None) and the era RRs. uo_fn(anchors) gives
    the (E x U) unit mask (None for no mask). Draws with fewer than min_rel placebo releases carrying a pair are NaN."""
    rng = np.random.default_rng(seed)
    pooled = {c: np.full(n_rep, np.nan) for c in effects}
    eras_out = {c: [] for c in effects}
    tot = {c: [] for c in effects}
    for i in range(n_rep):
        pa = placebo_anchors(an, pool, evd, rng)
        uo = uo_fn(pa) if uo_fn is not None else None
        for c in effects:
            pm = totals(Xd, pos, pa, uo, first_ms, med, mult=c)
            if eras is None:
                keep = pm["D"] > 0
                if keep.sum() >= min_rel:
                    pooled[c][i] = pm["N"][keep].sum() / pm["D"][keep].sum()
                    tot[c].append((pm["N"][keep], pm["D"][keep]))
                else:
                    tot[c].append(None)
                eras_out[c].append({})
                continue
            sel = np.array([e in eras for e in pm["era"]], bool) & (pm["D"] > 0)
            if sel.sum() >= min_rel:
                pooled[c][i] = pm["N"][sel].sum() / pm["D"][sel].sum()
                tot[c].append((pm["N"][sel], pm["D"][sel]))
            else:
                tot[c].append(None)
            eras_out[c].append(era_rrs(pm, eras, min_rel_era))
    return {"pooled": pooled, "eras": eras_out, "totals": tot}


def boot_rule_rates(totals: list, h0: float, h1: float, n: int = 100, seed: int = 1) -> dict:
    """The ideation's percentile-bootstrap rule (lb95 > h0 with RR >= h1 passes; ub95 < h0 contradicts) on placebo totals."""
    rng = np.random.default_rng(seed)
    ps = fs = k = 0
    for t in totals[:n]:
        if t is None:
            continue
        N, D = t
        W = C.cluster_counts(len(N), 2000, int(rng.integers(0, 2 ** 31)))
        _, ok, fail = RST.rr_quick(N, D, W, h0, h1)
        ps += ok
        fs += fail
        k += 1
    return {"pass_rate": ps / max(k, 1), "fail_rate": fs / max(k, 1), "n": k}


def eval_rule(sim: dict, n_ref: int, primary: bool) -> dict:
    """Draws [0, n_ref) at the boundary are the reference; draws [n_ref, end) at each c are tested with the registered rule."""
    ref = sim["pooled"][C.RR_H0][:n_ref]
    era_refs = None
    if primary:
        era_refs = {e: np.array([x.get(e) if x.get(e) is not None else np.nan for x in sim["eras"][C.RR_H0][:n_ref]], float) for e in C.IS_ERAS}
    out = {}
    for c, v in sim["pooled"].items():
        res = []
        for i in range(n_ref, len(v)):
            if not np.isfinite(v[i]):
                continue
            x = float(v[i])
            r = decide_primary(x, sim["eras"][c][i], ref, era_refs) if primary else decide_simple(x, ref)
            r["_x"] = x
            res.append(r)
        fin = v[np.isfinite(v) & (v > 0)]
        out[str(c)] = {"median": float(np.median(fin)) if len(fin) else None,
                       "pass_rate": float(np.mean([r["pass"] for r in res])) if res else None,
                       "fail_rate": float(np.mean([r["fail"] for r in res])) if res else None,
                       "calib_only_pass_rate": float(np.mean([r.get("p_cal") is not None and r["p_cal"] < C.P_ALPHA and r["_x"] >= C.RR_H1
                                                              for r in res])) if res else None,
                       "ideation_era_clause_fail_rate": float(np.mean([r.get("contradicts_by_ideation_era_clause", False) or r.get("p_low_cal", 1) < C.P_ALPHA
                                                                       for r in res])) if res and primary else None,
                       "n_test": len(res)}
    return out
