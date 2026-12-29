"""SENTAUD registered statistics (block SENTAUD in research/hypotheses.yaml). Light.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 400 --slots light --threads 1 --name sentaud --"
    SENTAUD_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.sentaud.run [clock|tone]

RB-1: refuses unless premise.gate() passes and every SENTAUD id is in the registry (SENTAUD_REGISTRY patches it in memory).
Writes res_clock.json / res_tone.json. The estimators below are pure and unit-tested; the premise pilot uses them on
placebo labels.
"""

from __future__ import annotations

import math
import sys

import numpy as np

from . import common as C

IDS = ("D-SENTAUD-0", "H-AUD-SENT-CLOCK", "H-AUD-TONE-LLM")


# ============================================================================ AUD-SENT-CLOCK estimators
def hour_matched_diff(hit, is_r, hour) -> tuple[float, float, float]:
    """(d, share_r, share_f) with share_f = sum_h w_h mean(hit | F, h), w_h = n_R(h) / n_R over hours holding both R and F
    rows; share_r over the R rows of those hours. NaNs if no hour holds both."""
    hit, is_r, hour = np.asarray(hit, float), np.asarray(is_r, bool), np.asarray(hour)
    hs = np.intersect1d(np.unique(hour[is_r]), np.unique(hour[~is_r]))
    if not len(hs):
        return float("nan"), float("nan"), float("nan")
    m_r = is_r & np.isin(hour, hs)
    n_r = m_r.sum()
    share_r = float(hit[m_r].mean())
    share_f = 0.0
    for h in hs:
        share_f += (np.sum(m_r & (hour == h)) / n_r) * float(hit[~is_r & (hour == h)].mean())
    return share_r - share_f, share_r, share_f


def cr_se_diff(hit, is_r, hour, day) -> tuple[float, float]:
    """(se, deff): day-clustered (CR1) linearised SE of hour_matched_diff's d, and its ratio to the unclustered variance
    (the two-proportion z with a day-cluster design effect)."""
    hit, is_r, hour, day = np.asarray(hit, float), np.asarray(is_r, bool), np.asarray(hour), np.asarray(day)
    hs = np.intersect1d(np.unique(hour[is_r]), np.unique(hour[~is_r]))
    if not len(hs):
        return float("nan"), float("nan")
    m_r = is_r & np.isin(hour, hs)
    n_r = m_r.sum()
    share_r = hit[m_r].mean()
    e = np.zeros(len(hit))
    e[m_r] = (hit[m_r] - share_r) / n_r
    for h in hs:
        mf = ~is_r & (hour == h)
        w = np.sum(m_r & (hour == h)) / n_r
        e[mf] = -w * (hit[mf] - hit[mf].mean()) / mf.sum()
    use = m_r | (~is_r & np.isin(hour, hs))
    _, inv = np.unique(day[use], return_inverse=True)
    G = int(inv.max() + 1)
    sums = np.bincount(inv, weights=e[use], minlength=G)
    v = (G / max(G - 1, 1)) * float(np.sum(sums ** 2))
    v0 = float(np.sum(e[use] ** 2))
    return math.sqrt(v), (v / v0 if v0 > 0 else float("nan"))


def tost_p_analytic(d: float, se: float, margin: float = C.MARGIN) -> float | None:
    if not (np.isfinite(d) and np.isfinite(se)) or se <= 0:
        return None
    p_up = C.norm_cdf((d - margin) / se)            # H1: d < +margin
    p_lo = 1.0 - C.norm_cdf((d + margin) / se)      # H1: d > -margin
    return float(max(p_up, p_lo))


def tost_p_boot(draws, margin: float = C.MARGIN) -> float | None:
    x = np.asarray(draws, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return float(max((1 + np.sum(x >= margin)) / (1 + len(x)), (1 + np.sum(x <= -margin)) / (1 + len(x))))


def boot_diff(hit, is_r, hour, day, B: int = C.N_BOOT, seed: int = C.SEED) -> np.ndarray:
    hit, is_r, hour = np.asarray(hit, float), np.asarray(is_r, bool), np.asarray(hour)
    return np.array([hour_matched_diff(hit[i], is_r[i], hour[i])[0] for i in C.day_draw_index(day, B, seed)], float)


def clock_cell(hit, is_r, hour, day, B: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    """One part: d, shares, day-bootstrap band and TOST p, analytic CR1 TOST p, gate, pass / fail."""
    hit, is_r, hour, day = np.asarray(hit, float), np.asarray(is_r, bool), np.asarray(hour), np.asarray(day)
    n_r, n_f = int(is_r.sum()), int((~is_r).sum())
    days_r = int(len(np.unique(day[is_r]))) if n_r else 0
    gate = n_r >= C.MIN_EVENTS and days_r >= C.MIN_DAYS
    d, sr, sf = hour_matched_diff(hit, is_r, hour) if n_r and n_f else (float("nan"),) * 3
    se, deff = cr_se_diff(hit, is_r, hour, day) if n_r and n_f else (float("nan"), float("nan"))
    dr = boot_diff(hit, is_r, hour, day, B, seed) if n_r and n_f else np.array([])
    lb, ub = C.q05_q95(dr)
    p_b = tost_p_boot(dr)
    p_a = tost_p_analytic(d, se)
    ok = gate and p_b is not None and p_b < 0.05
    fail = gate and lb is not None and (lb > C.MARGIN or ub < -C.MARGIN)
    return {"n_rising": n_r, "n_flat": n_f, "days_rising": days_r, "gate": bool(gate), "d": d, "share_rising": sr, "share_flat_matched": sf,
            "lb95": lb, "ub95": ub, "p_tost_boot": p_b, "se_cr1": se, "deff": deff, "p_tost_analytic": p_a,
            "pass": bool(ok), "fail": bool(fail), "B": int(len(dr))}


# ============================================================================ AUD-TONE-LLM estimators
def kappa(a, b) -> dict:
    """Unweighted Cohen's kappa of two 3-class labelings (-1 / 0 / 1) with the Fleiss-Cohen-Everitt (1969) large-sample SEs
    (non-null and null). kappa NaN if p_e = 1."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n == 0:
        return {"n": 0, "kappa": float("nan"), "se": float("nan"), "se0": float("nan"), "po": float("nan"), "pe": float("nan")}
    cats = np.array([-1, 0, 1])
    P = np.array([[np.mean((a == i) & (b == j)) for j in cats] for i in cats])
    r, c = P.sum(1), P.sum(0)
    po, pe = float(np.trace(P)), float(np.sum(r * c))
    if pe >= 1.0:
        return {"n": n, "kappa": float("nan"), "se": float("nan"), "se0": float("nan"), "po": po, "pe": pe, "table": P.tolist()}
    k = (po - pe) / (1 - pe)
    t1 = sum(P[i, i] * (1 - (r[i] + c[i]) * (1 - k)) ** 2 for i in range(3))
    t2 = (1 - k) ** 2 * sum(P[i, j] * (c[i] + r[j]) ** 2 for i in range(3) for j in range(3) if i != j)
    t3 = (k - pe * (1 - k)) ** 2
    var = max(t1 + t2 - t3, 0.0) / (n * (1 - pe) ** 2)
    var0 = max(pe + pe ** 2 - float(np.sum(r * c * (r + c))), 0.0) / (n * (1 - pe) ** 2)
    return {"n": n, "kappa": float(k), "se": math.sqrt(var), "se0": math.sqrt(var0), "po": po, "pe": pe, "table": P.tolist()}


def kappa_max(a, b) -> float:
    """Largest kappa the two marginals allow: (sum_i min(r_i, c_i) - p_e) / (1 - p_e)."""
    a, b = np.asarray(a), np.asarray(b)
    if not len(a):
        return float("nan")
    r = np.array([np.mean(a == c) for c in (-1, 0, 1)])
    c = np.array([np.mean(b == c) for c in (-1, 0, 1)])
    pe = float(np.sum(r * c))
    return float((np.sum(np.minimum(r, c)) - pe) / (1 - pe)) if pe < 1 else float("nan")


def tone_cell(a, b, day, B: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    a, b, day = np.asarray(a), np.asarray(b), np.asarray(day)
    n, nd = len(a), int(len(np.unique(day))) if len(day) else 0
    gate = n >= C.MIN_PART_MATCH and nd >= C.MIN_PART_DAYS
    K = kappa(a, b)
    dr = np.array([kappa(a[i], b[i])["kappa"] for i in C.day_draw_index(day, B, seed)], float) if n else np.array([])
    lb, ub = C.q05_q95(dr)
    fin = dr[np.isfinite(dr)]
    p_b = float((1 + np.sum(fin >= C.KAPPA_H0)) / (1 + len(fin))) if len(fin) else None
    p_a = C.norm_cdf((K["kappa"] - C.KAPPA_H0) / K["se"]) if np.isfinite(K["kappa"]) and K["se"] > 0 else None
    ok = gate and ub is not None and ub < C.KAPPA_H0 and K["kappa"] < C.KAPPA_POINT
    fail = gate and lb is not None and lb >= C.KAPPA_H0
    return {**K, "days": nd, "gate": bool(gate), "lb95": lb, "ub95": ub, "p_boot": p_b, "p_analytic": p_a, "pass": bool(ok), "fail": bool(fail),
            "B": int(len(fin))}


# ============================================================================ registry / RB-1
def require() -> None:
    from . import premise as P

    P.gate()
    reg = C.registry_patch()
    miss = [i for i in IDS if i not in reg]
    if miss:
        raise SystemExit(f"not registered yet: {miss}")


def clock() -> dict:
    import polars as pl

    from . import data as D
    from . import events as EV

    require()
    U = pl.read_parquet(C.OUT / "units_clock.parquet").filter(pl.col("known"))
    store = D.Store()
    rows = U.to_dicts()
    for u in rows:
        u["base_days"] = list(u["base_days"])
        f, mb, h = EV.hit_of(store, u)
        u["fwd"], u["base_mean"], u["hit"] = f, mb, int(h)
    res: dict = {"parts": {}, "falling_arm": {}, "desc": {}}
    for p in C.PARTS:
        R = [u for u in rows if u["part"] == p and u["group"] in ("rising", "flat")]
        res["parts"][p] = clock_cell([u["hit"] for u in R], [u["group"] == "rising" for u in R], [u["hour"] for u in R], [u["day"] for u in R])
        Fa = [u for u in rows if u["part"] == p and u["group"] in ("falling", "flat")]
        res["falling_arm"][p] = clock_cell([u["hit"] for u in Fa], [u["group"] == "falling" for u in Fa], [u["hour"] for u in Fa], [u["day"] for u in Fa])
    # descriptive slices (pooled over parts; not verdicts)
    R = [u for u in rows if u["group"] in ("rising", "flat")]

    def sl(f):
        S = [u for u in R if u["group"] == "flat" or f(u)]
        return clock_cell([u["hit"] for u in S], [u["group"] == "rising" for u in S], [u["hour"] for u in S], [u["day"] for u in S], B=500)

    res["desc"]["pooled"] = sl(lambda u: True)
    res["desc"]["rising_n6_le2"] = sl(lambda u: u["n6"] is not None and u["n6"] <= 2)
    res["desc"]["rising_n6_ge3"] = sl(lambda u: u["n6"] is not None and u["n6"] >= 3)
    S = [u for u in R if u["ticker"] in ("BTC", "ETH")]
    res["desc"]["btc_eth_only"] = clock_cell([u["hit"] for u in S], [u["group"] == "rising" for u in S], [u["hour"] for u in S], [u["day"] for u in S], B=500)
    res["desc"]["mean_fwd"] = {g: float(np.mean([u["fwd"] for u in rows if u["group"] == g])) for g in ("rising", "flat", "falling")}
    res["desc"]["mean_base"] = {g: float(np.mean([u["base_mean"] for u in rows if u["group"] == g])) for g in ("rising", "flat", "falling")}
    # archive-only sensitivity: printed labels on archived cards, same estimator, pooled
    res["desc"]["archive_printed"] = archive_sensitivity(store)
    C.save("res_clock.json", res)
    return res


def archive_sensitivity(store) -> dict:
    from . import data as D
    from . import events as EV

    snaps = D.snapshots()
    ev = D.evidence_hours(store, snaps, D.parse_collect_log())
    rows = []
    for s in snaps:
        if C.floor_hour(s["as_of"]) > C.CLOCK_END:
            continue
        for r in s["sent"].get("tickers", []):
            lab = r.get("trend")
            if lab == "rising" or (lab == "flat" and r.get("z_mentions") is not None):
                rows.append((r["ticker"], s["as_of"], lab, r.get("z_mentions"), None))
    U = EV.clock_units(store, rows, ev)
    U = [u for u in U if u["known"] and u["group"] in ("rising", "flat")]
    for u in U:
        u["hit"] = int(EV.hit_of(store, u)[2])
    return clock_cell([u["hit"] for u in U], [u["group"] == "rising" for u in U], [u["hour"] for u in U], [u["day"] for u in U], B=500)


def tone() -> dict:
    import polars as pl

    from . import events as EV

    require()
    U = pl.read_parquet(C.OUT / "units_tone.parquet")
    split = C.load("premise_units.json")["tone"]["split_day"]
    a = EV.cls3(U["tone"].to_numpy(), C.TONE_NEUTRAL)
    b = EV.cls3(U["pol"].to_numpy(), C.POL_NEUTRAL)
    day = U["day"].to_numpy()
    nn = (a != 0) & (b != 0)                     # registered metric: 2-class sign kappa where both are non-neutral
    res: dict = {"split_day": split, "n": int(len(a)), "n_both_nonneutral": int(nn.sum()), "void": bool(len(a) < C.MIN_MATCH),
                 "parts": {}, "desc": {}}
    for p in C.PARTS:
        m = ((day < split) if p == "A" else (day >= split)) & nn
        res["parts"][p] = tone_cell(a[m], b[m], day[m])
    res["desc"]["pooled_sign"] = tone_cell(a[nn], b[nn], day[nn], B=500)
    res["desc"]["pooled_3class"] = {**tone_cell(a, b, day, B=500), "kappa_max": kappa_max(a, b)}
    res["desc"]["lexicon_neutral_where_llm_polar"] = float(np.mean(a[b != 0] == 0)) if (b != 0).any() else None
    res["desc"]["sign_agreement_both_nonneutral"] = {"n": int(nn.sum()), "agree": float(np.mean(a[nn] == b[nn])) if nn.any() else None}
    from scipy.stats import spearmanr

    rho = spearmanr(U["tone"].to_numpy(), U["pol"].to_numpy())
    res["desc"]["spearman_tone_pol"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
    res["desc"]["lexicon_neutral_share"] = float(np.mean(a == 0))
    res["desc"]["llm_neutral_share"] = float(np.mean(b == 0))
    via = U["via"].to_numpy()
    res["desc"]["by_match"] = {v: kappa(a[via == v], b[via == v]) for v in sorted(set(via))}
    C.save("res_tone.json", res)
    return res


if __name__ == "__main__":
    for st in sys.argv[1:] or ("clock", "tone"):
        r = {"clock": clock, "tone": tone}[st]()
        C.log(st, {p: {k: r["parts"][p][k] for k in ("pass", "fail", "gate")} for p in C.PARTS})
