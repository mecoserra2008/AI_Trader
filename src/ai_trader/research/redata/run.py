"""REDATA runs (block rules as registered; refuse without the premise's all_pass, RB-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.redata.run <sect|wick|all>

sect  REP-SECT-BN per era (E1-E3 llm_in_sample, HO clean_holdout): Delta, NW SE, rule at 0.03; arms (reported): within-
      origin label permutation p (deskaud2.sect.permutation, B 2,000), per-sector Deltas with Holm, the protocol-structural
      sectors only (narrative ai / rwa / infra dropped), without D-BN1H-QA's six filler coins, co-stop rates.
wick  MEC-WICK-XR per era: registered excess at +15 min (k 4) against N_NULL martingale paths; arms (reported): +5 / +30 min,
      the crossing bar's own close, k 2.5, long / short, the ETH 1m arm (Binance spot, +15 min).
"""

from __future__ import annotations

import sys

import numpy as np

from ai_trader.research.redata import common as C


def sect() -> dict:
    from ai_trader.research.deskaud2 import sect as DS
    from ai_trader.research.deskxr import common as XC
    from ai_trader.research.redata import sect as S

    C.gate()
    P = S.load_panel()
    out = {"segments": {}, "arms": {"stable": {}, "no_filler": {}, "permutation": {}, "per_sector": {}}}
    Ps = S.subpanel(P, lambda s, v: v not in C.NARRATIVE)
    Pf = S.subpanel(P, lambda s, v: s not in XC.FILLER_COINS)
    for e in C.SECT_ERAS:
        bl = S.era_blocks(P, e)
        st = S.era_stat(bl)
        out["segments"][e] = st
        seg = DS.segment(bl, perm=True)
        out["arms"]["permutation"][e] = seg.get("permutation")
        out["arms"]["per_sector"][e] = seg.get("per_sector")
        out["segments"][e]["counts"] = seg.get("counts")
        out["arms"]["stable"][e] = S.era_stat(S.era_blocks(Ps, e))
        out["arms"]["no_filler"][e] = S.era_stat(S.era_blocks(Pf, e))
        C.log(f"sect {e}: Delta {st.get('delta')} lb {st.get('lb95')} ub {st.get('ub95')} {st['verdict']}")
    vs = {e: out["segments"][e]["verdict"] for e in C.SECT_ERAS}
    li = C.era_verdicts(vs, C.SECT_IS)
    p_is = max(out["segments"][e]["p"] for e in C.SECT_IS)   # intersection-union: the largest era p
    out["llm_in_sample"] = {"verdict": li, "era_verdicts": {e: vs[e] for e in C.SECT_IS}, "decisive_p": p_is}
    out["clean_holdout"] = {"verdict": vs["HO"], "decisive_p": out["segments"]["HO"]["p"]}
    out["strict_both_support"] = li == "supports" and vs["HO"] == "supports"
    C.save("res_sect.json", out)
    return out


def _wick_one(g, org, k, hz_bars, step, extra, eras, outs, h_reg, M, n_null, seed, label) -> dict:
    from ai_trader.research.redata import wick as W

    def era_fn(o):
        return {e: W.era_mask(o, e, hz_bars * step, extra * step, eras) for e in eras}

    lH, lL, lC = np.log(g["H"]), np.log(g["L"]), np.log(g["Cl"])
    u = W.crossings(lH, lL, lC, org, np.log(org["E"]), k, hz_bars, outs)
    ns = W.null_shares(g, org, k, hz_bars, n_null, seed, M, era_fn, outs=outs)
    res = {}
    em = era_fn(u["o"])
    for e, m in em.items():
        day = W.unit_day(u["tc"][m], g)
        r = {}
        for h in outs:
            nl = W.summarise_null(ns["draws"], e, h)
            r[f"h{h}"] = W.excess_test(u[f"safe{h}"][m], day, nl["mean"], nl["mc_se"], seed=seed + h) | {"null_sd": nl["sd"], "null_units": nl["n_units_mean"]}
        nl = W.summarise_null(ns["draws"], e, h_reg)
        for side, nm in ((1, "long"), (-1, "short")):
            ms_ = m & (u["side"] == side)
            r[f"side_{nm}"] = {"n": int(ms_.sum()), "share": float(u[f"safe{h_reg}"][ms_].mean()) if ms_.any() else None}
        r["registered"] = f"h{h_reg}"
        res[e] = r
        C.log(f"wick {label} {e}: {r[f'h{h_reg}'].get('share')} vs {nl['mean']} -> {r[f'h{h_reg}'].get('verdict')}")
    return res


def wick() -> dict:
    from ai_trader.research.redata import premise as PR
    from ai_trader.research.redata import wick as W

    C.gate()
    b5 = W.lake_bars("BTCUSDT", "5m", "bybit")
    g5 = W.grid(b5, C.M5)
    del b5
    s1 = W.sigma_1h("BTCUSDT", "bybit")
    org = W.origins(g5, s1, 12 * C.WICK_HZ, 7)
    out = {"k4": _wick_one(g5, org, C.WICK_K, 12 * C.WICK_HZ, C.M5, 7, C.WICK_ERAS, (0, 1, C.WICK_OUT, 6), C.WICK_OUT, C.NULL_M, C.N_NULL,
                           C.SEED + 100, "k4")}
    out["k25"] = _wick_one(g5, org, C.WICK_K_ARM, 12 * C.WICK_HZ, C.M5, 7, C.WICK_ERAS, (C.WICK_OUT,), C.WICK_OUT, C.NULL_M, 30, C.SEED + 200, "k2.5")
    del g5
    e1 = W.lake_bars("ETHUSDT", "1m", "binance")
    ge = W.grid(e1, C.M1)
    del e1
    se = W.sigma_1h("ETHUSDT", "binance")
    oe = W.origins(ge, se, 60 * C.WICK_HZ, 31)
    out["eth_1m"] = _wick_one(ge, oe, C.WICK_K, 60 * C.WICK_HZ, C.M1, 31, PR.ETH_ERAS, (15,), 15, C.NULL_M, 12, C.SEED + 300, "eth")
    k4 = out["k4"]
    vs = {e: k4[e][f"h{C.WICK_OUT}"]["verdict"] for e in C.WICK_ERAS}
    li = C.era_verdicts(vs, C.WICK_IS)
    p_is = max((k4[e][f"h{C.WICK_OUT}"].get("p_boot") or 1.0) for e in C.WICK_IS)
    out["llm_in_sample"] = {"verdict": li, "era_verdicts": {e: vs[e] for e in C.WICK_IS}, "decisive_p": p_is}
    out["clean_holdout"] = {"verdict": vs["HO"], "decisive_p": k4["HO"][f"h{C.WICK_OUT}"].get("p_boot")}
    out["strict_both_support"] = li == "supports" and vs["HO"] == "supports"
    C.save("res_wick.json", out)
    return out


if __name__ == "__main__":
    a = (sys.argv[1:] or ["all"])[0]
    if a in ("sect", "all"):
        sect()
    if a in ("wick", "all"):
        wick()
