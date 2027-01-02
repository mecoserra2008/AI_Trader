"""SIDEH bookkeeping (added after the run; not frozen): labelled post hoc diagnostics (no verdict weight), multiplicity, the result
rows via hypotheses.record and the captured appends.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.sideh.record posthoc | record
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C
from . import premise as P

HALVES = tuple((f"{y}H{h}", C.ms(y, 1 if h == 1 else 7, 1), C.ms(y if h == 1 else y + 1, 7 if h == 1 else 1, 1)) for y in range(2021, 2027) for h in (1, 2)
               if C.ms(y, 1 if h == 1 else 7, 1) < C.E20.BN_END)


def posthoc() -> dict:
    """LABELLED POST HOC (chosen after the run; no verdict weight): where the hedged side gap sits in the distribution. (1) D with hR
    winsorised at the IS q01 / q99; (2) D without the 10 largest hR trades of either side (pooled IS); (3) the share of the longs'
    and shorts' summed hR carried by their 10 largest trades; (4) quantiles of hR by side; (5) D by calendar half-year."""
    T, F = P.trades(), C.load_npz("features.npz")
    out = {}
    dz = P._design(T, F, "IS")
    h, sd, blk = F["hR"][dz["ix"]], dz["side"], dz["blk"]
    q01, q99 = np.percentile(h, [1, 99])
    hw = np.clip(h, q01, q99)
    out["winsor_q01_q99"] = {"IS": C.diff2(hw, sd == -1, sd == 1, blk), "clip": [float(q01), float(q99)]}
    for e in C.IS_ERAS + ("HO",):
        d = P._design(T, F, e)
        out["winsor_q01_q99"][e] = C.diff2(np.clip(F["hR"][d["ix"]], q01, q99), d["side"] == -1, d["side"] == 1, d["blk"])
    keep = np.ones(len(h), bool)
    for s in (-1, 1):
        ii = np.flatnonzero(sd == s)
        keep[ii[np.argsort(h[ii])[-10:]]] = False
    out["without_top10_each_side_IS"] = C.diff2(h[keep], (sd == -1)[keep], (sd == 1)[keep], blk[keep])
    out["top10_share_of_sum"] = {n: {"sum": float(h[sd == s].sum()), "top10_sum": float(np.sort(h[sd == s])[-10:].sum())} for n, s in (("short", -1), ("long", 1))}
    out["quantiles_IS"] = {n: {str(q): float(np.percentile(h[sd == s], q)) for q in (5, 25, 50, 75, 90, 95, 99)} for n, s in (("short", -1), ("long", 1))}
    closed = (T["exit_ms"] < C.INF) & (T["symbol"] != C.BTC) & np.isfinite(F["hR"])
    e = T["entry_ms"]
    out["halves"] = {}
    for name, lo, hi in HALVES:
        m = closed & (e >= lo) & (e < hi)
        s_, l_ = m & (T["side"] == -1), m & (T["side"] == 1)
        if s_.sum() and l_.sum():
            out["halves"][name] = {"hR_D": float(F["hR"][s_].mean() - F["hR"][l_].mean()), "raw_D": float(T["net_r"][s_].mean() - T["net_r"][l_].mean()),
                                   "n_short": int(s_.sum()), "n_long": int(l_.sum())}
    C.save("posthoc.json", out)
    C.log("[posthoc]", out)
    return out


def record() -> list[dict]:
    from ai_trader.research.cryeq import common as CQ

    r = C.load("res.json")
    pr = C.load("premise.json")
    ph = C.load("posthoc.json")
    fam = {"MEC-SPECA-SIDEH-BN": "FORECAST", "DIR-SPECA-RESID-BN": "TREND", "OVL-SPECA-LONGONLY-BN": "TREND_OVERLAY"}
    lc = {"FORECAST": C.n_trials("FORECAST"), "TREND": C.n_trials("TREND"), "TREND_OVERLAY": C.n_trials("TREND_OVERLAY"), "PROGRAM": C.n_trials("PROGRAM"),
          "family_DESKAUD": C.ledger_family("DESKAUD"), "family_trend": C.ledger_family("trend"), "family_TRISK": C.ledger_family("TRISK")}
    ps = {k: r[k]["decisive_p"] for k in fam}
    pc = {k: r[k]["p_contra"] for k in fam}
    hm, hc = CQ.holm(ps), CQ.holm(pc)
    sd = {k: {fam[k]: CQ.sidak(ps[k], lc[fam[k]]), "PROGRAM": CQ.sidak(ps[k], lc["PROGRAM"]),
              "contra_" + fam[k]: CQ.sidak(pc[k], lc[fam[k]]), "contra_PROGRAM": CQ.sidak(pc[k], lc["PROGRAM"])} for k in fam}
    commits = {"premise_commit": "bceaaa4", "registered_commit": "c010974", "ledger_commit": "ec9225a"}
    rows = [C.record("D-SIDEH-P", "pooled", "inconclusive",
                     {"result": "descriptive", "descriptive": True, "checks": pr["checks"], "all_pass": pr["all_pass"], "registered_lines": pr["registered"],
                      "power": pr["power"], **commits, "tier3a_eligible": False},
                     note="D-SIDEH-P 13 / 13 checks; RB-1 exact (EDGE20 counts and per-era means, the pilot's side counts, SPECLIQ's SIDE cells); three fixes before registration (placebo-hedge worlds are hedge noise only: diagnostic, not in lines / p / power; DIR family 'trend' not the covered 'ws16_trend'; power on the real-statistic families).",
                     data="data/research/sideh/premise.json")]
    for k in fam:
        for cell, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
            c = r[k]["cells"][cell]
            m = {kk: c.get(kk) for kk in c}
            arms = r[k].get("arms") or {}
            m.update({"era_cells": {e: r[k]["cells"][e] for e in C.IS_ERAS}, "decisive_p": ps[k], "p_contra_IS": pc[k], "holm": hm[k], "holm_contra": hc[k],
                      "sidak": sd[k], "n_trials": lc, "arms": arms.get(cell) if k != "OVL-SPECA-LONGONLY-BN" else {a: v.get(cell) for a, v in arms.items()},
                      "posthoc_labelled": ph if k == "MEC-SPECA-SIDEH-BN" else None, "prior": C.PRIOR[k], "family": C.FAMILY[k], "tier3a": False,
                      "monte_carlo_floor": 1 / 1001 if k != "OVL-SPECA-LONGONLY-BN" else 1 / 501, **commits, "cross_regime": cell == "IS"})
            if k == "MEC-SPECA-SIDEH-BN":
                eras = " / ".join(f"{r[k]['cells'][e]['D']:+.3f} (t {r[k]['cells'][e]['t']:+.2f})" for e in C.IS_ERAS)
                note = (f"{cell}: hedged R shorts - longs = {c['mF']:+.3f} - {c['mA']:+.3f} = {c['D']:+.3f} R (n {c['nF']} / {c['nA']}), CR1 se {c['se']:.3f}, "
                        f"t {c['t']:+.2f} vs lo {c['lo']:.3f} / hi {c['hi']:.3f}; p_lo {c['p_lo']:.3f}" + (f"; eras E1 / E2 / E3 {eras}, none above hi" if cell == "IS" else ""))
            elif k == "DIR-SPECA-RESID-BN":
                note = (f"{cell}: mean hedged R {c['D']:+.3f} R (n {c['n']}), CR1 se {c['se']:.3f}, t {c['t']:+.2f} vs hi {c['hi']:.3f} / lo {c['lo']:.3f}; p_hi {c['p_hi']:.3f}"
                        + ("; eras " + " / ".join(f"{r[k]['cells'][e]['D']:+.3f}" for e in C.IS_ERAS) if cell == "IS" else ""))
            else:
                note = (f"{cell}: long-only - two-sided 3-slot book = {c['R_per_day_long']:+.4f} - {c['R_per_day_both']:+.4f} = {c['D']:+.4f} R/day "
                        f"({c['n_long']} / {c['n_both']} trades, {c['days']:.0f} days), t {c['t']:+.2f} vs hi {c['hi']:.3f} / lo {c['lo']:.3f}; p_hi {c['p_hi']:.3f}")
            rows.append(C.record(k, seg, r[k]["verdicts"][seg], m, note=note, data="data/research/sideh/res.json"))
    C.save("multiplicity.json", {"decisive_p": ps, "p_contra": pc, "holm": hm, "holm_contra": hc, "sidak": sd, "n_trials": lc})
    C.log({"holm": hm, "holm_contra": hc, "sidak": sd, "n_trials": lc})
    return rows


if __name__ == "__main__":
    for part in sys.argv[1:] or ["posthoc", "record"]:
        {"posthoc": posthoc, "record": record}[part]()
