"""SPECLIQ bookkeeping (added after the run; not frozen): labelled post hoc diagnostics (no verdict weight), multiplicity, the result
rows via hypotheses.record and the captured appends.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.specliq.record posthoc | record
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C
from . import premise as P

HALVES = (("2025H1", C.ms(2025, 1, 1), C.ms(2025, 7, 1)), ("2025H2", C.ms(2025, 7, 1), C.ms(2026, 1, 1)), ("2026H1", C.ms(2026, 1, 1), C.ms(2026, 7, 1)))


def posthoc() -> dict:
    """LABELLED POST HOC (chosen after the run; no verdict weight): (1) the LIQ and SIDE differences by calendar half-year (IS);
    (2) SIDE with a per-trade beta-scaled hedge (the coin's OLS beta of hourly log returns on the basket over the 30 days before
    entry, clipped to [0, 3]) instead of beta 1; (3) SIDE without the 20 coins with most trades."""
    from ai_trader.research.bystream import common as BS

    S = BS.read_stream()
    F = P._feat()
    closed = S["exit_i"] < C.INF
    e = S["entry_ms"]
    out = {"halves": {}}
    for name, lo, hi in HALVES:
        m = closed & (e >= lo) & (e < hi)
        lab, sd = F["lab"], S["side"]
        a = {"liq_D": float(S["R"][m & (lab == 2)].mean() - S["R"][m & (lab == 0)].mean()),
             "side_hR_D": float(F["hR"][m & (sd < 0)].mean() - F["hR"][m & (sd > 0)].mean()),
             "side_raw_D": float(S["R"][m & (sd < 0)].mean() - S["R"][m & (sd > 0)].mean()),
             "n": int(m.sum()), "short_share": float(np.mean(sd[m] < 0))}
        out["halves"][name] = a
    # (2) beta-scaled hedge
    syms = list(F["syms"])
    t0 = C.GRID_START
    cum = F["cum"]
    bret = np.diff(np.r_[0.0, cum])
    beta = np.full(len(e), np.nan)
    for s in syms:
        b = C.read_bars(s)
        r = C.coin_returns(b, t0, len(cum))
        ii = np.flatnonzero(S["symbol"] == s)
        for i in ii:
            h1 = int((e[i] - t0) // C.H1)
            h0 = max(h1 - 720, 0)
            x, y = bret[h0:h1], r[h0:h1]
            ok = np.isfinite(y)
            if ok.sum() >= 200 and np.var(x[ok]) > 0:
                beta[i] = float(np.clip(np.cov(x[ok], y[ok])[0, 1] / np.var(x[ok], ddof=1), 0.0, 3.0))
    s_frac = np.abs(np.asarray(S["entry"], float) - np.asarray(S["stop"], float)) / np.asarray(S["entry"], float)
    hRb = S["R"] - S["side"] * np.nan_to_num(beta, nan=1.0) * F["move"] / s_frac
    top20 = set(np.asarray(sorted(syms, key=lambda s: -int((S["symbol"] == s).sum()))[:20]).tolist())
    not20 = np.asarray([s not in top20 for s in S["symbol"]])
    for sg in C.SEG_LIST:
        lo, hi = C.SEGS[sg]
        m = closed & (e >= lo) & (e < hi)
        sh, lg = m & (S["side"] < 0), m & (S["side"] > 0)
        out[f"beta_hedge_{sg}"] = {"D": float(np.nanmean(hRb[sh]) - np.nanmean(hRb[lg])), "mean_short": float(np.nanmean(hRb[sh])),
                                   "mean_long": float(np.nanmean(hRb[lg])), "beta_median": float(np.nanmedian(beta[m])),
                                   "beta_missing": int(np.isnan(beta[m]).sum())}
        out[f"without_top20_coins_{sg}"] = {"side_hR_D": float(F["hR"][sh & not20].mean() - F["hR"][lg & not20].mean()),
                                            "n": int((m & not20).sum())}
    C.save("posthoc.json", out)
    C.log("[posthoc]", out)
    return out


def record() -> list[dict]:
    from ai_trader.research.cryeq import common as CQ

    r = C.load("res.json")
    pr = C.load("premise.json")
    ph = C.load("posthoc.json")
    fam = {"MEC-SPECA-LIQ-BY": "FORECAST", "MEC-SPECA-SIDE-BY": "FORECAST", "OVL-SPECA-LIQBOOK-BY": "TREND_OVERLAY"}
    lc = {"FORECAST": C.n_trials("FORECAST"), "TREND_OVERLAY": C.n_trials("TREND_OVERLAY"), "PROGRAM": C.n_trials("PROGRAM"),
          "family_DESKAUD": C.ledger_family("DESKAUD"), "family_TRISK": C.ledger_family("TRISK")}
    ps = {k: r[k]["decisive_p"] for k in fam}
    pc = {k: r[k]["p_contra"] for k in fam}
    hm, hc = CQ.holm(ps), CQ.holm(pc)
    sd = {k: {fam[k]: CQ.sidak(ps[k], lc[fam[k]]), "PROGRAM": CQ.sidak(ps[k], lc["PROGRAM"]),
              "contra_" + fam[k]: CQ.sidak(pc[k], lc[fam[k]]), "contra_PROGRAM": CQ.sidak(pc[k], lc["PROGRAM"])} for k in fam}
    rows = [C.record("D-SPECLIQ-P", "pooled", "inconclusive",
                     {"result": "descriptive", "descriptive": True, "checks": pr["checks"], "all_pass": pr["all_pass"], "registered_lines": pr["registered"],
                      "power": pr["power"], "premise_commit": "136c59c", "registered_commit": "ae999cb", "ledger_commit": "dab0247", "tier3a_eligible": False},
                     note="D-SPECLIQ-P 12 / 12 checks; RB-1 exact (D-BYSTREAM-P, BYBOOK, D-SPECA-NOTIONAL); four rule fixes before registration (liquidity null not a null; centred permutations; whole-block bootstrap; book lines over six families).",
                     data="data/research/specliq/premise.json")]
    for k in fam:
        for sg in C.SEG_LIST:
            c = r[k]["cells"][sg]
            m = {kk: c.get(kk) for kk in c}
            arms = (r[k].get("arms") or {})
            m.update({"decisive_p": ps[k], "p_contra_IS": pc[k], "holm": hm[k], "holm_contra": hc[k], "sidak": sd[k], "n_trials": lc,
                      "arms": arms.get(sg) if k != "OVL-SPECA-LIQBOOK-BY" else {a: v.get(sg) for a, v in arms.items()},
                      "posthoc_labelled": ph, "prior": C.PRIOR[k], "family": C.FAMILY[k], "tier3a": False, "monte_carlo_floor": 1 / 1001,
                      "premise_commit": "136c59c", "registered_commit": "ae999cb", "ledger_commit": "dab0247", "one_regime": True})
            if k == "OVL-SPECA-LIQBOOK-BY":
                note = (f"{sg}: floor book (top tercile) - unrestricted, 3 slots: D {c['D']:+.4f} R/day (floor {c['R_per_day_floor']:+.4f}, unrestricted "
                        f"{c['R_per_day_unrestricted']:+.4f}; {c['n_floor']} / {c['n_unrestricted']} trades, {c['days']} days), t {c['t']:+.2f} vs {c['hi']:.3f} / {c['lo']:.3f}")
            else:
                what = "net R top - bottom tercile" if k == "MEC-SPECA-LIQ-BY" else "hedged R shorts - longs"
                note = (f"{sg}: {what} = {c['mF']:+.3f} - {c['mA']:+.3f} = {c['D']:+.3f} R (n {c['nF']} / {c['nA']}), CR1 se {c['se']:.3f}, t {c['t']:+.2f} "
                        f"vs {c['hi']:.3f} / {c['lo']:.3f}; p_hi {c['p_hi']:.3f}, p_lo {c['p_lo']:.3f}")
            rows.append(C.record(k, C.SEG_NAME[sg], r[k]["verdicts"][C.SEG_NAME[sg]], m, note=note, data="data/research/specliq/res.json"))
    C.save("multiplicity.json", {"decisive_p": ps, "p_contra": pc, "holm": hm, "holm_contra": hc, "sidak": sd, "n_trials": lc})
    C.log({"holm": hm, "holm_contra": hc, "sidak": sd, "n_trials": lc})
    return rows


if __name__ == "__main__":
    for part in sys.argv[1:] or ["posthoc", "record"]:
        {"posthoc": posthoc, "record": record}[part]()
