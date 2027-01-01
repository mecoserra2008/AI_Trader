"""OVL-FCROWD-EXIT-WS16: the registered statistic (refuses to start before D-FCROWD-P passed, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fcrowd.run

EDGE20's frozen stream (edge20.book.walk, k 4.0), closed trades by entry era. Per trade: the card exit = a taker exit at the first
4h close strictly after entry and strictly before the trade's own exit at which the card's P_funding point fires on the trade's
side (common.pct_at on Binance funding, the card's window as coded; common.crowded); else the trade's own exit. Both arms carry the
funding paid from entry to their exit (common.funding_cum_r). d = R(card) - R(signal exit); D = mean d over the era's trades;
t = D / se (CR1 over 30-day entry blocks, edge20.common.t_stat). pass iff D > 0 and t > hi; contra iff D < 0 and t < lo
(premise_a.json null[e].design_t); p_hi / p_lo = the largest over the four null families (premise_nulls.json). common.verdicts
over E1, E2, E3 (IS) and HO. Companions (no verdict weight): the ideation's block label-swap test (miscalibrated, premise), D
without funding, longs / shorts, fired trades only, winners / losers. Arms (no weight): tighten the stop to 2 sigma_4h at the
trigger instead of exiting; the literal 90-day window; the card's core reversal-warning verdict (P_oi missing); HO with the open
trades marked at the last close.
Multiplicity: one id; Sidak at origin's ledger N (TREND_OVERLAY via 'TRISK', PROGRAM). tier3a only after a clean holdout pass.
"""

from __future__ import annotations

import numpy as np

from ai_trader.research.edge20 import book as B
from ai_trader.research.edge20 import common as E20

from . import common as C
from . import premise as P


def _cell(D: float, t: float, thr: dict, tnulls: list[np.ndarray]) -> dict:
    ph = max(float((1 + np.sum(x[np.isfinite(x)] >= t)) / (np.isfinite(x).sum() + 1)) for x in tnulls)
    pl = max(float((1 + np.sum(x[np.isfinite(x)] <= t)) / (np.isfinite(x).sum() + 1)) for x in tnulls)
    return {"D": float(D), "t": float(t), "hi": thr["hi"], "lo": thr["lo"], "p_hi": ph, "p_lo": pl,
            "pass": bool(D > 0 and t > thr["hi"]), "contra": bool(D < 0 and t < thr["lo"])}


def _Dt(d: np.ndarray, inv: np.ndarray, n_b: np.ndarray) -> tuple[float, float, np.ndarray]:
    d_b = np.bincount(inv, weights=d, minlength=len(n_b))
    D, t = C.t_stat(d_b, n_b)
    return float(D[0]), float(t[0]), d_b


def main() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    pr = C.gate()
    pa, na = C.load("premise_a.json"), C.load("premise_nulls.json")
    st = B.stream()
    closed, opened = B.walk(st)
    assert st["symbols"] == pa["symbols"] and len(closed) == pa["n_closed"]
    costs = TS._costs()
    fund = {s: C.load_funding(s) for s in st["symbols"]}
    rows, PC = P.per_trade(st, closed, fund, costs)
    fires = [C.first_fire(r["trig"]) for r in rows]
    R_sig = np.asarray([C.exit_r(r["mk"], None) for r in rows])
    R_card = np.asarray([C.exit_r(r["mk"], k) for r, k in zip(rows, fires, strict=True)])
    d = R_card - R_sig
    d_nf = np.asarray([C.exit_r(r["mk"], k, False) - C.exit_r(r["mk"], None, False) for r, k in zip(rows, fires, strict=True)])
    # arms
    tight = np.asarray([C.tighten_r(r["tr"], st["data"][r["tr"]["symbol"]], r["mk"], k, fund[r["tr"]["symbol"]], costs)[0] for r, k in zip(rows, fires, strict=True)]) - R_sig
    d90 = np.asarray([C.exit_r(r["mk"], C.first_fire(r["trig90"])) for r in rows]) - R_sig
    core = [C.core_reversal(r["tr"], st["data"][r["tr"]["symbol"]], r["mk"], r["pct"]) for r in rows]
    dcore = np.asarray([C.exit_r(r["mk"], C.first_fire(c)) for r, c in zip(rows, core, strict=True)]) - R_sig
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    side = np.asarray([t["side"] for t in closed])
    fired = np.asarray([k is not None for k in fires])
    win = np.asarray([float(t["net_r"]) > 0 for t in closed])
    cells, comp, arms, parts = {}, {}, {}, {}
    for k, e in enumerate(C.SEGS):
        lo, hi = C.ERAS[e]
        m = (ent >= lo) & (ent < hi)
        inv, n_b = P._blocks(ent[m], e)
        D, t, d_b = _Dt(d[m], inv, n_b)
        tn = [np.asarray(v, float) for v in na[e].values()]
        cells[e] = {**_cell(D, t, pa["null"][e]["design_t"], tn), "n": int(m.sum()), "blocks": int(len(n_b)), "fired": int(fired[m].sum()),
                    "meanR_signal": float(R_sig[m].mean()), "meanR_card": float(R_card[m].mean())}
        rng = np.random.default_rng(C.SEED + 1000 + k)
        comp[e] = {"flip_ideation": E20.flip_test(d_b, float(n_b.sum()), rng), "D_no_funding": _Dt(d_nf[m], inv, n_b)[:2],
                   "mean_funding_R_signal_arm": float(np.mean([rows[i]["mk"]["F"] for i in np.flatnonzero(m)])),
                   "longs": {"n": int((m & (side > 0)).sum()), "fired": int((m & (side > 0) & fired).sum()), "sum_d": float(d[m & (side > 0)].sum()),
                             "mean_d": float(d[m & (side > 0)].mean()) if (m & (side > 0)).any() else None},
                   "shorts": {"n": int((m & (side < 0)).sum()), "fired": int((m & (side < 0) & fired).sum()), "sum_d": float(d[m & (side < 0)].sum()),
                              "mean_d": float(d[m & (side < 0)].mean()) if (m & (side < 0)).any() else None},
                   "fired_only_mean_d": float(d[m & fired].mean()) if (m & fired).any() else None}
        w = win[m]
        dm = d[m]
        fm = fired[m]
        parts[e] = {"winners": int(w.sum()), "losers": int((~w).sum()), "winners_fired": int((w & fm).sum()), "losers_fired": int((~w & fm).sum()),
                    "sum_d_winners": float(dm[w].sum()), "sum_d_losers": float(dm[~w].sum()),
                    "mean_d_fired_winners": float(dm[w & fm].mean()) if (w & fm).any() else None,
                    "mean_d_fired_losers": float(dm[~w & fm].mean()) if (~w & fm).any() else None,
                    "winner_R_kept_share": float((R_sig[m][w] + dm[w]).sum() / R_sig[m][w].sum()) if w.any() else None}
        arms[e] = {}
        for name, dv in (("tighten_2sigma", tight), ("window_90d_literal", d90), ("core_reversal_verdict", dcore)):
            Da, ta, _ = _Dt(dv[m], inv, n_b)
            arms[e][name] = {"D": Da, "t": ta, "beyond_hi": bool(Da > 0 and ta > cells[e]["hi"]), "beyond_lo": bool(Da < 0 and ta < cells[e]["lo"])}
        arms[e]["core_reversal_verdict"]["fired"] = int(sum(C.first_fire(core[i]) is not None for i in np.flatnonzero(m)))
        arms[e]["window_90d_literal"]["fired"] = int(sum(C.first_fire(rows[i]["trig90"]) is not None for i in np.flatnonzero(m)))
    # HO with the open trades marked at the last close (both arms; funding to the last close)
    lo, hi = C.ERAS["HO"]
    ex_s, ex_c = [], []
    for o in opened:
        if lo <= o["entry_ms"] < hi:
            dd = st["data"][o["symbol"]]
            mk = C.trade_marks(o, dd, fund[o["symbol"]], costs)
            if len(mk["idx"]) == 0:
                continue
            last = len(mk["idx"]) - 1
            kf = C.first_fire(C.crowded(PC["pct"][o["symbol"]][mk["idx"]], int(o["side"])))
            ex_s.append(C.exit_r(mk, last))
            ex_c.append(C.exit_r(mk, kf if kf is not None else last))
    mh = (ent >= lo) & (ent < hi)
    ho_open = {"n_open": len(ex_s), "meanR_signal": float(np.r_[R_sig[mh], ex_s].mean()), "meanR_card": float(np.r_[R_card[mh], ex_c].mean()),
               "D": float(np.r_[R_card[mh], ex_c].mean() - np.r_[R_sig[mh], ex_s].mean())}
    vd = C.verdicts(cells, C.IS)
    p_hi = max(cells[e]["p_hi"] for e in C.IS)
    p_lo = max(cells[e]["p_lo"] for e in C.IS)
    fam = C.ledger_family("TRISK")
    n_f, n_p = C.n_trials(fam), C.n_trials("PROGRAM")
    mult = {"p_decisive_hi": p_hi, "p_decisive_lo": p_lo, "p_min_lo_any_IS_era": min(cells[e]["p_lo"] for e in C.IS), "ledger_family": fam,
            "n_trials": {fam: n_f, "PROGRAM": n_p}, "sidak_hi": {fam: C.sidak(p_hi, n_f), "PROGRAM": C.sidak(p_hi, n_p)},
            "sidak_lo_min": {fam: C.sidak(min(cells[e]["p_lo"] for e in C.IS), n_f), "PROGRAM": C.sidak(min(cells[e]["p_lo"] for e in C.IS), n_p)}}
    tier3a = bool(vd["llm_in_sample"] == "supports" and vd["clean_holdout"] == "supports")
    res = {"cells": cells, "companions": comp, "parts": parts, "arms": arms, "ho_with_open": ho_open, "verdict": vd, "multiplicity": mult,
           "tier3a": tier3a, "premise_all_pass": pr["all_pass"]}
    C.save("res.json", res)
    C.log("[run]", {e: (round(c["D"], 4), round(c["t"], 2), c["fired"], c["pass"], c["contra"]) for e, c in cells.items()}, vd)
    C.log("[run] arms", {e: {kk: (round(v["D"], 4), round(v["t"], 2)) for kk, v in a.items()} for e, a in arms.items()})
    C.log("[run] multiplicity", mult)
    return res


if __name__ == "__main__":
    main()
