"""MEC-OIEXH-R72 and OVL-OIEXH-EXIT-WS16: the registered statistics (refuse to start before D-OIEXH-P passed, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.oiexh.run

MEC-OIEXH-R72. EDGE20's frozen stream (edge20.book.walk, k 4.0), closed and open trades. States = the 4h closes t of an open position
with t - entry >= 24 h and t strictly before its own exit (common.state_idx), classified by the card's OI class replica as of t
(common.card_series / fav_of / klass on bn1h OI and the stream's 1h bars). R72 = common.r72 (H-CH3D-1's unit; the stop checked on
1h bars; rule exit ignored). Per era (by state time): D = mean R72(exhausting) - mean R72(fuelled), t = D / se (CR1 over 30-day
state-time blocks, common.contrast_t). supports iff D < 0 and t < lo; contradicts iff D > 0 and t > hi (premise_a.json
null_mec[e].design_t); p_sup / p_con = the largest over the premise's null families of P(t_null <= t) / P(t_null >= t).
IS = E2, E3 (both must support; any contradicts -> contradicts); E1 an arm; HO supports iff IS supports and HO supports.
Companions (no weight): class means and counts; the ideation's within-trade 30-day-block permutation (miscalibrated, premise);
trade-weighted D (each trade's class means, then the mean over trades); longs / shorts; covering - building against (VAR arm);
exhausting vs every other scored class; P(R72 < -0.5); R72 with the trade's own exit when it comes first (the ideation's literal
'P_min(t + 72 h, exit)').
OVL-OIEXH-EXIT-WS16. Closed trades by entry era; the card exit = a taker exit at the first 4h close strictly after entry, >= 24 h after
it and strictly before the own exit, whose state is 'exhausting'; funding paid included in both arms (FCROWD's helpers). d = R(card)
- R(signal); D = mean d; t over 30-day entry blocks (edge20.common.t_stat); pass iff D > 0 and t > hi; contra iff D < 0 and t < lo
(premise_a.json null_ovl[e].design_t). IS = E2, E3; E1 an arm. Companions: D without funding; fired winners / losers; longs / shorts.
Multiplicity: Holm over the two ids; Sidak at origin's ledger N (FORECAST via 'DESKAUD', TREND_OVERLAY via 'TRISK', PROGRAM).
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.edge20 import book as B

from . import common as C
from . import premise as P


def _pvals(t: float, tnulls: dict) -> tuple[float, float]:
    vals = [np.asarray(v, float) for v in tnulls.values() if len(v)]
    ps = max(float((1 + np.sum(x <= t)) / (len(x) + 1)) for x in vals)
    pc = max(float((1 + np.sum(x >= t)) / (len(x) + 1)) for x in vals)
    return ps, pc


def _own_exit_r72(tr: dict, d: dict, idx: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Arm: when the trade's own exit comes before t + 72 h, P_x = its exit price."""
    out = base.copy()
    if tr.get("exit_ms") is None:
        return out
    cm = np.asarray(d["close_ms"], np.int64)[idx]
    px = np.asarray(d["close"], float)[idx]
    den = abs(math.log(float(tr["stop"]) / float(tr["entry"])))
    m = (int(tr["exit_ms"]) < cm + C.H_R72 * C.H1) & np.isfinite(base)
    out[m] = int(tr["side"]) * (np.log(float(tr["exit"])) - np.log(px[m])) / den
    return out


def main() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    pr = C.gate()
    pa = C.load("premise_a.json")
    tn = C.load("premise_nulls.json")
    rng = np.random.default_rng(C.SEED + 4242)
    st = B.stream()
    closed, opened = B.walk(st)
    trades = closed + opened
    costs = TS._costs()
    oi = {s: C.load_oi(s) for s in st["symbols"]}
    series = {s: C.card_series(np.asarray(st["data"][s]["close_ms"], np.int64), oi[s], st["data"][s]["path"]) for s in st["symbols"]}
    Pn = C.panel(st, trades, series)
    era = C.era_of(Pn["t"])
    own = np.empty(len(Pn["t"]))
    for n, tr in enumerate(trades):
        m = Pn["trade"] == n
        if m.any():
            own[m] = _own_exit_r72(tr, st["data"][tr["symbol"]], Pn["idx"][m], Pn["R72"][m])
    mec, comp = {}, {}
    for e in C.SEGS:
        m = era == e
        blk, G = P._blocks(Pn["t"][m], e)
        y, lab, side, trd = Pn["R72"][m], Pn["lab"][m], Pn["side"][m], Pn["trade"][m]
        D, t = C.contrast_t(*C.contrast_blocks(blk, lab, y, G))
        D, t = float(D[0]), float(t[0])
        thr = pa["null_mec"][e]["design_t"]
        ps, pc = _pvals(t, tn["mec"][e])
        mec[e] = {"D": D, "t": t, "lo": thr["lo"], "hi": thr["hi"], "p_sup": ps, "p_con": pc, "blocks": G,
                  "n_exh": int(((lab == C.EXH) & np.isfinite(y)).sum()), "n_fuel": int(((lab == C.FUEL) & np.isfinite(y)).sum()),
                  "pass": bool(D < 0 and t < thr["lo"]), "contra": bool(D > 0 and t > thr["hi"])}
        fin = np.isfinite(y)
        means = {C.LABELS[k]: (float(y[fin & (lab == k)].mean()) if (fin & (lab == k)).any() else None, int((fin & (lab == k)).sum())) for k in C.LABELS}
        perm = C.perm_within(trd * 1000 + blk, lab, y, rng, 999)
        perm = perm[np.isfinite(perm)]
        tw = []
        for k in (C.EXH, C.FUEL):
            mm = fin & (lab == k)
            u, inv = np.unique(trd[mm], return_inverse=True)
            tw.append(float(np.mean(np.bincount(inv, weights=y[mm]) / np.bincount(inv))) if mm.any() else float("nan"))

        def sub(mask, a=C.EXH, b=C.FUEL, yy=y):
            dd, tt = C.contrast_t(*C.contrast_blocks(blk[mask], lab[mask], yy[mask], G, a, b))
            return {"D": float(dd[0]), "t": float(tt[0])}

        other = lab.copy()
        other[(lab != C.EXH) & (lab != C.NA)] = 9
        dd, tt = C.contrast_t(*C.contrast_blocks(blk, other, y, G, C.EXH, 9))
        comp[e] = {"class_means_n": means, "P_R72_lt_-0.5": {C.LABELS[k]: float(np.mean(y[fin & (lab == k)] < -0.5)) if (fin & (lab == k)).any() else None for k in (C.EXH, C.FUEL)},
                   "ideation_perm": {"p_lo": float((1 + np.sum(perm <= D)) / (len(perm) + 1)), "p_hi": float((1 + np.sum(perm >= D)) / (len(perm) + 1)), "n_perm": int(len(perm))},
                   "trade_weighted_D": tw[0] - tw[1], "longs": sub(side > 0), "shorts": sub(side < 0),
                   "covering_minus_building": sub(np.ones(len(y), bool), C.COV, C.BLD),
                   "exhausting_minus_other_scored": {"D": float(dd[0]), "t": float(tt[0])},
                   "own_exit_arm": sub(np.ones(len(y), bool), yy=own[m])}
        C.log(f"[MEC] {e}: {mec[e]} | {comp[e]}")
    cells = {e: {"pass": mec[e]["pass"], "contra": mec[e]["contra"]} for e in C.SEGS}
    v_mec = C.verdicts(cells, C.IS)
    # ---- overlay
    fund = {s: C.load_funding(s) for s in st["symbols"]}
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    d_all, d_nf, fired, win = [], [], [], []
    for t in closed:
        s = t["symbol"]
        dd_ = st["data"][s]
        mk = C.trade_marks(t, dd_, fund[s], costs)
        se = series[s]
        ix = mk["idx"]
        lab = C.klass(C.fav_of(se["dpx24"][ix], se["s24"][ix], int(t["side"])), se["dln24"][ix])
        k = C.first_fire((lab == C.EXH) & (mk["t"] - int(t["entry_ms"]) >= C.MIN_AGE_H * C.H1))
        d_all.append(C.exit_r(mk, k) - C.exit_r(mk, None))
        d_nf.append(C.exit_r(mk, k, False) - C.exit_r(mk, None, False))
        fired.append(k is not None)
        win.append(float(t["net_r"]) > 0)
    d_all, d_nf, fired, win = (np.asarray(x) for x in (d_all, d_nf, fired, win))
    sides = np.asarray([t["side"] for t in closed])
    R = np.asarray([t["net_r"] for t in closed], float)
    ovl, ovl_c = {}, {}
    for e in C.SEGS:
        lo, hi = C.ERAS[e]
        m = (ent >= lo) & (ent < hi)
        _, inv = np.unique(C.block_ids(ent[m], lo), return_inverse=True)
        n_b = np.bincount(inv).astype(float)
        D, t = C.t_stat(np.bincount(inv, weights=d_all[m]), n_b)
        D, t = float(D[0]), float(t[0])
        thr = pa["null_ovl"][e]["design_t"]
        vals = [np.asarray(v, float) for v in tn["ovl"][e].values()]
        ph = max(float((1 + np.sum(x >= t)) / (len(x) + 1)) for x in vals)
        pl = max(float((1 + np.sum(x <= t)) / (len(x) + 1)) for x in vals)
        ovl[e] = {"D": D, "t": t, "hi": thr["hi"], "lo": thr["lo"], "p_hi": ph, "p_lo": pl, "n": int(m.sum()), "fired": int(fired[m].sum()),
                  "meanR_signal": float(R[m].mean()), "pass": bool(D > 0 and t > thr["hi"]), "contra": bool(D < 0 and t < thr["lo"])}
        fw, fl = m & fired & win, m & fired & ~win
        ovl_c[e] = {"D_without_funding": float(d_nf[m].mean()), "fired_winners_mean_d": float(d_all[fw].mean()) if fw.any() else None, "fired_winners": int(fw.sum()),
                    "winners": int((m & win).sum()), "fired_losers_mean_d": float(d_all[fl].mean()) if fl.any() else None, "fired_losers": int(fl.sum()),
                    "longs_mean_d": float(d_all[m & (sides > 0)].mean()), "shorts_mean_d": float(d_all[m & (sides < 0)].mean())}
        C.log(f"[OVL] {e}: {ovl[e]} | {ovl_c[e]}")
    v_ovl = C.verdicts({e: {"pass": ovl[e]["pass"], "contra": ovl[e]["contra"]} for e in C.SEGS}, C.IS)
    # ---- multiplicity
    p_mec = max(mec[e]["p_sup"] for e in C.IS)
    p_ovl = max(ovl[e]["p_hi"] for e in C.IS)
    hm = C.holm({"MEC-OIEXH-R72": p_mec, "OVL-OIEXH-EXIT-WS16": p_ovl})
    N = {"FORECAST": C.n_trials(C.ledger_family("DESKAUD")), "TREND_OVERLAY": C.n_trials(C.ledger_family("TRISK")), "PROGRAM": C.n_trials("PROGRAM")}
    mult = {"p": {"MEC-OIEXH-R72": p_mec, "OVL-OIEXH-EXIT-WS16": p_ovl}, "holm": hm, "N": N,
            "sidak": {"MEC-OIEXH-R72": {"FORECAST": C.sidak(p_mec, N["FORECAST"]), "PROGRAM": C.sidak(p_mec, N["PROGRAM"])},
                      "OVL-OIEXH-EXIT-WS16": {"TREND_OVERLAY": C.sidak(p_ovl, N["TREND_OVERLAY"]), "PROGRAM": C.sidak(p_ovl, N["PROGRAM"])}},
            "families": {"DESKAUD": C.ledger_family("DESKAUD"), "TRISK": C.ledger_family("TRISK"), "challenge3d": C.ledger_family("challenge3d")}}
    out = {"verdicts": {"MEC-OIEXH-R72": v_mec, "OVL-OIEXH-EXIT-WS16": v_ovl}, "mec": mec, "mec_companions": comp, "ovl": ovl, "ovl_companions": ovl_c,
           "multiplicity": mult, "premise_all_pass": pr["all_pass"], "tier3a": False}
    C.save("res.json", out)
    C.log("[run] verdicts", out["verdicts"], mult)
    return out


if __name__ == "__main__":
    main()
