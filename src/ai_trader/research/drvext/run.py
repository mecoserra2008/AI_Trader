"""MEC-DRVEXT-R72: the registered statistic (refuses to start before D-DRVEXT-P passed, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.drvext.run

EDGE20's frozen stream (edge20.book.walk, k 4.0), closed and open trades on every coin other than BTCUSDT. States = the 4h closes t of
an open position with t - entry >= 24 h and t strictly before its own exit (oiexh.common.state_idx), labelled by the card's driver
point replica as of t (common.btc_series / beta_at / fav_dir / point on the stream's 1h bars: BTC within DRIVER_SIG24 = 0.5 sigma_24h
of its 72 h extreme in the trade's favour). R72 = common.r72x (equal to oiexh.common.r72: H-CH3D-1's unit, stop on 1h bars, rule exit
ignored). Per era (by state time): D = mean R72(on) - mean R72(off), t = D / se (CR1 over 30-day state-time blocks,
oiexh.common.contrast_t). supports iff D < 0 and t < lo; contradicts iff D > 0 and t > hi (premise_a.json null_mec[e].design_t);
p_sup / p_con = the largest over the premise's null families of P(t_null <= t) / P(t_null >= t). IS = E2, E3 (both must support; any
contradicts -> contradicts); E1 an arm; HO supports iff IS supports and HO supports.
Companions (no verdict weight): class means and counts; the side-stratified D (on-share weighted longs / shorts contrasts: the
raw placebo worlds showed a side composition, premise amendment A1); BTC-hedged R72 (R72 - beta x side x BTC's log change over R72's window /
|ln(stop / entry)|; SPECLIQ's lesson, net beside hedged); BTC's own next 72 h in the trade's favour, in sigma_24h (does BTC turn at
the level test?); the L_driver VAR flag (level test or BTC's spec A fading for us); trade-weighted D; longs / shorts; P(R72 < -0.5);
R72 ending at the trade's own exit when that comes first; the ideation's forbidden within-trade permutation p (miscalibrated, premise).
Multiplicity: one id (Holm = p); Sidak at origin's ledger N (FORECAST via 'DESKAUD', PROGRAM).
"""

from __future__ import annotations

import numpy as np

from ai_trader.research.edge20 import book as B
from ai_trader.research.oiexh import run as ORUN

from . import common as C

HID = "MEC-DRVEXT-R72"


def _pvals(t: float, tnulls: dict) -> tuple[float, float]:
    vals = [np.asarray(v, float) for v in tnulls.values() if len(v)]
    ps = max(float((1 + np.sum(x <= t)) / (len(x) + 1)) for x in vals)
    pc = max(float((1 + np.sum(x >= t)) / (len(x) + 1)) for x in vals)
    return ps, pc


def main() -> dict:
    pr = C.gate()
    pa = C.load("premise_a.json")
    tn = C.load("premise_nulls.json")
    rng = np.random.default_rng(C.SEED + 4242)
    st = B.stream()
    closed, opened = B.walk(st)
    trades = closed + opened
    bs = C.btc_grid(st)
    Pn = C.panel(st, trades, bs)
    era = C.era_of(Pn["t"])
    own = np.empty(len(Pn["t"]))
    for n, tr in enumerate(trades):
        m = Pn["trade"] == n
        if m.any():
            own[m] = ORUN._own_exit_r72(tr, st["data"][tr["symbol"]], Pn["idx"][m], Pn["R72"][m])
    hed = C.hedged(Pn)
    gi = np.maximum(Pn["gi"], 0)
    bfwd = np.where(Pn["gi"] >= 0, Pn["fav"] * bs["fwd72"][gi] / bs["s24"][gi], np.nan)
    fad = C.fading(bs["s"], Pn["gi"], Pn["fav"])
    ldrv = np.where(Pn["lab"] == C.NA, C.NA, np.where((Pn["lab"] == C.ON) | fad, C.ON, C.OFF)).astype(np.int8)
    mec, comp = {}, {}
    for e in C.SEGS:
        m = era == e
        blk, G = C.era_blocks(Pn["t"][m], e)
        y, lab, side, trd = Pn["R72"][m], Pn["lab"][m], Pn["side"][m], Pn["trade"][m]
        D, t = C.contrast_t(*C.contrast_blocks(blk, lab, y, G, C.ON, C.OFF))
        D, t = float(D[0]), float(t[0])
        thr = pa["null_mec"][e]["design_t"]
        ps, pc = _pvals(t, tn["mec"][e])
        mec[e] = {"D": D, "t": t, "lo": thr["lo"], "hi": thr["hi"], "p_sup": ps, "p_con": pc, "blocks": G,
                  "n_on": int(((lab == C.ON) & np.isfinite(y)).sum()), "n_off": int(((lab == C.OFF) & np.isfinite(y)).sum()),
                  "pass": bool(D < 0 and t < thr["lo"]), "contra": bool(D > 0 and t > thr["hi"])}
        fin = np.isfinite(y)
        means = {C.LABELS[k]: (float(y[fin & (lab == k)].mean()) if (fin & (lab == k)).any() else None, int((fin & (lab == k)).sum())) for k in C.LABELS}
        perm = C.perm_within(trd * 1000 + blk, lab, y, rng, 999)
        perm = perm[np.isfinite(perm)]
        tw = []
        for k in (C.ON, C.OFF):
            mm = fin & (lab == k)
            _, inv = np.unique(trd[mm], return_inverse=True)
            tw.append(float(np.mean(np.bincount(inv, weights=y[mm]) / np.bincount(inv))) if mm.any() else float("nan"))

        def sub(mask, yy=y, ll=lab):
            dd, tt = C.contrast_t(*C.contrast_blocks(blk[mask], ll[mask], yy[mask], G, C.ON, C.OFF))
            fm = np.isfinite(yy) & mask
            return {"D": float(dd[0]), "t": float(tt[0]), "n_on": int((fm & (ll == C.ON)).sum()), "n_off": int((fm & (ll == C.OFF)).sum())}

        allm = np.ones(len(y), bool)
        lg, sh = sub(side > 0), sub(side < 0)
        w = lg["n_on"] / max(1, lg["n_on"] + sh["n_on"])
        comp[e] = {"side_stratified_D": w * lg["D"] + (1 - w) * sh["D"],
                   "on_share_longs_shorts": [lg["n_on"] / max(1, lg["n_on"] + lg["n_off"]), sh["n_on"] / max(1, sh["n_on"] + sh["n_off"])],
                   "mean_R72_longs_shorts": [float(np.nanmean(y[side > 0])), float(np.nanmean(y[side < 0]))],"class_means_n": means,
                   "P_R72_lt_-0.5": {C.LABELS[k]: float(np.mean(y[fin & (lab == k)] < -0.5)) if (fin & (lab == k)).any() else None for k in (C.ON, C.OFF)},
                   "ideation_perm": {"p_lo": float((1 + np.sum(perm <= D)) / (len(perm) + 1)), "p_hi": float((1 + np.sum(perm >= D)) / (len(perm) + 1)), "n_perm": int(len(perm))},
                   "trade_weighted_D": tw[0] - tw[1], "longs": lg, "shorts": sh,
                   "hedged_R72": {**sub(allm, yy=hed[m]), "mean_on": float(np.nanmean(hed[m][lab == C.ON])) if (lab == C.ON).any() else None,
                                  "mean_off": float(np.nanmean(hed[m][lab == C.OFF])) if (lab == C.OFF).any() else None},
                   "btc_next72_fav_sig24": {**sub(allm, yy=bfwd[m]), "mean_on": float(np.nanmean(bfwd[m][lab == C.ON])) if (lab == C.ON).any() else None,
                                            "mean_off": float(np.nanmean(bfwd[m][lab == C.OFF])) if (lab == C.OFF).any() else None},
                   "L_driver_var": sub(allm, ll=ldrv[m]),
                   "own_exit_arm": sub(allm, yy=own[m])}
        C.log(f"[MEC] {e}: {mec[e]} | {comp[e]}")
    cells = {e: {"pass": mec[e]["pass"], "contra": mec[e]["contra"]} for e in C.SEGS}
    v = C.verdicts(cells, C.IS)
    p = max(mec[e]["p_sup"] for e in C.IS)
    fam = C.ledger_family("DESKAUD")
    N = {"FORECAST": C.n_trials(fam), "PROGRAM": C.n_trials("PROGRAM")}
    mult = {"p": p, "holm": C.holm({HID: p}), "N": N, "family": fam,
            "sidak": {"FORECAST": C.sidak(p, N["FORECAST"]), "PROGRAM": C.sidak(p, N["PROGRAM"])},
            "p_con": max(mec[e]["p_con"] for e in C.IS)}
    out = {"verdicts": {HID: v}, "mec": mec, "companions": comp, "multiplicity": mult, "premise_all_pass": pr["all_pass"], "tier3a": False}
    C.save("res.json", out)
    C.log("[run] verdicts", out["verdicts"], mult)
    return out


if __name__ == "__main__":
    main()
