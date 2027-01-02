"""MEC-LZONE-R72: the registered statistic (refuses to start before D-LZONE-P passed, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chrest.run

Panel: chmom.panel.build on EDGE20's frozen Binance stream; Z per state from the premise's cached zone series (sha256 in premise.json):
z_up for longs, z_dn for shorts at the state's 4h close. Per era (state time), over states with a finite R72 and a scored Z:
D_Z = mean R72(Z on) - mean R72(Z off), t = D_Z / CR1 se over 30-day blocks; pass iff D_Z < 0 and t < lo; contra iff D_Z > 0 and t > hi
(premise_a.json null[e].design_t). IS supports iff E2 and E3 pass; contradicts iff E2 and E3 both contra; HO supports iff IS supports
and HO passes, contradicts iff HO contra. E1 an arm.
Companions (no verdict weight): the pre-stated fixed-horizon arm (stop ignored) against its own lines (null_fh); BTC-hedged R72
(non-BTC states) against its own lines (null_hedged) beside net on the same states; P(stop within 72 h) on / off beside the random-walk
worlds' rates; side-stratified D_Z; confluence 2 vs >= 3; the zone card's hold probability above vs at-or-below its geometric null; the
own-exit arm; overlap with F_M; zone touch / break within 72 h on Z-on states (VAR 8; touch = a 1h bar reaches the near edge; break =
a 1h bar trades 1 sigma_1h beyond the far edge; descriptive).
Multiplicity: one id in this part (Holm trivial); Sidak at origin's ledger N (FORECAST via DESKAUD, PROGRAM).
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.chmom import common as CM
from ai_trader.research.chmom import panel as PN
from ai_trader.research.edge20 import book as B

from . import common as C
from . import premise as PR

HID = "MEC-LZONE-R72"


def _comb(cells: dict) -> dict:
    if all(cells[e]["pass"] for e in CM.IS):
        v_is = "supports"
    elif all(cells[e]["contra"] for e in CM.IS):
        v_is = "contradicts"
    else:
        v_is = "inconclusive"
    h = cells["HO"]
    v_ho = "supports" if (v_is == "supports" and h["pass"]) else ("contradicts" if h["contra"] else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


def _sub(blk, lab, y, G, mask):
    dd, tt = CM.contrast_t(*CM.cb(blk[mask], lab[mask], y[mask], G))
    fm = mask & np.isfinite(y)
    return {"D": float(dd[0]), "t": float(tt[0]), "n_on": int((fm & (lab == CM.ON)).sum()), "n_off": int((fm & (lab == CM.OFF)).sum())}


def touch_break(P: dict, st: dict, trades: list[dict], ZG: dict, syms: list[str], rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For states `rows` (Z on): touched (a 1h bar in (t, t + 72 h] reaches the hit zone's near edge) and broken (trades 1 sigma_1h beyond
    its far edge). NaN where the path does not reach t + 72 h."""
    T, Bk = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for k, i in enumerate(rows):
        tr = trades[int(P["trade"][i])]
        s = tr["symbol"]
        g = ZG[s]
        j = int(P["idx"][i])
        side = int(P["side"][i])
        sd = "up" if side > 0 else "dn"
        d, w, s1 = g[f"d_hit_{sd}"][j], g[f"w_hit_{sd}"][j], g["s1"][j]
        if not (np.isfinite(d) and np.isfinite(s1)):
            continue
        p = st["data"][s]["path"]
        ts = np.asarray(p["ts"], np.int64)
        t = int(P["t"][i])
        i0 = int(np.searchsorted(ts, t, side="left"))
        i1 = int(np.searchsorted(ts + CM.H1, t + 72 * CM.H1, side="right"))
        if i1 <= i0 or int(ts[-1]) + CM.H1 < t + 72 * CM.H1:
            continue
        c0 = math.log(float(st["data"][s]["close"][j]))
        near = c0 + side * d * s1
        far = near + side * w * s1
        if side > 0:
            hh = np.log(np.asarray(p["h"], float)[i0:i1]).max()
            T[k], Bk[k] = float(hh >= near), float(hh >= far + s1)
        else:
            ll = np.log(np.asarray(p["l"], float)[i0:i1]).min()
            T[k], Bk[k] = float(ll <= near), float(ll <= far - s1)
    return T, Bk


def main() -> dict:
    pr = C.gate()
    pa = C.load("premise_a.json")
    tn = C.load("premise_nulls.json")
    st = B.stream()
    closed, opened = B.walk(st)
    trades = closed + opened
    syms = st["symbols"]
    G = PN.grids(st)
    P = PN.build(st, trades, G)
    ZG = PR.zone_grids(st)
    Z = PR.z_flags(P, ZG, syms)
    y = P["R72"]
    conf = np.zeros(len(y), np.int8)
    ph, pn = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for n_s, s in enumerate(syms):
        q = P["sym"] == n_s
        ix, sd = P["idx"][q], P["side"][q]
        conf[q] = np.where(sd > 0, ZG[s]["c_hit_up"][ix], ZG[s]["c_hit_dn"][ix])
        ph[q] = np.where(sd > 0, ZG[s]["ph_hit_up"][ix], ZG[s]["ph_hit_dn"][ix])
        pn[q] = np.where(sd > 0, ZG[s]["pn_hit_up"][ix], ZG[s]["pn_hit_dn"][ix])
    mec, comp = {}, {}
    for e in CM.SEGS:
        m = P["era"] == e
        blk, Gb = CM.era_blocks(P["t"][m], e)
        lab = Z[m]
        ym = y[m]
        D, t = CM.contrast_t(*CM.cb(blk, lab, ym, Gb))
        D, t = float(D[0]), float(t[0])
        thr = pa["null"][e]["design_t"]
        ps, pc = CM.pvals(t, tn[e]["Z"])
        fin = np.isfinite(ym)
        mec[e] = {"D": D, "t": t, "lo": thr["lo"], "hi": thr["hi"], "p_sup": ps, "p_con": pc, "blocks": Gb,
                  "n_on": int(((lab == CM.ON) & fin).sum()), "n_off": int(((lab == CM.OFF) & fin).sum()),
                  "mean_on": float(ym[fin & (lab == CM.ON)].mean()), "mean_off": float(ym[fin & (lab == CM.OFF)].mean()),
                  "rw_centre_D_Z": pa["null"][e]["rw_centre_D_Z_R72"], "pass": bool(D < 0 and t < thr["lo"]), "contra": bool(D > 0 and t > thr["hi"])}
        side = P["side"][m]
        fh = P["R72_fh"][m]
        Df, tf = CM.contrast_t(*CM.cb(blk, lab, fh, Gb))
        lf = pa["null_fh"][e]["lines"]
        hed = P["hedged"][m]
        nb = np.isfinite(hed)
        Dh, th = CM.contrast_t(*CM.cb(blk[nb], lab[nb], hed[nb], Gb))
        lh = pa["null_hedged"][e]["lines"]
        own = P["own"][m]
        allm = np.ones(len(ym), bool)
        lg, sh = _sub(blk, lab, ym, Gb, side > 0), _sub(blk, lab, ym, Gb, side < 0)
        w = lg["n_on"] / max(1, lg["n_on"] + sh["n_on"])
        stop = P["stop72"][m]
        cf = conf[m]
        c2 = np.where(lab == CM.OFF, CM.OFF, np.where((lab == CM.ON) & (cf == 2), CM.ON, 0)).astype(np.int8)
        c3 = np.where(lab == CM.OFF, CM.OFF, np.where((lab == CM.ON) & (cf >= 3), CM.ON, 0)).astype(np.int8)
        hi_h = (lab == CM.ON) & np.isfinite(ph[m]) & (ph[m] > pn[m])
        lo_h = (lab == CM.ON) & np.isfinite(ph[m]) & (ph[m] <= pn[m])
        lab_hh = np.where(lab == CM.OFF, CM.OFF, np.where(hi_h, CM.ON, 0)).astype(np.int8)
        lab_hl = np.where(lab == CM.OFF, CM.OFF, np.where(lo_h, CM.ON, 0)).astype(np.int8)
        rows_on = np.flatnonzero(m)[(lab == CM.ON)]
        T, Bk = touch_break(P, st, trades, ZG, syms, rows_on)
        yon = y[rows_on]
        okT = np.isfinite(T) & np.isfinite(yon)
        comp[e] = {"fixed_horizon_arm": {"D": float(Df[0]), "t": float(tf[0]), "lo": lf["lo"], "hi": lf["hi"], "centre_rw": lf["centre_rw"],
                                         "pass": bool(Df[0] < 0 and tf[0] < lf["lo"]), "contra": bool(Df[0] > 0 and tf[0] > lf["hi"])},
                   "hedged": {"D": float(Dh[0]), "t": float(th[0]), "lo": lh["lo"], "hi": lh["hi"], "n_states": int(nb.sum()),
                              "pass": bool(Dh[0] < 0 and th[0] < lh["lo"]), "contra": bool(Dh[0] > 0 and th[0] > lh["hi"])},
                   "net_non_btc": _sub(blk, lab, ym, Gb, nb), "own_exit_arm": _sub(blk, lab, own, Gb, allm),
                   "P_stop72_on_off": [float(stop[fin & (lab == CM.ON)].mean()), float(stop[fin & (lab == CM.OFF)].mean())],
                   "rw_P_stop72_on_off": pa["null"][e]["rw_stop72_on_off"],
                   "side_stratified_D": w * lg["D"] + (1 - w) * sh["D"], "longs": lg, "shorts": sh,
                   "confluence_2": _sub(blk, c2, ym, Gb, allm), "confluence_ge3": _sub(blk, c3, ym, Gb, allm),
                   "hold_above_null": _sub(blk, lab_hh, ym, Gb, allm), "hold_at_or_below_null": _sub(blk, lab_hl, ym, Gb, allm),
                   "Z_on_with_F_M_on": float(np.mean(P["F_M"][m][fin & (lab == CM.ON)] == CM.ON)),
                   "touch_break_72h": {"n": int(okT.sum()), "touched": float(np.mean(T[okT])) if okT.any() else None,
                                       "broken": float(np.mean(Bk[okT])) if okT.any() else None,
                                       "broken_given_touched": float(np.mean(Bk[okT][T[okT] == 1])) if (okT & (T == 1)).any() else None,
                                       "R72_touched_untouched": [float(yon[okT][T[okT] == 1].mean()) if (T[okT] == 1).any() else None,
                                                                 float(yon[okT][T[okT] == 0].mean()) if (T[okT] == 0).any() else None]}}
        C.log(f"[MEC] {e}: {mec[e]}")
        C.log(f"[comp] {e}: {comp[e]}")
    v = {HID: _comb(mec)}
    p = {HID: max(mec[e]["p_sup"] for e in CM.IS)}
    fam_f = C.ledger_family("DESKAUD")
    N = {"FORECAST": C.n_trials(fam_f), "PROGRAM": C.n_trials("PROGRAM")}
    mult = {"p": p, "holm": C.holm(p), "N": N, "families": {"DESKAUD": fam_f},
            "sidak": {k: {"family": C.sidak(p[k], N["FORECAST"]), "PROGRAM": C.sidak(p[k], N["PROGRAM"])} for k in p}}
    out = {"verdicts": v, "mec": mec, "companions": comp, "multiplicity": mult, "premise_all_pass": pr["all_pass"], "tier3a": False}
    C.save("res.json", out)
    C.log("[run] verdicts", v, mult)
    return out


if __name__ == "__main__":
    main()
