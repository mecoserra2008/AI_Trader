"""CLUSEXIT run (frozen at the premise commit): MEC-CLUS-POSTSTOP-BY and OVL-CLUSEXIT-BY on BYSTREAM's frozen Bybit-only stream,
read against the premise's registered lines, with their arms (no verdict weight).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.clusexit.run

Refuses to start unless bystream.common.gate and clusexit.common.gate pass (RB-1: premise all_pass, input shas unchanged).
MEC: per segment (state time c), D = mean R72 over states triggered by a same-direction same-'unlab'-cluster mate's stop - the
comparator (R72 weighted by the share of 400 persistent relabels under which the state is triggered), CR1 se over 30-day state-time
blocks; pass iff D < 0 and t < lo; contra iff t > hi. OVL: per segment (entry time), D = mean over trades of (net R exiting at the
first same-cluster trigger close - signal R; R_sig = net R, or the last close's mark for trades open at the data end), CR1 se over
30-day entry blocks; pass iff D > 0 and t > hi; contra iff t < lo. p values: the largest over the stored null families (+1 rule).
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import premise as P


def _nulls(prefix: str) -> dict:
    f = np.load(C.OUT / "premise_nulls_t.npz", allow_pickle=False)
    return {k.split("__", 1)[1]: f[k] for k in f.files if k.startswith(prefix + "__")}


def _nom(y: np.ndarray, Fm: np.ndarray, Am: np.ndarray, blk: np.ndarray) -> dict:
    ok = np.isfinite(y)
    if ok.sum() < 3 or Fm[ok].sum() < 2 or Am[ok].sum() <= 0:
        return {"D": None}
    D, se, t = C.wdiff(y[ok], Fm[ok].astype(float), Am[ok].astype(float), C.onehot(blk[ok]))
    return {"D": float(D[0]), "se": float(se[0]), "t": float(t[0]), "mean_S": float(np.average(y[ok], weights=Fm[ok])),
            "mean_cmp": float(np.average(y[ok], weights=Am[ok])), "n_S": float(Fm[ok].sum()), "sum_w": float(Am[ok].sum())}


def _arm_states(pairs: dict, S: dict, rows, sym_i, Tc: np.ndarray, Z: dict, sg: str, rng) -> dict:
    """An arm's own states, trigger flags and comparator (N_DEN_ARM persistent relabels of its own table) on a pair set."""
    inv, so, sc = C.states_of(pairs)
    key = so * (1 << 24) + sc // C.H4
    pos = np.searchsorted(Z["uk"], key)
    y = Z["R72"][pos]
    PC = C.pair_codes(pairs, S["entry_ms"].astype(np.int64), sym_i, rows)
    el, same = C.same_el(Tc, PC)
    n = len(so)
    Sf, Ef = C.any_by(inv, same, n), C.any_by(inv, el, n)
    w = C.comparator_w(Tc, PC, inv, n, np.flatnonzero(el), rng, C.N_DEN_ARM)
    m = (C.seg_of(sc) == sg) & Ef
    return {"y": y[m], "S": Sf[m], "w": w[m], "blk": C.blocks_of(sc[m], sg)}


def main() -> dict:
    C.gate()
    from ai_trader.agent.trend_sleeves import _costs

    S, _ = P._stream()
    Z = P._states()
    rows, syms, sym_i, T = P._tables(S)
    costs = _costs()
    entry_ms, exit_i = S["entry_ms"].astype(np.int64), S["exit_i"]
    side = S["side"].astype(np.int64)
    ent, stp = np.asarray(S["entry"], float), np.asarray(S["stop"], float)
    closed = exit_i < C.INF
    R_sig = np.where(closed, S["R"], np.asarray(S["m2m_r"], float)).astype(float)
    closes4, c4_t0 = Z["closes4"].astype(float), int(Z["c4_t0"])
    pr = C.load("premise.json")
    res = {"MEC-CLUS-POSTSTOP-BY": {"cells": {}, "arms": {}}, "OVL-CLUSEXIT-BY": {"cells": {}, "arms": {}}}

    def exit_at(ix, tc):
        j = ((tc - c4_t0) // C.H4).astype(np.int64)
        okj = (j >= 0) & (j < closes4.shape[1])
        px = np.where(okj, closes4[sym_i[ix], np.clip(j, 0, closes4.shape[1] - 1)], np.nan)
        return C.net_r_vec(side[ix], ent[ix], stp[ix], px, costs)

    def overlay(pairs: dict, Tc: np.ndarray, tm: np.ndarray) -> dict:
        PC = C.pair_codes(pairs, entry_ms, sym_i, rows)
        _, same = C.same_el(Tc, PC)
        trig = C.first_trigger(pairs["o"], pairs["c"], same, len(entry_ms))[tm]
        hit = trig < C.INF
        r_ex = np.where(hit, exit_at(tm, np.where(hit, trig, c4_t0)), np.nan)
        miss = hit & ~np.isfinite(r_ex)
        r_ovl = np.where(hit & np.isfinite(r_ex), r_ex, R_sig[tm])
        return {"d": r_ovl - R_sig[tm], "hit": hit & np.isfinite(r_ex), "missing_exit_price": int(miss.sum()), "r_ovl": r_ovl}

    Pv = {"o": Z["pv_o"], "m": Z["pv_m"], "c": Z["pv_c"]}
    Ps = {"o": Z["ps_o"], "m": Z["ps_m"], "c": Z["ps_c"]}
    Po = {"o": Z["po_o"], "m": Z["po_m"], "c": Z["po_c"]}
    for kk, sg in enumerate(C.SEG_LIST):
        rng = np.random.default_rng(C.SEED + 500 + kk)
        # ---------------- MEC (registered)
        dz = P._mec_design(S, Z, rows, sym_i, T, sg)
        B = C.onehot(dz["blk"])
        D, se, _t = C.wdiff(dz["y"], dz["S"], dz["w"], B)
        thr = pr["registered"][sg]["MEC-CLUS-POSTSTOP-BY"]
        cell = C.mec_cell(float(D[0]), float(se[0]), thr, _nulls(f"mec_{sg}"))
        cell.update({"mean_S": float(np.average(dz["y"], weights=dz["S"])), "mean_cmp": float(np.average(dz["y"], weights=dz["w"])),
                     "n_S": int(dz["S"].sum()), "sum_w": float(dz["w"].sum()), "n_states": dz["n"], "G": int(B.shape[1])})
        res["MEC-CLUS-POSTSTOP-BY"]["cells"][sg] = cell
        # ---------------- MEC arms (nominal t; no verdict weight)
        ui = dz["ui"]
        hy = Z["hR72"][Z["st_pos"]][ui]
        o24 = Z["own24"][Z["st_pos"]][ui].astype(float)
        inv, st_o, st_c = C.states_of(Ps)
        PC = C.pair_codes(Ps, entry_ms, sym_i, rows)
        _, same = C.same_el(T[C.PART], PC)
        nsame = np.bincount(inv, weights=same.astype(float), minlength=len(st_o))[ui]
        sday = dz["st_c"] // C.DAY
        busy = np.unique(sday[dz["S"] > 0], return_counts=True)
        top5 = busy[0][np.argsort(-busy[1], kind="stable")[:5]] if len(busy[0]) else np.zeros(0)
        keep = ~np.isin(sday, top5)
        arms = {"hedged_R72": _nom(hy, dz["S"], dz["w"], dz["blk"]),
                "own_stop_within_24h_share": {"S": float(np.average(o24, weights=dz["S"])), "cmp": float(np.average(o24, weights=dz["w"]))},
                "median_R72_S": float(np.median(dz["y"][dz["S"] > 0])), "share_R72_neg_S": float(np.mean(dz["y"][dz["S"] > 0] < 0)),
                "share_R72_neg_cmp": float(np.average(dz["y"] < 0, weights=dz["w"])),
                "without_5_busiest_S_days": {**_nom(dz["y"][keep], dz["S"][keep], dz["w"][keep], dz["blk"][keep]), "days": [C.iso(int(d) * C.DAY)[:10] for d in top5]},
                "two_plus_mates_stopped": _nom(dz["y"], (nsame >= 2).astype(float), dz["w"], dz["blk"]),
                "one_mate_stopped": _nom(dz["y"], (nsame == 1).astype(float), dz["w"], dz["blk"])}
        a = _arm_states(Ps, S, rows, sym_i, T[C.PART_ARM], Z, sg, rng)
        arms["all_partition"] = _nom(a["y"], a["S"].astype(float), a["w"], a["blk"])
        a = _arm_states(Po, S, rows, sym_i, T[C.PART], Z, sg, rng)
        arms["opposite_direction_mates"] = _nom(a["y"], a["S"].astype(float), a["w"], a["blk"])
        res["MEC-CLUS-POSTSTOP-BY"]["arms"][sg] = arms
        # ---------------- OVL (registered)
        lo, hi = C.SEGS[sg]
        tm = np.flatnonzero((entry_ms >= lo) & (entry_ms < hi))
        blk = C.blocks_of(entry_ms[tm], sg)
        ov = overlay(Pv, T[C.PART], tm)
        st = C.ovl_t(ov["d"], blk)
        thr_o = pr["registered"][sg]["OVL-CLUSEXIT-BY"]
        oc = C.ovl_cell(st["D"], st["se"], thr_o, _nulls(f"ovl_{sg}"))
        h = ov["hit"]
        oc.update({"n_trades": st["n"], "G": st["G"], "n_affected": int(h.sum()), "missing_exit_price": ov["missing_exit_price"],
                   "D_per_affected": float(ov["d"][h].mean()) if h.any() else None, "break_even_per_affected": C.BREAK_EVEN,
                   "mean_R_sig_affected": float(R_sig[tm][h].mean()) if h.any() else None, "mean_R_ovl_affected": float(ov["r_ovl"][h].mean()) if h.any() else None,
                   "mean_R_sig_all": float(R_sig[tm].mean()), "mean_R_ovl_all": float(ov["r_ovl"].mean()),
                   "affected_eventual_winners": float(np.mean(R_sig[tm][h] > 0)) if h.any() else None})
        res["OVL-CLUSEXIT-BY"]["cells"][sg] = oc
        oa = {}
        for name, pairs, Tc in (("age24_trigger", Ps, T[C.PART]), ("all_partition", Pv, T[C.PART_ARM])):
            o2 = overlay(pairs, Tc, tm)
            s2 = C.ovl_t(o2["d"], blk)
            oa[name] = {**s2, "n_affected": int(o2["hit"].sum()), "D_per_affected": float(o2["d"][o2["hit"]].mean()) if o2["hit"].any() else None}
        res["OVL-CLUSEXIT-BY"]["arms"][sg] = oa
        C.log(f"[run] {sg}: MEC D {cell['D']:+.4f} t {cell['t']:+.2f} ({cell['lo']:.3f}/{cell['hi']:.3f}); OVL D {oc['D']:+.4f} t {oc['t']:+.2f} ({oc['lo']:.3f}/{oc['hi']:.3f})")
    for k in res:
        res[k]["verdicts"] = C.seg_verdicts(res[k]["cells"])
        key = "p_lo" if k.startswith("MEC") else "p_hi"
        res[k]["decisive_p"] = res[k]["cells"]["IS"][key]
        res[k]["p_contra"] = res[k]["cells"]["IS"]["p_hi" if k.startswith("MEC") else "p_lo"]
    res["stream_sha256"] = C.sha_file(C.BS.STREAM)
    C.save("res.json", res)
    C.log({k: res[k]["verdicts"] for k in ("MEC-CLUS-POSTSTOP-BY", "OVL-CLUSEXIT-BY")})
    return res


if __name__ == "__main__":
    main()
