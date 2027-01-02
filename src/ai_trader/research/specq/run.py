"""SPECQ run (frozen at the premise commit): the registered statistics of MEC-SPECA-VR-BN, DIR-SPECA-RATIO-BN and OVL-SPECA-HEXIT-BN
on the premise's cached arrays, read against the premise's stored null t samples, plus the arms (no verdict weight).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.specq.run

Refuses to start unless the SPECQ premise gate passes (RB-1; input shas unchanged). Writes data/research/specq/res.json.

MEC   per cell (IS = E1-E3 pooled; E1, E2, E3; HO): non-BTC closed trades with finite hR and VR > 1.2 (F) or VR < 1.0 (A);
      D = side-stratified mean hR (F) - mean hR (A) (common.strat_cell); CR1 over 30-day entry blocks; lines / p from the premise's
      families (blockboot+-, perm30 and dayshift centred); common.verdicts_pos with the era clause.
DIR   per cell: mean pair net R of the ln(alt / BTC) walk's closed trades (common.mean1); lines / p from blockboot+- and the shifted-BTC
      worlds (centred and raw); verdicts_pos with the era clause.
OVL   per cell: mean d = R(overlay) - R(signal exit) over the non-BTC closed trades (0 when unaffected); lines / p from blockboot+-,
      flip and placebo_shift (centred); verdicts_pos without an era clause (pooled, as specified).
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import premise as P


def _cell(st: dict, thr: dict, tn: dict) -> dict:
    ph, pl = C.pvals(st["t"], tn)
    return {**st, "hi": thr["hi"], "lo": thr["lo"], "p_hi": ph, "p_lo": pl}


def _m1(y, blk) -> dict:
    return C.mean1(np.asarray(y, float), np.asarray(blk)) if len(y) >= 3 else {"n": int(len(y))}


def mec(T: dict, F: dict, pr: dict, tn: dict) -> dict:
    out = {"cells": {}, "arms": {}}
    for c in C.CELLS:
        dz = P.mec_design(T, F, c)
        y, g, sd, blk = F["hR"][dz["ix"]], dz["grp"], dz["side"], dz["blk"]
        R = T["net_r"][dz["ix"]]
        st = C.strat_cell(y, g, sd, blk)
        out["cells"][c] = _cell(st, pr["registered"]["mec_lines"][c], tn["MEC"][c])
        a = {"pooled_unstratified": C.strat_cell(y, g, sd, blk, pooled=True), "raw_net_R_stratified": C.strat_cell(R, g, sd, blk)}
        for name, s_ in (("short", -1), ("long", 1)):
            m = sd == s_
            a[f"{name}_only"] = C.strat_cell(y[m], g[m], sd[m], blk[m], pooled=True) if (m & (g == 1)).sum() >= 2 and (m & (g == 0)).sum() >= 2 else None
            a[f"{name}_means"] = {"F_hR": float(y[m & (g == 1)].mean()) if (m & (g == 1)).any() else None, "A_hR": float(y[m & (g == 0)].mean()) if (m & (g == 0)).any() else None,
                                  "F_R": float(R[m & (g == 1)].mean()) if (m & (g == 1)).any() else None, "A_R": float(R[m & (g == 0)].mean()) if (m & (g == 0)).any() else None}
        d8 = P.mec_design(T, F, c, lo=C.VR_LO_RG1)
        a["low_cut_0.8"] = C.strat_cell(F["hR"][d8["ix"]], d8["grp"], d8["side"], d8["blk"])
        d30 = P.mec_design(T, F, c, vr_key="vr30")
        a["window_30d"] = C.strat_cell(F["hR"][d30["ix"]], d30["grp"], d30["side"], d30["blk"])
        v = F["vr"][dz["ix"]]
        ok = np.isfinite(v)
        if ok.sum() >= 30:
            q = np.nanpercentile(v[ok], [100 / 3, 200 / 3])
            ter = np.digitize(v, q)
            a["tercile_mean_hR"] = {f"{n}_{k}": float(y[(sd == s_) & (ter == k)].mean()) if ((sd == s_) & (ter == k)).any() else None
                                    for n, s_ in (("short", -1), ("long", 1)) for k in (0, 1, 2)}
            a["tercile_cuts"] = [float(x) for x in q]
            # slope of hR on the VR tercile (0, 1, 2) within side (side dummies), all trades of the cell
            X = np.column_stack([ter, sd == 1, np.ones(len(ter))]).astype(float)
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            a["tercile_slope_hR"] = float(beta[0])
        out["arms"][c] = a
        C.log(f"[run] MEC {c}: {out['cells'][c]}")
    out["verdicts"] = C.verdicts_pos(out["cells"], era_clause=True)
    out["decisive_p"] = out["cells"]["IS"]["p_hi"]
    out["p_contra"] = out["cells"]["IS"]["p_lo"]
    return out


def dir_ratio(pr: dict, tn: dict) -> dict:
    from ai_trader.agent.trend_sleeves import _costs

    Pq, PX = C.load_npz("pairs.npz"), C.load_npz("pairs_extreme.npz")
    zero = {k: 0.0 for k in _costs()}
    gross = C.pair_r(Pq["side"], Pq["E"], Pq["S"], Pq["X"], Pq["b0"], Pq["b1"], zero)
    out = {"cells": {}, "arms": {}}
    for c in C.CELLS:
        dz = P.pair_design(Pq, c)
        ix, blk = dz["ix"], dz["blk"]
        out["cells"][c] = _cell(C.mean1(Pq["R"][ix], blk), pr["registered"]["dir_lines"][c], tn["DIR"][c])
        sd = Pq["side"][ix]
        dx = P.pair_design(PX, c)
        a = {"shorts": _m1(Pq["R"][ix][sd == -1], blk[sd == -1]), "longs": _m1(Pq["R"][ix][sd == 1], blk[sd == 1]),
             "ratio_as_instrument_R": _m1(Pq["R_ratio"][ix], blk), "gross_pair_R": _m1(gross[ix], blk),
             "extreme_bars": _m1(PX["R"][dx["ix"]], dx["blk"]), "median_R": float(np.median(Pq["R"][ix])) if len(ix) else None,
             "share_pos": float(np.mean(Pq["R"][ix] > 0)) if len(ix) else None,
             "by_exit": {w: _m1(Pq["R"][ix][Pq["why"][ix] == w], blk[Pq["why"][ix] == w]) for w in ("stop", "signal")}}
        out["arms"][c] = a
        C.log(f"[run] DIR {c}: {out['cells'][c]}")
    out["verdicts"] = C.verdicts_pos(out["cells"], era_clause=True)
    out["decisive_p"] = out["cells"]["IS"]["p_hi"]
    out["p_contra"] = out["cells"]["IS"]["p_lo"]
    return out


def _hedged_overlay(T: dict, HX: dict) -> np.ndarray:
    """hR of the overlay exits (basket move to the overlay's exit for fired trades; the registered hR otherwise)."""
    from ai_trader.research.edge20 import book as EB
    from ai_trader.research.sideh import common as SHC

    st = EB.stream()
    syms = list(st["symbols"])
    nh = int((C.GRID_END - C.GRID_START) // C.H1)
    R = np.full((nh, len(syms)), np.nan)
    first = {}
    for j, s in enumerate(syms):
        p = st["data"][s]["path"]
        R[:, j] = SHC.coin_returns(p["ts"], p["c"], C.GRID_START, nh)
        first[s] = int(p["ts"][0]) if len(p["ts"]) else C.INF
    R = R.astype(np.float32).astype(np.float64)
    F = C.load_npz("features.npz")
    hO = F["hR"].copy()
    for i in np.flatnonzero(HX["fired"]):
        cols = SHC.constituents(syms, first, str(T["symbol"][i]), int(T["entry_ms"][i]))
        h0, h1 = SHC.window(int(T["entry_ms"][i]), int(HX["x_ms"][i]))
        mv = float(SHC.basket_mean(R[max(h0, 0):h1][:, cols]).sum()) if cols else 0.0
        hO[i] = SHC.hedged_r(np.asarray([HX["R_ovl"][i]]), np.asarray([float(T["side"][i])]), np.asarray([T["entry"][i]]), np.asarray([T["stop"][i]]), np.asarray([mv]))[0]
    return hO


def ovl(T: dict, pr: dict, tn: dict) -> dict:
    HX = C.load_npz("hexit.npz")
    F = C.load_npz("features.npz")
    hO = _hedged_overlay(T, HX)
    sig = {k: v for k, v in C.load_npz("bsig.npz").items()}
    stc = P.stream_closes()
    out = {"cells": {}, "arms": {}}
    for k, c in enumerate(C.CELLS):
        do = P.ovl_design(T, c)
        ix, blk = do["ix"], do["blk"]
        d = HX["R_ovl"][ix] - T["net_r"][ix]
        out["cells"][c] = _cell(C.mean1(d, blk), pr["registered"]["ovl_lines"][c], tn["OVL"][c])
        sd = T["side"][ix]
        fired = HX["fired"][ix]
        dS = HX["R_ovl_state"][ix] - T["net_r"][ix]
        dh = hO[ix] - F["hR"][ix]
        rng = np.random.default_rng(C.SEED + 900 + k)
        Dp = P.placebo_overlay_d(stc, T, sig, ix, rng, C.N_PLACEBO).mean(1)
        a = {"shorts": _m1(d[sd == -1], blk[sd == -1]), "longs": _m1(d[sd == 1], blk[sd == 1]), "fired_only": _m1(d[fired], blk[fired]),
             "state_rule": _m1(dS, blk), "hedged_d": _m1(dh, blk), "hedged_d_shorts": _m1(dh[sd == -1], blk[sd == -1]), "hedged_d_longs": _m1(dh[sd == 1], blk[sd == 1]),
             "R_signal_mean": float(T["net_r"][ix].mean()), "R_overlay_mean": float(HX["R_ovl"][ix].mean()),
             "placebo_uncentred_D": {"q05": float(np.percentile(Dp, 5)), "q50": float(np.median(Dp)), "q95": float(np.percentile(Dp, 95)),
                                     "share_le_real": float(np.mean(Dp <= out["cells"][c]["D"]))}, "n_fired": int(fired.sum())}
        out["arms"][c] = a
        C.log(f"[run] OVL {c}: {out['cells'][c]}")
    out["verdicts"] = C.verdicts_pos(out["cells"], era_clause=False)
    out["decisive_p"] = out["cells"]["IS"]["p_hi"]
    out["p_contra"] = out["cells"]["IS"]["p_lo"]
    return out


def main() -> dict:
    pr = C.gate()
    T, F = P.trades(), C.load_npz("features.npz")
    tn_n, tn_p = C.load("premise_nulls_t.json"), C.load("premise_pairnull_t.json")
    tn = {"MEC": tn_n["MEC"], "OVL": tn_n["OVL"], "DIR": tn_p}
    out = {"MEC-SPECA-VR-BN": mec(T, F, pr, tn), "DIR-SPECA-RATIO-BN": dir_ratio(pr, tn), "OVL-SPECA-HEXIT-BN": ovl(T, pr, tn), "premise_sha": pr["sha256"]}
    C.save("res.json", out)
    C.log({k: v["verdicts"] for k, v in out.items() if isinstance(v, dict) and "verdicts" in v})
    return out


if __name__ == "__main__":
    main()
