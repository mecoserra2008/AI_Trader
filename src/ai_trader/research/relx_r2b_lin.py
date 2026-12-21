"""RELX-R2b 1m-resolution tests on the symbol x day cross-products: H-RELX-23 (flow decay), H-RELX-24 (concavity /
exhaustion), H-RELX-25 (BTC / ETH cross-impact) and the burst-reversal cell of H-RELX-31. Registered 8d6bdf2.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2b_lin h23 | h24 | h25 | h31b
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research import relx_r2a_stats as S
from ai_trader.research import relx_r2b_cp as C
from ai_trader.research import relx_r2b_data as B

RES = B.OUT / "res"
XC = list(range(1 + B.NLAG + B.NAR))          # c, S0..S5, a0..a4
AR = [0] + list(range(1 + B.NLAG, 1 + B.NLAG + B.NAR))
SEGN = ("IS", "HO")
rng0 = lambda k=0: np.random.default_rng(B.SEED + k)


def save(hid: str, obj: dict) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{hid}.json").write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def q() -> dict:
    return json.loads((B.OUT / "q.json").read_text(encoding="utf-8"))


def dm_two_fold(cps: C.CPSet, base: np.ndarray, cols_full: list[int], cols_small: list[int], y: int) -> dict:
    """DM of the small (comparator) vs the full model, 2-fold scheme; > 0 = full better. cols_small subset of cols_full."""
    out = {}
    allc = sorted(set(cols_full) | set(cols_small))
    for seg, (mf, me) in C.two_fold_masks(cps, base).items():
        if mf.sum() == 0 or me.sum() == 0:
            out[seg] = {"n": 0}
            continue
        Tf = cps.sub(mf, allc + [y]).sum(0)
        pos = {c: i for i, c in enumerate(allc)}
        yi = len(allc)
        res = {}
        ud, D = C.daily_totals(cps, me, allc + [y])
        losses = {}
        for nm, cols in (("full", cols_full), ("small", cols_small)):
            ix = [pos[c] for c in cols]
            b = np.linalg.solve(Tf[np.ix_(ix, ix)], Tf[ix, yi])
            Dm = D[:, ix + [yi]][:, :, ix + [yi]]
            sse, n = C.sse_daily(Dm, b)
            losses[nm] = sse / np.maximum(n, 1)
            res[f"mse_{nm}"] = float(sse.sum() / n.sum())
            res["sst"] = float(D[:, yi, yi].sum() / n.sum())
        dm = C.dm_daily(losses["small"], losses["full"])
        res.update({"dm_mean": dm["mean"], "dm_t": dm["t"], "dm_p": dm["p"], "days": dm["n"],
                    "oos_r2_full": 1 - res["mse_full"] / res["sst"], "oos_r2_small": 1 - res["mse_small"] / res["sst"]})
        out[seg] = res
    return out


# ------------------------------------------------------------------ H-RELX-23


def curve_and_ratio(cps: C.CPSet, m: np.ndarray, ys: list[int], hs: tuple, rng, B_: int = 999, peak_from: int = 0) -> dict:
    fits = [C.fit2w(cps, m, XC, y) for y in ys]
    b0 = np.array([f["b"][1] for f in fits])
    se0 = np.array([f["se"][1] for f in fits])
    ud, D = C.daily_totals(cps, m, XC + ys)
    W = C.day_boot_weights(len(ud), B_, rng)
    T = np.einsum("bd,dkl->bkl", W, D)
    nx = len(XC)
    bb = np.linalg.solve(T[:, :nx, :nx], T[:, :nx, nx:])[:, 1, :]      # (B, n_h) b0 per horizon
    i60 = list(hs).index(60)

    def ratio(v):
        pk = np.max(v[..., peak_from:], -1)
        return np.where(pk > 0, v[..., i60] / np.where(pk > 0, pk, 1.0), np.nan)

    R = float(ratio(b0))
    Rb = ratio(bb)
    Rb = Rb[np.isfinite(Rb)]
    p = float((1 + np.sum(Rb >= 0.5)) / (len(Rb) + 1)) if np.isfinite(R) else np.nan
    p_opp = float((1 + np.sum(Rb <= 0.5)) / (len(Rb) + 1)) if np.isfinite(R) else np.nan
    return {"h": list(hs), "b0": b0.tolist(), "se0": se0.tolist(), "n": fits[0]["n"], "nsym": fits[0]["nsym"], "ndays": fits[0]["ndays"],
            "lags": [f["b"][1:1 + B.NLAG].tolist() for f in fits], "ratio": R, "ratio_lo": float(np.quantile(Rb, 0.025)) if len(Rb) else np.nan,
            "ratio_hi": float(np.quantile(Rb, 0.975)) if len(Rb) else np.nan, "ratio_p_le_half": p, "ratio_p_opp": p_opp,
            "peak_h": int(hs[int(np.argmax(b0[peak_from:])) + peak_from])}


def h23() -> dict:
    out = {"id": "H-RELX-23", "cells": [], "tables": {}}
    cb = C.CPSet("b")
    yb = [B.KX + j for j in range(len(B.HB))]
    curves = {"bn": {}, "by": {}}
    for sg in (0, 1):
        curves["bn"][SEGN[sg]] = curve_and_ratio(cb, cb.mask(seg=sg), yb, B.HB, rng0(sg))
    dm_bn = {h: dm_two_fold(cb, cb.mask(), XC, AR, B.KX + j) for j, h in enumerate(B.HB)}
    del cb
    cy = C.CPSet("y")
    yy = [B.KX + j for j in range(len(B.HY))]
    for sg in (0, 1):
        curves["by"][SEGN[sg]] = curve_and_ratio(cy, cy.mask(seg=sg), yy, B.HY, rng0(10 + sg))
    dm_by = {h: dm_two_fold(cy, cy.mask(), XC, AR, B.KX + j) for j, h in enumerate(B.HY)}
    del cy
    c1 = C.CPSet("1")
    bt = {}
    for sg in (0, 1):
        m = c1.mask(seg=sg)
        if m.sum():
            f1, f2 = C.fit2w(c1, m, XC, 12), C.fit2w(c1, m, XC, 13)
            bt[SEGN[sg]] = {"b0_bybit_1m": float(f1["b"][1]), "se": float(f1["se"][1]), "b0_binance_1m_same_rows": float(f2["b"][1]),
                            "se_bn": float(f2["se"][1]), "n": f1["n"]}
    out["tables"] = {"curves": curves, "dm_vs_ar5_binance": dm_bn, "dm_vs_ar5_bybit": dm_by, "btc_eth_bybit_1m": bt}
    for nm, src, j in (("b0_1m", "bn", 0), ("b0_5m", "by", 0)):
        cell = {"cell": nm, "sign": 1, "claim": True}
        for sg in SEGN:
            cv = curves[src][sg]
            cell[sg] = C.cell(cv["b0"][j], cv["se0"][j], 1, cv["n"], {"venue": "binance" if src == "bn" else "bybit"})
        out["cells"].append(cell)
    cell = {"cell": "ratio60_le_half", "sign": -1, "claim": True}
    for sg in SEGN:
        cv = curves["bn"][sg]
        cell[sg] = {"est": cv["ratio"], "lo": cv["ratio_lo"], "hi": cv["ratio_hi"], "p": cv["ratio_p_le_half"], "p_opp": cv["ratio_p_opp"],
                    "peak_h": cv["peak_h"], "bybit_ratio": curves["by"][sg]["ratio"], "bybit_peak_h": curves["by"][sg]["peak_h"]}
    out["cells"].append(cell)
    save("H-RELX-23", out)
    return out


def h23rob() -> dict:
    """Descriptive robustness added AFTER the registered H-RELX-23 run (not a verdict input): S_t slope without the AR(5)
    controls (S_t alone; S_t..S_t-5)."""
    p = RES / "H-RELX-23.json"
    o = json.loads(p.read_text(encoding="utf-8"))
    rob = {}
    for grp, nm, ys in (("b", "binance", [(1, B.KX), (5, B.KX + 1)]), ("y", "bybit", [(5, B.KX), (15, B.KX + 1)])):
        cps = C.CPSet(grp)
        for h, y in ys:
            for spec, cols in (("S_t only", [0, 1]), ("S_t..S_t-5", list(range(1 + B.NLAG)))):
                k = f"{nm} h{h} {spec}"
                rob[k] = {}
                for sg in (0, 1):
                    f = C.fit2w(cps, cps.mask(seg=sg), cols, y)
                    rob[k][SEGN[sg]] = {"b": float(f["b"][1]), "se": float(f["se"][1])}
        del cps
    o["tables"]["robust"] = rob
    save("H-RELX-23", o)
    return o


# ------------------------------------------------------------------ H-RELX-24


def h24() -> dict:
    qq = q()
    kn = np.array(qq["knots"])
    med = qq["median"]
    dv = 0.5 * (B.rcs_deriv(kn[0], kn) + B.rcs_deriv(kn[-1], kn)) - B.rcs_deriv(med, kn)
    cvec = np.r_[0.0, 0.0, dv]                              # on [c, S, B1, B2]
    ig = B.GAM_Q.index(0.995)
    out = {"id": "H-RELX-24", "cells": [], "tables": {"knots": kn.tolist(), "gamma": qq["gam"], "contrast_vec": cvec.tolist()}}
    for venue, grp, hs, j0 in (("bybit", "y", B.HY[:3], 0), ("binance", "b", B.HB[1:4], 1)):
        cps = C.CPSet(grp)
        for jj, h in enumerate(hs):
            y = B.KX + j0 + jj
            cc = {"cell": f"concave_{h}m", "sign": -1, "claim": venue == "bybit"}
            cr = {"cell": f"reversal_{h}m", "sign": -1, "claim": venue == "bybit", "rule": "two-sided IS, Hansen intersection"}
            if venue != "bybit":
                cc["cell"] += "_binance"
                cr["cell"] += "_binance"
            for sg in (0, 1):
                m = cps.mask(seg=sg)
                f = C.fit2w(cps, m, [0, 1, 14, 15], y)
                est = float(cvec @ f["b"])
                se = float(np.sqrt(cvec @ f["V"] @ cvec))
                Vn = f["V"][2:4, 2:4]
                wald = float(f["b"][2:4] @ np.linalg.solve(Vn, f["b"][2:4]))
                # spline curve points for the table
                xs = np.array([-20, -10, -5, -2, -1, -0.5, 0, 0.5, 1, 2, 5, 10, 20], float)
                Bx = B.rcs_basis(xs, kn)
                fx = f["b"][1] * xs + Bx @ f["b"][2:4]
                lin = C.fit2w(cps, m, [0, 1], y)
                cc[SEGN[sg]] = C.cell(est, se, -1, f["n"], {"wald_spline": wald, "wald_p": float(stats.chi2.sf(wald, 2)),
                                                            "slope_lin": float(lin["b"][1]), "curve_x": xs.tolist(), "curve_f": fx.tolist(),
                                                            "slope_center": float(f["b"][1] + B.rcs_deriv(med, kn) @ f["b"][2:4]),
                                                            "slope_upper_tail": float(f["b"][1] + B.rcs_deriv(kn[-1], kn) @ f["b"][2:4]),
                                                            "slope_lower_tail": float(f["b"][1] + B.rcs_deriv(kn[0], kn) @ f["b"][2:4])})
                fr = C.fit2w(cps, m, [0, 1, 16 + ig], y)
                bvec = np.array([0.0, 1.0, 1.0])
                bext = float(bvec @ fr["b"])
                sext = float(np.sqrt(bvec @ fr["V"] @ bvec))
                ud, D = C.daily_totals(cps, m, [0, 1] + [16 + k for k in range(len(B.GAM_Q))] + [y])
                hs_ = C.hansen_sup_wald(D, [0, 1], [[2 + k] for k in range(len(B.GAM_Q))], 2 + len(B.GAM_Q), 999, rng0(100 + sg + 10 * jj))
                z = bext / sext
                p2 = S.p_two(z)
                n_ext = None
                d = {"est": bext, "se": sext, "lo": bext - 1.96 * sext, "hi": bext + 1.96 * sext, "z": z, "n": fr["n"],
                     "b_lin_part": float(fr["b"][1]), "delta": float(fr["b"][2]), "p_two": p2, "hansen": hs_, "n_ext": n_ext}
                if sg == 0:
                    d["p"] = float(max(p2 if bext < 0 else 1.0, hs_["p"]))
                    d["p_opp"] = float(p2 if bext > 0 else 1.0)
                else:
                    d["p"] = S.p_one(z, -1)
                    d["p_opp"] = S.p_one(z, 1)
                cr[SEGN[sg]] = d
            out["cells"] += [cc, cr]
        del cps
    save("H-RELX-24", out)
    return out


# ------------------------------------------------------------------ H-RELX-25


def _t1_remap(cps: C.CPSet, m: np.ndarray, y: int) -> np.ndarray:
    """BTC rows -> [c, S0, S_ETH, y]; ETH rows -> [c, S0, S_BTC, y] (single-leader T1 variant)."""
    out = np.zeros((int(m.sum()), 4, 4))
    sid = cps.sid[m]
    for s, lead in (("BTCUSDT", 13), ("ETHUSDT", 12)):
        if s not in cps.names:
            continue
        mm = m & (cps.sid == cps.names.index(s))
        out[sid == cps.names.index(s)] = cps.sub(mm, [0, 1, lead, y])
    return out


def h25() -> dict:
    out = {"id": "H-RELX-25", "cells": [], "tables": {}}
    lead = ["BTCUSDT", "ETHUSDT"]
    for venue, grp, h, y in (("binance", "b", 1, B.KX), ("bybit", "y", 5, B.KX)):
        cps = C.CPSet(grp)
        base_alt = cps.mask(excl=lead)
        base_t1 = cps.mask(syms=lead)
        dm = dm_two_fold(cps, base_alt, [0, 1, 12, 13], [0, 1], y)
        jt = {}
        for seg, (mf, me) in C.two_fold_masks(cps, base_alt).items():
            T = cps.sub(mf, [0, 1, 12, 13, y]).sum(0)
            b_own = np.linalg.solve(T[:2, :2], T[:2, 4])
            b_full = np.linalg.solve(T[:4, :4], T[:4, 4])
            Ce = cps.sub(me, [0, 1, 12, 13, y])
            sse_own = Ce[:, 4, 4] - 2 * Ce[:, :2, 4] @ b_own + np.einsum("rk,k->r", Ce[:, :2, :2] @ b_own, b_own)
            sse_full = Ce[:, 4, 4] - 2 * Ce[:, :4, 4] @ b_full + np.einsum("rk,k->r", Ce[:, :4, :4] @ b_full, b_full)
            sst = Ce[:, 4, 4]
            sid, tier = cps.sid[me], cps.tier[me]
            # T1 single-leader
            mf1, me1 = C.two_fold_masks(cps, base_t1)[seg]
            T1 = _t1_remap(cps, mf1, y).sum(0)
            b1o = np.linalg.solve(T1[:2, :2], T1[:2, 3])
            b1f = np.linalg.solve(T1[:3, :3], T1[:3, 3])
            Ce1 = _t1_remap(cps, me1, y)
            so1 = Ce1[:, 3, 3] - 2 * Ce1[:, :2, 3] @ b1o + np.einsum("rk,k->r", Ce1[:, :2, :2] @ b1o, b1o)
            sf1 = Ce1[:, 3, 3] - 2 * Ce1[:, :3, 3] @ b1f + np.einsum("rk,k->r", Ce1[:, :3, :3] @ b1f, b1f)
            groups = {1: [], 2: [], 3: []}
            detail = []
            for (sids, tiers, so, sf, st) in ((sid, tier, sse_own, sse_full, sst), (cps.sid[me1], cps.tier[me1], so1, sf1, Ce1[:, 3, 3])):
                keys = np.unique(np.c_[sids, tiers], axis=0)
                for s_, t_ in keys:
                    if t_ not in (1, 2, 3):
                        continue
                    g = (sids == s_) & (tiers == t_)
                    if g.sum() < 20:
                        continue
                    gain = float((so[g].sum() - sf[g].sum()) / st[g].sum())
                    groups[int(t_)].append(gain)
                    detail.append({"sym": cps.names[int(s_)], "tier": int(t_), "days": int(g.sum()), "gain": gain})
            grp_ne = [np.array(groups[k]) for k in (1, 2, 3) if len(groups[k])]
            z, p = S.jonckheere(grp_ne) if len(grp_ne) >= 2 else (np.nan, np.nan)
            jt[seg] = {"z": z, "p": p, "p_opp": S.p_one(z, -1) if np.isfinite(z) else np.nan,
                       "tier_median_gain": {f"T{k}": (float(np.median(groups[k])) if groups[k] else None) for k in (1, 2, 3)},
                       "tier_mean_gain": {f"T{k}": (float(np.mean(groups[k])) if groups[k] else None) for k in (1, 2, 3)},
                       "tier_n": {f"T{k}": len(groups[k]) for k in (1, 2, 3)}, "b_full_pooled_alts": b_full.tolist(),
                       "groups": detail}
        out["tables"][f"{venue}_h{h}"] = {"dm": dm, "jt": jt}
        cd = {"cell": f"dm_h{h}", "sign": 1, "claim": True}
        cj = {"cell": f"jt_h{h}", "sign": 1, "claim": True}
        for sg in SEGN:
            d = dm[sg]
            gain = d.get("oos_r2_full", np.nan) - d.get("oos_r2_small", np.nan)
            cd[sg] = {"est": gain, "z": d.get("dm_t"), "p": d.get("dm_p"), "p_opp": (1 - d["dm_p"]) if np.isfinite(d.get("dm_p", np.nan)) else np.nan,
                      "dm_mean": d.get("dm_mean"), "days": d.get("days"), "venue": venue}
            j = jt[sg]
            cj[sg] = {"est": j["z"], "z": j["z"], "p": j["p"], "p_opp": j["p_opp"], "tier_median_gain": j["tier_median_gain"],
                      "tier_n": j["tier_n"]}
        out["cells"] += [cd, cj]
        del cps
    save("H-RELX-25", out)
    return out


# ------------------------------------------------------------------ H-RELX-31 burst cell


def h31b() -> dict:
    d = pl.read_parquet(B.OUT / "burst.parquet").filter(pl.col("lamH").is_not_nan())
    ts = d["ts"].to_numpy()
    seg = (ts >= B.CUT).astype(int)
    _, sid = np.unique(d["sym"].to_numpy(), return_inverse=True)
    day = (ts - B.MIN) // B.DAY
    Sv, H = d["S"].to_numpy(), d["lamH"].to_numpy()
    X = np.column_stack([np.ones(len(Sv)), Sv, H, Sv * H])
    out = {"id": "H-RELX-31b", "cells": [], "tables": {}}
    for col, nm in (("y15", "bybit"), ("y15_bn", "binance"), ("y5", "bybit_5m"), ("y60", "bybit_60m")):
        y = d[col].to_numpy()
        for sg in (0, 1):
            m = (seg == sg) & np.isfinite(y)
            r = S.ols_cluster(y[m], X[m], sid[m], day[m])
            out["tables"][f"{nm}_{SEGN[sg]}"] = {"b": r["beta"].tolist(), "se": r["se"].tolist(), "n": r["n"],
                                                 "slope_low_lambda": float(r["beta"][1]), "slope_high_lambda": float(r["beta"][1] + r["beta"][3]),
                                                 "share_high": float(np.nanmean(H[m]))}
    cell = {"cell": "burst_reversal_interaction", "sign": -1, "claim": True}
    for sg in (0, 1):
        t = out["tables"][f"bybit_{SEGN[sg]}"]
        cell[SEGN[sg]] = C.cell(t["b"][3], t["se"][3], -1, t["n"], {"slope_low_lambda": t["slope_low_lambda"],
                                                                     "slope_high_lambda": t["slope_high_lambda"]})
    out["cells"].append(cell)
    save("H-RELX-31b", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["h23", "h23rob", "h24", "h25", "h31b"])
    a = ap.parse_args()
    r = {"h23": h23, "h23rob": h23rob, "h24": h24, "h25": h25, "h31b": h31b}[a.cmd]()
    print(json.dumps([{k: v for k, v in c.items() if k in ("cell", "IS", "HO")} for c in r["cells"]], default=float)[:3000])


if __name__ == "__main__":
    main()
