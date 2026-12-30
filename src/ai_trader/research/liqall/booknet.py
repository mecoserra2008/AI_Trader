"""BOOKNET (block LIQALL-BOOKNET, registered 6cbc6c6): D-V1CP-NETALL and D-ER-GATE-NET.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name liqall --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqall.booknet [netall gate]

bookv1 / bookx / v1ch / v11u / ideation12 / pktaud are imported read-only. Book drags are first order: each component is a
per-trade change of net R on the book's WS16 spec A trades (in the stream's R unit, den_frac = (|e - s| + e x 10.8 bp) / e),
booked on the leg's UTC day and multiplied by the stream's book exposure X_i(d) = e_k L_k w_ik lev_i(d).
"""

from __future__ import annotations

import gc
import sys

import numpy as np
import pandas as pd
import polars as pl

from . import common as C

IS = (pd.Timestamp("2021-01-01"), pd.Timestamp("2026-06-30"))
SOFF = (pd.Timestamp("2022-01-01"), pd.Timestamp("2026-06-30"))
HO = (pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22"))
SEGS = {"IS": IS, "SOFF": SOFF, "HO": HO}
TAKER_MEAS = {"liquid": 0.36, "mid": 1.46, "illiquid": 2.91}      # COSTAUD section 3 mean two-sided taker slip by tier (bp)
OFF_PEG, OFF_TAKER = 1.3, 2.0                                      # the official book's peg slip and taker slip (bp)
OFI_BP = 0.343 * 2.635                                             # MEC-AS1-PEGFILL Part B adverse share x markout (arm)
COMPOSED = ("c1_peg", "c2_taker", "c3_stop", "c4_fundmark", "c5_rescale", "c6_latency", "c7_sweep", "c8_fut")


# ================================================================================================ books with exposures
def books3() -> dict:
    from ai_trader.research.bookv1 import backtest as BT
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.bookv1 import v1c as V1C
    from ai_trader.research.bookx import book as B
    from ai_trader.research.ideation12 import dchecks as I12

    bk = I12.books()
    out = {"v1c": {**bk["v1c"], "coins": I12.V1C_COINS}, "v1cp": {**bk["v1cp"], "coins": I12.V1CP_COINS}}
    bP = V1C.books("v1bP")
    W, V, meta1 = BT.load_v()
    levs = I12.vol_lev(W, B.kind_of(meta1))
    X = {}
    for s, w in SP.clusters("v1P")[SP.CRYPTO].items():
        X[s] = bP["e_CRYPTO"] * bP["L_CRYPTO"] * w * levs[s].reindex(bP.index)
    X[SP.FUT] = bP["e_FUT"] * bP["L_FUT"] * levs[SP.FUT].reindex(bP.index)
    out["v1cP"] = {"book": bP["v1c"], "X": X, "coins": I12.V1C_COINS}
    return out


def seg_metrics(r: pd.Series, lo: pd.Timestamp, hi: pd.Timestamp) -> dict:
    from ai_trader.research.bookx import book as B

    x = r.loc[lo:hi].fillna(0.0).to_numpy(float)
    if len(x) < 3:
        return {"days": len(x)}
    eq = np.cumprod(1 + x)
    dd = float(np.max(1 - eq / np.maximum.accumulate(eq)))
    return {"days": len(x), "sharpe": B.sharpe(x), "cagr": float(eq[-1] ** (365 / len(x)) - 1), "max_dd": dd, "ann_ret": float(x.mean() * 365)}


# ================================================================================================ per-trade components
def trades() -> pl.DataFrame:
    from ai_trader.research.ideation12 import dchecks as I12

    t = pl.read_parquet(C.R / "v1ccost" / "er_fund.parquet").filter(pl.col("spec") == "A")
    lat = pl.read_parquet(C.R / "trendcost" / "lat_table.parquet").filter(pl.col("spec") == "A").select("symbol", "entry_ms", "b0", "b13")
    t = t.join(lat, on=["symbol", "entry_ms"], how="left")
    den = I12.den_frac(t["entry"].to_numpy(), t["stop"].to_numpy())
    return t.with_columns(pl.Series("den_frac", den))


def components(t: pl.DataFrame) -> dict[str, tuple[np.ndarray, str]]:
    """component -> (Delta R per trade, leg day 'entry' / 'exit')."""
    from ai_trader.research.ideation12 import dchecks as I12
    from ai_trader.research.pktaud import common as PC

    tier = t["tier"].to_list()
    e, x, s = t["entry"].to_numpy(), t["exit"].to_numpy(), t["stop"].to_numpy()
    den = t["den_frac"].to_numpy()
    why = np.array(t["why"].to_list())
    side = t["side"].to_numpy().astype(float)
    ov = t["override"].to_numpy()
    xr = x / e
    peg = np.array([PC.PEG_COST_MEAS[k] for k in tier])
    peg_a = np.array([PC.PEG_SLIP[k] for k in tier])
    tk = np.where(np.isfinite(ov), ov, np.array([TAKER_MEAS[k] for k in tier]))
    stp = np.array([PC.STOP_MEAN[k] for k in tier])
    sig = why != "stop"
    out = {"c1_peg": (-(peg - OFF_PEG) / 1e4 / den, "entry"), "c1a_peg_arm": (-(peg_a - OFF_PEG) / 1e4 / den, "entry"),
           "c2_taker": (np.where(sig, -(tk - OFF_TAKER) / 1e4 * xr / den, 0.0), "exit"),
           "c3_stop": (np.where(~sig, -(stp - OFF_TAKER) / 1e4 * xr / den, 0.0), "exit"),
           "c4_fundmark": (-(t["F_R"].to_numpy() - t["F_R_entrypx"].to_numpy()), "exit")}
    b0, b13 = t["b0"].to_numpy(), t["b13"].to_numpy()
    ok = np.isfinite(b0) & np.isfinite(b13) & (b0 > 0)
    yR = np.where(ok, side * (e * np.where(ok, b13 / np.where(ok, b0, 1.0), 1.0) - e) / (np.abs(e - s) + e * I12.BUDGET_PEG), 0.0)
    out["c6_latency"] = (-yR, "entry")
    sw = np.array([I12.SWEEP_BP.get(k, I12.SWEEP_BP["illiquid"])[1] for k in tier]) + I12.LAG_BP[1]
    out["c7_sweep"] = (-sw / 1e4 / den, "entry")
    out["c9_ofi_arm"] = (-np.full(len(tier), OFI_BP) / 1e4 / den, "entry")
    return out


def _day_index(t_ms) -> pd.DatetimeIndex:
    return pd.to_datetime(np.asarray(t_ms, np.int64) // C.DAY * C.DAY, unit="ms")


def trade_drag(bk: dict, t: pl.DataFrame, dR: np.ndarray, leg: str) -> pd.Series:
    idx = bk["book"].index
    d = pd.Series(0.0, index=idx)
    sym = np.array(t["symbol"].to_list())
    tms = t["entry_ms" if leg == "entry" else "exit_ms"].to_numpy()
    for c in bk["coins"]:
        sid = f"WS16|spec_a|{c}"
        if sid not in bk["X"]:
            continue
        m = sym == c
        if not m.any():
            continue
        dd = _day_index(tms[m])
        xv = bk["X"][sid].fillna(0.0).reindex(dd).fillna(0.0).to_numpy()
        d = d.add(pd.Series(xv * dR[m], index=dd).groupby(level=0).sum().reindex(idx).fillna(0.0), fill_value=0.0)
    return d


def rescale_drag(bk: dict) -> pd.Series:
    """D-V1C-RESCALE's leg_b drag (measured taker leg per coin; 6 bp fallback), recomputed with its code (returned as a
    negative book return)."""
    from ai_trader.research.ideation12 import dchecks as I12

    tr = pl.read_parquet(C.R / "pktaud" / "er_trades.parquet").filter(pl.col("spec") == "A")
    slip = I12.costaud_taker_slip()
    idx = bk["book"].index
    day_ms = pd.DatetimeIndex(idx).values.astype("datetime64[ms]").astype(np.int64)
    drag = np.zeros(len(idx))
    for c in bk["coins"]:
        s = f"WS16|spec_a|{c}"
        if s not in bk["X"]:
            continue
        dX = bk["X"][s].fillna(0.0).diff().abs().fillna(0.0).to_numpy()
        t = tr.filter(pl.col("symbol") == c)
        ta = np.zeros(len(idx))
        for e, st, xm, ex in zip(t["entry_ms"].to_numpy(), t["stop"].to_numpy(), t["exit_ms"].to_numpy(), t["entry"].to_numpy(), strict=True):
            n = 1.0 / I12.den_frac(np.array([ex]), np.array([st]))[0]
            a = np.searchsorted(day_ms, e, "right")
            b = np.searchsorted(day_ms, xm, "left")
            if b > a:
                ta[a:b] += n * dX[a:b]
        leg = (5.5 + slip.get(c, np.nan)) if np.isfinite(slip.get(c, np.nan)) else I12.LIQUID_TAKER_BP
        drag += ta * leg / 1e4
    return -pd.Series(drag, index=idx)


def fut_increment(bk: dict, arm: str = "V3_cost1.5") -> tuple[pd.Series, dict]:
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.bookx import streams as ST

    f = pd.read_parquet(C.R / "trendsr" / "daily_futures.parquet")
    f.index = pd.to_datetime(f.index)
    base = f.loc["2005-01-01":"2026-06-30"]
    scale = float(base["V11_trendonly"].std() / base["V0"].std())
    inc = ((f[arm] - f["V0"]) * scale).fillna(0.0)
    W, _meta = ST.load()
    w = W[SP.FUT].dropna()
    j = pd.concat([w, f["V11_trendonly"]], axis=1, join="inner").dropna()
    rb = {"scale_sd_V11_over_V0": scale, "bookx_fut_vs_daily_futures_V11_max_abs": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max()) if len(j) else None,
          "corr": float(j.corr().iloc[0, 1]) if len(j) > 2 else None, "mean_increment_bp_per_day": float(inc.loc["2005":"2026-06"].mean() * 1e4)}
    X = bk["X"][SP.FUT].fillna(0.0)
    d = (X * inc.reindex(X.index).fillna(0.0)).fillna(0.0)
    return d, rb


# ================================================================================================ D-V1CP-NETALL
def odds_at(shift: float) -> dict:
    from ai_trader.research.bookv1 import v1c as VC
    from ai_trader.research.v11u import book as UB
    from ai_trader.research.v11u import common as UC
    from ai_trader.research.v1ch import common as V
    from ai_trader.research.v1ch import odds as OD

    import json

    deb = json.loads((C.R / "ideation13" / "D-V1C-DEBIAS3.json").read_text(encoding="utf-8"))
    S_d3, (p10, p90), S_d2 = deb["S_d3"], deb["S_d3_interval80"], deb["S_d2_published"]
    o = VC.books("v1bP")["v1c"].loc[V.OFF0:V.CUT - pd.Timedelta(days=1)].fillna(0.0).to_numpy(float)
    sd_d = float(o.std(ddof=1))
    z = (o - o.mean()) / sd_d
    pidx = OD.path_idx(len(z), V.H_DAYS, OD.N_PATHS)
    boot = np.load(UC.OUT / "S_d2_boot_primary.npy")
    boot = boot[np.isfinite(boot)]
    rng = np.random.default_rng(V.SEED + 1)
    S_pred = rng.choice(boot, size=OD.N_PATHS, replace=True) - (S_d2 - S_d3)
    thr = {"Fc": V.THR_C, "Fb": V.THR_B, "FcP": UB.THR_FCP}
    scen = {"S_d3": S_d3, "S_d3_p10": p10, "S_d3_p90": p90, "PREDICTIVE_S_d3": S_pred}
    out = {"rb": {}, "net": {}, "S_d3": S_d3, "band80": [p10, p90], "shift": shift}
    for nm, Sv in scen.items():
        for lab, add in (("rb", 0.0), ("net", shift)):
            X = OD.simulate(z, sd_d, pidx, Sv + add)
            out[lab][nm] = {rk: {k: OD.rules(X, th)[k] for k in ("P_success", "P_inconclusive", "P_contradicts", "P_K2")} for rk, th in thr.items()}
            del X
            gc.collect()
    out["rb_equal"] = all(out["rb"][nm][rk][k] == deb["odds"][nm][rk][k] for nm in scen for rk in thr for k in ("P_success", "P_K2"))
    out["S_d3_net"] = S_d3 + shift
    out["band80_net"] = [p10 + shift, p90 + shift]
    return out


def d_v1cp_netall() -> dict:
    res = {"id": "D-V1CP-NETALL", "frozen_hashes_before": C.frozen_hashes()}
    BK = books3()
    rb0 = BK["v1c"]["check_v1c_vs_stored"]
    res["rb_v1c_vs_stored_max_abs"] = rb0
    if rb0 is None or rb0 > 1e-12:
        res.update(result="mismatch", rate=None, rate_text="composed v1c differs from book_daily_v1c.parquet", fix_class=None)
        C.save("D-V1CP-NETALL.json", res)
        return res
    res["v1cp_missing_slots"] = BK["v1cp"].get("missing_slots")
    t = trades()
    comp = components(t)
    seg_tr = np.array(t["seg"].to_list())
    res["per_trade"] = {k: {"touched": int((v[0] != 0).sum()), "mean_dR_IS": float(v[0][seg_tr == "IS"].mean()), "mean_dR_HO": float(v[0][seg_tr == "HO"].mean()), "leg": v[1]}
                        for k, v in comp.items()}
    res["per_trade"]["c6_latency"]["missing_b13"] = int((~(np.isfinite(t["b0"].to_numpy()) & np.isfinite(t["b13"].to_numpy()))).sum())
    res["per_trade"]["gap_stop_fills_in_exit_price"] = int(t["gap"].sum())
    res["books"] = {}
    for name, bk in BK.items():
        book = bk["book"]
        drags = {k: trade_drag(bk, t, v[0], v[1]) for k, v in comp.items()}
        drags["c5_rescale"] = rescale_drag(bk)
        drags["c8_fut"], fut_rb = fut_increment(bk, "V3_cost1.5")
        drags["c8b_fut_arm_cost2"], _ = fut_increment(bk, "V4_cost2")
        res.setdefault("fut_rb", fut_rb)
        off = {sg: seg_metrics(book, *lohi) for sg, lohi in SEGS.items()}
        rows = {"official": off}
        for k, d in drags.items():
            net = book + d.reindex(book.index).fillna(0.0)
            m = {sg: seg_metrics(net, *lohi) for sg, lohi in SEGS.items()}
            for sg in m:
                m[sg]["annual_drag_pct"] = float(-d.loc[SEGS[sg][0]:SEGS[sg][1]].mean() * 365 * 100)
                for q in ("sharpe", "cagr", "max_dd"):
                    m[sg][f"d_{q}"] = m[sg][q] - off[sg][q]
            rows[k] = m
        tot = sum(drags[k].reindex(book.index).fillna(0.0) for k in COMPOSED)
        net = book + tot
        m = {sg: seg_metrics(net, *lohi) for sg, lohi in SEGS.items()}
        for sg in m:
            m[sg]["annual_drag_pct"] = float(-tot.loc[SEGS[sg][0]:SEGS[sg][1]].mean() * 365 * 100)
            for q in ("sharpe", "cagr", "max_dd"):
                m[sg][f"d_{q}"] = m[sg][q] - off[sg][q]
                m[sg][f"interaction_{q}"] = m[sg][f"d_{q}"] - sum(rows[k][sg][f"d_{q}"] for k in COMPOSED)
        rows["composed"] = m
        # composed with the arms swapped in (peg arm, FUT cost x2) and the OFI bound added
        tot_hi = tot - drags["c1_peg"] + drags["c1a_peg_arm"] - drags["c8_fut"] + drags["c8b_fut_arm_cost2"] + drags["c9_ofi_arm"]
        nh = book + tot_hi
        rows["composed_high_arms"] = {sg: {**seg_metrics(nh, *lohi), "d_sharpe": seg_metrics(nh, *lohi).get("sharpe", np.nan) - off[sg]["sharpe"]} for sg, lohi in SEGS.items()}
        res["books"][name] = rows
        gc.collect()
    dS = res["books"]["v1cP"]["composed"]["SOFF"]["d_sharpe"]
    dS_hi = res["books"]["v1cP"]["composed_high_arms"]["SOFF"]["d_sharpe"]
    res["S_off_check"] = res["books"]["v1cP"]["official"]["SOFF"]["sharpe"]
    od = odds_at(dS)
    od_hi = odds_at(dS_hi)
    res["odds"] = od
    res["odds_high_arms"] = {k: od_hi[k] for k in ("S_d3_net", "band80_net", "net", "shift")}
    if not od["rb_equal"]:
        res.update(result="mismatch", rate=None, rate_text="D-V1C-DEBIAS3's odds not reproduced", fix_class=None)
    else:
        prim = res["books"]["v1cp"]["composed"]["IS"]["d_sharpe"]
        res.update(result="descriptive", rate=prim,
                   rate_text=f"v1c' replica IS Sharpe change {prim:+.3f} with every measured cost composed; v1cP 2022-01..2026-06 {dS:+.3f} -> S_d3 net {od['S_d3_net']:.3f} "
                             f"(80 % {od['band80_net'][0]:.2f}-{od['band80_net'][1]:.2f}); FcP P_success at S_d3 net {od['net']['S_d3']['FcP']['P_success']:.3f}",
                   fix_class="user-decision" if dS < -0.10 else None)
    res["frozen_hashes_after"] = C.frozen_hashes()
    C.save("D-V1CP-NETALL.json", res)
    return res


# ================================================================================================ D-ER-GATE-NET
def d_er_gate_net() -> dict:
    from ai_trader.research.pktaud import common as PC

    from .liq import _rstream, sharpe

    t = pl.read_parquet(C.R / "v1ccost" / "er_fund.parquet")
    e, s = t["entry"].to_numpy(), t["stop"].to_numpy()
    tier = t["tier"].to_list()
    ov = t["override"].to_numpy()
    spec = np.array(t["spec"].to_list())
    seg = np.array(t["seg"].to_list())
    why = np.array(t["why"].to_list())
    side = t["side"].to_numpy()
    q = {sp: float((why[(spec == sp) & (seg == "IS")] == "stop").mean()) for sp in ("A", "B")}
    qv = np.array([q[x] for x in spec])
    eng_in, eng_out = (PC.ENGINE["maker"] + PC.ENGINE["peg_slip"]) / 1e4, (PC.ENGINE["taker"] + PC.ENGINE["slip"]) / 1e4
    r_eng = -(eng_in + eng_out) * e / (np.abs(e - s) + e * (eng_in + eng_out))
    sl = np.where(np.isfinite(ov), ov, np.array([PC.TAKER_SLIP[k] for k in tier]))
    m_in = (PC.ENGINE["maker"] + np.array([PC.PEG_SLIP[k] for k in tier])) / 1e4
    x_exp = qv * np.array([PC.STOP_MEAN[k] for k in tier]) + (1 - qv) * sl
    m_out_exp = (PC.ENGINE["taker"] + x_exp) / 1e4
    m_out_plan = (PC.ENGINE["taker"] + sl) / 1e4
    r_mea = -(m_in + m_out_exp) * e / (np.abs(e - s) + e * (m_in + m_out_plan))
    adj_b = r_mea - r_eng
    f_is = np.where(side > 0, 0.118, -0.011)
    f_ho = np.where(side > 0, 0.038, -0.002)
    arms = {"a_engine": np.zeros(len(e)), "b_measured": adj_b, "c_measured_funding_IS": adj_b - f_is, "c_arm_funding_HO": adj_b - f_ho}
    R, Rf = t["R"].to_numpy(), t["R_fund"].to_numpy()
    res = {"id": "D-ER-GATE-NET", "q_stop_share_IS": q, "adj_b_q": {f"p{p}": float(np.percentile(adj_b, p)) for p in (1, 5, 50, 95, 99)},
           "adj_b_mean_by_tier": {k: float(adj_b[np.array(tier) == k].mean()) for k in ("liquid", "mid", "illiquid")}, "cells": {}}
    lab = {"sleeve": spec, "side": np.where(side > 0, "long", "short"), "tier": np.array(tier), "seg": seg}
    for an, adj in arms.items():
        for P in (0.10, 0.092, 0.081):
            g = P + adj
            blk = g < PC.LIVE_MIN_NET_ER
            cell = {"blocked": int(blk.sum()), "share": float(blk.mean()),
                    "mean_R_blocked": float(R[blk].mean()) if blk.any() else None, "mean_R_passed": float(R[~blk].mean()) if (~blk).any() else None,
                    "mean_R_fund_blocked": float(Rf[blk].mean()) if blk.any() else None, "mean_R_fund_passed": float(Rf[~blk].mean()) if (~blk).any() else None}
            for k, v in lab.items():
                cell[f"by_{k}"] = {str(u): {"n": int((v == u).sum()), "blocked": int((blk & (v == u)).sum())} for u in sorted(set(v.tolist()))}
            sh = {}
            for sp in ("A", "B"):
                msk = spec == sp
                sub = t.filter(pl.Series(msk))
                for sg in ("IS", "HO"):
                    a = _rstream(sub, sg)
                    b = _rstream(sub, sg, ~blk[msk])
                    sh[f"{sp}|{sg}"] = {"sharpe_all": sharpe(a), "sharpe_passed": sharpe(b) if (~blk[msk]).any() else None}
            cell["sleeve_sharpe"] = sh
            res["cells"][f"{an}|P{P}"] = cell
    rb = res["cells"]["a_engine|P0.1"]["blocked"] == 0 and res["cells"]["a_engine|P0.092"]["blocked"] == len(e) and res["cells"]["a_engine|P0.081"]["blocked"] == len(e)
    res["rb_pktaud"] = bool(rb)
    p = res["cells"]["c_measured_funding_IS|P0.1"]
    res.update(result="descriptive" if rb else "mismatch", rate=p["share"],
               rate_text=f"{p['blocked']} / {len(e)} WS16 entries blocked by the live gate (0.10) under measured costs plus flat per-side funding at PRIOR_NET_R 0.10; "
                         f"measured costs alone {res['cells']['b_measured|P0.1']['blocked']}; at 0.092 / 0.081: arm b {res['cells']['b_measured|P0.092']['blocked']} / {res['cells']['b_measured|P0.081']['blocked']}, "
                         f"arm c {res['cells']['c_measured_funding_IS|P0.092']['blocked']} / {res['cells']['c_measured_funding_IS|P0.081']['blocked']}" if rb else "PKTAUD's gate not reproduced",
               fix_class="user-decision" if p["share"] > 0.10 else None)
    C.save("D-ER-GATE-NET.json", res)
    return res


def main(argv: list[str]) -> None:
    what = argv or ["gate", "netall"]
    if "gate" in what:
        r = d_er_gate_net()
        C.log("D-ER-GATE-NET", r.get("result"), r.get("rate_text"))
    if "netall" in what:
        r = d_v1cp_netall()
        C.log("D-V1CP-NETALL", r.get("result"), r.get("rate_text"))


if __name__ == "__main__":
    main(sys.argv[1:])
