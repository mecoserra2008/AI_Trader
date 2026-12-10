"""SPREADSB ladder runner: strategies, folds, variants V0..V8 and rule tweaks E1..E5, fills, streams, OOS likelihood.

    python -m ai_trader.research.spreadsb.ladder run [SID ...] [--var V0,V5,...]
        -> data/research/spreadsb/ladder/<sid>.json (+ ll/<sid>.npz) and streams/<sid>.parquet

Machinery reused unchanged: spreads2 panels / find_trades / folds, ecmdtw legs / fit rows / edge_bp, spreads3 panels and
P3 / pick / trades / carry, pairmetrics.engine.evaluate (fills TT / MT x i / ii_taker / ii_miss). Signals on the full
history, P&L split by mask; one bar between signal and fill; both legs printed.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ai_trader.research.ecmdtw import core as E
from ai_trader.research.ecmdtw import study as ES
from ai_trader.research.pairmetrics import engine as G
from ai_trader.research.pairmetrics import metrics as M
from ai_trader.research.spreads2 import core as C
from ai_trader.research.spreads3 import panels as PN
from ai_trader.research.spreads3 import study as SS
from ai_trader.research.spreadsb import factors as FX
from ai_trader.research.spreadsb import models as MD

OUT = C.ROOT / "data" / "research" / "spreadsb"
END = "2026-12-08"
STRATS = {  # sid: (source, role)
    "PAXG_USDC": ("s2", "S1"), "IBIT_BTC": ("s2", "S2"), "EWY_KODEX200": ("s3", "S3"), "GLD_XAU": ("s3", "S4"),
    "CRACK321": ("s3", "S5"), "CRUSH": ("s3", "S6"), "BZ_CL": ("s2", "C1"), "SPCX_TSLA": ("s2", "C2"),
}
MODEL_VARS = ("V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8")
TWEAKS = ("E1", "E2", "E3", "E4", "E5")
NSIM = 20
E0 = 1000.0


# ------------------------------------------------------------------------------------------------------------ strategies
def _stale(sym: str, idx: pd.DatetimeIndex) -> np.ndarray:
    k = C.klines(sym)
    t = k.turnover.reindex(idx)
    return ~(t.fillna(0).to_numpy(float) > 0)


def build(sid: str) -> SimpleNamespace:
    src, role = STRATS[sid]
    if src == "s3":
        P = PN.build(sid)
        freq = {"bybit5": "5m", "h1": "h1", "yfd": "d"}[P.cand.src]
        proto, is_m, ho_m = SS.protocol(P)
        long = proto == "long"
        rule = "E" if sid == "EWY_KODEX200" else "ECM"
    else:
        ps = C.BY_ID[sid]
        p = C.build(ps, end=END)
        cache = json.loads((E.OUT / "pairs" / f"{sid}.json").read_text(encoding="utf-8"))
        p.costs = cache["costs"]
        L = E.legs(p)
        fam = C.FAMILY[ps.family]
        idx = p.idx
        dt = np.r_[0.0, np.diff(idx.asi8) / 1e9] / PN.YEAR_S
        cand = SimpleNamespace(pid=sid, src="bybit5", beta="johansen" if ps.control else "theory", family=ps.family)
        P = PN.P3(cand, p, L, C.robust_sigma(p.d), fam["stops"], fam["hl"], 5 / 60, 3, _stale(ps.a, idx), _stale(ps.b, idx),
                  dt, (0.0, 0.0, 0.0, 0.0), {})
        freq = "5m"
        long = ps.long
        hist = P.hist
        t = np.asarray(p.idx >= C.CUT)
        is_m, ho_m = hist & ~t, hist & t
        rule = "ECM"
    base = is_m if long else P.hist
    nd = len(np.unique(P.p.day[base]))
    K = 6 if nd >= 60 else 4
    blocks = C.day_blocks(P.p.day[base], K)
    emb = max(P.stops) + 2
    folds = []
    for k in range(len(blocks)):
        tr, te = C.split_masks(P.p, base, blocks, (k,), emb)
        if tr.sum() >= 50 and te.sum() >= 5:
            folds.append((k, tr, te))
    real = ("MT", "ii_taker") if freq == "5m" else ("TT", "i")
    combos = (("MT", "i"), ("MT", "ii_taker"), ("MT", "ii_miss"), ("TT", "i")) if freq == "5m" else (("TT", "i"),)
    bpd = {"5m": 288, "h1": 7, "d": 1}[freq]
    return SimpleNamespace(sid=sid, role=role, src=src, P=P, freq=freq, long=long, is_m=is_m, ho_m=ho_m, base=base,
                           folds=folds, K=len(blocks), emb=emb, real=real, sel=real[0], combos=combos, rule=rule,
                           control=role.startswith("C"), bpd=bpd, factors=None)


def factor_panel(S: SimpleNamespace) -> FX.Rolling:
    if S.factors is None:
        R, names = FX.returns_panel(S.P.p.idx, S.freq)
        roll = FX.rolling_pca(R, S.P.p.idx, names, FX.WINDOW[S.freq])
        S.factors = SimpleNamespace(R=R, names=names, roll=roll)
    return S.factors


def with_stops(S: SimpleNamespace, mult: float) -> PN.P3:
    P = copy.copy(S.P)
    P.stops = tuple(max(1, int(round(s * mult))) for s in S.P.stops)
    return P


# ------------------------------------------------------------------------------------------------------------ specs
def _rt(P: PN.P3, pan, lv: str) -> np.ndarray:
    ca, cb = P.p.costs["levels"][lv]
    return 2 * (ca + np.abs(np.where(np.isfinite(pan.hedge), pan.hedge, -1.0)) * cb)


def _rv1d(P: PN.P3, bpd: int) -> np.ndarray:
    dd = np.r_[np.nan, np.diff(P.p.d)]
    rv = np.sqrt(pd.Series(dd ** 2).rolling(bpd, min_periods=max(1, bpd // 2)).sum()).shift(1).to_numpy()
    return rv


def model_spec(S, P: PN.P3, train: np.ndarray, var: str, info: dict) -> tuple:
    """(pan, es, sigs, cells) for an ECM-family variant; info gets the fit diagnostics; info['ll'] the OOS ll inputs."""
    p, L, live = P.p, P.L, P.p.live
    ps = p.ps
    stops = P.stops
    beta0 = E.johansen_beta(L.uA, L.uB, train) if ps.control else 1.0
    info["beta0"] = beta0
    var_m = var if var in MODEL_VARS else "V0"
    m, fc, pan, F, Fraw = None, None, None, None, None
    if var_m == "V4":
        jt = MD.johansen_trace(L, live, train, P.stat_step if S.freq != "5m" else 3)
        info["johansen"] = jt
        var_m = "V0" if jt["reject_r0"] else "V3"
        info["cgate_to"] = var_m
    if var_m in ("V0", "V1", "V3", "V5", "V6", "V7"):
        beta = E.johansen_beta(L.uA, L.uB, train) if (var_m == "V1" or ps.control) else 1.0
        pan = E.with_hedge(p, beta) if (ps.control or var_m == "V1") else p
        if var_m in ("V5", "V6"):
            fp = factor_panel(S)
            k = 1
            if var_m == "V5":
                k, ics = FX.bai_ng_k(fp.R[train & live])
                info["bai_ng"] = {"k": k, "ic": ics}
            F = fp.roll.lagged[:, :k] if k else None
            if F is not None:
                m0 = MD.fit_linear(L, live, train, beta)
                z, _ = MD.zvec(L, beta, train)
                rows = E.fit_rows(L, z, live, train, MD.PMAX)
                X = MD.design(L, z, m0.p, True, F, rows=rows)[:, 1:]  # no constant
                ncore = X.shape[1] - F.shape[1]
                keep, vlog = FX.vif_filter(X, list(range(ncore, X.shape[1])))
                kf = [c - ncore for c in keep if c >= ncore]
                info["vif"] = vlog
                info["factors_kept"] = kf
                F = F[:, kf] if kf else None
                Fraw = fp.roll.raw[:, kf] if kf else None
                if F is not None:
                    m = MD.fit_linear(L, live, train, beta, F=F, p=m0.p)
                else:
                    m = m0
            info["k"] = k
        if m is None:
            gamma = None
            if var_m == "V7":
                gamma = float(np.nanmedian(_rt(P, pan, "MT"))) / 1e4
                info["gamma_log"] = gamma
            p0 = None
            if var_m == "V7":
                p0 = MD.fit_linear(L, live, train, beta).p
            m = MD.fit_linear(L, live, train, beta, ec=(var_m != "V3"), gamma=gamma, p=p0)
        fc = MD.forecast_iter(m, L, stops) if m.kind == "tv" else MD.forecast_linear(m, L, stops, Fraw)
        edges = {T: E.edge_bp(*fc[T], L, pan.hedge) for T in stops}
    elif var_m == "V2":
        m = MD.fit_eg1(L, live, train)
        pan = E.with_hedge(p, m.beta)
        f = MD.forecast_eg1(m, L, stops)
        edges = {T: 1e4 * np.expm1(f[T]) for T in stops}
    elif var_m == "V8":
        beta = E.johansen_beta(L.uA, L.uB, train) if ps.control else 1.0
        pan = E.with_hedge(p, beta) if ps.control else p
        pz = MD.fit_linear(L, live, train, beta).p
        m = MD.fit_ms(L, live, train, beta, pz)
        fc, filt, pred = MD.forecast_ms(m, L, live, stops)
        info["ms"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.ms.items()}
        info["ms_pred"] = pred
        edges = {T: E.edge_bp(*fc[T], L, pan.hedge) for T in stops}
    info["model"] = m
    info["F"] = F
    info.update({"beta": m.beta, "p": m.p, "kappa": m.kappa if m.kind in ("lin", "eg1") else None, "n_fit": m.info.get("n")})
    lv_thr = "TT" if var == "E5" else "MT"
    rt = _rt(P, pan, lv_thr)
    margins = (2.0, 2.5, 3.0) if var == "E1" else E.MARGINS
    cells = [(mg, T) for mg in margins for T in stops]
    sig = rt
    if var == "E4":
        rv = _rv1d(P, S.bpd)
        thr = float(np.nanpercentile(rv[train], 80))
        sig = np.where(rv > thr, np.inf, rt)
        info["hv_thr"] = thr
    return pan, {T: -edges[T] for T in stops}, {T: sig for T in stops}, cells


def e_spec(S, P: PN.P3, train: np.ndarray, var: str, info: dict) -> tuple:
    """Rule E (EWMA mean z-band) and its tweaks."""
    p = P.p
    mE = pd.Series(p.d).ewm(halflife=P.hl, min_periods=max(P.hl // 2, 2)).mean().shift(1).to_numpy()
    e = p.d - mE
    zs = (2.0, 3.0, 4.0) if var == "E1" else C.Z
    cells = [(z, T) for z in zs for T in P.stops]
    sig = P.sig
    if var == "E4":
        rv = _rv1d(P, S.bpd)
        thr = float(np.nanpercentile(rv[train], 80))
        sig = np.where(rv > thr, np.inf, sig)
        info["hv_thr"] = thr
    if var == "E5":
        rt = float(np.nanmedian(_rt(P, p, "TT"))) / 1e4
        sig = np.where(np.abs(e) > rt, sig, np.inf)
        info["rt_tt_log"] = rt
    info["model"] = None
    return p, {T: e for T in P.stops}, {T: sig for T in P.stops}, cells


def spec(S, var: str, train: np.ndarray, info: dict) -> tuple[tuple, PN.P3]:
    P = with_stops(S, 2.0) if var == "E2" else (with_stops(S, 0.5) if var == "E3" else S.P)
    if var.startswith("E") and S.rule == "E" and var != "E":
        return e_spec(S, P, train, var, info), P
    if var == "E":
        return e_spec(S, P, train, var, info), P
    return model_spec(S, P, train, var, info), P


# ------------------------------------------------------------------------------------------------------------ costing
def cost(P: PN.P3, tr: np.ndarray, test: np.ndarray, combo: tuple, seed: int, nsim: int = NSIM) -> dict:
    """spreads3.study.cost plus the P&L components (median simulation) and the fills."""
    lv, sc = combo
    ctx = SimpleNamespace(p=P.p)
    ns = 1 if (sc == "i" or lv == "TT") else nsim
    ev = G.evaluate(ctx, tr, test, lv, sc, f=G.F_BASE, nsim=ns, seed=seed)
    Mx = SS.carry_matrix(P, tr, ev["days"])
    taken = np.isfinite(ev["tnet"]).astype(float) if len(tr) else np.zeros((ns, 0))
    car = taken @ Mx if len(tr) else np.zeros((ns, len(ev["days"])))
    tcar = Mx.sum(1)[None, :] if len(tr) else np.zeros((1, 0))
    comps = {k: float(np.median(v.sum(1))) for k, v in ev["comps"].items()}
    return {"days": ev["days"], "net": ev["net"] + car, "tnet": ev["tnet"] + tcar, "thold": ev["thold"], "ha": ev["ha"],
            "test_bars": ev["test_bars"], "carry_bp": float(car.mean(0).sum()) if car.size else 0.0, "comps": comps,
            "fills": float(np.median((ev["fa"] + ev["fb"]).sum(1))) if np.size(ev["fa"]) else 0.0}


def cat(evs: list[dict]) -> dict:
    out = SS.cat(evs)
    out["comps"] = {k: sum(e["comps"].get(k, 0.0) for e in evs) for k in G.COMPS}
    out["fills"] = sum(e["fills"] for e in evs)
    return out


def sheet(P: PN.P3, ct: dict) -> tuple[pd.Series, dict]:
    s, ts = SS.stream(P, ct)
    hbar = ts.get("hbar", 1.0) or 1.0
    days = max(ts.get("days", 0), 1)
    cp = ct["comps"]
    costs = -(cp.get("fee", 0) + cp.get("slip", 0) + cp.get("adverse", 0) + cp.get("delay", 0))
    gross = cp.get("capture", 0.0)
    ts["cost_share"] = float(costs / abs(gross)) if gross else None
    ts["turnover_x_year"] = float(ct["fills"] / (1 + hbar) / days * 365)
    ts["comps_bp"] = cp
    return s, ts


# ------------------------------------------------------------------------------------------------------------ runner
def _ll_arrays(S, info: dict, var: str, test: np.ndarray, beta0: float) -> np.ndarray | None:
    m = info.get("model")
    if m is None or m.kind == "eg1":
        return None
    out = np.full(len(S.P.p.idx), np.nan, np.float32)
    rows, ll = MD.oos_loglik(m, S.P.L, S.P.p.live, test, beta0, info.get("F"), info.get("ms_pred"))
    out[rows] = ll
    return out


def run_variant(S, var: str) -> dict:
    t0 = time.time()
    P0 = S.P
    evs = {c: [] for c in S.combos}
    po, ll_cv, fits, cells, is_sc, oos_sc = [], np.full(len(P0.p.idx), np.nan, np.float32), [], [], [], []
    trades_all = []
    for k, train, test in S.folds:
        info: dict = {}
        sp, P = spec(S, var, train, info)
        b, sr = SS.pick(P, sp, train, S.sel)
        is_sc.append(sr)
        oos_sc.append(SS.oos_scores(P, sp, test, S.sel))
        cells.append(list(sp[3][b]))
        tr = SS.trades(sp, b, test)
        trades_all.append(np.column_stack([tr, np.full(len(tr), k)]) if len(tr) else np.zeros((0, 6)))
        for c in S.combos:
            evs[c].append(cost(P, tr, test, c, 1000 * k + 7))
        keep = ~P.stale_thin[tr[:, 0].astype(int)] if len(tr) else np.zeros(0, bool)
        po.append(cost(P, tr[keep], test, S.real, 1000 * k + 7))
        lla = _ll_arrays(S, info, var, test, info.get("beta0", 1.0))
        if lla is not None:
            ok = np.isfinite(lla)
            ll_cv[ok] = lla[ok]
        fits.append({k2: v for k2, v in info.items() if k2 not in ("model", "F", "ms_pred")})
    res = {"var": var, "cells": cells, "fits": fits, "cv": {}, "streams": {}}
    for c in S.combos:
        s, ts = sheet(P0, cat(evs[c]))
        res["cv"][f"{c[0]}_{c[1]}"] = ts
        res["streams"][("cv", f"{c[0]}_{c[1]}")] = s
    s, ts = sheet(P0, cat(po))
    res["cv"]["po"] = ts
    res["streams"][("cv", "po")] = s
    res["pbo_cells"] = C.pbo(np.array(is_sc), np.array(oos_sc)) if len(is_sc) >= 3 else None
    res["ll_cv"] = ll_cv
    res["trades"] = np.vstack(trades_all) if trades_all else np.zeros((0, 6))
    if S.long:
        info = {}
        sp, P = spec(S, var, S.is_m, info)
        b, _ = SS.pick(P, sp, S.is_m, S.sel)
        tr = SS.trades(sp, b, S.ho_m)
        ho = {"cell": list(sp[3][b])}
        for c in S.combos:
            s, ts = sheet(P0, cat([cost(P, tr, S.ho_m, c, 99)]))
            ho[f"{c[0]}_{c[1]}"] = ts
            res["streams"][("ho", f"{c[0]}_{c[1]}")] = s
        keep = ~P.stale_thin[tr[:, 0].astype(int)] if len(tr) else np.zeros(0, bool)
        s, ts = sheet(P0, cat([cost(P, tr[keep], S.ho_m, S.real, 99)]))
        ho["po"] = ts
        res["streams"][("ho", "po")] = s
        res["ho"] = ho
        res["ho_fit"] = {k2: v for k2, v in info.items() if k2 not in ("model", "F", "ms_pred")}
        res["ll_ho"] = _ll_arrays(S, info, var, S.ho_m, info.get("beta0", 1.0))
        res["ho_trades"] = tr
    res["secs"] = round(time.time() - t0, 1)
    return res


def variants_for(S) -> list[str]:
    if S.rule == "E":  # EWY: the ECM ladder plus rule E with its tweaks
        return ["E"] + list(MODEL_VARS) + [f"{t}" for t in TWEAKS]
    return list(MODEL_VARS) + list(TWEAKS)


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


def run(sid: str, only: list[str] | None = None) -> dict:
    t0 = time.time()
    S = build(sid)
    vs = only or variants_for(S)
    out = {"sid": sid, "role": S.role, "freq": S.freq, "long": S.long, "K": S.K, "emb": S.emb, "real": list(S.real),
           "rule": S.rule, "n_bars": int(len(S.P.p.idx)), "start": str(S.P.p.idx[S.P.hist][0]), "end": str(S.P.p.idx[S.P.hist][-1]),
           "thin": S.P.p.thin, "variants": {}}
    rows, lls, trades = [], {}, {}
    for v in vs:
        # E-tweaks on the EWY rule E are named E1..E5; on its ECM ladder they are not run (registered: tweaks on the primary rule)
        r = run_variant(S, v)
        for (seg, key), s in r.pop("streams").items():
            if len(s):
                rows.append(pd.DataFrame({"date": s.index, "r": s.to_numpy(), "strategy": sid, "variant": v, "seg": seg,
                                          "combo": key}))
        lls[f"cv_{v}"] = r.pop("ll_cv")
        if r.get("ll_ho") is not None:
            lls[f"ho_{v}"] = r.pop("ll_ho")
        else:
            r.pop("ll_ho", None)
        trades[f"cv_{v}"] = r.pop("trades")
        if "ho_trades" in r:
            trades[f"ho_{v}"] = r.pop("ho_trades")
        out["variants"][v] = r
        rk = f"{S.real[0]}_{S.real[1]}"
        print(sid, v, "cv", round(r["cv"][rk]["sharpe"], 2), "n", r["cv"][rk].get("n_trades"),
              "ho", round(r.get("ho", {}).get(rk, {}).get("sharpe", float("nan")), 2), r["secs"], "s", flush=True)
    if S.factors is not None:
        out["factor_refits"] = [{k: v for k, v in rf.items() if k != "loadings"} | {"loadings": np.round(rf["loadings"], 3).tolist()}
                                for rf in S.factors.roll.refits]
        out["factor_names"] = S.factors.names
    out["secs"] = round(time.time() - t0, 1)
    for d in ("ladder", "streams", "ll", "trades"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    suffix = "" if only is None else "_" + "_".join(vs)
    (OUT / "ladder" / f"{sid}{suffix}.json").write_text(json.dumps(out, default=_js, indent=1), encoding="utf-8")
    if rows:
        pd.concat(rows).to_parquet(OUT / "streams" / f"{sid}{suffix}.parquet", compression="zstd")
    np.savez_compressed(OUT / "ll" / f"{sid}{suffix}.npz", day=S.P.p.day, **lls)
    np.savez_compressed(OUT / "trades" / f"{sid}{suffix}.npz", **trades)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    only = None
    if "--var" in a:
        i = a.index("--var")
        only = a[i + 1].split(",")
        a = a[:i] + a[i + 2:]
    if a[:1] == ["run"]:
        for sid in (a[1:] or list(STRATS)):
            run(sid, only)
    else:
        print(__doc__)
