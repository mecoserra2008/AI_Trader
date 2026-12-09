"""SPREADS3 study: battery + cost-aware screening of the 40 candidates with the program's own rules and fill engine.

    python -m ai_trader.research.spreads3.study run [PID ...]   -> data/research/spreads3/cands/<pid>.json, streams/<pid>.parquet
    python -m ai_trader.research.spreads3.study summary [--record]  -> scoreboard.json / .csv, H-SP3-1..6 tests (and records)

Per candidate (protocol registered in research/hypotheses.yaml, H-SP3 block):
  rules    S (static training-mean z-band), E (EWMA mean, SPREADS2 model E), ECM (ECMDTW VECM edge vs the MT round trip);
           grids 3 x 3; cell chosen by training Sharpe at the selection level (TT for cash legs, MT for Bybit 5m), exactly
           as ecmdtw.study._evaluate; signals on the full history, P&L split by mask.
  fills    pairmetrics.engine.evaluate unchanged: TT/i, MT/i, MT/ii_taker, MT/ii_miss (20 simulations, the
           median-final-equity path), plus a carry / borrow component; printed-only variant at the realistic combo.
  folds    long protocol: blocked K = 6 purged folds on llm_in_sample choose the rule; refit on all llm_in_sample, read the
           clean_holdout once. Short: K-fold over all data (exploratory).
  capital  L = 1: N_A = E / (1 + |h|), r = bp / 1e4 / (1 + |h|), E0 $1,000 (PAIRMETRICS convention); calendar-day
           returns (zero on days without a bar), Sharpe x sqrt(365).
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ai_trader.research import econ_gate as GT
from ai_trader.research.ecmdtw import core as E
from ai_trader.research.ecmdtw import study as ES
from ai_trader.research.pairmetrics import engine as G
from ai_trader.research.pairmetrics import metrics as M
from ai_trader.research.spreads2 import core as C
from ai_trader.research.spreads3 import panels as PN
from ai_trader.research.spreads3 import stats as ST
from ai_trader.research.spreads3 import universe as U

OUT = PN.C.ROOT / "data" / "research" / "spreads3"
METHODS = ("S", "E", "ECM")
COMBOS = (("TT", "i"), ("MT", "i"), ("MT", "ii_taker"), ("MT", "ii_miss"))
REAL = {"yfd": ("TT", "i"), "h1": ("TT", "i"), "bybit5": ("MT", "ii_taker")}
SEL_LV = {"yfd": "TT", "h1": "TT", "bybit5": "MT"}
NSIM = 20
N_TRIALS = 40 * 3 * 9
LONG_IS, LONG_HO = 250, 60
E0 = 1000.0


def ckey(c: tuple[str, str]) -> str:
    return f"{c[0]}_{c[1]}"


# ------------------------------------------------------------------------------------------------------------ rules
def prepare(P: PN.P3) -> None:
    P.W = E.dtw_windows(P.L.duA, P.L.duB, P.p.live)
    P.F = E.dtw_features(P.W, len(P.p.idx))


def inputs(P: PN.P3, train: np.ndarray) -> tuple[dict, dict]:
    inp, info, _z, _ez = ES._method_inputs(P.p, P.L, P.W, P.F, P.sig, train, P.stops)
    mE = pd.Series(P.p.d).ewm(halflife=P.hl, min_periods=max(P.hl // 2, 2)).mean().shift(1).to_numpy()
    eE = P.p.d - mE
    cells = [(zz, T) for zz in C.Z for T in P.stops]
    out = {"S": inp["S"], "E": (P.p, {T: eE for T in P.stops}, {T: P.sig for T in P.stops}, cells), "ECM": inp["ECM"]}
    keep = {k: info[k] for k in ("beta", "mu", "p", "alpha_A", "alpha_B", "kappa", "n_fit")}
    return out, keep


def pick(P: PN.P3, spec: tuple, train: np.ndarray, lv: str) -> tuple[int, list[float]]:
    pan, es, sigs, cells = spec
    CA, CB = ES._unit_cums(P.p)
    ca, cb = P.p.costs["levels"][lv]
    dtr = np.unique(P.p.day[train])
    runs = ES._runs(pan, es, sigs, cells, train, CA, CB)
    sr = [C.sharpe(C.net(r, ca, cb)[dtr]) for r in runs]
    return int(np.argmax(sr)), sr


def oos_scores(P: PN.P3, spec: tuple, test: np.ndarray, lv: str) -> list[float]:
    pan, es, sigs, cells = spec
    CA, CB = ES._unit_cums(P.p)
    ca, cb = P.p.costs["levels"][lv]
    dte = np.unique(P.p.day[test])
    return [C.sharpe(C.net(r, ca, cb)[dte]) for r in ES._runs(pan, es, sigs, cells, test, CA, CB)]


def trades(spec: tuple, cell: int, test: np.ndarray) -> np.ndarray:
    pan, es, sigs, cells = spec
    zc, T = cells[cell]
    force = pan.force if pan.ps.kind == "letf" else None
    rows = [(i0, x0, s, hi) for lo, hi in C.segments(test)
            for i0, x0, s in C.find_trades(es[T], sigs[T], pan.live, zc, T, lo, hi, force)]
    arr = np.array(rows, float).reshape(-1, 4)
    h = pan.hedge[arr[:, 0].astype(int) + 1] if len(arr) else np.zeros(0)
    return np.column_stack([arr[:, :3], np.where(np.isfinite(h), h, -1.0), arr[:, 3]])


# ------------------------------------------------------------------------------------------------------------ costing
def carry_matrix(P: PN.P3, tr: np.ndarray, dte: np.ndarray) -> np.ndarray:
    """(n_trades, n_days) carry + borrow in bp of the leg-A notional over the bars the engine books as held."""
    nt, nd = len(tr), len(dte)
    Mx = np.zeros((nt, nd))
    ca, ba, cb, bb = P.carry
    if not nt or not any((ca, ba, cb, bb)):
        return Mx
    I, X = tr[:, 0].astype(int), tr[:, 1].astype(int)
    S, h = tr[:, 2], tr[:, 3]
    pa, pb = S, S * h
    rate = pa * ca - np.maximum(-pa, 0) * ba + pb * cb - np.maximum(-pb, 0) * bb
    e0 = I + 1
    lens = np.maximum(X - e0, 0)
    tid = np.repeat(np.arange(nt), lens)
    bars = np.repeat(e0 + 1, lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
    np.add.at(Mx, (tid, np.searchsorted(dte, P.p.day[bars])), 1e4 * rate[tid] * P.dt_years[bars])
    return Mx


def cost(P: PN.P3, tr: np.ndarray, test: np.ndarray, combo: tuple, seed: int) -> dict:
    lv, sc = combo
    ctx = SimpleNamespace(p=P.p)
    nsim = 1 if (sc == "i" or lv == "TT") else NSIM
    ev = G.evaluate(ctx, tr, test, lv, sc, f=G.F_BASE, nsim=nsim, seed=seed)
    Mx = carry_matrix(P, tr, ev["days"])
    taken = np.isfinite(ev["tnet"]).astype(float) if len(tr) else np.zeros((nsim, 0))
    car = taken @ Mx if len(tr) else np.zeros((nsim, len(ev["days"])))
    tcar = Mx.sum(1)[None, :] if len(tr) else np.zeros((1, 0))
    return {"days": ev["days"], "net": ev["net"] + car, "tnet": ev["tnet"] + tcar, "thold": ev["thold"],
            "ha": ev["ha"], "test_bars": ev["test_bars"], "carry_bp": float(car.mean(0).sum()) if car.size else 0.0}


def cat(evs: list[dict]) -> dict:
    nsim = max(e["net"].shape[0] for e in evs)
    rep = lambda a: np.repeat(a, nsim, 0) if a.shape[0] == 1 and nsim > 1 else a  # noqa: E731
    return {"days": np.concatenate([e["days"] for e in evs]), "net": np.concatenate([rep(e["net"]) for e in evs], 1),
            "tnet": np.concatenate([rep(e["tnet"]) if e["tnet"].size else np.zeros((nsim, 0)) for e in evs], 1),
            "thold": np.concatenate([rep(e["thold"]) if e["thold"].size else np.zeros((nsim, 0)) for e in evs], 1),
            "ha": np.concatenate([e["ha"] for e in evs]), "test_bars": int(sum(e["test_bars"] for e in evs)),
            "carry_bp": float(sum(e["carry_bp"] for e in evs))}


def stream(P: PN.P3, ct: dict) -> tuple[pd.Series, dict]:
    """Calendar-day equity returns of the median-final-equity simulation + the tear-sheet."""
    hbar = float(np.median(ct["ha"])) if len(ct["ha"]) else 1.0
    r = ct["net"] / 1e4 / (1 + hbar)
    j = int(np.argsort(r.sum(1))[r.shape[0] // 2]) if r.shape[0] > 1 else 0
    days = ct["days"]
    if not len(days):
        return pd.Series(dtype=float), {"days": 0}
    d0 = P.p.idx[0].normalize()
    full = np.arange(days.min(), days.max() + 1)
    rf = np.zeros(len(full))
    rf[days - days.min()] = r[j]
    dt = d0 + pd.to_timedelta(full, unit="D")
    iso = dt.isocalendar()
    tn = ct["tnet"][j] if ct["tnet"].size else np.zeros(0)
    th = ct["thold"][j] if ct["thold"].size else np.zeros(0)
    ok = np.isfinite(tn)
    trd = {"net_usd": tn[ok] / 1e4 * E0 / (1 + hbar), "net_bp": tn[ok], "hold_h": th[ok] * P.bar_h,
           "exposure": float(np.nansum(th) / max(ct["test_bars"], 1)), "turnover": None, "comps_usd": {}}
    ts = M.tearsheet(rf, E0, (iso.year * 100 + iso.week).to_numpy(), (dt.year * 12 + dt.month).to_numpy(), trd)
    ts.pop("dd_series", None)
    ts["hbar"] = hbar
    ts["carry_bp_total"] = ct["carry_bp"]
    return pd.Series(rf, index=dt.tz_localize(None) if dt.tz is not None else dt), ts


# ------------------------------------------------------------------------------------------------------------ runner
def protocol(P: PN.P3) -> tuple[str, np.ndarray, np.ndarray]:
    hist = P.hist
    t = np.asarray(P.p.idx >= PN.CUT)
    is_m, ho_m = hist & ~t, hist & t
    long = is_m.sum() >= LONG_IS and ho_m.sum() >= LONG_HO
    return ("long" if long else "short"), is_m, ho_m


def run_pair(pid: str) -> dict:
    t0 = time.time()
    P = PN.build(pid)
    c = P.cand
    prepare(P)
    real, sel = REAL[c.src], SEL_LV[c.src]
    proto, is_m, ho_m = protocol(P)
    base = is_m if proto == "long" else P.hist
    nd = len(np.unique(P.p.day[base]))
    K = 6 if nd >= 60 else 4
    blocks = C.day_blocks(P.p.day[base], K)
    emb = max(P.stops) + 2
    res: dict = {"pid": pid, "family": c.family, "src": c.src, "M": c.M, "T": c.T, "score": c.score, "protocol": proto,
                 "K": len(blocks), "bars": int(P.hist.sum()), "is_bars": int(is_m.sum()), "ho_bars": int(ho_m.sum()),
                 "start": str(P.p.idx[P.hist][0]), "end": str(P.p.idx[P.hist][-1]), "thin": P.p.thin,
                 "costs": {k: v for k, v in P.p.costs.items() if k != "levels"},
                 "levels": {k: list(v) for k, v in P.p.costs["levels"].items()}, "info": P.info,
                 "stale_thin_share": float(np.mean(P.stale_thin[P.hist])), "carry": list(P.carry)}
    res["stats"] = ST.battery(P)
    folds = {m: {ckey(cb): [] for cb in COMBOS} | {"po": []} for m in METHODS}
    is_sc, oos_sc, fits, cells_by = {m: [] for m in METHODS}, {m: [] for m in METHODS}, [], {m: [] for m in METHODS}
    for k in range(len(blocks)):
        train, test = C.split_masks(P.p, base, blocks, (k,), emb)
        if train.sum() < 50 or test.sum() < 5:
            continue
        spec, info = inputs(P, train)
        fits.append(info)
        for m in METHODS:
            b, sr = pick(P, spec[m], train, sel)
            is_sc[m].append(sr)
            oos_sc[m].append(oos_scores(P, spec[m], test, sel))
            cells_by[m].append(list(spec[m][3][b]))
            tr = trades(spec[m], b, test)
            for cb in COMBOS:
                folds[m][ckey(cb)].append(cost(P, tr, test, cb, 1000 * k + 7))
            keep = ~P.stale_thin[tr[:, 0].astype(int)] if len(tr) else np.zeros(0, bool)
            folds[m]["po"].append(cost(P, tr[keep], test, real, 1000 * k + 7))
    cv: dict = {}
    streams = {}
    for m in METHODS:
        cv[m] = {}
        for key, evs in folds[m].items():
            if not evs:
                continue
            s, ts = stream(P, cat(evs))
            cv[m][key] = ts
            streams[(m, "cv", key)] = s
        cv[m]["pbo_kfold"] = C.pbo(np.array(is_sc[m]), np.array(oos_sc[m])) if len(is_sc[m]) >= 3 else None
        cv[m]["cells"] = cells_by[m]
    rk = ckey(real)
    sel_m = max(METHODS, key=lambda m: cv[m].get(rk, {}).get("sharpe", -1e9))
    res.update(cv=cv, selected=sel_m, fits=fits)
    if proto == "long":
        spec, info = inputs(P, is_m)
        res["fit_is"] = info
        ho = {}
        for m in METHODS:
            b, sr = pick(P, spec[m], is_m, sel)
            tr = trades(spec[m], b, ho_m)
            ho[m] = {"cell": list(spec[m][3][b])}
            for cb in COMBOS:
                s, ts = stream(P, cost(P, tr, ho_m, cb, 99))
                ho[m][ckey(cb)] = ts
                streams[(m, "ho", ckey(cb))] = s
            keep = ~P.stale_thin[tr[:, 0].astype(int)] if len(tr) else np.zeros(0, bool)
            s, ts = stream(P, cost(P, tr[keep], ho_m, real, 99))
            ho[m]["po"] = ts
            streams[(m, "ho", "po")] = s
        res["holdout"] = ho
    # econ-gate card on the primary stream (holdout for long, K-fold OOS for short)
    seg = "ho" if proto == "long" else "cv"
    x = streams.get((sel_m, seg, rk))
    if x is not None and len(x) >= 60 and np.count_nonzero(x.to_numpy()) >= 10:
        V = pd.concat([streams[(m, seg, rk)] for m in METHODS if (m, seg, rk) in streams], axis=1).fillna(0).to_numpy()
        spec_g = GT.GateSpec(name=f"SP3_{pid}_{sel_m}_{seg}", mechanism=c.mechanism, expected_sign=1, family="spreads3",
                             hypothesis="H-SP3-2" if c.src != "bybit5" else "H-SP3-3", n_trials=N_TRIALS, n_boot=299,
                             n_placebo=99)
        try:
            card = GT.strategy_gate(x.to_numpy(), spec_g, [str(d.date()) for d in x.index], variants=V)
            (OUT / "cards").mkdir(parents=True, exist_ok=True)
            GT.write_card(card, OUT / "cards" / f"{pid}.json")
            res["gate"] = {"verdict": card.get("verdict"), "checks": card.get("checks"),
                           "p_inference": card.get("inference", {}).get("p_inference")}
        except (ValueError, np.linalg.LinAlgError, ZeroDivisionError) as e:
            res["gate"] = {"verdict": "error", "error": str(e)[:120]}
    else:
        res["gate"] = {"verdict": "skip", "reason": "fewer than 60 days or fewer than 10 active days"}
    res["secs"] = round(time.time() - t0, 1)
    (OUT / "cands").mkdir(parents=True, exist_ok=True)
    (OUT / "streams").mkdir(parents=True, exist_ok=True)
    (OUT / "cands" / f"{pid}.json").write_text(json.dumps(res, default=_js, indent=1), encoding="utf-8")
    rows = [pd.DataFrame({"date": s.index, "r": s.to_numpy(), "method": m, "seg": sg, "combo": key})
            for (m, sg, key), s in streams.items() if len(s)]
    if rows:
        pd.concat(rows).to_parquet(OUT / "streams" / f"{pid}.parquet", compression="zstd")
    return res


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


def run(pids: list[str]) -> None:
    for pid in pids:
        try:
            r = run_pair(pid)
            rk = ckey(REAL[r["src"]])
            print(pid, r["protocol"], r["selected"], "cv", round(r["cv"][r["selected"]].get(rk, {}).get("sharpe", float("nan")), 2),
                  "ho", round(r.get("holdout", {}).get(r["selected"], {}).get(rk, {}).get("sharpe", float("nan")), 2),
                  r["secs"], "s", flush=True)
        except Exception as e:  # noqa: BLE001
            (OUT / "cands").mkdir(parents=True, exist_ok=True)
            (OUT / "cands" / f"{pid}.json").write_text(json.dumps({"pid": pid, "error": f"{type(e).__name__}: {e}",
                                                                   "trace": traceback.format_exc()[-2000:]}), encoding="utf-8")
            print(pid, "ERROR", e, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "run":
        run(a[1:] or [c.pid for c in U.ranked()])
    elif a and a[0] == "summary":
        from ai_trader.research.spreads3 import summary as SM

        SM.main(record="--record" in a)
    else:
        print(__doc__)
