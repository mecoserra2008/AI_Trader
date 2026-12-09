"""SPRGB study: stationarity table (s vs ds) for every pair / construction / segment, then the band harness.

    python -m ai_trader.research.sprgb.study run    -> data/research/sprgb/{stationarity,bands,summary}.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research import econ_gate as G
from ai_trader.research.pairs import data as PD
from ai_trader.research.spreads2 import core as S2
from ai_trader.research.sprgb import core as C

OUT = S2.ROOT / "data" / "research" / "sprgb"


def _segs_hourly(idx: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    t = idx.tz_convert(None)
    out = {"full": np.ones(len(idx), bool)}
    if (t < C.CUT).sum() >= 200:
        out["llm_in_sample"] = t < C.CUT
    if (t >= C.CUT).sum() >= 200:
        out["clean_holdout"] = t >= C.CUT
    return out


def _both(x: np.ndarray, q: int, za: bool = True) -> dict:
    x = np.asarray(x, float)
    return {"s": C.battery(x, q, za), "ds": C.battery(np.diff(x[np.isfinite(x)]), q, za)}


def stationarity_bybit(reuse: dict | None = None) -> tuple[dict, dict]:
    res, panels = {}, {}
    for ps in S2.PAIRS:
        t0 = time.time()
        try:
            p5 = S2.build(ps)
        except FileNotFoundError as e:
            res[ps.pid] = {"error": f"missing {e}"}
            continue
        h, _ = C.hourly(p5)
        del p5
        panels[ps.pid] = h
        if reuse and ps.pid in reuse:
            res[ps.pid] = reuse[ps.pid]
            continue
        r = {"construction": "bybit perps, hourly close" + (" (SPREADS2 deviation d)" if ps.kind != "log" else ""),
             "kind": ps.kind, "bars": len(h.d), "start": str(h.idx[0]), "end": str(h.idx[-1])}
        for sg, m in _segs_hourly(h.idx).items():
            r[sg] = _both(h.d[m], 24)
        r["rolling_30d"] = C.rolling_share(h.d, 720, 168)
        res[ps.pid] = r
        print(ps.pid, f"{time.time() - t0:.0f}s", r["full"]["s"].get("verdict"), flush=True)
    return res, panels


def stationarity_cash(w: dict) -> dict:
    res = {"diag": w["diag"]}
    cut16 = pd.Timestamp("2016-01-01")
    for nm, x, q in (("raw_log", w["raw"], 5), ("adj_log", w["adj"], 5), ("raw_usd", w["usd"], 5),
                     ("same_month_log", w["same_s"], 3), ("same_month_usd", w["same_usd"], 3)):
        ix = x.index.to_timestamp() if isinstance(x.index, pd.PeriodIndex) else pd.DatetimeIndex(x.index)
        v = x.to_numpy(float)
        r = {"n": len(v), "start": str(ix[0].date()), "end": str(ix[-1].date())}
        for sg, m in (("llm_in_sample", ix < C.CUT), ("is_post2016", (ix >= cut16) & (ix < C.CUT)),
                      ("is_2007_2015", ix < cut16), ("clean_holdout", ix >= C.CUT)):
            if m.sum() >= 40:
                r[sg] = _both(v[m], q)
            else:
                r[sg] = {"n": int(m.sum()), "note": "too few observations"}
        if "same" not in nm:
            r["rolling_2y"] = C.rolling_share(v[ix < C.CUT], 504, 63)
        res[nm] = r
    return res


def _qualifies(st: dict) -> bool:
    s = st.get("s", {})
    return s.get("verdict") == "stationary" or bool(s.get("hl", {}).get("bounded"))


def bands_bybit(panels: dict, st: dict) -> dict:
    out = {}
    for pid, h in panels.items():
        t0 = time.time()
        fam = S2.FAMILY[h.ps.family]
        stops = tuple(max(1, T // 12) for T in fam["stops"])
        s = h.d
        anc = C.anchors(s, fam["hl"] / 12)
        g, fits = C.garch_width(s, 250, 250)
        widths = {"G": g, "R": C.rolling_sd(s, 120)}
        nd = int(h.day[-1]) + 1
        dd = pd.DatetimeIndex(h.idx[0].normalize() + pd.to_timedelta(np.arange(nd), "D")).tz_convert(None)
        pre = dd < C.CUT
        hist = pre if pre.sum() >= 120 else None
        levels = dict(h.costs["levels"])
        r = C.harness(h, s, widths, anc, stops, levels, 365, hist)
        r["qualifies"] = _qualifies(st[pid]["full"])
        r["segment"] = "llm_in_sample folds + clean_holdout" if hist is not None else "exploratory folds (all history)"
        r["stops_h"] = stops
        r["garch_fits"] = len(fits)
        out[pid] = r
        print("bands", pid, f"{time.time() - t0:.0f}s", flush=True)
    return out


def bands_cash(w: dict, signal: str = "adj") -> dict:
    """Registered: signal on the roll-adjusted level (c). Exploratory (signal="raw"): signal on the raw front level (b),
    P&L still on the roll-adjusted leg returns (what a futures holder earns)."""
    s = w[signal]
    p = C.cash_panel(w["rbz_adj"], w["rcl_adj"], s)
    v = s.to_numpy(float)
    anc = C.anchors(v, 20)
    g, fits = C.garch_width(v, 63, 500)
    widths = {"G": g, "R": C.rolling_sd(v, 20)}
    levels = dict(C.FUT_LEVELS)
    bc = S2.level_costs(S2.leg_costs("BZUSDT"), S2.leg_costs("CLUSDT"), "a")
    levels["BYBIT_MT"] = bc["MT"]
    levels["BYBIT_TT"] = bc["TT"]
    hist = (s.index < C.CUT)
    r = C.harness(p, v, widths, anc, (5, 10, 20), levels, 252, np.asarray(hist))
    r["garch_fits"] = len(fits)
    r["levels"] = {k: list(x) for k, x in levels.items()}
    r["dates_hist"] = [str(d.date()) for d in s.index[hist]]
    return r


def wilcoxon(diffs: list[float]) -> dict:
    from scipy.stats import wilcoxon as W

    d = np.array([x for x in diffs if np.isfinite(x)])
    if len(d) < 3 or np.all(d == 0):
        return {"n": int(len(d)), "median": float(np.median(d)) if len(d) else float("nan"), "p": float("nan")}
    return {"n": int(len(d)), "median": float(np.median(d)), "p": float(W(d, alternative="greater").pvalue)}


def run(reuse: bool = False) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    w = C.cash_wti_brent(PD.yahoo("BZ=F"), PD.yahoo("CL=F"))
    st_cash = stationarity_cash(w)
    (OUT / "stationarity_cash.json").write_text(json.dumps(G._clean(st_cash), indent=1, default=str))
    print("cash stationarity done", flush=True)
    f = OUT / "stationarity_bybit.json"
    st_by, panels = stationarity_bybit(json.loads(f.read_text()) if reuse and f.is_file() else None)
    (OUT / "stationarity_bybit.json").write_text(json.dumps(G._clean(st_by), indent=1, default=str))
    bc = bands_cash(w)
    bb = bands_bybit(panels, st_by)
    # gate on the cash K-fold OOS stream of the best variant at MT (H-SG-3)
    best = max(("UG", "CG"), key=lambda k: bc[k]["MT"]["median_sharpe"])
    spec = G.GateSpec(name="SPRGB_cash_" + best, horizon=1, mechanism="export arbitrage bounds Brent-WTI; band trader warehouses",
                      expected_sign=1, family="SPRGB", hypothesis="H-SG-3", n_trials=36, n_boot=499, n_placebo=299)
    stream = np.array(bc[best]["MT"]["stream"], float)
    if np.nanstd(stream) == 0:  # no trades: the band never triggered
        card = {"verdict": "fail", "checks": {"data": "fail"}, "reason": "no trades (constant stream)"}
    else:
        card = G.strategy_gate(stream, spec, dates=bc["dates_hist"], variants=np.array(bc[best]["MT"]["variants"]), periods=252)
    (OUT / "cards").mkdir(exist_ok=True)
    G.write_card(card, OUT / "cards" / f"cash_{best}_MT.json")
    # H-SG-1 / H-SG-2 over qualifying pairs (cash adj counts as one pair)
    q = {pid: r for pid, r in bb.items() if r["qualifies"]}
    q["CASH_ADJ"] = bc
    g_r = [q[k][f"{a}G"]["MT"]["median_sharpe"] - q[k][f"{a}R"]["MT"]["median_sharpe"] for k in q for a in "UC"]
    c_u = [q[k][f"C{wd}"]["MT"]["median_sharpe"] - q[k][f"U{wd}"]["MT"]["median_sharpe"] for k in q for wd in "GR"]
    summ = {"qualifying": sorted(q), "H-SG-1": wilcoxon(g_r), "H-SG-2": wilcoxon(c_u), "cash_best": best,
            "cash_gate": {"verdict": card.get("verdict"), "checks": card.get("checks"),
                          "sharpe": card.get("inference", {}).get("sharpe_ann"), "p": card.get("inference", {}).get("p_inference"),
                          "pbo": card.get("multiple_testing", {}).get("pbo", {}).get("pbo"),
                          "dsr": card.get("multiple_testing", {}).get("dsr", {}).get("dsr")}}
    for r in (bc, *bb.values()):
        for k in ("UG", "UR", "CG", "CR"):
            r[k]["MT"].pop("stream", None)
            r[k]["MT"].pop("variants", None)
    bc.pop("dates_hist", None)
    (OUT / "bands.json").write_text(json.dumps(G._clean({"cash_adj": bc, "bybit": bb}), indent=1, default=str))
    (OUT / "summary.json").write_text(json.dumps(G._clean(summ), indent=1, default=str))
    print(json.dumps(G._clean(summ), indent=1, default=str))
    return summ


if __name__ == "__main__":
    a = sys.argv[1:] or ["run"]
    if a[0] == "run":
        run(reuse="--reuse" in a)
    elif a[0] == "rawsig":  # exploratory, not registered
        r = bands_cash(C.cash_wti_brent(PD.yahoo("BZ=F"), PD.yahoo("CL=F")), "raw")
        for k in ("UG", "UR", "CG", "CR"):
            r[k]["MT"].pop("stream", None)
            r[k]["MT"].pop("variants", None)
        r.pop("dates_hist", None)
        (OUT / "bands_cash_rawsig.json").write_text(json.dumps(G._clean(r), indent=1, default=str))
