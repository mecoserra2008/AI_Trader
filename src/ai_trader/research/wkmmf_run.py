"""WKMMF runs (block WKMMF, registered 2026-12-12 16:26 UTC). Heavy steps; run under scripts/ops/governor.py.

    uv run python -m ai_trader.research.wkmmf_run vwap        -> data/research/wkmmf/vwap/<fri>.npz (weekend VWAP-to-date)
    uv run python -m ai_trader.research.wkmmf_run grid_select -> grid_ins.parquet, grid_sel.json   (llm_in_sample only)
    uv run python -m ai_trader.research.wkmmf_run grid_eval   -> grid_rep.parquet, grid_fills.parquet (frozen choices)
    uv run python -m ai_trader.research.wkmmf_run fills       -> fills_D.parquet, fills_B1.parquet (+ filters at decision)
    uv run python -m ai_trader.research.wkmmf_run gate_select -> gate_ins.parquet, gate_sel.json   (llm_in_sample only)
    uv run python -m ai_trader.research.wkmmf_run gate_eval   -> gate_rep.parquet, gate_fills.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_hurst as wh
from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmf_flow as wf
from ai_trader.research import wkmmf_sim as sim

OUT = wf.OUT
QS = (0.7, 0.8, 0.9)
H_W = 240
H_THETA = 0.507
TICK_FILTERS = ("vpin50_pct", "tfi15", "lam_rel", "tox_z")
ALL_FILTERS = ("bvc_vpin50_pct", "vr2", "volx")
WINSOR = ("lam_rel", "tox_z", "vr2", "volx")


def ctx() -> dict:
    panel = wf.load_panel()
    syms = wr.mm_universe(panel)
    cal = json.loads((ws.OUT / "calib.json").read_text(encoding="utf-8"))
    sel = json.loads((ws.OUT / "selection.json").read_text(encoding="utf-8"))
    p = ws.eligible(panel)
    frs = sorted(p.fri.unique())
    return {"panel": panel, "syms": syms, "cal": cal, "k": float(sel["k_star"]), "li": wr.lot_info(), "frs": frs,
            "ins": [f for f in frs if f < ws.CUTOFF]}


def book(c: dict, fri: date):
    return wr.build_book(fri, c["syms"], c["panel"], c["li"])


# ---------------------------------------------------------------- VWAP anchor data

def prep_vwap(c: dict) -> None:
    (OUT / "vwap").mkdir(parents=True, exist_ok=True)
    acc: dict = {}
    for sym in c["syms"]:
        bars = ws.load_k1m(sym)
        if not len(bars):
            continue
        for fri in c["frs"]:
            tt = ws.weekend_times(fri, "us_stock")
            idx = pd.date_range(tt["ws"], tt["te"] - pd.Timedelta(minutes=1), freq="1min")
            b = bars[(bars.t >= tt["ws"]) & (bars.t < tt["te"])].set_index("t")
            b = b[~b.index.duplicated()].reindex(idx)
            to = np.nan_to_num(b.to.values.astype(float))
            v = np.nan_to_num(b.v.values.astype(float))
            ct, cv = np.cumsum(to), np.cumsum(v)
            vw = np.where(cv > 0, ct / np.where(cv > 0, cv, 1), np.nan)
            acc.setdefault(fri, {})[sym] = vw
    for fri, d in acc.items():
        s = sorted(d)
        np.savez_compressed(OUT / "vwap" / f"{fri.isoformat()}.npz", syms=np.array(s), V=np.array([d[x] for x in s]).T)


def vwap_matrix(fri: date, bk) -> np.ndarray:
    f = OUT / "vwap" / f"{fri.isoformat()}.npz"
    T, N = bk.C.shape
    out = np.full((T, N), np.nan)
    if f.is_file():
        z = np.load(f)
        col = {str(x): j for j, x in enumerate(z["syms"])}
        for j, s in enumerate(bk.syms):
            if s in col:
                out[:, j] = z["V"][:T, col[s]]
    return np.where(np.isfinite(out), out, bk.C)       # no volume yet -> close


def simulate_grid_any(bk, g: sim.Grid, fri: date, **kw) -> dict:
    """simulate_grid with the VWAP anchor implemented as a 60-minute re-anchoring to the weekend VWAP-to-date."""
    if g.anchor != "vwap":
        return sim.simulate_grid(bk, g, **kw)
    vw = vwap_matrix(fri, bk)
    return _grid_vwap(bk, g, vw, **kw)


def _grid_vwap(bk, g: sim.Grid, vw: np.ndarray, gate_bid=None, gate_ask=None) -> dict:
    # same machine as simulate_grid; A = VWAP_t at t = 0, 60, 120, ... (no inventory adjustment: ladder centred on VWAP)
    T, N = bk.C.shape
    s = (np.full(N, g.size / 1e4) if g.spacing == "bp" else g.size * bk.sig).astype(float)
    x = np.zeros(N)
    cash, fees = np.zeros(N), np.zeros(N)
    eq_path = np.zeros(T)
    fills: list[tuple] = []
    n_rec, rec_cost = np.zeros(N), np.zeros(N)
    K = 2 * wr.MAX_LOTS
    ks = np.arange(1, K + 1)[:, None]
    A = vw[0].copy()
    for t in range(T - 1):
        c = bk.C[t]
        if t % sim.ROLL_MIN == 0:
            A = vw[t].copy()
        if g.risk == "recentre":
            brk = ((x >= wr.MAX_LOTS) & (c <= sim._level(A, s, -(x + 1), g.shape))) | \
                  ((x <= -wr.MAX_LOTS) & (c >= sim._level(A, s, -(x - 1), g.shape)))
            for j in np.nonzero(brk)[0]:
                px = c[j] * (1 - np.sign(x[j]) * (bk.half_spread[j] + bk.taker[j]))
                rec_cost[j] += abs(x[j]) * bk.lot[j] * c[j] * (bk.half_spread[j] + bk.taker[j])
                cash[j] += x[j] * bk.lot[j] * px
                n_rec[j] += 1
                x[j] = 0.0
        bid_raw = np.floor(sim._level(A, s, -(x + ks), g.shape) / bk.tick) * bk.tick
        ask_raw = np.ceil(sim._level(A, s, -(x - ks), g.shape) / bk.tick) * bk.tick
        bid = np.minimum(bid_raw, c - bk.tick)
        ask = np.maximum(ask_raw, c + bk.tick)
        bid_ok = ((ks == 1) | (bid_raw < c - bk.tick)) & (x + ks <= wr.MAX_LOTS) & (bid > 0)
        ask_ok = ((ks == 1) | (ask_raw > c + bk.tick)) & (x - ks >= -wr.MAX_LOTS)
        gross = float(np.sum(np.abs(x) * bk.lot * c))
        room = np.floor(np.maximum(wr.GROSS_CAP - gross, 0.0) / (bk.lot * c))
        bid_ok &= (x + ks <= 0) | (ks - np.maximum(-x, 0) <= room)
        ask_ok &= (x - ks >= 0) | (ks - np.maximum(x, 0) <= room)
        if gate_bid is not None:
            bid_ok &= ~gate_bid[t] | (x + ks <= 0)
        if gate_ask is not None:
            ask_ok &= ~gate_ask[t] | (x - ks >= 0)
        thr = bk.tick * (1 - 1e-6)
        fb = np.cumprod(bid_ok & (bk.L[t + 1] <= bid - thr), axis=0).astype(bool)
        fa = np.cumprod(ask_ok & (bk.H[t + 1] >= ask + thr), axis=0).astype(bool)
        nb, na = fb.sum(0), fa.sum(0)
        for j in np.nonzero(nb)[0]:
            for k in range(nb[j]):
                cash[j] -= bid[k, j] * bk.lot[j]
                fees[j] += bid[k, j] * bk.lot[j] * bk.maker[j]
                fills.append((t + 1, j, 1, bid[k, j]))
        for j in np.nonzero(na)[0]:
            for k in range(na[j]):
                cash[j] += ask[k, j] * bk.lot[j]
                fees[j] += ask[k, j] * bk.lot[j] * bk.maker[j]
                fills.append((t + 1, j, -1, ask[k, j]))
        x = x + nb - na
        eq_path[t + 1] = float(np.sum(cash - fees + x * bk.lot * bk.C[t + 1]))
    return sim._result(bk, x, cash, fees, eq_path, fills, {"n_recentre": n_rec, "recentre_cost": rec_cost})


def all_grids() -> list[sim.Grid]:
    base = sim.grid_forms()
    out = list(base)
    for g in base:
        if g.anchor == "pref":
            out.append(replace(g, name=g.name.replace("_pref_", "_vwap_"), anchor="vwap"))
    return out


def form_key(g: sim.Grid) -> str:
    return f"{g.shape}|{g.spacing}|{g.anchor}|{g.risk}"


# ---------------------------------------------------------------- (A) grids

def grid_select(c: dict) -> dict:
    grids = all_grids()
    rows = []
    for fri in c["ins"]:
        bk = book(c, fri)
        if bk is None:
            continue
        t0 = time.time()
        for g in grids:
            r = simulate_grid_any(bk, g, fri)
            for row in sim.rows_from(bk, r, fri, ws.segment(fri), g.name):
                row.update({"form": form_key(g), "size": g.size})
                rows.append(row)
        print(fri, len(bk.syms), f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "grid_ins.parquet", index=False)
    sc = df.groupby("strat").net.mean().sort_values(ascending=False)
    best_form = df.groupby(["form", "strat"]).net.mean().reset_index().sort_values("net", ascending=False).groupby("form").head(1)
    sel = {"G_star": sc.index[0], "G_star_score": float(sc.iloc[0]), "n_configs": int(len(sc)),
           "scores": sc.to_dict(), "form_best": dict(zip(best_form.form, best_form.strat, strict=True))}
    (OUT / "grid_sel.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    return sel


def grid_eval(c: dict) -> None:
    sel = json.loads((OUT / "grid_sel.json").read_text(encoding="utf-8"))
    byname = {g.name: g for g in all_grids()}
    names = sorted(set(sel["form_best"].values()) | {sel["G_star"]})
    rows, fl = [], []
    for fri in c["frs"]:
        bk = book(c, fri)
        if bk is None:
            continue
        for nm in names:
            g = byname[nm]
            r = simulate_grid_any(bk, g, fri)
            for row in sim.rows_from(bk, r, fri, ws.segment(fri), nm):
                row.update({"form": form_key(g), "size": g.size, "G_star": nm == sel["G_star"]})
                rows.append(row)
            if nm == sel["G_star"]:
                fl.append(sim.fills_frame(bk, r, fri, "G*"))
        print(fri, flush=True)
    pd.DataFrame(rows).to_parquet(OUT / "grid_rep.parquet", index=False)
    pd.concat(fl, ignore_index=True).to_parquet(OUT / "grid_fills.parquet", index=False)


# ---------------------------------------------------------------- filters on the book grid

def imc_filters(bk) -> dict[str, np.ndarray]:
    """vr2 (trailing 60 1 m returns, overlapping 2 m sums) and volx (EWMA sigma 0.94 / sigma_W), [T, N]."""
    C = bk.C
    T, N = C.shape
    r = np.vstack([np.full((1, N), np.nan), np.diff(np.log(C), axis=0)])       # r[t] ends at the close of t
    r0 = np.nan_to_num(r)
    r2 = r0 + np.vstack([np.zeros((1, N)), r0[:-1]])
    s1 = pd.DataFrame(r0**2).rolling(60, min_periods=60).mean().values
    s2 = pd.DataFrame(r2**2).rolling(59, min_periods=59).mean().values
    with np.errstate(divide="ignore", invalid="ignore"):
        vr2 = np.where(s1 > 0, s2 / (2 * s1), np.nan)
    vr2[:61] = np.nan
    var = np.zeros((T, N))
    v = bk.sig**2
    for t in range(T):
        if t > 0:
            v = 0.94 * v + 0.06 * r0[t] ** 2
        var[t] = v
    volx = np.sqrt(var) / bk.sig
    return {"vr2": vr2, "volx": volx}


def filter_mats(fri: date, bk) -> dict[str, np.ndarray]:
    T, N = bk.C.shape
    fl = wf.load_flow(fri, "flow")
    bv = wf.load_flow(fri, "bvc")
    m = {k: wf.matrix(fl, k, bk.syms, T) for k in ("vpin50_pct", "vpin50", "vpin10", "tfi15", "tfi60", "lam_rel", "tox_z", "big60")}
    m["bvc_vpin50_pct"] = wf.matrix(bv, "bvc_vpin50_pct", bk.syms, T)
    m["bvc_tfi15"] = wf.matrix(bv, "bvc_tfi15", bk.syms, T)
    m.update(imc_filters(bk))
    m["H"] = wh.h_local(bk.C, H_W)
    m["tick"] = np.isfinite(m["tfi15"]).any(axis=0)                            # [N] symbol has ticks this weekend
    return m


def d_strat(c: dict, bk):
    return wr.strat_set(c["cal"], c["k"], bk.aclass)["D"]


def attach(ff: pd.DataFrame, mats: dict) -> pd.DataFrame:
    if not len(ff):
        return ff
    t = ff.m.values - 1
    j = ff.j.values
    for k, M in mats.items():
        if k == "tick":
            ff["tick"] = M[j]
            continue
        ff[k] = M[t, j]
    ff["adv_tfi15"] = -ff.side * ff.tfi15
    ff["adv_bvc_tfi15"] = -ff.side * ff.bvc_tfi15
    return ff


def fills(c: dict) -> None:
    outD, outB = [], []
    for fri in c["frs"]:
        bk = book(c, fri)
        if bk is None:
            continue
        mats = filter_mats(fri, bk)
        st = d_strat(c, bk)
        rD = sim.simulate_mm(bk, st.k_bid, st.k_ask)
        rB = sim.simulate_mm(bk, c["k"], c["k"])
        fD = attach(sim.fills_frame(bk, rD, fri, "D"), mats)
        fB = attach(sim.fills_frame(bk, rB, fri, "B1"), mats)
        fD["segment"] = fB["segment"] = ws.segment(fri)
        outD.append(fD)
        outB.append(fB)
        print(fri, len(fD), len(fB), flush=True)
    pd.concat(outD, ignore_index=True).to_parquet(OUT / "fills_D.parquet", index=False)
    pd.concat(outB, ignore_index=True).to_parquet(OUT / "fills_B1.parquet", index=False)


# ---------------------------------------------------------------- (B) gates

def thresholds(c: dict) -> dict[str, dict[float, float]]:
    """Pooled llm_in_sample quantiles of each filter over D's W_q minutes (|tfi15| for the TFI gate)."""
    acc: dict[str, list] = {k: [] for k in (*TICK_FILTERS, *ALL_FILTERS)}
    for fri in c["ins"]:
        bk = book(c, fri)
        if bk is None:
            continue
        m = filter_mats(fri, bk)
        for k in acc:
            v = np.abs(m[k]) if k == "tfi15" else m[k]
            if k in TICK_FILTERS:
                v = v[:, m["tick"]]
            v = v[np.isfinite(v)]
            acc[k].append(v[::5])                                              # thin for memory
    out = {}
    for k, vs in acc.items():
        v = np.concatenate(vs) if vs else np.zeros(0)
        out[k] = {q: float(np.quantile(v, q)) if len(v) else np.nan for q in QS}
    return out


def gates_for(k: str, theta: float, m: dict) -> tuple[np.ndarray, np.ndarray]:
    if k == "tfi15":
        v = m["tfi15"]
        ga = np.nan_to_num(v, nan=0.0) >= theta
        gb = np.nan_to_num(v, nan=0.0) <= -theta
    else:
        v = m[k]
        ga = gb = np.where(np.isfinite(v), v, -np.inf) >= theta
    if k in TICK_FILTERS:
        ga = ga & m["tick"][None, :]
        gb = gb & m["tick"][None, :]
    return gb, ga


def hurst_gate(m: dict) -> np.ndarray:
    return np.where(np.isfinite(m["H"]), m["H"], -np.inf) >= H_THETA


def run_gates(c: dict, frs: list[date], plan: list[tuple[str, str, float | None, float]], keep_fills: bool = False):
    """plan: (name, filter or '', q or None, theta); filter 'DH' = Hurst only; 'DH+<f>' = Hurst OR flow gate."""
    rows, fl = [], []
    for fri in frs:
        bk = book(c, fri)
        if bk is None:
            continue
        m = filter_mats(fri, bk)
        st = d_strat(c, bk)
        tick = m["tick"]
        for name, filt, q, theta in plan:
            if filt == "D":
                gb = ga = None
            elif filt == "DH":
                gb = ga = hurst_gate(m)
            elif filt.startswith("DH+"):
                fb, fa = gates_for(filt[3:], theta, m)
                h = hurst_gate(m)
                gb, ga = fb | h, fa | h
            else:
                gb, ga = gates_for(filt, theta, m)
            r = sim.simulate_mm(bk, st.k_bid, st.k_ask, gate_bid=gb, gate_ask=ga)
            on = float(np.mean(gb | ga)) if gb is not None else 0.0
            for j, row in enumerate(sim.rows_from(bk, r, fri, ws.segment(fri), name)):
                row.update({"filter": filt, "q": q, "theta": theta, "tick": bool(tick[j]), "gate_on": on})
                rows.append(row)
            if keep_fills:
                ff = sim.fills_frame(bk, r, fri, name)
                if len(ff):
                    ff["tick"] = tick[ff.j.values]
                    fl.append(ff[["fri", "strat", "symbol", "aclass", "side", "m", "mk15", "tick"]])
        print(fri, flush=True)
    return pd.DataFrame(rows), (pd.concat(fl, ignore_index=True) if fl else pd.DataFrame())


def gate_score(df: pd.DataFrame, name: str, filt: str) -> float:
    r = df[df.strat == name]
    if filt in TICK_FILTERS or filt.startswith("DH+"):
        r = r[r.tick]
    return float(r.net.mean())


def gate_select(c: dict) -> dict:
    th = thresholds(c)
    plan = [("D", "D", None, np.nan), ("DH", "DH", None, H_THETA)]
    for k in (*TICK_FILTERS, *ALL_FILTERS):
        for q in QS:
            plan.append((f"D_{k}_{q}", k, q, th[k][q]))
    df, _ = run_gates(c, c["ins"], plan)
    sel = {"thresholds": th, "scores": {}, "chosen": {}}
    for k in (*TICK_FILTERS, *ALL_FILTERS):
        sc = {q: gate_score(df, f"D_{k}_{q}", k) for q in QS}
        base = gate_score(df, "D", k)
        qb = max(sc, key=sc.get)
        sel["scores"][k] = {"D": base, **{str(q): v for q, v in sc.items()}}
        sel["chosen"][k] = {"q": qb, "theta": th[k][qb]}
    # H-WKMMF-20: DH + flow gate, increment over DH on tick symbols (in-sample)
    plan2 = [("DH", "DH", None, H_THETA)] + [(f"DH+{k}", f"DH+{k}", sel["chosen"][k]["q"], sel["chosen"][k]["theta"]) for k in TICK_FILTERS]
    df2, _ = run_gates(c, c["ins"], plan2)
    inc = {k: gate_score(df2, f"DH+{k}", f"DH+{k}") - float(df2[(df2.strat == "DH") & df2.tick].net.mean()) for k in TICK_FILTERS}
    sel["dh_increment"] = inc
    sel["dh_flow"] = max(inc, key=inc.get)
    pd.concat([df, df2[df2.strat != "DH"]], ignore_index=True).to_parquet(OUT / "gate_ins.parquet", index=False)
    (OUT / "gate_sel.json").write_text(json.dumps(sel, indent=1, default=float), encoding="utf-8")
    return sel


def gate_eval(c: dict) -> None:
    sel = json.loads((OUT / "gate_sel.json").read_text(encoding="utf-8"))
    plan = [("D", "D", None, np.nan), ("DH", "DH", None, H_THETA)]
    for k in (*TICK_FILTERS, *ALL_FILTERS):
        ch = sel["chosen"][k]
        plan.append((f"D_{k}", k, ch["q"], ch["theta"]))
    k = sel["dh_flow"]
    plan.append((f"DH+{k}", f"DH+{k}", sel["chosen"][k]["q"], sel["chosen"][k]["theta"]))
    df, fl = run_gates(c, c["frs"], plan, keep_fills=True)
    df.to_parquet(OUT / "gate_rep.parquet", index=False)
    fl.to_parquet(OUT / "gate_fills.parquet", index=False)


# ---------------------------------------------------------------- (C) combined candidate (block WKMMF_C)

def combo_plan(sel_gate: dict) -> list[tuple[str, str, float]]:
    """Candidate gates for G*: none, the WKMM Hurst gate, each (B) gate at its frozen theta, Hurst OR each flow gate."""
    plan = [("none", "", np.nan), ("DH", "DH", H_THETA)]
    for k in (*TICK_FILTERS, *ALL_FILTERS):
        plan.append((k, k, sel_gate["chosen"][k]["theta"]))
        plan.append((f"DH+{k}", f"DH+{k}", sel_gate["chosen"][k]["theta"]))
    return plan


def _gate_arrays(filt: str, theta: float, m: dict):
    if filt == "":
        return None, None
    if filt == "DH":
        h = hurst_gate(m)
        return h, h
    if filt.startswith("DH+"):
        fb, fa = gates_for(filt[3:], theta, m)
        h = hurst_gate(m)
        return fb | h, fa | h
    return gates_for(filt, theta, m)


def run_combo(c: dict, frs: list[date], g: sim.Grid, plan, keep_fills: bool = False):
    rows, fl = [], []
    for fri in frs:
        bk = book(c, fri)
        if bk is None:
            continue
        m = filter_mats(fri, bk)
        for name, filt, theta in plan:
            gb, ga = _gate_arrays(filt, theta, m)
            r = simulate_grid_any(bk, g, fri, gate_bid=gb, gate_ask=ga)
            for j, row in enumerate(sim.rows_from(bk, r, fri, ws.segment(fri), f"C[{name}]")):
                row.update({"gate": name, "tick": bool(m["tick"][j])})
                rows.append(row)
            if keep_fills:
                ff = sim.fills_frame(bk, r, fri, f"C[{name}]")
                if len(ff):
                    fl.append(ff[["fri", "strat", "symbol", "aclass", "side", "m", "mk15"]])
        print(fri, flush=True)
    return pd.DataFrame(rows), (pd.concat(fl, ignore_index=True) if fl else pd.DataFrame())


def combo_select(c: dict) -> dict:
    gsel = json.loads((OUT / "grid_sel.json").read_text(encoding="utf-8"))
    tsel = json.loads((OUT / "gate_sel.json").read_text(encoding="utf-8"))
    g = {x.name: x for x in all_grids()}[gsel["G_star"]]
    df, _ = run_combo(c, c["ins"], g, combo_plan(tsel))
    df.to_parquet(OUT / "combo_ins.parquet", index=False)
    sc = df.groupby("gate").net.mean().sort_values(ascending=False)
    out = {"G_star": g.name, "scores": sc.to_dict(), "chosen": sc.index[0]}
    (OUT / "combo_sel.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def combo_eval(c: dict) -> None:
    gsel = json.loads((OUT / "grid_sel.json").read_text(encoding="utf-8"))
    tsel = json.loads((OUT / "gate_sel.json").read_text(encoding="utf-8"))
    csel = json.loads((OUT / "combo_sel.json").read_text(encoding="utf-8"))
    g = {x.name: x for x in all_grids()}[gsel["G_star"]]
    plan = [x for x in combo_plan(tsel) if x[0] in ("none", csel["chosen"])]
    df, fl = run_combo(c, c["frs"], g, plan, keep_fills=True)
    df.to_parquet(OUT / "combo_rep.parquet", index=False)
    fl.to_parquet(OUT / "combo_fills.parquet", index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["vwap", "grid_select", "grid_eval", "fills", "gate_select", "gate_eval", "combo_select", "combo_eval"])
    a = ap.parse_args(argv)
    c = ctx()
    if a.cmd == "vwap":
        prep_vwap(c)
    elif a.cmd == "grid_select":
        print(json.dumps({k: v for k, v in grid_select(c).items() if k != "scores"}, indent=1))
    elif a.cmd == "grid_eval":
        grid_eval(c)
    elif a.cmd == "fills":
        fills(c)
    elif a.cmd == "gate_select":
        print(json.dumps(gate_select(c), indent=1, default=float))
    elif a.cmd == "gate_eval":
        gate_eval(c)
    elif a.cmd == "combo_select":
        print(json.dumps(combo_select(c), indent=1))
    elif a.cmd == "combo_eval":
        combo_eval(c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
