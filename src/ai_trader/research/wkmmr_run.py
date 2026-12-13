"""WKMMR bar replay: rule R x filters x exits on the 97-book WKMM universe (block WKMMR; every result EXPLORATORY).

    uv run python -m ai_trader.research.wkmmr_run e2prices   -> data/research/wkmmr/e2_prices.parquet
    uv run python -m ai_trader.research.wkmmr_run select     -> sel1.parquet, sel2.parquet, selection.json (llm_in_sample only)
    uv run python -m ai_trader.research.wkmmr_run replay     -> rep.parquet, fills.parquet, paths.npz (all 37 weekends)

Research only: no orders, no keys, no account data; SPY symbols are refused (the WKMM universe excludes them).
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_hurst as wh
from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmr_news as wn
from ai_trader.research import wkmmr_sim as rs

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkmmr"
NY = ZoneInfo("America/New_York")
E2_CLASSES = ("asia_equity", "metal", "metal_token")
H_W = 240
OFF = None
FN_CANDS = [(g, a, j) for g in (0.5, 1.0, OFF) for a in (2.0, OFF) for j in (2.0, 3.0, OFF) if not (g is None and a is None and j is None)]
FM_CANDS = [(h, m, z) for h in (0.507, OFF) for m in (1.0, 2.0, OFF) for z in (0.5, OFF) if not (h is None and m is None and z is None)]
CELLS = ("F0", "FN", "FM", "FNM", "FNrev")
REV_GRI = 1.0
REV_Z = 3.0


def refuse_spy(syms) -> list[str]:
    out = [s for s in syms if "SPY" not in s.upper()]
    assert len(out) == len(list(syms)), "SPY symbols are refused"
    return out


def fn_name(c) -> str:
    g, a, j = c
    return "FN_g{}_a{}_j{}".format(*("off" if v is None else f"{v:g}" for v in (g, a, j)))


def fm_name(c) -> str:
    h, m, z = c
    return "FM_h{}_m{}_z{}".format(*("off" if v is None else f"{v:g}" for v in (h, m, z)))


# ---------------------------------------------------------------- context

class Ctx:
    def __init__(self) -> None:
        panel = pd.read_parquet(ws.OUT / "panel.parquet")
        panel["fri"] = pd.to_datetime(panel.fri).dt.date
        self.panel = ws.with_sd_sigma(panel)
        self.li = wr.lot_info()
        cal = json.loads((ws.OUT / "calib.json").read_text(encoding="utf-8"))
        self.syms = refuse_spy(cal["mm_universe"])
        assert self.syms == wr.mm_universe(self.panel)
        el = ws.eligible(self.panel)
        self.frs = sorted(el.fri.unique())
        self.el = el.set_index(["fri", "symbol"]).sort_index()
        self.allp = self.panel.set_index(["fri", "symbol"]).sort_index()
        f = OUT / "e2_prices.parquet"
        self.e2 = pd.read_parquet(f).set_index(["fri", "symbol"]).p_e2 if f.is_file() else None

    def book(self, fri: date):
        return wr.build_book(fri, self.syms, self.panel, self.li)


def flatten_time(fri: date, aclass: str, region: str) -> pd.Timestamp | None:
    """E2 flatten time = reopen + 30 min (metals / tokens: CME Sun 18:00 ET; KR Mon 00:00 UTC; HK / CN Mon 01:30 UTC)."""
    sun, mon = fri + timedelta(days=2), fri + timedelta(days=3)
    if aclass in ("metal", "metal_token"):
        return pd.Timestamp(datetime.combine(sun, time(18, 30), NY)).tz_convert("UTC")
    if aclass == "asia_equity":
        hh, mm = (0, 30) if region == "KR" else (2, 0)
        return pd.Timestamp(datetime(mon.year, mon.month, mon.day, hh, mm), tz="UTC")
    return None


def e2_prices(c: Ctx) -> pd.DataFrame:
    u = ws.universe().set_index("symbol")
    rows = []
    for s in c.syms:
        ac = u.aclass[s]
        if ac not in E2_CLASSES:
            continue
        b = ws.load_k1m(s)
        if not len(b):
            continue
        tc = (b.t.values.astype("datetime64[ns]").astype("int64"), b.c.values)
        reg = u.region[s] if isinstance(u.region[s], str) else ""
        for fri in c.frs:
            tf = flatten_time(fri, ac, reg)
            rows.append({"fri": fri, "symbol": s, "aclass": ac, "t_flat": tf, "p_e2": ws.price_at(tc, tf, 60)})
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "e2_prices.parquet", index=False)
    return df


# ---------------------------------------------------------------- filters

def weekend_inputs(c: Ctx, fri: date, bk) -> dict:
    T, N = bk.C.shape
    pr = c.el.loc[fri].reindex(bk.syms)
    r15 = np.full((T, N), np.nan)
    r15[15:] = np.log(bk.C[15:] / bk.C[:-15])
    mins = pr.min_ws.values[None, :] + np.arange(1, T + 1)[:, None]
    z = np.log(bk.C / bk.p_ref[None, :]) / (bk.sig[None, :] * np.sqrt(mins))
    dz = np.full((T, N), np.nan)
    dz[60:] = np.abs(z[60:]) - np.abs(z[:-60])
    H = wh.h_local(bk.C, H_W)
    p2 = np.full(N, np.nan)
    if c.e2 is not None:
        for j, s in enumerate(bk.syms):
            p2[j] = c.e2.get((fri, s), np.nan)
    def zx(sym, k):
        try:
            v = c.allp.loc[(fri, sym), f"z_{k}"]
            return float(v) if np.isfinite(v) else np.nan
        except KeyError:
            return np.nan
    zws_xc = [zx("XAUUSDT", "ws"), zx("CLUSDT", "ws")]
    zt1_xc = [zx("XAUUSDT", "t1"), zx("CLUSDT", "t1")]
    return {"T": T, "N": N, "r15": r15, "z": z, "dz": dz, "H": H, "zws": pr.z_ws.values.astype(float), "p_e2": p2,
            "gri_ws": wn.gri_max(fri, "ws"), "gri_t1": wn.gri_max(fri, "t1"),
            "asset_ws": np.array([wn.asset_score(s, fri, "ws") for s in bk.syms]),
            "asset_t1": np.array([wn.asset_score(s, fri, "t1") for s in bk.syms]),
            "zws_xc": zws_xc, "zt1_xc": zt1_xc, "t1_idx": bk.t1_idx}


def _ge(v, th) -> np.ndarray | bool:
    if th is None:
        return np.zeros_like(np.asarray(v, float), bool) if np.ndim(v) else False
    v = np.asarray(v, float)
    return np.where(np.isfinite(v), v, -np.inf) >= th


def fn_gates(inp: dict, cand) -> tuple[np.ndarray, np.ndarray, dict]:
    """FN: flag at ws -> skip (reduce-only from minute 0); first flag at t1 -> reduce-only from t1."""
    g, a, j = cand
    T, N = inp["T"], inp["N"]
    w_ws = bool(_ge(inp["gri_ws"], g))
    w_t1 = bool(_ge(inp["gri_t1"], g))
    s_ws = np.asarray(_ge(inp["asset_ws"], a)) | np.asarray(_ge(np.abs(inp["zws"]), j)) | w_ws
    s_t1 = (np.asarray(_ge(inp["asset_t1"], a)) | w_t1) & ~s_ws
    ro = np.zeros((T, N), bool)
    ro[:, s_ws] = True
    ro[inp["t1_idx"]:, s_t1] = True
    return ro, ro.copy(), {"skip_ws": float(s_ws.mean()), "ro_t1": float(s_t1.mean()), "weekend_flag": w_ws or w_t1}


def fm_gates(inp: dict, cand, sig: np.ndarray, p_ref: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    h, m, z = cand
    T, N = inp["T"], inp["N"]
    rb = np.zeros((T, N), bool)
    ra = np.zeros((T, N), bool)
    if h is not None:
        gh = _ge(inp["H"], h)
        rb |= gh
        ra |= gh
    if m is not None:
        s15 = sig[None, :] * np.sqrt(15.0)
        r = np.where(np.isfinite(inp["r15"]), inp["r15"], 0.0)
        ra |= r >= m * s15
        rb |= r <= -m * s15
    if z is not None:
        up = _ge(inp["dz"], z)
        above = C > p_ref[None, :]
        ra |= up & above
        rb |= up & ~above
    return rb, ra, {"ro_bid_share": float(rb.mean()), "ro_ask_share": float(ra.mean())}


def fnrev_gates(inp: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    T, N = inp["T"], inp["N"]
    ev_ws = bool(_ge(inp["gri_ws"], REV_GRI)) or any(np.isfinite(v) and abs(v) >= REV_Z for v in inp["zws_xc"])
    ev_t1 = bool(_ge(inp["gri_t1"], REV_GRI)) or any(np.isfinite(v) and abs(v) >= REV_Z for v in inp["zt1_xc"])
    ro = np.ones((T, N), bool)
    start = "ws" if ev_ws else ("t1" if ev_t1 else "none")
    if start == "ws":
        ro[:] = False
    elif start == "t1":
        ro[inp["t1_idx"]:] = False
    return ro, ro.copy(), {"event_start": start}


def cell_gates(inp: dict, bk, cell: str, fn=None, fm=None):
    if cell == "F0":
        return None, None, {}
    if cell == "FN":
        return fn_gates(inp, fn)
    if cell == "FM":
        return fm_gates(inp, fm, bk.sig, bk.p_ref, bk.C)
    if cell == "FNM":
        b1, a1, i1 = fn_gates(inp, fn)
        b2, a2, i2 = fm_gates(inp, fm, bk.sig, bk.p_ref, bk.C)
        return b1 | b2, a1 | a2, {**i1, **i2}
    if cell == "FNrev":
        return fnrev_gates(inp)
    raise ValueError(cell)


# ---------------------------------------------------------------- rows

def rows_of(fri, bk, r: dict, strat: str, cell: str, info: dict) -> list[dict]:
    out = []
    for j, s in enumerate(bk.syms):
        out.append({"fri": fri, "segment": ws.segment(fri), "strat": strat, "cell": cell, "symbol": s, "aclass": bk.aclass[j],
                    "net": float(r["net"][j]), "net_e2": float(r["net_e2"][j]), "e2_used": bool(r["e2_used"][j]),
                    "fees": float(r["fees"][j]), "exit_cost": float(r["exit_cost"][j]), "fills": float(r["fills"][j]),
                    "buys": float(r["buys"][j]), "sells": float(r["sells"][j]), "inv_final": float(r["inv_final"][j]),
                    "lot_usd": float(bk.lot[j] * bk.C[-1, j]), **{f"mk{h}": float(r["mk"][h][j]) for h in wr.MARK_H},
                    "w_dd": r["dd"], **{k: v for k, v in info.items() if isinstance(v, (int, float, str, bool))}})
    return out


def weekly(df: pd.DataFrame, col: str = "net") -> pd.Series:
    return df.groupby("fri")[col].mean().sort_index()


def score(df: pd.DataFrame, col: str = "net") -> float:
    return float(weekly(df, col).mean()) if len(df) else -np.inf


# ---------------------------------------------------------------- stages

def select() -> dict:
    c = Ctx()
    ins = [f for f in c.frs if f < ws.CUTOFF]
    rows1 = []
    books = {}
    for fri in ins:
        bk = c.book(fri)
        if bk is None:
            continue
        for cfg in rs.CONFIGS:
            r = rs.simulate(bk, cfg)
            rows1 += rows_of(fri, bk, r, cfg.name, "F0", {})
        books[fri] = True
    s1 = pd.DataFrame(rows1)
    s1.to_parquet(OUT / "sel1.parquet", index=False)
    sc1 = {cfg.name: score(s1[s1.strat == cfg.name]) for cfg in rs.CONFIGS}
    best = max(rs.CONFIGS, key=lambda g: (sc1[g.name], -rs.CONFIGS.index(g)))
    rows2 = []
    for fri in ins:
        bk = c.book(fri)
        if bk is None:
            continue
        inp = weekend_inputs(c, fri, bk)
        for cand in FN_CANDS:
            b, a, info = fn_gates(inp, cand)
            r = rs.simulate(bk, best, b, a)
            rows2 += rows_of(fri, bk, r, best.name, fn_name(cand), info)
        for cand in FM_CANDS:
            b, a, info = fm_gates(inp, cand, bk.sig, bk.p_ref, bk.C)
            r = rs.simulate(bk, best, b, a)
            rows2 += rows_of(fri, bk, r, best.name, fm_name(cand), info)
    s2 = pd.DataFrame(rows2)
    s2.to_parquet(OUT / "sel2.parquet", index=False)
    scn = {fn_name(k): score(s2[s2.cell == fn_name(k)]) for k in FN_CANDS}
    scm = {fm_name(k): score(s2[s2.cell == fm_name(k)]) for k in FM_CANDS}
    fn_best = max(FN_CANDS, key=lambda k: (scn[fn_name(k)], -FN_CANDS.index(k)))
    fm_best = max(FM_CANDS, key=lambda k: (scm[fm_name(k)], -FM_CANDS.index(k)))
    sel = {"R_star": {"D": best.D, "L": best.L, "m": best.m, "name": best.name}, "scores_stage1": sc1,
           "FN_star": list(fn_best), "FN_star_name": fn_name(fn_best), "scores_FN": scn,
           "FM_star": list(fm_best), "FM_star_name": fm_name(fm_best), "scores_FM": scm,
           "F0_score_for_reference": sc1[best.name], "insample_fridays": [str(f) for f in ins],
           "ts": pd.Timestamp.now("UTC").isoformat(timespec="seconds")}
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    return sel


def load_sel() -> tuple[rs.Cfg, tuple, tuple, dict]:
    sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    r = sel["R_star"]
    return rs.Cfg(float(r["D"]), int(r["L"]), int(r["m"])), tuple(sel["FN_star"]), tuple(sel["FM_star"]), sel


def replay(path_weeks: int = 4) -> dict:
    c = Ctx()
    best, fn, fm, sel = load_sel()
    rows, fl = [], []
    paths = {}
    for fri in c.frs:
        bk = c.book(fri)
        if bk is None:
            continue
        inp = weekend_inputs(c, fri, bk)
        for cfg in rs.CONFIGS:
            if cfg == best:
                continue
            r = rs.simulate(bk, cfg, p_e2=inp["p_e2"])
            rows += rows_of(fri, bk, r, cfg.name, "F0", {})
        for cell in CELLS:
            b, a, info = cell_gates(inp, bk, cell, fn, fm)
            r = rs.simulate(bk, best, b, a, p_e2=inp["p_e2"], keep_path=(cell == "F0"))
            info = dict(info)
            info["gri_ws"] = float(inp["gri_ws"]) if np.isfinite(inp["gri_ws"]) else np.nan
            rows += rows_of(fri, bk, r, best.name, cell, info)
            for (m_, j, side, px, mk1, mk5, mk15, mk60) in r["fill_log"]:
                fl.append({"fri": fri, "segment": ws.segment(fri), "cell": cell, "symbol": bk.syms[j], "aclass": bk.aclass[j],
                           "m": int(m_), "side": int(side), "px": float(px), "p_ref": float(bk.p_ref[j]),
                           "d_bp": float(np.log(px / bk.p_ref[j]) * 1e4), "mk1": mk1, "mk15": mk15, "mk60": mk60,
                           "H": float(inp["H"][m_ - 1, j]), "r15": float(inp["r15"][m_ - 1, j])})
            if cell == "F0":
                nz = np.nonzero(np.abs(r["path"]).sum(axis=0))[0]
                paths[str(fri)] = {"syms": [bk.syms[j] for j in nz], "path": r["path"][:, nz], "C": bk.C[:, nz],
                                   "S": r["S"][nz], "B": r["B"][nz], "p_ref": bk.p_ref[nz]}
    rep = pd.DataFrame(rows)
    rep.to_parquet(OUT / "rep.parquet", index=False)
    pd.DataFrame(fl).to_parquet(OUT / "fills.parquet", index=False)
    np.savez_compressed(OUT / "paths.npz", **{f"{k}|{kk}": np.asarray(v) for k, d in paths.items() for kk, v in d.items()})
    # stage 3 (fixed rule): forward candidate = best llm_in_sample cell of {F0, FN*, FM*, FNM, FNrev} x {E1, E2}
    ins = rep[(rep.segment == "llm_in_sample") & (rep.strat == best.name) & rep.cell.isin(CELLS)]
    sc = {}
    for cell in CELLS:
        for ex, col in (("E1", "net"), ("E2", "net_e2")):
            sc[f"{cell}|{ex}"] = score(ins[ins.cell == cell], col)
    order = [f"{cell}|{ex}" for cell in CELLS for ex in ("E1", "E2")]
    fwd = max(order, key=lambda k: (sc[k], -order.index(k)))
    sel["stage3_scores"] = sc
    sel["forward_candidate"] = fwd
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    return {"n_rows": len(rep), "forward_candidate": fwd}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["e2prices", "select", "replay"])
    a = ap.parse_args(argv)
    if a.cmd == "e2prices":
        df = e2_prices(Ctx())
        print(len(df), int(df.p_e2.isna().sum()), "missing")
    elif a.cmd == "select":
        print(json.dumps(select(), indent=1, default=str))
    else:
        print(json.dumps(replay(), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
