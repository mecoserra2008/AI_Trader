"""TRENDHS panel: the official V11 sleeve (trendsr Cfg(sleeves=('trend',)), 46 markets, 'cal' rolls, base costs) run with
v11u.fastv11 (precompute + simulate with keep_inst on the all-ones universe), from TRENDSR's frozen raw cache or, for the
later read and the premise's feed check, from the forward producer's merged cache (trendsr/forward/raw first, the frozen
cache otherwise, exactly as trendsr.forward._use_forward_raw). Read-only on every input."""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd


def inputs(source: str = "frozen"):
    """(frames, meta, fx, rf) as trendsr.forward.book / ideation13.v11param.setup build them."""
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import forward as FW
    from ai_trader.research.trendsr import run as R

    orig = D.raw_path
    if source == "forward":
        def raw_path(tk: str):
            p = FW.FRAW / D._fname(tk)
            return p if p.exists() else orig(tk)

        D.raw_path = raw_path
    try:
        fr, meta0 = R.futures_frames("cal", "FS")
        meta = R.set_costs(meta0, "base")
        fx, rf = R.fx_dict(), D.irx()
    finally:
        D.raw_path = orig
    return fr, meta, fx, rf


def raw_manifest(source: str = "frozen") -> dict:
    """sha256 of every raw file the panel reads (futures, proxies, FX, ^IRX), keyed by ticker."""
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import forward as FW

    from . import common as C

    tks = sorted({v[0] for v in D.UNIVERSE.values() if v[0] and v[2] in "FS"} | {"^IRX", "ES=F"} |
                 {D.UNIVERSE[c][0] for c in ("6E", "6B", "6A", "6C", "6J")})
    out = {}
    for tk in tks:
        p = None
        if source == "forward":
            q = FW.FRAW / D._fname(tk)
            p = q if q.exists() else None
        p = p or D.raw_path(tk)
        out[tk] = {"path": p.relative_to(C.ROOT).as_posix(), "sha256": C.sha_file(p)} if p else None
    return out


def official(source: str = "frozen") -> dict:
    """Official V11 with per-market contributions. Returns dates, names, classes, inst (T, K NAV fractions; zero before t0),
    net (book), N, has_bar, ret, SIGNAL, tradable, t0."""
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.v11u import fastv11 as F

    fr, meta, fx, rf = inputs(source)
    pre = F.precompute(fr, meta, fx, rf, E.Cfg(sleeves=("trend",)))
    T, K = pre.M.shape
    Cm = np.ones((T, K), np.int32)
    S = F.signals(pre, Cm)
    sim = F.simulate(pre, Cm, SIGNAL=S, keep_inst=True)
    inst = sim["inst"].reindex(pre.dates).fillna(0.0).to_numpy()
    net = sim["net"]
    out = {"dates": pre.dates, "names": list(pre.names), "cls": [str(c) for c in pre.cls], "inst": inst, "net": net, "N": sim["N"],
           "has_bar": pre.has_bar, "ret": pre.ret, "signal": S, "tradable": pre.tradable, "t0": sim["t0"], "frames_last":
           {n: str(fr[n].index.max().date()) for n in fr}}
    del pre, fr
    gc.collect()
    return out


def tables(P: dict, windows: dict, outcome: bool = True) -> dict:
    """common.table for each named window {name: (lo, hi)} (outcome=False: counts and controls only)."""
    from . import common as C

    return {w: C.table(P["dates"], P["names"], P["inst"], P["N"], P["has_bar"], P["ret"], P["signal"], P["tradable"], lo, hi, outcome)
            for w, (lo, hi) in windows.items()}


def v0_inst() -> tuple[pd.DatetimeIndex, list, np.ndarray, np.ndarray]:
    """TRENDSR's stored V0 (the authors' full book) per-instrument net USD P&L / previous NAV, and positions."""
    from . import common as C

    base = C.ROOT / "data" / "research" / "trendsr"
    ip = pd.read_parquet(base / "inst_net_V0.parquet")
    nav = pd.read_parquet(base / "nav_V0.parquet")["nav"]
    Nn = pd.read_parquet(base / "inst_N_V0.parquet").reindex(index=ip.index, columns=ip.columns)
    frac = ip.div(nav.shift(1), axis=0)
    return ip.index, list(ip.columns), frac.to_numpy(), Nn.to_numpy()
