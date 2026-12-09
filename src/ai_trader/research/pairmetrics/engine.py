"""PAIRMETRICS engine: re-derive every out-of-sample trade of the SPREADS2 z-band (S) and the ECMDTW VECM rule (ECM) with
the studies' own code (same fits, same folds, the training-best cell read from data/research/ecmdtw/pairs/<pid>.json),
then re-cost each trade per fill scenario with a per-component P&L split (bp of the leg-A notional).

Fill scenarios (declared before any number was computed; diary 2026-12-09 "PAIRMETRICS"):
  i         every maker order fills at its bar, 2 bp adverse selection per maker fill (the studies' assumption).
  ii_taker  the maker leg(s) fill with probability f (SPREADMM: 0-6 % of the notional worked; f = 6 %, the top of the
            range) and then pay the measured markout (4 bp on crypto / tradfi-NAV thin legs, -3.9 bp at 60 s; 8 bp on
            the LETF thin legs, 4-13 bp). Unfilled: both legs go taker one bar (5 min) later, at that bar's prices
            (the timeout). An entry whose delayed fill lands on the exit bar is skipped.
  ii_miss   as ii_taker, but an unfilled ENTRY is a missed trade; an unfilled EXIT still completes as taker after
            the timeout (a position cannot be left open).
At TT nothing rests, so all scenarios equal i. At MM the thin leg's fill decides the pair (optimistic for the deep leg).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from ai_trader.research.ecmdtw import core as E
from ai_trader.research.ecmdtw import study as ES
from ai_trader.research.spreads2 import core as C

BOOKS = {"PAXG_USDC": ("ECM", "S"), "IBIT_BTC": ("ECM", "S"), "BTC_CAL": ("ECM", "S"),
         "CONL_COIN": ("S",), "NVDL_NVDA": ("S",), "SOXL_SOXX": ("S",)}
LEVELS = ("TT", "MT", "MM")
SCEN = ("i", "ii_taker", "ii_miss")
AS_I = C.AS_BP
AS_II = {"LETF": 8.0, "other": 4.0}
F_BASE = 0.06
COMPS = ("capture", "delay", "funding", "fee", "slip", "adverse")


@dataclass
class Ctx:
    pid: str
    p: C.Panel
    L: object
    W: object
    F: dict
    sig: np.ndarray
    stops: tuple
    emb: int
    hist: np.ndarray
    blocks: list
    K: int
    cache: dict
    methods: tuple


def setup(pid: str) -> Ctx:
    ps = C.BY_ID[pid]
    assert not ps.long, "all PAIRMETRICS pairs are post-cutoff (exploratory)"
    p = C.build(ps, end="2026-12-08")
    cache = json.loads((E.OUT / "pairs" / f"{pid}.json").read_text(encoding="utf-8"))
    p.costs = cache["costs"]  # the study's frozen costs (book snapshots may have been appended since)
    sig = C.robust_sigma(p.d)
    L = E.legs(p)
    W = E.dtw_windows(L.duA, L.duB, p.live)
    F = E.dtw_features(W, len(p.idx))
    stops = C.FAMILY[ps.family]["stops"]
    hist = np.isfinite(p.d)
    nd = len(np.unique(p.day[hist]))
    blocks = C.day_blocks(p.day[hist], 6 if nd >= 60 else 4)
    assert len(blocks) == cache["K"]
    return Ctx(pid, p, L, W, F, sig, stops, max(stops) + 2, hist, blocks, len(blocks), cache, BOOKS[pid])


def splits(ctx: Ctx) -> list[tuple[str, int, tuple, np.ndarray, np.ndarray]]:
    p, out = ctx.p, []
    for scheme, sps in (("kfold", C.kfold_splits(ctx.K)), ("cpcv", C.cpcv_splits(ctx.K))):
        for i, sp in enumerate(sps):
            tr, te = C.split_masks(p, ctx.hist, ctx.blocks, sp, ctx.emb)
            out.append((scheme, i, sp, tr, te))
    for j, k in enumerate(range(1, ctx.K)):
        te = np.isin(p.day, ctx.blocks[k]) & ctx.hist
        tr = ctx.hist.copy()
        tr[max(0, int(np.flatnonzero(te)[0]) - ctx.emb):] = False
        out.append(("wf", j, (k,), tr, te))
    return out


def split_trades(ctx: Ctx, scheme: str, i: int, train: np.ndarray, test: np.ndarray) -> dict:
    """{(method, level): (n, 5) array of signal bar, exit-fill bar, side, hedge, segment end}."""
    inp, *_ = ES._method_inputs(ctx.p, ctx.L, ctx.W, ctx.F, ctx.sig, train, ctx.stops)
    segs = C.segments(test)
    res = {}
    for m in ctx.methods:
        pan, es, sigs, cells = inp[m]
        force = pan.force if pan.ps.kind == "letf" else None
        for lv in LEVELS:
            z, T = cells[ctx.cache[scheme][i]["models"][m][lv]["cell"]]
            rows = [(a, x, s, hi) for lo, hi in segs for a, x, s in C.find_trades(es[T], sigs[T], pan.live, z, T, lo, hi, force)]
            arr = np.array(rows, float).reshape(-1, 4)
            h = pan.hedge[arr[:, 0].astype(int) + 1] if len(arr) else np.zeros(0)
            h = np.where(np.isfinite(h), h, -1.0)
            res[(m, lv)] = np.column_stack([arr[:, :3], h, arr[:, 3]])
    return res


def roles(ctx: Ctx, lv: str) -> tuple[str, str]:
    return {"TT": ("T", "T"), "MM": ("M", "M")}.get(lv, ("M", "T") if ctx.p.thin == "a" else ("T", "M"))


def fill_cost(ctx: Ctx, rl: tuple[str, str], as_bp: float, h: np.ndarray) -> dict[str, np.ndarray]:
    """Per-trade cost of ONE fill event of both legs, bp of the leg-A notional, split fee / slip / adverse."""
    out = {k: np.zeros(len(h)) for k in ("fee", "slip", "adverse")}
    for leg, role, w in (("a", rl[0], 1.0), ("b", rl[1], np.abs(h))):
        c = ctx.p.costs[leg]
        if role == "T":
            hs = c.get("half_spread")
            out["fee"] = out["fee"] + w * c["taker_fee"]
            out["slip"] = out["slip"] + w * max(1.0, hs if hs is not None and np.isfinite(hs) else 1.0)
        else:
            out["fee"] = out["fee"] + w * c["maker_fee"]
            out["adverse"] = out["adverse"] + w * as_bp
    return out


def as_ii(ctx: Ctx) -> float:
    return AS_II["LETF"] if ctx.p.ps.kind == "letf" else AS_II["other"]


def evaluate(ctx: Ctx, tr: np.ndarray, test: np.ndarray, lv: str, scen: str, f: float = F_BASE, nsim: int = 1,
             seed: int = 0, expect: bool = False) -> dict:
    """Daily component P&L (nsim x days, bp of leg-A notional), per-trade net bp and hold bars (nsim x trades, NaN when the
    trade was not taken), daily fills of each leg (in leg-A notional units). expect=True gives the expectation (1 row)."""
    p = ctx.p
    dte = np.unique(p.day[test])
    nd, nt = len(dte), len(tr)
    I, X = tr[:, 0].astype(int), tr[:, 1].astype(int)
    S, h, hi = tr[:, 2], tr[:, 3], tr[:, 4].astype(int)
    ha = np.abs(h)
    e0, x0, e1 = I + 1, X, I + 2
    x1 = np.minimum(X + 1, hi - 1)
    lens = x0 - e0
    short = lens <= 1
    tid = np.repeat(np.arange(nt), lens)
    bars = np.repeat(e0 + 1, lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
    dp = lambda b: np.searchsorted(dte, p.day[b])  # noqa: E731

    def onehot(b, v):
        M = np.zeros((nt, nd))
        np.add.at(M, (np.arange(nt), dp(b)), v)
        return M

    Mc, Mf = np.zeros((nt, nd)), np.zeros((nt, nd))
    np.add.at(Mc, (tid, dp(bars)), 1e4 * S[tid] * (p.ra[bars] + h[tid] * p.rb[bars]))
    np.add.at(Mf, (tid, dp(bars)), -1e4 * S[tid] * (p.fa[bars] + h[tid] * p.fb[bars]))
    unit = lambda b: 1e4 * S * ((p.ra[b] - p.fa[b]) + h * (p.rb[b] - p.fb[b]))  # noqa: E731
    adjE = np.where(short, 0.0, -unit(e1))
    adjX = np.where(x1 > x0, unit(x1), 0.0)
    O = {k: onehot(b, np.ones(nt)) for k, b in (("e0", e0), ("e1", e1), ("x0", x0), ("x1", x1))}
    maker = scen != "i" and lv != "TT"
    cL = fill_cost(ctx, roles(ctx, lv), as_ii(ctx) if scen != "i" else AS_I, h)
    cT = fill_cost(ctx, ("T", "T"), 0.0, h)
    if not maker:
        ue = ux = np.ones((1, nt))
    elif expect:
        ue = ux = np.full((1, nt), f)
    else:
        rng = np.random.default_rng(seed)
        ue, ux = (rng.random((nsim, nt)) < f).astype(float), (rng.random((nsim, nt)) < f).astype(float)
    w_on = ue
    w_late = (1 - ue) * (~short) if scen == "ii_taker" else np.zeros_like(ue)
    keep = w_on + w_late
    xo, xl = keep * ux, keep * (1 - ux)
    comps = {"capture": keep @ Mc, "funding": keep @ Mf, "delay": (w_late * adjE) @ O["e1"] + (xl * adjX) @ O["x1"]}
    for k in ("fee", "slip", "adverse"):
        comps[k] = -((w_on * cL[k]) @ O["e0"] + (w_late * cT[k]) @ O["e1"] + (xo * cL[k]) @ O["x0"] + (xl * cT[k]) @ O["x1"])
    ev = (w_on @ O["e0"] + w_late @ O["e1"] + xo @ O["x0"] + xl @ O["x1"])
    fa_d = ev
    fb_d = (w_on * ha) @ O["e0"] + (w_late * ha) @ O["e1"] + (xo * ha) @ O["x0"] + (xl * ha) @ O["x1"]
    base_c, base_f = Mc.sum(1), Mf.sum(1)
    totL = sum(cL.values())
    totT = sum(cT.values())
    tnet = keep * (base_c + base_f) + w_late * adjE + xl * adjX - (w_on * totL + w_late * totT + xo * totL + xl * totT)
    thold = keep * lens - w_late + xl * (x1 - x0)
    if not expect:
        tnet = np.where(keep > 0, tnet, np.nan)
        thold = np.where(keep > 0, thold, np.nan)
    return {"days": dte, "comps": comps, "net": sum(comps.values()), "tnet": tnet, "thold": thold, "fa": fa_d, "fb": fb_d,
            "test_bars": int(test.sum()), "ha": ha}
