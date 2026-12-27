"""V11U universe rules and random draws (D-V11U-2 / -3, registered ae39979). Every set for year Y is decided with data
strictly before 1 Jan Y (liquidity L(m, Y), COT reports released before 1 Jan, sessions of history); 2000 uses the 2001
set (warm-up only: V11 cannot trade before 2005); 2027 is the forward set (data through the panel end).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ai_trader.research.v11u import common as C


class Ctx:
    def __init__(self, frames: dict, meta: dict, L: pd.DataFrame, oi: pd.DataFrame, years=C.YEARS):
        self.names = sorted(frames)
        self.meta = meta
        self.cls = {n: meta[n]["cls"] for n in self.names}
        self.tier = {n: meta[n]["tier"] for n in self.names}
        self.L = L
        self.oi = oi
        self.years = tuple(years)
        self.first = C.first_session(frames)
        self.nbefore = {y: C.sessions_before(frames, y) for y in self.years}
        self.official = C.official_names(self.names)

    def pool(self, y: int) -> list[str]:
        d = pd.Timestamp(f"{y}-01-01")
        return [n for n in self.names if self.first[n] < d]

    def is_proxy(self, n: str) -> bool:
        return self.tier[n] == "S"

    def liq(self, n: str, y: int) -> float:
        v = self.L.at[y, n] if n in self.L.columns and y in self.L.index else np.nan
        return float(v) if v is not None else np.nan

    def futures_pool(self, y: int) -> list[str]:
        return [n for n in self.pool(y) if not self.is_proxy(n)]


def pit_liq(cx: Ctx, floor: float = C.FLOOR, min_sessions: int = 0) -> dict[int, list[str]]:
    out = {}
    for y in cx.years:
        s = [n for n in cx.pool(y) if cx.is_proxy(n) or (np.isfinite(cx.liq(n, y)) and cx.liq(n, y) >= floor)]
        if min_sessions:
            s = [n for n in s if cx.nbefore[y][n] >= min_sessions]
        out[y] = s
    return out


def pit_cot(cx: Ctx, oi_floor: float = C.COT_OI_FLOOR, floor: float = C.FLOOR) -> dict[int, list[str]]:
    out = {}
    for y in cx.years:
        s = []
        for n in cx.pool(y):
            if cx.is_proxy(n):
                s.append(n)
                continue
            o = cx.oi.at[y, n] if n in cx.oi.columns and y in cx.oi.index else np.nan
            if np.isfinite(o):
                if o >= oi_floor:
                    s.append(n)
            elif np.isfinite(cx.liq(n, y)) and cx.liq(n, y) >= floor:
                s.append(n)
        out[y] = s
    return out


def pit_all(cx: Ctx) -> dict[int, list[str]]:
    return {y: cx.pool(y) for y in cx.years}


def fixed(names) -> dict[int, list[str]]:
    return {C.YEARS[0]: list(names)}


def t23_sizes(cx: Ctx, y: int) -> dict[str, tuple[list[str], int]]:
    """Per class: (eligible futures with known L, number kept = ceil(2/3 x eligible))."""
    out = {}
    for c in sorted(set(cx.cls.values())):
        el = [n for n in cx.futures_pool(y) if cx.cls[n] == c and np.isfinite(cx.liq(n, y))]
        out[c] = (el, math.ceil(2 * len(el) / 3))
    return out


def proxies_in(cx: Ctx, y: int) -> list[str]:
    return [n for n in cx.pool(y) if cx.is_proxy(n)]


def liq_t23(cx: Ctx) -> dict[int, list[str]]:
    out = {}
    for y in cx.years:
        s = proxies_in(cx, y)
        for el, k in t23_sizes(cx, y).values():
            s += sorted(el, key=lambda n: (-cx.liq(n, y), n))[:k]
        out[y] = s
    return out


def oracle_t23(cx: Ctx, score: dict[str, float]) -> dict[int, list[str]]:
    """Hindsight bound: per class the top-k by full-IS net P&L inside the official V11 run (YM, not in it, ranks last)."""
    out = {}
    for y in cx.years:
        s = proxies_in(cx, y)
        for el, k in t23_sizes(cx, y).values():
            s += sorted(el, key=lambda n: (-score.get(n, -np.inf), n))[:k]
        out[y] = s
    return out


def rand_t23(cx: Ctx, rng: np.random.Generator) -> dict[int, list[str]]:
    out = {}
    for y in cx.years:
        s = proxies_in(cx, y)
        for el, k in t23_sizes(cx, y).values():
            if k:
                s += list(rng.choice(el, size=k, replace=False))
        out[y] = s
    return out


def rand_u23(cx: Ctx, rng: np.random.Generator) -> dict[int, list[str]]:
    out = {}
    for y in cx.years:
        p = cx.pool(y)
        out[y] = list(rng.choice(p, size=math.ceil(2 * len(p) / 3), replace=False))
    return out


def boot(cx: Ctx, rng: np.random.Generator) -> dict[int, dict[str, int]]:
    out = {}
    for y in cx.years:
        p = cx.pool(y)
        n = len([x for x in p if x in cx.official])
        d = rng.choice(p, size=n, replace=True)
        u, c = np.unique(d, return_counts=True)
        out[y] = {str(a): int(b) for a, b in zip(u, c)}
    return out


def set_at(sets: dict, y: int):
    """The set in force in year y (years before the first decision use the first set)."""
    ks = sorted(sets)
    return sets[max([k for k in ks if k <= y], default=ks[0])]


def class_shares(cx: Ctx, sets: dict, y0: int = 2005, y1: int = 2026) -> dict[str, float]:
    cl = sorted(set(cx.cls.values()))
    acc = {c: 0.0 for c in cl}
    ys = [y for y in range(y0, y1 + 1)]
    for y in ys:
        st = set_at(sets, y)
        st = {n: 1 for n in st} if not isinstance(st, dict) else st
        tot = sum(st.values())
        for n, k in st.items():
            acc[cx.cls[n]] += k / tot / len(ys)
    return acc


def diff_official(cx: Ctx, sets: dict) -> dict[str, dict]:
    out = {}
    for y in cx.years:
        st = set(set_at(sets, y))
        off = {n for n in cx.official if n in cx.pool(y)}
        out[str(y)] = {"n": len(st), "missing_vs_official": sorted(off - st), "extra_vs_official": sorted(st - off)}
    return out
