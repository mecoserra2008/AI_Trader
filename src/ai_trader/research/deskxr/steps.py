"""DESKXR run driver in steps (written after the frozen run.mrasig hit the governor's 1,000 MB cap at the hour-of-day arm,
2026-12-30 10:53 UTC; deviation disclosed in the report). Each step is its own process and calls the frozen functions of
deskxr.run / deskxr.data / modelrisk.sig unchanged (fixed seeds, so the numbers equal what run.mrasig would have written);
`merge` assembles res_mrasig.json with run.mrasig's structure.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.deskxr.steps primary|hod_bn_IS|hod_bn_HO|filler|bybit|merge
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from ai_trader.research.deskxr import common as C
from ai_trader.research.deskxr import data as D
from ai_trader.research.deskxr import run as R

SEGS = {"IS": C.MRASIG_IS, "HO": (C.CUT, None)}


def _prim() -> pl.DataFrame:
    pr = C.gate()
    prim, _ = D.bn_panel(D.bn_coins(primary=True), keep_y=True)
    got = {"IS": D.seg(prim, *C.MRASIG_IS).height, "HO": D.seg(prim, C.CUT, None).height}
    want = {k: R.pr_counts(pr)[k]["origins"] for k in ("IS", "HO")}
    if got != want:
        raise SystemExit(f"RB-1: origin counts {got} differ from the premise's {want}")
    return prim


def primary() -> dict:
    from ai_trader.research.modelrisk import common as MC
    from ai_trader.research.modelrisk import sig as S

    prim = _prim()
    res: dict = {"primary": R.bias_block(prim, SEGS)}
    res["verdict"] = R.two_seg_verdict(res["primary"]["IS"], res["primary"]["HO"])
    res["decisive_p"] = max(res["primary"][k]["p"] for k in SEGS)
    res["decisive_p_analytic"] = max(res["primary"][k]["p_analytic"] for k in SEGS)
    arms = {"universe_L_on_binance": R.bias_block(prim.filter(pl.col("symbol").is_in(list(MC.UNIVERSE_L))), SEGS),
            "era_2021_22": R.bias_block(prim, {"IS": C.MRASIG_ARM_2122}),
            "is_from_2021_07": R.bias_block(prim, {"IS": C.MRASIG_ARM_IS_PARENT})}
    for k, (lo, hi) in SEGS.items():
        y = D.seg(prim, lo, hi)["y_rb"].to_numpy()
        res["primary"][k]["y_quantiles"] = {q: float(np.quantile(y, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}
    res["by_year"] = {}
    for yr in range(2021, 2027):
        x = prim.filter(pl.col("t").dt.year() == yr)
        Sx, Nx, _, _ = S.cells(x, "y_rb")
        an = S.analytic_logmean(Sx, Nx)
        res["by_year"][str(yr)] = {"B": an["B"], "se": an["se"], "n": int(Nx.sum()), "coins": int(x["symbol"].n_unique())}
    res["arms"] = arms
    return res


def cells_lowmem(df: pl.DataFrame, col: str, by_hour: bool = False):
    """modelrisk.sig.cells with numpy indexing instead of Python lists (same arrays, same day / symbol order); used for the
    hour-of-day arm on Binance IS, where the frozen cells' Python lists exceed the 1,000 MB cap. Equality with the frozen
    cells is checked on the HO segment in the same process (cells_equal)."""
    d = df.filter(pl.col(col).is_not_null() & pl.col(col).is_not_nan()).select(
        pl.col("t").dt.date().alias("day"), "symbol", "hour", col)
    days = d["day"].unique().sort()
    syms = d["symbol"].unique().sort()
    di = np.searchsorted(days.to_numpy(), d["day"].to_numpy())
    si = np.searchsorted(syms.to_numpy(), d["symbol"].to_numpy())
    v = d[col].to_numpy()
    shape = (len(days), len(syms)) + ((24,) if by_hour else ())
    S, N = np.zeros(shape), np.zeros(shape)
    idx = (di, si, d["hour"].to_numpy().astype(int)) if by_hour else (di, si)
    np.add.at(S, idx, v)
    np.add.at(N, idx, 1.0)
    return S, N, days.to_list(), syms.to_list()


def hod_bn(seg: str) -> dict:
    import gc

    from ai_trader.research.modelrisk import sig as S

    lo, hi = SEGS[seg]
    prim = _prim()
    x = D.seg(prim, lo, hi)
    ho = D.seg(prim, C.CUT, None) if seg == "IS" else x
    del prim
    gc.collect()
    eq = None
    if seg == "IS":
        a, b = S.cells(ho, "y_rb", by_hour=True), cells_lowmem(ho, "y_rb", by_hour=True)
        eq = bool(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2] and a[3] == b[3])
        del a, b, ho
        gc.collect()
        if not eq:
            raise SystemExit("cells_lowmem differs from modelrisk.sig.cells on HO")
        frozen = S.cells
        S.cells = cells_lowmem
        try:
            st = S.hod_stat(x, "y_rb")
        finally:
            S.cells = frozen
    else:
        st = S.hod_stat(x, "y_rb")
    return st | S.hod_rule(st) | {"cells_lowmem_equal_on_HO": eq}


def filler() -> dict:
    prim = _prim()
    fill, _ = D.bn_panel(list(C.FILLER_COINS), keep_y=True)
    r = R.bias_block(pl.concat([prim, fill]), SEGS)
    r["filler_origins"] = fill.height
    return r


def bybit() -> dict:
    from ai_trader.research.modelrisk import common as MC
    from ai_trader.research.modelrisk import sig as S

    C.gate()
    by = D.by_panel(MC.UNIVERSE_L, keep_y=True)
    out = {"bybit_same_code": R.bias_block(by, SEGS), "hod_bybit_same_code": {}}
    for k, (lo, hi) in SEGS.items():
        st = S.hod_stat(D.seg(by, lo, hi), "y_rb")
        out["hod_bybit_same_code"][k] = st | S.hod_rule(st)
    return out


def merge() -> dict:
    res = C.load("step_primary.json")
    res["arms"]["filler_coins_kept"] = C.load("step_filler.json")
    res["arms"]["hod_binance"] = {k: C.load(f"step_hod_bn_{k}.json") for k in SEGS}
    res["arms"] |= C.load("step_bybit.json")
    res["arms"]["net_of_N2"] = {k: res["primary"][k]["B"] - C.load("premise_d.json")["N2"]["B"] for k in SEGS}
    res["execution"] = "deskxr.steps (frozen run.mrasig functions, one process per step; run.mrasig hit the 1,000 MB cap)"
    return res


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "primary":
        C.save("step_primary.json", primary())
    elif w.startswith("hod_bn_"):
        C.save(f"step_{w}.json", hod_bn(w[-2:]))
    elif w == "filler":
        C.save("step_filler.json", filler())
    elif w == "bybit":
        C.save("step_bybit.json", bybit())
    elif w == "merge":
        C.save("res_mrasig.json", merge())
    print("done", w)
