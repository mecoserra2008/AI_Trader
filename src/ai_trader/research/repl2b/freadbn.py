"""H-REP-FREAD-BN (+ -24H arm): replication of H-AUD-FREAD on Binance USDT-M funding.

At 00:00 UTC settlements whose last print sits in its trailing-90-day top / bottom decile, the payer's realised funding
over the next 7 d (24 h) against the last-print run-rate (desk/xs.py annualise / 365 x days). READAUD's frozen functions
(readaud.fread.origins, origin_features, eligible, arm_values, test_median) are reused unchanged; only the series source
(Binance funding after the REPL-2 filler rule) and the segment bounds (Binance funding ends 2026-11-30 16:00 UTC) differ.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.repl2b import common as C

WIN7 = 7 * C.DAY


def symbols() -> list[str]:
    return sorted(p.stem for p in C.BNF.glob("*.parquet"))


def raw_series(sym: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = pl.read_parquet(C.BNF / f"{sym}.parquet").sort("ts").unique("ts", keep="last", maintain_order=True)
    return d["ts"].to_numpy().astype(np.int64), d["rate"].to_numpy().astype(float), d["calc_ts"].to_numpy().astype(np.int64)


def series(sym: str, info: dict | None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Binance funding prints after the filler rule (a print is dropped when its settlement minute is a filler row of the
    symbol's 1m klines or lies at / after the klines' dead-tail start). Without klines on disk the series is kept as is."""
    ts, r, _ = raw_series(sym)
    cnt = {"prints": int(len(ts)), "dropped_filler": 0, "dropped_tail": 0, "klines": info is not None and info.get("rows", 0) > 0}
    if info is None or not info.get("rows"):
        return ts, r, cnt
    m = ts // C.MIN
    run = np.isin(m, info["run_minutes"])
    tail = (m >= info["dead_from"]) if info.get("dead_from") is not None else np.zeros(len(ts), bool)
    cnt["dropped_filler"] = int((run & ~tail).sum())
    cnt["dropped_tail"] = int(tail.sum())
    keep = ~(run | tail)
    return ts[keep], r[keep], cnt


def segment_of(t: np.ndarray) -> np.ndarray:
    """readaud.fread.segment_of with Binance's last HO origin (2026-11-23: the last 00:00 origin with a full 7 d of prints)."""
    t = np.asarray(t, np.int64)
    s = np.full(len(t), "", dtype=object)
    s[t + WIN7 <= C.CUT] = "IS"
    s[(t >= C.CUT) & (t <= C.BNF_LAST_ORIGIN)] = "HO"
    return s


def build_origins(infos: dict[str, dict], counts_only: bool = False) -> tuple[pl.DataFrame | None, dict]:
    from ai_trader.research.readaud import fread as F

    rows = []
    cnt = {"symbols": 0, "origins": {"IS": 0, "HO": 0}, "extreme": {"IS": 0, "HO": 0}, "symbols_with_extreme": {"IS": set(), "HO": set()},
           "prints": 0, "dropped_filler": 0, "dropped_tail": 0, "symbols_without_klines": []}
    for sym in symbols():
        info = infos.get(sym)
        ts, r, c = series(sym, info)
        cnt["prints"] += c["prints"]
        cnt["dropped_filler"] += c["dropped_filler"]
        cnt["dropped_tail"] += c["dropped_tail"]
        if not c["klines"]:
            cnt["symbols_without_klines"].append(sym)
        o = F.origins(ts)
        if not len(o):
            continue
        seg = segment_of(ts[o])
        keep = seg != ""
        o, seg = o[keep], seg[keep]
        if not len(o):
            continue
        cnt["symbols"] += 1
        f = F.origin_features(ts, r, o, realised=not counts_only)
        ext = (f["pct"] >= F.DECILE_HI) | (f["pct"] <= F.DECILE_LO)
        for sg in ("IS", "HO"):
            m = seg == sg
            cnt["origins"][sg] += int(m.sum())
            cnt["extreme"][sg] += int((m & ext).sum())
            if (m & ext).any():
                cnt["symbols_with_extreme"][sg].add(sym)
        if counts_only:
            continue
        d = {"symbol": [sym] * len(o), "t": ts[o], "seg": list(seg)}
        d.update(f)
        rows.append(pl.DataFrame(d))
    cnt["symbols_with_extreme"] = {k: len(v) for k, v in cnt["symbols_with_extreme"].items()}
    return (pl.concat(rows, how="vertical_relaxed") if rows else None), cnt


def week_sign_p(y: np.ndarray, g: np.ndarray, thr: float) -> dict:
    """Analytic companion (READAUD's cluster-level check): weeks whose median ln ratio is below thr, exact one-sided
    binomial p of k or more of n weeks under p = 0.5."""
    import pandas as pd

    s = pd.Series(np.asarray(y, float)).groupby(np.asarray(g)).median()
    k = int((s < thr).sum())
    n = int(len(s))
    return {"weeks": n, "weeks_below": k, "p": C.binom_sf(k, n)}


def study(infos: dict[str, dict]) -> dict:
    from ai_trader.research.readaud import fread as F

    df, cnt = build_origins(infos)
    df.write_parquet(C.out("fread_bn_origins.parquet"))
    el = F.eligible(df)
    res = {"counts": cnt, "eligible": el.group_by("seg").len().sort("seg").to_dicts()}
    for arm in ("7D_LAST", "24H_LAST"):
        res[arm] = {}
        for sg in ("IS", "HO"):
            y, g = F.arm_values(el.filter(pl.col("seg") == sg), arm)
            r = F.test_median(y, g)
            r["week_sign"] = week_sign_p(y, g, F.THR)
            r["symbols"] = el.filter(pl.col("seg") == sg)["symbol"].n_unique()
            res[arm][sg] = r
        res[arm]["by_decile"] = {}
        for sg in ("IS", "HO"):
            for nm, cond in (("top", pl.col("pct") >= F.DECILE_HI), ("bottom", pl.col("pct") <= F.DECILE_LO)):
                y, _g = F.arm_values(el.filter((pl.col("seg") == sg) & cond), arm)
                res[arm]["by_decile"][f"{sg}_{nm}"] = {"n": int(len(y)), "median": float(np.median(y)) if len(y) else None}
    res["interval_mix"] = el.group_by(["seg", "interval_h"]).len().sort(["seg", "interval_h"]).to_dicts()
    C.save("res_fread_bn.json", res)
    return res
