"""RELX-R2b H-RELX-36 (within-sector short-horizon reversal on the XSX T1-T4 panel; HO-only verdict) and H-RELX-37 (cross-venue
flow divergence, Binance vs Bybit lake flow_1m, HO-only with the registered MDE). Registered 8d6bdf2.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2b_xs h36 | h37
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import polars as pl

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2a_stats as S
from ai_trader.research import relx_r2b_data as B
from ai_trader.research.relx_r2b_hourly import event_cell
from ai_trader.research.relx_r2b_lin import SEGN, rng0, save

FLOW_LO = 1794009600000            # 2026-11-07


def centred_rank(x: np.ndarray) -> np.ndarray:
    r = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float) + 1
    n = len(x)
    return (r - (n + 1) / 2) / n


# ------------------------------------------------------------------ H-RELX-36


def h36() -> dict:
    from ai_trader.research import xsx_features as F
    from ai_trader.research import xsx_ic as XI

    c = XI.Ctx("_t4")
    ic, slope_rev, slope_mom, segs, dates, nn = [], [], [], [], [], []
    for b in c.bars:
        if not c.usable(b, 1):
            continue
        sel = c.z["sel"][b]
        ok = sel >= 0
        toks = sel[ok]
        sv = c.sig(XI.DEF_VS30, b)[ok]
        y = c.fwd(b, toks, 1)
        j = int(F.hour_of(int(c.t_b[b])))
        if j < 24:
            continue
        past = c.Xf[j, toks] - c.Xf[j - 24, toks]
        sec = np.array([c.sectors[t] for t in toks], dtype=object)
        good = np.isfinite(sv) & np.isfinite(y) & np.isfinite(past)
        cs, cy, cp = [], [], []
        for name in set(sec[good]):
            m = good & (sec == name)
            if m.sum() < 4:
                continue
            cs.append(centred_rank(sv[m]))
            cy.append(centred_rank(y[m]))
            cp.append(centred_rank(past[m]))
        if not cs:
            continue
        cs, cy, cp = np.concatenate(cs), np.concatenate(cy), np.concatenate(cp)
        if len(cs) < 8:
            continue
        ic.append(float(np.corrcoef(cs, cy)[0, 1]))
        X = np.column_stack([np.ones(len(cs)), cs, cp])
        bb, *_ = np.linalg.lstsq(X, cy, rcond=None)
        slope_mom.append(bb[1])
        slope_rev.append(bb[2])
        segs.append(int(c.seg[c.day(b)]))
        dates.append(int(c.t_b[b]))
        nn.append(len(cs))
    ic, slope_rev, slope_mom, segs = map(np.array, (ic, slope_rev, slope_mom, segs))
    out = {"id": "H-RELX-36", "cells": [], "tables": {"days": {"IS": int((segs == 0).sum()), "HO": int((segs == 1).sum())},
                                                      "median_names": float(np.median(nn))}}
    for nm, x in (("ic_vs30", ic), ("fm_rev1d_given_vs30", slope_rev)):
        cell = {"cell": nm, "sign": -1, "claim": True, "rule": "HO only"}
        for sg in (0, 1):
            v = x[segs == sg]
            r = S.ols_nw(v, np.ones((len(v), 1)), 5)
            ext = {"days": len(v)}
            if nm.startswith("fm"):
                vm = slope_mom[segs == sg]
                rm = S.ols_nw(vm, np.ones((len(vm), 1)), 5)
                ext["fm_vs30_given_rev"] = {"b": float(rm["beta"][0]), "t": float(rm["t"][0])}
            cell[SEGN[sg]] = {"est": float(r["beta"][0]), "se": float(r["se"][0]), "lo": float(r["beta"][0] - 1.96 * r["se"][0]),
                              "hi": float(r["beta"][0] + 1.96 * r["se"][0]), "z": float(r["t"][0]), "p": S.p_one(float(r["t"][0]), -1),
                              "p_opp": S.p_one(float(r["t"][0]), 1), **ext}
        out["cells"].append(cell)
    save("H-RELX-36", out)
    return out


# ------------------------------------------------------------------ H-RELX-37


def h37() -> dict:
    names, codes, d0 = R.tier_codes()
    m15 = pl.read_parquet(B.OUT / "m15.parquet", columns=["sym", "ts", "bq", "qv", "ntr"]).filter(pl.col("ts") >= FLOW_LO - 7 * B.DAY)
    have = set(m15["sym"].unique().to_list())
    src = (B.ROOT / "data/lake/flow_1m").as_posix()
    present = set(R._lake_q(f"select distinct symbol sym from read_parquet('{src}/venue=bybit/category=linear/*/*.parquet', "
                            f"hive_partitioning=1, union_by_name=1)")["sym"].to_list())
    days = np.arange(FLOW_LO, B.AS_OF, B.DAY)
    ever = [s for i, s in enumerate(names) if s in have and s in present and "SPY" not in s
            and np.isin(codes[i][(days - d0) // B.DAY], [1, 2, 3]).any()]
    B.refuse_spy(ever)
    ev_rows = []
    cover = {"symbols": len(ever)}
    for c0 in range(0, len(ever), 10):
        lst = ",".join(f"'{s}'" for s in ever[c0:c0 + 10])
        q = (f"select symbol sym, epoch_ms(event_ts) ts, buy_notional b, sell_notional s from read_parquet("
             f"'{src}/venue=bybit/category=linear/*/*.parquet', hive_partitioning=1, union_by_name=1) where symbol in ({lst}) "
             f"and epoch_ms(event_ts) >= {FLOW_LO - 7 * B.DAY} and epoch_ms(event_ts) + 60000 <= {B.AS_OF}")
        L = R._lake_q(q).unique(["sym", "ts"], keep="last")
        L = L.with_columns((pl.col("ts") // B.M15 * B.M15).alias("w"), ((pl.col("b") + pl.col("s")) > 0).alias("tr")).group_by(["sym", "w"]).agg(
            pl.col("b").sum(), pl.col("s").sum(), pl.col("tr").sum().alias("ntr_by"))
        for s in ever[c0:c0 + 10]:
            by = L.filter(pl.col("sym") == s).rename({"w": "ts"}).sort("ts")
            bn = m15.filter(pl.col("sym") == s).sort("ts")
            if by.height < 500 or bn.height < 500:
                continue
            t0 = int(min(by["ts"].min(), bn["ts"].min()))
            n = int((B.AS_OF - t0) // B.M15)
            ts = t0 + np.arange(n) * B.M15

            def put(fr, c):
                o = np.full(n, np.nan)
                i = (fr["ts"].to_numpy() - t0) // B.M15
                ok = (i >= 0) & (i < n)
                o[i[ok]] = fr[c].to_numpy().astype(float)[ok]
                return o

            bq, qv, ntb = put(bn, "bq"), put(bn, "qv"), put(bn, "ntr")
            bb, ss, nty = put(by, "b"), put(by, "s"), put(by, "ntr_by")
            with np.errstate(invalid="ignore", divide="ignore"):
                tbn = np.where((ntb >= 12) & (qv > 0), (2 * bq - qv) / qv, np.nan)
                tby = np.where((nty >= 12) & (bb + ss > 0), (bb - ss) / (bb + ss), np.nan)
            rbn = R.trailing_rank(np.abs(tbn), 673, 289)
            rby = R.trailing_rank(np.abs(tby), 673, 289)
            c5 = B.bybit_c5(s, int(ts[0] // B.DAY * B.DAY), int((B.AS_OF - ts[0] // B.DAY * B.DAY) // B.DAY) + 1)
            base = int(ts[0] // B.DAY * B.DAY)
            l5 = np.log(np.where(c5 > 0, c5, np.nan))
            sig5 = R.ewma_sig(np.r_[np.nan, np.diff(l5)])
            k_end = ((ts + B.M15 - base) // B.M5) - 1                     # 5m bar ending at the window close
            ys = {}
            for h in (15, 60):
                j2 = k_end + h // 5
                ok = (k_end >= 0) & (j2 < len(l5))
                y = np.full(n, np.nan)
                y[ok] = (l5[j2[ok]] - l5[k_end[ok]]) / (sig5[k_end[ok]] * math.sqrt(h / 5))
                ys[h] = y
            tier = R.tier_of(s, ts)
            ev = (np.sign(tbn) * np.sign(tby) < 0) & (rbn >= 0.8) & (rby >= 0.8) & (ts >= FLOW_LO) & np.isin(tier, [1, 2, 3])
            e = np.flatnonzero(ev)
            ev_rows.append(pl.DataFrame({"sym": s, "ts": ts[e], "sgn": np.sign(tbn[e]), "y15": ys[15][e], "y60": ys[60][e],
                                         "windows": np.full(len(e), int(np.isfinite(tbn[ts >= FLOW_LO]).sum()))}))
    E = pl.concat(ev_rows)
    day = (E["ts"].to_numpy() + B.M15) // B.DAY
    out = {"id": "H-RELX-37", "cells": [], "tables": {"coverage": cover | {"symbols_used": len(ev_rows), "events": E.height,
                                                                          "days": len(np.unique(day))}}}
    cell_list = []
    for h in (15, 60):
        y = E["sgn"].to_numpy() * E[f"y{h}"].to_numpy()
        ok = np.isfinite(y)
        ud, inv = np.unique(day[ok], return_inverse=True)
        dm = np.bincount(inv, y[ok]) / np.bincount(inv)
        mde = 2.49 * float(np.std(dm, ddof=1)) / math.sqrt(len(ud)) if len(ud) > 2 else np.nan
        c_ = {"cell": f"h{h}", "sign": 1, "claim": True, "rule": "HO only"}
        c_["HO"] = event_cell(y[ok], day[ok], 1999, rng0(370 + h), {"mde_day_clustered": mde, "mde_iid": 2.49 / math.sqrt(ok.sum())})
        c_["IS"] = {"not_run": "HO-only variable (lake flow_1m from 2026-11-07)"}
        cell_list.append(c_)
    out["cells"] = cell_list
    save("H-RELX-37", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["h36", "h37"])
    a = ap.parse_args()
    r = {"h36": h36, "h37": h37}[a.cmd]()
    print(json.dumps([{k: v for k, v in c.items() if k in ("cell", "IS", "HO")} for c in r["cells"]], default=float)[:3000])


if __name__ == "__main__":
    main()
