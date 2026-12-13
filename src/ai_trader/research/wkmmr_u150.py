"""WKMMR secondary universe U150 = the 150-perp WKMM analysis universe A (descriptive; not in any hypothesis family).

    uv run python -m ai_trader.research.wkmmr_u150 grids    -> data/research/wkmmr/grid150/<fri>.npz (WKMM's grid rule)
    uv run python -m ai_trader.research.wkmmr_u150 replay   -> data/research/wkmmr/rep150.parquet

Same frozen choices as the U97 run (selection.json: R*, FN*, FM*), same fill model, caps (3 lots, 200 USD book gross),
fees and exits; B2 (WKMM's P_ref quoter, k* = 3) is re-run on the same U150 books as the reference. Books with wider
spreads (up to 25 bp) pay their own half spread at the exit.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmr_run as rr
from ai_trader.research import wkmmr_sim as rs

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkmmr"
G150 = OUT / "grid150"


def u150() -> list[str]:
    u = ws.universe()
    return rr.refuse_spy(sorted(u[u.analysis].symbol))


def grids() -> int:
    """WKMM's build_grids rule (Fri 20:00 ET .. Sun 17:00 ET minute grid, carry the last close in empty minutes), one
    weekend at a time so memory stays small."""
    syms = u150()
    G150.mkdir(parents=True, exist_ok=True)
    frs = sorted({f for s in syms for f in (pd.read_parquet(ws.K1M / f"{s}.parquet", columns=["fri"]).fri.unique()
                                            if (ws.K1M / f"{s}.parquet").is_file() else [])})
    n = 0
    for fri_s in frs:
        fri = date.fromisoformat(fri_s)
        if fri > ws.LAST_HIST_FRIDAY:
            continue
        tt = ws.weekend_times(fri, "us_stock")
        idx = pd.date_range(tt["ws"], tt["te"] - pd.Timedelta(minutes=1), freq="1min")
        a = {"s": [], "O": [], "H": [], "L": [], "C": []}
        for sym in syms:
            p = ws.K1M / f"{sym}.parquet"
            if not p.is_file():
                continue
            b = pd.read_parquet(p, filters=[("fri", "==", fri_s)])
            if not len(b):
                continue
            b["t"] = pd.to_datetime(b.t, utc=True)
            bb = b.sort_values("t").set_index("t")
            bb = bb[~bb.index.duplicated()]
            g = bb.reindex(idx)
            c = g.c.copy()
            prev = bb[bb.index < idx[0]].c
            if pd.isna(c.iloc[0]) and len(prev):
                c.iloc[0] = prev.iloc[-1]
            c = c.ffill()
            if c.isna().any():
                continue
            has = (g.v.fillna(0) > 0).values
            a["s"].append(sym)
            a["O"].append(np.where(has, g.o.values, c.values))
            a["H"].append(np.where(has, g.h.values, c.values))
            a["L"].append(np.where(has, g.l.values, c.values))
            a["C"].append(c.values)
        if a["s"]:
            np.savez_compressed(G150 / f"{fri_s}.npz", syms=np.array(a["s"]), O=np.array(a["O"]).T, H=np.array(a["H"]).T,
                                L=np.array(a["L"]).T, C=np.array(a["C"]).T)
            n += 1
    return n


def book(fri: date, syms: list[str], panel: pd.DataFrame, li: pd.DataFrame):
    """wkmm_replay.build_book on the U150 grids."""
    p = ws.eligible(panel)
    p = p[(p.fri == fri) & p.symbol.isin(syms)].set_index("symbol")
    f = G150 / f"{fri.isoformat()}.npz"
    if not len(p) or not f.is_file():
        return None
    z = np.load(f, allow_pickle=False)
    gs = [str(x) for x in z["syms"]]
    col = {x: j for j, x in enumerate(gs)}
    keep = [x for x in p.index if x in col and x in li.index]
    if not keep:
        return None
    jj = [col[x] for x in keep]
    O, H, L, C = (z[k][:, jj] for k in ("O", "H", "L", "C"))
    tt = ws.weekend_times(fri, "us_stock")
    idx = pd.date_range(tt["ws"], tt["te"] - pd.Timedelta(minutes=1), freq="1min")
    pk, lk = p.loc[keep], li.loc[keep]
    fee = lk.fee.values
    return wr.Book(keep, idx, O, H, L, C, pk.sig_w.values, pk.p_ref.values, lk.lot.values.astype(float), lk.tick.values.astype(float),
                   lk.half_spread.values.astype(float), np.array([wr.MAKER[x] for x in fee]), np.array([wr.TAKER[x] for x in fee]),
                   list(lk.aclass.values), d_t1=np.log(pk.p_t1.values / pk.p_ref.values), t1_idx=int(np.searchsorted(idx, tt["t1"])))


def replay() -> dict:
    c = rr.Ctx()
    best, fn, fm, sel = rr.load_sel()
    syms = u150()
    k = float(json.loads((ws.OUT / "selection.json").read_text(encoding="utf-8"))["k_star"])
    e2 = {}
    u = ws.universe().set_index("symbol")
    rows = []
    for fri in c.frs:
        bk = book(fri, syms, c.panel, c.li)
        if bk is None:
            continue
        # E2 prices for the extra U150 books
        p2 = np.full(len(bk.syms), np.nan)
        for j, s in enumerate(bk.syms):
            if bk.aclass[j] in rr.E2_CLASSES:
                key = (fri, s)
                if key not in e2:
                    reg = u.region[s] if isinstance(u.region[s], str) else ""
                    b = pd.read_parquet(ws.K1M / f"{s}.parquet", filters=[("fri", "==", fri.isoformat())])
                    b["t"] = pd.to_datetime(b.t, utc=True)
                    b = b.sort_values("t")
                    tc = (b.t.values.astype("datetime64[ns]").astype("int64"), b.c.values)
                    e2[key] = ws.price_at(tc, rr.flatten_time(fri, bk.aclass[j], reg), 60)
                p2[j] = e2[key]
        inp = rr.weekend_inputs(c, fri, bk)
        inp["p_e2"] = p2
        for cell in ("F0", "FNM"):
            b, a, info = rr.cell_gates(inp, bk, cell, fn, fm)
            r = rs.simulate(bk, best, b, a, p_e2=p2)
            rows += rr.rows_of(fri, bk, r, best.name, cell, {})
        r = wr.simulate(bk, wr.Strat("B2", "pref", k, k))
        r["net_e2"], r["e2_used"] = r["net"], np.zeros(len(bk.syms), bool)
        rows += rr.rows_of(fri, bk, r, "B2", "B2", {})
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "rep150.parquet", index=False)
    return {"rows": len(df), "symbols": int(df.symbol.nunique())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grids", "replay"])
    a = ap.parse_args(argv)
    print(grids() if a.cmd == "grids" else replay())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
