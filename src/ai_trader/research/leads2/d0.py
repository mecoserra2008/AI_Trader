"""D-LEADS2-0: reproductions and point-in-time checks (block header items a-e, research/hypotheses_pending/LEADS2.yaml).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name leads2_d0 -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.leads2.d0 [part ...]
        parts: fpt8 armf life futures bn1h      -> data/research/leads2/d0_<part>.json
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.leads2 import common as C


# ------------------------------------------------------------------ (a)
def part_fpt8() -> dict:
    from ai_trader.research.leads2 import r9f

    return r9f.reproduce_fpt8()


# ------------------------------------------------------------------ (b) Arm F inputs
def part_armf() -> dict:
    from ai_trader.research.fpt import common as FC
    from ai_trader.research.fpt.forward import panel_at
    from ai_trader.storage.lake import Lake

    lake = Lake()
    as_of = datetime(2026, 12, 29, 6, 0, tzinfo=UTC)
    # b1: panel_at vs the FPT forward feed's stored inputs (origins 2026-12-07 00:00 .. 05:00)
    origins = [datetime(2026, 12, 7, h, tzinfo=UTC) for h in range(6)]
    P = panel_at(as_of, origins, lake)
    pred = pl.read_parquet(FC.sub("forward") / "pred_2026-12-07.parquet", columns=["origin_ts", "symbol", "s", "lf1", "lf4", "lf24", "c0"])
    rows = []
    for i, o in enumerate(origins):
        for j, sym in enumerate(P["syms"]):
            r = pred.filter((pl.col("origin_ts") == o.isoformat()) & (pl.col("symbol") == sym))
            if not r.height:
                continue
            got = {"s": P["s"][i, j], "lf1": P["lfac"][i, j, 0], "lf4": P["lfac"][i, j, 1], "lf24": P["lfac"][i, j, 2], "c0": P["c0"][i, j]}
            rel = {k: abs(got[k] - float(r[k][0])) / max(abs(float(r[k][0])), 1e-12) for k in got}
            rows.append({"origin": o.isoformat(), "sym": sym, **{f"rel_{k}": v for k, v in rel.items()}})
    R = pd.DataFrame(rows)
    b1 = {"n": int(len(R)), "max_rel": {c: float(R[c].max()) for c in R.columns if c.startswith("rel_")}}
    b1["pass_c0_lf"] = bool(len(R) >= 10 and max(b1["max_rel"][k] for k in ("rel_c0", "rel_lf1", "rel_lf4", "rel_lf24")) <= 1e-9)
    b1["pass_s"] = bool(len(R) >= 10 and b1["max_rel"]["rel_s"] <= 1e-9)
    # b2: v0 cell of bar t-1 from panel_at vs the NNX holdout panel's cell code (2026-11-20 .. 2026-12-03)
    ho = np.load(FC.sub("cache") / "panel_ho.npz", allow_pickle=False)
    hts, hcell, hpres, hsyms = ho["ts"], ho["cell"], ho["present"], [str(x) for x in ho["symbols"]]
    o2 = [datetime(2026, 11, 20, tzinfo=UTC) + timedelta(hours=h) for h in range(14 * 24)]
    P2 = panel_at(as_of, o2, lake)
    vd, vv = P2["F"]["v0_dir"], P2["F"]["v0_vol"]
    dix = np.where(vd == 1, 0, np.where(vd == 0, 1, np.where(vd == -1, 2, -9)))
    code = np.where((dix >= 0) & np.isfinite(vv), dix * 3 + np.nan_to_num(vv, nan=-99).astype(int) + 1, 0)
    agree = tot = r9a = r9b = r9both = 0
    for i, o in enumerate(o2):
        us = int(o.timestamp() * 1e6)
        k = int(np.searchsorted(hts, us))
        if k >= len(hts) or int(hts[k]) != us:
            continue
        for j, sym in enumerate(P2["syms"]):
            if sym not in hsyms or sym in FC.EXCLUDED:
                continue
            jj = hsyms.index(sym)
            a, b = int(code[i, j]), int(hcell[k, jj])
            if a == 0 or b == 0 or not (P2["present"][i, j] and hpres[k, jj]):
                continue
            tot += 1
            agree += a == b
            r9a += a == 9
            r9b += b == 9
            r9both += (a == 9) and (b == 9)
    b2 = {"compared": tot, "agree": agree, "share": agree / tot if tot else None, "r9_panel_at": r9a, "r9_panel_ho": r9b,
          "r9_both": r9both, "pass": bool(tot > 0 and agree / tot >= 0.95)}
    # b3: c0 vs Lake.read_asof close of bar t-1
    rng = np.random.default_rng(C.SEED)
    rows3 = []
    for _ in range(12):
        i = int(rng.integers(0, len(o2)))
        j = int(rng.integers(0, len(P2["syms"])))
        sym = P2["syms"][j]
        if not np.isfinite(P2["c0"][i, j]):
            continue
        t1 = o2[i] - timedelta(hours=1)
        df = lake.read_asof("bars", o2[i] + timedelta(seconds=60), symbols=[sym], start=t1, end=o2[i],
                            filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
        lc = float(np.log(df["close"][0])) if df.height else None
        rows3.append({"origin": o2[i].isoformat(), "sym": sym, "c0": float(P2["c0"][i, j]), "lake_log_close": lc,
                      "abs_diff": abs(lc - float(P2["c0"][i, j])) if lc is not None else None})
    d3 = [r["abs_diff"] for r in rows3 if r["abs_diff"] is not None]
    b3 = {"rows": rows3, "n": len(d3), "max_abs_diff": max(d3) if d3 else None, "pass": bool(len(d3) >= 10 and max(d3) <= 1e-12)}
    return {"b1_vs_fpt_forward_feed": b1, "b2_cells_vs_panel_ho": b2, "b3_c0_vs_lake": b3}


# ------------------------------------------------------------------ (c) LIFE panel reuse
def part_life() -> dict:
    from ai_trader.research.life import common as LC
    from ai_trader.research.life import life1, repro

    pub = json.loads((LC.OUT / "life1.json").read_text(encoding="utf-8"))["life2"]
    got = life1.life2(life1.load_panel())
    rows, mx = [], 0.0
    for arm in ("H-LIFE-2A", "H-LIFE-2B"):
        for seg in ("llm_in_sample", "clean_holdout"):
            for k in ("hr", "t", "G", "beta", "p_gt"):
                a, b = got[arm][seg][k], pub[arm][seg][k]
                d = abs(float(a) - float(b))
                mx = max(mx, d)
                rows.append({"arm": arm, "seg": seg, "k": k, "got": a, "pub": b, "abs_diff": d})
    sc = repro.spot_checks()
    return {"life2_reproduction": {"rows": rows, "max_abs_diff": mx, "pass": mx <= 1e-9},
            "lake_spot_checks": {k: sc[k] for k in sc if k not in ("daily", "hourly")}, "lake_spot_rows": sc["daily"][:14]}


# ------------------------------------------------------------------ (d) truncation PIT: futures cells
def part_futures() -> dict:
    from ai_trader.research.leads2 import r9t
    from ai_trader.research.trendsr import data as D

    rng = np.random.default_rng(C.SEED + 2)
    cs = r9t.codes()
    rows = []
    orig = D.load_px
    for _ in range(14):
        code = cs[int(rng.integers(0, len(cs)))]
        df = r9t.market(code)
        cell, _A, sn = r9t.cells(df)
        ok = np.flatnonzero(np.array([c is not None for c in cell]))
        i = int(ok[int(rng.integers(len(ok) // 3, len(ok)))])
        d = df.index[i]
        try:
            D.load_px = lambda tk, _o=orig, _d=d: (lambda x: None if x is None else x[x.index <= _d])(_o(tk))
            df2 = r9t.market(code)
            cell2, _A2, sn2 = r9t.cells(df2)
        finally:
            D.load_px = orig
        rows.append({"code": code, "date": str(d.date()), "cell_full": cell[i], "cell_cut": cell2[-1],
                     "sig_full": float(sn[i]), "sig_cut": float(sn2[-1]), "sig_rel": abs(sn2[-1] / sn[i] - 1),
                     "cell_match": cell[i] == cell2[-1]})
    R = pd.DataFrame(rows)
    return {"rows": rows, "n": int(len(R)), "cell_match": int(R["cell_match"].sum()), "max_sig_rel": float(R["sig_rel"].max()),
            "pass": bool(len(R) >= 10 and R["cell_match"].all() and R["sig_rel"].max() <= 1e-9)}


# ------------------------------------------------------------------ (d) truncation PIT: bn1h features (L2-AGE)
def part_bn1h() -> dict:
    from ai_trader.research.leads2 import age

    return age.truncation_check(n=12)


PARTS = {"fpt8": part_fpt8, "armf": part_armf, "life": part_life, "futures": part_futures, "bn1h": part_bn1h}

if __name__ == "__main__":
    for p in (sys.argv[1:] or list(PARTS)):
        r = PARTS[p]()
        C.save(f"d0_{p}.json", r)
        s = json.dumps(C.jsonable(r), default=str)
        print(p, s[:1500], flush=True)
