"""D-LIFE-0: TRENDX B-ALL reproduction (META2 rule 5) and point-in-time spot checks against Lake.read_asof (ee63330).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 \
        --name life_repro -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.life.repro
        -> data/research/life/repro.json

The lake stamps a daily bar's known_ts 2 s after its close, so each lake read is made as of close + 60 s.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.life import common as C

LAKE_SYMS = ("LINKUSDT", "LTCUSDT", "AAVEUSDT", "DOTUSDT", "ADAUSDT", "XRPUSDT", "FILUSDT", "NEARUSDT", "ATOMUSDT", "SOLUSDT",
             "SUIUSDT", "ENAUSDT", "BTCUSDT", "ETHUSDT")


def trendx_ball() -> dict:
    from ai_trader.research.trendx import breadth as B
    from ai_trader.research.trendx import common as TC
    from ai_trader.research.trendx import data as DT

    U = B.Universe(DT.load_insts("daily"))
    el = {f: U.eligible(f) for f in (5e6, B.FLOOR)}
    n_el = el[B.FLOOR].sum(axis=1).astype(float)
    ever = [s for s in U.syms if el[5e6][:, U.j[s]].any()]
    book = B.run_book(U, el[B.FLOOR], n_el, "s_a", ever)
    meta = json.loads((TC.OUT / "daily_meta.json").read_text())
    end = TC.END if meta["holdout_end"] == "2026-12-17" else int(datetime(2026, 11, 25, tzinfo=UTC).timestamp() * 1000) // TC.DAY
    s = TC.summ(book, end=end)
    pub = json.loads((TC.OUT / "q1_daily.json").read_text())["summaries"]["B-ALL"]
    a, b = s["llm_in_sample"]["sharpe"], pub["llm_in_sample"]["sharpe"]
    ah, bh = s["clean_holdout"]["sharpe"], pub["clean_holdout"]["sharpe"]
    return {"is_sharpe": a, "published_is_sharpe": b, "abs_diff": abs(a - b), "ho_sharpe": ah, "published_ho_sharpe": bh,
            "ho_abs_diff": abs(ah - bh), "pass": bool(abs(a - b) <= 1e-9 and abs(ah - bh) <= 1e-9)}


def spot_checks() -> dict:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    rng = np.random.default_rng(C.SEED)
    P = pl.read_parquet(C.ROOT / "data" / "research" / "trendx" / "daily_panel.parquet", columns=["sym", "bday", "c", "turnover", "fund"])
    rows = []
    for s in LAKE_SYMS:
        g = P.filter((pl.col("sym") == s) & (pl.col("bday") >= 19000)).sort("bday")
        if g.height == 0:
            continue
        i = int(rng.integers(0, g.height))
        bd, c, tu, fu = int(g["bday"][i]), float(g["c"][i]), float(g["turnover"][i]), float(g["fund"][i])
        d0 = datetime.fromtimestamp(bd * 86400, UTC)
        asof = d0 + timedelta(days=1, seconds=60)
        df = lk.read_asof("bars", asof, symbols=[s], start=d0, end=d0 + timedelta(days=1),
                          filters={"venue": "bybit", "price_type": "last", "freq": "1d"})
        lc = float(df["close"][0]) if df.height else None
        lt = float(df["turnover"][0]) if df.height else None
        kmax = str(df["known_ts"].max()) if df.height else None
        fr = lk.read_asof("funding", asof, symbols=[s], start=d0 + timedelta(seconds=1), end=d0 + timedelta(days=1, seconds=1),
                          filters={"venue": "bybit"})
        lf = float(fr["rate"].sum()) if fr.height else None
        rows.append({"sym": s, "day": d0.date().isoformat(), "panel_close": c, "lake_close": lc,
                     "close_rel": abs(lc / c - 1) if lc else None, "panel_turnover": tu, "lake_turnover": lt,
                     "turn_rel": abs(lt / tu - 1) if (lt and tu) else None, "panel_fund": fu, "lake_fund": lf,
                     "fund_n": int(fr.height), "lake_known_max": kmax,
                     "fund_rel": (abs(lf - fu) / max(abs(fu), 1e-12)) if (lf is not None and fr.height) else None})
    # by1h hourly closes vs lake 1h bars
    hrows = []
    for s in LAKE_SYMS[:12]:
        h = pl.read_parquet(C.ROOT / "data" / "research" / "casclong" / "by1h" / f"{s}.parquet", columns=["ts", "close"])
        i = int(rng.integers(0, h.height))
        ts, c = int(h["ts"][i]), float(h["close"][i])
        t0 = datetime.fromtimestamp(ts / 1000, UTC)
        df = lk.read_asof("bars", t0 + timedelta(hours=1, seconds=60), symbols=[s], start=t0, end=t0 + timedelta(hours=1),
                          filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
        lc = float(df["close"][0]) if df.height else None
        hrows.append({"sym": s, "ts": t0.isoformat(), "by1h_close": c, "lake_close": lc, "rel": abs(lc / c - 1) if lc else None})
    ok_c = [r["close_rel"] for r in rows if r["close_rel"] is not None]
    ok_t = [r["turn_rel"] for r in rows if r["turn_rel"] is not None]
    ok_h = [r["rel"] for r in hrows if r["rel"] is not None]
    fchk = [r for r in rows if r["fund_rel"] is not None and r["fund_n"] > 0 and r["panel_fund"] != 0.0]
    return {"daily": rows, "hourly": hrows,
            "n_daily_compared": len(ok_c), "max_close_rel": max(ok_c) if ok_c else None, "max_turn_rel": max(ok_t) if ok_t else None,
            "n_hourly_compared": len(ok_h), "max_hourly_rel": max(ok_h) if ok_h else None,
            "n_fund_compared": len(fchk), "max_fund_rel": max((r["fund_rel"] for r in fchk), default=None),
            "pass_close": bool(ok_c and max(ok_c) <= 1e-6 and len(ok_c) >= 10),
            "pass_turnover": bool(ok_t and max(ok_t) <= 1e-3 and len(ok_t) >= 10),
            "pass_hourly": bool(ok_h and max(ok_h) <= 1e-6 and len(ok_h) >= 10)}


def funding_check() -> dict:
    """LIFE's own funding day sums (raw WMS / altwk rates, data.load_funding) vs lake funding read as of the day close."""
    from ai_trader.research.life import data as LD
    from ai_trader.storage.lake import Lake

    lk = Lake()
    rng = np.random.default_rng(C.SEED + 1)
    syms = [s for s in LAKE_SYMS if s not in ("BTCUSDT", "ETHUSDT")]
    F = LD.load_funding(syms)
    rows = []
    for s in syms:
        days, sums = F[s]
        if len(days) == 0:
            continue
        i = int(rng.integers(0, len(days)))
        bd, v = int(days[i]), float(sums[i])
        d0 = datetime.fromtimestamp(bd * 86400, UTC)
        fr = lk.read_asof("funding", d0 + timedelta(days=1, seconds=60), symbols=[s], start=d0 + timedelta(seconds=1),
                          end=d0 + timedelta(days=1, seconds=1), filters={"venue": "bybit"})
        lf = float(fr["rate"].sum()) if fr.height else None
        rows.append({"sym": s, "day": d0.date().isoformat(), "life_sum": v, "lake_sum": lf, "lake_n": int(fr.height),
                     "abs_diff": abs(lf - v) if lf is not None else None})
    diffs = [r["abs_diff"] for r in rows if r["abs_diff"] is not None]
    return {"rows": rows, "n": len(diffs), "max_abs_diff": max(diffs) if diffs else None,
            "pass": bool(len(diffs) >= 10 and max(diffs) <= 1e-9)}


def run() -> dict:
    res = {"trendx_ball": trendx_ball(), "spot": spot_checks(), "funding": funding_check(), "data_meta": C.load("data_meta.json")}
    C.save("repro.json", res)
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable(r["trendx_ball"]), indent=1))
    sp = r["spot"]
    print({k: v for k, v in sp.items() if k not in ("daily", "hourly")})
    print(pd.DataFrame(sp["daily"])[["sym", "day", "close_rel", "turn_rel", "fund_n", "panel_fund", "lake_fund"]].to_string())
