"""COMPB STBL: stablecoin supply growth as a crypto-sleeve gate on Book v1b (H-CB-ST1..ST4).

    python -m ai_trader.research.compb.stbl   -> data/research/compb/res/stbl.json
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.compb import common as C


def supply() -> pd.Series:
    """S by the day it becomes usable for book day t: value of event day d (known d+1 00:00) used from day d+2."""
    from datetime import UTC, datetime

    from ai_trader.storage.lake import Lake

    d = Lake().read_asof("alt_series", datetime(2026, 12, 24, tzinfo=UTC), filters={"source": "defillama"})
    d = d.filter(pl.col("series_id") == "stablecoins_total_usd").sort("event_ts")
    s = pd.Series(d["value"].to_numpy(), index=pd.to_datetime(d["event_ts"].dt.replace_time_zone(None).to_list()).normalize())
    s = s[~s.index.duplicated(keep="last")]
    s = s[s > 0]
    s.index = s.index + pd.Timedelta(days=2)
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    return s.reindex(full).ffill()


def gate(s: pd.Series, w: int, thr: str) -> pd.Series:
    g = np.log(s) - np.log(s.shift(w))
    if thr == "0":
        th = pd.Series(0.0, index=g.index)
    else:
        med = g.expanding(min_periods=365).median().shift(1)
        th = med.fillna(0.0)
    return (g > th).astype(float).where(g.notna())


def price_gate(w: int = 30) -> pd.Series:
    b = pd.read_parquet(C.EXT / "binance_spot_BTCUSDT.parquet")
    c = pd.Series(b["close"].to_numpy(), index=pd.to_datetime(b["day"]).dt.tz_localize(None))
    r = np.log(c) - np.log(c.shift(w))
    r.index = r.index + pd.Timedelta(days=2)       # close of day d (known d+1 00:00), one extra day of lag as STBL
    return (r > 0).astype(float)


def gmat(gs: pd.Series, idx: pd.DatetimeIndex, crypto: list[str]) -> pd.DataFrame:
    g = gs.reindex(idx).fillna(1.0)                # outside the supply series: no cut
    return pd.DataFrame({c: g for c in crypto}, index=idx)


def run() -> dict:
    bi = C.book_inputs()
    crypto = list(bi["cl"]["CRYPTO"])
    base = C.compose_v1b()
    from ai_trader.research.intake1.common import book_v1b

    ref = book_v1b()["book"].reindex(base.index)
    rec = {"corr_with_stored_v1b": float(base["book"].corr(ref)), "max_abs_diff": float((base["book"] - ref).abs().max())}
    idx = base.index
    s = supply()
    res = {"reconcile": rec, "supply": {"first": str(s.index.min().date()), "last": str(s.index.max().date())}}
    cells = {}
    diffs = {}
    for w in (14, 30, 60, 90):
        for thr in ("0", "med"):
            gs = gate(s, w, thr)
            bk = C.compose_v1b(g=gmat(gs, idx, crypto))
            pg = C.paired_gain(bk["book_ov"], bk["book"])
            key = f"w{w}_{thr}"
            cells[key] = {"gain": pg, "on_share_IS": float(gs.reindex(idx[idx < C.CUT]).mean()),
                          "on_share_HO": float(gs.reindex(idx[idx >= C.CUT]).mean())}
            diffs[key] = bk["book_ov"] - bk["book"]
            print(key, round(pg["IS"]["gain"], 3), round(pg["IS"]["p_gain_le0"], 3), pg["HO"].get("gain"), flush=True)
    prim = cells["w30_0"]["gain"]
    i, h = prim["IS"], prim["HO"]
    v_is = "supports" if (i["gain"] > 0 and i["p_gain_le0"] < 0.15 and i["maxdd_a"] >= i["maxdd_b"] - 0.01) else (
        "contradicts" if (i["gain"] < 0 and (1 - i["p_gain_le0"]) < 0.05) else "inconclusive")
    v_ho = "supports" if (h.get("gain", -1) > 0 and h.get("p_gain_le0", 1) < 0.05) else (
        "contradicts" if (h.get("gain", 1) < 0 and (1 - h.get("p_gain_le0", 0)) < 0.05) else "inconclusive")
    res["H-CB-ST1"] = {"verdict": C.guard([v_is, v_ho]), "cell": cells["w30_0"], "tier3a": bool(v_is == "supports" and h.get("gain", -1) > 0)}
    # neighbourhood
    pos = sum(1 for c in cells.values() if c["gain"]["IS"]["gain"] > 0)
    avg = pd.concat(diffs, axis=1).mean(axis=1)
    sa = C.by_seg(avg, 365)
    passed = pos / len(cells) >= 0.75 and sa["IS"].get("mean", -1) > 0 and sa["IS"].get("p_one", 1) < 0.15
    res["H-CB-ST2"] = {"verdict": ["supports" if passed else ("contradicts" if pos / len(cells) <= 0.25 else "inconclusive"),
                                   "inconclusive"], "positive": pos, "cells": len(cells), "avg_diff": sa,
                       "cells_gain": {k: {"IS": c["gain"]["IS"]["gain"], "HO": c["gain"]["HO"].get("gain")} for k, c in cells.items()}}
    # placebos: circular shift of the primary gate, own-price gate
    gs = gate(s, 30, "0").reindex(idx)
    n = len(gs)
    rng = np.random.default_rng(20261224)
    ISm = idx < C.CUT
    from ai_trader.research.bookx.book import sharpe

    gains = []
    base_is = sharpe(base.loc[ISm, "book"].to_numpy())
    vals = gs.fillna(1.0).to_numpy()
    for _ in range(500):
        k = int(rng.integers(90, n - 90))
        sh = pd.Series(np.roll(vals, k), index=idx)
        bk = C.compose_v1b(g=gmat(sh, idx, crypto))
        gains.append(sharpe(bk.loc[ISm, "book_ov"].to_numpy()) - base_is)
    gains = np.array(gains)
    pgate = price_gate(30)
    bkp = C.compose_v1b(g=gmat(pgate, idx, crypto))
    bks = C.compose_v1b(g=gmat(gs, idx, crypto))
    dd = (bks["book_ov"] - bkp["book_ov"])
    sdd = C.by_seg(dd, 365)
    obs = prim["IS"]["gain"]
    q90 = float(np.quantile(gains, 0.9))
    ok = obs > q90 and sdd["IS"].get("mean", -1) > 0 and sdd["IS"].get("p_one", 1) < 0.15
    bad = obs < float(np.median(gains)) and sdd["IS"].get("mean", 1) < 0 and (1 - sdd["IS"].get("p_one", 0)) < 0.05
    res["H-CB-ST3"] = {"verdict": ["supports" if ok else ("contradicts" if bad else "inconclusive"), "inconclusive"],
                       "obs_gain_IS": obs, "placebo_q50": float(np.median(gains)), "placebo_q90": q90,
                       "placebo_p": float((gains >= obs).mean()), "price_gate_gain": C.paired_gain(bkp["book_ov"], bkp["book"]),
                       "stbl_minus_price_gate": sdd}
    # standalone BTC timing
    b = pd.read_parquet(C.EXT / "binance_spot_BTCUSDT.parquet")
    c = pd.Series(b["close"].to_numpy(), index=pd.to_datetime(b["day"]).dt.tz_localize(None))
    r = c.pct_change().shift(-1)                   # return of day t+1 close vs t close, decided at end of day t
    r.index = r.index + pd.Timedelta(days=1)       # booked on day t+1
    gt = gate(s, 30, "0").reindex(r.index)
    pos_ = gt.fillna(0.0)
    sw = pos_.diff().abs().fillna(0.0)
    timed = pos_ * r - sw * 7.5e-4
    df = pd.concat({"t": timed, "bh": r}, axis=1).dropna().loc["2018-01-01":]
    res["H-CB-ST4"] = {"paired": C.paired_gain(df["t"], df["bh"]), "on_share": float(pos_.loc["2018-01-01":].mean())}
    t4 = res["H-CB-ST4"]["paired"]
    res["H-CB-ST4"]["verdict"] = C.guard(["supports" if (t4["IS"]["gain"] > 0 and t4["IS"]["p_gain_le0"] < 0.15) else "inconclusive",
                                  "supports" if (t4["HO"].get("gain", -1) > 0 and t4["HO"].get("p_gain_le0", 1) < 0.05) else "inconclusive"])
    # streams for the report
    out = pd.DataFrame({"book": base["book"], "book_stbl": bks["book_ov"], "book_pricegate": bkp["book_ov"], "gate": gs})
    C.OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(C.OUT / "stbl_daily.parquet")
    C.save("stbl", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    print(json.dumps(C.js({k: v.get("verdict") for k, v in r.items() if isinstance(v, dict) and "verdict" in v})))
