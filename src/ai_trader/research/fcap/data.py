"""FCAP data: the daily excess-over-pin funding panel (LAKE-23 + BROAD), features and targets at daily origins (H-FCAP-1),
and the per-perp daily series for the episodes (H-FCAP-3). Block FCAP (00a45f7).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name fcap_data -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.fcap.data

Outputs data/research/fcap/{panel.parquet (coin-origins), daily.parquet (sym, d, obs, E, turnover), data_meta.json}.
"""

from __future__ import annotations

import gc
from datetime import UTC, datetime

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view as swv

from ai_trader.research.fcap import common as C
from ai_trader.research.fundr.data import latest_known, r8_series

BY1H = C.ROOT / "data" / "research" / "casclong" / "by1h"
ALTF = C.ROOT / "data" / "research" / "altwk" / "raw" / "funding"
TX = C.ROOT / "data" / "research" / "trendx" / "daily_panel.parquet"


def _lake():
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    return lk


def _ms(s: pl.Series) -> np.ndarray:
    return s.dt.epoch("ms").to_numpy().astype(np.int64)


# ------------------------------------------------------------------------------------------------------------ sources
def lake_source(sym: str, lk) -> dict:
    f = lk.read_asof("funding", C.AS_OF, symbols=[sym], filters={"venue": "bybit"}).sort("event_ts")
    b = lk.read_asof("bars", C.AS_OF, symbols=[sym], filters={"venue": "bybit", "price_type": "last", "freq": "1d"}).sort("event_ts")
    o = lk.read_asof("open_interest", C.AS_OF, symbols=[sym], filters={"venue": "bybit", "interval": "4h"}).sort("event_ts")
    return {"f_ev": _ms(f["event_ts"]), "f_kn": _ms(f["known_ts"]), "rate": f["rate"].cast(pl.Float64).to_numpy(),
            "b_day": _ms(b["event_ts"]) // C.DAY, "b_kn": _ms(b["known_ts"]), "o": b["open"].to_numpy().astype(float),
            "h": b["high"].to_numpy().astype(float), "l": b["low"].to_numpy().astype(float), "c": b["close"].to_numpy().astype(float),
            "turn": b["turnover"].to_numpy().astype(float), "oi_kn": _ms(o["known_ts"]), "oi": o["open_interest"].cast(pl.Float64).to_numpy(),
            "src": "lake", "last_day": C.LAKE_LAST_D}


def broad_source(sym: str) -> dict | None:
    pf, pb = ALTF / f"{sym}.parquet", BY1H / f"{sym}.parquet"
    if not (pf.exists() and pb.exists()):
        return None
    f = pl.read_parquet(pf).sort("ts").unique("ts", keep="last").sort("ts")
    h = pl.read_parquet(pb, columns=["ts", "open", "high", "low", "close", "qv", "oi"]).sort("ts").unique("ts", keep="last").sort("ts")
    d = (h.with_columns((pl.col("ts") // C.DAY).alias("bday"))
         .group_by("bday").agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
                               pl.col("qv").sum(), pl.col("ts").max().alias("last_ts")).sort("bday"))
    oi = h.drop_nulls("oi")
    ev = f["ts"].to_numpy().astype(np.int64)
    return {"f_ev": ev, "f_kn": ev.copy(), "rate": f["rate"].to_numpy().astype(float),
            "b_day": d["bday"].to_numpy().astype(np.int64), "b_kn": d["last_ts"].to_numpy().astype(np.int64) + C.H1,
            "o": d["open"].to_numpy().astype(float), "h": d["high"].to_numpy().astype(float), "l": d["low"].to_numpy().astype(float),
            "c": d["close"].to_numpy().astype(float), "turn": d["qv"].to_numpy().astype(float),
            "oi_kn": oi["ts"].to_numpy().astype(np.int64) + 4 * C.H1, "oi": oi["oi"].to_numpy().astype(float),
            "src": "broad", "last_day": C.BROAD_LAST_D}


def first_bars() -> dict:
    """First bar (ms) per symbol over trendx and by1h (lake-23 add their lake 1h first bar in build())."""
    tx = pl.read_parquet(TX, columns=["sym", "ts"]).group_by("sym").agg(pl.col("ts").min())
    out = dict(zip(tx["sym"].to_list(), tx["ts"].to_list()))
    for p in BY1H.glob("*.parquet"):
        t0 = int(pl.read_parquet(p, columns=["ts"])["ts"].min())
        out[p.stem] = min(out.get(p.stem, t0), t0)
    return out


# ------------------------------------------------------------------------------------------------------------ daily panel
def daily_excess(ev: np.ndarray, kn: np.ndarray, rate: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Funding days (d = (s - 1) // DAY), daily excess E_d = 3 mean(r8 - pin), and the max known time per day."""
    r8 = r8_series(ev, rate)
    d = (ev - 1) // C.DAY
    u, inv = np.unique(d, return_inverse=True)
    cnt = np.bincount(inv)
    E = 3.0 * np.bincount(inv, weights=r8 - C.PIN8) / cnt
    kmax = np.full(len(u), np.iinfo(np.int64).min)
    np.maximum.at(kmax, inv, kn)
    return u.astype(np.int64), E, kmax


def _roll(x: np.ndarray, w: int, fn) -> np.ndarray:
    """fn over the window x[i - w + 1 .. i] (NaN-aware fns), NaN for i < w - 1."""
    out = np.full(len(x), np.nan)
    if len(x) >= w:
        with np.errstate(all="ignore"):
            out[w - 1:] = fn(swv(x, w), axis=1)
    return out


def perp_rows(sym: str, s: dict, first_bar: int | None, lake23: bool) -> tuple[pl.DataFrame, pl.DataFrame]:
    if len(s["f_ev"]) < 10:
        return pl.DataFrame(), pl.DataFrame()
    du, Eu, ku = daily_excess(s["f_ev"], s["f_kn"], s["rate"])
    last = min(int(du.max()), s["last_day"])
    g0 = int(du.min())
    n = last - g0 + 1
    if n < 120:
        return pl.DataFrame(), pl.DataFrame()
    G = np.arange(g0, last + 1, dtype=np.int64)
    m = du <= last
    E = np.full(n, np.nan)
    E[du[m] - g0] = Eu[m]
    K = np.full(n, np.iinfo(np.int64).min)
    K[du[m] - g0] = ku[m]
    obs = np.isfinite(E)
    # timing assertion (block header item d): every settlement of day d is known by (d + 1) 00:01
    assert np.all(K[obs] <= (G[obs] + 1) * C.DAY + C.DECIDE_LAG), f"{sym}: funding known after the day's decision time"
    # bars on the same grid
    bm = (s["b_day"] >= g0) & (s["b_day"] <= last)
    cols = {k: np.full(n, np.nan) for k in ("o", "h", "l", "c", "turn")}
    for k in cols:
        cols[k][s["b_day"][bm] - g0] = s[k][bm]
    bkn = np.full(n, np.iinfo(np.int64).min)
    bkn[s["b_day"][bm] - g0] = s["b_kn"][bm]
    ok_b = np.isfinite(cols["c"])
    assert np.all(bkn[ok_b] <= (G[ok_b] + 1) * C.DAY + C.DECIDE_LAG), f"{sym}: daily bar known after the next day's decision"
    daily = pl.DataFrame({"sym": sym, "d": G, "obs": obs, "E": E, "turn": cols["turn"], "lake23": lake23})

    aE = np.abs(E)
    # features for origin D at index i use indices <= i - 1: build "as of end of day j" arrays, then shift by one
    def lag(x, k=1):
        return np.r_[np.full(k, np.nan), x[:-k]]

    e1 = lag(E)
    e3 = lag(_roll(E, 3, np.nanmean))
    de = e1 - lag(E, 4)
    # pct90: share of observed E over D-90 .. D-2 below E_{D-1}, ties 1/2
    W = 89
    pct = np.full(n, np.nan)
    if n > W + 1:
        win = swv(E[:-1], W)                     # window ending at j covers j - 88 .. j; origin index i uses j = i - 2
        ref = E[W:]                              # E_{D-1} for i - 1 = j + 1 -> aligned below
        with np.errstate(invalid="ignore"):
            below = np.nansum(win < ref[:, None], axis=1)
            ties = np.nansum(win == ref[:, None], axis=1)
            cntw = np.sum(np.isfinite(win), axis=1)
            p = (below + 0.5 * ties) / np.where(cntw > 0, cntw, np.nan)
        p[~np.isfinite(ref) | (cntw < 30)] = np.nan
        pct[W + 1:] = p[: n - W - 1]             # window k covers k .. k + 88 = D-90 .. D-2 of origin i = k + 90
    max30 = lag(_roll(aE, 30, np.nanmax))
    obs90 = lag(_roll(obs.astype(float), 90, np.sum))
    obs7 = lag(_roll(obs.astype(float), 7, np.sum))
    rows = {"sym": sym, "D": G, "lake23": lake23, "e1": e1, "abs_e1": np.abs(e1), "e3": e3, "abs_e3": np.abs(e3), "de": de, "pct90": pct,
            "max30": max30, "obs90": obs90, "obs7": obs7}
    for thr in C.THRS:
        ext = (obs & (aE >= thr)).astype(float)
        tag = f"{int(round(thr * 1e4)):02d}"
        rows[f"n_ext_{tag}"] = np.log1p(lag(_roll(ext, 90, np.sum)))
        rows[f"ext7_{tag}"] = lag(_roll(ext, 7, np.sum))
        # target: any extreme in D .. D+6 (observed days only); forward windows
        fwd = np.r_[ext, np.zeros(C.H_D)]
        rows[f"y_{tag}"] = swv(fwd, C.H_D)[:n].max(axis=1)
        pos = np.r_[(obs & (E >= thr)).astype(float), np.zeros(C.H_D)]
        neg = np.r_[(obs & (E <= -thr)).astype(float), np.zeros(C.H_D)]
        rows[f"ypos_{tag}"] = swv(pos, C.H_D)[:n].max(axis=1)
        rows[f"yneg_{tag}"] = swv(neg, C.H_D)[:n].max(axis=1)
    fobs = np.r_[obs.astype(float), np.zeros(C.H_D)]
    rows["obs_tgt"] = swv(fobs, C.H_D)[:n].sum(axis=1)
    rows["tgt_complete"] = (G + C.H_D - 1) <= last
    # FULL extras
    c, h, l, tv = cols["c"], cols["h"], cols["l"], cols["turn"]
    with np.errstate(all="ignore"):
        rows["dturn"] = np.log(lag(_roll(tv, 7, np.nanmean)) / lag(_roll(tv, 30, np.nanmean), 8))
        rows["r7"] = np.log(lag(c) / lag(c, 8))
        rows["abs_r7"] = np.abs(rows["r7"])
        rows["dd30"] = np.log(lag(c) / lag(_roll(h, 30, np.nanmax)))
        rows["ru30"] = np.log(lag(c) / lag(_roll(l, 30, np.nanmin)))
    rows["bar_prev"] = np.isfinite(lag(c))
    t_dec = G * C.DAY + C.DECIDE_LAG
    if len(s["oi"]):
        j0 = latest_known(s["oi_kn"], t_dec)
        j1 = latest_known(s["oi_kn"], t_dec - 72 * C.H1)
        a = np.where(j0 >= 0, s["oi"][np.maximum(j0, 0)], np.nan)
        b = np.where(j1 >= 0, s["oi"][np.maximum(j1, 0)], np.nan)
        with np.errstate(all="ignore"):
            doi = np.log(a) - np.log(b)
        stale = (j0 < 0) | (t_dec - s["oi_kn"][np.maximum(j0, 0)] > 2 * C.DAY)
        doi[stale | ~np.isfinite(doi)] = np.nan
    else:
        doi = np.full(n, np.nan)
    rows["doi"] = doi
    rows["doi_na"] = ~np.isfinite(doi)
    fb = first_bar if first_bar is not None else int(G[0]) * C.DAY
    rows["lage"] = np.log1p(np.maximum(G * C.DAY - fb, 0) / C.DAY)
    rows["lage_cens"] = np.full(n, bool((0 <= fb - C.LAKE_START < 7 * C.DAY) or (0 <= fb - C.BY1H_START < 7 * C.DAY)))
    rows["first_f"] = np.full(n, g0)
    df = pl.DataFrame(rows)
    elig = ((pl.col("D") - pl.col("first_f") >= 90) & (pl.col("obs90") >= 60) & (pl.col("obs7") >= 5) & pl.col("bar_prev")
            & (pl.col("obs_tgt") >= 1))
    return df.filter(elig).drop("first_f"), daily


def build() -> dict:
    from ai_trader.research.life.data import tradfi_symbols

    tf = tradfi_symbols()
    fb = first_bars()
    lk = _lake()
    panels, dailies, meta = [], [], {"lake23": 0, "broad": 0, "skipped_tradfi": 0, "skipped_nodata": 0}
    for sym in C.LAKE23:
        s = lake_source(sym, lk)
        h1 = lk.read_asof("bars", C.AS_OF, symbols=[sym], filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["event_ts"])
        f0 = int(_ms(h1["event_ts"]).min())
        p, d = perp_rows(sym, s, min(f0, fb.get(sym, f0)), True)
        if p.height:
            panels.append(p)
            dailies.append(d)
            meta["lake23"] += 1
        del s, h1
    gc.collect()
    for pf in sorted(ALTF.glob("*.parquet")):
        sym = pf.stem
        if sym in C.LAKE23:
            continue
        if sym in tf:
            meta["skipped_tradfi"] += 1
            continue
        s = broad_source(sym)
        if s is None:
            meta["skipped_nodata"] += 1
            continue
        p, d = perp_rows(sym, s, fb.get(sym), False)
        if p.height:
            panels.append(p)
            dailies.append(d)
            meta["broad"] += 1
    P = pl.concat(panels, how="vertical_relaxed")
    Dd = pl.concat(dailies, how="vertical_relaxed")
    P.write_parquet(C.out("panel.parquet"))
    Dd.write_parquet(C.out("daily.parquet"))
    seg = C.seg_day(P["D"].to_numpy())
    meta.update({"coin_origins": P.height, "IS": int((seg == "IS").sum()), "HO": int((seg == "HO").sum()), "daily_rows": Dd.height,
                 "built": datetime.now(UTC).isoformat(timespec="seconds")})
    C.save("data_meta.json", meta)
    return meta


if __name__ == "__main__":
    print(build(), flush=True)
