"""SHMM data: point-in-time panels for the drift-skewed grid study (block SHMM in research/hypotheses.yaml).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.shmm_data listing   -> data/research/shmm/listing.json
    ... daily      -> data/research/shmm/daily.parquet   (token-day: close, RV_1d, turnover, OI, tier)
    ... weeks      -> data/research/shmm/weeks.parquet   (token-week VR(16) on 15m trade bars, Lo-MacKinlay z*)
    ... weeks_mid  -> data/research/shmm/weeks_mid.parquet (HO token-weeks on the lake flow_1m book mid)
    ... oi4h       -> data/research/shmm/oi4h.parquet    (4h buckets: d ln OI, r_4h, lagged sds, cascade flag)

Reuses the ALTWK universe (778 Bybit USDT crypto perps incl. 276 delisted), its 15m klines, 4h OI and funding, and the
DCX PIT tiers (data/research/dcx/tiers.npz; code 4 = alt rank 29-98, 5 = 99+, 6 = rank 99+ in the Innovation Zone).
Point in time: a 15m kline is final at its close; a 4h OI bucket (ts = start) is known at ts + 4 h; funding at settlement.
No bulk download: the only network calls are one public daily kline per perp launched before 2024-12-01 (listing price).
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import altwk_data as A

ROOT = A.ROOT
OUT = ROOT / "data" / "research" / "shmm"
K15 = A.RAW / "k15"
K5 = ROOT / "data" / "research" / "dcx" / "raw" / "k5"
TIERS = ROOT / "data" / "research" / "dcx" / "tiers.npz"
M15 = 900_000
H4 = 14_400_000
DAY = 86_400_000
DAY0_MS = int(datetime(2024, 12, 1, tzinfo=UTC).timestamp() * 1000)
CUT_MS = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
CUT_DAY = (CUT_MS - DAY0_MS) // DAY                     # 577
IS_START_DAY = (int(datetime(2025, 1, 1, tzinfo=UTC).timestamp() * 1000) - DAY0_MS) // DAY
HI_MS = int(datetime(2026, 12, 18, 21, 0, tzinfo=UTC).timestamp() * 1000)
EXCL = {"BTCUSDT", "ETHUSDT", "ETHBTCUSDT", "SPYUSDT"}
SEED = 20261220


def seg_of_day(d: int | np.ndarray) -> np.ndarray:
    return np.where(np.asarray(d) >= CUT_DAY, "clean_holdout", "llm_in_sample")


def week_of_day(d: np.ndarray | int) -> np.ndarray:
    """ISO week index: day 1 = Monday 2024-12-02 -> week 0."""
    return (np.asarray(d) - 1) // 7


def tiers() -> tuple[np.ndarray, list[str], np.ndarray]:
    z = np.load(TIERS, allow_pickle=True)
    return z["codes"], [str(s) for s in z["symbols"]], z["innov"]


def universe() -> dict[str, dict]:
    u = A.universe()["symbols"]
    return {s: r for s, r in u.items() if s not in EXCL}


def symbols() -> list[str]:
    _, syms, _ = tiers()
    u = universe()
    out = [s for s in syms if s in u and s not in EXCL]
    A.refuse_spy(out)
    return out


def load_k15(sym: str) -> pl.DataFrame | None:
    p = K15 / f"{sym}.parquet"
    if not p.exists():
        return None
    d = pl.read_parquet(p).filter(pl.col("ts") + M15 <= HI_MS).unique("ts").sort("ts")
    d = d.filter((pl.col("close") > 0) & (pl.col("high") > 0) & (pl.col("low") > 0) & (pl.col("open") > 0))
    return d if d.height else None


def grid15(d: pl.DataFrame) -> dict[str, np.ndarray]:
    """Complete 15m grid from the first to the last bar; missing bars carry the previous close and volume 0."""
    ts = d["ts"].to_numpy()
    t0, t1 = int(ts[0]), int(ts[-1])
    n = (t1 - t0) // M15 + 1
    idx = ((ts - t0) // M15).astype(np.int64)
    c = np.full(n, np.nan)
    c[idx] = d["close"].to_numpy()
    h = np.full(n, np.nan)
    h[idx] = d["high"].to_numpy()
    lo = np.full(n, np.nan)
    lo[idx] = d["low"].to_numpy()
    o = np.full(n, np.nan)
    o[idx] = d["open"].to_numpy()
    v = np.zeros(n)
    v[idx] = d["volume"].to_numpy()
    tv = np.zeros(n)
    tv[idx] = d["turnover"].to_numpy()
    # forward-fill prices of missing bars
    ok = np.isfinite(c)
    fi = np.where(ok, np.arange(n), 0)
    np.maximum.accumulate(fi, out=fi)
    c = c[fi]
    h = np.where(np.isfinite(h), h, c)
    lo = np.where(np.isfinite(lo), lo, c)
    o = np.where(np.isfinite(o), o, c)
    return {"ts": t0 + np.arange(n, dtype=np.int64) * M15, "o": o, "h": h, "l": lo, "c": c, "v": v, "tv": tv}


def load_oi(sym: str) -> pl.DataFrame | None:
    p = A.RAW / "oi" / f"{sym}.parquet"
    if not p.exists():
        return None
    d = pl.read_parquet(p).filter(pl.col("oi") > 0).unique("ts").sort("ts")
    return d if d.height else None


def load_funding(sym: str) -> pl.DataFrame | None:
    p = A.RAW / "funding" / f"{sym}.parquet"
    if not p.exists():
        return None
    d = pl.read_parquet(p).unique("ts").sort("ts")
    return d if d.height else None


# ------------------------------------------------------------------ listing prices (small public REST)


def listing() -> dict:
    """P_listing: open of the first Bybit daily kline at launchTime (perps launched before START), else the first 15m open."""
    path = OUT / "listing.json"
    have = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    u = universe()
    for s in symbols():
        if s in have:
            continue
        r = u[s]
        if r["launch_ms"] >= A.START_MS:
            d = load_k15(s)
            if d is None:
                continue
            have[s] = {"p": float(d["open"][0]), "ms": int(d["ts"][0]), "src": "k15"}
        else:
            try:
                res = A.get("/v5/market/kline", {"category": "linear", "symbol": s, "interval": "D",
                                                  "start": int(r["launch_ms"]) - DAY, "end": int(r["launch_ms"]) + 6 * DAY, "limit": 7})["list"]
            except RuntimeError as e:
                print("fail", s, e)
                continue
            if not res:
                continue
            first = min(res, key=lambda x: int(x[0]))
            have[s] = {"p": float(first[1]), "ms": int(first[0]), "src": "rest_D"}
        if len(have) % 50 == 0:
            path.write_text(json.dumps(have), encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(have), encoding="utf-8")
    return have


# ------------------------------------------------------------------ daily panel


def daily() -> pl.DataFrame:
    codes, tsyms, _ = tiers()
    tix = {s: i for i, s in enumerate(tsyms)}
    rows = []
    for k, s in enumerate(symbols()):
        d = load_k15(s)
        if d is None or d.height < 200:
            continue
        g = grid15(d)
        c, v, tv = g["c"], g["v"], g["tv"]
        r = np.diff(np.log(c), prepend=np.nan)
        day = (g["ts"] - DAY0_MS) // DAY
        r[0] = np.nan
        df = pl.DataFrame({"day": day, "r2": r ** 2, "traded": (v > 0).astype(np.int8), "tv": tv, "c": c, "o": g["o"]})
        agg = (df.group_by("day").agg(rv=pl.col("r2").sum(), nr=pl.col("r2").is_not_nan().sum(), ntr=pl.col("traded").sum(),
                                      turn=pl.col("tv").sum(), close=pl.col("c").last(), open=pl.col("o").first(), nb=pl.len())
               .sort("day"))
        oi = load_oi(s)
        dd = agg["day"].to_numpy()
        oi_eod = np.full(len(dd), np.nan)
        if oi is not None:
            ots, ov = oi["ts"].to_numpy(), oi["oi"].to_numpy()
            # bucket known at ts + 4 h; the last bucket known by the day end has ts <= day_end - 4 h
            day_end = DAY0_MS + (dd + 1) * DAY
            j = np.searchsorted(ots, day_end - H4, side="right") - 1
            ok = j >= 0
            oi_eod[ok] = ov[j[ok]]
            stale = ok & (day_end - H4 - ots[np.maximum(j, 0)] > DAY)
            oi_eod[stale] = np.nan
        i = tix[s]
        tier = np.where((dd >= 0) & (dd < codes.shape[1]), codes[i, np.clip(dd, 0, codes.shape[1] - 1)], 0)
        rows.append(agg.with_columns(symbol=pl.lit(s), oi=pl.Series(oi_eod), tier=pl.Series(tier.astype(np.int8))))
        if k % 100 == 0:
            print("daily", k, s, flush=True)
    out = pl.concat(rows).filter(pl.col("day") >= 0)
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_parquet(OUT / "daily.parquet")
    return out


# ------------------------------------------------------------------ variance ratio (Lo-MacKinlay 1988)


def vr_lomac(x: np.ndarray, q: int) -> tuple[float, float]:
    """Overlapping VR(q) with the unbiased variance estimators and the heteroskedasticity-robust z*."""
    x = np.asarray(x, dtype=float)
    T = len(x)
    if T < 4 * q:
        return np.nan, np.nan
    mu = x.mean()
    e = x - mu
    s2a = (e @ e) / (T - 1)
    if s2a <= 0:
        return np.nan, np.nan
    cs = np.concatenate([[0.0], np.cumsum(x)])
    sq = cs[q:] - cs[:-q]                     # T - q + 1 overlapping q-sums
    m = q * (T - q + 1) * (1 - q / T)
    s2c = np.sum((sq - q * mu) ** 2) / m
    vr = s2c / s2a
    e2 = e ** 2
    den = (e2.sum()) ** 2
    theta = 0.0
    for j in range(1, q):
        dj = T * np.sum(e2[j:] * e2[:-j]) / den
        theta += (2.0 * (q - j) / q) ** 2 * dj
    z = math.sqrt(T) * (vr - 1) / math.sqrt(theta) if theta > 0 else np.nan     # z* = sqrt(nq) (VR - 1) / sqrt(theta)
    return float(vr), float(z)


def weeks() -> pl.DataFrame:
    codes, tsyms, _ = tiers()
    tix = {s: i for i, s in enumerate(tsyms)}
    rows = []
    for k, s in enumerate(symbols()):
        d = load_k15(s)
        if d is None or d.height < 700:
            continue
        g = grid15(d)
        ts, c, v = g["ts"], g["c"], g["v"]
        lc = np.log(c)
        day = (ts - DAY0_MS) // DAY
        wk = week_of_day(day)
        # a week = 672 bars from Monday 00:00 UTC; return of bar k = lc[k] - lc[k-1]
        i = tix[s]
        for w in np.unique(wk):
            if w < 0:
                continue
            m0 = DAY0_MS + (1 + 7 * int(w)) * DAY
            a = (m0 - int(ts[0])) // M15
            if a < 1 or a + 672 > len(ts):
                continue
            mon = 1 + 7 * int(w)
            if mon >= codes.shape[1] or codes[i, mon] not in (4, 5, 6):
                continue
            ntr = int((v[a:a + 672] > 0).sum())
            if ntr < 0.9 * 672:
                continue
            x = lc[a:a + 672] - lc[a - 1:a + 671]
            vr, z = vr_lomac(x, 16)
            vr4, z4 = vr_lomac(x[: (len(x) // 4) * 4].reshape(-1, 4).sum(1), 4)    # VR(4h / 1h) on hourly returns
            rows.append({"symbol": s, "week": int(w), "mon_day": mon, "tier": int(codes[i, mon]), "ntr": ntr, "vr": vr, "z": z,
                         "vr4h1h": vr4, "z4h1h": z4, "sd15": float(np.std(x, ddof=1)), "tick_rel": float(_tick(s) / c[a]),
                         "close0": float(c[a - 1])})
        if k % 100 == 0:
            print("weeks", k, s, len(rows), flush=True)
    out = pl.DataFrame(rows).with_columns(sigma_1h=2 * pl.col("sd15"), seg=pl.Series(seg_of_day(np.array([r["mon_day"] for r in rows]))),
                                          src=pl.lit("trade15m"))
    out.write_parquet(OUT / "weeks.parquet")
    return out


_TICKS: dict[str, float] = {}


def _tick(sym: str) -> float:
    if not _TICKS:
        for s, r in universe().items():
            try:
                _TICKS[s] = float(r.get("tick") or "nan")
            except ValueError:
                _TICKS[s] = np.nan
    return _TICKS.get(sym, np.nan)


def weeks_mid() -> pl.DataFrame:
    """HO token-weeks on the lake flow_1m book mid sampled at the 15m grid (>= 90 % of the week's minutes present)."""
    import duckdb

    codes, tsyms, _ = tiers()
    tix = {s: i for i, s in enumerate(tsyms)}
    con = duckdb.connect()
    con.execute("SET threads TO 2")
    glob = str(ROOT / "data" / "lake" / "flow_1m" / "venue=bybit" / "category=linear" / "date=*" / "*.parquet").replace("\\", "/")
    con.execute("SET memory_limit = '600MB'")
    t_lo = int(datetime(2026, 11, 9, tzinfo=UTC).timestamp() * 1000)
    # mid of the last minute bar ending at or before each 15m boundary b x 15 min, and the minute count per bucket
    q = (f"select symbol, (epoch_ms(event_ts) + 60000 + 899999) // 900000 as b, arg_max(mid, event_ts) as mid, count(*) as nm "
         f"from read_parquet('{glob}', hive_partitioning=1) where mid > 0 and epoch_ms(event_ts) >= {t_lo - 900000} group by 1, 2")
    d = pl.from_arrow(con.sql(q).to_arrow_table()).sort(["symbol", "b"])
    rows = []
    for (s,), g in d.group_by(["symbol"], maintain_order=True):
        if s not in tix or s in EXCL:
            continue
        bb, mid, nm = g["b"].to_numpy(), g["mid"].to_numpy(), g["nm"].to_numpy()
        i = tix[s]
        for w in range(int(week_of_day((t_lo - DAY0_MS) // DAY)), int(week_of_day((HI_MS - DAY0_MS) // DAY)) + 1):
            mon = 1 + 7 * int(w)
            m0 = DAY0_MS + mon * DAY
            if m0 + 7 * DAY > HI_MS or mon >= codes.shape[1] or codes[i, mon] not in (4, 5, 6):
                continue
            b0 = m0 // M15
            sel = (bb > b0) & (bb <= b0 + 672)
            if nm[sel].sum() < 0.9 * 7 * 1440:
                continue
            grid = np.arange(b0, b0 + 673)
            j = np.searchsorted(bb, grid, side="right") - 1
            if (j < 0).any():
                continue
            x = np.diff(np.log(mid[j]))
            vr, z = vr_lomac(x, 16)
            rows.append({"symbol": s, "week": int(w), "mon_day": mon, "tier": int(codes[i, mon]), "nmin": int(nm[sel].sum()), "vr": vr, "z": z,
                         "sd15": float(np.std(x, ddof=1)), "vr_trade_same": np.nan})
        # descriptive window (not in any verdict): 2026-12-09 .. 12-18, the only stretch where the collector ran >= 90 % of
        # the minutes for every symbol (no full ISO week qualifies); mid VR vs trade-bar VR on the same 864 bars
        w0 = int(datetime(2026, 12, 9, tzinfo=UTC).timestamp() * 1000)
        b0, nb_ = w0 // M15, 864
        sel = (bb > b0) & (bb <= b0 + nb_)
        di = (w0 - DAY0_MS) // DAY
        if nm[sel].sum() >= 0.9 * nb_ * 15 and di < codes.shape[1] and codes[i, di] in (4, 5, 6):
            j = np.searchsorted(bb, np.arange(b0, b0 + nb_ + 1), side="right") - 1
            if not (j < 0).any():
                x = np.diff(np.log(mid[j]))
                vr, z = vr_lomac(x, 16)
                kd = load_k15(s)
                vr_t = np.nan
                if kd is not None:
                    gk = grid15(kd)
                    a = (b0 * M15 - int(gk["ts"][0])) // M15
                    if a >= 1 and a + nb_ <= len(gk["ts"]):
                        lc = np.log(gk["c"])
                        vr_t, _ = vr_lomac(lc[a:a + nb_] - lc[a - 1:a + nb_ - 1], 16)
                rows.append({"symbol": s, "week": -1, "mon_day": int(di), "tier": int(codes[i, di]), "nmin": int(nm[sel].sum()), "vr": vr, "z": z,
                             "sd15": float(np.std(x, ddof=1)), "vr_trade_same": float(vr_t)})
    out = pl.DataFrame(rows).with_columns(sigma_1h=2 * pl.col("sd15"), seg=pl.lit("clean_holdout"),
                                          src=pl.when(pl.col("week") >= 0).then(pl.lit("flow1m_mid")).otherwise(pl.lit("mid_window_descriptive")))
    out.write_parquet(OUT / "weeks_mid.parquet")
    return out


# ------------------------------------------------------------------ 4h OI buckets and cascades


def oi4h() -> pl.DataFrame:
    codes, tsyms, _ = tiers()
    tix = {s: i for i, s in enumerate(tsyms)}
    rows = []
    for k, s in enumerate(symbols()):
        oi = load_oi(s)
        d = load_k15(s)
        if oi is None or d is None or oi.height < 60:
            continue
        g = grid15(d)
        ots, ov = oi["ts"].to_numpy(), oi["oi"].to_numpy()
        # keep consecutive buckets only
        dl = np.full(len(ots), np.nan)
        cons = np.diff(ots) == H4
        dl[1:][cons] = np.diff(np.log(ov))[cons]
        # 4h log return over the bucket [ts, ts + 4h) from 15m closes: ln c(ts + 4h - 15m) - ln c(ts - 15m)
        cts = g["ts"]
        lc = np.log(g["c"])
        ia = (ots - M15 - cts[0]) // M15
        ib = (ots + H4 - M15 - cts[0]) // M15
        okr = (ia >= 0) & (ib < len(cts))
        r4 = np.full(len(ots), np.nan)
        r4[okr] = lc[ib[okr]] - lc[ia[okr]]
        # trailing, lagged sds (known before the bucket closes): OI 90 d (>= 30 d of buckets), returns 30 d (>= 20 d)
        sd_oi = pl.Series(dl).shift(1).rolling_std(window_size=540, min_samples=180).to_numpy()
        sd_r = pl.Series(r4).shift(1).rolling_std(window_size=180, min_samples=120).to_numpy()
        casc = (dl < -3 * sd_oi) & (np.abs(r4) > 2 * sd_r)
        day = (ots - DAY0_MS) // DAY
        i = tix[s]
        tier = np.where((day >= 0) & (day < codes.shape[1]), codes[i, np.clip(day, 0, codes.shape[1] - 1)], 0)
        rows.append(pl.DataFrame({"symbol": s, "ts": ots, "day": day, "oi": ov, "dloi": dl, "r4": r4, "sd_oi": sd_oi, "sd_r": sd_r,
                                  "casc": casc & np.isfinite(sd_oi) & np.isfinite(sd_r), "tier": tier.astype(np.int8)}))
        if k % 100 == 0:
            print("oi4h", k, s, flush=True)
    out = pl.concat(rows).filter(pl.col("day") >= 0)
    out.write_parquet(OUT / "oi4h.parquet")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["listing", "daily", "weeks", "weeks_mid", "oi4h", "all"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("listing", "all"):
        print(len(listing()))
    if a.cmd in ("daily", "all"):
        print(daily().shape)
    if a.cmd in ("weeks", "all"):
        print(weeks().shape)
    if a.cmd in ("weeks_mid", "all"):
        print(weeks_mid().shape)
    if a.cmd in ("oi4h", "all"):
        print(oi4h().shape)


if __name__ == "__main__":
    main()
