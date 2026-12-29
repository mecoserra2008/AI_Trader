"""H-SCALE-2 impact calibration on flow_3s (block SCALE, H-SCALE-2 `calibration`). Heavy: run alone in a heavy governor slot.

Per UTC day (forward_tests._DayPartition, Lake.read_asof at AS_OF, 8 symbols per call, MAX_LAG_S filter), per CAL symbol on
the day's 3 s grid: q = buy - sell notional, pre-trade depth D(t-1) (D100 / D25), sigma_1m from the 60 complete minutes
before the candle's minute, y_k = sign(q) (ln mid_{t+k} - ln mid_{t-1}) / sigma_1m for k = 0, 20, 100, x = |q| / D(t-1).
Bin sums per (day, symbol, band, k, subset, bin) go to data/research/scale/f3/<day>.parquet (subset 'all' and 'as1' =
H-AS1 event candles, |OFI z| >= 2 on a trailing 1,200-candle window). Nothing rereads 3 s data later.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1600 --slots heavy --threads 1 --name scale_f3 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.scale.f3 [extract|pit]
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.scale import common as C

F3 = C.OUT / "f3"
S3 = 3000
NSLOT = 28_800
KS = (0, 20, 100)
BANDS = ("100", "25")
EDGES_LO, EDGES_STEP, NBIN = -7.0, 0.25, 32
COLS = ["symbol", "event_ts", "buy_notional", "sell_notional", "mid", "ofi", "book_cov", "book_span_bps", "depth_bid_25",
        "depth_ask_25", "depth_bid_100", "depth_ask_100", "known_ts"]
MAX_LAG_S = 60.0


def bin_of(x: np.ndarray) -> np.ndarray:
    b = np.floor((np.log10(x) - EDGES_LO) / EDGES_STEP).astype(np.int64)
    return np.clip(b, 0, NBIN - 1)


def roll_mean_sd(x: np.ndarray, w: int, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Trailing mean / sd over x[t-w .. t-1], NaN ignored (= untested2.flow3s.roll_stats)."""
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0)
    c1 = np.r_[0.0, np.cumsum(v)]
    c2 = np.r_[0.0, np.cumsum(v * v)]
    cn = np.r_[0, np.cumsum(ok)]
    i = np.arange(len(x))
    a = np.maximum(i - w, 0)
    k = cn[i] - cn[a]
    s1 = c1[i] - c1[a]
    s2 = c2[i] - c2[a]
    with np.errstate(all="ignore"):
        mu = s1 / k
        var = (s2 - k * mu * mu) / (k - 1)
    sd = np.sqrt(np.maximum(var, 0))
    bad = k < min_n
    return np.where(bad, np.nan, mu), np.where(bad, np.nan, sd)


def sigma_1m(mid: np.ndarray, ok_mid: np.ndarray) -> np.ndarray:
    """Per slot: RMS of 1-minute log mid returns over the 60 complete minutes before the slot's minute (>= 45 valid)."""
    nmin = NSLOT // 20
    me = np.where(ok_mid[19::20], mid[19::20], np.nan)           # minute-end mids
    lr = np.full(nmin, np.nan)
    lr[1:] = np.log(me[1:]) - np.log(me[:-1])
    ok = np.isfinite(lr)
    v2 = np.where(ok, lr * lr, 0.0)
    c2 = np.r_[0.0, np.cumsum(v2)]
    cn = np.r_[0, np.cumsum(ok)]
    j = np.arange(nmin)
    a = np.maximum(j - 60, 0)
    k = cn[j] - cn[a]
    with np.errstate(all="ignore"):
        s = np.sqrt((c2[j] - c2[a]) / k)
    s = np.where((k >= 45) & (s > 0), s, np.nan)
    return np.repeat(s, 20)


def grid(df: pl.DataFrame, day0_ms: int) -> dict[str, np.ndarray]:
    i = ((df["event_ts"].dt.epoch("ms").to_numpy() - day0_ms) // S3).astype(np.int64)
    keep = (i >= 0) & (i < NSLOT)
    i = i[keep]
    out = {}
    for c in COLS[2:-1]:
        a = np.full(NSLOT, np.nan)
        a[i] = df[c].cast(pl.Float64).fill_null(np.nan).to_numpy()[keep]
        out[c] = a
    return out


def symbol_bins(g: dict[str, np.ndarray]) -> list[tuple]:
    mid, cov, span = g["mid"], g["book_cov"], g["book_span_bps"]
    ok_mid = np.isfinite(mid) & (mid > 0)
    lm = np.where(ok_mid, np.log(np.where(ok_mid, mid, 1.0)), np.nan)
    q = g["buy_notional"] - g["sell_notional"]
    sig = sigma_1m(mid, ok_mid & (cov >= 0.5))
    # H-AS1 event flag (untested2.flow3s.as1 definition)
    ofi_v = np.where(cov >= 0.5, g["ofi"], np.nan)
    mu, sd = roll_mean_sd(ofi_v, 1200, 600)
    with np.errstate(all="ignore"):
        z = (ofi_v - mu) / sd
    as1 = np.isfinite(z) & (np.abs(z) >= 2) & (sd > 0) & (ofi_v != 0)
    t = np.arange(1, NSLOT)
    base = (ok_mid[t - 1] & ok_mid[t] & (cov[t - 1] >= 0.9) & (cov[t] >= 0.9) & np.isfinite(q[t]) & (q[t] != 0) & np.isfinite(sig[t]))
    rows = []
    for band in BANDS:
        db = g[f"depth_bid_{band}"] + g[f"depth_ask_{band}"]
        dok = np.isfinite(db) & (db > 0) & (span >= float(band)) & (cov >= 0.9)
        for k in KS:
            tk = t + k
            inr = tk < NSLOT
            tt = t[inr]
            m = base[inr] & dok[tt - 1] & ok_mid[tt + k]
            ti = tt[m]
            if len(ti) == 0:
                continue
            s = np.sign(q[ti])
            mv = lm[ti + k] - lm[ti - 1]
            y = s * mv / sig[ti]
            bp = s * mv * 1e4
            x = np.abs(q[ti]) / db[ti - 1]
            b = bin_of(x)
            for sub, msk in (("all", np.ones(len(ti), bool)), ("as1", as1[ti])):
                if not msk.any():
                    continue
                bb = b[msk]
                n = np.bincount(bb, minlength=NBIN)
                sy = np.bincount(bb, y[msk], NBIN)
                syy = np.bincount(bb, y[msk] ** 2, NBIN)
                sx = np.bincount(bb, x[msk], NBIN)
                ssx = np.bincount(bb, np.sqrt(x[msk]), NBIN)
                sbp = np.bincount(bb, bp[msk], NBIN)
                for j in np.flatnonzero(n):
                    rows.append((band, k, sub, int(j), int(n[j]), float(sy[j]), float(syy[j]), float(sx[j]), float(ssx[j]), float(sbp[j])))
    return rows


def extract(days: list[date] | None = None) -> dict:
    from ai_trader.research.forward_tests import _DayPartition, _flow_lake

    F3.mkdir(parents=True, exist_ok=True)
    lake = _flow_lake(None, "256MB")
    lake.con.execute("SET threads = 1")
    log = []
    t0 = time.time()
    syms = list(C.CAL)
    for day in days or C.days():
        p = F3 / f"{day.isoformat()}.parquet"
        if p.is_file():
            continue
        d0 = datetime.combine(day, datetime.min.time(), tzinfo=UTC)
        part = _DayPartition(lake, d0)
        if not part.exists():
            log.append({"day": day.isoformat(), "rows3": 0})
            continue
        out, n3, kmax = [], 0, None
        for i in range(0, len(syms), 8):
            df = part.read_asof("flow_3s", C.AS_OF, symbols=syms[i:i + 8], start=d0, end=d0 + timedelta(days=1),
                                filters={"venue": "bybit", "category": "linear"}, columns=COLS)
            if df.height == 0:
                continue
            df = df.filter(pl.col("known_ts") <= pl.col("event_ts") + timedelta(seconds=3 + MAX_LAG_S))
            k = df["known_ts"].max()
            kmax = k if kmax is None or k > kmax else kmax
            n3 += df.height
            for (s,), gdf in df.partition_by("symbol", as_dict=True).items():
                gdf = gdf.sort("event_ts").unique("event_ts", keep="last", maintain_order=True)
                for r in symbol_bins(grid(gdf, C.ms(d0))):
                    out.append((day, s, *r))
            del df
        if kmax is not None and kmax > C.AS_OF:
            raise RuntimeError("look-ahead: known_ts > AS_OF")
        fr = pl.DataFrame(out, schema=["day", "symbol", "band", "k", "subset", "bin", "n", "sy", "syy", "sx", "ssx", "sbp"], orient="row")
        tmp = C.guard(F3 / f"{day.isoformat()}.parquet.part")
        fr.write_parquet(tmp)
        tmp.replace(p)
        log.append({"day": day.isoformat(), "rows3": n3, "bin_rows": fr.height, "kmax": str(kmax)})
        print(json.dumps(log[-1]), f"{time.time() - t0:.0f}s", flush=True)
    prev = C.load("f3_log.json") if (C.OUT / "f3_log.json").is_file() else []
    C.save("f3_log.json", prev + log)
    return {"days": len(log), "secs": time.time() - t0}


def pit(n: int = 12) -> dict:
    """D-SCALE-0 (d) for flow_3s: random CAL candles, day-partition read vs whole-glob Lake.read_asof."""
    from ai_trader.research.forward_tests import _DayPartition, _flow_lake

    lake = _flow_lake(None, "512MB")
    lake.con.execute("SET threads = 1")
    rng = np.random.default_rng(C.SEED + 3)
    dl = [d for d in C.days() if (F3 / f"{d.isoformat()}.parquet").is_file()]
    res = []
    for _ in range(n):
        day = dl[int(rng.integers(len(dl)))]
        s = C.CAL[int(rng.integers(len(C.CAL)))]
        d0 = datetime.combine(day, datetime.min.time(), tzinfo=UTC)
        a = _DayPartition(lake, d0).read_asof("flow_3s", C.AS_OF, symbols=[s], start=d0, end=d0 + timedelta(days=1),
                                               filters={"venue": "bybit", "category": "linear"}, columns=COLS)
        if a.height == 0:
            continue
        r = a.row(int(rng.integers(a.height)), named=True)
        w = lake.read_asof("flow_3s", C.AS_OF, symbols=[s], start=r["event_ts"], end=r["event_ts"] + timedelta(seconds=3),
                           filters={"venue": "bybit", "category": "linear"}, columns=COLS)
        wr = w.row(0, named=True) if w.height else {}
        eq = bool(w.height == 1 and all((r[c] == wr[c]) or (r[c] is None and wr[c] is None) for c in COLS))
        res.append({"symbol": s, "ts": str(r["event_ts"]), "equal": eq})
        del a, w
    out = {"checks": res, "pass": bool(len(res) >= 10 and all(x["equal"] for x in res))}
    C.save("d0_pit_f3.json", out)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "extract"
    if cmd == "extract":
        ds = None
        if "--days" in sys.argv:
            ds = [date.fromisoformat(x) for x in sys.argv[sys.argv.index("--days") + 1].split(",")]
        print(extract(ds))
    elif cmd == "pit":
        print(pit())
