"""DCXT Part A data: the Bybit TradFi-perp universe, 5m / 1m klines, funding, the TradFi spread model, sessions and tiers.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcxt_data universe     -> data/research/dcxt/universe.json
    ... download k5 | funding | k1                                                    -> data/research/dcxt/raw/<kind>/<SYM>.parquet
    ... spread                                                                         -> data/research/dcxt/spread_model.json
    ... tiers                                                                          -> data/research/dcxt/tiers.npz
    ... sess                                                                           -> data/research/dcxt/raw/<k5s|k1s>/<SYM>.parquet

Registered in research/hypotheses_pending/DCXT.yaml. Universe = Bybit linear USDT perps with symbolType stock / ETF /
commodity / forex (Trading or Closed); anything containing "SPY" is refused. Public endpoints only, no keys.
Sessions: a source bar is in session iff its whole interval lies inside the underlying's registered session.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from ai_trader.research import altwk_data as A
from ai_trader.research import dcx_data as X
from ai_trader.research.tradfi_session_study import NYSE_EARLY_CLOSES, NYSE_HOLIDAYS

OUT = A.ROOT / "data" / "research" / "dcxt"
RAW = OUT / "raw"
TYPES = {"stock", "etf", "commodity", "forex"}
HI_MS = X.HI_MS                                           # 2026-12-18 21:00 UTC (Friday US close), as DCX
DAY = 86_400_000
DAY0 = datetime(2026, 3, 9, tzinfo=UTC)                   # first TradFi listing (XAUUSDT / XAGUSDT)
DAY0_MS = int(DAY0.timestamp() * 1000)
START_MS = int(datetime(2026, 3, 12, tzinfo=UTC).timestamp() * 1000)
CUTOFF_MS = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
N_DAYS = (HI_MS - DAY0_MS) // DAY + 1
TIER_EDGES = (5, 15, 40)                                  # ranks 1-5 TT1, 6-15 TT2, 16-40 TT3, 41+ TT4
NY, SEOUL, HK, SH = ZoneInfo("America/New_York"), ZoneInfo("Asia/Seoul"), ZoneInfo("Asia/Hong_Kong"), ZoneInfo("Asia/Shanghai")
SNAPSHOT = A.OUT / "tickers_20261218T2107.json"


def refuse_spy(symbols) -> list[str]:
    bad = [s for s in symbols if "SPY" in s.upper()]
    if bad:
        raise ValueError(f"SPY is never used: {bad}")
    return list(symbols)


# ------------------------------------------------------------------ universe


def build_universe() -> dict:
    rows = {}
    for st in ("Trading", "Closed"):
        for i in A.instruments(st if st == "Closed" else None):
            t = (i.get("symbolType") or "").lower()
            s = i["symbol"]
            if t not in TYPES or i.get("contractType") != "LinearPerpetual" or i.get("quoteCoin") != "USDT" or "SPY" in s.upper():
                continue
            if i.get("isPreListing") or s in rows:
                continue
            launch = int(i.get("launchTime") or 0)
            dl = int(i.get("deliveryTime") or 0)
            end = dl if (i["status"] != "Trading" and dl > 0) else HI_MS
            if launch >= HI_MS - 3 * DAY:
                continue
            rows[s] = {"symbol": s, "type": t, "status": i["status"], "region": i.get("marketRegion") or "",
                       "underlying": i.get("underlyingTicker") or "", "launch_ms": launch, "end_ms": min(end, HI_MS),
                       "tick": i["priceFilter"]["tickSize"], "funding_interval_min": int(i.get("fundingInterval") or 480)}
    refuse_spy(rows)
    u = {"as_of": datetime.now(UTC).isoformat(), "n": len(rows), "symbols": dict(sorted(rows.items()))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "universe.json").write_text(json.dumps(u, indent=1), encoding="utf-8")
    print(f"universe: {len(rows)} TradFi perps")
    return u


def universe() -> dict:
    return json.loads((OUT / "universe.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ downloads


def _one(kind: str, r: dict) -> tuple[str, int]:
    sym = r["symbol"]
    p = RAW / kind / f"{sym}.parquet"
    if p.exists() and p.stat().st_size > 0:
        return sym, -1
    lo, hi = r["launch_ms"], r["end_ms"]
    if kind == "funding":
        d = A.funding(sym, lo, hi)
    else:
        d = X.kline(sym, lo, hi, X.M1 if kind == "k1" else X.M5) if hi > lo else pl.DataFrame(schema=X.SCHEMA)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    d.write_parquet(tmp)
    tmp.replace(p)
    return sym, d.height


def download(kind: str, threads: int = 6, symbols: list[str] | None = None) -> None:
    u = universe()["symbols"]
    rows = [u[s] for s in (symbols or list(u))]
    refuse_spy([r["symbol"] for r in rows])
    log = OUT / f"download_{kind}.log"
    t0, n = time.time(), 0
    with ThreadPoolExecutor(threads) as ex, log.open("a", encoding="utf-8") as lg:
        futs = {ex.submit(_one, kind, r): r["symbol"] for r in rows}
        for fu in as_completed(futs):
            n += 1
            try:
                s, h = fu.result()
                lg.write(f"{datetime.now(UTC):%H:%M:%S} {n}/{len(rows)} {s} {h}\n")
            except Exception as e:  # noqa: BLE001 - logged, retried on the next run
                lg.write(f"{datetime.now(UTC):%H:%M:%S} {n}/{len(rows)} {futs[fu]} ERROR {e!r}\n")
            lg.flush()
    print(f"{kind}: {n} symbols in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ spread model (registered: 2026-12-18 21:07 UTC snapshot)


def spread_model() -> dict:
    u = universe()["symbols"]
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    xs, ys, names = [], [], []
    for t in snap["list"]:
        s = t["symbol"]
        if s not in u:
            continue
        b, a, tv = float(t.get("bid1Price") or 0), float(t.get("ask1Price") or 0), float(t.get("turnover24h") or 0)
        if b <= 0 or a <= b or tv <= 1000:
            continue
        xs.append(np.log(tv))
        ys.append(np.log((a - b) / ((a + b) / 2) * 1e4))
        names.append(s)
    x, y = np.array(xs), np.array(ys)
    Xm = np.c_[np.ones_like(x), x]
    beta, *_ = np.linalg.lstsq(Xm, y, rcond=None)
    res = y - Xm @ beta
    out = {"snapshot": snap["as_of"], "n": len(x), "a": float(beta[0]), "b": float(beta[1]), "resid_sd": float(res.std(ddof=2)),
           "r2": float(1 - res.var() / y.var()), "half_spread_bp_at": {f"{v:.0e}": float(0.5 * np.exp(beta[0] + beta[1] * np.log(v)))
                                                                         for v in (3e5, 1e6, 1e7, 1e8)},
           "crypto_dcx_model": {"a": 6.21, "b": -0.309}}
    (OUT / "spread_model.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))
    return out


# ------------------------------------------------------------------ sessions


def asset_class(r: dict) -> str:
    if r["type"] == "commodity":
        return "cme"
    if r["type"] == "forex":
        return "fx"
    return {"KR": "kr", "HK": "hk", "CN": "cn"}.get(r.get("region", ""), "us")


def _intervals(cls: str, d0: date, d1: date) -> list[tuple[int, int]]:
    """Session intervals [open_ms, close_ms) in UTC from d0 to d1 (inclusive local dates)."""
    out = []
    d = d0
    while d <= d1:
        wd = d.weekday()
        if cls == "us":
            if wd < 5 and d not in NYSE_HOLIDAYS.get(d.year, frozenset()):
                ct = dtime(13, 0) if d in NYSE_EARLY_CLOSES.get(d.year, frozenset()) else dtime(16, 0)
                out.append((datetime.combine(d, dtime(9, 30), NY), datetime.combine(d, ct, NY)))
        elif cls in ("kr", "hk", "cn"):
            if wd < 5:
                tz, o, c = {"kr": (SEOUL, dtime(9, 0), dtime(15, 30)), "hk": (HK, dtime(9, 30), dtime(16, 0)),
                            "cn": (SH, dtime(9, 30), dtime(15, 0))}[cls]
                out.append((datetime.combine(d, o, tz), datetime.combine(d, c, tz)))
        elif cls == "cme":
            # Globex: trade from 18:00 ET on day d-1 to 17:00 ET on day d, for d = Mon..Fri
            if wd < 5:
                out.append((datetime.combine(d - timedelta(days=1), dtime(18, 0), NY), datetime.combine(d, dtime(17, 0), NY)))
        elif cls == "fx":
            if wd == 0:
                out.append((datetime.combine(d - timedelta(days=1), dtime(17, 0), NY), datetime.combine(d + timedelta(days=4), dtime(17, 0), NY)))
        d += timedelta(days=1)
    return [(int(a.astimezone(UTC).timestamp() * 1000), int(b.astimezone(UTC).timestamp() * 1000)) for a, b in out]


def in_session(ts: np.ndarray, bar_ms: int, cls: str) -> np.ndarray:
    """True where the bar [ts, ts + bar_ms) lies wholly inside a session interval."""
    if len(ts) == 0:
        return np.zeros(0, bool)
    d0 = datetime.fromtimestamp(ts.min() / 1000, UTC).date() - timedelta(days=7)
    d1 = datetime.fromtimestamp(ts.max() / 1000, UTC).date() + timedelta(days=7)
    iv = np.array(_intervals(cls, d0, d1), dtype=np.int64).reshape(-1, 2)
    if not len(iv):
        return np.zeros(len(ts), bool)
    iv = iv[np.argsort(iv[:, 0])]
    k = np.searchsorted(iv[:, 0], ts, side="right") - 1
    ok = k >= 0
    kk = np.maximum(k, 0)
    return ok & (ts >= iv[kk, 0]) & (ts + bar_ms <= iv[kk, 1])


def weekend(ts: np.ndarray) -> np.ndarray:
    """Saturday or Sunday UTC (descriptive flag)."""
    wd = ((ts // DAY) + 3) % 7          # 1970-01-01 was a Thursday -> Monday = 0
    return wd >= 5


def make_sess(kind: str) -> None:
    """Session-only copies of the source klines (k5 -> k5s, k1 -> k1s)."""
    u = universe()["symbols"]
    src, dst = RAW / kind, RAW / f"{kind}s"
    dst.mkdir(parents=True, exist_ok=True)
    bar = X.M1 if kind == "k1" else X.M5
    n = 0
    for s, r in u.items():
        p = src / f"{s}.parquet"
        if not p.exists():
            continue
        d = pl.read_parquet(p)
        m = in_session(d["ts"].to_numpy(), bar, asset_class(r))
        d.filter(pl.Series(m)).write_parquet(dst / f"{s}.parquet")
        n += 1
    print(f"sess {kind}: {n} files")


# ------------------------------------------------------------------ tiers


def tiers() -> dict:
    u = universe()["symbols"]
    names = sorted(u)
    n = len(names)
    turn = np.full((n, N_DAYS), np.nan)
    for i, s in enumerate(names):
        p = RAW / "k5" / f"{s}.parquet"
        if not p.exists():
            continue
        d = pl.read_parquet(p, columns=["ts", "turnover"])
        if d.height == 0:
            continue
        g = d.with_columns(((pl.col("ts") - DAY0_MS) // DAY).alias("d")).group_by("d").agg(pl.col("turnover").sum()).filter(
            (pl.col("d") >= 0) & (pl.col("d") < N_DAYS))
        turn[i, g["d"].to_numpy()] = g["turnover"].to_numpy()
    score = np.full((n, N_DAYS), np.nan)
    for d in range(N_DAYS):
        w = turn[:, max(0, d - 30):d]
        if w.shape[1] == 0:
            continue
        ok = np.sum(np.isfinite(w), axis=1) >= 7
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(w, axis=1)
        score[:, d] = np.where(ok, med, np.nan)
    codes = np.zeros((n, N_DAYS), dtype=np.uint8)
    for d in range(N_DAYS):
        live = np.isfinite(turn[:, d]) & np.isfinite(score[:, d])
        idx = np.flatnonzero(live)
        order = idx[np.argsort(-score[idx, d], kind="stable")]
        for rk, si in enumerate(order, 1):
            codes[si, d] = 1 if rk <= TIER_EDGES[0] else 2 if rk <= TIER_EDGES[1] else 3 if rk <= TIER_EDGES[2] else 4
    np.savez_compressed(OUT / "tiers.npz", codes=codes, score=score, turn=turn, symbols=np.array(names), day0_ms=DAY0_MS)
    cnt = {f"TT{k}": [int(x) for x in (codes == k).sum(0)] for k in range(1, 5)}
    ever = {f"TT{k}": sorted(names[i] for i in np.flatnonzero((codes == k).any(1))) for k in range(1, 3)}
    summ = {"n_sym": n, "n_days": int(N_DAYS), "median_count": {k: float(np.median([c for c in v if c > 0] or [0])) for k, v in cnt.items()},
            "ever_in": {f"TT{k}": int(((codes == k).any(1)).sum()) for k in range(1, 5)}, "ever_TT1": ever["TT1"],
            "first_day_with": {k: next((i for i, c in enumerate(v) if c > 0), None) for k, v in cnt.items()},
            "insample_days_with": {k: int(sum(1 for i, c in enumerate(v) if c > 0 and DAY0_MS + i * DAY < CUTOFF_MS)) for k, v in cnt.items()}}
    (OUT / "tiers_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "ever_TT1"}), summ["ever_TT1"])
    return summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["universe", "download", "spread", "tiers", "sess"])
    ap.add_argument("kind", nargs="?", default="k5")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--symbols", nargs="*")
    a = ap.parse_args()
    if a.cmd == "universe":
        build_universe()
    elif a.cmd == "download":
        A.BYBIT_RATE.dt = 1.0 / 40.0
        syms = a.symbols
        if a.kind == "k1" and not syms:
            syms = json.loads((OUT / "tiers_summary.json").read_text(encoding="utf-8"))["ever_TT1"]
        download(a.kind, a.threads, syms)
    elif a.cmd == "spread":
        spread_model()
    elif a.cmd == "tiers":
        tiers()
    else:
        make_sess(a.kind)


if __name__ == "__main__":
    main()
