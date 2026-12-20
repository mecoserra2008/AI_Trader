"""JUMPX data: alt-jump events (first 5m close crossing a day-return band), outcomes and the registered factors.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.jumpx_data events     -> data/research/jumpx/events.parquet
    ... ob_head      (archive availability of the WKND B2-B4 events, HEAD only)          -> data/research/jumpx/ob_head.parquet
    ... outcomes | oi5 | flow | ob | build                                               (after registration)

Registered definitions (research/hypotheses.yaml, block JUMPX + its operational clarification):

* universe: the ALTWK / DCX universe (every Bybit USDT linear crypto perp, Trading AND Closed), minus BTC, ETH, ETHBTC,
  stablecoins and SPYUSDT; an event needs a DCX PIT tier code > 0 on the trigger day (bars that day and >= 7 days of
  turnover history) and >= 7 days since the perp's launch;
* day return = close / day open - 1 (simple %), day open = open of the 00:00 UTC 5m bar (last close before it if absent);
* band b event = the FIRST 5m close of the UTC day with day return >= lo_b, kept iff that close is still < hi_b (a bar that
  jumps over the whole band gives no event in that band; counted as 'skipped');
* trigger time t0 = bar close (ts + 5 min); entry P0 = open of the next bar (ts = t0);
* windows by t0: WKND Fri 12:00 .. Sun 18:00 UTC, WKDY Mon 00:00 .. Fri 12:00 UTC, else OTHER (not studied);
* BTC_UP = BTC and ETH 5m closes at t0 both > +1 % above their closes at t0 - 24 h.

Point in time: a 5m bar is known at its close. Nothing here reads a bar with close > t0 except the outcome functions.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from ai_trader.research import altwk_data as A

ROOT = A.ROOT
OUT = ROOT / "data" / "research" / "jumpx"
RAW = ROOT / "data" / "raw" / "jumpx"
K5 = ROOT / "data" / "research" / "dcx" / "raw" / "k5"
TIERS = ROOT / "data" / "research" / "dcx" / "tiers.npz"
NY = ZoneInfo("America/New_York")
M5 = 300_000
H1 = 3_600_000
DAY = 86_400_000
HI_MS = int(datetime(2026, 12, 18, 21, 0, tzinfo=UTC).timestamp() * 1000)    # right edge of the DCX k5 cache
CUTOFF_MS = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
OB_FIRST = datetime(2025, 8, 23, tzinfo=UTC).date()                           # first quote-saver ob200 day seen (probe)
BANDS = (("B1", 0.08, 0.10), ("B2", 0.10, 0.12), ("B3", 0.12, 0.15), ("B4", 0.15, 0.20), ("B5", 0.20, math.inf))
EXCL = {"BTCUSDT", "ETHUSDT", "ETHBTCUSDT", "SPYUSDT"}
MIN_AGE_D = 7.0


def refuse_spy(syms) -> list[str]:
    syms = list(syms)
    if any(s.startswith("SPY") for s in syms):
        raise ValueError("SPY / SPYUSDT is never used")
    return syms


def load_k5(sym: str) -> pl.DataFrame | None:
    p = K5 / f"{sym}.parquet"
    if not p.exists():
        return None
    d = pl.read_parquet(p)
    return d.sort("ts").unique("ts", keep="last", maintain_order=True) if d.height else None


def window_of(t_ms: int) -> str:
    """WKND Fri 12:00 .. Sun 18:00 UTC, WKDY Mon 00:00 .. Fri 12:00 UTC, OTHER = Sun 18:00 .. 24:00."""
    dt = datetime.fromtimestamp(t_ms / 1000, UTC)
    wd, hr = dt.weekday(), dt.hour + dt.minute / 60
    if (wd == 4 and hr >= 12) or wd == 5 or (wd == 6 and hr < 18):
        return "WKND"
    if wd <= 3 or (wd == 4 and hr < 12):
        return "WKDY"
    return "OTHER"


def sunday_close_ms(t_ms: int) -> int:
    """Sunday 20:00 America/New_York of the weekend that contains t (t in Fri 12:00 .. Sun 18:00 UTC)."""
    d = datetime.fromtimestamp(t_ms / 1000, UTC).date()
    sun = d + timedelta(days=(6 - d.weekday()) % 7)
    return int(datetime(sun.year, sun.month, sun.day, 20, 0, tzinfo=NY).timestamp() * 1000)


def week_id(t_ms: int) -> str:
    """ISO week of the trigger (Mon..Sun UTC): the events of one weekend share a week."""
    y, w, _ = datetime.fromtimestamp(t_ms / 1000, UTC).isocalendar()
    return f"{y}-W{w:02d}"


def ref_series(sym: str) -> tuple[np.ndarray, np.ndarray]:
    k = load_k5(sym)
    return k["ts"].to_numpy() + M5, k["close"].to_numpy()       # close times, closes


def ret_at(cms: np.ndarray, c: np.ndarray, t: np.ndarray, lag_ms: int) -> np.ndarray:
    """Simple return of the series between the last close <= t - lag and the last close <= t."""
    i1 = np.searchsorted(cms, t, side="right") - 1
    i0 = np.searchsorted(cms, t - lag_ms, side="right") - 1
    ok = (i0 >= 0) & (i1 >= 0)
    out = np.full(len(t), np.nan)
    out[ok] = c[i1[ok]] / c[i0[ok]] - 1.0
    return out


def detect(sym: str, k: pl.DataFrame) -> list[dict]:
    """All band events of one symbol (no outcome values)."""
    ts = k["ts"].to_numpy()
    o, c, tv = k["open"].to_numpy(), k["close"].to_numpy(), k["turnover"].to_numpy()
    day = ts // DAY
    out = []
    starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    ends = np.r_[starts[1:], len(ts)]
    for s, e in zip(starts, ends):
        d0 = int(day[s]) * DAY
        if ts[s] == d0:
            dopen = o[s]
        elif s > 0:
            dopen = c[s - 1]
        else:
            continue
        if not dopen > 0:
            continue
        r = c[s:e] / dopen - 1.0
        for name, lo, hi in BANDS:
            j = np.flatnonzero(r >= lo)
            if len(j) == 0:
                continue
            j0 = int(j[0])
            i = s + j0
            if not r[j0] < hi:
                out.append({"symbol": sym, "band": name, "skipped": True, "t0": int(ts[i] + M5), "ret_day": float(r[j0]),
                            "dopen": float(dopen), "trig_turn": float(tv[i])})
                continue
            out.append({"symbol": sym, "band": name, "skipped": False, "t0": int(ts[i] + M5), "ret_day": float(r[j0]),
                        "dopen": float(dopen), "trig_turn": float(tv[i])})
    return out


def events() -> pl.DataFrame:
    u = A.universe()["symbols"]
    z = np.load(TIERS)
    tsyms = list(z["symbols"])
    tidx = {s: i for i, s in enumerate(tsyms)}
    codes, day0 = z["codes"], int(z["day0_ms"])
    innov = z["innov"]
    rows = []
    for sym in sorted(u):
        if sym in EXCL or sym not in tidx:
            continue
        k = load_k5(sym)
        if k is None or k.height < 2016:
            continue
        rows += detect(sym, k)
    ev = pl.DataFrame(rows)
    refuse_spy(ev["symbol"].unique().to_list())
    t0 = ev["t0"].to_numpy()
    syms = ev["symbol"].to_list()
    di = (t0 - M5 - day0) // DAY
    code = np.array([codes[tidx[s], d] if 0 <= d < codes.shape[1] else 0 for s, d in zip(syms, di)], dtype=np.int16)
    age = np.array([(t - u[s]["launch_ms"]) / DAY for s, t in zip(syms, t0)])
    bc, bcl = ref_series("BTCUSDT")
    ec, ecl = ref_series("ETHUSDT")
    btc24, eth24 = ret_at(bc, bcl, t0, DAY), ret_at(ec, ecl, t0, DAY)
    win = [window_of(int(t)) for t in t0]
    sun = np.array([sunday_close_ms(int(t)) if w == "WKND" else -1 for t, w in zip(t0, win)], dtype=np.int64)
    ev = ev.with_columns(
        tier=pl.Series(code), innov=pl.Series([bool(innov[tidx[s]]) for s in syms]), age_d=pl.Series(age),
        window=pl.Series(win), btc24=pl.Series(btc24), eth24=pl.Series(eth24), sun_ms=pl.Series(sun),
        week=pl.Series([week_id(int(t)) for t in t0]),
        date=pl.Series([datetime.fromtimestamp((int(t) - M5) / 1000, UTC).date() for t in t0]),
    ).with_columns(
        btc_up=(pl.col("btc24") > 0.01) & (pl.col("eth24") > 0.01),
        segment=pl.when(pl.col("t0") >= CUTOFF_MS).then(pl.lit("clean_holdout")).otherwise(pl.lit("llm_in_sample")),
        eligible=(pl.col("tier") > 0) & (pl.col("age_d") >= MIN_AGE_D),
        complete=(pl.col("t0") + DAY <= HI_MS) & ((pl.col("window") != "WKND") | (pl.col("sun_ms") <= HI_MS)),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    ev.write_parquet(OUT / "events.parquet")
    return ev


def counts(ev: pl.DataFrame) -> dict:
    e = ev.filter(pl.col("eligible") & ~pl.col("skipped") & pl.col("complete") & (pl.col("window") != "OTHER"))
    tab = (e.group_by("segment", "window", "btc_up", "band").len().sort("segment", "window", "btc_up", "band"))
    return {"n_all_rows": ev.height, "n_skipped": int(ev["skipped"].sum()), "n_ineligible": int((~ev["eligible"]).sum()),
            "n_incomplete": int((~ev["complete"]).sum()), "n_other_window": int((ev["window"] == "OTHER").sum()),
            "n_study": e.height, "first_t0": str(datetime.fromtimestamp(e["t0"].min() / 1000, UTC)),
            "last_t0": str(datetime.fromtimestamp(e["t0"].max() / 1000, UTC)),
            "table": tab.to_dicts()}


def study_events() -> pl.DataFrame:
    ev = pl.read_parquet(OUT / "events.parquet")
    return ev.filter(pl.col("eligible") & ~pl.col("skipped") & pl.col("complete") & (pl.col("window") != "OTHER"))


# ------------------------------------------------------------------ archive availability (HEAD only)

OB_URL = "https://quote-saver.bycsi.com/orderbook/linear/{s}/{d}_{s}_ob200.data.zip"
TR_URL = "https://public.bybit.com/trading/{s}/{s}{d}.csv.gz"


_TLS = __import__("threading").local()


def _sess():
    import requests

    if not hasattr(_TLS, "s"):
        _TLS.s = requests.Session()
    return _TLS.s


def head_size(url: str) -> int:
    import time

    for attempt in range(3):
        try:
            r = _sess().head(url, timeout=(5, 10))
            if r.status_code in (403, 404):
                return 0
            r.raise_for_status()
            return int(r.headers.get("Content-Length", 0))
        except Exception:  # noqa: BLE001 - retried
            time.sleep(1 + attempt)
    return -1


def ob_head(threads: int = 16) -> pl.DataFrame:
    from concurrent.futures import ThreadPoolExecutor

    e = study_events().filter((pl.col("window") == "WKND") & pl.col("band").is_in(["B2", "B3", "B4"]))
    keys = sorted({(s, d) for s, d in zip(e["symbol"], e["date"])})
    first = OB_FIRST - timedelta(days=7)
    cnt = [0]

    def one(k):
        ob = head_size(OB_URL.format(s=k[0], d=k[1].isoformat())) if k[1] >= first else 0
        tr = head_size(TR_URL.format(s=k[0], d=k[1].isoformat()))
        cnt[0] += 1
        if cnt[0] % 500 == 0:
            _log("head.log", f"{cnt[0]}/{len(keys)}")
        return ob, tr

    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(one, keys))
    h = pl.DataFrame({"symbol": [k[0] for k in keys], "date": [k[1] for k in keys], "ob_bytes": [r[0] for r in res],
                      "tr_bytes": [r[1] for r in res]})
    h.write_parquet(OUT / "ob_head.parquet")
    return h


# ------------------------------------------------------------------ disk accounting


def raw_gb() -> float:
    tot = 0
    for f in RAW.rglob("*") if RAW.exists() else []:
        try:
            tot += f.stat().st_size if f.is_file() else 0
        except OSError:
            pass
    return tot / 1e9


def _log(name: str, msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S} {msg}\n")


def _download(url: str, dest: Path) -> int:
    import time

    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(8):
        try:
            with requests.get(url, timeout=120, stream=True, headers={"User-Agent": "ai-trader-research/0.1"}) as r:
                if r.status_code == 404:
                    return 0
                if r.status_code == 403:                  # CloudFront throttle: back off, not missing
                    time.sleep(60 * (attempt + 1))
                    continue
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for ch in r.iter_content(1 << 20):
                        f.write(ch)
            tmp.replace(dest)
            return dest.stat().st_size
        except Exception:  # noqa: BLE001 - retried
            time.sleep(2 + 3 * attempt)
    tmp.unlink(missing_ok=True)
    return -1


# ------------------------------------------------------------------ 15-minute OI (Bybit public API), every study symbol-day


def oi15_day(sym: str, d0: int) -> pl.DataFrame:
    r = A.get("/v5/market/open-interest", {"category": "linear", "symbol": sym, "intervalTime": "15min",
                                           "startTime": d0 - 4 * H1 - 15 * 60_000, "endTime": d0 + DAY, "limit": 200})["list"]
    return pl.DataFrame({"ts": [int(x["timestamp"]) for x in r], "oi": [float(x["openInterest"]) for x in r]},
                        schema={"ts": pl.Int64, "oi": pl.Float64})


def oi15(threads: int = 4) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    A.BYBIT_RATE.dt = 1.0 / 20.0
    e = study_events()
    keys = sorted({(s, int((t - M5) // DAY * DAY)) for s, t in zip(e["symbol"], e["t0"])})
    d = OUT / "oi15"
    d.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in d.glob("*.parquet")}
    by_sym: dict[str, list[int]] = {}
    for s, d0 in keys:
        by_sym.setdefault(s, []).append(d0)
    todo = [s for s in by_sym if s not in done]

    def one(sym: str) -> tuple[str, int]:
        parts = []
        for d0 in by_sym[sym]:
            try:
                x = oi15_day(sym, d0)
            except Exception:  # noqa: BLE001 - recorded as missing
                x = pl.DataFrame(schema={"ts": pl.Int64, "oi": pl.Float64})
            parts.append(x.with_columns(d0=pl.lit(d0, dtype=pl.Int64)))
        out = pl.concat(parts) if parts else pl.DataFrame(schema={"ts": pl.Int64, "oi": pl.Float64, "d0": pl.Int64})
        out.write_parquet(d / f"{sym}.parquet")
        return sym, out.height

    with ThreadPoolExecutor(threads) as ex:
        futs = [ex.submit(one, s) for s in todo]
        for n, f in enumerate(as_completed(futs)):
            try:
                s, h = f.result()
                _log("oi15.log", f"{n + 1}/{len(todo)} {s} {h}")
            except Exception as ex_:  # noqa: BLE001
                _log("oi15.log", f"{n + 1}/{len(todo)} ERROR {ex_!r}")


# ------------------------------------------------------------------ signed taker flow (public.bybit.com), WKND B2-B4 days


def flow_targets() -> pl.DataFrame:
    return study_events().filter((pl.col("window") == "WKND") & pl.col("band").is_in(["B2", "B3", "B4"]))


def aggregate_trades(path: Path, d0: int, t0s: list[int], chunk: int = 16 << 20) -> list[dict]:
    """Buy / sell taker notional over [d0, t0] for each t0, streamed in chunks (bounded memory, early stop if ascending)."""
    import gzip

    t0s = sorted(t0s)
    tmax = max(t0s) / 1000
    acc = {t: [0.0, 0.0, 0, 0] for t in t0s}
    with gzip.open(path, "rb") as f:
        header = f.readline()
        rest = b""
        asc = None
        while True:
            b = f.read(chunk)
            eof = len(b) < chunk                      # BufferedReader.read(n) is short only at EOF
            buf = rest + b
            if eof:
                body, rest = buf, b""
            else:
                cut = buf.rfind(b"\n") + 1
                body, rest = buf[:cut], buf[cut:]
            if not body.strip():
                if eof:
                    break
                continue
            df = pl.read_csv(header + body, columns=["timestamp", "side", "size", "price"],
                             schema_overrides={"timestamp": pl.Float64, "side": pl.Utf8, "size": pl.Float64, "price": pl.Float64})
            tsv = df["timestamp"].to_numpy()
            if asc is None and len(tsv) > 1:
                asc = bool(tsv[0] <= tsv[-1])
            notional = (df["size"] * df["price"]).to_numpy()
            buy = (df["side"] == "Buy").to_numpy()
            inday = tsv >= d0 / 1000
            for t in t0s:
                m = inday & (tsv <= t / 1000)
                acc[t][0] += float(notional[m & buy].sum())
                acc[t][1] += float(notional[m & ~buy].sum())
                acc[t][2] += int((m & buy).sum())
                acc[t][3] += int((m & ~buy).sum())
            if eof or (asc and len(tsv) and tsv[-1] > tmax):
                break
    return [{"t0": t, "buy_usd": v[0], "sell_usd": v[1], "n_buy": v[2], "n_sell": v[3]} for t, v in acc.items()]


def flow_sample(n_is: int, n_ho: int) -> pl.DataFrame:
    """Seeded random sample of WKND B2-B4 symbol-days (stratified by segment) for the trade archives."""
    e = flow_targets()
    days = e.select("symbol", "date", "segment").unique(["symbol", "date"]).sort("date", "symbol")
    rng = np.random.default_rng(OB_SEED)
    parts = []
    for seg, n in (("llm_in_sample", n_is), ("clean_holdout", n_ho)):
        g = days.filter(pl.col("segment") == seg)
        idx = np.sort(rng.choice(g.height, size=min(n, g.height), replace=False))
        parts.append(g[idx.tolist()])
    s = pl.concat(parts)
    s.write_parquet(OUT / "flow_sample.parquet")
    return s


def flow(workers: int = 2) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    smp = pl.read_parquet(OUT / "flow_sample.parquet").select("symbol", "date")
    e = flow_targets().join(smp, on=["symbol", "date"], how="semi")
    out_p = OUT / "flow.parquet"
    have = pl.read_parquet(out_p) if out_p.exists() else None
    done = set(zip(have["symbol"], have["date"])) if have is not None else set()
    groups = [(s, d, sorted(g["t0"].to_list())) for (s, d), g in e.group_by(["symbol", "date"]) if (s, d) not in done]
    groups.sort(key=lambda x: (x[1], x[0]))
    rows: list[dict] = []
    peak = [0.0]

    def one(job):
        s, d, t0s = job
        dest = RAW / "trades" / f"{s}{d.isoformat()}.csv.gz"
        sz = _download(TR_URL.format(s=s, d=d.isoformat()), dest)
        peak[0] = max(peak[0], raw_gb())
        if sz <= 0:
            return [{"symbol": s, "date": d, "t0": t, "status": "missing" if sz == 0 else "failed", "gz_bytes": 0} for t in t0s]
        try:
            d0 = int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000)
            agg = aggregate_trades(dest, d0, t0s)
            return [{"symbol": s, "date": d, "status": "ok", "gz_bytes": sz, **a} for a in agg]
        finally:
            dest.unlink(missing_ok=True)

    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, j) for j in groups]
        for n, f in enumerate(as_completed(futs)):
            try:
                rows += f.result()
            except Exception as ex_:  # noqa: BLE001
                _log("flow.log", f"ERROR {ex_!r}")
            if (n + 1) % 200 == 0 or n + 1 == len(futs):
                part = pl.DataFrame(rows, infer_schema_length=None)
                allr = pl.concat([have, part], how="diagonal_relaxed") if have is not None else part
                allr.write_parquet(out_p)
                _log("flow.log", f"{n + 1}/{len(futs)} rows {allr.height} raw_peak_gb {peak[0]:.2f}")


# ------------------------------------------------------------------ book at the trigger (quote-saver ob200), sampled days

DEPTH_BIN = ROOT / "target" / "release" / "part-depth.exe"
OB_SEED = 20261220


def ob_sample(n_is: int, n_ho: int) -> pl.DataFrame:
    h = pl.read_parquet(OUT / "ob_head.parquet").filter(pl.col("ob_bytes") > 0)
    h = h.join(pl.read_parquet(OUT / "flow_sample.parquet").select("symbol", "date"), on=["symbol", "date"], how="semi")
    h = h.with_columns(segment=pl.when(pl.col("date") >= datetime(2026, 7, 1).date()).then(pl.lit("clean_holdout"))
                       .otherwise(pl.lit("llm_in_sample"))).sort("date", "symbol")
    rng = np.random.default_rng(OB_SEED)
    parts = []
    for seg, n in (("llm_in_sample", n_is), ("clean_holdout", n_ho)):
        g = h.filter(pl.col("segment") == seg)
        idx = np.sort(rng.choice(g.height, size=min(n, g.height), replace=False))
        parts.append(g[idx.tolist()])
    s = pl.concat(parts)
    s.write_parquet(OUT / "ob_sample.parquet")
    return s


def ob(workers: int = 2) -> None:
    import subprocess
    from concurrent.futures import ThreadPoolExecutor, as_completed

    s = pl.read_parquet(OUT / "ob_sample.parquet")
    e = flow_targets()
    out_p = OUT / "ob.parquet"
    have = pl.read_parquet(out_p) if out_p.exists() else None
    done = set(zip(have["symbol"], have["date"])) if have is not None else set()
    jobs = []
    for sym, d in zip(s["symbol"], s["date"]):
        if (sym, d) in done:
            continue
        t0s = sorted(e.filter((pl.col("symbol") == sym) & (pl.col("date") == d))["t0"].to_list())
        jobs.append((sym, d, t0s))
    rows: list[dict] = []
    peak = [0.0]

    def one(job):
        sym, d, t0s = job
        dest = RAW / "ob" / f"{d.isoformat()}_{sym}_ob200.data.zip"
        sz = _download(OB_URL.format(s=sym, d=d.isoformat()), dest)
        peak[0] = max(peak[0], raw_gb())
        if sz <= 0:
            return [{"symbol": sym, "date": d, "t0": t, "ok": False, "status": "missing"} for t in t0s]
        try:
            r = subprocess.run([str(DEPTH_BIN), str(dest), ",".join(str(t) for t in t0s), "--clip-usd", "300"],
                               capture_output=True, text=True, timeout=1800, check=False)
            if r.returncode != 0:
                return [{"symbol": sym, "date": d, "t0": t, "ok": False, "status": "reducer_error"} for t in t0s]
            out = [json.loads(x) for x in r.stdout.splitlines() if x.strip()]
            return [{"symbol": sym, "date": d, "status": "ok", "zip_bytes": sz, **{("t0" if k == "t" else k): v for k, v in o.items()}}
                    for o in out]
        finally:
            dest.unlink(missing_ok=True)

    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for n, f in enumerate(as_completed(futs)):
            try:
                rows += f.result()
            except Exception as ex_:  # noqa: BLE001
                _log("ob.log", f"ERROR {ex_!r}")
            if (n + 1) % 25 == 0 or n + 1 == len(futs):
                part = pl.DataFrame(rows, infer_schema_length=None)
                allr = pl.concat([have, part], how="diagonal_relaxed") if have is not None else part
                allr.write_parquet(out_p)
                _log("ob.log", f"{n + 1}/{len(futs)} rows {allr.height} raw_peak_gb {peak[0]:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["events", "ob_head", "oi15", "flow_sample", "flow", "ob_sample", "ob"])
    ap.add_argument("--n-is", type=int, default=0)
    ap.add_argument("--n-ho", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "oi15":
        oi15()
    elif a.cmd == "flow_sample":
        print(flow_sample(a.n_is, a.n_ho).group_by("segment").len())
    elif a.cmd == "flow":
        flow(a.workers)
    elif a.cmd == "ob_sample":
        print(ob_sample(a.n_is, a.n_ho).group_by("segment").agg(pl.len(), (pl.col("ob_bytes").sum() / 1e9).alias("gb")))
    elif a.cmd == "ob":
        ob(a.workers)
    elif a.cmd == "events":
        ev = events()
        print(json.dumps(counts(ev), default=str)[:6000])
    elif a.cmd == "ob_head":
        h = ob_head()
        print(h.select((pl.col("ob_bytes") > 0).sum().alias("ob_ok"), (pl.col("tr_bytes") > 0).sum().alias("tr_ok"), pl.len(),
                       (pl.col("ob_bytes").clip(0).sum() / 1e9).alias("ob_gb"), (pl.col("tr_bytes").clip(0).sum() / 1e9).alias("tr_gb")))


if __name__ == "__main__":
    main()
