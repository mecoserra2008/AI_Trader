"""CASCLONG data: hourly frames and 4h feature panels for the event sets of block CASCLONG.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name ccl_d -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.casclong.data bn      # Binance USD-M 1h + 4h panels
    ... -m ai_trader.research.casclong.data by                                          # Bybit (altwk raw) 1h + 4h panels
    ... -m ai_trader.research.casclong.data counts                                      # feature-only event counts

Inputs (read-only): data/research/relx/binance_klines_1m (1m bars with taker-buy quote volume), relx/binance_metrics_5m
(5m open-interest snapshots), relx/binance_funding; data/research/altwk/raw/{k15,oi,funding} (Bybit 15m bars, 4h OI
snapshots, funding, from 2024-12-01). Outputs: data/research/casclong/{bn1h,by1h,bn4h,by4h}/<SYM>.parquet. No lake writes.

Timestamps: ms UTC; 1h / 15m / 1m bars keyed by their OPEN time. An OI snapshot "at T" is the observation taken at T
(Binance metrics create_time on the 5m grid; Bybit 4h OI rows, which equal the 1h snapshot at the same timestamp).

4h panel at the close t (bar = hours [t - 4h, t), boundaries 00/04/../20 UTC as Bybit):
  c, h4, l4          close / high / low of the bar; qv4, bq4 quote volume and taker-buy quote volume (Binance only);
  imb4               (2 bq4 - qv4) / qv4: net taker flow share of the bar (Binance only; < 0 = net taker selling)
  r                  ln(c_t / c_{t-1}); sigma4 = robust_bc (features.vol_models, bias-corrected, use_weekend=False) on r,
                     the forecast for the next bar known at t (as research.frame.add_robust_vol without a symbol)
  z_bar              r_t / sigma4_{t-1}
  DEF-P (PAYSCAN / CASCADE timing, verbatim): oiP_t = the snapshot at t - 8 h, oiP_4 = the snapshot at t - 12 h (the
                     CASCADE features read the lake's 4h OI with known_ts = snapshot + 4 h, so at the close t the latest
                     known row is the t - 8 h snapshot); doiP = ln oiP_t - ln oiP_4; pct_doiP_90 its trailing 90-day pct
  DEF-N (native):    oiN_t = the snapshot at t, oiN_4 = at t - 4 h; doiN, pct_doiN_90; known by t + 5 min (Binance) /
                     real time (Bybit), so DEF-N trades enter at p15 = the price at t + 15 min
  DEF-R (post_cascade RB, mirrored): r48 = ln(c_t / c_{t-12}); its trailing-365-day 5 % / 95 % quantiles (values
                     strictly before t, >= 180 days); oiP_t <= 0.95 x max(oiP over the 18 closes ending at t)
  qvd30              trailing 30-day median daily quote volume (days strictly before t's day)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.core.config import load

ROOT = load().root
OUT = ROOT / "data" / "research" / "casclong"
RELX = ROOT / "data" / "research" / "relx"
ALTWK = ROOT / "data" / "research" / "altwk" / "raw"
H = 3_600_000
M = 60_000
DAY = 86_400_000
BAR = 4 * H
CUT_MS = 1782864000000            # 2026-07-01 00:00 UTC
L20 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT", "DOTUSDT",
       "BNBUSDT", "NEARUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT", "SUIUSDT", "ENAUSDT", "HYPEUSDT"]
Q, K = 0.10, 2.0                  # CASCADE / PAYSCAN cascade bar (no tuning)
BN_MIN_QVD, BY_MIN_QVD = 50e6, 20e6
SIG_FLOOR = 1e-3                  # 0.1 % per 4h (~6 %/yr): below any live perp; backstop of the restart rule


def bn_symbols() -> list[str]:
    return sorted(p.stem for p in (RELX / "binance_metrics_5m").glob("*.parquet"))


def by_symbols() -> list[str]:
    return sorted(p.stem for p in (ALTWK / "oi").glob("*.parquet") if (ALTWK / "k15" / p.name).exists())


# ------------------------------------------------------------------------------------------------ hourly frames
def bn_hourly(sym: str) -> pl.DataFrame:
    from ai_trader.research.relx_data import KL, load_metrics, prices_f64

    parts = []
    for f in sorted((KL / sym).glob("*.parquet")):
        d = prices_f64(pl.read_parquet(f, columns=["ts", "px_exp", "open", "high", "low", "close", "quote_vol", "buy_q"]))
        d = d.with_columns((pl.col("ts") // H * H).alias("hts"), ((pl.col("ts") % H) == 14 * M).alias("q1"))
        g = d.group_by("hts").agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
                                  pl.col("close").filter(pl.col("q1")).first().alias("c15"),
                                  pl.col("quote_vol").cast(pl.Float64).sum().alias("qv"), pl.col("buy_q").cast(pl.Float64).sum().alias("bq"),
                                  pl.len().alias("n"))
        parts.append(g)
        del d
    if not parts:
        return pl.DataFrame()
    h = pl.concat(parts).sort("hts").rename({"hts": "ts"})
    act = h.filter(pl.col("qv") > 0)
    h = h.filter(pl.col("ts") <= act["ts"].max()) if act.height else h.head(0)
    m = load_metrics(sym)
    if m.height:
        m = m.select(pl.col("ts5").alias("ts"), pl.col("sum_open_interest").cast(pl.Float64).alias("oi"))
        h = h.join(m.filter(pl.col("ts") % H == 0), on="ts", how="left")
    else:
        h = h.with_columns(pl.lit(None, pl.Float64).alias("oi"))
    return h


def by_hourly(sym: str) -> pl.DataFrame:
    k = pl.read_parquet(ALTWK / "k15" / f"{sym}.parquet").sort("ts").unique("ts", keep="last").sort("ts")
    k = k.with_columns((pl.col("ts") // H * H).alias("hts"), ((pl.col("ts") % H) == 0).alias("q1"))
    h = k.group_by("hts").agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
                              pl.col("close").filter(pl.col("q1")).first().alias("c15"), pl.col("turnover").sum().alias("qv"),
                              pl.len().alias("n")).sort("hts").rename({"hts": "ts"})
    h = h.with_columns(pl.lit(None, pl.Float64).alias("bq"))
    oi = pl.read_parquet(ALTWK / "oi" / f"{sym}.parquet").select("ts", pl.col("oi").cast(pl.Float64)).unique("ts", keep="last")
    return h.join(oi, on="ts", how="left")


# ------------------------------------------------------------------------------------------------ 4h panel
def robust_sigma(close_ms: np.ndarray, r: np.ndarray) -> np.ndarray:
    from ai_trader.features.vol_models import VolModel, run
    from ai_trader.research.calendar import add_calendar

    ev = pl.DataFrame({"event_ts": pl.from_epoch(pl.Series(close_ms - BAR), time_unit="ms").dt.replace_time_zone("UTC")})
    wk = add_calendar(ev)["tradfi_weekend"].to_numpy()
    out = run(np.nan_to_num(r), wk, VolModel(bias_correct=True, use_weekend=False))
    return np.sqrt(out["v_next"])


def trailing_q(t: np.ndarray, x: np.ndarray, q: float, days: int = 365, min_days: int = 180) -> np.ndarray:
    """q-quantile of x over closes in [t - days, t) (strictly before), NaN until min_days of history."""
    s = pl.DataFrame({"t": pl.from_epoch(pl.Series(t), time_unit="ms"), "x": x}).with_columns(pl.col("x").fill_nan(None))
    r = s.rolling("t", period=f"{days}d", closed="left").agg(pl.col("x").quantile(q, "linear").alias("q"), pl.col("x").count().alias("n"))
    out = np.array(r["q"].cast(pl.Float64).fill_null(float("nan")).to_numpy(), dtype=float)
    out[(t - t[0]) < min_days * DAY] = np.nan
    return out


def panel(h: pl.DataFrame) -> pl.DataFrame:
    from ai_trader.research.fundr.data import trailing_pct

    if h.height < 24 * 120:
        return pl.DataFrame()
    h = h.with_columns(((pl.col("ts") // BAR + 1) * BAR).alias("close_ms"))
    b = h.group_by("close_ms").agg(pl.col("high").max().alias("h4"), pl.col("low").min().alias("l4"), pl.col("close").last().alias("c"),
                                   pl.col("qv").sum().alias("qv4"), pl.col("bq").sum().alias("bq4"), pl.len().alias("nh")).sort("close_ms")
    full = pl.DataFrame({"close_ms": np.arange(int(b["close_ms"].min()), int(b["close_ms"].max()) + BAR, BAR, dtype=np.int64)})
    b = full.join(b, on="close_ms", how="left").with_columns(pl.when(pl.col("nh") == 4).then(pl.col("c")).otherwise(None).alias("c"))
    snap = dict(zip(h["ts"].to_list(), h["oi"].to_list()))
    c15 = dict(zip(h["ts"].to_list(), h["c15"].to_list()))
    t = b["close_ms"].to_numpy().astype(np.int64)

    def oi_at(off: int) -> np.ndarray:
        v = np.array([snap.get(int(x) - off) for x in t], dtype=float)
        v[~(v > 0)] = np.nan
        return v

    c = b["c"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
    r = np.r_[np.nan, np.diff(np.log(c))]
    sig = robust_sigma(t, r)
    sig[~np.isfinite(r)] = np.nan
    z = np.r_[np.nan, r[1:] / sig[:-1]]
    oP, oP4, oN, oN4 = oi_at(8 * H), oi_at(12 * H), oi_at(0), oi_at(4 * H)
    with np.errstate(divide="ignore", invalid="ignore"):
        doiP, doiN = np.log(oP) - np.log(oP4), np.log(oN) - np.log(oN4)
        qv4, bq4 = b["qv4"].cast(pl.Float64).fill_null(float("nan")).to_numpy(), b["bq4"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        imb = np.where(qv4 > 0, (2 * bq4 - qv4) / qv4, np.nan)
    r48 = np.full(len(c), np.nan)
    r48[12:] = np.log(c[12:] / c[:-12])
    oimax72 = pl.Series(oP).fill_nan(None).rolling_max(18, min_samples=12).to_numpy().astype(float)
    day = pl.DataFrame({"d": h["ts"] // DAY, "qv": h["qv"]}).group_by("d").agg(pl.col("qv").sum()).sort("d")
    med = day["qv"].rolling_median(30, min_samples=20).shift(1)
    qvd = dict(zip(day["d"].to_list(), med.to_list()))
    p15 = np.array([c15.get(int(x)) for x in t], dtype=float)
    return pl.DataFrame({
        "close_ms": t, "c": c, "h4": b["h4"].cast(pl.Float64).fill_null(float("nan")).to_numpy(),
        "l4": b["l4"].cast(pl.Float64).fill_null(float("nan")).to_numpy(), "p15": p15, "qv4": qv4, "imb4": imb, "r": r, "sigma4": sig,
        "z_bar": z, "oiP": oP, "doiP": doiP, "pct_doiP_90": trailing_pct(t, doiP, 90), "oiN": oN, "doiN": doiN,
        "pct_doiN_90": trailing_pct(t, doiN, 90), "r48": r48, "r48_q05": trailing_q(t, r48, 0.05), "r48_q95": trailing_q(t, r48, 0.95),
        "oi_off72": oP / oimax72 - 1, "qvd30": np.array([qvd.get(int((x - 1) // DAY)) for x in t], dtype=float)})


def build(venue: str) -> None:
    syms = bn_symbols() if venue == "bn" else by_symbols()
    d1, d4 = OUT / f"{venue}1h", OUT / f"{venue}4h"
    d1.mkdir(parents=True, exist_ok=True)
    d4.mkdir(parents=True, exist_ok=True)
    info = {}
    for i, s in enumerate(syms):
        p4 = d4 / f"{s}.parquet"
        if p4.exists():
            continue
        try:
            h = bn_hourly(s) if venue == "bn" else by_hourly(s)
            if h.height == 0:
                continue
            h.write_parquet(d1 / f"{s}.parquet")
            p = panel(h)
            if p.height:
                p.write_parquet(p4)
            info[s] = {"hours": h.height, "bars": p.height}
        except Exception as e:  # noqa: BLE001 - one bad file is logged and skipped
            info[s] = {"error": f"{type(e).__name__}: {e}"}
        print(i, s, info.get(s), flush=True)
    (OUT / f"build_{venue}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ event flags
def flags(p: pl.DataFrame, definition: str) -> tuple[np.ndarray, np.ndarray]:
    """(event mask, direction) at each close of a panel. Direction -1 = long flush, +1 = short squeeze."""
    z = p["z_bar"].to_numpy()
    if definition == "P":
        pc = p["pct_doiP_90"].to_numpy()
        m = (pc <= Q) & (np.abs(z) >= K)
        return m, np.sign(z)
    if definition == "N":
        pc = p["pct_doiN_90"].to_numpy()
        m = (pc <= Q) & (np.abs(z) >= K)
        return m, np.sign(z)
    if definition == "R":
        r48, lo, hi, off = (p[c].to_numpy() for c in ("r48", "r48_q05", "r48_q95", "oi_off72"))
        dn = (r48 < lo) & (off <= -0.05)
        up = (r48 > hi) & (off <= -0.05)
        m = dn | up
        d = np.where(dn, -1.0, np.where(up, 1.0, 0.0))
        # decluster: one event per asset per direction per 7 days (42 closes)
        keep = np.zeros(len(m), bool)
        last = {-1.0: -10**9, 1.0: -10**9}
        for i in np.where(m)[0]:
            if i - last[d[i]] >= 42:
                keep[i] = True
                last[d[i]] = i
        return keep, d
    raise ValueError(definition)


def season_start(p: pl.DataFrame) -> np.ndarray:
    """Per close: start of the asset's current active run. History restarts after any run of >= 42 consecutive 4h bars
    (7 days) with no trading (zero quote volume or no close): ticker reuse / relisting (e.g. Binance LITUSDT, flat for
    months, relisted 2026-01). Data-quality rule added after the first outputs (disclosed); events and pool alike."""
    t = p["close_ms"].to_numpy()
    qv = p["qv4"].to_numpy()
    dead = ~(np.isfinite(p["c"].to_numpy()) & (np.nan_to_num(qv) > 0))
    start = np.full(len(t), t[0] if len(t) else 0, dtype=np.int64)
    run, cur = 0, (t[0] if len(t) else 0)
    first_live = None
    for i in range(len(t)):
        if dead[i]:
            run += 1
        else:
            if first_live is None or run >= 42:
                cur = t[i]
                first_live = t[i]
            run = 0
        start[i] = cur
    return start


def liquid(p: pl.DataFrame, venue: str) -> np.ndarray:
    thr = BN_MIN_QVD if venue == "bn" else BY_MIN_QVD
    t = p["close_ms"].to_numpy()
    sig = p["sigma4"].to_numpy()
    return (p["qvd30"].to_numpy() >= thr) & ((t - season_start(p)) >= 90 * DAY) & (np.nan_to_num(sig) >= SIG_FLOOR)


def counts() -> dict:
    """Feature-only counts (no forward returns): events per set and segment, distinct event days."""
    out = {}
    for venue, sets in (("bn", (("S1", "P", False), ("S2", "P", True), ("S4", "N", False), ("S5", "R", False))),
                        ("by", (("S3", "P", False),))):
        for sid, dfn, l20 in sets:
            rows = []
            for f in sorted((OUT / f"{venue}4h").glob("*.parquet")):
                if (f.stem in L20) != l20:
                    continue
                p = pl.read_parquet(f)
                m, d = flags(p, dfn)
                m &= liquid(p, venue) if not l20 else np.ones(len(m), bool)
                t = p["close_ms"].to_numpy()[m]
                rows += [(f.stem, int(x), int(y)) for x, y in zip(t, d[m])]
            if not rows:
                continue
            e = pl.DataFrame(rows, schema=["sym", "close_ms", "dir"], orient="row")
            o = {}
            for seg, flt in (("IS", pl.col("close_ms") < CUT_MS), ("HO", pl.col("close_ms") >= CUT_MS)):
                x = e.filter(flt)
                o[seg] = {"events": x.height, "flush": int((x["dir"] < 0).sum()), "squeeze": int((x["dir"] > 0).sum()),
                          "days": int((x["close_ms"] // DAY).n_unique()) if x.height else 0, "assets": int(x["sym"].n_unique()) if x.height else 0}
            out[sid] = o
    (OUT / "counts.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "bn"
    if cmd in ("bn", "by"):
        build(cmd)
    elif cmd == "counts":
        print(json.dumps(counts(), indent=1))
